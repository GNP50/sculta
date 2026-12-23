//! Which statements of a script can run side by side, and the thread pool that runs them.
//!
//! [`Plan`] reads the syntax tree. A statement depends on the latest earlier assignment of every
//! name it can reach, through macros and stored lambdas too. Only assignments built from functions
//! known to touch nothing but their arguments qualify; any other statement is a barrier.

use crate::ast::{Expr, Stmt, StmtKind};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

// The functions below return something that depends only on their arguments, and leave the scene
// alone except for warnings, notes and operation ids.

/// Numbers, lists and profiles. They take no operation id.
const VALUES: &[&str] = &[
    "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "abs", "deg", "rad", "floor",
    "ceil", "round", "min", "max", "clamp", "lerp", "smoothstep", "sign", "exp", "log", "hypot",
    "linspace", "rev", "pow", "rand", "noise", "len", "sum", "range", "bezier", "nurbs", "bspline",
    "spline", "curve", "volume", "size_x", "size_y", "size_z", "grounded", "rect2d", "rrect",
    "circle2d", "ellipse2d", "ellipse", "superellipse", "lens", "slot2d", "regpoly2d", "fillet2d",
    "chamfer2d", "offset2d", "union2d", "cut2d", "intersect2d",
];

/// Solids and mesh operations that are quick. Each takes one operation id.
const LIGHT: &[&str] = &[
    "box", "cyl", "cylinder", "prism", "cone", "frustum", "sphere", "ellipsoid", "capsule",
    "icosphere", "torus", "revolve", "arc_tube", "tube", "extrude2d", "pipe", "hollow_cyl", "move",
    "translate", "rot", "rotate", "scale", "align_z0", "align", "on", "place_on", "mat",
    "material", "color", "flat", "smooth", "merge", "tangents",
];

/// Slow enough to be worth another thread. Most take one operation id.
const HEAVY: &[&str] = &[
    "add", "union", "cut", "sub", "diff", "intersect", "smooth_add", "sadd", "smooth_cut", "scut",
    "smooth_intersect", "sintersect", "repair", "bevel", "shell", "offset", "extrude", "inset",
    "subsurf", "subdiv", "mirror", "pattern_linear", "array", "pattern_radial", "radial",
    "decimate", "lod", "solidify", "deform", "unwrap", "uv", "vcolor", "bake_color", "remesh",
    "bisect", "imprint", "grid_on", "hull", "loft", "sheet", "nurbs_surface", "thread", "helix",
    "sweep", "text3d", "text", "gear", "bevel_gear", "worm", "conform", "scatter", "section_loops",
    "section_area", "swing_clear", "slide_clear",
];

/// `smooth(...)` and `flat(...)` written as calls without a mesh change the export settings.
const PIPE_ONLY: &[&str] = &["smooth", "flat"];

/// Whether `name` is a function whose cost can justify a plan.
pub(crate) fn is_heavy(name: &str) -> bool {
    HEAVY.contains(&name)
}

#[derive(Debug, Default)]
pub(crate) struct Plan {
    /// In script order.
    regions: Vec<Region>,
}

/// Consecutive assignments with at least two slow ones that do not depend on each other.
#[derive(Debug)]
pub(crate) struct Region {
    pub(crate) nodes: Vec<Node>,
}

#[derive(Debug)]
pub(crate) struct Node {
    /// First token of the statement, and the one after its last.
    pub(crate) start: usize,
    pub(crate) end: usize,
    pub(crate) target: String,
    /// Every name the statement can read, its target included.
    pub(crate) reads: Vec<Read>,
    /// Statements it waits for, by position in the region.
    pub(crate) deps: Vec<usize>,
    /// Operation ids it is expected to take, when the text alone says so.
    pub(crate) ops: Option<u32>,
    heavy: bool,
}

#[derive(Debug)]
pub(crate) struct Read {
    pub(crate) name: String,
    /// Statement of the region that assigns the value read; `None` when it is older.
    pub(crate) from: Option<usize>,
}

/// Names in an expression, not looking into the macros it calls.
#[derive(Debug, Default)]
struct Names<'a> {
    reads: Vec<&'a str>,
    calls: Vec<(&'a str, bool)>,
    lambda: bool,
}

impl<'a> Names<'a> {
    fn of(exprs: impl IntoIterator<Item = &'a Expr>) -> Self {
        let mut names = Self::default();
        exprs.into_iter().for_each(|e| names.visit(e));
        names
    }

    fn visit(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Literal => {}
            Expr::Name(name) => self.reads.push(name),
            Expr::Call(call) => self.call(call, false),
            Expr::Piped { head, ops } => {
                self.visit(head);
                ops.iter().for_each(|op| self.call(op, true));
            }
            Expr::Lambda(body) => {
                self.lambda = true;
                self.visit(body);
            }
            Expr::Comprehension(parts) | Expr::Choice(parts) | Expr::Group(parts) => parts.iter().for_each(|e| self.visit(e)),
        }
    }

    fn call(&mut self, call: &'a crate::ast::Call, piped: bool) {
        self.calls.push((&call.name, piped));
        call.args.iter().for_each(|arg| self.visit(arg));
    }
}

/// Everything evaluating an expression can reach.
#[derive(Default)]
struct Reach<'a> {
    names: HashSet<&'a str>,
    heavy: bool,
    /// Calls something that touches the scene, or that is not known.
    barrier: bool,
    /// Reads another file, which can define names this analysis cannot see.
    include: bool,
    /// The value can hold a function, whose names are looked up when it is called.
    function: bool,
}

/// Definitions in force at a point of the script.
#[derive(Default)]
struct Definitions<'a> {
    macros: HashMap<&'a str, Names<'a>>,
    macro_ops: HashMap<&'a str, Option<u32>>,
    /// Variables that can hold a function.
    functions: HashMap<&'a str, Names<'a>>,
}

impl<'a> Definitions<'a> {
    fn reach<'s>(&'s self, names: &'s Names<'a>) -> Reach<'a> {
        let mut out = Reach::default();
        let mut seen: HashSet<&'a str> = HashSet::new();
        let mut pending = vec![names];
        while let Some(names) = pending.pop() {
            out.function |= names.lambda;
            for &(name, piped) in &names.calls {
                if let Some(body) = self.macros.get(name) {
                    if seen.insert(name) {
                        pending.push(body);
                    }
                } else if HEAVY.contains(&name) {
                    out.heavy = true;
                } else if !(VALUES.contains(&name) || LIGHT.contains(&name))
                    || (!piped && PIPE_ONLY.contains(&name))
                {
                    out.barrier = true;
                    out.include |= name == "include";
                }
            }
            for &name in &names.reads {
                out.names.insert(name);
                for table in [&self.macros, &self.functions] {
                    if let Some(body) = table.get(name) {
                        out.function = true;
                        if seen.insert(name) {
                            pending.push(body);
                        }
                    }
                }
            }
        }
        out
    }
}

impl Definitions<'_> {
    /// Operation ids an expression takes, or `None` when that depends on values.
    fn ops(&self, expr: &Expr) -> Option<u32> {
        let sum = |parts: &[Expr]| parts.iter().map(|e| self.ops(e)).sum::<Option<u32>>();
        match expr {
            Expr::Literal | Expr::Name(_) => Some(0),
            Expr::Call(call) => self.call_ops(call),
            Expr::Piped { head, ops } => {
                let steps: Option<u32> = ops.iter().map(|op| self.call_ops(op)).sum();
                Some(self.ops(head)? + steps?)
            }
            Expr::Lambda(body) => self.ops(body).filter(|&n| n == 0),
            Expr::Comprehension(parts) | Expr::Choice(parts) => sum(parts).filter(|&n| n == 0),
            Expr::Group(parts) => sum(parts),
        }
    }

    fn call_ops(&self, call: &crate::ast::Call) -> Option<u32> {
        let name = call.name.as_str();
        let own = match self.macro_ops.get(name) {
            Some(&ops) => ops?,
            None if VALUES.contains(&name) => 0,
            // The union of a list depends on its length.
            None if matches!(name, "add" | "union" | "merge") && call.args.len() == 1 => {
                match call.args[0] {
                    Expr::Group(_) | Expr::Comprehension(_) | Expr::Choice(_) => return None,
                    _ => 1,
                }
            }
            None => 1,
        };
        call.args.iter().try_fold(own, |n, arg| Some(n + self.ops(arg)?))
    }
}

impl Plan {
    pub(crate) fn new(stmts: &[Stmt]) -> Self {
        let mut plan = Self::default();
        let mut defs = Definitions::default();
        let mut open: Vec<Node> = Vec::new();
        for stmt in stmts {
            let (target, value) = match &stmt.kind {
                StmtKind::Assign { target, value } => (target, value),
                StmtKind::Def { name, defaults, body } => {
                    plan.close(&mut open);
                    let ops = defs.ops(body).filter(|_| {
                        defaults.iter().all(|default| defs.ops(default) == Some(0))
                    });
                    defs.macro_ops.insert(name, ops);
                    defs.macros.insert(name, Names::of(defaults.iter().chain([body])));
                    continue;
                }
                StmtKind::Other(exprs) => {
                    plan.close(&mut open);
                    if defs.reach(&Names::of(exprs)).include {
                        break;
                    }
                    continue;
                }
            };
            let names = Names::of([value]);
            let reach = defs.reach(&names);
            if reach.include {
                break;
            }
            let function = reach.function;
            if reach.barrier {
                plan.close(&mut open);
            } else {
                let mut reads: Vec<&str> = reach.names.into_iter().collect();
                if !reads.contains(&target.as_str()) {
                    reads.push(target);
                }
                reads.sort_unstable();
                open.push(Node {
                    start: stmt.start,
                    end: stmt.end,
                    target: target.clone(),
                    reads: reads
                        .into_iter()
                        .map(|name| Read { name: name.to_string(), from: None })
                        .collect(),
                    deps: Vec::new(),
                    ops: defs.ops(value),
                    heavy: reach.heavy,
                });
            }
            if function {
                defs.functions.insert(target, names);
            } else {
                defs.functions.remove(target.as_str());
            }
        }
        plan.close(&mut open);
        plan
    }

    /// End the run of statements in `open`, keeping it when it has something to run side by side.
    fn close(&mut self, open: &mut Vec<Node>) {
        let mut nodes = std::mem::take(open);
        let Some(last) = nodes.iter().rposition(|n| n.heavy) else {
            return;
        };
        nodes.truncate(last + 1);
        // What comes before the first slow statement is cheaper to run in order.
        let first = nodes.iter().position(|n| n.heavy).unwrap_or(last);
        nodes.drain(..first);

        let mut writer: HashMap<String, usize> = HashMap::new();
        // Slow statements on the longest chain ending at each one.
        let mut chain = vec![0usize; nodes.len()];
        for i in 0..nodes.len() {
            let node = &mut nodes[i];
            for read in &mut node.reads {
                read.from = writer.get(&read.name).copied();
                node.deps.extend(read.from);
            }
            node.deps.sort_unstable();
            node.deps.dedup();
            let before = node.deps.iter().map(|&d| chain[d]).max().unwrap_or(0);
            chain[i] = before + usize::from(node.heavy);
            writer.insert(node.target.clone(), i);
        }
        let heavy = nodes.iter().filter(|n| n.heavy).count();
        if heavy > chain.iter().copied().max().unwrap_or(0) {
            self.regions.push(Region { nodes });
        }
    }

    /// Take the region that starts at token `pos`.
    pub(crate) fn take_region(&mut self, pos: usize) -> Option<Region> {
        let i = self
            .regions
            .iter()
            .position(|r| r.nodes.first().is_some_and(|n| n.start == pos))?;
        Some(self.regions.remove(i))
    }
}

/// Threads for one script: `SCULTA_THREADS`, or one per core. `1` runs everything in order.
pub(crate) fn threads() -> usize {
    std::env::var("SCULTA_THREADS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from))
}

/// The parser recurses, so workers get the stack a main thread usually has.
const STACK_BYTES: usize = 8 << 20;

/// How a statement went.
pub(crate) enum Step {
    Done,
    /// It needs more of the earlier statements to finish first.
    Later,
    /// It has to run in order.
    Failed,
}

struct Queue {
    ready: BinaryHeap<Reverse<usize>>,
    /// Unfinished dependencies of each statement.
    waiting: Vec<usize>,
    /// Statements that said [`Step::Later`], to try again when another one finishes.
    parked: Vec<usize>,
    running: usize,
    finished: usize,
    /// First statement that failed: nothing after it matters.
    limit: usize,
}

struct Pool<'a, F> {
    queue: Mutex<Queue>,
    changed: Condvar,
    readers: &'a [Vec<usize>],
    run: F,
}

impl<F: Fn(usize) -> Step + Sync> Pool<'_, F> {
    fn lock(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn work(&self) {
        let mut queue = self.lock();
        loop {
            let next = queue.ready.peek().map(|r| r.0).filter(|&i| i < queue.limit);
            let Some(i) = next else {
                if queue.running == 0 {
                    return;
                }
                queue = self
                    .changed
                    .wait(queue)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            };
            queue.ready.pop();
            queue.running += 1;
            let finished = queue.finished;
            drop(queue);
            // The statement runs again in order after a panic, and panics on the caller's thread.
            let step = catch_unwind(AssertUnwindSafe(|| (self.run)(i))).unwrap_or(Step::Failed);
            queue = self.lock();
            queue.running -= 1;
            match step {
                Step::Done => {
                    queue.finished += 1;
                    let parked = std::mem::take(&mut queue.parked);
                    queue.ready.extend(parked.into_iter().map(Reverse));
                    for &reader in &self.readers[i] {
                        queue.waiting[reader] -= 1;
                        if queue.waiting[reader] == 0 {
                            queue.ready.push(Reverse(reader));
                        }
                    }
                }
                // The first unfinished statement never says so: something else can run.
                Step::Later if queue.finished == finished => queue.parked.push(i),
                Step::Later => queue.ready.push(Reverse(i)),
                Step::Failed => queue.limit = queue.limit.min(i),
            }
            self.changed.notify_all();
        }
    }
}

/// Run every node after its dependencies on up to `threads` threads, this one included.
/// Returns how many nodes from the start finished: all of them, unless one failed.
pub(crate) fn run_graph(
    nodes: &[Node],
    readers: &[Vec<usize>],
    threads: usize,
    run: impl Fn(usize) -> Step + Sync,
) -> usize {
    let waiting: Vec<usize> = nodes.iter().map(|n| n.deps.len()).collect();
    let ready = (0..nodes.len()).filter(|&i| waiting[i] == 0).map(Reverse).collect();
    let pool = Pool {
        queue: Mutex::new(Queue {
            ready,
            waiting,
            parked: Vec::new(),
            running: 0,
            finished: 0,
            limit: nodes.len(),
        }),
        changed: Condvar::new(),
        readers,
        run,
    };
    let helpers = threads.min(nodes.iter().filter(|n| n.heavy).count()).saturating_sub(1);
    std::thread::scope(|scope| {
        for _ in 0..helpers {
            // With fewer threads than asked for, the others do the work.
            let _ = std::thread::Builder::new()
                .stack_size(STACK_BYTES)
                .spawn_scoped(scope, || pool.work());
        }
        pool.work();
    });
    let limit = pool.lock().limit;
    limit
}
