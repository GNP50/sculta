//! Which statements of a script can run side by side, and the thread pool that runs them.
//!
//! [`Plan`] reads the syntax tree. A statement depends on the latest earlier assignment of every
//! name it can reach, through macros and stored lambdas too. Only assignments built from functions
//! known to touch nothing but their arguments qualify; any other statement is a barrier.

use crate::ast::{Arg, Call, Expr, Stmt, StmtKind};
use crate::lexer::Name;
use sculta_core::threads::Helpers;
use std::cell::RefCell;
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
    "linspace", "rev", "pow", "rand", "noise", "len", "sum", "range", "concat", "bezier", "nurbs", "bspline",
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
    "sweep", "text3d", "text", "gear", "bevel_gear", "worm", "conform", "scatter", "map_surface", "section_loops",
    "section_area", "swing_clear", "slide_clear",
];

/// `smooth(...)` and `flat(...)` written as calls without a mesh change the export settings.
const PIPE_ONLY: &[&str] = &["smooth", "flat"];

/// What calling a function that the script does not define means for the plan.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    Value,
    Light,
    Heavy,
    /// Touches the scene, or is not known.
    Barrier,
}

impl Kind {
    /// `piped` tells `mesh | smooth()` from `smooth()`.
    pub(crate) fn of_call(name: &str, piped: bool) -> Self {
        if !piped && PIPE_ONLY.contains(&name) {
            Kind::Barrier
        } else {
            Self::of(name)
        }
    }

    fn of(name: &str) -> Self {
        if VALUES.contains(&name) {
            Kind::Value
        } else if LIGHT.contains(&name) {
            Kind::Light
        } else if HEAVY.contains(&name) {
            Kind::Heavy
        } else {
            Kind::Barrier
        }
    }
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
    /// Position of the statement in the script.
    pub(crate) stmt: usize,
    /// Variable it assigns. A list item has none.
    pub(crate) target: Option<Name>,
    /// Every name the statement can read, its target included.
    pub(crate) reads: Vec<Read>,
    /// Statements it waits for, by position in the region.
    pub(crate) deps: Vec<usize>,
    /// Operation ids it is expected to take, when the text alone says so.
    pub(crate) ops: Option<u32>,
    pub(crate) heavy: bool,
}

#[derive(Debug)]
pub(crate) struct Read {
    pub(crate) name: Name,
    /// Statement of the region that assigns the value read; `None` when it is older.
    pub(crate) from: Option<usize>,
}

/// Names in an expression, not looking into the macros it calls.
#[derive(Default)]
struct Names<'a> {
    reads: Vec<&'a Name>,
    /// Functions called, and whether each is a pipe operation.
    calls: Vec<(&'a Name, bool)>,
    lambda: bool,
    /// Names passed as `fn=`: a string there names a macro.
    functions: Vec<&'a Name>,
    /// A `fn=` that is neither a name nor a lambda.
    other_function: bool,
}

impl<'a> Names<'a> {
    fn of(exprs: impl IntoIterator<Item = &'a Expr>) -> Self {
        let mut names = Self::default();
        exprs.into_iter().for_each(|e| names.visit(e));
        names
    }

    fn visit(&mut self, expr: &'a Expr) {
        match expr {
            Expr::Name { name, .. } => self.reads.push(name),
            Expr::Call(call) => self.call(call, false),
            Expr::Piped(pipe) => pipe.ops.iter().for_each(|op| self.call(op, true)),
            Expr::Lambda(_) => self.lambda = true,
            _ => {}
        }
        expr.for_each_child(&mut |child| self.visit(child));
    }

    fn call(&mut self, call: &'a Call, piped: bool) {
        self.calls.push((&call.name, piped));
        for arg in &call.args {
            if arg.key.as_ref().is_some_and(|key| &*key.text == "fn") {
                match &arg.value {
                    Expr::Name { name, .. } => self.functions.push(name),
                    Expr::Lambda(_) => {}
                    _ => self.other_function = true,
                }
            }
        }
    }
}

/// Everything evaluating an expression can reach.
#[derive(Default)]
struct Reach<'a> {
    names: HashMap<u32, &'a Name>,
    heavy: bool,
    /// Calls something that touches the scene, or that is not known.
    barrier: bool,
    /// Reads another file, which can define names this analysis cannot see.
    include: bool,
    /// The value can hold a function, whose names are looked up when it is called.
    function: bool,
}

/// Definitions in force at a point of the script, by the number of their name.
#[derive(Default)]
struct Definitions<'a> {
    macros: HashMap<u32, Names<'a>>,
    macro_ops: HashMap<u32, Option<u32>>,
    /// Variables that can hold a function.
    functions: HashMap<u32, Names<'a>>,
    kinds: RefCell<HashMap<u32, Kind>>,
}

impl<'a> Definitions<'a> {
    fn kind(&self, name: &Name) -> Kind {
        *self.kinds.borrow_mut().entry(name.id).or_insert_with(|| Kind::of(&name.text))
    }

    fn reach<'s>(&'s self, names: &'s Names<'a>) -> Reach<'a> {
        let mut out = Reach::default();
        let mut seen: HashSet<u32> = HashSet::new();
        let mut pending = vec![names];
        while let Some(names) = pending.pop() {
            out.function |= names.lambda;
            for &(name, piped) in &names.calls {
                if let Some(body) = self.macros.get(&name.id) {
                    if seen.insert(name.id) {
                        pending.push(body);
                    }
                    continue;
                }
                match self.kind(name) {
                    Kind::Heavy => out.heavy = true,
                    Kind::Light if !piped && PIPE_ONLY.contains(&&*name.text) => out.barrier = true,
                    Kind::Value | Kind::Light => {}
                    Kind::Barrier => {
                        out.barrier = true;
                        out.include |= &*name.text == "include";
                    }
                }
            }
            let known = |name: &&Name| {
                self.macros.contains_key(&name.id) || self.functions.contains_key(&name.id)
            };
            out.barrier |= names.other_function || !names.functions.iter().all(known);
            for &name in &names.reads {
                out.names.insert(name.id, name);
                for table in [&self.macros, &self.functions] {
                    if let Some(body) = table.get(&name.id) {
                        out.function = true;
                        if seen.insert(name.id) {
                            pending.push(body);
                        }
                    }
                }
            }
        }
        out
    }

    /// Operation ids an expression takes, or `None` when that depends on values.
    fn ops(&self, expr: &Expr) -> Option<u32> {
        let own = match expr {
            Expr::Call(call) => self.call_ops(call)?,
            Expr::Piped(pipe) => {
                pipe.ops.iter().map(|op| self.call_ops(op)).sum::<Option<u32>>()?
            }
            _ => 0,
        };
        let mut inside = Some(0);
        expr.for_each_child(&mut |child| {
            inside = inside.and_then(|n| Some(n + self.ops(child)?));
        });
        let certain = !matches!(
            expr,
            Expr::Lambda(_) | Expr::Comprehension(_) | Expr::Choice(_) | Expr::And(_) | Expr::Or(_)
        );
        inside.filter(|&n| certain || n == 0).map(|n| n + own)
    }

    /// Operation ids that `call` itself takes, without its arguments.
    fn call_ops(&self, call: &Call) -> Option<u32> {
        if let Some(&ops) = self.macro_ops.get(&call.name.id) {
            return ops;
        }
        if self.kind(&call.name) == Kind::Value {
            return Some(0);
        }
        match &call.args[..] {
            // The union of a list depends on its length.
            [Arg { value, .. }] if matches!(&*call.name.text, "add" | "union" | "merge") => {
                match value.unwrap_parens() {
                    Expr::Name { .. } | Expr::Call(_) | Expr::Piped(_) => Some(1),
                    _ => None,
                }
            }
            _ => Some(1),
        }
    }
}

impl Plan {
    pub(crate) fn new(stmts: &[Stmt]) -> Self {
        let mut plan = Self::default();
        let mut defs = Definitions::default();
        let mut open: Vec<Node> = Vec::new();
        for (i, stmt) in stmts.iter().enumerate() {
            let (target, value) = match &stmt.kind {
                StmtKind::Assign { target, value } => (target, value),
                StmtKind::Def { name, function } => {
                    plan.close(&mut open);
                    let defaults = || function.params.iter().filter_map(|p| p.default.as_ref());
                    let ops = defs
                        .ops(&function.body)
                        .filter(|_| defaults().all(|default| defs.ops(default) == Some(0)));
                    defs.macro_ops.insert(name.id, ops);
                    let names = Names::of(defaults().chain([&function.body]));
                    defs.macros.insert(name.id, names);
                    continue;
                }
                StmtKind::Assert(_) | StmtKind::Expr(_) => {
                    plan.close(&mut open);
                    let exprs = match &stmt.kind {
                        StmtKind::Assert(assert) => {
                            std::iter::once(&assert.check).chain(&assert.message).collect()
                        }
                        StmtKind::Expr(expr) => vec![expr],
                        _ => Vec::new(),
                    };
                    if defs.reach(&Names::of(exprs)).include {
                        break;
                    }
                    continue;
                }
                StmtKind::Invalid(_) => break,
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
                let mut names = reach.names;
                names.insert(target.id, target);
                let mut reads: Vec<&Name> = names.into_values().collect();
                reads.sort_unstable_by_key(|name| name.id);
                open.push(Node {
                    stmt: i,
                    target: Some(target.clone()),
                    reads: reads
                        .into_iter()
                        .map(|name| Read { name: name.clone(), from: None })
                        .collect(),
                    deps: Vec::new(),
                    ops: defs.ops(value),
                    heavy: reach.heavy,
                });
            }
            if function {
                defs.functions.insert(target.id, names);
            } else {
                defs.functions.remove(&target.id);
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

        let mut writer: HashMap<u32, usize> = HashMap::new();
        // Slow statements on the longest chain ending at each one.
        let mut chain = vec![0usize; nodes.len()];
        for i in 0..nodes.len() {
            let node = &mut nodes[i];
            for read in &mut node.reads {
                read.from = writer.get(&read.name.id).copied();
                node.deps.extend(read.from);
            }
            node.deps.sort_unstable();
            node.deps.dedup();
            let before = node.deps.iter().map(|&d| chain[d]).max().unwrap_or(0);
            chain[i] = before + usize::from(node.heavy);
            writer.extend(node.target.as_ref().map(|target| (target.id, i)));
        }
        let heavy = nodes.iter().filter(|n| n.heavy).count();
        if heavy > chain.iter().copied().max().unwrap_or(0) {
            self.regions.push(Region { nodes });
        }
    }

    /// Take the region that starts at statement `stmt`.
    pub(crate) fn take_region(&mut self, stmt: usize) -> Option<Region> {
        let i = self
            .regions
            .iter()
            .position(|r| r.nodes.first().is_some_and(|n| n.stmt == stmt))?;
        Some(self.regions.remove(i))
    }
}

/// The evaluator recurses, so workers get the stack a main thread usually has.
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
                queue = Helpers::lend(|| self.changed.wait(queue))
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

/// Run every node after its dependencies, on this thread and `helpers`.
/// Returns how many nodes from the start finished: all of them, unless one failed.
pub(crate) fn run_graph(
    nodes: &[Node],
    readers: &[Vec<usize>],
    helpers: &Helpers,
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
    std::thread::scope(|scope| {
        for _ in 0..helpers.count() {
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
