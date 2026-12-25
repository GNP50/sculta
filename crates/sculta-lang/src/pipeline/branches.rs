//! Runs independent pieces of a script side by side, each in its own branch of the scene, and
//! replays their results in script order. The pieces are the statements that
//! [`crate::parallel::Plan`] found, or the items of one list.
//!
//! A piece that fails, or whose outcome could differ from a sequential run, is thrown away and runs
//! again in order with everything after it. Errors therefore read as they always did.

use super::{
    is_reserved_constant, Interpreter, NameOnlyMaterial, Val, MAX_JOIN_BYTES, MAX_MACRO_CALLS,
    MAX_TOTAL_COMP_STEPS,
};
use super::eval::Env;
use crate::ast::{Call, Expr, Function, Stmt};
use crate::lexer::Name;
use crate::parallel::{run_graph, Kind, Node, Plan, Read, Region, Step};
use sculta_core::boolean::with_tool_nudge_report;
use sculta_core::scene::{BranchEffects, OpIds, PartEntry, Renumber};
use sculta_core::threads::{map_ranges, Helpers};
use sculta_core::{PolyMesh, Scene};
use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::Instant;

/// Value of a statement's target afterwards, with the part of that name.
struct Output {
    value: Value,
    part: Option<PartEntry>,
    /// Holds operation ids past those its statement took from the scene's counter.
    past_counter: bool,
}

enum Value {
    /// The variable is unset: its name means the part.
    Part,
    Other(Val),
}

/// The rest of what a statement did.
struct Done {
    effects: BranchEffects,
    new_part: bool,
    comp_steps: usize,
    macro_calls: usize,
    join_bytes: usize,
    name_only_mats: HashMap<String, NameOnlyMaterial>,
    consumed_reads: Vec<String>,
    refined_reads: Vec<String>,
    bare_selector: Option<(usize, String, String)>,
}

/// Variables that only one item sees.
type Bindings = Vec<(Name, Val)>;

/// What a node of the region runs.
enum Work<'a> {
    Statements(&'a [Stmt]),
    Items(&'a dyn ItemWork),
}

/// Evaluates the items of a list.
pub(super) trait ItemWork: Sync {
    /// Loop variables of item `i`. `None` when they cannot be bound.
    fn bindings(&self, i: usize) -> Option<Bindings>;
    fn eval(&self, interpreter: &mut Interpreter<'_>, i: usize) -> Result<Val, String>;
}

struct Run<'a, 'p> {
    region: &'a Region,
    work: Work<'a>,
    main: &'a Interpreter<'p>,
    base_op: u32,
    outputs: Vec<Mutex<Option<Output>>>,
    done: Vec<OnceLock<Done>>,
    /// Readers of each output that have not finished.
    readers_left: Vec<AtomicUsize>,
    /// Next statement with the same target.
    replaced_by: Vec<Option<usize>>,
    /// Whether another statement relied on the expected number of operation ids of each one.
    ops_assumed: Vec<AtomicBool>,
}

fn lock(slot: &Mutex<Option<Output>>) -> MutexGuard<'_, Option<Output>> {
    slot.lock().unwrap_or_else(PoisonError::into_inner)
}

fn any_mesh_id(mesh: &PolyMesh, test: &impl Fn(u32) -> bool) -> bool {
    let mut last = None;
    mesh.faces.iter().any(|f| last.replace(f.op_id) != Some(f.op_id) && test(f.op_id))
}

/// Whether an operation id in `val` passes `test`.
fn any_id(val: &Val, test: &impl Fn(u32) -> bool) -> bool {
    match val {
        Val::Mesh(m) => any_mesh_id(m, test),
        Val::List(items) => items.iter().any(|v| any_id(v, test)),
        _ => false,
    }
}

/// A variable or part a statement reads.
struct Input<'a> {
    name: &'a Name,
    var: Option<Val>,
    /// A loop variable of the item.
    bound: bool,
    part: Option<PartEntry>,
}

fn renumber_val(val: Val, renumber: &mut Renumber) -> Val {
    match val {
        Val::Mesh(m) => Val::Mesh(renumber.mesh(m)),
        Val::List(items) if items.iter().any(Val::contains_mesh) => {
            Val::List(items.into_iter().map(|v| renumber_val(v, renumber)).collect())
        }
        other => other,
    }
}

impl Run<'_, '_> {
    /// What statement `i` reads, and whether that holds ids past the counter.
    fn inputs(&self, i: usize) -> Option<(Vec<Input<'_>>, bool)> {
        let main = self.main;
        let mut bindings = match &self.work {
            Work::Statements(_) => Vec::new(),
            Work::Items(items) => items.bindings(i)?,
        };
        let mut past_counter = false;
        let mut inputs = Vec::with_capacity(self.region.nodes[i].reads.len());
        for read in &self.region.nodes[i].reads {
            let bound = bindings.iter().position(|(name, _)| *name == read.name);
            let (var, part) = match read.from {
                Some(from) => {
                    let slot = lock(&self.outputs[from]);
                    let out = slot.as_ref()?;
                    past_counter |= out.past_counter;
                    let var = match &out.value {
                        Value::Part => None,
                        Value::Other(v) => Some(v.clone()),
                    };
                    (var, out.part.clone())
                }
                None => {
                    let var = match bound {
                        Some(n) => Some(bindings.swap_remove(n).1),
                        None => main.env.var(&read.name).cloned(),
                    };
                    let part = main.scene.shared_part(&read.name.text);
                    let newer = |id| id > self.base_op;
                    past_counter |= var.as_ref().is_some_and(|v| any_id(v, &newer))
                        || part.as_ref().is_some_and(|p| any_mesh_id(p.mesh(), &newer));
                    (var, part)
                }
            };
            inputs.push(Input { name: &read.name, var, bound: bound.is_some(), part });
        }
        Some((inputs, past_counter))
    }

    /// Operation ids that the statements before `i` take, when known.
    fn ops_before(&self, i: usize) -> Option<Vec<u32>> {
        (0..i)
            .map(|k| {
                if self.done[k].get().is_none() && self.region.nodes[k].ops.is_some() {
                    self.ops_assumed[k].store(true, Ordering::SeqCst);
                }
                // Looked up after leaving the mark: a statement that ends now sees it or is seen.
                self.done[k]
                    .get()
                    .map(|d| d.effects.ops_used)
                    .or(self.region.nodes[k].ops)
            })
            .collect()
    }

    /// Evaluate statement `i`.
    fn eval(&self, i: usize) -> Step {
        self.try_eval(i).unwrap_or(Step::Failed)
    }

    /// `None` when the statement has to run in order instead.
    fn try_eval(&self, i: usize) -> Option<Step> {
        let node = &self.region.nodes[i];
        let main = self.main;
        let (mut inputs, past_counter) = self.inputs(i)?;
        let old_part = |inputs: &[Input<'_>]| {
            let input = inputs.iter().find(|input| Some(input.name) == node.target.as_ref())?;
            input.part.clone()
        };
        let old = old_part(&inputs);
        // New ids could repeat those in the inputs, which matters to booleans: use real ids.
        let mut real = None;
        let first_op = if past_counter {
            let Some(used) = self.ops_before(i) else {
                return Some(Step::Later);
            };
            let ids = OpIds::new(self.base_op, used);
            let first = ids.real_first(i);
            let renumber = real.insert(Renumber::to_real(ids));
            for input in &mut inputs {
                input.part = input.part.take().map(|p| renumber.part(p));
                input.var = input.var.take().map(|v| renumber_val(v, renumber));
            }
            first
        } else {
            OpIds::first(self.base_op, i)?
        };
        let read_part = old_part(&inputs);

        let mut scene = main.scene.branch(first_op);
        let mut env = main.env.without_vars();
        for Input { name, var, bound, part } in inputs {
            if bound {
                env.bind(name, var);
            } else {
                env.set(name, var);
            }
            if let Some(part) = part {
                scene.adopt_part(&name.text, part);
            }
        }
        let mut interpreter = main.fork(&mut scene, env);
        let (value, nudges) = with_tool_nudge_report(|| match (&self.work, &node.target) {
            (Work::Statements(stmts), Some(target)) => {
                interpreter.run_stmt(&stmts[node.stmt])?;
                Ok(interpreter.env.set(target, None))
            }
            (Work::Items(items), _) => items.eval(&mut interpreter, i).map(Some),
            (Work::Statements(_), None) => Ok::<_, String>(None),
        })
        .ok()?;
        // The caller of the whole script reports these together.
        if !nudges.is_empty() {
            return None;
        }
        let comp_steps = interpreter.comp_steps;
        let macro_calls = interpreter.macro_calls;
        let join_bytes = MAX_JOIN_BYTES - interpreter.join_bytes_left;
        let name_only_mats = std::mem::take(&mut interpreter.name_only_mats);
        let consumed_reads = std::mem::take(&mut interpreter.consumed_reads);
        let refined_reads = std::mem::take(&mut interpreter.refined_reads);
        let bare_selector = interpreter.last_stmt_bare_selector.take();
        drop(interpreter);

        let target = node.target.as_ref().map_or("", |name| &name.text);
        let part = scene.shared_part(target);
        let new_part = match (&part, &read_part) {
            (Some(new), Some(old)) => !new.is_same(old),
            (part, _) => part.is_some(),
        };
        let effects = scene.into_effects(target, first_op);
        let used = effects.ops_used;
        let mut value = match value {
            Some(val) => Value::Other(val),
            None if part.is_some() => Value::Part,
            None => return None,
        };
        let out_of_room = |id| id >= first_op + OpIds::STRIDE;
        if used >= OpIds::STRIDE
            || matches!(&value, Value::Other(v) if any_id(v, &out_of_room))
            || part.as_ref().is_some_and(|p| any_mesh_id(p.mesh(), &out_of_room))
        {
            return None;
        }
        let mut part = if new_part { part } else { old };
        if let Some(real) = real {
            let mut back = real.back(i);
            if new_part {
                part = part.map(|p| back.part(p));
            }
            if let Value::Other(val) = value {
                value = Value::Other(renumber_val(val, &mut back));
            }
        }
        let past = |id| {
            OpIds::split(self.base_op, id).is_some_and(|(k, n)| {
                let taken = if k == i { Some(used) } else { self.done[k].get().map(|d| d.effects.ops_used) };
                taken.is_none_or(|taken| n > taken)
            })
        };
        let past_counter = part.as_ref().is_some_and(|p| any_mesh_id(p.mesh(), &past))
            || matches!(&value, Value::Other(v) if any_id(v, &past));
        *lock(&self.outputs[i]) = Some(Output { value, part, past_counter });
        let _ = self.done[i].set(Done {
            effects,
            new_part,
            comp_steps,
            macro_calls,
            join_bytes,
            name_only_mats,
            consumed_reads,
            refined_reads,
            bare_selector,
        });
        if self.ops_assumed[i].load(Ordering::SeqCst) && node.ops != Some(used) {
            return None;
        }
        for &dep in &node.deps {
            if self.readers_left[dep].fetch_sub(1, Ordering::AcqRel) == 1 {
                self.drop_if_replaced(dep);
            }
        }
        Some(Step::Done)
    }

    /// Free the output of `i`, whose readers have all finished, when nothing needs it any more.
    fn drop_if_replaced(&self, i: usize) {
        // The next assignment of a name reads its old value, so it has finished too.
        let next = self.replaced_by[i].and_then(|n| self.done[n].get());
        if let (Some(next), Some(done)) = (next, self.done[i].get()) {
            if next.new_part || !done.new_part {
                *lock(&self.outputs[i]) = None;
            }
        }
    }
}

/// Below this a list is evaluated in order: starting threads would take as long.
const MIN_MICROS: f64 = 400.0;

/// The nodes of a region that can be kept, from the first on.
struct Finished {
    keep: usize,
    done: Vec<Done>,
    outputs: Vec<Option<Output>>,
    ids: OpIds,
}

/// What some expressions can reach.
pub(super) struct Reach {
    names: Vec<Name>,
    heavy: bool,
}

/// Walks expressions, following the functions that variables hold.
struct Visit<'a, 'p> {
    interpreter: &'a Interpreter<'p>,
    /// Names met, by number.
    seen: &'a mut HashMap<u32, Name>,
    /// Functions met, each once.
    functions: &'a mut Vec<Arc<Function>>,
    heavy: &'a mut bool,
}

impl Visit<'_, '_> {
    fn function(&mut self, function: &Arc<Function>) {
        if !self.functions.iter().any(|f| Arc::ptr_eq(f, function)) {
            self.functions.push(Arc::clone(function));
        }
    }

    /// Follow a string: `fn="name"` calls the macro of that name.
    fn text(&mut self, text: &str) {
        let env = &self.interpreter.env;
        if let Some(function) = env.names.id(text).and_then(|id| env.function(id)) {
            self.function(function);
        }
    }

    fn call(&mut self, call: &Call, piped: bool) -> bool {
        if let Some(function) = self.interpreter.env.function(call.name.id as usize) {
            self.function(function);
            return true;
        }
        let kind = Kind::of_call(&call.name.text, piped);
        *self.heavy |= kind == Kind::Heavy;
        kind != Kind::Barrier
    }

    /// False when `expr` can do more than compute a value.
    fn expr(&mut self, expr: &Expr) -> bool {
        let env = &self.interpreter.env;
        let known = match expr {
            Expr::Name { name, .. } => {
                if self.seen.insert(name.id, name.clone()).is_none() {
                    if let Some(function) = env.function(name.id as usize) {
                        self.function(function);
                    }
                    match env.var(name) {
                        Some(Val::Lambda(function)) => self.function(function),
                        Some(Val::Str(text)) => self.text(text),
                        Some(list @ Val::List(_)) if list.contains_function() => return false,
                        _ => {}
                    }
                }
                true
            }
            Expr::Literal(Val::Str(text)) => {
                self.text(text);
                true
            }
            Expr::Call(call) => self.call(call, false),
            Expr::Piped(pipe) => pipe.ops.iter().all(|op| self.call(op, true)),
            _ => true,
        };
        let mut pure = known;
        expr.for_each_child(&mut |child| pure = pure && self.expr(child));
        pure
    }
}

impl Interpreter<'_> {
    /// Find what can run side by side, when there are threads for it.
    pub(super) fn plan(&mut self, stmts: &[Stmt]) {
        if sculta_core::threads::limit() > 1 && self.scene.can_branch() {
            self.plan = Plan::new(stmts);
        }
    }

    /// Run the planned statements that start at `stmts[first]` and return how many ran: 0 when
    /// there are none, or when the first one has to run in order.
    pub(super) fn run_planned_region(&mut self, stmts: &[Stmt], first: usize) -> usize {
        if !self.include_stack.is_empty() {
            return 0;
        }
        let Some(region) = self.plan.take_region(first) else {
            return 0;
        };
        let count = region.nodes.len();
        let max_stmts = self.scene.max_statements;
        let fits = max_stmts == 0 || self.stmts + count <= max_stmts;
        let refused = |name: &str| is_reserved_constant(name) || self.scene.is_instance_name(name);
        if !fits || !self.scene.can_branch() || region.nodes.iter().filter_map(|n| n.target.as_ref()).any(|name| refused(&name.text)) {
            return 0;
        }

        let helpers = Helpers::borrow(region.nodes.iter().filter(|n| n.heavy).count() - 1);
        let finished = self.run_region(&region, Work::Statements(stmts), &helpers);
        drop(helpers);
        let mut renumber = Renumber::to_real(finished.ids);
        let keep = finished.keep;
        for ((node, done), out) in region.nodes.iter().zip(finished.done).zip(finished.outputs) {
            let Some(target) = &node.target else {
                continue;
            };
            self.stmts += 1;
            self.last_stmt_bare_selector.clone_from(&done.bare_selector);
            let (value, part) = match out {
                Some(out) => (Some(out.value), out.part.filter(|_| done.new_part)),
                None => (None, None),
            };
            if done.new_part && part.is_none() {
                self.scene.merge_replaced();
            }
            self.merge_done(&target.text, part, done, &mut renumber);
            match value {
                Some(Value::Part) => {
                    self.env.set(target, None);
                }
                Some(Value::Other(val)) => {
                    self.env.set(target, Some(renumber_val(val, &mut renumber)));
                }
                None => {}
            }
        }
        keep
    }

    /// Evaluate the items of a list side by side and add their values to `out`. Returns how many
    /// were, from the first on: the caller evaluates the others in order. `exprs` are the
    /// expressions of all items.
    pub(super) fn run_items(
        &mut self,
        exprs: &[&Expr],
        count: usize,
        work: &dyn ItemWork,
        out: &mut Vec<Val>,
    ) -> usize {
        if count < 2 || sculta_core::threads::limit() < 2 || !self.scene.can_branch() {
            return 0;
        }
        // What the items cost the last time says more than their text.
        let id = std::ptr::from_ref(exprs[0]) as usize;
        let cost = self.item_micros.get(&id).copied();
        if cost.is_some_and(|micros| micros * (count as f64) < MIN_MICROS) {
            return 0;
        }
        let Some(reach) = self.reach(exprs).filter(|reach| reach.heavy) else {
            self.item_micros.insert(id, 0.0);
            return 0;
        };
        let helpers = Helpers::borrow(count - 1);
        if helpers.count() == 0 {
            return 0;
        }
        let start = Instant::now();
        let nodes = (0..count).map(|_| Node {
            stmt: 0,
            target: None,
            reads: reach.names.iter().map(|name| Read { name: name.clone(), from: None }).collect(),
            deps: Vec::new(),
            ops: None,
            heavy: true,
        });
        let region = Region { nodes: nodes.collect() };
        let finished = self.run_region(&region, Work::Items(work), &helpers);
        let threads = (helpers.count() + 1).min(count);
        let micros = start.elapsed().as_secs_f64() * 1e6;
        self.item_micros.insert(id, micros * threads as f64 / count as f64);
        let mut renumber = Renumber::to_real(finished.ids);
        for (mut done, item) in finished.done.into_iter().zip(finished.outputs) {
            self.consumed_reads.append(&mut done.consumed_reads);
            self.refined_reads.append(&mut done.refined_reads);
            self.merge_done("", None, done, &mut renumber);
            if let Some(Output { value: Value::Other(val), .. }) = item {
                out.push(renumber_val(val, &mut renumber));
            }
        }
        finished.keep
    }

    /// Call `work` on ranges that cover `0..len`, on as many threads as are free, and return the
    /// results in order. `None` when `function` can do more than compute, or when a range fails:
    /// the caller then does everything in order.
    pub(super) fn run_ranges<T: Send>(
        &mut self,
        function: &Arc<Function>,
        len: usize,
        work: impl Fn(&mut Interpreter<'_>, Range<usize>) -> Result<T, String> + Sync,
    ) -> Option<Vec<T>> {
        /// About what the shortest lambdas take.
        const NANOS_PER_CALL: usize = 250;
        if sculta_core::threads::limit() < 2 || !self.scene.can_branch() {
            return None;
        }
        let call = Expr::Lambda(Arc::clone(function));
        let reach = self.reach(&[&call]).filter(|reach| !reach.heavy)?;
        let main = &*self;
        let parts = map_ranges(len, len * NANOS_PER_CALL / 1000, |range| {
            let mut scene = main.scene.branch(main.scene.op_counter());
            for name in &reach.names {
                if let Some(part) = main.scene.shared_part(&name.text) {
                    scene.adopt_part(&name.text, part);
                }
            }
            let mut interpreter = main.fork(&mut scene, main.env.clone());
            let result = work(&mut interpreter, range).ok()?;
            let used = (
                interpreter.comp_steps,
                interpreter.macro_calls,
                MAX_JOIN_BYTES - interpreter.join_bytes_left,
            );
            drop(interpreter);
            // Lambdas have no reason to make meshes: let the ordinary run number them.
            (scene.op_counter() == main.scene.op_counter()).then_some((result, used))
        });
        let (mut results, mut steps, mut calls, mut bytes) = (Vec::new(), 0, 0, 0);
        for part in parts {
            let (result, used) = part?;
            results.push(result);
            steps += used.0;
            calls += used.1;
            bytes += used.2;
        }
        if self.comp_steps + steps > MAX_TOTAL_COMP_STEPS
            || self.macro_calls + calls > MAX_MACRO_CALLS
            || bytes > self.join_bytes_left
        {
            return None;
        }
        self.comp_steps += steps;
        self.macro_calls += calls;
        self.join_bytes_left -= bytes;
        Some(results)
    }

    /// Run `region` and find how much of it can be kept.
    fn run_region(&self, region: &Region, work: Work<'_>, helpers: &Helpers) -> Finished {
        let count = region.nodes.len();
        let mut readers: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut replaced_by = vec![None; count];
        for (i, node) in region.nodes.iter().enumerate() {
            for &dep in &node.deps {
                readers[dep].push(i);
            }
            let old = node.reads.iter().find(|r| Some(&r.name) == node.target.as_ref());
            if let Some(from) = old.and_then(|r| r.from) {
                replaced_by[from] = Some(i);
            }
        }
        let base_op = self.scene.op_counter();
        let run = Run {
            region,
            work,
            main: self,
            base_op,
            outputs: (0..count).map(|_| Mutex::new(None)).collect(),
            done: (0..count).map(|_| OnceLock::new()).collect(),
            readers_left: readers.iter().map(|r| AtomicUsize::new(r.len())).collect(),
            replaced_by,
            ops_assumed: (0..count).map(|_| AtomicBool::new(false)).collect(),
        };
        let finished = run_graph(&region.nodes, &readers, helpers, |i| run.eval(i));
        let Run { outputs, done, replaced_by, .. } = run;
        let mut outputs: Vec<Option<Output>> = outputs
            .into_iter()
            .map(|slot| slot.into_inner().unwrap_or_else(PoisonError::into_inner))
            .collect();
        let mut done: Vec<Done> = done
            .into_iter()
            .take(finished)
            .map_while(OnceLock::into_inner)
            .collect();
        let keep = self.mergeable(&done, &outputs, &replaced_by);
        let ids = OpIds::new(base_op, done.iter().map(|d| d.effects.ops_used));
        done.truncate(keep);
        outputs.truncate(keep);
        Finished { keep, done, outputs, ids }
    }

    /// Account for a finished node and replay what it did to the scene.
    fn merge_done(
        &mut self,
        target: &str,
        part: Option<PartEntry>,
        done: Done,
        renumber: &mut Renumber,
    ) {
        self.comp_steps += done.comp_steps;
        self.macro_calls += done.macro_calls;
        self.join_bytes_left -= done.join_bytes;
        for (name, mat) in done.name_only_mats {
            self.name_only_mats.entry(name).or_insert(mat);
        }
        self.scene.merge(target, part, done.effects, renumber);
    }

    /// An interpreter for `scene` that goes on where this one is, with nothing counted yet.
    fn fork<'s>(&self, scene: &'s mut Scene, env: Env) -> Interpreter<'s> {
        Interpreter {
            outer_level: self.outer_level,
            macro_depth: self.macro_depth,
            bool_read_depth: self.bool_read_depth,
            current_target: self.current_target.clone(),
            ..Interpreter::new(scene, env, self.current_dir.clone())
        }
    }

    /// Everything evaluating `exprs` can read now, or `None` when they can do more than compute.
    fn reach(&self, exprs: &[&Expr]) -> Option<Reach> {
        let mut seen: HashMap<u32, Name> = HashMap::new();
        let mut functions: Vec<Arc<Function>> = Vec::new();
        let mut heavy = false;
        let mut visit = Visit { interpreter: self, seen: &mut seen, functions: &mut functions, heavy: &mut heavy };
        if !exprs.iter().all(|expr| visit.expr(expr)) {
            return None;
        }
        let mut next = 0;
        while let Some(function) = functions.get(next).map(Arc::clone) {
            next += 1;
            let mut visit = Visit { interpreter: self, seen: &mut seen, functions: &mut functions, heavy: &mut heavy };
            let defaults = function.params.iter().filter_map(|p| p.default.as_ref());
            if !defaults.chain([&function.body]).all(|expr| visit.expr(expr)) {
                return None;
            }
        }
        Some(Reach { names: seen.into_values().collect(), heavy })
    }

    /// How many statements from the start can be kept.
    fn mergeable(
        &self,
        done: &[Done],
        outputs: &[Option<Output>],
        replaced_by: &[Option<usize>],
    ) -> usize {
        let mut steps = self.comp_steps;
        let mut calls = self.macro_calls;
        let mut bytes = self.join_bytes_left;
        let within = done
            .iter()
            .position(|d| {
                steps += d.comp_steps;
                calls += d.macro_calls;
                let left = bytes.checked_sub(d.join_bytes);
                bytes = left.unwrap_or(0);
                steps > MAX_TOTAL_COMP_STEPS || calls > MAX_MACRO_CALLS || left.is_none()
            })
            .unwrap_or(done.len());
        // A result that was freed is needed when the statement that replaced it is not kept.
        let lost = (0..within)
            .any(|i| outputs[i].is_none() && replaced_by[i].is_none_or(|next| next >= within));
        if lost { 0 } else { within }
    }
}
