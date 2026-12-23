//! Runs the independent statements that [`crate::parallel::Plan`] found, each in its own branch of
//! the scene, and replays their results in script order.
//!
//! A statement that fails, or whose outcome could differ from a sequential run, is thrown away and
//! runs again in order with everything after it. Errors therefore read as they always did.

use super::{
    is_reserved_constant, NameOnlyMaterial, Parser, Tok, Val, MAX_JOIN_BYTES, MAX_MACRO_CALLS,
    MAX_TOTAL_COMP_STEPS,
};
use crate::parallel::{is_heavy, run_graph, threads, Plan, Region, Step};
use sculta_core::boolean::with_tool_nudge_report;
use sculta_core::scene::{BranchEffects, OpIds, PartEntry, Renumber};
use sculta_core::{PolyMesh, Scene};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

/// Plan the script, unless it obviously has nothing to run side by side.
pub(super) fn plan(toks: &Arc<[(Tok, usize)]>, scene: &Scene) -> Plan {
    let heavy = toks
        .iter()
        .filter(|(t, _)| matches!(t, Tok::Ident(name) if is_heavy(name)))
        .count();
    // `not` is an operator unless something has that name.
    let named_not = scene.get_scalar("not").is_some() || scene.get_part("not").is_ok();
    if heavy < 2 || threads() < 2 || !scene.can_branch() || named_not {
        return Plan::default();
    }
    crate::ast::parse(toks).map_or_else(Plan::default, |stmts| Plan::new(&stmts))
}

/// Value of a statement's target afterwards, with the part of that name.
struct Output {
    value: Value,
    part: Option<PartEntry>,
    /// Holds operation ids past those its statement took from the scene's counter.
    past_counter: bool,
}

enum Value {
    /// The mesh of the part.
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
    bare_selector: Option<(usize, String, String)>,
}

struct Run<'a, 'p> {
    region: &'a Region,
    parser: &'a Parser<'p>,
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
    name: &'a str,
    var: Option<Val>,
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
        let main = self.parser;
        let mut past_counter = false;
        let mut inputs = Vec::with_capacity(self.region.nodes[i].reads.len());
        for read in &self.region.nodes[i].reads {
            let (var, part) = match read.from {
                Some(from) => {
                    let slot = lock(&self.outputs[from]);
                    let out = slot.as_ref()?;
                    past_counter |= out.past_counter;
                    let var = match &out.value {
                        Value::Part => Val::Mesh(Arc::clone(out.part.as_ref()?.mesh())),
                        Value::Other(v) => v.clone(),
                    };
                    (Some(var), out.part.clone())
                }
                None => {
                    let var = main.vars.get(&read.name).cloned();
                    let part = main.scene.part_entry(&read.name);
                    let newer = |id| id > self.base_op;
                    past_counter |= var.as_ref().is_some_and(|v| any_id(v, &newer))
                        || part.as_ref().is_some_and(|p| any_mesh_id(p.mesh(), &newer));
                    (var, part)
                }
            };
            inputs.push(Input { name: &read.name, var, part });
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
        let main = self.parser;
        let (mut inputs, past_counter) = self.inputs(i)?;
        let old_part = |inputs: &[Input<'_>]| {
            let input = inputs.iter().find(|input| input.name == node.target)?;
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
        let mut vars = HashMap::with_capacity(inputs.len());
        for Input { name, var, part } in inputs {
            if let Some(var) = var {
                vars.insert(name.to_string(), var);
            }
            if let Some(part) = part {
                scene.adopt_part(name, part);
            }
        }
        let mut parser = Parser {
            toks: Arc::clone(&main.toks),
            pos: node.start,
            depth: 0,
            stmts: 0,
            comp_steps: 0,
            join_bytes_left: MAX_JOIN_BYTES,
            macro_depth: 0,
            macro_calls: 0,
            current_dir: main.current_dir.clone(),
            include_stack: Vec::new(),
            scene: &mut scene,
            vars,
            macros: main.macros.clone(),
            last_stmt_bare_selector: None,
            current_target: None,
            pending_group: None,
            bool_read_depth: 0,
            consumed_reads: Vec::new(),
            refined_reads: Vec::new(),
            invariant_err: None,
            name_only_mats: HashMap::new(),
            plan: Plan::default(),
        };
        let ((), nudges) = with_tool_nudge_report(|| parser.parse_stmt()).ok()?;
        // The caller of the whole script reports these together.
        if !nudges.is_empty() || parser.pos != node.end {
            return None;
        }
        let value = parser.vars.remove(&node.target)?;
        let comp_steps = parser.comp_steps;
        let macro_calls = parser.macro_calls;
        let join_bytes = MAX_JOIN_BYTES - parser.join_bytes_left;
        let name_only_mats = std::mem::take(&mut parser.name_only_mats);
        let bare_selector = parser.last_stmt_bare_selector.take();
        drop(parser);

        let part = scene.part_entry(&node.target);
        let new_part = match (&part, &read_part) {
            (Some(new), Some(old)) => !new.is_same(old),
            (part, _) => part.is_some(),
        };
        let effects = scene.into_effects(&node.target, first_op);
        let used = effects.ops_used;
        let out_of_room = |id| id >= first_op + OpIds::STRIDE;
        if used >= OpIds::STRIDE
            || any_id(&value, &out_of_room)
            || part.as_ref().is_some_and(|p| any_mesh_id(p.mesh(), &out_of_room))
        {
            return None;
        }
        let is_part = matches!((&value, &part), (Val::Mesh(m), Some(p)) if Arc::ptr_eq(m, p.mesh()));
        let mut value = if is_part { Value::Part } else { Value::Other(value) };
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

impl Parser<'_> {
    /// Run the planned statements that start here. False when there are none, or when the first
    /// one has to run in order.
    pub(super) fn run_planned_region(&mut self) -> bool {
        if !self.include_stack.is_empty() {
            return false;
        }
        let Some(region) = self.plan.take_region(self.pos) else {
            return false;
        };
        let count = region.nodes.len();
        let max_stmts = self.scene.max_statements;
        let fits = max_stmts == 0 || self.stmts + count <= max_stmts;
        let refused = |name: &str| is_reserved_constant(name) || self.scene.is_instance_name(name);
        if !fits || !self.scene.can_branch() || region.nodes.iter().any(|n| refused(&n.target)) {
            return false;
        }

        let mut readers: Vec<Vec<usize>> = vec![Vec::new(); count];
        let mut replaced_by = vec![None; count];
        for (i, node) in region.nodes.iter().enumerate() {
            for &dep in &node.deps {
                readers[dep].push(i);
            }
            if let Some(from) = node.reads.iter().find(|r| r.name == node.target).and_then(|r| r.from) {
                replaced_by[from] = Some(i);
            }
        }
        let base_op = self.scene.op_counter();
        let run = Run {
            region: &region,
            parser: self,
            base_op,
            outputs: (0..count).map(|_| Mutex::new(None)).collect(),
            done: (0..count).map(|_| OnceLock::new()).collect(),
            readers_left: readers.iter().map(|r| AtomicUsize::new(r.len())).collect(),
            replaced_by,
            ops_assumed: (0..count).map(|_| AtomicBool::new(false)).collect(),
        };
        let finished = run_graph(&region.nodes, &readers, threads(), |i| run.eval(i));
        let Run { outputs, done, replaced_by, .. } = run;
        let outputs: Vec<Option<Output>> = outputs
            .into_iter()
            .map(|slot| slot.into_inner().unwrap_or_else(PoisonError::into_inner))
            .collect();
        let done: Vec<Done> = done
            .into_iter()
            .take(finished)
            .map_while(OnceLock::into_inner)
            .collect();
        let keep = self.mergeable(&done, &outputs, &replaced_by);
        self.merge_statements(&region, base_op, keep, done, outputs);
        keep > 0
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

    fn merge_statements(
        &mut self,
        region: &Region,
        base_op: u32,
        keep: usize,
        done: Vec<Done>,
        outputs: Vec<Option<Output>>,
    ) {
        let ids = OpIds::new(base_op, done.iter().map(|d| d.effects.ops_used));
        let mut renumber = Renumber::to_real(ids);
        for ((node, done), out) in region.nodes.iter().zip(done).zip(outputs).take(keep) {
            self.stmts += 1;
            self.comp_steps += done.comp_steps;
            self.macro_calls += done.macro_calls;
            self.join_bytes_left -= done.join_bytes;
            self.last_stmt_bare_selector = done.bare_selector;
            for (name, mat) in done.name_only_mats {
                self.name_only_mats.entry(name).or_insert(mat);
            }
            let (value, part) = match out {
                Some(out) => (Some(out.value), out.part.filter(|_| done.new_part)),
                None => (None, None),
            };
            if done.new_part && part.is_none() {
                self.scene.merge_replaced();
            }
            self.scene.merge(&node.target, part, done.effects, &mut renumber);
            let value = match value {
                Some(Value::Part) => self
                    .scene
                    .get_part(&node.target)
                    .ok()
                    .map(|m| Val::Mesh(Arc::clone(m))),
                Some(Value::Other(val)) => Some(renumber_val(val, &mut renumber)),
                None => None,
            };
            if let Some(value) = value {
                self.vars.insert(node.target.clone(), value);
            }
            self.pos = node.end;
        }
    }
}
