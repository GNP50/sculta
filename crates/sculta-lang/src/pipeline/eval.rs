//! Runs the syntax tree: statements, operators, comprehensions and calls of macros and lambdas.
//! The functions and pipe operations themselves are in the parent module.

#[cfg(not(target_arch = "wasm32"))]
use super::branches;
use super::{
    apply_slice, attach_topic_usage_hint, check_allowed_kwargs, check_finite, collect_hull_points,
    collect_merge_meshes, comparison_detail, edit_distance, eval_comparison, is_bare_selector_kw,
    is_boolean_op, is_inplace_refinement_op, is_reserved_constant, is_sketch_pipe_op,
    is_smooth_boolean_op, merge_mesh_list, val_is_truthy, ArgNames, CachedChecks, Interpreter, KwArgs,
    Val, MAX_BATCH_POINTS, MAX_COMP_ITERS, MAX_JOIN_BYTES, MAX_LAMBDA_EVALS, MAX_MACRO_CALLS,
    MAX_MACRO_DEPTH, MAX_PARSE_DEPTH, MAX_TOTAL_COMP_STEPS,
};
use crate::ast::{Arg, Call, Compare, Comprehension, Expr, Function, Index, IndexStep, Stmt, StmtKind};
use crate::lexer::{ArithOp, CmpOp, Name, Names, Pos, BASE_LEVEL};
use crate::math::NumberFn;
use crate::pipe_expr;
use crate::syntax::depth_error;
use sculta_core::math::Vec3;
use sculta_core::selector::FaceSelector;
use sculta_core::{PolyMesh, Scene};
use std::sync::Arc;

/// Variables and macros, by the number of their name.
#[derive(Clone, Default)]
pub(super) struct Env {
    pub(super) names: Arc<Names>,
    vars: Vec<Option<Val>>,
    /// Variables that are now parameters or loop variables, innermost last.
    locals: Vec<u32>,
    #[expect(clippy::rc_buffer, reason = "a def adds to it in place")]
    macros: Arc<Vec<Option<Arc<Function>>>>,
}

/// Put `value` at `id`, growing the table if the name is new. Returns the old value.
fn put<T>(table: &mut Vec<Option<T>>, id: usize, value: Option<T>) -> Option<T> {
    if id >= table.len() {
        table.resize_with(id + 1, || None);
    }
    std::mem::replace(&mut table[id], value)
}

impl Env {
    pub(super) fn new(names: Names) -> Self {
        Self { names: Arc::new(names), ..Self::default() }
    }

    /// The same names and macros without variables.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn without_vars(&self) -> Self {
        Self {
            names: Arc::clone(&self.names),
            vars: vec![None; self.names.len()],
            locals: self.locals.clone(),
            macros: Arc::clone(&self.macros),
        }
    }

    pub(super) fn var(&self, name: &Name) -> Option<&Val> {
        self.vars.get(name.id as usize)?.as_ref()
    }

    pub(super) fn set(&mut self, name: &Name, value: Option<Val>) -> Option<Val> {
        put(&mut self.vars, name.id as usize, value)
    }

    /// Bind a parameter or loop variable until [`Env::unbind`].
    pub(super) fn bind(&mut self, name: &Name, value: Option<Val>) -> Option<Val> {
        self.locals.push(name.id);
        self.set(name, value)
    }

    fn unbind(&mut self, name: &Name, before: Option<Val>) {
        self.locals.pop();
        self.set(name, before);
    }

    pub(super) fn function(&self, id: usize) -> Option<&Arc<Function>> {
        self.macros.get(id)?.as_ref()
    }

    pub(super) fn forget(&mut self, name: &str) {
        if let Some(var) = self.names.id(name).and_then(|id| self.vars.get_mut(id)) {
            *var = None;
        }
    }

    /// Keep only the numbers that the scene remembers between evaluations.
    pub(super) fn reset_vars(&mut self, scene: &Scene) {
        self.vars.clear();
        for (name, &value) in scene.scalars() {
            let name = match self.names.id(name) {
                Some(id) => id,
                None => Arc::make_mut(&mut self.names).intern(name).id as usize,
            };
            put(&mut self.vars, name, Some(Val::Num(value)));
        }
    }

    fn var_names(&self) -> impl Iterator<Item = &str> {
        let set = self.vars.iter().enumerate().filter(|(_, v)| v.is_some());
        set.map(|(id, _)| self.names.text(id))
    }
}

/// A value with what is known about it when it is a mesh.
struct Tracked {
    val: Val,
    certs: Option<(bool, bool)>,
    /// The mesh itself records `certs`.
    stamped: bool,
    checks: CachedChecks,
}

impl Tracked {
    fn plain(val: Val) -> Self {
        Self { val, certs: None, stamped: false, checks: (None, None) }
    }

    /// The value alone. A mesh nobody else holds takes the certificates with it.
    fn into_val(mut self) -> Val {
        if let (false, Val::Mesh(m), Some((si, manifold))) = (self.stamped, &mut self.val, self.certs) {
            if let Some(inner) = Arc::get_mut(m) {
                inner.add_certificates(si, manifold);
            }
        }
        self.val
    }
}

impl Interpreter<'_> {
    pub(super) fn run_stmts(&mut self, stmts: &[Stmt]) -> Result<(), String> {
        let mut next = 0;
        while let Some(stmt) = stmts.get(next) {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let ran = self.run_planned_region(stmts, next);
                if ran > 0 {
                    next += ran;
                    continue;
                }
            }
            self.stmts += 1;
            let max_stmts = self.scene.max_statements;
            if max_stmts > 0 && self.stmts > max_stmts {
                return Err(format!(
                    "script exceeds maximum statement limit ({max_stmts}). \
                     Use list comprehensions, at=[...], inst(), or split across multiple eval calls"
                ));
            }
            self.run_stmt(stmt)?;
            next += 1;
        }
        Ok(())
    }

    pub(super) fn run_stmt(&mut self, stmt: &Stmt) -> Result<(), String> {
        self.last_stmt_bare_selector = None;
        self.current_target = None;
        self.pending_group = None;
        self.consumed_reads.clear();
        self.refined_reads.clear();
        match &stmt.kind {
            StmtKind::Assign { target, value } => self.run_assign(target, value, stmt.line),
            StmtKind::Def { name, function } => {
                let macros = Arc::make_mut(&mut self.env.macros);
                put(macros, name.id as usize, Some(Arc::clone(function)));
                Ok(())
            }
            StmtKind::Assert(assert) => {
                self.run_assert(&assert.check, assert.message.as_ref(), stmt.line)
            }
            StmtKind::Expr(expr) => self.run_expr(expr, stmt.line),
            StmtKind::Invalid(message) => Err(message.clone()),
        }
    }

    fn run_assign(&mut self, target: &Name, value: &Expr, line: usize) -> Result<(), String> {
        let name = &*target.text;
        if is_reserved_constant(name) {
            return Err(format!("line {line}: cannot assign to built-in constant '{name}'"));
        }
        self.current_target = Some(name.to_string());
        let result = self.eval_tracked(value)?;
        if let Some(id) = value.as_name().filter(|id| is_bare_selector_kw(id)) {
            if matches!(&result.val, Val::Str(s) | Val::BareAxis(s) if s == id) {
                self.last_stmt_bare_selector = Some((line, name.to_string(), id.to_string()));
            }
        }
        let is_local = name.starts_with('_');
        if !is_local && matches!(result.val, Val::Mesh(_)) {
            self.commit_part(name, result, line)?;
            // From here on the name means the winding-corrected mesh that the scene holds.
            self.env.set(target, None);
            return Ok(());
        }
        let stored = match result.into_val() {
            Val::Num(n) => {
                if !is_local && n.is_finite() {
                    self.scene.set_scalar(name.to_string(), n);
                }
                Val::Num(n)
            }
            Val::List(items) if !is_local && items.iter().any(Val::contains_mesh) => {
                let existing = if self.scene.has_part(name) {
                    format!("; the earlier part '{name}' is still in the scene and will be exported")
                } else {
                    String::new()
                };
                self.scene.push_warning(format!(
                    "line {line}: '{name}' holds a list of meshes, which is not a scene part and is not exported; use '{name} = union([...])' for one part, or name it '_{name}' if it is a helper{existing}"
                ));
                Val::List(items)
            }
            other => other,
        };
        self.env.set(target, Some(stored));
        Ok(())
    }

    /// Store the mesh of a statement as a part of the scene.
    fn commit_part(
        &mut self,
        name: &str,
        result: Tracked,
        line: usize,
    ) -> Result<(), String> {
        let Tracked { val: Val::Mesh(mesh), certs, stamped, checks } = result else {
            return Ok(());
        };
        let mesh = Arc::unwrap_or_clone(mesh);
        let ctx = || format!("line {line}");
        if checks == (None, None) {
            self.scene.set_part_certified_stamped(name, mesh, certs, stamped)
        } else {
            self.scene.set_part_with_checks(name, mesh, certs, checks).map(|_| ())
        }
        .map_err(|e| self.map_scene_err(&ctx(), e))?;
        if let Some((group, pivot)) = self.pending_group.take() {
            self.scene
                .set_part_group(name, &group)
                .map_err(|e| self.map_scene_err(&ctx(), e))?;
            if let Some(pivot) = pivot {
                self.scene
                    .set_group_pivot(&group, pivot)
                    .map_err(|e| self.map_scene_err(&ctx(), e))?;
            }
        }
        crate::bare_expr::mark_provenance(
            self.scene,
            name,
            std::mem::take(&mut self.consumed_reads),
            std::mem::take(&mut self.refined_reads),
        );
        Ok(())
    }

    fn run_expr(&mut self, expr: &Expr, line: usize) -> Result<(), String> {
        let result = self.eval_tracked(expr)?;
        match &result.val {
            // A single standalone mesh in an empty scene is the implicit result.
            Val::Mesh(_) if self.scene.last_part_name().is_none() => {
                self.pending_group = None;
                self.commit_part("result", result, line)
            }
            Val::Mesh(_) => {
                let head = match expr {
                    // Reading an existing part does not create geometry.
                    Expr::Name { name, .. } if self.scene.has_part(&name.text) => {
                        return Ok(());
                    }
                    Expr::Piped(pipe) => pipe
                        .head
                        .as_name()
                        .filter(|id| !id.starts_with('_'))
                        .map(|id| (id, &*pipe.ops[0].name.text, pipe.ops.len() > 1)),
                    _ => None,
                };
                Err(crate::bare_expr::discarded_expr_error(line, head))
            }
            Val::List(items) if items.iter().any(Val::contains_mesh) => Err(format!(
                "line {line}: standalone mesh list would be discarded. Assign it to a variable or combine it with 'part = union([...])'."
            )),
            _ => Ok(()),
        }
    }

    fn run_assert(
        &mut self,
        check: &Expr,
        message: Option<&Expr>,
        line: usize,
    ) -> Result<(), String> {
        let ctx = format!("line {line}: assert");
        let (ok, detail) = if let Expr::Compare(cmp) = check {
            let mut failed = None;
            self.compare(cmp, &|_| ctx.clone(), &mut |op, a, b| {
                failed.get_or_insert_with(|| comparison_detail(op, a, b));
            })?;
            (failed.is_none(), failed.unwrap_or_default())
        } else {
            let ok = self.eval(check)?.as_bool(&ctx)?;
            (ok, "condition evaluated to false".to_string())
        };
        let message = match message {
            Some(expr) => Some(self.eval(expr)?.as_str(&ctx)?.to_string()),
            None => None,
        };
        if ok {
            return Ok(());
        }
        let typed = crate::LangError::InvariantViolation {
            context: format!("line {line}"),
            part: "assert".to_string(),
            reason: message.map_or(detail.clone(), |m| format!("{m} ({detail})")),
        };
        let msg = typed.to_string();
        self.invariant_err = Some(typed);
        Err(msg)
    }

    /// Evaluate `expr`, keeping what is known about its mesh for the operation that takes it.
    fn eval_tracked(&mut self, expr: &Expr) -> Result<Tracked, String> {
        match expr {
            Expr::Piped(pipe) => self.eval_pipe(&pipe.head, &pipe.ops),
            Expr::Name { name, line } => {
                let val = self.read(name, *line)?;
                let checks = match &val {
                    Val::Mesh(m) => self.scene.part_checks_for_arc(&name.text, m),
                    _ => None,
                };
                Ok(Tracked { checks: checks.unwrap_or((None, None)), ..Tracked::plain(val) })
            }
            Expr::Choice(parts) => {
                let [then, cond, other] = &**parts;
                let chosen = if self.eval_truth(cond)? { then } else { other };
                self.eval_tracked(chosen)
            }
            Expr::Call(call) if call.math.is_none() => self.eval_call_tracked(call, false),
            _ => Ok(Tracked::plain(self.eval(expr)?)),
        }
    }

    fn eval_truth(&mut self, expr: &Expr) -> Result<bool, String> {
        Ok(val_is_truthy(&self.eval(expr)?))
    }

    pub(super) fn eval(&mut self, expr: &Expr) -> Result<Val, String> {
        match expr {
            Expr::Literal(val) => Ok(val.clone()),
            Expr::Name { name, line } => self.read(name, *line),
            Expr::Call(call) => match &call.math {
                Some(math) => self.eval_math(call, *math),
                None => Ok(self.eval_call_tracked(call, false)?.into_val()),
            },
            Expr::Paren(inner) => self.eval(inner),
            Expr::Tuple(items) => self.eval_tuple(items),
            Expr::List(items) => self.eval_list(items),
            Expr::Comprehension(comp) => self.eval_comprehension(comp),
            Expr::Lambda(function) => Ok(Val::Lambda(Arc::clone(function))),
            Expr::Index(index) => self.eval_index(index),
            Expr::Sign(sign) => {
                let val = self.eval(&sign.value)?;
                match val {
                    val if !sign.negative => Ok(val),
                    Val::Num(n) => Ok(Val::Num(-n)),
                    Val::Str(s) | Val::BareAxis(s) if matches!(&*s, "x" | "y" | "z") => {
                        Ok(Val::Str(format!("-{s}")))
                    }
                    other => Ok(Val::Num(-other.as_num(&format!("line {}: unary '-'", sign.line))?)),
                }
            }
            Expr::Power(power) => {
                let (a, b) = (self.eval(&power.sides[0])?, self.eval(&power.sides[1])?);
                let ctx = || format!("line {}: '**'", power.line);
                let (a, b) = numbers(&a, &b, ctx)?;
                finite(a.powf(b), ctx)
            }
            Expr::Arith(arith) => {
                let mut val = self.eval(&arith.first)?;
                for (op, line, operand) in &arith.rest {
                    let operand = self.eval(operand)?;
                    val = self.arith(*op, val, operand, *line)?;
                }
                Ok(val)
            }
            Expr::Compare(cmp) => self.eval_compare(cmp),
            Expr::Not(value) => Ok(Val::Bool(!self.eval_truth(value)?)),
            Expr::And(items) => {
                for item in items {
                    if !self.eval_truth(item)? {
                        return Ok(Val::Bool(false));
                    }
                }
                Ok(Val::Bool(true))
            }
            Expr::Or(items) => {
                for item in items {
                    if self.eval_truth(item)? {
                        return Ok(Val::Bool(true));
                    }
                }
                Ok(Val::Bool(false))
            }
            Expr::Choice(_) | Expr::Piped(_) => {
                Ok(self.eval_tracked(expr)?.into_val())
            }
        }
    }

    /// Three numbers take no memory of their own.
    fn eval_tuple(&mut self, items: &[Expr]) -> Result<Val, String> {
        let [a, b, c] = items else {
            return self.eval_list(items);
        };
        if items.iter().any(|item| matches!(item, Expr::Piped(_) | Expr::List(_) | Expr::Tuple(_))) {
            return self.eval_list(items);
        }
        Ok(match (self.eval(a)?, self.eval(b)?, self.eval(c)?) {
            (Val::Num(a), Val::Num(b), Val::Num(c)) => Val::Num3([a, b, c]),
            (a, b, c) => Val::list(vec![a, b, c]),
        })
    }

    fn eval_list(&mut self, items: &[Expr]) -> Result<Val, String> {
        let mut out = Vec::with_capacity(items.len());
        #[cfg(not(target_arch = "wasm32"))]
        if items.iter().any(|item| match item {
            Expr::Call(call) => call.math.is_none(),
            item => matches!(item, Expr::Piped(_)),
        }) {
            let exprs: Vec<&Expr> = items.iter().collect();
            self.run_items(&exprs, items.len(), &ListItems(items), &mut out);
        }
        for item in &items[out.len()..] {
            out.push(self.eval(item)?);
        }
        Ok(Val::list(out))
    }

    fn eval_compare(&mut self, cmp: &Compare) -> Result<Val, String> {
        let mut all = true;
        self.compare(cmp, &|line| format!("line {line}: comparison"), &mut |_, _, _| all = false)?;
        Ok(Val::Bool(all))
    }

    /// Evaluate every comparison of `cmp` and call `fails` with those that do not hold.
    fn compare(
        &mut self,
        cmp: &Compare,
        ctx: &dyn Fn(u32) -> String,
        fails: &mut dyn FnMut(CmpOp, &Val, &Val),
    ) -> Result<(), String> {
        let mut a = self.eval(&cmp.first)?;
        for (op, line, value) in &cmp.rest {
            let b = self.eval(value)?;
            // Finite numbers cannot fail, so only other values pay for the text of the error.
            let ctx = match (&a, &b) {
                (Val::Num(a), Val::Num(b)) if a.is_finite() && b.is_finite() => String::new(),
                _ => ctx(*line),
            };
            if !eval_comparison(*op, &a, &b, &ctx)? {
                fails(*op, &a, &b);
            }
            a = b;
        }
        Ok(())
    }

    /// Value of a name on its own.
    fn read(&mut self, name: &Name, line: u32) -> Result<Val, String> {
        let id = &*name.text;
        if let Some(val) = self.env.var(name) {
            let val = val.clone();
            if self.bool_read_depth > 0
                && self.scene.has_part(id)
                && !self.env.locals.contains(&name.id)
            {
                self.consumed_reads.push(id.to_string());
            }
            return Ok(val);
        }
        if let Some(mesh) = self.scene.try_get_part(id) {
            if self.bool_read_depth > 0 {
                self.consumed_reads.push(id.to_string());
            }
            return Ok(Val::Mesh(Arc::clone(mesh)));
        }
        if let Some(function) = self.env.function(name.id as usize) {
            return Ok(Val::Lambda(Arc::clone(function)));
        }
        if matches!(id, "x" | "y" | "z") {
            return Ok(Val::BareAxis(id.to_string()));
        }
        if is_bare_selector_kw(id) {
            return Ok(Val::Str(id.to_string()));
        }
        Err(format!("line {line}: unknown identifier '{id}'{}", self.unknown_name_hint(id)))
    }

    fn unknown_name_hint(&self, id: &str) -> String {
        let parts = self.scene.part_names();
        let lower = id.to_lowercase();
        let best = self
            .env
            .var_names()
            .chain(parts.iter().map(String::as_str))
            .map(|k| (edit_distance(&lower, &k.to_lowercase()), k))
            .min();
        match best {
            Some((d, k)) if d <= 2.max(id.len() / 3) => format!(" (did you mean '{k}'?)"),
            _ if id.starts_with('_') => {
                " (`_`-prefixed names are local to a single eval and are not saved to the scene)"
                    .into()
            }
            _ => String::new(),
        }
    }

    fn arith(&mut self, op: ArithOp, lhs: Val, rhs: Val, line: u32) -> Result<Val, String> {
        let ctx = || format!("line {line}: arithmetic");
        match (op, lhs, rhs) {
            // `"book_" + n` joins strings (and numbers) so a palette macro can
            // mint a distinct material name per colour (#445). `-` never joins.
            (ArithOp::Add, l @ Val::Str(_), r) | (ArithOp::Add, l, r @ Val::Str(_)) => {
                let ctx = ctx();
                let mut text = l.into_concat_text(&ctx)?;
                let suffix = r.into_concat_text(&ctx)?;
                self.join_bytes_left = self
                    .join_bytes_left
                    .checked_sub(text.len().saturating_add(suffix.len()))
                    .ok_or_else(|| {
                        format!("{ctx}: string joins exceed {MAX_JOIN_BYTES} bytes per evaluation")
                    })?;
                text.push_str(&suffix);
                Ok(Val::Str(text))
            }
            (ArithOp::Add, l, r) if l.list_len().is_some() || r.list_len().is_some() => {
                match (l.into_list(), r.into_list()) {
                    (Some(xs), Some(ys)) => {
                        pipe_expr::concat_lists(xs.into_vec(), &ys, MAX_BATCH_POINTS, &ctx())
                            .map(Val::list)
                    }
                    _ => Err(format!("{}: '+' requires two numbers or two lists", ctx())),
                }
            }
            (op, l, r) => {
                let (a, b) = numbers(&l, &r, ctx)?;
                let by_zero = || format!("{}: '{}' by zero", ctx(), op.symbol());
                let v = match op {
                    ArithOp::Add => a + b,
                    ArithOp::Sub => a - b,
                    ArithOp::Mul => a * b,
                    ArithOp::Div => a / b,
                    ArithOp::FloorDiv => pipe_expr::floored_div(a, b).ok_or_else(by_zero)?,
                    ArithOp::Rem => pipe_expr::floored_rem(a, b).ok_or_else(by_zero)?,
                };
                finite(v, ctx)
            }
        }
    }

    fn eval_index(&mut self, index: &Index) -> Result<Val, String> {
        let mut val = self.eval(&index.base)?;
        for step in &index.steps {
            val = self.eval_index_step(val, step)?;
        }
        Ok(val)
    }

    /// A number between brackets.
    fn eval_bound(&mut self, expr: Option<&Expr>, line: u32) -> Result<Option<i64>, String> {
        let Some(expr) = expr else {
            return Ok(None);
        };
        let n = match self.eval(expr)? {
            Val::Num(n) => n,
            other => other.as_num(&format!("line {line}: list index"))?,
        };
        if !n.is_finite() || n.fract() != 0.0 || n.abs() > 1e12 {
            return Err(format!("line {line}: list index must be an integer, got {n}"));
        }
        Ok(Some(n as i64))
    }

    fn eval_index_step(&mut self, val: Val, step: &IndexStep) -> Result<Val, String> {
        let line = step.line;
        let first = self.eval_bound(step.at.as_ref(), line)?;
        if let Some((stop, by)) = step.slice.as_deref() {
            let stop = self.eval_bound(stop.as_ref(), line)?;
            let by = self.eval_bound(by.as_ref(), line)?.unwrap_or(1);
            if by == 0 {
                return Err(format!("line {line}: slice step cannot be zero"));
            }
            return apply_slice(val, first, stop, by, line as usize);
        }
        let at = first.ok_or_else(|| format!("line {line}: missing list index"))?;
        let resolve = |len: usize, kind: &str| {
            let resolved = if at < 0 { len as i64 + at } else { at };
            usize::try_from(resolved).ok().filter(|&i| i < len).ok_or_else(|| {
                format!("line {line}: index {at} out of range for {kind} of length {len}")
            })
        };
        let kind = match val {
            Val::List(items) => {
                let i = resolve(items.len(), "list")?;
                return Ok(items[i].clone());
            }
            Val::Num3(items) => return Ok(Val::Num(items[resolve(items.len(), "list")?])),
            Val::Str(s) => {
                let i = resolve(s.chars().count(), "string")?;
                return Ok(Val::Str(s.chars().nth(i).into_iter().collect()));
            }
            Val::Num(_) => "number",
            Val::Bool(_) => "boolean",
            Val::BareAxis(_) => "axis",
            Val::Mesh(_) => "mesh",
            Val::Lambda(_) => "function",
        };
        Err(format!(
            "line {line}: cannot index into {kind} with [...] (only lists, tuples and strings are indexable)"
        ))
    }

    fn eval_comprehension(&mut self, comp: &Comprehension) -> Result<Val, String> {
        let mut out = Vec::new();
        self.eval_clauses(comp, 0, &mut out)?;
        Ok(Val::list(out))
    }

    /// Run the loops of `comp` from number `depth` on.
    fn eval_clauses(
        &mut self,
        comp: &Comprehension,
        depth: usize,
        out: &mut Vec<Val>,
    ) -> Result<(), String> {
        let ctx = || format!("line {}: list comprehension", comp.line);
        let Some(clause) = comp.clauses.get(depth) else {
            self.comp_steps += 1;
            if self.comp_steps > MAX_TOTAL_COMP_STEPS {
                return Err(format!(
                    "{}: total list comprehension iterations exceed limit ({MAX_TOTAL_COMP_STEPS}). \
                     Reduce nested comprehension size, use array()/radial()/inst(), or split across eval calls",
                    ctx()
                ));
            }
            out.push(self.eval(&comp.item)?);
            return Ok(());
        };
        let items = match &clause.items {
            Expr::Call(call) if &*call.name.text == "range" => {
                let (pos, kw) = self.eval_args(&call.args)?;
                pipe_expr::expand_range(pos, !kw.is_empty(), MAX_COMP_ITERS, &ctx())?
                    .into_iter()
                    .collect()
            }
            items => pipe_expr::expect_comp_list(self.eval(items)?, MAX_COMP_ITERS, &ctx())?,
        };
        let names = &clause.targets.names;
        let count = items.len();
        #[cfg(target_arch = "wasm32")]
        let first = 0;
        #[cfg(not(target_arch = "wasm32"))]
        let mut first = 0;
        // Outer loops have fewer, longer items.
        #[cfg(not(target_arch = "wasm32"))]
        if depth == 0 {
            let mut lists = Vec::new();
            let inner = comp.clauses[1..].iter().map(|clause| &clause.items);
            let filters = comp.clauses.iter().flat_map(|clause| &clause.filters);
            let exprs: Vec<&Expr> =
                std::iter::once(&comp.item).chain(inner).chain(filters).collect();
            let work = LoopItems { comp, items: &items, ctx: ctx() };
            first = self.run_items(&exprs, count, &work, &mut lists);
            for list in lists {
                if let Val::List(list) = list {
                    out.extend(list);
                }
            }
        }
        let before: Vec<Option<Val>> = names.iter().map(|n| self.env.bind(n, None)).collect();
        let mut result = Ok(());
        for (i, item) in items.into_iter().enumerate().skip(first) {
            result = if clause.targets.unpack {
                pipe_expr::unpack_comp_item(item, names.len(), i, count, &ctx()).map(|values| {
                    for (name, value) in names.iter().zip(values) {
                        self.env.set(name, Some(value));
                    }
                })
            } else {
                self.env.set(&names[0], Some(item));
                Ok(())
            }
            .and_then(|()| self.eval_round(comp, depth, out));
            if result.is_err() {
                break;
            }
        }
        for (name, value) in names.iter().zip(before) {
            self.env.unbind(name, value);
        }
        result
    }

    /// Run what loop `depth` of `comp` contains, once its variables are bound.
    fn eval_round(
        &mut self,
        comp: &Comprehension,
        depth: usize,
        out: &mut Vec<Val>,
    ) -> Result<(), String> {
        for filter in &comp.clauses[depth].filters {
            if !self.eval_truth(filter)? {
                return Ok(());
            }
        }
        self.eval_clauses(comp, depth + 1, out)
    }

    fn eval_args(&mut self, args: &[Arg]) -> Result<(Vec<Val>, KwArgs), String> {
        let mut pos = Vec::with_capacity(args.len());
        let mut kw = KwArgs::default();
        for arg in args {
            let val = self.eval(&arg.value)?;
            match &arg.key {
                Some(key) => kw.0.push((Arc::clone(&key.text), val)),
                None => pos.push(val),
            }
        }
        Ok((pos, kw))
    }

    /// Arguments of `call`, noting the parts that a boolean takes apart.
    fn eval_call_args(&mut self, call: &Call) -> Result<(Vec<Val>, KwArgs), String> {
        self.check_level(call.at)?;
        let name = &*call.name.text;
        let is_bool = is_boolean_op(name) || is_smooth_boolean_op(name);
        self.bool_read_depth += usize::from(is_bool);
        let args = self.eval_args(&call.args);
        self.bool_read_depth -= usize::from(is_bool);
        args
    }

    /// A function of numbers, without collecting its arguments. Anything else, errors included,
    /// goes to the function itself.
    fn eval_math(&mut self, call: &Call, math: NumberFn) -> Result<Val, String> {
        self.check_level(call.at)?;
        let mut numbers = [0.0; NumberFn::MAX_ARGS];
        for (i, arg) in call.args.iter().enumerate() {
            let val = self.eval(&arg.value)?;
            let Val::Num(n) = val else {
                let mut pos: Vec<Val> = numbers[..i].iter().copied().map(Val::Num).collect();
                pos.push(val);
                for arg in &call.args[i + 1..] {
                    pos.push(self.eval(&arg.value)?);
                }
                return self.call_by_name(call, pos, KwArgs::default(), false);
            };
            numbers[i] = n;
        }
        let numbers = &numbers[..call.args.len()];
        let result = math.call(numbers);
        if result.is_finite() {
            return Ok(Val::Num(result));
        }
        let pos = numbers.iter().copied().map(Val::Num).collect();
        self.call_by_name(call, pos, KwArgs::default(), false)
    }

    /// `piped` is whether an operation follows, which takes the certificates apart from the mesh.
    fn eval_call_tracked(&mut self, call: &Call, piped: bool) -> Result<Tracked, String> {
        let name = &*call.name.text;
        let (pos, kw) = self.eval_call_args(call)?;
        if is_inplace_refinement_op(name) {
            if let Some(source) = ArgNames(&call.args).pos(0) {
                if self.scene.has_part(source) {
                    self.refined_reads.push(source.to_string());
                }
            }
        }
        let val = self.call_by_name(call, pos, kw, piped)?;
        let fresh = self.last_fresh_certs.take().filter(|_| matches!(val, Val::Mesh(_)));
        Ok(Tracked {
            certs: fresh.map(|(si, manifold, _)| (si, manifold)),
            stamped: fresh.is_some_and(|(_, _, stamped)| stamped),
            ..Tracked::plain(val)
        })
    }

    fn call_by_name(
        &mut self,
        call: &Call,
        pos: Vec<Val>,
        kw: KwArgs,
        piped: bool,
    ) -> Result<Val, String> {
        let name = &*call.name.text;
        self.last_fresh_certs = None;
        match self.env.function(call.name.id as usize).map(Arc::clone) {
            Some(function) => self.call_macro(name, &function, pos, kw, call.at),
            None => {
                let line = call.at.line as usize;
                self.eval_builtin(name, pos, kw, ArgNames(&call.args), line, piped)
            }
        }
        .map_err(|err| attach_topic_usage_hint(name, err))
    }

    fn eval_pipe(&mut self, head: &Expr, ops: &[Call]) -> Result<Tracked, String> {
        let head_name = head.as_name();
        // `certs` and `checks` are what the head, or the operation before, knows about `cur`.
        let Tracked { val: mut cur, mut certs, mut stamped, mut checks } = match head {
            Expr::Call(call) if call.math.is_none() => self.eval_call_tracked(call, true)?,
            _ => Tracked::plain(self.eval(head)?),
        };
        let mut used_bool_op = false;
        let mut used_refine_op = false;
        for (i, op) in ops.iter().enumerate() {
            let name = &*op.name.text;
            let line = op.at.line as usize;
            used_bool_op |= is_boolean_op(name) || is_smooth_boolean_op(name);
            used_refine_op |= is_inplace_refinement_op(name);
            let (mut pos, kw) = self.eval_call_args(op)?;
            let known = (certs.take(), std::mem::take(&mut checks));
            let was_stamped = std::mem::take(&mut stamped);
            if let Some(function) = self.env.function(op.name.id as usize) {
                let function = Arc::clone(function);
                pos.insert(0, cur);
                cur = self.call_macro(name, &function, pos, kw, op.at)?;
                continue;
            }
            if is_sketch_pipe_op(name) {
                cur = self.apply_sketch_pipe_op(cur, name, pos, kw, line)?;
                continue;
            }
            let was_list = matches!(cur, Val::List(_));
            let no_args = op.args.is_empty();
            if was_list && no_args && name == "hull" {
                let ctx = format!("line {line}: | hull()");
                let mut pts = Vec::new();
                collect_hull_points(&cur, &mut pts, &ctx)?;
                let op_id = self.scene.next_op();
                let hull = sculta_core::ops::convex_hull_points(&pts, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                certs = Some((true, true));
                cur = Val::Mesh(Arc::new(hull));
                continue;
            }
            if was_list && no_args && name == "merge" {
                let ctx = format!("line {line}: | merge()");
                let mut meshes = Vec::new();
                collect_merge_meshes(&cur, &mut meshes, &ctx)?;
                cur = Val::Mesh(Arc::new(merge_mesh_list(&meshes, &ctx)?));
                continue;
            }
            let base = self.mesh_or_union(cur, &format!("line {line}: pipe into '{name}'"))?;
            if was_list && no_args && matches!(name, "add" | "union") {
                cur = Val::Mesh(base);
                continue;
            }
            let (in_certs, in_checks) = match head_name {
                Some(id) if i == 0 => (
                    self.scene.part_certificates_for_arc(id, &base),
                    self.scene.part_checks_for_arc(id, &base).unwrap_or((None, None)),
                ),
                _ => known,
            };
            let (mesh, new_certs, new_checks) = self.apply_pipe_op_certified(
                base, in_certs, in_checks, name, pos, kw, line, head_name, &op.args,
            )?;
            certs = new_certs;
            // These leave the recorded certificates valid.
            stamped = was_stamped
                && matches!(
                    name,
                    "mat" | "material" | "color" | "smooth" | "flat" | "pivot" | "decal_anchor"
                        | "anchor" | "group"
                );
            checks = new_checks;
            cur = Val::Mesh(Arc::new(mesh));
        }
        if let Some(id) = head_name.filter(|id| self.scene.has_part(id)) {
            if used_bool_op {
                self.consumed_reads.push(id.to_string());
            } else if used_refine_op {
                self.refined_reads.push(id.to_string());
            }
        }
        Ok(Tracked { val: cur, certs, stamped, checks })
    }

    /// Refuse an operand at `at` when the calls that led here nest too deep.
    fn check_level(&self, at: Pos) -> Result<(), String> {
        if self.outer_level + i64::from(at.level) > i64::from(MAX_PARSE_DEPTH) {
            return Err(depth_error(at.line as usize));
        }
        Ok(())
    }

    fn call_macro(
        &mut self,
        name: &str,
        function: &Function,
        pos: Vec<Val>,
        mut kw: KwArgs,
        at: Pos,
    ) -> Result<Val, String> {
        let ctx = format!("line {}: {name}()", at.line);
        if self.macro_depth >= MAX_MACRO_DEPTH {
            return Err(format!(
                "{ctx}: macro call depth exceeds limit ({MAX_MACRO_DEPTH}). \
                 Check for recursion or flatten nested def calls"
            ));
        }
        self.macro_calls += 1;
        if self.macro_calls > MAX_MACRO_CALLS {
            return Err(format!(
                "{ctx}: total macro calls exceed limit ({MAX_MACRO_CALLS}). \
                 Reuse one _proto mesh with at=[...] or inst() instead of calling a macro per copy"
            ));
        }
        let params = &function.params;
        if pos.len() > params.len() {
            return Err(format!(
                "{ctx}: takes at most {} positional argument(s), got {}",
                params.len(),
                pos.len()
            ));
        }
        if !kw.is_empty() {
            let allowed: Vec<&str> = params.iter().map(|p| &*p.name.text).collect();
            check_allowed_kwargs(&kw, &allowed, &ctx)?;
            if let Some(twice) = allowed[..pos.len()].iter().find(|&&p| kw.contains_key(p)) {
                return Err(format!(
                    "{ctx}: parameter '{twice}' passed both positionally and by keyword"
                ));
            }
        }
        let mut pos = pos.into_iter();
        self.enter_function(function, at, |this, shadowed| {
            for param in params {
                let val = if let Some(val) = pos.next().or_else(|| kw.remove(&param.name.text)) {
                    val
                } else if let Some(default) = &param.default {
                    this.eval(default)?
                } else {
                    return Err(format!(
                        "{ctx}: missing required argument '{}'",
                        param.name.text
                    ));
                };
                shadowed.push(this.env.bind(&param.name, Some(val)));
            }
            let Tracked { val, certs, stamped, .. } = this.eval_tracked(&function.body)?;
            this.last_fresh_certs = certs.map(|(si, manifold)| (si, manifold, stamped));
            Ok(val)
        })
    }

    /// Run `body` one call deeper, then give the parameters it bound their old values again.
    fn enter_function(
        &mut self,
        function: &Function,
        at: Pos,
        body: impl FnOnce(&mut Self, &mut Vec<Option<Val>>) -> Result<Val, String>,
    ) -> Result<Val, String> {
        let outer_level = self.outer_level;
        // The body's levels count from where it was written.
        self.outer_level += i64::from(at.level + BASE_LEVEL) - i64::from(function.level);
        self.macro_depth += 1;
        let mut shadowed = Vec::with_capacity(function.params.len());
        let result = body(self, &mut shadowed);
        // Backwards, in case a lambda has two parameters of the same name.
        while let Some(old) = shadowed.pop() {
            let param = &function.params[shadowed.len()];
            self.env.unbind(&param.name, old);
        }
        self.macro_depth -= 1;
        self.outer_level = outer_level;
        result
    }

    pub(super) fn resolve_callable(&self, val: &Val, ctx: &str) -> Result<Arc<Function>, String> {
        match val {
            Val::Lambda(function) => Ok(Arc::clone(function)),
            Val::Str(name) => {
                let function = self.env.names.id(name).and_then(|id| self.env.function(id));
                function.map(Arc::clone).ok_or_else(|| {
                    format!(
                        "{ctx}: fn=\"{name}\" is not a defined macro (pass a lambda like fn=(p, n) -> ... or define `def {name}(p, n) = ...`)"
                    )
                })
            }
            _ => Err(format!(
                "{ctx}: fn= expects a lambda like `(p, n) -> ...` or a `def` function name"
            )),
        }
    }

    /// What `fn=` gives for each corner of the `faces` of `mesh`: `(face, values)` in order.
    pub(super) fn eval_corners<T: Send>(
        &mut self,
        function: &Val,
        mesh: &PolyMesh,
        faces: Option<&FaceSelector>,
        ctx: &str,
        line: usize,
        convert: impl Fn(Val) -> Result<T, String> + Sync,
    ) -> Result<Vec<(usize, Vec<T>)>, String> {
        let function = self.resolve_callable(function, ctx)?;
        let mut faces = match faces {
            Some(selector) => selector.select(mesh),
            None => (0..mesh.faces.len()).collect(),
        };
        faces.retain(|&f| f < mesh.faces.len());
        faces.sort_unstable();
        faces.dedup();
        let corners: usize = faces.iter().map(|&f| mesh.faces[f].verts.len()).sum();
        if corners > MAX_LAMBDA_EVALS {
            return Err(format!(
                "{ctx}: fn= corner evaluation count exceeds limit ({MAX_LAMBDA_EVALS})"
            ));
        }
        let (normals, starts) = mesh.compute_corner_normals_flat();
        let point = |p: Vec3| Val::Num3([p.x, p.y, p.z]);
        let run = |this: &mut Interpreter<'_>, faces: &[usize]| {
            let mut out = Vec::with_capacity(faces.len());
            for &f in faces {
                let face_normal = mesh.face_normal(f);
                let mut values = Vec::with_capacity(mesh.faces[f].verts.len());
                for (corner, &v) in mesh.faces[f].verts.iter().enumerate() {
                    let normal = normals.get(starts[f] + corner).copied().unwrap_or(face_normal);
                    let args = [point(mesh.verts[v]), point(normal)];
                    values.push(convert(this.call_function(&function, args, line)?)?);
                }
                out.push((f, values));
            }
            Ok(out)
        };
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(parts) = self.run_ranges(&function, faces.len(), |this, range| run(this, &faces[range])) {
            return Ok(parts.into_iter().flatten().collect());
        }
        run(self, &faces)
    }

    /// Call a lambda, or a macro used as one, from an operation at `line`.
    pub(super) fn call_function(
        &mut self,
        function: &Function,
        args: impl IntoIterator<Item = Val>,
        line: usize,
    ) -> Result<Val, String> {
        if self.macro_depth >= MAX_MACRO_DEPTH {
            return Err(format!(
                "line {line}: lambda evaluation depth exceeds limit ({MAX_MACRO_DEPTH})"
            ));
        }
        let at = Pos { line: line as u32, ..Pos::default() };
        self.enter_function(function, at, |this, shadowed| {
            for (param, val) in function.params.iter().zip(args) {
                shadowed.push(this.env.bind(&param.name, Some(val)));
            }
            this.eval(&function.body)
        })
    }
}

/// Items of a list as written.
#[cfg(not(target_arch = "wasm32"))]
struct ListItems<'e>(&'e [Expr]);

#[cfg(not(target_arch = "wasm32"))]
impl branches::ItemWork for ListItems<'_> {
    fn bindings(&self, _: usize) -> Option<Vec<(Name, Val)>> {
        Some(Vec::new())
    }

    fn eval(&self, interpreter: &mut Interpreter<'_>, i: usize) -> Result<Val, String> {
        interpreter.eval(&self.0[i])
    }
}

/// Rounds of the first loop of a comprehension. Each one gives the list of its items.
#[cfg(not(target_arch = "wasm32"))]
struct LoopItems<'e> {
    comp: &'e Comprehension,
    items: &'e [Val],
    ctx: String,
}

#[cfg(not(target_arch = "wasm32"))]
impl branches::ItemWork for LoopItems<'_> {
    fn bindings(&self, i: usize) -> Option<Vec<(Name, Val)>> {
        let targets = &self.comp.clauses[0].targets;
        let item = self.items[i].clone();
        let values = if targets.unpack {
            let (want, count) = (targets.names.len(), self.items.len());
            pipe_expr::unpack_comp_item(item, want, i, count, &self.ctx).ok()?
        } else {
            vec![item]
        };
        Some(targets.names.iter().cloned().zip(values).collect())
    }

    fn eval(&self, interpreter: &mut Interpreter<'_>, _: usize) -> Result<Val, String> {
        let mut out = Vec::new();
        interpreter.eval_round(self.comp, 0, &mut out)?;
        Ok(Val::list(out))
    }
}

fn numbers(a: &Val, b: &Val, ctx: impl Fn() -> String) -> Result<(f64, f64), String> {
    match (a, b) {
        (Val::Num(a), Val::Num(b)) => Ok((*a, *b)),
        _ => {
            let ctx = ctx();
            Ok((a.as_num(&ctx)?, b.as_num(&ctx)?))
        }
    }
}

fn finite(v: f64, ctx: impl Fn() -> String) -> Result<Val, String> {
    if v.is_finite() {
        return Ok(Val::Num(v));
    }
    check_finite(v, &ctx()).map(Val::Num)
}
