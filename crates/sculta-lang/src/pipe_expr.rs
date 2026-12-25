//! Expression and list-comprehension helpers for `Sculta-Pipe`.

use crate::pipeline::{List, Val};

/// Normalizes `-0.0` to `0.0` so zero never prints or exports as `-0`.
pub(crate) fn no_negative_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

/// Python-compatible floored division `a // b` (`(a // b) * b + (a % b) == a`); `None` when `b == 0.0`.
pub(crate) fn floored_div(a: f64, b: f64) -> Option<f64> {
    if b == 0.0 {
        return None;
    }
    let rem = a % b;
    let mut div = (a - rem) / b;
    if rem != 0.0 && (b < 0.0) != (rem < 0.0) {
        div -= 1.0;
    }
    Some(no_negative_zero(div.round()))
}

/// `a % b` as in Python: remainder takes the sign of `b`, so `-1 % 3` is 2. `None` when `b` is 0.
pub(crate) fn floored_rem(a: f64, b: f64) -> Option<f64> {
    if b == 0.0 {
        return None;
    }
    let r = a % b;
    let r = if r != 0.0 && (r < 0.0) != (b < 0.0) {
        r + b
    } else {
        r
    };
    Some(no_negative_zero(r))
}

/// Whole signed integer helper for `range(start, stop, step)` bounds.
fn whole_int(v: f64, ctx: &str) -> Result<i64, String> {
    if v.is_finite() && v.fract() == 0.0 && v.abs() <= 1.0e9 {
        Ok(v as i64)
    } else {
        Err(format!(
            "{ctx}: range bounds/step must be finite whole integers (got {v})"
        ))
    }
}

/// Parses and expands `range(stop)` / `range(start, stop[, step])` for list comprehensions.
pub(crate) fn expand_range(
    pos: Vec<Val>,
    has_kw: bool,
    max_iters: usize,
    ctx: &str,
) -> Result<Vec<Val>, String> {
    if has_kw {
        return Err(format!("{ctx}: range() accepts positional arguments only"));
    }
    let (start, stop, step) = match pos.len() {
        1 => (0i64, whole_int(pos[0].as_num(ctx)?, ctx)?, 1i64),
        2 => (
            whole_int(pos[0].as_num(ctx)?, ctx)?,
            whole_int(pos[1].as_num(ctx)?, ctx)?,
            1i64,
        ),
        3 => (
            whole_int(pos[0].as_num(ctx)?, ctx)?,
            whole_int(pos[1].as_num(ctx)?, ctx)?,
            whole_int(pos[2].as_num(ctx)?, ctx)?,
        ),
        n => return Err(format!("{ctx}: range() takes 1 to 3 arguments, got {n}")),
    };
    if step == 0 {
        return Err(format!("{ctx}: range() step must not be 0"));
    }
    let count_i64: i64 = if step > 0 {
        if stop <= start {
            0
        } else {
            (stop - start + step - 1) / step
        }
    } else if stop >= start {
        0
    } else {
        (start - stop + (-step) - 1) / (-step)
    };
    if count_i64 as usize > max_iters {
        return Err(format!(
            "{ctx}: range count ({count_i64}) exceeds limit ({max_iters}). \
             Split into ranges of {max_iters} or fewer, one call each"
        ));
    }
    let count = count_i64 as usize;
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        out.push(Val::Num((start + (idx as i64) * step) as f64));
    }
    Ok(out)
}

/// Extracts a list iterable for `[expr for x in list]`, enforcing `max_iters`.
pub(crate) fn expect_comp_list(val: Val, max_iters: usize, ctx: &str) -> Result<List, String> {
    let items = match val {
        Val::List(items) => items,
        Val::Num3(items) => items.into_iter().map(Val::Num).collect(),
        Val::Num(n) => {
            return Err(format!(
                "{ctx}: expected 'range(...)' or list after 'in', got number '{n}'"
            ));
        }
        Val::Bool(b) => {
            return Err(format!(
                "{ctx}: expected 'range(...)' or list after 'in', got bool '{b}'"
            ));
        }
        Val::Str(s) | Val::BareAxis(s) => {
            return Err(format!(
                "{ctx}: expected 'range(...)' or list after 'in', got string \"{s}\""
            ));
        }
        Val::Mesh(_) => {
            return Err(format!(
                "{ctx}: expected 'range(...)' or list after 'in', got a mesh"
            ));
        }
        Val::Lambda(_) => {
            return Err(format!(
                "{ctx}: expected 'range(...)' or list after 'in', got a function"
            ));
        }
    };
    if items.len() > max_iters {
        return Err(format!(
            "{ctx}: list length ({}) exceeds limit ({max_iters}). Split the list into chunks of {max_iters} or fewer",
            items.len()
        ));
    }
    Ok(items)
}

/// Splits one comprehension element into `want` values for `for (a, b, ...) in xs`.
/// `idx` is the element's 0-based position in a list of `count` elements.
pub(crate) fn unpack_comp_item(
    item: Val,
    want: usize,
    idx: usize,
    count: usize,
    ctx: &str,
) -> Result<Vec<Val>, String> {
    let at = format!("{ctx}: element {} of {count}", idx + 1);
    let unit = if want == 1 { "value" } else { "values" };
    match item {
        Val::List(values) if values.len() == want => Ok(values.into_vec()),
        Val::List(values) => Err(format!("{at} has {} values, expected {want}", values.len())),
        Val::Num3([a, b, c]) if want == 3 => Ok(vec![Val::Num(a), Val::Num(b), Val::Num(c)]),
        Val::Num3(_) => Err(format!("{at} has 3 values, expected {want}")),
        Val::Num(n) => Err(format!("{at} is number '{n}', expected {want} {unit}")),
        Val::Bool(b) => Err(format!("{at} is bool '{b}', expected {want} {unit}")),
        Val::Str(s) | Val::BareAxis(s) => {
            Err(format!("{at} is string \"{s}\", expected {want} {unit}"))
        }
        Val::Mesh(_) => Err(format!("{at} is a mesh, expected {want} {unit}")),
        Val::Lambda(_) => Err(format!("{at} is a function, expected {want} {unit}")),
    }
}

/// Concatenates two lists (`[..] + [..]`), enforcing `max_len`.
pub(crate) fn concat_lists(
    mut lhs: Vec<Val>,
    rhs: &[Val],
    max_len: usize,
    ctx: &str,
) -> Result<Vec<Val>, String> {
    let total = lhs.len().saturating_add(rhs.len());
    if total > max_len {
        return Err(format!(
            "{ctx}: concatenated list length ({total}) exceeds limit ({max_len}). Keep combined lists at {max_len} items or fewer, or split into separate statements"
        ));
    }
    lhs.extend_from_slice(rhs);
    Ok(lhs)
}

/// Actionable error for statement-level `for x in ...` pointing to list comprehensions.
pub(crate) fn statement_for_error(stmt_line: usize) -> String {
    format!(
        "line {stmt_line}: Sculta-Pipe has no imperative 'for' loop; use a list comprehension instead: [expr for x in range(n)] or [expr for x in list] (e.g. union([box(1, 1, 1, at=(x, 0, 0)) for x in [-2, 0, 2]]))"
    )
}

/// Actionable error for statement-level `if cond:` pointing to conditional expressions and filters.
pub(crate) fn statement_if_error(stmt_line: usize) -> String {
    format!(
        "line {stmt_line}: Sculta-Pipe has no imperative 'if' block; use a conditional expression (a if cond else b) or a comprehension filter ([expr for x in xs if cond])"
    )
}

/// Error for a statement that starts with `//`: it is floor division here, and comments use `#`.
pub(crate) fn line_comment_error(line: usize) -> String {
    format!("line {line}: '//' is floor division, not a comment; start comments with '#'")
}
