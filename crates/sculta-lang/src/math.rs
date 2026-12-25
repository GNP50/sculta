//! Functions of plain numbers.
//!
//! The parser looks them up once, so a call in a loop or in a lambda only does the arithmetic.

use crate::pipe_expr::no_negative_zero;

/// A function that takes only numbers. Its name cannot be redefined by a script.
#[derive(Debug, Clone, Copy)]
pub(crate) enum NumberFn {
    One(fn(f64) -> f64),
    Two(fn(f64, f64) -> f64),
    Three(fn(f64, f64, f64) -> f64),
    /// From two to [`NumberFn::MAX_ARGS`] numbers, combined from the left.
    Fold(fn(f64, f64) -> f64),
}

impl NumberFn {
    pub(crate) const MAX_ARGS: usize = 8;

    pub(crate) fn of(name: &str) -> Option<Self> {
        use NumberFn::{Fold, One, Three, Two};
        Some(match name {
            "sqrt" => One(f64::sqrt),
            "sin" => One(f64::sin),
            "cos" => One(f64::cos),
            "tan" => One(f64::tan),
            "asin" => One(f64::asin),
            "acos" => One(f64::acos),
            "atan" => One(f64::atan),
            "atan2" => Two(f64::atan2),
            "abs" => One(f64::abs),
            "deg" => One(f64::to_degrees),
            "rad" => One(f64::to_radians),
            "floor" => One(|x| no_negative_zero(x.floor())),
            "ceil" => One(|x| no_negative_zero(x.ceil())),
            "round" => One(|x| no_negative_zero(x.round())),
            "min" => Fold(|a, b| no_negative_zero(a.min(b))),
            "max" => Fold(|a, b| no_negative_zero(a.max(b))),
            "clamp" => Three(clamp),
            "lerp" => Three(|a, b, t| no_negative_zero(a + (b - a) * t)),
            "smoothstep" => Three(smoothstep),
            "sign" => One(sign),
            "exp" => One(|x| no_negative_zero(x.exp())),
            "log" => One(|x| no_negative_zero(x.ln())),
            "hypot" => Two(|a, b| no_negative_zero(a.hypot(b))),
            "pow" => Two(|a, b| no_negative_zero(a.powf(b))),
            _ => return None,
        })
    }

    pub(crate) fn takes(self, args: usize) -> bool {
        match self {
            NumberFn::One(_) => args == 1,
            NumberFn::Two(_) => args == 2,
            NumberFn::Three(_) => args == 3,
            NumberFn::Fold(_) => (2..=Self::MAX_ARGS).contains(&args),
        }
    }

    /// The result. NaN when the function has none for these numbers.
    pub(crate) fn call(self, args: &[f64]) -> f64 {
        match (self, args) {
            (NumberFn::One(f), &[x]) => f(x),
            (NumberFn::Two(f), &[a, b]) => f(a, b),
            (NumberFn::Three(f), &[a, b, c]) => f(a, b, c),
            (NumberFn::Fold(f), &[first, ref rest @ ..]) => rest.iter().fold(first, |a, &b| f(a, b)),
            _ => f64::NAN,
        }
    }
}

/// NaN when the bounds are the wrong way round.
fn clamp(x: f64, lo: f64, hi: f64) -> f64 {
    if lo > hi {
        return f64::NAN;
    }
    // max/min rather than f64::clamp, which panics on a NaN bound.
    no_negative_zero(x.max(lo).min(hi))
}

/// NaN when the edges are the same.
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    if (e1 - e0).abs() <= 1e-15 {
        return f64::NAN;
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    no_negative_zero(t * t * (3.0 - 2.0 * t))
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}
