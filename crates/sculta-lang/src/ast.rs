//! Syntax tree of a Sculta-Pipe script: what the evaluator runs and the scheduler reads.

use crate::lexer::{ArithOp, CmpOp, Name, Pos};
use crate::math::NumberFn;
use crate::pipeline::Val;
use std::fmt::Write;
use std::sync::Arc;

#[derive(Debug)]
pub(crate) struct Stmt {
    pub(crate) line: usize,
    pub(crate) kind: StmtKind,
}

#[derive(Debug)]
pub(crate) enum StmtKind {
    Assign { target: Name, value: Expr },
    Def { name: Name, function: Arc<Function> },
    Assert(Box<Assert>),
    Expr(Expr),
    /// Does not follow the grammar. It fails when the script gets here.
    Invalid(String),
}

#[derive(Debug)]
pub(crate) struct Assert {
    pub(crate) check: Expr,
    pub(crate) message: Option<Expr>,
}

/// A `def` macro or a lambda.
#[derive(Debug)]
pub(crate) struct Function {
    pub(crate) params: Vec<Param>,
    pub(crate) body: Expr,
    /// Level of the body where it was written.
    pub(crate) level: u32,
}

#[derive(Debug)]
pub(crate) struct Param {
    pub(crate) name: Name,
    pub(crate) default: Option<Expr>,
}

#[derive(Debug)]
pub(crate) enum Expr {
    Literal(Val),
    Name { name: Name, line: u32 },
    Call(Box<Call>),
    /// An expression in parentheses, which is never just a name to the call around it.
    Paren(Box<Expr>),
    Tuple(Vec<Expr>),
    List(Vec<Expr>),
    Comprehension(Box<Comprehension>),
    Lambda(Arc<Function>),
    Index(Box<Index>),
    /// `-x` or `+x`.
    Sign(Box<Sign>),
    Power(Box<Power>),
    /// Operators of one precedence, from the left.
    Arith(Box<Arith>),
    Piped(Box<Piped>),
    Compare(Box<Compare>),
    Not(Box<Expr>),
    And(Vec<Expr>),
    Or(Vec<Expr>),
    /// `then if cond else other`, in that order.
    Choice(Box<[Expr; 3]>),
}

#[derive(Debug)]
pub(crate) struct Sign {
    pub(crate) negative: bool,
    pub(crate) line: u32,
    pub(crate) value: Expr,
}

#[derive(Debug)]
pub(crate) struct Power {
    pub(crate) line: u32,
    pub(crate) sides: [Expr; 2],
}

#[derive(Debug)]
pub(crate) struct Arith {
    pub(crate) first: Expr,
    pub(crate) rest: Vec<(ArithOp, u32, Expr)>,
}

#[derive(Debug)]
pub(crate) struct Piped {
    pub(crate) head: Expr,
    pub(crate) ops: Vec<Call>,
}

#[derive(Debug)]
pub(crate) struct Call {
    pub(crate) name: Name,
    pub(crate) args: Vec<Arg>,
    pub(crate) at: Pos,
    /// Set when this is a function of plain numbers called without keywords.
    pub(crate) math: Option<NumberFn>,
}

#[derive(Debug)]
pub(crate) struct Arg {
    pub(crate) key: Option<Name>,
    pub(crate) line: u32,
    pub(crate) value: Expr,
}

#[derive(Debug)]
pub(crate) struct Compare {
    pub(crate) first: Expr,
    /// Each compares with the one before: `0 <= x < 1` holds when both parts do.
    pub(crate) rest: Vec<(CmpOp, u32, Expr)>,
}

#[derive(Debug)]
pub(crate) struct Comprehension {
    pub(crate) line: u32,
    pub(crate) item: Expr,
    pub(crate) clauses: Vec<Clause>,
}

#[derive(Debug)]
pub(crate) struct Clause {
    pub(crate) targets: Targets,
    pub(crate) items: Expr,
    /// Conditions after `if`.
    pub(crate) filters: Vec<Expr>,
}

#[derive(Debug)]
pub(crate) struct Targets {
    pub(crate) names: Vec<Name>,
    /// A comma was present: `(x)` binds whole elements while `(x,)` unpacks 1-tuples.
    pub(crate) unpack: bool,
}

#[derive(Debug)]
pub(crate) struct Index {
    pub(crate) base: Expr,
    pub(crate) steps: Vec<IndexStep>,
}

/// `[at]`, or `[at:stop:step]` when it has a `slice`.
#[derive(Debug)]
pub(crate) struct IndexStep {
    pub(crate) line: u32,
    pub(crate) at: Option<Expr>,
    pub(crate) slice: Option<Box<(Option<Expr>, Option<Expr>)>>,
}

impl Expr {
    /// The expression inside any parentheses.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn unwrap_parens(&self) -> &Expr {
        let mut expr = self;
        while let Expr::Paren(inner) = expr {
            expr = inner;
        }
        expr
    }

    /// The text when this is exactly one name.
    pub(crate) fn as_name(&self) -> Option<&str> {
        match self {
            Expr::Name { name, .. } => Some(&name.text),
            Expr::Literal(Val::Bool(true)) => Some("true"),
            Expr::Literal(Val::Bool(false)) => Some("false"),
            _ => None,
        }
    }

    /// Call `visit` on every expression directly inside this one.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn for_each_child<'a>(&'a self, visit: &mut impl FnMut(&'a Expr)) {
        match self {
            Expr::Literal(_) | Expr::Name { .. } => {}
            Expr::Call(call) => call.args.iter().for_each(|arg| visit(&arg.value)),
            Expr::Paren(value) | Expr::Not(value) => visit(value),
            Expr::Sign(sign) => visit(&sign.value),
            Expr::Tuple(items) | Expr::List(items) | Expr::And(items) | Expr::Or(items) => {
                items.iter().for_each(visit);
            }
            Expr::Comprehension(comp) => {
                visit(&comp.item);
                for clause in &comp.clauses {
                    visit(&clause.items);
                    clause.filters.iter().for_each(&mut *visit);
                }
            }
            Expr::Lambda(function) => visit(&function.body),
            Expr::Index(index) => {
                visit(&index.base);
                for step in &index.steps {
                    let slice = step.slice.as_deref().into_iter().flat_map(|(stop, by)| [stop, by]);
                    std::iter::once(&step.at).chain(slice).flatten().for_each(&mut *visit);
                }
            }
            Expr::Power(power) => power.sides.iter().for_each(visit),
            Expr::Arith(arith) => {
                visit(&arith.first);
                arith.rest.iter().for_each(|(_, _, value)| visit(value));
            }
            Expr::Piped(pipe) => {
                visit(&pipe.head);
                pipe.ops.iter().flat_map(|op| &op.args).for_each(|arg| visit(&arg.value));
            }
            Expr::Compare(cmp) => {
                visit(&cmp.first);
                cmp.rest.iter().for_each(|(_, _, value)| visit(value));
            }
            Expr::Choice(parts) => parts.iter().for_each(visit),
        }
    }

    fn write_label(&self, out: &mut Label) {
        match self {
            Expr::Literal(Val::Num(n)) => out.push(format_args!("{n}")),
            Expr::Literal(Val::Str(s)) => out.push(format_args!("\"{s}\"")),
            Expr::Literal(Val::Bool(b)) => out.push(format_args!("{b}")),
            Expr::Name { name, .. } => out.push(format_args!("{}", name.text)),
            Expr::Literal(_) => {}
            Expr::Call(call) => out.push(format_args!("{}(...)", call.name.text)),
            Expr::Paren(_) | Expr::Tuple(_) => out.push(format_args!("(...)")),
            Expr::List(_) | Expr::Comprehension(_) => out.push(format_args!("[...]")),
            Expr::Lambda(function) => {
                match &*function.params {
                    [only] => out.push(format_args!("{}", only.name.text)),
                    _ => out.push(format_args!("(...)")),
                }
                function.body.write_label(out);
            }
            Expr::Index(index) => {
                index.base.write_label(out);
                index.steps.iter().for_each(|_| out.push(format_args!("[...]")));
            }
            Expr::Sign(sign) => {
                out.push(format_args!("{}", if sign.negative { '-' } else { '+' }));
                sign.value.write_label(out);
            }
            Expr::Power(power) => power.sides.iter().for_each(|e| e.write_label(out)),
            Expr::Arith(arith) => {
                arith.first.write_label(out);
                for (op, _, value) in &arith.rest {
                    if !matches!(op, ArithOp::FloorDiv | ArithOp::Rem) {
                        out.push(format_args!("{}", op.symbol()));
                    }
                    value.write_label(out);
                }
            }
            Expr::Piped(pipe) => {
                pipe.head.write_label(out);
                for op in &pipe.ops {
                    out.push(format_args!(" | {}(...)", op.name.text));
                }
            }
            Expr::Compare(cmp) => {
                cmp.first.write_label(out);
                cmp.rest.iter().for_each(|(_, _, e)| e.write_label(out));
            }
            Expr::Not(value) => {
                out.push(format_args!("not"));
                value.write_label(out);
            }
            Expr::And(items) => write_joined(items, "and", out),
            Expr::Or(items) => write_joined(items, "or", out),
            Expr::Choice(parts) => {
                let [then, cond, other] = &**parts;
                then.write_label(out);
                out.push(format_args!("if"));
                cond.write_label(out);
                out.push(format_args!("else"));
                other.write_label(out);
            }
        }
    }
}

fn write_joined(items: &[Expr], word: &str, out: &mut Label) {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(format_args!("{word}"));
        }
        item.write_label(out);
    }
}

const MAX_LABEL: usize = 48;

/// Text that stops growing once it is long enough to be cut.
struct Label(String);

impl Label {
    fn push(&mut self, piece: std::fmt::Arguments<'_>) {
        if self.0.len() < MAX_LABEL {
            let _ = self.0.write_fmt(piece);
        }
    }
}

/// Compact text of the first argument of a call, to name the operand in a warning.
pub(crate) fn first_arg_label(args: &[Arg]) -> Option<String> {
    let arg = args.first()?;
    let mut out = Label(String::new());
    if let Some(key) = &arg.key {
        out.push(format_args!("{}=", key.text));
    }
    arg.value.write_label(&mut out);
    let mut text = out.0;
    if text.len() >= MAX_LABEL {
        let cut = (0..=MAX_LABEL - 3).rev().find(|&i| text.is_char_boundary(i));
        text.truncate(cut.unwrap_or(0));
        text.push_str("...");
    }
    let text = text.trim();
    (!text.is_empty()).then(|| text.to_string())
}
