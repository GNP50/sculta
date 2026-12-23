//! Sculta-Pipe: Declarative pipeline modeling dialect (`name = prim(...) | op(...)`).
//!
//! Grammar overview:
//!   stmt  := ID '=' expr | expr
//!   expr  := pipe_item ('|' pipe_item)*
//!   item  := call | ID | scalar_expr | tuple | list
//!   call  := ID '(' [arg (',' arg)*] ')'
//!   arg   := [ID '='] expr

use crate::pipe_expr;
use sculta_core::boolean::BoolOp;
use sculta_core::math::{Aabb, Vec3};
use sculta_core::op_cache::{OpKey, OpKeyBuilder};
use sculta_core::selector::{EdgeSelector, FaceSelector};
use sculta_core::{PolyMesh, Scene};
use std::collections::HashMap;
use std::sync::Arc;
use std::f64::consts::PI;

#[cfg(not(target_arch = "wasm32"))]
mod branches;

#[derive(Default)]
struct ArgNames {
    pos: Vec<Option<String>>,
    kw: HashMap<String, String>,
}

type ParsedCallArgs = (Vec<Val>, HashMap<String, Val>, ArgNames);

/// Lookup of a named argument that has aliases.
trait NamedArgs {
    /// Value of the first of `names` that the call passed.
    fn get_any(&self, names: &[&str]) -> Option<&Val>;
}

impl NamedArgs for HashMap<String, Val> {
    fn get_any(&self, names: &[&str]) -> Option<&Val> {
        names.iter().find_map(|&name| self.get(name))
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Tok {
    Ident(String),
    Num(f64),
    Str(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    Pipe,
    Plus,
    Minus,
    Arrow,
    Star,
    StarStar,
    Percent,
    Slash,
    SlashSlash,
    Newline,
    Eof,
}

impl Tok {
    fn describe(&self) -> String {
        match self {
            Tok::Ident(s) => format!("identifier '{s}'"),
            Tok::Num(v) => format!("number '{v}'"),
            Tok::Str(s) => format!("string \"{s}\""),
            Tok::LParen => "'('".into(),
            Tok::RParen => "')'".into(),
            Tok::LBracket => "'['".into(),
            Tok::RBracket => "']'".into(),
            Tok::Comma => "','".into(),
            Tok::Colon => "':'".into(),
            Tok::Eq => "'='".into(),
            Tok::EqEq => "'=='".into(),
            Tok::BangEq => "'!='".into(),
            Tok::Lt => "'<'".into(),
            Tok::Le => "'<='".into(),
            Tok::Gt => "'>'".into(),
            Tok::Ge => "'>='".into(),
            Tok::Pipe => "'|'".into(),
            Tok::Plus => "'+'".into(),
            Tok::Minus => "'-'".into(),
            Tok::Arrow => "'->'".into(),
            Tok::Star => "'*'".into(),
            Tok::StarStar => "'**'".into(),
            Tok::Percent => "'%'".into(),
            Tok::Slash => "'/'".into(),
            Tok::SlashSlash => "'//'".into(),
            Tok::Newline => "end of line".into(),
            Tok::Eof => "end of input".into(),
        }
    }
}

fn tokenize(src: &str) -> Result<Vec<(Tok, usize)>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut line = 1usize;
    let mut depth = 0i32;

    while i < chars.len() {
        let c = chars[i];
        if c == ' ' || c == '\t' || c == '\r' {
            i += 1;
            continue;
        }
        if c == '\\' {
            if i + 1 < chars.len() && chars[i + 1] == '\n' {
                i += 2;
                line += 1;
                continue;
            }
            if i + 2 < chars.len() && chars[i + 1] == '\r' && chars[i + 2] == '\n' {
                i += 3;
                line += 1;
                continue;
            }
        }
        if c == '#' {
            while i < chars.len() && chars[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '\n' {
            line += 1;
            i += 1;
            if depth == 0 {
                // Consume the entire contiguous run of whitespace/newlines/comments in O(N) total
                // time; if the next real character is '|', suppress the newline (multi-line pipe).
                while i < chars.len() {
                    if chars[i] == '\n' {
                        line += 1;
                        i += 1;
                    } else if chars[i] == ' ' || chars[i] == '\t' || chars[i] == '\r' {
                        i += 1;
                    } else if chars[i] == '#' {
                        while i < chars.len() && chars[i] != '\n' {
                            i += 1;
                        }
                    } else {
                        break;
                    }
                }
                if i < chars.len() && chars[i] == '|' {
                    continue;
                }
                out.push((Tok::Newline, line));
            }
            continue;
        }
        match c {
            '(' => {
                depth += 1;
                out.push((Tok::LParen, line));
                i += 1;
            }
            ')' => {
                depth -= 1;
                out.push((Tok::RParen, line));
                i += 1;
            }
            '[' => {
                depth += 1;
                out.push((Tok::LBracket, line));
                i += 1;
            }
            ']' => {
                depth -= 1;
                out.push((Tok::RBracket, line));
                i += 1;
            }
            ',' => {
                out.push((Tok::Comma, line));
                i += 1;
            }
            ':' if depth > 0 => {
                out.push((Tok::Colon, line));
                i += 1;
            }
            '=' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::EqEq, line));
                    i += 2;
                } else {
                    out.push((Tok::Eq, line));
                    i += 1;
                }
            }
            '!' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::BangEq, line));
                    i += 2;
                } else {
                    return Err(format!(
                        "line {line}: unexpected character '!' (use '!=' for not-equal)"
                    ));
                }
            }
            '<' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::Le, line));
                    i += 2;
                } else {
                    out.push((Tok::Lt, line));
                    i += 1;
                }
            }
            '>' => {
                if i + 1 < chars.len() && chars[i + 1] == '=' {
                    out.push((Tok::Ge, line));
                    i += 2;
                } else {
                    out.push((Tok::Gt, line));
                    i += 1;
                }
            }
            '|' => {
                out.push((Tok::Pipe, line));
                i += 1;
            }
            '+' => {
                out.push((Tok::Plus, line));
                i += 1;
            }
            '-' => {
                if i + 1 < chars.len() && chars[i + 1] == '>' {
                    out.push((Tok::Arrow, line));
                    i += 2;
                } else {
                    out.push((Tok::Minus, line));
                    i += 1;
                }
            }
            '*' => {
                if i + 1 < chars.len() && chars[i + 1] == '*' {
                    out.push((Tok::StarStar, line));
                    i += 2;
                } else {
                    out.push((Tok::Star, line));
                    i += 1;
                }
            }
            '/' => {
                if i + 1 < chars.len() && chars[i + 1] == '/' {
                    if depth == 0 && matches!(out.last(), None | Some((Tok::Newline, _))) {
                        return Err(pipe_expr::line_comment_error(line));
                    }
                    out.push((Tok::SlashSlash, line));
                    i += 2;
                } else {
                    out.push((Tok::Slash, line));
                    i += 1;
                }
            }
            '%' => {
                out.push((Tok::Percent, line));
                i += 1;
            }
            ':' if depth == 0 => {
                let start = out
                    .iter()
                    .rposition(|(t, _)| matches!(t, Tok::Newline))
                    .map_or(0, |p| p + 1);
                if matches!(
                    out.get(start..start + 3),
                    Some([(Tok::Ident(f), _), (Tok::Ident(_), _), (Tok::Ident(inkw), _)])
                        if f == "for" && inkw == "in"
                ) {
                    return Err(pipe_expr::statement_for_error(line));
                }
                return Err(format!("line {line}: unexpected character ':'"));
            }
            ';' => {
                out.push((Tok::Newline, line));
                i += 1;
            }
            '"' | '\'' => {
                let q = c;
                let start_line = line;
                i += 1;
                let mut s = String::new();
                while i < chars.len() && chars[i] != q {
                    if chars[i] == '\n' {
                        line += 1;
                    }
                    s.push(chars[i]);
                    i += 1;
                }
                if i >= chars.len() {
                    return Err(format!("line {start_line}: unterminated string literal"));
                }
                i += 1;
                out.push((Tok::Str(s), start_line));
            }
            c if c.is_ascii_digit()
                || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit()) =>
            {
                let start = i;
                while i < chars.len()
                    && (chars[i].is_ascii_digit()
                        || chars[i] == '.'
                        || chars[i] == 'e'
                        || chars[i] == 'E'
                        || ((chars[i] == '+' || chars[i] == '-')
                            && i > start
                            && (chars[i - 1] == 'e' || chars[i - 1] == 'E')))
                {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let v: f64 = s
                    .parse()
                    .map_err(|_| format!("line {line}: invalid number '{s}'"))?;
                // `1e999` parses fine but overflows to inf, which would leak into geometry and exports.
                if !v.is_finite() {
                    return Err(format!(
                        "line {line}: non-finite number '{s}' (out of range)"
                    ));
                }
                out.push((Tok::Num(v), line));
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                out.push((Tok::Ident(s), line));
            }
            _ => return Err(format!("line {line}: unexpected character '{c}'")),
        }
    }
    out.push((Tok::Eof, line));
    Ok(out)
}

type CachedChecks = (
    Option<sculta_core::boolean::OverlapCheck>,
    Option<sculta_core::boolean::OverlapCheck>,
);
type PipeVal = (Val, Option<(bool, bool)>, CachedChecks);
type CertifiedMesh = (PolyMesh, Option<(bool, bool)>, CachedChecks);

#[derive(Clone)]
pub(crate) struct LambdaDef {
    params: Vec<String>,
    toks: Arc<[(Tok, usize)]>,
    body_start: usize,
    body_end: usize,
}

impl std::fmt::Debug for LambdaDef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Lambda(({}) -> ...)", self.params.join(", "))
    }
}

#[derive(Debug, Clone)]
pub(crate) enum Val {
    Num(f64),
    Bool(bool),
    Str(String),
    /// A selector is string-like, but numeric errors should distinguish x from "x".
    BareAxis(String),
    List(Vec<Val>),
    /// Shared with the scene part and the variable it came from, so reading a part into a
    /// boolean costs no copy of its mesh.
    Mesh(Arc<PolyMesh>),
    /// First-class inline closure `(p, n) -> expr` or macro reference for `uv(fn=...)` / `vcolor(fn=...)` (#167).
    Lambda(LambdaDef),
}

impl Val {
    fn hash_content(&self, key: &mut OpKeyBuilder) {
        match self {
            Val::Num(n) => {
                key.word(1);
                key.word(n.to_bits());
            }
            Val::Bool(b) => key.word(2 | u64::from(*b) << 8),
            Val::Str(s) => {
                key.word(3);
                key.text(s);
            }
            Val::BareAxis(s) => {
                key.word(4);
                key.text(s);
            }
            Val::List(items) => {
                key.word(5 | (items.len() as u64) << 8);
                items.iter().for_each(|v| v.hash_content(key));
            }
            Val::Mesh(m) => {
                key.word(6);
                key.mesh(m);
            }
            Val::Lambda(l) => {
                key.word(7);
                key.word(l.body_start as u64);
                key.word(l.body_end as u64);
            }
        }
    }

    pub(crate) fn as_num(&self, ctx: &str) -> Result<f64, String> {
        match self {
            Val::Num(n) => Ok(*n),
            Val::BareAxis(s) => Err(format!(
                "{ctx}: expected number, got axis name '{s}' (assign a number to '{s}' before use)"
            )),
            _ => Err(format!("{ctx}: expected number")),
        }
    }
    fn as_bool(&self, ctx: &str) -> Result<bool, String> {
        match self {
            Val::Bool(b) => Ok(*b),
            Val::Num(n) => Ok(*n != 0.0),
            _ => Err(format!("{ctx}: expected bool")),
        }
    }
    fn as_str(&self, ctx: &str) -> Result<&str, String> {
        match self {
            Val::Str(s) | Val::BareAxis(s) => Ok(s.as_str()),
            _ => Err(format!("{ctx}: expected string")),
        }
    }
    fn as_pivot(&self, ctx: &str) -> Result<sculta_core::Pivot, String> {
        if let Val::List(_) = self {
            let p = self.as_vec3(ctx)?;
            Ok(sculta_core::Pivot::Point([p.x, p.y, p.z]))
        } else {
            sculta_core::Pivot::parse(self.as_str(ctx)?).map_err(|e| format!("{ctx}: {e}"))
        }
    }
    fn into_concat_text(self, ctx: &str) -> Result<String, String> {
        match self {
            Val::Str(s) => Ok(s),
            Val::Num(n) if n.is_finite() => Ok(pipe_expr::no_negative_zero(n).to_string()),
            _ => Err(format!("{ctx}: expected number")),
        }
    }
    fn as_vec3(&self, ctx: &str) -> Result<Vec3, String> {
        match self {
            Val::List(v) if v.len() == 3 => Ok(Vec3::new(
                v[0].as_num(ctx)?,
                v[1].as_num(ctx)?,
                v[2].as_num(ctx)?,
            )),
            _ => Err(format!("{ctx}: expected 3-tuple (x, y, z)")),
        }
    }
    fn as_rgba(&self, ctx: &str) -> Result<[f32; 4], String> {
        match self {
            Val::List(v) if v.len() == 3 => Ok([
                v[0].as_num(ctx)? as f32,
                v[1].as_num(ctx)? as f32,
                v[2].as_num(ctx)? as f32,
                1.0,
            ]),
            Val::List(v) if v.len() == 4 => Ok([
                v[0].as_num(ctx)? as f32,
                v[1].as_num(ctx)? as f32,
                v[2].as_num(ctx)? as f32,
                v[3].as_num(ctx)? as f32,
            ]),
            _ => Err(format!(
                "{ctx}: expected RGB (r, g, b) or RGBA (r, g, b, a) tuple"
            )),
        }
    }
    fn as_vec3_list(&self, ctx: &str) -> Result<Vec<Vec3>, String> {
        match self {
            // Three elements with no tuple among them can only be one point, so a wrong
            // element is reported as such, wherever it sits.
            Val::List(v)
                if v.len() == 3
                    && (matches!(v[0], Val::Num(_))
                        || !v.iter().any(|e| matches!(e, Val::List(_)))) =>
            {
                Ok(vec![self.as_vec3(ctx)?])
            }
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(it.as_vec3(ctx)?);
                }
                Ok(out)
            }
            _ => Err(format!("{ctx}: expected (x,y,z) or [(x,y,z), ...]")),
        }
    }
    fn as_vec2(&self, ctx: &str) -> Result<(f64, f64), String> {
        match self {
            Val::List(p) if p.len() == 2 => Ok((p[0].as_num(ctx)?, p[1].as_num(ctx)?)),
            _ => Err(format!("{ctx}: expected 2-tuple (x, y)")),
        }
    }
    fn as_vec2_list(&self, ctx: &str) -> Result<Vec<(f64, f64)>, String> {
        match self {
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Val::List(p) if p.len() == 2 => {
                            out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
                        }
                        _ => return Err(format!("{ctx}: expected list of (a, b) pairs")),
                    }
                }
                Ok(out)
            }
            _ => Err(format!("{ctx}: expected list of (a, b) pairs")),
        }
    }
    fn as_region_2d(&self, ctx: &str) -> Result<Vec<Vec<(f64, f64)>>, String> {
        match self {
            Val::List(items) if items.is_empty() => Ok(Vec::new()),
            Val::List(items) => {
                // Single loop: [(x0, y0), (x1, y1), ...]
                if let Val::List(first) = &items[0] {
                    if first.len() == 2
                        && matches!(first[0], Val::Num(_))
                        && matches!(first[1], Val::Num(_))
                    {
                        return Ok(vec![self.as_vec2_list(ctx)?]);
                    }
                }
                // Multi-loop region: [[(x,y), ...], [(x,y), ...]]
                let mut loops = Vec::with_capacity(items.len());
                for it in items {
                    loops.push(it.as_vec2_list(ctx)?);
                }
                Ok(loops)
            }
            _ => Err(format!(
                "{ctx}: expected 2D loop [(x,y),...] or region [[(x,y),...], ...]"
            )),
        }
    }
    fn as_mesh(&self, ctx: &str) -> Result<PolyMesh, String> {
        match self {
            Val::Mesh(m) => Ok((**m).clone()),
            _ => Err(format!("{ctx}: expected mesh")),
        }
    }
    fn contains_mesh(&self) -> bool {
        match self {
            Val::Mesh(_) => true,
            Val::List(items) => items.iter().any(Self::contains_mesh),
            _ => false,
        }
    }
}

const MAX_PARSE_DEPTH: usize = 128;
const MAX_BATCH_POINTS: usize = 512;

/// Every item of a non-empty list as a mesh (a list piped or passed where a mesh is expected).
fn mesh_list(items: Vec<Val>, ctx: &str) -> Result<Vec<PolyMesh>, String> {
    if items.is_empty() {
        return Err(format!("{ctx}: expected mesh, got an empty list"));
    }
    if items.len() > MAX_BATCH_POINTS {
        return Err(format!(
            "{ctx}: list of {} meshes exceeds limit ({MAX_BATCH_POINTS}). \
             Split into batches of {MAX_BATCH_POINTS} or fewer, or use inst(shape, at=[...]) for repeated copies",
            items.len()
        ));
    }
    items
        .into_iter()
        .enumerate()
        .map(|(i, v)| match v {
            Val::Mesh(m) => Ok(Arc::unwrap_or_clone(m)),
            _ => Err(format!("{ctx}: expected mesh or list of meshes (item {i} is not a mesh)")),
        })
        .collect()
}
// Keep repeated string joins bounded across loops and macro calls in one evaluation.
const MAX_JOIN_BYTES: usize = 16 * 1024 * 1024;
const MAX_COMP_ITERS: usize = 2048;
const MAX_TOTAL_COMP_STEPS: usize = 32_768;
const MAX_MACRO_DEPTH: usize = 16;
const MAX_MACRO_CALLS: usize = 8192;
const MAX_LAMBDA_EVALS: usize = 262_144;

/// Count-like arguments must be whole non-negative integers.
fn whole_count_named(v: f64, param: &str, ctx: &str) -> Result<usize, String> {
    if v.is_finite() && v >= 0.0 && v.fract() == 0.0 && v <= 1.0e9 {
        Ok(v as usize)
    } else {
        Err(format!("{ctx}: {param} must be whole numbers >= 0 (got {v})"))
    }
}

/// Count-like arguments (segs, levels, n, degree) must be whole non-negative integers.
fn whole_count(v: f64, ctx: &str) -> Result<usize, String> {
    whole_count_named(v, "count arguments (segs, levels, n, degree)", ctx)
}

/// Both dialects validate the level before casting it to an integer.
pub(crate) fn make_icosphere(r: f64, level: f64, op_id: u32, ctx: &str) -> Result<PolyMesh, String> {
    use sculta_core::primitives::{icosphere_face_count, MAX_ICOSPHERE_SUBDIV as MAX};
    if !r.is_finite() || r <= 1e-9 {
        return Err(format!("{ctx}: icosphere requires positive radius (r={r})"));
    }
    let subdiv = whole_count_named(level, "icosphere subdivision levels", ctx)?;
    if subdiv > MAX {
        return Err(format!(
            "{ctx}: icosphere subdiv={subdiv} ({} faces) exceeds max subdiv {MAX} ({} faces)",
            icosphere_face_count(subdiv),
            icosphere_face_count(MAX),
        ));
    }
    Ok(sculta_core::primitives::make_icosphere(r, subdiv, op_id))
}

/// Orients a z-axis primitive (cyl/cone/pipe) along `axis=` x, y or z in any case (default z).
/// Any other value is an error, never a silent z.
fn orient_along_axis(m: &mut PolyMesh, axis: Option<&Val>, ctx: &str) -> Result<(), String> {
    match axis {
        None => {}
        Some(Val::Str(s) | Val::BareAxis(s)) => match s.to_lowercase().as_str() {
            "x" => m.rotate_deg(0.0, 90.0, 0.0),
            "y" => m.rotate_deg(90.0, 0.0, 0.0),
            "z" => {}
            _ => return Err(format!("{ctx}: invalid axis '{s}' (use x, y, z)")),
        },
        // A bare x, y or z that names a variable or part arrives here as that value.
        Some(v) => {
            let got = match v {
                Val::Num(n) => n.to_string(),
                Val::Bool(b) => b.to_string(),
                Val::List(_) => "a list".into(),
                _ => "a mesh".into(),
            };
            return Err(format!("{ctx}: invalid axis: got {got}, not x, y or z (quote the axis if a variable or part has that name)"));
        }
    }
    Ok(())
}

fn check_finite(v: f64, ctx: &str) -> Result<f64, String> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(format!("{ctx}: non-finite numeric result ({v})"))
    }
}

/// The axis of radial and deform, given by keyword or position: z when absent, else the first
/// letter of a string, as mirror and align read it; the kernel refuses a letter other than x, y or
/// z. Any other value used to mean z.
fn axis_letter(v: Option<&Val>, ctx: &str) -> Result<char, String> {
    let got = match v {
        None => return Ok('z'),
        Some(Val::Str(s) | Val::BareAxis(s)) => {
            return s
                .chars()
                .next()
                .ok_or_else(|| format!("{ctx}: invalid axis '' (use x, y, z)"))
        }
        // A bare x, y or z that names a variable or part arrives here as that value.
        Some(Val::Num(n)) => n.to_string(),
        Some(Val::Bool(b)) => b.to_string(),
        Some(Val::List(_)) => "a list".to_string(),
        Some(Val::Mesh(_)) => "a mesh".to_string(),
        Some(Val::Lambda(_)) => "a function".to_string(),
    };
    Err(format!("{ctx}: invalid axis: got {got}, not x, y or z (quote the axis if a variable or part has that name)"))
}

/// Result of a new maths function: an error if not finite (as `sqrt`), and `0.0` for `-0.0`.
fn finite_result(v: f64, ctx: &str) -> Result<Val, String> {
    Ok(Val::Num(pipe_expr::no_negative_zero(check_finite(v, ctx)?)))
}

/// SplitMix64 finaliser: every input bit affects every output bit.
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// A `rand` argument must be a whole number within 2^32. Platform maths (`sin`, `cos`, `atan2`, `pow`)
/// can differ in the last bit between native and WASM; below 2^32 that cannot turn one whole number into
/// another, so such a value passed straight in fails on at least one target (from 2^52 up every double is
/// whole). A whole number computed from it (`round`, a subtraction) can still differ between targets.
/// The message leaves the value out: the targets print it with different digits.
fn rand_arg(v: f64, arg: &str, ctx: &str) -> Result<f64, String> {
    if v.fract() == 0.0 && v.abs() <= 4_294_967_296.0 {
        Ok(v)
    } else {
        Err(format!("{ctx}: {arg} must be a whole number from -2^32 to 2^32, such as a loop index or a literal seed"))
    }
}

/// `rand(i, seed)`: a number in `[0, 1)` fixed by its two arguments. There is no generator state,
/// so the same arguments give the same number on every run and platform, whatever the call order.
fn seeded_rand(i: f64, seed: f64) -> f64 {
    let h = mix64(
        pipe_expr::no_negative_zero(i).to_bits()
            ^ mix64(pipe_expr::no_negative_zero(seed).to_bits()),
    );
    (h >> 11) as f64 / (1u64 << 53) as f64
}

fn edit_distance(a: &str, b: &str) -> usize {
    let ab: Vec<char> = a.chars().collect();
    let bb: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut curr = vec![0usize; bb.len() + 1];
    for (i, &ca) in ab.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bb.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bb.len()]
}

fn check_allowed_kwargs(
    kw: &HashMap<String, Val>,
    allowed: &[&str],
    ctx: &str,
) -> Result<(), String> {
    if kw.is_empty() {
        return Ok(());
    }
    let mut unknown: Vec<&str> = kw
        .keys()
        .map(|k| k.as_str())
        .filter(|k| !allowed.contains(k))
        .collect();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    let first = unknown[0];
    let suggestion = allowed
        .iter()
        .map(|&cand| (edit_distance(first, cand), cand))
        .filter(|&(d, _)| d <= 2)
        .min_by_key(|&(d, _)| d)
        .map(|(_, cand)| format!(" — did you mean '{cand}'?"))
        .unwrap_or_default();
    if allowed.is_empty() {
        Err(format!(
            "{ctx}: unknown keyword argument '{first}' (accepts positional arguments only)"
        ))
    } else {
        Err(format!(
            "{ctx}: unknown keyword argument '{first}'{suggestion} (valid: {})",
            allowed.join(", ")
        ))
    }
}

fn resolve_circular_segs(
    scene: &mut Scene,
    op: &str,
    radius: f64,
    requested: usize,
    lo: usize,
    default_hi: usize,
) -> usize {
    if let Some(tol) = scene.chord_tol() {
        let max_segs = sculta_core::primitives::MAX_CHORD_SEGS;
        let (segs, capped) =
            sculta_core::primitives::segs_for_chord_tol(radius, tol, requested, max_segs);
        if capped {
            let achieved = radius * (1.0 - (std::f64::consts::PI / (max_segs as f64)).cos());
            scene.record_chord_cap_exceeded(format!(
                "{op}: chord_tol={tol} on r={radius:.4} requires > {max_segs} segs (capped at {max_segs}, achieved deviation {achieved:.6})"
            ));
        }
        segs.max(lo)
    } else {
        warn_if_clamped(scene, op, "segs", requested, lo, default_hi);
        requested.clamp(lo, default_hi)
    }
}

fn warn_if_clamped(
    scene: &mut Scene,
    op: &str,
    param: &str,
    requested: usize,
    lo: usize,
    hi: usize,
) {
    if requested < lo || requested > hi {
        let clamped = requested.clamp(lo, hi);
        scene.push_warning(format!(
            "{op}: {param}={requested} clamped to {clamped} (supported range {lo}..={hi})"
        ));
    }
}

fn warn_if_clamped_f64(
    scene: &mut Scene,
    op: &str,
    param: &str,
    requested: f64,
    lo: f64,
    hi: f64,
) {
    if requested.is_finite() && (requested < lo || requested > hi) {
        let clamped = requested.clamp(lo, hi);
        scene.push_warning(format!(
            "{op}: {param}={requested} clamped to {clamped} (supported range {lo}..={hi})"
        ));
    }
}

fn warn_if_outside_range(
    scene: &mut Scene,
    ctx: &str,
    param: &str,
    values: &[f32],
    lo: f32,
    hi: f32,
    hint: &str,
) {
    if values.iter().all(|&v| v >= lo && v <= hi) {
        return;
    }
    let show = |vs: &[f32]| vs.iter().map(|v| format!("{v}")).collect::<Vec<_>>().join(", ");
    let clamped: Vec<f32> = values.iter().map(|&v| v.clamp(lo, hi)).collect();
    let (requested, clamped_str) = if values.len() == 1 {
        (show(values), show(&clamped))
    } else {
        (format!("({})", show(values)), format!("({})", show(&clamped)))
    };
    let range_desc = if hi.is_infinite() {
        format!("must be >= {lo}")
    } else {
        format!("supported range {lo}..{hi}")
    };
    scene.push_warning(format!(
        "{ctx}: {param}={requested} clamped to {clamped_str} ({range_desc}{hint})"
    ));
}

fn warn_if_outside_unit(scene: &mut Scene, ctx: &str, param: &str, values: &[f32]) {
    let hint = match param {
        "color" | "low" | "high" | "shadow" if values.iter().any(|&v| v > 1.0) => {
            "; divide 0-255 values by 255"
        }
        "emissive" if values.iter().any(|&v| v > 1.0) => {
            "; use emissive_strength= for a brighter glow"
        }
        _ => "",
    };
    warn_if_outside_range(scene, ctx, param, values, 0.0, 1.0, hint);
}

/// Maximum number of positional arguments each function accepts.
fn max_call_positional(name: &str) -> Option<usize> {
    Some(match name {
        "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "abs" | "deg" | "rad" => 1,
        "atan2" => 2,
        "floor" | "ceil" | "round" => 1,
        "pow" | "rand" => 2,
        "noise" => 4,
        "scatter" => 4,
        "clamp" | "lerp" | "smoothstep" | "linspace" => 3,
        "sign" | "exp" | "log" | "rev" => 1,
        "hypot" => 2,
        "len" | "sum" => 1,
        "range" => 3,
        "bezier" => 2,
        "nurbs" | "bspline" => 3,
        "spline" | "curve" => 3,
        "clearance" | "section" | "section_loops" | "section_area" => 2,
        "swing_clear" => 7,
        "slide_clear" => 6,
        "grounded" => 3,
        "connected" => 2,
        "volume" | "size_x" | "size_y" | "size_z" => 1,
        "rect2d" | "rrect" => 4,
        "circle2d" => 2,
        "ellipse2d" | "ellipse" | "slot2d" | "regpoly2d" | "lens" => 3,
        "superellipse" => 4,
        "fillet2d" => 3,
        "chamfer2d" => 2,
        "offset2d" => 4,
        "union2d" | "cut2d" | "intersect2d" => 2,
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => 4,
        "repair" => 4,
        "features" | "facts" => 1,
        "checkpoint" | "rollback" | "del" | "remove" | "units" | "unit" | "chord_tol" => 1,
        "undo" => 0,
        "box" => 3,
        "cyl" | "cylinder" | "prism" => 4,
        "cone" | "frustum" => 4,
        "sphere" => 2,
        "ellipsoid" => 5,
        "capsule" => 4,
        "icosphere" => 2,
        "torus" => 3,
        "revolve" => 2,
        "arc_tube" => 7,
        "tube" => 3,
        "extrude2d" => 3,
        "pipe" | "hollow_cyl" => 5,
        "loft" => 3,
        "sheet" => 3,
        "nurbs_surface" => 7,
        "facets" => 3,
        "thread" | "helix" => 5,
        "sweep" => 2,
        "text3d" | "text" => 4,
        "gear" => 7,
        "bevel_gear" => 6,
        "worm" => 4,
        "heightfield" => 4,
        "conform" => 5,
        "load_csv" => 3,
        "load_json" => 2,
        "load_scene" | "load_solid" => 2,
        "load" | "import" => 3,
        "pivot" | "group" => 2,
        "camera" => 4,
        "light" => 5,
        "sun" => 4,
        "box_uv" => 3,
        "offset" => 2,
        "smooth" => 3,
        "flat" => 1,
        "between" => 2,
        "slope" => 2,
        "include" => 1,
        "tangents" => 4,
        "decal_anchor" | "anchor" => 6,
        _ => return None,
    })
}

/// Most positional arguments each pipeline op reads (not counting the piped mesh).
fn max_pipe_positional(op_name: &str) -> Option<usize> {
    Some(match op_name {
        "add" | "union" | "cut" | "sub" | "diff" | "intersect" => 1,
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => 3,
        "repair" => 3,
        "fillet2d" => 2,
        "chamfer2d" => 1,
        "offset2d" => 3,
        "union2d" | "cut2d" | "intersect2d" => 1,
        "extrude2d" => 2,
        "hull" => 0,
        "merge" => 0,
        "box_uv" => 2,
        "offset" => 1,
        "bevel" => 4,
        "shell" | "extrude" | "subsurf" | "subdiv" => 2,
        "inset" => 3,
        "move" | "translate" | "rot" | "rotate" | "scale" => 3,
        "color" => 4,
        "align_z0" => 1,
        "align" => 3,
        "on" | "place_on" => 2,
        "mat" | "material" => 5,
        "mirror" => 2,
        "pattern_linear" | "array" | "pattern_radial" | "radial" => 3,
        "decimate" | "lod" | "remesh" | "group" => 1,
        "flat" => 0,
        "pivot" => 1,
        "smooth" | "unwrap" | "uv" => 2,
        "tangents" => 3,
        "decal_anchor" | "anchor" => 6,
        "vcolor" | "bake_color" => 1,
        "solidify" | "deform" | "bisect" => 5,
        "intent" => 4,
        "imprint" => 2,
        "grid_on" => 5,
        _ => return None,
    })
}

fn check_positional_count(
    n: usize,
    max: Option<usize>,
    allowed_kw: Option<&[&str]>,
    ctx: &str,
) -> Result<(), String> {
    let Some(max) = max else { return Ok(()) };
    if n <= max {
        return Ok(());
    }
    let kws = match allowed_kw {
        Some(k) if !k.is_empty() => format!("; keywords: {}", k.join(", ")),
        _ => String::new(),
    };
    Err(format!(
        "{ctx}: takes at most {max} positional argument(s), got {n}{kws}"
    ))
}

/// `slots` names the parameter each positional argument fills, in order. Fails when there are more
/// positional arguments than slots, or when a filled slot's parameter is also given by keyword. Such
/// an argument used to be ignored: deform("curve", path=p, "x") warped along z.
fn check_positional_slots(
    n: usize,
    slots: &[&str],
    kw: &HashMap<String, Val>,
    ctx: &str,
) -> Result<(), String> {
    if n > slots.len() {
        return Err(format!(
            "{ctx}: takes at most {} positional argument(s) ({}), got {n}",
            slots.len(),
            slots.join(", ")
        ));
    }
    match slots[..n].iter().find(|s| kw.contains_key(**s)) {
        Some(s) => Err(format!(
            "{ctx}: parameter '{s}' passed both positionally and by keyword (positional order: {})",
            slots.join(", ")
        )),
        None => Ok(()),
    }
}

const CALL_NAMES: &[&str] = &[
    "box",
    "cyl",
    "cylinder",
    "prism",
    "cone",
    "frustum",
    "sphere",
    "icosphere",
    "torus",
    "revolve",
    "arc_tube",
    "tube",
    "extrude2d",
    "pipe",
    "hollow_cyl",
    "loft",
    "sheet",
    "facets",
    "thread",
    "helix",
    "sweep",
    "text3d",
    "text",
    "gear",
    "bevel_gear",
    "worm",
    "heightfield",
    "conform",
    "load_csv",
    "load_json",
    "load",
    "import",
    "load_scene",
    "load_solid",
    "include",
    "slope",
    "bezier",
    "nurbs",
    "bspline",
    "rect2d",
    "circle2d",
    "ellipse2d",
    "slot2d",
    "regpoly2d",
    "fillet2d",
    "chamfer2d",
    "offset2d",
    "union2d",
    "cut2d",
    "intersect2d",
    "clearance",
    "swing_clear",
    "slide_clear",
    "grounded",
    "connected",
    "section",
    "section_loops",
    "section_area",
    "volume",
    "size_x",
    "size_y",
    "size_z",
    "features",
    "facts",
    "checkpoint",
    "rollback",
    "undo",
    "units",
    "unit",
    "chord_tol",
    "del",
    "remove",
    "group",
    "inst",
    "instance",
    "between",
    "tangents",
    "decal_anchor",
    "anchor",
    "sqrt",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "abs",
    "deg",
    "rad",
    "floor",
    "ceil",
    "round",
    "min",
    "max",
    "clamp",
    "pow",
    "rand",
    "noise",
    "scatter",
    "len",
    "sum",
];

const PIPE_OP_NAMES: &[&str] = &[
    "add",
    "union",
    "cut",
    "sub",
    "diff",
    "intersect",
    "smooth_add",
    "sadd",
    "smooth_cut",
    "scut",
    "smooth_intersect",
    "sintersect",
    "repair",
    "fillet2d",
    "chamfer2d",
    "offset2d",
    "union2d",
    "cut2d",
    "intersect2d",
    "extrude2d",
    "bevel",
    "shell",
    "offset",
    "extrude",
    "inset",
    "subsurf",
    "subdiv",
    "move",
    "translate",
    "rot",
    "rotate",
    "scale",
    "align_z0",
    "align",
    "on",
    "place_on",
    "mat",
    "material",
    "color",
    "mirror",
    "pattern_linear",
    "array",
    "pattern_radial",
    "radial",
    "decimate",
    "lod",
    "smooth",
    "flat",
    "solidify",
    "deform",
    "unwrap",
    "uv",
    "tangents",
    "decal_anchor",
    "anchor",
    "vcolor",
    "bake_color",
    "remesh",
    "bisect",
    "imprint",
    "grid_on",
    "pivot",
    "group",
    "intent",
];

/// Render commands can look like typos for unrelated functions such as `sin`.
const RENDER_SCENE_NAMES: &[&str] = &[
    "camera", "light", "lamp", "sun", "spot", "point_light", "spot_light", "sun_light", "area_light", "env", "sky", "world",
];
const RENDER_SCENE_HINT: &str = " (frame a preview with the native CLI `sculta render --camera frame.json --out preview.png scene.sculta`. \
     Add lights in a renderer such as Jolteon)";

/// " — did you mean 'x'?" for the closest known name, plus the full list of accepted names.
fn unknown_name_hint(name: &str, known: &[&str]) -> String {
    // Meaning beats spelling: `cube` is one edit from `tube`, but it means `box`.
    match crate::repair::synonym(name) {
        Some(crate::repair::Synonym::Rename(k)) => return format!(" (did you mean '{k}'?); accepted: {}", known.join(", ")),
        Some(crate::repair::Synonym::Hint(h)) => return format!(" ({h})"),
        None => {}
    }
    let lower = name.to_lowercase();
    let suggestion = if RENDER_SCENE_NAMES.contains(&lower.as_str()) {
        RENDER_SCENE_HINT.to_string()
    } else {
        let best = known.iter().map(|k| (edit_distance(&lower, k), *k)).min();
        match best {
            Some((d, k)) if d <= 2.max(name.len() / 3) => format!(" (did you mean '{k}'?)"),
            _ => String::new(),
        }
    };
    format!("{suggestion}; accepted: {}", known.join(", "))
}

/// Append a compact 1-line usage signature when a progressive-topic op fails so agents can self-correct without an extra `inspect(topic=...)` turn.
fn attach_topic_usage_hint(name: &str, err: String) -> String {
    if let Some(usage) = crate::op_usage_hint(name) {
        if !err.contains("usage:") {
            return format!("{err} (usage: {usage})");
        }
    }
    err
}

fn is_reserved_constant(name: &str) -> bool {
    matches!(name, "true" | "True" | "false" | "False" | "pi" | "PI")
}

fn is_bare_selector_kw(id: &str) -> bool {
    matches!(
        id,
        "vertical"
            | "horizontal"
            | "top_rim"
            | "bottom_rim"
            | "outer_rim"
            | "rim"
            | "sharp"
            | "seam"
            | "imprint"
            | "cut_rim"
            | "boundary"
            | "all"
            | "top"
            | "bottom"
            | "front"
            | "back"
            | "left"
            | "right"
            | "sides"
            | "side"
            | "x"
            | "y"
            | "z"
            | "min"
            | "center"
            | "mid"
            | "max"
    )
}

fn is_builtin_name(name: &str) -> bool {
    CALL_NAMES.contains(&name)
        || PIPE_OP_NAMES.contains(&name)
        || matches!(name, "def" | "assert" | "for" | "in" | "range")
        || is_reserved_constant(name)
}

fn allowed_call_kwargs(name: &str) -> Option<&'static [&'static str]> {
    Some(match name {
        "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "abs" | "deg" | "rad" => &["x"],
        "atan2" => &["y", "x"],
        "floor" | "ceil" | "round" => &["x"],
        "min" | "max" => &[],
        "clamp" => &["x", "lo", "hi"],
        "lerp" => &["a", "b", "t"],
        "smoothstep" => &["edge0", "edge1", "e0", "e1", "x"],
        "sign" | "exp" | "log" => &["x"],
        "hypot" => &["a", "b", "x", "y"],
        "linspace" => &["start", "a", "stop", "b", "n", "count"],
        "rev" => &["xs", "list"],
        "pow" => &["base", "exp"],
        "rand" => &["i", "seed"],
        "noise" => &["x", "y", "z", "seed"],
        "scatter" => &["part", "mesh", "p", "count", "n", "seed", "faces", "tag"],
        "len" | "sum" => &["xs", "list"],
        "bezier" => &["points", "pts", "segs", "segments"],
        "nurbs" | "bspline" => &[
            "points", "pts", "degree", "deg", "segs", "segments", "weights",
        ],
        "spline" | "curve" => &["points", "pts", "segs", "segments", "n", "closed"],
        "clearance" => &["a", "b", "analytic"],
        "swing_clear" => &[
            "moving", "part", "a", "obstacle", "other", "b", "origin", "pivot", "at", "axis",
            "deg", "angle", "max_deg", "steps", "tol",
        ],
        "slide_clear" => &[
            "moving", "part", "a", "obstacle", "other", "b", "dir", "axis", "dist", "distance",
            "steps", "tol",
        ],
        "grounded" => &["part", "p", "z", "tol"],
        "connected" => &["part", "p", "tol"],
        "section" | "section_loops" | "section_area" => &["part", "p", "z"],
        "volume" | "size_x" | "size_y" | "size_z" => &["part", "p"],
        "rect2d" | "rrect" => &["w", "width", "h", "height", "at", "center", "r", "radius", "segs", "segments"],
        "circle2d" => &["r", "radius", "at", "center", "segs", "segments"],
        "ellipse2d" | "ellipse" => &["rx", "ry", "at", "center", "segs", "segments"],
        "superellipse" => &["a", "rx", "b", "ry", "n", "exp", "segs", "segments", "at", "center"],
        "lens" => &["a", "length", "l", "b", "width", "w", "segs", "segments", "at", "center"],
        "slot2d" => &["length", "len", "l", "width", "w", "at", "center", "segs", "segments"],
        "regpoly2d" => &["n", "sides", "r", "radius", "at", "center", "rot", "rotate"],
        "fillet2d" => &["points", "pts", "profile", "r", "radius", "segs", "segments"],
        "chamfer2d" => &["points", "pts", "profile", "d", "dist", "distance"],
        "offset2d" => &["points", "pts", "profile", "d", "delta", "dist", "join", "segs", "segments"],
        "union2d" | "cut2d" | "intersect2d" => &["a", "b", "other"],
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => {
            &["a", "b", "other", "r", "radius", "k", "voxel_size", "size"]
        }
        "repair" => &["mesh", "part", "weld_tol", "tol", "fill_holes", "fix_winding"],
        "features" | "facts" => &["part", "p"],
        "checkpoint" | "rollback" | "del" | "remove" => &["name", "tag"],
        "group" => &["path", "name", "parts", "children", "pivot"],
        "inst" | "instance" => &[
            "part", "mesh", "proto", "at", "pos", "rot", "rotate", "scale", "group", "parent",
            "name",
        ],
        "units" | "unit" => &["name", "unit"],
        "chord_tol" => &["tol", "tolerance", "error"],
        "undo" | "range" => &[],
        "box" => &["sx", "x", "w", "width", "sy", "y", "d", "depth", "sz", "z", "h", "height", "rot", "rotate", "at", "center", "z0"],
        "cyl" | "cylinder" | "prism" => &["r", "radius", "h", "height", "len", "length", "segs", "segments", "sides", "axis", "rot", "rotate", "at", "center", "z0"],
        "cone" | "frustum" => &["r0", "r_bot", "r_bottom", "r1", "r_top", "h", "height", "segs", "segments", "axis", "rot", "rotate", "at", "center", "z0"],
        "sphere" => &["r", "radius", "segs", "segments", "rings", "rot", "rotate", "at", "center", "z0"],
        "ellipsoid" => &["rx", "ry", "rz", "segs", "segments", "rings", "rot", "rotate", "at", "center", "z0"],
        "capsule" => &["r", "radius", "h", "height", "len", "length", "segs", "segments", "axis", "rot", "rotate", "at", "center", "z0"],
        "icosphere" => &["r", "radius", "subdiv", "subdivisions", "level", "levels", "rot", "rotate", "at", "center", "z0"],
        "torus" => &["R", "major", "r", "minor", "segs", "segments", "rings", "rot", "rotate", "at", "center", "z0"],
        "revolve" => &["profile", "points", "pts", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "arc_tube" => &["center", "at", "rx", "r_x", "rz", "r_z", "start", "start_deg", "a0", "end", "end_deg", "a1", "r", "tube_r", "radius", "segs", "segments", "arc_segs", "rot", "rotate", "z0"],
        "tube" => &["points", "pts", "r", "radius", "segs", "segments", "closed", "scale_end", "taper", "scales", "cap", "rot", "rotate", "at", "center", "z0"],
        "extrude2d" => &["points", "pts", "z0", "z1", "holes", "rot", "rotate", "at", "center"],
        "pipe" | "hollow_cyl" => &["r_out", "ro", "outer", "r", "r_in", "ri", "inner", "h", "height", "len", "length", "segs", "segments", "axis", "rot", "rotate", "at", "center", "z0"],
        "loft" => &["sections", "profiles", "segs", "segments", "thickness", "t", "wall", "align", "exact", "interp", "interpolation", "steps", "subdivs", "rot", "rotate", "at", "center", "z0"],
        "sheet" => &["rows", "grid", "points", "pts", "thickness", "t", "wall", "wrap_u", "closed", "open", "rot", "rotate", "at", "center", "z0"],
        "nurbs_surface" => &[
            "grid", "points", "pts", "ctrl", "weights", "degree_u", "deg_u", "degree_v", "deg_v",
            "tol", "tolerance", "thickness", "t", "wall", "wrap_u", "closed", "rot", "rotate",
            "at", "center", "z0",
        ],
        "facets" => &["points", "pts", "verts", "faces", "thickness", "t", "wall", "offset", "tags", "rot", "rotate", "at", "center", "z0"],
        "thread" | "helix" => &["r_minor", "r_min", "r_in", "r0", "r", "r_major", "r_maj", "r_out", "r1", "major", "minor", "pitch", "p", "turns", "n", "length", "h", "height", "segs", "segments", "rot", "rotate", "at", "center", "z0"],
        "sweep" => &["profile", "path", "closed", "scale_end", "taper", "scales", "cap", "twist", "twist_deg", "up", "rot", "rotate", "at", "center", "z0"],
        "text3d" | "text" => &[
            "text", "size", "h", "height", "depth", "d", "t", "font", "fontfile",
            "rot", "rotate", "at", "center", "z0",
        ],
        "gear" => &[
            "teeth", "z", "n", "module", "m", "h", "height", "pressure_angle", "pa",
            "bore", "bore_r", "helix", "helix_angle", "helix_steps", "steps",
            "internal", "rim", "rim_thickness",
            "rot", "rotate", "at", "center", "z0",
        ],
        "bevel_gear" => &[
            "teeth", "z", "n", "module", "m", "cone", "cone_angle", "face_width", "fw", "w",
            "pressure_angle", "pa", "bore", "bore_r",
            "rot", "rotate", "at", "center", "z0",
        ],
        "worm" => &[
            "module", "m", "starts", "length", "len", "l", "h", "pitch_radius", "rp", "r",
            "rot", "rotate", "at", "center", "z0",
        ],
        "heightfield" => &[
            "source", "path", "file", "grid", "heights", "cell", "cell_x", "cell_y",
            "base", "base_z", "z_scale", "scale_z",
            "rot", "rotate", "at", "center", "z0",
        ],
        "conform" => &[
            "profile", "points", "pts", "onto", "target", "mesh", "t", "thickness",
            "dir", "direction", "offset",
            "rot", "rotate", "at", "center", "z0",
        ],
        "load_csv" => &["path", "file", "header", "sep", "delimiter"],
        "load_json" => &["path", "file", "key"],
        "hull" => &["parts", "points", "pts", "rot", "rotate", "at", "center", "z0"],
        "merge" => &["parts", "meshes", "rot", "rotate", "at", "center", "z0"],
        "camera" => &["eye", "at", "pos", "target", "look_at", "up", "fov", "fov_deg", "znear", "zfar", "name"],
        "light" => &["kind", "type", "at", "pos", "target", "look_at", "color", "intensity", "inner_cone", "outer_cone", "name"],
        "sun" => &["at", "pos", "dir", "target", "color", "intensity", "name"],
        "box_uv" => &["mesh", "part", "scale", "s", "axis", "rect", "atlas"],
        "offset" => &["mesh", "part", "d", "dist", "distance", "offset"],
        "load_scene" => &["path", "yup", "frames"],
        "load_solid" => &["path", "yup"],
        "load" | "import" => &["path", "file", "yup", "union", "rot", "rotate", "at", "center", "z0"],
        "pivot" => &["mode", "at"],
        "smooth" => &["angle", "weighted"],
        "flat" => &[],
        "between" => &["a", "b"],
        "slope" => &["min", "min_deg", "max", "max_deg"],
        "include" => &["path", "file"],
        "tangents" => &["mode", "origin", "at", "axis"],
        "decal_anchor" | "anchor" => &[
            "part", "name", "size", "at", "origin", "normal", "up", "mode",
        ],
        _ => return None,
    })
}

fn allowed_pipe_kwargs(op_name: &str) -> Option<&'static [&'static str]> {
    Some(match op_name {
        "add" | "union" | "cut" | "sub" | "diff" | "intersect" => &["other", "at", "rot", "rotate"],
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => {
            &["other", "b", "r", "radius", "k", "voxel_size", "size", "at"]
        }
        "repair" => &["weld_tol", "tol", "fill_holes", "fix_winding"],
        "hull" => &[],
        "merge" => &[],
        "box_uv" => &["scale", "s", "axis", "rect", "atlas"],
        "offset" => &["d", "dist", "distance", "offset"],
        "fillet2d" => &["r", "radius", "segs", "segments"],
        "chamfer2d" => &["d", "dist", "distance"],
        "offset2d" => &["d", "delta", "dist", "join", "segs", "segments"],
        "union2d" | "cut2d" | "intersect2d" => &["other", "b"],
        "extrude2d" => &["z0", "z1", "holes", "rot", "rotate", "at", "center"],
        "bevel" => &["edges", "select", "w", "width", "r", "radius", "segs", "segments", "shape"],
        "shell" => &["t", "thickness", "wall", "open_top"],
        "extrude" => &["faces", "dist", "d"],
        "inset" => &["faces", "amt", "amount", "depth"],
        "subsurf" | "subdiv" => &["levels", "level", "n", "crease"],
        "move" | "translate" | "rot" | "rotate" | "scale" | "align_z0" | "flat" => &[],
        "color" => &["alpha", "opacity", "a", "faces", "tag"],
        "align" => &["axis", "mode", "val", "to"],
        "on" | "place_on" => &["base", "gap"],
        "mat" | "material" => &[
            "name",
            "color",
            "metallic",
            "m",
            "roughness",
            "r",
            "alpha",
            "opacity",
            "a",
            "emissive",
            "emissive_strength",
            "transmission",
            "ior",
            "double_sided",
            "texture",
            "map",
            "base_color_texture",
            "emissive_texture",
            "emissive_map",
            "faces",
            "tag",
        ],
        "mirror" => &["axis", "union"],
        "pattern_linear" | "array" => &["count", "n", "step", "union"],
        "pattern_radial" | "radial" => &["count", "n", "r", "radius", "axis", "union"],
        "decimate" | "lod" => &["ratio", "faces", "target_faces"],
        "smooth" => &["angle", "weighted"],
        "pivot" => &["mode", "at"],
        "solidify" => &["t", "thickness", "offset", "open_top"],
        "deform" => &[
            "mode", "axis", "path", "corners", "angle", "factor", "subdivs", "amount", "amp",
            "scale", "octaves", "seed",
        ],
        "unwrap" | "uv" => &["angle", "margin", "fn", "faces", "tag"],
        "tangents" => &["mode", "origin", "at", "axis"],
        "decal_anchor" | "anchor" => &["name", "size", "at", "origin", "normal", "up", "mode"],
        "vcolor" | "bake_color" => &[
            "color", "low", "high", "ramp", "axis", "sun", "shadow", "ambient", "steps", "ao",
            "faces", "tag", "multiply", "fn",
        ],
        "remesh" => &["voxel_size", "size"],
        "bisect" => &["normal", "offset", "clear_inner"],
        "imprint" => &["curves", "curve", "profile", "text", "faces", "tag", "closed"],
        "grid_on" => &["faces", "face", "sel", "tag", "du", "u", "dv", "v", "w", "width", "d", "depth", "t", "thickness", "origin", "at", "offset"],
        "group" => &["path", "name", "pivot"],
        "intent" => &["kind", "tag", "intent"],
        _ => return None,
    })
}

#[derive(Clone)]
struct MacroParam {
    name: String,
    default_range: Option<(usize, usize)>,
}

#[derive(Clone)]
struct MacroDef {
    toks: Arc<[(Tok, usize)]>,
    params: Vec<MacroParam>,
    body_start: usize,
    body_end: usize,
}

struct NameOnlyMaterial {
    line: usize,
    material: sculta_core::Material,
    used: bool,
    other_owner: Option<String>,
}

const MAX_INCLUDE_DEPTH: usize = 16;

struct Parser<'a> {
    toks: Arc<[(Tok, usize)]>,
    pos: usize,
    depth: usize,
    stmts: usize,
    comp_steps: usize,
    join_bytes_left: usize,
    macro_depth: usize,
    macro_calls: usize,
    current_dir: Option<std::path::PathBuf>,
    include_stack: Vec<String>,
    scene: &'a mut Scene,
    vars: HashMap<String, Val>,
    macros: HashMap<String, MacroDef>,
    last_stmt_bare_selector: Option<(usize, String, String)>,
    current_target: Option<String>,
    pending_group: Option<(String, Option<sculta_core::Pivot>)>,
    bool_read_depth: usize,
    consumed_reads: Vec<String>,
    refined_reads: Vec<String>,
    invariant_err: Option<crate::LangError>,
    /// First name-only assignment for each material in this evaluation.
    name_only_mats: HashMap<String, NameOnlyMaterial>,
    /// Statements to run side by side.
    #[cfg(not(target_arch = "wasm32"))]
    plan: crate::parallel::Plan,
}

#[inline]
fn is_boolean_op(name: &str) -> bool {
    matches!(name, "add" | "union" | "cut" | "sub" | "diff" | "intersect")
}

fn val_is_truthy(v: &Val) -> bool {
    match v {
        Val::Bool(b) => *b,
        Val::Num(n) => *n != 0.0,
        Val::Str(s) => !s.is_empty(),
        Val::List(xs) => !xs.is_empty(),
        Val::BareAxis(_) | Val::Mesh(_) | Val::Lambda(_) => true,
    }
}

fn slice_indices(len: usize, start: Option<i64>, stop: Option<i64>, step: i64) -> Vec<usize> {
    let n = len as i64;
    let clamp_idx = |v: i64, lo: i64, hi: i64| -> i64 {
        let r = if v < 0 { n + v } else { v };
        r.clamp(lo, hi)
    };
    let mut out = Vec::new();
    if step > 0 {
        let s = start.map_or(0, |v| clamp_idx(v, 0, n));
        let e = stop.map_or(n, |v| clamp_idx(v, 0, n));
        let mut i = s;
        while i < e {
            out.push(i as usize);
            i += step;
        }
    } else {
        let s = start.map_or(n - 1, |v| clamp_idx(v, -1, n - 1));
        let e = stop.map_or(-1, |v| clamp_idx(v, -1, n - 1));
        let mut i = s;
        while i > e {
            out.push(i as usize);
            i += step;
        }
    }
    out
}

fn apply_slice(
    val: Val,
    start: Option<i64>,
    stop: Option<i64>,
    step: i64,
    line: usize,
) -> Result<Val, String> {
    match val {
        Val::List(items) => {
            let idxs = slice_indices(items.len(), start, stop, step);
            Ok(Val::List(idxs.into_iter().map(|i| items[i].clone()).collect()))
        }
        Val::Str(s) => {
            let chars: Vec<char> = s.chars().collect();
            let idxs = slice_indices(chars.len(), start, stop, step);
            Ok(Val::Str(idxs.into_iter().map(|i| chars[i]).collect()))
        }
        _ => Err(format!(
            "line {line}: slicing with [start:stop:step] requires a list or string"
        )),
    }
}

fn parse_curve_points(val: &Val, ctx: &str) -> Result<(Vec<Vec3>, bool), String> {
    let Val::List(items) = val else {
        return Err(format!("{ctx}: expected list of 2D or 3D points"));
    };
    if items.is_empty() {
        return Err(format!("{ctx}: curve requires at least 2 control points"));
    }
    let is_2d = matches!(&items[0], Val::List(p) if p.len() == 2);
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        match it {
            Val::List(p) if is_2d && p.len() == 2 => {
                out.push(Vec3::new(p[0].as_num(ctx)?, p[1].as_num(ctx)?, 0.0));
            }
            Val::List(p) if !is_2d && p.len() == 3 => {
                out.push(Vec3::new(
                    p[0].as_num(ctx)?,
                    p[1].as_num(ctx)?,
                    p[2].as_num(ctx)?,
                ));
            }
            _ => {
                return Err(format!(
                    "{ctx}: expected uniform list of {} points",
                    if is_2d { "(x, y)" } else { "(x, y, z)" }
                ));
            }
        }
    }
    Ok((out, is_2d))
}

fn curve_points_to_val(pts: Vec<Vec3>, is_2d: bool) -> Val {
    Val::List(
        pts.into_iter()
            .map(|p| {
                if is_2d {
                    Val::List(vec![Val::Num(p.x), Val::Num(p.y)])
                } else {
                    Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)])
                }
            })
            .collect(),
    )
}

fn parse_revolve_profile(val: &Val, ctx: &str) -> Result<Vec<(f64, f64)>, String> {
    let Val::List(items) = val else {
        return Err(format!("{ctx}: expected list of (r, z) pairs"));
    };
    let mut out = Vec::with_capacity(items.len());
    for it in items {
        match it {
            Val::List(p) if p.len() == 2 => {
                out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
            }
            Val::List(p) if p.len() == 3 => {
                let z_extra = p[2].as_num(ctx)?;
                if z_extra.abs() > 1e-6 {
                    return Err(format!(
                        "{ctx}: 3D revolve profile points must lie in the z=0 plane (got z={z_extra})"
                    ));
                }
                out.push((p[0].as_num(ctx)?, p[1].as_num(ctx)?));
            }
            _ => return Err(format!("{ctx}: expected list of (r, z) pairs")),
        }
    }
    Ok(out)
}

fn collect_merge_meshes(val: &Val, out: &mut Vec<PolyMesh>, ctx: &str) -> Result<(), String> {
    match val {
        Val::Mesh(m) => {
            out.push((**m).clone());
            Ok(())
        }
        Val::List(items) => {
            for item in items {
                collect_merge_meshes(item, out, ctx)?;
            }
            Ok(())
        }
        _ => Err(format!("{ctx}: merge() expects meshes or lists of meshes")),
    }
}

fn merge_mesh_list(meshes: &[PolyMesh], ctx: &str) -> Result<PolyMesh, String> {
    if meshes.is_empty() {
        return Err(format!("{ctx}: merge() requires at least one mesh"));
    }
    let mut combined = meshes[0].clone();
    for m in &meshes[1..] {
        combined.append_mesh(m);
    }
    Ok(combined)
}

fn collect_hull_points(val: &Val, out: &mut Vec<Vec3>, ctx: &str) -> Result<(), String> {
    match val {
        Val::Mesh(m) => {
            out.extend_from_slice(&m.verts);
            Ok(())
        }
        Val::List(items) => {
            if items.len() == 3 && items.iter().all(|v| matches!(v, Val::Num(_))) {
                out.push(Vec3::new(
                    items[0].as_num(ctx)?,
                    items[1].as_num(ctx)?,
                    items[2].as_num(ctx)?,
                ));
                return Ok(());
            }
            for item in items {
                collect_hull_points(item, out, ctx)?;
            }
            Ok(())
        }
        _ => Err(format!(
            "{ctx}: hull() expects meshes, 3D points (x, y, z), or lists of them"
        )),
    }
}

/// Compact human-readable summary of the first operand in a boolean call token slice
/// (only called on the cold diagnostic path when a boolean perturbation occurs).
fn format_first_operand_label(toks: &[(Tok, usize)], start: usize, end: usize) -> Option<String> {
    let slice = toks.get(start..end.min(toks.len()))?;
    let mut i = 0usize;
    if matches!(slice.get(i).map(|t| &t.0), Some(Tok::LParen)) {
        i += 1;
    }
    let mut out = String::new();
    let mut depth = 0usize;
    while i < slice.len() {
        let tok = &slice[i].0;
        match tok {
            Tok::Comma if depth == 0 => break,
            Tok::RParen if depth == 0 => break,
            Tok::LParen => {
                if depth == 0 {
                    out.push_str("(...)");
                }
                depth += 1;
            }
            Tok::RParen => {
                depth = depth.saturating_sub(1);
            }
            Tok::LBracket => {
                if depth == 0 {
                    out.push_str("[...]");
                }
                depth += 1;
            }
            Tok::RBracket => {
                depth = depth.saturating_sub(1);
            }
            _ if depth > 0 => {}
            Tok::Ident(s) => out.push_str(s),
            Tok::Pipe => out.push_str(" | "),
            Tok::Eq => out.push('='),
            Tok::Num(n) => out.push_str(&format!("{n}")),
            Tok::Str(s) => out.push_str(&format!("\"{s}\"")),
            Tok::Plus => out.push('+'),
            Tok::Minus => out.push('-'),
            Tok::Star => out.push('*'),
            Tok::Slash => out.push('/'),
            _ => {}
        }
        if out.len() >= 48 {
            out.truncate(45);
            out.push_str("...");
            break;
        }
        i += 1;
    }
    let trimmed = out.trim();
    (!trimmed.is_empty()).then(|| trimmed.to_string())
}

#[inline]
fn is_smooth_boolean_op(name: &str) -> bool {
    matches!(
        name,
        "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect"
    )
}

#[inline]
fn is_sketch_pipe_op(name: &str) -> bool {
    matches!(
        name,
        "fillet2d" | "chamfer2d" | "offset2d" | "union2d" | "cut2d" | "intersect2d" | "extrude2d"
    )
}

fn loop_2d_to_val(pts: Vec<(f64, f64)>) -> Val {
    Val::List(
        pts.into_iter()
            .map(|(x, y)| Val::List(vec![Val::Num(x), Val::Num(y)]))
            .collect(),
    )
}

fn region_2d_to_val(mut loops: Vec<Vec<(f64, f64)>>) -> Val {
    if loops.len() == 1 {
        loop_2d_to_val(loops.remove(0))
    } else {
        Val::List(loops.into_iter().map(loop_2d_to_val).collect())
    }
}

fn is_cmp_tok(t: &Tok) -> bool {
    matches!(
        t,
        Tok::EqEq | Tok::BangEq | Tok::Lt | Tok::Le | Tok::Gt | Tok::Ge
    )
}

fn eval_comparison(op: &Tok, lhs: &Val, rhs: &Val, ctx: &str) -> Result<(bool, String), String> {
    let sym = match op {
        Tok::EqEq => "==",
        Tok::BangEq => "!=",
        Tok::Lt => "<",
        Tok::Le => "<=",
        Tok::Gt => ">",
        Tok::Ge => ">=",
        _ => return Err(format!("{ctx}: expected comparison operator")),
    };
    match (lhs, rhs) {
        (Val::Num(a), Val::Num(b)) => {
            if !a.is_finite() || !b.is_finite() {
                return Err(format!("{ctx}: non-finite number in comparison ({a} {sym} {b})"));
            }
            let tol = 1e-9 * (1.0 + a.abs().max(b.abs()));
            let ok = match op {
                Tok::EqEq => (a - b).abs() <= tol,
                Tok::BangEq => (a - b).abs() > tol,
                Tok::Lt => a < b,
                Tok::Le => *a <= b + 1e-12,
                Tok::Gt => a > b,
                Tok::Ge => *a >= b - 1e-12,
                _ => false,
            };
            let detail = format!("expected {a:.6} {sym} {b:.6} (delta={:+.6})", a - b);
            Ok((ok, detail))
        }
        (Val::Bool(a), Val::Bool(b)) => {
            let ok = match op {
                Tok::EqEq => a == b,
                Tok::BangEq => a != b,
                _ => {
                    return Err(format!(
                        "{ctx}: operator '{sym}' is not valid for booleans (use '==' or '!=')"
                    ))
                }
            };
            Ok((ok, format!("expected {a} {sym} {b}")))
        }
        (Val::List(a), Val::List(b)) => {
            let eq = if a.len() != b.len() {
                false
            } else {
                let mut all_eq = true;
                for (x, y) in a.iter().zip(b.iter()) {
                    let (item_eq, _) = eval_comparison(&Tok::EqEq, x, y, ctx)?;
                    if !item_eq {
                        all_eq = false;
                        break;
                    }
                }
                all_eq
            };
            let ok = match op {
                Tok::EqEq => eq,
                Tok::BangEq => !eq,
                _ => {
                    return Err(format!(
                        "{ctx}: operator '{sym}' is not valid for lists (use '==' or '!=')"
                    ))
                }
            };
            Ok((ok, format!("expected list (len {}) {sym} list (len {})", a.len(), b.len())))
        }
        (Val::Str(a), Val::Str(b)) => {
            let ok = match op {
                Tok::EqEq => a == b,
                Tok::BangEq => a != b,
                _ => {
                    return Err(format!(
                        "{ctx}: operator '{sym}' is not valid for strings (use '==' or '!=')"
                    ))
                }
            };
            Ok((ok, format!("expected \"{a}\" {sym} \"{b}\"")))
        }
        _ => Err(format!(
            "{ctx}: cannot compare incompatible values with '{sym}'"
        )),
    }
}

#[inline]
fn is_inplace_refinement_op(name: &str) -> bool {
    matches!(
        name,
        "bevel"
            | "shell"
            | "extrude"
            | "inset"
            | "subsurf"
            | "subdiv"
            | "mat"
            | "material"
            | "color"
            | "decimate"
            | "lod"
            | "smooth"
            | "flat"
            | "solidify"
            | "deform"
            | "unwrap"
            | "uv"
            | "remesh"
            | "repair"
            | "bisect"
    )
}

impl<'a> Parser<'a> {
    fn enter(&mut self) -> Result<(), String> {
        self.depth += 1;
        if self.depth > MAX_PARSE_DEPTH {
            // A bracket or call enters two parser levels (pipe, then unary), and the
            // statement itself takes the first two.
            return Err(format!(
                "line {}: expression nesting exceeds limit ({MAX_PARSE_DEPTH} parser levels). \
                 Brackets and calls use two levels each, so they can nest about {} deep; break nested expressions into named _tmp variables",
                self.line(),
                MAX_PARSE_DEPTH / 2 - 1
            ));
        }
        Ok(())
    }
    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].0
    }
    fn line(&self) -> usize {
        self.toks[self.pos].1
    }
    fn bump(&mut self) -> Tok {
        let t = self.toks[self.pos].0.clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }
    fn expect(&mut self, expected: &Tok) -> Result<(), String> {
        if self.peek() == expected {
            self.bump();
            Ok(())
        } else {
            Err(format!(
                "line {}: expected {}, got {}",
                self.line(),
                expected.describe(),
                self.peek().describe()
            ))
        }
    }

    fn run_stmts(&mut self) -> Result<(), String> {
        while !matches!(self.peek(), Tok::Eof) {
            while matches!(self.peek(), Tok::Newline) {
                self.bump();
            }
            if matches!(self.peek(), Tok::Eof) {
                break;
            }
            #[cfg(not(target_arch = "wasm32"))]
            if self.run_planned_region() {
                continue;
            }
            self.stmts += 1;
            let max_stmts = self.scene.max_statements;
            if max_stmts > 0 && self.stmts > max_stmts {
                return Err(format!(
                    "script exceeds maximum statement limit ({max_stmts}). \
                     Use list comprehensions, at=[...], inst(), or split across multiple eval calls"
                ));
            }
            self.parse_stmt()?;
            if !matches!(self.peek(), Tok::Newline | Tok::Eof) {
                return Err(format!(
                    "line {}: unexpected {} after end of statement (one statement per line, or separate with ';')",
                    self.line(),
                    self.peek().describe()
                ));
            }
            while matches!(self.peek(), Tok::Newline) {
                self.bump();
            }
        }
        Ok(())
    }

    fn run(&mut self) -> Result<(), String> {
        self.run_stmts()?;
        if let Some((line, name, sel)) = self.last_stmt_bare_selector.take() {
            let fallback = self.scene.last_part_name().unwrap_or("none").to_string();
            if self.scene.strict_manifold {
                return Err(format!(
                    "line {line}: '{name} = {sel}' evaluates to selector keyword '{sel}', not a part (no part '{name}' was created; export would fall back to '{fallback}')"
                ));
            }
            self.scene.push_warning(format!(
                "line {line}: '{name} = {sel}' evaluates to selector keyword '{sel}', not a part; exporting '{fallback}'"
            ));
        }
        self.warn_name_only_mats();
        Ok(())
    }

    /// Only warn when both definitions are used by faces in the final scene.
    /// A part can be replaced or deleted later in the script, and its palette
    /// can retain unused entries after reassignment.
    fn warn_name_only_mats(&mut self) {
        let mut checks = std::mem::take(&mut self.name_only_mats);
        if checks.is_empty() {
            return;
        }
        let mut previous = None;
        for node in self.scene.placed_nodes() {
            // Consecutive instances share their prototype.
            if previous.is_some_and(|mesh| Arc::ptr_eq(mesh, node.mesh)) {
                continue;
            }
            previous = Some(node.mesh);
            let materials = &node.mesh.materials;
            if !materials.iter().any(|m| checks.contains_key(&m.name)) {
                continue;
            }
            let mut used = vec![false; materials.len()];
            for face in &node.mesh.faces {
                if let Some(slot) = used.get_mut(face.mat_id as usize) {
                    *slot = true;
                }
            }
            for (mat, active) in materials.iter().zip(used) {
                if !active {
                    continue;
                }
                let Some(check) = checks.get_mut(&mat.name) else {
                    continue;
                };
                if *mat == check.material {
                    check.used = true;
                } else if check.other_owner.is_none() {
                    check.other_owner = Some(node.name.to_owned());
                }
            }
        }
        let mut conflicts: Vec<_> = checks
            .into_iter()
            .filter_map(|(name, check)| {
                check
                    .other_owner
                    .filter(|_| check.used)
                    .map(|owner| (check.line, name, owner))
            })
            .collect();
        conflicts.sort_unstable();
        for (line, name, owner) in conflicts {
            self.scene.push_warning(format!(
                "line {line}: mat(\"{name}\") with only a name creates a default material. To reuse the material on {owner}, repeat its arguments."
            ));
        }
    }

    fn map_scene_err(&mut self, ctx: &str, err: sculta_core::SceneError) -> String {
        let typed = crate::LangError::from_scene(ctx, err);
        let msg = typed.to_string();
        if typed.is_invariant_violation() {
            self.invariant_err = Some(typed);
        }
        msg
    }

    fn parse_stmt(&mut self) -> Result<(), String> {
        let stmt_line = self.line();
        self.last_stmt_bare_selector = None;
        self.current_target = None;
        self.pending_group = None;
        self.consumed_reads.clear();
        self.refined_reads.clear();
        // Check `def name(p1, p2=default) = expr`
        if matches!(self.peek(), Tok::Ident(s) if s == "def")
            && !matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::Eq))
        {
            return self.parse_def_stmt();
        }
        // Check `assert <expr> [, "msg"]`
        if matches!(self.peek(), Tok::Ident(s) if s == "assert")
            && !matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::Eq))
        {
            return self.parse_assert_stmt();
        }
        if matches!(
            self.toks.get(self.pos..self.pos + 3),
            Some([(Tok::Ident(f), _), (Tok::Ident(_), _), (Tok::Ident(inkw), _)])
                if f == "for" && inkw == "in"
        ) {
            return Err(pipe_expr::statement_for_error(stmt_line));
        }
        // Check `ID = expr`
        if let Tok::Ident(name) = self.peek().clone() {
            if self.pos + 1 < self.toks.len() && matches!(self.toks[self.pos + 1].0, Tok::Eq) {
                if is_reserved_constant(&name) {
                    return Err(format!(
                        "line {stmt_line}: cannot assign to built-in constant '{name}'"
                    ));
                }
                self.bump(); // ident
                self.bump(); // '='
                self.current_target = Some(name.clone());
                let rhs_start = self.pos;
                let (val, val_certs, val_checks) = self.parse_pipe_certified()?;
                let rhs_end = self.pos;
                if rhs_end == rhs_start + 1 {
                    if let Tok::Ident(ref rhs_id) = self.toks[rhs_start].0 {
                        if is_bare_selector_kw(rhs_id) && matches!(&val, Val::Str(s) | Val::BareAxis(s) if s == rhs_id)
                        {
                            self.last_stmt_bare_selector =
                                Some((stmt_line, name.clone(), rhs_id.clone()));
                        }
                    }
                }
                let stored_val = match val {
                    Val::Mesh(mut m) => {
                        if !name.starts_with('_') {
                            let ctx = format!("line {stmt_line}");
                            self.scene
                                .set_part_with_checks(
                                    name.clone(),
                                    Arc::unwrap_or_clone(m),
                                    val_certs,
                                    val_checks,
                                )
                                .map_err(|e| self.map_scene_err(&ctx, e))?;
                            if let Some((grp, pivot)) = self.pending_group.take() {
                                self.scene
                                    .set_part_group(&name, &grp)
                                    .map_err(|e| self.map_scene_err(&ctx, e))?;
                                if let Some(pivot) = pivot {
                                    self.scene
                                        .set_group_pivot(&grp, pivot)
                                        .map_err(|e| self.map_scene_err(&ctx, e))?;
                                }
                            }
                            crate::bare_expr::mark_provenance(
                                self.scene,
                                &name,
                                std::mem::take(&mut self.consumed_reads),
                                std::mem::take(&mut self.refined_reads),
                            );
                            // Keep Parser::vars synced with the winding-corrected mesh stored in Scene.
                            Val::Mesh(Arc::clone(
                                self.scene
                                    .get_part(&name)
                                    .map_err(|e| format!("line {stmt_line}: {e}"))?,
                            ))
                        } else {
                            if let Some((si, mf)) = val_certs {
                                if let Some(inner) = Arc::get_mut(&mut m) {
                                    inner.add_certificates(si, mf);
                                }
                            }
                            Val::Mesh(m)
                        }
                    }
                    Val::Num(n) => {
                        if !name.starts_with('_') && n.is_finite() {
                            self.scene.set_scalar(name.clone(), n);
                        }
                        Val::Num(n)
                    }
                    Val::List(items) if !name.starts_with('_') && items.iter().any(Val::contains_mesh) => {
                        let existing = if self.scene.get_part(&name).is_ok() {
                            format!("; the earlier part '{name}' is still in the scene and will be exported")
                        } else {
                            String::new()
                        };
                        self.scene.push_warning(format!(
                            "line {stmt_line}: '{name}' holds a list of meshes, which is not a scene part and is not exported; use '{name} = union([...])' for one part, or name it '_{name}' if it is a helper{existing}"
                        ));
                        Val::List(items)
                    }
                    other => other,
                };
                self.vars.insert(name, stored_val);
                return Ok(());
            }
        }
        let expr_start = self.pos;
        let (val, val_certs, val_checks) = self.parse_pipe_certified()?;
        match val {
            // A single standalone mesh in an empty scene is the implicit result.
            Val::Mesh(m) if self.scene.last_part_name().is_none() => {
                let ctx = format!("line {stmt_line}");
                self.scene
                    .set_part_with_checks(
                        "result",
                        Arc::unwrap_or_clone(m),
                        val_certs,
                        val_checks,
                    )
                    .map_err(|e| self.map_scene_err(&ctx, e))?;
                crate::bare_expr::mark_provenance(
                    self.scene,
                    "result",
                    std::mem::take(&mut self.consumed_reads),
                    std::mem::take(&mut self.refined_reads),
                );
            }
            Val::Mesh(_) => {
                let head = match &self.toks[expr_start..self.pos] {
                    // Reading an existing part does not create geometry.
                    [(Tok::Ident(id), _)] if self.scene.get_part(id).is_ok() => return Ok(()),
                    [(Tok::Ident(id), _), (Tok::Pipe, _), (Tok::Ident(op), _), rest @ ..]
                        if !id.starts_with('_') =>
                    {
                        let chained = rest.iter().any(|(t, _)| matches!(t, Tok::Pipe));
                        Some((id.as_str(), op.as_str(), chained))
                    }
                    _ => None,
                };
                return Err(crate::bare_expr::discarded_expr_error(stmt_line, head));
            }
            Val::List(items) if items.iter().any(Val::contains_mesh) => {
                return Err(format!(
                    "line {stmt_line}: standalone mesh list would be discarded. Assign it to a variable or combine it with 'part = union([...])'."
                ));
            }
            _ => {}
        }
        Ok(())
    }

    fn parse_def_stmt(&mut self) -> Result<(), String> {
        let def_line = self.line();
        self.bump(); // 'def'
        let macro_name = match self.bump() {
            Tok::Ident(s) => s,
            other => {
                return Err(format!(
                    "line {def_line}: expected macro name after 'def', got {}",
                    other.describe()
                ))
            }
        };
        if is_builtin_name(&macro_name) {
            return Err(format!(
                "line {def_line}: cannot redefine built-in '{macro_name}'"
            ));
        }
        self.expect(&Tok::LParen)?;
        let mut params: Vec<MacroParam> = Vec::new();
        let mut seen_default = false;
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            let p_line = self.line();
            let pname = match self.bump() {
                Tok::Ident(s) => s,
                other => {
                    return Err(format!(
                        "line {p_line}: expected parameter name in macro '{macro_name}', got {}",
                        other.describe()
                    ))
                }
            };
            if params.iter().any(|p| p.name == pname) {
                return Err(format!(
                    "line {p_line}: duplicate parameter '{pname}' in macro '{macro_name}'"
                ));
            }
            let default_range = if matches!(self.peek(), Tok::Eq) {
                self.bump(); // '='
                let d_start = self.pos;
                let mut p_depth = 0usize;
                let mut b_depth = 0usize;
                while !matches!(self.peek(), Tok::Eof) {
                    if p_depth == 0
                        && b_depth == 0
                        && matches!(self.peek(), Tok::Comma | Tok::RParen)
                    {
                        break;
                    }
                    match self.peek() {
                        Tok::LParen => p_depth += 1,
                        Tok::RParen => p_depth = p_depth.saturating_sub(1),
                        Tok::LBracket => b_depth += 1,
                        Tok::RBracket => b_depth = b_depth.saturating_sub(1),
                        _ => {}
                    }
                    self.bump();
                }
                let d_end = self.pos;
                if d_start == d_end {
                    return Err(format!(
                        "line {p_line}: missing default expression for parameter '{pname}' in macro '{macro_name}'"
                    ));
                }
                seen_default = true;
                Some((d_start, d_end))
            } else {
                if seen_default {
                    return Err(format!(
                        "line {p_line}: non-default parameter '{pname}' follows default parameter in macro '{macro_name}'"
                    ));
                }
                None
            };
            params.push(MacroParam {
                name: pname,
                default_range,
            });
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        self.expect(&Tok::Eq)?;
        let body_start = self.pos;
        let mut p_depth = 0usize;
        let mut b_depth = 0usize;
        while !matches!(self.peek(), Tok::Newline | Tok::Eof) {
            match self.peek() {
                Tok::LParen => p_depth += 1,
                Tok::RParen => {
                    if p_depth == 0 {
                        return Err(format!(
                            "line {}: unmatched ')' in macro '{macro_name}'",
                            self.line()
                        ));
                    }
                    p_depth -= 1;
                }
                Tok::LBracket => b_depth += 1,
                Tok::RBracket => {
                    if b_depth == 0 {
                        return Err(format!(
                            "line {}: unmatched ']' in macro '{macro_name}'",
                            self.line()
                        ));
                    }
                    b_depth -= 1;
                }
                _ => {}
            }
            self.bump();
        }
        if p_depth != 0 || b_depth != 0 {
            return Err(format!(
                "line {def_line}: unclosed delimiter in macro '{macro_name}'"
            ));
        }
        let body_end = self.pos;
        if body_start == body_end {
            return Err(format!(
                "line {def_line}: macro '{macro_name}' requires a body expression after '='"
            ));
        }
        self.macros.insert(
            macro_name,
            MacroDef {
                toks: Arc::clone(&self.toks),
                params,
                body_start,
                body_end,
            },
        );
        Ok(())
    }

    fn parse_assert_stmt(&mut self) -> Result<(), String> {
        let assert_line = self.line();
        let ctx = format!("line {assert_line}: assert");
        self.bump(); // 'assert'
        let (lhs, _, _) = self.parse_pipe_impl(false)?;
        let (ok, detail) = if is_cmp_tok(self.peek()) {
            let op = self.bump();
            let (rhs, _, _) = self.parse_pipe_impl(false)?;
            eval_comparison(&op, &lhs, &rhs, &ctx)?
        } else {
            let b = lhs.as_bool(&ctx)?;
            (b, "condition evaluated to false".to_string())
        };
        let custom_msg = if matches!(self.peek(), Tok::Comma) {
            self.bump();
            Some(self.parse_pipe()?.as_str(&ctx)?.to_string())
        } else {
            None
        };
        if !ok {
            let reason = match custom_msg {
                Some(m) => format!("{m} ({detail})"),
                None => detail,
            };
            let typed = crate::LangError::InvariantViolation {
                context: format!("line {assert_line}"),
                part: "assert".to_string(),
                reason,
            };
            let msg = typed.to_string();
            self.invariant_err = Some(typed);
            return Err(msg);
        }
        Ok(())
    }

    fn parse_pipe(&mut self) -> Result<Val, String> {
        let (mut val, certs, _) = self.parse_pipe_certified()?;
        if let (Val::Mesh(ref mut m), Some((si, mf))) = (&mut val, certs) {
            if let Some(inner) = Arc::get_mut(m) {
                inner.add_certificates(si, mf);
            }
        }
        Ok(val)
    }

    #[inline]
    fn parse_pipe_certified(&mut self) -> Result<PipeVal, String> {
        self.parse_ternary_certified()
    }

    fn find_ternary_if_else(&self) -> Option<(usize, usize)> {
        let mut depth = 0usize;
        let mut i = self.pos;
        let mut if_pos = None;
        while i < self.toks.len() {
            match &self.toks[i].0 {
                Tok::LParen | Tok::LBracket => depth += 1,
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                Tok::Comma | Tok::Colon | Tok::Newline | Tok::Eof if depth == 0 => break,
                Tok::Ident(s) if depth == 0 && s == "for" => break,
                Tok::Ident(s) if depth == 0 && s == "if" && if_pos.is_none() => {
                    if_pos = Some(i);
                }
                Tok::Ident(s) if depth == 0 && s == "else" => {
                    if let Some(ip) = if_pos {
                        return Some((ip, i));
                    }
                    break;
                }
                _ => {}
            }
            i += 1;
        }
        None
    }

    fn skip_expr_tokens(&mut self) {
        let mut depth = 0usize;
        while self.pos < self.toks.len() {
            match &self.toks[self.pos].0 {
                Tok::LParen | Tok::LBracket => depth += 1,
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                Tok::Comma | Tok::Colon | Tok::Newline | Tok::Eof if depth == 0 => break,
                Tok::Ident(s) if depth == 0 && matches!(s.as_str(), "for" | "else") => break,
                _ => {}
            }
            self.pos += 1;
        }
    }

    fn parse_ternary_certified(&mut self) -> Result<PipeVal, String> {
        if let Some((if_pos, else_pos)) = self.find_ternary_if_else() {
            self.enter()?;
            let res = (|| {
                let a_start = self.pos;
                self.pos = if_pos + 1;
                let (cond_val, _, _) = self.parse_or_certified()?;
                if self.pos != else_pos {
                    return Err(format!(
                        "line {}: expected 'else' after conditional expression",
                        self.line()
                    ));
                }
                if val_is_truthy(&cond_val) {
                    self.pos = a_start;
                    let then_res = self.parse_or_certified()?;
                    if self.pos != if_pos {
                        return Err(format!(
                            "line {}: unexpected token before 'if'",
                            self.line()
                        ));
                    }
                    self.pos = else_pos + 1;
                    self.skip_expr_tokens();
                    Ok(then_res)
                } else {
                    self.pos = else_pos + 1;
                    self.parse_ternary_certified()
                }
            })();
            self.leave();
            return res;
        }
        self.parse_or_certified()
    }

    fn parse_or_certified(&mut self) -> Result<PipeVal, String> {
        let mut lhs = self.parse_and_certified()?;
        while matches!(self.peek(), Tok::Ident(s) if s == "or") {
            self.bump();
            if val_is_truthy(&lhs.0) {
                self.skip_bool_rhs(false);
                lhs = (Val::Bool(true), None, (None, None));
            } else {
                let (rhs, _, _) = self.parse_and_certified()?;
                lhs = (Val::Bool(val_is_truthy(&rhs)), None, (None, None));
            }
        }
        Ok(lhs)
    }

    fn parse_and_certified(&mut self) -> Result<PipeVal, String> {
        let mut lhs = self.parse_not_certified()?;
        while matches!(self.peek(), Tok::Ident(s) if s == "and") {
            self.bump();
            if !val_is_truthy(&lhs.0) {
                self.skip_bool_rhs(true);
                lhs = (Val::Bool(false), None, (None, None));
            } else {
                let (rhs, _, _) = self.parse_not_certified()?;
                lhs = (Val::Bool(val_is_truthy(&rhs)), None, (None, None));
            }
        }
        Ok(lhs)
    }

    fn skip_bool_rhs(&mut self, stop_on_or: bool) {
        let mut depth = 0usize;
        while self.pos < self.toks.len() {
            match &self.toks[self.pos].0 {
                Tok::LParen | Tok::LBracket => depth += 1,
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                }
                Tok::Comma | Tok::Colon | Tok::Newline | Tok::Eof if depth == 0 => break,
                Tok::Ident(s)
                    if depth == 0
                        && (matches!(s.as_str(), "if" | "else" | "for")
                            || (stop_on_or && s == "or")) =>
                {
                    break;
                }
                _ => {}
            }
            self.pos += 1;
        }
    }

    fn parse_not_certified(&mut self) -> Result<PipeVal, String> {
        if matches!(self.peek(), Tok::Ident(s) if s == "not")
            && !matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::LParen | Tok::Eq))
            && !self.vars.contains_key("not")
            && self.scene.get_part("not").is_err()
        {
            self.bump();
            let (v, _, _) = self.parse_not_certified()?;
            return Ok((Val::Bool(!val_is_truthy(&v)), None, (None, None)));
        }
        self.parse_pipe_impl(true)
    }

    fn parse_pipe_impl(&mut self, allow_cmp: bool) -> Result<PipeVal, String> {
        self.enter()?;
        let res = (|| {
            let head_start = self.pos;
            let mut cur = self.parse_add()?;
            let head_ident = if self.pos == head_start + 1 {
                if let Tok::Ident(ref id) = self.toks[head_start].0 {
                    Some(id.clone())
                } else {
                    None
                }
            } else {
                None
            };
            let mut used_bool_op = false;
            let mut used_refine_op = false;
            let mut pipe_certs: Option<(bool, bool)> = None;
            let mut pipe_checks: CachedChecks =
                if let (Some(id), Val::Mesh(m)) = (head_ident.as_deref(), &cur) {
                    self.scene.part_checks_for_arc(id, m).unwrap_or((None, None))
                } else {
                    (None, None)
                };
            let mut first_pipe = true;
            while matches!(self.peek(), Tok::Pipe) {
                self.bump();
                let line = self.line();
                let op_name = match self.bump() {
                    Tok::Ident(s) => s,
                    other => {
                        return Err(format!(
                            "line {line}: expected op name after '|', got {}",
                            other.describe()
                        ))
                    }
                };
                let is_bool = is_boolean_op(&op_name) || is_smooth_boolean_op(&op_name);
                if is_inplace_refinement_op(&op_name) {
                    used_refine_op = true;
                }
                if is_bool {
                    self.bool_read_depth += 1;
                }
                let arg_tok_start = self.pos;
                let args_res = self.parse_call_args();
                let arg_tok_end = self.pos;
                if is_bool {
                    self.bool_read_depth = self.bool_read_depth.saturating_sub(1);
                    used_bool_op = true;
                }
                let (pos_args, kw_args) = args_res?;
                if let Some(mdef) = self.macros.get(&op_name).cloned() {
                    first_pipe = false;
                    pipe_certs = None;
                    pipe_checks = (None, None);
                    let mut call_pos = Vec::with_capacity(pos_args.len() + 1);
                    call_pos.push(cur);
                    call_pos.extend(pos_args);
                    cur = self.eval_macro_call(&op_name, mdef, call_pos, kw_args, line)?;
                    continue;
                }
                if is_sketch_pipe_op(&op_name) {
                    first_pipe = false;
                    pipe_certs = None;
                    pipe_checks = (None, None);
                    cur = self.apply_sketch_pipe_op(cur, &op_name, pos_args, kw_args, line)?;
                    continue;
                }
                let was_list = matches!(cur, Val::List(_));
                if was_list && op_name == "hull" && pos_args.is_empty() && kw_args.is_empty() {
                    let mut pts = Vec::new();
                    collect_hull_points(&cur, &mut pts, &format!("line {line}: | hull()"))?;
                    let op_id = self.scene.next_op();
                    let h = sculta_core::ops::convex_hull_points(&pts, op_id)
                        .map_err(|e| format!("line {line}: | hull(): {e}"))?;
                    first_pipe = false;
                    pipe_certs = Some((true, true));
                    pipe_checks = (None, None);
                    cur = Val::Mesh(Arc::new(h));
                    continue;
                }
                if was_list && op_name == "merge" && pos_args.is_empty() && kw_args.is_empty() {
                    let mut meshes = Vec::new();
                    collect_merge_meshes(&cur, &mut meshes, &format!("line {line}: | merge()"))?;
                    let merged = merge_mesh_list(&meshes, &format!("line {line}: | merge()"))?;
                    first_pipe = false;
                    pipe_certs = None;
                    pipe_checks = (None, None);
                    cur = Val::Mesh(Arc::new(merged));
                    continue;
                }
                let base = self.mesh_or_union(cur, &format!("line {line}: pipe into '{op_name}'"))?;
                if was_list
                    && pos_args.is_empty()
                    && kw_args.is_empty()
                    && matches!(op_name.as_str(), "add" | "union")
                {
                    first_pipe = false;
                    pipe_certs = None;
                    pipe_checks = (None, None);
                    cur = Val::Mesh(base);
                    continue;
                }
                let in_certs = if first_pipe {
                    head_ident
                        .as_deref()
                        .and_then(|id| self.scene.part_certificates_for_arc(id, &base))
                } else {
                    pipe_certs
                };
                let in_checks = if first_pipe {
                    head_ident
                        .as_deref()
                        .and_then(|id| self.scene.part_checks_for_arc(id, &base))
                        .unwrap_or((None, None))
                } else {
                    pipe_checks
                };
                first_pipe = false;
                let (next_mesh, next_certs, next_checks) = self.apply_pipe_op_certified(
                    base,
                    in_certs,
                    in_checks,
                    &op_name,
                    pos_args,
                    kw_args,
                    line,
                    head_ident.as_deref(),
                    Some((arg_tok_start, arg_tok_end)),
                )?;
                pipe_certs = next_certs;
                pipe_checks = next_checks;
                cur = Val::Mesh(Arc::new(next_mesh));
            }
            if let Some(id) = head_ident {
                if self.scene.get_part(&id).is_ok() {
                    if used_bool_op {
                        self.consumed_reads.push(id);
                    } else if used_refine_op {
                        self.refined_reads.push(id);
                    }
                }
            }
            if allow_cmp && is_cmp_tok(self.peek()) {
                let cmp_line = self.line();
                let op = self.bump();
                let (rhs, _, _) = self.parse_pipe_impl(false)?;
                let (ok, _) =
                    eval_comparison(&op, &cur, &rhs, &format!("line {cmp_line}: comparison"))?;
                return Ok((Val::Bool(ok), None, (None, None)));
            }
            Ok((cur, pipe_certs, pipe_checks))
        })();
        self.leave();
        res
    }

    fn parse_add(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_mul()?;
        while matches!(self.peek(), Tok::Plus | Tok::Minus) {
            let line = self.line();
            let op = self.bump();
            let rhs = self.parse_mul()?;
            let ctx = format!("line {line}: arithmetic");
            // `"book_" + n` joins strings (and numbers) so a palette macro can
            // mint a distinct material name per colour (#445). `-` never joins.
            if op == Tok::Plus && (matches!(lhs, Val::Str(_)) || matches!(rhs, Val::Str(_))) {
                let mut text = lhs.into_concat_text(&ctx)?;
                let suffix = rhs.into_concat_text(&ctx)?;
                self.join_bytes_left = self.join_bytes_left
                    .checked_sub(text.len().saturating_add(suffix.len()))
                    .ok_or_else(|| format!("{ctx}: string joins exceed {MAX_JOIN_BYTES} bytes per evaluation"))?;
                text.push_str(&suffix);
                lhs = Val::Str(text);
                continue;
            }
            lhs = match (op, lhs, rhs) {
                (Tok::Plus, Val::List(xs), Val::List(ys)) => {
                    Val::List(pipe_expr::concat_lists(xs, ys, MAX_BATCH_POINTS, &ctx)?)
                }
                (Tok::Plus, Val::List(_), _) | (Tok::Plus, _, Val::List(_)) => {
                    return Err(format!("{ctx}: '+' requires two numbers or two lists"));
                }
                (op, l, r) => {
                    let a = l.as_num(&ctx)?;
                    let b = r.as_num(&ctx)?;
                    let v = if op == Tok::Plus { a + b } else { a - b };
                    Val::Num(check_finite(v, &ctx)?)
                }
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Val, String> {
        let mut lhs = self.parse_unary()?;
        while matches!(
            self.peek(),
            Tok::Star | Tok::Slash | Tok::SlashSlash | Tok::Percent
        ) {
            let line = self.line();
            let op = self.bump();
            let rhs = self.parse_unary()?;
            let ctx = format!("line {line}: arithmetic");
            let a = lhs.as_num(&ctx)?;
            let b = rhs.as_num(&ctx)?;
            let r = match op {
                Tok::Star => a * b,
                Tok::Slash => a / b,
                Tok::SlashSlash => {
                    pipe_expr::floored_div(a, b).ok_or_else(|| format!("{ctx}: '//' by zero"))?
                }
                _ => pipe_expr::floored_rem(a, b).ok_or_else(|| format!("{ctx}: '%' by zero"))?,
            };
            lhs = Val::Num(check_finite(r, &ctx)?);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Val, String> {
        self.enter()?;
        let res = if matches!(self.peek(), Tok::Minus) {
            let line = self.line();
            self.bump();
            let v = self.parse_unary()?;
            match v {
                Val::Str(ref s) | Val::BareAxis(ref s) if matches!(s.as_str(), "x" | "y" | "z") => {
                    Ok(Val::Str(format!("-{s}")))
                }
                other => Ok(Val::Num(-other.as_num(&format!("line {line}: unary '-'"))?)),
            }
        } else if matches!(self.peek(), Tok::Plus) {
            self.bump();
            self.parse_unary()
        } else {
            self.parse_power()
        };
        self.leave();
        res
    }

    fn parse_power(&mut self) -> Result<Val, String> {
        let lhs = self.parse_postfix()?;
        if matches!(self.peek(), Tok::StarStar) {
            let line = self.line();
            self.bump();
            let rhs = self.parse_unary()?;
            let ctx = format!("line {line}: '**'");
            let a = lhs.as_num(&ctx)?;
            let b = rhs.as_num(&ctx)?;
            return Ok(Val::Num(check_finite(a.powf(b), &ctx)?));
        }
        Ok(lhs)
    }

    fn parse_postfix(&mut self) -> Result<Val, String> {
        let mut val = self.parse_atom()?;
        while matches!(self.peek(), Tok::LBracket) {
            let line = self.line();
            self.bump(); // '['
            let parse_opt_int = |this: &mut Self| -> Result<Option<i64>, String> {
                if matches!(this.peek(), Tok::Colon | Tok::RBracket) {
                    return Ok(None);
                }
                let v = this.parse_pipe()?;
                let f = v.as_num(&format!("line {line}: list index"))?;
                if !f.is_finite() || f.fract() != 0.0 || f.abs() > 1e12 {
                    return Err(format!("line {line}: list index must be an integer, got {f}"));
                }
                Ok(Some(f as i64))
            };
            let first = parse_opt_int(self)?;
            if matches!(self.peek(), Tok::Colon) {
                self.bump(); // first ':'
                let stop = parse_opt_int(self)?;
                let step = if matches!(self.peek(), Tok::Colon) {
                    self.bump(); // second ':'
                    parse_opt_int(self)?.unwrap_or(1)
                } else {
                    1
                };
                self.expect(&Tok::RBracket)?;
                if step == 0 {
                    return Err(format!("line {line}: slice step cannot be zero"));
                }
                val = apply_slice(val, first, stop, step, line)?;
                continue;
            }
            self.expect(&Tok::RBracket)?;
            let idx_i = first.ok_or_else(|| format!("line {line}: missing list index"))?;
            match val {
                Val::List(mut items) => {
                    let len = items.len() as i64;
                    let resolved = if idx_i < 0 { len + idx_i } else { idx_i };
                    if resolved < 0 || resolved >= len {
                        return Err(format!(
                            "line {line}: index {idx_i} out of range for list of length {len}"
                        ));
                    }
                    val = items.swap_remove(resolved as usize);
                }
                Val::Str(s) => {
                    let chars: Vec<char> = s.chars().collect();
                    let len = chars.len() as i64;
                    let resolved = if idx_i < 0 { len + idx_i } else { idx_i };
                    if resolved < 0 || resolved >= len {
                        return Err(format!(
                            "line {line}: index {idx_i} out of range for string of length {len}"
                        ));
                    }
                    val = Val::Str(chars[resolved as usize].to_string());
                }
                other => {
                    let kind = match other {
                        Val::Num(_) => "number",
                        Val::Bool(_) => "boolean",
                        Val::Str(_) => unreachable!(),
                        Val::BareAxis(_) => "axis",
                        Val::Mesh(_) => "mesh",
                        Val::Lambda(_) => "function",
                        Val::List(_) => unreachable!(),
                    };
                    return Err(format!(
                        "line {line}: cannot index into {kind} with [...] (only lists, tuples and strings are indexable)"
                    ));
                }
            }
        }
        Ok(val)
    }

    fn parse_atom(&mut self) -> Result<Val, String> {
        let line = self.line();
        match self.bump() {
            Tok::Num(n) => Ok(Val::Num(n)),
            Tok::Str(s) => Ok(Val::Str(s)),
            Tok::LParen => {
                // Check for inline lambda `(p, n) -> expr` or `(p) -> expr` (#167).
                if let Some((params, after_arrow)) = self.try_peek_paren_lambda() {
                    self.pos = after_arrow;
                    let body_start = self.pos;
                    let body_end = self.scan_lambda_body_end();
                    self.pos = body_end;
                    return Ok(Val::Lambda(LambdaDef {
                        params,
                        toks: Arc::clone(&self.toks),
                        body_start,
                        body_end,
                    }));
                }
                if matches!(self.peek(), Tok::RParen) {
                    self.bump();
                    return Ok(Val::List(Vec::new()));
                }
                let first = self.parse_pipe()?;
                if matches!(self.peek(), Tok::Comma) {
                    let mut items = vec![first];
                    while matches!(self.peek(), Tok::Comma) {
                        self.bump();
                        if matches!(self.peek(), Tok::RParen) {
                            break;
                        }
                        items.push(self.parse_pipe()?);
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Val::List(items))
                } else {
                    self.expect(&Tok::RParen)?;
                    Ok(first)
                }
            }
            Tok::LBracket => {
                if let Some(for_pos) = self.find_list_comp_for() {
                    return self.parse_list_comp(self.pos, for_pos, line);
                }
                let mut items = Vec::new();
                while !matches!(self.peek(), Tok::RBracket | Tok::Eof) {
                    items.push(self.parse_pipe()?);
                    if matches!(self.peek(), Tok::Comma) {
                        self.bump();
                    } else {
                        break;
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Val::List(items))
            }
            Tok::Ident(id) => {
                // Single-parameter inline lambda `p -> expr` (#167).
                if matches!(self.peek(), Tok::Arrow) {
                    self.bump(); // '->'
                    let body_start = self.pos;
                    let body_end = self.scan_lambda_body_end();
                    self.pos = body_end;
                    return Ok(Val::Lambda(LambdaDef {
                        params: vec![id],
                        toks: Arc::clone(&self.toks),
                        body_start,
                        body_end,
                    }));
                }
                if matches!(self.peek(), Tok::LParen) {
                    let is_bool = is_boolean_op(&id) || is_smooth_boolean_op(&id);
                    if is_bool {
                        self.bool_read_depth += 1;
                    }
                    let args_res = self.parse_call_args_named();
                    if is_bool {
                        self.bool_read_depth = self.bool_read_depth.saturating_sub(1);
                    }
                    let (pos_args, kw_args, arg_names) = args_res?;
                    if is_inplace_refinement_op(&id) {
                        if let Some(Some(src_name)) = arg_names.pos.first() {
                            if self.scene.get_part(src_name).is_ok() {
                                self.refined_reads.push(src_name.clone());
                            }
                        }
                    }
                    return self.eval_call(&id, pos_args, kw_args, &arg_names, line);
                }
                match id.as_str() {
                    "true" | "True" => Ok(Val::Bool(true)),
                    "false" | "False" => Ok(Val::Bool(false)),
                    "pi" | "PI" => Ok(Val::Num(PI)),
                    _ => {
                        if let Some(v) = self.vars.get(&id) {
                            if self.bool_read_depth > 0 && self.scene.get_part(&id).is_ok() {
                                self.consumed_reads.push(id.clone());
                            }
                            Ok(v.clone())
                        } else if let Ok(m) = self.scene.get_part(&id) {
                            if self.bool_read_depth > 0 {
                                self.consumed_reads.push(id.clone());
                            }
                            Ok(Val::Mesh(Arc::clone(m)))
                        } else if let Some(mdef) = self.macros.get(&id) {
                            Ok(Val::Lambda(LambdaDef {
                                params: mdef.params.iter().map(|p| p.name.clone()).collect(),
                                toks: Arc::clone(&mdef.toks),
                                body_start: mdef.body_start,
                                body_end: mdef.body_end,
                            }))
                        } else if matches!(id.as_str(), "x" | "y" | "z") {
                            Ok(Val::BareAxis(id))
                        } else if is_bare_selector_kw(id.as_str()) {
                            Ok(Val::Str(id))
                        } else {
                            let mut candidates: Vec<String> = self.vars.keys().cloned().collect();
                            for p in self.scene.part_names() {
                                if !self.vars.contains_key(&p) {
                                    candidates.push(p);
                                }
                            }
                            let lower = id.to_lowercase();
                            let best = candidates
                                .iter()
                                .map(|k| (edit_distance(&lower, &k.to_lowercase()), k.as_str()))
                                .min();
                            let hint = match best {
                                Some((d, k)) if d <= 2.max(id.len() / 3) => format!(" (did you mean '{k}'?)"),
                                _ if id.starts_with('_') => {
                                    " (`_`-prefixed names are local to a single eval and are not saved to the scene)"
                                        .into()
                                }
                                _ => String::new(),
                            };
                            Err(format!("line {line}: unknown identifier '{id}'{hint}"))
                        }
                    }
                }
            }
            other => Err(format!("line {line}: unexpected {}", other.describe())),
        }
    }

    /// Look ahead from just after `[` for a top-level `for` keyword before any depth-0 `,` or `]`.
    fn find_list_comp_for(&self) -> Option<usize> {
        let mut k = self.pos;
        let mut p_depth = 0usize;
        let mut b_depth = 0usize;
        while k < self.toks.len() {
            match &self.toks[k].0 {
                Tok::Eof => return None,
                Tok::LParen => p_depth += 1,
                Tok::RParen => p_depth = p_depth.saturating_sub(1),
                Tok::LBracket => b_depth += 1,
                Tok::RBracket => {
                    if b_depth == 0 && p_depth == 0 {
                        return None;
                    }
                    b_depth = b_depth.saturating_sub(1);
                }
                Tok::Comma if p_depth == 0 && b_depth == 0 => return None,
                Tok::Ident(s) if p_depth == 0 && b_depth == 0 && s == "for" => return Some(k),
                _ => {}
            }
            k += 1;
        }
        None
    }

    fn parse_list_comp(
        &mut self,
        body_start: usize,
        for_pos: usize,
        line: usize,
    ) -> Result<Val, String> {
        struct CompClause {
            var_names: Vec<String>,
            unpack: bool,
            iter_start: usize,
            iter_end: usize,
            is_range: bool,
        }

        let ctx = format!("line {line}: list comprehension");
        if body_start == for_pos {
            return Err(format!("{ctx}: missing expression before 'for'"));
        }
        let mut clauses: Vec<CompClause> = Vec::new();
        self.pos = for_pos;
        while matches!(self.peek(), Tok::Ident(s) if s == "for") {
            self.enter()?;
            self.bump(); // 'for'
            let (var_names, unpack) = self.parse_comp_targets(&ctx)?;
            match self.bump() {
                Tok::Ident(ref s) if s == "in" => {}
                other => {
                    for _ in 0..=clauses.len() {
                        self.leave();
                    }
                    return Err(format!(
                        "{ctx}: expected 'in' after '{}', got {}",
                        var_names.join(", "),
                        other.describe()
                    ));
                }
            }
            let iter_start = self.pos;
            let is_range = matches!(self.peek(), Tok::Ident(s) if s == "range")
                && matches!(self.toks.get(self.pos + 1).map(|t| &t.0), Some(Tok::LParen));
            let mut p_depth = 0usize;
            let mut b_depth = 0usize;
            let mut iter_end = None;
            while self.pos < self.toks.len() {
                match self.peek() {
                    Tok::Eof => break,
                    Tok::LParen => p_depth += 1,
                    Tok::RParen => p_depth = p_depth.saturating_sub(1),
                    Tok::LBracket => b_depth += 1,
                    Tok::RBracket if p_depth == 0 && b_depth == 0 => {
                        iter_end = Some(self.pos);
                        break;
                    }
                    Tok::RBracket => b_depth = b_depth.saturating_sub(1),
                    Tok::Ident(s) if p_depth == 0 && b_depth == 0 && s == "for" => {
                        iter_end = Some(self.pos);
                        break;
                    }
                    _ => {}
                }
                self.bump();
            }
            let Some(end_pos) = iter_end else {
                for _ in 0..=clauses.len() {
                    self.leave();
                }
                return Err(format!("{ctx}: missing closing ']' in list comprehension"));
            };
            if iter_start == end_pos {
                for _ in 0..=clauses.len() {
                    self.leave();
                }
                return Err(format!("{ctx}: missing iterable expression after 'in'"));
            }
            clauses.push(CompClause {
                var_names,
                unpack,
                iter_start,
                iter_end: end_pos,
                is_range,
            });
        }
        let close_res = self.expect(&Tok::RBracket);
        for _ in 0..clauses.len() {
            self.leave();
        }
        close_res?;
        let after_bracket = self.pos;

        fn eval_clauses(
            parser: &mut Parser<'_>,
            clauses: &[CompClause],
            clause_idx: usize,
            body_start: usize,
            for_pos: usize,
            ctx: &str,
            out: &mut Vec<Val>,
        ) -> Result<(), String> {
            if clause_idx == clauses.len() {
                parser.comp_steps += 1;
                if parser.comp_steps > MAX_TOTAL_COMP_STEPS {
                    return Err(format!(
                        "{ctx}: total list comprehension iterations exceed limit ({MAX_TOTAL_COMP_STEPS}). \
                         Reduce nested comprehension size, use array()/radial()/inst(), or split across eval calls"
                    ));
                }
                parser.pos = body_start;
                let item_val = parser.parse_pipe()?;
                if parser.pos != for_pos {
                    return Err(format!(
                        "line {}: unexpected {} before 'for' in list comprehension",
                        parser.line(),
                        parser.peek().describe()
                    ));
                }
                out.push(item_val);
                return Ok(());
            }
            let cl = &clauses[clause_idx];
            parser.pos = cl.iter_start;
            let items = if cl.is_range {
                parser.bump(); // "range"
                let (r_pos, r_kw) = parser.parse_call_args()?;
                if parser.pos != cl.iter_end {
                    return Err(format!(
                        "line {}: unexpected {} in list comprehension iterable",
                        parser.line(),
                        parser.peek().describe()
                    ));
                }
                pipe_expr::expand_range(r_pos, r_kw, MAX_COMP_ITERS, ctx)?
            } else {
                let iter_val = parser.parse_pipe()?;
                if parser.pos != cl.iter_end {
                    return Err(format!(
                        "line {}: unexpected {} in list comprehension iterable",
                        parser.line(),
                        parser.peek().describe()
                    ));
                }
                pipe_expr::expect_comp_list(iter_val, MAX_COMP_ITERS, ctx)?
            };

            let prev_vars: Vec<(String, Option<Val>)> = cl
                .var_names
                .iter()
                .map(|n| (n.clone(), parser.vars.get(n).cloned()))
                .collect();
            let item_count = items.len();
            let step_res: Result<(), String> = (|| {
                for (idx, item) in items.into_iter().enumerate() {
                    if !cl.unpack {
                        parser.vars.insert(cl.var_names[0].clone(), item);
                    } else {
                        let values = pipe_expr::unpack_comp_item(
                            item,
                            cl.var_names.len(),
                            idx,
                            item_count,
                            ctx,
                        )?;
                        for (name, v) in cl.var_names.iter().zip(values) {
                            parser.vars.insert(name.clone(), v);
                        }
                    }
                    eval_clauses(parser, clauses, clause_idx + 1, body_start, for_pos, ctx, out)?;
                }
                Ok(())
            })();

            for (name, prev) in prev_vars {
                match prev {
                    Some(v) => {
                        parser.vars.insert(name, v);
                    }
                    None => {
                        parser.vars.remove(&name);
                    }
                }
            }
            step_res
        }

        let mut out = Vec::new();
        let eval_res = eval_clauses(self, &clauses, 0, body_start, for_pos, &ctx, &mut out);
        self.pos = after_bracket;
        eval_res?;
        Ok(Val::List(out))
    }

    /// Loop targets after `for`: `x`, `x, z`, `(x, z)`, `(x, z,)` or `(x,)`.
    /// Returns the target names and whether elements must be unpacked (true when
    /// a comma was present, so `(x)` binds whole elements while `(x,)` unpacks 1-tuples).
    fn parse_comp_targets(&mut self, ctx: &str) -> Result<(Vec<String>, bool), String> {
        let parenthesized = matches!(self.peek(), Tok::LParen);
        if parenthesized {
            self.bump();
        }
        let mut names: Vec<String> = Vec::new();
        let mut saw_comma = false;
        loop {
            let after = match (names.is_empty(), parenthesized) {
                (true, false) => "'for'",
                (true, true) => "'('",
                (false, _) => "','",
            };
            let name = match self.bump() {
                Tok::Ident(s) if !matches!(s.as_str(), "for" | "in" | "def") => s,
                other => {
                    return Err(format!(
                        "{ctx}: expected loop variable name after {after}, got {}",
                        other.describe()
                    ))
                }
            };
            if names.contains(&name) {
                return Err(format!("{ctx}: loop variable '{name}' is named twice"));
            }
            names.push(name);
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
                saw_comma = true;
                if parenthesized && matches!(self.peek(), Tok::RParen) {
                    break;
                }
            } else {
                break;
            }
        }
        if parenthesized {
            self.expect(&Tok::RParen)?;
        }
        Ok((names, saw_comma))
    }

    fn eval_macro_call(
        &mut self,
        name: &str,
        mdef: MacroDef,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<Val, String> {
        let ctx = format!("line {line}: {name}()");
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
        if pos.len() > mdef.params.len() {
            return Err(format!(
                "{ctx}: takes at most {} positional argument(s), got {}",
                mdef.params.len(),
                pos.len()
            ));
        }
        let param_names: Vec<&str> = mdef.params.iter().map(|p| p.name.as_str()).collect();
        check_allowed_kwargs(&kw, &param_names, &ctx)?;
        for (i, p) in mdef.params.iter().enumerate() {
            if i < pos.len() && kw.contains_key(&p.name) {
                return Err(format!(
                    "{ctx}: parameter '{}' passed both positionally and by keyword",
                    p.name
                ));
            }
        }

        let saved_toks = std::mem::replace(&mut self.toks, Arc::clone(&mdef.toks));
        let saved_pos = self.pos;
        self.macro_depth += 1;
        let mut shadowed: Vec<(String, Option<Val>)> = Vec::with_capacity(mdef.params.len());

        let result: Result<Val, String> = (|| {
            for (i, param) in mdef.params.iter().enumerate() {
                let val = if i < pos.len() {
                    pos[i].clone()
                } else if let Some(v) = kw.get(&param.name) {
                    v.clone()
                } else if let Some((d_start, d_end)) = param.default_range {
                    self.pos = d_start;
                    let v = self.parse_pipe()?;
                    if self.pos != d_end {
                        return Err(format!(
                            "line {}: unexpected {} in default value for parameter '{}'",
                            self.line(),
                            self.peek().describe(),
                            param.name
                        ));
                    }
                    v
                } else {
                    return Err(format!("{ctx}: missing required argument '{}'", param.name));
                };
                let old = self.vars.insert(param.name.clone(), val);
                shadowed.push((param.name.clone(), old));
            }
            self.pos = mdef.body_start;
            let val = self.parse_pipe()?;
            if self.pos != mdef.body_end {
                return Err(format!(
                    "line {}: unexpected {} in body of macro '{name}'",
                    self.line(),
                    self.peek().describe()
                ));
            }
            Ok(val)
        })();

        for (pname, old) in shadowed.into_iter().rev() {
            match old {
                Some(v) => {
                    self.vars.insert(pname, v);
                }
                None => {
                    self.vars.remove(&pname);
                }
            }
        }
        self.toks = saved_toks;
        self.pos = saved_pos;
        self.macro_depth = self.macro_depth.saturating_sub(1);
        result
    }

    /// Look ahead right after consuming `Tok::LParen` to see if the next tokens form
    /// `ident [, ident]* ')' '->'`. Returns `(param_names, pos_after_arrow)` on match (#167).
    fn try_peek_paren_lambda(&self) -> Option<(Vec<String>, usize)> {
        let mut p = self.pos;
        let mut params = Vec::new();
        while let Some((tok, _)) = self.toks.get(p) {
            match tok {
                Tok::RParen => {
                    if matches!(self.toks.get(p + 1), Some((Tok::Arrow, _))) {
                        return Some((params, p + 2));
                    }
                    return None;
                }
                Tok::Ident(name) => {
                    params.push(name.clone());
                    p += 1;
                    match self.toks.get(p) {
                        Some((Tok::Comma, _)) => p += 1,
                        Some((Tok::RParen, _)) => {}
                        _ => return None,
                    }
                }
                _ => return None,
            }
        }
        None
    }

    /// Scan tokens of an inline lambda body until the enclosing call/list/pipe delimiter at depth 0.
    fn scan_lambda_body_end(&self) -> usize {
        let mut p = self.pos;
        let mut depth = 0i32;
        while let Some((tok, _)) = self.toks.get(p) {
            match tok {
                Tok::LParen | Tok::LBracket => {
                    depth += 1;
                    p += 1;
                }
                Tok::RParen | Tok::RBracket => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    p += 1;
                }
                Tok::Comma | Tok::Pipe | Tok::Newline | Tok::Eof if depth == 0 => {
                    break;
                }
                _ => p += 1,
            }
        }
        p
    }

    fn resolve_callable(&self, val: &Val, ctx: &str) -> Result<LambdaDef, String> {
        match val {
            Val::Lambda(l) => Ok(l.clone()),
            Val::Str(name) => {
                if let Some(mdef) = self.macros.get(name) {
                    Ok(LambdaDef {
                        params: mdef.params.iter().map(|p| p.name.clone()).collect(),
                        toks: Arc::clone(&mdef.toks),
                        body_start: mdef.body_start,
                        body_end: mdef.body_end,
                    })
                } else {
                    Err(format!(
                        "{ctx}: fn=\"{name}\" is not a defined macro (pass a lambda like fn=(p, n) -> ... or define `def {name}(p, n) = ...`)"
                    ))
                }
            }
            _ => Err(format!(
                "{ctx}: fn= expects a lambda like `(p, n) -> ...` or a `def` function name"
            )),
        }
    }

    fn eval_lambda(&mut self, lam: &LambdaDef, args: &[Val], line: usize) -> Result<Val, String> {
        if self.macro_depth >= MAX_MACRO_DEPTH {
            return Err(format!(
                "line {line}: lambda evaluation depth exceeds limit ({MAX_MACRO_DEPTH})"
            ));
        }
        let saved_toks = std::mem::replace(&mut self.toks, Arc::clone(&lam.toks));
        let saved_pos = self.pos;
        self.macro_depth += 1;
        let mut shadowed: Vec<(String, Option<Val>)> = Vec::with_capacity(lam.params.len());
        let result: Result<Val, String> = (|| {
            for (i, pname) in lam.params.iter().enumerate() {
                if let Some(v) = args.get(i) {
                    let old = self.vars.insert(pname.clone(), v.clone());
                    shadowed.push((pname.clone(), old));
                }
            }
            self.pos = lam.body_start;
            let val = self.parse_pipe()?;
            if self.pos != lam.body_end {
                return Err(format!(
                    "line {}: unexpected {} in lambda body",
                    self.line(),
                    self.peek().describe()
                ));
            }
            Ok(val)
        })();
        for (pname, old) in shadowed.into_iter().rev() {
            match old {
                Some(v) => {
                    self.vars.insert(pname, v);
                }
                None => {
                    self.vars.remove(&pname);
                }
            }
        }
        self.toks = saved_toks;
        self.pos = saved_pos;
        self.macro_depth = self.macro_depth.saturating_sub(1);
        result
    }

    fn parse_call_args(&mut self) -> Result<(Vec<Val>, HashMap<String, Val>), String> {
        let (pos, kw, _) = self.parse_call_args_named()?;
        Ok((pos, kw))
    }

    fn parse_call_args_named(&mut self) -> Result<ParsedCallArgs, String> {
        self.expect(&Tok::LParen)?;
        let mut pos_args = Vec::new();
        let mut kw_args = HashMap::new();
        let mut names = ArgNames::default();
        while !matches!(self.peek(), Tok::RParen | Tok::Eof) {
            if let Tok::Ident(k) = self.peek().clone() {
                if self.pos + 1 < self.toks.len() && matches!(self.toks[self.pos + 1].0, Tok::Eq) {
                    if kw_args.contains_key(&k) {
                        return Err(format!(
                            "line {}: duplicate keyword argument '{k}'",
                            self.line()
                        ));
                    }
                    self.bump();
                    self.bump();
                    let arg_start = self.pos;
                    let v = self.parse_pipe()?;
                    if self.pos == arg_start + 1 {
                        if let Tok::Ident(ref id) = self.toks[arg_start].0 {
                            names.kw.insert(k.clone(), id.clone());
                        }
                    }
                    kw_args.insert(k, v);
                } else {
                    let arg_start = self.pos;
                    let v = self.parse_pipe()?;
                    let arg_name = if self.pos == arg_start + 1 {
                        if let Tok::Ident(ref id) = self.toks[arg_start].0 {
                            Some(id.clone())
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    pos_args.push(v);
                    names.pos.push(arg_name);
                }
            } else {
                let arg_start = self.pos;
                let v = self.parse_pipe()?;
                let arg_name = if self.pos == arg_start + 1 {
                    if let Tok::Ident(ref id) = self.toks[arg_start].0 {
                        Some(id.clone())
                    } else {
                        None
                    }
                } else {
                    None
                };
                pos_args.push(v);
                names.pos.push(arg_name);
            }
            if matches!(self.peek(), Tok::Comma) {
                self.bump();
            } else {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        Ok((pos_args, kw_args, names))
    }

    fn eval_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        arg_names: &ArgNames,
        line: usize,
    ) -> Result<Val, String> {
        self.eval_call_inner(name, pos, kw, arg_names, line)
            .map_err(|err| attach_topic_usage_hint(name, err))
    }

    fn eval_call_inner(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        arg_names: &ArgNames,
        line: usize,
    ) -> Result<Val, String> {
        if let Some(mdef) = self.macros.get(name).cloned() {
            return self.eval_macro_call(name, mdef, pos, kw, line);
        }
        let ctx = format!("line {line}: {name}()");
        if let Some(allowed) = allowed_call_kwargs(name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(
            pos.len(),
            max_call_positional(name),
            allowed_call_kwargs(name),
            &ctx,
        )?;
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            for &k in keys {
                if let Some(v) = kw.get(k) {
                    return v.as_num(&ctx);
                }
            }
            if idx < pos.len() {
                pos[idx].as_num(&ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}' (pos {idx})", keys[0]))
            }
        };
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            get_num_any(idx, &[key], def)
        };

        // Math helpers & spatial inspection queries
        match name {
            "sqrt" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.sqrt(),
                    "sqrt",
                )?))
            }
            "sin" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.sin(), "sin")?)),
            "cos" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.cos(), "cos")?)),
            "tan" => return Ok(Val::Num(check_finite(get_num(0, "x", None)?.tan(), "tan")?)),
            "asin" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.asin(),
                    "asin",
                )?))
            }
            "acos" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.acos(),
                    "acos",
                )?))
            }
            "atan" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.atan(),
                    "atan",
                )?))
            }
            "atan2" => {
                let y = get_num(0, "y", None)?;
                let x = get_num(1, "x", None)?;
                return Ok(Val::Num(check_finite(y.atan2(x), "atan2")?));
            }
            "abs" => return Ok(Val::Num(get_num(0, "x", None)?.abs())),
            "deg" => {
                return Ok(Val::Num(check_finite(
                    get_num(0, "x", None)?.to_degrees(),
                    "deg",
                )?))
            }
            "rad" => return Ok(Val::Num(get_num(0, "x", None)?.to_radians())),
            "floor" | "ceil" | "round" => {
                let x = get_num(0, "x", None)?;
                let r = match name {
                    "floor" => x.floor(),
                    "ceil" => x.ceil(),
                    _ => x.round(),
                };
                return finite_result(r, &ctx);
            }
            "min" | "max" => {
                if pos.len() < 2 {
                    return Err(format!(
                        "{ctx}: takes at least 2 positional arguments, got {}",
                        pos.len()
                    ));
                }
                let mut acc = if name == "min" {
                    f64::INFINITY
                } else {
                    f64::NEG_INFINITY
                };
                for v in &pos {
                    let x = v.as_num(&ctx)?;
                    acc = if name == "min" {
                        acc.min(x)
                    } else {
                        acc.max(x)
                    };
                }
                return finite_result(acc, &ctx);
            }
            "clamp" => {
                let x = get_num(0, "x", None)?;
                let lo = get_num(1, "lo", None)?;
                let hi = get_num(2, "hi", None)?;
                if lo > hi {
                    return Err(format!(
                        "{ctx}: lo ({lo}) must not be greater than hi ({hi})"
                    ));
                }
                // max/min rather than f64::clamp, which panics on a NaN bound.
                return finite_result(x.max(lo).min(hi), &ctx);
            }
            "lerp" => {
                let a = get_num(0, "a", None)?;
                let b = get_num(1, "b", None)?;
                let t = get_num(2, "t", None)?;
                return finite_result(a + (b - a) * t, &ctx);
            }
            "smoothstep" => {
                let e0 = get_num_any(0, &["edge0", "e0"], None)?;
                let e1 = get_num_any(1, &["edge1", "e1"], None)?;
                let x = get_num(2, "x", None)?;
                if (e1 - e0).abs() <= 1e-15 {
                    return Err(format!("{ctx}: edge0 and edge1 must differ"));
                }
                let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                return finite_result(t * t * (3.0 - 2.0 * t), &ctx);
            }
            "sign" => {
                let x = get_num(0, "x", None)?;
                return Ok(Val::Num(if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 }));
            }
            "exp" => return finite_result(get_num(0, "x", None)?.exp(), &ctx),
            "log" => return finite_result(get_num(0, "x", None)?.ln(), &ctx),
            "hypot" => {
                let a = get_num_any(0, &["a", "x"], None)?;
                let b = get_num_any(1, &["b", "y"], None)?;
                return finite_result(a.hypot(b), &ctx);
            }
            "linspace" => {
                let start = get_num_any(0, &["start", "a"], None)?;
                let stop = get_num_any(1, &["stop", "b"], None)?;
                let n = whole_count(get_num_any(2, &["n", "count"], None)?, &ctx)?;
                if n == 0 || n > MAX_BATCH_POINTS {
                    return Err(format!("{ctx}: count must be in 1..={MAX_BATCH_POINTS} (got {n})"));
                }
                let items = if n == 1 {
                    vec![Val::Num(check_finite(start, &ctx)?)]
                } else {
                    (0..n)
                        .map(|i| {
                            let t = i as f64 / (n - 1) as f64;
                            Ok(Val::Num(check_finite(start + (stop - start) * t, &ctx)?))
                        })
                        .collect::<Result<Vec<_>, String>>()?
                };
                return Ok(Val::List(items));
            }
            "rev" => {
                let v = kw.get_any(&["xs", "list"]).or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing list argument"))?;
                match v {
                    Val::List(items) => {
                        let mut out = items.clone();
                        out.reverse();
                        return Ok(Val::List(out));
                    }
                    Val::Str(s) => return Ok(Val::Str(s.chars().rev().collect())),
                    _ => return Err(format!("{ctx}: expected a list or string")),
                }
            }
            "concat" => {
                let mut out = Vec::new();
                for arg in &pos {
                    match arg {
                        Val::List(items) => {
                            if out.len().saturating_add(items.len()) > MAX_BATCH_POINTS {
                                return Err(format!(
                                    "{ctx}: concatenated list exceeds limit ({MAX_BATCH_POINTS})"
                                ));
                            }
                            out.extend(items.iter().cloned());
                        }
                        _ => return Err(format!("{ctx}: concat() expects list arguments")),
                    }
                }
                return Ok(Val::List(out));
            }
            "pow" => {
                let base = get_num(0, "base", None)?;
                let exp = get_num(1, "exp", None)?;
                return finite_result(base.powf(exp), &ctx);
            }
            "rand" => {
                let i = rand_arg(get_num(0, "i", None)?, "i", &ctx)?;
                let seed = rand_arg(get_num(1, "seed", Some(0.0))?, "seed", &ctx)?;
                return Ok(Val::Num(seeded_rand(i, seed)));
            }
            "noise" => {
                let x = get_num(0, "x", None)?;
                let y = get_num(1, "y", Some(0.0))?;
                let z = get_num(2, "z", Some(0.0))?;
                let seed = rand_arg(get_num(3, "seed", Some(0.0))?, "seed", &ctx)?;
                return finite_result(
                    sculta_core::deform::noise3(x, y, z, seed as u64),
                    &ctx,
                );
            }
            "scatter" => {
                let target_val = kw
                    .get("part")
                    .or_else(|| kw.get("mesh"))
                    .or_else(|| kw.get("p"))
                    .or_else(|| pos.first())
                    .ok_or(format!("{ctx}: missing part/mesh argument"))?;
                let target_mesh = target_val.as_mesh(&ctx)?;
                let count = whole_count(
                    kw.get("count")
                        .or_else(|| kw.get("n"))
                        .or_else(|| pos.get(1))
                        .ok_or(format!("{ctx}: missing point count"))?
                        .as_num(&ctx)?,
                    &ctx,
                )?;
                if count > MAX_BATCH_POINTS {
                    return Err(format!(
                        "{ctx}: scatter count {count} exceeds limit ({MAX_BATCH_POINTS})"
                    ));
                }
                let seed = rand_arg(get_num(2, "seed", Some(0.0))?, "seed", &ctx)?;
                let sel = if let Some(fv) = kw.get("faces").or_else(|| kw.get("tag")).or_else(|| pos.get(3)) {
                    Some(
                        FaceSelector::parse_simple(fv.as_str(&ctx)?)
                            .map_err(|e| format!("{ctx}: {e}"))?,
                    )
                } else {
                    None
                };
                let pts = sculta_core::ops::scatter_points(
                    &target_mesh,
                    count,
                    seed as u64,
                    sel.as_ref(),
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::List(
                    pts.into_iter()
                        .map(|p| Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)]))
                        .collect(),
                ));
            }
            "len" | "sum" => {
                // Both keyword aliases name the same input as position zero.
                if pos.len() + kw.len() > 1 {
                    return Err(format!("{ctx}: multiple values for argument 'xs'"));
                }
                let v = pos
                    .first()
                    .or_else(|| kw.values().next())
                    .ok_or_else(|| format!("{ctx}: missing argument 'xs' (pos 0)"))?;
                let items = match v {
                    Val::List(items) if name == "len" => return Ok(Val::Num(items.len() as f64)),
                    Val::List(items) => items,
                    Val::Str(s) | Val::BareAxis(s) if name == "len" => {
                        return Ok(Val::Num(s.chars().count() as f64));
                    }
                    _ if name == "len" => return Err(format!("{ctx}: expected list or string")),
                    _ => return Err(format!("{ctx}: expected list of numbers")),
                };
                let mut total = 0.0;
                for item in items {
                    total += item.as_num(&ctx)?;
                }
                return finite_result(total, &ctx);
            }
            "bezier" => {
                let ctrl_val = kw.get_any(&["points", "pts"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?;
                let (ctrl, is_2d) = parse_curve_points(ctrl_val, &ctx)?;
                let segs = whole_count(get_num_any(1, &["segs", "segments"], Some(24.0))?, &ctx)?;
                warn_if_clamped(self.scene, "bezier", "segs", segs, 4, 128);
                let pts = sculta_core::curves::eval_bezier_3d(&ctrl, segs)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(curve_points_to_val(pts, is_2d));
            }
            "nurbs" | "bspline" => {
                let ctrl_val = kw.get_any(&["points", "pts"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?;
                let (ctrl, is_2d) = parse_curve_points(ctrl_val, &ctx)?;
                let degree = whole_count(get_num_any(1, &["degree", "deg"], Some(3.0))?, &ctx)?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, &ctx)?;
                warn_if_clamped(self.scene, "nurbs", "segs", segs, 4, 128);
                let weights: Option<Vec<f64>> = kw
                    .get("weights")
                    .map(|v| match v {
                        Val::List(items) => items
                            .iter()
                            .map(|it| it.as_num(&ctx))
                            .collect::<Result<Vec<_>, _>>(),
                        _ => Err(format!("{ctx}: weights must be list of numbers")),
                    })
                    .transpose()?;
                let pts =
                    sculta_core::curves::eval_nurbs_3d(&ctrl, weights.as_deref(), degree, segs)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(curve_points_to_val(pts, is_2d));
            }
            "spline" | "curve" => {
                let ctrl_val = kw.get_any(&["points", "pts"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing control points"))?;
                let (ctrl, is_2d) = parse_curve_points(ctrl_val, &ctx)?;
                let segs = whole_count(get_num_any(1, &["segs", "segments", "n"], Some(12.0))?, &ctx)?;
                let closed = kw
                    .get("closed")
                    .or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let pts = sculta_core::curves::eval_catmull_rom_3d(&ctrl, segs, closed)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(curve_points_to_val(pts, is_2d));
            }
            "clearance" => {
                let (ma, a_name) = if let Some(v) = pos.first() {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names
                            .pos
                            .first()
                            .and_then(|o| o.as_deref())
                            .unwrap_or("a"),
                    )
                } else if let Some(v) = kw.get("a") {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names.kw.get("a").map(String::as_str).unwrap_or("a"),
                    )
                } else {
                    return Err(format!("{ctx}: missing part a"));
                };
                let (mb, b_name) = if let Some(v) = pos.get(1) {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names
                            .pos
                            .get(1)
                            .and_then(|o| o.as_deref())
                            .unwrap_or("b"),
                    )
                } else if let Some(v) = kw.get("b") {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names.kw.get("b").map(String::as_str).unwrap_or("b"),
                    )
                } else {
                    return Err(format!("{ctx}: missing part b"));
                };
                let analytic = kw
                    .get("analytic")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                if analytic {
                    let rep = sculta_core::spatial::clearance_analytic(&ma, &mb);
                    self.scene.push_note(rep.summary(a_name, b_name));
                    return Ok(Val::Num(if rep.intersecting {
                        -1e-6
                    } else {
                        rep.min_distance
                    }));
                }
                let rep = sculta_core::spatial::clearance(&ma, &mb);
                self.scene.push_note(rep.summary(a_name, b_name));
                return Ok(Val::Num(if rep.intersecting { -1e-6 } else { rep.min_distance }));
            }
            "swing_clear" | "slide_clear" | "grounded" | "connected" | "section_loops"
            | "section_area" | "volume" | "size_x" | "size_y" | "size_z" => {
                return self.eval_spatial_query_call(name, &pos, &kw, arg_names, &ctx);
            }
            "rect2d" | "rrect" | "circle2d" | "ellipse2d" | "ellipse" | "slot2d" | "regpoly2d"
            | "superellipse" | "lens" => {
                return self.eval_sketch2d_prim_call(name, &pos, &kw, &ctx);
            }
            "fillet2d" | "chamfer2d" | "offset2d" | "union2d" | "cut2d" | "intersect2d" => {
                return self.eval_sketch2d_op_call(name, pos, kw, line, &ctx);
            }
            "section" => {
                let (m, part_name) = if let Some(v) = pos.first() {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names
                            .pos
                            .first()
                            .and_then(|o| o.as_deref())
                            .unwrap_or("part"),
                    )
                } else if let Some(v) = kw.get("part") {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names
                            .kw
                            .get("part")
                            .map(String::as_str)
                            .unwrap_or("part"),
                    )
                } else if let Some(v) = kw.get("p") {
                    (
                        v.as_mesh(&ctx)?,
                        arg_names.kw.get("p").map(String::as_str).unwrap_or("part"),
                    )
                } else {
                    return Err(format!("{ctx}: missing part"));
                };
                match kw.get("z").or(pos.get(1)) {
                    Some(Val::List(items)) => {
                        if items.len() > MAX_COMP_ITERS {
                            return Err(format!(
                                "{ctx}: height list length ({}) exceeds limit ({MAX_COMP_ITERS})",
                                items.len()
                            ));
                        }
                        let mut areas = Vec::with_capacity(items.len());
                        for item in items {
                            let z = item.as_num(&ctx)?;
                            let rep = sculta_core::spatial::section_z(&m, z);
                            areas.push(Val::Num(rep.area));
                            self.scene.push_section(part_name, rep);
                        }
                        return Ok(Val::List(areas));
                    }
                    _ => {
                        let z = get_num(1, "z", Some(0.0))?;
                        let rep = sculta_core::spatial::section_z(&m, z);
                        let area = rep.area;
                        self.scene.push_section(part_name, rep);
                        return Ok(Val::Num(area));
                    }
                }
            }
            "range" => {
                return Ok(Val::List(pipe_expr::expand_range(
                    pos,
                    kw,
                    MAX_COMP_ITERS,
                    &ctx,
                )?));
            }
            "features" | "facts" => {
                let (val, part_name) = if let Some(v) = pos.first() {
                    (v, arg_names.pos.first().and_then(|o| o.as_deref()))
                } else if let Some(v) = kw.get("part") {
                    (v, arg_names.kw.get("part").map(String::as_str))
                } else if let Some(v) = kw.get("p") {
                    (v, arg_names.kw.get("p").map(String::as_str))
                } else {
                    return Err(format!("{ctx}: missing part"));
                };
                if let Some(name) = part_name {
                    if let Ok((_, rep)) = self.scene.features(Some(name)) {
                        let count = (rep.planes.len() + rep.cylinders.len()) as f64;
                        let summary = rep.summary(name, self.scene.unit);
                        self.scene.push_note(summary);
                        return Ok(Val::Num(count));
                    }
                }
                let m = val.as_mesh(&ctx)?;
                let rep = sculta_core::features::extract_features(&m);
                let count = (rep.planes.len() + rep.cylinders.len()) as f64;
                self.scene
                    .push_note(rep.summary(part_name.unwrap_or("part"), self.scene.unit));
                return Ok(Val::Num(count));
            }
            "checkpoint" => {
                let tag = pos.first().or(kw.get_any(&["name", "tag"]))
                    .ok_or(format!("{ctx}: missing tag"))?
                    .as_str(&ctx)?;
                self.scene.checkpoint(tag);
                return Ok(Val::Bool(true));
            }
            "rollback" => {
                let tag = pos.first().or(kw.get_any(&["name", "tag"]))
                    .ok_or(format!("{ctx}: missing tag"))?
                    .as_str(&ctx)?;
                self.scene
                    .rollback(tag)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                self.vars.clear();
                for (k, &v) in self.scene.scalars() {
                    self.vars.insert(k.clone(), Val::Num(v));
                }
                return Ok(Val::Bool(true));
            }
            "camera" => {
                let eye = kw
                    .get_any(&["eye", "at", "pos"])
                    .or(pos.first())
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::new(3.0, -4.0, 2.5));
                let target = kw
                    .get_any(&["target", "look_at"])
                    .or(pos.get(1))
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let up = kw
                    .get("up")
                    .or(pos.get(2))
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::Z);
                let fov_deg = get_num_any(3, &["fov", "fov_deg"], Some(35.0))?;
                if !fov_deg.is_finite() || !(1.0..179.0).contains(&fov_deg) {
                    return Err(format!("{ctx}: fov must be in (1, 179) degrees (got {fov_deg})"));
                }
                let znear = kw
                    .get("znear")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.01);
                let zfar = kw.get("zfar").map(|v| v.as_num(&ctx)).transpose()?;
                let cam_name = kw
                    .get("name")
                    .map(|v| v.as_str(&ctx).map(str::to_string))
                    .transpose()?
                    .unwrap_or_else(|| format!("camera_{}", self.scene.cameras().len()));
                self.scene.add_camera(sculta_core::SceneCamera {
                    name: cam_name,
                    eye,
                    target,
                    up,
                    fov_deg,
                    znear,
                    zfar,
                });
                return Ok(Val::Bool(true));
            }
            "light" | "sun" => {
                let (kind, pos_shift) = if name == "sun" {
                    (sculta_core::SceneLightKind::Directional, 0usize)
                } else {
                    let kind_str = kw
                        .get_any(&["kind", "type"])
                        .or(pos.first())
                        .map(|v| v.as_str(&ctx))
                        .transpose()?
                        .unwrap_or("directional");
                    let k = match kind_str.to_ascii_lowercase().as_str() {
                        "directional" | "sun" | "dir" => sculta_core::SceneLightKind::Directional,
                        "point" | "omni" => sculta_core::SceneLightKind::Point,
                        "spot" => sculta_core::SceneLightKind::Spot,
                        other => {
                            return Err(format!(
                                "{ctx}: unknown light kind '{other}' (expected directional, point, or spot)"
                            ));
                        }
                    };
                    let shifted = usize::from(kw.get_any(&["kind", "type"]).is_none() && !pos.is_empty());
                    (k, shifted)
                };
                let lpos = kw
                    .get_any(&["at", "pos", "dir"])
                    .or(pos.get(pos_shift))
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::new(4.0, -4.0, 6.0));
                let target = kw
                    .get_any(&["target", "look_at"])
                    .or(pos.get(pos_shift + 1))
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let color = if let Some(cv) = kw.get("color").or(pos.get(pos_shift + 2)) {
                    let v = cv.as_vec3(&ctx)?;
                    [v.x.clamp(0.0, 1.0), v.y.clamp(0.0, 1.0), v.z.clamp(0.0, 1.0)]
                } else {
                    [1.0, 1.0, 1.0]
                };
                let intensity = kw
                    .get("intensity")
                    .or(pos.get(pos_shift + 3))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                if !intensity.is_finite() || intensity < 0.0 {
                    return Err(format!("{ctx}: intensity must be finite and >= 0"));
                }
                let inner_cone_deg = kw
                    .get("inner_cone")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(15.0)
                    .clamp(0.0, 89.0);
                let outer_cone_deg = kw
                    .get("outer_cone")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(30.0)
                    .clamp(inner_cone_deg + 0.1, 89.9);
                let lname = kw
                    .get("name")
                    .map(|v| v.as_str(&ctx).map(str::to_string))
                    .transpose()?
                    .unwrap_or_else(|| format!("{}_{}", kind.as_str(), self.scene.lights().len()));
                self.scene.add_light(sculta_core::SceneLight {
                    name: lname,
                    kind,
                    color,
                    intensity,
                    pos: lpos,
                    target,
                    inner_cone_deg,
                    outer_cone_deg,
                });
                return Ok(Val::Bool(true));
            }
            "units" | "unit" => {
                let name = pos.first().or(kw.get_any(&["unit", "name"]))
                    .ok_or(format!("{ctx}: missing unit name (m, cm, mm, um, in, ft)"))?
                    .as_str(&ctx)?;
                let parsed =
                    sculta_core::Unit::parse(name).map_err(|e| format!("{ctx}: {e}"))?;
                if (self.scene.last_part_name().is_some() || self.scene.total_instance_count() > 0)
                    && self.scene.unit != parsed
                {
                    self.scene.push_warning(format!(
                        "units(\"{name}\"): unit metadata changed after parts were created; existing geometry is not rescaled"
                    ));
                }
                self.scene.unit = parsed;
                return Ok(Val::Bool(true));
            }
            "chord_tol" => {
                let tol = pos.first().or(kw.get_any(&["tol", "tolerance", "error"]))
                    .ok_or(format!("{ctx}: missing chord error budget"))?
                    .as_num(&ctx)?;
                if !tol.is_finite() || tol <= 0.0 {
                    return Err(format!(
                        "{ctx}: chord_tol requires a positive finite tolerance (got {tol})"
                    ));
                }
                self.scene.set_chord_tol(Some(tol));
                return Ok(Val::Bool(true));
            }
            "undo" => {
                self.scene.undo().map_err(|e| match e {
                    sculta_core::SceneError::NothingToUndo => format!(
                        "{ctx}: {e}. Undo reverts a whole earlier eval. \
                         Within this script, use checkpoint(\"x\") before editing and rollback(\"x\") to restore it."
                    ),
                    e => format!("{ctx}: {e}"),
                })?;
                self.vars.clear();
                for (k, &v) in self.scene.scalars() {
                    self.vars.insert(k.clone(), Val::Num(v));
                }
                return Ok(Val::Bool(true));
            }
            "del" | "remove" => {
                let target = pos.first().or(kw.get_any(&["name", "tag"]))
                    .ok_or(format!("{ctx}: missing part name"))?
                    .as_str(&ctx)?;
                self.scene
                    .remove_part(target)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                self.vars.remove(target);
                return Ok(Val::Bool(true));
            }
            // Scene-wide glTF export defaults: `pivot("base")`, `smooth(50)`, `flat()` (no mesh argument).
            "pivot" | "smooth" | "flat" if !matches!(pos.first(), Some(Val::Mesh(_))) => {
                match name {
                    "pivot" => {
                        let v = pos.first().or(kw.get("mode")).ok_or(format!(
                            "{ctx}: missing pivot mode (\"origin\", \"center\", \"base\")"
                        ))?;
                        if kw.contains_key("at") || matches!(v, Val::List(_)) {
                            return Err(format!("{ctx}: a point pivot applies to one part: `part | pivot((x, y, z))`"));
                        }
                        self.scene.export_settings.pivot =
                            sculta_core::Pivot::parse(v.as_str(&ctx)?)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                    }
                    "smooth" => {
                        if kw.contains_key("weighted") || pos.len() > 1 {
                            return Err(format!("{ctx}: the scene default takes only an angle; use `part | smooth(angle, weighted)` per part"));
                        }
                        let angle = kw.get("angle").or(pos.first())
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(sculta_core::mesh::DEFAULT_SMOOTH_ANGLE_DEG);
                        self.scene.export_settings.smooth_deg = Some(angle.clamp(0.0, 180.0));
                    }
                    // Bare `flat()`: parts are flat-shaded unless they call `smooth()` themselves.
                    _ => self.scene.export_settings.smooth_deg = Some(0.0),
                }
                return Ok(Val::Bool(true));
            }
            "group" => {
                let path = pos.first().or(kw.get_any(&["path", "name"]))
                    .ok_or(format!(
                        "{ctx}: missing group path (e.g. group(\"pavilion/drum\", [\"a\", \"b\"]))"
                    ))?
                    .as_str(&ctx)?
                    .to_string();
                let parts_val = kw.get_any(&["parts", "children"]).or(pos.get(1))
                    .ok_or(format!("{ctx}: missing parts list (e.g. [\"a\", \"b\"])"))?;
                let mut count = 0usize;
                match parts_val {
                    Val::Str(s) | Val::BareAxis(s) => {
                        self.scene
                            .set_part_group(s, &path)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        count += 1;
                    }
                    Val::List(items) => {
                        for it in items {
                            let pname = it.as_str(&ctx)?;
                            self.scene
                                .set_part_group(pname, &path)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                            count += 1;
                        }
                    }
                    _ => {
                        return Err(format!(
                            "{ctx}: parts must be a part name string or list of part name strings"
                        ))
                    }
                }
                if let Some(v) = kw.get("pivot") {
                    self.scene
                        .set_group_pivot(&path, v.as_pivot(&ctx)?)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                }
                return Ok(Val::Num(count as f64));
            }
            "inst" | "instance" => {
                let proto = kw.get_any(&["part", "mesh", "proto"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing prototype mesh"))?
                    .as_mesh(&ctx)?;
                let at_val = kw.get_any(&["at", "pos"]).or(pos.get(1))
                    .ok_or(format!("{ctx}: missing at=(x,y,z) or at=[(x,y,z), ...]"))?;
                let positions: Vec<Vec3> = if let Ok(v) = at_val.as_vec3(&ctx) {
                    vec![v]
                } else {
                    at_val.as_vec3_list(&ctx)?
                };
                let n = positions.len();
                if n == 0 {
                    return Err(format!("{ctx}: at list must not be empty"));
                }
                let rots: Vec<Vec3> = if let Some(rv) = kw.get_any(&["rot", "rotate"]).or(pos.get(2))
                {
                    if let Ok(v) = rv.as_vec3(&ctx) {
                        vec![v; n]
                    } else {
                        let list = rv.as_vec3_list(&ctx)?;
                        if list.len() == 1 {
                            vec![list[0]; n]
                        } else if list.len() == n {
                            list
                        } else {
                            return Err(format!(
                                "{ctx}: rot list length ({}) must match at length ({n})",
                                list.len()
                            ));
                        }
                    }
                } else {
                    vec![Vec3::ZERO; n]
                };
                let parse_scale_item = |v: &Val| -> Result<Vec3, String> {
                    if let Ok(s) = v.as_num(&ctx) {
                        if !s.is_finite() || s <= 1e-9 {
                            return Err(format!("{ctx}: scale must be positive (got {s})"));
                        }
                        Ok(Vec3::splat(s))
                    } else {
                        let sv = v.as_vec3(&ctx)?;
                        if sv.x <= 1e-9 || sv.y <= 1e-9 || sv.z <= 1e-9 {
                            return Err(format!("{ctx}: scale components must be positive"));
                        }
                        Ok(sv)
                    }
                };
                let scales: Vec<Vec3> = if let Some(sv) = kw.get("scale").or(pos.get(3)) {
                    if let Ok(one) = parse_scale_item(sv) {
                        // A flat triple is also one number per instance at n = 3.
                        // Scalars and equal triples give the same result either way.
                        if n == 3 && (one.x != one.y || one.y != one.z) {
                            return Err(format!(
                                "{ctx}: three scale numbers for 3 instances are ambiguous. Use [(s, s, s), ...] for one scale per instance or [(sx, sy, sz)] for one shared scale"
                            ));
                        }
                        vec![one; n]
                    } else if let Val::List(items) = sv {
                        let mut out = Vec::with_capacity(items.len());
                        for it in items {
                            out.push(parse_scale_item(it)?);
                        }
                        if out.len() == 1 {
                            vec![out[0]; n]
                        } else if out.len() == n {
                            out
                        } else {
                            return Err(format!(
                                "{ctx}: scale list length ({}) must match at length ({n})",
                                out.len()
                            ));
                        }
                    } else {
                        return Err(format!("{ctx}: invalid scale value"));
                    }
                } else {
                    vec![Vec3::new(1.0, 1.0, 1.0); n]
                };
                let grp = kw.get_any(&["group", "parent"])
                    .map(|v| v.as_str(&ctx).map(str::to_string))
                    .transpose()?;
                let default_name = arg_names
                    .pos
                    .first()
                    .and_then(|o| o.as_deref())
                    .or_else(|| arg_names.kw.get("part").map(String::as_str))
                    .or_else(|| arg_names.kw.get("proto").map(String::as_str))
                    .map(|s| s.trim_start_matches('_'))
                    .filter(|s| !s.is_empty())
                    .unwrap_or("inst");
                let inst_name = kw
                    .get("name")
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or(default_name)
                    .to_string();
                let transforms: Vec<sculta_core::instancing::Trs> = (0..n)
                    .map(|i| {
                        sculta_core::instancing::Trs::from_translation_rot_deg_scale(
                            positions[i],
                            rots[i],
                            scales[i],
                        )
                    })
                    .collect();
                let added = self
                    .scene
                    .add_instances(inst_name, proto, transforms, grp)
                    .map_err(|e| self.map_scene_err(&ctx, e))?;
                return Ok(Val::Num(added as f64));
            }
            "between" => {
                let a = kw.get("a").or(pos.first())
                    .ok_or_else(|| {
                        format!("{ctx}: missing first face selector (e.g. between(top, sides))")
                    })?
                    .as_str(&ctx)?;
                let b = kw.get("b").or(pos.get(1))
                    .ok_or_else(|| {
                        format!("{ctx}: missing second face selector (e.g. between(top, sides))")
                    })?
                    .as_str(&ctx)?;
                FaceSelector::parse_simple(a).map_err(|e| format!("{ctx}: {e}"))?;
                FaceSelector::parse_simple(b).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Str(format!("between:{a},{b}")));
            }
            "slope" => {
                let min_deg = kw.get_any(&["min", "min_deg"]).or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing min_deg (e.g. slope(55, 90))"))?
                    .as_num(&ctx)?;
                let max_deg = kw.get_any(&["max", "max_deg"]).or(pos.get(1))
                    .ok_or_else(|| format!("{ctx}: missing max_deg (e.g. slope(55, 90))"))?
                    .as_num(&ctx)?;
                let sel_str = format!("slope({min_deg},{max_deg})");
                FaceSelector::parse_simple(&sel_str).map_err(|e| format!("{ctx}: {e}"))?;
                return Ok(Val::Str(sel_str));
            }
            "include" => {
                let path = kw.get_any(&["path", "file"]).or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing file path (e.g. include(\"lib.sculta\"))"))?
                    .as_str(&ctx)?
                    .to_string();
                if self.include_stack.len() >= MAX_INCLUDE_DEPTH {
                    return Err(format!(
                        "{ctx}: include depth exceeds limit ({MAX_INCLUDE_DEPTH})"
                    ));
                }
                let (inc_src, canon_key, next_dir) = self
                    .scene
                    .load_include_text(&path, self.current_dir.as_deref())
                    .map_err(|e| format!("{ctx}: {e}"))?;
                if self.include_stack.iter().any(|k| k == &canon_key) {
                    return Err(format!("{ctx}: include cycle detected for '{path}'"));
                }
                let inc_toks: Arc<[(Tok, usize)]> = Arc::from(
                    tokenize(&inc_src).map_err(|e| format!("{ctx}: in '{path}': {e}"))?,
                );
                self.include_stack.push(canon_key);
                let saved_toks = std::mem::replace(&mut self.toks, inc_toks);
                let saved_pos = std::mem::replace(&mut self.pos, 0);
                let saved_dir = std::mem::replace(&mut self.current_dir, next_dir);
                let run_res = self.run_stmts();
                self.toks = saved_toks;
                self.pos = saved_pos;
                self.current_dir = saved_dir;
                self.include_stack.pop();
                run_res.map_err(|e| format!("{ctx}: in '{path}': {e}"))?;
                return Ok(Val::Bool(true));
            }
            "load_csv" => {
                let path = kw
                    .get_any(&["path", "file"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing CSV path or asset key"))?
                    .as_str(&ctx)?;
                let skip_header = kw
                    .get("header")
                    .or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let sep_str = kw
                    .get_any(&["sep", "delimiter"])
                    .or(pos.get(2))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or(",");
                let sep = sep_str.chars().next().unwrap_or(',');
                let bytes = self
                    .scene
                    .read_sandboxed_asset_bytes(path)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let text = std::str::from_utf8(&bytes)
                    .map_err(|_| format!("{ctx}: '{path}' is not valid UTF-8"))?;
                let mut rows = Vec::new();
                let mut skipped = false;
                for raw_line in text.lines() {
                    let line_s = raw_line.trim();
                    if line_s.is_empty() || line_s.starts_with('#') {
                        continue;
                    }
                    if skip_header && !skipped {
                        skipped = true;
                        continue;
                    }
                    let cells: Vec<Val> = line_s
                        .split(sep)
                        .map(|cell| {
                            let c = cell.trim().trim_matches('"');
                            if let Ok(n) = c.parse::<f64>() {
                                if n.is_finite() {
                                    return Val::Num(n);
                                }
                            }
                            Val::Str(c.to_string())
                        })
                        .collect();
                    rows.push(Val::List(cells));
                }
                return Ok(Val::List(rows));
            }
            "load_json" => {
                let path = kw
                    .get_any(&["path", "file"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing JSON path or asset key"))?
                    .as_str(&ctx)?;
                let key_path = kw
                    .get("key")
                    .or(pos.get(1))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?;
                let bytes = self
                    .scene
                    .read_sandboxed_asset_bytes(path)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let root: serde_json::Value = serde_json::from_slice(&bytes)
                    .map_err(|e| format!("{ctx}: invalid JSON in '{path}': {e}"))?;
                let mut cur = &root;
                if let Some(kp) = key_path {
                    for seg in kp.split('.').filter(|s| !s.is_empty()) {
                        if let Some(obj) = cur.as_object() {
                            cur = obj.get(seg).ok_or_else(|| {
                                format!("{ctx}: key '{seg}' not found in JSON path '{kp}'")
                            })?;
                        } else if let Some(arr) = cur.as_array() {
                            let idx = seg.parse::<usize>().map_err(|_| {
                                format!("{ctx}: expected array index for '{seg}' in '{kp}'")
                            })?;
                            cur = arr.get(idx).ok_or_else(|| {
                                format!("{ctx}: index {idx} out of bounds in '{kp}'")
                            })?;
                        } else {
                            return Err(format!(
                                "{ctx}: cannot traverse '{seg}' into non-container JSON value"
                            ));
                        }
                    }
                }
                return json_to_val(cur, &ctx);
            }
            "decal_anchor" | "anchor" if !matches!(pos.first(), Some(Val::Mesh(_))) => {
                let part_opt = kw.get("part").map(|v| v.as_str(&ctx)).transpose()?;
                let target_mesh = match part_opt {
                    Some(p) => self.scene.get_part(p).ok(),
                    None => self
                        .scene
                        .last_part_name()
                        .and_then(|p| self.scene.get_part(p).ok()),
                };
                let anchor = parse_decal_anchor_val(
                    &pos,
                    &kw,
                    target_mesh.map(std::sync::Arc::as_ref),
                    &ctx,
                )?;
                self.scene
                    .add_part_decal_anchor(part_opt, anchor)
                    .map_err(|e| self.map_scene_err(&ctx, e))?;
                return Ok(Val::Bool(true));
            }
            // Functional call equivalents of pipeline ops: e.g. cut(base, cyl(...)), bevel(nut, top_rim, 0.1)
            "add" | "union" | "cut" | "sub" | "diff" | "intersect" | "smooth_add" | "sadd"
            | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" | "repair" | "bevel"
            | "shell" | "offset" | "extrude" | "inset" | "subsurf" | "subdiv" | "move" | "translate"
            | "rot" | "rotate" | "scale" | "align_z0" | "align" | "on" | "place_on" | "mirror"
            | "pattern_linear" | "pattern_radial" | "array" | "radial" | "mat" | "material"
            | "color" | "decimate" | "lod" | "smooth" | "flat" | "solidify" | "deform"
            | "unwrap" | "uv" | "box_uv" | "tangents" | "decal_anchor" | "anchor" | "vcolor"
            | "bake_color" | "remesh" | "bisect" | "imprint" | "grid_on" | "pivot" | "intent" => {
                if pos.is_empty() {
                    return Err(format!("{ctx}: requires target mesh as first argument (or use `mesh | {name}(...)`)"));
                }
                let mut rest = pos;
                let first = rest.remove(0);
                let was_list = matches!(first, Val::List(_));
                let base = self.mesh_or_union(first, &ctx)?;
                // `union([a, b, c])` / `add([a, b, c])`: the list is the whole operation.
                if was_list && rest.is_empty() && kw.is_empty() && matches!(name, "add" | "union") {
                    return Ok(Val::Mesh(base));
                }
                let out = self.apply_pipe_op(base, name, rest, kw, line)?;
                return Ok(Val::Mesh(Arc::new(out)));
            }
            _ => {}
        }

        let op_id = self.scene.next_op();
        let mut mesh = match name {
            "box" => {
                let sx = get_num_any(0, &["sx", "x", "w", "width"], None)?;
                let sy = get_num_any(1, &["sy", "y", "d", "depth"], Some(sx))?;
                let sz = get_num_any(2, &["sz", "z", "h", "height"], Some(sy))?;
                if !sx.is_finite()
                    || !sy.is_finite()
                    || !sz.is_finite()
                    || sx <= 1e-9
                    || sy <= 1e-9
                    || sz <= 1e-9
                {
                    return Err(format!(
                        "{ctx}: box requires finite dimensions > 1e-9 (sx={sx}, sy={sy}, sz={sz})"
                    ));
                }
                sculta_core::primitives::make_box(sx, sy, sz, op_id)
            }
            "cyl" | "cylinder" | "prism" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let h = get_num_any(1, &["h", "height", "len", "length"], None)?;
                if !r.is_finite() || !h.is_finite() || r <= 1e-9 || h <= 1e-9 {
                    return Err(format!(
                        "{ctx}: cyl requires positive radius and height (r={r}, h={h})"
                    ));
                }
                let segs_req = whole_count(
                    get_num_any(2, &["segs", "segments", "sides"], Some(32.0))?,
                    &ctx,
                )?;
                let segs = resolve_circular_segs(self.scene, "cyl", r, segs_req, 3, 128);
                let max_segs = if self.scene.chord_tol().is_some() {
                    sculta_core::primitives::MAX_CHORD_SEGS
                } else {
                    128
                };
                let mut m = sculta_core::primitives::make_cylinder_with_max_segs(
                    r, h, segs, max_segs, op_id,
                );
                orient_along_axis(&mut m, kw.get("axis").or(pos.get(3)), &ctx)?;
                m
            }
            "cone" | "frustum" => {
                let r0 = get_num_any(0, &["r0", "r_bot", "r_bottom"], None)?;
                let r1 = get_num_any(1, &["r1", "r_top"], None)?;
                let h = get_num_any(2, &["h", "height"], None)?;
                if !h.is_finite()
                    || h <= 1e-9
                    || !r0.is_finite()
                    || !r1.is_finite()
                    || r0 < 0.0
                    || r1 < 0.0
                    || r0.max(r1) <= 1e-9
                {
                    return Err(format!("{ctx}: cone requires positive height and at least one positive radius (r0={r0}, r1={r1}, h={h})"));
                }
                let segs_req =
                    whole_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let segs = resolve_circular_segs(self.scene, "cone", r0.max(r1), segs_req, 3, 128);
                let max_segs = if self.scene.chord_tol().is_some() {
                    sculta_core::primitives::MAX_CHORD_SEGS
                } else {
                    128
                };
                let mut m = sculta_core::primitives::make_cone_with_max_segs(
                    r0, r1, h, segs, max_segs, op_id,
                );
                orient_along_axis(&mut m, kw.get("axis"), &ctx)?;
                m
            }
            "sphere" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                if !r.is_finite() || r <= 1e-9 {
                    return Err(format!("{ctx}: sphere requires positive radius (r={r})"));
                }
                let segs_req =
                    whole_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let segs = resolve_circular_segs(self.scene, "sphere", r, segs_req, 4, 96);
                // rings= sets the latitude bands explicitly, so a low-poly ball
                // (e.g. segs=6, rings=4) is possible; the default keeps at least 12.
                let rings = match kw.get("rings") {
                    Some(v) => {
                        let n = whole_count(v.as_num(&ctx)?, &ctx)?;
                        warn_if_clamped(self.scene, "sphere", "rings", n, 3, 48);
                        n
                    }
                    None => (segs / 2).max(12),
                };
                let (max_u, max_v) = if self.scene.chord_tol().is_some() {
                    (
                        sculta_core::primitives::MAX_CHORD_SEGS,
                        sculta_core::primitives::MAX_CHORD_SEGS / 2,
                    )
                } else {
                    (96, 48)
                };
                sculta_core::primitives::make_sphere_with_max_segs(
                    r, segs, rings, max_u, max_v, op_id,
                )
            }
            "icosphere" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let level = get_num_any(1, &["subdiv", "subdivisions", "level", "levels"], Some(1.0))?;
                make_icosphere(r, level, op_id, &ctx)?
            }
            "torus" => {
                let maj = get_num_any(0, &["R", "major"], None)?;
                let min = get_num_any(1, &["r", "minor"], None)?;
                sculta_core::primitives::validate_torus_radii(maj, min).map_err(|e| format!("{ctx}: {e}"))?;
                let segs_req =
                    whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let segs = resolve_circular_segs(self.scene, "torus", maj + min, segs_req, 3, 96);
                // rings= sets the tube's cross-section segments explicitly, so a
                // low-poly ring (e.g. segs=8, rings=4) is possible; the default keeps at least 12.
                let rings = match kw.get("rings") {
                    Some(v) => {
                        let n = whole_count(v.as_num(&ctx)?, &ctx)?;
                        warn_if_clamped(self.scene, "torus", "rings", n, 3, 48);
                        n
                    }
                    None => (segs / 2).max(12),
                };
                let (max_maj, max_min) = if self.scene.chord_tol().is_some() {
                    (
                        sculta_core::primitives::MAX_CHORD_SEGS,
                        sculta_core::primitives::MAX_CHORD_SEGS / 2,
                    )
                } else {
                    (96, 48)
                };
                sculta_core::primitives::make_torus_with_max_segs(
                    maj, min, segs, rings, max_maj, max_min, op_id,
                )
            }
            "revolve" => {
                let prof_val = kw.get_any(&["profile", "points", "pts"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing profile list"))?;
                let prof = parse_revolve_profile(prof_val, &ctx)?;
                let segs_req = whole_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let max_r = prof.iter().map(|&(r, _)| r.abs()).fold(0.0_f64, f64::max);
                let segs = resolve_circular_segs(self.scene, "revolve", max_r, segs_req, 3, 128);
                let max_segs = if self.scene.chord_tol().is_some() {
                    sculta_core::primitives::MAX_CHORD_SEGS
                } else {
                    128
                };
                let (mesh, warning) =
                    sculta_core::primitives::make_revolve_with_max_segs(&prof, segs, max_segs, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                if let Some(msg) = warning {
                    self.scene.push_warning(format!("line {line}: {msg}"));
                }
                mesh
            }
            "arc_tube" => {
                let center = if let Some(v) = kw.get_any(&["center", "at"]).or(pos.first())
                {
                    v.as_vec3(&ctx)?
                } else {
                    Vec3::ZERO
                };
                let rx = get_num_any(1, &["rx", "r_x"], None)?;
                let rz = get_num_any(2, &["rz", "r_z"], Some(rx))?;
                let start = get_num_any(3, &["start", "start_deg", "a0"], Some(-90.0))?;
                let end = get_num_any(4, &["end", "end_deg", "a1"], Some(90.0))?;
                let r = get_num_any(5, &["r", "tube_r", "radius"], Some(0.08))?;
                let segs = whole_count(
                    get_num_any(6, &["segs", "segments", "arc_segs"], Some(16.0))?,
                    &ctx,
                )?;
                warn_if_clamped(self.scene, "arc_tube", "segs", segs, 4, 128);
                sculta_core::primitives::make_arc_tube(
                    center, rx, rz, start, end, r, segs, 12, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "tube" => {
                let pts = kw.get_any(&["points", "pts"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing points"))?
                    .as_vec3_list(&ctx)?;
                let r = get_num_any(1, &["r", "radius"], Some(0.08))?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(12.0))?, &ctx)?;
                warn_if_clamped(self.scene, "tube", "segs", segs, 6, 64);
                let closed = kw
                    .get("closed")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let has_scale_end = kw.contains_key("scale_end") || kw.contains_key("taper");
                let scale_end = kw.get_any(&["scale_end", "taper"])
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let scales = parse_opt_scales(kw.get("scales"), &ctx)?;
                if has_scale_end && scales.is_some() {
                    return Err(format!(
                        "{ctx}: pass either 'scales' or 'scale_end'/'taper', not both"
                    ));
                }
                let cap = parse_sweep_cap(kw.get("cap"), &ctx)?;
                if scales.is_some()
                    || cap != sculta_core::curves::SweepCap::Flat
                    || (scale_end - 1.0).abs() > 1e-6
                {
                    sculta_core::curves::make_tube_tapered(
                        &pts,
                        r,
                        segs,
                        closed,
                        scale_end,
                        scales.as_deref(),
                        cap,
                        op_id,
                    )
                    .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    sculta_core::primitives::make_tube(&pts, r, segs, closed, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "extrude2d" => {
                let prof_val = kw.get_any(&["points", "pts"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing points"))?;
                let mut loops = prof_val.as_region_2d(&ctx)?;
                let z0 = get_num(1, "z0", Some(0.0))?;
                let z1 = get_num(2, "z1", Some(1.0))?;
                let mut explicit_holes: Vec<Vec<(f64, f64)>> = Vec::new();
                if let Some(holes_v) = kw.get("holes") {
                    if let Val::List(items) = holes_v {
                        for h in items {
                            explicit_holes.push(h.as_vec2_list(&ctx)?);
                        }
                    } else {
                        return Err(format!("{ctx}: holes must be list of 2D polygons"));
                    }
                }
                if loops.len() == 1 && explicit_holes.is_empty() {
                    sculta_core::primitives::make_extrude_2d(&loops[0], z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else if loops.len() == 1 {
                    sculta_core::curves::make_extrude_2d_with_holes(
                        &loops[0],
                        &explicit_holes,
                        z0,
                        z1,
                        op_id,
                    )
                    .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    loops.extend(explicit_holes);
                    sculta_core::sketch2d::extrude_region_2d(&loops, z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "pipe" | "hollow_cyl" => {
                let r_out = get_num_any(0, &["r_out", "ro", "outer", "r"], None)?;
                let r_in = get_num_any(1, &["r_in", "ri", "inner"], None)?;
                let h = get_num_any(2, &["h", "height", "len", "length"], None)?;
                let segs_req = whole_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let segs = resolve_circular_segs(self.scene, "pipe", r_out, segs_req, 3, 128);
                let max_segs = if self.scene.chord_tol().is_some() {
                    sculta_core::primitives::MAX_CHORD_SEGS
                } else {
                    128
                };
                let mut m = sculta_core::primitives::make_pipe_with_max_segs(
                    r_out, r_in, h, segs, max_segs, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                orient_along_axis(&mut m, kw.get("axis").or(pos.get(4)), &ctx)?;
                m
            }
            "loft" => {
                let secs_val = kw.get_any(&["sections", "profiles"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing sections [(z, [(x,y),...]), ...]"))?;
                let mut sections: Vec<(f64, Vec<(f64, f64)>)> = Vec::new();
                if let Val::List(items) = secs_val {
                    for it in items {
                        if let Val::List(pair) = it {
                            if pair.len() == 2 {
                                let z = pair[0].as_num(&ctx)?;
                                let poly = pair[1].as_vec2_list(&ctx)?;
                                sections.push((z, poly));
                                continue;
                            }
                        }
                        return Err(format!(
                            "{ctx}: each loft section must be (z, [(x,y), ...])"
                        ));
                    }
                } else {
                    return Err(format!("{ctx}: sections must be a list"));
                }
                let exact = kw
                    .get("exact")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let k0 = sections.first().map(|(_, p)| p.len()).unwrap_or(0);
                let all_same_k = k0 >= 3 && sections.iter().all(|(_, p)| p.len() == k0);
                let segs = if exact {
                    0
                } else {
                    let s = whole_count(get_num_any(1, &["segs", "segments"], Some(24.0))?, &ctx)?;
                    if !all_same_k {
                        warn_if_clamped(self.scene, "loft", "segs", s, 8, 128);
                    }
                    // Zero is reserved for explicit exact mode in the kernel.
                    s.clamp(8, 128)
                };
                let thickness = get_num_any(2, &["thickness", "t", "wall"], Some(0.0))?;
                let align = kw
                    .get("align")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let interp = if let Some(iv) = kw.get_any(&["interp", "interpolation"]) {
                    sculta_core::primitives::LoftInterp::parse(iv.as_str(&ctx)?)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    sculta_core::primitives::LoftInterp::Linear
                };
                let steps = if let Some(sv) = kw.get_any(&["steps", "subdivs"]) {
                    let s = whole_count(sv.as_num(&ctx)?, &ctx)?;
                    warn_if_clamped(self.scene, "loft", "steps", s, 1, 64);
                    s.clamp(1, 64)
                } else if interp != sculta_core::primitives::LoftInterp::Linear {
                    6
                } else {
                    1
                };
                sculta_core::primitives::make_loft_interp(
                    &sections, segs, thickness, align, interp, steps, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "sheet" => {
                let rows_val = kw.get_any(&["rows", "grid", "points", "pts"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing 3D point grid [[(x,y,z),...], ...]"))?;
                let mut grid: Vec<Vec<Vec3>> = Vec::new();
                if let Val::List(row_vals) = rows_val {
                    for rv in row_vals {
                        grid.push(rv.as_vec3_list(&ctx)?);
                    }
                } else {
                    return Err(format!("{ctx}: rows must be a list of 3D point lists"));
                }
                let open = kw
                    .get("open")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let thickness = get_num_any(1, &["thickness", "t", "wall"], Some(if open { 0.0 } else { 0.02 }))?;
                let wrap_u = kw.get_any(&["wrap_u", "closed"]).or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                if open {
                    if thickness > 1e-6 {
                        return Err(format!(
                            "{ctx}: open=true produces a single-sided zero-thickness sheet (pass t=0 or omit t)"
                        ));
                    }
                    sculta_core::primitives::make_sheet_open(&grid, wrap_u, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    if thickness.abs() <= 1e-6 {
                        return Err(format!(
                            "{ctx}: sheet thickness must be > 0 (or pass open=true for a single-sided open sheet outside --strict)"
                        ));
                    }
                    sculta_core::primitives::make_sheet(&grid, thickness, wrap_u, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "facets" => {
                let pts_val = kw.get_any(&["points", "pts", "verts"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing 3D corner points [(x,y,z), ...]"))?;
                let points = pts_val.as_vec3_list(&ctx)?;
                let faces_val = kw.get("faces").or(pos.get(1))
                    .ok_or(format!("{ctx}: missing face index list [(i0,i1,i2,...), ...]"))?;
                let Val::List(face_rows) = faces_val else {
                    return Err(format!(
                        "{ctx}: faces must be a list of vertex-index tuples/lists"
                    ));
                };
                let mut face_indices: Vec<Vec<usize>> = Vec::with_capacity(face_rows.len());
                for (fi, row) in face_rows.iter().enumerate() {
                    let Val::List(idxs) = row else {
                        return Err(format!(
                            "{ctx}: face {fi} must be a tuple/list of vertex indices"
                        ));
                    };
                    let mut fv = Vec::with_capacity(idxs.len());
                    for item in idxs {
                        let raw = item.as_num(&ctx)?;
                        if !raw.is_finite() || raw < 0.0 || raw.fract() != 0.0 {
                            return Err(format!(
                                "{ctx}: face {fi} vertex index must be a non-negative integer (got {raw})"
                            ));
                        }
                        fv.push(raw as usize);
                    }
                    face_indices.push(fv);
                }
                let thickness = kw.get_any(&["thickness", "t", "wall"]).or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let offset = kw
                    .get("offset")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let face_tags = if let Some(tv) = kw.get("tags") {
                    let Val::List(items) = tv else {
                        return Err(format!("{ctx}: tags must be a list of tag strings"));
                    };
                    let mut tags = Vec::with_capacity(items.len());
                    for item in items {
                        tags.push(item.as_str(&ctx)?.to_string());
                    }
                    Some(tags)
                } else {
                    None
                };
                sculta_core::primitives::make_facets(
                    &points,
                    &face_indices,
                    thickness,
                    offset,
                    face_tags.as_deref(),
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "thread" | "helix" => {
                // Support both canonical radius+turns form (`thread(r_min, r_maj, pitch, turns)`)
                // and metric diameter+length form (`thread(major=10, pitch=1.5, length=24)` #859).
                let has_major_diam = kw.contains_key("major");
                let has_minor_diam = kw.contains_key("minor");
                let (r_min, r_maj, pitch) = if has_major_diam || has_minor_diam {
                    let r_maj_opt = match kw.get("major") {
                        Some(v) => Some(v.as_num(&ctx)? * 0.5),
                        None => kw
                            .get("r_major")
                            .or_else(|| kw.get("r_maj"))
                            .or_else(|| kw.get("r_out"))
                            .or_else(|| kw.get("r1"))
                            .or_else(|| pos.get(1))
                            .map(|v| v.as_num(&ctx))
                            .transpose()?,
                    };
                    let r_min_opt = match kw.get("minor") {
                        Some(v) => Some(v.as_num(&ctx)? * 0.5),
                        None => kw
                            .get("r_minor")
                            .or_else(|| kw.get("r_min"))
                            .or_else(|| kw.get("r_in"))
                            .or_else(|| kw.get("r0"))
                            .or_else(|| kw.get("r"))
                            .or_else(|| pos.first())
                            .map(|v| v.as_num(&ctx))
                            .transpose()?,
                    };
                    let r_maj = match (r_maj_opt, r_min_opt) {
                        (Some(rm), _) => rm,
                        (None, Some(rn)) => rn * 1.15,
                        (None, None) => {
                            return Err(format!("{ctx}: missing thread major/minor radius or diameter"));
                        }
                    };
                    let pitch = match kw.get("pitch").or_else(|| kw.get("p")).or_else(|| pos.get(2)) {
                        Some(v) => v.as_num(&ctx)?,
                        None => r_min_opt.unwrap_or(r_maj * 0.85) * 0.3,
                    };
                    let r_min = match r_min_opt {
                        Some(rn) => rn,
                        // ISO 68-1 metric thread depth = (5/8) * (sqrt(3)/2) * pitch ≈ 0.541266 * pitch
                        None => {
                            let derived = r_maj - 0.541_265_877_365 * pitch;
                            if !derived.is_finite() || derived <= 1e-6 {
                                return Err(format!(
                                    "{ctx}: thread pitch ({pitch}) is too large for major diameter ({})",
                                    r_maj * 2.0
                                ));
                            }
                            derived
                        }
                    };
                    (r_min, r_maj, pitch)
                } else {
                    let r_min = get_num_any(0, &["r_minor", "r_min", "r_in", "r0", "r"], None)?;
                    let r_maj = get_num_any(
                        1,
                        &["r_major", "r_maj", "r_out", "r1"],
                        Some(r_min * 1.15),
                    )?;
                    let pitch = get_num_any(2, &["pitch", "p"], Some(r_min * 0.3))?;
                    (r_min, r_maj, pitch)
                };
                let turns = if let Some(v) = kw
                    .get("turns")
                    .or_else(|| kw.get("n"))
                    .or_else(|| pos.get(3))
                {
                    v.as_num(&ctx)?
                } else if let Some(v) = kw
                    .get("length")
                    .or_else(|| kw.get("h"))
                    .or_else(|| kw.get("height"))
                {
                    let len = v.as_num(&ctx)?;
                    if !len.is_finite() || len <= 1e-6 || !pitch.is_finite() || pitch <= 1e-6 {
                        return Err(format!(
                            "{ctx}: thread length ({len}) and pitch ({pitch}) must be positive"
                        ));
                    }
                    len / pitch
                } else {
                    4.0
                };
                let segs = whole_count(get_num_any(4, &["segs", "segments"], Some(28.0))?, &ctx)?;
                warn_if_clamped(self.scene, "thread", "segs", segs, 12, 96);
                if turns.is_finite() && turns * sculta_core::primitives::THREAD_RINGS_PER_PITCH as f64 > sculta_core::primitives::THREAD_MAX_RINGS as f64 {
                    let per = sculta_core::primitives::THREAD_MAX_RINGS as f64 / turns;
                    self.scene.push_warning(format!(
                        "thread: turns={turns} exceeds full resolution ({} turns); only {per:.1} rings per pitch, the profile is under-sampled: stack shorter thread() segments",
                        sculta_core::primitives::THREAD_MAX_RINGS / sculta_core::primitives::THREAD_RINGS_PER_PITCH
                    ));
                }
                sculta_core::primitives::make_thread(r_min, r_maj, pitch, turns, segs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "sweep" => {
                let prof = kw.get("profile").or(pos.first())
                    .ok_or(format!("{ctx}: missing 2D profile"))?
                    .as_vec2_list(&ctx)?;
                let path = kw.get("path").or(pos.get(1))
                    .ok_or(format!("{ctx}: missing 3D path"))?
                    .as_vec3_list(&ctx)?;
                let closed = kw
                    .get("closed")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let has_scale_end = kw.contains_key("scale_end") || kw.contains_key("taper");
                let scale_end = kw.get_any(&["scale_end", "taper"])
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let scales = parse_opt_scales(kw.get("scales"), &ctx)?;
                if has_scale_end && scales.is_some() {
                    return Err(format!(
                        "{ctx}: pass either 'scales' or 'scale_end'/'taper', not both"
                    ));
                }
                let cap = parse_sweep_cap(kw.get("cap"), &ctx)?;
                let twist_deg = kw.get_any(&["twist", "twist_deg"])
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let up = kw
                    .get("up")
                    .map(|v| parse_dir_vec(v, &ctx))
                    .transpose()?;
                if scales.is_some()
                    || cap != sculta_core::curves::SweepCap::Flat
                    || (scale_end - 1.0).abs() > 1e-6
                    || twist_deg.abs() > 1e-6
                {
                    sculta_core::curves::make_sweep_advanced_ex(
                        &prof,
                        &path,
                        scale_end,
                        scales.as_deref(),
                        twist_deg,
                        closed,
                        up,
                        cap,
                        op_id,
                    )
                    .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    sculta_core::primitives::make_sweep_with_up(&prof, &path, closed, up, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "text3d" | "text" => {
                let txt = kw.get("text").or(pos.first())
                    .ok_or(format!("{ctx}: missing text string"))?
                    .as_str(&ctx)?;
                let h = get_num_any(1, &["size", "h", "height"], Some(0.5))?;
                let d = get_num_any(2, &["depth", "d", "t"], Some(0.1))?;
                let font_path = kw
                    .get_any(&["font", "fontfile"])
                    .or(pos.get(3))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?;
                if let Some(fp) = font_path {
                    let font_bytes = self
                        .scene
                        .read_sandboxed_asset_bytes(fp)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    sculta_core::ttf::make_text_3d_ttf(txt, &font_bytes, h, d, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    let mesh = sculta_core::primitives::make_text_3d(txt, h, d, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    if txt.chars().any(|c| c.is_ascii_lowercase()) {
                        self.scene.push_warning(format!(
                            "{ctx}: lowercase letters in \"{txt}\" are drawn as capitals (the built-in font has capitals only; pass font=\"file.ttf\" for TrueType)"
                        ));
                    }
                    mesh
                }
            }
            "gear" => {
                let teeth = whole_count_named(
                    get_num_any(0, &["teeth", "z", "n"], None)?,
                    "teeth (z)",
                    &ctx,
                )?;
                let module = get_num_any(1, &["module", "m"], Some(1.0))?;
                let h = get_num_any(2, &["h", "height"], Some(1.0))?;
                let pa = get_num_any(3, &["pressure_angle", "pa"], Some(20.0))?;
                let internal = kw
                    .get("internal")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                if internal {
                    let rim = kw
                        .get_any(&["rim", "rim_thickness"])
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(2.5 * module);
                    sculta_core::primitives::make_gear_internal(teeth, module, h, pa, rim, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    let bore = get_num_any(4, &["bore", "bore_r"], Some(0.0))?;
                    let helix = get_num_any(5, &["helix", "helix_angle"], Some(0.0))?;
                    let helix_steps = if let Some(v) = kw.get_any(&["helix_steps", "steps"]).or(pos.get(6)) {
                        Some(whole_count(v.as_num(&ctx)?, &ctx)?)
                    } else {
                        None
                    };
                    sculta_core::primitives::make_gear_helical(
                        teeth, module, h, pa, bore, helix, helix_steps, op_id,
                    )
                    .map_err(|e| format!("{ctx}: {e}"))?
                }
            }
            "bevel_gear" => {
                let teeth = whole_count_named(
                    get_num_any(0, &["teeth", "z", "n"], None)?,
                    "teeth (z)",
                    &ctx,
                )?;
                let module = get_num_any(1, &["module", "m"], Some(1.0))?;
                let cone = get_num_any(2, &["cone", "cone_angle"], Some(45.0))?;
                let default_fw = 0.25 * (module * (teeth as f64) * 0.5) / cone.to_radians().sin().max(0.1);
                let fw = get_num_any(3, &["face_width", "fw", "w"], Some(default_fw))?;
                let pa = get_num_any(4, &["pressure_angle", "pa"], Some(20.0))?;
                let bore = get_num_any(5, &["bore", "bore_r"], Some(0.0))?;
                sculta_core::primitives::make_bevel_gear(teeth, module, cone, fw, pa, bore, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "worm" => {
                let module = get_num_any(0, &["module", "m"], Some(1.0))?;
                let starts = whole_count_named(
                    get_num_any(1, &["starts"], Some(1.0))?,
                    "starts",
                    &ctx,
                )?;
                let length = get_num_any(2, &["length", "len", "l", "h"], Some(20.0 * module))?;
                let rp = get_num_any(3, &["pitch_radius", "rp", "r"], Some(0.0))?;
                sculta_core::primitives::make_worm(module, starts, length, rp, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "heightfield" => {
                let src = kw
                    .get_any(&["source", "path", "file", "grid", "heights"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing elevation grid or .asc file path"))?;
                let explicit_cell = kw
                    .get("cell")
                    .or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let base_z = get_num_any(2, &["base", "base_z"], Some(0.0))?;
                let z_scale = get_num_any(3, &["z_scale", "scale_z"], Some(1.0))?;
                let (grid, default_cell) = match src {
                    Val::Str(path) => {
                        let bytes = self
                            .scene
                            .read_sandboxed_asset_bytes(path)
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        let text = std::str::from_utf8(&bytes)
                            .map_err(|_| format!("{ctx}: '{path}' is not valid UTF-8"))?;
                        if text.to_ascii_lowercase().contains("ncols") {
                            sculta_core::primitives::parse_esri_ascii_grid(text)
                                .map_err(|e| format!("{ctx}: {e}"))?
                        } else {
                            let mut rows = Vec::new();
                            for raw_line in text.lines() {
                                let line_s = raw_line.trim();
                                if line_s.is_empty() || line_s.starts_with('#') {
                                    continue;
                                }
                                let row: Vec<f64> = line_s
                                    .split(|c: char| c == ',' || c.is_whitespace())
                                    .filter(|s| !s.is_empty())
                                    .map(|tok| {
                                        tok.parse::<f64>().map_err(|_| {
                                            format!("{ctx}: invalid elevation '{tok}'")
                                        })
                                    })
                                    .collect::<Result<Vec<_>, _>>()?;
                                if !row.is_empty() {
                                    rows.push(row);
                                }
                            }
                            (rows, 1.0)
                        }
                    }
                    Val::List(rows_val) => {
                        let mut rows = Vec::with_capacity(rows_val.len());
                        for r in rows_val {
                            match r {
                                Val::List(cols) => {
                                    let row = cols
                                        .iter()
                                        .map(|v| v.as_num(&ctx))
                                        .collect::<Result<Vec<_>, _>>()?;
                                    rows.push(row);
                                }
                                _ => {
                                    return Err(format!(
                                        "{ctx}: grid must be a 2D list of elevation numbers"
                                    ))
                                }
                            }
                        }
                        (rows, 1.0)
                    }
                    _ => {
                        return Err(format!(
                            "{ctx}: expected file path string or 2D list of elevation numbers"
                        ))
                    }
                };
                let cell_x = kw
                    .get("cell_x")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .or(explicit_cell)
                    .unwrap_or(default_cell);
                let cell_y = kw
                    .get("cell_y")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .or(explicit_cell)
                    .unwrap_or(default_cell);
                sculta_core::primitives::make_heightfield_from_grid(
                    &grid, cell_x, cell_y, base_z, z_scale, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "conform" => {
                let prof_val = kw
                    .get_any(&["profile", "points", "pts"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing 2D profile"))?;
                let prof = prof_val.as_vec2_list(&ctx)?;
                let target = kw
                    .get_any(&["onto", "target", "mesh"])
                    .or(pos.get(1))
                    .ok_or_else(|| format!("{ctx}: missing target mesh (onto=...)"))?
                    .as_mesh(&ctx)?;
                let thickness = get_num_any(2, &["t", "thickness"], Some(0.05))?;
                let dir = if let Some(dv) = kw.get_any(&["dir", "direction"]).or(pos.get(3)) {
                    dv.as_vec3(&ctx)?
                } else {
                    Vec3::new(0.0, 0.0, -1.0)
                };
                let offset = get_num_any(4, &["offset"], Some(0.0))?;
                sculta_core::ops::conform_profile_onto_mesh(
                    &prof, &target, dir, thickness, offset, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "ellipsoid" => {
                let rx = get_num(0, "rx", None)?;
                let ry = get_num(1, "ry", Some(rx))?;
                let rz = get_num(2, "rz", Some(ry))?;
                let segs = whole_count(get_num_any(3, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let default_rings = (segs / 2).clamp(12, 48) as f64;
                let rings = whole_count(get_num(4, "rings", Some(default_rings))?, &ctx)?;
                sculta_core::primitives::make_ellipsoid(rx, ry, rz, segs, rings, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "capsule" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let h = get_num_any(1, &["h", "height", "len", "length"], Some(1.0))?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, &ctx)?;
                let axis = kw
                    .get("axis")
                    .or(pos.get(3))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("z")
                    .chars()
                    .next()
                    .unwrap_or('z');
                sculta_core::primitives::make_capsule(r, h, segs, axis, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "merge" => {
                let mut meshes = Vec::new();
                if let Some(v) = kw.get_any(&["parts", "meshes"]) {
                    collect_merge_meshes(v, &mut meshes, &ctx)?;
                }
                for v in &pos {
                    collect_merge_meshes(v, &mut meshes, &ctx)?;
                }
                merge_mesh_list(&meshes, &ctx)?
            }
            "hull" => {
                let mut pts = Vec::new();
                if let Some(v) = kw.get_any(&["parts", "points", "pts"]) {
                    collect_hull_points(v, &mut pts, &ctx)?;
                }
                for v in &pos {
                    collect_hull_points(v, &mut pts, &ctx)?;
                }
                sculta_core::ops::convex_hull_points(&pts, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))?
            }
            "nurbs_surface" => {
                let grid_val = kw
                    .get_any(&["grid", "points", "pts", "ctrl"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing control point grid"))?;
                let ctrl = match grid_val {
                    Val::List(rows) => rows
                        .iter()
                        .map(|r| r.as_vec3_list(&ctx))
                        .collect::<Result<Vec<_>, _>>()?,
                    _ => return Err(format!("{ctx}: control grid must be a list of point rows")),
                };
                let weights: Option<Vec<Vec<f64>>> = kw
                    .get("weights")
                    .map(|v| match v {
                        Val::List(rows) => rows
                            .iter()
                            .map(|r| match r {
                                Val::List(ws) => ws
                                    .iter()
                                    .map(|w| w.as_num(&ctx))
                                    .collect::<Result<Vec<_>, _>>(),
                                _ => Err(format!("{ctx}: weights must be a 2D list of numbers")),
                            })
                            .collect::<Result<Vec<_>, _>>(),
                        _ => Err(format!("{ctx}: weights must be a 2D list of numbers")),
                    })
                    .transpose()?;
                let deg_u = whole_count(get_num_any(1, &["degree_u", "deg_u"], Some(2.0))?, &ctx)?;
                let deg_v = whole_count(get_num_any(2, &["degree_v", "deg_v"], Some(2.0))?, &ctx)?;
                let tol = get_num_any(3, &["tol", "tolerance"], Some(0.01))?;
                let thickness = get_num_any(4, &["thickness", "t", "wall"], Some(0.05))?;
                let wrap_u = kw
                    .get_any(&["wrap_u", "closed"])
                    .or(pos.get(5))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                sculta_core::primitives::make_nurbs_surface(
                    &ctrl,
                    weights.as_deref(),
                    deg_u,
                    deg_v,
                    tol,
                    thickness,
                    wrap_u,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?
            }
            "load_scene" | "load_solid" => {
                let path = kw.get("path").or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing GLB path or asset"))?
                    .as_str(&ctx)?;
                let yup = kw.get("yup").or(pos.get(1))
                    .map(|value| value.as_bool(&ctx))
                    .transpose()?;
                let mut warnings = sculta_core::import::GlbImportWarnings::default();
                if name == "load_solid" {
                    let parts = self.scene.load_glb_parts_with_warnings(path, yup, &mut warnings)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    let mesh = sculta_core::import::union_glb_parts(parts)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    if let Some(w) = warnings.message() {
                        self.scene.push_warning(format!("{ctx}: {w}"));
                    }
                    mesh
                } else {
                    let frames = kw.get("frames").map(|v| v.as_bool(&ctx)).transpose()?.unwrap_or(false);
                    let names = self.scene.import_glb_scene_with_warnings(path, yup, frames, &mut warnings)
                        .map_err(|err| self.map_scene_err(&ctx, err))?;
                    if let Some(w) = warnings.message() {
                        self.scene.push_warning(format!("{ctx}: {w}"));
                    }
                    for part in names {
                        self.vars.remove(&part);
                    }
                    return Ok(Val::Bool(true));
                }
            }
            "load" | "import" => {
                let path_or_key = kw.get_any(&["path", "file"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing path/asset string"))?
                    .as_str(&ctx)?;
                let yup = kw.get("yup").or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?;
                let do_union = kw
                    .get("union")
                    .or_else(|| pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let mut warnings = sculta_core::import::GlbImportWarnings::default();
                let mut mesh = self.scene.load_asset_mesh_with_warnings(path_or_key, yup, &mut warnings)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                if let Some(w) = warnings.message() {
                    self.scene.push_warning(format!("{ctx}: {w}"));
                }
                if do_union {
                    mesh = sculta_core::boolean::union_components(&mesh, op_id)
                        .map_err(|e| format!("{ctx}: union failed: {e}"))?;
                }
                mesh
            }
            _ => {
                // Some names are both a call and a pipe op (group, anchor): list each once.
                let mut known: Vec<&str> = CALL_NAMES.to_vec();
                known.extend(PIPE_OP_NAMES.iter().filter(|op| !CALL_NAMES.contains(op)));
                return Err(format!(
                    "{ctx}: unknown function '{name}'{}",
                    unknown_name_hint(name, &known)
                ));
            }
        };

        // Optional placement kwargs common to all primitives: rot=, at= (single OR multi-point!), z0=
        if let Some(rot) = kw.get_any(&["rot", "rotate"]) {
            let rv = rot.as_vec3(&ctx)?;
            mesh.rotate_deg(rv.x, rv.y, rv.z);
        }
        if name != "arc_tube" {
            if let Some(at) = kw.get_any(&["at", "center"]) {
                let pts = at.as_vec3_list(&ctx)?;
                if pts.len() > MAX_BATCH_POINTS {
                    let key = if kw.contains_key("at") { "at" } else { "center" };
                    return Err(format!(
                        "{ctx}: {key}=[...] count {} exceeds limit ({MAX_BATCH_POINTS}). \
                         For separate copies of one shape, use inst(shape, at=[...])",
                        pts.len()
                    ));
                }
                if pts.len() == 1 {
                    mesh.translate(pts[0]);
                } else if pts.len() > 1 {
                    let base = mesh;
                    let base_bb = base.aabb();
                    let mut combined = PolyMesh::new();
                    let mut inst_bbs: Vec<Aabb> = Vec::with_capacity(pts.len());
                    for p in pts {
                        let mut inst = base.clone();
                        inst.translate(p);
                        let ibb = if base_bb.is_valid() {
                            Aabb {
                                min: base_bb.min + p,
                                max: base_bb.max + p,
                            }
                        } else {
                            inst.aabb()
                        };
                        if combined.faces.is_empty() {
                            combined = inst;
                        } else if inst_bbs.iter().any(|b| b.overlaps(&ibb, 1e-5)) {
                            combined = sculta_core::boolean::boolean_op(
                                &combined,
                                &inst,
                                BoolOp::Union,
                                None,
                                op_id,
                            )
                            .map_err(|e| format!("{ctx}: {e}"))?;
                        } else {
                            combined.append_mesh(&inst);
                        }
                        if self.scene.max_faces_per_part > 0
                            && combined.faces.len() > self.scene.max_faces_per_part
                        {
                            return Err(format!(
                                "{ctx}: at=[...] exceeded face limit ({} > {}). \
                                 Lower segs=, split into separate parts, or use inst(proto, at=[...])",
                                combined.faces.len(),
                                self.scene.max_faces_per_part
                            ));
                        }
                        inst_bbs.push(ibb);
                    }
                    combined.placement_count = inst_bbs.len();
                    mesh = combined;
                }
            }
        }
        if name != "extrude2d" {
            if let Some(z0v) = kw.get("z0") {
                let z0 = z0v.as_num(&ctx)?;
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z0 - bb.min.z));
                }
            }
        }
        Ok(Val::Mesh(Arc::new(mesh)))
    }

    #[inline(never)]
    fn eval_spatial_query_call(
        &mut self,
        name: &str,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        arg_names: &ArgNames,
        ctx: &str,
    ) -> Result<Val, String> {
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            if let Some(v) = kw.get(key) {
                v.as_num(ctx)
            } else if let Some(v) = pos.get(idx) {
                v.as_num(ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{key}'"))
            }
        };
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            for k in keys {
                if let Some(v) = kw.get(*k) {
                    return v.as_num(ctx);
                }
            }
            if let Some(v) = pos.get(idx) {
                v.as_num(ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}'", keys[0]))
            }
        };
        match name {
            "swing_clear" => {
                let (moving, m_name) = if let Some(v) = pos.first() {
                    (
                        v.as_mesh(ctx)?,
                        arg_names
                            .pos
                            .first()
                            .and_then(|o| o.as_deref())
                            .unwrap_or("moving"),
                    )
                } else if let Some(v) = kw.get_any(&["moving", "part", "a"])
                {
                    (v.as_mesh(ctx)?, "moving")
                } else {
                    return Err(format!("{ctx}: missing moving part"));
                };
                let (obs, o_name) = if let Some(v) = pos.get(1) {
                    (
                        v.as_mesh(ctx)?,
                        arg_names
                            .pos
                            .get(1)
                            .and_then(|o| o.as_deref())
                            .unwrap_or("obstacle"),
                    )
                } else if let Some(v) = kw.get_any(&["obstacle", "other", "b"])
                {
                    (v.as_mesh(ctx)?, "obstacle")
                } else {
                    return Err(format!("{ctx}: missing obstacle part"));
                };
                let origin = kw.get_any(&["origin", "pivot", "at"]).or(pos.get(2))
                    .map(|v| v.as_vec3(ctx))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let axis = if let Some(av) = kw.get("axis").or(pos.get(3)) {
                    parse_dir_vec(av, ctx)?
                } else {
                    Vec3::Z
                };
                let deg = get_num_any(4, &["deg", "angle", "max_deg"], Some(90.0))?;
                let steps = whole_count(get_num(5, "steps", Some(24.0))?, ctx)?;
                let tol = get_num(6, "tol", Some(0.0))?;
                let rep = sculta_core::spatial::swing_clearance(
                    &moving, &obs, origin, axis, deg, steps, tol,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                self.scene
                    .push_note(rep.summary("swing_clear", m_name, o_name, "deg"));
                Ok(Val::Num(rep.min_clearance))
            }
            "slide_clear" => {
                let (moving, m_name) = if let Some(v) = pos.first() {
                    (
                        v.as_mesh(ctx)?,
                        arg_names
                            .pos
                            .first()
                            .and_then(|o| o.as_deref())
                            .unwrap_or("moving"),
                    )
                } else if let Some(v) = kw.get_any(&["moving", "part", "a"])
                {
                    (v.as_mesh(ctx)?, "moving")
                } else {
                    return Err(format!("{ctx}: missing moving part"));
                };
                let (obs, o_name) = if let Some(v) = pos.get(1) {
                    (
                        v.as_mesh(ctx)?,
                        arg_names
                            .pos
                            .get(1)
                            .and_then(|o| o.as_deref())
                            .unwrap_or("obstacle"),
                    )
                } else if let Some(v) = kw.get_any(&["obstacle", "other", "b"])
                {
                    (v.as_mesh(ctx)?, "obstacle")
                } else {
                    return Err(format!("{ctx}: missing obstacle part"));
                };
                let dir = if let Some(dv) = kw.get_any(&["dir", "axis"]).or(pos.get(2))
                {
                    parse_dir_vec(dv, ctx)?
                } else {
                    Vec3::X
                };
                let dist = get_num_any(3, &["dist", "distance"], None)?;
                let steps = whole_count(get_num(4, "steps", Some(24.0))?, ctx)?;
                let tol = get_num(5, "tol", Some(0.0))?;
                let rep =
                    sculta_core::spatial::slide_clearance(&moving, &obs, dir, dist, steps, tol)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                self.scene
                    .push_note(rep.summary("slide_clear", m_name, o_name, ""));
                Ok(Val::Num(rep.min_clearance))
            }
            "grounded" => {
                let m = pos.first().or(kw.get_any(&["part", "p"]))
                    .ok_or_else(|| format!("{ctx}: missing part"))?
                    .as_mesh(ctx)?;
                let z = get_num(1, "z", Some(0.0))?;
                let tol = get_num(2, "tol", Some(1e-4))?;
                let bb = m.aabb();
                Ok(Val::Bool(bb.is_valid() && (bb.min.z - z).abs() <= tol))
            }
            "connected" => {
                let tol = kw.get("tol").or(pos.get(1))
                    .map(|v| v.as_num(ctx))
                    .transpose()?;
                if let Some(v) = pos.first().or(kw.get_any(&["part", "p"]))
                {
                    let m = v.as_mesh(ctx)?;
                    return Ok(Val::Bool(
                        sculta_core::MeshInvariants::compute(&m).components == 1,
                    ));
                }
                let names = self.scene.part_names();
                let meshes: Vec<(String, Arc<PolyMesh>)> = names
                    .into_iter()
                    .filter_map(|n| self.scene.get_part(&n).ok().map(|m| (n, Arc::clone(m))))
                    .collect();
                let refs: Vec<(&str, &PolyMesh)> =
                    meshes.iter().map(|(n, m)| (n.as_str(), m.as_ref())).collect();
                let (ok, _) = sculta_core::spatial::is_assembly_connected(&refs, tol);
                Ok(Val::Bool(ok))
            }
            "section_loops" | "section_area" => {
                let m = pos.first().or(kw.get_any(&["part", "p"]))
                    .ok_or_else(|| format!("{ctx}: missing part"))?
                    .as_mesh(ctx)?;
                let extract = |rep: &sculta_core::spatial::SectionReport| {
                    if name == "section_loops" {
                        rep.loops as f64
                    } else {
                        rep.area
                    }
                };
                match kw.get("z").or(pos.get(1)) {
                    Some(Val::List(items)) => {
                        if items.len() > MAX_COMP_ITERS {
                            return Err(format!(
                                "{ctx}: height list length ({}) exceeds limit ({MAX_COMP_ITERS})",
                                items.len()
                            ));
                        }
                        let mut vals = Vec::with_capacity(items.len());
                        for item in items {
                            let z = item.as_num(ctx)?;
                            let rep = sculta_core::spatial::section_z(&m, z);
                            vals.push(Val::Num(extract(&rep)));
                        }
                        Ok(Val::List(vals))
                    }
                    _ => {
                        let z = get_num(1, "z", Some(0.0))?;
                        let rep = sculta_core::spatial::section_z(&m, z);
                        Ok(Val::Num(extract(&rep)))
                    }
                }
            }
            _ => {
                let m = pos.first().or(kw.get_any(&["part", "p"]))
                    .ok_or_else(|| format!("{ctx}: missing part"))?
                    .as_mesh(ctx)?;
                let v = match name {
                    "volume" => sculta_core::MeshInvariants::compute(&m).signed_volume.abs(),
                    "size_x" => m.aabb().size().x,
                    "size_y" => m.aabb().size().y,
                    _ => m.aabb().size().z,
                };
                finite_result(v, ctx)
            }
        }
    }

    #[inline(never)]
    fn eval_sketch2d_prim_call(
        &mut self,
        name: &str,
        pos: &[Val],
        kw: &HashMap<String, Val>,
        ctx: &str,
    ) -> Result<Val, String> {
        let get_num = |idx: usize, key: &str, def: Option<f64>| -> Result<f64, String> {
            if let Some(v) = kw.get(key) {
                v.as_num(ctx)
            } else if let Some(v) = pos.get(idx) {
                v.as_num(ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{key}'"))
            }
        };
        let get_num_any = |idx: usize, keys: &[&str], def: Option<f64>| -> Result<f64, String> {
            for k in keys {
                if let Some(v) = kw.get(*k) {
                    return v.as_num(ctx);
                }
            }
            if let Some(v) = pos.get(idx) {
                v.as_num(ctx)
            } else if let Some(d) = def {
                Ok(d)
            } else {
                Err(format!("{ctx}: missing argument '{}'", keys[0]))
            }
        };
        let at = kw.get_any(&["at", "center"])
            .map(|v| v.as_vec2(ctx))
            .transpose()?
            .unwrap_or((0.0, 0.0));
        let pts = match name {
            "rect2d" | "rrect" => {
                let w = get_num_any(0, &["w", "width"], None)?;
                let h = get_num_any(1, &["h", "height"], Some(w))?;
                let r = get_num_any(2, &["r", "radius"], Some(0.0))?;
                let segs_req =
                    whole_count(get_num_any(3, &["segs", "segments"], Some(8.0))?, ctx)?;
                let segs = if r > 1e-9 && self.scene.chord_tol().is_some() {
                    let full = resolve_circular_segs(self.scene, "rect2d", r, segs_req * 4, 8, 256);
                    full.div_ceil(4).clamp(2, 256)
                } else {
                    segs_req
                };
                sculta_core::sketch2d::rect_2d(w, h, at, r, segs)
            }
            "circle2d" => {
                let r = get_num_any(0, &["r", "radius"], None)?;
                let segs_req =
                    whole_count(get_num_any(1, &["segs", "segments"], Some(32.0))?, ctx)?;
                let segs = resolve_circular_segs(self.scene, "circle2d", r, segs_req, 3, 256);
                sculta_core::sketch2d::circle_2d(r, at, segs)
            }
            "ellipse2d" | "ellipse" => {
                let rx = get_num(0, "rx", None)?;
                let ry = get_num(1, "ry", None)?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, ctx)?;
                sculta_core::sketch2d::ellipse_2d(rx, ry, at, segs)
            }
            "superellipse" => {
                let a = get_num_any(0, &["a", "rx"], None)?;
                let b = get_num_any(1, &["b", "ry"], Some(a))?;
                let n = get_num_any(2, &["n", "exp"], Some(2.5))?;
                let segs = whole_count(get_num_any(3, &["segs", "segments"], Some(48.0))?, ctx)?;
                sculta_core::curves::make_superellipse_2d(a, b, n, segs)
                    .map(|pts| pts.into_iter().map(|(x, y)| (x + at.0, y + at.1)).collect())
            }
            "lens" => {
                let a = get_num_any(0, &["a", "length", "l"], None)?;
                let b = get_num_any(1, &["b", "width", "w"], None)?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(32.0))?, ctx)?;
                sculta_core::curves::make_lens_2d(a, b, segs)
                    .map(|pts| pts.into_iter().map(|(x, y)| (x + at.0, y + at.1)).collect())
            }
            "slot2d" => {
                let length = get_num_any(0, &["length", "len", "l"], None)?;
                let width = get_num_any(1, &["width", "w"], None)?;
                let segs = whole_count(get_num_any(2, &["segs", "segments"], Some(16.0))?, ctx)?;
                sculta_core::sketch2d::slot_2d(length, width, at, segs)
            }
            _ => {
                let n = whole_count(get_num_any(0, &["n", "sides"], None)?, ctx)?;
                let r = get_num_any(1, &["r", "radius"], None)?;
                let rot = get_num_any(2, &["rot", "rotate"], Some(0.0))?;
                sculta_core::sketch2d::regpoly_2d(n, r, at, rot)
            }
        }
        .map_err(|e| format!("{ctx}: {e}"))?;
        Ok(loop_2d_to_val(pts))
    }

    #[inline(never)]
    fn eval_sketch2d_op_call(
        &mut self,
        name: &str,
        pos: Vec<Val>,
        mut kw: HashMap<String, Val>,
        line: usize,
        ctx: &str,
    ) -> Result<Val, String> {
        let first_opt = pos.first().or(kw.get_any(&["points", "pts", "profile", "a"]))
            .cloned();
        let first = first_opt.ok_or_else(|| format!("{ctx}: missing 2D profile"))?;
        let rest = if !pos.is_empty() {
            pos[1..].to_vec()
        } else {
            Vec::new()
        };
        kw.remove("points");
        kw.remove("pts");
        kw.remove("profile");
        kw.remove("a");
        self.apply_sketch_pipe_op(first, name, rest, kw, line)
    }

    #[inline(never)]
    fn apply_sketch_pipe_op(
        &mut self,
        input: Val,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<Val, String> {
        let ctx = format!("line {line}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(
            pos.len(),
            max_pipe_positional(op_name),
            allowed_pipe_kwargs(op_name),
            &ctx,
        )?;
        let region_a = input.as_region_2d(&ctx)?;
        match op_name {
            "fillet2d" => {
                let r = kw.get_any(&["r", "radius"]).or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing fillet radius r"))?
                    .as_num(&ctx)?;
                let segs = whole_count(
                    kw.get_any(&["segs", "segments"]).or(pos.get(1))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(6.0),
                    &ctx,
                )?;
                let mut out = Vec::with_capacity(region_a.len());
                for lp in &region_a {
                    out.push(
                        sculta_core::sketch2d::fillet_2d(lp, r, segs)
                            .map_err(|e| format!("{ctx}: {e}"))?,
                    );
                }
                Ok(region_2d_to_val(out))
            }
            "chamfer2d" => {
                let d = kw.get_any(&["d", "dist", "distance"]).or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing chamfer distance d"))?
                    .as_num(&ctx)?;
                let mut out = Vec::with_capacity(region_a.len());
                for lp in &region_a {
                    out.push(
                        sculta_core::sketch2d::chamfer_2d(lp, d)
                            .map_err(|e| format!("{ctx}: {e}"))?,
                    );
                }
                Ok(region_2d_to_val(out))
            }
            "offset2d" => {
                let d = kw.get_any(&["d", "delta", "dist"]).or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing offset distance d"))?
                    .as_num(&ctx)?;
                let join_str = kw.get("join").or(pos.get(1))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("miter");
                let join = sculta_core::sketch2d::JoinStyle2d::parse(join_str)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                let segs = whole_count(
                    kw.get_any(&["segs", "segments"]).or(pos.get(2))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(6.0),
                    &ctx,
                )?;
                let mut out = Vec::new();
                for lp in &region_a {
                    let loops = sculta_core::sketch2d::offset_2d(lp, d, join, segs)
                        .map_err(|e| format!("{ctx}: {e}"))?;
                    out.extend(loops);
                }
                Ok(region_2d_to_val(out))
            }
            "union2d" | "cut2d" | "intersect2d" => {
                let other_val = pos.first().or(kw.get_any(&["other", "b"]))
                    .ok_or_else(|| format!("{ctx}: missing second 2D profile"))?;
                let region_b = other_val.as_region_2d(&ctx)?;
                let op = match op_name {
                    "union2d" => sculta_core::sketch2d::BoolOp2d::Union,
                    "cut2d" => sculta_core::sketch2d::BoolOp2d::Difference,
                    _ => sculta_core::sketch2d::BoolOp2d::Intersection,
                };
                let loops = sculta_core::sketch2d::boolean_2d(&region_a, &region_b, op)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(region_2d_to_val(loops))
            }
            "extrude2d" => {
                let z0 = kw.get("z0").or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let z1 = kw.get("z1").or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let mut loops = region_a;
                let mut explicit_holes: Vec<Vec<(f64, f64)>> = Vec::new();
                if let Some(holes_v) = kw.get("holes") {
                    if let Val::List(items) = holes_v {
                        for h in items {
                            explicit_holes.push(h.as_vec2_list(&ctx)?);
                        }
                    } else {
                        return Err(format!("{ctx}: holes must be list of 2D polygons"));
                    }
                }
                let op_id = self.scene.next_op();
                let mut mesh = if loops.len() == 1 && explicit_holes.is_empty() {
                    sculta_core::primitives::make_extrude_2d(&loops[0], z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                } else if loops.len() == 1 {
                    sculta_core::curves::make_extrude_2d_with_holes(
                        &loops[0],
                        &explicit_holes,
                        z0,
                        z1,
                        op_id,
                    )
                    .map_err(|e| format!("{ctx}: {e}"))?
                } else {
                    loops.extend(explicit_holes);
                    sculta_core::sketch2d::extrude_region_2d(&loops, z0, z1, op_id)
                        .map_err(|e| format!("{ctx}: {e}"))?
                };
                if let Some(rot) = kw.get_any(&["rot", "rotate"]) {
                    let rv = rot.as_vec3(&ctx)?;
                    mesh.rotate_deg(rv.x, rv.y, rv.z);
                }
                if let Some(at) = kw.get_any(&["at", "center"]) {
                    let p = at.as_vec3(&ctx)?;
                    mesh.translate(p);
                }
                Ok(Val::Mesh(Arc::new(mesh)))
            }
            _ => Err(format!("{ctx}: unknown 2D op '{op_name}'")),
        }
    }

    /// A mesh, or a list of meshes taken as their boolean union, so
    /// `[cyl(...) for i in range(n)] | flat()` and `add([a, b])` work.
    fn mesh_or_union(&mut self, v: Val, ctx: &str) -> Result<Arc<PolyMesh>, String> {
        match v {
            Val::List(items) => {
                let mut meshes = mesh_list(items, ctx)?;
                let first = meshes.remove(0);
                if meshes.is_empty() {
                    return Ok(Arc::new(first));
                }
                let op_id = self.scene.next_op();
                sculta_core::boolean::boolean_batch(&first, &meshes, BoolOp::Union, None, op_id)
                    .map(Arc::new)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            Val::Mesh(m) => Ok(m),
            other => other.as_mesh(ctx).map(Arc::new),
        }
    }

    fn apply_pipe_op(
        &mut self,
        mesh: Arc<PolyMesh>,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<PolyMesh, String> {
        let (mut out, certs, _) = self.apply_pipe_op_certified(
            mesh,
            None,
            (None, None),
            op_name,
            pos,
            kw,
            line,
            None,
            None,
        )?;
        if let Some((si, mf)) = certs {
            out.add_certificates(si, mf);
        }
        Ok(out)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "carries input mesh, certificates, cached verdicts, op name, args, line and diagnostic operand span"
    )]
    fn apply_pipe_op_certified(
        &mut self,
        mesh: Arc<PolyMesh>,
        known_certs: Option<(bool, bool)>,
        known_checks: CachedChecks,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
        lhs_ident: Option<&str>,
        arg_tok_span: Option<(usize, usize)>,
    ) -> Result<CertifiedMesh, String> {
        let key = self.op_key(&mesh, known_certs, known_checks, op_name, &pos, &kw);
        if let Some(hit) = key.as_ref().and_then(|k| self.scene.cached_op(k)) {
            return Ok(hit);
        }
        let mark = self.scene.op_mark();
        // Carry cached overlap/self-intersection verdicts (and manifold cert) across similarity
        // transforms (`move`, `rot`, positive uniform `scale`) unless a huge translation could
        // lose enough f64 mantissa bits to collapse a tiny gap (#830).
        let can_preserve = (known_checks.0.is_some()
            || known_checks.1.is_some()
            || known_certs.is_some())
            && matches!(op_name, "move" | "translate" | "rot" | "rotate" | "scale");
        let preserved = if can_preserve {
            let preserve_checks = match op_name {
                "scale" => {
                    let sx = pos.first().and_then(|v| v.as_num("").ok());
                    let sy = pos.get(1).and_then(|v| v.as_num("").ok()).or(sx);
                    let sz = pos.get(2).and_then(|v| v.as_num("").ok()).or(sy);
                    matches!(
                        (sx, sy, sz),
                        (Some(x), Some(y), Some(z))
                            if x.is_finite() && x > 0.0 && x == y && y == z
                    )
                }
                "move" | "translate" => {
                    let bb = mesh.aabb();
                    let sz = bb.size();
                    let ext = sz.x.max(sz.y).max(sz.z);
                    let shift = if pos.len() == 1 {
                        pos[0].as_vec3("").ok()
                    } else {
                        Some(Vec3::new(
                            pos.first().and_then(|v| v.as_num("").ok()).unwrap_or(0.0),
                            pos.get(1).and_then(|v| v.as_num("").ok()).unwrap_or(0.0),
                            pos.get(2).and_then(|v| v.as_num("").ok()).unwrap_or(0.0),
                        ))
                    };
                    if let Some(d) = shift {
                        let max_abs = bb.min.x.abs().max(bb.max.x.abs())
                            .max(bb.min.y.abs()).max(bb.max.y.abs())
                            .max(bb.min.z.abs()).max(bb.max.z.abs());
                        let d_max = d.x.abs().max(d.y.abs()).max(d.z.abs());
                        ext > 0.0
                            && ext.is_finite()
                            && d_max.is_finite()
                            && (max_abs + d_max) <= 1024.0 * ext
                    } else {
                        false
                    }
                }
                "rot" | "rotate" => {
                    let bb = mesh.aabb();
                    let sz = bb.size();
                    let ext = sz.x.max(sz.y).max(sz.z);
                    let max_abs = bb.min.x.abs().max(bb.max.x.abs())
                        .max(bb.min.y.abs()).max(bb.max.y.abs())
                        .max(bb.min.z.abs()).max(bb.max.z.abs());
                    ext > 0.0 && ext.is_finite() && max_abs <= 1024.0 * ext
                }
                _ => false,
            };
            if preserve_checks {
                let mf = known_certs.is_some_and(|(_, m)| m);
                let si = known_certs.is_some_and(|(s, _)| s)
                    || known_checks.1 == Some(sculta_core::boolean::OverlapCheck::Clear);
                let checks = (
                    known_checks.0,
                    known_checks.1.or_else(|| {
                        si.then_some(sculta_core::boolean::OverlapCheck::Clear)
                    }),
                );
                let certs = (si || mf).then_some((si, mf));
                (certs, checks)
            } else {
                (None, (None, None))
            }
        } else {
            (None, (None, None))
        };

        let (res, events) = sculta_core::boolean::with_tool_nudge_report(|| {
            if is_boolean_op(op_name) {
                self.apply_boolean_op_certified(mesh, known_certs, op_name, pos, kw, line)
                    .map(|(m, certs)| (m, Some(certs), (None, None)))
            } else {
                self.apply_pipe_op_inner(Arc::unwrap_or_clone(mesh), op_name, pos, kw, line)
                    .map(|m| (m, preserved.0, preserved.1))
            }
        })
        .map_err(|err| attach_topic_usage_hint(op_name, err))?;
        if !events.is_empty() {
            let context = format!("line {line}: | {op_name}()");
            let target = self.current_target.as_deref().unwrap_or("result");
            let lhs = lhs_ident.unwrap_or(target);
            let rhs = arg_tok_span
                .and_then(|(s, e)| format_first_operand_label(&self.toks, s, e))
                .unwrap_or_else(|| "tool".to_string());
            let pair = format!("{lhs} {op_name} {rhs}");
            if let Err(err) = self.scene.accept_boolean_nudges_with_operands(
                &context,
                target,
                Some(&pair),
                &events,
            ) {
                return Err(self.map_scene_err(&context, err));
            }
        } else if let Some(key) = key {
            self.scene.store_op(key, &mark, &res);
        }
        Ok(res)
    }

    /// Cache key of a pipe operation, when it is costly and its result depends only on its
    /// inputs. `None` without a cache.
    fn op_key(
        &self,
        mesh: &PolyMesh,
        certs: Option<(bool, bool)>,
        checks: CachedChecks,
        op_name: &str,
        pos: &[Val],
        kw: &HashMap<String, Val>,
    ) -> Option<OpKey> {
        let cacheable = is_boolean_op(op_name)
            || is_smooth_boolean_op(op_name)
            || matches!(
                op_name,
                "bevel" | "shell" | "extrude" | "inset" | "subsurf" | "subdiv" | "decimate" | "lod"
                    | "solidify" | "deform" | "unwrap" | "uv" | "repair" | "remesh" | "bisect" | "imprint"
            );
        if !cacheable
            || !self.scene.has_op_cache()
            || kw.contains_key("fn")
            || pos.iter().chain(kw.values()).any(|v| matches!(v, Val::Lambda(_)))
        {
            return None;
        }
        let mut key = OpKeyBuilder::default();
        key.text(op_name);
        // Repair reports by part name, and the face budget turns large results into errors.
        key.debug(&(certs, checks, self.scene.max_faces_per_part));
        if op_name == "repair" {
            key.debug(&self.current_target);
        }
        key.mesh(mesh);
        pos.iter().for_each(|v| v.hash_content(&mut key));
        let mut names: Vec<&String> = kw.keys().collect();
        names.sort_unstable();
        for name in names {
            key.text(name);
            kw[name].hash_content(&mut key);
        }
        self.scene.op_key(key)
    }

    fn apply_boolean_op_certified(
        &mut self,
        mesh: Arc<PolyMesh>,
        known_certs: Option<(bool, bool)>,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<(PolyMesh, (bool, bool)), String> {
        let ctx = format!("line {line}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(pos.len(), max_pipe_positional(op_name), allowed_pipe_kwargs(op_name), &ctx)?;
        let op_id = self.scene.next_op();
        let kind = match op_name {
            "add" | "union" => BoolOp::Union,
            "intersect" => BoolOp::Intersect,
            _ => BoolOp::Difference,
        };
        let operand = pos.first().or(kw.get("other")).ok_or(format!("{ctx}: missing operand"))?;
        // A list operand stands for its union: add/cut take every mesh as a tool;
        // intersect keeps what lies inside any of them.
        let mut others: Vec<PolyMesh> = match operand {
            Val::List(items) => mesh_list(items.clone(), &ctx)?,
            v => vec![v.as_mesh(&ctx)?],
        };
        if kind == BoolOp::Intersect && others.len() > 1 {
            let first = others.remove(0);
            let (u, _) = sculta_core::boolean::boolean_batch_owned_certified(
                first,
                None,
                &others,
                BoolOp::Union,
                None,
                op_id,
            )
            .map_err(|e| format!("{ctx}: {e}"))?;
            others = vec![u];
        }
        let rot = match kw.get("rot").or_else(|| kw.get("rotate")) {
            Some(v) => Some(v.as_vec3(&ctx)?),
            None => None,
        };
        if let Some(r) = rot {
            if r.len_sq() > 1e-12 {
                for o in &mut others {
                    o.rotate_deg(r.x, r.y, r.z);
                }
            }
        }
        let placements = if let Some(at) = kw.get("at") {
            let pts = at.as_vec3_list(&ctx)?;
            // Lists of tools are nonempty. Each placement uses every tool in the batch.
            let max_points = MAX_BATCH_POINTS / others.len();
            if pts.len() > max_points {
                let count = if others.len() == 1 {
                    format!("at=[...] count {}", pts.len())
                } else {
                    format!("{} tools x {} placements", others.len(), pts.len())
                };
                return Err(format!(
                    "{ctx}: {count} exceeds limit ({MAX_BATCH_POINTS}). \
                     Split into batches of {max_points} or fewer placements, one call each"
                ));
            }
            pts
        } else {
            vec![Vec3::ZERO]
        };
        if placements.len() * others.len() > 1 {
            let tools: Vec<PolyMesh> = placements
                .iter()
                .flat_map(|&p| {
                    others.iter().map(move |o| {
                        let mut inst = o.clone();
                        if p.len_sq() > 1e-12 {
                            inst.translate(p);
                        }
                        inst
                    })
                })
                .collect();
            match Arc::try_unwrap(mesh) {
                Ok(owned) => sculta_core::boolean::boolean_batch_owned_certified(
                    owned,
                    known_certs,
                    &tools,
                    kind,
                    None,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}")),
                Err(shared) => sculta_core::boolean::boolean_batch_certified(
                    &shared,
                    known_certs,
                    &tools,
                    kind,
                    None,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}")),
            }
        } else if let (Some(&p), Some(o)) = (placements.first(), others.pop()) {
            let mut inst = o;
            if p.len_sq() > 1e-12 {
                inst.translate(p);
            }
            match Arc::try_unwrap(mesh) {
                Ok(owned) => sculta_core::boolean::boolean_op_owned_certified(
                    owned,
                    known_certs,
                    &inst,
                    kind,
                    None,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}")),
                Err(shared) => sculta_core::boolean::boolean_op_certified(
                    &shared,
                    known_certs,
                    &inst,
                    kind,
                    None,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}")),
            }
        } else {
            let out = Arc::unwrap_or_clone(mesh);
            let certs = known_certs.unwrap_or((false, false));
            Ok((out, certs))
        }
    }

    fn apply_pipe_op_inner(
        &mut self,
        mut mesh: PolyMesh,
        op_name: &str,
        pos: Vec<Val>,
        kw: HashMap<String, Val>,
        line: usize,
    ) -> Result<PolyMesh, String> {
        let ctx = format!("line {line}: | {op_name}()");
        if let Some(allowed) = allowed_pipe_kwargs(op_name) {
            check_allowed_kwargs(&kw, allowed, &ctx)?;
        }
        check_positional_count(
            pos.len(),
            max_pipe_positional(op_name),
            allowed_pipe_kwargs(op_name),
            &ctx,
        )?;
        let op_id = self.scene.next_op();
        match op_name {
            "hull" => sculta_core::ops::convex_hull_points(&mesh.verts, op_id)
                .map_err(|e| format!("{ctx}: {e}")),
            "merge" => Ok(mesh),
            "box_uv" => {
                let scale = kw
                    .get_any(&["scale", "s"])
                    .or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let axis = kw
                    .get("axis")
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .and_then(|s| s.chars().next());
                let rect = if let Some(rv) = kw.get_any(&["rect", "atlas"]).or(pos.get(1)) {
                    match rv {
                        Val::List(v) if v.len() == 4 => Some([
                            v[0].as_num(&ctx)?,
                            v[1].as_num(&ctx)?,
                            v[2].as_num(&ctx)?,
                            v[3].as_num(&ctx)?,
                        ]),
                        _ => {
                            return Err(format!(
                                "{ctx}: rect must be a 4-tuple (u0, v0, u1, v1)"
                            ))
                        }
                    }
                } else {
                    None
                };
                sculta_core::uv::box_uv_project_ex(&mut mesh, scale, axis, rect)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "offset" => {
                let d = kw
                    .get_any(&["d", "dist", "distance", "offset"])
                    .or(pos.first())
                    .ok_or_else(|| format!("{ctx}: missing offset distance"))?
                    .as_num(&ctx)?;
                sculta_core::ops::offset_mesh(&mesh, d, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "bevel" => {
                let kw_sel = kw.get_any(&["edges", "select"]);
                let sel_s = kw_sel
                    .or(pos.first())
                    .ok_or(format!("{ctx}: missing edges selector"))?
                    .as_str(&ctx)?;
                let sel = EdgeSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                // When edges/select is passed by keyword (e.g. `bevel(4, select="vertical")`),
                // positional args start at width instead of edges (#859).
                let w_pos = if kw_sel.is_some() { 0 } else { 1 };
                let w = kw
                    .get_any(&["w", "width", "r", "radius"])
                    .or(pos.get(w_pos))
                    .ok_or(format!("{ctx}: missing width"))?
                    .as_num(&ctx)?;
                let segs = whole_count(
                    kw.get_any(&["segs", "segments"])
                        .or(pos.get(w_pos + 1))
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(1.0),
                    &ctx,
                )?;
                let shape = kw
                    .get("shape")
                    .or(pos.get(w_pos + 2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.5);
                let (out, warn) = sculta_core::ops::bevel_edges_with_shape(
                    &mesh, &sel, w, segs, shape, op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))?;
                if let Some(msg) = warn {
                    let loc = match self.current_target.as_deref() {
                        Some(part) => format!("line {line} ('{part}'): {msg}"),
                        None => format!("line {line}: {msg}"),
                    };
                    self.scene.push_warning(loc);
                }
                Ok(out)
            }
            "shell" => {
                let t = kw.get_any(&["t", "thickness", "wall"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing thickness"))?
                    .as_num(&ctx)?;
                let open_top = kw.get("open_top").or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                sculta_core::ops::shell_solid(&mesh, t, open_top, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "extrude" => {
                let sel_s = kw.get("faces").or(pos.first())
                    .ok_or(format!("{ctx}: missing faces selector"))?
                    .as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let dist = kw.get_any(&["dist", "d"]).or(pos.get(1))
                    .ok_or(format!("{ctx}: missing dist"))?
                    .as_num(&ctx)?;
                sculta_core::ops::extrude_faces(&mesh, &sel, dist, None, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "inset" => {
                let sel_s = kw.get("faces").or(pos.first())
                    .ok_or(format!("{ctx}: missing faces selector"))?
                    .as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let amt = kw.get_any(&["amt", "amount"]).or(pos.get(1))
                    .ok_or(format!("{ctx}: missing amount"))?
                    .as_num(&ctx)?;
                let depth = kw.get("depth").or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                sculta_core::ops::inset_faces(&mesh, &sel, amt, depth, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "subsurf" | "subdiv" => {
                let lv = kw.get_any(&["levels", "level", "n"]).or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let lv = whole_count(lv, &ctx)?;
                warn_if_clamped(self.scene, "subsurf", "levels", lv, 0, 4);
                let (crease_deg, crease_seams) =
                    if let Some(cv) = kw.get("crease").or(pos.get(1)) {
                        match cv {
                            Val::Bool(true) => (Some(55.0), true),
                            Val::Bool(false) => (None, false),
                            Val::Num(deg) if deg.is_finite() && *deg > 0.0 => (Some(*deg), false),
                            Val::Num(deg) if deg.is_finite() && *deg <= 0.0 => (None, false),
                            _ => {
                                return Err(format!(
                                    "{ctx}: invalid crease value (expected bool or finite angle in degrees)"
                                ))
                            }
                        }
                    } else {
                        (None, false)
                    };
                let eff_lv = lv.min(4);
                if self.scene.max_faces_per_part > 0 && eff_lv > 0 {
                    let corners: usize = mesh.faces.iter().map(|f| f.verts.len()).sum();
                    let est_faces =
                        corners.saturating_mul(4usize.saturating_pow((eff_lv - 1) as u32));
                    if est_faces > self.scene.max_faces_per_part {
                        return Err(format!(
                            "{ctx}: subsurf({lv}) would produce ~{est_faces} faces, exceeding max_faces_per_part ({}). \
                             Lower levels (e.g. subsurf(1)) or reduce input segs before subsurf",
                            self.scene.max_faces_per_part
                        ));
                    }
                }
                let before_sharp = if eff_lv > 0 && crease_deg.is_none() {
                    Some(sculta_core::ops::count_sharp_dihedral_edges(&mesh, 15.0))
                } else {
                    None
                };
                let out = sculta_core::ops::subsurf_catmull_clark_with_seam_creases(
                    &mesh,
                    lv,
                    crease_deg,
                    crease_seams,
                    op_id,
                );
                if let Some((conv_before, conc_before)) = before_sharp {
                    if conc_before >= 4 {
                        let (conv_after, _) =
                            sculta_core::ops::count_sharp_dihedral_edges(&out, 15.0);
                        if conv_after >= conv_before + 12
                            && conv_after > conv_before.saturating_mul(2)
                        {
                            let new_spikes = conv_after - conv_before;
                            let msg = format!(
                                "subsurf: smooth subdivision creased/wrinkled a seam ({new_spikes} new sharp convex edges >15°); pass crease=true or crease=20 to keep boolean seams clean"
                            );
                            self.scene.subsurf_seam_warnings.push(msg.clone());
                            self.scene.push_warning(msg);
                        }
                    }
                }
                Ok(out)
            }
            "move" | "translate" => {
                let v = if pos.len() == 1 {
                    pos[0].as_vec3(&ctx)?
                } else {
                    Vec3::new(
                        pos.first()
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.0),
                        pos.get(1)
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.0),
                        pos.get(2)
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.0),
                    )
                };
                mesh.translate(v);
                Ok(mesh)
            }
            "rot" | "rotate" => {
                let rx = pos
                    .first()
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let ry = pos
                    .get(1)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let rz = pos
                    .get(2)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                mesh.rotate_deg(rx, ry, rz);
                Ok(mesh)
            }
            "scale" => {
                let sx = pos
                    .first()
                    .ok_or(format!("{ctx}: missing scale"))?
                    .as_num(&ctx)?;
                let sy = pos
                    .get(1)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(sx);
                let sz = pos
                    .get(2)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(sy);
                if !sx.is_finite()
                    || !sy.is_finite()
                    || !sz.is_finite()
                    || sx.abs() <= 1e-9
                    || sy.abs() <= 1e-9
                    || sz.abs() <= 1e-9
                {
                    return Err(format!(
                        "{ctx}: scale requires non-zero finite axes (sx={sx}, sy={sy}, sz={sz})"
                    ));
                }
                mesh.scale(Vec3::new(sx, sy, sz));
                Ok(mesh)
            }
            "align_z0" => {
                let z = pos
                    .first()
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let bb = mesh.aabb();
                if bb.is_valid() {
                    mesh.translate(Vec3::new(0.0, 0.0, z - bb.min.z));
                }
                Ok(mesh)
            }
            "align" => {
                let ax = kw.get("axis").or(pos.first())
                    .ok_or(format!("{ctx}: missing axis"))?
                    .as_str(&ctx)?
                    .chars()
                    .next()
                    .ok_or_else(|| format!("{ctx}: invalid axis '' (use x, y, z)"))?;
                let mode = kw.get("mode").or(pos.get(1))
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("min");
                let val = kw.get_any(&["val", "to"]).or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                sculta_core::spatial::align_mesh(&mut mesh, ax, mode, val)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                Ok(mesh)
            }
            "on" | "place_on" => {
                let base = pos.first().or(kw.get("base"))
                    .ok_or(format!("{ctx}: missing base part"))?
                    .as_mesh(&ctx)?;
                let gap = kw.get("gap").or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                sculta_core::spatial::place_on_mesh(&mut mesh, &base, gap);
                Ok(mesh)
            }
            "mat" | "material" => {
                let mname = kw.get("name").or(pos.first())
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("mat")
                    .to_string();
                let mut rgba = if let Some(cv) = kw.get("color").or(pos.get(1)) {
                    cv.as_rgba(&ctx)?
                } else {
                    [0.78, 0.80, 0.84, 1.0]
                };
                let metallic = kw.get_any(&["metallic", "m"]).or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0) as f32;
                let roughness = kw.get_any(&["roughness", "r"]).or(pos.get(3))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.5) as f32;
                if let Some(av) = kw.get_any(&["alpha", "opacity", "a"]).or(pos.get(4))
                {
                    rgba[3] = av.as_num(&ctx)? as f32;
                }
                warn_if_outside_unit(self.scene, &ctx, "color", &rgba[..3]);
                warn_if_outside_unit(self.scene, &ctx, "alpha", &rgba[3..]);
                warn_if_outside_unit(self.scene, &ctx, "metallic", &[metallic]);
                warn_if_outside_unit(self.scene, &ctx, "roughness", &[roughness]);
                rgba = [
                    rgba[0].clamp(0.0, 1.0),
                    rgba[1].clamp(0.0, 1.0),
                    rgba[2].clamp(0.0, 1.0),
                    rgba[3].clamp(0.0, 1.0),
                ];
                let emissive = if let Some(ev) = kw.get("emissive") {
                    let v = ev.as_vec3(&ctx)?;
                    let e = [v.x as f32, v.y as f32, v.z as f32];
                    warn_if_outside_unit(self.scene, &ctx, "emissive", &e);
                    e.map(|c| c.clamp(0.0, 1.0))
                } else {
                    [0.0, 0.0, 0.0]
                };
                let emissive_strength = kw
                    .get("emissive_strength")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0) as f32;
                warn_if_outside_range(
                    self.scene,
                    &ctx,
                    "emissive_strength",
                    &[emissive_strength],
                    0.0,
                    f32::INFINITY,
                    "",
                );
                let transmission = kw
                    .get("transmission")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0) as f32;
                warn_if_outside_unit(self.scene, &ctx, "transmission", &[transmission]);
                let ior = kw
                    .get("ior")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.5) as f32;
                warn_if_outside_range(self.scene, &ctx, "ior", &[ior], 1.0, 3.0, "");
                let double_sided = kw
                    .get("double_sided")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                let tag_filter = kw.get_any(&["faces", "tag"])
                    .map(|v| v.as_str(&ctx))
                    .transpose()?;
                let base_color_tex = if let Some(tv) =
                    kw.get_any(&["texture", "map", "base_color_texture"])
                {
                    let tp = tv.as_str(&ctx)?;
                    Some(load_texture_asset(self.scene, tp, &ctx)?)
                } else {
                    None
                };
                let emissive_tex = if let Some(tv) =
                    kw.get_any(&["emissive_texture", "emissive_map"])
                {
                    let tp = tv.as_str(&ctx)?;
                    Some(load_texture_asset(self.scene, tp, &ctx)?)
                } else {
                    None
                };
                let mat = sculta_core::Material {
                    name: mname,
                    color: rgba,
                    metallic: metallic.clamp(0.0, 1.0),
                    roughness: roughness.clamp(0.0, 1.0),
                    emissive,
                    emissive_strength: emissive_strength.max(0.0),
                    transmission: transmission.clamp(0.0, 1.0),
                    ior: ior.clamp(1.0, 3.0),
                    double_sided,
                    base_color_tex,
                    emissive_tex,
                };
                if (pos.len() == 1 || (pos.is_empty() && kw.contains_key("name")))
                    && kw
                        .keys()
                        .all(|k| matches!(k.as_str(), "name" | "faces" | "tag"))
                {
                    self.name_only_mats
                        .entry(mat.name.clone())
                        .or_insert_with(|| NameOnlyMaterial {
                            line,
                            material: mat.clone(),
                            used: false,
                            other_owner: None,
                        });
                }
                mesh.assign_material(mat, tag_filter);
                Ok(mesh)
            }
            "color" => {
                let mut rgba = if pos.len() == 1 {
                    pos[0].as_rgba(&ctx)?
                } else {
                    let r = pos
                        .first()
                        .ok_or(format!("{ctx}: missing r"))?
                        .as_num(&ctx)? as f32;
                    let g = pos
                        .get(1)
                        .ok_or(format!("{ctx}: missing g"))?
                        .as_num(&ctx)? as f32;
                    let b = pos
                        .get(2)
                        .ok_or(format!("{ctx}: missing b"))?
                        .as_num(&ctx)? as f32;
                    let a = pos
                        .get(3)
                        .map(|v| v.as_num(&ctx))
                        .transpose()?
                        .unwrap_or(1.0) as f32;
                    [r, g, b, a]
                };
                if let Some(av) = kw.get_any(&["alpha", "opacity", "a"])
                {
                    rgba[3] = av.as_num(&ctx)? as f32;
                }
                warn_if_outside_unit(self.scene, &ctx, "color", &rgba[..3]);
                warn_if_outside_unit(self.scene, &ctx, "alpha", &rgba[3..]);
                rgba = [
                    rgba[0].clamp(0.0, 1.0),
                    rgba[1].clamp(0.0, 1.0),
                    rgba[2].clamp(0.0, 1.0),
                    rgba[3].clamp(0.0, 1.0),
                ];
                let tag_filter = kw.get_any(&["faces", "tag"])
                    .map(|v| v.as_str(&ctx))
                    .transpose()?;
                let name = if rgba[3] < 1.0 - 1e-4 {
                    format!(
                        "rgba_{:.2}_{:.2}_{:.2}_{:.2}",
                        rgba[0], rgba[1], rgba[2], rgba[3]
                    )
                } else {
                    format!("rgb_{:.2}_{:.2}_{:.2}", rgba[0], rgba[1], rgba[2])
                };
                let mat = sculta_core::Material {
                    name,
                    color: rgba,
                    metallic: 0.0,
                    roughness: 0.5,
                    ..Default::default()
                };
                mesh.assign_material(mat, tag_filter);
                Ok(mesh)
            }
            "mirror" => {
                let ax = pos.first().or(kw.get("axis"))
                    .ok_or(format!("{ctx}: missing axis"))?
                    .as_str(&ctx)?
                    .chars()
                    .next()
                    .ok_or_else(|| format!("{ctx}: invalid axis '' (use x, y, z)"))?;
                let u = kw.get("union").or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                sculta_core::ops::mirror_mesh(&mesh, ax, u, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_linear" | "array" => {
                let cnt = whole_count(
                    kw.get_any(&["count", "n"]).or(pos.first())
                        .ok_or(format!("{ctx}: missing count"))?
                        .as_num(&ctx)?,
                    &ctx,
                )?;
                let step = kw.get("step").or(pos.get(1))
                    .ok_or(format!("{ctx}: missing step (dx,dy,dz)"))?
                    .as_vec3(&ctx)?;
                let u = kw.get("union").or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                if cnt > 256 {
                    self.scene.push_warning(format!(
                        "array: count={cnt} clamped to 256 (supported range 1..=256)"
                    ));
                }
                sculta_core::ops::array_linear_bounded(
                    &mesh,
                    cnt.min(256),
                    step,
                    u,
                    self.scene.max_faces_per_part,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))
            }
            "pattern_radial" | "radial" => {
                let cnt = whole_count(
                    kw.get_any(&["count", "n"]).or(pos.first())
                        .ok_or(format!("{ctx}: missing count"))?
                        .as_num(&ctx)?,
                    &ctx,
                )?;
                let (pos_r, pos_u) = match pos.get(1) {
                    Some(Val::Bool(_)) => (None, pos.get(1)),
                    Some(_) => (pos.get(1), pos.get(2)),
                    None => (None, None),
                };
                let radius = kw.get_any(&["r", "radius"])
                    .or(pos_r)
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let axis = axis_letter(kw.get("axis"), &ctx)?;
                let u = kw
                    .get("union")
                    .or(pos_u)
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                if cnt > 256 {
                    self.scene.push_warning(format!(
                        "radial: count={cnt} clamped to 256 (supported range 1..=256)"
                    ));
                }
                sculta_core::ops::array_radial_ex_bounded(
                    &mesh,
                    cnt.min(256),
                    radius,
                    axis,
                    u,
                    self.scene.max_faces_per_part,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))
            }
            "decimate" | "lod" => {
                let ratio = kw.get("ratio").or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.5);
                let target_faces = kw.get_any(&["faces", "target_faces"])
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .map(|x| {
                        if x.is_finite() && x < 4.0 {
                            self.scene.push_warning(format!(
                                "decimate: faces={x} clamped to 4 (minimum)"
                            ));
                        }
                        x.max(4.0) as usize
                    });
                sculta_core::ops::decimate_mesh(&mesh, ratio, target_faces, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "smooth" => {
                let angle = kw.get("angle").or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(35.0);
                let weighted = kw.get("weighted").or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                warn_if_clamped_f64(self.scene, "smooth", "angle", angle, 0.0, 180.0);
                let clamped = angle.clamp(0.0, 180.0);
                mesh.smooth_angle_deg = if clamped > 0.0 { Some(clamped) } else { None };
                mesh.weighted_normals = clamped > 0.0 && weighted;
                mesh.set_smooth_spans(Vec::new());
                Ok(mesh)
            }
            "flat" => {
                mesh.smooth_angle_deg = None;
                mesh.weighted_normals = false;
                mesh.set_smooth_spans(Vec::new());
                Ok(mesh)
            }
            "pivot" => {
                let v = kw.get_any(&["at", "mode"]).or(pos.first())
                    .ok_or(format!(
                        "{ctx}: missing pivot (\"origin\", \"center\", \"base\" or (x, y, z))"
                    ))?;
                mesh.pivot = Some(v.as_pivot(&ctx)?);
                Ok(mesh)
            }
            "intent" => {
                let mut labels: Vec<String> = Vec::new();
                for v in &pos {
                    match v {
                        Val::List(items) => {
                            for item in items {
                                labels.push(item.as_str(&ctx)?.to_string());
                            }
                        }
                        other => labels.push(other.as_str(&ctx)?.to_string()),
                    }
                }
                if let Some(kv) = kw
                    .get("kind")
                    .or_else(|| kw.get("tag"))
                    .or_else(|| kw.get("intent"))
                {
                    match kv {
                        Val::List(items) => {
                            for item in items {
                                labels.push(item.as_str(&ctx)?.to_string());
                            }
                        }
                        other => labels.push(other.as_str(&ctx)?.to_string()),
                    }
                }
                if labels.is_empty() {
                    return Err(format!(
                        "{ctx}: missing intent (\"seated\", \"reveal\", \"display\", or \"sheet\")"
                    ));
                }
                for label in &labels {
                    mesh.add_intent(label).map_err(|e| format!("{ctx}: {e}"))?;
                }
                Ok(mesh)
            }
            "solidify" => {
                let t = kw.get_any(&["t", "thickness"]).or(pos.first())
                    .ok_or(format!("{ctx}: missing thickness"))?
                    .as_num(&ctx)?;
                let offset = kw.get("offset").or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(-1.0);
                let open_top = kw.get("open_top").or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                sculta_core::deform::solidify_mesh(&mesh, t, offset, open_top, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "deform" => {
                let mode = kw.get("mode").or(pos.first())
                    .ok_or(format!(
                        "{ctx}: missing deform mode (bend|twist|taper|curve|lattice)"
                    ))?
                    .as_str(&ctx)?;
                // The parameter each positional argument fills, as the arms below read them: the 3rd is
                // the angle for bend and twist and the factor for taper. Any other mode is left unchecked
                // so that deform_simple reports it as unknown.
                let slots: Option<&[&str]> = match mode.to_lowercase().as_str() {
                    "curve" => Some(&["mode", "path", "axis"]),
                    "lattice" => Some(&["mode", "corners"]),
                    "bend" | "twist" => Some(&["mode", "axis", "angle"]),
                    "taper" => Some(&["mode", "axis", "factor"]),
                    "noise" => Some(&["mode", "amount", "scale", "octaves", "seed"]),
                    _ => None,
                };
                if let Some(slots) = slots {
                    check_positional_slots(pos.len(), slots, &kw, &ctx)?;
                }
                match mode.to_lowercase().as_str() {
                    "curve" => {
                        let path = kw.get("path").or(pos.get(1))
                            .ok_or(format!("{ctx}: deform('curve') missing path=[(x,y,z),...]"))?
                            .as_vec3_list(&ctx)?;
                        let axis = axis_letter(kw.get("axis").or(pos.get(2)), &ctx)?;
                        let subdivs = if let Some(v) = kw.get("subdivs") {
                            let n = v.as_num(&ctx)?;
                            if !n.is_finite() || n < 1.0 {
                                return Err(format!(
                                    "{ctx}: deform('curve') requires subdivs >= 1 (got {n})"
                                ));
                            }
                            n.round() as usize
                        } else {
                            1
                        };
                        sculta_core::deform::deform_curve_subdivs(
                            &mesh, &path, axis, subdivs, op_id,
                        )
                        .map_err(|e| format!("{ctx}: {e}"))
                    }
                    "lattice" => {
                        let pts = kw.get("corners").or(pos.get(1))
                            .ok_or(format!("{ctx}: deform('lattice') missing 8 corner points"))?
                            .as_vec3_list(&ctx)?;
                        let corners: [Vec3; 8] = pts.try_into().map_err(|pts: Vec<Vec3>| {
                            format!(
                                "{ctx}: deform('lattice') requires exactly 8 corner points, got {}",
                                pts.len()
                            )
                        })?;
                        sculta_core::deform::deform_lattice(&mesh, &corners, op_id)
                            .map_err(|e| format!("{ctx}: {e}"))
                    }
                    "noise" => {
                        let amount = kw
                            .get("amount")
                            .or_else(|| kw.get("amp"))
                            .or_else(|| pos.get(1))
                            .ok_or(format!("{ctx}: deform('noise') missing amount="))?
                            .as_num(&ctx)?;
                        let scale = kw
                            .get("scale")
                            .or_else(|| pos.get(2))
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(1.0);
                        let octaves = whole_count(
                            kw.get("octaves")
                                .or_else(|| pos.get(3))
                                .map(|v| v.as_num(&ctx))
                                .transpose()?
                                .unwrap_or(4.0),
                            &ctx,
                        )?;
                        let seed = rand_arg(
                            kw.get("seed")
                                .or_else(|| pos.get(4))
                                .map(|v| v.as_num(&ctx))
                                .transpose()?
                                .unwrap_or(0.0),
                            "seed",
                            &ctx,
                        )?;
                        sculta_core::deform::deform_noise(
                            &mesh,
                            amount,
                            scale,
                            octaves,
                            seed as u64,
                            op_id,
                        )
                        .map_err(|e| format!("{ctx}: {e}"))
                    }
                    _ => {
                        let axis = axis_letter(kw.get("axis").or(pos.get(1)), &ctx)?;
                        let angle = kw.get("angle").or(pos.get(2))
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(45.0);
                        let factor = kw.get("factor").or(pos.get(2))
                            .map(|v| v.as_num(&ctx))
                            .transpose()?
                            .unwrap_or(0.5);
                        let subdivs = whole_count(
                            kw.get("subdivs")
                                .map(|v| v.as_num(&ctx))
                                .transpose()?
                                .unwrap_or(0.0),
                            &ctx,
                        )?;
                        sculta_core::deform::deform_simple(
                            &mesh, mode, axis, angle, factor, subdivs, op_id,
                        )
                        .map_err(|e| format!("{ctx}: {e}"))
                    }
                }
            }
            "unwrap" | "uv" => {
                if let Some(fn_val) = kw.get("fn") {
                    let lam = self.resolve_callable(fn_val, &ctx)?;
                    let sel = kw
                        .get_any(&["faces", "tag"])
                        .map(|v| v.as_str(&ctx))
                        .transpose()?
                        .map(|s| FaceSelector::parse_simple(s).map_err(|e| format!("{ctx}: {e}")))
                        .transpose()?;
                    let (flat_n, offs) = mesh.compute_corner_normals_flat();
                    let selected: Option<Vec<bool>> = sel.as_ref().map(|s| {
                        let idxs = s.select(&mesh);
                        let mut mask = vec![false; mesh.faces.len()];
                        for fi in idxs {
                            if fi < mask.len() {
                                mask[fi] = true;
                            }
                        }
                        mask
                    });
                    let mut eval_count = 0usize;
                    for fi in 0..mesh.faces.len() {
                        if let Some(ref mask) = selected {
                            if !mask[fi] {
                                continue;
                            }
                        }
                        let n_verts = mesh.faces[fi].verts.len();
                        let face_n = mesh.face_normal(fi);
                        let mut uvs = Vec::with_capacity(n_verts);
                        for ci in 0..n_verts {
                            eval_count += 1;
                            if eval_count > MAX_LAMBDA_EVALS {
                                return Err(format!(
                                    "{ctx}: fn= corner evaluation count exceeds limit ({MAX_LAMBDA_EVALS})"
                                ));
                            }
                            let vi = mesh.faces[fi].verts[ci];
                            let p = mesh.verts[vi];
                            let n = flat_n.get(offs[fi] + ci).copied().unwrap_or(face_n);
                            let p_val = Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)]);
                            let n_val = Val::List(vec![Val::Num(n.x), Val::Num(n.y), Val::Num(n.z)]);
                            let res = self.eval_lambda(&lam, &[p_val, n_val], line)?;
                            let (u, v) = res.as_vec2(&ctx)?;
                            if !u.is_finite() || !v.is_finite() {
                                return Err(format!("{ctx}: fn= returned non-finite UV ({u}, {v})"));
                            }
                            uvs.push([u as f32, v as f32]);
                        }
                        mesh.faces[fi].uvs = uvs;
                    }
                    return Ok(mesh);
                }
                let angle = kw.get("angle").or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(45.0);
                let margin = kw.get("margin").or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.01) as f32;
                let stats = sculta_core::uv::unwrap_lscm(&mut mesh, angle, margin)
                    .map_err(|e| format!("{ctx}: {e}"))?;
                self.scene.push_note(format!(
                    "uv: charts={} util={:.1}% stretch={:.3} inv={}",
                    stats.charts,
                    stats.utilization * 100.0,
                    stats.mean_stretch,
                    stats.inverted_tris
                ));
                Ok(mesh)
            }
            "tangents" => {
                let mode_s = kw.get("mode").or(pos.first())
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("mikk");
                match mode_s.trim().to_ascii_lowercase().as_str() {
                    "mikk" | "uv" | "auto" => {
                        if kw.contains_key("origin")
                            || kw.contains_key("at")
                            || kw.contains_key("axis")
                            || pos.len() > 1
                        {
                            return Err(format!(
                                "{ctx}: origin=/axis= apply only to tangents(\"radial\", origin=, axis=)"
                            ));
                        }
                        mesh.set_tangent_mode(Some(sculta_core::TangentMode::Mikk));
                    }
                    "radial" | "spun" | "aniso_radial" => {
                        let (def_orig, def_axis) = mesh.infer_radial_axis();
                        let origin = kw.get_any(&["origin", "at"]).or(pos.get(1))
                            .map(|v| v.as_vec3(&ctx))
                            .transpose()?
                            .unwrap_or(def_orig);
                        let axis = if let Some(av) = kw.get("axis").or(pos.get(2)) {
                            parse_dir_vec(av, &ctx)?
                        } else {
                            def_axis
                        };
                        if axis.len_sq() <= 1e-18 {
                            return Err(format!("{ctx}: axis vector must be non-zero"));
                        }
                        mesh.set_tangent_mode(Some(sculta_core::TangentMode::Radial {
                            origin,
                            axis: axis.normalized(),
                        }));
                    }
                    other => {
                        return Err(format!(
                            "{ctx}: unknown tangent mode '{other}' (expected \"mikk\" or \"radial\")"
                        ));
                    }
                }
                Ok(mesh)
            }
            "decal_anchor" | "anchor" => {
                let anchor = parse_decal_anchor_val(&pos, &kw, Some(&mesh), &ctx)?;
                mesh.add_decal_anchor(anchor);
                Ok(mesh)
            }
            "vcolor" | "bake_color" => {
                if let Some(fn_val) = kw.get("fn") {
                    let lam = self.resolve_callable(fn_val, &ctx)?;
                    let sel = kw
                        .get_any(&["faces", "tag"])
                        .map(|v| v.as_str(&ctx))
                        .transpose()?
                        .map(|s| FaceSelector::parse_simple(s).map_err(|e| format!("{ctx}: {e}")))
                        .transpose()?;
                    let multiply = kw
                        .get("multiply")
                        .map(|v| v.as_bool(&ctx))
                        .transpose()?
                        .unwrap_or(false);
                    let (flat_n, offs) = mesh.compute_corner_normals_flat();
                    let selected: Option<Vec<bool>> = sel.as_ref().map(|s| {
                        let idxs = s.select(&mesh);
                        let mut mask = vec![false; mesh.faces.len()];
                        for fi in idxs {
                            if fi < mask.len() {
                                mask[fi] = true;
                            }
                        }
                        mask
                    });
                    let mut eval_count = 0usize;
                    for fi in 0..mesh.faces.len() {
                        if let Some(ref mask) = selected {
                            if !mask[fi] {
                                continue;
                            }
                        }
                        let n_verts = mesh.faces[fi].verts.len();
                        let face_n = mesh.face_normal(fi);
                        let existing = mesh.faces[fi].colors.clone();
                        let mut cols = Vec::with_capacity(n_verts);
                        for ci in 0..n_verts {
                            eval_count += 1;
                            if eval_count > MAX_LAMBDA_EVALS {
                                return Err(format!(
                                    "{ctx}: fn= corner evaluation count exceeds limit ({MAX_LAMBDA_EVALS})"
                                ));
                            }
                            let vi = mesh.faces[fi].verts[ci];
                            let p = mesh.verts[vi];
                            let n = flat_n.get(offs[fi] + ci).copied().unwrap_or(face_n);
                            let p_val = Val::List(vec![Val::Num(p.x), Val::Num(p.y), Val::Num(p.z)]);
                            let n_val = Val::List(vec![Val::Num(n.x), Val::Num(n.y), Val::Num(n.z)]);
                            let res = self.eval_lambda(&lam, &[p_val, n_val], line)?;
                            let mut c = res.as_rgba(&ctx)?;
                            for ch in &mut c {
                                *ch = ch.clamp(0.0, 1.0);
                            }
                            if multiply {
                                if let Some(&prev) = existing.get(ci) {
                                    c = [
                                        c[0] * prev[0],
                                        c[1] * prev[1],
                                        c[2] * prev[2],
                                        c[3] * prev[3],
                                    ];
                                }
                            }
                            cols.push(c);
                        }
                        mesh.faces[fi].colors = cols;
                    }
                    return Ok(mesh);
                }
                let mut params = sculta_core::ops::VColorParams::default();
                if let Some(cv) = kw.get("color").or(pos.first()) {
                    let c = cv.as_rgba(&ctx)?;
                    warn_if_outside_unit(self.scene, &ctx, "color", &c[..3]);
                    warn_if_outside_unit(self.scene, &ctx, "alpha", &c[3..]);
                    params.color = Some(c);
                }
                if let Some(lv) = kw.get("low") {
                    let c = lv.as_rgba(&ctx)?;
                    warn_if_outside_unit(self.scene, &ctx, "low", &c[..3]);
                    warn_if_outside_unit(self.scene, &ctx, "alpha", &c[3..]);
                    params.low = Some(c);
                }
                if let Some(hv) = kw.get("high") {
                    let c = hv.as_rgba(&ctx)?;
                    warn_if_outside_unit(self.scene, &ctx, "high", &c[..3]);
                    warn_if_outside_unit(self.scene, &ctx, "alpha", &c[3..]);
                    params.high = Some(c);
                }
                if params.low.is_some() != params.high.is_some() {
                    return Err(format!(
                        "{ctx}: gradient requires both low= and high= colors"
                    ));
                }
                if let Some(rv) = kw.get("ramp") {
                    if params.low.is_some() || params.high.is_some() {
                        return Err(format!("{ctx}: use ramp= or low=/high=, not both"));
                    }
                    let Val::List(items) = rv else {
                        return Err(format!(
                            "{ctx}: ramp= takes a list of (position, color) pairs, such as [(0, (0.3, 0.5, 0.2)), (8, (0.95, 0.95, 0.95))]"
                        ));
                    };
                    let mut stops = Vec::with_capacity(items.len());
                    for item in items {
                        let Val::List(pair) = item else {
                            return Err(format!(
                                "{ctx}: ramp= takes a list of (position, color) pairs, such as [(0, (0.3, 0.5, 0.2)), (8, (0.95, 0.95, 0.95))]"
                            ));
                        };
                        if pair.len() != 2 {
                            return Err(format!(
                                "{ctx}: ramp= takes a list of (position, color) pairs, such as [(0, (0.3, 0.5, 0.2)), (8, (0.95, 0.95, 0.95))]"
                            ));
                        }
                        let stop_pos = pair[0].as_num(&ctx)?;
                        let col = pair[1].as_rgba(&ctx)?;
                        warn_if_outside_unit(self.scene, &ctx, "ramp", &col[..3]);
                        warn_if_outside_unit(self.scene, &ctx, "alpha", &col[3..]);
                        stops.push((stop_pos, col));
                    }
                    params.ramp = Some(stops);
                }
                if let Some(axv) = kw.get("axis") {
                    let s = axv.as_str(&ctx)?;
                    params.axis = match s.to_ascii_lowercase().as_str() {
                        "x" => 0,
                        "y" => 1,
                        "z" => 2,
                        _ => return Err(format!("{ctx}: axis must be x, y, or z (got '{s}')")),
                    };
                }
                if let Some(sv) = kw.get("sun") {
                    params.sun = Some(sv.as_vec3(&ctx)?);
                }
                if let Some(shv) = kw.get("shadow") {
                    let c = shv.as_rgba(&ctx)?;
                    warn_if_outside_unit(self.scene, &ctx, "shadow", &c[..3]);
                    warn_if_outside_unit(self.scene, &ctx, "alpha", &c[3..]);
                    params.shadow = Some(c);
                }
                if let Some(av) = kw.get("ambient") {
                    params.ambient = av.as_num(&ctx)? as f32;
                }
                if let Some(stv) = kw.get("steps") {
                    params.steps = whole_count(stv.as_num(&ctx)?, &ctx)? as u32;
                }
                if let Some(aov) = kw.get("ao") {
                    params.ao = aov.as_num(&ctx)? as f32;
                }
                if let Some(fv) = kw.get("faces") {
                    let sel_s = fv.as_str(&ctx)?;
                    params.selector =
                        Some(FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?);
                }
                if let Some(mv) = kw.get("multiply") {
                    params.multiply = mv.as_bool(&ctx)?;
                }
                sculta_core::ops::op_vcolor(&mesh, &params).map_err(|e| format!("{ctx}: {e}"))
            }
            "smooth_add" | "sadd" | "smooth_cut" | "scut" | "smooth_intersect" | "sintersect" => {
                let other_val = pos.first().or(kw.get_any(&["other", "b"]))
                    .ok_or_else(|| format!("{ctx}: missing operand mesh"))?;
                let mut other = match other_val {
                    Val::List(items) => {
                        let m = self.mesh_or_union(Val::List(items.clone()), &ctx)?;
                        Arc::unwrap_or_clone(m)
                    }
                    v => v.as_mesh(&ctx)?,
                };
                if let Some(at) = kw.get("at") {
                    let p = at.as_vec3(&ctx)?;
                    other.translate(p);
                }
                let r = kw.get_any(&["r", "radius", "k"]).or(pos.get(1))
                    .ok_or_else(|| format!("{ctx}: missing smooth blend radius r"))?
                    .as_num(&ctx)?;
                let voxel_size = kw.get_any(&["voxel_size", "size"]).or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let op = match op_name {
                    "smooth_add" | "sadd" => sculta_core::sdf_blend::SmoothBoolOp::Union,
                    "smooth_cut" | "scut" => sculta_core::sdf_blend::SmoothBoolOp::Difference,
                    _ => sculta_core::sdf_blend::SmoothBoolOp::Intersection,
                };
                sculta_core::sdf_blend::smooth_boolean(&mesh, &other, op, r, voxel_size, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "repair" => {
                let weld_tol = kw.get_any(&["weld_tol", "tol"]).or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let fill_holes = kw.get("fill_holes").or(pos.get(1))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let fix_winding = kw.get("fix_winding").or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(true);
                let opts = sculta_core::repair::RepairOptions {
                    weld_tol,
                    fill_holes,
                    fix_winding,
                };
                let (repaired, report) = sculta_core::repair::repair_mesh(&mesh, &opts);
                let target = self.current_target.as_deref().unwrap_or("mesh");
                self.scene.push_note(report.summary(target));
                Ok(repaired)
            }
            "remesh" => {
                let vs = kw.get_any(&["voxel_size", "size"]).or(pos.first())
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                sculta_core::remesh::remesh_voxel(&mesh, vs, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "bisect" => {
                let n = kw.get("normal").or(pos.first())
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::Z);
                let offset = kw.get("offset").or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.0);
                let clear_inner = kw.get("clear_inner").or(pos.get(2))
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?
                    .unwrap_or(false);
                sculta_core::remesh::bisect_mesh(&mesh, n, offset, clear_inner, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "imprint" => {
                let src_val = kw.get_any(&["curves", "curve", "profile", "text"]).or(pos.first())
                    .ok_or_else(|| {
                        format!(
                            "{ctx}: missing curve points [(x,y[,z]), ...] or text(...) mesh to imprint"
                        )
                    })?;
                let explicit_closed = kw
                    .get("closed")
                    .map(|v| v.as_bool(&ctx))
                    .transpose()?;
                let curves = parse_imprint_curves(src_val, explicit_closed, &ctx)?;
                let selector = if let Some(fv) = kw.get("faces").or(pos.get(1)) {
                    let sel_s = fv.as_str(&ctx)?;
                    Some(FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?)
                } else {
                    None
                };
                let tag = kw
                    .get("tag")
                    .map(|v| v.as_str(&ctx))
                    .transpose()?
                    .unwrap_or("imprint");
                sculta_core::ops::imprint_curves_on_faces(
                    &mesh,
                    &curves,
                    selector.as_ref(),
                    tag,
                    op_id,
                )
                .map_err(|e| format!("{ctx}: {e}"))
            }
            "grid_on" => {
                let sel_s = kw.get_any(&["faces", "face", "sel", "tag"]).or(pos.first())
                    .ok_or_else(|| {
                        format!(
                            "{ctx}: missing face selector (e.g. | grid_on(front, du=1.5, dv=4.2, w=0.07, d=0.2))"
                        )
                    })?
                    .as_str(&ctx)?;
                let sel = FaceSelector::parse_simple(sel_s).map_err(|e| format!("{ctx}: {e}"))?;
                let du = kw.get_any(&["du", "u"]).or(pos.get(1))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let dv = kw.get_any(&["dv", "v"]).or(pos.get(2))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?;
                let width = kw.get_any(&["w", "width"]).or(pos.get(3))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.05);
                let depth = kw.get_any(&["d", "depth", "t", "thickness"]).or(pos.get(4))
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(0.1);
                let origin = kw.get_any(&["origin", "at"])
                    .map(|v| v.as_vec3(&ctx))
                    .transpose()?
                    .unwrap_or(Vec3::ZERO);
                let offset = kw
                    .get("offset")
                    .map(|v| v.as_num(&ctx))
                    .transpose()?
                    .unwrap_or(1.0);
                let opts = sculta_core::FaceGridOptions {
                    du,
                    dv,
                    width,
                    depth,
                    origin,
                    offset,
                };
                sculta_core::ops::grid_on_faces(&mesh, &sel, opts, op_id)
                    .map_err(|e| format!("{ctx}: {e}"))
            }
            "group" => {
                let path = kw.get_any(&["path", "name"]).or(pos.first())
                    .ok_or(format!(
                        "{ctx}: missing group path (e.g. | group(\"pavilion/drum\"))"
                    ))?
                    .as_str(&ctx)?;
                let pivot = kw.get("pivot").map(|v| v.as_pivot(&ctx)).transpose()?;
                self.pending_group = Some((path.to_string(), pivot));
                Ok(mesh)
            }
            _ => Err(format!(
                "{ctx}: unknown pipeline op '{op_name}'{}",
                unknown_name_hint(op_name, PIPE_OP_NAMES)
            )),
        }
    }
}

pub fn eval_pipe(scene: &mut Scene, src: &str) -> Result<(), String> {
    eval_pipe_typed(scene, src).map_err(|e| e.to_string())
}

fn parse_opt_scales(val: Option<&Val>, ctx: &str) -> Result<Option<Vec<f64>>, String> {
    let Some(v) = val else {
        return Ok(None);
    };
    let Val::List(items) = v else {
        return Err(format!("{ctx}: scales must be a list of numbers"));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        out.push(item.as_num(ctx)?);
    }
    Ok(Some(out))
}

fn parse_sweep_cap(val: Option<&Val>, ctx: &str) -> Result<sculta_core::curves::SweepCap, String> {
    let Some(v) = val else {
        return Ok(sculta_core::curves::SweepCap::Flat);
    };
    let s = v.as_str(ctx)?;
    match s.trim().to_ascii_lowercase().as_str() {
        "flat" => Ok(sculta_core::curves::SweepCap::Flat),
        "round" => Ok(sculta_core::curves::SweepCap::Round),
        "round_tip" | "roundtip" => Ok(sculta_core::curves::SweepCap::RoundTip),
        _ => Err(format!(
            "{ctx}: unknown cap style '{s}' (expected \"flat\", \"round\", or \"round_tip\")"
        )),
    }
}

fn parse_dir_vec(v: &Val, ctx: &str) -> Result<Vec3, String> {
    if let Ok(vec) = v.as_vec3(ctx) {
        return Ok(vec);
    }
    let s = v.as_str(ctx)?;
    match s.trim().to_ascii_lowercase().as_str() {
        "x" | "+x" | "right" => Ok(Vec3::X),
        "-x" | "left" => Ok(-Vec3::X),
        "y" | "+y" | "back" => Ok(Vec3::Y),
        "-y" | "front" => Ok(-Vec3::Y),
        "z" | "+z" | "top" => Ok(Vec3::Z),
        "-z" | "bottom" => Ok(-Vec3::Z),
        _ => Err(format!(
            "{ctx}: expected direction vector (x,y,z) or axis/face name (x, y, z, top, bottom, front, back, left, right), got '{s}'"
        )),
    }
}

fn parse_decal_anchor_val(
    pos: &[Val],
    kw: &HashMap<String, Val>,
    target_mesh: Option<&PolyMesh>,
    ctx: &str,
) -> Result<sculta_core::DecalAnchor, String> {
    let name = kw.get("name").or(pos.first())
        .ok_or_else(|| format!("{ctx}: missing anchor name"))?
        .as_str(ctx)?
        .to_string();
    let size_val = kw.get("size").or(pos.get(1))
        .ok_or_else(|| format!("{ctx}: missing size=(width, height[, depth])"))?;
    let size: [f64; 3] = match size_val {
        Val::List(items) if items.len() == 2 => {
            let w = items[0].as_num(ctx)?;
            let h = items[1].as_num(ctx)?;
            let d = (0.25 * w.min(h)).max(1e-3);
            [w, h, d]
        }
        _ => {
            let v = size_val.as_vec3(ctx)?;
            [v.x, v.y, v.z]
        }
    };
    let normal = if let Some(nv) = kw.get("normal").or(pos.get(3)) {
        parse_dir_vec(nv, ctx)?
    } else {
        Vec3::Z
    };
    let origin = if let Some(av) = kw.get_any(&["at", "origin"]).or(pos.get(2))
    {
        av.as_vec3(ctx)?
    } else if let Some(m) = target_mesh.filter(|m| !m.verts.is_empty()) {
        let bb = m.aabb();
        let c = bb.center();
        let n_unit = if normal.len_sq() > 1e-18 {
            normal.normalized()
        } else {
            Vec3::Z
        };
        let half = bb.size() * 0.5;
        let reach = n_unit.x.abs() * half.x + n_unit.y.abs() * half.y + n_unit.z.abs() * half.z;
        c + n_unit * reach
    } else {
        return Err(format!("{ctx}: missing at=(x,y,z) anchor position"));
    };
    let up = kw.get("up").or(pos.get(4))
        .map(|uv| parse_dir_vec(uv, ctx))
        .transpose()?;
    let mode = kw.get("mode").or(pos.get(5))
        .map(|mv| mv.as_str(ctx).map(str::to_string))
        .transpose()?;
    sculta_core::DecalAnchor::try_new(name, origin, normal, up, size, mode)
        .map_err(|e| format!("{ctx}: {e}"))
}

fn parse_imprint_curves(
    val: &Val,
    explicit_closed: Option<bool>,
    ctx: &str,
) -> Result<Vec<sculta_core::ops::ImprintCurve>, String> {
    use sculta_core::ops::ImprintCurve;
    match val {
        Val::Mesh(m) => {
            let segs = sculta_core::ops::extract_mesh_imprint_segments(m)
                .map_err(|e| format!("{ctx}: {e}"))?;
            Ok(vec![ImprintCurve::Segments2D(segs)])
        }
        Val::List(items) => {
            if items.is_empty() {
                return Err(format!("{ctx}: empty curve list"));
            }
            // Detect single polyline (list of 2D/3D points) vs list of polylines.
            let first_is_point = matches!(
                items.first(),
                Some(Val::List(pt)) if (pt.len() == 2 || pt.len() == 3) && pt.iter().all(|v| matches!(v, Val::Num(_)))
            );
            if first_is_point {
                parse_single_imprint_polyline(items, explicit_closed, ctx).map(|c| vec![c])
            } else {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    match item {
                        Val::Mesh(m) => {
                            let segs = sculta_core::ops::extract_mesh_imprint_segments(m)
                                .map_err(|e| format!("{ctx}: {e}"))?;
                            out.push(ImprintCurve::Segments2D(segs));
                        }
                        Val::List(sub) => {
                            out.push(parse_single_imprint_polyline(sub, explicit_closed, ctx)?);
                        }
                        _ => {
                            return Err(format!(
                                "{ctx}: expected polyline [(x,y[,z]), ...], list of polylines, or mesh"
                            ))
                        }
                    }
                }
                Ok(out)
            }
        }
        _ => Err(format!(
            "{ctx}: expected polyline [(x,y[,z]), ...], list of polylines, or text(...) mesh"
        )),
    }
}

fn parse_single_imprint_polyline(
    items: &[Val],
    explicit_closed: Option<bool>,
    ctx: &str,
) -> Result<sculta_core::ops::ImprintCurve, String> {
    use sculta_core::ops::ImprintCurve;
    if items.len() < 2 {
        return Err(format!("{ctx}: imprint polyline requires at least 2 points"));
    }
    let first_len = match &items[0] {
        Val::List(pt) => pt.len(),
        _ => return Err(format!("{ctx}: expected (x, y) or (x, y, z) point in polyline")),
    };
    if first_len == 3 {
        let mut pts = Vec::with_capacity(items.len());
        for it in items {
            pts.push(it.as_vec3(ctx)?);
        }
        let auto_closed = pts.len() >= 3
            && (pts.first().zip(pts.last()).is_some_and(|(a, b)| (*a - *b).len() < 1e-6));
        let closed = explicit_closed.unwrap_or(auto_closed);
        if closed && pts.len() >= 3 && (pts[0] - *pts.last().expect("non-empty")).len() < 1e-6 {
            pts.pop();
        }
        Ok(ImprintCurve::Poly3D { pts, closed })
    } else if first_len == 2 {
        let mut pts = Vec::with_capacity(items.len());
        for it in items {
            let Val::List(pair) = it else {
                return Err(format!("{ctx}: expected (x, y) point in 2D polyline"));
            };
            if pair.len() != 2 {
                return Err(format!("{ctx}: expected 2 coordinates in 2D polyline point"));
            }
            pts.push((pair[0].as_num(ctx)?, pair[1].as_num(ctx)?));
        }
        let auto_closed = pts.len() >= 3
            && (pts[0].0 - pts.last().expect("non-empty").0)
                .hypot(pts[0].1 - pts.last().expect("non-empty").1)
                < 1e-6;
        let closed = explicit_closed.unwrap_or(auto_closed || pts.len() >= 3);
        if closed
            && pts.len() >= 3
            && (pts[0].0 - pts.last().expect("non-empty").0)
                .hypot(pts[0].1 - pts.last().expect("non-empty").1)
                < 1e-6
        {
            pts.pop();
        }
        Ok(ImprintCurve::Poly2D { pts, closed })
    } else {
        Err(format!(
            "{ctx}: expected (x, y) or (x, y, z) points, got tuple of length {first_len}"
        ))
    }
}

fn json_to_val(v: &serde_json::Value, ctx: &str) -> Result<Val, String> {
    match v {
        serde_json::Value::Null => Ok(Val::Num(0.0)),
        serde_json::Value::Bool(b) => Ok(Val::Bool(*b)),
        serde_json::Value::Number(n) => {
            let f = n
                .as_f64()
                .ok_or_else(|| format!("{ctx}: JSON number out of f64 range"))?;
            if !f.is_finite() {
                return Err(format!("{ctx}: non-finite JSON number"));
            }
            Ok(Val::Num(f))
        }
        serde_json::Value::String(s) => Ok(Val::Str(s.clone())),
        serde_json::Value::Array(arr) => {
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                out.push(json_to_val(item, ctx)?);
            }
            Ok(Val::List(out))
        }
        serde_json::Value::Object(map) => {
            let mut out = Vec::with_capacity(map.len());
            for (k, val) in map {
                out.push(Val::List(vec![Val::Str(k.clone()), json_to_val(val, ctx)?]));
            }
            Ok(Val::List(out))
        }
    }
}

fn load_texture_asset(
    scene: &Scene,
    path_or_key: &str,
    ctx: &str,
) -> Result<sculta_core::Texture, String> {
    let bytes = scene
        .read_sandboxed_asset_bytes(path_or_key)
        .map_err(|e| format!("{ctx}: {e}"))?;
    let mime: &'static str = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else {
        return Err(format!(
            "{ctx}: texture '{path_or_key}' must be a PNG or JPEG image (glTF 2.0 core formats)"
        ));
    };
    let name = std::path::Path::new(path_or_key)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(path_or_key)
        .to_string();
    Ok(sculta_core::Texture {
        name,
        mime,
        data: Arc::from(bytes.into_boxed_slice()),
        sampler: [0; 4],
    })
}

pub fn eval_pipe_typed(scene: &mut Scene, src: &str) -> Result<(), crate::LangError> {
    crate::eval_script_typed(scene, crate::Dialect::Pipe, src).map(|_| ())
}

pub(crate) fn eval_pipe_inner(scene: &mut Scene, src: &str) -> Result<(), crate::LangError> {
    let toks: Arc<[(Tok, usize)]> = Arc::from(tokenize(src).map_err(crate::LangError::Message)?);
    let mut vars = HashMap::new();
    for (k, &v) in scene.scalars() {
        vars.insert(k.clone(), Val::Num(v));
    }
    let initial_dir = scene.script_dir().map(std::path::Path::to_path_buf);
    #[cfg(not(target_arch = "wasm32"))]
    let plan = branches::plan(&toks, scene);
    let mut p = Parser {
        toks,
        pos: 0,
        depth: 0,
        stmts: 0,
        comp_steps: 0,
        join_bytes_left: MAX_JOIN_BYTES,
        macro_depth: 0,
        macro_calls: 0,
        current_dir: initial_dir,
        include_stack: Vec::new(),
        scene,
        vars,
        macros: HashMap::new(),
        last_stmt_bare_selector: None,
        current_target: None,
        pending_group: None,
        bool_read_depth: 0,
        consumed_reads: Vec::new(),
        refined_reads: Vec::new(),
        invariant_err: None,
        name_only_mats: HashMap::new(),
        #[cfg(not(target_arch = "wasm32"))]
        plan,
    };
    p.run().map_err(|msg| {
        p.invariant_err
            .take()
            .unwrap_or(crate::LangError::Message(msg))
    })
}
