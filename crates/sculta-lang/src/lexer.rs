//! Tokens of Sculta-Pipe.
//!
//! [`tokenize`] splits the text and [`classify`] then settles what only the neighbours can tell:
//! which words are keywords, which `(` opens the parameters of a lambda, and how deep each token
//! nests.

use crate::pipe_expr;
use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

/// A name of the script. `id` numbers the names of one evaluation, so variables need no hashing.
#[derive(Clone)]
pub(crate) struct Name {
    pub(crate) id: u32,
    pub(crate) text: Arc<str>,
}

impl PartialEq for Name {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl fmt::Debug for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text)
    }
}

/// Every name met in one evaluation, included files too.
#[derive(Debug, Clone, Default)]
pub(crate) struct Names {
    ids: HashMap<Arc<str>, u32>,
    all: Vec<Arc<str>>,
}

impl Names {
    pub(crate) fn intern(&mut self, text: &str) -> Name {
        if let Some((text, &id)) = self.ids.get_key_value(text) {
            return Name { id, text: Arc::clone(text) };
        }
        let id = self.all.len() as u32;
        let text: Arc<str> = Arc::from(text);
        self.ids.insert(Arc::clone(&text), id);
        self.all.push(Arc::clone(&text));
        Name { id, text }
    }

    pub(crate) fn id(&self, text: &str) -> Option<usize> {
        self.ids.get(text).map(|&id| id as usize)
    }

    pub(crate) fn text(&self, id: usize) -> &str {
        &self.all[id]
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn len(&self) -> usize {
        self.all.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub(crate) fn symbol(self) -> &'static str {
        match self {
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ArithOp {
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Rem,
}

impl ArithOp {
    pub(crate) fn symbol(self) -> &'static str {
        match self {
            ArithOp::Add => "+",
            ArithOp::Sub => "-",
            ArithOp::Mul => "*",
            ArithOp::Div => "/",
            ArithOp::FloorDiv => "//",
            ArithOp::Rem => "%",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Token {
    Name(Name),
    Num(f64),
    Str(Arc<str>),
    Def,
    Assert,
    If,
    Else,
    For,
    In,
    And,
    Or,
    Not,
    /// The `(` of `(a, b) -> ...`.
    LambdaParen,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Colon,
    Eq,
    Arrow,
    Pipe,
    StarStar,
    Cmp(CmpOp),
    /// `+` or `-`.
    Sum(ArithOp),
    /// `*`, `/`, `//` or `%`.
    Product(ArithOp),
    Newline,
    Eof,
}

impl Token {
    pub(crate) fn describe(&self) -> String {
        let symbol = match self {
            Token::Name(name) => return format!("identifier '{}'", name.text),
            Token::Num(v) => return format!("number '{v}'"),
            Token::Str(s) => return format!("string \"{s}\""),
            Token::Newline => return "end of line".into(),
            Token::Eof => return "end of input".into(),
            Token::Def => return "identifier 'def'".into(),
            Token::Assert => return "identifier 'assert'".into(),
            Token::If => return "identifier 'if'".into(),
            Token::Else => return "identifier 'else'".into(),
            Token::For => return "identifier 'for'".into(),
            Token::In => return "identifier 'in'".into(),
            Token::And => return "identifier 'and'".into(),
            Token::Or => return "identifier 'or'".into(),
            Token::Not => return "identifier 'not'".into(),
            Token::LParen | Token::LambdaParen => "(",
            Token::RParen => ")",
            Token::LBracket => "[",
            Token::RBracket => "]",
            Token::Comma => ",",
            Token::Colon => ":",
            Token::Eq => "=",
            Token::Arrow => "->",
            Token::Pipe => "|",
            Token::StarStar => "**",
            Token::Cmp(op) => op.symbol(),
            Token::Sum(op) | Token::Product(op) => op.symbol(),
        };
        format!("'{symbol}'")
    }

    pub(crate) fn opens(&self) -> bool {
        matches!(self, Token::LParen | Token::LambdaParen | Token::LBracket)
    }

    pub(crate) fn closes(&self) -> bool {
        matches!(self, Token::RParen | Token::RBracket)
    }

    pub(crate) fn ends_statement(&self) -> bool {
        matches!(self, Token::Newline | Token::Eof)
    }

    /// Whether an operand can start here, given that one is expected.
    fn starts_operand(&self) -> bool {
        matches!(self, Token::Name(_) | Token::Num(_) | Token::Str(_) | Token::Sum(_))
            || self.opens()
    }

    /// Whether an operand can end here, so that `-` after it subtracts.
    fn ends_operand(&self) -> bool {
        matches!(self, Token::Name(_) | Token::Num(_) | Token::Str(_)) || self.closes()
    }
}

/// Where a token stands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Pos {
    pub(crate) line: u32,
    /// Evaluator levels around an operand that starts here.
    pub(crate) level: u32,
}

#[derive(Debug, Clone)]
pub(crate) struct Lexeme {
    pub(crate) token: Token,
    pub(crate) pos: Pos,
}

/// Levels of an operand of a statement. Each bracket or call around it adds two more.
pub(crate) const BASE_LEVEL: u32 = 2;

struct Lexer<'s> {
    src: &'s str,
    /// Byte position in `src`.
    at: usize,
    line: u32,
    /// Open brackets, negative after unmatched closing ones.
    depth: i32,
    out: Vec<Lexeme>,
}

impl<'s> Lexer<'s> {
    fn peek(&self, ahead: usize) -> Option<u8> {
        self.src.as_bytes().get(self.at + ahead).copied()
    }

    /// Emit `token`, which is `len` bytes long.
    fn push(&mut self, token: Token, len: usize) {
        let pos = Pos { line: self.line, ..Pos::default() };
        self.out.push(Lexeme { token, pos });
        self.at += len;
    }

    /// Skip while `keep` accepts the next byte, and return what was skipped.
    fn take_while(&mut self, mut keep: impl FnMut(u8) -> bool) -> &'s str {
        let start = self.at;
        while self.peek(0).is_some_and(&mut keep) {
            self.at += 1;
        }
        &self.src[start..self.at]
    }

    fn skip_comment(&mut self) {
        self.take_while(|b| b != b'\n');
    }

    /// End the line. `|` or `+` at the start of the next one, or `+` at the end, continues it.
    fn newline(&mut self) {
        self.line += 1;
        self.at += 1;
        if self.depth != 0 {
            return;
        }
        loop {
            match self.peek(0) {
                Some(b'\n') => {
                    self.line += 1;
                    self.at += 1;
                }
                Some(b' ' | b'\t' | b'\r') => self.at += 1,
                Some(b'#') => self.skip_comment(),
                Some(b'|') => return,
                _ => break,
            }
        }
        let before = self.out.last().map(|l| &l.token);
        let continues = self.peek(0) == Some(b'+') && before.is_some_and(|t| *t != Token::Newline);
        if continues || before == Some(&Token::Sum(ArithOp::Add)) {
            return;
        }
        self.push(Token::Newline, 0);
    }

    fn number(&mut self) -> Result<(), String> {
        let line = self.line;
        let mut previous = 0;
        let text = self.take_while(|b| {
            let exponent_sign =
                matches!(b, b'+' | b'-') && matches!(previous, b'e' | b'E');
            previous = b;
            b.is_ascii_digit() || matches!(b, b'.' | b'e' | b'E') || exponent_sign
        });
        let value: f64 = text
            .parse()
            .map_err(|_| format!("line {line}: invalid number '{text}'"))?;
        // `1e999` parses fine but overflows to inf, which would leak into geometry and exports.
        if !value.is_finite() {
            return Err(format!("line {line}: non-finite number '{text}' (out of range)"));
        }
        self.push(Token::Num(value), 0);
        Ok(())
    }

    fn string(&mut self, quote: u8) -> Result<(), String> {
        self.at += 1;
        let text = self.take_while(|b| b != quote);
        if self.peek(0).is_none() {
            return Err(format!("line {}: unterminated string literal", self.line));
        }
        self.push(Token::Str(Arc::from(text)), 1);
        self.line += text.bytes().filter(|&b| b == b'\n').count() as u32;
        Ok(())
    }

    /// The error for a ':' outside brackets.
    fn stray_colon(&self) -> String {
        let start = self
            .out
            .iter()
            .rposition(|l| l.token == Token::Newline)
            .map_or(0, |p| p + 1);
        if starts_loop(&self.out[start..]) {
            return pipe_expr::statement_for_error(self.line as usize);
        }
        if starts_condition(&self.out[start..]) {
            return pipe_expr::statement_if_error(self.line as usize);
        }
        format!("line {}: unexpected character ':'", self.line)
    }

    fn run(&mut self, names: &mut Names) -> Result<(), String> {
        while let Some(byte) = self.peek(0) {
            let next = self.peek(1);
            match byte {
                b' ' | b'\t' | b'\r' => self.at += 1,
                b'\\' if next == Some(b'\n') => {
                    self.at += 2;
                    self.line += 1;
                }
                b'\\' if next == Some(b'\r') && self.peek(2) == Some(b'\n') => {
                    self.at += 3;
                    self.line += 1;
                }
                b'#' => self.skip_comment(),
                b'\n' => self.newline(),
                b'(' | b'[' => {
                    self.depth += 1;
                    let token = if byte == b'(' { Token::LParen } else { Token::LBracket };
                    self.push(token, 1);
                }
                b')' | b']' => {
                    self.depth -= 1;
                    let token = if byte == b')' { Token::RParen } else { Token::RBracket };
                    self.push(token, 1);
                }
                b',' => self.push(Token::Comma, 1),
                b':' if self.depth > 0 => self.push(Token::Colon, 1),
                b':' if self.depth == 0 => return Err(self.stray_colon()),
                b';' => self.push(Token::Newline, 1),
                b'=' if next == Some(b'=') => self.push(Token::Cmp(CmpOp::Eq), 2),
                b'=' => self.push(Token::Eq, 1),
                b'!' if next == Some(b'=') => self.push(Token::Cmp(CmpOp::Ne), 2),
                b'!' => {
                    return Err(format!(
                        "line {}: unexpected character '!' (use 'not' for negation or '!=' for inequality)",
                        self.line
                    ))
                }
                b'&' => {
                    return Err(format!(
                        "line {}: unexpected character '&' (use 'and' for logical AND)",
                        self.line
                    ))
                }
                b'<' if next == Some(b'=') => self.push(Token::Cmp(CmpOp::Le), 2),
                b'<' => self.push(Token::Cmp(CmpOp::Lt), 1),
                b'>' if next == Some(b'=') => self.push(Token::Cmp(CmpOp::Ge), 2),
                b'>' => self.push(Token::Cmp(CmpOp::Gt), 1),
                b'|' => self.push(Token::Pipe, 1),
                b'+' => self.push(Token::Sum(ArithOp::Add), 1),
                b'-' if next == Some(b'>') => self.push(Token::Arrow, 2),
                b'-' => self.push(Token::Sum(ArithOp::Sub), 1),
                b'*' if next == Some(b'*') => self.push(Token::StarStar, 2),
                b'*' => self.push(Token::Product(ArithOp::Mul), 1),
                b'/' if next == Some(b'/') => {
                    let at_start = self.out.last().is_none_or(|l| l.token == Token::Newline);
                    if self.depth == 0 && at_start {
                        return Err(pipe_expr::line_comment_error(self.line as usize));
                    }
                    self.push(Token::Product(ArithOp::FloorDiv), 2);
                }
                b'/' => self.push(Token::Product(ArithOp::Div), 1),
                b'%' => self.push(Token::Product(ArithOp::Rem), 1),
                b'"' | b'\'' => self.string(byte)?,
                b'0'..=b'9' => self.number()?,
                b'.' if next.is_some_and(|b| b.is_ascii_digit()) => self.number()?,
                b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                    let text = self.take_while(|b| b.is_ascii_alphanumeric() || b == b'_');
                    self.push(Token::Name(names.intern(text)), 0);
                }
                _ => {
                    let c = self.src[self.at..].chars().next().unwrap_or_default();
                    return Err(format!("line {}: unexpected character '{c}'", self.line));
                }
            }
        }
        self.push(Token::Eof, 0);
        Ok(())
    }
}

/// Whether the statement in `toks` starts like `for x in`.
pub(crate) fn starts_loop(toks: &[Lexeme]) -> bool {
    let is = |token: &Token, keyword: &Token, text: &str| {
        token == keyword || matches!(token, Token::Name(n) if &*n.text == text)
    };
    matches!(toks, [a, b, c, ..]
        if is(&a.token, &Token::For, "for")
            && matches!(b.token, Token::Name(_))
            && is(&c.token, &Token::In, "in"))
}

/// Whether the statement in `toks` starts with `if`, and not to assign to that name.
pub(crate) fn starts_condition(toks: &[Lexeme]) -> bool {
    let is_if = match toks.first().map(|l| &l.token) {
        Some(Token::If) => true,
        Some(Token::Name(name)) => &*name.text == "if",
        _ => false,
    };
    is_if && toks.get(1).is_none_or(|l| l.token != Token::Eq)
}

/// Whether the script gives `not` a meaning of its own.
fn defines_not(toks: &[Lexeme]) -> bool {
    let is = |l: &Lexeme, text: &str| matches!(&l.token, Token::Name(n) if &*n.text == text);
    toks.windows(2).any(|w| is(&w[0], "def") && is(&w[1], "not"))
        || toks.windows(2).enumerate().any(|(i, w)| {
            let at_start = i == 0 || toks[i - 1].token == Token::Newline;
            at_start && is(&w[0], "not") && w[1].token == Token::Eq
        })
}

/// Whether the `(` at `open` starts `(a, b) ->`.
fn opens_lambda(toks: &[Lexeme], open: usize) -> bool {
    let inside = toks[open + 1..]
        .iter()
        .take_while(|l| matches!(l.token, Token::Name(_) | Token::Comma))
        .count();
    let close = open + 1 + inside;
    toks[close].token == Token::RParen
        && toks.get(close + 1).is_some_and(|l| l.token == Token::Arrow)
}

/// Levels that the operators before an operand add to those of its brackets.
#[derive(Clone, Copy)]
struct Nesting {
    base: u32,
    /// Conditionals, loops and lambdas: until the next comma.
    outer: u32,
    /// `not`: until the next `and` or `or`.
    nots: u32,
    /// Signs and `**`: until the next operator that binds less.
    signs: u32,
}

impl Nesting {
    fn new(base: u32) -> Self {
        Self { base, outer: 0, nots: 0, signs: 0 }
    }

    fn level(&self) -> u32 {
        self.base + self.outer + self.nots + self.signs
    }
}

/// `not_named` is whether `not` is a name in this script.
fn keyword(toks: &[Lexeme], i: usize, not_named: bool) -> Option<Token> {
    let Token::Name(name) = &toks[i].token else {
        return None;
    };
    let next = &toks[i + 1].token;
    // `if=1` names an argument.
    if *next == Token::Eq {
        return None;
    }
    let before = i.checked_sub(1).map(|i| &toks[i].token);
    let at_start = before.is_none_or(|t| *t == Token::Newline);
    // In `for | move(1, 0, 0)` the word stands where only a value can.
    if !before.is_some_and(Token::ends_operand) && !next.starts_operand() {
        return None;
    }
    Some(match &*name.text {
        "def" if at_start => Token::Def,
        "assert" if at_start => Token::Assert,
        "if" => Token::If,
        "else" => Token::Else,
        "for" => Token::For,
        "in" => Token::In,
        "and" => Token::And,
        "or" => Token::Or,
        "not" if !not_named => Token::Not,
        _ => return None,
    })
}

/// Tell keywords and lambdas apart, and give every token its level.
fn classify(toks: &mut [Lexeme]) {
    let mut around: Vec<Nesting> = Vec::new();
    let mut nesting = Nesting::new(BASE_LEVEL);
    let not_named = defines_not(toks);
    for i in 0..toks.len() {
        if let Some(token) = keyword(toks, i, not_named) {
            toks[i].token = token;
        } else if toks[i].token == Token::LParen && opens_lambda(toks, i) {
            toks[i].token = Token::LambdaParen;
        }
        toks[i].pos.level = nesting.level();
        match &toks[i].token {
            Token::LParen | Token::LambdaParen | Token::LBracket => {
                let inside = Nesting::new(nesting.level() + 2);
                around.push(std::mem::replace(&mut nesting, inside));
            }
            Token::RParen | Token::RBracket => {
                nesting = around.pop().unwrap_or(Nesting::new(BASE_LEVEL));
            }
            Token::Newline => {
                around.clear();
                nesting = Nesting::new(BASE_LEVEL);
            }
            Token::Comma => nesting = Nesting::new(nesting.base),
            Token::If | Token::For | Token::Arrow => {
                nesting.outer += 1;
                nesting.nots = 0;
                nesting.signs = 0;
            }
            Token::And | Token::Or => {
                nesting.nots = 0;
                nesting.signs = 0;
            }
            Token::Not => nesting.nots += 1,
            Token::StarStar => nesting.signs += 1,
            Token::Sum(_) if i == 0 || !toks[i - 1].token.ends_operand() => nesting.signs += 1,
            Token::Sum(_) | Token::Product(_) | Token::Cmp(_) | Token::Pipe | Token::Else => {
                nesting.signs = 0;
            }
            _ => {}
        }
    }
}

/// Split a script into tokens. The last one is always [`Token::Eof`].
pub(crate) fn tokenize(src: &str, names: &mut Names) -> Result<Vec<Lexeme>, String> {
    let mut lexer = Lexer {
        src,
        at: 0,
        line: 1,
        depth: 0,
        out: Vec::with_capacity(src.len() / 3 + 1),
    };
    lexer.run(names)?;
    let mut toks = lexer.out;
    classify(&mut toks);
    Ok(toks)
}
