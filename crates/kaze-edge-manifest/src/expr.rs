//! Closed, control-flow-free scalar expressions and dimension descriptors for
//! `manifest.json` (`edge-1`).

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use thiserror::Error;

/// A numeric constant value used in `constants`, `calib`, and `machine.toml`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum ConstValue {
    Uint(u64),
    Int(i64),
    Float(f64),
}

impl ConstValue {
    /// Returns the value as `u64` if it is a non-negative integer.
    pub fn as_u64(self) -> Option<u64> {
        match self {
            ConstValue::Uint(v) => Some(v),
            ConstValue::Int(v) => u64::try_from(v).ok(),
            ConstValue::Float(_) => None,
        }
    }

    /// Returns the value as `i64` if it fits in `i64` as an integer.
    pub fn as_i64(self) -> Option<i64> {
        match self {
            ConstValue::Uint(v) => i64::try_from(v).ok(),
            ConstValue::Int(v) => Some(v),
            ConstValue::Float(_) => None,
        }
    }

    /// Converts the numeric value to `f64` for range checks and float calibs.
    pub fn as_f64(self) -> f64 {
        match self {
            ConstValue::Uint(v) => v as f64,
            ConstValue::Int(v) => v as f64,
            ConstValue::Float(v) => v,
        }
    }

    /// Compares two numeric constants accurately, avoiding `f64` precision loss
    /// when both operands are integers.
    pub fn cmp_num(self, other: ConstValue) -> Option<std::cmp::Ordering> {
        match (self, other) {
            (ConstValue::Uint(a), ConstValue::Uint(b)) => Some(a.cmp(&b)),
            (ConstValue::Int(a), ConstValue::Int(b)) => Some(a.cmp(&b)),
            (ConstValue::Uint(a), ConstValue::Int(b)) => {
                if b < 0 {
                    Some(std::cmp::Ordering::Greater)
                } else {
                    Some(a.cmp(&(b as u64)))
                }
            }
            (ConstValue::Int(a), ConstValue::Uint(b)) => {
                if a < 0 {
                    Some(std::cmp::Ordering::Less)
                } else {
                    Some((a as u64).cmp(&b))
                }
            }
            _ => self.as_f64().partial_cmp(&other.as_f64()),
        }
    }
}

impl fmt::Display for ConstValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConstValue::Uint(v) => write!(f, "{v}"),
            ConstValue::Int(v) => write!(f, "{v}"),
            ConstValue::Float(v) => write!(f, "{v}"),
        }
    }
}

/// A closed, control-flow-free integer scalar expression:
/// `int` / `constant` / `var` / `calib` / `ceil_div` / `mul` / `add` / `window`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum Expr {
    /// Non-negative integer literal, e.g. `64`.
    Int(u64),
    /// Bare identifier resolving to a declared `constant` or `var`, e.g. `"tokens"` or `"EXPERT_BYTES"`.
    Ident(String),
    /// Explicit build-time constant reference, e.g. `{"constant": "EXPERT_BYTES"}`.
    Constant { constant: String },
    /// Explicit dynamic var reference, e.g. `{"var": "tokens"}`.
    Var { var: String },
    /// Machine-calibrated load-time constant reference, e.g. `{"calib": "CPU_WORKERS"}`.
    Calib { calib: String },
    /// `ceil(a / b)`, e.g. `{"ceil_div": ["tokens", 128]}`.
    CeilDiv { ceil_div: (Box<Expr>, Box<Expr>) },
    /// `a * b`, e.g. `{"mul": ["tokens", 32]}`.
    Mul { mul: (Box<Expr>, Box<Expr>) },
    /// `a + b`, e.g. `{"add": [{"ceil_div": ["tokens", 64]}, "seqs"]}`.
    Add { add: (Box<Expr>, Box<Expr>) },
    /// Windowed slice length `min(max(x - start, 0), len)`, e.g. `{"window": ["tokens", 4096, 4096]}`.
    Window { window: (Box<Expr>, Box<Expr>, Box<Expr>) },
}

/// One buffer/scratch shape dimension: integer constant, constant/var identifier, or calib reference.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged, deny_unknown_fields)]
pub enum Dim {
    /// Fixed extent, e.g. `2048`.
    Const(u64),
    /// Constant or dynamic var name, e.g. `"tokens"` or `"EXPERT_BYTES"`.
    Ident(String),
    /// Calibrated constant extent, e.g. `{"calib": "KV_RESIDENT_PAGES"}`.
    Calib { calib: String },
}

/// Evaluation environment binding constants, vars, and resolved calibs.
#[derive(Debug, Clone, Copy)]
pub struct EvalEnv<'a> {
    pub constants: &'a BTreeMap<String, ConstValue>,
    pub vars: &'a BTreeMap<String, u64>,
    pub calib: &'a BTreeMap<String, ConstValue>,
}

/// Interval evaluation environment binding constants plus `[min, max]` ranges for vars and calibs.
///
/// Used by static verification to compute sound `[lo, hi]` enclosures even across
/// anti-monotonic operators (`ceil_div` denominator, `window` start offset).
#[derive(Debug, Clone, Copy)]
pub struct IntervalEnv<'a> {
    pub constants: &'a BTreeMap<String, ConstValue>,
    pub vars_min: &'a BTreeMap<String, u64>,
    pub vars_max: &'a BTreeMap<String, u64>,
    pub calib_min: &'a BTreeMap<String, ConstValue>,
    pub calib_max: &'a BTreeMap<String, ConstValue>,
}

/// Errors returned while evaluating an [`Expr`] or [`Dim`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum EvalError {
    #[error("unknown identifier `{0}` (not declared in constants or vars)")]
    UnknownIdent(String),
    #[error("ambiguous identifier `{0}` (declared in both constants and vars)")]
    AmbiguousIdent(String),
    #[error("unknown constant `{0}`")]
    UnknownConstant(String),
    #[error("unknown var `{0}`")]
    UnknownVar(String),
    #[error("unknown calib `{0}`")]
    UnknownCalib(String),
    #[error("`{0}` is not a non-negative integer")]
    NonInteger(String),
    #[error("arithmetic overflow")]
    Overflow,
    #[error("division by zero")]
    DivByZero,
}

impl Expr {
    /// Evaluates this expression to a `u64` using checked integer arithmetic.
    pub fn eval(&self, env: &EvalEnv<'_>) -> Result<u64, EvalError> {
        match self {
            Expr::Int(v) => Ok(*v),
            Expr::Ident(name) => resolve_ident(name, env),
            Expr::Constant { constant } => env
                .constants
                .get(constant)
                .ok_or_else(|| EvalError::UnknownConstant(constant.clone()))?
                .as_u64()
                .ok_or_else(|| EvalError::NonInteger(constant.clone())),
            Expr::Var { var } => env.vars.get(var).copied().ok_or_else(|| EvalError::UnknownVar(var.clone())),
            Expr::Calib { calib } => env
                .calib
                .get(calib)
                .ok_or_else(|| EvalError::UnknownCalib(calib.clone()))?
                .as_u64()
                .ok_or_else(|| EvalError::NonInteger(calib.clone())),
            Expr::CeilDiv { ceil_div: (num, den) } => {
                let d = den.eval(env)?;
                if d == 0 {
                    return Err(EvalError::DivByZero);
                }
                let n = num.eval(env)?;
                if n == 0 {
                    Ok(0)
                } else {
                    Ok((n - 1) / d + 1)
                }
            }
            Expr::Mul { mul: (a, b) } => a.eval(env)?.checked_mul(b.eval(env)?).ok_or(EvalError::Overflow),
            Expr::Add { add: (a, b) } => a.eval(env)?.checked_add(b.eval(env)?).ok_or(EvalError::Overflow),
            Expr::Window { window: (val, start, len) } => {
                let x = val.eval(env)?;
                let s = start.eval(env)?;
                let l = len.eval(env)?;
                Ok(x.saturating_sub(s).min(l))
            }
        }
    }

    /// Evaluates a sound `[lo, hi]` interval enclosure over all variable/calib assignments
    /// within `env` using checked integer arithmetic.
    pub fn eval_interval(&self, env: &IntervalEnv<'_>) -> Result<(u64, u64), EvalError> {
        match self {
            Expr::Int(v) => Ok((*v, *v)),
            Expr::Ident(name) => resolve_ident_interval(name, env),
            Expr::Constant { constant } => {
                let v = env
                    .constants
                    .get(constant)
                    .ok_or_else(|| EvalError::UnknownConstant(constant.clone()))?
                    .as_u64()
                    .ok_or_else(|| EvalError::NonInteger(constant.clone()))?;
                Ok((v, v))
            }
            Expr::Var { var } => {
                let lo = env.vars_min.get(var).copied().ok_or_else(|| EvalError::UnknownVar(var.clone()))?;
                let hi = env.vars_max.get(var).copied().ok_or_else(|| EvalError::UnknownVar(var.clone()))?;
                Ok((lo.min(hi), lo.max(hi)))
            }
            Expr::Calib { calib } => {
                let lo = env
                    .calib_min
                    .get(calib)
                    .ok_or_else(|| EvalError::UnknownCalib(calib.clone()))?
                    .as_u64()
                    .ok_or_else(|| EvalError::NonInteger(calib.clone()))?;
                let hi = env
                    .calib_max
                    .get(calib)
                    .ok_or_else(|| EvalError::UnknownCalib(calib.clone()))?
                    .as_u64()
                    .ok_or_else(|| EvalError::NonInteger(calib.clone()))?;
                Ok((lo.min(hi), lo.max(hi)))
            }
            Expr::CeilDiv { ceil_div: (num, den) } => {
                let (d_lo, d_hi) = den.eval_interval(env)?;
                if d_lo == 0 {
                    return Err(EvalError::DivByZero);
                }
                let (n_lo, n_hi) = num.eval_interval(env)?;
                let lo = if n_lo == 0 { 0 } else { (n_lo - 1) / d_hi + 1 };
                let hi = if n_hi == 0 { 0 } else { (n_hi - 1) / d_lo + 1 };
                Ok((lo, hi))
            }
            Expr::Mul { mul: (a, b) } => {
                let (a_lo, a_hi) = a.eval_interval(env)?;
                let (b_lo, b_hi) = b.eval_interval(env)?;
                let lo = a_lo.checked_mul(b_lo).ok_or(EvalError::Overflow)?;
                let hi = a_hi.checked_mul(b_hi).ok_or(EvalError::Overflow)?;
                Ok((lo, hi))
            }
            Expr::Add { add: (a, b) } => {
                let (a_lo, a_hi) = a.eval_interval(env)?;
                let (b_lo, b_hi) = b.eval_interval(env)?;
                let lo = a_lo.checked_add(b_lo).ok_or(EvalError::Overflow)?;
                let hi = a_hi.checked_add(b_hi).ok_or(EvalError::Overflow)?;
                Ok((lo, hi))
            }
            Expr::Window { window: (val, start, len) } => {
                let (x_lo, x_hi) = val.eval_interval(env)?;
                let (s_lo, s_hi) = start.eval_interval(env)?;
                let (l_lo, l_hi) = len.eval_interval(env)?;
                let lo = x_lo.saturating_sub(s_hi).min(l_lo);
                let hi = x_hi.saturating_sub(s_lo).min(l_hi);
                Ok((lo, hi))
            }
        }
    }

    /// Collects all bare identifier names (`Ident`) referenced in this expression.
    pub fn referenced_idents<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Expr::Int(_) | Expr::Constant { .. } | Expr::Var { .. } | Expr::Calib { .. } => {}
            Expr::Ident(name) => out.push(name),
            Expr::CeilDiv { ceil_div: (a, b) } | Expr::Mul { mul: (a, b) } | Expr::Add { add: (a, b) } => {
                a.referenced_idents(out);
                b.referenced_idents(out);
            }
            Expr::Window { window: (a, b, c) } => {
                a.referenced_idents(out);
                b.referenced_idents(out);
                c.referenced_idents(out);
            }
        }
    }

    /// Collects all explicit `{"var": ...}` references in this expression.
    pub fn referenced_explicit_vars<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Expr::Var { var } => out.push(var),
            Expr::Int(_) | Expr::Ident(_) | Expr::Constant { .. } | Expr::Calib { .. } => {}
            Expr::CeilDiv { ceil_div: (a, b) } | Expr::Mul { mul: (a, b) } | Expr::Add { add: (a, b) } => {
                a.referenced_explicit_vars(out);
                b.referenced_explicit_vars(out);
            }
            Expr::Window { window: (a, b, c) } => {
                a.referenced_explicit_vars(out);
                b.referenced_explicit_vars(out);
                c.referenced_explicit_vars(out);
            }
        }
    }

    /// Collects all explicit `{"constant": ...}` references in this expression.
    pub fn referenced_explicit_constants<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Expr::Constant { constant } => out.push(constant),
            Expr::Int(_) | Expr::Ident(_) | Expr::Var { .. } | Expr::Calib { .. } => {}
            Expr::CeilDiv { ceil_div: (a, b) } | Expr::Mul { mul: (a, b) } | Expr::Add { add: (a, b) } => {
                a.referenced_explicit_constants(out);
                b.referenced_explicit_constants(out);
            }
            Expr::Window { window: (a, b, c) } => {
                a.referenced_explicit_constants(out);
                b.referenced_explicit_constants(out);
                c.referenced_explicit_constants(out);
            }
        }
    }

    /// Collects all `{"calib": ...}` references in this expression.
    pub fn referenced_calibs<'a>(&'a self, out: &mut Vec<&'a str>) {
        match self {
            Expr::Calib { calib } => out.push(calib),
            Expr::Int(_) | Expr::Ident(_) | Expr::Constant { .. } | Expr::Var { .. } => {}
            Expr::CeilDiv { ceil_div: (a, b) } | Expr::Mul { mul: (a, b) } | Expr::Add { add: (a, b) } => {
                a.referenced_calibs(out);
                b.referenced_calibs(out);
            }
            Expr::Window { window: (a, b, c) } => {
                a.referenced_calibs(out);
                b.referenced_calibs(out);
                c.referenced_calibs(out);
            }
        }
    }
}

impl Dim {
    /// Evaluates this shape dimension to a `u64`.
    pub fn eval(&self, env: &EvalEnv<'_>) -> Result<u64, EvalError> {
        match self {
            Dim::Const(v) => Ok(*v),
            Dim::Ident(name) => resolve_ident(name, env),
            Dim::Calib { calib } => env
                .calib
                .get(calib)
                .ok_or_else(|| EvalError::UnknownCalib(calib.clone()))?
                .as_u64()
                .ok_or_else(|| EvalError::NonInteger(calib.clone())),
        }
    }

    /// Evaluates a sound `[lo, hi]` interval enclosure for this shape dimension.
    pub fn eval_interval(&self, env: &IntervalEnv<'_>) -> Result<(u64, u64), EvalError> {
        match self {
            Dim::Const(v) => Ok((*v, *v)),
            Dim::Ident(name) => resolve_ident_interval(name, env),
            Dim::Calib { calib } => {
                let lo = env
                    .calib_min
                    .get(calib)
                    .ok_or_else(|| EvalError::UnknownCalib(calib.clone()))?
                    .as_u64()
                    .ok_or_else(|| EvalError::NonInteger(calib.clone()))?;
                let hi = env
                    .calib_max
                    .get(calib)
                    .ok_or_else(|| EvalError::UnknownCalib(calib.clone()))?
                    .as_u64()
                    .ok_or_else(|| EvalError::NonInteger(calib.clone()))?;
                Ok((lo.min(hi), lo.max(hi)))
            }
        }
    }
}

fn resolve_ident(name: &str, env: &EvalEnv<'_>) -> Result<u64, EvalError> {
    match (env.constants.get(name), env.vars.get(name)) {
        (Some(_), Some(_)) => Err(EvalError::AmbiguousIdent(name.to_string())),
        (Some(c), None) => c.as_u64().ok_or_else(|| EvalError::NonInteger(name.to_string())),
        (None, Some(&v)) => Ok(v),
        (None, None) => Err(EvalError::UnknownIdent(name.to_string())),
    }
}

fn resolve_ident_interval(name: &str, env: &IntervalEnv<'_>) -> Result<(u64, u64), EvalError> {
    match (env.constants.get(name), env.vars_min.get(name), env.vars_max.get(name)) {
        (Some(_), Some(_), _) | (Some(_), _, Some(_)) => Err(EvalError::AmbiguousIdent(name.to_string())),
        (Some(c), None, None) => {
            let v = c.as_u64().ok_or_else(|| EvalError::NonInteger(name.to_string()))?;
            Ok((v, v))
        }
        (None, Some(&lo), Some(&hi)) => Ok((lo.min(hi), lo.max(hi))),
        _ => Err(EvalError::UnknownIdent(name.to_string())),
    }
}
