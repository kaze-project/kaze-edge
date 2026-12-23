//! Portable speculative replay settings shared by the workload compiler and benchmark.
use serde::{Deserialize, Serialize};
use std::str::FromStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpecAcceptance {
    Natural,
    Forced,
    RawVerify,
}

impl SpecAcceptance {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Natural => "natural",
            Self::Forced => "forced",
            Self::RawVerify => "raw_verify",
        }
    }
}

impl FromStr for SpecAcceptance {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "natural" => Ok(Self::Natural),
            "forced" => Ok(Self::Forced),
            "raw_verify" => Ok(Self::RawVerify),
            _ => Err("expected natural, forced or raw_verify".into()),
        }
    }
}

/// Total tokens emitted per round, including the anchor. Bin zero means one token.
#[derive(Debug, Clone, PartialEq)]
pub enum ForcedAcceptance {
    Mean(f64),
    Probabilities(Vec<f64>),
}

impl ForcedAcceptance {
    pub fn new(k: u64, mean: Option<f64>, probabilities: Option<&[f64]>) -> Result<Self, String> {
        if k <= 1 {
            return Err("forced acceptance requires rows = K > 1".into());
        }
        match (mean, probabilities) {
            (Some(m), None) if m.is_finite() && (1.0..=k as f64).contains(&m) => Ok(Self::Mean(m)),
            (Some(_), None) => Err(format!("mean_accept_length must be finite and in [1, {k}]")),
            (None, Some(p)) => {
                if p.len() as u64 != k
                    || p.iter().any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
                    || (p.iter().sum::<f64>() - 1.0).abs() > 1e-6
                {
                    return Err(format!("accept_length_probs requires {k} probabilities in [0, 1] summing to 1"));
                }
                Ok(Self::Probabilities(p.to_vec()))
            }
            _ => Err("forced acceptance needs exactly one of mean_accept_length or accept_length_probs".into()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_ambiguous_or_invalid_calibration() {
        for bad in [0.9, 4.1, f64::NAN, f64::INFINITY] {
            assert!(ForcedAcceptance::new(4, Some(bad), None).is_err());
        }
        for p in [&[0.5][..], &[0.1, 0.8], &[0.5, f64::NAN], &[-1.0, 2.0]] {
            assert!(ForcedAcceptance::new(2, None, Some(p)).is_err());
        }
        assert!(ForcedAcceptance::new(2, Some(1.5), Some(&[0.5, 0.5])).is_err());
        assert!(ForcedAcceptance::new(2, None, None).is_err());
        assert!(ForcedAcceptance::new(2, None, Some(&[0.5, 0.5])).is_ok());
    }
}
