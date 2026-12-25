//! Evaluation only: re-map a pair's GCC-PHAT quality before it becomes a
//! solve weight, to compare weight curves on E8 scenes
//! (`scripts/measure_pair_timing_weights.py`). The app has no such setting.

/// Pair quality -> measurement quality: log-linear between points, constant
/// outside them (the script's `interpolated`).
#[derive(Debug, Clone, PartialEq)]
pub struct PairQualityCurve {
    points: Vec<(f64, f64)>,
}

impl PairQualityCurve {
    /// `"0.5:0.05,1:1"`: ascending qualities, positive finite weights.
    pub fn parse(text: &str) -> Result<Self, String> {
        let points = text
            .split(',')
            .map(|point| {
                let (quality, weight) = point.split_once(':').ok_or_else(|| format!("{point:?} is not quality:weight"))?;
                let number = |value: &str| value.trim().parse::<f64>().map_err(|error| format!("{value:?}: {error}"));
                Ok((number(quality)?, number(weight)?))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let ascending = points.windows(2).all(|pair| pair[0].0 < pair[1].0);
        if !ascending || !points.iter().all(|&(quality, weight)| quality.is_finite() && weight.is_finite() && weight > 0.0) {
            return Err(format!("{text:?}: qualities must ascend and weights be positive"));
        }
        Ok(Self { points })
    }

    pub fn measurement_quality(&self, quality: f64) -> f64 {
        let above = self.points.partition_point(|point| point.0 <= quality);
        if above == 0 {
            return self.points[0].1;
        }
        let (low_quality, low_weight) = self.points[above - 1];
        let Some(&(high_quality, high_weight)) = self.points.get(above) else {
            return low_weight;
        };
        let fraction = (quality - low_quality) / (high_quality - low_quality);
        (low_weight.ln() + fraction * (high_weight.ln() - low_weight.ln())).exp()
    }
}

#[cfg(test)]
mod tests {
    use super::PairQualityCurve;

    #[test]
    fn interpolates_in_log_weight_and_holds_the_ends() {
        let curve = PairQualityCurve::parse("0.5:0.01,0.9:1").unwrap();
        assert_eq!(curve.measurement_quality(0.2), 0.01);
        assert!((curve.measurement_quality(0.7) - 0.1).abs() < 1e-12);
        assert_eq!(curve.measurement_quality(1.0), 1.0);
    }

    #[test]
    fn refuses_unordered_or_non_positive_points() {
        for text in ["0.9:1,0.5:0.1", "0.5:0", "0.5", "x:1", ""] {
            assert!(PairQualityCurve::parse(text).is_err(), "{text}");
        }
    }
}
