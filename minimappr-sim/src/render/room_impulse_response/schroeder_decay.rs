//! ISO 3382-style reverberation time from an impulse response: Schroeder
//! backward integration, then a least-squares line over a decay range,
//! extrapolated to 60 dB (T20: −5…−25 dB, T30: −5…−35 dB).

const DECAY_RANGE_START_DB: f64 = -5.0;
const T20_RANGE_END_DB: f64 = -25.0;
const T30_RANGE_END_DB: f64 = -35.0;
const EXTRAPOLATION_TARGET_DB: f64 = -60.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReverberationTimeEstimate {
    pub t20_s: f64,
    pub t30_s: f64,
}

/// Energy decay curve in dB re total energy (0 dB at t = 0), per sample.
pub fn schroeder_energy_decay_curve_db(impulse_response: &[f32]) -> Vec<f64> {
    let mut remaining = vec![0.0f64; impulse_response.len()];
    let mut accumulated = 0.0f64;
    for (slot, &value) in remaining.iter_mut().zip(impulse_response).rev() {
        accumulated += (value as f64) * (value as f64);
        *slot = accumulated;
    }
    let total = accumulated;
    remaining
        .iter()
        .map(|&energy| 10.0 * (energy / total).log10())
        .collect()
}

/// Seconds for a 60 dB decay from the line fitted over [start_db, end_db].
fn extrapolated_decay_time_s(
    curve_db: &[f64],
    sample_rate_hz: f64,
    start_db: f64,
    end_db: f64,
) -> Result<f64, String> {
    let first = curve_db.iter().position(|&level| level <= start_db);
    let last = curve_db.iter().position(|&level| level <= end_db);
    let (Some(first), Some(last)) = (first, last) else {
        return Err(format!(
            "decay curve never reaches {end_db} dB: IR too short or too noisy"
        ));
    };
    let points = (first..=last).map(|n| (n as f64 / sample_rate_hz, curve_db[n]));
    let count = (last - first + 1) as f64;
    let (sum_t, sum_l, sum_tt, sum_tl) = points.fold((0.0, 0.0, 0.0, 0.0), |acc, (t, l)| {
        (acc.0 + t, acc.1 + l, acc.2 + t * t, acc.3 + t * l)
    });
    let slope_db_per_s = (count * sum_tl - sum_t * sum_l) / (count * sum_tt - sum_t * sum_t);
    if slope_db_per_s.is_nan() || slope_db_per_s >= 0.0 {
        return Err(format!("decay slope {slope_db_per_s} dB/s is not negative"));
    }
    Ok(EXTRAPOLATION_TARGET_DB / slope_db_per_s)
}

pub fn measure_reverberation_time(
    impulse_response: &[f32],
    sample_rate_hz: f64,
) -> Result<ReverberationTimeEstimate, String> {
    let curve = schroeder_energy_decay_curve_db(impulse_response);
    Ok(ReverberationTimeEstimate {
        t20_s: extrapolated_decay_time_s(
            &curve,
            sample_rate_hz,
            DECAY_RANGE_START_DB,
            T20_RANGE_END_DB,
        )?,
        t30_s: extrapolated_decay_time_s(
            &curve,
            sample_rate_hz,
            DECAY_RANGE_START_DB,
            T30_RANGE_END_DB,
        )?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_exponential_decay_measures_its_rt60() {
        let sample_rate_hz = 8_000.0;
        let rt60_s = 0.7;
        let decay = 3.0 * std::f64::consts::LN_10 / (rt60_s * sample_rate_hz);
        let impulse_response: Vec<f32> = (0..(2.0 * rt60_s * sample_rate_hz) as usize)
            .map(|n| (-(n as f64) * decay).exp() as f32)
            .collect();
        let estimate = measure_reverberation_time(&impulse_response, sample_rate_hz).unwrap();
        // Truncation at 2·RT60 (−120 dB) barely bends the curve.
        assert!((estimate.t20_s - rt60_s).abs() < 1e-3, "{estimate:?}");
        assert!((estimate.t30_s - rt60_s).abs() < 1e-3, "{estimate:?}");
    }

    #[test]
    fn short_response_reports_error() {
        assert!(measure_reverberation_time(&[1.0, 0.5], 8_000.0).is_err());
    }
}
