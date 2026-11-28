//! Picks every chirp on both phones and pairs them into rounds
//! (A_k, B_j, A_{k+1}), where B_j is the chirp A heard between its own k-th
//! and (k+1)-th chirp.
//!
//! Self picks: each emission's predicted capture sample (emission
//! `target_ns` through the capture timestamp anchor) ± a few tens of ms.
//! Remote picks: the first few matches use a wide window around the
//! emitter's self pick mapped across phones by wall clock (or "both
//! captures started together" without it), a quarter period wide so the
//! listener's own chirps (half a period away) stay out. When those matches
//! do not agree (phone wall clocks a second apart), a half-period search
//! with the listener's own chirps masked votes for the offset instead. The
//! agreed offset then narrows every later window. The two
//! directions get separate medians: their flight times add with opposite
//! signs, ~117 ms apart at 20 m.

use minimappr_core::sync::first_arrival::ArrivalContext;
use minimappr_core::sync::two_way_ranging::{PairArrivalTimes, SelfPathLengths};

use crate::analysis_config::AnalysisConfig;
use crate::arrival_scan::{ArrivalScanner, ScannedArrival};
use crate::bundle_loader::{EmissionRecord, PhoneBundle};

const MILLISECONDS_PER_SECOND: f64 = 1_000.0;
/// Blind self alignment: emissions within this of a blind pick count as matched.
const BLIND_ALIGNMENT_TOLERANCE_S: f64 = 0.005;

#[derive(Debug, Clone, PartialEq)]
pub struct SelfPick {
    pub emission_index: u64,
    pub output_frame_index: u64,
    pub emission_t_ns: i64,
    pub predicted_sample: Option<f64>,
    /// Stereo channel this emission played on (`left`/`right`/`both`).
    pub channel: Option<String>,
    pub arrival: Option<ScannedArrival>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhonePicks {
    pub self_picks: Vec<SelfPick>,
    /// Same order as the *other* phone's `self_picks`.
    pub remote_picks: Vec<Option<ScannedArrival>>,
    pub blind_scanned: bool,
    /// Median remote − mapped emitter-self sample offset used for refinement.
    pub remote_offset_samples: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PairedRound {
    pub a_emission_index: u64,
    pub b_emission_index: u64,
    pub times: PairArrivalTimes,
    /// A's next chirp on the same channel as heard by A and by B
    /// (double-sided ranging). Same channel: a different speaker would move
    /// both repeat picks by different path changes and bias the rate.
    pub repeat: Option<(f64, f64)>,
    /// Channels of A's and B's emissions in this round.
    pub channels: [Option<String>; 2],
    /// d_ii for those channels; set by the run analysis before ranging.
    pub self_paths: SelfPathLengths,
    /// World-frame speaker offsets for those channels, when the manifest
    /// gives them; set by the run analysis before ranging.
    pub speaker_offsets_world_m: Option<[[f64; 3]; 2]>,
    pub snr_db: [f64; 4],
    /// A's audio time of the round (its first self pick), seconds.
    pub a_time_s: f64,
    /// Continuous capture stretch the round lies in (breaks on A and B
    /// before it); θ steps between stretches. Set by `continuous_rounds`.
    pub capture_segment: usize,
}

fn median(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(values[values.len() / 2])
}

/// Self picks on one phone; `self_path_for_channel` gives each emission's
/// d_ii (the earpiece and bottom speaker differ by ~14 cm on a Pixel 10).
pub fn pick_self_arrivals(
    bundle: &PhoneBundle,
    scanner: &ArrivalScanner,
    self_path_for_channel: impl Fn(Option<&str>) -> f64,
    config: &AnalysisConfig,
) -> (Vec<SelfPick>, bool) {
    let fs = config.sample_rate_hz;
    let emissions: Vec<EmissionRecord> = bundle.emissions().into_iter().filter(|e| e.played).collect();
    let predicted: Vec<Option<f64>> = emissions
        .iter()
        .map(|emission| Some(bundle.capture_timeline.as_ref()?.frame_at_ns(emission.target_ns? as f64)))
        .collect();
    let have_predictions = predicted.iter().any(Option::is_some);
    let blind_offset = if have_predictions { None } else { blind_output_to_capture_offset(bundle, scanner, &emissions, config) };
    let picks = emissions
        .into_iter()
        .zip(predicted)
        .map(|(emission, predicted_sample)| {
            let predicted_sample = predicted_sample.or_else(|| blind_offset.map(|offset| emission.output_frame_index as f64 + offset));
            let context = ArrivalContext::SelfRecording { self_path_length_m: Some(self_path_for_channel(emission.channel.as_deref())) };
            let arrival = predicted_sample
                .and_then(|centre| scanner.detect_near(&bundle.audio.samples, centre, config.self_search_half_window_s * fs, context));
            SelfPick {
                emission_index: emission.emission_index,
                output_frame_index: emission.output_frame_index,
                emission_t_ns: emission.t_ns,
                predicted_sample,
                channel: emission.channel,
                arrival,
            }
        })
        .collect();
    (picks, !have_predictions)
}

/// No timestamps: find the capture − output frame offset that lines the
/// emission schedule up with the most blind picks.
fn blind_output_to_capture_offset(
    bundle: &PhoneBundle,
    scanner: &ArrivalScanner,
    emissions: &[EmissionRecord],
    config: &AnalysisConfig,
) -> Option<f64> {
    let fs = config.sample_rate_hz;
    let period_samples = bundle.session.schedule.period_ms as f64 / MILLISECONDS_PER_SECOND * fs;
    let blind = scanner.blind_scan(
        &bundle.audio.samples,
        (config.blind_scan_chunk_s * fs) as usize,
        config.blind_scan_minimum_snr_db,
        (0.25 * period_samples).max(scanner.waveform_length() as f64) as usize,
    );
    let tolerance = BLIND_ALIGNMENT_TOLERANCE_S * fs;
    let first_output = emissions.first()?.output_frame_index as f64;
    blind
        .iter()
        .map(|pick| pick.sample_index - first_output)
        .max_by_key(|offset| {
            emissions
                .iter()
                .filter(|e| blind.iter().any(|pick| (pick.sample_index - (e.output_frame_index as f64 + offset)).abs() < tolerance))
                .count()
        })
}

/// Emitter capture sample → listener capture sample through both phones'
/// wall clocks (NTP-level), or identity when either lacks them.
pub fn cross_phone_sample_mapper(emitter: &PhoneBundle, listener: &PhoneBundle) -> impl Fn(f64) -> f64 {
    let wall_clocks = emitter.wall_clock_mapping().zip(listener.wall_clock_mapping());
    move |emitter_sample: f64| match &wall_clocks {
        Some((from, to)) => to.frame_at_wall_ns(from.wall_ns_at_frame(emitter_sample)),
        None => emitter_sample,
    }
}

/// Remote picks on `listener` of `emitter`'s chirps.
pub fn pick_remote_arrivals(
    listener: &PhoneBundle,
    emitter: &PhoneBundle,
    listener_self_picks: &[SelfPick],
    emitter_self_picks: &[SelfPick],
    scanner: &ArrivalScanner,
    config: &AnalysisConfig,
) -> (Vec<Option<ScannedArrival>>, Option<f64>) {
    let fs = config.sample_rate_hz;
    let period_s = emitter.session.schedule.period_ms.max(1) as f64 / MILLISECONDS_PER_SECOND;
    let wall_clocks = emitter.wall_clock_mapping().zip(listener.wall_clock_mapping());
    let map_across = cross_phone_sample_mapper(emitter, listener);
    // A narrow window around the wall-clock mapping keeps the listener's own
    // (much louder) chirps out; without wall clocks the start skew is
    // unknown and only a quarter period is safe.
    let wide_half_window = if wall_clocks.is_some() { config.wall_clock_match_half_window_s } else { 0.25 * period_s } * fs;
    let flight_allowance = config.maximum_flight_s * fs;
    let audio = &listener.audio.samples;
    let emitter_arrivals: Vec<ScannedArrival> = emitter_self_picks.iter().filter_map(|p| p.arrival).collect();
    // Offsets are taken against the mapped sample, not the raw one: the
    // mapping goes through each phone's segmented capture timeline, so a
    // silent drop on either phone (which moves the raw cross-phone sample
    // offset by the whole drop) leaves the mapped offset unchanged.
    let narrow_offsets: Vec<f64> = emitter_arrivals
        .iter()
        .take(config.coarse_match_count)
        .filter_map(|pick| {
            let mapped = map_across(pick.sample_index);
            let centre = mapped + 0.5 * flight_allowance;
            scanner
                .detect_near(audio, centre, wide_half_window + 0.5 * flight_allowance, ArrivalContext::RemoteEmitter)
                .map(|remote| remote.sample_index - mapped)
        })
        .collect();
    let cluster_tolerance = config.coarse_offset_cluster_tolerance_s * fs;
    let offset = largest_agreeing_cluster(&narrow_offsets, cluster_tolerance, config.minimum_agreeing_coarse_matches).or_else(|| {
        let own_chirps: Vec<f64> = listener_self_picks.iter().filter_map(|p| p.arrival.map(|a| a.sample_index)).collect();
        let masked_offsets: Vec<f64> = emitter_arrivals
            .iter()
            .take(config.coarse_match_count)
            .filter_map(|pick| {
                let mapped = map_across(pick.sample_index);
                strongest_outside_own_chirps(scanner, audio, mapped, 0.5 * period_s * fs, &own_chirps, flight_allowance + scanner.waveform_length() as f64)
                    .map(|remote| remote.sample_index - mapped)
            })
            .collect();
        largest_agreeing_cluster(&masked_offsets, cluster_tolerance, config.minimum_agreeing_coarse_matches)
    });
    let picks = emitter_self_picks
        .iter()
        .map(|pick| {
            let (Some(arrival), Some(offset)) = (pick.arrival, offset) else { return None };
            scanner.detect_near(audio, map_across(arrival.sample_index) + offset, config.remote_refined_half_window_s * fs, ArrivalContext::RemoteEmitter)
        })
        .collect();
    (picks, offset)
}

/// Median of the largest group of offsets lying within `tolerance` of each
/// other, when that group has at least `minimum_members`. A wall-clock
/// window that missed the real chirps returns scattered noise picks, which
/// never agree; real remote picks agree to a few samples.
fn largest_agreeing_cluster(offsets: &[f64], tolerance: f64, minimum_members: usize) -> Option<f64> {
    let mut best: Vec<f64> = Vec::new();
    for &anchor in offsets {
        let members: Vec<f64> = offsets.iter().copied().filter(|offset| (offset - anchor).abs() <= tolerance).collect();
        if members.len() > best.len() {
            best = members;
        }
    }
    if best.len() < minimum_members.max(1) {
        return None;
    }
    median(&mut best)
}

/// Strongest remote-context arrival within `centre ± half_window`, skipping
/// `guard` samples around each of the listener's own chirps (the remote
/// schedule sits half a period from them, so a half-period window would
/// otherwise always lock onto the louder own chirp).
fn strongest_outside_own_chirps(
    scanner: &ArrivalScanner,
    audio: &[f32],
    centre: f64,
    half_window: f64,
    own_chirps: &[f64],
    guard: f64,
) -> Option<ScannedArrival> {
    let (window_start, window_end) = ((centre - half_window).max(0.0), centre + half_window);
    let mut blocked: Vec<(f64, f64)> = own_chirps
        .iter()
        .filter(|&&own| own + guard > window_start && own - guard < window_end)
        .map(|&own| (own - guard, own + guard))
        .collect();
    blocked.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut free_spans = Vec::new();
    let mut cursor = window_start;
    for (block_start, block_end) in blocked {
        if block_start > cursor {
            free_spans.push((cursor, block_start));
        }
        cursor = cursor.max(block_end);
    }
    if window_end > cursor {
        free_spans.push((cursor, window_end));
    }
    free_spans
        .into_iter()
        .filter(|(start, end)| end - start >= 1.0)
        // A start must leave the whole chirp inside the span, so the own
        // chirp's tail cannot leak into the correlation.
        .filter_map(|(start, end)| {
            let lag_count = (end - start - scanner.waveform_length() as f64).max(1.0) as usize;
            scanner.detect_in_range(audio, start as usize, lag_count, ArrivalContext::RemoteEmitter)
        })
        .max_by(|a, b| a.snr_db.total_cmp(&b.snr_db))
}

/// Rounds (A_k, B_j, A_{k+1}) from both phones' picks.
pub fn pair_rounds(a: &PhonePicks, b: &PhonePicks, sample_rate_hz: f64) -> Vec<PairedRound> {
    let seconds = |sample: f64| sample / sample_rate_hz;
    let mut rounds = Vec::new();
    for k in 0..a.self_picks.len().saturating_sub(1) {
        let (Some(a_k), Some(a_next)) = (a.self_picks[k].arrival, a.self_picks[k + 1].arrival) else { continue };
        let Some(b_hears_a_k) = b.remote_picks.get(k).copied().flatten() else { continue };
        let candidate = a.remote_picks.iter().enumerate().find_map(|(j, heard)| {
            let heard = (*heard)?;
            (heard.sample_index > a_k.sample_index && heard.sample_index < a_next.sample_index).then_some((j, heard))
        });
        let Some((j, a_hears_b)) = candidate else { continue };
        let Some(b_self) = b.self_picks.get(j).and_then(|pick| pick.arrival) else { continue };
        let a_channel = a.self_picks[k].channel.clone();
        let repeat = (k + 1..a.self_picks.len()).find(|&m| a.self_picks[m].channel == a_channel).and_then(|m| {
            let a_repeat = a.self_picks[m].arrival?;
            let b_repeat = b.remote_picks.get(m).copied().flatten()?;
            Some((seconds(a_repeat.sample_index), seconds(b_repeat.sample_index)))
        });
        rounds.push(PairedRound {
            a_emission_index: a.self_picks[k].emission_index,
            b_emission_index: b.self_picks[j].emission_index,
            times: PairArrivalTimes {
                a_hears_a_s: seconds(a_k.sample_index),
                a_hears_b_s: seconds(a_hears_b.sample_index),
                b_hears_a_s: seconds(b_hears_a_k.sample_index),
                b_hears_b_s: seconds(b_self.sample_index),
            },
            repeat,
            snr_db: [a_k.snr_db, a_hears_b.snr_db, b_hears_a_k.snr_db, b_self.snr_db],
            a_time_s: seconds(a_k.sample_index),
            capture_segment: 0,
            channels: [a_channel, b.self_picks[j].channel.clone()],
            self_paths: SelfPathLengths { a_m: 0.0, b_m: 0.0 },
            speaker_offsets_world_m: None,
        });
    }
    rounds
}
