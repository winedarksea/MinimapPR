//! Island clock, layout and anchor processing tunables.

use std::collections::BTreeMap;

use crate::layout::filtered_map_anchor::FilteredMapAnchorConfig;
use crate::layout::gps_anchor_fit::AnchorFitConfig;
use crate::layout::robust_layout_refine::LayoutRefineConfig;
use crate::mesh::speaker_geometry::SpeakerGeometryConfig;
use crate::mesh::MeshMilliseconds;
use crate::sync::chirp_waveform::StereoOutputChannel;
use crate::sync::clock_filter::ClockFilterConfig;
use crate::sync::clock_graph::ClockGraphConfig;

/// Island clock, layout and anchor processing.
#[derive(Debug, Clone, PartialEq)]
pub struct IslandSyncConfig {
    pub sound_speed_mps: f64,
    /// Two-way closure needs this chirp SNR in both directions.
    pub hearing_minimum_snr_db: f64,
    /// A hearing edge expires when not re-observed for this long.
    pub hearing_memory_ms: MeshMilliseconds,
    pub range_sigma_m: f64,
    /// Heights are not solved; phones are assumed handheld at this height.
    pub assumed_phone_height_m: f64,
    /// Unknown true phone heights: part of every node σ. Handheld phones sit
    /// within about ±0.2 m of the assumed height, so a uniform spread gives
    /// σ = 0.4/√12 ≈ 0.115 m (the old 0.25 m overstated every node σ and,
    /// with it, the LM covariance).
    pub assumed_phone_height_sigma_m: f64,
    /// Growth of a carried-forward layout position's σ while unranged.
    pub relative_position_growth_mps: f64,
    /// Same, for a phone reported walking (absolute walking speed).
    pub walking_position_growth_mps: f64,
    /// A participant whose closing-chirp rate (its ticks per opener tick
    /// across the round) is further than this from 1 lost or gained samples
    /// inside the round: crystals are ±100 ppm and 10 cm of handling motion
    /// over a 1.4 s round is ~200 ppm, while a stall (≥ 5 ms dropped buffer)
    /// inside a ≤ 2.5 s round is ≥ 2000 ppm. Its intervals are biased, so
    /// its ranges and offsets are left out of that round.
    pub maximum_plausible_round_rate_offset: f64,
    /// Below this the GPS chirality choice is reported as low confidence.
    pub confident_chirality_threshold: f64,
    /// Per-bearing DOA noise once the phone's common heading error cancels
    /// (bearing pairs from one stereo phone or array node, one round).
    pub relative_bearing_noise_std_deg: f64,
    /// Per-model d_ii (speaker-to-own-mic path length, calibrated once per
    /// phone model) table, keyed by the
    /// join descriptor's `platform_name`; unknown models get the default.
    pub self_path_length_by_platform_m: BTreeMap<String, f64>,
    pub default_self_path_length_m: f64,
    /// Per-model speaker position relative to the ranging mic in the phone
    /// body frame (x right, y up the screen, z out of the screen), metres,
    /// for `correct_for_speaker_mic_offsets`. Filled from bench measurements.
    /// Applied live by `speaker_geometry` (corrected or σ-widened).
    pub speaker_offset_body_frame_by_platform_m: BTreeMap<String, [f64; 3]>,
    pub speaker_geometry: SpeakerGeometryConfig,
    /// Per-model stereo channel the chirp plays on, from bench measurements:
    /// the bottom speaker where it ranges cleanly, otherwise a measured
    /// earpiece (which then needs its d_ii and speaker vector above).
    /// Unknown models play on the default channel.
    pub chirp_output_channel_by_platform: BTreeMap<String, StereoOutputChannel>,
    pub default_chirp_output_channel: StereoOutputChannel,
    pub clock_graph: ClockGraphConfig,
    pub clock_filter: ClockFilterConfig,
    pub layout_refine: LayoutRefineConfig,
    pub anchor_fit: AnchorFitConfig,
    /// Per-island anchor filter and still-phone jump holding.
    pub anchor_tracking: FilteredMapAnchorConfig,
    /// A member's GNSS fix expires once the member has reported walking for
    /// this long (capture sample time) without a newer fix. Age alone is
    /// not the test: the app asks for a fix only after a 10 m move
    /// (`FieldLocationConfiguration`), so a still phone legitimately keeps
    /// one fix for the whole session.
    pub gnss_fix_maximum_walking_age_s: f64,
}

impl Default for IslandSyncConfig {
    fn default() -> Self {
        Self {
            sound_speed_mps: 343.0,
            hearing_minimum_snr_db: 10.0,
            hearing_memory_ms: 200_000,
            range_sigma_m: 0.05,
            assumed_phone_height_m: 1.4,
            assumed_phone_height_sigma_m: 0.115,
            relative_position_growth_mps: 0.3,
            maximum_plausible_round_rate_offset: 2e-3,
            walking_position_growth_mps: 1.5,
            confident_chirality_threshold: 0.9,
            // Two of the app's 30 s location intervals: a walking phone with
            // GNSS (≥ 40 m per interval at 1.4 m/s) has delivered a new fix by
            // then, so one that has not lost GNSS, and its fix is ≥ 80 m off.
            gnss_fix_maximum_walking_age_s: 60.0,
            relative_bearing_noise_std_deg: 8.0,
            // Run A1 / 2026-11-26 round two (bottoms facing on pads, 1.00 and
            // 1.80 m tape, per-emission channel cycle). Pixel 10 Pro XL: Left
            // is the bottom speaker; it is heard as one clean arrival in every
            // pose and its self pick needs no precursor rejection, so it keeps
            // the 2 cm default d_ii and has no speaker vector. Its earpiece
            // (Right) is unusable: the self pick moves 8–26 cm between runs.
            // Pixel 7a: Right is the earpiece (by ear 2026-11-25 and 11-26);
            // its bottom speaker (Left) reaches another phone 14 dB weaker
            // with a second copy ~23 samples later and ranged 0.93–1.04 m
            // between identical runs. The earpiece is heard cleanly. Since
            // self picks take the strongest peak (first_arrival.rs), d_ii
            // only enters the range equation, so it is an effective value:
            // with the speaker 0.145 m up the body (earpiece slot to bottom
            // mic, estimated from the 152 mm body), 0.095 m makes bottoms-facing
            // 12–18 kHz runs read tape + v/2 exactly (two placements,
            // 1.0 and 1.8 m, within 0.2 mm), i.e. what is left is the
            // orientation-dependent speaker term, which the live solve corrects
            // or carries as σ (speaker_geometry.rs). It is shorter than the
            // straight earpiece-to-mic line, so it absorbs a pick-timing
            // constant too. Not split by orientation: reversing the 7a
            // shadows its own mic and the picks fail.
            // Pixel 3a and SM-A037F: 2026-11-27 live three-phone session,
            // bottoms toward the centre of a 0.50 m triangle (USB port to USB
            // port), 22.8 °C, 36 rounds. With the 2 cm default the 3a–A03s
            // pair (both bottom speakers, no speaker term) read 0.404 m and
            // both pairs with the 7a read 5–7 cm short too. Solving the
            // three pair sums cancels the 7a's own term, giving these
            // effective values (±~1.5 cm from the tape and the 7a pairs'
            // 2–3 cm jitter). The A03s value matches the sync-spike
            // analyser's precursor-based suggestion (0.154–0.162 m): its
            // strongest self peak trails a weaker first arrival.
            self_path_length_by_platform_m: BTreeMap::from([
                ("pixel_7a".to_string(), 0.095),
                ("pixel_3a".to_string(), 0.074),
                ("sm-a037f".to_string(), 0.158),
            ]),
            default_self_path_length_m: 0.02,
            speaker_offset_body_frame_by_platform_m: BTreeMap::from([("pixel_7a".to_string(), [0.0, 0.145, 0.0])]),
            speaker_geometry: SpeakerGeometryConfig::default(),
            chirp_output_channel_by_platform: BTreeMap::from([
                ("pixel_7a".to_string(), StereoOutputChannel::Right),
                ("pixel_10_pro_xl".to_string(), StereoOutputChannel::Left),
                // Pixel 3a: Right is the bottom speaker (2026-11-27 channel
                // cycle: 88 mm nearer its own mic than Left, ~10 dB louder at
                // the other phone). Same as the default; listed so it is known.
                ("pixel_3a".to_string(), StereoOutputChannel::Right),
            ]),
            default_chirp_output_channel: StereoOutputChannel::Right,
            clock_graph: ClockGraphConfig::default(),
            clock_filter: ClockFilterConfig::default(),
            layout_refine: LayoutRefineConfig::default(),
            anchor_fit: AnchorFitConfig::default(),
            anchor_tracking: FilteredMapAnchorConfig::default(),
        }
    }
}
