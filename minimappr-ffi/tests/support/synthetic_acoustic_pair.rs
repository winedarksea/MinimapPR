//! A two-phone acoustic and network world for `FieldMeshDevice` tests.
//!
//! True time is shared; each phone has its own monotonic-clock epoch (local
//! = true + offset, so the two clocks share no origin, as on real phones)
//! and its own audio crystal (capture rate 48 kHz · (1 + ppm)). Chirps the
//! devices ask to play are rendered into both capture streams at the right
//! fractional sample: the self path d_ii for the emitter, the separation
//! for the other phone. The network delivers envelopes with a base delay
//! and occasional asymmetric power-save spikes.

use std::collections::VecDeque;

use minimappr_core::sync::chirp_waveform::{generate_up_down_chirp, ChirpBand, SweepLaw};
use minimappr_ffi::mesh_device::{FieldDeviceAction, FieldDeviceNotice, FieldMeshDevice};
use minimappr_ffi::mesh_device_classification::{FieldClassificationWindow, FieldSpeciesScore};
use minimappr_ffi::stage1_detector::FieldStage1Event;

pub const NOMINAL_RATE_HZ: f64 = 48_000.0;
pub const OVERSAMPLING: f64 = 16.0;
const NS_PER_S: f64 = 1e9;

pub struct PhoneWorld {
    pub device: FieldMeshDevice,
    pub monotonic_offset_ns: i64,
    pub capture_start_true_s: f64,
    pub audio_rate_ppm: f64,
    pub next_sample_index: u64,
    /// Emission ids this phone must report as not played.
    pub skip_emission_ids: Vec<u64>,
    pub skipped_emissions: u64,
    /// Every Stage-1 event the device returned (classification windows included).
    pub stage1_events: Vec<FieldStage1Event>,
    /// Fake classifier: on-duty windows are fetched and reported with this.
    pub fake_classification: Option<FieldSpeciesScore>,
    /// A second detection for the same window, as the shell sends a species unlikely here.
    pub fake_apart_classification: Option<FieldSpeciesScore>,
    pub classified_window_sample_counts: Vec<usize>,
    /// Every user notice the device raised, in order.
    pub notices: Vec<FieldDeviceNotice>,
}

/// A bird call: notes of a 2.5 → 4.5 kHz sweep at a point in the phones'
/// plane (phone 0 at the origin, phone 1 at (distance, 0)).
#[derive(Debug, Clone, Copy)]
pub struct BirdCall {
    pub true_start_s: f64,
    pub position_m: [f64; 2],
    pub amplitude: f32,
}

const BIRD_NOTE_COUNT: usize = 4;
const BIRD_NOTE_SPACING_S: f64 = 0.25;
const BIRD_NOTE_DURATION_S: f64 = 0.12;
const BIRD_CALL_DURATION_S: f64 = (BIRD_NOTE_COUNT - 1) as f64 * BIRD_NOTE_SPACING_S + BIRD_NOTE_DURATION_S;
const BIRD_SWEEP_LOW_HZ: f64 = 2_500.0;
const BIRD_SWEEP_HIGH_HZ: f64 = 4_500.0;

fn bird_call_sample(offset_s: f64) -> f32 {
    let note = (offset_s / BIRD_NOTE_SPACING_S).floor();
    if note < 0.0 || note as usize >= BIRD_NOTE_COUNT {
        return 0.0;
    }
    let t = offset_s - note * BIRD_NOTE_SPACING_S;
    if t >= BIRD_NOTE_DURATION_S {
        return 0.0;
    }
    let sweep_rate = (BIRD_SWEEP_HIGH_HZ - BIRD_SWEEP_LOW_HZ) / BIRD_NOTE_DURATION_S;
    let phase = std::f64::consts::TAU * (BIRD_SWEEP_LOW_HZ * t + 0.5 * sweep_rate * t * t);
    let envelope = (std::f64::consts::PI * t / BIRD_NOTE_DURATION_S).sin().powi(2);
    (envelope * phase.sin()) as f32
}

pub struct Emission {
    pub emitter: usize,
    pub true_start_s: f64,
}

pub struct PairWorld {
    pub phones: Vec<PhoneWorld>,
    pub distance_m: f64,
    pub self_path_m: f64,
    pub sound_speed_mps: f64,
    pub true_now_ns: i64,
    pub emissions: Vec<Emission>,
    pub network: VecDeque<(i64, usize, Vec<u8>)>,
    pub playback_error_ns: i64,
    pub bird_calls: Vec<BirdCall>,
    fine_template: Vec<f32>,
    noise_state: u64,
    message_count: u64,
}

impl PhoneWorld {
    pub fn local_ns(&self, true_ns: i64) -> i64 {
        true_ns + self.monotonic_offset_ns
    }

    pub fn capture_rate_hz(&self) -> f64 {
        NOMINAL_RATE_HZ * (1.0 + self.audio_rate_ppm * 1e-6)
    }

    /// Audio-clock seconds (sample index / nominal rate) at a true time.
    pub fn audio_seconds_at(&self, true_s: f64) -> f64 {
        (true_s - self.capture_start_true_s) * self.capture_rate_hz() / NOMINAL_RATE_HZ
    }

    pub fn true_s_at_audio_seconds(&self, audio_s: f64) -> f64 {
        self.capture_start_true_s + audio_s * NOMINAL_RATE_HZ / self.capture_rate_hz()
    }
}

impl PairWorld {
    pub fn new(phones: Vec<PhoneWorld>, distance_m: f64, self_path_m: f64, sound_speed_mps: f64, band: ChirpBand, duration_s: f64) -> Self {
        let fine_template = generate_up_down_chirp(band, duration_s, SweepLaw::HyperbolicFm, NOMINAL_RATE_HZ * OVERSAMPLING).samples;
        Self {
            phones,
            distance_m,
            self_path_m,
            sound_speed_mps,
            true_now_ns: 0,
            emissions: Vec::new(),
            network: VecDeque::new(),
            playback_error_ns: 1_500_000,
            bird_calls: Vec::new(),
            fine_template,
            noise_state: 0x2545_F491_4F6C_DD1D,
            message_count: 0,
        }
    }

    /// Reseed the background noise (xorshift; zero would stick at zero).
    pub fn set_noise_seed(&mut self, seed: u64) {
        self.noise_state = seed.max(1);
    }

    fn noise(&mut self) -> f32 {
        self.noise_state ^= self.noise_state << 13;
        self.noise_state ^= self.noise_state >> 7;
        self.noise_state ^= self.noise_state << 17;
        ((self.noise_state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.002
    }

    /// One-way delay: 3 ms, with an asymmetric 120 ms spike every 7th message.
    fn network_delay_ns(&mut self) -> i64 {
        self.message_count += 1;
        let spike = if self.message_count % 7 == 0 { 120_000_000 } else { 0 };
        3_000_000 + spike + (self.message_count % 3) as i64 * 400_000
    }

    pub fn handle_actions(&mut self, phone: usize, actions: Vec<FieldDeviceAction>) {
        for action in actions {
            match action {
                FieldDeviceAction::SendEnvelope { envelope, .. } => {
                    let delay = self.network_delay_ns();
                    self.network.push_back((self.true_now_ns + delay, 1 - phone, envelope));
                }
                FieldDeviceAction::EmitChirp { emission_id, emit_at_local_ns, .. } => {
                    let world = &mut self.phones[phone];
                    if world.skip_emission_ids.contains(&emission_id) {
                        world.skipped_emissions += 1;
                        world.device.report_chirp_emission_outcome(emission_id, false, emit_at_local_ns);
                        continue;
                    }
                    world.device.report_chirp_emission_outcome(emission_id, true, emit_at_local_ns);
                    let true_start_ns = emit_at_local_ns - world.monotonic_offset_ns + self.playback_error_ns;
                    self.emissions.push(Emission { emitter: phone, true_start_s: true_start_ns as f64 / NS_PER_S });
                }
                FieldDeviceAction::UserNotice { notice } => self.phones[phone].notices.push(notice),
                FieldDeviceAction::HostRoleChanged { .. } | FieldDeviceAction::RescoreSourceWindow { .. } => {}
            }
        }
    }

    fn render_sample(&self, phone: usize, true_s: f64) -> f32 {
        let template_s = self.fine_template.len() as f64 / (NOMINAL_RATE_HZ * OVERSAMPLING);
        let mut value = 0.0f32;
        for emission in &self.emissions {
            let (path, amplitude) = if emission.emitter == phone { (self.self_path_m, 0.4) } else { (self.distance_m, 0.08) };
            let offset_s = true_s - emission.true_start_s - path / self.sound_speed_mps;
            if offset_s < 0.0 || offset_s >= template_s {
                continue;
            }
            let fine_index = (offset_s * NOMINAL_RATE_HZ * OVERSAMPLING).round() as usize;
            value += amplitude * self.fine_template[fine_index.min(self.fine_template.len() - 1)];
        }
        let phone_position = [if phone == 0 { 0.0 } else { self.distance_m }, 0.0];
        for call in &self.bird_calls {
            let range_m = (call.position_m[0] - phone_position[0]).hypot(call.position_m[1] - phone_position[1]);
            value += call.amplitude * bird_call_sample(true_s - call.true_start_s - range_m / self.sound_speed_mps);
        }
        value
    }

    fn window_holds_bird_call(&self, phone: usize, first_device_sample_index: u64, sample_count: u32) -> bool {
        let world = &self.phones[phone];
        let start_s = world.capture_start_true_s + first_device_sample_index as f64 / world.capture_rate_hz();
        let end_s = start_s + f64::from(sample_count) / world.capture_rate_hz();
        let phone_position = [if phone == 0 { 0.0 } else { self.distance_m }, 0.0];
        self.bird_calls.iter().any(|call| {
            let arrival_s = call.true_start_s + (call.position_m[0] - phone_position[0]).hypot(call.position_m[1] - phone_position[1]) / self.sound_speed_mps;
            // The whole call, as BirdNET needs to score it: a window that only
            // clips a call's first note (a chirp round's trigger window just
            // before the call) scores nothing.
            arrival_s >= start_s && arrival_s + BIRD_CALL_DURATION_S <= end_s
        })
    }

    /// The fake classifier: fetch each on-duty window and report it.
    fn classify_windows(&mut self, phone: usize, events: &[FieldStage1Event]) {
        let local_now_ns = self.phones[phone].local_ns(self.true_now_ns);
        for event in events {
            let FieldStage1Event::ClassificationWindowReady {
                first_device_sample_index,
                sample_count,
                stage1_contrast_db,
                active_band_low_hz,
                active_band_high_hz,
                on_duty,
                anchor_onset_device_sample_index,
                ref onset_device_sample_indices,
                ..
            } = *event
            else {
                continue;
            };
            // Truth-graded like BirdNET: only windows holding a bird call
            // score (a chirp round's trigger window scores nothing).
            if !self.window_holds_bird_call(phone, first_device_sample_index, sample_count) {
                continue;
            }
            let world = &mut self.phones[phone];
            let reports: Vec<FieldSpeciesScore> = [world.fake_classification, world.fake_apart_classification].into_iter().flatten().filter(|_| on_duty).collect();
            if reports.is_empty() {
                continue;
            }
            let pcm = world.device.classification_window_pcm(first_device_sample_index, sample_count).expect("window buffered");
            world.classified_window_sample_counts.push(pcm.len());
            // The shell echoes the announced window back unchanged (v5 onsets included).
            let window = FieldClassificationWindow {
                first_device_sample_index,
                sample_count,
                stage1_contrast_db,
                active_band_low_hz,
                active_band_high_hz,
                anchor_onset_device_sample_index,
                onset_device_sample_indices: onset_device_sample_indices.clone(),
            };
            for score in reports {
                if let Ok(actions) = self.phones[phone].device.report_classification(local_now_ns, window.clone(), vec![score], 3) {
                    self.handle_actions(phone, actions);
                }
            }
        }
    }

    /// Capture audio up to the current true time and report anchors.
    pub fn capture(&mut self) {
        let true_now_s = self.true_now_ns as f64 / NS_PER_S;
        for phone in 0..self.phones.len() {
            let (capture_start_s, rate_hz, first) = {
                let world = &self.phones[phone];
                (world.capture_start_true_s, world.capture_rate_hz(), world.next_sample_index)
            };
            if true_now_s < capture_start_s {
                continue;
            }
            let end_index = ((true_now_s - capture_start_s) * rate_hz) as u64;
            if end_index <= first {
                continue;
            }
            let mut block = Vec::with_capacity((end_index - first) as usize);
            for index in first..end_index {
                let true_s = capture_start_s + index as f64 / rate_hz;
                let sample = self.render_sample(phone, true_s) + self.noise();
                block.push((sample.clamp(-1.0, 1.0) * i16::MAX as f32) as i16);
            }
            let bytes: Vec<u8> = block.iter().flat_map(|s| s.to_le_bytes()).collect();
            let world = &mut self.phones[phone];
            let events = world.device.push_capture_block(first, bytes).expect("capture block");
            world.next_sample_index = end_index;
            let anchor_true_s = world.capture_start_true_s + end_index as f64 / world.capture_rate_hz();
            let anchor_local_ns = (anchor_true_s * NS_PER_S) as i64 + world.monotonic_offset_ns;
            world.device.report_capture_timestamp(end_index, anchor_local_ns);
            world.stage1_events.extend(events.iter().cloned());
            self.classify_windows(phone, &events);
        }
    }

    pub fn deliver_due(&mut self) {
        let mut remaining = VecDeque::new();
        let due: Vec<(i64, usize, Vec<u8>)> = self.network.drain(..).collect();
        for (deliver_at, to, envelope) in due {
            if deliver_at > self.true_now_ns {
                remaining.push_back((deliver_at, to, envelope));
                continue;
            }
            let local = self.phones[to].local_ns(self.true_now_ns);
            let actions = self.phones[to].device.receive_envelope(local, envelope).expect("envelope");
            self.handle_actions(to, actions);
        }
        self.network.extend(remaining);
    }

    pub fn tick_all(&mut self) {
        for phone in 0..self.phones.len() {
            let local = self.phones[phone].local_ns(self.true_now_ns);
            let actions = self.phones[phone].device.tick(local);
            self.handle_actions(phone, actions);
        }
    }

    /// Advance true time in `step_ns` steps up to `until_ns`.
    pub fn run_until(&mut self, until_ns: i64, step_ns: i64) {
        while self.true_now_ns < until_ns {
            self.true_now_ns += step_ns;
            self.capture();
            self.deliver_due();
            self.tick_all();
        }
    }

    /// True θ = local_node − local_reference (audio seconds) at the
    /// reference node's audio time `reference_audio_s`.
    pub fn true_offset_s(&self, node_phone: usize, reference_phone: usize, reference_audio_s: f64) -> f64 {
        let true_s = self.phones[reference_phone].true_s_at_audio_seconds(reference_audio_s);
        self.phones[node_phone].audio_seconds_at(true_s) - reference_audio_s
    }
}
