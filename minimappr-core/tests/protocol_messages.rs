//! Message enum round trips and forward-compatibility handling.

use minimappr_core::protocol::detection_messages::*;
use minimappr_core::protocol::mesh_messages::*;
use minimappr_core::protocol::session_messages::*;
use minimappr_core::protocol::session_settings_messages::*;
use minimappr_core::protocol::wire_codes::*;
use minimappr_core::protocol::{
    decode_field_message_frame, decode_wire_header, peer_runs_same_protocol_minor, DecodedFrame,
    FieldMessage, FieldMessageDecodeError, WireHeader,
    FIELD_PROTOCOL_MAJOR_VERSION, FIELD_PROTOCOL_MINOR_VERSION, JOIN_REQUEST_MESSAGE_KIND_ID,
    KNOWN_MESSAGE_KIND_IDS,
};

const SESSION: SessionId = SessionId([7; 16]);

fn species() -> Vec<SpeciesScore> {
    vec![
        SpeciesScore {
            label_id: 4_211,
            score: 0.82,
        },
        SpeciesScore {
            label_id: 17,
            score: 0.11,
        },
    ]
}

fn band() -> FrequencyBandHz {
    FrequencyBandHz {
        low_hz: 2_500.0,
        high_hz: 7_800.0,
    }
}

fn detection(local_sequence: u64) -> DetectionEvent {
    DetectionEvent {
        node_id: NodeId(3),
        local_sequence,
        window_first_device_sample_index: 9_876_543_210,
        window_sample_count: 144_000,
        classifier_model_id: 30,
        species_scores: species(),
        stage1_contrast_db: 11.5,
        stage1_active_band: Some(band()),
        anchor_onset_device_sample_index: Some(9_876_567_210),
        onset_device_sample_indices: Some(vec![9_876_567_210, 9_876_590_000]),
        regionally_unlikely_in: None,
    }
}

/// One populated sample of every message kind.
fn one_of_every_message() -> Vec<FieldMessage> {
    let descriptor = NodeDescriptor {
        node_kind: NodeKind::Phone,
        platform_name: "android-16".into(),
        app_version: "0.1.0".into(),
        capture_sample_rate_hz: 48_000,
        microphone_count: 2,
        microphone_positions_body_frame_m: vec![[0.0, 0.07, 0.0], [0.0, -0.07, 0.0]],
        can_classify: true,
        can_host: true,
        can_emit_chirps: true,
        has_pps_clock: false,
    };
    vec![
        FieldMessage::JoinRequest(JoinRequest {
            session_id: SESSION,
            join_token: [9; 16],
            requested_role: SessionRole::Joiner,
            node_descriptor: descriptor.clone(),
            display_name: Some("Marsh phone".into()),
            available_classifier_model_ids: vec![3, 4],
        }),
        FieldMessage::JoinAccepted(JoinAccepted {
            session_id: SESSION,
            assigned_node_id: NodeId(3),
            host_node_id: NodeId(1),
            chirp_slot_index: 2,
            event_log_head_sequence: 41,
        }),
        FieldMessage::JoinCodeKeyExchange(JoinCodeKeyExchange {
            session_id: SESSION,
            joiner_attempt_id: 77,
            flight: KeyExchangeFlight::JoinerSpakeMessage,
            payload: vec![0x41; 33],
        }),
        FieldMessage::ChirpSchedule(ChirpSchedule {
            island_id: 1,
            round_id: 5,
            round_start_host_sample_index: 1_000_000,
            slots: vec![ChirpSlotAssignment {
                emitter_node_id: NodeId(3),
                slot_offset_samples: 4_800,
                chirp_low_hz: 13_000.0,
                chirp_high_hz: 18_000.0,
                chirp_code_id: 2,
            }],
        }),
        FieldMessage::ChirpArrivalReport(ChirpArrivalReport {
            round_id: 5,
            reporting_node_id: NodeId(4),
            own_emission_device_sample_index: Some(55),
            arrivals: vec![ChirpArrival {
                emitter_node_id: NodeId(3),
                arrival_device_sample_index: 1_234_567,
                arrival_fractional_sample: -0.25,
                peak_to_noise_db: 31.0,
            }],
            motion_state: MotionState::Still,
            own_chirp_inaudible: false,
            reporter_attitude: Some(DeviceAttitude {
                body_to_east_north_up_wxyz: [0.5, 0.5, 0.5, 0.5],
                heading_accuracy_rad: Some(0.2),
                heading_is_true_north: false,
            }),
        }),
        FieldMessage::IslandMembership(IslandMembership {
            island_id: 1,
            membership_epoch: 3,
            member_node_ids: vec![NodeId(1), NodeId(3), NodeId(4)],
        }),
        FieldMessage::DetectionEvent(detection(12)),
        FieldMessage::ReadinessQuery(ReadinessQuery {
            query_id: 8,
            target_node_id: NodeId(4),
            centre_device_sample_index: 2_000_000,
            half_window_samples: 36_000,
            band: band(),
        }),
        FieldMessage::ReadinessAnswer(ReadinessAnswer {
            query_id: 8,
            node_id: NodeId(4),
            clock_in_sync: true,
            audio_still_buffered: true,
            speech: WindowContaminationCheck::NotMeasured,
            handling_noise: WindowContaminationCheck::Detected,
            in_band_level_over_floor_db: Some(6.5),
        }),
        FieldMessage::DoaBearing(DoaBearing {
            node_id: NodeId(9),
            centre_device_sample_index: 3,
            azimuth_deg: 271.5,
            elevation_deg: 12.0,
            azimuth_standard_deviation_deg: 4.0,
            band: band(),
        }),
        FieldMessage::ClipRequest(ClipRequest {
            request_id: 100,
            target_node_id: NodeId(4),
            window_first_device_sample_index: 1_999_000,
            window_sample_count: 72_000,
            decimation_filter_id: 1,
            abandon_after_milliseconds: 4_000,
        }),
        FieldMessage::ClipPayload(ClipPayload {
            request_id: 100,
            node_id: NodeId(4),
            clip_container: b"MMCL\x01rest".to_vec(),
            onsets: vec![ClipOnset {
                device_sample_index: 1_999_500,
                positive_flux_db: 9.0,
            }],
            sensor_frames: vec![SensorFrameSample {
                device_sample_index: 1_999_000,
                orientation_quaternion: [1.0, 0.0, 0.0, 0.0],
                linear_acceleration_m_per_s2: [0.0, 0.1, 0.0],
                pressure_hectopascal: Some(1_013.2),
            }],
        }),
        FieldMessage::ClipPayloadChunk(ClipPayloadChunk {
            request_id: 100,
            node_id: NodeId(4),
            chunk_index: 1,
            chunk_count: 3,
            chunk_bytes: vec![1, 2, 3],
        }),
        FieldMessage::LocoOcclusionRequest(LocoOcclusionRequest {
            request_id: 7,
            target_node_id: NodeId(3),
            classifier_model_id: 1,
            window_first_device_sample_index: 9_876_543_210,
            window_sample_count: 144_000,
            masked_spans: vec![DeviceSampleSpan { first_device_sample_index: 9_876_600_000, sample_count: 48_960 }],
        }),
        FieldMessage::LocoRescoredSpecies(LocoRescoredSpecies {
            request_id: 7,
            node_id: NodeId(3),
            outcome: RescoreOutcomeCode::Scored,
            unmasked_scores: species(),
            masked_scores: species(),
            masked_fraction: 0.34,
        }),
        FieldMessage::TapToHearRequest(TapToHearRequest {
            request_id: 5,
            target_node_id: NodeId(3),
            bird_entity_id: 991,
            window_first_device_sample_index: 9_876_543_210,
        }),
        FieldMessage::TapToHearPayload(TapToHearPayload {
            request_id: 5,
            node_id: NodeId(3),
            clip_container: vec![0xFF; 10],
        }),
        FieldMessage::LayoutModel(LayoutModel {
            island_id: 1,
            layout_epoch: 2,
            origin_latitude_deg: 47.6,
            origin_longitude_deg: -122.3,
            origin_altitude_m: 30.0,
            node_positions: vec![NodePositionEstimate {
                node_id: NodeId(3),
                east_north_up_m: [10.0, -4.0, 1.2],
                position_standard_deviation_m: [0.3, 0.3, 0.8],
            }],
            solved_session_ms: 61_000,
            chirality_locked: false,
            chirality_confidence: Some(0.97),
        }),
        FieldMessage::ClockModel(ClockModel {
            island_id: 1,
            clock_epoch: 2,
            reference_node_id: NodeId(1),
            node_clocks: vec![NodeClockEstimate {
                node_id: NodeId(3),
                anchor_node_sample_index: 1_000,
                offset_samples: -12_345.25,
                rate_offset_ppm: 21.5,
                offset_standard_deviation_samples: 0.4,
            }],
            fitted_session_ms: 62_000,
        }),
        FieldMessage::BirdEntityUpdate(BirdEntityUpdate {
            bird_entity_id: 991,
            event_log_sequence: 42,
            state: BirdEntityState::Pinpointed,
            island_id: 1,
            position_east_north_up_m: Some([20.0, 31.0, 6.0]),
            bearing: None,
            likelihood_contour_east_north_m: vec![[19.0, 30.0], [21.0, 30.0], [20.0, 33.0]],
            species_belief: species(),
            just_sang: true,
            last_heard_reference_sample_index: 2_000_100,
            relative_horizontal_sigma_m: Some(0.8),
            attributed_call_sources: vec![EntityCallSource { call_id: 77, cluster_index: 1 }],
            detached_call_sources: vec![EntityCallSource { call_id: 70, cluster_index: 0 }],
        }),
        FieldMessage::QueuedDetectionUpload(QueuedDetectionUpload {
            node_id: NodeId(3),
            detections: vec![detection(13), detection(14)],
        }),
        FieldMessage::Heartbeat(Heartbeat {
            node_id: NodeId(3),
            local_sequence: 900,
            device_sample_index_now: 2_000_000,
            thermal_headroom_fraction: 0.6,
            battery_fraction: 0.8,
            placement: PhonePlacement::Pocket,
            motion_state: MotionState::Walking,
            mic_only_mode: false,
            capture_overrun_count: 0,
            gnss_fix: Some(GnssFix {
                latitude_deg: 47.6,
                longitude_deg: -122.3,
                altitude_m: 31.0,
                horizontal_accuracy_m: 4.0,
                fix_device_sample_index: 1_999_000,
            }),
            available_classifier_model_ids: vec![3, 4, 5],
        }),
        FieldMessage::PeopleNearbySummary(PeopleNearbySummary {
            node_id: NodeId(3),
            summary_window_seconds: 60,
            unknown_advertiser_count: 5,
            signal_strength_minimum_dbm: -95,
            signal_strength_median_dbm: -80,
            signal_strength_maximum_dbm: -61,
        }),
        FieldMessage::GroupStatus(GroupStatus {
            node_id: NodeId(3),
            status: GroupStatusCode::HeadingHome,
            note: Some("back at trailhead".into()),
        }),
        FieldMessage::EventLogAppend(EventLogAppend {
            host_node_id: NodeId(1),
            host_term: 2,
            host_head_sequence: 41,
            entries: vec![EventLogEntry {
                sequence: 40,
                host_term: 2,
                field_message_frame: vec![1, 0, 7, 9, 9],
            }],
        }),
        FieldMessage::EventLogCatchUpRequest(EventLogCatchUpRequest {
            node_id: NodeId(3),
            since_sequence: 39,
        }),
        FieldMessage::HostAnnouncement(HostAnnouncement {
            host_node_id: NodeId(1),
            host_term: 2,
            event_log_head_sequence: 41,
            transport: SessionTransportCode::CloudRelay,
            reason: SessionChangeReasonCode::HostSilent,
        }),
        FieldMessage::HostHandover(HostHandover {
            from_host_node_id: NodeId(1),
            to_node_id: NodeId(2),
            host_term: 3,
            reason: SessionChangeReasonCode::HostThermalHeadroomLow,
            event_log_head_sequence: 41,
        }),
        FieldMessage::SessionMemberRecord(SessionMemberRecord {
            node_id: NodeId(3),
            join_order: 2,
            node_descriptor: descriptor.clone(),
            self_path_length_m: 0.02,
            display_name: Some("Marsh phone".into()),
            available_classifier_model_ids: vec![3, 4],
        }),
        FieldMessage::NodeStatusChange(NodeStatusChange {
            node_id: NodeId(3),
            local_sequence: 7,
            change: NodeStatusChangeCode::InputRouteChanged,
            device_sample_index: 123_456,
        }),
        FieldMessage::ChirpDirectionReport(ChirpDirectionReport {
            round_id: 9,
            reporting_node_id: NodeId(4),
            emitter_node_id: NodeId(3),
            world_azimuth_deg: 37.5,
            azimuth_standard_deviation_deg: 4.0,
        }),
        FieldMessage::ClassificationRota(ClassificationRota {
            island_id: 1,
            rota_epoch: 3,
            slot_duration_milliseconds: 1_500,
            slot_boundary_margin_milliseconds: 200,
            clumps: vec![ClassificationClump {
                classifier_model_id: 3,
                member_node_ids: vec![NodeId(2), NodeId(3), NodeId(5)],
            }],
        }),
        FieldMessage::TransportNotice(TransportNotice {
            host_node_id: NodeId(1),
            transport: SessionTransportCode::LocalHotspot,
            reason: SessionChangeReasonCode::RelayMessageCapReached,
            clip_fetch_enabled: true,
        }),
        FieldMessage::CoupleBearing(CoupleBearingRecord {
            call_id: 12,
            island_id: 1,
            node_a: NodeId(1),
            node_b: NodeId(2),
            centre_reference_s: 31.5,
            tdoa_s: -0.0021,
            tdoa_sigma_s: 4.0e-5,
            baseline_m: 1.52,
            baseline_sigma_m: 0.02,
            cone_angle_rad: 1.07,
            cone_sigma_rad: 0.03,
            nearer_node: Some(NodeId(2)),
            contributing_onset_frames: 4,
            species_belief: vec![SpeciesScore { label_id: 811, score: 0.82 }],
            bird_entity_id: Some(3),
            call_onset_reference_time_ns: Some(31_250_000_000),
            first_detected_onset_offset_s: Some(0.26),
        }),
        FieldMessage::SessionSettings(SessionSettings {
            settings_epoch: 2,
            chirp: SessionChirpSettings {
                waveform_kind: ChirpWaveformKindCode::UpDownHyperbolic,
                band: FrequencyBandHz { low_hz: 12_000.0, high_hz: 18_000.0 },
                duration_ms: 50,
                slot_duration_ms: 250,
                coarse_schedule_uncertainty_ms: 40,
                schedule_mode: ChirpScheduleModeCode::Periodic,
                periodic_round_interval_ms: 10_000,
                schedule_lead_time_ms: 1_000,
                air_temperature_c: 18.5,
            },
            reportable_sound_categories: vec![ReportableSoundCategoryCode::Birds, ReportableSoundCategoryCode::GunshotExplosion],
            classifier_members: vec![
                SessionClassifierMember { classifier_model_id: 3, min_confidence: 0.25, min_frame_fraction: None, ambient_margin: None, min_mean_confidence: None, min_winning_frame_count: None },
                SessionClassifierMember { classifier_model_id: 5, min_confidence: 0.5, min_frame_fraction: Some(0.2), ambient_margin: Some(0.1), min_mean_confidence: None, min_winning_frame_count: Some(2) },
            ],
            region: Some(SessionRegion { latitude_degrees: 44.9, longitude_degrees: -93.3, birdnet_week: 45 }),
        }),
        FieldMessage::CallMembership(CallMembership {
            call_id: 12,
            island_id: Some(1),
            anchor_reference_time_ns: Some(31_250_000_000),
            member_node_id: NodeId(2),
            member_local_sequence: 44,
            top_label_id: Some(811),
            localizable: true,
        }),
        FieldMessage::SessionLabelName(SessionLabelName {
            label_id: 811,
            common_name: "American Robin".into(),
            scientific_name: "Turdus migratorius".into(),
            group: "Aves".into(),
        }),
    ]
}

#[test]
fn every_message_kind_round_trips() {
    let messages = one_of_every_message();
    let mut kinds: Vec<u16> = messages.iter().map(FieldMessage::message_kind_id).collect();
    kinds.sort_unstable();
    assert_eq!(
        kinds, KNOWN_MESSAGE_KIND_IDS,
        "test must cover every kind exactly once"
    );
    let join_request = messages.iter().find(|message| matches!(message, FieldMessage::JoinRequest(_))).expect("covered");
    assert_eq!(join_request.message_kind_id(), JOIN_REQUEST_MESSAGE_KIND_ID);
    for message in messages {
        let frame = message.encode_frame().expect("encodes");
        match decode_field_message_frame(&frame).expect("decodes") {
            DecodedFrame::Known {
                message: decoded,
                minor_version,
            } => {
                assert_eq!(minor_version, FIELD_PROTOCOL_MINOR_VERSION);
                assert_eq!(decoded, message);
            }
            other => panic!("expected known, got {other:?}"),
        }
    }
}

#[test]
fn hostile_frames_never_panic_or_allocate_from_length_prefixes() {
    // Every truncation and every single-byte corruption of every kind must
    // decode to Ok or Err, never panic.
    for message in one_of_every_message() {
        let frame = message.encode_frame().expect("encodes");
        for truncated_length in 0..frame.len() {
            let _ = decode_field_message_frame(&frame[..truncated_length]);
        }
        for byte_index in 0..frame.len() {
            for corruption in [0x01_u8, 0x80, 0xFF] {
                let mut corrupted = frame.clone();
                corrupted[byte_index] ^= corruption;
                let _ = decode_field_message_frame(&corrupted);
            }
        }
    }
    // A varint length prefix of ~2^63 for a Vec<u8> (ClipPayload.clip_container)
    // and for a Vec<struct> (ClipPayload.onsets) must fail on the missing
    // bytes rather than pre-allocate: postcard reads from the slice and serde
    // caps size hints, so these return promptly.
    let header = WireHeader {
        major_version: FIELD_PROTOCOL_MAJOR_VERSION,
        minor_version: 0,
        message_kind_id: 12,
    };
    let request_id_and_node_id: &[u8] = &[0x01, 0x02];
    let empty_clip_container: &[u8] = &[0x00];
    for fields_before_hostile_length in [
        request_id_and_node_id.to_vec(),
        [request_id_and_node_id, empty_clip_container].concat(),
    ] {
        let mut frame = postcard::to_allocvec(&header).unwrap();
        frame.extend_from_slice(&fields_before_hostile_length);
        frame.extend_from_slice(&[0xFF; 8]);
        frame.push(0x7F);
        assert!(matches!(
            decode_field_message_frame(&frame),
            Err(FieldMessageDecodeError::MalformedBody { .. })
        ));
    }
}

#[test]
fn group_status_is_reserved_at_a_stable_kind_id() {
    let status = FieldMessage::GroupStatus(GroupStatus {
        node_id: NodeId(1),
        status: GroupStatusCode::RequestAssistance,
        note: None,
    });
    assert_eq!(status.message_kind_id(), 24);
}

#[test]
fn unknown_kind_from_newer_peer_is_kept_not_rejected() {
    let header = WireHeader {
        major_version: FIELD_PROTOCOL_MAJOR_VERSION,
        minor_version: 3,
        message_kind_id: 999,
    };
    let mut frame = postcard::to_allocvec(&header).unwrap();
    frame.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]);
    assert_eq!(
        decode_field_message_frame(&frame),
        Ok(DecodedFrame::UnknownKind {
            minor_version: 3,
            message_kind_id: 999,
            body: vec![0xDE, 0xAD, 0xBE, 0xEF]
        })
    );
}

/// Bytes past the end of a frame body are skipped. This does not make
/// mixed minors work: an appended field mid-body (inside a `Vec`) or a
/// shorter older body still breaks, so a session runs one build.
#[test]
fn newer_minor_with_appended_fields_still_decodes() {
    let message = FieldMessage::DetectionEvent(detection(5));
    let mut frame = message.encode_frame().unwrap();
    frame.extend_from_slice(&[0x05, 0x01, 0x02, 0x03, 0x04, 0x05]); // a future appended Vec<u8>
    match decode_field_message_frame(&frame).unwrap() {
        DecodedFrame::Known {
            message: decoded, ..
        } => assert_eq!(decoded, message),
        other => panic!("{other:?}"),
    }
}

/// Why mixed minors are unsupported: postcard ignores `serde(default)`, so
/// an older peer's body (minor 2: no onset fields) fails on a newer build.
/// The header still decodes, so a receiver can refuse by version first.
#[test]
fn an_older_minor_body_does_not_decode_but_its_header_is_readable() {
    let older_minor = FIELD_PROTOCOL_MINOR_VERSION - 1;
    let header = WireHeader { major_version: FIELD_PROTOCOL_MAJOR_VERSION, minor_version: older_minor, message_kind_id: 7 };
    let mut frame = postcard::to_allocvec(&header).unwrap();
    let mut older_body = postcard::to_allocvec(&DetectionEvent {
        anchor_onset_device_sample_index: None,
        onset_device_sample_indices: None,
        ..detection(5)
    })
    .unwrap();
    // Each `None` is one byte; minor 2 never wrote them.
    older_body.truncate(older_body.len() - 2);
    frame.extend(older_body);
    assert_eq!(decode_field_message_frame(&frame), Err(FieldMessageDecodeError::MalformedBody { message_kind_id: 7 }));
    let read_header = decode_wire_header(&frame).expect("header decodes");
    assert_eq!(read_header, header);
    assert!(!peer_runs_same_protocol_minor(&read_header));
    let own_frame = FieldMessage::DetectionEvent(detection(5)).encode_frame().unwrap();
    assert!(peer_runs_same_protocol_minor(&decode_wire_header(&own_frame).unwrap()));
}

#[test]
fn unknown_wire_code_inside_a_body_degrades_to_unrecognized() {
    let heartbeat = Heartbeat {
        node_id: NodeId(2),
        local_sequence: 1,
        device_sample_index_now: 2,
        thermal_headroom_fraction: 1.0,
        battery_fraction: 1.0,
        placement: PhonePlacement::Unrecognized(77),
        motion_state: MotionState::from(200),
        mic_only_mode: true,
        capture_overrun_count: 0,
        gnss_fix: None,
        available_classifier_model_ids: vec![3],
    };
    let frame = FieldMessage::Heartbeat(heartbeat.clone())
        .encode_frame()
        .unwrap();
    match decode_field_message_frame(&frame).unwrap() {
        DecodedFrame::Known {
            message: FieldMessage::Heartbeat(decoded),
            ..
        } => {
            assert_eq!(decoded.placement, PhonePlacement::Unrecognized(77));
            assert_eq!(decoded.motion_state, MotionState::Unrecognized(200));
            assert_eq!(decoded, heartbeat);
        }
        other => panic!("{other:?}"),
    }
    assert_eq!(u8::from(PhonePlacement::Handheld), 3);
}

#[test]
fn other_major_version_and_malformed_frames_are_errors() {
    let header = WireHeader {
        major_version: 2,
        minor_version: 0,
        message_kind_id: 7,
    };
    let frame = postcard::to_allocvec(&header).unwrap();
    assert_eq!(
        decode_field_message_frame(&frame),
        Err(FieldMessageDecodeError::UnsupportedMajorVersion(2))
    );
    assert_eq!(
        decode_field_message_frame(&[]),
        Err(FieldMessageDecodeError::MalformedHeader)
    );
    let full = FieldMessage::DetectionEvent(detection(1))
        .encode_frame()
        .unwrap();
    assert_eq!(
        decode_field_message_frame(&full[..full.len() / 2]),
        Err(FieldMessageDecodeError::MalformedBody { message_kind_id: 7 })
    );
}

#[test]
fn readiness_query_stays_tiny() {
    let frame = FieldMessage::ReadinessQuery(ReadinessQuery {
        query_id: 8,
        target_node_id: NodeId(4),
        centre_device_sample_index: 86_400 * 48_000,
        half_window_samples: 36_000,
        band: band(),
    })
    .encode_frame()
    .unwrap();
    // Plan budgets ~20 B for the readiness query.
    assert!(
        frame.len() <= 24,
        "readiness query is {} bytes",
        frame.len()
    );
}

/// `DetectionEvent` and the upload as every minor 4 build before
/// `regionally_unlikely_in` lays them out.
#[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq)]
struct DetectionWithoutMark {
    node_id: NodeId,
    local_sequence: u64,
    window_first_device_sample_index: u64,
    window_sample_count: u32,
    classifier_model_id: u16,
    species_scores: Vec<SpeciesScore>,
    stage1_contrast_db: f32,
    stage1_active_band: Option<FrequencyBandHz>,
    anchor_onset_device_sample_index: Option<u64>,
    onset_device_sample_indices: Option<Vec<u64>>,
}

#[derive(serde::Serialize, serde::Deserialize, Debug, PartialEq)]
struct UploadWithoutMarks {
    node_id: NodeId,
    detections: Vec<DetectionWithoutMark>,
}

fn without_mark(event: DetectionEvent) -> DetectionWithoutMark {
    DetectionWithoutMark {
        node_id: event.node_id,
        local_sequence: event.local_sequence,
        window_first_device_sample_index: event.window_first_device_sample_index,
        window_sample_count: event.window_sample_count,
        classifier_model_id: event.classifier_model_id,
        species_scores: event.species_scores,
        stage1_contrast_db: event.stage1_contrast_db,
        stage1_active_band: event.stage1_active_band,
        anchor_onset_device_sample_index: event.anchor_onset_device_sample_index,
        onset_device_sample_indices: event.onset_device_sample_indices,
    }
}

fn marked(local_sequence: u64) -> DetectionEvent {
    let region = SessionRegion { latitude_degrees: 45.0, longitude_degrees: -93.3, birdnet_week: 45 };
    DetectionEvent { regionally_unlikely_in: Some(region), ..detection(local_sequence) }
}

fn upload_of_marked_and_unmarked() -> QueuedDetectionUpload {
    QueuedDetectionUpload { node_id: NodeId(3), detections: vec![detection(1), marked(2), detection(3)] }
}

fn decoded(frame: &[u8]) -> FieldMessage {
    match decode_field_message_frame(frame).expect("decodes") {
        DecodedFrame::Known { message, .. } => message,
        other => panic!("{other:?}"),
    }
}

#[test]
fn the_regional_mark_travels_live_and_in_an_upload() {
    for message in [FieldMessage::DetectionEvent(marked(5)), FieldMessage::DetectionEvent(detection(5)), FieldMessage::QueuedDetectionUpload(upload_of_marked_and_unmarked())] {
        assert_eq!(decoded(&message.encode_frame().unwrap()), message);
    }
}

#[test]
fn a_phone_that_does_not_know_the_mark_reads_the_same_detections() {
    let frame = FieldMessage::DetectionEvent(marked(5)).encode_frame().unwrap();
    let (header, body) = postcard::take_from_bytes::<WireHeader>(&frame).unwrap();
    assert!(peer_runs_same_protocol_minor(&header) && header.minor_version == 4, "the join gate lets both builds in");
    let (read, _) = postcard::take_from_bytes::<DetectionWithoutMark>(body).expect("older build decodes");
    assert_eq!(read, without_mark(detection(5)));

    let frame = FieldMessage::QueuedDetectionUpload(upload_of_marked_and_unmarked()).encode_frame().unwrap();
    let (_, body) = postcard::take_from_bytes::<WireHeader>(&frame).unwrap();
    let (read, _) = postcard::take_from_bytes::<UploadWithoutMarks>(body).expect("older build decodes");
    assert_eq!(read.detections, [1, 2, 3].map(|sequence| without_mark(detection(sequence))));
}

#[test]
fn a_detection_from_a_phone_that_does_not_know_the_mark_is_unmarked() {
    let older_frame = |message_kind_id: u16, body: Vec<u8>| {
        let header = WireHeader { major_version: FIELD_PROTOCOL_MAJOR_VERSION, minor_version: FIELD_PROTOCOL_MINOR_VERSION, message_kind_id };
        [postcard::to_allocvec(&header).unwrap(), body].concat()
    };
    let live = older_frame(7, postcard::to_allocvec(&without_mark(detection(5))).unwrap());
    assert_eq!(decoded(&live), FieldMessage::DetectionEvent(detection(5)));
    let upload = UploadWithoutMarks { node_id: NodeId(3), detections: vec![without_mark(detection(1)), without_mark(detection(2))] };
    let expected = QueuedDetectionUpload { node_id: NodeId(3), detections: vec![detection(1), detection(2)] };
    assert_eq!(decoded(&older_frame(21, postcard::to_allocvec(&upload).unwrap())), FieldMessage::QueuedDetectionUpload(expected));
}

/// Either kind keeps its detections when what follows them cannot be read.
#[test]
fn an_unreadable_tail_reads_as_unmarked_and_loses_no_detection() {
    let body_length_without_tail = |message: &FieldMessage| match message {
        FieldMessage::DetectionEvent(event) => postcard::to_allocvec(event).unwrap().len(),
        FieldMessage::QueuedDetectionUpload(upload) => postcard::to_allocvec(upload).unwrap().len(),
        other => panic!("{other:?}"),
    };
    let unmarked_upload = QueuedDetectionUpload { node_id: NodeId(3), detections: vec![detection(1), detection(2), detection(3)] };
    for (sent, unmarked) in [
        (FieldMessage::DetectionEvent(marked(5)), FieldMessage::DetectionEvent(detection(5))),
        (FieldMessage::QueuedDetectionUpload(upload_of_marked_and_unmarked()), FieldMessage::QueuedDetectionUpload(unmarked_upload)),
    ] {
        let frame = sent.encode_frame().unwrap();
        let (_, body) = postcard::take_from_bytes::<WireHeader>(&frame).unwrap();
        let tail_start = frame.len() - body.len() + body_length_without_tail(&sent);
        for unreadable_tail in [&[7u8][..], &[3, 7, 0, 0], &[3, 0, 7], &[0xFF; 12]] {
            let garbled = [&frame[..tail_start], unreadable_tail].concat();
            assert_eq!(decoded(&garbled), unmarked, "{unreadable_tail:?}");
        }
        // Behind a readable mark, a later version's fields are not looked at.
        assert_eq!(decoded(&[&frame[..], &[0xFF, 7]].concat()), sent);
    }
}
