//! A phone running the Field app, for the browser checks of the Field page:
//! the app's own relay link and mesh device over a real socket, without audio.
//!
//! `phone_app_stand_in <relay origin> host` or `... join <code>`. Prints one
//! line per event until its standard input closes. Peer ids follow the app
//! (`FieldSessionIdentity.newNodeId`): a random node id, for a host too.

use std::io::Write;
use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use minimappr_ffi::mesh_device::{FieldDeviceAction, FieldDeviceSetup, FieldMeshDevice, FieldSessionTransport};
use minimappr_ffi::mesh_tuning::default_field_mesh_tuning;
use minimappr_ffi::relay_link::FieldRelayLink;
use minimappr_ffi::relay_link_types::{default_field_relay_link_tuning, FieldRelayLinkEvent};
use minimappr_ffi::reportable_sound_category_ffi::FieldReportableSoundCategory;
use minimappr_ffi::sync_status::FieldDeviceRole;
use minimappr_relay_wire::relay_http_api::{
    connect_path, decode_hex, encode_hex, CreateRelaySessionRequest, CONNECT_QUERY_PEER_ID, CONNECT_QUERY_ROLE_TOKEN,
};
use minimappr_relay_wire::RelayRole;
use minimappr_transport::native_websocket::RelayHttpClient;
use minimappr_transport::FieldJoinCode;
use rand_core::{OsRng, RngCore};
use tokio_tungstenite::tungstenite::Message;

const TICK_INTERVAL: Duration = Duration::from_millis(50);
const ROLLING_BUFFER_SECONDS: u32 = 20;
const SESSION_ID_LENGTH_BYTES: usize = 16;

type AnyError = Box<dyn std::error::Error>;

struct StandIn {
    link: FieldRelayLink,
    device: FieldMeshDevice,
    started: Instant,
    has_joined: bool,
}

fn say(line: &str) {
    println!("{line}");
    std::io::stdout().flush().expect("stdout");
}

fn wall_clock_milliseconds() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).expect("clock after 1970").as_millis() as u64
}

fn device(node_id: u32, session_id: &[u8], role: FieldDeviceRole) -> Result<FieldMeshDevice, AnyError> {
    let setup = FieldDeviceSetup {
        node_id,
        session_id: session_id.to_vec(),
        role,
        platform_name: "stand-in".into(),
        app_version: "test".into(),
        can_classify: false,
        can_emit_chirps: false,
        reportable_sound_categories: vec![FieldReportableSoundCategory::Birds],
        rolling_buffer_seconds: ROLLING_BUFFER_SECONDS,
        display_name: Some("Stand-in phone".into()),
        transport: Some(FieldSessionTransport::CloudRelay),
        available_classifier_model_ids: Vec::new(),
    };
    Ok(FieldMeshDevice::new(setup, default_field_mesh_tuning(), 0, None)?)
}

impl StandIn {
    fn now_milliseconds(&self) -> u64 {
        self.started.elapsed().as_millis() as u64
    }

    fn now_nanoseconds(&self) -> i64 {
        self.started.elapsed().as_nanos() as i64
    }

    fn forward(&self, actions: Vec<FieldDeviceAction>) -> Result<(), AnyError> {
        for action in actions {
            match action {
                FieldDeviceAction::SendEnvelope { recipient_node_id, envelope, is_bulk_traffic } => {
                    self.link.queue_envelope(recipient_node_id, envelope, is_bulk_traffic, self.now_milliseconds())?
                }
                FieldDeviceAction::EmitChirp { emission_id, emit_at_local_ns, .. } => {
                    self.device.report_chirp_emission_outcome(emission_id, false, emit_at_local_ns)
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn handle(&mut self, events: Vec<FieldRelayLinkEvent>) -> Result<(), AnyError> {
        for event in events {
            match event {
                FieldRelayLinkEvent::EnvelopeReceived { envelope } => {
                    self.forward(self.device.receive_envelope(self.now_nanoseconds(), envelope)?)?
                }
                FieldRelayLinkEvent::LinkReadyChanged { ready } => {
                    say(&format!("LINK_READY {ready}"));
                    self.forward(self.device.set_transport_link_up(self.now_nanoseconds(), ready))?;
                }
                FieldRelayLinkEvent::HostAdmittedJoinerByCode { peer_id } => say(&format!("ADMITTED {peer_id}")),
                FieldRelayLinkEvent::BrowserPeerRecognised { peer_id } => say(&format!("BROWSER {peer_id}")),
                FieldRelayLinkEvent::JoinCodeRejected { .. } => say("CODE_REJECTED"),
                _ => {}
            }
        }
        Ok(())
    }

    fn tick(&mut self) -> Result<(), AnyError> {
        self.forward(self.device.tick(self.now_nanoseconds()))?;
        let joined = self.device.sync_status().joined;
        if joined && !self.has_joined {
            say("JOINED_SESSION");
        }
        self.has_joined = joined;
        Ok(())
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), AnyError> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let (relay_origin, typed_code) = match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [origin, "host"] => (origin.to_string(), None),
        [origin, "join", code] => (origin.to_string(), Some(code.to_string())),
        _ => return Err("usage: phone_app_stand_in <relay origin> host | join <code>".into()),
    };
    let http = RelayHttpClient::new(&relay_origin);
    let node_id = OsRng.next_u32().clamp(2, u32::MAX - 1);
    let tuning = default_field_relay_link_tuning();
    let (link, session_id, role, relay_session_name, role_token) = match typed_code {
        None => {
            let mut session_id = vec![0_u8; SESSION_ID_LENGTH_BYTES];
            OsRng.fill_bytes(&mut session_id);
            let request = CreateRelaySessionRequest { field_session_id_hex: encode_hex(&session_id), issue_join_code: true };
            let created = http.create_session(&request).await?;
            let lookup = created.join_code.ok_or("the relay issued no code")?;
            let link = FieldRelayLink::new_host(node_id, session_id.clone(), tuning, wall_clock_milliseconds())?;
            let code = link.host_install_join_code(lookup.lookup_code, u64::MAX)?;
            say(&format!("JOIN_CODE {}", code.display_text));
            (link, session_id, FieldDeviceRole::Host, created.relay_session_name, created.host_token)
        }
        Some(code) => {
            let lookup_code = FieldJoinCode::parse(&code).map_err(|error| error.to_string())?.lookup_code;
            let resolved = http.resolve_join_code(&lookup_code, RelayRole::Node).await?;
            let session_id = decode_hex(&resolved.field_session_id_hex).ok_or("session id is not hex")?;
            let link = FieldRelayLink::new_joiner(node_id, session_id.clone(), code, tuning, wall_clock_milliseconds())?;
            (link, session_id, FieldDeviceRole::Joiner, resolved.relay_session_name, resolved.role_token)
        }
    };
    let device = device(node_id, &session_id, role)?;
    let mut stand_in = StandIn { link, device, started: Instant::now(), has_joined: false };
    let address = format!(
        "{}{}?{CONNECT_QUERY_PEER_ID}={node_id}&{CONNECT_QUERY_ROLE_TOKEN}={role_token}",
        relay_origin.replacen("http://", "ws://", 1),
        connect_path(&relay_session_name),
    );
    let (mut socket, _response) = tokio_tungstenite::connect_async(address).await?;
    stand_in.link.on_socket_opened();
    say(&format!("PEER_ID {node_id}"));

    // Ends with the test that started it.
    std::thread::spawn(|| {
        let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
        std::process::exit(0);
    });
    loop {
        while let Some(frame) = stand_in.link.poll_transmit(stand_in.now_milliseconds())? {
            socket.send(Message::Binary(frame)).await?;
        }
        let events = match tokio::time::timeout(TICK_INTERVAL, socket.next()).await {
            Err(_no_frame_yet) => Vec::new(),
            Ok(Some(Ok(Message::Binary(frame)))) => stand_in.link.on_binary_frame(frame, stand_in.now_milliseconds()),
            Ok(Some(Ok(Message::Text(text)))) => stand_in.link.on_text_frame(text),
            Ok(Some(Ok(Message::Close(_)))) | Ok(None) => return Err("the relay closed the socket".into()),
            Ok(Some(Ok(_ping_or_pong))) => Vec::new(),
            Ok(Some(Err(error))) => return Err(error.into()),
        };
        stand_in.handle(events)?;
        stand_in.tick()?;
    }
}
