//! What the shell hands `FieldMeshDevice::new` (`FieldDeviceSetup`) and the
//! user-facing notices the device raises (`FieldDeviceNotice`).

use minimappr_core::mesh::host_transport_policy::{CellLinkQuality, SessionTransportPreference};
use minimappr_core::mesh::node_state_machine::NodeUserNotice;

use crate::reportable_sound_category_ffi::FieldReportableSoundCategory;
use crate::sync_status::FieldDeviceRole;

/// How this phone reaches the others. The envelopes are identical on both:
/// the cloud relay seals and tunnels them (`relay_link`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FieldSessionTransport {
    /// Unsealed WebSocket star on the shared Wi-Fi network (port 47480).
    LocalNetwork,
    /// Sealed envelopes through the relay Worker (`FieldRelayLink`).
    CloudRelay,
}

impl FieldSessionTransport {
    /// The host transport policy inputs: a relay session is online by
    /// definition, and the shell only starts one with a usable data link.
    pub(crate) fn host_transport_policy_inputs(self) -> (SessionTransportPreference, CellLinkQuality) {
        match self {
            Self::LocalNetwork => (SessionTransportPreference::LocalOnly, CellLinkQuality::NoSignal),
            Self::CloudRelay => (SessionTransportPreference::OnlineOnly, CellLinkQuality::Unconstrained),
        }
    }

    /// Only the LAN transport carries envelopes in the clear.
    pub(crate) fn carries_unsealed_envelopes(self) -> bool {
        self == Self::LocalNetwork
    }
}

#[derive(Debug, Clone, PartialEq, uniffi::Record)]
pub struct FieldDeviceSetup {
    pub node_id: u32,
    /// 16 bytes. A host always has one; a joiner may pass all zeros to adopt
    /// the host's (typed IP:port path) or the id from discovery.
    pub session_id: Vec<u8>,
    pub role: FieldDeviceRole,
    pub platform_name: String,
    pub app_version: String,
    pub can_classify: bool,
    pub can_emit_chirps: bool,
    /// What the session reports (never empty). A host publishes it; a joiner
    /// runs its Stage-1 triggers from it only until it adopts the host's.
    pub reportable_sound_categories: Vec<FieldReportableSoundCategory>,
    pub rolling_buffer_seconds: u32,
    /// User-set phone name shown to the partner (picture `display_name`);
    /// `None` or blank lets the UI fall back to the tidied `platform_name`.
    #[uniffi(default = None)]
    pub display_name: Option<String>,
    /// `None` means `LocalNetwork`: UniFFI record defaults cannot name an
    /// enum variant, and an `Option` keeps existing Kotlin call sites
    /// compiling unchanged (v6).
    #[uniffi(default = None)]
    pub transport: Option<FieldSessionTransport>,
    /// Classifier models installed and runnable here (wire ids: 3 BirdNET,
    /// 4 YAMNet, 5 drone head). Sent at join and logged in the member
    /// record; session members missing here raise `SessionModelMissing`.
    #[uniffi(default = [])]
    pub available_classifier_model_ids: Vec<u16>,
}

impl FieldDeviceSetup {
    pub fn session_transport(&self) -> FieldSessionTransport {
        self.transport.unwrap_or(FieldSessionTransport::LocalNetwork)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, uniffi::Enum)]
pub enum FieldDeviceNotice {
    MediaVolumeMuted,
    EnteredSolo,
    Rejoined,
    MicOnlyForThermal,
    ListenOnlyChirps,
    ClockInvalidated,
    /// Thermal Mic-only cleared: this phone classifies again.
    ThermalRecovered,
    /// The node asked to become host; this pass never acts on it.
    HostTakeoverRequested,
    /// The host answered with a different session id than expected.
    SessionIdMismatch,
    /// A peer runs another app build (protocol minor): the host refuses
    /// the join. Every phone in a session needs the same build.
    PeerRunsDifferentAppBuild,
    SessionClockLocked,
    JoinedSession,
    /// The host's session settings (chirp, sound categories, classifier members) are
    /// now what this phone runs (`FieldMeshDevice::session_settings`).
    SessionSettingsApplied,
    /// A session classifier model is not installed here: this phone keeps
    /// classifying with the models it has
    /// (`FieldSessionSettings.locally_missing_classifier_model_ids`).
    SessionModelMissing,
    /// Host: the transport policy switched (e.g. the relay's session cap);
    /// the event log carries the new transport and reason.
    SessionTransportSwitched,
}

impl From<NodeUserNotice> for FieldDeviceNotice {
    fn from(notice: NodeUserNotice) -> Self {
        match notice {
            NodeUserNotice::MediaVolumeMuted => Self::MediaVolumeMuted,
            NodeUserNotice::EnteredSolo => Self::EnteredSolo,
            NodeUserNotice::Rejoined => Self::Rejoined,
            NodeUserNotice::MicOnlyForThermal => Self::MicOnlyForThermal,
            NodeUserNotice::ListenOnlyChirps => Self::ListenOnlyChirps,
            NodeUserNotice::ClockInvalidated => Self::ClockInvalidated,
            NodeUserNotice::ThermalRecovered => Self::ThermalRecovered,
        }
    }
}
