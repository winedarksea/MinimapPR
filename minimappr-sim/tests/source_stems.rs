//! Per-source stems (`--stems`): the mixture entries stay byte-identical,
//! stems sum to the pre-limiter mixture, and the stem files match the
//! documented layout (`bundle::source_stems`).

use std::io::Read;
use std::path::Path;

use minimappr_sim::bundle::{BundleCompression, BundleWriteOptions};
use minimappr_sim::render::stems::{
    for_each_stem, group_emissions_into_sources, render_pre_limiter_mixture,
    BACKGROUND_NOISE_STEM_ID, STEM_STAGE_NAME,
};
use minimappr_sim::world::plan_world;
use minimappr_sim::{render_bundle_with_options, Scenario};
use serde_json::Value;

/// Stems must reproduce the pre-limiter mixture to this relative error
/// energy (only f32 accumulation order differs between the two).
const MAXIMUM_STEM_SUM_RELATIVE_ERROR_DB: f64 = -80.0;
const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn scenario(name: &str) -> Scenario {
    Scenario::from_path(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("scenarios/{name}.toml")),
    )
    .unwrap()
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(FNV_OFFSET_BASIS, |hash, &byte| {
        (hash ^ byte as u64).wrapping_mul(FNV_PRIME)
    })
}

fn entries(path: &Path) -> Vec<(String, Vec<u8>)> {
    let mut archive = zip::ZipArchive::new(std::fs::File::open(path).unwrap()).unwrap();
    (0..archive.len())
        .map(|index| {
            let mut entry = archive.by_index(index).unwrap();
            let mut bytes = Vec::new();
            entry.read_to_end(&mut bytes).unwrap();
            (entry.name().to_string(), bytes)
        })
        .collect()
}

fn write(
    scenario: &Scenario,
    file_name: &str,
    include_source_stems: bool,
) -> Vec<(String, Vec<u8>)> {
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join(file_name);
    let options = BundleWriteOptions {
        compression: BundleCompression::Stored,
        include_source_stems,
    };
    render_bundle_with_options(scenario, &out, options).unwrap();
    entries(&out)
}

#[test]
fn mixture_entries_are_bit_identical_with_and_without_stems() {
    for name in ["roundtrip_small", "onset_single_tetra_overlap"] {
        let scenario = scenario(name);
        let plain = write(&scenario, &format!("{name}_plain.zip"), false);
        let with_stems = write(&scenario, &format!("{name}_stems.zip"), true);
        assert!(plain.iter().all(|(n, _)| !n.starts_with("stems/")));
        for (entry_name, bytes) in &plain {
            let (_, stem_bundle_bytes) = with_stems
                .iter()
                .find(|(n, _)| n == entry_name)
                .unwrap_or_else(|| panic!("{name}: {entry_name} missing with --stems"));
            assert_eq!(
                fnv1a_64(bytes),
                fnv1a_64(stem_bundle_bytes),
                "{name}: {entry_name} changed with --stems"
            );
            assert_eq!(bytes, stem_bundle_bytes);
        }
        assert!(with_stems.iter().any(|(n, _)| n == "stems/manifest.json"));
    }
}

fn relative_error_db(reference: &[Vec<f32>], estimate: &[Vec<f64>]) -> f64 {
    let (mut error, mut energy) = (0.0f64, 0.0f64);
    for (reference_channel, estimate_channel) in reference.iter().zip(estimate) {
        assert_eq!(reference_channel.len(), estimate_channel.len());
        for (&r, &e) in reference_channel.iter().zip(estimate_channel) {
            error += (r as f64 - e).powi(2);
            energy += (r as f64).powi(2);
        }
    }
    assert!(energy > 0.0);
    10.0 * (error.max(f64::MIN_POSITIVE) / energy).log10()
}

/// All chaos knobs: ground + reflectors, pocket/route-change gates, sample
/// drops and thermal stalls (dropouts), chirps, distractors, a limiter that
/// clips — every receiver stage the stems must track.
#[test]
fn stems_sum_to_the_pre_limiter_mixture() {
    for name in ["all_chaos_knobs", "onset_single_tetra_overlap"] {
        let plan = plan_world(&scenario(name)).unwrap();
        let reference = render_pre_limiter_mixture(&plan);
        let mut sums: Vec<Vec<Vec<f64>>> = reference
            .iter()
            .map(|d| d.channels.iter().map(|c| vec![0.0; c.len()]).collect())
            .collect();
        let mut stem_ids = Vec::new();
        for_each_stem(&plan, |group, stem_devices| {
            stem_ids.push(group.stem_id.clone());
            for (device_sum, device) in sums.iter_mut().zip(&stem_devices) {
                for (channel_sum, channel) in device_sum.iter_mut().zip(&device.channels) {
                    for (s, &v) in channel_sum.iter_mut().zip(channel) {
                        *s += v as f64;
                    }
                }
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(stem_ids.last().unwrap(), BACKGROUND_NOISE_STEM_ID);
        for (device, device_sum) in reference.iter().zip(&sums) {
            let error_db = relative_error_db(&device.channels, device_sum);
            eprintln!(
                "{name} {}: stem-sum relative error {error_db:.1} dB",
                device.device_id
            );
            assert!(
                error_db < MAXIMUM_STEM_SUM_RELATIVE_ERROR_DB,
                "{name} {}: {error_db:.1} dB",
                device.device_id
            );
        }
    }
}

#[test]
fn sources_group_by_individual_chirping_device_and_distractor() {
    let plan = plan_world(&scenario("all_chaos_knobs")).unwrap();
    let groups = group_emissions_into_sources(&plan).unwrap();
    let covered: usize = groups.iter().map(|g| g.emission_indices.len()).sum();
    assert_eq!(covered, plan.emissions.len());
    let mut ids: Vec<&str> = groups.iter().map(|g| g.stem_id.as_str()).collect();
    ids.sort();
    ids.dedup();
    assert_eq!(ids.len(), groups.len());
    assert!(groups.iter().any(|g| g.stem_id.starts_with("chirp-")));
}

fn npy_shape(bytes: &[u8]) -> (usize, usize, usize) {
    assert_eq!(&bytes[..6], b"\x93NUMPY");
    let header_length = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    let header = std::str::from_utf8(&bytes[10..10 + header_length]).unwrap();
    assert!(header.contains("'descr': '<f4'") && header.contains("'fortran_order': False"));
    let shape = header.split("'shape': (").nth(1).unwrap();
    let mut dims = shape
        .split(')')
        .next()
        .unwrap()
        .split(',')
        .map(|d| d.trim().parse::<usize>().unwrap());
    (
        dims.next().unwrap(),
        dims.next().unwrap(),
        10 + header_length,
    )
}

#[test]
fn stem_manifest_lists_every_stem_file_with_mixture_shape() {
    let scenario = scenario("roundtrip_small");
    let bundle = write(&scenario, "roundtrip_small_manifest.zip", true);
    let get = |name: &str| &bundle.iter().find(|(n, _)| n == name).unwrap().1;
    let manifest: Value = serde_json::from_slice(get("stems/manifest.json")).unwrap();
    assert_eq!(manifest["stage"], STEM_STAGE_NAME);
    assert_eq!(manifest["dtype"], "<f4");
    assert_eq!(manifest["sample_rate_hz"], scenario.sample_rate_hz);
    let stems = manifest["stems"].as_array().unwrap();
    assert_eq!(stems.last().unwrap()["stem_id"], BACKGROUND_NOISE_STEM_ID);
    let bird = &stems[0];
    assert_eq!(bird["stem_kind"], "bird_individual");
    assert!(
        bird["emissions"][0]["trajectory_m"][0]
            .as_array()
            .unwrap()
            .len()
            == 4
    );
    assert!(bird["emissions"][0]["clip"]["kind"].is_string());
    for node in manifest["nodes"].as_array().unwrap() {
        let node_id = node["node_id"].as_str().unwrap();
        let channels = node["channel_sensor_ids"].as_array().unwrap().len();
        let frames = node["frame_count"].as_u64().unwrap() as usize;
        for stem in stems {
            let bytes = get(stem["files"][node_id].as_str().unwrap());
            let (rows, columns, data_start) = npy_shape(bytes);
            assert_eq!((rows, columns), (channels, frames));
            assert_eq!(bytes.len() - data_start, rows * columns * 4);
        }
    }
}
