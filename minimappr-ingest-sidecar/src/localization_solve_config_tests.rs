use super::*;
use clap::Parser;

#[derive(Parser)]
struct LocalizationSolveCli {
    #[command(flatten)]
    localization_solve: LocalizationSolveArgs,
}

#[test]
fn cli_defaults_equal_config_defaults() {
    let cli = LocalizationSolveCli::try_parse_from(["sidecar"]).unwrap();
    assert_eq!(
        cli.localization_solve.into_config(),
        LocalizationSolveConfig::default()
    );
}

#[test]
fn clock_class_map_and_site_geometry_parse_from_flags() {
    let cli = LocalizationSolveCli::try_parse_from([
        "sidecar",
        "--localization-clock-class-uncertainty-seconds",
        r#"{"gps_locked": 2e-6}"#,
        "--localization-solver-floor-relative-db",
        "-3",
        "--site-geometry-json",
        r#"{"site_frame_id":"s","geometry_push_revision":1,
            "site_origin":{"lat":45.0,"lon":-93.0,"alt_m":0.0},
            "projection":"geodetic_ecef_enu","node_placements":{}}"#,
    ])
    .unwrap();
    let config = cli.localization_solve.into_config();
    assert_eq!(
        config.localization_clock_class_uncertainty_seconds.0,
        BTreeMap::from([("gps_locked".to_string(), 2e-6)])
    );
    assert_eq!(config.localization_solver_floor_relative_db, -3.0);
    assert_eq!(
        config
            .site_geometry_at_launch
            .map(|push| push.site_frame_id),
        Some("s".to_string())
    );
}

#[test]
fn negative_clock_uncertainty_is_rejected() {
    assert!(parse_clock_class_uncertainty_json(r#"{"gps_locked": -1.0}"#).is_err());
    assert!(parse_site_geometry_json("{}").is_err());
}
