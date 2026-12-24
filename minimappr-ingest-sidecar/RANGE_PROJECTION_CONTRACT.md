# `range_projection_mode` contract (Rust ↔ Python)

Every localization estimate is tagged with a `range_projection_mode` describing how
the radial (range) axis was resolved. The Rust SRP-PHAT sidecar and the Python
Cartesian solver both emit these tags so downstream consumers can apply a uniform
confidence / range-observability haircut regardless of which engine produced the
estimate.

Canonical definitions live in two mirrored files; **keep them in sync**:

- Rust: [`minimappr-core/src/range_projection.rs`](../minimappr-core/src/range_projection.rs)
- Python: [`minimappr/core/range_projection.py`](../minimappr/core/range_projection.py)

## Canonical modes

| Mode | Meaning | Range observable? |
|------|---------|-------------------|
| `range_refined` | Range resolved from a well-conditioned TDOA / grid fit. | yes |
| `range_asymptotic` | Estimate dominated by the far-field prior; range unobservable. Either the bearing fit is weak, or the solve is **one array's** far-field bearing (bearing_only, see below). | no |
| `range_boundary` | Estimate clamped at the search-grid boundary (Rust near-field grid); range unobservable. | no |
| `range_bearing_projected` | Bearing is well-observed; position is projected along the bearing ray at the far-field default range with a covariance explicitly elongated along the ray. Range unobservable but **direction is trustworthy**. | no (range), yes (bearing) |

Design intent: **prefer `range_bearing_projected` over `range_asymptotic`.** A known
direction with honest range uncertainty is far more useful on the COP than a
discarded or fully-haircut estimate. `range_asymptotic` should remain reachable only
when even the bearing cannot be trusted (degenerate geometry).

**Exception: one array (owner decision 2026-12-11).** A single array's 3D
far-field solve stays `range_asymptotic` even when its bearing is well observed,
in both engines, like the 2D tier. Promoted, it rendered as localized and fed the
tracker a point at the 50 m placeholder. It keeps the bearing cone covariance
and skips the observability multiplier (Python `bearing_cone_applied`, Rust
`bearing_cone_covariance`), so its confidence sits at the `0.20` cap. "One array"
is the solve's node membership: Python `sensor_node_ids` / Rust
`CartesianTdoaSolveRequest::sensor_node_ids` or SRP `array_index_by_channel`;
`None` means one array. Several arrays still promote.

## Legacy aliases (folded by `normalize_range_mode`)

| Legacy string | Canonical |
|---------------|-----------|
| `prior_projected` | `range_asymptotic` |
| `bounded_grid_boundary` | `range_boundary` |

These exist so an un-rebuilt sidecar still receives the correct haircut. New code
must emit only the canonical strings.

## Caps (single source of truth)

Applied by the Python solver inline, by the path-agnostic haircut at the Rust→Python
ingest seam (`apply_unobservable_range_haircut`), and mirrored as Rust constants /
`confidence_cap_for_mode` / `range_observability_cap_for_mode` in `range_projection.rs`.

| Mode | Confidence cap | Range-observability cap |
|------|----------------|--------------------------|
| `range_refined` | none | none |
| `range_asymptotic`, `range_boundary` | `0.20` | `0.05` |
| `range_bearing_projected` | `0.85` | `0.05` |

`range_bearing_projected` keeps a high confidence cap because the **bearing** is
valid; only range observability is driven to the floor to signal range uncertainty.

> Note: Rust `is_unobservable()` returns `true` for `range_bearing_projected` (its
> *range* is unobservable), but the confidence cap differs — always go through
> `confidence_cap_for_mode` rather than assuming the harsh cap.

### Rust confidence parity (Phase 1a)

The Rust SRP-PHAT confidence must match the identical Python solve:

- The base score `0.6·fit + 0.25·peak + 0.15·contrast` is attenuated by
  `range_observability.clamp(0.35, 1.0)` **only** for non–bearing-projected modes.
  For `range_bearing_projected` the multiplier is skipped (mirrors Python's
  `obs_factor = 1.0` branch), because the cone's huge radial eigenvalue makes
  observability artificially tiny and it must not penalise a well-observed bearing.
- The per-mode `confidence_cap_for_mode` / `range_observability_cap_for_mode` are
  then applied Rust-side (idempotent with the Python ingest-seam haircut).

## Amplitude/SNR range prior (Phase 1c)

For unobservable-range modes only, the *projection distance* may be derived from the
received level instead of a fixed 50 m guess, via inverse-square spreading:

```
r = 10 ^ ((L_ref − L_recv) / 20)     clamped to [min_range_m, max_range_m]
```

- `L_recv` = reference-channel received level (dBFS): `20·log10(rms) + gain_offset`.
- `L_ref` = assumed source level at 1 m (`localization_amplitude_reference_level_db`,
  default 100 dB). Clamp band default `[5 m, 1000 m]`.
- Implemented identically in `minimappr/core/amplitude_range.py::amplitude_range_prior_m`
  and `minimappr-core/src/range_projection.rs::amplitude_range_prior_m`.
- **Rule:** the prior only substitutes the projection distance for the
  unobservable-range modes (`range_asymptotic` / `range_bearing_projected` /
  `range_boundary`). It never overrides a `range_refined` solve, where the data
  resolved range directly (`far_field_initial_range_m` is unused in that branch).
- The prior's radial std is `std_factor × prior_range` (default `2.0`, ≈ ±6 dB
  source-level uncertainty). The cone radial std is `max(4×range, prior_std, 200 m)`
  in both languages (`cartesian_tdoa.py` and `srp_phat.rs`).
- Ships disabled (`localization_amplitude_range_prior_enabled = false`); enable after
  a per-node `gain_offset_db` calibration check. The Rust sidecar reports raw dBFS in
  the manifest (`received_level_dbfs`); the Python path applies the prior on re-solve.

## Upgrade criteria (intentionally path-specific)

The canonical single-node solver is `python_cartesian`: the sidecar's pairwise TDOAs
+ bearing are re-homed into the Python Cartesian estimator, which owns the final
position and `range_projection_mode`. The Rust SRP-PHAT estimate still feeds the
bearing prior and the render steering, so both paths classify range — by different
but compatible criteria:

- **Python** (`core/cartesian_tdoa.py::solve_cartesian_tdoa`):
  - Forces `range_refined → range_asymptotic` when the final Jacobian condition
    number exceeds `1e6` (`_RANGE_PROJECTION_CONDITION_THRESHOLD`).
  - Upgrades a multi-array `range_asymptotic → range_bearing_projected` when the
    preliminary (bearing) Jacobian is well-conditioned (`cond < 1e8`); one array
    keeps `range_asymptotic` with the same cone.
- **Rust** (`minimappr-core/src/srp_phat.rs`):
  - `far_field_candidate` builds the cone when the far-field direction-fit
    residual is low (`direction_fit_residual < 0.5`) and emits
    `range_bearing_projected` for a multi-array solve, `range_asymptotic` for one
    array. Without an amplitude prior the cone's prior radial std is
    `far_field_default_range_m`, as in Python (it was 0).
  - `select_candidate` prefers the far-field bearing-projected candidate over a
    near-field grid solution when the near-field range is unobservable
    (`range_observability < 0.15`), the far candidate has clearly better contrast
    (`+0.2`), is genuinely distant (`> 100 m`), and fits at least ~1.7× better
    (`far_residual ≤ 0.6 × near_residual`). The `0.6` ratio replaced an earlier
    `0.25` that phase-slope-refined TDOAs no longer reach (cleaner delays let both
    near and far models fit the near-planar wavefront, collapsing the residual gap).

These two criteria operate on different representations (Jacobian conditioning vs.
direction-fit residual). They are not expected to produce bit-identical
classifications on the same input; `python_cartesian` is authoritative for the
emitted position and mode.

## Coplanar half-space constraint (D7)

A coplanar array (e.g. the 5-mic Sirith Planar node) cannot resolve which side of
its own plane a source sits on: the TDOA measurements are identical for a source and
its mirror image reflected across the array plane. A half-space (`"upper"` |
`"lower"` | `"none"`) says which side is physically valid. The first of these that
is set wins, in both engines (`core/planar_half_space.py`,
`dsp_node_array_geometry_gate.rs`):

1. the operator's Placement, `NodeOverrides.mount_height` (`near_ground` = `upper`,
   `elevated` = `lower`), for a `sirith_planar` node only;
2. `half_space` declared by the node (firmware packets never declare one);
3. `localization_planar_half_space` (default `"upper"`), for a `sirith_planar` node only.

Any other node has none, and it is used only when one node solves alone.

**For operators:** set Placement on every elevated planar board. Without it the board
follows the site default (`localization_planar_half_space`, `upper`), so sounds below
an elevated board are reported above it. This now holds on Python direct ingest too,
where a planar node without a declared side used to be solved unconstrained.

`upper` / `lower` mean the source is above / below the **horizontal through the
array**, whatever the board's yaw, tilt or roll; a board mounted upside down keeps
`near_ground` = sound from above. Its orientation must still be entered, because
flipping the board mirrors the azimuth. The array plane is taken from the solve's
sensor positions. What the side does depends on where the solve and its mirror image
across that plane lie:

| Board and images | What is done | `half_space_applied` |
|---|---|---|
| Within 1.25° of level, or not a plane | One image is above, one below: Rust clamps the near-field grid at the mean mic height; Python reflects z | `true` |
| Tilted, exactly one image on the kept side | That image (position, direction and covariance) is the result; no mirror covariance | `true` |
| Tilted, both images on the kept side, or neither | The solve stands as an unconstrained one: the solver's own pick, with the mirror covariance | `false` |

An image up to 2° past the horizontal counts as on the kept side. A 5 cm array's
elevation is no better than that, and ruling out the wrong image is a confident error
of up to 180°. The steeper the board, the fewer sources the side decides: a
wall-mounted board's two images are equally high, so it never does.

Both engines report through `half_space_applied` whether the side decided this
estimate, not whether one was configured:

- **Rust** (`minimappr-core/src/srp_phat.rs`): on a level board `SrpPhatConfig::half_space`
  clamps the near-field grid's z-bound to the array's own mean-z plane in
  `grid_from_bounds` before the search runs (`HalfSpace::None`, the tetra default, is a
  no-op); on a tilted one `srp_phat_half_space_plane.rs` compares the two images after an
  unclamped search. A node-local solve runs in the node's body frame, so the registry
  passes it which way is up there (`half_space_up_direction`). Three active channels
  solve a planar array only when the side decides; otherwise the solve degrades to
  `srp_phat_degraded_partial_array`, as without a half-space.
- **Python** (`core/localization.py::LocalizationEngine.localize`; the SRP, MUSIC and
  ESPRIT localizers in `core/advanced_localization.py`): the unconstrained Cartesian
  solve is free to converge on either mirror image; `core/array_half_space_fold.py`
  then picks the image, and the solver leaves the mirror covariance out only when it did.
- `tests/fixtures/half_space_fold_parity_cases.json` pins the two, horizon margin included.
- Multi-node bearing fusion (`core/multi_node_bearing_fusion.py`) needs no
  separate half-space logic: `BearingObservation.direction` is derived from the
  already-corrected single-node position (`fusion_node.py`), so the elevation
  sign is inherited automatically once the single-node solve applies D7.
