"""Offline "studio render" of a finished capture session (ambisonic bed + objects).

Split out of the former ``core/iamf_pipeline.py``. Module map:

- ``pipeline``                 — ``IamfPipeline`` orchestrator (step order lives here)
- ``render_types``             — shared data shapes + render rate constants
- ``audio_extraction``         — capture-buffer extraction + source inventory
- ``trajectories``             — injectable source-trajectory providers (live tracks, injected)
- ``node_render_geometry``     — capsule offsets + site pose of the recording node
- ``single_node_object_render``— LCMV stems (all sources) + residual A-to-B bed
- ``first_order_object_encoding`` — interim scene: residual bed + panned stems
- ``trajectory_geometry``      — waypoint interpolation, rate scaling, polar coords
- ``sidecar_render_client``    — Rust sidecar HTTP render/encode endpoints
- ``ambisonic_bed``            — A-to-B bed encode (ambisonics-only render)
- ``cluster_render``           — FOA-bed vs N-mono cluster render selection
- ``sensor_identifiers``       — ``node:chN`` sensor id parsing
- ``sample_conform``           — resampling, duration conform, encode headroom
- ``video_duration_probe``     — ffprobe video duration -> target sample count
- ``loudness``                 — BS.1770-4 loudness / true peak
- ``ffmpeg_iamf``              — ffmpeg IAMF encode, stream-group probe, MP4 mux
- ``ambix_review_mux``         — AmbiX -> AAC review MP4 mux
- ``object_positions_sidecar`` — every object's listener-frame trajectory JSON
- ``artifacts``                — move finals into the artifact dir + DB registration
- ``wav_io``                   — PCM16 WAV read/write

Submodules are imported directly (no package-level re-exports) so importing one
helper never drags in the HTTP client or ffmpeg plumbing.
"""
