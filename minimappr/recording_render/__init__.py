"""Offline "studio render" of a finished capture session (ambisonic bed + objects).

Split out of the former ``core/iamf_pipeline.py``. Module map:

- ``pipeline``                 — ``IamfPipeline`` orchestrator (step order lives here)
- ``render_types``             — shared data shapes + render rate constants
- ``audio_extraction``         — listener audio from the capture buffer or the raw store
- ``node_render_audio``        — one node's render audio (samples, coverage, timeline)
- ``raw_store_audio_source``   — raw-store node audio -> scratch memmap
- ``session_render_inputs``    — per-node audio/geometry + trajectory request
- ``recording_trajectory_sources`` — offline localizer provider + trajectory policy
- ``trajectories``             — injectable source-trajectory providers (live tracks, injected)
- ``node_render_geometry``     — capsule offsets + site pose of the recording node
- ``single_node_object_render``— LCMV stems (all sources) + residual A-to-B bed
- ``chunked_first_order_bed``  — memory-bounded residual A-to-B into a memmap
- ``multi_node_object_render`` — nearest-node stems aligned to the listener timeline
- ``object_recording_session_render`` — extraction -> exports -> manifest for one render
- ``rendered_object_scene``    — bed + listener-timeline objects every export reads
- ``object_recording_exports`` — isolated exports (stems, trajectories, ADM, AmbiX, IAMF, raw)
- ``adm_scene_export``         — ADM BWF of the scene (merged trajectory blocks)
- ``third_order_scene_export`` — third-order AmbiX / IAMF / IAMF-in-MP4
- ``session_manifest_builder`` — R12 manifest from one render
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
- ``artifacts``                — move finals into the artifact dir + DB registration
- ``wav_io``                   — PCM16 WAV read/write

Submodules are imported directly (no package-level re-exports) so importing one
helper never drags in the HTTP client or ffmpeg plumbing.
"""
