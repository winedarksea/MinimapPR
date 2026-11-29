"""Offline per-source extraction and object rendering for recordings.

Contracts live in :mod:`minimappr.object_render.types` (C1).
R4: ``multi_source_extractor.LcmvMultiSourceExtractor`` (implements
``types.MultiSourceExtractor``) built from ``stft_block_processing``,
``steering_vectors``, ``activity_frames``, ``noise_covariance``,
``lcmv_weights``, ``postfilter`` and ``mic_domain_residual``.
Later packages: R5 (listener-frame trajectories), R11 (nearest-node
selection + alignment).
Convention: AmbiX (ACN/SN3D), listener frame +X front, +Y left, +Z up.
"""
