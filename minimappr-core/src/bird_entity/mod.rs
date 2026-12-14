//! Bird entities: one entity per individual bird, built from localization
//! fixes and species detections.
//!
//! Available with the default-on `field-mode` feature.
//!
//! An entity moves through *Heard nearby* → *Direction known* → *Pinpointed*
//! as evidence improves. New fixes are absorbed when they fall inside the
//! entity's covariance (Mahalanobis gate); two concurrent, inconsistent fixes
//! become two birds; far-field fixes count as bearing evidence only; and a
//! bound track supplies the fused position. [`entity_pipeline`] composes this
//! with the perched tracker from [`crate::wildlife_tracking`] in the order the
//! reference server runs them.
//!
//! Not included: notification grace timers and maintenance scheduling (the
//! host application owns timers) and API/geographic projection of entities.
//! Mirrors the reference Python implementation in the MinimapPR repository; a
//! cross-language parity test pins the two.

pub mod absorption_geometry;
pub mod config;
pub mod entity_pipeline;
pub mod matching;
pub mod model;
pub mod registry;
pub mod registry_seed;
pub mod registry_spatial;
pub mod reporting_decision;

#[cfg(test)]
mod unidentified_entity_tests;
