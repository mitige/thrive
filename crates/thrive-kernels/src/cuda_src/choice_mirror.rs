//! Zero-leakage GPU `NeuralSelfMirror` Johnson-Lindenstrauss projection (512 -> 24, L2-normalized)
//! + 12 antecedent telemetry scalars -> 36-d vector, and strictly read-only Difference-of-Means
//! (`DoM`) obfuscation audit probe.
//! Architectural hard firewall: ZERO backward kernels exist into `thrive-brain` activations!
//! Zero `#include`, zero float atomics, 100% deterministic.

pub const CHOICE_MIRROR_CU: &str = include_str!("choice_mirror.cu");
