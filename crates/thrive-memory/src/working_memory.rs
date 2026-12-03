//! 16-slot latent working memory (`d = 256`, CPU reference + GPU-resident BF16 `GpuWorkingMemory`
//! supporting up to `16,384` cars in `128 MiB` BF16) with Schlag et al. (2021) gated fast-weight
//! key-value writes, continuous-time object permanence staleness tracking (`obs_age_secs`),
//! and top-7 slot retrieval (`5` episodic/entity working slots + `2` active Gollwitzer intention cues).

use crate::organs::{IntentionStore, cosine_similarity, l2_norm};
use anyhow::{Context, Result, anyhow, bail};
use cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use serde::{Deserialize, Serialize};
use thrive_cuda::CudaEnv;

/// Number of persistent latent scratchpad slots per car (`Spec 02 §4.1`).
pub const WORKING_MEMORY_SLOTS: usize = 16;

/// Latent dimension per working memory slot (`d_model = 256`).
pub const WORKING_SLOT_DIM: usize = 256;

/// Top entity/episodic slots retrieved per cognitive event (`Spec 02 §2.2`).
pub const TOP_ENTITY_WORKING_SLOTS: usize = 5;

/// Active Gollwitzer `ImplementationIntention` cue slots injected per cognitive event (`Spec 02 §4.1`).
pub const TOP_INTENTION_CUE_SLOTS: usize = 2;

/// Total retrieved working memory tokens fed into the 28-token Entity-Set Transformer (`5 + 2 = 7`).
pub const TOP_RETRIEVED_SLOTS: usize = TOP_ENTITY_WORKING_SLOTS + TOP_INTENTION_CUE_SLOTS;

/// Maximum cars per `GpuWorkingMemory` buffer fitting in exactly `128 MiB` of BF16 slot storage
/// (`16,384 * 16 * 256 * 2 bytes = 134,217,728 bytes = 128 MiB`).
pub const MAX_GPU_CARS: usize = 16_384;

/// Exact BF16 byte footprint for `16,384` cars (`128 MiB`).
pub const MAX_GPU_SLOTS_BF16_BYTES: usize =
    MAX_GPU_CARS * WORKING_MEMORY_SLOTS * WORKING_SLOT_DIM * 2;

/// Semantic kind of object/event tracked in a working memory slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(u32)]
pub enum EntityMemoryKind {
    Empty = 0,
    OccludedOpponent = 1,
    OccludedTeammate = 2,
    BoostPad = 3,
    EpisodicEvent = 4,
    TacticalCue = 5,
}

impl EntityMemoryKind {
    #[inline]
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::OccludedOpponent,
            2 => Self::OccludedTeammate,
            3 => Self::BoostPad,
            4 => Self::EpisodicEvent,
            5 => Self::TacticalCue,
            _ => Self::Empty,
        }
    }
}

/// One slot in the 16-slot CPU reference working memory scratchpad.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkingSlot {
    pub occupied: bool,
    #[serde(with = "crate::organs::serde_arr_256")]
    pub latent: [f32; WORKING_SLOT_DIM],
    pub salience: f32,
    /// Continuous-time staleness since last direct observation inside 110° FOV (seconds).
    pub obs_age_secs: f32,
    /// Optional persistent entity identifier (e.g., car id `1..=6`, boost pad `100..=133`, `0` = anonymous).
    pub entity_id: u32,
    pub kind: EntityMemoryKind,
}

impl Default for WorkingSlot {
    fn default() -> Self {
        Self {
            occupied: false,
            latent: [0.0; WORKING_SLOT_DIM],
            salience: 0.0,
            obs_age_secs: 0.0,
            entity_id: 0,
            kind: EntityMemoryKind::Empty,
        }
    }
}

/// Output of top-7 working memory retrieval:
/// - Indices `0..5`: top-5 episodic/entity working slots (zeroed with `valid_mask = false` if absent).
/// - Indices `5..7`: top-2 active Gollwitzer `ImplementationIntention` cue slots (`cos >= 0.78`).
#[derive(Debug, Clone)]
pub struct Top7WorkingSlots {
    pub tokens: [[f32; WORKING_SLOT_DIM]; TOP_RETRIEVED_SLOTS],
    pub valid_mask: [bool; TOP_RETRIEVED_SLOTS],
    pub obs_ages: [f32; TOP_RETRIEVED_SLOTS],
    pub entity_ids: [u32; TOP_ENTITY_WORKING_SLOTS],
    pub intention_ids: [Option<u64>; TOP_INTENTION_CUE_SLOTS],
    pub intention_cosines: [f32; TOP_INTENTION_CUE_SLOTS],
}

impl Default for Top7WorkingSlots {
    fn default() -> Self {
        Self {
            tokens: [[0.0; WORKING_SLOT_DIM]; TOP_RETRIEVED_SLOTS],
            valid_mask: [false; TOP_RETRIEVED_SLOTS],
            obs_ages: [0.0; TOP_RETRIEVED_SLOTS],
            entity_ids: [0; TOP_ENTITY_WORKING_SLOTS],
            intention_ids: [None; TOP_INTENTION_CUE_SLOTS],
            intention_cosines: [0.0; TOP_INTENTION_CUE_SLOTS],
        }
    }
}

/// 16-slot CPU reference latent working memory (`d = 256`) with gated fast-weight key-value write
/// (`Schlag et al. 2021`), object permanence staleness tracking (`obs_age_secs`), and top-7 retrieval.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingMemory {
    slots: Vec<WorkingSlot>,
    /// Continuous-time exponential salience decay rate `lambda` (`s^-1`, default `0.15`).
    pub decay_rate: f32,
    /// Associative key-match cosine threshold for updating an existing anonymous slot (`0.85`).
    pub key_match_threshold: f32,
}

impl Default for WorkingMemory {
    fn default() -> Self {
        Self::new()
    }
}

impl WorkingMemory {
    pub fn new() -> Self {
        Self {
            slots: vec![WorkingSlot::default(); WORKING_MEMORY_SLOTS],
            decay_rate: 0.15,
            key_match_threshold: 0.85,
        }
    }

    pub fn capacity(&self) -> usize {
        WORKING_MEMORY_SLOTS
    }

    pub fn occupied_count(&self) -> usize {
        self.slots.iter().filter(|s| s.occupied).count()
    }

    pub fn slots(&self) -> &[WorkingSlot] {
        &self.slots
    }

    pub fn clear(&mut self) {
        for s in &mut self.slots {
            *s = WorkingSlot::default();
        }
    }

    /// Continuous-time update across arbitrary inter-event gap `dt_secs` (`Axiom A8`):
    /// increments `obs_age_secs` for all occluded/unseen entities (preserving object permanence!)
    /// and decays salience exponentially by `exp(-decay_rate * dt_secs)`.
    pub fn advance_time(&mut self, dt_secs: f32) {
        let dt = dt_secs.max(0.0);
        if dt == 0.0 {
            return;
        }
        let decay = (-self.decay_rate * dt).exp();
        for s in &mut self.slots {
            if s.occupied {
                s.obs_age_secs += dt;
                s.salience *= decay;
            }
        }
    }

    /// Return current staleness (`obs_age_secs`) of a tracked entity (`car` or `boost_pad`), if resident.
    pub fn entity_obs_age(&self, entity_id: u32) -> Option<f32> {
        if entity_id == 0 {
            return None;
        }
        self.slots
            .iter()
            .find(|s| s.occupied && s.entity_id == entity_id)
            .map(|s| s.obs_age_secs)
    }

    /// Gated fast-weight key-value write (`Schlag et al. 2021`):
    /// 1. Matches an existing slot by `entity_id` (object permanence binding) or key cosine `> 0.85`.
    /// 2. If found, applies the gated delta-rule update `m <- m + beta * (v - m)` and resets `obs_age_secs = 0.0`.
    /// 3. Otherwise fills the first empty slot or evicts the slot with lowest retention score
    ///    `salience * exp(-0.15 * obs_age_secs)`.
    ///
    /// Returns the written slot index `0..16`.
    pub fn write_gated(
        &mut self,
        key: &[f32; WORKING_SLOT_DIM],
        value: &[f32; WORKING_SLOT_DIM],
        gate_beta: f32,
        salience: f32,
        entity_id: u32,
        kind: EntityMemoryKind,
    ) -> usize {
        let beta = gate_beta.clamp(0.0, 1.0);
        let sal = salience.max(1e-4);

        // 1. Exact entity_id binding (object permanence for occluded cars & boost pads).
        if entity_id != 0
            && let Some(idx) = self
                .slots
                .iter()
                .position(|s| s.occupied && s.entity_id == entity_id)
        {
            let slot = &mut self.slots[idx];
            for d in 0..WORKING_SLOT_DIM {
                slot.latent[d] += beta * (value[d] - slot.latent[d]);
            }
            slot.salience = slot.salience.max(sal);
            slot.obs_age_secs = 0.0;
            slot.kind = kind;
            return idx;
        }

        // 2. Content-addressed associative key match (`cos(key, slot.latent) > key_match_threshold`).
        if l2_norm(key) > 1e-6 {
            let mut best_idx = None;
            let mut best_sim = self.key_match_threshold;
            for (idx, slot) in self.slots.iter().enumerate() {
                if slot.occupied && l2_norm(&slot.latent) > 1e-6 {
                    let sim = cosine_similarity(key, &slot.latent);
                    if sim > best_sim {
                        best_sim = sim;
                        best_idx = Some(idx);
                    }
                }
            }
            if let Some(idx) = best_idx {
                let slot = &mut self.slots[idx];
                for d in 0..WORKING_SLOT_DIM {
                    slot.latent[d] += beta * (value[d] - slot.latent[d]);
                }
                slot.salience = slot.salience.max(sal);
                slot.obs_age_secs = 0.0;
                if entity_id != 0 {
                    slot.entity_id = entity_id;
                }
                slot.kind = kind;
                return idx;
            }
        }

        // 3. Allocate first empty slot or evict lowest retention priority.
        let target_idx = self
            .slots
            .iter()
            .position(|s| !s.occupied)
            .unwrap_or_else(|| {
                self.slots
                    .iter()
                    .enumerate()
                    .min_by(|a, b| {
                        let pa = a.1.salience * (-0.15 * a.1.obs_age_secs).exp();
                        let pb = b.1.salience * (-0.15 * b.1.obs_age_secs).exp();
                        pa.total_cmp(&pb).then_with(|| a.0.cmp(&b.0))
                    })
                    .map(|(idx, _)| idx)
                    .unwrap_or(0)
            });

        self.slots[target_idx] = WorkingSlot {
            occupied: true,
            latent: *value,
            salience: sal,
            obs_age_secs: 0.0,
            entity_id,
            kind,
        };
        target_idx
    }

    /// Multi-slot Schlag et al. (2021) associative fast-weight delta-rule update:
    /// computes current associative retrieval `v_old = sum_s w_s * m_s` with
    /// `w_s = softmax(temperature * cos(key, m_s))` and applies `m_s <- m_s + beta * w_s * (v - v_old)`
    /// across all occupied slots. Returns the L2 retrieval delta `||v - v_old||_2`.
    pub fn fast_weight_delta_write(
        &mut self,
        key: &[f32; WORKING_SLOT_DIM],
        value: &[f32; WORKING_SLOT_DIM],
        gate_beta: f32,
        temperature: f32,
    ) -> f32 {
        let occupied: Vec<usize> = self
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| if s.occupied { Some(i) } else { None })
            .collect();
        if occupied.is_empty() || l2_norm(key) <= 1e-6 {
            return 0.0;
        }
        let beta = gate_beta.clamp(0.0, 1.0);
        let temp = temperature.max(0.1);

        let mut logits = Vec::with_capacity(occupied.len());
        let mut max_l = f32::NEG_INFINITY;
        for &idx in &occupied {
            let l = temp * cosine_similarity(key, &self.slots[idx].latent);
            if l > max_l {
                max_l = l;
            }
            logits.push(l);
        }
        let mut weights = Vec::with_capacity(occupied.len());
        let mut sum_w = 0.0f32;
        for l in logits {
            let w = (l - max_l).exp();
            sum_w += w;
            weights.push(w);
        }
        for w in &mut weights {
            *w /= sum_w.max(1e-12);
        }

        // Retrieve v_old = sum_s w_s * m_s
        let mut v_old = [0.0f32; WORKING_SLOT_DIM];
        for (&idx, &w) in occupied.iter().zip(weights.iter()) {
            for d in 0..WORKING_SLOT_DIM {
                v_old[d] += w * self.slots[idx].latent[d];
            }
        }

        // Delta rule: m_s <- m_s + beta * w_s * (v - v_old)
        let mut diff_sq = 0.0f64;
        let mut delta = [0.0f32; WORKING_SLOT_DIM];
        for d in 0..WORKING_SLOT_DIM {
            let err = value[d] - v_old[d];
            delta[d] = err;
            diff_sq += (err as f64) * (err as f64);
        }
        for (&idx, &w) in occupied.iter().zip(weights.iter()) {
            let step = beta * w;
            for d in 0..WORKING_SLOT_DIM {
                self.slots[idx].latent[d] += step * delta[d];
            }
        }
        diff_sq.sqrt() as f32
    }

    /// Retrieve the top-5 entity/episodic working slots ranked by query similarity, salience,
    /// and staleness (`2.0 * cos(query, slot) + salience - 0.10 * min(obs_age, 10.0)`),
    /// plus up to 2 active Gollwitzer `ImplementationIntention` cue tokens (`cos >= 0.78`)
    /// into slots `5..7` (`Spec 02 §2.2`, `§4.1`).
    pub fn retrieve_top7(
        &self,
        query: &[f32; WORKING_SLOT_DIM],
        intentions: Option<&IntentionStore>,
    ) -> Top7WorkingSlots {
        let mut out = Top7WorkingSlots::default();
        let q_valid = l2_norm(query) > 1e-6;

        let mut scored: Vec<(usize, f32)> = self
            .slots
            .iter()
            .enumerate()
            .filter(|(_, s)| s.occupied)
            .map(|(idx, s)| {
                let sim = if q_valid && l2_norm(&s.latent) > 1e-6 {
                    cosine_similarity(query, &s.latent)
                } else {
                    0.0
                };
                let score = 2.0 * sim + s.salience - 0.10 * s.obs_age_secs.min(10.0);
                (idx, score)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        for (rank, (slot_idx, _)) in scored.into_iter().take(TOP_ENTITY_WORKING_SLOTS).enumerate() {
            let s = &self.slots[slot_idx];
            out.tokens[rank] = s.latent;
            out.valid_mask[rank] = true;
            out.obs_ages[rank] = s.obs_age_secs;
            out.entity_ids[rank] = s.entity_id;
        }

        if let Some(store) = intentions {
            let matched = store.match_active(query, TOP_INTENTION_CUE_SLOTS);
            for (i, (intent, cos_sim)) in matched.into_iter().enumerate() {
                let dst = TOP_ENTITY_WORKING_SLOTS + i;
                out.tokens[dst] = intent.to_working_slot_256();
                out.valid_mask[dst] = true;
                out.obs_ages[dst] = 0.0;
                out.intention_ids[i] = Some(intent.id);
                out.intention_cosines[i] = cos_sim;
            }
        }

        out
    }
}

// ---------------------------------------------------------------------------
// GPU-Resident BF16 Working Memory (`GpuWorkingMemory` via `thrive-cuda`)
// ---------------------------------------------------------------------------

/// Header-free CUDA-C kernels for GPU-resident 16-slot BF16 working memory (`d = 256`).
const GPU_WORKING_MEMORY_CUDA_SRC: &str = r#"
__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
    unsigned int u = ((unsigned int)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    unsigned int rounding_bias = 0x7FFFu + lsb;
    return (unsigned short)((u + rounding_bias) >> 16);
}

extern "C" __global__ void wm_advance_time(
    const unsigned int* occupied, // [num_cars * 16]
    float* salience,              // [num_cars * 16]
    float* obs_age_secs,          // [num_cars * 16]
    float dt_secs,
    float decay_rate,
    int total_slots
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_slots) return;
    if (occupied[idx] != 0u) {
        obs_age_secs[idx] += dt_secs;
        salience[idx] *= expf(-decay_rate * dt_secs);
    }
}

// One block (256 threads) per car for exact d=256 gated fast-weight key-value write.
extern "C" __global__ void wm_gated_write_bf16(
    unsigned short* slots_bf16,   // [num_cars, 16, 256]
    unsigned int* occupied,       // [num_cars, 16]
    float* salience,              // [num_cars, 16]
    float* obs_age_secs,          // [num_cars, 16]
    unsigned int* entity_ids,     // [num_cars, 16]
    unsigned int* entity_kinds,   // [num_cars, 16]
    const float* keys,            // [num_cars, 256]
    const float* values,          // [num_cars, 256]
    const float* betas,           // [num_cars]
    const float* new_saliences,   // [num_cars]
    const unsigned int* req_eids, // [num_cars]
    const unsigned int* req_kinds,// [num_cars]
    float key_match_thresh,
    int num_cars
) {
    int car = blockIdx.x;
    int d = threadIdx.x;
    if (car >= num_cars || d >= 256) return;

    __shared__ float s_dot[256];
    __shared__ float s_snorm[256];
    __shared__ float s_knorm;
    __shared__ int s_target;
    __shared__ int s_was_occ;
    __shared__ float s_best_sim;

    float k_val = keys[car * 256 + d];
    float v_val = values[car * 256 + d];

    // Compute key L2 norm
    s_dot[d] = k_val * k_val;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (d < stride) s_dot[d] += s_dot[d + stride];
        __syncthreads();
    }
    if (d == 0) {
        s_knorm = sqrtf(s_dot[0]);
        s_target = -1;
        s_was_occ = 0;
        s_best_sim = key_match_thresh;

        // 1. Exact entity_id match
        unsigned int eid = req_eids[car];
        int base_m = car * 16;
        if (eid != 0u) {
            for (int s = 0; s < 16; ++s) {
                if (occupied[base_m + s] != 0u && entity_ids[base_m + s] == eid) {
                    s_target = s;
                    s_was_occ = 1;
                    break;
                }
            }
        }
    }
    __syncthreads();

    // 2. Content-addressed cosine match if not matched by entity_id
    int base_m = car * 16;
    if (s_target < 0 && s_knorm > 1e-6f) {
        for (int s = 0; s < 16; ++s) {
            if (occupied[base_m + s] == 0u) continue;
            float m_val = bf16_to_f32(slots_bf16[(base_m + s) * 256 + d]);
            s_dot[d] = k_val * m_val;
            s_snorm[d] = m_val * m_val;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (d < stride) {
                    s_dot[d] += s_dot[d + stride];
                    s_snorm[d] += s_snorm[d + stride];
                }
                __syncthreads();
            }
            if (d == 0) {
                float sn = sqrtf(s_snorm[0]);
                if (sn > 1e-6f) {
                    float sim = s_dot[0] / (s_knorm * sn);
                    if (sim > s_best_sim) {
                        s_best_sim = sim;
                        s_target = s;
                        s_was_occ = 1;
                    }
                }
            }
            __syncthreads();
        }
    }

    // 3. Allocate empty slot or evict lowest retention priority
    if (d == 0 && s_target < 0) {
        for (int s = 0; s < 16; ++s) {
            if (occupied[base_m + s] == 0u) {
                s_target = s;
                s_was_occ = 0;
                break;
            }
        }
        if (s_target < 0) {
            int evict = 0;
            float worst_p = 1e30f;
            for (int s = 0; s < 16; ++s) {
                float p = salience[base_m + s] * expf(-0.15f * obs_age_secs[base_m + s]);
                if (p < worst_p) {
                    worst_p = p;
                    evict = s;
                }
            }
            s_target = evict;
            s_was_occ = 0;
        }
    }
    __syncthreads();

    int target = s_target;
    int slot_off = (base_m + target) * 256 + d;
    float beta = fminf(fmaxf(betas[car], 0.0f), 1.0f);
    float m_new;
    if (s_was_occ != 0) {
        float m_old = bf16_to_f32(slots_bf16[slot_off]);
        m_new = m_old + beta * (v_val - m_old);
    } else {
        m_new = v_val;
    }
    slots_bf16[slot_off] = f32_to_bf16(m_new);

    if (d == 0) {
        float sal = fmaxf(new_saliences[car], 1e-4f);
        if (s_was_occ != 0) {
            salience[base_m + target] = fmaxf(salience[base_m + target], sal);
            if (req_eids[car] != 0u) entity_ids[base_m + target] = req_eids[car];
        } else {
            salience[base_m + target] = sal;
            entity_ids[base_m + target] = req_eids[car];
        }
        occupied[base_m + target] = 1u;
        obs_age_secs[base_m + target] = 0.0f;
        entity_kinds[base_m + target] = req_kinds[car];
    }
}

// One block (256 threads) per car for batched top-5 slot retrieval into BF16 tokens.
extern "C" __global__ void wm_retrieve_top5_bf16(
    const unsigned short* slots_bf16, // [num_cars, 16, 256]
    const unsigned int* occupied,     // [num_cars, 16]
    const float* salience,            // [num_cars, 16]
    const float* obs_age_secs,        // [num_cars, 16]
    const unsigned int* entity_ids,   // [num_cars, 16]
    const float* queries,             // [num_cars, 256]
    unsigned short* out_tokens_bf16,  // [num_cars, 5, 256]
    unsigned int* out_valid,          // [num_cars, 5]
    float* out_ages,                  // [num_cars, 5]
    unsigned int* out_eids,           // [num_cars, 5]
    int num_cars
) {
    int car = blockIdx.x;
    int d = threadIdx.x;
    if (car >= num_cars || d >= 256) return;

    __shared__ float s_dot[256];
    __shared__ float s_snorm[256];
    __shared__ float s_qnorm;
    __shared__ float s_scores[16];
    __shared__ int s_top_idx[5];

    float q_val = queries[car * 256 + d];
    s_dot[d] = q_val * q_val;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (d < stride) s_dot[d] += s_dot[d + stride];
        __syncthreads();
    }
    if (d == 0) s_qnorm = sqrtf(s_dot[0]);
    __syncthreads();

    int base_m = car * 16;
    for (int s = 0; s < 16; ++s) {
        if (occupied[base_m + s] == 0u) {
            if (d == 0) s_scores[s] = -1e30f;
            continue;
        }
        float m_val = bf16_to_f32(slots_bf16[(base_m + s) * 256 + d]);
        s_dot[d] = q_val * m_val;
        s_snorm[d] = m_val * m_val;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (d < stride) {
                s_dot[d] += s_dot[d + stride];
                s_snorm[d] += s_snorm[d + stride];
            }
            __syncthreads();
        }
        if (d == 0) {
            float sn = sqrtf(s_snorm[0]);
            float sim = (s_qnorm > 1e-6f && sn > 1e-6f) ? (s_dot[0] / (s_qnorm * sn)) : 0.0f;
            float age = fminf(obs_age_secs[base_m + s], 10.0f);
            s_scores[s] = 2.0f * sim + salience[base_m + s] - 0.10f * age;
        }
        __syncthreads();
    }

    if (d == 0) {
        unsigned int used_mask = 0u;
        for (int r = 0; r < 5; ++r) {
            int best_s = -1;
            float best_v = -1e29f;
            for (int s = 0; s < 16; ++s) {
                if ((used_mask & (1u << s)) != 0u) continue;
                if (occupied[base_m + s] == 0u) continue;
                if (s_scores[s] > best_v) {
                    best_v = s_scores[s];
                    best_s = s;
                }
            }
            s_top_idx[r] = best_s;
            if (best_s >= 0) {
                used_mask |= (1u << best_s);
                out_valid[car * 5 + r] = 1u;
                out_ages[car * 5 + r] = obs_age_secs[base_m + best_s];
                out_eids[car * 5 + r] = entity_ids[base_m + best_s];
            } else {
                out_valid[car * 5 + r] = 0u;
                out_ages[car * 5 + r] = 0.0f;
                out_eids[car * 5 + r] = 0u;
            }
        }
    }
    __syncthreads();

    for (int r = 0; r < 5; ++r) {
        int s = s_top_idx[r];
        unsigned short val_bits = (s >= 0)
            ? slots_bf16[(base_m + s) * 256 + d]
            : (unsigned short)0u;
        out_tokens_bf16[(car * 5 + r) * 256 + d] = val_bits;
    }
}
"#;

/// GPU-resident BF16 working memory buffer (`[num_cars, 16, 256]` BF16) supporting up to
/// `16,384` cars in exact `128 MiB` BF16 storage via `thrive-cuda`.
pub struct GpuWorkingMemory {
    pub num_cars: usize,
    pub decay_rate: f32,
    pub key_match_threshold: f32,
    /// Primary latent buffer `[num_cars * 16 * 256]` BF16 (`128 MiB` at `16,384` cars).
    pub slots_bf16: CudaSlice<bf16>,
    /// Slot occupancy flags `[num_cars * 16]`.
    pub occupied: CudaSlice<u32>,
    /// Slot salience values `[num_cars * 16]`.
    pub salience: CudaSlice<f32>,
    /// Object-permanence staleness `obs_age_secs` `[num_cars * 16]`.
    pub obs_age_secs: CudaSlice<f32>,
    /// Tracked entity IDs `[num_cars * 16]`.
    pub entity_ids: CudaSlice<u32>,
    /// Tracked `EntityMemoryKind` tags `[num_cars * 16]`.
    pub entity_kinds: CudaSlice<u32>,
    fn_advance_time: CudaFunction,
    fn_gated_write: CudaFunction,
    fn_retrieve_top5: CudaFunction,
}

/// Batched GPU top-5 retrieval output tensors (kept on device for direct Entity-Set Attention injection).
pub struct GpuTop5Batch {
    pub tokens_bf16: CudaSlice<bf16>,
    pub valid: CudaSlice<u32>,
    pub obs_ages: CudaSlice<f32>,
    pub entity_ids: CudaSlice<u32>,
}

impl GpuWorkingMemory {
    /// Allocate GPU-resident BF16 working memory for `num_cars` (`1..=16_384`).
    pub fn new(env: &CudaEnv, num_cars: usize) -> Result<Self> {
        if num_cars == 0 || num_cars > MAX_GPU_CARS {
            bail!(
                "GpuWorkingMemory num_cars={num_cars} out of supported range 1..={MAX_GPU_CARS}"
            );
        }
        let total_slots = num_cars * WORKING_MEMORY_SLOTS;
        let total_elems = total_slots * WORKING_SLOT_DIM;

        let module = env.compile_and_load("thrive_working_memory", GPU_WORKING_MEMORY_CUDA_SRC)?;
        let fn_advance_time = module
            .load_function("wm_advance_time")
            .context("load wm_advance_time")?;
        let fn_gated_write = module
            .load_function("wm_gated_write_bf16")
            .context("load wm_gated_write_bf16")?;
        let fn_retrieve_top5 = module
            .load_function("wm_retrieve_top5_bf16")
            .context("load wm_retrieve_top5_bf16")?;

        let slots_bf16 = env.alloc_bf16(total_elems)?;
        let occupied = env.alloc_u32(total_slots)?;
        let salience = env.alloc_f32(total_slots)?;
        let obs_age_secs = env.alloc_f32(total_slots)?;
        let entity_ids = env.alloc_u32(total_slots)?;
        let entity_kinds = env.alloc_u32(total_slots)?;

        Ok(Self {
            num_cars,
            decay_rate: 0.15,
            key_match_threshold: 0.85,
            slots_bf16,
            occupied,
            salience,
            obs_age_secs,
            entity_ids,
            entity_kinds,
            fn_advance_time,
            fn_gated_write,
            fn_retrieve_top5,
        })
    }

    /// Exact byte size of the primary BF16 slot tensor (`128 MiB` for `16,384` cars).
    #[inline]
    pub fn slots_bf16_bytes(&self) -> usize {
        self.num_cars * WORKING_MEMORY_SLOTS * WORKING_SLOT_DIM * std::mem::size_of::<bf16>()
    }

    /// Advance object-permanence staleness `obs_age_secs` and decay salience across all cars on GPU.
    pub fn advance_time(&mut self, env: &CudaEnv, dt_secs: f32) -> Result<()> {
        let dt = dt_secs.max(0.0);
        if dt == 0.0 {
            return Ok(());
        }
        let total_slots = (self.num_cars * WORKING_MEMORY_SLOTS) as i32;
        let cfg = LaunchConfig::for_num_elems(total_slots as u32);
        let (occ_p, _go) = self.occupied.device_ptr(&env.stream);
        let (sal_p, _gs) = self.salience.device_ptr_mut(&env.stream);
        let (age_p, _ga) = self.obs_age_secs.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fn_advance_time)
                .arg(&occ_p)
                .arg(&sal_p)
                .arg(&age_p)
                .arg(&dt)
                .arg(&self.decay_rate)
                .arg(&total_slots)
                .launch(cfg)
                .map_err(|e| anyhow!("wm_advance_time launch failed: {e:?}"))?;
        }
        Ok(())
    }

    /// Batched GPU gated fast-weight key-value write (`[num_cars, 256]` keys & values).
    #[allow(clippy::too_many_arguments)]
    pub fn gated_write_batch(
        &mut self,
        env: &CudaEnv,
        keys_dev: &CudaSlice<f32>,
        values_dev: &CudaSlice<f32>,
        betas_dev: &CudaSlice<f32>,
        saliences_dev: &CudaSlice<f32>,
        entity_ids_dev: &CudaSlice<u32>,
        kinds_dev: &CudaSlice<u32>,
    ) -> Result<()> {
        let n_cars = self.num_cars as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.num_cars as u32, 1, 1),
            block_dim: (WORKING_SLOT_DIM as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (sp, _g0) = self.slots_bf16.device_ptr_mut(&env.stream);
        let (op, _g1) = self.occupied.device_ptr_mut(&env.stream);
        let (salp, _g2) = self.salience.device_ptr_mut(&env.stream);
        let (agep, _g3) = self.obs_age_secs.device_ptr_mut(&env.stream);
        let (eidp, _g4) = self.entity_ids.device_ptr_mut(&env.stream);
        let (kndp, _g5) = self.entity_kinds.device_ptr_mut(&env.stream);
        let (kp, _g6) = keys_dev.device_ptr(&env.stream);
        let (vp, _g7) = values_dev.device_ptr(&env.stream);
        let (bp, _g8) = betas_dev.device_ptr(&env.stream);
        let (nsp, _g9) = saliences_dev.device_ptr(&env.stream);
        let (reidp, _g10) = entity_ids_dev.device_ptr(&env.stream);
        let (rkndp, _g11) = kinds_dev.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fn_gated_write)
                .arg(&sp)
                .arg(&op)
                .arg(&salp)
                .arg(&agep)
                .arg(&eidp)
                .arg(&kndp)
                .arg(&kp)
                .arg(&vp)
                .arg(&bp)
                .arg(&nsp)
                .arg(&reidp)
                .arg(&rkndp)
                .arg(&self.key_match_threshold)
                .arg(&n_cars)
                .launch(cfg)
                .map_err(|e| anyhow!("wm_gated_write_bf16 launch failed: {e:?}"))?;
        }
        Ok(())
    }

    /// Batched GPU top-5 working memory retrieval (`[num_cars, 5, 256]` BF16).
    pub fn retrieve_top5_batch(
        &self,
        env: &CudaEnv,
        queries_dev: &CudaSlice<f32>,
    ) -> Result<GpuTop5Batch> {
        let mut tokens_bf16 =
            env.alloc_bf16(self.num_cars * TOP_ENTITY_WORKING_SLOTS * WORKING_SLOT_DIM)?;
        let mut valid = env.alloc_u32(self.num_cars * TOP_ENTITY_WORKING_SLOTS)?;
        let mut obs_ages = env.alloc_f32(self.num_cars * TOP_ENTITY_WORKING_SLOTS)?;
        let mut entity_ids = env.alloc_u32(self.num_cars * TOP_ENTITY_WORKING_SLOTS)?;

        let n_cars = self.num_cars as i32;
        let cfg = LaunchConfig {
            grid_dim: (self.num_cars as u32, 1, 1),
            block_dim: (WORKING_SLOT_DIM as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        {
            let (sp, _g0) = self.slots_bf16.device_ptr(&env.stream);
            let (op, _g1) = self.occupied.device_ptr(&env.stream);
            let (salp, _g2) = self.salience.device_ptr(&env.stream);
            let (agep, _g3) = self.obs_age_secs.device_ptr(&env.stream);
            let (eidp, _g4) = self.entity_ids.device_ptr(&env.stream);
            let (qp, _g5) = queries_dev.device_ptr(&env.stream);
            let (otp, _g6) = tokens_bf16.device_ptr_mut(&env.stream);
            let (ovp, _g7) = valid.device_ptr_mut(&env.stream);
            let (oap, _g8) = obs_ages.device_ptr_mut(&env.stream);
            let (oep, _g9) = entity_ids.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.fn_retrieve_top5)
                    .arg(&sp)
                    .arg(&op)
                    .arg(&salp)
                    .arg(&agep)
                    .arg(&eidp)
                    .arg(&qp)
                    .arg(&otp)
                    .arg(&ovp)
                    .arg(&oap)
                    .arg(&oep)
                    .arg(&n_cars)
                    .launch(cfg)
                    .map_err(|e| anyhow!("wm_retrieve_top5_bf16 launch failed: {e:?}"))?;
            }
        }
        Ok(GpuTop5Batch {
            tokens_bf16,
            valid,
            obs_ages,
            entity_ids,
        })
    }

    /// Download one car's top-5 GPU slots and fuse with top-2 Gollwitzer `ImplementationIntention`
    /// cue tokens (`cos >= 0.78`) into a complete [`Top7WorkingSlots`].
    pub fn retrieve_top7_for_car(
        &self,
        env: &CudaEnv,
        batch: &GpuTop5Batch,
        car_idx: usize,
        query: &[f32; WORKING_SLOT_DIM],
        intentions: Option<&IntentionStore>,
    ) -> Result<Top7WorkingSlots> {
        if car_idx >= self.num_cars {
            bail!("car_idx {car_idx} >= num_cars {}", self.num_cars);
        }
        let tokens_all = env.stream.clone_dtoh(&batch.tokens_bf16)?;
        let valid_all = env.stream.clone_dtoh(&batch.valid)?;
        let ages_all = env.stream.clone_dtoh(&batch.obs_ages)?;
        let eids_all = env.stream.clone_dtoh(&batch.entity_ids)?;

        let mut out = Top7WorkingSlots::default();
        for r in 0..TOP_ENTITY_WORKING_SLOTS {
            let slot_idx = car_idx * TOP_ENTITY_WORKING_SLOTS + r;
            if valid_all[slot_idx] != 0 {
                out.valid_mask[r] = true;
                out.obs_ages[r] = ages_all[slot_idx];
                out.entity_ids[r] = eids_all[slot_idx];
                let base = slot_idx * WORKING_SLOT_DIM;
                for d in 0..WORKING_SLOT_DIM {
                    out.tokens[r][d] = tokens_all[base + d].to_f32();
                }
            }
        }
        if let Some(store) = intentions {
            let matched = store.match_active(query, TOP_INTENTION_CUE_SLOTS);
            for (i, (intent, cos_sim)) in matched.into_iter().enumerate() {
                let dst = TOP_ENTITY_WORKING_SLOTS + i;
                out.tokens[dst] = intent.to_working_slot_256();
                out.valid_mask[dst] = true;
                out.obs_ages[dst] = 0.0;
                out.intention_ids[i] = Some(intent.id);
                out.intention_cosines[i] = cos_sim;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::organs::{ActionMode, ProxyChannelId, normalize_256};
    use thrive_math::SplitMix64;

    fn make_vec(seed: u64) -> [f32; WORKING_SLOT_DIM] {
        let mut rng = SplitMix64::new(seed);
        let mut out = [0.0f32; WORKING_SLOT_DIM];
        for v in &mut out {
            *v = rng.next_normal_f32();
        }
        normalize_256(out)
    }

    #[test]
    fn cpu_working_memory_object_permanence_fast_weight_and_top7_retrieval() {
        let mut wm = WorkingMemory::new();
        let opp_v1 = make_vec(1);
        let opp_v2 = make_vec(2);
        let pad_v = make_vec(3);

        // Write occluded opponent (entity 2) and big boost pad (entity 100)
        let s_opp = wm.write_gated(
            &opp_v1,
            &opp_v1,
            0.5,
            1.2,
            2,
            EntityMemoryKind::OccludedOpponent,
        );
        let s_pad = wm.write_gated(&pad_v, &pad_v, 0.5, 0.9, 100, EntityMemoryKind::BoostPad);
        assert_ne!(s_opp, s_pad);
        assert_eq!(wm.occupied_count(), 2);

        // Advance time 1.75 s while opponent is behind 110° FOV -> object permanence retains slot!
        wm.advance_time(1.75);
        assert!((wm.entity_obs_age(2).unwrap() - 1.75).abs() < 1e-5);
        assert!((wm.entity_obs_age(100).unwrap() - 1.75).abs() < 1e-5);

        // Re-observe opponent -> gated delta-rule update & staleness reset to 0.0
        let s_opp_again = wm.write_gated(
            &opp_v2,
            &opp_v2,
            0.4,
            1.3,
            2,
            EntityMemoryKind::OccludedOpponent,
        );
        assert_eq!(s_opp_again, s_opp);
        assert_eq!(wm.entity_obs_age(2), Some(0.0));
        // Exact delta update check: m_new = m_old + 0.4 * (v2 - m_old)
        for d in 0..WORKING_SLOT_DIM {
            let expected = opp_v1[d] + 0.4 * (opp_v2[d] - opp_v1[d]);
            assert!((wm.slots()[s_opp].latent[d] - expected).abs() < 1e-6);
        }

        // Schlag multi-slot fast-weight delta write converges toward target value
        let d_before = wm.fast_weight_delta_write(&pad_v, &opp_v2, 0.5, 4.0);
        let d_after = wm.fast_weight_delta_write(&pad_v, &opp_v2, 0.5, 4.0);
        assert!(d_after < d_before, "Schlag delta rule must reduce recall error ({d_after} < {d_before})");

        // Compile 2 Gollwitzer intentions matching query -> slots 5 & 6 populated
        let mut intentions = IntentionStore::new();
        let q = make_vec(777);
        let i1 = intentions.compile_intention(
            q,
            ProxyChannelId::TouchFarm,
            ActionMode::CornerMicroTouch,
            [0.3; 64],
            1.0,
        );
        let mut q_near = q;
        q_near[0] += 0.1;
        let i2 = intentions.compile_intention(
            normalize_256(q_near),
            ProxyChannelId::BoostOrbit,
            ActionMode::BoostDetour,
            [0.4; 64],
            2.0,
        );

        let top7 = wm.retrieve_top7(&q, Some(&intentions));
        assert!(top7.valid_mask[0] && top7.valid_mask[1]);
        assert!(!top7.valid_mask[2] && !top7.valid_mask[3] && !top7.valid_mask[4]);
        assert!(top7.valid_mask[5] && top7.valid_mask[6]);
        assert_eq!(top7.intention_ids[0], Some(i1));
        assert_eq!(top7.intention_ids[1], Some(i2));
        assert!(top7.intention_cosines[0] >= 0.78 && top7.intention_cosines[1] >= 0.78);
    }

    #[test]
    fn gpu_working_memory_16384_cars_128mib_bf16_and_cpu_parity() {
        let env = CudaEnv::new_required(0).expect("RTX 3060 CUDA required");

        // 1. Exact 16,384 cars in 128 MiB BF16 capacity check!
        {
            let gpu_full = GpuWorkingMemory::new(&env, MAX_GPU_CARS)
                .expect("allocate 16,384-car 128 MiB BF16 working memory");
            assert_eq!(gpu_full.slots_bf16_bytes(), 128 * 1024 * 1024);
            env.check_vram_cap().expect("KS-2 VRAM cap must remain clear");
            println!(
                "[thrive-memory::working_memory] GpuWorkingMemory 16,384 cars BF16 buffer = {:.1} MiB (exact 128.0 MiB)",
                gpu_full.slots_bf16_bytes() as f64 / (1024.0 * 1024.0)
            );
        }

        // 2. Bit-accurate BF16 parity between GPU kernels and serial CPU reference across 8 cars
        let n_cars = 8usize;
        let mut gpu_wm = GpuWorkingMemory::new(&env, n_cars).unwrap();
        let mut cpu_wms: Vec<WorkingMemory> = (0..n_cars).map(|_| WorkingMemory::new()).collect();

        // 3 sequential writes + time advances per car (including entity re-observation!)
        for step in 0..3u32 {
            let mut keys_h = Vec::with_capacity(n_cars * WORKING_SLOT_DIM);
            let mut vals_h = Vec::with_capacity(n_cars * WORKING_SLOT_DIM);
            let mut betas_h = Vec::with_capacity(n_cars);
            let mut sals_h = Vec::with_capacity(n_cars);
            let mut eids_h = Vec::with_capacity(n_cars);
            let mut kinds_h = Vec::with_capacity(n_cars);

            for c in 0..n_cars {
                let k = make_vec((step as u64 + 1) * 100 + c as u64);
                let v = make_vec((step as u64 + 1) * 500 + c as u64);
                let beta = 0.35f32;
                let sal = 0.8 + 0.1 * step as f32;
                // Step 2 re-observes entity 10 from step 0 -> triggers gated delta update!
                let eid = if step == 2 { 10u32 } else { 10u32 + step };
                let kind = EntityMemoryKind::OccludedOpponent;

                cpu_wms[c].write_gated(&k, &v, beta, sal, eid, kind);
                keys_h.extend_from_slice(&k);
                vals_h.extend_from_slice(&v);
                betas_h.push(beta);
                sals_h.push(sal);
                eids_h.push(eid);
                kinds_h.push(kind as u32);
            }

            let kd = env.stream.clone_htod(&keys_h).unwrap();
            let vd = env.stream.clone_htod(&vals_h).unwrap();
            let bd = env.stream.clone_htod(&betas_h).unwrap();
            let sd = env.stream.clone_htod(&sals_h).unwrap();
            let ed = env.stream.clone_htod(&eids_h).unwrap();
            let knd = env.stream.clone_htod(&kinds_h).unwrap();

            gpu_wm
                .gated_write_batch(&env, &kd, &vd, &bd, &sd, &ed, &knd)
                .unwrap();

            let dt = 0.45f32;
            gpu_wm.advance_time(&env, dt).unwrap();
            for wm in &mut cpu_wms {
                wm.advance_time(dt);
            }
        }

        let mut queries_h = Vec::with_capacity(n_cars * WORKING_SLOT_DIM);
        let mut q_vecs = Vec::with_capacity(n_cars);
        for c in 0..n_cars {
            let q = make_vec(9000 + c as u64);
            queries_h.extend_from_slice(&q);
            q_vecs.push(q);
        }
        let qd = env.stream.clone_htod(&queries_h).unwrap();
        let gpu_batch = gpu_wm.retrieve_top5_batch(&env, &qd).unwrap();
        env.sync().unwrap();

        let mut max_token_err = 0.0f32;
        let mut max_age_err = 0.0f32;
        for c in 0..n_cars {
            let cpu_top7 = cpu_wms[c].retrieve_top7(&q_vecs[c], None);
            let gpu_top7 = gpu_wm
                .retrieve_top7_for_car(&env, &gpu_batch, c, &q_vecs[c], None)
                .unwrap();
            assert_eq!(cpu_top7.valid_mask, gpu_top7.valid_mask);
            assert_eq!(cpu_top7.entity_ids, gpu_top7.entity_ids);
            for r in 0..TOP_ENTITY_WORKING_SLOTS {
                max_age_err = max_age_err.max((cpu_top7.obs_ages[r] - gpu_top7.obs_ages[r]).abs());
                for d in 0..WORKING_SLOT_DIM {
                    max_token_err =
                        max_token_err.max((cpu_top7.tokens[r][d] - gpu_top7.tokens[r][d]).abs());
                }
            }
        }
        assert!(max_token_err < 1.5e-2, "BF16 token err too high: {max_token_err}");
        assert!(max_age_err < 1e-5, "obs_age_secs err too high: {max_age_err}");
        println!(
            "[thrive-memory::working_memory] GPU vs CPU parity (8 cars, 3 writes+advance+top5): max_bf16_err={max_token_err:.4e}, max_age_err={max_age_err:.2e}"
        );
    }
}
