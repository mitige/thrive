//! Pure-safe-Rust (`#![forbid(unsafe_code)]`) neural inference engine for all 24 clean `/home/yes/mech`
//! bots:
//! - Generic multi-layer `Linear + LayerNorm + (ReLU | LeakyReLU(0.01))` MLP actor (`shared_head`
//!   + `policy_head`, supporting both split `(SHARED_HEAD.lt, POLICY.lt)` — including auto-detecting
//!   swapped filenames — AND combined single-archive `.pt` files like `hehee/hehee_policy.pt`),
//! - Exact `GGL::AttentionModel` + 13-output `GGL-ContinuousV2` hybrid continuous+binary actor
//!   matching `NyxContinuos/test` and `despair-ai/src/nyx.rs`,
//! - Auto-infers ALL layer shapes purely from raw `/data/0..N` little-endian `f32` byte lengths
//!   without trusting broken `agent.py` wrappers or ever executing Python/pickle.

use crate::actions::{
    ActionMode, NUM_LOOKUP_ACTIONS, action_row_to_controls, decode_continuous_action,
    decode_discrete_logits, make_lookup_table_90, unmirror_action_x,
};
use crate::obs::{LegacyObsKind, LegacyObsState, push_legacy_obs};
use crate::security::{
    CorpusError, ModelSecurityReport, count_data_blobs, load_verified_clean_zip_entries,
    read_raw_f32_tensors_only_sanitized, read_tensor_blob,
};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use thrive_sim::{CarControls, EventSimWorld};

/// Supported hidden activation functions across the `/home/yes/mech` corpus.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ActivationKind {
    ReLU,
    LeakyReLU(f32),
}

impl ActivationKind {
    pub const LEAKY_DEFAULT: Self = Self::LeakyReLU(0.01);

    #[inline]
    pub fn negative_slope(self) -> f32 {
        match self {
            Self::ReLU => 0.0,
            Self::LeakyReLU(s) => s,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::ReLU => "relu",
            Self::LeakyReLU(_) => "leaky-relu(0.01)",
        }
    }
}

/// Output decision bundle produced by `CorpusModel::infer_controls`.
#[derive(Debug, Clone)]
pub struct BotDecision {
    pub action_idx: usize,
    pub raw_output: Vec<f32>,
    /// 8-float action row in native `RLBot` convention (stored as `prev_action` for next obs).
    pub rl_action_row: [f32; 8],
    /// Smooth continuous-equalized (or native continuous) action row in `RLBot` convention.
    pub rl_continuous_row: [f32; 8],
    /// Decoded `thrive-sim` `CarControls` (`pitch_thrive = -pitch_rl`).
    pub controls: CarControls,
    /// Top-1 softmax confidence (discrete) or mean binary gate sharpness (continuous).
    pub confidence: f32,
}

/// One `Linear(in_dim -> out_dim) -> LayerNorm(out_dim, eps=1e-5) -> (Leaky)ReLU` block.
#[derive(Clone)]
pub struct LinearLnActBlock {
    pub in_dim: usize,
    pub out_dim: usize,
    pub weight: Vec<f32>,    // [out_dim * in_dim] row-major
    pub bias: Vec<f32>,      // [out_dim]
    pub ln_weight: Vec<f32>, // [out_dim]
    pub ln_bias: Vec<f32>,   // [out_dim]
    pub leaky_slope: f32,    // 0.0 for ReLU, 0.01 for LeakyReLU
}

impl LinearLnActBlock {
    #[inline]
    pub fn compute_rows(
        in_dim: usize,
        weights: &[f32],
        biases: &[f32],
        input: &[f32],
        out_slice: &mut [f32],
    ) -> f64 {
        let chunks = in_dim / 8;
        let rem_start = chunks * 8;
        let x = &input[..in_dim];
        let mut partial_sum = 0.0_f64;
        for (row, out_val) in out_slice.iter_mut().enumerate() {
            let w = &weights[row * in_dim..(row + 1) * in_dim];
            let (mut s0, mut s1, mut s2, mut s3) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            let (mut s4, mut s5, mut s6, mut s7) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
            for (wc, xc) in w[..rem_start]
                .chunks_exact(8)
                .zip(x[..rem_start].chunks_exact(8))
            {
                s0 += wc[0] * xc[0];
                s1 += wc[1] * xc[1];
                s2 += wc[2] * xc[2];
                s3 += wc[3] * xc[3];
                s4 += wc[4] * xc[4];
                s5 += wc[5] * xc[5];
                s6 += wc[6] * xc[6];
                s7 += wc[7] * xc[7];
            }
            let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7)) + biases[row];
            for j in rem_start..in_dim {
                sum += w[j] * x[j];
            }
            *out_val = sum;
            partial_sum += sum as f64;
        }
        partial_sum
    }

    #[inline]
    fn compute_rows_batch(
        in_dim: usize,
        batch: usize,
        weights: &[f32],
        biases: &[f32],
        inputs: &[f32],
        out_flat: &mut [f32],
        sums: &mut [f64],
    ) {
        let rows = biases.len();
        sums.fill(0.0);
        if batch == 1 {
            sums[0] = Self::compute_rows(
                in_dim,
                weights,
                biases,
                &inputs[..in_dim],
                &mut out_flat[..rows],
            );
            return;
        }
        if batch > 4 {
            let mut offset = 0usize;
            while offset < batch {
                let sub = (batch - offset).min(4);
                Self::compute_rows_batch(
                    in_dim,
                    sub,
                    weights,
                    biases,
                    &inputs[offset * in_dim..(offset + sub) * in_dim],
                    &mut out_flat[offset * rows..(offset + sub) * rows],
                    &mut sums[offset..offset + sub],
                );
                offset += sub;
            }
            return;
        }

        let rem_start = (in_dim / 8) * 8;
        match batch {
            2 => {
                let x0 = &inputs[0..in_dim];
                let x1 = &inputs[in_dim..2 * in_dim];
                for row in 0..rows {
                    let w = &weights[row * in_dim..(row + 1) * in_dim];
                    let b = biases[row];
                    let (mut a00, mut a01, mut a02, mut a03, mut a04, mut a05, mut a06, mut a07) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let (mut a10, mut a11, mut a12, mut a13, mut a14, mut a15, mut a16, mut a17) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let mut k = 0;
                    while k < rem_start {
                        let (w0, w1, w2, w3, w4, w5, w6, w7) = (
                            w[k],
                            w[k + 1],
                            w[k + 2],
                            w[k + 3],
                            w[k + 4],
                            w[k + 5],
                            w[k + 6],
                            w[k + 7],
                        );
                        a00 += w0 * x0[k];
                        a01 += w1 * x0[k + 1];
                        a02 += w2 * x0[k + 2];
                        a03 += w3 * x0[k + 3];
                        a04 += w4 * x0[k + 4];
                        a05 += w5 * x0[k + 5];
                        a06 += w6 * x0[k + 6];
                        a07 += w7 * x0[k + 7];
                        a10 += w0 * x1[k];
                        a11 += w1 * x1[k + 1];
                        a12 += w2 * x1[k + 2];
                        a13 += w3 * x1[k + 3];
                        a14 += w4 * x1[k + 4];
                        a15 += w5 * x1[k + 5];
                        a16 += w6 * x1[k + 6];
                        a17 += w7 * x1[k + 7];
                        k += 8;
                    }
                    let mut s0 = ((a00 + a01) + (a02 + a03)) + ((a04 + a05) + (a06 + a07)) + b;
                    let mut s1 = ((a10 + a11) + (a12 + a13)) + ((a14 + a15) + (a16 + a17)) + b;
                    for j in rem_start..in_dim {
                        let wj = w[j];
                        s0 += wj * x0[j];
                        s1 += wj * x1[j];
                    }
                    out_flat[row] = s0;
                    out_flat[rows + row] = s1;
                    sums[0] += s0 as f64;
                    sums[1] += s1 as f64;
                }
            }
            3 => {
                let x0 = &inputs[0..in_dim];
                let x1 = &inputs[in_dim..2 * in_dim];
                let x2 = &inputs[2 * in_dim..3 * in_dim];
                for row in 0..rows {
                    let w = &weights[row * in_dim..(row + 1) * in_dim];
                    let b = biases[row];
                    let (mut a00, mut a01, mut a02, mut a03, mut a04, mut a05, mut a06, mut a07) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let (mut a10, mut a11, mut a12, mut a13, mut a14, mut a15, mut a16, mut a17) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let (mut a20, mut a21, mut a22, mut a23, mut a24, mut a25, mut a26, mut a27) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let mut k = 0;
                    while k < rem_start {
                        let (w0, w1, w2, w3, w4, w5, w6, w7) = (
                            w[k],
                            w[k + 1],
                            w[k + 2],
                            w[k + 3],
                            w[k + 4],
                            w[k + 5],
                            w[k + 6],
                            w[k + 7],
                        );
                        a00 += w0 * x0[k];
                        a01 += w1 * x0[k + 1];
                        a02 += w2 * x0[k + 2];
                        a03 += w3 * x0[k + 3];
                        a04 += w4 * x0[k + 4];
                        a05 += w5 * x0[k + 5];
                        a06 += w6 * x0[k + 6];
                        a07 += w7 * x0[k + 7];
                        a10 += w0 * x1[k];
                        a11 += w1 * x1[k + 1];
                        a12 += w2 * x1[k + 2];
                        a13 += w3 * x1[k + 3];
                        a14 += w4 * x1[k + 4];
                        a15 += w5 * x1[k + 5];
                        a16 += w6 * x1[k + 6];
                        a17 += w7 * x1[k + 7];
                        a20 += w0 * x2[k];
                        a21 += w1 * x2[k + 1];
                        a22 += w2 * x2[k + 2];
                        a23 += w3 * x2[k + 3];
                        a24 += w4 * x2[k + 4];
                        a25 += w5 * x2[k + 5];
                        a26 += w6 * x2[k + 6];
                        a27 += w7 * x2[k + 7];
                        k += 8;
                    }
                    let mut s0 = ((a00 + a01) + (a02 + a03)) + ((a04 + a05) + (a06 + a07)) + b;
                    let mut s1 = ((a10 + a11) + (a12 + a13)) + ((a14 + a15) + (a16 + a17)) + b;
                    let mut s2 = ((a20 + a21) + (a22 + a23)) + ((a24 + a25) + (a26 + a27)) + b;
                    for j in rem_start..in_dim {
                        let wj = w[j];
                        s0 += wj * x0[j];
                        s1 += wj * x1[j];
                        s2 += wj * x2[j];
                    }
                    out_flat[row] = s0;
                    out_flat[rows + row] = s1;
                    out_flat[2 * rows + row] = s2;
                    sums[0] += s0 as f64;
                    sums[1] += s1 as f64;
                    sums[2] += s2 as f64;
                }
            }
            4 => {
                let x0 = &inputs[0..in_dim];
                let x1 = &inputs[in_dim..2 * in_dim];
                let x2 = &inputs[2 * in_dim..3 * in_dim];
                let x3 = &inputs[3 * in_dim..4 * in_dim];
                for row in 0..rows {
                    let w = &weights[row * in_dim..(row + 1) * in_dim];
                    let b = biases[row];
                    let (mut a00, mut a01, mut a02, mut a03, mut a04, mut a05, mut a06, mut a07) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let (mut a10, mut a11, mut a12, mut a13, mut a14, mut a15, mut a16, mut a17) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let (mut a20, mut a21, mut a22, mut a23, mut a24, mut a25, mut a26, mut a27) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let (mut a30, mut a31, mut a32, mut a33, mut a34, mut a35, mut a36, mut a37) =
                        (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
                    let mut k = 0;
                    while k < rem_start {
                        let (w0, w1, w2, w3, w4, w5, w6, w7) = (
                            w[k],
                            w[k + 1],
                            w[k + 2],
                            w[k + 3],
                            w[k + 4],
                            w[k + 5],
                            w[k + 6],
                            w[k + 7],
                        );
                        a00 += w0 * x0[k];
                        a01 += w1 * x0[k + 1];
                        a02 += w2 * x0[k + 2];
                        a03 += w3 * x0[k + 3];
                        a04 += w4 * x0[k + 4];
                        a05 += w5 * x0[k + 5];
                        a06 += w6 * x0[k + 6];
                        a07 += w7 * x0[k + 7];
                        a10 += w0 * x1[k];
                        a11 += w1 * x1[k + 1];
                        a12 += w2 * x1[k + 2];
                        a13 += w3 * x1[k + 3];
                        a14 += w4 * x1[k + 4];
                        a15 += w5 * x1[k + 5];
                        a16 += w6 * x1[k + 6];
                        a17 += w7 * x1[k + 7];
                        a20 += w0 * x2[k];
                        a21 += w1 * x2[k + 1];
                        a22 += w2 * x2[k + 2];
                        a23 += w3 * x2[k + 3];
                        a24 += w4 * x2[k + 4];
                        a25 += w5 * x2[k + 5];
                        a26 += w6 * x2[k + 6];
                        a27 += w7 * x2[k + 7];
                        a30 += w0 * x3[k];
                        a31 += w1 * x3[k + 1];
                        a32 += w2 * x3[k + 2];
                        a33 += w3 * x3[k + 3];
                        a34 += w4 * x3[k + 4];
                        a35 += w5 * x3[k + 5];
                        a36 += w6 * x3[k + 6];
                        a37 += w7 * x3[k + 7];
                        k += 8;
                    }
                    let mut s0 = ((a00 + a01) + (a02 + a03)) + ((a04 + a05) + (a06 + a07)) + b;
                    let mut s1 = ((a10 + a11) + (a12 + a13)) + ((a14 + a15) + (a16 + a17)) + b;
                    let mut s2 = ((a20 + a21) + (a22 + a23)) + ((a24 + a25) + (a26 + a27)) + b;
                    let mut s3 = ((a30 + a31) + (a32 + a33)) + ((a34 + a35) + (a36 + a37)) + b;
                    for j in rem_start..in_dim {
                        let wj = w[j];
                        s0 += wj * x0[j];
                        s1 += wj * x1[j];
                        s2 += wj * x2[j];
                        s3 += wj * x3[j];
                    }
                    out_flat[row] = s0;
                    out_flat[rows + row] = s1;
                    out_flat[2 * rows + row] = s2;
                    out_flat[3 * rows + row] = s3;
                    sums[0] += s0 as f64;
                    sums[1] += s1 as f64;
                    sums[2] += s2 as f64;
                    sums[3] += s3 as f64;
                }
            }
            _ => unreachable!(),
        }
    }
}

/// Process-wide zero-churn persistent GEMM worker pool (`#![forbid(unsafe_code)]`).
struct GemvShared {
    generation: u64,
    shutdown: bool,
    block: Option<Arc<LinearLnActBlock>>,
    input: Vec<f32>,
    input_len: usize,
    batch_size: usize,
    chunk_outputs: Vec<Vec<f32>>,
    chunk_sums: Vec<Vec<f64>>,
    completed_workers: usize,
}

struct GemvSync {
    state: Mutex<GemvShared>,
    start_cv: Condvar,
    done_cv: Condvar,
}

pub(crate) struct PersistentGemvPool {
    num_threads: usize,
    helper_count: usize,
    run_lock: Mutex<()>,
    sync: Arc<GemvSync>,
    workers: Vec<JoinHandle<()>>,
    c0_scratch: Mutex<Vec<f32>>,
}

impl PersistentGemvPool {
    pub(crate) fn shared() -> &'static Self {
        static SHARED_POOL: OnceLock<PersistentGemvPool> = OnceLock::new();
        SHARED_POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let num_threads = thread::available_parallelism()
            .map(|n| n.get() / 2)
            .unwrap_or(4)
            .clamp(2, 6);
        let helper_count = num_threads - 1;
        let init_chunk_rows = 2048usize.div_ceil(num_threads);
        let sync = Arc::new(GemvSync {
            state: Mutex::new(GemvShared {
                generation: 0,
                shutdown: false,
                block: None,
                input: vec![0.0; 2048 * 4],
                input_len: 0,
                batch_size: 1,
                chunk_outputs: (0..helper_count)
                    .map(|_| vec![0.0; init_chunk_rows * 4])
                    .collect(),
                chunk_sums: (0..helper_count).map(|_| vec![0.0; 4]).collect(),
                completed_workers: 0,
            }),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(helper_count);
        for worker_idx in 0..helper_count {
            let sy = Arc::clone(&sync);
            let total_threads = num_threads;
            let total_helpers = helper_count;
            let h = thread::Builder::new()
                .name(format!("thrive-corpus-gemv-{}", worker_idx + 1))
                .spawn(move || {
                    let mut seen_gen = 0u64;
                    let mut local_out = vec![0.0_f32; init_chunk_rows * 4];
                    let mut local_in = vec![0.0_f32; 2048 * 4];
                    let mut local_sums = vec![0.0_f64; 4];
                    loop {
                        let (block, in_len, batch, cur_gen) = {
                            let mut guard = sy.state.lock().unwrap_or_else(|e| e.into_inner());
                            while !guard.shutdown && guard.generation == seen_gen {
                                guard = sy.start_cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            if guard.shutdown {
                                break;
                            }
                            let blk = guard.block.clone().expect("block set before notify");
                            let ilen = guard.input_len;
                            let bsz = guard.batch_size;
                            let total_in = ilen * bsz;
                            if local_in.len() < total_in {
                                local_in.resize(total_in, 0.0);
                            }
                            local_in[..total_in].copy_from_slice(&guard.input[..total_in]);
                            (blk, ilen, bsz, guard.generation)
                        };
                        seen_gen = cur_gen;

                        let chunk_rows = block.out_dim.div_ceil(total_threads);
                        let row_start = (worker_idx + 1) * chunk_rows;
                        let row_end = (row_start + chunk_rows).min(block.out_dim);
                        let rows = row_end.saturating_sub(row_start);
                        let out_total = rows * batch;
                        if local_out.len() < out_total {
                            local_out.resize(out_total, 0.0);
                        }
                        if local_sums.len() < batch {
                            local_sums.resize(batch, 0.0);
                        }
                        if rows > 0 {
                            let w_slice = &block.weight[row_start * in_len..row_end * in_len];
                            let b_slice = &block.bias[row_start..row_end];
                            LinearLnActBlock::compute_rows_batch(
                                in_len,
                                batch,
                                w_slice,
                                b_slice,
                                &local_in[..in_len * batch],
                                &mut local_out[..out_total],
                                &mut local_sums[..batch],
                            );
                        } else {
                            local_sums[..batch].fill(0.0);
                        }

                        let mut guard = sy.state.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.chunk_outputs[worker_idx].len() < out_total {
                            guard.chunk_outputs[worker_idx].resize(out_total, 0.0);
                        }
                        guard.chunk_outputs[worker_idx][..out_total]
                            .copy_from_slice(&local_out[..out_total]);
                        if guard.chunk_sums[worker_idx].len() < batch {
                            guard.chunk_sums[worker_idx].resize(batch, 0.0);
                        }
                        guard.chunk_sums[worker_idx][..batch]
                            .copy_from_slice(&local_sums[..batch]);
                        guard.completed_workers += 1;
                        if guard.completed_workers == total_helpers {
                            sy.done_cv.notify_one();
                        }
                    }
                })
                .expect("spawn persistent gemv worker");
            workers.push(h);
        }

        Self {
            num_threads,
            helper_count,
            run_lock: Mutex::new(()),
            sync,
            workers,
            c0_scratch: Mutex::new(vec![0.0; init_chunk_rows * 4]),
        }
    }

    pub(crate) fn forward_block_batch(
        &self,
        block: &Arc<LinearLnActBlock>,
        batch: usize,
        input: &[f32],
        output: &mut [f32],
    ) {
        let in_dim = block.in_dim;
        let out_dim = block.out_dim;
        debug_assert_eq!(input.len(), batch * in_dim);
        debug_assert_eq!(output.len(), batch * out_dim);

        let mut total_sums = [0.0_f64; 16];
        let mut sums_fallback = if batch > 16 {
            vec![0.0_f64; batch]
        } else {
            Vec::new()
        };
        let sums_slice: &mut [f64] = if batch <= 16 {
            &mut total_sums[..batch]
        } else {
            &mut sums_fallback[..batch]
        };

        if out_dim >= 512 && in_dim >= 128 {
            let _run_guard = self.run_lock.lock().unwrap_or_else(|e| e.into_inner());
            let chunk_rows = out_dim.div_ceil(self.num_threads);
            let total_in = batch * in_dim;
            {
                let mut guard = self.sync.state.lock().unwrap_or_else(|e| e.into_inner());
                if guard.input.len() < total_in {
                    guard.input.resize(total_in, 0.0);
                }
                guard.input[..total_in].copy_from_slice(input);
                guard.input_len = in_dim;
                guard.batch_size = batch;
                guard.block = Some(Arc::clone(block));
                guard.completed_workers = 0;
                guard.generation = guard.generation.wrapping_add(1);
                self.sync.start_cv.notify_all();
            }

            let r0 = chunk_rows.min(out_dim);
            {
                let mut c0_guard = self.c0_scratch.lock().unwrap_or_else(|e| e.into_inner());
                let need = batch * r0;
                if c0_guard.len() < need {
                    c0_guard.resize(need, 0.0);
                }
                LinearLnActBlock::compute_rows_batch(
                    in_dim,
                    batch,
                    &block.weight[0..r0 * in_dim],
                    &block.bias[0..r0],
                    input,
                    &mut c0_guard[..need],
                    sums_slice,
                );
                for b in 0..batch {
                    output[b * out_dim..b * out_dim + r0]
                        .copy_from_slice(&c0_guard[b * r0..(b + 1) * r0]);
                }
            }

            let mut guard = self.sync.state.lock().unwrap_or_else(|e| e.into_inner());
            while guard.completed_workers < self.helper_count {
                guard = self
                    .sync
                    .done_cv
                    .wait(guard)
                    .unwrap_or_else(|e| e.into_inner());
            }
            for w in 0..self.helper_count {
                let row_start = (w + 1) * chunk_rows;
                let row_end = (row_start + chunk_rows).min(out_dim);
                let rows = row_end.saturating_sub(row_start);
                if rows > 0 {
                    for b in 0..batch {
                        let src = &guard.chunk_outputs[w][b * rows..(b + 1) * rows];
                        output[b * out_dim + row_start..b * out_dim + row_end].copy_from_slice(src);
                        sums_slice[b] += guard.chunk_sums[w][b];
                    }
                }
            }
            guard.block = None;
        } else {
            LinearLnActBlock::compute_rows_batch(
                in_dim,
                batch,
                &block.weight,
                &block.bias,
                input,
                output,
                sums_slice,
            );
        }

        // Per-sample LayerNorm(eps = 1e-5) + (Leaky)ReLU
        let slope = block.leaky_slope;
        for b in 0..batch {
            let slice = &mut output[b * out_dim..(b + 1) * out_dim];
            let mean = (sums_slice[b] / out_dim as f64) as f32;
            let mut var_acc = 0.0_f64;
            for &v in slice.iter() {
                let d = (v - mean) as f64;
                var_acc += d * d;
            }
            let inv_std = 1.0 / ((var_acc / out_dim as f64) as f32 + 1e-5).sqrt();
            if slope == 0.0 {
                for i in 0..out_dim {
                    let normed = (slice[i] - mean) * inv_std * block.ln_weight[i] + block.ln_bias[i];
                    slice[i] = normed.max(0.0);
                }
            } else {
                for i in 0..out_dim {
                    let normed = (slice[i] - mean) * inv_std * block.ln_weight[i] + block.ln_bias[i];
                    slice[i] = if normed >= 0.0 { normed } else { normed * slope };
                }
            }
        }
    }
}

impl Drop for PersistentGemvPool {
    fn drop(&mut self) {
        {
            let mut guard = self.sync.state.lock().unwrap_or_else(|e| e.into_inner());
            guard.shutdown = true;
            guard.generation = guard.generation.wrapping_add(1);
            self.sync.start_cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[inline]
fn layer_norm_1d(input: &[f32], weight: &[f32], bias: &[f32], output: &mut [f32]) {
    let n = input.len();
    let mut sum = 0.0_f64;
    for &v in input {
        sum += v as f64;
    }
    let mean = (sum / n as f64) as f32;
    let mut var_sum = 0.0_f64;
    for &v in input {
        let d = (v - mean) as f64;
        var_sum += d * d;
    }
    let inv_std = 1.0_f32 / ((var_sum / n as f64) as f32 + 1e-5).sqrt();
    for i in 0..n {
        output[i] = (input[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

#[inline]
fn forward_ln_act_1d(block: &LinearLnActBlock, input: &[f32], output: &mut [f32]) {
    let mean_acc =
        LinearLnActBlock::compute_rows(block.in_dim, &block.weight, &block.bias, input, output);
    let mean = (mean_acc / block.out_dim as f64) as f32;
    let mut var_acc = 0.0_f64;
    for &v in output.iter() {
        let d = (v - mean) as f64;
        var_acc += d * d;
    }
    let inv_std = 1.0_f32 / ((var_acc / block.out_dim as f64) as f32 + 1e-5).sqrt();
    let slope = block.leaky_slope;
    if slope == 0.0 {
        for i in 0..block.out_dim {
            let normed = (output[i] - mean) * inv_std * block.ln_weight[i] + block.ln_bias[i];
            output[i] = normed.max(0.0);
        }
    } else {
        for i in 0..block.out_dim {
            let normed = (output[i] - mean) * inv_std * block.ln_weight[i] + block.ln_bias[i];
            output[i] = if normed >= 0.0 { normed } else { normed * slope };
        }
    }
}

/// Pre-LN Cross-Attention + FFN `RefinementBlock` from `GGL-ContinuousV2 + Attention` (`NyxContinuos/test`).
#[derive(Clone)]
pub struct AttentionRefinementBlock {
    pub ff_dim: usize,
    pub v_weight: Vec<f32>,   // [dim * dim]
    pub v_bias: Vec<f32>,     // [dim]
    pub out_proj_w: Vec<f32>, // [dim * dim]
    pub out_proj_b: Vec<f32>, // [dim]
    pub linear1_w: Vec<f32>,  // [ff_dim * dim]
    pub linear1_b: Vec<f32>,  // [ff_dim]
    pub linear2_w: Vec<f32>,  // [dim * ff_dim]
    pub linear2_b: Vec<f32>,  // [dim]
    pub norm_kv_w: Vec<f32>,  // [dim]
    pub norm_kv_b: Vec<f32>,  // [dim]
    pub norm_ff_w: Vec<f32>,  // [dim]
    pub norm_ff_b: Vec<f32>,  // [dim]
}

/// Pre-LN `ThinkBlock` (`dim -> think_dim -> dim` residual MLP).
#[derive(Clone)]
pub struct AttentionThinkBlock {
    pub think_dim: usize,
    pub expand_w: Vec<f32>,   // [think_dim * dim]
    pub expand_b: Vec<f32>,   // [think_dim]
    pub contract_w: Vec<f32>, // [dim * think_dim]
    pub contract_b: Vec<f32>, // [dim]
    pub norm_w: Vec<f32>,     // [dim]
    pub norm_b: Vec<f32>,     // [dim]
}

/// Exact pure-safe-Rust `GGL::AttentionModel` matching `NyxContinuos/test/SHARED_HEAD.lt`.
#[derive(Clone)]
pub struct AttentionSharedHead {
    pub obs_size: usize,
    pub dim: usize,
    pub query_preprocess: LinearLnActBlock,
    pub kv_preprocess: LinearLnActBlock,
    pub refinement_blocks: Vec<AttentionRefinementBlock>,
    pub think_blocks: Vec<AttentionThinkBlock>,
    pub postprocess: Option<(Vec<f32>, Vec<f32>)>,
    scratch_q: Vec<f32>,
    scratch_kv: Vec<f32>,
    scratch_d1: Vec<f32>,
    scratch_d2: Vec<f32>,
    scratch_inner: Vec<f32>,
}

impl AttentionSharedHead {
    fn set_activation(&mut self, slope: f32) {
        self.query_preprocess.leaky_slope = slope;
        self.kv_preprocess.leaky_slope = slope;
    }

    fn forward_batch(&mut self, batch: usize, flat_obs: &[f32], out_flat: &mut [f32]) {
        let d = self.dim;
        for b in 0..batch {
            let x = &flat_obs[b * self.obs_size..(b + 1) * self.obs_size];
            forward_ln_act_1d(&self.query_preprocess, x, &mut self.scratch_q);
            forward_ln_act_1d(&self.kv_preprocess, x, &mut self.scratch_kv);

            for (refine, think) in self
                .refinement_blocks
                .iter()
                .zip(self.think_blocks.iter())
            {
                // 1. Pre-LN cross-attention (seq_len=1 => softmax([q·k/sqrt(d)]) = [1.0] identically)
                layer_norm_1d(
                    &self.scratch_kv,
                    &refine.norm_kv_w,
                    &refine.norm_kv_b,
                    &mut self.scratch_d1,
                );
                let _ = LinearLnActBlock::compute_rows(
                    d,
                    &refine.v_weight,
                    &refine.v_bias,
                    &self.scratch_d1,
                    &mut self.scratch_d2,
                );
                let _ = LinearLnActBlock::compute_rows(
                    d,
                    &refine.out_proj_w,
                    &refine.out_proj_b,
                    &self.scratch_d2,
                    &mut self.scratch_d1,
                );
                for i in 0..d {
                    self.scratch_q[i] += self.scratch_d1[i];
                }

                // 2. Pre-LN FFN
                layer_norm_1d(
                    &self.scratch_q,
                    &refine.norm_ff_w,
                    &refine.norm_ff_b,
                    &mut self.scratch_d1,
                );
                let ff = refine.ff_dim;
                let _ = LinearLnActBlock::compute_rows(
                    d,
                    &refine.linear1_w,
                    &refine.linear1_b,
                    &self.scratch_d1,
                    &mut self.scratch_inner[..ff],
                );
                for v in &mut self.scratch_inner[..ff] {
                    *v = v.max(0.0);
                }
                let _ = LinearLnActBlock::compute_rows(
                    ff,
                    &refine.linear2_w,
                    &refine.linear2_b,
                    &self.scratch_inner[..ff],
                    &mut self.scratch_d2,
                );
                for i in 0..d {
                    self.scratch_q[i] += self.scratch_d2[i];
                }

                // 3. Pre-LN ThinkBlock
                layer_norm_1d(
                    &self.scratch_q,
                    &think.norm_w,
                    &think.norm_b,
                    &mut self.scratch_d1,
                );
                let td = think.think_dim;
                let _ = LinearLnActBlock::compute_rows(
                    d,
                    &think.expand_w,
                    &think.expand_b,
                    &self.scratch_d1,
                    &mut self.scratch_inner[..td],
                );
                for v in &mut self.scratch_inner[..td] {
                    *v = v.max(0.0);
                }
                let _ = LinearLnActBlock::compute_rows(
                    td,
                    &think.contract_w,
                    &think.contract_b,
                    &self.scratch_inner[..td],
                    &mut self.scratch_d2,
                );
                for i in 0..d {
                    self.scratch_q[i] += self.scratch_d2[i];
                }
            }

            let dst = &mut out_flat[b * d..(b + 1) * d];
            if let Some((pw, pb)) = &self.postprocess {
                let _ = LinearLnActBlock::compute_rows(d, pw, pb, &self.scratch_q, dst);
            } else {
                dst.copy_from_slice(&self.scratch_q);
            }
        }
    }
}

#[derive(Clone)]
enum SharedTrunk {
    Mlp(Vec<Arc<LinearLnActBlock>>),
    Attention(AttentionSharedHead),
}

impl SharedTrunk {
    fn obs_dim(&self) -> usize {
        match self {
            Self::Mlp(blocks) => blocks[0].in_dim,
            Self::Attention(a) => a.obs_size,
        }
    }

    fn out_dim(&self) -> usize {
        match self {
            Self::Mlp(blocks) => blocks.last().map(|b| b.out_dim).unwrap_or(0),
            Self::Attention(a) => a.dim,
        }
    }

    fn max_hidden(&self) -> usize {
        match self {
            Self::Mlp(blocks) => blocks.iter().map(|b| b.out_dim).max().unwrap_or(256),
            Self::Attention(a) => a.dim,
        }
    }

    fn is_attention(&self) -> bool {
        matches!(self, Self::Attention(_))
    }
}

/// Output policy head inferred from the final Linear layer of `POLICY.lt` / combined `.pt`.
#[derive(Clone)]
pub enum PolicyHead {
    DiscreteLookup90 {
        in_dim: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    },
    NativeContinuous {
        in_dim: usize,
        out_dim: usize,
        weight: Vec<f32>,
        bias: Vec<f32>,
    },
}

impl PolicyHead {
    pub fn out_dim(&self) -> usize {
        match self {
            Self::DiscreteLookup90 { .. } => NUM_LOOKUP_ACTIONS,
            Self::NativeContinuous { out_dim, .. } => *out_dim,
        }
    }

    pub fn is_native_continuous(&self) -> bool {
        matches!(self, Self::NativeContinuous { .. })
    }
}

fn is_attention_pickle(entries: &HashMap<String, Vec<u8>>) -> bool {
    entries.iter().any(|(name, bytes)| {
        if !name.ends_with("data.pkl") {
            return false;
        }
        let txt = String::from_utf8_lossy(bytes);
        txt.contains("queryPreprocess")
            && txt.contains("refinementBlocks")
            && txt.contains("thinkBlocks")
    })
}

fn load_attention_shared_head(
    entries: &HashMap<String, Vec<u8>>,
    sh_blobs: usize,
    leaky_slope: f32,
    param_count: &mut usize,
) -> Result<AttentionSharedHead, CorpusError> {
    let (num_blocks, has_post) = if sh_blobs >= 28 && (sh_blobs - 8) % 20 == 0 {
        ((sh_blobs - 8) / 20, false)
    } else if sh_blobs >= 30 && (sh_blobs - 10) % 20 == 0 {
        ((sh_blobs - 10) / 20, true)
    } else {
        return Err(CorpusError::ShapeMismatch(format!(
            "AttentionModel SHARED_HEAD has unexpected blob count {sh_blobs}"
        )));
    };

    let read_pre = |base: usize, pc: &mut usize| -> Result<LinearLnActBlock, CorpusError> {
        let weight = read_tensor_blob(entries, base)?;
        let bias = read_tensor_blob(entries, base + 1)?;
        let ln_weight = read_tensor_blob(entries, base + 2)?;
        let ln_bias = read_tensor_blob(entries, base + 3)?;
        let out_dim = bias.len();
        if out_dim == 0
            || ln_weight.len() != out_dim
            || ln_bias.len() != out_dim
            || weight.len() % out_dim != 0
        {
            return Err(CorpusError::ShapeMismatch(format!(
                "AttentionModel preprocess block @{base} shape mismatch"
            )));
        }
        let in_dim = weight.len() / out_dim;
        *pc += weight.len() + bias.len() + ln_weight.len() + ln_bias.len();
        Ok(LinearLnActBlock {
            in_dim,
            out_dim,
            weight,
            bias,
            ln_weight,
            ln_bias,
            leaky_slope,
        })
    };

    let query_preprocess = read_pre(0, param_count)?;
    let kv_preprocess = read_pre(4, param_count)?;
    let obs_size = query_preprocess.in_dim;
    let dim = query_preprocess.out_dim;
    if kv_preprocess.in_dim != obs_size || kv_preprocess.out_dim != dim {
        return Err(CorpusError::ShapeMismatch(format!(
            "AttentionModel query ({obs_size}->{dim}) and kv ({}->{}) mismatch",
            kv_preprocess.in_dim, kv_preprocess.out_dim
        )));
    }

    let mut max_inner = dim;
    let mut refinement_blocks = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let base = 8 + b * 14;
        let in_proj_w = read_tensor_blob(entries, base)?;
        let in_proj_b = read_tensor_blob(entries, base + 1)?;
        let out_proj_w = read_tensor_blob(entries, base + 2)?;
        let out_proj_b = read_tensor_blob(entries, base + 3)?;
        let linear1_w = read_tensor_blob(entries, base + 4)?;
        let linear1_b = read_tensor_blob(entries, base + 5)?;
        let linear2_w = read_tensor_blob(entries, base + 6)?;
        let linear2_b = read_tensor_blob(entries, base + 7)?;
        let norm_q_w = read_tensor_blob(entries, base + 8)?;
        let norm_q_b = read_tensor_blob(entries, base + 9)?;
        let norm_kv_w = read_tensor_blob(entries, base + 10)?;
        let norm_kv_b = read_tensor_blob(entries, base + 11)?;
        let norm_ff_w = read_tensor_blob(entries, base + 12)?;
        let norm_ff_b = read_tensor_blob(entries, base + 13)?;

        let ff_dim = linear1_b.len();
        if in_proj_w.len() != 3 * dim * dim
            || in_proj_b.len() != 3 * dim
            || out_proj_w.len() != dim * dim
            || out_proj_b.len() != dim
            || linear1_w.len() != ff_dim * dim
            || linear2_w.len() != dim * ff_dim
            || linear2_b.len() != dim
            || norm_q_w.len() != dim
            || norm_q_b.len() != dim
            || norm_kv_w.len() != dim
            || norm_kv_b.len() != dim
            || norm_ff_w.len() != dim
            || norm_ff_b.len() != dim
        {
            return Err(CorpusError::ShapeMismatch(format!(
                "AttentionModel refinementBlock.{b} shape mismatch (dim={dim}, ff_dim={ff_dim})"
            )));
        }
        *param_count += in_proj_w.len()
            + in_proj_b.len()
            + out_proj_w.len()
            + out_proj_b.len()
            + linear1_w.len()
            + linear1_b.len()
            + linear2_w.len()
            + linear2_b.len()
            + norm_q_w.len()
            + norm_q_b.len()
            + norm_kv_w.len()
            + norm_kv_b.len()
            + norm_ff_w.len()
            + norm_ff_b.len();

        let v_weight = in_proj_w[2 * dim * dim..3 * dim * dim].to_vec();
        let v_bias = in_proj_b[2 * dim..3 * dim].to_vec();
        max_inner = max_inner.max(ff_dim);

        refinement_blocks.push(AttentionRefinementBlock {
            ff_dim,
            v_weight,
            v_bias,
            out_proj_w,
            out_proj_b,
            linear1_w,
            linear1_b,
            linear2_w,
            linear2_b,
            norm_kv_w,
            norm_kv_b,
            norm_ff_w,
            norm_ff_b,
        });
    }

    let think_base = 8 + num_blocks * 14;
    let mut think_blocks = Vec::with_capacity(num_blocks);
    for b in 0..num_blocks {
        let base = think_base + b * 6;
        let expand_w = read_tensor_blob(entries, base)?;
        let expand_b = read_tensor_blob(entries, base + 1)?;
        let contract_w = read_tensor_blob(entries, base + 2)?;
        let contract_b = read_tensor_blob(entries, base + 3)?;
        let norm_w = read_tensor_blob(entries, base + 4)?;
        let norm_b = read_tensor_blob(entries, base + 5)?;
        let think_dim = expand_b.len();
        if expand_w.len() != think_dim * dim
            || contract_w.len() != dim * think_dim
            || contract_b.len() != dim
            || norm_w.len() != dim
            || norm_b.len() != dim
        {
            return Err(CorpusError::ShapeMismatch(format!(
                "AttentionModel thinkBlock.{b} shape mismatch (dim={dim}, think_dim={think_dim})"
            )));
        }
        *param_count += expand_w.len()
            + expand_b.len()
            + contract_w.len()
            + contract_b.len()
            + norm_w.len()
            + norm_b.len();
        max_inner = max_inner.max(think_dim);
        think_blocks.push(AttentionThinkBlock {
            think_dim,
            expand_w,
            expand_b,
            contract_w,
            contract_b,
            norm_w,
            norm_b,
        });
    }

    let postprocess = if has_post {
        let base = 8 + num_blocks * 20;
        let pw = read_tensor_blob(entries, base)?;
        let pb = read_tensor_blob(entries, base + 1)?;
        if pw.len() != dim * dim || pb.len() != dim {
            return Err(CorpusError::ShapeMismatch(format!(
                "AttentionModel postprocess shape mismatch (w={}, b={}, dim={dim})",
                pw.len(),
                pb.len()
            )));
        }
        *param_count += pw.len() + pb.len();
        Some((pw, pb))
    } else {
        None
    };

    Ok(AttentionSharedHead {
        obs_size,
        dim,
        query_preprocess,
        kv_preprocess,
        refinement_blocks,
        think_blocks,
        postprocess,
        scratch_q: vec![0.0; dim],
        scratch_kv: vec![0.0; dim],
        scratch_d1: vec![0.0; dim],
        scratch_d2: vec![0.0; dim],
        scratch_inner: vec![0.0; max_inner],
    })
}

fn load_dynamic_ln_blocks(
    entries: &HashMap<String, Vec<u8>>,
    start_blob: usize,
    block_count: usize,
    leaky_slope: f32,
    param_count: &mut usize,
) -> Result<Vec<Arc<LinearLnActBlock>>, CorpusError> {
    let mut blocks = Vec::with_capacity(block_count);
    let mut prev_out: Option<usize> = None;
    for b in 0..block_count {
        let base = start_blob + b * 4;
        let weight = read_tensor_blob(entries, base)?;
        let bias = read_tensor_blob(entries, base + 1)?;
        let ln_weight = read_tensor_blob(entries, base + 2)?;
        let ln_bias = read_tensor_blob(entries, base + 3)?;
        let out_dim = bias.len();
        if out_dim == 0
            || ln_weight.len() != out_dim
            || ln_bias.len() != out_dim
            || weight.len() % out_dim != 0
        {
            return Err(CorpusError::ShapeMismatch(format!(
                "block {b} (blob {base}) inconsistent tensor shapes: w={} b={} ln_w={} ln_b={}",
                weight.len(),
                bias.len(),
                ln_weight.len(),
                ln_bias.len()
            )));
        }
        let in_dim = weight.len() / out_dim;
        if let Some(prev) = prev_out
            && prev != in_dim
        {
            return Err(CorpusError::ShapeMismatch(format!(
                "block {b} in_dim ({in_dim}) != previous block out_dim ({prev})"
            )));
        }
        prev_out = Some(out_dim);
        *param_count += weight.len() + bias.len() + ln_weight.len() + ln_bias.len();
        blocks.push(Arc::new(LinearLnActBlock {
            in_dim,
            out_dim,
            weight,
            bias,
            ln_weight,
            ln_bias,
            leaky_slope,
        }));
    }
    Ok(blocks)
}

/// Complete pure-safe-Rust neural inference model for any clean `/home/yes/mech` bot.
#[derive(Clone)]
pub struct CorpusModel {
    shared_trunk: SharedTrunk,
    policy_blocks: Vec<Arc<LinearLnActBlock>>,
    head: PolicyHead,
    lookup_table: [[f32; 8]; NUM_LOOKUP_ACTIONS],
    pub obs_dim: usize,
    pub obs_kind: LegacyObsKind,
    pub activation: ActivationKind,
    pub max_hidden: usize,
    pub security_report: ModelSecurityReport,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
}

impl CorpusModel {
    /// Load a split `(SHARED_HEAD.lt, POLICY.lt)` checkpoint safely with `KS-6` quarantine gate
    /// and automatic swap detection (e.g. root `/home/yes/mech/{POLICY.lt, SHARED_HEAD.lt}`).
    pub fn load_split(
        shared_head_path: &Path,
        policy_path: &Path,
        activation: ActivationKind,
    ) -> Result<Self, CorpusError> {
        let (sha_a, entries_a) = load_verified_clean_zip_entries(shared_head_path)?;
        let (sha_b, entries_b) = load_verified_clean_zip_entries(policy_path)?;

        let blobs_a = count_data_blobs(&entries_a);
        let blobs_b = count_data_blobs(&entries_b);
        let a_is_attn = is_attention_pickle(&entries_a);
        let b_is_attn = is_attention_pickle(&entries_b);

        // Detect swapped SHARED_HEAD.lt / POLICY.lt archives purely by tensor structure:
        // Policy has 4*k + 2 blobs (ending in Linear -> out_dim); MLP SharedHead has 4*k blobs.
        let a_looks_like_policy = !a_is_attn && blobs_a >= 6 && (blobs_a - 2) % 4 == 0;
        let b_looks_like_shared = b_is_attn || (blobs_b >= 4 && blobs_b % 4 == 0);
        let swapped = a_looks_like_policy && b_looks_like_shared;

        let (sh_path, po_path, sh_sha, po_sha, sh_entries, po_entries, sh_blobs, po_blobs, is_attn) =
            if swapped {
                (
                    policy_path,
                    shared_head_path,
                    sha_b,
                    sha_a,
                    entries_b,
                    entries_a,
                    blobs_b,
                    blobs_a,
                    b_is_attn,
                )
            } else {
                (
                    shared_head_path,
                    policy_path,
                    sha_a,
                    sha_b,
                    entries_a,
                    entries_b,
                    blobs_a,
                    blobs_b,
                    a_is_attn,
                )
            };

        let mut report = ModelSecurityReport {
            pickle_executed: false,
            pickle_stripped: false,
            pickle_threats_detected: Vec::new(),
            shared_head_path: sh_path.display().to_string(),
            policy_path: po_path.display().to_string(),
            shared_head_sha256: sh_sha,
            policy_sha256: po_sha,
            parameter_count: 0,
            quarantined: false,
        };

        let slope = activation.negative_slope();
        let shared_trunk = if is_attn {
            SharedTrunk::Attention(load_attention_shared_head(
                &sh_entries,
                sh_blobs,
                slope,
                &mut report.parameter_count,
            )?)
        } else {
            if sh_blobs < 4 || sh_blobs % 4 != 0 {
                return Err(CorpusError::ShapeMismatch(format!(
                    "SHARED_HEAD '{}' has unexpected blob count {sh_blobs} (expected 4*k)",
                    sh_path.display()
                )));
            }
            SharedTrunk::Mlp(load_dynamic_ln_blocks(
                &sh_entries,
                0,
                sh_blobs / 4,
                slope,
                &mut report.parameter_count,
            )?)
        };

        if po_blobs < 2 || (po_blobs - 2) % 4 != 0 {
            return Err(CorpusError::ShapeMismatch(format!(
                "POLICY '{}' has unexpected blob count {po_blobs} (expected 4*k + 2)",
                po_path.display()
            )));
        }
        let policy_block_count = (po_blobs - 2) / 4;
        let policy_blocks = load_dynamic_ln_blocks(
            &po_entries,
            0,
            policy_block_count,
            slope,
            &mut report.parameter_count,
        )?;

        let expected_head_in = if let Some(first_pol) = policy_blocks.first() {
            if first_pol.in_dim != shared_trunk.out_dim() {
                return Err(CorpusError::ShapeMismatch(format!(
                    "SHARED_HEAD out_dim ({}) != POLICY in_dim ({})",
                    shared_trunk.out_dim(),
                    first_pol.in_dim
                )));
            }
            policy_blocks.last().unwrap().out_dim
        } else {
            shared_trunk.out_dim()
        };

        let out_w_idx = policy_block_count * 4;
        let out_weight = read_tensor_blob(&po_entries, out_w_idx)?;
        let out_bias = read_tensor_blob(&po_entries, out_w_idx + 1)?;
        let out_dim = out_bias.len();
        if out_dim == 0 || out_weight.len() != out_dim * expected_head_in {
            return Err(CorpusError::ShapeMismatch(format!(
                "POLICY output shape mismatch: w={} b={} last_hidden={expected_head_in}",
                out_weight.len(),
                out_bias.len()
            )));
        }
        report.parameter_count += out_weight.len() + out_bias.len();

        Self::finish_build(shared_trunk, policy_blocks, expected_head_in, out_dim, out_weight, out_bias, activation, report)
    }

    /// Clean-room sanitized loader for archives whose `data.pkl` is trojanized (specifically
    /// `/home/yes/mech/RequV7/POLICY.lt` — the `#1` 2v2 apex boss):
    ///
    /// - **NEVER** opens, reads, or deserializes `data.pkl` into weight loading (`pickle_executed = false`,
    ///   `pickle_stripped = true`).
    /// - Extracts **ONLY** raw little-endian IEEE-754 finite `f32` tensor blobs (`*/data/0..N`)
    ///   directly from the ZIP archives and verifies every float is finite.
    /// - Preserves full static audit metadata (`pickle_threats_detected`, `quarantined`) while
    ///   leaving standard `CorpusModel::load_split` strictly blocked by `KS-6`.
    pub fn load_sanitized_raw_f32_split(
        shared_head_path: &Path,
        policy_path: &Path,
        activation: ActivationKind,
    ) -> Result<Self, CorpusError> {
        let (audit_a, entries_a) = read_raw_f32_tensors_only_sanitized(shared_head_path)?;
        let (audit_b, entries_b) = read_raw_f32_tensors_only_sanitized(policy_path)?;

        let blobs_a = count_data_blobs(&entries_a);
        let blobs_b = count_data_blobs(&entries_b);
        let a_looks_like_policy = blobs_a >= 6 && (blobs_a - 2) % 4 == 0;
        let b_looks_like_shared = blobs_b >= 4 && blobs_b % 4 == 0;
        let swapped = a_looks_like_policy && b_looks_like_shared;

        let (sh_path, po_path, sh_audit, po_audit, sh_entries, po_entries, sh_blobs, po_blobs) =
            if swapped {
                (
                    policy_path,
                    shared_head_path,
                    audit_b,
                    audit_a,
                    entries_b,
                    entries_a,
                    blobs_b,
                    blobs_a,
                )
            } else {
                (
                    shared_head_path,
                    policy_path,
                    audit_a,
                    audit_b,
                    entries_a,
                    entries_b,
                    blobs_a,
                    blobs_b,
                )
            };

        let mut threats = sh_audit.threats.clone();
        threats.extend(po_audit.threats.iter().cloned());
        let quarantined = !sh_audit.is_clean() || !po_audit.is_clean();

        let mut report = ModelSecurityReport {
            pickle_executed: false,
            pickle_stripped: true,
            pickle_threats_detected: threats,
            shared_head_path: sh_path.display().to_string(),
            policy_path: po_path.display().to_string(),
            shared_head_sha256: sh_audit.sha256,
            policy_sha256: po_audit.sha256,
            parameter_count: 0,
            quarantined,
        };

        if sh_blobs < 4 || sh_blobs % 4 != 0 {
            return Err(CorpusError::ShapeMismatch(format!(
                "sanitized SHARED_HEAD '{}' has unexpected blob count {sh_blobs}",
                sh_path.display()
            )));
        }
        if po_blobs < 2 || (po_blobs - 2) % 4 != 0 {
            return Err(CorpusError::ShapeMismatch(format!(
                "sanitized POLICY '{}' has unexpected blob count {po_blobs}",
                po_path.display()
            )));
        }

        let slope = activation.negative_slope();
        let shared_trunk = SharedTrunk::Mlp(load_dynamic_ln_blocks(
            &sh_entries,
            0,
            sh_blobs / 4,
            slope,
            &mut report.parameter_count,
        )?);
        let policy_block_count = (po_blobs - 2) / 4;
        let policy_blocks = load_dynamic_ln_blocks(
            &po_entries,
            0,
            policy_block_count,
            slope,
            &mut report.parameter_count,
        )?;
        let expected_head_in = if let Some(first_pol) = policy_blocks.first() {
            if first_pol.in_dim != shared_trunk.out_dim() {
                return Err(CorpusError::ShapeMismatch(format!(
                    "sanitized SHARED_HEAD out_dim ({}) != POLICY in_dim ({})",
                    shared_trunk.out_dim(),
                    first_pol.in_dim
                )));
            }
            policy_blocks.last().unwrap().out_dim
        } else {
            shared_trunk.out_dim()
        };

        let out_w_idx = policy_block_count * 4;
        let out_weight = read_tensor_blob(&po_entries, out_w_idx)?;
        let out_bias = read_tensor_blob(&po_entries, out_w_idx + 1)?;
        let out_dim = out_bias.len();
        if out_dim == 0 || out_weight.len() != out_dim * expected_head_in {
            return Err(CorpusError::ShapeMismatch(format!(
                "sanitized POLICY output shape mismatch: w={} b={} last_hidden={expected_head_in}",
                out_weight.len(),
                out_bias.len()
            )));
        }
        report.parameter_count += out_weight.len() + out_bias.len();

        Self::finish_build(
            shared_trunk,
            policy_blocks,
            expected_head_in,
            out_dim,
            out_weight,
            out_bias,
            activation,
            report,
        )
    }

    /// Load a single combined `.pt` archive containing both shared trunk and policy layers
    /// sequentially (e.g. `/home/yes/mech/hehee/hehee_policy.pt` with `42 = 10*4 + 2` blobs).
    pub fn load_combined(
        model_path: &Path,
        activation: ActivationKind,
    ) -> Result<Self, CorpusError> {
        let (sha, entries) = load_verified_clean_zip_entries(model_path)?;
        let n_blobs = count_data_blobs(&entries);
        if n_blobs < 6 || (n_blobs - 2) % 4 != 0 {
            return Err(CorpusError::ShapeMismatch(format!(
                "combined model '{}' has unexpected blob count {n_blobs} (expected 4*k + 2)",
                model_path.display()
            )));
        }

        let mut report = ModelSecurityReport {
            pickle_executed: false,
            pickle_stripped: false,
            pickle_threats_detected: Vec::new(),
            shared_head_path: model_path.display().to_string(),
            policy_path: model_path.display().to_string(),
            shared_head_sha256: sha.clone(),
            policy_sha256: sha,
            parameter_count: 0,
            quarantined: false,
        };

        let block_count = (n_blobs - 2) / 4;
        let slope = activation.negative_slope();
        let all_blocks =
            load_dynamic_ln_blocks(&entries, 0, block_count, slope, &mut report.parameter_count)?;
        let last_hidden = all_blocks.last().unwrap().out_dim;

        let out_w_idx = block_count * 4;
        let out_weight = read_tensor_blob(&entries, out_w_idx)?;
        let out_bias = read_tensor_blob(&entries, out_w_idx + 1)?;
        let out_dim = out_bias.len();
        if out_dim == 0 || out_weight.len() != out_dim * last_hidden {
            return Err(CorpusError::ShapeMismatch(format!(
                "combined output shape mismatch: w={} b={} last_hidden={last_hidden}",
                out_weight.len(),
                out_bias.len()
            )));
        }
        report.parameter_count += out_weight.len() + out_bias.len();

        let split = block_count / 2;
        let shared_blocks = all_blocks[..split].to_vec();
        let policy_blocks = all_blocks[split..].to_vec();

        Self::finish_build(
            SharedTrunk::Mlp(shared_blocks),
            policy_blocks,
            last_hidden,
            out_dim,
            out_weight,
            out_bias,
            activation,
            report,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_build(
        shared_trunk: SharedTrunk,
        policy_blocks: Vec<Arc<LinearLnActBlock>>,
        last_hidden: usize,
        out_dim: usize,
        out_weight: Vec<f32>,
        out_bias: Vec<f32>,
        activation: ActivationKind,
        security_report: ModelSecurityReport,
    ) -> Result<Self, CorpusError> {
        let obs_dim = shared_trunk.obs_dim();
        let obs_kind = LegacyObsKind::from_obs_dim(obs_dim)
            .ok_or(CorpusError::UnsupportedObsDim(obs_dim))?;

        let head = if out_dim == NUM_LOOKUP_ACTIONS {
            PolicyHead::DiscreteLookup90 {
                in_dim: last_hidden,
                weight: out_weight,
                bias: out_bias,
            }
        } else {
            PolicyHead::NativeContinuous {
                in_dim: last_hidden,
                out_dim,
                weight: out_weight,
                bias: out_bias,
            }
        };

        let max_hidden = shared_trunk
            .max_hidden()
            .max(policy_blocks.iter().map(|b| b.out_dim).max().unwrap_or(256));

        Ok(Self {
            shared_trunk,
            policy_blocks,
            head,
            lookup_table: make_lookup_table_90(),
            obs_dim,
            obs_kind,
            activation,
            max_hidden,
            security_report,
            buf_a: vec![0.0; max_hidden],
            buf_b: vec![0.0; max_hidden],
        })
    }

    /// Switch activation (`ReLU` vs `LeakyReLU(0.01)`) in-place without reloading weights from disk.
    pub fn set_activation(&mut self, activation: ActivationKind) {
        let slope = activation.negative_slope();
        self.activation = activation;
        match &mut self.shared_trunk {
            SharedTrunk::Mlp(blocks) => {
                for blk in blocks {
                    Arc::make_mut(blk).leaky_slope = slope;
                }
            }
            SharedTrunk::Attention(attn) => attn.set_activation(slope),
        }
        for blk in &mut self.policy_blocks {
            Arc::make_mut(blk).leaky_slope = slope;
        }
    }

    pub fn is_attention(&self) -> bool {
        self.shared_trunk.is_attention()
    }

    pub fn is_continuous(&self) -> bool {
        self.head.is_native_continuous()
    }

    pub fn head_out_dim(&self) -> usize {
        self.head.out_dim()
    }

    pub fn param_count(&self) -> usize {
        self.security_report.parameter_count
    }

    /// Read-only view of MLP shared trunk blocks (`None` if attention trunk).
    pub fn shared_mlp_blocks(&self) -> Option<&[Arc<LinearLnActBlock>]> {
        match &self.shared_trunk {
            SharedTrunk::Mlp(blocks) => Some(blocks.as_slice()),
            SharedTrunk::Attention(_) => None,
        }
    }

    /// Read-only view of attention shared trunk (`Some` for `NyxContinuos/test`).
    pub fn attention_trunk(&self) -> Option<&AttentionSharedHead> {
        match &self.shared_trunk {
            SharedTrunk::Attention(attn) => Some(attn),
            SharedTrunk::Mlp(_) => None,
        }
    }

    /// Read-only view of policy hidden blocks (`Linear -> LayerNorm -> Act`).
    pub fn policy_blocks(&self) -> &[Arc<LinearLnActBlock>] {
        &self.policy_blocks
    }

    /// Read-only view of the final linear policy head (`DiscreteLookup90` or `NativeContinuous`).
    pub fn policy_head(&self) -> &PolicyHead {
        &self.head
    }

    /// Read-only view of the canonical 90-action lookup table.
    pub fn lookup_table(&self) -> &[[f32; 8]; NUM_LOOKUP_ACTIONS] {
        &self.lookup_table
    }

    /// Human-readable inferred layer topology string (derived purely from raw tensor shapes).
    pub fn architecture_summary(&self) -> String {
        let shared = match &self.shared_trunk {
            SharedTrunk::Mlp(blocks) => {
                let dims: Vec<String> = blocks.iter().map(|b| b.out_dim.to_string()).collect();
                format!("{}->[{}]", self.obs_dim, dims.join(","))
            }
            SharedTrunk::Attention(a) => {
                format!(
                    "{}->Attn(d={},ref={},think={})",
                    a.obs_size,
                    a.dim,
                    a.refinement_blocks.len(),
                    a.think_blocks.len()
                )
            }
        };
        let pol_dims: Vec<String> = self
            .policy_blocks
            .iter()
            .map(|b| b.out_dim.to_string())
            .collect();
        format!(
            "{} | [{}]->{} ({})",
            shared,
            pol_dims.join(","),
            self.head.out_dim(),
            self.activation.label()
        )
    }

    /// Batched forward pass over `batch` flattened observations (`batch * self.obs_dim`).
    pub fn infer_raw_batch(&mut self, batch: usize, flat_obs: &[f32]) -> Vec<Vec<f32>> {
        if batch == 0 {
            return Vec::new();
        }
        assert_eq!(flat_obs.len(), batch * self.obs_dim);

        let pool = PersistentGemvPool::shared();
        let need = batch * self.max_hidden;
        if self.buf_a.len() < need {
            self.buf_a.resize(need, 0.0);
        }
        if self.buf_b.len() < need {
            self.buf_b.resize(need, 0.0);
        }

        let mut cur_in_a = true;
        let mut cur_dim: usize;

        match &mut self.shared_trunk {
            SharedTrunk::Attention(attn) => {
                cur_dim = attn.dim;
                attn.forward_batch(batch, flat_obs, &mut self.buf_a[..batch * cur_dim]);
            }
            SharedTrunk::Mlp(shared_blocks) => {
                cur_dim = shared_blocks[0].out_dim;
                pool.forward_block_batch(
                    &shared_blocks[0],
                    batch,
                    flat_obs,
                    &mut self.buf_a[..batch * cur_dim],
                );
                for blk in shared_blocks.iter().skip(1) {
                    let next_dim = blk.out_dim;
                    if cur_in_a {
                        pool.forward_block_batch(
                            blk,
                            batch,
                            &self.buf_a[..batch * cur_dim],
                            &mut self.buf_b[..batch * next_dim],
                        );
                    } else {
                        pool.forward_block_batch(
                            blk,
                            batch,
                            &self.buf_b[..batch * cur_dim],
                            &mut self.buf_a[..batch * next_dim],
                        );
                    }
                    cur_in_a = !cur_in_a;
                    cur_dim = next_dim;
                }
            }
        }

        for blk in &self.policy_blocks {
            let next_dim = blk.out_dim;
            if cur_in_a {
                pool.forward_block_batch(
                    blk,
                    batch,
                    &self.buf_a[..batch * cur_dim],
                    &mut self.buf_b[..batch * next_dim],
                );
            } else {
                pool.forward_block_batch(
                    blk,
                    batch,
                    &self.buf_b[..batch * cur_dim],
                    &mut self.buf_a[..batch * next_dim],
                );
            }
            cur_in_a = !cur_in_a;
            cur_dim = next_dim;
        }

        let final_buf = if cur_in_a {
            &self.buf_a[..batch * cur_dim]
        } else {
            &self.buf_b[..batch * cur_dim]
        };

        let (head_w, head_b, out_dim) = match &self.head {
            PolicyHead::DiscreteLookup90 { weight, bias, .. } => {
                (weight.as_slice(), bias.as_slice(), NUM_LOOKUP_ACTIONS)
            }
            PolicyHead::NativeContinuous {
                weight,
                bias,
                out_dim,
                ..
            } => (weight.as_slice(), bias.as_slice(), *out_dim),
        };

        let mut results = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut out = vec![0.0_f32; out_dim];
            LinearLnActBlock::compute_rows(
                cur_dim,
                head_w,
                head_b,
                &final_buf[b * cur_dim..(b + 1) * cur_dim],
                &mut out,
            );
            results.push(out);
        }
        results
    }

    /// Single-observation forward pass returning raw head outputs (`90` logits or `13`/`8`/`16` continuous).
    pub fn infer_raw(&mut self, obs: &[f32]) -> Vec<f32> {
        self.infer_raw_batch(1, obs)
            .pop()
            .unwrap_or_else(|| vec![0.0; self.head_out_dim()])
    }

    /// Decode a raw network output vector into a complete `BotDecision`.
    pub fn decode_output(
        &self,
        raw: Vec<f32>,
        mode: ActionMode,
        mirror_x: bool,
    ) -> BotDecision {
        match &self.head {
            PolicyHead::DiscreteLookup90 { .. } => {
                let mut logits = [0.0_f32; NUM_LOOKUP_ACTIONS];
                logits.copy_from_slice(&raw[..NUM_LOOKUP_ACTIONS]);
                let (idx, disc_row, cont_row, conf) =
                    decode_continuous_action(&logits, &self.lookup_table, 0.85);
                let chosen = match mode {
                    ActionMode::DiscreteArgmax => {
                        let (_, r, _) = decode_discrete_logits(&logits, &self.lookup_table);
                        r
                    }
                    ActionMode::ContinuousEqualized => cont_row,
                };
                let rl_action_row = unmirror_action_x(disc_row, mirror_x);
                let rl_continuous_row = unmirror_action_x(cont_row, mirror_x);
                let controls = action_row_to_controls(unmirror_action_x(chosen, mirror_x));
                BotDecision {
                    action_idx: idx,
                    raw_output: raw,
                    rl_action_row,
                    rl_continuous_row,
                    controls,
                    confidence: conf,
                }
            }
            PolicyHead::NativeContinuous { out_dim, .. } => {
                // Exact GGL-ContinuousV2 deterministic decoding (matches despair-ai/src/nyx.rs):
                // 13-output hybrid: raw[0..5].clamp(-4,4).tanh() -> analogs, raw[10..13] > 0 -> binaries.
                let mut row = [0.0_f32; 8];
                let mut conf = 1.0_f32;
                match *out_dim {
                    13 => {
                        for i in 0..5 {
                            let m = if raw[i].is_finite() {
                                raw[i].clamp(-4.0, 4.0)
                            } else {
                                0.0
                            };
                            row[i] = m.tanh();
                        }
                        let mut sharpness = 0.0_f32;
                        for i in 0..3 {
                            let l = if raw[10 + i].is_finite() {
                                raw[10 + i]
                            } else {
                                0.0
                            };
                            row[5 + i] = if l > 0.0 { 1.0 } else { 0.0 };
                            let p = 1.0 / (1.0 + (-l.clamp(-12.0, 12.0)).exp());
                            sharpness += p.max(1.0 - p);
                        }
                        conf = (sharpness / 3.0).clamp(0.0, 1.0);
                    }
                    16 => {
                        for i in 0..5 {
                            let m = if raw[i].is_finite() {
                                raw[i].clamp(-4.0, 4.0)
                            } else {
                                0.0
                            };
                            row[i] = m.tanh();
                        }
                        for i in 0..3 {
                            row[5 + i] = if raw[5 + i] > 0.0 { 1.0 } else { 0.0 };
                        }
                    }
                    _ => {
                        for i in 0..5.min(*out_dim) {
                            let m = if raw[i].is_finite() {
                                raw[i].clamp(-4.0, 4.0)
                            } else {
                                0.0
                            };
                            row[i] = m.tanh();
                        }
                        for i in 5..8.min(*out_dim) {
                            row[i] = if raw[i] > 0.0 { 1.0 } else { 0.0 };
                        }
                    }
                }
                let unmirrored = unmirror_action_x(row, mirror_x);
                let controls = action_row_to_controls(unmirrored);
                BotDecision {
                    action_idx: 0,
                    raw_output: raw,
                    rl_action_row: unmirrored,
                    rl_continuous_row: unmirrored,
                    controls,
                    confidence: conf,
                }
            }
        }
    }

    /// Build the legacy observation for `car_id` in `EventSimWorld`, run forward inference, and
    /// return the decoded `BotDecision` (`controls`, `raw_output`, `rl_action_row`, `confidence`).
    pub fn infer_controls(
        &mut self,
        world: &EventSimWorld,
        car_id: u32,
        prev_action: [f32; 8],
        obs_state: &mut LegacyObsState,
        mode: ActionMode,
    ) -> BotDecision {
        let mut obs = Vec::with_capacity(self.obs_dim);
        push_legacy_obs(self.obs_kind, world, car_id, prev_action, obs_state, &mut obs);
        let raw = self.infer_raw(&obs);
        self.decode_output(raw, mode, false)
    }

    /// Helper returning the exact `CarControls` for a single car while updating `prev_action`.
    pub fn act(
        &mut self,
        world: &EventSimWorld,
        car_id: u32,
        prev_action: &mut [f32; 8],
        obs_state: &mut LegacyObsState,
        mode: ActionMode,
    ) -> CarControls {
        let dec = self.infer_controls(world, car_id, *prev_action, obs_state, mode);
        *prev_action = dec.rl_action_row;
        dec.controls
    }
}
