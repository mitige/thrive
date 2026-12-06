//! Pre-allocated GPU valid-token compaction index and merged-LoRA packed buffer layout.

use std::ops::Range;

use anyhow::{Result, ensure};
use cudarc::driver::{CudaSlice, CudaViewMut, PinnedHostSlice};
use thrive_cuda::CudaEnv;

use crate::ops::BrainOps;
use crate::params::{D_KV, D_MODEL, N_TOKENS};

/// Exact device byte footprint of a [`CudaSlice`].
#[inline]
pub(crate) fn slice_bytes<T>(s: &CudaSlice<T>) -> usize {
    s.len() * std::mem::size_of::<T>()
}

/// Exact device byte footprint of an optional [`CudaSlice`].
#[inline]
pub(crate) fn opt_slice_bytes<T>(s: &Option<CudaSlice<T>>) -> usize {
    s.as_ref().map_or(0, slice_bytes)
}

/// Packed `W_eff` element count for one loop layer (`Q(256) + K(128) + V(128) + O(256)` × `256`).
pub(crate) const W_EFF_LAYER_LEN: usize = (D_MODEL + D_KV + D_KV + D_MODEL) * D_MODEL;

/// Contiguous slices `(q, k, v, o)` inside a `W_EFF_LAYER_LEN` BF16 buffer.
#[inline]
pub(crate) fn w_eff_ranges() -> (Range<usize>, Range<usize>, Range<usize>, Range<usize>) {
    let q0 = 0;
    let k0 = D_MODEL * D_MODEL;
    let v0 = k0 + D_KV * D_MODEL;
    let o0 = v0 + D_KV * D_MODEL;
    (q0..k0, k0..v0, v0..o0, o0..W_EFF_LAYER_LEN)
}

/// Run `f` with two non-overlapping mutable views in ascending order (`a.end <= b.start`).
#[inline]
pub(crate) fn with_two_mut<T, R>(
    buf: &mut CudaSlice<T>,
    a: Range<usize>,
    b: Range<usize>,
    f: impl FnOnce(CudaViewMut<'_, T>, CudaViewMut<'_, T>) -> R,
) -> R {
    assert!(a.end <= b.start, "with_two_mut requires ascending disjoint ranges: {a:?} vs {b:?}");
    let (mut left, mut right) = buf.split_at_mut(b.start);
    let va = left.slice_mut(a);
    let vb = right.slice_mut(0..(b.end - b.start));
    f(va, vb)
}

/// Run `f` with three non-overlapping mutable views in ascending order.
#[inline]
pub(crate) fn with_three_mut<T, R>(
    buf: &mut CudaSlice<T>,
    a: Range<usize>,
    b: Range<usize>,
    c: Range<usize>,
    f: impl FnOnce(CudaViewMut<'_, T>, CudaViewMut<'_, T>, CudaViewMut<'_, T>) -> R,
) -> R {
    assert!(
        a.end <= b.start && b.end <= c.start,
        "with_three_mut requires ascending disjoint ranges: {a:?}, {b:?}, {c:?}"
    );
    let (mut left, mut rest) = buf.split_at_mut(b.start);
    let (mut mid, mut right) = rest.split_at_mut(c.start - b.start);
    let va = left.slice_mut(a);
    let vb = mid.slice_mut(0..(b.end - b.start));
    let vc = right.slice_mut(0..(c.end - c.start));
    f(va, vb, vc)
}

/// Reusable GPU metadata for valid-token ragged compaction (`N_TOKENS = 32`).
pub struct CompactIndex {
    pub sample_offsets: CudaSlice<u32>,
    pub compact_to_orig: CudaSlice<u32>,
    pub compact_to_sample: CudaSlice<u32>,
    pub compact_types: CudaSlice<u32>,
    pub ego_compact_idx: CudaSlice<i32>,
    pub type_offsets: Option<CudaSlice<u32>>,
    pub type_compact_idx: Option<CudaSlice<u32>>,
    pub type_orig_idx: Option<CudaSlice<u32>>,
    n_valid_host: PinnedHostSlice<u32>,
}

impl CompactIndex {
    pub fn new(env: &CudaEnv, max_batch: usize, build_type_buckets: bool) -> Result<Self> {
        let rows = (max_batch * N_TOKENS).max(1);
        let (type_offsets, type_compact_idx, type_orig_idx) = if build_type_buckets {
            (
                Some(env.alloc_u32(9)?),
                Some(env.alloc_u32(rows)?),
                Some(env.alloc_u32(rows)?),
            )
        } else {
            (None, None, None)
        };
        Ok(Self {
            sample_offsets: env.alloc_u32(max_batch + 1)?,
            compact_to_orig: env.alloc_u32(rows)?,
            compact_to_sample: env.alloc_u32(rows)?,
            compact_types: env.alloc_u32(rows)?,
            ego_compact_idx: env.stream.alloc_zeros::<i32>(max_batch.max(1))?,
            type_offsets,
            type_compact_idx,
            type_orig_idx,
            n_valid_host: env.alloc_pinned_zeros::<u32>(1)?,
        })
    }

    /// Populate compaction metadata on GPU and read back `(n_valid, rows_pad)`.
    /// `rows_pad` is `n_valid` rounded up to a multiple of 32 (for aligned Tensor Core GEMMs),
    /// always `<= b * 32`.
    pub fn build(
        &mut self,
        env: &CudaEnv,
        ops: &BrainOps,
        valid_mask: &CudaSlice<u32>,
        entity_types: &CudaSlice<u32>,
        ego_mask: &mut CudaSlice<u32>,
        b: usize,
    ) -> Result<(usize, usize)> {
        if b == 0 {
            return Ok((0, 0));
        }
        let tb = match (
            self.type_offsets.as_mut(),
            self.type_compact_idx.as_mut(),
            self.type_orig_idx.as_mut(),
        ) {
            (Some(to), Some(tc), Some(tr)) => Some((to, tc, tr)),
            _ => None,
        };
        ops.compact_valid_tokens_u32(
            env,
            valid_mask,
            entity_types,
            &mut self.sample_offsets,
            &mut self.compact_to_orig,
            &mut self.compact_to_sample,
            &mut self.compact_types,
            &mut self.ego_compact_idx,
            ego_mask,
            tb,
            b,
        )?;
        {
            let dst = self.n_valid_host.as_mut_slice()?;
            env.stream.memcpy_dtoh(&self.sample_offsets.slice(b..b + 1), dst)?;
        }
        env.sync()?;
        let n_valid = self.n_valid_host.as_slice()?[0] as usize;
        ensure!(
            n_valid <= b * N_TOKENS,
            "compact_valid_tokens_u32: n_valid={n_valid} > b*32={}",
            b * N_TOKENS
        );
        let rows_pad = n_valid.div_ceil(32) * 32;
        Ok((n_valid, rows_pad))
    }

    /// Exact tracked GPU allocation footprint in bytes (excludes the 4-byte pinned host scalar).
    pub fn vram_bytes(&self) -> usize {
        slice_bytes(&self.sample_offsets)
            + slice_bytes(&self.compact_to_orig)
            + slice_bytes(&self.compact_to_sample)
            + slice_bytes(&self.compact_types)
            + slice_bytes(&self.ego_compact_idx)
            + opt_slice_bytes(&self.type_offsets)
            + opt_slice_bytes(&self.type_compact_idx)
            + opt_slice_bytes(&self.type_orig_idx)
    }
}
