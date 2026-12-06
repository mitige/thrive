
// =========================================================================
// Ego-Query Entity Cross-Attention (1 query token per sample, N = 32 keys, Dh = 32, GQA)
//
// The trunk only ever reads token 0 (the ego car) of its final block, so that block does not
// need the full 32 x 32 self-attention: one query row attending to all 32 key/value rows gives
// the same ego output (Perceiver-style cross-attention; Jaegle et al. 2021, EARLPerceiver in
// Necto/Nexto). These kernels are that single-query attention and its exact backward.
//
// Semantics are those of `entity_fa2_fwd_f32` / `entity_fa2_bwd_dq_dkdv_f32` restricted to query
// row `q_tok`:
//   - a key j is attended only if entity_mask[b, j] != 0;
//   - if the query token itself is masked, O, P and every gradient are exactly 0;
//   - GQA: query head hq reads key/value head hq / (H_q / H_kv).
// All sums are FP32; only the stored outputs are rounded to BF16.
// Header-free, atomic-free, deterministic.
// =========================================================================

__device__ __forceinline__ unsigned short xa_f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

__device__ __forceinline__ float xa_bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float xa_warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float xa_warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// -------------------------------------------------------------------------
// Forward.
//   Q [B, H_q, 32] (BF16)            ego query, one row per sample
//   K, V [B, 32, H_kv, 32] (BF16)    all entity tokens
//   entity_mask [B, 32] (u32)
//   O [B, H_q, 32] (BF16)            ego attention output
//   P [B, H_q, 32] (FP32)            softmax probabilities over the 32 keys (kept for backward)
//   gridDim.x = B, blockDim.x = 32 * H_q: one warp per query head; a lane is first the key
//   index j (scores, softmax) and then the output dimension d.
// -------------------------------------------------------------------------
extern "C" __global__ void entity_xattn_ego_fwd_bf16(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned int* __restrict__ entity_mask,
    unsigned short* __restrict__ O,
    float* __restrict__ P,
    int B,
    int H_q,
    int H_kv,
    int q_tok,
    float scale
) {
    const int b = blockIdx.x;
    const int hq = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (b >= B || hq >= H_q) return; // whole warps only: every lane of a warp shares hq
    const int hkv = hq / (H_q / H_kv);

    const unsigned int mask_bits =
        __ballot_sync(0xffffffffu, entity_mask[(size_t)b * 32 + lane] != 0u);
    const bool q_valid = ((mask_bits >> q_tok) & 1u) != 0u;
    const bool pair_valid = q_valid && (((mask_bits >> lane) & 1u) != 0u);

    const size_t q_off = ((size_t)b * H_q + hq) * 32;
    const size_t k_off = (((size_t)b * 32 + lane) * H_kv + hkv) * 32;

    // Score of key j = lane.
    float dot = 0.0f;
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        dot += xa_bf16_to_f32(Q[q_off + d]) * xa_bf16_to_f32(K[k_off + d]);
    }
    const float NEG_INF = __int_as_float(0xff800000);
    const float s = pair_valid ? (dot * scale) : NEG_INF;
    const float row_max = xa_warp_max(s);
    const float e = pair_valid ? expf(s - row_max) : 0.0f;
    const float lsum = xa_warp_sum(e);
    const float p = (q_valid && lsum > 0.0f) ? (e / lsum) : 0.0f;
    P[q_off + lane] = p;

    // O[d = lane] = sum_j P[j] * V[j, d]
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float pj = __shfl_sync(0xffffffffu, p, j);
        acc += pj * xa_bf16_to_f32(V[(((size_t)b * 32 + j) * H_kv + hkv) * 32 + lane]);
    }
    O[q_off + lane] = xa_f32_to_bf16_rn(acc);
}

// -------------------------------------------------------------------------
// Backward (exact softmax-attention Jacobian for the single query row).
//   dO [B, H_q, 32] (BF16)           gradient wrt the ego attention output
//   P  [B, H_q, 32] (FP32)           probabilities saved by the forward (0 on masked keys)
//   dQ [B, H_q, 32] (BF16)
//   dK, dV [B, 32, H_kv, 32] (BF16)  every row is written (0 for masked keys)
//   gridDim.x = B * H_kv, blockDim.x = 32 * (H_q / H_kv), H_q / H_kv in {1, 2, 4, 8}.
//   One warp per query head of the GQA group; the group reduction of dK / dV is a fixed-order
//   FP32 sum, so the result is deterministic.
// -------------------------------------------------------------------------
extern "C" __global__ void entity_xattn_ego_bwd_bf16(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ P,
    const unsigned short* __restrict__ dO,
    unsigned short* __restrict__ dQ,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    int B,
    int H_q,
    int H_kv,
    float scale
) {
    __shared__ float sQ[8][32];
    __shared__ float sdO[8][32];
    __shared__ float sP[8][32];
    __shared__ float sdS[8][32];

    const int bhkv = blockIdx.x;
    if (bhkv >= B * H_kv) return;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int group = H_q / H_kv;
    const int g = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq = hkv * group + g;

    const size_t q_off = ((size_t)b * H_q + hq) * 32;
    const size_t kv_off = (((size_t)b * 32 + lane) * H_kv + hkv) * 32;

    const float q_l = xa_bf16_to_f32(Q[q_off + lane]);
    const float do_l = xa_bf16_to_f32(dO[q_off + lane]);
    const float p = P[q_off + lane]; // probability of key j = lane
    sQ[g][lane] = q_l;
    sdO[g][lane] = do_l;

    // dP[j] = sum_d dO[d] * V[j, d]
    float dp = 0.0f;
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        dp += __shfl_sync(0xffffffffu, do_l, d) * xa_bf16_to_f32(V[kv_off + d]);
    }
    // sum_j P[j] * dP[j] == dot(dO, O)
    const float d_dot = xa_warp_sum(p * dp);
    const float ds = p * (dp - d_dot) * scale;
    sP[g][lane] = p;
    sdS[g][lane] = ds;

    // dQ[d = lane] = sum_j dS[j] * K[j, d]
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float dsj = __shfl_sync(0xffffffffu, ds, j);
        acc += dsj * xa_bf16_to_f32(K[(((size_t)b * 32 + j) * H_kv + hkv) * 32 + lane]);
    }
    dQ[q_off + lane] = xa_f32_to_bf16_rn(acc);
    __syncthreads();

    // dK[j = lane, d] = sum_g dS_g[j] * Q_g[d];  dV[j = lane, d] = sum_g P_g[j] * dO_g[d].
    // The `group` warps split the 32 output dimensions between them.
    const int d_per = 32 / group;
    const int d_begin = g * d_per;
    for (int d = d_begin; d < d_begin + d_per; ++d) {
        float ak = 0.0f;
        float av = 0.0f;
        for (int gg = 0; gg < group; ++gg) {
            ak += sdS[gg][lane] * sQ[gg][d];
            av += sP[gg][lane] * sdO[gg][d];
        }
        dK[kv_off + d] = xa_f32_to_bf16_rn(ak);
        dV[kv_off + d] = xa_f32_to_bf16_rn(av);
    }
}

__device__ __forceinline__ unsigned int xa_pack_bf16x2_rn(float lo, float hi) {
    unsigned int res;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(lo), "f"(hi));
    return res;
}

__device__ __forceinline__ float xa_dot_bf16x2(unsigned int a, unsigned int b) {
    float a0 = xa_bf16_to_f32((unsigned short)(a & 0xffffu));
    float a1 = xa_bf16_to_f32((unsigned short)(a >> 16));
    float b0 = xa_bf16_to_f32((unsigned short)(b & 0xffffu));
    float b1 = xa_bf16_to_f32((unsigned short)(b >> 16));
    return fmaf(a0, b0, a1 * b1);
}

__device__ __forceinline__ float xa_dot_bf16x8(uint4 a, uint4 b) {
    return xa_dot_bf16x2(a.x, b.x) + xa_dot_bf16x2(a.y, b.y)
         + xa_dot_bf16x2(a.z, b.z) + xa_dot_bf16x2(a.w, b.w);
}

__device__ __forceinline__ void xa_axpy_bf16x8(float s, uint4 v, float (&acc)[8]) {
    acc[0] = fmaf(s, xa_bf16_to_f32((unsigned short)(v.x & 0xffffu)), acc[0]);
    acc[1] = fmaf(s, xa_bf16_to_f32((unsigned short)(v.x >> 16)),     acc[1]);
    acc[2] = fmaf(s, xa_bf16_to_f32((unsigned short)(v.y & 0xffffu)), acc[2]);
    acc[3] = fmaf(s, xa_bf16_to_f32((unsigned short)(v.y >> 16)),     acc[3]);
    acc[4] = fmaf(s, xa_bf16_to_f32((unsigned short)(v.z & 0xffffu)), acc[4]);
    acc[5] = fmaf(s, xa_bf16_to_f32((unsigned short)(v.z >> 16)),     acc[5]);
    acc[6] = fmaf(s, xa_bf16_to_f32((unsigned short)(v.w & 0xffffu)), acc[6]);
    acc[7] = fmaf(s, xa_bf16_to_f32((unsigned short)(v.w >> 16)),     acc[7]);
}

// -------------------------------------------------------------------------
// Ragged Weight-Absorbed Ego-Query Cross-Attention (NitroLearn `_look_once` / MLA pattern)
// Avoids materializing [N_valid, D_kv] keys and values:
//   q_abs[b, hq, 256] = q[b, hq, 32] @ W_k[hkv, 32, 256]
//   score[b, hq, j]   = dot(q_abs[b, hq, :], X[r_start + j, :]) * scale
//   P[b, hq, :]       = softmax(score[b, hq, 0..len])
//   mixed[b, hq, 256] = sum_{j < len} P[b, hq, j] * X[r_start + j, :]
//   (caller then computes O[b, hq, 32] = mixed[b, hq, 256] @ W_v[hkv, 32, 256]^T)
// Fixed H_q = 8, D = 256, max len = 32. Loads X[len, 256] ONCE into 16 KB shared memory.
// gridDim.x = B, blockDim.x = 256 (8 warps = 8 query heads, 32 lanes = 32 uint4 chunks = 256 bf16).
// -------------------------------------------------------------------------
extern "C" __global__ void entity_xattn_ego_absorbed_fwd_bf16_ragged(
    const unsigned short* __restrict__ q_abs,
    const unsigned short* __restrict__ X,
    const unsigned int* __restrict__ sample_offsets,
    const unsigned int* __restrict__ ego_mask,
    unsigned short* __restrict__ mixed,
    float* __restrict__ P,
    int B,
    float scale
) {
    __shared__ __align__(16) unsigned short sX[32][256];

    const int b = blockIdx.x;
    if (b >= B) return;
    const int hq = threadIdx.x >> 5;   // 0..7
    const int lane = threadIdx.x & 31; // 0..31

    const int r_start = (int)sample_offsets[b];
    const int r_end   = (int)sample_offsets[b + 1];
    const int len     = r_end - r_start;
    const bool q_valid = (ego_mask[b] != 0u) && (len > 0);

    const size_t p_off = ((size_t)b * 8 + hq) * 32;
    const size_t q_off = ((size_t)b * 8 + hq) * 256;
    if (!q_valid) {
        P[p_off + lane] = 0.0f;
        ((uint4*)(mixed + q_off))[lane] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    // Cooperative coalesced 512-byte/row load of X[r_start..r_end, 0..256]
    for (int r = hq; r < len; r += 8) {
        ((uint4*)sX[r])[lane] = ((const uint4*)(X + (size_t)(r_start + r) * 256))[lane];
    }
    const uint4 qv = ((const uint4*)(q_abs + q_off))[lane];
    __syncthreads();

    const float NEG_INF = __int_as_float(0xff800000);
    float my_score = NEG_INF;
    for (int j = 0; j < len; ++j) {
        uint4 xv = ((const uint4*)sX[j])[lane];
        float dot = xa_warp_sum(xa_dot_bf16x8(qv, xv));
        if (lane == j) my_score = dot * scale;
    }
    const float row_max = xa_warp_max(my_score);
    const bool pair_valid = (lane < len);
    const float e = pair_valid ? expf(my_score - row_max) : 0.0f;
    const float lsum = xa_warp_sum(e);
    const float p = (pair_valid && lsum > 0.0f) ? (e / lsum) : 0.0f;
    P[p_off + lane] = p;

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < len; ++j) {
        float pj = __shfl_sync(0xffffffffu, p, j);
        uint4 xv = ((const uint4*)sX[j])[lane];
        xa_axpy_bf16x8(pj, xv, acc);
    }
    uint4 out_v;
    out_v.x = xa_pack_bf16x2_rn(acc[0], acc[1]);
    out_v.y = xa_pack_bf16x2_rn(acc[2], acc[3]);
    out_v.z = xa_pack_bf16x2_rn(acc[4], acc[5]);
    out_v.w = xa_pack_bf16x2_rn(acc[6], acc[7]);
    ((uint4*)(mixed + q_off))[lane] = out_v;
}

// Exact backward of `entity_xattn_ego_absorbed_fwd_bf16_ragged`.
// Writes `d_q_abs [B, 8, 256]` (BF16) and `d_X [rows_pad, 256]` (FP32, overwrites!).
// Reuses sX[0..16][256] after finishing d_q_abs to hold q_abs and d_mixed for d_X.
extern "C" __global__ void entity_xattn_ego_absorbed_bwd_bf16_ragged(
    const unsigned short* __restrict__ q_abs,
    const unsigned short* __restrict__ X,
    const float* __restrict__ P,
    const unsigned short* __restrict__ d_mixed,
    const unsigned int* __restrict__ sample_offsets,
    const unsigned int* __restrict__ ego_mask,
    unsigned short* __restrict__ d_q_abs,
    float* __restrict__ d_X,
    int B,
    int n_valid,
    int rows_pad,
    float scale
) {
    __shared__ __align__(16) unsigned short sX[32][256];
    __shared__ float sP[8][32];
    __shared__ float sdS[8][32];

    const int b = blockIdx.x;
    if (b >= B) return;
    const int hq = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float4 zf4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (b == 0 && rows_pad > n_valid) {
        for (int r = n_valid + hq; r < rows_pad; r += 8) {
            float4* dst = (float4*)(d_X + (size_t)r * 256);
            dst[lane * 2] = zf4;
            dst[lane * 2 + 1] = zf4;
        }
    }

    const int r_start = (int)sample_offsets[b];
    const int r_end   = (int)sample_offsets[b + 1];
    const int len     = r_end - r_start;
    const bool q_valid = (ego_mask[b] != 0u) && (len > 0);
    const size_t q_off = ((size_t)b * 8 + hq) * 256;

    if (!q_valid) {
        ((uint4*)(d_q_abs + q_off))[lane] = make_uint4(0u, 0u, 0u, 0u);
        for (int r = hq; r < len; r += 8) {
            float4* dst = (float4*)(d_X + (size_t)(r_start + r) * 256);
            dst[lane * 2] = zf4;
            dst[lane * 2 + 1] = zf4;
        }
        return;
    }

    for (int r = hq; r < len; r += 8) {
        ((uint4*)sX[r])[lane] = ((const uint4*)(X + (size_t)(r_start + r) * 256))[lane];
    }
    const uint4 qv  = ((const uint4*)(q_abs   + q_off))[lane];
    const uint4 dmv = ((const uint4*)(d_mixed + q_off))[lane];
    const float p   = P[((size_t)b * 8 + hq) * 32 + lane];
    __syncthreads();

    float my_dp = 0.0f;
    for (int j = 0; j < len; ++j) {
        uint4 xv = ((const uint4*)sX[j])[lane];
        float dp_j = xa_warp_sum(xa_dot_bf16x8(dmv, xv));
        if (lane == j) my_dp = dp_j;
    }
    const float d_dot = xa_warp_sum(p * my_dp);
    const float ds = (lane < len) ? (p * (my_dp - d_dot) * scale) : 0.0f;
    sP[hq][lane]  = (lane < len) ? p : 0.0f;
    sdS[hq][lane] = ds;

    float dq_acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < len; ++j) {
        float dsj = __shfl_sync(0xffffffffu, ds, j);
        uint4 xv = ((const uint4*)sX[j])[lane];
        xa_axpy_bf16x8(dsj, xv, dq_acc);
    }
    uint4 dq_v;
    dq_v.x = xa_pack_bf16x2_rn(dq_acc[0], dq_acc[1]);
    dq_v.y = xa_pack_bf16x2_rn(dq_acc[2], dq_acc[3]);
    dq_v.z = xa_pack_bf16x2_rn(dq_acc[4], dq_acc[5]);
    dq_v.w = xa_pack_bf16x2_rn(dq_acc[6], dq_acc[7]);
    ((uint4*)(d_q_abs + q_off))[lane] = dq_v;

    // Wait for all warps to finish reading sX, then reuse sX[0..16] for q_abs and d_mixed.
    __syncthreads();
    ((uint4*)sX[hq])[lane]     = qv;
    ((uint4*)sX[8 + hq])[lane] = dmv;
    __syncthreads();

    for (int j = hq; j < len; j += 8) {
        float dx[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int h = 0; h < 8; ++h) {
            float dsh = sdS[h][j];
            float ph  = sP[h][j];
            uint4 qh  = ((const uint4*)sX[h])[lane];
            uint4 dmh = ((const uint4*)sX[8 + h])[lane];
            xa_axpy_bf16x8(dsh, qh, dx);
            xa_axpy_bf16x8(ph, dmh, dx);
        }
        float4* dst = (float4*)(d_X + (size_t)(r_start + j) * 256);
        dst[lane * 2]     = make_float4(dx[0], dx[1], dx[2], dx[3]);
        dst[lane * 2 + 1] = make_float4(dx[4], dx[5], dx[6], dx[7]);
    }
}

// -------------------------------------------------------------------------
// Ragged standard ego-query cross-attention (with coalesced shared K/V loads)
// for A/B comparison against the weight-absorbed kernel above.
// -------------------------------------------------------------------------
extern "C" __global__ void entity_xattn_ego_fwd_bf16_ragged(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned int* __restrict__ sample_offsets,
    const unsigned int* __restrict__ ego_mask,
    unsigned short* __restrict__ O,
    float* __restrict__ P,
    int B,
    int H_q,
    int H_kv,
    float scale
) {
    const int b = blockIdx.x;
    const int hq = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (b >= B || hq >= H_q) return;
    const int hkv = hq / (H_q / H_kv);

    const int r_start = (int)sample_offsets[b];
    const int r_end   = (int)sample_offsets[b + 1];
    const int len     = r_end - r_start;
    const bool q_valid = (ego_mask[b] != 0u) && (len > 0);
    const size_t q_off = ((size_t)b * H_q + hq) * 32;
    if (!q_valid) {
        P[q_off + lane] = 0.0f;
        O[q_off + lane] = 0u;
        return;
    }

    const float q_l = xa_bf16_to_f32(Q[q_off + lane]);
    const float NEG_INF = __int_as_float(0xff800000);
    float my_s = NEG_INF;
    for (int j = 0; j < len; ++j) {
        float kj = xa_bf16_to_f32(K[((size_t)(r_start + j) * H_kv + hkv) * 32 + lane]);
        float dot = xa_warp_sum(q_l * kj);
        if (lane == j) my_s = dot * scale;
    }
    const float row_max = xa_warp_max(my_s);
    const bool pair_valid = (lane < len);
    const float e = pair_valid ? expf(my_s - row_max) : 0.0f;
    const float lsum = xa_warp_sum(e);
    const float p = (pair_valid && lsum > 0.0f) ? (e / lsum) : 0.0f;
    P[q_off + lane] = p;

    float acc = 0.0f;
    for (int j = 0; j < len; ++j) {
        const float pj = __shfl_sync(0xffffffffu, p, j);
        acc = fmaf(pj, xa_bf16_to_f32(V[((size_t)(r_start + j) * H_kv + hkv) * 32 + lane]), acc);
    }
    O[q_off + lane] = xa_f32_to_bf16_rn(acc);
}

extern "C" __global__ void entity_xattn_ego_bwd_bf16_ragged(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const float* __restrict__ P,
    const unsigned short* __restrict__ dO,
    const unsigned int* __restrict__ sample_offsets,
    const unsigned int* __restrict__ ego_mask,
    unsigned short* __restrict__ dQ,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    int B,
    int H_q,
    int H_kv,
    int n_valid,
    int rows_pad,
    float scale
) {
    __shared__ float sQ[8][32];
    __shared__ float sdO[8][32];
    __shared__ float sP[8][32];
    __shared__ float sdS[8][32];

    const int bhkv = blockIdx.x;
    if (bhkv >= B * H_kv) return;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int group = H_q / H_kv;
    const int g = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hq = hkv * group + g;

    if (b == 0 && rows_pad > n_valid) {
        for (int r = n_valid + g; r < rows_pad; r += group) {
            size_t kv_t = ((size_t)r * H_kv + hkv) * 32 + lane;
            dK[kv_t] = 0u;
            dV[kv_t] = 0u;
        }
    }

    const int r_start = (int)sample_offsets[b];
    const int r_end   = (int)sample_offsets[b + 1];
    const int len     = r_end - r_start;
    const bool q_valid = (ego_mask[b] != 0u) && (len > 0);
    const size_t q_off = ((size_t)b * H_q + hq) * 32;
    if (!q_valid) {
        dQ[q_off + lane] = 0u;
        for (int j = g; j < len; j += group) {
            size_t kv_o = ((size_t)(r_start + j) * H_kv + hkv) * 32 + lane;
            dK[kv_o] = 0u;
            dV[kv_o] = 0u;
        }
        return;
    }

    const float q_l  = xa_bf16_to_f32(Q[q_off + lane]);
    const float do_l = xa_bf16_to_f32(dO[q_off + lane]);
    const float p    = P[q_off + lane];
    sQ[g][lane]  = q_l;
    sdO[g][lane] = do_l;

    float my_dp = 0.0f;
    for (int j = 0; j < len; ++j) {
        float vj = xa_bf16_to_f32(V[((size_t)(r_start + j) * H_kv + hkv) * 32 + lane]);
        float dp_j = xa_warp_sum(do_l * vj);
        if (lane == j) my_dp = dp_j;
    }
    const float d_dot = xa_warp_sum(p * my_dp);
    const float ds = (lane < len) ? (p * (my_dp - d_dot) * scale) : 0.0f;
    sP[g][lane]  = (lane < len) ? p : 0.0f;
    sdS[g][lane] = ds;

    float acc = 0.0f;
    for (int j = 0; j < len; ++j) {
        float dsj = __shfl_sync(0xffffffffu, ds, j);
        acc = fmaf(dsj, xa_bf16_to_f32(K[((size_t)(r_start + j) * H_kv + hkv) * 32 + lane]), acc);
    }
    dQ[q_off + lane] = xa_f32_to_bf16_rn(acc);
    __syncthreads();

    // Coalesced dK/dV writes: lane is feature dim d, warps split j in 0..len
    for (int j = g; j < len; j += group) {
        float ak = 0.0f;
        float av = 0.0f;
        for (int gg = 0; gg < group; ++gg) {
            ak = fmaf(sdS[gg][j], sQ[gg][lane], ak);
            av = fmaf(sP[gg][j], sdO[gg][lane], av);
        }
        size_t kv_o = ((size_t)(r_start + j) * H_kv + hkv) * 32 + lane;
        dK[kv_o] = xa_f32_to_bf16_rn(ak);
        dV[kv_o] = xa_f32_to_bf16_rn(av);
    }
}
