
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
