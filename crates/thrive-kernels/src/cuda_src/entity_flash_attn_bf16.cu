
#define ENTITY_FA_LD 40

__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

__device__ __forceinline__ unsigned int pack_bf16x2_rn(float lo, float hi) {
    unsigned int res;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(lo), "f"(hi));
    return res;
}

__device__ __forceinline__ float bf16_to_f32_rn(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ unsigned int smem_u32addr(const void* smem_ptr) {
    unsigned int addr;
    asm volatile(
        "{ .reg .u64 u64addr; cvta.to.shared.u64 u64addr, %1; cvt.u32.u64 %0, u64addr; }"
        : "=r"(addr) : "l"(smem_ptr)
    );
    return addr;
}

__device__ __forceinline__ void ldmatrix_x2(unsigned int& r0, unsigned int& r1, unsigned int addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x2_trans(unsigned int& r0, unsigned int& r1, unsigned int addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1) : "r"(addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ float dot_bf16x2(unsigned int a, unsigned int b) {
    float a0 = bf16_to_f32_rn((unsigned short)(a & 0xffffu));
    float a1 = bf16_to_f32_rn((unsigned short)(a >> 16));
    float b0 = bf16_to_f32_rn((unsigned short)(b & 0xffffu));
    float b1 = bf16_to_f32_rn((unsigned short)(b >> 16));
    return a0 * b0 + a1 * b1;
}

__device__ __forceinline__ float dot_bf16x8(uint4 a, uint4 b) {
    return dot_bf16x2(a.x, b.x) + dot_bf16x2(a.y, b.y)
         + dot_bf16x2(a.z, b.z) + dot_bf16x2(a.w, b.w);
}

// =========================================================================
// 1. SM 8.6 Tensor-Core Entity FlashAttention-2 Forward (N = 32, Dh = 32)
//    Layout: Q, O [B, 32, H_q, 32], K, V [B, 32, H_kv, 32]
//            entity_mask [B, 32] (u32: 0 = masked, nonzero = valid)
//            LSE [B, H_q, 32] (f32)
//            attn_weights_out nullable [B, H_q, 32, 32] (f32)
//    Coalesced 128-byte uint4 staging for K, V, Q, and O via smem!
//    gridDim.x = B * H_kv
//    blockDim.x = 64 * min(H_q / H_kv, 4) (128 threads for H_q=8, H_kv=4)
//    smem = (2 + g_parallel) * 32 * 40 * 2 bytes (10,240 B for H_q=8, H_kv=4)
// =========================================================================
extern "C" __global__ void entity_fa2_fwd_bf16(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned int* __restrict__ entity_mask,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    float* __restrict__ attn_weights_out,
    int B,
    int H_q,
    int H_kv,
    float scale
) {
    extern __shared__ unsigned short smem[];
    unsigned short* sK  = smem;                         // [32, 40] = 2560 B
    unsigned short* sV  = sK + 32 * ENTITY_FA_LD;       // [32, 40] = 2560 B
    unsigned short* sQO = sV + 32 * ENTITY_FA_LD;       // [g_parallel * 32, 40]

    const int bhkv = blockIdx.x;
    if (bhkv >= B * H_kv) return;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int group = H_q / H_kv;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2; // 0..7
    const int t = lane & 3;        // 0..3

    // Cooperative vectorized uint4 load of K[32, 32] and V[32, 32] (128 uint4s total)
    #pragma unroll
    for (int idx = tid; idx < 128; idx += blockDim.x) {
        int r = idx >> 2;        // 0..31
        int c8 = (idx & 3) * 8;  // 0, 8, 16, 24
        size_t kv_base = (((size_t)b * 32 + r) * H_kv + hkv) * 32 + c8;
        *(uint4*)(sK + r * ENTITY_FA_LD + c8) = *(const uint4*)(K + kv_base);
        *(uint4*)(sV + r * ENTITY_FA_LD + c8) = *(const uint4*)(V + kv_base);
    }

    // Load 32-bit per-sample entity mask into one register per warp
    const unsigned int mask_bits =
        __ballot_sync(0xffffffffu, entity_mask[(size_t)b * 32 + lane] != 0u);

    const int g_parallel = blockDim.x >> 6; // warps / 2
    const int warp_g = warp >> 1;
    const int q_half = warp & 1;
    const int q_warp_base = q_half * 16;
    const int q_row0 = q_warp_base + groupID;
    const int q_row1 = q_warp_base + groupID + 8;

    const bool row0_valid = ((mask_bits >> q_row0) & 1u) != 0u;
    const bool row1_valid = ((mask_bits >> q_row1) & 1u) != 0u;
    const bool has0 = row0_valid && (mask_bits != 0u);
    const bool has1 = row1_valid && (mask_bits != 0u);

    const int ld_r = lane & 7;
    const int ld_c = ((lane >> 3) & 1) * 8;
    const int ld_tr = lane & 15;
    const float NEG_INF = __int_as_float(0xff800000);

    for (int g_base = 0; g_base < group; g_base += g_parallel) {
        const int g_cnt = (group - g_base < g_parallel) ? (group - g_base) : g_parallel;
        const int elems_per_row = g_cnt * 4;
        const int total_q_vec = 32 * elems_per_row;

        // Coalesced 128-byte uint4 load of Q for all g_cnt heads in this GQA group
        for (int idx = tid; idx < total_q_vec; idx += blockDim.x) {
            int r = idx / elems_per_row;
            int rem = idx - r * elems_per_row;
            int gl = rem >> 2;
            int c8 = (rem & 3) * 8;
            int hq = hkv * group + g_base + gl;
            size_t q_off = (((size_t)b * 32 + r) * H_q + hq) * 32 + c8;
            *(uint4*)(sQO + (gl * 32 + r) * ENTITY_FA_LD + c8) = *(const uint4*)(Q + q_off);
        }
        __syncthreads();

        if (warp_g < g_cnt) {
            const int hq = hkv * group + g_base + warp_g;
            unsigned short* sQ_head = sQO + warp_g * 32 * ENTITY_FA_LD;

            unsigned int q_frag[2][4];
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                int d0 = kt * 16 + 2 * t;
                int d1 = d0 + 8;
                q_frag[kt][0] = *(const unsigned int*)(sQ_head + q_row0 * ENTITY_FA_LD + d0);
                q_frag[kt][1] = *(const unsigned int*)(sQ_head + q_row1 * ENTITY_FA_LD + d0);
                q_frag[kt][2] = *(const unsigned int*)(sQ_head + q_row0 * ENTITY_FA_LD + d1);
                q_frag[kt][3] = *(const unsigned int*)(sQ_head + q_row1 * ENTITY_FA_LD + d1);
            }

            // Step 1: S[16, 32] = Q[16, 32] @ sK[32, 32]^T
            float S[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] = 0.0f; S[nt][1] = 0.0f;
                S[nt][2] = 0.0f; S[nt][3] = 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    unsigned int b0, b1;
                    unsigned int addr = smem_u32addr(sK + (nt * 8 + ld_r) * ENTITY_FA_LD + kt * 16 + ld_c);
                    ldmatrix_x2(b0, b1, addr);
                    mma_m16n8k16_bf16(
                        S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                        q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                        b0, b1
                    );
                }
            }

            // Step 2: Single-tile exact quad-shuffle softmax with entity_mask
            float m0 = NEG_INF, m1 = NEG_INF;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int j0 = nt * 8 + 2 * t;
                int j1 = j0 + 1;
                bool k0 = ((mask_bits >> j0) & 1u) != 0u;
                bool k1 = ((mask_bits >> j1) & 1u) != 0u;
                S[nt][0] = (has0 && k0) ? (S[nt][0] * scale) : NEG_INF;
                S[nt][1] = (has0 && k1) ? (S[nt][1] * scale) : NEG_INF;
                S[nt][2] = (has1 && k0) ? (S[nt][2] * scale) : NEG_INF;
                S[nt][3] = (has1 && k1) ? (S[nt][3] * scale) : NEG_INF;
                m0 = fmaxf(m0, fmaxf(S[nt][0], S[nt][1]));
                m1 = fmaxf(m1, fmaxf(S[nt][2], S[nt][3]));
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

            float l0 = 0.0f, l1 = 0.0f;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int j0 = nt * 8 + 2 * t;
                int j1 = j0 + 1;
                bool k0 = ((mask_bits >> j0) & 1u) != 0u;
                bool k1 = ((mask_bits >> j1) & 1u) != 0u;
                float p00 = (has0 && k0) ? expf(S[nt][0] - m0) : 0.0f;
                float p01 = (has0 && k1) ? expf(S[nt][1] - m0) : 0.0f;
                float p10 = (has1 && k0) ? expf(S[nt][2] - m1) : 0.0f;
                float p11 = (has1 && k1) ? expf(S[nt][3] - m1) : 0.0f;
                S[nt][0] = p00; S[nt][1] = p01;
                S[nt][2] = p10; S[nt][3] = p11;
                l0 += p00 + p01;
                l1 += p10 + p11;
            }
            l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
            l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
            l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
            l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

            float inv_l0 = (has0 && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
            float inv_l1 = (has1 && l1 > 0.0f) ? (1.0f / l1) : 0.0f;

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                S[nt][0] *= inv_l0;
                S[nt][1] *= inv_l0;
                S[nt][2] *= inv_l1;
                S[nt][3] *= inv_l1;
                if (attn_weights_out != nullptr) {
                    int j0 = nt * 8 + 2 * t;
                    size_t w0 = (((size_t)b * H_q + hq) * 32 + q_row0) * 32 + j0;
                    size_t w1 = (((size_t)b * H_q + hq) * 32 + q_row1) * 32 + j0;
                    attn_weights_out[w0]     = S[nt][0];
                    attn_weights_out[w0 + 1] = S[nt][1];
                    attn_weights_out[w1]     = S[nt][2];
                    attn_weights_out[w1 + 1] = S[nt][3];
                }
            }

            // Step 3: O_acc[16, 32] = P_bf16[16, 32] @ sV[32, 32]
            float O_acc[4][4];
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f;
                O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
            }
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                unsigned int a0 = pack_bf16x2_rn(S[2 * kt][0],     S[2 * kt][1]);
                unsigned int a1 = pack_bf16x2_rn(S[2 * kt][2],     S[2 * kt][3]);
                unsigned int a2 = pack_bf16x2_rn(S[2 * kt + 1][0], S[2 * kt + 1][1]);
                unsigned int a3 = pack_bf16x2_rn(S[2 * kt + 1][2], S[2 * kt + 1][3]);
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    unsigned int b0, b1;
                    unsigned int addr = smem_u32addr(sV + (kt * 16 + ld_tr) * ENTITY_FA_LD + dt * 8);
                    ldmatrix_x2_trans(b0, b1, addr);
                    mma_m16n8k16_bf16(
                        O_acc[dt][0], O_acc[dt][1], O_acc[dt][2], O_acc[dt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }

            // Stage normalized O into sQO for coalesced uint4 global store, write LSE directly
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                *(unsigned int*)(sQ_head + q_row0 * ENTITY_FA_LD + dt * 8 + 2 * t) =
                    pack_bf16x2_rn(O_acc[dt][0], O_acc[dt][1]);
                *(unsigned int*)(sQ_head + q_row1 * ENTITY_FA_LD + dt * 8 + 2 * t) =
                    pack_bf16x2_rn(O_acc[dt][2], O_acc[dt][3]);
            }
            if (t == 0) {
                size_t lse_base = ((size_t)b * H_q + hq) * 32;
                LSE[lse_base + q_row0] = (has0 && l0 > 0.0f) ? (m0 + logf(l0)) : 0.0f;
                LSE[lse_base + q_row1] = (has1 && l1 > 0.0f) ? (m1 + logf(l1)) : 0.0f;
            }
        }
        __syncthreads();

        // Coalesced 128-byte uint4 store of O for all g_cnt heads in this GQA group
        for (int idx = tid; idx < total_q_vec; idx += blockDim.x) {
            int r = idx / elems_per_row;
            int rem = idx - r * elems_per_row;
            int gl = rem >> 2;
            int c8 = (rem & 3) * 8;
            int hq = hkv * group + g_base + gl;
            size_t o_off = (((size_t)b * 32 + r) * H_q + hq) * 32 + c8;
            *(uint4*)(O + o_off) = *(const uint4*)(sQO + (gl * 32 + r) * ENTITY_FA_LD + c8);
        }
        if (g_base + g_parallel < group) {
            __syncthreads();
        }
    }
}

// =========================================================================
// 2. SM 8.6 Tensor-Core Entity FlashAttention-2 Fused Backward (dQ + dK + dV)
//    Single kernel launch, zero scratch buffers, zero float atomics!
//    Coalesced uint4 loads & stores for Q, K, V, dO, O, dQ, dK, dV!
//    Deterministic FP32 register GQA reduction over g = 0..H_q/H_kv - 1.
//    gridDim.x = B * H_kv, blockDim.x = 64 (2 warps = 32 tokens)
//    smem = 6 * 32 * 40 * 2 + 2 * 32 * 4 = 15,616 bytes
// =========================================================================
extern "C" __global__ void entity_fa2_bwd_dq_dkdv_bf16(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ O,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const unsigned int* __restrict__ entity_mask,
    unsigned short* __restrict__ dQ,
    unsigned short* __restrict__ dK,
    unsigned short* __restrict__ dV,
    int B,
    int H_q,
    int H_kv,
    float scale
) {
    extern __shared__ unsigned short smem[];
    unsigned short* sK  = smem;                          // [32, 40] = 2560 B
    unsigned short* sV  = sK  + 32 * ENTITY_FA_LD;       // [32, 40] = 2560 B
    unsigned short* sQ  = sV  + 32 * ENTITY_FA_LD;       // [32, 40] = 2560 B
    unsigned short* sdO = sQ  + 32 * ENTITY_FA_LD;       // [32, 40] = 2560 B
    unsigned short* sP  = sdO + 32 * ENTITY_FA_LD;       // [32, 40] = 2560 B
    unsigned short* sdS = sP  + 32 * ENTITY_FA_LD;       // [32, 40] = 2560 B
    float* sLSE         = (float*)(sdS + 32 * ENTITY_FA_LD); // [32] = 128 B
    float* sD           = sLSE + 32;                     // [32] = 128 B

    const int bhkv = blockIdx.x;
    if (bhkv >= B * H_kv) return;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int group = H_q / H_kv;

    const int tid = threadIdx.x;   // 0..63
    const int warp = tid >> 5;     // 0 or 1
    const int lane = tid & 31;     // 0..31
    const int groupID = lane >> 2; // 0..7
    const int t = lane & 3;        // 0..3

    const int row_i = tid >> 1;        // 0..31
    const int half_d = (tid & 1) * 16; // 0 or 16

    // Load sK[32, 32] and sV[32, 32] once for all GQA query heads
    {
        size_t kv_base = (((size_t)b * 32 + row_i) * H_kv + hkv) * 32 + half_d;
        *(uint4*)(sK + row_i * ENTITY_FA_LD + half_d)     = *(const uint4*)(K + kv_base);
        *(uint4*)(sK + row_i * ENTITY_FA_LD + half_d + 8) = *(const uint4*)(K + kv_base + 8);
        *(uint4*)(sV + row_i * ENTITY_FA_LD + half_d)     = *(const uint4*)(V + kv_base);
        *(uint4*)(sV + row_i * ENTITY_FA_LD + half_d + 8) = *(const uint4*)(V + kv_base + 8);
    }

    const unsigned int mask_bits =
        __ballot_sync(0xffffffffu, entity_mask[(size_t)b * 32 + lane] != 0u);

    const int warp_base = warp * 16;
    const int r0 = warp_base + groupID;
    const int r1 = warp_base + groupID + 8;
    const bool r0_valid = (((mask_bits >> r0) & 1u) != 0u) && (mask_bits != 0u);
    const bool r1_valid = (((mask_bits >> r1) & 1u) != 0u) && (mask_bits != 0u);

    const int ld_r = lane & 7;
    const int ld_c = ((lane >> 3) & 1) * 8;
    const int ld_tr = lane & 15;

    float dk_acc[4][4];
    float dv_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;
        dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;
    }

    for (int g = 0; g < group; ++g) {
        const int hq = hkv * group + g;

        // Cooperative load of sQ, sdO and fused dot(dO, O) -> sD, plus sLSE
        {
            size_t q_base = (((size_t)b * 32 + row_i) * H_q + hq) * 32 + half_d;
            uint4 q0  = *(const uint4*)(Q  + q_base);
            uint4 q1  = *(const uint4*)(Q  + q_base + 8);
            uint4 do0 = *(const uint4*)(dO + q_base);
            uint4 do1 = *(const uint4*)(dO + q_base + 8);
            uint4 o0  = *(const uint4*)(O  + q_base);
            uint4 o1  = *(const uint4*)(O  + q_base + 8);
            *(uint4*)(sQ  + row_i * ENTITY_FA_LD + half_d)     = q0;
            *(uint4*)(sQ  + row_i * ENTITY_FA_LD + half_d + 8) = q1;
            *(uint4*)(sdO + row_i * ENTITY_FA_LD + half_d)     = do0;
            *(uint4*)(sdO + row_i * ENTITY_FA_LD + half_d + 8) = do1;

            float d_part = dot_bf16x8(do0, o0) + dot_bf16x8(do1, o1);
            d_part += __shfl_xor_sync(0xffffffffu, d_part, 1);
            if ((tid & 1) == 0) {
                sD[row_i] = d_part;
                sLSE[row_i] = LSE[((size_t)b * H_q + hq) * 32 + row_i];
            }
        }
        __syncthreads();

        // Load warp's 16 rows of Q and dO into MMA A-fragments
        unsigned int q_frag[2][4];
        unsigned int do_frag[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int c0 = kt * 16 + 2 * t;
            int c1 = c0 + 8;
            q_frag[kt][0]  = *(const unsigned int*)(sQ  + r0 * ENTITY_FA_LD + c0);
            q_frag[kt][1]  = *(const unsigned int*)(sQ  + r1 * ENTITY_FA_LD + c0);
            q_frag[kt][2]  = *(const unsigned int*)(sQ  + r0 * ENTITY_FA_LD + c1);
            q_frag[kt][3]  = *(const unsigned int*)(sQ  + r1 * ENTITY_FA_LD + c1);
            do_frag[kt][0] = *(const unsigned int*)(sdO + r0 * ENTITY_FA_LD + c0);
            do_frag[kt][1] = *(const unsigned int*)(sdO + r1 * ENTITY_FA_LD + c0);
            do_frag[kt][2] = *(const unsigned int*)(sdO + r0 * ENTITY_FA_LD + c1);
            do_frag[kt][3] = *(const unsigned int*)(sdO + r1 * ENTITY_FA_LD + c1);
        }

        // Compute S = Q @ K^T and dP = dO @ V^T once (shared by dQ, dK, dV!)
        float S[4][4];
        float dP[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            S[nt][0] = 0.0f;  S[nt][1] = 0.0f;  S[nt][2] = 0.0f;  S[nt][3] = 0.0f;
            dP[nt][0] = 0.0f; dP[nt][1] = 0.0f; dP[nt][2] = 0.0f; dP[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                unsigned int bk0, bk1, bv0, bv1;
                ldmatrix_x2(bk0, bk1, smem_u32addr(sK + (nt * 8 + ld_r) * ENTITY_FA_LD + kt * 16 + ld_c));
                mma_m16n8k16_bf16(
                    S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    bk0, bk1
                );
                ldmatrix_x2(bv0, bv1, smem_u32addr(sV + (nt * 8 + ld_r) * ENTITY_FA_LD + kt * 16 + ld_c));
                mma_m16n8k16_bf16(
                    dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
                    do_frag[kt][0], do_frag[kt][1], do_frag[kt][2], do_frag[kt][3],
                    bv0, bv1
                );
            }
        }

        // Compute P and dS in FP32, store to sP/sdS (BF16) and keep ds_frag in registers
        const float lse0 = sLSE[r0];
        const float lse1 = sLSE[r1];
        const float d0_v = sD[r0];
        const float d1_v = sD[r1];

        unsigned int ds_frag[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int nt0 = 2 * kt;
            int nt1 = nt0 + 1;
            int j0a = nt0 * 8 + 2 * t;
            int j0b = j0a + 1;
            int j1a = nt1 * 8 + 2 * t;
            int j1b = j1a + 1;

            bool c0a = ((mask_bits >> j0a) & 1u) != 0u;
            bool c0b = ((mask_bits >> j0b) & 1u) != 0u;
            bool c1a = ((mask_bits >> j1a) & 1u) != 0u;
            bool c1b = ((mask_bits >> j1b) & 1u) != 0u;

            float p00 = (r0_valid && c0a) ? expf(S[nt0][0] * scale - lse0) : 0.0f;
            float p01 = (r0_valid && c0b) ? expf(S[nt0][1] * scale - lse0) : 0.0f;
            float p10 = (r1_valid && c0a) ? expf(S[nt0][2] * scale - lse1) : 0.0f;
            float p11 = (r1_valid && c0b) ? expf(S[nt0][3] * scale - lse1) : 0.0f;
            float p20 = (r0_valid && c1a) ? expf(S[nt1][0] * scale - lse0) : 0.0f;
            float p21 = (r0_valid && c1b) ? expf(S[nt1][1] * scale - lse0) : 0.0f;
            float p30 = (r1_valid && c1a) ? expf(S[nt1][2] * scale - lse1) : 0.0f;
            float p31 = (r1_valid && c1b) ? expf(S[nt1][3] * scale - lse1) : 0.0f;

            float ds00 = p00 * (dP[nt0][0] - d0_v) * scale;
            float ds01 = p01 * (dP[nt0][1] - d0_v) * scale;
            float ds10 = p10 * (dP[nt0][2] - d1_v) * scale;
            float ds11 = p11 * (dP[nt0][3] - d1_v) * scale;
            float ds20 = p20 * (dP[nt1][0] - d0_v) * scale;
            float ds21 = p21 * (dP[nt1][1] - d0_v) * scale;
            float ds30 = p30 * (dP[nt1][2] - d1_v) * scale;
            float ds31 = p31 * (dP[nt1][3] - d1_v) * scale;

            *(unsigned int*)(sP + r0 * ENTITY_FA_LD + j0a) = pack_bf16x2_rn(p00, p01);
            *(unsigned int*)(sP + r1 * ENTITY_FA_LD + j0a) = pack_bf16x2_rn(p10, p11);
            *(unsigned int*)(sP + r0 * ENTITY_FA_LD + j1a) = pack_bf16x2_rn(p20, p21);
            *(unsigned int*)(sP + r1 * ENTITY_FA_LD + j1a) = pack_bf16x2_rn(p30, p31);

            unsigned int d0p = pack_bf16x2_rn(ds00, ds01);
            unsigned int d1p = pack_bf16x2_rn(ds10, ds11);
            unsigned int d2p = pack_bf16x2_rn(ds20, ds21);
            unsigned int d3p = pack_bf16x2_rn(ds30, ds31);
            *(unsigned int*)(sdS + r0 * ENTITY_FA_LD + j0a) = d0p;
            *(unsigned int*)(sdS + r1 * ENTITY_FA_LD + j0a) = d1p;
            *(unsigned int*)(sdS + r0 * ENTITY_FA_LD + j1a) = d2p;
            *(unsigned int*)(sdS + r1 * ENTITY_FA_LD + j1a) = d3p;

            ds_frag[kt][0] = d0p;
            ds_frag[kt][1] = d1p;
            ds_frag[kt][2] = d2p;
            ds_frag[kt][3] = d3p;
        }

        // Compute dQ[16, 32] = dS[16, 32] @ sK[32, 32] into registers
        float dq_acc[4][4];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f;
            dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                unsigned int bk0, bk1;
                ldmatrix_x2_trans(bk0, bk1, smem_u32addr(sK + (kt * 16 + ld_tr) * ENTITY_FA_LD + dt * 8));
                mma_m16n8k16_bf16(
                    dq_acc[dt][0], dq_acc[dt][1], dq_acc[dt][2], dq_acc[dt][3],
                    ds_frag[kt][0], ds_frag[kt][1], ds_frag[kt][2], ds_frag[kt][3],
                    bk0, bk1
                );
            }
        }
        __syncthreads();

        // Accumulate dV += P^T @ dO and dK += dS^T @ Q deterministically across GQA group
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            unsigned int pa0, pa1, pa2, pa3;
            ldmatrix_x2_trans(pa0, pa2, smem_u32addr(sP  + (kt * 16 + ld_tr) * ENTITY_FA_LD + warp_base));
            ldmatrix_x2_trans(pa1, pa3, smem_u32addr(sP  + (kt * 16 + ld_tr) * ENTITY_FA_LD + warp_base + 8));

            unsigned int da0, da1, da2, da3;
            ldmatrix_x2_trans(da0, da2, smem_u32addr(sdS + (kt * 16 + ld_tr) * ENTITY_FA_LD + warp_base));
            ldmatrix_x2_trans(da1, da3, smem_u32addr(sdS + (kt * 16 + ld_tr) * ENTITY_FA_LD + warp_base + 8));

            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                unsigned int bo0, bo1, bq0, bq1;
                ldmatrix_x2_trans(bo0, bo1, smem_u32addr(sdO + (kt * 16 + ld_tr) * ENTITY_FA_LD + dt * 8));
                mma_m16n8k16_bf16(
                    dv_acc[dt][0], dv_acc[dt][1], dv_acc[dt][2], dv_acc[dt][3],
                    pa0, pa1, pa2, pa3, bo0, bo1
                );
                ldmatrix_x2_trans(bq0, bq1, smem_u32addr(sQ  + (kt * 16 + ld_tr) * ENTITY_FA_LD + dt * 8));
                mma_m16n8k16_bf16(
                    dk_acc[dt][0], dk_acc[dt][1], dk_acc[dt][2], dk_acc[dt][3],
                    da0, da1, da2, da3, bq0, bq1
                );
            }
        }
        __syncthreads();

        // Reuse sP to stage dQ for coalesced uint4 global writes
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            *(unsigned int*)(sP + r0 * ENTITY_FA_LD + dt * 8 + 2 * t) =
                pack_bf16x2_rn(dq_acc[dt][0], dq_acc[dt][1]);
            *(unsigned int*)(sP + r1 * ENTITY_FA_LD + dt * 8 + 2 * t) =
                pack_bf16x2_rn(dq_acc[dt][2], dq_acc[dt][3]);
        }
        __syncthreads();
        {
            size_t dq_base = (((size_t)b * 32 + row_i) * H_q + hq) * 32 + half_d;
            *(uint4*)(dQ + dq_base)     = *(const uint4*)(sP + row_i * ENTITY_FA_LD + half_d);
            *(uint4*)(dQ + dq_base + 8) = *(const uint4*)(sP + row_i * ENTITY_FA_LD + half_d + 8);
        }
        if (g + 1 < group) {
            __syncthreads();
        }
    }

    // Reuse sK and sV to stage deterministically GQA-accumulated dK and dV for coalesced uint4 writes
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        *(unsigned int*)(sK + r0 * ENTITY_FA_LD + dt * 8 + 2 * t) =
            pack_bf16x2_rn(dk_acc[dt][0], dk_acc[dt][1]);
        *(unsigned int*)(sK + r1 * ENTITY_FA_LD + dt * 8 + 2 * t) =
            pack_bf16x2_rn(dk_acc[dt][2], dk_acc[dt][3]);
        *(unsigned int*)(sV + r0 * ENTITY_FA_LD + dt * 8 + 2 * t) =
            pack_bf16x2_rn(dv_acc[dt][0], dv_acc[dt][1]);
        *(unsigned int*)(sV + r1 * ENTITY_FA_LD + dt * 8 + 2 * t) =
            pack_bf16x2_rn(dv_acc[dt][2], dv_acc[dt][3]);
    }
    __syncthreads();
    {
        size_t kv_base = (((size_t)b * 32 + row_i) * H_kv + hkv) * 32 + half_d;
        *(uint4*)(dK + kv_base)     = *(const uint4*)(sK + row_i * ENTITY_FA_LD + half_d);
        *(uint4*)(dK + kv_base + 8) = *(const uint4*)(sK + row_i * ENTITY_FA_LD + half_d + 8);
        *(uint4*)(dV + kv_base)     = *(const uint4*)(sV + row_i * ENTITY_FA_LD + half_d);
        *(uint4*)(dV + kv_base + 8) = *(const uint4*)(sV + row_i * ENTITY_FA_LD + half_d + 8);
    }
}

// =========================================================================
// 3. Exact FP32 Entity Attention Forward & Fused Backward (N = 32, Dh = 32)
//    Deterministic zero-atomic FP32 path for high-precision KS-4 verification
//    and optional FP32 inference/training.
//    gridDim.x = B * H_q (fwd), gridDim.x = B * H_kv (bwd), blockDim.x = 32
// =========================================================================
extern "C" __global__ void entity_fa2_fwd_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const unsigned int* __restrict__ entity_mask,
    float* __restrict__ O,
    float* __restrict__ LSE,
    float* __restrict__ attn_weights_out,
    int B,
    int H_q,
    int H_kv,
    float scale
) {
    const int bh = blockIdx.x;
    if (bh >= B * H_q) return;
    const int b = bh / H_q;
    const int hq = bh % H_q;
    const int hkv = hq / (H_q / H_kv);
    const int i = threadIdx.x; // 0..31 (one thread per query token)

    __shared__ float sK[32][32];
    __shared__ float sV[32][32];

    const unsigned int mask_bits =
        __ballot_sync(0xffffffffu, entity_mask[(size_t)b * 32 + i] != 0u);

    size_t kv_row = (((size_t)b * 32 + i) * H_kv + hkv) * 32;
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        sK[i][d] = K[kv_row + d];
        sV[i][d] = V[kv_row + d];
    }
    __syncthreads();

    const size_t q_row = (((size_t)b * 32 + i) * H_q + hq) * 32;
    float q_reg[32];
    #pragma unroll
    for (int d = 0; d < 32; ++d) q_reg[d] = Q[q_row + d];

    bool row_valid = (((mask_bits >> i) & 1u) != 0u) && (mask_bits != 0u);
    float scores[32];
    float row_max = -1e38f;
    for (int j = 0; j < 32; ++j) {
        if (row_valid && (((mask_bits >> j) & 1u) != 0u)) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < 32; ++d) dot += q_reg[d] * sK[j][d];
            float sv = dot * scale;
            scores[j] = sv;
            if (sv > row_max) row_max = sv;
        } else {
            scores[j] = -1e38f;
        }
    }

    float lsum = 0.0f;
    for (int j = 0; j < 32; ++j) {
        if (row_valid && (((mask_bits >> j) & 1u) != 0u)) {
            float e = expf(scores[j] - row_max);
            scores[j] = e;
            lsum += e;
        } else {
            scores[j] = 0.0f;
        }
    }
    float inv_l = (row_valid && lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    for (int j = 0; j < 32; ++j) {
        scores[j] *= inv_l;
        if (attn_weights_out != nullptr) {
            attn_weights_out[(((size_t)b * H_q + hq) * 32 + i) * 32 + j] = scores[j];
        }
    }
    LSE[((size_t)b * H_q + hq) * 32 + i] = (row_valid && lsum > 0.0f) ? (row_max + logf(lsum)) : 0.0f;

    for (int d = 0; d < 32; ++d) {
        float acc = 0.0f;
        for (int j = 0; j < 32; ++j) {
            acc += scores[j] * sV[j][d];
        }
        O[q_row + d] = acc;
    }
}

extern "C" __global__ void entity_fa2_bwd_dq_dkdv_f32(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    const float* __restrict__ O,
    const float* __restrict__ dO,
    const float* __restrict__ LSE,
    const unsigned int* __restrict__ entity_mask,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int B,
    int H_q,
    int H_kv,
    float scale
) {
    const int bhkv = blockIdx.x;
    if (bhkv >= B * H_kv) return;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int group = H_q / H_kv;
    const int tid = threadIdx.x; // 0..31

    __shared__ float sK[32][32];
    __shared__ float sV[32][32];
    __shared__ float sQ[32][32];
    __shared__ float sdO[32][32];
    __shared__ float sP[32][32];
    __shared__ float sdS[32][32];

    const unsigned int mask_bits =
        __ballot_sync(0xffffffffu, entity_mask[(size_t)b * 32 + tid] != 0u);

    const size_t kv_row = (((size_t)b * 32 + tid) * H_kv + hkv) * 32;
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        sK[tid][d] = K[kv_row + d];
        sV[tid][d] = V[kv_row + d];
    }

    float dk_reg[32];
    float dv_reg[32];
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        dk_reg[d] = 0.0f;
        dv_reg[d] = 0.0f;
    }

    const bool row_valid = (((mask_bits >> tid) & 1u) != 0u) && (mask_bits != 0u);

    for (int g = 0; g < group; ++g) {
        const int hq = hkv * group + g;
        const size_t q_row = (((size_t)b * 32 + tid) * H_q + hq) * 32;

        float d_dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            float qv = Q[q_row + d];
            float dov = dO[q_row + d];
            float ov = O[q_row + d];
            sQ[tid][d] = qv;
            sdO[tid][d] = dov;
            d_dot += dov * ov;
        }
        float lse_i = LSE[((size_t)b * H_q + hq) * 32 + tid];
        __syncthreads();

        // Thread tid computes row tid of P, dS and dQ[tid, :]
        for (int j = 0; j < 32; ++j) {
            if (row_valid && (((mask_bits >> j) & 1u) != 0u)) {
                float s_ij = 0.0f;
                float dp_ij = 0.0f;
                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    s_ij  += sQ[tid][d]  * sK[j][d];
                    dp_ij += sdO[tid][d] * sV[j][d];
                }
                float p_ij = expf(s_ij * scale - lse_i);
                sP[tid][j]  = p_ij;
                sdS[tid][j] = p_ij * (dp_ij - d_dot) * scale;
            } else {
                sP[tid][j]  = 0.0f;
                sdS[tid][j] = 0.0f;
            }
        }
        for (int d = 0; d < 32; ++d) {
            float acc = 0.0f;
            for (int j = 0; j < 32; ++j) acc += sdS[tid][j] * sK[j][d];
            dQ[q_row + d] = acc;
        }
        __syncthreads();

        // Thread tid accumulates column tid of P^T @ dO and dS^T @ Q into dV[tid, :], dK[tid, :]
        for (int d = 0; d < 32; ++d) {
            float acc_v = 0.0f;
            float acc_k = 0.0f;
            for (int i = 0; i < 32; ++i) {
                acc_v += sP[i][tid]  * sdO[i][d];
                acc_k += sdS[i][tid] * sQ[i][d];
            }
            dv_reg[d] += acc_v;
            dk_reg[d] += acc_k;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        dK[kv_row + d] = dk_reg[d];
        dV[kv_row + d] = dv_reg[d];
    }
}

// =========================================================================
// 4. Ragged (Valid-Token-Compacted) SM 8.6 Tensor-Core Entity FA-2 (len <= 32, Dh = 32)
//    Reads/writes compact [rows_pad, H, 32] directly using sample_offsets[B + 1].
//    Zero scatter/gather kernels; zeroes tail rows [n_valid, rows_pad) from b == 0 blocks.
//    When len <= 16, skips the upper query warp and second key/value tile (4x fewer MMAs).
// =========================================================================
extern "C" __global__ void entity_fa2_fwd_bf16_ragged(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned int* __restrict__ sample_offsets,
    unsigned short* __restrict__ O,
    float* __restrict__ LSE,
    int B,
    int H_q,
    int H_kv,
    int n_valid,
    int rows_pad,
    float scale
) {
    extern __shared__ unsigned short smem[];
    unsigned short* sK  = smem;
    unsigned short* sV  = sK + 32 * ENTITY_FA_LD;
    unsigned short* sQO = sV + 32 * ENTITY_FA_LD;

    const int bhkv = blockIdx.x;
    if (bhkv >= B * H_kv) return;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int group = H_q / H_kv;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int t = lane & 3;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    // Zero alignment-tail rows [n_valid, rows_pad) before any early return (each hkv block covers its own heads).
    if (b == 0 && rows_pad > n_valid) {
        const int tail = rows_pad - n_valid;
        const int vecs_per_row = group * 4;
        const int total_tail = tail * vecs_per_row;
        for (int idx = tid; idx < total_tail; idx += blockDim.x) {
            int tr = idx / vecs_per_row;
            int rem = idx - tr * vecs_per_row;
            int gl = rem >> 2;
            int c8 = (rem & 3) * 8;
            int hq = hkv * group + gl;
            size_t o_off = ((size_t)(n_valid + tr) * H_q + hq) * 32 + c8;
            *(uint4*)(O + o_off) = z4;
        }
    }

    const int r_start = (int)sample_offsets[b];
    const int r_end   = (int)sample_offsets[b + 1];
    const int len     = r_end - r_start;
    if (len <= 0) {
        for (int idx = tid; idx < group * 32; idx += blockDim.x) {
            int gl = idx >> 5;
            int r  = idx & 31;
            LSE[((size_t)b * H_q + hkv * group + gl) * 32 + r] = 0.0f;
        }
        return;
    }

    const bool short_seq = (len <= 16);
    const int kv_vecs = short_seq ? 64 : 128;
    for (int idx = tid; idx < kv_vecs; idx += blockDim.x) {
        int r = idx >> 2;
        int c8 = (idx & 3) * 8;
        if (r < len) {
            size_t kv_base = ((size_t)(r_start + r) * H_kv + hkv) * 32 + c8;
            *(uint4*)(sK + r * ENTITY_FA_LD + c8) = *(const uint4*)(K + kv_base);
            *(uint4*)(sV + r * ENTITY_FA_LD + c8) = *(const uint4*)(V + kv_base);
        } else {
            *(uint4*)(sK + r * ENTITY_FA_LD + c8) = z4;
            *(uint4*)(sV + r * ENTITY_FA_LD + c8) = z4;
        }
    }

    const unsigned int mask_bits = (len >= 32) ? 0xffffffffu : ((1u << len) - 1u);
    const int g_parallel = blockDim.x >> 6;
    const int warp_g = warp >> 1;
    const int q_half = warp & 1;
    const int q_warp_base = q_half * 16;
    const int q_row0 = q_warp_base + groupID;
    const int q_row1 = q_warp_base + groupID + 8;
    const bool has0 = (q_row0 < len);
    const bool has1 = (q_row1 < len);

    const int ld_r = lane & 7;
    const int ld_c = ((lane >> 3) & 1) * 8;
    const int ld_tr = lane & 15;
    const float NEG_INF = __int_as_float(0xff800000);
    const int q_rows_load = short_seq ? 16 : 32;

    for (int g_base = 0; g_base < group; g_base += g_parallel) {
        const int g_cnt = (group - g_base < g_parallel) ? (group - g_base) : g_parallel;
        const int elems_per_row = g_cnt * 4;
        const int total_q_vec = q_rows_load * elems_per_row;

        for (int idx = tid; idx < total_q_vec; idx += blockDim.x) {
            int r = idx / elems_per_row;
            int rem = idx - r * elems_per_row;
            int gl = rem >> 2;
            int c8 = (rem & 3) * 8;
            int hq = hkv * group + g_base + gl;
            if (r < len) {
                size_t q_off = ((size_t)(r_start + r) * H_q + hq) * 32 + c8;
                *(uint4*)(sQO + (gl * 32 + r) * ENTITY_FA_LD + c8) = *(const uint4*)(Q + q_off);
            } else {
                *(uint4*)(sQO + (gl * 32 + r) * ENTITY_FA_LD + c8) = z4;
            }
        }
        __syncthreads();

        if (warp_g < g_cnt) {
            const int hq = hkv * group + g_base + warp_g;
            if (short_seq && q_half == 1) {
                if (t == 0) {
                    size_t lse_base = ((size_t)b * H_q + hq) * 32;
                    LSE[lse_base + q_row0] = 0.0f;
                    LSE[lse_base + q_row1] = 0.0f;
                }
            } else {
                unsigned short* sQ_head = sQO + warp_g * 32 * ENTITY_FA_LD;
                unsigned int q_frag[2][4];
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    int d0 = kt * 16 + 2 * t;
                    int d1 = d0 + 8;
                    q_frag[kt][0] = *(const unsigned int*)(sQ_head + q_row0 * ENTITY_FA_LD + d0);
                    q_frag[kt][1] = *(const unsigned int*)(sQ_head + q_row1 * ENTITY_FA_LD + d0);
                    q_frag[kt][2] = *(const unsigned int*)(sQ_head + q_row0 * ENTITY_FA_LD + d1);
                    q_frag[kt][3] = *(const unsigned int*)(sQ_head + q_row1 * ENTITY_FA_LD + d1);
                }

                float S[4][4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    S[nt][0] = 0.0f; S[nt][1] = 0.0f;
                    S[nt][2] = 0.0f; S[nt][3] = 0.0f;
                }
                const int nt_lim = short_seq ? 2 : 4;
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) {
                    for (int nt = 0; nt < nt_lim; ++nt) {
                        unsigned int b0, b1;
                        unsigned int addr = smem_u32addr(sK + (nt * 8 + ld_r) * ENTITY_FA_LD + kt * 16 + ld_c);
                        ldmatrix_x2(b0, b1, addr);
                        mma_m16n8k16_bf16(
                            S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                            q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                            b0, b1
                        );
                    }
                }

                float m0 = NEG_INF, m1 = NEG_INF;
                for (int nt = 0; nt < nt_lim; ++nt) {
                    int j0 = nt * 8 + 2 * t;
                    int j1 = j0 + 1;
                    bool k0 = ((mask_bits >> j0) & 1u) != 0u;
                    bool k1 = ((mask_bits >> j1) & 1u) != 0u;
                    S[nt][0] = (has0 && k0) ? (S[nt][0] * scale) : NEG_INF;
                    S[nt][1] = (has0 && k1) ? (S[nt][1] * scale) : NEG_INF;
                    S[nt][2] = (has1 && k0) ? (S[nt][2] * scale) : NEG_INF;
                    S[nt][3] = (has1 && k1) ? (S[nt][3] * scale) : NEG_INF;
                    m0 = fmaxf(m0, fmaxf(S[nt][0], S[nt][1]));
                    m1 = fmaxf(m1, fmaxf(S[nt][2], S[nt][3]));
                }
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
                m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
                m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));

                float l0 = 0.0f, l1 = 0.0f;
                for (int nt = 0; nt < nt_lim; ++nt) {
                    int j0 = nt * 8 + 2 * t;
                    int j1 = j0 + 1;
                    bool k0 = ((mask_bits >> j0) & 1u) != 0u;
                    bool k1 = ((mask_bits >> j1) & 1u) != 0u;
                    float p00 = (has0 && k0) ? expf(S[nt][0] - m0) : 0.0f;
                    float p01 = (has0 && k1) ? expf(S[nt][1] - m0) : 0.0f;
                    float p10 = (has1 && k0) ? expf(S[nt][2] - m1) : 0.0f;
                    float p11 = (has1 && k1) ? expf(S[nt][3] - m1) : 0.0f;
                    S[nt][0] = p00; S[nt][1] = p01;
                    S[nt][2] = p10; S[nt][3] = p11;
                    l0 += p00 + p01;
                    l1 += p10 + p11;
                }
                l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
                l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
                l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
                l1 += __shfl_xor_sync(0xffffffffu, l1, 2);

                float inv_l0 = (has0 && l0 > 0.0f) ? (1.0f / l0) : 0.0f;
                float inv_l1 = (has1 && l1 > 0.0f) ? (1.0f / l1) : 0.0f;
                for (int nt = 0; nt < nt_lim; ++nt) {
                    S[nt][0] *= inv_l0;
                    S[nt][1] *= inv_l0;
                    S[nt][2] *= inv_l1;
                    S[nt][3] *= inv_l1;
                }

                float O_acc[4][4];
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    O_acc[dt][0] = 0.0f; O_acc[dt][1] = 0.0f;
                    O_acc[dt][2] = 0.0f; O_acc[dt][3] = 0.0f;
                }
                const int kt_lim = short_seq ? 1 : 2;
                for (int kt = 0; kt < kt_lim; ++kt) {
                    unsigned int a0 = pack_bf16x2_rn(S[2 * kt][0],     S[2 * kt][1]);
                    unsigned int a1 = pack_bf16x2_rn(S[2 * kt][2],     S[2 * kt][3]);
                    unsigned int a2 = pack_bf16x2_rn(S[2 * kt + 1][0], S[2 * kt + 1][1]);
                    unsigned int a3 = pack_bf16x2_rn(S[2 * kt + 1][2], S[2 * kt + 1][3]);
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        unsigned int b0, b1;
                        unsigned int addr = smem_u32addr(sV + (kt * 16 + ld_tr) * ENTITY_FA_LD + dt * 8);
                        ldmatrix_x2_trans(b0, b1, addr);
                        mma_m16n8k16_bf16(
                            O_acc[dt][0], O_acc[dt][1], O_acc[dt][2], O_acc[dt][3],
                            a0, a1, a2, a3, b0, b1
                        );
                    }
                }

                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    *(unsigned int*)(sQ_head + q_row0 * ENTITY_FA_LD + dt * 8 + 2 * t) =
                        pack_bf16x2_rn(O_acc[dt][0], O_acc[dt][1]);
                    *(unsigned int*)(sQ_head + q_row1 * ENTITY_FA_LD + dt * 8 + 2 * t) =
                        pack_bf16x2_rn(O_acc[dt][2], O_acc[dt][3]);
                }
                if (t == 0) {
                    size_t lse_base = ((size_t)b * H_q + hq) * 32;
                    LSE[lse_base + q_row0] = (has0 && l0 > 0.0f) ? (m0 + logf(l0)) : 0.0f;
                    LSE[lse_base + q_row1] = (has1 && l1 > 0.0f) ? (m1 + logf(l1)) : 0.0f;
                }
            }
        }
        __syncthreads();

        const int total_out_vec = len * elems_per_row;
        for (int idx = tid; idx < total_out_vec; idx += blockDim.x) {
            int r = idx / elems_per_row;
            int rem = idx - r * elems_per_row;
            int gl = rem >> 2;
            int c8 = (rem & 3) * 8;
            int hq = hkv * group + g_base + gl;
            size_t o_off = ((size_t)(r_start + r) * H_q + hq) * 32 + c8;
            *(uint4*)(O + o_off) = *(const uint4*)(sQO + (gl * 32 + r) * ENTITY_FA_LD + c8);
        }
        if (g_base + g_parallel < group) {
            __syncthreads();
        }
    }
}

extern "C" __global__ void entity_fa2_bwd_dq_dkdv_bf16_ragged(
    const unsigned short* __restrict__ Q,
    const unsigned short* __restrict__ K,
    const unsigned short* __restrict__ V,
    const unsigned short* __restrict__ O,
    const unsigned short* __restrict__ dO,
    const float* __restrict__ LSE,
    const unsigned int* __restrict__ sample_offsets,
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
    extern __shared__ unsigned short smem[];
    unsigned short* sK  = smem;
    unsigned short* sV  = sK  + 32 * ENTITY_FA_LD;
    unsigned short* sQ  = sV  + 32 * ENTITY_FA_LD;
    unsigned short* sdO = sQ  + 32 * ENTITY_FA_LD;
    unsigned short* sP  = sdO + 32 * ENTITY_FA_LD;
    unsigned short* sdS = sP  + 32 * ENTITY_FA_LD;
    float* sLSE         = (float*)(sdS + 32 * ENTITY_FA_LD);
    float* sD           = sLSE + 32;

    const int bhkv = blockIdx.x;
    if (bhkv >= B * H_kv) return;
    const int b = bhkv / H_kv;
    const int hkv = bhkv % H_kv;
    const int group = H_q / H_kv;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int groupID = lane >> 2;
    const int t = lane & 3;
    const int row_i = tid >> 1;
    const int half_d = (tid & 1) * 16;
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);

    if (b == 0 && rows_pad > n_valid) {
        const int tail = rows_pad - n_valid;
        for (int tr = row_i; tr < tail; tr += 32) {
            size_t kv_t = ((size_t)(n_valid + tr) * H_kv + hkv) * 32 + half_d;
            *(uint4*)(dK + kv_t)     = z4;
            *(uint4*)(dK + kv_t + 8) = z4;
            *(uint4*)(dV + kv_t)     = z4;
            *(uint4*)(dV + kv_t + 8) = z4;
            for (int g = 0; g < group; ++g) {
                int hq = hkv * group + g;
                size_t q_t = ((size_t)(n_valid + tr) * H_q + hq) * 32 + half_d;
                *(uint4*)(dQ + q_t)     = z4;
                *(uint4*)(dQ + q_t + 8) = z4;
            }
        }
    }

    const int r_start = (int)sample_offsets[b];
    const int r_end   = (int)sample_offsets[b + 1];
    const int len     = r_end - r_start;
    if (len <= 0) return;

    if (row_i < len) {
        size_t kv_base = ((size_t)(r_start + row_i) * H_kv + hkv) * 32 + half_d;
        *(uint4*)(sK + row_i * ENTITY_FA_LD + half_d)     = *(const uint4*)(K + kv_base);
        *(uint4*)(sK + row_i * ENTITY_FA_LD + half_d + 8) = *(const uint4*)(K + kv_base + 8);
        *(uint4*)(sV + row_i * ENTITY_FA_LD + half_d)     = *(const uint4*)(V + kv_base);
        *(uint4*)(sV + row_i * ENTITY_FA_LD + half_d + 8) = *(const uint4*)(V + kv_base + 8);
    } else {
        *(uint4*)(sK + row_i * ENTITY_FA_LD + half_d)     = z4;
        *(uint4*)(sK + row_i * ENTITY_FA_LD + half_d + 8) = z4;
        *(uint4*)(sV + row_i * ENTITY_FA_LD + half_d)     = z4;
        *(uint4*)(sV + row_i * ENTITY_FA_LD + half_d + 8) = z4;
    }

    const unsigned int mask_bits = (len >= 32) ? 0xffffffffu : ((1u << len) - 1u);
    const int warp_base = warp * 16;
    const int r0 = warp_base + groupID;
    const int r1 = warp_base + groupID + 8;
    const bool r0_valid = (r0 < len);
    const bool r1_valid = (r1 < len);

    const int ld_r = lane & 7;
    const int ld_c = ((lane >> 3) & 1) * 8;
    const int ld_tr = lane & 15;

    float dk_acc[4][4];
    float dv_acc[4][4];
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        dk_acc[dt][0] = 0.0f; dk_acc[dt][1] = 0.0f; dk_acc[dt][2] = 0.0f; dk_acc[dt][3] = 0.0f;
        dv_acc[dt][0] = 0.0f; dv_acc[dt][1] = 0.0f; dv_acc[dt][2] = 0.0f; dv_acc[dt][3] = 0.0f;
    }

    for (int g = 0; g < group; ++g) {
        const int hq = hkv * group + g;
        {
            uint4 q0 = z4, q1 = z4, do0 = z4, do1 = z4, o0 = z4, o1 = z4;
            if (row_i < len) {
                size_t q_base = ((size_t)(r_start + row_i) * H_q + hq) * 32 + half_d;
                q0  = *(const uint4*)(Q  + q_base);
                q1  = *(const uint4*)(Q  + q_base + 8);
                do0 = *(const uint4*)(dO + q_base);
                do1 = *(const uint4*)(dO + q_base + 8);
                o0  = *(const uint4*)(O  + q_base);
                o1  = *(const uint4*)(O  + q_base + 8);
            }
            *(uint4*)(sQ  + row_i * ENTITY_FA_LD + half_d)     = q0;
            *(uint4*)(sQ  + row_i * ENTITY_FA_LD + half_d + 8) = q1;
            *(uint4*)(sdO + row_i * ENTITY_FA_LD + half_d)     = do0;
            *(uint4*)(sdO + row_i * ENTITY_FA_LD + half_d + 8) = do1;

            float d_part = dot_bf16x8(do0, o0) + dot_bf16x8(do1, o1);
            d_part += __shfl_xor_sync(0xffffffffu, d_part, 1);
            if ((tid & 1) == 0) {
                sD[row_i] = (row_i < len) ? d_part : 0.0f;
                sLSE[row_i] = (row_i < len) ? LSE[((size_t)b * H_q + hq) * 32 + row_i] : 0.0f;
            }
        }
        __syncthreads();

        unsigned int q_frag[2][4];
        unsigned int do_frag[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int c0 = kt * 16 + 2 * t;
            int c1 = c0 + 8;
            q_frag[kt][0]  = *(const unsigned int*)(sQ  + r0 * ENTITY_FA_LD + c0);
            q_frag[kt][1]  = *(const unsigned int*)(sQ  + r1 * ENTITY_FA_LD + c0);
            q_frag[kt][2]  = *(const unsigned int*)(sQ  + r0 * ENTITY_FA_LD + c1);
            q_frag[kt][3]  = *(const unsigned int*)(sQ  + r1 * ENTITY_FA_LD + c1);
            do_frag[kt][0] = *(const unsigned int*)(sdO + r0 * ENTITY_FA_LD + c0);
            do_frag[kt][1] = *(const unsigned int*)(sdO + r1 * ENTITY_FA_LD + c0);
            do_frag[kt][2] = *(const unsigned int*)(sdO + r0 * ENTITY_FA_LD + c1);
            do_frag[kt][3] = *(const unsigned int*)(sdO + r1 * ENTITY_FA_LD + c1);
        }

        float S[4][4];
        float dP[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            S[nt][0] = 0.0f;  S[nt][1] = 0.0f;  S[nt][2] = 0.0f;  S[nt][3] = 0.0f;
            dP[nt][0] = 0.0f; dP[nt][1] = 0.0f; dP[nt][2] = 0.0f; dP[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                unsigned int bk0, bk1, bv0, bv1;
                ldmatrix_x2(bk0, bk1, smem_u32addr(sK + (nt * 8 + ld_r) * ENTITY_FA_LD + kt * 16 + ld_c));
                mma_m16n8k16_bf16(
                    S[nt][0], S[nt][1], S[nt][2], S[nt][3],
                    q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                    bk0, bk1
                );
                ldmatrix_x2(bv0, bv1, smem_u32addr(sV + (nt * 8 + ld_r) * ENTITY_FA_LD + kt * 16 + ld_c));
                mma_m16n8k16_bf16(
                    dP[nt][0], dP[nt][1], dP[nt][2], dP[nt][3],
                    do_frag[kt][0], do_frag[kt][1], do_frag[kt][2], do_frag[kt][3],
                    bv0, bv1
                );
            }
        }

        const float lse0 = sLSE[r0];
        const float lse1 = sLSE[r1];
        const float d0_v = sD[r0];
        const float d1_v = sD[r1];

        unsigned int ds_frag[2][4];
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            int nt0 = 2 * kt;
            int nt1 = nt0 + 1;
            int j0a = nt0 * 8 + 2 * t;
            int j0b = j0a + 1;
            int j1a = nt1 * 8 + 2 * t;
            int j1b = j1a + 1;

            bool c0a = ((mask_bits >> j0a) & 1u) != 0u;
            bool c0b = ((mask_bits >> j0b) & 1u) != 0u;
            bool c1a = ((mask_bits >> j1a) & 1u) != 0u;
            bool c1b = ((mask_bits >> j1b) & 1u) != 0u;

            float p00 = (r0_valid && c0a) ? expf(S[nt0][0] * scale - lse0) : 0.0f;
            float p01 = (r0_valid && c0b) ? expf(S[nt0][1] * scale - lse0) : 0.0f;
            float p10 = (r1_valid && c0a) ? expf(S[nt0][2] * scale - lse1) : 0.0f;
            float p11 = (r1_valid && c0b) ? expf(S[nt0][3] * scale - lse1) : 0.0f;
            float p20 = (r0_valid && c1a) ? expf(S[nt1][0] * scale - lse0) : 0.0f;
            float p21 = (r0_valid && c1b) ? expf(S[nt1][1] * scale - lse0) : 0.0f;
            float p30 = (r1_valid && c1a) ? expf(S[nt1][2] * scale - lse1) : 0.0f;
            float p31 = (r1_valid && c1b) ? expf(S[nt1][3] * scale - lse1) : 0.0f;

            float ds00 = p00 * (dP[nt0][0] - d0_v) * scale;
            float ds01 = p01 * (dP[nt0][1] - d0_v) * scale;
            float ds10 = p10 * (dP[nt0][2] - d1_v) * scale;
            float ds11 = p11 * (dP[nt0][3] - d1_v) * scale;
            float ds20 = p20 * (dP[nt1][0] - d0_v) * scale;
            float ds21 = p21 * (dP[nt1][1] - d0_v) * scale;
            float ds30 = p30 * (dP[nt1][2] - d1_v) * scale;
            float ds31 = p31 * (dP[nt1][3] - d1_v) * scale;

            *(unsigned int*)(sP + r0 * ENTITY_FA_LD + j0a) = pack_bf16x2_rn(p00, p01);
            *(unsigned int*)(sP + r1 * ENTITY_FA_LD + j0a) = pack_bf16x2_rn(p10, p11);
            *(unsigned int*)(sP + r0 * ENTITY_FA_LD + j1a) = pack_bf16x2_rn(p20, p21);
            *(unsigned int*)(sP + r1 * ENTITY_FA_LD + j1a) = pack_bf16x2_rn(p30, p31);

            unsigned int d0p = pack_bf16x2_rn(ds00, ds01);
            unsigned int d1p = pack_bf16x2_rn(ds10, ds11);
            unsigned int d2p = pack_bf16x2_rn(ds20, ds21);
            unsigned int d3p = pack_bf16x2_rn(ds30, ds31);
            *(unsigned int*)(sdS + r0 * ENTITY_FA_LD + j0a) = d0p;
            *(unsigned int*)(sdS + r1 * ENTITY_FA_LD + j0a) = d1p;
            *(unsigned int*)(sdS + r0 * ENTITY_FA_LD + j1a) = d2p;
            *(unsigned int*)(sdS + r1 * ENTITY_FA_LD + j1a) = d3p;

            ds_frag[kt][0] = d0p;
            ds_frag[kt][1] = d1p;
            ds_frag[kt][2] = d2p;
            ds_frag[kt][3] = d3p;
        }

        float dq_acc[4][4];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            dq_acc[dt][0] = 0.0f; dq_acc[dt][1] = 0.0f;
            dq_acc[dt][2] = 0.0f; dq_acc[dt][3] = 0.0f;
        }
        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                unsigned int bk0, bk1;
                ldmatrix_x2_trans(bk0, bk1, smem_u32addr(sK + (kt * 16 + ld_tr) * ENTITY_FA_LD + dt * 8));
                mma_m16n8k16_bf16(
                    dq_acc[dt][0], dq_acc[dt][1], dq_acc[dt][2], dq_acc[dt][3],
                    ds_frag[kt][0], ds_frag[kt][1], ds_frag[kt][2], ds_frag[kt][3],
                    bk0, bk1
                );
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kt = 0; kt < 2; ++kt) {
            unsigned int pa0, pa1, pa2, pa3;
            ldmatrix_x2_trans(pa0, pa2, smem_u32addr(sP  + (kt * 16 + ld_tr) * ENTITY_FA_LD + warp_base));
            ldmatrix_x2_trans(pa1, pa3, smem_u32addr(sP  + (kt * 16 + ld_tr) * ENTITY_FA_LD + warp_base + 8));

            unsigned int da0, da1, da2, da3;
            ldmatrix_x2_trans(da0, da2, smem_u32addr(sdS + (kt * 16 + ld_tr) * ENTITY_FA_LD + warp_base));
            ldmatrix_x2_trans(da1, da3, smem_u32addr(sdS + (kt * 16 + ld_tr) * ENTITY_FA_LD + warp_base + 8));

            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                unsigned int bo0, bo1, bq0, bq1;
                ldmatrix_x2_trans(bo0, bo1, smem_u32addr(sdO + (kt * 16 + ld_tr) * ENTITY_FA_LD + dt * 8));
                mma_m16n8k16_bf16(
                    dv_acc[dt][0], dv_acc[dt][1], dv_acc[dt][2], dv_acc[dt][3],
                    pa0, pa1, pa2, pa3, bo0, bo1
                );
                ldmatrix_x2_trans(bq0, bq1, smem_u32addr(sQ  + (kt * 16 + ld_tr) * ENTITY_FA_LD + dt * 8));
                mma_m16n8k16_bf16(
                    dk_acc[dt][0], dk_acc[dt][1], dk_acc[dt][2], dk_acc[dt][3],
                    da0, da1, da2, da3, bq0, bq1
                );
            }
        }
        __syncthreads();

        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            *(unsigned int*)(sP + r0 * ENTITY_FA_LD + dt * 8 + 2 * t) =
                pack_bf16x2_rn(dq_acc[dt][0], dq_acc[dt][1]);
            *(unsigned int*)(sP + r1 * ENTITY_FA_LD + dt * 8 + 2 * t) =
                pack_bf16x2_rn(dq_acc[dt][2], dq_acc[dt][3]);
        }
        __syncthreads();
        if (row_i < len) {
            size_t dq_base = ((size_t)(r_start + row_i) * H_q + hq) * 32 + half_d;
            *(uint4*)(dQ + dq_base)     = *(const uint4*)(sP + row_i * ENTITY_FA_LD + half_d);
            *(uint4*)(dQ + dq_base + 8) = *(const uint4*)(sP + row_i * ENTITY_FA_LD + half_d + 8);
        }
        if (g + 1 < group) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        *(unsigned int*)(sK + r0 * ENTITY_FA_LD + dt * 8 + 2 * t) =
            pack_bf16x2_rn(dk_acc[dt][0], dk_acc[dt][1]);
        *(unsigned int*)(sK + r1 * ENTITY_FA_LD + dt * 8 + 2 * t) =
            pack_bf16x2_rn(dk_acc[dt][2], dk_acc[dt][3]);
        *(unsigned int*)(sV + r0 * ENTITY_FA_LD + dt * 8 + 2 * t) =
            pack_bf16x2_rn(dv_acc[dt][0], dv_acc[dt][1]);
        *(unsigned int*)(sV + r1 * ENTITY_FA_LD + dt * 8 + 2 * t) =
            pack_bf16x2_rn(dv_acc[dt][2], dv_acc[dt][3]);
    }
    __syncthreads();
    if (row_i < len) {
        size_t kv_base = ((size_t)(r_start + row_i) * H_kv + hkv) * 32 + half_d;
        *(uint4*)(dK + kv_base)     = *(const uint4*)(sK + row_i * ENTITY_FA_LD + half_d);
        *(uint4*)(dK + kv_base + 8) = *(const uint4*)(sK + row_i * ENTITY_FA_LD + half_d + 8);
        *(uint4*)(dV + kv_base)     = *(const uint4*)(sV + row_i * ENTITY_FA_LD + half_d);
        *(uint4*)(dV + kv_base + 8) = *(const uint4*)(sV + row_i * ENTITY_FA_LD + half_d + 8);
    }
}
