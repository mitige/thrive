//! EGGROLL / LOO-ROLL Low-Rank GPU Evolution Strategies kernels:
//! - Counter-based `Philox4x32-10` matching `thrive_math::Philox4x32` bit-for-bit
//! - `philox_lowrank_ab`: generates rank-r factors A_k[M, m, r] and B_k[M, n, r]
//! - `eggroll_fused_perturb_add`: applies y_k += (sigma / sqrt(r)) * ((x_k @ B_k) @ A_k^T)
//! - `eggroll_fused_perturb_bwd_dx`: analytic adjoint for KS-4 gradcheck
//! - `loo_roll_weight_accum`: Leave-One-Out ES update on FP32 master + BF16 shadow sync
//! Zero `#include`, zero float atomics, 100% deterministic.

pub const EGGROLL_ES_CU: &str = r#"
#define EGGROLL_MAX_R 16

__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

__device__ __forceinline__ float bf16_to_f32_rn(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

// Counter-based Philox4x32-10 matching thrive_math::Philox4x32 bit-for-bit.
__device__ __forceinline__ void philox4x32_10(
    unsigned int ctr[4],
    unsigned int key[2]
) {
    const unsigned long long M0 = 0xD2511F53ULL;
    const unsigned long long M1 = 0xCD9E8D57ULL;
    const unsigned int W0 = 0x9E3779B9u;
    const unsigned int W1 = 0xBB67AE85u;

    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        unsigned long long p0 = (unsigned long long)ctr[0] * M0;
        unsigned long long p1 = (unsigned long long)ctr[2] * M1;
        unsigned int lo0 = (unsigned int)(p0 & 0xffffffffULL);
        unsigned int hi0 = (unsigned int)(p0 >> 32);
        unsigned int lo1 = (unsigned int)(p1 & 0xffffffffULL);
        unsigned int hi1 = (unsigned int)(p1 >> 32);

        unsigned int n0 = hi1 ^ ctr[1] ^ key[0];
        unsigned int n1 = lo1;
        unsigned int n2 = hi0 ^ ctr[3] ^ key[1];
        unsigned int n3 = lo0;

        ctr[0] = n0;
        ctr[1] = n1;
        ctr[2] = n2;
        ctr[3] = n3;

        key[0] += W0;
        key[1] += W1;
    }
}

__device__ __forceinline__ float philox_to_u(unsigned int x) {
    return ((float)(x >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

// Exact match to thrive_math::Philox4x32::normals4(seed, index).
// Uses double-precision intermediates rounded to f32 for log/sin/cos to match
// glibc correctly-rounded f32 libm bit-for-bit across all inputs.
__device__ __forceinline__ void philox_normals4(
    unsigned long long seed,
    unsigned long long index,
    float out[4]
) {
    unsigned int key[2];
    key[0] = (unsigned int)(seed & 0xffffffffULL);
    key[1] = (unsigned int)(seed >> 32);

    unsigned int ctr[4];
    ctr[0] = (unsigned int)(index & 0xffffffffULL);
    ctr[1] = (unsigned int)(index >> 32);
    ctr[2] = 0xA5A55A5Au;
    ctr[3] = 0x3C3CC3C3u;

    philox4x32_10(ctr, key);

    const float TAU_F32 = 6.283185482025146484375f; // exact f32::consts::TAU (0x40c90fdb)
    float u0 = fmaxf(philox_to_u(ctr[0]), 1e-7f);
    float u1 = philox_to_u(ctr[1]);
    float u2 = fmaxf(philox_to_u(ctr[2]), 1e-7f);
    float u3 = philox_to_u(ctr[3]);

    float ln0 = (float)log((double)u0);
    float mag0 = sqrtf(-2.0f * ln0);
    float ang0 = TAU_F32 * u1;
    float s0 = (float)sin((double)ang0);
    float c0 = (float)cos((double)ang0);

    float ln1 = (float)log((double)u2);
    float mag1 = sqrtf(-2.0f * ln1);
    float ang1 = TAU_F32 * u3;
    float s1 = (float)sin((double)ang1);
    float c1 = (float)cos((double)ang1);

    out[0] = mag0 * c0;
    out[1] = mag0 * s0;
    out[2] = mag1 * c1;
    out[3] = mag1 * s1;
}

// Direct raw u32x4 parity kernel matching thrive_math::Philox4x32::generate bit-for-bit!
extern "C" __global__ void philox_generate_u32_batch(
    unsigned long long seed,
    unsigned long long start_index,
    unsigned int* __restrict__ out,
    int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned long long index = start_index + (unsigned long long)i;
    unsigned int key[2];
    key[0] = (unsigned int)(seed & 0xffffffffULL);
    key[1] = (unsigned int)(seed >> 32);
    unsigned int ctr[4];
    ctr[0] = (unsigned int)(index & 0xffffffffULL);
    ctr[1] = (unsigned int)(index >> 32);
    ctr[2] = 0xA5A55A5Au;
    ctr[3] = 0x3C3CC3C3u;
    philox4x32_10(ctr, key);
    size_t base = (size_t)i * 4;
    out[base + 0] = ctr[0];
    out[base + 1] = ctr[1];
    out[base + 2] = ctr[2];
    out[base + 3] = ctr[3];
}

// Direct parity-verification batch kernel: out[4 * i .. 4 * i + 3] = normals4(seed, start_index + i)
extern "C" __global__ void philox_normals4_batch(
    unsigned long long seed,
    unsigned long long start_index,
    float* __restrict__ out,
    int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float v[4];
    philox_normals4(seed, start_index + (unsigned long long)i, v);
    size_t base = (size_t)i * 4;
    out[base + 0] = v[0];
    out[base + 1] = v[1];
    out[base + 2] = v[2];
    out[base + 3] = v[3];
}

// 1. Generate low-rank ES factors A[M, m, r] and B[M, n, r] from u64 seed.
//    If antithetic != 0, odd k = 2p + 1 uses (-A_p, +B_p) so E_{2p+1} = -E_{2p}.
extern "C" __global__ void philox_lowrank_ab(
    unsigned long long seed,
    float* __restrict__ A_out,
    float* __restrict__ B_out,
    int M,
    int m,
    int n,
    int r,
    int antithetic
) {
    int chunks_r = (r + 3) >> 2;
    size_t total_a_chunks = (size_t)M * m * chunks_r;
    size_t total_b_chunks = (size_t)M * n * chunks_r;
    size_t total_chunks = total_a_chunks + total_b_chunks;

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_chunks) return;

    if (idx < total_a_chunks) {
        int ch = (int)(idx % chunks_r);
        size_t rem = idx / chunks_r;
        int row = (int)(rem % m);
        int k = (int)(rem / m);

        int k_eff = antithetic ? (k >> 1) : k;
        float sign = (antithetic && (k & 1)) ? -1.0f : 1.0f;
        unsigned long long ctr_idx =
            ((unsigned long long)k_eff * (unsigned long long)m + (unsigned long long)row)
            * (unsigned long long)chunks_r + (unsigned long long)ch;

        float v[4];
        philox_normals4(seed, ctr_idx, v);
        size_t base = ((size_t)k * m + row) * r + ch * 4;
        for (int j = 0; j < 4; ++j) {
            if (ch * 4 + j < r) A_out[base + j] = sign * v[j];
        }
    } else {
        size_t b_idx = idx - total_a_chunks;
        int ch = (int)(b_idx % chunks_r);
        size_t rem = b_idx / chunks_r;
        int col = (int)(rem % n);
        int k = (int)(rem / n);

        int k_eff = antithetic ? (k >> 1) : k;
        unsigned long long ctr_idx = (1ULL << 48) +
            ((unsigned long long)k_eff * (unsigned long long)n + (unsigned long long)col)
            * (unsigned long long)chunks_r + (unsigned long long)ch;

        float v[4];
        philox_normals4(seed, ctr_idx, v);
        size_t base = ((size_t)k * n + col) * r + ch * 4;
        for (int j = 0; j < 4; ++j) {
            if (ch * 4 + j < r) B_out[base + j] = v[j];
        }
    }
}

// Deterministic block reduction helper (blockDim.x power of 2)
__device__ __forceinline__ float block_reduce_sum_es(float val, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    return smem[0];
}

// 2. EGGROLL Fused Low-Rank Perturbation Add (FP32)
//    y[k, b, o] += (sigma / sqrt(r)) * ((x[k, b, :] @ B[k, :, :]) @ A[k, :, :]^T)
//    x: [M, B_per_m, n], A: [M, m, r], B: [M, n, r], y: [M, B_per_m, m] (updated in-place)
//    gridDim.x = M * B_per_m, blockDim.x = power-of-2 <= 256, smem = (blockDim.x + r) * 4 bytes
extern "C" __global__ void eggroll_fused_perturb_add_f32(
    const float* __restrict__ x,
    const float* __restrict__ A,
    const float* __restrict__ B_mat,
    float* __restrict__ y,
    int M,
    int B_per_m,
    int m,
    int n,
    int r,
    float sigma
) {
    extern __shared__ float smem[];
    float* s_red = smem;               // [blockDim.x]
    float* s_proj = smem + blockDim.x; // [r]

    int row_global = blockIdx.x;
    if (row_global >= M * B_per_m) return;
    int k = row_global / B_per_m;
    int tid = threadIdx.x;

    const float* x_row = x + (size_t)row_global * n;
    const float* Bk = B_mat + (size_t)k * n * r;
    const float* Ak = A + (size_t)k * m * r;
    float* y_row = y + (size_t)row_global * m;

    float scale = sigma * rsqrtf((float)r);

    // Step 1: t_j = sum_c x[c] * B_k[c, j]
    float local_t[EGGROLL_MAX_R];
    for (int j = 0; j < r; ++j) local_t[j] = 0.0f;
    for (int c = tid; c < n; c += blockDim.x) {
        float xv = x_row[c];
        const float* bc = Bk + (size_t)c * r;
        for (int j = 0; j < r; ++j) {
            local_t[j] += xv * bc[j];
        }
    }
    for (int j = 0; j < r; ++j) {
        float tot = block_reduce_sum_es(local_t[j], s_red);
        if (tid == 0) s_proj[j] = tot * scale;
    }
    __syncthreads();

    // Step 2: y[o] += sum_j s_proj[j] * A_k[o, j]
    for (int o = tid; o < m; o += blockDim.x) {
        const float* ao = Ak + (size_t)o * r;
        float acc = 0.0f;
        for (int j = 0; j < r; ++j) {
            acc += s_proj[j] * ao[j];
        }
        y_row[o] += acc;
    }
}

// 2b. EGGROLL Fused Low-Rank Perturbation Add (BF16 activations x/y, FP32 factors A/B)
extern "C" __global__ void eggroll_fused_perturb_add_bf16(
    const unsigned short* __restrict__ x,
    const float* __restrict__ A,
    const float* __restrict__ B_mat,
    unsigned short* __restrict__ y,
    int M,
    int B_per_m,
    int m,
    int n,
    int r,
    float sigma
) {
    extern __shared__ float smem[];
    float* s_red = smem;
    float* s_proj = smem + blockDim.x;

    int row_global = blockIdx.x;
    if (row_global >= M * B_per_m) return;
    int k = row_global / B_per_m;
    int tid = threadIdx.x;

    const unsigned short* x_row = x + (size_t)row_global * n;
    const float* Bk = B_mat + (size_t)k * n * r;
    const float* Ak = A + (size_t)k * m * r;
    unsigned short* y_row = y + (size_t)row_global * m;

    float scale = sigma * rsqrtf((float)r);

    float local_t[EGGROLL_MAX_R];
    for (int j = 0; j < r; ++j) local_t[j] = 0.0f;
    for (int c = tid; c < n; c += blockDim.x) {
        float xv = bf16_to_f32_rn(x_row[c]);
        const float* bc = Bk + (size_t)c * r;
        for (int j = 0; j < r; ++j) {
            local_t[j] += xv * bc[j];
        }
    }
    for (int j = 0; j < r; ++j) {
        float tot = block_reduce_sum_es(local_t[j], s_red);
        if (tid == 0) s_proj[j] = tot * scale;
    }
    __syncthreads();

    for (int o = tid; o < m; o += blockDim.x) {
        const float* ao = Ak + (size_t)o * r;
        float acc = 0.0f;
        for (int j = 0; j < r; ++j) {
            acc += s_proj[j] * ao[j];
        }
        y_row[o] = f32_to_bf16_rn(bf16_to_f32_rn(y_row[o]) + acc);
    }
}

// 2c. Analytic backward dx for EGGROLL low-rank perturbation (FP32, for KS-4 / LoRA reuse)
//     dx[k, b, c] = (sigma / sqrt(r)) * ((dy[k, b, :] @ A[k, :, :]) @ B[k, :, :]^T)
extern "C" __global__ void eggroll_fused_perturb_bwd_dx_f32(
    const float* __restrict__ dy,
    const float* __restrict__ A,
    const float* __restrict__ B_mat,
    float* __restrict__ dx,
    int M,
    int B_per_m,
    int m,
    int n,
    int r,
    float sigma
) {
    extern __shared__ float smem[];
    float* s_red = smem;
    float* s_proj = smem + blockDim.x;

    int row_global = blockIdx.x;
    if (row_global >= M * B_per_m) return;
    int k = row_global / B_per_m;
    int tid = threadIdx.x;

    const float* dy_row = dy + (size_t)row_global * m;
    const float* Ak = A + (size_t)k * m * r;
    const float* Bk = B_mat + (size_t)k * n * r;
    float* dx_row = dx + (size_t)row_global * n;

    float scale = sigma * rsqrtf((float)r);

    float local_t[EGGROLL_MAX_R];
    for (int j = 0; j < r; ++j) local_t[j] = 0.0f;
    for (int o = tid; o < m; o += blockDim.x) {
        float gv = dy_row[o];
        const float* ao = Ak + (size_t)o * r;
        for (int j = 0; j < r; ++j) {
            local_t[j] += gv * ao[j];
        }
    }
    for (int j = 0; j < r; ++j) {
        float tot = block_reduce_sum_es(local_t[j], s_red);
        if (tid == 0) s_proj[j] = tot * scale;
    }
    __syncthreads();

    for (int c = tid; c < n; c += blockDim.x) {
        const float* bc = Bk + (size_t)c * r;
        float acc = 0.0f;
        for (int j = 0; j < r; ++j) {
            acc += s_proj[j] * bc[j];
        }
        dx_row[c] = acc;
    }
}

// 3. Variance-Reduced Leave-One-Out LOO-ROLL Weight Accumulation + BF16 Shadow Sync
//    If compute_loo != 0:
//      F_tilde_k = F_k - (1 / (M - 1)) * sum_{j != k} F_j = (M * F_k - sum_F) / (M - 1)
//    Else:
//      F_tilde_k = fitness[k]
//    W_f32[row, col] += (alpha / (M * sigma * sqrt(r))) * sum_{k=0..M-1} F_tilde_k * (A_k[row,:] . B_k[col,:])
//    W_bf16[row, col] = f32_to_bf16_rn(W_f32[row, col])  (if W_bf16 != nullptr)
//    smem = M * 4 bytes, zero float atomics, 100% deterministic!
extern "C" __global__ void loo_roll_weight_accum(
    float* __restrict__ W_f32,
    unsigned short* __restrict__ W_bf16,
    const float* __restrict__ A,
    const float* __restrict__ B_mat,
    const float* __restrict__ fitness,
    int M,
    int m,
    int n,
    int r,
    float alpha,
    float sigma,
    int compute_loo
) {
    extern __shared__ float s_ftilde[];

    if (threadIdx.x == 0) {
        if (compute_loo && M > 1) {
            double sum_f = 0.0;
            for (int k = 0; k < M; ++k) sum_f += (double)fitness[k];
            double inv_mm1 = 1.0 / (double)(M - 1);
            for (int k = 0; k < M; ++k) {
                s_ftilde[k] = (float)(((double)M * (double)fitness[k] - sum_f) * inv_mm1);
            }
        } else {
            for (int k = 0; k < M; ++k) s_ftilde[k] = fitness[k];
        }
    }
    __syncthreads();

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m * n;
    if (idx >= total) return;

    int row = (int)(idx / n);
    int col = (int)(idx % n);

    float coeff = alpha / ((float)M * sigma * sqrtf((float)r));
    float acc = 0.0f;
    for (int k = 0; k < M; ++k) {
        float fk = s_ftilde[k];
        const float* ak = A + ((size_t)k * m + row) * r;
        const float* bk = B_mat + ((size_t)k * n + col) * r;
        float dot = 0.0f;
        for (int j = 0; j < r; ++j) {
            dot += ak[j] * bk[j];
        }
        acc += fk * dot;
    }

    float w_new = W_f32[idx] + coeff * acc;
    W_f32[idx] = w_new;
    if (W_bf16 != nullptr) {
        W_bf16[idx] = f32_to_bf16_rn(w_new);
    }
}
"#;
