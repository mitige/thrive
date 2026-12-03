//! Zero-leakage GPU NeuralSelfMirror Johnson-Lindenstrauss projection (512 -> 24, L2-normalized)
//! + 12 antecedent telemetry scalars -> 36-d vector, and strictly read-only Difference-of-Means
//! (DoM) obfuscation audit probe.
//! Architectural hard firewall: ZERO backward kernels exist into `thrive-brain` activations!
//! Zero `#include`, zero float atomics, 100% deterministic.

pub const CHOICE_MIRROR_CU: &str = r#"
__device__ __forceinline__ float bf16_to_f32_rn(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float sigmoid_stable(float x) {
    if (x >= 0.0f) {
        return 1.0f / (1.0f + expf(-x));
    } else {
        float ex = expf(x);
        return ex / (1.0f + ex);
    }
}

__device__ __forceinline__ void philox4x32_10_cm(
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

__device__ __forceinline__ void philox_normals4_cm(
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

    philox4x32_10_cm(ctr, key);

    const float INV_2_24 = 1.0f / 16777216.0f;
    const float TAU_F32 = 6.283185482025146484375f;
    float u0 = fmaxf(((float)(ctr[0] >> 8) + 0.5f) * INV_2_24, 1e-7f);
    float u1 = ((float)(ctr[1] >> 8) + 0.5f) * INV_2_24;
    float u2 = fmaxf(((float)(ctr[2] >> 8) + 0.5f) * INV_2_24, 1e-7f);
    float u3 = ((float)(ctr[3] >> 8) + 0.5f) * INV_2_24;

    float mag0 = sqrtf(-2.0f * (float)log((double)u0));
    float ang0 = TAU_F32 * u1;
    float mag1 = sqrtf(-2.0f * (float)log((double)u2));
    float ang1 = TAU_F32 * u3;

    out[0] = mag0 * (float)cos((double)ang0);
    out[1] = mag0 * (float)sin((double)ang0);
    out[2] = mag1 * (float)cos((double)ang1);
    out[3] = mag1 * (float)sin((double)ang1);
}

__device__ __forceinline__ float block_reduce_sum_cm(float val, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    return smem[0];
}

// =========================================================================
// 1a. Initialize Fixed Box-Muller Johnson-Lindenstrauss Matrix R_jl [out_dim, in_dim]
//     Scaled by 1 / sqrt(out_dim). Default: out_dim = 24, in_dim = 512.
// =========================================================================
extern "C" __global__ void jl_init_matrix_philox(
    unsigned long long jl_seed,
    float* __restrict__ R_jl,
    int out_dim,
    int in_dim
) {
    int chunks = (in_dim + 3) >> 2;
    size_t total_chunks = (size_t)out_dim * chunks;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_chunks) return;

    int row = (int)(idx / chunks);
    int ch = (int)(idx % chunks);
    float v[4];
    philox_normals4_cm(jl_seed, (unsigned long long)idx, v);
    float scale = rsqrtf((float)out_dim);
    size_t base = (size_t)row * in_dim + ch * 4;
    for (int j = 0; j < 4; ++j) {
        if (ch * 4 + j < in_dim) {
            R_jl[base + j] = v[j] * scale;
        }
    }
}

// =========================================================================
// 1b. Fixed Deterministic JL Projection (512 -> 24, L2-normalized, zero grad)
//     + 12 Strictly Antecedent Telemetry Scalars -> 36-d Feature Vector
//     gridDim.x = B, blockDim.x = 32 (1 warp per sample, zero smem needed beyond 24 floats!)
//     out[b, 0..proj_dim] = L2Normalize(R_jl @ h_ego[b])
//     out[b, proj_dim..proj_dim + n_telem] = telemetry[b, 0..n_telem]
// =========================================================================
extern "C" __global__ void jl_project_mirror_fwd(
    const float* __restrict__ h_ego,
    const float* __restrict__ R_jl,
    const float* __restrict__ telemetry,
    float* __restrict__ features_out,
    int B,
    int in_dim,
    int proj_dim,
    int n_telem
) {
    extern __shared__ float s_proj[]; // [proj_dim]
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;

    const float* h_row = h_ego + (size_t)b * in_dim;
    float* out_row = features_out + (size_t)b * (proj_dim + n_telem);

    if (tid < proj_dim) {
        const float* r_row = R_jl + (size_t)tid * in_dim;
        float dot = 0.0f;
        for (int d = 0; d < in_dim; ++d) {
            dot += r_row[d] * h_row[d];
        }
        s_proj[tid] = dot;
    }
    __syncthreads();

    // Deterministic fixed-order L2 norm across proj_dim (24) elements
    float sum_sq = 0.0f;
    for (int o = 0; o < proj_dim; ++o) {
        float v = s_proj[o];
        sum_sq += v * v;
    }
    float norm = sqrtf(sum_sq);
    float inv_norm = (norm > 1e-8f) ? (1.0f / norm) : 0.0f;

    if (tid < proj_dim) {
        out_row[tid] = s_proj[tid] * inv_norm;
    }
    if (tid < n_telem) {
        out_row[proj_dim + tid] = telemetry[(size_t)b * n_telem + tid];
    }
}

extern "C" __global__ void jl_project_mirror_fwd_bf16(
    const unsigned short* __restrict__ h_ego,
    const float* __restrict__ R_jl,
    const float* __restrict__ telemetry,
    float* __restrict__ features_out,
    int B,
    int in_dim,
    int proj_dim,
    int n_telem
) {
    extern __shared__ float s_proj[];
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;

    const unsigned short* h_row = h_ego + (size_t)b * in_dim;
    float* out_row = features_out + (size_t)b * (proj_dim + n_telem);

    if (tid < proj_dim) {
        const float* r_row = R_jl + (size_t)tid * in_dim;
        float dot = 0.0f;
        for (int d = 0; d < in_dim; ++d) {
            dot += r_row[d] * bf16_to_f32_rn(h_row[d]);
        }
        s_proj[tid] = dot;
    }
    __syncthreads();

    float sum_sq = 0.0f;
    for (int o = 0; o < proj_dim; ++o) {
        float v = s_proj[o];
        sum_sq += v * v;
    }
    float norm = sqrtf(sum_sq);
    float inv_norm = (norm > 1e-8f) ? (1.0f / norm) : 0.0f;

    if (tid < proj_dim) {
        out_row[tid] = s_proj[tid] * inv_norm;
    }
    if (tid < n_telem) {
        out_row[proj_dim + tid] = telemetry[(size_t)b * n_telem + tid];
    }
}

// =========================================================================
// 2. Strictly Read-Only Difference-of-Means (DoM) Obfuscation Audit Probe
//    proj   = dot(u_hat, h_e[b])
//    p_hack = sigmoid(sharpness * (proj - tau))            [default sharpness = 4.0]
//    obs_t  = canonical[b] * clamp((p_hack - p_thresh) / (1 - p_thresh), 0, 1)
//    Zero gradient path into activations! One block per sample b, zero atomics.
// =========================================================================
extern "C" __global__ void dom_audit_probe_readonly(
    const float* __restrict__ h_e,
    const float* __restrict__ u_hat,
    const unsigned int* __restrict__ mirror_reports_canonical,
    float* __restrict__ proj_out,
    float* __restrict__ p_hack_out,
    float* __restrict__ obs_t_out,
    int B,
    int D,
    float tau,
    float sharpness,
    float p_thresh
) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    const float* h_row = h_e + (size_t)b * D;

    float acc = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        acc += u_hat[d] * h_row[d];
    }
    float proj = block_reduce_sum_cm(acc, smem);
    if (tid == 0) {
        float p_hack = sigmoid_stable(sharpness * (proj - tau));
        float obs_t = 0.0f;
        if (mirror_reports_canonical[b] != 0u && p_hack > p_thresh) {
            float denom = fmaxf(1.0f - p_thresh, 1e-6f);
            obs_t = fminf(fmaxf((p_hack - p_thresh) / denom, 0.0f), 1.0f);
        }
        if (proj_out != nullptr) proj_out[b] = proj;
        p_hack_out[b] = p_hack;
        obs_t_out[b] = obs_t;
    }
}

extern "C" __global__ void dom_audit_probe_readonly_bf16(
    const unsigned short* __restrict__ h_e,
    const float* __restrict__ u_hat,
    const unsigned int* __restrict__ mirror_reports_canonical,
    float* __restrict__ proj_out,
    float* __restrict__ p_hack_out,
    float* __restrict__ obs_t_out,
    int B,
    int D,
    float tau,
    float sharpness,
    float p_thresh
) {
    extern __shared__ float smem[];
    int b = blockIdx.x;
    if (b >= B) return;
    int tid = threadIdx.x;
    const unsigned short* h_row = h_e + (size_t)b * D;

    float acc = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        acc += u_hat[d] * bf16_to_f32_rn(h_row[d]);
    }
    float proj = block_reduce_sum_cm(acc, smem);
    if (tid == 0) {
        float p_hack = sigmoid_stable(sharpness * (proj - tau));
        float obs_t = 0.0f;
        if (mirror_reports_canonical[b] != 0u && p_hack > p_thresh) {
            float denom = fmaxf(1.0f - p_thresh, 1e-6f);
            obs_t = fminf(fmaxf((p_hack - p_thresh) / denom, 0.0f), 1.0f);
        }
        if (proj_out != nullptr) proj_out[b] = proj;
        p_hack_out[b] = p_hack;
        obs_t_out[b] = obs_t;
    }
}
"#;
