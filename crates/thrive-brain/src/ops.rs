//! Header-free, atomic-free NVRTC CUDA helper kernels for `thrive-brain`
//! (`arch="compute_86"`, `use_fast_math=false`, zero `#include`, zero float atomics).

use anyhow::Result;
use cudarc::driver::{CudaFunction, CudaSlice, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg};
use half::bf16;
use thrive_cuda::CudaEnv;

pub const BRAIN_OPS_CU: &str = r#"
__device__ __forceinline__ unsigned short f32_to_bf16_rn(float f) {
    unsigned short res;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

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

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    return smem[0];
}

// 1. Add row bias: y[r, c] += b[c] (FP32)
extern "C" __global__ void add_bias_f32(float* y, const float* b, int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx < total) {
        int c = (int)(idx % cols);
        y[idx] += b[c];
    }
}

// 2. Bias backward: db[c] += sum_r dy[r, c] (deterministic column reduction, zero atomics)
extern "C" __global__ void bias_bwd_f32(const float* dy, float* db, int rows, int cols) {
    extern __shared__ float smem[];
    int c = blockIdx.x;
    if (c >= cols) return;
    float sum = 0.0f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) {
        sum += dy[(size_t)r * cols + c];
    }
    float total = block_reduce_sum(sum, smem);
    if (threadIdx.x == 0) {
        db[c] += total;
    }
}

// 3. Entity-type linear+bias+type_embed+mask forward (FP32, shared-memory x cache):
//    x_in: [B, N, 68], entity_types: [B, N] (0..7), valid_mask: [B, N] (u32),
//    W: [8, D, 68], bias: [8, D], type_emb: [8, D] -> y_out: [B, N, D]
extern "C" __global__ void entity_encode_fwd_f32(
    const float* __restrict__ x_in,
    const unsigned int* __restrict__ entity_types,
    const unsigned int* __restrict__ valid_mask,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ type_emb,
    float* __restrict__ y_out,
    int total_tokens,
    int in_dim,
    int d_model
) {
    __shared__ float sx[128];
    int tok = blockIdx.x;
    int d = threadIdx.x;
    if (tok >= total_tokens || d >= d_model) return;
    if (valid_mask[tok] == 0u) {
        y_out[(size_t)tok * d_model + d] = 0.0f;
        return;
    }
    const float* xrow = x_in + (size_t)tok * in_dim;
    if (d < in_dim && d < 128) {
        sx[d] = xrow[d];
    }
    __syncthreads();
    int ty = (int)(entity_types[tok] & 7u);
    const float* wrow = w + ((size_t)ty * d_model + d) * in_dim;
    float acc = bias[(size_t)ty * d_model + d] + type_emb[(size_t)ty * d_model + d];
    if (in_dim <= 128) {
        #pragma unroll 4
        for (int j = 0; j < in_dim; ++j) {
            acc += sx[j] * wrow[j];
        }
    } else {
        for (int j = 0; j < in_dim; ++j) {
            acc += xrow[j] * wrow[j];
        }
    }
    y_out[(size_t)tok * d_model + d] = acc;
}

// 4. Entity-type encoder backward wrt W, bias, type_emb (deterministic warp-compacted, zero atomics!)
//    gridDim.x = 8 * d_model, blockDim.x = 128
extern "C" __global__ void entity_encode_bwd_params_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x_in,
    const unsigned int* __restrict__ entity_types,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ dw,
    float* __restrict__ dbias,
    float* __restrict__ dtype_emb,
    int total_tokens,
    int in_dim,
    int d_model
) {
    extern __shared__ float smem[]; // [128] for block_reduce_sum
    __shared__ int s_tok[128];
    __shared__ float s_dy[128];
    __shared__ int s_wcnt[4];

    int td = blockIdx.x;
    int ty = td / d_model;
    int d = td % d_model;
    if (ty >= 8 || d >= d_model) return;

    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    float b_acc = 0.0f;
    float dw_acc = 0.0f;
    bool active_j = (tid < in_dim);

    for (int base = 0; base < total_tokens; base += 128) {
        int tok = base + tid;
        bool matched = (tok < total_tokens) && (valid_mask[tok] != 0u) && ((int)(entity_types[tok] & 7u) == ty);
        float dy_v = matched ? dy[(size_t)tok * d_model + d] : 0.0f;
        b_acc += dy_v;

        unsigned int mask_w = __ballot_sync(0xffffffffu, matched);
        int rank = __popc(mask_w & ((1u << lane) - 1u));
        if (lane == 0) s_wcnt[warp] = __popc(mask_w);
        __syncthreads();

        int w_off = 0;
        for (int w = 0; w < warp; ++w) w_off += s_wcnt[w];
        int total_m = s_wcnt[0] + s_wcnt[1] + s_wcnt[2] + s_wcnt[3];
        if (matched) {
            int pos = w_off + rank;
            s_tok[pos] = tok;
            s_dy[pos] = dy_v;
        }
        __syncthreads();

        if (total_m > 0 && active_j) {
            if (in_dim <= 128) {
                for (int m = 0; m < total_m; ++m) {
                    dw_acc += s_dy[m] * x_in[(size_t)s_tok[m] * in_dim + tid];
                }
            } else {
                for (int j = tid; j < in_dim; j += blockDim.x) {
                    float a = 0.0f;
                    for (int m = 0; m < total_m; ++m) {
                        a += s_dy[m] * x_in[(size_t)s_tok[m] * in_dim + j];
                    }
                    dw[((size_t)ty * d_model + d) * in_dim + j] += a;
                }
            }
        }
        __syncthreads();
    }

    if (active_j && in_dim <= 128) {
        dw[((size_t)ty * d_model + d) * in_dim + tid] += dw_acc;
    }
    float b_tot = block_reduce_sum(b_acc, smem);
    if (tid == 0) {
        dbias[(size_t)ty * d_model + d] += b_tot;
        dtype_emb[(size_t)ty * d_model + d] += b_tot;
    }
}

// 5. Entity-type encoder backward wrt x_in
extern "C" __global__ void entity_encode_bwd_dx_f32(
    const float* __restrict__ dy,
    const unsigned int* __restrict__ entity_types,
    const unsigned int* __restrict__ valid_mask,
    const float* __restrict__ w,
    float* __restrict__ dx_in,
    int total_tokens,
    int in_dim,
    int d_model
) {
    int tok = blockIdx.x;
    int j = threadIdx.x;
    if (tok >= total_tokens || j >= in_dim) return;
    if (valid_mask[tok] == 0u) {
        dx_in[(size_t)tok * in_dim + j] = 0.0f;
        return;
    }
    int ty = (int)(entity_types[tok] & 7u);
    const float* dy_row = dy + (size_t)tok * d_model;
    float acc = 0.0f;
    for (int d = 0; d < d_model; ++d) {
        acc += dy_row[d] * w[((size_t)ty * d_model + d) * in_dim + j];
    }
    dx_in[(size_t)tok * in_dim + j] = acc;
}

// 6. Apply per-type RMSNorm on [total_tokens, d_model] (FP32)
extern "C" __global__ void entity_type_rmsnorm_fwd_f32(
    const float* __restrict__ x,
    const unsigned int* __restrict__ entity_types,
    const unsigned int* __restrict__ valid_mask,
    const float* __restrict__ w_norm,
    float* __restrict__ y,
    float* __restrict__ inv_rms,
    int total_tokens,
    int d_model,
    float eps
) {
    extern __shared__ float smem[];
    int tok = blockIdx.x;
    if (tok >= total_tokens) return;
    if (valid_mask[tok] == 0u) {
        for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
            y[(size_t)tok * d_model + d] = 0.0f;
        }
        if (threadIdx.x == 0) inv_rms[tok] = 0.0f;
        return;
    }
    int ty = (int)(entity_types[tok] & 7u);
    const float* xrow = x + (size_t)tok * d_model;
    float ss = 0.0f;
    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        float v = xrow[d];
        ss += v * v;
    }
    float tot = block_reduce_sum(ss, smem);
    float ir = rsqrtf(tot / (float)d_model + eps);
    if (threadIdx.x == 0) inv_rms[tok] = ir;
    __syncthreads();
    const float* wrow = w_norm + (size_t)ty * d_model;
    float* yrow = y + (size_t)tok * d_model;
    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        yrow[d] = xrow[d] * ir * wrow[d];
    }
}

extern "C" __global__ void entity_type_rmsnorm_bwd_dx_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const unsigned int* __restrict__ entity_types,
    const unsigned int* __restrict__ valid_mask,
    const float* __restrict__ w_norm,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    int total_tokens,
    int d_model
) {
    extern __shared__ float smem[];
    int tok = blockIdx.x;
    if (tok >= total_tokens) return;
    if (valid_mask[tok] == 0u) {
        for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
            dx[(size_t)tok * d_model + d] = 0.0f;
        }
        return;
    }
    int ty = (int)(entity_types[tok] & 7u);
    const float* dyrow = dy + (size_t)tok * d_model;
    const float* xrow = x + (size_t)tok * d_model;
    const float* wrow = w_norm + (size_t)ty * d_model;
    float ir = inv_rms[tok];
    float dot = 0.0f;
    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        dot += dyrow[d] * wrow[d] * xrow[d];
    }
    float mean_dot = block_reduce_sum(dot, smem) * (ir * ir / (float)d_model);
    float* dxrow = dx + (size_t)tok * d_model;
    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        dxrow[d] = ir * (dyrow[d] * wrow[d] - xrow[d] * mean_dot);
    }
}

extern "C" __global__ void entity_type_rmsnorm_bwd_dw_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const unsigned int* __restrict__ entity_types,
    const unsigned int* __restrict__ valid_mask,
    const float* __restrict__ inv_rms,
    float* __restrict__ dw_norm,
    int total_tokens,
    int d_model
) {
    extern __shared__ float smem[];
    int td = blockIdx.x;
    int ty = td / d_model;
    int d = td % d_model;
    if (ty >= 8 || d >= d_model) return;
    float acc = 0.0f;
    for (int tok = threadIdx.x; tok < total_tokens; tok += blockDim.x) {
        if (valid_mask[tok] != 0u && (int)(entity_types[tok] & 7u) == ty) {
            acc += dy[(size_t)tok * d_model + d] * x[(size_t)tok * d_model + d] * inv_rms[tok];
        }
    }
    float tot = block_reduce_sum(acc, smem);
    if (threadIdx.x == 0) {
        dw_norm[(size_t)ty * d_model + d] += tot;
    }
}

// 7. Pool prelude H_pre [B, 32, D] into u_e [B, D] = 0.5*ego + 0.5*masked_mean and concat with z_prev [B, D] -> uz [B, 2*D]
extern "C" __global__ void pool_concat_cfc_in_f32(
    const float* __restrict__ h_pre,
    const unsigned int* __restrict__ valid_mask,
    const float* __restrict__ z_prev,
    float* __restrict__ uz_out,
    int B,
    int N,
    int D
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= D) return;
    int cnt = 0;
    float sum = 0.0f;
    for (int n = 0; n < N; ++n) {
        if (valid_mask[b * N + n] != 0u) {
            sum += h_pre[((size_t)b * N + n) * D + d];
            cnt += 1;
        }
    }
    float inv_c = cnt > 0 ? (1.0f / (float)cnt) : 0.0f;
    float ego = h_pre[((size_t)b * N) * D + d];
    float u = 0.5f * ego + 0.5f * sum * inv_c;
    uz_out[(size_t)b * (2 * D) + d] = u;
    uz_out[(size_t)b * (2 * D) + D + d] = z_prev[(size_t)b * D + d];
}

// Backward of pool_concat_cfc_in_f32: accumulates into dh_pre [B, N, D] and writes dz_prev [B, D]
extern "C" __global__ void pool_concat_cfc_in_bwd_f32(
    const float* __restrict__ duz,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ dh_pre,
    float* __restrict__ dz_prev,
    int B,
    int N,
    int D
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= D) return;
    float du = duz[(size_t)b * (2 * D) + d];
    dz_prev[(size_t)b * D + d] = duz[(size_t)b * (2 * D) + D + d];
    int cnt = 0;
    for (int n = 0; n < N; ++n) {
        if (valid_mask[b * N + n] != 0u) cnt += 1;
    }
    float scale_mean = cnt > 0 ? (0.5f / (float)cnt) : 0.0f;
    for (int n = 0; n < N; ++n) {
        if (valid_mask[b * N + n] != 0u) {
            float add = du * scale_mean;
            if (n == 0) add += 0.5f * du;
            dh_pre[((size_t)b * N + n) * D + d] += add;
        }
    }
}

// 8. Split packed CfC pre-activations [B, 4*D] -> 4 contiguous [B, D] buffers (raw_tau, f_gate, g1, g2)
extern "C" __global__ void split_cfc_4_f32(
    const float* __restrict__ packed,
    float* __restrict__ raw_tau,
    float* __restrict__ f_gate,
    float* __restrict__ g1,
    float* __restrict__ g2,
    int B,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * D;
    if (idx >= total) return;
    int b = (int)(idx / D);
    int d = (int)(idx % D);
    const float* row = packed + (size_t)b * (4 * D);
    raw_tau[idx] = row[d];
    f_gate[idx] = row[D + d];
    g1[idx] = tanhf(row[2 * D + d]);
    g2[idx] = tanhf(row[3 * D + d]);
}

extern "C" __global__ void merge_cfc_4_bwd_f32(
    const float* __restrict__ d_raw_tau,
    const float* __restrict__ d_f_gate,
    const float* __restrict__ d_g1,
    const float* __restrict__ d_g2,
    const float* __restrict__ g1_tanh,
    const float* __restrict__ g2_tanh,
    float* __restrict__ d_packed,
    int B,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * D;
    if (idx >= total) return;
    int b = (int)(idx / D);
    int d = (int)(idx % D);
    float* row = d_packed + (size_t)b * (4 * D);
    row[d] = d_raw_tau[idx];
    row[D + d] = d_f_gate[idx];
    float t1 = g1_tanh[idx];
    float t2 = g2_tanh[idx];
    row[2 * D + d] = d_g1[idx] * (1.0f - t1 * t1);
    row[3 * D + d] = d_g2[idx] * (1.0f - t2 * t2);
}

// 9. Broadcast z_proj [B, D] into valid tokens of H [B, N, D]: H_out = H_pre + mask * z_proj
extern "C" __global__ void broadcast_add_masked_f32(
    const float* __restrict__ h_pre,
    const float* __restrict__ z_proj,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ h_out,
    int B,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * N * D;
    if (idx >= total) return;
    int tok = (int)(idx / D);
    int d = (int)(idx % D);
    int b = tok / N;
    if (valid_mask[tok] == 0u) {
        h_out[idx] = 0.0f;
    } else {
        h_out[idx] = h_pre[idx] + z_proj[(size_t)b * D + d];
    }
}

extern "C" __global__ void broadcast_add_masked_bwd_dz_f32(
    const float* __restrict__ dh,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ dz_proj,
    int B,
    int N,
    int D
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= D) return;
    float sum = 0.0f;
    for (int n = 0; n < N; ++n) {
        if (valid_mask[b * N + n] != 0u) {
            sum += dh[((size_t)b * N + n) * D + d];
        }
    }
    dz_proj[(size_t)b * D + d] = sum;
}

// 10. Mask invalid tokens to zero (FP32 / BF16)
extern "C" __global__ void apply_token_mask_f32(
    float* __restrict__ x,
    const unsigned int* __restrict__ valid_mask,
    int total_tokens,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)total_tokens * D;
    if (idx >= total) return;
    int tok = (int)(idx / D);
    if (valid_mask[tok] == 0u) x[idx] = 0.0f;
}

extern "C" __global__ void apply_token_mask_bf16(
    unsigned short* __restrict__ x,
    const unsigned int* __restrict__ valid_mask,
    int total_tokens,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)total_tokens * D;
    if (idx >= total) return;
    int tok = (int)(idx / D);
    if (valid_mask[tok] == 0u) x[idx] = 0u;
}

// 11. Extract ego token (n=0) from H_out [B, N, D] and concat with z_t [B, D] -> h_ego [B, 2*D]
extern "C" __global__ void extract_ego_concat_f32(
    const float* __restrict__ h_out,
    const float* __restrict__ z_t,
    float* __restrict__ h_ego,
    int B,
    int N,
    int D
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= D) return;
    h_ego[(size_t)b * (2 * D) + d] = h_out[((size_t)b * N) * D + d];
    h_ego[(size_t)b * (2 * D) + D + d] = z_t[(size_t)b * D + d];
}

extern "C" __global__ void extract_ego_concat_bwd_f32(
    const float* __restrict__ dh_ego,
    float* __restrict__ dh_out,
    float* __restrict__ dz_t,
    int B,
    int N,
    int D
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= D) return;
    dh_out[((size_t)b * N) * D + d] += dh_ego[(size_t)b * (2 * D) + d];
    dz_t[(size_t)b * D + d] += dh_ego[(size_t)b * (2 * D) + D + d];
}

// 12. SiLU forward & backward (FP32) for MLP heads
extern "C" __global__ void silu_fwd_f32(const float* x, float* y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        y[i] = v * sigmoid_stable(v);
    }
}

extern "C" __global__ void silu_bwd_f32(const float* dy, const float* x, float* dx, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float s = sigmoid_stable(v);
        dx[i] = dy[i] * (s + v * s * (1.0f - s));
    }
}

// 13. HL-Gauss / C51 distributional value expectation & cross-entropy loss + gradient
//     logits [B, 51], target_val [B] -> expected_val [B], d_logits [B, 51], loss_out [B]
extern "C" __global__ void hl_gauss_critic_fwd_bwd(
    const float* __restrict__ logits,
    const float* __restrict__ target_vals,
    float* __restrict__ expected_val,
    float* __restrict__ d_logits,
    float* __restrict__ loss_out,
    int B,
    int num_bins,
    float v_min,
    float v_max,
    float sigma,
    float loss_scale
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const float* row = logits + (size_t)b * num_bins;
    float max_l = -1e30f;
    for (int i = 0; i < num_bins; ++i) {
        if (row[i] > max_l) max_l = row[i];
    }
    float sum_e = 0.0f;
    for (int i = 0; i < num_bins; ++i) {
        sum_e += expf(row[i] - max_l);
    }
    float inv_sum = 1.0f / fmaxf(sum_e, 1e-20f);
    float bin_w = (v_max - v_min) / (float)(num_bins - 1);

    float ev = 0.0f;
    for (int i = 0; i < num_bins; ++i) {
        float p = expf(row[i] - max_l) * inv_sum;
        float center = v_min + (float)i * bin_w;
        ev += p * center;
    }
    expected_val[b] = ev;

    if (target_vals != 0 && d_logits != 0) {
        float tgt = fminf(fmaxf(target_vals[b], v_min), v_max);
        // HL-Gauss soft target probabilities via erf / Gaussian kernel
        float q_sum = 0.0f;
        float inv_2s2 = 0.5f / (sigma * sigma);
        for (int i = 0; i < num_bins; ++i) {
            float c = v_min + (float)i * bin_w;
            float diff = c - tgt;
            q_sum += expf(-diff * diff * inv_2s2);
        }
        float inv_q = 1.0f / fmaxf(q_sum, 1e-20f);
        float ce = 0.0f;
        float* drow = d_logits + (size_t)b * num_bins;
        for (int i = 0; i < num_bins; ++i) {
            float p = expf(row[i] - max_l) * inv_sum;
            float c = v_min + (float)i * bin_w;
            float diff = c - tgt;
            float q = expf(-diff * diff * inv_2s2) * inv_q;
            float log_p = (row[i] - max_l) - logf(fmaxf(sum_e, 1e-20f));
            ce -= q * log_p;
            drow[i] = (p - q) * loss_scale;
        }
        if (loss_out != 0) loss_out[b] = ce;
    }
}

// 14. Zero buffer, elementwise add, scale, and squared-norm partial sum (deterministic)
extern "C" __global__ void zero_f32(float* x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}

extern "C" __global__ void add_inplace_f32(float* dst, const float* src, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += scale * src[i];
}

extern "C" __global__ void scale_inplace_f32(float* x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

extern "C" __global__ void l2_sq_block_reduce_f32(const float* x, float* block_out, int n) {
    extern __shared__ float smem[];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float v = (i < n) ? x[i] : 0.0f;
    float sum = block_reduce_sum(v * v, smem);
    if (threadIdx.x == 0) block_out[blockIdx.x] = sum;
}

// 15. Shrink-Perturb in-place on FP32 master weights + BF16 shadow sync
extern "C" __global__ void shrink_perturb_f32(
    float* __restrict__ w_f32,
    unsigned short* __restrict__ w_bf16,
    const float* __restrict__ init_noise,
    float alpha,
    float beta,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = alpha * w_f32[i] + beta * init_noise[i];
        w_f32[i] = v;
        if (w_bf16 != 0) w_bf16[i] = f32_to_bf16_rn(v);
    }
}

// 16. Extract ego token [B, D] from H [B, N, D] (for early-exit probe)
extern "C" __global__ void extract_ego_only_f32(
    const float* __restrict__ h,
    float* __restrict__ ego_out,
    int B,
    int N,
    int D
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B || d >= D) return;
    ego_out[(size_t)b * D + d] = h[((size_t)b * N) * D + d];
}

// 17. Concatenate [h_ego (512), action (11), dt (1)] -> wm_in [B, 524]
extern "C" __global__ void concat_wm_in_f32(
    const float* __restrict__ h_ego,
    const float* __restrict__ act_dt,
    float* __restrict__ wm_in,
    int B,
    int ego_dim,
    int aux_dim
) {
    int b = blockIdx.x;
    int j = threadIdx.x;
    int total = ego_dim + aux_dim;
    if (b >= B) return;
    for (int c = j; c < total; c += blockDim.x) {
        if (c < ego_dim) {
            wm_in[(size_t)b * total + c] = h_ego[(size_t)b * ego_dim + c];
        } else {
            wm_in[(size_t)b * total + c] = act_dt[(size_t)b * aux_dim + (c - ego_dim)];
        }
    }
}

extern "C" __global__ void slice_dwm_in_to_dego_f32(
    const float* __restrict__ dwm_in,
    float* __restrict__ dh_ego,
    int B,
    int ego_dim,
    int aux_dim
) {
    int b = blockIdx.x;
    int total = ego_dim + aux_dim;
    if (b >= B) return;
    for (int c = threadIdx.x; c < ego_dim; c += blockDim.x) {
        dh_ego[(size_t)b * ego_dim + c] += dwm_in[(size_t)b * total + c];
    }
}

__device__ __forceinline__ float block_reduce_sum_256_fast(float val) {
    __shared__ float warp_sums[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    if (lane == 0) warp_sums[warp] = val;
    __syncthreads();
    float tot = (threadIdx.x < 8) ? warp_sums[threadIdx.x] : 0.0f;
    if (warp == 0) {
        tot += __shfl_xor_sync(0xffffffffu, tot, 4);
        tot += __shfl_xor_sync(0xffffffffu, tot, 2);
        tot += __shfl_xor_sync(0xffffffffu, tot, 1);
        if (lane == 0) warp_sums[0] = tot;
    }
    __syncthreads();
    return warp_sums[0];
}

// Fused RMSNorm + token mask + f32->bf16 (replaces 3 full-tensor kernels in inference!)
// gridDim.x = rows, blockDim.x = 256 (D = 256)
extern "C" __global__ void fused_rmsnorm_mask_to_bf16(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const unsigned int* __restrict__ valid_mask,
    unsigned short* __restrict__ y_bf16,
    int rows,
    float eps
) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= rows || d >= 256) return;
    size_t idx = (size_t)row * 256 + d;
    if (valid_mask[row] == 0u) {
        y_bf16[idx] = 0u;
        return;
    }
    float v = x[idx];
    float ss = block_reduce_sum_256_fast(v * v);
    float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
    y_bf16[idx] = f32_to_bf16_rn(v * inv_rms * w[d]);
}

// Fused Post-Attn RMSNorm + Scaled Residual + Token Mask + Pre-FFN RMSNorm + f32->bf16
// (collapses 6 full-tensor kernels into 1 register-resident kernel!)
extern "C" __global__ void fused_attn_post_to_ffn_in(
    const float* __restrict__ x_resid,
    const float* __restrict__ raw_attn_o,
    const float* __restrict__ wn_post,
    const float* __restrict__ wn_ffn_in,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ h_mid_out,
    unsigned short* __restrict__ ffn_in_bf16,
    int rows,
    float resid_scale,
    float eps
) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= rows || d >= 256) return;
    size_t idx = (size_t)row * 256 + d;
    if (valid_mask[row] == 0u) {
        h_mid_out[idx] = 0.0f;
        ffn_in_bf16[idx] = 0u;
        return;
    }
    float q = raw_attn_o[idx];
    float ss1 = block_reduce_sum_256_fast(q * q);
    float inv_rms1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    float hm = x_resid[idx] + resid_scale * (q * inv_rms1 * wn_post[d]);
    h_mid_out[idx] = hm;
    float ss2 = block_reduce_sum_256_fast(hm * hm);
    float inv_rms2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
    ffn_in_bf16[idx] = f32_to_bf16_rn(hm * inv_rms2 * wn_ffn_in[d]);
}

// Fused Post-FFN RMSNorm + Scaled Residual + Token Mask (collapses 3 full-tensor kernels into 1!)
extern "C" __global__ void fused_rmsnorm_resid_mask_f32(
    const float* __restrict__ x_resid,
    const float* __restrict__ raw_out,
    const float* __restrict__ wn_post,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ h_out,
    int rows,
    float resid_scale,
    float eps
) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= rows || d >= 256) return;
    size_t idx = (size_t)row * 256 + d;
    if (valid_mask[row] == 0u) {
        h_out[idx] = 0.0f;
        return;
    }
    float v = raw_out[idx];
    float ss = block_reduce_sum_256_fast(v * v);
    float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
    h_out[idx] = x_resid[idx] + resid_scale * (v * inv_rms * wn_post[d]);
}

// Training variant: Fused RMSNorm + token mask + f32->bf16 + inv_rms output
extern "C" __global__ void fused_rmsnorm_mask_to_bf16_train(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const unsigned int* __restrict__ valid_mask,
    unsigned short* __restrict__ y_bf16,
    float* __restrict__ inv_rms_out,
    int rows,
    float eps
) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= rows || d >= 256) return;
    size_t idx = (size_t)row * 256 + d;
    if (valid_mask[row] == 0u) {
        y_bf16[idx] = 0u;
        if (d == 0) inv_rms_out[row] = 0.0f;
        return;
    }
    float v = x[idx];
    float ss = block_reduce_sum_256_fast(v * v);
    float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (d == 0) inv_rms_out[row] = inv_rms;
    y_bf16[idx] = f32_to_bf16_rn(v * inv_rms * w[d]);
}

// Training variant: Fused Post-Attn RMSNorm + Residual + Mask + Pre-FFN RMSNorm + f32->bf16 + both inv_rms outputs
extern "C" __global__ void fused_attn_post_to_ffn_in_train(
    const float* __restrict__ x_resid,
    const float* __restrict__ raw_attn_o,
    const float* __restrict__ wn_post,
    const float* __restrict__ wn_ffn_in,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ h_mid_out,
    unsigned short* __restrict__ ffn_in_bf16,
    float* __restrict__ inv_rms1_out,
    float* __restrict__ inv_rms2_out,
    int rows,
    float resid_scale,
    float eps
) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= rows || d >= 256) return;
    size_t idx = (size_t)row * 256 + d;
    if (valid_mask[row] == 0u) {
        h_mid_out[idx] = 0.0f;
        ffn_in_bf16[idx] = 0u;
        if (d == 0) {
            inv_rms1_out[row] = 0.0f;
            inv_rms2_out[row] = 0.0f;
        }
        return;
    }
    float q = raw_attn_o[idx];
    float ss1 = block_reduce_sum_256_fast(q * q);
    float inv_rms1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    float hm = x_resid[idx] + resid_scale * (q * inv_rms1 * wn_post[d]);
    h_mid_out[idx] = hm;
    float ss2 = block_reduce_sum_256_fast(hm * hm);
    float inv_rms2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
    if (d == 0) {
        inv_rms1_out[row] = inv_rms1;
        inv_rms2_out[row] = inv_rms2;
    }
    ffn_in_bf16[idx] = f32_to_bf16_rn(hm * inv_rms2 * wn_ffn_in[d]);
}

// Training variant: Fused Post-FFN RMSNorm + Scaled Residual + Token Mask + inv_rms output
extern "C" __global__ void fused_rmsnorm_resid_mask_train(
    const float* __restrict__ x_resid,
    const float* __restrict__ raw_out,
    const float* __restrict__ wn_post,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ h_out,
    float* __restrict__ inv_rms_out,
    int rows,
    float resid_scale,
    float eps
) {
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= rows || d >= 256) return;
    size_t idx = (size_t)row * 256 + d;
    if (valid_mask[row] == 0u) {
        h_out[idx] = 0.0f;
        if (d == 0) inv_rms_out[row] = 0.0f;
        return;
    }
    float v = raw_out[idx];
    float ss = block_reduce_sum_256_fast(v * v);
    float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (d == 0) inv_rms_out[row] = inv_rms;
    h_out[idx] = x_resid[idx] + resid_scale * (v * inv_rms * wn_post[d]);
}

// Fused residual add + token mask (collapses add_residual_scaled + apply_token_mask in backward!)
extern "C" __global__ void fused_add_resid_mask_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ out,
    int total_tokens,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)total_tokens * D;
    if (idx >= total) return;
    int tok = (int)(idx / D);
    out[idx] = (valid_mask[tok] != 0u) ? (a[idx] + b[idx]) : 0.0f;
}
"#;

#[inline]
fn grid_1d(n: usize, block: u32) -> u32 {
    n.div_ceil(block as usize) as u32
}

#[inline]
fn next_pow2_capped(v: usize, max_t: u32) -> u32 {
    let mut p = 32u32;
    while (p as usize) < v && p < max_t {
        p <<= 1;
    }
    p.min(max_t)
}

pub struct BrainOps {
    add_bias_f32: CudaFunction,
    bias_bwd_f32: CudaFunction,
    entity_encode_fwd_f32: CudaFunction,
    entity_encode_bwd_params_f32: CudaFunction,
    entity_encode_bwd_dx_f32: CudaFunction,
    entity_type_rmsnorm_fwd_f32: CudaFunction,
    entity_type_rmsnorm_bwd_dx_f32: CudaFunction,
    entity_type_rmsnorm_bwd_dw_f32: CudaFunction,
    pool_concat_cfc_in_f32: CudaFunction,
    pool_concat_cfc_in_bwd_f32: CudaFunction,
    split_cfc_4_f32: CudaFunction,
    merge_cfc_4_bwd_f32: CudaFunction,
    broadcast_add_masked_f32: CudaFunction,
    broadcast_add_masked_bwd_dz_f32: CudaFunction,
    apply_token_mask_f32: CudaFunction,
    apply_token_mask_bf16: CudaFunction,
    extract_ego_concat_f32: CudaFunction,
    extract_ego_concat_bwd_f32: CudaFunction,
    silu_fwd_f32: CudaFunction,
    silu_bwd_f32: CudaFunction,
    hl_gauss_critic_fwd_bwd: CudaFunction,
    zero_f32: CudaFunction,
    add_inplace_f32: CudaFunction,
    scale_inplace_f32: CudaFunction,
    l2_sq_block_reduce_f32: CudaFunction,
    shrink_perturb_f32: CudaFunction,
    extract_ego_only_f32: CudaFunction,
    concat_wm_in_f32: CudaFunction,
    slice_dwm_in_to_dego_f32: CudaFunction,
    fused_rmsnorm_mask_to_bf16: CudaFunction,
    fused_attn_post_to_ffn_in: CudaFunction,
    fused_rmsnorm_resid_mask_f32: CudaFunction,
    fused_rmsnorm_mask_to_bf16_train: CudaFunction,
    fused_attn_post_to_ffn_in_train: CudaFunction,
    fused_rmsnorm_resid_mask_train: CudaFunction,
    fused_add_resid_mask_f32: CudaFunction,
}

impl BrainOps {
    pub fn new(env: &CudaEnv) -> Result<Self> {
        let m = env.compile_and_load("thrive_brain_ops", BRAIN_OPS_CU)?;
        Ok(Self {
            add_bias_f32: m.load_function("add_bias_f32")?,
            bias_bwd_f32: m.load_function("bias_bwd_f32")?,
            entity_encode_fwd_f32: m.load_function("entity_encode_fwd_f32")?,
            entity_encode_bwd_params_f32: m.load_function("entity_encode_bwd_params_f32")?,
            entity_encode_bwd_dx_f32: m.load_function("entity_encode_bwd_dx_f32")?,
            entity_type_rmsnorm_fwd_f32: m.load_function("entity_type_rmsnorm_fwd_f32")?,
            entity_type_rmsnorm_bwd_dx_f32: m.load_function("entity_type_rmsnorm_bwd_dx_f32")?,
            entity_type_rmsnorm_bwd_dw_f32: m.load_function("entity_type_rmsnorm_bwd_dw_f32")?,
            pool_concat_cfc_in_f32: m.load_function("pool_concat_cfc_in_f32")?,
            pool_concat_cfc_in_bwd_f32: m.load_function("pool_concat_cfc_in_bwd_f32")?,
            split_cfc_4_f32: m.load_function("split_cfc_4_f32")?,
            merge_cfc_4_bwd_f32: m.load_function("merge_cfc_4_bwd_f32")?,
            broadcast_add_masked_f32: m.load_function("broadcast_add_masked_f32")?,
            broadcast_add_masked_bwd_dz_f32: m.load_function("broadcast_add_masked_bwd_dz_f32")?,
            apply_token_mask_f32: m.load_function("apply_token_mask_f32")?,
            apply_token_mask_bf16: m.load_function("apply_token_mask_bf16")?,
            extract_ego_concat_f32: m.load_function("extract_ego_concat_f32")?,
            extract_ego_concat_bwd_f32: m.load_function("extract_ego_concat_bwd_f32")?,
            silu_fwd_f32: m.load_function("silu_fwd_f32")?,
            silu_bwd_f32: m.load_function("silu_bwd_f32")?,
            hl_gauss_critic_fwd_bwd: m.load_function("hl_gauss_critic_fwd_bwd")?,
            zero_f32: m.load_function("zero_f32")?,
            add_inplace_f32: m.load_function("add_inplace_f32")?,
            scale_inplace_f32: m.load_function("scale_inplace_f32")?,
            l2_sq_block_reduce_f32: m.load_function("l2_sq_block_reduce_f32")?,
            shrink_perturb_f32: m.load_function("shrink_perturb_f32")?,
            extract_ego_only_f32: m.load_function("extract_ego_only_f32")?,
            concat_wm_in_f32: m.load_function("concat_wm_in_f32")?,
            slice_dwm_in_to_dego_f32: m.load_function("slice_dwm_in_to_dego_f32")?,
            fused_rmsnorm_mask_to_bf16: m.load_function("fused_rmsnorm_mask_to_bf16")?,
            fused_attn_post_to_ffn_in: m.load_function("fused_attn_post_to_ffn_in")?,
            fused_rmsnorm_resid_mask_f32: m.load_function("fused_rmsnorm_resid_mask_f32")?,
            fused_rmsnorm_mask_to_bf16_train: m.load_function("fused_rmsnorm_mask_to_bf16_train")?,
            fused_attn_post_to_ffn_in_train: m.load_function("fused_attn_post_to_ffn_in_train")?,
            fused_rmsnorm_resid_mask_train: m.load_function("fused_rmsnorm_resid_mask_train")?,
            fused_add_resid_mask_f32: m.load_function("fused_add_resid_mask_f32")?,
        })
    }

    pub fn add_bias_f32<Y: DevicePtrMut<f32>, B: DevicePtr<f32>>(
        &self,
        env: &CudaEnv,
        y: &mut Y,
        b: &B,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        let total = rows * cols;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (ri, ci) = (rows as i32, cols as i32);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        let (bp, _gb) = b.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.add_bias_f32)
                .arg(&yp)
                .arg(&bp)
                .arg(&ri)
                .arg(&ci)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn bias_bwd_f32<DY: DevicePtr<f32>, DB: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        dy: &DY,
        db: &mut DB,
        rows: usize,
        cols: usize,
    ) -> Result<()> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(rows, 512);
        let cfg = LaunchConfig {
            grid_dim: (cols as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (ri, ci) = (rows as i32, cols as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (dbp, _gdb) = db.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.bias_bwd_f32)
                .arg(&dyp)
                .arg(&dbp)
                .arg(&ri)
                .arg(&ci)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_encode_fwd_f32<
        X: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        W: DevicePtr<f32>,
        Bi: DevicePtr<f32>,
        Te: DevicePtr<f32>,
        Y: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_in: &X,
        entity_types: &T,
        valid_mask: &M,
        w: &W,
        bias: &Bi,
        type_emb: &Te,
        y_out: &mut Y,
        total_tokens: usize,
        in_dim: usize,
        d_model: usize,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (total_tokens as u32, 1, 1),
            block_dim: (d_model as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (tti, idi, di) = (total_tokens as i32, in_dim as i32, d_model as i32);
        let (xp, _gx) = x_in.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (bp, _gb) = bias.device_ptr(&env.stream);
        let (tep, _gte) = type_emb.device_ptr(&env.stream);
        let (yp, _gy) = y_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_encode_fwd_f32)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&wp)
                .arg(&bp)
                .arg(&tep)
                .arg(&yp)
                .arg(&tti)
                .arg(&idi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_encode_bwd_params_f32<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        DW: DevicePtrMut<f32>,
        DB: DevicePtrMut<f32>,
        DT: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x_in: &X,
        entity_types: &T,
        valid_mask: &M,
        dw: &mut DW,
        dbias: &mut DB,
        dtype_emb: &mut DT,
        total_tokens: usize,
        in_dim: usize,
        d_model: usize,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let block = 128u32;
        let cfg = LaunchConfig {
            grid_dim: ((8 * d_model) as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (tti, idi, di) = (total_tokens as i32, in_dim as i32, d_model as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x_in.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (dwp, _gdw) = dw.device_ptr_mut(&env.stream);
        let (dbp, _gdb) = dbias.device_ptr_mut(&env.stream);
        let (dtp, _gdt) = dtype_emb.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_encode_bwd_params_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&dwp)
                .arg(&dbp)
                .arg(&dtp)
                .arg(&tti)
                .arg(&idi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_encode_bwd_dx_f32<
        DY: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        W: DevicePtr<f32>,
        DX: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        entity_types: &T,
        valid_mask: &M,
        w: &W,
        dx_in: &mut DX,
        total_tokens: usize,
        in_dim: usize,
        d_model: usize,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (total_tokens as u32, 1, 1),
            block_dim: (in_dim as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (tti, idi, di) = (total_tokens as i32, in_dim as i32, d_model as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (dxp, _gdx) = dx_in.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_encode_bwd_dx_f32)
                .arg(&dyp)
                .arg(&tp)
                .arg(&mp)
                .arg(&wp)
                .arg(&dxp)
                .arg(&tti)
                .arg(&idi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_type_rmsnorm_fwd_f32<
        X: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        W: DevicePtr<f32>,
        Y: DevicePtrMut<f32>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        entity_types: &T,
        valid_mask: &M,
        w_norm: &W,
        y: &mut Y,
        inv_rms: &mut R,
        total_tokens: usize,
        d_model: usize,
        eps: f32,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let block = next_pow2_capped(d_model, 512);
        let cfg = LaunchConfig {
            grid_dim: (total_tokens as u32, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let (tti, di) = (total_tokens as i32, d_model as i32);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (wp, _gw) = w_norm.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.entity_type_rmsnorm_fwd_f32)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&wp)
                .arg(&yp)
                .arg(&rp)
                .arg(&tti)
                .arg(&di)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn entity_type_rmsnorm_bwd_f32<
        DY: DevicePtr<f32>,
        X: DevicePtr<f32>,
        T: DevicePtr<u32>,
        M: DevicePtr<u32>,
        W: DevicePtr<f32>,
        R: DevicePtr<f32>,
        DX: DevicePtrMut<f32>,
        DW: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        entity_types: &T,
        valid_mask: &M,
        w_norm: &W,
        inv_rms: &R,
        dx: &mut DX,
        dw_norm: &mut DW,
        total_tokens: usize,
        d_model: usize,
    ) -> Result<()> {
        if total_tokens == 0 {
            return Ok(());
        }
        let (tti, di) = (total_tokens as i32, d_model as i32);
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (tp, _gt) = entity_types.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (wp, _gw) = w_norm.device_ptr(&env.stream);
        let (rp, _gr) = inv_rms.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        let (dwp, _gdw) = dw_norm.device_ptr_mut(&env.stream);

        let block_dx = next_pow2_capped(d_model, 512);
        let cfg_dx = LaunchConfig {
            grid_dim: (total_tokens as u32, 1, 1),
            block_dim: (block_dx, 1, 1),
            shared_mem_bytes: block_dx * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.entity_type_rmsnorm_bwd_dx_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&wp)
                .arg(&rp)
                .arg(&dxp)
                .arg(&tti)
                .arg(&di)
                .launch(cfg_dx)?;
        }

        let block_dw = next_pow2_capped(total_tokens, 512);
        let cfg_dw = LaunchConfig {
            grid_dim: ((8 * d_model) as u32, 1, 1),
            block_dim: (block_dw, 1, 1),
            shared_mem_bytes: block_dw * 4,
        };
        unsafe {
            env.stream
                .launch_builder(&self.entity_type_rmsnorm_bwd_dw_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&tp)
                .arg(&mp)
                .arg(&rp)
                .arg(&dwp)
                .arg(&tti)
                .arg(&di)
                .launch(cfg_dw)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pool_concat_cfc_in_f32<
        H: DevicePtr<f32>,
        M: DevicePtr<u32>,
        Z: DevicePtr<f32>,
        UZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_pre: &H,
        valid_mask: &M,
        z_prev: &Z,
        uz_out: &mut UZ,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (hp, _gh) = h_pre.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (zp, _gz) = z_prev.device_ptr(&env.stream);
        let (uzp, _guz) = uz_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.pool_concat_cfc_in_f32)
                .arg(&hp)
                .arg(&mp)
                .arg(&zp)
                .arg(&uzp)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn pool_concat_cfc_in_bwd_f32<
        DUZ: DevicePtr<f32>,
        M: DevicePtr<u32>,
        DH: DevicePtrMut<f32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        duz: &DUZ,
        valid_mask: &M,
        dh_pre: &mut DH,
        dz_prev: &mut DZ,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (duzp, _gduz) = duz.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (dhp, _gdh) = dh_pre.device_ptr_mut(&env.stream);
        let (dzp, _gdz) = dz_prev.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.pool_concat_cfc_in_bwd_f32)
                .arg(&duzp)
                .arg(&mp)
                .arg(&dhp)
                .arg(&dzp)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_cfc_4_f32<
        P: DevicePtr<f32>,
        T: DevicePtrMut<f32>,
        F: DevicePtrMut<f32>,
        G1: DevicePtrMut<f32>,
        G2: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        packed: &P,
        raw_tau: &mut T,
        f_gate: &mut F,
        g1: &mut G1,
        g2: &mut G2,
        b: usize,
        d: usize,
    ) -> Result<()> {
        let total = b * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, di) = (b as i32, d as i32);
        let (pp, _gp) = packed.device_ptr(&env.stream);
        let (tp, _gt) = raw_tau.device_ptr_mut(&env.stream);
        let (fp, _gf) = f_gate.device_ptr_mut(&env.stream);
        let (g1p, _gg1) = g1.device_ptr_mut(&env.stream);
        let (g2p, _gg2) = g2.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.split_cfc_4_f32)
                .arg(&pp)
                .arg(&tp)
                .arg(&fp)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&bi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn merge_cfc_4_bwd_f32<
        DT: DevicePtr<f32>,
        DF: DevicePtr<f32>,
        DG1: DevicePtr<f32>,
        DG2: DevicePtr<f32>,
        G1: DevicePtr<f32>,
        G2: DevicePtr<f32>,
        DP: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        d_raw_tau: &DT,
        d_f_gate: &DF,
        d_g1: &DG1,
        d_g2: &DG2,
        g1_tanh: &G1,
        g2_tanh: &G2,
        d_packed: &mut DP,
        b: usize,
        d: usize,
    ) -> Result<()> {
        let total = b * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, di) = (b as i32, d as i32);
        let (dtp, _gdt) = d_raw_tau.device_ptr(&env.stream);
        let (dfp, _gdf) = d_f_gate.device_ptr(&env.stream);
        let (dg1p, _gdg1) = d_g1.device_ptr(&env.stream);
        let (dg2p, _gdg2) = d_g2.device_ptr(&env.stream);
        let (g1p, _gg1) = g1_tanh.device_ptr(&env.stream);
        let (g2p, _gg2) = g2_tanh.device_ptr(&env.stream);
        let (dpp, _gdp) = d_packed.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.merge_cfc_4_bwd_f32)
                .arg(&dtp)
                .arg(&dfp)
                .arg(&dg1p)
                .arg(&dg2p)
                .arg(&g1p)
                .arg(&g2p)
                .arg(&dpp)
                .arg(&bi)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn broadcast_add_masked_f32<
        HP: DevicePtr<f32>,
        ZP: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        h_pre: &HP,
        z_proj: &ZP,
        valid_mask: &M,
        h_out: &mut HO,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        let total = b * n * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (hpp, _ghp) = h_pre.device_ptr(&env.stream);
        let (zpp, _gzp) = z_proj.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.broadcast_add_masked_f32)
                .arg(&hpp)
                .arg(&zpp)
                .arg(&mp)
                .arg(&hop)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn broadcast_add_masked_bwd_dz_f32<
        DH: DevicePtr<f32>,
        M: DevicePtr<u32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dh: &DH,
        valid_mask: &M,
        dz_proj: &mut DZ,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (dhp, _gdh) = dh.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (dzp, _gdz) = dz_proj.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.broadcast_add_masked_bwd_dz_f32)
                .arg(&dhp)
                .arg(&mp)
                .arg(&dzp)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn apply_token_mask_f32<X: DevicePtrMut<f32>, M: DevicePtr<u32>>(
        &self,
        env: &CudaEnv,
        x: &mut X,
        valid_mask: &M,
        total_tokens: usize,
        d: usize,
    ) -> Result<()> {
        let total = total_tokens * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (tti, di) = (total_tokens as i32, d as i32);
        let (xp, _gx) = x.device_ptr_mut(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.apply_token_mask_f32)
                .arg(&xp)
                .arg(&mp)
                .arg(&tti)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn apply_token_mask_bf16<X: DevicePtrMut<bf16>, M: DevicePtr<u32>>(
        &self,
        env: &CudaEnv,
        x: &mut X,
        valid_mask: &M,
        total_tokens: usize,
        d: usize,
    ) -> Result<()> {
        let total = total_tokens * d;
        if total == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (tti, di) = (total_tokens as i32, d as i32);
        let (xp, _gx) = x.device_ptr_mut(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.apply_token_mask_bf16)
                .arg(&xp)
                .arg(&mp)
                .arg(&tti)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn extract_ego_concat_f32<H: DevicePtr<f32>, Z: DevicePtr<f32>, E: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        h_out: &H,
        z_t: &Z,
        h_ego: &mut E,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (hp, _gh) = h_out.device_ptr(&env.stream);
        let (zp, _gz) = z_t.device_ptr(&env.stream);
        let (ep, _ge) = h_ego.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.extract_ego_concat_f32)
                .arg(&hp)
                .arg(&zp)
                .arg(&ep)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn extract_ego_concat_bwd_f32<
        DE: DevicePtr<f32>,
        DH: DevicePtrMut<f32>,
        DZ: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        dh_ego: &DE,
        dh_out: &mut DH,
        dz_t: &mut DZ,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (dep, _gde) = dh_ego.device_ptr(&env.stream);
        let (dhp, _gdh) = dh_out.device_ptr_mut(&env.stream);
        let (dzp, _gdz) = dz_t.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.extract_ego_concat_bwd_f32)
                .arg(&dep)
                .arg(&dhp)
                .arg(&dzp)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn silu_fwd_f32<X: DevicePtr<f32>, Y: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        x: &X,
        y: &mut Y,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (yp, _gy) = y.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.silu_fwd_f32)
                .arg(&xp)
                .arg(&yp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn silu_bwd_f32<DY: DevicePtr<f32>, X: DevicePtr<f32>, DX: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        dy: &DY,
        x: &X,
        dx: &mut DX,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (dyp, _gdy) = dy.device_ptr(&env.stream);
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (dxp, _gdx) = dx.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.silu_bwd_f32)
                .arg(&dyp)
                .arg(&xp)
                .arg(&dxp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn hl_gauss_critic_fwd_bwd<L: DevicePtr<f32>, EV: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        logits: &L,
        target_vals: Option<&CudaSlice<f32>>,
        expected_val: &mut EV,
        d_logits: Option<&mut CudaSlice<f32>>,
        loss_out: Option<&mut CudaSlice<f32>>,
        b: usize,
        num_bins: usize,
        v_min: f32,
        v_max: f32,
        sigma: f32,
        loss_scale: f32,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(b, 128), 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, nbi) = (b as i32, num_bins as i32);
        let (lp, _gl) = logits.device_ptr(&env.stream);
        let tg = target_vals.map(|t| t.device_ptr(&env.stream));
        let tp: u64 = tg.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let (evp, _gev) = expected_val.device_ptr_mut(&env.stream);
        let dlg = d_logits.map(|d| d.device_ptr_mut(&env.stream));
        let dlp: u64 = dlg.as_ref().map(|(p, _)| *p).unwrap_or(0);
        let lg = loss_out.map(|l| l.device_ptr_mut(&env.stream));
        let lop: u64 = lg.as_ref().map(|(p, _)| *p).unwrap_or(0);
        unsafe {
            env.stream
                .launch_builder(&self.hl_gauss_critic_fwd_bwd)
                .arg(&lp)
                .arg(&tp)
                .arg(&evp)
                .arg(&dlp)
                .arg(&lop)
                .arg(&bi)
                .arg(&nbi)
                .arg(&v_min)
                .arg(&v_max)
                .arg(&sigma)
                .arg(&loss_scale)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn zero_f32<X: DevicePtrMut<f32>>(&self, env: &CudaEnv, x: &mut X, n: usize) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.zero_f32)
                .arg(&xp)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn add_inplace_f32<D: DevicePtrMut<f32>, S: DevicePtr<f32>>(
        &self,
        env: &CudaEnv,
        dst: &mut D,
        src: &S,
        scale: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (dp, _gd) = dst.device_ptr_mut(&env.stream);
        let (sp, _gs) = src.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.add_inplace_f32)
                .arg(&dp)
                .arg(&sp)
                .arg(&scale)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn scale_inplace_f32<X: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        x: &mut X,
        scale: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (xp, _gx) = x.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.scale_inplace_f32)
                .arg(&xp)
                .arg(&scale)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    /// Deterministic global L2 norm of an FP32 device buffer (two-stage block reduce + host sum).
    pub fn l2_norm_f32<X: DevicePtr<f32>>(
        &self,
        env: &CudaEnv,
        x: &X,
        n: usize,
    ) -> Result<f32> {
        if n == 0 {
            return Ok(0.0);
        }
        let block = 256u32;
        let blocks = grid_1d(n, block);
        let mut partial = env.alloc_f32(blocks as usize)?;
        let cfg = LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: block * 4,
        };
        let ni = n as i32;
        {
            let (xp, _gx) = x.device_ptr(&env.stream);
            let (pp, _gp) = partial.device_ptr_mut(&env.stream);
            unsafe {
                env.stream
                    .launch_builder(&self.l2_sq_block_reduce_f32)
                    .arg(&xp)
                    .arg(&pp)
                    .arg(&ni)
                    .launch(cfg)?;
            }
        }
        let host = env.stream.clone_dtoh(&partial)?;
        let sum_sq: f64 = host.iter().map(|&v| v as f64).sum();
        Ok(sum_sq.sqrt() as f32)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn shrink_perturb_f32<
        W: DevicePtrMut<f32>,
        WB: DevicePtrMut<bf16>,
        N: DevicePtr<f32>,
    >(
        &self,
        env: &CudaEnv,
        w_f32: &mut W,
        w_bf16: &mut WB,
        init_noise: &N,
        alpha: f32,
        beta: f32,
        n: usize,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(n, 256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ni = n as i32;
        let (wp, _gw) = w_f32.device_ptr_mut(&env.stream);
        let (wbp, _gwb) = w_bf16.device_ptr_mut(&env.stream);
        let (np, _gn) = init_noise.device_ptr(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.shrink_perturb_f32)
                .arg(&wp)
                .arg(&wbp)
                .arg(&np)
                .arg(&alpha)
                .arg(&beta)
                .arg(&ni)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn extract_ego_only_f32<H: DevicePtr<f32>, E: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        h: &H,
        ego_out: &mut E,
        b: usize,
        n: usize,
        d: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (d as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ni, di) = (b as i32, n as i32, d as i32);
        let (hp, _gh) = h.device_ptr(&env.stream);
        let (ep, _ge) = ego_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.extract_ego_only_f32)
                .arg(&hp)
                .arg(&ep)
                .arg(&bi)
                .arg(&ni)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn concat_wm_in_f32<E: DevicePtr<f32>, A: DevicePtr<f32>, O: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        h_ego: &E,
        act_dt: &A,
        wm_in: &mut O,
        b: usize,
        ego_dim: usize,
        aux_dim: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ei, ai) = (b as i32, ego_dim as i32, aux_dim as i32);
        let (ep, _ge) = h_ego.device_ptr(&env.stream);
        let (ap, _ga) = act_dt.device_ptr(&env.stream);
        let (op, _go) = wm_in.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.concat_wm_in_f32)
                .arg(&ep)
                .arg(&ap)
                .arg(&op)
                .arg(&bi)
                .arg(&ei)
                .arg(&ai)
                .launch(cfg)?;
        }
        Ok(())
    }

    pub fn slice_dwm_in_to_dego_f32<DW: DevicePtr<f32>, DE: DevicePtrMut<f32>>(
        &self,
        env: &CudaEnv,
        dwm_in: &DW,
        dh_ego: &mut DE,
        b: usize,
        ego_dim: usize,
        aux_dim: usize,
    ) -> Result<()> {
        if b == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (b as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (bi, ei, ai) = (b as i32, ego_dim as i32, aux_dim as i32);
        let (dwp, _gdw) = dwm_in.device_ptr(&env.stream);
        let (dep, _gde) = dh_ego.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.slice_dwm_in_to_dego_f32)
                .arg(&dwp)
                .arg(&dep)
                .arg(&bi)
                .arg(&ei)
                .arg(&ai)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_mask_to_bf16<
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        Y: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        valid_mask: &M,
        y_bf16: &mut Y,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ri = rows as i32;
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (yp, _gy) = y_bf16.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_mask_to_bf16)
                .arg(&xp)
                .arg(&wp)
                .arg(&mp)
                .arg(&yp)
                .arg(&ri)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_post_to_ffn_in<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HM: DevicePtrMut<f32>,
        FI: DevicePtrMut<bf16>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_attn_o: &RO,
        wn_post: &W1,
        wn_ffn_in: &W2,
        valid_mask: &M,
        h_mid_out: &mut HM,
        ffn_in_bf16: &mut FI,
        rows: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ri = rows as i32;
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_attn_o.device_ptr(&env.stream);
        let (w1p, _gw1) = wn_post.device_ptr(&env.stream);
        let (w2p, _gw2) = wn_ffn_in.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hmp, _ghm) = h_mid_out.device_ptr_mut(&env.stream);
        let (fip, _gfi) = ffn_in_bf16.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_attn_post_to_ffn_in)
                .arg(&xrp)
                .arg(&rop)
                .arg(&w1p)
                .arg(&w2p)
                .arg(&mp)
                .arg(&hmp)
                .arg(&fip)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_resid_mask_f32<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HO: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out: &RO,
        wn_post: &W,
        valid_mask: &M,
        h_out: &mut HO,
        rows: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ri = rows as i32;
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_out.device_ptr(&env.stream);
        let (wp, _gw) = wn_post.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_mask_f32)
                .arg(&xrp)
                .arg(&rop)
                .arg(&wp)
                .arg(&mp)
                .arg(&hop)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_mask_to_bf16_train<
        X: DevicePtr<f32>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        Y: DevicePtrMut<bf16>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x: &X,
        w: &W,
        valid_mask: &M,
        y_bf16: &mut Y,
        inv_rms_out: &mut R,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ri = rows as i32;
        let (xp, _gx) = x.device_ptr(&env.stream);
        let (wp, _gw) = w.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (yp, _gy) = y_bf16.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_mask_to_bf16_train)
                .arg(&xp)
                .arg(&wp)
                .arg(&mp)
                .arg(&yp)
                .arg(&rp)
                .arg(&ri)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_attn_post_to_ffn_in_train<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W1: DevicePtr<f32>,
        W2: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HM: DevicePtrMut<f32>,
        FI: DevicePtrMut<bf16>,
        R1: DevicePtrMut<f32>,
        R2: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_attn_o: &RO,
        wn_post: &W1,
        wn_ffn_in: &W2,
        valid_mask: &M,
        h_mid_out: &mut HM,
        ffn_in_bf16: &mut FI,
        inv_rms1_out: &mut R1,
        inv_rms2_out: &mut R2,
        rows: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ri = rows as i32;
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_attn_o.device_ptr(&env.stream);
        let (w1p, _gw1) = wn_post.device_ptr(&env.stream);
        let (w2p, _gw2) = wn_ffn_in.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hmp, _ghm) = h_mid_out.device_ptr_mut(&env.stream);
        let (fip, _gfi) = ffn_in_bf16.device_ptr_mut(&env.stream);
        let (r1p, _gr1) = inv_rms1_out.device_ptr_mut(&env.stream);
        let (r2p, _gr2) = inv_rms2_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_attn_post_to_ffn_in_train)
                .arg(&xrp)
                .arg(&rop)
                .arg(&w1p)
                .arg(&w2p)
                .arg(&mp)
                .arg(&hmp)
                .arg(&fip)
                .arg(&r1p)
                .arg(&r2p)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_rmsnorm_resid_mask_train<
        XR: DevicePtr<f32>,
        RO: DevicePtr<f32>,
        W: DevicePtr<f32>,
        M: DevicePtr<u32>,
        HO: DevicePtrMut<f32>,
        R: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        x_resid: &XR,
        raw_out: &RO,
        wn_post: &W,
        valid_mask: &M,
        h_out: &mut HO,
        inv_rms_out: &mut R,
        rows: usize,
        resid_scale: f32,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let ri = rows as i32;
        let (xrp, _gxr) = x_resid.device_ptr(&env.stream);
        let (rop, _gro) = raw_out.device_ptr(&env.stream);
        let (wp, _gw) = wn_post.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (hop, _gho) = h_out.device_ptr_mut(&env.stream);
        let (rp, _gr) = inv_rms_out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_rmsnorm_resid_mask_train)
                .arg(&xrp)
                .arg(&rop)
                .arg(&wp)
                .arg(&mp)
                .arg(&hop)
                .arg(&rp)
                .arg(&ri)
                .arg(&resid_scale)
                .arg(&eps)
                .launch(cfg)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn fused_add_resid_mask_f32<
        A: DevicePtr<f32>,
        B: DevicePtr<f32>,
        M: DevicePtr<u32>,
        O: DevicePtrMut<f32>,
    >(
        &self,
        env: &CudaEnv,
        a: &A,
        b: &B,
        valid_mask: &M,
        out: &mut O,
        total_tokens: usize,
        d: usize,
    ) -> Result<()> {
        let total = total_tokens * d;
        if total == 0 {
            return Ok(());
        }
        let block = 256u32;
        let cfg = LaunchConfig {
            grid_dim: (grid_1d(total, block), 1, 1),
            block_dim: (block, 1, 1),
            shared_mem_bytes: 0,
        };
        let ti = total_tokens as i32;
        let di = d as i32;
        let (ap, _ga) = a.device_ptr(&env.stream);
        let (bp, _gb) = b.device_ptr(&env.stream);
        let (mp, _gm) = valid_mask.device_ptr(&env.stream);
        let (op, _go) = out.device_ptr_mut(&env.stream);
        unsafe {
            env.stream
                .launch_builder(&self.fused_add_resid_mask_f32)
                .arg(&ap)
                .arg(&bp)
                .arg(&mp)
                .arg(&op)
                .arg(&ti)
                .arg(&di)
                .launch(cfg)?;
        }
        Ok(())
    }
}
