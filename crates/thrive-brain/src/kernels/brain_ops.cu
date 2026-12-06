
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

// Validity of the ego token (token 0) of every sample: ego_mask[b] = valid_mask[b * N].
// Lets the row-wise fused kernels above run on a compact [B, D] ego stream.
extern "C" __global__ void gather_ego_mask_u32(
    const unsigned int* __restrict__ valid_mask,
    unsigned int* __restrict__ ego_mask,
    int B,
    int N
) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    ego_mask[b] = valid_mask[(size_t)b * N];
}

// Residual combine for an ego-query cross-attention block's backward:
//   out[B, N, D] = mask * (a[B, N, D] + (token == 0 ? ego[B, D] : 0))
// `a` is the gradient reaching every token through the keys/values, `ego` the gradient reaching
// the ego token through its own residual stream.
extern "C" __global__ void fused_add_ego_resid_mask_f32(
    const float* __restrict__ a,
    const float* __restrict__ ego,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ out,
    int total_tokens,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)total_tokens * D;
    if (idx >= total) return;
    int tok = (int)(idx / D);
    if (valid_mask[tok] == 0u) {
        out[idx] = 0.0f;
        return;
    }
    float v = a[idx];
    if (tok % N == 0) {
        int d = (int)(idx - (size_t)tok * D);
        v += ego[(size_t)(tok / N) * D + d];
    }
    out[idx] = v;
}

// =========================================================================
// Compact (Valid-Token Ragged) & Merged-LoRA / Fused Backward Kernels (D=256)
// Strictly header-free and free of hardware RMW intrinsics.
// =========================================================================

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Single-barrier block reduction for blockDim.x == 256 using an external 8-float slot.
// Callers running a multi-row loop alternate slot = ws[iter & 1] to stay race-free
// with only ONE __syncthreads() per row.
__device__ __forceinline__ float block_reduce_sum_256_db(float val, float* slot8) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_reduce_sum_f32(val);
    if (lane == 0) slot8[warp] = val;
    __syncthreads();
    float tot = (lane < 8) ? slot8[lane] : 0.0f;
    tot += __shfl_xor_sync(0xffffffffu, tot, 4);
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
    return __shfl_sync(0xffffffffu, tot, 0);
}

// Single-barrier block reduction for blockDim.x == 128 (4 warps).
__device__ __forceinline__ float block_reduce_sum_128_fast(float val) {
    __shared__ float ws[4];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_reduce_sum_f32(val);
    if (lane == 0) ws[warp] = val;
    __syncthreads();
    float tot = (lane < 4) ? ws[lane] : 0.0f;
    tot += __shfl_xor_sync(0xffffffffu, tot, 2);
    tot += __shfl_xor_sync(0xffffffffu, tot, 1);
    return __shfl_sync(0xffffffffu, tot, 0);
}

// 18. Deterministic GPU valid-token compaction for N_TOKENS = 32 (arbitrary B >= 0).
//     Launch with gridDim.x = 1, blockDim.x = 1024 (32 warps = 32 samples/iteration -> 4x faster).
//     Pass type_offsets == 0 during inference to skip entity-type bucketing.
extern "C" __global__ void compact_valid_tokens_u32(
    const unsigned int* __restrict__ valid_mask,
    const unsigned int* __restrict__ entity_types,
    unsigned int* __restrict__ sample_offsets,
    unsigned int* __restrict__ compact_to_orig,
    unsigned int* __restrict__ compact_to_sample,
    unsigned int* __restrict__ compact_types,
    int* __restrict__ ego_compact_idx,
    unsigned int* __restrict__ ego_mask,
    unsigned int* __restrict__ type_offsets,
    unsigned int* __restrict__ type_compact_idx,
    unsigned int* __restrict__ type_orig_idx,
    int B
) {
    __shared__ unsigned int s_cnt[32];
    __shared__ unsigned int s_wty[32][8];
    __shared__ unsigned int s_toff[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..31
    const int lane = tid & 31;   // 0..31
    const bool build_types = (type_offsets != 0);

    unsigned int run_total = 0u;
    unsigned int my_tc[8];
    #pragma unroll
    for (int ty = 0; ty < 8; ++ty) my_tc[ty] = 0u;

    for (int base = 0; base < B; base += 32) {
        int b = base + warp;
        bool in_b = (b < B);
        int orig = b * 32 + lane;
        bool valid = in_b && (valid_mask[orig] != 0u);
        unsigned int ty_v = valid ? (entity_types[orig] & 7u) : 8u;

        unsigned int v_mask = __ballot_sync(0xffffffffu, valid);
        if (lane == 0) s_cnt[warp] = (unsigned int)__popc(v_mask);
        __syncthreads();

        // Warp-parallel inclusive scan of s_cnt[0..31] in every warp (zero extra barrier!).
        unsigned int cv = s_cnt[lane];
        unsigned int scan = cv;
        #pragma unroll
        for (int off_s = 1; off_s < 32; off_s <<= 1) {
            unsigned int n = __shfl_up_sync(0xffffffffu, scan, off_s);
            if (lane >= off_s) scan += n;
        }
        unsigned int excl = scan - cv;
        unsigned int prefix = __shfl_sync(0xffffffffu, excl, warp);
        unsigned int chunk_sum = __shfl_sync(0xffffffffu, scan, 31);
        unsigned int off = run_total + prefix;

        if (in_b) {
            if (lane == 0) {
                sample_offsets[b] = off;
                unsigned int em = v_mask & 1u;
                ego_mask[b] = em;
                ego_compact_idx[b] = em ? (int)off : -1;
            }
            if (valid) {
                unsigned int rank = (unsigned int)__popc(v_mask & ((1u << lane) - 1u));
                unsigned int r = off + rank;
                compact_to_orig[r] = (unsigned int)orig;
                compact_to_sample[r] = (unsigned int)b;
                compact_types[r] = ty_v;
            }
        }
        if (build_types) {
            #pragma unroll
            for (int ty = 0; ty < 8; ++ty) {
                unsigned int bm = __ballot_sync(0xffffffffu, valid && ty_v == (unsigned int)ty);
                if (lane == 0) my_tc[ty] += (unsigned int)__popc(bm);
            }
        }
        run_total += chunk_sum;
        __syncthreads();
    }

    if (tid == 0) {
        sample_offsets[B] = run_total;
    }

    if (!build_types) return;

    if (lane == 0) {
        #pragma unroll
        for (int ty = 0; ty < 8; ++ty) s_wty[warp][ty] = my_tc[ty];
    }
    __syncthreads();

    if (tid == 0) {
        unsigned int acc = 0u;
        for (int ty = 0; ty < 8; ++ty) {
            type_offsets[ty] = acc;
            s_toff[ty] = acc;
            for (int u = 0; u < 32; ++u) acc += s_wty[u][ty];
        }
        type_offsets[8] = acc;
    }
    __syncthreads();

    const int n_valid = (int)run_total;
    for (int base = 0; base < n_valid; base += 1024) {
        int r = base + tid;
        bool ok = (r < n_valid);
        unsigned int ty_r = ok ? compact_types[r] : 8u;
        unsigned int orig_r = ok ? compact_to_orig[r] : 0u;
        unsigned int my_rank = 0u;
        #pragma unroll
        for (int ty = 0; ty < 8; ++ty) {
            unsigned int bm = __ballot_sync(0xffffffffu, ok && ty_r == (unsigned int)ty);
            if (ok && ty_r == (unsigned int)ty) {
                my_rank = (unsigned int)__popc(bm & ((1u << lane) - 1u));
            }
            if (lane == 0) s_wty[warp][ty] = (unsigned int)__popc(bm);
        }
        __syncthreads();
        // Warps 0..7 scan s_wty[0..31][ty] in parallel!
        if (warp < 8) {
            int ty = warp;
            unsigned int c = s_wty[lane][ty];
            unsigned int sc = c;
            #pragma unroll
            for (int off_s = 1; off_s < 32; off_s <<= 1) {
                unsigned int n = __shfl_up_sync(0xffffffffu, sc, off_s);
                if (lane >= off_s) sc += n;
            }
            unsigned int base_t = s_toff[ty];
            s_wty[lane][ty] = base_t + (sc - c);
            if (lane == 31) s_toff[ty] = base_t + sc;
        }
        __syncthreads();
        if (ok) {
            unsigned int pos = s_wty[warp][ty_r] + my_rank;
            type_compact_idx[pos] = (unsigned int)r;
            type_orig_idx[pos] = orig_r;
        }
        __syncthreads();
    }
}

// 19. Fused compact entity encode + per-type RMSNorm + optional prelude[0] pre-attn RMSNorm -> bf16.
//     Zeroes alignment-tail rows [n_valid, rows_pad) in xn1_bf_out.
//     gridDim.x = rows_pad, blockDim.x = 256 (D = 256, in_dim <= 128).
extern "C" __global__ void fused_entity_encode_compact_fwd(
    const float* __restrict__ x_in,
    const unsigned int* __restrict__ compact_to_orig,
    const unsigned int* __restrict__ compact_types,
    const float* __restrict__ w,
    const float* __restrict__ bias,
    const float* __restrict__ type_emb,
    const float* __restrict__ wn_type,
    const float* __restrict__ wn_pre0,
    float* __restrict__ enc_pre_norm_out,
    float* __restrict__ enc_inv_rms_out,
    float* __restrict__ e0_out,
    unsigned short* __restrict__ xn1_bf_out,
    float* __restrict__ pre0_inv_rms_out,
    int n_valid,
    int rows_pad,
    int in_dim,
    float eps
) {
    __shared__ float sx[128];
    __shared__ float ws[2][8];

    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t out_idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        if (xn1_bf_out != 0) xn1_bf_out[out_idx] = 0u;
        return;
    }

    unsigned int orig = compact_to_orig[r];
    int ty = (int)compact_types[r];
    const float* xrow = x_in + (size_t)orig * in_dim;
    if (d < in_dim) sx[d] = xrow[d];
    __syncthreads();

    const float* wrow = w + ((size_t)ty * 256 + d) * in_dim;
    float acc = bias[(size_t)ty * 256 + d] + type_emb[(size_t)ty * 256 + d];
    #pragma unroll 4
    for (int j = 0; j < in_dim; ++j) {
        acc += sx[j] * wrow[j];
    }
    if (enc_pre_norm_out != 0) enc_pre_norm_out[out_idx] = acc;

    float ss1 = block_reduce_sum_256_db(acc * acc, ws[0]);
    float ir1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    if (enc_inv_rms_out != 0 && d == 0) enc_inv_rms_out[r] = ir1;

    float e0 = acc * ir1 * wn_type[(size_t)ty * 256 + d];
    e0_out[out_idx] = e0;

    if (xn1_bf_out != 0) {
        float ss2 = block_reduce_sum_256_db(e0 * e0, ws[1]);
        float ir2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
        if (pre0_inv_rms_out != 0 && d == 0) pre0_inv_rms_out[r] = ir2;
        xn1_bf_out[out_idx] = f32_to_bf16_rn(e0 * ir2 * wn_pre0[d]);
    }
}

// 20. Compact per-type RMSNorm backward dx (D = 256, 1 barrier/row).
extern "C" __global__ void entity_type_rmsnorm_bwd_dx_compact_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const unsigned int* __restrict__ compact_types,
    const float* __restrict__ w_norm,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    int n_valid
) {
    __shared__ float ws[8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= n_valid) return;
    int ty = (int)compact_types[r];
    size_t idx = (size_t)r * 256 + d;
    float ir = inv_rms[r];
    float g = dy[idx] * w_norm[(size_t)ty * 256 + d];
    float xv = x[idx];
    float dot = block_reduce_sum_256_db(g * xv, ws);
    dx[idx] = ir * (g - xv * (dot * ir * ir * (1.0f / 256.0f)));
}

// 21. Bucketed per-type RMSNorm backward dw (accumulates directly into dw_norm).
//     gridDim.x = 8 * 256, blockDim.x = 128.
extern "C" __global__ void entity_type_rmsnorm_bwd_dw_bucketed_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ inv_rms,
    const unsigned int* __restrict__ type_offsets,
    const unsigned int* __restrict__ type_compact_idx,
    float* __restrict__ dw_norm
) {
    int td = blockIdx.x;
    int ty = td >> 8;
    int d = td & 255;
    int start = (int)type_offsets[ty];
    int end = (int)type_offsets[ty + 1];
    if (start >= end) return;
    float acc = 0.0f;
    for (int p = start + threadIdx.x; p < end; p += 128) {
        unsigned int r = type_compact_idx[p];
        size_t idx = (size_t)r * 256 + d;
        acc += dy[idx] * x[idx] * inv_rms[r];
    }
    float tot = block_reduce_sum_128_fast(acc);
    if (threadIdx.x == 0) dw_norm[td] += tot;
}

// 22. Bucketed entity encoder backward wrt W, bias, type_emb (accumulates directly into grad_f32).
//     gridDim.x = 8 * 256, blockDim.x = 128 (in_dim <= 128).
extern "C" __global__ void entity_encode_bwd_params_bucketed_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x_in,
    const unsigned int* __restrict__ type_offsets,
    const unsigned int* __restrict__ type_compact_idx,
    const unsigned int* __restrict__ type_orig_idx,
    float* __restrict__ dw,
    float* __restrict__ dbias,
    float* __restrict__ dtype_emb,
    int in_dim
) {
    __shared__ unsigned int s_orig[128];
    __shared__ float s_dy[128];

    int td = blockIdx.x;
    int ty = td >> 8;
    int d = td & 255;
    int start = (int)type_offsets[ty];
    int end = (int)type_offsets[ty + 1];
    if (start >= end) return;

    int tid = threadIdx.x;
    bool active_j = (tid < in_dim);
    float b_acc = 0.0f;
    float dw_acc = 0.0f;

    for (int base = start; base < end; base += 128) {
        int cnt = end - base;
        if (cnt > 128) cnt = 128;
        if (tid < cnt) {
            unsigned int r = type_compact_idx[base + tid];
            float dv = dy[(size_t)r * 256 + d];
            s_dy[tid] = dv;
            s_orig[tid] = type_orig_idx[base + tid];
            b_acc += dv;
        }
        __syncthreads();
        if (active_j) {
            #pragma unroll 4
            for (int m = 0; m < cnt; ++m) {
                dw_acc += s_dy[m] * x_in[(size_t)s_orig[m] * in_dim + tid];
            }
        }
        __syncthreads();
    }

    if (active_j) {
        dw[(size_t)td * in_dim + tid] += dw_acc;
    }
    float b_tot = block_reduce_sum_128_fast(b_acc);
    if (tid == 0) {
        dbias[td] += b_tot;
        dtype_emb[td] += b_tot;
    }
}

// 23. Ragged CfC pool + concat and backward (handles ego_compact_idx[b] == -1 and len == 0).
extern "C" __global__ void pool_concat_cfc_in_ragged_f32(
    const float* __restrict__ h_pre,
    const unsigned int* __restrict__ sample_offsets,
    const int* __restrict__ ego_compact_idx,
    const float* __restrict__ z_prev,
    float* __restrict__ uz_out,
    int B
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B) return;
    int r0 = (int)sample_offsets[b];
    int r1 = (int)sample_offsets[b + 1];
    int cnt = r1 - r0;
    float sum = 0.0f;
    for (int r = r0; r < r1; ++r) {
        sum += h_pre[(size_t)r * 256 + d];
    }
    int ego_i = ego_compact_idx[b];
    float ego = (ego_i >= 0) ? h_pre[(size_t)ego_i * 256 + d] : 0.0f;
    float inv_c = (cnt > 0) ? (1.0f / (float)cnt) : 0.0f;
    uz_out[(size_t)b * 512 + d] = 0.5f * ego + 0.5f * sum * inv_c;
    uz_out[(size_t)b * 512 + 256 + d] = z_prev[(size_t)b * 256 + d];
}

extern "C" __global__ void pool_concat_cfc_in_bwd_ragged_f32(
    const float* __restrict__ duz,
    const unsigned int* __restrict__ sample_offsets,
    const int* __restrict__ ego_compact_idx,
    float* __restrict__ dh_pre,
    float* __restrict__ dz_prev,
    int B
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B) return;
    float du = duz[(size_t)b * 512 + d];
    dz_prev[(size_t)b * 256 + d] = duz[(size_t)b * 512 + 256 + d];
    int r0 = (int)sample_offsets[b];
    int r1 = (int)sample_offsets[b + 1];
    int cnt = r1 - r0;
    if (cnt <= 0) return;
    int ego_i = ego_compact_idx[b];
    float scale_mean = 0.5f / (float)cnt;
    for (int r = r0; r < r1; ++r) {
        float add = du * scale_mean;
        if (r == ego_i) add += 0.5f * du;
        dh_pre[(size_t)r * 256 + d] += add;
    }
}

// 24. Compact broadcast z_proj add & ragged backward (also folds dh_pre_acc += dh!).
extern "C" __global__ void broadcast_add_compact_f32(
    const float* __restrict__ h_pre,
    const float* __restrict__ z_proj,
    const unsigned int* __restrict__ compact_to_sample,
    float* __restrict__ h_out,
    int n_valid
) {
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= n_valid) return;
    unsigned int b = compact_to_sample[r];
    size_t idx = (size_t)r * 256 + d;
    h_out[idx] = h_pre[idx] + z_proj[(size_t)b * 256 + d];
}

extern "C" __global__ void broadcast_add_bwd_dz_ragged_f32(
    const float* __restrict__ dh,
    const unsigned int* __restrict__ sample_offsets,
    float* __restrict__ dz_proj,
    float* __restrict__ dh_pre_acc,
    int B
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B) return;
    int r0 = (int)sample_offsets[b];
    int r1 = (int)sample_offsets[b + 1];
    float sum = 0.0f;
    for (int r = r0; r < r1; ++r) {
        size_t idx = (size_t)r * 256 + d;
        float v = dh[idx];
        sum += v;
        if (dh_pre_acc != 0) dh_pre_acc[idx] += v;
    }
    dz_proj[(size_t)b * 256 + d] = sum;
}

// 25. Compact ego token gather / scatter-add / concat helpers (D = 256).
extern "C" __global__ void gather_ego_compact_f32_bf16(
    const float* __restrict__ x_compact,
    const unsigned short* __restrict__ xn1_compact_bf,
    const int* __restrict__ ego_compact_idx,
    float* __restrict__ x_ego_out,
    unsigned short* __restrict__ xn1_ego_bf_out,
    int B
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B) return;
    int r = ego_compact_idx[b];
    size_t dst = (size_t)b * 256 + d;
    if (r >= 0) {
        size_t src = (size_t)r * 256 + d;
        x_ego_out[dst] = x_compact[src];
        xn1_ego_bf_out[dst] = xn1_compact_bf[src];
    } else {
        x_ego_out[dst] = 0.0f;
        xn1_ego_bf_out[dst] = 0u;
    }
}

extern "C" __global__ void scatter_add_ego_compact_f32(
    const float* __restrict__ dx_ego,
    const int* __restrict__ ego_compact_idx,
    float* __restrict__ dx_compact,
    int B
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B) return;
    int r = ego_compact_idx[b];
    if (r >= 0) {
        dx_compact[(size_t)r * 256 + d] += dx_ego[(size_t)b * 256 + d];
    }
}

extern "C" __global__ void extract_ego_concat_compact_f32(
    const float* __restrict__ h_compact,
    const int* __restrict__ ego_compact_idx,
    const float* __restrict__ z_t,
    float* __restrict__ h_ego,
    int B
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B) return;
    int r = (h_compact != 0) ? ego_compact_idx[b] : -1;
    h_ego[(size_t)b * 512 + d] = (r >= 0) ? h_compact[(size_t)r * 256 + d] : 0.0f;
    h_ego[(size_t)b * 512 + 256 + d] = z_t[(size_t)b * 256 + d];
}

extern "C" __global__ void extract_ego_concat_compact_bwd_f32(
    const float* __restrict__ dh_ego,
    const int* __restrict__ ego_compact_idx,
    float* __restrict__ dh_compact,
    float* __restrict__ dz_t,
    int B
) {
    int b = blockIdx.x;
    int d = threadIdx.x;
    if (b >= B) return;
    int r = (dh_compact != 0) ? ego_compact_idx[b] : -1;
    if (r >= 0) {
        dh_compact[(size_t)r * 256 + d] += dh_ego[(size_t)b * 512 + d];
    }
    dz_t[(size_t)b * 256 + d] += dh_ego[(size_t)b * 512 + 256 + d];
}

// 26. Exact FP32-merged LoRA training kernels (W_eff = bf16(W_base + B @ A)).
//     Single launch covers Q(256), K(128), V(128), O(256) => gridDim.x = 768, blockDim.x = 256.
extern "C" __global__ void lora_merge_layer_to_bf16(
    const float* __restrict__ w_q, const float* __restrict__ q_a, const float* __restrict__ q_b,
    const float* __restrict__ w_k, const float* __restrict__ k_a, const float* __restrict__ k_b,
    const float* __restrict__ w_v, const float* __restrict__ v_a, const float* __restrict__ v_b,
    const float* __restrict__ w_o, const float* __restrict__ o_a, const float* __restrict__ o_b,
    unsigned short* __restrict__ out_qkvo_bf16,
    int rank
) {
    __shared__ float sb[64];
    int bid = blockIdx.x;
    int d = threadIdx.x;
    const float* wb;
    const float* wa;
    const float* w_b;
    int row;
    if (bid < 256) {
        wb = w_q; wa = q_a; w_b = q_b; row = bid;
    } else if (bid < 384) {
        wb = w_k; wa = k_a; w_b = k_b; row = bid - 256;
    } else if (bid < 512) {
        wb = w_v; wa = v_a; w_b = v_b; row = bid - 384;
    } else if (bid < 768) {
        wb = w_o; wa = o_a; w_b = o_b; row = bid - 512;
    } else {
        return;
    }
    if (d < rank) sb[d] = w_b[(size_t)row * rank + d];
    __syncthreads();
    float acc = wb[(size_t)row * 256 + d];
    #pragma unroll 8
    for (int r = 0; r < rank; ++r) {
        acc += sb[r] * wa[(size_t)r * 256 + d];
    }
    out_qkvo_bf16[(size_t)bid * 256 + d] = f32_to_bf16_rn(acc);
}

// Single-launch exact deterministic chain-rule fold for LoRA:
//   dW_base += dW_eff, dB += dW_eff @ A^T, dA += B^T @ dW_eff.
//   gridDim.x = (out_d + 7) / 8 + rank, blockDim.x = 256 (8 warps).
//   First (out_d/8) blocks: 1 warp per output row -> ZERO __syncthreads()!
//   Last `rank` blocks: 1 block per rank row of dA.
extern "C" __global__ void lora_fold_dw_db_f32(
    const float* __restrict__ dw_eff,
    const float* __restrict__ a_f32,
    const float* __restrict__ b_f32,
    float* __restrict__ dw_base,
    float* __restrict__ da_f32,
    float* __restrict__ db_f32,
    int out_d,
    int rank
) {
    int n_db_blocks = (out_d + 7) >> 3;
    int bid = blockIdx.x;
    if (bid < n_db_blocks) {
        int warp = threadIdx.x >> 5;
        int lane = threadIdx.x & 31;
        int o = bid * 8 + warp;
        if (o >= out_d) return;
        float g[8];
        size_t row = (size_t)o * 256;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int c = lane + k * 32;
            float gv = dw_eff[row + c];
            g[k] = gv;
            dw_base[row + c] += gv;
        }
        for (int r = 0; r < rank; ++r) {
            const float* ar = a_f32 + (size_t)r * 256;
            float acc = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                acc += g[k] * ar[lane + k * 32];
            }
            float tot = warp_reduce_sum_f32(acc);
            if (lane == 0) db_f32[(size_t)o * rank + r] += tot;
        }
    } else {
        __shared__ float sb[256];
        int r = bid - n_db_blocks;
        int d = threadIdx.x;
        if (r >= rank) return;
        if (d < out_d) sb[d] = b_f32[(size_t)d * rank + r];
        __syncthreads();
        float acc = 0.0f;
        #pragma unroll 8
        for (int o = 0; o < out_d; ++o) {
            acc += sb[o] * dw_eff[(size_t)o * 256 + d];
        }
        da_f32[(size_t)r * 256 + d] += acc;
    }
}

// 27. Compact fused forward norm+residual kernels (STRICT FP32 residual stream, FP32 or BF16 raw branch).
//     Zeroes alignment-tail rows [n_valid, rows_pad) of next_bf.
extern "C" __global__ void fused_post_to_next_in_compact_f32(
    const float* __restrict__ x_resid,
    const float* __restrict__ raw_out,
    const float* __restrict__ wn1,
    const float* __restrict__ wn2,
    float* __restrict__ h_out,
    unsigned short* __restrict__ next_bf,
    float* __restrict__ ir1_out,
    float* __restrict__ ir2_out,
    int n_valid,
    int rows_pad,
    float resid_scale,
    float eps
) {
    __shared__ float ws[2][8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        next_bf[idx] = 0u;
        return;
    }
    float q = raw_out[idx];
    float ss1 = block_reduce_sum_256_db(q * q, ws[0]);
    float ir1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    float hm = x_resid[idx] + resid_scale * (q * ir1 * wn1[d]);
    h_out[idx] = hm;
    float ss2 = block_reduce_sum_256_db(hm * hm, ws[1]);
    float ir2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
    if (d == 0) {
        if (ir1_out != 0) ir1_out[r] = ir1;
        if (ir2_out != 0) ir2_out[r] = ir2;
    }
    next_bf[idx] = f32_to_bf16_rn(hm * ir2 * wn2[d]);
}

extern "C" __global__ void fused_post_to_next_in_compact_bf16_raw(
    const float* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_out_bf,
    const float* __restrict__ wn1,
    const float* __restrict__ wn2,
    float* __restrict__ h_out,
    unsigned short* __restrict__ next_bf,
    float* __restrict__ ir1_out,
    float* __restrict__ ir2_out,
    int n_valid,
    int rows_pad,
    float resid_scale,
    float eps
) {
    __shared__ float ws[2][8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        next_bf[idx] = 0u;
        return;
    }
    float q = bf16_to_f32_rn(raw_out_bf[idx]);
    float ss1 = block_reduce_sum_256_db(q * q, ws[0]);
    float ir1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    float hm = x_resid[idx] + resid_scale * (q * ir1 * wn1[d]);
    h_out[idx] = hm;
    float ss2 = block_reduce_sum_256_db(hm * hm, ws[1]);
    float ir2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
    if (d == 0) {
        if (ir1_out != 0) ir1_out[r] = ir1;
        if (ir2_out != 0) ir2_out[r] = ir2;
    }
    next_bf[idx] = f32_to_bf16_rn(hm * ir2 * wn2[d]);
}

extern "C" __global__ void fused_rmsnorm_resid_compact_f32(
    const float* __restrict__ x_resid,
    const float* __restrict__ raw_out,
    const float* __restrict__ wn,
    float* __restrict__ h_out,
    float* __restrict__ ir_out,
    int n_valid,
    float resid_scale,
    float eps
) {
    __shared__ float ws[8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= n_valid) return;
    size_t idx = (size_t)r * 256 + d;
    float v = raw_out[idx];
    float ss = block_reduce_sum_256_db(v * v, ws);
    float ir = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (ir_out != 0 && d == 0) ir_out[r] = ir;
    h_out[idx] = x_resid[idx] + resid_scale * (v * ir * wn[d]);
}

extern "C" __global__ void fused_rmsnorm_resid_compact_bf16_raw(
    const float* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_out_bf,
    const float* __restrict__ wn,
    float* __restrict__ h_out,
    float* __restrict__ ir_out,
    int n_valid,
    float resid_scale,
    float eps
) {
    __shared__ float ws[8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= n_valid) return;
    size_t idx = (size_t)r * 256 + d;
    float v = bf16_to_f32_rn(raw_out_bf[idx]);
    float ss = block_reduce_sum_256_db(v * v, ws);
    float ir = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (ir_out != 0 && d == 0) ir_out[r] = ir;
    h_out[idx] = x_resid[idx] + resid_scale * (v * ir * wn[d]);
}

extern "C" __global__ void fused_rmsnorm_to_bf16_compact(
    const float* __restrict__ x,
    const float* __restrict__ w,
    unsigned short* __restrict__ y_bf,
    float* __restrict__ ir_out,
    int n_valid,
    int rows_pad,
    float eps
) {
    __shared__ float ws[8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        y_bf[idx] = 0u;
        return;
    }
    float v = x[idx];
    float ss = block_reduce_sum_256_db(v * v, ws);
    float ir = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (ir_out != 0 && d == 0) ir_out[r] = ir;
    y_bf[idx] = f32_to_bf16_rn(v * ir * w[d]);
}

// 28. Fused Inkling read gate (no m_prev buffer!) + block0 pre-attn RMSNorm -> xn1_bf.
//     has_m_prev == 0 at k == 0 (m_prev == 0); has_m_prev == 1 at k >= 1 (m_prev == h_before).
extern "C" __global__ void fused_inkling_to_norm_bf16_compact(
    const float* __restrict__ h_before,
    const float* __restrict__ h_pre,
    const float* __restrict__ g1,
    const float* __restrict__ g2,
    const float* __restrict__ wn_attn_in,
    float* __restrict__ x_in_out,
    unsigned short* __restrict__ xn1_bf_out,
    float* __restrict__ inv_rms_out,
    int n_valid,
    int rows_pad,
    int has_m_prev,
    float eps
) {
    __shared__ float ws[8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        xn1_bf_out[idx] = 0u;
        return;
    }
    float hb = h_before[idx];
    float hp = h_pre[idx];
    float hi = hb + g1[d] * hp;
    if (has_m_prev) hi += g2[d] * hb;
    x_in_out[idx] = hi;
    float ss = block_reduce_sum_256_db(hi * hi, ws);
    float ir = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (inv_rms_out != 0 && d == 0) inv_rms_out[r] = ir;
    xn1_bf_out[idx] = f32_to_bf16_rn(hi * ir * wn_attn_in[d]);
}

// 29. Fused GLM write gate + glm_b bias + optional coda pre-attn RMSNorm -> next_bf.
extern "C" __global__ void fused_glm_write_bias_compact_fwd(
    const float* __restrict__ h_before,
    const float* __restrict__ h_raw,
    const float* __restrict__ gate_logit_raw,
    const float* __restrict__ glm_b,
    const float* __restrict__ wn_next,
    float* __restrict__ h_out,
    unsigned short* __restrict__ next_bf,
    float* __restrict__ next_ir_out,
    int n_valid,
    int rows_pad,
    float logit_bias,
    float eps
) {
    __shared__ float ws[8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        if (next_bf != 0) next_bf[idx] = 0u;
        return;
    }
    float beta = sigmoid_stable(gate_logit_raw[idx] + glm_b[d] + logit_bias);
    float hp = h_before[idx];
    float hr = h_raw[idx];
    float ho = hp + beta * (hr - hp);
    h_out[idx] = ho;
    if (next_bf != 0) {
        float ss = block_reduce_sum_256_db(ho * ho, ws);
        float ir = rsqrtf(ss * (1.0f / 256.0f) + eps);
        if (next_ir_out != 0 && d == 0) next_ir_out[r] = ir;
        next_bf[idx] = f32_to_bf16_rn(ho * ir * wn_next[d]);
    }
}

extern "C" __global__ void fused_glm_write_bias_compact_bf16_fwd(
    const float* __restrict__ h_before,
    const float* __restrict__ h_raw,
    const unsigned short* __restrict__ gate_logit_raw_bf,
    const float* __restrict__ glm_b,
    const float* __restrict__ wn_next,
    float* __restrict__ h_out,
    unsigned short* __restrict__ next_bf,
    float* __restrict__ next_ir_out,
    int n_valid,
    int rows_pad,
    float logit_bias,
    float eps
) {
    __shared__ float ws[8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        if (next_bf != 0) next_bf[idx] = 0u;
        return;
    }
    float beta = sigmoid_stable(bf16_to_f32_rn(gate_logit_raw_bf[idx]) + glm_b[d] + logit_bias);
    float hp = h_before[idx];
    float hr = h_raw[idx];
    float ho = hp + beta * (hr - hp);
    h_out[idx] = ho;
    if (next_bf != 0) {
        float ss = block_reduce_sum_256_db(ho * ho, ws);
        float ir = rsqrtf(ss * (1.0f / 256.0f) + eps);
        if (next_ir_out != 0 && d == 0) next_ir_out[r] = ir;
        next_bf[idx] = f32_to_bf16_rn(ho * ir * wn_next[d]);
    }
}

// 30. Fast single-barrier-per-row RMSNorm backward kernels (D = 256, multi-row per block).
//     Outputs dx directly in BF16 (with built-in dy_scale and tail zeroing [n_valid, rows_pad)).
extern "C" __global__ void rmsnorm_bwd_256_to_bf16_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    unsigned short* __restrict__ dx_bf,
    float* __restrict__ dw_partials,
    int n_valid,
    int rows_pad,
    int rpb,
    float dy_scale
) {
    __shared__ float ws[2][8];
    int d = threadIdx.x;
    float wd = w[d];
    float dw_acc = 0.0f;
    int r0 = blockIdx.x * rpb;
    int r_end = r0 + rpb;
    if (r_end > rows_pad) r_end = rows_pad;

    for (int r = r0; r < r_end; ++r) {
        size_t idx = (size_t)r * 256 + d;
        if (r >= n_valid) {
            dx_bf[idx] = 0u;
            continue;
        }
        float ir = inv_rms[r];
        if (ir == 0.0f) {
            dx_bf[idx] = 0u;
            continue;
        }
        float g = dy[idx] * dy_scale;
        float xv = x[idx];
        dw_acc += g * xv * ir;
        float gw = g * wd;
        float dot = block_reduce_sum_256_db(gw * xv, ws[(r - r0) & 1]);
        float dx_v = ir * (gw - xv * (dot * ir * ir * (1.0f / 256.0f)));
        dx_bf[idx] = f32_to_bf16_rn(dx_v);
    }
    if (r0 < n_valid) {
        dw_partials[(size_t)blockIdx.x * 256 + d] = dw_acc;
    }
}

extern "C" __global__ void rmsnorm_bwd_256_to_bf16_bf16_x(
    const float* __restrict__ dy,
    const unsigned short* __restrict__ x_bf,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    unsigned short* __restrict__ dx_bf,
    float* __restrict__ dw_partials,
    int n_valid,
    int rows_pad,
    int rpb,
    float dy_scale
) {
    __shared__ float ws[2][8];
    int d = threadIdx.x;
    float wd = w[d];
    float dw_acc = 0.0f;
    int r0 = blockIdx.x * rpb;
    int r_end = r0 + rpb;
    if (r_end > rows_pad) r_end = rows_pad;

    for (int r = r0; r < r_end; ++r) {
        size_t idx = (size_t)r * 256 + d;
        if (r >= n_valid) {
            dx_bf[idx] = 0u;
            continue;
        }
        float ir = inv_rms[r];
        if (ir == 0.0f) {
            dx_bf[idx] = 0u;
            continue;
        }
        float g = dy[idx] * dy_scale;
        float xv = bf16_to_f32_rn(x_bf[idx]);
        dw_acc += g * xv * ir;
        float gw = g * wd;
        float dot = block_reduce_sum_256_db(gw * xv, ws[(r - r0) & 1]);
        float dx_v = ir * (gw - xv * (dot * ir * ir * (1.0f / 256.0f)));
        dx_bf[idx] = f32_to_bf16_rn(dx_v);
    }
    if (r0 < n_valid) {
        dw_partials[(size_t)blockIdx.x * 256 + d] = dw_acc;
    }
}

// Fast RMSNorm backward + optional residual add -> FP32 (D = 256).
// If optional mask != 0 and mask[r] == 0, outputs 0.0f and contributes 0 to dw.
extern "C" __global__ void rmsnorm_bwd_256_add_resid_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    const float* __restrict__ resid,
    const unsigned int* __restrict__ mask,
    float* __restrict__ out,
    float* __restrict__ dw_partials,
    int n_valid,
    int rpb
) {
    __shared__ float ws[2][8];
    int d = threadIdx.x;
    float wd = w[d];
    float dw_acc = 0.0f;
    int r0 = blockIdx.x * rpb;
    int r_end = r0 + rpb;
    if (r_end > n_valid) r_end = n_valid;

    for (int r = r0; r < r_end; ++r) {
        size_t idx = (size_t)r * 256 + d;
        if (mask != 0 && mask[r] == 0u) {
            out[idx] = 0.0f;
            continue;
        }
        float ir = inv_rms[r];
        float base_r = (resid != 0) ? resid[idx] : 0.0f;
        if (ir == 0.0f) {
            out[idx] = base_r;
            continue;
        }
        float g = dy[idx];
        float xv = x[idx];
        dw_acc += g * xv * ir;
        float gw = g * wd;
        float dot = block_reduce_sum_256_db(gw * xv, ws[(r - r0) & 1]);
        float dx_v = ir * (gw - xv * (dot * ir * ir * (1.0f / 256.0f)));
        out[idx] = base_r + dx_v;
    }
    dw_partials[(size_t)blockIdx.x * 256 + d] = dw_acc;
}

// Fast coda pre-attn RMSNorm backward + ego-row residual add -> FP32 (D = 256).
extern "C" __global__ void rmsnorm_bwd_256_add_ego_resid_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    const float* __restrict__ ego_resid,
    const unsigned int* __restrict__ compact_to_sample,
    const int* __restrict__ ego_compact_idx,
    float* __restrict__ out,
    float* __restrict__ dw_partials,
    int n_valid,
    int rpb
) {
    __shared__ float ws[2][8];
    int d = threadIdx.x;
    float wd = w[d];
    float dw_acc = 0.0f;
    int r0 = blockIdx.x * rpb;
    int r_end = r0 + rpb;
    if (r_end > n_valid) r_end = n_valid;

    for (int r = r0; r < r_end; ++r) {
        size_t idx = (size_t)r * 256 + d;
        unsigned int bs = compact_to_sample[r];
        float add = (r == ego_compact_idx[bs]) ? ego_resid[(size_t)bs * 256 + d] : 0.0f;
        float ir = inv_rms[r];
        if (ir == 0.0f) {
            out[idx] = add;
            continue;
        }
        float g = dy[idx];
        float xv = x[idx];
        dw_acc += g * xv * ir;
        float gw = g * wd;
        float dot = block_reduce_sum_256_db(gw * xv, ws[(r - r0) & 1]);
        float dx_v = ir * (gw - xv * (dot * ir * ir * (1.0f / 256.0f)));
        out[idx] = dx_v + add;
    }
    dw_partials[(size_t)blockIdx.x * 256 + d] = dw_acc;
}

// 31. Fused GLM write-gate + bias backward -> dgate_bf (with tail zeroing) + dgb_partials.
extern "C" __global__ void fused_glm_write_bias_bwd_256_to_bf16(
    const float* __restrict__ dh_out,
    const float* __restrict__ h_before,
    const float* __restrict__ h_raw,
    const float* __restrict__ gate_logit_raw,
    const float* __restrict__ glm_b,
    float* __restrict__ dh_before,
    float* __restrict__ dh_raw,
    unsigned short* __restrict__ dgate_bf,
    float* __restrict__ dgb_partials,
    int n_valid,
    int rows_pad,
    int rpb,
    float logit_bias
) {
    int d = threadIdx.x;
    float gb = glm_b[d] + logit_bias;
    float dgb_acc = 0.0f;
    int r0 = blockIdx.x * rpb;
    int r_end = r0 + rpb;
    if (r_end > rows_pad) r_end = rows_pad;

    for (int r = r0; r < r_end; ++r) {
        size_t idx = (size_t)r * 256 + d;
        if (r >= n_valid) {
            dgate_bf[idx] = 0u;
            continue;
        }
        float g = dh_out[idx];
        float hp = h_before[idx];
        float hr = h_raw[idx];
        float beta = sigmoid_stable(gate_logit_raw[idx] + gb);
        float omb = 1.0f - beta;
        dh_before[idx] = g * omb;
        dh_raw[idx] = g * beta;
        float dg = g * (hr - hp) * beta * omb;
        dgb_acc += dg;
        dgate_bf[idx] = f32_to_bf16_rn(dg);
    }
    if (r0 < n_valid) {
        dgb_partials[(size_t)blockIdx.x * 256 + d] = dgb_acc;
    }
}

extern "C" __global__ void fused_glm_write_bias_bwd_256_bf16_to_bf16(
    const float* __restrict__ dh_out,
    const float* __restrict__ h_before,
    const float* __restrict__ h_raw,
    const unsigned short* __restrict__ gate_logit_raw_bf,
    const float* __restrict__ glm_b,
    float* __restrict__ dh_before,
    float* __restrict__ dh_raw,
    unsigned short* __restrict__ dgate_bf,
    float* __restrict__ dgb_partials,
    int n_valid,
    int rows_pad,
    int rpb,
    float logit_bias
) {
    int d = threadIdx.x;
    float gb = glm_b[d] + logit_bias;
    float dgb_acc = 0.0f;
    int r0 = blockIdx.x * rpb;
    int r_end = r0 + rpb;
    if (r_end > rows_pad) r_end = rows_pad;

    for (int r = r0; r < r_end; ++r) {
        size_t idx = (size_t)r * 256 + d;
        if (r >= n_valid) {
            dgate_bf[idx] = 0u;
            continue;
        }
        float g = dh_out[idx];
        float hp = h_before[idx];
        float hr = h_raw[idx];
        float beta = sigmoid_stable(bf16_to_f32_rn(gate_logit_raw_bf[idx]) + gb);
        float omb = 1.0f - beta;
        dh_before[idx] = g * omb;
        dh_raw[idx] = g * beta;
        float dg = g * (hr - hp) * beta * omb;
        dgb_acc += dg;
        dgate_bf[idx] = f32_to_bf16_rn(dg);
    }
    if (r0 < n_valid) {
        dgb_partials[(size_t)blockIdx.x * 256 + d] = dgb_acc;
    }
}

// 32. Fused Inkling read-gate backward (zero dm_curr/dm_next buffers, direct dh_pre_acc!).
//     When has_m_prev != 0 (k >= 1), m_prev == h_before so:
//       dh_out[idx] = dh_from_glm[idx] + dh_in[idx] * (1.0f + g2[d])
//       dg2_partials += dh_in[idx] * h_before[idx]
//     When has_m_prev == 0 (k == 0), m_prev == 0 so:
//       dh_out[idx] = dh_from_glm[idx] + dh_in[idx]
extern "C" __global__ void fused_inkling_bwd_256(
    const float* __restrict__ dh_in,
    const float* __restrict__ dh_from_glm,
    const float* __restrict__ h_pre,
    const float* __restrict__ h_before,
    const float* __restrict__ g1,
    const float* __restrict__ g2,
    float* __restrict__ dh_out,
    float* __restrict__ dh_pre_acc,
    float* __restrict__ dg1_partials,
    float* __restrict__ dg2_partials,
    int n_valid,
    int rpb,
    int has_m_prev,
    int overwrite_dh_pre
) {
    int d = threadIdx.x;
    float g1d = g1[d];
    float scale_h = has_m_prev ? (1.0f + g2[d]) : 1.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    int r0 = blockIdx.x * rpb;
    int r_end = r0 + rpb;
    if (r_end > n_valid) r_end = n_valid;

    for (int r = r0; r < r_end; ++r) {
        size_t idx = (size_t)r * 256 + d;
        float gi = dh_in[idx];
        dh_out[idx] = dh_from_glm[idx] + gi * scale_h;
        float dp = gi * g1d;
        if (overwrite_dh_pre) {
            dh_pre_acc[idx] = dp;
        } else {
            dh_pre_acc[idx] += dp;
        }
        acc1 += gi * h_pre[idx];
        if (has_m_prev) {
            acc2 += gi * h_before[idx];
        }
    }
    dg1_partials[(size_t)blockIdx.x * 256 + d] = acc1;
    if (has_m_prev && dg2_partials != 0) {
        dg2_partials[(size_t)blockIdx.x * 256 + d] = acc2;
    }
}

// 33. Masked ego post-attn->ffn-in & post-ffn->resid for BF16 raw branch (coda [B, 256]).
extern "C" __global__ void fused_attn_post_to_ffn_in_train_bf16_raw(
    const float* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_attn_o_bf,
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
    __shared__ float ws[2][8];
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= rows) return;
    size_t idx = (size_t)row * 256 + d;
    if (valid_mask[row] == 0u) {
        h_mid_out[idx] = 0.0f;
        ffn_in_bf16[idx] = 0u;
        if (d == 0) {
            if (inv_rms1_out != 0) inv_rms1_out[row] = 0.0f;
            if (inv_rms2_out != 0) inv_rms2_out[row] = 0.0f;
        }
        return;
    }
    float q = bf16_to_f32_rn(raw_attn_o_bf[idx]);
    float ss1 = block_reduce_sum_256_db(q * q, ws[0]);
    float ir1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    float hm = x_resid[idx] + resid_scale * (q * ir1 * wn_post[d]);
    h_mid_out[idx] = hm;
    float ss2 = block_reduce_sum_256_db(hm * hm, ws[1]);
    float ir2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
    if (d == 0) {
        if (inv_rms1_out != 0) inv_rms1_out[row] = ir1;
        if (inv_rms2_out != 0) inv_rms2_out[row] = ir2;
    }
    ffn_in_bf16[idx] = f32_to_bf16_rn(hm * ir2 * wn_ffn_in[d]);
}

extern "C" __global__ void fused_rmsnorm_resid_mask_train_bf16_raw(
    const float* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_out_bf,
    const float* __restrict__ wn_post,
    const unsigned int* __restrict__ valid_mask,
    float* __restrict__ h_out,
    float* __restrict__ inv_rms_out,
    int rows,
    float resid_scale,
    float eps
) {
    __shared__ float ws[8];
    int row = blockIdx.x;
    int d = threadIdx.x;
    if (row >= rows) return;
    size_t idx = (size_t)row * 256 + d;
    if (valid_mask[row] == 0u) {
        h_out[idx] = 0.0f;
        if (inv_rms_out != 0 && d == 0) inv_rms_out[row] = 0.0f;
        return;
    }
    float v = bf16_to_f32_rn(raw_out_bf[idx]);
    float ss = block_reduce_sum_256_db(v * v, ws);
    float ir = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (inv_rms_out != 0 && d == 0) inv_rms_out[row] = ir;
    h_out[idx] = x_resid[idx] + resid_scale * (v * ir * wn_post[d]);
}

// =========================================================================
// SM 8.6 Full-Rate FP16-Accum (51.2 TFLOPS) FFN Kernels + Zero-Sync Pow2 Scale
// Keeps attention in BF16 and ALL residual streams strictly FP32.
// =========================================================================

__device__ __forceinline__ float fmax_nan_f32(float a, float b) {
    return (isnan(a) || isnan(b)) ? (a + b) : fmaxf(a, b);
}

__device__ __forceinline__ unsigned short f32_to_f16_rn_sat(float f) {
    if (isnan(f)) return 0x7E00u;
    f = fminf(fmaxf(f, -65504.0f), 65504.0f);
    unsigned short res;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(res) : "f"(f));
    return res;
}

__device__ __forceinline__ unsigned int pack_f16x2_sat(float lo, float hi) {
    bool lo_nan = isnan(lo);
    bool hi_nan = isnan(hi);
    float clo = lo_nan ? 0.0f : fminf(fmaxf(lo, -65504.0f), 65504.0f);
    float chi = hi_nan ? 0.0f : fminf(fmaxf(hi, -65504.0f), 65504.0f);
    unsigned int res;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(res) : "f"(clo), "f"(chi));
    if (lo_nan) res = (res & 0xffff0000u) | 0x7E00u;
    if (hi_nan) res = (res & 0x0000ffffu) | (0x7E00u << 16);
    return res;
}

__device__ __forceinline__ float f16_to_f32_rn(unsigned short h) {
    float res;
    asm("cvt.f32.f16 %0, %1;" : "=f"(res) : "h"(h));
    return res;
}

__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    v = fmax_nan_f32(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmax_nan_f32(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmax_nan_f32(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmax_nan_f32(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmax_nan_f32(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// 34. Vectorized FP32 -> saturated IEEE FP16 (4 elements/thread when aligned, NaN-preserving).
extern "C" __global__ void f32_to_f16_sat_vec(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int n
) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= n) return;
    if (base + 3 < n && (((size_t)src & 15u) == 0u) && (((size_t)dst & 7u) == 0u)) {
        float4 v = *(const float4*)(src + base);
        uint2 out;
        out.x = pack_f16x2_sat(v.x, v.y);
        out.y = pack_f16x2_sat(v.z, v.w);
        *(uint2*)(dst + base) = out;
    } else {
        for (int k = 0; k < 4 && base + k < n; ++k) {
            dst[base + k] = f32_to_f16_rn_sat(src[base + k]);
        }
    }
}

// 35. Zero-sync GPU exact power-of-two dynamic gradient scale from dy[0..n] (NaN-propagating).
//     Stage 1: grid = n_blocks (<= 128), block = 256 -> block_max[n_blocks].
extern "C" __global__ void max_abs_f32_stage1(
    const float* __restrict__ x,
    float* __restrict__ block_max,
    int n
) {
    __shared__ float ws[8];
    int tid = threadIdx.x;
    int stride = gridDim.x * 256;
    float mx = 0.0f;
    int n4 = n >> 2;
    if ((((size_t)x & 15u) == 0u)) {
        const float4* x4 = (const float4*)x;
        for (int i = blockIdx.x * 256 + tid; i < n4; i += stride) {
            float4 v = x4[i];
            float m01 = fmax_nan_f32(fabsf(v.x), fabsf(v.y));
            float m23 = fmax_nan_f32(fabsf(v.z), fabsf(v.w));
            mx = fmax_nan_f32(mx, fmax_nan_f32(m01, m23));
        }
        int tail = (n4 << 2) + blockIdx.x * 256 + tid;
        if (tail < n) mx = fmax_nan_f32(mx, fabsf(x[tail]));
    } else {
        for (int i = blockIdx.x * 256 + tid; i < n; i += stride) {
            mx = fmax_nan_f32(mx, fabsf(x[i]));
        }
    }
    mx = warp_reduce_max_f32(mx);
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) ws[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float bm = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) bm = fmax_nan_f32(bm, ws[w]);
        block_max[blockIdx.x] = bm;
    }
}

//     Stage 2: grid = 1, block = 128 -> writes scale_pair[0] = s (2^e), scale_pair[1] = 1/s (2^-e)
//     so that (max_abs * dy_scale) * inv_s lies in [0.125, 0.25) with exact exponent scaling.
//     Any non-finite (NaN/Inf) block_max propagates directly into scale_pair to trip nonfinite_flag.
extern "C" __global__ void pow2_scale_stage2(
    const float* __restrict__ block_max,
    float* __restrict__ scale_pair,
    int n_blocks,
    float dy_scale
) {
    __shared__ float ws[4];
    int tid = threadIdx.x;
    float mx = 0.0f;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        mx = fmax_nan_f32(mx, block_max[i]);
    }
    mx = warp_reduce_max_f32(mx);
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) ws[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m01 = fmax_nan_f32(ws[0], ws[1]);
        float m23 = fmax_nan_f32(ws[2], ws[3]);
        float gmx = fmax_nan_f32(m01, m23) * fabsf(dy_scale);
        if (!isfinite(gmx)) {
            scale_pair[0] = gmx;
            scale_pair[1] = gmx;
        } else if (!(gmx > 1e-34f)) {
            scale_pair[0] = 0.0f;
            scale_pair[1] = 0.0f;
        } else {
            int exp_bits = (int)((__float_as_uint(gmx) >> 23) & 0xffu) - 127;
            // Target gmx * 2^-e in [0.125, 0.25): e = exp_bits + 3.
            int e = exp_bits + 3;
            if (e < -118) e = -118;
            if (e > 118) e = 118;
            scale_pair[0] = __uint_as_float((unsigned int)(e + 127) << 23);
            scale_pair[1] = __uint_as_float((unsigned int)(-e + 127) << 23);
        }
    }
}

// Fast SFU sigmoid for 10-bit FP16 outputs: ex2.approx.ftz.f32 has max rel err ~2.4e-7,
// which is ~4000x tighter than FP16's 2^-10 (~9.8e-4) mantissa epsilon.
__device__ __forceinline__ float sigmoid_fast_f16(float x) {
    const float LOG2E = 1.4426950408889634f;
    float ax = -fabsf(x);
    float ex;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(ex) : "f"(ax * LOG2E));
    float denom = 1.0f + ex;
    float inv;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(denom));
    return (x >= 0.0f) ? inv : (ex * inv);
}

// 36. Vectorized f16x2 paired SwiGLU forward/backward (128-byte coalesced warp loads/stores).
//     Launch: gridDim = (ceil(d_ff / 512), min(rows, 65535)), blockDim = 256 (even d_ff).
extern "C" __global__ void swiglu_fwd_paired_f16(
    const unsigned short* __restrict__ uv,
    unsigned short* __restrict__ y,
    int rows,
    int d_ff
) {
    int c2 = blockIdx.x * blockDim.x + threadIdx.x;
    int half_d = d_ff >> 1;
    if (c2 >= half_d) return;
    const unsigned int* uv2 = (const unsigned int*)uv;
    unsigned int* y2 = (unsigned int*)y;
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        size_t base = (size_t)r * (size_t)d_ff + c2;
        unsigned int up = uv2[base];
        unsigned int vp = uv2[base + half_d];
        float u0 = f16_to_f32_rn((unsigned short)(up & 0xffffu));
        float u1 = f16_to_f32_rn((unsigned short)(up >> 16));
        float v0 = f16_to_f32_rn((unsigned short)(vp & 0xffffu));
        float v1 = f16_to_f32_rn((unsigned short)(vp >> 16));
        float y0 = (u0 * sigmoid_fast_f16(u0)) * v0;
        float y1 = (u1 * sigmoid_fast_f16(u1)) * v1;
        y2[(size_t)r * half_d + c2] = pack_f16x2_sat(y0, y1);
    }
}

extern "C" __global__ void swiglu_bwd_paired_f16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ uv,
    unsigned short* __restrict__ duv,
    int rows,
    int d_ff
) {
    int c2 = blockIdx.x * blockDim.x + threadIdx.x;
    int half_d = d_ff >> 1;
    if (c2 >= half_d) return;
    const unsigned int* dy2 = (const unsigned int*)dy;
    const unsigned int* uv2 = (const unsigned int*)uv;
    unsigned int* duv2 = (unsigned int*)duv;
    for (int r = blockIdx.y; r < rows; r += gridDim.y) {
        size_t base = (size_t)r * (size_t)d_ff + c2;
        unsigned int gp = dy2[(size_t)r * half_d + c2];
        unsigned int up = uv2[base];
        unsigned int vp = uv2[base + half_d];
        float g0 = f16_to_f32_rn((unsigned short)(gp & 0xffffu));
        float g1 = f16_to_f32_rn((unsigned short)(gp >> 16));
        float u0 = f16_to_f32_rn((unsigned short)(up & 0xffffu));
        float u1 = f16_to_f32_rn((unsigned short)(up >> 16));
        float v0 = f16_to_f32_rn((unsigned short)(vp & 0xffffu));
        float v1 = f16_to_f32_rn((unsigned short)(vp >> 16));
        float s0 = sigmoid_fast_f16(u0);
        float s1 = sigmoid_fast_f16(u1);
        float silu0 = u0 * s0;
        float silu1 = u1 * s1;
        float ds0 = s0 * (1.0f + u0 * (1.0f - s0));
        float ds1 = s1 * (1.0f + u1 * (1.0f - s1));
        duv2[base]          = pack_f16x2_sat(g0 * v0 * ds0, g1 * v1 * ds1);
        duv2[base + half_d] = pack_f16x2_sat(g0 * silu0, g1 * silu1);
    }
}

// 37. Compact forward norms bridging BF16/FP32 attn <-> FP16 FFN (residuals STRICT FP32!).
extern "C" __global__ void fused_post_to_next_in_compact_f32_to_f16(
    const float* __restrict__ x_resid,
    const float* __restrict__ raw_out,
    const float* __restrict__ wn1,
    const float* __restrict__ wn2,
    float* __restrict__ h_out,
    unsigned short* __restrict__ next_f16,
    float* __restrict__ ir1_out,
    float* __restrict__ ir2_out,
    int n_valid,
    int rows_pad,
    float resid_scale,
    float eps
) {
    __shared__ float ws[2][8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        next_f16[idx] = 0u;
        return;
    }
    float q = raw_out[idx];
    float ss1 = block_reduce_sum_256_db(q * q, ws[0]);
    float ir1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    float hm = x_resid[idx] + resid_scale * (q * ir1 * wn1[d]);
    h_out[idx] = hm;
    float ss2 = block_reduce_sum_256_db(hm * hm, ws[1]);
    float ir2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
    if (d == 0) {
        if (ir1_out != 0) ir1_out[r] = ir1;
        if (ir2_out != 0) ir2_out[r] = ir2;
    }
    next_f16[idx] = f32_to_f16_rn_sat(hm * ir2 * wn2[d]);
}

extern "C" __global__ void fused_post_to_next_in_compact_bf16_to_f16(
    const float* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_out_bf,
    const float* __restrict__ wn1,
    const float* __restrict__ wn2,
    float* __restrict__ h_out,
    unsigned short* __restrict__ next_f16,
    float* __restrict__ ir1_out,
    float* __restrict__ ir2_out,
    int n_valid,
    int rows_pad,
    float resid_scale,
    float eps
) {
    __shared__ float ws[2][8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        next_f16[idx] = 0u;
        return;
    }
    float q = bf16_to_f32_rn(raw_out_bf[idx]);
    float ss1 = block_reduce_sum_256_db(q * q, ws[0]);
    float ir1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    float hm = x_resid[idx] + resid_scale * (q * ir1 * wn1[d]);
    h_out[idx] = hm;
    float ss2 = block_reduce_sum_256_db(hm * hm, ws[1]);
    float ir2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
    if (d == 0) {
        if (ir1_out != 0) ir1_out[r] = ir1;
        if (ir2_out != 0) ir2_out[r] = ir2;
    }
    next_f16[idx] = f32_to_f16_rn_sat(hm * ir2 * wn2[d]);
}

extern "C" __global__ void fused_post_to_next_in_compact_f16_raw(
    const float* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_out_f16,
    const float* __restrict__ wn1,
    const float* __restrict__ wn2,
    float* __restrict__ h_out,
    unsigned short* __restrict__ next_bf,
    float* __restrict__ ir1_out,
    float* __restrict__ ir2_out,
    int n_valid,
    int rows_pad,
    float resid_scale,
    float eps
) {
    __shared__ float ws[2][8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= rows_pad) return;
    size_t idx = (size_t)r * 256 + d;
    if (r >= n_valid) {
        next_bf[idx] = 0u;
        return;
    }
    float q = f16_to_f32_rn(raw_out_f16[idx]);
    float ss1 = block_reduce_sum_256_db(q * q, ws[0]);
    float ir1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    float hm = x_resid[idx] + resid_scale * (q * ir1 * wn1[d]);
    h_out[idx] = hm;
    float ss2 = block_reduce_sum_256_db(hm * hm, ws[1]);
    float ir2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
    if (d == 0) {
        if (ir1_out != 0) ir1_out[r] = ir1;
        if (ir2_out != 0) ir2_out[r] = ir2;
    }
    next_bf[idx] = f32_to_bf16_rn(hm * ir2 * wn2[d]);
}

extern "C" __global__ void fused_rmsnorm_resid_compact_f16_raw(
    const float* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_out_f16,
    const float* __restrict__ wn,
    float* __restrict__ h_out,
    float* __restrict__ ir_out,
    int n_valid,
    float resid_scale,
    float eps
) {
    __shared__ float ws[8];
    int r = blockIdx.x;
    int d = threadIdx.x;
    if (r >= n_valid) return;
    size_t idx = (size_t)r * 256 + d;
    float v = f16_to_f32_rn(raw_out_f16[idx]);
    float ss = block_reduce_sum_256_db(v * v, ws);
    float ir = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (ir_out != 0 && d == 0) ir_out[r] = ir;
    h_out[idx] = x_resid[idx] + resid_scale * (v * ir * wn[d]);
}

// 38. Backward RMSNorm kernels for dynamically-scaled FP16 FFN.
extern "C" __global__ void rmsnorm_bwd_256_to_f16_f16_x_dyn(
    const float* __restrict__ dy,
    const unsigned short* __restrict__ x_f16,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    const float* __restrict__ scale_pair,
    unsigned short* __restrict__ dx_f16,
    float* __restrict__ dw_partials,
    int n_valid,
    int rows_pad,
    int rpb,
    float dy_scale
) {
    __shared__ float ws[2][8];
    int d = threadIdx.x;
    float wd = w[d];
    float inv_s = scale_pair[1];
    float dw_acc = 0.0f;
    int r0 = blockIdx.x * rpb;
    int r_end = r0 + rpb;
    if (r_end > rows_pad) r_end = rows_pad;

    for (int r = r0; r < r_end; ++r) {
        size_t idx = (size_t)r * 256 + d;
        if (r >= n_valid) {
            dx_f16[idx] = 0u;
            continue;
        }
        float ir = inv_rms[r];
        if (ir == 0.0f) {
            dx_f16[idx] = 0u;
            continue;
        }
        float g = dy[idx] * dy_scale;
        float xv = f16_to_f32_rn(x_f16[idx]);
        dw_acc += g * xv * ir;
        float gw = g * wd;
        float dot = block_reduce_sum_256_db(gw * xv, ws[(r - r0) & 1]);
        float dx_v = ir * (gw - xv * (dot * ir * ir * (1.0f / 256.0f)));
        dx_f16[idx] = f32_to_f16_rn_sat(dx_v * inv_s);
    }
    if (r0 < n_valid) {
        dw_partials[(size_t)blockIdx.x * 256 + d] = dw_acc;
    }
}

extern "C" __global__ void rmsnorm_bwd_256_add_resid_f16_dy_dyn(
    const unsigned short* __restrict__ dy_f16_scaled,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    const float* __restrict__ resid,
    const float* __restrict__ scale_pair,
    float* __restrict__ out,
    float* __restrict__ dw_partials,
    int n_valid,
    int rpb
) {
    __shared__ float ws[2][8];
    int d = threadIdx.x;
    float wd = w[d];
    float s = scale_pair[0];
    float dw_acc = 0.0f;
    int r0 = blockIdx.x * rpb;
    int r_end = r0 + rpb;
    if (r_end > n_valid) r_end = n_valid;

    for (int r = r0; r < r_end; ++r) {
        size_t idx = (size_t)r * 256 + d;
        float ir = inv_rms[r];
        float base_r = resid[idx];
        if (ir == 0.0f || s == 0.0f) {
            out[idx] = base_r;
            continue;
        }
        float g = f16_to_f32_rn(dy_f16_scaled[idx]) * s;
        float xv = x[idx];
        dw_acc += g * xv * ir;
        float gw = g * wd;
        float dot = block_reduce_sum_256_db(gw * xv, ws[(r - r0) & 1]);
        float dx_v = ir * (gw - xv * (dot * ir * ir * (1.0f / 256.0f)));
        out[idx] = base_r + dx_v;
    }
    dw_partials[(size_t)blockIdx.x * 256 + d] = dw_acc;
}

// 39. Accumulate device-scaled dW temporary into FP32 grad_f32 (zero host sync!).
extern "C" __global__ void accum_dev_scaled_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ scale_pair,
    int n
) {
    float s = scale_pair[0];
    if (s == 0.0f) return;
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= n) return;
    if (base + 3 < n && (((size_t)dst & 15u) == 0u) && (((size_t)src & 15u) == 0u)) {
        float4 d = *(const float4*)(dst + base);
        float4 a = *(const float4*)(src + base);
        d.x += s * a.x;
        d.y += s * a.y;
        d.z += s * a.z;
        d.w += s * a.w;
        *(float4*)(dst + base) = d;
    } else {
        for (int k = 0; k < 4 && base + k < n; ++k) dst[base + k] += s * src[base + k];
    }
}

extern "C" __global__ void accum_dev_scaled_f16_to_f32(
    float* __restrict__ dst,
    const unsigned short* __restrict__ src_f16,
    const float* __restrict__ scale_pair,
    float extra_mul,
    int n
) {
    float s = scale_pair[0] * extra_mul;
    if (s == 0.0f) return;
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= n) return;
    if (base + 3 < n && (((size_t)dst & 15u) == 0u) && (((size_t)src_f16 & 7u) == 0u)) {
        float4 d = *(const float4*)(dst + base);
        uint2 p = *(const uint2*)(src_f16 + base);
        d.x += s * f16_to_f32_rn((unsigned short)(p.x & 0xffffu));
        d.y += s * f16_to_f32_rn((unsigned short)(p.x >> 16));
        d.z += s * f16_to_f32_rn((unsigned short)(p.y & 0xffffu));
        d.w += s * f16_to_f32_rn((unsigned short)(p.y >> 16));
        *(float4*)(dst + base) = d;
    } else {
        for (int k = 0; k < 4 && base + k < n; ++k) {
            dst[base + k] += s * f16_to_f32_rn(src_f16[base + k]);
        }
    }
}
