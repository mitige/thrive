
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

extern "C" __global__ void extract_ego_only_bf16(
    const unsigned short* __restrict__ h,
    unsigned short* __restrict__ ego_out,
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

// BF16 residual-stream training variants. All reductions and residual arithmetic are FP32;
// only the stored stream/branch activations are BF16. The backward gradient stream remains FP32.
extern "C" __global__ void fused_rmsnorm_mask_bf16_train(
    const unsigned short* __restrict__ x,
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
    float v = bf16_to_f32_rn(x[idx]);
    float ss = block_reduce_sum_256_fast(v * v);
    float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (d == 0) inv_rms_out[row] = inv_rms;
    y_bf16[idx] = f32_to_bf16_rn(v * inv_rms * w[d]);
}

extern "C" __global__ void fused_attn_post_to_ffn_in_bf16_train(
    const unsigned short* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_attn_o,
    const float* __restrict__ wn_post,
    const float* __restrict__ wn_ffn_in,
    const unsigned int* __restrict__ valid_mask,
    unsigned short* __restrict__ h_mid_out,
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
        h_mid_out[idx] = 0u;
        ffn_in_bf16[idx] = 0u;
        if (d == 0) {
            inv_rms1_out[row] = 0.0f;
            inv_rms2_out[row] = 0.0f;
        }
        return;
    }
    float q = bf16_to_f32_rn(raw_attn_o[idx]);
    float ss1 = block_reduce_sum_256_fast(q * q);
    float inv_rms1 = rsqrtf(ss1 * (1.0f / 256.0f) + eps);
    float hm = bf16_to_f32_rn(x_resid[idx]) + resid_scale * (q * inv_rms1 * wn_post[d]);
    unsigned short hm_bf = f32_to_bf16_rn(hm);
    h_mid_out[idx] = hm_bf;
    // The pre-FFN norm sees the actual stored BF16 residual value, including its rounding.
    hm = bf16_to_f32_rn(hm_bf);
    float ss2 = block_reduce_sum_256_fast(hm * hm);
    float inv_rms2 = rsqrtf(ss2 * (1.0f / 256.0f) + eps);
    if (d == 0) {
        inv_rms1_out[row] = inv_rms1;
        inv_rms2_out[row] = inv_rms2;
    }
    ffn_in_bf16[idx] = f32_to_bf16_rn(hm * inv_rms2 * wn_ffn_in[d]);
}

extern "C" __global__ void fused_rmsnorm_resid_mask_bf16_train(
    const unsigned short* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_out,
    const float* __restrict__ wn_post,
    const unsigned int* __restrict__ valid_mask,
    unsigned short* __restrict__ h_out,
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
        h_out[idx] = 0u;
        if (d == 0) inv_rms_out[row] = 0.0f;
        return;
    }
    float v = bf16_to_f32_rn(raw_out[idx]);
    float ss = block_reduce_sum_256_fast(v * v);
    float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (d == 0) inv_rms_out[row] = inv_rms;
    h_out[idx] = f32_to_bf16_rn(
        bf16_to_f32_rn(x_resid[idx]) + resid_scale * (v * inv_rms * wn_post[d])
    );
}

// Outer recurrent/CfC streams remain FP32. This variant avoids a separate conversion when a
// block leaves the BF16 Transformer residual chain and enters one of those FP32 streams.
extern "C" __global__ void fused_rmsnorm_resid_mask_bf16_to_f32_train(
    const unsigned short* __restrict__ x_resid,
    const unsigned short* __restrict__ raw_out,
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
    float v = bf16_to_f32_rn(raw_out[idx]);
    float ss = block_reduce_sum_256_fast(v * v);
    float inv_rms = rsqrtf(ss * (1.0f / 256.0f) + eps);
    if (d == 0) inv_rms_out[row] = inv_rms;
    h_out[idx] = bf16_to_f32_rn(x_resid[idx]) + resid_scale * (v * inv_rms * wn_post[d]);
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
