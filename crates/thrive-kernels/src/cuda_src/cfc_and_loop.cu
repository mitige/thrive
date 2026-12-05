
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

__device__ __forceinline__ float softplus_stable(float x) {
    return log1pf(expf(-fabsf(x))) + fmaxf(x, 0.0f);
}

// Deterministic block-level sum reduction in shared memory (blockDim.x power of 2 <= 1024).
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    int tid = threadIdx.x;
    smem[tid] = val;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    return smem[0];
}

// =========================================================================
// 1. Closed-Form Continuous-Time (CfC) Cell Forward & Analytic Backward
//    tau = softplus(raw_tau) + tau_min
//    sig = sigmoid(-f_gate * dt_e / tau)
//    z_t = sig * g1 + (1 - sig) * g2
//    Shapes: raw_tau, f_gate, g1, g2, z_t [B, D]; dt_e [B]
// =========================================================================
extern "C" __global__ void cfc_step_fwd(
    const float* __restrict__ raw_tau,
    const float* __restrict__ f_gate,
    const float* __restrict__ g1,
    const float* __restrict__ g2,
    const float* __restrict__ dt_e,
    float* __restrict__ z_out,
    int B,
    int D,
    float tau_min
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * D;
    if (idx >= total) return;

    int b = (int)(idx / D);
    float dt = dt_e[b];
    float tau = softplus_stable(raw_tau[idx]) + tau_min;
    float a = -f_gate[idx] * dt / tau;
    float sig = sigmoid_stable(a);
    float g1v = g1[idx];
    float g2v = g2[idx];
    z_out[idx] = g2v + sig * (g1v - g2v);
}

extern "C" __global__ void cfc_step_bwd(
    const float* __restrict__ dz,
    const float* __restrict__ raw_tau,
    const float* __restrict__ f_gate,
    const float* __restrict__ g1,
    const float* __restrict__ g2,
    const float* __restrict__ dt_e,
    float* __restrict__ d_raw_tau,
    float* __restrict__ d_f_gate,
    float* __restrict__ d_g1,
    float* __restrict__ d_g2,
    int B,
    int D,
    float tau_min
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)B * D;
    if (idx >= total) return;

    int b = (int)(idx / D);
    float dt = dt_e[b];
    float rt = raw_tau[idx];
    float fg = f_gate[idx];
    float g1v = g1[idx];
    float g2v = g2[idx];
    float g = dz[idx];

    float tau = softplus_stable(rt) + tau_min;
    float inv_tau = 1.0f / tau;
    float a = -fg * dt * inv_tau;
    float sig = sigmoid_stable(a);
    float dsig = sig * (1.0f - sig);

    d_g1[idx] = g * sig;
    d_g2[idx] = g * (1.0f - sig);

    float da = g * (g1v - g2v) * dsig;
    d_f_gate[idx] = da * (-dt * inv_tau);
    float d_tau = da * (fg * dt * inv_tau * inv_tau);
    d_raw_tau[idx] = d_tau * sigmoid_stable(rt);
}

// =========================================================================
// 2. GLM-5.4 Conservative Write Gate (FP32 & BF16)
//    beta  = sigmoid(gate_logit + logit_bias)   [default logit_bias = -1.5]
//    h_out = h_prev + beta * (h_raw - h_prev)
//    beta_dim == 1 (scalar per token [N]) or beta_dim == D (vector [N, D])
// =========================================================================
extern "C" __global__ void glm_write_gate_fwd(
    const float* __restrict__ h_prev,
    const float* __restrict__ h_raw,
    const float* __restrict__ gate_logit,
    float* __restrict__ h_out,
    int N,
    int D,
    int beta_dim,
    float logit_bias
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int row = (int)(idx / D);
    float z = ((beta_dim == 1) ? gate_logit[row] : gate_logit[idx]) + logit_bias;
    float beta = sigmoid_stable(z);
    float hp = h_prev[idx];
    float hr = h_raw[idx];
    h_out[idx] = hp + beta * (hr - hp);
}

extern "C" __global__ void glm_write_gate_bwd(
    const float* __restrict__ dh_out,
    const float* __restrict__ h_prev,
    const float* __restrict__ h_raw,
    const float* __restrict__ gate_logit,
    float* __restrict__ dh_prev,
    float* __restrict__ dh_raw,
    float* __restrict__ d_gate_logit,
    int N,
    int D,
    int beta_dim,
    float logit_bias
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    size_t base = (size_t)row * D;

    if (beta_dim == 1) {
        float beta = sigmoid_stable(gate_logit[row] + logit_bias);
        float dsig = beta * (1.0f - beta);
        float acc = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            size_t idx = base + d;
            float g = dh_out[idx];
            dh_prev[idx] = g * (1.0f - beta);
            dh_raw[idx] = g * beta;
            acc += g * (h_raw[idx] - h_prev[idx]) * dsig;
        }
        float total = block_reduce_sum(acc, smem);
        if (tid == 0) {
            d_gate_logit[row] = total;
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            size_t idx = base + d;
            float beta = sigmoid_stable(gate_logit[idx] + logit_bias);
            float dsig = beta * (1.0f - beta);
            float g = dh_out[idx];
            dh_prev[idx] = g * (1.0f - beta);
            dh_raw[idx] = g * beta;
            d_gate_logit[idx] = g * (h_raw[idx] - h_prev[idx]) * dsig;
        }
    }
}

extern "C" __global__ void glm_write_gate_fwd_bf16(
    const unsigned short* __restrict__ h_prev,
    const unsigned short* __restrict__ h_raw,
    const unsigned short* __restrict__ gate_logit,
    unsigned short* __restrict__ h_out,
    int N,
    int D,
    int beta_dim,
    float logit_bias
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int row = (int)(idx / D);
    float z = bf16_to_f32_rn((beta_dim == 1) ? gate_logit[row] : gate_logit[idx]) + logit_bias;
    float beta = sigmoid_stable(z);
    float hp = bf16_to_f32_rn(h_prev[idx]);
    float hr = bf16_to_f32_rn(h_raw[idx]);
    h_out[idx] = f32_to_bf16_rn(hp + beta * (hr - hp));
}

extern "C" __global__ void glm_write_gate_bwd_bf16(
    const unsigned short* __restrict__ dh_out,
    const unsigned short* __restrict__ h_prev,
    const unsigned short* __restrict__ h_raw,
    const unsigned short* __restrict__ gate_logit,
    unsigned short* __restrict__ dh_prev,
    unsigned short* __restrict__ dh_raw,
    unsigned short* __restrict__ d_gate_logit,
    int N,
    int D,
    int beta_dim,
    float logit_bias
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    size_t base = (size_t)row * D;

    if (beta_dim == 1) {
        float beta = sigmoid_stable(bf16_to_f32_rn(gate_logit[row]) + logit_bias);
        float dsig = beta * (1.0f - beta);
        float acc = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            size_t idx = base + d;
            float g = bf16_to_f32_rn(dh_out[idx]);
            dh_prev[idx] = f32_to_bf16_rn(g * (1.0f - beta));
            dh_raw[idx] = f32_to_bf16_rn(g * beta);
            acc += g * (bf16_to_f32_rn(h_raw[idx]) - bf16_to_f32_rn(h_prev[idx])) * dsig;
        }
        float total = block_reduce_sum(acc, smem);
        if (tid == 0) {
            d_gate_logit[row] = f32_to_bf16_rn(total);
        }
    } else {
        for (int d = tid; d < D; d += blockDim.x) {
            size_t idx = base + d;
            float beta = sigmoid_stable(bf16_to_f32_rn(gate_logit[idx]) + logit_bias);
            float dsig = beta * (1.0f - beta);
            float g = bf16_to_f32_rn(dh_out[idx]);
            dh_prev[idx] = f32_to_bf16_rn(g * (1.0f - beta));
            dh_raw[idx] = f32_to_bf16_rn(g * beta);
            d_gate_logit[idx] = f32_to_bf16_rn(
                g * (bf16_to_f32_rn(h_raw[idx]) - bf16_to_f32_rn(h_prev[idx])) * dsig
            );
        }
    }
}

// =========================================================================
// 3. Inkling 2 Mini Zero-Init Read Gate (FP32 & BF16)
//    h_in[n, d] = h[n, d] + g_read_1[d] * h_pre[n, d] + g_read_2[d] * m_prev[n, d]
//    Initialized at g_read_1 = g_read_2 = 0 -> identity at init, exact non-zero
//    step-1 gradients dg_read_1, dg_read_2 via deterministic column reduction!
// =========================================================================
extern "C" __global__ void inkling_read_gate_fwd(
    const float* __restrict__ h,
    const float* __restrict__ h_pre,
    const float* __restrict__ m_prev,
    const float* __restrict__ g_read_1,
    const float* __restrict__ g_read_2,
    float* __restrict__ h_in,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    h_in[idx] = h[idx] + g_read_1[d] * h_pre[idx] + g_read_2[d] * m_prev[idx];
}

extern "C" __global__ void inkling_read_gate_bwd_in(
    const float* __restrict__ dh_in,
    const float* __restrict__ g_read_1,
    const float* __restrict__ g_read_2,
    float* __restrict__ dh,
    float* __restrict__ dh_pre,
    float* __restrict__ dm_prev,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    float g = dh_in[idx];
    dh[idx] = g;
    dh_pre[idx] = g * g_read_1[d];
    dm_prev[idx] = g * g_read_2[d];
}

extern "C" __global__ void inkling_read_gate_bwd_param(
    const float* __restrict__ dh_in,
    const float* __restrict__ h_pre,
    const float* __restrict__ m_prev,
    float* __restrict__ dg_read_1,
    float* __restrict__ dg_read_2,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int d = blockIdx.x * 32 + tx;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    if (d < D) {
        for (int row = ty; row < N; row += blockDim.y) {
            size_t idx = (size_t)row * D + d;
            float g = dh_in[idx];
            acc1 += g * h_pre[idx];
            acc2 += g * m_prev[idx];
        }
    }
    float* s1 = smem;
    float* s2 = smem + blockDim.y * 33;
    s1[ty * 33 + tx] = acc1;
    s2[ty * 33 + tx] = acc2;
    __syncthreads();
    if (ty == 0 && d < D) {
        float tot1 = 0.0f;
        float tot2 = 0.0f;
        for (int y = 0; y < blockDim.y; ++y) {
            tot1 += s1[y * 33 + tx];
            tot2 += s2[y * 33 + tx];
        }
        dg_read_1[d] += tot1;
        dg_read_2[d] += tot2;
    }
}

extern "C" __global__ void inkling_read_gate_fwd_bf16(
    const unsigned short* __restrict__ h,
    const unsigned short* __restrict__ h_pre,
    const unsigned short* __restrict__ m_prev,
    const float* __restrict__ g_read_1,
    const float* __restrict__ g_read_2,
    unsigned short* __restrict__ h_in,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    float val = bf16_to_f32_rn(h[idx])
        + g_read_1[d] * bf16_to_f32_rn(h_pre[idx])
        + g_read_2[d] * bf16_to_f32_rn(m_prev[idx]);
    h_in[idx] = f32_to_bf16_rn(val);
}

extern "C" __global__ void inkling_read_gate_bwd_in_bf16(
    const unsigned short* __restrict__ dh_in,
    const float* __restrict__ g_read_1,
    const float* __restrict__ g_read_2,
    unsigned short* __restrict__ dh,
    unsigned short* __restrict__ dh_pre,
    unsigned short* __restrict__ dm_prev,
    int N,
    int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * D;
    if (idx >= total) return;
    int d = (int)(idx % D);
    float g = bf16_to_f32_rn(dh_in[idx]);
    dh[idx] = dh_in[idx];
    dh_pre[idx] = f32_to_bf16_rn(g * g_read_1[d]);
    dm_prev[idx] = f32_to_bf16_rn(g * g_read_2[d]);
}

extern "C" __global__ void inkling_read_gate_bwd_param_bf16(
    const unsigned short* __restrict__ dh_in,
    const unsigned short* __restrict__ h_pre,
    const unsigned short* __restrict__ m_prev,
    float* __restrict__ dg_read_1,
    float* __restrict__ dg_read_2,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int d = blockIdx.x * 32 + tx;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    if (d < D) {
        for (int row = ty; row < N; row += blockDim.y) {
            size_t idx = (size_t)row * D + d;
            float g = bf16_to_f32_rn(dh_in[idx]);
            acc1 += g * bf16_to_f32_rn(h_pre[idx]);
            acc2 += g * bf16_to_f32_rn(m_prev[idx]);
        }
    }
    float* s1 = smem;
    float* s2 = smem + blockDim.y * 33;
    s1[ty * 33 + tx] = acc1;
    s2[ty * 33 + tx] = acc2;
    __syncthreads();
    if (ty == 0 && d < D) {
        float tot1 = 0.0f;
        float tot2 = 0.0f;
        for (int y = 0; y < blockDim.y; ++y) {
            tot1 += s1[y * 33 + tx];
            tot2 += s2[y * 33 + tx];
        }
        dg_read_1[d] += tot1;
        dg_read_2[d] += tot2;
    }
}

// =========================================================================
// 4. RMSNorm Forward & Backward (FP32 & BF16, coalesced, zero float atomics)
// =========================================================================
extern "C" __global__ void rmsnorm_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int N,
    int D,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const float* x_row = x + (size_t)row * D;
    float* y_row = y + (size_t)row * D;

    if (D <= blockDim.x) {
        float v = (tid < D) ? x_row[tid] : 0.0f;
        float total_sq = block_reduce_sum(v * v, smem);
        float inv_rms = rsqrtf(total_sq / (float)D + eps);
        if (tid == 0) inv_rms_out[row] = inv_rms;
        if (tid < D) y_row[tid] = v * inv_rms * w[tid];
        return;
    }

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = x_row[d];
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);
    if (tid == 0) inv_rms_out[row] = inv_rms;
    for (int d = tid; d < D; d += blockDim.x) {
        y_row[d] = x_row[d] * inv_rms * w[d];
    }
}

extern "C" __global__ void rmsnorm_bwd_dx_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const float* dy_row = dy + (size_t)row * D;
    const float* x_row = x + (size_t)row * D;
    float* dx_row = dx + (size_t)row * D;
    float r = inv_rms[row];

    if (D <= blockDim.x) {
        float xhat = (tid < D) ? (x_row[tid] * r) : 0.0f;
        float gw = (tid < D) ? (dy_row[tid] * w[tid]) : 0.0f;
        float mean_dot = block_reduce_sum(gw * xhat, smem) / (float)D;
        if (tid < D) dx_row[tid] = r * (gw - xhat * mean_dot);
        return;
    }

    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = x_row[d] * r;
        dot += dy_row[d] * w[d] * xhat;
    }
    float mean_dot = block_reduce_sum(dot, smem) / (float)D;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = x_row[d] * r;
        dx_row[d] = r * (dy_row[d] * w[d] - xhat * mean_dot);
    }
}

// Column reduction dw[d] += sum_row dy[row, d] * x[row, d] * inv_rms[row].
// blockDim = (TX columns, TY row lanes), gridDim.x = ceil(D / TX). Each block owns a tile of TX
// adjacent columns, so a narrow tile (TX = 8 -> 32 blocks for D = 256) spreads the reduction
// over every SM while each row's TX floats still form one coalesced 32-byte read. Rows are summed
// per lane and the lanes combined in a fixed order: deterministic, no atomics.
// smem = TY * (TX + 1) floats.
extern "C" __global__ void rmsnorm_bwd_dw_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ inv_rms,
    float* __restrict__ dw,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int stride = blockDim.x + 1;
    int d = blockIdx.x * blockDim.x + tx;
    float acc = 0.0f;
    if (d < D) {
        for (int row = ty; row < N; row += blockDim.y) {
            size_t idx = (size_t)row * D + d;
            acc += dy[idx] * x[idx] * inv_rms[row];
        }
    }
    smem[ty * stride + tx] = acc;
    __syncthreads();
    if (ty == 0 && d < D) {
        float total = 0.0f;
        for (int y = 0; y < blockDim.y; ++y) {
            total += smem[y * stride + tx];
        }
        dw[d] += total;
    }
}

// Fused RMSNorm backward: one pass over dy/x computes BOTH dx (per-row) and a per-block
// partial sum of dw (per-column), so dy and x are read once instead of twice (the separate
// dx and dw kernels each re-read them). A tiny second kernel reduces the partials into dw.
// dx uses the identical per-row math and block reduction as rmsnorm_bwd_dx_f32 (bit-equal);
// dw is a deterministic fixed-order sum (row tiles, then blocks) with no atomics.
// blockDim.x = next_pow2(D) (>= D), gridDim.x = ceil(N / rpb), smem = blockDim.x floats.
extern "C" __global__ void rmsnorm_bwd_fused_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    float* __restrict__ dw_partial,
    int N,
    int D,
    int rpb
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int row0 = blockIdx.x * rpb;
    if (row0 >= N) return;
    int row_end = min(row0 + rpb, N);
    float wv = (tid < D) ? w[tid] : 0.0f;
    float dw_acc = 0.0f;
    for (int r = row0; r < row_end; ++r) {
        float ir = inv_rms[r];
        float dyv = (tid < D) ? dy[(size_t)r * D + tid] : 0.0f;
        float xv = (tid < D) ? x[(size_t)r * D + tid] : 0.0f;
        float gw = dyv * wv;
        float xhat = xv * ir;
        float mean_dot = block_reduce_sum(gw * xhat, smem) / (float)D;
        if (tid < D) dx[(size_t)r * D + tid] = ir * (gw - xhat * mean_dot);
        dw_acc += dyv * xv * ir;
        __syncthreads(); // all reads of smem[0] done before the next row's reduce overwrites it
    }
    if (tid < D) dw_partial[(size_t)blockIdx.x * D + tid] = dw_acc;
}

extern "C" __global__ void rmsnorm_bwd_dx_xbf16(
    const float* __restrict__ dy,
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    float r = inv_rms[row];
    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = bf16_to_f32_rn(x[(size_t)row * D + d]) * r;
        dot += dy[(size_t)row * D + d] * w[d] * xhat;
    }
    float mean_dot = block_reduce_sum(dot, smem) / (float)D;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = bf16_to_f32_rn(x[(size_t)row * D + d]) * r;
        dx[(size_t)row * D + d] = r * (dy[(size_t)row * D + d] * w[d] - xhat * mean_dot);
    }
}

extern "C" __global__ void rmsnorm_bwd_dw_xbf16(
    const float* __restrict__ dy,
    const unsigned short* __restrict__ x,
    const float* __restrict__ inv_rms,
    float* __restrict__ dw,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int d = blockIdx.x * 32 + tx;
    float acc = 0.0f;
    if (d < D) {
        for (int row = ty; row < N; row += blockDim.y) {
            size_t idx = (size_t)row * D + d;
            acc += dy[idx] * bf16_to_f32_rn(x[idx]) * inv_rms[row];
        }
    }
    smem[ty * 33 + tx] = acc;
    __syncthreads();
    if (ty == 0 && d < D) {
        float total = 0.0f;
        for (int y = 0; y < blockDim.y; ++y) total += smem[y * 33 + tx];
        dw[d] += total;
    }
}

// Mixed BF16-residual / FP32-gradient backward. dy, dx, dw and every reduction stay FP32;
// only the saved residual input x is BF16. Same deterministic rpb reduction as the FP32 kernel.
extern "C" __global__ void rmsnorm_bwd_fused_xbf16(
    const float* __restrict__ dy,
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    float* __restrict__ dx,
    float* __restrict__ dw_partial,
    int N,
    int D,
    int rpb
) {
    extern __shared__ float smem[];
    int tid = threadIdx.x;
    int row0 = blockIdx.x * rpb;
    if (row0 >= N) return;
    int row_end = min(row0 + rpb, N);
    float wv = (tid < D) ? w[tid] : 0.0f;
    float dw_acc = 0.0f;
    for (int r = row0; r < row_end; ++r) {
        float ir = inv_rms[r];
        float dyv = (tid < D) ? dy[(size_t)r * D + tid] : 0.0f;
        float xv = (tid < D) ? bf16_to_f32_rn(x[(size_t)r * D + tid]) : 0.0f;
        float gw = dyv * wv;
        float xhat = xv * ir;
        float mean_dot = block_reduce_sum(gw * xhat, smem) / (float)D;
        if (tid < D) dx[(size_t)r * D + tid] = ir * (gw - xhat * mean_dot);
        dw_acc += dyv * xv * ir;
        __syncthreads();
    }
    if (tid < D) dw_partial[(size_t)blockIdx.x * D + tid] = dw_acc;
}

// dw[col] += sum_j dw_partial[j, col]. gridDim.x = ceil(D/256), blockDim.x = 256.
extern "C" __global__ void rmsnorm_dw_reduce_f32(
    const float* __restrict__ dw_partial,
    float* __restrict__ dw,
    int n_blocks,
    int D
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= D) return;
    float acc = 0.0f;
    for (int j = 0; j < n_blocks; ++j) acc += dw_partial[(size_t)j * D + col];
    dw[col] += acc;
}

extern "C" __global__ void rmsnorm_fwd_bf16(
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    unsigned short* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int N,
    int D,
    float eps
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const unsigned short* x_row = x + (size_t)row * D;
    unsigned short* y_row = y + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = bf16_to_f32_rn(x_row[d]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)D + eps);
    if (tid == 0) inv_rms_out[row] = inv_rms;
    for (int d = tid; d < D; d += blockDim.x) {
        float v = bf16_to_f32_rn(x_row[d]);
        y_row[d] = f32_to_bf16_rn(v * inv_rms * w[d]);
    }
}

extern "C" __global__ void rmsnorm_bwd_dx_bf16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ inv_rms,
    unsigned short* __restrict__ dx,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;
    const unsigned short* dy_row = dy + (size_t)row * D;
    const unsigned short* x_row = x + (size_t)row * D;
    unsigned short* dx_row = dx + (size_t)row * D;
    float r = inv_rms[row];

    float dot = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = bf16_to_f32_rn(x_row[d]) * r;
        dot += bf16_to_f32_rn(dy_row[d]) * w[d] * xhat;
    }
    float mean_dot = block_reduce_sum(dot, smem) / (float)D;
    for (int d = tid; d < D; d += blockDim.x) {
        float xhat = bf16_to_f32_rn(x_row[d]) * r;
        float val = r * (bf16_to_f32_rn(dy_row[d]) * w[d] - xhat * mean_dot);
        dx_row[d] = f32_to_bf16_rn(val);
    }
}

extern "C" __global__ void rmsnorm_bwd_dw_bf16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ x,
    const float* __restrict__ inv_rms,
    float* __restrict__ dw,
    int N,
    int D
) {
    extern __shared__ float smem[];
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int d = blockIdx.x * 32 + tx;
    float acc = 0.0f;
    if (d < D) {
        for (int row = ty; row < N; row += blockDim.y) {
            size_t idx = (size_t)row * D + d;
            acc += bf16_to_f32_rn(dy[idx]) * bf16_to_f32_rn(x[idx]) * inv_rms[row];
        }
    }
    smem[ty * 33 + tx] = acc;
    __syncthreads();
    if (ty == 0 && d < D) {
        float total = 0.0f;
        for (int y = 0; y < blockDim.y; ++y) {
            total += smem[y * 33 + tx];
        }
        dw[d] += total;
    }
}

// =========================================================================
// 5. SwiGLU Forward & Backward (FP32 float4-vectorized & BF16): y = silu(u) * v
// =========================================================================
extern "C" __global__ void swiglu_fwd_f32(
    const float* __restrict__ u,
    const float* __restrict__ v,
    float* __restrict__ y,
    int total
) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= total) return;
    if (base + 3 < total && ((((size_t)u | (size_t)v | (size_t)y) & 15u) == 0u)) {
        float4 uv = *(const float4*)(u + base);
        float4 vv = *(const float4*)(v + base);
        float4 yv;
        yv.x = (uv.x * sigmoid_stable(uv.x)) * vv.x;
        yv.y = (uv.y * sigmoid_stable(uv.y)) * vv.y;
        yv.z = (uv.z * sigmoid_stable(uv.z)) * vv.z;
        yv.w = (uv.w * sigmoid_stable(uv.w)) * vv.w;
        *(float4*)(y + base) = yv;
        return;
    }
    for (int k = 0; k < 4; ++k) {
        int i = base + k;
        if (i < total) {
            float uv = u[i];
            y[i] = (uv * sigmoid_stable(uv)) * v[i];
        }
    }
}

extern "C" __global__ void swiglu_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ u,
    const float* __restrict__ v,
    float* __restrict__ du,
    float* __restrict__ dv,
    int total
) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base >= total) return;
    if (base + 3 < total && ((((size_t)dy | (size_t)u | (size_t)v | (size_t)du | (size_t)dv) & 15u) == 0u)) {
        float4 g = *(const float4*)(dy + base);
        float4 uv = *(const float4*)(u + base);
        float4 vv = *(const float4*)(v + base);
        float s0 = sigmoid_stable(uv.x), s1 = sigmoid_stable(uv.y);
        float s2 = sigmoid_stable(uv.z), s3 = sigmoid_stable(uv.w);
        float4 duv, dvv;
        duv.x = g.x * vv.x * (s0 * (1.0f + uv.x * (1.0f - s0)));
        duv.y = g.y * vv.y * (s1 * (1.0f + uv.y * (1.0f - s1)));
        duv.z = g.z * vv.z * (s2 * (1.0f + uv.z * (1.0f - s2)));
        duv.w = g.w * vv.w * (s3 * (1.0f + uv.w * (1.0f - s3)));
        dvv.x = g.x * (uv.x * s0);
        dvv.y = g.y * (uv.y * s1);
        dvv.z = g.z * (uv.z * s2);
        dvv.w = g.w * (uv.w * s3);
        *(float4*)(du + base) = duv;
        *(float4*)(dv + base) = dvv;
        return;
    }
    for (int k = 0; k < 4; ++k) {
        int i = base + k;
        if (i < total) {
            float g = dy[i];
            float uv = u[i];
            float vv = v[i];
            float sig = sigmoid_stable(uv);
            float silu = uv * sig;
            float dsilu = sig * (1.0f + uv * (1.0f - sig));
            du[i] = g * vv * dsilu;
            dv[i] = g * silu;
        }
    }
}

extern "C" __global__ void swiglu_fwd_bf16(
    const unsigned short* __restrict__ u,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ y,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float uv = bf16_to_f32_rn(u[i]);
    float vv = bf16_to_f32_rn(v[i]);
    float sig = sigmoid_stable(uv);
    y[i] = f32_to_bf16_rn((uv * sig) * vv);
}

extern "C" __global__ void swiglu_bwd_bf16(
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ u,
    const unsigned short* __restrict__ v,
    unsigned short* __restrict__ du,
    unsigned short* __restrict__ dv,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float g = bf16_to_f32_rn(dy[i]);
    float uv = bf16_to_f32_rn(u[i]);
    float vv = bf16_to_f32_rn(v[i]);
    float sig = sigmoid_stable(uv);
    float silu = uv * sig;
    float dsilu = sig * (1.0f + uv * (1.0f - sig));
    du[i] = f32_to_bf16_rn(g * vv * dsilu);
    dv[i] = f32_to_bf16_rn(g * silu);
}

// =========================================================================
// 6. Type Conversions (f32 <-> bf16) and Scaled Residual Addition
// =========================================================================
extern "C" __global__ void f32_to_bf16(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = f32_to_bf16_rn(src[i]);
}

extern "C" __global__ void bf16_to_f32(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = bf16_to_f32_rn(src[i]);
}

extern "C" __global__ void add_residual_scaled_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    float scale,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + scale * b[i];
}

extern "C" __global__ void add_residual_scaled_bf16(
    const unsigned short* __restrict__ a,
    const unsigned short* __restrict__ b,
    unsigned short* __restrict__ out,
    float scale,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = f32_to_bf16_rn(bf16_to_f32_rn(a[i]) + scale * bf16_to_f32_rn(b[i]));
    }
}
