
__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
    unsigned int u = ((unsigned int)bits) << 16;
    return __uint_as_float(u);
}

extern "C" __global__ void thrive_jl_proj_f32(
    const float* hidden, // [B, 512]
    const float* mat,    // [24, 512]
    float* out_24,       // [B, 24]
    int batch_size
) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    if (b >= batch_size || r >= 24) return;
    __shared__ float s_vals[24];
    const float* h = hidden + b * 512;
    const float* m = mat + r * 512;
    float acc = 0.0f;
    for (int c = 0; c < 512; ++c) {
        acc += m[c] * h[c];
    }
    s_vals[r] = acc;
    __syncthreads();
    float norm_sq = 0.0f;
    for (int i = 0; i < 24; ++i) {
        norm_sq += s_vals[i] * s_vals[i];
    }
    float norm = sqrtf(norm_sq);
    out_24[b * 24 + r] = (norm > 1e-8f) ? (s_vals[r] / norm) : 0.0f;
}

extern "C" __global__ void thrive_jl_proj_bf16(
    const unsigned short* hidden_bf16, // [B, 512]
    const float* mat,                  // [24, 512]
    float* out_24,                     // [B, 24]
    int batch_size
) {
    int b = blockIdx.x;
    int r = threadIdx.x;
    if (b >= batch_size || r >= 24) return;
    __shared__ float s_vals[24];
    const unsigned short* h = hidden_bf16 + b * 512;
    const float* m = mat + r * 512;
    float acc = 0.0f;
    for (int c = 0; c < 512; ++c) {
        acc += m[c] * bf16_to_f32(h[c]);
    }
    s_vals[r] = acc;
    __syncthreads();
    float norm_sq = 0.0f;
    for (int i = 0; i < 24; ++i) {
        norm_sq += s_vals[i] * s_vals[i];
    }
    float norm = sqrtf(norm_sq);
    out_24[b * 24 + r] = (norm > 1e-8f) ? (s_vals[r] / norm) : 0.0f;
}
