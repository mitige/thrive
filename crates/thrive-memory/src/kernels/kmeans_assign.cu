
extern "C" __global__ void thrive_kmeans_assign(
    const float* samples,    // [N, 256]
    const float* centroids,  // [K, 256]
    unsigned int* out_assign,// [N]
    float* out_min_dist_sq,  // [N]
    int n,
    int k
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float* x = samples + idx * 256;
    unsigned int best_c = 0u;
    float best_d = 1e30f;
    for (int c = 0; c < k; ++c) {
        const float* mu = centroids + c * 256;
        float acc = 0.0f;
        for (int d = 0; d < 256; ++d) {
            float diff = x[d] - mu[d];
            acc += diff * diff;
        }
        if (acc < best_d) {
            best_d = acc;
            best_c = (unsigned int)c;
        }
    }
    out_assign[idx] = best_c;
    out_min_dist_sq[idx] = best_d;
}
