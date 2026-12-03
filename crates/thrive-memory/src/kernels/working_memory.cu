
__device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
    unsigned int u = ((unsigned int)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return (unsigned short)((u >> 16) | 0x0040u);
    }
    unsigned int lsb = (u >> 16) & 1u;
    unsigned int rounding_bias = 0x7FFFu + lsb;
    return (unsigned short)((u + rounding_bias) >> 16);
}

extern "C" __global__ void wm_advance_time(
    const unsigned int* occupied, // [num_cars * 16]
    float* salience,              // [num_cars * 16]
    float* obs_age_secs,          // [num_cars * 16]
    float dt_secs,
    float decay_rate,
    int total_slots
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_slots) return;
    if (occupied[idx] != 0u) {
        obs_age_secs[idx] += dt_secs;
        salience[idx] *= expf(-decay_rate * dt_secs);
    }
}

// One block (256 threads) per car for exact d=256 gated fast-weight key-value write.
extern "C" __global__ void wm_gated_write_bf16(
    unsigned short* slots_bf16,   // [num_cars, 16, 256]
    unsigned int* occupied,       // [num_cars, 16]
    float* salience,              // [num_cars, 16]
    float* obs_age_secs,          // [num_cars, 16]
    unsigned int* entity_ids,     // [num_cars, 16]
    unsigned int* entity_kinds,   // [num_cars, 16]
    const float* keys,            // [num_cars, 256]
    const float* values,          // [num_cars, 256]
    const float* betas,           // [num_cars]
    const float* new_saliences,   // [num_cars]
    const unsigned int* req_eids, // [num_cars]
    const unsigned int* req_kinds,// [num_cars]
    float key_match_thresh,
    int num_cars
) {
    int car = blockIdx.x;
    int d = threadIdx.x;
    if (car >= num_cars || d >= 256) return;

    __shared__ float s_dot[256];
    __shared__ float s_snorm[256];
    __shared__ float s_knorm;
    __shared__ int s_target;
    __shared__ int s_was_occ;
    __shared__ float s_best_sim;

    float k_val = keys[car * 256 + d];
    float v_val = values[car * 256 + d];

    // Compute key L2 norm
    s_dot[d] = k_val * k_val;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (d < stride) s_dot[d] += s_dot[d + stride];
        __syncthreads();
    }
    if (d == 0) {
        s_knorm = sqrtf(s_dot[0]);
        s_target = -1;
        s_was_occ = 0;
        s_best_sim = key_match_thresh;

        // 1. Exact entity_id match
        unsigned int eid = req_eids[car];
        int base_m = car * 16;
        if (eid != 0u) {
            for (int s = 0; s < 16; ++s) {
                if (occupied[base_m + s] != 0u && entity_ids[base_m + s] == eid) {
                    s_target = s;
                    s_was_occ = 1;
                    break;
                }
            }
        }
    }
    __syncthreads();

    // 2. Content-addressed cosine match if not matched by entity_id
    int base_m = car * 16;
    if (s_target < 0 && s_knorm > 1e-6f) {
        for (int s = 0; s < 16; ++s) {
            if (occupied[base_m + s] == 0u) continue;
            float m_val = bf16_to_f32(slots_bf16[(base_m + s) * 256 + d]);
            s_dot[d] = k_val * m_val;
            s_snorm[d] = m_val * m_val;
            __syncthreads();
            for (int stride = 128; stride > 0; stride >>= 1) {
                if (d < stride) {
                    s_dot[d] += s_dot[d + stride];
                    s_snorm[d] += s_snorm[d + stride];
                }
                __syncthreads();
            }
            if (d == 0) {
                float sn = sqrtf(s_snorm[0]);
                if (sn > 1e-6f) {
                    float sim = s_dot[0] / (s_knorm * sn);
                    if (sim > s_best_sim) {
                        s_best_sim = sim;
                        s_target = s;
                        s_was_occ = 1;
                    }
                }
            }
            __syncthreads();
        }
    }

    // 3. Allocate empty slot or evict lowest retention priority
    if (d == 0 && s_target < 0) {
        for (int s = 0; s < 16; ++s) {
            if (occupied[base_m + s] == 0u) {
                s_target = s;
                s_was_occ = 0;
                break;
            }
        }
        if (s_target < 0) {
            int evict = 0;
            float worst_p = 1e30f;
            for (int s = 0; s < 16; ++s) {
                float p = salience[base_m + s] * expf(-0.15f * obs_age_secs[base_m + s]);
                if (p < worst_p) {
                    worst_p = p;
                    evict = s;
                }
            }
            s_target = evict;
            s_was_occ = 0;
        }
    }
    __syncthreads();

    int target = s_target;
    int slot_off = (base_m + target) * 256 + d;
    float beta = fminf(fmaxf(betas[car], 0.0f), 1.0f);
    float m_new;
    if (s_was_occ != 0) {
        float m_old = bf16_to_f32(slots_bf16[slot_off]);
        m_new = m_old + beta * (v_val - m_old);
    } else {
        m_new = v_val;
    }
    slots_bf16[slot_off] = f32_to_bf16(m_new);

    if (d == 0) {
        float sal = fmaxf(new_saliences[car], 1e-4f);
        if (s_was_occ != 0) {
            salience[base_m + target] = fmaxf(salience[base_m + target], sal);
            if (req_eids[car] != 0u) entity_ids[base_m + target] = req_eids[car];
        } else {
            salience[base_m + target] = sal;
            entity_ids[base_m + target] = req_eids[car];
        }
        occupied[base_m + target] = 1u;
        obs_age_secs[base_m + target] = 0.0f;
        entity_kinds[base_m + target] = req_kinds[car];
    }
}

// One block (256 threads) per car for batched top-5 slot retrieval into BF16 tokens.
extern "C" __global__ void wm_retrieve_top5_bf16(
    const unsigned short* slots_bf16, // [num_cars, 16, 256]
    const unsigned int* occupied,     // [num_cars, 16]
    const float* salience,            // [num_cars, 16]
    const float* obs_age_secs,        // [num_cars, 16]
    const unsigned int* entity_ids,   // [num_cars, 16]
    const float* queries,             // [num_cars, 256]
    unsigned short* out_tokens_bf16,  // [num_cars, 5, 256]
    unsigned int* out_valid,          // [num_cars, 5]
    float* out_ages,                  // [num_cars, 5]
    unsigned int* out_eids,           // [num_cars, 5]
    int num_cars
) {
    int car = blockIdx.x;
    int d = threadIdx.x;
    if (car >= num_cars || d >= 256) return;

    __shared__ float s_dot[256];
    __shared__ float s_snorm[256];
    __shared__ float s_qnorm;
    __shared__ float s_scores[16];
    __shared__ int s_top_idx[5];

    float q_val = queries[car * 256 + d];
    s_dot[d] = q_val * q_val;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (d < stride) s_dot[d] += s_dot[d + stride];
        __syncthreads();
    }
    if (d == 0) s_qnorm = sqrtf(s_dot[0]);
    __syncthreads();

    int base_m = car * 16;
    for (int s = 0; s < 16; ++s) {
        if (occupied[base_m + s] == 0u) {
            if (d == 0) s_scores[s] = -1e30f;
            continue;
        }
        float m_val = bf16_to_f32(slots_bf16[(base_m + s) * 256 + d]);
        s_dot[d] = q_val * m_val;
        s_snorm[d] = m_val * m_val;
        __syncthreads();
        for (int stride = 128; stride > 0; stride >>= 1) {
            if (d < stride) {
                s_dot[d] += s_dot[d + stride];
                s_snorm[d] += s_snorm[d + stride];
            }
            __syncthreads();
        }
        if (d == 0) {
            float sn = sqrtf(s_snorm[0]);
            float sim = (s_qnorm > 1e-6f && sn > 1e-6f) ? (s_dot[0] / (s_qnorm * sn)) : 0.0f;
            float age = fminf(obs_age_secs[base_m + s], 10.0f);
            s_scores[s] = 2.0f * sim + salience[base_m + s] - 0.10f * age;
        }
        __syncthreads();
    }

    if (d == 0) {
        unsigned int used_mask = 0u;
        for (int r = 0; r < 5; ++r) {
            int best_s = -1;
            float best_v = -1e29f;
            for (int s = 0; s < 16; ++s) {
                if ((used_mask & (1u << s)) != 0u) continue;
                if (occupied[base_m + s] == 0u) continue;
                if (s_scores[s] > best_v) {
                    best_v = s_scores[s];
                    best_s = s;
                }
            }
            s_top_idx[r] = best_s;
            if (best_s >= 0) {
                used_mask |= (1u << best_s);
                out_valid[car * 5 + r] = 1u;
                out_ages[car * 5 + r] = obs_age_secs[base_m + best_s];
                out_eids[car * 5 + r] = entity_ids[base_m + best_s];
            } else {
                out_valid[car * 5 + r] = 0u;
                out_ages[car * 5 + r] = 0.0f;
                out_eids[car * 5 + r] = 0u;
            }
        }
    }
    __syncthreads();

    for (int r = 0; r < 5; ++r) {
        int s = s_top_idx[r];
        unsigned short val_bits = (s >= 0)
            ? slots_bf16[(base_m + s) * 256 + d]
            : (unsigned short)0u;
        out_tokens_bf16[(car * 5 + r) * 256 + d] = val_bits;
    }
}
