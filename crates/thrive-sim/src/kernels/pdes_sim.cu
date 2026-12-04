
// Canonical Soccar constants (1:1 parity with thrive-sim CPU reference)
#define FIELD_HALF_W 4096.0f
#define FIELD_HALF_L 5120.0f
#define FIELD_CEIL_Z 2044.0f
#define CORNER_BEVEL 1152.0f
#define COVE_R 256.0f
#define GOAL_HALF_W 892.755f
#define GOAL_H 642.775f
#define GOAL_DEPTH 880.0f
#define POST_R 22.0f
#define GOAL_SCORE_Y 5124.25f

#define BALL_R 91.25f
#define BALL_MAX_SPD 6000.0f
#define BALL_MAX_ANG 6.0f
// -ln(0.97): exact rate of Bullet pow(0.97, dt) damping (RocketSim BALL_DRAG = 0.03)
#define BALL_DRAG 0.030459207
#define BALL_REST 0.60f
#define BALL_REST_THRESH 20.0f
#define BALL_MU 0.21f
#define GRAV_Z -650.0

#define CAR_MAX_SPD 2300.0f
#define CAR_MAX_THROT_SPD 1410.0f
#define CAR_BOOST_ACCEL_GND (2975.0f / 3.0f)
#define CAR_BOOST_ACCEL_AIR (3175.0f / 3.0f)
#define CAR_BOOST_BURN (100.0f / 3.0f)
#define CAR_REST_H 17.01f
#define CAR_HX 59.005f
#define CAR_HY 42.10f
#define CAR_HZ 18.08f
#define CAR_JUMP_VEL (875.0f / 3.0f)
#define CAR_JUMP_ACCEL (4375.0f / 3.0f)
#define CAR_JUMP_PRE_MIN_SCALE 0.62f
#define CAR_WORLD_REST 0.3f
#define CAR_DODGE_IMP 500.0f
#define ZENO_LIMIT 16u
#define ZENO_EPS 1e-5
#define Q_CAP 16

// Event kinds (Spec 01 §4)
#define EV_BALL_TOI 0u
#define EV_CAR_ISLAND 30u
#define EV_COG_WAKEUP 32u

struct Vec3f { float x, y, z; };

__device__ __forceinline__ Vec3f v3(float x, float y, float z) { Vec3f r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ Vec3f vadd(Vec3f a, Vec3f b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ Vec3f vsub(Vec3f a, Vec3f b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ Vec3f vmul(Vec3f a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ float vdot(Vec3f a, Vec3f b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ Vec3f vcross(Vec3f a, Vec3f b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
__device__ __forceinline__ float vlen(Vec3f a) { return sqrtf(vdot(a, a)); }
__device__ __forceinline__ Vec3f vnorm(Vec3f a, Vec3f fb) {
    float l = vlen(a);
    return (l > 1e-6f) ? vmul(a, 1.0f / l) : fb;
}
__device__ __forceinline__ Vec3f vclamp_len(Vec3f a, float m) {
    float l2 = vdot(a, a);
    if (l2 > m * m && l2 > 1e-12f) return vmul(a, m * rsqrtf(l2));
    return a;
}
__device__ __forceinline__ float clampf_dev(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

// Exact RL lookup curves (identical to gpu_arena_3d.cu / constants.rs)
__device__ __forceinline__ float curve_throttle_accel(float spd) {
    if (spd <= 0.0f) return 1600.0f;
    if (spd < 1400.0f) return 1600.0f + (160.0f - 1600.0f) * (spd / 1400.0f);
    if (spd < 1410.0f) return 160.0f * (1.0f - (spd - 1400.0f) / 10.0f);
    return 0.0f;
}
__device__ __forceinline__ float curve_steer_curv(float spd) {
    if (spd <= 0.0f) return 0.0069f;
    if (spd < 500.0f)  return 0.0069f   + (0.00398f  - 0.0069f)   * (spd / 500.0f);
    if (spd < 1000.0f) return 0.00398f  + (0.00235f  - 0.00398f)  * ((spd - 500.0f)  / 500.0f);
    if (spd < 1500.0f) return 0.00235f  + (0.001375f - 0.00235f)  * ((spd - 1000.0f) / 500.0f);
    if (spd < 1750.0f) return 0.001375f + (0.0011f   - 0.001375f) * ((spd - 1500.0f) / 250.0f);
    if (spd < 2300.0f) return 0.0011f   + (0.00088f  - 0.0011f)   * ((spd - 1750.0f) / 550.0f);
    return 0.00088f;
}
__device__ __forceinline__ float curve_drift_curv(float spd) {
    if (spd <= 0.0f) return 0.0092f;
    if (spd < 500.0f)  return 0.0092f + (0.0060f - 0.0092f) * (spd / 500.0f);
    if (spd < 1000.0f) return 0.0060f + (0.0041f - 0.0060f) * ((spd - 500.0f)  / 500.0f);
    if (spd < 1500.0f) return 0.0041f + (0.0028f - 0.0041f) * ((spd - 1000.0f) / 500.0f);
    if (spd < 2300.0f) return 0.0028f + (0.0021f - 0.0028f) * ((spd - 1500.0f) / 800.0f);
    return 0.0021f;
}
__device__ __forceinline__ float curve_ball_extra_hit(float rel_spd) {
    if (rel_spd <= 500.0f) return 0.65f;
    if (rel_spd < 2300.0f) return 0.65f + (0.55f - 0.65f) * ((rel_spd - 500.0f) / 1800.0f);
    if (rel_spd < 4600.0f) return 0.55f + (0.30f - 0.55f) * ((rel_spd - 2300.0f) / 2300.0f);
    return 0.30f;
}

// Exact C1-smooth perimeter clearance matching CPU Arena::perimeter_wall_clearance_xy
__device__ __forceinline__ void perimeter_xy(Vec3f p, float& d_wall, Vec3f& n_wall, int& faces_back) {
    float sx = (p.x >= 0.0f) ? 1.0f : -1.0f;
    float sy = (p.y >= 0.0f) ? 1.0f : -1.0f;
    float ax = fabsf(p.x);
    float ay = fabsf(p.y);
    float rf = COVE_R;
    float t = rf * 0.41421356f;
    float c1x = FIELD_HALF_W - rf;
    float c1y = FIELD_HALF_L - CORNER_BEVEL - t;
    float c2x = FIELD_HALF_W - CORNER_BEVEL - t;
    float c2y = FIELD_HALF_L - rf;

    if (ax > c1x && ay > c1y && (ay - c1y) < (ax - c1x)) {
        float dx = ax - c1x, dy = ay - c1y;
        float r = fmaxf(sqrtf(dx * dx + dy * dy), 1e-5f);
        d_wall = rf - r;
        n_wall = v3(-sx * (dx / r), -sy * (dy / r), 0.0f);
        faces_back = 0;
        return;
    }
    if (ax > c2x && ay > c2y && (ax - c2x) < (ay - c2y)) {
        float dx = ax - c2x, dy = ay - c2y;
        float r = fmaxf(sqrtf(dx * dx + dy * dy), 1e-5f);
        d_wall = rf - r;
        n_wall = v3(-sx * (dx / r), -sy * (dy / r), 0.0f);
        faces_back = 0;
        return;
    }
    float d_side = FIELD_HALF_W - ax;
    float d_back = FIELD_HALF_L - ay;
    float d_corner = ((FIELD_HALF_W + FIELD_HALF_L - CORNER_BEVEL) - (ax + ay)) * 0.70710678f;
    if (d_corner <= d_side && d_corner <= d_back) {
        d_wall = d_corner;
        n_wall = v3(-sx * 0.70710678f, -sy * 0.70710678f, 0.0f);
        faces_back = 0;
    } else if (d_side <= d_back) {
        d_wall = d_side;
        n_wall = v3(-sx, 0.0f, 0.0f);
        faces_back = 0;
    } else {
        d_wall = d_back;
        n_wall = v3(0.0f, -sy, 0.0f);
        faces_back = 1;
    }
}

// Signed interior clearance & inward normal for Conservative Advancement TOI
__device__ __forceinline__ void arena_sdf(Vec3f p, float& best_d, Vec3f& best_n) {
    int in_goal_mouth = (fabsf(p.x) < GOAL_HALF_W && p.z < GOAL_H) ? 1 : 0;
    int deep_in_goal = (fabsf(p.y) > FIELD_HALF_L + 10.0f && in_goal_mouth) ? 1 : 0;
    best_d = 1e9f;
    best_n = v3(0.0f, 0.0f, 1.0f);

    if (deep_in_goal) {
        if (p.z < best_d) { best_d = p.z; best_n = v3(0.0f, 0.0f, 1.0f); }
        float dz = GOAL_H - p.z;
        if (dz < best_d) { best_d = dz; best_n = v3(0.0f, 0.0f, -1.0f); }
        float dx1 = GOAL_HALF_W - p.x;
        if (dx1 < best_d) { best_d = dx1; best_n = v3(-1.0f, 0.0f, 0.0f); }
        float dx2 = p.x + GOAL_HALF_W;
        if (dx2 < best_d) { best_d = dx2; best_n = v3(1.0f, 0.0f, 0.0f); }
        float max_y = FIELD_HALF_L + GOAL_DEPTH;
        float dy1 = max_y - p.y;
        if (dy1 < best_d) { best_d = dy1; best_n = v3(0.0f, -1.0f, 0.0f); }
        float dy2 = p.y + max_y;
        if (dy2 < best_d) { best_d = dy2; best_n = v3(0.0f, 1.0f, 0.0f); }
    } else {
        float d_wall; Vec3f n_wall; int faces_back;
        perimeter_xy(p, d_wall, n_wall, faces_back);
        int wall_open = (faces_back && in_goal_mouth) ? 1 : 0;
        int in_floor_cove = (!wall_open && p.z < COVE_R && d_wall < COVE_R) ? 1 : 0;
        int in_ceil_cove = (!wall_open && p.z > FIELD_CEIL_Z - COVE_R && d_wall < COVE_R) ? 1 : 0;

        if (in_floor_cove) {
            float u = COVE_R - d_wall;
            float v = COVE_R - p.z;
            float rad = fmaxf(sqrtf(u * u + v * v), 1e-4f);
            best_d = COVE_R - rad;
            best_n = vnorm(vadd(vmul(n_wall, u / rad), v3(0.0f, 0.0f, v / rad)), v3(0.0f, 0.0f, 1.0f));
        } else if (in_ceil_cove) {
            float u = COVE_R - d_wall;
            float v = p.z - (FIELD_CEIL_Z - COVE_R);
            float rad = fmaxf(sqrtf(u * u + v * v), 1e-4f);
            best_d = COVE_R - rad;
            best_n = vnorm(vsub(vmul(n_wall, u / rad), v3(0.0f, 0.0f, v / rad)), v3(0.0f, 0.0f, -1.0f));
        } else {
            if (p.z < best_d) { best_d = p.z; best_n = v3(0.0f, 0.0f, 1.0f); }
            float dc = FIELD_CEIL_Z - p.z;
            if (dc < best_d) { best_d = dc; best_n = v3(0.0f, 0.0f, -1.0f); }
            if (!wall_open && d_wall < best_d) { best_d = d_wall; best_n = n_wall; }
        }
    }
}

// Semigroup-exact closed-form exponential-drag ball integration (`double` dt)
__device__ __forceinline__ void advance_ball_exact(Vec3f& p, Vec3f& v, double dt) {
    if (dt <= 0.0) return;
    double k = BALL_DRAG;
    double v_inf_z = GRAV_Z / k;
    double e = exp(-k * dt);
    double coeff = -expm1(-k * dt) / k;
    double vx0 = (double)v.x, vy0 = (double)v.y, vz0 = (double)v.z;
    p.x = (float)((double)p.x + coeff * vx0);
    p.y = (float)((double)p.y + coeff * vy0);
    p.z = (float)((double)p.z + v_inf_z * dt + coeff * (vz0 - v_inf_z));
    v.x = (float)(vx0 * e);
    v.y = (float)(vy0 * e);
    v.z = (float)(v_inf_z + (vz0 - v_inf_z) * e);
    v = vclamp_len(v, BALL_MAX_SPD);
}

// Conservative Advancement TOI for ball vs C1 arena SDF
__device__ __forceinline__ double predict_ball_toi_gpu(Vec3f p0, Vec3f v0, double max_h) {
    double t = 0.0;
    Vec3f p = p0;
    Vec3f v = v0;
    for (int iter = 0; iter < 16; ++iter) {
        float d; Vec3f n;
        arena_sdf(p, d, n);
        float gap = d - BALL_R;
        if (gap <= 0.05f) {
            if (vdot(v, n) < -1.0f || gap < -0.05f) return t;
            double st = fmin(0.006, max_h - t);
            if (st <= 1e-6) return max_h;
            advance_ball_exact(p, v, st);
            t += st;
            continue;
        }
        double rem = max_h - t;
        if (rem <= 1e-6) return max_h;
        double v_upper = fmin((double)BALL_MAX_SPD, fmax(150.0, (double)vlen(v) + 650.0 * fmin(rem, 0.5)));
        double dt_safe = fmin(rem, fmax(1e-4, (double)gap / v_upper));
        advance_ball_exact(p, v, dt_safe);
        t += dt_safe;
        if (t >= max_h) return max_h;
    }
    return max_h;
}

// Exact Bullet sphere bounce with Coulomb friction (mu = 0.21, 2/7 solid sphere)
__device__ __forceinline__ int resolve_ball_bounce_gpu(Vec3f& p, Vec3f& v, Vec3f& w) {
    float d; Vec3f n;
    arena_sdf(p, d, n);
    float pen = BALL_R - d;
    if (pen <= 0.0f) return 0;
    p = vadd(p, vmul(n, pen));
    float vn = vdot(v, n);
    if (vn < 0.0f) {
        float impact = -vn;
        Vec3f v_n = vmul(n, vn);
        Vec3f v_t = vsub(v, v_n);
        Vec3f surf_v = vadd(v_t, vcross(w, vmul(n, -BALL_R)));
        float surf_spd = vlen(surf_v);
        float eff_e = (impact < BALL_REST_THRESH) ? 0.0f : BALL_REST;
        float j_n = (1.0f + eff_e) * impact;
        if (surf_spd > 1e-4f) {
            float j_t_mag = fminf((2.0f / 7.0f) * surf_spd, BALL_MU * j_n);
            Vec3f j_t = vmul(surf_v, j_t_mag / surf_spd);
            v = vsub(vsub(v_t, j_t), vmul(v_n, eff_e));
            Vec3f dw = vmul(vcross(n, j_t), 1.0f / (0.4f * BALL_R));
            w = vclamp_len(vadd(w, dw), BALL_MAX_ANG);
        } else {
            v = vsub(v_t, vmul(v_n, eff_e));
        }
        return 1;
    }
    return 0;
}

// Deterministic kickoff & procedural arena initialization on GPU
extern "C" __global__ void pdes_init_arenas(
    int n_arenas,
    float* ball_pos,      // [n_arenas * 3]
    float* ball_vel,      // [n_arenas * 3]
    float* ball_ang,      // [n_arenas * 3]
    double* ball_last_t,  // [n_arenas]
    float* car_pos,       // [n_arenas * 4 * 3]
    float* car_vel,       // [n_arenas * 4 * 3]
    float* car_yaw,       // [n_arenas * 4]
    float* car_boost,     // [n_arenas * 4]
    unsigned int* car_flags, // [n_arenas * 4] bit0=on_ground, bit1=has_flip, bit2=supersonic, bit3=demo
    double* arena_time,   // [n_arenas]
    double* next_ball_toi,// [n_arenas]
    double* next_car_t,   // [n_arenas * 4]
    unsigned int* counters, // [n_arenas * 4]: [events, ball_steps, car_steps, zeno_trips]
    unsigned int seed
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_arenas) return;

    // Slight deterministic diversity across 4,096 arenas (mix of aerials + kickoffs)
    unsigned int h = ((unsigned int)a * 2654435761u) ^ seed;
    h ^= h >> 16; h *= 0x85ebca6bu; h ^= h >> 13;
    float u0 = (float)(h & 0xFFFFu) / 65535.0f;
    float u1 = (float)((h >> 16) & 0xFFFFu) / 65535.0f;

    int aerial = (a & 1);
    Vec3f bp = aerial ? v3((u0 - 0.5f) * 2800.0f, (u1 - 0.5f) * 3200.0f, 380.0f + u0 * 900.0f)
                      : v3(0.0f, 0.0f, BALL_R);
    Vec3f bv = aerial ? v3((u1 - 0.5f) * 1800.0f, (u0 - 0.5f) * 2000.0f, 320.0f + u1 * 450.0f)
                      : v3(0.0f, 0.0f, 0.0f);

    ball_pos[a * 3 + 0] = bp.x;
    ball_pos[a * 3 + 1] = bp.y;
    ball_pos[a * 3 + 2] = bp.z;
    ball_vel[a * 3 + 0] = bv.x;
    ball_vel[a * 3 + 1] = bv.y;
    ball_vel[a * 3 + 2] = bv.z;
    ball_ang[a * 3 + 0] = 0.0f;
    ball_ang[a * 3 + 1] = 0.0f;
    ball_ang[a * 3 + 2] = 0.0f;
    ball_last_t[a] = 0.0;
    arena_time[a] = 0.0;

    // Schedule analytical first ball TOI event
    double toi = predict_ball_toi_gpu(bp, bv, 2.0);
    next_ball_toi[a] = (toi < 2.0) ? fmax(1e-4, toi) : 2.0;

    // 4 kickoff cars (2 Blue, 2 Orange)
    const float sx[4] = { -2048.0f, 2048.0f, 2048.0f, -2048.0f };
    const float sy[4] = { -2560.0f, -2560.0f, 2560.0f, 2560.0f };
    const float syaw[4] = { 0.785398f, 2.356194f, -2.356194f, -0.785398f };

    for (int c = 0; c < 4; ++c) {
        int idx = a * 4 + c;
        car_pos[idx * 3 + 0] = sx[c];
        car_pos[idx * 3 + 1] = sy[c];
        car_pos[idx * 3 + 2] = aerial ? (320.0f + 120.0f * (float)c) : CAR_REST_H;
        car_vel[idx * 3 + 0] = aerial ? (cosf(syaw[c]) * 900.0f) : 0.0f;
        car_vel[idx * 3 + 1] = aerial ? (sinf(syaw[c]) * 900.0f) : 0.0f;
        car_vel[idx * 3 + 2] = aerial ? 260.0f : 0.0f;
        car_yaw[idx] = syaw[c];
        car_boost[idx] = 100.0f / 3.0f;
        car_flags[idx] = aerial ? 2u : 3u; // bit0=on_ground, bit1=has_flip
        next_car_t[idx] = aerial ? 0.032 : 0.008333333;
    }

    counters[a * 4 + 0] = 0u;
    counters[a * 4 + 1] = 0u;
    counters[a * 4 + 2] = 0u;
    counters[a * 4 + 3] = 0u;
}

// Warp-coalesced event-driven advancement wavefront (`1 thread per arena`, `zero float atomics`)
extern "C" __global__ void pdes_step_wavefront(
    int n_arenas,
    double horizon_dt,
    float* ball_pos,
    float* ball_vel,
    float* ball_ang,
    double* ball_last_t,
    float* car_pos,
    float* car_vel,
    float* car_yaw,
    float* car_boost,
    unsigned int* car_flags,
    const float* car_controls, // [n_arenas * 4 * 8]: throttle, steer, pitch, yaw, roll, jump, boost, hb
    double* arena_time,
    double* next_ball_toi,
    double* next_car_t,
    unsigned int* counters,
    unsigned int* wakeup_mask, // [n_arenas] 1 if cognitive wakeup fired
    int* scores                // [n_arenas * 2] blue, orange
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= n_arenas) return;

    double t_now = arena_time[a];
    double t_end = t_now + horizon_dt;
    Vec3f bp = v3(ball_pos[a * 3 + 0], ball_pos[a * 3 + 1], ball_pos[a * 3 + 2]);
    Vec3f bv = v3(ball_vel[a * 3 + 0], ball_vel[a * 3 + 1], ball_vel[a * 3 + 2]);
    Vec3f bw = v3(ball_ang[a * 3 + 0], ball_ang[a * 3 + 1], ball_ang[a * 3 + 2]);
    double b_last = ball_last_t[a];
    double b_toi = next_ball_toi[a];

    unsigned int ev_cnt = counters[a * 4 + 0];
    unsigned int b_steps = counters[a * 4 + 1];
    unsigned int c_steps = counters[a * 4 + 2];
    unsigned int zeno_trips = counters[a * 4 + 3];
    unsigned int consec_zeno = 0u;
    double last_coll_t = -1.0;
    unsigned int woke = 0u;

    // Process events in strict chronological order up to t_end (bounded loop prevents livelock)
    for (int step_iter = 0; step_iter < 64; ++step_iter) {
        // Find minimum event timestamp across ball TOI and 4 cars
        double best_t = b_toi;
        int best_actor = -1; // -1 = ball, 0..3 = car
        for (int c = 0; c < 4; ++c) {
            double ct = next_car_t[a * 4 + c];
            if (ct < best_t) {
                best_t = ct;
                best_actor = c;
            }
        }
        if (best_t > t_end) break;

        t_now = best_t;
        ev_cnt += 1u;

        if (best_actor < 0) {
            // Analytical ball TOI event!
            double bdt = t_now - b_last;
            if (bdt > 1e-9) {
                advance_ball_exact(bp, bv, bdt);
                b_last = t_now;
                b_steps += 1u;
            }
            int bounced = resolve_ball_bounce_gpu(bp, bv, bw);
            if (bounced) {
                woke = 1u;
                if (last_coll_t >= 0.0 && (t_now - last_coll_t) < ZENO_EPS) {
                    consec_zeno += 1u;
                    if (consec_zeno >= ZENO_LIMIT) {
                        zeno_trips += 1u;
                        consec_zeno = 0u;
                        bv = vmul(bv, 0.94f);
                        b_toi = t_now + 0.001;
                        last_coll_t = t_now;
                        continue;
                    }
                } else {
                    consec_zeno = 0u;
                }
                last_coll_t = t_now;
            }
            // Goal check (RocketSim scoring plane 5124.25 + ball radius)
            if (fabsf(bp.x) < GOAL_HALF_W && bp.z < GOAL_H) {
                if (bp.y > GOAL_SCORE_Y + BALL_R) {
                    scores[a * 2 + 0] += 1;
                    bp = v3(0.0f, 0.0f, BALL_R); bv = v3(0.0f, 0.0f, 0.0f); bw = v3(0.0f, 0.0f, 0.0f);
                    woke = 1u;
                } else if (bp.y < -(GOAL_SCORE_Y + BALL_R)) {
                    scores[a * 2 + 1] += 1;
                    bp = v3(0.0f, 0.0f, BALL_R); bv = v3(0.0f, 0.0f, 0.0f); bw = v3(0.0f, 0.0f, 0.0f);
                    woke = 1u;
                }
            }
            double next_dt = predict_ball_toi_gpu(bp, bv, 2.0);
            b_toi = t_now + fmax(1e-4, next_dt);
        } else {
            // Event-driven car step (adaptive ballistic vs contact island)
            int idx = a * 4 + best_actor;
            Vec3f cp = v3(car_pos[idx * 3 + 0], car_pos[idx * 3 + 1], car_pos[idx * 3 + 2]);
            Vec3f cv = v3(car_vel[idx * 3 + 0], car_vel[idx * 3 + 1], car_vel[idx * 3 + 2]);
            float yaw = car_yaw[idx];
            float boost = car_boost[idx];
            unsigned int flags = car_flags[idx];
            int on_gnd = (flags & 1u) ? 1 : 0;

            float th = clampf_dev(car_controls[idx * 8 + 0], -1.0f, 1.0f);
            float st = clampf_dev(car_controls[idx * 8 + 1], -1.0f, 1.0f);
            float jump_in = car_controls[idx * 8 + 5];
            float boost_in = car_controls[idx * 8 + 6];
            float hb_in = car_controls[idx * 8 + 7];

            float dt_step = on_gnd ? 0.008333333f : 0.032f;
            float fwd_x = cosf(yaw), fwd_y = sinf(yaw);
            Vec3f fwd = v3(fwd_x, fwd_y, 0.0f);
            Vec3f left = v3(-fwd_y, fwd_x, 0.0f);

            if (on_gnd) {
                float fspd = vdot(cv, fwd);
                float lspd = vdot(cv, left);
                float eff_th = (boost_in > 0.5f && boost > 0.05f) ? 1.0f : th;
                if (fabsf(eff_th) > 0.01f) {
                    if (fspd * eff_th < -50.0f) {
                        cv = vadd(cv, vmul(fwd, (eff_th > 0.0f ? 3500.0f : -3500.0f) * dt_step));
                    } else if (fabsf(fspd) < CAR_MAX_THROT_SPD || (fspd * eff_th < 0.0f)) {
                        float acc = curve_throttle_accel(fabsf(fspd));
                        float next_f = fspd + eff_th * acc * dt_step;
                        float clamped = (eff_th > 0.0f)
                            ? fminf(next_f, fmaxf(CAR_MAX_THROT_SPD, fspd))
                            : fmaxf(next_f, fminf(-CAR_MAX_THROT_SPD, fspd));
                        cv = vadd(cv, vmul(fwd, clamped - fspd));
                    }
                } else {
                    float decel = fminf(525.0f * dt_step, fabsf(fspd));
                    cv = vsub(cv, vmul(fwd, (fspd >= 0.0f ? 1.0f : -1.0f) * decel));
                }
                // Semigroup-exact lateral grip exp(-26*(1-0.88*hb)*dt)
                float grip = 26.0f * (1.0f - (hb_in > 0.5f ? 0.88f : 0.0f));
                float lnew = lspd * expf(-grip * dt_step);
                cv = vadd(cv, vmul(left, lnew - lspd));

                float curv = (hb_in > 0.5f) ? curve_drift_curv(fabsf(fspd)) : curve_steer_curv(fabsf(fspd));
                float dyaw = clampf_dev(-st * curv * fminf(fabsf(fspd), CAR_MAX_SPD), -5.5f, 5.5f);
                yaw += dyaw * dt_step;
                if (jump_in > 0.5f) {
                    cv.z += CAR_JUMP_VEL + CAR_JUMP_ACCEL * CAR_JUMP_PRE_MIN_SCALE * dt_step;
                    on_gnd = 0;
                    woke = 1u;
                }
            } else {
                cv.z += (float)GRAV_Z * dt_step;
            }

            if (boost_in > 0.5f && boost > 0.05f) {
                float ba = on_gnd ? CAR_BOOST_ACCEL_GND : CAR_BOOST_ACCEL_AIR;
                cv = vadd(cv, vmul(fwd, ba * dt_step));
                boost = fmaxf(0.0f, boost - CAR_BOOST_BURN * dt_step);
            }
            cv = vclamp_len(cv, CAR_MAX_SPD);
            cp = vadd(cp, vmul(cv, dt_step));

            // Arena SDF boundary for car
            float cd; Vec3f cn;
            arena_sdf(cp, cd, cn);
            if (cd < CAR_REST_H) {
                cp = vadd(cp, vmul(cn, CAR_REST_H - cd));
                float vn = vdot(cv, cn);
                // RocketSim CARWORLD_COLLISION_RESTITUTION = 0.3
                if (vn < 0.0f) cv = vsub(cv, vmul(cn, vn * (1.0f + CAR_WORLD_REST)));
                if (cn.z > 0.5f) on_gnd = 1;
            }

            // Car-ball collision check (analytical sync only when within bounding envelope)
            Vec3f approx_bp = vadd(bp, vmul(bv, (float)(t_now - b_last)));
            if (vlen(vsub(cp, approx_bp)) < BALL_R + 90.0f) {
                double bdt = t_now - b_last;
                if (bdt > 1e-9) {
                    advance_ball_exact(bp, bv, bdt);
                    b_last = t_now;
                    b_steps += 1u;
                }
                Vec3f diff = vsub(bp, cp);
                float dist = vlen(diff);
                float min_d = BALL_R + 48.0f;
                if (dist < min_d && dist > 1e-4f) {
                    Vec3f n = vmul(diff, 1.0f / dist);
                    bp = vadd(bp, vmul(n, min_d - dist + 0.5f));
                    float closing = vdot(vsub(cv, bv), n);
                    if (closing > 0.0f) {
                        // Bullet mass ratio 180/210 + RocketSim extra-hit factor curve (was fixed 0.55)
                        float rel_spd = fminf(vlen(vsub(cv, bv)), 4600.0f);
                        float extra = rel_spd * curve_ball_extra_hit(rel_spd);
                        bv = vadd(bv, vmul(n, closing * (180.0f / 210.0f) + extra));
                        bv = vclamp_len(bv, BALL_MAX_SPD);
                        b_toi = t_now + fmax(1e-4, predict_ball_toi_gpu(bp, bv, 2.0));
                        woke = 1u;
                    }
                }
            }

            car_pos[idx * 3 + 0] = cp.x;
            car_pos[idx * 3 + 1] = cp.y;
            car_pos[idx * 3 + 2] = cp.z;
            car_vel[idx * 3 + 0] = cv.x;
            car_vel[idx * 3 + 1] = cv.y;
            car_vel[idx * 3 + 2] = cv.z;
            car_yaw[idx] = yaw;
            car_boost[idx] = boost;
            flags = (flags & ~5u) | (on_gnd ? 1u : 0u) | (vlen(cv) >= 2200.0f ? 4u : 0u);
            car_flags[idx] = flags;

            // Adaptive next event time: 32ms ballistic vs 8.33ms contact island
            double next_cdt = on_gnd ? 0.008333333 : ((cd > 120.0f) ? 0.036 : 0.008333333);
            next_car_t[idx] = t_now + next_cdt;
            c_steps += 1u;
        }
    }

    // Sync ball cleanly to t_end for readouts / token emission
    if (t_end > b_last + 1e-9) {
        advance_ball_exact(bp, bv, t_end - b_last);
        b_last = t_end;
        b_steps += 1u;
    }

    ball_pos[a * 3 + 0] = bp.x;
    ball_pos[a * 3 + 1] = bp.y;
    ball_pos[a * 3 + 2] = bp.z;
    ball_vel[a * 3 + 0] = bv.x;
    ball_vel[a * 3 + 1] = bv.y;
    ball_vel[a * 3 + 2] = bv.z;
    ball_ang[a * 3 + 0] = bw.x;
    ball_ang[a * 3 + 1] = bw.y;
    ball_ang[a * 3 + 2] = bw.z;
    ball_last_t[a] = b_last;
    arena_time[a] = t_end;
    next_ball_toi[a] = b_toi;
    counters[a * 4 + 0] = ev_cnt;
    counters[a * 4 + 1] = b_steps;
    counters[a * 4 + 2] = c_steps;
    counters[a * 4 + 3] = zeno_trips;
    wakeup_mask[a] = woke;
}

// Warp-ballot compaction counting active cognitive wakeups (zero float atomics!)
extern "C" __global__ void pdes_count_wakeups_block(
    int n_arenas,
    const unsigned int* wakeup_mask,
    unsigned int* block_counts
) {
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    int active = (a < n_arenas && wakeup_mask[a] != 0u) ? 1 : 0;
    unsigned int ballot = __ballot_sync(0xffffffffu, active);
    __shared__ unsigned int warp_sums[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = __popc(ballot);
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int total = 0u;
        int n_warps = (blockDim.x + 31) >> 5;
        for (int w = 0; w < n_warps; ++w) total += warp_sums[w];
        block_counts[blockIdx.x] = total;
    }
}
