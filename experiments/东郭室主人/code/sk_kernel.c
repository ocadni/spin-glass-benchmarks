/* High-Speed Dense C11 Kernel for Fully-Connected Sherrington-Kirkpatrick (SK) Spin Glass.
 *
 * Standard SK Hamiltonian:
 *     H(s) = -(1 / sqrt(N)) * sum_{i < j} J_{ij} s_i s_j
 *          = -(1 / 2) * sum_i s_i h_i,   h_i = sum_j J_scaled[i, j] s_j,
 * where J_scaled[i, j] = J_{ij} / sqrt(N), J_scaled[i, i] = 0, J_ij ~ N(0, 1).
 *
 * Thermodynamic limit (Parisi 1980, Talagrand 2006):
 *     lim_{N -> inf} E[H_0] / N = -P* = -0.763166726566547...
 * Finite-size scaling (Boettcher 2005, Palassini 2008):
 *     <e_0>_N = -P* + A * N^(-2/3).
 *
 * Three exact FP64-maintained kernels (taking contiguous FP32 J_scaled for cache speed,
 * verifying final best energy directly in FP64):
 *   1. solve_sk_inhomo_sa:
 *        Uniform-T SA (frust_mix=0, t_cold=t_hot) & Non-Equilibrium Inhomogeneous-T
 *        Continuous Differential Cooling targeting the SK local-field pseudo-gap
 *        P(|h|) ~ |h| (marginal low-|h| spins linger warmer; rigid high-|h| spins freeze early).
 *   2. solve_sk_tabu_eo:
 *        Fast exact O(N)-update Tabu Search + Breakout targeting low-stability pseudo-gap spins.
 *   3. solve_sk_subspace_cavity:
 *        Consensus-pinned cavity-field recombination on the disagreeing subspace D of two elites
 *        (cost O(|D|^2) per sweep instead of O(N^2)).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif

typedef struct { uint64_t state; } RNG;

static inline uint64_t rng_next(RNG *r) {
    uint64_t x = r->state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->state = x;
    return x * UINT64_C(2685821657736338717);
}

static inline int rng_int(RNG *r, int bound) {
    return (int)(rng_next(r) % (uint64_t)bound);
}

static inline double rng_u01(RNG *r) {
    return (double)(rng_next(r) >> 11) * (1.0 / 9007199254740992.0);
}

static double sk_exact_eval(int n, const float *J, const int8_t *s, double *h) {
    double total = 0.0;
    for (int i = 0; i < n; i++) {
        const float *row = J + (size_t)i * (size_t)n;
        double hi = 0.0;
        for (int j = 0; j < n; j++) {
            hi += (double)row[j] * (double)s[j];
        }
        if (h) h[i] = hi;
        total -= (double)s[i] * hi;
    }
    return 0.5 * total;
}

static inline void sk_flip(int n, const float *J, int8_t *s, double *h, double *E, int i) {
    double si = (double)s[i];
    *E += 2.0 * si * h[i];
    int8_t s_new = (int8_t)(-s[i]);
    s[i] = s_new;
    double c = 2.0 * (double)s_new;
    const float *row = J + (size_t)i * (size_t)n;
    for (int j = 0; j < n; j++) {
        h[j] += c * (double)row[j];
    }
}

/* Refresh SK pseudo-gap softness field:
 * Spins with small or negative stability (s_i * h_i) sit inside the SK marginal-stability
 * pseudo-gap -> heat ~ 1.0; deeply aligned spins (s_i * h_i >> scale) -> heat ~ 0.0. */
static void sk_update_pseudogap_heat(
    int n, const int8_t *s, const double *h,
    const float *base_heat, float frust_mix,
    float *cur_heat
) {
    double sum_abs = 0.0;
    for (int i = 0; i < n; i++) sum_abs += fabs(h[i]);
    double scale = (sum_abs / (double)n) + 1e-6;
    for (int i = 0; i < n; i++) {
        double stab = ((double)s[i] * h[i]) / scale;
        /* Smooth sigmoid centered slightly below typical stability:
         * stab <= 0 -> ~0.85..1.0; stab == 0.6 -> 0.5; stab >= 2.0 -> ~0.05 */
        double f = 1.0 / (1.0 + exp(2.2 * (stab - 0.55)));
        float w = (1.0f - frust_mix) * base_heat[i] + frust_mix * (float)f;
        if (w < 0.0f) w = 0.0f;
        if (w > 1.0f) w = 1.0f;
        cur_heat[i] = w;
    }
}

/* =========================================================================
 * 1. Uniform-T & Inhomogeneous-T Pseudo-Gap Differential Cooling SA for SK
 * ========================================================================= */
API int solve_sk_inhomo_sa(
    int n,
    const float *J,          /* [n * n] symmetric J_ij / sqrt(n), J_ii = 0 */
    const int8_t *initial,
    const float *base_heat,
    const float *t_hot,
    const float *t_cold,
    int sweeps,
    float frust_mix,
    int refresh_period,
    uint64_t seed,
    int8_t *best_out,
    double *best_e_out,
    uint64_t *stats_out      /* [0]=proposals, [1]=accepted, [2]=best_sweep */
) {
    if (n < 2 || sweeps < 1 || !J || !initial || !base_heat || !t_hot || !t_cold || !best_out) return 1;
    int8_t *s = (int8_t *)malloc((size_t)n);
    double *h = (double *)malloc(sizeof(double) * (size_t)n);
    float *cur_heat = (float *)malloc(sizeof(float) * (size_t)n);
    if (!s || !h || !cur_heat) {
        free(s); free(h); free(cur_heat);
        return 2;
    }

    for (int i = 0; i < n; i++) {
        float w = base_heat[i];
        cur_heat[i] = w < 0.0f ? 0.0f : (w > 1.0f ? 1.0f : w);
    }

    RNG rng = { seed ? seed : 1 };
    for (int k = 0; k < 4; k++) (void)rng_next(&rng);

    memcpy(s, initial, (size_t)n);
    double E = sk_exact_eval(n, J, s, h);
    double best_E = E;
    memcpy(best_out, s, (size_t)n);

    uint64_t proposals = 0, accepted = 0, best_sweep = 0;
    const double eps = 1e-11;

    for (int sw = 0; sw < sweeps; sw++) {
        if (frust_mix > 0.0f && refresh_period > 0 && (sw % refresh_period) == 0) {
            sk_update_pseudogap_heat(n, s, h, base_heat, frust_mix, cur_heat);
        }
        double th = (double)t_hot[sw];
        double tc = (double)t_cold[sw];
        double dt = th - tc;
        int rev = (sw & 1);

        for (int idx = 0; idx < n; idx++) {
            int i = rev ? (n - 1 - idx) : idx;
            double dE = 2.0 * (double)s[i] * h[i];
            proposals++;

            double Tv = tc + dt * (double)cur_heat[i];
            int acc = 0;
            if (dE < -eps) acc = 1;
            else if (Tv > 1e-7) {
                double x = -dE / Tv;
                if (x > -36.0 && rng_u01(&rng) < exp(x)) acc = 1;
            }
            if (acc) {
                sk_flip(n, J, s, h, &E, i);
                accepted++;
                if (E < best_E - eps) {
                    best_E = E;
                    memcpy(best_out, s, (size_t)n);
                    best_sweep = (uint64_t)(sw + 1);
                }
            }
        }
        if (((sw + 1) & 127) == 0) {
            E = sk_exact_eval(n, J, s, h);
            if (E < best_E - eps) {
                best_E = E;
                memcpy(best_out, s, (size_t)n);
                best_sweep = (uint64_t)(sw + 1);
            }
        }
    }

    /* Final zero-T greedy descent on best_out */
    memcpy(s, best_out, (size_t)n);
    E = sk_exact_eval(n, J, s, h);
    for (int pass = 0; pass < 32; pass++) {
        int moved = 0;
        for (int i = 0; i < n; i++) {
            if (2.0 * (double)s[i] * h[i] < -eps) {
                sk_flip(n, J, s, h, &E, i);
                moved = 1;
            }
        }
        if (!moved) break;
    }
    if (E < best_E - eps) {
        best_E = E;
        memcpy(best_out, s, (size_t)n);
    }

    *best_e_out = sk_exact_eval(n, J, best_out, NULL);
    if (stats_out) {
        stats_out[0] = proposals;
        stats_out[1] = accepted;
        stats_out[2] = best_sweep;
    }
    free(s); free(h); free(cur_heat);
    return 0;
}

/* =========================================================================
 * 2. Fast O(N)-Update SK Tabu Search + Pseudo-Gap Breakout Polish
 * ========================================================================= */
API int solve_sk_tabu(
    int n,
    const float *J,
    const int8_t *initial,
    int max_moves,
    int tenure_min,
    int tenure_max,
    int max_stagnation,
    uint64_t seed,
    int8_t *best_out,
    double *best_e_out
) {
    if (n < 2 || max_moves < 1 || !J || !initial || !best_out) return 1;
    int8_t *s = (int8_t *)malloc((size_t)n);
    double *h = (double *)malloc(sizeof(double) * (size_t)n);
    int *tabu_until = (int *)calloc((size_t)n, sizeof(int));
    if (!s || !h || !tabu_until) {
        free(s); free(h); free(tabu_until);
        return 2;
    }
    if (tenure_min < 2) tenure_min = 2;
    if (tenure_max < tenure_min) tenure_max = tenure_min;
    int tspan = tenure_max - tenure_min + 1;

    RNG rng = { seed ? seed : 1 };
    for (int k = 0; k < 4; k++) (void)rng_next(&rng);

    memcpy(s, initial, (size_t)n);
    double E = sk_exact_eval(n, J, s, h);
    double best_E = E;
    memcpy(best_out, s, (size_t)n);

    int stag = 0;
    const double eps = 1e-10;
    for (int mv = 1; mv <= max_moves; mv++) {
        double min_dE = 1e300;
        int chosen = -1;
        int start = rng_int(&rng, n);
        double asp = best_E - E - eps;

        for (int idx = 0; idx < n; idx++) {
            int i = start + idx;
            if (i >= n) i -= n;
            double dE = 2.0 * (double)s[i] * h[i];
            if (dE >= min_dE) continue;
            if (mv < tabu_until[i] && dE >= asp) continue;
            min_dE = dE;
            chosen = i;
        }
        if (chosen < 0) chosen = rng_int(&rng, n);

        sk_flip(n, J, s, h, &E, chosen);
        tabu_until[chosen] = mv + tenure_min + rng_int(&rng, tspan);

        if (E < best_E - eps) {
            best_E = E;
            memcpy(best_out, s, (size_t)n);
            stag = 0;
        } else {
            stag++;
            if (max_stagnation > 0 && stag >= max_stagnation) {
                /* Restart from best + kick low-stability pseudo-gap spins! */
                memcpy(s, best_out, (size_t)n);
                E = sk_exact_eval(n, J, s, h);
                int kick = (n / 30) + 3;
                if (kick > n / 4) kick = n / 4;
                for (int k = 0; k < kick; k++) {
                    /* Tournament of 4 picks lowest-stability spin (pseudo-gap kick!) */
                    int best_k = rng_int(&rng, n);
                    double best_g = 2.0 * (double)s[best_k] * h[best_k];
                    for (int t = 0; t < 3; t++) {
                        int cand = rng_int(&rng, n);
                        double cg = 2.0 * (double)s[cand] * h[cand];
                        if (cg < best_g) { best_g = cg; best_k = cand; }
                    }
                    sk_flip(n, J, s, h, &E, best_k);
                    tabu_until[best_k] = mv + tenure_min + rng_int(&rng, tspan);
                }
                stag = 0;
            }
        }
        if ((mv & 511) == 0) {
            E = sk_exact_eval(n, J, s, h);
            if (E < best_E - eps) {
                best_E = E;
                memcpy(best_out, s, (size_t)n);
                stag = 0;
            }
        }
    }

    *best_e_out = sk_exact_eval(n, J, best_out, NULL);
    free(s); free(h); free(tabu_until);
    return 0;
}

/* =========================================================================
 * 3. Consensus-Pinned Subspace Cavity Recombination (O(|D|^2) per sweep!)
 *    Pins consensus spins C = {i : A_i == B_i} at T = 0, folds them into an
 *    exact static cavity field h_ext[a] onto disagreeing subspace D (size K),
 *    and runs deep inhomogeneous-T SA strictly inside D!
 * ========================================================================= */
API int solve_sk_subspace_cavity(
    int n,
    const float *J,
    const int8_t *base_state,
    const int *sub_idx,      /* [K] indices in disagreeing subspace D */
    int K,
    const float *t_hot,
    const float *t_cold,
    int sweeps,
    uint64_t seed,
    int8_t *best_out,
    double *best_e_out
) {
    if (n < 2 || K < 2 || K > n || sweeps < 1 || !J || !base_state || !sub_idx || !best_out) return 1;

    int8_t *s_full = (int8_t *)malloc((size_t)n);
    int8_t *sd = (int8_t *)malloc((size_t)K);
    int8_t *best_sd = (int8_t *)malloc((size_t)K);
    float *Jd = (float *)malloc(sizeof(float) * (size_t)K * (size_t)K);
    double *h_ext = (double *)malloc(sizeof(double) * (size_t)K);
    double *hd = (double *)malloc(sizeof(double) * (size_t)K);
    uint8_t *in_D = (uint8_t *)calloc((size_t)n, 1);
    float *cur_heat = (float *)malloc(sizeof(float) * (size_t)K);
    if (!s_full || !sd || !best_sd || !Jd || !h_ext || !hd || !in_D || !cur_heat) {
        free(s_full); free(sd); free(best_sd); free(Jd); free(h_ext); free(hd); free(in_D); free(cur_heat);
        return 2;
    }

    memcpy(s_full, base_state, (size_t)n);
    for (int a = 0; a < K; a++) {
        in_D[sub_idx[a]] = 1;
        sd[a] = s_full[sub_idx[a]];
        cur_heat[a] = 0.5f;
    }

    /* Extract K x K submatrix Jd and exact static cavity field h_ext from pinned C */
    for (int a = 0; a < K; a++) {
        int ia = sub_idx[a];
        const float *row = J + (size_t)ia * (size_t)n;
        double ext = 0.0;
        for (int j = 0; j < n; j++) {
            if (!in_D[j]) ext += (double)row[j] * (double)s_full[j];
        }
        h_ext[a] = ext;
        float *drow = Jd + (size_t)a * (size_t)K;
        for (int b = 0; b < K; b++) {
            drow[b] = row[sub_idx[b]];
        }
    }

    /* Subspace energy: E_sub = -0.5 sum_a sd[a] * (Jd sd)_a - sum_a sd[a] * h_ext[a]
     * Total effective field on spin a is hd[a] = (Jd sd)_a + h_ext[a],
     * and exact flip gain is STILL dE_a = 2 * sd[a] * hd[a]! */
    double E_sub = 0.0;
    for (int a = 0; a < K; a++) {
        const float *drow = Jd + (size_t)a * (size_t)K;
        double inner = 0.0;
        for (int b = 0; b < K; b++) inner += (double)drow[b] * (double)sd[b];
        hd[a] = inner + h_ext[a];
        E_sub -= (double)sd[a] * (0.5 * inner + h_ext[a]);
    }
    double best_E_sub = E_sub;
    memcpy(best_sd, sd, (size_t)K);

    RNG rng = { seed ? seed : 1 };
    for (int k = 0; k < 4; k++) (void)rng_next(&rng);
    const double eps = 1e-11;

    for (int sw = 0; sw < sweeps; sw++) {
        if ((sw % 25) == 0) {
            double sa = 0.0;
            for (int a = 0; a < K; a++) sa += fabs(hd[a]);
            double sc = (sa / (double)K) + 1e-6;
            for (int a = 0; a < K; a++) {
                double st = ((double)sd[a] * hd[a]) / sc;
                cur_heat[a] = (float)(1.0 / (1.0 + exp(2.2 * (st - 0.55))));
            }
        }
        double th = (double)t_hot[sw];
        double tc = (double)t_cold[sw];
        double dt = th - tc;
        int rev = (sw & 1);
        for (int idx = 0; idx < K; idx++) {
            int a = rev ? (K - 1 - idx) : idx;
            double dE = 2.0 * (double)sd[a] * hd[a];
            double Tv = tc + dt * (double)cur_heat[a];
            int acc = 0;
            if (dE < -eps) acc = 1;
            else if (Tv > 1e-7) {
                double x = -dE / Tv;
                if (x > -36.0 && rng_u01(&rng) < exp(x)) acc = 1;
            }
            if (acc) {
                E_sub += dE;
                int8_t s_new = (int8_t)(-sd[a]);
                sd[a] = s_new;
                double c = 2.0 * (double)s_new;
                const float *drow = Jd + (size_t)a * (size_t)K;
                for (int b = 0; b < K; b++) hd[b] += c * (double)drow[b];
                if (E_sub < best_E_sub - eps) {
                    best_E_sub = E_sub;
                    memcpy(best_sd, sd, (size_t)K);
                }
            }
        }
    }

    /* Write back best subspace spins and run full-N exact greedy polish + verification */
    for (int a = 0; a < K; a++) s_full[sub_idx[a]] = best_sd[a];
    double *h_full = (double *)malloc(sizeof(double) * (size_t)n);
    if (h_full) {
        double Ef = sk_exact_eval(n, J, s_full, h_full);
        for (int pass = 0; pass < 16; pass++) {
            int moved = 0;
            for (int i = 0; i < n; i++) {
                if (2.0 * (double)s_full[i] * h_full[i] < -eps) {
                    sk_flip(n, J, s_full, h_full, &Ef, i);
                    moved = 1;
                }
            }
            if (!moved) break;
        }
        free(h_full);
    }
    memcpy(best_out, s_full, (size_t)n);
    *best_e_out = sk_exact_eval(n, J, best_out, NULL);

    free(s_full); free(sd); free(best_sd); free(Jd); free(h_ext); free(hd); free(in_D); free(cur_heat);
    return 0;
}

/* =========================================================================
 * 4. Boettcher (2005 PRL) tau-Extremal Optimization (tau-EO) for SK
 *    Exact O(N)-per-step 128-bin rank-ordered fitness selection with
 *    P(rank = k) ~ k^{-tau} (Boettcher optimal tau = 1.15 for SK).
 * ========================================================================= */
API int solve_sk_tau_eo(
    int n,
    const float *J,
    const int8_t *initial,
    int max_steps,
    double tau,
    uint64_t seed,
    int8_t *best_out,
    double *best_e_out
) {
    if (n < 2 || max_steps < 1 || !J || !initial || !best_out) return 1;
    int8_t *s = (int8_t *)malloc((size_t)n);
    double *h = (double *)malloc(sizeof(double) * (size_t)n);
    double *cdf = (double *)malloc(sizeof(double) * (size_t)n);
    int *bin_of = (int *)malloc(sizeof(int) * (size_t)n);
    if (!s || !h || !cdf || !bin_of) {
        free(s); free(h); free(cdf); free(bin_of);
        return 2;
    }

    double tot = 0.0;
    for (int k = 0; k < n; k++) {
        tot += pow((double)(k + 1), -tau);
        cdf[k] = tot;
    }
    for (int k = 0; k < n; k++) cdf[k] /= tot;

    RNG rng = { seed ? seed : 1 };
    for (int k = 0; k < 4; k++) (void)rng_next(&rng);

    memcpy(s, initial, (size_t)n);
    double E = sk_exact_eval(n, J, s, h);
    double best_E = E;
    memcpy(best_out, s, (size_t)n);

    enum { NBINS = 128 };
    int counts[NBINS];
    const double eps = 1e-10;

    for (int st = 1; st <= max_steps; st++) {
        /* 1. Draw target rank k in [0, n-1] from P(k) ~ (k+1)^{-tau} via binary search */
        double u = rng_u01(&rng);
        int lo = 0, hi = n - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (cdf[mid] < u) lo = mid + 1;
            else hi = mid;
        }
        int target_rank = lo;

        /* 2. O(N) min/max stability and 128-bin histogram */
        double fmin = 1e300, fmax = -1e300;
        for (int i = 0; i < n; i++) {
            double fit = (double)s[i] * h[i];
            if (fit < fmin) fmin = fit;
            if (fit > fmax) fmax = fit;
        }
        double inv_span = (fmax > fmin + 1e-12) ? ((double)(NBINS - 1) / (fmax - fmin)) : 0.0;
        memset(counts, 0, sizeof(counts));
        for (int i = 0; i < n; i++) {
            double fit = (double)s[i] * h[i];
            int b = (int)((fit - fmin) * inv_span);
            if (b < 0) b = 0;
            if (b >= NBINS) b = NBINS - 1;
            bin_of[i] = b;
            counts[b]++;
        }

        /* 3. Locate bin containing target_rank and pick uniformly among spins in that bin */
        int acc = 0, chosen_bin = NBINS - 1;
        for (int b = 0; b < NBINS; b++) {
            acc += counts[b];
            if (acc > target_rank) { chosen_bin = b; break; }
        }
        int pick_in_bin = rng_int(&rng, counts[chosen_bin] > 0 ? counts[chosen_bin] : 1);
        int chosen = 0, seen = 0;
        for (int i = 0; i < n; i++) {
            if (bin_of[i] == chosen_bin) {
                if (seen == pick_in_bin) { chosen = i; break; }
                seen++;
            }
        }

        sk_flip(n, J, s, h, &E, chosen);
        if (E < best_E - eps) {
            best_E = E;
            memcpy(best_out, s, (size_t)n);
        }
        if ((st & 1023) == 0) {
            E = sk_exact_eval(n, J, s, h);
            if (E < best_E - eps) {
                best_E = E;
                memcpy(best_out, s, (size_t)n);
            }
        }
    }

    /* Final greedy 0-T polish on best_out */
    memcpy(s, best_out, (size_t)n);
    E = sk_exact_eval(n, J, s, h);
    for (int pass = 0; pass < 16; pass++) {
        int moved = 0;
        for (int i = 0; i < n; i++) {
            if (2.0 * (double)s[i] * h[i] < -eps) {
                sk_flip(n, J, s, h, &E, i);
                moved = 1;
            }
        }
        if (!moved) break;
    }
    if (E < best_E - eps) {
        best_E = E;
        memcpy(best_out, s, (size_t)n);
    }

    *best_e_out = sk_exact_eval(n, J, best_out, NULL);
    free(s); free(h); free(cdf); free(bin_of);
    return 0;
}
