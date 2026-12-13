/*
 * High-Performance C99 RHS & RK2 Kernel for 7-Equation 3D Cylindrical Compressible
 * Navier-Stokes + Exact 3-Species van der Waals One-Fluid Peng-Robinson (1976) EOS
 * + Conserved Distributed Outer-Wall Acoustic Liner (Backing-Cavity Array):
 *
 *   - Conserved PDE fields (NVAR = 7):
 *       rho, rho*u, rho*v, r*rho*w, E, rho*Y1 (CH4 fuel), rho*Y2 (O2 oxidizer)
 *       with Y3 = 1 - Y1 - Y2 (combustion products).
 *   - Exact 3-species van der Waals one-fluid Peng-Robinson cubic EOS:
 *       M_m(Y) = (sum_i Y_i / M_i)^(-1), X_i = M_m * Y_i / M_i, R_m = R_u / M_m
 *       cv_ig,m(Y) = sum_i Y_i * cv_ig,i
 *       b_m(Y) = (sum_i X_i * b_mol,i) / M_m
 *       a_m(T, Y) = [A0_mol(X) - 2*A1_mol(X)*sqrt(T) + A2_mol(X)*T] / M_m^2
 *         where sqrt(a_mol,i(T)) = a0_i - a1_i*sqrt(T),
 *         A_k_mol(X) = sum_{i,j} X_i X_j (1 - k_{ij}) * sym_k(a0, a1).
 *     Because a_m(T, Y) is EXACTLY quadratic in s = sqrt(T), BOTH:
 *       e(rho, T, Y) -> T   AND   p(rho, T, Y) -> T
 *     invert in EXACT CLOSED FORM via a single quadratic formula (zero Newton loops!).
 *   - Exact partial-specific enthalpy diffusion flux q_diff = sum_i h_i J_i
 *     derived from the exact molar Helmholtz free energy (Euler identity ~1e-15).
 *   - Bit-exact reduction (0.00e+00) to ideal gas when is_ideal = 1, and exact
 *     reduction to Entry 023 single-component PR when all 3 species match and k_ij = 0.
 *   - Exact 2D Newton multi-species PR isentropic inlet per radial ring j (supporting
 *     arbitrary radial fuel-film stratification Y1_in(r), Y2_in(r) with matched global Phi).
 *   - Smooth harmonic-mean stoichiometric bimolecular Arrhenius kinetics:
 *       nu1*F + nu2*O -> P,  R_hm = 2*(Y1/nu1)*(Y2/nu2) / (Y1/nu1 + Y2/nu2 + 1e-12)
 *     Conserves mixture fraction Z_mix = (nu2*Y1 - nu1*Y2 + nu1) and E + (Q_c/nu1)*rho*Y1.
 *   - Exact conserved distributed outer-wall acoustic liner (5 states per (i,k) cell:
 *     rho_L, rhoE_L, rhoY1_L, rhoY2_L, q_L) using the exact same multi-species PR EOS
 *     with donor-cell enthalpy/species exchange (exact ~1e-16 mass, species, L_z, and
 *     total energy conservation + exact cylindrical lined-duct Cremer EP linear limit!).
 *   - 6 thermodynamic diagnostic counters:
 *     [0]=spinodal (dp/drho<=0), [1]=subcrit_dome, [2]=p_clamp, [3]=c2_clamp,
 *     [4]=T_clamp, [5]=alpha_neg (sqrt(T/Tc_i) >= 1 + 1/kap_i).
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define R_UNIV  1.0
#define P_BAR   0.80
#define T_B     0.80
#define PR_VAL  0.72
#define SC_VAL  0.72
#define NVAR    7
#define NLINER  5
#define SQRT2   1.41421356237309504880

static inline double dmax(double a, double b) { return a > b ? a : b; }
static inline double dmin(double a, double b) { return a < b ? a : b; }
static inline double dclip(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline double tvd_limit(double a, double b, int lim_id) {
    double ab = a * b;
    if (ab <= 0.0) return 0.0;
    if (lim_id == 1) {
        return (a > 0.0) ? dmin(a, b) : dmax(a, b);
    } else if (lim_id == 2) {
        return ab * (a + b) / (a * a + b * b + 1e-30);
    }
    return 2.0 * ab / (a + b);
}

/* =========================================================================
 * Multi-Species 3-Component Peng-Robinson EOS Struct & Primitives
 * ========================================================================= */

typedef struct {
    int is_ideal;
    double M[3];
    double inv_M[3];
    double cv_ig[3];
    double Tc[3];
    double pc[3];
    double kap[3];
    double ac_mol[3];
    double b_mol[3];
    double a0[3];      /* sqrt(ac_mol) * (1 + kap) */
    double a1[3];      /* sqrt(ac_mol) * kap / sqrt(Tc) */
    double omK[3][3];  /* 1 - k_{ij} */
    double M0[3][3], M1[3][3], M2[3][3]; /* precomputed symmetric mixing matrices */
    double b_max_mass;  /* max_i(b_mol[i] / M[i]) for fast clamp guard */
    double T_alpha_lim; /* min_i Tc_i * (1 + 1/kap_i)^2 */
    double Tc_env_max;  /* Heidemann-Khalil true mixture critical T bound */
    double pc_env_max;  /* Heidemann-Khalil true mixture critical p bound */
    double nu1, nu2;    /* mass stoichiometric fractions (0.20, 0.80) */
} MultiPREOS;

typedef struct {
    double Mm, Rm, cv_ig, bm, bm_mol;
    double A0, A1, A2;           /* mass-specific: mol / Mm^2 */
    double A0_mol, A1_mol, A2_mol;
    double X[3];
} MixParams;

static inline void mspr_init_eos(
    MultiPREOS *eos, int is_ideal,
    const double M[3], const double cv_ig[3],
    const double Tc[3], const double pc[3], const double om[3],
    const double kij[9], double nu1, double nu2
) {
    eos->is_ideal = is_ideal;
    eos->nu1 = nu1;
    eos->nu2 = nu2;
    eos->T_alpha_lim = 1e30;
    eos->b_max_mass = 0.0;
    eos->Tc_env_max = 0.0;
    eos->pc_env_max = 0.0;
    for (int i = 0; i < 3; i++) {
        eos->M[i] = M[i];
        eos->inv_M[i] = 1.0 / M[i];
        eos->cv_ig[i] = cv_ig[i];
        eos->Tc[i] = Tc[i];
        eos->pc[i] = pc[i];
        if (!is_ideal) {
            if (Tc[i] > eos->Tc_env_max) eos->Tc_env_max = Tc[i];
            if (pc[i] > eos->pc_env_max) eos->pc_env_max = pc[i];
        }
        if (is_ideal) {
            eos->kap[i] = 0.0;
            eos->ac_mol[i] = 0.0;
            eos->b_mol[i] = 0.0;
            eos->a0[i] = 0.0;
            eos->a1[i] = 0.0;
        } else {
            double kap = 0.37464 + 1.54226 * om[i] - 0.26992 * om[i] * om[i];
            double ac = 0.4572355289213822 * (R_UNIV * R_UNIV) * (Tc[i] * Tc[i]) / pc[i];
            double bm = 0.0777960739038885 * R_UNIV * Tc[i] / pc[i];
            double sa = sqrt(ac);
            eos->kap[i] = kap;
            eos->ac_mol[i] = ac;
            eos->b_mol[i] = bm;
            eos->a0[i] = sa * (1.0 + kap);
            eos->a1[i] = sa * kap / sqrt(Tc[i]);
            double bmm = bm / M[i];
            if (bmm > eos->b_max_mass) eos->b_max_mass = bmm;
            double tlim = Tc[i] * (1.0 + 1.0 / dmax(kap, 1e-12)) * (1.0 + 1.0 / dmax(kap, 1e-12));
            if (tlim < eos->T_alpha_lim) eos->T_alpha_lim = tlim;
        }
        for (int j = 0; j < 3; j++) {
            eos->omK[i][j] = 1.0 - kij[i * 3 + j];
        }
    }
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double w = eos->omK[i][j];
            eos->M0[i][j] = w * eos->a0[i] * eos->a0[j];
            eos->M1[i][j] = w * 0.5 * (eos->a0[i] * eos->a1[j] + eos->a1[i] * eos->a0[j]);
            eos->M2[i][j] = w * eos->a1[i] * eos->a1[j];
        }
    }
}

static inline void mspr_clamp_Y(double y1_in, double y2_in, double Y[3]) {
    double y1 = dclip(y1_in, 0.0, 1.0);
    double y2 = dclip(y2_in, 0.0, 1.0);
    double s12 = y1 + y2;
    if (s12 > 1.0) {
        double inv = 1.0 / s12;
        y1 *= inv;
        y2 *= inv;
    }
    Y[0] = y1;
    Y[1] = y2;
    Y[2] = dmax(0.0, 1.0 - y1 - y2);
}

static inline void mspr_mix_params(const double Y[3], const MultiPREOS *eos, MixParams *mp) {
    double n0 = Y[0] * eos->inv_M[0];
    double n1 = Y[1] * eos->inv_M[1];
    double n2 = Y[2] * eos->inv_M[2];
    double ntot = n0 + n1 + n2;
    double Mm = 1.0 / ntot;
    mp->Mm = Mm;
    mp->Rm = R_UNIV * ntot;
    mp->cv_ig = Y[0] * eos->cv_ig[0] + Y[1] * eos->cv_ig[1] + Y[2] * eos->cv_ig[2];
    double X0 = n0 * Mm, X1 = n1 * Mm, X2 = n2 * Mm;
    mp->X[0] = X0; mp->X[1] = X1; mp->X[2] = X2;

    if (eos->is_ideal) {
        mp->bm_mol = 0.0; mp->bm = 0.0;
        mp->A0_mol = 0.0; mp->A1_mol = 0.0; mp->A2_mol = 0.0;
        mp->A0 = 0.0; mp->A1 = 0.0; mp->A2 = 0.0;
        return;
    }

    double bm_mol = X0 * eos->b_mol[0] + X1 * eos->b_mol[1] + X2 * eos->b_mol[2];
    mp->bm_mol = bm_mol;
    mp->bm = bm_mol * ntot;

    /* Unrolled symmetric 3x3 quadratic forms (zero branches!) */
    double x00 = X0 * X0, x11 = X1 * X1, x22 = X2 * X2;
    double x01 = 2.0 * X0 * X1, x02 = 2.0 * X0 * X2, x12 = 2.0 * X1 * X2;
    double A0m = x00 * eos->M0[0][0] + x11 * eos->M0[1][1] + x22 * eos->M0[2][2]
               + x01 * eos->M0[0][1] + x02 * eos->M0[0][2] + x12 * eos->M0[1][2];
    double A1m = x00 * eos->M1[0][0] + x11 * eos->M1[1][1] + x22 * eos->M1[2][2]
               + x01 * eos->M1[0][1] + x02 * eos->M1[0][2] + x12 * eos->M1[1][2];
    double A2m = x00 * eos->M2[0][0] + x11 * eos->M2[1][1] + x22 * eos->M2[2][2]
               + x01 * eos->M2[0][1] + x02 * eos->M2[0][2] + x12 * eos->M2[1][2];
    mp->A0_mol = A0m; mp->A1_mol = A1m; mp->A2_mol = A2m;
    double inv_Mm2 = ntot * ntot;
    mp->A0 = A0m * inv_Mm2;
    mp->A1 = A1m * inv_Mm2;
    mp->A2 = A2m * inv_Mm2;
}

static inline double mspr_K1(double rho, double bm) {
    double br = bm * rho;
    if (br < 1e-12) return rho;
    double num = 1.0 + (1.0 + SQRT2) * br;
    double den = 1.0 + (1.0 - SQRT2) * br;
    return log(num / den) / (2.0 * SQRT2 * bm);
}

static inline double mspr_e_from_rho_T(double rho, double T, const MixParams *mp, int is_ideal) {
    if (is_ideal) return mp->cv_ig * T;
    double r_s = dmin(dmax(rho, 1e-10), 0.96 / mp->bm);
    double T_s = dmax(T, 1e-4);
    double K1 = mspr_K1(r_s, mp->bm);
    return mp->cv_ig * T_s + (mp->A1 * sqrt(T_s) - mp->A0) * K1;
}

static inline double mspr_s_from_rho_T(double rho, double T, const MixParams *mp, int is_ideal) {
    double r_s = dmax(rho, 1e-10);
    double T_s = dmax(T, 1e-4);
    if (is_ideal) return mp->cv_ig * log(T_s) - mp->Rm * log(r_s);
    double r_c = dmin(r_s, 0.96 / mp->bm);
    double ap = -mp->A1 / sqrt(T_s) + mp->A2;
    return mp->cv_ig * log(T_s) + mp->Rm * log(1.0 / r_c - mp->bm) + ap * mspr_K1(r_c, mp->bm);
}

static inline void mspr_props_from_rho_T(
    double rho, double T, const MixParams *mp, int is_ideal,
    double *p_out, double *e_out, double *c_out, double *cv_out, double *gam_gru_out
) {
    if (is_ideal) {
        double r_s = dmax(rho, 1e-10);
        double T_s = dmax(T, 1e-4);
        double p = r_s * mp->Rm * T_s;
        double gam = 1.0 + mp->Rm / mp->cv_ig;
        *p_out = p;
        *e_out = mp->cv_ig * T_s;
        *c_out = sqrt(gam * mp->Rm * T_s);
        if (cv_out) *cv_out = mp->cv_ig;
        if (gam_gru_out) *gam_gru_out = mp->Rm / mp->cv_ig;
        return;
    }
    double r_s = dmin(dmax(rho, 1e-10), 0.96 / mp->bm);
    double T_s = dmax(T, 1e-4);
    double sT = sqrt(T_s);
    double am = mp->A0 - 2.0 * mp->A1 * sT + mp->A2 * T_s;
    double ap = -mp->A1 / sT + mp->A2;
    double br = mp->bm * r_s;
    double omb = 1.0 - br;
    double D = 1.0 + 2.0 * br - br * br;
    double K1 = mspr_K1(r_s, mp->bm);
    double p = r_s * mp->Rm * T_s / omb - am * r_s * r_s / D;
    double e = mp->cv_ig * T_s + (mp->A1 * sT - mp->A0) * K1;
    double cv = mp->cv_ig + (mp->A1 / (2.0 * sT)) * K1;
    double dp_dT = r_s * mp->Rm / omb - ap * r_s * r_s / D;
    double dp_dr = mp->Rm * T_s / (omb * omb) - 2.0 * am * r_s * (1.0 + br) / (D * D);
    double c2 = dp_dr + (T_s / (r_s * r_s * cv)) * dp_dT * dp_dT;
    *p_out = p;
    *e_out = e;
    *c_out = sqrt(dmax(c2, 1e-8));
    if (cv_out) *cv_out = cv;
    if (gam_gru_out) *gam_gru_out = dp_dT / (r_s * cv);
}

/* Exact closed-form quadratic T(rho, p, Y) -> T, e, c (ZERO Newton iterations!) */
static inline void mspr_T_e_c_from_rho_p(
    double rho, double p, double y1, double y2, const MultiPREOS *eos,
    double *T_out, double *e_out, double *c_out, long long *diag
) {
    double Y[3];
    mspr_clamp_Y(y1, y2, Y);
    MixParams mp;
    mspr_mix_params(Y, eos, &mp);
    if (eos->is_ideal) {
        double r_s = dmax(rho, 1e-10);
        if (diag && p < 1e-10) diag[2]++;
        double p_s = dmax(p, 1e-10);
        double T = p_s / (r_s * mp.Rm);
        double gam = 1.0 + mp.Rm / mp.cv_ig;
        *T_out = T;
        *e_out = mp.cv_ig * T;
        *c_out = sqrt(gam * p_s / r_s);
        return;
    }
    double r_s = dmin(dmax(rho, 1e-10), 0.96 / mp.bm);
    if (diag && p < 1e-10) diag[2]++;
    double p_s = dmax(p, 1e-10);
    double br = mp.bm * r_s;
    double omb = 1.0 - br;
    double inv_omb = 1.0 / omb;
    double D = 1.0 + 2.0 * br - br * br;
    double inv_D = 1.0 / D;
    double r2_D = (r_s * r_s) * inv_D;

    double Aq = r_s * mp.Rm * inv_omb - r2_D * mp.A2;
    double Bq = 2.0 * r2_D * mp.A1;
    double Cq = -(p_s + r2_D * mp.A0);
    double disc = dmax(Bq * Bq - 4.0 * Aq * Cq, 0.0);
    double sT = (-2.0 * Cq) / (Bq + sqrt(disc));
    double T = sT * sT;
    if (T < 1e-4) {
        if (diag) diag[4]++;
        T = 1e-4; sT = 1e-2;
    }
    if (diag && T >= eos->T_alpha_lim) diag[5]++;

    double am = mp.A0 - 2.0 * mp.A1 * sT + mp.A2 * T;
    double ap = -mp.A1 / sT + mp.A2;
    double K1 = mspr_K1(r_s, mp.bm);
    double e_val = mp.cv_ig * T + (mp.A1 * sT - mp.A0) * K1;
    double cv = mp.cv_ig + (mp.A1 / (2.0 * sT)) * K1;
    double dp_dT = r_s * mp.Rm * inv_omb - ap * r2_D;
    double dp_dr = mp.Rm * T * (inv_omb * inv_omb) - 2.0 * am * r_s * (1.0 + br) * (inv_D * inv_D);
    double c2 = dp_dr + (T / (r_s * r_s * cv)) * dp_dT * dp_dT;
    if (diag && c2 < 1e-8) diag[3]++;

    *T_out = T;
    *e_out = e_val;
    *c_out = sqrt(dmax(c2, 1e-8));
}

/* Exact closed-form quadratic T(rho, e, Y) -> p, T, c, cv (ZERO Newton iterations!) */
static inline void mspr_p_T_c_from_rho_e(
    double rho, double e, double y1, double y2, const MultiPREOS *eos,
    double *p_out, double *T_out, double *c_out, double *cv_out, long long *diag
) {
    double Y[3];
    mspr_clamp_Y(y1, y2, Y);
    MixParams mp;
    mspr_mix_params(Y, eos, &mp);
    if (eos->is_ideal) {
        double r_s = dmax(rho, 1e-10);
        double T = e / mp.cv_ig;
        if (T < 1e-4) { if (diag) diag[4]++; T = 1e-4; }
        double p_raw = r_s * mp.Rm * T;
        if (diag && p_raw < 1e-10) diag[2]++;
        double p = dmax(p_raw, 1e-10);
        double gam = 1.0 + mp.Rm / mp.cv_ig;
        *p_out = p;
        *T_out = T;
        *c_out = sqrt(gam * p / r_s);
        if (cv_out) *cv_out = mp.cv_ig;
        return;
    }
    double r_s = dmin(dmax(rho, 1e-10), 0.96 / mp.bm);
    double K1 = mspr_K1(r_s, mp.bm);

    /* Exact quadratic in sT = sqrt(T): cv_ig*sT^2 + (A1*K1)*sT - (e + A0*K1) = 0 */
    double Aq = mp.cv_ig;
    double Bq = mp.A1 * K1;
    double rhs_e = e + mp.A0 * K1;
    double T, sT;
    if (rhs_e <= 1e-8) {
        if (diag) diag[4]++;
        T = 1e-4; sT = 1e-2;
    } else {
        double disc = Bq * Bq + 4.0 * Aq * rhs_e;
        sT = (2.0 * rhs_e) / (Bq + sqrt(disc));
        T = sT * sT;
        if (T < 1e-4) {
            if (diag) diag[4]++;
            T = 1e-4; sT = 1e-2;
        }
    }
    if (diag && T >= eos->T_alpha_lim) diag[5]++;

    double br = mp.bm * r_s;
    double omb = 1.0 - br;
    double inv_omb = 1.0 / omb;
    double D = 1.0 + 2.0 * br - br * br;
    double inv_D = 1.0 / D;
    double r2_D = (r_s * r_s) * inv_D;
    double am = mp.A0 - 2.0 * mp.A1 * sT + mp.A2 * T;
    double ap = -mp.A1 / sT + mp.A2;
    double p_v = r_s * mp.Rm * T * inv_omb - am * r2_D;
    double cv_v = mp.cv_ig + (mp.A1 / (2.0 * sT)) * K1;
    double dp_dT = r_s * mp.Rm * inv_omb - ap * r2_D;
    double dp_dr = mp.Rm * T * (inv_omb * inv_omb) - 2.0 * am * r_s * (1.0 + br) * (inv_D * inv_D);
    double c2 = dp_dr + (T / (r_s * r_s * cv_v)) * dp_dT * dp_dT;

    if (diag) {
        if (dp_dr <= 0.0) diag[0]++;
        double Tc_mix = dmax(mp.X[0] * eos->Tc[0] + mp.X[1] * eos->Tc[1] + mp.X[2] * eos->Tc[2], eos->Tc_env_max);
        double pc_mix = dmax(mp.X[0] * eos->pc[0] + mp.X[1] * eos->pc[1] + mp.X[2] * eos->pc[2], eos->pc_env_max);
        if (T < Tc_mix && p_v < pc_mix) diag[1]++;
        if (p_v < 1e-10) diag[2]++;
        if (c2 < 1e-8) diag[3]++;
    }

    *p_out = dmax(p_v, 1e-10);
    *T_out = T;
    *c_out = sqrt(dmax(c2, 1e-8));
    if (cv_out) *cv_out = cv_v;
}

/* Exact partial-specific enthalpies h_i(rho, T, Y) for Fickian enthalpy diffusion */
static inline void mspr_partial_enthalpies(
    double rho, double T, double y1, double y2, const MultiPREOS *eos, double h_out[3]
) {
    if (eos->is_ideal) {
        double T_s = dmax(T, 1e-4);
        for (int i = 0; i < 3; i++) {
            h_out[i] = (eos->cv_ig[i] + R_UNIV * eos->inv_M[i]) * T_s;
        }
        return;
    }
    double Y[3];
    mspr_clamp_Y(y1, y2, Y);
    MixParams mp;
    mspr_mix_params(Y, eos, &mp);
    double r_s = dmin(dmax(rho, 1e-10), 0.96 / mp.bm);
    double T_s = dmax(T, 1e-4);
    double sT = sqrt(T_s);
    double br = mp.bm * r_s;
    double omb = 1.0 - br;
    double inv_omb = 1.0 / omb;
    double D = 1.0 + 2.0 * br - br * br;
    double inv_D = 1.0 / D;

    double am = mp.A0 - 2.0 * mp.A1 * sT + mp.A2 * T_s;
    double ap = -mp.A1 / sT + mp.A2;
    double r2_D = (r_s * r_s) * inv_D;
    double dp_dT = r_s * mp.Rm * inv_omb - ap * r2_D;
    double dp_dr = mp.Rm * T_s * (inv_omb * inv_omb) - 2.0 * am * r_s * (1.0 + br) * (inv_D * inv_D);
    double denom_v = r_s * dmax(dp_dr, 1e-8);

    double c_mol = r_s / mp.Mm;
    double K1_mol = mspr_K1(c_mol, mp.bm_mol);
    double dphi_dB_n2 = (br < 1e-8) ? (-c_mol * c_mol * (1.0 - 4.0 * br)) : ((c_mol * inv_D - K1_mol) / mp.bm_mol);
    double am_mol = mp.A0_mol - 2.0 * mp.A1_mol * sT + mp.A2_mol * T_s;
    double g_mol = mp.A1_mol * sT - mp.A0_mol;

    double s0[3] = {0.0, 0.0, 0.0}, s1[3] = {0.0, 0.0, 0.0};
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double xj_k = mp.X[j] * eos->omK[i][j];
            s0[i] += xj_k * eos->a0[j];
            s1[i] += xj_k * eos->a1[j];
        }
    }
    for (int i = 0; i < 3; i++) {
        double dA0_ni = 2.0 * eos->a0[i] * s0[i];
        double dA1_ni = eos->a0[i] * s1[i] + eos->a1[i] * s0[i];
        double dA2_ni = 2.0 * eos->a1[i] * s1[i];
        double dUres_dni = (dA1_ni * sT - dA0_ni) * K1_mol + g_mol * dphi_dB_n2 * eos->b_mol[i];
        double e_mol_i = eos->M[i] * eos->cv_ig[i] * T_s + dUres_dni;
        double da_ni_mol = dA0_ni - 2.0 * dA1_ni * sT + dA2_ni * T_s;
        double dp_dni_V = R_UNIV * T_s * inv_omb
                        + c_mol * R_UNIV * T_s * eos->b_mol[i] * (inv_omb * inv_omb)
                        - da_ni_mol * c_mol * inv_D
                        + 2.0 * am_mol * (c_mol * c_mol) * (1.0 - br) * eos->b_mol[i] * (inv_D * inv_D);
        double v_mol_bar = dp_dni_V / denom_v;
        h_out[i] = (e_mol_i + (T_s * dp_dT) * v_mol_bar) * eos->inv_M[i];
    }
}

/* Exact cubic solver for PR mixture density rho(p, T, Y) */
static inline double mspr_rho_from_p_T(double p, double T, const MixParams *mp, int is_ideal) {
    double p_s = dmax(p, 1e-10);
    double T_s = dmax(T, 1e-4);
    if (is_ideal) return p_s / (mp->Rm * T_s);
    double sT = sqrt(T_s);
    double am = mp->A0 - 2.0 * mp->A1 * sT + mp->A2 * T_s;
    double RT = mp->Rm * T_s;
    double A = am * p_s / (RT * RT);
    double B = mp->bm * p_s / RT;

    double c2 = -(1.0 - B);
    double c1 = A - 3.0 * B * B - 2.0 * B;
    double c0 = -(A * B - B * B - B * B * B);

    double q = (3.0 * c1 - c2 * c2) / 9.0;
    double r = (9.0 * c2 * c1 - 27.0 * c0 - 2.0 * c2 * c2 * c2) / 54.0;
    double disc = q * q * q + r * r;
    double Z = 1.0;
    if (disc >= 0.0) {
        double sd = sqrt(disc);
        Z = -c2 / 3.0 + cbrt(r + sd) + cbrt(r - sd);
    } else {
        double rho_t = sqrt(-q * q * q);
        double th = acos(dclip(r / rho_t, -1.0, 1.0));
        double sq = 2.0 * sqrt(-q);
        double z1 = -c2 / 3.0 + sq * cos(th / 3.0);
        double z2 = -c2 / 3.0 + sq * cos((th + 2.0 * M_PI) / 3.0);
        double z3 = -c2 / 3.0 + sq * cos((th + 4.0 * M_PI) / 3.0);
        Z = 1e30;
        if (z1 > B && z1 < Z) Z = z1;
        if (z2 > B && z2 < Z) Z = z2;
        if (z3 > B && z3 < Z) Z = z3;
        if (Z > 1e20) Z = dmax(dmax(z1, z2), z3);
    }
    for (int it = 0; it < 3; it++) {
        double f = ((Z + c2) * Z + c1) * Z + c0;
        double df = (3.0 * Z + 2.0 * c2) * Z + c1;
        if (fabs(df) > 1e-14) Z -= f / df;
    }
    Z = dmax(Z, B * 1.02);
    return p_s / (Z * RT);
}

/* Exact 2D Newton multi-species PR isentropic inlet at fixed ring composition Y_in */
static inline void mspr_isentropic_inlet(
    double p_in, double T_in0, double rho_in0, const MixParams *mp, int is_ideal,
    double *rho_out, double *T_out, double *e_out
) {
    if (is_ideal) {
        double gam = 1.0 + mp->Rm / mp->cv_ig;
        double ri = rho_in0 * pow(p_in / P_BAR, 1.0 / gam);
        double Ti = p_in / (ri * mp->Rm);
        *rho_out = ri; *T_out = Ti; *e_out = mp->cv_ig * Ti;
        return;
    }
    double dp = p_in - P_BAR;
    double p_chk, e_chk, c0, cv0, G0;
    mspr_props_from_rho_T(rho_in0, T_in0, mp, 0, &p_chk, &e_chk, &c0, &cv0, &G0);
    double dTdp_0 = G0 * T_in0 / (rho_in0 * c0 * c0);
    double p_mid = P_BAR + 0.5 * dp;
    double T_mid = dmax(T_in0 + 0.5 * dp * dTdp_0, 0.05);
    double r_mid = mspr_rho_from_p_T(p_mid, T_mid, mp, 0);
    double c1, cv1, G1;
    mspr_props_from_rho_T(r_mid, T_mid, mp, 0, &p_chk, &e_chk, &c1, &cv1, &G1);
    double dTdp_1 = G1 * T_mid / (r_mid * c1 * c1);
    double T_i = dmax(T_in0 + dp * dTdp_1, 0.05);
    double r_i = mspr_rho_from_p_T(p_in, T_i, mp, 0);

    double s0 = mspr_s_from_rho_T(rho_in0, T_in0, mp, 0);
    double r_hi_lim = 0.96 / mp->bm;
    for (int it = 0; it < 10; it++) {
        double sT = sqrt(T_i);
        double am = mp->A0 - 2.0 * mp->A1 * sT + mp->A2 * T_i;
        double ap = -mp->A1 / sT + mp->A2;
        double br = mp->bm * r_i;
        double omb = 1.0 - br;
        double inv_omb = 1.0 / omb;
        double D = 1.0 + 2.0 * br - br * br;
        double inv_D = 1.0 / D;
        double r2_D = (r_i * r_i) * inv_D;
        double K1 = mspr_K1(r_i, mp->bm);

        double p_v = r_i * mp->Rm * T_i * inv_omb - am * r2_D;
        double s_v = mp->cv_ig * log(T_i) + mp->Rm * log(1.0 / r_i - mp->bm) + ap * K1;
        double F1 = p_v - p_in;
        double F2 = s_v - s0;
        if (fabs(F1) <= 1e-14 * dmax(p_in, 1.0) && fabs(F2) <= 1e-14 * mp->cv_ig) break;

        double cv_v = mp->cv_ig + (mp->A1 / (2.0 * sT)) * K1;
        double dp_dT = r_i * mp->Rm * inv_omb - ap * r2_D;
        double dp_dr = mp->Rm * T_i * (inv_omb * inv_omb) - 2.0 * am * r_i * (1.0 + br) * (inv_D * inv_D);
        double ds_dr = -dp_dT / (r_i * r_i);
        double ds_dT = cv_v / T_i;
        double det = dp_dr * ds_dT - dp_dT * ds_dr;
        if (fabs(det) <= 1e-18) break;
        double dr = -(ds_dT * F1 - dp_dT * F2) / det;
        double dT = -(-ds_dr * F1 + dp_dr * F2) / det;
        double step = 1.0;
        while (step > 1e-4 && (r_i + step * dr <= 1e-10 || r_i + step * dr >= r_hi_lim || T_i + step * dT <= 1e-4)) {
            step *= 0.5;
        }
        r_i = dmin(dmax(r_i + step * dr, 1e-10), r_hi_lim);
        T_i = dmax(T_i + step * dT, 1e-4);
        if (fabs(dr) <= 1e-14 * r_i && fabs(dT) <= 1e-14 * T_i) break;
    }
    *rho_out = r_i;
    *T_out = T_i;
    *e_out = mspr_e_from_rho_T(r_i, T_i, mp, 0);
}

/* Public diagnostic helper for Python Newton-isentrope and partial-enthalpy audit */
void ms_isentropic_inlet_c(
    int is_ideal, const double M[3], const double cv_ig[3],
    const double Tc[3], const double pc[3], const double om[3], const double kij[9],
    double p_in, double T_in0, double rho_in0, double y1, double y2,
    double *rho_out, double *T_out, double *e_out, double *ds_out
) {
    MultiPREOS eos;
    mspr_init_eos(&eos, is_ideal, M, cv_ig, Tc, pc, om, kij, 0.2, 0.8);
    double Y[3]; mspr_clamp_Y(y1, y2, Y);
    MixParams mp; mspr_mix_params(Y, &eos, &mp);
    mspr_isentropic_inlet(p_in, T_in0, rho_in0, &mp, is_ideal, rho_out, T_out, e_out);
    double s0 = mspr_s_from_rho_T(rho_in0, T_in0, &mp, is_ideal);
    double s1 = mspr_s_from_rho_T(*rho_out, *T_out, &mp, is_ideal);
    *ds_out = s1 - s0;
}

void ms_partial_enthalpies_c(
    int is_ideal, const double M[3], const double cv_ig[3],
    const double Tc[3], const double pc[3], const double om[3], const double kij[9],
    double rho, double T, double y1, double y2, double h_out[3]
) {
    MultiPREOS eos;
    mspr_init_eos(&eos, is_ideal, M, cv_ig, Tc, pc, om, kij, 0.2, 0.8);
    mspr_partial_enthalpies(rho, T, y1, y2, &eos, h_out);
}

/* =========================================================================
 * General Multi-Species Real-Gas 7-Variable HLLC Riemann Solver
 * ========================================================================= */

static inline void hllc_7var_mspr(
    double rL, double vnL, double vt1L, double vt2L, double pL, double y1L, double y2L,
    double rR, double vnR, double vt1R, double vt2R, double pR, double y1R, double y2R,
    const MultiPREOS *eos, double F[7], long long *diag
) {
    double TL, eL, cL, TR, eR, cR;
    mspr_T_e_c_from_rho_p(rL, pL, y1L, y2L, eos, &TL, &eL, &cL, diag);
    mspr_T_e_c_from_rho_p(rR, pR, y1R, y2R, eos, &TR, &eR, &cR, diag);
    (void)TL; (void)TR;
    double EL = rL * (eL + 0.5 * (vnL * vnL + vt1L * vt1L + vt2L * vt2L));
    double ER = rR * (eR + 0.5 * (vnR * vnR + vt1R * vt1R + vt2R * vt2R));

    double sL = dmin(vnL - cL, vnR - cR);
    double sR = dmax(vnL + cL, vnR + cR);
    double den = rL * (sL - vnL) - rR * (sR - vnR);
    if (fabs(den) <= 1e-14) den = 1e-14;
    double sS = (pR - pL + rL * vnL * (sL - vnL) - rR * vnR * (sR - vnR)) / den;

    if (sL >= 0.0) {
        F[0] = rL * vnL;
        F[1] = rL * vnL * vnL + pL;
        F[2] = rL * vnL * vt1L;
        F[3] = rL * vnL * vt2L;
        F[4] = vnL * (EL + pL);
    } else if (sS >= 0.0) {
        double FL0 = rL * vnL, FL1 = rL * vnL * vnL + pL, FL2 = rL * vnL * vt1L, FL3 = rL * vnL * vt2L, FL4 = vnL * (EL + pL);
        double dLS = (fabs(sL - sS) > 1e-14) ? (sL - sS) : 1e-14;
        double dLn = (fabs(sL - vnL) > 1e-14) ? (sL - vnL) : 1e-14;
        double fL = rL * (sL - vnL) / dLS;
        F[0] = FL0 + sL * (fL - rL);
        F[1] = FL1 + sL * (fL * sS - rL * vnL);
        F[2] = FL2 + sL * (fL * vt1L - rL * vt1L);
        F[3] = FL3 + sL * (fL * vt2L - rL * vt2L);
        F[4] = FL4 + sL * (fL * (EL / rL + (sS - vnL) * (sS + pL / (rL * dLn))) - EL);
    } else if (sR >= 0.0) {
        double FR0 = rR * vnR, FR1 = rR * vnR * vnR + pR, FR2 = rR * vnR * vt1R, FR3 = rR * vnR * vt2R, FR4 = vnR * (ER + pR);
        double dRS = (fabs(sR - sS) > 1e-14) ? (sR - sS) : 1e-14;
        double dRn = (fabs(sR - vnR) > 1e-14) ? (sR - vnR) : 1e-14;
        double fR = rR * (sR - vnR) / dRS;
        F[0] = FR0 + sR * (fR - rR);
        F[1] = FR1 + sR * (fR * sS - rR * vnR);
        F[2] = FR2 + sR * (fR * vt1R - rR * vt1R);
        F[3] = FR3 + sR * (fR * vt2R - rR * vt2R);
        F[4] = FR4 + sR * (fR * (ER / rR + (sS - vnR) * (sS + pR / (rR * dRn))) - ER);
    } else {
        F[0] = rR * vnR;
        F[1] = rR * vnR * vnR + pR;
        F[2] = rR * vnR * vt1R;
        F[3] = rR * vnR * vt2R;
        F[4] = vnR * (ER + pR);
    }
    double fm = F[0];
    if (fm >= 0.0) {
        F[5] = fm * y1L;
        F[6] = fm * y2L;
    } else {
        F[5] = fm * y1R;
        F[6] = fm * y2R;
    }
}

/* =========================================================================
 * Context Structure & Memory Management
 * ========================================================================= */

typedef struct {
    int nx, nr, nth;
    int mode;               /* 0=periodic_bump, 1=closed/quiescent, 2=straight, 3=bell_smooth */
    int outer_wall_noslip;
    int has_baffles;
    int baffle_noslip;
    int has_feed;
    int f_nl;
    int f_check_valve;
    int n_cav;
    int has_liner;
    int has_noise;
    int track_open_budget;
    int limiter_id;         /* 0=van_leer, 1=minmod, 2=van_albada */
    int use_hdiff;          /* 1=include exact partial-enthalpy diffusion sum_i h_i J_i */

    double M_c, dth, mu, k_th, D_f;
    double Q_c, Arxn, theta_a, n_rxn;
    double f_psi, f_tau_inj, p_face_base, A_in_tot;
    double cfl, noise_sigma, noise_t_off;

    MultiPREOS eos;

    /* Per-radial-ring inlet state (length nr) */
    double *in_T0, *in_rho0, *in_Y1, *in_Y2;
    MixParams *in_mp;

    const double *dx_c, *dx_f, *dx_span, *wL_xf, *wR_xf;
    const double *deta_c, *deta_f, *deta_span, *wL_ef, *wR_ef;
    const double *Rm, *V, *r_bar, *Sx, *r_xf, *Sm, *nxe, *nre, *r_ef;
    const double *S_th, *r_thf, *hoop, *eta_Rp_c, *eta_Rp_xf, *dn_wall;
    const double *dA_in, *p_in_base;

    const uint8_t *baffle_th_face;
    const uint8_t *baffle_slope_zero;

    const double *cav_Vk, *cav_wH, *cav_xiH, *cav_rnl, *cav_W;

    /* Distributed outer-wall acoustic liner arrays (length nx) */
    const uint8_t *liner_mask;
    const double *liner_sig, *liner_ell, *liner_ell_end, *liner_h, *liner_RL, *liner_CdL;

    /* Grazing-flow outer-wall liner impedance parameters (Entry 026) */
    double graz_cr;      /* Guess bias resistance coeff: dR_L = graz_cr * u_g */
    double graz_beta_l;  /* Rice/Guess end-correction washout: ell_end / (1 + beta_l * M_g^2) */
    int graz_j_lo, graz_j_hi;
    double *graz_w;      /* normalized area weights for j in [graz_j_lo, graz_j_hi] */

    const double *wf_noise, *noise_basis;

    /* Pre-allocated scratch buffers (zero allocation per step) */
    double *P;       /* 7 * nx * nr * nth */
    double *Px;      /* 7 * (nx+4) * nr * nth */
    double *Pe;      /* 7 * nx * (nr+4) * nth */
    double *T_c;     /* nx * nr * nth */
    double *c_c;     /* nx * nr * nth (local sound speed for grazing M_g) */
    double *Tx;      /* (nx+4) * nr * nth */
    double *Te;      /* nx * (nr+4) * nth */
    double *du_dr_c, *dv_dr_c, *dw_dr_c, *dT_dr_c, *dy1_dr_c, *dy2_dr_c;
    double *du_dx_c, *dv_dx_c, *dw_dx_c, *dT_dx_c, *dy1_dx_c, *dy2_dx_c;
    double *du_dt_c, *dv_dt_c, *dw_dt_c;
    double *port_flux, *p_in_face, *q_noise;
    double *u_g_tmp, *c_g_tmp; /* nx * nth scratch for grazing CFL guard */
    double *Q1, *R0, *R1;
    double *L1, *dL0, *dL1;  /* 5 * nx * nth */
    long long diag_counts[6]; /* [0]=spinodal, [1]=subcrit, [2]=p_clamp, [3]=c2_clamp, [4]=T_clamp, [5]=alpha_neg */
    long long cfl_guard_hits; /* in-block CFL clamps when fixed_dt > 0 */
} MultiLinerCtx;

static inline size_t IDX3(int i, int j, int k, int nr, int nth) {
    return ((size_t)i * nr + j) * nth + k;
}
static inline size_t IDX2(int i, int j, int n2) {
    return (size_t)i * n2 + j;
}

MultiLinerCtx *ms_create_ctx(
    int nx, int nr, int nth, int mode,
    int outer_wall_noslip, int has_baffles, int baffle_noslip,
    int has_feed, int f_nl, int f_check_valve, int n_cav,
    int has_liner, int has_noise, int track_open_budget,
    int limiter_id, int is_ideal, int use_hdiff,
    double M_c, double dth, double mu, double k_th, double D_f,
    const double sp_M[3], const double sp_cv_ig[3],
    const double sp_Tc[3], const double sp_pc[3], const double sp_om[3],
    const double sp_kij[9], double nu1, double nu2,
    const double *in_T0, const double *in_rho0, const double *in_Y1, const double *in_Y2,
    double Q_c, double Arxn, double theta_a, double n_rxn,
    double f_psi, double f_tau_inj, double p_face_base, double A_in_tot,
    double cfl, double noise_sigma, double noise_t_off,
    const double *dx_c, const double *dx_f, const double *dx_span, const double *wL_xf, const double *wR_xf,
    const double *deta_c, const double *deta_f, const double *deta_span, const double *wL_ef, const double *wR_ef,
    const double *Rm, const double *V, const double *r_bar, const double *Sx, const double *r_xf,
    const double *Sm, const double *nxe, const double *nre, const double *r_ef,
    const double *S_th, const double *r_thf, const double *hoop, const double *eta_Rp_c, const double *eta_Rp_xf, const double *dn_wall,
    const double *dA_in, const double *p_in_base,
    const uint8_t *baffle_th_face, const uint8_t *baffle_slope_zero,
    const double *cav_Vk, const double *cav_wH, const double *cav_xiH, const double *cav_rnl, const double *cav_W,
    const uint8_t *liner_mask, const double *liner_sig, const double *liner_ell,
    const double *liner_h, const double *liner_RL, const double *liner_CdL,
    const double *wf_noise, const double *noise_basis
) {
    MultiLinerCtx *c = (MultiLinerCtx *)calloc(1, sizeof(MultiLinerCtx));
    if (!c) return NULL;
    c->nx = nx; c->nr = nr; c->nth = nth; c->mode = mode;
    c->outer_wall_noslip = outer_wall_noslip;
    c->has_baffles = has_baffles; c->baffle_noslip = baffle_noslip;
    c->has_feed = has_feed; c->f_nl = f_nl; c->f_check_valve = f_check_valve;
    c->n_cav = n_cav; c->has_liner = has_liner; c->has_noise = has_noise;
    c->track_open_budget = track_open_budget; c->limiter_id = limiter_id;
    c->use_hdiff = use_hdiff;

    c->M_c = M_c; c->dth = dth; c->mu = mu; c->k_th = k_th; c->D_f = D_f;
    c->Q_c = Q_c; c->Arxn = Arxn; c->theta_a = theta_a; c->n_rxn = n_rxn;
    c->f_psi = f_psi; c->f_tau_inj = f_tau_inj; c->p_face_base = p_face_base; c->A_in_tot = A_in_tot;
    c->cfl = cfl; c->noise_sigma = noise_sigma; c->noise_t_off = noise_t_off;

    mspr_init_eos(&c->eos, is_ideal, sp_M, sp_cv_ig, sp_Tc, sp_pc, sp_om, sp_kij, nu1, nu2);

    c->in_T0   = (double *)malloc((size_t)nr * sizeof(double));
    c->in_rho0 = (double *)malloc((size_t)nr * sizeof(double));
    c->in_Y1   = (double *)malloc((size_t)nr * sizeof(double));
    c->in_Y2   = (double *)malloc((size_t)nr * sizeof(double));
    c->in_mp   = (MixParams *)malloc((size_t)nr * sizeof(MixParams));
    for (int j = 0; j < nr; j++) {
        c->in_T0[j] = in_T0[j];
        c->in_rho0[j] = in_rho0[j];
        c->in_Y1[j] = in_Y1[j];
        c->in_Y2[j] = in_Y2[j];
        double Y[3]; mspr_clamp_Y(in_Y1[j], in_Y2[j], Y);
        mspr_mix_params(Y, &c->eos, &c->in_mp[j]);
    }

    c->dx_c = dx_c; c->dx_f = dx_f; c->dx_span = dx_span; c->wL_xf = wL_xf; c->wR_xf = wR_xf;
    c->deta_c = deta_c; c->deta_f = deta_f; c->deta_span = deta_span; c->wL_ef = wL_ef; c->wR_ef = wR_ef;
    c->Rm = Rm; c->V = V; c->r_bar = r_bar; c->Sx = Sx; c->r_xf = r_xf;
    c->Sm = Sm; c->nxe = nxe; c->nre = nre; c->r_ef = r_ef;
    c->S_th = S_th; c->r_thf = r_thf; c->hoop = hoop; c->eta_Rp_c = eta_Rp_c; c->eta_Rp_xf = eta_Rp_xf; c->dn_wall = dn_wall;
    c->dA_in = dA_in; c->p_in_base = p_in_base;
    c->baffle_th_face = baffle_th_face; c->baffle_slope_zero = baffle_slope_zero;
    c->cav_Vk = cav_Vk; c->cav_wH = cav_wH; c->cav_xiH = cav_xiH; c->cav_rnl = cav_rnl; c->cav_W = cav_W;
    c->liner_mask = liner_mask; c->liner_sig = liner_sig; c->liner_ell = liner_ell;
    c->liner_h = liner_h; c->liner_RL = liner_RL; c->liner_CdL = liner_CdL;
    c->wf_noise = wf_noise; c->noise_basis = noise_basis;

    size_t ncell = (size_t)nx * nr * nth;
    size_t n_rt  = (size_t)nr * nth;
    size_t n_xt  = (size_t)nx * nth;
    c->P   = (double *)malloc(NVAR * ncell * sizeof(double));
    c->Px  = (double *)malloc(NVAR * (size_t)(nx + 4) * n_rt * sizeof(double));
    c->Pe  = (double *)malloc(NVAR * (size_t)nx * (nr + 4) * nth * sizeof(double));
    c->T_c = (double *)malloc(ncell * sizeof(double));
    c->c_c = (double *)malloc(ncell * sizeof(double));
    c->Tx  = (double *)malloc((size_t)(nx + 4) * n_rt * sizeof(double));
    c->Te  = (double *)malloc((size_t)nx * (nr + 4) * nth * sizeof(double));

    c->du_dr_c  = (double *)malloc(ncell * sizeof(double));
    c->dv_dr_c  = (double *)malloc(ncell * sizeof(double));
    c->dw_dr_c  = (double *)malloc(ncell * sizeof(double));
    c->dT_dr_c  = (double *)malloc(ncell * sizeof(double));
    c->dy1_dr_c = (double *)malloc(ncell * sizeof(double));
    c->dy2_dr_c = (double *)malloc(ncell * sizeof(double));
    c->du_dx_c  = (double *)malloc(ncell * sizeof(double));
    c->dv_dx_c  = (double *)malloc(ncell * sizeof(double));
    c->dw_dx_c  = (double *)malloc(ncell * sizeof(double));
    c->dT_dx_c  = (double *)malloc(ncell * sizeof(double));
    c->dy1_dx_c = (double *)malloc(ncell * sizeof(double));
    c->dy2_dx_c = (double *)malloc(ncell * sizeof(double));
    c->du_dt_c  = (double *)malloc(ncell * sizeof(double));
    c->dv_dt_c  = (double *)malloc(ncell * sizeof(double));
    c->dw_dt_c  = (double *)malloc(ncell * sizeof(double));

    c->port_flux = (double *)calloc(n_rt, sizeof(double));
    c->p_in_face = (double *)calloc(n_rt, sizeof(double));
    c->q_noise   = (double *)calloc(n_rt, sizeof(double));
    c->u_g_tmp   = (double *)calloc(n_xt, sizeof(double));
    c->c_g_tmp   = (double *)calloc(n_xt, sizeof(double));
    c->graz_j_lo = 0; c->graz_j_hi = -1;
    c->graz_w    = NULL;
    c->liner_ell_end = NULL;
    c->Q1  = (double *)malloc(NVAR * ncell * sizeof(double));
    c->R0  = (double *)malloc(NVAR * ncell * sizeof(double));
    c->R1  = (double *)malloc(NVAR * ncell * sizeof(double));
    c->L1  = (double *)calloc(NLINER * n_xt, sizeof(double));
    c->dL0 = (double *)calloc(NLINER * n_xt, sizeof(double));
    c->dL1 = (double *)calloc(NLINER * n_xt, sizeof(double));
    return c;
}

void ms_free_ctx(MultiLinerCtx *c) {
    if (!c) return;
    free(c->in_T0); free(c->in_rho0); free(c->in_Y1); free(c->in_Y2); free(c->in_mp);
    free(c->P); free(c->Px); free(c->Pe);
    free(c->T_c); free(c->c_c); free(c->Tx); free(c->Te);
    free(c->du_dr_c); free(c->dv_dr_c); free(c->dw_dr_c); free(c->dT_dr_c); free(c->dy1_dr_c); free(c->dy2_dr_c);
    free(c->du_dx_c); free(c->dv_dx_c); free(c->dw_dx_c); free(c->dT_dx_c); free(c->dy1_dx_c); free(c->dy2_dx_c);
    free(c->du_dt_c); free(c->dv_dt_c); free(c->dw_dt_c);
    free(c->port_flux); free(c->p_in_face); free(c->q_noise);
    free(c->u_g_tmp); free(c->c_g_tmp); free(c->graz_w);
    free(c->Q1); free(c->R0); free(c->R1);
    free(c->L1); free(c->dL0); free(c->dL1);
    free(c);
}

void ms_reset_diag_c(MultiLinerCtx *c) {
    if (!c) return;
    for (int i = 0; i < 6; i++) c->diag_counts[i] = 0;
    c->cfl_guard_hits = 0;
}

void ms_get_diag_c(const MultiLinerCtx *c, long long out_6[6]) {
    if (!c || !out_6) return;
    for (int i = 0; i < 6; i++) out_6[i] = c->diag_counts[i];
}

long long ms_get_cfl_hits_c(const MultiLinerCtx *c) {
    return c ? c->cfl_guard_hits : 0;
}

void ms_set_crit_envelope_c(MultiLinerCtx *c, double Tc_env_max, double pc_env_max) {
    if (!c) return;
    c->eos.Tc_env_max = Tc_env_max;
    c->eos.pc_env_max = pc_env_max;
}

void ms_set_grazing_c(
    MultiLinerCtx *c,
    double graz_cr,
    double graz_beta_l,
    int graz_j_lo,
    int graz_j_hi,
    const double *graz_w,
    const double *liner_ell_end
) {
    if (!c) return;
    c->graz_cr = graz_cr;
    c->graz_beta_l = graz_beta_l;
    c->liner_ell_end = liner_ell_end;
    free(c->graz_w);
    c->graz_w = NULL;
    c->graz_j_lo = 0;
    c->graz_j_hi = -1;
    if (graz_w != NULL && graz_j_lo >= 0 && graz_j_hi >= graz_j_lo && graz_j_hi < c->nr) {
        int n_w = graz_j_hi - graz_j_lo + 1;
        c->graz_w = (double *)malloc((size_t)n_w * sizeof(double));
        if (c->graz_w) {
            memcpy(c->graz_w, graz_w, (size_t)n_w * sizeof(double));
            c->graz_j_lo = graz_j_lo;
            c->graz_j_hi = graz_j_hi;
        }
    }
}

/* =========================================================================
 * Full 7-Equation + Conserved Distributed Outer-Wall Liner RHS
 * ========================================================================= */

void ms_compute_rhs_c(
    MultiLinerCtx *c,
    const double *Q,
    const double *cav_Pc, const double *cav_qt,
    double m_inj_now,
    const double *L_state,
    const double *q_noise_step,
    double *res,
    double *dPc_out, double *dqt_out,
    double *dm_inj_out,
    double *dL_out,
    double *b_flux_out
) {
    const int nx = c->nx, nr = c->nr, nth = c->nth, mode = c->mode;
    const int lim_id = c->limiter_id;
    const size_t n_rt  = (size_t)nr * nth;
    const size_t n_xt  = (size_t)nx * nth;
    const size_t ncell = (size_t)nx * n_rt;
    const MultiPREOS *eos = &c->eos;

    double *P = c->P, *Px = c->Px, *Pe = c->Pe;
    double *T_c = c->T_c, *Tx = c->Tx, *Te = c->Te;
    memset(res, 0, NVAR * ncell * sizeof(double));
    if (c->has_liner && dL_out != NULL) {
        memset(dL_out, 0, NLINER * n_xt * sizeof(double));
    }

    /* 1. Convert conserved Q (7 vars) -> primitive P (rho, u, v, w, p, Y1, Y2) + exact T_c */
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nr; j++) {
            double inv_V = 1.0 / c->V[IDX2(i, j, nr)];
            double inv_rb = 1.0 / c->r_bar[IDX2(i, j, nr)];
            size_t base = IDX3(i, j, 0, nr, nth);
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double rho = dmax(Q[0 * ncell + id] * inv_V, 1e-10);
                double inv_Vr = inv_V / rho;
                double u = Q[1 * ncell + id] * inv_Vr;
                double v = Q[2 * ncell + id] * inv_Vr;
                double w = Q[3 * ncell + id] * inv_Vr * inv_rb;
                double E = Q[4 * ncell + id] * inv_V;
                double e_int = E / rho - 0.5 * (u * u + v * v + w * w);
                double Y[3];
                mspr_clamp_Y(Q[5 * ncell + id] * inv_Vr, Q[6 * ncell + id] * inv_Vr, Y);

                double p_val, T_val, c_val;
                mspr_p_T_c_from_rho_e(rho, e_int, Y[0], Y[1], eos, &p_val, &T_val, &c_val, NULL, c->diag_counts);

                P[0 * ncell + id] = rho;
                P[1 * ncell + id] = u;
                P[2 * ncell + id] = v;
                P[3 * ncell + id] = w;
                P[4 * ncell + id] = p_val;
                P[5 * ncell + id] = Y[0];
                P[6 * ncell + id] = Y[1];
                T_c[id] = T_val;
                c->c_c[id] = c_val;
            }
        }
    }

    /* 2. Build Px (7, nx+4, nr, nth) & Tx ((nx+4), nr, nth) with axial BCs */
    const size_t px_stride_v = (size_t)(nx + 4) * n_rt;
    for (int v = 0; v < NVAR; v++) {
        memcpy(Px + v * px_stride_v + 2 * n_rt, P + v * ncell, ncell * sizeof(double));
    }
    memcpy(Tx + 2 * n_rt, T_c, ncell * sizeof(double));

    double *port_flux = c->port_flux;
    double *p_in_face = c->p_in_face;
    int set_exact_inlet_flux = 0;

    if (mode == 0) {
        for (int v = 0; v < NVAR; v++) {
            double *pv = Px + v * px_stride_v;
            const double *src = P + v * ncell;
            memcpy(pv + 0 * n_rt, src + (size_t)(nx - 2) * n_rt, n_rt * sizeof(double));
            memcpy(pv + 1 * n_rt, src + (size_t)(nx - 1) * n_rt, n_rt * sizeof(double));
            memcpy(pv + (size_t)(nx + 2) * n_rt, src + 0 * n_rt, n_rt * sizeof(double));
            memcpy(pv + (size_t)(nx + 3) * n_rt, src + 1 * n_rt, n_rt * sizeof(double));
        }
        memcpy(Tx + 0 * n_rt, T_c + (size_t)(nx - 2) * n_rt, n_rt * sizeof(double));
        memcpy(Tx + 1 * n_rt, T_c + (size_t)(nx - 1) * n_rt, n_rt * sizeof(double));
        memcpy(Tx + (size_t)(nx + 2) * n_rt, T_c + 0 * n_rt, n_rt * sizeof(double));
        memcpy(Tx + (size_t)(nx + 3) * n_rt, T_c + 1 * n_rt, n_rt * sizeof(double));
    } else if (mode == 1) {
        for (int v = 0; v < NVAR; v++) {
            double sgn = (v == 1) ? -1.0 : 1.0;
            double *pv = Px + v * px_stride_v;
            const double *src = P + v * ncell;
            for (size_t m = 0; m < n_rt; m++) {
                pv[0 * n_rt + m] = sgn * src[1 * n_rt + m];
                pv[1 * n_rt + m] = sgn * src[0 * n_rt + m];
                pv[(size_t)(nx + 2) * n_rt + m] = sgn * src[(size_t)(nx - 1) * n_rt + m];
                pv[(size_t)(nx + 3) * n_rt + m] = sgn * src[(size_t)(nx - 2) * n_rt + m];
            }
        }
        for (size_t m = 0; m < n_rt; m++) {
            Tx[0 * n_rt + m] = T_c[1 * n_rt + m];
            Tx[1 * n_rt + m] = T_c[0 * n_rt + m];
            Tx[(size_t)(nx + 2) * n_rt + m] = T_c[(size_t)(nx - 1) * n_rt + m];
            Tx[(size_t)(nx + 3) * n_rt + m] = T_c[(size_t)(nx - 2) * n_rt + m];
        }
    } else {
        set_exact_inlet_flux = 1;
        int use_cav = (c->n_cav > 0 && cav_Pc != NULL && cav_qt != NULL);
        if (use_cav) {
            memset(port_flux, 0, n_rt * sizeof(double));
            for (int ic = 0; ic < c->n_cav; ic++) {
                double qtc = cav_qt[ic];
                const double *Wc = c->cav_W + (size_t)ic * n_rt;
                for (size_t m = 0; m < n_rt; m++) port_flux[m] += qtc * Wc[m];
            }
        }
        double m_in_eff = c->has_feed ? (c->f_check_valve ? dmax(0.0, m_inj_now) : m_inj_now) : c->M_c;
        for (int j = 0; j < nr; j++) {
            const MixParams *mp_j = &c->in_mp[j];
            double T0_j = c->in_T0[j], r0_j = c->in_rho0[j], Y1_j = c->in_Y1[j], Y2_j = c->in_Y2[j];
            for (int k = 0; k < nth; k++) {
                size_t m = (size_t)j * nth + k;
                double pi = dmax(P[4 * ncell + m], 0.05);
                double m_net = m_in_eff - (use_cav ? port_flux[m] : 0.0);
                double ri, Ti, ui, y1i, y2i;
                if (m_net >= 0.0) {
                    double ei;
                    mspr_isentropic_inlet(pi, T0_j, r0_j, mp_j, eos->is_ideal, &ri, &Ti, &ei);
                    (void)ei;
                    ui = m_net / ri;
                    y1i = Y1_j;
                    y2i = Y2_j;
                } else {
                    /* Upwind chamber gas on cavity suction (zero departure-enthalpy mismatch!) */
                    ri = P[0 * ncell + m];
                    Ti = T_c[m];
                    ui = m_net / ri;
                    y1i = P[5 * ncell + m];
                    y2i = P[6 * ncell + m];
                }
                p_in_face[m] = pi;
                for (int kg = 0; kg < 2; kg++) {
                    size_t off = (size_t)kg * n_rt + m;
                    Px[0 * px_stride_v + off] = ri;
                    Px[1 * px_stride_v + off] = ui;
                    Px[2 * px_stride_v + off] = 0.0;
                    Px[3 * px_stride_v + off] = 0.0;
                    Px[4 * px_stride_v + off] = pi;
                    Px[5 * px_stride_v + off] = y1i;
                    Px[6 * px_stride_v + off] = y2i;
                    Tx[off] = Ti;
                }
            }
        }
        /* Supersonic bell outlet (zero-gradient outflow) */
        for (int v = 0; v < NVAR; v++) {
            const double *src = P + v * ncell + (size_t)(nx - 1) * n_rt;
            memcpy(Px + v * px_stride_v + (size_t)(nx + 2) * n_rt, src, n_rt * sizeof(double));
            memcpy(Px + v * px_stride_v + (size_t)(nx + 3) * n_rt, src, n_rt * sizeof(double));
        }
        const double *t_last = T_c + (size_t)(nx - 1) * n_rt;
        memcpy(Tx + (size_t)(nx + 2) * n_rt, t_last, n_rt * sizeof(double));
        memcpy(Tx + (size_t)(nx + 3) * n_rt, t_last, n_rt * sizeof(double));
    }

    /* 3. Axial MUSCL + Multi-Species Real-Gas HLLC */
    double fm_net = 0.0, fE_net = 0.0, fLz_liner = 0.0;
    const double *dx_c = c->dx_c, *dx_f = c->dx_f;
    const double Qc_inv_nu1 = c->Q_c / eos->nu1;
    for (int f = 0; f <= nx; f++) {
        double dL_l = (f == 0) ? ((mode == 0) ? dx_f[nx - 1] : dx_f[0]) : dx_f[f - 1];
        double dR_l = dx_f[f];
        double dL_r = dx_f[f];
        double dR_r = (f == nx) ? ((mode == 0) ? dx_f[1] : dx_f[nx]) : dx_f[f + 1];
        double dx_ext_l = (f == 0) ? ((mode == 0) ? dx_c[nx - 1] : dx_c[0]) : dx_c[f - 1];
        double dx_ext_r = (f == nx) ? ((mode == 0) ? dx_c[0] : dx_c[nx - 1]) : dx_c[f];
        double inv_dLl = 1.0 / dL_l, inv_dRl = 1.0 / dR_l;
        double inv_dLr = 1.0 / dL_r, inv_dRr = 1.0 / dR_r;
        double hdx_l = 0.5 * dx_ext_l, hdx_r = 0.5 * dx_ext_r;

        for (int j = 0; j < nr; j++) {
            double Sx_fj = c->Sx[IDX2(f, j, nr)];
            double rxf_fj = c->r_xf[IDX2(f, j, nr)];
            for (int k = 0; k < nth; k++) {
                size_t m = (size_t)j * nth + k;
                double Fg[NVAR];
                if (f == 0 && set_exact_inlet_flux) {
                    double ri = Px[0 * px_stride_v + m], ui = Px[1 * px_stride_v + m];
                    double pi = Px[4 * px_stride_v + m];
                    double y1i = Px[5 * px_stride_v + m], y2i = Px[6 * px_stride_v + m];
                    double Ti = Tx[m];
                    double Yi[3]; mspr_clamp_Y(y1i, y2i, Yi);
                    MixParams mpi; mspr_mix_params(Yi, eos, &mpi);
                    double ei = mspr_e_from_rho_T(ri, Ti, &mpi, eos->is_ideal);
                    double Ei = ri * (ei + 0.5 * ui * ui);
                    double ru = ri * ui;
                    Fg[0] = ru;
                    Fg[1] = ru * ui + pi;
                    Fg[2] = 0.0;
                    Fg[3] = 0.0;
                    Fg[4] = (Ei + pi) * ui;
                    Fg[5] = ru * y1i;
                    Fg[6] = ru * y2i;
                } else {
                    double qL[NVAR], qR[NVAR];
                    for (int v = 0; v < NVAR; v++) {
                        const double *pv = Px + v * px_stride_v + m;
                        double p0 = pv[(size_t)f * n_rt], p1 = pv[(size_t)(f + 1) * n_rt];
                        double p2 = pv[(size_t)(f + 2) * n_rt], p3 = pv[(size_t)(f + 3) * n_rt];
                        qL[v] = p1 + hdx_l * tvd_limit((p1 - p0) * inv_dLl, (p2 - p1) * inv_dRl, lim_id);
                        qR[v] = p2 - hdx_r * tvd_limit((p2 - p1) * inv_dLr, (p3 - p2) * inv_dRr, lim_id);
                    }
                    if (mode == 1 && f == 0) {
                        qL[0] = qR[0]; qL[1] = -qR[1]; qL[2] = qR[2]; qL[3] = qR[3]; qL[4] = qR[4]; qL[5] = qR[5]; qL[6] = qR[6];
                    } else if (mode == 1 && f == nx) {
                        qR[0] = qL[0]; qR[1] = -qL[1]; qR[2] = qL[2]; qR[3] = qL[3]; qR[4] = qL[4]; qR[5] = qL[5]; qR[6] = qL[6];
                    }
                    double YL[3], YR[3];
                    mspr_clamp_Y(qL[5], qL[6], YL);
                    mspr_clamp_Y(qR[5], qR[6], YR);
                    hllc_7var_mspr(
                        dmax(qL[0], 1e-10), qL[1], qL[2], qL[3], dmax(qL[4], 1e-10), YL[0], YL[1],
                        dmax(qR[0], 1e-10), qR[1], qR[2], qR[3], dmax(qR[4], 1e-10), YR[0], YR[1],
                        eos, Fg, c->diag_counts
                    );
                }
                double Fq[NVAR];
                Fq[0] = Sx_fj * Fg[0]; Fq[1] = Sx_fj * Fg[1]; Fq[2] = Sx_fj * Fg[2];
                Fq[3] = Sx_fj * rxf_fj * Fg[3]; Fq[4] = Sx_fj * Fg[4];
                Fq[5] = Sx_fj * Fg[5]; Fq[6] = Sx_fj * Fg[6];

                if (f > 0) {
                    size_t idL = IDX3(f - 1, j, k, nr, nth);
                    for (int v = 0; v < NVAR; v++) res[v * ncell + idL] -= Fq[v];
                }
                if (f < nx) {
                    size_t idR = IDX3(f, j, k, nr, nth);
                    for (int v = 0; v < NVAR; v++) res[v * ncell + idR] += Fq[v];
                }
                if (c->track_open_budget) {
                    if (f == 0) {
                        fm_net += Fq[0];
                        fE_net += Fq[4] + Qc_inv_nu1 * Fq[5];
                    } else if (f == nx) {
                        fm_net -= Fq[0];
                        fE_net -= Fq[4] + Qc_inv_nu1 * Fq[5];
                    }
                }
            }
        }
    }

    /* 4. Build Pe (7, nx, nr+4, nth) & Te (nx, nr+4, nth) + Radial MUSCL + HLLC */
    const int nr4 = nr + 4;
    const size_t pe_stride_v = (size_t)nx * nr4 * nth;
    const size_t pe_stride_x = (size_t)nr4 * nth;
    const int half_th = nth / 2;
    for (int v = 0; v < NVAR; v++) {
        double sgn = (v == 2 || v == 3) ? -1.0 : 1.0;
        for (int i = 0; i < nx; i++) {
            const double *Pi = P + v * ncell + (size_t)i * n_rt;
            double *Pei = Pe + v * pe_stride_v + (size_t)i * pe_stride_x;
            memcpy(Pei + 2 * nth, Pi, n_rt * sizeof(double));
            for (int k = 0; k < nth; k++) {
                int ko = (k + half_th) % nth;
                Pei[1 * nth + k] = sgn * Pi[0 * nth + ko];
                Pei[0 * nth + k] = sgn * Pi[1 * nth + ko];
                double p_last = Pi[(size_t)(nr - 1) * nth + k];
                Pei[(size_t)(nr + 2) * nth + k] = p_last;
                Pei[(size_t)(nr + 3) * nth + k] = p_last;
            }
        }
    }
    for (int i = 0; i < nx; i++) {
        const double *Ti = T_c + (size_t)i * n_rt;
        double *Tei = Te + (size_t)i * pe_stride_x;
        memcpy(Tei + 2 * nth, Ti, n_rt * sizeof(double));
        for (int k = 0; k < nth; k++) {
            int ko = (k + half_th) % nth;
            Tei[1 * nth + k] = Ti[0 * nth + ko];
            Tei[0 * nth + k] = Ti[1 * nth + ko];
            double t_last = Ti[(size_t)(nr - 1) * nth + k];
            Tei[(size_t)(nr + 2) * nth + k] = t_last;
            Tei[(size_t)(nr + 3) * nth + k] = t_last;
        }
    }

    const double *deta_c = c->deta_c, *deta_f = c->deta_f;
    for (int i = 0; i < nx; i++) {
        for (int jf = 1; jf <= nr; jf++) {
            double dL_l = (jf == 1) ? deta_f[0] : deta_f[jf - 1];
            double dR_l = deta_f[jf];
            double dL_r = deta_f[jf];
            double dR_r = (jf == nr) ? deta_f[nr] : deta_f[jf + 1];
            double de_l = deta_c[jf - 1];
            double de_r = (jf == nr) ? deta_c[nr - 1] : deta_c[jf];
            double inv_dLl = 1.0 / dL_l, inv_dRl = 1.0 / dR_l;
            double inv_dLr = 1.0 / dL_r, inv_dRr = 1.0 / dR_r;
            double hde_l = 0.5 * de_l, hde_r = 0.5 * de_r;

            size_t id_ef = IDX2(i, jf, nr + 1);
            double Sm_f = c->Sm[id_ef], nxe_f = c->nxe[id_ef], nre_f = c->nre[id_ef], ref_f = c->r_ef[id_ef];
            for (int k = 0; k < nth; k++) {
                double qL[NVAR], qR[NVAR];
                for (int v = 0; v < NVAR; v++) {
                    const double *pev = Pe + v * pe_stride_v + (size_t)i * pe_stride_x + k;
                    double p0 = pev[(size_t)jf * nth], p1 = pev[(size_t)(jf + 1) * nth];
                    double p2 = pev[(size_t)(jf + 2) * nth], p3 = pev[(size_t)(jf + 3) * nth];
                    qL[v] = p1 + hde_l * tvd_limit((p1 - p0) * inv_dLl, (p2 - p1) * inv_dRl, lim_id);
                    qR[v] = p2 - hde_r * tvd_limit((p2 - p1) * inv_dLr, (p3 - p2) * inv_dRr, lim_id);
                }
                double vnL = nxe_f * qL[1] + nre_f * qL[2], vt1L = -nre_f * qL[1] + nxe_f * qL[2];
                double vnR, vt1R;
                int is_liner_wall = (jf == nr && c->has_liner && L_state != NULL && c->liner_mask != NULL && c->liner_mask[i] && c->liner_sig[i] > 0.0);
                if (jf == nr) {
                    if (is_liner_wall) {
                        double qL_w = L_state[4 * n_xt + (size_t)i * nth + k];
                        double vw_l = (c->liner_sig[i] * qL_w) / dmax(qL[0], 1e-10);
                        vnR = 2.0 * vw_l - vnL;
                    } else {
                        vnR = -vnL;
                    }
                    vt1R = vt1L;
                    qR[0] = qL[0]; qR[3] = qL[3]; qR[4] = qL[4]; qR[5] = qL[5]; qR[6] = qL[6];
                } else {
                    vnR = nxe_f * qR[1] + nre_f * qR[2]; vt1R = -nre_f * qR[1] + nxe_f * qR[2];
                }
                double YL[3], YR[3];
                mspr_clamp_Y(qL[5], qL[6], YL);
                mspr_clamp_Y(qR[5], qR[6], YR);
                double Feg[NVAR];
                hllc_7var_mspr(
                    dmax(qL[0], 1e-10), vnL, vt1L, qL[3], dmax(qL[4], 1e-10), YL[0], YL[1],
                    dmax(qR[0], 1e-10), vnR, vt1R, qR[3], dmax(qR[4], 1e-10), YR[0], YR[1],
                    eos, Feg, c->diag_counts
                );
                if (is_liner_wall) {
                    /* Use exact permeable-wall Riemann normal momentum flux p* + mdot*v_w.
                     * Zero tangential/swirl momentum ONLY for inflow into chamber (Feg[0] < 0);
                     * on outflow (Feg[0] >= 0), departing mass carries its tangential and
                     * angular momentum out of the chamber into the liner baffles (m1).
                     * Mass, energy & species exchange are applied conservatively in Section 7. */
                    if (Feg[0] < 0.0) {
                        Feg[2] = 0.0;
                        Feg[3] = 0.0;
                    } else if (c->track_open_budget) {
                        fLz_liner += Sm_f * ref_f * Feg[3];
                    }
                    Feg[0] = 0.0; Feg[4] = 0.0; Feg[5] = 0.0; Feg[6] = 0.0;
                }
                double Fq[NVAR];
                Fq[0] = Sm_f * Feg[0];
                Fq[1] = Sm_f * (nxe_f * Feg[1] - nre_f * Feg[2]);
                Fq[2] = Sm_f * (nre_f * Feg[1] + nxe_f * Feg[2]);
                Fq[3] = Sm_f * ref_f * Feg[3];
                Fq[4] = Sm_f * Feg[4]; Fq[5] = Sm_f * Feg[5]; Fq[6] = Sm_f * Feg[6];

                size_t idL = IDX3(i, jf - 1, k, nr, nth);
                for (int v = 0; v < NVAR; v++) res[v * ncell + idL] -= Fq[v];
                if (jf < nr) {
                    size_t idR = IDX3(i, jf, k, nr, nth);
                    for (int v = 0; v < NVAR; v++) res[v * ncell + idR] += Fq[v];
                }
            }
        }
    }

    /* 5. Azimuthal MUSCL + HLLC (with baffles) + Hoop sources */
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nr; j++) {
            double S_th_ij = c->S_th[IDX2(i, j, nr)];
            double r_thf_ij = c->r_thf[IDX2(i, j, nr)];
            double hoop_ij = c->hoop[IDX2(i, j, nr)];
            size_t base = IDX3(i, j, 0, nr, nth);
            size_t bface_base = ((size_t)i * nr + j) * (nth + 1);
            size_t bsz_base   = ((size_t)i * nr + j) * (nth + 2);

            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double p_g = P[4 * ncell + id];
                double r_g = P[0 * ncell + id], w_g = P[3 * ncell + id];
                res[2 * ncell + id] += hoop_ij * (p_g + r_g * w_g * w_g);
            }
            if (nth <= 1) continue;

            for (int kf = 0; kf < nth; kf++) {
                int kl = (kf - 1 + nth) % nth, kr = kf;
                int kl2 = (kl - 1 + nth) % nth, kr2 = (kr + 1) % nth;
                double qL[NVAR], qR[NVAR];
                if (c->has_baffles) {
                    double sL_m = c->baffle_slope_zero[bsz_base + kl + 1] ? 0.0 : 1.0;
                    double sR_m = c->baffle_slope_zero[bsz_base + kr + 1] ? 0.0 : 1.0;
                    for (int v = 0; v < NVAR; v++) {
                        const double *pv = P + v * ncell + base;
                        double pl2 = pv[kl2], pl = pv[kl], pr = pv[kr], pr2 = pv[kr2];
                        qL[v] = pl + 0.5 * sL_m * tvd_limit(pl - pl2, pr - pl, lim_id);
                        qR[v] = pr - 0.5 * sR_m * tvd_limit(pr - pl, pr2 - pr, lim_id);
                    }
                } else {
                    for (int v = 0; v < NVAR; v++) {
                        const double *pv = P + v * ncell + base;
                        double pl2 = pv[kl2], pl = pv[kl], pr = pv[kr], pr2 = pv[kr2];
                        qL[v] = pl + 0.5 * tvd_limit(pl - pl2, pr - pl, lim_id);
                        qR[v] = pr - 0.5 * tvd_limit(pr - pl, pr2 - pr, lim_id);
                    }
                }
                double YL[3], YR[3];
                mspr_clamp_Y(qL[5], qL[6], YL);
                mspr_clamp_Y(qR[5], qR[6], YR);

                if (c->has_baffles && c->baffle_th_face[bface_base + kf]) {
                    double FLg[NVAR], FRg[NVAR];
                    hllc_7var_mspr(
                        dmax(qL[0], 1e-10),  qL[3], qL[1], qL[2], dmax(qL[4], 1e-10), YL[0], YL[1],
                        dmax(qL[0], 1e-10), -qL[3], qL[1], qL[2], dmax(qL[4], 1e-10), YL[0], YL[1],
                        eos, FLg, c->diag_counts
                    );
                    hllc_7var_mspr(
                        dmax(qR[0], 1e-10), -qR[3], qR[1], qR[2], dmax(qR[4], 1e-10), YR[0], YR[1],
                        dmax(qR[0], 1e-10),  qR[3], qR[1], qR[2], dmax(qR[4], 1e-10), YR[0], YR[1],
                        eos, FRg, c->diag_counts
                    );
                    size_t idL = base + kl, idR = base + kr;
                    res[0 * ncell + idL] -= S_th_ij * FLg[0]; res[1 * ncell + idL] -= S_th_ij * FLg[2];
                    res[2 * ncell + idL] -= S_th_ij * FLg[3]; res[3 * ncell + idL] -= S_th_ij * r_thf_ij * FLg[1];
                    res[4 * ncell + idL] -= S_th_ij * FLg[4]; res[5 * ncell + idL] -= S_th_ij * FLg[5];
                    res[6 * ncell + idL] -= S_th_ij * FLg[6];
                    res[0 * ncell + idR] += S_th_ij * FRg[0]; res[1 * ncell + idR] += S_th_ij * FRg[2];
                    res[2 * ncell + idR] += S_th_ij * FRg[3]; res[3 * ncell + idR] += S_th_ij * r_thf_ij * FRg[1];
                    res[4 * ncell + idR] += S_th_ij * FRg[4]; res[5 * ncell + idR] += S_th_ij * FRg[5];
                    res[6 * ncell + idR] += S_th_ij * FRg[6];
                } else {
                    double Ftg[NVAR];
                    hllc_7var_mspr(
                        dmax(qL[0], 1e-10), qL[3], qL[1], qL[2], dmax(qL[4], 1e-10), YL[0], YL[1],
                        dmax(qR[0], 1e-10), qR[3], qR[1], qR[2], dmax(qR[4], 1e-10), YR[0], YR[1],
                        eos, Ftg, c->diag_counts
                    );
                    double Fq[NVAR];
                    Fq[0] = S_th_ij * Ftg[0]; Fq[1] = S_th_ij * Ftg[2]; Fq[2] = S_th_ij * Ftg[3];
                    Fq[3] = S_th_ij * r_thf_ij * Ftg[1]; Fq[4] = S_th_ij * Ftg[4];
                    Fq[5] = S_th_ij * Ftg[5]; Fq[6] = S_th_ij * Ftg[6];
                    size_t idL = base + kl, idR = base + kr;
                    for (int v = 0; v < NVAR; v++) {
                        res[v * ncell + idL] -= Fq[v];
                        res[v * ncell + idR] += Fq[v];
                    }
                }
            }
        }
    }

    /* 6. Viscous Stress, Fourier Heat Conduction, Fickian Diffusion + Exact Partial-Enthalpy Diffusion */
    double VFx_e_in_out = 0.0;
    if (c->mu > 0.0) {
        const double mu = c->mu, k_th = c->k_th, D_f = c->D_f, inv_2dth = 0.5 / c->dth, inv_dth = 1.0 / c->dth;
        const int use_hd = c->use_hdiff;
        double *du_dr_c = c->du_dr_c, *dv_dr_c = c->dv_dr_c, *dw_dr_c = c->dw_dr_c;
        double *dT_dr_c = c->dT_dr_c, *dy1_dr_c = c->dy1_dr_c, *dy2_dr_c = c->dy2_dr_c;
        double *du_dx_c = c->du_dx_c, *dv_dx_c = c->dv_dx_c, *dw_dx_c = c->dw_dx_c;
        double *dT_dx_c = c->dT_dx_c, *dy1_dx_c = c->dy1_dx_c, *dy2_dx_c = c->dy2_dx_c;
        double *du_dt_c = c->du_dt_c, *dv_dt_c = c->dv_dt_c, *dw_dt_c = c->dw_dt_c;

        /* 6A. Cell-centered gradients */
        for (int i = 0; i < nx; i++) {
            double Rm_i = c->Rm[i], inv_dxspan = 1.0 / c->dx_span[i];
            for (int j = 0; j < nr; j++) {
                double inv_drspan = 1.0 / (Rm_i * c->deta_span[j]);
                double rb_m = (j > 0) ? c->r_bar[IDX2(i, j - 1, nr)] : (-c->r_bar[IDX2(i, 0, nr)]);
                double rb_p = (j < nr - 1) ? c->r_bar[IDX2(i, j + 1, nr)] : (c->r_bar[IDX2(i, nr - 1, nr)] + Rm_i * deta_c[nr - 1]);
                double inv_drb_span = 1.0 / (rb_p - rb_m);
                double eRp_ij = c->eta_Rp_c[IDX2(i, j, nr)];
                size_t base = IDX3(i, j, 0, nr, nth);
                size_t bface_base = ((size_t)i * nr + j) * (nth + 1);
                for (int k = 0; k < nth; k++) {
                    size_t id = base + k;
                    size_t e_m = (size_t)i * pe_stride_x + (size_t)(j + 1) * nth + k;
                    size_t e_p = (size_t)i * pe_stride_x + (size_t)(j + 3) * nth + k;
                    double dudr = (Pe[1 * pe_stride_v + e_p] - Pe[1 * pe_stride_v + e_m]) * inv_drspan;
                    double dvdr = (Pe[2 * pe_stride_v + e_p] - Pe[2 * pe_stride_v + e_m]) * inv_drspan;
                    double dwdr = (Pe[3 * pe_stride_v + e_p] - Pe[3 * pe_stride_v + e_m]) * inv_drb_span;
                    double dTdr = (Te[e_p] - Te[e_m]) * inv_drspan;
                    double dy1dr = (Pe[5 * pe_stride_v + e_p] - Pe[5 * pe_stride_v + e_m]) * inv_drspan;
                    double dy2dr = (Pe[6 * pe_stride_v + e_p] - Pe[6 * pe_stride_v + e_m]) * inv_drspan;
                    du_dr_c[id] = dudr; dv_dr_c[id] = dvdr; dw_dr_c[id] = dwdr;
                    dT_dr_c[id] = dTdr; dy1_dr_c[id] = dy1dr; dy2_dr_c[id] = dy2dr;

                    size_t m = (size_t)j * nth + k;
                    size_t x_m = (size_t)(i + 1) * n_rt + m;
                    size_t x_p = (size_t)(i + 3) * n_rt + m;
                    du_dx_c[id]  = (Px[1 * px_stride_v + x_p] - Px[1 * px_stride_v + x_m]) * inv_dxspan - eRp_ij * dudr;
                    dv_dx_c[id]  = (Px[2 * px_stride_v + x_p] - Px[2 * px_stride_v + x_m]) * inv_dxspan - eRp_ij * dvdr;
                    dw_dx_c[id]  = (Px[3 * px_stride_v + x_p] - Px[3 * px_stride_v + x_m]) * inv_dxspan - eRp_ij * dwdr;
                    dT_dx_c[id]  = (Tx[x_p] - Tx[x_m]) * inv_dxspan - eRp_ij * dTdr;
                    dy1_dx_c[id] = (Px[5 * px_stride_v + x_p] - Px[5 * px_stride_v + x_m]) * inv_dxspan - eRp_ij * dy1dr;
                    dy2_dx_c[id] = (Px[6 * px_stride_v + x_p] - Px[6 * px_stride_v + x_m]) * inv_dxspan - eRp_ij * dy2dr;

                    int km = (k - 1 + nth) % nth, kp = (k + 1) % nth;
                    if (c->has_baffles) {
                        int bL = c->baffle_th_face[bface_base + k];
                        int bR = c->baffle_th_face[bface_base + k + 1];
                        if (bL && bR) {
                            du_dt_c[id] = 0.0; dv_dt_c[id] = 0.0; dw_dt_c[id] = 0.0;
                        } else if (bL) {
                            du_dt_c[id] = (P[1 * ncell + base + kp] - P[1 * ncell + id]) * inv_dth;
                            dv_dt_c[id] = (P[2 * ncell + base + kp] - P[2 * ncell + id]) * inv_dth;
                            dw_dt_c[id] = (P[3 * ncell + base + kp] - P[3 * ncell + id]) * inv_dth;
                        } else if (bR) {
                            du_dt_c[id] = (P[1 * ncell + id] - P[1 * ncell + base + km]) * inv_dth;
                            dv_dt_c[id] = (P[2 * ncell + id] - P[2 * ncell + base + km]) * inv_dth;
                            dw_dt_c[id] = (P[3 * ncell + id] - P[3 * ncell + base + km]) * inv_dth;
                        } else {
                            du_dt_c[id] = (P[1 * ncell + base + kp] - P[1 * ncell + base + km]) * inv_2dth;
                            dv_dt_c[id] = (P[2 * ncell + base + kp] - P[2 * ncell + base + km]) * inv_2dth;
                            dw_dt_c[id] = (P[3 * ncell + base + kp] - P[3 * ncell + base + km]) * inv_2dth;
                        }
                    } else {
                        du_dt_c[id] = (P[1 * ncell + base + kp] - P[1 * ncell + base + km]) * inv_2dth;
                        dv_dt_c[id] = (P[2 * ncell + base + kp] - P[2 * ncell + base + km]) * inv_2dth;
                        dw_dt_c[id] = (P[3 * ncell + base + kp] - P[3 * ncell + base + km]) * inv_2dth;
                    }
                }
            }
        }

        /* 6B. Axial viscous & Fickian */
        for (int f = 0; f <= nx; f++) {
            int iL = (f == 0) ? ((mode == 0) ? nx - 1 : 0) : (f - 1);
            int iR = (f == nx) ? ((mode == 0) ? 0 : nx - 1) : f;
            double wL = c->wL_xf[f], wR = c->wR_xf[f], inv_dxf = 1.0 / dx_f[f];
            double wLa = (f == 0 && mode != 0) ? 0.0 : ((f == nx && mode != 0) ? 1.0 : wL);
            double wRa = 1.0 - wLa;
            int zero_tau = (mode == 1 && (f == 0 || f == nx));
            int zero_qj  = ((mode == 1 || mode >= 2) && (f == 0 || f == nx));

            for (int j = 0; j < nr; j++) {
                double Sx_fj = c->Sx[IDX2(f, j, nr)], rxf_fj = c->r_xf[IDX2(f, j, nr)];
                double inv_rxf = 1.0 / dmax(rxf_fj, 1e-12), eRp_xf = c->eta_Rp_xf[IDX2(f, j, nr)];
                double rbL = c->r_bar[IDX2(iL, j, nr)], rbR = c->r_bar[IDX2(iR, j, nr)];
                for (int k = 0; k < nth; k++) {
                    size_t idL = IDX3(iL, j, k, nr, nth), idR = IDX3(iR, j, k, nr, nth);
                    size_t m = (size_t)j * nth + k;
                    size_t xL = (size_t)(f + 1) * n_rt + m, xR = (size_t)(f + 2) * n_rt + m;
                    double dudr_f  = wLa * du_dr_c[idL]  + wRa * du_dr_c[idR];
                    double dvdr_f  = wLa * dv_dr_c[idL]  + wRa * dv_dr_c[idR];
                    double dwdr_f  = wLa * dw_dr_c[idL]  + wRa * dw_dr_c[idR];
                    double dTdr_f  = wLa * dT_dr_c[idL]  + wRa * dT_dr_c[idR];
                    double dy1dr_f = wLa * dy1_dr_c[idL] + wRa * dy1_dr_c[idR];
                    double dy2dr_f = wLa * dy2_dr_c[idL] + wRa * dy2_dr_c[idR];
                    double dudt_f  = wLa * du_dt_c[idL]  + wRa * du_dt_c[idR];
                    double div_perp_f = wLa * (dv_dr_c[idL] + (P[2 * ncell + idL] + dw_dt_c[idL]) / rbL)
                                      + wRa * (dv_dr_c[idR] + (P[2 * ncell + idR] + dw_dt_c[idR]) / rbR);

                    double rLx = Px[0 * px_stride_v + xL], rRx = Px[0 * px_stride_v + xR];
                    double uLx = Px[1 * px_stride_v + xL], uRx = Px[1 * px_stride_v + xR];
                    double vLx = Px[2 * px_stride_v + xL], vRx = Px[2 * px_stride_v + xR];
                    double wLx = Px[3 * px_stride_v + xL], wRx = Px[3 * px_stride_v + xR];
                    double TLx = Tx[xL], TRx = Tx[xR];
                    double y1Lx = Px[5 * px_stride_v + xL], y1Rx = Px[5 * px_stride_v + xR];
                    double y2Lx = Px[6 * px_stride_v + xL], y2Rx = Px[6 * px_stride_v + xR];

                    double dudx_f  = (uRx - uLx) * inv_dxf - eRp_xf * dudr_f;
                    double dvdx_f  = (vRx - vLx) * inv_dxf - eRp_xf * dvdr_f;
                    double dwdx_f  = (wRx - wLx) * inv_dxf - eRp_xf * dwdr_f;
                    double dTdx_f  = (TRx - TLx) * inv_dxf - eRp_xf * dTdr_f;
                    double dy1dx_f = (y1Rx - y1Lx) * inv_dxf - eRp_xf * dy1dr_f;
                    double dy2dx_f = (y2Rx - y2Lx) * inv_dxf - eRp_xf * dy2dr_f;

                    double uf = wL * uLx + wR * uRx, vf = wL * vLx + wR * vRx, wf = wL * wLx + wR * wRx;
                    double rf = wL * rLx + wR * rRx;
                    double txx = zero_tau ? 0.0 : mu * ((4.0 / 3.0) * dudx_f - (2.0 / 3.0) * div_perp_f);
                    double txr = zero_tau ? 0.0 : mu * (dudr_f + dvdx_f);
                    double txt = zero_tau ? 0.0 : mu * (dudt_f * inv_rxf + dwdx_f);
                    double qx  = zero_qj  ? 0.0 : (-k_th * dTdx_f);
                    double j1x = zero_qj  ? 0.0 : (-D_f * rf * dy1dx_f);
                    double j2x = zero_qj  ? 0.0 : (-D_f * rf * dy2dx_f);
                    if (use_hd && !zero_qj && (j1x != 0.0 || j2x != 0.0)) {
                        double Tf = wL * TLx + wR * TRx;
                        double y1f = wL * y1Lx + wR * y1Rx;
                        double y2f = wL * y2Lx + wR * y2Rx;
                        double hf[3];
                        mspr_partial_enthalpies(rf, Tf, y1f, y2f, eos, hf);
                        qx += (hf[0] - hf[2]) * j1x + (hf[1] - hf[2]) * j2x;
                    }
                    double fu = Sx_fj * txx, fv = Sx_fj * txr, fw = Sx_fj * rxf_fj * txt;
                    double fe = Sx_fj * (uf * txx + vf * txr + wf * txt - qx);
                    double fj1 = Sx_fj * j1x, fj2 = Sx_fj * j2x;

                    if (f > 0) {
                        size_t id_m = IDX3(f - 1, j, k, nr, nth);
                        res[1 * ncell + id_m] += fu; res[2 * ncell + id_m] += fv; res[3 * ncell + id_m] += fw;
                        res[4 * ncell + id_m] += fe; res[5 * ncell + id_m] -= fj1; res[6 * ncell + id_m] -= fj2;
                    }
                    if (f < nx) {
                        size_t id_p = IDX3(f, j, k, nr, nth);
                        res[1 * ncell + id_p] -= fu; res[2 * ncell + id_p] -= fv; res[3 * ncell + id_p] -= fw;
                        res[4 * ncell + id_p] -= fe; res[5 * ncell + id_p] += fj1; res[6 * ncell + id_p] += fj2;
                    }
                    if (c->track_open_budget) {
                        if (f == nx) VFx_e_in_out += fe - Qc_inv_nu1 * fj1;
                        else if (f == 0) VFx_e_in_out -= fe - Qc_inv_nu1 * fj1;
                    }
                }
            }
        }

        /* 6C. Radial viscous & Fickian (axis-exact tau_{r theta} = mu * r * d(w/r)/dr) */
        for (int i = 0; i < nx; i++) {
            double Rm_i = c->Rm[i];
            for (int jf = 1; jf <= nr; jf++) {
                size_t id_ef = IDX2(i, jf, nr + 1);
                double Sm_f = c->Sm[id_ef], nxe_f = c->nxe[id_ef], nre_f = c->nre[id_ef], ref_f = c->r_ef[id_ef];
                if (jf == nr) {
                    if (c->outer_wall_noslip) {
                        double inv_dn = 1.0 / c->dn_wall[i];
                        size_t base = IDX3(i, nr - 1, 0, nr, nth);
                        for (int k = 0; k < nth; k++) {
                            size_t id = base + k;
                            double u_l = P[1 * ncell + id], v_l = P[2 * ncell + id], w_l = P[3 * ncell + id];
                            double u_n = nxe_f * u_l + nre_f * v_l, u_t1 = -nre_f * u_l + nxe_f * v_l;
                            double tau_nn = -(4.0 / 3.0) * mu * u_n * inv_dn, tau_nt1 = -mu * u_t1 * inv_dn, tau_nt2 = -mu * w_l * inv_dn;
                            res[1 * ncell + id] += Sm_f * (nxe_f * tau_nn - nre_f * tau_nt1);
                            res[2 * ncell + id] += Sm_f * (nre_f * tau_nn + nxe_f * tau_nt1);
                            res[3 * ncell + id] += Sm_f * ref_f * tau_nt2;
                        }
                    }
                    continue;
                }
                double wL = c->wL_ef[jf], wR = c->wR_ef[jf], inv_drf = 1.0 / (Rm_i * deta_f[jf]);
                double inv_ref = (ref_f > 1e-12) ? (1.0 / ref_f) : 0.0;
                double rbL_ef = c->r_bar[IDX2(i, jf - 1, nr)], rbR_ef = c->r_bar[IDX2(i, jf, nr)];
                double inv_drb_ef = 1.0 / (rbR_ef - rbL_ef);
                for (int k = 0; k < nth; k++) {
                    size_t idL = IDX3(i, jf - 1, k, nr, nth), idR = IDX3(i, jf, k, nr, nth);
                    size_t eL = (size_t)i * pe_stride_x + (size_t)(jf + 1) * nth + k;
                    size_t eR = (size_t)i * pe_stride_x + (size_t)(jf + 2) * nth + k;
                    double rLe = Pe[0 * pe_stride_v + eL], rRe = Pe[0 * pe_stride_v + eR];
                    double uLe = Pe[1 * pe_stride_v + eL], uRe = Pe[1 * pe_stride_v + eR];
                    double vLe = Pe[2 * pe_stride_v + eL], vRe = Pe[2 * pe_stride_v + eR];
                    double wLe = Pe[3 * pe_stride_v + eL], wRe = Pe[3 * pe_stride_v + eR];
                    double TLe = Te[eL], TRe = Te[eR];
                    double y1Le = Pe[5 * pe_stride_v + eL], y1Re = Pe[5 * pe_stride_v + eR];
                    double y2Le = Pe[6 * pe_stride_v + eL], y2Re = Pe[6 * pe_stride_v + eR];

                    double dudr = (uRe - uLe) * inv_drf, dvdr = (vRe - vLe) * inv_drf;
                    double d_wr_dr = (wRe / rbR_ef - wLe / rbL_ef) * inv_drb_ef;
                    double dTdr = (TRe - TLe) * inv_drf;
                    double dy1dr = (y1Re - y1Le) * inv_drf, dy2dr = (y2Re - y2Le) * inv_drf;
                    double dudx = wL * du_dx_c[idL] + wR * du_dx_c[idR], dvdx = wL * dv_dx_c[idL] + wR * dv_dx_c[idR];
                    double dwdx = wL * dw_dx_c[idL] + wR * dw_dx_c[idR], dTdx = wL * dT_dx_c[idL] + wR * dT_dx_c[idR];
                    double dy1dx = wL * dy1_dx_c[idL] + wR * dy1_dx_c[idR], dy2dx = wL * dy2_dx_c[idL] + wR * dy2_dx_c[idR];
                    double dudt = wL * du_dt_c[idL] + wR * du_dt_c[idR], dvdt = wL * dv_dt_c[idL] + wR * dv_dt_c[idR];
                    double dwdt = wL * dw_dt_c[idL] + wR * dw_dt_c[idR];

                    double uf = wL * uLe + wR * uRe, vf = wL * vLe + wR * vRe, wf = wL * wLe + wR * wRe, rf = wL * rLe + wR * rRe;
                    double div_ef = dudx + dvdr + (vf + dwdt) * inv_ref;
                    double txx = mu * (2.0 * dudx - (2.0 / 3.0) * div_ef), trr = mu * (2.0 * dvdr - (2.0 / 3.0) * div_ef);
                    double txr = mu * (dudr + dvdx), txt = mu * (dudt * inv_ref + dwdx), trt = mu * (ref_f * d_wr_dr + dvdt * inv_ref);
                    double qn  = -k_th * (nxe_f * dTdx + nre_f * dTdr);
                    double j1e = -D_f * rf * (nxe_f * dy1dx + nre_f * dy1dr);
                    double j2e = -D_f * rf * (nxe_f * dy2dx + nre_f * dy2dr);
                    if (use_hd && (j1e != 0.0 || j2e != 0.0)) {
                        double Tf = wL * TLe + wR * TRe;
                        double y1f = wL * y1Le + wR * y1Re;
                        double y2f = wL * y2Le + wR * y2Re;
                        double hf[3];
                        mspr_partial_enthalpies(rf, Tf, y1f, y2f, eos, hf);
                        qn += (hf[0] - hf[2]) * j1e + (hf[1] - hf[2]) * j2e;
                    }
                    double fx_v = nxe_f * txx + nre_f * txr, fr_v = nxe_f * txr + nre_f * trr, ft_v = nxe_f * txt + nre_f * trt;
                    double fu = Sm_f * fx_v, fv = Sm_f * fr_v, fw = Sm_f * ref_f * ft_v;
                    double fe = Sm_f * (uf * fx_v + vf * fr_v + wf * ft_v - qn);
                    double fj1 = Sm_f * j1e, fj2 = Sm_f * j2e;

                    res[1 * ncell + idL] += fu; res[2 * ncell + idL] += fv; res[3 * ncell + idL] += fw;
                    res[4 * ncell + idL] += fe; res[5 * ncell + idL] -= fj1; res[6 * ncell + idL] -= fj2;
                    res[1 * ncell + idR] -= fu; res[2 * ncell + idR] -= fv; res[3 * ncell + idR] -= fw;
                    res[4 * ncell + idR] -= fe; res[5 * ncell + idR] += fj1; res[6 * ncell + idR] += fj2;
                }
            }
        }

        /* 6D. Azimuthal viscous & Fickian + viscous hoop */
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < nr; j++) {
                double S_th_ij = c->S_th[IDX2(i, j, nr)], r_thf_ij = c->r_thf[IDX2(i, j, nr)], inv_rt = 1.0 / r_thf_ij;
                double rb_ij = c->r_bar[IDX2(i, j, nr)], inv_rb = 1.0 / rb_ij, hoop_ij = c->hoop[IDX2(i, j, nr)];
                size_t base = IDX3(i, j, 0, nr, nth), bface_base = ((size_t)i * nr + j) * (nth + 1);
                for (int k = 0; k < nth; k++) {
                    size_t id = base + k;
                    double div_c = du_dx_c[id] + dv_dr_c[id] + (P[2 * ncell + id] + dw_dt_c[id]) * inv_rb;
                    double ttt_c = mu * (2.0 * (P[2 * ncell + id] + dw_dt_c[id]) * inv_rb - (2.0 / 3.0) * div_c);
                    res[2 * ncell + id] -= hoop_ij * ttt_c;
                }
                if (nth <= 1) continue;
                for (int kf = 0; kf < nth; kf++) {
                    int kl = (kf - 1 + nth) % nth, kr = kf;
                    size_t idL = base + kl, idR = base + kr;
                    if (c->has_baffles && c->baffle_th_face[bface_base + kf]) {
                        double inv_hds = 2.0 * inv_dth * inv_rt;
                        double uL = P[1 * ncell + idL], vL = P[2 * ncell + idL], wL = P[3 * ncell + idL];
                        double div_mL = du_dx_c[idL] + dv_dr_c[idL];
                        double ttt_L = mu * ((4.0 / 3.0) * (vL * inv_rt - wL * inv_hds) - (2.0 / 3.0) * div_mL);
                        res[3 * ncell + idL] += S_th_ij * r_thf_ij * ttt_L;
                        if (c->baffle_noslip) {
                            res[1 * ncell + idL] += S_th_ij * (-mu * uL * inv_hds);
                            res[2 * ncell + idL] += S_th_ij * (-mu * vL * inv_hds);
                        }
                        double uR = P[1 * ncell + idR], vR = P[2 * ncell + idR], wR = P[3 * ncell + idR];
                        double div_mR = du_dx_c[idR] + dv_dr_c[idR];
                        double ttt_R = mu * ((4.0 / 3.0) * (vR * inv_rt + wR * inv_hds) - (2.0 / 3.0) * div_mR);
                        res[3 * ncell + idR] -= S_th_ij * r_thf_ij * ttt_R;
                        if (c->baffle_noslip) {
                            res[1 * ncell + idR] -= S_th_ij * (mu * uR * inv_hds);
                            res[2 * ncell + idR] -= S_th_ij * (mu * vR * inv_hds);
                        }
                    } else {
                        double rf = 0.5 * (P[0 * ncell + idL] + P[0 * ncell + idR]);
                        double uf = 0.5 * (P[1 * ncell + idL] + P[1 * ncell + idR]);
                        double vf = 0.5 * (P[2 * ncell + idL] + P[2 * ncell + idR]);
                        double wf = 0.5 * (P[3 * ncell + idL] + P[3 * ncell + idR]);
                        double dudt  = (P[1 * ncell + idR] - P[1 * ncell + idL]) * inv_dth;
                        double dvdt  = (P[2 * ncell + idR] - P[2 * ncell + idL]) * inv_dth;
                        double dwdt  = (P[3 * ncell + idR] - P[3 * ncell + idL]) * inv_dth;
                        double dTdt  = (T_c[idR] - T_c[idL]) * inv_dth;
                        double dy1dt = (P[5 * ncell + idR] - P[5 * ncell + idL]) * inv_dth;
                        double dy2dt = (P[6 * ncell + idR] - P[6 * ncell + idL]) * inv_dth;
                        double dudx  = 0.5 * (du_dx_c[idL] + du_dx_c[idR]), dvdr = 0.5 * (dv_dr_c[idL] + dv_dr_c[idR]);
                        double dwdx  = 0.5 * (dw_dx_c[idL] + dw_dx_c[idR]), dwdr = 0.5 * (dw_dr_c[idL] + dw_dr_c[idR]);

                        double div_f = dudx + dvdr + (vf + dwdt) * inv_rt;
                        double txt = mu * (dudt * inv_rt + dwdx);
                        double trt = mu * (dwdr - wf * inv_rt + dvdt * inv_rt);
                        double ttt = mu * (2.0 * (vf + dwdt) * inv_rt - (2.0 / 3.0) * div_f);
                        double qt  = -k_th * dTdt * inv_rt;
                        double j1t = -D_f * rf * dy1dt * inv_rt;
                        double j2t = -D_f * rf * dy2dt * inv_rt;
                        if (use_hd && (j1t != 0.0 || j2t != 0.0)) {
                            double Tf = 0.5 * (T_c[idL] + T_c[idR]);
                            double y1f = 0.5 * (P[5 * ncell + idL] + P[5 * ncell + idR]);
                            double y2f = 0.5 * (P[6 * ncell + idL] + P[6 * ncell + idR]);
                            double hf[3];
                            mspr_partial_enthalpies(rf, Tf, y1f, y2f, eos, hf);
                            qt += (hf[0] - hf[2]) * j1t + (hf[1] - hf[2]) * j2t;
                        }

                        double fu = S_th_ij * txt, fv = S_th_ij * trt, fw = S_th_ij * r_thf_ij * ttt;
                        double fe = S_th_ij * (uf * txt + vf * trt + wf * ttt - qt);
                        double fj1 = S_th_ij * j1t, fj2 = S_th_ij * j2t;
                        res[1 * ncell + idL] += fu; res[2 * ncell + idL] += fv; res[3 * ncell + idL] += fw;
                        res[4 * ncell + idL] += fe; res[5 * ncell + idL] -= fj1; res[6 * ncell + idL] -= fj2;
                        res[1 * ncell + idR] -= fu; res[2 * ncell + idR] -= fv; res[3 * ncell + idR] -= fw;
                        res[4 * ncell + idR] -= fe; res[5 * ncell + idR] += fj1; res[6 * ncell + idR] += fj2;
                    }
                }
            }
        }
    }

    /* 7. Exact Conserved Distributed Outer-Wall Acoustic Liner Exchange (+ Grazing Flow!) */
    if (c->has_liner && L_state != NULL && dL_out != NULL && c->liner_mask != NULL) {
        const int use_graz = (c->graz_cr > 0.0 || c->graz_beta_l > 0.0)
                          && (c->graz_w != NULL) && (c->graz_j_hi >= c->graz_j_lo);
        for (int i = 0; i < nx; i++) {
            if (!c->liner_mask[i]) continue;
            double sig = c->liner_sig[i];
            if (sig <= 0.0) continue;
            double ell_plate = c->liner_ell[i];
            double ell_end = (c->liner_ell_end != NULL) ? c->liner_ell_end[i] : 0.0;
            double h_dep = c->liner_h[i];
            double RL = c->liner_RL[i];
            double CdL = c->liner_CdL[i];
            double s_inv_h = sig / h_dep;

            size_t id_ef = IDX2(i, nr, nr + 1);
            double Sm_W = c->Sm[id_ef];
            double inv_VW = 1.0 / c->V[IDX2(i, nr - 1, nr)];
            size_t base_W = IDX3(i, nr - 1, 0, nr, nth);
            size_t base_L = (size_t)i * nth;

            for (int k = 0; k < nth; k++) {
                size_t idW = base_W + k;
                size_t idL = base_L + k;
                double rW = P[0 * ncell + idW];
                double pW = P[4 * ncell + idW];
                double Y1W = P[5 * ncell + idW];
                double Y2W = P[6 * ncell + idW];
                double EW = Q[4 * ncell + idW] * inv_VW;
                double HW = (EW + pW) / rW;

                double rL = dmax(L_state[0 * n_xt + idL], 1e-10);
                double eL = L_state[1 * n_xt + idL] / rL;
                double YL[3];
                mspr_clamp_Y(L_state[2 * n_xt + idL] / rL, L_state[3 * n_xt + idL] / rL, YL);
                double qL = L_state[4 * n_xt + idL];

                double pL, TL, cL;
                mspr_p_T_c_from_rho_e(rL, eL, YL[0], YL[1], eos, &pL, &TL, &cL, NULL, c->diag_counts);
                (void)TL; (void)cL;
                double hL_enth = eL + pL / rL;

                double RL_eff = RL;
                double ell_eff = ell_plate + ell_end;
                if (use_graz) {
                    double ug = 0.0, cg = 0.0;
                    for (int jj = c->graz_j_lo; jj <= c->graz_j_hi; jj++) {
                        double wj = c->graz_w[jj - c->graz_j_lo];
                        size_t idg = IDX3(i, jj, k, nr, nth);
                        ug += wj * fabs(P[1 * ncell + idg]);
                        cg += wj * c->c_c[idg];
                    }
                    double Mg = ug / dmax(cg, 1e-8);
                    RL_eff = RL + c->graz_cr * ug;
                    ell_eff = ell_plate + ell_end / (1.0 + c->graz_beta_l * Mg * Mg);
                }

                double r_eff = 0.5 * (rW + rL);
                double dqL = (pW - pL - RL_eff * qL - (CdL / r_eff) * fabs(qL) * qL) / ell_eff;

                double M_dot = sig * Sm_W * qL;
                double H_star  = (qL >= 0.0) ? HW  : hL_enth;
                double Y1_star = (qL >= 0.0) ? Y1W : YL[0];
                double Y2_star = (qL >= 0.0) ? Y2W : YL[1];

                res[0 * ncell + idW] -= M_dot;
                res[4 * ncell + idW] -= M_dot * H_star;
                res[5 * ncell + idW] -= M_dot * Y1_star;
                res[6 * ncell + idW] -= M_dot * Y2_star;

                dL_out[0 * n_xt + idL] = s_inv_h * qL;
                dL_out[1 * n_xt + idL] = s_inv_h * qL * H_star;
                dL_out[2 * n_xt + idL] = s_inv_h * qL * Y1_star;
                dL_out[3 * n_xt + idL] = s_inv_h * qL * Y2_star;
                dL_out[4 * n_xt + idL] = dqL;
            }
        }
    }

    /* 8. Conserved Harmonic-Mean Bimolecular Arrhenius Kinetics + Stochastic Forcing */
    const double Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn, Q_c = c->Q_c;
    const double inv_Pbar = 1.0 / P_BAR;
    const double nu1 = eos->nu1, nu2 = eos->nu2;
    const double inv_nu1 = 1.0 / nu1, inv_nu2 = 1.0 / nu2;
    for (int i = 0; i < nx; i++) {
        double wfn_i = (q_noise_step != NULL) ? (4.0 * c->wf_noise[i]) : 0.0;
        for (int j = 0; j < nr; j++) {
            double V_ij = c->V[IDX2(i, j, nr)];
            size_t base = IDX3(i, j, 0, nr, nth);
            size_t m_row = (size_t)j * nth;
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double rho = P[0 * ncell + id], p = P[4 * ncell + id];
                double y1 = P[5 * ncell + id], y2 = P[6 * ncell + id];
                double T = T_c[id];
                if (Arxn > 0.0 && y1 > 0.0 && y2 > 0.0) {
                    double s1 = y1 * inv_nu1;
                    double s2 = y2 * inv_nu2;
                    double R_hm = (2.0 * s1 * s2) / (s1 + s2 + 1e-12);
                    double T_cl = dmax(T, 0.05);
                    double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                    double w_rxn = Arxn * rho * R_hm * pow(p * inv_Pbar, n_rxn) * exp(arg);
                    res[4 * ncell + id] += V_ij * Q_c * w_rxn;
                    res[5 * ncell + id] -= V_ij * nu1 * w_rxn;
                    res[6 * ncell + id] -= V_ij * nu2 * w_rxn;
                }
                if (q_noise_step != NULL) {
                    res[4 * ncell + id] += V_ij * wfn_i * q_noise_step[m_row + k];
                }
            }
        }
    }

    /* 9. Faceplate Cavity ODEs */
    if (c->n_cav > 0 && cav_Pc != NULL && cav_qt != NULL && dPc_out != NULL && dqt_out != NULL) {
        for (int ic = 0; ic < c->n_cav; ic++) {
            const double *Wc = c->cav_W + (size_t)ic * n_rt;
            double p_loc = 0.0;
            for (size_t m = 0; m < n_rt; m++) p_loc += Wc[m] * (p_in_face[m] - c->p_in_base[m]) * c->dA_in[m];
            double Vk = c->cav_Vk[ic], wH = c->cav_wH[ic], xiH = c->cav_xiH[ic], rnl = c->cav_rnl[ic];
            double Pc = cav_Pc[ic], qt = cav_qt[ic];
            dPc_out[ic] = qt / Vk;
            dqt_out[ic] = (wH * wH) * Vk * (p_loc - Pc - rnl * fabs(qt) * qt) - 2.0 * xiH * wH * qt;
        }
    }

    /* 10. Feed ODE */
    double dm_inj = 0.0;
    if (c->has_feed) {
        double p_sum = 0.0;
        for (size_t m = 0; m < n_rt; m++) p_sum += p_in_face[m] * c->dA_in[m];
        double p_face = p_sum / c->A_in_tot;
        double dp_rel = (p_face - c->p_face_base) * inv_Pbar;
        double m_cur = c->f_check_valve ? dmax(0.0, m_inj_now) : m_inj_now;
        double m_res = c->f_nl ? (0.5 * ((m_cur * fabs(m_cur)) / c->M_c - c->M_c)) : (m_cur - c->M_c);
        dm_inj = (-m_res - (c->M_c / (2.0 * c->f_psi)) * dp_rel) / c->f_tau_inj;
        if (c->f_check_valve && m_cur <= 0.0 && dm_inj < 0.0) dm_inj = 0.0;
    }
    if (dm_inj_out != NULL) *dm_inj_out = dm_inj;

    if (c->track_open_budget && b_flux_out != NULL) {
        b_flux_out[0] = fm_net;
        b_flux_out[1] = fE_net + VFx_e_in_out;
        b_flux_out[2] = fLz_liner;
    }
}

/* =========================================================================
 * Stability Timestep Guard (Hyperbolic + Diffusive + Reaction + Liner Stiffness!)
 * ========================================================================= */

double ms_max_inv_dt_c(const MultiLinerCtx *c, const double *Q, const double *L_state) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const size_t n_xt  = (size_t)nx * nth;
    const double inv_cfl = 1.0 / c->cfl;
    const double mu = c->mu, nu_fac = dmax(4.0 / 3.0, 1.25 / PR_VAL) * mu / 0.40;
    const double Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn, Q_c = c->Q_c;
    const MultiPREOS *eos = &c->eos;
    const double inv_Pbar = 1.0 / P_BAR;
    const double inv_nu1 = 1.0 / eos->nu1, inv_nu2 = 1.0 / eos->nu2;
    const int use_graz = c->has_liner && (L_state != NULL) && (c->liner_mask != NULL)
                      && (c->graz_cr > 0.0 || c->graz_beta_l > 0.0)
                      && (c->graz_w != NULL) && (c->graz_j_hi >= c->graz_j_lo);
    if (use_graz) {
        memset(c->u_g_tmp, 0, n_xt * sizeof(double));
        memset(c->c_g_tmp, 0, n_xt * sizeof(double));
    }
    double max_inv = 0.0;

    for (int i = 0; i < nx; i++) {
        double inv_dx = 1.0 / c->dx_c[i], inv_dx2 = inv_dx * inv_dx, Rm_i = c->Rm[i];
        int graz_i = use_graz && c->liner_mask[i];
        size_t base_L_i = (size_t)i * nth;
        for (int j = 0; j < nr; j++) {
            double inv_V = 1.0 / c->V[IDX2(i, j, nr)];
            double rb = c->r_bar[IDX2(i, j, nr)], inv_rb = 1.0 / rb;
            double inv_dr = 1.0 / (c->deta_c[j] * Rm_i), inv_rdt = 1.0 / (rb * c->dth);
            double diff_geom = inv_dx2 + inv_dr * inv_dr + inv_rdt * inv_rdt;
            double wj_g = (graz_i && j >= c->graz_j_lo && j <= c->graz_j_hi) ? c->graz_w[j - c->graz_j_lo] : 0.0;
            size_t base = IDX3(i, j, 0, nr, nth);
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double rho = dmax(Q[0 * ncell + id] * inv_V, 1e-10);
                double inv_Vr = inv_V / rho;
                double u = Q[1 * ncell + id] * inv_Vr;
                double v = Q[2 * ncell + id] * inv_Vr;
                double w = Q[3 * ncell + id] * inv_Vr * inv_rb;
                double E = Q[4 * ncell + id] * inv_V;
                double e_int = E / rho - 0.5 * (u * u + v * v + w * w);
                double Y[3];
                mspr_clamp_Y(Q[5 * ncell + id] * inv_Vr, Q[6 * ncell + id] * inv_Vr, Y);

                double p, T, cs, cv;
                mspr_p_T_c_from_rho_e(rho, e_int, Y[0], Y[1], eos, &p, &T, &cs, &cv, NULL);
                if (wj_g > 0.0) {
                    c->u_g_tmp[base_L_i + k] += wj_g * fabs(u);
                    c->c_g_tmp[base_L_i + k] += wj_g * cs;
                }

                double inv_hyp = ((fabs(u) + cs) * inv_dx + (fabs(v) + cs) * inv_dr + (fabs(w) + cs) * inv_rdt) * inv_cfl;
                if (inv_hyp > max_inv) max_inv = inv_hyp;
                if (mu > 0.0) {
                    double inv_diff = (nu_fac / rho) * diff_geom;
                    if (inv_diff > max_inv) max_inv = inv_diff;
                }
                if (Arxn > 0.0 && Y[0] > 1e-12 && Y[1] > 1e-12) {
                    double s1 = Y[0] * inv_nu1, s2 = Y[1] * inv_nu2;
                    double R_hm = (2.0 * s1 * s2) / (s1 + s2 + 1e-12);
                    double T_cl = dmax(T, 0.05);
                    double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                    double r_rate = Arxn * pow(p * inv_Pbar, n_rxn) * exp(arg);
                    double stiff = r_rate * (2.0 + Q_c * theta_a * T_B * R_hm / (cv * T_cl * T_cl));
                    double inv_rxn = stiff / 0.35;
                    if (inv_rxn > max_inv) max_inv = inv_rxn;
                }
            }
        }
    }

    /* Distributed wall-liner acoustic + grazing-flow + nonlinear orifice drag stiffness guard */
    if (c->has_liner && L_state != NULL && c->liner_mask != NULL) {
        for (int i = 0; i < nx; i++) {
            if (!c->liner_mask[i]) continue;
            double sig = c->liner_sig[i];
            if (sig <= 0.0) continue;
            double ell_plate = c->liner_ell[i];
            double ell_end = (c->liner_ell_end != NULL) ? c->liner_ell_end[i] : 0.0;
            double h_dep = c->liner_h[i];
            double RL = c->liner_RL[i], CdL = c->liner_CdL[i];
            double inv_VW = 1.0 / c->V[IDX2(i, nr - 1, nr)];
            size_t base_W = IDX3(i, nr - 1, 0, nr, nth);
            size_t base_L = (size_t)i * nth;
            for (int k = 0; k < nth; k++) {
                size_t idW = base_W + k, idL = base_L + k;
                double rW = dmax(Q[0 * ncell + idW] * inv_VW, 1e-10);
                double rL = dmax(L_state[0 * n_xt + idL], 1e-10);
                double eL = L_state[1 * n_xt + idL] / rL;
                double YL[3];
                mspr_clamp_Y(L_state[2 * n_xt + idL] / rL, L_state[3 * n_xt + idL] / rL, YL);
                double qL = L_state[4 * n_xt + idL];
                double pL, TL, cL;
                mspr_p_T_c_from_rho_e(rL, eL, YL[0], YL[1], eos, &pL, &TL, &cL, NULL, NULL);
                (void)pL; (void)TL;
                double RL_eff = RL;
                double ell_eff = ell_plate + ell_end;
                if (use_graz) {
                    double ug = c->u_g_tmp[idL];
                    double cg = c->c_g_tmp[idL];
                    double Mg = ug / dmax(cg, 1e-8);
                    RL_eff = RL + c->graz_cr * ug;
                    ell_eff = ell_plate + ell_end / (1.0 + c->graz_beta_l * Mg * Mg);
                }
                double wL = cL * sqrt(sig / (ell_eff * h_dep));
                double r_eff = 0.5 * (rW + rL);
                double damp_rate = (RL_eff + 2.0 * CdL * fabs(qL) / r_eff) / ell_eff;
                double inv_lin = dmax(wL / 0.35, damp_rate / 0.80);
                if (inv_lin > max_inv) max_inv = inv_lin;
            }
        }
    }
    return max_inv;
}

static inline void ms_clamp_Q_L(const MultiLinerCtx *c, double *Q, double *L_state) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const size_t n_xt  = (size_t)nx * nth;
    const MultiPREOS *eos = &c->eos;
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nr; j++) {
            double V = c->V[IDX2(i, j, nr)];
            double m_min = 1e-10 * V;
            size_t base = IDX3(i, j, 0, nr, nth);
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double m = Q[0 * ncell + id];
                if (m < m_min) { m = m_min; Q[0 * ncell + id] = m; }
                double m1 = Q[5 * ncell + id], m2 = Q[6 * ncell + id];
                if (m1 < 0.0) m1 = 0.0;
                if (m2 < 0.0) m2 = 0.0;
                if (m1 + m2 > m) {
                    double sc = m / (m1 + m2);
                    m1 *= sc; m2 *= sc;
                }
                Q[5 * ncell + id] = m1;
                Q[6 * ncell + id] = m2;
                if (!eos->is_ideal && eos->b_max_mass > 0.0 && m > (0.94 / eos->b_max_mass) * V) {
                    double Y[3] = { m1 / m, m2 / m, dmax(0.0, 1.0 - (m1 + m2) / m) };
                    MixParams mp; mspr_mix_params(Y, eos, &mp);
                    double m_max = (0.94 / mp.bm) * V;
                    if (m > m_max) {
                        double sc = m_max / m;
                        Q[0 * ncell + id] = m_max;
                        Q[5 * ncell + id] *= sc;
                        Q[6 * ncell + id] *= sc;
                    }
                }
            }
        }
    }
    if (c->has_liner && L_state != NULL && c->liner_mask != NULL) {
        for (int i = 0; i < nx; i++) {
            if (!c->liner_mask[i]) continue;
            size_t base_L = (size_t)i * nth;
            for (int k = 0; k < nth; k++) {
                size_t idL = base_L + k;
                double rL = L_state[0 * n_xt + idL];
                if (rL < 1e-10) { rL = 1e-10; L_state[0 * n_xt + idL] = rL; }
                double r1 = L_state[2 * n_xt + idL], r2 = L_state[3 * n_xt + idL];
                if (r1 < 0.0) r1 = 0.0;
                if (r2 < 0.0) r2 = 0.0;
                if (r1 + r2 > rL) {
                    double sc = rL / (r1 + r2);
                    r1 *= sc; r2 *= sc;
                }
                L_state[2 * n_xt + idL] = r1;
                L_state[3 * n_xt + idL] = r2;
                if (!eos->is_ideal) {
                    double Y[3] = { r1 / rL, r2 / rL, dmax(0.0, 1.0 - (r1 + r2) / rL) };
                    MixParams mp; mspr_mix_params(Y, eos, &mp);
                    double r_max = 0.94 / mp.bm;
                    if (rL > r_max) {
                        double sc = r_max / rL;
                        L_state[0 * n_xt + idL] = r_max;
                        L_state[2 * n_xt + idL] *= sc;
                        L_state[3 * n_xt + idL] *= sc;
                    }
                }
            }
        }
    }
}

/* Exact total invariants across chamber + distributed wall liner:
 *   [0] total mass, [1] total L_z, [2] total E + (Qc/nu1)*m1, [3] total Bilger Z_mix mass */
static inline void ms_invariants(
    const MultiLinerCtx *c, const double *Q, const double *L_state, double out_4[4]
) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const size_t n_xt  = (size_t)nx * nth;
    const double nu1 = c->eos.nu1, nu2 = c->eos.nu2;
    const double Qc_inv_nu1 = c->Q_c / nu1;
    double m = 0.0, L = 0.0, E = 0.0, Z = 0.0;
    for (size_t id = 0; id < ncell; id++) {
        double m0 = Q[0 * ncell + id];
        double m1 = Q[5 * ncell + id];
        double m2 = Q[6 * ncell + id];
        m += m0;
        L += Q[3 * ncell + id];
        E += Q[4 * ncell + id] + Qc_inv_nu1 * m1;
        Z += nu2 * m1 - nu1 * m2 + nu1 * m0;
    }
    if (c->has_liner && L_state != NULL && c->liner_mask != NULL) {
        for (int i = 0; i < nx; i++) {
            if (!c->liner_mask[i]) continue;
            double VL = c->Sm[IDX2(i, nr, nr + 1)] * c->liner_h[i];
            size_t base_L = (size_t)i * nth;
            for (int k = 0; k < nth; k++) {
                size_t idL = base_L + k;
                double m0 = VL * L_state[0 * n_xt + idL];
                double mE = VL * L_state[1 * n_xt + idL];
                double m1 = VL * L_state[2 * n_xt + idL];
                double m2 = VL * L_state[3 * n_xt + idL];
                m += m0;
                E += mE + Qc_inv_nu1 * m1;
                Z += nu2 * m1 - nu1 * m2 + nu1 * m0;
            }
        }
    }
    out_4[0] = m; out_4[1] = L; out_4[2] = E; out_4[3] = Z;
}

void ms_invariants_c(const MultiLinerCtx *c, const double *Q, const double *L_state, double out_4[4]) {
    ms_invariants(c, Q, L_state, out_4);
}

int ms_advance_block_c(
    MultiLinerCtx *c,
    double *Q, double *cav_Pc, double *cav_qt, double *m_inj_io, double *L_state,
    double *t_io, double t_target, double fixed_dt, int max_steps,
    const double *dW_block, int n_dW_rows, int *dW_idx_io,
    int check_cons, const double *init_cons_4, double *max_cons_err_4,
    double dt_cap, double *cum_open_flux_io
) {
    const size_t ncell = (size_t)c->nx * c->nr * c->nth;
    const size_t n_tot = NVAR * ncell;
    const size_t n_rt  = (size_t)c->nr * c->nth;
    const size_t n_xt  = (size_t)c->nx * c->nth;
    const size_t n_ltot = NLINER * n_xt;
    const int n_cav = c->n_cav;
    const int use_cav = (n_cav > 0 && cav_Pc != NULL && cav_qt != NULL);
    const int use_lin = (c->has_liner && L_state != NULL);

    double *Q1 = c->Q1, *R0 = c->R0, *R1 = c->R1;
    double *L1 = c->L1, *dL0 = c->dL0, *dL1 = c->dL1;
    double Pc1[32], qt1[32], dPc0[32], dqt0[32], dPc1[32], dqt1[32];
    double dm0 = 0.0, dm1 = 0.0, t = *t_io, m_inj = *m_inj_io;
    int dW_idx = (dW_idx_io != NULL) ? *dW_idx_io : 0;
    int steps = 0;

    while (t < t_target - 1e-12 && steps < max_steps) {
        double dt;
        if (fixed_dt > 0.0) {
            dt = dmin(fixed_dt, t_target - t);
            if ((steps & 7) == 0) {
                double max_inv = ms_max_inv_dt_c(c, Q, use_lin ? L_state : NULL);
                if (dt * max_inv > 1.05) {
                    c->cfl_guard_hits++;
                    dt = dmin(1.0 / dmax(max_inv, 1e-12), t_target - t);
                }
            }
        } else {
            double max_inv = ms_max_inv_dt_c(c, Q, use_lin ? L_state : NULL);
            dt = dmin(dmin(1.0 / dmax(max_inv, 1e-12), dt_cap), t_target - t);
        }
        const double *q_noise_ptr = NULL;
        if (c->has_noise && t < c->noise_t_off && dW_block != NULL && dW_idx < n_dW_rows) {
            const double *xi = dW_block + (size_t)dW_idx * 6;
            double scale = c->noise_sigma / dt;
            for (size_t m = 0; m < n_rt; m++) {
                double s = 0.0;
                for (int b_i = 0; b_i < 6; b_i++) s += xi[b_i] * c->noise_basis[(size_t)b_i * n_rt + m];
                c->q_noise[m] = scale * s;
            }
            q_noise_ptr = c->q_noise;
            dW_idx++;
        }

        double bf0[3] = {0.0, 0.0, 0.0}, bf1[3] = {0.0, 0.0, 0.0};
        ms_compute_rhs_c(
            c, Q, use_cav ? cav_Pc : NULL, use_cav ? cav_qt : NULL, m_inj,
            use_lin ? L_state : NULL, q_noise_ptr,
            R0, use_cav ? dPc0 : NULL, use_cav ? dqt0 : NULL, &dm0,
            use_lin ? dL0 : NULL, c->track_open_budget ? bf0 : NULL
        );
        for (size_t u = 0; u < n_tot; u++) Q1[u] = Q[u] + dt * R0[u];
        if (use_lin) {
            for (size_t u = 0; u < n_ltot; u++) L1[u] = L_state[u] + dt * dL0[u];
        }
        ms_clamp_Q_L(c, Q1, use_lin ? L1 : NULL);
        if (use_cav) {
            for (int ic = 0; ic < n_cav; ic++) { Pc1[ic] = cav_Pc[ic] + dt * dPc0[ic]; qt1[ic] = cav_qt[ic] + dt * dqt0[ic]; }
        }
        double m_inj1 = m_inj + dt * dm0;
        if (c->has_feed && c->f_check_valve && m_inj1 < 0.0) m_inj1 = 0.0;

        ms_compute_rhs_c(
            c, Q1, use_cav ? Pc1 : NULL, use_cav ? qt1 : NULL, m_inj1,
            use_lin ? L1 : NULL, q_noise_ptr,
            R1, use_cav ? dPc1 : NULL, use_cav ? dqt1 : NULL, &dm1,
            use_lin ? dL1 : NULL, c->track_open_budget ? bf1 : NULL
        );
        double hdt = 0.5 * dt;
        for (size_t u = 0; u < n_tot; u++) Q[u] += hdt * (R0[u] + R1[u]);
        if (use_lin) {
            for (size_t u = 0; u < n_ltot; u++) L_state[u] += hdt * (dL0[u] + dL1[u]);
        }
        ms_clamp_Q_L(c, Q, use_lin ? L_state : NULL);
        if (use_cav) {
            for (int ic = 0; ic < n_cav; ic++) { cav_Pc[ic] += hdt * (dPc0[ic] + dPc1[ic]); cav_qt[ic] += hdt * (dqt0[ic] + dqt1[ic]); }
        }
        m_inj += hdt * (dm0 + dm1);
        if (c->has_feed && c->f_check_valve && m_inj < 0.0) m_inj = 0.0;

        if (c->track_open_budget && cum_open_flux_io != NULL) {
            cum_open_flux_io[0] += hdt * (bf0[0] + bf1[0]);
            cum_open_flux_io[1] += hdt * (bf0[1] + bf1[1]);
            cum_open_flux_io[2] += hdt * (bf0[2] + bf1[2]);
        }
        t += dt;
        steps++;

        if (check_cons && init_cons_4 != NULL && max_cons_err_4 != NULL) {
            double invc[4];
            ms_invariants(c, Q, use_lin ? L_state : NULL, invc);
            double em = fabs(invc[0] - init_cons_4[0]) / dmax(fabs(init_cons_4[0]), 1e-12);
            double eL = fabs(invc[1] - init_cons_4[1]) / dmax(fabs(init_cons_4[1]), 1.0);
            double eE = fabs(invc[2] - init_cons_4[2]) / dmax(fabs(init_cons_4[2]), 1e-12);
            double eZ = fabs(invc[3] - init_cons_4[3]) / dmax(fabs(init_cons_4[3]), 1e-12);
            if (em > max_cons_err_4[0]) max_cons_err_4[0] = em;
            if (eL > max_cons_err_4[1]) max_cons_err_4[1] = eL;
            if (eE > max_cons_err_4[2]) max_cons_err_4[2] = eE;
            if (eZ > max_cons_err_4[3]) max_cons_err_4[3] = eZ;
        }
    }
    *t_io = t; *m_inj_io = m_inj;
    if (dW_idx_io != NULL) *dW_idx_io = dW_idx;
    return steps;
}

double ms_relax_axi_block_c(
    MultiLinerCtx *c, double *Q, double *t_io, double t_target, double dt_cap, double rhs_tol
) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const size_t n_tot = NVAR * ncell;
    double *Q1 = c->Q1, *R0 = c->R0, *R1 = c->R1;
    double dm0 = 0.0, dm1 = 0.0, t = *t_io, rhs_max = 1e30;

    while (t < t_target - 1e-12) {
        double max_inv = ms_max_inv_dt_c(c, Q, NULL);
        double dt = dmin(dmin(1.0 / dmax(max_inv, 1e-12), dt_cap), t_target - t);
        ms_compute_rhs_c(c, Q, NULL, NULL, c->M_c, NULL, NULL, R0, NULL, NULL, &dm0, NULL, NULL);
        rhs_max = 0.0;
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < nr; j++) {
                double inv_V = 1.0 / c->V[IDX2(i, j, nr)];
                size_t id = IDX3(i, j, 0, nr, nth);
                for (int v = 0; v < NVAR; v++) {
                    double r_abs = fabs(R0[v * ncell + id]) * inv_V;
                    if (r_abs > rhs_max) rhs_max = r_abs;
                }
            }
        }
        if (rhs_max < rhs_tol) break;
        for (size_t u = 0; u < n_tot; u++) Q1[u] = Q[u] + dt * R0[u];
        ms_clamp_Q_L(c, Q1, NULL);
        ms_compute_rhs_c(c, Q1, NULL, NULL, c->M_c, NULL, NULL, R1, NULL, NULL, &dm1, NULL, NULL);
        double hdt = 0.5 * dt;
        for (size_t u = 0; u < n_tot; u++) Q[u] += hdt * (R0[u] + R1[u]);
        ms_clamp_Q_L(c, Q, NULL);
        t += dt;
    }
    *t_io = t;
    return rhs_max;
}
