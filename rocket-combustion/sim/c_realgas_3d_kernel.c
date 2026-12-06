/*
 * High-Performance C99 RHS & RK2 Kernel for 6-Equation 3D Cylindrical Compressible
 * Navier-Stokes + Supercritical Peng-Robinson Real-Gas EOS + 1-Step Arrhenius Kinetics:
 *   - Conserved fields (NVAR = 6): rho, rho*u, rho*v, r*rho*w, E, rho*Y_f
 *   - Real-Gas Peng-Robinson Cubic EOS (1976):
 *       p(rho, T) = rho*R*T / (1 - b*rho) - a(T)*rho^2 / (1 + 2*b*rho - b^2*rho^2)
 *       a(T) = a_c * [1 + kappa * (1 - sqrt(T / T_c))]^2
 *       e(rho, T) = c_v,ig * T + (T * a'(T) - a(T)) * K_1(rho)
 *       c_v(rho, T) = c_v,ig + T * a''(T) * K_1(rho) >= c_v,ig > 0
 *       c_PR^2 = (dp/drho)_T + (T / (rho^2 * c_v)) * (dp/dT)_rho^2
 *     Reduces BIT-EXACTLY (0.00e+00) to ideal gas (gamma = 1.25) when a_c = b = 0.
 *   - Exact closed-form quadratic T(rho, p) at cell faces (zero iteration);
 *     strictly convex global Newton inversion e(rho, T) -> T (3-5 steps to 1e-13).
 *   - Selectable TVD Flux Limiters (limiter_id):
 *       0 = van Leer, 1 = minmod, 2 = van Albada (1982; C^0 at a*b=0, C^inf for a*b>0).
 *   - Exact axis-regularized viscous shear tau_{r theta} = mu * r * d(w/r)/dr,
 *     exact metric-corrected curved-bell viscous stresses, partial-span no-slip baffles,
 *     exact-area Tri-Band Helmholtz cavities, Crocco-Cheng feed-system chugging,
 *     and coupled-path Brownian stochastic forcing.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GAMMA   1.25
#define GM1     0.25
#define INV_GM1 4.0
#define CV_IG   4.0
#define CP_IG   5.0
#define R_GAS   1.0
#define P_BAR   0.80
#define T_B     0.80
#define PR_VAL  0.72
#define SC_VAL  0.72
#define NVAR    6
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
 * Exact Peng-Robinson Real-Gas EOS Primitives (bit-exact ideal at a_c=b=0)
 * ========================================================================= */

static inline double pr_K1(double rho, double b) {
    double br = b * rho;
    if (br < 1e-12) return rho;
    double num = 1.0 + (1.0 + SQRT2) * br;
    double den = 1.0 + (1.0 - SQRT2) * br;
    return log(num / den) / (2.0 * SQRT2 * b);
}

static inline void pr_a_derivs(double T, double ac, double Tc, double kap,
                               double *a_out, double *ap_out, double *app_out) {
    double Tcl = dmax(T, 1e-4);
    double s = sqrt(Tcl / Tc);
    double g = 1.0 + kap * (1.0 - s);
    *a_out   = ac * g * g;
    *ap_out  = -ac * kap * g / sqrt(Tcl * Tc);
    *app_out = ac * kap * (1.0 + kap) / (2.0 * Tcl * sqrt(Tcl * Tc));
}

static inline double pr_e_from_rho_T(double rho, double T, double ac, double b, double Tc, double kap) {
    if (ac == 0.0 && b == 0.0) return CV_IG * T;
    double a, ap, app;
    pr_a_derivs(T, ac, Tc, kap, &a, &ap, &app);
    return CV_IG * T + (T * ap - a) * pr_K1(rho, b);
}

static inline double pr_s_from_rho_T(double rho, double T, double ac, double b, double Tc, double kap) {
    double r_s = dmax(rho, 1e-10);
    double T_s = dmax(T, 1e-4);
    if (ac == 0.0 && b == 0.0) return CV_IG * log(T_s) - R_GAS * log(r_s);
    double r_c = dmin(r_s, 0.96 / b);
    double a, ap, app;
    pr_a_derivs(T_s, ac, Tc, kap, &a, &ap, &app);
    (void)a; (void)app;
    return CV_IG * log(T_s) + R_GAS * log(1.0 / r_c - b) + ap * pr_K1(r_c, b);
}

static inline void pr_props_from_rho_T(
    double rho, double T, double ac, double b, double Tc, double kap,
    double *p_out, double *e_out, double *c_out, double *cv_out, double *gam_gru_out
) {
    if (ac == 0.0 && b == 0.0) {
        double p = rho * R_GAS * T;
        *p_out = p;
        *e_out = CV_IG * T;
        *c_out = sqrt(GAMMA * R_GAS * T);
        if (cv_out) *cv_out = CV_IG;
        if (gam_gru_out) *gam_gru_out = GM1;
        return;
    }
    double r_safe = dmin(dmax(rho, 1e-10), 0.96 / b);
    double T_safe = dmax(T, 1e-4);
    double a, ap, app;
    pr_a_derivs(T_safe, ac, Tc, kap, &a, &ap, &app);
    double br = b * r_safe;
    double omb = 1.0 - br;
    double D = 1.0 + 2.0 * br - br * br;
    double K1 = pr_K1(r_safe, b);

    double p = r_safe * R_GAS * T_safe / omb - a * r_safe * r_safe / D;
    double e = CV_IG * T_safe + (T_safe * ap - a) * K1;
    double cv = CV_IG + T_safe * app * K1;
    double dp_dT = r_safe * R_GAS / omb - ap * r_safe * r_safe / D;
    double dp_dr = R_GAS * T_safe / (omb * omb) - 2.0 * a * r_safe * (1.0 + br) / (D * D);
    double c2 = dp_dr + (T_safe / (r_safe * r_safe * cv)) * dp_dT * dp_dT;

    *p_out = p;
    *e_out = e;
    *c_out = sqrt(dmax(c2, 1e-8));
    if (cv_out) *cv_out = cv;
    if (gam_gru_out) *gam_gru_out = dp_dT / (r_safe * cv);
}

/* Closed-form exact quadratic T(rho, p) + e, c for Peng-Robinson (zero iteration, single sqrt/log!) */
static inline void pr_T_e_c_from_rho_p(
    double rho, double p, double ac, double b, double Tc, double kap,
    double *T_out, double *e_out, double *c_out, long long *diag
) {
    if (ac == 0.0 && b == 0.0) {
        double r_s = dmax(rho, 1e-10);
        if (diag && p < 1e-10) diag[2]++;
        double p_s = dmax(p, 1e-10);
        *T_out = p_s / (r_s * R_GAS);
        *e_out = p_s * INV_GM1 / r_s;
        *c_out = sqrt(GAMMA * p_s / r_s);
        return;
    }
    double r_safe = dmin(dmax(rho, 1e-10), 0.96 / b);
    if (diag && p < 1e-10) diag[2]++;
    double p_safe = dmax(p, 1e-10);
    double br = b * r_safe;
    double omb = 1.0 - br;
    double inv_omb = 1.0 / omb;
    double D = 1.0 + 2.0 * br - br * br;
    double inv_D = 1.0 / D;
    double r2_D = (r_safe * r_safe) * inv_D;
    double opk = 1.0 + kap;

    /* Exact quadratic in s = sqrt(T / Tc): A_q*s^2 + B_q*s + C_q = 0 */
    double Aq = (r_safe * R_GAS * Tc) * inv_omb - ac * kap * kap * r2_D;
    double Bq = 2.0 * ac * kap * opk * r2_D;
    double Cq = -p_safe - ac * opk * opk * r2_D;
    double disc = dmax(Bq * Bq - 4.0 * Aq * Cq, 0.0);
    double s = (-2.0 * Cq) / (Bq + sqrt(disc));
    double T = Tc * s * s;
    if (T < 1e-4) {
        if (diag) diag[4]++;
        T = 1e-4; s = sqrt(T / Tc);
    }

    double g = 1.0 + kap * (1.0 - s);
    double a = ac * g * g;
    double inv_sTc = 1.0 / (s * Tc);
    double ap = -ac * kap * g * inv_sTc;
    double app = ac * kap * opk / (2.0 * T * s * Tc);
    double K1 = pr_K1(r_safe, b);
    double e_val = CV_IG * T + (T * ap - a) * K1;
    double cv = CV_IG + T * app * K1;
    double dp_dT = r_safe * R_GAS * inv_omb - ap * r2_D;
    double dp_dr = R_GAS * T * (inv_omb * inv_omb) - 2.0 * a * r_safe * (1.0 + br) * (inv_D * inv_D);
    double c2 = dp_dr + (T / (r_safe * r_safe * cv)) * dp_dT * dp_dT;
    if (diag && c2 < 1e-8) diag[3]++;

    *T_out = T;
    *e_out = e_val;
    *c_out = sqrt(dmax(c2, 1e-8));
}

/* Strictly convex global Newton inversion e(rho, T) -> T, p, c, cv (single K1 log!) */
static inline void pr_p_T_c_from_rho_e(
    double rho, double e, double ac, double b, double Tc, double kap,
    double *p_out, double *T_out, double *c_out, double *cv_out, long long *diag
) {
    if (ac == 0.0 && b == 0.0) {
        double r_s = dmax(rho, 1e-10);
        double T = dmax(e * GM1, 1e-4);
        double p_raw = r_s * R_GAS * T;
        if (diag && p_raw < 1e-10) diag[2]++;
        double p = dmax(p_raw, 1e-10);
        *p_out = p;
        *T_out = T;
        *c_out = sqrt(GAMMA * p / r_s);
        if (cv_out) *cv_out = CV_IG;
        return;
    }
    double r_safe = dmin(dmax(rho, 1e-10), 0.96 / b);
    double K1 = pr_K1(r_safe, b);
    double opk = 1.0 + kap;
    double inv_Tc = 1.0 / Tc;
    double T = dmax((e + ac * opk * opk * K1) / CV_IG, 0.05);
    double a = 0.0, ap = 0.0, app = 0.0;
    for (int it = 0; it < 12; it++) {
        double s = sqrt(T * inv_Tc);
        double g = 1.0 + kap * (1.0 - s);
        a = ac * g * g;
        ap = -ac * kap * g / (s * Tc);
        app = ac * kap * opk / (2.0 * T * s * Tc);
        double f = CV_IG * T + (T * ap - a) * K1 - e;
        double df = CV_IG + T * app * K1;
        double dT = -f / df;
        T = dmax(T + dT, 1e-4);
        if (fabs(dT) <= 1e-13 * T) break;
    }
    double s = sqrt(T * inv_Tc);
    double g = 1.0 + kap * (1.0 - s);
    a = ac * g * g;
    ap = -ac * kap * g / (s * Tc);
    app = ac * kap * opk / (2.0 * T * s * Tc);
    double br = b * r_safe;
    double omb = 1.0 - br;
    double inv_omb = 1.0 / omb;
    double D = 1.0 + 2.0 * br - br * br;
    double inv_D = 1.0 / D;
    double r2_D = (r_safe * r_safe) * inv_D;
    double p_v = r_safe * R_GAS * T * inv_omb - a * r2_D;
    double cv_v = CV_IG + T * app * K1;
    double dp_dT = r_safe * R_GAS * inv_omb - ap * r2_D;
    double dp_dr = R_GAS * T * (inv_omb * inv_omb) - 2.0 * a * r_safe * (1.0 + br) * (inv_D * inv_D);
    double c2 = dp_dr + (T / (r_safe * r_safe * cv_v)) * dp_dT * dp_dT;

    if (diag) {
        if (dp_dr <= 0.0) diag[0]++;
        double p_c = 0.0777960739 * R_GAS * Tc / b;
        if (T < Tc && p_v < p_c) diag[1]++;
        if (p_v < 1e-10) diag[2]++;
        if (c2 < 1e-8) diag[3]++;
    }

    *p_out = dmax(p_v, 1e-10);
    *T_out = T;
    *c_out = sqrt(dmax(c2, 1e-8));
    if (cv_out) *cv_out = cv_v;
}

/* Exact cubic solver for PR density rho(p, T) (used at faceplate inlet BC) */
static inline double pr_rho_from_p_T(double p, double T, double ac, double b, double Tc, double kap) {
    if (ac == 0.0 && b == 0.0) return dmax(p, 1e-10) / (R_GAS * dmax(T, 1e-4));
    double p_s = dmax(p, 1e-10);
    double T_s = dmax(T, 1e-4);
    double a, ap, app;
    pr_a_derivs(T_s, ac, Tc, kap, &a, &ap, &app);
    (void)ap; (void)app;
    double RT = R_GAS * T_s;
    double A = a * p_s / (RT * RT);
    double B = b * p_s / RT;

    /* Z^3 + c2*Z^2 + c1*Z + c0 = 0 */
    double c2 = -(1.0 - B);
    double c1 = A - 3.0 * B * B - 2.0 * B;
    double c0 = -(A * B - B * B - B * B * B);

    double q = (3.0 * c1 - c2 * c2) / 9.0;
    double r = (9.0 * c2 * c1 - 27.0 * c0 - 2.0 * c2 * c2 * c2) / 54.0;
    double disc = q * q * q + r * r;
    double Z = 1.0;
    if (disc >= 0.0) {
        double sd = sqrt(disc);
        double s1 = cbrt(r + sd);
        double s2 = cbrt(r - sd);
        Z = -c2 / 3.0 + s1 + s2;
    } else {
        double rho_t = sqrt(-q * q * q);
        double th = acos(dclip(r / rho_t, -1.0, 1.0));
        double sq = 2.0 * sqrt(-q);
        double z1 = -c2 / 3.0 + sq * cos(th / 3.0);
        double z2 = -c2 / 3.0 + sq * cos((th + 2.0 * M_PI) / 3.0);
        double z3 = -c2 / 3.0 + sq * cos((th + 4.0 * M_PI) / 3.0);
        /* Pick smallest physical root Z > B (liquid-like branch if subcritical) */
        Z = 1e30;
        if (z1 > B && z1 < Z) Z = z1;
        if (z2 > B && z2 < Z) Z = z2;
        if (z3 > B && z3 < Z) Z = z3;
        if (Z > 1e20) Z = dmax(dmax(z1, z2), z3);
    }
    /* 3 Newton polish iterations on the cubic */
    for (int it = 0; it < 3; it++) {
        double f = ((Z + c2) * Z + c1) * Z + c0;
        double df = (3.0 * Z + 2.0 * c2) * Z + c1;
        if (fabs(df) > 1e-14) Z -= f / df;
    }
    Z = dmax(Z, B * 1.02);
    return p_s / (Z * RT);
}

/* Exact 2D Newton isentropic PR inlet: solves p(rho,T)=p_in and s(rho,T)=s(rho_in0,T_in0) to ~1e-15 */
static inline void pr_isentropic_inlet(
    double p_in, double T_in0, double rho_in0, double ac, double b, double Tc, double kap,
    double *rho_out, double *T_out, double *e_out
) {
    if (ac == 0.0 && b == 0.0) {
        double inv_g = 1.0 / GAMMA;
        double ri = rho_in0 * pow(p_in / P_BAR, inv_g);
        *rho_out = ri;
        *T_out = p_in / (ri * R_GAS);
        *e_out = p_in * INV_GM1 / ri;
        return;
    }
    /* Initial guess from 2-step midpoint predictor */
    double dp = p_in - P_BAR;
    double p_chk, e_chk, c0, cv0, G0;
    pr_props_from_rho_T(rho_in0, T_in0, ac, b, Tc, kap, &p_chk, &e_chk, &c0, &cv0, &G0);
    double dTdp_0 = G0 * T_in0 / (rho_in0 * c0 * c0);
    double p_mid = P_BAR + 0.5 * dp;
    double T_mid = dmax(T_in0 + 0.5 * dp * dTdp_0, 0.05);
    double r_mid = pr_rho_from_p_T(p_mid, T_mid, ac, b, Tc, kap);
    double c1, cv1, G1;
    pr_props_from_rho_T(r_mid, T_mid, ac, b, Tc, kap, &p_chk, &e_chk, &c1, &cv1, &G1);
    double dTdp_1 = G1 * T_mid / (r_mid * c1 * c1);
    double T_i = dmax(T_in0 + dp * dTdp_1, 0.05);
    double r_i = pr_rho_from_p_T(p_in, T_i, ac, b, Tc, kap);

    /* Exact 2D Newton polish on F1 = p(r,T) - p_in = 0, F2 = s(r,T) - s0 = 0 */
    double s0 = pr_s_from_rho_T(rho_in0, T_in0, ac, b, Tc, kap);
    double r_hi_lim = 0.96 / b;
    for (int it = 0; it < 10; it++) {
        double a, ap, app;
        pr_a_derivs(T_i, ac, Tc, kap, &a, &ap, &app);
        double br = b * r_i;
        double omb = 1.0 - br;
        double inv_omb = 1.0 / omb;
        double D = 1.0 + 2.0 * br - br * br;
        double inv_D = 1.0 / D;
        double r2_D = (r_i * r_i) * inv_D;
        double K1 = pr_K1(r_i, b);

        double p_v = r_i * R_GAS * T_i * inv_omb - a * r2_D;
        double s_v = CV_IG * log(T_i) + R_GAS * log(1.0 / r_i - b) + ap * K1;
        double F1 = p_v - p_in;
        double F2 = s_v - s0;
        if (fabs(F1) <= 1e-14 * dmax(p_in, 1.0) && fabs(F2) <= 1e-14 * CV_IG) break;

        double cv_v = CV_IG + T_i * app * K1;
        double dp_dT = r_i * R_GAS * inv_omb - ap * r2_D;
        double dp_dr = R_GAS * T_i * (inv_omb * inv_omb) - 2.0 * a * r_i * (1.0 + br) * (inv_D * inv_D);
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
    *e_out = pr_e_from_rho_T(r_i, T_i, ac, b, Tc, kap);
}

/* Public diagnostic helper for exact Newton isentrope audit from Python */
void rg_isentropic_inlet_c(
    double p_in, double T_in0, double rho_in0, double ac, double b, double Tc, double kap,
    double *rho_out, double *T_out, double *e_out, double *ds_out
) {
    pr_isentropic_inlet(p_in, T_in0, rho_in0, ac, b, Tc, kap, rho_out, T_out, e_out);
    double s0 = pr_s_from_rho_T(rho_in0, T_in0, ac, b, Tc, kap);
    double s1 = pr_s_from_rho_T(*rho_out, *T_out, ac, b, Tc, kap);
    *ds_out = s1 - s0;
}

/* =========================================================================
 * General Real-Gas 6-Variable HLLC Riemann Solver
 * ========================================================================= */
static inline void hllc_6var_pr(
    double rL, double vnL, double vt1L, double vt2L, double pL, double yfL,
    double rR, double vnR, double vt1R, double vt2R, double pR, double yfR,
    double ac, double b, double Tc, double kap,
    double F[6], long long *diag
) {
    double TL, eL, cL, TR, eR, cR;
    pr_T_e_c_from_rho_p(rL, pL, ac, b, Tc, kap, &TL, &eL, &cL, diag);
    pr_T_e_c_from_rho_p(rR, pR, ac, b, Tc, kap, &TR, &eR, &cR, diag);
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
    F[5] = (fm >= 0.0) ? (fm * yfL) : (fm * yfR);
}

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
    int has_noise;
    int track_open_budget;
    int limiter_id;         /* 0 = van_leer, 1 = minmod, 2 = van_albada */

    double M_c, dth, mu, k_th, D_f;
    double pr_ac, pr_b, pr_Tc, pr_kap;
    double T_in0, rho_in0, Y_f_in, Q_c;
    double Arxn, theta_a, n_rxn;
    double f_psi, f_tau_inj, p_face_base, A_in_tot;
    double cfl, noise_sigma, noise_t_off;

    const double *dx_c, *dx_f, *dx_span, *wL_xf, *wR_xf;
    const double *deta_c, *deta_f, *deta_span, *wL_ef, *wR_ef;
    const double *Rm, *V, *r_bar, *Sx, *r_xf, *Sm, *nxe, *nre, *r_ef;
    const double *S_th, *r_thf, *hoop, *eta_Rp_c, *eta_Rp_xf, *dn_wall;
    const double *dA_in, *p_in_base;

    const uint8_t *baffle_th_face;
    const uint8_t *baffle_slope_zero;

    const double *cav_Vk, *cav_wH, *cav_xiH, *cav_rnl, *cav_W;
    const double *wf_noise, *noise_basis;

    double *P;       /* 6 * nx * nr * nth */
    double *Px;      /* 6 * (nx+4) * nr * nth */
    double *Pe;      /* 6 * nx * (nr+4) * nth */
    double *T_c;     /* nx * nr * nth */
    double *Tx;      /* (nx+4) * nr * nth */
    double *Te;      /* nx * (nr+4) * nth */
    double *du_dr_c, *dv_dr_c, *dw_dr_c, *dT_dr_c, *dyf_dr_c;
    double *du_dx_c, *dv_dx_c, *dw_dx_c, *dT_dx_c, *dyf_dx_c;
    double *du_dt_c, *dv_dt_c, *dw_dt_c;
    double *port_flux, *p_in_face, *q_noise;
    double *Q1, *R0, *R1;
    long long diag_counts[5]; /* [0]=spinodal, [1]=subcrit_dome, [2]=p_clamp, [3]=c2_clamp, [4]=T_clamp */
} RealGasCtx;

static inline size_t IDX3(int i, int j, int k, int nr, int nth) {
    return ((size_t)i * nr + j) * nth + k;
}
static inline size_t IDX2(int i, int j, int n2) {
    return (size_t)i * n2 + j;
}

RealGasCtx *rg_create_ctx(
    int nx, int nr, int nth, int mode,
    int outer_wall_noslip, int has_baffles, int baffle_noslip,
    int has_feed, int f_nl, int f_check_valve, int n_cav,
    int has_noise, int track_open_budget, int limiter_id,
    double M_c, double dth, double mu, double k_th, double D_f,
    double pr_ac, double pr_b, double pr_Tc, double pr_kap,
    double T_in0, double rho_in0, double Y_f_in, double Q_c,
    double Arxn, double theta_a, double n_rxn,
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
    const double *wf_noise, const double *noise_basis
) {
    RealGasCtx *c = (RealGasCtx *)calloc(1, sizeof(RealGasCtx));
    if (!c) return NULL;
    c->nx = nx; c->nr = nr; c->nth = nth; c->mode = mode;
    c->outer_wall_noslip = outer_wall_noslip;
    c->has_baffles = has_baffles; c->baffle_noslip = baffle_noslip;
    c->has_feed = has_feed; c->f_nl = f_nl; c->f_check_valve = f_check_valve;
    c->n_cav = n_cav; c->has_noise = has_noise; c->track_open_budget = track_open_budget;
    c->limiter_id = limiter_id;

    c->M_c = M_c; c->dth = dth; c->mu = mu; c->k_th = k_th; c->D_f = D_f;
    c->pr_ac = pr_ac; c->pr_b = pr_b; c->pr_Tc = pr_Tc; c->pr_kap = pr_kap;
    c->T_in0 = T_in0; c->rho_in0 = rho_in0; c->Y_f_in = Y_f_in; c->Q_c = Q_c;
    c->Arxn = Arxn; c->theta_a = theta_a; c->n_rxn = n_rxn;
    c->f_psi = f_psi; c->f_tau_inj = f_tau_inj; c->p_face_base = p_face_base; c->A_in_tot = A_in_tot;
    c->cfl = cfl; c->noise_sigma = noise_sigma; c->noise_t_off = noise_t_off;

    c->dx_c = dx_c; c->dx_f = dx_f; c->dx_span = dx_span; c->wL_xf = wL_xf; c->wR_xf = wR_xf;
    c->deta_c = deta_c; c->deta_f = deta_f; c->deta_span = deta_span; c->wL_ef = wL_ef; c->wR_ef = wR_ef;
    c->Rm = Rm; c->V = V; c->r_bar = r_bar; c->Sx = Sx; c->r_xf = r_xf;
    c->Sm = Sm; c->nxe = nxe; c->nre = nre; c->r_ef = r_ef;
    c->S_th = S_th; c->r_thf = r_thf; c->hoop = hoop; c->eta_Rp_c = eta_Rp_c; c->eta_Rp_xf = eta_Rp_xf; c->dn_wall = dn_wall;
    c->dA_in = dA_in; c->p_in_base = p_in_base;
    c->baffle_th_face = baffle_th_face; c->baffle_slope_zero = baffle_slope_zero;
    c->cav_Vk = cav_Vk; c->cav_wH = cav_wH; c->cav_xiH = cav_xiH; c->cav_rnl = cav_rnl; c->cav_W = cav_W;
    c->wf_noise = wf_noise; c->noise_basis = noise_basis;

    size_t ncell = (size_t)nx * nr * nth;
    size_t n_rt  = (size_t)nr * nth;
    c->P   = (double *)malloc(NVAR * ncell * sizeof(double));
    c->Px  = (double *)malloc(NVAR * (size_t)(nx + 4) * n_rt * sizeof(double));
    c->Pe  = (double *)malloc(NVAR * (size_t)nx * (nr + 4) * nth * sizeof(double));
    c->T_c = (double *)malloc(ncell * sizeof(double));
    c->Tx  = (double *)malloc((size_t)(nx + 4) * n_rt * sizeof(double));
    c->Te  = (double *)malloc((size_t)nx * (nr + 4) * nth * sizeof(double));

    c->du_dr_c  = (double *)malloc(ncell * sizeof(double));
    c->dv_dr_c  = (double *)malloc(ncell * sizeof(double));
    c->dw_dr_c  = (double *)malloc(ncell * sizeof(double));
    c->dT_dr_c  = (double *)malloc(ncell * sizeof(double));
    c->dyf_dr_c = (double *)malloc(ncell * sizeof(double));
    c->du_dx_c  = (double *)malloc(ncell * sizeof(double));
    c->dv_dx_c  = (double *)malloc(ncell * sizeof(double));
    c->dw_dx_c  = (double *)malloc(ncell * sizeof(double));
    c->dT_dx_c  = (double *)malloc(ncell * sizeof(double));
    c->dyf_dx_c = (double *)malloc(ncell * sizeof(double));
    c->du_dt_c  = (double *)malloc(ncell * sizeof(double));
    c->dv_dt_c  = (double *)malloc(ncell * sizeof(double));
    c->dw_dt_c  = (double *)malloc(ncell * sizeof(double));

    c->port_flux = (double *)calloc(n_rt, sizeof(double));
    c->p_in_face = (double *)calloc(n_rt, sizeof(double));
    c->q_noise   = (double *)calloc(n_rt, sizeof(double));
    c->Q1 = (double *)malloc(NVAR * ncell * sizeof(double));
    c->R0 = (double *)malloc(NVAR * ncell * sizeof(double));
    c->R1 = (double *)malloc(NVAR * ncell * sizeof(double));
    return c;
}

void rg_free_ctx(RealGasCtx *c) {
    if (!c) return;
    free(c->P); free(c->Px); free(c->Pe);
    free(c->T_c); free(c->Tx); free(c->Te);
    free(c->du_dr_c); free(c->dv_dr_c); free(c->dw_dr_c); free(c->dT_dr_c); free(c->dyf_dr_c);
    free(c->du_dx_c); free(c->dv_dx_c); free(c->dw_dx_c); free(c->dT_dx_c); free(c->dyf_dx_c);
    free(c->du_dt_c); free(c->dv_dt_c); free(c->dw_dt_c);
    free(c->port_flux); free(c->p_in_face); free(c->q_noise);
    free(c->Q1); free(c->R0); free(c->R1);
    free(c);
}

void rg_reset_diag_c(RealGasCtx *c) {
    if (!c) return;
    for (int i = 0; i < 5; i++) c->diag_counts[i] = 0;
}

void rg_get_diag_c(const RealGasCtx *c, long long out_5[5]) {
    if (!c || !out_5) return;
    for (int i = 0; i < 5; i++) out_5[i] = c->diag_counts[i];
}

void rg_compute_rhs_c(
    RealGasCtx *c,
    const double *Q,
    const double *cav_Pc, const double *cav_qt,
    double m_inj_now,
    const double *q_noise_step,
    double *res,
    double *dPc_out, double *dqt_out,
    double *dm_inj_out,
    double *b_flux_out
) {
    const int nx = c->nx, nr = c->nr, nth = c->nth, mode = c->mode;
    const int lim_id = c->limiter_id;
    const size_t n_rt = (size_t)nr * nth;
    const size_t ncell = (size_t)nx * n_rt;
    const double ac = c->pr_ac, b = c->pr_b, Tc = c->pr_Tc, kap = c->pr_kap;

    double *P = c->P, *Px = c->Px, *Pe = c->Pe;
    double *T_c = c->T_c, *Tx = c->Tx, *Te = c->Te;
    memset(res, 0, NVAR * ncell * sizeof(double));

    /* 1. Convert conserved Q (6 vars) -> primitive P (rho, u, v, w, p, Y_f) + exact T_c */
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
                double yf = dclip(Q[5 * ncell + id] * inv_Vr, 0.0, 1.0);

                double p_val, T_val, c_val;
                pr_p_T_c_from_rho_e(rho, e_int, ac, b, Tc, kap, &p_val, &T_val, &c_val, NULL, c->diag_counts);
                (void)c_val;

                P[0 * ncell + id] = rho;
                P[1 * ncell + id] = u;
                P[2 * ncell + id] = v;
                P[3 * ncell + id] = w;
                P[4 * ncell + id] = p_val;
                P[5 * ncell + id] = yf;
                T_c[id] = T_val;
            }
        }
    }

    /* 2. Build Px (6, nx+4, nr, nth) & Tx ((nx+4), nr, nth) with axial BCs */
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
        for (size_t m = 0; m < n_rt; m++) {
            double pi = dmax(P[4 * ncell + m], 0.05);
            double ri, Ti, ei;
            pr_isentropic_inlet(pi, c->T_in0, c->rho_in0, ac, b, Tc, kap, &ri, &Ti, &ei);
            (void)ei;
            double m_net = m_in_eff - (use_cav ? port_flux[m] : 0.0);
            double ui = m_net / ri;
            double yfi = (m_net >= 0.0) ? c->Y_f_in : P[5 * ncell + m];
            p_in_face[m] = pi;
            for (int kg = 0; kg < 2; kg++) {
                size_t off = (size_t)kg * n_rt + m;
                Px[0 * px_stride_v + off] = ri;
                Px[1 * px_stride_v + off] = ui;
                Px[2 * px_stride_v + off] = 0.0;
                Px[3 * px_stride_v + off] = 0.0;
                Px[4 * px_stride_v + off] = pi;
                Px[5 * px_stride_v + off] = yfi;
                Tx[off] = Ti;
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

    /* 3. Axial MUSCL + Real-Gas HLLC */
    double fm_net = 0.0, fE_net = 0.0;
    const double *dx_c = c->dx_c, *dx_f = c->dx_f;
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
                double Fg[6];
                if (f == 0 && set_exact_inlet_flux) {
                    double ri = Px[0 * px_stride_v + m], ui = Px[1 * px_stride_v + m];
                    double pi = Px[4 * px_stride_v + m], yfi = Px[5 * px_stride_v + m];
                    double Ti = Tx[m];
                    double ei = pr_e_from_rho_T(ri, Ti, ac, b, Tc, kap);
                    double Ei = ri * (ei + 0.5 * ui * ui);
                    Fg[0] = ri * ui;
                    Fg[1] = ri * ui * ui + pi;
                    Fg[2] = 0.0;
                    Fg[3] = 0.0;
                    Fg[4] = (Ei + pi) * ui;
                    Fg[5] = (ri * ui) * yfi;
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
                        qL[0] = qR[0]; qL[1] = -qR[1]; qL[2] = qR[2]; qL[3] = qR[3]; qL[4] = qR[4]; qL[5] = qR[5];
                    } else if (mode == 1 && f == nx) {
                        qR[0] = qL[0]; qR[1] = -qL[1]; qR[2] = qL[2]; qR[3] = qL[3]; qR[4] = qL[4]; qR[5] = qL[5];
                    }
                    hllc_6var_pr(
                        dmax(qL[0], 1e-10), qL[1], qL[2], qL[3], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                        dmax(qR[0], 1e-10), qR[1], qR[2], qR[3], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                        ac, b, Tc, kap, Fg, c->diag_counts
                    );
                }
                double Fq[NVAR];
                Fq[0] = Sx_fj * Fg[0]; Fq[1] = Sx_fj * Fg[1]; Fq[2] = Sx_fj * Fg[2];
                Fq[3] = Sx_fj * rxf_fj * Fg[3]; Fq[4] = Sx_fj * Fg[4]; Fq[5] = Sx_fj * Fg[5];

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
                        fE_net += Fq[4] + c->Q_c * Fq[5];
                    } else if (f == nx) {
                        fm_net -= Fq[0];
                        fE_net -= Fq[4] + c->Q_c * Fq[5];
                    }
                }
            }
        }
    }

    /* 4. Build Pe (6, nx, nr+4, nth) & Te (nx, nr+4, nth) + Radial MUSCL + Real-Gas HLLC */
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
                if (jf == nr) {
                    vnR = -vnL; vt1R = vt1L;
                    qR[0] = qL[0]; qR[3] = qL[3]; qR[4] = qL[4]; qR[5] = qL[5];
                } else {
                    vnR = nxe_f * qR[1] + nre_f * qR[2]; vt1R = -nre_f * qR[1] + nxe_f * qR[2];
                }
                double Feg[6];
                hllc_6var_pr(
                    dmax(qL[0], 1e-10), vnL, vt1L, qL[3], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                    dmax(qR[0], 1e-10), vnR, vt1R, qR[3], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                    ac, b, Tc, kap, Feg, c->diag_counts
                );
                double Fq[NVAR];
                Fq[0] = Sm_f * Feg[0];
                Fq[1] = Sm_f * (nxe_f * Feg[1] - nre_f * Feg[2]);
                Fq[2] = Sm_f * (nre_f * Feg[1] + nxe_f * Feg[2]);
                Fq[3] = Sm_f * ref_f * Feg[3];
                Fq[4] = Sm_f * Feg[4]; Fq[5] = Sm_f * Feg[5];

                size_t idL = IDX3(i, jf - 1, k, nr, nth);
                for (int v = 0; v < NVAR; v++) res[v * ncell + idL] -= Fq[v];
                if (jf < nr) {
                    size_t idR = IDX3(i, jf, k, nr, nth);
                    for (int v = 0; v < NVAR; v++) res[v * ncell + idR] += Fq[v];
                }
            }
        }
    }

    /* 5. Azimuthal MUSCL + Real-Gas HLLC (with baffles) + Hoop sources */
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

                if (c->has_baffles && c->baffle_th_face[bface_base + kf]) {
                    double FLg[6], FRg[6];
                    hllc_6var_pr(
                        dmax(qL[0], 1e-10),  qL[3], qL[1], qL[2], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                        dmax(qL[0], 1e-10), -qL[3], qL[1], qL[2], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                        ac, b, Tc, kap, FLg, c->diag_counts
                    );
                    hllc_6var_pr(
                        dmax(qR[0], 1e-10), -qR[3], qR[1], qR[2], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                        dmax(qR[0], 1e-10),  qR[3], qR[1], qR[2], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                        ac, b, Tc, kap, FRg, c->diag_counts
                    );
                    size_t idL = base + kl, idR = base + kr;
                    res[0 * ncell + idL] -= S_th_ij * FLg[0]; res[1 * ncell + idL] -= S_th_ij * FLg[2];
                    res[2 * ncell + idL] -= S_th_ij * FLg[3]; res[3 * ncell + idL] -= S_th_ij * r_thf_ij * FLg[1];
                    res[4 * ncell + idL] -= S_th_ij * FLg[4]; res[5 * ncell + idL] -= S_th_ij * FLg[5];
                    res[0 * ncell + idR] += S_th_ij * FRg[0]; res[1 * ncell + idR] += S_th_ij * FRg[2];
                    res[2 * ncell + idR] += S_th_ij * FRg[3]; res[3 * ncell + idR] += S_th_ij * r_thf_ij * FRg[1];
                    res[4 * ncell + idR] += S_th_ij * FRg[4]; res[5 * ncell + idR] += S_th_ij * FRg[5];
                } else {
                    double Ftg[6];
                    hllc_6var_pr(
                        dmax(qL[0], 1e-10), qL[3], qL[1], qL[2], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                        dmax(qR[0], 1e-10), qR[3], qR[1], qR[2], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                        ac, b, Tc, kap, Ftg, c->diag_counts
                    );
                    double Fq[NVAR];
                    Fq[0] = S_th_ij * Ftg[0]; Fq[1] = S_th_ij * Ftg[2]; Fq[2] = S_th_ij * Ftg[3];
                    Fq[3] = S_th_ij * r_thf_ij * Ftg[1]; Fq[4] = S_th_ij * Ftg[4]; Fq[5] = S_th_ij * Ftg[5];
                    size_t idL = base + kl, idR = base + kr;
                    for (int v = 0; v < NVAR; v++) {
                        res[v * ncell + idL] -= Fq[v];
                        res[v * ncell + idR] += Fq[v];
                    }
                }
            }
        }
    }

    /* 6. Viscous Stress, Fourier Heat Conduction (exact T_c/Tx/Te!), Fickian Diffusion */
    double VFx_e_in_out = 0.0;
    if (c->mu > 0.0) {
        const double mu = c->mu, k_th = c->k_th, D_f = c->D_f, inv_2dth = 0.5 / c->dth, inv_dth = 1.0 / c->dth;
        double *du_dr_c = c->du_dr_c, *dv_dr_c = c->dv_dr_c, *dw_dr_c = c->dw_dr_c;
        double *dT_dr_c = c->dT_dr_c, *dyf_dr_c = c->dyf_dr_c;
        double *du_dx_c = c->du_dx_c, *dv_dx_c = c->dv_dx_c, *dw_dx_c = c->dw_dx_c;
        double *dT_dx_c = c->dT_dx_c, *dyf_dx_c = c->dyf_dx_c;
        double *du_dt_c = c->du_dt_c, *dv_dt_c = c->dv_dt_c, *dw_dt_c = c->dw_dt_c;

        /* 6A. Cell-centered gradients (using exact Tx/Te temperature ghosts!) */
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
                    double dyfdr = (Pe[5 * pe_stride_v + e_p] - Pe[5 * pe_stride_v + e_m]) * inv_drspan;
                    du_dr_c[id] = dudr; dv_dr_c[id] = dvdr; dw_dr_c[id] = dwdr;
                    dT_dr_c[id] = dTdr; dyf_dr_c[id] = dyfdr;

                    size_t m = (size_t)j * nth + k;
                    size_t x_m = (size_t)(i + 1) * n_rt + m;
                    size_t x_p = (size_t)(i + 3) * n_rt + m;
                    du_dx_c[id] = (Px[1 * px_stride_v + x_p] - Px[1 * px_stride_v + x_m]) * inv_dxspan - eRp_ij * dudr;
                    dv_dx_c[id] = (Px[2 * px_stride_v + x_p] - Px[2 * px_stride_v + x_m]) * inv_dxspan - eRp_ij * dvdr;
                    dw_dx_c[id] = (Px[3 * px_stride_v + x_p] - Px[3 * px_stride_v + x_m]) * inv_dxspan - eRp_ij * dwdr;
                    dT_dx_c[id] = (Tx[x_p] - Tx[x_m]) * inv_dxspan - eRp_ij * dTdr;
                    dyf_dx_c[id] = (Px[5 * px_stride_v + x_p] - Px[5 * px_stride_v + x_m]) * inv_dxspan - eRp_ij * dyfdr;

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
                    double dudr_f = wLa * du_dr_c[idL] + wRa * du_dr_c[idR];
                    double dvdr_f = wLa * dv_dr_c[idL] + wRa * dv_dr_c[idR];
                    double dwdr_f = wLa * dw_dr_c[idL] + wRa * dw_dr_c[idR];
                    double dTdr_f = wLa * dT_dr_c[idL] + wRa * dT_dr_c[idR];
                    double dyfdr_f = wLa * dyf_dr_c[idL] + wRa * dyf_dr_c[idR];
                    double dudt_f = wLa * du_dt_c[idL] + wRa * du_dt_c[idR];
                    double div_perp_f = wLa * (dv_dr_c[idL] + (P[2 * ncell + idL] + dw_dt_c[idL]) / rbL)
                                      + wRa * (dv_dr_c[idR] + (P[2 * ncell + idR] + dw_dt_c[idR]) / rbR);

                    double rLx = Px[0 * px_stride_v + xL], rRx = Px[0 * px_stride_v + xR];
                    double uLx = Px[1 * px_stride_v + xL], uRx = Px[1 * px_stride_v + xR];
                    double vLx = Px[2 * px_stride_v + xL], vRx = Px[2 * px_stride_v + xR];
                    double wLx = Px[3 * px_stride_v + xL], wRx = Px[3 * px_stride_v + xR];
                    double TLx = Tx[xL], TRx = Tx[xR];
                    double yfLx = Px[5 * px_stride_v + xL], yfRx = Px[5 * px_stride_v + xR];

                    double dudx_f = (uRx - uLx) * inv_dxf - eRp_xf * dudr_f;
                    double dvdx_f = (vRx - vLx) * inv_dxf - eRp_xf * dvdr_f;
                    double dwdx_f = (wRx - wLx) * inv_dxf - eRp_xf * dwdr_f;
                    double dTdx_f = (TRx - TLx) * inv_dxf - eRp_xf * dTdr_f;
                    double dyfdx_f = (yfRx - yfLx) * inv_dxf - eRp_xf * dyfdr_f;

                    double uf = wL * uLx + wR * uRx, vf = wL * vLx + wR * vRx, wf = wL * wLx + wR * wRx, rf = wL * rLx + wR * rRx;
                    double txx = zero_tau ? 0.0 : mu * ((4.0 / 3.0) * dudx_f - (2.0 / 3.0) * div_perp_f);
                    double txr = zero_tau ? 0.0 : mu * (dudr_f + dvdx_f);
                    double txt = zero_tau ? 0.0 : mu * (dudt_f * inv_rxf + dwdx_f);
                    double qx  = zero_qj  ? 0.0 : (-k_th * dTdx_f);
                    double jfx = zero_qj  ? 0.0 : (-D_f * rf * dyfdx_f);
                    double fu = Sx_fj * txx, fv = Sx_fj * txr, fw = Sx_fj * rxf_fj * txt;
                    double fe = Sx_fj * (uf * txx + vf * txr + wf * txt - qx), fjf = Sx_fj * jfx;

                    if (f > 0) {
                        size_t id_m = IDX3(f - 1, j, k, nr, nth);
                        res[1 * ncell + id_m] += fu; res[2 * ncell + id_m] += fv; res[3 * ncell + id_m] += fw;
                        res[4 * ncell + id_m] += fe; res[5 * ncell + id_m] -= fjf;
                    }
                    if (f < nx) {
                        size_t id_p = IDX3(f, j, k, nr, nth);
                        res[1 * ncell + id_p] -= fu; res[2 * ncell + id_p] -= fv; res[3 * ncell + id_p] -= fw;
                        res[4 * ncell + id_p] -= fe; res[5 * ncell + id_p] += fjf;
                    }
                    if (c->track_open_budget) {
                        if (f == nx) VFx_e_in_out += fe;
                        else if (f == 0) VFx_e_in_out -= fe;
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
                    double yfLe = Pe[5 * pe_stride_v + eL], yfRe = Pe[5 * pe_stride_v + eR];

                    double dudr = (uRe - uLe) * inv_drf, dvdr = (vRe - vLe) * inv_drf;
                    double d_wr_dr = (wRe / rbR_ef - wLe / rbL_ef) * inv_drb_ef;
                    double dTdr = (TRe - TLe) * inv_drf, dyfdr = (yfRe - yfLe) * inv_drf;
                    double dudx = wL * du_dx_c[idL] + wR * du_dx_c[idR], dvdx = wL * dv_dx_c[idL] + wR * dv_dx_c[idR];
                    double dwdx = wL * dw_dx_c[idL] + wR * dw_dx_c[idR], dTdx = wL * dT_dx_c[idL] + wR * dT_dx_c[idR];
                    double dyfdx = wL * dyf_dx_c[idL] + wR * dyf_dx_c[idR];
                    double dudt = wL * du_dt_c[idL] + wR * du_dt_c[idR], dvdt = wL * dv_dt_c[idL] + wR * dv_dt_c[idR];
                    double dwdt = wL * dw_dt_c[idL] + wR * dw_dt_c[idR];

                    double uf = wL * uLe + wR * uRe, vf = wL * vLe + wR * vRe, wf = wL * wLe + wR * wRe, rf = wL * rLe + wR * rRe;
                    double div_ef = dudx + dvdr + (vf + dwdt) * inv_ref;
                    double txx = mu * (2.0 * dudx - (2.0 / 3.0) * div_ef), trr = mu * (2.0 * dvdr - (2.0 / 3.0) * div_ef);
                    double txr = mu * (dudr + dvdx), txt = mu * (dudt * inv_ref + dwdx), trt = mu * (ref_f * d_wr_dr + dvdt * inv_ref);
                    double qx = -k_th * dTdx, qr = -k_th * dTdr, jfe = -D_f * rf * (nxe_f * dyfdx + nre_f * dyfdr);
                    double fx_v = nxe_f * txx + nre_f * txr, fr_v = nxe_f * txr + nre_f * trr, ft_v = nxe_f * txt + nre_f * trt;
                    double fu = Sm_f * fx_v, fv = Sm_f * fr_v, fw = Sm_f * ref_f * ft_v;
                    double fe = Sm_f * (uf * fx_v + vf * fr_v + wf * ft_v - (nxe_f * qx + nre_f * qr)), fjf = Sm_f * jfe;

                    res[1 * ncell + idL] += fu; res[2 * ncell + idL] += fv; res[3 * ncell + idL] += fw;
                    res[4 * ncell + idL] += fe; res[5 * ncell + idL] -= fjf;
                    res[1 * ncell + idR] -= fu; res[2 * ncell + idR] -= fv; res[3 * ncell + idR] -= fw;
                    res[4 * ncell + idR] -= fe; res[5 * ncell + idR] += fjf;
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
                        double dudt = (P[1 * ncell + idR] - P[1 * ncell + idL]) * inv_dth;
                        double dvdt = (P[2 * ncell + idR] - P[2 * ncell + idL]) * inv_dth;
                        double dwdt = (P[3 * ncell + idR] - P[3 * ncell + idL]) * inv_dth;
                        double dTdt = (T_c[idR] - T_c[idL]) * inv_dth;
                        double dyfdt = (P[5 * ncell + idR] - P[5 * ncell + idL]) * inv_dth;
                        double dudx = 0.5 * (du_dx_c[idL] + du_dx_c[idR]), dvdr = 0.5 * (dv_dr_c[idL] + dv_dr_c[idR]);
                        double dwdx = 0.5 * (dw_dx_c[idL] + dw_dx_c[idR]), dwdr = 0.5 * (dw_dr_c[idL] + dw_dr_c[idR]);

                        double div_f = dudx + dvdr + (vf + dwdt) * inv_rt;
                        double txt = mu * (dudt * inv_rt + dwdx);
                        double trt = mu * (dwdr - wf * inv_rt + dvdt * inv_rt);
                        double ttt = mu * (2.0 * (vf + dwdt) * inv_rt - (2.0 / 3.0) * div_f);
                        double qt  = -k_th * dTdt * inv_rt;
                        double jft = -D_f * rf * dyfdt * inv_rt;

                        double fu = S_th_ij * txt, fv = S_th_ij * trt, fw = S_th_ij * r_thf_ij * ttt;
                        double fe = S_th_ij * (uf * txt + vf * trt + wf * ttt - qt), fjf = S_th_ij * jft;
                        res[1 * ncell + idL] += fu; res[2 * ncell + idL] += fv; res[3 * ncell + idL] += fw;
                        res[4 * ncell + idL] += fe; res[5 * ncell + idL] -= fjf;
                        res[1 * ncell + idR] -= fu; res[2 * ncell + idR] -= fv; res[3 * ncell + idR] -= fw;
                        res[4 * ncell + idR] -= fe; res[5 * ncell + idR] += fjf;
                    }
                }
            }
        }
    }

    /* 7. Conserved 1-Step Arrhenius Kinetics + Stochastic Forcing */
    const double Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn, Q_c = c->Q_c;
    const double inv_Pbar = 1.0 / P_BAR;
    for (int i = 0; i < nx; i++) {
        double wfn_i = (q_noise_step != NULL) ? (INV_GM1 * c->wf_noise[i]) : 0.0;
        for (int j = 0; j < nr; j++) {
            double V_ij = c->V[IDX2(i, j, nr)];
            size_t base = IDX3(i, j, 0, nr, nth);
            size_t m_row = (size_t)j * nth;
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double rho = P[0 * ncell + id], p = P[4 * ncell + id], yf = P[5 * ncell + id];
                double T = T_c[id];
                if (Arxn > 0.0 && yf > 0.0) {
                    double T_cl = dmax(T, 0.05);
                    double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                    double w_rxn = Arxn * (rho * yf) * pow(p * inv_Pbar, n_rxn) * exp(arg);
                    res[4 * ncell + id] += V_ij * Q_c * w_rxn;
                    res[5 * ncell + id] -= V_ij * w_rxn;
                }
                if (q_noise_step != NULL) {
                    res[4 * ncell + id] += V_ij * wfn_i * q_noise_step[m_row + k];
                }
            }
        }
    }

    /* 8. Cavity ODEs */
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

    /* 9. Feed ODE */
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
    *dm_inj_out = dm_inj;

    if (c->track_open_budget && b_flux_out != NULL) {
        b_flux_out[0] = fm_net;
        b_flux_out[1] = fE_net + VFx_e_in_out;
    }
}

double rg_max_inv_dt_c(const RealGasCtx *c, const double *Q) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const double inv_cfl = 1.0 / c->cfl;
    const double mu = c->mu, nu_fac = dmax(4.0 / 3.0, GAMMA / PR_VAL) * mu / 0.40;
    const double Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn, Q_c = c->Q_c;
    const double ac = c->pr_ac, b = c->pr_b, Tc = c->pr_Tc, kap = c->pr_kap;
    const double inv_Pbar = 1.0 / P_BAR;
    double max_inv = 0.0;

    for (int i = 0; i < nx; i++) {
        double inv_dx = 1.0 / c->dx_c[i], inv_dx2 = inv_dx * inv_dx, Rm_i = c->Rm[i];
        for (int j = 0; j < nr; j++) {
            double inv_V = 1.0 / c->V[IDX2(i, j, nr)];
            double rb = c->r_bar[IDX2(i, j, nr)], inv_rb = 1.0 / rb;
            double inv_dr = 1.0 / (c->deta_c[j] * Rm_i), inv_rdt = 1.0 / (rb * c->dth);
            double diff_geom = inv_dx2 + inv_dr * inv_dr + inv_rdt * inv_rdt;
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
                double yf = dclip(Q[5 * ncell + id] * inv_Vr, 0.0, 1.0);

                double p, T, cs, cv;
                pr_p_T_c_from_rho_e(rho, e_int, ac, b, Tc, kap, &p, &T, &cs, &cv, NULL);

                double inv_hyp = ((fabs(u) + cs) * inv_dx + (fabs(v) + cs) * inv_dr + (fabs(w) + cs) * inv_rdt) * inv_cfl;
                if (inv_hyp > max_inv) max_inv = inv_hyp;
                if (mu > 0.0) {
                    double inv_diff = (nu_fac / rho) * diff_geom;
                    if (inv_diff > max_inv) max_inv = inv_diff;
                }
                if (Arxn > 0.0 && yf > 1e-12) {
                    double T_cl = dmax(T, 0.05);
                    double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                    double r_rate = Arxn * pow(p * inv_Pbar, n_rxn) * exp(arg);
                    double stiff = r_rate * (1.0 + Q_c * theta_a * T_B * yf / (cv * T_cl * T_cl));
                    double inv_rxn = stiff / 0.35;
                    if (inv_rxn > max_inv) max_inv = inv_rxn;
                }
            }
        }
    }
    return max_inv;
}

static inline void rg_clamp_Q(RealGasCtx *c, double *Q) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const double rho_cap = (c->pr_b > 0.0) ? (0.94 / c->pr_b) : 1e30;
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nr; j++) {
            double V = c->V[IDX2(i, j, nr)];
            double m_min = 1e-10 * V;
            double m_max = rho_cap * V;
            size_t base = IDX3(i, j, 0, nr, nth);
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double m = Q[0 * ncell + id];
                if (m < m_min) Q[0 * ncell + id] = m_min;
                else if (m > m_max) Q[0 * ncell + id] = m_max;
                double mf = Q[5 * ncell + id];
                if (mf < 0.0) Q[5 * ncell + id] = 0.0;
                else if (mf > Q[0 * ncell + id]) Q[5 * ncell + id] = Q[0 * ncell + id];
            }
        }
    }
}

static inline void rg_invariants(const RealGasCtx *c, const double *Q, double *m_out, double *L_out, double *E_out) {
    const size_t ncell = (size_t)c->nx * c->nr * c->nth;
    double m = 0.0, L = 0.0, E = 0.0;
    const double Q_c = c->Q_c;
    for (size_t id = 0; id < ncell; id++) {
        m += Q[0 * ncell + id];
        L += Q[3 * ncell + id];
        E += Q[4 * ncell + id] + Q_c * Q[5 * ncell + id];
    }
    *m_out = m; *L_out = L; *E_out = E;
}

int rg_advance_block_c(
    RealGasCtx *c,
    double *Q, double *cav_Pc, double *cav_qt, double *m_inj_io,
    double *t_io, double t_target, double fixed_dt, int max_steps,
    const double *dW_block, int n_dW_rows, int *dW_idx_io,
    int check_cons, const double *init_cons, double *max_cons_err,
    double dt_cap, double *cum_open_flux_io
) {
    const size_t ncell = (size_t)c->nx * c->nr * c->nth;
    const size_t n_tot = NVAR * ncell;
    const size_t n_rt  = (size_t)c->nr * c->nth;
    const int n_cav = c->n_cav;
    double *Q1 = c->Q1, *R0 = c->R0, *R1 = c->R1;
    double Pc1[32], qt1[32], dPc0[32], dqt0[32], dPc1[32], dqt1[32];
    double dm0 = 0.0, dm1 = 0.0, t = *t_io, m_inj = *m_inj_io;
    int dW_idx = (dW_idx_io != NULL) ? *dW_idx_io : 0;
    int steps = 0;

    while (t < t_target - 1e-12 && steps < max_steps) {
        double dt;
        if (fixed_dt > 0.0) {
            dt = dmin(fixed_dt, t_target - t);
        } else {
            double max_inv = rg_max_inv_dt_c(c, Q);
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

        double bf0[2] = {0.0, 0.0}, bf1[2] = {0.0, 0.0};
        rg_compute_rhs_c(c, Q, cav_Pc, cav_qt, m_inj, q_noise_ptr, R0, dPc0, dqt0, &dm0, c->track_open_budget ? bf0 : NULL);
        for (size_t u = 0; u < n_tot; u++) Q1[u] = Q[u] + dt * R0[u];
        rg_clamp_Q(c, Q1);
        for (int ic = 0; ic < n_cav; ic++) { Pc1[ic] = cav_Pc[ic] + dt * dPc0[ic]; qt1[ic] = cav_qt[ic] + dt * dqt0[ic]; }
        double m_inj1 = m_inj + dt * dm0;
        if (c->has_feed && c->f_check_valve && m_inj1 < 0.0) m_inj1 = 0.0;

        rg_compute_rhs_c(c, Q1, Pc1, qt1, m_inj1, q_noise_ptr, R1, dPc1, dqt1, &dm1, c->track_open_budget ? bf1 : NULL);
        double hdt = 0.5 * dt;
        for (size_t u = 0; u < n_tot; u++) Q[u] += hdt * (R0[u] + R1[u]);
        rg_clamp_Q(c, Q);
        for (int ic = 0; ic < n_cav; ic++) { cav_Pc[ic] += hdt * (dPc0[ic] + dPc1[ic]); cav_qt[ic] += hdt * (dqt0[ic] + dqt1[ic]); }
        m_inj += hdt * (dm0 + dm1);
        if (c->has_feed && c->f_check_valve && m_inj < 0.0) m_inj = 0.0;

        if (c->track_open_budget && cum_open_flux_io != NULL) {
            cum_open_flux_io[0] += hdt * (bf0[0] + bf1[0]);
            cum_open_flux_io[1] += hdt * (bf0[1] + bf1[1]);
        }
        t += dt;
        steps++;

        if (check_cons && init_cons != NULL && max_cons_err != NULL) {
            double mc, Lc, Ec;
            rg_invariants(c, Q, &mc, &Lc, &Ec);
            double em = fabs(mc - init_cons[0]) / dmax(fabs(init_cons[0]), 1e-12);
            double eL = fabs(Lc - init_cons[1]) / dmax(fabs(init_cons[1]), 1.0);
            double eE = fabs(Ec - init_cons[2]) / dmax(fabs(init_cons[2]), 1e-12);
            if (em > max_cons_err[0]) max_cons_err[0] = em;
            if (eL > max_cons_err[1]) max_cons_err[1] = eL;
            if (eE > max_cons_err[2]) max_cons_err[2] = eE;
        }
    }
    *t_io = t; *m_inj_io = m_inj;
    if (dW_idx_io != NULL) *dW_idx_io = dW_idx;
    return steps;
}

double rg_relax_axi_block_c(
    RealGasCtx *c, double *Q, double *t_io, double t_target, double dt_cap, double rhs_tol
) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const size_t n_tot = NVAR * ncell;
    double *Q1 = c->Q1, *R0 = c->R0, *R1 = c->R1;
    double dm0 = 0.0, dm1 = 0.0, t = *t_io, rhs_max = 1e30;
    const double inv_cfl = 1.0 / c->cfl;
    const double mu = c->mu, nu_fac = dmax(4.0 / 3.0, GAMMA / PR_VAL) * mu / 0.40;
    const double Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn, Q_c = c->Q_c;
    const double ac = c->pr_ac, b = c->pr_b, Tc = c->pr_Tc, kap = c->pr_kap;
    const double inv_Pbar = 1.0 / P_BAR;

    while (t < t_target - 1e-12) {
        double max_inv = 0.0;
        for (int i = 0; i < nx; i++) {
            double inv_dx = 1.0 / c->dx_c[i], inv_dx2 = inv_dx * inv_dx, Rm_i = c->Rm[i];
            for (int j = 0; j < nr; j++) {
                double inv_V = 1.0 / c->V[IDX2(i, j, nr)];
                double inv_dr = 1.0 / (c->deta_c[j] * Rm_i);
                double diff_geom = inv_dx2 + inv_dr * inv_dr;
                size_t id = IDX3(i, j, 0, nr, nth);
                double rho = dmax(Q[0 * ncell + id] * inv_V, 1e-10);
                double inv_Vr = inv_V / rho;
                double u = Q[1 * ncell + id] * inv_Vr, v = Q[2 * ncell + id] * inv_Vr;
                double E = Q[4 * ncell + id] * inv_V;
                double e_int = E / rho - 0.5 * (u * u + v * v);
                double yf = dclip(Q[5 * ncell + id] * inv_Vr, 0.0, 1.0);
                double p, T, cs, cv;
                pr_p_T_c_from_rho_e(rho, e_int, ac, b, Tc, kap, &p, &T, &cs, &cv, NULL);
                double inv_hyp = ((fabs(u) + cs) * inv_dx + (fabs(v) + cs) * inv_dr) * inv_cfl;
                if (inv_hyp > max_inv) max_inv = inv_hyp;
                if (mu > 0.0) {
                    double inv_diff = (nu_fac / rho) * diff_geom;
                    if (inv_diff > max_inv) max_inv = inv_diff;
                }
                if (Arxn > 0.0 && yf > 1e-12) {
                    double T_cl = dmax(T, 0.05);
                    double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                    double r_rate = Arxn * pow(p * inv_Pbar, n_rxn) * exp(arg);
                    double stiff = r_rate * (1.0 + Q_c * theta_a * T_B * yf / (cv * T_cl * T_cl));
                    double inv_rxn = stiff / 0.35;
                    if (inv_rxn > max_inv) max_inv = inv_rxn;
                }
            }
        }
        double dt = dmin(dmin(1.0 / dmax(max_inv, 1e-12), dt_cap), t_target - t);
        rg_compute_rhs_c(c, Q, NULL, NULL, c->M_c, NULL, R0, NULL, NULL, &dm0, NULL);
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
        rg_clamp_Q(c, Q1);
        rg_compute_rhs_c(c, Q1, NULL, NULL, c->M_c, NULL, R1, NULL, NULL, &dm1, NULL);
        double hdt = 0.5 * dt;
        for (size_t u = 0; u < n_tot; u++) Q[u] += hdt * (R0[u] + R1[u]);
        rg_clamp_Q(c, Q);
        t += dt;
    }
    *t_io = t;
    return rhs_max;
}
