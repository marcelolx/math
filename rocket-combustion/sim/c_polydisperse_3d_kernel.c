/*
 * High-Performance C99 RHS & RK2 Kernel for 14-Equation 3D Cylindrical Compressible
 * Navier-Stokes + Polydisperse 2-Bin Euler-Euler Spray (Coarse Parent Bin c +
 * Fine Daughter Bin f) + Exact Mass/Momentum/Energy-Conserving Weber-Number
 * Secondary Acoustic Droplet Breakup (c -> f).
 *
 * Conserved Variables Q[0..13] (shape 14 x nx x nr x nth):
 *    0: V * rho_g               (total gas density = vapor + product)
 *    1: V * rho_g * u_g         (gas axial momentum)
 *    2: V * rho_g * v_g         (gas radial momentum)
 *    3: V * r_bar * rho_g * w_g (gas angular momentum)
 *    4: V * E_g                 (gas total energy = p/(gamma-1) + 0.5*rho_g*|u_g|^2)
 *    5: V * rho_v               (gas-phase propellant vapor density)
 *    6: V * rho_c               (coarse parent droplet bulk density)
 *    7: V * rho_c * u_c         (coarse axial momentum)
 *    8: V * rho_c * v_c         (coarse radial momentum)
 *    9: V * r_bar * rho_c * w_c (coarse angular momentum)
 *   10: V * rho_f               (fine daughter droplet bulk density)
 *   11: V * rho_f * u_f         (fine axial momentum)
 *   12: V * rho_f * v_f         (fine radial momentum)
 *   13: V * r_bar * rho_f * w_f (fine angular momentum)
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define NVAR    14
#define GAMMA   1.25
#define GM1     0.25
#define INV_GM1 4.0
#define CP_VAL  5.0
#define P_BAR   0.80
#define T_B     0.80
#define PR_VAL  0.72
#define SC_VAL  0.72
#define EPS_LM  1e-12

static inline double dmax(double a, double b) { return a > b ? a : b; }
static inline double dmin(double a, double b) { return a < b ? a : b; }
static inline double dclip(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}
static inline double van_leer(double a, double b) {
    double ab = a * b;
    return (ab > 0.0) ? (2.0 * ab / (a + b)) : 0.0;
}
static inline double minmod_lim(double a, double b) {
    if (a * b <= 0.0) return 0.0;
    return (fabs(a) < fabs(b)) ? a : b;
}
static inline double apply_limiter(int limiter_id, double a, double b) {
    return (limiter_id == 1) ? minmod_lim(a, b) : van_leer(a, b);
}

static inline void hllc_6var_gas(
    double rL, double vnL, double vt1L, double vt2L, double pL, double yvL,
    double rR, double vnR, double vt1R, double vt2R, double pR, double yvR,
    double F[6]
) {
    double cL = sqrt(GAMMA * pL / rL);
    double cR = sqrt(GAMMA * pR / rR);
    double EL = pL * INV_GM1 + 0.5 * rL * (vnL * vnL + vt1L * vt1L + vt2L * vt2L);
    double ER = pR * INV_GM1 + 0.5 * rR * (vnR * vnR + vt1R * vt1R + vt2R * vt2R);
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
    F[5] = (fm >= 0.0) ? (fm * yvL) : (fm * yvR);
}

/* Pressureless Euler-Euler dispersed liquid Rusanov flux (positivity-preserving!) */
static inline void rusanov_4var_liq(
    double rlL, double vnL, double vt1L, double vt2L,
    double rlR, double vnR, double vt1R, double vt2R,
    double Fl[4]
) {
    double s = dmax(fabs(vnL), fabs(vnR));
    double UL0 = rlL, UL1 = rlL * vnL, UL2 = rlL * vt1L, UL3 = rlL * vt2L;
    double UR0 = rlR, UR1 = rlR * vnR, UR2 = rlR * vt1R, UR3 = rlR * vt2R;
    Fl[0] = 0.5 * (UL0 * vnL + UR0 * vnR) - 0.5 * s * (UR0 - UL0);
    Fl[1] = 0.5 * (UL1 * vnL + UR1 * vnR) - 0.5 * s * (UR1 - UL1);
    Fl[2] = 0.5 * (UL2 * vnL + UR2 * vnR) - 0.5 * s * (UR2 - UL2);
    Fl[3] = 0.5 * (UL3 * vnL + UR3 * vnR) - 0.5 * s * (UR3 - UL3);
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
    int slip_mode;          /* 0 = 3D slip |u_g - u_b|, 1 = azimuthal slip |w_g - w_b| */
    int brk_mode;           /* 0 = 3D Weber slip, 1 = transverse (v,w) Weber slip */
    int limiter_id;         /* 0 = van_leer, 1 = minmod */

    double M_c, dth, mu, k_th, D_v;
    double Theta, T_in0, rho_g_in0, Y_l_in, f_c_in, Z_in, Q_c, L_vap, e_l0;
    double kv_c, kv_f, Arxn, theta_a, n_rxn, ap, aT;
    double beta_u_c, beta_u_f, eps_u, tau_c, tau_f;
    double k_brk, s_crit;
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

    double *P;       /* 14 * nx * nr * nth */
    double *Px;      /* 14 * (nx+4) * nr * nth */
    double *Pe;      /* 14 * nx * (nr+4) * nth */
    double *T_c;     /* nx * nr * nth */
    double *du_dr_c, *dv_dr_c, *dw_dr_c, *dT_dr_c, *dyv_dr_c;
    double *du_dx_c, *dv_dx_c, *dw_dx_c, *dT_dx_c, *dyv_dx_c;
    double *du_dt_c, *dv_dt_c, *dw_dt_c;
    double *port_flux, *p_in_face, *q_noise_2d;
    double *k1, *k2, *Q1;
    double *dPc1, *dqt1, *dPc2, *dqt2, *Pc1, *qt1;
} PolyCtx;

#define IDX3(i, j, k, nr, nth)   (((size_t)(i) * (nr) + (j)) * (nth) + (k))
#define IDX2(i, j, nr)           ((size_t)(i) * (nr) + (j))

PolyCtx *pd_ctx_create(
    int nx, int nr, int nth, int mode, int outer_wall_noslip,
    int has_baffles, int baffle_noslip, int has_feed, int f_nl, int f_check_valve,
    int n_cav, int has_noise, int track_open_budget, int slip_mode, int brk_mode, int limiter_id,
    double M_c, double dth, double mu, double k_th, double D_v,
    double Theta, double Y_l_in, double f_c_in, double Q_c, double L_vap,
    double kv_c, double kv_f, double Arxn, double theta_a, double n_rxn, double ap, double aT,
    double beta_u_c, double beta_u_f, double eps_u, double tau_c, double tau_f,
    double k_brk, double s_crit,
    double f_psi, double f_tau_inj, double p_face_base, double A_in_tot,
    double cfl, double noise_sigma, double noise_t_off,
    const double *dx_c, const double *dx_f, const double *dx_span, const double *wL_xf, const double *wR_xf,
    const double *deta_c, const double *deta_f, const double *deta_span, const double *wL_ef, const double *wR_ef,
    const double *Rm, const double *V, const double *r_bar, const double *Sx, const double *r_xf,
    const double *Sm, const double *nxe, const double *nre, const double *r_ef,
    const double *S_th, const double *r_thf, const double *hoop,
    const double *eta_Rp_c, const double *eta_Rp_xf, const double *dn_wall,
    const double *dA_in, const double *p_in_base,
    const uint8_t *baffle_th_face, const uint8_t *baffle_slope_zero,
    const double *cav_Vk, const double *cav_wH, const double *cav_xiH, const double *cav_rnl, const double *cav_W,
    const double *wf_noise, const double *noise_basis
) {
    PolyCtx *c = (PolyCtx *)calloc(1, sizeof(PolyCtx));
    if (!c) return NULL;
    c->nx = nx; c->nr = nr; c->nth = nth; c->mode = mode;
    c->outer_wall_noslip = outer_wall_noslip;
    c->has_baffles = has_baffles; c->baffle_noslip = baffle_noslip;
    c->has_feed = has_feed; c->f_nl = f_nl; c->f_check_valve = f_check_valve;
    c->n_cav = n_cav; c->has_noise = has_noise; c->track_open_budget = track_open_budget;
    c->slip_mode = slip_mode; c->brk_mode = brk_mode; c->limiter_id = limiter_id;
    c->M_c = M_c; c->dth = dth; c->mu = mu; c->k_th = k_th; c->D_v = D_v;
    c->Theta = Theta; c->T_in0 = T_B / Theta; c->rho_g_in0 = P_BAR / c->T_in0;
    c->Y_l_in = Y_l_in; c->f_c_in = dclip(f_c_in, 0.0, 1.0);
    c->Z_in = Y_l_in / dmax(1.0 - Y_l_in, 1e-6);
    c->Q_c = Q_c; c->L_vap = L_vap; c->e_l0 = CP_VAL * c->T_in0 - L_vap;
    c->kv_c = kv_c; c->kv_f = kv_f; c->Arxn = Arxn; c->theta_a = theta_a; c->n_rxn = n_rxn;
    c->ap = ap; c->aT = aT;
    c->beta_u_c = beta_u_c; c->beta_u_f = beta_u_f; c->eps_u = eps_u;
    c->tau_c = tau_c; c->tau_f = tau_f;
    c->k_brk = k_brk; c->s_crit = s_crit;
    c->f_psi = f_psi; c->f_tau_inj = f_tau_inj; c->p_face_base = p_face_base; c->A_in_tot = A_in_tot;
    c->cfl = cfl; c->noise_sigma = noise_sigma; c->noise_t_off = noise_t_off;

    c->dx_c = dx_c; c->dx_f = dx_f; c->dx_span = dx_span; c->wL_xf = wL_xf; c->wR_xf = wR_xf;
    c->deta_c = deta_c; c->deta_f = deta_f; c->deta_span = deta_span; c->wL_ef = wL_ef; c->wR_ef = wR_ef;
    c->Rm = Rm; c->V = V; c->r_bar = r_bar; c->Sx = Sx; c->r_xf = r_xf;
    c->Sm = Sm; c->nxe = nxe; c->nre = nre; c->r_ef = r_ef;
    c->S_th = S_th; c->r_thf = r_thf; c->hoop = hoop;
    c->eta_Rp_c = eta_Rp_c; c->eta_Rp_xf = eta_Rp_xf; c->dn_wall = dn_wall;
    c->dA_in = dA_in; c->p_in_base = p_in_base;
    c->baffle_th_face = baffle_th_face; c->baffle_slope_zero = baffle_slope_zero;
    c->cav_Vk = cav_Vk; c->cav_wH = cav_wH; c->cav_xiH = cav_xiH; c->cav_rnl = cav_rnl; c->cav_W = cav_W;
    c->wf_noise = wf_noise; c->noise_basis = noise_basis;

    size_t ncell = (size_t)nx * nr * nth;
    c->P = (double *)malloc(NVAR * ncell * sizeof(double));
    c->Px = (double *)malloc(NVAR * (size_t)(nx + 4) * nr * nth * sizeof(double));
    c->Pe = (double *)malloc(NVAR * (size_t)nx * (nr + 4) * nth * sizeof(double));
    c->T_c = (double *)malloc(ncell * sizeof(double));
    c->du_dr_c = (double *)malloc(ncell * sizeof(double));
    c->dv_dr_c = (double *)malloc(ncell * sizeof(double));
    c->dw_dr_c = (double *)malloc(ncell * sizeof(double));
    c->dT_dr_c = (double *)malloc(ncell * sizeof(double));
    c->dyv_dr_c = (double *)malloc(ncell * sizeof(double));
    c->du_dx_c = (double *)malloc(ncell * sizeof(double));
    c->dv_dx_c = (double *)malloc(ncell * sizeof(double));
    c->dw_dx_c = (double *)malloc(ncell * sizeof(double));
    c->dT_dx_c = (double *)malloc(ncell * sizeof(double));
    c->dyv_dx_c = (double *)malloc(ncell * sizeof(double));
    c->du_dt_c = (double *)malloc(ncell * sizeof(double));
    c->dv_dt_c = (double *)malloc(ncell * sizeof(double));
    c->dw_dt_c = (double *)malloc(ncell * sizeof(double));
    c->port_flux = (double *)malloc((size_t)nr * nth * sizeof(double));
    c->p_in_face = (double *)malloc((size_t)nr * nth * sizeof(double));
    c->q_noise_2d = (double *)malloc((size_t)nr * nth * sizeof(double));
    c->k1 = (double *)malloc(NVAR * ncell * sizeof(double));
    c->k2 = (double *)malloc(NVAR * ncell * sizeof(double));
    c->Q1 = (double *)malloc(NVAR * ncell * sizeof(double));
    int nc_alloc = n_cav > 0 ? n_cav : 1;
    c->dPc1 = (double *)malloc((size_t)nc_alloc * sizeof(double));
    c->dqt1 = (double *)malloc((size_t)nc_alloc * sizeof(double));
    c->dPc2 = (double *)malloc((size_t)nc_alloc * sizeof(double));
    c->dqt2 = (double *)malloc((size_t)nc_alloc * sizeof(double));
    c->Pc1  = (double *)malloc((size_t)nc_alloc * sizeof(double));
    c->qt1  = (double *)malloc((size_t)nc_alloc * sizeof(double));
    return c;
}

void pd_ctx_destroy(PolyCtx *c) {
    if (!c) return;
    free(c->P); free(c->Px); free(c->Pe); free(c->T_c);
    free(c->du_dr_c); free(c->dv_dr_c); free(c->dw_dr_c); free(c->dT_dr_c); free(c->dyv_dr_c);
    free(c->du_dx_c); free(c->dv_dx_c); free(c->dw_dx_c); free(c->dT_dx_c); free(c->dyv_dx_c);
    free(c->du_dt_c); free(c->dv_dt_c); free(c->dw_dt_c);
    free(c->port_flux); free(c->p_in_face); free(c->q_noise_2d);
    free(c->k1); free(c->k2); free(c->Q1);
    free(c->dPc1); free(c->dqt1); free(c->dPc2); free(c->dqt2); free(c->Pc1); free(c->qt1);
    free(c);
}

void pd_compute_rhs_c(
    PolyCtx *c,
    const double *Q,
    const double *cav_Pc,
    const double *cav_qt,
    double m_inj_now,
    const double *q_noise_step,
    double *res,
    double *dPc_out,
    double *dqt_out,
    double *dm_inj_out,
    double *b_flux_out,
    double *brk_rate_out
) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const size_t n_rt = (size_t)nr * nth;
    const int mode = c->mode;
    const double dth = c->dth;
    const double mu = c->mu, k_th = c->k_th, D_v = c->D_v;
    double *P = c->P, *Px = c->Px, *Pe = c->Pe, *T_c = c->T_c;

    /* 1. Conservative -> Primitive (6 gas + 4 coarse + 4 fine) */
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nr; j++) {
            double inv_V = 1.0 / c->V[IDX2(i, j, nr)];
            double inv_rb = 1.0 / c->r_bar[IDX2(i, j, nr)];
            size_t base = IDX3(i, j, 0, nr, nth);
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double rg = dmax(Q[0 * ncell + id] * inv_V, 1e-10);
                double inv_Vrg = inv_V / rg;
                double ug = Q[1 * ncell + id] * inv_Vrg;
                double vg = Q[2 * ncell + id] * inv_Vrg;
                double wg = Q[3 * ncell + id] * inv_Vrg * inv_rb;
                double p  = dmax(GM1 * (Q[4 * ncell + id] * inv_V - 0.5 * rg * (ug * ug + vg * vg + wg * wg)), 1e-10);
                double yvg = dclip(Q[5 * ncell + id] * inv_Vrg, 0.0, 1.0);

                double rc = dmax(Q[6 * ncell + id] * inv_V, 0.0);
                double inv_rcm = 1.0 / (rc + EPS_LM);
                double uc = (Q[7 * ncell + id] * inv_V + EPS_LM * ug) * inv_rcm;
                double vc = (Q[8 * ncell + id] * inv_V + EPS_LM * vg) * inv_rcm;
                double wc = (Q[9 * ncell + id] * inv_V * inv_rb + EPS_LM * wg) * inv_rcm;

                double rf = dmax(Q[10 * ncell + id] * inv_V, 0.0);
                double inv_rfm = 1.0 / (rf + EPS_LM);
                double uf = (Q[11 * ncell + id] * inv_V + EPS_LM * ug) * inv_rfm;
                double vf = (Q[12 * ncell + id] * inv_V + EPS_LM * vg) * inv_rfm;
                double wf = (Q[13 * ncell + id] * inv_V * inv_rb + EPS_LM * wg) * inv_rfm;

                P[0 * ncell + id] = rg;  P[1 * ncell + id] = ug;  P[2 * ncell + id] = vg;
                P[3 * ncell + id] = wg;  P[4 * ncell + id] = p;   P[5 * ncell + id] = yvg;
                P[6 * ncell + id] = rc;  P[7 * ncell + id] = uc;  P[8 * ncell + id] = vc;  P[9 * ncell + id] = wc;
                P[10 * ncell + id] = rf; P[11 * ncell + id] = uf; P[12 * ncell + id] = vf; P[13 * ncell + id] = wf;
                T_c[id] = p / rg;
            }
        }
    }

    memset(res, 0, NVAR * ncell * sizeof(double));

    double *port_flux = c->port_flux;
    if (c->n_cav > 0) {
        memset(port_flux, 0, n_rt * sizeof(double));
        for (int ic = 0; ic < c->n_cav; ic++) {
            double qt = cav_qt[ic];
            const double *Wc = c->cav_W + (size_t)ic * n_rt;
            for (size_t m = 0; m < n_rt; m++) port_flux[m] += qt * Wc[m];
        }
    }

    double m_in_eff = c->M_c;
    if (c->has_feed) {
        m_in_eff = c->f_check_valve ? dmax(0.0, m_inj_now) : m_inj_now;
    }

    /* 2. Build Px (14, nx+4, nr, nth) */
    const size_t nx4 = (size_t)(nx + 4);
    const size_t px_stride_v = nx4 * n_rt;
    for (int v = 0; v < NVAR; v++) {
        memcpy(Px + v * px_stride_v + 2 * n_rt, P + v * ncell, ncell * sizeof(double));
    }

    double *p_in_face = c->p_in_face;
    int set_exact_inlet_flux = 0;
    if (mode == 0) {
        for (int v = 0; v < NVAR; v++) {
            memcpy(Px + v * px_stride_v + 0 * n_rt, P + v * ncell + (size_t)(nx - 2) * n_rt, 2 * n_rt * sizeof(double));
            memcpy(Px + v * px_stride_v + (size_t)(nx + 2) * n_rt, P + v * ncell, 2 * n_rt * sizeof(double));
        }
        memcpy(p_in_face, P + 4 * ncell, n_rt * sizeof(double));
    } else if (mode == 1) {
        for (int v = 0; v < NVAR; v++) {
            double sgn = (v == 1 || v == 7 || v == 11) ? -1.0 : 1.0;
            for (size_t m = 0; m < n_rt; m++) {
                double p0 = sgn * P[v * ncell + m];
                double p1 = sgn * P[v * ncell + (size_t)(nx - 1) * n_rt + m];
                Px[v * px_stride_v + 0 * n_rt + m] = p0;
                Px[v * px_stride_v + 1 * n_rt + m] = p0;
                Px[v * px_stride_v + (size_t)(nx + 2) * n_rt + m] = p1;
                Px[v * px_stride_v + (size_t)(nx + 3) * n_rt + m] = p1;
            }
        }
        memcpy(p_in_face, P + 4 * ncell, n_rt * sizeof(double));
    } else {
        set_exact_inlet_flux = 1;
        double inv_g = 1.0 / GAMMA;
        double f_c = c->f_c_in, f_f = 1.0 - f_c;
        double m_l_in = c->Y_l_in * m_in_eff;
        double rc_in = f_c * c->Z_in * c->rho_g_in0;
        double rf_in = f_f * c->Z_in * c->rho_g_in0;
        double uc_in = (rc_in > 1e-12) ? ((f_c * m_l_in) / rc_in) : 0.0;
        double uf_in = (rf_in > 1e-12) ? ((f_f * m_l_in) / rf_in) : 0.0;
        for (size_t m = 0; m < n_rt; m++) {
            double pi = dmax(P[4 * ncell + m], 0.05);
            double rgi = c->rho_g_in0 * pow(pi / P_BAR, inv_g);
            double mg = (1.0 - c->Y_l_in) * m_in_eff - ((c->n_cav > 0) ? port_flux[m] : 0.0);
            double ugi = mg / rgi;
            p_in_face[m] = pi;
            for (int kg = 0; kg < 2; kg++) {
                size_t off = (size_t)kg * n_rt + m;
                Px[0 * px_stride_v + off] = rgi;
                Px[1 * px_stride_v + off] = ugi;
                Px[2 * px_stride_v + off] = 0.0;
                Px[3 * px_stride_v + off] = 0.0;
                Px[4 * px_stride_v + off] = pi;
                Px[5 * px_stride_v + off] = 0.0;
                Px[6 * px_stride_v + off] = rc_in;
                Px[7 * px_stride_v + off] = uc_in;
                Px[8 * px_stride_v + off] = 0.0;
                Px[9 * px_stride_v + off] = 0.0;
                Px[10 * px_stride_v + off] = rf_in;
                Px[11 * px_stride_v + off] = uf_in;
                Px[12 * px_stride_v + off] = 0.0;
                Px[13 * px_stride_v + off] = 0.0;
            }
        }
        if (mode == 2) {
            double a_exp = 2.0 / GM1;
            for (size_t m = 0; m < n_rt; m++) {
                size_t id = (size_t)(nx - 1) * n_rt + m;
                double ri = P[0 * ncell + id], ui = P[1 * ncell + id], vi = P[2 * ncell + id];
                double wi = P[3 * ncell + id], pi = P[4 * ncell + id], yvi = P[5 * ncell + id];
                double ci = sqrt(GAMMA * pi / ri);
                double Jp = ui + a_exp * ci;
                double cg = dmax(Jp / (c->M_c + a_exp), 0.15);
                double ug = c->M_c * cg;
                double rat = cg / dmax(ci, 1e-10);
                double rg = ri * pow(rat, a_exp);
                double pg = pi * pow(rat, GAMMA * a_exp);
                for (int kg = 0; kg < 2; kg++) {
                    size_t off = (size_t)(nx + 2 + kg) * n_rt + m;
                    Px[0 * px_stride_v + off] = rg;  Px[1 * px_stride_v + off] = ug;
                    Px[2 * px_stride_v + off] = vi;  Px[3 * px_stride_v + off] = wi;
                    Px[4 * px_stride_v + off] = pg;  Px[5 * px_stride_v + off] = yvi;
                    for (int v = 6; v < NVAR; v++) Px[v * px_stride_v + off] = P[v * ncell + id];
                }
            }
        } else {
            for (int v = 0; v < NVAR; v++) {
                const double *src = P + v * ncell + (size_t)(nx - 1) * n_rt;
                memcpy(Px + v * px_stride_v + (size_t)(nx + 2) * n_rt, src, n_rt * sizeof(double));
                memcpy(Px + v * px_stride_v + (size_t)(nx + 3) * n_rt, src, n_rt * sizeof(double));
            }
        }
    }

    /* 3. Axial MUSCL + Gas HLLC + Coarse/Fine Liquid Rusanov */
    double fm_net = 0.0, fE_net = 0.0;
    const double *dx_c = c->dx_c, *dx_f = c->dx_f;
    const double H_l_const = c->Q_c - c->L_vap + CP_VAL * c->T_in0;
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
                double Fg[6], Fc[4], Ff[4];
                double f_ke_l = 0.0;
                if (f == 0 && set_exact_inlet_flux) {
                    double rgi = Px[0 * px_stride_v + m], ugi = Px[1 * px_stride_v + m], pi = Px[4 * px_stride_v + m];
                    double rci = Px[6 * px_stride_v + m], uci = Px[7 * px_stride_v + m];
                    double rfi = Px[10 * px_stride_v + m], ufi = Px[11 * px_stride_v + m];
                    double Ei = pi * INV_GM1 + 0.5 * rgi * ugi * ugi;
                    Fg[0] = rgi * ugi; Fg[1] = rgi * ugi * ugi + pi; Fg[2] = 0.0; Fg[3] = 0.0; Fg[4] = (Ei + pi) * ugi; Fg[5] = 0.0;
                    Fc[0] = rci * uci; Fc[1] = rci * uci * uci; Fc[2] = 0.0; Fc[3] = 0.0;
                    Ff[0] = rfi * ufi; Ff[1] = rfi * ufi * ufi; Ff[2] = 0.0; Ff[3] = 0.0;
                    f_ke_l = 0.5 * rci * uci * uci * uci + 0.5 * rfi * ufi * ufi * ufi;
                } else {
                    double qL[NVAR], qR[NVAR];
                    for (int v = 0; v < NVAR; v++) {
                        const double *pv = Px + v * px_stride_v + m;
                        double p0 = pv[(size_t)f * n_rt], p1 = pv[(size_t)(f + 1) * n_rt];
                        double p2 = pv[(size_t)(f + 2) * n_rt], p3 = pv[(size_t)(f + 3) * n_rt];
                        qL[v] = p1 + hdx_l * apply_limiter(c->limiter_id, (p1 - p0) * inv_dLl, (p2 - p1) * inv_dRl);
                        qR[v] = p2 - hdx_r * apply_limiter(c->limiter_id, (p2 - p1) * inv_dLr, (p3 - p2) * inv_dRr);
                    }
                    if (mode == 1 && f == 0) {
                        for (int v = 0; v < NVAR; v++) qL[v] = (v == 1 || v == 7 || v == 11) ? -qR[v] : qR[v];
                    } else if (mode == 1 && f == nx) {
                        for (int v = 0; v < NVAR; v++) qR[v] = (v == 1 || v == 7 || v == 11) ? -qL[v] : qL[v];
                    }
                    hllc_6var_gas(
                        dmax(qL[0], 1e-10), qL[1], qL[2], qL[3], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                        dmax(qR[0], 1e-10), qR[1], qR[2], qR[3], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                        Fg
                    );
                    rusanov_4var_liq(
                        dmax(qL[6], 0.0), qL[7], qL[8], qL[9],
                        dmax(qR[6], 0.0), qR[7], qR[8], qR[9],
                        Fc
                    );
                    rusanov_4var_liq(
                        dmax(qL[10], 0.0), qL[11], qL[12], qL[13],
                        dmax(qR[10], 0.0), qR[11], qR[12], qR[13],
                        Ff
                    );
                    if (c->track_open_budget && (f == 0 || f == nx)) {
                        double kecL = 0.5 * dmax(qL[6], 0.0) * (qL[7]*qL[7] + qL[8]*qL[8] + qL[9]*qL[9]);
                        double kecR = 0.5 * dmax(qR[6], 0.0) * (qR[7]*qR[7] + qR[8]*qR[8] + qR[9]*qR[9]);
                        double s_c = dmax(fabs(qL[7]), fabs(qR[7]));
                        double kefL = 0.5 * dmax(qL[10], 0.0) * (qL[11]*qL[11] + qL[12]*qL[12] + qL[13]*qL[13]);
                        double kefR = 0.5 * dmax(qR[10], 0.0) * (qR[11]*qR[11] + qR[12]*qR[12] + qR[13]*qR[13]);
                        double s_f = dmax(fabs(qL[11]), fabs(qR[11]));
                        f_ke_l = (0.5 * (kecL * qL[7] + kecR * qR[7]) - 0.5 * s_c * (kecR - kecL))
                               + (0.5 * (kefL * qL[11] + kefR * qR[11]) - 0.5 * s_f * (kefR - kefL));
                    }
                }
                double Fq[NVAR];
                Fq[0] = Sx_fj * Fg[0]; Fq[1] = Sx_fj * Fg[1]; Fq[2] = Sx_fj * Fg[2];
                Fq[3] = Sx_fj * rxf_fj * Fg[3]; Fq[4] = Sx_fj * Fg[4]; Fq[5] = Sx_fj * Fg[5];
                Fq[6] = Sx_fj * Fc[0]; Fq[7] = Sx_fj * Fc[1]; Fq[8] = Sx_fj * Fc[2];
                Fq[9] = Sx_fj * rxf_fj * Fc[3];
                Fq[10] = Sx_fj * Ff[0]; Fq[11] = Sx_fj * Ff[1]; Fq[12] = Sx_fj * Ff[2];
                Fq[13] = Sx_fj * rxf_fj * Ff[3];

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
                        fm_net += Fq[0] + Fq[6] + Fq[10];
                        fE_net += Fq[4] + c->Q_c * Fq[5] + H_l_const * (Fq[6] + Fq[10]) + Sx_fj * f_ke_l;
                    } else if (f == nx) {
                        fm_net -= Fq[0] + Fq[6] + Fq[10];
                        fE_net -= Fq[4] + c->Q_c * Fq[5] + H_l_const * (Fq[6] + Fq[10]) + Sx_fj * f_ke_l;
                    }
                }
            }
        }
    }

    /* 4. Build Pe (14, nx, nr+4, nth) and Radial MUSCL + Gas HLLC + Coarse/Fine Rusanov */
    const int nr4 = nr + 4;
    const size_t pe_stride_v = (size_t)nx * nr4 * nth;
    const size_t pe_stride_x = (size_t)nr4 * nth;
    const int half_th = nth / 2;
    for (int v = 0; v < NVAR; v++) {
        double sgn = (v == 2 || v == 3 || v == 8 || v == 9 || v == 12 || v == 13) ? -1.0 : 1.0;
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
                    qL[v] = p1 + hde_l * apply_limiter(c->limiter_id, (p1 - p0) * inv_dLl, (p2 - p1) * inv_dRl);
                    qR[v] = p2 - hde_r * apply_limiter(c->limiter_id, (p2 - p1) * inv_dLr, (p3 - p2) * inv_dRr);
                }
                double vnL = nxe_f * qL[1] + nre_f * qL[2], vt1L = -nre_f * qL[1] + nxe_f * qL[2];
                double vncL = nxe_f * qL[7] + nre_f * qL[8], vtc1L = -nre_f * qL[7] + nxe_f * qL[8];
                double vnfL = nxe_f * qL[11] + nre_f * qL[12], vtf1L = -nre_f * qL[11] + nxe_f * qL[12];
                double vnR, vt1R, vncR, vtc1R, vnfR, vtf1R;
                if (jf == nr) {
                    vnR = -vnL; vt1R = vt1L;
                    qR[0] = qL[0]; qR[3] = qL[3]; qR[4] = qL[4]; qR[5] = qL[5];
                    vncR = -vncL; vtc1R = vtc1L; qR[6] = qL[6]; qR[9] = qL[9];
                    vnfR = -vnfL; vtf1R = vtf1L; qR[10] = qL[10]; qR[13] = qL[13];
                } else {
                    vnR = nxe_f * qR[1] + nre_f * qR[2]; vt1R = -nre_f * qR[1] + nxe_f * qR[2];
                    vncR = nxe_f * qR[7] + nre_f * qR[8]; vtc1R = -nre_f * qR[7] + nxe_f * qR[8];
                    vnfR = nxe_f * qR[11] + nre_f * qR[12]; vtf1R = -nre_f * qR[11] + nxe_f * qR[12];
                }
                double Feg[6], Fec[4], Fef[4];
                hllc_6var_gas(
                    dmax(qL[0], 1e-10), vnL, vt1L, qL[3], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                    dmax(qR[0], 1e-10), vnR, vt1R, qR[3], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                    Feg
                );
                rusanov_4var_liq(dmax(qL[6], 0.0), vncL, vtc1L, qL[9], dmax(qR[6], 0.0), vncR, vtc1R, qR[9], Fec);
                rusanov_4var_liq(dmax(qL[10], 0.0), vnfL, vtf1L, qL[13], dmax(qR[10], 0.0), vnfR, vtf1R, qR[13], Fef);
                if (jf == nr) {
                    Fec[0] = 0.0; Fec[2] = 0.0; Fec[3] = 0.0;
                    Fef[0] = 0.0; Fef[2] = 0.0; Fef[3] = 0.0;
                }
                double Fq[NVAR];
                Fq[0] = Sm_f * Feg[0];
                Fq[1] = Sm_f * (nxe_f * Feg[1] - nre_f * Feg[2]);
                Fq[2] = Sm_f * (nre_f * Feg[1] + nxe_f * Feg[2]);
                Fq[3] = Sm_f * ref_f * Feg[3];
                Fq[4] = Sm_f * Feg[4]; Fq[5] = Sm_f * Feg[5];
                Fq[6] = Sm_f * Fec[0];
                Fq[7] = Sm_f * (nxe_f * Fec[1] - nre_f * Fec[2]);
                Fq[8] = Sm_f * (nre_f * Fec[1] + nxe_f * Fec[2]);
                Fq[9] = Sm_f * ref_f * Fec[3];
                Fq[10] = Sm_f * Fef[0];
                Fq[11] = Sm_f * (nxe_f * Fef[1] - nre_f * Fef[2]);
                Fq[12] = Sm_f * (nre_f * Fef[1] + nxe_f * Fef[2]);
                Fq[13] = Sm_f * ref_f * Fef[3];

                size_t idL = IDX3(i, jf - 1, k, nr, nth);
                for (int v = 0; v < NVAR; v++) res[v * ncell + idL] -= Fq[v];
                if (jf < nr) {
                    size_t idR = IDX3(i, jf, k, nr, nth);
                    for (int v = 0; v < NVAR; v++) res[v * ncell + idR] += Fq[v];
                }
            }
        }
    }

    /* 5. Azimuthal MUSCL + Gas HLLC + Coarse/Fine Rusanov (with baffles) + Hoop sources */
    for (int i = 0; i < nx; i++) {
        for (int j = 0; j < nr; j++) {
            double S_th_ij = c->S_th[IDX2(i, j, nr)];
            double r_thf_ij = c->r_thf[IDX2(i, j, nr)];
            double hoop_ij = c->hoop[IDX2(i, j, nr)];
            size_t base = IDX3(i, j, 0, nr, nth);
            size_t bface_base = ((size_t)i * nr + j) * (nth + 1);
            size_t bslp_base  = ((size_t)i * nr + j) * (nth + 2);

            for (int kf = 0; kf < nth; kf++) {
                int km2 = (kf - 2 + nth) % nth, km1 = (kf - 1 + nth) % nth, k0 = kf, kp1 = (kf + 1) % nth;
                int zL = (c->has_baffles && c->baffle_slope_zero[bslp_base + kf]);
                int zR = (c->has_baffles && c->baffle_slope_zero[bslp_base + kf + 1]);
                double qL[NVAR], qR[NVAR];
                for (int v = 0; v < NVAR; v++) {
                    const double *pv = P + v * ncell + base;
                    qL[v] = pv[km1] + (zL ? 0.0 : 0.5 * apply_limiter(c->limiter_id, pv[km1] - pv[km2], pv[k0] - pv[km1]));
                    qR[v] = pv[k0]  - (zR ? 0.0 : 0.5 * apply_limiter(c->limiter_id, pv[k0] - pv[km1], pv[kp1] - pv[k0]));
                }
                int is_baf = (c->has_baffles && c->baffle_th_face[bface_base + kf]);
                size_t idL = base + km1, idR = base + k0;
                if (!is_baf) {
                    double Gtg[6], Gtc[4], Gtf[4];
                    hllc_6var_gas(
                        dmax(qL[0], 1e-10), qL[3], qL[1], qL[2], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                        dmax(qR[0], 1e-10), qR[3], qR[1], qR[2], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                        Gtg
                    );
                    rusanov_4var_liq(dmax(qL[6], 0.0), qL[9], qL[7], qL[8], dmax(qR[6], 0.0), qR[9], qR[7], qR[8], Gtc);
                    rusanov_4var_liq(dmax(qL[10], 0.0), qL[13], qL[11], qL[12], dmax(qR[10], 0.0), qR[13], qR[11], qR[12], Gtf);
                    double g[NVAR];
                    g[0] = S_th_ij * Gtg[0]; g[1] = S_th_ij * Gtg[2]; g[2] = S_th_ij * Gtg[3];
                    g[3] = S_th_ij * r_thf_ij * Gtg[1]; g[4] = S_th_ij * Gtg[4]; g[5] = S_th_ij * Gtg[5];
                    g[6] = S_th_ij * Gtc[0]; g[7] = S_th_ij * Gtc[2]; g[8] = S_th_ij * Gtc[3];
                    g[9] = S_th_ij * r_thf_ij * Gtc[1];
                    g[10] = S_th_ij * Gtf[0]; g[11] = S_th_ij * Gtf[2]; g[12] = S_th_ij * Gtf[3];
                    g[13] = S_th_ij * r_thf_ij * Gtf[1];
                    for (int v = 0; v < NVAR; v++) {
                        res[v * ncell + idL] -= g[v];
                        res[v * ncell + idR] += g[v];
                    }
                } else {
                    double GLg[6], GRg[6], GLc[4], GRc[4], GLf[4], GRf[4];
                    double rLc = dmax(qL[0], 1e-10), pLc = dmax(qL[4], 1e-10), yvLc = dclip(qL[5], 0.0, 1.0);
                    double rRc = dmax(qR[0], 1e-10), pRc = dmax(qR[4], 1e-10), yvRc = dclip(qR[5], 0.0, 1.0);
                    hllc_6var_gas(rLc, qL[3], qL[1], qL[2], pLc, yvLc, rLc, -qL[3], qL[1], qL[2], pLc, yvLc, GLg);
                    hllc_6var_gas(rRc, -qR[3], qR[1], qR[2], pRc, yvRc, rRc, qR[3], qR[1], qR[2], pRc, yvRc, GRg);
                    double rcLc = dmax(qL[6], 0.0), rcRc = dmax(qR[6], 0.0);
                    rusanov_4var_liq(rcLc, qL[9], qL[7], qL[8], rcLc, -qL[9], qL[7], qL[8], GLc);
                    rusanov_4var_liq(rcRc, -qR[9], qR[7], qR[8], rcRc, qR[9], qR[7], qR[8], GRc);
                    double rfLc = dmax(qL[10], 0.0), rfRc = dmax(qR[10], 0.0);
                    rusanov_4var_liq(rfLc, qL[13], qL[11], qL[12], rfLc, -qL[13], qL[11], qL[12], GLf);
                    rusanov_4var_liq(rfRc, -qR[13], qR[11], qR[12], rfRc, qR[13], qR[11], qR[12], GRf);

                    res[1 * ncell + idL] -= S_th_ij * GLg[2];
                    res[2 * ncell + idL] -= S_th_ij * GLg[3];
                    res[3 * ncell + idL] -= S_th_ij * r_thf_ij * GLg[1];
                    res[1 * ncell + idR] += S_th_ij * GRg[2];
                    res[2 * ncell + idR] += S_th_ij * GRg[3];
                    res[3 * ncell + idR] += S_th_ij * r_thf_ij * GRg[1];
                    res[9 * ncell + idL] -= S_th_ij * r_thf_ij * GLc[1];
                    res[9 * ncell + idR] += S_th_ij * r_thf_ij * GRc[1];
                    res[13 * ncell + idL] -= S_th_ij * r_thf_ij * GLf[1];
                    res[13 * ncell + idR] += S_th_ij * r_thf_ij * GRf[1];
                }
            }
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double rg = P[0 * ncell + id], wg = P[3 * ncell + id], p = P[4 * ncell + id];
                double rc = P[6 * ncell + id], wc = P[9 * ncell + id];
                double rf = P[10 * ncell + id], wf = P[13 * ncell + id];
                res[2 * ncell + id] += (p + rg * wg * wg) * hoop_ij;
                res[8 * ncell + id] += (rc * wc * wc) * hoop_ij;
                res[12 * ncell + id] += (rf * wf * wf) * hoop_ij;
            }
        }
    }

    /* 6. Gas-Phase Viscous Stress (exact tau_{r,theta} = mu r d(w/r)/dr on r_bar),
     *    Heat Conduction & Fickian Vapor Diffusion */
    double VFx_e_in_out = 0.0;
    if (mu > 0.0) {
        double *du_dr_c = c->du_dr_c, *dv_dr_c = c->dv_dr_c, *dw_dr_c = c->dw_dr_c, *dT_dr_c = c->dT_dr_c, *dyv_dr_c = c->dyv_dr_c;
        double *du_dx_c = c->du_dx_c, *dv_dx_c = c->dv_dx_c, *dw_dx_c = c->dw_dx_c, *dT_dx_c = c->dT_dx_c, *dyv_dx_c = c->dyv_dx_c;
        double *du_dt_c = c->du_dt_c, *dv_dt_c = c->dv_dt_c, *dw_dt_c = c->dw_dt_c;

        if (c->outer_wall_noslip) {
            for (int v = 1; v <= 3; v++) {
                for (int i = 0; i < nx; i++) {
                    const double *p_last = P + v * ncell + IDX3(i, nr - 1, 0, nr, nth);
                    double *pe_wall = Pe + v * pe_stride_v + (size_t)i * pe_stride_x + (size_t)(nr + 2) * nth;
                    for (int k = 0; k < nth; k++) pe_wall[k] = -p_last[k];
                }
            }
        }

        const double inv_2dth = 0.5 / dth, inv_dth = 1.0 / dth;
        for (int i = 0; i < nx; i++) {
            double Rm_i = c->Rm[i], inv_dx_span = 1.0 / c->dx_span[i];
            for (int j = 0; j < nr; j++) {
                double inv_dr_span = 1.0 / (Rm_i * c->deta_span[j]);
                double eRp = c->eta_Rp_c[IDX2(i, j, nr)];
                size_t base = IDX3(i, j, 0, nr, nth);
                size_t bface_base = ((size_t)i * nr + j) * (nth + 1);
                double rb_lo = (j == 0) ? -c->r_bar[IDX2(i, 0, nr)] : c->r_bar[IDX2(i, j - 1, nr)];
                double rb_hi = (j == nr - 1) ? (2.0 * Rm_i - c->r_bar[IDX2(i, nr - 1, nr)]) : c->r_bar[IDX2(i, j + 1, nr)];
                double inv_drb_span = 1.0 / (rb_hi - rb_lo);
                for (int k = 0; k < nth; k++) {
                    size_t id = base + k;
                    size_t off_lo = (size_t)i * pe_stride_x + (size_t)(j + 1) * nth + k;
                    size_t off_hi = (size_t)i * pe_stride_x + (size_t)(j + 3) * nth + k;
                    double dudr = (Pe[1 * pe_stride_v + off_hi] - Pe[1 * pe_stride_v + off_lo]) * inv_dr_span;
                    double dvdr = (Pe[2 * pe_stride_v + off_hi] - Pe[2 * pe_stride_v + off_lo]) * inv_dr_span;
                    double dwdr = (Pe[3 * pe_stride_v + off_hi] - Pe[3 * pe_stride_v + off_lo]) * inv_drb_span;
                    double T_lo = Pe[4 * pe_stride_v + off_lo] / dmax(Pe[0 * pe_stride_v + off_lo], 1e-10);
                    double T_hi = Pe[4 * pe_stride_v + off_hi] / dmax(Pe[0 * pe_stride_v + off_hi], 1e-10);
                    double dTdr = (T_hi - T_lo) * inv_dr_span;
                    double dyvdr = (Pe[5 * pe_stride_v + off_hi] - Pe[5 * pe_stride_v + off_lo]) * inv_dr_span;
                    du_dr_c[id] = dudr; dv_dr_c[id] = dvdr; dw_dr_c[id] = dwdr; dT_dr_c[id] = dTdr; dyv_dr_c[id] = dyvdr;

                    size_t m = (size_t)j * nth + k;
                    size_t x_lo = (size_t)(i + 1) * n_rt + m, x_hi = (size_t)(i + 3) * n_rt + m;
                    du_dx_c[id] = (Px[1 * px_stride_v + x_hi] - Px[1 * px_stride_v + x_lo]) * inv_dx_span - eRp * dudr;
                    dv_dx_c[id] = (Px[2 * px_stride_v + x_hi] - Px[2 * px_stride_v + x_lo]) * inv_dx_span - eRp * dvdr;
                    dw_dx_c[id] = (Px[3 * px_stride_v + x_hi] - Px[3 * px_stride_v + x_lo]) * inv_dx_span - eRp * dwdr;
                    double Tx_lo = Px[4 * px_stride_v + x_lo] / dmax(Px[0 * px_stride_v + x_lo], 1e-10);
                    double Tx_hi = Px[4 * px_stride_v + x_hi] / dmax(Px[0 * px_stride_v + x_hi], 1e-10);
                    dT_dx_c[id] = (Tx_hi - Tx_lo) * inv_dx_span - eRp * dTdr;
                    dyv_dx_c[id] = (Px[5 * px_stride_v + x_hi] - Px[5 * px_stride_v + x_lo]) * inv_dx_span - eRp * dyvdr;

                    int km1 = (k - 1 + nth) % nth, kp1 = (k + 1) % nth;
                    int mL_b = c->has_baffles && c->baffle_th_face[bface_base + k];
                    int mR_b = c->has_baffles && c->baffle_th_face[bface_base + k + 1];
                    double u0 = P[1 * ncell + id], um = P[1 * ncell + base + km1], up = P[1 * ncell + base + kp1];
                    double v0 = P[2 * ncell + id], vm = P[2 * ncell + base + km1], vp = P[2 * ncell + base + kp1];
                    double w0 = P[3 * ncell + id], wm = P[3 * ncell + base + km1], wp = P[3 * ncell + base + kp1];
                    if (mL_b) {
                        du_dt_c[id] = (up - u0) * inv_dth; dv_dt_c[id] = (vp - v0) * inv_dth; dw_dt_c[id] = (wp + w0) * inv_2dth;
                    } else if (mR_b) {
                        du_dt_c[id] = (u0 - um) * inv_dth; dv_dt_c[id] = (v0 - vm) * inv_dth; dw_dt_c[id] = -(w0 + wm) * inv_2dth;
                    } else {
                        du_dt_c[id] = (up - um) * inv_2dth; dv_dt_c[id] = (vp - vm) * inv_2dth; dw_dt_c[id] = (wp - wm) * inv_2dth;
                    }
                }
            }
        }

        /* 6B. Axial viscous & Fickian */
        for (int f = 0; f <= nx; f++) {
            double wL = c->wL_xf[f], wR = c->wR_xf[f], inv_dxf = 1.0 / dx_f[f];
            int iL = (f == 0) ? ((mode == 0) ? (nx - 1) : 0) : (f - 1);
            int iR = (f == nx) ? ((mode == 0) ? 0 : (nx - 1)) : f;
            int zero_qj = (mode != 0 && (f == 0 || f == nx));
            int zero_tau = (mode == 1 && (f == 0 || f == nx));
            for (int j = 0; j < nr; j++) {
                double Sx_fj = c->Sx[IDX2(f, j, nr)], rxf_fj = c->r_xf[IDX2(f, j, nr)], inv_rxf = 1.0 / rxf_fj;
                double eRp_xf = c->eta_Rp_xf[IDX2(f, j, nr)];
                double rbL = c->r_bar[IDX2(iL, j, nr)], rbR = c->r_bar[IDX2(iR, j, nr)];
                for (int k = 0; k < nth; k++) {
                    size_t m = (size_t)j * nth + k;
                    size_t idL = IDX3(iL, j, k, nr, nth), idR = IDX3(iR, j, k, nr, nth);
                    size_t xL = (size_t)(f + 1) * n_rt + m, xR = (size_t)(f + 2) * n_rt + m;
                    double wLa = (f == 0 && mode != 0) ? 1.0 : ((f == nx && mode != 0) ? 0.0 : wL);
                    double wRa = 1.0 - wLa;

                    double dudr_f = wLa * du_dr_c[idL] + wRa * du_dr_c[idR];
                    double dvdr_f = wLa * dv_dr_c[idL] + wRa * dv_dr_c[idR];
                    double dwdr_f = wLa * dw_dr_c[idL] + wRa * dw_dr_c[idR];
                    double dTdr_f = wLa * dT_dr_c[idL] + wRa * dT_dr_c[idR];
                    double dyvdr_f = wLa * dyv_dr_c[idL] + wRa * dyv_dr_c[idR];
                    double dudt_f = wLa * du_dt_c[idL] + wRa * du_dt_c[idR];
                    double div_perp_f = wLa * (dv_dr_c[idL] + (P[2 * ncell + idL] + dw_dt_c[idL]) / rbL)
                                      + wRa * (dv_dr_c[idR] + (P[2 * ncell + idR] + dw_dt_c[idR]) / rbR);

                    double rLx = Px[0 * px_stride_v + xL], rRx = Px[0 * px_stride_v + xR];
                    double uLx = Px[1 * px_stride_v + xL], uRx = Px[1 * px_stride_v + xR];
                    double vLx = Px[2 * px_stride_v + xL], vRx = Px[2 * px_stride_v + xR];
                    double wLx = Px[3 * px_stride_v + xL], wRx = Px[3 * px_stride_v + xR];
                    double TLx = Px[4 * px_stride_v + xL] / dmax(rLx, 1e-10);
                    double TRx = Px[4 * px_stride_v + xR] / dmax(rRx, 1e-10);
                    double yvLx = Px[5 * px_stride_v + xL], yvRx = Px[5 * px_stride_v + xR];

                    double dudx_f = (uRx - uLx) * inv_dxf - eRp_xf * dudr_f;
                    double dvdx_f = (vRx - vLx) * inv_dxf - eRp_xf * dvdr_f;
                    double dwdx_f = (wRx - wLx) * inv_dxf - eRp_xf * dwdr_f;
                    double dTdx_f = (TRx - TLx) * inv_dxf - eRp_xf * dTdr_f;
                    double dyvdx_f = (yvRx - yvLx) * inv_dxf - eRp_xf * dyvdr_f;

                    double uf = wL * uLx + wR * uRx, vf = wL * vLx + wR * vRx, wf = wL * wLx + wR * wRx, rf = wL * rLx + wR * rRx;
                    double txx = zero_tau ? 0.0 : mu * ((4.0 / 3.0) * dudx_f - (2.0 / 3.0) * div_perp_f);
                    double txr = zero_tau ? 0.0 : mu * (dudr_f + dvdx_f);
                    double txt = zero_tau ? 0.0 : mu * (dudt_f * inv_rxf + dwdx_f);
                    double qx  = zero_qj  ? 0.0 : (-k_th * dTdx_f);
                    double jvx = zero_qj  ? 0.0 : (-D_v * rf * dyvdx_f);
                    double fu = Sx_fj * txx, fv = Sx_fj * txr, fw = Sx_fj * rxf_fj * txt;
                    double fe = Sx_fj * (uf * txx + vf * txr + wf * txt - qx), fjv = Sx_fj * jvx;

                    if (f > 0) {
                        size_t id_m = IDX3(f - 1, j, k, nr, nth);
                        res[1 * ncell + id_m] += fu; res[2 * ncell + id_m] += fv; res[3 * ncell + id_m] += fw;
                        res[4 * ncell + id_m] += fe; res[5 * ncell + id_m] -= fjv;
                    }
                    if (f < nx) {
                        size_t id_p = IDX3(f, j, k, nr, nth);
                        res[1 * ncell + id_p] -= fu; res[2 * ncell + id_p] -= fv; res[3 * ncell + id_p] -= fw;
                        res[4 * ncell + id_p] -= fe; res[5 * ncell + id_p] += fjv;
                    }
                    if (c->track_open_budget) {
                        if (f == nx) VFx_e_in_out += fe;
                        else if (f == 0) VFx_e_in_out -= fe;
                    }
                }
            }
        }

        /* 6C. Radial viscous & Fickian */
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
                    double TLe = Pe[4 * pe_stride_v + eL] / dmax(rLe, 1e-10), TRe = Pe[4 * pe_stride_v + eR] / dmax(rRe, 1e-10);
                    double yvLe = Pe[5 * pe_stride_v + eL], yvRe = Pe[5 * pe_stride_v + eR];

                    double dudr = (uRe - uLe) * inv_drf, dvdr = (vRe - vLe) * inv_drf;
                    double d_wr_dr = (wRe / rbR_ef - wLe / rbL_ef) * inv_drb_ef;
                    double dTdr = (TRe - TLe) * inv_drf, dyvdr = (yvRe - yvLe) * inv_drf;
                    double dudx = wL * du_dx_c[idL] + wR * du_dx_c[idR], dvdx = wL * dv_dx_c[idL] + wR * dv_dx_c[idR];
                    double dwdx = wL * dw_dx_c[idL] + wR * dw_dx_c[idR], dTdx = wL * dT_dx_c[idL] + wR * dT_dx_c[idR];
                    double dyvdx = wL * dyv_dx_c[idL] + wR * dyv_dx_c[idR];
                    double dudt = wL * du_dt_c[idL] + wR * du_dt_c[idR], dvdt = wL * dv_dt_c[idL] + wR * dv_dt_c[idR];
                    double dwdt = wL * dw_dt_c[idL] + wR * dw_dt_c[idR];

                    double uf = wL * uLe + wR * uRe, vf = wL * vLe + wR * vRe, wf = wL * wLe + wR * wRe, rf = wL * rLe + wR * rRe;
                    double div_ef = dudx + dvdr + (vf + dwdt) * inv_ref;
                    double txx = mu * (2.0 * dudx - (2.0 / 3.0) * div_ef), trr = mu * (2.0 * dvdr - (2.0 / 3.0) * div_ef);
                    double txr = mu * (dudr + dvdx), txt = mu * (dudt * inv_ref + dwdx), trt = mu * (ref_f * d_wr_dr + dvdt * inv_ref);
                    double qx = -k_th * dTdx, qr = -k_th * dTdr, jve = -D_v * rf * (nxe_f * dyvdx + nre_f * dyvdr);
                    double fx_v = nxe_f * txx + nre_f * txr, fr_v = nxe_f * txr + nre_f * trr, ft_v = nxe_f * txt + nre_f * trt;
                    double fu = Sm_f * fx_v, fv = Sm_f * fr_v, fw = Sm_f * ref_f * ft_v;
                    double fe = Sm_f * (uf * fx_v + vf * fr_v + wf * ft_v - (nxe_f * qx + nre_f * qr)), fjv = Sm_f * jve;

                    res[1 * ncell + idL] += fu; res[2 * ncell + idL] += fv; res[3 * ncell + idL] += fw;
                    res[4 * ncell + idL] += fe; res[5 * ncell + idL] -= fjv;
                    res[1 * ncell + idR] -= fu; res[2 * ncell + idR] -= fv; res[3 * ncell + idR] -= fw;
                    res[4 * ncell + idR] -= fe; res[5 * ncell + idR] += fjv;
                }
            }
        }

        /* 6D. Azimuthal viscous & Fickian + gas viscous hoop */
        for (int i = 0; i < nx; i++) {
            for (int j = 0; j < nr; j++) {
                double S_th_ij = c->S_th[IDX2(i, j, nr)], r_thf_ij = c->r_thf[IDX2(i, j, nr)], inv_rt = 1.0 / r_thf_ij;
                double rb_ij = c->r_bar[IDX2(i, j, nr)], inv_rb = 1.0 / rb_ij, hoop_ij = c->hoop[IDX2(i, j, nr)];
                size_t base = IDX3(i, j, 0, nr, nth), bface_base = ((size_t)i * nr + j) * (nth + 1);
                for (int kf = 0; kf < nth; kf++) {
                    int km1 = (kf - 1 + nth) % nth, k0 = kf;
                    size_t idL = base + km1, idR = base + k0;
                    int is_baf = (c->has_baffles && c->baffle_th_face[bface_base + kf]);
                    if (!is_baf) {
                        double rL = P[0 * ncell + idL], rR = P[0 * ncell + idR];
                        double uL = P[1 * ncell + idL], uR = P[1 * ncell + idR];
                        double vL = P[2 * ncell + idL], vR = P[2 * ncell + idR];
                        double wL = P[3 * ncell + idL], wR = P[3 * ncell + idR];
                        double TL = T_c[idL], TR = T_c[idR], yvL = P[5 * ncell + idL], yvR = P[5 * ncell + idR];
                        double dudt = (uR - uL) * inv_dth, dvdt = (vR - vL) * inv_dth, dwdt = (wR - wL) * inv_dth;
                        double dTdt = (TR - TL) * inv_dth, dyvdt = (yvR - yvL) * inv_dth;
                        double dudx = 0.5 * (du_dx_c[idL] + du_dx_c[idR]), dvdr = 0.5 * (dv_dr_c[idL] + dv_dr_c[idR]);
                        double dwdr = 0.5 * (dw_dr_c[idL] + dw_dr_c[idR]), dwdx = 0.5 * (dw_dx_c[idL] + dw_dx_c[idR]);
                        double uf = 0.5 * (uL + uR), vf = 0.5 * (vL + vR), wf = 0.5 * (wL + wR), rf = 0.5 * (rL + rR);
                        double div_tf = dudx + dvdr + (vf + dwdt) * inv_rt;
                        double txt = mu * (dudt * inv_rt + dwdx), trt = mu * (dwdr - wf * inv_rt + dvdt * inv_rt);
                        double ttt = mu * (2.0 * (dwdt + vf) * inv_rt - (2.0 / 3.0) * div_tf);
                        double qt = -k_th * dTdt * inv_rt, jvt = -D_v * rf * dyvdt * inv_rt;
                        double fu = S_th_ij * txt, fv = S_th_ij * trt, fw = S_th_ij * r_thf_ij * ttt;
                        double fe = S_th_ij * (uf * txt + vf * trt + wf * ttt - qt), fjv = S_th_ij * jvt;
                        res[1 * ncell + idL] += fu; res[2 * ncell + idL] += fv; res[3 * ncell + idL] += fw;
                        res[4 * ncell + idL] += fe; res[5 * ncell + idL] -= fjv;
                        res[1 * ncell + idR] -= fu; res[2 * ncell + idR] -= fv; res[3 * ncell + idR] -= fw;
                        res[4 * ncell + idR] -= fe; res[5 * ncell + idR] += fjv;
                    } else {
                        double uL = P[1 * ncell + idL], uR = P[1 * ncell + idR];
                        double vL = P[2 * ncell + idL], vR = P[2 * ncell + idR];
                        double wL = P[3 * ncell + idL], wR = P[3 * ncell + idR];
                        if (c->baffle_noslip) {
                            double fac = mu / (0.5 * r_thf_ij * dth);
                            res[1 * ncell + idL] += S_th_ij * (-uL * fac); res[2 * ncell + idL] += S_th_ij * (-vL * fac);
                            res[1 * ncell + idR] -= S_th_ij * ( uR * fac); res[2 * ncell + idR] -= S_th_ij * ( vR * fac);
                        }
                        double dw_wL = -2.0 * wL * inv_dth, dw_wR = 2.0 * wR * inv_dth;
                        double div_wL = du_dx_c[idL] + dv_dr_c[idL] + (vL + dw_wL) * inv_rt;
                        double div_wR = du_dx_c[idR] + dv_dr_c[idR] + (vR + dw_wR) * inv_rt;
                        res[3 * ncell + idL] += S_th_ij * r_thf_ij * mu * (2.0 * (dw_wL + vL) * inv_rt - (2.0 / 3.0) * div_wL);
                        res[3 * ncell + idR] -= S_th_ij * r_thf_ij * mu * (2.0 * (dw_wR + vR) * inv_rt - (2.0 / 3.0) * div_wR);
                    }
                }
                for (int k = 0; k < nth; k++) {
                    size_t id = base + k;
                    double v_s = P[2 * ncell + id];
                    double div_c = du_dx_c[id] + dv_dr_c[id] + (v_s + dw_dt_c[id]) * inv_rb;
                    res[2 * ncell + id] -= mu * (2.0 * (dw_dt_c[id] + v_s) * inv_rb - (2.0 / 3.0) * div_c) * hoop_ij;
                }
            }
        }
    }

    /* 7. Exact Conserved Interphase Coupling:
     *    Coarse/Fine Stokes Drag + Slip Vaporization + Weber Secondary Breakup (c -> f) + Gas Arrhenius */
    const double kv_c = c->kv_c, kv_f = c->kv_f, Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn;
    const double ap = c->ap, aT = c->aT, beta_u_c = c->beta_u_c, beta_u_f = c->beta_u_f, eps_u = c->eps_u;
    const double inv_tau_c = (c->tau_c > 0.0) ? (1.0 / c->tau_c) : 0.0;
    const double inv_tau_f = (c->tau_f > 0.0) ? (1.0 / c->tau_f) : 0.0;
    const double k_brk = c->k_brk, s_crit = c->s_crit;
    const double Q_c = c->Q_c, e_l0 = c->e_l0;
    const double inv_Pbar = 1.0 / P_BAR, inv_Tb = 1.0 / T_B;
    const int slip_mode = c->slip_mode, brk_mode = c->brk_mode;
    double tot_brk_rate = 0.0;

    for (int i = 0; i < nx; i++) {
        double wfn_i = (q_noise_step != NULL) ? (INV_GM1 * c->wf_noise[i]) : 0.0;
        for (int j = 0; j < nr; j++) {
            double V_ij = c->V[IDX2(i, j, nr)];
            double rb_ij = c->r_bar[IDX2(i, j, nr)];
            size_t base = IDX3(i, j, 0, nr, nth);
            size_t m_row = (size_t)j * nth;
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double rg = P[0 * ncell + id], ug = P[1 * ncell + id], vg = P[2 * ncell + id], wg = P[3 * ncell + id];
                double p  = P[4 * ncell + id], yvg = P[5 * ncell + id];
                double rc = P[6 * ncell + id], uc = P[7 * ncell + id], vc = P[8 * ncell + id], wc = P[9 * ncell + id];
                double rf = P[10 * ncell + id], uf = P[11 * ncell + id], vf = P[12 * ncell + id], wf = P[13 * ncell + id];
                double Tg = T_c[id];

                double duc = uc - ug, dvc = vc - vg, dwc = wc - wg;
                double Fxc = rc * inv_tau_c * duc, Fyc = rc * inv_tau_c * dvc, Fzc = rc * inv_tau_c * dwc;

                double duf = uf - ug, dvf = vf - vg, dwf = wf - wg;
                double Fxf = rf * inv_tau_f * duf, Fyf = rf * inv_tau_f * dvf, Fzf = rf * inv_tau_f * dwf;

                double pr_ap = 1.0, tr_aT = 1.0;
                if ((kv_c > 0.0 && rc > 0.0) || (kv_f > 0.0 && rf > 0.0)) {
                    double pr = p * inv_Pbar, tr = Tg * inv_Tb;
                    pr_ap = (ap == 1.0) ? pr : pow(pr, ap);
                    tr_aT = (aT == 0.5) ? sqrt(tr) : pow(tr, aT);
                }

                double w_vap_c = 0.0;
                if (kv_c > 0.0 && rc > 0.0) {
                    double sh_c = 1.0;
                    if (beta_u_c > 0.0) {
                        double s2 = (slip_mode == 1) ? (dwc * dwc) : (duc * duc + dvc * dvc + dwc * dwc);
                        sh_c = 1.0 + beta_u_c * (sqrt(s2 + eps_u * eps_u) - eps_u);
                    }
                    w_vap_c = kv_c * rc * pr_ap * tr_aT * sh_c;
                }

                double w_vap_f = 0.0;
                if (kv_f > 0.0 && rf > 0.0) {
                    double sh_f = 1.0;
                    if (beta_u_f > 0.0) {
                        double s2 = (slip_mode == 1) ? (dwf * dwf) : (duf * duf + dvf * dvf + dwf * dwf);
                        sh_f = 1.0 + beta_u_f * (sqrt(s2 + eps_u * eps_u) - eps_u);
                    }
                    w_vap_f = kv_f * rf * pr_ap * tr_aT * sh_f;
                }

                double w_brk = 0.0;
                double dE_brk = 0.0;
                if (k_brk > 0.0 && rc > 0.0) {
                    double s2_b = (brk_mode == 1) ? (dvc * dvc + dwc * dwc) : (duc * duc + dvc * dvc + dwc * dwc);
                    double s_we = sqrt(rg * s2_b);
                    if (s_we > s_crit) {
                        w_brk = k_brk * rc * (s_we - s_crit);
                        tot_brk_rate += V_ij * w_brk;
                        if (rf > 1e-12) {
                            double dux = uc - uf, duy = vc - vf, duz = wc - wf;
                            dE_brk = 0.5 * w_brk * (dux * dux + duy * duy + duz * duz);
                        }
                    }
                }

                double w_rxn = 0.0;
                if (Arxn > 0.0 && yvg > 0.0) {
                    double T_cl = dmax(Tg, 0.05);
                    double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                    w_rxn = Arxn * (rg * yvg) * pow(p * inv_Pbar, n_rxn) * exp(arg);
                }

                double mom_cx = Fxc + w_vap_c * uc;
                double mom_cy = Fyc + w_vap_c * vc;
                double mom_cz = Fzc + w_vap_c * wc;
                double mom_fx = Fxf + w_vap_f * uf;
                double mom_fy = Fyf + w_vap_f * vf;
                double mom_fz = Fzf + w_vap_f * wf;

                double uc2 = uc * uc + vc * vc + wc * wc;
                double uf2 = uf * uf + vf * vf + wf * wf;
                double drag_work = (Fxc * uc + Fyc * vc + Fzc * wc) + (Fxf * uf + Fyf * vf + Fzf * wf);
                double w_vap_tot = w_vap_c + w_vap_f;

                /* Gas phase */
                res[0 * ncell + id] += V_ij * w_vap_tot;
                res[1 * ncell + id] += V_ij * (mom_cx + mom_fx);
                res[2 * ncell + id] += V_ij * (mom_cy + mom_fy);
                res[3 * ncell + id] += V_ij * rb_ij * (mom_cz + mom_fz);
                res[4 * ncell + id] += V_ij * (Q_c * w_rxn + e_l0 * w_vap_tot + drag_work
                                             + 0.5 * (w_vap_c * uc2 + w_vap_f * uf2) + dE_brk);
                res[5 * ncell + id] += V_ij * (w_vap_tot - w_rxn);

                /* Coarse parent bin c */
                res[6 * ncell + id] -= V_ij * (w_vap_c + w_brk);
                res[7 * ncell + id] -= V_ij * (mom_cx + w_brk * uc);
                res[8 * ncell + id] -= V_ij * (mom_cy + w_brk * vc);
                res[9 * ncell + id] -= V_ij * rb_ij * (mom_cz + w_brk * wc);

                /* Fine daughter bin f (inherits parent velocity u_c on breakup) */
                res[10 * ncell + id] += V_ij * (w_brk - w_vap_f);
                res[11 * ncell + id] += V_ij * (w_brk * uc - mom_fx);
                res[12 * ncell + id] += V_ij * (w_brk * vc - mom_fy);
                res[13 * ncell + id] += V_ij * rb_ij * (w_brk * wc - mom_fz);

                if (q_noise_step != NULL) {
                    res[4 * ncell + id] += V_ij * wfn_i * q_noise_step[m_row + k];
                }
            }
        }
    }

    /* 8. Cavity ODEs */
    if (c->n_cav > 0) {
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
    if (brk_rate_out != NULL) {
        *brk_rate_out = tot_brk_rate;
    }
}

double pd_max_inv_dt_c(const PolyCtx *c, const double *Q) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const double inv_cfl = 1.0 / c->cfl;
    const double mu = c->mu, nu_fac = dmax(4.0 / 3.0, GAMMA / PR_VAL) * mu / 0.40;
    const double kv_c = c->kv_c, kv_f = c->kv_f, Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn, Q_c = c->Q_c;
    const double ap = c->ap, aT = c->aT, beta_u_c = c->beta_u_c, beta_u_f = c->beta_u_f, eps_u = c->eps_u;
    const double inv_tau_c = (c->tau_c > 0.0) ? (1.0 / c->tau_c) : 0.0;
    const double inv_tau_f = (c->tau_f > 0.0) ? (1.0 / c->tau_f) : 0.0;
    const double k_brk = c->k_brk, s_crit = c->s_crit;
    const double inv_Pbar = 1.0 / P_BAR, inv_Tb = 1.0 / T_B;
    const int slip_mode = c->slip_mode, brk_mode = c->brk_mode;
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
                double rg = dmax(Q[0 * ncell + id] * inv_V, 1e-10);
                double inv_Vrg = inv_V / rg;
                double ug = Q[1 * ncell + id] * inv_Vrg, vg = Q[2 * ncell + id] * inv_Vrg, wg = Q[3 * ncell + id] * inv_Vrg * inv_rb;
                double p  = dmax(GM1 * (Q[4 * ncell + id] * inv_V - 0.5 * rg * (ug * ug + vg * vg + wg * wg)), 1e-10);
                double yvg = dclip(Q[5 * ncell + id] * inv_Vrg, 0.0, 1.0);

                double rc = dmax(Q[6 * ncell + id] * inv_V, 0.0);
                double inv_rcm = 1.0 / (rc + EPS_LM);
                double uc = (Q[7 * ncell + id] * inv_V + EPS_LM * ug) * inv_rcm;
                double vc = (Q[8 * ncell + id] * inv_V + EPS_LM * vg) * inv_rcm;
                double wc = (Q[9 * ncell + id] * inv_V * inv_rb + EPS_LM * wg) * inv_rcm;

                double rf = dmax(Q[10 * ncell + id] * inv_V, 0.0);
                double inv_rfm = 1.0 / (rf + EPS_LM);
                double uf = (Q[11 * ncell + id] * inv_V + EPS_LM * ug) * inv_rfm;
                double vf = (Q[12 * ncell + id] * inv_V + EPS_LM * vg) * inv_rfm;
                double wf = (Q[13 * ncell + id] * inv_V * inv_rb + EPS_LM * wg) * inv_rfm;

                double Tg = p / rg, cg = sqrt(GAMMA * Tg);
                double inv_dt = (dmax(fabs(ug) + cg, dmax(fabs(uc), fabs(uf))) * inv_dx
                               + dmax(fabs(vg) + cg, dmax(fabs(vc), fabs(vf))) * inv_dr
                               + dmax(fabs(wg) + cg, dmax(fabs(wc), fabs(wf))) * inv_rdt) * inv_cfl;
                if (mu > 0.0) inv_dt += (nu_fac / rg) * diff_geom;

                /* Polydisperse drag stiffness bound: (1 + rc/rg)/tau_c + (1 + rf/rg)/tau_f */
                double drag_stiff = 0.0;
                if (inv_tau_c > 0.0) drag_stiff += (1.0 + rc / rg) * inv_tau_c;
                if (inv_tau_f > 0.0) drag_stiff += (1.0 + rf / rg) * inv_tau_f;
                if (drag_stiff > 0.0) inv_dt += drag_stiff / 0.35;

                /* Vaporization + breakup + Arrhenius stiffness */
                if (kv_c > 0.0 || kv_f > 0.0 || k_brk > 0.0 || Arxn > 0.0) {
                    double k_ch = 0.0;
                    double pr = p * inv_Pbar, tr = Tg * inv_Tb;
                    double pr_ap = (ap == 1.0) ? pr : pow(pr, ap);
                    double tr_aT = (aT == 0.5) ? sqrt(tr) : pow(tr, aT);
                    double duc = uc - ug, dvc = vc - vg, dwc = wc - wg;
                    if (kv_c > 0.0) {
                        double sh_c = 1.0;
                        if (beta_u_c > 0.0) {
                            double s2 = (slip_mode == 1) ? (dwc * dwc) : (duc * duc + dvc * dvc + dwc * dwc);
                            sh_c = 1.0 + beta_u_c * (sqrt(s2 + eps_u * eps_u) - eps_u);
                        }
                        k_ch = dmax(k_ch, kv_c * pr_ap * tr_aT * sh_c);
                    }
                    if (kv_f > 0.0) {
                        double duf = uf - ug, dvf = vf - vg, dwf = wf - wg;
                        double sh_f = 1.0;
                        if (beta_u_f > 0.0) {
                            double s2 = (slip_mode == 1) ? (dwf * dwf) : (duf * duf + dvf * dvf + dwf * dwf);
                            sh_f = 1.0 + beta_u_f * (sqrt(s2 + eps_u * eps_u) - eps_u);
                        }
                        k_ch = dmax(k_ch, kv_f * pr_ap * tr_aT * sh_f);
                    }
                    if (k_brk > 0.0 && rc > 0.0) {
                        double s2_b = (brk_mode == 1) ? (dvc * dvc + dwc * dwc) : (duc * duc + dvc * dvc + dwc * dwc);
                        double s_we = sqrt(rg * s2_b);
                        if (s_we > s_crit) k_ch += k_brk * (s_we - s_crit);
                    }
                    if (Arxn > 0.0) {
                        double T_cl = dmax(Tg, 0.05);
                        double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                        k_ch += Arxn * pow(pr, n_rxn) * exp(arg) * (
                            1.0 + theta_a * (T_B / T_cl) * (Q_c * GM1 / T_cl) * yvg
                        );
                    }
                    inv_dt += k_ch / 0.28;
                }
                if (inv_dt > max_inv) max_inv = inv_dt;
            }
        }
    }
    return max_inv;
}

int pd_advance_rk2_block_c(
    PolyCtx *c,
    double *Q,
    double *cav_Pc,
    double *cav_qt,
    double *m_inj_io,
    double *t_io,
    double t_end,
    double fixed_dt,
    int n_sub,
    const double *noise_xi,
    int noise_is_dW,
    const double *init_inv,
    double *max_cons_io,
    double *min_species_io,
    double *cum_open_flux_io,
    double *cum_brk_mass_io,
    double *peak_brk_rate_io,
    double *dt_sum_io
) {
    const size_t ncell = (size_t)c->nx * c->nr * c->nth;
    const size_t n14 = NVAR * ncell;
    const size_t n_rt = (size_t)c->nr * c->nth;
    const int nc = c->n_cav;
    const double H_l_const = c->Q_c - c->L_vap + CP_VAL * c->T_in0;
    int steps_done = 0;

    for (int s = 0; s < n_sub; s++) {
        double t = *t_io;
        if (t >= t_end - 1e-12) break;
        double dt = (fixed_dt > 0.0) ? dmin(fixed_dt, t_end - t) : dmin(1.0 / pd_max_inv_dt_c(c, Q), t_end - t);
        if (dt <= 0.0) break;

        double *q_noise = NULL;
        if (c->has_noise && noise_xi != NULL && t < c->noise_t_off - 1e-12) {
            double scale = noise_is_dW ? (c->noise_sigma / dt) : (c->noise_sigma / sqrt(dt));
            const double *xi = noise_xi + (size_t)s * 6;
            double *qn = c->q_noise_2d;
            memset(qn, 0, n_rt * sizeof(double));
            for (int m_idx = 0; m_idx < 6; m_idx++) {
                double w_m = scale * xi[m_idx];
                const double *bm = c->noise_basis + (size_t)m_idx * n_rt;
                for (size_t m = 0; m < n_rt; m++) qn[m] += w_m * bm[m];
            }
            q_noise = qn;
        }

        double dm1 = 0.0, dm2 = 0.0, bf1[2] = {0.0, 0.0}, bf2[2] = {0.0, 0.0};
        double brk1 = 0.0, brk2 = 0.0;
        pd_compute_rhs_c(c, Q, cav_Pc, cav_qt, *m_inj_io, q_noise, c->k1, c->dPc1, c->dqt1, &dm1,
                         c->track_open_budget ? bf1 : NULL, &brk1);
        for (size_t u = 0; u < n14; u++) c->Q1[u] = Q[u] + dt * c->k1[u];
        double m1 = *m_inj_io + dt * dm1;
        for (int ic = 0; ic < nc; ic++) {
            c->Pc1[ic] = cav_Pc[ic] + dt * c->dPc1[ic];
            c->qt1[ic] = cav_qt[ic] + dt * c->dqt1[ic];
        }

        pd_compute_rhs_c(c, c->Q1, c->Pc1, c->qt1, m1, q_noise, c->k2, c->dPc2, c->dqt2, &dm2,
                         c->track_open_budget ? bf2 : NULL, &brk2);
        for (size_t u = 0; u < n14; u++) Q[u] = 0.5 * (Q[u] + c->Q1[u] + dt * c->k2[u]);
        *m_inj_io = 0.5 * (*m_inj_io + m1 + dt * dm2);
        for (int ic = 0; ic < nc; ic++) {
            cav_Pc[ic] += 0.5 * dt * (c->dPc1[ic] + c->dPc2[ic]);
            cav_qt[ic] += 0.5 * dt * (c->dqt1[ic] + c->dqt2[ic]);
        }
        if (c->track_open_budget && cum_open_flux_io != NULL) {
            cum_open_flux_io[0] += 0.5 * dt * (bf1[0] + bf2[0]);
            cum_open_flux_io[1] += 0.5 * dt * (bf1[1] + bf2[1]);
        }
        if (cum_brk_mass_io != NULL) {
            *cum_brk_mass_io += 0.5 * dt * (brk1 + brk2);
        }
        if (peak_brk_rate_io != NULL) {
            double bavg = 0.5 * (brk1 + brk2);
            if (bavg > *peak_brk_rate_io) *peak_brk_rate_io = bavg;
        }

        *t_io = t + dt;
        *dt_sum_io += dt;
        steps_done++;

        if ((c->mode == 0 || c->mode == 1) && init_inv != NULL) {
            double m_tot = 0.0, L_tot = 0.0, E_tot = 0.0;
            double msp = *min_species_io;
            for (int i = 0; i < c->nx; i++) {
                for (int j = 0; j < c->nr; j++) {
                    double V_ij = c->V[IDX2(i, j, c->nr)], inv_V = 1.0 / V_ij, inv_rb = 1.0 / c->r_bar[IDX2(i, j, c->nr)];
                    size_t base = IDX3(i, j, 0, c->nr, c->nth);
                    for (int k = 0; k < c->nth; k++) {
                        size_t id = base + k;
                        double q0 = Q[0 * ncell + id], q3 = Q[3 * ncell + id], q4 = Q[4 * ncell + id], q5 = Q[5 * ncell + id];
                        double q6 = Q[6 * ncell + id], q7 = Q[7 * ncell + id], q8 = Q[8 * ncell + id], q9 = Q[9 * ncell + id];
                        double q10 = Q[10 * ncell + id], q11 = Q[11 * ncell + id], q12 = Q[12 * ncell + id], q13 = Q[13 * ncell + id];
                        double rc = dmax(q6 * inv_V, 0.0);
                        double uc = (rc > 1e-12) ? (q7 * inv_V / rc) : 0.0;
                        double vc = (rc > 1e-12) ? (q8 * inv_V / rc) : 0.0;
                        double wc = (rc > 1e-12) ? (q9 * inv_V * inv_rb / rc) : 0.0;
                        double rf = dmax(q10 * inv_V, 0.0);
                        double uf = (rf > 1e-12) ? (q11 * inv_V / rf) : 0.0;
                        double vf = (rf > 1e-12) ? (q12 * inv_V / rf) : 0.0;
                        double wf = (rf > 1e-12) ? (q13 * inv_V * inv_rb / rf) : 0.0;
                        m_tot += q0 + q6 + q10;
                        L_tot += q3 + q9 + q13;
                        E_tot += q4 + 0.5 * V_ij * (rc * (uc * uc + vc * vc + wc * wc) + rf * (uf * uf + vf * vf + wf * wf))
                               + c->Q_c * q5 + H_l_const * (q6 + q10);
                        double rv = q5 * inv_V;
                        if (rc < msp) msp = rc;
                        if (rf < msp) msp = rf;
                        if (rv < msp) msp = rv;
                    }
                }
            }
            double cur[3] = {m_tot, L_tot, E_tot};
            for (int idx = 0; idx < 3; idx++) {
                double err = fabs(cur[idx] - init_inv[idx]) / dmax(fabs(init_inv[idx]), 1.0);
                if (err > max_cons_io[idx]) max_cons_io[idx] = err;
            }
            *min_species_io = msp;
        }
    }
    return steps_done;
}
