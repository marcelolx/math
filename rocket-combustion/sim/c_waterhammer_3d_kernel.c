/*
 * High-Performance C99 RHS & RK2 Kernel for 11-Equation 3D Cylindrical Compressible
 * Navier-Stokes + Non-Isothermal Dilute Two-Phase Euler-Euler Spray +
 * Distributed 1D Compressible Waterhammer Feed-Pipe, Brennen Turbopump Cavitation
 * (Compliance C_b & Non-Passive Mass-Flow Gain Factor M_b), and Spatial Accumulator Network:
 *   - Gas phase (6 conserved fields): rho_g, rho_g*u_g, rho_g*v_g, r*rho_g*w_g, E_g, rho_v
 *   - Dispersed liquid phase (5 conserved fields): rho_l, rho_l*u_l, rho_l*v_l, r*rho_l*w_l, rho_l*e_l
 *   - feed_mode = 0..3: Bit-identical to Entry 024 (c_pogo_3d_kernel.c)
 *   - feed_mode = 4: Distributed staggered-grid 1D compressible waterhammer pipe (N cells)
 *       + Brennen (1978) cavitating turbopump (L_s, R_s, C_b, M_b, m_p, L_pump, R_pump)
 *       + up to 2 movable RLC gas-spring accumulators (loc = -1 suction, 0..N-1 pipe cell)
 *       + downstream injector (L_d = 2*psi_d*tau_d, R_d = 2*psi_d, check valve)
 *       + optional causal 2nd-order active servo-valve (wh_active = 1)
 *     wh_state layout (length 2*N + 7):
 *       [0 .. N-1]  : p_0 .. p_{N-1}  (pipe cell pressure perturbations / P_BAR)
 *       [N .. 2*N]  : q_0 .. q_N      (pipe face flow perturbations (m - M_c) / M_c)
 *       [2*N + 1]   : q_s             (suction duct flow perturbation)
 *       [2*N + 2]   : p_1             (pump suction pressure perturbation)
 *       [2*N + 3]   : dp_a1           (accumulator 1 gas pressure perturbation)
 *       [2*N + 4]   : q_a1            (accumulator 1 neck flow perturbation)
 *       [2*N + 5]   : dp_a2           (accumulator 2 gas pressure perturbation)
 *       [2*N + 6]   : q_a2            (accumulator 2 neck flow perturbation)
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GAMMA   1.25
#define GM1     0.25
#define INV_GM1 4.0
#define CV_VAL  4.0
#define CP_VAL  5.0
#define P_BAR   0.80
#define T_B     0.80
#define PR_VAL  0.72
#define SC_VAL  0.72
#define EPS_LM  1e-12
#define NVAR    11
#define NFEED   6

static inline double dmax(double a, double b) { return a > b ? a : b; }
static inline double dmin(double a, double b) { return a < b ? a : b; }
static inline double dclip(double x, double lo, double hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

static inline double tvd_limit(double a, double b, int lim_id) {
    double ab = a * b;
    if (ab <= 0.0) return 0.0;
    if (lim_id == 1) {
        /* minmod */
        return (a > 0.0) ? dmin(a, b) : dmax(a, b);
    } else if (lim_id == 2) {
        /* van Albada (1982): C^0 at a*b=0, C^inf for a*b>0, gentler cap (1+sqrt(2))/2 */
        return ab * (a + b) / (a * a + b * b + 1e-30);
    }
    /* default lim_id == 0: van Leer */
    return 2.0 * ab / (a + b);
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

/* Pressureless Euler-Euler dispersed liquid Rusanov flux (5 vars: rho_l, mom_n, mom_t1, mom_t2, rho_l*e_l) */
static inline void rusanov_5var_liq(
    double rlL, double vnL, double vt1L, double vt2L, double elL,
    double rlR, double vnR, double vt1R, double vt2R, double elR,
    double Fl[5]
) {
    double s = dmax(fabs(vnL), fabs(vnR));
    double UL0 = rlL, UL1 = rlL * vnL, UL2 = rlL * vt1L, UL3 = rlL * vt2L, UL4 = rlL * elL;
    double UR0 = rlR, UR1 = rlR * vnR, UR2 = rlR * vt1R, UR3 = rlR * vt2R, UR4 = rlR * elR;
    Fl[0] = 0.5 * (UL0 * vnL + UR0 * vnR) - 0.5 * s * (UR0 - UL0);
    Fl[1] = 0.5 * (UL1 * vnL + UR1 * vnR) - 0.5 * s * (UR1 - UL1);
    Fl[2] = 0.5 * (UL2 * vnL + UR2 * vnR) - 0.5 * s * (UR2 - UL2);
    Fl[3] = 0.5 * (UL3 * vnL + UR3 * vnR) - 0.5 * s * (UR3 - UL3);
    Fl[4] = 0.5 * (UL4 * vnL + UR4 * vnR) - 0.5 * s * (UR4 - UL4);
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
    int slip_mode;          /* 0 = 3D slip |u_g - u_l|, 1 = azimuthal slip |w_g - w_l| */
    int limiter_id;         /* 0 = van_leer, 1 = minmod, 2 = van_albada */
    int heatup_gate;        /* 0 = isothermal-rate vap, 1 = sigmoid f_heat(T_l; T_boil, dT_boil) */
    int feed_mode;          /* 0..3 Entry 024; 4 = distributed 1D waterhammer + Brennen turbopump */
    int f_hard_stop;        /* 0 = command clip only, 1 = hard mechanical stroke stop u_eff = clip(u_act, +-u_max) */
    int last_u_sat;         /* 1 if command or hard stop saturated on most recent RHS evaluation */
    int wh_N;               /* number of 1D waterhammer pressure cells (>= 1 when feed_mode == 4) */
    int wh_has_pump;        /* 0 = constant-pressure upstream tank; 1 = Brennen cavitating turbopump */
    int wh_acc1_loc;        /* -1 = pump suction p_1; 0..N-1 = pipe cell index */
    int wh_acc2_loc;        /* -1 = pump suction p_1; 0..N-1 = pipe cell index */
    int wh_active;          /* 1 = enable active servo-valve on injector face in feed_mode == 4 */
    int cfl_hits;           /* fixed-dt CFL exceedance counter */

    double M_c, dth, mu, k_th, D_v;
    double Theta, T_in0, rho_g_in0, Y_l_in, Z_in, Q_c, L_vap, e_l0;
    double kv, Arxn, theta_a, n_rxn, ap, aT, beta_u, eps_u, tau_d;
    double kappa_c, c_l, tau_T, beta_T, T_boil, dT_boil;
    double f_psi, f_tau_inj, p_face_base, A_in_tot;
    double f_psi_u, f_psi_d, f_tau_u, f_tau_d, f_Ca, f_Ra, f_Ra_nl;
    double f_Kp, f_Kd, f_tau_df, f_wv, f_zetav, f_tau_act, f_umax;
    double wh_Tw, wh_Lp, wh_Rp;
    double wh_Ls, wh_Rs, wh_Cb, wh_Mb, wh_mp, wh_Lpump, wh_Rpump;
    double wh_La1, wh_Ca2, wh_La2, wh_Ra2, wh_Ra2_nl;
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

    double *P;       /* 11 * nx * nr * nth */
    double *Px;      /* 11 * (nx+4) * nr * nth */
    double *Pe;      /* 11 * nx * (nr+4) * nth */
    double *T_c;     /* nx * nr * nth */
    double *du_dr_c, *dv_dr_c, *dw_dr_c, *dT_dr_c, *dyv_dr_c;
    double *du_dx_c, *dv_dx_c, *dw_dx_c, *dT_dx_c, *dyv_dx_c;
    double *du_dt_c, *dv_dt_c, *dw_dt_c;
    double *port_flux, *p_in_face, *q_noise_2d;
    double *k1, *k2, *Q1;
    double *dPc1, *dqt1, *dPc2, *dqt2, *Pc1, *qt1;
    double *dwh1, *dwh2, *wh1;
} WhCtx;

#define IDX3(i, j, k, nr, nth)   (((size_t)(i) * (nr) + (j)) * (nth) + (k))
#define IDX2(i, j, nr)           ((size_t)(i) * (nr) + (j))

WhCtx *wh_ctx_create(
    int nx, int nr, int nth, int mode, int outer_wall_noslip,
    int has_baffles, int baffle_noslip, int has_feed, int f_nl, int f_check_valve,
    int n_cav, int has_noise, int track_open_budget, int slip_mode,
    int limiter_id, int heatup_gate, int feed_mode, int f_hard_stop,
    int wh_N, int wh_has_pump, int wh_acc1_loc, int wh_acc2_loc, int wh_active,
    double M_c, double dth, double mu, double k_th, double D_v,
    double Theta, double Y_l_in, double Q_c, double L_vap,
    double kv, double Arxn, double theta_a, double n_rxn, double ap, double aT,
    double beta_u, double eps_u, double tau_d,
    double kappa_c, double tau_T, double beta_T, double T_boil, double dT_boil,
    double f_psi, double f_tau_inj, double p_face_base, double A_in_tot,
    double f_psi_u, double f_psi_d, double f_tau_u, double f_tau_d,
    double f_Ca, double f_Ra, double f_Ra_nl,
    double f_Kp, double f_Kd, double f_tau_df, double f_wv, double f_zetav, double f_tau_act, double f_umax,
    double wh_Tw, double wh_Lp, double wh_Rp,
    double wh_Ls, double wh_Rs, double wh_Cb, double wh_Mb, double wh_mp, double wh_Lpump, double wh_Rpump,
    double wh_La1, double wh_Ca2, double wh_La2, double wh_Ra2, double wh_Ra2_nl,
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
    WhCtx *c = (WhCtx *)calloc(1, sizeof(WhCtx));
    if (!c) return NULL;
    c->nx = nx; c->nr = nr; c->nth = nth; c->mode = mode;
    c->outer_wall_noslip = outer_wall_noslip;
    c->has_baffles = has_baffles; c->baffle_noslip = baffle_noslip;
    c->has_feed = has_feed; c->f_nl = f_nl; c->f_check_valve = f_check_valve;
    c->n_cav = n_cav; c->has_noise = has_noise; c->track_open_budget = track_open_budget;
    c->slip_mode = slip_mode; c->limiter_id = limiter_id; c->heatup_gate = heatup_gate;
    c->feed_mode = feed_mode; c->f_hard_stop = f_hard_stop;
    c->wh_N = wh_N > 0 ? wh_N : 1;
    c->wh_has_pump = wh_has_pump; c->wh_acc1_loc = wh_acc1_loc;
    c->wh_acc2_loc = wh_acc2_loc; c->wh_active = wh_active;
    c->cfl_hits = 0;
    c->M_c = M_c; c->dth = dth; c->mu = mu; c->k_th = k_th; c->D_v = D_v;
    c->Theta = Theta; c->T_in0 = T_B / Theta; c->rho_g_in0 = P_BAR / c->T_in0;
    c->Y_l_in = Y_l_in; c->Z_in = Y_l_in / dmax(1.0 - Y_l_in, 1e-6);
    c->Q_c = Q_c; c->L_vap = L_vap; c->e_l0 = CP_VAL * c->T_in0 - L_vap;
    c->kv = kv; c->Arxn = Arxn; c->theta_a = theta_a; c->n_rxn = n_rxn;
    c->ap = ap; c->aT = aT; c->beta_u = beta_u; c->eps_u = eps_u; c->tau_d = tau_d;
    c->kappa_c = kappa_c; c->c_l = kappa_c * CP_VAL; c->tau_T = tau_T;
    c->beta_T = beta_T; c->T_boil = T_boil; c->dT_boil = dmax(dT_boil, 1e-4);
    c->f_psi = f_psi; c->f_tau_inj = f_tau_inj; c->p_face_base = p_face_base; c->A_in_tot = A_in_tot;
    c->f_psi_u = f_psi_u; c->f_psi_d = f_psi_d; c->f_tau_u = f_tau_u; c->f_tau_d = f_tau_d;
    c->f_Ca = f_Ca; c->f_Ra = f_Ra; c->f_Ra_nl = f_Ra_nl;
    c->f_Kp = f_Kp; c->f_Kd = f_Kd; c->f_tau_df = f_tau_df;
    c->f_wv = f_wv; c->f_zetav = f_zetav; c->f_tau_act = f_tau_act; c->f_umax = f_umax;
    c->wh_Tw = wh_Tw; c->wh_Lp = wh_Lp; c->wh_Rp = wh_Rp;
    c->wh_Ls = wh_Ls; c->wh_Rs = wh_Rs; c->wh_Cb = wh_Cb; c->wh_Mb = wh_Mb;
    c->wh_mp = wh_mp; c->wh_Lpump = wh_Lpump; c->wh_Rpump = wh_Rpump;
    c->wh_La1 = wh_La1; c->wh_Ca2 = wh_Ca2; c->wh_La2 = wh_La2;
    c->wh_Ra2 = wh_Ra2; c->wh_Ra2_nl = wh_Ra2_nl;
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
    size_t nwh_alloc = (size_t)(2 * c->wh_N + 7);
    c->dwh1 = (double *)calloc(nwh_alloc, sizeof(double));
    c->dwh2 = (double *)calloc(nwh_alloc, sizeof(double));
    c->wh1  = (double *)calloc(nwh_alloc, sizeof(double));
    return c;
}

void wh_ctx_destroy(WhCtx *c) {
    if (!c) return;
    free(c->P); free(c->Px); free(c->Pe); free(c->T_c);
    free(c->du_dr_c); free(c->dv_dr_c); free(c->dw_dr_c); free(c->dT_dr_c); free(c->dyv_dr_c);
    free(c->du_dx_c); free(c->dv_dx_c); free(c->dw_dx_c); free(c->dT_dx_c); free(c->dyv_dx_c);
    free(c->du_dt_c); free(c->dv_dt_c); free(c->dw_dt_c);
    free(c->port_flux); free(c->p_in_face); free(c->q_noise_2d);
    free(c->k1); free(c->k2); free(c->Q1);
    free(c->dPc1); free(c->dqt1); free(c->dPc2); free(c->dqt2); free(c->Pc1); free(c->qt1);
    free(c->dwh1); free(c->dwh2); free(c->wh1);
    free(c);
}

int wh_get_cfl_hits_c(const WhCtx *c) {
    return c ? c->cfl_hits : 0;
}

static inline double feed_res_fn(double m_cur, double M_c, int f_nl) {
    return f_nl ? (0.5 * ((m_cur * fabs(m_cur)) / M_c - M_c)) : (m_cur - M_c);
}

static inline double feed_res_q(double q, int f_nl) {
    if (!f_nl) return q;
    double r = 1.0 + q;
    return 0.5 * (r * fabs(r) - 1.0);
}

void wh_compute_rhs_c(
    WhCtx *c,
    const double *Q,
    const double *cav_Pc,
    const double *cav_qt,
    const double *feed_state,
    const double *wh_state,
    const double *q_noise_step,
    double *res,
    double *dPc_out,
    double *dqt_out,
    double *dfeed_out,
    double *dwh_out,
    double *b_flux_out
) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const size_t n_rt = (size_t)nr * nth;
    const int mode = c->mode;
    const int lim_id = c->limiter_id;
    const double dth = c->dth;
    const double mu = c->mu, k_th = c->k_th, D_v = c->D_v;
    const double c_l = c->c_l, T_in0 = c->T_in0;
    double *P = c->P, *Px = c->Px, *Pe = c->Pe, *T_c = c->T_c;

    /* 1. Conservative -> Primitive (6 gas + 5 liquid) */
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
                double Tg = p / rg;

                double rl = dmax(Q[6 * ncell + id] * inv_V, 0.0);
                double inv_rlm = 1.0 / (rl + EPS_LM);
                double ul = (Q[7 * ncell + id] * inv_V + EPS_LM * ug) * inv_rlm;
                double vl = (Q[8 * ncell + id] * inv_V + EPS_LM * vg) * inv_rlm;
                double wl = (Q[9 * ncell + id] * inv_V * inv_rb + EPS_LM * wg) * inv_rlm;
                double el = 0.0;
                if (c_l > 0.0) {
                    double el_eq = c_l * (Tg - T_in0);
                    el = (Q[10 * ncell + id] * inv_V + EPS_LM * el_eq) * inv_rlm;
                }

                P[0 * ncell + id] = rg;  P[1 * ncell + id] = ug;  P[2 * ncell + id] = vg;
                P[3 * ncell + id] = wg;  P[4 * ncell + id] = p;   P[5 * ncell + id] = yvg;
                P[6 * ncell + id] = rl;  P[7 * ncell + id] = ul;  P[8 * ncell + id] = vl;
                P[9 * ncell + id] = wl;  P[10 * ncell + id] = el;
                T_c[id] = Tg;
            }
        }
    }

    memset(res, 0, NVAR * ncell * sizeof(double));

    double *port_flux = c->port_flux;
    if (c->n_cav > 0 && cav_qt != NULL) {
        memset(port_flux, 0, n_rt * sizeof(double));
        for (int ic = 0; ic < c->n_cav; ic++) {
            double qt = cav_qt[ic];
            const double *Wc = c->cav_W + (size_t)ic * n_rt;
            for (size_t m = 0; m < n_rt; m++) port_flux[m] += qt * Wc[m];
        }
    }

    double m_in_eff = c->M_c;
    if (c->has_feed) {
        if (c->feed_mode == 4 && wh_state != NULL) {
            double qN_now = wh_state[2 * c->wh_N];
            double m_inj_now = c->M_c * (1.0 + qN_now);
            m_in_eff = c->f_check_valve ? dmax(0.0, m_inj_now) : m_inj_now;
        } else if (feed_state != NULL) {
            double m_inj_now = feed_state[1];
            m_in_eff = c->f_check_valve ? dmax(0.0, m_inj_now) : m_inj_now;
        }
    }

    /* 2. Build Px (11, nx+4, nr, nth) */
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
            double sgn = (v == 1 || v == 7) ? -1.0 : 1.0;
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
        double m_l_in = c->Y_l_in * m_in_eff;
        double rl_in = c->Z_in * c->rho_g_in0;
        double ul_in = (rl_in > 1e-12) ? (m_l_in / rl_in) : 0.0;
        for (size_t m = 0; m < n_rt; m++) {
            double pi = dmax(P[4 * ncell + m], 0.05);
            double rgi = c->rho_g_in0 * pow(pi / P_BAR, inv_g);
            double mg = (1.0 - c->Y_l_in) * m_in_eff - ((c->n_cav > 0 && cav_qt != NULL) ? port_flux[m] : 0.0);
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
                Px[6 * px_stride_v + off] = rl_in;
                Px[7 * px_stride_v + off] = ul_in;
                Px[8 * px_stride_v + off] = 0.0;
                Px[9 * px_stride_v + off] = 0.0;
                Px[10 * px_stride_v + off] = 0.0; /* incoming liquid at T_l = T_in0 => e_l = 0 */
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
                    Px[6 * px_stride_v + off] = P[6 * ncell + id];
                    Px[7 * px_stride_v + off] = P[7 * ncell + id];
                    Px[8 * px_stride_v + off] = P[8 * ncell + id];
                    Px[9 * px_stride_v + off] = P[9 * ncell + id];
                    Px[10 * px_stride_v + off] = P[10 * ncell + id];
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

    /* 3. Axial MUSCL + Gas HLLC + Liquid Rusanov */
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
                double Fg[6], Fl[5];
                double f_ke_l = 0.0;
                if (f == 0 && set_exact_inlet_flux) {
                    double rgi = Px[0 * px_stride_v + m], ugi = Px[1 * px_stride_v + m], pi = Px[4 * px_stride_v + m];
                    double rli = Px[6 * px_stride_v + m], uli = Px[7 * px_stride_v + m];
                    double Ei = pi * INV_GM1 + 0.5 * rgi * ugi * ugi;
                    Fg[0] = rgi * ugi; Fg[1] = rgi * ugi * ugi + pi; Fg[2] = 0.0; Fg[3] = 0.0; Fg[4] = (Ei + pi) * ugi; Fg[5] = 0.0;
                    Fl[0] = rli * uli; Fl[1] = rli * uli * uli; Fl[2] = 0.0; Fl[3] = 0.0; Fl[4] = 0.0;
                    f_ke_l = 0.5 * rli * uli * uli * uli;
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
                        qL[6] = qR[6]; qL[7] = -qR[7]; qL[8] = qR[8]; qL[9] = qR[9]; qL[10] = qR[10];
                    } else if (mode == 1 && f == nx) {
                        qR[0] = qL[0]; qR[1] = -qL[1]; qR[2] = qL[2]; qR[3] = qL[3]; qR[4] = qL[4]; qR[5] = qL[5];
                        qR[6] = qL[6]; qR[7] = -qL[7]; qR[8] = qL[8]; qR[9] = qL[9]; qR[10] = qL[10];
                    }
                    hllc_6var_gas(
                        dmax(qL[0], 1e-10), qL[1], qL[2], qL[3], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                        dmax(qR[0], 1e-10), qR[1], qR[2], qR[3], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                        Fg
                    );
                    rusanov_5var_liq(
                        dmax(qL[6], 0.0), qL[7], qL[8], qL[9], qL[10],
                        dmax(qR[6], 0.0), qR[7], qR[8], qR[9], qR[10],
                        Fl
                    );
                    if (c->track_open_budget && (f == 0 || f == nx)) {
                        double keL = 0.5 * dmax(qL[6], 0.0) * (qL[7]*qL[7] + qL[8]*qL[8] + qL[9]*qL[9]);
                        double keR = 0.5 * dmax(qR[6], 0.0) * (qR[7]*qR[7] + qR[8]*qR[8] + qR[9]*qR[9]);
                        double s_l = dmax(fabs(qL[7]), fabs(qR[7]));
                        f_ke_l = 0.5 * (keL * qL[7] + keR * qR[7]) - 0.5 * s_l * (keR - keL);
                    }
                }
                double Fq[NVAR];
                Fq[0] = Sx_fj * Fg[0]; Fq[1] = Sx_fj * Fg[1]; Fq[2] = Sx_fj * Fg[2];
                Fq[3] = Sx_fj * rxf_fj * Fg[3]; Fq[4] = Sx_fj * Fg[4]; Fq[5] = Sx_fj * Fg[5];
                Fq[6] = Sx_fj * Fl[0]; Fq[7] = Sx_fj * Fl[1]; Fq[8] = Sx_fj * Fl[2];
                Fq[9] = Sx_fj * rxf_fj * Fl[3]; Fq[10] = Sx_fj * Fl[4];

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
                        fm_net += Fq[0] + Fq[6];
                        fE_net += Fq[4] + Fq[10] + c->Q_c * Fq[5] + H_l_const * Fq[6] + Sx_fj * f_ke_l;
                    } else if (f == nx) {
                        fm_net -= Fq[0] + Fq[6];
                        fE_net -= Fq[4] + Fq[10] + c->Q_c * Fq[5] + H_l_const * Fq[6] + Sx_fj * f_ke_l;
                    }
                }
            }
        }
    }

    /* 4. Build Pe (11, nx, nr+4, nth) and Radial MUSCL + Gas HLLC + Liquid Rusanov */
    const int nr4 = nr + 4;
    const size_t pe_stride_v = (size_t)nx * nr4 * nth;
    const size_t pe_stride_x = (size_t)nr4 * nth;
    const int half_th = nth / 2;
    for (int v = 0; v < NVAR; v++) {
        double sgn = (v == 2 || v == 3 || v == 8 || v == 9) ? -1.0 : 1.0;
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
                    qL[v] = p1 + hde_l * tvd_limit((p1 - p0) * inv_dLl, (p2 - p1) * inv_dRl, lim_id);
                    qR[v] = p2 - hde_r * tvd_limit((p2 - p1) * inv_dLr, (p3 - p2) * inv_dRr, lim_id);
                }
                double vnL = nxe_f * qL[1] + nre_f * qL[2], vt1L = -nre_f * qL[1] + nxe_f * qL[2];
                double vnlL = nxe_f * qL[7] + nre_f * qL[8], vtl1L = -nre_f * qL[7] + nxe_f * qL[8];
                double vnR, vt1R, vnlR, vtl1R;
                if (jf == nr) {
                    vnR = -vnL; vt1R = vt1L;
                    qR[0] = qL[0]; qR[3] = qL[3]; qR[4] = qL[4]; qR[5] = qL[5];
                    vnlR = -vnlL; vtl1R = vtl1L;
                    qR[6] = qL[6]; qR[9] = qL[9]; qR[10] = qL[10];
                } else {
                    vnR = nxe_f * qR[1] + nre_f * qR[2]; vt1R = -nre_f * qR[1] + nxe_f * qR[2];
                    vnlR = nxe_f * qR[7] + nre_f * qR[8]; vtl1R = -nre_f * qR[7] + nxe_f * qR[8];
                }
                double Feg[6], Fel[5];
                hllc_6var_gas(
                    dmax(qL[0], 1e-10), vnL, vt1L, qL[3], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                    dmax(qR[0], 1e-10), vnR, vt1R, qR[3], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                    Feg
                );
                rusanov_5var_liq(
                    dmax(qL[6], 0.0), vnlL, vtl1L, qL[9], qL[10],
                    dmax(qR[6], 0.0), vnlR, vtl1R, qR[9], qR[10],
                    Fel
                );
                if (jf == nr) {
                    Fel[0] = 0.0; Fel[2] = 0.0; Fel[3] = 0.0; Fel[4] = 0.0;
                }
                double Fq[NVAR];
                Fq[0] = Sm_f * Feg[0];
                Fq[1] = Sm_f * (nxe_f * Feg[1] - nre_f * Feg[2]);
                Fq[2] = Sm_f * (nre_f * Feg[1] + nxe_f * Feg[2]);
                Fq[3] = Sm_f * ref_f * Feg[3];
                Fq[4] = Sm_f * Feg[4]; Fq[5] = Sm_f * Feg[5];
                Fq[6] = Sm_f * Fel[0];
                Fq[7] = Sm_f * (nxe_f * Fel[1] - nre_f * Fel[2]);
                Fq[8] = Sm_f * (nre_f * Fel[1] + nxe_f * Fel[2]);
                Fq[9] = Sm_f * ref_f * Fel[3];
                Fq[10] = Sm_f * Fel[4];

                size_t idL = IDX3(i, jf - 1, k, nr, nth);
                for (int v = 0; v < NVAR; v++) res[v * ncell + idL] -= Fq[v];
                if (jf < nr) {
                    size_t idR = IDX3(i, jf, k, nr, nth);
                    for (int v = 0; v < NVAR; v++) res[v * ncell + idR] += Fq[v];
                }
            }
        }
    }

    /* 5. Azimuthal MUSCL + Gas HLLC + Liquid Rusanov (with baffles) + Hoop sources */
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
                    qL[v] = pv[km1] + (zL ? 0.0 : 0.5 * tvd_limit(pv[km1] - pv[km2], pv[k0] - pv[km1], lim_id));
                    qR[v] = pv[k0]  - (zR ? 0.0 : 0.5 * tvd_limit(pv[k0] - pv[km1], pv[kp1] - pv[k0], lim_id));
                }
                int is_baf = (c->has_baffles && c->baffle_th_face[bface_base + kf]);
                size_t idL = base + km1, idR = base + k0;
                if (!is_baf) {
                    double Gtg[6], Gtl[5];
                    hllc_6var_gas(
                        dmax(qL[0], 1e-10), qL[3], qL[1], qL[2], dmax(qL[4], 1e-10), dclip(qL[5], 0.0, 1.0),
                        dmax(qR[0], 1e-10), qR[3], qR[1], qR[2], dmax(qR[4], 1e-10), dclip(qR[5], 0.0, 1.0),
                        Gtg
                    );
                    rusanov_5var_liq(
                        dmax(qL[6], 0.0), qL[9], qL[7], qL[8], qL[10],
                        dmax(qR[6], 0.0), qR[9], qR[7], qR[8], qR[10],
                        Gtl
                    );
                    double g[NVAR];
                    g[0] = S_th_ij * Gtg[0]; g[1] = S_th_ij * Gtg[2]; g[2] = S_th_ij * Gtg[3];
                    g[3] = S_th_ij * r_thf_ij * Gtg[1]; g[4] = S_th_ij * Gtg[4]; g[5] = S_th_ij * Gtg[5];
                    g[6] = S_th_ij * Gtl[0]; g[7] = S_th_ij * Gtl[2]; g[8] = S_th_ij * Gtl[3];
                    g[9] = S_th_ij * r_thf_ij * Gtl[1]; g[10] = S_th_ij * Gtl[4];
                    for (int v = 0; v < NVAR; v++) {
                        res[v * ncell + idL] -= g[v];
                        res[v * ncell + idR] += g[v];
                    }
                } else {
                    double GLg[6], GRg[6], GLl[5], GRl[5];
                    double rLc = dmax(qL[0], 1e-10), pLc = dmax(qL[4], 1e-10), yvLc = dclip(qL[5], 0.0, 1.0);
                    double rRc = dmax(qR[0], 1e-10), pRc = dmax(qR[4], 1e-10), yvRc = dclip(qR[5], 0.0, 1.0);
                    hllc_6var_gas(rLc, qL[3], qL[1], qL[2], pLc, yvLc, rLc, -qL[3], qL[1], qL[2], pLc, yvLc, GLg);
                    hllc_6var_gas(rRc, -qR[3], qR[1], qR[2], pRc, yvRc, rRc, qR[3], qR[1], qR[2], pRc, yvRc, GRg);
                    double rlLc = dmax(qL[6], 0.0), rlRc = dmax(qR[6], 0.0);
                    rusanov_5var_liq(rlLc, qL[9], qL[7], qL[8], qL[10], rlLc, -qL[9], qL[7], qL[8], qL[10], GLl);
                    rusanov_5var_liq(rlRc, -qR[9], qR[7], qR[8], qR[10], rlRc, qR[9], qR[7], qR[8], qR[10], GRl);
                    res[1 * ncell + idL] -= S_th_ij * GLg[2];
                    res[2 * ncell + idL] -= S_th_ij * GLg[3];
                    res[3 * ncell + idL] -= S_th_ij * r_thf_ij * GLg[1];
                    res[1 * ncell + idR] += S_th_ij * GRg[2];
                    res[2 * ncell + idR] += S_th_ij * GRg[3];
                    res[3 * ncell + idR] += S_th_ij * r_thf_ij * GRg[1];
                    res[9 * ncell + idL] -= S_th_ij * r_thf_ij * GLl[1];
                    res[9 * ncell + idR] += S_th_ij * r_thf_ij * GRl[1];
                }
            }
            /* Cylindrical inviscid hoop forces: gas (p + rho_g w_g^2) and pressureless liquid (rho_l w_l^2) */
            for (int k = 0; k < nth; k++) {
                size_t id = base + k;
                double rg = P[0 * ncell + id], wg = P[3 * ncell + id], p = P[4 * ncell + id];
                double rl = P[6 * ncell + id], wl = P[9 * ncell + id];
                res[2 * ncell + id] += (p + rg * wg * wg) * hoop_ij;
                res[8 * ncell + id] += (rl * wl * wl) * hoop_ij;
            }
        }
    }

    /* 6. Viscous Stress, Thermal Conduction & Vapor Fickian Diffusion (Gas Phase Only) */
    double VFx_e_in_out = 0.0;
    if (mu > 0.0) {
        double *du_dr_c = c->du_dr_c, *dv_dr_c = c->dv_dr_c, *dw_dr_c = c->dw_dr_c;
        double *dT_dr_c = c->dT_dr_c, *dyv_dr_c = c->dyv_dr_c;
        double *du_dx_c = c->du_dx_c, *dv_dx_c = c->dv_dx_c, *dw_dx_c = c->dw_dx_c;
        double *dT_dx_c = c->dT_dx_c, *dyv_dx_c = c->dyv_dx_c;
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
            double inv_dxf = 1.0 / dx_f[f];
            double wL = c->wL_xf[f], wR = c->wR_xf[f];
            int iL = (f == 0) ? ((mode == 0) ? (nx - 1) : 0) : (f - 1);
            int iR = (f == nx) ? ((mode == 0) ? 0 : (nx - 1)) : f;
            double wLa = (f == 0 && mode != 0) ? 0.0 : ((f == nx && mode != 0) ? 1.0 : wL);
            double wRa = 1.0 - wLa;
            int zero_tau = (mode == 1 && (f == 0 || f == nx));
            int zero_qj  = (mode != 0 && (f == 0 || f == nx));

            for (int j = 0; j < nr; j++) {
                double Sx_fj = c->Sx[IDX2(f, j, nr)], rxf_fj = c->r_xf[IDX2(f, j, nr)];
                double inv_rxf = 1.0 / rxf_fj;
                double eRp_xf = c->eta_Rp_xf[IDX2(f, j, nr)];
                double rbL = c->r_bar[IDX2(iL, j, nr)], rbR = c->r_bar[IDX2(iR, j, nr)];
                for (int k = 0; k < nth; k++) {
                    size_t idL = IDX3(iL, j, k, nr, nth), idR = IDX3(iR, j, k, nr, nth);
                    size_t m = (size_t)j * nth + k;
                    size_t xL = (size_t)(f + 1) * n_rt + m, xR = (size_t)(f + 2) * n_rt + m;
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

    /* 7. Exact Conserved Non-Isothermal Interphase Coupling: Stokes Drag + Heat Transfer + Heat-Up Vap + Arrhenius */
    const double kv = c->kv, Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn;
    const double ap = c->ap, aT = c->aT, beta_u = c->beta_u, eps_u = c->eps_u;
    const double inv_tau = (c->tau_d > 0.0) ? (1.0 / c->tau_d) : 0.0;
    const double inv_tau_T = (c->tau_T > 0.0 && c_l > 0.0) ? (1.0 / c->tau_T) : 0.0;
    const double inv_cl = (c_l > 0.0) ? (1.0 / c_l) : 0.0;
    const double beta_T = c->beta_T, T_boil = c->T_boil, inv_dT_boil = 1.0 / c->dT_boil;
    const int heatup_gate = c->heatup_gate;
    const double Q_c = c->Q_c, e_l0 = c->e_l0;
    const double inv_Pbar = 1.0 / P_BAR, inv_Tb = 1.0 / T_B;
    const int slip_mode = c->slip_mode;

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
                double rl = P[6 * ncell + id], ul = P[7 * ncell + id], vl = P[8 * ncell + id], wl = P[9 * ncell + id];
                double el = P[10 * ncell + id];
                double Tg = T_c[id];
                double Tl = (c_l > 0.0) ? (T_in0 + el * inv_cl) : T_in0;

                double du = ul - ug, dv = vl - vg, dw = wl - wg;
                double Fx_d = rl * inv_tau * du;
                double Fy_d = rl * inv_tau * dv;
                double Fz_d = rl * inv_tau * dw;

                double slip_reg = 0.0;
                if (beta_u > 0.0 || beta_T > 0.0) {
                    double s2 = (slip_mode == 1) ? (dw * dw) : (du * du + dv * dv + dw * dw);
                    slip_reg = sqrt(s2 + eps_u * eps_u) - eps_u;
                }

                double Q_th = 0.0;
                if (inv_tau_T > 0.0 && rl > 0.0) {
                    double nu_eff = (beta_T > 0.0) ? (1.0 + beta_T * slip_reg) : 1.0;
                    Q_th = rl * c_l * inv_tau_T * (Tg - Tl) * nu_eff;
                }

                double w_vap = 0.0;
                if (kv > 0.0 && rl > 0.0) {
                    double sh_eff = (beta_u > 0.0) ? (1.0 + beta_u * slip_reg) : 1.0;
                    double f_heat = 1.0;
                    if (heatup_gate && c_l > 0.0) {
                        double arg_h = dclip(-(Tl - T_boil) * inv_dT_boil, -40.0, 40.0);
                        f_heat = 1.0 / (1.0 + exp(arg_h));
                    }
                    double pr = p * inv_Pbar, tr = Tg * inv_Tb;
                    double pr_ap = (ap == 1.0) ? pr : pow(pr, ap);
                    double tr_aT = (aT == 0.5) ? sqrt(tr) : pow(tr, aT);
                    w_vap = kv * rl * pr_ap * tr_aT * sh_eff * f_heat;
                }
                double w_rxn = 0.0;
                if (Arxn > 0.0 && yvg > 0.0) {
                    double T_cl = dmax(Tg, 0.05);
                    double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                    w_rxn = Arxn * (rg * yvg) * pow(p * inv_Pbar, n_rxn) * exp(arg);
                }

                double mom_x = Fx_d + w_vap * ul;
                double mom_y = Fy_d + w_vap * vl;
                double mom_z = Fz_d + w_vap * wl;
                double ul2 = ul * ul + vl * vl + wl * wl;
                double drag_work_l = Fx_d * ul + Fy_d * vl + Fz_d * wl;

                res[0 * ncell + id] += V_ij * w_vap;
                res[1 * ncell + id] += V_ij * mom_x;
                res[2 * ncell + id] += V_ij * mom_y;
                res[3 * ncell + id] += V_ij * rb_ij * mom_z;
                res[4 * ncell + id] += V_ij * (Q_c * w_rxn + (e_l0 + el) * w_vap + drag_work_l + 0.5 * w_vap * ul2 - Q_th);
                res[5 * ncell + id] += V_ij * (w_vap - w_rxn);
                res[6 * ncell + id] -= V_ij * w_vap;
                res[7 * ncell + id] -= V_ij * mom_x;
                res[8 * ncell + id] -= V_ij * mom_y;
                res[9 * ncell + id] -= V_ij * rb_ij * mom_z;
                res[10 * ncell + id] += V_ij * (Q_th - w_vap * el);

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

    /* 9. Coupled Feed-Line / Accumulator / Servo-Valve / 1D Waterhammer + Brennen Cavitation ODEs
     *    feed_mode = 0..3: bit-identical Entry 024 6-state network
     *    feed_mode = 4:    distributed 1D waterhammer pipe + Brennen turbopump + movable accumulators
     */
    c->last_u_sat = 0;
    if (dfeed_out != NULL) {
        for (int idx = 0; idx < NFEED; idx++) dfeed_out[idx] = 0.0;
    }
    if (dwh_out != NULL) {
        int nwh = 2 * c->wh_N + 7;
        for (int idx = 0; idx < nwh; idx++) dwh_out[idx] = 0.0;
    }
    if (c->has_feed && c->feed_mode == 4 && wh_state != NULL && dwh_out != NULL) {
        double p_sum = 0.0;
        for (size_t m = 0; m < n_rt; m++) p_sum += p_in_face[m] * c->dA_in[m];
        double p_face = p_sum / c->A_in_tot;
        double dp_rel = (p_face - c->p_face_base) * inv_Pbar;

        double u_act_eff = 0.0;
        if (c->wh_active && feed_state != NULL && dfeed_out != NULL) {
            double u_act_now  = feed_state[3];
            double v_act_now  = feed_state[4];
            double p_filt_now = feed_state[5];
            double dp_dt_est = 0.0;
            if (c->f_tau_df > 0.0) {
                dp_dt_est = (dp_rel - p_filt_now) / c->f_tau_df;
                dfeed_out[5] = dp_dt_est;
            }
            double u_raw = c->f_Kp * dp_rel + c->f_Kd * dp_dt_est;
            int cmd_sat = (c->f_umax > 0.0 && fabs(u_raw) >= c->f_umax) ? 1 : 0;
            double u_cmd = (c->f_umax > 0.0) ? dclip(u_raw, -c->f_umax, c->f_umax) : u_raw;
            if (c->f_wv > 0.0) {
                dfeed_out[3] = v_act_now;
                dfeed_out[4] = (c->f_wv * c->f_wv) * (u_cmd - u_act_now) - 2.0 * c->f_zetav * c->f_wv * v_act_now;
                u_act_eff = u_act_now;
            } else if (c->f_tau_act > 0.0) {
                dfeed_out[3] = (u_cmd - u_act_now) / c->f_tau_act;
                u_act_eff = u_act_now;
            } else {
                u_act_eff = u_cmd;
            }
            int stop_sat = 0;
            if (c->f_hard_stop && c->f_umax > 0.0) {
                if (fabs(u_act_eff) >= c->f_umax) stop_sat = 1;
                u_act_eff = dclip(u_act_eff, -c->f_umax, c->f_umax);
            }
            c->last_u_sat = (cmd_sat || stop_sat) ? 1 : 0;
        }

        const int N = c->wh_N;
        const double dxi = 1.0 / (double)N;
        const double Lp = c->wh_Lp, Rp = c->wh_Rp, Tw = c->wh_Tw;
        const double Cp = (Tw * Tw) / Lp;
        const double C_cell = Cp * dxi, L_cell = Lp * dxi, R_cell = Rp * dxi;
        const double *p_w = wh_state;
        const double *q_w = wh_state + N;
        const double q_s   = wh_state[2 * N + 1];
        const double p_1   = wh_state[2 * N + 2];
        const double dp_a1 = wh_state[2 * N + 3];
        const double q_a1  = wh_state[2 * N + 4];
        const double dp_a2 = wh_state[2 * N + 5];
        const double q_a2  = wh_state[2 * N + 6];

        /* Accumulator 1 */
        double qa1_eff = 0.0;
        if (c->f_Ca > 0.0) {
            double p_tap1 = (c->wh_acc1_loc < 0) ? (c->wh_has_pump ? p_1 : 0.0)
                                                 : p_w[(c->wh_acc1_loc < N) ? c->wh_acc1_loc : (N - 1)];
            if (c->wh_La1 > 0.0) {
                qa1_eff = q_a1;
                dwh_out[2 * N + 3] = q_a1 / c->f_Ca;
                dwh_out[2 * N + 4] = (p_tap1 - dp_a1 - c->f_Ra * q_a1 - c->f_Ra_nl * fabs(q_a1) * q_a1) / c->wh_La1;
            } else {
                double dp_d = p_tap1 - dp_a1;
                if (c->f_Ra_nl > 0.0) {
                    double sgn = (dp_d >= 0.0) ? 1.0 : -1.0;
                    qa1_eff = sgn * (-c->f_Ra + sqrt(c->f_Ra * c->f_Ra + 4.0 * c->f_Ra_nl * fabs(dp_d))) / (2.0 * c->f_Ra_nl);
                } else {
                    qa1_eff = (c->f_Ra > 0.0) ? (dp_d / c->f_Ra) : 0.0;
                }
                dwh_out[2 * N + 3] = qa1_eff / c->f_Ca;
                dwh_out[2 * N + 4] = 0.0;
            }
        }

        /* Accumulator 2 (optional dual-location suppressor) */
        double qa2_eff = 0.0;
        if (c->wh_Ca2 > 0.0) {
            double p_tap2 = (c->wh_acc2_loc < 0) ? (c->wh_has_pump ? p_1 : 0.0)
                                                 : p_w[(c->wh_acc2_loc < N) ? c->wh_acc2_loc : (N - 1)];
            if (c->wh_La2 > 0.0) {
                qa2_eff = q_a2;
                dwh_out[2 * N + 5] = q_a2 / c->wh_Ca2;
                dwh_out[2 * N + 6] = (p_tap2 - dp_a2 - c->wh_Ra2 * q_a2 - c->wh_Ra2_nl * fabs(q_a2) * q_a2) / c->wh_La2;
            } else {
                double dp_d = p_tap2 - dp_a2;
                if (c->wh_Ra2_nl > 0.0) {
                    double sgn = (dp_d >= 0.0) ? 1.0 : -1.0;
                    qa2_eff = sgn * (-c->wh_Ra2 + sqrt(c->wh_Ra2 * c->wh_Ra2 + 4.0 * c->wh_Ra2_nl * fabs(dp_d))) / (2.0 * c->wh_Ra2_nl);
                } else {
                    qa2_eff = (c->wh_Ra2 > 0.0) ? (dp_d / c->wh_Ra2) : 0.0;
                }
                dwh_out[2 * N + 5] = qa2_eff / c->wh_Ca2;
                dwh_out[2 * N + 6] = 0.0;
            }
        }

        /* Upstream Brennen (1978) cavitating turbopump + suction duct */
        double p_up = 0.0;
        if (c->wh_has_pump && c->wh_Cb > 0.0 && c->wh_Ls > 0.0) {
            double dqs = (-p_1 - c->wh_Rs * feed_res_q(q_s, c->f_nl)) / c->wh_Ls;
            double qa_suc = ((c->f_Ca > 0.0 && c->wh_acc1_loc < 0) ? qa1_eff : 0.0)
                          + ((c->wh_Ca2 > 0.0 && c->wh_acc2_loc < 0) ? qa2_eff : 0.0);
            double dp1 = (q_s - q_w[0] - c->wh_Mb * dqs - qa_suc) / c->wh_Cb;
            dwh_out[2 * N + 1] = dqs;
            dwh_out[2 * N + 2] = dp1;
            p_up = (1.0 + c->wh_mp) * p_1;
        }

        /* Pipe face k = 0 (pump discharge) */
        double L0 = c->wh_Lpump + 0.5 * L_cell;
        double R0 = c->wh_Rpump + 0.5 * R_cell;
        dwh_out[N] = (p_up - p_w[0] - R0 * feed_res_q(q_w[0], c->f_nl)) / L0;

        /* Interior pipe faces k = 1 .. N-1 */
        for (int k = 1; k < N; k++) {
            dwh_out[N + k] = (p_w[k - 1] - p_w[k] - R_cell * feed_res_q(q_w[k], c->f_nl)) / L_cell;
        }

        /* Downstream injector face k = N */
        double qN_cur = c->f_check_valve ? dmax(-1.0, q_w[N]) : q_w[N];
        double Ld = 2.0 * c->f_psi_d * c->f_tau_d;
        double Rd = 2.0 * c->f_psi_d;
        double LN = 0.5 * L_cell + Ld;
        double RN = 0.5 * R_cell + Rd;
        double dqN = (p_w[N - 1] + u_act_eff - dp_rel - RN * feed_res_q(qN_cur, c->f_nl)) / LN;
        if (c->f_check_valve && qN_cur <= -1.0 && dqN < 0.0) dqN = 0.0;
        dwh_out[2 * N] = dqN;

        /* Pipe pressure cells i = 0 .. N-1 */
        for (int i = 0; i < N; i++) {
            double q_right = (i == N - 1) ? qN_cur : q_w[i + 1];
            double qa_cell = ((c->f_Ca > 0.0 && c->wh_acc1_loc == i) ? qa1_eff : 0.0)
                           + ((c->wh_Ca2 > 0.0 && c->wh_acc2_loc == i) ? qa2_eff : 0.0);
            dwh_out[i] = (q_w[i] - q_right - qa_cell) / C_cell;
        }
    } else if (c->has_feed && feed_state != NULL && dfeed_out != NULL) {
        double p_sum = 0.0;
        for (size_t m = 0; m < n_rt; m++) p_sum += p_in_face[m] * c->dA_in[m];
        double p_face = p_sum / c->A_in_tot;
        double dp_rel = (p_face - c->p_face_base) * inv_Pbar;

        double m_u_now    = feed_state[0];
        double m_inj_now  = feed_state[1];
        double dp_a_now   = feed_state[2];
        double u_act_now  = feed_state[3];
        double v_act_now  = feed_state[4];
        double p_filt_now = feed_state[5];
        double m_cur = c->f_check_valve ? dmax(0.0, m_inj_now) : m_inj_now;

        if (c->feed_mode == 0) {
            /* Exact Entry 022 single-lump Crocco-Cheng feed (bit-identical) */
            double m_res = feed_res_fn(m_cur, c->M_c, c->f_nl);
            double dm_inj = (-m_res - (c->M_c / (2.0 * c->f_psi)) * dp_rel) / c->f_tau_inj;
            if (c->f_check_valve && m_cur <= 0.0 && dm_inj < 0.0) dm_inj = 0.0;
            dfeed_out[1] = dm_inj;
        } else {
            /* Causal active servo-valve subsystem (active in feed_mode == 2 or 3) */
            double u_act_eff = 0.0;
            if (c->feed_mode == 2 || c->feed_mode == 3) {
                double dp_dt_est = 0.0;
                if (c->f_tau_df > 0.0) {
                    dp_dt_est = (dp_rel - p_filt_now) / c->f_tau_df;
                    dfeed_out[5] = dp_dt_est;
                }
                double u_raw = c->f_Kp * dp_rel + c->f_Kd * dp_dt_est;
                int cmd_sat = (c->f_umax > 0.0 && fabs(u_raw) >= c->f_umax) ? 1 : 0;
                double u_cmd = (c->f_umax > 0.0) ? dclip(u_raw, -c->f_umax, c->f_umax) : u_raw;
                if (c->f_wv > 0.0) {
                    /* 2nd-order electro-hydraulic servo-valve: u'' + 2*zeta*wv*u' + wv^2*u = wv^2*u_cmd */
                    dfeed_out[3] = v_act_now;
                    dfeed_out[4] = (c->f_wv * c->f_wv) * (u_cmd - u_act_now) - 2.0 * c->f_zetav * c->f_wv * v_act_now;
                    u_act_eff = u_act_now;
                } else if (c->f_tau_act > 0.0) {
                    /* Explicit 1st-order actuator lag with dedicated time constant f_tau_act */
                    dfeed_out[3] = (u_cmd - u_act_now) / c->f_tau_act;
                    u_act_eff = u_act_now;
                } else {
                    u_act_eff = u_cmd;
                }
                int stop_sat = 0;
                if (c->f_hard_stop && c->f_umax > 0.0) {
                    if (fabs(u_act_eff) >= c->f_umax) stop_sat = 1;
                    u_act_eff = dclip(u_act_eff, -c->f_umax, c->f_umax);
                }
                c->last_u_sat = (cmd_sat || stop_sat) ? 1 : 0;
            }

            if (c->feed_mode == 2) {
                /* Single-lump feed + active manifold-pressure modulation u_act_eff */
                double m_res = feed_res_fn(m_cur, c->M_c, c->f_nl);
                double dm_inj = (-m_res + (c->M_c / (2.0 * c->f_psi)) * (u_act_eff - dp_rel)) / c->f_tau_inj;
                if (c->f_check_valve && m_cur <= 0.0 && dm_inj < 0.0) dm_inj = 0.0;
                dfeed_out[1] = dm_inj;
            } else {
                /* feed_mode == 1 (passive 2-branch accumulator) or 3 (hybrid) */
                if (c->f_Ca > 0.0) {
                    double qa = (m_u_now - m_cur) / c->M_c;
                    double dp_m = dp_a_now + c->f_Ra * qa + c->f_Ra_nl * fabs(qa) * qa;
                    double res_u = feed_res_fn(m_u_now, c->M_c, c->f_nl);
                    double res_d = feed_res_fn(m_cur, c->M_c, c->f_nl);
                    double dm_u = (-res_u - (c->M_c / (2.0 * c->f_psi_u)) * dp_m) / c->f_tau_u;
                    double dm_inj = (-res_d + (c->M_c / (2.0 * c->f_psi_d)) * (dp_m + u_act_eff - dp_rel)) / c->f_tau_d;
                    if (c->f_check_valve && m_cur <= 0.0 && dm_inj < 0.0) dm_inj = 0.0;
                    dfeed_out[0] = dm_u;
                    dfeed_out[1] = dm_inj;
                    dfeed_out[2] = qa / c->f_Ca;
                } else {
                    /* Exact rigid-tee C_a = 0 reduction: eliminate dp_m algebraically */
                    double psi_tot = c->f_psi_u + c->f_psi_d;
                    double tau_eff = (c->f_psi_u * c->f_tau_u + c->f_psi_d * c->f_tau_d) / psi_tot;
                    double m_res = feed_res_fn(m_cur, c->M_c, c->f_nl);
                    double dm_inj = (-m_res + (c->M_c / (2.0 * psi_tot)) * (u_act_eff - dp_rel)) / tau_eff;
                    if (c->f_check_valve && m_cur <= 0.0 && dm_inj < 0.0) dm_inj = 0.0;
                    dfeed_out[0] = dm_inj;
                    dfeed_out[1] = dm_inj;
                }
            }
        }
    }

    if (c->track_open_budget && b_flux_out != NULL) {
        b_flux_out[0] = fm_net;
        b_flux_out[1] = fE_net + VFx_e_in_out;
    }
}

double wh_max_inv_dt_c(const WhCtx *c, const double *Q, const double *feed_state, const double *wh_state) {
    const int nx = c->nx, nr = c->nr, nth = c->nth;
    const size_t ncell = (size_t)nx * nr * nth;
    const double inv_cfl = 1.0 / c->cfl;
    const double mu = c->mu, nu_fac = dmax(4.0 / 3.0, GAMMA / PR_VAL) * mu / 0.40;
    const double kv = c->kv, Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn, Q_c = c->Q_c;
    const double inv_tau = (c->tau_d > 0.0) ? (1.0 / c->tau_d) : 0.0;
    const double c_l = c->c_l, inv_tau_T = (c->tau_T > 0.0 && c_l > 0.0) ? (1.0 / c->tau_T) : 0.0;
    const double beta_u = c->beta_u, beta_T = c->beta_T;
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
                double rg = dmax(Q[0 * ncell + id] * inv_V, 1e-10);
                double inv_Vrg = inv_V / rg;
                double ug = Q[1 * ncell + id] * inv_Vrg, vg = Q[2 * ncell + id] * inv_Vrg, wg = Q[3 * ncell + id] * inv_Vrg * inv_rb;
                double p  = dmax(GM1 * (Q[4 * ncell + id] * inv_V - 0.5 * rg * (ug * ug + vg * vg + wg * wg)), 1e-10);
                double yvg = dclip(Q[5 * ncell + id] * inv_Vrg, 0.0, 1.0);
                double rl = dmax(Q[6 * ncell + id] * inv_V, 0.0);
                double inv_rlm = 1.0 / (rl + EPS_LM);
                double ul = (Q[7 * ncell + id] * inv_V + EPS_LM * ug) * inv_rlm;
                double vl = (Q[8 * ncell + id] * inv_V + EPS_LM * vg) * inv_rlm;
                double wl = (Q[9 * ncell + id] * inv_V * inv_rb + EPS_LM * wg) * inv_rlm;
                double Tg = p / rg, cg = sqrt(GAMMA * Tg);
                double inv_dt = ((dmax(fabs(ug) + cg, fabs(ul))) * inv_dx
                               + (dmax(fabs(vg) + cg, fabs(vl))) * inv_dr
                               + (dmax(fabs(wg) + cg, fabs(wl))) * inv_rdt) * inv_cfl;
                if (mu > 0.0) inv_dt += (nu_fac / rg) * diff_geom;
                /* Drag stiffness: eigenvalue = -(1 + rl/rg) / tau_d */
                if (inv_tau > 0.0) inv_dt += ((1.0 + rl / rg) * inv_tau) / 0.35;
                /* Thermal relaxation stiffness: eigenvalue = -(1 + (rl*c_l)/(rg*c_v)) / tau_T */
                if (inv_tau_T > 0.0) {
                    double nu_fac_T = 1.0;
                    if (beta_T > 0.0) {
                        double du = ul - ug, dv = vl - vg, dw = wl - wg;
                        nu_fac_T = 1.0 + beta_T * sqrt(du * du + dv * dv + dw * dw);
                    }
                    inv_dt += ((1.0 + (rl * c_l) / (rg * CV_VAL)) * inv_tau_T * nu_fac_T) / 0.35;
                }
                if (kv > 0.0 || Arxn > 0.0) {
                    double sh_stiff = 1.0;
                    if (beta_u > 0.0 && kv > 0.0) {
                        double du = ul - ug, dv = vl - vg, dw = wl - wg;
                        sh_stiff = 1.0 + beta_u * sqrt(du * du + dv * dv + dw * dw);
                    }
                    double T_cl = dmax(Tg, 0.05);
                    double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                    double k_ch = kv * sh_stiff + Arxn * pow(p * inv_Pbar, n_rxn) * exp(arg) * (
                        1.0 + theta_a * (T_B / T_cl) * (Q_c * GM1 / T_cl) * yvg
                    );
                    inv_dt += k_ch / 0.28;
                }
                if (inv_dt > max_inv) max_inv = inv_dt;
            }
        }
    }
    /* Feed-network, active servo-valve & 1D waterhammer/Brennen RK2 stiffness guard */
    if (c->has_feed && c->feed_mode == 4) {
        double inv_f = 0.0;
        const int N = c->wh_N;
        const double dxi = 1.0 / (double)N;
        const double Lp = c->wh_Lp, Rp = c->wh_Rp, Tw = c->wh_Tw;
        const double Cp = (Tw * Tw) / Lp;
        const double C_cell = Cp * dxi, L_cell = Lp * dxi, R_cell = Rp * dxi;
        double q_max_fac = 1.0;
        if (wh_state != NULL && c->f_nl) {
            for (int k = 0; k <= N; k++) {
                double f = fabs(1.0 + wh_state[N + k]);
                if (f > q_max_fac) q_max_fac = f;
            }
            if (c->wh_has_pump) {
                double fs = fabs(1.0 + wh_state[2 * N + 1]);
                if (fs > q_max_fac) q_max_fac = fs;
            }
        }
        /* Pipe acoustic wave CFL + friction */
        double w_pipe = 2.0 * (double)N / dmax(Tw, 1e-12);
        double k_fric = (Rp / Lp) * q_max_fac;
        inv_f = dmax(inv_f, (w_pipe + k_fric) / 0.35);

        /* Boundary faces (pump discharge & injector) */
        double L0 = c->wh_Lpump + 0.5 * L_cell, R0 = c->wh_Rpump + 0.5 * R_cell;
        double Ld = 2.0 * c->f_psi_d * c->f_tau_d, Rd = 2.0 * c->f_psi_d;
        double LN = 0.5 * L_cell + Ld, RN = 0.5 * R_cell + Rd;
        inv_f = dmax(inv_f, (R0 * q_max_fac / L0 + sqrt(1.0 / (L0 * C_cell))) / 0.35);
        inv_f = dmax(inv_f, (RN * q_max_fac / LN + sqrt(1.0 / (LN * C_cell))) / 0.35);

        /* Brennen cavitating turbopump */
        if (c->wh_has_pump && c->wh_Cb > 0.0 && c->wh_Ls > 0.0) {
            double w_cav = sqrt(1.0 / (c->wh_Ls * c->wh_Cb) + fabs(1.0 + c->wh_mp) / (L0 * c->wh_Cb));
            double k_cav = (c->wh_Rs * q_max_fac) / c->wh_Ls + fabs(c->wh_Mb) / (c->wh_Ls * c->wh_Cb);
            inv_f = dmax(inv_f, (w_cav + k_cav) / 0.35);
        }

        /* Accumulator 1 & 2 */
        if (c->f_Ca > 0.0) {
            double C_tap = (c->wh_acc1_loc < 0 && c->wh_has_pump && c->wh_Cb > 0.0) ? c->wh_Cb : C_cell;
            double qa1_abs = (wh_state != NULL) ? fabs(wh_state[2 * N + 4]) : 0.0;
            double ra1_eff = c->f_Ra + 2.0 * c->f_Ra_nl * qa1_abs;
            if (c->wh_La1 > 0.0) {
                double w_a1 = sqrt((1.0 / c->f_Ca + 1.0 / C_tap) / c->wh_La1);
                inv_f = dmax(inv_f, (ra1_eff / c->wh_La1 + 2.0 * w_a1) / 0.35);
            } else if (c->f_Ra > 0.0) {
                inv_f = dmax(inv_f, ((1.0 / c->f_Ca + 1.0 / C_tap) / c->f_Ra) / 0.35);
            }
        }
        if (c->wh_Ca2 > 0.0) {
            double C_tap = (c->wh_acc2_loc < 0 && c->wh_has_pump && c->wh_Cb > 0.0) ? c->wh_Cb : C_cell;
            double qa2_abs = (wh_state != NULL) ? fabs(wh_state[2 * N + 6]) : 0.0;
            double ra2_eff = c->wh_Ra2 + 2.0 * c->wh_Ra2_nl * qa2_abs;
            if (c->wh_La2 > 0.0) {
                double w_a2 = sqrt((1.0 / c->wh_Ca2 + 1.0 / C_tap) / c->wh_La2);
                inv_f = dmax(inv_f, (ra2_eff / c->wh_La2 + 2.0 * w_a2) / 0.35);
            } else if (c->wh_Ra2 > 0.0) {
                inv_f = dmax(inv_f, ((1.0 / c->wh_Ca2 + 1.0 / C_tap) / c->wh_Ra2) / 0.35);
            }
        }
        if (c->wh_active) {
            double kv_act = (c->f_wv > 0.0) ? (2.0 * c->f_wv * dmax(1.0, c->f_zetav))
                                            : ((c->f_tau_act > 0.0) ? (1.0 / c->f_tau_act) : 0.0);
            double kf_df = (c->f_tau_df > 0.0) ? (1.0 / c->f_tau_df) : 0.0;
            inv_f = dmax(inv_f, (kv_act + kf_df) / 0.35);
        }
        if (inv_f > max_inv) max_inv = inv_f;
    } else if (c->has_feed && c->feed_mode > 0) {
        double inv_f = 0.0;
        if ((c->feed_mode == 1 || c->feed_mode == 3) && c->f_Ca > 0.0) {
            double su = 1.0, sd = 1.0, qa_abs = 0.0;
            if (feed_state != NULL && c->M_c > 0.0) {
                double m_cur = c->f_check_valve ? dmax(0.0, feed_state[1]) : feed_state[1];
                if (c->f_nl) {
                    su = dmax(1.0, fabs(feed_state[0]) / c->M_c);
                    sd = dmax(1.0, fabs(m_cur) / c->M_c);
                }
                qa_abs = fabs(feed_state[0] - m_cur) / c->M_c;
            }
            double ra_eff = c->f_Ra + 2.0 * c->f_Ra_nl * qa_abs;
            double ku = (su + ra_eff / (2.0 * c->f_psi_u)) / c->f_tau_u;
            double kd = (sd + ra_eff / (2.0 * c->f_psi_d)) / c->f_tau_d;
            double wa = sqrt((1.0 / (2.0 * c->f_psi_u * c->f_tau_u) + 1.0 / (2.0 * c->f_psi_d * c->f_tau_d)) / c->f_Ca);
            inv_f = dmax(inv_f, (ku + kd + 2.0 * wa) / 0.35);
        }
        if (c->feed_mode == 2 || c->feed_mode == 3) {
            double kv_act = (c->f_wv > 0.0) ? (2.0 * c->f_wv * dmax(1.0, c->f_zetav))
                                            : ((c->f_tau_act > 0.0) ? (1.0 / c->f_tau_act) : 0.0);
            double kf_df = (c->f_tau_df > 0.0) ? (1.0 / c->f_tau_df) : 0.0;
            inv_f = dmax(inv_f, (kv_act + kf_df) / 0.35);
        }
        if (inv_f > max_inv) max_inv = inv_f;
    }
    return max_inv;
}

int wh_advance_rk2_block_c(
    WhCtx *c,
    double *Q,
    double *cav_Pc,
    double *cav_qt,
    double *feed_state_io,
    double *wh_state_io,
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
    double *dt_sum_io,
    double *feed_diag_io
) {
    const size_t ncell = (size_t)c->nx * c->nr * c->nth;
    const size_t n11 = NVAR * ncell;
    const size_t n_rt = (size_t)c->nr * c->nth;
    const int nc = c->n_cav;
    const int nwh = 2 * c->wh_N + 7;
    const double H_l_const = c->Q_c - c->L_vap + CP_VAL * c->T_in0;
    int steps_done = 0;

    for (int s = 0; s < n_sub; s++) {
        double t = *t_io;
        if (t >= t_end - 1e-12) break;
        double dt_cfl = 1.0 / wh_max_inv_dt_c(c, Q, feed_state_io, wh_state_io);
        double dt;
        if (fixed_dt > 0.0) {
            if (fixed_dt > dt_cfl) c->cfl_hits++;
            dt = dmin(fixed_dt, t_end - t);
        } else {
            dt = dmin(dt_cfl, t_end - t);
        }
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

        double df1[NFEED] = {0.0}, df2[NFEED] = {0.0}, fs1[NFEED] = {0.0};
        double bf1[2] = {0.0, 0.0}, bf2[2] = {0.0, 0.0};
        c->last_u_sat = 0;
        wh_compute_rhs_c(
            c, Q, cav_Pc, cav_qt, feed_state_io, wh_state_io, q_noise,
            c->k1, c->dPc1, c->dqt1, df1, (wh_state_io != NULL) ? c->dwh1 : NULL,
            c->track_open_budget ? bf1 : NULL
        );
        int sat1 = c->last_u_sat;
        for (size_t u = 0; u < n11; u++) c->Q1[u] = Q[u] + dt * c->k1[u];
        if (feed_state_io != NULL) {
            for (int idx = 0; idx < NFEED; idx++) fs1[idx] = feed_state_io[idx] + dt * df1[idx];
        }
        if (wh_state_io != NULL) {
            for (int idx = 0; idx < nwh; idx++) c->wh1[idx] = wh_state_io[idx] + dt * c->dwh1[idx];
        }
        if (nc > 0 && cav_Pc != NULL && cav_qt != NULL) {
            for (int ic = 0; ic < nc; ic++) {
                c->Pc1[ic] = cav_Pc[ic] + dt * c->dPc1[ic];
                c->qt1[ic] = cav_qt[ic] + dt * c->dqt1[ic];
            }
        }

        wh_compute_rhs_c(
            c, c->Q1, c->Pc1, c->qt1,
            (feed_state_io != NULL) ? fs1 : NULL,
            (wh_state_io != NULL) ? c->wh1 : NULL,
            q_noise, c->k2, c->dPc2, c->dqt2, df2,
            (wh_state_io != NULL) ? c->dwh2 : NULL,
            c->track_open_budget ? bf2 : NULL
        );
        for (size_t u = 0; u < n11; u++) Q[u] = 0.5 * (Q[u] + c->Q1[u] + dt * c->k2[u]);
        if (feed_state_io != NULL) {
            for (int idx = 0; idx < NFEED; idx++) feed_state_io[idx] = 0.5 * (feed_state_io[idx] + fs1[idx] + dt * df2[idx]);
        }
        if (wh_state_io != NULL) {
            for (int idx = 0; idx < nwh; idx++) wh_state_io[idx] = 0.5 * (wh_state_io[idx] + c->wh1[idx] + dt * c->dwh2[idx]);
        }
        if (feed_diag_io != NULL) {
            if (c->feed_mode == 4 && wh_state_io != NULL) {
                const int N = c->wh_N;
                double u_state = (feed_state_io != NULL) ? feed_state_io[3] : 0.0;
                double u_eff = (c->f_hard_stop && c->f_umax > 0.0) ? dclip(u_state, -c->f_umax, c->f_umax) : u_state;
                double ua = fabs(u_state);
                double da = dmax(fabs(wh_state_io[2 * N + 3]), fabs(wh_state_io[2 * N + 5]));
                if (ua > feed_diag_io[0]) feed_diag_io[0] = ua;
                if (da > feed_diag_io[1]) feed_diag_io[1] = da;
                feed_diag_io[2] += u_eff * u_eff * dt;
                if (sat1 || c->last_u_sat) feed_diag_io[3] += dt;
                double qN = wh_state_io[2 * N];
                if (c->f_check_valve && (1.0 + qN) <= 1e-12) feed_diag_io[4] += dt;
                double m_rat = 1.0 + qN;
                if (m_rat > feed_diag_io[5]) feed_diag_io[5] = m_rat;
                double pw_max = 0.0;
                for (int i = 0; i < N; i++) {
                    double ap = fabs(wh_state_io[i]);
                    if (ap > pw_max) pw_max = ap;
                }
                if (pw_max > feed_diag_io[6]) feed_diag_io[6] = pw_max;
                double p1_abs = fabs(wh_state_io[2 * N + 2]);
                if (p1_abs > feed_diag_io[7]) feed_diag_io[7] = p1_abs;
            } else if (feed_state_io != NULL) {
                double u_state = feed_state_io[3];
                double u_eff = (c->f_hard_stop && c->f_umax > 0.0) ? dclip(u_state, -c->f_umax, c->f_umax) : u_state;
                double ua = fabs(u_state);
                double da = fabs(feed_state_io[2]);
                if (ua > feed_diag_io[0]) feed_diag_io[0] = ua;
                if (da > feed_diag_io[1]) feed_diag_io[1] = da;
                feed_diag_io[2] += u_eff * u_eff * dt;
                if (sat1 || c->last_u_sat) feed_diag_io[3] += dt;
                if (c->f_check_valve && feed_state_io[1] <= 1e-12) feed_diag_io[4] += dt;
                double m_rat = (c->M_c > 0.0) ? (feed_state_io[1] / c->M_c) : 0.0;
                if (m_rat > feed_diag_io[5]) feed_diag_io[5] = m_rat;
            }
        }
        if (nc > 0 && cav_Pc != NULL && cav_qt != NULL) {
            for (int ic = 0; ic < nc; ic++) {
                cav_Pc[ic] += 0.5 * dt * (c->dPc1[ic] + c->dPc2[ic]);
                cav_qt[ic] += 0.5 * dt * (c->dqt1[ic] + c->dqt2[ic]);
            }
        }
        if (c->track_open_budget && cum_open_flux_io != NULL) {
            cum_open_flux_io[0] += 0.5 * dt * (bf1[0] + bf2[0]);
            cum_open_flux_io[1] += 0.5 * dt * (bf1[1] + bf2[1]);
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
                        double q10 = Q[10 * ncell + id];
                        double rl = dmax(q6 * inv_V, 0.0);
                        double ul = (rl > 1e-12) ? (q7 * inv_V / rl) : 0.0;
                        double vl = (rl > 1e-12) ? (q8 * inv_V / rl) : 0.0;
                        double wl = (rl > 1e-12) ? (q9 * inv_V * inv_rb / rl) : 0.0;
                        m_tot += q0 + q6;
                        L_tot += q3 + q9;
                        E_tot += q4 + q10 + 0.5 * V_ij * rl * (ul * ul + vl * vl + wl * wl) + c->Q_c * q5 + H_l_const * q6;
                        double rv = q5 * inv_V;
                        if (rl < msp) msp = rl;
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

/* Fast local-time-stepping axisymmetric relaxer directly in C (uses nth=1 on WhCtx!) */
double wh_relax_axi_block_c(
    WhCtx *c,
    double *Q,
    int n_iters,
    double cfl_adv,
    double cfl_diff,
    double cfl_ch
) {
    const int nx = c->nx, nr = c->nr;
    const size_t ncell = (size_t)nx * nr;
    const double mu = c->mu, nu_fac = dmax(4.0 / 3.0, GAMMA / PR_VAL) * mu / cfl_diff;
    const double kv = c->kv, Arxn = c->Arxn, theta_a = c->theta_a, n_rxn = c->n_rxn, Q_c = c->Q_c;
    const double inv_tau = (c->tau_d > 0.0) ? (1.0 / c->tau_d) : 0.0;
    const double c_l = c->c_l, inv_tau_T = (c->tau_T > 0.0 && c_l > 0.0) ? (1.0 / c->tau_T) : 0.0;
    const double beta_u = c->beta_u, beta_T = c->beta_T;
    const double inv_Pbar = 1.0 / P_BAR;
    double *dt_loc = (double *)malloc(ncell * sizeof(double));
    double last_rhs = 1.0;

    for (int it = 0; it < n_iters; it++) {
        for (int i = 0; i < nx; i++) {
            double inv_dx = 1.0 / c->dx_c[i], inv_dx2 = inv_dx * inv_dx, Rm_i = c->Rm[i];
            for (int j = 0; j < nr; j++) {
                size_t id = IDX2(i, j, nr);
                double inv_V = 1.0 / c->V[id];
                double inv_dr = 1.0 / (c->deta_c[j] * Rm_i);
                double rg = dmax(Q[0 * ncell + id] * inv_V, 1e-10);
                double inv_Vrg = inv_V / rg;
                double ug = Q[1 * ncell + id] * inv_Vrg, vg = Q[2 * ncell + id] * inv_Vrg;
                double p  = dmax(GM1 * (Q[4 * ncell + id] * inv_V - 0.5 * rg * (ug * ug + vg * vg)), 1e-10);
                double yvg = dclip(Q[5 * ncell + id] * inv_Vrg, 0.0, 1.0);
                double rl = dmax(Q[6 * ncell + id] * inv_V, 0.0);
                double inv_rlm = 1.0 / (rl + EPS_LM);
                double ul = (Q[7 * ncell + id] * inv_V + EPS_LM * ug) * inv_rlm;
                double vl = (Q[8 * ncell + id] * inv_V + EPS_LM * vg) * inv_rlm;
                double Tg = p / rg, cg = sqrt(GAMMA * Tg);
                double inv_dt = (dmax(fabs(ug) + cg, fabs(ul)) * inv_dx + dmax(fabs(vg) + cg, fabs(vl)) * inv_dr) / cfl_adv;
                if (mu > 0.0) inv_dt += (nu_fac / rg) * (inv_dx2 + inv_dr * inv_dr);
                if (inv_tau > 0.0) inv_dt += ((1.0 + rl / rg) * inv_tau) / 0.35;
                if (inv_tau_T > 0.0) {
                    double nu_fac_T = 1.0;
                    if (beta_T > 0.0) {
                        double du = ul - ug, dv = vl - vg;
                        nu_fac_T = 1.0 + beta_T * sqrt(du * du + dv * dv);
                    }
                    inv_dt += ((1.0 + (rl * c_l) / (rg * CV_VAL)) * inv_tau_T * nu_fac_T) / 0.35;
                }
                if (kv > 0.0 || Arxn > 0.0) {
                    double sh_stiff = 1.0;
                    if (beta_u > 0.0 && kv > 0.0) {
                        double du = ul - ug, dv = vl - vg;
                        sh_stiff = 1.0 + beta_u * sqrt(du * du + dv * dv);
                    }
                    double T_cl = dmax(Tg, 0.05);
                    double arg = dclip(-theta_a * (T_B / T_cl - 1.0), -40.0, 12.0);
                    double k_ch = kv * sh_stiff + Arxn * pow(p * inv_Pbar, n_rxn) * exp(arg) * (
                        1.0 + theta_a * (T_B / T_cl) * (Q_c * GM1 / T_cl) * yvg
                    );
                    inv_dt += k_ch / cfl_ch;
                }
                dt_loc[id] = 1.0 / inv_dt;
            }
        }
        double fs_eq[NFEED] = {c->M_c, c->M_c, 0.0, 0.0, 0.0, 0.0};
        double df1[NFEED] = {0.0}, df2[NFEED] = {0.0};
        wh_compute_rhs_c(c, Q, NULL, NULL, fs_eq, NULL, NULL, c->k1, NULL, NULL, df1, NULL, NULL);
        for (int v = 0; v < NVAR; v++) {
            for (size_t id = 0; id < ncell; id++) c->Q1[v * ncell + id] = Q[v * ncell + id] + dt_loc[id] * c->k1[v * ncell + id];
        }
        wh_compute_rhs_c(c, c->Q1, NULL, NULL, fs_eq, NULL, NULL, c->k2, NULL, NULL, df2, NULL, NULL);
        for (int v = 0; v < NVAR; v++) {
            for (size_t id = 0; id < ncell; id++) Q[v * ncell + id] = 0.5 * (Q[v * ncell + id] + c->Q1[v * ncell + id] + dt_loc[id] * c->k2[v * ncell + id]);
        }
        if (it == n_iters - 1) {
            last_rhs = 0.0;
            for (int v = 0; v < NVAR; v++) {
                if (v == 3 || v == 9) continue;
                for (size_t id = 0; id < ncell; id++) {
                    double r = fabs(c->k1[v * ncell + id] / c->V[id]);
                    if (r > last_rhs) last_rhs = r;
                }
            }
        }
    }
    free(dt_loc);
    return last_rhs;
}
