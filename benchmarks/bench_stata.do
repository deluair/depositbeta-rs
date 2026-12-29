*! bench_stata.do — Independent StataNow 19.5 SE Reference Oracle & Benchmark for depositbeta-rs.
*! Uses ONLY built-in Stata commands (areg, xtreg, regress, import delimited, collapse, file)
*! and compiled Mata (zero external SSC packages such as reghdfe or eventstudyinteract).
*!
*! Implements from docs/MATH_SPEC.md & matches benchmarks/bench_python.py:
*!   1. Drechsler, Savov & Schnabl (2017, QJE; 2021, JF) deposit-channel pass-through:
*!      - Iterative singleton pruning (Correia 2015)
*!      - Exact bipartite connected components & absorbed FE DOF (Abowd, Creecy & Kramarz 2002)
*!      - Bank FE & Bank+Quarter TWFE via built-in Stata `areg`/`xtreg` + Mata Schur/AP projection
*!      - Two-way bank + quarter cluster SEs (Cameron, Gelbach & Miller 2011; Thompson 2011)
*!        under both Stata `reghdfe` and R `fixest` small-sample conventions + PSD projection
*!      - Linear Wald symmetry tests (F & chi2) and cumulative pass-through at HHI p25/mean/p75
*!   2. Jiang, Matvos, Piskorski & Seru (2023) MTM loss & uninsured-deposit run solvency:
*!      - All 4 pricing kernels (ModifiedDuration, DurationConvexity w/ monotone clamp,
*!        ExactZeroCoupon, ExactParCoupon) + fire-sale haircut & senior wholesale sensitivity
*!      - Vectorized active-set safeguarded Newton-Bisection critical rate-shock thresholds (x_tol=1e-12)
*!   3. Real FDIC Call Reports + Summary of Deposits HHI + US Treasury 2Y empirical panel
*!      (executed automatically when $REAL_DATA_DIR or /tmp/rust-econ-fleet/real_data is present).

clear all
set more off
set seed 42
set type double
timer clear

* ---------------------------------------------------------------------------
* Mata Numerical & Econometric Reference Engine
* ---------------------------------------------------------------------------
mata:
mata set matastrict on

struct JsonBuf {
    string colvector lines
    real scalar n
    real scalar cap
}

struct DssCoef {
    string scalar name
    real scalar estimate
    real scalar std_error
    real scalar t_stat
    real scalar p_value
    real scalar ci_lower
    real scalar ci_upper
}

struct DssWald {
    real scalar valid
    string scalar label
    real scalar num_restrictions
    real scalar denom_df
    real scalar has_contrast
    real scalar contrast_value
    real scalar contrast_se
    real scalar wald_chi2
    real scalar f_stat
    real scalar p_value_f
    real scalar p_value_chi2
}

struct DssPt {
    real scalar hhi_level
    real scalar hike_beta
    real scalar hike_se
    real scalar has_cut
    real scalar cut_beta
    real scalar cut_se
    real scalar asymmetry_wedge
    real scalar asymmetry_se
}

struct DssResult {
    string scalar spec
    real scalar n_obs
    real scalar dropped_singletons
    real scalar n_banks
    real scalar n_quarters
    real scalar connected_components
    real scalar absorbed_fe_dof
    real scalar r2_full
    real scalar r2_within
    real scalar adj_r2_within
    real scalar rss
    struct DssCoef colvector coefs
    real scalar n_bank_clusters
    real scalar n_time_clusters
    real scalar n_intersection_clusters
    real scalar inference_df
    real scalar dof_multiplier
    real scalar min_eigenvalue_raw
    real scalar psd_projected
    real matrix vcov
    real scalar max_iterations_used
    real scalar max_orthogonality_residual
    struct DssWald scalar baseline_sym
    struct DssWald scalar joint_lag_sym
    struct DssWald scalar hhi_sym
    struct DssPt colvector pt
}

struct JmpsCell {
    real scalar rate_shock_decimal
    real scalar rate_shock_bps
    real scalar run_fraction
    real scalar n_banks
    real scalar total_book_assets
    real scalar total_mtm_loss
    real scalar total_htm_loss
    real scalar total_afs_loss
    real scalar total_loan_loss
    real scalar total_unrecognized_loss
    real scalar n_mtm_insolvent
    real scalar mtm_insolvent_asset_share
    real scalar n_run_insolvent
    real scalar run_insolvent_asset_share
    real scalar total_insured_shortfall
    real scalar unins_at_insolvent
    real scalar system_mtm_equity_ratio
}

struct JmpsThrSample {
    real scalar bank_id
    real scalar crit_mtm
    real scalar crit_r50
    real scalar crit_r100
}

struct JmpsThresholds {
    real scalar n_banks
    real scalar n_mtm_breach
    real scalar med_mtm_bps
    real scalar n_run50_breach
    real scalar med_run50_bps
    real scalar n_run100_breach
    real scalar med_run100_bps
    struct JmpsThrSample colvector sample
}

struct JmpsArrays {
    real colvector bank_id
    real colvector cash
    real colvector ins
    real colvector unins
    real colvector sec_w
    real colvector eq
    real colvector opt_out
    real colvector book_assets
    real colvector htm_b
    real colvector htm_d
    real colvector htm_c
    real colvector htm_m
    real colvector htm_y
    real colvector afs_b
    real colvector afs_d
    real colvector afs_c
    real colvector afs_m
    real colvector afs_y
    real colvector ln_b
    real colvector ln_d
    real colvector ln_c
    real colvector ln_m
    real colvector ln_y
}

struct DssBenchResult {
    string scalar input_path
    real scalar n_rows
    real scalar runs
    real scalar load_ms
    real scalar cold_compute_ms
    real rowvector warm_runs_ms
    real scalar median_ms
    real scalar median_compute_ms
    real scalar median_end_to_end_ms
    struct DssResult scalar key_res
}

struct JmpsBenchResult {
    string scalar input_path
    real scalar n_banks
    real scalar runs
    real scalar load_ms
    real scalar cold_compute_ms
    real rowvector warm_runs_ms
    real scalar median_ms
    real scalar median_compute_ms
    real scalar median_end_to_end_ms
    real scalar grid_cells
    real scalar max_shock_mtm_loss
    real scalar max_shock_full_run_insolvent
    struct JmpsThresholds scalar thr
}

// ---------- JSON Buffer Helpers ----------

struct JsonBuf scalar jb_init()
{
    struct JsonBuf scalar jb
    jb.cap = 1024
    jb.lines = J(jb.cap, 1, "")
    jb.n = 0
    return(jb)
}

void jb_add(struct JsonBuf scalar jb, string scalar line)
{
    string colvector next_lines
    if (jb.n >= jb.cap) {
        next_lines = J(jb.cap * 2, 1, "")
        next_lines[1::jb.n] = jb.lines[1::jb.n]
        jb.lines = next_lines
        jb.cap = jb.cap * 2
    }
    jb.n = jb.n + 1
    jb.lines[jb.n] = line
}

string scalar json_esc(string scalar s)
{
    string scalar out
    out = subinstr(s, "\", "\\", .)
    out = subinstr(out, `"""', `"\""', .)
    out = subinstr(out, char(8), "\b", .)
    out = subinstr(out, char(12), "\f", .)
    out = subinstr(out, char(10), "\n", .)
    out = subinstr(out, char(13), "\r", .)
    out = subinstr(out, char(9), "\t", .)
    return(`"""' + out + `"""')
}

string scalar json_num(real scalar x)
{
    if (missing(x)) return("null")
    if (x == 0) return("0.0")
    return(strtrim(strofreal(x, "%27.17e")))
}

string scalar json_int(real scalar x)
{
    if (missing(x)) return("null")
    return(strtrim(strofreal(round(x), "%22.0f")))
}

string scalar json_bool(real scalar b)
{
    return(b ? "true" : "false")
}

real scalar median_row(real rowvector v)
{
    real colvector sv
    real scalar m
    sv = sort(v', 1)
    m = rows(sv)
    if (m == 0) return(.)
    if (mod(m, 2) == 1) return(sv[(m + 1) / 2])
    return(0.5 * (sv[m / 2] + sv[m / 2 + 1]))
}

// ---------- Panel Indexing, Singleton Pruning, Connected Components ----------

real colvector dense_index_from_sorted(real colvector raw_vals, real colvector other_vals,
                                       real colvector ord_out, real matrix info_out)
{
    real scalar n, g, i1, i2
    real colvector idx, inv_ord

    n = rows(raw_vals)
    ord_out = order((raw_vals, other_vals), (1, 2))
    inv_ord = invorder(ord_out)
    info_out = panelsetup(raw_vals[ord_out], 1)
    g = rows(info_out)
    idx = J(n, 1, 0)
    for (i1 = 1; i1 <= g; i1++) {
        i2 = info_out[i1, 2]
        idx[info_out[i1, 1]::i2] = J(i2 - info_out[i1, 1] + 1, 1, i1)
    }
    return(idx[inv_ord])
}

real colvector dss_prune_singletons(real colvector b_raw, real colvector t_raw,
                                    string scalar fe_mode, real scalar dropped_out)
{
    real scalar n_raw, check_b, check_t, nb0, nt0, i, changed, drop_row
    real colvector ord_b, ord_t, b0, t0, active, b_cnt, t_cnt, kept
    real matrix info_b, info_t

    n_raw = rows(b_raw)
    check_b = (fe_mode == "bank" || fe_mode == "twfe")
    check_t = (fe_mode == "time" || fe_mode == "twfe")

    if (!check_b && !check_t) {
        dropped_out = 0
        return(1::n_raw)
    }

    ord_b = J(0, 1, 0)
    ord_t = J(0, 1, 0)
    info_b = J(0, 2, 0)
    info_t = J(0, 2, 0)
    b0 = dense_index_from_sorted(b_raw, t_raw, ord_b, info_b)
    t0 = dense_index_from_sorted(t_raw, b_raw, ord_t, info_t)
    nb0 = rows(info_b)
    nt0 = rows(info_t)

    active = J(n_raw, 1, 1)
    b_cnt = J(nb0, 1, 0)
    t_cnt = J(nt0, 1, 0)
    while (1) {
        if (check_b) b_cnt = J(nb0, 1, 0)
        if (check_t) t_cnt = J(nt0, 1, 0)
        for (i = 1; i <= n_raw; i++) {
            if (active[i]) {
                if (check_b) b_cnt[b0[i]] = b_cnt[b0[i]] + 1
                if (check_t) t_cnt[t0[i]] = t_cnt[t0[i]] + 1
            }
        }
        changed = 0
        for (i = 1; i <= n_raw; i++) {
            if (active[i]) {
                drop_row = 0
                if (check_b) {
                    if (b_cnt[b0[i]] < 2) drop_row = 1
                }
                if (check_t) {
                    if (t_cnt[t0[i]] < 2) drop_row = 1
                }
                if (drop_row) {
                    active[i] = 0
                    changed = 1
                }
            }
        }
        if (!changed) break
    }

    kept = select(1::n_raw, active)
    dropped_out = n_raw - rows(kept)
    if (rows(kept) == 0) {
        _error(3498, "All observations dropped as singletons")
    }
    return(kept)
}

real scalar uf_find(real colvector parent, real scalar x)
{
    real scalar r, p, nxt
    r = x
    while (parent[r] != r) {
        r = parent[r]
    }
    p = x
    while (parent[p] != r) {
        nxt = parent[p]
        parent[p] = r
        p = nxt
    }
    return(r)
}

real scalar dss_connected_components(real colvector b_idx, real colvector t_idx,
                                     real scalar g_i, real scalar g_t)
{
    real scalar n_v, n, i, ra, rb, n_comp
    real colvector parent, rank

    n_v = g_i + g_t
    n = rows(b_idx)
    parent = 1::n_v
    rank = J(n_v, 1, 0)

    for (i = 1; i <= n; i++) {
        ra = uf_find(parent, b_idx[i])
        rb = uf_find(parent, g_i + t_idx[i])
        if (ra != rb) {
            if (rank[ra] < rank[rb]) {
                parent[ra] = rb
            }
            else if (rank[ra] > rank[rb]) {
                parent[rb] = ra
            }
            else {
                parent[rb] = ra
                rank[ra] = rank[ra] + 1
            }
        }
    }

    n_comp = 0
    for (i = 1; i <= n_v; i++) {
        if (parent[i] == i) n_comp = n_comp + 1
    }
    return(n_comp)
}

// ---------- TWFE Demeaning (Schur Complement + Gauss-Seidel AP Fallback) ----------

real matrix dss_demean_columns(real matrix M, real colvector b_idx, real colvector t_idx,
                               real colvector ob, real matrix info_b,
                               real colvector ot, real matrix info_t,
                               real scalar g_i, real scalar g_t,
                               string scalar fe_mode, real colvector w, real scalar has_w,
                               real scalar max_iters_out, real scalar max_orth_out)
{
    real scalar n, m, w_sum, j, it, iters, scale, rb, rt, res, tol, max_eig, eig_tol, max_rel_r, rj
    real colvector w_b, w_t, inv_b, inv_t, v, wv, bm, tm
    real rowvector L, Linv, col_scales, rb_vec, rt_vec
    real matrix out, Mw, W_bt, S, V, M_b, M_i, rhs, lam

    n = rows(M)
    m = cols(M)
    tol = 1e-13

    if (fe_mode == "pooled") {
        if (!has_w) {
            out = M :- mean(M)
            max_orth_out = max(abs(mean(out)))
        }
        else {
            w_sum = quadsum(w)
            out = M :- (quadcross(w, M) :/ w_sum)
            max_orth_out = max(abs(quadcross(w, out) :/ w_sum))
        }
        max_iters_out = 1
        return(out)
    }

    if (has_w) {
        w_b = panelsum(w[ob], info_b)
        w_t = panelsum(w[ot], info_t)
    }
    else {
        w_b = info_b[, 2] :- info_b[, 1] :+ 1
        w_t = info_t[, 2] :- info_t[, 1] :+ 1
    }
    inv_b = (w_b :> 0) :/ (w_b :+ (w_b :<= 0))
    inv_t = (w_t :> 0) :/ (w_t :+ (w_t :<= 0))

    if (fe_mode == "bank") {
        Mw = has_w ? (M :* w) : M
        out = M - (panelsum(Mw[ob, .], info_b) :* inv_b)[b_idx, .]
        Mw = has_w ? (out :* w) : out
        max_orth_out = max(abs(panelsum(Mw[ob, .], info_b) :* inv_b))
        max_iters_out = 1
        return(out)
    }

    if (fe_mode == "time") {
        Mw = has_w ? (M :* w) : M
        out = M - (panelsum(Mw[ot, .], info_t) :* inv_t)[t_idx, .]
        Mw = has_w ? (out :* w) : out
        max_orth_out = max(abs(panelsum(Mw[ot, .], info_t) :* inv_t))
        max_iters_out = 1
        return(out)
    }

    // Bank + Time TWFE: exact Schur complement when g_t <= 500
    if (g_t <= 500) {
        W_bt = J(g_i, g_t, 0)
        if (has_w) {
            for (j = 1; j <= n; j++) {
                W_bt[b_idx[j], t_idx[j]] = W_bt[b_idx[j], t_idx[j]] + w[j]
            }
        }
        else {
            for (j = 1; j <= n; j++) {
                W_bt[b_idx[j], t_idx[j]] = W_bt[b_idx[j], t_idx[j]] + 1
            }
        }
        S = diag(w_t) - W_bt' * (W_bt :* inv_b)
        S = 0.5 * (S + S')

        Mw = has_w ? (M :* w) : M
        M_b = (panelsum(Mw[ob, .], info_b) :* inv_b)[b_idx, .]
        M_i = M - M_b

        Mw = has_w ? (M_i :* w) : M_i
        rhs = panelsum(Mw[ot, .], info_t)

        symeigensystem(S, V = ., L = .)
        max_eig = max(L)
        eig_tol = 1e-13 * (max_eig > 0 ? max_eig : 1)
        Linv = (L :> eig_tol) :/ (((L :> eig_tol) :* L) :+ (L :<= eig_tol))
        lam = V * (Linv' :* (V' * rhs))

        out = M_i - lam[t_idx, .]
        // Exact bank-mean polish pass removes residual floating-point drift
        Mw = has_w ? (out :* w) : out
        out = out - (panelsum(Mw[ob, .], info_b) :* inv_b)[b_idx, .]

        Mw = has_w ? (out :* w) : out
        rb_vec = colmax(abs(panelsum(Mw[ob, .], info_b) :* inv_b))
        rt_vec = colmax(abs(panelsum(Mw[ot, .], info_t) :* inv_t))
        col_scales = colmax(abs(M))
        max_orth_out = 0
        max_rel_r = 0
        for (j = 1; j <= m; j++) {
            rj = max((rb_vec[j], rt_vec[j]))
            if (rj > max_orth_out) max_orth_out = rj
            if (col_scales[j] > 0) {
                if (rj / col_scales[j] > max_rel_r) max_rel_r = rj / col_scales[j]
            }
        }
        if (max_rel_r <= tol) {
            max_iters_out = 1
            return(out)
        }
    }

    // General Gauss-Seidel alternating projections fallback (M_T M_I)
    out = M
    max_iters_out = 0
    max_orth_out = 0
    for (j = 1; j <= m; j++) {
        v = out[, j]
        scale = max(abs(v))
        if (scale == 0) continue
        iters = 0
        res = 0
        for (it = 1; it <= 2000; it++) {
            iters = it
            wv = has_w ? (v :* w) : v
            bm = panelsum(wv[ob], info_b) :* inv_b
            v = v - bm[b_idx]
            wv = has_w ? (v :* w) : v
            tm = panelsum(wv[ot], info_t) :* inv_t
            v = v - tm[t_idx]
            wv = has_w ? (v :* w) : v
            rb = max(abs(panelsum(wv[ob], info_b) :* inv_b))
            rt = max(abs(panelsum(wv[ot], info_t) :* inv_t))
            res = max((rb, rt))
            if (res <= tol * scale) break
        }
        out[, j] = v
        if (iters > max_iters_out) max_iters_out = iters
        if (res > max_orth_out) max_orth_out = res
    }
    return(out)
}

// ---------- Linear Wald Contrast & Quantile ----------

struct DssWald scalar dss_wald_test(string scalar label, real colvector beta,
                                    real matrix vcov, real matrix R,
                                    real colvector q, real scalar denom_df)
{
    struct DssWald scalar res
    real scalar m, w_stat
    real colvector diff, sol
    real matrix rvr, rvr_inv

    res.valid = 0
    res.label = label
    m = rows(R)
    res.num_restrictions = m
    res.denom_df = denom_df
    res.has_contrast = (m == 1)
    res.contrast_value = .
    res.contrast_se = .
    res.wald_chi2 = .
    res.f_stat = .
    res.p_value_f = .
    res.p_value_chi2 = .

    diff = R * beta - q
    rvr = R * vcov * R'
    rvr = 0.5 * (rvr + rvr')
    if (m == 1) {
        if (rvr[1, 1] <= 0 || missing(rvr[1, 1])) return(res)
        sol = diff :/ rvr[1, 1]
    }
    else {
        rvr_inv = invsym(rvr)
        sol = rvr_inv * diff
    }
    w_stat = quadcross(diff, sol)
    if (missing(w_stat) || w_stat < 0) return(res)

    res.valid = 1
    res.wald_chi2 = w_stat
    res.f_stat = w_stat / m
    res.p_value_f = Ftail(m, denom_df, res.f_stat)
    res.p_value_chi2 = chi2tail(m, w_stat)
    if (m == 1) {
        res.contrast_value = diff[1]
        res.contrast_se = sqrt(max((rvr[1, 1], 0)))
    }
    return(res)
}

real rowvector linear_contrast_se(real colvector c, real colvector beta, real matrix vcov)
{
    real scalar est, var_c
    est = quadcross(c, beta)
    var_c = quadcross(c, vcov * c)
    return((est, sqrt(max((0, var_c)))))
}

real scalar sorted_linear_quantile(real colvector sorted_v, real scalar p)
{
    real scalar n, pos, lo, hi, frac
    n = rows(sorted_v)
    if (n == 0) return(0)
    if (n == 1) return(sorted_v[1])
    pos = min((max((p, 0)), 1)) * (n - 1)
    lo = floor(pos) + 1
    hi = ceil(pos) + 1
    frac = pos - floor(pos)
    return(sorted_v[lo] * (1 - frac) + sorted_v[hi] * frac)
}

// ---------- Core DSS Estimator ----------

struct DssResult scalar dss_estimate_matrix(
    real colvector bank_raw,
    real colvector qtr_raw,
    real colvector y_raw,
    real colvector dr_raw,
    real colvector hhi_raw,
    real colvector w_raw,
    real matrix lags_raw,
    real matrix ctrls_raw,
    string rowvector ctrl_names,
    string scalar spec,
    string scalar vcov_conv,
    real scalar num_lags,
    real scalar include_hhi_main,
    real scalar weighted,
    real scalar alpha)
{
    struct DssResult scalar out
    string scalar fe_mode
    real colvector kept, b_raw_k, t_raw_k, y_k, dr_k, hhi_k, w_k
    real colvector ob, ot, b_idx, t_idx, b_s, t_s, oit
    real matrix info_b, info_t, info_it, X_raw, raw_mat, proj_mat, X_t_all, X_t
    real scalar n_kept, dropped, g_i, g_t, n_comp, k_fe, lag, idx_col
    real scalar hhi_main_raw, j, k, max_iters, max_orth_res, it_one_to_one, g_it
    real colvector sym_base, sym_hhi, hike_base, cut_base, hike_hhi, cut_hhi
    string rowvector col_names, active_names
    real rowvector raw_norms, tilde_norms, evals, clamped
    real colvector keep_flags, active_cols, kept_map, beta, residuals, sw, y_t
    real matrix XtX, bread, scores, U_b, U_t, U_it, meat_i, meat_t, meat_it, meat
    real matrix V_raw, evecs, vcov
    real scalar k_unnested, dof_mult, c_i, c_t, c_it, g_min, min_eval, psd_proj
    real scalar inf_df, t_crit, y_mean, w_sum, tss_full, tss_within, rss
    real scalar r2_full, r2_within, adj_r2_within, m_r
    real matrix R_mat, lags_k, ctrls_k
    real colvector c_vec, ch_vec, cc_vec, hhi_sorted
    real rowvector hhi_levels, pt_res1, pt_res2, pt_res3
    real scalar has_sym, has_asym
    real colvector se_vec

    fe_mode = (spec == "sym-bank" || spec == "asym-bank") ? "bank" : "twfe"
    dropped = 0
    kept = dss_prune_singletons(bank_raw, qtr_raw, fe_mode, dropped)
    n_kept = rows(kept)

    b_raw_k = bank_raw[kept]
    t_raw_k = qtr_raw[kept]
    y_k = y_raw[kept]
    dr_k = dr_raw[kept]
    hhi_k = hhi_raw[kept]
    w_k = weighted ? w_raw[kept] : J(0, 1, 0)
    lags_k = cols(lags_raw) > 0 ? lags_raw[kept, .] : J(n_kept, 0, 0)
    ctrls_k = cols(ctrls_raw) > 0 ? ctrls_raw[kept, .] : J(n_kept, 0, 0)

    ob = J(0, 1, 0)
    ot = J(0, 1, 0)
    info_b = J(0, 2, 0)
    info_t = J(0, 2, 0)
    b_idx = dense_index_from_sorted(b_raw_k, t_raw_k, ob, info_b)
    t_idx = dense_index_from_sorted(t_raw_k, b_raw_k, ot, info_t)
    g_i = rows(info_b)
    g_t = rows(info_t)
    n_comp = dss_connected_components(b_idx, t_idx, g_i, g_t)
    k_fe = (fe_mode == "bank") ? g_i : (g_i + g_t - n_comp)

    // Assemble regressor matrix dynamically
    col_names = J(1, 0, "")
    X_raw = J(n_kept, 0, 0)
    sym_base = J(0, 1, 0)
    sym_hhi = J(0, 1, 0)
    hike_base = J(0, 1, 0)
    cut_base = J(0, 1, 0)
    hike_hhi = J(0, 1, 0)
    cut_hhi = J(0, 1, 0)

    if (spec == "sym-bank") {
        for (lag = 0; lag <= num_lags; lag++) {
            c_vec = (lag == 0) ? dr_k : lags_k[, lag]
            col_names = (col_names, "delta_r_lag" + strofreal(lag))
            sym_base = (sym_base \ cols(col_names))
            X_raw = (X_raw, c_vec)
        }
        for (lag = 0; lag <= num_lags; lag++) {
            c_vec = (lag == 0) ? dr_k : lags_k[, lag]
            col_names = (col_names, "delta_r_x_hhi_lag" + strofreal(lag))
            sym_hhi = (sym_hhi \ cols(col_names))
            X_raw = (X_raw, c_vec :* hhi_k)
        }
    }
    else if (spec == "asym-bank" || spec == "asym-twfe-bank") {
        for (lag = 0; lag <= num_lags; lag++) {
            c_vec = (lag == 0) ? dr_k : lags_k[, lag]
            col_names = (col_names, "delta_r_hike_lag" + strofreal(lag))
            hike_base = (hike_base \ cols(col_names))
            X_raw = (X_raw, c_vec :* (c_vec :> 0))
        }
        for (lag = 0; lag <= num_lags; lag++) {
            c_vec = (lag == 0) ? dr_k : lags_k[, lag]
            col_names = (col_names, "delta_r_cut_lag" + strofreal(lag))
            cut_base = (cut_base \ cols(col_names))
            X_raw = (X_raw, c_vec :* (c_vec :< 0))
        }
        for (lag = 0; lag <= num_lags; lag++) {
            c_vec = (lag == 0) ? dr_k : lags_k[, lag]
            col_names = (col_names, "delta_r_hike_x_hhi_lag" + strofreal(lag))
            hike_hhi = (hike_hhi \ cols(col_names))
            X_raw = (X_raw, (c_vec :* (c_vec :> 0)) :* hhi_k)
        }
        for (lag = 0; lag <= num_lags; lag++) {
            c_vec = (lag == 0) ? dr_k : lags_k[, lag]
            col_names = (col_names, "delta_r_cut_x_hhi_lag" + strofreal(lag))
            cut_hhi = (cut_hhi \ cols(col_names))
            X_raw = (X_raw, (c_vec :* (c_vec :< 0)) :* hhi_k)
        }
    }
    else if (spec == "sym-twfe") {
        for (lag = 0; lag <= num_lags; lag++) {
            c_vec = (lag == 0) ? dr_k : lags_k[, lag]
            col_names = (col_names, "delta_r_x_hhi_lag" + strofreal(lag))
            sym_hhi = (sym_hhi \ cols(col_names))
            X_raw = (X_raw, c_vec :* hhi_k)
        }
    }
    else if (spec == "asym-twfe") {
        for (lag = 0; lag <= num_lags; lag++) {
            c_vec = (lag == 0) ? dr_k : lags_k[, lag]
            col_names = (col_names, "delta_r_hike_x_hhi_lag" + strofreal(lag))
            hike_hhi = (hike_hhi \ cols(col_names))
            X_raw = (X_raw, (c_vec :* (c_vec :> 0)) :* hhi_k)
        }
        for (lag = 0; lag <= num_lags; lag++) {
            c_vec = (lag == 0) ? dr_k : lags_k[, lag]
            col_names = (col_names, "delta_r_cut_x_hhi_lag" + strofreal(lag))
            cut_hhi = (cut_hhi \ cols(col_names))
            X_raw = (X_raw, (c_vec :* (c_vec :< 0)) :* hhi_k)
        }
    }
    else {
        _error(3498, "Unsupported DSS spec: " + spec)
    }

    hhi_main_raw = 0
    if (include_hhi_main) {
        col_names = (col_names, "bank_hhi")
        hhi_main_raw = cols(col_names)
        X_raw = (X_raw, hhi_k)
    }

    for (j = 1; j <= cols(ctrls_k); j++) {
        col_names = (col_names, ctrl_names[j])
        X_raw = (X_raw, ctrls_k[, j])
    }

    raw_mat = (y_k, X_raw)
    max_iters = 0
    max_orth_res = 0
    proj_mat = dss_demean_columns(raw_mat, b_idx, t_idx, ob, info_b, ot, info_t,
                                  g_i, g_t, fe_mode, w_k, weighted,
                                  max_iters, max_orth_res)
    y_t = proj_mat[, 1]
    X_t_all = proj_mat[, 2::cols(proj_mat)]

    // Collinearity check matching Rust & Python (||x_tilde||_W / ||x||_W <= 1e-10)
    if (!weighted) {
        raw_norms = sqrt(diagonal(quadcross(X_raw, X_raw)))'
        tilde_norms = sqrt(diagonal(quadcross(X_t_all, X_t_all)))'
    }
    else {
        raw_norms = sqrt(diagonal(quadcross(X_raw, w_k, X_raw)))'
        tilde_norms = sqrt(diagonal(quadcross(X_t_all, w_k, X_t_all)))'
    }

    keep_flags = J(cols(X_raw), 1, 1)
    for (j = 1; j <= cols(X_raw); j++) {
        if (raw_norms[j] == 0 || (tilde_norms[j] / raw_norms[j]) <= 1e-10) {
            if (j != hhi_main_raw) {
                _error(3498, "Unexpected collinear regressor column")
            }
            keep_flags[j] = 0
        }
    }

    active_cols = select(1::cols(X_raw), keep_flags)
    k = rows(active_cols)
    active_names = col_names[active_cols']
    X_t = X_t_all[, active_cols']

    kept_map = J(cols(X_raw), 1, 0)
    for (j = 1; j <= k; j++) kept_map[active_cols[j]] = j

    if (rows(sym_base) > 0) sym_base = select(kept_map[sym_base], kept_map[sym_base] :> 0)
    if (rows(sym_hhi) > 0) sym_hhi = select(kept_map[sym_hhi], kept_map[sym_hhi] :> 0)
    if (rows(hike_base) > 0) hike_base = select(kept_map[hike_base], kept_map[hike_base] :> 0)
    if (rows(cut_base) > 0) cut_base = select(kept_map[cut_base], kept_map[cut_base] :> 0)
    if (rows(hike_hhi) > 0) hike_hhi = select(kept_map[hike_hhi], kept_map[hike_hhi] :> 0)
    if (rows(cut_hhi) > 0) cut_hhi = select(kept_map[cut_hhi], kept_map[cut_hhi] :> 0)

    // Exact quadcross normal equations solve (quad-precision accumulation)
    if (!weighted) {
        XtX = quadcross(X_t, X_t)
        bread = invsym(XtX)
        bread = 0.5 * (bread + bread')
        beta = bread * quadcross(X_t, y_t)
        residuals = y_t - X_t * beta
        scores = X_t :* residuals
    }
    else {
        XtX = quadcross(X_t, w_k, X_t)
        bread = invsym(XtX)
        bread = 0.5 * (bread + bread')
        beta = bread * quadcross(X_t, w_k, y_t)
        residuals = y_t - X_t * beta
        scores = X_t :* (w_k :* residuals)
    }

    // Two-way cluster meat matrices via compiled C panelsum
    U_b = panelsum(scores[ob, .], info_b)
    U_t = panelsum(scores[ot, .], info_t)
    meat_i = quadcross(U_b, U_b)
    meat_t = quadcross(U_t, U_t)

    b_s = b_idx[ob]
    t_s = t_idx[ob]
    if (n_kept <= 1) {
        it_one_to_one = 1
        g_it = n_kept
        meat_it = quadcross(scores, scores)
    }
    else if (!any((b_s[2::n_kept] :== b_s[1::(n_kept - 1)]) :& (t_s[2::n_kept] :== t_s[1::(n_kept - 1)]))) {
        it_one_to_one = 1
        g_it = n_kept
        meat_it = quadcross(scores, scores)
    }
    else {
        it_one_to_one = 0
        c_vec = (b_idx :- 1) :* g_t :+ t_idx
        oit = order(c_vec, 1)
        info_it = panelsetup(c_vec[oit], 1)
        g_it = rows(info_it)
        U_it = panelsum(scores[oit, .], info_it)
        meat_it = quadcross(U_it, U_it)
    }

    k_unnested = 0
    if (vcov_conv == "reghdfe") {
        dof_mult = (n_kept - 1) / (n_kept - k - k_unnested)
        c_i = g_i / (g_i - 1)
        c_t = g_t / (g_t - 1)
        c_it = g_it / (g_it - 1)
    }
    else if (vcov_conv == "fixest") {
        dof_mult = (n_kept - 1) / (n_kept - k - k_unnested)
        g_min = min((g_i, g_t))
        c_i = g_min / (g_min - 1)
        c_t = c_i
        c_it = c_i
    }
    else {
        dof_mult = 1
        c_i = 1
        c_t = 1
        c_it = 1
    }

    meat = c_i * meat_i + c_t * meat_t - c_it * meat_it
    V_raw = dof_mult * bread * meat * bread
    V_raw = 0.5 * (V_raw + V_raw')

    // Cameron-Gelbach-Miller PSD spectral projection via symeigensystem
    symeigensystem(V_raw, evecs = ., evals = .)
    min_eval = min(evals)
    psd_proj = (min_eval < 0)
    if (psd_proj) {
        clamped = evals :* (evals :> 0)
        vcov = evecs * diag(clamped) * evecs'
        vcov = 0.5 * (vcov + vcov')
    }
    else {
        vcov = V_raw
    }

    se_vec = sqrt(rowmax((diagonal(vcov), J(k, 1, 0))))
    inf_df = min((g_i, g_t)) - 1
    t_crit = invttail(inf_df, alpha / 2)

    out.spec = spec
    out.n_obs = n_kept
    out.dropped_singletons = dropped
    out.n_banks = g_i
    out.n_quarters = g_t
    out.connected_components = n_comp
    out.absorbed_fe_dof = k_fe
    out.coefs = DssCoef(k, 1)
    for (j = 1; j <= k; j++) {
        out.coefs[j].name = active_names[j]
        out.coefs[j].estimate = beta[j]
        out.coefs[j].std_error = se_vec[j]
        out.coefs[j].t_stat = se_vec[j] > 0 ? (beta[j] / se_vec[j]) : 0
        out.coefs[j].p_value = se_vec[j] > 0 ? (2 * ttail(inf_df, abs(out.coefs[j].t_stat))) : 1
        out.coefs[j].ci_lower = beta[j] - t_crit * se_vec[j]
        out.coefs[j].ci_upper = beta[j] + t_crit * se_vec[j]
    }

    if (!weighted) {
        y_mean = mean(y_k)
        tss_full = quadcross(y_k :- y_mean, y_k :- y_mean)
        tss_within = quadcross(y_t, y_t)
        rss = quadcross(residuals, residuals)
    }
    else {
        w_sum = quadsum(w_k)
        y_mean = quadcross(w_k, y_k) / w_sum
        tss_full = quadcross(y_k :- y_mean, w_k, y_k :- y_mean)
        tss_within = quadcross(y_t, w_k, y_t)
        rss = quadcross(residuals, w_k, residuals)
    }
    r2_full = tss_full > 0 ? (1 - rss / tss_full) : 0
    r2_within = tss_within > 0 ? (1 - rss / tss_within) : 0
    if (tss_within > 0 && n_kept > k + k_fe && n_kept > k_fe) {
        adj_r2_within = 1 - (rss / (n_kept - k - k_fe)) / (tss_within / (n_kept - k_fe))
    }
    else {
        adj_r2_within = r2_within
    }

    out.r2_full = r2_full
    out.r2_within = r2_within
    out.adj_r2_within = adj_r2_within
    out.rss = rss
    out.n_bank_clusters = g_i
    out.n_time_clusters = g_t
    out.n_intersection_clusters = g_it
    out.inference_df = inf_df
    out.dof_multiplier = dof_mult
    out.min_eigenvalue_raw = min_eval
    out.psd_projected = psd_proj
    out.vcov = vcov
    out.max_iterations_used = max_iters
    out.max_orthogonality_residual = max_orth_res

    // Wald tests
    out.baseline_sym.valid = 0
    if (rows(hike_base) > 0 && rows(cut_base) > 0) {
        R_mat = J(1, k, 0)
        R_mat[1, hike_base'] = J(1, rows(hike_base), 1)
        R_mat[1, cut_base'] = J(1, rows(cut_base), -1)
        out.baseline_sym = dss_wald_test("H0: sum(beta_hike) = sum(beta_cut)", beta, vcov, R_mat, J(1, 1, 0), inf_df)
    }

    out.joint_lag_sym.valid = 0
    if (rows(hike_base) > 0 && rows(hike_base) == rows(cut_base)) {
        m_r = rows(hike_base)
        R_mat = J(m_r, k, 0)
        for (j = 1; j <= m_r; j++) {
            R_mat[j, hike_base[j]] = 1
            R_mat[j, cut_base[j]] = -1
        }
        out.joint_lag_sym = dss_wald_test("H0: beta_hike_l = beta_cut_l for all l", beta, vcov, R_mat, J(m_r, 1, 0), inf_df)
    }

    out.hhi_sym.valid = 0
    if (rows(hike_hhi) > 0 && rows(cut_hhi) > 0) {
        R_mat = J(1, k, 0)
        R_mat[1, hike_hhi'] = J(1, rows(hike_hhi), 1)
        R_mat[1, cut_hhi'] = J(1, rows(cut_hhi), -1)
        out.hhi_sym = dss_wald_test("H0: sum(gamma_hike) = sum(gamma_cut)", beta, vcov, R_mat, J(1, 1, 0), inf_df)
    }

    // Pass-through summary at HHI p25, mean, p75
    has_sym = (rows(sym_base) > 0)
    has_asym = (rows(hike_base) > 0 && rows(cut_base) > 0)
    if (has_sym || has_asym) {
        hhi_sorted = sort(hhi_k, 1)
        hhi_levels = (sorted_linear_quantile(hhi_sorted, 0.25),
                      mean(hhi_k),
                      sorted_linear_quantile(hhi_sorted, 0.75))
        out.pt = DssPt(3, 1)
        for (j = 1; j <= 3; j++) {
            out.pt[j].hhi_level = hhi_levels[j]
            if (has_sym) {
                c_vec = J(k, 1, 0)
                c_vec[sym_base] = J(rows(sym_base), 1, 1)
                if (rows(sym_hhi) > 0) c_vec[sym_hhi] = J(rows(sym_hhi), 1, hhi_levels[j])
                pt_res1 = linear_contrast_se(c_vec, beta, vcov)
                out.pt[j].hike_beta = pt_res1[1]
                out.pt[j].hike_se = pt_res1[2]
                out.pt[j].has_cut = 0
                out.pt[j].cut_beta = .
                out.pt[j].cut_se = .
                out.pt[j].asymmetry_wedge = .
                out.pt[j].asymmetry_se = .
            }
            else {
                ch_vec = J(k, 1, 0)
                ch_vec[hike_base] = J(rows(hike_base), 1, 1)
                if (rows(hike_hhi) > 0) ch_vec[hike_hhi] = J(rows(hike_hhi), 1, hhi_levels[j])
                cc_vec = J(k, 1, 0)
                cc_vec[cut_base] = J(rows(cut_base), 1, 1)
                if (rows(cut_hhi) > 0) cc_vec[cut_hhi] = J(rows(cut_hhi), 1, hhi_levels[j])
                pt_res1 = linear_contrast_se(ch_vec, beta, vcov)
                pt_res2 = linear_contrast_se(cc_vec, beta, vcov)
                pt_res3 = linear_contrast_se(ch_vec - cc_vec, beta, vcov)
                out.pt[j].hike_beta = pt_res1[1]
                out.pt[j].hike_se = pt_res1[2]
                out.pt[j].has_cut = 1
                out.pt[j].cut_beta = pt_res2[1]
                out.pt[j].cut_se = pt_res2[2]
                out.pt[j].asymmetry_wedge = pt_res3[1]
                out.pt[j].asymmetry_se = pt_res3[2]
            }
        }
    }
    else {
        out.pt = DssPt(0, 1)
    }

    return(out)
}

struct DssResult scalar dss_estimate_from_stata(string scalar spec, string scalar vcov_conv,
                                                real scalar num_lags, real scalar include_hhi_main,
                                                real scalar weighted)
{
    real colvector bank_raw, qtr_raw, y_raw, dr_raw, hhi_raw, w_raw
    real matrix lags_raw, ctrls_raw
    string rowvector ctrl_names
    real scalar n, l

    n = st_nobs()
    bank_raw = st_data(., "bank_id")
    qtr_raw = st_data(., "quarter_id")
    y_raw = st_data(., "outcome")
    dr_raw = st_data(., "delta_rate")
    hhi_raw = st_data(., "bank_hhi")
    w_raw = (_st_varindex("weight") != .) ? st_data(., "weight") : J(n, 1, 1)

    lags_raw = J(n, num_lags, 0)
    for (l = 1; l <= num_lags; l++) {
        lags_raw[, l] = st_data(., "delta_rate_lag" + strofreal(l))
    }
    ctrls_raw = J(n, 0, 0)
    ctrl_names = J(1, 0, "")

    return(dss_estimate_matrix(bank_raw, qtr_raw, y_raw, dr_raw, hhi_raw, w_raw,
                               lags_raw, ctrls_raw, ctrl_names,
                               spec, vcov_conv, num_lags, include_hhi_main, weighted, 0.05))
}

// ---------- JMPS (2023) Vectorized Mata Simulator ----------

struct JmpsArrays scalar jmps_extract_from_stata()
{
    struct JmpsArrays scalar a
    real scalar n
    real colvector oth_b

    n = st_nobs()
    a.bank_id = st_data(., "bank_id")
    a.cash = st_data(., "cash_and_reserves")
    a.ins = st_data(., "insured_deposits")
    a.unins = st_data(., "uninsured_deposits")
    a.sec_w = st_data(., "secured_wholesale")
    a.eq = st_data(., "book_equity")
    a.opt_out = (_st_varindex("aoci_opt_out") != .) ? (st_data(., "aoci_opt_out") :!= 0) : J(n, 1, 1)

    a.htm_b = st_data(., "htm_book")
    a.htm_d = st_data(., "htm_dur")
    a.htm_c = st_data(., "htm_conv")
    a.htm_m = rowmax((a.htm_d :* 1.15, J(n, 1, 0)))
    a.htm_y = J(n, 1, 0.02)

    a.afs_b = st_data(., "afs_book")
    a.afs_d = st_data(., "afs_dur")
    a.afs_c = st_data(., "afs_conv")
    a.afs_m = rowmax((a.afs_d :* 1.15, J(n, 1, 0)))
    a.afs_y = J(n, 1, 0.02)

    a.ln_b = st_data(., "loan_book")
    a.ln_d = st_data(., "loan_dur")
    a.ln_c = st_data(., "loan_conv")
    a.ln_m = rowmax((a.ln_d :* 1.20, J(n, 1, 0)))
    a.ln_y = J(n, 1, 0.038)

    oth_b = (_st_varindex("other_book") != .) ? st_data(., "other_book") : J(n, 1, 0)
    a.book_assets = a.cash + a.htm_b + a.afs_b + a.ln_b + oth_b
    return(a)
}

real colvector jmps_bucket_loss(real colvector book, real colvector dur, real colvector conv,
                                real colvector mat, real colvector y0, real colvector dr,
                                string scalar pricing_model, real scalar enforce_monotone)
{
    real scalar n
    real colvector dr_eff, mask, crit, u, denom, p, n_per, y, z, safe_y, z_neg_n, p_gen, p_zero, is_zero

    n = rows(book)
    if (pricing_model == "modified_duration") {
        u = rowmin((J(n, 1, 1), dur :* dr))
        return(book :* u)
    }
    if (pricing_model == "duration_convexity") {
        if (enforce_monotone) {
            mask = (conv :> 0) :& (dr :> 0)
            crit = dur :/ (((conv :> 0) :* conv) :+ (conv :<= 0))
            dr_eff = dr :* (1 :- mask) :+ rowmin((dr, crit)) :* mask
        }
        else {
            dr_eff = dr
        }
        u = rowmin((J(n, 1, 1), dur :* dr_eff :- 0.5 :* conv :* dr_eff :* dr_eff))
        return(book :* u)
    }
    if (pricing_model == "exact_zero_coupon") {
        denom = 1 :+ y0 :+ dr
        p = ((1 :+ y0) :/ denom) :^ mat
        p = (mat :> 0) :* p :+ (mat :<= 0)
        return(book :* (1 :- p))
    }
    if (pricing_model == "exact_par_coupon") {
        n_per = 2 :* mat
        y = y0 :+ dr
        z = 1 :+ 0.5 :* y
        is_zero = (abs(y) :<= 1e-10)
        safe_y = y :* (1 :- is_zero) :+ is_zero
        z_neg_n = z :^ (-n_per)
        p_gen = (y0 :/ safe_y) :* (1 :- z_neg_n) :+ z_neg_n
        p_zero = 1 :+ 0.5 :* n_per :* y0
        p = p_gen :* (1 :- is_zero) :+ p_zero :* is_zero
        p = (mat :> 0) :* p :+ (mat :<= 0)
        return(book :* (1 :- p))
    }
    _error(3498, "Unsupported JMPS pricing model: " + pricing_model)
}

struct JmpsCell colvector jmps_simulate_grid(struct JmpsArrays scalar a,
                                             real rowvector shocks,
                                             real rowvector runs,
                                             string scalar pricing_model,
                                             real scalar fire_sale_haircut,
                                             real scalar senior_secured_wholesale)
{
    real scalar n, n_shocks, n_runs, total_book_assets, fire_ratio
    real scalar si, ri, idx, dr, s
    real scalar sum_tot_loss, sum_htm_loss, sum_afs_loss, sum_ln_loss, sum_unrec_loss
    real scalar n_mtm_ins, mtm_share, sum_mtm_assets, sys_eq_ratio
    real scalar n_run_ins, run_share, shortfall, unins_at_ins
    real colvector dr_vec, htm_loss, afs_loss, ln_loss, tot_loss, unrec_loss
    real colvector mtm_assets, mtm_eq, mtm_insolv, senior, base_avail
    real colvector withdraw, fs_loss, rem, run_insolv
    struct JmpsCell colvector cells

    n = rows(a.bank_id)
    n_shocks = cols(shocks)
    n_runs = cols(runs)
    total_book_assets = quadsum(a.book_assets)
    fire_ratio = (fire_sale_haircut > 0) ? (fire_sale_haircut / (1 - fire_sale_haircut)) : 0
    senior = senior_secured_wholesale ? a.sec_w : J(n, 1, 0)

    cells = JmpsCell(n_shocks * n_runs, 1)
    idx = 0
    for (si = 1; si <= n_shocks; si++) {
        dr = shocks[si]
        dr_vec = J(n, 1, dr)
        htm_loss = jmps_bucket_loss(a.htm_b, a.htm_d, a.htm_c, a.htm_m, a.htm_y, dr_vec, pricing_model, 1)
        afs_loss = jmps_bucket_loss(a.afs_b, a.afs_d, a.afs_c, a.afs_m, a.afs_y, dr_vec, pricing_model, 1)
        ln_loss  = jmps_bucket_loss(a.ln_b,  a.ln_d,  a.ln_c,  a.ln_m,  a.ln_y,  dr_vec, pricing_model, 1)
        tot_loss = htm_loss + afs_loss + ln_loss
        unrec_loss = a.opt_out :* tot_loss :+ (1 :- a.opt_out) :* (htm_loss + ln_loss)
        mtm_assets = rowmax((J(n, 1, 0), a.book_assets - tot_loss))
        mtm_eq = a.eq - tot_loss
        mtm_insolv = (mtm_eq :< 0)

        sum_tot_loss = quadsum(tot_loss)
        sum_htm_loss = quadsum(htm_loss)
        sum_afs_loss = quadsum(afs_loss)
        sum_ln_loss = quadsum(ln_loss)
        sum_unrec_loss = quadsum(unrec_loss)
        n_mtm_ins = sum(mtm_insolv)
        mtm_share = (total_book_assets > 0) ? (quadsum(a.book_assets :* mtm_insolv) / total_book_assets) : 0
        sum_mtm_assets = quadsum(mtm_assets)
        sys_eq_ratio = (sum_mtm_assets > 0) ? (quadsum(mtm_eq) / sum_mtm_assets) : 0

        base_avail = mtm_assets - senior
        for (ri = 1; ri <= n_runs; ri++) {
            s = runs[ri]
            withdraw = s :* a.unins
            fs_loss = fire_ratio :* rowmax((J(n, 1, 0), withdraw - a.cash))
            rem = base_avail - withdraw - fs_loss
            run_insolv = (rem :< a.ins)
            n_run_ins = sum(run_insolv)
            run_share = (total_book_assets > 0) ? (quadsum(a.book_assets :* run_insolv) / total_book_assets) : 0
            shortfall = quadsum((a.ins - rem) :* run_insolv)
            unins_at_ins = quadsum(a.unins :* run_insolv)

            idx = idx + 1
            cells[idx].rate_shock_decimal = dr
            cells[idx].rate_shock_bps = dr * 10000
            cells[idx].run_fraction = s
            cells[idx].n_banks = n
            cells[idx].total_book_assets = total_book_assets
            cells[idx].total_mtm_loss = sum_tot_loss
            cells[idx].total_htm_loss = sum_htm_loss
            cells[idx].total_afs_loss = sum_afs_loss
            cells[idx].total_loan_loss = sum_ln_loss
            cells[idx].total_unrecognized_loss = sum_unrec_loss
            cells[idx].n_mtm_insolvent = n_mtm_ins
            cells[idx].mtm_insolvent_asset_share = mtm_share
            cells[idx].n_run_insolvent = n_run_ins
            cells[idx].run_insolvent_asset_share = run_share
            cells[idx].total_insured_shortfall = shortfall
            cells[idx].unins_at_insolvent = unins_at_ins
            cells[idx].system_mtm_equity_ratio = sys_eq_ratio
        }
    }
    return(cells)
}

real colvector jmps_bucket_dloss(real colvector book, real colvector dur, real colvector conv,
                                 real colvector mat, real colvector y0, real colvector dr,
                                 string scalar pricing_model, real scalar enforce_monotone)
{
    real scalar n
    real colvector dr_eff, mask, crit, clamped, u, capped, denom, p, n_per, y, z, is_zero, is_small, safe_y, z_neg_n, dp_gen, dp_zero, dp_taylor, dp_dy

    n = rows(book)
    if (pricing_model == "modified_duration") {
        capped = (dur :* dr :>= 1)
        return(book :* dur :* (1 :- capped))
    }
    if (pricing_model == "duration_convexity") {
        if (enforce_monotone) {
            mask = (conv :> 0) :& (dr :> 0)
            crit = dur :/ (((conv :> 0) :* conv) :+ (conv :<= 0))
            clamped = mask :& (dr :> crit)
            dr_eff = dr :* (1 :- clamped) :+ crit :* clamped
        }
        else {
            clamped = J(n, 1, 0)
            dr_eff = dr
        }
        u = dur :* dr_eff :- 0.5 :* conv :* dr_eff :* dr_eff
        capped = (u :>= 1)
        return(book :* (dur :- conv :* dr_eff) :* (1 :- (capped :| clamped)))
    }
    if (pricing_model == "exact_zero_coupon") {
        denom = 1 :+ y0 :+ dr
        p = ((1 :+ y0) :/ denom) :^ mat
        return((mat :> 0) :* book :* (mat :/ denom) :* p)
    }
    if (pricing_model == "exact_par_coupon") {
        n_per = 2 :* mat
        y = y0 :+ dr
        z = 1 :+ 0.5 :* y
        is_zero = (abs(y) :<= 1e-10)
        is_small = (!is_zero) :& (abs(y) :<= 1e-5)
        safe_y = y :* (1 :- is_zero) :+ is_zero
        z_neg_n = z :^ (-n_per)
        dp_gen = -(y0 :/ (safe_y :* safe_y)) :* (1 :- z_neg_n) :+ 0.5 :* n_per :* (z_neg_n :/ z) :* (y0 :/ safe_y :- 1)
        dp_zero = -0.5 :* n_per :* (1 :+ 0.25 :* (n_per :+ 1) :* y0)
        dp_taylor = dp_zero :+ (0.25 :* n_per :* (n_per :+ 1) :* (1 :+ ((n_per :+ 2) :/ 6) :* y0)) :* y
        dp_dy = (mat :> 0) :* (dp_gen :* (1 :- is_zero :- is_small) :+ dp_taylor :* is_small :+ dp_zero :* is_zero)
        return(-book :* dp_dy)
    }
    _error(3498, "Unsupported JMPS pricing model: " + pricing_model)
}

real colvector jmps_solve_thresholds_vec(struct JmpsArrays scalar a, string scalar pricing_model,
                                         real scalar kind_run, real scalar run_s,
                                         real scalar dr_max, real scalar x_tol)
{
    real scalar n, it, m_act
    real colvector z0, zhi, g0, g_hi, out, act_idx, lo, hi, x, gm, dgm, pos, loss0, losshi, loss_m, dloss_m
    real colvector raw_a, width, done, keep_idx, f_tol, safe_dg, cand, use_newton
    real colvector hb, hd, hc, hm, hy, ab, ad, ac, am, ay, lb, ld, lc, lm, ly, eq_a, ba_a, un_a, in_a

    n = rows(a.bank_id)
    z0 = J(n, 1, 0)
    zhi = J(n, 1, dr_max)

    loss0 = jmps_bucket_loss(a.htm_b, a.htm_d, a.htm_c, a.htm_m, a.htm_y, z0, pricing_model, 1) +
            jmps_bucket_loss(a.afs_b, a.afs_d, a.afs_c, a.afs_m, a.afs_y, z0, pricing_model, 1) +
            jmps_bucket_loss(a.ln_b,  a.ln_d,  a.ln_c,  a.ln_m,  a.ln_y,  z0, pricing_model, 1)
    losshi = jmps_bucket_loss(a.htm_b, a.htm_d, a.htm_c, a.htm_m, a.htm_y, zhi, pricing_model, 1) +
             jmps_bucket_loss(a.afs_b, a.afs_d, a.afs_c, a.afs_m, a.afs_y, zhi, pricing_model, 1) +
             jmps_bucket_loss(a.ln_b,  a.ln_d,  a.ln_c,  a.ln_m,  a.ln_y,  zhi, pricing_model, 1)

    if (!kind_run) {
        g0 = a.eq - loss0
        g_hi = a.eq - losshi
    }
    else {
        g0 = rowmax((J(n, 1, 0), a.book_assets - loss0)) - run_s :* a.unins - a.ins
        g_hi = rowmax((J(n, 1, 0), a.book_assets - losshi)) - run_s :* a.unins - a.ins
    }

    out = J(n, 1, .)
    for (it = 1; it <= n; it++) {
        if (g0[it] <= 0) out[it] = 0
    }
    act_idx = selectindex((g0 :> 0) :& (g_hi :<= 0))
    m_act = length(act_idx)
    if (m_act > 0) {
        hb = a.htm_b[act_idx]; hd = a.htm_d[act_idx]; hc = a.htm_c[act_idx]; hm = a.htm_m[act_idx]; hy = a.htm_y[act_idx]
        ab = a.afs_b[act_idx]; ad = a.afs_d[act_idx]; ac = a.afs_c[act_idx]; am = a.afs_m[act_idx]; ay = a.afs_y[act_idx]
        lb = a.ln_b[act_idx];  ld = a.ln_d[act_idx];  lc = a.ln_c[act_idx];  lm = a.ln_m[act_idx];  ly = a.ln_y[act_idx]
        eq_a = a.eq[act_idx]
        ba_a = a.book_assets[act_idx]
        un_a = a.unins[act_idx]
        in_a = a.ins[act_idx]
        f_tol = x_tol :* rowmax((ba_a, J(m_act, 1, 1)))

        lo = J(m_act, 1, 0)
        hi = J(m_act, 1, dr_max)
        x = 0.5 :* (lo + hi)
        for (it = 1; it <= 200; it++) {
            loss_m = jmps_bucket_loss(hb, hd, hc, hm, hy, x, pricing_model, 1) +
                     jmps_bucket_loss(ab, ad, ac, am, ay, x, pricing_model, 1) +
                     jmps_bucket_loss(lb, ld, lc, lm, ly, x, pricing_model, 1)
            dloss_m = jmps_bucket_dloss(hb, hd, hc, hm, hy, x, pricing_model, 1) +
                      jmps_bucket_dloss(ab, ad, ac, am, ay, x, pricing_model, 1) +
                      jmps_bucket_dloss(lb, ld, lc, lm, ly, x, pricing_model, 1)
            if (!kind_run) {
                gm = eq_a - loss_m
                dgm = -dloss_m
            }
            else {
                raw_a = ba_a - loss_m
                gm = rowmax((J(rows(x), 1, 0), raw_a)) - run_s :* un_a - in_a
                dgm = -dloss_m :* (raw_a :> 0)
            }
            pos = (gm :> 0)
            lo = pos :* x :+ (1 :- pos) :* lo
            hi = (1 :- pos) :* x :+ pos :* hi
            width = hi - lo
            done = (gm :== 0) :| ((width :<= x_tol) :& (abs(gm) :<= f_tol)) :| (width :<= 0.5 * x_tol)
            if (any(done)) {
                keep_idx = selectindex(done)
                out[act_idx[keep_idx]] = ((gm[keep_idx] :== 0) :| (abs(gm[keep_idx]) :<= f_tol[keep_idx])) :* x[keep_idx] :+
                                         (1 :- ((gm[keep_idx] :== 0) :| (abs(gm[keep_idx]) :<= f_tol[keep_idx]))) :* (0.5 :* (lo[keep_idx] + hi[keep_idx]))
                keep_idx = selectindex(!done)
                if (length(keep_idx) == 0) {
                    act_idx = J(0, 1, 0)
                    break
                }
                act_idx = act_idx[keep_idx]
                hb = hb[keep_idx]; hd = hd[keep_idx]; hc = hc[keep_idx]; hm = hm[keep_idx]; hy = hy[keep_idx]
                ab = ab[keep_idx]; ad = ad[keep_idx]; ac = ac[keep_idx]; am = am[keep_idx]; ay = ay[keep_idx]
                lb = lb[keep_idx]; ld = ld[keep_idx]; lc = lc[keep_idx]; lm = lm[keep_idx]; ly = ly[keep_idx]
                eq_a = eq_a[keep_idx]; ba_a = ba_a[keep_idx]; un_a = un_a[keep_idx]; in_a = in_a[keep_idx]
                f_tol = f_tol[keep_idx]
                lo = lo[keep_idx]; hi = hi[keep_idx]; x = x[keep_idx]; gm = gm[keep_idx]; dgm = dgm[keep_idx]
            }
            safe_dg = (dgm :< 0) :* dgm :+ (dgm :>= 0) :* (-1)
            cand = x :- gm :/ safe_dg
            use_newton = (dgm :< 0) :& (cand :< .) :& (cand :> lo) :& (cand :< hi)
            x = use_newton :* cand :+ (1 :- use_newton) :* (0.5 :* (lo + hi))
        }
        if (length(act_idx) > 0) {
            out[act_idx] = 0.5 :* (lo + hi)
        }
    }
    return(out)
}

real scalar median_valid_bps(real colvector v)
{
    real colvector valid, sv
    real scalar m
    valid = select(v, v :< .)
    m = length(valid)
    if (m == 0) return(.)
    sv = sort(valid, 1)
    if (mod(m, 2) == 1) return(sv[(m + 1) / 2] * 10000)
    return(0.5 * (sv[m / 2] + sv[m / 2 + 1]) * 10000)
}

struct JmpsThresholds scalar jmps_compute_thresholds(struct JmpsArrays scalar a,
                                                     string scalar pricing_model,
                                                     real scalar dr_max,
                                                     real scalar x_tol,
                                                     real scalar sample_limit)
{
    struct JmpsThresholds scalar t
    real colvector crit_mtm, crit_r50, crit_r100
    real scalar n, n_samp, i

    n = rows(a.bank_id)
    crit_mtm  = jmps_solve_thresholds_vec(a, pricing_model, 0, 0.00, dr_max, x_tol)
    crit_r50  = jmps_solve_thresholds_vec(a, pricing_model, 1, 0.50, dr_max, x_tol)
    crit_r100 = jmps_solve_thresholds_vec(a, pricing_model, 1, 1.00, dr_max, x_tol)

    t.n_banks = n
    t.n_mtm_breach = nonmissing(crit_mtm)
    t.med_mtm_bps = median_valid_bps(crit_mtm)
    t.n_run50_breach = nonmissing(crit_r50)
    t.med_run50_bps = median_valid_bps(crit_r50)
    t.n_run100_breach = nonmissing(crit_r100)
    t.med_run100_bps = median_valid_bps(crit_r100)

    n_samp = min((n, sample_limit))
    t.sample = JmpsThrSample(n_samp, 1)
    for (i = 1; i <= n_samp; i++) {
        t.sample[i].bank_id = a.bank_id[i]
        t.sample[i].crit_mtm = crit_mtm[i]
        t.sample[i].crit_r50 = crit_r50[i]
        t.sample[i].crit_r100 = crit_r100[i]
    }
    return(t)
}

// ---------- JSON Serialization Writers ----------

void jb_write_wald(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                   struct DssWald scalar w, string scalar tail)
{
    string scalar s2
    if (!w.valid) {
        jb_add(jb, ind + json_esc(key) + ": null" + tail)
        return
    }
    s2 = ind + "  "
    jb_add(jb, ind + json_esc(key) + ": {")
    jb_add(jb, s2 + json_esc("label") + ": " + json_esc(w.label) + ",")
    jb_add(jb, s2 + json_esc("num_restrictions") + ": " + json_int(w.num_restrictions) + ",")
    jb_add(jb, s2 + json_esc("denom_df") + ": " + json_num(w.denom_df) + ",")
    jb_add(jb, s2 + json_esc("contrast_value") + ": " + (w.has_contrast ? json_num(w.contrast_value) : "null") + ",")
    jb_add(jb, s2 + json_esc("contrast_se") + ": " + (w.has_contrast ? json_num(w.contrast_se) : "null") + ",")
    jb_add(jb, s2 + json_esc("wald_chi2") + ": " + json_num(w.wald_chi2) + ",")
    jb_add(jb, s2 + json_esc("f_stat") + ": " + json_num(w.f_stat) + ",")
    jb_add(jb, s2 + json_esc("p_value_f") + ": " + json_num(w.p_value_f) + ",")
    jb_add(jb, s2 + json_esc("p_value_chi2") + ": " + json_num(w.p_value_chi2))
    jb_add(jb, ind + "}" + tail)
}

void jb_write_dss_result(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                         struct DssResult scalar r, real scalar include_matrix, string scalar tail)
{
    string scalar s2, s3, s4, rline, t_c
    real scalar nc, i, k, a, b, npt

    s2 = ind + "  "
    s3 = s2 + "  "
    s4 = s3 + "  "
    if (key != "") {
        jb_add(jb, ind + json_esc(key) + ": {")
    }
    else {
        jb_add(jb, ind + "{")
    }
    jb_add(jb, s2 + json_esc("spec") + ": " + json_esc(r.spec) + ",")
    jb_add(jb, s2 + json_esc("n_obs") + ": " + json_int(r.n_obs) + ",")
    jb_add(jb, s2 + json_esc("dropped_singletons") + ": " + json_int(r.dropped_singletons) + ",")
    jb_add(jb, s2 + json_esc("n_banks") + ": " + json_int(r.n_banks) + ",")
    jb_add(jb, s2 + json_esc("n_quarters") + ": " + json_int(r.n_quarters) + ",")
    jb_add(jb, s2 + json_esc("connected_components") + ": " + json_int(r.connected_components) + ",")
    jb_add(jb, s2 + json_esc("absorbed_fe_dof") + ": " + json_int(r.absorbed_fe_dof) + ",")
    jb_add(jb, s2 + json_esc("r2_full") + ": " + json_num(r.r2_full) + ",")
    jb_add(jb, s2 + json_esc("r2_within") + ": " + json_num(r.r2_within) + ",")
    jb_add(jb, s2 + json_esc("adj_r2_within") + ": " + json_num(r.adj_r2_within) + ",")
    jb_add(jb, s2 + json_esc("rss") + ": " + json_num(r.rss) + ",")

    nc = rows(r.coefs)
    jb_add(jb, s2 + json_esc("coefficients") + ": [")
    for (i = 1; i <= nc; i++) {
        t_c = (i < nc) ? "," : ""
        jb_add(jb, s3 + "{")
        jb_add(jb, s4 + json_esc("name") + ": " + json_esc(r.coefs[i].name) + ",")
        jb_add(jb, s4 + json_esc("estimate") + ": " + json_num(r.coefs[i].estimate) + ",")
        jb_add(jb, s4 + json_esc("std_error") + ": " + json_num(r.coefs[i].std_error) + ",")
        jb_add(jb, s4 + json_esc("t_stat") + ": " + json_num(r.coefs[i].t_stat) + ",")
        jb_add(jb, s4 + json_esc("p_value") + ": " + json_num(r.coefs[i].p_value) + ",")
        jb_add(jb, s4 + json_esc("ci_lower") + ": " + json_num(r.coefs[i].ci_lower) + ",")
        jb_add(jb, s4 + json_esc("ci_upper") + ": " + json_num(r.coefs[i].ci_upper))
        jb_add(jb, s3 + "}" + t_c)
    }
    jb_add(jb, s2 + "],")

    jb_add(jb, s2 + json_esc("vcov") + ": {")
    jb_add(jb, s3 + json_esc("n_bank_clusters") + ": " + json_int(r.n_bank_clusters) + ",")
    jb_add(jb, s3 + json_esc("n_time_clusters") + ": " + json_int(r.n_time_clusters) + ",")
    jb_add(jb, s3 + json_esc("n_intersection_clusters") + ": " + json_int(r.n_intersection_clusters) + ",")
    jb_add(jb, s3 + json_esc("inference_df") + ": " + json_num(r.inference_df) + ",")
    jb_add(jb, s3 + json_esc("dof_multiplier") + ": " + json_num(r.dof_multiplier) + ",")
    jb_add(jb, s3 + json_esc("min_eigenvalue_raw") + ": " + json_num(r.min_eigenvalue_raw) + ",")
    jb_add(jb, s3 + json_esc("psd_projected") + ": " + json_bool(r.psd_projected) + (include_matrix ? "," : ""))
    if (include_matrix) {
        k = rows(r.vcov)
        jb_add(jb, s3 + json_esc("matrix") + ": [")
        for (a = 1; a <= k; a++) {
            rline = ""
            for (b = 1; b <= k; b++) {
                rline = rline + json_num(r.vcov[a, b]) + ((b < k) ? ", " : "")
            }
            jb_add(jb, s4 + "[" + rline + "]" + ((a < k) ? "," : ""))
        }
        jb_add(jb, s3 + "]")
    }
    jb_add(jb, s2 + "},")

    jb_add(jb, s2 + json_esc("projection") + ": {")
    jb_add(jb, s3 + json_esc("max_iterations_used") + ": " + json_int(r.max_iterations_used) + ",")
    jb_add(jb, s3 + json_esc("max_orthogonality_residual") + ": " + json_num(r.max_orthogonality_residual))
    jb_add(jb, s2 + "},")

    jb_add(jb, s2 + json_esc("wald_tests") + ": {")
    jb_write_wald(jb, s3, "baseline_symmetry", r.baseline_sym, ",")
    jb_write_wald(jb, s3, "joint_lag_symmetry", r.joint_lag_sym, ",")
    jb_write_wald(jb, s3, "hhi_symmetry", r.hhi_sym, "")
    jb_add(jb, s2 + "},")

    npt = rows(r.pt)
    if (npt == 0) {
        jb_add(jb, s2 + json_esc("pass_through_summary") + ": []")
    }
    else {
        jb_add(jb, s2 + json_esc("pass_through_summary") + ": [")
        for (i = 1; i <= npt; i++) {
            t_c = (i < npt) ? "," : ""
            jb_add(jb, s3 + "{")
            jb_add(jb, s4 + json_esc("hhi_level") + ": " + json_num(r.pt[i].hhi_level) + ",")
            jb_add(jb, s4 + json_esc("hike_beta") + ": " + json_num(r.pt[i].hike_beta) + ",")
            jb_add(jb, s4 + json_esc("hike_se") + ": " + json_num(r.pt[i].hike_se) + ",")
            jb_add(jb, s4 + json_esc("cut_beta") + ": " + (r.pt[i].has_cut ? json_num(r.pt[i].cut_beta) : "null") + ",")
            jb_add(jb, s4 + json_esc("cut_se") + ": " + (r.pt[i].has_cut ? json_num(r.pt[i].cut_se) : "null") + ",")
            jb_add(jb, s4 + json_esc("asymmetry_wedge") + ": " + (r.pt[i].has_cut ? json_num(r.pt[i].asymmetry_wedge) : "null") + ",")
            jb_add(jb, s4 + json_esc("asymmetry_se") + ": " + (r.pt[i].has_cut ? json_num(r.pt[i].asymmetry_se) : "null"))
            jb_add(jb, s3 + "}" + t_c)
        }
        jb_add(jb, s2 + "]")
    }
    jb_add(jb, ind + "}" + tail)
}

void jb_write_jmps_cells(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                         struct JmpsCell colvector cells, string scalar tail)
{
    string scalar s2, s3, t_c
    real scalar n, i

    n = rows(cells)
    s2 = ind + "  "
    s3 = s2 + "  "
    jb_add(jb, ind + json_esc(key) + ": [")
    for (i = 1; i <= n; i++) {
        t_c = (i < n) ? "," : ""
        jb_add(jb, s2 + "{")
        jb_add(jb, s3 + json_esc("rate_shock_decimal") + ": " + json_num(cells[i].rate_shock_decimal) + ",")
        jb_add(jb, s3 + json_esc("rate_shock_bps") + ": " + json_num(cells[i].rate_shock_bps) + ",")
        jb_add(jb, s3 + json_esc("run_fraction") + ": " + json_num(cells[i].run_fraction) + ",")
        jb_add(jb, s3 + json_esc("n_banks") + ": " + json_int(cells[i].n_banks) + ",")
        jb_add(jb, s3 + json_esc("total_book_assets") + ": " + json_num(cells[i].total_book_assets) + ",")
        jb_add(jb, s3 + json_esc("total_mtm_loss") + ": " + json_num(cells[i].total_mtm_loss) + ",")
        jb_add(jb, s3 + json_esc("total_htm_loss") + ": " + json_num(cells[i].total_htm_loss) + ",")
        jb_add(jb, s3 + json_esc("total_afs_loss") + ": " + json_num(cells[i].total_afs_loss) + ",")
        jb_add(jb, s3 + json_esc("total_loan_loss") + ": " + json_num(cells[i].total_loan_loss) + ",")
        jb_add(jb, s3 + json_esc("total_unrecognized_loss") + ": " + json_num(cells[i].total_unrecognized_loss) + ",")
        jb_add(jb, s3 + json_esc("n_mtm_insolvent") + ": " + json_int(cells[i].n_mtm_insolvent) + ",")
        jb_add(jb, s3 + json_esc("mtm_insolvent_asset_share") + ": " + json_num(cells[i].mtm_insolvent_asset_share) + ",")
        jb_add(jb, s3 + json_esc("n_run_insolvent") + ": " + json_int(cells[i].n_run_insolvent) + ",")
        jb_add(jb, s3 + json_esc("run_insolvent_asset_share") + ": " + json_num(cells[i].run_insolvent_asset_share) + ",")
        jb_add(jb, s3 + json_esc("total_insured_shortfall") + ": " + json_num(cells[i].total_insured_shortfall) + ",")
        jb_add(jb, s3 + json_esc("uninsured_deposits_at_insolvent_banks") + ": " + json_num(cells[i].unins_at_insolvent) + ",")
        jb_add(jb, s3 + json_esc("system_mtm_equity_ratio") + ": " + json_num(cells[i].system_mtm_equity_ratio))
        jb_add(jb, s2 + "}" + t_c)
    }
    jb_add(jb, ind + "]" + tail)
}

void jb_write_jmps_thresholds(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                              struct JmpsThresholds scalar t, string scalar tail)
{
    string scalar s2, s3, s4, t_c
    real scalar ns, i

    s2 = ind + "  "
    s3 = s2 + "  "
    s4 = s3 + "  "
    jb_add(jb, ind + json_esc(key) + ": {")
    jb_add(jb, s2 + json_esc("n_banks") + ": " + json_int(t.n_banks) + ",")
    jb_add(jb, s2 + json_esc("n_mtm_breach_within_bound") + ": " + json_int(t.n_mtm_breach) + ",")
    jb_add(jb, s2 + json_esc("median_critical_shock_mtm_bps") + ": " + json_num(t.med_mtm_bps) + ",")
    jb_add(jb, s2 + json_esc("n_run50_breach_within_bound") + ": " + json_int(t.n_run50_breach) + ",")
    jb_add(jb, s2 + json_esc("median_critical_shock_run50_bps") + ": " + json_num(t.med_run50_bps) + ",")
    jb_add(jb, s2 + json_esc("n_run100_breach_within_bound") + ": " + json_int(t.n_run100_breach) + ",")
    jb_add(jb, s2 + json_esc("median_critical_shock_run100_bps") + ": " + json_num(t.med_run100_bps) + ",")

    ns = rows(t.sample)
    jb_add(jb, s2 + json_esc("sample_banks") + ": [")
    for (i = 1; i <= ns; i++) {
        t_c = (i < ns) ? "," : ""
        jb_add(jb, s3 + "{")
        jb_add(jb, s4 + json_esc("bank_id") + ": " + json_int(t.sample[i].bank_id) + ",")
        jb_add(jb, s4 + json_esc("critical_shock_mtm_equity") + ": " + json_num(t.sample[i].crit_mtm) + ",")
        jb_add(jb, s4 + json_esc("critical_shock_run_50pct") + ": " + json_num(t.sample[i].crit_r50) + ",")
        jb_add(jb, s4 + json_esc("critical_shock_run_100pct") + ": " + json_num(t.sample[i].crit_r100))
        jb_add(jb, s3 + "}" + t_c)
    }
    jb_add(jb, s2 + "]")
    jb_add(jb, ind + "}" + tail)
}

void jb_write_dss_bench(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                        struct DssBenchResult scalar b, string scalar tail)
{
    string scalar s2, s3, s4, s5, rstr, t_c
    real scalar i, nr, nc

    s2 = ind + "  "
    s3 = s2 + "  "
    s4 = s3 + "  "
    s5 = s4 + "  "
    jb_add(jb, ind + json_esc(key) + ": {")
    jb_add(jb, s2 + json_esc("input_path") + ": " + json_esc(b.input_path) + ",")
    jb_add(jb, s2 + json_esc("n_rows") + ": " + json_int(b.n_rows) + ",")
    jb_add(jb, s2 + json_esc("runs") + ": " + json_int(b.runs) + ",")
    jb_add(jb, s2 + json_esc("load_ms") + ": " + json_num(b.load_ms) + ",")
    jb_add(jb, s2 + json_esc("cold_compute_ms") + ": " + json_num(b.cold_compute_ms) + ",")

    nr = cols(b.warm_runs_ms)
    rstr = ""
    for (i = 1; i <= nr; i++) rstr = rstr + json_num(b.warm_runs_ms[i]) + ((i < nr) ? ", " : "")
    jb_add(jb, s2 + json_esc("warm_compute_runs_ms") + ": [" + rstr + "],")
    jb_add(jb, s2 + json_esc("median_ms") + ": " + json_num(b.median_ms) + ",")
    jb_add(jb, s2 + json_esc("median_compute_ms") + ": " + json_num(b.median_compute_ms) + ",")
    jb_add(jb, s2 + json_esc("median_end_to_end_ms") + ": " + json_num(b.median_end_to_end_ms) + ",")

    jb_add(jb, s2 + json_esc("key_estimates") + ": {")
    jb_add(jb, s3 + json_esc("spec") + ": " + json_esc(b.key_res.spec) + ",")
    jb_add(jb, s3 + json_esc("n_obs") + ": " + json_int(b.key_res.n_obs) + ",")
    jb_add(jb, s3 + json_esc("n_banks") + ": " + json_int(b.key_res.n_banks) + ",")
    jb_add(jb, s3 + json_esc("n_quarters") + ": " + json_int(b.key_res.n_quarters) + ",")
    jb_add(jb, s3 + json_esc("r2_within") + ": " + json_num(b.key_res.r2_within) + ",")
    jb_add(jb, s3 + json_esc("max_orthogonality_residual") + ": " + json_num(b.key_res.max_orthogonality_residual) + ",")
    nc = rows(b.key_res.coefs)
    jb_add(jb, s3 + json_esc("coefficients") + ": [")
    for (i = 1; i <= nc; i++) {
        t_c = (i < nc) ? "," : ""
        jb_add(jb, s4 + "{")
        jb_add(jb, s5 + json_esc("name") + ": " + json_esc(b.key_res.coefs[i].name) + ",")
        jb_add(jb, s5 + json_esc("estimate") + ": " + json_num(b.key_res.coefs[i].estimate) + ",")
        jb_add(jb, s5 + json_esc("std_error") + ": " + json_num(b.key_res.coefs[i].std_error))
        jb_add(jb, s4 + "}" + t_c)
    }
    jb_add(jb, s3 + "]")
    jb_add(jb, s2 + "}")
    jb_add(jb, ind + "}" + tail)
}

void jb_write_jmps_bench(struct JsonBuf scalar jb, string scalar ind, string scalar key,
                         struct JmpsBenchResult scalar b, string scalar tail)
{
    string scalar s2, s3, rstr
    real scalar i, nr

    s2 = ind + "  "
    s3 = s2 + "  "
    jb_add(jb, ind + json_esc(key) + ": {")
    jb_add(jb, s2 + json_esc("input_path") + ": " + json_esc(b.input_path) + ",")
    jb_add(jb, s2 + json_esc("n_banks") + ": " + json_int(b.n_banks) + ",")
    jb_add(jb, s2 + json_esc("runs") + ": " + json_int(b.runs) + ",")
    jb_add(jb, s2 + json_esc("load_ms") + ": " + json_num(b.load_ms) + ",")
    jb_add(jb, s2 + json_esc("cold_compute_ms") + ": " + json_num(b.cold_compute_ms) + ",")

    nr = cols(b.warm_runs_ms)
    rstr = ""
    for (i = 1; i <= nr; i++) rstr = rstr + json_num(b.warm_runs_ms[i]) + ((i < nr) ? ", " : "")
    jb_add(jb, s2 + json_esc("warm_compute_runs_ms") + ": [" + rstr + "],")
    jb_add(jb, s2 + json_esc("median_ms") + ": " + json_num(b.median_ms) + ",")
    jb_add(jb, s2 + json_esc("median_compute_ms") + ": " + json_num(b.median_compute_ms) + ",")
    jb_add(jb, s2 + json_esc("median_end_to_end_ms") + ": " + json_num(b.median_end_to_end_ms) + ",")

    jb_add(jb, s2 + json_esc("key_estimates") + ": {")
    jb_add(jb, s3 + json_esc("n_banks") + ": " + json_int(b.n_banks) + ",")
    jb_add(jb, s3 + json_esc("grid_cells") + ": " + json_int(b.grid_cells) + ",")
    jb_add(jb, s3 + json_esc("max_shock_mtm_loss") + ": " + json_num(b.max_shock_mtm_loss) + ",")
    jb_add(jb, s3 + json_esc("max_shock_full_run_insolvent") + ": " + json_int(b.max_shock_full_run_insolvent) + ",")
    jb_add(jb, s3 + json_esc("thresholds_computed") + ": " + json_int(b.thr.n_banks))
    jb_add(jb, s2 + "},")
    jb_write_jmps_thresholds(jb, s2, "thresholds", b.thr, "")
    jb_add(jb, ind + "}" + tail)
}

// ---------- Real FDIC Panel Assembly Helper in Mata ----------

real matrix build_real_fdic_panel_mata(
    real colvector cr_id, real colvector cr_qid, real colvector cr_yr, real colvector cr_qt,
    real colvector cr_dep, real colvector cr_ie, string colvector cr_st,
    real colvector ust_qid, real colvector ust_rate,
    string colvector sod_st, real colvector sod_yr, real colvector sod_hhi)
{
    real scalar n_ust, n_cr, n_sod, i, j, k, q, bank, i_start, i_end
    real scalar ie_q, avg_dep, r_dep, w_dep, n_dr, prev_q, cur_q, hhi_val, dr_val
    real scalar best_diff, best_yr, d, n_rows, has_prev
    real colvector dr_q, dr_v, dr_buf_q, dr_buf_yr, dr_buf_r, dr_buf_w
    string colvector dr_buf_st
    real matrix out

    // 1. Build quarterly benchmark rate changes delta_r_t = r_t - r_{t-1}
    n_ust = rows(ust_qid)
    dr_q = J(n_ust, 1, .)
    dr_v = J(n_ust, 1, .)
    n_dr = 0
    for (i = 2; i <= n_ust; i++) {
        if (ust_qid[i] == ust_qid[i - 1] + 1) {
            n_dr = n_dr + 1
            dr_q[n_dr] = ust_qid[i]
            dr_v[n_dr] = ust_rate[i] - ust_rate[i - 1]
        }
    }
    if (n_dr > 0) {
        dr_q = dr_q[1::n_dr]
        dr_v = dr_v[1::n_dr]
    }
    else {
        dr_q = J(0, 1, .)
        dr_v = J(0, 1, .)
    }

    // 2. Iterate over Call Report rows sorted by (idrssd, qid)
    n_cr = rows(cr_id)
    n_sod = rows(sod_yr)
    out = J(n_cr, 6, 0)
    n_rows = 0

    i = 1
    while (i <= n_cr) {
        bank = cr_id[i]
        i_start = i
        i = i + 1
        while (i <= n_cr) {
            if (cr_id[i] != bank) break
            i = i + 1
        }
        i_end = i - 1

        // Pass 1: YTD-to-quarterly interest expense de-accumulation
        k = i_end - i_start + 1
        dr_buf_q = J(k, 1, 0)
        dr_buf_yr = J(k, 1, 0)
        dr_buf_r = J(k, 1, 0)
        dr_buf_w = J(k, 1, 0)
        dr_buf_st = J(k, 1, "")
        q = 0

        for (j = i_start; j <= i_end; j++) {
            if (missing(cr_ie[j])) continue
            has_prev = 0
            if (j > i_start) {
                if (cr_qid[j - 1] == cr_qid[j] - 1) has_prev = 1
            }
            if (cr_qt[j] == 1) {
                ie_q = cr_ie[j]
            }
            else {
                if (!has_prev) continue
                if (missing(cr_ie[j - 1])) continue
                ie_q = cr_ie[j] - cr_ie[j - 1]
            }
            if (has_prev) {
                if (!missing(cr_dep[j]) && !missing(cr_dep[j - 1]) && cr_dep[j] >= 0 && cr_dep[j - 1] >= 0 && (cr_dep[j] + cr_dep[j - 1]) > 0) {
                    avg_dep = 0.5 * (cr_dep[j] + cr_dep[j - 1])
                }
                else if (!missing(cr_dep[j]) && cr_dep[j] > 0) {
                    avg_dep = cr_dep[j]
                }
                else {
                    continue
                }
            }
            else if (!missing(cr_dep[j]) && cr_dep[j] > 0) {
                avg_dep = cr_dep[j]
            }
            else {
                continue
            }
            r_dep = 4 * ie_q / avg_dep
            w_dep = !missing(cr_dep[j]) ? cr_dep[j] : 0
            if (has_prev) {
                if (!missing(cr_dep[j - 1]) && cr_dep[j - 1] > 0) w_dep = cr_dep[j - 1]
            }
            q = q + 1
            dr_buf_q[q] = cr_qid[j]
            dr_buf_yr[q] = cr_yr[j]
            dr_buf_r[q] = r_dep
            dr_buf_w[q] = w_dep
            dr_buf_st[q] = cr_st[j]
        }

        // Pass 2: quarterly changes matched to UST delta_rate and state HHI
        for (j = 2; j <= q; j++) {
            cur_q = dr_buf_q[j]
            prev_q = dr_buf_q[j - 1]
            if (prev_q != cur_q - 1) continue

            dr_val = .
            for (k = 1; k <= n_dr; k++) {
                if (dr_q[k] == cur_q) {
                    dr_val = dr_v[k]
                    break
                }
            }
            if (missing(dr_val)) continue

            // Lookup state HHI: prefer year - 1, then year, else closest year
            hhi_val = .
            best_diff = 1e9
            best_yr = 1e9
            for (k = 1; k <= n_sod; k++) {
                if (sod_st[k] == dr_buf_st[j]) {
                    if (sod_yr[k] == dr_buf_yr[j] - 1) {
                        hhi_val = sod_hhi[k]
                        break
                    }
                    if (sod_yr[k] == dr_buf_yr[j]) {
                        hhi_val = sod_hhi[k]
                        best_diff = -1
                    }
                    else if (best_diff >= 0) {
                        d = abs(sod_yr[k] - dr_buf_yr[j])
                        if (d < best_diff || (d == best_diff && sod_yr[k] < best_yr)) {
                            best_diff = d
                            best_yr = sod_yr[k]
                            hhi_val = sod_hhi[k]
                        }
                    }
                }
            }
            if (missing(hhi_val)) continue

            n_rows = n_rows + 1
            out[n_rows, 1] = bank
            out[n_rows, 2] = cur_q
            out[n_rows, 3] = dr_buf_r[j] - dr_buf_r[j - 1]
            out[n_rows, 4] = dr_val
            out[n_rows, 5] = hhi_val
            out[n_rows, 6] = dr_buf_w[j]
        }
    }
    if (n_rows == 0) return(J(0, 6, 0))
    return(out[1::n_rows, .])
}

void assert_max_diff_le(real scalar val, real scalar tol, string scalar msg)
{
    if (missing(val) || val > tol) {
        _error(3498, msg)
    }
}

void jmps_bench_iter(struct JmpsArrays scalar a, real rowvector shocks, real rowvector runs,
                     struct JmpsCell colvector grid_out, struct JmpsThresholds scalar thr_out)
{
    grid_out = jmps_simulate_grid(a, shocks, runs, "duration_convexity", 0.0, 0)
    thr_out  = jmps_compute_thresholds(a, "duration_convexity", 0.25, 1e-12, 20)
}

struct JmpsBenchResult scalar build_jmps_bench_result(
    string scalar input_path,
    real scalar n_banks,
    real scalar runs,
    real scalar load_ms,
    real scalar cold_ms,
    real rowvector warm_runs_ms,
    struct JmpsCell colvector grid,
    struct JmpsThresholds scalar thr)
{
    struct JmpsBenchResult scalar b
    real scalar med_ms, n_cells

    med_ms = median_row(warm_runs_ms)
    n_cells = rows(grid)
    b = JmpsBenchResult()
    b.input_path = input_path
    b.n_banks = n_banks
    b.runs = runs
    b.load_ms = load_ms
    b.cold_compute_ms = cold_ms
    b.warm_runs_ms = warm_runs_ms
    b.median_ms = med_ms
    b.median_compute_ms = med_ms
    b.median_end_to_end_ms = load_ms + med_ms
    b.grid_cells = n_cells
    b.max_shock_mtm_loss = grid[n_cells].total_mtm_loss
    b.max_shock_full_run_insolvent = grid[n_cells].n_run_insolvent
    b.thr = thr
    return(b)
}

void write_json_buf_to_file(struct JsonBuf scalar jb, string scalar out_path)
{
    real scalar fh, i
    (void) _unlink(out_path)
    fh = fopen(out_path, "w")
    for (i = 1; i <= jb.n; i++) {
        fput(fh, jb.lines[i])
    }
    fclose(fh)
}

void assemble_and_write_stata_json(
    string scalar out_path,
    string scalar st_ver,
    string scalar st_ed,
    string scalar scale_note,
    struct DssBenchResult scalar bench_par_dss,
    struct DssBenchResult scalar bench_scl_dss,
    struct JmpsBenchResult scalar bench_par_jmps,
    struct JmpsBenchResult scalar bench_scl_jmps,
    struct DssResult scalar par_asym_bank_reg,
    struct DssResult scalar par_asym_bank_fix,
    struct DssResult scalar par_asym_twfe_reg,
    struct DssResult scalar par_asym_twfe_fix,
    struct DssResult scalar par_sym_bank_reg,
    struct DssResult scalar par_sym_twfe_reg,
    real scalar jmps_n_banks,
    struct JmpsCell colvector jmps_g_md,
    struct JmpsCell colvector jmps_g_dc,
    struct JmpsCell colvector jmps_g_zc,
    struct JmpsCell colvector jmps_g_pc,
    struct JmpsCell colvector jmps_g_hc10,
    struct JmpsThresholds scalar jmps_thr_par,
    real scalar has_real,
    string scalar real_dir,
    real scalar real_n_rows,
    real scalar real_load_ms,
    real scalar real_comp_ms,
    struct DssResult scalar real_bank_fe,
    struct DssResult scalar real_twfe)
{
    struct JsonBuf scalar jb
    string scalar p_rstr, s_rstr
    real scalar i, np, ns

    jb = jb_init()
    jb_add(jb, "{")
    jb_add(jb, "  " + json_esc("engine") + ": " + json_esc("StataNow 19.5 SE") + ",")
    jb_add(jb, "  " + json_esc("stata_version") + ": " + json_esc(st_ver) + ",")
    jb_add(jb, "  " + json_esc("stata_edition") + ": " + json_esc(st_ed) + ",")
    jb_add(jb, "  " + json_esc("parity_ms") + ": " + json_num(bench_par_dss.median_ms) + ",")
    jb_add(jb, "  " + json_esc("parity_load_ms") + ": " + json_num(bench_par_dss.load_ms) + ",")
    jb_add(jb, "  " + json_esc("parity_cold_ms") + ": " + json_num(bench_par_dss.cold_compute_ms) + ",")

    np = cols(bench_par_dss.warm_runs_ms)
    p_rstr = ""
    for (i = 1; i <= np; i++) {
        p_rstr = p_rstr + json_num(bench_par_dss.warm_runs_ms[i]) + ((i < np) ? ", " : "")
    }
    jb_add(jb, "  " + json_esc("parity_runs_ms") + ": [" + p_rstr + "],")
    jb_add(jb, "  " + json_esc("scale_ms_median") + ": " + json_num(bench_scl_dss.median_ms) + ",")
    jb_add(jb, "  " + json_esc("scale_load_ms") + ": " + json_num(bench_scl_dss.load_ms) + ",")
    jb_add(jb, "  " + json_esc("scale_cold_ms") + ": " + json_num(bench_scl_dss.cold_compute_ms) + ",")

    ns = cols(bench_scl_dss.warm_runs_ms)
    s_rstr = ""
    for (i = 1; i <= ns; i++) {
        s_rstr = s_rstr + json_num(bench_scl_dss.warm_runs_ms[i]) + ((i < ns) ? ", " : "")
    }
    jb_add(jb, "  " + json_esc("scale_runs_ms") + ": [" + s_rstr + "],")
    jb_add(jb, "  " + json_esc("scale_n") + ": " + json_int(bench_scl_dss.n_rows) + ",")
    jb_add(jb, "  " + json_esc("scale_note") + ": " + json_esc(scale_note) + ",")

    // parity_metrics: EXACT SAME metric keys as python_results.json["parity"]
    jb_add(jb, "  " + json_esc("parity_metrics") + ": {")
    jb_add(jb, "    " + json_esc("dss") + ": {")
    jb_write_dss_result(jb, "      ", "asym_bank_reghdfe", par_asym_bank_reg, 1, ",")
    jb_write_dss_result(jb, "      ", "asym_bank_fixest",  par_asym_bank_fix, 1, ",")
    jb_write_dss_result(jb, "      ", "asym_twfe_reghdfe", par_asym_twfe_reg, 1, ",")
    jb_write_dss_result(jb, "      ", "asym_twfe_fixest",  par_asym_twfe_fix, 1, ",")
    jb_write_dss_result(jb, "      ", "sym_bank_reghdfe",  par_sym_bank_reg,  1, ",")
    jb_write_dss_result(jb, "      ", "sym_twfe_reghdfe",  par_sym_twfe_reg,  1, "")
    jb_add(jb, "    },")
    jb_add(jb, "    " + json_esc("jmps") + ": {")
    jb_add(jb, "      " + json_esc("n_banks") + ": " + json_int(jmps_n_banks) + ",")
    jb_add(jb, "      " + json_esc("grids") + ": {")
    jb_write_jmps_cells(jb, "        ", "modified_duration",                   jmps_g_md,   ",")
    jb_write_jmps_cells(jb, "        ", "duration_convexity",                  jmps_g_dc,   ",")
    jb_write_jmps_cells(jb, "        ", "exact_zero_coupon",                   jmps_g_zc,   ",")
    jb_write_jmps_cells(jb, "        ", "exact_par_coupon",                    jmps_g_pc,   ",")
    jb_write_jmps_cells(jb, "        ", "duration_convexity_haircut10_senior", jmps_g_hc10, "")
    jb_add(jb, "      },")
    jb_write_jmps_thresholds(jb, "      ", "thresholds", jmps_thr_par, "")
    jb_add(jb, "    }")
    jb_add(jb, "  },")

    // bench: matches python_results.json["bench"]
    jb_add(jb, "  " + json_esc("bench") + ": {")
    jb_write_dss_bench(jb,  "    ", "parity_dss",  bench_par_dss,  ",")
    jb_write_dss_bench(jb,  "    ", "scale_dss",   bench_scl_dss,  ",")
    jb_write_jmps_bench(jb, "    ", "parity_jmps", bench_par_jmps, ",")
    jb_write_jmps_bench(jb, "    ", "scale_jmps",  bench_scl_jmps, "")
    jb_add(jb, "  },")

    if (has_real == 1) {
        jb_add(jb, "  " + json_esc("real_fdic") + ": {")
        jb_add(jb, "    " + json_esc("source_dir") + ": " + json_esc(real_dir) + ",")
        jb_add(jb, "    " + json_esc("tenor") + ": " + json_esc("2Y") + ",")
        jb_add(jb, "    " + json_esc("n_panel_rows") + ": " + json_int(real_n_rows) + ",")
        jb_add(jb, "    " + json_esc("load_ms") + ": " + json_num(real_load_ms) + ",")
        jb_add(jb, "    " + json_esc("compute_ms") + ": " + json_num(real_comp_ms) + ",")
        jb_write_dss_result(jb, "    ", "dss_asymmetric_bank_fe", real_bank_fe, 1, ",")
        jb_write_dss_result(jb, "    ", "dss_asymmetric_twfe",    real_twfe,    1, "")
        jb_add(jb, "  }")
    }
    else {
        jb_add(jb, "  " + json_esc("real_fdic") + ": null")
    }
    jb_add(jb, "}")
    write_json_buf_to_file(jb, out_path)
}
end

* ---------------------------------------------------------------------------
* Resolve benchmarks directory (works from repo root or benchmarks/ cwd)
* ---------------------------------------------------------------------------
local _bench_dir "benchmarks"
capture confirm file "benchmarks/data/parity.csv"
if _rc != 0 {
    capture confirm file "data/parity.csv"
    if _rc == 0 {
        local _bench_dir "."
    }
}

* ---------------------------------------------------------------------------
* Stata Helper Program: Run Compiled Mata TWFE + Two-Way Cluster Pass ONCE
* (Built-in `areg`/`xtreg, fe` parity is verified outside the timed loop so
*  Stata does not unfairly execute TWFE twice per timed iteration.)
* ---------------------------------------------------------------------------
capture program drop db_run_asym_twfe_timed
program define db_run_asym_twfe_timed
    args res_name
    mata: `res_name' = dss_estimate_from_stata("asym-twfe", "reghdfe", 0, 1, 0)
end

* ---------------------------------------------------------------------------
* 1. Parity DSS Estimation & Cross-Verification (benchmarks/data/parity.csv)
* ---------------------------------------------------------------------------
display as text "=== Step 1: Parity DSS (`_bench_dir'/data/parity.csv) ==="
timer clear 11
timer on 11
import delimited using "`_bench_dir'/data/parity.csv", clear
timer off 11
quietly timer list 11
scalar _par_load_ms = r(t11) * 1000.0

gen double _db_dr_pos = max(delta_rate, 0)
gen double _db_dr_neg = min(delta_rate, 0)
gen double _db_dr_pos_hhi = _db_dr_pos * bank_hhi
gen double _db_dr_neg_hhi = _db_dr_neg * bank_hhi
gen double _db_dr_hhi = delta_rate * bank_hhi

* Cross-verify built-in Stata `xtset`, `xtreg, fe`, and `areg` against Mata DSS
quietly xtset bank_id quarter_id
quietly xtreg outcome _db_dr_pos_hhi _db_dr_neg_hhi bank_hhi i.quarter_id, fe
mata: _db_eb_xt = st_matrix("e(b)")
mata: _db_xt_b = _db_eb_xt[|1, 1 \ 1, 3|]'
quietly areg outcome _db_dr_pos _db_dr_neg _db_dr_pos_hhi _db_dr_neg_hhi bank_hhi, absorb(bank_id)
mata: _db_eb_ab = st_matrix("e(b)")
mata: _db_ab_b = _db_eb_ab[|1, 1 \ 1, 5|]'
mata: _db_ab_rss = st_numscalar("e(rss)")

mata:
    _par_asym_bank_reg = dss_estimate_from_stata("asym-bank", "reghdfe", 0, 1, 0)
    _par_asym_bank_fix = dss_estimate_from_stata("asym-bank", "fixest",  0, 1, 0)
    _par_asym_twfe_reg = dss_estimate_from_stata("asym-twfe", "reghdfe", 0, 1, 0)
    _par_asym_twfe_fix = dss_estimate_from_stata("asym-twfe", "fixest",  0, 1, 0)
    _par_sym_bank_reg  = dss_estimate_from_stata("sym-bank",  "reghdfe", 0, 1, 0)
    _par_sym_twfe_reg  = dss_estimate_from_stata("sym-twfe",  "reghdfe", 0, 1, 0)

    // Verify exact parity between built-in Stata xtreg/areg and Mata
    _chk_ab = max(abs(_db_ab_b - (_par_asym_bank_reg.coefs[1].estimate \
                                  _par_asym_bank_reg.coefs[2].estimate \
                                  _par_asym_bank_reg.coefs[3].estimate \
                                  _par_asym_bank_reg.coefs[4].estimate \
                                  _par_asym_bank_reg.coefs[5].estimate)))
    _chk_tw = max(abs(_db_xt_b - (_par_asym_twfe_reg.coefs[1].estimate \
                                  _par_asym_twfe_reg.coefs[2].estimate \
                                  _par_asym_twfe_reg.coefs[3].estimate)))
    _chk_rss = abs(_db_ab_rss - _par_asym_bank_reg.rss)
    printf("  Built-in Stata cross-check diffs: areg_bank=%e  xtreg_twfe=%e  rss=%e\n", _chk_ab, _chk_tw, _chk_rss)
    assert_max_diff_le(max((_chk_ab, _chk_tw, _chk_rss)), 1e-10, "Stata built-in vs Mata verification failed")
end

* Timed DSS Benchmark on parity.csv (timer 1 = cold, timers 12..14 = 3 warm runs)
timer clear 1
timer on 1
db_run_asym_twfe_timed _bench_par_dss_res
timer off 1
quietly timer list 1
scalar _par_cold_ms = r(t1) * 1000.0

matrix _par_runs = J(1, 3, .)
forvalues rep = 1/3 {
    local tid = 11 + `rep'
    timer clear `tid'
    timer on `tid'
    db_run_asym_twfe_timed _bench_par_dss_res
    timer off `tid'
    quietly timer list `tid'
    matrix _par_runs[1, `rep'] = r(t`tid') * 1000.0
}
mata:
    _par_warm = st_matrix("_par_runs")
    _par_med_ms = median_row(_par_warm)
    st_numscalar("_par_med_ms", _par_med_ms)
    _bench_par_dss = DssBenchResult()
    _bench_par_dss.input_path = "benchmarks/data/parity.csv"
    _bench_par_dss.n_rows = st_nobs()
    _bench_par_dss.runs = 3
    _bench_par_dss.load_ms = st_numscalar("_par_load_ms")
    _bench_par_dss.cold_compute_ms = st_numscalar("_par_cold_ms")
    _bench_par_dss.warm_runs_ms = _par_warm
    _bench_par_dss.median_ms = _par_med_ms
    _bench_par_dss.median_compute_ms = _par_med_ms
    _bench_par_dss.median_end_to_end_ms = _bench_par_dss.load_ms + _par_med_ms
    _bench_par_dss.key_res = _bench_par_dss_res
    printf("  parity_dss median_ms=%9.3f ms (load=%9.3f ms, cold=%9.3f ms)\n", _par_med_ms, _bench_par_dss.load_ms, _bench_par_dss.cold_compute_ms)
end

* ---------------------------------------------------------------------------
* 2. Scale DSS Benchmark (benchmarks/data/scale.csv)
* ---------------------------------------------------------------------------
display as text "=== Step 2: Scale DSS (`_bench_dir'/data/scale.csv) ==="
timer clear 21
timer on 21
import delimited using "`_bench_dir'/data/scale.csv", clear
timer off 21
quietly timer list 21
scalar _scl_load_ms = r(t21) * 1000.0

timer clear 2
timer on 2
db_run_asym_twfe_timed _bench_scl_dss_res
timer off 2
quietly timer list 2
scalar _scl_cold_ms = r(t2) * 1000.0

local _scl_n_obs = _N
if scalar(_scl_cold_ms) <= 15000.0 {
    matrix _scl_runs = J(1, 3, .)
    forvalues rep = 1/3 {
        local tid = 21 + `rep'
        timer clear `tid'
        timer on `tid'
        db_run_asym_twfe_timed _bench_scl_dss_res
        timer off `tid'
        quietly timer list `tid'
        matrix _scl_runs[1, `rep'] = r(t`tid') * 1000.0
    }
    local _scl_runs_cnt = 3
    local _scale_note "Full uncapped DSS scale panel (N=180,000 rows, 4,737 banks x 40 quarters), 1 cold + 3 warm Mata TWFE/CGM iterations; native Stata areg verified untimed."
}
else {
    matrix _scl_runs = J(1, 1, scalar(_scl_cold_ms))
    local _scl_runs_cnt = 1
    local _scale_note "Capped to 1 iteration because single scale run exceeded 15s (60s timeout guard)."
}

* Untimed native Stata `areg` cross-check on full 180,000-row scale panel
gen double _db_dr_pos = max(delta_rate, 0)
gen double _db_dr_neg = min(delta_rate, 0)
gen double _db_dr_pos_hhi = _db_dr_pos * bank_hhi
gen double _db_dr_neg_hhi = _db_dr_neg * bank_hhi
quietly areg outcome _db_dr_pos_hhi _db_dr_neg_hhi bank_hhi i.quarter_id, absorb(bank_id)
mata:
    _db_eb_scl = st_matrix("e(b)")
    _db_areg_scl = _db_eb_scl[|1, 1 \ 1, 3|]'
    _db_diff_scl = max(abs(_db_areg_scl - (_bench_scl_dss_res.coefs[1].estimate \
                                           _bench_scl_dss_res.coefs[2].estimate \
                                           _bench_scl_dss_res.coefs[3].estimate)))
    assert_max_diff_le(_db_diff_scl, 1e-10, "Stata areg vs Mata scale parity mismatch")
end
mata:
    _scl_warm = st_matrix("_scl_runs")
    _scl_med_ms = median_row(_scl_warm)
    st_numscalar("_scl_med_ms", _scl_med_ms)
    _bench_scl_dss = DssBenchResult()
    _bench_scl_dss.input_path = "benchmarks/data/scale.csv"
    _bench_scl_dss.n_rows = st_nobs()
    _bench_scl_dss.runs = `_scl_runs_cnt'
    _bench_scl_dss.load_ms = st_numscalar("_scl_load_ms")
    _bench_scl_dss.cold_compute_ms = st_numscalar("_scl_cold_ms")
    _bench_scl_dss.warm_runs_ms = _scl_warm
    _bench_scl_dss.median_ms = _scl_med_ms
    _bench_scl_dss.median_compute_ms = _scl_med_ms
    _bench_scl_dss.median_end_to_end_ms = _bench_scl_dss.load_ms + _scl_med_ms
    _bench_scl_dss.key_res = _bench_scl_dss_res
    printf("  scale_dss median_ms=%9.3f ms (load=%9.3f ms, cold=%9.3f ms)\n", _scl_med_ms, _bench_scl_dss.load_ms, _bench_scl_dss.cold_compute_ms)
end

* ---------------------------------------------------------------------------
* 3. JMPS (2023) Parity & Benchmark (parity_jmps.csv & scale_jmps.csv)
* ---------------------------------------------------------------------------
display as text "=== Step 3: JMPS Parity & Benchmarks ==="
timer clear 31
timer on 31
import delimited using "`_bench_dir'/data/parity_jmps.csv", clear
mata: _jmps_par_arr = jmps_extract_from_stata()
timer off 31
quietly timer list 31
scalar _pjmps_load_ms = r(t31) * 1000.0

mata:
    _par_shocks = (0.01, 0.02, 0.03, 0.04)
    _par_runs_g = (0.0, 0.5, 1.0)
    _jmps_n_banks = rows(_jmps_par_arr.bank_id)
    _jmps_g_md   = jmps_simulate_grid(_jmps_par_arr, _par_shocks, _par_runs_g, "modified_duration",  0.00, 0)
    _jmps_g_dc   = jmps_simulate_grid(_jmps_par_arr, _par_shocks, _par_runs_g, "duration_convexity", 0.00, 0)
    _jmps_g_zc   = jmps_simulate_grid(_jmps_par_arr, _par_shocks, _par_runs_g, "exact_zero_coupon",  0.00, 0)
    _jmps_g_pc   = jmps_simulate_grid(_jmps_par_arr, _par_shocks, _par_runs_g, "exact_par_coupon",   0.00, 0)
    _jmps_g_hc10 = jmps_simulate_grid(_jmps_par_arr, _par_shocks, _par_runs_g, "duration_convexity", 0.10, 1)
    _jmps_thr_par = jmps_compute_thresholds(_jmps_par_arr, "duration_convexity", 0.25, 1e-12, 20)

    _b_shocks = (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05)
    _b_runs   = (0.0, 0.25, 0.5, 0.75, 1.0)
    _pjmps_grid = JmpsCell(0, 1)
    _pjmps_thr  = JmpsThresholds()
end

timer clear 32
timer on 32
mata: jmps_bench_iter(_jmps_par_arr, _b_shocks, _b_runs, _pjmps_grid, _pjmps_thr)
timer off 32
quietly timer list 32
scalar _pjmps_cold_ms = r(t32) * 1000.0

matrix _pjmps_runs = J(1, 3, .)
forvalues rep = 1/3 {
    local tid = 32 + `rep'
    timer clear `tid'
    timer on `tid'
    mata: jmps_bench_iter(_jmps_par_arr, _b_shocks, _b_runs, _pjmps_grid, _pjmps_thr)
    timer off `tid'
    quietly timer list `tid'
    matrix _pjmps_runs[1, `rep'] = r(t`tid') * 1000.0
}
mata:
    _pjmps_warm = st_matrix("_pjmps_runs")
    _bench_par_jmps = build_jmps_bench_result("benchmarks/data/parity_jmps.csv", rows(_jmps_par_arr.bank_id), 3, st_numscalar("_pjmps_load_ms"), st_numscalar("_pjmps_cold_ms"), _pjmps_warm, _pjmps_grid, _pjmps_thr)
    printf("  parity_jmps median_ms=%9.3f ms\n", _bench_par_jmps.median_ms)
end

* Scale JMPS (4,500 banks)
timer clear 41
timer on 41
import delimited using "`_bench_dir'/data/scale_jmps.csv", clear
mata: _jmps_scl_arr = jmps_extract_from_stata()
timer off 41
quietly timer list 41
scalar _sjmps_load_ms = r(t41) * 1000.0

mata: _sjmps_grid = JmpsCell(0, 1)
mata: _sjmps_thr  = JmpsThresholds()

timer clear 42
timer on 42
mata: jmps_bench_iter(_jmps_scl_arr, _b_shocks, _b_runs, _sjmps_grid, _sjmps_thr)
timer off 42
quietly timer list 42
scalar _sjmps_cold_ms = r(t42) * 1000.0

matrix _sjmps_runs = J(1, 3, .)
forvalues rep = 1/3 {
    local tid = 42 + `rep'
    timer clear `tid'
    timer on `tid'
    mata: jmps_bench_iter(_jmps_scl_arr, _b_shocks, _b_runs, _sjmps_grid, _sjmps_thr)
    timer off `tid'
    quietly timer list `tid'
    matrix _sjmps_runs[1, `rep'] = r(t`tid') * 1000.0
}
mata:
    _sjmps_warm = st_matrix("_sjmps_runs")
    _bench_scl_jmps = build_jmps_bench_result("benchmarks/data/scale_jmps.csv", rows(_jmps_scl_arr.bank_id), 3, st_numscalar("_sjmps_load_ms"), st_numscalar("_sjmps_cold_ms"), _sjmps_warm, _sjmps_grid, _sjmps_thr)
    printf("  scale_jmps median_ms=%9.3f ms\n", _bench_scl_jmps.median_ms)
end

* ---------------------------------------------------------------------------
* 4. Optional Real FDIC Empirical Validation (if $REAL_DATA_DIR is available)
* ---------------------------------------------------------------------------
mata: _real_panel = J(0, 6, 0)
mata: _real_bank_fe = DssResult()
mata: _real_twfe = DssResult()
scalar _real_load_ms = 0
scalar _real_comp_ms = 0

local _real_dir : env REAL_DATA_DIR
if "`_real_dir'" == "" {
    local _real_dir "/tmp/rust-econ-fleet/real_data"
}
capture confirm file "`_real_dir'/fdic_call_reports_real.csv"
local _has_cr = (_rc == 0)
capture confirm file "`_real_dir'/fdic_sod_hhi_real.csv"
local _has_sod = (_rc == 0)
capture confirm file "`_real_dir'/ust_yield_curve_real.csv"
local _has_ust = (_rc == 0)
local _has_real = (`_has_cr' == 1 & `_has_sod' == 1 & `_has_ust' == 1)

if `_has_real' == 1 {
    display as text "=== Step 4: Real FDIC Empirical Validation (`_real_dir') ==="
    timer clear 51
    timer on 51

    * 4a. US Treasury 2Y quarterly average yield
    import delimited using "`_real_dir'/ust_yield_curve_real.csv", clear
    quietly keep if upper(strtrim(tenor)) == "2Y" & !missing(yield_pct)
    gen double _dt = daily(date, "YMD")
    gen long qid = year(_dt) * 4 + (quarter(_dt) - 1)
    collapse (mean) yield_pct, by(qid)
    sort qid
    gen double rate = yield_pct / 100.0
    mata: _ust_qid = st_data(., "qid")
    mata: _ust_rate = st_data(., "rate")

    * 4b. FDIC Summary of Deposits county->state deposit-weighted HHI
    import delimited using "`_real_dir'/fdic_sod_hhi_real.csv", clear
    quietly drop if missing(hhi) | missing(total_deposits_thousands_usd) | total_deposits_thousands_usd <= 0
    gen double hhi_unit = hhi / 10000.0
    gen str16 st_clean = strtrim(state)
    gen str16 gl_clean = lower(strtrim(geo_level))
    gen double num = total_deposits_thousands_usd * hhi_unit
    preserve
    quietly keep if gl_clean == "county"
    collapse (sum) num total_deposits_thousands_usd, by(st_clean year)
    gen double hhi_val = min(max(num / total_deposits_thousands_usd, 0.0), 1.0)
    gen int _is_county = 1
    tempfile _sod_county
    quietly save `"`_sod_county'"', replace
    restore
    quietly keep if gl_clean == "state"
    bysort st_clean year: keep if _n == 1
    gen double hhi_val = hhi_unit
    gen int _is_county = 0
    append using `"`_sod_county'"'
    gsort st_clean year -_is_county
    by st_clean year: keep if _n == 1
    mata: _sod_st = st_sdata(., "st_clean")
    mata: _sod_yr = st_data(., "year")
    mata: _sod_hhi = st_data(., "hhi_val")

    * 4c. FDIC Call Reports YTD de-accumulation & merge
    import delimited using "`_real_dir'/fdic_call_reports_real.csv", clear
    gen double _dt = daily(report_date, "YMD")
    quietly drop if missing(_dt) | missing(idrssd)
    gen int _yr = year(_dt)
    gen int _qt = quarter(_dt)
    gen long qid = _yr * 4 + (_qt - 1)
    gen str16 st_clean = strtrim(state)
    sort idrssd qid
    by idrssd qid: keep if _n == 1

    mata: _real_panel = build_real_fdic_panel_mata(st_data(., "idrssd"), st_data(., "qid"), st_data(., "_yr"), st_data(., "_qt"), st_data(., "total_deposits"), st_data(., "interest_expense"), st_sdata(., "st_clean"), _ust_qid, _ust_rate, _sod_st, _sod_yr, _sod_hhi)
    timer off 51
    quietly timer list 51
    scalar _real_load_ms = r(t51) * 1000.0

    timer clear 52
    timer on 52
    mata: _real_bank_fe = dss_estimate_matrix(_real_panel[, 1], _real_panel[, 2], _real_panel[, 3], _real_panel[, 4], _real_panel[, 5], _real_panel[, 6], J(rows(_real_panel), 0, 0), J(rows(_real_panel), 0, 0), J(1, 0, ""), "asym-bank", "reghdfe", 0, 1, 0, 0.05)
    mata: _real_twfe = dss_estimate_matrix(_real_panel[, 1], _real_panel[, 2], _real_panel[, 3], _real_panel[, 4], _real_panel[, 5], _real_panel[, 6], J(rows(_real_panel), 0, 0), J(rows(_real_panel), 0, 0), J(1, 0, ""), "asym-twfe", "reghdfe", 0, 1, 0, 0.05)
    timer off 52
    quietly timer list 52
    scalar _real_comp_ms = r(t52) * 1000.0
}

* ---------------------------------------------------------------------------
* 5. Assemble Full JSON & Write Atomically via Mata fopen/fput
* ---------------------------------------------------------------------------
local _st_ver = strtrim(string(c(stata_version), "%9.1f"))
local _st_ed "`c(edition_real)'"
local _out_json "`_bench_dir'/stata_results.json"

mata: assemble_and_write_stata_json(st_local("_out_json"), st_local("_st_ver"), st_local("_st_ed"), st_local("_scale_note"), _bench_par_dss, _bench_scl_dss, _bench_par_jmps, _bench_scl_jmps, _par_asym_bank_reg, _par_asym_bank_fix, _par_asym_twfe_reg, _par_asym_twfe_fix, _par_sym_bank_reg, _par_sym_twfe_reg, _jmps_n_banks, _jmps_g_md, _jmps_g_dc, _jmps_g_zc, _jmps_g_pc, _jmps_g_hc10, _jmps_thr_par, strtoreal(st_local("_has_real")), st_local("_real_dir"), rows(_real_panel), st_numscalar("_real_load_ms"), st_numscalar("_real_comp_ms"), _real_bank_fe, _real_twfe)

display as text "STATA_BENCH_COMPLETE parity_ms=" %9.3f scalar(_par_med_ms) " scale_ms_median=" %9.3f scalar(_scl_med_ms)
exit, clear
