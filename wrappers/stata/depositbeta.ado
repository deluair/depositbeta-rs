*! version 0.1.0  29dec2026
*! depositbeta -- Zero-dependency Stata wrapper for the depositbeta-rs Rust CLI
*!
*! Calls the compiled pure-Rust `depositbeta` binary via temporary CSV + `shell`,
*! parses the IEEE-754 JSON output in built-in Mata (zero SSC packages required),
*! and posts estimation results directly into Stata `e()` (DSS pass-through) or
*! `r()` (JMPS bank run solvency stress testing).
*!
*! DSS (2017/2021) pass-through estimation (e-class):
*!   depositbeta depvar delta_rate bank_hhi [if] [in] [aw fw pw], ///
*!       bank(varname) quarter(varname) ///
*!       [spec(string) vcov(string) lags(varlist) controls(varlist) ///
*!        nohhi ap threads(integer 0) bin(string) noheader]
*!
*! JMPS (2023) bank run solvency grid (r-class):
*!   depositbeta jmps [if] [in], ///
*!       [using(string) pricing(string) haircut(real 0) ///
*!        shocks(string) runs(string) senior threads(integer 0) ///
*!        bin(string) noheader]

program define depositbeta
    version 16.0
    gettoken first rest : 0, parse(" ,")
    if `"`first'"' == "jmps" {
        _depositbeta_jmps `rest'
        exit
    }
    _depositbeta_dss `0'
end

* ---------------------------------------------------------------------------
* Binary auto-discovery helper
* ---------------------------------------------------------------------------
program define _depositbeta_find_bin, rclass
    version 16.0
    syntax [, Bin(string)]

    if `"`bin'"' != "" {
        confirm file `"`bin'"'
        return local bin `"`bin'"'
        exit
    }

    local env_bin : environment DEPOSITBETA_BIN
    if `"`env_bin'"' != "" {
        capture confirm file `"`env_bin'"'
        if _rc == 0 {
            return local bin `"`env_bin'"'
            exit
        }
    }

    local ext = cond(c(os) == "Windows", ".exe", "")
    local cargo_t : environment CARGO_TARGET_DIR
    if `"`cargo_t'"' != "" {
        foreach prof in release debug {
            foreach nm in depositbeta depositbeta-cli {
                local cand `"`cargo_t'/`prof'/`nm'`ext'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin `"`cand'"'
                    exit
                }
            }
        }
    }

    foreach d in "target" "../target" "../../target" {
        foreach prof in release debug {
            foreach nm in depositbeta depositbeta-cli {
                local cand `"`d'/`prof'/`nm'`ext'"'
                capture confirm file `"`cand'"'
                if _rc == 0 {
                    return local bin `"`cand'"'
                    exit
                }
            }
        }
    }

    return local bin "depositbeta`ext'"
end

* ---------------------------------------------------------------------------
* DSS (2017/2021) deposit-channel pass-through estimator (e-class)
* ---------------------------------------------------------------------------
program define _depositbeta_dss, eclass
    version 16.0
    syntax varlist(min=3 max=3 numeric) [if] [in] [aweight fweight pweight], ///
        Bank(varname numeric) Quarter(varname numeric) ///
        [Spec(string) Vcov(string) Lags(varlist numeric) Controls(varlist numeric) ///
         NOHHI AP Threads(integer 0) Bin(string) NOHeader]

    tokenize `varlist'
    local depvar "`1'"
    local drvar  "`2'"
    local hhivar "`3'"

    if `"`spec'"' == "" local spec "asym-twfe"
    if !inlist(`"`spec'"', "sym-bank", "asym-bank", "sym-twfe", "asym-twfe", "asym-twfe-bank") {
        di as err `"invalid spec(`spec'): expected sym-bank|asym-bank|sym-twfe|asym-twfe|asym-twfe-bank"'
        exit 198
    }

    if `"`vcov'"' == "" local vcov "reghdfe"
    if !inlist(`"`vcov'"', "reghdfe", "fixest", "asymptotic") {
        di as err `"invalid vcov(`vcov'): expected reghdfe|fixest|asymptotic"'
        exit 198
    }

    if `threads' < 0 {
        di as err "threads() must be a non-negative integer"
        exit 198
    }

    marksample touse
    markout `touse' `bank' `quarter' `lags' `controls'

    tempvar wvar
    local has_weight = 0
    if `"`weight'"' != "" {
        quietly generate double `wvar' `exp' if `touse'
        markout `touse' `wvar'
        local has_weight = 1
    }

    quietly count if `touse'
    if r(N) == 0 {
        error 2000
    }

    _depositbeta_find_bin, bin(`"`bin'"')
    local binpath `"`r(bin)'"'

    tempfile incsv outjson

    preserve
    quietly keep if `touse'

    tempvar c_bank c_qtr c_out c_dr c_hhi
    quietly generate double `c_bank' = `bank'
    quietly generate double `c_qtr'  = `quarter'
    quietly generate double `c_out'  = `depvar'
    quietly generate double `c_dr'   = `drvar'
    quietly generate double `c_hhi'  = `hhivar'
    local keep_tvars "`c_bank' `c_qtr' `c_out' `c_dr' `c_hhi'"

    if `has_weight' {
        tempvar c_w
        quietly generate double `c_w' = `wvar'
        local keep_tvars "`keep_tvars' `c_w'"
    }

    local n_lags = 0
    local lag_tvars ""
    foreach lv of local lags {
        local ++n_lags
        tempvar c_l`n_lags'
        quietly generate double `c_l`n_lags'' = `lv'
        local lag_tvars "`lag_tvars' `c_l`n_lags''"
        local keep_tvars "`keep_tvars' `c_l`n_lags''"
    }

    local n_ctrls = 0
    local ctrl_tvars ""
    local ctrl_names ""
    foreach cv of local controls {
        local ++n_ctrls
        tempvar c_k`n_ctrls'
        quietly generate double `c_k`n_ctrls'' = `cv'
        local ctrl_tvars "`ctrl_tvars' `c_k`n_ctrls''"
        local ctrl_names "`ctrl_names' `cv'"
        local keep_tvars "`keep_tvars' `c_k`n_ctrls''"
    }

    keep `keep_tvars'
    rename `c_bank' bank_id
    rename `c_qtr'  quarter_id
    rename `c_out'  outcome
    rename `c_dr'   delta_rate
    rename `c_hhi'  bank_hhi
    format %-20.0f bank_id quarter_id
    format %-25.17g outcome delta_rate bank_hhi

    if `has_weight' {
        rename `c_w' weight
        format %-25.17g weight
    }

    forvalues j = 1/`n_lags' {
        local tv : word `j' of `lag_tvars'
        rename `tv' delta_rate_lag`j'
        format %-25.17g delta_rate_lag`j'
    }

    forvalues j = 1/`n_ctrls' {
        local tv : word `j' of `ctrl_tvars'
        local cn : word `j' of `ctrl_names'
        local cshort = substr("`cn'", 1, 27)
        capture confirm new variable ctrl_`cshort'
        if _rc != 0 {
            local cshort "c`j'"
        }
        rename `tv' ctrl_`cshort'
        format %-25.17g ctrl_`cshort'
    }

    quietly export delimited using `"`incsv'"', delimiter(",") replace
    restore

    local cmd `""`binpath'" estimate --input "`incsv'" --output "`outjson'" --spec `spec' --vcov `vcov' --lags `n_lags' --vcov-matrix"'
    if `has_weight' local cmd `"`cmd' --weighted"'
    if "`nohhi'" != "" local cmd `"`cmd' --no-hhi-main"'
    if "`ap'" != "" local cmd `"`cmd' --ap"'
    if `threads' > 0 local cmd `"`cmd' --threads `threads'"'
    local cmd `"`cmd' --quiet"'

    quietly shell `cmd'

    capture confirm file `"`outjson'"'
    if _rc != 0 {
        capture erase `"`incsv'"'
        di as err `"depositbeta CLI failed to produce output JSON (binary: `binpath')"'
        di as err "Build with `cargo build --release` or pass bin(/path/to/depositbeta)."
        exit 601
    }

    tempname b V ct pt
    local has_pt = 0
    local vcov_full = 0

    mata: _db_parse_dss_json(`"`outjson'"', "`b'", "`V'", "`ct'", "`pt'")

    capture erase `"`incsv'"'
    capture erase `"`outjson'"'

    local n_obs = round(`s_n_obs')
    local df_r  = round(`s_inf_df')

    if `df_r' > 0 {
        ereturn post `b' `V', esample(`touse') obs(`n_obs') dof(`df_r')
    }
    else {
        ereturn post `b' `V', esample(`touse') obs(`n_obs')
    }

    ereturn scalar N                       = `s_n_obs'
    ereturn scalar dropped_singletons      = `s_dropped'
    ereturn scalar n_banks                 = `s_n_banks'
    ereturn scalar n_quarters              = `s_n_quarters'
    ereturn scalar connected_components    = `s_n_comp'
    ereturn scalar df_a                    = `s_k_fe'
    ereturn scalar df_r                    = `s_inf_df'
    ereturn scalar r2                      = `s_r2_full'
    ereturn scalar r2_within               = `s_r2_within'
    ereturn scalar r2_within_a             = `s_adj_r2_within'
    ereturn scalar rss                     = `s_rss'
    ereturn scalar n_bank_clusters         = `s_n_bank_cl'
    ereturn scalar n_time_clusters         = `s_n_time_cl'
    ereturn scalar n_intersection_clusters = `s_n_int_cl'
    ereturn scalar dof_multiplier          = `s_dof_mult'
    ereturn scalar min_eigenvalue_raw      = `s_min_eval'
    ereturn scalar psd_projected           = `s_psd_proj'
    ereturn scalar vcov_full               = `vcov_full'
    ereturn scalar max_iterations          = `s_max_iter'
    ereturn scalar max_orth_residual       = `s_max_orth'
    ereturn scalar load_ms                 = `s_load_ms'
    ereturn scalar compute_ms              = `s_compute_ms'
    ereturn scalar elapsed_ms              = `s_elapsed_ms'
    ereturn scalar threads                 = `s_threads'

    if "`s_wb_f'" != "." {
        ereturn scalar wald_base_F        = `s_wb_f'
        ereturn scalar wald_base_p        = `s_wb_pf'
        ereturn scalar wald_base_chi2     = `s_wb_chi2'
        ereturn scalar wald_base_p_chi2   = `s_wb_pchi2'
        if "`s_wb_val'" != "." {
            ereturn scalar wald_base_contrast = `s_wb_val'
            ereturn scalar wald_base_se       = `s_wb_se'
        }
    }
    if "`s_wj_f'" != "." {
        ereturn scalar wald_joint_F       = `s_wj_f'
        ereturn scalar wald_joint_p       = `s_wj_pf'
        ereturn scalar wald_joint_chi2    = `s_wj_chi2'
        ereturn scalar wald_joint_p_chi2  = `s_wj_pchi2'
    }
    if "`s_wh_f'" != "." {
        ereturn scalar wald_hhi_F         = `s_wh_f'
        ereturn scalar wald_hhi_p         = `s_wh_pf'
        ereturn scalar wald_hhi_chi2      = `s_wh_chi2'
        ereturn scalar wald_hhi_p_chi2    = `s_wh_pchi2'
        if "`s_wh_val'" != "." {
            ereturn scalar wald_hhi_contrast = `s_wh_val'
            ereturn scalar wald_hhi_se       = `s_wh_se'
        }
    }

    ereturn matrix coef_table = `ct'
    if `has_pt' {
        ereturn matrix pass_through = `pt'
    }

    ereturn local cmd        "depositbeta"
    ereturn local depvar     "`depvar'"
    ereturn local spec       "`spec'"
    ereturn local vcov       "`vcov'"
    ereturn local bankvar    "`bank'"
    ereturn local quartervar "`quarter'"
    ereturn local properties "b V"
    ereturn local title      "DSS (2017/2021) Deposit-Channel Pass-Through (depositbeta-rs)"

    if "`noheader'" == "" {
        di as text ""
        di as text "DSS (2017/2021) Deposit-Channel Pass-Through (depositbeta-rs)" ///
            _col(58) "Number of obs = " as result %10.0fc e(N)
        di as text "Spec: " as result "`spec'" ///
            as text "  |  VCOV: " as result "`vcov'" ///
            _col(58) as text "Banks         = " as result %10.0fc e(n_banks)
        di as text "Dropped singletons: " as result %6.0fc e(dropped_singletons) ///
            _col(58) as text "Quarters      = " as result %10.0fc e(n_quarters)
        di as text "Within R-squared  = " as result %9.6f e(r2_within) ///
            _col(58) as text "R-squared     = " as result %10.6f e(r2)
        di as text "Rust compute      = " as result %7.2f e(compute_ms) as text " ms" ///
            _col(58) as text "Total CLI     = " as result %7.2f e(elapsed_ms) as text " ms"
        di as text ""
    }
    ereturn display
end

* ---------------------------------------------------------------------------
* JMPS (2023) bank MTM loss & uninsured-deposit run solvency grid (r-class)
* ---------------------------------------------------------------------------
program define _depositbeta_jmps, rclass
    version 16.0
    syntax [if] [in], ///
        [Using(string) Pricing(string) Haircut(real 0) ///
         Shocks(string) Runs(string) Senior Threads(integer 0) ///
         Bin(string) NOHeader]

    if `"`pricing'"' == "" local pricing "convexity"
    if !inlist(`"`pricing'"', "duration", "convexity", "zero-coupon", "par-coupon") {
        di as err `"invalid pricing(`pricing'): expected duration|convexity|zero-coupon|par-coupon"'
        exit 198
    }
    if `haircut' < 0 | `haircut' >= 1 {
        di as err "haircut() must lie in [0, 1)"
        exit 198
    }
    if `threads' < 0 {
        di as err "threads() must be a non-negative integer"
        exit 198
    }

    _depositbeta_find_bin, bin(`"`bin'"')
    local binpath `"`r(bin)'"'

    tempfile incsv outjson
    local cleanup_in = 0

    if `"`using'"' != "" {
        confirm file `"`using'"'
        local input_path `"`using'"'
    }
    else {
        local reqvars "bank_id cash_and_reserves insured_deposits uninsured_deposits secured_wholesale unsecured_other_liabilities book_equity htm_book htm_dur htm_conv afs_book afs_dur afs_conv loan_book loan_dur loan_conv"
        foreach v of local reqvars {
            confirm numeric variable `v'
        }
        marksample touse
        markout `touse' `reqvars'
        quietly count if `touse'
        if r(N) == 0 {
            error 2000
        }

        local optvars ""
        foreach ov in bank_name aoci_opt_out deposit_beta other_book {
            capture confirm variable `ov'
            if _rc == 0 local optvars "`optvars' `ov'"
        }

        preserve
        quietly keep if `touse'
        keep `reqvars' `optvars'
        format %-20.0f bank_id
        foreach nv of local reqvars {
            if "`nv'" != "bank_id" format %-25.17g `nv'
        }
        capture confirm numeric variable aoci_opt_out
        if _rc == 0 format %-10.0f aoci_opt_out
        capture confirm numeric variable deposit_beta
        if _rc == 0 format %-25.17g deposit_beta
        capture confirm numeric variable other_book
        if _rc == 0 format %-25.17g other_book

        quietly export delimited using `"`incsv'"', delimiter(",") replace
        restore
        local input_path `"`incsv'"'
        local cleanup_in = 1
    }

    local cmd `""`binpath'" estimate --input "`input_path'" --output "`outjson'" --pricing `pricing' --haircut `haircut'"'
    if `"`shocks'"' != "" {
        local shocks_clean = subinstr(`"`shocks'"', ",", " ", .)
        local shocks_clean = subinstr(stritrim(strtrim(`"`shocks_clean'"')), " ", ",", .)
        local cmd `"`cmd' --shocks-bps `shocks_clean'"'
    }
    if `"`runs'"' != "" {
        local runs_clean = subinstr(`"`runs'"', ",", " ", .)
        local runs_clean = subinstr(stritrim(strtrim(`"`runs_clean'"')), " ", ",", .)
        local cmd `"`cmd' --run-fractions `runs_clean'"'
    }
    if "`senior'" != "" local cmd `"`cmd' --senior-wholesale"'
    if `threads' > 0 local cmd `"`cmd' --threads `threads'"'
    local cmd `"`cmd' --quiet"'

    quietly shell `cmd'

    capture confirm file `"`outjson'"'
    if _rc != 0 {
        if `cleanup_in' capture erase `"`incsv'"'
        di as err `"depositbeta CLI failed to produce JMPS output JSON (binary: `binpath')"'
        exit 601
    }

    tempname grid
    mata: _db_parse_jmps_json(`"`outjson'"', "`grid'")

    if `cleanup_in' capture erase `"`incsv'"'
    capture erase `"`outjson'"'

    return scalar n_banks               = `j_n_banks'
    return scalar n_cells               = `j_n_cells'
    return scalar max_shock_bps         = `j_max_shock_bps'
    return scalar max_mtm_loss          = `j_max_mtm_loss'
    return scalar max_htm_loss          = `j_max_htm_loss'
    return scalar max_afs_loss          = `j_max_afs_loss'
    return scalar max_loan_loss         = `j_max_loan_loss'
    return scalar max_mtm_insolvent     = `j_max_mtm_ins'
    return scalar max_run_insolvent     = `j_max_run_ins'
    return scalar max_run_asset_share   = `j_max_run_share'
    return scalar max_insured_shortfall = `j_max_shortfall'
    return scalar n_mtm_breach          = `j_n_mtm_breach'
    return scalar n_run50_breach        = `j_n_run50_breach'
    return scalar n_run100_breach       = `j_n_run100_breach'
    if "`j_med_mtm_bps'" != "."   return scalar med_crit_mtm_bps   = `j_med_mtm_bps'
    if "`j_med_run50_bps'" != "." return scalar med_crit_run50_bps = `j_med_run50_bps'
    if "`j_med_run100_bps'" != "." return scalar med_crit_run100_bps = `j_med_run100_bps'
    return scalar load_ms               = `j_load_ms'
    return scalar compute_ms            = `j_compute_ms'
    return scalar elapsed_ms            = `j_elapsed_ms'
    return scalar threads               = `j_threads'
    return matrix grid                  = `grid'
    return local  pricing               "`pricing'"

    if "`noheader'" == "" {
        di as text ""
        di as text "JMPS (2023) MTM Loss & Uninsured-Deposit Run Solvency (depositbeta-rs)"
        di as text "Banks: " as result %8.0fc `j_n_banks' ///
            as text "  |  Pricing: " as result "`pricing'" ///
            as text "  |  Haircut: " as result %5.2f `haircut' ///
            as text "  |  Cells: " as result %4.0f `j_n_cells'
        di as text "Max-shock cell (" as result %4.0f `j_max_shock_bps' ///
            as text " bps): MTM Loss = " as result %14.2fc `j_max_mtm_loss' ///
            as text "  |  Run Insolv = " as result %6.0fc `j_max_run_ins'
        di as text "Median critical shocks (bps): MTM = " as result %6.1f `j_med_mtm_bps' ///
            as text "  |  50% Run = " as result %6.1f `j_med_run50_bps' ///
            as text "  |  100% Run = " as result %6.1f `j_med_run100_bps'
        di as text "Timing: load = " as result %6.2f `j_load_ms' ///
            as text " ms, compute = " as result %6.2f `j_compute_ms' ///
            as text " ms, elapsed = " as result %6.2f `j_elapsed_ms' as text " ms"
    }
end

* ---------------------------------------------------------------------------
* Built-in Mata RFC-8259 JSON parser (zero external SSC packages)
* ---------------------------------------------------------------------------
version 16.0
mata:

struct _db_json_cur {
    string scalar s
    real scalar pos
    real scalar n
}

void _db_j_ws(struct _db_json_cur scalar c)
{
    string scalar ch
    while (c.pos <= c.n) {
        ch = substr(c.s, c.pos, 1)
        if (ch == " " | ch == char(9) | ch == char(10) | ch == char(13)) {
            c.pos = c.pos + 1
        }
        else {
            break
        }
    }
}

void _db_j_expect(struct _db_json_cur scalar c, string scalar expected)
{
    _db_j_ws(c)
    if (c.pos > c.n | substr(c.s, c.pos, 1) != expected) {
        _error(3498, "JSON parse error: expected " + expected)
    }
    c.pos = c.pos + 1
}

string scalar _db_j_str(struct _db_json_cur scalar c)
{
    string scalar q, bs, ch, esc, out
    q  = char(34)
    bs = char(92)
    _db_j_expect(c, q)
    out = ""
    while (c.pos <= c.n) {
        ch = substr(c.s, c.pos, 1)
        if (ch == q) {
            c.pos = c.pos + 1
            return(out)
        }
        if (ch == bs) {
            c.pos = c.pos + 1
            if (c.pos > c.n) _error(3498, "JSON parse error: unterminated escape")
            esc = substr(c.s, c.pos, 1)
            if (esc == q | esc == bs | esc == "/") out = out + esc
            else if (esc == "b") out = out + char(8)
            else if (esc == "f") out = out + char(12)
            else if (esc == "n") out = out + char(10)
            else if (esc == "r") out = out + char(13)
            else if (esc == "t") out = out + char(9)
            else if (esc == "u") {
                c.pos = c.pos + 4
            }
            c.pos = c.pos + 1
        }
        else {
            out = out + ch
            c.pos = c.pos + 1
        }
    }
    _error(3498, "JSON parse error: unterminated string")
}

real scalar _db_j_num(struct _db_json_cur scalar c)
{
    real scalar start
    string scalar ch
    _db_j_ws(c)
    if (substr(c.s, c.pos, 4) == "null") {
        c.pos = c.pos + 4
        return(.)
    }
    start = c.pos
    if (c.pos <= c.n & substr(c.s, c.pos, 1) == "-") c.pos = c.pos + 1
    while (c.pos <= c.n) {
        ch = substr(c.s, c.pos, 1)
        if (ch >= "0" & ch <= "9") c.pos = c.pos + 1
        else break
    }
    if (c.pos <= c.n & substr(c.s, c.pos, 1) == ".") {
        c.pos = c.pos + 1
        while (c.pos <= c.n) {
            ch = substr(c.s, c.pos, 1)
            if (ch >= "0" & ch <= "9") c.pos = c.pos + 1
            else break
        }
    }
    if (c.pos <= c.n) {
        ch = substr(c.s, c.pos, 1)
        if (ch == "e" | ch == "E") {
            c.pos = c.pos + 1
            if (c.pos <= c.n) {
                ch = substr(c.s, c.pos, 1)
                if (ch == "+" | ch == "-") c.pos = c.pos + 1
            }
            while (c.pos <= c.n) {
                ch = substr(c.s, c.pos, 1)
                if (ch >= "0" & ch <= "9") c.pos = c.pos + 1
                else break
            }
        }
    }
    return(strtoreal(substr(c.s, start, c.pos - start)))
}

real scalar _db_j_bool(struct _db_json_cur scalar c)
{
    _db_j_ws(c)
    if (substr(c.s, c.pos, 4) == "true") {
        c.pos = c.pos + 4
        return(1)
    }
    if (substr(c.s, c.pos, 5) == "false") {
        c.pos = c.pos + 5
        return(0)
    }
    if (substr(c.s, c.pos, 4) == "null") {
        c.pos = c.pos + 4
        return(.)
    }
    _error(3498, "JSON parse error: expected boolean or null")
}

void _db_j_skip(struct _db_json_cur scalar c)
{
    string scalar ch
    _db_j_ws(c)
    if (c.pos > c.n) _error(3498, "JSON parse error: unexpected EOF")
    ch = substr(c.s, c.pos, 1)
    if (ch == char(34)) {
        (void) _db_j_str(c)
        return
    }
    if (ch == "{") {
        c.pos = c.pos + 1
        _db_j_ws(c)
        if (substr(c.s, c.pos, 1) == "}") {
            c.pos = c.pos + 1
            return
        }
        while (1) {
            (void) _db_j_str(c)
            _db_j_expect(c, ":")
            _db_j_skip(c)
            _db_j_ws(c)
            ch = substr(c.s, c.pos, 1)
            if (ch == ",") c.pos = c.pos + 1
            else if (ch == "}") {
                c.pos = c.pos + 1
                return
            }
            else _error(3498, "JSON parse error: expected , or }")
        }
    }
    if (ch == "[") {
        c.pos = c.pos + 1
        _db_j_ws(c)
        if (substr(c.s, c.pos, 1) == "]") {
            c.pos = c.pos + 1
            return
        }
        while (1) {
            _db_j_skip(c)
            _db_j_ws(c)
            ch = substr(c.s, c.pos, 1)
            if (ch == ",") c.pos = c.pos + 1
            else if (ch == "]") {
                c.pos = c.pos + 1
                return
            }
            else _error(3498, "JSON parse error: expected , or ]")
        }
    }
    if (ch == "t") {
        c.pos = c.pos + 4
        return
    }
    if (ch == "f") {
        c.pos = c.pos + 5
        return
    }
    if (ch == "n") {
        c.pos = c.pos + 4
        return
    }
    (void) _db_j_num(c)
}

real matrix _db_j_num_matrix(struct _db_json_cur scalar c)
{
    real matrix M
    real rowvector row
    string scalar ch
    _db_j_expect(c, "[")
    _db_j_ws(c)
    M = J(0, 0, .)
    if (substr(c.s, c.pos, 1) == "]") {
        c.pos = c.pos + 1
        return(M)
    }
    while (1) {
        _db_j_expect(c, "[")
        _db_j_ws(c)
        row = J(1, 0, .)
        if (substr(c.s, c.pos, 1) != "]") {
            while (1) {
                row = (row, _db_j_num(c))
                _db_j_ws(c)
                ch = substr(c.s, c.pos, 1)
                if (ch == ",") c.pos = c.pos + 1
                else if (ch == "]") {
                    c.pos = c.pos + 1
                    break
                }
                else _error(3498, "JSON parse error in matrix row")
            }
        }
        else {
            c.pos = c.pos + 1
        }
        M = (rows(M) == 0 ? row : (M \ row))
        _db_j_ws(c)
        ch = substr(c.s, c.pos, 1)
        if (ch == ",") c.pos = c.pos + 1
        else if (ch == "]") {
            c.pos = c.pos + 1
            break
        }
        else _error(3498, "JSON parse error in matrix")
    }
    return(M)
}

string scalar _db_fmt_scalar(real scalar v)
{
    if (missing(v)) return(".")
    return(strtrim(strofreal(v, "%25.17g")))
}

void _db_parse_wald_obj(struct _db_json_cur scalar c, string scalar prefix)
{
    string scalar key, ch
    real scalar f_v, pf_v, chi_v, pchi_v, cval, cse
    f_v = .; pf_v = .; chi_v = .; pchi_v = .; cval = .; cse = .

    _db_j_ws(c)
    if (substr(c.s, c.pos, 4) == "null") {
        c.pos = c.pos + 4
    }
    else {
        _db_j_expect(c, "{")
        _db_j_ws(c)
        if (substr(c.s, c.pos, 1) != "}") {
            while (1) {
                key = _db_j_str(c)
                _db_j_expect(c, ":")
                if (key == "f_stat")              f_v    = _db_j_num(c)
                else if (key == "p_value_f")      pf_v   = _db_j_num(c)
                else if (key == "wald_chi2")      chi_v  = _db_j_num(c)
                else if (key == "p_value_chi2")   pchi_v = _db_j_num(c)
                else if (key == "contrast_value") cval   = _db_j_num(c)
                else if (key == "contrast_se")    cse    = _db_j_num(c)
                else                              _db_j_skip(c)
                _db_j_ws(c)
                ch = substr(c.s, c.pos, 1)
                if (ch == ",") c.pos = c.pos + 1
                else if (ch == "}") {
                    c.pos = c.pos + 1
                    break
                }
                else _error(3498, "JSON parse error in wald object")
            }
        }
        else {
            c.pos = c.pos + 1
        }
    }
    st_local(prefix + "_f",    _db_fmt_scalar(f_v))
    st_local(prefix + "_pf",   _db_fmt_scalar(pf_v))
    st_local(prefix + "_chi2", _db_fmt_scalar(chi_v))
    st_local(prefix + "_pchi2",_db_fmt_scalar(pchi_v))
    st_local(prefix + "_val",  _db_fmt_scalar(cval))
    st_local(prefix + "_se",   _db_fmt_scalar(cse))
}

void _db_parse_dss_section(struct _db_json_cur scalar c,
                           string scalar bname, string scalar vname,
                           string scalar ctname, string scalar ptname)
{
    string scalar key, ckey, vkey, pkey, wkey, ch, nm
    string rowvector names
    real rowvector bvec, sevec
    real matrix ctmat, vmat, ptmat
    real scalar n_obs, dropped, n_banks, n_q, n_comp, k_fe
    real scalar r2_full, r2_w, adj_r2_w, rss
    real scalar nb_cl, nt_cl, ni_cl, inf_df, dof_m, min_ev, psd_p
    real scalar max_it, max_orth, vfull, k
    real scalar est_v, se_v, t_v, p_v, lo_v, hi_v
    real scalar h_v, hb_v, hs_v, cb_v, cs_v, aw_v, as_v
    string matrix stripe, ct_cstripe, pt_cstripe

    names = J(1, 0, "")
    bvec  = J(1, 0, .)
    sevec = J(1, 0, .)
    ctmat = J(0, 6, .)
    vmat  = J(0, 0, .)
    ptmat = J(0, 7, .)
    vfull = 0

    n_obs = .; dropped = .; n_banks = .; n_q = .; n_comp = .; k_fe = .
    r2_full = .; r2_w = .; adj_r2_w = .; rss = .
    nb_cl = .; nt_cl = .; ni_cl = .; inf_df = .; dof_m = .; min_ev = .; psd_p = 0
    max_it = .; max_orth = .

    st_local("s_wb_f", "."); st_local("s_wj_f", "."); st_local("s_wh_f", ".")

    _db_j_expect(c, "{")
    _db_j_ws(c)
    if (substr(c.s, c.pos, 1) != "}") {
        while (1) {
            key = _db_j_str(c)
            _db_j_expect(c, ":")
            if (key == "n_obs")                    n_obs    = _db_j_num(c)
            else if (key == "dropped_singletons")  dropped  = _db_j_num(c)
            else if (key == "n_banks")             n_banks  = _db_j_num(c)
            else if (key == "n_quarters")          n_q      = _db_j_num(c)
            else if (key == "connected_components")n_comp   = _db_j_num(c)
            else if (key == "absorbed_fe_dof")     k_fe     = _db_j_num(c)
            else if (key == "r2_full")             r2_full  = _db_j_num(c)
            else if (key == "r2_within")           r2_w     = _db_j_num(c)
            else if (key == "adj_r2_within")       adj_r2_w = _db_j_num(c)
            else if (key == "rss")                 rss      = _db_j_num(c)
            else if (key == "coefficients") {
                _db_j_expect(c, "[")
                _db_j_ws(c)
                if (substr(c.s, c.pos, 1) != "]") {
                    while (1) {
                        nm = ""; est_v = .; se_v = .; t_v = .; p_v = .; lo_v = .; hi_v = .
                        _db_j_expect(c, "{")
                        _db_j_ws(c)
                        if (substr(c.s, c.pos, 1) != "}") {
                            while (1) {
                                ckey = _db_j_str(c)
                                _db_j_expect(c, ":")
                                if (ckey == "name")           nm    = _db_j_str(c)
                                else if (ckey == "estimate")  est_v = _db_j_num(c)
                                else if (ckey == "std_error") se_v  = _db_j_num(c)
                                else if (ckey == "t_stat")    t_v   = _db_j_num(c)
                                else if (ckey == "p_value")   p_v   = _db_j_num(c)
                                else if (ckey == "ci_lower")  lo_v  = _db_j_num(c)
                                else if (ckey == "ci_upper")  hi_v  = _db_j_num(c)
                                else                          _db_j_skip(c)
                                _db_j_ws(c)
                                ch = substr(c.s, c.pos, 1)
                                if (ch == ",") c.pos = c.pos + 1
                                else if (ch == "}") {
                                    c.pos = c.pos + 1
                                    break
                                }
                                else _error(3498, "JSON parse error in coefficient object")
                            }
                        }
                        else c.pos = c.pos + 1

                        names = (names, strtoname(nm))
                        bvec  = (bvec, est_v)
                        sevec = (sevec, se_v)
                        ctmat = (ctmat \ (est_v, se_v, t_v, p_v, lo_v, hi_v))

                        _db_j_ws(c)
                        ch = substr(c.s, c.pos, 1)
                        if (ch == ",") c.pos = c.pos + 1
                        else if (ch == "]") {
                            c.pos = c.pos + 1
                            break
                        }
                        else _error(3498, "JSON parse error in coefficients array")
                    }
                }
                else c.pos = c.pos + 1
            }
            else if (key == "vcov") {
                _db_j_expect(c, "{")
                _db_j_ws(c)
                if (substr(c.s, c.pos, 1) != "}") {
                    while (1) {
                        vkey = _db_j_str(c)
                        _db_j_expect(c, ":")
                        if (vkey == "n_bank_clusters")              nb_cl  = _db_j_num(c)
                        else if (vkey == "n_time_clusters")         nt_cl  = _db_j_num(c)
                        else if (vkey == "n_intersection_clusters") ni_cl  = _db_j_num(c)
                        else if (vkey == "inference_df")            inf_df = _db_j_num(c)
                        else if (vkey == "dof_multiplier")          dof_m  = _db_j_num(c)
                        else if (vkey == "min_eigenvalue_raw")      min_ev = _db_j_num(c)
                        else if (vkey == "psd_projected")           psd_p  = _db_j_bool(c)
                        else if (vkey == "matrix") {
                            vmat  = _db_j_num_matrix(c)
                            vfull = 1
                        }
                        else _db_j_skip(c)
                        _db_j_ws(c)
                        ch = substr(c.s, c.pos, 1)
                        if (ch == ",") c.pos = c.pos + 1
                        else if (ch == "}") {
                            c.pos = c.pos + 1
                            break
                        }
                        else _error(3498, "JSON parse error in vcov object")
                    }
                }
                else c.pos = c.pos + 1
            }
            else if (key == "projection") {
                _db_j_expect(c, "{")
                _db_j_ws(c)
                if (substr(c.s, c.pos, 1) != "}") {
                    while (1) {
                        pkey = _db_j_str(c)
                        _db_j_expect(c, ":")
                        if (pkey == "max_iterations_used")              max_it   = _db_j_num(c)
                        else if (pkey == "max_orthogonality_residual")  max_orth = _db_j_num(c)
                        else                                            _db_j_skip(c)
                        _db_j_ws(c)
                        ch = substr(c.s, c.pos, 1)
                        if (ch == ",") c.pos = c.pos + 1
                        else if (ch == "}") {
                            c.pos = c.pos + 1
                            break
                        }
                        else _error(3498, "JSON parse error in projection object")
                    }
                }
                else c.pos = c.pos + 1
            }
            else if (key == "wald_tests") {
                _db_j_expect(c, "{")
                _db_j_ws(c)
                if (substr(c.s, c.pos, 1) != "}") {
                    while (1) {
                        wkey = _db_j_str(c)
                        _db_j_expect(c, ":")
                        if (wkey == "baseline_symmetry")       _db_parse_wald_obj(c, "s_wb")
                        else if (wkey == "joint_lag_symmetry") _db_parse_wald_obj(c, "s_wj")
                        else if (wkey == "hhi_symmetry")       _db_parse_wald_obj(c, "s_wh")
                        else                                   _db_j_skip(c)
                        _db_j_ws(c)
                        ch = substr(c.s, c.pos, 1)
                        if (ch == ",") c.pos = c.pos + 1
                        else if (ch == "}") {
                            c.pos = c.pos + 1
                            break
                        }
                        else _error(3498, "JSON parse error in wald_tests object")
                    }
                }
                else c.pos = c.pos + 1
            }
            else if (key == "pass_through_summary") {
                _db_j_expect(c, "[")
                _db_j_ws(c)
                if (substr(c.s, c.pos, 1) != "]") {
                    while (1) {
                        h_v = .; hb_v = .; hs_v = .; cb_v = .; cs_v = .; aw_v = .; as_v = .
                        _db_j_expect(c, "{")
                        _db_j_ws(c)
                        if (substr(c.s, c.pos, 1) != "}") {
                            while (1) {
                                pkey = _db_j_str(c)
                                _db_j_expect(c, ":")
                                if (pkey == "hhi_level")            h_v  = _db_j_num(c)
                                else if (pkey == "hike_beta")       hb_v = _db_j_num(c)
                                else if (pkey == "hike_se")         hs_v = _db_j_num(c)
                                else if (pkey == "cut_beta")        cb_v = _db_j_num(c)
                                else if (pkey == "cut_se")          cs_v = _db_j_num(c)
                                else if (pkey == "asymmetry_wedge") aw_v = _db_j_num(c)
                                else if (pkey == "asymmetry_se")    as_v = _db_j_num(c)
                                else                                _db_j_skip(c)
                                _db_j_ws(c)
                                ch = substr(c.s, c.pos, 1)
                                if (ch == ",") c.pos = c.pos + 1
                                else if (ch == "}") {
                                    c.pos = c.pos + 1
                                    break
                                }
                                else _error(3498, "JSON parse error in pass_through object")
                            }
                        }
                        else c.pos = c.pos + 1

                        ptmat = (ptmat \ (h_v, hb_v, hs_v, cb_v, cs_v, aw_v, as_v))
                        _db_j_ws(c)
                        ch = substr(c.s, c.pos, 1)
                        if (ch == ",") c.pos = c.pos + 1
                        else if (ch == "]") {
                            c.pos = c.pos + 1
                            break
                        }
                        else _error(3498, "JSON parse error in pass_through array")
                    }
                }
                else c.pos = c.pos + 1
            }
            else {
                _db_j_skip(c)
            }

            _db_j_ws(c)
            ch = substr(c.s, c.pos, 1)
            if (ch == ",") c.pos = c.pos + 1
            else if (ch == "}") {
                c.pos = c.pos + 1
                break
            }
            else _error(3498, "JSON parse error in dss section")
        }
    }
    else c.pos = c.pos + 1

    k = cols(bvec)
    if (rows(vmat) != k | cols(vmat) != k) {
        vmat  = diag(sevec :^ 2)
        vfull = 0
    }
    else {
        vmat = 0.5 * (vmat + vmat')
    }

    stripe = (J(k, 1, ""), names')
    st_matrix(bname, bvec)
    st_matrixcolstripe(bname, stripe)
    st_matrix(vname, vmat)
    st_matrixrowstripe(vname, stripe)
    st_matrixcolstripe(vname, stripe)

    ct_cstripe = (J(6, 1, ""), ("estimate" \ "std_error" \ "t_stat" \ "p_value" \ "ci_lower" \ "ci_upper"))
    st_matrix(ctname, ctmat)
    st_matrixrowstripe(ctname, stripe)
    st_matrixcolstripe(ctname, ct_cstripe)

    if (rows(ptmat) > 0) {
        pt_cstripe = (J(7, 1, ""), ("hhi_level" \ "hike_beta" \ "hike_se" \ "cut_beta" \ "cut_se" \ "asymmetry_wedge" \ "asymmetry_se"))
        st_matrix(ptname, ptmat)
        st_matrixcolstripe(ptname, pt_cstripe)
        st_local("has_pt", "1")
    }
    else {
        st_local("has_pt", "0")
    }

    st_local("vcov_full",       strofreal(vfull))
    st_local("s_n_obs",         _db_fmt_scalar(n_obs))
    st_local("s_dropped",       _db_fmt_scalar(dropped))
    st_local("s_n_banks",       _db_fmt_scalar(n_banks))
    st_local("s_n_quarters",    _db_fmt_scalar(n_q))
    st_local("s_n_comp",        _db_fmt_scalar(n_comp))
    st_local("s_k_fe",          _db_fmt_scalar(k_fe))
    st_local("s_r2_full",       _db_fmt_scalar(r2_full))
    st_local("s_r2_within",     _db_fmt_scalar(r2_w))
    st_local("s_adj_r2_within", _db_fmt_scalar(adj_r2_w))
    st_local("s_rss",           _db_fmt_scalar(rss))
    st_local("s_n_bank_cl",     _db_fmt_scalar(nb_cl))
    st_local("s_n_time_cl",     _db_fmt_scalar(nt_cl))
    st_local("s_n_int_cl",      _db_fmt_scalar(ni_cl))
    st_local("s_inf_df",        _db_fmt_scalar(inf_df))
    st_local("s_dof_mult",      _db_fmt_scalar(dof_m))
    st_local("s_min_eval",      _db_fmt_scalar(min_ev))
    st_local("s_psd_proj",      _db_fmt_scalar(psd_p))
    st_local("s_max_iter",      _db_fmt_scalar(max_it))
    st_local("s_max_orth",      _db_fmt_scalar(max_orth))
}

void _db_parse_dss_json(string scalar path,
                        string scalar bname, string scalar vname,
                        string scalar ctname, string scalar ptname)
{
    struct _db_json_cur scalar c
    string colvector lines
    string scalar key, ch
    real scalar load_ms, comp_ms, elap_ms, thr

    lines = cat(path)
    c.s   = invtokens(lines', " ")
    c.pos = 1
    c.n   = strlen(c.s)

    load_ms = .; comp_ms = .; elap_ms = .; thr = 1
    _db_j_expect(c, "{")
    _db_j_ws(c)
    if (substr(c.s, c.pos, 1) != "}") {
        while (1) {
            key = _db_j_str(c)
            _db_j_expect(c, ":")
            if (key == "dss" | key == "dss_asymmetric_twfe") {
                _db_parse_dss_section(c, bname, vname, ctname, ptname)
            }
            else if (key == "load_ms")    load_ms = _db_j_num(c)
            else if (key == "compute_ms") comp_ms = _db_j_num(c)
            else if (key == "elapsed_ms") elap_ms = _db_j_num(c)
            else if (key == "threads")    thr     = _db_j_num(c)
            else                          _db_j_skip(c)

            _db_j_ws(c)
            ch = substr(c.s, c.pos, 1)
            if (ch == ",") c.pos = c.pos + 1
            else if (ch == "}") {
                c.pos = c.pos + 1
                break
            }
            else _error(3498, "JSON parse error in top-level DSS payload")
        }
    }

    st_local("s_load_ms",    _db_fmt_scalar(load_ms))
    st_local("s_compute_ms", _db_fmt_scalar(comp_ms))
    st_local("s_elapsed_ms", _db_fmt_scalar(elap_ms))
    st_local("s_threads",    _db_fmt_scalar(thr))
}

void _db_parse_jmps_json(string scalar path, string scalar gname)
{
    struct _db_json_cur scalar c
    string colvector lines
    string scalar key, ckey, tkey, ch
    real matrix G
    real rowvector r
    real scalar n_banks, load_ms, comp_ms, elap_ms, thr, nr
    real scalar n_mb, m_mb, n_r50, m_r50, n_r100, m_r100
    string matrix cstripe
    string colvector gcols

    lines = cat(path)
    c.s   = invtokens(lines', " ")
    c.pos = 1
    c.n   = strlen(c.s)

    G = J(0, 17, .)
    n_banks = .; load_ms = .; comp_ms = .; elap_ms = .; thr = 1
    n_mb = .; m_mb = .; n_r50 = .; m_r50 = .; n_r100 = .; m_r100 = .

    _db_j_expect(c, "{")
    _db_j_ws(c)
    if (substr(c.s, c.pos, 1) != "}") {
        while (1) {
            key = _db_j_str(c)
            _db_j_expect(c, ":")
            if (key == "n_banks")         n_banks = _db_j_num(c)
            else if (key == "load_ms")    load_ms = _db_j_num(c)
            else if (key == "compute_ms") comp_ms = _db_j_num(c)
            else if (key == "elapsed_ms") elap_ms = _db_j_num(c)
            else if (key == "threads")    thr     = _db_j_num(c)
            else if (key == "grid_cells") {
                _db_j_expect(c, "[")
                _db_j_ws(c)
                if (substr(c.s, c.pos, 1) != "]") {
                    while (1) {
                        r = J(1, 17, .)
                        _db_j_expect(c, "{")
                        _db_j_ws(c)
                        if (substr(c.s, c.pos, 1) != "}") {
                            while (1) {
                                ckey = _db_j_str(c)
                                _db_j_expect(c, ":")
                                if (ckey == "rate_shock_decimal")                          r[1]  = _db_j_num(c)
                                else if (ckey == "rate_shock_bps")                         r[2]  = _db_j_num(c)
                                else if (ckey == "run_fraction")                           r[3]  = _db_j_num(c)
                                else if (ckey == "n_banks")                                r[4]  = _db_j_num(c)
                                else if (ckey == "total_book_assets")                      r[5]  = _db_j_num(c)
                                else if (ckey == "total_mtm_loss")                         r[6]  = _db_j_num(c)
                                else if (ckey == "total_htm_loss")                         r[7]  = _db_j_num(c)
                                else if (ckey == "total_afs_loss")                         r[8]  = _db_j_num(c)
                                else if (ckey == "total_loan_loss")                        r[9]  = _db_j_num(c)
                                else if (ckey == "total_unrecognized_loss")                r[10] = _db_j_num(c)
                                else if (ckey == "n_mtm_insolvent")                        r[11] = _db_j_num(c)
                                else if (ckey == "mtm_insolvent_asset_share")              r[12] = _db_j_num(c)
                                else if (ckey == "n_run_insolvent")                        r[13] = _db_j_num(c)
                                else if (ckey == "run_insolvent_asset_share")              r[14] = _db_j_num(c)
                                else if (ckey == "total_insured_shortfall")                r[15] = _db_j_num(c)
                                else if (ckey == "uninsured_deposits_at_insolvent_banks")  r[16] = _db_j_num(c)
                                else if (ckey == "system_mtm_equity_ratio")                r[17] = _db_j_num(c)
                                else                                                       _db_j_skip(c)
                                _db_j_ws(c)
                                ch = substr(c.s, c.pos, 1)
                                if (ch == ",") c.pos = c.pos + 1
                                else if (ch == "}") {
                                    c.pos = c.pos + 1
                                    break
                                }
                                else _error(3498, "JSON parse error in JMPS cell")
                            }
                        }
                        else c.pos = c.pos + 1

                        G = (G \ r)
                        _db_j_ws(c)
                        ch = substr(c.s, c.pos, 1)
                        if (ch == ",") c.pos = c.pos + 1
                        else if (ch == "]") {
                            c.pos = c.pos + 1
                            break
                        }
                        else _error(3498, "JSON parse error in grid_cells array")
                    }
                }
                else c.pos = c.pos + 1
            }
            else if (key == "thresholds") {
                _db_j_expect(c, "{")
                _db_j_ws(c)
                if (substr(c.s, c.pos, 1) != "}") {
                    while (1) {
                        tkey = _db_j_str(c)
                        _db_j_expect(c, ":")
                        if (tkey == "n_mtm_breach_within_bound")          n_mb   = _db_j_num(c)
                        else if (tkey == "median_critical_shock_mtm_bps") m_mb   = _db_j_num(c)
                        else if (tkey == "n_run50_breach_within_bound")   n_r50  = _db_j_num(c)
                        else if (tkey == "median_critical_shock_run50_bps") m_r50 = _db_j_num(c)
                        else if (tkey == "n_run100_breach_within_bound")  n_r100 = _db_j_num(c)
                        else if (tkey == "median_critical_shock_run100_bps") m_r100 = _db_j_num(c)
                        else                                              _db_j_skip(c)
                        _db_j_ws(c)
                        ch = substr(c.s, c.pos, 1)
                        if (ch == ",") c.pos = c.pos + 1
                        else if (ch == "}") {
                            c.pos = c.pos + 1
                            break
                        }
                        else _error(3498, "JSON parse error in thresholds object")
                    }
                }
                else c.pos = c.pos + 1
            }
            else _db_j_skip(c)

            _db_j_ws(c)
            ch = substr(c.s, c.pos, 1)
            if (ch == ",") c.pos = c.pos + 1
            else if (ch == "}") {
                c.pos = c.pos + 1
                break
            }
            else _error(3498, "JSON parse error in top-level JMPS payload")
        }
    }

    gcols = J(17, 1, "")
    gcols[1]  = "shock_dec"
    gcols[2]  = "shock_bps"
    gcols[3]  = "run_frac"
    gcols[4]  = "n_banks"
    gcols[5]  = "book_assets"
    gcols[6]  = "mtm_loss"
    gcols[7]  = "htm_loss"
    gcols[8]  = "afs_loss"
    gcols[9]  = "loan_loss"
    gcols[10] = "unrec_loss"
    gcols[11] = "n_mtm_insolv"
    gcols[12] = "mtm_insolv_sh"
    gcols[13] = "n_run_insolv"
    gcols[14] = "run_insolv_sh"
    gcols[15] = "fdic_shortfall"
    gcols[16] = "unins_at_insolv"
    gcols[17] = "sys_mtm_eq_rat"
    cstripe = (J(17, 1, ""), gcols)
    st_matrix(gname, G)
    st_matrixcolstripe(gname, cstripe)

    nr = rows(G)
    st_local("j_n_banks",        _db_fmt_scalar(n_banks))
    st_local("j_n_cells",        _db_fmt_scalar(nr))
    st_local("j_max_shock_bps",  _db_fmt_scalar(nr > 0 ? G[nr, 2]  : .))
    st_local("j_max_mtm_loss",   _db_fmt_scalar(nr > 0 ? G[nr, 6]  : .))
    st_local("j_max_htm_loss",   _db_fmt_scalar(nr > 0 ? G[nr, 7]  : .))
    st_local("j_max_afs_loss",   _db_fmt_scalar(nr > 0 ? G[nr, 8]  : .))
    st_local("j_max_loan_loss",  _db_fmt_scalar(nr > 0 ? G[nr, 9]  : .))
    st_local("j_max_mtm_ins",    _db_fmt_scalar(nr > 0 ? G[nr, 11] : .))
    st_local("j_max_run_ins",    _db_fmt_scalar(nr > 0 ? G[nr, 13] : .))
    st_local("j_max_run_share",  _db_fmt_scalar(nr > 0 ? G[nr, 14] : .))
    st_local("j_max_shortfall",  _db_fmt_scalar(nr > 0 ? G[nr, 15] : .))
    st_local("j_n_mtm_breach",   _db_fmt_scalar(n_mb))
    st_local("j_med_mtm_bps",    _db_fmt_scalar(m_mb))
    st_local("j_n_run50_breach", _db_fmt_scalar(n_r50))
    st_local("j_med_run50_bps",  _db_fmt_scalar(m_r50))
    st_local("j_n_run100_breach",_db_fmt_scalar(n_r100))
    st_local("j_med_run100_bps", _db_fmt_scalar(m_r100))
    st_local("j_load_ms",        _db_fmt_scalar(load_ms))
    st_local("j_compute_ms",     _db_fmt_scalar(comp_ms))
    st_local("j_elapsed_ms",     _db_fmt_scalar(elap_ms))
    st_local("j_threads",        _db_fmt_scalar(thr))
}

end
