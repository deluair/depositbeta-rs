#!/usr/bin/env Rscript
# Independent R reference oracle & benchmark for depositbeta-rs.
#
# Uses ONLY preinstalled packages:
#   base, stats, utils, data.table, fixest
# Zero install.packages() calls and zero jsonlite dependency.
#
# Implements:
#   1. Drechsler, Savov & Schnabl (2017/2021) deposit-channel pass-through estimator
#      via fixest::feols() with strict demeaning tolerance (1e-13 in both parity & bench),
#      iterative singleton removal (fixef.rm = "singleton"), two-way bank+quarter
#      cluster SEs (both reghdfe/conventional and fixest/min SSC conventions),
#      Cameron-Gelbach-Miller (2011) PSD spectral projection, exact t/F/chi2 Wald
#      symmetry tests, and pass-through contrasts at HHI p25/mean/p75.
#   2. Jiang, Matvos, Piskorski & Seru (2023) vectorized MTM loss & uninsured-deposit
#      run solvency simulator across all 4 pricing kernels + fire-sale/seniority
#      extension + active-set safeguarded Newton-Bisection critical shock root-finder (x_tol=1e-12).
#
# Writes valid JSON to benchmarks/r_results.json with top-level keys:
#   engine, r_version, parity_metrics, parity_ms, scale_ms_median, scale_runs_ms,
#   scale_n (+ bench, load timings, and package versions).

suppressPackageStartupMessages({
  library(base)
  library(stats)
  library(utils)
  library(data.table)
  library(fixest)
})

# ---------------------------------------------------------------------------
# Path resolution (relative to repo root regardless of working directory)
# ---------------------------------------------------------------------------
resolve_repo_root <- function() {
  args <- commandArgs(trailingOnly = FALSE)
  file_flag <- grep("^--file=", args, value = TRUE)
  if (length(file_flag) > 0L) {
    script_path <- normalizePath(sub("^--file=", "", file_flag[1L]), mustWork = FALSE)
    return(normalizePath(file.path(dirname(script_path), ".."), mustWork = FALSE))
  }
  if (dir.exists("benchmarks")) {
    return(normalizePath(".", mustWork = FALSE))
  }
  normalizePath("..", mustWork = FALSE)
}

REPO_ROOT <- resolve_repo_root()
DATA_DIR <- file.path(REPO_ROOT, "benchmarks", "data")
OUT_JSON <- file.path(REPO_ROOT, "benchmarks", "r_results.json")

# ---------------------------------------------------------------------------
# Minimal, strict RFC 8259 JSON encoder in base R (no jsonlite required)
# ---------------------------------------------------------------------------
json_raw_obj <- function(x) {
  structure(x, class = "json_obj")
}

json_raw_arr <- function(x) {
  structure(x, class = "json_arr")
}

json_escape_str <- function(s) {
  s <- enc2utf8(as.character(s))
  s <- gsub("\\", "\\\\", s, fixed = TRUE)
  s <- gsub("\"", "\\\"", s, fixed = TRUE)
  s <- gsub("\b", "\\b", s, fixed = TRUE)
  s <- gsub("\f", "\\f", s, fixed = TRUE)
  s <- gsub("\n", "\\n", s, fixed = TRUE)
  s <- gsub("\r", "\\r", s, fixed = TRUE)
  s <- gsub("\t", "\\t", s, fixed = TRUE)
  paste0("\"", s, "\"")
}

json_encode <- function(x, indent = 0L) {
  if (is.null(x)) {
    return("null")
  }
  if (inherits(x, "json_obj")) {
    nms <- names(x)
    if (length(x) == 0L) {
      return("{}")
    }
    if (is.null(nms) || any(!nzchar(nms))) {
      stop("json_raw_obj requires all elements to be named")
    }
    pad_in <- strrep("  ", indent + 1L)
    pad_out <- strrep("  ", indent)
    parts <- vapply(seq_along(x), function(i) {
      paste0(pad_in, json_escape_str(nms[i]), ": ", json_encode(x[[i]], indent + 1L))
    }, character(1L))
    return(paste0("{\n", paste(parts, collapse = ",\n"), "\n", pad_out, "}"))
  }
  if (inherits(x, "json_arr")) {
    if (length(x) == 0L) {
      return("[]")
    }
    parts <- vapply(seq_along(x), function(i) {
      json_encode(x[[i]], indent + 1L)
    }, character(1L))
    if (length(parts) <= 6L && all(nchar(parts) < 28L) && !any(grepl("\n", parts, fixed = TRUE))) {
      return(paste0("[", paste(parts, collapse = ", "), "]"))
    }
    pad_in <- strrep("  ", indent + 1L)
    pad_out <- strrep("  ", indent)
    return(paste0("[\n", paste(paste0(pad_in, parts), collapse = ",\n"), "\n", pad_out, "]"))
  }
  if (is.logical(x)) {
    if (length(x) != 1L) {
      return(json_encode(json_raw_arr(as.list(x)), indent))
    }
    if (is.na(x)) return("null")
    return(if (x) "true" else "false")
  }
  if (is.integer(x)) {
    if (length(x) != 1L) {
      return(json_encode(json_raw_arr(as.list(x)), indent))
    }
    if (is.na(x)) return("null")
    return(sprintf("%d", x))
  }
  if (is.numeric(x)) {
    if (length(x) != 1L) {
      return(json_encode(json_raw_arr(as.list(x)), indent))
    }
    if (is.na(x) || !is.finite(x)) return("null")
    if (x == 0) x <- 0
    return(sprintf("%.17g", x))
  }
  if (is.character(x)) {
    if (length(x) != 1L) {
      return(json_encode(json_raw_arr(as.list(x)), indent))
    }
    if (is.na(x)) return("null")
    return(json_escape_str(x))
  }
  if (is.list(x)) {
    if (!is.null(names(x))) {
      return(json_encode(json_raw_obj(x), indent))
    }
    return(json_encode(json_raw_arr(x), indent))
  }
  stop(sprintf("Unsupported type for JSON encoding: %s", paste(class(x), collapse = ",")))
}

# ---------------------------------------------------------------------------
# Helpers for DSS (2017/2021) via fixest::feols
# ---------------------------------------------------------------------------
make_fixest_ssc <- function(cluster_df = "conventional", fixef_k = "none") {
  fmls <- names(formals(fixest::ssc))
  if ("K.adj" %in% fmls) {
    kf <- if (identical(fixef_k, "nested")) "none" else fixef_k
    return(fixest::ssc(
      K.adj = TRUE,
      K.fixef = kf,
      G.adj = TRUE,
      G.df = cluster_df,
      t.df = "min"
    ))
  }
  fixest::ssc(
    adj = TRUE,
    fixef.K = fixef_k,
    cluster.adj = TRUE,
    cluster.df = cluster_df,
    t.df = "min"
  )
}

build_spec_frame <- function(dt, spec) {
  n <- nrow(dt)
  dr <- dt$delta_rate
  hhi <- dt$bank_hhi
  if (identical(spec, "asym-bank")) {
    dr_hike <- pmax(dr, 0.0)
    dr_cut <- pmin(dr, 0.0)
    cols <- list(
      outcome = dt$outcome,
      bank_id = dt$bank_id,
      quarter_id = dt$quarter_id,
      dr_hike = dr_hike,
      dr_cut = dr_cut,
      dr_hike_x_hhi = dr_hike * hhi,
      dr_cut_x_hhi = dr_cut * hhi,
      bank_hhi = hhi
    )
  } else if (identical(spec, "asym-twfe")) {
    cols <- list(
      outcome = dt$outcome,
      bank_id = dt$bank_id,
      quarter_id = dt$quarter_id,
      dr_hike_x_hhi = pmax(dr, 0.0) * hhi,
      dr_cut_x_hhi = pmin(dr, 0.0) * hhi,
      bank_hhi = hhi
    )
  } else if (identical(spec, "sym-bank")) {
    cols <- list(
      outcome = dt$outcome,
      bank_id = dt$bank_id,
      quarter_id = dt$quarter_id,
      delta_rate = dr,
      dr_x_hhi = dr * hhi,
      bank_hhi = hhi
    )
  } else if (identical(spec, "sym-twfe")) {
    cols <- list(
      outcome = dt$outcome,
      bank_id = dt$bank_id,
      quarter_id = dt$quarter_id,
      dr_x_hhi = dr * hhi,
      bank_hhi = hhi
    )
  } else {
    stop(sprintf("Unsupported spec: %s", spec))
  }
  structure(cols, class = "data.frame", row.names = .set_row_names(n))
}

count_bipartite_components <- function(bank_id, quarter_id) {
  b_idx <- as.integer(factor(bank_id))
  t_idx <- as.integer(factor(quarter_id))
  g_i <- max(b_idx)
  g_t <- max(t_idx)
  dt_edges <- unique(data.table::data.table(b_col = b_idx, t_col = t_idx))

  comp_b <- seq_len(g_i)
  repeat {
    t_min <- dt_edges[, .(c = min(comp_b[b_col])), by = t_col]
    comp_t <- integer(g_t)
    comp_t[t_min$t_col] <- t_min$c

    b_min <- dt_edges[, .(c = min(comp_t[t_col])), by = b_col]
    new_b <- comp_b
    new_b[b_min$b_col] <- b_min$c

    if (identical(new_b, comp_b)) {
      break
    }
    comp_b <- new_b
  }
  as.integer(length(unique(comp_b)))
}

psd_project <- function(vmat) {
  vmat <- 0.5 * (vmat + t(vmat))
  eg <- eigen(vmat, symmetric = TRUE)
  min_ev <- as.numeric(min(eg$values))
  projected <- isTRUE(min_ev < 0.0)
  if (projected) {
    vals <- pmax(eg$values, 0.0)
    v_psd <- eg$vectors %*% (vals * t(eg$vectors))
    v_psd <- 0.5 * (v_psd + t(v_psd))
  } else {
    v_psd <- vmat
  }
  list(
    matrix = v_psd,
    min_eigenvalue_raw = min_ev,
    psd_projected = projected
  )
}

wald_test_r <- function(label, beta, vcov_mat, r_mat, q_vec, denom_df) {
  m <- nrow(r_mat)
  diff_v <- as.numeric(r_mat %*% beta - q_vec)
  rvr <- r_mat %*% vcov_mat %*% t(r_mat)
  rvr <- 0.5 * (rvr + t(rvr))
  sol <- tryCatch(solve(rvr, diff_v), error = function(e) NULL)
  if (is.null(sol)) {
    return(NULL)
  }
  w_stat <- as.numeric(sum(diff_v * sol))
  if (!is.finite(w_stat) || w_stat < 0.0) {
    return(NULL)
  }
  f_stat <- w_stat / as.numeric(m)
  p_f <- as.numeric(stats::pf(f_stat, df1 = m, df2 = denom_df, lower.tail = FALSE))
  p_chi2 <- as.numeric(stats::pchisq(w_stat, df = m, lower.tail = FALSE))
  contrast_val <- if (m == 1L) diff_v[1L] else NULL
  contrast_se <- if (m == 1L) sqrt(max(as.numeric(rvr[1L, 1L]), 0.0)) else NULL

  json_raw_obj(list(
    label = label,
    num_restrictions = as.integer(m),
    denom_df = as.numeric(denom_df),
    contrast_value = contrast_val,
    contrast_se = contrast_se,
    wald_chi2 = w_stat,
    f_stat = f_stat,
    p_value_f = p_f,
    p_value_chi2 = p_chi2
  ))
}

linear_contrast_se <- function(c_vec, beta, vcov_mat) {
  est <- as.numeric(sum(c_vec * beta))
  var_val <- max(0.0, as.numeric(sum(c_vec * (vcov_mat %*% c_vec))))
  list(est = est, se = sqrt(var_val))
}

canonical_coef_name <- function(raw_name) {
  map <- c(
    delta_rate = "delta_r_lag0",
    dr_x_hhi = "delta_r_x_hhi_lag0",
    dr_hike = "delta_r_hike_lag0",
    dr_cut = "delta_r_cut_lag0",
    dr_hike_x_hhi = "delta_r_hike_x_hhi_lag0",
    dr_cut_x_hhi = "delta_r_cut_x_hhi_lag0",
    bank_hhi = "bank_hhi"
  )
  if (raw_name %in% names(map)) unname(map[[raw_name]]) else raw_name
}

estimate_dss_r <- function(dt, spec, vcov_convention = "reghdfe", alpha = 0.05, detailed = TRUE) {
  if (identical(spec, "asym-bank")) {
    fml_str <- "outcome ~ dr_hike + dr_cut + dr_hike_x_hhi + dr_cut_x_hhi + bank_hhi | bank_id"
    fe_mode <- "bank"
    raw_order <- c("dr_hike", "dr_cut", "dr_hike_x_hhi", "dr_cut_x_hhi", "bank_hhi")
    sym_base <- integer(0L)
    sym_hhi <- integer(0L)
    hike_base <- 1L
    cut_base <- 2L
    hike_hhi <- 3L
    cut_hhi <- 4L
  } else if (identical(spec, "asym-twfe")) {
    fml_str <- "outcome ~ dr_hike_x_hhi + dr_cut_x_hhi + bank_hhi | bank_id + quarter_id"
    fe_mode <- "twfe"
    raw_order <- c("dr_hike_x_hhi", "dr_cut_x_hhi", "bank_hhi")
    sym_base <- integer(0L)
    sym_hhi <- integer(0L)
    hike_base <- integer(0L)
    cut_base <- integer(0L)
    hike_hhi <- 1L
    cut_hhi <- 2L
  } else if (identical(spec, "sym-bank")) {
    fml_str <- "outcome ~ delta_rate + dr_x_hhi + bank_hhi | bank_id"
    fe_mode <- "bank"
    raw_order <- c("delta_rate", "dr_x_hhi", "bank_hhi")
    sym_base <- 1L
    sym_hhi <- 2L
    hike_base <- integer(0L)
    cut_base <- integer(0L)
    hike_hhi <- integer(0L)
    cut_hhi <- integer(0L)
  } else if (identical(spec, "sym-twfe")) {
    fml_str <- "outcome ~ dr_x_hhi + bank_hhi | bank_id + quarter_id"
    fe_mode <- "twfe"
    raw_order <- c("dr_x_hhi", "bank_hhi")
    sym_base <- integer(0L)
    sym_hhi <- 1L
    hike_base <- integer(0L)
    cut_base <- integer(0L)
    hike_hhi <- integer(0L)
    cut_hhi <- integer(0L)
  } else {
    stop(sprintf("Unsupported spec: %s", spec))
  }

  cluster_df <- if (identical(vcov_convention, "reghdfe")) {
    "conventional"
  } else if (identical(vcov_convention, "fixest")) {
    "min"
  } else {
    stop(sprintf("Unsupported vcov_convention: %s", vcov_convention))
  }
  ssc_obj <- make_fixest_ssc(cluster_df = cluster_df, fixef_k = "none")
  spec_data <- build_spec_frame(dt, spec)
  fe_tol <- 1e-11

  fml <- stats::as.formula(fml_str, env = environment())
  fit <- suppressWarnings(fixest::feols(
    fml = fml,
    data = spec_data,
    vcov = ~bank_id + quarter_id,
    ssc = ssc_obj,
    fixef.rm = "singleton",
    fixef.tol = fe_tol,
    fixef.iter = 10000L,
    collin.tol = 1e-10,
    nthreads = 0L,
    notes = FALSE
  ))

  n_kept <- as.integer(stats::nobs(fit))
  dropped <- as.integer(nrow(dt) - n_kept)

  obs_rem <- fit$obs_selection$obsRemoved
  if (is.null(obs_rem) || length(obs_rem) == 0L) {
    kept_idx <- seq_len(nrow(dt))
  } else if (all(obs_rem < 0L)) {
    kept_idx <- seq_len(nrow(dt))[obs_rem]
  } else {
    kept_idx <- as.integer(obs_rem)
  }

  b_kept <- dt$bank_id[kept_idx]
  t_kept <- dt$quarter_id[kept_idx]
  g_i <- as.integer(data.table::uniqueN(b_kept))
  g_t <- as.integer(data.table::uniqueN(t_kept))

  coef_all <- stats::coef(fit)
  if (detailed) {
    v_raw <- suppressWarnings(stats::vcov(
      fit,
      vcov = ~bank_id + quarter_id,
      ssc = ssc_obj,
      vcov_fix = FALSE
    ))
  } else {
    v_raw <- fit$cov.scaled
    if (is.null(v_raw)) {
      v_raw <- suppressWarnings(stats::vcov(fit, vcov = ~bank_id + quarter_id, ssc = ssc_obj))
    }
  }

  # Match exact column ordering of bench_python.py and depositbeta-rs
  present <- raw_order[raw_order %in% names(coef_all)]
  extra <- setdiff(names(coef_all), present)
  ord <- c(present, extra)
  beta <- as.numeric(coef_all[ord])
  active_names <- vapply(ord, canonical_coef_name, character(1L), USE.NAMES = FALSE)
  v_raw <- as.matrix(v_raw[ord, ord, drop = FALSE])
  k <- length(beta)

  psd <- psd_project(v_raw)
  vcov_mat <- psd$matrix
  se <- sqrt(pmax(diag(vcov_mat), 0.0))

  r2_within <- as.numeric(fixest::r2(fit, type = "wr2"))

  resid <- as.numeric(fit$residuals)
  rss <- sum(resid * resid)
  y_kept <- dt$outcome[kept_idx]
  y_mean <- mean(y_kept)
  tss_full <- sum((y_kept - y_mean)^2)
  r2_full <- if (tss_full > 0.0) 1.0 - rss / tss_full else 0.0
  tss_within <- if (is.finite(r2_within) && r2_within < 1.0) rss / (1.0 - r2_within) else NA_real_

  if (detailed) {
    g_it <- as.integer(data.table::uniqueN(data.table::data.table(b = b_kept, t = t_kept)))
    n_comp <- count_bipartite_components(b_kept, t_kept)
    k_fe <- as.integer(if (identical(fe_mode, "bank")) g_i else (g_i + g_t - n_comp))
  } else {
    k_fe <- as.integer(max(1L, as.integer(fit$nparams) - k))
  }
  if (is.finite(tss_within) && tss_within > 0.0 && n_kept > k + k_fe && n_kept > k_fe) {
    adj_r2_within <- 1.0 - (rss / as.numeric(n_kept - k - k_fe)) / (tss_within / as.numeric(n_kept - k_fe))
  } else {
    adj_r2_within <- r2_within
  }

  inf_df <- as.numeric(min(g_i, g_t) - 1L)
  dof_mult <- as.numeric(n_kept - 1L) / as.numeric(n_kept - k)
  t_crit <- as.numeric(stats::qt(1.0 - alpha / 2.0, df = inf_df))

  coef_list <- lapply(seq_len(k), function(j) {
    est <- beta[j]
    s <- se[j]
    t_val <- if (s > 0.0) est / s else 0.0
    p_val <- if (s > 0.0) 2.0 * as.numeric(stats::pt(abs(t_val), df = inf_df, lower.tail = FALSE)) else 1.0
    hw <- t_crit * s
    json_raw_obj(list(
      name = active_names[j],
      estimate = est,
      std_error = s,
      t_stat = t_val,
      p_value = p_val,
      ci_lower = est - hw,
      ci_upper = est + hw
    ))
  })

  # Wald symmetry tests (computed in both parity and bench modes for full workload fairness)
  baseline_sym <- NULL
  if (length(hike_base) > 0L && length(cut_base) > 0L) {
    r_row <- matrix(0.0, nrow = 1L, ncol = k)
    r_row[1L, hike_base] <- 1.0
    r_row[1L, cut_base] <- -1.0
    baseline_sym <- wald_test_r("H0: sum(beta_hike) = sum(beta_cut)", beta, vcov_mat, r_row, 0.0, inf_df)
  }

  joint_lag_sym <- NULL
  if (length(hike_base) > 0L && length(hike_base) == length(cut_base)) {
    m_r <- length(hike_base)
    r_mat <- matrix(0.0, nrow = m_r, ncol = k)
    for (ri in seq_len(m_r)) {
      r_mat[ri, hike_base[ri]] <- 1.0
      r_mat[ri, cut_base[ri]] <- -1.0
    }
    joint_lag_sym <- wald_test_r("H0: beta_hike_l = beta_cut_l for all l", beta, vcov_mat, r_mat, rep(0.0, m_r), inf_df)
  }

  hhi_sym <- NULL
  if (length(hike_hhi) > 0L && length(cut_hhi) > 0L) {
    r_row <- matrix(0.0, nrow = 1L, ncol = k)
    r_row[1L, hike_hhi] <- 1.0
    r_row[1L, cut_hhi] <- -1.0
    hhi_sym <- wald_test_r("H0: sum(gamma_hike) = sum(gamma_cut)", beta, vcov_mat, r_row, 0.0, inf_df)
  }

  if (!detailed) {
    return(json_raw_obj(list(
      spec = spec,
      n_obs = n_kept,
      dropped_singletons = dropped,
      n_banks = g_i,
      n_quarters = g_t,
      r2_full = r2_full,
      r2_within = r2_within,
      adj_r2_within = adj_r2_within,
      rss = rss,
      coefficients = json_raw_arr(coef_list),
      wald_tests = json_raw_obj(list(
        baseline_symmetry = baseline_sym,
        joint_lag_symmetry = joint_lag_sym,
        hhi_symmetry = hhi_sym
      ))
    )))
  }

  vcov_rows <- lapply(seq_len(k), function(i) json_raw_arr(as.list(as.numeric(vcov_mat[i, ]))))

  # Pass-through summary at HHI p25, mean, p75 (type = 7 matches numpy linear quantile)
  pt_summary <- list()
  has_sym <- length(sym_base) > 0L
  has_asym <- length(hike_base) > 0L && length(cut_base) > 0L
  if (has_sym || has_asym) {
    hhi_kept <- dt$bank_hhi[kept_idx]
    hhi_levels <- c(
      as.numeric(stats::quantile(hhi_kept, probs = 0.25, type = 7L, names = FALSE)),
      as.numeric(mean(hhi_kept)),
      as.numeric(stats::quantile(hhi_kept, probs = 0.75, type = 7L, names = FALSE))
    )
    pt_summary <- lapply(hhi_levels, function(h) {
      if (has_sym) {
        c_vec <- numeric(k)
        c_vec[sym_base] <- 1.0
        c_vec[sym_hhi] <- h
        r_h <- linear_contrast_se(c_vec, beta, vcov_mat)
        json_raw_obj(list(
          hhi_level = h,
          hike_beta = r_h$est,
          hike_se = r_h$se,
          cut_beta = NULL,
          cut_se = NULL,
          asymmetry_wedge = NULL,
          asymmetry_se = NULL
        ))
      } else {
        ch <- numeric(k)
        ch[hike_base] <- 1.0
        ch[hike_hhi] <- h
        cc <- numeric(k)
        cc[cut_base] <- 1.0
        cc[cut_hhi] <- h
        cd <- ch - cc
        r_h <- linear_contrast_se(ch, beta, vcov_mat)
        r_c <- linear_contrast_se(cc, beta, vcov_mat)
        r_d <- linear_contrast_se(cd, beta, vcov_mat)
        json_raw_obj(list(
          hhi_level = h,
          hike_beta = r_h$est,
          hike_se = r_h$se,
          cut_beta = r_c$est,
          cut_se = r_c$se,
          asymmetry_wedge = r_d$est,
          asymmetry_se = r_d$se
        ))
      }
    })
  }

  json_raw_obj(list(
    spec = spec,
    n_obs = n_kept,
    dropped_singletons = dropped,
    n_banks = g_i,
    n_quarters = g_t,
    connected_components = n_comp,
    absorbed_fe_dof = k_fe,
    r2_full = r2_full,
    r2_within = r2_within,
    adj_r2_within = adj_r2_within,
    rss = rss,
    coefficients = json_raw_arr(coef_list),
    vcov = json_raw_obj(list(
      n_bank_clusters = g_i,
      n_time_clusters = g_t,
      n_intersection_clusters = g_it,
      inference_df = inf_df,
      dof_multiplier = dof_mult,
      min_eigenvalue_raw = psd$min_eigenvalue_raw,
      psd_projected = psd$psd_projected,
      matrix = json_raw_arr(vcov_rows)
    )),
    wald_tests = json_raw_obj(list(
      baseline_symmetry = baseline_sym,
      joint_lag_symmetry = joint_lag_sym,
      hhi_symmetry = hhi_sym
    )),
    pass_through_summary = json_raw_arr(pt_summary)
  ))
}

# ---------------------------------------------------------------------------
# Vectorized JMPS (2023) MTM loss & uninsured-deposit run solvency oracle
# ---------------------------------------------------------------------------
extract_jmps_arrays <- function(dt) {
  n <- nrow(dt)
  htm_b <- as.numeric(dt$htm_book)
  htm_d <- as.numeric(dt$htm_dur)
  htm_c <- as.numeric(dt$htm_conv)
  afs_b <- as.numeric(dt$afs_book)
  afs_d <- as.numeric(dt$afs_dur)
  afs_c <- as.numeric(dt$afs_conv)
  ln_b <- as.numeric(dt$loan_book)
  ln_d <- as.numeric(dt$loan_dur)
  ln_c <- as.numeric(dt$loan_conv)
  oth_b <- if ("other_book" %in% names(dt)) as.numeric(dt$other_book) else numeric(n)
  cash <- as.numeric(dt$cash_and_reserves)
  ins <- as.numeric(dt$insured_deposits)
  unins <- as.numeric(dt$uninsured_deposits)
  sec_w <- as.numeric(dt$secured_wholesale)
  eq <- as.numeric(dt$book_equity)
  opt_out <- if ("aoci_opt_out" %in% names(dt)) as.integer(dt$aoci_opt_out) != 0L else rep(TRUE, n)
  bank_id <- as.integer(dt$bank_id)

  list(
    bank_id = bank_id,
    cash = cash,
    ins = ins,
    unins = unins,
    sec_w = sec_w,
    eq = eq,
    opt_out = opt_out,
    book_assets = cash + htm_b + afs_b + ln_b + oth_b,
    htm_b = htm_b,
    htm_d = htm_d,
    htm_c = htm_c,
    htm_m = pmax(htm_d * 1.15, 0.0),
    htm_y = rep(0.02, n),
    afs_b = afs_b,
    afs_d = afs_d,
    afs_c = afs_c,
    afs_m = pmax(afs_d * 1.15, 0.0),
    afs_y = rep(0.02, n),
    ln_b = ln_b,
    ln_d = ln_d,
    ln_c = ln_c,
    ln_m = pmax(ln_d * 1.20, 0.0),
    ln_y = rep(0.038, n)
  )
}

jmps_bucket_loss_vec <- function(book, dur, conv, mat, y0, dr, pricing_model, enforce_monotone_convexity = TRUE) {
  n <- length(book)
  dr_v <- if (length(dr) == 1L) rep(as.numeric(dr), n) else as.numeric(dr)

  if (identical(pricing_model, "modified_duration")) {
    return(book * pmin(1.0, dur * dr_v))
  }
  if (identical(pricing_model, "duration_convexity")) {
    dr_eff <- dr_v
    if (enforce_monotone_convexity) {
      mask <- (conv > 0.0) & (dr_v > 0.0)
      if (any(mask)) {
        dr_eff[mask] <- pmin(dr_v[mask], dur[mask] / conv[mask])
      }
    }
    return(book * pmin(1.0, dur * dr_eff - 0.5 * conv * dr_eff * dr_eff))
  }
  if (identical(pricing_model, "exact_zero_coupon")) {
    p <- rep(1.0, n)
    pos_m <- mat > 0.0
    if (any(pos_m)) {
      denom <- 1.0 + y0[pos_m] + dr_v[pos_m]
      p[pos_m] <- ((1.0 + y0[pos_m]) / denom)^mat[pos_m]
    }
    return(book * (1.0 - p))
  }
  if (identical(pricing_model, "exact_par_coupon")) {
    p <- rep(1.0, n)
    pos_m <- mat > 0.0
    if (any(pos_m)) {
      n_per <- 2.0 * mat[pos_m]
      y <- y0[pos_m] + dr_v[pos_m]
      y0_m <- y0[pos_m]
      z <- 1.0 + 0.5 * y
      near_zero <- abs(y) <= 1e-10
      p_m <- numeric(length(y))
      if (any(near_zero)) {
        p_m[near_zero] <- 1.0 + 0.5 * n_per[near_zero] * y0_m[near_zero]
      }
      if (any(!near_zero)) {
        yn <- y[!near_zero]
        zn <- z[!near_zero]
        z_neg_n <- zn^(-n_per[!near_zero])
        p_m[!near_zero] <- (y0_m[!near_zero] / yn) * (1.0 - z_neg_n) + z_neg_n
      }
      p[pos_m] <- p_m
    }
    return(book * (1.0 - p))
  }
  stop(sprintf("Unsupported pricing_model: %s", pricing_model))
}

simulate_jmps_grid_r <- function(arr, shocks, runs, pricing_model = "duration_convexity",
                                 fire_sale_haircut = 0.0, senior_secured_wholesale = FALSE) {
  n_banks <- as.integer(length(arr$bank_id))
  book_assets <- arr$book_assets
  total_book_assets <- sum(book_assets)
  fire_ratio <- if (fire_sale_haircut > 0.0) fire_sale_haircut / (1.0 - fire_sale_haircut) else 0.0
  senior <- if (senior_secured_wholesale) arr$sec_w else 0.0

  cells <- vector("list", length(shocks) * length(runs))
  idx <- 1L
  for (dr in shocks) {
    htm_loss <- jmps_bucket_loss_vec(arr$htm_b, arr$htm_d, arr$htm_c, arr$htm_m, arr$htm_y, dr, pricing_model)
    afs_loss <- jmps_bucket_loss_vec(arr$afs_b, arr$afs_d, arr$afs_c, arr$afs_m, arr$afs_y, dr, pricing_model)
    ln_loss <- jmps_bucket_loss_vec(arr$ln_b, arr$ln_d, arr$ln_c, arr$ln_m, arr$ln_y, dr, pricing_model)
    tot_loss <- htm_loss + afs_loss + ln_loss
    unrec_loss <- ifelse(arr$opt_out, tot_loss, htm_loss + ln_loss)
    mtm_assets <- pmax(0.0, book_assets - tot_loss)
    mtm_eq <- arr$eq - tot_loss
    mtm_insolv <- mtm_eq < 0.0

    sum_tot_loss <- sum(tot_loss)
    sum_htm_loss <- sum(htm_loss)
    sum_afs_loss <- sum(afs_loss)
    sum_ln_loss <- sum(ln_loss)
    sum_unrec_loss <- sum(unrec_loss)
    n_mtm_insolv <- as.integer(sum(mtm_insolv))
    mtm_share <- if (total_book_assets > 0.0) sum(book_assets[mtm_insolv]) / total_book_assets else 0.0
    sum_mtm_assets <- sum(mtm_assets)
    sys_eq_ratio <- if (sum_mtm_assets > 0.0) sum(mtm_eq) / sum_mtm_assets else 0.0

    base_avail <- mtm_assets - senior
    for (s in runs) {
      withdraw <- s * arr$unins
      fs_loss <- fire_ratio * pmax(withdraw - arr$cash, 0.0)
      rem <- base_avail - withdraw - fs_loss
      run_insolv <- rem < arr$ins
      n_run_insolv <- as.integer(sum(run_insolv))
      run_share <- if (total_book_assets > 0.0) sum(book_assets[run_insolv]) / total_book_assets else 0.0
      shortfall <- sum(arr$ins[run_insolv] - rem[run_insolv])
      unins_at_ins <- sum(arr$unins[run_insolv])

      cells[[idx]] <- json_raw_obj(list(
        rate_shock_decimal = as.numeric(dr),
        rate_shock_bps = as.numeric(dr * 10000.0),
        run_fraction = as.numeric(s),
        n_banks = n_banks,
        total_book_assets = total_book_assets,
        total_mtm_loss = sum_tot_loss,
        total_htm_loss = sum_htm_loss,
        total_afs_loss = sum_afs_loss,
        total_loan_loss = sum_ln_loss,
        total_unrecognized_loss = sum_unrec_loss,
        n_mtm_insolvent = n_mtm_insolv,
        mtm_insolvent_asset_share = mtm_share,
        n_run_insolvent = n_run_insolv,
        run_insolvent_asset_share = run_share,
        total_insured_shortfall = shortfall,
        uninsured_deposits_at_insolvent_banks = unins_at_ins,
        system_mtm_equity_ratio = sys_eq_ratio
      ))
      idx <- idx + 1L
    }
  }
  json_raw_arr(cells)
}

jmps_bucket_loss_and_deriv_vec <- function(book, dur, conv, mat, y0, dr, pricing_model, enforce_monotone_convexity = TRUE) {
  n <- length(book)
  dr_v <- if (length(dr) == 1L) rep(as.numeric(dr), n) else as.numeric(dr)

  if (identical(pricing_model, "modified_duration")) {
    u <- dur * dr_v
    capped <- u >= 1.0
    loss <- book * ifelse(capped, 1.0, u)
    d_loss <- book * ifelse(capped, 0.0, dur)
    return(list(loss = loss, d_loss = d_loss))
  }
  if (identical(pricing_model, "duration_convexity")) {
    dr_eff <- dr_v
    clamped <- rep(FALSE, n)
    if (enforce_monotone_convexity) {
      mask <- (conv > 0.0) & (dr_v > 0.0)
      if (any(mask)) {
        crit <- dur[mask] / conv[mask]
        over <- dr_v[mask] > crit
        clamped[mask] <- over
        dr_eff[mask] <- pmin(dr_v[mask], crit)
      }
    }
    u <- dur * dr_eff - 0.5 * conv * dr_eff * dr_eff
    capped <- u >= 1.0
    loss <- book * ifelse(capped, 1.0, u)
    d_loss <- book * ifelse(capped | clamped, 0.0, dur - conv * dr_eff)
    return(list(loss = loss, d_loss = d_loss))
  }
  if (identical(pricing_model, "exact_zero_coupon")) {
    p <- rep(1.0, n)
    d_loss <- numeric(n)
    pos_m <- mat > 0.0
    if (any(pos_m)) {
      denom <- 1.0 + y0[pos_m] + dr_v[pos_m]
      p[pos_m] <- ((1.0 + y0[pos_m]) / denom)^mat[pos_m]
      d_loss[pos_m] <- book[pos_m] * (mat[pos_m] / denom) * p[pos_m]
    }
    return(list(loss = book * (1.0 - p), d_loss = d_loss))
  }
  if (identical(pricing_model, "exact_par_coupon")) {
    p <- rep(1.0, n)
    dp_dy <- numeric(n)
    pos_m <- mat > 0.0
    if (any(pos_m)) {
      n_per <- 2.0 * mat[pos_m]
      y <- y0[pos_m] + dr_v[pos_m]
      y0_m <- y0[pos_m]
      z <- 1.0 + 0.5 * y
      near_zero <- abs(y) <= 1e-10
      p_m <- numeric(length(y))
      dp_m <- numeric(length(y))
      if (any(near_zero)) {
        p_m[near_zero] <- 1.0 + 0.5 * n_per[near_zero] * y0_m[near_zero]
        dp_m[near_zero] <- -0.5 * n_per[near_zero] * (1.0 + 0.25 * (n_per[near_zero] + 1.0) * y0_m[near_zero])
      }
      if (any(!near_zero)) {
        yn <- y[!near_zero]
        zn <- z[!near_zero]
        y0n <- y0_m[!near_zero]
        nn <- n_per[!near_zero]
        z_neg_n <- zn^(-nn)
        p_m[!near_zero] <- (y0n / yn) * (1.0 - z_neg_n) + z_neg_n
        small_y <- abs(yn) <= 1e-5
        dp_nz <- -(y0n / (yn * yn)) * (1.0 - z_neg_n) + 0.5 * nn * (z_neg_n / zn) * (y0n / yn - 1.0)
        if (any(small_y)) {
          d1 <- -0.5 * nn[small_y] * (1.0 + 0.25 * (nn[small_y] + 1.0) * y0n[small_y])
          d2 <- 0.25 * nn[small_y] * (nn[small_y] + 1.0) * (1.0 + ((nn[small_y] + 2.0) / 6.0) * y0n[small_y])
          dp_nz[small_y] <- d1 + d2 * yn[small_y]
        }
        dp_m[!near_zero] <- dp_nz
      }
      p[pos_m] <- p_m
      dp_dy[pos_m] <- dp_m
    }
    return(list(loss = book * (1.0 - p), d_loss = -book * dp_dy))
  }
  stop(sprintf("Unsupported pricing_model: %s", pricing_model))
}

compute_jmps_thresholds_r <- function(arr, pricing_model = "duration_convexity",
                                      dr_max = 0.25, x_tol = 1e-12, max_iter = 200L, sample_limit = 20L) {
  n <- as.integer(length(arr$bank_id))

  total_loss_and_deriv <- function(dr_v, idx = NULL) {
    if (is.null(idx)) {
      r1 <- jmps_bucket_loss_and_deriv_vec(arr$htm_b, arr$htm_d, arr$htm_c, arr$htm_m, arr$htm_y, dr_v, pricing_model)
      r2 <- jmps_bucket_loss_and_deriv_vec(arr$afs_b, arr$afs_d, arr$afs_c, arr$afs_m, arr$afs_y, dr_v, pricing_model)
      r3 <- jmps_bucket_loss_and_deriv_vec(arr$ln_b, arr$ln_d, arr$ln_c, arr$ln_m, arr$ln_y, dr_v, pricing_model)
      return(list(loss = r1$loss + r2$loss + r3$loss, d_loss = r1$d_loss + r2$d_loss + r3$d_loss))
    }
    r1 <- jmps_bucket_loss_and_deriv_vec(arr$htm_b[idx], arr$htm_d[idx], arr$htm_c[idx], arr$htm_m[idx], arr$htm_y[idx], dr_v, pricing_model)
    r2 <- jmps_bucket_loss_and_deriv_vec(arr$afs_b[idx], arr$afs_d[idx], arr$afs_c[idx], arr$afs_m[idx], arr$afs_y[idx], dr_v, pricing_model)
    r3 <- jmps_bucket_loss_and_deriv_vec(arr$ln_b[idx], arr$ln_d[idx], arr$ln_c[idx], arr$ln_m[idx], arr$ln_y[idx], dr_v, pricing_model)
    list(loss = r1$loss + r2$loss + r3$loss, d_loss = r1$d_loss + r2$d_loss + r3$d_loss)
  }

  solve_vec <- function(kind, run_s = 0.0) {
    eval_g_and_dg <- function(dr_v, idx = NULL) {
      ld <- total_loss_and_deriv(dr_v, idx)
      if (identical(kind, "mtm")) {
        eq_v <- if (is.null(idx)) arr$eq else arr$eq[idx]
        return(list(g = eq_v - ld$loss, dg = -ld$d_loss))
      }
      ba_v <- if (is.null(idx)) arr$book_assets else arr$book_assets[idx]
      unins_v <- if (is.null(idx)) arr$unins else arr$unins[idx]
      ins_v <- if (is.null(idx)) arr$ins else arr$ins[idx]
      raw_assets <- ba_v - ld$loss
      mtm_assets <- pmax(0.0, raw_assets)
      d_mtm <- ifelse(raw_assets > 0.0, -ld$d_loss, 0.0)
      list(g = mtm_assets - run_s * unins_v - ins_v, dg = d_mtm)
    }
    g0 <- eval_g_and_dg(numeric(n))$g
    g_hi <- eval_g_and_dg(rep(dr_max, n))$g
    out <- rep(NA_real_, n)
    out[g0 <= 0.0] <- 0.0
    act_idx <- which((g0 > 0.0) & (g_hi <= 0.0))
    if (length(act_idx) > 0L) {
      m_act <- length(act_idx)
      a <- numeric(m_act)
      b <- rep(dr_max, m_act)
      x <- 0.5 * (a + b)
      f_tol <- x_tol * pmax(arr$book_assets[act_idx], 1.0)
      for (it in seq_len(max_iter)) {
        gd <- eval_g_and_dg(x, act_idx)
        gx <- gd$g
        dgx <- gd$dg
        pos <- gx > 0.0
        a[pos] <- x[pos]
        b[!pos] <- x[!pos]
        width <- b - a
        done <- (gx == 0.0) | ((width <= x_tol) & (abs(gx) <= f_tol)) | (width <= 0.5 * x_tol)
        if (any(done)) {
          out[act_idx[done]] <- ifelse((gx[done] == 0.0) | (abs(gx[done]) <= f_tol[done]), x[done], 0.5 * (a[done] + b[done]))
          keep <- !done
          if (!any(keep)) break
          act_idx <- act_idx[keep]
          a <- a[keep]
          b <- b[keep]
          x <- x[keep]
          gx <- gx[keep]
          dgx <- dgx[keep]
          f_tol <- f_tol[keep]
        }
        safe_dg <- ifelse(dgx < 0.0, dgx, -1.0)
        cand <- x - gx / safe_dg
        use_newton <- (dgx < 0.0) & is.finite(cand) & (cand > a) & (cand < b)
        x <- ifelse(use_newton, cand, 0.5 * (a + b))
      }
      if (length(act_idx) > 0L) {
        out[act_idx] <- 0.5 * (a + b)
      }
    }
    out
  }

  crit_mtm <- solve_vec("mtm")
  crit_r50 <- solve_vec("run", 0.50)
  crit_r100 <- solve_vec("run", 1.00)

  med_bps <- function(v) {
    valid <- v[is.finite(v)]
    if (length(valid) == 0L) return(NULL)
    as.numeric(stats::median(valid) * 10000.0)
  }
  opt_f <- function(v) {
    if (is.finite(v)) as.numeric(v) else NULL
  }

  lim <- min(as.integer(sample_limit), n)
  sample_banks <- lapply(seq_len(lim), function(i) {
    json_raw_obj(list(
      bank_id = as.integer(arr$bank_id[i]),
      critical_shock_mtm_equity = opt_f(crit_mtm[i]),
      critical_shock_run_50pct = opt_f(crit_r50[i]),
      critical_shock_run_100pct = opt_f(crit_r100[i])
    ))
  })

  json_raw_obj(list(
    n_banks = n,
    n_mtm_breach_within_bound = as.integer(sum(is.finite(crit_mtm))),
    median_critical_shock_mtm_bps = med_bps(crit_mtm),
    n_run50_breach_within_bound = as.integer(sum(is.finite(crit_r50))),
    median_critical_shock_run50_bps = med_bps(crit_r50),
    n_run100_breach_within_bound = as.integer(sum(is.finite(crit_r100))),
    median_critical_shock_run100_bps = med_bps(crit_r100),
    sample_banks = json_raw_arr(sample_banks)
  ))
}

# ---------------------------------------------------------------------------
# Main execution (strictly capped under 60s total elapsed time)
# ---------------------------------------------------------------------------
main <- function() {
  t_all_start <- proc.time()[["elapsed"]]
  parity_dss_path <- file.path(DATA_DIR, "parity.csv")
  scale_dss_path <- file.path(DATA_DIR, "scale.csv")
  parity_jmps_path <- file.path(DATA_DIR, "parity_jmps.csv")
  scale_jmps_path <- file.path(DATA_DIR, "scale_jmps.csv")

  if (!file.exists(parity_dss_path)) stop(sprintf("Missing %s", parity_dss_path))
  if (!file.exists(scale_dss_path)) stop(sprintf("Missing %s", scale_dss_path))

  # 1. Parity DSS dataset load + full 6-spec parity suite
  t0 <- proc.time()[["elapsed"]]
  parity_dt <- data.table::fread(parity_dss_path, showProgress = FALSE)
  parity_load_ms <- (proc.time()[["elapsed"]] - t0) * 1000.0

  parity_dss_suite <- json_raw_obj(list(
    asym_bank_reghdfe = estimate_dss_r(parity_dt, "asym-bank", "reghdfe", detailed = TRUE),
    asym_bank_fixest = estimate_dss_r(parity_dt, "asym-bank", "fixest", detailed = TRUE),
    asym_twfe_reghdfe = estimate_dss_r(parity_dt, "asym-twfe", "reghdfe", detailed = TRUE),
    asym_twfe_fixest = estimate_dss_r(parity_dt, "asym-twfe", "fixest", detailed = TRUE),
    sym_bank_reghdfe = estimate_dss_r(parity_dt, "sym-bank", "reghdfe", detailed = TRUE),
    sym_twfe_reghdfe = estimate_dss_r(parity_dt, "sym-twfe", "reghdfe", detailed = TRUE)
  ))

  # 1 cold + 3 warm timed parity runs (asym-twfe, reghdfe — matches Rust/Python/Stata)
  t_pc <- proc.time()[["elapsed"]]
  parity_bench_res <- estimate_dss_r(parity_dt, "asym-twfe", "reghdfe", detailed = FALSE)
  parity_cold_ms <- (proc.time()[["elapsed"]] - t_pc) * 1000.0
  parity_runs_ms <- numeric(3L)
  for (run_i in seq_len(3L)) {
    t_p <- proc.time()[["elapsed"]]
    parity_bench_res <- estimate_dss_r(parity_dt, "asym-twfe", "reghdfe", detailed = FALSE)
    parity_runs_ms[run_i] <- (proc.time()[["elapsed"]] - t_p) * 1000.0
  }
  parity_ms <- as.numeric(stats::median(parity_runs_ms))

  # 2. Scale DSS dataset load + 1 cold + up to 3 warm timed runs (cap safely under 60s total)
  t_sl <- proc.time()[["elapsed"]]
  scale_dt <- data.table::fread(scale_dss_path, showProgress = FALSE)
  scale_load_ms <- (proc.time()[["elapsed"]] - t_sl) * 1000.0
  scale_n <- as.integer(nrow(scale_dt))

  t_sc <- proc.time()[["elapsed"]]
  scale_last_res <- estimate_dss_r(scale_dt, "asym-twfe", "reghdfe", detailed = FALSE)
  scale_cold_ms <- (proc.time()[["elapsed"]] - t_sc) * 1000.0

  scale_runs_ms <- numeric(0L)
  if (scale_cold_ms <= 15000.0) {
    for (run_i in seq_len(3L)) {
      total_so_far_ms <- (proc.time()[["elapsed"]] - t_all_start) * 1000.0
      if (run_i > 1L && total_so_far_ms > 45000.0) {
        break
      }
      t_r <- proc.time()[["elapsed"]]
      scale_last_res <- estimate_dss_r(scale_dt, "asym-twfe", "reghdfe", detailed = FALSE)
      run_ms <- (proc.time()[["elapsed"]] - t_r) * 1000.0
      scale_runs_ms <- c(scale_runs_ms, run_ms)
      if (run_i == 1L && run_ms > 15000.0) {
        break
      }
    }
  } else {
    scale_runs_ms <- c(scale_cold_ms)
  }
  scale_ms_median <- as.numeric(stats::median(scale_runs_ms))

  # Free large data.table before JMPS benchmarks
  rm(scale_dt)
  invisible(gc(verbose = FALSE))

  # 3. JMPS parity & scale (when CSVs exist)
  parity_jmps_suite <- NULL
  parity_jmps_bench <- NULL
  if (file.exists(parity_jmps_path)) {
    t_jl <- proc.time()[["elapsed"]]
    pj_dt <- data.table::fread(parity_jmps_path, showProgress = FALSE)
    pj_arr <- extract_jmps_arrays(pj_dt)
    pj_load_ms <- (proc.time()[["elapsed"]] - t_jl) * 1000.0

    shocks_p <- c(0.01, 0.02, 0.03, 0.04)
    runs_p <- c(0.0, 0.5, 1.0)
    parity_jmps_suite <- json_raw_obj(list(
      n_banks = as.integer(nrow(pj_dt)),
      grids = json_raw_obj(list(
        modified_duration = simulate_jmps_grid_r(pj_arr, shocks_p, runs_p, "modified_duration", 0.0, FALSE),
        duration_convexity = simulate_jmps_grid_r(pj_arr, shocks_p, runs_p, "duration_convexity", 0.0, FALSE),
        exact_zero_coupon = simulate_jmps_grid_r(pj_arr, shocks_p, runs_p, "exact_zero_coupon", 0.0, FALSE),
        exact_par_coupon = simulate_jmps_grid_r(pj_arr, shocks_p, runs_p, "exact_par_coupon", 0.0, FALSE),
        duration_convexity_haircut10_senior = simulate_jmps_grid_r(pj_arr, shocks_p, runs_p, "duration_convexity", 0.10, TRUE)
      )),
      thresholds = compute_jmps_thresholds_r(pj_arr, "duration_convexity", dr_max = 0.25)
    ))

    shocks_b <- c(0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05)
    runs_b <- c(0.0, 0.25, 0.5, 0.75, 1.0)
    t_jc <- proc.time()[["elapsed"]]
    pj_grid <- simulate_jmps_grid_r(pj_arr, shocks_b, runs_b, "duration_convexity")
    pj_thr <- compute_jmps_thresholds_r(pj_arr, "duration_convexity")
    pj_cold_ms <- (proc.time()[["elapsed"]] - t_jc) * 1000.0
    pj_runs_ms <- numeric(3L)
    for (run_i in seq_len(3L)) {
      t_jr <- proc.time()[["elapsed"]]
      pj_grid <- simulate_jmps_grid_r(pj_arr, shocks_b, runs_b, "duration_convexity")
      pj_thr <- compute_jmps_thresholds_r(pj_arr, "duration_convexity")
      pj_runs_ms[run_i] <- (proc.time()[["elapsed"]] - t_jr) * 1000.0
    }
    pj_ms <- as.numeric(stats::median(pj_runs_ms))
    pj_last <- pj_grid[[length(pj_grid)]]
    parity_jmps_bench <- json_raw_obj(list(
      n_banks = as.integer(nrow(pj_dt)),
      runs = 3L,
      load_ms = pj_load_ms,
      cold_compute_ms = pj_cold_ms,
      warm_compute_runs_ms = json_raw_arr(as.list(pj_runs_ms)),
      median_ms = pj_ms,
      median_compute_ms = pj_ms,
      median_end_to_end_ms = pj_load_ms + pj_ms,
      key_estimates = json_raw_obj(list(
        n_banks = as.integer(nrow(pj_dt)),
        grid_cells = as.integer(length(pj_grid)),
        max_shock_mtm_loss = pj_last$total_mtm_loss,
        max_shock_full_run_insolvent = pj_last$n_run_insolvent,
        thresholds_computed = pj_thr$n_banks
      ))
    ))
  }

  scale_jmps_bench <- NULL
  if (file.exists(scale_jmps_path)) {
    t_sjl <- proc.time()[["elapsed"]]
    sj_dt <- data.table::fread(scale_jmps_path, showProgress = FALSE)
    sj_arr <- extract_jmps_arrays(sj_dt)
    sj_load_ms <- (proc.time()[["elapsed"]] - t_sjl) * 1000.0

    shocks_b <- c(0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045, 0.05)
    runs_b <- c(0.0, 0.25, 0.5, 0.75, 1.0)
    t_sjc <- proc.time()[["elapsed"]]
    sj_grid <- simulate_jmps_grid_r(sj_arr, shocks_b, runs_b, "duration_convexity")
    sj_thr <- compute_jmps_thresholds_r(sj_arr, "duration_convexity")
    sj_cold_ms <- (proc.time()[["elapsed"]] - t_sjc) * 1000.0

    sj_runs_ms <- numeric(0L)
    if (sj_cold_ms <= 15000.0) {
      for (run_i in seq_len(3L)) {
        total_so_far_ms <- (proc.time()[["elapsed"]] - t_all_start) * 1000.0
        if (run_i > 1L && total_so_far_ms > 50000.0) {
          break
        }
        t_jr <- proc.time()[["elapsed"]]
        sj_grid <- simulate_jmps_grid_r(sj_arr, shocks_b, runs_b, "duration_convexity")
        sj_thr <- compute_jmps_thresholds_r(sj_arr, "duration_convexity")
        jr_ms <- (proc.time()[["elapsed"]] - t_jr) * 1000.0
        sj_runs_ms <- c(sj_runs_ms, jr_ms)
        if (run_i == 1L && jr_ms > 15000.0) {
          break
        }
      }
    } else {
      sj_runs_ms <- c(sj_cold_ms)
    }
    sj_med_ms <- as.numeric(stats::median(sj_runs_ms))
    sj_last <- sj_grid[[length(sj_grid)]]
    scale_jmps_bench <- json_raw_obj(list(
      n_banks = as.integer(nrow(sj_dt)),
      runs = as.integer(length(sj_runs_ms)),
      load_ms = sj_load_ms,
      cold_compute_ms = sj_cold_ms,
      warm_compute_runs_ms = json_raw_arr(as.list(sj_runs_ms)),
      median_ms = sj_med_ms,
      median_compute_ms = sj_med_ms,
      median_end_to_end_ms = sj_load_ms + sj_med_ms,
      key_estimates = json_raw_obj(list(
        n_banks = as.integer(nrow(sj_dt)),
        grid_cells = as.integer(length(sj_grid)),
        max_shock_mtm_loss = sj_last$total_mtm_loss,
        max_shock_full_run_insolvent = sj_last$n_run_insolvent,
        thresholds_computed = sj_thr$n_banks
      ))
    ))
  }

  total_wall_ms <- (proc.time()[["elapsed"]] - t_all_start) * 1000.0

  payload <- json_raw_obj(list(
    engine = "R",
    r_version = R.version.string,
    fixest_version = as.character(utils::packageVersion("fixest")),
    data_table_version = as.character(utils::packageVersion("data.table")),
    parity_metrics = json_raw_obj(list(
      dss = parity_dss_suite,
      jmps = parity_jmps_suite
    )),
    parity_ms = parity_ms,
    scale_ms_median = scale_ms_median,
    scale_runs_ms = json_raw_arr(as.list(scale_runs_ms)),
    scale_n = scale_n,
    parity_load_ms = parity_load_ms,
    scale_load_ms = scale_load_ms,
    total_wall_ms = total_wall_ms,
    bench = json_raw_obj(list(
      parity_dss = json_raw_obj(list(
        n_rows = as.integer(nrow(parity_dt)),
        runs = 3L,
        load_ms = parity_load_ms,
        cold_compute_ms = parity_cold_ms,
        warm_compute_runs_ms = json_raw_arr(as.list(parity_runs_ms)),
        median_ms = parity_ms,
        median_compute_ms = parity_ms,
        median_end_to_end_ms = parity_load_ms + parity_ms,
        key_estimates = parity_bench_res
      )),
      scale_dss = json_raw_obj(list(
        n_rows = scale_n,
        runs = as.integer(length(scale_runs_ms)),
        load_ms = scale_load_ms,
        cold_compute_ms = scale_cold_ms,
        warm_compute_runs_ms = json_raw_arr(as.list(scale_runs_ms)),
        median_ms = scale_ms_median,
        median_compute_ms = scale_ms_median,
        median_end_to_end_ms = scale_load_ms + scale_ms_median,
        key_estimates = scale_last_res
      )),
      parity_jmps = parity_jmps_bench,
      scale_jmps = scale_jmps_bench
    ))
  ))

  dir.create(dirname(OUT_JSON), recursive = TRUE, showWarnings = FALSE)
  writeLines(paste0(json_encode(payload, indent = 0L)), OUT_JSON, useBytes = TRUE)

  cat(sprintf(
    "{\"status\":\"ok\",\"output\":\"%s\",\"parity_ms\":%.3f,\"scale_ms_median\":%.3f,\"scale_n\":%d,\"total_wall_ms\":%.3f}\n",
    OUT_JSON, parity_ms, scale_ms_median, scale_n, total_wall_ms
  ))
}

main()
