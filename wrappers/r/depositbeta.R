# Zero-dependency R wrapper for the compiled `depositbeta` Rust CLI.
#
# Marshals R data.frames / data.tables via `data.table::fwrite()` to a temporary
# RFC-4180 CSV, invokes the compiled Rust `depositbeta` binary, and parses the
# resulting IEEE-754 JSON payload back into tidy R lists, data.frames, and
# named covariance matrices.
#
# Dependencies: base R + `data.table` (falls back to `utils::write.csv` if
# `data.table` is absent; uses `jsonlite::fromJSON` if installed and includes
# a self-contained pure base-R RFC-8259 JSON parser otherwise).
#
# Usage:
#   source("wrappers/r/depositbeta.R")
#   fit <- depositbeta_estimate(panel_dt, spec = "asym-twfe", vcov = "reghdfe")
#   print(fit)
#   fit$coefficients
#   vcov(fit)
#
#   stress <- depositbeta_jmps(banks_dt, pricing = "convexity", haircut = 0.05)
#   stress$grid

# ---------------------------------------------------------------------------
# Binary discovery
# ---------------------------------------------------------------------------
.depositbeta_script_dir <- function() {
  cmd_args <- commandArgs(trailingOnly = FALSE)
  file_flag <- grep("^--file=", cmd_args, value = TRUE)
  if (length(file_flag) > 0L) {
    return(dirname(normalizePath(sub("^--file=", "", file_flag[1L]), mustWork = FALSE)))
  }
  if (!is.null(sys.frames())) {
    for (i in rev(seq_along(sys.frames()))) {
      ofile <- sys.frame(i)$ofile
      if (!is.null(ofile) && is.character(ofile) && nzchar(ofile)) {
        return(dirname(normalizePath(ofile, mustWork = FALSE)))
      }
    }
  }
  NULL
}

depositbeta_find_bin <- function(bin = NULL) {
  is_valid_file <- function(p) {
    is.character(p) && length(p) == 1L && nzchar(p) && file.exists(p) && !dir.exists(p)
  }

  if (!is.null(bin)) {
    p <- path.expand(as.character(bin)[1L])
    if (is_valid_file(p)) {
      return(normalizePath(p, mustWork = TRUE))
    }
    stop(sprintf("Explicit depositbeta binary not found: %s", p), call. = FALSE)
  }

  env_bin <- Sys.getenv("DEPOSITBETA_BIN", unset = "")
  if (nzchar(env_bin)) {
    p <- path.expand(env_bin)
    if (is_valid_file(p)) {
      return(normalizePath(p, mustWork = TRUE))
    }
    stop(sprintf("DEPOSITBETA_BIN points to missing file: %s", p), call. = FALSE)
  }

  names_order <- if (identical(.Platform$OS.type, "windows")) {
    c("depositbeta.exe", "depositbeta", "depositbeta-cli.exe", "depositbeta-cli")
  } else {
    c("depositbeta", "depositbeta-cli", "depositbeta.exe", "depositbeta-cli.exe")
  }

  target_dirs <- character(0L)
  cargo_target <- Sys.getenv("CARGO_TARGET_DIR", unset = "")
  if (nzchar(cargo_target)) {
    target_dirs <- c(target_dirs, path.expand(cargo_target))
  }

  sdir <- .depositbeta_script_dir()
  if (!is.null(sdir)) {
    repo_root <- normalizePath(file.path(sdir, "..", ".."), mustWork = FALSE)
    target_dirs <- c(target_dirs, file.path(repo_root, "target"))
  }

  target_dirs <- c(
    target_dirs,
    file.path(getwd(), "target"),
    file.path(getwd(), "..", "..", "target")
  )

  for (tdir in unique(target_dirs)) {
    for (profile in c("release", "debug")) {
      for (nm in names_order) {
        cand <- file.path(tdir, profile, nm)
        if (is_valid_file(cand)) {
          return(normalizePath(cand, mustWork = TRUE))
        }
      }
    }
  }

  for (exe in c("depositbeta", "depositbeta-cli")) {
    found <- Sys.which(exe)
    if (nzchar(found) && is_valid_file(unname(found))) {
      return(normalizePath(unname(found), mustWork = TRUE))
    }
  }

  stop(
    paste0(
      "Could not locate the compiled `depositbeta` Rust binary. ",
      "Build it with `cargo build --release` or set DEPOSITBETA_BIN=/path/to/depositbeta."
    ),
    call. = FALSE
  )
}

# ---------------------------------------------------------------------------
# Pure base-R RFC-8259 JSON parser (zero external package requirement)
# ---------------------------------------------------------------------------
.depositbeta_parse_json <- function(text) {
  if (requireNamespace("jsonlite", quietly = TRUE)) {
    return(jsonlite::fromJSON(text, simplifyVector = FALSE))
  }

  chars <- strsplit(text, "", fixed = TRUE)[[1L]]
  st <- new.env(parent = emptyenv())
  st$ch <- chars
  st$n <- length(chars)
  st$pos <- 1L

  skip_ws <- function() {
    while (st$pos <= st$n) {
      c <- st$ch[st$pos]
      if (c == " " || c == "\t" || c == "\r" || c == "\n") {
        st$pos <- st$pos + 1L
      } else {
        break
      }
    }
  }

  parse_string <- function() {
    st$pos <- st$pos + 1L # consume opening quote
    cap <- 32L
    buf <- character(cap)
    len <- 0L
    append_ch <- function(s) {
      len <<- len + 1L
      if (len > cap) {
        cap <<- cap * 2L
        length(buf) <<- cap
      }
      buf[len] <<- s
    }

    while (st$pos <= st$n) {
      c <- st$ch[st$pos]
      if (c == "\"") {
        st$pos <- st$pos + 1L
        return(if (len == 0L) "" else paste0(buf[seq_len(len)], collapse = ""))
      }
      if (c == "\\") {
        st$pos <- st$pos + 1L
        if (st$pos > st$n) {
          stop("Unterminated escape sequence in JSON string", call. = FALSE)
        }
        esc <- st$ch[st$pos]
        if (esc == "\"" || esc == "\\" || esc == "/") {
          append_ch(esc)
        } else if (esc == "b") {
          append_ch("\b")
        } else if (esc == "f") {
          append_ch("\f")
        } else if (esc == "n") {
          append_ch("\n")
        } else if (esc == "r") {
          append_ch("\r")
        } else if (esc == "t") {
          append_ch("\t")
        } else if (esc == "u") {
          if (st$pos + 4L > st$n) {
            stop("Truncated \\uXXXX escape in JSON string", call. = FALSE)
          }
          hex <- paste0(st$ch[(st$pos + 1L):(st$pos + 4L)], collapse = "")
          append_ch(intToUtf8(strtoi(hex, base = 16L)))
          st$pos <- st$pos + 4L
        } else {
          stop(sprintf("Invalid JSON escape sequence: \\%s", esc), call. = FALSE)
        }
        st$pos <- st$pos + 1L
      } else {
        append_ch(c)
        st$pos <- st$pos + 1L
      }
    }
    stop("Unterminated JSON string", call. = FALSE)
  }

  parse_number <- function() {
    start <- st$pos
    if (st$pos <= st$n && st$ch[st$pos] == "-") {
      st$pos <- st$pos + 1L
    }
    while (st$pos <= st$n && st$ch[st$pos] >= "0" && st$ch[st$pos] <= "9") {
      st$pos <- st$pos + 1L
    }
    if (st$pos <= st$n && st$ch[st$pos] == ".") {
      st$pos <- st$pos + 1L
      while (st$pos <= st$n && st$ch[st$pos] >= "0" && st$ch[st$pos] <= "9") {
        st$pos <- st$pos + 1L
      }
    }
    if (st$pos <= st$n && (st$ch[st$pos] == "e" || st$ch[st$pos] == "E")) {
      st$pos <- st$pos + 1L
      if (st$pos <= st$n && (st$ch[st$pos] == "+" || st$ch[st$pos] == "-")) {
        st$pos <- st$pos + 1L
      }
      while (st$pos <= st$n && st$ch[st$pos] >= "0" && st$ch[st$pos] <= "9") {
        st$pos <- st$pos + 1L
      }
    }
    raw <- paste0(st$ch[start:(st$pos - 1L)], collapse = "")
    val <- suppressWarnings(as.numeric(raw))
    if (is.na(val)) {
      stop(sprintf("Invalid JSON number: %s", raw), call. = FALSE)
    }
    val
  }

  parse_array <- function() {
    st$pos <- st$pos + 1L # consume '['
    skip_ws()
    if (st$pos <= st$n && st$ch[st$pos] == "]") {
      st$pos <- st$pos + 1L
      return(list())
    }
    cap <- 16L
    items <- vector("list", cap)
    len <- 0L
    repeat {
      val <- parse_value()
      len <- len + 1L
      if (len > cap) {
        cap <- cap * 2L
        length(items) <- cap
      }
      if (!is.null(val)) {
        items[[len]] <- val
      }
      skip_ws()
      if (st$pos > st$n) {
        stop("Unterminated JSON array", call. = FALSE)
      }
      c <- st$ch[st$pos]
      if (c == ",") {
        st$pos <- st$pos + 1L
      } else if (c == "]") {
        st$pos <- st$pos + 1L
        break
      } else {
        stop(sprintf("Expected ',' or ']' in JSON array, found '%s'", c), call. = FALSE)
      }
    }
    items[seq_len(len)]
  }

  parse_object <- function() {
    st$pos <- st$pos + 1L # consume '{'
    skip_ws()
    if (st$pos <= st$n && st$ch[st$pos] == "}") {
      st$pos <- st$pos + 1L
      return(structure(list(), names = character(0L)))
    }
    cap <- 16L
    keys <- character(cap)
    vals <- vector("list", cap)
    len <- 0L
    repeat {
      skip_ws()
      if (st$pos > st$n || st$ch[st$pos] != "\"") {
        stop("Expected quoted key in JSON object", call. = FALSE)
      }
      k <- parse_string()
      skip_ws()
      if (st$pos > st$n || st$ch[st$pos] != ":") {
        stop("Expected ':' after JSON object key", call. = FALSE)
      }
      st$pos <- st$pos + 1L
      v <- parse_value()
      len <- len + 1L
      if (len > cap) {
        cap <- cap * 2L
        length(keys) <- cap
        length(vals) <- cap
      }
      keys[len] <- k
      if (!is.null(v)) {
        vals[[len]] <- v
      }
      skip_ws()
      if (st$pos > st$n) {
        stop("Unterminated JSON object", call. = FALSE)
      }
      c <- st$ch[st$pos]
      if (c == ",") {
        st$pos <- st$pos + 1L
      } else if (c == "}") {
        st$pos <- st$pos + 1L
        break
      } else {
        stop(sprintf("Expected ',' or '}' in JSON object, found '%s'", c), call. = FALSE)
      }
    }
    out <- vals[seq_len(len)]
    names(out) <- keys[seq_len(len)]
    out
  }

  parse_value <- function() {
    skip_ws()
    if (st$pos > st$n) {
      stop("Unexpected end of JSON input", call. = FALSE)
    }
    c <- st$ch[st$pos]
    if (c == "{") return(parse_object())
    if (c == "[") return(parse_array())
    if (c == "\"") return(parse_string())
    if (c == "t") {
      if (st$pos + 3L <= st$n && paste0(st$ch[st$pos:(st$pos + 3L)], collapse = "") == "true") {
        st$pos <- st$pos + 4L
        return(TRUE)
      }
      stop("Invalid JSON literal starting with 't'", call. = FALSE)
    }
    if (c == "f") {
      if (st$pos + 4L <= st$n && paste0(st$ch[st$pos:(st$pos + 4L)], collapse = "") == "false") {
        st$pos <- st$pos + 5L
        return(FALSE)
      }
      stop("Invalid JSON literal starting with 'f'", call. = FALSE)
    }
    if (c == "n") {
      if (st$pos + 3L <= st$n && paste0(st$ch[st$pos:(st$pos + 3L)], collapse = "") == "null") {
        st$pos <- st$pos + 4L
        return(NULL)
      }
      stop("Invalid JSON literal starting with 'n'", call. = FALSE)
    }
    if (c == "-" || (c >= "0" && c <= "9")) {
      return(parse_number())
    }
    stop(sprintf("Unexpected character '%s' at JSON position %d", c, st$pos), call. = FALSE)
  }

  parse_value()
}

# ---------------------------------------------------------------------------
# Internal CSV marshaling & CLI invocation helpers
# ---------------------------------------------------------------------------
.depositbeta_write_csv <- function(df, path, required_cols, factor_id_cols = character(0L), bool_int_cols = character(0L)) {
  if (!is.data.frame(df)) {
    stop("`data` must be a data.frame, data.table, or path to a CSV file", call. = FALSE)
  }
  if (nrow(df) == 0L) {
    stop("Input data.frame has zero rows", call. = FALSE)
  }
  missing_cols <- setdiff(required_cols, names(df))
  if (length(missing_cols) > 0L) {
    stop(
      sprintf("Input data is missing required columns: %s", paste(missing_cols, collapse = ", ")),
      call. = FALSE
    )
  }

  # Shallow list copy so we never mutate a caller's data.table by reference.
  cols <- as.list(df)
  for (cid in intersect(factor_id_cols, names(cols))) {
    if (!is.numeric(cols[[cid]])) {
      cols[[cid]] <- as.integer(as.factor(cols[[cid]]))
    }
  }
  for (bid in intersect(bool_int_cols, names(cols))) {
    if (is.logical(cols[[bid]])) {
      cols[[bid]] <- as.integer(cols[[bid]])
    }
  }
  out_df <- structure(cols, class = "data.frame", row.names = .set_row_names(nrow(df)))

  if (requireNamespace("data.table", quietly = TRUE)) {
    data.table::fwrite(out_df, file = path, na = "")
  } else {
    utils::write.csv(out_df, file = path, row.names = FALSE, na = "")
  }
  invisible(path)
}

.depositbeta_run_cli <- function(bin_path, args, output_file = NULL) {
  run_args <- as.character(args)
  if (identical(.Platform$OS.type, "windows")) {
    needs_q <- grepl(" ", run_args, fixed = TRUE)
    if (any(needs_q)) {
      run_args[needs_q] <- shQuote(run_args[needs_q], type = "cmd")
    }
  }
  out <- suppressWarnings(system2(bin_path, args = run_args, stdout = TRUE, stderr = TRUE))
  exit_code <- attr(out, "status")
  if (!is.null(exit_code) && exit_code != 0L) {
    stop(
      sprintf(
        "`depositbeta` exited with status %d:\n%s",
        exit_code,
        paste(out, collapse = "\n")
      ),
      call. = FALSE
    )
  }
  if (!is.null(output_file)) {
    if (!file.exists(output_file)) {
      stop(sprintf("`depositbeta` did not produce expected JSON file: %s", output_file), call. = FALSE)
    }
    json_text <- paste(readLines(output_file, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  } else {
    json_text <- paste(out, collapse = "\n")
  }
  .depositbeta_parse_json(json_text)
}

.depositbeta_num_or_na <- function(x) {
  if (is.null(x)) NA_real_ else as.numeric(x)
}

.depositbeta_build_dss_result <- function(payload, vcov_type) {
  dss <- if (!is.null(payload$dss)) {
    payload$dss
  } else if (!is.null(payload$dss_asymmetric_twfe)) {
    payload$dss_asymmetric_twfe
  } else {
    payload
  }

  coefs <- dss$coefficients
  k <- length(coefs)
  terms <- vapply(coefs, function(c) as.character(c$name), character(1L))
  est <- vapply(coefs, function(c) as.numeric(c$estimate), numeric(1L))
  se <- vapply(coefs, function(c) as.numeric(c$std_error), numeric(1L))
  tstat <- vapply(coefs, function(c) as.numeric(c$t_stat), numeric(1L))
  pval <- vapply(coefs, function(c) as.numeric(c$p_value), numeric(1L))
  ci_lo <- vapply(coefs, function(c) as.numeric(c$ci_lower), numeric(1L))
  ci_hi <- vapply(coefs, function(c) as.numeric(c$ci_upper), numeric(1L))

  coef_df <- data.frame(
    term = terms,
    estimate = est,
    std.error = se,
    statistic = tstat,
    p.value = pval,
    conf.low = ci_lo,
    conf.high = ci_hi,
    stringsAsFactors = FALSE
  )

  v_obj <- dss$vcov
  if (!is.null(v_obj$matrix) && length(v_obj$matrix) == k) {
    v_mat <- matrix(0.0, nrow = k, ncol = k, dimnames = list(terms, terms))
    for (i in seq_len(k)) {
      v_mat[i, ] <- vapply(v_obj$matrix[[i]], as.numeric, numeric(1L))
    }
    attr(v_mat, "full") <- TRUE
  } else {
    v_mat <- diag(se^2, nrow = k, ncol = k)
    dimnames(v_mat) <- list(terms, terms)
    attr(v_mat, "full") <- FALSE
  }

  wald_keys <- c("baseline_symmetry", "joint_lag_symmetry", "hhi_symmetry")
  wald_rows <- list()
  for (wk in wald_keys) {
    w <- dss$wald_tests[[wk]]
    if (!is.null(w)) {
      wald_rows[[length(wald_rows) + 1L]] <- data.frame(
        test = wk,
        label = as.character(w$label),
        num_restrictions = as.integer(w$num_restrictions),
        denom_df = as.numeric(w$denom_df),
        contrast = .depositbeta_num_or_na(w$contrast_value),
        contrast_se = .depositbeta_num_or_na(w$contrast_se),
        wald_chi2 = as.numeric(w$wald_chi2),
        f_stat = as.numeric(w$f_stat),
        p_value_f = as.numeric(w$p_value_f),
        p_value_chi2 = as.numeric(w$p_value_chi2),
        stringsAsFactors = FALSE
      )
    }
  }
  wald_df <- if (length(wald_rows) > 0L) {
    do.call(rbind, wald_rows)
  } else {
    data.frame(
      test = character(0L),
      label = character(0L),
      num_restrictions = integer(0L),
      denom_df = numeric(0L),
      contrast = numeric(0L),
      contrast_se = numeric(0L),
      wald_chi2 = numeric(0L),
      f_stat = numeric(0L),
      p_value_f = numeric(0L),
      p_value_chi2 = numeric(0L),
      stringsAsFactors = FALSE
    )
  }

  pt_list <- dss$pass_through_summary
  pt_df <- if (length(pt_list) > 0L) {
    data.frame(
      hhi_level = vapply(pt_list, function(p) as.numeric(p$hhi_level), numeric(1L)),
      hike_beta = vapply(pt_list, function(p) as.numeric(p$hike_beta), numeric(1L)),
      hike_se = vapply(pt_list, function(p) as.numeric(p$hike_se), numeric(1L)),
      cut_beta = vapply(pt_list, function(p) .depositbeta_num_or_na(p$cut_beta), numeric(1L)),
      cut_se = vapply(pt_list, function(p) .depositbeta_num_or_na(p$cut_se), numeric(1L)),
      asymmetry_wedge = vapply(pt_list, function(p) .depositbeta_num_or_na(p$asymmetry_wedge), numeric(1L)),
      asymmetry_se = vapply(pt_list, function(p) .depositbeta_num_or_na(p$asymmetry_se), numeric(1L)),
      stringsAsFactors = FALSE
    )
  } else {
    data.frame(
      hhi_level = numeric(0L),
      hike_beta = numeric(0L),
      hike_se = numeric(0L),
      cut_beta = numeric(0L),
      cut_se = numeric(0L),
      asymmetry_wedge = numeric(0L),
      asymmetry_se = numeric(0L),
      stringsAsFactors = FALSE
    )
  }

  glance_df <- data.frame(
    spec = as.character(dss$spec),
    vcov_type = as.character(vcov_type),
    n_obs = as.integer(dss$n_obs),
    dropped_singletons = as.integer(dss$dropped_singletons),
    n_banks = as.integer(dss$n_banks),
    n_quarters = as.integer(dss$n_quarters),
    connected_components = as.integer(dss$connected_components),
    absorbed_fe_dof = as.integer(dss$absorbed_fe_dof),
    r2_full = as.numeric(dss$r2_full),
    r2_within = as.numeric(dss$r2_within),
    adj_r2_within = as.numeric(dss$adj_r2_within),
    rss = as.numeric(dss$rss),
    inference_df = as.numeric(v_obj$inference_df),
    psd_projected = isTRUE(v_obj$psd_projected),
    load_ms = .depositbeta_num_or_na(payload$load_ms),
    compute_ms = .depositbeta_num_or_na(payload$compute_ms),
    elapsed_ms = .depositbeta_num_or_na(payload$elapsed_ms),
    stringsAsFactors = FALSE
  )

  proj <- dss$projection
  meta <- list(
    n_bank_clusters = as.integer(v_obj$n_bank_clusters),
    n_time_clusters = as.integer(v_obj$n_time_clusters),
    n_intersection_clusters = as.integer(v_obj$n_intersection_clusters),
    dof_multiplier = as.numeric(v_obj$dof_multiplier),
    min_eigenvalue_raw = as.numeric(v_obj$min_eigenvalue_raw),
    max_iterations_used = as.integer(proj$max_iterations_used),
    total_iterations = as.integer(proj$total_iterations),
    max_orthogonality_residual = as.numeric(proj$max_orthogonality_residual),
    threads = as.integer(if (is.null(payload$threads)) 1L else payload$threads)
  )

  structure(
    list(
      coefficients = coef_df,
      vcov = v_mat,
      wald_tests = wald_df,
      pass_through = pt_df,
      glance = glance_df,
      meta = meta,
      raw = payload
    ),
    class = "depositbeta_dss"
  )
}

# ---------------------------------------------------------------------------
# Public API: DSS estimation, JMPS solvency grid, FDIC pipeline, HHI, info
# ---------------------------------------------------------------------------
depositbeta_estimate <- function(
    data,
    spec = c("asym-twfe", "asym-bank", "sym-twfe", "sym-bank", "asym-twfe-bank"),
    vcov = c("reghdfe", "fixest", "asymptotic"),
    lags = 0L,
    weighted = FALSE,
    include_hhi_main = TRUE,
    use_ap = FALSE,
    threads = 0L,
    bin = NULL) {
  spec <- match.arg(spec)
  vcov <- match.arg(vcov)
  lags <- as.integer(lags)
  threads <- as.integer(threads)
  if (is.na(lags) || lags < 0L) stop("`lags` must be a non-negative integer", call. = FALSE)
  if (is.na(threads) || threads < 0L) stop("`threads` must be a non-negative integer", call. = FALSE)

  bin_path <- depositbeta_find_bin(bin)
  tmp_json <- tempfile(pattern = "depositbeta_dss_", fileext = ".json")
  on.exit(unlink(tmp_json), add = TRUE)

  if (is.character(data) && length(data) == 1L) {
    in_csv <- normalizePath(path.expand(data), mustWork = TRUE)
  } else {
    in_csv <- tempfile(pattern = "depositbeta_in_", fileext = ".csv")
    on.exit(unlink(in_csv), add = TRUE)
    .depositbeta_write_csv(
      data,
      in_csv,
      required_cols = c("bank_id", "quarter_id", "outcome", "delta_rate", "bank_hhi"),
      factor_id_cols = c("bank_id", "quarter_id")
    )
  }

  cli_args <- c(
    "estimate",
    "--input", in_csv,
    "--output", tmp_json,
    "--spec", spec,
    "--vcov", vcov,
    "--lags", as.character(lags),
    "--vcov-matrix",
    "--quiet"
  )
  if (isTRUE(weighted)) cli_args <- c(cli_args, "--weighted")
  if (!isTRUE(include_hhi_main)) cli_args <- c(cli_args, "--no-hhi-main")
  if (isTRUE(use_ap)) cli_args <- c(cli_args, "--ap")
  if (threads > 0L) cli_args <- c(cli_args, "--threads", as.character(threads))

  payload <- .depositbeta_run_cli(bin_path, cli_args, output_file = tmp_json)
  .depositbeta_build_dss_result(payload, vcov_type = vcov)
}

depositbeta_jmps <- function(
    banks,
    pricing = c("convexity", "duration", "zero-coupon", "par-coupon"),
    haircut = 0.0,
    shocks_bps = c(100, 200, 300, 400),
    run_fractions = c(0.0, 0.5, 1.0),
    senior_wholesale = FALSE,
    threads = 0L,
    bin = NULL) {
  pricing <- match.arg(pricing)
  haircut <- as.numeric(haircut)[1L]
  threads <- as.integer(threads)
  if (!is.finite(haircut) || haircut < 0.0 || haircut >= 1.0) {
    stop("`haircut` must be finite and in [0, 1)", call. = FALSE)
  }
  if (length(shocks_bps) == 0L) stop("`shocks_bps` must be non-empty", call. = FALSE)
  if (length(run_fractions) == 0L) stop("`run_fractions` must be non-empty", call. = FALSE)
  if (is.na(threads) || threads < 0L) stop("`threads` must be a non-negative integer", call. = FALSE)

  bin_path <- depositbeta_find_bin(bin)
  tmp_json <- tempfile(pattern = "depositbeta_jmps_", fileext = ".json")
  on.exit(unlink(tmp_json), add = TRUE)

  if (is.character(banks) && length(banks) == 1L) {
    in_csv <- normalizePath(path.expand(banks), mustWork = TRUE)
  } else {
    in_csv <- tempfile(pattern = "depositbeta_banks_", fileext = ".csv")
    on.exit(unlink(in_csv), add = TRUE)
    .depositbeta_write_csv(
      banks,
      in_csv,
      required_cols = c(
        "bank_id", "cash_and_reserves", "insured_deposits", "uninsured_deposits",
        "secured_wholesale", "unsecured_other_liabilities", "book_equity",
        "htm_book", "htm_dur", "htm_conv",
        "afs_book", "afs_dur", "afs_conv",
        "loan_book", "loan_dur", "loan_conv"
      ),
      factor_id_cols = c("bank_id"),
      bool_int_cols = c("aoci_opt_out")
    )
  }

  cli_args <- c(
    "estimate",
    "--input", in_csv,
    "--output", tmp_json,
    "--pricing", pricing,
    "--haircut", sprintf("%.17g", haircut),
    "--shocks-bps", paste(sprintf("%.17g", as.numeric(shocks_bps)), collapse = ","),
    "--run-fractions", paste(sprintf("%.17g", as.numeric(run_fractions)), collapse = ","),
    "--quiet"
  )
  if (isTRUE(senior_wholesale)) cli_args <- c(cli_args, "--senior-wholesale")
  if (threads > 0L) cli_args <- c(cli_args, "--threads", as.character(threads))

  payload <- .depositbeta_run_cli(bin_path, cli_args, output_file = tmp_json)
  cells <- payload$grid_cells
  grid_df <- data.frame(
    rate_shock_decimal = vapply(cells, function(c) as.numeric(c$rate_shock_decimal), numeric(1L)),
    rate_shock_bps = vapply(cells, function(c) as.numeric(c$rate_shock_bps), numeric(1L)),
    run_fraction = vapply(cells, function(c) as.numeric(c$run_fraction), numeric(1L)),
    n_banks = vapply(cells, function(c) as.integer(c$n_banks), integer(1L)),
    total_book_assets = vapply(cells, function(c) as.numeric(c$total_book_assets), numeric(1L)),
    total_mtm_loss = vapply(cells, function(c) as.numeric(c$total_mtm_loss), numeric(1L)),
    total_htm_loss = vapply(cells, function(c) as.numeric(c$total_htm_loss), numeric(1L)),
    total_afs_loss = vapply(cells, function(c) as.numeric(c$total_afs_loss), numeric(1L)),
    total_loan_loss = vapply(cells, function(c) as.numeric(c$total_loan_loss), numeric(1L)),
    total_unrecognized_loss = vapply(cells, function(c) as.numeric(c$total_unrecognized_loss), numeric(1L)),
    n_mtm_insolvent = vapply(cells, function(c) as.integer(c$n_mtm_insolvent), integer(1L)),
    mtm_insolvent_asset_share = vapply(cells, function(c) as.numeric(c$mtm_insolvent_asset_share), numeric(1L)),
    n_run_insolvent = vapply(cells, function(c) as.integer(c$n_run_insolvent), integer(1L)),
    run_insolvent_asset_share = vapply(cells, function(c) as.numeric(c$run_insolvent_asset_share), numeric(1L)),
    total_insured_shortfall = vapply(cells, function(c) as.numeric(c$total_insured_shortfall), numeric(1L)),
    uninsured_deposits_at_insolvent_banks = vapply(
      cells,
      function(c) as.numeric(c$uninsured_deposits_at_insolvent_banks),
      numeric(1L)
    ),
    system_mtm_equity_ratio = vapply(cells, function(c) as.numeric(c$system_mtm_equity_ratio), numeric(1L)),
    stringsAsFactors = FALSE
  )

  thr <- payload$thresholds
  sample <- thr$sample_banks
  sample_df <- if (length(sample) > 0L) {
    data.frame(
      bank_id = vapply(sample, function(b) as.numeric(b$bank_id), numeric(1L)),
      critical_shock_mtm_equity = vapply(sample, function(b) .depositbeta_num_or_na(b$critical_shock_mtm_equity), numeric(1L)),
      critical_shock_run_50pct = vapply(sample, function(b) .depositbeta_num_or_na(b$critical_shock_run_50pct), numeric(1L)),
      critical_shock_run_100pct = vapply(sample, function(b) .depositbeta_num_or_na(b$critical_shock_run_100pct), numeric(1L)),
      stringsAsFactors = FALSE
    )
  } else {
    data.frame(
      bank_id = numeric(0L),
      critical_shock_mtm_equity = numeric(0L),
      critical_shock_run_50pct = numeric(0L),
      critical_shock_run_100pct = numeric(0L),
      stringsAsFactors = FALSE
    )
  }

  structure(
    list(
      n_banks = as.integer(payload$n_banks),
      grid = grid_df,
      thresholds = list(
        n_banks = as.integer(thr$n_banks),
        n_mtm_breach_within_bound = as.integer(thr$n_mtm_breach_within_bound),
        median_critical_shock_mtm_bps = .depositbeta_num_or_na(thr$median_critical_shock_mtm_bps),
        n_run50_breach_within_bound = as.integer(thr$n_run50_breach_within_bound),
        median_critical_shock_run50_bps = .depositbeta_num_or_na(thr$median_critical_shock_run50_bps),
        n_run100_breach_within_bound = as.integer(thr$n_run100_breach_within_bound),
        median_critical_shock_run100_bps = .depositbeta_num_or_na(thr$median_critical_shock_run100_bps),
        sample_banks = sample_df
      ),
      timing = list(
        load_ms = .depositbeta_num_or_na(payload$load_ms),
        compute_ms = .depositbeta_num_or_na(payload$compute_ms),
        elapsed_ms = .depositbeta_num_or_na(payload$elapsed_ms),
        threads = as.integer(if (is.null(payload$threads)) 1L else payload$threads)
      ),
      raw = payload
    ),
    class = "depositbeta_jmps"
  )
}

depositbeta_fdic <- function(
    call_reports,
    sod,
    ust,
    tenor = "2Y",
    spec = c("asym-twfe", "asym-bank", "sym-twfe", "sym-bank", "asym-twfe-bank"),
    vcov = c("reghdfe", "fixest", "asymptotic"),
    lags = 0L,
    weighted = FALSE,
    include_hhi_main = TRUE,
    use_ap = FALSE,
    threads = 0L,
    bin = NULL) {
  spec <- match.arg(spec)
  vcov <- match.arg(vcov)
  bin_path <- depositbeta_find_bin(bin)
  tmp_json <- tempfile(pattern = "depositbeta_fdic_", fileext = ".json")
  on.exit(unlink(tmp_json), add = TRUE)

  cli_args <- c(
    "estimate",
    "--input", normalizePath(path.expand(call_reports), mustWork = TRUE),
    "--sod", normalizePath(path.expand(sod), mustWork = TRUE),
    "--ust", normalizePath(path.expand(ust), mustWork = TRUE),
    "--tenor", as.character(tenor),
    "--output", tmp_json,
    "--spec", spec,
    "--vcov", vcov,
    "--lags", as.character(as.integer(lags)),
    "--vcov-matrix",
    "--quiet"
  )
  if (isTRUE(weighted)) cli_args <- c(cli_args, "--weighted")
  if (!isTRUE(include_hhi_main)) cli_args <- c(cli_args, "--no-hhi-main")
  if (isTRUE(use_ap)) cli_args <- c(cli_args, "--ap")
  if (as.integer(threads) > 0L) cli_args <- c(cli_args, "--threads", as.character(as.integer(threads)))

  payload <- .depositbeta_run_cli(bin_path, cli_args, output_file = tmp_json)
  .depositbeta_build_dss_result(payload, vcov_type = vcov)
}

depositbeta_hhi <- function(sod, scale = c("unit", "doj"), bin = NULL) {
  scale <- match.arg(scale)
  bin_path <- depositbeta_find_bin(bin)
  payload <- .depositbeta_run_cli(
    bin_path,
    c("hhi", "--sod", normalizePath(path.expand(sod), mustWork = TRUE), "--scale", scale)
  )
  rows <- payload$state_hhi
  df <- data.frame(
    state = vapply(rows, function(r) as.character(r$state), character(1L)),
    year = vapply(rows, function(r) as.integer(r$year), integer(1L)),
    hhi = vapply(rows, function(r) as.numeric(r$hhi), numeric(1L)),
    stringsAsFactors = FALSE
  )
  attr(df, "n_sod_rows") <- as.integer(payload$n_sod_rows)
  attr(df, "elapsed_ms") <- as.numeric(payload$elapsed_ms)
  df
}

depositbeta_info <- function(bin = NULL) {
  .depositbeta_run_cli(depositbeta_find_bin(bin), c("info"))
}

# ---------------------------------------------------------------------------
# S3 methods for tidy R ergonomics
# ---------------------------------------------------------------------------
coef.depositbeta_dss <- function(object, ...) {
  stats::setNames(object$coefficients$estimate, object$coefficients$term)
}

vcov.depositbeta_dss <- function(object, ...) {
  object$vcov
}

tidy.depositbeta_dss <- function(x, ...) {
  x$coefficients
}

print.depositbeta_dss <- function(x, digits = 5L, ...) {
  g <- x$glance
  cat(sprintf(
    "DSS Deposit-Channel Pass-Through (%s, vcov=%s)\n",
    g$spec, g$vcov_type
  ))
  cat(sprintf(
    "N = %d (dropped = %d) | Banks = %d | Quarters = %d | R2 = %.4f | Within R2 = %.4f\n\n",
    g$n_obs, g$dropped_singletons, g$n_banks, g$n_quarters, g$r2_full, g$r2_within
  ))
  print(x$coefficients, digits = digits, row.names = FALSE)
  if (nrow(x$wald_tests) > 0L) {
    cat("\nWald Symmetry Tests:\n")
    print(x$wald_tests[, c("test", "f_stat", "p_value_f", "p_value_chi2")], digits = digits, row.names = FALSE)
  }
  cat(sprintf(
    "\nTiming: load = %.2f ms, compute = %.2f ms, elapsed = %.2f ms (%d threads)\n",
    g$load_ms, g$compute_ms, g$elapsed_ms, x$meta$threads
  ))
  invisible(x)
}

summary.depositbeta_dss <- function(object, ...) {
  print.depositbeta_dss(object, ...)
}

print.depositbeta_jmps <- function(x, digits = 4L, ...) {
  cat(sprintf("JMPS (2023) Bank Solvency Grid (N = %d banks)\n\n", x$n_banks))
  cols <- c(
    "rate_shock_bps", "run_fraction", "total_mtm_loss",
    "n_mtm_insolvent", "n_run_insolvent", "run_insolvent_asset_share",
    "total_insured_shortfall"
  )
  print(x$grid[, cols, drop = FALSE], digits = digits, row.names = FALSE)
  cat(sprintf(
    "\nMedian critical shocks (bps): MTM = %.1f | 50%% Run = %.1f | 100%% Run = %.1f\n",
    x$thresholds$median_critical_shock_mtm_bps,
    x$thresholds$median_critical_shock_run50_bps,
    x$thresholds$median_critical_shock_run100_bps
  ))
  cat(sprintf(
    "Timing: load = %.2f ms, compute = %.2f ms, elapsed = %.2f ms (%d threads)\n",
    x$timing$load_ms, x$timing$compute_ms, x$timing$elapsed_ms, x$timing$threads
  ))
  invisible(x)
}

# ---------------------------------------------------------------------------
# Runnable self-contained example when executed via `Rscript wrappers/r/depositbeta.R`
# ---------------------------------------------------------------------------
if (sys.nframe() == 0L) {
  set.seed(42L)
  n_banks <- 30L
  n_q <- 20L
  dr_t <- rnorm(n_q, mean = 0.0005, sd = 0.004)
  panel <- data.frame(
    bank_id = rep(seq_len(n_banks), each = n_q),
    quarter_id = rep(seq_len(n_q), times = n_banks),
    delta_rate = rep(dr_t, times = n_banks),
    bank_hhi = runif(n_banks * n_q, min = 0.08, max = 0.38)
  )
  panel$outcome <- rep(rnorm(n_banks, 0, 0.002), each = n_q) +
    0.42 * pmax(panel$delta_rate, 0) +
    0.58 * pmin(panel$delta_rate, 0) -
    0.25 * pmax(panel$delta_rate, 0) * panel$bank_hhi -
    0.10 * pmin(panel$delta_rate, 0) * panel$bank_hhi +
    rnorm(nrow(panel), 0, 0.0008)

  fit <- depositbeta_estimate(panel, spec = "asym-bank", vcov = "reghdfe")
  print(fit)
}
