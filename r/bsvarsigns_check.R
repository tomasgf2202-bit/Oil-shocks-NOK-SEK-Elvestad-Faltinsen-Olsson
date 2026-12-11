# The baseline re-estimated in the R package bsvarSIGNs (3.0) and compared with our Python estimates.
#
# Input:   data/processed/restricted/bsvarsigns_input.csv, written by scripts/18_export_for_r.py
#          (contains the LSEG swap differential: restricted, never distributed; no rows are printed)
# Compared with: results/tables/baseline_nok_minus_sek.csv
# Output:  output/tables/bsvarsigns.csv and bsvarsigns_compare.csv (model output only, no data rows);
#          then `python scripts/12_no_block_exogeneity.py --add-r` adds the R rows to no_block_exogeneity_compare.csv
#
# Same as Python: variables and order, sample (2001-04 to 2026-06), 6 lags, month and COVID dummies,
#   identification (broad AI-GPR and VIX by Cholesky ordering = zero restrictions; supply, aggregate demand
#   and oil-specific demand by impact sign restrictions), global variables do not respond on impact to the
#   five country shocks, explosive draws reported separately (Python rejects them).
# Different from Python (so the check is approximate, not exact):
#   - no block exogeneity on the LAGS: Norway and Sweden can affect the global variables with a lag here, not
#     in Python. bsvarSIGNs' small-open-economy option (`foreign`) would impose it, but it refuses zero
#     restrictions (checked in the 3.0 source), which our GPR/VIX ordering needs;
#   - bsvarSIGNs' own Minnesota prior instead of our lambda by marginal likelihood: its single-unit-root dummy
#     is kept as the closest match to our dummy-initial-observation prior, its sum-of-coefficients dummy is
#     switched off, and there is no 0.9 prior mean for the stationary variables;
#   - its own sampler for the sign- and zero-restricted rotations (Arias, Rubio-Ramirez and Waggoner 2018).
#
# Run (from the package folder, after install.packages("bsvarSIGNs"); about 25 minutes):
#   python scripts/18_export_for_r.py
#   Rscript r/bsvarsigns_check.R
#
# Checked against bsvarSIGNs 3.0: sign_irf entries are 1 / -1 (sign), 0 (zero restriction), NA (unrestricted),
# indexed [variable, shock, horizon]. `stationary = TRUE` sets the prior mean to 0 (white noise), FALSE to 1
# (random walk); the help text words this the other way round, the source (PriorBSVARSIGN) is as used here.
# Packages are installed in the user library (LOCALAPPDATA/R/win-library/<version>) on Windows.

user_lib <- file.path(Sys.getenv("LOCALAPPDATA"), "R", "win-library",
                      paste(R.version$major, sub("\\..*", "", R.version$minor), sep = "."))
if (dir.exists(user_lib)) .libPaths(c(user_lib, .libPaths()))

suppressPackageStartupMessages(library(bsvarSIGNs))

S <- 1000L                                                # posterior draws
set.seed(20261029)

# ---- paths: the package folder is one level above this script; DATA_DIR and OUTPUT_DIR as in model/config.py
file_arg <- grep("^--file=", commandArgs(FALSE), value = TRUE)
root <- if (length(file_arg)) normalizePath(file.path(dirname(sub("^--file=", "", file_arg)), "..")) else getwd()
setting <- function(name) {
  v <- Sys.getenv(name)
  env <- file.path(root, ".env")
  if (v == "" && file.exists(env)) {
    line <- grep(sprintf("^\\s*%s\\s*=", name), readLines(env, warn = FALSE), value = TRUE)
    if (length(line)) v <- gsub("^['\"]|['\"]$", "", trimws(sub("^[^=]*=", "", line[1])))
  }
  v
}
data_dir <- if (nzchar(setting("DATA_DIR"))) setting("DATA_DIR") else file.path(root, "data")
out_dir <- if (nzchar(setting("OUTPUT_DIR"))) setting("OUTPUT_DIR") else file.path(root, "output")
results_tables <- file.path(root, "results", "tables")    # the stored baseline it is compared with
out_tables <- file.path(out_dir, "tables")
dir.create(out_tables, recursive = TRUE, showWarnings = FALSE)

# ---- data (no rows are printed: the file contains the restricted swap differential)
d <- read.csv(file.path(data_dir, "processed", "restricted", "bsvarsigns_input.csv"))
cat(sprintf("data %s to %s\n", d$month[1], d$month[nrow(d)]))
vars <- c("gpr_ai", "lvix", "oil_prod", "worldip_g", "rbrent",
          "neer_no", "neer_se", "swap2y_diff", "cpi_diff", "act_diff_ip")
Y <- as.matrix(d[, vars])
X <- as.matrix(d[, grep("^(m[0-9]+|covid[0-9]+)$", names(d))])
X <- X[, colSums(X) > 0, drop = FALSE]
N <- ncol(Y); p <- 6L; H <- 24L
cat(sprintf("T = %d, N = %d, p = %d, exogenous = %d, S = %d\n", nrow(Y), N, p, ncol(X), S))

# ---- identification on impact: sign_irf[variable, shock column]
# bsvarSIGNs (Arias, Rubio-Ramirez & Waggoner 2018) needs the shock columns ordered by number of zero
# restrictions, most first (z_j <= N - j). So: columns 1-5 = country shocks (5 zeros each), 6-8 = oil shocks
# (2 zeros), 9 = global risk (1 zero), 10 = geopolitical (none). `col` maps our shock names to columns.
shocks <- c("geopolitical", "global_risk", "supply", "aggregate_demand", "oil_specific_demand")
col <- c(geopolitical = 10, global_risk = 9, supply = 6, aggregate_demand = 7, oil_specific_demand = 8)
sign_irf <- array(NA_real_, c(N, N, 1))
sign_irf[1, col["geopolitical"], 1] <- 1    # GPR rises after its own shock (Cholesky diagonal > 0)
sign_irf[2, col["global_risk"], 1] <- 1     # VIX rises after the global-risk shock
sign_irf[1, col[2:5], 1] <- 0               # GPR first: no impact response to the later global shocks
sign_irf[2, col[3:5], 1] <- 0               # VIX second: no impact response to the oil shocks
sign_irf[1:5, 1:5, 1] <- 0                  # global block does not respond on impact to country shocks
# rows 3-5 = oil_prod, worldip_g, rbrent (identify.SIGNS in model/)
sign_irf[3:5, col["supply"], 1] <- c(-1, -1, 1)               # supply (adverse)
sign_irf[3:5, col["aggregate_demand"], 1] <- c(1, 1, 1)       # aggregate demand
sign_irf[3:5, col["oil_specific_demand"], 1] <- c(1, -1, 1)   # oil-specific demand

# prior mean 0 for the growth-rate variable (as delta = 0 in Python), random walk for the rest
stationary <- vars == "worldip_g"

spec <- specify_bsvarSIGN$new(Y, p = p, sign_irf = sign_irf, exogenous = X, stationary = stationary)
# dummy-observation priors (rows 1-2 of hyper: mu = sum-of-coefficients, delta = single-unit-root; the dummy
# observations are divided by these, so a huge value switches one off). The baseline has no sum-of-coefficients
# prior and a dummy-initial-observation prior (Giannone, Lenza and Primiceri 2015, phi = 1), closest to the
# single-unit-root dummy with weight 1.
spec$prior$hyper[1, ] <- 1e6
# overall Minnesota tightness: the baseline's lambda = 0.1 (hyper row 3; the package default is 0.2 and it is
# only estimated if spec$estimate_hyper() is called, which we do not, to stay close to the baseline)
spec$prior$hyper[3, ] <- 0.1

# With zero restrictions, bsvarSIGNs reweights the draws by importance weights (Arias, Rubio-Ramirez &
# Waggoner 2018, conditionally agnostic prior) and RESAMPLES them. With ~30 zero restrictions the weights
# collapse on one draw (all resampled draws identical). Our Python code uses no weights:
# it draws the oil-block rotation uniformly, i.e. the package's draws BEFORE reweighting. So we keep the
# unweighted draws (like-for-like with Python) and the weights (for the ARW-weighted version and its ESS).
assignInNamespace("importance_sampling", function(posterior) {
  w <- posterior$posterior$w
  posterior$posterior$ess <- sum(w)^2 / sum(w^2)
  posterior
}, ns = "bsvarSIGNs")
post <- estimate(spec, S = S)
w <- post$posterior$w
cat(sprintf("importance weights: ESS = %.1f of %d draws\n", post$posterior$ess, S))
irf <- compute_impulse_responses(post, horizon = H)      # [variable, shock, horizon + 1, draw]
cat("IRF array:", paste(dim(irf), collapse = " x "), "\n")

# ---- explosive draws (Python rejects them): largest modulus of the companion matrix, per draw
A <- post$posterior$A                                     # [N, K, draw]; first N * p columns = lags
max_root <- apply(A, 3, function(a) {
  comp <- matrix(0, N * p, N * p)
  comp[1:N, ] <- a[, 1:(N * p)]
  if (p > 1) comp[(N + 1):(N * p), 1:(N * (p - 1))] <- diag(N * (p - 1))
  max(Mod(eigen(comp, only.values = TRUE)$values))
})
stable <- max_root < 1
cat(sprintf("explosive share: %.3f (%d of %d draws stable)\n", mean(!stable), sum(stable), length(stable)))
cat("largest root, quantiles 5/50/95%:", round(quantile(max_root, c(0.05, 0.5, 0.95)), 4), "\n")
hyp <- post$posterior$hyper                               # rows 1-3: mu, delta, lambda (PriorBSVARSIGN)
cat("Minnesota lambda (estimated), median [5%, 95%]:", round(quantile(hyp[3, ], c(0.5, 0.05, 0.95)), 3), "\n")
# Python compares on stable draws; if bsvarSIGNs gives too few, compare on all draws and say so
cmp_draws <- if (mean(stable) >= 0.5) "stable" else "all"
cat("comparison uses", cmp_draws, "bsvarSIGNs draws\n")

# ---- summaries: NOK - SEK, NOK, SEK, real Brent
# draws: "all" / "stable" = unweighted (like Python); "all_weighted" = ARW importance weights
wq <- function(x, wt, probs) {                            # weighted quantiles
  o <- order(x); cw <- cumsum(wt[o]) / sum(wt)
  sapply(probs, function(pr) x[o][which(cw >= pr)[1]])
}
i_no <- which(vars == "neer_no"); i_se <- which(vars == "neer_se"); i_b <- which(vars == "rbrent")
hs <- c(0, 3, 6, 12, 24)
rows <- list()
for (draws in c("all", if (any(stable)) "stable", "all_weighted")) {
  keep <- if (draws == "stable") stable else rep(TRUE, length(stable))
  wt <- if (draws == "all_weighted") w else rep(1, length(stable))
  wt <- wt[keep]
  for (sh in shocks) for (h in hs) {
    s <- col[[sh]]
    no <- irf[i_no, s, h + 1, keep]; se <- irf[i_se, s, h + 1, keep]; dd <- no - se
    q <- wq(dd, wt, c(0.05, 0.16, 0.5, 0.84, 0.95))
    rows[[length(rows) + 1]] <- data.frame(
      draws = draws, shock = sh, h = h,
      diff_median = q[3], diff_p16 = q[2], diff_p84 = q[4], diff_p05 = q[1], diff_p95 = q[5],
      P_diff_gt0 = sum(wt[dd > 0]) / sum(wt),
      NO_median = wq(no, wt, 0.5), SE_median = wq(se, wt, 0.5),
      brent_median = wq(irf[i_b, s, h + 1, keep], wt, 0.5))
  }
}
res <- do.call(rbind, rows)
write.csv(res, file.path(out_tables, "bsvarsigns.csv"), row.names = FALSE)

# ---- comparison with the Python run (Python: stable draws; bsvarSIGNs: `cmp_draws`)
py <- read.csv(file.path(results_tables, "baseline_nok_minus_sek.csv"), check.names = FALSE)
r <- res[res$draws == cmp_draws, ]
cmp <- merge(py[, c("shock", "h", "diff_median", "diff_p16", "diff_p84", "P(diff>0)", "NO_median", "SE_median",
                    "brent_median")],
             r[, c("shock", "h", "diff_median", "diff_p16", "diff_p84", "P_diff_gt0", "NO_median", "SE_median",
                   "brent_median")],
             by = c("shock", "h"), suffixes = c("_py", "_r"))
cmp$same_sign <- sign(cmp$diff_median_py) == sign(cmp$diff_median_r)
cmp$py_in_r68 <- cmp$diff_median_py >= cmp$diff_p16_r & cmp$diff_median_py <= cmp$diff_p84_r
cmp$r_in_py68 <- cmp$diff_median_r >= cmp$diff_p16_py & cmp$diff_median_r <= cmp$diff_p84_py
cmp <- cmp[order(match(cmp$shock, shocks), cmp$h), ]
write.csv(cmp, file.path(out_tables, "bsvarsigns_compare.csv"), row.names = FALSE)

cat(sprintf("\nNOK - SEK, median [68%%] -- Python (stable draws) vs bsvarSIGNs (%s draws)\n", cmp_draws))
print(data.frame(shock = cmp$shock, h = cmp$h,
                 python = sprintf("%+.2f [%+.2f, %+.2f]", cmp$diff_median_py, cmp$diff_p16_py, cmp$diff_p84_py),
                 bsvarSIGNs = sprintf("%+.2f [%+.2f, %+.2f]", cmp$diff_median_r, cmp$diff_p16_r, cmp$diff_p84_r),
                 same_sign = cmp$same_sign, py_in_r68 = cmp$py_in_r68), row.names = FALSE)
key <- cmp$shock %in% c("geopolitical", "supply") & cmp$h %in% c(3, 6, 12)
cat(sprintf("\nKey cells (geopolitical and supply, 3-12 m): same sign %d of %d; Python median inside R 68%% band %d of %d\n",
            sum(cmp$same_sign[key]), sum(key), sum(cmp$py_in_r68[key]), sum(key)))
