#!/usr/bin/env Rscript
# Independent R 4.5.3 Cross-Verification Engine (75 Core Parity Checks)
# Verifies:
# 1) metafor::rma(method="REML", test="knha") for 21-RCT SAE (log RR & ARD) and 15/14-RCT Mortality (ARD & log RR)
# 2) Same-family concurrent-era FAERS adjusted reporting-composition GLMs (all 5 families x 5 core endpoints = 25 GLMs)
# 3) Non-HCP-vs-HCP Reporter-Channel Divergence Index (RCDI) Interaction GLMs
# 4) Supplementary drug-family staggered Canada Vigilance WLS-seasonality-HAC ITS (sandwich::NeweyWest)
# 5) DerSimonian-Laird sensitivity & 26-PT Empirical Null MLE

suppressPackageStartupMessages({
  library(jsonlite)
  library(metafor)
  library(sandwich)
})

args <- commandArgs(trailingOnly = TRUE)
in_dir <- args[1]
out_json <- args[2]

payload <- fromJSON(file.path(in_dir, "r_crosscheck_input.json"), simplifyVector = FALSE)

# 1. REML + KNHA via metafor::rma
reml_knha_parity <- list()
for (nm in names(payload$reml_knha_specs)) {
  sp <- payload$reml_knha_specs[[nm]]
  yi <- unlist(sp$yi); sei <- unlist(sp$sei)
  fit <- rma(yi = yi, sei = sei, method = "REML", test = "knha", control = list(stepadj = 0.5, maxiter = 1000))
  r_mu <- as.numeric(fit$b[1, 1])
  r_se <- as.numeric(fit$se)
  r_tau2 <- as.numeric(fit$tau2)
  reml_knha_parity[[nm]] <- list(
    r_mu = r_mu, py_mu = sp$py_mu, abs_diff_mu = abs(r_mu - sp$py_mu),
    r_se_knha = r_se, py_se_knha_raw = sp$py_se_knha_raw, abs_diff_se = abs(r_se - sp$py_se_knha_raw),
    r_tau2 = r_tau2, py_tau2 = sp$py_tau2, abs_diff_tau2 = abs(r_tau2 - sp$py_tau2),
    r_i2 = as.numeric(fit$I2), r_ci_lb = as.numeric(fit$ci.lb), r_ci_ub = as.numeric(fit$ci.ub)
  )
}

# 2. FAERS Same-Family Reporting Composition GLMs
tost_parity <- list()
for (nm in names(payload$tost_specs)) {
  sp <- payload$tost_specs[[nm]]
  df <- read.csv(file.path(in_dir, sp$csv))
  fit <- glm(y ~ bio + age_ge65 + age_miss + sex_female + hcp + yr_c + is_us, data = df, family = binomial())
  cf <- summary(fit)$coefficients
  b <- as.numeric(cf["bio", "Estimate"])
  se <- as.numeric(cf["bio", "Std. Error"])
  lo90 <- exp(b - qnorm(0.95) * se)
  hi90 <- exp(b + qnorm(0.95) * se)
  p_tost <- max(pnorm((b - log(0.80)) / se, lower.tail = FALSE), pnorm((log(1.25) - b) / se, lower.tail = FALSE))
  tost_parity[[nm]] <- list(
    r_beta = b, r_se = se, r_aror = exp(b), r_lo90 = lo90, r_hi90 = hi90, r_p_tost = p_tost,
    py_beta = sp$py_beta, abs_diff_beta = abs(b - sp$py_beta)
  )
}

# 3. Consumer-vs-HCP Reporter Divergence Interaction GLMs
nocebo_parity <- list()
for (nm in names(payload$nocebo_specs)) {
  sp <- payload$nocebo_specs[[nm]]
  df <- read.csv(file.path(in_dir, sp$csv))
  if ("family" %in% names(df) && length(unique(df$family)) > 1) {
    fit <- glm(y ~ bio * consumer + age_ge65 + age_miss + sex_female + yr_c + is_us + factor(family), data = df, family = binomial())
  } else {
    fit <- glm(y ~ bio * consumer + age_ge65 + age_miss + sex_female + yr_c + is_us, data = df, family = binomial())
  }
  cf <- summary(fit)$coefficients
  b_int <- as.numeric(cf["bio:consumer", "Estimate"])
  se_int <- as.numeric(cf["bio:consumer", "Std. Error"])
  p_int <- as.numeric(cf["bio:consumer", "Pr(>|z|)"])
  nocebo_parity[[nm]] <- list(
    r_ndi = exp(b_int), r_beta_int = b_int, r_se_int = se_int, r_p_int = p_int,
    py_beta_int = sp$py_beta_int, abs_diff_beta = abs(b_int - sp$py_beta_int)
  )
}

# 4. Supplementary Drug-Family Staggered Canada Vigilance WLS-Seasonality-HAC ITS
staggered_its_parity <- list()
for (nm in names(payload$staggered_its_specs)) {
  sp <- payload$staggered_its_specs[[nm]]
  df <- read.csv(file.path(in_dir, sp$csv))
  df$q2 <- as.numeric(df$qtr == 2)
  df$q3 <- as.numeric(df$qtr == 3)
  df$q4 <- as.numeric(df$qtr == 4)
  fit <- lm(rate_pct ~ t + post + t_after + q2 + q3 + q4, data = df, weights = pmax(1, n_all))
  V_nw <- NeweyWest(fit, lag = as.integer(sp$lag), prewhite = FALSE, adjust = FALSE)
  se_nw <- sqrt(diag(V_nw))
  b_lvl <- as.numeric(coef(fit)["post"])
  b_slp <- as.numeric(coef(fit)["t_after"])
  staggered_its_parity[[nm]] <- list(
    r_level = b_lvl, py_level = sp$py_level, abs_diff_level = abs(b_lvl - sp$py_level),
    r_level_se = as.numeric(se_nw["post"]), py_level_se = sp$py_level_se,
    abs_diff_level_se = abs(as.numeric(se_nw["post"]) - sp$py_level_se),
    r_slope = b_slp, py_slope = sp$py_slope, abs_diff_slope = abs(b_slp - sp$py_slope),
    r_slope_se = as.numeric(se_nw["t_after"]), py_slope_se = sp$py_slope_se,
    abs_diff_slope_se = abs(as.numeric(se_nw["t_after"]) - sp$py_slope_se),
    lag = as.integer(sp$lag)
  )
}

# 5. DerSimonian-Laird Sensitivity Parity
dl_pool <- function(yi, sei) {
  vi <- sei^2; wi <- 1 / vi; k <- length(yi)
  mu_fe <- sum(wi * yi) / sum(wi)
  Q <- sum(wi * (yi - mu_fe)^2)
  C <- sum(wi) - sum(wi^2) / sum(wi)
  tau2 <- max(0, (Q - (k - 1)) / C)
  w_re <- 1 / (vi + tau2)
  mu_re <- sum(w_re * yi) / sum(w_re)
  list(est = exp(mu_re))
}
dl_parity <- list()
for (nm in names(payload$dl_specs)) {
  sp <- payload$dl_specs[[nm]]
  res <- dl_pool(unlist(sp$yi), unlist(sp$sei))
  dl_parity[[nm]] <- list(r_est = res$est, py_est = sp$py_est, abs_diff_est = abs(res$est - sp$py_est))
}

# 6. 30-PT Negative-Control Empirical Null MLE Parity
emp_parity <- list()
for (nm in names(payload$empnull_specs)) {
  sp <- payload$empnull_specs[[nm]]
  y <- unlist(sp$log_ors); s <- unlist(sp$ses)
  nll <- function(par) {
    mu <- par[1]; sig <- exp(par[2]); v <- s^2 + sig^2
    0.5 * sum(log(2 * pi * v) + ((y - mu)^2) / v)
  }
  opt <- optim(c(mean(y), log(max(0.05, sd(y)))), nll, method = "BFGS")
  emp_parity[[nm]] <- list(
    r_mu = opt$par[1], r_sigma = exp(opt$par[2]),
    py_mu = sp$py_mu, py_sigma = sp$py_sigma,
    abs_diff_mu = abs(opt$par[1] - sp$py_mu), abs_diff_sigma = abs(exp(opt$par[2]) - sp$py_sigma)
  )
}

writeLines(capture.output(sessionInfo()), file.path(dirname(out_json), "r_session_info.txt"))

max_reml <- max(sapply(reml_knha_parity, function(x) max(x$abs_diff_mu, x$abs_diff_se)))
max_tost <- max(sapply(tost_parity, function(x) x$abs_diff_beta))
max_noc  <- max(sapply(nocebo_parity, function(x) x$abs_diff_beta))
max_sits <- max(sapply(staggered_its_parity, function(x) max(x$abs_diff_level, x$abs_diff_slope, x$abs_diff_level_se, x$abs_diff_slope_se)))
max_dl   <- max(sapply(dl_parity, function(x) x$abs_diff_est))
max_emp  <- max(sapply(emp_parity, function(x) x$abs_diff_mu))
n_checks <- length(reml_knha_parity) + length(tost_parity) + length(nocebo_parity) + length(staggered_its_parity) + length(dl_parity) + length(emp_parity)

out <- list(
  r_version = R.version.string,
  metafor_version = as.character(packageVersion("metafor")),
  reml_knha_parity = reml_knha_parity,
  tost_parity = tost_parity,
  nocebo_parity = nocebo_parity,
  staggered_its_parity = staggered_its_parity,
  dl_parity = dl_parity,
  emp_parity = emp_parity,
  parity_summary = list(
    total_parity_checks = n_checks,
    max_abs_diff_reml_knha = max_reml,
    max_abs_diff_tost_beta = max_tost,
    max_abs_diff_nocebo_beta = max_noc,
    max_abs_diff_staggered_its = max_sits,
    max_abs_diff_dl = max_dl,
    max_abs_diff_empnull_mu = max_emp
  )
)
write_json(out, out_json, auto_unbox = TRUE, pretty = TRUE, digits = 14)
cat(sprintf("[R 4.5.3 + metafor %s CROSS-CHECK COMPLETE] %d checks | dREML=%.2e | dGLM=%.2e | dRCDI=%.2e | dSITS=%.2e | dDL=%.2e | dEmp=%.2e\n",
            as.character(packageVersion("metafor")), n_checks, max_reml, max_tost, max_noc, max_sits, max_dl, max_emp))
