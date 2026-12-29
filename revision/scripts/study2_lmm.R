# Study 2 re-analysis for the Array revision (R1.2, R1.4, R2.4, R2.5, R5.1).
# Usage: Rscript study2_lmm.R <cohort: orig13|all44> <out_prefix>
suppressPackageStartupMessages({library(lme4); library(lmerTest)})
args <- commandArgs(trailingOnly = TRUE)
cohort <- args[1]; out <- args[2]
script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1])
root <- dirname(dirname(normalizePath(script)))
d <- read.csv(file.path(root, "study2", "fixations.csv"))
if (cohort == "orig13") d <- d[d$orig13 == 1, ]
d$subject <- factor(d$subject); d$word <- factor(d$word)
d$freq_c <- d$zipf - mean(d$zipf); d$len_c <- d$len - mean(d$len)
cat(cohort, "N fixations =", nrow(d), " subjects =", nlevels(d$subject), " word types =", nlevels(d$word),
    " MW rate =", round(mean(d$mw), 4), "\n")
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5), calc.derivs = FALSE)

specs <- list(
  M1_subj_int        = dur ~ freq_c * mw + len_c + (1 | subject),
  M2_crossed_int     = dur ~ freq_c * mw + len_c + (1 | subject) + (1 | word),
  M3_slopes_freq_mw  = dur ~ freq_c * mw + len_c + (1 + freq_c + mw | subject) + (1 | word),
  M4_max_subject     = dur ~ freq_c * mw + len_c + (1 + freq_c * mw | subject) + (1 | word),
  M5_maximal         = dur ~ freq_c * mw + len_c + (1 + freq_c * mw | subject) + (1 + mw | word)
)
if (cohort == "all44") specs <- specs[c("M1_subj_int", "M2_crossed_int", "M3_slopes_freq_mw", "M4_max_subject")]
rows <- list(); fits <- list()
for (nm in names(specs)) {
  t0 <- Sys.time()
  f <- tryCatch(lmer(specs[[nm]], data = d, REML = TRUE, control = ctrl), error = function(e) NULL)
  if (is.null(f)) { cat(nm, "FAILED\n"); next }
  fits[[nm]] <- f
  cf <- summary(f)$coefficients
  conv <- if (length(f@optinfo$conv$lme4$messages)) paste(f@optinfo$conv$lme4$messages, collapse = "; ") else "ok"
  for (term in rownames(cf)) {
    rows[[length(rows) + 1]] <- data.frame(model = nm, term = term, est = cf[term, "Estimate"], se = cf[term, "Std. Error"],
      df = cf[term, "df"], t = cf[term, "t value"], p = cf[term, "Pr(>|t|)"],
      ci_lo = cf[term, "Estimate"] - 1.96 * cf[term, "Std. Error"], ci_hi = cf[term, "Estimate"] + 1.96 * cf[term, "Std. Error"],
      singular = isSingular(f), converge = conv, AIC = AIC(refitML(f)), logLik_ML = as.numeric(logLik(refitML(f))))
  }
  cat(nm, "done in", round(as.numeric(difftime(Sys.time(), t0, units = "secs"))), "s; singular =", isSingular(f), "; conv:", conv, "\n")
  print(round(cf["freq_c:mw", ], 4))
}
tab <- do.call(rbind, rows)
write.csv(tab, paste0(out, "_models.csv"), row.names = FALSE)

# Likelihood-ratio tests between nested random-effects structures (ML refits)
lrt <- list()
pairs <- list(c("M1_subj_int", "M2_crossed_int"), c("M2_crossed_int", "M3_slopes_freq_mw"),
              c("M3_slopes_freq_mw", "M4_max_subject"), c("M4_max_subject", "M5_maximal"))
for (pr in pairs) if (all(pr %in% names(fits))) {
  a <- anova(refitML(fits[[pr[1]]]), refitML(fits[[pr[2]]]))
  lrt[[length(lrt) + 1]] <- data.frame(simple = pr[1], complex = pr[2], chisq = a$Chisq[2], df = a$Df[2], p = a$`Pr(>Chisq)`[2])
}
if (length(lrt)) write.csv(do.call(rbind, lrt), paste0(out, "_lrt.csv"), row.names = FALSE)

# Random-effect variance components for the subject-slope models
for (nm in intersect(c("M4_max_subject", "M5_maximal"), names(fits))) {
  vc <- as.data.frame(VarCorr(fits[[nm]])); write.csv(vc, paste0(out, "_", nm, "_varcorr.csv"), row.names = FALSE)
  re <- ranef(fits[[nm]])$subject; fe <- fixef(fits[[nm]])
  write.csv(data.frame(subject = rownames(re), interaction_blup = fe["freq_c:mw"] + re[, "freq_c:mw"]),
            paste0(out, "_", nm, "_subject_interaction.csv"), row.names = FALSE)
}

# Robustness: log duration and trimmed durations (80-1000 ms) under the maximal-subject structure
rob <- list()
d$logdur <- log(d$dur)
for (spec in c("log", "trim")) {
  dd <- if (spec == "trim") d[d$dur >= 80 & d$dur <= 1000, ] else d
  re_s <- if (cohort == "all44") "(1 + freq_c + mw | subject) + (1 | word)" else "(1 + freq_c * mw | subject) + (1 | word)"
  fm <- as.formula(paste(if (spec == "log") "logdur" else "dur", "~ freq_c * mw + len_c +", re_s))
  f <- tryCatch(lmer(fm, data = dd, REML = TRUE, control = ctrl), error = function(e) NULL)
  if (!is.null(f)) { cf <- summary(f)$coefficients["freq_c:mw", ]
    rob[[spec]] <- data.frame(spec = spec, n = nrow(dd), est = cf["Estimate"], se = cf["Std. Error"], df = cf["df"], t = cf["t value"], p = cf["Pr(>|t|)"], singular = isSingular(f)) }
}
if (length(rob)) write.csv(do.call(rbind, rob), paste0(out, "_robustness.csv"), row.names = FALSE)

# Per-subject two-stage estimates of the interaction (R2.4, R5.1)
ps <- do.call(rbind, lapply(split(d, d$subject), function(s) {
  if (sum(s$mw) < 20) return(data.frame(subject = s$subject[1], n = nrow(s), n_mw = sum(s$mw), est = NA, se = NA, adhd = s$adhd[1]))
  m <- lm(dur ~ freq_c * mw + len_c, data = s); cf <- summary(m)$coefficients
  data.frame(subject = s$subject[1], n = nrow(s), n_mw = sum(s$mw), est = cf["freq_c:mw", 1], se = cf["freq_c:mw", 2], adhd = s$adhd[1])
}))
write.csv(ps, paste0(out, "_per_subject.csv"), row.names = FALSE)
e <- na.omit(ps$est)
set.seed(42); boot <- replicate(10000, mean(sample(e, replace = TRUE)))
w <- wilcox.test(e, mu = 0, alternative = "greater", exact = TRUE)
summ <- data.frame(n_subjects_estimable = length(e), n_positive = sum(e > 0), mean = mean(e), median = median(e),
                   boot_lo = quantile(boot, .025), boot_hi = quantile(boot, .975), wilcoxon_V = w$statistic, wilcoxon_p_one_sided = w$p.value,
                   ttest_p_two_sided = t.test(e)$p.value)
write.csv(summ, paste0(out, "_per_subject_summary.csv"), row.names = FALSE)
print(summ)

# Exploratory: ADHD moderation (all44 only)
if (cohort == "all44") {
  f <- tryCatch(lmer(dur ~ freq_c * mw * adhd + len_c + (1 + freq_c + mw | subject) + (1 | word), data = d, REML = TRUE, control = ctrl),
                error = function(e) NULL)
  if (!is.null(f)) { cf <- summary(f)$coefficients; write.csv(data.frame(term = rownames(cf), cf, check.names = FALSE), paste0(out, "_adhd.csv"), row.names = FALSE)
    print(round(cf, 4)) }
}
cat("DONE\n")
