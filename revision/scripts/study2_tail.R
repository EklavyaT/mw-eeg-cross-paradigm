# Study 2 re-analysis for the Array revision (R1.2, R1.4, R2.4, R2.5, R5.1).
# Usage: Rscript study2_tail.R <cohort: orig13|all44> <out_prefix>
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

# Robustness: log duration and trimmed durations (80-1000 ms) under the maximal-subject structure
rob <- list()
d$logdur <- log(d$dur)
for (spec in c("log", "trim")) {
  dd <- if (spec == "trim") d[d$dur >= 80 & d$dur <= 1000, ] else d
  re_s <- "(1 + freq_c + mw | subject) + (1 | word)"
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
