library(lme4)
library(lmerTest)
library(here) 

# Change from norm1 to norm2 to analyze the other normalization. 
norm <- "norm1"
path <- here("outputs", paste0("lme4_input_", norm, "_top10.csv"))
df <- read.csv(path)
df$condition <- factor(df$condition, levels = c("placebo", "verum"))
df$session   <- factor(df$session,   levels = c("ses1",    "ses2"))

model <- lmer(ce_nodes_out ~ ce_nodes_in * condition * session + (1 | participant_id), data = df, REML = TRUE)
print(summary(model))

# Reconstructed slopes
b  <- fixef(model)
co <- summary(model)$coefficients 
ci <- confint(model, method = "Wald")         

slopes <- c(
  placebo_pre  = unname(b["ce_nodes_in"]),
  placebo_post = unname(b["ce_nodes_in"] + b["ce_nodes_in:sessionses2"]),
  verum_pre    = unname(b["ce_nodes_in"] + b["ce_nodes_in:conditionverum"]),
  verum_post   = unname(b["ce_nodes_in"] + b["ce_nodes_in:sessionses2"] + b["ce_nodes_in:conditionverum"] + b["ce_nodes_in:conditionverum:sessionses2"]))
cat("\nReconstructed slopes (ce_out ~ ce_in):\n")
print(round(slopes, 3))

# Model Terms
terms <- c("Condition (Verum)" = "ce_nodes_in:conditionverum",
           "Session (Post)" = "ce_nodes_in:sessionses2",
           "Session x Condition" = "ce_nodes_in:conditionverum:sessionses2")

fmt_p <- function(p, decimals = 3, sci_threshold = 1e-4) {
  ifelse(p < sci_threshold,
         formatC(p, format = "e", digits = 1),
         formatC(p, format = "f", digits = decimals))
}

moderation <- data.frame(
  term  = names(terms),
  beta  = co[terms, "Estimate"],
  df    = co[terms, "df"],
  t     = co[terms, "t value"],
  ci_lo = ci[terms, 1],
  ci_hi = ci[terms, 2],
  p     = co[terms, "Pr(>|t|)"],
  row.names = NULL
)

moderation$report <- sprintf(
  "$t_{%.1f}=%.2f$, $p=%s$",
  moderation$df, moderation$t, fmt_p(moderation$p)
)
cat("\nSlope moderation:\n"); print(moderation, digits = 3)
cat("\nLaTeX-ready snippets (paste into text):\n")
for (i in seq_len(nrow(moderation))) {
  cat(sprintf("  %s: %s\n", moderation$term[i], moderation$report[i]))
}

# Full model output 
term_labels <- c(
  "(Intercept)"                             = "Intercept",
  "ce_nodes_in"                             = "CE_in (Placebo, Pre)",
  "conditionverum"                          = "Condition (Verum)",
  "sessionses2"                             = "Session (Post)",
  "ce_nodes_in:conditionverum"              = "CE_in x Condition (Verum)",
  "ce_nodes_in:sessionses2"                 = "CE_in x Session (Post)",
  "conditionverum:sessionses2"              = "Condition x Session",
  "ce_nodes_in:conditionverum:sessionses2"  = "CE_in x Condition x Session"
)

full_model <- data.frame(
  term  = unname(term_labels[rownames(co)]),
  beta  = co[, "Estimate"],
  se    = co[, "Std. Error"],
  df    = co[, "df"],
  t     = co[, "t value"],
  ci_lo = ci[rownames(co), 1],
  ci_hi = ci[rownames(co), 2],
  p     = co[, "Pr(>|t|)"],
  row.names = NULL
)
cat("\nFull model output (all fixed effects):\n"); print(full_model, digits = 3)

csv_path <- here("outputs", paste0("mixed_model_full_", norm, ".csv"))
write.csv(full_model, csv_path, row.names = FALSE)
cat(sprintf("\nSaved full model output to %s\n", csv_path))
