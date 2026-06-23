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

moderation <- data.frame(
  term  = names(terms),
  beta  = co[terms, "Estimate"],
  ci_lo = ci[terms, 1],
  ci_hi = ci[terms, 2],
  p     = co[terms, "Pr(>|t|)"],
  row.names = NULL
)
cat("\nSlope moderation:\n"); print(moderation, digits = 3)
