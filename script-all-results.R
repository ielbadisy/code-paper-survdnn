# ---------------------------
# METABRIC Benchmark (Part 1)
# ---------------------------
library(survival)
library(randomForestSRC)
library(partykit)
library(party)
library(pec)
library(survdnn)
library(dplyr)
library(ggplot2)
library(rsample)

# Load and preprocess METABRIC
data_path <- "metabric.csv"
metabric <- read.csv(data_path)
vars <- c("overall_survival_months", "overall_survival",
          "age_at_diagnosis", "tumor_size", "lymph_nodes_examined_positive",
          "nottingham_prognostic_index", "tumor_stage", "neoplasm_histologic_grade",
          "chemotherapy", "hormone_therapy", "radio_therapy",
          "er_status", "her2_status", "pr_status")

df <- metabric[, vars] |>
  na.omit() |>
  mutate(across(where(is.character), as.factor))

# Define the survival model formula
form <- Surv(overall_survival_months, overall_survival) ~
  age_at_diagnosis + tumor_size + lymph_nodes_examined_positive +
  nottingham_prognostic_index + tumor_stage + neoplasm_histologic_grade +
  chemotherapy + hormone_therapy + radio_therapy +
  er_status + her2_status + pr_status

times <- seq(1, 351, by = 12)

# Benchmark function for comparing survival models via cross-validation
benchmark_cv_metabric <- function(data, formula, times, folds = 5, seed = 123) {
  set.seed(seed)
  splits <- vfold_cv(data, v = folds, strata = overall_survival)

  results <- purrr::map_dfr(seq_along(splits$splits), function(i) {
    split <- splits$splits[[i]]
    train <- analysis(split)
    test  <- assessment(split)

    if (nrow(train) < 50 || nrow(test) < 20) return(NULL)

    safe_run <- purrr::safely(function() {
      mod_cox <- coxph(formula, data = train, x = TRUE, y = TRUE)
      mod_rsf <- rfsrc(formula, data = train, ntree = 500)
      mod_cf  <- pecCforest(formula = formula, data = train, controls = cforest_unbiased(ntree = 500))
      mod_dnn <- survdnn(formula = formula, data = train, loss = "cox", epochs = 300,
                         hidden = c(64, 32), activation = "gelu", lr = 5e-4, verbose = FALSE)

      fix <- function(mat) {
        stopifnot(ncol(mat) == length(times))
        colnames(mat) <- paste0("t=", times)
        as.data.frame(mat)
      }

      y_test <- Surv(test$overall_survival_months, test$overall_survival)

      tibble(
        fold = i,
        model = c("CoxPH", "RSF", "CForest", "SurvDNN"),
        cindex = c(
          cindex_survmat(y_test, fix(predictSurvProb(mod_cox, test, times))),
          cindex_survmat(y_test, fix(predictSurvProb(mod_rsf, test, times))),
          cindex_survmat(y_test, fix(predictSurvProb(mod_cf,  test, times))),
          cindex_survmat(y_test, fix(predict(mod_dnn, test, times = times, type = "survival")))
        )
      )
    })

    result <- safe_run()
    if (!is.null(result$error)) {
      warning(paste("Error in fold", i, ":", result$error$message))
      return(NULL)
    } else {
      return(result$result)
    }
  })

  return(results)
}

# Run CV benchmark
bench_results <- benchmark_cv_metabric(df, form, times, folds = 5)

# Summarize benchmark results
summary <- bench_results |>
  group_by(model) |>
  summarise(mean_cindex = mean(cindex), sd_cindex = sd(cindex)) |>
  arrange(desc(mean_cindex))

print(summary)

cindex_metabric <- summary

write.csv(cindex_metabric, "cindex_metabric.csv")

# ---------------------------
# SurvDNN API Demonstration (Part 2)
# ---------------------------

# Fit model on toy dataset to demonstrate basic usage
veteran <- survival::veteran
mod <- survdnn(Surv(time, status) ~ age + karno + celltype, data = veteran,
               hidden = c(32, 16), epochs = 100, loss = "cox", verbose = TRUE)

# Summarize model architecture and training setup
summary(mod)

# Cross-validation to assess performance stability
cv_results <- cv_survdnn(Surv(time, status) ~ age + karno + celltype, data = veteran,
                         times = c(30, 90, 180), metrics = c("cindex", "ibs"),
                         folds = 3, hidden = c(16, 8), loss = "cox", epochs = 100)
print(cv_results)

# Define hyperparameter grid for tuning
grid <- list(
  hidden     = list(c(32, 16)),
  lr         = c(1e-3),
  activation = c("relu", "gelu"),
  epochs     = c(50, 200),
  loss       = c("cox", "aft")
)

# Tune the model over grid and evaluate based on C-index
tune_res <- tune_survdnn(Surv(time, status) ~ age + karno + celltype, data = veteran,
                         times = c(30, 90, 180), metrics = "cindex",
                         param_grid = grid, folds = 3, refit = FALSE, return = "all")

# Summarize tuning results
benchmark_results <- summarize_tune_survdnn(tune_res, by_time = TRUE)


# Convert hidden from list to string
library(dplyr)

benchmark_results_clean <- benchmark_results %>%
  mutate(
    hidden = sapply(hidden, function(x) paste(x, collapse = "-")),
    across(where(is.numeric), ~ round(.x, 3))  # round all numeric columns to 3 digits
  )

write.csv(benchmark_results_clean, "benchmark_results.csv", row.names = FALSE)

# Plot training loss to diagnose convergence behavior
plot(mod$loss_history, type = "l", col = "blue", lwd = 2,
     main = "Training Loss Over Epochs", xlab = "Epoch", ylab = "Loss")

# Plot survival curves by 'celltype' group to visualize survival differences
p <- plot(mod, group_by = "celltype", times = 1:300)
ggplot2::ggsave(filename = "survival_by_celltype.png", plot = p, width = 8, height = 6, dpi = 300)


# Show only mean survival curve across 'celltype' groups
plot(mod, group_by = "celltype", times = 1:300, plot_mean_only = TRUE)
