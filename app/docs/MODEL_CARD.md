# PCR Predict 1.0 model card

[Application](../README.md) · [한국어 사용 안내](../README.ko.md)

## Intended use

This release supports research demonstrations and implementation checks. No external cohort was used to evaluate this final refit. Do not use the outputs for clinical decisions or as an estimate of individual risk.

## Development data

The original study included 102 participants with 72 negative and 30 positive recorded labels. Six recorded labels differed from the classification obtained by applying the manuscript's sex-specific VSC thresholds alone. The study retained the recorded labels. The classifier therefore targets the recorded study outcome.

Each model takes age, sex, smoking status, oral hygiene and one raw PCR concentration. The supported categories and scaling parameters are in [models.json](../models.json). The two PCR targets serve different endpoints.

| Outcome | Additional predictor | Estimator | Final parameter | Earlier internal evaluation |
| --- | --- | --- | --- | --- |
| Recorded halitosis status | *E. nodatum* | L2 logistic regression | C = 0.01 | AUROC 0.66 |
| H₂S | *P. endodontalis* | Ridge regression | α = 10 | R² 0.17 |
| CH₃SH | *P. endodontalis* | Ridge regression | α = 10 | R² 0.15 |
| Total VSCs | *P. endodontalis* | Ridge regression | α = 10 | R² 0.18 |

The last column describes the corresponding candidate models in the study's repeated nested cross-validation. The study used five outer folds, ten repeats and three inner folds. It pooled held-out predictions within each repeat and averaged the ten metrics. The model choices were informed by that comparison, so selection may have inflated the reported maxima. These values do not measure the performance of the final application in a new population.

## Final refit

The application fixes the species for each outcome. It uses a new three-fold search over 0.01, 0.1, 1 and 10. The classifier maximizes mean AUROC using stratified folds. Each gas model minimizes mean squared error in the original ppb scale using ordinary folds. The random seed is 42.

The pipeline learns scaling and categorical encoding on each training split. It applies SMOTENC with five neighbors only to classification training rows, then encodes the categorical inputs as one-hot indicators. It uses no oversampling at inference. After tuning, the pipeline refits on the full development cohort and exports only the parameters needed to score new rows and identify inputs outside the observed range.

## Interpretation and limitations

- The classification threshold is 0.50. Class 1 denotes the halitosis group. The score has not been calibrated as an individual probability.
- The regression estimates use ppb. Negative predictions remain visible with a warning. They have no physical interpretation as concentrations.
- All three gas outcomes were fitted separately. The software makes no claim that one species causes an outcome.
- The model supports only the observed oral hygiene categories. A warning for out-of-range inputs does not establish that the remaining inputs are safe to use clinically.
- The check of 408 exported predictions compared the same fitted models before and after export. It tests numerical fidelity only.

## Release contents

The application distributes fitted coefficients, variable summaries and the embedded Windows copy of these parameters. The separate [teaching fixture](../examples/demo_models.json) uses hand-written numbers and has no scientific interpretation.
