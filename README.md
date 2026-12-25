# PCR major-revision analysis code (2026-11-08)

## PCR Predict 1.0

[Application guide](app/README.md) · [한국어 사용 안내](app/README.ko.md) · [Windows x64 executable](app/windows/PCR_Predict_1.0.exe) · [Model card](app/docs/MODEL_CARD.md)

The offline research prototype uses the fitted logistic and Ridge regression models. It accepts four clinical variables and two PCR measurements. The app reports a classification score and estimates H₂S, CH₃SH and total VSCs. It has not been externally validated and is for research use only.

To explore the calculations without installing the desktop app, run `python app/lesson.py` for the fitted models or `python app/demo.py` for a separate synthetic example. The study analysis commands below remain unchanged.

## Process

# 0. requirements
python -m pip install -r requirements-neural.txt

-------------------------------------------------------------
# Main analysis

Reproduce manuscript results and figures
```text
python run.py check --output results/input_check
python run.py test
python run.py statistics --output results/statistics
python code/verify_reference.py --results results/statistics --report results/statistics/reference_check.json
python run.py figures --output results/final_figures
python run.py smoke --neural --output results/development_check
```

Actual training codes
```text
python run.py linear --output results/linear_main
python run.py transformer --output results/transformer_main
python run.py sensitivity --output results/sensitivity_main
```

```text
python run.py permutation --output results/permutation_main
```
