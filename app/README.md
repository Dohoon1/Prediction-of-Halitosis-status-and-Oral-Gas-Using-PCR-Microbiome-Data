# PCR Predict 1.0

[한국어 안내](README.ko.md) · [Model card](docs/MODEL_CARD.md) · [Developer guide](docs/DEVELOPMENT.md)

PCR Predict is an offline Windows research prototype. It uses four clinical variables and two PCR measurements to calculate one halitosis classification score and three oral gas estimates. The desktop interface is in Korean.

> **Research use only.** The score is uncalibrated. The fitted models have not been externally validated. Do not use the outputs to diagnose or treat patients.

## Choose your starting point

| Goal | Start here | Parameters |
| --- | --- | --- |
| Run the desktop application | [Windows x64 executable](windows/PCR_Predict_1.0.exe) · [Checksums](windows/SHA256SUMS.txt) | Fitted study models |
| Understand each calculation | `python lesson.py` | Fitted study models with fictional inputs |
| Try a synthetic example | `python demo.py` | [Hand-written teaching parameters](examples/demo_models.json) |
| Inspect the study parameters | [models.json](models.json) | Scaling values, category order, coefficients, intercepts and observed ranges |

The synthetic example runs independently of the fitted parameters. The executable embeds the fitted parameters. Replacing a JSON file next to the executable will not change its behavior.

## Run on Windows

1. Open the executable link above and choose **Download raw file** on GitHub. Verify its SHA-256 against [the release checksums](windows/SHA256SUMS.txt). This build is unsigned. Follow your institution's rules for running local software.
2. Launch `PCR_Predict_1.0.exe`. It works offline without Python, a GPU or a training workbook.
3. Enter the six values below and select **예측 실행**. To import a row from Excel, create the blank template with **Excel 양식 저장**, complete row 2 of the PCR sheet and select **Excel 불러오기**.
4. Changing an input clears the old result. **결과 저장** writes a CSV only when requested. **초기화** clears the form.

| Input | Accepted values | Fictional example |
| --- | --- | --- |
| Age | Whole years, 0–120 | 40 |
| Sex | F or M | F |
| Smoking | No or Yes | No |
| Oral hygiene | Good or Moderate | Good |
| *Eubacterium nodatum* | Nonnegative copies/mL | 0 |
| *Porphyromonas endodontalis* | Nonnegative copies/mL | 0 |

Enter raw concentrations. A blank value means missing, while zero represents a recorded zero. Do not recode an unsupported category to fit the form.

### Check the example

For the fictional input above, the **fitted** application returns a score of **0.4612**, class **0**, and estimates of **46.19 ppb H₂S**, **8.34 ppb CH₃SH** and **54.53 ppb total VSCs**. This checks the implementation. It does not estimate accuracy in new patients.

## Run from source

Open a terminal in this directory. Python 3.12 with Tk is recommended for the Windows interface. The two walkthroughs use the standard library.

```powershell
python demo.py
python lesson.py
python -m pip install -r requirements.txt
python app.py
python -m unittest discover -s tests -v
```

The last command includes desktop tests and needs a graphical session. The interactive command-line predictor is available through `python predict.py`.

## How the models use the inputs

```mermaid
flowchart LR
    A["Age, sex, smoking, oral hygiene"] --> L["Logistic regression"]
    A --> R["Three Ridge regressions"]
    E["E. nodatum"] --> L
    P["P. endodontalis"] --> R
    L --> C["Score and class"]
    R --> G["H₂S, CH₃SH, total VSCs"]
```

All four models use the same clinical variables. Each model uses one PCR measurement. A score of 0.50 or higher maps to class 1. Total volatile sulfur compounds (VSCs) have a separate regression model, so the predicted total may differ from the sum of the other two predictions.

## Data handling

The `app/` directory includes real fitted parameters and a Windows executable. It does not include individual records, the study workbook or patient-level prediction files. This statement applies only to this directory. The repository's analysis files have a separate scope.

Use fictional inputs to explore the interface. Keep completed workbooks and exported results outside Git. Never post patient information in an issue, screenshot or log. Third-party notices accompany the [Windows build](windows/Notices/).
