# Development and verification

[Application](../README.md) · [Model card](MODEL_CARD.md) · [한국어 안내](../README.ko.md)

Run the commands from the `app` directory. Use separate environments for the application and the optional research refit. Neither training nor access to a research workbook is required to run the application.

## Run the prebuilt version

The executable is an unsigned Windows x64 PyInstaller build. Verify the files against [SHA256SUMS.txt](../windows/SHA256SUMS.txt). The self-test uses fictional inputs, checks the form and exercises temporary Excel and CSV files. A successful run returns exit code 0.

```powershell
Get-FileHash .\windows\PCR_Predict_1.0.exe, .\models.json -Algorithm SHA256
$p = Start-Process .\windows\PCR_Predict_1.0.exe -ArgumentList "--self-test" -WindowStyle Hidden -Wait -PassThru
$p.ExitCode
```

## Run the source and tests

Use 64-bit Python with Tk on Windows. The packaged version used Python 3.12.14. The command-line walkthroughs need only the standard library. The GUI tests require a working graphical session.

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements.txt
& $python demo.py
& $python lesson.py
& $python -m unittest discover -s tests -v
& $python app.py
```

The application reads [models.json](../models.json) by default. [demo.py](../demo.py) explicitly loads [examples/demo_models.json](../examples/demo_models.json). The current release includes 18 tests. Two checks use the release-specific model outputs and file hashes. Review these baselines if publishing a new model version.

## Build a Windows executable

```powershell
& $python -m pip install -r requirements-build.txt
& $python build_windows.py
```

The new executable goes to `dist/PCR_Predict_1.0.exe`. The builder runs its self-test and refuses to overwrite an existing build. The bundled parameters come from the local `models.json` at build time. Distribute the notices with any binary. A rebuilt executable can have a different hash even if it produces identical results.

## Optional refit for authorized investigators

[train_final.py](../train_final.py) reuses the specific versions of [common.py](../research/common.py) and [modeling.py](../research/modeling.py) recorded for the original linear run. These snapshots serve the four final linear refits only. The main repository has a separate analysis workflow. Its current modules and new run outputs are not interchangeable with the archived inputs expected here.

Use the protected original study directory. The loader expects both `data/PCR_NGS_Data.xlsx` and `runs/revision_01/linear/manifest.json` under that directory. It checks the workbook and source hashes against the archived manifest, the label fingerprint, the candidate grids, and the preprocessing settings. The private run manifest is not part of this application release.

```powershell
py -3.10 -m venv .venv-refit
$fit = ".\.venv-refit\Scripts\python.exe"
& $fit -m pip install -r requirements-training.txt
$project = Read-Host "Path to the protected original PCR project"
$output = Read-Host "New empty output directory outside the checkout"
& $fit train_final.py --project $project --out $output
```

The release refit used Python 3.10.22 and scikit-learn 1.7.2. The earlier study analysis used Python 3.13.16 and scikit-learn 1.6.1. See [pinned refit dependencies](../requirements-training.txt). Numeric details may change across environments. The script compares the exported predictions with the same fitted estimators, checks class decisions, and writes model parameters and an aggregate report. It never replaces the shipped executable.

## Handling changes

Keep workbooks, local manifests, per-person outputs and experimental model variants outside version control. The ignore rules cover this application directory only. Review tracked files and staged changes before committing. Do not post participant examples in issue reports.
