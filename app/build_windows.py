"""04. 학습 파일이 들어가지 않도록 명시적으로 두 리소스만 추가함."""
from pathlib import Path
import os
import subprocess
import sys
from predict import read_models

src=Path(__file__).resolve().parent
os.chdir(src)
read_models()
if sys.platform!="win32":
    raise SystemExit("Build this target on Windows.")
output=src/"dist"/"PCR_Predict_1.0.exe"
if output.exists():
    raise SystemExit("An executable already exists. Keep it and use a new build directory.")
config = src/"build"/"cache"
os.environ["PYINSTALLER_CONFIG_DIR"]=str(config)
subprocess.run([sys.executable,"-m","PyInstaller","--onefile","--windowed","--noupx",
    "--name","PCR_Predict_1.0","--icon","app.ico","--add-data","models.json;.",
    "--add-data","app.ico;.","--specpath",".","--log-level","WARN",
    "--exclude-module","numpy","--exclude-module","pandas","--exclude-module","scipy",
    "--exclude-module","sklearn","--exclude-module","torch","--exclude-module","PIL",
    "app.py"],check=True)
subprocess.run([str(output),"--self-test"],check=True,timeout=90)
print("PASS: executable GUI, validation, reset, one-row workbook and CSV.")
