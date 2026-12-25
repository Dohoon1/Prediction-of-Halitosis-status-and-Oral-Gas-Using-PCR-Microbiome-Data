"""02. 로컬 추론. 연구용 Excel, 학습 코드, scikit-learn 없이도 동작함."""
from pathlib import Path
import json
import math
import re

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models.json"
EN = "PCR_Eubacterium_nodatum"
PE = "PCR_Porphyromonas_endodontalis"
NUMERIC = ("Age", EN, PE)
CATS = {"Sex": ["F", "M"], "Smoking": ["No", "Yes"], "Oral_hygiene": ["Good", "Moderate"]}
FIELDS = ("Age", *CATS, EN, PE)
TARGETS = ("Halitosis", "H2S_ppb", "CH3SH_ppb", "VSCs_ppb")
LABEL = dict(zip(FIELDS, ["나이", "성별", "흡연", "구강위생", "E. nodatum", "P. endodontalis"]))
VERSION = "1.0.0"


def read_models(path=MODEL_FILE):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if (data["version"] != VERSION or data["threshold"] != 0.5 or
            data["categories"] != CATS or set(data["models"]) != set(TARGETS)):
        raise ValueError("모델 버전 또는 입력 규칙이 일치하지 않음")
    for target, m in data["models"].items():
        species = EN if target == "Halitosis" else PE
        values = [*m["mean"], *m["scale"], *m["weights"], m["intercept"]]
        if (m["species"] != species or len(m["mean"]) != 2 or len(m["scale"]) != 2
                or min(m["scale"]) <= 0 or len(m["weights"]) != 8
                or not all(math.isfinite(x) for x in values)):
            raise ValueError("모델 계수의 형식이 올바르지 않음")
    return data


def validate(row):
    """빈칸을 0으로 바꾸거나 미학습 범주를 임의로 대체하지 않음."""
    if set(row) != set(FIELDS):
        raise ValueError("지정된 여섯 항목만 입력해야 함")
    clean = {}
    for key in FIELDS:
        value = row[key]
        s = "" if value is None else str(value).strip()
        if not s:
            raise ValueError(f"{LABEL[key]} 입력이 필요함")
        if key in CATS:
            if s not in CATS[key]:
                raise ValueError(f"{LABEL[key]} 값은 {' / '.join(CATS[key])} 중에서 선택해야 함")
            clean[key] = s
            continue
        if not re.fullmatch(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", s):
            raise ValueError(f"{LABEL[key]}에 음수, 쉼표, 단위 없이 숫자만 입력해야 함")
        x = float(s)
        if not math.isfinite(x) or (x == 0 and re.search('[1-9]', s.lower().split('e')[0])):
            raise ValueError(f"{LABEL[key]} 숫자 범위를 확인해야 함")
        if key == "Age" and not (0 <= x <= 120 and x.is_integer()):
            raise ValueError("나이는 0~120 사이의 정수로 입력해야 함")
        clean[key] = x
    return clean


def features(row, m):
    # 학습 때와 같은 순서로 두 수치 변수를 표준화하고 세 범주를 원핫 인코딩함.
    numeric = [row["Age"], row[m["species"]]]
    scaled = [(v - avg) / sd for v, avg, sd in zip(numeric, m["mean"], m["scale"])]
    encoded = [float(row[k] == cat) for k, levels in CATS.items() for cat in levels]
    return scaled + encoded


def sigmoid(z):
    # 큰 음수에서도 지수 함수가 넘치지 않게 처리함.
    a = math.exp(-abs(z))
    return 1 / (1 + a) if z >= 0 else a / (1 + a)


def predict(row, data):
    row = validate(row)
    result = {}
    notes = []
    # 개발 자료 범위를 넘는 항목에는 외삽 경고를 붙임.
    for k in NUMERIC:
        lo, hi = data["ranges"][k]
        if not lo <= row[k] <= hi:
            notes.append(f"{LABEL[k]} 값이 개발 자료 범위 밖임. 단위와 입력값 확인이 필요함.")
    for target in TARGETS:
        model = data["models"][target]
        x = features(row, model)
        z = model["intercept"] + math.fsum(a*b for a, b in zip(x, model["weights"]))
        if not math.isfinite(z):
            raise ValueError("계산 범위를 초과함. 입력값을 확인해야 함")
        result[target] = sigmoid(z) if target == "Halitosis" else z
    result["class"] = int(result["Halitosis"] >= data["threshold"])
    if any(result[key] < 0 for key in TARGETS[1:]):
        notes.append("음수 예측이 있음. 물리적 농도로 해석할 수 없어 원값에 경고를 표시함.")
    return result, notes


if __name__ == "__main__":
    data = read_models()
    print("연구용 · 입력한 값은 파일에 저장되지 않음")
    try:
        row = {k: input(LABEL[k] + " (" + (" / ".join(CATS[k]) if k in CATS else
                "세" if k == "Age" else "copies/mL") + ") > ") for k in FIELDS}
        out, warnings = predict(row, data)
        print("미보정 분류 점수", format(out["Halitosis"], ".6f"), "분류 코드", out["class"])
        for key in TARGETS[1:]:
            print(key, format(out[key], ".2f"))
        for message in warnings:
            print(message)
    except ValueError as e:
        print(e)
        raise SystemExit(1)
