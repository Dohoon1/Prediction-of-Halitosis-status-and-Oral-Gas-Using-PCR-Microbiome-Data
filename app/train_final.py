"""01. 원본 PCR 코드로 4개 모델을 최종 학습함. 원본 파일에는 쓰지 않음."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import tempfile
import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.metrics import mean_squared_error, roc_auc_score
from threadpoolctl import threadpool_limits
from research import common, modeling
from predict import (EN, PE, NUMERIC, CATS, FIELDS, TARGETS, VERSION, ROOT,
                     read_models, features, predict)

SEED = 42


def check(condition, msg):
    if not condition:
        raise ValueError(msg)


def matches_source(path, recorded):
    """Git on Windows may translate the archived Python files from LF to CRLF."""
    raw = path.read_bytes()
    return any(hashlib.sha256(b).hexdigest() == recorded
               for b in (raw, raw.replace(b"\r\n", b"\n")))


def load_study(project):
    path = project / "data" / "PCR_NGS_Data.xlsx"
    manifest = project / "runs" / "revision_01" / "linear" / "manifest.json"
    run = json.loads(manifest.read_text(encoding="utf-8-sig"))
    check(run["status"] == "complete" and run["input_sha256"] == common.file_sha256(path),
          "Workbook does not match the original linear analysis. Stopped before fitting.")
    for source in ("common.py", "modeling.py"):
        check(matches_source(ROOT/"research"/source, run["code_sha256"][source]),
              f"Research source changed: {source}. Restore the original copy.")
    cfg = run["config"]
    spec = cfg["modeling"]
    check(all(spec[k] == v for k,v in dict(include_clinical=True, pcr_transform="none",
          missing_policy="error", sampling="smotenc", smote_k_neighbors=5, threshold=0.5,
          class_weight=None, target_transform="none").items()), "Unexpected preprocessing")
    check(cfg["cv"]["seed"] == SEED and cfg["cv"]["inner_folds"] == 3, "CV setting changed")
    for name, key in [("logistic_sklearn", "C"), ("ridge", "alpha")]:
        check(cfg["grids"][name] == {key:[.01,.1,1.,10.]}, "Grid changed")
    check(bool(cfg["data"].get("expected_label_sha256")), "Missing original label fingerprint.")
    dataset = common.load_dataset(cfg, path)
    check(len(dataset.frame) == run["n"] and dataset.audit["class_counts"] == run["class_counts"]
          and not dataset.frame[list(TARGETS)].isna().any().any(), "Check labels and gases")
    return dataset, cfg


def train_one(ds, cfg, target):
    """한 균종은 사전에 고정함. 개발 자료 안의 3-fold에서 C 또는 alpha만 선택함."""
    frame = ds.frame
    y = frame[target].to_numpy(dtype=float)
    is_class = target == "Halitosis"
    task = "classification" if is_class else "regression"
    species, algo = (EN,"logistic_sklearn") if is_class else (PE,"ridge")
    splitter = (StratifiedKFold if is_class else KFold)(3, shuffle=True, random_state=SEED)
    folds = []
    for index,(tr,va) in enumerate(splitter.split(frame,y),1):
        proc = modeling.FoldPreprocessor(ds.pcr_columns, ds.clinical_columns, [species], cfg)
        seed = modeling._seed(SEED, "refit", index, "sampling")
        x, labels = proc.fit_resample(frame.iloc[tr], y[tr], task, seed)
        folds.append((x,labels,proc.transform(frame.iloc[va]),y[va]))
    scores = []
    for param in modeling._parameter_grid(cfg, algo):
        values = []
        for x, labels, xv, yv in folds:
            model = modeling._fit(x,labels,task,algo,param,"raw",cfg)
            pred,_ = model.predict(xv)
            values.append(roc_auc_score(yv,pred) if is_class else mean_squared_error(yv,pred))
        scores.append({"parameter":param,"mean":float(np.mean(values))})
    best = (max if is_class else min)(scores,key=lambda item:item["mean"])["parameter"]
    # 선택 완료 후 전체 개발 자료에서 전처리와 모델을 새로 적합함.
    proc = modeling.FoldPreprocessor(ds.pcr_columns,ds.clinical_columns,[species],cfg)
    x, labels = proc.fit_resample(frame,y,task,SEED)
    model = modeling._fit(x,labels,task,algo,best,"raw",cfg)
    check(proc.numeric_ == ["Age",species] and proc.categorical_ == list(CATS), "Feature order")
    check([list(v) for v in proc.ordinal_.categories_] == list(CATS.values())
          and all(list(a)==[0,1] for a in proc.onehot_.categories_), "Unexpected coding")
    if is_class:
        check(list(model.estimator.classes_)==[0,1], "Positive class mismatch")
    # 허용 목록에 있는 계수만 추출함. proc 안의 fit_ids_, x_original_ 등은 제외함.
    exported = dict(species=species,mean=proc.scaler_.mean_.tolist(),scale=proc.scaler_.scale_.tolist(),
                    weights=model.estimator.coef_.reshape(-1).tolist(),
                    intercept=float(np.asarray(model.estimator.intercept_).item()))
    report = dict(algorithm=algo, selected=best, criterion="maximize AUROC" if is_class else "minimize MSE",
                  grid=scores, sampling=proc.sampling_, rows_after_sampling=len(labels))
    xt = proc.transform(frame)
    return exported, report, xt, model.predict(xt)[0]


def verify(frame, refs, bundle):
    """내보낸 JSON을 다시 읽어 학습 직후와 비교함. 개인별 결과는 저장하지 않음."""
    rows = frame[list(FIELDS)].to_dict("records")
    actual = [predict(r,bundle)[0] for r in rows]
    errors = {}
    for target, (x_ref,y_ref) in refs.items():
        x = np.array([features(row,bundle["models"][target]) for row in rows])
        y = np.array([out[target] for out in actual])
        np.testing.assert_allclose(x,x_ref,atol=1e-12,rtol=0)
        np.testing.assert_allclose(y,y_ref,atol=1e-9,rtol=0)
        if target == "Halitosis":
            np.testing.assert_array_equal(y>=.5,y_ref>=.5)
        errors[target]=float(np.max(np.abs(y-y_ref)))
    return errors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, required=True, help="original PCR research root")
    parser.add_argument("--out", type=Path, default=ROOT/"refit")
    args = parser.parse_args()
    dest = args.out.resolve()
    dest.mkdir(parents=True,exist_ok=True)
    check(not any(dest.iterdir()), "Choose an empty --out directory. Existing models are protected.")
    ds, cfg = load_study(args.project.resolve())
    print("Verified workbook, research code and original labels.")
    ranges = {k:[float(ds.frame[k].min()),float(ds.frame[k].max())] for k in NUMERIC}
    bundle = dict(version=VERSION,threshold=.5,categories=CATS,ranges=ranges,models={})
    info = dict(python=platform.python_version(),versions={k:importlib.metadata.version(k) for k in
        ("numpy","scipy","pandas","scikit-learn","imbalanced-learn","openpyxl","threadpoolctl","joblib")},
        seed=SEED, folds=3, n=len(ds.frame),class_counts=ds.audit["class_counts"],
        original_labels_retained=True,discrepancies=ds.audit["sex_threshold_label_mismatches"],
        selection="Fixed candidate species. Refit tuning scores only. No external performance estimate.",
        models={})
    refs = {}
    with threadpool_limits(limits=1):
        for target in TARGETS:
            params,summary,x,pred = train_one(ds,cfg,target)
            bundle["models"][target] = params
            info["models"][target] = summary
            refs[target] = x,pred
            print(target, summary["selected"], summary["sampling"], flush=True)
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stored = Path(tmp)/"models.json"
        stored.write_text(json.dumps(bundle,indent=2,allow_nan=False)+"\n",encoding="utf-8")
        info["max_abs_export_error"] = verify(ds.frame,refs,read_models(stored))
        info["model_sha256"] = hashlib.sha256(stored.read_bytes()).hexdigest()
        stored.replace(dest/"models.json")
    (dest/"refit_report.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(f"PASS: preprocessing and {len(ds.frame)*len(TARGETS)} prediction comparisons.")


if __name__=="__main__":
    main()
