"""Standalone teaching example using hand-written coefficients and dummy inputs."""
from predict import EN, PE, FIELDS, ROOT, TARGETS, predict, read_models


def run():
    bundle = read_models(ROOT / "examples" / "demo_models.json")
    if bundle.get("purpose") != "synthetic-demo":
        raise ValueError("Expected the synthetic teaching fixture")
    base = dict(zip(FIELDS, [40, "F", "No", "Good", 0, 0]))
    print("DEMO | Synthetic parameters and inputs only. No study estimates.")
    print("Run   Score   Code  H2S     CH3SH   Total VSCs")
    for name, update in [("A", {}), ("B", {EN: 1_000_000}), ("C", {PE: 1_000_000})]:
        out, _ = predict({**base, **update}, bundle)
        gas = " ".join(f"{out[key]:7.2f}" for key in TARGETS[1:])
        print(f"{name:3}  {out['Halitosis']:.4f}   {out['class']}   {gas}")


if __name__ == "__main__":
    run()
