"""Create a synthetic dataset for software smoke tests only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/demo")
    p.add_argument("--subjects", type=int, default=240)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    n, t, f, d = a.subjects, 32, 50, 12
    y = rng.integers(0, 2, n)
    # Synthetic distributions are arbitrary and intentionally not clinically meaningful.
    video = rng.normal(0, 1, (n, t, f)).astype("float32")
    tab = rng.normal(0, 1, (n, d)).astype("float32")
    video[y == 1, :, :4] += 0.25
    tab[y == 1, :3] += 0.35
    np.save(out / "video_features.npy", video)
    np.save(out / "tabular_features.npy", tab)
    rows = []
    for i in range(n):
        rows.append({
            "subject_id": f"demo_{i:04d}", "label": int(y[i]),
            "age_group": ["child", "adolescent", "adult"][i % 3],
            "sex": ["F", "M"][i % 2],
            "note": f"Synthetic demo record {i}. Behavioral feature summary is generated."
        })
    pd.DataFrame(rows).to_csv(out / "metadata.csv", index=False)
    # Subject-disjoint fixed split, stratified by label.
    from sklearn.model_selection import train_test_split
    idx = np.arange(n)
    train, temp = train_test_split(idx, test_size=.30, random_state=a.seed, stratify=y)
    val, test = train_test_split(temp, test_size=.50, random_state=a.seed, stratify=y[temp])
    np.savez(out / "splits.npz", train=train, val=val, test=test)
    print(f"Wrote {n} synthetic subjects to {out}. NOT clinical data.")
if __name__ == "__main__": main()
