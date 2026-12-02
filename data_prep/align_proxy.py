"""Create explicitly weak, population-level proxy pairs; never individual matches."""
import argparse
import pandas as pd

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video-csv", required=True)
    p.add_argument("--tabular-csv", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    v = pd.read_csv(a.video_csv); t = pd.read_csv(a.tabular_csv)
    keys = ["age_group", "sex", "label"]
    for c in keys:
        if c not in v or c not in t:
            raise ValueError(f"Both CSVs must contain {keys}; missing {c}")
    pairs = []
    # Deterministic one-to-one cycling within strata. Source IDs retained for audit.
    for key, vg in v.groupby(keys):
        tg = t
        for col, val in zip(keys, key): tg = tg[tg[col] == val]
        if tg.empty:
            continue
        vg = vg.sort_values("subject_id").reset_index(drop=True)
        tg = tg.sort_values("subject_id").reset_index(drop=True)
        for i, row in vg.iterrows():
            tab = tg.iloc[i % len(tg)]
            pairs.append({
                "video_subject_id": row["subject_id"],
                "tabular_subject_id": tab["subject_id"],
                "age_group": key[0], "sex": key[1], "label": int(key[2]),
                "alignment_type": "proxy_population_level_not_same_person"
            })
    if not pairs: raise ValueError("No overlapping age_group/sex/label strata.")
    pd.DataFrame(pairs).to_csv(a.out, index=False)
    print(f"Wrote {len(pairs)} proxy pairs. These are NOT same-person multimodal records.")
if __name__ == "__main__": main()
