"""Generate transparent feature summaries. This is not clinical interpretation."""
import argparse
import pandas as pd

def make_note(row):
    fields = []
    for c in row.index:
        if c.lower().startswith("au") or "gaze" in c.lower() or "pose" in c.lower():
            try: fields.append(f"{c} summary value {float(row[c]):.3f}")
            except (ValueError, TypeError): pass
    aq = row.get("AQ10", row.get("AQ-10", None))
    if aq is not None and pd.notna(aq): fields.append(f"tabular screening score {aq}")
    return ("Descriptive research feature summary: " + "; ".join(fields) +
            ". This text is automatically generated and is not a clinical note or diagnosis.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--aligned", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    df = pd.read_csv(a.aligned)
    df["generated_note"] = df.apply(make_note, axis=1)
    df.to_csv(a.out, index=False)
    print(f"Wrote {len(df)} descriptive summaries to {a.out}")
if __name__ == "__main__": main()
