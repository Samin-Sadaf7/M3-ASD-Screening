# M3-ASD Screening: runnable research scaffold

A reproducible research scaffold for multimodal **autism screening research**, combining
video-derived behavioral features, tabular screening features, generated descriptive notes,
clinical-prompt conditioning, gated fusion, and optional teacher-to-student distillation.

> **Research and ethics notice:** This software is not a medical device and does not diagnose
> autism. Do not use its outputs for clinical, educational-placement, employment, or other
> consequential decisions. The included synthetic demo is only a software test. Proxy-aligned
> video/tabular records are population-level experimental pairs, not observations from the same
> person. They cannot support individual-level multimodal clinical claims.

## 1. Quick start (CPU)

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m data_prep.make_demo_data --out data/demo --subjects 240
python -m training.train_student --config configs/config.yaml --data data/demo --epochs 5
python -m training.evaluate --data data/demo --checkpoint outputs/student.pt
python deployment/app.py
```

The demo creates synthetic features and labels. It verifies that the software runs; it is
not scientific evidence and must never be reported as real ASD performance.

## 2. Repository layout

```text
data_prep/       Demo generation, feature validation, proxy alignment, note generation
models/          Video/tabular/text encoders, CPGVA, gated fusion, teacher/student, losses
training/        Training and evaluation entry points
deployment/      Gradio demonstration app (decision-support research prototype only)
configs/         YAML configuration
docs/            Dataset card, data schema, prompt template, experiment checklist
tests/           Lightweight unit tests
```

## 3. Real-data workflow

### A. Video features

Extract facial action-unit (AU), gaze, head-pose, and landmark-derived features using a
properly licensed and installed feature extractor (e.g., OpenFace where permitted). This
repository deliberately does not bundle OpenFace, download restricted datasets, or assume
that a dataset is freely redistributable.

Save one file per video subject:
- `video_features.npy`: float array `[subjects, timesteps, features]`
- `video_subjects.csv`: `subject_id,label,age_group,sex,feature_file`
  (the feature file column is optional if using a single stacked array)

The default model expects a fixed feature dimension; configure `video_dim` to match it.
Pad/truncate sequences to `sequence_length` in preprocessing.

### B. Tabular data

Prepare `tabular.csv` with at least:
- `subject_id`, `label`, `age_group`, `sex`
- numeric screening/demographic columns such as `AQ10`, `A1` ... `A10`, and `age`

The loader uses numeric columns other than the metadata columns. Encode categorical fields
numerically yourself or add a documented encoder. Never encode diagnosis labels as input.

### C. Alignment

If the datasets do not share real subject identifiers, run:

```bash
python -m data_prep.align_proxy --video-csv data/real/video_subjects.csv \
  --tabular-csv data/real/tabular.csv --out data/real/aligned.csv
```

This samples within age-group/sex/label strata. It creates **proxy pairs**, not matched
individuals. Keep source subject IDs in the output for auditability. Split by source subject
before training; do not allow the same video or tabular subject to appear across splits.
For a scientifically stronger study, use genuinely linked modalities from the same cohort.

### D. Clinical notes

```bash
python -m data_prep.generate_notes --aligned data/real/aligned.csv \
  --out data/real/notes.csv
```

The default generator creates transparent, rule-based descriptive text from supplied
measurements. It does not simulate a clinician, establish DSM-5 criteria, or make a diagnosis.
An optional LLM may be substituted only with documented model/version, prompt, consent,
privacy review, and human evaluation. Do not feed identifiable data to public APIs.

## 4. Train / evaluate

```bash
python -m training.train_student --config configs/config.yaml --data data/demo --epochs 20
python -m training.evaluate --data data/demo --checkpoint outputs/student.pt
```

Training reports accuracy, macro-F1, ROC-AUC (when defined), sensitivity, specificity,
and confusion matrix. Use subject-disjoint splits and report confidence intervals in research.
The training script supports optional teacher-logit distillation when `teacher_logits.npy`
exists in the data directory. Without it, the KD term is disabled.

## 5. Important methodological limitations to address

1. **Dataset rights and access:** verify current dataset terms, access requirements, and
   permitted redistribution. Do not assume AV-ASD, SSBD, UCI, or ABIDE are all freely
   downloadable or mutually compatible.
2. **Proxy alignment:** matching age group, sex, and label does not create a multimodal
   subject. Results on proxy pairs are population-level experiments only.
3. **Synthetic text:** generated notes are derived from features and should not be treated as
   independent clinical evidence. Avoid circular evaluation and label leakage.
4. **Clinical validity:** DSM-5 language in a prompt does not confer clinical validity.
   Have qualified clinicians review any clinically framed interpretation.
5. **Fairness:** report subgroup sample sizes and metrics; small groups make estimates unstable.
6. **Evaluation:** split original subjects before pairing; test cross-dataset generalization;
   compare unimodal, concatenation, attention, prompt/no-prompt, and distilled baselines.
7. **Claims:** do not claim mobile latency, <200 ms inference, or <500 MB memory until measured
   on named target hardware under a reproducible protocol.

## 6. Reproducibility

Set seeds in the config. Save the config and package versions with each run. Keep raw videos
out of Git; store only authorized derived features in access-controlled storage.
See `docs/DATA_CARD.md` and `docs/EXPERIMENT_CHECKLIST.md`.
