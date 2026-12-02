# Experimental checklist

- [ ] Confirm institutional ethics/IRB requirements before processing data.
- [ ] Verify each dataset's current access terms and license.
- [ ] Document label definitions and cohort differences.
- [ ] Split source subjects before any proxy pairing; audit cross-split overlap.
- [ ] Establish unimodal video, tabular, and text baselines.
- [ ] Compare early/late concatenation and gated attention.
- [ ] Ablate clinical prompts, generic prompts, and no prompts.
- [ ] Compare prompt-guided model against parameter-matched baseline.
- [ ] Run multiple seeds and report mean, standard deviation, and confidence intervals.
- [ ] Evaluate cross-dataset generalization without reusing test data for tuning.
- [ ] Report sensitivity, specificity, macro-F1, AUROC, calibration, and subgroup counts.
- [ ] Have qualified domain experts review any clinically worded outputs.
- [ ] Measure latency and peak memory on named hardware; do not infer edge readiness.
- [ ] Include limitations of synthetic text and proxy alignment prominently.
