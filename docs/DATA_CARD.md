# MM-ASD-Bench data card template

## Intended use
Research into multimodal representation learning and population-level screening methods only.
Not for diagnosis or individual clinical decisions.

## Sources
Record exact dataset name, version, URL, access date, license, access restrictions, cohort,
label definition, and permitted processing for every source. Do not assume sources can be
redistributed or linked at subject level.

## Alignment
For sources without common subject IDs, the provided proxy alignment matches only
age-group, sex, and label strata. It does not establish that two records belong to the same
person. Such pairs are population-level proxies and cannot substantiate individual-level
multimodal inference.

## Splits and leakage
Create train/validation/test partitions on original source subjects before pairing. Record
all source IDs and assert no overlap across partitions. If that cannot be guaranteed, report
the limitation and do not describe the evaluation as subject-independent.

## Synthetic content
Document generator, prompt/model/version (if used), input fields, sampling, human review,
and known artifacts. Synthetic notes are not independent clinical observations.

## Demographics and fairness
Report subgroup counts, missingness, label prevalence, and uncertainty. Avoid interpreting
unstable subgroup metrics where sample sizes are small.

## Privacy
Do not store raw video in the repository. Follow dataset terms, institutional review,
consent requirements, and applicable privacy law. Derived facial features may remain
sensitive biometric/behavioral data.
