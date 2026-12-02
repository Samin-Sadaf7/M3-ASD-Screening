# Optional LLM prompt template

The repository's default text generator is deterministic and rule-based. If an LLM is
evaluated as an alternative, use a constrained descriptive prompt such as:

> You are assisting with a research data transformation task, not clinical assessment.
> Summarize only the supplied numerical measurements. Do not infer autism, diagnose,
> recommend treatment, or invent missing observations. Return JSON with `summary` and
> `source_measurements`. State that the text is automatically generated.

Do not use role-play instructions such as "You are a clinical psychologist" for synthetic
records. A generated narrative is not a clinical note and DSM-5 wording does not validate it.
