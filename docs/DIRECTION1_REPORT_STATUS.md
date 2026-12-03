# Direction 1: status and next checks

The six-condition, 64-case/task benchmark is background validation. The main
study tests causal interventions on SC content (proposal Section 4.1).

## Available evidence

[Midterm archive](../results/interim_sc_case_study/README.md): 31 selected
branches, all 166 condition records, three figures and exact execution source.
MBPP277 has 162 completed perturbation configurations plus one baseline;
three partial pulse prefixes are excluded from completed counts.
544 exports passed native-prefix, sampling/acceptance and edit-continuity checks.
18 exact intervention replays and one native comparison passed.

The main observations are coordinated renaming, erroneous operators that
recover or persist, and re-noising at an adaptive stop. These are single-case
findings: one prompt and one seed, not independent trials.

## Next checks

Use [the shortlist](DIRECTION1_CASE_SHORTLIST.csv) for a few independent cases.
MBPP277 and GSM480 have intervention evidence; MBPP19/401 and GSM29 are selected
candidates only. Replay each baseline and locate the semantic span before editing.
Compare baseline, SC-only, canvas-only, joint and original-content controls;
record subsequent 1/3/5 steps, actual acceptance, recovery and correctness.

See [operator definitions](INTERVENTION_TAXONOMY.md) and the
[Direction 2 handoff](../exp_code/positional_intervention/README.md).
