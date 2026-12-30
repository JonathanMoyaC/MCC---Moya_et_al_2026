# External input specification

All input files are supplied locally by the researcher. Paths, records,
configurations, data-derived values, and the output of the experiment must
not be committed to this repository.

## Cohort

CSV with one row per patient episode within each observation window:

| Column | Type |
|---|---|
| patient_id | string, stable within a window |
| window_id | string |
| arrival_time | ISO 8601 timestamp |
| triage_observed | C1, C2, C3, C4, or C5 |
| evaluation_case | true/false (or 1/0) |

Priority categories are ordered from C1 to C5, in decreasing urgency.
Include the authorized warm-up episodes and the evaluation episodes;
only evaluation episodes enter the analysis. Do not change the identifiers,
window definitions, timestamps, or inclusion flags when preparing an
authorized reproduction. Identifiers must agree exactly between the cohort
and assignment files; any normalization or legacy identifier conversion
must be performed privately before running this code.

## Service inputs

A JSON object with these keys; all arrays are drawn from authorized local
inputs or fabricated solely for software testing:

- `registration_minutes`: duration vector.
- `triage_minutes`: duration vector.
- `attention_global_minutes`: duration vector.
- `attention_by_class_minutes`: object mapping a category to a duration
  vector, if available.

Durations are in minutes. The model validates input ranges and applies
deterministic empirical quantile sampling at runtime. No service distributions
are estimated from length of stay or waiting-time observations by this driver.

## Assignments

A separate CSV (optionally gzip-compressed) per assignment realization and
policy. Columns: `patient_id`, `window_id`, `triage_observed`,
`triage_assigned`. Both category columns use C1–C5. Every evaluation episode
must have exactly one matching row; observed categories must match the cohort.
Warm-up episodes retain their observed priorities.

The assignment manifest is a CSV with `replica` (zero-based realization
index), `policy` (A or B), `file` (relative path inside the assignment
directory) and `sha256` (hash of the file bytes). The driver verifies each
assignment file's hash. Simulation replication index modulo the number of
assignment realizations determines the assignment realization.

## Configuration

Provide a separate JSON object of `ModelConfig` keyword arguments, including
the required registration, doctor and box capacities, the resource occupancy
fractions, service-time factors, queue-aging parameters and drain limit.
Optional hourly capacity schedules are supported. Use the exact parameters
required by the authorized research design; the generic defaults in the model
are not a substitute for the study configuration.

Master seed, replication count, assignment-realization count and triage
capacity are supplied through command-line arguments. Run distinct
triage-duration factors in separate output directories.

## Outputs

The driver writes checkpoint-level simulated patient differences and
replication summaries, followed by absolute process, paired priority and
transition estimands. These files can contain sensitive derived information;
keep them private, including the run manifest. `estimate.py` operates on the
local replication-level table. No output is included in this release.
