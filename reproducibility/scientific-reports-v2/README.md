# Scientific Reports V2 — simulation reproducibility code

This directory provides a standalone agent-based emergency-department simulation
and analysis workflow. It is a **code-and-documentation release**. It contains
no study data, assignment realizations, empirical duration samples, calibrated
study configuration, patient-level outputs, aggregate results, or audit tables.
This implementation is not intended for clinical decision-making.

## Scope

- `ueh_mesa/model.py`: archived simulation engine, preserved byte for byte.
- `ueh_mesa/calibration.py`: deterministic sampling functions and an input
  container; no embedded empirical values.
- `run_experiment.py`: public input adapter and paired simulation driver.
  The adapter requires externally supplied configuration and standardized
  inputs. It is not a byte-identical copy of the private archival runner.
- `exact_acceleration.py`: optional bookkeeping implementation. The original
  engine remains the default; the acceleration can be checked against it.
- `estimate.py`: assignment-cluster confidence intervals and descriptive
  replication summaries, calculated from locally generated summaries.
- `test_synthetic.py`: executable smoke test with deliberately fabricated,
  temporary inputs that exercises both engines and the analysis.

The observed-priority reference and policies A and B are alternative priority
assignments over the same evaluation cohort. A and B are neutral labels; they
do not describe classification architectures. The workflow does not train a
classifier. It evaluates the operational consequences of supplied assignments.

## Installation and synthetic test

Use Python 3.12, preferably in an isolated environment. The dependency
versions are fixed in `requirements.txt`. From this directory:

```bash
python -m venv .venv
# Activate the environment using the command appropriate for your OS.
python -m pip install -r requirements.txt
python test_synthetic.py
```

The synthetic test generates inputs in a temporary directory, executes both
engine variants, compares the output tables and patient-level simulated
differences, then removes the temporary inputs and outputs. This tests the
software pipeline, not the scientific findings.

## Inputs for an authorized reproduction

All input files and output directories must be outside the repository.
Use a new, empty checkpoint directory and separate output directory for each
experimental configuration.

The required inputs are specified in [INPUTS.md](INPUTS.md). An authorized
researcher must independently obtain the original evaluation cohort, priority
assignment realizations, service-time input distributions, configuration and
experimental parameters. Do not substitute arbitrary inputs and describe
the resulting estimates as reproducing the study.

For an experiment, set the paths and design parameters to the authorized
configuration and run:

```bash
python run_experiment.py \
  --cohort "$COHORT_CSV" \
  --service-inputs "$SERVICE_INPUTS_JSON" \
  --assignment-root "$ASSIGNMENT_DIR" \
  --assignment-manifest "$MANIFEST_CSV" \
  --model-config "$MODEL_CONFIG_JSON" \
  --checkpoint-root "$PRIVATE_CHECKPOINT_DIR" \
  --output-dir "$PRIVATE_OUTPUT_DIR" \
  --capacities "$TRIAGE_CAPACITY" \
  --replications "$REPLICATIONS" \
  --assignment-realizations "$ASSIGNMENT_REALIZATIONS" \
  --master-seed "$MASTER_SEED" \
  --workers 1
```

Repeat with the configuration required by the research protocol (including
the triage-duration factor), using new output paths for each execution. Add
`--accelerated` only if you want the optional variant.

To calculate the central grouped estimates locally:

```bash
python estimate.py \
  --summary "$PRIVATE_OUTPUT_DIR/replication_level_results.csv" \
  --out "$PRIVATE_ANALYSIS_DIR/central_estimates.csv"
```

The simulation uses common random numbers for paired comparisons. The central
interval is a Student t interval across assignment-realization cluster means,
with equal weight per realization. Replication percentiles describe the
variation across simulation replicates; they are not confidence limits for the
same estimand. Mean replication medians are not pooled patient medians.

All generated files remain private. Even generated aggregate outputs should
not be uploaded without authorization. The published code does not, by
itself, permit independent verification of definitive study figures without
access to the authorized inputs and complete design.

## Source integrity

`SHA256SUMS.txt` identifies only files included in this code-and-documentation
release. It does not contain fingerprints of the restricted research data.
