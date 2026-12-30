"""Paired ED simulation with externally supplied study inputs and configuration."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from ueh_mesa import EmpiricalInputModel, EmergencyDepartmentModelMesa, ModelConfig

POLICIES = {"observed_priority_reference": "observed", "A": "A", "B": "B"}
SUBGROUPS = (
    "all_patients", "misclassified_patients", "undertriaged_patients",
    "overtriaged_patients", "high_acuity_undertriaged_patients", "C2_to_C3_patients",
)
STAGE_METRICS = (
    "registration_queue_wait_min", "registration_duration_min",
    "triage_queue_wait_min", "triage_duration_min",
    "arrival_to_triage_start_min", "post_triage_wait_for_medical_care_min",
    "door_to_doctor_min", "length_of_stay_min",
)


def load_service_inputs(path: str) -> EmpiricalInputModel:
    x = json.loads(Path(path).read_text(encoding="utf-8"))
    registration = tuple(map(float, x["registration_minutes"]))
    return EmpiricalInputModel(
        registration=registration,
        triage=tuple(map(float, x["triage_minutes"])),
        attention_global=tuple(map(float, x["attention_global_minutes"])),
        attention_by_class={k: tuple(map(float, v)) for k, v in x["attention_by_class_minutes"].items()},
        metadata={},
    )


def load_assignment(root: str, manifest: pd.DataFrame, assignment_rep: int, policy: str) -> pd.DataFrame:
    row = manifest[(manifest.replica == assignment_rep) & (manifest.policy == policy)]
    if len(row) != 1:
        raise RuntimeError("Expected one assignment entry per realization and policy")
    base = Path(root).resolve()
    path = (base / str(row.iloc[0]["file"])).resolve()
    if not path.is_relative_to(base):
        raise RuntimeError("Assignment path must remain within its supplied directory")
    if hashlib.sha256(path.read_bytes()).hexdigest() != row.iloc[0].sha256:
        raise RuntimeError("Assignment hash mismatch")
    return pd.read_csv(path, dtype={"patient_id": str, "window_id": str})


def make_rows(cohort: pd.DataFrame, assignment: pd.DataFrame | None) -> pd.DataFrame:
    frame = cohort.copy()
    if assignment is None:
        frame["triage_assigned"] = frame.triage_observed
    else:
        a = assignment[["patient_id", "window_id", "triage_observed", "triage_assigned"]].copy()
        frame = frame.merge(a, on=["patient_id", "window_id"], how="left",
                            suffixes=("", "_assignment"), validate="one_to_one")
        eval_mask = frame.evaluation_case
        if frame.loc[eval_mask, "triage_assigned"].isna().any():
            raise RuntimeError("Missing evaluation assignments")
        if (frame.loc[eval_mask, "triage_observed"] != frame.loc[eval_mask, "triage_observed_assignment"]).any():
            raise RuntimeError("Observed category mismatch")
        frame.loc[~eval_mask, "triage_assigned"] = frame.loc[~eval_mask, "triage_observed"]
    return frame[["patient_id", "window_id", "arrival_time", "triage_observed", "triage_assigned", "evaluation_case"]]


def subgroup_mask(frame: pd.DataFrame, name: str) -> np.ndarray:
    observed = frame.triage_observed.str[1:].astype(int)
    assigned = frame.triage_assigned.str[1:].astype(int)
    return {
        "all_patients": np.ones(len(frame), dtype=bool),
        "misclassified_patients": observed != assigned,
        "undertriaged_patients": assigned > observed,
        "overtriaged_patients": assigned < observed,
        "high_acuity_undertriaged_patients": (observed <= 2) & (assigned > observed),
        "C2_to_C3_patients": (observed == 2) & (assigned == 3),
    }[name]


def add_stage_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    f = frame.copy()
    f["registration_queue_wait_min"] = f.registration_start - f.arrival_minute
    f["registration_duration_min"] = f.registration_end - f.registration_start
    f["triage_queue_wait_min"] = f.triage_start - f.registration_end
    f["triage_duration_min"] = f.triage_end - f.triage_start
    f["arrival_to_triage_start_min"] = f.triage_start - f.arrival_minute
    f["post_triage_wait_for_medical_care_min"] = f.attention_start - f.triage_end
    f["door_to_doctor_min"] = f.attention_start - f.arrival_minute
    f["length_of_stay_min"] = f.departure - f.arrival_minute
    return f


def run_one(task: tuple) -> dict:
    (triage_capacity, sim_rep, cohort_path, service_path, assignment_root,
     manifest_path, checkpoint_root, master_seed, base_config, assignment_realizations, accelerated) = task
    cap_dir = Path(checkpoint_root) / f"triage_capacity_{triage_capacity}"
    cap_dir.mkdir(parents=True, exist_ok=True)
    summary_path = cap_dir / f"replicate_{sim_rep:03d}_summary.csv"
    delta_path = cap_dir / f"replicate_{sim_rep:03d}_patient_deltas.csv.gz"
    if summary_path.exists() and delta_path.exists():
        return {"triage_capacity": triage_capacity, "simulation_replication": sim_rep, "status": "reused"}

    cohort = pd.read_csv(cohort_path, dtype={"patient_id": str, "window_id": str})
    cohort.arrival_time = pd.to_datetime(cohort.arrival_time)
    flags = cohort.evaluation_case.astype(str).str.lower()
    if not flags.isin(["true", "false", "0", "1"]).all():
        raise ValueError("evaluation_case must be boolean")
    cohort.evaluation_case = flags.isin(["true", "1"])
    if not cohort.groupby("window_id").evaluation_case.any().all():
        raise ValueError("Each window must contain evaluation cases")
    manifest = pd.read_csv(manifest_path)
    services = load_service_inputs(service_path)
    assignment_rep = sim_rep % assignment_realizations
    assignments = {
        "observed": None,
        "A": load_assignment(assignment_root, manifest, assignment_rep, "A"),
        "B": load_assignment(assignment_root, manifest, assignment_rep, "B"),
    }
    config = dict(base_config, triage_capacity=int(triage_capacity))
    model_type = EmergencyDepartmentModelMesa
    if accelerated:
        from exact_acceleration import EquivalentBookkeepingModel
        model_type = EquivalentBookkeepingModel
    patients: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict] = []

    for policy_name, raw_policy in POLICIES.items():
        rows = make_rows(cohort, assignments[raw_policy])
        patient_parts = []
        minute_parts = []
        for window_id, window in rows.groupby("window_id", sort=False):
            model = model_type(
                window[["patient_id", "arrival_time", "triage_observed", "triage_assigned"]].to_dict("records"),
                services,
                config=ModelConfig(master_seed=master_seed, replication_id=sim_rep, **config),
            )
            patient_records, minute_records = model.run_to_completion()
            pf = pd.DataFrame(patient_records).merge(
                window[["patient_id", "evaluation_case"]], on="patient_id", validate="one_to_one"
            )
            pf = add_stage_metrics(pf.loc[pf.evaluation_case].copy())
            pf["window_id"] = window_id
            patient_parts.append(pf)
            mf = pd.DataFrame(minute_records)
            mf["window_id"] = window_id
            minute_parts.append(mf)
        patient_frame = pd.concat(patient_parts, ignore_index=True)
        minute_frame = pd.concat(minute_parts, ignore_index=True)
        patients[policy_name] = patient_frame
        row = {
            "triage_capacity": triage_capacity,
            "simulation_replication": sim_rep,
            "assignment_replication": assignment_rep,
            "policy": policy_name,
            "evaluation_patients": len(patient_frame),
        }
        for metric in STAGE_METRICS:
            row[f"mean_{metric}"] = float(patient_frame[metric].mean())
            row[f"median_{metric}"] = float(patient_frame[metric].median())
            row[f"p90_{metric}"] = float(patient_frame[metric].quantile(0.90))
        for queue in ("queue_registration", "queue_triage", "queue_attention"):
            row[f"mean_{queue}"] = float(minute_frame[queue].mean())
            row[f"p90_{queue}"] = float(minute_frame[queue].quantile(0.90))
        for util in ("registration_utilization", "triage_utilization", "doctor_utilization", "box_utilization"):
            row[f"mean_{util}"] = float(minute_frame[util].mean())
        summary_rows.append(row)

    ref = patients["observed_priority_reference"][
        ["patient_id", "window_id", "post_triage_wait_for_medical_care_min", "length_of_stay_min"]
    ].rename(columns={
        "post_triage_wait_for_medical_care_min": "reference_post_triage_wait_min",
        "length_of_stay_min": "reference_length_of_stay_min",
    })
    delta_parts = []
    for policy_name in ("A", "B"):
        d = patients[policy_name].merge(ref, on=["patient_id", "window_id"], validate="one_to_one")
        d["added_post_triage_wait_min"] = d.post_triage_wait_for_medical_care_min - d.reference_post_triage_wait_min
        d["added_length_of_stay_min"] = d.length_of_stay_min - d.reference_length_of_stay_min
        d["triage_capacity"] = triage_capacity
        d["simulation_replication"] = sim_rep
        d["assignment_replication"] = assignment_rep
        d["policy"] = policy_name
        keep = ["triage_capacity", "simulation_replication", "assignment_replication", "policy", "patient_id",
                "window_id", "triage_observed", "triage_assigned", "added_post_triage_wait_min",
                "added_length_of_stay_min"]
        delta_parts.append(d[keep])
        for subgroup in SUBGROUPS:
            z = d.loc[subgroup_mask(d, subgroup)]
            n = len(z)
            summary_rows.append({
                "triage_capacity": triage_capacity,
                "simulation_replication": sim_rep,
                "assignment_replication": assignment_rep,
                "policy": policy_name,
                "subgroup": subgroup,
                "subgroup_n": n,
                "mean_added_post_triage_wait_min": float(z.added_post_triage_wait_min.mean()) if n else np.nan,
                "median_added_post_triage_wait_min": float(z.added_post_triage_wait_min.median()) if n else np.nan,
                "p90_added_post_triage_wait_min": float(z.added_post_triage_wait_min.quantile(0.90)) if n else np.nan,
                "proportion_added_wait_over_15_min": float((z.added_post_triage_wait_min > 15).mean()) if n else np.nan,
                "proportion_added_wait_over_30_min": float((z.added_post_triage_wait_min > 30).mean()) if n else np.nan,
                "proportion_added_wait_over_60_min": float((z.added_post_triage_wait_min > 60).mean()) if n else np.nan,
                "mean_added_length_of_stay_min": float(z.added_length_of_stay_min.mean()) if n else np.nan,
            })

    pd.DataFrame(summary_rows).to_csv(summary_path, index=False)
    pd.concat(delta_parts, ignore_index=True).to_csv(delta_path, index=False, compression="gzip")
    return {"triage_capacity": triage_capacity, "simulation_replication": sim_rep, "status": "completed"}


def percentile_interval(values: pd.Series) -> tuple[float, float, float]:
    v = values.dropna().astype(float)
    return float(v.mean()), float(v.quantile(0.025)), float(v.quantile(0.975))


def aggregate(checkpoint_root: Path, output_dir: Path, capacities: list[int], replications: int, master_seed: int, assignment_realizations: int) -> None:
    summary_files = [checkpoint_root / f"triage_capacity_{c}" / f"replicate_{r:03d}_summary.csv"
                     for c in capacities for r in range(replications)]
    delta_files = [checkpoint_root / f"triage_capacity_{c}" / f"replicate_{r:03d}_patient_deltas.csv.gz"
                   for c in capacities for r in range(replications)]
    missing = [str(p) for p in summary_files + delta_files if not p.exists()]
    if missing:
        raise RuntimeError(f"Cannot aggregate; {len(missing)} checkpoint files are missing. First: {missing[0]}")
    summaries = pd.concat((pd.read_csv(p) for p in summary_files), ignore_index=True)
    deltas = pd.concat((pd.read_csv(p) for p in delta_files), ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries.to_csv(output_dir / "replication_level_results.csv", index=False)

    absolute = summaries[summaries.subgroup.isna()].copy()
    absolute_rows = []
    numeric_cols = [c for c in absolute.columns if c.startswith(("mean_", "median_", "p90_"))]
    for (cap, policy), z in absolute.groupby(["triage_capacity", "policy"]):
        for metric in numeric_cols:
            estimate, low, high = percentile_interval(z[metric])
            absolute_rows.append({"triage_capacity": cap, "policy": policy, "metric": metric,
                                  "estimate": estimate, "ci95_low": low, "ci95_high": high,
                                  "replications": z.simulation_replication.nunique()})
    pd.DataFrame(absolute_rows).to_csv(output_dir / "absolute_process_estimands.csv", index=False)

    relative = summaries[summaries.subgroup.notna()].copy()
    relative_metrics = [
        "mean_added_post_triage_wait_min", "median_added_post_triage_wait_min",
        "p90_added_post_triage_wait_min", "proportion_added_wait_over_30_min",
        "proportion_added_wait_over_60_min", "mean_added_length_of_stay_min",
    ]
    relative_rows = []
    for (cap, policy, subgroup), z in relative.groupby(["triage_capacity", "policy", "subgroup"]):
        for metric in relative_metrics:
            estimate, low, high = percentile_interval(z[metric])
            relative_rows.append({"triage_capacity": cap, "policy": policy, "subgroup": subgroup,
                                  "metric": metric, "estimate": estimate, "ci95_low": low,
                                  "ci95_high": high, "replications": z.simulation_replication.nunique(),
                                  "median_subgroup_n": float(z.subgroup_n.median())})
    pd.DataFrame(relative_rows).to_csv(output_dir / "paired_priority_effect_estimands.csv", index=False)

    transition_rows = []
    for keys, z in deltas.groupby(["triage_capacity", "policy", "triage_observed", "triage_assigned"]):
        cap, policy, observed, assigned = keys
        by_rep = z.groupby("simulation_replication").added_post_triage_wait_min.mean()
        if by_rep.size < 30:
            continue
        estimate, low, high = percentile_interval(by_rep)
        transition_rows.append({"triage_capacity": cap, "policy": policy, "observed_category": observed,
                                "assigned_category": assigned, "estimate_added_wait_min": estimate,
                                "ci95_low": low, "ci95_high": high, "replications_present": by_rep.size,
                                "patient_replication_rows": len(z)})
    pd.DataFrame(transition_rows, columns=["triage_capacity", "policy", "observed_category", "assigned_category", "estimate_added_wait_min", "ci95_low", "ci95_high", "replications_present", "patient_replication_rows"]).to_csv(output_dir / "classification_transition_estimands.csv", index=False)

    manifest = {
        "experiment": "triage capacity sensitivity with paired priority policies",
        "triage_capacities": capacities,
        "simulation_replications_per_capacity_and_policy": replications,
        "policies": list(POLICIES),
        "master_seed": master_seed,
        "assignment_realizations": assignment_realizations,
        "common_random_numbers": True,
        "interpretation": "capacity sensitivity; no capacity is declared empirically correct without staffing data",
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cohort", required=True)
    parser.add_argument("--service-inputs", required=True)
    parser.add_argument("--assignment-root", required=True)
    parser.add_argument("--assignment-manifest", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--capacities", nargs="+", type=int, required=True)
    parser.add_argument("--replications", type=int, required=True)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--master-seed", type=int, required=True)
    parser.add_argument("--assignment-realizations", type=int, required=True)
    parser.add_argument("--model-config", required=True, help="External JSON of ModelConfig keyword arguments")
    parser.add_argument("--accelerated", action="store_true", help="Optional equivalent bookkeeping implementation")
    args = parser.parse_args()
    if min(args.replications, args.assignment_realizations, args.workers, *args.capacities) < 1:
        raise ValueError("Counts must be positive")
    base_config = json.loads(Path(args.model_config).read_text(encoding="utf-8"))
    if {"master_seed", "replication_id", "triage_capacity"} & base_config.keys():
        raise ValueError("Supply seed, replication and triage capacity through the CLI")
    ModelConfig(**base_config)
    # Checkpoint and output directories must be external and new for each experiment.
    repo = Path(__file__).resolve().parents[2]
    checkpoint = Path(args.checkpoint_root).resolve()
    output = Path(args.output_dir).resolve()
    paths = (checkpoint, output, Path(args.cohort).resolve(), Path(args.service_inputs).resolve(),
             Path(args.assignment_root).resolve(), Path(args.assignment_manifest).resolve(),
             Path(args.model_config).resolve())
    if any(p.is_relative_to(repo) for p in paths):
        raise ValueError("All input and output paths must be outside the repository")
    if len(set(args.capacities)) != len(args.capacities):
        raise ValueError("Capacities must be unique")
    if checkpoint == output or checkpoint.is_relative_to(output) or output.is_relative_to(checkpoint):
        raise ValueError("Use separate checkpoint and output directories")
    if checkpoint.exists() and any(checkpoint.iterdir()):
        raise ValueError("Use a new checkpoint directory for each run")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use a new output directory for each run")
    tasks = [(c, r, args.cohort, args.service_inputs, args.assignment_root, args.assignment_manifest,
              args.checkpoint_root, args.master_seed, base_config, args.assignment_realizations, args.accelerated) for c in args.capacities for r in range(args.replications)]
    counts = {"completed": 0, "reused": 0}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(run_one, task) for task in tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            result = future.result()
            counts[result["status"]] += 1
            if index % 8 == 0 or index == len(futures):
                print(f"Progress {index}/{len(futures)} | completed={counts['completed']} reused={counts['reused']}", flush=True)
    aggregate(Path(args.checkpoint_root), Path(args.output_dir), args.capacities, args.replications, args.master_seed, args.assignment_realizations)
    print(f"Finished. Results: {args.output_dir}")


if __name__ == "__main__":
    main()
