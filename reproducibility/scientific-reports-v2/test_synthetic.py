"""End-to-end smoke test using explicitly fabricated inputs, never hospital data."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import pandas as pd
from pandas.testing import assert_frame_equal


def main():
    root = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="synthetic-ed-") as tmp:
        p = Path(tmp)
        records = pd.DataFrame({
            "patient_id": ["fake-1", "fake-2", "fake-3", "fake-4"],
            "window_id": ["fictional"] * 4,
            "arrival_time": ["2000-01-01 00:00", "2000-01-01 00:01",
                             "2000-01-01 00:02", "2000-01-01 00:03"],
            "triage_observed": ["C3", "C2", "C4", "C3"],
            "evaluation_case": [False, True, True, True],
        })
        cohort = p / "cohort.csv"
        records.to_csv(cohort, index=False)
        service = p / "service.json"
        service.write_text(json.dumps({
            "registration_minutes": [1, 2], "triage_minutes": [2, 3],
            "attention_global_minutes": [4, 6, 8], "attention_by_class_minutes": {},
        }))
        config = p / "config.json"
        config.write_text(json.dumps({
            "registration_capacity": 1, "doctor_capacity": 1, "box_capacity": 1,
            "doctor_occupancy_fraction": 1, "box_occupancy_fraction": 1,
            "triage_factor": 1,
        }))
        assignment_dir = p / "assignments"
        assignment_dir.mkdir()
        rows = []
        for rep in range(2):
            for policy in ("A", "B"):
                a = records.loc[records.evaluation_case, ["patient_id", "window_id", "triage_observed"]].copy()
                a["triage_assigned"] = ["C3", "C3", "C3"] if policy == "A" else ["C2", "C3", "C4"]
                path = assignment_dir / f"{rep}-{policy}.csv"
                a.to_csv(path, index=False)
                rows.append({"replica": rep, "policy": policy, "file": path.name,
                             "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        manifest = p / "manifest.csv"
        pd.DataFrame(rows).to_csv(manifest, index=False)
        common = [sys.executable, str(root / "run_experiment.py"),
                  "--cohort", str(cohort), "--service-inputs", str(service),
                  "--assignment-root", str(assignment_dir),
                  "--assignment-manifest", str(manifest), "--model-config", str(config),
                  "--capacities", "1", "--replications", "4", "--workers", "1",
                  "--master-seed", "42", "--assignment-realizations", "2"]
        for variant in ("original", "accelerated"):
            cmd = common + ["--checkpoint-root", str(p / (variant + "-checkpoints")),
                            "--output-dir", str(p / variant)]
            if variant == "accelerated":
                cmd.append("--accelerated")
            subprocess.run(cmd, check=True)
        for name in ("replication_level_results.csv", "absolute_process_estimands.csv",
                     "paired_priority_effect_estimands.csv", "classification_transition_estimands.csv"):
            assert_frame_equal(pd.read_csv(p / "original" / name),
                               pd.read_csv(p / "accelerated" / name), check_exact=True)
        for rep in range(4):
            name = f"replicate_{rep:03d}_patient_deltas.csv.gz"
            assert_frame_equal(pd.read_csv(p / "original-checkpoints" / "triage_capacity_1" / name),
                               pd.read_csv(p / "accelerated-checkpoints" / "triage_capacity_1" / name),
                               check_exact=True)
        out = p / "estimates.csv"
        subprocess.run([sys.executable, str(root / "estimate.py"), "--summary",
                        str(p / "original" / "replication_level_results.csv"),
                        "--out", str(out)], check=True)
        frame = pd.read_csv(out)
        assert set(frame.policy) == {"A", "B"}
        assert (frame.loc[frame.clusters == 2, "t95_lower"].notna()).all()
    print("Synthetic smoke test passed; original and accelerated outputs match.")


if __name__ == "__main__":
    main()
