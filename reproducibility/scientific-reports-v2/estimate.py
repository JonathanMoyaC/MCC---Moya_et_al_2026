"""Compute assignment-cluster t intervals from local replication summaries."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t


def summarize(frame):
    frame = frame.loc[frame.subgroup.notna()].copy()
    keys = ["triage_capacity", "policy", "subgroup"]
    rows = []
    for key, group in frame.groupby(keys):
        if group.simulation_replication.duplicated().any():
            raise ValueError("Duplicate simulation replication in a group")
        for metric in ("mean_added_post_triage_wait_min", "mean_added_length_of_stay_min"):
            x = group[metric].dropna()
            clusters = group.groupby("assignment_replication")[metric].mean().dropna()
            n = len(clusters)
            mean = clusters.mean()
            halfwidth = t.ppf(.975, n - 1) * clusters.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
            rows.append(dict(zip(keys, key)) | {
                "metric": metric, "replications": len(x), "clusters": n,
                "mean": mean, "t95_lower": mean - halfwidth, "t95_upper": mean + halfwidth,
                "replication_p025": x.quantile(.025), "replication_p975": x.quantile(.975),
                "mean_of_replication_wait_medians": group.median_added_post_triage_wait_min.mean(),
                "mean_percent_wait_over60": 100 * group.proportion_added_wait_over_60_min.mean(),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    dest = Path(args.out).resolve()
    if dest.is_relative_to(Path(__file__).resolve().parents[2]):
        raise ValueError("Output must be kept outside the repository")
    dest.parent.mkdir(parents=True, exist_ok=True)
    summarize(pd.read_csv(args.summary)).to_csv(dest, index=False)
