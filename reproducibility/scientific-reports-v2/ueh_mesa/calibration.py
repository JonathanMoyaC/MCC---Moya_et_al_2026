"""Sampling primitives. All duration vectors must be supplied by the caller."""
from dataclasses import dataclass
from hashlib import blake2b
from math import floor
from typing import Mapping, Sequence
import numpy as np

def stable_uniform(master_seed: int, replication_id: int, entity_id: str, process: str) -> float:
    """Deterministic keyed uniform draw using BLAKE2b."""
    payload = f"{int(master_seed)}|{int(replication_id)}|{str(entity_id)}|{str(process)}".encode("utf-8")
    digest = blake2b(payload, digest_size=8, person=b"UEH_VE").digest()
    integer = int.from_bytes(digest, byteorder="big", signed=False)
    return (integer + 0.5) / (2**64)


def empirical_quantile_sample(values: Sequence[float], u: float) -> int:
    """Discrete empirical quantile."""
    cleaned = np.asarray([float(v) for v in values if 1 <= float(v) <= 720], dtype=float)
    if cleaned.size == 0:
        raise ValueError("Distribución empírica vacía tras aplicar límites 1–720 min.")
    cleaned.sort()
    index = min(int(floor(u * len(cleaned))), len(cleaned) - 1)
    return max(1, int(round(cleaned[index])))


def empirical_quantile_sample_sorted(values: Sequence[float], u: float) -> int:
    """Same operation for a validated, already sorted input vector."""
    if not values:
        raise ValueError("Distribución empírica vacía.")
    index = min(int(floor(u * len(values))), len(values) - 1)
    return max(1, int(round(float(values[index]))))

@dataclass(frozen=True)
class EmpiricalInputModel:
    registration: tuple[float, ...]
    triage: tuple[float, ...]
    attention_global: tuple[float, ...]
    attention_by_class: Mapping[str, tuple[float, ...]]
    metadata: Mapping[str, object]

    def as_service_samples(self) -> dict[str, Sequence[float]]:
        samples: dict[str, Sequence[float]] = {
            "registration": self.registration,
            "triage": self.triage,
            "attention": self.attention_global,
        }
        samples.update({f"attention_{category}": values for category, values in self.attention_by_class.items()})
        return samples

