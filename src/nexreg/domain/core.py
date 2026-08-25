from __future__ import annotations
from dataclasses import dataclass, field
from typing import Protocol, Any
import numpy as np

@dataclass(frozen=True)
class DatasetBundle:
    name: str
    X: np.ndarray
    y: np.ndarray
    feature_names: tuple[str, ...]
    feature_types: tuple[str, ...]
    categorical_for_conditioning: tuple[int, ...] = ()
    task: str = "regression"

@dataclass(frozen=True)
class DataSplit:
    train_idx: np.ndarray
    test_idx: np.ndarray

@dataclass
class Partition:
    labels: np.ndarray
    n_regions: int
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class FitResult:
    partition: Partition
    objective: float
    fidelity: float
    boundary: float
    diagnostics: dict[str, Any] = field(default_factory=dict)

class Regionalizer(Protocol):
    def fit(self, X: np.ndarray, loss_oracle: Any, max_regions: int, feature_types: tuple[str, ...] | None = None) -> FitResult: ...
    def assign(self, X: np.ndarray) -> np.ndarray: ...
