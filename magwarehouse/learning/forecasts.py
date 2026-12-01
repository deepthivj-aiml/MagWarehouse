"""Fit transparent linear forecasts on reproducible synthetic warehouse samples."""

from dataclasses import dataclass
from math import cos, pi, sin

import numpy as np

SKU_CODES = {"SKU-A": 0.0, "SKU-B": 1.0, "SKU-C": 2.0}


@dataclass(frozen=True)
class LinearRegressionModel:
    coefficients: np.ndarray

    @classmethod
    def fit(cls, features: np.ndarray, targets: np.ndarray) -> "LinearRegressionModel":
        design = np.column_stack((np.ones(features.shape[0]), features))
        coefficients, _, _, _ = np.linalg.lstsq(design, targets, rcond=None)
        return cls(coefficients)

    def predict(self, features: list[float]) -> float:
        return float(np.dot(self.coefficients, np.asarray([1.0, *features], dtype=float)))


@dataclass(frozen=True)
class ForecastBundle:
    demand_model: LinearRegressionModel
    eta_model: LinearRegressionModel
    demand_mae: float
    eta_mae: float
    training_rows: int
    validation_rows: int
    seed: int

    def predict_demand(
        self, sku: str, hour: int, weekday: int, on_hand: int, backlog: int
    ) -> float:
        if sku not in SKU_CODES:
            raise ValueError(f"no synthetic SKU feature mapping exists for {sku}")
        return max(
            0.0,
            self.demand_model.predict(
                _demand_features(sku, hour, weekday, on_hand, backlog)
            ),
        )

    def predict_eta(self, distance_m: float, congestion_count: int) -> float:
        if distance_m < 0 or congestion_count < 0:
            raise ValueError("ETA features must be non-negative")
        return max(0.0, self.eta_model.predict([distance_m, float(congestion_count)]))

    def metrics_row(self) -> dict[str, int | float | str]:
        return {
            "model_source": "synthetic_demo",
            "model_family": "numpy_ordinary_least_squares",
            "training_rows": self.training_rows,
            "validation_rows": self.validation_rows,
            "demand_validation_mae_units": self.demand_mae,
            "eta_validation_mae_s": self.eta_mae,
            "seed": self.seed,
        }


def train_forecasters(seed: int, row_count: int = 256) -> ForecastBundle:
    """Train demand and travel-time regressors and measure them on held-out samples."""
    if row_count < 10:
        raise ValueError("synthetic forecasting requires at least 10 rows")
    rng = np.random.default_rng(seed)
    demand_features: list[list[float]] = []
    eta_features: list[list[float]] = []
    demands: list[float] = []
    etas: list[float] = []
    for _ in range(row_count):
        hour = int(rng.integers(0, 24))
        weekday = int(rng.integers(0, 7))
        sku_code = float(rng.integers(0, len(SKU_CODES)))
        on_hand = int(rng.integers(0, 24))
        backlog = int(rng.integers(0, 8))
        demand_features.append(
            _demand_features(
                next(sku for sku, code in SKU_CODES.items() if code == sku_code),
                hour,
                weekday,
                on_hand,
                backlog,
            )
        )
        demand = (
            3.4
            + 1.5 * sin(2.0 * pi * hour / 24.0)
            + 0.8 * cos(2.0 * pi * hour / 24.0)
            + 0.4 * sku_code
            + 0.55 * backlog
            - 0.08 * on_hand
            + float(rng.normal(0.0, 0.3))
        )
        demands.append(max(0.0, demand))

        distance_m = float(rng.uniform(0.0, 2.4))
        congestion_count = int(rng.integers(0, 6))
        eta_features.append([distance_m, float(congestion_count)])
        etas.append(
            max(
                0.1,
                0.7 + distance_m / 0.35 + 0.4 * congestion_count
                + float(rng.normal(0.0, 0.2)),
            )
        )

    split = int(row_count * 0.8)
    indices = rng.permutation(row_count)
    training_indices, validation_indices = indices[:split], indices[split:]
    demand_matrix = np.asarray(demand_features)
    eta_matrix = np.asarray(eta_features)
    demand_targets, eta_targets = np.asarray(demands), np.asarray(etas)
    demand_model = LinearRegressionModel.fit(
        demand_matrix[training_indices], demand_targets[training_indices]
    )
    eta_model = LinearRegressionModel.fit(eta_matrix[training_indices], eta_targets[training_indices])
    demand_errors = [
        abs(demand_model.predict(_as_feature_list(row)) - demand_targets[index])
        for index, row in zip(validation_indices, demand_matrix[validation_indices])
    ]
    eta_errors = [
        abs(eta_model.predict(_as_feature_list(row)) - eta_targets[index])
        for index, row in zip(validation_indices, eta_matrix[validation_indices])
    ]
    return ForecastBundle(
        demand_model=demand_model,
        eta_model=eta_model,
        demand_mae=float(np.mean(demand_errors)),
        eta_mae=float(np.mean(eta_errors)),
        training_rows=len(training_indices),
        validation_rows=len(validation_indices),
        seed=seed,
    )


def _demand_features(
    sku: str, hour: int, weekday: int, on_hand: int, backlog: int
) -> list[float]:
    if not 0 <= hour < 24 or not 0 <= weekday < 7 or on_hand < 0 or backlog < 0:
        raise ValueError("demand features are outside their supported ranges")
    return [
        sin(2.0 * pi * hour / 24.0),
        cos(2.0 * pi * hour / 24.0),
        weekday / 6.0,
        SKU_CODES[sku],
        float(on_hand),
        float(backlog),
    ]


def _as_feature_list(row: np.ndarray) -> list[float]:
    return [float(value) for value in row]
