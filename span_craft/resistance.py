"""Spatially blocked XGBoost training and the probability-to-resistance transform."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from rasterio.transform import Affine, xy
from scipy import ndimage
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from xgboost import XGBClassifier

RANDOM_SEED = 20260724
DEFAULT_CONFIG = {
    "random_seed": RANDOM_SEED,
    "labels": {
        "clcd_classes": {
            "1": "cropland",
            "2": "forest",
            "3": "shrub",
            "4": "grassland",
            "5": "water",
            "6": "snow_ice",
            "7": "barren",
            "8": "impervious",
            "9": "wetland",
        },
        "natural_codes": [2, 3, 4, 9],
        "impervious_code": 8,
        "natural_core_erosion_m": 300.0,
    },
    "resistance": {
        "method": "xgboost_landcover_proxy_100m",
        "features": [
            "ndvi",
            "elevation",
            "slope",
            "distance_water",
            "distance_road",
            "distance_rail",
            "population",
            "gdp",
        ],
        "samples_per_class": 10000,
        "minimum_sample_spacing_m": 100.0,
        "spatial_cv_block_m": 20000.0,
        "regional_cell_size_m": 100.0,
        "minimum_mean_auc": 0.80,
        "minimum_fold_auc": 0.75,
        "xgboost": {
            "n_estimators": 500,
            "max_depth": 6,
            "learning_rate": 0.04,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 2,
            "gamma": 0.0,
            "reg_lambda": 1.0,
            "reg_alpha": 0.0,
            "n_jobs": 6,
        },
        "empirical_benchmark": {
            "lulc_resistance": {
                "1": 55,
                "2": 5,
                "3": 10,
                "4": 20,
                "5": 80,
                "6": 70,
                "7": 85,
                "8": 100,
                "9": 15,
            },
            "road_decay_m": 5000.0,
            "rail_decay_m": 3000.0,
            "weights": {
                "lulc": 0.40,
                "slope": 0.20,
                "population": 0.15,
                "gdp": 0.10,
                "road": 0.10,
                "rail": 0.05,
            },
        },
    },
}


def robust_limits(values: np.ndarray, log1p: bool = False) -> tuple[float, float]:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if log1p:
        finite = np.log1p(np.maximum(finite, 0))
    if not len(finite):
        return 0.0, 1.0
    low, high = np.quantile(finite, [0.01, 0.99])
    if not np.isfinite(high) or high <= low:
        high = low + 1.0
    return float(low), float(high)


def normalize(
    values: np.ndarray,
    limits: tuple[float, float],
    log1p: bool = False,
) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    if log1p:
        array = np.log1p(np.maximum(array, 0))
    low, high = limits
    return np.clip((array - low) / max(high - low, 1e-12), 0, 1)


def model_features(raw: dict[str, np.ndarray], limits: dict) -> dict[str, np.ndarray]:
    return {
        "ndvi": np.clip(raw["ndvi"], 0, 1),
        "elevation": normalize(raw["elevation"], limits["elevation"]),
        "slope": normalize(raw["slope"], limits["slope"]),
        "distance_water": normalize(
            raw["distance_water"], limits["distance_water"], log1p=True
        ),
        "distance_road": normalize(
            raw["distance_road"], limits["distance_road"], log1p=True
        ),
        "distance_rail": normalize(
            raw["distance_rail"], limits["distance_rail"], log1p=True
        ),
        "population": normalize(raw["population"], limits["population"], log1p=True),
        "gdp": normalize(raw["gdp"], limits["gdp"], log1p=True),
    }


def predict_arrays(
    model,
    feature_names: list[str],
    raw: dict[str, np.ndarray],
    limits: dict,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.ones(next(iter(raw.values())).shape, dtype=bool)
    for name in feature_names:
        valid &= np.isfinite(raw[name])
    probability = np.full(valid.shape, np.nan, dtype=np.float32)
    if valid.any():
        features = model_features(raw, limits)
        matrix = np.column_stack(
            [features[name][valid] for name in feature_names]
        ).astype(np.float32)
        probability[valid] = model.predict_proba(matrix)[:, 1].astype(np.float32)
    resistance = np.full(valid.shape, np.nan, dtype=np.float32)
    resistance[valid] = 1.0 + 99.0 * (1.0 - probability[valid])
    return probability, resistance


def fit_resistance(
    coarse_raw: dict[str, np.ndarray],
    coarse_lulc: np.ndarray,
    coarse_transform: Affine,
    config: dict | None = None,
):
    """Fit the fixed XGBoost model from aligned, projected predictor arrays."""
    config = DEFAULT_CONFIG if config is None else config
    feature_names = list(config["resistance"]["features"])
    limits = {
        name: robust_limits(
            values,
            log1p=name
            in {
                "distance_water",
                "distance_road",
                "distance_rail",
                "population",
                "gdp",
            },
        )
        for name, values in coarse_raw.items()
        if name != "ndvi"
    }

    natural_codes = set(map(int, config["labels"]["natural_codes"]))
    built_code = int(config["labels"]["impervious_code"])
    natural = np.isin(coarse_lulc, list(natural_codes))
    erosion_m = float(config["labels"]["natural_core_erosion_m"])
    coarse_cell = math.sqrt(abs(coarse_transform.a * coarse_transform.e))
    erosion_iterations = max(1, int(math.ceil(erosion_m / coarse_cell)))
    natural_core = ndimage.binary_erosion(
        natural,
        structure=np.ones((3, 3), dtype=bool),
        iterations=erosion_iterations,
        border_value=0,
    )
    impervious = coarse_lulc == built_code
    feature_valid = np.ones(coarse_lulc.shape, dtype=bool)
    for name in feature_names:
        feature_valid &= np.isfinite(coarse_raw[name])
    positive_pool = np.flatnonzero(natural_core & feature_valid)
    negative_pool = np.flatnonzero(impervious & feature_valid)

    requested = int(config["resistance"]["samples_per_class"])
    sample_n = min(requested, len(positive_pool), len(negative_pool))
    if sample_n < requested:
        raise RuntimeError(
            "Insufficient balanced proxy-label samples: "
            f"positive={len(positive_pool)}, negative={len(negative_pool)}, "
            f"requested={requested}"
        )
    rng = np.random.default_rng(int(config["random_seed"]))
    positive_sample = rng.choice(positive_pool, size=sample_n, replace=False)
    negative_sample = rng.choice(negative_pool, size=sample_n, replace=False)
    sample_flat = np.concatenate([positive_sample, negative_sample])
    labels = np.concatenate(
        [
            np.ones(sample_n, dtype=np.uint8),
            np.zeros(sample_n, dtype=np.uint8),
        ]
    )
    rows, cols = np.unravel_index(sample_flat, coarse_lulc.shape)
    features = model_features(
        {name: coarse_raw[name][rows, cols] for name in feature_names},
        limits,
    )
    matrix = np.column_stack([features[name] for name in feature_names]).astype(
        np.float32
    )
    xs, ys = xy(coarse_transform, rows, cols, offset="center")
    block_m = float(config["resistance"]["spatial_cv_block_m"])
    groups = np.floor(np.asarray(xs) / block_m).astype(np.int64) * 1_000_000 + np.floor(
        np.asarray(ys) / block_m
    ).astype(np.int64)

    parameters = dict(config["resistance"]["xgboost"])
    parameters.update(
        tree_method="hist",
        random_state=int(config["random_seed"]),
        eval_metric="logloss",
    )
    fold_rows = []
    splitter = GroupKFold(n_splits=5)
    for fold, (train_index, test_index) in enumerate(
        splitter.split(matrix, labels, groups), start=1
    ):
        if len(np.unique(labels[test_index])) < 2:
            raise RuntimeError(f"Spatial fold {fold} contains one class")
        fold_model = XGBClassifier(**parameters)
        fold_model.fit(matrix[train_index], labels[train_index])
        probability = fold_model.predict_proba(matrix[test_index])[:, 1]
        prediction = (probability >= 0.5).astype(np.uint8)
        fold_rows.append(
            {
                "fold": fold,
                "auc": roc_auc_score(labels[test_index], probability),
                "average_precision": average_precision_score(
                    labels[test_index], probability
                ),
                "accuracy": accuracy_score(labels[test_index], prediction),
                "precision": precision_score(
                    labels[test_index], prediction, zero_division=0
                ),
                "recall": recall_score(labels[test_index], prediction, zero_division=0),
                "f1": f1_score(labels[test_index], prediction, zero_division=0),
                "test_n": len(test_index),
                "test_positive": int(labels[test_index].sum()),
                "test_negative": int((labels[test_index] == 0).sum()),
            }
        )
    metrics = pd.DataFrame(fold_rows)

    mean_auc = float(metrics.auc.mean())
    minimum_auc = float(metrics.auc.min())
    if mean_auc < float(
        config["resistance"]["minimum_mean_auc"]
    ) or minimum_auc < float(config["resistance"]["minimum_fold_auc"]):
        raise RuntimeError(
            f"Spatial CV below thresholds: mean AUC={mean_auc:.4f}, "
            f"minimum fold AUC={minimum_auc:.4f}"
        )
    model = XGBClassifier(**parameters)
    model.fit(matrix, labels)
    return model, feature_names, limits, metrics


def empirical_benchmark(
    coarse_raw: dict[str, np.ndarray],
    coarse_lulc: np.ndarray,
    limits: dict,
    config: dict | None = None,
) -> np.ndarray:
    """Compute the weighted empirical resistance comparator on the same grid."""
    config = DEFAULT_CONFIG if config is None else config
    empirical = config["resistance"]["empirical_benchmark"]
    lulc_scores = {
        int(key): float(value) for key, value in empirical["lulc_resistance"].items()
    }
    lulc_resistance = np.full(coarse_lulc.shape, 50.0, dtype=np.float32)
    for code, score in lulc_scores.items():
        lulc_resistance[coarse_lulc == code] = score
    slope_n = normalize(coarse_raw["slope"], limits["slope"])
    pop_n = normalize(coarse_raw["population"], limits["population"], log1p=True)
    gdp_n = normalize(coarse_raw["gdp"], limits["gdp"], log1p=True)
    road_barrier = np.exp(
        -np.maximum(coarse_raw["distance_road"], 0) / float(empirical["road_decay_m"])
    )
    rail_barrier = np.exp(
        -np.maximum(coarse_raw["distance_rail"], 0) / float(empirical["rail_decay_m"])
    )
    weights = empirical["weights"]
    empirical_resistance = (
        float(weights["lulc"]) * lulc_resistance
        + 100.0 * float(weights["slope"]) * slope_n
        + 100.0 * float(weights["population"]) * pop_n
        + 100.0 * float(weights["gdp"]) * gdp_n
        + 100.0 * float(weights["road"]) * road_barrier
        + 100.0 * float(weights["rail"]) * rail_barrier
    )
    empirical_resistance = np.clip(empirical_resistance, 1, 100)
    return empirical_resistance
