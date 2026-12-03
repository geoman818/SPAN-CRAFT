"""Run the core methods on generated inputs with known outcomes."""

from copy import deepcopy

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from rasterio.transform import from_origin
from shapely.geometry import LineString

from .cascade import (
    SERVICE_ORDER,
    design_loads,
    make_evaluators,
    mapping_frame,
    point_disturbance_curves,
    service_cascade,
)
from .circuit import least_cost_path, solve_circuit
from .flow import decompose_paths, edge, solve_layer, synthetic_ablation
from .mismatch import classify_objects
from .rerouting import FoodServiceModel
from .resistance import (
    DEFAULT_CONFIG,
    empirical_benchmark,
    fit_resistance,
    predict_arrays,
)
from .validation import STAGES, compare_configurations


def check_service_flow():
    nodes = pd.DataFrame(
        [
            {"node_id": "S", "role": "supply", "capacity": 10.0},
            {"node_id": "D", "role": "demand", "capacity": 8.0},
        ]
    )
    edges = pd.DataFrame(
        [
            edge("short", "S", "D", 1.0, 12.0, "carrier", 1),
            edge("long", "S", "D", 2.0, 12.0, "carrier", 2),
        ]
    )
    solved, accounts, totals = solve_layer("food", nodes, edges)
    paths = decompose_paths(solved, accounts)
    assert np.isclose(totals["actual_delivery"], 8.0)
    assert np.isclose(solved.loc[0, "flow"], 8.0)
    assert np.isclose(solved.loc[1, "flow"], 0.0)
    assert np.isclose(paths.flow.sum(), 8.0)
    small_nodes = nodes.assign(capacity=nodes["capacity"] / 100)
    small_edges = edges.assign(capacity=edges["capacity"] / 100)
    _, _, small_totals = solve_layer("food", small_nodes, small_edges)
    assert np.isclose(small_totals["demand_satisfaction_rate"], 1.0)
    assert np.isclose(small_totals["supply_utilization_rate"], 0.8)
    assert np.isclose(
        FoodServiceModel(small_nodes, small_edges).solve().satisfaction_rate, 1.0
    )
    ablation = synthetic_ablation()
    assert ablation.loc[ablation.method.eq("SPAN_CRAFT"), "delivery_truth_pass"].all()
    fixed = ablation.loc[ablation.method.eq("fixed_delivery_minimum_cost")].set_index(
        "case"
    )
    two_stage = (
        ablation.loc[ablation.method.eq("SPAN_CRAFT")]
        .set_index("case")
        .loc[fixed.index]
    )
    assert fixed["delivery_truth_pass"].all()
    assert np.allclose(fixed["model_cost"], two_stage["model_cost"])
    assert np.isclose(fixed.at["capacity_bottleneck", "estimated_delivery"], 4.0)
    assert np.isclose(fixed.at["parallel_cost", "model_cost"], 10.0)
    rivalry = ablation.loc[ablation.case.eq("rival_demand")].set_index("method")
    assert np.isclose(rivalry.at["SPAN_CRAFT", "estimated_delivery"], 10.0)
    assert np.isclose(rivalry.at["SPAN_no_rivalry", "estimated_delivery"], 16.0)

    model = FoodServiceModel(nodes, edges)
    baseline = model.solve()
    _, load = design_loads(model, baseline, repetitions=8, seed=12)
    q_zero = service_cascade(model, baseline, load, 0.2, set())
    assert q_zero["delivery_retention"] == 1.0
    result = service_cascade(model, baseline, np.array([8.0, 2.0]), 0.2, {"1"})
    assert result["converged"] and result["failed_secondary"] == {"2"}
    assert np.isclose(result["initial_delivery_loss"], 0.0)
    assert np.isclose(result["actual_delivery"], 0.0)

    ecological_nodes = pd.DataFrame(
        {
            "source_id": ["10", "20"],
            "area_km2": [1.0, 1.0],
            "BP_weight": [0.8, 0.7],
            "F_source": [0.7, 0.8],
        }
    )
    ecological_edges = pd.DataFrame(
        {
            "network_edge_id": ["eco"],
            "from_id": ["10"],
            "to_id": ["20"],
            "path_cost_resistance_km": [1.0],
            "length_km": [1.0],
        }
    )
    evaluators = make_evaluators(ecological_nodes, ecological_edges)
    curves, services = point_disturbance_curves(
        evaluators,
        {service: model for service in SERVICE_ORDER},
        {"pinchpoint": ["eco"]},
        ["eco"],
        {service: {"eco": {"1"}} for service in SERVICE_ORDER},
        fractions=(0.0, 1.0),
        design_repetitions=2,
        random_repetitions=2,
    )
    assert len(curves) == 5 and len(services) == 20
    assert curves.loc[curves.q.eq(0), "structure_delivery_joint"].eq(1.0).all()
    print("Flow allocation, OD decomposition and overload reallocation passed.")


def check_resistance_and_circuit():
    config = deepcopy(DEFAULT_CONFIG)
    config["resistance"]["samples_per_class"] = 400
    config["resistance"]["spatial_cv_block_m"] = 2000.0
    config["resistance"]["xgboost"].update(n_estimators=35, n_jobs=1)
    rows = np.indices((80, 100))[0]
    natural = rows % 20 < 10
    lulc = np.where(natural, 2, 8)
    rng = np.random.default_rng(14)
    raw = {name: rng.random(lulc.shape) for name in config["resistance"]["features"]}
    raw["ndvi"] = np.where(natural, 0.85, 0.15) + raw["ndvi"] * 0.05
    model, features, limits, metrics = fit_resistance(
        raw, lulc, from_origin(0, 8000, 100, 100), config
    )
    probability, resistance = predict_arrays(model, features, raw, limits)
    assert len(metrics) == 5 and metrics.auc.min() > 0.95
    assert np.allclose(resistance, 1.0 + 99.0 * (1.0 - probability))
    assert resistance[natural].mean() < resistance[~natural].mean()
    empirical = empirical_benchmark(raw, lulc, limits)
    assert empirical.shape == lulc.shape
    assert ((empirical >= 1) & (empirical <= 100)).all()

    grid = np.ones((5, 5), dtype=float)
    valid = np.ones_like(grid, dtype=bool)
    start = np.zeros_like(valid)
    end = np.zeros_like(valid)
    start[2, 0] = end[2, 4] = True
    route, cost = least_cost_path(grid, valid, (2, 0), (2, 4), 100)
    assert len(route) == 5 and np.isclose(cost, 0.4)
    current, diagnostics = solve_circuit(grid, valid, start, end, 1e-9, 200)
    assert np.isfinite(current).all() and current.max() > 0
    assert diagnostics["current_conservation_relative_error"] < 1e-6
    print(
        "Spatial validation, resistance transformation, MCR and circuit solve passed."
    )


def check_mapping_and_resilience():
    corridors = gpd.GeoDataFrame(
        {"network_edge_id": ["eco"]},
        geometry=[LineString([(0, 0), (100, 0)])],
        crs="EPSG:4542",
    )
    carriers = {}
    for service in SERVICE_ORDER:
        field = {
            "water": "reach_id",
            "soil": "reach_id",
            "food": "road_edge_id",
            "carbon": "edge_id",
        }[service]
        carriers[service] = gpd.GeoDataFrame(
            {field: [1, 2], "throughput": [5.0, 1.0]},
            geometry=[
                LineString([(0, 20), (100, 20)]),
                LineString([(0, 700), (100, 700)]),
            ],
            crs=corridors.crs,
        )
    mapping, _, _ = mapping_frame(corridors, carriers)
    assert all(mapping[service] == {"eco": {"1"}} for service in SERVICE_ORDER)

    scores = pd.DataFrame(
        {"id": [1, 2, 3, 4, 5], "A_weight": [5, 4, 3, 2, 1], "F": [0, 0, 5, 5, 0]}
    )
    classified = classify_objects(scores, "id", "F")
    assert classified.loc[classified.high_F, "id"].tolist() == [3]

    source_scores = pd.DataFrame(
        {"source_id": [1, 2, 3], "F_source": [1, 2, 1], "A_weight": [2, 2, 1]}
    )
    base = nx.Graph()
    for node in (1, 2, 3):
        base.add_node(node, area=1.0, F=1.0)
    base.add_edge(1, 2, resistance=1.0)
    base.add_edge(2, 3, resistance=1.0)
    unsplit = pd.DataFrame({"from_id": [1, 2], "to_id": [2, 3], "edge_id": ["a", "b"]})
    mesh = base.copy()
    mesh.remove_edge(1, 2)
    mesh.add_node(4, area=0.0, F=0.0)
    mesh.add_edge(1, 4, resistance=0.5)
    mesh.add_edge(4, 2, resistance=0.5)
    split = pd.DataFrame(
        {
            "from_id": [1, 4, 2],
            "to_id": [4, 2, 3],
            "edge_id": ["a1", "a2", "b"],
            "parent_edge": ["a", "a", None],
        }
    )
    configurations = {stage: (base, unsplit) for stage in STAGES}
    configurations["C2"] = (mesh, split)
    curves, auc = compare_configurations(
        configurations, source_scores, decay=2, matched_budget=2, repetitions=2
    )
    assert len(auc) > 0
    assert np.allclose(curves.loc[curves.percent.eq(0), "RJ"], 1.0)
    assert curves.loc[curves.percent.eq(100), "segments_left"].eq(0).all()
    print(
        "Carrier mapping, positive-F classification and parent-corridor removal passed."
    )


def main():
    check_service_flow()
    check_resistance_and_circuit()
    check_mapping_and_resilience()


if __name__ == "__main__":
    main()
