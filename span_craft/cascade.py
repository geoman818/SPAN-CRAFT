"""Corridor-to-carrier mapping and iterative service reallocation with overloads."""

from __future__ import annotations

import math
from typing import Iterable, Mapping

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from .rerouting import FlowResult

SERVICE_SEED_OFFSETS = {"water": 101, "soil": 211, "food": 307, "carbon": 401}


def sample_capacity_factors(
    baseline: FlowResult,
    rng: np.random.Generator,
) -> tuple[dict[str, float], dict[str, float]]:
    source_ids = np.asarray(baseline.source_ids, dtype=str)
    injected = np.asarray(baseline.source_injected, dtype=float)
    demand_ids = np.asarray(baseline.demand_ids, dtype=str)
    active_sources = source_ids[injected > 1e-9]
    if active_sources.size == 0:
        active_sources = source_ids
    source_values = rng.uniform(0.9, 1.1, size=len(active_sources))
    demand_values = rng.uniform(0.9, 1.1, size=len(demand_ids))
    return (
        {str(key): float(value) for key, value in zip(active_sources, source_values)},
        {str(key): float(value) for key, value in zip(demand_ids, demand_values)},
    )


def solve_with_factors(
    model: object,
    source_factors: dict[str, float] | None = None,
    demand_factors: dict[str, float] | None = None,
    failed: Iterable[str] = (),
) -> FlowResult:
    return model.solve(
        source_factor_overrides=source_factors or {},
        demand_factor_overrides=demand_factors or {},
        failed_edges=list(map(str, failed)),
    )


def design_loads(
    model: object,
    baseline: FlowResult,
    repetitions: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    keys = np.asarray(model.edge_keys, dtype=str)
    samples = np.zeros((repetitions + 1, len(keys)), dtype=np.float32)
    samples[0] = np.asarray(baseline.edge_flow, dtype=np.float32)
    for index in range(repetitions):
        source, demand = sample_capacity_factors(baseline, rng)
        result = solve_with_factors(model, source, demand)
        samples[index + 1] = np.asarray(result.edge_flow, dtype=np.float32)
    # Include the nominal state so q=0 is always stable.  A P5 standby value is
    # retained for carriers that can become active after rerouting.
    positive = samples[samples > 1e-10]
    standby_p5 = float(np.percentile(positive, 5)) if positive.size else 1.0
    raw_load = np.percentile(samples, 95, axis=0)
    raw_load = np.maximum(raw_load, np.asarray(baseline.edge_flow, dtype=float))
    unused_mask = raw_load <= 1e-10
    load = np.where(~unused_mask, raw_load, max(standby_p5, 1e-9))
    return keys, load


SERVICE_ORDER = ("water", "soil", "food", "carbon")


SERVICE_CN = {
    "water": "产水",
    "soil": "土壤保持",
    "food": "粮食",
    "carbon": "碳容量代理",
}


SERVICE_ID_FIELD = {
    "water": "reach_id",
    "soil": "reach_id",
    "food": "road_edge_id",
    "carbon": "edge_id",
}


Q_VALUES = np.round(np.arange(0.0, 1.0001, 0.05), 2)


ALPHA_VALUES = (0.05, 0.10, 0.20, 0.30, 0.50, 1.00)


SEED = 20260806


def unique_point_edges(
    frame: gpd.GeoDataFrame, score: str, point_type: str
) -> pd.DataFrame:
    required = ["network_edge_id", score, "rank", "is_main", "geometry"]
    result = frame[required].copy()
    result["network_edge_id"] = result["network_edge_id"].astype(str)
    result = result[
        result["network_edge_id"].notna() & (result["network_edge_id"] != "nan")
    ]
    result[score] = pd.to_numeric(result[score], errors="coerce").fillna(0.0)
    result = result.sort_values(
        [score, "rank"], ascending=[False, True]
    ).drop_duplicates("network_edge_id")
    result.insert(0, "point_type", point_type)
    result["point_rank"] = np.arange(1, len(result) + 1)
    return result


def mapping_frame(
    edges: gpd.GeoDataFrame,
    carriers: dict[str, gpd.GeoDataFrame],
    maximum_distance_m: float = 500.0,
) -> tuple[dict[str, dict[str, set[str]]], pd.DataFrame, dict[str, gpd.GeoDataFrame]]:
    mapping: dict[str, dict[str, set[str]]] = {s: {} for s in SERVICE_ORDER}
    rows: list[dict] = []
    mapped_frames: dict[str, gpd.GeoDataFrame] = {}
    for service in SERVICE_ORDER:
        key = SERVICE_ID_FIELD[service]
        flow = carriers[service].to_crs(edges.crs)
        flow[key] = flow[key].astype(str)
        nearest = gpd.sjoin_nearest(
            flow[[key, "throughput", "geometry"]],
            edges[["network_edge_id", "geometry"]],
            how="inner",
            max_distance=maximum_distance_m,
            distance_col="distance_to_ecological_corridor_m",
        )
        nearest[key] = nearest[key].astype(str)
        nearest["network_edge_id"] = nearest["network_edge_id"].astype(str)
        nearest = (
            nearest.sort_values([key, "distance_to_ecological_corridor_m"])
            .drop_duplicates(key)
            .reset_index(drop=True)
        )
        for eco_id, group in nearest.groupby("network_edge_id"):
            mapping[service][str(eco_id)] = set(group[key].astype(str))
        nearest.insert(0, "service", service)
        nearest["service_edge_id"] = nearest[key].astype(str)
        mapped_frames[service] = nearest
        total_flow = float(
            pd.to_numeric(flow["throughput"], errors="coerce").fillna(0.0).sum()
        )
        mapped_flow = float(
            pd.to_numeric(nearest["throughput"], errors="coerce").fillna(0.0).sum()
        )
        rows.append(
            {
                "service": service,
                "service_cn": SERVICE_CN[service],
                "maximum_distance_m": maximum_distance_m,
                "positive_flow_edge_count": int(len(flow)),
                "coupled_within_distance_count": int(nearest[key].nunique()),
                "coupled_ecological_corridor_count": int(
                    nearest["network_edge_id"].nunique()
                ),
                "coupled_edge_share": float(nearest[key].nunique() / max(len(flow), 1)),
                "coupled_throughput": mapped_flow,
                "total_positive_throughput": total_flow,
                "coupled_throughput_share": float(mapped_flow / max(total_flow, 1e-12)),
            }
        )
    return mapping, pd.DataFrame(rows), mapped_frames


def selected(order: list[str], q: float) -> set[str]:
    if q <= 0 or not order:
        return set()
    count = min(len(order), max(1, math.ceil(q * len(order))))
    return set(order[:count])


def matched_random(direct, ecological_inventory, carrier_inventory, mapping, rng):
    """Match the number of removals in the ecological graph and in each service."""
    ecological = set(
        map(str, rng.choice(ecological_inventory, size=len(direct), replace=False))
    )
    carriers = {}
    for service in SERVICE_ORDER:
        failures = {
            edge
            for corridor in direct
            for edge in mapping[service].get(corridor, set())
        }
        inventory = carrier_inventory[service]
        count = min(len(inventory), len(failures))
        carriers[service] = set(
            map(str, rng.choice(inventory, size=count, replace=False))
        )
    return ecological, carriers


def service_cascade(
    model,
    baseline,
    design_load: np.ndarray,
    alpha: float,
    failed: set[str],
    capacity_scale: dict[str, float] | None = None,
    max_cascade_iterations: int = 1000,
):
    keys = np.asarray(model.edge_keys, dtype=str)
    index = {str(k): i for i, k in enumerate(keys)}
    capacity = np.asarray(design_load, dtype=float) * (1.0 + float(alpha))
    for key, factor in (capacity_scale or {}).items():
        if str(key) in index:
            capacity[index[str(key)]] *= float(factor)
    current_failed = set(map(str, failed)) & set(keys)
    if not current_failed and not capacity_scale:
        return {
            "actual_delivery": float(baseline.actual_delivery),
            "delivery_retention": 1.0,
            "satisfaction_rate": float(baseline.satisfaction_rate),
            "bottom10_satisfaction": float(baseline.bottom_decile_satisfaction),
            "initial_failed_service_edges": 0,
            "secondary_failed_service_edges": 0,
            "total_failed_service_edges": 0,
            "cascade_depth": 0,
            "converged": True,
            "termination_reason": "no_initial_failure_or_capacity_change",
            "initial_delivery_loss": 0.0,
            "total_delivery_loss": 0.0,
            "cascade_amplification": 0.0,
            "unmet_demand": float(baseline.total_demand - baseline.actual_delivery),
            "result": baseline,
            "failed_final": set(),
            "failed_secondary": set(),
        }
    initial_result = solve_with_factors(model, {}, {}, current_failed)
    result = initial_result
    depth = 0
    converged = False
    while depth < max_cascade_iterations:
        flow = np.asarray(result.edge_flow, dtype=float)
        overloaded = (
            set(map(str, keys[np.flatnonzero(flow > capacity * (1.0 + 1e-10))]))
            - current_failed
        )
        if not overloaded:
            converged = True
            break
        current_failed.update(overloaded)
        depth += 1
        result = solve_with_factors(model, {}, {}, current_failed)
    secondary = current_failed - (set(map(str, failed)) & set(keys))
    direct_loss = max(
        float(baseline.actual_delivery) - float(initial_result.actual_delivery), 0.0
    )
    total_loss = max(
        float(baseline.actual_delivery) - float(result.actual_delivery), 0.0
    )
    return {
        "actual_delivery": float(result.actual_delivery),
        "delivery_retention": float(
            result.actual_delivery / max(float(baseline.actual_delivery), 1e-12)
        ),
        "satisfaction_rate": float(result.satisfaction_rate),
        "bottom10_satisfaction": float(result.bottom_decile_satisfaction),
        "initial_failed_service_edges": int(len(set(map(str, failed)) & set(keys))),
        "secondary_failed_service_edges": int(len(secondary)),
        "total_failed_service_edges": int(len(current_failed)),
        "cascade_depth": int(depth),
        "converged": bool(converged),
        "termination_reason": "no_new_overload"
        if converged
        else "iteration_limit_reached",
        "initial_delivery_loss": direct_loss,
        "total_delivery_loss": total_loss,
        "cascade_amplification": float(total_loss / max(direct_loss, 1e-12)),
        "unmet_demand": float(result.total_demand - result.actual_delivery),
        "result": result,
        "failed_final": current_failed,
        "failed_secondary": secondary,
    }


def service_metrics(
    models,
    baseline,
    loads,
    mapping,
    eco_ids: set[str],
    alpha: float,
    barrier_mode: str = "remove",
    direct_failed_by_service: dict[str, set[str]] | None = None,
):
    rows = []
    final_sets: dict[str, set[str]] = {}
    for service in SERVICE_ORDER:
        failed = set()
        scale = None
        if barrier_mode == "remove":
            failed = (direct_failed_by_service or {}).get(
                service,
                {x for eco in eco_ids for x in mapping[service].get(str(eco), set())},
            )
        elif barrier_mode.startswith("capacity_"):
            factor = float(barrier_mode.split("_")[1])
            affected = {
                x for eco in eco_ids for x in mapping[service].get(str(eco), set())
            }
            scale = {x: factor for x in affected}
        result = service_cascade(
            models[service], baseline[service], loads[service], alpha, failed, scale
        )
        final_sets[service] = set(result["failed_final"])
        row = {
            k: v
            for k, v in result.items()
            if k not in {"result", "failed_final", "failed_secondary"}
        }
        row["bottom10_retention"] = float(
            row["bottom10_satisfaction"]
            / max(float(baseline[service].bottom_decile_satisfaction), 1e-12)
        )
        capacity_degraded_count = len(scale or {})
        if row["initial_failed_service_edges"] == 0 and capacity_degraded_count == 0:
            effect_class = "no_spatial_coupling"
        elif (
            row["secondary_failed_service_edges"] > 0
            and row["total_delivery_loss"] > 1e-9
        ):
            effect_class = "secondary_failure_with_delivery_loss"
        elif row["secondary_failed_service_edges"] > 0:
            effect_class = "secondary_failure_without_delivery_loss"
        elif row["total_delivery_loss"] > 1e-9:
            effect_class = "direct_delivery_loss_without_secondary_failure"
        else:
            effect_class = "coupled_but_reroutable"
        row.update(
            {
                "service": service,
                "service_cn": SERVICE_CN[service],
                "barrier_mode": barrier_mode,
                "alpha": alpha,
                "ecological_failed_corridor_count": len(eco_ids),
                "capacity_degraded_service_edges": capacity_degraded_count,
            }
        )
        row["effect_class"] = effect_class
        rows.append(row)
    frame = pd.DataFrame(rows)
    summary = {
        "mean_delivery_retention": float(frame.delivery_retention.mean()),
        "weakest_service_delivery_retention": float(frame.delivery_retention.min()),
        "mean_bottom10_satisfaction": float(frame.bottom10_satisfaction.mean()),
        "weakest_service_bottom10_satisfaction": float(
            frame.bottom10_satisfaction.min()
        ),
        "mean_bottom10_retention": float(frame.bottom10_retention.mean()),
        "weakest_service_bottom10_retention": float(frame.bottom10_retention.min()),
        "mean_cascade_depth": float(frame.cascade_depth.mean()),
        "mean_secondary_failed_service_edges": float(
            frame.secondary_failed_service_edges.mean()
        ),
        "total_service_initial_failed_edges": int(
            frame.initial_failed_service_edges.sum()
        ),
        "total_service_secondary_failed_edges": int(
            frame.secondary_failed_service_edges.sum()
        ),
    }
    return frame, summary, final_sets


class EcologicalGraphEvaluator:
    def __init__(
        self,
        nodes: pd.DataFrame,
        edges: pd.DataFrame,
    ) -> None:
        self.nodes = nodes.reset_index(drop=True).copy()
        self.edges = edges.reset_index(drop=True).copy()
        self.node_ids = self.nodes.source_id.astype(str).to_numpy()
        self.node_index = {
            node_id: index for index, node_id in enumerate(self.node_ids)
        }
        self.edge_ids = self.edges.network_edge_id.astype(str).to_numpy()
        self.edge_index = {
            edge_id: index for index, edge_id in enumerate(self.edge_ids)
        }
        self.edge_from = (
            self.edges.from_id.astype(str).map(self.node_index).to_numpy(int)
        )
        self.edge_to = self.edges.to_id.astype(str).map(self.node_index).to_numpy(int)
        self.edge_cost = (
            pd.to_numeric(self.edges.path_cost_resistance_km, errors="coerce")
            .fillna(self.edges.length_km)
            .to_numpy(float)
        )
        self.edge_cost = np.maximum(self.edge_cost, 1e-6)
        self.area = (
            pd.to_numeric(self.nodes.area_km2, errors="coerce")
            .fillna(0.0)
            .to_numpy(float)
        )
        self.functional_mass = (
            pd.to_numeric(self.nodes.functional_mass, errors="coerce")
            .fillna(0.0)
            .to_numpy(float)
        )
        baseline_distance, baseline_labels = self._distance_and_components(
            np.ones(len(self.node_ids), dtype=bool),
            np.zeros(len(self.edge_ids), dtype=bool),
            np.ones(len(self.edge_ids), dtype=float),
        )
        upper = np.triu_indices(len(self.node_ids), k=1)
        finite = np.isfinite(baseline_distance[upper])
        self.decay_distance = float(np.median(baseline_distance[upper][finite]))
        self.baseline_total_area = float(self.area.sum())
        self.baseline_total_functional_mass = float(self.functional_mass.sum())
        self.baseline = self._metrics_from_state(
            node_factors=np.ones(len(self.node_ids), dtype=float),
            removed_edges=np.zeros(len(self.edge_ids), dtype=bool),
            edge_cost_factors=np.ones(len(self.edge_ids), dtype=float),
            precomputed_distance=baseline_distance,
            precomputed_labels=baseline_labels,
        )

    def _distance_and_components(
        self,
        active_nodes: np.ndarray,
        removed_edges: np.ndarray,
        edge_cost_factors: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        valid_edges = (
            ~removed_edges & active_nodes[self.edge_from] & active_nodes[self.edge_to]
        )
        from_index = self.edge_from[valid_edges]
        to_index = self.edge_to[valid_edges]
        weights = self.edge_cost[valid_edges] * edge_cost_factors[valid_edges]
        row = np.concatenate([from_index, to_index])
        col = np.concatenate([to_index, from_index])
        data = np.concatenate([weights, weights])
        graph = coo_matrix(
            (data, (row, col)),
            shape=(len(self.node_ids), len(self.node_ids)),
        ).tocsr()
        distance = dijkstra(graph, directed=False)
        inactive = ~active_nodes
        distance[inactive, :] = np.inf
        distance[:, inactive] = np.inf
        distance[np.diag_indices_from(distance)] = np.where(active_nodes, 0.0, np.inf)
        binary = graph.copy()
        binary.data = np.ones_like(binary.data)
        _, labels = connected_components(binary, directed=False)
        labels[inactive] = -1
        return distance, labels

    def _weighted_pc(
        self,
        distance: np.ndarray,
        mass: np.ndarray,
        denominator: float,
    ) -> float:
        finite = np.isfinite(distance)
        probability = np.zeros_like(distance, dtype=float)
        probability[finite] = np.exp(
            -distance[finite] / max(self.decay_distance, 1e-12)
        )
        weights = np.outer(mass, mass)
        return float(
            np.sum(weights * probability) / max(denominator * denominator, 1e-12)
        )

    @staticmethod
    def _weighted_efficiency(
        distance: np.ndarray,
        mass: np.ndarray,
    ) -> float:
        weights = np.outer(mass, mass)
        off_diagonal = ~np.eye(len(mass), dtype=bool)
        mask = np.isfinite(distance) & (distance > 0)
        numerator = float(np.sum(weights[mask] / distance[mask]))
        denominator = float(np.sum(weights[off_diagonal]))
        return numerator / max(denominator, 1e-12)

    def _metrics_from_state(
        self,
        *,
        node_factors: np.ndarray,
        removed_edges: np.ndarray,
        edge_cost_factors: np.ndarray,
        precomputed_distance: np.ndarray | None = None,
        precomputed_labels: np.ndarray | None = None,
    ) -> dict[str, float]:
        active_nodes = node_factors > 1e-12
        if precomputed_distance is None or precomputed_labels is None:
            distance, labels = self._distance_and_components(
                active_nodes,
                removed_edges,
                edge_cost_factors,
            )
        else:
            distance, labels = precomputed_distance, precomputed_labels
        area = self.area * node_factors
        functional_mass = self.functional_mass * node_factors
        pc = self._weighted_pc(distance, area, self.baseline_total_area)
        fpc = self._weighted_pc(
            distance,
            functional_mass,
            self.baseline_total_functional_mass,
        )
        efficiency = self._weighted_efficiency(distance, area)
        functional_efficiency = self._weighted_efficiency(distance, functional_mass)
        component_areas = [
            float(area[labels == label].sum())
            for label in np.unique(labels)
            if label >= 0
        ]
        component_functional_mass = [
            float(functional_mass[labels == label].sum())
            for label in np.unique(labels)
            if label >= 0
        ]
        valid_edges = (
            ~removed_edges & active_nodes[self.edge_from] & active_nodes[self.edge_to]
        )
        component_count = len([label for label in np.unique(labels) if label >= 0])
        cycle_rank = max(
            int(valid_edges.sum()) - int(active_nodes.sum()) + component_count,
            0,
        )
        return {
            "PC": pc,
            "functional_PC": fpc,
            "weighted_global_efficiency": efficiency,
            "functional_global_efficiency": functional_efficiency,
            "largest_component_area_share": (
                max(component_areas, default=0.0) / max(self.baseline_total_area, 1e-12)
            ),
            "largest_component_functional_share": (
                max(component_functional_mass, default=0.0)
                / max(self.baseline_total_functional_mass, 1e-12)
            ),
            "active_node_count": int(active_nodes.sum()),
            "active_edge_count": int(valid_edges.sum()),
            "connected_component_count": component_count,
            "cycle_rank": cycle_rank,
        }

    def evaluate(
        self,
        *,
        node_factor_by_id: Mapping[str, float] | None = None,
        removed_edge_ids: Iterable[str] | None = None,
        edge_cost_factor_by_id: Mapping[str, float] | None = None,
        cap_retention: bool = True,
    ) -> dict[str, float]:
        node_factors = np.ones(len(self.node_ids), dtype=float)
        for node_id, factor in (node_factor_by_id or {}).items():
            index = self.node_index.get(str(node_id))
            if index is not None:
                node_factors[index] = float(np.clip(factor, 0.0, 1.0))
        removed_edges = np.zeros(len(self.edge_ids), dtype=bool)
        for edge_id in removed_edge_ids or []:
            index = self.edge_index.get(str(edge_id))
            if index is not None:
                removed_edges[index] = True
        edge_cost_factors = np.ones(len(self.edge_ids), dtype=float)
        for edge_id, factor in (edge_cost_factor_by_id or {}).items():
            index = self.edge_index.get(str(edge_id))
            if index is not None:
                edge_cost_factors[index] = max(float(factor), 0.1)
        raw = self._metrics_from_state(
            node_factors=node_factors,
            removed_edges=removed_edges,
            edge_cost_factors=edge_cost_factors,
        )
        ratios = {
            "PC_retention": raw["PC"] / max(self.baseline["PC"], 1e-12),
            "efficiency_retention": raw["weighted_global_efficiency"]
            / max(self.baseline["weighted_global_efficiency"], 1e-12),
            "functional_PC_retention": raw["functional_PC"]
            / max(self.baseline["functional_PC"], 1e-12),
            "functional_efficiency_retention": raw["functional_global_efficiency"]
            / max(self.baseline["functional_global_efficiency"], 1e-12),
            "cycle_retention": raw["cycle_rank"]
            / max(self.baseline["cycle_rank"], 1e-12),
            "largest_component_area_retention": raw["largest_component_area_share"]
            / max(self.baseline["largest_component_area_share"], 1e-12),
            "largest_component_functional_retention": raw[
                "largest_component_functional_share"
            ]
            / max(self.baseline["largest_component_functional_share"], 1e-12),
        }
        for key, value in ratios.items():
            raw[key] = min(value, 1.0) if cap_retention else value
        raw["structural_resilience"] = (
            max(raw["PC_retention"], 0.0)
            * max(raw["efficiency_retention"], 0.0)
            * max(raw["largest_component_area_retention"], 0.0)
        ) ** (1.0 / 3.0)
        return raw


def geometric(values: list[float]) -> float:
    clean = np.maximum(np.asarray(values, dtype=float), 0.0)
    return float(np.prod(clean) ** (1.0 / len(clean))) if len(clean) else 0.0


def representation_resilience(result: dict[str, float]) -> float:
    return geometric(
        [
            result["functional_PC_retention"],
            result["functional_efficiency_retention"],
            result["largest_component_functional_retention"],
        ]
    )


def make_evaluators(nodes: pd.DataFrame, edges: pd.DataFrame):
    evaluators = {}
    for label in ("A", "BP", "F"):
        current = nodes.copy()
        if label == "A":
            current["functional_mass"] = pd.to_numeric(
                current.area_km2, errors="coerce"
            ).fillna(0.0)
        else:
            current["functional_mass"] = pd.to_numeric(
                current.area_km2, errors="coerce"
            ).fillna(0.0) * pd.to_numeric(
                current["F_source" if label == "F" else "BP_weight"], errors="coerce"
            ).fillna(0.0)
        evaluators[label] = EcologicalGraphEvaluator(current, edges)
    return evaluators


def evaluate(
    evaluators, removed_nodes: set[str], removed_edges: set[str]
) -> dict[str, float]:
    factors = {str(key): 0.0 for key in removed_nodes}
    output = {}
    for label, evaluator in evaluators.items():
        result = evaluator.evaluate(
            node_factor_by_id=factors, removed_edge_ids=removed_edges
        )
        output[f"{label}_resilience"] = representation_resilience(result)
        if label == "A":
            output["structural_resilience"] = float(result["structural_resilience"])
    output["structure_delivery_joint"] = math.sqrt(
        max(output["structural_resilience"], 0.0) * max(output["F_resilience"], 0.0)
    )
    output["potential_delivery_joint"] = math.sqrt(
        max(output["BP_resilience"], 0.0) * max(output["F_resilience"], 0.0)
    )
    return output


def point_disturbance_curves(
    evaluators,
    models,
    orders,
    ecological_inventory,
    mapping,
    *,
    fractions=Q_VALUES,
    alpha=0.20,
    design_repetitions=100,
    random_repetitions=200,
    seed=SEED,
):
    """Evaluate fixed pinch and barrier orders and matched random removals."""
    baseline = {service: models[service].solve() for service in SERVICE_ORDER}
    loads = {
        service: design_loads(
            models[service],
            baseline[service],
            design_repetitions,
            seed + SERVICE_SEED_OFFSETS[service],
        )[1]
        for service in SERVICE_ORDER
    }
    carrier_inventory = {
        service: np.asarray(
            sorted({key for keys in mapping[service].values() for key in keys}),
            dtype=str,
        )
        for service in SERVICE_ORDER
    }
    rng = np.random.default_rng(seed)
    structural_rows = []
    service_frames = []

    def record(kind, strategy, q, replicate, ecological, direct=None):
        structure = evaluate(evaluators, set(), ecological)
        services, summary, _ = service_metrics(
            models,
            baseline,
            loads,
            mapping,
            ecological,
            alpha,
            direct_failed_by_service=direct,
        )
        scenario = {
            "point_type": kind,
            "strategy": strategy,
            "q": float(q),
            "replicate": replicate,
        }
        structural_rows.append({**scenario, **structure, **summary})
        service_frames.append(services.assign(**scenario))

    for kind, order in orders.items():
        for q in fractions:
            observed = selected(order, float(q))
            record(kind, "observed_rank", q, 0, observed)
            for replicate in range(1 if q == 0 else random_repetitions):
                ecological, direct = matched_random(
                    observed,
                    ecological_inventory,
                    carrier_inventory,
                    mapping,
                    rng,
                )
                record(kind, "matched_random", q, replicate, ecological, direct)
    return pd.DataFrame(structural_rows), pd.concat(service_frames, ignore_index=True)
