"""Four service-layer formulations and the two-stage SPAN-CRAFT linear program."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix


def edge(
    edge_id: str,
    from_id: str,
    to_id: str,
    cost: float,
    capacity: float,
    edge_type: str,
    carrier_id: int = 0,
    geometry_key: int = 0,
) -> dict:
    return {
        "edge_id": edge_id,
        "from_id": from_id,
        "to_id": to_id,
        "cost": float(cost),
        "capacity": float(max(capacity, 0.0)),
        "efficiency": 1.0,
        "edge_type": edge_type,
        "carrier_id": int(carrier_id),
        "geometry_key": int(geometry_key),
    }


def hydro_layer(
    service: str,
    functional: pd.DataFrame,
    reaches: pd.DataFrame,
    reach_edges: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    functional = functional.loc[functional["service"] == service].copy()
    total_supply = float(
        functional.loc[functional["role"] == "supply", "physical_capacity"].sum()
    )
    nodes = [
        {
            "node_id": f"R{int(reach_id):06d}",
            "node_type": "carrier",
            "role": "carrier",
            "capacity": 0.0,
            "raw_capacity": 0.0,
            "carrier_id": int(reach_id),
            "centroid_x": np.nan,
            "centroid_y": np.nan,
        }
        for reach_id in reaches["reach_id"]
    ]
    for row in functional.itertuples(index=False):
        nodes.append(
            {
                "node_id": row.functional_node_id,
                "node_type": "functional",
                "role": row.role,
                "capacity": float(row.physical_capacity),
                "raw_capacity": float(row.physical_capacity),
                "carrier_id": int(row.carrier_id),
                "centroid_x": float(row.centroid_x),
                "centroid_y": float(row.centroid_y),
            }
        )
    length_lookup = dict(
        zip(reaches["reach_id"].astype(int), reaches["length_km"].astype(float))
    )
    edges = []
    for row in reach_edges.itertuples(index=False):
        upstream = int(row.upstream_reach_id)
        downstream = int(row.downstream_reach_id)
        edges.append(
            edge(
                f"{service[0].upper()}_R_{upstream:06d}_{downstream:06d}",
                f"R{upstream:06d}",
                f"R{downstream:06d}",
                length_lookup.get(upstream, 0.0),
                total_supply,
                "carrier",
                upstream,
                upstream,
            )
        )
    for row in functional.itertuples(index=False):
        reach_id = int(row.carrier_id)
        cost = max(float(row.mean_distance_m), 0.0) / 1000.0
        if row.role == "supply":
            edges.append(
                edge(
                    f"{service[0].upper()}_AS_{reach_id:06d}",
                    row.functional_node_id,
                    f"R{reach_id:06d}",
                    cost,
                    row.physical_capacity,
                    "attachment",
                    reach_id,
                    0,
                )
            )
        else:
            edges.append(
                edge(
                    f"{service[0].upper()}_AD_{reach_id:06d}",
                    f"R{reach_id:06d}",
                    row.functional_node_id,
                    cost,
                    row.physical_capacity,
                    "attachment",
                    reach_id,
                    0,
                )
            )
    return pd.DataFrame(nodes), pd.DataFrame(edges)


def food_layer(
    functional: pd.DataFrame, roads: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    component_supply = (
        functional.loc[functional["role"] == "supply"]
        .groupby("component_id")["physical_capacity"]
        .sum()
        .to_dict()
    )
    road_node_ids = sorted(
        set(roads["from_road_node"].astype(int))
        | set(roads["to_road_node"].astype(int))
    )
    nodes = [
        {
            "node_id": f"RN{node_id:06d}",
            "node_type": "carrier",
            "role": "carrier",
            "capacity": 0.0,
            "raw_capacity": 0.0,
            "carrier_id": node_id,
            "centroid_x": np.nan,
            "centroid_y": np.nan,
        }
        for node_id in road_node_ids
    ]
    for row in functional.itertuples(index=False):
        nodes.append(
            {
                "node_id": row.functional_node_id,
                "node_type": "functional",
                "role": row.role,
                "capacity": float(row.physical_capacity),
                "raw_capacity": float(row.physical_capacity),
                "carrier_id": int(row.road_edge_id),
                "centroid_x": float(row.centroid_x),
                "centroid_y": float(row.centroid_y),
            }
        )
    edges = []
    for row in roads.itertuples(index=False):
        capacity = float(component_supply.get(int(row.component_id), 0.0))
        a = f"RN{int(row.from_road_node):06d}"
        b = f"RN{int(row.to_road_node):06d}"
        edges.extend(
            [
                edge(
                    f"F_R_{int(row.road_edge_id):06d}_A",
                    a,
                    b,
                    row.length_km,
                    capacity,
                    "carrier",
                    int(row.road_edge_id),
                    int(row.road_edge_id),
                ),
                edge(
                    f"F_R_{int(row.road_edge_id):06d}_B",
                    b,
                    a,
                    row.length_km,
                    capacity,
                    "carrier",
                    int(row.road_edge_id),
                    int(row.road_edge_id),
                ),
            ]
        )
    road_lookup = roads.set_index("road_edge_id")
    for row in functional.itertuples(index=False):
        road = road_lookup.loc[int(row.road_edge_id)]
        cost = float(row.access_distance_km) + float(road.length_km) / 2.0
        ends = [
            f"RN{int(road.from_road_node):06d}",
            f"RN{int(road.to_road_node):06d}",
        ]
        for suffix, end in zip(("A", "B"), ends):
            if row.role == "supply":
                edges.append(
                    edge(
                        f"F_AS_{int(row.road_edge_id):06d}_{suffix}",
                        row.functional_node_id,
                        end,
                        cost,
                        row.physical_capacity,
                        "attachment",
                        int(row.road_edge_id),
                        0,
                    )
                )
            else:
                edges.append(
                    edge(
                        f"F_AD_{int(row.road_edge_id):06d}_{suffix}",
                        end,
                        row.functional_node_id,
                        cost,
                        row.physical_capacity,
                        "attachment",
                        int(row.road_edge_id),
                        0,
                    )
                )
    return pd.DataFrame(nodes), pd.DataFrame(edges)


def carbon_layer(
    functional: pd.DataFrame, candidates: pd.DataFrame, decay_km: int = 50
) -> tuple[pd.DataFrame, pd.DataFrame]:
    nodes = []
    for row in functional.itertuples(index=False):
        nodes.append(
            {
                "node_id": row.functional_node_id,
                "node_type": "functional",
                "role": row.role,
                "capacity": float(row.physical_capacity),
                "raw_capacity": float(row.physical_capacity),
                "carrier_id": int(row.grid_id),
                "centroid_x": float(row.rep_x),
                "centroid_y": float(row.rep_y),
            }
        )
    edges = [
        edge(
            row.edge_id,
            row.from_id,
            row.to_id,
            getattr(row, f"cost_{decay_km}km"),
            row.capacity,
            "attribution",
            int(row.to_grid_id),
            sequence,
        )
        for sequence, row in enumerate(candidates.itertuples(index=False), start=1)
    ]
    edge_frame = pd.DataFrame(edges)
    edge_frame["distance_km"] = candidates["distance_km"].to_numpy(float)
    edge_frame["decay_weight"] = candidates[f"decay_weight_{decay_km}km"].to_numpy(
        float
    )
    return pd.DataFrame(nodes), edge_frame


def solve_layer(
    service: str, nodes: pd.DataFrame, edges: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    nodes = nodes.reset_index(drop=True)
    edges = edges.reset_index(drop=True)
    node_ids = nodes["node_id"].astype(str).tolist()
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    edge_count = len(edges)
    sources = nodes.index[nodes["role"] == "supply"].tolist()
    demands = nodes.index[nodes["role"] == "demand"].tolist()
    variable_count = edge_count + len(sources) + len(demands)
    rows = []
    columns = []
    data = []
    for edge_index, row in edges.iterrows():
        rows.extend((node_index[str(row.from_id)], node_index[str(row.to_id)]))
        columns.extend((edge_index, edge_index))
        data.extend((-1.0, 1.0))
    for offset, node_row in enumerate(sources):
        rows.append(node_index[str(nodes.loc[node_row, "node_id"])])
        columns.append(edge_count + offset)
        data.append(1.0)
    for offset, node_row in enumerate(demands):
        rows.append(node_index[str(nodes.loc[node_row, "node_id"])])
        columns.append(edge_count + len(sources) + offset)
        data.append(-1.0)
    conservation = coo_matrix(
        (data, (rows, columns)), shape=(len(nodes), variable_count)
    ).tocsr()
    balance = np.zeros(len(nodes))
    total_supply = float(nodes.loc[sources, "capacity"].sum())
    total_demand = float(nodes.loc[demands, "capacity"].sum())
    scale = max(total_supply, total_demand, 1.0) / 1_000_000.0
    upper = (
        np.concatenate(
            (
                edges["capacity"].to_numpy(float),
                nodes.loc[sources, "capacity"].to_numpy(float),
                nodes.loc[demands, "capacity"].to_numpy(float),
            )
        )
        / scale
    )
    bounds = np.column_stack((np.zeros(variable_count), upper))
    objective_stage1 = np.zeros(variable_count)
    objective_stage1[edge_count + len(sources) :] = -1.0
    stage1 = linprog(
        objective_stage1,
        A_eq=conservation,
        b_eq=balance,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    if not stage1.success:
        raise RuntimeError(f"{service} stage-1 failed: {stage1.message}")
    maximum_delivery_scaled = float(stage1.x[edge_count + len(sources) :].sum())
    lock = max(1e-8 * max(maximum_delivery_scaled, 1.0), 1e-7)
    delivery_lock_row = np.zeros(variable_count)
    delivery_lock_row[edge_count + len(sources) :] = -1.0
    objective_stage2 = np.zeros(variable_count)
    objective_stage2[:edge_count] = edges["cost"].to_numpy(float)
    stage2 = linprog(
        objective_stage2,
        A_ub=csr_matrix(delivery_lock_row.reshape(1, -1)),
        b_ub=np.array([-(maximum_delivery_scaled - lock)]),
        A_eq=conservation,
        b_eq=balance,
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    if not stage2.success:
        raise RuntimeError(f"{service} stage-2 failed: {stage2.message}")
    solution = stage2.x * scale
    flow = solution[:edge_count]
    injected = solution[edge_count : edge_count + len(sources)]
    delivered = solution[edge_count + len(sources) :]
    edges = edges.copy()
    edges["flow"] = flow
    edges["remaining_capacity"] = edges["capacity"] - edges["flow"]
    accounts = nodes.copy()
    accounts["injected"] = 0.0
    accounts["delivered"] = 0.0
    accounts.loc[sources, "injected"] = injected
    accounts.loc[demands, "delivered"] = delivered
    accounts["unused_supply"] = np.where(
        accounts["role"] == "supply", accounts["capacity"] - accounts["injected"], 0.0
    )
    accounts["unmet_demand"] = np.where(
        accounts["role"] == "demand", accounts["capacity"] - accounts["delivered"], 0.0
    )
    inflow = np.zeros(len(nodes))
    outflow = np.zeros(len(nodes))
    for edge_index, row in edges.iterrows():
        outflow[node_index[str(row.from_id)]] += flow[edge_index]
        inflow[node_index[str(row.to_id)]] += flow[edge_index]
    accounts["carrier_inflow"] = inflow
    accounts["carrier_outflow"] = outflow
    accounts["throughput"] = (inflow + outflow) / 2.0
    residual = conservation.dot(stage2.x)
    summary = {
        "service": service,
        "theoretical_supply": total_supply,
        "theoretical_demand": total_demand,
        "maximum_delivery_stage1": maximum_delivery_scaled * scale,
        "actual_sent": float(injected.sum()),
        "actual_delivery": float(delivered.sum()),
        "unused_supply": float(total_supply - injected.sum()),
        "unmet_demand": float(total_demand - delivered.sum()),
        "demand_satisfaction_rate": (
            float(delivered.sum()) / total_demand if total_demand > 0 else 0.0
        ),
        "supply_utilization_rate": (
            float(injected.sum()) / total_supply if total_supply > 0 else 0.0
        ),
        "total_cost": float(np.dot(flow, edges["cost"].to_numpy(float))),
        "active_nonattachment_edges": int(
            (
                (edges["flow"] > max(float(flow.sum()), 1.0) * 1e-12)
                & (edges["edge_type"] != "attachment")
            ).sum()
        ),
        "stage1_status": stage1.message,
        "stage2_status": stage2.message,
        "max_scaled_mass_balance_residual": float(np.max(np.abs(residual))),
    }
    return edges, accounts, summary


def decompose_paths(edges: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    tolerance = 1e-10 * max(float(edges["flow"].sum()), 1.0)
    residual = edges["flow"].to_numpy(float).copy()
    adjacency: dict[str, list[int]] = defaultdict(list)
    for index, row in edges.loc[edges["flow"] > tolerance].iterrows():
        adjacency[str(row.from_id)].append(int(index))
    demand_remaining = {
        str(row.node_id): float(row.delivered)
        for row in accounts.loc[
            (accounts["role"] == "demand") & (accounts["delivered"] > tolerance)
        ].itertuples(index=False)
    }
    rows = []
    for source in accounts.loc[
        (accounts["role"] == "supply") & (accounts["injected"] > tolerance)
    ].itertuples(index=False):
        remaining = float(source.injected)
        source_id = str(source.node_id)
        while remaining > tolerance:
            stack = [source_id]
            parent: dict[str, int | None] = {source_id: None}
            target = None
            while stack:
                current = stack.pop()
                if demand_remaining.get(current, 0.0) > tolerance:
                    target = current
                    break
                for edge_index in adjacency.get(current, []):
                    if residual[edge_index] <= tolerance:
                        continue
                    destination = str(edges.loc[edge_index, "to_id"])
                    if destination not in parent:
                        parent[destination] = edge_index
                        stack.append(destination)
            if target is None:
                break
            path = []
            current = target
            while current != source_id:
                edge_index = parent[current]
                if edge_index is None:
                    break
                path.append(edge_index)
                current = str(edges.loc[edge_index, "from_id"])
            path.reverse()
            amount = min(
                remaining,
                demand_remaining[target],
                min(residual[index] for index in path) if path else remaining,
            )
            if amount <= tolerance:
                break
            for edge_index in path:
                residual[edge_index] -= amount
            remaining -= amount
            demand_remaining[target] -= amount
            rows.append(
                {
                    "source_id": source_id,
                    "demand_id": target,
                    "flow": amount,
                    "path_cost": float(edges.loc[path, "cost"].sum()) if path else 0.0,
                    "path_edge_count": len(path),
                }
            )
    return pd.DataFrame(rows)


def build_lp(nodes: pd.DataFrame, edges: pd.DataFrame):
    nodes = nodes.reset_index(drop=True)
    edges = edges.reset_index(drop=True)
    node_ids = nodes.node_id.astype(str).tolist()
    node_index = {node_id: index for index, node_id in enumerate(node_ids)}
    sources = nodes.index[nodes.role == "supply"].to_numpy()
    demands = nodes.index[nodes.role == "demand"].to_numpy()
    edge_count = len(edges)
    variable_count = edge_count + len(sources) + len(demands)
    rows: list[int] = []
    columns: list[int] = []
    data: list[float] = []
    for edge_index, row in edges.iterrows():
        rows.extend((node_index[str(row.from_id)], node_index[str(row.to_id)]))
        columns.extend((edge_index, edge_index))
        data.extend((-1.0, 1.0))
    for offset, node_row in enumerate(sources):
        rows.append(node_index[str(nodes.at[node_row, "node_id"])])
        columns.append(edge_count + offset)
        data.append(1.0)
    for offset, node_row in enumerate(demands):
        rows.append(node_index[str(nodes.at[node_row, "node_id"])])
        columns.append(edge_count + len(sources) + offset)
        data.append(-1.0)
    conservation = coo_matrix(
        (data, (rows, columns)), shape=(len(nodes), variable_count)
    ).tocsr()
    total_supply = float(nodes.loc[sources, "capacity"].sum())
    total_demand = float(nodes.loc[demands, "capacity"].sum())
    scale = max(total_supply, total_demand, 1.0) / 1_000_000.0
    upper = (
        np.concatenate(
            (
                edges.capacity.to_numpy(float),
                nodes.loc[sources, "capacity"].to_numpy(float),
                nodes.loc[demands, "capacity"].to_numpy(float),
            )
        )
        / scale
    )
    bounds = np.column_stack((np.zeros(variable_count), upper))
    return conservation, sources, demands, edge_count, variable_count, scale, bounds


def solve_span_stage1(nodes: pd.DataFrame, edges: pd.DataFrame) -> dict[str, object]:
    conservation, sources, demands, edge_count, variable_count, scale, bounds = (
        build_lp(nodes, edges)
    )
    objective = np.zeros(variable_count)
    objective[edge_count + len(sources) :] = -1.0
    solved = linprog(
        objective,
        A_eq=conservation,
        b_eq=np.zeros(len(nodes)),
        bounds=bounds,
        method="highs",
        options={"presolve": True},
    )
    if not solved.success:
        raise RuntimeError(solved.message)
    solution = solved.x * scale
    flow = solution[:edge_count]
    injected = solution[edge_count : edge_count + len(sources)]
    delivered = solution[edge_count + len(sources) :]
    residual = conservation.dot(solved.x)
    return {
        "flow": flow,
        "injected": injected,
        "delivered": delivered,
        "delivery": float(delivered.sum()),
        "cost": float(np.dot(flow, edges.cost.to_numpy(float))),
        "max_scaled_mass_balance_residual": float(np.max(np.abs(residual))),
        "status": str(solved.message),
    }


def solve_toy(
    edges,
    supplies,
    demands,
    *,
    directed=True,
    capacity=True,
    objective="delivery",
    delivery_target: float | None = None,
) -> tuple[float, float]:
    """Return delivery and cost for a small directed flow network."""
    if objective not in ("delivery", "lexicographic", "fixed_delivery"):
        raise ValueError(f"Unknown objective: {objective}")
    edges = list(edges)
    if not directed:
        edges += [(v, u, cap, cost) for u, v, cap, cost in edges]
    nodes = sorted(
        set(supplies)
        | set(demands)
        | {u for u, _, _, _ in edges}
        | {v for _, v, _, _ in edges}
    )
    index = {node: i for i, node in enumerate(nodes)}
    n = len(edges)
    variable_count = n + len(supplies) + len(demands)
    matrix = np.zeros((len(nodes), variable_count))
    for j, (u, v, _, _) in enumerate(edges):
        matrix[index[u], j] -= 1.0
        matrix[index[v], j] += 1.0
    for j, node in enumerate(supplies):
        matrix[index[node], n + j] = 1.0
    for j, node in enumerate(demands):
        matrix[index[node], n + len(supplies) + j] = -1.0
    large = max(sum(supplies.values()), sum(demands.values()), 1.0)
    edge_caps = [float(cap) if capacity else large for _, _, cap, _ in edges]
    bounds = (
        [(0.0, x) for x in edge_caps]
        + [(0.0, float(x)) for x in supplies.values()]
        + [(0.0, float(x)) for x in demands.values()]
    )
    delivery_objective = np.r_[np.zeros(n + len(supplies)), -np.ones(len(demands))]
    cost_objective = np.r_[
        np.asarray([x[3] for x in edges], float), np.zeros(len(supplies) + len(demands))
    ]
    if objective == "fixed_delivery":
        if (
            delivery_target is None
            or not np.isfinite(delivery_target)
            or delivery_target < 0
        ):
            raise ValueError(
                "Fixed-delivery cost minimization requires a finite, nonnegative delivery target"
            )
        result = linprog(
            cost_objective,
            A_eq=csr_matrix(np.vstack([matrix, -delivery_objective])),
            b_eq=np.r_[np.zeros(len(nodes)), delivery_target],
            bounds=bounds,
            method="highs",
        )
    else:
        first = linprog(
            delivery_objective,
            A_eq=csr_matrix(matrix),
            b_eq=np.zeros(len(nodes)),
            bounds=bounds,
            method="highs",
        )
        if objective == "delivery" or not first.success:
            result = first
        else:
            maximum = float(-first.fun)
            lock = np.zeros(variable_count)
            lock[n + len(supplies) :] = -1.0
            result = linprog(
                cost_objective,
                A_ub=csr_matrix(lock.reshape(1, -1)),
                b_ub=np.asarray([-maximum + 1e-9]),
                A_eq=csr_matrix(matrix),
                b_eq=np.zeros(len(nodes)),
                bounds=bounds,
                method="highs",
            )
    if not result.success:
        raise RuntimeError(f"{objective} solve failed: {result.message}")
    delivered = float(result.x[n + len(supplies) :].sum())
    cost = float(np.dot(result.x[:n], np.asarray([x[3] for x in edges], float)))
    return delivered, cost


def synthetic_ablation() -> pd.DataFrame:
    cases = {
        "strict_direction": (
            [("s", "m", 10, 1), ("m", "d", 10, 1)],
            {"s": 5},
            {"d": 5},
            5.0,
        ),
        "reverse_blocked": (
            [("s", "m", 10, 1), ("d", "m", 10, 1)],
            {"s": 5},
            {"d": 5},
            0.0,
        ),
        "capacity_bottleneck": ([("s", "d", 4, 1)], {"s": 10}, {"d": 10}, 4.0),
        "disconnected": (
            [("s", "a", 10, 1), ("b", "d", 10, 1)],
            {"s": 10},
            {"d": 10},
            0.0,
        ),
        "parallel_cost": (
            [("s", "d", 10, 10), ("s", "m", 10, 1), ("m", "d", 10, 1)],
            {"s": 5},
            {"d": 5},
            5.0,
        ),
        "rival_demand": (
            [("s", "d1", 8, 1), ("s", "d2", 8, 1)],
            {"s": 10},
            {"d1": 8, "d2": 8},
            10.0,
        ),
    }
    rows: list[dict[str, object]] = []
    for case, (edges, supplies, demands, truth) in cases.items():
        if case == "rival_demand":
            # Independent demand allocation gives each demand access to the same supply.
            shared_supply = sum(supplies.values())
            independent_delivery = sum(
                min(shared_supply, demand) for demand in demands.values()
            )
            variants = {"SPAN_no_rivalry": (independent_delivery, float("nan"))}
        else:
            variants = {
                "static_PQ_no_carrier": (
                    min(sum(supplies.values()), sum(demands.values())),
                    float("nan"),
                ),
                "SPAN_one_stage": solve_toy(edges, supplies, demands),
                "SPAN_no_direction": solve_toy(
                    edges, supplies, demands, directed=False
                ),
                "SPAN_no_capacity": solve_toy(edges, supplies, demands, capacity=False),
            }
        variants["fixed_delivery_minimum_cost"] = solve_toy(
            edges, supplies, demands, objective="fixed_delivery", delivery_target=truth
        )
        variants["SPAN_CRAFT"] = solve_toy(
            edges, supplies, demands, objective="lexicographic"
        )
        for method, (delivery, cost) in variants.items():
            rows.append(
                {
                    "case": case,
                    "method": method,
                    "truth_delivery": truth,
                    "estimated_delivery": delivery,
                    "absolute_error": abs(delivery - truth),
                    "model_cost": cost,
                    "delivery_truth_pass": abs(delivery - truth) < 1e-7,
                }
            )
    return pd.DataFrame(rows)
