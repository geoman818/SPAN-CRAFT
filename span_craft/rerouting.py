"""Hydrological, road and carbon reallocation models for iterative disturbance analysis."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .flow import solve_layer


@dataclass
class FlowResult:
    service: str
    actual_delivery: float
    total_demand: float
    total_supply: float
    total_cost: float
    demand_ids: np.ndarray
    demand_capacity: np.ndarray
    demand_delivered: np.ndarray
    source_ids: np.ndarray
    source_capacity: np.ndarray
    source_injected: np.ndarray
    edge_keys: np.ndarray
    edge_flow: np.ndarray
    active_edge_count: int

    @property
    def satisfaction_rate(self) -> float:
        return (
            self.actual_delivery / self.total_demand if self.total_demand > 0 else 0.0
        )

    @property
    def bottom_decile_satisfaction(self) -> float:
        ratios = np.divide(
            self.demand_delivered,
            self.demand_capacity,
            out=np.ones_like(self.demand_delivered, dtype=float),
            where=self.demand_capacity > 0,
        )
        if ratios.size == 0:
            return 1.0
        count = max(int(np.ceil(ratios.size * 0.10)), 1)
        return float(np.mean(np.partition(ratios, count - 1)[:count]))


def _factor_array(
    ids: np.ndarray,
    default: float,
    overrides: Mapping[str, float] | None,
) -> np.ndarray:
    values = np.full(len(ids), float(default), dtype=float)
    if not overrides:
        return values
    lookup = {str(value): index for index, value in enumerate(ids)}
    for key, value in overrides.items():
        index = lookup.get(str(key))
        if index is not None:
            values[index] = float(value)
    return values


class _LeftistSupplyHeap:
    """Meldable min-heap with an add-to-all lazy tag."""

    def __init__(
        self,
        keys: np.ndarray,
        amounts: np.ndarray,
        source_nodes: np.ndarray,
    ) -> None:
        self.key = list(np.asarray(keys, dtype=float))
        self.amount = list(np.asarray(amounts, dtype=float))
        self.source_node = list(np.asarray(source_nodes, dtype=int))
        count = len(self.key)
        self.left = [-1] * count
        self.right = [-1] * count
        self.rank = [1] * count
        self.lazy = [0.0] * count

    def _apply(self, root: int, delta: float) -> None:
        if root >= 0 and delta:
            self.key[root] += delta
            self.lazy[root] += delta

    def _push(self, root: int) -> None:
        if root < 0:
            return
        delta = self.lazy[root]
        if delta:
            self._apply(self.left[root], delta)
            self._apply(self.right[root], delta)
            self.lazy[root] = 0.0

    def merge(self, first: int, second: int) -> int:
        if first < 0:
            return second
        if second < 0:
            return first
        if self.key[first] > self.key[second]:
            first, second = second, first
        self._push(first)
        self.right[first] = self.merge(self.right[first], second)
        left_rank = self.rank[self.left[first]] if self.left[first] >= 0 else 0
        right_rank = self.rank[self.right[first]] if self.right[first] >= 0 else 0
        if left_rank < right_rank:
            self.left[first], self.right[first] = (
                self.right[first],
                self.left[first],
            )
            left_rank, right_rank = right_rank, left_rank
        self.rank[first] = right_rank + 1
        return first

    def add_all(self, root: int, delta: float) -> int:
        self._apply(root, delta)
        return root

    def pop_root(self, root: int) -> int:
        self._push(root)
        return self.merge(self.left[root], self.right[root])


class HydroServiceModel:
    def __init__(self, service: str, nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
        if service not in {"water", "soil"}:
            raise ValueError(service)
        self.service = service
        carrier = nodes.loc[nodes.node_type == "carrier"].copy()
        self.carrier_ids = carrier.carrier_id.astype(int).to_numpy()
        self.carrier_index = {
            int(carrier_id): index for index, carrier_id in enumerate(self.carrier_ids)
        }
        count = len(self.carrier_ids)
        self.supply = np.zeros(count)
        self.demand = np.zeros(count)
        self.supply_cost = np.zeros(count)
        self.demand_cost = np.zeros(count)
        functional = nodes.loc[nodes.node_type == "functional"].copy()
        self.source_frame = functional.loc[functional.role == "supply"].copy()
        self.demand_frame = functional.loc[functional.role == "demand"].copy()
        self.source_ids = self.source_frame.node_id.astype(str).to_numpy()
        self.demand_ids = self.demand_frame.node_id.astype(str).to_numpy()
        self.source_carrier = np.array(
            [self.carrier_index[int(value)] for value in self.source_frame.carrier_id],
            dtype=int,
        )
        self.demand_carrier = np.array(
            [self.carrier_index[int(value)] for value in self.demand_frame.carrier_id],
            dtype=int,
        )
        self.supply[self.source_carrier] = self.source_frame.capacity.to_numpy(float)
        self.demand[self.demand_carrier] = self.demand_frame.capacity.to_numpy(float)

        attachments = edges.loc[edges.edge_type == "attachment"]
        source_prefix = "W_S" if service == "water" else "S_S"
        for row in attachments.itertuples(index=False):
            carrier_index = self.carrier_index[int(row.carrier_id)]
            if str(row.from_id).startswith(source_prefix):
                self.supply_cost[carrier_index] = float(row.cost)
            else:
                self.demand_cost[carrier_index] = float(row.cost)

        self.downstream = np.full(count, -1, dtype=int)
        self.carrier_cost = np.zeros(count)
        self.carrier_capacity = np.zeros(count)
        self.baseline_edge_flow_by_carrier = np.zeros(count)
        indegree = np.zeros(count, dtype=int)
        carrier_edges = edges.loc[edges.edge_type == "carrier"]
        for row in carrier_edges.itertuples(index=False):
            upstream_id = int(str(row.from_id)[1:])
            downstream_id = int(str(row.to_id)[1:])
            upstream = self.carrier_index[upstream_id]
            downstream = self.carrier_index[downstream_id]
            self.downstream[upstream] = downstream
            self.carrier_cost[upstream] = float(row.cost)
            self.carrier_capacity[upstream] = float(row.capacity)
            self.baseline_edge_flow_by_carrier[upstream] = float(row.flow)
            indegree[downstream] += 1
        queue = deque(np.flatnonzero(indegree == 0).tolist())
        order: list[int] = []
        while queue:
            node = queue.popleft()
            order.append(node)
            target = self.downstream[node]
            if target >= 0:
                indegree[target] -= 1
                if indegree[target] == 0:
                    queue.append(target)
        if len(order) != count:
            raise RuntimeError(f"{service} hydrologic carrier is not a DAG")
        self.order = np.asarray(order, dtype=int)
        self.edge_nodes = np.flatnonzero(self.downstream >= 0)
        self.edge_keys = self.carrier_ids[self.edge_nodes].astype(str)
        self.edge_key_to_node = {
            str(key): int(node) for key, node in zip(self.edge_keys, self.edge_nodes)
        }
        self.source_id_to_carrier = {
            str(node_id): int(carrier)
            for node_id, carrier in zip(self.source_ids, self.source_carrier)
        }
        self.demand_id_to_carrier = {
            str(node_id): int(carrier)
            for node_id, carrier in zip(self.demand_ids, self.demand_carrier)
        }

    def solve(
        self,
        *,
        source_default_factor: float = 1.0,
        demand_default_factor: float = 1.0,
        source_factor_overrides: Mapping[str, float] | None = None,
        demand_factor_overrides: Mapping[str, float] | None = None,
        failed_edges: Iterable[str] | None = None,
        edge_cost_default_factor: float = 1.0,
        edge_cost_factor_overrides: Mapping[str, float] | None = None,
    ) -> FlowResult:
        source_factor = _factor_array(
            self.source_ids, source_default_factor, source_factor_overrides
        )
        demand_factor = _factor_array(
            self.demand_ids, demand_default_factor, demand_factor_overrides
        )
        supply = np.zeros_like(self.supply)
        demand = np.zeros_like(self.demand)
        supply[self.source_carrier] = (
            self.source_frame.capacity.to_numpy(float) * source_factor
        )
        demand[self.demand_carrier] = (
            self.demand_frame.capacity.to_numpy(float) * demand_factor
        )
        failed_nodes = {
            self.edge_key_to_node[str(key)]
            for key in (failed_edges or [])
            if str(key) in self.edge_key_to_node
        }
        cost_factor = np.full(
            len(self.carrier_ids), float(edge_cost_default_factor), dtype=float
        )
        if edge_cost_factor_overrides:
            for key, value in edge_cost_factor_overrides.items():
                node = self.edge_key_to_node.get(str(key))
                if node is not None:
                    cost_factor[node] = float(value)

        source_nodes = np.flatnonzero(supply > 0)
        source_lookup = np.full(len(self.carrier_ids), -1, dtype=int)
        source_lookup[source_nodes] = np.arange(len(source_nodes))
        heap_engine = _LeftistSupplyHeap(
            self.supply_cost[source_nodes],
            supply[source_nodes],
            source_nodes,
        )
        heaps = np.full(len(self.carrier_ids), -1, dtype=int)
        injected = np.zeros(len(self.carrier_ids))
        delivered = np.zeros(len(self.carrier_ids))
        total_cost = 0.0
        tolerance = 1e-9
        for node in self.order:
            source_heap = source_lookup[node]
            if source_heap >= 0:
                heaps[node] = heap_engine.merge(heaps[node], source_heap)
            remaining_demand = demand[node]
            while remaining_demand > tolerance and heaps[node] >= 0:
                root = heaps[node]
                amount = min(remaining_demand, heap_engine.amount[root])
                delivered[node] += amount
                injected[heap_engine.source_node[root]] += amount
                total_cost += amount * (heap_engine.key[root] + self.demand_cost[node])
                remaining_demand -= amount
                heap_engine.amount[root] -= amount
                if heap_engine.amount[root] <= tolerance:
                    heaps[node] = heap_engine.pop_root(root)
            target = self.downstream[node]
            if target >= 0 and node not in failed_nodes:
                heaps[node] = heap_engine.add_all(
                    heaps[node],
                    self.carrier_cost[node] * cost_factor[node],
                )
                heaps[target] = heap_engine.merge(heaps[target], heaps[node])

        inflow = np.zeros(len(self.carrier_ids))
        edge_flow_by_carrier = np.zeros(len(self.carrier_ids))
        for node in self.order:
            balance = max(inflow[node] + injected[node] - delivered[node], 0.0)
            target = self.downstream[node]
            if target >= 0 and node not in failed_nodes:
                edge_flow_by_carrier[node] = balance
                inflow[target] += balance

        demand_delivered = delivered[self.demand_carrier]
        source_injected = injected[self.source_carrier]
        edge_flow = edge_flow_by_carrier[self.edge_nodes]
        return FlowResult(
            service=self.service,
            actual_delivery=float(demand_delivered.sum()),
            total_demand=float(demand.sum()),
            total_supply=float(supply.sum()),
            total_cost=float(total_cost),
            demand_ids=self.demand_ids.copy(),
            demand_capacity=demand[self.demand_carrier].copy(),
            demand_delivered=demand_delivered.copy(),
            source_ids=self.source_ids.copy(),
            source_capacity=supply[self.source_carrier].copy(),
            source_injected=source_injected.copy(),
            edge_keys=self.edge_keys.copy(),
            edge_flow=edge_flow.copy(),
            active_edge_count=int((edge_flow > tolerance).sum()),
        )


class FoodServiceModel:
    def __init__(self, nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
        self.service = "food"
        self.nodes = nodes.reset_index(drop=True).copy()
        self.edges = edges.reset_index(drop=True).copy()
        self.source_rows = self.nodes.index[self.nodes.role == "supply"].to_numpy()
        self.demand_rows = self.nodes.index[self.nodes.role == "demand"].to_numpy()
        self.source_ids = (
            self.nodes.loc[self.source_rows, "node_id"].astype(str).to_numpy()
        )
        self.demand_ids = (
            self.nodes.loc[self.demand_rows, "node_id"].astype(str).to_numpy()
        )
        carrier = self.edges.loc[self.edges.edge_type == "carrier"]
        self.edge_keys = np.sort(carrier.carrier_id.astype(int).unique()).astype(str)
        self.edge_key_to_rows = {
            str(int(key)): frame.index.to_numpy()
            for key, frame in carrier.groupby("carrier_id")
        }

    def solve(
        self,
        *,
        source_default_factor: float = 1.0,
        demand_default_factor: float = 1.0,
        source_factor_overrides: Mapping[str, float] | None = None,
        demand_factor_overrides: Mapping[str, float] | None = None,
        failed_edges: Iterable[str] | None = None,
        edge_cost_default_factor: float = 1.0,
        edge_cost_factor_overrides: Mapping[str, float] | None = None,
    ) -> FlowResult:
        nodes = self.nodes.copy()
        edges = self.edges.copy()
        source_factor = _factor_array(
            self.source_ids, source_default_factor, source_factor_overrides
        )
        demand_factor = _factor_array(
            self.demand_ids, demand_default_factor, demand_factor_overrides
        )
        nodes.loc[self.source_rows, "capacity"] = (
            self.nodes.loc[self.source_rows, "capacity"].to_numpy(float) * source_factor
        )
        nodes.loc[self.demand_rows, "capacity"] = (
            self.nodes.loc[self.demand_rows, "capacity"].to_numpy(float) * demand_factor
        )
        for key in failed_edges or []:
            rows = self.edge_key_to_rows.get(str(key))
            if rows is not None:
                edges.loc[rows, "capacity"] = 0.0
        carrier_rows = edges.index[edges.edge_type == "carrier"]
        edges.loc[carrier_rows, "cost"] = edges.loc[carrier_rows, "cost"].to_numpy(
            float
        ) * float(edge_cost_default_factor)
        if edge_cost_factor_overrides:
            for key, factor in edge_cost_factor_overrides.items():
                rows = self.edge_key_to_rows.get(str(key))
                if rows is not None:
                    edges.loc[rows, "cost"] = self.edges.loc[rows, "cost"].to_numpy(
                        float
                    ) * float(factor)
        solved_edges, accounts, summary = solve_layer(self.service, nodes, edges)
        demand_accounts = accounts.loc[self.demand_rows]
        source_accounts = accounts.loc[self.source_rows]
        carrier = solved_edges.loc[solved_edges.edge_type == "carrier"]
        grouped = carrier.groupby("carrier_id").flow.sum()
        edge_flow = np.array(
            [float(grouped.get(int(key), 0.0)) for key in self.edge_keys]
        )
        return FlowResult(
            service=self.service,
            actual_delivery=float(summary["actual_delivery"]),
            total_demand=float(summary["theoretical_demand"]),
            total_supply=float(summary["theoretical_supply"]),
            total_cost=float(summary["total_cost"]),
            demand_ids=self.demand_ids.copy(),
            demand_capacity=demand_accounts.capacity.to_numpy(float),
            demand_delivered=demand_accounts.delivered.to_numpy(float),
            source_ids=self.source_ids.copy(),
            source_capacity=source_accounts.capacity.to_numpy(float),
            source_injected=source_accounts.injected.to_numpy(float),
            edge_keys=self.edge_keys.copy(),
            edge_flow=edge_flow,
            active_edge_count=int((edge_flow > 1e-9).sum()),
        )


class CarbonServiceModel:
    def __init__(self, nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
        self.service = "carbon"
        self.nodes = nodes.reset_index(drop=True).copy()
        self.edges = edges.reset_index(drop=True).copy()
        nodes = self.nodes
        self.sources = nodes.loc[nodes.role == "supply"].reset_index(drop=True)
        self.demands = nodes.loc[nodes.role == "demand"].reset_index(drop=True)
        self.source_ids = self.sources.node_id.astype(str).to_numpy()
        self.demand_ids = self.demands.node_id.astype(str).to_numpy()
        source_index = {node_id: index for index, node_id in enumerate(self.source_ids)}
        demand_index = {node_id: index for index, node_id in enumerate(self.demand_ids)}
        self.edge_source = (
            self.edges.from_id.astype(str).map(source_index).to_numpy(int)
        )
        self.edge_demand = self.edges.to_id.astype(str).map(demand_index).to_numpy(int)
        self.edge_keys = self.edges.edge_id.astype(str).to_numpy()
        self.edge_key_to_index = {
            key: index for index, key in enumerate(self.edge_keys)
        }
        candidate_capacity = (
            self.edges.groupby(self.edge_demand)
            .capacity.sum()
            .reindex(range(len(self.demands)))
            .fillna(0.0)
        )
        scarcity = candidate_capacity.to_numpy(float) / np.maximum(
            self.demands.capacity.to_numpy(float), 1e-12
        )
        self.demand_order = np.argsort(scarcity)
        self.demand_edge_groups = {
            int(demand_index_value): frame.sort_values(
                ["cost", "edge_id"]
            ).index.to_numpy()
            for demand_index_value, frame in self.edges.groupby(self.edge_demand)
        }

    def solve(
        self,
        *,
        source_default_factor: float = 1.0,
        demand_default_factor: float = 1.0,
        source_factor_overrides: Mapping[str, float] | None = None,
        demand_factor_overrides: Mapping[str, float] | None = None,
        failed_edges: Iterable[str] | None = None,
        edge_cost_default_factor: float = 1.0,
        edge_cost_factor_overrides: Mapping[str, float] | None = None,
    ) -> FlowResult:
        source_factor = _factor_array(
            self.source_ids, source_default_factor, source_factor_overrides
        )
        demand_factor = _factor_array(
            self.demand_ids, demand_default_factor, demand_factor_overrides
        )
        source_capacity = self.sources.capacity.to_numpy(float) * source_factor
        demand_capacity = self.demands.capacity.to_numpy(float) * demand_factor
        remaining_source = source_capacity.copy()
        remaining_demand = demand_capacity.copy()
        failed = np.zeros(len(self.edges), dtype=bool)
        for key in failed_edges or []:
            index = self.edge_key_to_index.get(str(key))
            if index is not None:
                failed[index] = True
        cost_factor = np.full(
            len(self.edges), float(edge_cost_default_factor), dtype=float
        )
        if edge_cost_factor_overrides:
            for key, value in edge_cost_factor_overrides.items():
                index = self.edge_key_to_index.get(str(key))
                if index is not None:
                    cost_factor[index] = float(value)
        edge_cost = self.edges.cost.to_numpy(float) * cost_factor
        edge_flow = np.zeros(len(self.edges))
        source_injected = np.zeros(len(self.sources))
        demand_delivered = np.zeros(len(self.demands))
        for demand_index in self.demand_order:
            edge_indices = self.demand_edge_groups.get(int(demand_index), [])
            if edge_indices.size:
                edge_indices = edge_indices[
                    np.argsort(edge_cost[edge_indices], kind="stable")
                ]
            for edge_index in edge_indices:
                if failed[edge_index]:
                    continue
                source_index = self.edge_source[edge_index]
                amount = min(
                    remaining_demand[demand_index],
                    remaining_source[source_index],
                    float(self.edges.at[edge_index, "capacity"]),
                )
                if amount <= 0:
                    continue
                edge_flow[edge_index] += amount
                remaining_demand[demand_index] -= amount
                remaining_source[source_index] -= amount
                source_injected[source_index] += amount
                demand_delivered[demand_index] += amount
                if remaining_demand[demand_index] <= 1e-9:
                    break
        return FlowResult(
            service=self.service,
            actual_delivery=float(demand_delivered.sum()),
            total_demand=float(demand_capacity.sum()),
            total_supply=float(source_capacity.sum()),
            total_cost=float(np.dot(edge_flow, edge_cost)),
            demand_ids=self.demand_ids.copy(),
            demand_capacity=demand_capacity,
            demand_delivered=demand_delivered,
            source_ids=self.source_ids.copy(),
            source_capacity=source_capacity,
            source_injected=source_injected,
            edge_keys=self.edge_keys.copy(),
            edge_flow=edge_flow,
            active_edge_count=int((edge_flow > 1e-9).sum()),
        )

    def solve_full_lp(
        self,
        *,
        source_default_factor: float = 1.0,
        demand_default_factor: float = 1.0,
        source_factor_overrides: Mapping[str, float] | None = None,
        demand_factor_overrides: Mapping[str, float] | None = None,
        failed_edges: Iterable[str] | None = None,
        edge_cost_default_factor: float = 1.0,
        edge_cost_factor_overrides: Mapping[str, float] | None = None,
    ) -> FlowResult:
        nodes, edges = self.nodes.copy(), self.edges.copy()
        source_rows = nodes.index[nodes.role == "supply"].to_numpy()
        demand_rows = nodes.index[nodes.role == "demand"].to_numpy()
        source_ids = nodes.loc[source_rows, "node_id"].astype(str).to_numpy()
        demand_ids = nodes.loc[demand_rows, "node_id"].astype(str).to_numpy()
        nodes.loc[source_rows, "capacity"] *= _factor_array(
            source_ids, source_default_factor, source_factor_overrides
        )
        nodes.loc[demand_rows, "capacity"] *= _factor_array(
            demand_ids, demand_default_factor, demand_factor_overrides
        )
        failed = {str(key) for key in (failed_edges or [])}
        if failed:
            edges.loc[edges.edge_id.astype(str).isin(failed), "capacity"] = 0.0
        edges["cost"] *= float(edge_cost_default_factor)
        if edge_cost_factor_overrides:
            for key, factor in edge_cost_factor_overrides.items():
                mask = edges.edge_id.astype(str) == str(key)
                edges.loc[mask, "cost"] = self.edges.loc[mask, "cost"].to_numpy(
                    float
                ) * float(factor)
        solved_edges, accounts, summary = solve_layer("carbon_full_check", nodes, edges)
        return FlowResult(
            service=self.service,
            actual_delivery=float(summary["actual_delivery"]),
            total_demand=float(summary["theoretical_demand"]),
            total_supply=float(summary["theoretical_supply"]),
            total_cost=float(summary["total_cost"]),
            demand_ids=demand_ids,
            demand_capacity=accounts.loc[demand_rows, "capacity"].to_numpy(float),
            demand_delivered=accounts.loc[demand_rows, "delivered"].to_numpy(float),
            source_ids=source_ids,
            source_capacity=accounts.loc[source_rows, "capacity"].to_numpy(float),
            source_injected=accounts.loc[source_rows, "injected"].to_numpy(float),
            edge_keys=solved_edges.edge_id.astype(str).to_numpy(),
            edge_flow=solved_edges.flow.to_numpy(float),
            active_edge_count=int((solved_edges.flow > 1e-9).sum()),
        )
