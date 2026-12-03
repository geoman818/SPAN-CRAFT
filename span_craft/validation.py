"""Joint resilience under fixed parent-corridor attack orders."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

from .mesh import edge_attack_scores

STAGES = ("B0", "R1", "C2 before junction integration", "C2")


ATTACKS = ("structural", "functional", "dual")


GRID = np.arange(0, 101, 5)


REPEATS = 100


SEED = 20260828


def pair(left, right):
    return tuple(sorted((int(left), int(right))))


def parent_map(graph, frame):
    pairs_to_parent = {}
    for row in frame.itertuples():
        endpoints = pair(row.from_id, row.to_id)
        if endpoints in pairs_to_parent:
            raise ValueError(f"Repeated graph edge: {endpoints}")
        parent = getattr(row, "parent_edge", None)
        if pd.isna(parent) or not str(parent).strip():
            parent = row.edge_id
        pairs_to_parent[endpoints] = str(parent)
    assert set(pairs_to_parent) == {pair(*edge) for edge in graph.edges}
    return pairs_to_parent


def parent_orders(graph, by_pair, sources):
    scores = edge_attack_scores(graph, sources)
    order = {}
    for attack in ATTACKS:
        parent_scores = dict.fromkeys(by_pair.values(), 0.0)
        for endpoints, parent in by_pair.items():
            parent_scores[parent] = max(
                parent_scores[parent], scores[attack][endpoints]
            )
        order[attack] = sorted(
            parent_scores, key=lambda parent: (-parent_scores[parent], parent)
        )
    return order


class JointRetention:
    def __init__(self, graph, by_pair, decay):
        self.nodes = list(graph.nodes)
        self.node_count = len(self.nodes)
        indices = {node: i for i, node in enumerate(self.nodes)}
        entries = list(graph.edges(data=True))
        self.left = np.asarray([indices[u] for u, _, _ in entries])
        self.right = np.asarray([indices[v] for _, v, _ in entries])
        self.resistance = np.asarray(
            [max(float(a["resistance"]), 1e-9) for _, _, a in entries]
        )
        self.parents = np.asarray([by_pair[pair(u, v)] for u, v, _ in entries])
        self.inventory = sorted(set(self.parents))
        self.unit_indices = {
            parent: index for index, parent in enumerate(self.inventory)
        }
        self.edge_units = np.asarray(
            [self.unit_indices[parent] for parent in self.parents]
        )
        self.masses = np.asarray(
            [
                [max(float(graph.nodes[node][f]), 0) for node in self.nodes]
                for f in ("area", "F")
            ]
        )
        self.mass_totals = self.masses.sum(axis=1)
        self.pair_masses = self.masses[:, :, None] * self.masses[:, None, :]
        self.efficiency_denominators = self.mass_totals**2 - np.square(self.masses).sum(
            axis=1
        )
        self.decay = decay
        self.baseline = self.evaluate(np.ones(len(entries), dtype=bool))

    def evaluate(self, keep):
        left, right, weights = self.left[keep], self.right[keep], self.resistance[keep]
        graph = csr_matrix(
            (np.tile(weights, 2), (np.r_[left, right], np.r_[right, left])),
            shape=(self.node_count, self.node_count),
        )
        distances = dijkstra(graph, directed=True)
        probability = np.exp(-distances / self.decay)
        inverse = np.divide(
            1.0, distances, out=np.zeros_like(distances), where=distances > 0.0
        )
        _, labels = connected_components(graph, directed=False)
        pc = np.einsum("fij,ij->f", self.pair_masses, probability) / self.mass_totals**2
        efficiency = (
            np.einsum("fij,ij->f", self.pair_masses, inverse)
            / self.efficiency_denominators
        )
        lcc = (
            np.array([np.bincount(labels, weights=w).max() for w in self.masses])
            / self.mass_totals
        )
        return np.array([pc, efficiency, lcc]).T

    def retention(self, keep):
        return float(np.prod(self.evaluate(keep) / self.baseline) ** (1 / 6))

    def counts(self, order, budget):
        if len(order) != len(self.inventory) or len(set(order)) != len(order):
            raise ValueError(
                "The priority order must contain each local corridor exactly once"
            )
        ranks = np.empty(len(order), dtype=int)
        ranks[[self.unit_indices[unit] for unit in order]] = np.arange(len(order))
        edge_ranks = ranks[self.edge_units]

        @lru_cache(maxsize=44)
        def point(k):
            keep = edge_ranks >= k
            return self.retention(keep), int(keep.sum())

        for mode, maximum in budget.items():
            for percent in GRID:
                k = int((int(percent) * maximum + 50) // 100)
                rj, segments_left = point(k)
                yield mode, int(percent), k, rj, len(order) - k, segments_left


def evaluate_stage(job, *, matched_budget):
    stage, graph, unit_map, decay, shared, local, legacy, random_orders = job
    calc = JointRetention(graph, unit_map, decay)
    mode = f"matched_{matched_budget}"
    budgets = {"full_exposure": len(calc.inventory), mode: matched_budget}
    rows = []

    def record(rule, attack, repeat, order):
        for mode, percent, k, rj, remaining, segments in calc.counts(order, budgets):
            if percent == 0:
                assert np.isclose(rj, 1, atol=1e-12)
            if percent == 100 and mode == "full_exposure":
                assert remaining == segments == 0 and rj == 0
            rows.append(
                (stage, rule, attack, repeat, mode, percent, k, rj, remaining, segments)
            )

    local_units = set(calc.inventory)
    for attack in ATTACKS:
        record(
            "common_reference",
            attack,
            0,
            [u for u in shared[attack] if u in local_units],
        )
        record("within_configuration", attack, 0, local[attack])
        record("corrected_original_order", attack, 0, legacy[attack])
    for repeat, order in enumerate(random_orders, 1):
        record(
            "paired_random", "random", repeat, [u for u in order if u in local_units]
        )
    return rows


def compare_configurations(
    configurations,
    sources,
    decay,
    *,
    matched_budget,
    repetitions=REPEATS,
    seed=SEED,
):
    """Return curve points and per-run AUCs for the four restoration configurations.

    Each value of configurations is a (graph, corridor segments) pair.
    """
    graphs = {stage: configurations[stage][0] for stage in STAGES}
    maps = {
        stage: parent_map(graphs[stage], configurations[stage][1]) for stage in STAGES
    }
    reference = STAGES[2]
    reference_units = sorted(set(maps[reference].values()))
    shared = parent_orders(graphs[reference], maps[reference], sources)
    base_scores = edge_attack_scores(graphs["B0"], sources)
    ranked_original = {
        attack: {unit: base_scores[attack][edge] for edge, unit in maps["B0"].items()}
        for attack in ATTACKS
    }
    random_orders = [
        np.random.default_rng(child).permutation(reference_units).tolist()
        for child in np.random.SeedSequence(seed).spawn(repetitions)
    ]
    rows = []
    for stage, graph in graphs.items():
        unit_map = maps[stage]
        inventory = set(unit_map.values())
        if not inventory.issubset(reference_units) or len(inventory) < matched_budget:
            raise ValueError(
                f"{stage}: incompatible corridor inventory or matched budget"
            )
        local = parent_orders(graph, unit_map, sources)
        original = {
            attack: sorted(
                inventory,
                key=lambda unit: (-ranked_original[attack].get(unit, 0), unit),
            )
            for attack in ATTACKS
        }
        job = (stage, graph, unit_map, decay, shared, local, original, random_orders)
        rows.extend(evaluate_stage(job, matched_budget=matched_budget))
    columns = [
        "configuration",
        "order",
        "attack",
        "repetition",
        "budget",
        "percent",
        "removed_units",
        "RJ",
        "units_left",
        "segments_left",
    ]
    curves = pd.DataFrame(rows, columns=columns)
    auc = (
        curves.groupby(columns[:5], sort=False)
        .apply(
            lambda group: np.trapezoid(group.RJ, group.percent / 100),
            include_groups=False,
        )
        .rename("RJ_AUC")
        .reset_index()
    )
    return curves, auc
