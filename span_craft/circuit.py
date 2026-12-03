"""Local eight-neighbor circuit solve and spacing-constrained point selection."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pyamg
from scipy import ndimage, sparse
from skimage.graph import route_through_array


def least_cost_path(resistance, valid, start_cell, end_cell, cell_size_m):
    """Return the route as row/column indices and its resistance-km cost."""
    route, cost = route_through_array(
        np.where(valid, resistance, np.inf),
        start_cell,
        end_cell,
        fully_connected=True,
        geometric=True,
    )
    return np.asarray(route, dtype=np.int32), float(cost * cell_size_m / 1000.0)


def graph_slices(
    valid_shape: tuple[int, int], dr: int, dc: int
) -> tuple[tuple[slice, slice], tuple[slice, slice]]:
    rows, cols = valid_shape
    if dc >= 0:
        left = (
            slice(0, rows - dr if dr else rows),
            slice(0, cols - dc if dc else cols),
        )
        right = (slice(dr, rows), slice(dc, cols))
    else:
        left = (slice(0, rows - dr), slice(-dc, cols))
        right = (slice(dr, rows), slice(0, cols + dc))
    return left, right


def solve_circuit(
    resistance: np.ndarray,
    valid: np.ndarray,
    from_mask: np.ndarray,
    to_mask: np.ndarray,
    tolerance: float,
    max_iterations: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    labels, _ = ndimage.label(valid, structure=np.ones((3, 3), dtype=np.uint8))
    common = set(np.unique(labels[from_mask])) & set(np.unique(labels[to_mask]))
    common.discard(0)
    if not common:
        raise RuntimeError("两个电极不在同一有效连通分量")
    component = max(
        common,
        key=lambda value: min(
            int(((labels == value) & from_mask).sum()),
            int(((labels == value) & to_mask).sum()),
        ),
    )
    valid = valid & (labels == component)
    from_mask = from_mask & valid
    to_mask = to_mask & valid
    index = np.full(valid.shape, -1, dtype=np.int32)
    index[valid] = np.arange(int(valid.sum()), dtype=np.int32)
    node_count = int(valid.sum())
    if node_count < 3:
        raise RuntimeError("局部电路有效像元少于3个")

    edge_i_parts: list[np.ndarray] = []
    edge_j_parts: list[np.ndarray] = []
    conductance_parts: list[np.ndarray] = []
    for dr, dc, step in (
        (0, 1, 1.0),
        (1, 0, 1.0),
        (1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
    ):
        left, right = graph_slices(valid.shape, dr, dc)
        linked = valid[left] & valid[right]
        if not linked.any():
            continue
        edge_i = index[left][linked]
        edge_j = index[right][linked]
        edge_resistance = (
            0.5 * (resistance[left][linked] + resistance[right][linked]) * step
        )
        edge_i_parts.append(edge_i)
        edge_j_parts.append(edge_j)
        conductance_parts.append(1.0 / np.maximum(edge_resistance, 1e-12))
    if not edge_i_parts:
        raise RuntimeError("局部电路没有有效边")

    edge_i = np.concatenate(edge_i_parts)
    edge_j = np.concatenate(edge_j_parts)
    conductance = np.concatenate(conductance_parts)
    diagonal = np.bincount(
        np.concatenate([edge_i, edge_j]),
        weights=np.concatenate([conductance, conductance]),
        minlength=node_count,
    )
    laplacian = sparse.coo_matrix(
        (
            np.concatenate([-conductance, -conductance, diagonal]),
            (
                np.concatenate([edge_i, edge_j, np.arange(node_count)]),
                np.concatenate([edge_j, edge_i, np.arange(node_count)]),
            ),
        ),
        shape=(node_count, node_count),
    ).tocsr()

    from_nodes = index[from_mask]
    to_nodes = index[to_mask]
    fixed = np.unique(np.concatenate([from_nodes, to_nodes]))
    fixed_values = np.isin(fixed, from_nodes).astype(np.float64)
    free_mask = np.ones(node_count, dtype=bool)
    free_mask[fixed] = False
    free = np.flatnonzero(free_mask)
    matrix = laplacian[free][:, free]
    rhs = -(laplacian[free][:, fixed] @ fixed_values)
    residuals: list[float] = []
    hierarchy = pyamg.smoothed_aggregation_solver(matrix, max_coarse=50)
    solution = hierarchy.solve(
        rhs,
        tol=tolerance,
        maxiter=max_iterations,
        accel="cg",
        residuals=residuals,
    )
    potential = np.empty(node_count, dtype=np.float64)
    potential[fixed] = fixed_values
    potential[free] = solution
    edge_current = conductance * np.abs(potential[edge_i] - potential[edge_j])

    node_injection = np.asarray(laplacian @ potential).ravel()
    source_total = float(node_injection[from_nodes].sum())
    sink_total = float(-node_injection[to_nodes].sum())
    if not np.isfinite(source_total) or source_total <= 0:
        raise RuntimeError("局部电路总电流为0")

    per_node = np.bincount(
        np.concatenate([edge_i, edge_j]),
        weights=np.concatenate([edge_current, edge_current]),
        minlength=node_count,
    )
    per_node *= 0.5 / source_total
    per_node[from_nodes] = 0
    per_node[to_nodes] = 0
    local_current = np.zeros(valid.shape, dtype=np.float32)
    local_current[valid] = per_node[index[valid]].astype(np.float32)
    initial_residual = float(residuals[0]) if residuals else np.nan
    final_residual = float(residuals[-1]) if residuals else np.nan
    diagnostics = {
        "circuit_nodes": node_count,
        "circuit_edges": int(len(conductance)),
        "solver_iterations": max(0, len(residuals) - 1),
        "initial_residual": initial_residual,
        "final_residual": final_residual,
        "residual_ratio": final_residual / max(initial_residual, 1e-30),
        "maximum_free_node_injection_relative": float(
            np.max(np.abs(node_injection[free])) / max(source_total, sink_total, 1e-30)
        ),
        "current_conservation_relative_error": abs(source_total - sink_total)
        / max(source_total, sink_total, 1e-30),
    }
    return local_current, diagnostics


def spatial_nonmaximum(
    rows: np.ndarray,
    cols: np.ndarray,
    values: np.ndarray,
    minimum_distance_m: float,
    cell_size_m: float,
) -> list[tuple[int, int, float]]:
    if not len(values):
        return []
    order = np.argsort(values)[::-1]
    minimum_cells = minimum_distance_m / cell_size_m
    bucket_size = max(1.0, minimum_cells)
    accepted: list[tuple[int, int, float]] = []
    buckets: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for index in order:
        row = int(rows[index])
        col = int(cols[index])
        bucket = (
            int(math.floor(row / bucket_size)),
            int(math.floor(col / bucket_size)),
        )
        keep = True
        for bucket_row in range(bucket[0] - 1, bucket[0] + 2):
            for bucket_col in range(bucket[1] - 1, bucket[1] + 2):
                for other_row, other_col in buckets.get((bucket_row, bucket_col), []):
                    if (row - other_row) ** 2 + (
                        col - other_col
                    ) ** 2 < minimum_cells**2:
                        keep = False
                        break
                if not keep:
                    break
            if not keep:
                break
        if keep:
            accepted.append((row, col, float(values[index])))
            buckets.setdefault(bucket, []).append((row, col))
    return accepted
