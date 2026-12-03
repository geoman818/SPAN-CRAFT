"""Representative-point support and structure–function classification."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

SERVICES = ("water", "soil", "food", "carbon")


def positive_rank(values: pd.Series) -> pd.Series:
    """Return percentile rank for positive values, preserving structural zero."""
    values = pd.to_numeric(values, errors="coerce").fillna(0.0)
    result = pd.Series(0.0, index=values.index, dtype=float)
    mask = values > 0
    if mask.any():
        result.loc[mask] = values.loc[mask].rank(method="average", pct=True)
    return result


def aggregate_service_support(
    sources: gpd.GeoDataFrame,
    service_nodes: dict[str, gpd.GeoDataFrame],
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    result = sources.copy()
    coverage_rows: list[dict] = []
    for service in SERVICES:
        nodes = service_nodes[service].to_crs(sources.crs)
        supply = nodes.loc[nodes.role == "supply"].copy()
        supply["injected"] = pd.to_numeric(supply.injected, errors="coerce").fillna(0.0)
        supply["capacity"] = pd.to_numeric(supply.capacity, errors="coerce").fillna(0.0)
        total_injected = float(supply.injected.sum())
        total_capacity = float(supply.capacity.sum())
        joined = gpd.sjoin(
            supply[["node_id", "capacity", "injected", "geometry"]],
            sources[["source_id", "geometry"]],
            how="inner",
            predicate="within",
        )
        grouped = (
            joined.groupby("source_id")
            .agg(
                injected=("injected", "sum"),
                capacity=("capacity", "sum"),
                active_supply_nodes=(
                    "injected",
                    lambda values: int((values > 0).sum()),
                ),
                all_supply_nodes=("node_id", "count"),
            )
            .reset_index()
        )
        rename = {
            column: f"{service}_{column}"
            for column in grouped.columns
            if column != "source_id"
        }
        grouped = grouped.rename(columns=rename)
        result = result.merge(grouped, on="source_id", how="left")
        for column in rename.values():
            result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)
        inside_injected = float(result[f"{service}_injected"].sum())
        inside_capacity = float(result[f"{service}_capacity"].sum())
        result[f"{service}_global_delivery_share"] = result[
            f"{service}_injected"
        ] / max(total_injected, 1e-12)
        result[f"{service}_potential_rank"] = positive_rank(
            result[f"{service}_capacity"]
        )
        result[f"{service}_realized_rank"] = positive_rank(
            result[f"{service}_injected"]
        )
        if inside_injected > 0:
            result[f"{service}_functional_rank"] = 0.5 * (
                result[f"{service}_potential_rank"] + result[f"{service}_realized_rank"]
            )
        else:
            result[f"{service}_functional_rank"] = result[f"{service}_potential_rank"]
        coverage_rows.append(
            {
                "service": service,
                "global_supply_capacity": total_capacity,
                "supply_capacity_inside_ecological_sources": inside_capacity,
                "source_supported_capacity_share": (
                    inside_capacity / max(total_capacity, 1e-12)
                ),
                "global_injected": total_injected,
                "injected_inside_ecological_sources": inside_injected,
                "source_supported_share": (
                    inside_injected / max(total_injected, 1e-12)
                ),
                "ecological_source_count_with_active_supply": int(
                    (result[f"{service}_injected"] > 0).sum()
                ),
                "active_supply_node_count_inside_sources": int(
                    result[f"{service}_active_supply_nodes"].sum()
                ),
                "all_supply_node_count_inside_sources": int(
                    result[f"{service}_all_supply_nodes"].sum()
                ),
            }
        )
    return result, pd.DataFrame(coverage_rows)


def score_objects(sources: pd.DataFrame, corridors: pd.DataFrame):
    """Calculate A, BP, F and J from prepared structural metrics and service ranks."""
    sources = sources.copy()
    corridors = corridors.copy()
    sources["A_weight"] = pd.DataFrame(
        {
            name: positive_rank(sources[column])
            for name, column in {
                "area": "area_km2",
                "degree": "degree",
                "betweenness": "node_betweenness",
            }.items()
        }
    ).median(axis=1)
    corridors["A_weight"] = pd.DataFrame(
        {
            "betweenness": positive_rank(corridors["edge_betweenness"]),
            "current": positive_rank(corridors["ecological_current_mean"]),
            "backbone": np.where(
                corridors["corridor_role"].astype(str).str.contains("一级"), 1.0, 0.5
            ),
        },
        index=corridors.index,
    ).median(axis=1)
    sources["BP_weight"] = sources[
        [f"{service}_potential_rank" for service in SERVICES]
    ].mean(axis=1)
    sources["F_source"] = sources[
        [f"{service}_realized_rank" for service in SERVICES]
    ].mean(axis=1)
    lookup = sources.set_index(sources["source_id"].astype(str))
    left = corridors["from_id"].astype(str)
    right = corridors["to_id"].astype(str)
    potential = 0.5 * (left.map(lookup["BP_weight"]) + right.map(lookup["BP_weight"]))
    corridors["BP_weight"] = np.sqrt(corridors["A_weight"] * potential)
    corridors["F_corridor"] = 0.5 * (
        left.map(lookup["F_source"]) + right.map(lookup["F_source"])
    )
    sources["J_source"] = np.sqrt(sources["A_weight"] * sources["F_source"])
    corridors["J_corridor"] = np.sqrt(corridors["A_weight"] * corridors["F_corridor"])
    return sources, corridors


def classify_objects(
    frame: pd.DataFrame, id_column: str, f_column: str, threshold: float = 0.8
):
    """Select high A from all objects and high F from the positive-F inventory."""
    result = frame.copy()
    ids = result[id_column].astype(str)
    if not ids.is_unique:
        raise ValueError("Object IDs must be unique")
    ranked = result.assign(_id=ids, _numeric_id=pd.to_numeric(ids, errors="coerce"))
    positive = ranked.loc[ranked[f_column] > 0]
    high = {}
    for name, values, field in (("A", ranked, "A_weight"), ("F", positive, f_column)):
        count = int(np.ceil((1.0 - threshold) * len(values)))
        selected = values.sort_values(
            [field, "_numeric_id", "_id"], ascending=[False, True, True], kind="stable"
        ).head(count)
        high[name] = ids.isin(selected["_id"])
    a, f = high["A"], high["F"]
    result["high_A"] = a
    result["high_F"] = f
    result["AF_type"] = np.select(
        [a & f, a & ~f, ~a & f],
        ["highA_highF", "highA_lowF", "lowA_highF"],
        default="lowA_lowF",
    )
    return result
