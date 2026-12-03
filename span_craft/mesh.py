"""Strategic least-cost connectors, junction validation and network metrics."""

from __future__ import annotations

import math
from collections import defaultdict

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import xy
from rasterio.warp import Resampling, reproject
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points, substring
from skimage.graph import route_through_array

from .restoration import LCP_BUFFERS_M, clipped_window, electrode

DEMAND_BUFFER_M = 1000.0


CENTRAL_QUALITY_QUANTILE = 0.60


CENTRAL_QUALITY_PENALTY = 8.0


def normalized_pair(left: int, right: int) -> tuple[int, int]:
    return (min(int(left), int(right)), max(int(left), int(right)))


def _aligned_quality(source, window, transform, shape, target_crs):
    """Reproject DEM/NDVI arrays onto the local resistance grid."""
    destination = np.full(shape, np.nan, dtype=np.float32)
    reproject(
        source=rasterio.band(source, 1),
        destination=destination,
        src_transform=source.transform,
        src_crs=source.crs,
        src_nodata=source.nodata,
        dst_transform=transform,
        dst_crs=target_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )
    return destination


def _central_quality_thresholds(
    resistance_source, central_geometry, dem_source, ndvi_source
):
    """Return P60 thresholds computed from valid cells inside zone III."""
    window = clipped_window(
        central_geometry.bounds,
        resistance_source.transform,
        resistance_source.width,
        resistance_source.height,
    )
    transform = resistance_source.window_transform(window)
    shape_ = (int(window.height), int(window.width))
    dem = _aligned_quality(dem_source, window, transform, shape_, resistance_source.crs)
    ndvi = _aligned_quality(
        ndvi_source, window, transform, shape_, resistance_source.crs
    )
    inside = geometry_mask(
        [central_geometry.__geo_interface__],
        out_shape=shape_,
        transform=transform,
        invert=True,
        all_touched=True,
    )
    valid = inside & np.isfinite(dem) & np.isfinite(ndvi)
    if int(valid.sum()) < 100:
        raise RuntimeError(
            "insufficient valid DEM/NDVI cells in central management zone"
        )
    return {
        "dem_p60_m": float(np.nanquantile(dem[valid], CENTRAL_QUALITY_QUANTILE)),
        "ndvi_p60_x1e4": float(np.nanquantile(ndvi[valid], CENTRAL_QUALITY_QUANTILE)),
    }


def solve_lcp(
    start_geometry,
    end_geometry,
    resistance_source,
    central_geometry=None,
    dem_source=None,
    ndvi_source=None,
    quality_thresholds=None,
    *,
    max_detour: float,
) -> dict:
    endpoint_start, endpoint_end = nearest_points(start_geometry, end_geometry)
    straight = LineString([endpoint_start, endpoint_end])
    last_error = ""
    cell_size = abs(float(resistance_source.transform.a))
    central_active = bool(
        central_geometry is not None and straight.intersects(central_geometry)
    )
    if central_active and (dem_source is None or ndvi_source is None):
        raise ValueError("central-constrained LCP requires DEM and NDVI sources")
    if central_active and quality_thresholds is None:
        quality_thresholds = _central_quality_thresholds(
            resistance_source,
            central_geometry,
            dem_source,
            ndvi_source,
        )
    for buffer_m in LCP_BUFFERS_M:
        try:
            corridor = straight.buffer(buffer_m, cap_style=1, join_style=1)
            window = clipped_window(
                corridor.bounds,
                resistance_source.transform,
                resistance_source.width,
                resistance_source.height,
            )
            local_transform = resistance_source.window_transform(window)
            masked = resistance_source.read(1, window=window, masked=True).astype(
                np.float64
            )
            resistance = np.asarray(np.ma.getdata(masked), dtype=np.float64)
            inside = geometry_mask(
                [corridor.__geo_interface__],
                out_shape=resistance.shape,
                transform=local_transform,
                invert=True,
                all_touched=True,
            )
            base_valid = (
                ~np.ma.getmaskarray(masked)
                & np.isfinite(resistance)
                & (resistance > 0)
                & inside
            )
            central_mask = np.zeros(resistance.shape, dtype=bool)
            quality_ok = np.ones(resistance.shape, dtype=bool)
            quality_mode = "not_applicable"
            if central_active:
                central_mask = geometry_mask(
                    [central_geometry.__geo_interface__],
                    out_shape=resistance.shape,
                    transform=local_transform,
                    invert=True,
                    all_touched=True,
                )
                dem = _aligned_quality(
                    dem_source,
                    window,
                    local_transform,
                    resistance.shape,
                    resistance_source.crs,
                )
                ndvi = _aligned_quality(
                    ndvi_source,
                    window,
                    local_transform,
                    resistance.shape,
                    resistance_source.crs,
                )
                quality_ok = (
                    np.isfinite(dem)
                    & np.isfinite(ndvi)
                    & (dem >= quality_thresholds["dem_p60_m"])
                    & (ndvi >= quality_thresholds["ndvi_p60_x1e4"])
                )
                quality_mode = "hard"
            valid = base_valid & (~central_mask | quality_ok)
            start_area = geometry_mask(
                [start_geometry.__geo_interface__],
                out_shape=resistance.shape,
                transform=local_transform,
                invert=True,
                all_touched=True,
            )
            end_area = geometry_mask(
                [end_geometry.__geo_interface__],
                out_shape=resistance.shape,
                transform=local_transform,
                invert=True,
                all_touched=True,
            )
            start = electrode(
                valid & start_area,
                (endpoint_start.x, endpoint_start.y),
                local_transform,
            )
            end = electrode(
                valid & end_area,
                (endpoint_end.x, endpoint_end.y),
                local_transform,
            )
            if start is None:
                start = electrode(
                    base_valid & start_area,
                    (endpoint_start.x, endpoint_start.y),
                    local_transform,
                )
            if end is None:
                end = electrode(
                    base_valid & end_area,
                    (endpoint_end.x, endpoint_end.y),
                    local_transform,
                )
            if start is None or end is None:
                raise RuntimeError("source electrode missing")
            try:
                route, path_cost = route_through_array(
                    np.where(valid, resistance, np.inf),
                    start,
                    end,
                    fully_connected=True,
                    geometric=True,
                )
            except Exception:
                if not central_active:
                    raise
                # A source polygon can touch the central management zone at a
                # low-quality edge cell.  Retain the real resistance surface,
                # but apply a transparent penalty to low-quality central cells
                # rather than silently drawing a disconnected planning line.
                quality_mode = "penalized_fallback"
                cost = np.where(base_valid, resistance, np.inf)
                low_quality = central_mask & ~quality_ok & base_valid
                cost[low_quality] *= CENTRAL_QUALITY_PENALTY
                route, path_cost = route_through_array(
                    cost,
                    start,
                    end,
                    fully_connected=True,
                    geometric=True,
                )
            route = np.asarray(route, dtype=np.int32)
            xs, ys = xy(local_transform, route[:, 0], route[:, 1], offset="center")
            geometry = LineString(zip(xs, ys))
            rr, cc = route[:, 0], route[:, 1]
            values = resistance[rr, cc]
            detour = float(geometry.length / max(straight.length, 1.0))
            if detour > max_detour:
                raise RuntimeError(f"extreme detour {detour:.3f}")
            return {
                "status": "PASS",
                "failure_reason": "",
                "buffer_m": float(buffer_m),
                "path_cost_resistance_km": float(path_cost * cell_size / 1000.0),
                "length_km": float(geometry.length / 1000.0),
                "mean_route_resistance": float(values.mean()),
                "max_route_resistance": float(values.max()),
                "detour_ratio": detour,
                "geometry": geometry,
                "central_constrained": int(central_active),
                "central_quality_mode": quality_mode,
                "central_quality_share": float(
                    (quality_ok[rr, cc] | ~central_mask[rr, cc]).mean()
                )
                if central_active
                else 1.0,
                "central_dem_p60_m": float(quality_thresholds["dem_p60_m"])
                if central_active
                else math.nan,
                "central_ndvi_p60_x1e4": float(quality_thresholds["ndvi_p60_x1e4"])
                if central_active
                else math.nan,
            }
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
    raise RuntimeError(f"No defensible LCP: {last_error}")


def solve_restoration_lcp(
    start_geometry,
    end_geometry,
    resistance_source,
    boundary_geometry,
    demand_geometry,
    central_geometry=None,
    dem_source=None,
    ndvi_source=None,
    quality_thresholds=None,
    *,
    max_detour: float,
) -> dict:
    """Solve a gap-penalized restoration corridor across the central plain.

    The observed natural-surface raster is discontinuous between the NW and E
    source systems, so a conventional LCP cannot exist there.  This solver
    keeps every observed resistance value unchanged and assigns formerly
    unavailable in-boundary cells a conservative restoration penalty.  The
    resulting line is therefore explicitly a *restoration-required* LCP, not
    an existing natural corridor.  Demand-domain cells receive an additional
    penalty; nodes remain prohibited within their 1-km exclusion buffers.
    """
    endpoint_start, endpoint_end = nearest_points(start_geometry, end_geometry)
    straight = LineString([endpoint_start, endpoint_end])
    cell_size = abs(float(resistance_source.transform.a))
    last_error = ""
    central_active = bool(
        central_geometry is not None and straight.intersects(central_geometry)
    )
    if central_active and (dem_source is None or ndvi_source is None):
        raise ValueError(
            "central-constrained restoration LCP requires DEM and NDVI sources"
        )
    if central_active and quality_thresholds is None:
        quality_thresholds = _central_quality_thresholds(
            resistance_source,
            central_geometry,
            dem_source,
            ndvi_source,
        )
    for buffer_m in LCP_BUFFERS_M:
        try:
            corridor = straight.buffer(buffer_m, cap_style=1, join_style=1)
            window = clipped_window(
                corridor.bounds,
                resistance_source.transform,
                resistance_source.width,
                resistance_source.height,
            )
            local_transform = resistance_source.window_transform(window)
            masked = resistance_source.read(1, window=window, masked=True).astype(
                np.float64
            )
            resistance = np.asarray(np.ma.getdata(masked), dtype=np.float64)
            in_corridor = geometry_mask(
                [corridor.__geo_interface__],
                out_shape=resistance.shape,
                transform=local_transform,
                invert=True,
                all_touched=True,
            )
            in_boundary = geometry_mask(
                [boundary_geometry.__geo_interface__],
                out_shape=resistance.shape,
                transform=local_transform,
                invert=True,
                all_touched=True,
            )
            allowed = in_corridor & in_boundary
            observed = (
                ~np.ma.getmaskarray(masked)
                & np.isfinite(resistance)
                & (resistance > 0)
                & allowed
            )
            if not observed.any():
                raise RuntimeError("no observed resistance cells in restoration window")
            observed_values = resistance[observed]
            restoration_penalty = float(np.quantile(observed_values, 0.95) * 12.0)
            cost = np.full(resistance.shape, np.inf, dtype=np.float64)
            cost[allowed] = restoration_penalty
            cost[observed] = resistance[observed]
            central_mask = np.zeros(resistance.shape, dtype=bool)
            quality_ok = np.ones(resistance.shape, dtype=bool)
            quality_mode = "not_applicable"
            if central_active:
                central_mask = geometry_mask(
                    [central_geometry.__geo_interface__],
                    out_shape=resistance.shape,
                    transform=local_transform,
                    invert=True,
                    all_touched=True,
                )
                dem = _aligned_quality(
                    dem_source,
                    window,
                    local_transform,
                    resistance.shape,
                    resistance_source.crs,
                )
                ndvi = _aligned_quality(
                    ndvi_source,
                    window,
                    local_transform,
                    resistance.shape,
                    resistance_source.crs,
                )
                quality_ok = (
                    np.isfinite(dem)
                    & np.isfinite(ndvi)
                    & (dem >= quality_thresholds["dem_p60_m"])
                    & (ndvi >= quality_thresholds["ndvi_p60_x1e4"])
                )
                low_quality = central_mask & ~quality_ok & allowed
                cost[low_quality] *= CENTRAL_QUALITY_PENALTY
                quality_mode = "penalized"
            demand_mask = (
                geometry_mask(
                    [demand_geometry.__geo_interface__],
                    out_shape=resistance.shape,
                    transform=local_transform,
                    invert=True,
                    all_touched=True,
                )
                & allowed
            )
            cost[demand_mask] *= 2.5
            start_mask = allowed & geometry_mask(
                [start_geometry.__geo_interface__],
                out_shape=resistance.shape,
                transform=local_transform,
                invert=True,
                all_touched=True,
            )
            end_mask = allowed & geometry_mask(
                [end_geometry.__geo_interface__],
                out_shape=resistance.shape,
                transform=local_transform,
                invert=True,
                all_touched=True,
            )
            start = electrode(
                start_mask, (endpoint_start.x, endpoint_start.y), local_transform
            )
            end = electrode(end_mask, (endpoint_end.x, endpoint_end.y), local_transform)
            if start is None or end is None:
                raise RuntimeError("restoration endpoint missing")
            route, path_cost = route_through_array(
                cost,
                start,
                end,
                fully_connected=True,
                geometric=True,
            )
            route = np.asarray(route, dtype=np.int32)
            xs, ys = xy(local_transform, route[:, 0], route[:, 1], offset="center")
            geometry = LineString(zip(xs, ys))
            rr, cc = route[:, 0], route[:, 1]
            detour = float(geometry.length / max(straight.length, 1.0))
            if detour > max_detour:
                raise RuntimeError(f"extreme restoration detour {detour:.3f}")
            gap_share = float((~observed[rr, cc]).mean())
            demand_share = float(demand_mask[rr, cc].mean())
            return {
                "status": "PASS",
                "failure_reason": "",
                "buffer_m": float(buffer_m),
                "path_cost_resistance_km": float(path_cost * cell_size / 1000.0),
                "length_km": float(geometry.length / 1000.0),
                "mean_route_resistance": float(cost[rr, cc].mean()),
                "max_route_resistance": float(cost[rr, cc].max()),
                "detour_ratio": detour,
                "geometry": geometry,
                "restoration_gap_share": gap_share,
                "demand_crossing_share": demand_share,
                "restoration_penalty": restoration_penalty,
                "central_constrained": int(central_active),
                "central_quality_mode": quality_mode,
                "central_quality_share": float(
                    (quality_ok[rr, cc] | ~central_mask[rr, cc]).mean()
                )
                if central_active
                else 1.0,
                "central_dem_p60_m": float(quality_thresholds["dem_p60_m"])
                if central_active
                else math.nan,
                "central_ndvi_p60_x1e4": float(quality_thresholds["ndvi_p60_x1e4"])
                if central_active
                else math.nan,
            }
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
    raise RuntimeError(f"No restoration LCP: {last_error}")


def pair_af_type(
    left: int, right: int, source_lookup: pd.DataFrame, baseline_ids: set[int]
) -> str:
    if left not in baseline_ids or right not in baseline_ids:
        return "NW_recovery"
    left_type = str(source_lookup.at[left, "AF_type_P80"])
    right_type = str(source_lookup.at[right, "AF_type_P80"])
    has_high_a = "highA" in left_type or "highA" in right_type
    has_high_f = "highF" in left_type or "highF" in right_type
    return f"{'highA' if has_high_a else 'lowA'}_{'highF' if has_high_f else 'lowF'}"


def build_c2_edges(
    data: dict,
    resistance_path,
    dem_path,
    ndvi_path,
    *,
    max_detour: float,
) -> gpd.GeoDataFrame:
    source_lookup = data["expanded"].set_index("source_id")
    baseline_ids = set(data["sources"].source_id.astype(int))
    boundary_union = data["boundary"].geometry.union_all()
    demand_union = data["demand"].geometry.union_all()
    records = []
    for row in data["baseline"].itertuples():
        records.append(
            {
                "edge_id": f"G0_{int(row.network_edge_id):04d}",
                "from_id": int(row.from_id),
                "to_id": int(row.to_id),
                "origin": "G0_existing",
                "new_flag": 0,
                "resistance": float(row.path_cost_resistance_km),
                "length_km": float(row.length_km),
                "af_type": str(row.AF_type_P80),
                "geometry": row.geometry,
            }
        )
    for row in data["recovery"].itertuples():
        records.append(
            {
                "edge_id": str(row.restoration_edge_id),
                "from_id": int(row.from_id),
                "to_id": int(row.to_id),
                "origin": "NW_recovery_LCP",
                "new_flag": 1,
                "resistance": float(row.path_cost_resistance_km),
                "length_km": float(row.length_km),
                "af_type": "NW_recovery",
                "geometry": row.geometry,
            }
        )
    central_geometry = data["central_geometry"]
    with (
        rasterio.open(resistance_path) as resistance_source,
        rasterio.open(dem_path) as dem_source,
        rasterio.open(ndvi_path) as ndvi_source,
    ):
        quality_thresholds = _central_quality_thresholds(
            resistance_source,
            central_geometry,
            dem_source,
            ndvi_source,
        )
        for connector in data["connector_specs"]:
            edge_id = connector["edge_id"]
            left, right = connector["from_id"], connector["to_id"]
            explicit_type = connector.get("af_type")
            start_geometry = source_lookup.at[left, "geometry"]
            end_geometry = source_lookup.at[right, "geometry"]
            central_active = bool(
                LineString(
                    [
                        nearest_points(start_geometry, end_geometry)[0],
                        nearest_points(start_geometry, end_geometry)[1],
                    ]
                ).intersects(central_geometry)
            )
            if connector.get("requires_restoration", False):
                solved = solve_restoration_lcp(
                    start_geometry,
                    end_geometry,
                    resistance_source,
                    boundary_union,
                    demand_union,
                    central_geometry=central_geometry,
                    dem_source=dem_source,
                    ndvi_source=ndvi_source,
                    quality_thresholds=quality_thresholds,
                    max_detour=max_detour,
                )
                route_model = "restoration_required_LCP"
            else:
                solved = solve_lcp(
                    start_geometry,
                    end_geometry,
                    resistance_source,
                    central_geometry=central_geometry if central_active else None,
                    dem_source=dem_source if central_active else None,
                    ndvi_source=ndvi_source if central_active else None,
                    quality_thresholds=quality_thresholds if central_active else None,
                    max_detour=max_detour,
                )
                route_model = "natural_surface_LCP"
            records.append(
                {
                    "edge_id": edge_id,
                    "from_id": int(left),
                    "to_id": int(right),
                    "origin": "strategic_LCP",
                    "new_flag": 1,
                    "resistance": solved["path_cost_resistance_km"],
                    "length_km": solved["length_km"],
                    "af_type": explicit_type
                    or pair_af_type(left, right, source_lookup, baseline_ids),
                    "buffer_m": solved["buffer_m"],
                    "detour": solved["detour_ratio"],
                    "mean_res": solved["mean_route_resistance"],
                    "route_model": route_model,
                    "restoration_gap_share": solved.get("restoration_gap_share", 0.0),
                    "demand_crossing_share": solved.get("demand_crossing_share", 0.0),
                    "central_constrained": solved.get("central_constrained", 0),
                    "central_quality_mode": solved.get(
                        "central_quality_mode", "not_applicable"
                    ),
                    "central_quality_share": solved.get("central_quality_share", 1.0),
                    "central_dem_p60_m": solved.get("central_dem_p60_m", math.nan),
                    "central_ndvi_p60_x1e4": solved.get(
                        "central_ndvi_p60_x1e4", math.nan
                    ),
                    "geometry": solved["geometry"],
                }
            )
    result = gpd.GeoDataFrame(records, geometry="geometry", crs=data["expanded"].crs)
    if (
        result[["from_id", "to_id"]]
        .apply(lambda r: normalized_pair(*r), axis=1)
        .duplicated()
        .any()
    ):
        raise AssertionError("Duplicate C2 source-pair edge")
    return result


def graph_from_edges(nodes: pd.DataFrame, edges: gpd.GeoDataFrame) -> nx.Graph:
    graph = nx.Graph()
    for row in nodes.itertuples():
        graph.add_node(
            int(row.source_id),
            area=float(getattr(row, "area_km2", 0.0) or 0.0),
            F=float(getattr(row, "F_source", 0.0) or 0.0)
            if np.isfinite(float(getattr(row, "F_source", np.nan)))
            else 0.0,
            A=float(getattr(row, "A_weight", 0.0) or 0.0)
            if np.isfinite(float(getattr(row, "A_weight", np.nan)))
            else 0.0,
        )
    for row in edges.itertuples():
        graph.add_edge(
            int(row.from_id),
            int(row.to_id),
            resistance=max(float(row.resistance), 1e-9),
            length_km=max(float(row.length_km), 1e-9),
            edge_id=str(row.edge_id),
            origin=str(row.origin),
            geometry=row.geometry,
        )
    return graph


def region_sets(data: dict) -> dict[str, set[int]]:
    frame = data["source_points"]
    return {
        region: set(frame.loc[frame.region.eq(region), "source_id"].astype(int))
        for region in data["portals"]
    }


def trace_routes(graph: nx.Graph, data: dict) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    regions = region_sets(data)
    edge_routes: dict[tuple[int, int], list[str]] = defaultdict(list)
    route_records = []
    for route_id, left_region, right_region in data["region_pairs"]:
        working = graph.copy()
        for other in set(regions) - {left_region, right_region}:
            working.remove_nodes_from(
                regions[other]
                - {data["portals"][left_region], data["portals"][right_region]}
            )
        path = nx.shortest_path(
            working,
            data["portals"][left_region],
            data["portals"][right_region],
            weight="resistance",
        )
        cost = nx.path_weight(working, path, weight="resistance")
        for left, right in zip(path[:-1], path[1:]):
            edge_routes[normalized_pair(left, right)].append(route_id)
        route_records.append(
            {
                "route_id": route_id,
                "region_pair": f"{left_region}-{right_region}",
                "from_region": left_region,
                "to_region": right_region,
                "from_portal": data["portals"][left_region],
                "to_portal": data["portals"][right_region],
                "node_count": len(path),
                "resistance_cost": float(cost),
                "path_nodes": ";".join(map(str, path)),
            }
        )
    records = []
    for (left, right), route_ids in edge_routes.items():
        attrs = graph[left][right]
        records.append(
            {
                "segment_id": str(attrs["edge_id"]),
                "from_id": left,
                "to_id": right,
                "route_ids": ";".join(sorted(route_ids)),
                "region_pair": ";".join(
                    row["region_pair"]
                    for row in route_records
                    if row["route_id"] in route_ids
                ),
                "shared_count": len(route_ids),
                "origin": attrs["origin"],
                "new_flag": int(attrs["origin"] != "G0_existing"),
                "resistance": float(attrs["resistance"]),
                "length_km": float(attrs["length_km"]),
                "geometry": attrs["geometry"],
            }
        )
    frame = gpd.GeoDataFrame(records, geometry="geometry", crs=data["expanded"].crs)
    return frame, pd.DataFrame(route_records)


def validate_junctions(
    data: dict,
    c2_edges: gpd.GeoDataFrame,
    resistance_path,
    natural_path,
    dem_path,
    ndvi_path,
) -> gpd.GeoDataFrame:
    demand_union = data["demand"].geometry.union_all()
    edge_lookup = {
        normalized_pair(row.from_id, row.to_id): row for row in c2_edges.itertuples()
    }
    records = []
    central_geometry = data["central_geometry"]
    with (
        rasterio.open(resistance_path) as resistance_ds,
        rasterio.open(natural_path) as natural_ds,
        rasterio.open(dem_path) as dem_ds,
        rasterio.open(ndvi_path) as ndvi_ds,
    ):
        resistance = resistance_ds.read(1)
        natural = natural_ds.read(1) > 0
        quality_thresholds = _central_quality_thresholds(
            resistance_ds,
            central_geometry,
            dem_ds,
            ndvi_ds,
        )
        for spec in data["junction_specs"]:
            point = Point(*spec["point"])
            left = edge_lookup[normalized_pair(*spec["edge_a"])]
            right = None
            if spec.get("edge_b"):
                right = edge_lookup[normalized_pair(*spec["edge_b"])]
            # Snap to the exact two-line intersection; the audited coordinate is
            # retained only as a deterministic tie-breaker.
            if right is not None:
                intersection = left.geometry.intersection(right.geometry)
                candidates = []
                if intersection.geom_type == "Point":
                    candidates = [intersection]
                elif intersection.geom_type == "MultiPoint":
                    candidates = list(intersection.geoms)
                elif intersection.geom_type in ("LineString", "MultiLineString"):
                    candidates = [intersection.interpolate(0.5, normalized=True)]
                if candidates:
                    point = min(candidates, key=lambda item: item.distance(point))
            else:
                point = left.geometry.interpolate(left.geometry.project(point))
            row, col = resistance_ds.index(point.x, point.y)
            demand_distance = float(point.distance(demand_union))
            if demand_distance < DEMAND_BUFFER_M:
                raise AssertionError(
                    f"Junction {spec['junction_id']} violates demand buffer"
                )
            value = float(resistance[row, col])
            if not np.isfinite(value) or value <= 0:
                raise AssertionError(
                    f"Junction {spec['junction_id']} is outside valid resistance"
                )
            dem_value = float(list(dem_ds.sample([(point.x, point.y)]))[0][0])
            # Sample NDVI in the coordinate system of its source raster.
            from pyproj import Transformer

            x_ndvi, y_ndvi = Transformer.from_crs(
                resistance_ds.crs, ndvi_ds.crs, always_xy=True
            ).transform(point.x, point.y)
            ndvi_value = float(list(ndvi_ds.sample([(x_ndvi, y_ndvi)]))[0][0])
            quality_ok = True
            if central_geometry.contains(point):
                quality_ok = bool(
                    dem_value >= quality_thresholds["dem_p60_m"]
                    and ndvi_value >= quality_thresholds["ndvi_p60_x1e4"]
                )
                if not quality_ok:
                    raise AssertionError(
                        f"Central junction {spec['junction_id']} fails DEM/NDVI P60"
                    )
            records.append(
                {
                    "node_id": int(spec["junction_id"]),
                    "node_type": "stepping_junction",
                    "node_level": spec.get("node_level", "secondary"),
                    "node_name": spec["name"],
                    "source_id": -1,
                    "demand_dist_km": demand_distance / 1000.0,
                    "resistance": value,
                    "natural_cell": int(natural[row, col]),
                    "dem_m": dem_value,
                    "ndvi_x1e4": ndvi_value,
                    "central_quality_ok": int(quality_ok),
                    "central_dem_p60_m": quality_thresholds["dem_p60_m"],
                    "central_ndvi_p60_x1e4": quality_thresholds["ndvi_p60_x1e4"],
                    "edge_a": f"{normalized_pair(*spec['edge_a'])[0]}-{normalized_pair(*spec['edge_a'])[1]}",
                    "edge_b": f"{normalized_pair(*spec['edge_b'])[0]}-{normalized_pair(*spec['edge_b'])[1]}"
                    if spec.get("edge_b")
                    else "",
                    "geometry": point,
                }
            )
    # Check portal locations at the source representative points.
    point_lookup = data["source_points"].set_index("source_id")
    for region, source_id in data["portals"].items():
        point = point_lookup.at[source_id, "geometry"]
        distance = float(point.distance(demand_union))
        if distance < DEMAND_BUFFER_M:
            raise AssertionError(f"Portal {region} violates demand buffer")
        records.append(
            {
                "node_id": int(source_id),
                "node_type": "boundary_gateway",
                "node_level": "primary",
                "node_name": f"{region} gateway",
                "source_id": int(source_id),
                "demand_dist_km": distance / 1000.0,
                "resistance": math.nan,
                "natural_cell": 1,
                "edge_a": "",
                "edge_b": "",
                "geometry": point,
            }
        )
    result = gpd.GeoDataFrame(records, geometry="geometry", crs=c2_edges.crs)
    return result


def split_edges_at_junctions(
    c2_edges: gpd.GeoDataFrame,
    junctions: gpd.GeoDataFrame,
    enabled_junction_ids: set[int] | None = None,
) -> gpd.GeoDataFrame:
    if enabled_junction_ids is None:
        enabled_junction_ids = set(
            junctions.loc[
                junctions.node_type.eq("stepping_junction"), "node_id"
            ].astype(int)
        )
    split_map: dict[tuple[int, int], list[tuple[int, Point]]] = defaultdict(list)
    for row in junctions[
        junctions.node_id.astype(int).isin(enabled_junction_ids)
    ].itertuples():
        for edge_text in (row.edge_a, row.edge_b):
            if edge_text:
                left, right = map(int, edge_text.split("-"))
                split_map[normalized_pair(left, right)].append(
                    (int(row.node_id), row.geometry)
                )
    records = []
    for row in c2_edges.itertuples():
        pair = normalized_pair(row.from_id, row.to_id)
        points = split_map.get(pair, [])
        if not points:
            records.append(row._asdict())
            continue
        line = row.geometry
        ordered = sorted(
            [(line.project(point), node_id, point) for node_id, point in points],
            key=lambda item: item[0],
        )
        positions = [(0.0, int(row.from_id))]
        positions.extend((distance, node_id) for distance, node_id, _ in ordered)
        positions.append((line.length, int(row.to_id)))
        for number, ((start_d, start_id), (end_d, end_id)) in enumerate(
            zip(positions[:-1], positions[1:]), 1
        ):
            geometry = substring(line, start_d, end_d)
            share = geometry.length / max(line.length, 1e-9)
            record = {
                "edge_id": f"{row.edge_id}_S{number}",
                "parent_edge": str(row.edge_id),
                "from_id": int(start_id),
                "to_id": int(end_id),
                "origin": str(row.origin),
                "new_flag": int(row.new_flag),
                "resistance": max(float(row.resistance) * share, 1e-9),
                "length_km": float(geometry.length / 1000.0),
                "af_type": str(row.af_type),
                "geometry": geometry,
            }
            records.append(record)
    result = gpd.GeoDataFrame(records, geometry="geometry", crs=c2_edges.crs)
    return result


def scenario_nodes(
    data: dict, junctions: gpd.GeoDataFrame, include_junctions: bool
) -> pd.DataFrame:
    fields = ["source_id", "area_km2", "A_weight", "F_source", "geometry"]
    result = data["expanded"][fields].copy()
    if include_junctions:
        current = junctions[junctions.node_type.eq("stepping_junction")].copy()
        additions = gpd.GeoDataFrame(
            {
                "source_id": current.node_id.astype(int).to_numpy(),
                "area_km2": np.zeros(len(current), dtype=float),
                "A_weight": np.zeros(len(current), dtype=float),
                "F_source": np.zeros(len(current), dtype=float),
                "geometry": current.geometry.to_numpy(),
            },
            geometry="geometry",
            crs=result.crs,
        )
        result = pd.concat([result, additions], ignore_index=True)
        result = gpd.GeoDataFrame(result, geometry="geometry", crs=data["expanded"].crs)
    return result


def probability_connectivity(graph: nx.Graph, mass_field: str, decay: float) -> float:
    ids = list(graph.nodes)
    masses = np.asarray(
        [max(float(graph.nodes[node].get(mass_field, 0.0)), 0.0) for node in ids]
    )
    total = masses.sum()
    if total <= 0:
        return math.nan
    index = {node: position for position, node in enumerate(ids)}
    numerator = 0.0
    for source, lengths in nx.all_pairs_dijkstra_path_length(
        graph, weight="resistance"
    ):
        i = index[source]
        if masses[i] <= 0:
            continue
        for target, distance in lengths.items():
            j = index[target]
            if masses[j] > 0:
                numerator += masses[i] * masses[j] * math.exp(-float(distance) / decay)
    return float(numerator / (total * total))


def mean_effective_conductance(graph: nx.Graph, source_ids: list[int]) -> float:
    values = []
    for component in nx.connected_components(graph):
        component_sources = [node for node in component if node in source_ids]
        if len(component_sources) < 2:
            continue
        nodes = list(component)
        index = {node: i for i, node in enumerate(nodes)}
        laplacian = np.zeros((len(nodes), len(nodes)), dtype=float)
        for left, right, attrs in graph.subgraph(component).edges(data=True):
            conductance = 1.0 / max(float(attrs["resistance"]), 1e-9)
            i, j = index[left], index[right]
            laplacian[i, i] += conductance
            laplacian[j, j] += conductance
            laplacian[i, j] -= conductance
            laplacian[j, i] -= conductance
        inverse = np.linalg.pinv(laplacian, rcond=1e-10)
        for pos, left in enumerate(component_sources):
            i = index[left]
            for right in component_sources[pos + 1 :]:
                j = index[right]
                resistance = inverse[i, i] + inverse[j, j] - 2.0 * inverse[i, j]
                if resistance > 0:
                    values.append(1.0 / resistance)
    total_pairs = len(source_ids) * (len(source_ids) - 1) / 2.0
    return float(np.sum(values) / max(total_pairs, 1.0))


def legal_region_routes(
    graph: nx.Graph, data: dict
) -> tuple[int, float, dict[str, float]]:
    regions = region_sets(data)
    reached = 0
    costs = {}
    for route_id, left_region, right_region in data["region_pairs"]:
        if (
            data["portals"][left_region] not in graph
            or data["portals"][right_region] not in graph
        ):
            costs[route_id] = math.nan
            continue
        working = graph.copy()
        for other in set(regions) - {left_region, right_region}:
            working.remove_nodes_from(
                regions[other]
                - {data["portals"][left_region], data["portals"][right_region]}
            )
        try:
            value = nx.shortest_path_length(
                working,
                data["portals"][left_region],
                data["portals"][right_region],
                weight="resistance",
            )
            costs[route_id] = float(value)
            reached += 1
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            costs[route_id] = math.nan
    finite = [value for value in costs.values() if np.isfinite(value)]
    return reached, float(np.mean(finite)) if finite else math.nan, costs


def lowA_highF_access(graph: nx.Graph, observed: pd.DataFrame) -> float:
    origins = (
        observed[observed.AF_type_P80.astype(str).eq("lowA_highF")]
        .source_id.astype(int)
        .tolist()
    )
    targets = set(
        observed[
            observed.AF_type_P80.astype(str).str.startswith("highA")
        ].source_id.astype(int)
    )
    values = []
    for source in origins:
        if source not in graph:
            continue
        lengths = nx.single_source_dijkstra_path_length(
            graph, source, weight="resistance"
        )
        reachable = [lengths[target] for target in targets if target in lengths]
        if reachable:
            values.append(min(reachable))
    return float(np.mean(values)) if values else math.nan


def graph_metrics(name: str, graph: nx.Graph, data: dict, *, decay: float) -> dict:
    source_ids = data["expanded"].source_id.astype(int).tolist()
    reached, mean_region_cost, route_costs = legal_region_routes(graph, data)
    components = nx.number_connected_components(graph)
    record = {
        "scenario": name,
        "node_count": graph.number_of_nodes(),
        "source_count": len(set(graph) & set(source_ids)),
        "junction_count": len(set(graph) - set(source_ids)),
        "edge_count": graph.number_of_edges(),
        "component_count": components,
        "cycle_rank": graph.number_of_edges() - graph.number_of_nodes() + components,
        "region_pairs_reached": reached,
        "mean_region_cost": mean_region_cost,
        "structural_PC": probability_connectivity(graph, "area", decay),
        "functional_PC": probability_connectivity(graph, "F", decay),
        "effective_conductance": mean_effective_conductance(graph, source_ids),
        "lowA_highF_access_cost": lowA_highF_access(graph, data["sources"]),
    }
    record.update({f"{key}_cost": value for key, value in route_costs.items()})
    return record


def edge_attack_scores(
    graph: nx.Graph, observed_sources: pd.DataFrame
) -> dict[str, dict]:
    structural = nx.edge_betweenness_centrality(
        graph, weight="resistance", normalized=True
    )
    high_f = (
        observed_sources.nlargest(max(8, len(observed_sources) // 5), "F_source")
        .source_id.astype(int)
        .tolist()
    )
    high_a = (
        observed_sources.nlargest(max(8, len(observed_sources) // 5), "A_weight")
        .source_id.astype(int)
        .tolist()
    )
    high_f = [node for node in high_f if node in graph]
    high_a = [node for node in high_a if node in graph]
    functional = nx.edge_betweenness_centrality_subset(
        graph, sources=high_f, targets=high_a, normalized=True, weight="resistance"
    )
    keys = [normalized_pair(*edge) for edge in graph.edges]
    structural = {
        normalized_pair(*key): float(value) for key, value in structural.items()
    }
    functional = {
        normalized_pair(*key): float(value) for key, value in functional.items()
    }
    max_s = max(structural.values()) if structural else 1.0
    max_f = max(functional.values()) if functional else 1.0
    dual = {
        edge: math.sqrt(
            structural.get(edge, 0.0)
            / max(max_s, 1e-12)
            * functional.get(edge, 0.0)
            / max(max_f, 1e-12)
        )
        for edge in keys
    }
    return {"structural": structural, "functional": functional, "dual": dual}
