"""Northwest source restoration and least-cost links to the baseline network."""

from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import geometry_mask, shapes
from rasterio.transform import xy
from rasterio.windows import Window, from_bounds
from scipy import ndimage
from scipy.spatial import cKDTree
from shapely.geometry import LineString, shape
from shapely.ops import nearest_points
from skimage.graph import route_through_array

MIN_PATCH_CELLS = 500


PRIMARY_SCORE_QUANTILE = 0.20


SENSITIVITY_QUANTILES = (0.50, 0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10)


NEAREST_BASELINE_CANDIDATES = 6


LCP_BUFFERS_M = (5000, 10000, 20000, 30000, 40000, 60000, 80000, 120000, 160000)


def global_natural_scores(source_rasters) -> np.ndarray:
    values = []
    with (
        rasterio.open(source_rasters["E"]) as score_ds,
        rasterio.open(source_rasters["natural"]) as natural_ds,
    ):
        for _, window in score_ds.block_windows(1):
            score = score_ds.read(1, window=window)
            natural = natural_ds.read(1, window=window)
            valid = (natural > 0) & np.isfinite(score)
            if score_ds.nodata is not None:
                valid &= score != score_ds.nodata
            if valid.any():
                values.append(score[valid].astype("float32", copy=False))
    if not values:
        raise ValueError("No valid E values under the natural hard constraint")
    return np.concatenate(values)


def source_expansion_sensitivity(
    zone: gpd.GeoDataFrame,
    source_rasters,
    *,
    first_source_id: int,
):
    with rasterio.open(source_rasters["E"]) as reference:
        zone = zone.to_crs(reference.crs)
        target_area = zone.geometry.union_all()
        if target_area.is_empty:
            raise ValueError("The supplied restoration zone is empty")
        crs = reference.crs
        cell_area = abs(reference.transform.a * reference.transform.e) / 1_000_000.0
        raw_window = from_bounds(*zone.total_bounds, transform=reference.transform)
        window = (
            raw_window.round_offsets()
            .round_lengths()
            .intersection(Window(0, 0, reference.width, reference.height))
        )
        transform = reference.window_transform(window)
        score = reference.read(1, window=window).astype("float32")
        shape_out = score.shape

    zone_mask = geometry_mask(
        [target_area.__geo_interface__],
        out_shape=shape_out,
        transform=transform,
        invert=True,
        all_touched=False,
    )
    with rasterio.open(source_rasters["natural"]) as dataset:
        natural = dataset.read(1, window=window) > 0
    with rasterio.open(source_rasters["final"]) as dataset:
        final_ids = dataset.read(1, window=window)

    indicator_arrays = {}
    for name in ("E", "S3", "Qh", "I", "N", "V"):
        with rasterio.open(source_rasters[name]) as dataset:
            indicator_arrays[name] = dataset.read(1, window=window).astype("float32")

    scores_global = global_natural_scores(source_rasters)
    structure = np.ones((3, 3), dtype=np.uint8)
    records = []
    patch_layers = {}
    label_layers = {}
    for quantile in SENSITIVITY_QUANTILES:
        threshold = float(np.quantile(scores_global, quantile))
        raw = (
            zone_mask
            & natural
            & np.isfinite(score)
            & (score >= threshold)
            & (final_ids <= 0)
        )
        labels, _ = ndimage.label(raw, structure=structure)
        counts = np.bincount(labels.ravel())
        keep = np.flatnonzero(counts >= MIN_PATCH_CELLS)
        keep = keep[keep != 0]
        retained = np.isin(labels, keep)
        remap = np.zeros(len(counts), dtype=np.int32)
        remap[keep] = np.arange(1, len(keep) + 1, dtype=np.int32)
        kept_labels = remap[labels]
        geometries = []
        for geometry, value in shapes(
            kept_labels.astype(np.int32),
            mask=kept_labels > 0,
            transform=transform,
            connectivity=8,
        ):
            if int(value) > 0:
                geometries.append(
                    {"component_id": int(value), "geometry": shape(geometry)}
                )
        if geometries:
            patches = gpd.GeoDataFrame(geometries, crs=crs).dissolve(
                by="component_id", as_index=False
            )
            patches["area_km2"] = patches.geometry.area / 1_000_000.0
            patches["score_quantile"] = float(quantile)
            patches["top_share_pct"] = float((1.0 - quantile) * 100.0)
            patches["E_cutoff"] = threshold
        else:
            patches = gpd.GeoDataFrame(
                columns=[
                    "component_id",
                    "area_km2",
                    "score_quantile",
                    "top_share_pct",
                    "E_cutoff",
                    "geometry",
                ],
                geometry="geometry",
                crs=crs,
            )
        patch_layers[quantile] = patches
        label_layers[quantile] = kept_labels
        records.append(
            {
                "score_quantile": float(quantile),
                "top_share_pct": float((1.0 - quantile) * 100.0),
                "score_threshold": threshold,
                "patch_count": int(len(patches)),
                "retained_area_km2": float(retained.sum() * cell_area),
                "raw_area_km2": float(raw.sum() * cell_area),
                "natural_zone_area_km2": float((zone_mask & natural).sum() * cell_area),
            }
        )

    primary = patch_layers[PRIMARY_SCORE_QUANTILE].copy()
    primary_labels = label_layers[PRIMARY_SCORE_QUANTILE]
    metrics = []
    for component_id in primary.component_id.astype(int):
        mask = primary_labels == component_id
        row = {"component_id": component_id}
        for name, array in indicator_arrays.items():
            values = array[mask & np.isfinite(array)]
            row[f"mean_{name}"] = float(values.mean()) if len(values) else math.nan
        metrics.append(row)
    if primary.empty:
        raise ValueError("The primary NW source-expansion scenario is empty")
    primary = primary.merge(pd.DataFrame(metrics), on="component_id", how="left")
    primary = (
        primary.assign(
            centroid_x=primary.geometry.centroid.x,
            centroid_y=primary.geometry.centroid.y,
        )
        .sort_values(["centroid_x", "centroid_y"], kind="mergesort")
        .reset_index(drop=True)
    )
    primary["patch_id"] = np.arange(1, len(primary) + 1, dtype=int)
    primary["source_id"] = np.arange(
        first_source_id, first_source_id + len(primary), dtype=int
    )
    primary["source_class"] = "NW_restoration"
    primary = primary.drop(columns=["centroid_x", "centroid_y"])

    outside_area = float(primary.geometry.difference(target_area).area.sum())
    # Pixel centres are selected strictly by the zone mask. Polygonized 100-m
    # cells can cross the digitized boundary by at most half a cell; retain a
    # documented 0.5-km2 geometric tolerance for that representation effect;
    # eligibility remains controlled by cell centres and therefore cannot
    # select a cell whose centre lies outside the target zone.
    if outside_area > 500_000.0:
        raise AssertionError(
            f"Targeted-source polygons extend outside the NW zone: {outside_area} m2"
        )
    if primary.empty or float(primary.area_km2.sum()) <= 0:
        raise AssertionError("The primary NW source-expansion scenario is empty")
    primary.attrs["polygonized_edge_overlap_outside_zone_km2"] = (
        outside_area / 1_000_000.0
    )
    return zone, primary, pd.DataFrame(records), patch_layers


def clipped_window(bounds, transform, width: int, height: int) -> Window:
    return (
        from_bounds(*bounds, transform=transform)
        .round_offsets()
        .round_lengths()
        .intersection(Window(0, 0, width, height))
    )


def electrode(mask: np.ndarray, endpoint, transform):
    rows, cols = np.where(mask)
    if not len(rows):
        return None
    col0, row0 = ~transform * endpoint
    position = int(np.argmin((rows - row0) ** 2 + (cols - col0) ** 2))
    return int(rows[position]), int(cols[position])


def solve_lcp(start_geometry, end_geometry, resistance_source) -> dict:
    endpoint_start, endpoint_end = nearest_points(start_geometry, end_geometry)
    straight = LineString([endpoint_start, endpoint_end])
    transform = resistance_source.transform
    cell_size = abs(float(transform.a))
    last_error = ""
    for buffer_m in LCP_BUFFERS_M:
        try:
            corridor = straight.buffer(buffer_m, cap_style=1, join_style=1)
            window = clipped_window(
                corridor.bounds,
                transform,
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
            valid = (
                ~np.ma.getmaskarray(masked)
                & np.isfinite(resistance)
                & (resistance > 0)
                & inside
            )
            start_mask = valid & geometry_mask(
                [start_geometry.__geo_interface__],
                out_shape=resistance.shape,
                transform=local_transform,
                invert=True,
                all_touched=True,
            )
            end_mask = valid & geometry_mask(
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
                raise RuntimeError("source electrode missing")
            route, path_cost = route_through_array(
                np.where(valid, resistance, np.inf),
                start,
                end,
                fully_connected=True,
                geometric=True,
            )
            route = np.asarray(route, dtype=np.int32)
            xs, ys = xy(local_transform, route[:, 0], route[:, 1], offset="center")
            geometry = LineString(zip(xs, ys))
            values = resistance[route[:, 0], route[:, 1]]
            return {
                "status": "PASS",
                "failure_reason": "",
                "buffer_m": float(buffer_m),
                "path_cost_resistance_km": float(path_cost * cell_size / 1000.0),
                "length_km": float(geometry.length / 1000.0),
                "mean_route_resistance": float(values.mean()),
                "max_route_resistance": float(values.max()),
                "geometry": geometry,
            }
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
    return {"status": "FAILED", "failure_reason": last_error, "geometry": None}


def restoration_links(
    restoration: gpd.GeoDataFrame,
    baseline_sources: gpd.GeoDataFrame,
    resistance_path,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame, list[int]]:
    source_centroids = np.asarray(
        [
            (geometry.centroid.x, geometry.centroid.y)
            for geometry in baseline_sources.geometry
        ]
    )
    tree = cKDTree(source_centroids)
    source_ids = baseline_sources.source_id.astype(int).to_numpy()
    source_lookup = baseline_sources.set_index(baseline_sources.source_id.astype(int))
    records = []
    audit = []
    unreachable_source_ids = []
    with rasterio.open(resistance_path) as resistance_source:
        for patch in restoration.itertuples():
            centroid = patch.geometry.centroid
            _, positions = tree.query(
                [centroid.x, centroid.y],
                k=min(NEAREST_BASELINE_CANDIDATES, len(source_ids)),
            )
            candidates = []
            for rank, position in enumerate(np.atleast_1d(positions), 1):
                target_id = int(source_ids[int(position)])
                solved = solve_lcp(
                    patch.geometry,
                    source_lookup.at[target_id, "geometry"],
                    resistance_source,
                )
                audit.append(
                    {
                        "patch_id": int(patch.patch_id),
                        "from_id": int(patch.source_id),
                        "to_id": target_id,
                        "euclidean_rank": rank,
                        **{
                            key: value
                            for key, value in solved.items()
                            if key != "geometry"
                        },
                    }
                )
                if solved["status"] == "PASS":
                    candidates.append((target_id, solved))
            if not candidates:
                unreachable_source_ids.append(int(patch.source_id))
                continue
            target_id, best = min(
                candidates, key=lambda item: item[1]["path_cost_resistance_km"]
            )
            records.append(
                {
                    "restoration_edge_id": f"NW_LCP_{int(patch.patch_id):03d}",
                    "from_id": int(patch.source_id),
                    "to_id": target_id,
                    "edge_origin": "NW_targeted_restoration_LCP",
                    "role_id": 3,
                    **best,
                }
            )
    links = gpd.GeoDataFrame(
        pd.DataFrame(records) if records else {"geometry": []},
        geometry="geometry",
        crs=baseline_sources.crs,
    )
    if (
        len(links) + len(unreachable_source_ids) != len(restoration)
        or links.geometry.isna().any()
    ):
        raise AssertionError(
            "Every NW patch must be classified as connected or reserve"
        )
    return links, pd.DataFrame(audit), unreachable_source_ids
