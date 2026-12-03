# SPAN-CRAFT and ecological network resilience

Core Python algorithms for the study *From Ecological Connectivity to Service Accessibility*. The public example generates all its inputs in memory. Study-data runs require authorized local inputs supplied by the caller.

## Run the example

Use Python 3.12. From this directory, run these commands in your Python environment.

```sh
python -m pip install -r requirements.txt
python -m span_craft.demo
```

The example checks delivery maximization and cost minimization, origin–destination decomposition, overload propagation, spatially blocked model fitting, raster routing and current, corridor–carrier matching, A–F classification, and removal of split corridors as a single disturbance unit.

## Workflow

| Method | Entry point | Prepared inputs and outputs |
| --- | --- | --- |
| Four service-layer graphs | [flow.py](span_craft/flow.py) | `hydro_layer` takes functional nodes, river reaches and directed reach topology. `food_layer` takes functional nodes and road topology. `carbon_layer` takes functional grid nodes and candidate attribution links with capacity, distance, decay weight and cost. Each returns node and edge tables. |
| SPAN-CRAFT allocation | [flow.py](span_craft/flow.py) | `solve_layer(service, nodes, edges)` returns solved edges, node accounts and regional totals. Nodes require `node_id`, `role` and `capacity`. Edges require `from_id`, `to_id`, `capacity`, `cost` and `edge_type`. `decompose_paths` returns origin–destination quantities and path costs. |
| Resistance and corridor diagnostics | [resistance.py](span_craft/resistance.py), [circuit.py](span_craft/circuit.py) | Fit on aligned predictor and land-cover arrays with a metric affine transform. Apply the model with `predict_arrays`. For a candidate pair, pass a local resistance grid and valid-cell mask to `least_cost_path`, or pass two electrode masks to `solve_circuit`. `spatial_nonmaximum` applies a minimum separation to candidate pinch or barrier pixels selected by percentile from current or resistance. |
| Structure–function mismatch | [mismatch.py](span_craft/mismatch.py) | `aggregate_service_support` assigns service supply to ecological sources using representative points and computes positive-value ranks. `score_objects` uses source area, degree and betweenness, and corridor betweenness, mean current and backbone tier to compute A. It also returns BP, F and their joint index with A. `classify_objects` ranks all objects by A and ranks positive-F objects by F, using numeric IDs to break ties. |
| Spatial coupling and service failure propagation | [cascade.py](span_craft/cascade.py), [rerouting.py](span_craft/rerouting.py) | `mapping_frame` takes ecological corridor lines with `network_edge_id` and positive-flow carrier lines with `throughput` and `reach_id` (water and soil), `road_edge_id` (food) or `edge_id` (carbon). Use a common projected CRS in metres. The three reallocation models accept the node and edge tables from the service-layer step. Pass the solved edge table, including `flow`, to the hydrologic model. |
| Source restoration and strategic connectors | [restoration.py](span_craft/restoration.py), [mesh.py](span_craft/mesh.py) | The restoration calculation takes a caller-supplied restoration zone, natural-land and source-inventory rasters, and aligned indicator grids `E`, `S3`, `Qh`, `I`, `N`, `V`. The mesh calculation takes source and corridor geometries, demand exclusion geometry, the central quality zone, resistance, DEM and NDVI. It returns least-cost connectors, junction checks, split edges and graph metrics. |
| Optimization validation | [validation.py](span_craft/validation.py) | `compare_configurations` takes B0, R1, C2 before junction integration and C2 as graph/edge-table pairs, with a baseline source score table. Graph nodes carry area and F. Edges carry resistance. Edge tables use `from_id`, `to_id`, `edge_id` and optional `parent_edge`. The outputs are fixed-order curves and per-run joint resilience AUCs. |

### Allocation and disturbance settings

Stage 1 maximizes demand delivered under flow conservation and bounds on supply, demand and carrier flow. Stage 2 minimizes transfer and attachment costs subject to the Stage 1 delivery target, with a numerical tolerance in the scaled LP. The operational SPAN comparison in `solve_span_stage1` uses the same graph and bounds with the Stage 1 objective. The synthetic cases in `synthetic_ablation` separately switch direction, capacity and cost objectives. Carbon links represent spatial attribution of capacity.

The `fixed_delivery_minimum_cost` comparison takes a delivery target specified for each synthetic case and minimizes the cost of meeting that target under the same flow constraints. SPAN-CRAFT determines the maximum feasible delivery in Stage 1. At the same delivery, the fixed-delivery solver recovers the Stage 2 cost within numerical tolerance. A case with no feasible source-to-demand path has a delivery target of zero.

The allocation solver reports demand satisfaction as total delivery divided by the demand capacity summed over all demand nodes. Supply utilization is total injection divided by total available supply. The code returns zero for either ratio when its denominator is zero.

The resistance model distinguishes a low-disturbance natural-habitat reference class from an impervious-surface reference class. Land-cover classes and spatial-morphology rules define the labels. The default run draws 10,000 samples per class and uses the final XGBoost configuration. Five-fold GroupKFold with 20 km blocks tests whether the predefined reference-class distinction can be identified consistently in spatially separated samples. Each fold's probabilities and metrics are computed on samples held out from that fold's fit. The predicted probability `P` of the low-disturbance reference class is converted to relative landscape resistance as `1 + 99 * (1 - P)`.

For directed disturbance, the corridor-to-carrier mapping assigns each positive-flow carrier to a nearest corridor within 500 m. The selected prefix contains `ceil(q * n)` targets from the relevant fixed order of length `n`. Random controls match the number of removed ecological corridors and separately match the number of initially affected carriers within each service. `design_loads` uses the 95th percentile under repeated supply and demand perturbations, bounded below by the baseline flow, with a standby load for unused carriers. The overload threshold multiplies the design load by `1 + alpha`. Failed carriers are removed, flows are reallocated, and newly overloaded carriers are removed together before the next iteration. Initial delivery loss, total delivery loss and counts of secondary failures are returned separately.

To reproduce the pinch and barrier comparison, use `unique_point_edges` with `current_density` for pinch points and `resistance` for barriers. Pass the resulting corridor orders to `point_disturbance_curves`, along with the mapping and service models. Build its ecological evaluators with `make_evaluators` using the source scores and the corridor table with `network_edge_id`, `from_id`, `to_id`, `path_cost_resistance_km` and `length_km`. The default comparison uses q from 0 to 1 at intervals of 0.05, 100 design-load draws, 200 random repetitions at positive q, and alpha = 0.20. The carrier sampling pool contains the mapped carriers in each service.

### Restoration settings

Source restoration applies a landscape-wide score percentile as a cutoff within the supplied restoration zone. It uses an eight-neighbor patch definition and a minimum size of 500 cells. Pass the first unused source identifier as `first_source_id` to `source_expansion_sensitivity`. Local restored-source access compares least-cost paths to the six closest baseline sources.

Supply source and corridor geometries, the demand exclusion area, study boundary and central quality geometry in a common projected CRS with metre units. Provide the case-specific design locally through the input dictionary.

- `sources` and `expanded` contain the baseline and expanded source inventories. `baseline` and `recovery` contain original and local restored corridor lines. `boundary` and `demand` are geospatial tables. `central_geometry` is a geometry in the analysis CRS.
- `connector_specs` contains records with `edge_id`, `from_id`, `to_id`, and optionally `requires_restoration` and `af_type`. Set `max_detour` explicitly when calling `build_c2_edges`.
- `junction_specs` contains records with `junction_id`, `name`, `point`, `edge_a`, and optionally `edge_b` and `node_level`. Use `portals` to map region labels to source IDs, `region_pairs` for route labels and endpoint regions, and `source_points` for representative source points and region assignments.

Call `build_c2_edges`, `validate_junctions` and `split_edges_at_junctions` in that order. Use `scenario_nodes` to add zero-mass junctions and `graph_from_edges` to build the configurations for validation.

Disturbance validation groups split segments by original corridor before ranking or removal. It evaluates the full inventory of each configuration and a common removal count provided through `matched_budget`. The fixed priority and paired random orders are evaluated at 5% intervals. RJ combines retained probability of connectivity, weighted global efficiency and largest-component mass under structural area and functional weights.
