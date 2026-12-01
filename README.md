# MagWarehouse — Coordinated Fleet Demo

MagWarehouse is an independent warehouse-transport simulation study built with
MagBotSim and MuJoCo. Three movers collaboratively pick lines for three orders,
rendezvous at separate packing slots, and deliver completed orders while the demo
connects inventory accounting, ML forecasts, optimized dispatch, and per-carrier RL
yielding policies.

For a beginner-friendly code/file walkthrough, feedback-control explanation,
ML/RL/dispatch guide, run evaluation, screenshots, and interview preparation, see the
[guide source](docs/MAGWAREHOUSE_BEGINNER_AND_INTERVIEW_GUIDE.md) and its
[PDF version](docs/MagWarehouse_Beginner_Interview_Guide.pdf).

This is not affiliated with Radiant Robotics, does not reproduce commercial hardware,
and does not simulate electromagnetic fields. Order and stock records are synthetic,
not a live warehouse-management-system feed. See [docs/LICENSING.md](docs/LICENSING.md).

## What the demo does

- C01, C02, and C03 each pick their assigned SKU line for all three orders from
  receiving, picking, and storage respectively. Each order contains one unit of each
  SKU, and inventory reservations, transfers to packing, and shipment are recorded.
- All three carriers arrive at distinct, clearance-separated packing slots. The replay
  shows **PICKING > PICKED / TO PACK > PACKED AT PACKING > SHIPPED > COMPLETE**.
  HiGHS assigns a distinct lead carrier to each order; carriers depart packing in
  route-safe groups to avoid head-on traffic.
- Carriers start moving together at simulation time zero. Every shared MuJoCo step
  reads their current positions and velocities, updates the XY feedback controllers,
  applies RL move/yield choices, and enforces predictive separation and MagBotSim
  collision checks.
- Packing has a configurable 0.6-second demo dwell. A separate 1.0-second finalization
  feedback hold follows all carrier route completions; orders remain **SHIPPED** until
  the fleet-level **COMPLETE** marker. This is not a one-second delay after each
  shipment. These are presentation intervals, not real processing-time estimates.
- A NumPy least-squares model forecasts demand and carrier ETA from reproducible
  synthetic samples. Forecasts feed a MILP dispatcher that assigns route-feasible
  carriers to orders.
- Each carrier has an independent tabular Q-learning policy, trained on synthetic
  traffic episodes, that chooses to move or yield near another active mover. Finished
  carriers remain in physical safety checks but no longer cause unnecessary RL waits.
- The order lifecycle and inventory reservations, transfers, and shipment are recorded
  as timestamped CSV artifacts.

The ML/RL artifacts demonstrate an end-to-end prototype; they are **not operational
predictions** because no real warehouse history was provided.
Forecasts and RL policies are prepared before each run; the measured simulation output
is recorded but does not retrain the models or re-optimize routes online.

## Run

Use Python 3.11–3.14 and install dependencies from `requirements.txt`:

```powershell
python -m pip install -r requirements.txt
python -m scripts.run_demo
python -m pytest -q
python -m streamlit run dashboard/app.py
```

The default dispatcher uses SciPy's MILP interface backed by the open-source HiGHS
solver. An optional Gurobi backend is available to users with `gurobipy` and a valid
local license; Gurobi is proprietary, not open source. Install the optional extra with
`python -m pip install ".[gurobi]"` and set `optimization.dispatch_solver: gurobi` in
`config.yaml`.

Run the demo before opening the dashboard. It writes the following under `results/`:

- `stage2_trace.csv`, `stage2_summary.csv` — measured per-carrier telemetry and KPIs.
- `stage2_orders.csv`, `stage2_order_events.csv` — order state and event history.
- `stage2_inventory.csv`, `stage2_inventory_transactions.csv` — stock snapshots and
  transaction audit.
- `stage2_forecasts.csv`, `stage2_forecast_metrics.csv` — demand/ETA forecasts and
  held-out synthetic evaluation.
- `stage2_dispatch_decisions.csv` — optimizer assignment and candidate scores.
- `stage2_rl_training.csv`, `stage2_rl_decisions.csv` — per-agent Q-learning metrics
  and move/wait decisions.
- `stage2_animation.gif`, `stage2_frame.png` — sampled MuJoCo replay and final frame.
- `stage2_fleet_map.png` — static 2D fleet route plot.

The Streamlit dashboard reads these files; it does not rerun the simulation. Its tabs
show the digital twin, fleet telemetry and collision clearance, order status,
inventory, and ML/RL decisions.
The replay banner and route map label the order carrier, current order stage, and each
carrier's distinct mission. The package itself is tracked logically; it is not a
separate physical object in the MuJoCo scene.

## Latest run

Run `python -m scripts.run_demo` to regenerate the replay and measured artifacts. The
run checks that all three orders complete, all three lines per order ship, and mover
clearance stays above the configured 0.225 m minimum. Reported run metrics are written
to `results/`. The latest seed-42 run completed all three orders in 41.425 simulated
seconds, with no collision contacts and a 0.240 m minimum mover-center separation
against the 0.225 m requirement. Forecast metrics are measured on held-out synthetic
data; none of these are physical measurements or operational forecasts.

![Final MagBotSim fleet frame](results/stage2_frame.png)

![Animated MagBotSim fleet replay](results/stage2_animation.gif)

![2D fleet routes and warehouse zones](results/stage2_fleet_map.png)

## Analysis boundaries

The forecasting model is evaluated on held-out synthetic samples. The dispatcher
handles this small set of route-feasible assignments, and the Q-learning policies are
trained on an abstract synthetic traffic environment. This demo does not evaluate
real demand, real ETA accuracy, large-fleet throughput, dynamic task-allocation
performance, failure recovery, live inventory feeds, or commercial performance.
Replace the fixtures with real data and compare learned/optimized decisions against
the deterministic baseline before operational use.

See [docs/STAGE2.md](docs/STAGE2.md) for model details, optimizer behavior, and test
coverage.
