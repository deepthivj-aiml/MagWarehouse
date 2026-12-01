# MagWarehouse — Coordinated Fleet Demo

MagWarehouse is an independent warehouse-transport simulation study built with
MagBotSim and MuJoCo. Three movers run concurrent routes on a tile grid, while the
demo connects synthetic order fulfillment, inventory accounting, ML forecasts,
forecast-aware dispatch, and per-carrier RL yielding policies.

This is not affiliated with Radiant Robotics, does not reproduce commercial hardware,
and does not simulate electromagnetic fields. Order and stock records are synthetic,
not a live warehouse-management-system feed. See [docs/LICENSING.md](docs/LICENSING.md).

## What the demo does

- **C01** moves from receiving to storage and transfers three units of SKU-B.
- **C03** moves from shipping to receiving.
- **C02** moves from picking through packing to shipping to fulfill O-1001
  (two units of SKU-A).
- Only C02 carries the order. The order flow is **PICK > PACK > SHIP > COMPLETE**;
  C01 is a SKU-B replenishment trip and C03 is an empty repositioning trip. They run
  concurrently, but are different missions—not three order deliveries.
- All movers start at simulation time zero and advance on each shared MuJoCo step.
  Their independent route followers and RL move/wait decisions run behind a predictive
  clearance filter and MagBotSim wall/mover collision checks.
- A NumPy least-squares model forecasts demand and carrier ETA from reproducible
  synthetic samples. Forecasts feed a MILP dispatcher that assigns route-feasible
  carriers to orders.
- Each carrier has an independent tabular Q-learning policy, trained on synthetic
  traffic episodes, that chooses to move or yield near another mover.
- The order lifecycle and inventory reservations, transfers, and shipment are recorded
  as timestamped CSV artifacts.

The ML/RL artifacts demonstrate an end-to-end prototype; they are **not operational
predictions** because no real warehouse history was provided.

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

## Verified run

The checked-in configuration produced:

```text
Fleet complete: movers=3, start_together=true, orders_complete=1,
steps=9898, time_s=9.898
Collision monitor: no contacts; minimum separation observed=0.240 m
Forecasts: synthetic training rows=204, demand MAE=0.237, ETA MAE=0.145
Dispatcher: solver=highs, assigned O-1001 to C02
RL: 2500 episodes per carrier, learned wait steps=3957, safety overrides=0
Order O-1001: complete, SKU-A shipped=2
Moving replay: 100 frames
```

The configured minimum center separation is 0.225 m. Each carrier reached its target
within the configured position and velocity tolerances. The figures below are outputs
from the simulation, not physical measurements or forecasts.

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
