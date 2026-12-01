# Stage 2: fleet, ML/RL, dispatch, and fulfillment

## Physical simulation and concurrent routes

The demo uses a 4×4 tile grid, five zones, and two restricted tiles from
[`config.yaml`](../config.yaml). C01, C02, and C03 begin moving at simulation time
zero under separate waypoint followers. Every control cycle advances all mover
controllers in one MuJoCo step.

These are three concurrent fleet missions, not three order deliveries:

| Carrier | Mission |
|---|---|
| C01 | Replenish three SKU-B units: receiving → storage. |
| C02 | Carry O-1001 (two SKU-A units): picking → packing → shipping → complete. |
| C03 | Reposition without an order: shipping → receiving. |

MagBotSim supplies the MuJoCo mover and tile model, `MoverImpedanceController`, and
wall/mover collision checks. Project code adds layout, route planning, XY feedback,
coordination, and business logic. It is not an electromagnetic field model or a model
of commercial hardware.

[`traffic.py`](../magwarehouse/sim/traffic.py) builds clearance-aware grid routes with
configured waypoints. It ranks carriers that need to vacate another carrier's target
tile. [`motion.py`](../magwarehouse/sim/motion.py) independently tracks every route
while synchronizing the physics step. It observes nearby movers and lets each carrier's
learned policy move or yield.

The required center clearance is
`2 × mover_collision_radius + mover_safety_margin` (0.225 m here). Before stepping,
the safety filter predicts one-step positions using `p + v*dt + 0.5*a*dt²` and can
override a policy action with a yield. The world then checks predicted separation,
actual separation, and MagBotSim wall/mover collisions. Unsafe steps raise an error;
they are not reported as successful.

## 1. Synthetic ML forecasts

[`forecasts.py`](../magwarehouse/learning/forecasts.py) trains two transparent NumPy
ordinary-least-squares models on reproducible synthetic records:

- **Demand:** time-of-day seasonality, weekday, SKU category, on-hand/available stock,
  and backlog predict next-shift units.
- **ETA:** route distance and a synthetic congestion count predict travel seconds.

The seeded demo makes 256 examples, uses 204 for training and 52 for held-out
validation, and reports mean absolute error. In the checked-in run, demand MAE was
0.237 units and ETA MAE was 0.145 seconds. These are measurements on generated
synthetic data, not evidence of real-world forecast accuracy.

## 2. Forecast-aware optimization

[`dispatch.py`](../magwarehouse/learning/dispatch.py) scores route-feasible
order/carrier pairs with predicted demand and ETA, then solves a binary assignment
model: every order gets exactly one eligible carrier and each carrier receives at most
one order. The objective maximizes demand-adjusted forecast score.

The default is SciPy's MILP interface using open-source **HiGHS**. An optional
**Gurobi** backend is supported through the `gurobi` project extra, but Gurobi is
proprietary and requires a valid local license. No Gurobi package/license was available
for this run; the verified assignment used HiGHS and assigned O-1001 to C02.

## 3. Independent RL yielding policies

[`rl_policy.py`](../magwarehouse/learning/rl_policy.py) trains an independent tabular
Q-learning agent for each carrier on a synthetic traffic transition model. The state
is `clear`, `conflict_priority`, or `conflict_yield`; the actions are `move` and
`wait`. Reward favors safe progress, rewards yielding while another agent clears, and
penalizes moving into a conflict. The agents choose high-level yielding actions; the
bounded XY controller still handles physical target tracking.

The run trains each agent for 2,500 synthetic episodes. O-1001's C02 policy chose to
wait near C03, then resumed after clearance increased. The separate one-step safety
filter remains authoritative and recorded zero overrides in the verified run. This
small tabular policy is a demonstration, not a trained production MARL policy.

## Order and inventory workflow

Synthetic fixtures define eight SKU-A units at picking and five SKU-B units at
receiving. O-1001 reserves two SKU-A units and progresses through picking, packing,
shipping, and complete. Replenishment R-1001 reserves three SKU-B units at receiving;
C01 transfers these units to storage. [`orders.py`](../magwarehouse/sim/orders.py)
records state events; [`inventory.py`](../magwarehouse/sim/inventory.py) records
on-hand, reserved, and available stock plus transactions. These are in-memory demo
ledgers, not persistent storage or a live WMS connection.

The package is not a separate MuJoCo object. Order ownership and stages are modeled
as logical state attached to C02 and are labeled in the replay banner and order
timeline. The replay still shows physical mover motion from the MuJoCo scene.

## Outputs and dashboard

Run `python -m scripts.run_demo` from the project directory. It writes:

| Artifact | Contents |
|---|---|
| `results/stage2_trace.csv` | Synchronized per-carrier position and velocity samples. |
| `results/stage2_summary.csv` | Mission labels, target error, speed, route length, separation, and RL action counts. |
| `results/stage2_forecasts.csv` | Demand and carrier ETA predictions with synthetic-data labels. |
| `results/stage2_forecast_metrics.csv` | Holdout errors and training/validation row counts. |
| `results/stage2_dispatch_decisions.csv` | Optimizer-selected assignments and forecast scores. |
| `results/stage2_rl_training.csv` | Independent agent training returns and learned Q-values. |
| `results/stage2_rl_decisions.csv` | Observed policy action changes and safety overrides. |
| `results/stage2_orders.csv`, `results/stage2_order_events.csv` | Final order and timestamped lifecycle. |
| `results/stage2_inventory.csv`, `results/stage2_inventory_transactions.csv` | Snapshots and audit journal. |
| `results/stage2_animation.gif`, `results/stage2_frame.png` | Rendered replay and final MuJoCo scene. |
| `results/stage2_fleet_map.png` | Static 2D zone map with measured routes. |

Launch the dashboard with `python -m streamlit run dashboard/app.py`. It reads saved
artifacts and displays the twin, labeled fleet missions, order and inventory views,
forecast evaluation, optimizer decision, and RL training/decision records.

## Verified configuration run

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

The configured minimum separation was 0.225 m; each carrier reached its target within
the configured tolerances. The focused test suite reported `9 passed`. All model
training data and inventory/order fixtures are synthetic.

## Limitations

The forecasting model, RL traffic environment, and order feed use synthetic data.
Only one order is route-feasible for assignment in this small scenario. It does not
establish real demand/ETA accuracy, large-fleet throughput, dynamic task-allocation
performance, failure recovery, live inventory integration, or physical performance.
Validate against real historical data and compare with the deterministic baseline
before operational use. The underlying MagBotSim model is not a dedicated magnetic
field simulation.
