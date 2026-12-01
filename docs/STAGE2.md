# Stage 2: fleet, ML/RL, dispatch, and fulfillment

## Physical simulation and concurrent routes

The demo uses a 6×6 tile grid, multi-slot packing and shipping zones, and two restricted tiles from
[`config.yaml`](../config.yaml). C01, C02, and C03 begin moving at simulation time
zero under separate waypoint followers. Every control cycle advances all mover
controllers in one MuJoCo step.

The three carriers collaboratively pick three orders:

| Carrier | Mission |
|---|---|
| C01 | Pick SKU-B lines for all orders from receiving. |
| C02 | Pick SKU-A lines for all orders from picking. |
| C03 | Pick SKU-C lines for all orders from storage. |

Each order contains one unit of each SKU. The fleet transfers all lines to packing,
where each carrier holds a separate slot. HiGHS assigns a different lead carrier to
each order; route-safe departure groups avoid head-on traffic during shipping.

MagBotSim supplies the MuJoCo mover and tile model, `MoverImpedanceController`, and
wall/mover collision checks. Project code adds layout, route planning, XY feedback,
coordination, and business logic. It is not an electromagnetic field model or a model
of commercial hardware.

[`traffic.py`](../magwarehouse/sim/traffic.py) builds clearance-aware grid routes with
configured waypoints. It ranks carriers that need to vacate another carrier's target
tile. [`motion.py`](../magwarehouse/sim/motion.py) independently tracks every route
while synchronizing the physics step. It observes active nearby movers and lets each
carrier's learned policy move or yield. Completed movers are excluded from RL yielding
decisions but remain included in the physical safety filter.

After all routes finish, `run_fleet` holds movers at their final route targets using
the same bounded position/velocity feedback and predictive separation filter for the
configured completion dwell. It does not leave the XY actuators at zero while a mover
may still have residual velocity. The outer path controller is PD-like (position
proportional correction plus velocity damping), not a full PID: there is no integral
term.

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
validation, and reports mean absolute error. These are measurements on generated
synthetic data, not evidence of real-world forecast accuracy. Simulation output is
recorded but is not fed back to retrain these models during the run.

## 2. Forecast-aware optimization

[`dispatch.py`](../magwarehouse/learning/dispatch.py) scores route-feasible
order/carrier pairs with predicted demand and ETA, then solves a binary assignment
model: every order gets exactly one eligible carrier and each carrier receives at most
one order. The objective maximizes demand-adjusted forecast score.

The default is SciPy's MILP interface using open-source **HiGHS**. The checked-in
scenario assigns three distinct lead carriers to three collaborative multi-line
orders. An optional
**Gurobi** backend is supported through the `gurobi` project extra, but Gurobi is
proprietary and requires a valid local license. No Gurobi package/license was available
for this run; the verified assignment used HiGHS. Consult the current
`stage2_dispatch_decisions.csv` for this run's exact assignments.

## 3. Independent RL yielding policies

[`rl_policy.py`](../magwarehouse/learning/rl_policy.py) trains an independent tabular
Q-learning agent for each carrier on a synthetic traffic transition model. The state
is `clear`, `conflict_priority`, or `conflict_yield`; the actions are `move` and
`wait`. Reward favors safe progress, rewards yielding while another agent clears, and
penalizes moving into a conflict. The agents choose high-level yielding actions; the
bounded XY controller still handles physical target tracking.

The run trains each agent for 2,500 synthetic episodes. The policies choose high-level
yield actions from live positions, but do not learn from the completed run. The
separate one-step safety filter remains authoritative. This small tabular policy is a
demonstration, not a trained production MARL policy.

## Order and inventory workflow

Synthetic fixtures define six units of each SKU at their source zones. Each of three
orders reserves one unit of each SKU and progresses through picking, packing, shipping,
and complete. Each picker transfers its lines to packing, and the assigned lead carrier
ships the full order. [`orders.py`](../magwarehouse/sim/orders.py) records state
events; [`inventory.py`](../magwarehouse/sim/inventory.py) records on-hand, reserved,
and available stock plus transactions. These are in-memory demo ledgers, not
persistent storage or a live WMS connection.

The package is not a separate MuJoCo object. Order ownership and stages are modeled as
logical state and labeled in the replay banner and order timeline. The team holds at
its distributed packing slots for the configured 0.6-second demo dwell. A separate
1.0-second feedback hold runs after all carriers reach their final route targets.
Orders remain **SHIPPED** while the rest of the fleet finishes; all orders receive
their **COMPLETE** event at global finalization. This is not a one-second delay after
each individual shipment. The intervals distinguish stages in the replay; they are
not estimates of real warehouse processing time. The replay still shows physical
mover motion from the MuJoCo scene.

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

## Run validation

Run `python -m scripts.run_demo` to generate fresh metrics and replay artifacts. The
demo verifies all three orders and their SKU lines complete, and enforces the 0.225 m
minimum center separation. Training records, inventory, and orders are synthetic.

### Latest verified run

The regenerated seed-42 run completed in 41.425 simulated seconds over 41,425 steps.
All three orders completed, all nine item units shipped, and the final ledger retained
three units of each SKU with zero reserved. There were no wall or mover contacts.
Minimum observed center separation was 0.240 m against the 0.225 m requirement
(0.015 m margin); peak speed was 0.326 m/s against the 0.35 m/s cap. Final position
error was 0.0059 m and final speed was 0.01997 m/s, both within the configured
tolerances.

The held-out synthetic forecast MAE was 0.241 units for demand and 0.145 seconds for
ETA (204 training rows, 52 validation rows). HiGHS assigned O-1001 to C02, O-1002 to
C01, and O-1003 to C03. Each independent policy trained for 2,500 episodes; this run
recorded zero RL wait steps and zero safety overrides. This is a successful scenario
run, not evidence of real-world forecast performance or safety certification.

## Limitations

The forecasting model, RL traffic environment, and order feed use synthetic data.
This small three-order/three-carrier scenario does not establish real demand/ETA
accuracy, large-fleet throughput, dynamic task-allocation performance, failure
recovery, live inventory integration, or physical performance.
Validate against real historical data and compare with the deterministic baseline
before operational use. The underlying MagBotSim model is not a dedicated magnetic
field simulation.
