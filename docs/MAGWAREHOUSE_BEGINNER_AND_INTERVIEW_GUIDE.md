# MagWarehouse Beginner and Interview Guide

This guide explains the current MagWarehouse demo in beginner-friendly language.
It covers the simulation inputs, code and file flow, feedback control, route safety,
ML forecasts, RL yielding, order and inventory accounting, outputs, evaluation, and
interview preparation.

> **Scope note:** “Line-by-line” below means a walkthrough of the executable lines
> that implement each important step, not a commentary on every import, type
> annotation, or third-party library line. Follow the linked source files for the full
> implementation.

## 1. The demo in one minute

Three simulated movers pick different SKU lines for three orders. They travel
simultaneously to separate, collision-clear packing slots. The inventory ledger moves
each picked line into packing. A demand/ETA forecast and a HiGHS optimization model
assign one distinct lead carrier to each order. The carriers then leave packing in
route-safe groups and ship the orders. The replay labels the order stages.

This is a **software simulation**, not a physical warehouse, and the orders, stock,
forecast training examples, and RL training episodes are synthetic. The simulation
does not model magnetic fields or commercial hardware.

## 2. Architecture at a glance

![MagWarehouse architecture](screenshots/architecture.png)

```text
config.yaml ──┬──> warehouse layout + carrier routes
              ├──> orders + inventory reservations
              └──> simulation and learning settings

synthetic records ──> demand/ETA regression ──┐
carrier routes ────────────────────────────────┼──> HiGHS dispatch assignments
inventory availability ────────────────────────┘

Q-learning training ──> per-carrier move/yield policy

routes + policy + measured position/velocity
       └──> feedback controller ──> safety shield ──> MuJoCo world
                                           │                │
                                           └── adjust next ─┘

MuJoCo samples + order events + inventory journal
       └──> CSV metrics, replay images, fleet map ──> Streamlit dashboard
```

### File flow

| File | Plain-language purpose |
|---|---|
| [`config.yaml`](../config.yaml) | The map, blocked tiles, zones, carrier starts/routes, SKU stock, orders, and tuning values. |
| [`scripts/run_demo.py`](../scripts/run_demo.py) | The main conductor: loads configuration, reserves stock, trains models, runs the fleet, records events, and writes outputs. |
| [`magwarehouse/sim/layout.py`](../magwarehouse/sim/layout.py) | Turns configured tiles and zones into a validated grid. |
| [`magwarehouse/sim/traffic.py`](../magwarehouse/sim/traffic.py) | Plans shortest grid paths around restricted cells and parked movers. |
| [`magwarehouse/sim/world.py`](../magwarehouse/sim/world.py) | Creates the shared MuJoCo world and checks physical collisions and center clearance. |
| [`magwarehouse/sim/motion.py`](../magwarehouse/sim/motion.py) | Reads live positions, follows route waypoints, applies feedback and safety checks, and records synchronized traces. |
| [`magwarehouse/learning/forecasts.py`](../magwarehouse/learning/forecasts.py) | Trains and evaluates synthetic demand and ETA regression models. |
| [`magwarehouse/learning/dispatch.py`](../magwarehouse/learning/dispatch.py) | Uses the forecasts in a binary optimization model to assign one lead carrier to each order. |
| [`magwarehouse/learning/rl_policy.py`](../magwarehouse/learning/rl_policy.py) | Trains one small Q-learning move/yield policy per carrier. |
| [`magwarehouse/sim/orders.py`](../magwarehouse/sim/orders.py) | Defines order lines and allowed order-stage transitions. |
| [`magwarehouse/sim/inventory.py`](../magwarehouse/sim/inventory.py) | Reserves, transfers, ships, and audits item quantities. |
| [`scripts/render_fleet_map.py`](../scripts/render_fleet_map.py) | Draws a static map from measured carrier traces. |
| [`dashboard/app.py`](../dashboard/app.py) and [`dashboard/figures.py`](../dashboard/figures.py) | Read saved CSVs and present the run; the dashboard does not rerun it. |
| [`tests/test_stage2.py`](../tests/test_stage2.py) | Checks layout, forecasts, dispatch, route motion, rendezvous, inventory, and lifecycle rules. |

### Tools and simulation technology

| Tool/library | Role in this implementation |
|---|---|
| Python 3.11–3.14 | Main language and runtime. |
| MagBotSim 1.4.0a4 | Supplies the simulated mover environment, collision geometry, and impedance controller. |
| MuJoCo | Advances the shared physical simulation one timestep at a time. |
| NumPy | Coordinates, velocities, arrays, seeded synthetic data, least-squares fitting, and Q tables. |
| SciPy + HiGHS | Solves the mixed-integer order-to-carrier assignment. HiGHS is the configured default. |
| PyYAML | Reads `config.yaml`. |
| Pillow | Creates/saves replay frames and image outputs. |
| Plotly + Streamlit | Displays the saved run in an interactive dashboard. |
| pytest | Runs the project tests. Ruff is used as a code-quality check. |

Gurobi is an optional solver backend, not the default and not required for this run.
This project does **not** use MATLAB or Simulink to execute the simulation. The
workspace name does not change the actual toolchain: the simulation is Python +
MagBotSim + MuJoCo.

The verified environment for this guide used Python 3.12.10, MagBotSim 1.4.0a4,
MuJoCo 4.0.1, NumPy 2.5.5, SciPy 1.18.1, Pillow 13.0.0, Plotly 6.9.0, Streamlit
1.67.0, PyYAML 6.0.4, and pytest 8.4.2. The project manifest allows a broader
supported range than this one tested environment.

#### How the simulation advances

`MagWarehouseWorld` constructs one `BasicMagBotEnv` containing all three movers on the
same tile layout. `run_fleet` samples all movers' positions and velocities, derives a
bounded XY acceleration for each, applies the predictive safety filter, then calls
`world.step_accelerations`. That method writes the XY commands to MuJoCo actuators,
updates each MagBotSim impedance controller, advances the physics with
`mujoco.mj_step`, and checks wall/mover collisions and actual clearance. It is one
shared world and one synchronized timestep loop—not three independent animations.

Rendering is separate from physics. On selected steps the environment returns an RGB
frame, the demo overlays carrier/order labels, and Pillow saves the frames as an
animated GIF and final PNG. The CSV trace records the measured simulation states.

### Main run order

1. Read `config.yaml`; validate the grid and zone definitions.
2. Load orders and initial stock; reserve each order line so it cannot be double-used.
3. Generate synthetic records, train the forecasting models, and measure holdout error.
4. Build carrier routes and ask HiGHS to select distinct, feasible order leads.
5. Train the independent RL yielding agents.
6. Start all movers in one MuJoCo world. On each simulation tick, read positions and
   velocities, choose movement actions, apply feedback acceleration, check clearance,
   advance physics, and record telemetry.
7. At packing slots, transfer the assigned lines and wait for the full team. Leave in
   route-safe groups, ship each assigned order, and hold the final poses with feedback.
8. Write CSV files, the animated replay, the final image, and the static route map.
9. The dashboard reads those saved artifacts.

## 3. Inputs and outputs

### Inputs

| Input | Example | What it controls |
|---|---|---|
| Warehouse map | `layout.shape`, `zones`, `restricted_tiles` in `config.yaml` | Where movers may travel and where receiving, storage, picking, packing, and shipping are. |
| Carrier tasks | IDs, start/target zones, waypoint tiles | Each mover’s route and its team departure group. |
| Order lines | SKU, quantity, source zone, picker carrier | Which mover picks which item for which order. |
| Inventory | SKU, zone, on-hand count | Whether an order can reserve and ship its requested quantity. |
| Simulation settings | speed, acceleration, tolerances, max steps, separation | Physical/control limits and the collision-clearance threshold. MagBotSim supplies the physics cycle time. |
| Random seed and training settings | `seed`, row count, episode count | Makes synthetic model/policy training repeatable. |

There is **no live camera, lidar, barcode reader, or warehouse database input** in this
demo. The live “measurement” in the feedback loop is the mover position and velocity
reported by the MuJoCo simulation.

For the checked-in example, the grid is 6×6 with 0.24 m square tiles, three movers,
three orders, and three SKU lines per order. The seed is 42, there are 256 synthetic
forecast rows and 2,500 RL episodes per carrier. The speed/acceleration limits are
0.35 m/s and 2.0 m/s²; the position and velocity completion tolerances are 0.02 m and
0.02 m/s. The mover radius is 0.11 m with a 0.005 m margin, giving 0.225 m minimum
center clearance.
The checked-in sensor-noise standard deviation is zero, so motion measurements are
noise-free in this scenario.

### Outputs

| Output | Meaning |
|---|---|
| `stage2_trace.csv` | Per-tick time, XY position, and XY velocity for each mover. |
| `stage2_summary.csv` | Route duration, final error/speed, path length, max speed, clearance, and action counts. |
| `stage2_orders.csv`, `stage2_order_events.csv` | Final order contents/lead and timestamps for each lifecycle stage. |
| `stage2_inventory.csv`, `stage2_inventory_transactions.csv` | Before/reserved/final stock and auditable reserve/transfer/ship transactions. |
| `stage2_forecasts.csv`, `stage2_forecast_metrics.csv` | Synthetic demand/ETA predictions and held-out evaluation. |
| `stage2_dispatch_decisions.csv` | Candidate scores and selected lead-carrier assignments. |
| `stage2_rl_training.csv`, `stage2_rl_decisions.csv` | Policy training metrics and observed run-time action changes. |
| `stage2_animation.gif` | Annotated replay of the simulation and order stages. |
| `stage2_frame.png` | Final rendered scene. |
| `stage2_fleet_map.png` | Static warehouse zones and measured carrier paths. |

CSV files are machine-readable tables. The animation and PNG files are visual
screenshots/outputs. The dashboard is a viewer for these files, not a second
simulation.

## 4. Closed-loop control, without the jargon

### The loop

![Closed-loop control cycle](screenshots/closed_loop.png)

Think of a mover trying to stand on a floor tile:

1. **Goal:** the route follower selects the next tile center.
2. **Measure:** MuJoCo reports the mover’s current position and velocity.
3. **Compare:** the controller calculates the position error: `goal - current_position`.
4. **Correct:** it asks for a velocity toward the goal, then an acceleration that reduces
   the difference between desired and measured velocity.
5. **Limit:** desired speed and acceleration are clipped to configured limits.
6. **Protect:** the safety filter predicts the next positions and can replace a risky
   action with a yield.
7. **Plant:** MuJoCo applies the control and simulates the next physical step.
8. **Repeat:** the next iteration measures the new position and velocity.

This is **closed loop** because the next command depends on the latest measured result.
It is not “send one command and assume the mover got there.”

### The control equations

The route target is a 2D position. The controller forms:

```text
position_error = target_position - measured_position
desired_velocity = position_gain × position_error
desired_velocity = limit_magnitude(desired_velocity, max_speed)
acceleration = velocity_gain × (desired_velocity - measured_velocity)
acceleration = limit_magnitude(acceleration, max_acceleration)
```

The exact gains and limits come from `config.yaml`. Intuitively:

- If the mover is far from its target, the position error is large, so it asks to move
  faster (until the speed limit).
- As it approaches, the desired velocity shrinks.
- If it is already moving too fast, the velocity difference asks it to brake.
- The acceleration limit prevents unrealistically sharp changes.

### Map the idea to code

In [`motion.py`](../magwarehouse/sim/motion.py), `run_fleet` performs the outer loop:

| Code operation | Beginner explanation |
|---|---|
| Read `get_mover_qpos` and `get_mover_qvel` | Ask the simulator where every mover is and how fast it is moving. |
| Compare each pose with its current route tile | Decide whether that waypoint is reached and whether the next waypoint should become active. |
| Find nearby active movers | Decide whether the learned policy should consider a traffic conflict. |
| Call `choose_action` | Ask the carrier’s learned policy for `MOVE` or `WAIT`. |
| Build one target per mover | A waiting mover holds its current spot; a moving mover targets the next waypoint. |
| Call `_bounded_acceleration` | Convert target error and measured velocity into a bounded control command. |
| Call `_apply_safety_filter` | Predict one-step separation and override unsafe movement. |
| Call `world.step_accelerations` | Apply the commands to MuJoCo, then verify actual separation and collisions. |
| Append samples and call callbacks | Save the trace and update order/inventory events when a tile is reached. |

`world.py` is the **plant** (the thing being controlled): it creates the MuJoCo model,
the movers, and the impedance controllers. `motion.py` is the **controller and
coordinator**. `traffic.py` supplies the route targets. The safety filter is a
protective layer, not a replacement for route planning.

### Is this a PID controller?

Not a full PID. The path-following controller in `_bounded_acceleration` uses a
proportional position term to create desired velocity, then a proportional velocity
term to create acceleration:

```text
desired_velocity = position_gain × position_error
acceleration = velocity_gain × (desired_velocity - measured_velocity)
```

In the unsaturated case this behaves like proportional correction on position plus
velocity damping, so it is **PD-like**. The code clips speed and acceleration to
configured limits. It has **no integral term**: it does not accumulate old errors, and
there is no integral-windup handling. Therefore, do not claim “a PID controller” in an
interview; call it a bounded cascaded proportional/velocity-feedback controller, or a
PD-like controller. MagBotSim's `MoverImpedanceController` is also instantiated for
the mover's controlled axes, but it is a separate low-level component—not evidence
that the outer route controller has an integral term.

### Important distinction: two kinds of feedback

- **Control feedback happens during the run:** measured position/velocity change each
  next movement command.
- **Model retraining does not happen during the run:** the demo does not use a completed
  run to update its regression coefficients or Q tables. Forecasts and policies are
  trained before the run on synthetic examples.

So the simulation is closed-loop at the **motion-control level**, but it is not an
online-learning system.

## 5. Route planning and collision clearance

`traffic.py` uses breadth-first search on a grid. Breadth-first search checks reachable
neighboring cells in increasing number of steps and reconstructs the first valid path.
Restricted cells are excluded. The route planner also checks whether a path segment
would pass too close to carriers that are parked at their starts or reserved targets.

The mover-center clearance is:

```text
minimum_separation = 2 × mover_collision_radius + mover_safety_margin
```

With the configured radius and margin this is 0.225 m. The safety filter predicts:

```text
predicted_position = position + velocity × dt + 0.5 × acceleration × dt²
```

If a predicted pair would violate the configured separation, it asks a lower-priority
mover to yield and recomputes. The world then checks predicted separation, actual
separation, and MagBotSim wall/mover collisions. A failed safety check raises an error;
the program must not label a failed run as successful.

Packing and shipping have multiple physical slots, not one shared point. This matters:
three movers cannot safely occupy the same point at once. At the packing rendezvous,
each mover holds at its own slot. The team then departs in groups defined in
`config.yaml`; this is an intentional traffic-management choice, not a claim that all
three carriers travel to shipping at the same instant.

### How conflicts and other problems are handled

There are several layers, because no single algorithm is trusted to prevent every
problem:

1. **Static route conflicts:** the grid planner avoids restricted tiles and checks
   planned paths against movers that are parked at their starts or reserved targets.
2. **Team conflicts at packing:** each carrier gets a different packing/shipping slot.
   The rendezvous logic holds early arrivals until every participant is present and
   the configured dwell has passed. Departure groups keep conflicting outbound paths
   from starting together.
3. **Live traffic conflicts:** the controller checks nearby active movers. A carrier
   with route priority may move; the other carrier's RL policy can choose `WAIT`. A
   wait targets the current position, so velocity feedback brakes the mover instead
   of leaving it coasting.
4. **Last-step safety override:** before physics advances, the safety filter predicts
   all next positions. If any pair would be closer than the allowed clearance, it
   chooses a lower-priority mover to yield, recalculates its braking command, and
   checks again. If it cannot find a safe action, it raises an error.
5. **Physical guard:** after the predicted check, the MuJoCo world checks predicted
   and actual mover separation and checks wall/mover collisions. A collision stops the
   run; the code does not silently continue or report success.
6. **Configuration and fulfillment errors:** invalid zones/routes, unavailable
   inventory, invalid order-stage transitions, infeasible dispatch assignments, and
   route timeouts raise explicit errors. Reservations prevent stock being promised to
   multiple orders.

The verified run had **zero RL wait steps and zero safety overrides**; its planned
routes and staged departures were sufficient for this seed. The RL policy and safety
filter were available, but this run is not evidence that they had to resolve an
actual live collision. The code also does not dynamically replan after a physical
collision or recover from a failed mover; those conditions stop the demo and would
need additional recovery logic for a real deployment.

## 6. ML: demand and ETA forecasts

### What “ML” means here

Machine learning means fitting model parameters from examples, then using the fitted
model to make a prediction. This demo uses **ordinary least squares linear regression**
implemented with NumPy; it does not use a neural network.

`forecasts.py` creates synthetic examples with features such as:

- hour of day, represented by sine and cosine so midnight and 23:00 are neighbors;
- weekday;
- SKU code;
- on-hand stock;
- order backlog;
- route distance and a synthetic congestion count for ETA.

It fits two models:

1. **Demand model:** estimates next-shift units for a SKU.
2. **ETA model:** estimates travel seconds from route distance and synthetic congestion.

For each model, the seeded data is split: 80% for fitting and 20% for validation. The
validation set is held out from fitting so it can provide a simple check on prediction
error.

### How regression is fitted

For each row, a feature vector is made. The model learns coefficients `w` so that:

```text
prediction = intercept + weight1×feature1 + weight2×feature2 + ...
```

NumPy's least-squares solver picks coefficients that minimize the sum of squared
prediction errors on the training rows.

### How to read MAE

**MAE** means mean absolute error:

```text
MAE = average(abs(prediction - known_answer))
```

If demand MAE is 0.3 units on the synthetic validation set, the average absolute miss
is 0.3 of a unit on those generated examples. It does **not** prove that real warehouse
demand will be predicted that accurately. Synthetic examples are generated from a
formula similar to the model, so this is a pipeline demonstration.

### How predictions affect the simulation

The demand and ETA estimates become a score for each feasible order/carrier option:

```text
priority_score = predicted_demand / (1 + predicted_eta)
```

Higher forecast demand raises a score; a longer forecast ETA lowers it. The optimizer
uses the score to choose lead carriers. The forecasts do not alter the physics or the
XY feedback controller.

## 7. Optimization: assigning order leads

The dispatcher creates a binary decision variable for each route-feasible
order/carrier pair:

```text
x[order, carrier] = 1  means assign that carrier as this order's lead
x[order, carrier] = 0  means do not assign it
```

The constraints are:

1. Every order gets exactly one lead carrier.
2. Each carrier leads at most one order in this batch.
3. Carriers whose planned routes do not visit packing and shipping in the correct
   order are not eligible.

The mathematical problem maximizes total priority score. SciPy's MILP interface
minimizes by convention, so the code supplies negative scores. **HiGHS** is the
configured open-source solver. An optional Gurobi path exists, but it requires a local
Gurobi installation and license.

Optimization is not the same as ML: ML predicts values; the optimizer chooses a
combination that satisfies constraints.

## 8. RL: a learned move/yield preference

### Simple definition

**Reinforcement learning (RL)** trains an agent by trying actions in an environment and
receiving rewards. Here each carrier has a small table of values called a **Q table**.

The states are:

- `CLEAR`: no nearby traffic conflict;
- `CONFLICT_PRIORITY`: this carrier has priority;
- `CONFLICT_YIELD`: this carrier should yield.

The actions are `MOVE` and `WAIT`. A value `Q[state, action]` estimates how useful an
action is in that state. `choose_action` picks the action with the larger learned value.

During training, the code repeatedly:

1. samples a synthetic traffic state;
2. sometimes explores a random action (epsilon-greedy exploration);
3. looks up the synthetic reward and next state;
4. updates the Q value toward `reward + gamma × best_future_value`;
5. repeats for each episode.

The learning rate is 0.2, the future-reward discount is 0.9, and exploration decreases
over training but has a small floor. The reward encourages progress and safe yielding
and penalizes choosing to move into a yield conflict.

This is an **independent tabular policy** per carrier, not a large neural multi-agent RL
system. It is trained in a synthetic transition model. In the actual simulation, the
policy provides a high-level move/wait choice; feedback control still computes motion.
The physical safety filter can override it.

## 9. Orders and inventory

Each order line records:

```text
SKU + quantity + source zone + picker carrier
```

An order moves through valid states:

```text
CREATED → RESERVED → PICKING → PICKED → PACKED → SHIPPED → COMPLETE
```

Invalid jumps raise an error. For example, an order cannot ship before it is packed.

The inventory ledger:

1. **Reserves** available stock when the order is accepted. A reservation reduces
   available quantity without pretending that the physical item has left its shelf.
2. **Transfers** a reserved line from its pick zone to packing when that carrier reaches
   its packing slot.
3. **Ships** the packed order from packing to the customer when the selected lead
   reaches its shipping slot.
4. **Records** every transaction with a time, reference, source, destination, and
   quantity.

For each SKU and zone:

```text
available = on_hand - reserved
```

Reservations prevent two orders from spending the same stock. The demo uses an
in-memory synthetic ledger, not a live warehouse management system.

## 10. Reading and evaluating the outputs

### Results from the regenerated run

The full run completed on seed 42. These values come from the regenerated CSV files,
not the older single-order artifacts:

| Evaluation | Measured result | Interpretation |
|---|---:|---|
| Completed orders | 3 / 3 | Every order reached `complete`. |
| SKU lines / units shipped | 9 / 9 | Three items per order; all requested lines shipped. |
| Simulation duration | 41.425 s, 41,425 steps | All carriers start at time zero in one shared world. |
| Minimum mover-center separation | 0.240 m vs 0.225 m required | 0.015 m margin over the configured lower bound. |
| Wall/mover contacts | 0 / 0 | Run reports no collision contacts. |
| Peak planar speed | 0.326 m/s vs 0.35 m/s limit | Observed maximum remains below the configured speed cap. |
| Final target error | 0.0059 m vs 0.02 m tolerance | All carriers finish within position tolerance. |
| Final speed | 0.01997 m/s vs 0.02 m/s tolerance | All carriers finish within velocity tolerance, close to the threshold. |
| Demand MAE | 0.241 units | Held-out synthetic demand examples. |
| ETA MAE | 0.145 s | Held-out synthetic travel-time examples. |

HiGHS assigned O-1001 to C02, O-1002 to C01, and O-1003 to C03. Each carrier picks
its SKU line for all three orders; each order has one distinct lead carrier. Initial
stock was six units per SKU. The final ledger has three units left at each source,
zero reserved, and zero remaining in packing: 9 units were shipped in total.

All three orders reached `picked` at 1.471 s and `packed` at 11.804 s. O-1002 and
O-1003 shipped at 13.874 s and 13.875 s; O-1001 shipped at 28.621 s. In this
implementation, the `COMPLETE` timestamp is a **fleet-level finalization marker**:
all orders are marked complete together at 41.425 s, after the last carrier reaches
its final route target and the one-second feedback hold. It is not a one-second delay
after each individual shipment. This is a demo/replay convention, not a measured
warehouse business rule.

Each RL agent trained for 2,500 synthetic episodes. Learned actions were `move` in
clear/priority states and `wait` in yield-conflict state. This run observed zero RL
wait steps and zero safety overrides, so its successful clearance is evidence for
these routes and this seed—not proof that the learned yielding policy resolved an
actual conflict.

Use the checks below rather than relying only on a successful-looking animation:

### Motion and safety checks

- **All three carrier IDs appear** in telemetry and summaries.
- All carriers reach their configured route targets within the configured position
  and velocity tolerances.
- `observed_min_separation_m >= minimum_separation_m`.
- `collision_free` is true and collision events are zero.
- The end-of-run feedback hold preserves the final poses without collision.

The tolerance values are configured simulation criteria. Passing them demonstrates
this run met those criteria; it is not a real-world guarantee.

### Debugging note: final hold at the warehouse boundary

The failing run did not have a mover-to-mover collision: the diagnostic reported
0.96 m minimum carrier separation (above the configured 0.225 m) and no mover
collision. It did report a wall collision for C02 at the finalization step. C02 was at
approximately `(1.32, 0.109987)` m, with outward Y velocity `-0.019971` m/s; its
configured final tile center is at Y = 0.12 m near the outside edge of the warehouse.
The route-completion tolerance allowed that small residual speed, and the old
finalization loop sent zero XY acceleration rather than actively braking/holding.
The diagnosis therefore pointed to edge drift into a wall, not fleet interference.

The fix moves the completion dwell into `run_fleet`: it continues the bounded
position/velocity feedback toward each final route target and runs the same predictive
separation filter during the dwell. The focused three-carrier integration test now
checks the hold duration, final target error, final speed, and minimum clearance.

### Fulfillment checks

- There are three orders and each reaches `complete`.
- Each order contains all three expected SKU lines.
- Each line has one picker and one corresponding transfer to packing.
- A distinct lead carrier ships each order.
- Each order has timestamped transitions for picking, picked, packed, shipped, and
  complete.

### Model and optimizer checks

- Forecast metrics identify synthetic data and show the train/validation row counts.
- Demand MAE is measured in units; ETA MAE is measured in seconds.
- Each order has exactly one assigned candidate and each lead is unique.
- Read candidate rows to see why an option was route-feasible, its predicted ETA, and
  its priority score.

### RL checks

- `stage2_rl_training.csv` records episodes and learned Q values for each carrier.
- `stage2_rl_decisions.csv` records action changes observed during the run.
- A run may complete with zero policy waits if routes do not create an RL-level
  conflict; the learned policy can still be active and the safety filter remains
  authoritative.
- Do not interpret training return as warehouse productivity or safety certification.

### Visual outputs

![Final rendered simulation frame](../results/stage2_frame.png)

![Measured carrier routes and warehouse zones](../results/stage2_fleet_map.png)

![Annotated replay milestones](screenshots/replay_milestones.png)

The following six screenshots show the labeled replay at each major transition:

![Picking begins](screenshots/replay_01_picking.png)

![Picked and travelling to packing](screenshots/replay_02_picked.png)

![Packed at the team station](screenshots/replay_03_packed.png)

![Two orders shipped](screenshots/replay_04_shipping.png)

![All orders shipped](screenshots/replay_05_all_shipped.png)

![Complete after fleet finalization](screenshots/replay_06_complete.png)

The animated replay and phase screenshots are also included in the PDF. The replay is
the best way to see the sequence; the trace CSV is the best way to check exact values.
The full animation file is available at
[`stage2_animation.gif`](../results/stage2_animation.gif).

## 11. How this could help a warehouse

As a prototype, this architecture demonstrates how software might:

- coordinate multiple movers on a shared grid;
- keep pick, pack, and ship stages distinct;
- reserve inventory before promising it to an order;
- forecast demand and travel time;
- allocate scarce carriers to orders under simple constraints;
- keep an audit trail for movement and inventory changes.

It does **not** demonstrate real savings, throughput, safety certification, accurate
real-world forecasts, or readiness to connect to robots. Real deployment would need
validated facility maps, real WMS/WES data, calibrated sensors and dynamics, robust
fault handling, operational constraints, extensive tests, and human-supervised
validation.

## 12. Interview preparation

### A 30-second project explanation

“I built a Python and MuJoCo warehouse simulation with three carriers that
collaboratively pick SKU lines for multiple orders. It combines grid route planning,
closed-loop position/velocity feedback, a predictive clearance filter, synthetic
demand/ETA regression, HiGHS mixed-integer dispatch, and independent tabular
Q-learning yield policies. The run writes order, inventory, motion, forecast, and
policy outputs to CSV and visualizes them in a replay and dashboard. The ML data is
synthetic, so I present it as an architecture demonstration rather than a production
claim.”

### Likely questions and clear answers

**1. What is closed-loop control?**

The controller measures the current state, compares it with a goal, applies a
correction, and measures again. Here each simulation tick reads position and velocity
before computing the next acceleration.

**2. What is the plant?**

The plant is the thing being controlled. Here it is the simulated mover and warehouse
physics in MuJoCo.

**3. What is the setpoint?**

The desired value. Here it is the center of the next route tile.

**4. What is control error?**

The difference between the target and the measured position. The controller tries to
make that difference smaller.

**5. Why use both position and velocity?**

Position says where the mover is; velocity says how fast and in which direction it is
already moving. Velocity feedback helps brake before overshooting a tile.

**6. Is the simulation using ML to control every motor command?**

No. ML provides demand/ETA estimates for dispatch. RL chooses a high-level move/wait
preference. A feedback controller calculates XY acceleration, and a safety filter can
override unsafe motion.

**7. What is the difference between ML, RL, and optimization here?**

Regression predicts demand/ETA. RL learns a preference for move or wait in traffic
states. MILP optimization chooses which carrier leads each order under assignment
constraints.

**8. What does Q-learning learn?**

It estimates how good each action is in each traffic state. It updates that estimate
from synthetic reward and next-state examples.

**9. What is epsilon-greedy exploration?**

Most of the time the agent chooses its best-known action; sometimes it tries a random
action so it can learn alternatives.

**10. What is a reward?**

A numeric signal that says whether an action was useful. In this demo, safe progress
is rewarded and moving into a yield conflict is penalized.

**11. What is a MILP?**

A mixed-integer linear program. It optimizes a linear score subject to linear rules,
with some choices restricted to whole-number values such as zero or one.

**12. Why are assignment variables binary?**

An order/carrier pair is either selected or not selected; a fractional assignment such
as 0.4 of a carrier does not make operational sense.

**13. What prevents a carrier from taking two orders?**

The optimization constraint limits each carrier to at most one lead assignment in
this batch.

**14. How do you know the forecast is good?**

I report MAE on held-out synthetic examples, separate from the training rows. That
checks the code path, but it does not prove real-world accuracy because the data is
synthetic.

**15. What is MAE?**

The average absolute difference between predicted and known values. It is in the
target’s units, such as units of demand or seconds of ETA.

**16. How does the code avoid double-selling inventory?**

It reserves requested quantities and calculates available stock as on-hand minus
reserved. Transfers and shipments update on-hand quantities and write transactions.

**17. How are collisions prevented?**

The grid planner excludes blocked cells and checks planned segments against parked
movers. At run time, a safety filter predicts next positions and the MuJoCo world
checks actual collisions and minimum center separation.

**18. Why is there a separate safety filter if RL can choose WAIT?**

RL is a learned preference and can be wrong. The safety filter is a deterministic
guard that can override it.

**19. Does it learn from the completed run?**

No. Motion feedback uses current simulation measurements each tick, but model fitting
and RL training happen before the run. The saved trace is evaluated afterward; it is
not automatically used to retrain the models.

**20. Why use several packing slots?**

Several movers cannot safely occupy the same physical point. Separate slots allow a
team rendezvous while respecting the configured center clearance.

**21. Why stagger departures from packing?**

Their outbound paths share narrow areas. Route-safe groups let independent lanes move
together while preventing conflicting approaches.

**22. What is a waypoint?**

A point the route follower must reach before proceeding to the next point.

**23. What is the difference between route planning and control?**

Route planning chooses which tiles to visit. Control continuously steers toward the
current tile despite small position/velocity errors.

**24. What do you mean by synthetic data?**

Generated examples created by code, not collected from warehouse operations.

**25. What would you improve before production?**

Use real historical demand and travel data; validate on facilities and edge cases;
improve multi-agent path planning; test sensor delays and failures; add monitoring and
human override; compare against a deterministic baseline; and obtain safety review.

### Terms to memorize

| Term | Simple meaning |
|---|---|
| Agent | A decision-maker, here one carrier’s RL policy. |
| State | A summary of the current situation, such as clear or conflict. |
| Action | A choice, here move or wait. |
| Policy | A rule for choosing actions from states. |
| Feedback | Using new measurements to adjust the next command. |
| Setpoint | The desired position or value. |
| Waypoint | An intermediate route target. |
| Clearance | Required safe distance between mover centers. |
| SKU | A code identifying a product type. |
| Reservation | Stock set aside for an order but not yet physically moved. |
| ETA | Estimated time of arrival. |
| MAE | Average absolute prediction error. |
| MILP | Optimization with linear rules and some whole-number decisions. |
| Synthetic | Generated by a program rather than measured from real operations. |

## 13. Reproduce and validate

From the project directory:

```powershell
python -m scripts.run_demo
python -m pytest -q
python -m streamlit run dashboard/app.py
```

The `results/` directory is regenerated by the demo. Check the timestamps before
analyzing output so an older run is not mistaken for the latest one.
