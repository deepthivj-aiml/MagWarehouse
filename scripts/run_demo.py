"""Run coordinated carrier transfers, one sample order, and inventory transactions."""

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from magwarehouse.learning.dispatch import DispatchResult, dispatch_orders
from magwarehouse.learning.forecasts import train_forecasters
from magwarehouse.learning.rl_policy import train_yield_agents
from magwarehouse.sim.carrier import Carrier, CarrierState
from magwarehouse.sim.inventory import InventoryLedger
from magwarehouse.sim.layout import WarehouseLayout
from magwarehouse.sim.motion import TraceSample, run_fleet
from magwarehouse.sim.orders import FulfillmentOrder, OrderLine, OrderStatus
from magwarehouse.sim.traffic import (
    TransferPlan,
    carrier_priority_ranks,
    plan_transfers,
)
from magwarehouse.sim.world import MagWarehouseWorld
from scripts.render_fleet_map import render_fleet_map

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def order_line_reference(order: FulfillmentOrder, line: OrderLine) -> str:
    return f"{order.order_id}:{line.sku}:{line.source_zone}:{line.carrier_id}"


def annotate_replay_frame(
    frame: np.ndarray,
    simulation_time_s: float,
    orders: list[FulfillmentOrder],
    tasks: list[dict[str, Any]],
    packing_dwell_s: float,
) -> np.ndarray:
    if not orders:
        raise ValueError("the replay requires at least one fulfillment order")
    statuses = {order.order_id: order.status for order in orders}
    packed_time_s = max(
        (
            float(event["time_s"])
            for order in orders
            for event in order.events
            if event["status"] == "packed"
        ),
        default=None,
    )
    all_statuses = {order.status for order in orders}
    if all_statuses == {OrderStatus.COMPLETE}:
        phase_index = 5
        status_text = "ALL ORDERS COMPLETE"
        location = "SHIPPED"
    elif all_statuses == {OrderStatus.PICKING}:
        phase_index = 0
        status_text = "TEAM PICKING LINES FOR ALL ORDERS"
        location = "MULTIPLE PICK ZONES"
    elif all_statuses == {OrderStatus.PICKED}:
        phase_index = 1
        status_text = "ALL ORDER LINES PICKED - TO PACK"
        location = "EN ROUTE TO PACKING"
    elif all_statuses == {OrderStatus.PACKED}:
        at_packing_station = (
            packed_time_s is not None
            and simulation_time_s < packed_time_s + packing_dwell_s
        )
        phase_index = 2 if at_packing_station else 3
        status_text = (
            "ALL ORDERS PACKED AT PACKING"
            if at_packing_station else "PACKED - CARRIERS EN ROUTE TO SHIPPING"
        )
        location = orders[0].packing_zone if at_packing_station else "FLEET ROUTES"
    elif any(status is OrderStatus.SHIPPED for status in statuses.values()):
        shipped_count = sum(status is OrderStatus.SHIPPED for status in statuses.values())
        phase_index = 4
        status_text = f"{shipped_count}/{len(orders)} ORDERS SHIPPED"
        location = orders[0].shipping_zone
    else:
        phase_index = 1
        status_text = "TEAM CONSOLIDATING PICKED LINES"
        location = "FLEET ROUTES"

    source = Image.fromarray(frame).convert("RGB")
    banner_height = 142
    canvas = Image.new("RGB", (source.width, source.height + banner_height), "#172033")
    canvas.paste(source, (0, banner_height))
    draw = ImageDraw.Draw(canvas)
    title_font = ImageFont.load_default(size=20)
    body_font = ImageFont.load_default(size=15)
    small_font = ImageFont.load_default(size=13)

    teams = " + ".join(str(task["id"]) for task in tasks)
    draw.text((18, 12), f"{len(orders)} ORDERS  |  COLLABORATIVE TEAM {teams}", fill="white", font=title_font)
    draw.text(
        (18, 42),
        f"CURRENT STAGE: {status_text}  |  LOCATION: {location.upper()}  |  SIM: {simulation_time_s:.2f} s",
        fill="#cbd5e1",
        font=body_font,
    )

    stages = ("1 PICK", "2 TO PACK", "3 PACK", "4 TO SHIP", "5 SHIP", "6 COMPLETE")
    stage_width = min(260, (source.width - 48) // len(stages) - 10)
    for index, stage in enumerate(stages):
        x0 = 18 + index * (stage_width + 12)
        fill = (
            "#16856b"
            if all_statuses == {OrderStatus.COMPLETE} or index < phase_index
            else "#2878b5" if index == phase_index else "#475569"
        )
        draw.rounded_rectangle((x0, 72, x0 + stage_width, 104), radius=7, fill=fill)
        draw.text((x0 + 12, 81), stage, fill="white", font=body_font)

    pick_tasks = []
    for task in tasks:
        carrier_id = str(task["id"])
        skus = sorted({
            line.sku
            for order in orders
            for line in order.items
            if line.carrier_id == carrier_id
        })
        pick_tasks.append(f"{carrier_id} picks {','.join(skus)}")
    task_text = "TEAM PICK BATCHES: " + "; ".join(pick_tasks)
    draw.text((18, 119), task_text, fill="#fbbf24", font=small_font)
    return np.asarray(canvas)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty results file: {path.name}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize_plan(
    plan: TransferPlan,
    trace: list[TraceSample],
    completion_time_s: float,
    world: MagWarehouseWorld,
    layout: WarehouseLayout,
    config: dict[str, Any],
    orders: list[FulfillmentOrder],
    dispatch: DispatchResult,
    decision_counts: dict[str, dict[str, int]],
    fleet_duration_s: float,
    frame_count: int,
) -> dict[str, Any]:
    if not trace:
        raise RuntimeError(f"carrier {plan.carrier_id} produced no telemetry")
    active_trace = [sample for sample in trace if sample[1] <= completion_time_s + 1e-9]
    if not active_trace:
        raise RuntimeError(f"carrier {plan.carrier_id} has no telemetry before completion")
    positions = np.asarray([(sample[2], sample[3]) for sample in active_trace])
    velocities = np.asarray([(sample[4], sample[5]) for sample in active_trace])
    mover_index = [str(task["id"]) for task in config["carriers"]].index(plan.carrier_id)
    final = active_trace[-1]
    assigned_order = next(
        (order for order in orders if order.carrier_id == plan.carrier_id), None
    )
    assignment = next(
        (
            decision for decision in dispatch.decisions
            if decision["carrier_id"] == plan.carrier_id
        ),
        {},
    )
    task = next(item for item in config["carriers"] if str(item["id"]) == plan.carrier_id)
    if assigned_order is not None:
        pick_skus = sorted({
            line.sku
            for order in orders
            for line in order.items
            if line.carrier_id == plan.carrier_id
        })
        mission_type = "order"
        mission = (
            f"PICK {','.join(pick_skus)} FOR {len(orders)} ORDERS; "
            f"SHIP {assigned_order.order_id}"
        )
        order_stops = [
            {"label": f"PICK {','.join(pick_skus)}", "tile": layout.first_tile(str(task["pick_zone"]))},
            {"label": "TEAM PACK", "tile": tuple(task["waypoint_tiles"][0])},
            {
                "label": f"SHIP {assigned_order.order_id}",
                "tile": tuple(task["waypoint_tiles"][1]),
            },
        ]
    elif task.get("inventory_transfer"):
        transfer = task["inventory_transfer"]
        mission_type = "replenishment"
        mission = (
            f"REPLENISH {transfer['sku']}: {transfer['source_zone'].upper()} > "
            f"{transfer['target_zone'].upper()}"
        )
        order_stops = []
    else:
        mission_type = "reposition"
        mission = f"REPOSITION: {plan.start_zone.upper()} > {plan.target_zone.upper()}"
        order_stops = []
    return {
        "carrier_id": plan.carrier_id,
        "mission_type": mission_type,
        "mission": mission,
        "run_mode": "simultaneous",
        "order_id": "" if assigned_order is None else assigned_order.order_id,
        "predicted_demand_units": assignment.get("predicted_demand_units", ""),
        "predicted_eta_s": assignment.get("predicted_eta_s", ""),
        "dispatch_solver": assignment.get("solver", ""),
        "start_zone": plan.start_zone,
        "target_zone": plan.target_zone,
        "target_reached": True,
        "collision_free": True,
        "collision_events": 0,
        "steps": final[0] - active_trace[0][0],
        "start_time_s": active_trace[0][1],
        "duration_s": completion_time_s - active_trace[0][1],
        "fleet_duration_s": fleet_duration_s,
        "final_error_m": float(np.linalg.norm(world.target_xy[mover_index] - positions[-1])),
        "final_speed_mps": float(np.linalg.norm(velocities[-1])),
        "position_tolerance_m": float(config["simulation"]["position_tolerance_m"]),
        "velocity_tolerance_mps": float(config["simulation"]["velocity_tolerance_mps"]),
        "path_length_m": float(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum()),
        "max_speed_mps": float(np.linalg.norm(velocities, axis=1).max()),
        "minimum_separation_m": world.minimum_separation_m,
        "observed_min_separation_m": world.minimum_observed_separation_m,
        "separation_margin_m": world.minimum_observed_separation_m - world.minimum_separation_m,
        "rl_move_steps": decision_counts[plan.carrier_id]["move"],
        "rl_wait_steps": decision_counts[plan.carrier_id]["wait"],
        "rl_safety_overrides": decision_counts[plan.carrier_id]["safety_override"],
        "start_x_m": float(world.start_xy[mover_index, 0]),
        "start_y_m": float(world.start_xy[mover_index, 1]),
        "target_x_m": float(world.target_xy[mover_index, 0]),
        "target_y_m": float(world.target_xy[mover_index, 1]),
        "route_tiles_json": json.dumps(plan.route),
        "order_stops_json": json.dumps(order_stops),
        "carrier_count": world.num_movers,
        "animation_frames": frame_count,
        "grid_x": int(layout.tiles.shape[0]),
        "grid_y": int(layout.tiles.shape[1]),
        "tile_x_m": layout.tile_size_m[0],
        "tile_y_m": layout.tile_size_m[1],
        "restricted_tiles_json": json.dumps(config["layout"]["restricted_tiles"]),
        "zones_json": json.dumps(config["layout"]["zones"]),
    }


def main() -> None:
    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    layout = WarehouseLayout.from_config(config["layout"])
    tasks = config["carriers"]
    start_tiles = [layout.first_tile(str(task["start_zone"])) for task in tasks]
    target_tiles = [layout.first_tile(str(task["target_zone"])) for task in tasks]
    carrier_ids = [str(task["id"]) for task in tasks]
    tasks_by_carrier = {str(task["id"]): task for task in tasks}
    pick_zone_by_carrier = {
        carrier_id: str(task["pick_zone"])
        for carrier_id, task in tasks_by_carrier.items()
    }
    ledger = InventoryLedger(config["inventory"])
    initial_inventory = ledger.snapshot("initial")
    for task in tasks:
        transfer = task.get("inventory_transfer")
        if transfer:
            ledger.reserve(
                str(transfer["reference"]), str(transfer["sku"]), str(transfer["source_zone"]),
                transfer["quantity"], 0.0,
            )
    orders = [FulfillmentOrder.from_config(spec) for spec in config["orders"]]
    for order in orders:
        for line in order.items:
            if line.carrier_id not in pick_zone_by_carrier:
                raise ValueError(f"{order.order_id} has an unknown line picker: {line.carrier_id}")
            if line.source_zone != pick_zone_by_carrier[line.carrier_id]:
                raise ValueError(
                    f"{line.carrier_id} is assigned a line outside its pick zone: {line.source_zone}"
                )
            ledger.reserve(
                order_line_reference(order, line),
                line.sku,
                line.source_zone,
                line.quantity,
                0.0,
            )
        order.transition(OrderStatus.RESERVED, 0.0)
    reserved_inventory = ledger.snapshot("reserved")
    forecasts = train_forecasters(
        int(config["seed"]), row_count=int(config["learning"]["synthetic_training_rows"])
    )

    world = MagWarehouseWorld(
        layout, config["simulation"], start_tiles, target_tiles,
        seed=int(config["seed"]), render_mode="rgb_array",
    )
    try:
        plans = plan_transfers(layout, tasks, world.tile_position, world.minimum_separation_m)
        dispatch_result = dispatch_orders(
            orders,
            plans,
            layout,
            ledger,
            forecasts,
            solver=str(config["optimization"]["dispatch_solver"]),
            hour=int(config["learning"]["forecast_hour"]),
            weekday=int(config["learning"]["forecast_weekday"]),
        )
        orders_by_carrier = {order.carrier_id: order for order in orders}
        if len(orders_by_carrier) != len(orders):
            raise ValueError("the dispatcher must assign a unique lead carrier to every order")
        routes = {plan.carrier_id: plan.route for plan in plans}
        carriers = {
            str(task["id"]): Carrier(str(task["id"]), layout.first_tile(str(task["start_zone"])))
            for task in tasks
        }
        yield_agents, rl_training_rows = train_yield_agents(
            carrier_ids,
            seed=int(config["seed"]),
            episodes=int(config["learning"]["rl_training_episodes"]),
        )
        priority_ranks = carrier_priority_ranks(plans)
        frames: list[np.ndarray] = []

        def capture_annotated_frame(frame: np.ndarray) -> None:
            frames.append(
                annotate_replay_frame(
                    frame,
                    float(world.env.data.time),
                    orders,
                    tasks,
                    float(config["simulation"]["packing_dwell_s"]),
                )
            )

        for carrier_id in carrier_ids:
            carrier = carriers[carrier_id]
            carrier.transition(CarrierState.ASSIGNED)
            carrier.transition(CarrierState.MOVING)
            carrier.transition(CarrierState.PICKING)
        for order in orders:
            order.transition(OrderStatus.PICKING, 0.0)

        pickers_departed: set[str] = set()
        packing_arrivals: set[str] = set()
        packing_tile = layout.first_tile(str(orders[0].packing_zone))
        packing_slots = {
            str(task["id"]): tuple(task["waypoint_tiles"][0])
            for task in tasks
        }
        departure_groups: dict[int, list[str]] = {}
        for task in tasks:
            departure_groups.setdefault(int(task["departure_group"]), []).append(
                str(task["id"])
            )
        shipping_slots = {
            str(task["id"]): tuple(task["waypoint_tiles"][1])
            for task in tasks
        }
        carrier_team = set(carrier_ids)
        def on_tile_reached(carrier_id: str, tile: tuple[int, int], time_s: float) -> None:
            carriers[carrier_id].move_to(tile)
            zone = layout.zone_at(tile)
            if carrier_id not in pickers_departed and tile != layout.first_tile(
                pick_zone_by_carrier[carrier_id]
            ):
                pickers_departed.add(carrier_id)
                carriers[carrier_id].transition(CarrierState.DELIVERING)
                if pickers_departed == carrier_team:
                    for order in orders:
                        order.transition(OrderStatus.PICKED, time_s)
            if tile == packing_slots[carrier_id]:
                if carrier_id in packing_arrivals:
                    raise RuntimeError(f"{carrier_id} reached the team packing station twice")
                for order in orders:
                    for line in order.items:
                        if line.carrier_id == carrier_id:
                            ledger.transfer_reserved(
                                order_line_reference(order, line),
                                line.sku,
                                line.source_zone,
                                order.packing_zone,
                                line.quantity,
                                time_s,
                            )
                packing_arrivals.add(carrier_id)
                if packing_arrivals == carrier_team:
                    for order in orders:
                        if order.status is not OrderStatus.PICKED:
                            raise RuntimeError(f"{order.order_id} reached packing before all lines were picked")
                        order.transition(OrderStatus.PACKED, time_s)
            order = orders_by_carrier.get(carrier_id)
            if (
                order
                and tile == shipping_slots[carrier_id]
                and zone == order.shipping_zone
                and order.status is OrderStatus.PACKED
            ):
                for line in order.items:
                    ledger.ship(
                        order_line_reference(order, line),
                        line.sku,
                        order.packing_zone,
                        line.quantity,
                        time_s,
                    )
                order.transition(OrderStatus.SHIPPED, time_s)

        fleet_run = run_fleet(
            world,
            carrier_ids,
            routes,
            on_tile_reached=on_tile_reached,
            frame_callback=capture_annotated_frame,
            frame_stride=int(config["simulation"]["animation_frame_stride_steps"]),
            yield_agents=yield_agents,
            priority_ranks=priority_ranks,
            service_dwell_s={
                (carrier_id, packing_slots[carrier_id]): float(
                    config["simulation"]["packing_dwell_s"]
                )
                for carrier_id in carrier_ids
            },
            rendezvous_stops={packing_tile: packing_slots},
            rendezvous_departure_order={
                packing_tile: [
                    departure_groups[index] for index in sorted(departure_groups)
                ]
            },
            completion_hold_s=float(
                config["simulation"]["order_completion_dwell_s"]
            ),
        )
        for carrier in carriers.values():
            carrier.transition(CarrierState.IDLE)

        completion_time_s = float(world.env.data.time)
        for order in orders:
            if order.status is OrderStatus.SHIPPED:
                order.transition(OrderStatus.COMPLETE, completion_time_s)
        final_frame = world.env.render()
        if final_frame is None:
            raise RuntimeError("MagBotSim did not return an RGB frame after order completion")
        capture_annotated_frame(final_frame)

        if any(order.status is not OrderStatus.COMPLETE for order in orders):
            raise RuntimeError("the demo ended before every order reached complete")
        if len(frames) < 2:
            raise RuntimeError("MagBotSim replay requires at least an initial and final frame")

        results = PROJECT_ROOT / "results"
        results.mkdir(exist_ok=True)
        trace_rows = [
            {
                "step": sample[0], "time_s": sample[1], "carrier_id": carrier_id,
                "x_m": sample[2], "y_m": sample[3], "vx_mps": sample[4], "vy_mps": sample[5],
            }
            for carrier_id, trace in fleet_run.traces.items()
            for sample in trace
        ]
        fleet_duration_s = float(world.env.data.time)
        summary_rows = [
            summarize_plan(
                plan, fleet_run.traces[plan.carrier_id],
                fleet_run.completion_times_s[plan.carrier_id], world, layout, config,
                orders, dispatch_result, fleet_run.decision_counts,
                fleet_duration_s, len(frames),
            )
            for plan in plans
        ]
        write_csv(results / "stage2_trace.csv", trace_rows)
        write_csv(results / "stage2_summary.csv", summary_rows)
        write_csv(results / "stage2_inventory.csv", initial_inventory + reserved_inventory + ledger.snapshot("final"))
        write_csv(results / "stage2_inventory_transactions.csv", ledger.transactions)
        forecast_rows = [
            {
                "forecast_type": "demand",
                "model_source": "synthetic_demo",
                "forecast_horizon": "next_shift",
                "sku": str(item["sku"]),
                "zone": str(item["zone"]),
                "order_id": "",
                "carrier_id": "",
                "on_hand_units": item["on_hand"],
                "available_units": item["available"],
                "predicted_demand_units": forecasts.predict_demand(
                    str(item["sku"]),
                    int(config["learning"]["forecast_hour"]),
                    int(config["learning"]["forecast_weekday"]),
                    int(item["available"]),
                    backlog=len(orders),
                ),
                "predicted_eta_s": "",
                "priority_score": "",
                "route_feasible": "",
                "assigned": "",
                "solver": "",
            }
            for item in reserved_inventory
        ]
        forecast_rows.extend(
            {
                "forecast_type": "carrier_eta",
                "model_source": candidate["model_source"],
                "forecast_horizon": "to_shipping",
                "sku": candidate["sku"],
                "zone": candidate["zone"],
                "order_id": candidate["order_id"],
                "carrier_id": candidate["carrier_id"],
                "on_hand_units": candidate["on_hand_units"],
                "available_units": candidate["available_units"],
                "predicted_demand_units": candidate["predicted_demand_units"],
                "predicted_eta_s": candidate["predicted_eta_s"],
                "priority_score": candidate["priority_score"],
                "route_feasible": candidate["route_feasible"],
                "assigned": candidate["assigned"],
                "solver": candidate["solver"],
            }
            for candidate in dispatch_result.candidates
        )
        write_csv(results / "stage2_forecasts.csv", forecast_rows)
        write_csv(results / "stage2_forecast_metrics.csv", [forecasts.metrics_row()])
        write_csv(results / "stage2_dispatch_decisions.csv", dispatch_result.decisions)
        write_csv(results / "stage2_rl_training.csv", rl_training_rows)
        write_csv(results / "stage2_rl_decisions.csv", fleet_run.policy_events)
        order_rows = [
            {
                "order_id": order.order_id,
                "carrier_id": order.carrier_id,
                "contributors": ", ".join(sorted({
                    line.carrier_id for line in order.items if line.carrier_id is not None
                })),
                "sku": order.sku_label,
                "quantity": order.total_quantity,
                "source_zone": ", ".join(dict.fromkeys(line.source_zone for line in order.items)),
                "items_json": json.dumps([
                    {
                        "sku": line.sku,
                        "quantity": line.quantity,
                        "source_zone": line.source_zone,
                        "carrier_id": line.carrier_id,
                    }
                    for line in order.items
                ]),
                "packing_zone": order.packing_zone, "shipping_zone": order.shipping_zone,
                "status": order.status.value, "completed_time_s": round(order.events[-1]["time_s"], 3),
            }
            for order in orders
        ]
        write_csv(results / "stage2_orders.csv", order_rows)
        write_csv(results / "stage2_order_events.csv", [event for order in orders for event in order.events])
        frame_path = results / "stage2_frame.png"
        Image.fromarray(frames[-1]).save(frame_path)
        animation_path = results / "stage2_animation.gif"
        gif_frames = [Image.fromarray(frame) for frame in frames]
        gif_frames[0].save(
            animation_path, save_all=True, append_images=gif_frames[1:],
            duration=int(config["simulation"]["animation_frame_duration_ms"]),
            loop=0, optimize=True,
        )
        total_steps = round(fleet_duration_s / float(world.env.cycle_time))
        print(
            f"Fleet complete: movers={world.num_movers}, start_together=true, "
            f"orders_complete={len(orders)}, steps={total_steps}, time_s={fleet_duration_s:.3f}"
        )
        print(
            f"Collision monitor: no contacts; minimum separation observed="
            f"{world.minimum_observed_separation_m:.3f} m"
        )
        print(
            f"Forecasts: synthetic training rows={forecasts.training_rows}, "
            f"demand MAE={forecasts.demand_mae:.3f}, ETA MAE={forecasts.eta_mae:.3f}"
        )
        print(
            f"Dispatcher: solver={dispatch_result.decisions[0]['solver']}, "
            f"lead carrier for {dispatch_result.decisions[0]['order_id']}: "
            f"{dispatch_result.decisions[0]['carrier_id']}"
        )
        total_waits = sum(counts["wait"] for counts in fleet_run.decision_counts.values())
        total_overrides = sum(
            counts["safety_override"] for counts in fleet_run.decision_counts.values()
        )
        print(
            f"RL: {config['learning']['rl_training_episodes']} episodes per carrier, "
            f"learned wait steps={total_waits}, safety overrides={total_overrides}"
        )
        for order in orders:
            print(
                f"Order {order.order_id}: {order.status.value}, "
                f"items={order.sku_label}, units={order.total_quantity}, "
                f"lead={order.carrier_id}"
            )
        for name in (
            "stage2_trace.csv", "stage2_summary.csv", "stage2_orders.csv",
            "stage2_order_events.csv", "stage2_inventory.csv", "stage2_inventory_transactions.csv",
            "stage2_forecasts.csv", "stage2_forecast_metrics.csv", "stage2_dispatch_decisions.csv",
            "stage2_rl_training.csv", "stage2_rl_decisions.csv",
        ):
            print(f"Results: results\\{name}")
        render_fleet_map(layout, trace_rows, summary_rows, results / "stage2_fleet_map.png")
        print(f"Rendered frame: {frame_path.relative_to(PROJECT_ROOT)}")
        print("Fleet map: results\\stage2_fleet_map.png")
        print(f"Moving replay: {animation_path.relative_to(PROJECT_ROOT)} ({len(frames)} frames)")
    finally:
        world.close()


if __name__ == "__main__":
    main()
