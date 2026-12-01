"""Stage 2 layout, collision, state-machine, and deterministic-control tests."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from magwarehouse.learning.dispatch import dispatch_orders
from magwarehouse.learning.forecasts import train_forecasters
from magwarehouse.learning.rl_policy import (
    TrafficAction,
    TrafficState,
    train_yield_agents,
)
from magwarehouse.sim.carrier import Carrier, CarrierState
from magwarehouse.sim.inventory import InventoryLedger
from magwarehouse.sim.layout import WarehouseLayout
from magwarehouse.sim.motion import run_fleet, run_to_target
from magwarehouse.sim.orders import FulfillmentOrder, OrderStatus
from magwarehouse.sim.traffic import carrier_priority_ranks, plan_transfers
from magwarehouse.sim.world import MagWarehouseWorld

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config() -> dict:
    return yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))


def make_world(seed: int, render_mode: str | None = None) -> MagWarehouseWorld:
    config = load_config()
    layout = WarehouseLayout.from_config(config["layout"])
    starts = [layout.first_tile(task["start_zone"]) for task in config["carriers"]]
    targets = [layout.first_tile(task["target_zone"]) for task in config["carriers"]]
    return MagWarehouseWorld(
        layout,
        config["simulation"],
        starts,
        targets,
        seed=seed,
        render_mode=render_mode,
    )


def test_layout_exposes_zones_and_restricted_tiles() -> None:
    layout = WarehouseLayout.from_config(load_config()["layout"])
    assert layout.tiles[1, 1] == 0
    assert layout.first_tile("receiving") == (0, 0)
    assert layout.zone_at((3, 0)) == "storage"
    assert layout.zone_at((2, 2)) is None


def test_layout_rejects_a_zone_on_a_hole() -> None:
    config = load_config()["layout"]
    config["zones"]["storage"] = [[1, 1]]
    with pytest.raises(ValueError, match="restricted"):
        WarehouseLayout.from_config(config)


def test_collision_adapter_and_target_validation() -> None:
    world = make_world(seed=42)
    try:
        world.validate_target_xy(world.target_xy[0], 0)
        outside = world.env.get_mover_qpos(world.env.mover_names, add_noise=False)
        outside[0] = [10.0, 10.0, 0.002, 1.0, 0.0, 0.0, 0.0]
        assert world.collision_detected(outside)
        with pytest.raises(ValueError, match="wall-clear"):
            world.validate_target_xy(outside[0, :2], 0)
        overlapping = world.env.get_mover_qpos(world.env.mover_names, add_noise=False)
        overlapping[1, :2] = overlapping[0, :2]
        assert world.collision_detected(overlapping)
    finally:
        world.close()


def test_carrier_rejects_invalid_state_transition() -> None:
    carrier = Carrier("C01", (0, 0))
    with pytest.raises(ValueError, match="invalid carrier transition"):
        carrier.transition(CarrierState.PICKING)
    carrier.transition(CarrierState.ASSIGNED)
    carrier.transition(CarrierState.MOVING)
    assert carrier.state is CarrierState.MOVING


def test_same_seed_trace_and_rgb_frame_capture() -> None:
    first = make_world(seed=42, render_mode="rgb_array")
    second = make_world(seed=42)
    frames: list[np.ndarray] = []
    try:
        first_trace = run_to_target(first, mover_index=0, frame_callback=frames.append, frame_stride=1000)
        second_trace = run_to_target(second, mover_index=0)
        assert first_trace == second_trace
        assert np.linalg.norm(first.target_xy[0] - np.array(first_trace[-1][2:4])) <= 0.02
        assert len(frames) >= 2
        assert frames[0].shape == frames[-1].shape
    finally:
        first.close()
        second.close()


def test_transfer_planner_preserves_waypoints_and_routes_all_carriers() -> None:
    config = load_config()
    layout = WarehouseLayout.from_config(config["layout"])
    tile_size = layout.tile_size_m
    plans = plan_transfers(
        layout,
        config["carriers"],
        lambda tile: np.array([(tile[0] + 0.5) * tile_size[0], (tile[1] + 0.5) * tile_size[1]]),
        minimum_separation_m=0.225,
    )
    assert {plan.carrier_id for plan in plans} == {"C01", "C02", "C03"}
    packing_tile = layout.first_tile("packing")
    order_plan = next(plan for plan in plans if plan.carrier_id == "C02")
    assert packing_tile in order_plan.route
    assert order_plan.route[-1] == layout.first_tile("shipping")


def test_synthetic_forecasters_have_reproducible_holdout_metrics() -> None:
    first = train_forecasters(seed=42, row_count=128)
    second = train_forecasters(seed=42, row_count=128)
    assert first.demand_mae == second.demand_mae
    assert first.eta_mae == second.eta_mae
    assert first.demand_mae < 0.4
    assert first.eta_mae < 0.3
    assert first.predict_demand("SKU-A", 9, 1, 6, 1) >= 0
    assert first.predict_eta(0.0, 0) >= 0

def test_fleet_agents_move_together_without_clearance_breach() -> None:
    config = load_config()
    layout = WarehouseLayout.from_config(config["layout"])
    carrier_ids = [str(task["id"]) for task in config["carriers"]]
    world = make_world(seed=42)
    plans = plan_transfers(layout, config["carriers"], world.tile_position, world.minimum_separation_m)
    arrivals: list[tuple[str, tuple[int, int], float]] = []
    orders = [FulfillmentOrder.from_config(spec) for spec in config["orders"]]
    ledger = InventoryLedger(config["inventory"])
    ledger.reserve(orders[0].order_id, orders[0].sku, orders[0].source_zone, orders[0].quantity, 0.0)
    forecasts = train_forecasters(seed=42, row_count=128)
    dispatch = dispatch_orders(orders, plans, layout, ledger, forecasts, solver="highs")
    agents, _ = train_yield_agents(carrier_ids, seed=42, episodes=2500)
    priorities = carrier_priority_ranks(plans)
    assert orders[0].carrier_id == "C02"
    assert dispatch.decisions[0]["solver"] == "highs"
    assert priorities["C01"] < priorities["C03"] < priorities["C02"]
    assert agents["C02"].choose_action(TrafficState.CONFLICT_YIELD) is TrafficAction.WAIT
    try:
        result = run_fleet(
            world,
            carrier_ids,
            {plan.carrier_id: plan.route for plan in plans},
            on_tile_reached=lambda carrier_id, tile, time_s: arrivals.append((carrier_id, tile, time_s)),
            yield_agents=agents,
            priority_ranks=priorities,
        )
        assert all(result.traces[carrier_id][0][1] == 0.0 for carrier_id in carrier_ids)
        assert all(
            np.linalg.norm(np.asarray(result.traces[carrier_id][100][2:4]) - world.start_xy[index]) > 0.001
            for index, carrier_id in enumerate(carrier_ids)
        )
        assert len({len(result.traces[carrier_id]) for carrier_id in carrier_ids}) == 1
        assert max(result.completion_times_s.values()) == pytest.approx(float(world.env.data.time))
        assert world.minimum_observed_separation_m >= world.minimum_separation_m
        assert result.decision_counts["C02"]["wait"] > 0
        assert any(
            event["carrier_id"] == "C02" and event["action"] == "wait"
            for event in result.policy_events
        )
        c02_arrivals = [tile for carrier_id, tile, _ in arrivals if carrier_id == "C02"]
        assert c02_arrivals.index(layout.first_tile("packing")) < c02_arrivals.index(
            layout.first_tile("shipping")
        )
    finally:
        world.close()


def test_inventory_reservation_transfer_and_order_completion() -> None:
    ledger = InventoryLedger([{"sku": "SKU-A", "zone": "picking", "on_hand": 3}])
    order = FulfillmentOrder("O-1", "C01", "SKU-A", 2, "picking", "packing", "shipping")
    ledger.reserve(order.order_id, order.sku, order.source_zone, order.quantity, 0.0)
    order.transition(OrderStatus.RESERVED, 0.0)
    assert ledger.available("SKU-A", "picking") == 1
    with pytest.raises(ValueError, match="insufficient"):
        ledger.reserve("O-2", "SKU-A", "picking", 2, 0.0)
    with pytest.raises(ValueError, match="positive integer"):
        ledger.reserve("O-bad", "SKU-A", "picking", 1.5, 0.0)

    order.transition(OrderStatus.PICKING, 1.0)
    ledger.transfer_reserved(order.order_id, order.sku, "picking", "packing", 2, 2.0)
    order.transition(OrderStatus.PACKED, 2.0)
    ledger.ship(order.order_id, order.sku, "packing", 2, 3.0)
    order.transition(OrderStatus.SHIPPED, 3.0)
    order.transition(OrderStatus.COMPLETE, 3.0)

    assert order.status is OrderStatus.COMPLETE
    assert ledger.available("SKU-A", "picking") == 1
    assert ledger.on_hand[("SKU-A", "packing")] == 0
    assert [entry["event"] for entry in ledger.transactions] == ["reserved", "transferred", "shipped"]
