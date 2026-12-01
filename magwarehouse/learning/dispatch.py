"""Assign orders to route-feasible carriers using demand and ETA forecasts."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from magwarehouse.sim.inventory import InventoryLedger
from magwarehouse.sim.layout import Tile, WarehouseLayout
from magwarehouse.sim.orders import FulfillmentOrder
from magwarehouse.sim.traffic import TransferPlan

from .forecasts import ForecastBundle


@dataclass(frozen=True)
class DispatchResult:
    decisions: list[dict[str, Any]]
    candidates: list[dict[str, Any]]


def dispatch_orders(
    orders: Sequence[FulfillmentOrder],
    plans: Sequence[TransferPlan],
    layout: WarehouseLayout,
    inventory: InventoryLedger,
    forecasts: ForecastBundle,
    solver: str = "highs",
    hour: int = 9,
    weekday: int = 1,
) -> DispatchResult:
    """Optimize route-feasible order assignments using predicted demand and ETA."""
    if solver not in {"highs", "gurobi"}:
        raise ValueError(f"unsupported dispatch solver: {solver}")
    if not orders or len({order.order_id for order in orders}) != len(orders):
        raise ValueError("dispatch requires at least one uniquely identified order")
    variables: list[dict[str, Any]] = []
    by_order: dict[str, list[int]] = {}
    candidates: list[dict[str, Any]] = []
    for order in orders:
        item_availability = [
            inventory.available(item.sku, item.source_zone) for item in order.items
        ]
        available_stock = sum(item_availability)
        demand = sum(
            forecasts.predict_demand(
                item.sku, hour, weekday, available, backlog=len(orders)
            )
            for item, available in zip(order.items, item_availability)
        )
        for plan in plans:
            route_feasible = _route_supports_order(plan, order, layout)
            if len(order.items) > 1:
                packing_tile = layout.first_tile(order.packing_zone)
                shipping_tile = layout.first_tile(order.shipping_zone)
                distance_m = (
                    _manhattan_distance(plan.start_tile, packing_tile, layout)
                    + _manhattan_distance(packing_tile, shipping_tile, layout)
                )
            else:
                distance_m = _manhattan_distance(
                    plan.start_tile, layout.first_tile(order.source_zone), layout
                )
            eta = forecasts.predict_eta(distance_m, congestion_count=max(0, len(plans) - 1))
            score = demand / (1.0 + eta)
            candidate = {
                "order_id": order.order_id,
                "sku": order.sku_label,
                "zone": ", ".join(dict.fromkeys(item.source_zone for item in order.items)),
                "carrier_id": plan.carrier_id,
                "on_hand_units": sum(
                    inventory.on_hand.get((item.sku, item.source_zone), 0)
                    for item in order.items
                ),
                "available_units": available_stock,
                "forecast_horizon": "next_shift",
                "predicted_demand_units": demand,
                "predicted_eta_s": eta,
                "priority_score": score,
                "route_feasible": route_feasible,
                "assigned": False,
                "decision": "route_ineligible" if not route_feasible else "not_selected",
                "model_source": "synthetic_demo",
                "solver": solver,
            }
            candidates.append(candidate)
            if route_feasible:
                by_order.setdefault(order.order_id, []).append(len(variables))
                variables.append(
                    {
                        "order_id": order.order_id,
                        "carrier_id": plan.carrier_id,
                        "demand": demand,
                        "eta": eta,
                        "score": score,
                    }
                )
        if order.order_id not in by_order:
            raise ValueError(f"no route-feasible carrier remains for order {order.order_id}")

    selected = _optimize_assignment(variables, by_order, solver)
    decisions = []
    selected_carriers = {}
    for order in orders:
        choice = selected[order.order_id]
        order.carrier_id = str(choice["carrier_id"])
        selected_carriers[order.order_id] = order.carrier_id
        decisions.append(
            {
                "order_id": order.order_id,
                "sku": order.sku_label,
                "quantity": order.total_quantity,
                "carrier_id": order.carrier_id,
                "predicted_demand_units": choice["demand"],
                "predicted_eta_s": choice["eta"],
                "priority_score": choice["score"],
                "decision": "assigned",
                "model_source": "synthetic_demo",
                "solver": solver,
            }
        )
    for candidate in candidates:
        candidate["assigned"] = (
            candidate["carrier_id"] == selected_carriers[candidate["order_id"]]
        )
        if candidate["assigned"]:
            candidate["decision"] = "assigned"
    return DispatchResult(decisions, candidates)


def _optimize_assignment(
    variables: list[dict[str, Any]],
    by_order: dict[str, list[int]],
    solver: str,
) -> dict[str, dict[str, Any]]:
    order_ids = list(by_order)
    carrier_ids = sorted({str(variable["carrier_id"]) for variable in variables})
    rows = len(order_ids) + len(carrier_ids)
    matrix = np.zeros((rows, len(variables)), dtype=float)
    lower = np.concatenate((np.ones(len(order_ids)), np.zeros(len(carrier_ids))))
    upper = np.ones(rows)
    for column, variable in enumerate(variables):
        matrix[order_ids.index(str(variable["order_id"])), column] = 1.0
        matrix[len(order_ids) + carrier_ids.index(str(variable["carrier_id"])), column] = 1.0

    if solver == "highs":
        result = milp(
            c=np.asarray([-float(variable["score"]) for variable in variables]),
            integrality=np.ones(len(variables), dtype=int),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(matrix, lower, upper),
            options={"disp": False},
        )
        if not result.success or result.x is None:
            raise RuntimeError(f"HiGHS could not find a valid dispatch assignment: {result.message}")
        values = result.x
    else:
        values = _solve_gurobi(variables, order_ids, carrier_ids)

    selected = {}
    for order_id, indices in by_order.items():
        selected_indices = [index for index in indices if values[index] > 0.5]
        if len(selected_indices) != 1:
            raise RuntimeError(f"{solver} did not assign exactly one carrier to order {order_id}")
        selected[order_id] = variables[selected_indices[0]]
    return selected


def _solve_gurobi(
    variables: list[dict[str, Any]], order_ids: list[str], carrier_ids: list[str]
) -> np.ndarray:
    try:
        import gurobipy as gp
    except ImportError as exc:
        raise RuntimeError(
            "Gurobi was requested but gurobipy is not installed; use solver='highs' "
            "or install the optional Gurobi extra with a valid local license"
        ) from exc

    try:
        model = gp.Model("magwarehouse_dispatch")
        model.Params.OutputFlag = 0
        choices = {
            index: model.addVar(vtype=gp.GRB.BINARY, name=f"assign_{index}")
            for index in range(len(variables))
        }
        for order_id in order_ids:
            model.addConstr(
                gp.quicksum(
                    choices[index]
                    for index, variable in enumerate(variables)
                    if variable["order_id"] == order_id
                ) == 1
            )
        for carrier_id in carrier_ids:
            model.addConstr(
                gp.quicksum(
                    choices[index]
                    for index, variable in enumerate(variables)
                    if variable["carrier_id"] == carrier_id
                ) <= 1
            )
        model.setObjective(
            gp.quicksum(
                -float(variable["score"]) * choices[index]
                for index, variable in enumerate(variables)
            ),
            gp.GRB.MINIMIZE,
        )
        model.optimize()
        if model.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi returned non-optimal dispatch status {model.Status}")
        return np.asarray([choices[index].X for index in range(len(variables))])
    except gp.GurobiError as exc:
        raise RuntimeError(f"Gurobi dispatch failed, including possible license errors: {exc}") from exc


def _route_supports_order(
    plan: TransferPlan, order: FulfillmentOrder, layout: WarehouseLayout
) -> bool:
    required_zones = (
        (order.items[0].source_zone, order.packing_zone, order.shipping_zone)
        if len(order.items) == 1
        else (order.packing_zone, order.shipping_zone)
    )
    last_index = -1
    for required_zone in required_zones:
        next_index = next(
            (
                index for index, tile in enumerate(plan.route)
                if index > last_index and layout.zone_at(tile) == required_zone
            ),
            None,
        )
        if next_index is None:
            return False
        last_index = next_index
    return True


def _manhattan_distance(start: Tile, target: Tile, layout: WarehouseLayout) -> float:
    return (
        abs(start[0] - target[0]) * layout.tile_size_m[0]
        + abs(start[1] - target[1]) * layout.tile_size_m[1]
    )
