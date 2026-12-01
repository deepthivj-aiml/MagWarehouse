"""Plan geometrically clear tile routes for a concurrently moving carrier fleet."""

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .layout import Tile, WarehouseLayout, parse_tile

PositionForTile = Callable[[Tile], np.ndarray]


@dataclass(frozen=True)
class TransferPlan:
    carrier_id: str
    start_zone: str
    target_zone: str
    start_tile: Tile
    target_tile: Tile
    route: tuple[Tile, ...]


def carrier_priority_ranks(plans: Sequence[TransferPlan]) -> dict[str, int]:
    """Prioritize movers that must vacate another carrier's requested destination."""
    priorities = {
        plan.carrier_id: sum(other.target_tile == plan.start_tile for other in plans)
        for plan in plans
    }
    ordered = sorted(priorities, key=lambda carrier_id: (-priorities[carrier_id], carrier_id))
    return {carrier_id: rank for rank, carrier_id in enumerate(ordered)}


def plan_transfers(
    layout: WarehouseLayout,
    requests: Sequence[Mapping[str, Any]],
    position_for_tile: PositionForTile,
    minimum_separation_m: float,
) -> list[TransferPlan]:
    """Reserve destinations and build clearance-aware waypoint routes deterministically."""
    tasks = [
        {
            "id": str(request["id"]),
            "start_zone": str(request["start_zone"]),
            "target_zone": str(request["target_zone"]),
            "start": layout.first_tile(str(request["start_zone"])),
            "target": layout.first_tile(str(request["target_zone"])),
            "waypoints": tuple(
                layout.first_tile(str(zone)) for zone in request.get("waypoints", [])
            ) + tuple(parse_tile(tile) for tile in request.get("waypoint_tiles", [])),
        }
        for request in requests
    ]
    if not tasks or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("carrier requests must have unique IDs and cannot be empty")
    if len({task["start"] for task in tasks}) != len(tasks):
        raise ValueError("carriers cannot share a starting tile")
    if len({task["target"] for task in tasks}) != len(tasks):
        raise ValueError("carriers cannot reserve the same destination tile")

    pending = list(tasks)
    ordered: list[dict[str, Any]] = []
    while pending:
        ready = next(
            (
                task for task in pending
                if not any(other["start"] == task["target"] for other in pending if other is not task)
            ),
            None,
        )
        if ready is None:
            raise ValueError("carrier destination reservations contain a cycle")
        ordered.append(ready)
        pending.remove(ready)

    parked = {task["id"]: position_for_tile(task["start"]) for task in tasks}
    plans: list[TransferPlan] = []
    for task in ordered:
        obstacles = [position for carrier_id, position in parked.items() if carrier_id != task["id"]]
        route = [task["start"]]
        for stop in (*task["waypoints"], task["target"]):
            route.extend(
                _find_safe_path(
                    layout, route[-1], stop, position_for_tile, obstacles, minimum_separation_m
                )[1:]
            )
        plans.append(
            TransferPlan(
                task["id"], task["start_zone"], task["target_zone"],
                task["start"], task["target"], tuple(route),
            )
        )
        parked[task["id"]] = position_for_tile(task["target"])
    return plans


def _find_safe_path(
    layout: WarehouseLayout,
    start: Tile,
    target: Tile,
    position_for_tile: PositionForTile,
    parked_positions: list[np.ndarray],
    minimum_separation_m: float,
) -> list[Tile]:
    queue = deque([start])
    previous: dict[Tile, Tile | None] = {start: None}
    offsets = ((1, 0), (0, 1), (-1, 0), (0, -1))
    while queue:
        current = queue.popleft()
        if current == target:
            break
        for dx, dy in offsets:
            neighbor = (current[0] + dx, current[1] + dy)
            if (
                neighbor in previous
                or not (0 <= neighbor[0] < layout.tiles.shape[0])
                or not (0 <= neighbor[1] < layout.tiles.shape[1])
                or not layout.tiles[neighbor]
            ):
                continue
            start_xy, end_xy = position_for_tile(current), position_for_tile(neighbor)
            if any(
                _point_segment_distance(position, start_xy, end_xy) <= minimum_separation_m
                for position in parked_positions
            ):
                continue
            previous[neighbor] = current
            queue.append(neighbor)
    if target not in previous:
        raise ValueError(f"no collision-clear route from {start} to {target}")
    path = [target]
    while path[-1] != start:
        predecessor = previous[path[-1]]
        if predecessor is None:
            raise RuntimeError("route predecessor chain ended before its start")
        path.append(predecessor)
    return list(reversed(path))


def _point_segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    segment = end - start
    length_squared = float(np.dot(segment, segment))
    if length_squared == 0:
        return float(np.linalg.norm(point - start))
    fraction = float(np.clip(np.dot(point - start, segment) / length_squared, 0.0, 1.0))
    return float(np.linalg.norm(point - (start + fraction * segment)))
