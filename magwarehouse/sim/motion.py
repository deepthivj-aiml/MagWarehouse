"""Control one mover or run every carrier's independent target controller together."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from magwarehouse.learning.rl_policy import (
    IndependentYieldAgent,
    TrafficAction,
    TrafficState,
)

from .layout import Tile
from .world import MagWarehouseWorld

TraceSample = tuple[int, float, float, float, float, float]
FrameCallback = Callable[[np.ndarray], None]
ArrivalCallback = Callable[[str, Tile, float], None]


@dataclass(frozen=True)
class FleetRunResult:
    traces: dict[str, list[TraceSample]]
    completion_times_s: dict[str, float]
    policy_events: list[dict[str, Any]]
    decision_counts: dict[str, dict[str, int]]


def run_to_target(
    world: MagWarehouseWorld,
    mover_index: int = 0,
    target_xy: np.ndarray | None = None,
    frame_callback: FrameCallback | None = None,
    frame_stride: int = 0,
    capture_initial: bool = True,
) -> list[TraceSample]:
    """Track one target with bounded feedback and station-keep the rest of the fleet."""
    if frame_callback is not None and frame_stride < 1:
        raise ValueError("frame_stride must be positive when capturing frames")
    target = np.asarray(
        world.target_xy[mover_index] if target_xy is None else target_xy,
        dtype=float,
    )
    world.validate_target_xy(target, mover_index)
    if frame_callback is not None and capture_initial:
        _capture_frame(world, frame_callback)

    positions = world.env.get_mover_qpos(world.env.mover_names, add_noise=False)
    hold_targets = positions[:, :2].copy()
    hold_targets[mover_index] = target
    settings = world.settings
    max_steps = int(settings["max_steps"])
    dt = float(world.env.cycle_time)
    trace: list[TraceSample] = []
    for _ in range(max_steps + 1):
        positions = world.env.get_mover_qpos(world.env.mover_names, add_noise=False)
        velocities = world.env.get_mover_qvel(world.env.mover_names, add_noise=False)
        position = positions[mover_index, :2]
        velocity = velocities[mover_index, :2]
        step = round(float(world.env.data.time) / dt)
        trace.append((step, float(world.env.data.time), *position, *velocity))
        error = target - position
        if (
            np.linalg.norm(error) <= float(settings["position_tolerance_m"])
            and np.linalg.norm(velocity) <= float(settings["velocity_tolerance_mps"])
        ):
            if frame_callback is not None:
                _capture_frame(world, frame_callback)
            return trace

        accelerations = np.asarray(
            [
                _bounded_acceleration(hold_targets[index] - positions[index, :2], velocities[index, :2], settings)
                for index in range(world.num_movers)
            ]
        )
        world.step_accelerations(accelerations)
        current_step = round(float(world.env.data.time) / dt)
        if frame_callback is not None and current_step % frame_stride == 0:
            _capture_frame(world, frame_callback)
    raise TimeoutError(f"mover {mover_index} did not reach {target.tolist()} within {max_steps} steps")


def run_fleet(
    world: MagWarehouseWorld,
    carrier_ids: Sequence[str],
    routes: Mapping[str, Sequence[Tile]],
    on_tile_reached: ArrivalCallback | None = None,
    frame_callback: FrameCallback | None = None,
    frame_stride: int = 0,
    yield_agents: Mapping[str, IndependentYieldAgent] | None = None,
    priority_ranks: Mapping[str, int] | None = None,
) -> FleetRunResult:
    """Advance all carriers together with learned yielding and a predictive safety filter."""
    if len(carrier_ids) != world.num_movers or len(set(carrier_ids)) != len(carrier_ids):
        raise ValueError("carrier_ids must uniquely identify every mover in the world")
    if set(routes) != set(carrier_ids):
        raise ValueError("routes must contain exactly one route for every carrier")
    if yield_agents is not None and set(yield_agents) != set(carrier_ids):
        raise ValueError("yield_agents must contain exactly one trained policy per carrier")
    priorities = (
        {carrier_id: index for index, carrier_id in enumerate(carrier_ids)}
        if priority_ranks is None else dict(priority_ranks)
    )
    if set(priorities) != set(carrier_ids) or len(set(priorities.values())) != len(carrier_ids):
        raise ValueError("priority_ranks must assign each carrier a unique rank")
    if frame_callback is not None and frame_stride < 1:
        raise ValueError("frame_stride must be positive when capturing frames")

    ordered_routes = [tuple(routes[carrier_id]) for carrier_id in carrier_ids]
    for mover_index, route in enumerate(ordered_routes):
        if not route or route[0] != world.start_tiles[mover_index]:
            raise ValueError(f"route start does not match mover {mover_index}'s configured start")
        for tile in route:
            world.validate_target_xy(world.tile_position(tile), mover_index)

    traces = {carrier_id: [] for carrier_id in carrier_ids}
    target_indices = [1] * world.num_movers
    done = [len(route) <= 1 for route in ordered_routes]
    completion_times = {
        carrier_ids[index]: 0.0 for index, is_done in enumerate(done) if is_done
    }
    policy_events: list[dict[str, Any]] = []
    decision_counts = {
        carrier_id: {"move": 0, "wait": 0, "safety_override": 0}
        for carrier_id in carrier_ids
    }
    last_actions: dict[str, TrafficAction | None] = {carrier_id: None for carrier_id in carrier_ids}
    if frame_callback is not None:
        _capture_frame(world, frame_callback)

    settings = world.settings
    dt = float(world.env.cycle_time)
    for _ in range(int(settings["max_steps"]) + 1):
        positions = world.env.get_mover_qpos(world.env.mover_names, add_noise=False)
        velocities = world.env.get_mover_qvel(world.env.mover_names, add_noise=False)
        time_s = float(world.env.data.time)
        step = round(time_s / dt)
        for index, carrier_id in enumerate(carrier_ids):
            position, velocity = positions[index, :2], velocities[index, :2]
            traces[carrier_id].append((step, time_s, *position, *velocity))
            if done[index]:
                continue
            route = ordered_routes[index]
            target_tile = route[target_indices[index]]
            target_xy = world.tile_position(target_tile)
            if (
                np.linalg.norm(target_xy - position) <= float(settings["position_tolerance_m"])
                and np.linalg.norm(velocity) <= float(settings["velocity_tolerance_mps"])
            ):
                if on_tile_reached is not None:
                    on_tile_reached(carrier_id, target_tile, time_s)
                target_indices[index] += 1
                if target_indices[index] == len(route):
                    done[index] = True
                    completion_times[carrier_id] = time_s

        if all(done):
            if frame_callback is not None:
                _capture_frame(world, frame_callback)
            return FleetRunResult(traces, completion_times, policy_events, decision_counts)

        yield_distance_m = (
            world.minimum_separation_m + 0.5 * float(settings["max_speed_mps"])
        )
        actions: list[TrafficAction] = []
        states: list[TrafficState] = []
        nearest_gaps: list[float] = []
        for index, carrier_id in enumerate(carrier_ids):
            neighbors = [
                (float(np.linalg.norm(positions[index, :2] - positions[other, :2])), other)
                for other in range(world.num_movers)
                if other != index
            ]
            nearest_gap, nearest_index = min(neighbors)
            nearest_gaps.append(nearest_gap)
            if yield_agents is None or done[index] or nearest_gap >= yield_distance_m:
                state = TrafficState.CLEAR
                action = TrafficAction.MOVE
            elif priorities[carrier_id] < priorities[carrier_ids[nearest_index]]:
                state = TrafficState.CONFLICT_PRIORITY
                action = yield_agents[carrier_id].choose_action(state)
            else:
                state = TrafficState.CONFLICT_YIELD
                action = yield_agents[carrier_id].choose_action(state)
            states.append(state)
            actions.append(action)
            if not done[index]:
                decision_counts[carrier_id][action.name.lower()] += 1

        targets = [
            positions[index, :2].copy()
            if actions[index] is TrafficAction.WAIT
            else world.tile_position(
                ordered_routes[index][target_indices[index] if not done[index] else -1]
            )
            for index in range(world.num_movers)
        ]
        accelerations = np.asarray(
            [
                _bounded_acceleration(
                    targets[index] - positions[index, :2], velocities[index, :2], settings
                )
                for index in range(world.num_movers)
            ]
        )
        overridden = _apply_safety_filter(
            world, carrier_ids, positions, velocities, accelerations, targets, priorities, done, dt
        )
        for index, carrier_id in enumerate(carrier_ids):
            if overridden[index]:
                decision_counts[carrier_id]["safety_override"] += 1
                actions[index] = TrafficAction.WAIT
            if actions[index] != last_actions[carrier_id]:
                policy_events.append(
                    {
                        "time_s": time_s,
                        "carrier_id": carrier_id,
                        "state": states[index].name.lower(),
                        "action": actions[index].name.lower(),
                        "nearest_gap_m": nearest_gaps[index],
                        "safety_override": overridden[index],
                    }
                )
                last_actions[carrier_id] = actions[index]
        world.step_accelerations(accelerations)
        current_step = round(float(world.env.data.time) / dt)
        if frame_callback is not None and current_step % frame_stride == 0:
            _capture_frame(world, frame_callback)
    unfinished = [carrier_ids[index] for index, is_done in enumerate(done) if not is_done]
    raise TimeoutError(f"carriers did not complete their routes within {settings['max_steps']} steps: {unfinished}")


def _apply_safety_filter(
    world: MagWarehouseWorld,
    carrier_ids: Sequence[str],
    positions: np.ndarray,
    velocities: np.ndarray,
    accelerations: np.ndarray,
    targets: list[np.ndarray],
    priorities: Mapping[str, int],
    done: list[bool],
    dt: float,
) -> list[bool]:
    overridden = [False] * world.num_movers
    for _ in range(world.num_movers):
        predicted = positions[:, :2] + velocities[:, :2] * dt + 0.5 * accelerations * dt**2
        unsafe_pair = next(
            (
                (first, second)
                for first in range(world.num_movers)
                for second in range(first + 1, world.num_movers)
                if np.linalg.norm(predicted[first] - predicted[second]) < world.minimum_separation_m
            ),
            None,
        )
        if unsafe_pair is None:
            return overridden
        first, second = unsafe_pair
        lower_priority = max(
            (first, second),
            key=lambda index: priorities[carrier_ids[index]],
        )
        if done[lower_priority] or overridden[lower_priority]:
            lower_priority = min(
                (first, second),
                key=lambda index: priorities[carrier_ids[index]],
            )
        if done[lower_priority] or overridden[lower_priority]:
            raise RuntimeError("safety shield cannot find a collision-free next control step")
        targets[lower_priority] = positions[lower_priority, :2].copy()
        accelerations[lower_priority] = _bounded_acceleration(
            np.zeros(2), velocities[lower_priority, :2], world.settings
        )
        overridden[lower_priority] = True
    predicted = positions[:, :2] + velocities[:, :2] * dt + 0.5 * accelerations * dt**2
    if any(
        np.linalg.norm(predicted[first] - predicted[second]) < world.minimum_separation_m
        for first in range(world.num_movers)
        for second in range(first + 1, world.num_movers)
    ):
        raise RuntimeError("safety shield exhausted its yield actions before clearance was restored")
    return overridden


def _bounded_acceleration(
    error: np.ndarray, velocity: np.ndarray, settings: Mapping[str, Any]
) -> np.ndarray:
    desired_velocity = float(settings["position_gain_per_s"]) * error
    speed = np.linalg.norm(desired_velocity)
    max_speed = float(settings["max_speed_mps"])
    if speed > max_speed:
        desired_velocity *= max_speed / speed
    acceleration = float(settings["velocity_gain_per_s"]) * (desired_velocity - velocity)
    acceleration_norm = np.linalg.norm(acceleration)
    max_acceleration = float(settings["max_acceleration_mps2"])
    if acceleration_norm > max_acceleration:
        acceleration *= max_acceleration / acceleration_norm
    return acceleration


def _capture_frame(world: MagWarehouseWorld, callback: FrameCallback) -> None:
    frame = world.env.render()
    if frame is None:
        raise RuntimeError("MagBotSim did not return an RGB frame")
    callback(frame.copy())
