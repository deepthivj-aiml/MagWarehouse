"""Carrier identity and its validated Stage 2 state machine."""

from dataclasses import dataclass
from enum import Enum

from .layout import Tile


class CarrierState(str, Enum):
    IDLE = "idle"
    ASSIGNED = "assigned"
    MOVING = "moving"
    PICKING = "picking"
    DELIVERING = "delivering"
    WAITING = "waiting"
    MAINTENANCE = "maintenance"
    FAILED = "failed"


TRANSITIONS = {
    CarrierState.IDLE: {CarrierState.ASSIGNED, CarrierState.MAINTENANCE, CarrierState.FAILED},
    CarrierState.ASSIGNED: {CarrierState.MOVING, CarrierState.IDLE, CarrierState.WAITING, CarrierState.FAILED},
    CarrierState.MOVING: {
        CarrierState.PICKING,
        CarrierState.DELIVERING,
        CarrierState.WAITING,
        CarrierState.IDLE,
        CarrierState.FAILED,
    },
    CarrierState.PICKING: {CarrierState.MOVING, CarrierState.DELIVERING, CarrierState.WAITING, CarrierState.FAILED},
    CarrierState.DELIVERING: {CarrierState.IDLE, CarrierState.MOVING, CarrierState.WAITING, CarrierState.FAILED},
    CarrierState.WAITING: {
        CarrierState.MOVING,
        CarrierState.PICKING,
        CarrierState.DELIVERING,
        CarrierState.IDLE,
        CarrierState.FAILED,
    },
    CarrierState.MAINTENANCE: {CarrierState.IDLE, CarrierState.FAILED},
    CarrierState.FAILED: set(),
}


@dataclass
class Carrier:
    """Track one simulated carrier's ID, current tile, and operational state."""

    carrier_id: str
    tile: Tile
    state: CarrierState = CarrierState.IDLE

    def transition(self, next_state: CarrierState) -> None:
        """Change state only when the transition is allowed."""
        if next_state not in TRANSITIONS[self.state]:
            raise ValueError(f"invalid carrier transition: {self.state.value} -> {next_state.value}")
        self.state = next_state

    def move_to(self, tile: Tile) -> None:
        """Record the carrier's tile after a successful simulated movement."""
        if len(tile) != 2:
            raise ValueError("carrier tile must be an (x_index, y_index) pair")
        self.tile = tile
