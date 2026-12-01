"""Maintain stock counts, order reservations, and an auditable transaction journal."""

from collections.abc import Mapping, Sequence
from typing import Any


class InventoryLedger:
    def __init__(self, initial_stock: Sequence[Mapping[str, Any]]) -> None:
        self.on_hand: dict[tuple[str, str], int] = {}
        self.reserved: dict[tuple[str, str, str], int] = {}
        self.transactions: list[dict[str, Any]] = []
        for item in initial_stock:
            sku, zone = str(item["sku"]), str(item["zone"])
            quantity = item["on_hand"]
            if (
                isinstance(quantity, bool)
                or not isinstance(quantity, int)
                or quantity < 0
                or (sku, zone) in self.on_hand
            ):
                raise ValueError(f"invalid or duplicate initial inventory: {sku} at {zone}")
            self.on_hand[(sku, zone)] = quantity

    def available(self, sku: str, zone: str) -> int:
        reserved = sum(
            quantity for (reference, item_sku, item_zone), quantity in self.reserved.items()
            if item_sku == sku and item_zone == zone
        )
        return self.on_hand.get((sku, zone), 0) - reserved

    def reserve(
        self, reference: str, sku: str, zone: str, quantity: int, time_s: float
    ) -> None:
        self._validate_quantity(quantity)
        key = (reference, sku, zone)
        if key in self.reserved:
            raise ValueError(f"duplicate inventory reservation: {reference}")
        if self.available(sku, zone) < quantity:
            raise ValueError(f"insufficient available stock for {sku} at {zone}")
        self.reserved[key] = quantity
        self._record("reserved", reference, sku, zone, "", quantity, time_s)

    def transfer_reserved(
        self,
        reference: str,
        sku: str,
        source_zone: str,
        target_zone: str,
        quantity: int,
        time_s: float,
    ) -> None:
        self._validate_quantity(quantity)
        key = (reference, sku, source_zone)
        reserved = self.reserved.get(key, 0)
        if source_zone == target_zone or reserved < quantity:
            raise ValueError(f"reservation {reference} does not cover this inventory transfer")
        self.on_hand[(sku, source_zone)] -= quantity
        if reserved == quantity:
            del self.reserved[key]
        else:
            self.reserved[key] -= quantity
        self.on_hand[(sku, target_zone)] = self.on_hand.get((sku, target_zone), 0) + quantity
        self._record("transferred", reference, sku, source_zone, target_zone, quantity, time_s)

    def ship(self, reference: str, sku: str, zone: str, quantity: int, time_s: float) -> None:
        self._validate_quantity(quantity)
        if self.available(sku, zone) < quantity:
            raise ValueError(f"insufficient stock to ship {sku} from {zone}")
        self.on_hand[(sku, zone)] -= quantity
        self._record("shipped", reference, sku, zone, "customer", quantity, time_s)

    def snapshot(self, stage: str) -> list[dict[str, Any]]:
        return [
            {
                "stage": stage,
                "sku": sku,
                "zone": zone,
                "on_hand": quantity,
                "reserved": quantity - self.available(sku, zone),
                "available": self.available(sku, zone),
            }
            for (sku, zone), quantity in sorted(self.on_hand.items())
        ]

    def _record(
        self,
        event: str,
        reference: str,
        sku: str,
        source_zone: str,
        target_zone: str,
        quantity: int,
        time_s: float,
    ) -> None:
        self.transactions.append(
            {
                "time_s": time_s,
                "event": event,
                "reference": reference,
                "sku": sku,
                "source_zone": source_zone,
                "target_zone": target_zone,
                "quantity": quantity,
                "source_on_hand_after": self.on_hand.get((sku, source_zone), 0),
                "target_on_hand_after": self.on_hand.get((sku, target_zone), 0),
            }
        )

    @staticmethod
    def _validate_quantity(quantity: int) -> None:
        if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 1:
            raise ValueError("inventory quantity must be a positive integer")
