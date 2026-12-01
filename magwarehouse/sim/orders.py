"""Order lifecycle state and timestamped fulfillment events."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class OrderStatus(str, Enum):
    CREATED = "created"
    RESERVED = "reserved"
    PICKING = "picking"
    PICKED = "picked"
    PACKED = "packed"
    SHIPPED = "shipped"
    COMPLETE = "complete"
    FAILED = "failed"


ORDER_TRANSITIONS = {
    OrderStatus.CREATED: {OrderStatus.RESERVED, OrderStatus.FAILED},
    OrderStatus.RESERVED: {OrderStatus.PICKING, OrderStatus.FAILED},
    OrderStatus.PICKING: {OrderStatus.PICKED, OrderStatus.FAILED},
    OrderStatus.PICKED: {OrderStatus.PACKED, OrderStatus.FAILED},
    OrderStatus.PACKED: {OrderStatus.SHIPPED, OrderStatus.FAILED},
    OrderStatus.SHIPPED: {OrderStatus.COMPLETE},
    OrderStatus.COMPLETE: set(),
    OrderStatus.FAILED: set(),
}


@dataclass(frozen=True)
class OrderLine:
    sku: str
    quantity: int
    source_zone: str
    carrier_id: str | None = None

    def __post_init__(self) -> None:
        if not self.sku or not self.source_zone:
            raise ValueError("order lines must specify a SKU and source zone")
        if isinstance(self.quantity, bool) or not isinstance(self.quantity, int) or self.quantity < 1:
            raise ValueError("order line quantity must be a positive integer")


@dataclass
class FulfillmentOrder:
    order_id: str
    carrier_id: str
    sku: str
    quantity: int
    source_zone: str
    packing_zone: str
    shipping_zone: str
    status: OrderStatus = OrderStatus.CREATED
    events: list[dict[str, Any]] = field(default_factory=list)
    items: list[OrderLine] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.quantity, bool) or not isinstance(self.quantity, int) or self.quantity < 1:
            raise ValueError("order quantity must be a positive integer")
        if not self.items:
            self.items.append(OrderLine(self.sku, self.quantity, self.source_zone))
        if len({(item.sku, item.source_zone, item.carrier_id) for item in self.items}) != len(self.items):
            raise ValueError("order lines must be unique by SKU, source zone, and picker")
        self.events.append({"order_id": self.order_id, "status": self.status.value, "time_s": 0.0})

    @classmethod
    def from_config(cls, spec: dict[str, Any]) -> "FulfillmentOrder":
        items = [
            OrderLine(
                sku=str(item["sku"]),
                quantity=item["quantity"],
                source_zone=str(item["source_zone"]),
                carrier_id=str(item["carrier_id"]),
            )
            for item in spec.get("items", [])
        ]
        first_item = items[0] if items else None
        return cls(
            order_id=str(spec["id"]),
            carrier_id=str(spec.get("carrier_id", "auto")),
            sku=str(spec.get("sku", first_item.sku if first_item else "")),
            quantity=spec.get(
                "quantity",
                sum(item.quantity for item in items) if items else None,
            ),
            source_zone=str(spec.get("source_zone", first_item.source_zone if first_item else "")),
            packing_zone=str(spec["packing_zone"]),
            shipping_zone=str(spec["shipping_zone"]),
            items=items,
        )

    @property
    def total_quantity(self) -> int:
        return sum(item.quantity for item in self.items)

    @property
    def sku_label(self) -> str:
        return ", ".join(dict.fromkeys(item.sku for item in self.items))

    def transition(self, status: OrderStatus, time_s: float) -> None:
        if status not in ORDER_TRANSITIONS[self.status]:
            raise ValueError(f"invalid order transition: {self.status.value} -> {status.value}")
        self.status = status
        self.events.append({"order_id": self.order_id, "status": status.value, "time_s": time_s})
