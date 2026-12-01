"""Order lifecycle state and timestamped fulfillment events."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class OrderStatus(str, Enum):
    CREATED = "created"
    RESERVED = "reserved"
    PICKING = "picking"
    PACKED = "packed"
    SHIPPED = "shipped"
    COMPLETE = "complete"
    FAILED = "failed"


ORDER_TRANSITIONS = {
    OrderStatus.CREATED: {OrderStatus.RESERVED, OrderStatus.FAILED},
    OrderStatus.RESERVED: {OrderStatus.PICKING, OrderStatus.FAILED},
    OrderStatus.PICKING: {OrderStatus.PACKED, OrderStatus.FAILED},
    OrderStatus.PACKED: {OrderStatus.SHIPPED, OrderStatus.FAILED},
    OrderStatus.SHIPPED: {OrderStatus.COMPLETE},
    OrderStatus.COMPLETE: set(),
    OrderStatus.FAILED: set(),
}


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

    def __post_init__(self) -> None:
        if isinstance(self.quantity, bool) or not isinstance(self.quantity, int) or self.quantity < 1:
            raise ValueError("order quantity must be a positive integer")
        self.events.append({"order_id": self.order_id, "status": self.status.value, "time_s": 0.0})

    @classmethod
    def from_config(cls, spec: dict[str, Any]) -> "FulfillmentOrder":
        return cls(
            order_id=str(spec["id"]),
            carrier_id=str(spec["carrier_id"]),
            sku=str(spec["sku"]),
            quantity=spec["quantity"],
            source_zone=str(spec["source_zone"]),
            packing_zone=str(spec["packing_zone"]),
            shipping_zone=str(spec["shipping_zone"]),
        )

    def transition(self, status: OrderStatus, time_s: float) -> None:
        if status not in ORDER_TRANSITIONS[self.status]:
            raise ValueError(f"invalid order transition: {self.status.value} -> {status.value}")
        self.status = status
        self.events.append({"order_id": self.order_id, "status": status.value, "time_s": time_s})
