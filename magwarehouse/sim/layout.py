"""Build and query the warehouse tile grid without robotics dependencies."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

Tile = tuple[int, int]

REQUIRED_ZONES = ("receiving", "storage", "picking", "packing", "shipping")


@dataclass
class WarehouseLayout:
    """A tile grid, restricted cells, and named warehouse zones."""

    tiles: np.ndarray
    zones: dict[str, tuple[Tile, ...]]
    tile_size_m: tuple[float, float, float]

    @classmethod
    def from_config(cls, spec: Mapping[str, Any]) -> "WarehouseLayout":
        dimensions = tuple(int(value) for value in spec["shape"])
        if len(dimensions) != 2 or any(value < 1 for value in dimensions):
            raise ValueError("layout.shape must contain two positive dimensions")
        shape = (dimensions[0], dimensions[1])

        lengths = tuple(float(value) for value in spec["tile_size_m"])
        if len(lengths) != 3 or any(value <= 0 for value in lengths):
            raise ValueError("layout.tile_size_m must contain three positive lengths")
        tile_size = (lengths[0], lengths[1], lengths[2])

        tiles = np.ones(shape, dtype=np.int8)
        for raw_tile in spec.get("restricted_tiles", []):
            tile = parse_tile(raw_tile)
            if not tile_in_bounds(tile, shape):
                raise ValueError(f"restricted tile is outside the grid: {tile}")
            tiles[tile] = 0

        zones: dict[str, tuple[Tile, ...]] = {}
        claimed: dict[Tile, str] = {}
        raw_zones = spec["zones"]
        zone_names = (
            *REQUIRED_ZONES,
            *(name for name in raw_zones if name not in REQUIRED_ZONES),
        )
        for name in zone_names:
            if name not in raw_zones or not raw_zones[name]:
                raise ValueError(f"zone must contain at least one tile: {name}")
            cells = tuple(parse_tile(cell) for cell in raw_zones[name])
            for tile in cells:
                if not tile_in_bounds(tile, shape) or tiles[tile] == 0:
                    raise ValueError(f"zone tile is restricted or outside the grid: {name} {tile}")
                if tile in claimed:
                    raise ValueError(f"tile {tile} is assigned to multiple zones")
                claimed[tile] = name
            zones[name] = cells

        return cls(tiles=tiles, zones=zones, tile_size_m=tile_size)

    def first_tile(self, zone: str) -> Tile:
        """Return the first configured tile for a named zone."""
        if zone not in self.zones:
            raise ValueError(f"unknown warehouse zone: {zone}")
        return self.zones[zone][0]

    def zone_at(self, tile: Tile) -> str | None:
        """Return the zone name for a tile, or None when it is unzoned."""
        for name, cells in self.zones.items():
            if tile in cells:
                return name
        return None


def parse_tile(raw_tile: Any) -> Tile:
    coordinates = tuple(int(value) for value in raw_tile)
    if len(coordinates) != 2:
        raise ValueError("tile indices must contain exactly two values")
    return coordinates[0], coordinates[1]


def tile_in_bounds(tile: Tile, shape: tuple[int, int]) -> bool:
    return len(tile) == 2 and 0 <= tile[0] < shape[0] and 0 <= tile[1] < shape[1]
