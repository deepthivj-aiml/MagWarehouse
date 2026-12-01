"""Render a static 2D warehouse map and measured fleet paths."""

import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from magwarehouse.sim.layout import WarehouseLayout

ZONE_COLORS = {
    "receiving": "#73c7b5",
    "storage": "#7e9ee8",
    "picking": "#f0cf75",
    "packing": "#c69be0",
    "shipping": "#ed9a73",
}
CARRIER_COLORS = ("#202c55", "#d43f52", "#1c9b68", "#e38d2c", "#7952a3")


def render_fleet_map(
    layout: WarehouseLayout,
    trace_rows: list[dict[str, Any]],
    summaries: list[dict[str, Any]],
    destination: Path,
) -> None:
    tile_pixels = 125
    margin = 70
    grid_x, grid_y = layout.tiles.shape
    image = Image.new(
        "RGB",
        (margin * 2 + grid_x * tile_pixels, margin * 2 + grid_y * tile_pixels + 105),
        "white",
    )
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    def to_pixel(x_m: float, y_m: float) -> tuple[int, int]:
        x = margin + round(x_m / layout.tile_size_m[0] * tile_pixels)
        y = margin + round((grid_y - y_m / layout.tile_size_m[1]) * tile_pixels)
        return x, y

    order_mission = next(
        (summary["mission"] for summary in summaries if summary["mission_type"] == "order"),
        None,
    )
    title = f"Order flow: {order_mission}" if order_mission else "MagWarehouse: fleet missions"
    draw.text((margin, 16), title, fill="#172033", font=font)
    draw.text(
        (margin, 36),
        "1 PICK > 2 PACK > 3 SHIP > 4 COMPLETE at shipping | Colored lines: missions",
        fill="#475569",
        font=font,
    )
    for x_index in range(grid_x):
        for y_index in range(grid_y):
            tile = (x_index, y_index)
            zone = layout.zone_at(tile)
            x0 = margin + x_index * tile_pixels
            y0 = margin + (grid_y - y_index - 1) * tile_pixels
            bounds = (x0, y0, x0 + tile_pixels, y0 + tile_pixels)
            fill = "#777777" if not layout.tiles[tile] else ZONE_COLORS.get(zone or "", "#f4f6f8")
            draw.rectangle(bounds, fill=fill, outline="#64748b", width=2)
            label = "BLOCKED" if not layout.tiles[tile] else (zone or "")
            if label:
                draw.text((x0 + 5, y0 + 5), label.upper(), fill="#172033", font=font)
            if not layout.tiles[tile]:
                draw.line((x0 + 20, y0 + 20, x0 + tile_pixels - 20, y0 + tile_pixels - 20), fill="#555555", width=3)
                draw.line((x0 + 20, y0 + tile_pixels - 20, x0 + tile_pixels - 20, y0 + 20), fill="#555555", width=3)

    for index, summary in enumerate(summaries):
        carrier_id = str(summary["carrier_id"])
        rows = [row for row in trace_rows if row["carrier_id"] == carrier_id]
        if not rows:
            raise ValueError(f"no trace samples found for carrier {carrier_id}")
        points = [to_pixel(float(row["x_m"]), float(row["y_m"])) for row in rows]
        color = CARRIER_COLORS[index % len(CARRIER_COLORS)]
        draw.line(points, fill=color, width=7 if summary["mission_type"] == "order" else 4, joint="curve")
        start = to_pixel(float(summary["start_x_m"]), float(summary["start_y_m"]))
        target = to_pixel(float(summary["target_x_m"]), float(summary["target_y_m"]))
        for point, fill in ((start, "#ffffff"), (target, color)):
            radius = 8
            draw.ellipse(
                (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
                fill=fill,
                outline=color,
                width=3,
            )
        if summary["mission_type"] == "order":
            label_position = (points[-1][0] - 28, points[-1][1] + 20)
        else:
            label_position = (points[-1][0] + 8, points[-1][1] - 8)
        draw.text(label_position, carrier_id, fill=color, font=font)
        draw.text(
            (margin, margin + grid_y * tile_pixels + 12 + index * 22),
            f"{carrier_id}: {summary['mission']}",
            fill=color,
            font=font,
        )
        for stop_index, stop in enumerate(json.loads(summary["order_stops_json"])):
            tile_x, tile_y = stop["tile"]
            point = to_pixel(
                (tile_x + 0.5) * layout.tile_size_m[0],
                (tile_y + 0.5) * layout.tile_size_m[1],
            )
            radius = 14
            draw.ellipse(
                (point[0] - radius, point[1] - radius, point[0] + radius, point[1] + radius),
                fill="white",
                outline=color,
                width=4,
            )
            draw.text(
                (point[0] - 4, point[1] - 6),
                str(stop_index + 1),
                fill=color,
                font=font,
            )
            draw.text((point[0] + radius, point[1] - 6), stop["label"], fill=color, font=font)

    destination.parent.mkdir(exist_ok=True)
    image.save(destination)
