"""Build fleet charts from the saved simulation CSV artifacts."""

import json

import plotly.graph_objects as go

CARRIER_COLORS = ("#202c55", "#d43f52", "#1c9b68", "#e38d2c", "#7952a3")


def _trace_by_carrier(trace: list[dict[str, str]]) -> dict[str, list[dict[str, str]]]:
    grouped: dict[str, list[dict[str, str]]] = {}
    for row in trace:
        grouped.setdefault(row["carrier_id"], []).append(row)
    return grouped


def warehouse_map(
    trace: list[dict[str, str]], summaries: list[dict[str, str]]
) -> go.Figure:
    layout = summaries[0]
    grid_x, grid_y = int(layout["grid_x"]), int(layout["grid_y"])
    tile_x, tile_y = float(layout["tile_x_m"]), float(layout["tile_y_m"])
    restricted = {
        tuple(int(index) for index in tile)
        for tile in json.loads(layout["restricted_tiles_json"])
    }
    zones = {
        name: {tuple(int(index) for index in tile) for tile in tiles}
        for name, tiles in json.loads(layout["zones_json"]).items()
    }
    colors = {
        "receiving": "#73c7b5",
        "storage": "#7e9ee8",
        "picking": "#f0cf75",
        "packing": "#c69be0",
        "shipping": "#ed9a73",
    }
    figure = go.Figure()
    for x_index in range(grid_x):
        for y_index in range(grid_y):
            tile = (x_index, y_index)
            zone = next((name for name, cells in zones.items() if tile in cells), None)
            blocked = tile in restricted
            figure.add_shape(
                type="rect",
                x0=x_index * tile_x,
                x1=(x_index + 1) * tile_x,
                y0=y_index * tile_y,
                y1=(y_index + 1) * tile_y,
                fillcolor="#777777" if blocked else colors.get(zone or "", "#f4f6f8"),
                line={"color": "#64748b", "width": 1},
            )
            label = "Restricted" if blocked else zone
            if label:
                figure.add_annotation(
                    x=(x_index + 0.5) * tile_x,
                    y=(y_index + 0.5) * tile_y,
                    text=label.title(),
                    showarrow=False,
                    font={"size": 10, "color": "#172033"},
                )

    grouped = _trace_by_carrier(trace)
    for index, summary in enumerate(summaries):
        carrier_id = summary["carrier_id"]
        carrier_trace = grouped[carrier_id]
        color = CARRIER_COLORS[index % len(CARRIER_COLORS)]
        x = [float(row["x_m"]) for row in carrier_trace]
        y = [float(row["y_m"]) for row in carrier_trace]
        mission = summary.get("mission", f"{carrier_id} route")
        figure.add_trace(go.Scatter(
            x=x, y=y, mode="lines", name=f"{carrier_id}: {mission}",
            line={"color": color, "width": 5 if summary.get("mission_type") == "order" else 3},
        ))
        figure.add_trace(go.Scatter(
            x=[float(summary["start_x_m"])], y=[float(summary["start_y_m"])],
            mode="markers", name=f"{carrier_id} start",
            marker={"size": 10, "color": color, "symbol": "circle-open"},
        ))
        figure.add_trace(go.Scatter(
            x=[float(summary["target_x_m"])], y=[float(summary["target_y_m"])],
            mode="markers", name=f"{carrier_id} target",
            marker={"size": 12, "color": color, "symbol": "x"},
        ))
        figure.add_trace(go.Scatter(
            x=[x[-1]], y=[y[-1]], mode="markers", name=f"{carrier_id} final",
            marker={"size": 8, "color": color},
        ))
        order_stops = json.loads(summary.get("order_stops_json", "[]"))
        if order_stops:
            figure.add_trace(go.Scatter(
                x=[(stop["tile"][0] + 0.5) * tile_x for stop in order_stops],
                y=[(stop["tile"][1] + 0.5) * tile_y for stop in order_stops],
                mode="markers+text",
                name=f"{summary['order_id']} stops",
                text=[f"{index + 1} {stop['label']}" for index, stop in enumerate(order_stops)],
                textposition="top center",
                marker={
                    "size": 15,
                    "color": "white",
                    "line": {"color": color, "width": 3},
                },
                textfont={"color": color, "size": 12},
                showlegend=False,
            ))
    order_mission = next(
        (row["mission"] for row in summaries if row.get("mission_type") == "order"),
        None,
    )
    figure.update_layout(
        title=(
            f"Warehouse missions | {order_mission}"
            if order_mission
            else "Warehouse layout and measured carrier paths"
        ),
        xaxis_title="X (m)",
        yaxis_title="Y (m)",
        yaxis={"scaleanchor": "x", "scaleratio": 1},
        legend={"orientation": "h", "y": -0.2},
        margin={"l": 25, "r": 25, "t": 55, "b": 90},
    )
    return figure


def position_chart(trace: list[dict[str, str]]) -> go.Figure:
    figure = go.Figure()
    for index, (carrier_id, rows) in enumerate(_trace_by_carrier(trace).items()):
        time = [float(row["time_s"]) for row in rows]
        color = CARRIER_COLORS[index % len(CARRIER_COLORS)]
        figure.add_trace(go.Scatter(
            x=time, y=[float(row["x_m"]) for row in rows], mode="lines",
            name=f"{carrier_id} X", line={"color": color},
        ))
        figure.add_trace(go.Scatter(
            x=time, y=[float(row["y_m"]) for row in rows], mode="lines",
            name=f"{carrier_id} Y", line={"color": color, "dash": "dash"},
        ))
    figure.update_layout(
        title="Carrier position over simulated time",
        xaxis_title="Time (s)", yaxis_title="Position (m)", hovermode="x unified",
    )
    return figure


def velocity_chart(trace: list[dict[str, str]]) -> go.Figure:
    figure = go.Figure()
    for index, (carrier_id, rows) in enumerate(_trace_by_carrier(trace).items()):
        time = [float(row["time_s"]) for row in rows]
        speed = [
            (float(row["vx_mps"]) ** 2 + float(row["vy_mps"]) ** 2) ** 0.5
            for row in rows
        ]
        figure.add_trace(go.Scatter(
            x=time, y=speed, mode="lines", name=f"{carrier_id} speed",
            line={"color": CARRIER_COLORS[index % len(CARRIER_COLORS)]},
        ))
    figure.update_layout(
        title="Carrier planar speed over simulated time",
        xaxis_title="Time (s)", yaxis_title="Speed (m/s)", hovermode="x unified",
    )
    return figure
