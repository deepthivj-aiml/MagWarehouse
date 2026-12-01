"""Fleet digital twin, telemetry, order, and inventory dashboard."""

import base64
import csv
import json
from pathlib import Path

import streamlit as st

if __package__:
    from .figures import position_chart, velocity_chart, warehouse_map
else:
    from figures import position_chart, velocity_chart, warehouse_map

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
ARTIFACT_NAMES = (
    "stage2_trace.csv",
    "stage2_summary.csv",
    "stage2_orders.csv",
    "stage2_order_events.csv",
    "stage2_inventory.csv",
    "stage2_inventory_transactions.csv",
    "stage2_forecasts.csv",
    "stage2_forecast_metrics.csv",
    "stage2_dispatch_decisions.csv",
    "stage2_rl_training.csv",
    "stage2_rl_decisions.csv",
    "stage2_animation.gif",
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def main() -> None:
    st.set_page_config(page_title="MagWarehouse Digital Twin", layout="wide")
    st.title("MagWarehouse | Coordinated Fleet Digital Twin")
    st.caption(
        "Three MagBotSim movers collaborate on three multi-line orders; ML forecasts, "
        "HiGHS dispatch, and an auditable inventory ledger support the demo."
    )
    missing = [name for name in ARTIFACT_NAMES if not (RESULTS / name).is_file()]
    if missing:
        st.error(f"Missing run artifacts: {', '.join(missing)}. Run `python -m scripts.run_demo` first.")
        st.stop()

    trace = read_csv(RESULTS / "stage2_trace.csv")
    summaries = read_csv(RESULTS / "stage2_summary.csv")
    orders = read_csv(RESULTS / "stage2_orders.csv")
    order_events = read_csv(RESULTS / "stage2_order_events.csv")
    inventory = read_csv(RESULTS / "stage2_inventory.csv")
    inventory_transactions = read_csv(RESULTS / "stage2_inventory_transactions.csv")
    forecasts = read_csv(RESULTS / "stage2_forecasts.csv")
    forecast_metrics = read_csv(RESULTS / "stage2_forecast_metrics.csv")
    dispatch_decisions = read_csv(RESULTS / "stage2_dispatch_decisions.csv")
    rl_training = read_csv(RESULTS / "stage2_rl_training.csv")
    rl_decisions = read_csv(RESULTS / "stage2_rl_decisions.csv")
    if not trace or not summaries or not orders or not inventory:
        raise ValueError("Fleet, order, and inventory artifacts must contain data rows")
    summary_ids = {row["carrier_id"] for row in summaries}
    trace_ids = {row["carrier_id"] for row in trace}
    if summary_ids != trace_ids:
        raise ValueError("Fleet summary and telemetry carrier IDs do not match")

    minimum_separation = float(summaries[0]["minimum_separation_m"])
    observed_separation = float(summaries[0]["observed_min_separation_m"])
    fleet_duration = max(float(row["fleet_duration_s"]) for row in summaries)
    completed_orders = sum(row["status"] == "complete" for row in orders)
    metrics = st.columns(4)
    metrics[0].metric("Movers", len(summaries))
    metrics[1].metric("Fleet duration", f"{fleet_duration:.3f} s")
    metrics[2].metric("Minimum separation", f"{observed_separation:.3f} m")
    metrics[3].metric("Orders complete", f"{completed_orders}/{len(orders)}")

    twin_tab, fleet_tab, orders_tab, inventory_tab, models_tab = st.tabs(
        ["Digital twin", "Fleet analysis", "Orders", "Inventory", "ML/RL decisions"]
    )
    with twin_tab:
        st.subheader("Mission labels")
        mission_columns = st.columns(len(summaries))
        for column, summary in zip(mission_columns, summaries):
            column.markdown(
                f"**{summary['carrier_id']} - {summary['mission_type'].title()}**"
            )
            column.caption(summary["mission"])
        order_summaries = [row for row in summaries if row["mission_type"] == "order"]
        if order_summaries:
            st.info(
                "C01, C02, and C03 each pick a different SKU line for all three orders, "
                "meet at the shared packing station, then dispatch assigns one lead carrier "
                "to ship each completed order. Packages and line consolidation are logical "
                "order state, not separate physical objects in MuJoCo."
            )
        st.subheader("MagBotSim rendered fleet motion")
        animation_path = RESULTS / "stage2_animation.gif"
        encoded_gif = base64.b64encode(animation_path.read_bytes()).decode("ascii")
        st.markdown(
            f'<img src="data:image/gif;base64,{encoded_gif}" alt="Animated MagBotSim fleet replay" '
            'style="width:100%;max-width:960px;height:auto;">',
            unsafe_allow_html=True,
        )
        st.caption(
            f'Actual MuJoCo replay: {summaries[0]["animation_frames"]} sampled frames. '
            "The banner labels the order carrier, current station, status, and other fleet tasks."
        )
        st.plotly_chart(warehouse_map(trace, summaries), width="stretch")

    with fleet_tab:
        st.subheader("Measured fleet performance and collision guard")
        st.write(
            f"All {len(summaries)} independent route followers started at simulation time "
            f"zero and advanced together. The observed minimum "
            f"center separation was {observed_separation:.3f} m against a configured "
            f"clearance of {minimum_separation:.3f} m."
        )
        if all(row["collision_free"] == "True" for row in summaries) and observed_separation >= minimum_separation:
            st.success("All movers completed their routes without a detected collision or clearance breach.")
        else:
            st.error("The run reported a collision or a minimum-separation breach.")
        st.dataframe(summaries, width="stretch", hide_index=True)
        st.plotly_chart(position_chart(trace), width="stretch")
        st.plotly_chart(velocity_chart(trace), width="stretch")
        st.info(
            "Analysis uses simulated path length, target error, speed, task assignment, and "
            "measured mover separation. It does not estimate real-world throughput or savings."
        )

    with orders_tab:
        st.subheader("Order completion")
        st.caption("Order and inventory records are synthetic demo fixtures, not a live WMS feed.")
        event_lookup = {
            (row["order_id"], row["status"]): float(row["time_s"])
            for row in order_events
        }
        for order in orders:
            lines = json.loads(order["items_json"])
            st.markdown(
                f"**{order['order_id']}** — {order['quantity']} units "
                f"({order['sku']}); team pickers: **{order['contributors']}**; "
                f"lead shipper: **{order['carrier_id']}**"
            )
            st.caption(
                " | ".join(
                    f"{line['quantity']} x {line['sku']} from {line['source_zone']} "
                    f"(picked by {line['carrier_id']})"
                    for line in lines
                )
                + f" → {order['packing_zone']} → {order['shipping_zone']}"
            )
            stage_columns = st.columns(5)
            for column, status, label in zip(
                stage_columns,
                ("picking", "picked", "packed", "shipped", "complete"),
                ("PICKING", "PICKED / TO PACK", "PACKED", "SHIPPED", "COMPLETE"),
            ):
                time_s = event_lookup.get((order["order_id"], status))
                column.metric(
                    label,
                    f"{time_s:.3f} s" if time_s is not None else "pending",
                )
        st.dataframe(orders, width="stretch", hide_index=True)
        st.dataframe(order_events, width="stretch", hide_index=True)

    with inventory_tab:
        st.subheader("Inventory snapshots and transaction audit")
        st.dataframe(inventory, width="stretch", hide_index=True)
        st.dataframe(inventory_transactions, width="stretch", hide_index=True)

    with models_tab:
        st.warning(
            "The ML and RL training samples are synthetic demo fixtures. Their forecasts "
            "and learned actions demonstrate the pipeline, not operational performance."
        )
        st.subheader("ML forecasts and holdout evaluation")
        st.dataframe(forecast_metrics, width="stretch", hide_index=True)
        st.dataframe(forecasts, width="stretch", hide_index=True)
        st.subheader("Forecast-aware optimizer")
        st.caption(
            "ML demand forecasts and ETA estimates inform the MILP lead-carrier assignment "
            "for each order. HiGHS is the open-source backend; Gurobi is optional for users "
            "with gurobipy and a valid local license."
        )
        st.dataframe(dispatch_decisions, width="stretch", hide_index=True)
        st.subheader("Independent Q-learning policies")
        st.dataframe(rl_training, width="stretch", hide_index=True)
        st.dataframe(rl_decisions, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
