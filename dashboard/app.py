"""SmartWatt historical forecasting dashboard (Part 4).

Run from the repository root:  streamlit run dashboard/app.py
Replays next-hour forecasts on recorded data; it is not a live monitoring system.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay  # noqa: E402

st.set_page_config(page_title="SmartWatt", page_icon="⚡", layout="wide")


@st.cache_data
def cached_features():
    return replay.load_features()


@st.cache_resource
def cached_model():
    return replay.load_model()


def fmt(value, digits=3):
    return "n/a" if value is None else f"{value:.{digits}f}"


st.title("SmartWatt: next-hour appliance energy forecast")
st.caption("Historical forecast replay on the UCI Appliances Energy dataset (one Belgian house). "
           "Not a live monitoring system. Times are the house file clock (UTC+01:00). Energy in kWh.")

df = cached_features()
model, meta = cached_model()

if model is None:
    st.error("The final model has not been built on this computer yet, so no forecasts can be shown.")
    st.code(replay.REFIT_COMMAND, language="bash")
    st.stop()

features = meta["features"]
sel = meta["selection"]

with st.sidebar:
    st.header("Model")
    st.markdown(f"**{sel['selected_model']}** (RBF kernel, C={sel['parameters']['C']}, "
                f"epsilon={sel['parameters']['epsilon']})")
    st.markdown(f"Inputs: {len(features)} features, energy history (A) + calendar (B)")
    st.markdown(f"Trained on development data only, up to {df.loc[df.period == 'development', 'target_hour'].max():%Y-%m-%d %H:%M}")
    st.markdown("Forecast issued at the start of hour H using only completed hours before H.")
    st.divider()
    st.header("Input scenario")
    missing = st.multiselect("Simulate missing inputs", features,
                             help="Blanked inputs are filled with the training median, "
                                  "exactly as the training pipeline does.")
    delayed = st.checkbox("Energy history arrives 1 hour late")

X, notes = replay.prepare_inputs(df, features, missing, delayed)
df["pred_kwh"] = replay.predict(model, X)
df["persistence_kwh"] = df["y_lag_1h"]
df["error_kwh"] = df["pred_kwh"] - df["y_kwh"]
if notes:
    st.warning("Scenario active: " + "; ".join(notes) + ". Forecasts below differ from the measured results.")

tab_hour, tab_range, tab_results = st.tabs(["Single hour", "Replay a period", "Measured results"])

with tab_hour:
    hours = df["target_hour"]
    default = int(df.index[df.period == "final test"][0])
    chosen = st.selectbox("Target hour H", hours.index, index=default,
                          format_func=lambda i: f"{hours[i]:%Y-%m-%d %H:%M}  ({df.period[i]})")
    row = df.loc[chosen]
    if row.period == "development":
        st.info("This hour was in the model's training data, so its error is not a fair test. "
                "Pick a final-test hour for an honest view.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast", f"{row.pred_kwh:.3f} kWh")
    c2.metric("Actual", f"{row.y_kwh:.3f} kWh")
    c3.metric("Error (forecast − actual)", f"{row.error_kwh:+.3f} kWh")
    c4.metric("Persistence baseline", f"{row.persistence_kwh:.3f} kWh",
              help="Same as the previous hour's energy.")
    st.caption(f"Issued at {row.target_hour:%Y-%m-%d %H:%M}, covers {row.target_hour:%H:%M}–"
               f"{row.target_hour + pd.Timedelta(hours=1):%H:%M}.")
    inputs = pd.DataFrame({"feature": features, "value used": X.loc[chosen, features].to_numpy(),
                           "recorded value": row[features].to_numpy(dtype=float)})
    inputs["status"] = ["missing → training median" if pd.isna(v) else "ok" for v in inputs["value used"]]
    st.dataframe(inputs, hide_index=True, use_container_width=True)

with tab_range:
    period = st.radio("Period", ["final test", "development", "all"], horizontal=True)
    view = df if period == "all" else df[df.period == period]
    start, end = st.date_input("Date range", (view.target_hour.min().date(), view.target_hour.max().date()),
                               min_value=view.target_hour.min().date(), max_value=view.target_hour.max().date())
    view = view[(view.target_hour.dt.date >= start) & (view.target_hour.dt.date <= end)]
    if period != "final test":
        st.info("Development hours were used for training, so these errors look better than a true test.")
    m, b = replay.metrics(view.y_kwh, view.pred_kwh), replay.metrics(view.y_kwh, view.persistence_kwh)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Hours", m["n"])
    c2.metric("MAE (kWh)", fmt(m["MAE"]), help=f"Persistence: {fmt(b['MAE'])}")
    c3.metric("RMSE (kWh)", fmt(m["RMSE"]), help=f"Persistence: {fmt(b['RMSE'])}")
    c4.metric("R²", fmt(m["R2"]), help=f"Persistence: {fmt(b['R2'])}")
    st.line_chart(view.set_index("target_hour")[["y_kwh", "pred_kwh", "persistence_kwh"]]
                  .rename(columns={"y_kwh": "actual", "pred_kwh": "SVR forecast",
                                   "persistence_kwh": "persistence"}),
                  y_label="kWh")
    st.bar_chart(view.set_index("target_hour")["error_kwh"], y_label="forecast − actual (kWh)")

with tab_results:
    res = replay.read_final_results()
    st.markdown("Scores from Part 3's **one-time** final test (624 hours, never used for tuning). "
                "They are read from `results/part3/final/` and not recomputed here.")
    cmp_ = res["baseline_comparison"]
    if cmp_ is None:
        st.warning("Part 3 final-test results are not available in this checkout.")
    else:
        ms, bs = cmp_["model_scores"], cmp_["baseline_scores"]
        table = pd.DataFrame({"model": [cmp_["model"], cmp_["baseline"]],
                              "MAE (kWh)": [ms["MAE"], bs["MAE"]], "RMSE (kWh)": [ms["RMSE"], bs["RMSE"]],
                              "R²": [ms["R2"], bs["R2"]], "hours": [ms["n"], bs["n"]]})
        st.dataframe(table.round(3), hide_index=True)
        st.markdown(f"MAE improvement over {cmp_['baseline']}: **{cmp_['MAE_improvement_pct']:.1f}%**")
    ea, thr = res["error_analysis"], res["high_consumption_threshold"]
    if ea is not None and thr is not None:
        high = ea[ea.group == "high_consumption"].iloc[0]
        st.markdown(f"**Known limitation:** in high-consumption hours (actual ≥ {thr['threshold_kwh']} kWh, "
                    f"{int(high.n)} hours) the model underpredicts by {abs(high.bias_kwh):.2f} kWh on average "
                    f"(MAE {high.MAE:.2f} kWh).")
        by_hour = ea[ea.group == "hour"].assign(hour=lambda d: d.value.astype(int)).set_index("hour")
        st.bar_chart(by_hour["MAE"], x_label="hour of day", y_label="final-test MAE (kWh)")
    for png in ("actual_predicted.png", "scatter.png"):
        path = replay.FINAL_DIR / png
        if path.exists():
            st.image(str(path), use_container_width=True)
