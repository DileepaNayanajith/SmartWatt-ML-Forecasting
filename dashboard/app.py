"""SmartWatt dashboard (Part 4): historical forecast replay and Part 3 evaluation results.

Run from the repository root:  streamlit run dashboard/app.py
Every figure is read from a result file (named under each chart) or computed live from the locked
model and the Part 1 data. Development-validation and final-test results are labelled separately.
"""

import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay  # noqa: E402
import results as R  # noqa: E402

st.set_page_config(page_title="SmartWatt", page_icon="⚡", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1300px;}
.badge {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.78rem; font-weight:600;
        margin-bottom:6px;}
.dev {background:#dbeafe; color:#1e3a8a;}
.test {background:#ffedd5; color:#9a3412;}
.live {background:#dcfce7; color:#166534;}
.p4 {background:#ede9fe; color:#5b21b6;}
div[data-testid="stMetric"] {background:#f1f5f4; border-radius:12px; padding:12px 16px;}
</style>""", unsafe_allow_html=True)

BADGES = {"dev": ("dev", "Development validation · retrospective"),
          "test": ("test", "Final test · reported once by Part 3"),
          "live": ("live", "Computed live from the locked model"),
          "p4": ("p4", "Computed in Part 4 from Part 3 prediction files")}
BASE_COLOR = {"baseline": "#9ca3af", "ML (40 features)": "#0f766e"}


def badge(*kinds):
    st.markdown(" ".join(f'<span class="badge {BADGES[k][0]}">{BADGES[k][1]}</span>' for k in kinds),
                unsafe_allow_html=True)


def src(*keys):
    st.caption("Source: " + " · ".join(f"`{R.source(k)}`" for k in keys))


def missing(key):
    st.warning(f"Not available: `{R.source(key)}` was not found in this checkout, so nothing is shown.")


def fmt(v, d=3):
    return "n/a" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


@st.cache_data
def features_table():
    return replay.load_features()


@st.cache_resource
def model_and_meta():
    return replay.load_model()


@st.cache_data
def replayed(_model, features, missing_inputs=(), delayed=False):
    df = features_table().copy()
    X, notes = replay.prepare_inputs(df, features, missing_inputs, delayed)
    df["pred_kwh"] = replay.predict(_model, X)
    df["persistence_kwh"] = df["y_lag_1h"]
    df["error_kwh"] = df["pred_kwh"] - df["y_kwh"]
    return df, X, notes


df_raw = features_table()
model, meta = model_and_meta()
final = replay.read_final_results()

with st.sidebar:
    st.markdown("## ⚡ SmartWatt")
    st.caption("Next-hour appliance energy forecasting · EC5203 · Group 19 EnergyScope")
    page = st.radio("Section", ["Overview", "Energy forecasting", "Model comparison", "Statistical analysis",
                                "Model optimization", "System information"], label_visibility="collapsed")
    st.divider()
    st.caption("Badges on each section say where its numbers come from:")
    for k in BADGES:
        badge(k)

if model is None:
    st.error("The locked model has not been built on this computer yet, so no forecasts can be shown.")
    st.code(replay.REFIT_COMMAND, language="bash")
    st.stop()

features = meta["features"]
sel = meta["selection"]


# ------------------------------------------------------------------ Overview
def overview():
    st.title("SmartWatt: next-hour appliance energy forecast")
    st.markdown(
        "SmartWatt predicts how much energy a household's appliances will use **in the next hour (kWh)**, "
        "using only information available at the start of that hour. It is a **historical replay** on the "
        "UCI Appliances Energy Prediction dataset (one house in Belgium, January–May 2016), not live monitoring.")
    log = R.read("quality_log")
    dev_rows = int((df_raw.period == "development").sum())
    test_rows = int((df_raw.period == "final test").sum())
    st.subheader("Dataset")
    c = st.columns(6)
    if log:
        c[0].metric("10-min readings", f"{log['raw_audit']['rows']:,}")
        c[1].metric("Complete hours", f"{log['hourly_conversion']['hours_complete']:,}")
    c[2].metric("Model-ready hours", f"{len(df_raw):,}")
    c[3].metric("Development hours", f"{dev_rows:,}")
    c[4].metric("Final-test hours", f"{test_rows:,}")
    c[5].metric("Features built", "40", help="Part 1: groups A, B, C, D")
    if log:
        st.caption(f"Raw data {log['raw_audit']['first_timestamp']} → {log['raw_audit']['last_timestamp']}; "
                   f"missing values {log['raw_audit']['missing_values']}, duplicates "
                   f"{log['raw_audit']['duplicate_timestamps']}. Source: `{R.source('quality_log')}`")

    st.subheader("Final model")
    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"""
| | |
|---|---|
| Algorithm | **{sel['selected_model']}**, RBF kernel |
| Settings | C = {sel['parameters']['C']}, epsilon = {sel['parameters']['epsilon']}, gamma = {sel['parameters']['gamma']} |
| Inputs | {len(features)} features: energy history (A) + calendar (B) |
| Pipeline | median imputer → standard scaler → SVR |
| Trained on | development hours only, up to {meta['development_end'][:16]} UTC |
| Chosen by | {sel['criterion']} |
""")
    with right:
        abl = R.ablation()
        if abl is not None:
            row = abl[(abl.model == "SVR") & (abl.experiment == "AB")].iloc[0]
            badge("dev")
            a, b, cc = st.columns(3)
            a.metric("MAE (kWh)", f"{row.MAE_mean:.4f}")
            b.metric("RMSE (kWh)", f"{row.RMSE_mean:.4f}")
            cc.metric("R²", f"{row.R2_mean:.3f}")
            st.caption("Mean of 3 expanding folds; the same folds chose the model, so slightly optimistic. "
                       f"Source: `{R.source('ablation')}`")

    st.subheader("Key results")
    cmp_ = final["baseline_comparison"]
    if cmp_ is None:
        st.warning("Part 3 final-test results are not available in this checkout.")
    else:
        badge("test")
        ms, bs = cmp_["model_scores"], cmp_["baseline_scores"]
        k = st.columns(4)
        k[0].metric("MAE", f"{ms['MAE']:.4f} kWh", f"{ms['MAE'] - bs['MAE']:+.4f} vs Persistence",
                    delta_color="inverse")
        k[1].metric("RMSE", f"{ms['RMSE']:.4f} kWh", f"{ms['RMSE'] - bs['RMSE']:+.4f}", delta_color="inverse")
        k[2].metric("R²", f"{ms['R2']:.3f}", f"{ms['R2'] - bs['R2']:+.3f}")
        k[3].metric("MAE improvement", f"{cmp_['MAE_improvement_pct']:.2f} %", help="over Persistence")
        st.caption(f"{ms['n']} unseen hours (1–27 May 2016), scored once after the model was locked. "
                   "Source: `results/part3/final/baseline_comparison.json`")
    st.info("**How to read the badges.** Blue = development validation, used to choose the model "
            "(retrospective, optimistic). Orange = the one-time final test, the honest estimate. "
            "Green = computed now by re-running the locked model. Purple = statistics computed in Part 4.")


# ------------------------------------------------------------------ Energy forecasting
def forecasting():
    st.title("Energy forecasting")
    with st.expander("Input scenario (robustness demo)", expanded=False):
        miss = st.multiselect("Simulate missing inputs (filled with the training median, as in training)", features)
        delayed = st.checkbox("Energy history arrives 1 hour late")
    df, X, notes = replayed(model, features, tuple(miss), delayed)
    if notes:
        st.warning("Scenario active: " + "; ".join(notes) + ". Forecasts differ from the measured results.")

    tab_hour, tab_range, tab_hist = st.tabs(["Next-hour forecast", "Actual vs predicted", "Historical trends"])
    with tab_hour:
        badge("live")
        default = int(df.index[df.period == "final test"][0])
        chosen = st.selectbox("Target hour H (house clock, UTC+01:00)", df.index, index=default,
                              format_func=lambda i: f"{df.target_hour[i]:%Y-%m-%d %H:%M}  ({df.period[i]})")
        row = df.loc[chosen]
        if row.period == "development":
            st.info("This hour was in the training data, so its error is not a fair test. "
                    "Pick a final-test hour for an honest view.")
        c = st.columns(4)
        c[0].metric("Forecast", f"{row.pred_kwh:.3f} kWh")
        c[1].metric("Actual", f"{row.y_kwh:.3f} kWh")
        c[2].metric("Error (forecast − actual)", f"{row.error_kwh:+.3f} kWh")
        c[3].metric("Persistence baseline", f"{row.persistence_kwh:.3f} kWh", help="previous hour's energy")
        st.caption(f"Issued at {row.target_hour:%Y-%m-%d %H:%M}, covers the hour to "
                   f"{row.target_hour + pd.Timedelta(hours=1):%H:%M}, using only completed hours before it.")

        st.markdown("##### Edit the inputs and re-forecast")
        st.caption("Change any value to see how the model reacts. Inputs are validated before forecasting.")
        edited = st.data_editor(
            pd.DataFrame({"feature": features, "value": X.loc[chosen, features].to_numpy()}),
            hide_index=True, disabled=["feature"], key=f"edit_{chosen}", width="stretch",
            column_config={"value": st.column_config.NumberColumn(format="%.4f")})
        clean, warnings, errors = replay.validate_inputs(edited.set_index("feature")["value"], features)
        for w in warnings:
            st.warning(w)
        if errors:
            for e in errors:
                st.error(e)
            st.error("No forecast shown: the inputs are not valid.")
        else:
            value = float(replay.predict(model, clean.to_frame().T)[0])
            st.success(f"Forecast with these inputs: **{value:.3f} kWh** "
                       f"(original {row.pred_kwh:.3f}, actual {row.y_kwh:.3f})")

    with tab_range:
        badge("live")
        period = st.segmented_control("Period", ["final test", "development", "all"], default="final test")
        view = df if period in (None, "all") else df[df.period == period]
        lo, hi = view.target_hour.min().date(), view.target_hour.max().date()
        dates = st.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
        if isinstance(dates, tuple) and len(dates) == 2:
            view = view[(view.target_hour.dt.date >= dates[0]) & (view.target_hour.dt.date <= dates[1])]
        if period != "final test":
            st.info("Development hours were used for training, so errors there look better than a true test.")
        m, b = replay.metrics(view.y_kwh, view.pred_kwh), replay.metrics(view.y_kwh, view.persistence_kwh)
        c = st.columns(4)
        c[0].metric("Hours", m["n"])
        c[1].metric("MAE (kWh)", fmt(m["MAE"]), f"Persistence {fmt(b['MAE'])}", delta_color="off")
        c[2].metric("RMSE (kWh)", fmt(m["RMSE"]), f"Persistence {fmt(b['RMSE'])}", delta_color="off")
        c[3].metric("R²", fmt(m["R2"]), f"Persistence {fmt(b['R2'])}", delta_color="off")
        long = view.melt(id_vars="target_hour", value_vars=["y_kwh", "pred_kwh", "persistence_kwh"],
                         var_name="series", value_name="kWh").replace(
            {"y_kwh": "actual", "pred_kwh": "SVR forecast", "persistence_kwh": "persistence"})
        zoom = alt.selection_interval(bind="scales", encodings=["x"])
        chart = alt.Chart(long).mark_line(strokeWidth=1.3).encode(
            x=alt.X("target_hour:T", title=None), y=alt.Y("kWh:Q"),
            color=alt.Color("series:N", scale=alt.Scale(domain=["actual", "SVR forecast", "persistence"],
                                                        range=["#1f2937", "#0f766e", "#f59e0b"])),
            strokeDash=alt.condition(alt.datum.series == "persistence", alt.value([4, 3]), alt.value([1, 0])),
            tooltip=["target_hour:T", "series:N", alt.Tooltip("kWh:Q", format=".3f")]).add_params(zoom)
        st.altair_chart(chart.properties(height=340), width="stretch")
        st.caption("Drag to pan, scroll to zoom, hover for values. The forecast follows the daily routine but "
                   "stays below the tallest peaks: the known peak-hour weakness.")
        scatter = alt.Chart(view).mark_circle(size=18, opacity=0.5, color="#0f766e").encode(
            x=alt.X("y_kwh:Q", title="actual kWh"), y=alt.Y("pred_kwh:Q", title="forecast kWh"),
            tooltip=["target_hour:T", alt.Tooltip("y_kwh:Q", format=".3f"), alt.Tooltip("pred_kwh:Q", format=".3f")])
        top = float(max(view.y_kwh.max(), view.pred_kwh.max()))
        diag = alt.Chart(pd.DataFrame({"x": [0, top], "y": [0, top]})).mark_line(color="#9ca3af").encode(x="x", y="y")
        st.altair_chart((scatter + diag).properties(height=320), width="stretch")
        st.caption("Points below the grey line are underpredictions.")

    with tab_hist:
        st.caption("Recorded energy only (no model). House clock; all model-ready hours. The first and last days are partial.")
        hist = df_raw.assign(date=df_raw.target_hour.dt.floor("D"))
        daily = hist.groupby(["date", "period"], as_index=False)["y_kwh"].sum()
        st.altair_chart(alt.Chart(daily).mark_bar().encode(
            x=alt.X("date:T", title=None), y=alt.Y("y_kwh:Q", title="kWh per day"),
            color=alt.Color("period:N", scale=alt.Scale(domain=["development", "final test"],
                                                        range=["#0f766e", "#f59e0b"])),
            tooltip=["date:T", alt.Tooltip("y_kwh:Q", format=".2f")]).properties(height=260), width="stretch")
        local = hist.target_hour.where(hist.target_hour < pd.Timestamp("2016-03-27 02:00"),
                                       hist.target_hour + pd.Timedelta(hours=1))
        prof = hist.assign(hour=local.dt.hour, weekday=local.dt.day_name().str[:3])
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        heat = prof.groupby(["weekday", "hour"], as_index=False)["y_kwh"].mean()
        st.altair_chart(alt.Chart(heat).mark_rect().encode(
            x=alt.X("hour:O", title="local hour"), y=alt.Y("weekday:N", sort=days, title=None),
            color=alt.Color("y_kwh:Q", title="mean kWh", scale=alt.Scale(scheme="viridis")),
            tooltip=["weekday", "hour", alt.Tooltip("y_kwh:Q", format=".3f")]).properties(height=230),
            width="stretch")
        st.caption("Mean energy by weekday and local hour (daylight-saving corrected as in Part 1): "
                   "quiet nights and an 18:00 peak.")


# ------------------------------------------------------------------ Model comparison
def comparison():
    st.title("Model comparison")
    st.info("**5 machine-learning algorithms and 3 baselines.** Part 3's results on GitHub compare five "
            "algorithms (Ridge, Decision Tree, Random Forest, Gradient Boosting, SVR). A 10-algorithm "
            "comparison has not been produced, so none is shown here.")
    cmp_ = R.model_comparison()
    if cmp_ is None:
        return missing("validation_summary")
    badge("dev")
    st.markdown("##### All 40 features, Part 2 tuned settings (mean of 3 folds)")
    metric = st.segmented_control("Metric", ["MAE", "RMSE", "R2"], default="MAE") or "MAE"
    table = cmp_[["model", "type", "MAE_mean", "MAE_std", "RMSE_mean", "RMSE_std", "R2_mean", "R2_std",
                  "MAE_improvement_pct"]]
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        c: st.column_config.NumberColumn(format="%.4f") for c in table.columns if c[-4:] in ("mean", "_std")} | {
        "MAE_improvement_pct": st.column_config.NumberColumn("MAE vs Persistence %", format="%.2f")})
    st.caption("Click a column header to sort. Lower MAE/RMSE and higher R² are better.")
    order = list(cmp_.sort_values(f"{metric}_mean", ascending=metric != "R2").model)
    bars = alt.Chart(cmp_).mark_bar().encode(
        x=alt.X(f"{metric}_mean:Q", title=f"{metric} (mean of 3 folds, ± 1 std)"),
        y=alt.Y("model:N", sort=order, title=None),
        color=alt.Color("type:N", scale=alt.Scale(domain=list(BASE_COLOR), range=list(BASE_COLOR.values()))),
        tooltip=["model", "type", alt.Tooltip(f"{metric}_mean:Q", format=".4f"),
                 alt.Tooltip(f"{metric}_std:Q", format=".4f")])
    err = alt.Chart(cmp_).mark_errorbar().encode(
        x=alt.X(f"{metric}_low:Q", title=f"{metric} (mean of 3 folds, ± 1 std)"), x2=f"{metric}_high:Q", y=alt.Y("model:N", sort=order)).transform_calculate(
        **{f"{metric}_low": f"datum.{metric}_mean - datum.{metric}_std",
           f"{metric}_high": f"datum.{metric}_mean + datum.{metric}_std"})
    st.altair_chart((bars + err).properties(height=300), width="stretch")
    src("validation_summary")

    folds = R.read("validation_folds")
    if folds is not None:
        folds = folds.assign(model=folds.model.map(R.NAMES))
        st.markdown("##### Per fold")
        st.altair_chart(alt.Chart(folds).mark_line(point=True).encode(
            x=alt.X("fold:O", axis=alt.Axis(labelAngle=0)), y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False)), color="model:N",
            tooltip=["model", "fold", alt.Tooltip(f"{metric}:Q", format=".4f")]).properties(height=280),
            width="stretch")
        src("validation_folds")

    abl = R.ablation()
    if abl is not None:
        st.markdown("##### Every algorithm on every feature set (20 configurations)")
        badge("dev")
        heat = alt.Chart(abl).encode(
            x=alt.X("feature_set:N", sort=list(R.FEATURE_SETS.values()), title=None,
                    axis=alt.Axis(labelAngle=0, labelLimit=220, orient="top")),
            y=alt.Y("model:N", title=None, sort=list(abl[abl.experiment == "AB"].sort_values("MAE_mean").model)))
        st.altair_chart((heat.mark_rect().encode(
            color=alt.Color("MAE_mean:Q", scale=alt.Scale(scheme="tealblues", reverse=True), title="MAE"),
            tooltip=["model", "feature_set", alt.Tooltip("MAE_mean:Q", format=".4f"),
                     alt.Tooltip("RMSE_mean:Q", format=".4f"), alt.Tooltip("R2_mean:Q", format=".3f")])
            + heat.mark_text(fontSize=13).encode(
            text=alt.Text("MAE_mean:Q", format=".4f"),
            color=alt.condition(alt.datum.MAE_mean < 0.21, alt.value("white"), alt.value("#1f2937")))
        ).properties(height=alt.Step(44)), width="stretch")
        st.caption("Validation MAE (kWh). Darker = lower error. Rows sorted by MAE on A+B.")
        src("ablation")
        st.markdown("##### Trade-offs")
        ab = abl[abl.experiment == "AB"].set_index("model")
        best_mae, best_rmse, best_r2 = ab.MAE_mean.idxmin(), ab.RMSE_mean.idxmin(), ab.R2_mean.idxmax()
        fastest = ab.fit_seconds_mean.idxmin()
        full = abl[abl.experiment == "ABCD"].set_index("model").MAE_mean
        better = [m for m in ab.index if ab.MAE_mean[m] < full[m]]
        st.markdown(f"""
- **Typical error (MAE):** {best_mae} is best on 17 features ({ab.MAE_mean[best_mae]:.4f} kWh). MAE was the
  declared selection rule, so it was locked.
- **Large misses (RMSE) and explained variance (R²):** {best_rmse} has the lowest RMSE
  ({ab.RMSE_mean[best_rmse]:.4f}) and {best_r2} the highest R² ({ab.R2_mean[best_r2]:.3f}), against SVR's
  {ab.RMSE_mean['SVR']:.4f} and {ab.R2_mean['SVR']:.3f}. Lower RMSE means fewer very large misses;
  lower MAE means a smaller typical error.
- **Cost:** mean fit time per fold: SVR {ab.fit_seconds_mean['SVR']:.3f} s, Random Forest
  {ab.fit_seconds_mean['Random Forest']:.3f} s, Gradient Boosting {ab.fit_seconds_mean['Gradient Boosting']:.3f} s,
  fastest {fastest} {ab.fit_seconds_mean[fastest]:.4f} s (machine dependent).
- **Fewer features won:** {len(better)} of {len(ab)} algorithms scored a lower MAE on 17 features than on all 40.
- **Interpretability:** Ridge and the Decision Tree are easiest to explain; SVR and the ensembles need
  permutation importance (see Model optimization).
""")


# ------------------------------------------------------------------ Statistical analysis
def statistics():
    st.title("Statistical analysis")
    dm, boot, settings = R.read("dm"), R.read("bootstrap"), R.read("stats_settings")
    if dm is None or boot is None:
        missing("dm")
        st.code("python -m src.part4_stats", language="bash")
        return
    badge("p4")
    st.markdown(
        "Is a model's lower error real, or could it be chance? Each model is compared with **Persistence** "
        "hour by hour. These tests were computed in Part 4 from the prediction files Part 3 saved; nothing "
        "was refitted.")
    if settings:
        st.caption(f"Loss: {settings['loss']} · Diebold–Mariano with Newey–West variance ({settings['hac_lag_hours']} "
                   f"lags) and {settings['small_sample_correction']} correction · {settings['multiple_testing']} · "
                   f"{settings['bootstrap']} · alpha {settings['alpha']}")
    dev = dm[dm.period.str.startswith("development")]
    test = dm[dm.period.str.startswith("final")]

    st.subheader("Development validation: 8 comparisons with Persistence")
    badge("dev", "p4")
    show = dev[["model", "MAE_model", "MAE_persistence", "MAE_difference", "diff_ci_low", "diff_ci_high",
                "dm_statistic", "p_value", "p_holm", "verdict"]]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "MAE_model": st.column_config.NumberColumn("MAE model", format="%.4f"),
        "MAE_persistence": st.column_config.NumberColumn("MAE persistence", format="%.4f"),
        "MAE_difference": st.column_config.NumberColumn("difference", format="%+.4f"),
        "diff_ci_low": st.column_config.NumberColumn("95% CI low", format="%+.4f"),
        "diff_ci_high": st.column_config.NumberColumn("95% CI high", format="%+.4f"),
        "dm_statistic": st.column_config.NumberColumn("DM statistic", format="%.2f"),
        "p_value": st.column_config.NumberColumn("p (raw)", format="%.4f"),
        "p_holm": st.column_config.NumberColumn("p (Holm)", format="%.4f")})
    st.caption("1,872 validation hours (13 Feb – 1 May 2016). Negative difference = model better than Persistence.")
    colors = alt.Scale(domain=["better (significant)", "no significant difference", "worse (significant)"],
                       range=["#0f766e", "#9ca3af", "#dc2626"])
    fd = dm.assign(label=dm.model + np.where(dm.period.str.startswith("final"), " · FINAL TEST", " · validation"))
    rows = list(fd.sort_values("MAE_difference").label)
    ylab = alt.Y("label:N", sort=rows, title=None, axis=alt.Axis(labelLimit=320))
    forest = alt.Chart(fd)
    st.altair_chart((forest.mark_rule(strokeWidth=3).encode(
        x=alt.X("diff_ci_low:Q", title="MAE(model) − MAE(Persistence), kWh, 95% block-bootstrap CI"),
        x2="diff_ci_high:Q", y=ylab, color=alt.Color("verdict:N", scale=colors, legend=alt.Legend(orient="bottom")))
        + forest.mark_point(filled=True, size=70, color="#1f2937").encode(
        x="MAE_difference:Q", y=ylab,
        tooltip=["label", alt.Tooltip("MAE_difference:Q", format="+.4f"), alt.Tooltip("p_holm:Q", format=".4f")])
        + alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(strokeDash=[4, 3], color="#6b7280").encode(x="x:Q")
    ).properties(height=alt.Step(30)), width="stretch")
    st.caption("An interval entirely left of the dashed zero line means the model's error is reliably lower.")
    st.caption("Source: `results/part4/dm_tests.csv` (from `results/part3/validation/validation_predictions_checked.csv`, "
               "`results/part3/experiments/selected_validation_predictions.csv`, `results/part3/final/final_test_predictions.csv`)")

    st.subheader("Final test: selected SVR vs Persistence")
    badge("test", "p4")
    if not test.empty:
        t = test.iloc[0]
        c = st.columns([1, 1.6, 1, 1])
        c[0].metric("MAE difference (kWh)", f"{t.MAE_difference:+.4f}")
        c[1].metric("95% CI (kWh)", f"{t.diff_ci_low:+.3f} to {t.diff_ci_high:+.3f}")
        c[2].metric("DM statistic", f"{t.dm_statistic:.2f}")
        c[3].metric("p-value", "< 0.0001" if t.p_value < 1e-4 else f"{t.p_value:.4f}")
        verdict = {"better (significant)": "significantly better than Persistence",
                   "worse (significant)": "significantly worse than Persistence"}.get(t.verdict, t.verdict)
        st.success(f"On {int(t.n_hours)} unseen hours the selected SVR is **{verdict}** (Holm/alpha 0.05).")

    st.subheader("MAE with 95% block-bootstrap confidence intervals")
    b = boot.assign(label=boot.model.replace({"persistence": "Persistence"})
                    + np.where(boot.period.str.startswith("final"), " · FINAL TEST", " · validation"))
    yb = alt.Y("label:N", sort=list(b.sort_values(["period", "MAE"]).label), title=None,
               axis=alt.Axis(labelLimit=320))
    base = alt.Chart(b)
    st.altair_chart((base.mark_rule(strokeWidth=3, color="#0f766e").encode(
        x=alt.X("ci_low:Q", title="MAE (kWh)"), x2="ci_high:Q", y=yb)
        + base.mark_point(filled=True, size=60, color="#1f2937").encode(
        x="MAE:Q", y=yb,
        tooltip=["label", alt.Tooltip("MAE:Q", format=".4f"), alt.Tooltip("ci_low:Q", format=".4f"),
                 alt.Tooltip("ci_high:Q", format=".4f")])).properties(height=alt.Step(28)), width="stretch")
    st.caption("Source: `results/part4/bootstrap_mae.csv`")

    with st.expander("What these tests mean (for the viva)", expanded=True):
        st.markdown("""
- **Diebold–Mariano (DM) test.** For every hour, take the model's absolute error minus Persistence's.
  If the model were no better, these differences would average zero. DM checks whether their average is
  far enough from zero, allowing for the fact that neighbouring hours' errors are related (Newey–West
  variance over 24 hours).
- **Holm correction.** With 8 comparisons, one may look significant by luck. Holm adjusts the p-values
  so the chance of *any* false "significant" stays at 5 %. Example: Random Forest has raw p = 0.023
  but Holm p = 0.093, so its small gain is **not** significant.
- **Block bootstrap.** Resample the hours in 24-hour blocks 2,000 times and recompute the MAE each time;
  the middle 95 % of results is the confidence interval. Blocks keep each day's pattern intact.
- **Caveat.** The selected SVR (17 features) was *chosen* on these validation folds, so its validation
  p-value is optimistic. The final-test comparison is the independent one, and it is also significant.
""")


# ------------------------------------------------------------------ Model optimization
def optimization():
    st.title("Model optimization")
    t = st.tabs(["Learning curve", "Feature ablation", "Feature importance", "Hyperparameters",
                 "Residuals & peaks", "Robustness"])
    with t[0]:
        badge("dev")
        lc = R.fold_learning_curve()
        if lc is None:
            return missing("ablation_folds")
        fs = st.selectbox("Feature set", list(R.FEATURE_SETS.values()), index=1)
        st.altair_chart(alt.Chart(lc[lc.feature_set == fs]).mark_line(point=True).encode(
            x=alt.X("train_rows:Q", title="training hours (expanding folds)", scale=alt.Scale(zero=False)),
            y=alt.Y("MAE:Q", title="validation MAE (kWh)", scale=alt.Scale(zero=False)), color="model:N",
            tooltip=["model", "fold", "train_rows", alt.Tooltip("MAE:Q", format=".4f")]).properties(height=320),
            width="stretch")
        st.caption("Each point is one expanding fold: the model trains on more history and is validated on the next "
                   "624 hours. The validation windows differ too (Feb–Mar, Mar–Apr, Apr–May), so this is a "
                   "fold-by-fold view of training size, not a controlled learning curve.")
        src("ablation_folds")
    with t[1]:
        badge("dev")
        abl = R.ablation()
        if abl is not None:
            st.altair_chart(alt.Chart(abl).mark_line(point=True).encode(
                x=alt.X("feature_set:N", sort=list(R.FEATURE_SETS.values()), title=None,
                        axis=alt.Axis(labelAngle=0, labelLimit=240)),
                y=alt.Y("MAE_mean:Q", title="validation MAE (kWh)", scale=alt.Scale(zero=False)), color="model:N",
                tooltip=["model", "feature_set", alt.Tooltip("MAE_mean:Q", format=".4f")]).properties(height=320),
                width="stretch")
            w = abl.pivot(index="model", columns="experiment", values="MAE_mean")
            st.markdown(f"Adding the calendar (B) lowers MAE for {(w.AB < w.A).sum()} of {len(w)} algorithms; "
                        f"adding indoor environment (C) raises it for {(w.ABC > w.AB).sum()} of {len(w)}; lighting "
                        f"(D) changes it by at most {(w.ABCD - w.ABC).abs().max():.4f} kWh. Best overall: "
                        f"{w.stack().idxmin()[0]} on {R.FEATURE_SETS[w.stack().idxmin()[1]]}.")
            src("ablation")
    with t[2]:
        badge("dev")
        imp = R.importance()
        if imp is not None:
            st.altair_chart((alt.Chart(imp).mark_bar(color="#0f766e").encode(
                x=alt.X("mean:Q", title="MAE increase when shuffled (kWh)"), y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=200)),
                tooltip=["feature", alt.Tooltip("mean:Q", format=".4f"), alt.Tooltip("std:Q", format=".4f")])
            ).properties(height=alt.Step(24)), width="stretch")
            st.caption("Permutation importance for the selected SVR, mean over 3 folds (5 repeats, seed 42). It "
                       "measures what the model relies on, not cause and effect.")
            src("importance")
    with t[3]:
        badge("dev")
        hp = R.hyperparameters()
        if hp is not None:
            m = st.selectbox("Algorithm", sorted(hp.model.unique()), index=sorted(hp.model.unique()).index("SVR"))
            sub = hp[hp.model == m]
            st.altair_chart(alt.Chart(sub).mark_bar().encode(
                x=alt.X("mae_kwh:Q", title="mean validation MAE (kWh)"),
                y=alt.Y("parameters:N", sort="x", title=None, axis=alt.Axis(labelLimit=400)),
                color=alt.condition(alt.datum.rank_in_model == 1, alt.value("#0f766e"), alt.value("#9ca3af")),
                tooltip=["parameters", alt.Tooltip("mae_kwh:Q", format=".4f"), alt.Tooltip("r2:Q", format=".3f"),
                         alt.Tooltip("fit_seconds:Q", format=".3f")]).properties(height=alt.Step(28)),
                width="stretch")
            spread = sub.mae_kwh.max() - sub.mae_kwh.min()
            st.caption(f"Part 2 grid search on all 40 features. Best setting in green. Spread between best and "
                       f"worst: {spread:.4f} kWh.")
            src("grid")
    with t[4]:
        badge("test")
        preds = R.read("final_predictions")
        errs = R.read("final_errors")
        if preds is None:
            return missing("final_predictions")
        thr = final["high_consumption_threshold"]["threshold_kwh"] if final["high_consumption_threshold"] else 1.22
        res = preds.assign(residual=preds.pred_kwh - preds.actual_kwh, peak=preds.actual_kwh >= thr)
        c = st.columns(2)
        c[0].altair_chart(alt.Chart(res).mark_bar(color="#0f766e").encode(
            x=alt.X("residual:Q", bin=alt.Bin(maxbins=50), title="forecast − actual (kWh)"),
            y=alt.Y("count()", title="hours")).properties(height=280, title="Residual distribution"), width="stretch")
        c[1].altair_chart(alt.Chart(res).mark_circle(size=20, opacity=0.6).encode(
            x=alt.X("actual_kwh:Q", title="actual kWh"), y=alt.Y("residual:Q", title="forecast − actual"),
            color=alt.Color("peak:N", scale=alt.Scale(domain=[False, True], range=["#0f766e", "#dc2626"]),
                            title=f"actual ≥ {thr} kWh"),
            tooltip=["target_hour", alt.Tooltip("actual_kwh:Q", format=".3f"), alt.Tooltip("residual:Q", format=".3f")]
        ).properties(height=280, title="Residual vs actual"), width="stretch")
        if errs is not None:
            hi = errs[errs.group == "high_consumption"].set_index("model")
            st.markdown(f"**Peak hours (actual ≥ {thr} kWh, {int(hi.loc['SVR', 'n'])} of {len(res)}):** SVR MAE "
                        f"{hi.loc['SVR', 'MAE']:.3f} vs Persistence {hi.loc['Persistence', 'MAE']:.3f}; SVR "
                        f"underpredicts by {abs(hi.loc['SVR', 'bias_kwh']):.2f} kWh on average.")
            hourly = errs[errs.group == "hour"].assign(hour=lambda d: d.value.astype(int))
            st.altair_chart(alt.Chart(hourly).mark_line(point=True).encode(
                x=alt.X("hour:O", title="local hour (Brussels time)", axis=alt.Axis(labelAngle=0)), y=alt.Y("MAE:Q", title="final-test MAE (kWh)"),
                color=alt.Color("model:N", scale=alt.Scale(domain=["SVR", "Persistence"], range=["#0f766e", "#f59e0b"])),
                tooltip=["model", "hour", alt.Tooltip("MAE:Q", format=".3f")]).properties(height=280), width="stretch")
            src("final_predictions", "final_errors")
    with t[5]:
        badge("dev")
        rob = R.read("robustness")
        if rob is not None:
            agg = rob.groupby(["scenario", "model", "feature_set", "role"], as_index=False)["MAE"].mean()
            agg["label"] = agg.model + " " + agg.feature_set + " · " + agg.scenario.str.replace("_", " ")
            st.altair_chart(alt.Chart(agg).mark_bar().encode(
                x=alt.X("MAE:Q", title="validation MAE (kWh)"),
                y=alt.Y("label:N", sort="x", title=None, axis=alt.Axis(labelLimit=420)),
                color=alt.Color("role:N", scale=alt.Scale(domain=["selected", "sensor_reference"],
                                                          range=["#0f766e", "#9ca3af"])),
                tooltip=["label", alt.Tooltip("MAE:Q", format=".4f")]).properties(height=alt.Step(30)),
                width="stretch")
            st.caption("A one-hour delay in energy history hurts far more than 10 % missing values. Sensor scenarios "
                       "use a 40-feature Random Forest reference, since the selected SVR uses no sensors.")
            src("robustness")


# ------------------------------------------------------------------ System information
def system():
    st.title("System information")
    st.subheader("Architecture")
    st.graphviz_chart("""
digraph G { rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f1f5f4", color="#0f766e",
fontname="Helvetica", fontsize=11]; edge [color="#6b7280"];
raw [label="UCI raw data\\n19,735 × 10-min readings"];
p1 [label="Part 1\\nhourly aggregation\\n40 past-only features"];
p2 [label="Part 2\\n3 baselines, 5 models\\nexpanding folds, grid search"];
p3 [label="Part 3\\nablation, selection lock\\none final test"];
model [label="Locked SVR pipeline\\nimputer → scaler → SVR\\n17 features", fillcolor="#ccfbf1"];
stats [label="Part 4 statistics\\nDM, Holm, bootstrap"];
app [label="Streamlit dashboard\\nreplay, comparison,\\nstatistics, optimization", fillcolor="#dbeafe"];
raw -> p1 -> p2 -> p3 -> model -> app; p3 -> stats -> app; p1 -> app; }""", width="stretch")
    st.subheader("Limitations")
    rob = R.read("robustness")
    delay_note = ""
    if rob is not None:
        svr = rob[rob.role == "selected"].groupby("scenario").MAE.mean()
        delay_note = f" (a 1-hour delay raised validation MAE by {100 * (svr.delayed_energy_history / svr.normal - 1):.1f} %)"
    st.markdown(f"""
- **One house, 4.5 months** (January–May 2016), one test window of 624 hours: results hold for this dataset.
- **Peak hours are underpredicted**; on them the SVR is slightly worse than Persistence.
- **Selection is not nested**: the same folds tuned settings and chose the feature set, so validation
  scores are optimistic. The final test is the honest estimate.
- **Historical replay, not live**: a live version needs a meter feed that arrives on time{delay_note}.
- **Timestamp convention** (time zone, interval start/end) is inferred, not confirmed by the data source.
- **Only 5 algorithms** were compared by Part 3.
""")
    st.subheader("Reproducibility")
    st.code("py -3.10 -m venv --clear .venv\n"
            ".venv\\Scripts\\python -m pip install -r requirements-dashboard.txt\n"
            f"{replay.REFIT_COMMAND}\n"
            "python -m src.part4_stats\n"
            "python -m pytest -q\n"
            "streamlit run dashboard/app.py", language="bash")
    c = st.columns(2)
    with c[0]:
        st.markdown("**Locked model provenance**")
        prov = meta.get("data_provenance", {}).get("input_sha256", {})
        st.dataframe(pd.DataFrame({"input": list(prov), "sha256": [v[:16] + "…" for v in prov.values()]}),
                     hide_index=True, width="stretch")
        st.caption(f"scikit-learn {meta.get('sklearn')} · estimator hash {meta.get('estimator_hash', '')[:12]}")
    with c[1]:
        st.markdown("**Result files used by this dashboard**")
        st.dataframe(pd.DataFrame({"file": [R.source(k) for k in R.FILES],
                                   "present": [R.FILES[k].exists() for k in R.FILES]}),
                     hide_index=True, width="stretch")
        env = R.read("environment")
        if env:
            with st.expander("Part 3 package versions"):
                st.code(env)


{"Overview": overview, "Energy forecasting": forecasting, "Model comparison": comparison,
 "Statistical analysis": statistics, "Model optimization": optimization, "System information": system}[page]()
