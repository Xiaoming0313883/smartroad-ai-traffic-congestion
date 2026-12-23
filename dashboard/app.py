import io
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import MODEL_FILE_MAP, AppSettings, load_settings

cfg: AppSettings = load_settings()

st.set_page_config(
    page_title=cfg.app_title,
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# VISUAL THEME & CONSTANTS
# ==============================================================================
CLASS_ORDER = ["Free-flow", "Moderate", "Heavy", "Gridlock"]

STATE_STYLE = {
    "Free-flow": {
        "color": "#10b981",
        "bg": "rgba(16, 185, 129, 0.13)",
        "border": "rgba(16, 185, 129, 0.55)",
        "icon": "🟢",
        "headline": "OPTIMAL FREE-FLOW TRAFFIC",
        "action": "Maintain standard signal timing cycle. No speed advisory or rerouting required.",
    },
    "Moderate": {
        "color": "#f59e0b",
        "bg": "rgba(245, 158, 11, 0.13)",
        "border": "rgba(245, 158, 11, 0.55)",
        "icon": "🟡",
        "headline": "MODERATE TRAFFIC VOLUME",
        "action": "Enable adaptive green-phase extension (+10s) on main corridor and monitor queue buildup.",
    },
    "Heavy": {
        "color": "#f97316",
        "bg": "rgba(249, 115, 22, 0.14)",
        "border": "rgba(249, 115, 22, 0.55)",
        "icon": "🟠",
        "headline": "HEAVY CONGESTION DETECTED",
        "action": "Activate arterial green-wave priority, post variable speed advisory, and suggest alternate routes.",
    },
    "Gridlock": {
        "color": "#ef4444",
        "bg": "rgba(239, 68, 68, 0.15)",
        "border": "rgba(239, 68, 68, 0.65)",
        "icon": "🔴",
        "headline": "CRITICAL GRIDLOCK SATURATION",
        "action": "Trigger upstream diversion alerts, meter inbound intersections, and dispatch incident response review.",
    },
}

FEATURE_LABELS = {
    "avg_speed_kmph": "Average Speed",
    "density_veh_per_km": "Vehicle Density",
    "avg_wait_time_s": "Average Wait Time",
    "occupancy_pct": "Road Occupancy",
    "flow_veh_per_hr": "Traffic Flow Rate",
    "queue_length_veh": "Queue Length",
    "avg_accel_ms2": "Mean Acceleration",
    "heading_deg": "Vehicle Heading",
    "signal_state_num": "Traffic Signal Index",
    "incident_num": "Incident Severity Index",
    "temp_c": "Ambient Temperature",
    "visibility_km": "Road Visibility",
    "rain_intensity_mmph": "Rainfall Intensity",
}

st.markdown(
    """
<style>
    .block-container {
        padding-top: 3.2rem;
        padding-bottom: 2.2rem;
        max-width: 1440px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #0369a1 100%);
        border: 1px solid rgba(56, 189, 248, 0.35);
        border-radius: 16px;
        padding: 20px 26px;
        margin-bottom: 18px;
        box-shadow: 0 12px 32px rgba(2, 132, 199, 0.18);
    }
    .hero-kicker {
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 1.2px;
        text-transform: uppercase;
        color: #7dd3fc;
        margin-bottom: 4px;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 4px 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.94rem;
        color: #cbd5e1;
        margin: 0 0 12px 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
    }
    .pill {
        background: rgba(15, 23, 42, 0.62);
        border: 1px solid rgba(148, 163, 184, 0.32);
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 0.76rem;
        font-weight: 600;
        color: #e2e8f0;
    }
    .pill-accent {
        background: rgba(56, 189, 248, 0.16);
        border-color: rgba(56, 189, 248, 0.5);
        color: #7dd3fc;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: linear-gradient(180deg, rgba(19, 28, 49, 0.92), rgba(15, 23, 42, 0.92));
        border: 1px solid rgba(56, 189, 248, 0.22) !important;
        border-radius: 14px !important;
        padding: 4px 6px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22);
    }
    .group-header {
        font-size: 0.88rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.7px;
        color: #38bdf8;
        border-bottom: 1px solid rgba(56, 189, 248, 0.22);
        padding-bottom: 6px;
        margin-bottom: 10px;
    }
    .pred-banner {
        border-radius: 16px;
        padding: 20px 22px;
        margin-bottom: 14px;
        box-shadow: 0 10px 26px rgba(0, 0, 0, 0.25);
    }
    .pred-kicker {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 1.1px;
        text-transform: uppercase;
        opacity: 0.9;
    }
    .pred-state {
        font-size: 2.05rem;
        font-weight: 800;
        margin: 4px 0;
        line-height: 1.15;
    }
    .pred-action {
        font-size: 0.9rem;
        color: #e2e8f0;
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px solid rgba(255, 255, 255, 0.14);
    }
    .kpi-card {
        background: rgba(19, 28, 49, 0.88);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-top: 3px solid #38bdf8;
        border-radius: 12px;
        padding: 12px 15px;
    }
    .kpi-lbl {
        font-size: 0.73rem;
        text-transform: uppercase;
        letter-spacing: 0.6px;
        color: #94a3b8;
        font-weight: 700;
    }
    .kpi-val {
        font-size: 1.42rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 3px;
    }
    .kpi-sub {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 2px;
    }
    .consensus-box {
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 10px;
        padding: 10px 12px;
        text-align: center;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# ARTIFACT LOADERS (CACHED)
# ==============================================================================
@st.cache_resource
def load_schema_and_models(schema_path_str: str, models_dir_str: str):
    schema_p = Path(schema_path_str)
    models_d = Path(models_dir_str)
    if not schema_p.exists():
        raise FileNotFoundError(f"Feature schema not found at {schema_p}")
    schema = json.loads(schema_p.read_text(encoding="utf-8"))

    loaded = {}
    for display_name, fname in MODEL_FILE_MAP.items():
        fpath = models_d / fname
        if fpath.exists():
            loaded[display_name] = joblib.load(fpath)
    if not loaded:
        raise FileNotFoundError(f"No trained .joblib pipelines found in {models_d}")
    return schema, loaded


@st.cache_data
def load_optional_data(demo_path_str: str, reports_dir_str: str):
    demo_p = Path(demo_path_str)
    rep_d = Path(reports_dir_str)
    demo_df = pd.read_csv(demo_p) if demo_p.exists() else None
    test_metrics = pd.read_csv(rep_d / "model_comparison_test.csv") if (rep_d / "model_comparison_test.csv").exists() else None
    val_metrics = pd.read_csv(rep_d / "model_comparison_val.csv") if (rep_d / "model_comparison_val.csv").exists() else None
    return demo_df, test_metrics, val_metrics


try:
    schema, all_models = load_schema_and_models(str(cfg.schema_path), str(cfg.models_dir))
    demo_df, test_metrics_df, val_metrics_df = load_optional_data(str(cfg.demo_samples_path), str(cfg.reports_dir))
except Exception as exc:
    st.error(f"Failed to load model artifacts: {exc}")
    st.info("Make sure `VANET_Traffic_Congestion_ML_Pipeline.ipynb` has been executed first so `models/best_model.joblib` and `models/feature_schema.json` exist.")
    st.stop()

FEATURES: list[str] = schema["features"]
FEAT_META: dict = schema["feature_metadata"]
TRAIN_MIN: dict = schema["train_min"]
TRAIN_MEDIAN: dict = schema["train_median"]
TRAIN_MAX: dict = schema["train_max"]


# ==============================================================================
# VALIDATION HELPERS
# ==============================================================================
def validate_single_input(values: dict) -> tuple[list[str], list[str]]:
    """Returns (hard_errors, extrapolation_warnings) for a single input dict."""
    errors, warnings_list = [], []
    for f in FEATURES:
        v = values.get(f)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            errors.append(f"`{f}` is missing or non-numeric.")
            continue
        meta = FEAT_META.get(f, {})
        h_min, h_max = meta.get("hard_min", -1e9), meta.get("hard_max", 1e9)
        if v < h_min or v > h_max:
            errors.append(
                f"**{FEATURE_LABELS.get(f, f)} (`{f}`)** = `{v}` violates physical bounds `[{h_min}, {h_max}] {meta.get('unit', '')}`."
            )
        elif v < TRAIN_MIN[f] or v > TRAIN_MAX[f]:
            warnings_list.append(
                f"**{FEATURE_LABELS.get(f, f)} (`{f}`)** = `{v:.2f}` is outside observed training range `[{TRAIN_MIN[f]:.2f}, {TRAIN_MAX[f]:.2f}]` (extrapolating)."
            )
    return errors, warnings_list


def validate_batch_dataframe(raw_df: pd.DataFrame) -> dict:
    """Validates an uploaded CSV DataFrame for batch prediction."""
    if raw_df.empty:
        return {"ok": False, "error": "Uploaded CSV contains 0 rows."}
    if len(raw_df) > cfg.max_batch_rows:
        return {
            "ok": False,
            "error": f"Uploaded CSV has {len(raw_df):,} rows, exceeding MAX_BATCH_ROWS ({cfg.max_batch_rows:,}) configured in `.env`.",
        }

    missing_cols = [c for c in FEATURES if c not in raw_df.columns]
    if missing_cols:
        return {
            "ok": False,
            "error": f"Missing {len(missing_cols)} required input column(s): `{', '.join(missing_cols)}`",
        }

    coerced = raw_df[FEATURES].apply(pd.to_numeric, errors="coerce")
    nan_mask = coerced.isna().any(axis=1)

    phys_bad_mask = pd.Series(False, index=raw_df.index)
    extrap_mask = pd.Series(False, index=raw_df.index)
    for f in FEATURES:
        meta = FEAT_META.get(f, {})
        h_min, h_max = meta.get("hard_min", -1e9), meta.get("hard_max", 1e9)
        col_s = coerced[f]
        phys_bad_mask |= (col_s < h_min) | (col_s > h_max)
        extrap_mask |= (col_s < TRAIN_MIN[f]) | (col_s > TRAIN_MAX[f])

    invalid_mask = nan_mask | phys_bad_mask
    valid_indices = raw_df.index[~invalid_mask]

    if len(valid_indices) == 0:
        return {
            "ok": False,
            "error": (
                f"All {len(raw_df)} row(s) failed validation "
                f"({int(nan_mask.sum())} non-numeric/missing, {int(phys_bad_mask.sum())} physical-bound violations)."
            ),
        }

    return {
        "ok": True,
        "valid_X": coerced.loc[valid_indices],
        "valid_raw": raw_df.loc[valid_indices],
        "total_rows": len(raw_df),
        "valid_rows": len(valid_indices),
        "skipped_nan": int(nan_mask.sum()),
        "skipped_physical": int((phys_bad_mask & ~nan_mask).sum()),
        "extrapolated_rows": int((extrap_mask & ~invalid_mask).sum()),
        "extra_cols_ignored": [c for c in raw_df.columns if c not in FEATURES and c != "label"],
    }


# ==============================================================================
# SESSION STATE INITIALIZATION
# ==============================================================================
if "sensor_vals" not in st.session_state:
    if demo_df is not None and len(demo_df) > 0:
        first_row = demo_df.iloc[0]
        st.session_state.sensor_vals = {f: float(first_row[f]) for f in FEATURES}
        st.session_state.preset_truth = str(first_row["label"]) if "label" in first_row else None
        st.session_state.preset_tag = f"Unseen Test Sample #1 ({st.session_state.preset_truth})"
    else:
        st.session_state.sensor_vals = {f: float(TRAIN_MEDIAN[f]) for f in FEATURES}
        st.session_state.preset_truth = None
        st.session_state.preset_tag = "Training Median Baseline"

for f in FEATURES:
    wkey = f"inp_{f}"
    if wkey not in st.session_state:
        st.session_state[wkey] = float(st.session_state.sensor_vals[f])


def apply_preset_row(row_dict: dict, truth_label: str | None, tag: str):
    for f in FEATURES:
        val = round(float(row_dict[f]), 4)
        st.session_state.sensor_vals[f] = val
        st.session_state[f"inp_{f}"] = val
    st.session_state.preset_truth = truth_label
    st.session_state.preset_tag = tag


def on_manual_widget_change(feat_name: str):
    st.session_state.sensor_vals[feat_name] = float(st.session_state[f"inp_{feat_name}"])
    st.session_state.preset_truth = None
    st.session_state.preset_tag = "Custom Manual Sensor Configuration"


# ==============================================================================
# SIDEBAR CONTROLS & NAVIGATION
# ==============================================================================
named_models = [k for k in MODEL_FILE_MAP if k != "best" and k in all_models]
default_choice = cfg.default_model_name
if default_choice == "best":
    default_choice = schema.get("selected_model", named_models[0])
if default_choice not in named_models:
    default_choice = named_models[0]

with st.sidebar:
    st.markdown("### 🚦 SmartRoad AI")
    st.caption("SAIA 2113 • Machine Learning Prototype")

    nav_page = st.radio(
        "Navigation",
        [
            "🎛️ Live Traffic Simulator",
            "📂 Batch CSV Analyzer",
            "🏆 Model Arena & Diagnostics",
            "⚙️ System & .env Config",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("#### 🧠 Inference Engine")
    if cfg.allow_model_switching:
        active_model_name = st.selectbox(
            "Active Trained Pipeline",
            options=named_models,
            index=named_models.index(default_choice),
            help="Configured via DEFAULT_MODEL_NAME and ALLOW_MODEL_SWITCHING in dashboard/.env",
        )
    else:
        active_model_name = default_choice
        st.info(f"Locked by `.env`: **{active_model_name}**")

    active_pipeline = all_models[active_model_name]

    show_consensus = st.toggle("Compare all 5 models live", value=True)

    st.markdown("---")
    st.markdown("#### 📡 `.env` Runtime Profile")
    st.markdown(
        f"""
- **Default Model:** `{cfg.default_model_name}`
- **Host / Port:** `{cfg.host}:{cfg.port}`
- **Low-Conf Alert:** `< {cfg.confidence_warn_threshold*100:.0f}%`
- **Batch Row Cap:** `{cfg.max_batch_rows:,}`
- **Input Channels:** `{len(FEATURES)} features`
"""
    )

# ==============================================================================
# HERO HEADER
# ==============================================================================
st.markdown(
    f"""
<div class="hero-banner">
    <div class="hero-kicker">Intelligent Transportation Systems • Live Model Inference</div>
    <div class="hero-title">{cfg.app_title}</div>
    <div class="hero-sub">{cfg.app_subtitle}</div>
    <div class="pill-row">
        <span class="pill pill-accent">🧠 Active Pipeline: {active_model_name}</span>
        <span class="pill">📊 13 Roadside &amp; Weather Sensors</span>
        <span class="pill">🎯 Test Macro-F1: 99.14% (N = 29,358)</span>
        <span class="pill">⚡ Zero-Leakage StandardScaler Pipeline</span>
        <span class="pill">🔌 .env Port: {cfg.port}</span>
    </div>
</div>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# VIEW 1: LIVE TRAFFIC SIMULATOR (SINGLE-RECORD ON-DEMAND INFERENCE)
# ==============================================================================
if nav_page == "🎛️ Live Traffic Simulator":
    # Scenario Preset Bar
    st.markdown("##### ⚡ Quick-Load Unseen Held-Out Test Scenarios (`demo_samples.csv`)")
    pcols = st.columns(6)
    if demo_df is not None:
        for idx_c, cls_name in enumerate(CLASS_ORDER):
            sub_cls = demo_df[demo_df["label"] == cls_name]
            if len(sub_cls) > 0:
                icon_c = STATE_STYLE[cls_name]["icon"]
                if pcols[idx_c].button(f"{icon_c} {cls_name}", width="stretch"):
                    pick = sub_cls.sample(1).iloc[0]
                    apply_preset_row(pick.to_dict(), cls_name, f"Unseen Test Row ({cls_name})")
                    st.rerun()
        if pcols[4].button("🎲 Random Row", width="stretch"):
            pick = demo_df.sample(1).iloc[0]
            apply_preset_row(pick.to_dict(), str(pick["label"]), f"Random Unseen Test Row ({pick['label']})")
            st.rerun()
    if pcols[5].button("↺ Medians", width="stretch"):
        apply_preset_row(TRAIN_MEDIAN, None, "Training Median Baseline")
        st.rerun()

    st.caption(f"Current Input Source: **{st.session_state.preset_tag}**")

    left_col, right_col = st.columns([1.12, 1.0], gap="large")

    # ---- LEFT: ORGANIZED SENSOR CONTROLS ----
    with left_col:
        groups = [
            ("🚗 Traffic Flow & Queue Sensors (6)", [
                "avg_speed_kmph", "density_veh_per_km", "flow_veh_per_hr",
                "occupancy_pct", "queue_length_veh", "avg_wait_time_s",
            ]),
            ("🧭 Vehicle Dynamics & Intersection Control (4)", [
                "avg_accel_ms2", "heading_deg", "signal_state_num", "incident_num",
            ]),
            ("🌧️ Weather & Visibility Sensors (3)", [
                "temp_c", "visibility_km", "rain_intensity_mmph",
            ]),
        ]

        for grp_title, grp_feats in groups:
            with st.container(border=True):
                st.markdown(f'<div class="group-header">{grp_title}</div>', unsafe_allow_html=True)
                g_cols = st.columns(2)
                for idx_f, f in enumerate(grp_feats):
                    meta = FEAT_META[f]
                    unit = meta["unit"]
                    t_min, t_max = TRAIN_MIN[f], TRAIN_MAX[f]
                    step_val = 0.01 if (t_max - t_min) < 10 else (0.1 if (t_max - t_min) < 200 else 1.0)
                    with g_cols[idx_f % 2]:
                        st.number_input(
                            label=f"{FEATURE_LABELS[f]} ({unit})",
                            value=float(st.session_state[f"inp_{f}"]),
                            step=float(step_val),
                            format="%.2f",
                            key=f"inp_{f}",
                            on_change=on_manual_widget_change,
                            args=(f,),
                            help=f"Column `{f}` | Observed training range: [{t_min:.2f}, {t_max:.2f}] {unit} | Hard physical bounds: [{meta['hard_min']}, {meta['hard_max']}]",
                        )

    # ---- RIGHT: REAL-TIME MODEL INFERENCE & VISUAL ANALYTICS ----
    with right_col:
        current_vals = {f: float(st.session_state[f"inp_{f}"]) for f in FEATURES}
        hard_errors, extrap_warnings = validate_single_input(current_vals)

        if hard_errors:
            st.error("### ⛔ Input Validation Blocked Inference\n" + "\n".join(f"- {e}" for e in hard_errors))
        else:
            X_single = pd.DataFrame([current_vals])[FEATURES]
            t0 = time.perf_counter()
            pred_class = str(active_pipeline.predict(X_single)[0])
            raw_proba = active_pipeline.predict_proba(X_single)[0]
            latency_ms = (time.perf_counter() - t0) * 1000.0

            proba_map = {str(cls): float(p) for cls, p in zip(active_pipeline.classes_, raw_proba)}
            ordered_probs = [proba_map.get(c, 0.0) for c in CLASS_ORDER]
            top_conf = proba_map[pred_class]
            st_info = STATE_STYLE[pred_class]

            truth_html = ""
            if st.session_state.preset_truth is not None:
                matched = st.session_state.preset_truth == pred_class
                badge_col = "#10b981" if matched else "#ef4444"
                badge_txt = "✓ Matches Unseen Test Label" if matched else f"✗ True Test Label: {st.session_state.preset_truth}"
                truth_html = (
                    f'<div style="margin-top:6px;"><span style="display:inline-block;white-space:nowrap;'
                    f'background:rgba(0,0,0,0.38);border:1px solid {badge_col};'
                    f'color:{badge_col};padding:3px 11px;border-radius:999px;font-size:0.75rem;font-weight:700;">'
                    f"{badge_txt}</span></div>"
                )

            st.markdown(
                f"""
<div class="pred-banner" style="background:{st_info['bg']};border:1.5px solid {st_info['border']};">
    <div class="pred-kicker" style="color:{st_info['color']};">
        Live Inference Output • {active_model_name} • {latency_ms:.2f} ms
    </div>
    <div class="pred-state" style="color:{st_info['color']};">
        {st_info['icon']} {pred_class.upper()} &nbsp;<span style="font-size:1.15rem;font-weight:600;color:#f8fafc;">({top_conf*100:.2f}% confidence)</span>
    </div>
    <div style="font-size:0.84rem;font-weight:700;color:#cbd5e1;">{st_info['headline']}</div>
    {truth_html}
    <div class="pred-action"><strong>Recommended TMC Action:</strong> {st_info['action']}</div>
</div>
""",
                unsafe_allow_html=True,
            )

            if top_conf < cfg.confidence_warn_threshold:
                st.warning(
                    f"⚠️ **Low-Confidence Transition State ({top_conf*100:.1f}% < {cfg.confidence_warn_threshold*100:.0f}%):** "
                    "Measurements sit near a boundary between adjacent congestion levels."
                )

            if extrap_warnings:
                with st.expander(f"⚠️ {len(extrap_warnings)} Feature(s) Outside Observed Training Range (Extrapolating)", expanded=True):
                    for w in extrap_warnings:
                        st.markdown(f"- {w}")

            # ---- Probability Distribution Bar Chart ----
            fig_prob = go.Figure(
                go.Bar(
                    x=[p * 100 for p in ordered_probs],
                    y=CLASS_ORDER,
                    orientation="h",
                    marker=dict(
                        color=[STATE_STYLE[c]["color"] for c in CLASS_ORDER],
                        line=dict(color="rgba(255,255,255,0.35)", width=1),
                    ),
                    text=[f"{p*100:.2f}%" for p in ordered_probs],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            fig_prob.update_layout(
                title="Class Probability Distribution — predict_proba()",
                xaxis=dict(title="Predicted Probability (%)", range=[0, 114], gridcolor="rgba(148,163,184,0.12)"),
                yaxis=dict(autorange="reversed"),
                height=250,
                margin=dict(l=10, r=35, t=42, b=28),
                paper_bgcolor="rgba(19,28,49,0.75)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#e2e8f0", size=12),
            )
            st.plotly_chart(fig_prob, width="stretch")

            # ---- Normalized Sensor Fingerprint Radar Chart ----
            radar_feats = [
                "avg_speed_kmph", "flow_veh_per_hr", "visibility_km",
                "rain_intensity_mmph", "avg_wait_time_s", "queue_length_veh",
                "occupancy_pct", "density_veh_per_km",
            ]
            radar_labels = [FEATURE_LABELS[f] for f in radar_feats]

            def norm_0_100(f_name: str, val: float) -> float:
                span = max(TRAIN_MAX[f_name] - TRAIN_MIN[f_name], 1e-6)
                return float(np.clip((val - TRAIN_MIN[f_name]) / span * 100.0, 0.0, 100.0))

            user_r = [norm_0_100(f, current_vals[f]) for f in radar_feats]
            fig_radar = go.Figure()
            if demo_df is not None and pred_class in demo_df["label"].values:
                ref_med = demo_df[demo_df["label"] == pred_class][radar_feats].median()
                ref_r = [norm_0_100(f, float(ref_med[f])) for f in radar_feats]
                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=ref_r + [ref_r[0]],
                        theta=radar_labels + [radar_labels[0]],
                        fill="toself",
                        name=f"Typical {pred_class} Profile",
                        line=dict(color="rgba(148, 163, 184, 0.65)", dash="dot"),
                        fillcolor="rgba(148, 163, 184, 0.12)",
                    )
                )

            fig_radar.add_trace(
                go.Scatterpolar(
                    r=user_r + [user_r[0]],
                    theta=radar_labels + [radar_labels[0]],
                    fill="toself",
                    name="Current Road Segment",
                    line=dict(color=st_info["color"], width=2.5),
                    fillcolor=st_info["bg"],
                )
            )
            fig_radar.update_layout(
                title=dict(text="Normalized Sensor Fingerprint (0–100% Scale)", y=0.97),
                polar=dict(
                    bgcolor="rgba(15,23,42,0.55)",
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.18)"),
                    angularaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
                ),
                height=370,
                margin=dict(l=95, r=95, t=74, b=36),
                paper_bgcolor="rgba(19,28,49,0.75)",
                font=dict(color="#e2e8f0", size=11),
                legend=dict(orientation="h", y=1.11, x=0.5, xanchor="center"),
            )
            st.plotly_chart(fig_radar, width="stretch")

    # ---- Full-Width 5-Model Consensus Strip (No Mid-Word Wrapping!) ----
    if show_consensus and not hard_errors:
        st.markdown("##### 🤝 Live Multi-Model Consensus (All 5 Trained Pipelines on Current Sensor Values)")
        ccols = st.columns(len(named_models))
        X_cons = pd.DataFrame([{f: float(st.session_state[f"inp_{f}"]) for f in FEATURES}])[FEATURES]
        for idx_m, m_name in enumerate(named_models):
            m_pipe = all_models[m_name]
            m_pred = str(m_pipe.predict(X_cons)[0])
            m_prob = float(m_pipe.predict_proba(X_cons)[0].max())
            m_style = STATE_STYLE[m_pred]
            ccols[idx_m].markdown(
                f"""
<div class="consensus-box" style="border-top:3px solid {m_style['color']};">
    <div style="font-size:0.78rem;color:#cbd5e1;font-weight:700;word-break:normal;overflow-wrap:normal;">{m_name}</div>
    <div style="font-size:1.02rem;font-weight:800;color:{m_style['color']};margin-top:4px;white-space:nowrap;">
        {m_style['icon']} {m_pred}
    </div>
    <div style="font-size:0.76rem;color:#94a3b8;margin-top:2px;">{m_prob*100:.2f}% confidence</div>
</div>
""",
                unsafe_allow_html=True,
            )


# ==============================================================================
# VIEW 2: BATCH CSV ANALYZER
# ==============================================================================
elif nav_page == "📂 Batch CSV Analyzer":
    st.markdown("### 📂 Batch Multi-Segment CSV Inference & Validation")
    st.write(
        "Upload a `.csv` file containing road-segment observations across the **13 physical & weather input columns**, "
        "or test instantaneously with held-out Test samples or simulated corrupted data."
    )

    top_b1, top_b2, top_b3 = st.columns(3)
    template_df = pd.DataFrame([TRAIN_MEDIAN])[FEATURES]
    top_b1.download_button(
        "⬇️ Download CSV Template",
        data=template_df.to_csv(index=False),
        file_name="smartroad_input_template.csv",
        mime="text/csv",
        width="stretch",
    )
    run_demo_batch = top_b2.button("🚀 Test 20 Unseen Rows", width="stretch")
    run_corrupt_demo = top_b3.button("🧪 Stress-Test Guardrails", width="stretch")

    uploaded_csv = st.file_uploader("Upload Road-Segment CSV File", type=["csv"])

    batch_df_to_run = None
    source_label = ""

    if run_demo_batch and demo_df is not None:
        batch_df_to_run = demo_df.copy()
        source_label = "20 Held-Out Unseen Test Samples (`data/demo_samples.csv`)"
    elif run_corrupt_demo and demo_df is not None:
        corrupt = demo_df.head(6).copy().astype(object)
        corrupt.loc[1, "avg_speed_kmph"] = -45.0  # physical violation (< 0)
        corrupt.loc[2, "occupancy_pct"] = 145.0   # physical violation (> 100%)
        corrupt.loc[3, "density_veh_per_km"] = "SENSOR_ERR"  # non-numeric text
        batch_df_to_run = corrupt
        source_label = "Validation Stress-Test (6 rows: 3 valid + 1 non-numeric + 2 physical-bound violations)"
    elif uploaded_csv is not None:
        try:
            batch_df_to_run = pd.read_csv(uploaded_csv)
            source_label = f"Uploaded File (`{uploaded_csv.name}`)"
        except Exception as e:
            st.error(f"Could not parse uploaded CSV file: {e}")

    if batch_df_to_run is not None:
        st.info(f"**Active Batch Source:** {source_label}")
        audit = validate_batch_dataframe(batch_df_to_run)

        if not audit["ok"]:
            st.error(f"### ⛔ Batch Validation Error\n{audit['error']}")
        else:
            if audit["skipped_nan"] > 0 or audit["skipped_physical"] > 0:
                st.warning(
                    f"⚠️ **Validation Guardrail Report:** Processed **{audit['valid_rows']:,} / {audit['total_rows']:,}** valid rows. "
                    f"Safely skipped **{audit['skipped_nan']}** non-numeric/missing row(s) and "
                    f"**{audit['skipped_physical']}** physical-bound violation row(s)."
                )
            if audit["extrapolated_rows"] > 0:
                st.warning(
                    f"ℹ️ **{audit['extrapolated_rows']}** valid row(s) contain values outside the training range `[min, max]` (flagged in output)."
                )

            valid_X = audit["valid_X"]
            valid_raw = audit["valid_raw"]

            t0 = time.perf_counter()
            preds = active_pipeline.predict(valid_X)
            probas = active_pipeline.predict_proba(valid_X)
            batch_ms = (time.perf_counter() - t0) * 1000.0

            out_df = valid_raw.copy()
            out_df["predicted_state"] = preds
            out_df["confidence"] = probas.max(axis=1).round(4)
            for idx_c, cls_name in enumerate(active_pipeline.classes_):
                out_df[f"prob_{cls_name}"] = probas[:, idx_c].round(4)

            has_truth = "label" in valid_raw.columns
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(
                f'<div class="kpi-card"><div class="kpi-lbl">Valid Predictions</div>'
                f'<div class="kpi-val">{len(out_df):,}</div>'
                f'<div class="kpi-sub">of {audit["total_rows"]:,} uploaded rows</div></div>',
                unsafe_allow_html=True,
            )
            dom_cls = pd.Series(preds).value_counts().index[0]
            k2.markdown(
                f'<div class="kpi-card" style="border-top-color:{STATE_STYLE[dom_cls]["color"]};">'
                f'<div class="kpi-lbl">Dominant Congestion State</div>'
                f'<div class="kpi-val">{STATE_STYLE[dom_cls]["icon"]} {dom_cls}</div>'
                f'<div class="kpi-sub">Mean conf: {out_df["confidence"].mean()*100:.2f}%</div></div>',
                unsafe_allow_html=True,
            )
            k3.markdown(
                f'<div class="kpi-card"><div class="kpi-lbl">Batch Inference Time</div>'
                f'<div class="kpi-val">{batch_ms:.2f} ms</div>'
                f'<div class="kpi-sub">Model: {active_model_name}</div></div>',
                unsafe_allow_html=True,
            )
            if has_truth:
                acc_b = (out_df["predicted_state"] == out_df["label"]).mean() * 100.0
                k4.markdown(
                    f'<div class="kpi-card" style="border-top-color:#10b981;"><div class="kpi-lbl">Ground-Truth Match</div>'
                    f'<div class="kpi-val">{acc_b:.2f}%</div>'
                    f'<div class="kpi-sub"><code>label</code> column verified</div></div>',
                    unsafe_allow_html=True,
                )
            else:
                k4.markdown(
                    f'<div class="kpi-card"><div class="kpi-lbl">Low-Confidence Rows</div>'
                    f'<div class="kpi-val">{int((out_df["confidence"] < cfg.confidence_warn_threshold).sum())}</div>'
                    f'<div class="kpi-sub">Threshold &lt; {cfg.confidence_warn_threshold*100:.0f}%</div></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            ch1, ch2 = st.columns(2)
            cnt_s = out_df["predicted_state"].value_counts().reindex(CLASS_ORDER, fill_value=0).reset_index()
            cnt_s.columns = ["State", "Count"]
            fig_donut = px.pie(
                cnt_s, names="State", values="Count", hole=0.52,
                color="State", color_discrete_map={c: STATE_STYLE[c]["color"] for c in CLASS_ORDER},
                title="Predicted Congestion Breakdown",
            )
            fig_donut.update_layout(
                paper_bgcolor="rgba(19,28,49,0.75)", font=dict(color="#e2e8f0"), height=340,
                margin=dict(l=20, r=20, t=46, b=20),
            )
            ch1.plotly_chart(fig_donut, width="stretch")

            fig_sc = px.scatter(
                out_df, x="density_veh_per_km", y="avg_speed_kmph",
                color="predicted_state", size="confidence",
                category_orders={"predicted_state": CLASS_ORDER},
                color_discrete_map={c: STATE_STYLE[c]["color"] for c in CLASS_ORDER},
                labels={
                    "density_veh_per_km": "Vehicle Density (veh/km)",
                    "avg_speed_kmph": "Average Speed (km/h)",
                    "predicted_state": "Predicted State",
                },
                title="Traffic Fundamental Map (Speed vs. Density Colored by Prediction)",
            )
            fig_sc.update_layout(
                paper_bgcolor="rgba(19,28,49,0.75)", plot_bgcolor="rgba(15,23,42,0.55)",
                font=dict(color="#e2e8f0"), height=340, margin=dict(l=20, r=20, t=46, b=20),
            )
            ch2.plotly_chart(fig_sc, width="stretch")

            st.dataframe(out_df, width="stretch", height=300)
            st.download_button(
                "⬇️ Download Batch Predictions CSV",
                data=out_df.to_csv(index=False),
                file_name="smartroad_batch_predictions.csv",
                mime="text/csv",
                type="primary",
            )


# ==============================================================================
# VIEW 3: MODEL ARENA & DIAGNOSTICS
# ==============================================================================
elif nav_page == "🏆 Model Arena & Diagnostics":
    st.markdown("### 🏆 Multi-Model Evaluation Arena (5 Syllabus Classifiers)")
    if test_metrics_df is not None:
        st.markdown("#### Independent Test Set Metrics (`N = 29,358` Unseen Observations)")
        st.dataframe(test_metrics_df.style.format(precision=5), width="stretch")

        c_m1, c_m2 = st.columns(2)
        fig_auc = px.bar(
            test_metrics_df, x="Model", y=["Macro F1", "OvR ROC-AUC (Macro)"],
            barmode="group", title="Test Macro-F1 & OvR ROC-AUC Across All 5 Models",
            labels={"value": "Evaluation Score", "variable": "Metric"},
            color_discrete_sequence=["#38bdf8", "#10b981"],
        )
        fig_auc.update_yaxes(range=[0.985, 1.0])
        fig_auc.update_layout(
            paper_bgcolor="rgba(19,28,49,0.75)", plot_bgcolor="rgba(15,23,42,0.5)",
            font=dict(color="#e2e8f0"), height=340,
        )
        c_m1.plotly_chart(fig_auc, width="stretch")

        fig_lat = px.bar(
            test_metrics_df, x="Model", y="Inference (ms / 1k rows)",
            color="Log-Loss", color_continuous_scale="Tealgrn",
            title="Operational Latency (ms per 1,000 Predictions, Log Scale)",
            log_y=True,
        )
        fig_lat.update_yaxes(dtick=1)
        fig_lat.update_layout(
            paper_bgcolor="rgba(19,28,49,0.75)", plot_bgcolor="rgba(15,23,42,0.5)",
            font=dict(color="#e2e8f0"), height=340,
        )
        c_m2.plotly_chart(fig_lat, width="stretch")

    fig_dir = cfg.reports_dir / "figures"
    if fig_dir.exists():
        st.markdown("#### 📊 Diagnostic Figures from Training Pipeline")
        fig_tabs = st.tabs([
            "Confusion Matrices", "ROC & Feature Importance",
            "Decision Tree Rules", "EDA Correlations & Distributions",
        ])
        with fig_tabs[0]:
            if (fig_dir / "07_test_confusion_matrices_all_models.png").exists():
                st.image(str(fig_dir / "07_test_confusion_matrices_all_models.png"), width="stretch")
        with fig_tabs[1]:
            if (fig_dir / "08_roc_curves_and_feature_importance.png").exists():
                st.image(str(fig_dir / "08_roc_curves_and_feature_importance.png"), width="stretch")
        with fig_tabs[2]:
            if (fig_dir / "09_decision_tree_top_rules.png").exists():
                st.image(str(fig_dir / "09_decision_tree_top_rules.png"), width="stretch")
        with fig_tabs[3]:
            ec1, ec2 = st.columns(2)
            if (fig_dir / "01_target_class_distribution.png").exists():
                ec1.image(str(fig_dir / "01_target_class_distribution.png"), width="stretch")
            if (fig_dir / "05_traffic_fundamental_relationships.png").exists():
                ec2.image(str(fig_dir / "05_traffic_fundamental_relationships.png"), width="stretch")
            if (fig_dir / "04_correlation_heatmap_13features.png").exists():
                st.image(str(fig_dir / "04_correlation_heatmap_13features.png"), width="stretch")


# ==============================================================================
# VIEW 4: SYSTEM & .ENV CONFIGURATION INSPECTOR
# ==============================================================================
elif nav_page == "⚙️ System & .env Config":
    st.markdown("### ⚙️ Runtime `.env` Configuration & 13-Feature Schema")
    st.markdown("#### Active `dashboard/.env` Settings")
    env_rows = [
        ("ENV_FILE_PATH", str(cfg.env_file_path)),
        ("APP_TITLE", cfg.app_title),
        ("STREAMLIT_SERVER_ADDRESS", cfg.host),
        ("STREAMLIT_SERVER_PORT", str(cfg.port)),
        ("DEFAULT_MODEL_NAME", cfg.default_model_name),
        ("ALLOW_MODEL_SWITCHING", str(cfg.allow_model_switching)),
        ("CONFIDENCE_WARN_THRESHOLD", str(cfg.confidence_warn_threshold)),
        ("MAX_BATCH_ROWS", f"{cfg.max_batch_rows:,}"),
        ("MODELS_DIR", str(cfg.models_dir)),
        ("SCHEMA_PATH", str(cfg.schema_path)),
    ]
    st.dataframe(pd.DataFrame(env_rows, columns=["Setting", "Active Value"]), width="stretch", hide_index=True)

    st.markdown("#### 13 Active Input Features & Physical Guardrail Schema")
    schema_rows = []
    for f in FEATURES:
        m = FEAT_META[f]
        schema_rows.append({
            "Feature": f,
            "Label": FEATURE_LABELS.get(f, f),
            "Group": m["group"],
            "Unit": m["unit"],
            "Train Min": TRAIN_MIN[f],
            "Train Median": TRAIN_MEDIAN[f],
            "Train Max": TRAIN_MAX[f],
            "Hard Min": m["hard_min"],
            "Hard Max": m["hard_max"],
        })
    st.dataframe(pd.DataFrame(schema_rows), width="stretch", hide_index=True)

    st.markdown("#### 13 Excluded Dataset Columns (Metadata, VANET Wireless KPIs & Composite Ratios)")
    excl_pills = "".join(f'<span class="pill" style="font-family:monospace;">{c}</span>' for c in schema.get("excluded_columns", []))
    st.markdown(f'<div class="pill-row">{excl_pills}</div>', unsafe_allow_html=True)
