import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from config import AppSettings, load_settings
from traffic_scene import build_traffic_scene_html

cfg: AppSettings = load_settings()

st.set_page_config(
    page_title=cfg.app_title,
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# CLASSIC LIGHT VISUAL THEME & SEMANTIC CONSTANTS
# ==============================================================================
CLASS_ORDER = ["Free-flow", "Moderate", "Heavy", "Gridlock"]

STATE_STYLE = {
    "Free-flow": {
        "color": "#15803d",
        "chart": "#16a34a",
        "fill": "rgba(22, 163, 74, 0.16)",
        "bg": "#f0fdf4",
        "border": "#86efac",
        "icon": "🟢",
        "headline": "Free-Flow Traffic Condition",
        "action": "Road is clear. Maintain standard signal timing — no action needed.",
    },
    "Moderate": {
        "color": "#b45309",
        "chart": "#d97706",
        "fill": "rgba(217, 119, 6, 0.16)",
        "bg": "#fffbeb",
        "border": "#fcd34d",
        "icon": "🟡",
        "headline": "Moderate Traffic Volume",
        "action": "Traffic is building up. Keep monitoring corridor volume and signal queues.",
    },
    "Heavy": {
        "color": "#c2410c",
        "chart": "#ea580c",
        "fill": "rgba(234, 88, 12, 0.16)",
        "bg": "#fff7ed",
        "border": "#fdba74",
        "icon": "🟠",
        "headline": "Heavy Traffic Congestion",
        "action": "Expect delays. Consider another route and prioritize green-wave timing.",
    },
    "Gridlock": {
        "color": "#b91c1c",
        "chart": "#dc2626",
        "fill": "rgba(220, 38, 38, 0.16)",
        "bg": "#fef2f2",
        "border": "#fca5a5",
        "icon": "🔴",
        "headline": "Severe Gridlock Saturation",
        "action": "Traffic is almost stopped. Avoid this road and trigger upstream rerouting alerts.",
    },
}

FEATURE_LABELS = {
    "avg_speed_kmph": "Average Speed",
    "density_veh_per_km": "Vehicles per km",
    "avg_wait_time_s": "Average Waiting Time",
    "channel_busy_ratio_pct": "Wireless Channel Busy",
    "avg_comm_delay_ms": "Message Delay",
    "packet_loss_pct": "Lost Messages",
}

FEATURE_EXPLANATIONS = {
    "avg_speed_kmph": (
        "Average travel speed of vehicles moving along the road segment.",
        "High speed (~65–75 km/h) indicates Free-flow; very low speed (< 15 km/h) indicates Gridlock.",
    ),
    "density_veh_per_km": (
        "Number of vehicles occupying each kilometer of the road at the same moment.",
        "Low density (~10 veh/km) means open lanes; high density (~90 veh/km) means bumper-to-bumper crowding.",
    ),
    "avg_wait_time_s": (
        "Average waiting time (in seconds) per vehicle at signals or slow-moving queues.",
        "Short waits (~5 s) reflect smooth flow; waits above 100 s indicate severe Gridlock backup.",
    ),
    "channel_busy_ratio_pct": (
        "Percentage of time the VANET V2X wireless radio channel is sensed busy with vehicle beacons.",
        "Rises directly with vehicle crowding — from ~10% in Free-flow up to ~90% in Gridlock.",
    ),
    "avg_comm_delay_ms": (
        "Average end-to-end communication latency (in milliseconds) for VANET messages between vehicles.",
        "Low delay (~20 ms) when traffic is light; jumps past 180–200 ms as the radio channel saturates.",
    ),
    "packet_loss_pct": (
        "Percentage of VANET wireless safety/beacon messages dropped due to radio collisions.",
        "Near 0.5% in Free-flow, rising to ~15% in Heavy traffic and ~30% during Gridlock.",
    ),
}

st.markdown(
    """
<style>
    .stApp {
        background-color: #f8fafc;
    }
    .block-container {
        padding-top: 2.8rem;
        padding-bottom: 2.2rem;
        max-width: 1420px;
    }
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    /* Classic Card Styling for Input '?' Hover Explanation Tooltips */
    [data-testid="stTooltipContent"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        border: 1px solid #94a3b8 !important;
        border-top: 3px solid #1e3a8a !important;
        border-radius: 8px !important;
        padding: 10px 13px !important;
        box-shadow: 0 10px 24px rgba(15, 23, 42, 0.14) !important;
        max-width: 320px !important;
        font-size: 0.82rem !important;
        line-height: 1.45 !important;
    }
    [data-testid="stTooltipContent"] p {
        color: #1e293b !important;
        margin-bottom: 5px !important;
    }
    [data-testid="stTooltipContent"] strong {
        color: #1e3a8a !important;
    }
    [data-testid="stTooltipContent"] code {
        background-color: #f1f5f9 !important;
        color: #0f172a !important;
        padding: 1px 4px !important;
        border-radius: 4px !important;
    }
    [data-testid="stTooltipHoverTarget"] svg {
        color: #1e3a8a !important;
        opacity: 0.85;
    }
    [data-testid="stTooltipHoverTarget"]:hover svg {
        opacity: 1.0;
    }
    .classic-header {
        background: #ffffff;
        border: 1px solid #cbd5e1;
        border-top: 4px solid #1e3a8a;
        border-radius: 8px;
        padding: 18px 22px;
        margin-bottom: 16px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .header-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #0f172a;
        margin: 0 0 4px 0;
        line-height: 1.25;
    }
    .header-sub {
        font-size: 0.92rem;
        color: #475569;
        margin: 0 0 12px 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 7px;
    }
    .pill {
        background: #f1f5f9;
        border: 1px solid #cbd5e1;
        border-radius: 6px;
        padding: 3px 10px;
        font-size: 0.76rem;
        font-weight: 600;
        color: #334155;
    }
    .pill-primary {
        background: #eff6ff;
        border-color: #bfdbfe;
        color: #1e3a8a;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #ffffff;
        border: 1px solid #cbd5e1 !important;
        border-radius: 8px !important;
        padding: 4px 6px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .section-header {
        font-size: 0.84rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        color: #1e3a8a;
        border-bottom: 1px solid #e2e8f0;
        padding-bottom: 6px;
        margin-bottom: 10px;
    }
    .pred-card {
        border-radius: 8px;
        padding: 16px 18px;
        margin-bottom: 12px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }
    .pred-meta {
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        text-transform: uppercase;
        color: #475569;
    }
    .pred-title {
        font-size: 1.75rem;
        font-weight: 800;
        margin: 4px 0 2px 0;
        line-height: 1.2;
    }
    .pred-advice {
        font-size: 0.88rem;
        color: #1e293b;
        margin-top: 8px;
        padding-top: 8px;
        border-top: 1px solid rgba(15, 23, 42, 0.1);
    }
    .model-badge-box {
        background: #f8fafc;
        border: 1px solid #cbd5e1;
        border-left: 3.5px solid #1e3a8a;
        border-radius: 6px;
        padding: 10px 12px;
        font-size: 0.82rem;
        color: #1e293b;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ==============================================================================
# SINGLE-MODEL & LIVE CSV DATA LOADERS
# ==============================================================================
@st.cache_resource
def load_single_model_and_schema(model_path_str: str, schema_path_str: str):
    model_p = Path(model_path_str)
    schema_p = Path(schema_path_str)
    if not model_p.exists():
        raise FileNotFoundError(f"Saved model bundle not found at {model_p}")

    bundle = joblib.load(model_p)
    if not (isinstance(bundle, dict) and "model" in bundle):
        raise ValueError("Expected `model.joblib` dictionary saved by ML_VANET_Traffic_Project.ipynb.")

    model = bundle["model"]
    model_name = bundle.get("name", "Random Forest")
    features = bundle["features"]
    t_min = bundle["min"]
    t_max = bundle["max"]
    t_med = bundle.get("median")
    schema = json.loads(schema_p.read_text(encoding="utf-8")) if schema_p.exists() else {}
    if t_med is None:
        t_med = schema.get("train_median", {f: round((t_min[f] + t_max[f]) / 2.0, 2) for f in features})
    return model, model_name, features, t_min, t_med, t_max, schema


def _read_csv_live(path: Path, index_col=None):
    """Reads CSV directly from disk (no hardcoded fallback values)."""
    return pd.read_csv(path, index_col=index_col) if path.exists() else None


def load_notebook_csvs(demo_path: Path, reports_dir: Path) -> dict:
    return {
        "demo": _read_csv_live(demo_path),
        "test_results": _read_csv_live(reports_dir / "test_results.csv"),
        "val_comparison": _read_csv_live(reports_dir / "validation_comparison.csv"),
        "broken_sensor": _read_csv_live(reports_dir / "broken_sensor_results.csv", index_col=0),
        "ablation": _read_csv_live(reports_dir / "ablation_results.csv"),
        "train_means": _read_csv_live(reports_dir / "train_class_means.csv"),
        "error_means": _read_csv_live(reports_dir / "error_analysis_means.csv"),
        "error_summary": _read_csv_live(reports_dir / "error_summary.csv"),
    }


try:
    best_model, model_name, FEATURES, TRAIN_MIN, TRAIN_MEDIAN, TRAIN_MAX, schema = load_single_model_and_schema(
        str(cfg.model_path), str(cfg.schema_path)
    )
    nb_data = load_notebook_csvs(cfg.demo_samples_path, cfg.reports_dir)
except Exception as exc:
    st.error(f"Failed to load model or report CSV files: {exc}")
    st.stop()

demo_df = nb_data["demo"]
FEAT_META: dict = schema.get(
    "feature_metadata",
    {
        "avg_speed_kmph": {"group": "Road Traffic", "unit": "km/h", "hard_min": 0.0, "hard_max": 160.0},
        "density_veh_per_km": {"group": "Road Traffic", "unit": "veh/km", "hard_min": 0.0, "hard_max": 250.0},
        "avg_wait_time_s": {"group": "Road Traffic", "unit": "s", "hard_min": 0.0, "hard_max": 600.0},
        "channel_busy_ratio_pct": {"group": "VANET Network", "unit": "%", "hard_min": 0.0, "hard_max": 100.0},
        "avg_comm_delay_ms": {"group": "VANET Network", "unit": "ms", "hard_min": 0.0, "hard_max": 1000.0},
        "packet_loss_pct": {"group": "VANET Network", "unit": "%", "hard_min": 0.0, "hard_max": 100.0},
    },
)
best_params = schema.get("best_params", {})

# Extract live metrics strictly from CSV files (no hardcoded numbers)
test_f1_val = None
if nb_data["test_results"] is not None and "Model" in nb_data["test_results"].columns:
    row_m = nb_data["test_results"].loc[nb_data["test_results"]["Model"] == model_name]
    if not row_m.empty and "F1" in row_m.columns:
        test_f1_val = float(row_m["F1"].iloc[0])

broken_f1_val = None
if nb_data["val_comparison"] is not None and "Model" in nb_data["val_comparison"].columns:
    row_v = nb_data["val_comparison"].loc[nb_data["val_comparison"]["Model"] == model_name]
    if not row_v.empty and "Broken sensor F1 (average)" in row_v.columns:
        broken_f1_val = float(row_v["Broken sensor F1 (average)"].iloc[0])

err_meta = {}
if nb_data["error_summary"] is not None and {"metric", "value"}.issubset(nb_data["error_summary"].columns):
    err_meta = dict(zip(nb_data["error_summary"]["metric"], nb_data["error_summary"]["value"]))


# ==============================================================================
# VALIDATION HELPERS
# ==============================================================================
def validate_single_input(values: dict) -> tuple[list[str], list[str]]:
    errors, warnings_list = [], []
    for f in FEATURES:
        v = values.get(f)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            errors.append(f"Please fill in **{FEATURE_LABELS.get(f, f)} (`{f}`)**.")
            continue
        meta = FEAT_META.get(f, {})
        unit = meta.get("unit", "")
        h_min, h_max = meta.get("hard_min", 0.0), meta.get("hard_max", 1e9)
        if v < h_min:
            errors.append(f"**{FEATURE_LABELS.get(f, f)} (`{f}`)** cannot be negative (`{v}`).")
        elif unit == "%" and v > 100.0:
            errors.append(f"**{FEATURE_LABELS.get(f, f)} (`{f}`)** cannot exceed `100%` (`{v}%`).")
        elif v > h_max:
            errors.append(f"**{FEATURE_LABELS.get(f, f)} (`{f}`)** = `{v}` exceeds valid bound `{h_max} {unit}`.")
        elif v < TRAIN_MIN[f] or v > TRAIN_MAX[f]:
            warnings_list.append(
                f"**{FEATURE_LABELS.get(f, f)} (`{f}`)** = `{v:.2f}` is outside observed training range `[{TRAIN_MIN[f]:.2f}, {TRAIN_MAX[f]:.2f}] {unit}`."
            )
    return errors, warnings_list


# ==============================================================================
# SESSION STATE INITIALIZATION
# ==============================================================================
if "sensor_vals" not in st.session_state or set(st.session_state.sensor_vals.keys()) != set(FEATURES):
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
        val = round(float(row_dict[f]), 2)
        st.session_state.sensor_vals[f] = val
        st.session_state[f"inp_{f}"] = val
    st.session_state.preset_truth = truth_label
    st.session_state.preset_tag = tag


def on_manual_widget_change(feat_name: str):
    st.session_state.sensor_vals[feat_name] = float(st.session_state[f"inp_{feat_name}"])
    st.session_state.preset_truth = None
    st.session_state.preset_tag = "Custom Manual Input"


# ==============================================================================
# SIDEBAR NAVIGATION (USING NATIVE STREAMLIT << / >> TOGGLE)
# ==============================================================================
with st.sidebar:
    st.markdown("### 🚦 VANET Traffic System")
    st.caption("SAIA 2113 • Machine Learning Project")

    nav_page = st.radio(
        "Section",
        [
            "Single-Segment Simulator",
            "Notebook Results & Figures",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("#### Production Model")
    param_summary = ", ".join(f"{k}={v}" for k, v in best_params.items())
    metrics_lines = []
    if test_f1_val is not None:
        metrics_lines.append(f"<strong>Test Macro-F1:</strong> {test_f1_val*100:.2f}%")
    if broken_f1_val is not None:
        metrics_lines.append(f"<strong>Broken-Sensor F1:</strong> {broken_f1_val*100:.2f}%")
    metrics_html = "<br>".join(metrics_lines)

    st.markdown(
        "".join([
            '<div class="model-badge-box">',
            f'<div style="font-weight:800;color:#1e3a8a;font-size:0.92rem;">🌲 {model_name}</div>',
            f'<div style="font-size:0.76rem;color:#475569;margin-top:3px;">{param_summary}</div>' if param_summary else "",
            f'<div style="font-size:0.78rem;margin-top:6px;">{metrics_html}</div>' if metrics_html else "",
            "</div>",
        ]),
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("#### Configuration")
    st.markdown(
        f"""
- **Model File:** `{cfg.model_path.name}`
- **Server:** `{cfg.host}:{cfg.port}`
- **Confidence Alert:** `< {cfg.confidence_warn_threshold*100:.0f}%`
- **Inputs:** `{len(FEATURES)} sensors (3 Road + 3 VANET)`
"""
    )


# ==============================================================================
# CLASSIC ACADEMIC HEADER (NO NOTEBOOK KICKER LINE)
# ==============================================================================
pills = [
    f'<span class="pill pill-primary">Production Model: {model_name}</span>',
    f'<span class="pill">{len(FEATURES)} Sensors (3 Road + 3 VANET)</span>',
]
if test_f1_val is not None:
    test_n_txt = f" (N = {int(err_meta['test_rows']):,})" if "test_rows" in err_meta else ""
    pills.append(f'<span class="pill">Test Macro-F1: {test_f1_val*100:.2f}%{test_n_txt}</span>')
if broken_f1_val is not None:
    pills.append(f'<span class="pill">Broken-Sensor Avg F1: {broken_f1_val*100:.2f}%</span>')
pills.append(f'<span class="pill">Port: {cfg.port}</span>')

st.markdown(
    "".join([
        '<div class="classic-header">',
        f'<div class="header-title">{cfg.app_title}</div>',
        f'<div class="header-sub">{cfg.app_subtitle}</div>',
        f'<div class="pill-row">{"".join(pills)}</div>',
        "</div>",
    ]),
    unsafe_allow_html=True,
)


# ==============================================================================
# VIEW 1: SINGLE-SEGMENT SIMULATOR
# ==============================================================================
if nav_page == "Single-Segment Simulator":
    st.markdown("##### Unseen Held-Out Test Scenarios (`data/demo_samples.csv`)")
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
        if pcols[4].button("Random Row", width="stretch"):
            pick = demo_df.sample(1).iloc[0]
            apply_preset_row(pick.to_dict(), str(pick["label"]), f"Random Unseen Test Row ({pick['label']})")
            st.rerun()
    if pcols[5].button("Reset Medians", width="stretch"):
        apply_preset_row(TRAIN_MEDIAN, None, "Training Median Baseline")
        st.rerun()

    st.caption(f"Active Input Source: **{st.session_state.preset_tag}**")

    left_col, right_col = st.columns([1.0, 1.15], gap="large")

    # ---- LEFT: 6 CLEAN INPUTS (3 ROAD TRAFFIC + 3 VANET WIRELESS) ----
    with left_col:
        groups = [
            ("1. Road Traffic Sensors (3 Inputs)", [
                "avg_speed_kmph", "density_veh_per_km", "avg_wait_time_s",
            ]),
            ("2. VANET Wireless Network Sensors (3 Inputs)", [
                "channel_busy_ratio_pct", "avg_comm_delay_ms", "packet_loss_pct",
            ]),
        ]

        for grp_title, grp_feats in groups:
            with st.container(border=True):
                st.markdown(f'<div class="section-header">{grp_title}</div>', unsafe_allow_html=True)
                for f in grp_feats:
                    meta = FEAT_META[f]
                    unit = meta["unit"]
                    t_min, t_max = TRAIN_MIN[f], TRAIN_MAX[f]
                    step_val = 0.5 if (t_max - t_min) < 60 else 1.0
                    meaning_txt, impact_txt = FEATURE_EXPLANATIONS[f]
                    help_card = (
                        f"**{FEATURE_LABELS[f]}** (`{f}`)\n\n"
                        f"{meaning_txt}\n\n"
                        f"- **Impact:** {impact_txt}\n"
                        f"- **Observed range:** `{t_min:.2f} – {t_max:.2f} {unit}`\n"
                        f"- **Valid bounds:** `{meta['hard_min']} – {meta['hard_max']} {unit}`"
                    )
                    st.number_input(
                        label=f"{FEATURE_LABELS[f]} ({unit})",
                        value=float(st.session_state[f"inp_{f}"]),
                        step=float(step_val),
                        format="%.2f",
                        key=f"inp_{f}",
                        on_change=on_manual_widget_change,
                        args=(f,),
                        help=help_card,
                    )

        if nb_data["train_means"] is not None:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-header">Training Class Averages (from train_class_means.csv)</div>',
                    unsafe_allow_html=True,
                )
                ref_df = nb_data["train_means"].copy()
                ref_df.columns = ["State", "Speed", "Density", "Wait (s)", "CBR (%)", "Delay (ms)", "Loss (%)"]
                st.dataframe(ref_df, width="stretch", hide_index=True)

    # ---- RIGHT: [1] VIRTUAL ROAD & VANET SCENE -> [2] PREDICTION -> [3] CHARTS ----
    with right_col:
        current_vals = {f: float(st.session_state[f"inp_{f}"]) for f in FEATURES}
        hard_errors, extrap_warnings = validate_single_input(current_vals)

        with st.container(border=True):
            st.markdown(
                '<div class="section-header">Virtual Road &amp; VANET Condition Preview (Based on 6 Inputs — Hover to Inspect)</div>',
                unsafe_allow_html=True,
            )
            scene_html = build_traffic_scene_html(current_vals, TRAIN_MIN, TRAIN_MAX)
            components.html(scene_html, height=305, scrolling=False)

        if hard_errors:
            st.error("### Input Validation Blocked Model Inference\n" + "\n".join(f"- {e}" for e in hard_errors))
        else:
            X_single = pd.DataFrame([current_vals])[FEATURES]
            t0 = time.perf_counter()
            pred_class = str(best_model.predict(X_single)[0])
            raw_proba = best_model.predict_proba(X_single)[0]
            latency_ms = (time.perf_counter() - t0) * 1000.0

            proba_map = {str(cls): float(p) for cls, p in zip(best_model.classes_, raw_proba)}
            ordered_probs = [proba_map.get(c, 0.0) for c in CLASS_ORDER]
            top_conf = proba_map[pred_class]
            st_info = STATE_STYLE[pred_class]

            truth_html = ""
            if st.session_state.preset_truth is not None:
                matched = st.session_state.preset_truth == pred_class
                b_col = "#15803d" if matched else "#b91c1c"
                b_bg = "#dcfce7" if matched else "#fee2e2"
                b_txt = "✓ Matches Held-Out Test Label" if matched else f"✗ Held-Out Test Label: {st.session_state.preset_truth}"
                truth_html = (
                    f'<div style="margin-top:6px;"><span style="display:inline-block;white-space:nowrap;'
                    f'background:{b_bg};border:1px solid {b_col};color:{b_col};'
                    f'padding:2px 10px;border-radius:999px;font-size:0.74rem;font-weight:700;">'
                    f"{b_txt}</span></div>"
                )

            pred_card_html = "".join([
                f'<div class="pred-card" style="background:{st_info["bg"]};border:1px solid {st_info["border"]};border-left:5px solid {st_info["chart"]};">',
                f'<div class="pred-meta">Model Prediction • {model_name} • {latency_ms:.2f} ms</div>',
                f'<div class="pred-title" style="color:{st_info["color"]};">'
                f'{st_info["icon"]} {pred_class} &nbsp;'
                f'<span style="font-size:1.05rem;font-weight:600;color:#334155;">({top_conf*100:.2f}% confidence)</span></div>',
                f'<div style="font-size:0.85rem;font-weight:700;color:#334155;">{st_info["headline"]}</div>',
                truth_html,
                f'<div class="pred-advice"><strong>Recommended Action:</strong> {st_info["action"]}</div>',
                "</div>",
            ])
            st.markdown(pred_card_html, unsafe_allow_html=True)

            if top_conf < cfg.confidence_warn_threshold:
                st.warning(
                    f"**Low Confidence ({top_conf*100:.1f}% < {cfg.confidence_warn_threshold*100:.0f}%):** "
                    "The model is uncertain — the road and VANET readings may conflict or sit near a class boundary."
                )

            if extrap_warnings:
                with st.expander(f"Note: {len(extrap_warnings)} Input(s) Outside Observed Training Range", expanded=True):
                    for w in extrap_warnings:
                        st.markdown(f"- {w}")

            # ---- Probability Distribution Bar Chart ----
            with st.container(border=True):
                fig_prob = go.Figure(
                    go.Bar(
                        x=[p * 100 for p in ordered_probs],
                        y=CLASS_ORDER,
                        orientation="h",
                        marker=dict(
                            color=[STATE_STYLE[c]["chart"] for c in CLASS_ORDER],
                            line=dict(color="#0f172a", width=0.6),
                        ),
                        text=[f"{p*100:.2f}%" for p in ordered_probs],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_prob.update_layout(
                    title=dict(text="Class Probability Distribution — predict_proba()", font=dict(size=13.5, color="#0f172a")),
                    xaxis=dict(
                        title=dict(text="Predicted Probability (%)", font=dict(color="#334155")),
                        range=[0, 115],
                        gridcolor="#e2e8f0",
                        tickfont=dict(color="#334155"),
                    ),
                    yaxis=dict(autorange="reversed", tickfont=dict(color="#0f172a")),
                    height=225,
                    margin=dict(l=10, r=38, t=38, b=24),
                    paper_bgcolor="#ffffff",
                    plot_bgcolor="#ffffff",
                    font=dict(color="#0f172a", size=12),
                )
                st.plotly_chart(fig_prob, width="stretch")

            # ---- Normalized 6-Sensor Fingerprint Radar Chart ----
            with st.container(border=True):
                radar_labels = [FEATURE_LABELS[f] for f in FEATURES]

                def norm_0_100(f_name: str, val: float) -> float:
                    span = max(TRAIN_MAX[f_name] - TRAIN_MIN[f_name], 1e-6)
                    return float(np.clip((val - TRAIN_MIN[f_name]) / span * 100.0, 0.0, 100.0))

                user_r = [norm_0_100(f, current_vals[f]) for f in FEATURES]
                fig_radar = go.Figure()
                if nb_data["train_means"] is not None:
                    tm = nb_data["train_means"].set_index("label")
                    if pred_class in tm.index:
                        ref_r = [norm_0_100(f, float(tm.loc[pred_class, f])) for f in FEATURES]
                        fig_radar.add_trace(
                            go.Scatterpolar(
                                r=ref_r + [ref_r[0]],
                                theta=radar_labels + [radar_labels[0]],
                                fill="toself",
                                name=f"Typical {pred_class} Mean",
                                line=dict(color="#64748b", dash="dot", width=1.8),
                                fillcolor="rgba(100, 116, 139, 0.10)",
                            )
                        )

                fig_radar.add_trace(
                    go.Scatterpolar(
                        r=user_r + [user_r[0]],
                        theta=radar_labels + [radar_labels[0]],
                        fill="toself",
                        name="Current 6-Sensor Input",
                        line=dict(color=st_info["chart"], width=2.4),
                        fillcolor=st_info["fill"],
                    )
                )
                fig_radar.update_layout(
                    title=dict(text="Normalized 6-Sensor Profile (0–100% of Training Scale)", y=0.97, font=dict(size=13.5, color="#0f172a")),
                    polar=dict(
                        bgcolor="#f8fafc",
                        radialaxis=dict(visible=True, range=[0, 100], gridcolor="#cbd5e1", tickfont=dict(color="#475569")),
                        angularaxis=dict(gridcolor="#cbd5e1", tickfont=dict(color="#0f172a")),
                    ),
                    height=330,
                    margin=dict(l=95, r=95, t=72, b=28),
                    paper_bgcolor="#ffffff",
                    font=dict(color="#0f172a", size=11),
                    legend=dict(orientation="h", y=1.12, x=0.5, xanchor="center", font=dict(color="#334155")),
                )
                st.plotly_chart(fig_radar, width="stretch")


# ==============================================================================
# VIEW 2: NOTEBOOK RESULTS & FIGURES (100% LOADED LIVE FROM CSV FILES)
# ==============================================================================
elif nav_page == "Notebook Results & Figures":
    st.markdown("### Model Evaluation Results & Diagnostic Figures")

    # Build selection explanation dynamically from validation_comparison.csv & test_results.csv
    val_df = nb_data["val_comparison"]
    test_df = nb_data["test_results"]
    if val_df is not None and test_df is not None and "Model" in val_df.columns:
        best_val_row = val_df.loc[val_df["Model"] == model_name]
        best_test_row = test_df.loc[test_df["Model"] == model_name]
        other_rows = val_df.loc[val_df["Model"] != model_name]
        if not best_val_row.empty and not best_test_row.empty:
            norm_f1 = float(best_val_row["Normal F1"].iloc[0])
            brk_avg = float(best_val_row["Broken sensor F1 (average)"].iloc[0])
            brk_worst = float(best_val_row["Broken sensor F1 (worst)"].iloc[0])
            tst_f1 = float(best_test_row["F1"].iloc[0])
            others_txt = ", ".join(
                f"{r['Model']} (avg **{r['Broken sensor F1 (average)']:.4f}**, worst **{r['Broken sensor F1 (worst)']:.4f}**)"
                for _, r in other_rows.iterrows()
            )
            st.info(
                f"**Why `{model_name}` Was Selected (Computed Live from CSVs):** "
                f"Candidate models achieved **{norm_f1:.4f}** Normal Validation Macro-F1 and **{tst_f1:.4f}** Test Macro-F1. "
                f"Under the Broken Sensor Test, **{model_name}** achieved **{brk_avg:.4f}** average / **{brk_worst:.4f}** worst-case Macro-F1, "
                f"outperforming {others_txt}."
            )

    if val_df is not None:
        st.markdown("#### Validation & Broken-Sensor Comparison (`reports/validation_comparison.csv`)")
        st.dataframe(val_df.style.format(precision=4), width="stretch", hide_index=True)
    else:
        st.warning("`reports/validation_comparison.csv` not found.")

    if test_df is not None:
        test_n_hdr = f" — N = {int(err_meta['test_rows']):,}" if "test_rows" in err_meta else ""
        st.markdown(f"#### Final Independent Test Set Metrics (`reports/test_results.csv`{test_n_hdr})")
        st.dataframe(test_df.style.format(precision=4), width="stretch", hide_index=True)
    else:
        st.warning("`reports/test_results.csv` not found.")

    if nb_data["broken_sensor"] is not None:
        with st.container(border=True):
            bs_reset = nb_data["broken_sensor"].reset_index().rename(columns={"index": "Broken Sensor"})
            bs_melt = bs_reset.melt(id_vars="Broken Sensor", var_name="Model", value_name="Macro F1")
            fig_bs = px.bar(
                bs_melt, y="Broken Sensor", x="Macro F1", color="Model",
                barmode="group", orientation="h",
                title="Broken Sensor Robustness Test (from reports/broken_sensor_results.csv)",
                color_discrete_map={
                    "Logistic Regression": "#2563eb",
                    "Decision Tree": "#ea580c",
                    "Random Forest": "#16a34a",
                },
            )
            fig_bs.update_xaxes(range=[0, 1.06], gridcolor="#e2e8f0")
            fig_bs.update_yaxes(autorange="reversed")
            fig_bs.update_layout(
                paper_bgcolor="#ffffff", plot_bgcolor="#f8fafc",
                font=dict(color="#0f172a"), height=350,
                legend=dict(orientation="h", y=-0.18, x=0.5, xanchor="center"),
            )
            st.plotly_chart(fig_bs, width="stretch")

    c_ab, c_err = st.columns([0.9, 1.3])
    with c_ab:
        if nb_data["ablation"] is not None:
            with st.container(border=True):
                st.markdown('<div class="section-header">Input Set Ablation (ablation_results.csv)</div>', unsafe_allow_html=True)
                st.dataframe(nb_data["ablation"], width="stretch", hide_index=True)
                ab_df = nb_data["ablation"]
                if {"Input Set", "CV Macro F1"}.issubset(ab_df.columns):
                    r6 = ab_df.loc[ab_df["Input Set"].str.contains("6", na=False), "CV Macro F1"]
                    r24 = ab_df.loc[ab_df["Input Set"].str.contains("24", na=False), "CV Macro F1"]
                    if not r6.empty and not r24.empty:
                        st.caption(
                            f"Our 6 sensors score **{float(r6.iloc[0]):.4f}** CV Macro-F1 vs **{float(r24.iloc[0]):.4f}** "
                            "using all 24 features — keeping the interface fast with no loss in accuracy."
                        )
    with c_err:
        if nb_data["error_means"] is not None:
            with st.container(border=True):
                if "wrong_rows" in err_meta and "error_rate_pct" in err_meta:
                    err_hdr = f"Error Analysis ({int(err_meta['wrong_rows'])} Wrong Rows = {float(err_meta['error_rate_pct']):.2f}%)"
                else:
                    err_hdr = "Error Analysis (error_analysis_means.csv)"
                st.markdown(f'<div class="section-header">{err_hdr}</div>', unsafe_allow_html=True)
                st.dataframe(nb_data["error_means"], width="stretch", hide_index=True)
                st.caption(
                    "Average readings of misclassified rows closely match their predicted class averages in `train_class_means.csv`, "
                    "indicating noisy labels in the synthetic dataset."
                )

    fig_dir = cfg.reports_dir / "figures"
    if fig_dir.exists():
        st.markdown("#### Notebook Diagnostic Figures (`reports/figures/`)")
        fig_tabs = st.tabs([
            "Random Forest Confusion Matrix",
            "Broken Sensor Test",
            "Class Distribution",
            "6-Feature Boxplots",
            "Decision Tree Rules",
        ])
        with fig_tabs[0]:
            if (fig_dir / "fig5_confusion_matrix.png").exists():
                c_img, _ = st.columns([1.1, 0.9])
                c_img.image(str(fig_dir / "fig5_confusion_matrix.png"), width="stretch")
        with fig_tabs[1]:
            if (fig_dir / "fig4_broken_sensor.png").exists():
                st.image(str(fig_dir / "fig4_broken_sensor.png"), width="stretch")
        with fig_tabs[2]:
            if (fig_dir / "fig1_classes.png").exists():
                st.image(str(fig_dir / "fig1_classes.png"), width="stretch")
        with fig_tabs[3]:
            if (fig_dir / "fig2_boxplots.png").exists():
                st.image(str(fig_dir / "fig2_boxplots.png"), width="stretch")
        with fig_tabs[4]:
            if (fig_dir / "fig3_tree.png").exists():
                st.image(str(fig_dir / "fig3_tree.png"), width="stretch")
