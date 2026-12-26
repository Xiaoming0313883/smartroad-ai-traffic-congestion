"""Interactive Top-Down 3-Lane Road & Signalized Intersection Scene.

Driven 100% by the 13 physical input features (independent of model predictions)
so users can visually assess road conditions, pause animation on hover, and
inspect exact sensor values via tooltips.
"""
from __future__ import annotations

import html
import json
import math


def _cardinal_dir(deg: float) -> str:
    norm = deg % 360.0
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return dirs[int(((norm + 22.5) % 360.0) // 45.0)]


def _fmt_range(feat: str, t_min: dict, t_max: dict, unit: str) -> str:
    if feat in t_min and feat in t_max:
        return f"Train range: {t_min[feat]:.2f} – {t_max[feat]:.2f} {unit}".strip()
    return ""


def build_traffic_scene_html(values: dict, train_min: dict, train_max: dict) -> str:
    """Returns a self-contained HTML5/SVG document visualizing all 13 road inputs."""
    speed = float(values.get("avg_speed_kmph", 40.0))
    density = float(values.get("density_veh_per_km", 30.0))
    wait_s = float(values.get("avg_wait_time_s", 20.0))
    occ = float(values.get("occupancy_pct", 40.0))
    flow = float(values.get("flow_veh_per_hr", 1200.0))
    queue = float(values.get("queue_length_veh", 10.0))
    accel = float(values.get("avg_accel_ms2", 0.0))
    heading = float(values.get("heading_deg", 180.0))
    sig = float(values.get("signal_state_num", 2.0))
    inc = float(values.get("incident_num", 0.5))
    temp = float(values.get("temp_c", 26.5))
    vis = float(values.get("visibility_km", 6.0))
    rain = float(values.get("rain_intensity_mmph", 2.0))

    # ---- Visual Scaling Derived Strictly from Raw Inputs ----
    # Queue vehicles (0..15 visual cars across 3 lanes, up to 5 per lane)
    queued_total = int(round(min(max(queue, 0.0) / 72.0, 1.0) * 15))
    if queue >= 2.0 and queued_total == 0:
        queued_total = 1
    max_q_per_lane = math.ceil(queued_total / 3) if queued_total > 0 else 0
    stop_x = 542.0
    q_spacing = 30.0
    queue_start_x = max(210.0, stop_x - max(max_q_per_lane * q_spacing + 8.0, 26.0))

    # Moving vehicles upstream of queue (2..15 cars based on density & occupancy)
    density_norm = min(max((0.6 * (density / 100.0) + 0.4 * (occ / 100.0)), 0.04), 1.0)
    moving_total = max(2, int(round(2 + density_norm * 13)))

    # Animation speed in SVG px/sec (0..80 km/h -> 6..135 px/s)
    px_per_sec = 5.0 + min(max(speed, 0.0), 90.0) * 1.45
    braking = accel < -0.12

    # Signal phase purely from signal_state_num
    if sig < 1.75:
        sig_phase, sig_active = "Green Phase (Proceed)", "green"
    elif sig < 2.75:
        sig_phase, sig_active = "Amber Phase (Caution / Transition)", "amber"
    elif sig < 3.55:
        sig_phase, sig_active = "Red Phase (Signal Hold)", "red"
    else:
        sig_phase, sig_active = "Extended Red (High Cycle Delay)", "red_ext"

    # Incident level purely from incident_num
    if inc < 0.40:
        inc_level, inc_label, inc_color, inc_bg = 0, f"Clear ({inc:.2f})", "#15803d", "#dcfce7"
    elif inc <= 1.25:
        inc_level, inc_label, inc_color, inc_bg = 1, f"Caution ({inc:.2f})", "#b45309", "#fef3c7"
    else:
        inc_level, inc_label, inc_color, inc_bg = 2, f"Incident ({inc:.2f})", "#b91c1c", "#fee2e2"

    # Fog / low-visibility veil opacity (clear >= 8 km, up to 0.42 haze at 0.5 km)
    fog_opacity = round(max(0.0, min(0.42, (7.5 - min(vis, 7.5)) / 7.5 * 0.42)), 3)
    rain_drops = int(round(min(max(rain, 0.0), 15.0) * 4.2))
    card_dir = _cardinal_dir(heading)

    # ---- Structured Tooltip Payloads Covering All 13 Inputs ----
    tips = {
        "flow": {
            "title": "Roadway Traffic & Vehicle Movement (5 Inputs)",
            "rows": [
                ["Average Speed", f"{speed:.2f} km/h", _fmt_range("avg_speed_kmph", train_min, train_max, "km/h")],
                ["Vehicle Density", f"{density:.2f} veh/km", _fmt_range("density_veh_per_km", train_min, train_max, "veh/km")],
                ["Road Occupancy", f"{occ:.2f} %", _fmt_range("occupancy_pct", train_min, train_max, "%")],
                ["Traffic Flow Rate", f"{flow:.1f} veh/hr", _fmt_range("flow_veh_per_hr", train_min, train_max, "veh/hr")],
                ["Mean Acceleration", f"{accel:+.2f} m/s²", _fmt_range("avg_accel_ms2", train_min, train_max, "m/s²")],
            ],
        },
        "queue": {
            "title": "Intersection Queue & Waiting Delay (2 Inputs)",
            "rows": [
                ["Queue Length", f"{queue:.2f} veh", _fmt_range("queue_length_veh", train_min, train_max, "veh")],
                ["Average Wait Time", f"{wait_s:.2f} s", _fmt_range("avg_wait_time_s", train_min, train_max, "s")],
            ],
        },
        "signal": {
            "title": "Intersection Signal Control (1 Input)",
            "rows": [
                ["Traffic Signal Index", f"{sig:.2f}", _fmt_range("signal_state_num", train_min, train_max, "")],
                ["Visual Aspect", sig_phase, "Derived from signal_state_num"],
            ],
        },
        "incident": {
            "title": "Roadside Incident & Disruption Status (1 Input)",
            "rows": [
                ["Incident Severity Index", f"{inc:.2f}", _fmt_range("incident_num", train_min, train_max, "")],
                ["Corridor Condition", inc_label, "Derived from incident_num"],
            ],
        },
        "heading": {
            "title": "Vehicle Travel Direction (1 Input)",
            "rows": [
                ["Vehicle Heading", f"{heading:.2f}° ({card_dir})", _fmt_range("heading_deg", train_min, train_max, "°")],
            ],
        },
        "weather": {
            "title": "Weather & Visibility Conditions (3 Inputs)",
            "rows": [
                ["Ambient Temperature", f"{temp:.2f} °C", _fmt_range("temp_c", train_min, train_max, "°C")],
                ["Road Visibility", f"{vis:.2f} km", _fmt_range("visibility_km", train_min, train_max, "km")],
                ["Rainfall Intensity", f"{rain:.2f} mm/h", _fmt_range("rain_intensity_mmph", train_min, train_max, "mm/h")],
            ],
        },
    }

    lane_ys = [73.0, 107.0, 141.0]
    car_palettes = [
        ("#1e3a8a", "#dbeafe"),  # classic navy
        ("#475569", "#e2e8f0"),  # slate gray
        ("#0f766e", "#ccfbf1"),  # muted teal
        ("#7c2d12", "#ffedd5"),  # warm umber
        ("#374151", "#e5e7eb"),  # charcoal
    ]

    # Build queued vehicle SVG shapes
    queued_svg = []
    for idx in range(queued_total):
        lane_i = idx % 3
        slot_i = idx // 3
        cx = stop_x - 28.0 - slot_i * q_spacing
        cy = lane_ys[lane_i]
        body_c, glass_c = car_palettes[(idx + 2) % len(car_palettes)]
        queued_svg.append(
            f"""
            <g class="hover-target" data-tip="queue" transform="translate({cx:.1f},{cy:.1f})">
              <rect x="0" y="-7.5" width="22" height="15" rx="3.5" fill="{body_c}" stroke="#0f172a" stroke-width="0.8"/>
              <rect x="12" y="-5.5" width="5.5" height="11" rx="1.5" fill="{glass_c}"/>
              <rect x="3" y="-5.5" width="4" height="11" rx="1" fill="{glass_c}" opacity="0.75"/>
              <rect x="-1.2" y="-6.2" width="2.2" height="3.6" rx="0.8" fill="#ef4444"/>
              <rect x="-1.2" y="2.6" width="2.2" height="3.6" rx="0.8" fill="#ef4444"/>
            </g>
            """
        )

    # Initial moving car specifications passed to JS animator
    moving_specs = []
    span_len = max(queue_start_x - 32.0, 120.0)
    for idx in range(moving_total):
        lane_i = idx % 3
        # Avoid lane 0 incident cone zone slightly visually while still smooth
        frac = ((idx / max(moving_total, 1)) + (lane_i * 0.13)) % 1.0
        body_c, glass_c = car_palettes[idx % len(car_palettes)]
        moving_specs.append(
            {
                "x": round(12.0 + frac * span_len, 1),
                "y": lane_ys[lane_i],
                "body": body_c,
                "glass": glass_c,
            }
        )

    # Traffic light bulb colors
    r_fill = "#dc2626" if sig_active in ("red", "red_ext") else "#475569"
    a_fill = "#f59e0b" if sig_active == "amber" else "#475569"
    g_fill = "#16a34a" if sig_active == "green" else "#475569"
    ext_ring = (
        '<circle cx="567" cy="24" r="7" fill="none" stroke="#dc2626" stroke-width="1.4" stroke-dasharray="2,2"/>'
        if sig_active == "red_ext"
        else ""
    )

    # Incident SVG artwork on top shoulder / Lane 1 edge
    if inc_level == 0:
        inc_svg = f"""
        <g class="hover-target" data-tip="incident">
          <rect x="255" y="16" width="112" height="22" rx="4" fill="{inc_bg}" stroke="{inc_color}" stroke-width="1"/>
          <circle cx="267" cy="27" r="4.5" fill="{inc_color}"/>
          <text x="277" y="30.5" font-size="9.5" font-weight="700" fill="{inc_color}">{html.escape(inc_label)}</text>
        </g>
        """
    elif inc_level == 1:
        inc_svg = f"""
        <g class="hover-target" data-tip="incident">
          <rect x="252" y="15" width="118" height="22" rx="4" fill="{inc_bg}" stroke="{inc_color}" stroke-width="1"/>
          <polygon points="265,20 260,31 270,31" fill="#f59e0b" stroke="#78350f" stroke-width="0.8"/>
          <text x="276" y="30" font-size="9.5" font-weight="700" fill="{inc_color}">{html.escape(inc_label)}</text>
          <polygon points="292,50 288,58 296,58" fill="#f97316" stroke="#7c2d12" stroke-width="0.7"/>
          <polygon points="312,50 308,58 316,58" fill="#f97316" stroke="#7c2d12" stroke-width="0.7"/>
        </g>
        """
    else:
        inc_svg = f"""
        <g class="hover-target" data-tip="incident">
          <rect x="248" y="14" width="126" height="23" rx="4" fill="{inc_bg}" stroke="{inc_color}" stroke-width="1.2"/>
          <polygon points="262,19 256,31 268,31" fill="#ef4444" stroke="#7f1d1d" stroke-width="0.9"/>
          <text x="262" y="30" text-anchor="middle" font-size="7.5" font-weight="800" fill="#ffffff">!</text>
          <text x="274" y="29.5" font-size="9.5" font-weight="700" fill="{inc_color}">{html.escape(inc_label)}</text>
          <rect x="282" y="59" width="48" height="18" rx="3" fill="rgba(239,68,68,0.22)" stroke="#dc2626" stroke-width="1" stroke-dasharray="3,2"/>
          <polygon points="289,63 285,72 293,72" fill="#f97316" stroke="#7c2d12" stroke-width="0.7"/>
          <polygon points="306,63 302,72 310,72" fill="#f97316" stroke="#7c2d12" stroke-width="0.7"/>
          <polygon points="323,63 319,72 327,72" fill="#f97316" stroke="#7c2d12" stroke-width="0.7"/>
        </g>
        """

    # Speed vector arrow indicator width (6..26 px)
    arrow_len = round(6.0 + min(max(speed, 0.0), 80.0) / 80.0 * 18.0, 1)

    tips_json = json.dumps(tips)
    cars_json = json.dumps(moving_specs)

    return f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: transparent; color: #0f172a; }}
  .scene-card {{
    position: relative;
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    overflow: hidden;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
  }}
  .top-strip {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 5px 10px;
    background: #f1f5f9;
    border-bottom: 1px solid #e2e8f0;
    font-size: 10.8px;
    color: #334155;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .strip-group {{
    display: inline-flex;
    align-items: center;
    gap: 10px;
    cursor: pointer;
    padding: 2px 7px;
    border-radius: 5px;
    border: 1px solid transparent;
    transition: background 0.15s, border-color 0.15s;
  }}
  .strip-group:hover {{
    background: #ffffff;
    border-color: #94a3b8;
  }}
  .status-pill {{
    font-size: 10.5px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    background: #e0f2fe;
    color: #0369a1;
    border: 1px solid #bae6fd;
  }}
  .status-pill.paused {{
    background: #fef3c7;
    color: #92400e;
    border-color: #fde68a;
  }}
  svg {{
    display: block;
    width: 100%;
    height: 215px;
    background: #eef2f6;
    user-select: none;
  }}
  .hover-target {{
    cursor: pointer;
  }}
  .hover-target:hover {{
    filter: brightness(1.07);
  }}
  .bottom-note {{
    display: flex;
    justify-content: space-between;
    padding: 5px 12px;
    background: #f8fafc;
    border-top: 1px solid #e2e8f0;
    font-size: 10.8px;
    color: #64748b;
  }}
  .tooltip-box {{
    position: absolute;
    display: none;
    z-index: 50;
    min-width: 205px;
    max-width: min(285px, calc(100% - 16px));
    background: rgba(255, 255, 255, 0.98);
    border: 1px solid #94a3b8;
    border-top: 3px solid #1e3a8a;
    border-radius: 6px;
    padding: 7px 9px;
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.16);
    pointer-events: none;
    font-size: 10.5px;
  }}
  .tt-title {{
    font-weight: 700;
    color: #1e3a8a;
    margin-bottom: 5px;
    padding-bottom: 4px;
    border-bottom: 1px solid #e2e8f0;
    font-size: 11.5px;
  }}
  .tt-row {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    margin: 3px 0;
  }}
  .tt-lbl {{ color: #334155; font-weight: 600; }}
  .tt-val {{ color: #0f172a; font-weight: 700; font-family: Consolas, monospace; }}
  .tt-sub {{ color: #64748b; font-size: 9.8px; margin-bottom: 3px; }}
</style>
</head>
<body>
<div class="scene-card" id="sceneCard">
  <div class="top-strip">
    <div class="strip-group hover-target" data-tip="weather">
      <span><strong>Weather:</strong> {temp:.1f} °C</span>
      <span>•</span>
      <span><strong>Rain:</strong> {rain:.2f} mm/h</span>
      <span>•</span>
      <span><strong>Visibility:</strong> {vis:.2f} km</span>
    </div>
    <div style="display:flex;align-items:center;gap:8px;">
      <div class="strip-group hover-target" data-tip="flow">
        <span><strong>Speed:</strong> {speed:.1f} km/h</span>
        <span>•</span>
        <span><strong>Flow:</strong> {flow:.0f} veh/hr</span>
      </div>
      <span class="status-pill" id="motionBadge">LIVE</span>
    </div>
  </div>

  <svg id="roadSvg" viewBox="0 0 680 196" preserveAspectRatio="xMidYMid meet">
    <!-- Top & Bottom Landscaped Shoulders -->
    <rect x="0" y="0" width="680" height="54" fill="#e7edf3"/>
    <rect x="0" y="160" width="680" height="36" fill="#e7edf3"/>

    <!-- Compass / Heading Indicator (Top-Left) -->
    <g class="hover-target" data-tip="heading" transform="translate(14, 7)">
      <rect x="0" y="0" width="138" height="38" rx="5" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
      <circle cx="21" cy="19" r="13" fill="#f8fafc" stroke="#94a3b8" stroke-width="1"/>
      <text x="21" y="10.5" text-anchor="middle" font-size="6.5" font-weight="700" fill="#64748b">N</text>
      <g transform="rotate({heading:.1f}, 21, 19)">
        <polygon points="21,8 18.5,19 23.5,19" fill="#dc2626"/>
        <polygon points="21,30 18.5,19 23.5,19" fill="#1e3a8a"/>
      </g>
      <text x="41" y="17" font-size="9" font-weight="700" fill="#475569">HEADING</text>
      <text x="41" y="29" font-size="10.5" font-weight="700" fill="#0f172a">{heading:.1f}° ({card_dir})</text>
    </g>

    <!-- Incident / Corridor Status Sign -->
    {inc_svg}

    <!-- Main 3-Lane Asphalt Carriageway & Cross-Street Intersection -->
    <rect class="hover-target" data-tip="flow" x="0" y="54" width="680" height="106" fill="#334155"/>
    <rect class="hover-target" data-tip="signal" x="582" y="0" width="76" height="196" fill="#334155"/>

    <!-- Curb Edges -->
    <line x1="0" y1="56" x2="582" y2="56" stroke="#e2e8f0" stroke-width="2"/>
    <line x1="0" y1="158" x2="582" y2="158" stroke="#e2e8f0" stroke-width="2"/>

    <!-- 3-Lane Dashed Dividers -->
    <line x1="0" y1="90" x2="542" y2="90" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="12,10"/>
    <line x1="0" y1="124" x2="542" y2="124" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="12,10"/>

    <!-- Stop Bar & Pedestrian Crosswalk -->
    <line x1="544" y1="56" x2="544" y2="158" stroke="#f8fafc" stroke-width="4"/>
    <g fill="#e2e8f0" opacity="0.82">
      <rect x="554" y="61" width="18" height="7" rx="1"/>
      <rect x="554" y="75" width="18" height="7" rx="1"/>
      <rect x="554" y="89" width="18" height="7" rx="1"/>
      <rect x="554" y="103" width="18" height="7" rx="1"/>
      <rect x="554" y="117" width="18" height="7" rx="1"/>
      <rect x="554" y="131" width="18" height="7" rx="1"/>
      <rect x="554" y="145" width="18" height="7" rx="1"/>
    </g>

    <!-- Queue Detection Zone (Upstream of Stop Line) -->
    <rect class="hover-target" data-tip="queue"
          x="{queue_start_x:.1f}" y="58" width="{max(stop_x - queue_start_x, 22.0):.1f}" height="98"
          fill="rgba(245, 158, 11, 0.14)" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="4,3" rx="3"/>

    <!-- Moving Vehicles Layer (Animated by JS) -->
    <g id="movingCarsLayer"></g>

    <!-- Queued Stationary Vehicles Layer -->
    <g id="queuedCarsLayer">
      {''.join(queued_svg)}
    </g>

    <!-- Queue & Wait Callout Pill (Bottom Shoulder) -->
    <g class="hover-target" data-tip="queue" transform="translate(388, 165)">
      <rect x="0" y="0" width="166" height="23" rx="4" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
      <text x="8" y="15" font-size="9.6" font-weight="700" fill="#1e293b">
        Queue: {queue:.1f} veh  •  Wait: {wait_s:.1f} s
      </text>
    </g>

    <!-- Density & Occupancy Callout Pill (Bottom-Left Shoulder) -->
    <g class="hover-target" data-tip="flow" transform="translate(14, 165)">
      <rect x="0" y="0" width="218" height="23" rx="4" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
      <text x="8" y="15" font-size="9.6" font-weight="700" fill="#1e293b">
        Density: {density:.1f} veh/km  •  Occ: {occ:.1f}%
      </text>
    </g>

    <!-- Traffic Signal Gantry & 3-Aspect Head -->
    <g class="hover-target" data-tip="signal">
      <rect x="556" y="7" width="110" height="42" rx="5" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
      <rect x="560" y="11" width="14" height="34" rx="4" fill="#1e293b"/>
      <circle cx="567" cy="17.5" r="3.8" fill="{r_fill}"/>
      <circle cx="567" cy="28.0" r="3.8" fill="{a_fill}"/>
      <circle cx="567" cy="38.5" r="3.8" fill="{g_fill}"/>
      {ext_ring}
      <text x="580" y="24" font-size="9" font-weight="700" fill="#475569">SIGNAL INDEX</text>
      <text x="580" y="37" font-size="11" font-weight="800" fill="#0f172a">{sig:.2f}</text>
    </g>

    <!-- Atmospheric Fog / Visibility Veil (Non-blocking) -->
    <rect x="0" y="54" width="680" height="106" fill="#e2e8f0" opacity="{fog_opacity}" pointer-events="none"/>

    <!-- Rain Streaks Layer (Non-blocking) -->
    <g id="rainLayer" pointer-events="none"></g>
  </svg>

  <div class="bottom-note">
    <span>Visualized directly from the 13 sensor inputs (independent of model prediction)</span>
    <span>Hover any vehicle, queue, signal, or badge to inspect values</span>
  </div>

  <div class="tooltip-box" id="tooltipBox"></div>
</div>

<script>
(function() {{
  const TIPS = {tips_json};
  const CARS = {cars_json};
  const PX_PER_SEC = {px_per_sec:.2f};
  const MIN_X = -26.0;
  const MAX_X = {max(queue_start_x - 24.0, 70.0):.1f};
  const BRAKING = {"true" if braking else "false"};
  const ARROW_LEN = {arrow_len};
  const RAIN_COUNT = {rain_drops};

  const card = document.getElementById("sceneCard");
  const badge = document.getElementById("motionBadge");
  const carsLayer = document.getElementById("movingCarsLayer");
  const rainLayer = document.getElementById("rainLayer");
  const tt = document.getElementById("tooltipBox");
  const NS = "http://www.w3.org/2000/svg";

  // Create moving car SVG nodes
  const carNodes = CARS.map((c) => {{
    const g = document.createElementNS(NS, "g");
    g.setAttribute("class", "hover-target");
    g.setAttribute("data-tip", "flow");
    const tailColor = BRAKING ? "#ef4444" : "#94a3b8";
    g.innerHTML = `
      <line x1="23" y1="0" x2="${{23 + ARROW_LEN}}" y2="0" stroke="#93c5fd" stroke-width="1.5" stroke-linecap="round" opacity="0.85"/>
      <rect x="0" y="-7.5" width="22" height="15" rx="3.5" fill="${{c.body}}" stroke="#0f172a" stroke-width="0.8"/>
      <rect x="12" y="-5.5" width="5.5" height="11" rx="1.5" fill="${{c.glass}}"/>
      <rect x="3" y="-5.5" width="4" height="11" rx="1" fill="${{c.glass}}" opacity="0.75"/>
      <rect x="-1.2" y="-6.2" width="2.1" height="3.5" rx="0.7" fill="${{tailColor}}"/>
      <rect x="-1.2" y="2.7" width="2.1" height="3.5" rx="0.7" fill="${{tailColor}}"/>
    `;
    g.setAttribute("transform", `translate(${{c.x}}, ${{c.y}})`);
    carsLayer.appendChild(g);
    return {{ el: g, x: c.x, y: c.y }};
  }});

  // Create rain drop SVG lines
  const drops = [];
  for (let i = 0; i < RAIN_COUNT; i++) {{
    const ln = document.createElementNS(NS, "line");
    const rx = Math.random() * 680;
    const ry = Math.random() * 196;
    ln.setAttribute("stroke", "#38bdf8");
    ln.setAttribute("stroke-width", "1.1");
    ln.setAttribute("opacity", "0.55");
    rainLayer.appendChild(ln);
    drops.push({{ el: ln, x: rx, y: ry }});
  }}

  function renderDrops() {{
    for (const d of drops) {{
      d.el.setAttribute("x1", d.x.toFixed(1));
      d.el.setAttribute("y1", d.y.toFixed(1));
      d.el.setAttribute("x2", (d.x - 4).toFixed(1));
      d.el.setAttribute("y2", (d.y + 11).toFixed(1));
    }}
  }}
  renderDrops();

  let paused = false;
  let lastTs = null;

  function step(ts) {{
    if (lastTs === null) lastTs = ts;
    const dt = Math.min((ts - lastTs) / 1000.0, 0.08);
    lastTs = ts;

    if (!paused) {{
      const span = Math.max(MAX_X - MIN_X, 60.0);
      for (const c of carNodes) {{
        c.x += PX_PER_SEC * dt;
        if (c.x > MAX_X) c.x = MIN_X + ((c.x - MAX_X) % span);
        c.el.setAttribute("transform", `translate(${{c.x.toFixed(1)}}, ${{c.y}})`);
      }}
      for (const d of drops) {{
        d.y += 165 * dt;
        d.x -= 45 * dt;
        if (d.y > 196) {{ d.y = -10; d.x = Math.random() * 690; }}
      }}
      if (drops.length > 0) renderDrops();
    }}
    requestAnimationFrame(step);
  }}
  requestAnimationFrame(step);

  // Pause on hover & rich boundary-clamped tooltip
  card.addEventListener("mouseenter", () => {{
    paused = true;
    badge.textContent = "PAUSED • INSPECTING";
    badge.classList.add("paused");
  }});
  card.addEventListener("mouseleave", () => {{
    paused = false;
    badge.textContent = "LIVE";
    badge.classList.remove("paused");
    tt.style.display = "none";
  }});

  function showTip(key, evt) {{
    const data = TIPS[key];
    if (!data) {{ tt.style.display = "none"; return; }}
    let htmlStr = `<div class="tt-title">${{data.title}}</div>`;
    for (const r of data.rows) {{
      htmlStr += `<div class="tt-row"><span class="tt-lbl">${{r[0]}}</span><span class="tt-val">${{r[1]}}</span></div>`;
      if (r[2]) htmlStr += `<div class="tt-sub">${{r[2]}}</div>`;
    }}
    tt.innerHTML = htmlStr;
    tt.style.display = "block";

    const rect = card.getBoundingClientRect();
    const ttW = tt.offsetWidth || 260;
    const ttH = tt.offsetHeight || 130;
    let left = evt.clientX - rect.left + 14;
    let top = evt.clientY - rect.top + 14;
    if (left + ttW > rect.width - 8) left = Math.max(8, evt.clientX - rect.left - ttW - 12);
    if (top + ttH > rect.height - 8) top = Math.max(8, evt.clientY - rect.top - ttH - 12);
    tt.style.left = left + "px";
    tt.style.top = top + "px";
  }}

  card.addEventListener("mousemove", (evt) => {{
    const target = evt.target.closest("[data-tip]");
    if (target) {{
      showTip(target.getAttribute("data-tip"), evt);
    }} else {{
      tt.style.display = "none";
    }}
  }});
}})();
</script>
</body>
</html>
"""
