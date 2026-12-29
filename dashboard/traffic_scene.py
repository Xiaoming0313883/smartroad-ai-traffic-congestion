"""Interactive Top-Down 3-Lane Road & VANET RSU Wireless Scene.

Driven 100% by the 6 physical input features from ML_VANET_Traffic_Project.ipynb:
- 3 Road Traffic inputs: avg_speed_kmph, density_veh_per_km, avg_wait_time_s
- 3 VANET Wireless inputs: channel_busy_ratio_pct, avg_comm_delay_ms, packet_loss_pct
Independent of model output so users visually inspect traffic + V2X conditions,
pause animation on hover, and read exact sensor values via tooltips.
"""
from __future__ import annotations

import json
import math


def _fmt_range(feat: str, t_min: dict, t_max: dict, unit: str) -> str:
    if feat in t_min and feat in t_max:
        return f"Train range: {t_min[feat]:.2f} – {t_max[feat]:.2f} {unit}".strip()
    return ""


def build_traffic_scene_html(values: dict, train_min: dict, train_max: dict) -> str:
    """Returns a self-contained HTML5/SVG scene visualizing the 6 Road + VANET inputs."""
    speed = float(values.get("avg_speed_kmph", 40.0))
    density = float(values.get("density_veh_per_km", 30.0))
    wait_s = float(values.get("avg_wait_time_s", 20.0))
    cbr = float(values.get("channel_busy_ratio_pct", 30.0))
    delay_ms = float(values.get("avg_comm_delay_ms", 50.0))
    pkt_loss = float(values.get("packet_loss_pct", 5.0))

    # ---- Visual Scaling Derived Strictly from the 6 Raw Inputs ----
    # Queued vehicles behind stop line derived from avg_wait_time_s (0..138s -> 0..15 cars)
    wait_norm = min(max(wait_s / 125.0, 0.0), 1.0)
    queued_total = int(round(wait_norm * 15))
    if wait_s >= 12.0 and queued_total == 0:
        queued_total = 1
    max_q_per_lane = math.ceil(queued_total / 3) if queued_total > 0 else 0
    stop_x = 542.0
    q_spacing = 30.0
    queue_start_x = max(210.0, stop_x - max(max_q_per_lane * q_spacing + 8.0, 26.0))

    # Moving vehicles upstream of queue derived from density_veh_per_km (1..101 -> 2..15 cars)
    dens_norm = min(max(density / 100.0, 0.03), 1.0)
    moving_total = max(2, int(round(2 + dens_norm * 13)))

    # Animation travel speed scaled from avg_speed_kmph (0..80 km/h -> 5..135 px/s)
    px_per_sec = 5.0 + min(max(speed, 0.0), 90.0) * 1.45
    slow_braking = speed < 22.0 or wait_s > 45.0
    arrow_len = round(5.0 + min(max(speed, 0.0), 80.0) / 80.0 * 18.0, 1)

    # Intersection stop-bar visual cue from wait_s & speed
    if wait_s < 12.0:
        sig_r, sig_a, sig_g = "#475569", "#475569", "#16a34a"
    elif wait_s < 35.0:
        sig_r, sig_a, sig_g = "#475569", "#f59e0b", "#475569"
    else:
        sig_r, sig_a, sig_g = "#dc2626", "#475569", "#475569"

    # VANET Channel Load visual color & radio wave density from cbr, delay_ms, pkt_loss
    if cbr < 25.0:
        net_col, net_bg, net_status = "#15803d", "#dcfce7", "Low Load"
    elif cbr < 55.0:
        net_col, net_bg, net_status = "#b45309", "#fef3c7", "Moderate Load"
    elif cbr < 78.0:
        net_col, net_bg, net_status = "#c2410c", "#ffedd5", "High Load"
    else:
        net_col, net_bg, net_status = "#b91c1c", "#fee2e2", "Saturated"

    cbr_bar_w = round(min(max(cbr, 0.0), 100.0) / 100.0 * 124.0, 1)
    # Number of visual dropped-packet 'X' markers (0..6) based on packet_loss_pct
    drop_marks = min(6, int(round(max(pkt_loss - 1.5, 0.0) / 5.0)))
    # Wave pulse period in seconds (slower pulse = higher comm delay)
    pulse_speed = max(0.35, 1.8 - min(delay_ms, 220.0) / 160.0)

    tips = {
        "traffic": {
            "title": "Road Traffic Sensors (3 Inputs)",
            "rows": [
                ["Average Speed", f"{speed:.2f} km/h", _fmt_range("avg_speed_kmph", train_min, train_max, "km/h")],
                ["Vehicle Density", f"{density:.2f} veh/km", _fmt_range("density_veh_per_km", train_min, train_max, "veh/km")],
                ["Average Wait Time", f"{wait_s:.2f} s", _fmt_range("avg_wait_time_s", train_min, train_max, "s")],
            ],
        },
        "queue": {
            "title": "Intersection Delay & Queue Zone",
            "rows": [
                ["Average Wait Time", f"{wait_s:.2f} s", _fmt_range("avg_wait_time_s", train_min, train_max, "s")],
                ["Average Speed", f"{speed:.2f} km/h", _fmt_range("avg_speed_kmph", train_min, train_max, "km/h")],
                ["Vehicle Density", f"{density:.2f} veh/km", _fmt_range("density_veh_per_km", train_min, train_max, "veh/km")],
            ],
        },
        "vanet": {
            "title": "VANET Wireless Network — RSU (3 Inputs)",
            "rows": [
                ["Wireless Channel Busy", f"{cbr:.2f} %", _fmt_range("channel_busy_ratio_pct", train_min, train_max, "%")],
                ["Message Delay", f"{delay_ms:.2f} ms", _fmt_range("avg_comm_delay_ms", train_min, train_max, "ms")],
                ["Lost Messages", f"{pkt_loss:.2f} %", _fmt_range("packet_loss_pct", train_min, train_max, "%")],
            ],
        },
    }

    lane_ys = [78.0, 112.0, 146.0]
    car_palettes = [
        ("#1e3a8a", "#dbeafe"),
        ("#475569", "#e2e8f0"),
        ("#0f766e", "#ccfbf1"),
        ("#7c2d12", "#ffedd5"),
        ("#374151", "#e5e7eb"),
    ]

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

    moving_specs = []
    span_len = max(queue_start_x - 32.0, 120.0)
    for idx in range(moving_total):
        lane_i = idx % 3
        frac = ((idx / max(moving_total, 1)) + (lane_i * 0.13)) % 1.0
        body_c, glass_c = car_palettes[idx % len(car_palettes)]
        moving_specs.append(
            {"x": round(12.0 + frac * span_len, 1), "y": lane_ys[lane_i], "body": body_c, "glass": glass_c}
        )

    # Dropped packet visual 'X' badges placed symmetrically around the centered wave rings (cx=340, cy=111)
    drop_positions = [
        (296, 86),
        (384, 86),
        (296, 136),
        (384, 136),
        (340, 74),
        (340, 148),
    ]
    drop_svg = []
    for dx, dy in drop_positions[:drop_marks]:
        drop_svg.append(
            f"""
            <g class="hover-target" data-tip="vanet" transform="translate({dx},{dy})">
              <circle cx="0" cy="0" r="6.5" fill="#fee2e2" stroke="#dc2626" stroke-width="1"/>
              <line x1="-2.8" y1="-2.8" x2="2.8" y2="2.8" stroke="#b91c1c" stroke-width="1.5"/>
              <line x1="2.8" y1="-2.8" x2="-2.8" y2="2.8" stroke="#b91c1c" stroke-width="1.5"/>
            </g>
            """
        )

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
    font-size: 10.6px;
    color: #334155;
    gap: 6px;
    flex-wrap: wrap;
  }}
  .strip-group {{
    display: inline-flex;
    align-items: center;
    gap: 8px;
    cursor: pointer;
    padding: 2px 6px;
    border-radius: 5px;
    border: 1px solid transparent;
    transition: background 0.15s, border-color 0.15s;
  }}
  .strip-group:hover {{
    background: #ffffff;
    border-color: #94a3b8;
  }}
  .status-pill {{
    font-size: 10px;
    font-weight: 700;
    padding: 2px 7px;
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
    height: auto;
    aspect-ratio: 680 / 202;
    background: #eef2f6;
    user-select: none;
  }}
  .hover-target {{ cursor: pointer; }}
  .hover-target:hover {{ filter: brightness(1.06); }}
  .bottom-note {{
    display: flex;
    justify-content: space-between;
    padding: 5px 10px;
    background: #f8fafc;
    border-top: 1px solid #e2e8f0;
    font-size: 10.3px;
    color: #64748b;
    gap: 8px;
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
    font-size: 11px;
  }}
  .tt-row {{
    display: flex;
    justify-content: space-between;
    gap: 10px;
    margin: 3px 0;
  }}
  .tt-lbl {{ color: #334155; font-weight: 600; }}
  .tt-val {{ color: #0f172a; font-weight: 700; font-family: Consolas, monospace; }}
  .tt-sub {{ color: #64748b; font-size: 9.6px; margin-bottom: 3px; }}
</style>
</head>
<body>
<div class="scene-card" id="sceneCard">
  <div class="top-strip">
    <div class="strip-group hover-target" data-tip="traffic">
      <span><strong>Speed:</strong> {speed:.1f} km/h</span>
      <span>•</span>
      <span><strong>Density:</strong> {density:.1f} veh/km</span>
      <span>•</span>
      <span><strong>Wait:</strong> {wait_s:.1f} s</span>
    </div>
    <div style="display:flex;align-items:center;gap:6px;">
      <div class="strip-group hover-target" data-tip="vanet">
        <span><strong>CBR:</strong> {cbr:.1f}%</span>
        <span>•</span>
        <span><strong>Delay:</strong> {delay_ms:.1f} ms</span>
        <span>•</span>
        <span><strong>Loss:</strong> {pkt_loss:.1f}%</span>
      </div>
      <span class="status-pill" id="motionBadge">LIVE</span>
    </div>
  </div>

  <svg id="roadSvg" viewBox="0 0 680 202" preserveAspectRatio="xMidYMid meet">
    <!-- Top & Bottom Shoulders -->
    <rect x="0" y="0" width="680" height="58" fill="#e7edf3"/>
    <rect x="0" y="164" width="680" height="38" fill="#e7edf3"/>

    <!-- VANET RSU Tower & Channel Load Panel (Top Shoulder) -->
    <g class="hover-target" data-tip="vanet">
      <!-- RSU Mast & Antenna -->
      <rect x="16" y="8" width="234" height="43" rx="5" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
      <line x1="34" y1="43" x2="34" y2="21" stroke="#1e3a8a" stroke-width="2.5"/>
      <circle cx="34" cy="19" r="3.5" fill="{net_col}"/>
      <path d="M 27 21 A 8 8 0 0 1 41 21" fill="none" stroke="{net_col}" stroke-width="1.3"/>
      <path d="M 23 17 A 13 13 0 0 1 45 17" fill="none" stroke="{net_col}" stroke-width="1.1" opacity="0.7"/>
      <text x="52" y="21" font-size="8.8" font-weight="700" fill="#1e3a8a">VANET RSU WIRELESS CHANNEL</text>
      <rect x="52" y="26" width="124" height="8" rx="3" fill="#e2e8f0"/>
      <rect x="52" y="26" width="{cbr_bar_w}" height="8" rx="3" fill="{net_col}"/>
      <text x="182" y="33.5" font-size="9.5" font-weight="800" fill="{net_col}">{cbr:.1f}%</text>
      <text x="52" y="45" font-size="8.5" font-weight="600" fill="#475569">Delay: {delay_ms:.1f} ms  •  Loss: {pkt_loss:.1f}% ({net_status})</text>
    </g>

    <!-- Corridor Status Badge (Centered Horizontally at x=340) -->
    <g class="hover-target" data-tip="vanet" transform="translate(268, 14)">
      <rect x="0" y="0" width="144" height="30" rx="5" fill="{net_bg}" stroke="{net_col}" stroke-width="1"/>
      <circle cx="14" cy="15" r="4.5" fill="{net_col}"/>
      <text x="25" y="13.5" font-size="8.3" font-weight="700" fill="{net_col}">V2X RADIO LINK</text>
      <text x="25" y="24.5" font-size="9.3" font-weight="800" fill="{net_col}">{net_status} ({drop_marks} drops)</text>
    </g>

    <!-- Main 3-Lane Asphalt Carriageway & Cross-Street Intersection -->
    <rect class="hover-target" data-tip="traffic" x="0" y="58" width="680" height="106" fill="#334155"/>
    <rect class="hover-target" data-tip="queue" x="582" y="0" width="76" height="202" fill="#334155"/>

    <!-- Curb Edges -->
    <line x1="0" y1="60" x2="582" y2="60" stroke="#e2e8f0" stroke-width="2"/>
    <line x1="0" y1="162" x2="582" y2="162" stroke="#e2e8f0" stroke-width="2"/>

    <!-- 3-Lane Dashed Dividers -->
    <line x1="0" y1="94" x2="542" y2="94" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="12,10"/>
    <line x1="0" y1="128" x2="542" y2="128" stroke="#cbd5e1" stroke-width="1.3" stroke-dasharray="12,10"/>

    <!-- Animated V2X Wireless Broadcast Arcs Over Roadway (Non-blocking) -->
    <g id="vanetWaveLayer" pointer-events="none"></g>

    <!-- Stop Bar & Pedestrian Crosswalk -->
    <line x1="544" y1="60" x2="544" y2="162" stroke="#f8fafc" stroke-width="4"/>
    <g fill="#e2e8f0" opacity="0.82">
      <rect x="554" y="65" width="18" height="7" rx="1"/>
      <rect x="554" y="79" width="18" height="7" rx="1"/>
      <rect x="554" y="93" width="18" height="7" rx="1"/>
      <rect x="554" y="107" width="18" height="7" rx="1"/>
      <rect x="554" y="121" width="18" height="7" rx="1"/>
      <rect x="554" y="135" width="18" height="7" rx="1"/>
      <rect x="554" y="149" width="18" height="7" rx="1"/>
    </g>

    <!-- Queue Detection Zone -->
    <rect class="hover-target" data-tip="queue"
          x="{queue_start_x:.1f}" y="62" width="{max(stop_x - queue_start_x, 22.0):.1f}" height="98"
          fill="rgba(245, 158, 11, 0.14)" stroke="#f59e0b" stroke-width="1.2" stroke-dasharray="4,3" rx="3"/>

    <!-- Moving Vehicles Layer -->
    <g id="movingCarsLayer"></g>

    <!-- Queued Stationary Vehicles Layer -->
    <g id="queuedCarsLayer">
      {''.join(queued_svg)}
    </g>

    <!-- Dropped Packet Visual Indicators -->
    <g id="packetDropsLayer">
      {''.join(drop_svg)}
    </g>

    <!-- Intersection Stop-Line Wait Indicator (Top-Right Shoulder) -->
    <g class="hover-target" data-tip="queue">
      <rect x="556" y="8" width="110" height="43" rx="5" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
      <rect x="560" y="12" width="14" height="35" rx="4" fill="#1e293b"/>
      <circle cx="567" cy="18.5" r="3.8" fill="{sig_r}"/>
      <circle cx="567" cy="29.0" r="3.8" fill="{sig_a}"/>
      <circle cx="567" cy="39.5" r="3.8" fill="{sig_g}"/>
      <text x="580" y="25" font-size="8.6" font-weight="700" fill="#475569">WAIT DELAY</text>
      <text x="580" y="39" font-size="11" font-weight="800" fill="#0f172a">{wait_s:.1f} s</text>
    </g>

    <!-- Bottom Shoulder Callouts -->
    <g class="hover-target" data-tip="traffic" transform="translate(16, 170)">
      <rect x="0" y="0" width="234" height="23" rx="4" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
      <text x="8" y="15" font-size="9.5" font-weight="700" fill="#1e293b">
        Speed: {speed:.1f} km/h  •  Density: {density:.1f} veh/km
      </text>
    </g>

    <g class="hover-target" data-tip="vanet" transform="translate(362, 170)">
      <rect x="0" y="0" width="194" height="23" rx="4" fill="#ffffff" stroke="#cbd5e1" stroke-width="1"/>
      <text x="8" y="15" font-size="9.5" font-weight="700" fill="#1e293b">
        RSU Delay: {delay_ms:.1f} ms  •  Loss: {pkt_loss:.1f}%
      </text>
    </g>
  </svg>

  <div class="bottom-note">
    <span>Visualized purely from the 6 Road + VANET sensor inputs</span>
    <span>Hover road, queue, or RSU wireless zone to inspect values</span>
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
  const BRAKING = {"true" if slow_braking else "false"};
  const ARROW_LEN = {arrow_len};
  const NET_COLOR = "{net_col}";
  const PULSE_SPEED = {pulse_speed:.2f};

  const card = document.getElementById("sceneCard");
  const badge = document.getElementById("motionBadge");
  const carsLayer = document.getElementById("movingCarsLayer");
  const waveLayer = document.getElementById("vanetWaveLayer");
  const tt = document.getElementById("tooltipBox");
  const NS = "http://www.w3.org/2000/svg";

  const carNodes = CARS.map((c) => {{
    const g = document.createElementNS(NS, "g");
    g.setAttribute("class", "hover-target");
    g.setAttribute("data-tip", "traffic");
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

  // Animated concentric V2X wireless wave rings centered symmetrically in the scene & roadway
  const waves = [0.0, 0.33, 0.66].map((phase) => {{
    const circ = document.createElementNS(NS, "circle");
    circ.setAttribute("cx", "340");
    circ.setAttribute("cy", "111");
    circ.setAttribute("fill", "none");
    circ.setAttribute("stroke", NET_COLOR);
    circ.setAttribute("stroke-width", "1.4");
    waveLayer.appendChild(circ);
    return {{ el: circ, p: phase }};
  }});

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
      for (const w of waves) {{
        w.p = (w.p + dt * PULSE_SPEED * 0.45) % 1.0;
        const r = 14 + w.p * 86;
        const op = (1.0 - w.p) * 0.42;
        w.el.setAttribute("r", r.toFixed(1));
        w.el.setAttribute("opacity", op.toFixed(3));
      }}
    }}
    requestAnimationFrame(step);
  }}
  requestAnimationFrame(step);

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
    const ttW = tt.offsetWidth || 230;
    const ttH = tt.offsetHeight || 110;
    let left = evt.clientX - rect.left + 12;
    let top = evt.clientY - rect.top + 12;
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
