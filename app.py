"""NazarDoori AI (नज़र दूरी) - Streamlit app.

Safer speeds on rural roads and highways (India).
Runs locally. No paid API keys.
"""

from __future__ import annotations

import hashlib
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd
import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from nazardoori import config
from nazardoori.demo_data import DEMO_SPOTS
from nazardoori.detection import (
    annotate_frame,
    find_first_reliable_detection,
    load_model,
    probe_video,
)
from nazardoori.distance import interpolate_distance, prepare_markers
from nazardoori.fixes import suggest_fixes
from nazardoori.kinematics import assess, max_safe_speed_whole
from nazardoori.mapview import build_map
from nazardoori.report import SPOT_COLUMNS, build_report_pdf, spots_to_csv

st.set_page_config(page_title="NazarDoori AI", page_icon="🚦", layout="wide")


@st.cache_resource(show_spinner=False)
def cached_model(model_name: str):
    return load_model(model_name)


def verdict_card(assessment: dict) -> None:
    color = assessment["color"]
    st.markdown(
        f"""
        <div style="background:{color};color:#ffffff;padding:0.9rem 1.1rem;border-radius:0.6rem;margin-top:0.4rem;">
          <div style="font-size:1.15rem;font-weight:700;">{assessment['label']}</div>
          <div style="font-size:0.92rem;margin-top:0.25rem;">{assessment['detail']}</div>
          <div style="font-size:0.8rem;margin-top:0.5rem;opacity:0.92;">{config.DISCLAIMER}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------- Sidebar --------------------------------------
with st.sidebar:
    st.header("Settings")
    conf = st.slider(
        "Detection confidence threshold",
        min_value=0.05,
        max_value=0.90,
        value=float(config.CONF_THRESHOLD),
        step=0.05,
        help="A target counts in a frame only when YOLO confidence is at or above this value.",
    )
    n_frames = st.number_input(
        "Consecutive frames for a reliable detection",
        min_value=2,
        max_value=30,
        value=int(config.RELIABLE_FRAMES),
        step=1,
        help="First reliable detection = target found in this many frames in a row.",
    )
    st.divider()
    st.warning(config.SAFETY_NOTE)
    st.caption(config.DISCLAIMER)
    st.caption(f"Model: {config.MODEL_NAME} (COCO-pretrained, {config.TARGET_ORDER})")
    with st.expander("Known failures and limits"):
        for item in config.KNOWN_FAILURES:
            st.markdown(f"- {item}")
    with st.expander("Amber threshold"):
        st.write(
            f"Amber when the margin is under {round(config.AMBER_MARGIN * 100)}% "
            f"(`AMBER_MARGIN` in `nazardoori/config.py`). This is our own screening threshold, not a legal rule."
        )

# ----------------------------- Header ---------------------------------------
st.title("NazarDoori AI (नज़र दूरी)")
st.caption(f"{config.TAGLINE} · {config.DISCLAIMER}")
st.warning(config.SAFETY_NOTE)

tab_analyse, tab_map, tab_report = st.tabs(["1 · Analyse video", "2 · Map, log and CSV", "3 · One-page report"])

# Shared state for the report tab (always defined before use).
det = None
result_ready = False
assessment = None
fixes = []
detection_distance = None
target = config.TARGET_ORDER[0]
road_speed = 50
loc_name = ""
latitude = 20.5937
longitude = 78.9629
lighting_widget = config.LIGHTING_OPTIONS[0]
notes = ""

# ----------------------------- Tab 1: Analyse -------------------------------
with tab_analyse:
    uploaded = st.file_uploader(
        "Step 1 — Upload a video of your approach to the target",
        type=["mp4", "mov", "avi", "mkv", "m4v"],
        help="Film only in closed, traffic-free areas. The video stays on this computer and is not saved in the project.",
    )
    video_path = None
    file_key = ""
    if uploaded is not None:
        data = uploaded.getvalue()
        file_key = hashlib.sha1(data).hexdigest()[:12]
        suffix = Path(uploaded.name).suffix.lower() or ".mp4"
        upload_dir = Path(tempfile.gettempdir()) / "nazardoori_uploads"
        upload_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = upload_dir / f"{file_key}{suffix}"
        if not tmp_path.exists() or tmp_path.stat().st_size != len(data):
            tmp_path.write_bytes(data)
        try:
            info = probe_video(str(tmp_path))
        except ValueError as exc:
            st.error(str(exc))
        else:
            video_path = str(tmp_path)
            st.video(data)
            st.caption(
                f"{info['width']} × {info['height']} px · {info['fps']:.2f} fps · "
                f"{info['frame_count']} frames · {info['duration_s']:.2f} s"
            )

    st.markdown("**Step 2 — Tag the distance markers**")
    st.caption(
        "Add one row each time the camera passes a known distance from the target. "
        "Example values are shown below: replace them with your own marker times and distances. "
        "The distance at the detection time is interpolated between markers."
    )
    example_markers = pd.DataFrame({"time_s": [0.0, 2.0, 4.0], "distance_m": [80.0, 50.0, 20.0]})
    markers_raw = st.data_editor(
        example_markers,
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        key=f"markers_{file_key or 'none'}",
        column_config={
            "time_s": st.column_config.NumberColumn(
                "Time when camera passes marker (s)", min_value=0.0, step=0.1, format="%.2f"
            ),
            "distance_m": st.column_config.NumberColumn(
                "Distance from marker to target (m)", min_value=0.0, step=0.5, format="%.1f"
            ),
        },
    )
    markers = markers_raw.apply(pd.to_numeric, errors="coerce").dropna(subset=["time_s", "distance_m"])
    markers = markers[["time_s", "distance_m"]]

    t_sorted = d_sorted = None
    marker_error = None
    try:
        t_sorted, d_sorted = prepare_markers(markers["time_s"].tolist(), markers["distance_m"].tolist())
    except ValueError as exc:
        marker_error = str(exc)
    if t_sorted is not None and bool((np.diff(d_sorted) > 0).any()):
        st.warning("Distances rise over time. Usually the camera gets closer to the target. Check the marker values.")

    c1, c2, c3 = st.columns([1.1, 1.0, 1.4], vertical_alignment="bottom")
    target = c1.selectbox("Step 3 — Target to detect", config.TARGET_ORDER, index=0)
    road_speed = c2.number_input(
        "Usual road speed here (km/h)", min_value=5, max_value=150, value=50, step=5, key="road_speed"
    )
    find_clicked = c3.button(
        "Find first reliable detection",
        type="primary",
        width="stretch",
        disabled=video_path is None,
        help="Scans the video until the target is found in enough consecutive frames.",
    )
    c3.caption(f"Reliable = found in {int(n_frames)} consecutive frames, confidence ≥ {float(conf):.2f}.")

    if find_clicked and video_path is not None:
        if marker_error is not None:
            st.error(f"Markers are not valid: {marker_error}")
        else:
            try:
                with st.spinner("Loading the YOLO model (first run downloads the weights)…"):
                    model = cached_model(config.MODEL_NAME)
            except Exception as exc:  # model load or download problem
                st.error(f"Could not load the detection model: {exc}")
            else:
                bar = st.progress(0.0, text="Scanning frames…")
                try:
                    res = find_first_reliable_detection(
                        video_path,
                        target,
                        model,
                        frames_required=int(n_frames),
                        confidence=float(conf),
                        progress_cb=lambda i, total: bar.progress(
                            min(1.0, (i + 1) / max(total, 1)), text=f"Scanning frame {i + 1} of {total}"
                        ),
                    )
                except Exception as exc:  # video read or inference problem
                    bar.empty()
                    st.error(f"Detection failed: {exc}")
                else:
                    bar.empty()
                    frame_rgb = None
                    if res.found and res.frame_bgr is not None:
                        annotated = annotate_frame(res.frame_bgr, res.boxes, f"{target} {res.confidence:.2f}")
                        frame_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    st.session_state["det"] = {
                        "video_key": file_key,
                        "target": target,
                        "found": bool(res.found),
                        "time_s": res.time_s,
                        "frame_index": res.frame_index,
                        "confidence": res.confidence,
                        "frames_required": res.frames_required,
                        "frames_scanned": res.frames_scanned,
                        "confidence_threshold": float(conf),
                        "model": config.MODEL_NAME,
                        "frame_rgb": frame_rgb,
                    }

    # Drop a stale result when the video or target changes.
    det = st.session_state.get("det")
    if det is not None and (det.get("video_key") != file_key or det.get("target") != target):
        st.session_state.pop("det", None)
        det = None
        if video_path is not None:
            st.info("The video or target changed. Run the detection again.")

    if det is not None:
        st.subheader("Detection result")
        if not det["found"]:
            result_ready = True
            st.warning(
                f"INSUFFICIENT DATA — the {det['target']} was not found in {det['frames_required']} consecutive "
                f"frames in this video ({det['frames_scanned']} frames scanned). No detection distance and no speed result are given."
            )
        elif det["frame_rgb"] is None:
            result_ready = True
        elif marker_error is not None:
            st.image(det["frame_rgb"], channels="RGB", caption=f"Frame at first reliable detection: {det['target']}")
            st.error(f"The distance cannot be computed: {marker_error}")
        else:
            detection_distance, in_range = interpolate_distance(t_sorted, d_sorted, det["time_s"], assume_sorted=True)
            result_ready = True
            col_img, col_info = st.columns([1.5, 1.0])
            with col_img:
                st.image(
                    det["frame_rgb"],
                    channels="RGB",
                    caption=f"Frame at first reliable detection: {det['target']} (yellow box), t = {det['time_s']:.2f} s",
                )
            with col_info:
                st.metric("First reliable detection time", f"{det['time_s']:.2f} s")
                st.metric("Distance to target at that time", f"{detection_distance:.1f} m")
                st.caption(
                    f"Target: {det['target']} · best confidence {det['confidence']:.2f} · "
                    f"found in {det['frames_required']} consecutive frames · scanned {det['frames_scanned']} frames"
                )
                if not in_range:
                    st.warning(
                        "The detection time is outside the marker time range. The distance is held at the nearest marker. "
                        "Add markers around the detection time for a better estimate."
                    )

    lighting_now = st.session_state.get("lighting", config.LIGHTING_OPTIONS[0])
    if det is not None and result_ready:
        assessment = assess(detection_distance if det["found"] else None, road_speed)
        fixes = suggest_fixes(target, lighting_now, assessment["status"])

        st.subheader("Speed screening")
        m1, m2, m3, m4 = st.columns(4)
        if assessment["status"] == "insufficient":
            m1.metric("Detection distance", "Insufficient data")
            m2.metric(f"Stopping distance at {road_speed:g} km/h", "Insufficient data")
            m3.metric("Highest speed that still stops in time", "Insufficient data")
            m4.metric("Margin", "Insufficient data")
        else:
            m1.metric("Detection distance", f"{assessment['detection_distance_m']:.1f} m")
            m2.metric(f"Stopping distance at {road_speed:g} km/h", f"{assessment['required_distance_m']:.1f} m")
            m3.metric(
                "Highest speed that still stops in time",
                f"{max_safe_speed_whole(assessment['detection_distance_m'])} km/h",
                help="Largest speed whose stopping distance is within the detection distance. Rounded down to whole km/h.",
            )
            margin = assessment["margin"]
            m4.metric("Margin", "n/a" if margin is None else f"{margin * 100:.0f}%")
        verdict_card(assessment)
        st.caption(
            f"{config.DISCLAIMER} Stopping distance uses t = {config.REACTION_TIME_S} s and the IRC:66-1976 friction table. "
            f"Amber when the margin is under {round(config.AMBER_MARGIN * 100)}% (our own threshold)."
        )

        st.markdown("**Suggested fixes**")
        for fix in fixes:
            st.markdown(f"- **[{fix['priority']}] {fix['title']}:** {fix['detail']}")

    st.subheader("Location, lighting and spot log")
    with st.container(border=True):
        l1, l2, l3 = st.columns(3)
        loc_name = l1.text_input("Location name", key="loc_name", placeholder="e.g. SH-12 near village school")
        latitude = l2.number_input(
            "Latitude", min_value=-90.0, max_value=90.0, value=20.5937, step=0.0001, format="%.5f",
            key="lat", help="Decimal degrees. The default is the centre of India: replace it with the real spot.",
        )
        longitude = l3.number_input(
            "Longitude", min_value=-180.0, max_value=180.0, value=78.9629, step=0.0001, format="%.5f",
            key="lon", help="Decimal degrees. The default is the centre of India: replace it with the real spot.",
        )
        l4, l5 = st.columns([1, 2])
        lighting_widget = l4.selectbox("Lighting at the spot", config.LIGHTING_OPTIONS, key="lighting")
        notes = l5.text_input("Notes (optional)", key="notes")
        add_clicked = st.button("Add spot to log", disabled=not (result_ready and det is not None and assessment is not None))
        if add_clicked and result_ready and det is not None and assessment is not None:
            name = loc_name.strip()
            if not name:
                st.error("Enter a location name before adding the spot.")
            else:
                margin = assessment["margin"]
                row = {
                    "added_at": datetime.now().isoformat(timespec="seconds"),
                    "location_name": name,
                    "latitude": float(latitude),
                    "longitude": float(longitude),
                    "lighting": lighting_widget,
                    "target": det["target"],
                    "road_speed_kmh": float(road_speed),
                    "verdict_code": assessment["status"],
                    "verdict": assessment["label"],
                    "detection_time_s": det["time_s"] if det["found"] else None,
                    "detection_distance_m": assessment["detection_distance_m"],
                    "stopping_distance_m": assessment["required_distance_m"],
                    "max_safe_speed_kmh": assessment["max_safe_speed_kmh"],
                    "margin_pct": round(margin * 100, 1) if margin is not None else None,
                    "confidence": det["confidence"] if det["found"] else None,
                    "frames_required": det["frames_required"],
                    "notes": notes.strip(),
                    "model": det.get("model", config.MODEL_NAME),
                    "is_demo": False,
                    "disclaimer": config.DISCLAIMER,
                }
                st.session_state.setdefault("spots", []).append(row)
                st.success(f"Added '{name}' to the spot log. Open the 'Map, log and CSV' tab to see it.")

# ----------------------------- Tab 2: Map and log ----------------------------
with tab_map:
    spots = st.session_state.setdefault("spots", [])
    b1, b2, _ = st.columns([1.4, 1.0, 3.0])
    if b1.button("Load demo data"):
        existing = {r["location_name"] for r in spots if r.get("is_demo")}
        added = 0
        for demo_row in DEMO_SPOTS:
            if demo_row["location_name"] not in existing:
                spots.append(dict(demo_row))
                added += 1
        if added:
            st.success(
                f"Added {added} demo rows. These are DEMO DATA: made-up values for testing, not real measurements."
            )
        else:
            st.info("Demo rows are already in the log. Demo data is made-up test data, not a real measurement.")
    if b2.button("Clear log"):
        st.session_state["spots"] = []
        st.rerun()

    spots = st.session_state.get("spots", [])
    if not spots:
        st.info("No spots yet. Add a spot from the first tab, or load demo data (demo data, not real measurements).")
    else:
        df_spots = pd.DataFrame(spots)
        for col in SPOT_COLUMNS:
            if col not in df_spots.columns:
                df_spots[col] = None
        df_spots = df_spots[SPOT_COLUMNS]
        st.dataframe(df_spots, width="stretch", hide_index=True)
        n_demo = int(df_spots["is_demo"].fillna(False).astype(bool).sum())
        st.caption(
            f"{len(df_spots)} spot(s), {n_demo} marked as demo data (is_demo = True). "
            f"Colours on the map: red = stopping distance exceeds detection distance, amber = margin under "
            f"{round(config.AMBER_MARGIN * 100)}%, green = adequate margin, grey = insufficient data. {config.DISCLAIMER}"
        )
        st.download_button(
            "Download spots CSV",
            data=spots_to_csv(df_spots.to_dict("records")),
            file_name="nazardoori_spots.csv",
            mime="text/csv",
        )
        components.html(build_map(df_spots.to_dict("records")).get_root().render(), height=520, scrolling=False)

# ----------------------------- Tab 3: Report ---------------------------------
with tab_report:
    st.markdown("Create a one-page PDF report from the current analysis in the first tab.")
    st.caption(f"{config.DISCLAIMER} The report lists the known limits.")
    if det is None or not result_ready or assessment is None:
        st.info("Run a detection in the first tab to create the one-page report.")
    else:
        margin = assessment["margin"]
        report = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "location_name": loc_name.strip(),
            "latitude": latitude,
            "longitude": longitude,
            "lighting": lighting_widget,
            "target": det["target"],
            "road_speed_kmh": float(road_speed),
            "verdict_code": assessment["status"],
            "verdict_label": assessment["label"],
            "verdict_detail": assessment["detail"],
            "detection_time_s": det["time_s"] if det["found"] else None,
            "detection_distance_m": assessment["detection_distance_m"],
            "stopping_distance_m": assessment["required_distance_m"],
            "max_safe_speed_kmh": assessment["max_safe_speed_kmh"],
            "margin_pct": round(margin * 100, 1) if margin is not None else None,
            "frames_required": det["frames_required"],
            "confidence_threshold": det.get("confidence_threshold", float(conf)),
            "notes": notes.strip(),
            "model": det.get("model", config.MODEL_NAME),
            "fixes": fixes,
            "is_demo": False,
        }
        pdf = build_report_pdf(report, frame_rgb=det.get("frame_rgb") if det["found"] else None)
        st.download_button(
            "Download one-page report (PDF)",
            data=pdf,
            file_name="nazardoori_report.pdf",
            mime="application/pdf",
            type="primary",
        )
        st.caption(
            f"{config.DISCLAIMER} Report: {report['location_name'] or 'location not named'} · "
            f"target {report['target']} · usual road speed {report['road_speed_kmh']:g} km/h · verdict {report['verdict_label']}."
        )
