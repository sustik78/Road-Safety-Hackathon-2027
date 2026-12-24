"""Folium map with OpenStreetMap tiles for logged spots."""

from __future__ import annotations

import html
import math

import folium


def _num(value):
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def build_map(spots: list) -> folium.Map:
    """Build a map with one coloured marker per spot (colour shows the verdict)."""
    spots = list(spots or [])
    points = []
    for spot in spots:
        lat = _num(spot.get("latitude"))
        lon = _num(spot.get("longitude"))
        if lat is not None and lon is not None:
            points.append((spot, lat, lon))

    if points:
        center = [sum(p[1] for p in points) / len(points), sum(p[2] for p in points) / len(points)]
    else:
        center = [20.5937, 78.9629]  # centre of India, empty map
    fmap = folium.Map(location=center, zoom_start=5 if not points else 9, tiles="OpenStreetMap", control_scale=True)

    for spot, lat, lon in points:
        code = spot.get("verdict_code") or "insufficient"
        color = {
            "red": "#c0392b",
            "amber": "#d68910",
            "green": "#1e8449",
            "insufficient": "#6b7280",
        }.get(code, "#6b7280")
        demo = " (DEMO DATA)" if spot.get("is_demo") else ""
        dd = _num(spot.get("detection_distance_m"))
        vmax = _num(spot.get("max_safe_speed_kmh"))
        req = _num(spot.get("stopping_distance_m"))
        popup_html = (
            '<div style="font-family:sans-serif;font-size:12px;line-height:1.45;">'
            f"<b>{html.escape(str(spot.get('location_name', '')))}</b>{html.escape(demo)}<br>"
            f"Lighting: {html.escape(str(spot.get('lighting', '')))}<br>"
            f"Target: {html.escape(str(spot.get('target', '')))}<br>"
            f"Usual road speed: {html.escape(str(spot.get('road_speed_kmh', '')))} km/h<br>"
            f"Stopping distance needed: {'Insufficient data' if req is None else f'{req:.1f} m'}<br>"
            f"Detection distance: {'Insufficient data' if dd is None else f'{dd:.1f} m'}<br>"
            f"Highest speed that stops in time: {'Insufficient data' if vmax is None else f'{math.floor(vmax)} km/h'}<br>"
            f"Result: {html.escape(str(spot.get('verdict', '')))}<br>"
            f"<i>Screening estimate, not a legal speed limit.</i>"
            "</div>"
        )
        folium.CircleMarker(
            location=[lat, lon],
            radius=8,
            color=color,
            weight=2,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            tooltip=f"{spot.get('location_name', '')}{demo}",
            popup=folium.Popup(popup_html, max_width=290),
        ).add_to(fmap)

    if len(points) >= 2:
        lats = [p[1] for p in points]
        lons = [p[2] for p in points]
        fmap.fit_bounds([[min(lats), min(lons)], [max(lats), max(lons)]], padding=(35, 35))
    elif len(points) == 1:
        fmap.location = [points[0][1], points[0][2]]
        fmap.options["zoom"] = 12

    return fmap
