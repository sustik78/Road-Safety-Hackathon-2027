"""Rule-based road fix suggestions."""

from __future__ import annotations


def suggest_fixes(target: str, lighting: str, status: str) -> list:
    """Return prioritized low-cost fixes for a screening status.

    status is one of: "red", "amber", "green", "insufficient".
    Each fix is {"priority": "High"|"Medium"|"Low", "title": str, "detail": str}.
    """
    fixes = []

    def add(priority: str, title: str, detail: str) -> None:
        fixes.append({"priority": priority, "title": title, "detail": detail})

    night = lighting in ("night", "dusk")
    vulnerable = target in ("person", "bicycle", "motorcycle")
    heavy = target in ("bus", "truck")

    if status == "red":
        add(
            "High",
            "Speed calming",
            "Use rumble strips, speed humps or a raised table on the approach. A small speed cut gives a large gain in stopping margin.",
        )
        add(
            "High",
            "Warning signs",
            "Put advance warning signs, including a speed reduction sign, well before the hazard. Use retro-reflective sheeting.",
        )
    elif status == "amber":
        add(
            "High",
            "Warning signs",
            "Add advance warning signs with retro-reflective sheeting, and check that drivers can see them from a safe distance.",
        )
        add(
            "Medium",
            "Speed calming",
            "Try low-cost speed calming such as rumble strips, then re-measure the margin.",
        )
    elif status == "green":
        add(
            "Low",
            "Keep the margin",
            "The margin is adequate at the usual road speed. Re-check after any change in road use or lighting.",
        )
    else:
        add(
            "High",
            "Visibility and detection",
            "No reliable detection was made. Treat the risk as unknown. Add reflectors, lighting and clear markings so road users and cameras can see the hazard earlier.",
        )

    if vulnerable:
        add(
            "High" if status == "red" else "Medium",
            "Vulnerable road user protection",
            f"The target is a {target}. Add a crossing, footpath or shoulder, and a signed crossing near the hazard.",
        )

    if night:
        add(
            "High",
            "Lighting",
            "Add street lighting at the hazard and on the approach, or solar lights on marker posts. Use retro-reflective material on signs and markings.",
        )

    add(
        "Medium",
        "Markings",
        "Repaint edge lines, centre lines and transverse bar markings ahead of the hazard. Use high-visibility thermoplastic or road studs.",
    )
    add(
        "Medium",
        "Reflectors",
        "Fit retro-reflective delineators on the roadside and marker boards or object reflectors at the hazard.",
    )

    if heavy:
        add(
            "Medium",
            "Heavy vehicle note",
            f"The target is a {target}. Keep heavy vehicles off the carriageway where possible, and use reflective markers.",
        )

    return fixes
