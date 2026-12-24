# NazarDoori AI (नज़र दूरी)

**Safer speeds on rural roads and highways (India).**

NazarDoori AI is a local screening prototype. You give it a video that approaches a
test target. It finds the distance at which the hazard is **first reliably detected**,
then finds the **highest speed that could still stop within that distance**.

> **Screening estimate, not a legal speed limit.**
>
> **Film only in closed, traffic-free areas. Never film on a live road.**

---

## 1. Problem

On rural roads and highways in India, speed limits and warning signs often do not
match what a driver can actually see and stop for. A driver can only avoid a hazard
if it becomes visible far enough ahead to stop. At night, in glare, or with a slow
2.5 s reaction time, that distance grows fast.

NazarDoori AI turns a test approach video into evidence:

- Where does a person, bicycle, motorcycle, car, bus or truck first become reliably detectable?
- Is the usual road speed safe for that detection distance?
- Which low-cost fixes (reflectors, lighting, signs, markings, speed calming) would help?

---

## 2. What the app does

1. **Video and distance markers.** Upload a video. Enter the timestamps at which the
   camera passes distance markers, with the distance from each marker to the target.
   The distance at the detection time is linearly interpolated between markers.
2. **Object detection.** A pretrained COCO YOLO model finds `person`, `bicycle`,
   `motorcycle`, `car`, `bus` and `truck`. You select the target. **First reliable
   detection** = the target is found in `N` consecutive frames (default 5, change it
   in the sidebar). The app shows that frame with the target box, the time and the
   interpolated distance.
3. **Stopping distance and speed solver.** It uses
   `D = 0.278 * V * t + V * V / (254 * f)` with `V` in km/h, `t = 2.5 s` and the
   IRC:66-1976 friction table. The solver finds the largest `V` whose `D` fits in the
   detection distance.
4. **Verdict.** Enter the usual road speed:
   - **Red**: stopping distance exceeds detection distance.
   - **Amber**: margin is under 20% (our own screening threshold, set by
     `AMBER_MARGIN` in `nazardoori/config.py`).
   - **Green**: margin is 20% or more.
   - **Insufficient data**: the target was never reliably detected. No number is
     shown for distance or speed.
5. **Suggested fixes.** Low-cost road fixes: reflectors, lighting, warning signs,
   markings, speed calming and vulnerable road user protection.
6. **Spot log, map, CSV and report.** Record the location, lighting (day, dusk, night)
   and notes. See all spots on a folium map with OpenStreetMap tiles. Export the log as
   CSV and download a one-page PDF report for the current result.

The disclaimer **"Screening estimate, not a legal speed limit."** is shown in the app,
in the verdict card, in the CSV, in the one-page report and in this README.

---

## 3. Demo data (not real measurements)

Some data in this repository is **DEMO DATA**. It is made up only to test the
software. It is not a real measurement and it is not a result of this project.

- `data/demo_tape_measurements.csv`: 6 made-up clips for `scripts/evaluate.py`.
  The file name and the script output say DEMO DATA.
- **Load demo data** button in the app: 5 made-up spots (red, amber, green and
  insufficient data). Every row has `is_demo = True` and "demo data" in the name.
  The map popups also say "DEMO DATA".

Do not quote these numbers as findings. Real numbers must come from your own videos
and your own tape measurements. This project makes **no accuracy claim**.

---

## 4. Setup

Needs Python 3.10 or newer (tested on Python 3.12, Windows). No paid API keys and no
internet connection are needed after the first model download.

```bash
python -m venv .venv
# Windows (Git Bash): source .venv/Scripts/activate
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate

pip install -r requirements.txt
```

The first detection downloads `yolo11n.pt` (about 5 MB) into a temp cache folder
(`%TEMP%/NazarDoori_weights` on Windows). Set `NAZARDOORI_WEIGHTS_DIR` to use
another folder. Weights are not stored in the repository.

Dependencies: `streamlit`, `opencv-python`, `ultralytics` (pulls PyTorch and
torchvision), `pandas`, `numpy`, `folium`, `reportlab`, `pillow`, `pytest`.

---

## 5. Run

```bash
streamlit run app.py
```

Open `http://localhost:8501`. Then:

1. **Tab 1 - Analyse video**
   - Upload a clip. Read the fps, frame count and duration under the player.
   - In the marker table, replace the example values with your own rows:
     `time_s` = video time (s) when the camera passes a marker,
     `distance_m` = distance (m) from that marker to the target.
   - Select the target class and enter the usual road speed.
   - Click **Find first reliable detection**. The app scans frames in order and stops
     at the confirming frame. It shows the frame with a yellow box, the time, the
     interpolated distance, the verdict, the numbers and suggested fixes.
   - Enter the location name, coordinates and lighting, then click **Add spot to log**.
2. **Tab 2 - Map, log and CSV**
   - See every logged spot in a table and on the map (colour = verdict).
   - **Load demo data** adds the demo rows (clearly marked). **Clear log** empties the
     current session log.
   - **Download spots CSV** exports the log.
3. **Tab 3 - One-page report**
   - **Download one-page report (PDF)** for the current analysis: verdict, numbers,
     detection frame, suggested fixes, known limits and the disclaimer.

Field tips:

- Use fixed, visible distance markers (cones, stakes or tape marks) at known
  distances from the target, for example every 10 m.
- Keep the target and the road in closed, traffic-free areas only.
- Keep the phone steady and the zoom fixed for the whole clip.
- Measure the marker distances with a tape, not by eye.

---

## 6. Tests and evaluation

```bash
python -m pytest -q
python scripts/evaluate.py
python scripts/evaluate.py path/to/your_measurements.csv --out results.csv
```

### Unit tests

`tests/test_kinematics.py` checks the friction table, interpolation between table
points, the stopping distance formula, the speed solver, the red/amber/green verdict
and its exact 20% boundary, and the "insufficient data" rule.

`tests/test_distance.py` checks marker validation, sorting and interpolation.
`tests/test_report_and_demo.py` checks fixes, demo labels, CSV columns, map rendering
and that the PDF report stays on one page and carries the disclaimer.

### Stopping-distance check: 40 km/h and 80 km/h

Values from the formula and the IRC:66-1976 table in this repository:

| Speed (km/h) | f | Stopping distance (m) |
|---:|---:|---:|
| 30 | 0.40 | 29.71 |
| 40 | 0.38 | **44.38** (about 45 m) |
| 50 | 0.37 | 61.35 |
| 60 | 0.36 | 81.07 |
| 65 | 0.36 | 91.38 |
| 80 | 0.35 | **127.59** |

**Important note on the 80 km/h check.** The task brief asked to check "40 km/h is
about 45 m and 80 km/h about 118 m". The 40 km/h check passes: 44.4 m is about 45 m.
The 80 km/h check does **not** match 118 m: with the given formula, `t = 2.5 s` and
the given table value `f = 0.35` at 80 km/h, the result is **127.6 m**. The value
118 m only appears if `f = 0.40` is used at 80 km/h (it gives 118.6 m).

This prototype follows the formula and the friction table as given in the brief,
because 127.6 m is what those inputs produce. The test
`test_stopping_distance_80_kmh_matches_the_specified_table` states this difference
and also checks the `f = 0.40` case for reference. If the team decides to use a
different friction value at 80 km/h, change `FRICTION_TABLE` in
`nazardoori/config.py` and update that test. The speed solver and the verdicts will
change with it.

### Evaluation script (app distance vs tape measurement)

`scripts/evaluate.py` reads a CSV with these columns:

| Column | Meaning |
|---|---|
| `clip` | clip name |
| `t_det_s` | time (s) of the first reliable detection shown by the app |
| `tape_distance_m` | distance (m) from the target measured on the ground with a tape at that moment |
| `marker_times_s` | marker times in seconds, separated by `;` |
| `marker_distances_m` | marker distances in metres, separated by `;` |

It prints the app distance, the error against the tape (`app - tape`), MAE, bias,
RMSE and maximum absolute error.

The bundled `data/demo_tape_measurements.csv` is **DEMO DATA**: the tape values are
made up with small offsets to exercise the script. Its output (MAE 0.40 m) only shows
that the script works. It is **not** a field accuracy result. Add your own rows from
real clips and real tape measurements to get a real evaluation.

---

## 7. How it works

### 7.1 Distance from markers

Markers `(t_i, d_i)` are sorted by time. At the detection time `t`, the distance is
linearly interpolated between the two nearest markers. If `t` is outside the marker
time range, the distance is held at the nearest marker and the app shows a warning.

### 7.2 First reliable detection

- Model: Ultralytics `yolo11n.pt`, COCO-pretrained (80 classes).
- Only the selected COCO class is kept: person (0), bicycle (1), car (2),
  motorcycle (3), bus (5), truck (7).
- A frame counts when at least one box of the target class has confidence at or
  above the threshold (default 0.25, sidebar slider).
- A streak counter goes up on a matching frame and resets to 0 on a non-matching
  frame. When the streak reaches `N` (default 5, sidebar input), that frame is the
  **confirming frame** of the first reliable detection. Its time is
  `frame_index / fps`, and its strongest target box has the reported confidence.
- Detection is run on CPU one frame at a time, in video order. Any earlier single
  frames or short runs below `N` frames are ignored.

### 7.3 Stopping distance and speed solver

```
D(V) = 0.278 * V * t + V * V / (254 * f(V)),   V in km/h, D in metres, t = 2.5 s
```

`f(V)` from IRC:66-1976: 0.40 up to 30 km/h, 0.38 at 40, 0.37 at 50, 0.36 at 60 and
65, 0.35 at 80 and above. Between these speeds `f` is linearly interpolated.

`max_safe_speed(detection_distance)` finds the largest `V` with `D(V) <= detection
distance` by bisection. `D(V)` rises with `V`, so the answer is unique. The app shows
it rounded **down** to whole km/h. When there is no detection, the solver returns no
number and the status is **insufficient data**.

### 7.4 Verdict

- **Red**: `stopping distance at usual speed > detection distance`.
- **Amber**: margin `(detection distance - stopping distance) / detection distance`
  is under `AMBER_MARGIN = 0.20` (our own 20% screening threshold). Exactly 20% is green.
- **Green**: margin is 20% or more.
- **Insufficient data**: target not reliably detected. No numbers.

### 7.5 Suggested fixes

Rule-based, from target class, lighting and verdict: speed calming, warning signs,
vulnerable road user protection (person, bicycle, motorcycle), lighting (night, dusk),
markings, reflectors and a heavy vehicle note (bus, truck). Green results get a
"keep the margin" note. Insufficient data gets a "visibility and detection" first fix.

### 7.6 Map and report

- Map: folium with OpenStreetMap tiles. Marker colour = verdict. Popups show the
  numbers and the disclaimer; demo rows say "DEMO DATA".
- CSV: fixed columns; every row carries the disclaimer; `is_demo` marks demo rows.
- PDF: one A4 page with verdict, inputs, numbers, detection frame (if available),
  suggested fixes, known limits, safety note and disclaimer.

---

## 8. Known failures and limits

- **Rain, fog and dust** cut detection range and contrast. Detection can come later
  than in clear weather, so the result can be optimistic.
- **Glare, low sun and headlight bloom** can hide objects or create false boxes.
- **Curves, crests and slopes** break the straight-line marker interpolation.
- **Motion blur, shaky video and low resolution** can delay detection.
- **Phone differences**: lens, exposure, zoom, stabilisation and frame rate change
  results between phones. Do not compare numbers across phones without a check.
- **Objects the COCO model cannot name**: hand carts, tractor trolleys, bullock
  carts, animals and other India-specific road users are outside the 80 COCO classes
  and are **not detected**. Use a custom-trained model for those.
- **Timing**: detection time is quantised to frames (`1/fps`), and marker times are
  entered by hand. Marker placement error goes straight into the distance.
- **Model scope**: `yolo11n.pt` is a small general-purpose model. Small or distant
  targets, and targets at night, are often missed until they are close.
- **Verdicts are a screening aid**, not a legal speed limit, not a substitute for
  IRC design checks, a road safety audit or a field survey.
- **No accuracy claim**: the only bundled numbers are demo data.

---

## 9. Repository layout

```
app.py                          Streamlit app (3 tabs)
requirements.txt                Python dependencies
nazardoori/
  config.py                     friction table, thresholds, classes, disclaimers
  kinematics.py                 stopping distance, speed solver, verdict
  distance.py                   marker validation and interpolation
  detection.py                  YOLO loading, video reading, first reliable detection
  fixes.py                      rule-based fix suggestions
  mapview.py                    folium + OpenStreetMap map
  report.py                     one-page PDF and CSV export
  demo_data.py                  DEMO DATA spots (made up)
data/demo_tape_measurements.csv DEMO DATA for the evaluation script
scripts/evaluate.py             app distance vs tape measurement comparison
tests/                          pytest unit tests
```

Secrets and personal video are not in the repo: see `.gitignore`. Uploaded videos go
to the system temp folder (`nazardoori_uploads`) and model weights go to a temp cache.

---

## 10. Credits and licences

| Component | Used for | Licence | Source |
|---|---|---|---|
| Ultralytics YOLO + `yolo11n.pt` weights | object detection | **AGPL-3.0** | https://github.com/ultralytics/ultralytics |
| MS COCO dataset (classes and training data of `yolo11n.pt`) | pretrained classes | annotations CC BY 4.0; images keep their own licences | https://cocodataset.org |
| PyTorch (installed by Ultralytics) | model runtime | BSD-3-Clause | https://pytorch.org |
| OpenCV (`opencv-python`) | video reading, frame drawing | Apache-2.0 | https://opencv.org |
| Streamlit | local web app | Apache-2.0 | https://streamlit.io |
| pandas | tables and CSV | BSD-3-Clause | https://pandas.pydata.org |
| NumPy | arrays and interpolation | BSD-3-Clause | https://numpy.org |
| folium | map builder | MIT | https://python-visualization.github.io/folium/ |
| OpenStreetMap data and tiles | map tiles | ODbL 1.0, © OpenStreetMap contributors | https://www.openstreetmap.org/copyright |
| ReportLab | one-page PDF | BSD-3-Clause | https://www.reportlab.com |
| Pillow | image handling in the report | MIT-CMU | https://python-pillow.org |
| pytest | unit tests | MIT | https://pytest.org |
| IRC:66-1976, *Recommended Practice for the Geometric Design of Rural Highways* (Indian Roads Congress) | friction factor table and stopping distance reference | copyrighted guideline; cited only, not redistributed | Indian Roads Congress |

**AGPL-3.0 note:** Ultralytics YOLO is licensed under AGPL-3.0, a copyleft licence.
If you share, distribute or host this app for others, you must release the complete
corresponding source under AGPL-3.0-compatible terms. For closed-source or commercial
use, get a commercial licence from Ultralytics. Check the licence terms before you
publish the app.

**OpenStreetMap note:** the map uses the public OpenStreetMap tile server, which is
fine for light local use. Heavy or public use must follow the OSMF tile usage policy
or use your own tile server.

**Reference values:** reaction time `t = 2.5 s` is used as given in the task brief and
is a common design value; the friction table follows IRC:66-1976 as given in the brief.
