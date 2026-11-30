# Drone Testing & Telemetry/Video QA Suite (`dronespg`)

Python toolkit for **drone flight log forensics** (`.bin` ArduPilot DataFlash & `.tlog` MAVLink Ground Control Station logs) and **live RTSP video stream simulation + real-time QoS/CV defect detection** built around the stored flight logs (`logs/`) and DJI Inspire 3 footage (`rstp/`).

---

## Project Layout

```text
dronespg/
├── pyproject.toml                  # uv / PEP 621 project & CLI scripts manifest
├── uv.lock                         # Cross-platform uv dependency lockfile
├── requirements.txt                # Flat pip / uv requirements file
├── .gitignore                      # Ignores .venv, raw 12GB footage, logs, & outputs/
├── .gitattributes                  # LF normalization & binary telemetry/media guards
├── logs/                           # Input flight logs (log171.bin, flight.tlog)
├── rstp/                           # Input DJI Inspire 3 8K60 ProRes RAW footage (test_footage.mov)
├── log_analyzer/
│   └── analyze_logs.py             # Flight log forensic analyzer & multi-panel chart builder
├── rtsp_testing/
│   ├── prepare_proxy.py            # Zero-copy ProRes RAW -> H.264 Rec.709 & fault-reel builder
│   ├── rtsp_simulator.py           # RFC-2326 RTSP/1.0 + RFC-6184 RTP server (Clean & Chaos modes)
│   ├── rtsp_analyzer.py            # Real-time 3-layer RTSP QoS & OpenCV defect detector
│   └── run_e2e_demo.py             # End-to-end automated clean + chaos RTSP test runner
├── outputs/
│   ├── logs/                       # Generated flight dashboards + forensic_report.{md,json}
│   └── rtsp/                       # Generated RTSP QoS dashboards, events.jsonl & defect snapshots
└── tests/
    └── test_suite.py               # Automated test suite
```

## Setup with `uv`

```bash
# Install dependencies + CLI commands into .venv using uv.lock
uv sync

# Or install via requirements.txt into an existing virtualenv
uv pip install -r requirements.txt
```

---

## 1. Drone Flight Log Forensics (`log_analyzer/analyze_logs.py`)

Supports both **onboard DataFlash binary logs (`.bin` / `.log`)** and **MAVLink telemetry logs (`.tlog`)**, either individually or across an entire directory:

```bash
# Analyze all logs in logs/ and generate diagnostic PNG dashboards + JSON/MD reports
.venv/bin/python log_analyzer/analyze_logs.py logs/ --out outputs/logs

# Or analyze a single log file
.venv/bin/python log_analyzer/analyze_logs.py logs/log171.bin --out outputs/logs
```

---

## 2. RTSP Video Stream Simulation & Real-Time Defect Analyzer (`rtsp_testing/`)

### Why `prepare_proxy.py` Is Needed for `rstp/test_footage.mov`
`rstp/test_footage.mov` is a **12.2 GB 8192×3424 @ 60fps 16-bit Linear Bayer Apple ProRes RAW (`3.23 Gbps`)** recording from a **DJI Inspire 3**:
1. DJI pads each `prrf` ProRes RAW frame to 512-byte SSD sectors, causing stock FFmpeg/OpenCV demuxers to stop after 2 frames unless sector padding is stripped.
2. Un-graded linear sensor light (`bayer_rggb16le`) has mean brightness `< 12/255` (which would false-trigger black-frame detectors) and decodes at `~0.6x` real-time on CPU (which would starve a live RTSP stream).

`prepare_proxy.py` automatically strips the sector padding in-memory and generates a cached Rec.709 `1280×536 @ 30fps` (`4.0 Mbps`) H.264 proxy (`clean_proxy.mp4`) plus a deterministic fault-injection reel (`chaos_proxy.mp4`).

### Run Terminal 1 — Start the RTSP Server Simulator
```bash
# Stream with simulated camera, encoder, and live network RTP faults:
.venv/bin/python rtsp_testing/rtsp_simulator.py --mode chaos --port 8554 --path /drone

# Or stream clean baseline footage:
.venv/bin/python rtsp_testing/rtsp_simulator.py --mode clean --port 8554 --path /drone
```

Any standard RTSP client (`ffplay rtsp://127.0.0.1:8554/drone`, VLC, QGroundControl, or `cv2.VideoCapture`) can connect via TCP interleaved or UDP unicast.

### Run Terminal 2 — Connect the Real-Time RTSP Stream Analyzer
```bash
.venv/bin/python rtsp_testing/rtsp_analyzer.py \
  --url rtsp://127.0.0.1:8554/drone \
  --duration 34 \
  --min-bitrate-kbps 750 \
  --out outputs/rtsp/chaos_run
```

### Or Run Both End-to-End Automatically
```bash
.venv/bin/python rtsp_testing/run_e2e_demo.py
```
