# Drone Testing & Telemetry/Video QA Suite (`dronespg`)

Python toolkit for **drone flight log forensics** (`.bin` ArduPilot DataFlash & `.tlog` MAVLink Ground Control Station logs), **live RTSP video stream simulation + real-time QoS/CV defect detection**, **ISR gimbal stabilization verification** (DJI `djmd` Protobuf + MAVLink `MOUNT_STATUS` + OpenCV), and **240fps glass-to-glass video latency benchmarking** built around stored flight logs (`logs/`) and DJI Inspire 3 footage (`rtsp/`).

---

## Project Layout

```text
dronespg/
├── .github/workflows/ci.yml        # GitHub Actions CI (Ruff lint + pytest)
├── pyproject.toml                  # uv / PEP 621 project & CLI scripts manifest
├── uv.lock                         # Cross-platform uv dependency lockfile
├── requirements.txt                # Flat pip / uv runtime requirements
├── .python-version                 # Target Python version (3.12)
├── .gitignore                      # Ignores .venv, raw 12GB footage, logs, & outputs/
├── .gitattributes                  # LF normalization & binary telemetry/media guards
├── logs/                           # Input flight logs (log171.bin, flight.tlog)
├── rtsp/                           # Input DJI Inspire 3 8K60 ProRes RAW footage (test_footage.mov)
├── log_analyzer/
│   └── analyze_logs.py             # Flight log forensic analyzer & multi-panel chart builder
├── rtsp_testing/
│   ├── prepare_proxy.py            # Zero-copy ProRes RAW -> H.264 Rec.709 & fault-reel builder
│   ├── rtsp_simulator.py           # RFC-2326 RTSP/1.0 + RFC-6184 RTP server (Clean & Chaos modes)
│   ├── rtsp_analyzer.py            # Real-time 3-layer RTSP QoS & OpenCV defect detector
│   └── run_e2e_demo.py             # End-to-end automated clean + chaos RTSP test runner
├── gimbal_qa/
│   └── analyze_gimbal.py           # Real DJI djmd + MAVLink MOUNT_STATUS + OpenCV ISR gimbal verifier
├── latency_bench/
│   └── measure_latency.py          # 60fps optical CRC-4-ITU beacon + 240fps dual-screen latency analyzer
├── ISR_GIMBAL_TEST_PLAN.md         # 1-page EO/IR + LRF ISR Gimbal hardware & integration checklist
├── RESEARCH.md                     # Hardware & UAV QA engineering research notes
├── outputs/
│   ├── logs/                       # Generated flight dashboards + forensic_report.{md,json}
│   ├── rtsp/                       # Generated RTSP QoS dashboards, events.jsonl & defect snapshots
│   ├── gimbal/                     # Generated gimbal QA dashboard & gimbal_report.json
│   └── latency/                    # Generated 60fps optical beacon MP4 & latency gate dashboard
└── tests/
    └── test_suite.py               # Automated unit, forensic & regression test suite
```

---

## Setup with `uv`

```bash
# Install runtime + dev dependencies (pytest, ruff) and CLI entrypoints into .venv
uv sync

# Or install runtime-only via requirements.txt into an existing virtualenv
uv pip install -r requirements.txt
```

All tools are exposed both as **installed CLI commands** (`uv run drone-...`) and directly via Python scripts.

---

## 1. Drone Flight Log Forensics (`drone-logs` / `log_analyzer/analyze_logs.py`)

Supports both **onboard DataFlash binary logs (`.bin` / `.log`)** and **MAVLink telemetry logs (`.tlog`)**, individually or across a directory:

```bash
# Analyze all logs in logs/ and generate diagnostic PNG dashboards + JSON/MD reports
uv run drone-logs logs/ --out outputs/logs

# Or analyze a single log file
uv run drone-logs logs/log171.bin --out outputs/logs
```

---

## 2. RTSP Video Stream Simulation & Real-Time Defect Analyzer (`rtsp_testing/`)

### Why `prepare_proxy.py` Is Needed for `rtsp/test_footage.mov`
`rtsp/test_footage.mov` is a **12.2 GB 8192×3424 @ 60fps 16-bit Linear Bayer Apple ProRes RAW (`3.23 Gbps`)** recording from a **DJI Inspire 3**:
1. DJI pads each `prrf` ProRes RAW frame to 512-byte SSD sectors, causing stock FFmpeg/OpenCV demuxers to stop after 2 frames unless sector padding is stripped.
2. Un-graded linear sensor light (`bayer_rggb16le`) has mean brightness `< 12/255` (which would false-trigger black-frame detectors) and decodes at `~0.6x` real-time on CPU (which would starve a live RTSP stream).

`drone-rtsp-prepare` strips the sector padding in-memory and generates a cached Rec.709 `1280×536 @ 30fps` (`4.0 Mbps`) H.264 proxy (`clean_proxy.mp4`) plus a deterministic CBR fault-injection reel (`chaos_proxy.mp4`).

### Run Terminal 1 — Start the RTSP Server Simulator
```bash
# Stream with simulated camera, encoder, and live network RTP faults:
uv run drone-rtsp-sim --mode chaos --port 8554 --path /drone

# Or stream clean baseline footage:
uv run drone-rtsp-sim --mode clean --port 8554 --path /drone
```

Any standard RTSP client (`ffplay rtsp://127.0.0.1:8554/drone`, VLC, QGroundControl, or `cv2.VideoCapture`) can connect via TCP interleaved or UDP unicast.

### Run Terminal 2 — Connect the Real-Time RTSP Stream Analyzer
```bash
uv run drone-rtsp-analyze \
  --url rtsp://127.0.0.1:8554/drone \
  --duration 34 \
  --min-bitrate-kbps 750 \
  --out outputs/rtsp/chaos_run
```

### Or Run Both End-to-End Automatically
```bash
uv run drone-rtsp-demo
```

---

## 3. ISR Gimbal QA & 240fps Glass-to-Glass Latency Bench

```bash
# Audit real DJI Inspire 3 `djmd` gimbal quaternions + MAVLink MOUNT_STATUS + OpenCV ISR checks
uv run drone-gimbal-qa --out outputs/gimbal

# Export 60fps monitor optical beacon & run 240fps dual-screen firmware latency regression gate
uv run drone-latency-bench --out outputs/latency

# Analyze your own smartphone 240fps recording of Source Monitor + GCS Screen
uv run drone-latency-bench --video path/to/240fps_capture.mov --sla-ms 120
```

---

## 4. Automated Tests & Linting

```bash
# Run linting checks
uv run ruff check .

# Run full pytest suite (gracefully skips local gitignored log/video fixtures if absent)
uv run pytest -v
```
