# Drone & Hardware QA Research Notes

## Background & Goal

My main background is in **Video QA and Python test automation** (working with video streams, OpenCV, codecs, and automated checks). I started this project because I want to figure out how to test **actual drones and hardware** — moving from the top-level app/UI down to the companion computer, radio link, power rails, gimbal mechanics, and flight controller sensors.

Before writing code, I mapped out three real-world troubleshooting cases that separate software bugs from hardware/physics issues:

1. **Video from the gimbal lags and goes in blocks on the laptop, while telemetry (altitude, coordinates) comes in smoothly.**
   - Telemetry and video usually use different channels or priorities in the radio link, so the UI app is rarely to blame.
   - What to check: (a) Companion computer CPU load / H.264-H.265 encoder overheating, (b) RF link bandwidth saturation and packet loss, (c) connect to the drone via Ethernet cable on the bench to isolate the radio channel.
2. **Camera works fine on the table, but night vision drops out or reboots during flight.**
   - On the bench there is no flight physics.
   - What to check: (a) **Vibrations** shaking ribbon cables/connectors (check I2C/UART logs for CRC errors), (b) **Voltage drop** when motors pull high current at full throttle and starve the gimbal power rail, (c) **EMI** from high-current motor wires interfering with thin camera signal lines.
3. **New firmware is out — prove that video latency did not get worse.**
   - Set up a test stand: put a millisecond timer on a monitor, point the drone camera at it, place the GCS screen with live video right next to it, and record both at 240 fps to count the frame delta — then automate reading both timestamps with Python + OpenCV for every release.

From this, I set a practical roadmap:
1. Parse raw drone flight logs (`pymavlink`) to read telemetry, build graphs, and spot hardware/flight anomalies.
2. Simulate a real RTSP drone stream from stored footage and build a Python/OpenCV analyzer to catch stuck picture, black/gray frames, blockiness, bitrate drops, and lag.
3. Combine telemetry with video QA and prepare hardware test cases for an ISR Gimbal (Day/IR switching, stick response, horizon hold on sharp Roll/Pitch, laser rangefinder).

---

## Step-by-Step Flow, Difficulties & Solutions

### Step 1: Reading Drone Logs (`log_analyzer/analyze_logs.py`)

I had two log files in `logs/`: `log171.bin` and `flight.tlog`. While building `log_analyzer/analyze_logs.py`, I learned that they represent two different sides of drone testing:
- **`.bin` (ArduPilot DataFlash)** is recorded directly on the flight controller SD card at high rate (50–400 Hz). It is self-describing (`FMT` headers) and shows vibrations, motor PWM, EKF variances, and CPU loop timing.
- **`.tlog` (MAVLink telemetry)** is recorded on the Ground Control Station over radio (1–10 Hz). It has lower rate, but survives if the drone is lost/crashed and keeps radio `RSSI`, noise floor, ECC fixes, and dropped packet counts.

**Interesting findings from the two stored logs:**
- **`log171.bin` (Onboard Quadcopter Log):** Turned out to be a real crash log. The drone flew fine in `LOITER`, then switched to `ACRO` (`t=217s`). At `t=238.7s` the pilot pushed full pitch stick for a flip too close to the ground without cutting throttle, hit the ground upside down (`4.8G`, `Roll ~ 180°`), triggered `ERR[EKFCHECK]` (`Alt` went to `-15.3m` underground), and **Motor 2 stayed maxed at `1853 PWM` for 13 seconds** while inverted because the drone was never disarmed. I also pulled unusual hardware metrics from it: SoC-detrended battery internal resistance (`22.3 mOhm` / `5.6 mOhm/cell` via `V = V0 - a*mAh - R_int*I`), a `+64 us` hover motor split (`M1/M2` CCW diagonal vs. `M3/M4` CW diagonal, indicating yaw torque bias or CG shift), `IMU3` heating `+16.3°C` (3x faster than `IMU1/2`), and a `64.6 ms` main-loop stall from SD card writes.
- **`flight.tlog` (GCS Telemetry Log):** Covered 40.7 minutes and 11 flights. Showed 34 `PreArm: Need 3D Fix` rejections, `2.4%` MAVLink packet loss, a beta-firmware `SYS_STATUS.load` overflow (`2611%`), and an operator re-arming *after* a `Low Battery!` alert — pulling `56.4A` and dropping a 3S battery to **`8.48V` (`2.83V/cell`)**, which permanently damages cells and risks ESC brownout.

### Step 2: RTSP Stream Simulation & Broken-Stream Analyzer (`rtsp_testing/`)

I wanted to stream `rtsp/test_footage.mov` over RTSP and catch video errors in real time, and hit three technical hurdles along the way:

1. **Difficulty — Raw 8K Cinema Footage (`prepare_proxy.py`):**
   `test_footage.mov` is a 12.2 GB DJI Inspire 3 file in **8192x3424 60fps 16-bit Linear Bayer ProRes RAW (`3.23 Gbps`)**. Standard FFmpeg and OpenCV stopped after 2 frames because DJI pads each `prrf` frame to 512-byte SSD sectors. Also, raw linear sensor data looks almost black (`mean Y < 12`, causing false black-frame alerts) and decodes at `0.64x` speed on CPU (causing fake lag).
   - **Fix:** Wrote `prepare_proxy.py` to strip the sector padding on the fly, apply white-balance + gamma grading, and cache a streamable `1280x536 @ 30fps` (`4 Mbps`) H.264 proxy (`clean_proxy.mp4`) plus a fault-injected reel (`chaos_proxy.mp4`).
2. **Difficulty — True RTSP Server & `cv2.VideoCapture` Blind Spots (`rtsp_simulator.py`, `rtsp_analyzer.py`):**
   FFmpeg alone cannot act as a pull RTSP server, and plain `cv2.VideoCapture` decodes straight to pixels — hiding real wire bitrate, RTP packet loss, decoder macroblock errors, and network stalls when `read()` blocks.
   - **Fix:** Built a lightweight Python RTSP/1.0 + RFC-6184 RTP server (`rtsp_simulator.py`) that also injects live network stalls (`+850 ms` lag) and `22%` RTP packet drops. In `rtsp_analyzer.py`, I combined 3 layers on one RTSP connection: a Python RTP wire probe (bitrate, sequence loss, jitter, lag, stall watchdog) → low-delay FFmpeg decoder (bitstream MB errors) → OpenCV pixel metrics (stuck frame, black/gray frame, 8x8 grid blockiness ratio `R_block`, blur, overexposure).
3. **Difficulty — Calm Drone Hover vs. Stuck Picture:**
   On the clean Arctic harbor clip, the drone hovers very steadily over calm water (`MAD ~ 0.22`), which initially triggered false `FROZEN_FRAME` alerts, and mid-GOP stream joins caused brief gray frames.
   - **Fix:** Synced decoding on the first IDR keyframe and separated hover from real freezes (`MAD < 0.08` and `< 0.02%` changed pixels). Clean baseline runs now produce **0 false alarms**, while chaos mode catches every injected visual, codec, and network fault with JSONL logs, snapshots, and a dashboard.

### Step 3: ISR Gimbal QA (`ISR_GIMBAL_TEST_PLAN.md`, `gimbal_qa/`) & 240fps Latency Stand (`latency_bench/`)

- **1-Page ISR Gimbal Test Plan (`ISR_GIMBAL_TEST_PLAN.md`):** Wrote a practical hardware/flight checklist covering power sag under full throttle, vibration/CRC checks, Day ↔ IR-cut switching & mechanical stickiness, Thermal FFC shutter freezes, joystick slew response, stabilization on sharp `±35°` banks, and Laser Rangefinder (LRF) accuracy, boresight alignment, eye-safety lock, and target GPS projection.
- **Gimbal Telemetry + Video Horizon Verification (`gimbal_qa/analyze_gimbal.py`):**
  - Decoded the hidden `djmd` Protobuf metadata track inside `rtsp/test_footage.mov` (`1,944` frames): the Inspire 3 airframe banked up to `-11.5°` (`-10.2°` mean) into Arctic crosswind while the Zenmuse X9-8K gimbal held `0.001°` IMU Roll RMS, and an independent OpenCV sea-horizon detector confirmed **`0.08°` optical jitter** with `2.8 ms` camera-to-gimbal timestamp skew.
  - Audited `MOUNT_STATUS` in `logs/flight.tlog` and caught unphysical `+174.5° / -191.7°` gimbal angles from a misconfigured `MNT_TYPE`.
  - Automated bench verifiers for joystick deadtime (`< 80 ms`), `±35°` roll torque-clip slip, jammed IR-cut pink cast (CIE Lab `a*` shift), and LRF slant-range target GPS projection (`< 5 m` CEP).
- **Automated 240fps Glass-to-Glass Latency Bench (`latency_bench/measure_latency.py`):**
  - Instead of fragile digit OCR that breaks on motion blur or compression, I paired human-readable `SS.mmm` digits with a **28-bit binary optical cell grid + 4-bit CRC** and 4 green corner fiducials.
  - OpenCV auto-locates both screens (Source Monitor + GCS Tablet), unwarps perspective via homography, rejects torn LCD mid-refresh frames (~12% of 240fps frames), and gates firmware builds against a `120 ms` P95 SLA.

---

## Conclusions Made So Far

- **Symptoms on screen are ambiguous without lower-level data:** A frozen or blocky video feed can come from camera power sag, CSI cable vibration, encoder overload, or RF antenna shadowing. Combining wire-level RTP stats with pixel-level CV already separates network drops from camera/encoder freezes.
- **Logs reveal mechanical and electrical health early:** Even when a flight looks "okay", checking motor PWM spread, `dV/dI` internal resistance, IMU temperature spread, and `Vcc` ripple catches hardware problems before a crash happens.

---

## Planned Next Steps

1. **Fuse Flight Telemetry with Video QA on a Shared Timeline:**
   - Cross-check `ATT.Roll/Pitch` against video horizon tilt to test gimbal stabilization under sharp maneuvers.
   - Compare `IMU.Gyr` against video optical flow to catch silent encoder freezes during flight.
   - Correlate `CURR` / `POWR.Vcc` spikes with `BLACK_FRAME` / camera resets (power sag & EMI check), `VIBE` / `RCOU` with blur/"jello", and `GPS` + `Yaw` + `RSSI` with `RTP_PACKET_LOSS` / `LOW_BITRATE` (antenna shadowing map).
2. **Harden Physical Lab & Modern UAV Protocol Support:**
   - Upgrade `latency_bench` fiducials from HSV green squares to **ArUco / AprilTag** markers with per-card white/black dynamic exposure calibration.
   - Extend `rtsp_analyzer` to support **UDP RTP/MPEG-TS**, **H.265/HEVC (RFC 7798)**, RTSP Digest auth, and `GET_PARAMETER`/RTCP keepalives for real tactical gimbals.
   - Add **PX4 `.ulg` (ULog)** parsing alongside ArduPilot 4.x (`TimeUS` / `BAT` / `XKF4`) and commit compact CI regression fixtures + GitHub Actions workflow.
