# ISR Gimbal (EO/IR + LRF) — 1-Page Hardware & Integration Test Plan

**Scope:** Bench + flight acceptance checklist for a 3-axis stabilized ISR Gimbal with Day (EO) camera, Night/Thermal (IR) channel, joystick/MAVLink control, and Laser Rangefinder (LRF).

---

## 1. Pre-Flight Bench vs. Flight Physics Sanity

| ID | Check | How to Test | Pass Criteria | Common Hardware Root Cause on Fail |
| :--- | :--- | :--- | :--- | :--- |
| **PHY-01** | **Power Rail Sag (Full Throttle)** | Log gimbal input voltage (`VServo` / BEC rail) while ramping motors to 80–100% load on bench/tether; switch EO↔IR + fire LRF simultaneously. | Rail stays within spec (e.g. `12V ±5%` or `5.0V ≥4.8V`), **0 reboots / black frames**. | Undersized BEC, shared power rail with servos/motors, thin power harness. |
| **PHY-02** | **Vibration & Bus Integrity** | Inspect UART/I2C/CAN gimbal link counters and video during motor RPM sweep (`1200–1900 PWM`). | **0 CRC/framing errors**, no MIPI-CSI line noise, no "jello" at max optical zoom. | Loose JST/FPC ribbon, worn damper balls, motor wire EMI near camera cable. |

---

## 2. Day / Night / Thermal (EO / IR) Mode Switching

| ID | Check | How to Test | Pass Criteria | Common Hardware Root Cause on Fail |
| :--- | :--- | :--- | :--- | :--- |
| **OPT-01** | **Day ↔ IR Mode Switch Latency** | Toggle EO → IR (and IR-cut filter Day → Night) 20 times via GCS; record RTSP stream. | Clean switch in **`< 500 ms`**, RTSP stream stays connected (no SPS/PPS decoder crash). | Encoder stream reset on resolution mismatch between EO and IR sensors. |
| **OPT-02** | **IR-Cut Mechanical Stickiness** | Cycle IR-cut solenoid while shaking/tilting gimbal (`±30°`); check daylight image Lab `a*` color channel. | Neutral color in Day mode (`Δa* < 6`, **no pink/magenta cast**); full IR sensitivity in Night mode. | Mechanical IR-cut blade jammed halfway under G-load or cold temperature. |
| **OPT-03** | **Thermal FFC / NUC Shutter** | Run LWIR stream for 10 min across cold/hot scene changes; log `FFC` status flag + frame freeze time. | Brief NUC pause **`≤ 450 ms`**, `FFC` telemetry flag asserted (so Video QA suppresses false freeze alert). | Unflagged shutter stall or defective NUC shutter solenoid. |
| **OPT-04** | **Auto-Exposure / Glare Recovery** | Point Night/EO camera from dark target into bright flashlight/sun, then back to dark target. | Recovery to usable contrast **`< 1.0 s`**, no sensor lockup or stuck white/black output. | Broken AE/AGC loop or bloom latch on CMOS/microbolometer. |

---

## 3. Joystick & Command Slew Response

| ID | Check | How to Test | Pass Criteria | Common Hardware Root Cause on Fail |
| :--- | :--- | :--- | :--- | :--- |
| **SLW-01** | **Stick-to-Motion Latency** | Step-input joystick / `MOUNT_CONTROL` (`0 → 50%` pitch/yaw); timestamp command vs first `MOUNT_STATUS` & optical flow change. | End-to-end command deadtime **`< 80 ms`** (wired) / **`< 150 ms`** (radio). | UART baudrate bottleneck, heavy stick input smoothing filter, MAVLink queue lag. |
| **SLW-02** | **Zoom-Proportional Speed** | Deflect stick `25%` at `1x` wide zoom vs `20x–30x` narrow optical zoom. | Angular slew rate scales down smoothly with zoom; no jerky micro-steps or deadzone jumps. | Missing focal-length scaling in gimbal rate controller; high encoder cogging. |
| **SLW-03** | **Step Overshoot & End-Stops** | Full-speed slew (`100%` stick) to sudden release (`0%`), and slew into Pitch/Yaw mechanical limits (`-90°` nadir to `+25°`). | Overshoot **`< 3%`**, settles in **`< 250 ms`**, soft-stop decelerates cleanly without motor current spike. | Bad gimbal PID D/I gains or missing soft-limit angles. |
| **SLW-04** | **Center / Nadir Repeatability** | Command `Center (0°, 0°)` and `Nadir (-90°, 0°)` 10 times after random slews. | Returns within **`±0.2°`** of reference reticle target. | Encoder slip on motor shaft or IMU yaw drift. |

---

## 4. Stabilization Under Sharp Airframe Roll / Pitch

| ID | Check | How to Test | Pass Criteria | Common Hardware Root Cause on Fail |
| :--- | :--- | :--- | :--- | :--- |
| **STB-01** | **Sharp Roll/Pitch Bank (`±35°`)** | Rock drone rig rapidly (`±35°` Roll/Pitch at `60–90 °/s`) while locked on a distant horizon/target; compare `ATT.Roll` vs CV horizon angle. | Visual horizon error **`< 0.5°` RMS** (`< 1.0°` peak); zero correlation between `ATT.Roll` and video tilt. | Gimbal motor torque saturation, unbalanced camera CG, low IMU loop rate. |
| **STB-02** | **Nadir Gimbal-Lock Handling** | Pitch gimbal straight down (`-85°..-90°`) while yawing and rolling the airframe. | Smooth yaw/roll transition without violent `180°` pan whip or horizon flip. | Singularity in Euler controller near `-90°` pitch. |

---

## 5. Laser Rangefinder (LRF) & Target Geolocation

| ID | Check | How to Test | Pass Criteria | Common Hardware Root Cause on Fail |
| :--- | :--- | :--- | :--- | :--- |
| **LRF-01** | **Range Accuracy (Short/Mid/Long)** | Measure surveyed flat walls/targets at `50 m`, `250 m`, and `1000 m` (10 pulses each). | Within **`±1.0 m`** (or `±0.2%`), consistent valid-return rate **`≥ 95%`**. | Timing calibration offset or dirty LRF receiver aperture. |
| **LRF-02** | **EO / IR Boresight Alignment** | Aim crosshair on narrow pole (`0.5 m` wide) at `200 m` against distant background (`>500 m`); fire LRF in both EO and IR views. | LRF reads `200 m` (hits pole, not background) when centered in **both** EO and IR reticles (`< 0.5 mrad` offset). | Mechanical misalignment between LRF laser axis and EO/IR optical axes. |
| **LRF-03** | **Edge Returns & Eye-Safety Lock** | Fire through window/light rain/water angle; attempt to fire LRF while drone `ARMED == False` on bench (without override). | Rejects `< 5 m` canopy/rain scatter (`first/last return` logic); **laser hardware-inhibited when disarmed**. | Missing minimum-range gate; broken safety interlock logic. |
| **LRF-04** | **Target GPS Projection & KLV** | Compare KLV (`MISB ST 0601` / telemetry) computed target `(Lat, Lon, Alt)` against surveyed ground point at `45°` slant angle. | Computed target coordinates within **`≤ 3–5 m` CEP**; KLV-to-video timestamp skew **`< 50 ms`**. | Compass heading error, wrong NED/body rotation sign, or KLV mux delay. |
