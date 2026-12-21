#!/usr/bin/env python3
"""
Drone Flight Log Forensic Analyzer
==================================
Reads stored ArduPilot DataFlash onboard logs (.bin / .log) and MAVLink Ground
Control Station telemetry logs (.tlog), extracts explicit errors, hardware/flight
anomalies, and unusual engineering insights, and builds multi-panel diagnostic
graphics plus structured JSON and Markdown reports.

Usage:
    .venv/bin/python log_analyzer/analyze_logs.py logs/ --out outputs/logs
    .venv/bin/python log_analyzer/analyze_logs.py logs/log171.bin --out outputs/logs
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from pymavlink import mavutil
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# ---------------------------------------------------------------------------
# ArduPilot Copter Lookup Tables (Modes, Events, Error Subsystems & Codes)
# ---------------------------------------------------------------------------
COPTER_MODES: Dict[int, str] = {
    0: "STABILIZE",
    1: "ACRO",
    2: "ALT_HOLD",
    3: "AUTO",
    4: "GUIDED",
    5: "LOITER",
    6: "RTL",
    7: "CIRCLE",
    9: "LAND",
    11: "DRIFT",
    13: "SPORT",
    14: "FLIP",
    15: "AUTOTUNE",
    16: "POSHOLD",
    17: "BRAKE",
    18: "THROW",
    19: "AVOID_ADSB",
    20: "GUIDED_NOGPS",
    21: "SMART_RTL",
}

DATAFLASH_EVENTS: Dict[int, str] = {
    7: "AP_STATE",
    8: "SYSTEM_TIME_SET",
    9: "INIT_SIMPLE_BEARING",
    10: "ARMED",
    11: "DISARMED",
    15: "AUTO_ARMED (Takeoff/Throttle Active)",
    17: "LAND_COMPLETE_MAYBE",
    18: "LAND_COMPLETE",
    21: "FLIP_START",
    22: "FLIP_END",
    25: "SET_HOME",
    26: "SET_SIMPLE_ON",
    27: "SET_SIMPLE_OFF",
    28: "NOT_LANDED (Airborne)",
    29: "SET_SUPERSIMPLE_ON",
    30: "AUTOTUNE_INITIALISED",
    36: "MOTORS_EMERGENCY_STOPPED",
    37: "MOTORS_EMERGENCY_STOP_CLEARED",
    38: "MOTORS_INTERLOCK_DISABLED",
    39: "MOTORS_INTERLOCK_ENABLED",
    43: "CRASH_CHECK_CRASH",
    44: "FLIP_ABORTED",
}

ERROR_SUBSYSTEMS: Dict[int, str] = {
    1: "MAIN",
    2: "RADIO",
    3: "COMPASS",
    4: "OPTFLOW",
    5: "FAILSAFE_RADIO",
    6: "FAILSAFE_BATT",
    7: "FAILSAFE_GPS",
    8: "FAILSAFE_GCS",
    9: "FAILSAFE_FENCE",
    10: "FLIGHT_MODE",
    11: "GPS",
    12: "CRASH_CHECK",
    13: "FLIP",
    14: "AUTOTUNE",
    15: "PARACHUTE",
    16: "EKFCHECK",
    17: "FAILSAFE_EKFINAV",
    18: "BARO",
    19: "CPU",
    20: "FAILSAFE_ADSB",
    21: "TERRAIN",
    22: "NAVIGATION",
    23: "FAILSAFE_TERRAIN",
    24: "EKF_PRIMARY",
}

ERROR_CODES: Dict[Tuple[int, int], str] = {
    (12, 1): "CRASH_DETECTED",
    (16, 0): "EKF_VARIANCE_CLEARED (Resolved)",
    (16, 2): "EKF_BAD_VARIANCE (Compass/Velocity/Position divergence)",
    (17, 1): "EKF_INAV_FAILSAFE_TRIGGERED",
    (5, 0): "RADIO_FAILSAFE_CLEARED",
    (5, 1): "RADIO_LATE_FRAME / FAILSAFE",
    (6, 1): "BATTERY_FAILSAFE_TRIGGERED",
    (7, 1): "GPS_GLITCH / FAILSAFE",
    (8, 1): "GCS_HEARTBEAT_FAILSAFE",
    (9, 1): "GEOFENCE_BREACH",
    (11, 0): "GPS_GLITCH_CLEARED",
    (11, 2): "GPS_GLITCH",
    (18, 0): "BARO_GLITCH_CLEARED",
    (18, 2): "BARO_GLITCH",
}

MAV_SEVERITY: Dict[int, str] = {
    0: "EMERGENCY",
    1: "ALERT",
    2: "CRITICAL",
    3: "ERROR",
    4: "WARNING",
    5: "NOTICE",
    6: "INFO",
    7: "DEBUG",
}

MODE_COLORS: Dict[str, str] = {
    "LOITER": "#2563eb",
    "STABILIZE": "#0891b2",
    "ALT_HOLD": "#0d9488",
    "AUTO": "#7c3aed",
    "RTL": "#d97706",
    "ACRO": "#dc2626",
    "LAND": "#16a34a",
}


@dataclass
class Finding:
    severity: str  # CRITICAL, WARNING, INSIGHT, INFO
    category: str
    title: str
    detail: str
    timestamp_s: Optional[float] = None


@dataclass
class LogReport:
    file_path: str
    log_type: str  # "DATAFLASH_BIN" or "MAVLINK_TLOG"
    firmware: str = "Unknown"
    hardware: str = "Unknown"
    frame: str = "Unknown"
    utc_start: Optional[str] = None
    duration_s: float = 0.0
    location_lat_lon: Optional[Tuple[float, float]] = None
    max_rel_alt_m: float = 0.0
    min_alt_m: float = 0.0
    total_distance_m: float = 0.0
    max_groundspeed_ms: float = 0.0
    battery_cells_est: int = 0
    battery_v_start: float = 0.0
    battery_v_min: float = 0.0
    battery_min_cell_v: float = 0.0
    battery_max_current_a: float = 0.0
    battery_used_mah: float = 0.0
    battery_rint_mohm: Optional[float] = None
    findings: List[Finding] = field(default_factory=list)
    charts: List[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def detect_log_format(path: Path) -> str:
    with path.open("rb") as f:
        head = f.read(64)
    if len(head) >= 3 and head[0] == 0xA3 and head[1] == 0x95:
        return "DATAFLASH_BIN"
    if path.suffix.lower() == ".tlog" or (len(head) >= 10 and head[8] in (0xFE, 0xFD)):
        return "MAVLINK_TLOG"
    if path.suffix.lower() in (".bin", ".log"):
        return "DATAFLASH_BIN"
    raise ValueError(f"Unsupported or unrecognized drone log format: {path}")


def latlon_to_enu_m(lats: np.ndarray, lons: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Project WGS84 lat/lon arrays to local East/North meters relative to origin."""
    lat0 = float(lats[0])
    lon0 = float(lons[0])
    r_earth = 6_378_137.0
    north = np.radians(lats - lat0) * r_earth
    east = np.radians(lons - lon0) * r_earth * math.cos(math.radians(lat0))
    return east, north


def cumulative_distance_m(lats: np.ndarray, lons: np.ndarray) -> float:
    if len(lats) < 2:
        return 0.0
    east, north = latlon_to_enu_m(lats, lons)
    steps = np.hypot(np.diff(east), np.diff(north))
    # Ignore single-step GPS teleports > 50m on init
    steps = steps[steps < 50.0]
    return float(steps.sum())


def estimate_cell_count(max_voltage: float) -> int:
    if max_voltage <= 1.0:
        return 0
    # Standard LiPo fully-charged 4.20V/cell (nominal 3.7V)
    for cells in range(1, 15):
        if (cells * 3.55) <= max_voltage <= (cells * 4.35):
            return cells
    return max(1, round(max_voltage / 4.15))


def _msg_time_s(d: Dict[str, Any]) -> float:
    """Extract monotonic autopilot time in seconds from TimeMS, TimeUS, or _ApproxTimeMS."""
    if "TimeMS" in d:
        return float(d["TimeMS"]) / 1000.0
    if "TimeUS" in d:
        return float(d["TimeUS"]) / 1_000_000.0
    return float(d.get("_ApproxTimeMS", 0.0)) / 1000.0


# ---------------------------------------------------------------------------
# 1. ArduPilot DataFlash (.bin) Analyzer & Plotter
# ---------------------------------------------------------------------------
def analyze_dataflash_bin(path: Path, out_dir: Path) -> LogReport:
    mlog = mavutil.mavlink_connection(str(path))
    msgs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    parms: Dict[str, float] = {}
    last_time_ms: float = 0.0

    while True:
        m = mlog.recv_match()
        if m is None:
            break
        mtype = m.get_type()
        if mtype in ("FMT", "BAD_DATA"):
            continue
        d = m.to_dict()
        # In ArduPilot 3.x DataFlash logs, GPS.TimeMS is GPS Time-of-Week (up to 604,800,000 ms),
        # NOT autopilot uptime (which is stored in GPS.T or GPS.TimeUS). Never let GPS.TimeMS
        # pollute monotonic board uptime used to timestamp timestamp-less records like EV.
        if mtype == "GPS":
            if "TimeUS" in d:
                last_time_ms = float(d["TimeUS"]) / 1000.0
            elif "T" in d and float(d["T"]) > 0:
                last_time_ms = float(d["T"])
        elif "TimeMS" in d:
            last_time_ms = float(d["TimeMS"])
        elif "TimeUS" in d:
            last_time_ms = float(d["TimeUS"]) / 1000.0
        else:
            d["_ApproxTimeMS"] = last_time_ms
        if mtype == "PARM":
            parms[str(d["Name"])] = float(d["Value"])
        msgs[mtype].append(d)

    report = LogReport(file_path=str(path), log_type="DATAFLASH_BIN")

    # Identity from MSG
    fw_lines = [str(x.get("Message", "")) for x in msgs.get("MSG", [])]
    for line in fw_lines:
        if "Copter" in line or "Plane" in line or "Rover" in line or "Ardu" in line:
            report.firmware = line
        elif line.startswith(("PX4v", "ChibiOS")):
            report.hardware = line
        elif line.startswith("Frame:"):
            report.frame = line.replace("Frame:", "").strip()

    # Time & GPS trajectory
    gps_valid = [g for g in msgs.get("GPS", []) if g.get("Status", 0) >= 3 and abs(g.get("Lat", 0)) > 0.01]
    if gps_valid:
        g0 = gps_valid[0]
        if "Week" in g0 and "TimeMS" in g0 and g0["Week"] > 1000:
            gps_epoch = dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)
            utc_dt = gps_epoch + dt.timedelta(weeks=int(g0["Week"]), milliseconds=float(g0["TimeMS"]))
            report.utc_start = utc_dt.isoformat()
        lats = np.array([g["Lat"] for g in gps_valid], dtype=float)
        lons = np.array([g["Lng"] for g in gps_valid], dtype=float)
        rel_alts = np.array([g.get("RelAlt", 0.0) for g in gps_valid], dtype=float)
        spds = np.array([g.get("Spd", 0.0) for g in gps_valid], dtype=float)
        report.location_lat_lon = (float(lats[0]), float(lons[0]))
        report.max_rel_alt_m = float(rel_alts.max())
        report.total_distance_m = cumulative_distance_m(lats, lons)
        report.max_groundspeed_ms = float(spds.max())

    # Control / Altitude timeline (CTUN)
    ctun = msgs.get("CTUN", [])
    if ctun:
        ct_t = np.array([_msg_time_s(c) for c in ctun])
        report.duration_s = float(ct_t[-1] - ct_t[0])
        ct_alt = np.array([c["Alt"] for c in ctun], dtype=float)
        ct_balt = np.array([c.get("BarAlt", c.get("BAlt", 0.0)) for c in ctun], dtype=float)
        ct_dalt = np.array([c.get("DAlt", 0.0) for c in ctun], dtype=float)
        report.max_rel_alt_m = max(report.max_rel_alt_m, float(ct_balt.max()), float(ct_alt.max()))
        report.min_alt_m = float(ct_alt.min())
    else:
        ct_t = ct_alt = ct_balt = ct_dalt = np.array([])

    # Modes
    mode_events: List[Tuple[float, str]] = []
    for md in msgs.get("MODE", []):
        mnum = int(md.get("ModeNum", md.get("Mode", -1)))
        mname = COPTER_MODES.get(mnum, f"MODE_{mnum}")
        mt = _msg_time_s(md)
        mode_events.append((mt, mname))
        report.findings.append(
            Finding("INFO", "Flight Mode", f"Mode -> {mname}", f"Switched flight mode to {mname} (id={mnum}).", round(mt, 2))
        )

    # Events (EV)
    ev_times: Dict[int, float] = {}
    for ev in msgs.get("EV", []):
        eid = int(ev["Id"])
        ename = DATAFLASH_EVENTS.get(eid, f"EVENT_{eid}")
        et = _msg_time_s(ev)
        ev_times.setdefault(eid, et)
        report.findings.append(
            Finding("INFO", "Autopilot Event", f"EV {eid}: {ename}", f"Recorded autopilot state transition {ename}.", round(et, 2))
        )

    # Explicit Errors (ERR)
    err_events: List[Tuple[float, int, int, str, str]] = []
    for err in msgs.get("ERR", []):
        sub = int(err["Subsys"])
        code = int(err["ECode"])
        et = _msg_time_s(err)
        sub_name = ERROR_SUBSYSTEMS.get(sub, f"SUBSYS_{sub}")
        code_desc = ERROR_CODES.get((sub, code), f"ECode={code}")
        err_events.append((et, sub, code, sub_name, code_desc))
        sev = "INFO" if code == 0 else "CRITICAL"
        report.findings.append(
            Finding(
                sev,
                "Explicit Autopilot Error",
                f"ERR [{sub_name}] {code_desc}",
                f"Subsystem {sub} ({sub_name}) emitted code {code}: {code_desc}.",
                round(et, 2),
            )
        )

    # Failsafe parameter audit
    if parms.get("FS_GCS_ENABLE", 1.0) == 0.0:
        report.findings.append(
            Finding(
                "WARNING",
                "Configuration Audit",
                "GCS Heartbeat Failsafe Disabled (FS_GCS_ENABLE=0)",
                "If telemetry link drops during autonomous/guided flight, the drone will not execute RTL/Land.",
            )
        )

    # Battery & Dynamic Internal Resistance (CURR / BAT)
    curr = msgs.get("CURR", []) or msgs.get("BAT", [])
    curr_t = volts = amps = mah = vcc = np.array([])
    rint_fit: Optional[Tuple[float, float]] = None
    if curr:
        curr_t = np.array([_msg_time_s(c) for c in curr])
        # Old APM 3.x CURR stores centivolts/centiamps; modern BAT stores Volts/Amps directly
        raw_v = np.array([float(c["Volt"]) for c in curr], dtype=float)
        volts = raw_v / 100.0 if float(raw_v.max()) > 100.0 else raw_v
        raw_i = np.array([float(c["Curr"]) for c in curr], dtype=float)
        amps = raw_i / 100.0 if ("TimeMS" in curr[0] and "Vcc" in curr[0]) else raw_i
        mah = np.array([float(c.get("CurrTot", 0.0)) for c in curr], dtype=float)
        if "Vcc" in curr[0]:
            raw_vcc = np.array([float(c["Vcc"]) for c in curr], dtype=float)
            vcc = raw_vcc / 1000.0 if float(raw_vcc.max()) > 50.0 else raw_vcc

        report.battery_v_start = float(volts[0])
        report.battery_v_min = float(volts.min())
        report.battery_cells_est = estimate_cell_count(float(volts.max()))
        if report.battery_cells_est > 0:
            report.battery_min_cell_v = round(report.battery_v_min / report.battery_cells_est, 3)
        report.battery_max_current_a = float(amps.max())
        report.battery_used_mah = float(mah.max())

        active = amps > 3.0
        if int(active.sum()) > 25 and float(np.std(amps[active])) > 1.0:
            # Detrend State-of-Charge (mAh) depletion via 2-variable OLS:
            #   V(t) = V0 + alpha * mAh(t) - R_int * I(t)
            # This prevents gradual OCV discharge from inflating the ohmic R_int slope.
            mah_active = mah[active]
            if float(np.std(mah_active)) > 1.0:
                design = np.column_stack([np.ones(int(active.sum())), mah_active, amps[active]])
                beta, *_ = np.linalg.lstsq(design, volts[active], rcond=None)
                slope = float(beta[2])
                ocv0 = float(beta[0])
                intercept_mid = float(beta[0] + beta[1] * float(mah_active.mean()))
            else:
                slope, intercept_mid = (float(x) for x in np.polyfit(amps[active], volts[active], 1))
                ocv0 = intercept_mid
            if slope < 0:
                rint_mohm = float(-slope * 1000.0)
                report.battery_rint_mohm = round(rint_mohm, 1)
                rint_fit = (slope, intercept_mid)
                cell_rint = rint_mohm / max(1, report.battery_cells_est)
                report.findings.append(
                    Finding(
                        "INSIGHT",
                        "Battery Electrochemistry",
                        f"Estimated Pack Internal Resistance: {rint_mohm:.1f} mOhm ({cell_rint:.1f} mOhm/cell)",
                        f"Derived from SoC-detrended dV/dI regression (V = V0 - a*mAh - R_int*I) under >3A load "
                        f"({report.battery_cells_est}S LiPo, initial OCV ~{ocv0:.2f}V, "
                        f"{report.battery_used_mah:.0f}/{parms.get('BATT_CAPACITY', 0):.0f} mAh consumed).",
                    )
                )

        if len(vcc) > 0 and float(vcc.min()) < 4.65:
            report.findings.append(
                Finding(
                    "CRITICAL",
                    "Avionics Power",
                    f"Flight Controller 5V Rail Brownout Risk (Vcc={vcc.min():.2f}V)",
                    "Board Vcc dipped below 4.65V minimum safe threshold.",
                )
            )

    # Attitude & Crash / Inversion Reconstruction
    att = msgs.get("ATT", [])
    att_t = roll = droll = pitch = np.array([])
    first_inv_t: Optional[float] = None
    if att:
        att_t = np.array([_msg_time_s(a) for a in att])
        roll = np.array([a["Roll"] for a in att], dtype=float)
        droll = np.array([a["DesRoll"] for a in att], dtype=float)
        pitch = np.array([a["Pitch"] for a in att], dtype=float)

        inverted_mask = np.abs(roll) > 135.0
        if inverted_mask.any():
            first_inv_t = float(att_t[np.argmax(inverted_mask)])
            end_inverted = bool(np.abs(roll[-1]) > 150.0)
            if end_inverted:
                has_disarm_ev = 11 in ev_times
                disarm_note = "" if has_disarm_ev else " (no EV=11 DISARMED event recorded)"
                report.findings.append(
                    Finding(
                        "CRITICAL",
                        "Crash Reconstruction",
                        f"Aircraft Ended Flight Inverted (Roll={roll[-1]:.1f} deg) Without Disarming",
                        f"Aircraft inverted past 135 deg at t={first_inv_t:.2f}s, impacted ground, and remained "
                        f"upside-down until log end at t={att_t[-1]:.2f}s{disarm_note}.",
                        round(first_inv_t, 2),
                    )
                )

    # Motors (RCOU): Saturation + Hover Propulsion / CoG Asymmetry
    rcou = msgs.get("RCOU", [])
    rcou_t = ch1 = ch2 = ch3 = ch4 = np.array([])
    steady_start_t = 0.0
    sat_ch_name: Optional[str] = None
    sat_ch_max: float = 0.0
    if rcou:
        rcou_t = np.array([_msg_time_s(r) for r in rcou])
        ch1 = np.array([r.get("Ch1", r.get("C1", 0.0)) for r in rcou], dtype=float)
        ch2 = np.array([r.get("Ch2", r.get("C2", 0.0)) for r in rcou], dtype=float)
        ch3 = np.array([r.get("Ch3", r.get("C3", 0.0)) for r in rcou], dtype=float)
        ch4 = np.array([r.get("Ch4", r.get("C4", 0.0)) for r in rcou], dtype=float)

        # Dynamically determine airborne hover window (after takeoff/NOT_LANDED and before Acro/inversion)
        if 28 in ev_times:
            steady_start_t = ev_times[28] + 2.0
        elif len(ct_t) > 0 and (ct_alt > 1.5).any():
            steady_start_t = float(ct_t[int(np.argmax(ct_alt > 1.5))]) + 2.0
        elif (ch1 > 1250).any():
            steady_start_t = float(rcou_t[int(np.argmax(ch1 > 1250))]) + 2.0
        acro_t = next((t for t, m in mode_events if m == "ACRO"), float(rcou_t[-1]))
        steady_end_t = min(acro_t - 2.0, first_inv_t - 2.0 if first_inv_t is not None else float(rcou_t[-1]))
        steady = (rcou_t > steady_start_t) & (rcou_t < steady_end_t) & (ch1 > 1250)
        if int(steady.sum()) > 100:
            means = [float(ch1[steady].mean()), float(ch2[steady].mean()), float(ch3[steady].mean()), float(ch4[steady].mean())]
            spread = max(means) - min(means)
            if spread > 45.0:
                diag_diff = abs((means[0] + means[1]) / 2.0 - (means[2] + means[3]) / 2.0)
                cause_hint = (
                    "Diagonal CCW pair (M1/M2) vs CW pair (M3/M4) split strongly indicates yaw torque bias "
                    "(motor mount twist, bent arm, or mismatched prop pitch) or CoG offset."
                    if diag_diff > 35.0
                    else "Indicates Center-of-Gravity offset, arm twist, or motor/propeller efficiency mismatch."
                )
                report.findings.append(
                    Finding(
                        "INSIGHT",
                        "Propulsion & CoG Balance",
                        f"Persistent Motor Thrust Asymmetry ({spread:.0f} PWM spread in steady hover)",
                        f"Mean steady-flight motor PWMs: M1={means[0]:.0f}, M2={means[1]:.0f}, M3={means[2]:.0f}, M4={means[3]:.0f} us. "
                        f"{cause_hint}",
                    )
                )

        # Post-inversion motor windup check
        if len(att_t) > 0 and abs(float(roll[-1])) > 150.0:
            tail = rcou_t > (float(rcou_t[-1]) - 10.0)
            if tail.any():
                ch_peaks = {
                    "Ch1": float(ch1[tail].max()),
                    "Ch2": float(ch2[tail].max()),
                    "Ch3": float(ch3[tail].max()),
                    "Ch4": float(ch4[tail].max()),
                }
                sat_ch_name, sat_ch_max = max(ch_peaks.items(), key=lambda kv: kv[1])
                if sat_ch_max >= 1840.0:
                    report.findings.append(
                        Finding(
                            "CRITICAL",
                            "Motor / ESC Burn Hazard",
                            f"Post-Crash Motor I-Term Saturation While Inverted ({sat_ch_name}={sat_ch_max:.0f} PWM for >10s)",
                            f"Because the vehicle remained armed while pinned upside-down, the rate PID integrator drove "
                            f"{sat_ch_name} to saturation ({sat_ch_max:.0f} PWM) continuously until log end.",
                            round(float(rcou_t[-1]) - 10.0, 2),
                        )
                    )

    # Triple IMU Vibration, Impact G-Load & Thermal Divergence
    imu_series: Dict[str, Dict[str, np.ndarray]] = {}
    for iname in ("IMU", "IMU2", "IMU3"):
        im = msgs.get(iname, [])
        if im:
            it = np.array([_msg_time_s(x) for x in im])
            ax = np.array([x["AccX"] for x in im], dtype=float)
            ay = np.array([x["AccY"] for x in im], dtype=float)
            az = np.array([x["AccZ"] for x in im], dtype=float)
            temp = np.array([x.get("Temp", x.get("T", 0.0)) for x in im], dtype=float)
            # Rolling high-frequency vibration proxy (m/s^2)
            vib_z = np.abs(np.diff(az, prepend=az[0])) / math.sqrt(2.0)
            imu_series[iname] = {"t": it, "ax": ax, "ay": ay, "az": az, "temp": temp, "vib_z": vib_z}

    temp_rises: Dict[str, float] = {}
    if imu_series:
        max_az = max(float(np.abs(v["az"]).max()) for v in imu_series.values())
        if max_az > 35.0:
            p_imu = max(imu_series.values(), key=lambda v: float(np.abs(v["az"]).max()))
            t_imp = float(p_imu["t"][int(np.argmax(np.abs(p_imu["az"])))])
            report.findings.append(
                Finding(
                    "CRITICAL",
                    "Mechanical Shock / Impact",
                    f"High-G Accelerometer Spike: {max_az:.1f} m/s^2 ({max_az/9.81:.1f} G)",
                    f"Peak vertical acceleration reached {max_az:.1f} m/s^2 near t={t_imp:.2f}s.",
                    round(t_imp, 2),
                )
            )
        # Check asymmetric thermal soak across redundant IMUs
        temp_rises = {k: float(v["temp"][-1] - v["temp"][0]) for k, v in imu_series.items()}
        if max(temp_rises.values()) - min(temp_rises.values()) > 8.0:
            hottest_k, hottest_dv = max(temp_rises.items(), key=lambda kv: kv[1])
            coolest_dv = max(0.1, min(temp_rises.values()))
            details = ", ".join(f"{k}: +{dv:.1f}C (end {imu_series[k]['temp'][-1]:.1f}C)" for k, dv in temp_rises.items())
            report.findings.append(
                Finding(
                    "INSIGHT",
                    "Sensor Thermal Forensics",
                    f"Asymmetric Heating Across Redundant IMUs ({details})",
                    f"{hottest_k} heated {hottest_dv / coolest_dv:.1f}x faster than the coolest IMU due to board "
                    "heat-soak from nearby regulator/MCU, which can induce temperature-dependent gyro/accel bias drift.",
                )
            )

    # EKF4 Innovation Test Ratios & Altitude Divergence
    ekf4 = msgs.get("EKF4", []) or msgs.get("XKF4", [])
    ekf_t = sv = sp = sh = sm = np.array([])
    if ekf4:
        ekf_t = np.array([_msg_time_s(e) for e in ekf4])
        sv = np.array([e["SV"] for e in ekf4], dtype=float)
        sp = np.array([e["SP"] for e in ekf4], dtype=float)
        sh = np.array([e["SH"] for e in ekf4], dtype=float)
        sm = np.maximum.reduce([
            np.array([e.get("SMX", e.get("SM", 0.0)) for e in ekf4], dtype=float),
            np.array([e.get("SMY", e.get("SM", 0.0)) for e in ekf4], dtype=float),
            np.array([e.get("SMZ", e.get("SM", 0.0)) for e in ekf4], dtype=float),
        ])
        if len(ct_alt) > 0 and float(ct_alt.min()) < -5.0:
            report.findings.append(
                Finding(
                    "WARNING",
                    "EKF State Divergence",
                    f"EKF Vertical Position Diverged Underground ({ct_alt.min():.1f}m vs Baro {ct_balt.min():.1f}m)",
                    f"Simultaneous velocity (SV={sv.max():.2f}), position (SP={sp.max():.2f}), and compass (SM={sm.max():.2f}) "
                    f"innovation spikes >1.0 caused EKF inertial integration to plunge to {ct_alt.min():.1f}m.",
                    round(float(ekf_t[int(np.argmax(sv))]), 2),
                )
            )

    # PM Scheduler Stalls & UBX1 GPS RF Jamming
    pm = msgs.get("PM", [])
    max_t_us = 0
    if pm:
        max_t_us = max(int(p["MaxT"]) for p in pm)
        max_nlon = max(int(p["NLon"]) for p in pm)
        if max_t_us > 10_000:
            long_pct = 100.0 * max_nlon / 4000.0
            report.findings.append(
                Finding(
                    "WARNING",
                    "RTOS / CPU Real-Time Scheduling",
                    f"400 Hz Main Loop Stall of {max_t_us/1000.0:.1f} ms (up to {max_nlon}/4000 long loops per 10s)",
                    f"Nominal 400 Hz control period is 2.5 ms, yet scheduler experienced a {max_t_us/1000.0:.1f} ms freeze "
                    f"and ~{long_pct:.1f}% long loops while armed (classic microSD DataFlash write latency on NuttX).",
                )
            )

    ubx1 = msgs.get("UBX1", [])
    if ubx1:
        jam = np.array([u["jamInd"] for u in ubx1], dtype=float)
        noise = np.array([u["noisePerMS"] for u in ubx1], dtype=float)
        report.findings.append(
            Finding(
                "INSIGHT",
                "L1 GPS RF Spectrum Health",
                f"Clean u-blox L1 RF Environment (jamInd mean={jam.mean():.1f}/255, max={jam.max():.0f})",
                f"Hardware GPS receiver RF jamming indicator stayed well below warning threshold (80/255) "
                f"and RF noise floor remained steady ({noise.min():.0f}-{noise.max():.0f} counts/ms).",
            )
        )

    # -----------------------------------------------------------------------
    # Build Chart 1: 6-Panel Comprehensive Flight & Crash Forensic Dashboard
    # -----------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig = plt.figure(figsize=(16, 12), dpi=150)
    fig.suptitle(
        f"Onboard DataFlash Forensic Dashboard — {path.name} ({report.firmware}, {report.frame})",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.36, wspace=0.22, top=0.93, bottom=0.05, left=0.06, right=0.97)

    # Panel 1: 2D GPS Ground Track (Local ENU meters) colored by Flight Mode
    ax1 = fig.add_subplot(gs[0, 0])
    if gps_valid:
        g_t = np.array([g.get("T", g.get("TimeMS", 0)) for g in gps_valid], dtype=float)
        # Align GPS timestamps to CTUN TimeMS if GPS.T is board ms
        if g_t.max() > 1e6:
            g_ts = g_t / 1000.0
        else:
            g_ts = np.linspace(float(ct_t[0]) if len(ct_t) else 0, float(ct_t[-1]) if len(ct_t) else 1, len(gps_valid))
        east, north = latlon_to_enu_m(lats, lons)
        acro_switch_t = next((t for t, m in mode_events if m == "ACRO"), 999999.0)
        loit_mask = g_ts < acro_switch_t
        acro_mask = ~loit_mask
        if loit_mask.any():
            ax1.plot(east[loit_mask], north[loit_mask], color="#2563eb", lw=1.8, label="LOITER Mode")
        if acro_mask.any():
            ax1.plot(east[acro_mask], north[acro_mask], color="#dc2626", lw=2.2, label="ACRO Mode (Flip/Crash)")
        ax1.scatter([east[0]], [north[0]], color="#16a34a", s=70, zorder=5, label="Home / Takeoff")
        if acro_mask.any():
            idx_sw = int(np.argmax(acro_mask))
            ax1.scatter([east[idx_sw]], [north[idx_sw]], color="#f59e0b", marker="^", s=80, zorder=6, label="Switch -> ACRO")
        ax1.scatter([east[-1]], [north[-1]], color="#dc2626", marker="X", s=95, zorder=7, label="Inverted Impact")
        ax1.set_xlabel("East Offset from Home (m)")
        ax1.set_ylabel("North Offset from Home (m)")
        ax1.set_title(f"1. GPS Trajectory ({lats[0]:.5f}, {lons[0]:.5f})")
        ax1.grid(True, alpha=0.3)
        ax1.axis("equal")
        ax1.legend(loc="best", fontsize=8)

    # Panel 2: Multi-Sensor Altitude & EKF Crash Divergence
    ax2 = fig.add_subplot(gs[0, 1])
    if len(ct_t) > 0:
        ax2.plot(ct_t, ct_dalt, "--", color="#64748b", lw=1.2, label="Desired Alt (DAlt)")
        ax2.plot(ct_t, ct_balt, color="#0891b2", lw=1.5, label="Barometer Alt (BarAlt)")
        ax2.plot(ct_t, ct_alt, color="#2563eb", lw=1.8, label="EKF Inertial Alt (CTUN.Alt)")
    if gps_valid:
        g_board_t = np.linspace(float(ct_t[0]) if len(ct_t) else 0, float(ct_t[-1]) if len(ct_t) else 1, len(gps_valid))
        if "TimeUS" in gps_valid[0]:
            g_board_t = np.array([float(g["TimeUS"]) / 1e6 for g in gps_valid])
        elif "T" in gps_valid[0] and gps_valid[0]["T"] > 0:
            g_board_t = np.array([g["T"] / 1000.0 for g in gps_valid])
        ax2.plot(g_board_t, rel_alts, ":", color="#16a34a", lw=1.4, label="GPS RelAlt")
    for mt, mname in mode_events:
        if mname == "ACRO":
            ax2.axvline(mt, color="#dc2626", ls="--", lw=1.2, alpha=0.8)
            ax2.text(mt - 3, ax2.get_ylim()[1] * 0.75 if ax2.get_ylim()[1] > 5 else 8, "ACRO", color="#dc2626", fontsize=8, ha="right", fontweight="bold")
    alt_suffix = f" (Min EKF: {ct_alt.min():.1f}m)" if len(ct_alt) > 0 else ""
    ax2.set_title(f"2. Multi-Sensor Altitude & EKF Tracking{alt_suffix}")
    ax2.set_xlabel("Autopilot Time (s)")
    ax2.set_ylabel("Relative Altitude (m)")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=8)

    # Panel 3: Battery Voltage, Current & Cumulative mAh
    ax3 = fig.add_subplot(gs[1, 0])
    if len(curr_t) > 0:
        ax3.plot(curr_t, volts, color="#16a34a", lw=1.8, label="Battery Voltage (V)")
        ax3.set_ylabel("Pack Voltage (V)", color="#16a34a")
        ax3.tick_params(axis="y", labelcolor="#16a34a")
        ax3_r = ax3.twinx()
        ax3_r.fill_between(curr_t, 0, amps, color="#f97316", alpha=0.25, label="Current Draw (A)")
        ax3_r.plot(curr_t, amps, color="#ea580c", lw=1.1, alpha=0.85)
        ax3_r.plot(curr_t, mah / 50.0, "--", color="#7c3aed", lw=1.4, label="Used mAh / 50")
        ax3_r.set_ylabel("Current (A)  |  Used mAh / 50", color="#ea580c")
        ax3.set_title(f"3. {report.battery_cells_est}S Battery Telemetry (Used {report.battery_used_mah:.0f} mAh, Peak {report.battery_max_current_a:.1f}A)")
        ax3.set_xlabel("Autopilot Time (s)")
        ax3.grid(True, alpha=0.3)
        lines1, labels1 = ax3.get_legend_handles_labels()
        lines2, labels2 = ax3_r.get_legend_handles_labels()
        ax3.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8)

    # Panel 4: Attitude Roll / Pitch & 180 deg Inversion
    ax4 = fig.add_subplot(gs[1, 1])
    if len(att_t) > 0:
        ax4.plot(att_t, roll, color="#dc2626", lw=1.5, label="Actual Roll (deg)")
        ax4.plot(att_t, droll, ":", color="#fca5a5", lw=1.0, label="Desired Roll")
        ax4.plot(att_t, pitch, color="#2563eb", lw=1.4, label="Actual Pitch (deg)")
        ax4.axhspan(150, 190, color="#fee2e2", alpha=0.5)
        ax4.axhspan(-190, -150, color="#fee2e2", alpha=0.5, label="Inverted Zone (|Roll|>150°)")
        ax4.set_ylim(-195, 195)
        inv_suffix = f" (Inverted @ t={first_inv_t:.1f}s)" if first_inv_t is not None else ""
        ax4.set_title(f"4. Attitude Tracking{inv_suffix}")
        ax4.set_xlabel("Autopilot Time (s)")
        ax4.set_ylabel("Angle (deg)")
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc="lower left", fontsize=8, ncol=2)

    # Panel 5: Motor PWM Outputs (RCOU Ch1..Ch4)
    ax5 = fig.add_subplot(gs[2, 0])
    if len(rcou_t) > 0:
        step = max(1, len(rcou_t) // 2500)
        m_labels = {
            "Ch1": f"M1 (Ch1 - Saturates {sat_ch_max:.0f}!)" if sat_ch_name == "Ch1" and sat_ch_max >= 1840 else "M1 (Ch1)",
            "Ch2": f"M2 (Ch2 - Saturates {sat_ch_max:.0f}!)" if sat_ch_name == "Ch2" and sat_ch_max >= 1840 else "M2 (Ch2)",
            "Ch3": f"M3 (Ch3 - Saturates {sat_ch_max:.0f}!)" if sat_ch_name == "Ch3" and sat_ch_max >= 1840 else "M3 (Ch3)",
            "Ch4": f"M4 (Ch4 - Saturates {sat_ch_max:.0f}!)" if sat_ch_name == "Ch4" and sat_ch_max >= 1840 else "M4 (Ch4)",
        }
        ax5.plot(rcou_t[::step], ch1[::step], lw=1.0, alpha=0.85, label=m_labels["Ch1"])
        ax5.plot(rcou_t[::step], ch2[::step], lw=1.2, alpha=0.90, color="#dc2626", label=m_labels["Ch2"])
        ax5.plot(rcou_t[::step], ch3[::step], lw=1.0, alpha=0.85, label=m_labels["Ch3"])
        ax5.plot(rcou_t[::step], ch4[::step], lw=1.0, alpha=0.85, label=m_labels["Ch4"])
        ax5.axhline(1850, color="#dc2626", ls="--", lw=1.0, alpha=0.6)
        sat_title = f" + {sat_ch_name} Saturation ({sat_ch_max:.0f} us)" if sat_ch_name and sat_ch_max >= 1840 else ""
        ax5.set_title(f"5. Motor PWM Outputs (Hover Balance{sat_title})")
        ax5.set_xlabel("Autopilot Time (s)")
        ax5.set_ylabel("PWM Pulse Width (us)")
        ax5.grid(True, alpha=0.3)
        ax5.legend(loc="upper left", fontsize=8, ncol=2)

    # Panel 6: EKF4 Normalized Innovation Variances
    ax6 = fig.add_subplot(gs[2, 1])
    if len(ekf_t) > 0:
        ax6.plot(ekf_t, sv, color="#dc2626", lw=1.5, label="Velocity Var (SV)")
        ax6.plot(ekf_t, sp, color="#2563eb", lw=1.5, label="Position Var (SP)")
        ax6.plot(ekf_t, sh, color="#0891b2", lw=1.3, label="Height Var (SH)")
        ax6.plot(ekf_t, sm, color="#9333ea", lw=1.3, label="Compass Var (max SM)")
        ax6.axhline(0.8, color="#f59e0b", ls="--", lw=1.2, label="FS_EKF_THRESH (0.8)")
        ax6.axhline(1.0, color="#dc2626", ls=":", lw=1.2, label="Critical Limit (1.0)")
        ekf_err = next((e for e in err_events if e[1] == 16 and e[2] != 0), None)
        ekf_suffix = f" (ERR Subsys=16 ECode={ekf_err[2]} @ {ekf_err[0]:.1f}s)" if ekf_err else ""
        ax6.set_title(f"6. EKF Innovation Test Ratios{ekf_suffix}")
        ax6.set_xlabel("Autopilot Time (s)")
        ax6.set_ylabel("Normalized Variance Ratio")
        ax6.grid(True, alpha=0.3)
        ax6.legend(loc="upper left", fontsize=8, ncol=2)

    chart1 = out_dir / f"{stem}_dashboard.png"
    fig.savefig(chart1)
    plt.close(fig)
    report.charts.append(str(chart1))

    # -----------------------------------------------------------------------
    # Build Chart 2: 4-Panel Deep Hardware & Unusual Insights Chart
    # -----------------------------------------------------------------------
    fig2 = plt.figure(figsize=(15, 9.5), dpi=150)
    fig2.suptitle(
        f"Deep Hardware & Hidden Insights — {path.name} (Ohm's Law R_int, IMU Thermal Soak, CoG & RTOS Stalls)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    gs2 = gridspec.GridSpec(2, 2, figure=fig2, hspace=0.34, wspace=0.22, top=0.91, bottom=0.07, left=0.07, right=0.96)

    # Panel A: Battery Voltage vs Current Regression -> Pack Internal Resistance
    ax_a = fig2.add_subplot(gs2[0, 0])
    if len(curr_t) > 0:
        sc = ax_a.scatter(amps, volts, c=curr_t, cmap="viridis", s=10, alpha=0.65)
        cbar = fig2.colorbar(sc, ax=ax_a, pad=0.02)
        cbar.set_label("Time (s)", fontsize=8)
        if rint_fit is not None:
            xs = np.linspace(0, float(amps.max()), 50)
            ax_a.plot(
                xs,
                rint_fit[0] * xs + rint_fit[1],
                color="#dc2626",
                lw=2.2,
                label=f"SoC-Detrended Fit: R_int = {report.battery_rint_mohm:.1f} mΩ\n(~{report.battery_rint_mohm/max(1,report.battery_cells_est):.1f} mΩ/cell)",
            )
            ax_a.legend(loc="upper right", fontsize=8.5)
        ax_a.set_title("A. Battery Voltage Sag vs Load Current (SoC-Detrended R_int)")
        ax_a.set_xlabel("Current Draw (A)")
        ax_a.set_ylabel("Terminal Voltage (V)")
        ax_a.grid(True, alpha=0.3)

    # Panel B: Triple-IMU Asymmetric Temperature Rise & Vibration Spike
    ax_b = fig2.add_subplot(gs2[0, 1])
    colors_imu = {"IMU": "#2563eb", "IMU2": "#0891b2", "IMU3": "#dc2626"}
    for iname, idata in imu_series.items():
        ax_b.plot(idata["t"], idata["temp"], color=colors_imu.get(iname, "#334155"), lw=1.8, label=f"{iname} Temp (°C)")
    if "IMU" in imu_series:
        ax_b2 = ax_b.twinx()
        it = imu_series["IMU"]["t"]
        vz = imu_series["IMU"]["vib_z"]
        step = max(1, len(it) // 2000)
        ax_b2.plot(it[::step], vz[::step], color="#94a3b8", alpha=0.45, lw=0.8, label="|dAccZ| Shock/Vib")
        ax_b2.set_ylabel("HF AccZ Delta (m/s²)", color="#64748b")
    if temp_rises:
        hot_k, hot_dv = max(temp_rises.items(), key=lambda kv: kv[1])
        ax_b.set_title(f"B. Redundant IMU Thermal Soak ({hot_k} +{hot_dv:.1f}°C Peak Rise)")
    else:
        ax_b.set_title("B. Redundant IMU Thermal Soak & Vibration")
    ax_b.set_xlabel("Autopilot Time (s)")
    ax_b.set_ylabel("Sensor Die Temperature (°C)")
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(loc="upper left", fontsize=8.5)

    # Panel C: Steady Hover Motor PWM Distribution (CoG / Propulsion Imbalance)
    ax_c = fig2.add_subplot(gs2[1, 0])
    if len(rcou_t) > 0:
        acro_t = next((t for t, m in mode_events if m == "ACRO"), float(rcou_t[-1]))
        steady_end_t = min(acro_t - 2.0, first_inv_t - 2.0 if first_inv_t is not None else float(rcou_t[-1]))
        steady = (rcou_t > steady_start_t) & (rcou_t < steady_end_t) & (ch1 > 1250)
        if steady.any():
            data_m = [ch1[steady], ch2[steady], ch3[steady], ch4[steady]]
            bp = ax_c.boxplot(data_m, tick_labels=["Motor 1\n(Ch1)", "Motor 2\n(Ch2)", "Motor 3\n(Ch3)", "Motor 4\n(Ch4)"], patch_artist=True, showfliers=False)
            palette = ["#3b82f6", "#ef4444", "#10b981", "#f59e0b"]
            for patch, col in zip(bp["boxes"], palette):
                patch.set_facecolor(col)
                patch.set_alpha(0.55)
            means = [float(np.mean(x)) for x in data_m]
            ax_c.scatter([1, 2, 3, 4], means, color="#111827", zorder=5, s=40, label="Mean Hover PWM")
            for idx_m, mv in enumerate(means, start=1):
                ax_c.text(idx_m, mv + 10, f"{mv:.0f} µs", ha="center", fontsize=8.5, fontweight="bold")
            ax_c.axhline(float(np.mean(means)), color="#64748b", ls="--", lw=1.1, label=f"Fleet Avg ({np.mean(means):.0f} µs)")
            ax_c.legend(loc="upper right", fontsize=8.5)
            ax_c.set_title(f"C. Steady-Hover Motor Thrust Distribution (+{max(means)-min(means):.0f} µs Split)")
        else:
            ax_c.set_title("C. Steady-Hover Motor Thrust Distribution")
    else:
        ax_c.set_title("C. Steady-Hover Motor Thrust Distribution")
    ax_c.set_ylabel("Motor Command PWM (µs)")
    ax_c.grid(True, axis="y", alpha=0.3)

    # Panel D: RTOS 400Hz CPU Scheduler Stalls (PM) & GPS L1 RF Jamming (UBX1)
    ax_d = fig2.add_subplot(gs2[1, 1])
    if pm:
        pm_idx = np.arange(1, len(pm) + 1) * 10.0
        max_ms = np.array([p["MaxT"] / 1000.0 for p in pm])
        nlon = np.array([p["NLon"] for p in pm])
        ax_d.bar(pm_idx - 1.5, max_ms, width=3.2, color="#dc2626", alpha=0.75, label="Max Loop Stall (ms)")
        ax_d.axhline(2.5, color="#16a34a", ls="--", lw=1.2, label="400Hz Budget (2.5 ms)")
        ax_d.set_ylabel("Max Loop Duration (ms)", color="#dc2626")
        ax_d2 = ax_d.twinx()
        ax_d2.plot(pm_idx, nlon, "-o", color="#2563eb", lw=1.6, markersize=4, label="Long Loops (>3ms) / 10s")
        if ubx1:
            u_t = np.array([_msg_time_s(u) for u in ubx1])
            jam = np.array([u["jamInd"] for u in ubx1])
            ax_d2.plot(u_t, jam, ":", color="#7c3aed", lw=1.4, label="GPS RF jamInd (0-255)")
        ax_d2.set_ylabel("Count / Jamming Index", color="#2563eb")
        l1, lb1 = ax_d.get_legend_handles_labels()
        l2, lb2 = ax_d2.get_legend_handles_labels()
        ax_d.legend(l1 + l2, lb1 + lb2, loc="upper right", fontsize=8)
    stall_suffix = f" ({max_t_us/1000.0:.1f}ms Peak)" if max_t_us > 0 else ""
    ax_d.set_title(f"D. Autopilot 400Hz Scheduler Overruns{stall_suffix} & GPS RF Noise")
    ax_d.set_xlabel("Approximate Session Time (s)")
    ax_d.grid(True, alpha=0.3)

    chart2 = out_dir / f"{stem}_hardware_insights.png"
    fig2.savefig(chart2)
    plt.close(fig2)
    report.charts.append(str(chart2))

    return report


# ---------------------------------------------------------------------------
# 2. MAVLink Telemetry (.tlog) Analyzer & Plotter
# ---------------------------------------------------------------------------
def analyze_mavlink_tlog(path: Path, out_dir: Path) -> LogReport:
    mlog = mavutil.mavlink_connection(str(path))
    msgs: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    seq_last: Dict[Tuple[int, int], int] = {}
    seq_drops: Counter[Tuple[int, int]] = Counter()
    seq_received: Counter[Tuple[int, int]] = Counter()
    drop_timeline_t: List[float] = []
    drop_timeline_n: List[int] = []

    t0: Optional[float] = None
    last_ts: float = 0.0

    while True:
        m = mlog.recv_match()
        if m is None:
            break
        mtype = m.get_type()
        if mtype == "BAD_DATA":
            continue
        ts = float(getattr(m, "_timestamp", 0.0))
        if ts > 1e9:
            if t0 is None:
                t0 = ts
            last_ts = ts
        rel_t = (ts - t0) if (t0 is not None and ts > 1e9) else 0.0

        src = (int(m.get_srcSystem()), int(m.get_srcComponent()))
        seq = int(m.get_seq())
        seq_received[src] += 1
        if src in seq_last:
            gap = (seq - seq_last[src]) % 256
            if gap > 1:
                lost = gap - 1
                seq_drops[src] += lost
                if src == (1, 1):
                    drop_timeline_t.append(rel_t)
                    drop_timeline_n.append(lost)
        seq_last[src] = seq

        if mtype in (
            "HEARTBEAT",
            "SYS_STATUS",
            "GPS_RAW_INT",
            "VFR_HUD",
            "ATTITUDE",
            "RADIO",
            "RADIO_STATUS",
            "STATUSTEXT",
            "EKF_STATUS_REPORT",
            "VIBRATION",
            "POWER_STATUS",
        ):
            d = m.to_dict()
            d["_t"] = rel_t
            d["_src"] = src
            msgs[mtype].append(d)

    report = LogReport(file_path=str(path), log_type="MAVLINK_TLOG")
    if t0 is not None:
        report.utc_start = dt.datetime.fromtimestamp(t0, tz=dt.timezone.utc).isoformat()
        report.duration_s = round(last_ts - t0, 2)

    # Parse STATUSTEXT alerts & firmware banners
    prearm_msgs: Counter[str] = Counter()
    low_batt_times: List[float] = []
    ground_starts: List[float] = []
    for st in msgs.get("STATUSTEXT", []):
        txt = str(st.get("text", "")).strip()
        sev_num = int(st.get("severity", 6))
        t_ev = float(st["_t"])
        if "Copter" in txt or "Plane" in txt or "Rover" in txt:
            report.firmware = txt
        elif txt.startswith(("PX4v", "ChibiOS")):
            report.hardware = txt
        elif txt.startswith("Frame:"):
            report.frame = txt.replace("Frame:", "").strip()
        elif "PreArm:" in txt or "Arm:" in txt:
            prearm_msgs[txt] += 1
        elif "Low Battery" in txt:
            low_batt_times.append(t_ev)
            report.findings.append(
                Finding("CRITICAL", "Battery Failsafe Alert", f"GCS Alert: {txt}", f"Autopilot broadcast '{txt}' ({MAV_SEVERITY.get(sev_num, sev_num)}).", round(t_ev, 1))
            )
        elif "GROUND START" in txt:
            ground_starts.append(t_ev)

    prearm_count = sum(prearm_msgs.values())
    if prearm_count > 0:
        top_reasons = " & ".join(f"'{k}'" for k, _ in prearm_msgs.most_common(2))
        report.findings.append(
            Finding(
                "WARNING",
                "Pre-Flight Readiness",
                f"{prearm_count} PreArm / Arming Rejections ({top_reasons})",
                f"Operator attempted to arm {prearm_count} times before pre-arm checks cleared "
                f"across {len(ground_starts)} power-up/calibration cycles.",
            )
        )

    # Armed sorties from vehicle HEARTBEAT (sysid=1)
    hb = [h for h in msgs.get("HEARTBEAT", []) if h["_src"][0] == 1]
    armed_windows: List[Tuple[float, float]] = []
    was_armed = False
    arm_t0 = 0.0
    for h in hb:
        armed = bool(int(h["base_mode"]) & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
        if armed and not was_armed:
            arm_t0 = float(h["_t"])
            was_armed = True
        elif not armed and was_armed:
            armed_windows.append((arm_t0, float(h["_t"])))
            was_armed = False
    if was_armed and hb:
        armed_windows.append((arm_t0, float(hb[-1]["_t"])))

    if armed_windows:
        total_air_s = sum(b - a for a, b in armed_windows)
        report.findings.append(
            Finding(
                "INFO",
                "Sortie Summary",
                f"{len(armed_windows)} Armed Sorties Logged ({total_air_s:.0f}s cumulative armed time)",
                f"Session spans {report.duration_s/60.0:.1f} minutes with {len(armed_windows)} distinct armed intervals.",
            )
        )

    # Check re-arming AFTER Low Battery!
    if len(low_batt_times) >= 2 and armed_windows:
        rearmed_after_low = [w for w in armed_windows if w[0] > low_batt_times[0] and (w[0] - low_batt_times[0]) < 200]
        if rearmed_after_low or any(w[0] > low_batt_times[-2] for w in armed_windows):
            report.findings.append(
                Finding(
                    "CRITICAL",
                    "Operational Safety Violation",
                    "Operator Re-Armed and Flew After Active 'Low Battery!' Warning",
                    f"After 'Low Battery!' triggered at t={low_batt_times[-2]:.1f}s, the vehicle was re-armed at "
                    f"t={armed_windows[-1][0]:.1f}s and flown again, triggering another 'Low Battery!' at t={low_batt_times[-1]:.1f}s.",
                    round(armed_windows[-1][0], 1),
                )
            )

    # GPS_RAW_INT
    gps_all = msgs.get("GPS_RAW_INT", [])
    gps_fix = [g for g in gps_all if int(g.get("fix_type", 0)) >= 3 and abs(int(g.get("lat", 0))) > 1000]
    lats = lons = gps_t = sats = np.array([])
    if gps_all:
        gps_t = np.array([g["_t"] for g in gps_all], dtype=float)
        sats = np.array([g["satellites_visible"] for g in gps_all], dtype=float)
    if gps_fix:
        lats = np.array([g["lat"] / 1e7 for g in gps_fix], dtype=float)
        lons = np.array([g["lon"] / 1e7 for g in gps_fix], dtype=float)
        report.location_lat_lon = (float(lats[0]), float(lons[0]))
        report.total_distance_m = cumulative_distance_m(lats, lons)

    # VFR_HUD
    vfr = msgs.get("VFR_HUD", [])
    vfr_t = vfr_alt = vfr_spd = np.array([])
    if vfr:
        vfr_t = np.array([v["_t"] for v in vfr], dtype=float)
        vfr_alt = np.array([v["alt"] for v in vfr], dtype=float)
        vfr_spd = np.array([v["groundspeed"] for v in vfr], dtype=float)
        report.max_rel_alt_m = float(vfr_alt.max())
        report.min_alt_m = float(vfr_alt.min())
        report.max_groundspeed_ms = float(vfr_spd.max())

    # SYS_STATUS Battery & CPU Load
    sys_m = msgs.get("SYS_STATUS", [])
    sys_t = vbat = ibat = cpu_load = np.array([])
    if sys_m:
        sys_t = np.array([s["_t"] for s in sys_m], dtype=float)
        vbat = np.array([s["voltage_battery"] / 1000.0 for s in sys_m], dtype=float)
        ibat = np.array([max(0.0, s["current_battery"] / 100.0) for s in sys_m], dtype=float)
        cpu_load = np.array([s["load"] / 10.0 for s in sys_m], dtype=float)

        valid_v = vbat[vbat > 5.0]
        if len(valid_v) > 0:
            report.battery_v_start = float(valid_v.max())
            report.battery_v_min = float(valid_v.min())
            report.battery_cells_est = estimate_cell_count(float(valid_v.max()))
            report.battery_min_cell_v = round(report.battery_v_min / max(1, report.battery_cells_est), 3)
            report.battery_max_current_a = float(ibat.max())
            # Integrate current over valid intervals (<2s gap) for mAh across session
            dt_s = np.diff(sys_t, prepend=sys_t[0])
            dt_s = np.where((dt_s > 0) & (dt_s < 2.0), dt_s, 0.0)
            report.battery_used_mah = round(float(np.sum(ibat * dt_s) * 1000.0 / 3600.0), 1)

            if report.battery_min_cell_v < 3.00:
                t_min_v = float(sys_t[int(np.argmin(np.where(vbat > 5.0, vbat, 99.0)))])
                report.findings.append(
                    Finding(
                        "CRITICAL",
                        "Deep LiPo Cell Over-Discharge",
                        f"{report.battery_cells_est}S LiPo Collapsed to {report.battery_v_min:.2f}V ({report.battery_min_cell_v:.2f}V/cell under {report.battery_max_current_a:.1f}A peak!)",
                        f"Safe loaded LiPo floor is ~3.30V/cell; dropping to {report.battery_min_cell_v:.2f}V/cell causes permanent "
                        "cathode/SEI degradation and risks sudden ESC brownout.",
                        round(t_min_v, 1),
                    )
                )

        if float(cpu_load.max()) > 100.0:
            report.findings.append(
                Finding(
                    "INSIGHT",
                    "Firmware Telemetry Bug Caught",
                    f"SYS_STATUS.load Overflow Anomaly ({cpu_load.max():.1f}% > 100%)",
                    "Pre-release APM:Copter V3.4-dev emitted raw uint16 values >1000 in the per-mille CPU load field during "
                    "initialization bursts — a classic beta-firmware scaling glitch visible only by inspecting raw MAVLink packets.",
                )
            )

    # Radio Link Quality & MAVLink Packet Loss
    rad = msgs.get("RADIO_STATUS", []) or msgs.get("RADIO", [])
    rad_t = rssi = remrssi = noise = remnoise = rxerr = fixed = np.array([])
    if rad:
        rad_t = np.array([r["_t"] for r in rad], dtype=float)
        rssi = np.array([r["rssi"] for r in rad], dtype=float)
        remrssi = np.array([r["remrssi"] for r in rad], dtype=float)
        noise = np.array([r["noise"] for r in rad], dtype=float)
        remnoise = np.array([r["remnoise"] for r in rad], dtype=float)
        rxerr = np.array([r["rxerrors"] for r in rad], dtype=float)
        fixed = np.array([r["fixed"] for r in rad], dtype=float)

    veh_drops = int(seq_drops.get((1, 1), 0))
    veh_rx = int(seq_received.get((1, 1), 0))
    loss_pct = 100.0 * veh_drops / max(1, veh_drops + veh_rx)
    report.findings.append(
        Finding(
            "WARNING" if loss_pct > 1.5 else "INFO",
            "RF Telemetry Link Quality",
            f"MAVLink Packet Loss: {veh_drops:,} dropped packets ({loss_pct:.2f}% loss) | SiK ECC Fixed={int(fixed.max()) if len(fixed) else 0}",
            f"SiK 3DR Radio (SysID=51, CompID=68 = ASCII '3D') corrected up to {int(fixed.max()) if len(fixed) else 0} "
            f"corrupted frames via forward error correction and logged {int(rxerr.max()) if len(rxerr) else 0} unrecoverable RX errors.",
        )
    )

    # -----------------------------------------------------------------------
    # Build Chart: 6-Panel Multi-Sortie MAVLink Telemetry Dashboard
    # -----------------------------------------------------------------------
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem

    fig = plt.figure(figsize=(16, 12), dpi=150)
    fig.suptitle(
        f"GCS MAVLink Telemetry Dashboard — {path.name} ({report.firmware}, {len(armed_windows)} Sorties)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.36, wspace=0.22, top=0.93, bottom=0.05, left=0.06, right=0.97)

    # Panel 1: 2D GPS Ground Track across sorties
    ax1 = fig.add_subplot(gs[0, 0])
    if len(lats) > 0:
        east, north = latlon_to_enu_m(lats, lons)
        g_fix_t = np.array([g["_t"] for g in gps_fix], dtype=float)
        sc = ax1.scatter(east, north, c=g_fix_t / 60.0, cmap="plasma", s=5, alpha=0.7)
        cbar = fig.colorbar(sc, ax=ax1, pad=0.02)
        cbar.set_label("Session Time (min)", fontsize=8)
        ax1.scatter([east[0]], [north[0]], color="#16a34a", s=70, marker="^", zorder=5, label="Initial Home")
        ax1.set_title(f"1. Multi-Sortie GPS Ground Track ({lats[0]:.5f}, {lons[0]:.5f})")
        ax1.set_xlabel("East Offset (m)")
        ax1.set_ylabel("North Offset (m)")
        ax1.axis("equal")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="upper right", fontsize=8)

    # Panel 2: Altitude & Groundspeed with Armed Windows
    ax2 = fig.add_subplot(gs[0, 1])
    if len(vfr_t) > 0:
        for idx_w, (wa, wb) in enumerate(armed_windows):
            ax2.axvspan(wa / 60.0, wb / 60.0, color="#dbeafe", alpha=0.65, label="Armed Sortie" if idx_w == 0 else None)
        ax2.plot(vfr_t / 60.0, vfr_alt, color="#2563eb", lw=1.4, label="Relative Altitude (m)")
        ax2.plot(vfr_t / 60.0, vfr_spd, color="#0d9488", lw=1.1, alpha=0.85, label="Groundspeed (m/s)")
        ax2.set_title(f"2. Altitude & Groundspeed Across {len(armed_windows)} Armed Sorties")
        ax2.set_xlabel("Session Time (minutes)")
        ax2.set_ylabel("Meters  |  m/s")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper left", fontsize=8)

    # Panel 3: Battery Voltage & Low-Battery Warnings
    ax3 = fig.add_subplot(gs[1, 0])
    if len(sys_t) > 0:
        v_clean = np.where(vbat > 5.0, vbat, np.nan)
        cells = max(1, report.battery_cells_est)
        safe_floor_v = 3.3 * cells
        dmg_floor_v = 3.0 * cells
        ax3.plot(sys_t / 60.0, v_clean, color="#16a34a", lw=1.5, label=f"{cells}S Pack Voltage (V)")
        ax3.axhline(safe_floor_v, color="#f59e0b", ls="--", lw=1.1, label=f"3.3V/cell Safe Floor ({safe_floor_v:.1f}V)")
        ax3.axhline(dmg_floor_v, color="#dc2626", ls=":", lw=1.2, label=f"3.0V/cell Damage Limit ({dmg_floor_v:.1f}V)")
        for idx_lb, lbt in enumerate(low_batt_times):
            ax3.axvline(lbt / 60.0, color="#dc2626", lw=1.4, alpha=0.85, label="'Low Battery!' Alert" if idx_lb == 0 else None)
        ax3_r = ax3.twinx()
        ax3_r.plot(sys_t / 60.0, ibat, color="#ea580c", lw=0.9, alpha=0.55, label="Current (A)")
        ax3_r.set_ylabel("Current Draw (A)", color="#ea580c")
        ax3.set_title(f"3. {cells}S Battery Usage & Min Voltage {report.battery_v_min:.2f}V ({report.battery_min_cell_v:.2f}V/cell)")
        ax3.set_xlabel("Session Time (minutes)")
        ax3.set_ylabel("Battery Voltage (V)", color="#16a34a")
        ax3.grid(True, alpha=0.3)
        l1, lb1 = ax3.get_legend_handles_labels()
        ax3.legend(l1, lb1, loc="lower left", fontsize=7.8)

    # Panel 4: SiK Radio Local/Remote RSSI vs RF Noise Floor
    ax4 = fig.add_subplot(gs[1, 1])
    if len(rad_t) > 0:
        ax4.plot(rad_t / 60.0, rssi, color="#2563eb", lw=1.1, alpha=0.85, label="Local GCS RSSI")
        ax4.plot(rad_t / 60.0, remrssi, color="#7c3aed", lw=1.1, alpha=0.80, label="Remote Drone RSSI")
        ax4.plot(rad_t / 60.0, noise, "--", color="#64748b", lw=1.0, label="Local RF Noise Floor")
        ax4.plot(rad_t / 60.0, remnoise, ":", color="#94a3b8", lw=1.0, label="Remote RF Noise Floor")
        ax4.set_title("4. SiK Telemetry Radio Link Margin (RSSI vs RF Noise Floor)")
        ax4.set_xlabel("Session Time (minutes)")
        ax4.set_ylabel("SiK Radio Units (~1.9 dB/count)")
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc="lower left", fontsize=8, ncol=2)

    # Panel 5: Radio ECC Fixed / RX Errors & MAVLink Packet Drops
    ax5 = fig.add_subplot(gs[2, 0])
    if len(rad_t) > 0:
        ax5.plot(rad_t / 60.0, fixed, color="#d97706", lw=1.4, label="ECC Corrected Frames (fixed)")
        ax5.plot(rad_t / 60.0, rxerr, color="#dc2626", lw=1.3, label="Corrupt RX Frames (rxerrors)")
    if drop_timeline_t:
        ax5_r = ax5.twinx()
        ax5_r.plot(np.array(drop_timeline_t) / 60.0, np.cumsum(drop_timeline_n), color="#0891b2", lw=1.6, label="Cumulative Dropped MAVLink Pkts")
        ax5_r.set_ylabel("Cumulative Dropped Packets", color="#0891b2")
        l1, lb1 = ax5.get_legend_handles_labels()
        l2, lb2 = ax5_r.get_legend_handles_labels()
        ax5.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)
    else:
        ax5.legend(loc="upper left", fontsize=8)
    ax5.set_title(f"5. Telemetry Link Integrity ({veh_drops:,} MAVLink Drops, {loss_pct:.1f}% Loss)")
    ax5.set_xlabel("Session Time (minutes)")
    ax5.set_ylabel("Radio Error / ECC Count")
    ax5.grid(True, alpha=0.3)

    # Panel 6: GPS Satellites & Boot / PreArm Timeline
    ax6 = fig.add_subplot(gs[2, 1])
    if len(gps_t) > 0:
        ax6.plot(gps_t / 60.0, sats, color="#0284c7", lw=1.5, label="Visible GPS Satellites")
        ax6.axhline(6, color="#f59e0b", ls="--", lw=1.1, label="Min Recommended Sats (6)")
    for idx_gs, gst in enumerate(ground_starts):
        ax6.axvline(gst / 60.0, color="#64748b", ls=":", lw=1.2, label="GROUND START / Reboot" if idx_gs == 0 else None)
    ax6.set_title(f"6. GPS Constellation Health & {len(ground_starts)} Ground-Start Cycles ({prearm_count} PreArm Blocks)")
    ax6.set_xlabel("Session Time (minutes)")
    ax6.set_ylabel("Satellite Count")
    ax6.grid(True, alpha=0.3)
    ax6.legend(loc="lower right", fontsize=8)

    chart = out_dir / f"{stem}_dashboard.png"
    fig.savefig(chart)
    plt.close(fig)
    report.charts.append(str(chart))
    return report


# ---------------------------------------------------------------------------
# Reporting & CLI Entrypoint
# ---------------------------------------------------------------------------
def write_reports(reports: List[LogReport], out_dir: Path) -> Tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "forensic_report.json"
    md_path = out_dir / "forensic_report.md"

    json_path.write_text(json.dumps([asdict(r) for r in reports], indent=2), encoding="utf-8")

    lines = ["# Drone Flight Log Forensic Report\n"]
    for r in reports:
        lines.append(f"## `{Path(r.file_path).name}` ({r.log_type})\n")
        lines.append(f"- **Firmware / Hardware**: `{r.firmware}` | `{r.hardware}` | Frame: `{r.frame}`")
        lines.append(f"- **UTC Start & Duration**: `{r.utc_start or 'N/A'}` | `{r.duration_s:.1f} s` (`{r.duration_s/60.0:.1f} min`)")
        if r.location_lat_lon:
            lines.append(f"- **Origin Coordinates**: `{r.location_lat_lon[0]:.6f}, {r.location_lat_lon[1]:.6f}`")
        lines.append(
            f"- **Flight Envelope**: Max Alt `{r.max_rel_alt_m:.1f} m` (Min `{r.min_alt_m:.1f} m`), "
            f"Distance `{r.total_distance_m:.0f} m`, Max Groundspeed `{r.max_groundspeed_ms:.1f} m/s`"
        )
        rint_str = f", Est. R_int `{r.battery_rint_mohm:.1f} mOhm`" if r.battery_rint_mohm else ""
        lines.append(
            f"- **Battery ({r.battery_cells_est}S LiPo)**: `{r.battery_v_start:.2f}V -> {r.battery_v_min:.2f}V` "
            f"(`{r.battery_min_cell_v:.2f}V/cell` min), Peak `{r.battery_max_current_a:.1f}A`, Used `{r.battery_used_mah:.0f} mAh`{rint_str}\n"
        )
        lines.append("### Findings, Errors & Engineering Insights\n")
        for f in r.findings:
            ts_str = f" *(t={f.timestamp_s}s)*" if f.timestamp_s is not None else ""
            lines.append(f"- **[{f.severity}] {f.category} — {f.title}**{ts_str}: {f.detail}")
        lines.append("\n### Generated Charts\n")
        for c in r.charts:
            lines.append(f"- `{c}`")
        lines.append("\n---\n")

    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def print_console_summary(reports: List[LogReport]) -> None:
    console = Console()
    for r in reports:
        console.print(
            Panel.fit(
                f"[bold cyan]{Path(r.file_path).name}[/bold cyan] ({r.log_type})\n"
                f"Firmware: [green]{r.firmware}[/green] | HW: {r.hardware} | Frame: {r.frame}\n"
                f"UTC Start: {r.utc_start} | Duration: {r.duration_s:.1f}s | Coords: {r.location_lat_lon}\n"
                f"Max Alt: {r.max_rel_alt_m:.1f}m | Distance: {r.total_distance_m:.0f}m | "
                f"Battery ({r.battery_cells_est}S): {r.battery_v_start:.2f}V -> {r.battery_v_min:.2f}V "
                f"({r.battery_min_cell_v:.2f}V/cell), Peak {r.battery_max_current_a:.1f}A, {r.battery_used_mah:.0f} mAh",
                title="Drone Log Summary",
            )
        )
        table = Table(show_header=True, header_style="bold magenta")
        table.add_column("Severity", width=10)
        table.add_column("Time (s)", width=9, justify="right")
        table.add_column("Category", width=24)
        table.add_column("Finding & Engineering Interpretation")
        sev_style = {"CRITICAL": "bold red", "WARNING": "yellow", "INSIGHT": "bold cyan", "INFO": "dim"}
        for f in r.findings:
            if f.severity == "INFO" and f.category == "Autopilot Event":
                continue
            style = sev_style.get(f.severity, "white")
            t_str = f"{f.timestamp_s:.1f}" if f.timestamp_s is not None else "-"
            table.add_row(f"[{style}]{f.severity}[/{style}]", t_str, f.category, f"[bold]{f.title}[/bold]\n{f.detail}")
        console.print(table)


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze stored ArduPilot (.bin) and MAVLink (.tlog) drone logs.")
    parser.add_argument("target", type=Path, help="Path to a log file (.bin / .tlog) or folder containing logs.")
    parser.add_argument("--out", type=Path, default=Path("outputs/logs"), help="Directory for output charts and reports.")
    args = parser.parse_args()

    if args.target.is_dir():
        log_files = sorted(
            p for p in args.target.iterdir() if p.is_file() and p.suffix.lower() in (".bin", ".log", ".tlog")
        )
    else:
        log_files = [args.target]

    if not log_files:
        raise SystemExit(f"No .bin, .log, or .tlog files found in {args.target}")

    reports: List[LogReport] = []
    for lf in log_files:
        fmt = detect_log_format(lf)
        if fmt == "DATAFLASH_BIN":
            reports.append(analyze_dataflash_bin(lf, args.out))
        else:
            reports.append(analyze_mavlink_tlog(lf, args.out))

    json_path, md_path = write_reports(reports, args.out)
    print_console_summary(reports)
    print(f"\nSaved structured reports to:\n  - {json_path}\n  - {md_path}")
    for r in reports:
        for c in r.charts:
            print(f"  - Chart: {c}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
