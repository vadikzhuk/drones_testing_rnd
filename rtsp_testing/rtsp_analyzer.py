#!/usr/bin/env python3
"""
Real-Time Drone RTSP Stream QoS & Visual Anomaly Analyzer
=========================================================
Connects to a live RTSP stream (e.g. `rtsp://127.0.0.1:8554/drone`), performs
simultaneous 3-layer inspection on a single RTSP connection, and logs structured
errors whenever video or transport quality degrades:

  1. RTP Wire Transport Layer:
     - STREAM_STALL      : RTP/frame delivery hung > threshold (watchdog thread)
     - STREAM_LAG        : Media clock lagging behind wall-clock arrival (>300 ms)
     - LOW_BITRATE       : Rolling wire bitrate falls below floor or <25% baseline
     - RTP_PACKET_LOSS   : RFC-3550 16-bit sequence discontinuities & jitter
  2. Codec Bitstream Layer:
     - DECODER_CORRUPTION: H.264 macroblock / slice concealment & bitstream errors
  3. OpenCV Pixel Computer-Vision Layer:
     - FROZEN_FRAME      : Picture stuck (inter-frame MAD < 0.08 & <0.02% changed for >= 0.4s)
     - BLACK_FRAME       : Sensor dropout / black frames (mean Y < 18, P98 Y < 32)
     - GRAY_FRAME        : Solid flat gray loss-of-signal frames (std Y < 5.5)
     - MACROBLOCKING     : 8x8 DCT grid boundary gradient ratio R_block > 1.35
     - BLUR_DEFOCUS      : Sharpness (Laplacian variance) collapse vs baseline
     - OVEREXPOSED       : Solar glare clipping (>50% pixels >= 245 luma)

Also supports `--backend opencv` (`cv2.VideoCapture`) fallback.

Usage:
    .venv/bin/python rtsp_testing/rtsp_analyzer.py --url rtsp://127.0.0.1:8554/drone --duration 34 --out outputs/rtsp/chaos_run
"""

from __future__ import annotations

import argparse
import base64
import collections
import datetime as dt
import json
import os
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import urlsplit

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec
from rich.console import Console
from rich.table import Table

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rtsp_testing.prepare_proxy import find_binary


@dataclass
class AnomalyEvent:
    event_id: int
    anomaly_type: str
    severity: str
    status: str  # "START" or "RESOLVED"
    wall_utc: str
    stream_time_s: float
    duration_s: float
    message: str
    metrics: Dict[str, float] = field(default_factory=dict)
    snapshot: Optional[str] = None


@dataclass
class ActiveEpisode:
    event_id: int
    anomaly_type: str
    severity: str
    start_stream_s: float
    start_mono: float
    peak_metric: float
    snapshot: Optional[str] = None


# ---------------------------------------------------------------------------
# Computer-Vision Frame Metrics (Vectorized NumPy / OpenCV)
# ---------------------------------------------------------------------------
def compute_blockiness_ratio(gray: np.ndarray) -> float:
    """
    No-reference 8x8/16x16 DCT macroblockiness detector.
    Compares mean gradient across 8-pixel grid boundaries against interior (+4px)
    pixel gradients. Natural scenes yield ~1.00; blocky compression yields >1.35-6.0+.
    """
    g = gray.astype(np.float32)
    dh_bound = np.abs(g[:, 8::8] - g[:, 7:-1:8]).mean()
    dh_inter = np.abs(g[:, 4:-4:8] - g[:, 3:-5:8]).mean()
    dv_bound = np.abs(g[8::8, :] - g[7:-1:8, :]).mean()
    dv_inter = np.abs(g[4:-4:8, :] - g[3:-5:8, :]).mean()
    rx = (float(dh_bound) + 0.05) / (float(dh_inter) + 0.60)
    ry = (float(dv_bound) + 0.05) / (float(dv_inter) + 0.60)
    return 0.5 * (rx + ry)


def compute_frame_cv_metrics(bgr: np.ndarray, prev_gray_small: Optional[np.ndarray]) -> Tuple[Dict[str, float], np.ndarray]:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray_small = cv2.resize(gray, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    bgr_small = cv2.resize(bgr, (0, 0), fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    hsv_small = cv2.cvtColor(bgr_small, cv2.COLOR_BGR2HSV)

    luma_mean = float(gray_small.mean())
    luma_std = float(gray_small.std())
    luma_p98 = float(np.percentile(gray_small, 98))
    overexp_frac = float(np.mean(gray_small >= 245))
    sat_mean = float(hsv_small[:, :, 1].mean())

    if prev_gray_small is not None and prev_gray_small.shape == gray_small.shape:
        diff = cv2.absdiff(gray_small, prev_gray_small)
        frame_mad = float(diff.mean())
        changed_frac = float(np.mean(diff > 4))
    else:
        frame_mad = 99.0
        changed_frac = 1.0

    block_ratio = compute_blockiness_ratio(gray)
    sharpness = float(cv2.Laplacian(gray_small, cv2.CV_64F).var())

    metrics = {
        "luma_mean": round(luma_mean, 2),
        "luma_std": round(luma_std, 2),
        "luma_p98": round(luma_p98, 2),
        "overexp_frac": round(overexp_frac, 4),
        "sat_mean": round(sat_mean, 2),
        "frame_mad": round(frame_mad, 3),
        "changed_frac": round(changed_frac, 5),
        "blockiness": round(block_ratio, 3),
        "sharpness": round(sharpness, 2),
    }
    return metrics, gray_small


# ---------------------------------------------------------------------------
# Native RTSP/1.0 + RFC-6184 H.264 RTP Transport Probe & Decoder Pipe
# ---------------------------------------------------------------------------
class RTSPTransportReceiver:
    """
    Connects via RTSP/1.0 TCP interleaved mode, measures exact wire bitrate,
    RTP sequence loss, RFC-3550 jitter, and RTP-vs-wallclock lag, reassembles
    H.264 Annex-B NALs, and decodes raw BGR24 frames via low-latency FFmpeg.
    """

    def __init__(self, url: str) -> None:
        self.url = url
        parsed = urlsplit(url)
        self.host = parsed.hostname or "127.0.0.1"
        self.port = parsed.port or 8554
        self.path = parsed.path or "/drone"

        self.sock: Optional[socket.socket] = None
        self._rx_buf = bytearray()
        self.decoder_proc: Optional[subprocess.Popen] = None
        self.stop_event = threading.Event()
        self.eof_event = threading.Event()

        self.width = 1280
        self.height = 536
        self.nominal_fps = 30.0
        self.sprop_nals: List[bytes] = []

        # Shared thread-safe transport telemetry (monotonic totals; read-only snapshots)
        self.lock = threading.Lock()
        self.byte_window: Deque[Tuple[float, int]] = collections.deque()
        self.first_rtp_wall: Optional[float] = None
        self.last_rtp_wall: Optional[float] = None
        self.rtp_ts0: Optional[int] = None
        self.rtp_ts_unwrapped: int = 0
        self.prev_rtp_ts_raw: Optional[int] = None
        self.prev_seq: Optional[int] = None
        self.prev_transit: Optional[float] = None
        self.jitter_s: float = 0.0
        self.min_offset_ms: float = 0.0
        self.lag_ms: float = 0.0
        self.total_rtp_packets: int = 0
        self.total_rtp_lost: int = 0
        self.total_decoder_errors: int = 0
        self.last_decoder_err_msg: str = ""

    def _send_rtsp_cmd(self, method: str, uri: str, cseq: int, extra: Optional[Dict[str, str]] = None) -> Tuple[int, Dict[str, str], str]:
        assert self.sock is not None
        lines = [f"{method} {uri} RTSP/1.0", f"CSeq: {cseq}", "User-Agent: DroneRTSPAnalyzer/1.0"]
        if extra:
            for k, v in extra.items():
                lines.append(f"{k}: {v}")
        raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8")
        self.sock.sendall(raw)

        buf = bytes(self._rx_buf)
        self._rx_buf.clear()
        while b"\r\n\r\n" not in buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError(f"RTSP server closed connection during {method}")
            buf += chunk

        hdr_part, rest = buf.split(b"\r\n\r\n", 1)
        hdr_lines = hdr_part.decode("utf-8", errors="replace").split("\r\n")
        status_code = int(hdr_lines[0].split()[1])
        headers: Dict[str, str] = {}
        for hl in hdr_lines[1:]:
            if ":" in hl:
                k, v = hl.split(":", 1)
                headers[k.strip().lower()] = v.strip()

        clen = int(headers.get("content-length", "0"))
        while len(rest) < clen:
            chunk = self.sock.recv(4096)
            if not chunk:
                break
            rest += chunk
        body = rest[:clen].decode("utf-8", errors="replace")
        # Preserve any TCP-coalesced bytes (e.g. first interleaved '$' RTP frame right after PLAY 200 OK)
        if len(rest) > clen:
            self._rx_buf.extend(rest[clen:])
        return status_code, headers, body

    def _probe_sps_dimensions(self) -> None:
        sps = next((n for n in self.sprop_nals if len(n) > 4 and (n[0] & 0x1F) == 7), None)
        if sps is None:
            return
        try:
            rbsp = bytearray()
            i = 1
            while i < len(sps):
                if i + 2 < len(sps) and sps[i] == 0 and sps[i + 1] == 0 and sps[i + 2] == 3:
                    rbsp.extend([0, 0])
                    i += 3
                else:
                    rbsp.append(sps[i])
                    i += 1
            bits = "".join(f"{b:08b}" for b in rbsp)
            p = [0]

            def u(n: int) -> int:
                v = int(bits[p[0] : p[0] + n], 2)
                p[0] += n
                return v

            def ue() -> int:
                z = 0
                while bits[p[0]] == "0":
                    z += 1
                    p[0] += 1
                p[0] += 1
                ex = int(bits[p[0] : p[0] + z], 2) if z else 0
                p[0] += z
                return (1 << z) - 1 + ex

            def se() -> int:
                v = ue()
                return ((v + 1) >> 1) if (v & 1) else -(v >> 1)

            profile_idc = u(8)
            u(16)
            ue()
            chroma_format_idc = 1
            if profile_idc in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134, 135):
                chroma_format_idc = ue()
                if chroma_format_idc == 3:
                    u(1)
                ue()
                ue()
                u(1)
                if u(1):
                    for idx in range(8 if chroma_format_idc != 3 else 12):
                        if u(1):
                            sz = 16 if idx < 6 else 64
                            last = nxt = 8
                            for _ in range(sz):
                                if nxt != 0:
                                    nxt = (last + se() + 256) % 256
                                last = nxt if nxt != 0 else last
            ue()
            poc = ue()
            if poc == 0:
                ue()
            elif poc == 1:
                u(1)
                se()
                se()
                for _ in range(ue()):
                    se()
            ue()
            u(1)
            w_mbs = ue() + 1
            h_map = ue() + 1
            frame_mbs_only = u(1)
            if not frame_mbs_only:
                u(1)
            u(1)
            crop = u(1)
            cl = cr = ct = cb = 0
            if crop:
                cl, cr, ct, cb = ue(), ue(), ue(), ue()
            sub_w = 1 if chroma_format_idc in (0, 3) else 2
            sub_h = 2 if chroma_format_idc == 1 else 1
            w = w_mbs * 16 - (cl + cr) * sub_w
            h = (2 - frame_mbs_only) * h_map * 16 - (ct + cb) * (sub_h * (2 - frame_mbs_only))
            if w > 0 and h > 0:
                self.width = w
                self.height = h
        except Exception:
            pass

    def connect_and_start(self, connect_timeout_s: float = 10.0) -> None:
        self.sock = socket.create_connection((self.host, self.port), timeout=connect_timeout_s)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        code, _, _ = self._send_rtsp_cmd("OPTIONS", self.url, 1)
        if code != 200:
            raise RuntimeError(f"RTSP OPTIONS failed with status {code}")

        code, _, sdp = self._send_rtsp_cmd("DESCRIBE", self.url, 2, {"Accept": "application/sdp"})
        if code != 200:
            raise RuntimeError(f"RTSP DESCRIBE failed with status {code}")

        # Parse sprop-parameter-sets & track control URI from SDP
        control_uri = f"{self.url.rstrip('/')}/trackID=0"
        for line in sdp.splitlines():
            line = line.strip()
            if line.startswith("a=control:"):
                ctrl = line.split(":", 1)[1].strip()
                if ctrl.startswith("rtsp://"):
                    control_uri = ctrl
                elif ctrl != "*":
                    control_uri = f"{self.url.rstrip('/')}/{ctrl.lstrip('/')}"
            elif "sprop-parameter-sets=" in line:
                m = re.search(r"sprop-parameter-sets=([^;\s]+)", line)
                if m:
                    for b64_nal in m.group(1).split(","):
                        if b64_nal:
                            self.sprop_nals.append(base64.b64decode(b64_nal))

        self._probe_sps_dimensions()

        code, setup_hdrs, _ = self._send_rtsp_cmd(
            "SETUP",
            control_uri,
            3,
            {"Transport": "RTP/AVP/TCP;unicast;interleaved=0-1"},
        )
        if code != 200:
            raise RuntimeError(f"RTSP SETUP failed with status {code}")
        session_id = setup_hdrs.get("session", "").split(";")[0].strip()

        # Launch low-latency FFmpeg H.264 -> raw BGR24 pipe decoder.
        # Avoid `-fflags nobuffer` (which discards probed opening IDR packets) and
        # avoid `-flags2 +showall` (which emits reference-less gray frames before IDR lock).
        ffmpeg = find_binary("ffmpeg")
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "warning",
            "-probesize",
            "32768",
            "-analyzeduration",
            "0",
            "-flags",
            "low_delay",
            "-threads",
            "1",
            "-f",
            "h264",
            "-framerate",
            str(round(self.nominal_fps)),
            "-i",
            "pipe:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        self.decoder_proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        assert self.decoder_proc.stdin is not None
        for nal in self.sprop_nals:
            self.decoder_proc.stdin.write(b"\x00\x00\x00\x01" + nal)

        code, _, _ = self._send_rtsp_cmd("PLAY", self.url, 4, {"Session": session_id, "Range": "npt=0.000-"})
        if code != 200:
            raise RuntimeError(f"RTSP PLAY failed with status {code}")

        threading.Thread(target=self._rtp_read_loop, daemon=True).start()
        threading.Thread(target=self._decoder_stderr_loop, daemon=True).start()

    def _decoder_stderr_loop(self) -> None:
        assert self.decoder_proc is not None and self.decoder_proc.stderr is not None
        err_keywords = (
            "error while decoding",
            "concealing",
            "corrupt",
            "invalid data",
            "unavailable",
            "overread",
            "negative number",
            "cbp too large",
            "out of range",
            "missing picture",
        )
        for raw_line in iter(self.decoder_proc.stderr.readline, b""):
            if self.stop_event.is_set():
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            low = line.lower()
            if any(k in low for k in err_keywords):
                with self.lock:
                    self.total_decoder_errors += 1
                    self.last_decoder_err_msg = line[:140]

    def _recv_exact(self, n: int) -> Optional[bytes]:
        assert self.sock is not None
        buf = bytearray()
        if self._rx_buf:
            take = min(n, len(self._rx_buf))
            buf.extend(self._rx_buf[:take])
            del self._rx_buf[:take]
        while len(buf) < n and not self.stop_event.is_set():
            try:
                chunk = self.sock.recv(n - len(buf))
                if not chunk:
                    return None
                buf.extend(chunk)
            except socket.timeout:
                continue
            except OSError:
                return None
        return bytes(buf) if len(buf) == n else None

    def _rtp_read_loop(self) -> None:
        assert self.sock is not None and self.decoder_proc is not None and self.decoder_proc.stdin is not None
        self.sock.settimeout(0.5)
        fua_buffer = bytearray()
        fua_active = False
        fua_is_idr = False
        fua_corrupted = False
        synced_to_idr = False

        try:
            while not self.stop_event.is_set():
                hdr1 = self._recv_exact(1)
                if hdr1 is None:
                    break
                if hdr1 != b"$":
                    # Drain stray RTSP text line if keepalive response arrives
                    continue
                hdr3 = self._recv_exact(3)
                if hdr3 is None:
                    break
                channel = hdr3[0]
                plen = struct.unpack(">H", hdr3[1:3])[0]
                pkt = self._recv_exact(plen)
                if pkt is None:
                    break

                if channel != 0 or len(pkt) < 13:
                    continue

                now = time.monotonic()
                b0, _b1, seq, rtp_ts = struct.unpack(">BBHI", pkt[:8])
                csrc_cnt = b0 & 0x0F
                ext_bit = bool(b0 & 0x10)
                pay_off = 12 + 4 * csrc_cnt
                if ext_bit and len(pkt) >= pay_off + 4:
                    ext_words = struct.unpack(">H", pkt[pay_off + 2 : pay_off + 4])[0]
                    pay_off += 4 + 4 * ext_words
                if pay_off >= len(pkt):
                    continue
                payload = pkt[pay_off:]

                seq_gap = 0
                with self.lock:
                    if self.first_rtp_wall is None:
                        self.first_rtp_wall = now
                    self.last_rtp_wall = now
                    self.total_rtp_packets += 1
                    self.byte_window.append((now, len(pkt)))
                    cutoff = now - 1.0
                    while self.byte_window and self.byte_window[0][0] < cutoff:
                        self.byte_window.popleft()

                    if self.prev_seq is not None:
                        diff_seq = (seq - self.prev_seq) & 0xFFFF
                        if 1 < diff_seq < 30000:
                            seq_gap = diff_seq - 1
                            self.total_rtp_lost += seq_gap
                    self.prev_seq = seq

                    # Unwrap 32-bit 90kHz RTP timestamp
                    if self.prev_rtp_ts_raw is None:
                        self.rtp_ts0 = rtp_ts
                        self.rtp_ts_unwrapped = rtp_ts
                    else:
                        delta_ts = (rtp_ts - self.prev_rtp_ts_raw) & 0xFFFFFFFF
                        if delta_ts < 0x80000000:
                            self.rtp_ts_unwrapped += delta_ts
                    self.prev_rtp_ts_raw = rtp_ts

                    # RFC-3550 inter-arrival jitter & media-vs-wallclock lag
                    media_elapsed_s = (self.rtp_ts_unwrapped - (self.rtp_ts0 or 0)) / 90000.0
                    wall_elapsed_s = now - self.first_rtp_wall
                    transit = wall_elapsed_s - media_elapsed_s
                    if self.prev_transit is not None:
                        d = abs(transit - self.prev_transit)
                        self.jitter_s += (d - self.jitter_s) / 16.0
                    self.prev_transit = transit

                    raw_offset_ms = transit * 1000.0
                    self.min_offset_ms = min(self.min_offset_ms + 0.01, raw_offset_ms)
                    self.lag_ms = max(0.0, raw_offset_ms - self.min_offset_ms)

                # RFC-6184 H.264 NAL depacketization -> Annex-B
                nal_hdr = payload[0]
                nal_type = nal_hdr & 0x1F
                out_bytes = b""

                if 1 <= nal_type <= 23:
                    fua_active = False
                    fua_buffer.clear()
                    if nal_type == 5:
                        synced_to_idr = True
                    if nal_type in (7, 8, 6, 5) or synced_to_idr:
                        out_bytes = b"\x00\x00\x00\x01" + payload
                elif nal_type == 24:  # STAP-A
                    fua_active = False
                    fua_buffer.clear()
                    chunks = []
                    idx = 1
                    while idx + 2 <= len(payload):
                        nsz = struct.unpack(">H", payload[idx : idx + 2])[0]
                        idx += 2
                        if idx + nsz <= len(payload):
                            sub = payload[idx : idx + nsz]
                            if sub and (sub[0] & 0x1F) == 5:
                                synced_to_idr = True
                            if sub and ((sub[0] & 0x1F) in (7, 8, 6, 5) or synced_to_idr):
                                chunks.append(b"\x00\x00\x00\x01" + sub)
                        idx += nsz
                    out_bytes = b"".join(chunks)
                elif nal_type == 28 and len(payload) >= 2:  # FU-A
                    fu_hdr = payload[1]
                    start_bit = bool(fu_hdr & 0x80)
                    end_bit = bool(fu_hdr & 0x40)
                    orig_type = fu_hdr & 0x1F
                    reconstructed_nal_hdr = bytes([(nal_hdr & 0xE0) | orig_type])
                    if start_bit:
                        if orig_type == 5 or synced_to_idr:
                            fua_buffer.clear()
                            fua_buffer.extend(b"\x00\x00\x00\x01")
                            fua_buffer.extend(reconstructed_nal_hdr)
                            fua_buffer.extend(payload[2:])
                            fua_active = True
                            fua_is_idr = orig_type == 5
                            fua_corrupted = False
                        else:
                            fua_active = False
                            fua_is_idr = False
                    elif fua_active:
                        if seq_gap > 0:
                            fua_corrupted = True
                        # Even if seq_gap > 0 once synced, forward partial P-slice on end_bit so
                        # H.264 decoder detects and logs real macroblock slice corruption!
                        fua_buffer.extend(payload[2:])
                        if end_bit:
                            if synced_to_idr:
                                out_bytes = bytes(fua_buffer)
                            elif fua_is_idr and not fua_corrupted:
                                # Only lock onto initial IDR once all FU-A fragments arrive intact
                                synced_to_idr = True
                                out_bytes = bytes(fua_buffer)
                            fua_buffer.clear()
                            fua_active = False
                            fua_is_idr = False
                            fua_corrupted = False

                if out_bytes:
                    try:
                        self.decoder_proc.stdin.write(out_bytes)
                    except OSError:
                        break
        finally:
            self.eof_event.set()
            try:
                if self.decoder_proc and self.decoder_proc.stdin:
                    self.decoder_proc.stdin.close()
            except OSError:
                pass

    def get_stall_status(self) -> Tuple[bool, float]:
        """Read-only stall probe for the watchdog thread (never resets counters)."""
        now = time.monotonic()
        with self.lock:
            started = self.first_rtp_wall is not None
            idle_s = (now - self.last_rtp_wall) if self.last_rtp_wall is not None else 0.0
            return started, idle_s

    def snapshot_transport_stats(self) -> Dict[str, Any]:
        """Return a non-destructive read-only snapshot of wire & decoder telemetry."""
        now = time.monotonic()
        with self.lock:
            cutoff = now - 1.0
            while self.byte_window and self.byte_window[0][0] < cutoff:
                self.byte_window.popleft()
            bits = sum(sz for _, sz in self.byte_window) * 8.0
            kbps = bits / 1000.0
            idle_s = (now - self.last_rtp_wall) if self.last_rtp_wall is not None else 0.0
            started = self.first_rtp_wall is not None
            return {
                "started": started,
                "idle_s": idle_s,
                "wire_kbps": round(kbps, 1),
                "lag_ms": round(self.lag_ms, 1),
                "jitter_ms": round(self.jitter_s * 1000.0, 2),
                "rtp_lost_total": self.total_rtp_lost,
                "decoder_err_total": self.total_decoder_errors,
                "last_decoder_err": self.last_decoder_err_msg,
            }

    def read_bgr_frame(self) -> Optional[np.ndarray]:
        assert self.decoder_proc is not None and self.decoder_proc.stdout is not None
        frame_nbytes = self.width * self.height * 3
        buf = bytearray()
        while len(buf) < frame_nbytes and not self.stop_event.is_set():
            chunk = self.decoder_proc.stdout.read(frame_nbytes - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        if len(buf) < frame_nbytes:
            return None
        return np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, 3)).copy()

    def close(self) -> None:
        self.stop_event.set()
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
        if self.decoder_proc is not None:
            try:
                if self.decoder_proc.stdin and not self.decoder_proc.stdin.closed:
                    self.decoder_proc.stdin.close()
            except OSError:
                pass
            if self.decoder_proc.poll() is None:
                self.decoder_proc.terminate()
                try:
                    self.decoder_proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.decoder_proc.kill()


# ---------------------------------------------------------------------------
# Anomaly Episode Tracker, JSONL Logger & Dashboard Builder
# ---------------------------------------------------------------------------
class StreamQualityMonitor:
    def __init__(
        self,
        out_dir: Path,
        min_bitrate_kbps: float = 750.0,
        stall_threshold_s: float = 0.45,
        lag_threshold_ms: float = 300.0,
    ) -> None:
        self.out_dir = out_dir
        self.snap_dir = out_dir / "snapshots"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if self.snap_dir.exists():
            for old_f in self.snap_dir.glob("*.jpg"):
                old_f.unlink(missing_ok=True)
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = out_dir / "events.jsonl"
        self.jsonl_file = self.jsonl_path.open("w", encoding="utf-8")

        self.min_bitrate_kbps = min_bitrate_kbps
        self.stall_threshold_s = stall_threshold_s
        self.lag_threshold_ms = lag_threshold_ms

        self.console = Console()
        self.event_seq = 0
        self.active: Dict[str, ActiveEpisode] = {}
        self.events: List[AnomalyEvent] = []
        self.completed_spans: List[Tuple[str, float, float]] = []
        self.lock = threading.Lock()

        # Consecutive frame counters for hysteresis (prevents single-frame flicker)
        self.streaks: Dict[str, int] = collections.Counter()
        self.baseline_kbps: float = 3800.0
        self.baseline_sharpness: float = 65.0
        self.last_frame_bgr: Optional[np.ndarray] = None
        self.start_mono: float = time.monotonic()

        # Time-series telemetry history for dashboard plotting
        self.ts_history: List[Dict[str, float]] = []

    def _save_snapshot(self, event_id: int, anomaly_type: str, stream_t: float, bgr: Optional[np.ndarray], detail: str) -> Optional[str]:
        if bgr is None:
            return None
        vis = bgr.copy()
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 56), (15, 15, 160), -1)
        banner = f"[#{event_id} {anomaly_type}] t={stream_t:.2f}s | {detail}"
        cv2.putText(vis, banner[:105], (14, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        fname = f"event_{event_id:02d}_{anomaly_type.lower()}_t{stream_t:05.1f}s.jpg"
        fpath = self.snap_dir / fname
        cv2.imwrite(str(fpath), vis, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        return str(fpath)

    def trigger_or_update(
        self,
        anomaly_type: str,
        severity: str,
        is_active: bool,
        stream_t: float,
        metric_val: float,
        message: str,
        metrics: Dict[str, float],
        bgr: Optional[np.ndarray] = None,
    ) -> None:
        now = time.monotonic()
        utc_now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self.lock:
            if is_active:
                if anomaly_type not in self.active:
                    self.event_seq += 1
                    eid = self.event_seq
                    snap = self._save_snapshot(eid, anomaly_type, stream_t, bgr if bgr is not None else self.last_frame_bgr, message)
                    ep = ActiveEpisode(
                        event_id=eid,
                        anomaly_type=anomaly_type,
                        severity=severity,
                        start_stream_s=stream_t,
                        start_mono=now,
                        peak_metric=metric_val,
                        snapshot=snap,
                    )
                    self.active[anomaly_type] = ep
                    ev = AnomalyEvent(
                        event_id=eid,
                        anomaly_type=anomaly_type,
                        severity=severity,
                        status="START",
                        wall_utc=utc_now,
                        stream_time_s=round(stream_t, 2),
                        duration_s=0.0,
                        message=message,
                        metrics=metrics,
                        snapshot=snap,
                    )
                    self._record_event(ev)
                else:
                    ep = self.active[anomaly_type]
                    ep.peak_metric = max(ep.peak_metric, metric_val)
            else:
                if anomaly_type in self.active:
                    ep = self.active.pop(anomaly_type)
                    dur = max(0.03, stream_t - ep.start_stream_s)
                    self.completed_spans.append((anomaly_type, ep.start_stream_s, stream_t))
                    ev = AnomalyEvent(
                        event_id=ep.event_id,
                        anomaly_type=anomaly_type,
                        severity=ep.severity,
                        status="RESOLVED",
                        wall_utc=utc_now,
                        stream_time_s=round(stream_t, 2),
                        duration_s=round(dur, 2),
                        message=f"{anomaly_type} cleared after {dur:.2f}s (peak={ep.peak_metric:.2f})",
                        metrics={"peak_metric": round(ep.peak_metric, 3)},
                        snapshot=ep.snapshot,
                    )
                    self._record_event(ev)

    def close_all_active(self, final_stream_t: float) -> None:
        for atype in list(self.active.keys()):
            self.trigger_or_update(atype, "INFO", False, final_stream_t, 0.0, "", {})
        self.jsonl_file.close()

    def _record_event(self, ev: AnomalyEvent) -> None:
        self.events.append(ev)
        self.jsonl_file.write(json.dumps(asdict(ev)) + "\n")
        self.jsonl_file.flush()
        color = "bold red" if ev.severity == "CRITICAL" else ("yellow" if ev.severity == "WARNING" else "cyan")
        tag = "ALERT" if ev.status == "START" else "CLEAR"
        self.console.print(f"[{color}][{tag} t={ev.stream_time_s:6.2f}s] {ev.anomaly_type:18s}[/{color}] {ev.message}")

    def update_streak(self, key: str, cond: bool) -> int:
        if cond:
            self.streaks[key] += 1
        else:
            self.streaks[key] = 0
        return self.streaks[key]

    def build_dashboard(self) -> Optional[Path]:
        if not self.ts_history:
            return None
        t = np.array([r["t"] for r in self.ts_history])
        kbps = np.array([r["wire_kbps"] for r in self.ts_history])
        lag = np.array([r["lag_ms"] for r in self.ts_history])
        jit = np.array([r["jitter_ms"] for r in self.ts_history])
        fps = np.array([r["fps"] for r in self.ts_history])
        mad = np.array([r["frame_mad"] for r in self.ts_history])
        blk = np.array([r["blockiness"] for r in self.ts_history])
        luma = np.array([r["luma_mean"] for r in self.ts_history])
        lstd = np.array([r["luma_std"] for r in self.ts_history])
        sharp = np.array([r["sharpness"] for r in self.ts_history])
        rlost = np.cumsum([r["rtp_lost_delta"] for r in self.ts_history])
        derr = np.cumsum([r["decoder_err_delta"] for r in self.ts_history])

        fig = plt.figure(figsize=(16, 12.5), dpi=150)
        fig.suptitle(
            "Real-Time Drone RTSP Stream QoS & Visual Defect Telemetry Dashboard",
            fontsize=14,
            fontweight="bold",
            y=0.985,
        )
        gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.36, wspace=0.22, top=0.93, bottom=0.05, left=0.06, right=0.96)

        # 1. Wire Bitrate
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.fill_between(t, 0, kbps, color="#3b82f6", alpha=0.25)
        ax1.plot(t, kbps, color="#1d4ed8", lw=1.7, label="Rolling Wire Bitrate (kbps)")
        ax1.axhline(self.min_bitrate_kbps, color="#dc2626", ls="--", lw=1.2, label=f"Low-Bitrate Floor ({self.min_bitrate_kbps:.0f} kbps)")
        ax1.set_title("1. Network Wire Bitrate (Catches Bitrate Drops)")
        ax1.set_xlabel("Stream Time (s)")
        ax1.set_ylabel("Bitrate (kbps)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="lower left", fontsize=8.5)

        # 2. Stream Lag, Jitter & FPS
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(t, lag, color="#dc2626", lw=1.7, label="RTP-vs-WallClock Lag (ms)")
        ax2.plot(t, jit, color="#f59e0b", lw=1.3, label="RFC-3550 Jitter (ms)")
        ax2.axhline(self.lag_threshold_ms, color="#dc2626", ls="--", lw=1.1, label=f"Lag Alert ({self.lag_threshold_ms:.0f} ms)")
        ax2_r = ax2.twinx()
        ax2_r.plot(t, fps, color="#0d9488", lw=1.2, alpha=0.8, label="Decoded FPS")
        ax2_r.set_ylabel("Frames / sec", color="#0d9488")
        ax2.set_title("2. Stream Lag, Network Stall & Arrival Jitter")
        ax2.set_xlabel("Stream Time (s)")
        ax2.set_ylabel("Latency / Jitter (ms)", color="#dc2626")
        ax2.grid(True, alpha=0.3)
        l1, lb1 = ax2.get_legend_handles_labels()
        l2, lb2 = ax2_r.get_legend_handles_labels()
        ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

        # 3. Frame Motion MAD (Frozen Picture Detector — clipped at 1.5 so hover vs freeze is clear)
        ax3 = fig.add_subplot(gs[1, 0])
        ax3.plot(t, np.minimum(mad, 1.5), color="#7c3aed", lw=1.5, label="Inter-Frame Motion MAD (clipped at 1.5)")
        ax3.axhline(0.08, color="#dc2626", ls="--", lw=1.2, label="Frozen Picture Threshold (0.08)")
        ax3.set_ylim(-0.05, 1.55)
        ax3.set_title("3. Temporal Motion Activity (Catches Stuck / Frozen Picture)")
        ax3.set_xlabel("Stream Time (s)")
        ax3.set_ylabel("Mean Abs Pixel Diff")
        ax3.grid(True, alpha=0.3)
        ax3.legend(loc="upper right", fontsize=8.5)

        # 4. 8x8 DCT Blockiness Ratio
        ax4 = fig.add_subplot(gs[1, 1])
        ax4.plot(t, blk, color="#ea580c", lw=1.6, label="8x8 Grid Boundary Ratio (R_block)")
        ax4.axhline(1.35, color="#dc2626", ls="--", lw=1.2, label="Macroblocking Alert (1.35)")
        ax4.set_title("4. Spatial Blockiness Metric (Catches Picture Going in Blocks)")
        ax4.set_xlabel("Stream Time (s)")
        ax4.set_ylabel("Boundary / Interior Ratio")
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc="upper right", fontsize=8.5)

        # 5. Luminance Mean & Std (Black / Gray / Overexposed Frames)
        ax5 = fig.add_subplot(gs[2, 0])
        ax5.plot(t, luma, color="#111827", lw=1.6, label="Mean Luma Y (0-255)")
        ax5.plot(t, lstd, color="#0284c7", lw=1.4, label="Luma Std Dev σ_Y (Flatness)")
        ax5.axhline(18.0, color="#dc2626", ls=":", lw=1.1, label="Black Floor (Y<18)")
        ax5.axhline(5.5, color="#0284c7", ls="--", lw=1.1, label="Flat Gray Limit (σ_Y<5.5)")
        ax5.set_title("5. Exposure & Signal Loss (Catches Black, Solid Gray & Glare)")
        ax5.set_xlabel("Stream Time (s)")
        ax5.set_ylabel("Luminance Units (8-bit)")
        ax5.grid(True, alpha=0.3)
        ax5.legend(loc="upper left", fontsize=8, ncol=2)

        # 6. Sharpness, RTP Packet Loss & Codec Corruption
        ax6 = fig.add_subplot(gs[2, 1])
        ax6.plot(t, sharp, color="#16a34a", lw=1.5, label="Optical Sharpness Var(∇²Y)")
        ax6.set_ylabel("Sharpness (Laplacian Var)", color="#16a34a")
        ax6_r = ax6.twinx()
        ax6_r.step(t, rlost, where="post", color="#dc2626", lw=1.6, label="Cumulative RTP Lost Pkts")
        ax6_r.step(t, derr, where="post", color="#9333ea", lw=1.5, ls="--", label="Cumulative Decoder MB Errors")
        ax6_r.set_ylabel("Packet Loss / Codec Errors", color="#dc2626")
        ax6.set_title("6. Optical Sharpness (Defocus/Jello) & RTP / Bitstream Corruption")
        ax6.set_xlabel("Stream Time (s)")
        ax6.grid(True, alpha=0.3)
        l1, lb1 = ax6.get_legend_handles_labels()
        l2, lb2 = ax6_r.get_legend_handles_labels()
        ax6.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

        chart_path = self.out_dir / "rtsp_dashboard.png"
        fig.savefig(chart_path)
        plt.close(fig)
        return chart_path


# ---------------------------------------------------------------------------
# Main Runner (Supports Full RTP+FFmpeg+OpenCV Pipeline AND Pure OpenCV Fallback)
# ---------------------------------------------------------------------------
def run_analyzer(
    url: str,
    out_dir: Path,
    duration_s: float = 34.0,
    backend: str = "rtp_hybrid",
    min_bitrate_kbps: float = 750.0,
) -> Tuple[List[AnomalyEvent], Optional[Path]]:
    monitor = StreamQualityMonitor(out_dir=out_dir, min_bitrate_kbps=min_bitrate_kbps)
    console = Console()
    console.print(f"[bold cyan]Connecting to RTSP stream:[/bold cyan] {url} (backend={backend}, max_duration={duration_s}s)")

    if backend == "opencv":
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            raise RuntimeError(f"OpenCV VideoCapture failed to open {url}")
        prev_gray = None
        t0 = time.monotonic()
        frame_times: Deque[float] = collections.deque(maxlen=30)
        try:
            while (time.monotonic() - t0) < duration_s:
                ok, bgr = cap.read()
                now = time.monotonic()
                el = now - t0
                if not ok or bgr is None:
                    break
                monitor.last_frame_bgr = bgr
                frame_times.append(now)
                fps = (len(frame_times) - 1) / max(1e-3, frame_times[-1] - frame_times[0]) if len(frame_times) > 2 else 30.0
                cv_m, prev_gray = compute_frame_cv_metrics(bgr, prev_gray)
                is_black = cv_m["luma_mean"] < 18.0 and cv_m["luma_p98"] < 32.0
                is_overexp = cv_m["overexp_frac"] > 0.50
                is_gray = (not is_black) and (not is_overexp) and (25.0 <= cv_m["luma_mean"] <= 225.0) and cv_m["luma_std"] < 5.5 and cv_m["sat_mean"] < 12.0
                is_blocky = cv_m["blockiness"] > 1.35
                is_visually_clean = not (is_black or is_gray or is_overexp or is_blocky)
                if el > 1.2 and is_visually_clean and cv_m["sharpness"] > 20.0:
                    monitor.baseline_sharpness = 0.96 * monitor.baseline_sharpness + 0.04 * cv_m["sharpness"]
                is_blur = el > 2.0 and is_visually_clean and cv_m["sharpness"] < min(18.0, 0.25 * monitor.baseline_sharpness)
                is_frozen = is_visually_clean and (not is_blur) and cv_m["frame_mad"] < 0.08 and cv_m["changed_frac"] < 0.0002
                monitor.trigger_or_update("BLACK_FRAME", "CRITICAL", monitor.update_streak("black", is_black) >= 4, el, cv_m["luma_mean"], f"Black frame (mean Y={cv_m['luma_mean']})", cv_m, bgr)
                monitor.trigger_or_update("GRAY_FRAME", "CRITICAL", monitor.update_streak("gray", is_gray) >= 4, el, cv_m["luma_std"], f"Gray frame (std Y={cv_m['luma_std']})", cv_m, bgr)
                monitor.trigger_or_update("FROZEN_FRAME", "CRITICAL", monitor.update_streak("frozen", is_frozen) >= 12, el, cv_m["frame_mad"], f"Picture stuck (MAD={cv_m['frame_mad']})", cv_m, bgr)
                monitor.trigger_or_update("MACROBLOCKING", "WARNING", monitor.update_streak("blocky", is_blocky) >= 4, el, cv_m["blockiness"], f"Blockiness R={cv_m['blockiness']}", cv_m, bgr)
                monitor.trigger_or_update("BLUR_DEFOCUS", "WARNING", monitor.update_streak("blur", is_blur) >= 6, el, cv_m["sharpness"], f"Optical blur (sharpness={cv_m['sharpness']})", cv_m, bgr)
                monitor.trigger_or_update("OVEREXPOSED", "WARNING", monitor.update_streak("overexp", is_overexp) >= 5, el, cv_m["overexp_frac"] * 100.0, f"Overexposed ({cv_m['overexp_frac']*100:.1f}%)", cv_m, bgr)
                monitor.ts_history.append({**cv_m, "t": el, "wire_kbps": 0.0, "lag_ms": 0.0, "jitter_ms": 0.0, "fps": fps, "rtp_lost_delta": 0.0, "decoder_err_delta": 0.0})
        finally:
            cap.release()
            monitor.close_all_active(time.monotonic() - t0)
        chart = monitor.build_dashboard()
        return monitor.events, chart

    # Full 3-Layer Native RTSP/RTP + Low-Latency FFmpeg + OpenCV Analyzer
    rx = RTSPTransportReceiver(url)
    rx.connect_and_start()
    console.print(f"[green]Stream negotiated:[/green] {rx.width}x{rx.height} @ {rx.nominal_fps:.1f} fps")

    t0 = time.monotonic()
    watchdog_stop = threading.Event()

    def _stall_watchdog() -> None:
        while not watchdog_stop.is_set() and not rx.eof_event.is_set():
            time.sleep(0.08)
            el = time.monotonic() - t0
            if el > duration_s:
                rx.close()
                break
            started, idle_s = rx.get_stall_status()
            if started and not rx.eof_event.is_set():
                stalled = idle_s > monitor.stall_threshold_s
                if stalled:
                    monitor.trigger_or_update(
                        "STREAM_STALL",
                        "CRITICAL",
                        True,
                        el,
                        idle_s * 1000.0,
                        f"No RTP video packets for {idle_s*1000:.0f} ms (network/encoder freeze)",
                        {"idle_ms": round(idle_s * 1000.0, 1)},
                    )
                else:
                    monitor.trigger_or_update("STREAM_STALL", "CRITICAL", False, el, 0.0, "", {})

    wd_thread = threading.Thread(target=_stall_watchdog, daemon=True)
    wd_thread.start()

    prev_gray: Optional[np.ndarray] = None
    frame_times: Deque[float] = collections.deque(maxlen=25)
    frame_idx = 0
    prev_rtp_lost_total = 0
    prev_dec_err_total = 0

    try:
        while (time.monotonic() - t0) < duration_s:
            bgr = rx.read_bgr_frame()
            if bgr is None:
                break
            now = time.monotonic()
            el = now - t0
            frame_idx += 1
            monitor.last_frame_bgr = bgr
            frame_times.append(now)
            fps = (
                (len(frame_times) - 1) / max(1e-3, frame_times[-1] - frame_times[0])
                if len(frame_times) > 3
                else rx.nominal_fps
            )

            # Clear any active STREAM_STALL as soon as frames resume
            monitor.trigger_or_update("STREAM_STALL", "CRITICAL", False, el, 0.0, "", {})

            tp = rx.snapshot_transport_stats()
            rtp_lost_delta = max(0, tp["rtp_lost_total"] - prev_rtp_lost_total)
            prev_rtp_lost_total = tp["rtp_lost_total"]
            dec_err_delta = max(0, tp["decoder_err_total"] - prev_dec_err_total)
            prev_dec_err_total = tp["decoder_err_total"]
            cv_m, prev_gray = compute_frame_cv_metrics(bgr, prev_gray)

            # Evaluate pixel conditions
            is_black = cv_m["luma_mean"] < 18.0 and cv_m["luma_p98"] < 32.0
            is_overexp = cv_m["overexp_frac"] > 0.50
            is_gray = (
                frame_idx > 10
                and (not is_black)
                and (not is_overexp)
                and (25.0 <= cv_m["luma_mean"] <= 225.0)
                and cv_m["luma_std"] < 5.5
                and cv_m["sat_mean"] < 12.0
            )
            is_blocky = cv_m["blockiness"] > 1.35

            # Update clean-scene sharpness & bitrate baselines on healthy frames after warmup
            is_visually_clean = not (is_black or is_gray or is_overexp or is_blocky)
            if el > 1.2 and is_visually_clean and cv_m["sharpness"] > 20.0:
                monitor.baseline_sharpness = 0.96 * monitor.baseline_sharpness + 0.04 * cv_m["sharpness"]
            if el > 1.2 and tp["wire_kbps"] > 1200.0 and tp["lag_ms"] < 150.0:
                monitor.baseline_kbps = 0.96 * monitor.baseline_kbps + 0.04 * tp["wire_kbps"]

            is_blur = (
                el > 2.0
                and (not is_black)
                and (not is_gray)
                and (not is_overexp)
                and (not is_blocky)
                and cv_m["sharpness"] < min(18.0, 0.25 * monitor.baseline_sharpness)
            )
            is_frozen = (
                frame_idx > 3
                and (not is_black)
                and (not is_gray)
                and (not is_overexp)
                and (not is_blocky)
                and (not is_blur)
                and cv_m["frame_mad"] < 0.08
                and cv_m["changed_frac"] < 0.0002
            )
            is_low_br = el > 2.0 and (
                tp["wire_kbps"] < monitor.min_bitrate_kbps or tp["wire_kbps"] < 0.25 * monitor.baseline_kbps
            )
            is_lagging = el > 1.0 and tp["lag_ms"] > monitor.lag_threshold_ms
            has_pkt_loss = rtp_lost_delta > 0
            has_dec_err = dec_err_delta > 0

            # Trigger stateful alerts with frame-count hysteresis
            monitor.trigger_or_update(
                "BLACK_FRAME",
                "CRITICAL",
                monitor.update_streak("black", is_black) >= 4,
                el,
                cv_m["luma_mean"],
                f"Black frame detected (mean Y={cv_m['luma_mean']:.1f}, P98={cv_m['luma_p98']:.1f})",
                cv_m,
                bgr,
            )
            monitor.trigger_or_update(
                "GRAY_FRAME",
                "CRITICAL",
                monitor.update_streak("gray", is_gray) >= 4,
                el,
                cv_m["luma_std"],
                f"Solid gray/flat loss-of-signal frame (std Y={cv_m['luma_std']:.2f}, sat={cv_m['sat_mean']:.1f})",
                cv_m,
                bgr,
            )
            # Use falling-edge hysteresis (3 non-frozen frames to clear) so a 1-frame IDR
            # quantization ripple inside a frozen stream doesn't split one freeze into two episodes.
            frozen_on = monitor.update_streak("frozen", is_frozen) >= 12
            frozen_clear = monitor.update_streak("not_frozen", not is_frozen) >= 3
            frozen_active = frozen_on or ("FROZEN_FRAME" in monitor.active and not frozen_clear)
            monitor.trigger_or_update(
                "FROZEN_FRAME",
                "CRITICAL",
                frozen_active,
                el,
                cv_m["frame_mad"],
                f"Picture is stuck/frozen (MAD={cv_m['frame_mad']:.3f}, changed={cv_m['changed_frac']*100:.3f}%)",
                cv_m,
                bgr,
            )
            monitor.trigger_or_update(
                "MACROBLOCKING",
                "WARNING",
                monitor.update_streak("blocky", is_blocky) >= 4,
                el,
                cv_m["blockiness"],
                f"Picture going in blocks (8x8 grid ratio R_block={cv_m['blockiness']:.2f} > 1.35)",
                cv_m,
                bgr,
            )
            monitor.trigger_or_update(
                "LOW_BITRATE",
                "WARNING",
                monitor.update_streak("low_br", is_low_br) >= 8,
                el,
                tp["wire_kbps"],
                f"Bitrate fell to {tp['wire_kbps']:.0f} kbps (baseline ~{monitor.baseline_kbps:.0f} kbps)",
                {"wire_kbps": tp["wire_kbps"], "baseline_kbps": round(monitor.baseline_kbps, 1)},
                bgr,
            )
            monitor.trigger_or_update(
                "STREAM_LAG",
                "WARNING",
                monitor.update_streak("lag", is_lagging) >= 4,
                el,
                tp["lag_ms"],
                f"Picture lagging behind real-time by +{tp['lag_ms']:.0f} ms (jitter={tp['jitter_ms']:.1f} ms)",
                {"lag_ms": tp["lag_ms"], "jitter_ms": tp["jitter_ms"]},
                bgr,
            )
            monitor.trigger_or_update(
                "BLUR_DEFOCUS",
                "WARNING",
                monitor.update_streak("blur", is_blur) >= 6,
                el,
                cv_m["sharpness"],
                f"Severe optical/vibration blur (sharpness={cv_m['sharpness']:.1f} vs baseline {monitor.baseline_sharpness:.1f})",
                cv_m,
                bgr,
            )
            monitor.trigger_or_update(
                "OVEREXPOSED",
                "WARNING",
                monitor.update_streak("overexp", is_overexp) >= 5,
                el,
                cv_m["overexp_frac"] * 100.0,
                f"Sensor solar blowout ({cv_m['overexp_frac']*100:.1f}% pixels clipped >=245)",
                cv_m,
                bgr,
            )

            # Packet-loss & bitstream-corruption episodes (stay active across a 12-frame decay window)
            loss_hold = monitor.update_streak("no_loss", not has_pkt_loss)
            monitor.trigger_or_update(
                "RTP_PACKET_LOSS",
                "CRITICAL",
                has_pkt_loss or ("RTP_PACKET_LOSS" in monitor.active and loss_hold < 12),
                el,
                float(tp["rtp_lost_total"]),
                f"RTP sequence packet loss detected (+{rtp_lost_delta} lost, total={tp['rtp_lost_total']})",
                {"lost_delta": float(rtp_lost_delta), "lost_total": float(tp["rtp_lost_total"])},
                bgr,
            )

            dec_hold = monitor.update_streak("no_dec_err", not has_dec_err)
            monitor.trigger_or_update(
                "DECODER_CORRUPTION",
                "CRITICAL",
                has_dec_err or ("DECODER_CORRUPTION" in monitor.active and dec_hold < 12),
                el,
                float(tp["decoder_err_total"]),
                f"H.264 macroblock/slice decode corruption ({tp['last_decoder_err']})",
                {"decoder_err_total": float(tp["decoder_err_total"])},
                bgr,
            )

            monitor.ts_history.append(
                {
                    "t": round(el, 3),
                    "wire_kbps": tp["wire_kbps"],
                    "lag_ms": tp["lag_ms"],
                    "jitter_ms": tp["jitter_ms"],
                    "fps": round(fps, 2),
                    "rtp_lost_delta": float(rtp_lost_delta),
                    "decoder_err_delta": float(dec_err_delta),
                    **cv_m,
                }
            )
    finally:
        watchdog_stop.set()
        rx.close()
        final_el = time.monotonic() - t0
        monitor.close_all_active(final_el)

    chart = monitor.build_dashboard()
    summary = {
        "url": url,
        "frames_analyzed": frame_idx,
        "duration_s": round(final_el, 2),
        "total_rtp_lost": rx.total_rtp_lost,
        "total_decoder_errors": rx.total_decoder_errors,
        "incidents_started": sum(1 for e in monitor.events if e.status == "START"),
        "anomaly_types_caught": sorted({e.anomaly_type for e in monitor.events if e.status == "START"}),
        "events_jsonl": str(monitor.jsonl_path),
        "dashboard_png": str(chart) if chart else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render summary table
    tbl = Table(title=f"RTSP Stream Analysis Summary ({frame_idx} frames / {final_el:.1f}s)")
    tbl.add_column("ID", justify="right")
    tbl.add_column("Time (s)", justify="right")
    tbl.add_column("Anomaly Type", style="bold")
    tbl.add_column("Severity")
    tbl.add_column("Diagnostic Details")
    for ev in monitor.events:
        if ev.status == "START":
            tbl.add_row(str(ev.event_id), f"{ev.stream_time_s:.2f}", ev.anomaly_type, ev.severity, ev.message)
    console.print(tbl)
    console.print(f"Saved JSONL alerts: {monitor.jsonl_path}")
    if chart:
        console.print(f"Saved QoS Dashboard: {chart}")
    return monitor.events, chart


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze a live drone RTSP video stream for freezes, dropouts, lag & blockiness.")
    parser.add_argument("--url", default="rtsp://127.0.0.1:8554/drone", help="RTSP stream URL.")
    parser.add_argument("--duration", type=float, default=34.0, help="Max analysis duration in seconds.")
    parser.add_argument("--backend", choices=["rtp_hybrid", "opencv"], default="rtp_hybrid", help="Capture/probe engine.")
    parser.add_argument("--min-bitrate-kbps", type=float, default=750.0, help="Low-bitrate threshold in kbps.")
    parser.add_argument("--out", type=Path, default=Path("outputs/rtsp/latest"), help="Output directory for logs/snapshots/plots.")
    args = parser.parse_args()

    run_analyzer(
        url=args.url,
        out_dir=args.out,
        duration_s=args.duration,
        backend=args.backend,
        min_bitrate_kbps=args.min_bitrate_kbps,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
