#!/usr/bin/env python3
"""
Drone Video RTSP/1.0 Stream Simulator & Fault Injector
======================================================
Serves a genuine RFC-2326 RTSP/1.0 + RFC-6184 H.264 RTP stream (supporting BOTH
RTP-over-TCP interleaved framing and RTP-over-UDP unicast) from stored drone
footage (`rtsp/test_footage.mov` or any MP4/MOV file).

Architecture:
  - Extracts Annex-B H.264 Access Units (frames) + SPS/PPS parameter sets via
    FFmpeg (`h264_mp4toannexb`) into memory (~12-16 MB) at startup in <0.2s.
  - Paces frames at deterministic 30.000 fps (90 kHz RTP clock, delta=3000/frame)
    and packetizes NAL units per RFC 6184 (Single NAL + FU-A fragmentation at
    1360-byte payload MTU, Marker=1 on end-of-frame, in-band SPS/PPS on every IDR).
  - Supports `--mode clean` and `--mode chaos` (injects both visual/bitrate faults
    AND live network-layer RTP stalls/lag + wire RTP packet loss).

Usage:
    .venv/bin/python rtsp_testing/rtsp_simulator.py --mode chaos --port 8554
"""

from __future__ import annotations

import argparse
import base64
import collections
import random
import re
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rtsp_testing.prepare_proxy import build_chaos_proxy, build_clean_proxy, find_binary


@dataclass
class RTSPClientSession:
    session_id: str
    transport_mode: str  # "tcp" or "udp"
    tcp_sock: Optional[socket.socket] = None
    tcp_lock: threading.Lock = field(default_factory=threading.Lock)
    rtp_channel: int = 0
    udp_addr: Optional[Tuple[str, int]] = None
    playing: bool = False


def split_annexb_nals(bitstream: bytes) -> List[bytes]:
    """Split an Annex-B H.264 byte stream into raw NAL units (without start codes)."""
    # Normalize 4-byte start codes and split on 3-byte start codes
    nals: List[bytes] = []
    pattern = re.compile(b"\x00\x00\x01")
    starts = [m.start() for m in pattern.finditer(bitstream)]
    for idx, st in enumerate(starts):
        pay_start = st + 3
        if idx + 1 < len(starts):
            end = starts[idx + 1]
            # Strip optional leading zero of next 4-byte start code (00 00 00 01)
            if end > pay_start and bitstream[end - 1] == 0:
                end -= 1
        else:
            end = len(bitstream)
        nal = bitstream[pay_start:end]
        if nal:
            nals.append(nal)
    return nals


def load_h264_access_units(video_path: Path) -> Tuple[bytes, bytes, List[List[bytes]]]:
    """
    Extract (sps_nal, pps_nal, access_units) where each access_unit is the list
    of NAL units belonging to one video frame.
    """
    ffmpeg = find_binary("ffmpeg")
    res = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-an",
            "-c:v",
            "copy",
            "-bsf:v",
            "h264_mp4toannexb",
            "-f",
            "h264",
            "pipe:1",
        ],
        check=True,
        capture_output=True,
    )
    nals = split_annexb_nals(res.stdout)
    sps: Optional[bytes] = None
    pps: Optional[bytes] = None
    access_units: List[List[bytes]] = []
    cur_au: List[bytes] = []
    cur_has_vcl = False

    for nal in nals:
        ntype = nal[0] & 0x1F
        if ntype == 7:
            if sps is None:
                sps = nal
            if cur_has_vcl:
                access_units.append(cur_au)
                cur_au = []
                cur_has_vcl = False
            cur_au.append(nal)
        elif ntype == 8:
            if pps is None:
                pps = nal
            if cur_has_vcl:
                access_units.append(cur_au)
                cur_au = []
                cur_has_vcl = False
            cur_au.append(nal)
        elif ntype in (6, 9, 12):  # SEI, AUD, or Filler Data (12)
            if ntype in (6, 9) and cur_has_vcl:
                access_units.append(cur_au)
                cur_au = []
                cur_has_vcl = False
            if ntype in (6, 12):
                cur_au.append(nal)
        elif ntype in (1, 5):  # Coded non-IDR (1) or IDR (5) slice
            # Check first_mb_in_slice == 0 (Exp-Golomb '1' bit = MSB 0x80 of nal[1])
            first_mb_is_zero = len(nal) > 1 and bool(nal[1] & 0x80)
            if cur_has_vcl and first_mb_is_zero:
                access_units.append(cur_au)
                cur_au = []
                cur_has_vcl = False
            cur_au.append(nal)
            cur_has_vcl = True

    if cur_au and cur_has_vcl:
        access_units.append(cur_au)

    if sps is None or pps is None or not access_units:
        raise RuntimeError(f"Failed to extract H.264 SPS/PPS/frames from {video_path}")
    return sps, pps, access_units


def packetize_au_rfc6184(
    nals: List[bytes],
    rtp_ts: int,
    seq_start: int,
    ssrc: int = 0x44524F4E,
    mtu: int = 1360,
) -> Tuple[List[bytes], int]:
    """Packetize one H.264 frame's NAL units into RFC-6184 RTP packets."""
    payloads: List[Tuple[bytes, bool]] = []
    for nal_idx, nal in enumerate(nals):
        is_last_nal = nal_idx == (len(nals) - 1)
        if len(nal) <= mtu:
            payloads.append((nal, is_last_nal))
        else:
            nal_hdr = nal[0]
            fu_indicator = (nal_hdr & 0xE0) | 28  # FU-A
            nal_type = nal_hdr & 0x1F
            body = nal[1:]
            chunk_sz = mtu - 2
            offsets = list(range(0, len(body), chunk_sz))
            for c_idx, off in enumerate(offsets):
                frag = body[off : off + chunk_sz]
                is_first = c_idx == 0
                is_end = c_idx == (len(offsets) - 1)
                fu_header = (0x80 if is_first else 0x00) | (0x40 if is_end else 0x00) | nal_type
                payloads.append((bytes([fu_indicator, fu_header]) + frag, is_last_nal and is_end))

    pkts: List[bytes] = []
    seq = seq_start
    for pay, marker in payloads:
        m_pt = (0x80 if marker else 0x00) | 96
        hdr = struct.pack(">BBHII", 0x80, m_pt, seq & 0xFFFF, rtp_ts & 0xFFFFFFFF, ssrc)
        pkts.append(hdr + pay)
        seq = (seq + 1) & 0xFFFF
    return pkts, seq


def is_critical_h264_rtp_packet(rtp_pkt: bytes) -> bool:
    """Return True if packet carries SPS (7), PPS (8), IDR (5), or FU-A start."""
    if len(rtp_pkt) <= 13:
        return True
    nal_hdr = rtp_pkt[12]
    nal_type = nal_hdr & 0x1F
    if nal_type in (5, 7, 8, 24):
        return True
    if nal_type == 28:
        fu_hdr = rtp_pkt[13]
        orig_type = fu_hdr & 0x1F
        start_bit = bool(fu_hdr & 0x80)
        if orig_type in (5, 7, 8) or start_bit:
            return True
    return False


class DroneRTSPServer:
    def __init__(
        self,
        video_path: Path,
        host: str = "127.0.0.1",
        port: int = 8554,
        stream_path: str = "/drone",
        mode: str = "clean",
        loops: int = -1,
        fps: float = 30.0,
    ) -> None:
        self.video_path = video_path
        self.host = host
        self.port = port
        self.stream_path = stream_path if stream_path.startswith("/") else f"/{stream_path}"
        self.mode = mode
        self.loops = loops
        self.fps = fps

        self.sps, self.pps, self.access_units = load_h264_access_units(video_path)
        self.clip_duration_s = len(self.access_units) / self.fps
        self.sdp = self._build_sdp()

        self.sessions: Dict[str, RTSPClientSession] = {}
        self.sessions_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.play_started = threading.Event()
        self.resync_idr = threading.Event()

        self.udp_send_sock: Optional[socket.socket] = None
        self.server_udp_port: int = 50000
        self.rng = random.Random(42)
        self.current_seq: int = 100
        self.current_rtp_ts: int = 0
        self.idr_indices: List[int] = [
            i for i, au in enumerate(self.access_units) if any((n[0] & 0x1F) == 5 for n in au)
        ] or [0]

    @property
    def url(self) -> str:
        return f"rtsp://{self.host}:{self.port}{self.stream_path}"

    def _build_sdp(self) -> str:
        prof = self.sps[1:4].hex().upper() if len(self.sps) >= 4 else "42C01F"
        sprop = f"{base64.b64encode(self.sps).decode('ascii')},{base64.b64encode(self.pps).decode('ascii')}"
        lines = [
            "v=0",
            f"o=- 1 1 IN IP4 {self.host}",
            "s=DroneRTSPSimulator",
            f"c=IN IP4 {self.host}",
            "t=0 0",
            "m=video 0 RTP/AVP 96",
            "a=rtpmap:96 H264/90000",
            f"a=fmtp:96 packetization-mode=1;profile-level-id={prof};sprop-parameter-sets={sprop}",
            "a=control:trackID=0",
        ]
        return "\r\n".join(lines) + "\r\n"

    def _dispatch_rtp_packet(self, pkt: bytes) -> None:
        dead_ids = []
        with self.sessions_lock:
            active_sessions = [s for s in self.sessions.values() if s.playing]

        for sess in active_sessions:
            try:
                if sess.transport_mode == "tcp" and sess.tcp_sock is not None:
                    framed = struct.pack(">BBH", 0x24, sess.rtp_channel, len(pkt)) + pkt
                    with sess.tcp_lock:
                        sess.tcp_sock.sendall(framed)
                elif sess.transport_mode == "udp" and sess.udp_addr is not None and self.udp_send_sock is not None:
                    self.udp_send_sock.sendto(pkt, sess.udp_addr)
            except OSError:
                dead_ids.append(sess.session_id)

        if dead_ids:
            with self.sessions_lock:
                for sid in dead_ids:
                    self.sessions.pop(sid, None)

    def _pacer_loop(self) -> None:
        """Deterministic 30fps RTP frame pacer with live chaos network fault injection."""
        self.play_started.wait()
        if self.stop_event.is_set():
            return
        time.sleep(0.05)  # Allow initial RTSP client RTP receiver loop to enter recv()

        delay_queue: Deque[Tuple[float, bytes]] = collections.deque()
        seq = self.current_seq
        rtp_ts = self.current_rtp_ts
        ts_step = round(90000.0 / self.fps)
        total_frames_sent = 0
        max_frames = (self.loops * len(self.access_units)) if self.loops > 0 else None
        t0 = time.monotonic()
        was_idle = False

        while not self.stop_event.is_set():
            with self.sessions_lock:
                has_playing = any(s.playing for s in self.sessions.values())

            # Pause advancing the stream when no clients are connected so a subsequent
            # client (e.g., analyzer connecting after a VideoCapture probe) starts cleanly
            # on frame 0 / IDR rather than mid-GOP.
            if not has_playing:
                delay_queue.clear()
                was_idle = True
                time.sleep(0.02)
                continue

            if was_idle or self.resync_idr.is_set():
                was_idle = False
                self.resync_idr.clear()
                delay_queue.clear()
                if self.loops <= 0:
                    total_frames_sent = 0
                else:
                    # Snap forward to nearest IDR boundary if joining mid-clip
                    cur_au = total_frames_sent % len(self.access_units)
                    if cur_au not in self.idr_indices:
                        nxt_idr = next((idx for idx in self.idr_indices if idx > cur_au), len(self.access_units))
                        total_frames_sent += nxt_idr - cur_au
                t0 = time.monotonic() - (total_frames_sent / self.fps)
                time.sleep(0.03)

            if max_frames is not None and total_frames_sent >= max_frames and not delay_queue:
                print("[RTSP Simulator] Completed requested playback loop(s).", flush=True)
                self.stop_event.set()
                break

            now = time.monotonic()
            while delay_queue and delay_queue[0][0] <= now:
                _, ready_pkt = delay_queue.popleft()
                self._dispatch_rtp_packet(ready_pkt)

            if max_frames is not None and total_frames_sent >= max_frames:
                time.sleep(0.005)
                continue

            target_wall = t0 + (total_frames_sent / self.fps)
            wait_s = target_wall - time.monotonic()
            if wait_s > 0.002:
                time.sleep(min(wait_s, 0.01))
                continue

            au_idx = total_frames_sent % len(self.access_units)
            au_nals = list(self.access_units[au_idx])
            # Ensure SPS/PPS precede every IDR keyframe for instant mid-stream lock
            has_idr = any((n[0] & 0x1F) == 5 for n in au_nals)
            has_sps = any((n[0] & 0x1F) == 7 for n in au_nals)
            if has_idr and not has_sps:
                au_nals = [self.sps, self.pps, *au_nals]

            pkts, seq = packetize_au_rfc6184(au_nals, rtp_ts=rtp_ts, seq_start=seq)
            rtp_ts = (rtp_ts + ts_step) & 0xFFFFFFFF
            self.current_seq = seq
            self.current_rtp_ts = rtp_ts
            total_frames_sent += 1

            phase = (au_idx / self.fps)
            now = time.monotonic()

            for pkt in pkts:
                if self.mode == "chaos":
                    # Network Fault A (24.0s - 26.0s): 850ms Wire Freeze + Lag Spike
                    if 24.0 <= phase <= 26.0:
                        if phase < 24.85:
                            loop_base = t0 + ((total_frames_sent - 1) // len(self.access_units)) * self.clip_duration_s
                            release_t = loop_base + 24.85 + (phase - 24.0) * 0.85
                        else:
                            extra_delay = max(0.05, 0.78 * (1.0 - (phase - 24.85) / 1.35))
                            release_t = now + extra_delay
                        delay_queue.append((release_t, pkt))
                        continue

                    # Network Fault B (27.5s - 29.8s): 22% Wire RTP Packet Loss on P-slices
                    if 27.5 <= phase <= 29.8 and not is_critical_h264_rtp_packet(pkt) and self.rng.random() < 0.22:
                        continue

                if delay_queue:
                    release_t = max(now, delay_queue[-1][0] + 0.0004)
                    delay_queue.append((release_t, pkt))
                else:
                    self._dispatch_rtp_packet(pkt)

    def _read_rtsp_request(self, conn: socket.socket, buf: bytearray) -> Optional[Tuple[str, str, Dict[str, str]]]:
        conn.settimeout(0.5)
        while not self.stop_event.is_set():
            while buf and buf[0] == 0x24:
                if len(buf) < 4:
                    break
                plen = struct.unpack(">H", buf[2:4])[0]
                if len(buf) < 4 + plen:
                    break
                del buf[: 4 + plen]

            end_idx = buf.find(b"\r\n\r\n")
            if end_idx >= 0:
                raw_block = bytes(buf[:end_idx]).decode("utf-8", errors="replace")
                del buf[: end_idx + 4]
                lines = [ln for ln in raw_block.split("\r\n") if ln]
                if not lines:
                    continue
                parts = lines[0].split()
                if len(parts) < 2:
                    continue
                method, uri = parts[0].upper(), parts[1]
                headers: Dict[str, str] = {}
                for hline in lines[1:]:
                    if ":" in hline:
                        k, v = hline.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                return method, uri, headers

            try:
                chunk = conn.recv(4096)
                if not chunk:
                    return None
                buf.extend(chunk)
            except socket.timeout:
                continue
            except OSError:
                return None
        return None

    def _send_rtsp_response(
        self,
        conn: socket.socket,
        lock: threading.Lock,
        status: str,
        cseq: str,
        extra_headers: Optional[Dict[str, str]] = None,
        body: str = "",
    ) -> None:
        body_bytes = body.encode("utf-8")
        lines = [f"RTSP/1.0 {status}", f"CSeq: {cseq}", "Server: DroneRTSPSimulator/1.0"]
        if extra_headers:
            for k, v in extra_headers.items():
                lines.append(f"{k}: {v}")
        lines.append(f"Content-Length: {len(body_bytes)}")
        resp = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body_bytes
        try:
            with lock:
                conn.sendall(resp)
        except OSError:
            pass

    def handle_client(self, conn: socket.socket, addr: Tuple[str, int]) -> None:
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        send_lock = threading.Lock()
        buf = bytearray()
        session_id = f"{self.rng.randint(10000000, 99999999)}"

        try:
            while not self.stop_event.is_set():
                req = self._read_rtsp_request(conn, buf)
                if req is None:
                    break
                method, _uri, headers = req
                cseq = headers.get("cseq", "1")

                if method == "OPTIONS":
                    self._send_rtsp_response(
                        conn,
                        send_lock,
                        "200 OK",
                        cseq,
                        {"Public": "OPTIONS, DESCRIBE, SETUP, PLAY, GET_PARAMETER, TEARDOWN"},
                    )
                elif method == "DESCRIBE":
                    self._send_rtsp_response(
                        conn,
                        send_lock,
                        "200 OK",
                        cseq,
                        {
                            "Content-Base": f"{self.url}/",
                            "Content-Type": "application/sdp",
                        },
                        body=self.sdp,
                    )
                elif method == "SETUP":
                    transport_hdr = headers.get("transport", "")
                    if "TCP" in transport_hdr.upper() or "interleaved" in transport_hdr.lower():
                        m = re.search(r"interleaved=(\d+)-(\d+)", transport_hdr)
                        ch0 = int(m.group(1)) if m else 0
                        ch1 = int(m.group(2)) if m else 1
                        sess = RTSPClientSession(
                            session_id=session_id,
                            transport_mode="tcp",
                            tcp_sock=conn,
                            tcp_lock=send_lock,
                            rtp_channel=ch0,
                        )
                        reply_transport = f"RTP/AVP/TCP;unicast;interleaved={ch0}-{ch1}"
                    else:
                        m = re.search(r"client_port=(\d+)-(\d+)", transport_hdr)
                        cport_rtp = int(m.group(1)) if m else 5000
                        cport_rtcp = int(m.group(2)) if m else cport_rtp + 1
                        sess = RTSPClientSession(
                            session_id=session_id,
                            transport_mode="udp",
                            udp_addr=(addr[0], cport_rtp),
                        )
                        reply_transport = (
                            f"RTP/AVP;unicast;client_port={cport_rtp}-{cport_rtcp};"
                            f"server_port={self.server_udp_port}-{self.server_udp_port + 1}"
                        )
                    with self.sessions_lock:
                        self.sessions[session_id] = sess
                    self._send_rtsp_response(
                        conn,
                        send_lock,
                        "200 OK",
                        cseq,
                        {"Transport": reply_transport, "Session": f"{session_id};timeout=60"},
                    )
                elif method == "PLAY":
                    with self.sessions_lock:
                        if session_id in self.sessions:
                            self.sessions[session_id].playing = True
                    self.resync_idr.set()
                    self._send_rtsp_response(
                        conn,
                        send_lock,
                        "200 OK",
                        cseq,
                        {
                            "Session": session_id,
                            "Range": "npt=0.000-",
                            "RTP-Info": f"url={self.url}/trackID=0;seq={self.current_seq};rtptime={self.current_rtp_ts}",
                        },
                    )
                    self.play_started.set()
                elif method == "GET_PARAMETER":
                    self._send_rtsp_response(conn, send_lock, "200 OK", cseq, {"Session": session_id})
                elif method == "TEARDOWN":
                    self._send_rtsp_response(conn, send_lock, "200 OK", cseq, {"Session": session_id})
                    break
                else:
                    self._send_rtsp_response(conn, send_lock, "405 Method Not Allowed", cseq)
        finally:
            with self.sessions_lock:
                self.sessions.pop(session_id, None)
            try:
                conn.close()
            except OSError:
                pass

    def serve_forever(self) -> None:
        self.udp_send_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_send_sock.bind((self.host, 0))
        self.server_udp_port = int(self.udp_send_sock.getsockname()[1])

        pacer = threading.Thread(target=self._pacer_loop, daemon=True)
        pacer.start()

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(8)
        srv.settimeout(0.5)

        print(
            f"RTSP_READY {self.url} (mode={self.mode}, frames={len(self.access_units)}, dur={self.clip_duration_s:.1f}s)",
            flush=True,
        )

        try:
            while not self.stop_event.is_set():
                try:
                    conn, addr = srv.accept()
                except socket.timeout:
                    continue
                t = threading.Thread(target=self.handle_client, args=(conn, addr), daemon=True)
                t.start()
        finally:
            self.stop_event.set()
            self.play_started.set()
            srv.close()
            if self.udp_send_sock is not None:
                self.udp_send_sock.close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Simulate a drone RTSP video stream from stored footage.")
    parser.add_argument("--source", type=Path, default=Path("rtsp/test_footage.mov"), help="Input video file.")
    parser.add_argument("--proxy-dir", type=Path, default=Path("outputs/rtsp/proxies"), help="Cached H.264 proxy dir.")
    parser.add_argument("--mode", choices=["clean", "chaos"], default="chaos", help="Stream clean video or fault-injected chaos reel.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address.")
    parser.add_argument("--port", type=int, default=8554, help="RTSP TCP port.")
    parser.add_argument("--path", default="/drone", help="RTSP stream path.")
    parser.add_argument("--loops", type=int, default=-1, help="Number of loops (-1 for infinite).")
    args = parser.parse_args()

    clean_proxy = build_clean_proxy(args.source, args.proxy_dir / "clean_proxy.mp4")
    if args.mode == "chaos":
        stream_file = build_chaos_proxy(clean_proxy, args.proxy_dir / "chaos_proxy.mp4")
    else:
        stream_file = clean_proxy

    server = DroneRTSPServer(
        video_path=stream_file,
        host=args.host,
        port=args.port,
        stream_path=args.path,
        mode=args.mode,
        loops=args.loops,
    )

    def _sig_handler(_sig: int, _frame: object) -> None:
        server.stop_event.set()
        server.play_started.set()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
