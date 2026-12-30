"""BLE connection manager for KIB4014 XIAO MG24 Sensor 02.

Connects once and keeps the BLE link open. A JSON control file lets the
Streamlit dashboard start/stop individual CSV recordings without disconnecting.
"""
import argparse
import asyncio
import csv
import json
import math
import signal
import struct
import time
from pathlib import Path

from bleak import BleakClient, BleakScanner

DEVICE_NAME = "XIAO_MG24_Sensor_02"
SERVICE_UUID = "00001841-0000-1000-8000-00805f9b34fb"
DATA_UUID = "0000fff1-0000-1000-8000-00805f9b34fb"
COMMAND_UUID = "0000fff2-0000-1000-8000-00805f9b34fb"
SAMPLE = struct.Struct("<4sfI6f")
BATCH_BYTES = 5 * SAMPLE.size
FIELDS = ["global_seq", "mcu_time_s", "pc_time_ms", "ax", "ay", "az", "gx", "gy", "gz"]


def write_status(path, state, message, **extra):
    payload = {"state": state, "message": message, "updated_at": time.time(), **extra}
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload), encoding="utf-8")
    temp.replace(path)


async def main(status_path: Path, control_path: Path):
    loop = asyncio.get_running_loop()
    disconnect_event = asyncio.Event()
    recording = {"writer": None, "file": None, "path": None, "count": 0,
                 "bad": 0, "gaps": 0, "previous_seq": None, "start": time.perf_counter()}
    seen_control = None

    def request_disconnect(_sig, _frame):
        loop.call_soon_threadsafe(disconnect_event.set)

    for sig_name in ("SIGINT", "SIGBREAK", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, request_disconnect)
            except (OSError, ValueError, RuntimeError):
                pass

    def close_recording(message="Recording stopped"):
        f = recording["file"]
        if f is not None:
            f.flush()
            f.close()
        path = recording["path"]
        count, gaps, bad = recording["count"], recording["gaps"], recording["bad"]
        recording.update({"writer": None, "file": None, "path": None, "count": 0,
                          "bad": 0, "gaps": 0, "previous_seq": None})
        write_status(status_path, "connected", message, samples=count,
                     sequence_gaps=gaps, invalid_packets=bad,
                     recording_file=str(path) if path else None)

    write_status(status_path, "scanning", f"Searching for {DEVICE_NAME}")
    device = await BleakScanner.find_device_by_filter(
        lambda d, a: (a.local_name or d.name) == DEVICE_NAME, timeout=15
    )
    if device is None:
        raise RuntimeError(f"{DEVICE_NAME} not found. Check sensor power and BLE advertising.")

    write_status(status_path, "connecting", f"Found {DEVICE_NAME}; connecting")
    async with BleakClient(device, services=[SERVICE_UUID], timeout=20) as client:
        write_status(status_path, "connected", "Bluetooth connected. Ready to record.")

        def on_data(_sender, data: bytearray):
            if len(data) != BATCH_BYTES:
                recording["bad"] += 1
                return
            packet_pc_time_ms = (time.perf_counter() - recording["start"]) * 1000.0
            rows = []
            for header, ts, seq, ax, ay, az, gx, gy, gz in SAMPLE.iter_unpack(data):
                values = (ts, ax, ay, az, gx, gy, gz)
                if header != b"im02" or not all(math.isfinite(v) for v in values):
                    recording["bad"] += 1
                    continue
                previous = recording["previous_seq"]
                if previous is not None:
                    expected = (previous + 1) & 0xFFFFFFFF
                    if seq != expected:
                        recording["gaps"] += (seq - expected) & 0xFFFFFFFF
                recording["previous_seq"] = seq
                rows.append({"global_seq": seq, "mcu_time_s": ts, "pc_time_ms": packet_pc_time_ms,
                             "ax": ax, "ay": ay, "az": az, "gx": gx, "gy": gy, "gz": gz})
            writer = recording["writer"]
            if rows and writer is not None:
                writer.writerows(rows)
                recording["count"] += len(rows)
                recording["file"].flush()
                write_status(status_path, "recording", "Recording IMU samples",
                             samples=recording["count"], sequence_gaps=recording["gaps"],
                             invalid_packets=recording["bad"], recording_file=str(recording["path"]))

        await client.start_notify(DATA_UUID, on_data)
        try:
            while not disconnect_event.is_set():
                if control_path.exists():
                    try:
                        control = json.loads(control_path.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        control = {}
                    token = control.get("updated_at")
                    action = control.get("action")
                    if token != seen_control:
                        seen_control = token
                        if action == "start" and recording["writer"] is None:
                            output = Path(control.get("output", ""))
                            if not str(output):
                                write_status(status_path, "connected", "Recording path was not provided.")
                            else:
                                output.parent.mkdir(parents=True, exist_ok=True)
                                f = output.open("w", newline="", encoding="utf-8")
                                writer = csv.DictWriter(f, fieldnames=FIELDS)
                                writer.writeheader()
                                f.flush()
                                recording.update({"writer": writer, "file": f, "path": output,
                                                  "count": 0, "bad": 0, "gaps": 0,
                                                  "previous_seq": None, "start": time.perf_counter()})
                                try:
                                    await client.write_gatt_char(COMMAND_UUID, b"ARM_START", response=True)
                                    await asyncio.sleep(0.2)
                                    await client.write_gatt_char(COMMAND_UUID, b"FIRE_START", response=False)
                                    write_status(status_path, "recording", "Recording started.", samples=0,
                                                 sequence_gaps=0, invalid_packets=0, recording_file=str(output))
                                except Exception:
                                    close_recording("Could not start sensor acquisition")
                                    raise
                        elif action == "stop" and recording["writer"] is not None:
                            try:
                                await client.write_gatt_char(COMMAND_UUID, b"STOP", response=True)
                            finally:
                                close_recording()
                        elif action == "disconnect":
                            if recording["writer"] is not None:
                                try:
                                    await client.write_gatt_char(COMMAND_UUID, b"STOP", response=True)
                                finally:
                                    close_recording()
                            disconnect_event.set()
                await asyncio.sleep(0.15)
        finally:
            if recording["writer"] is not None:
                try:
                    await client.write_gatt_char(COMMAND_UUID, b"STOP", response=True)
                except Exception:
                    pass
                close_recording()
            try:
                await client.stop_notify(DATA_UUID)
            except Exception:
                pass

    write_status(status_path, "stopped", "Bluetooth disconnected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    args = parser.parse_args()
    try:
        asyncio.run(main(args.status, args.control))
    except Exception as exc:
        write_status(args.status, "error", str(exc))
        raise
