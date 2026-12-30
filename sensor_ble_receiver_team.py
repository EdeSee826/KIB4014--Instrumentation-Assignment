"""Record IMU samples from one XIAO MG24 Sensor_02 over BLE."""

import asyncio
import csv
from datetime import datetime
from pathlib import Path
import math
import struct
import sys
import time

DEVICE_NAME = "XIAO_MG24_Sensor_02"
SERVICE_UUID = "00001841-0000-1000-8000-00805f9b34fb"
DATA_UUID = "0000fff1-0000-1000-8000-00805f9b34fb"
COMMAND_UUID = "0000fff2-0000-1000-8000-00805f9b34fb"
BATTERY_UUID = "0000fff3-0000-1000-8000-00805f9b34fb"

SAMPLE = struct.Struct("<4sfI6f")
BATCH_BYTES = 5 * SAMPLE.size
AXES = ("ax", "ay", "az", "gx", "gy", "gz")
SPECIAL_TYPES = {
    b"st02": "status",
    b"nt02": "neutral",
    b"va02": "static_validation",
    b"fp02": "functional_validation",
}
SEQ_MASK = 0xffffffff


def log(message):
    print(message, file=sys.stderr, flush=True)


def parse_voltage_data(data):
    if len(data) == 8:
        # The local Sensor_02 firmware variant uses LE uint32 + LE float32.
        return struct.unpack("<If", data)
    if len(data) >= 6:
        # Reference backend format: BE uint16 + LE float32.
        return int.from_bytes(data[:2], "big"), struct.unpack_from("<f", data, 2)[0]
    return None, None


class Receiver:
    def __init__(self):
        self.expected_seq = 0  # ARM_START resets the firmware counter.
        self.samples = 0
        self.missing_samples = 0
        self.out_of_order = 0
        self.malformed_packets = 0
        self.dropped_notifications = 0
        self.queue = asyncio.Queue(maxsize=256)
        self.pc_zero = time.perf_counter()
        self.latest_battery = None
        self.special_events = {}
        self.recording = None
        self.writer = None
        self.fields = ("global_seq", "mcu_time_s", "pc_time_ms", *AXES)

    def toggle_recording(self):
        if self.recording is not None:
            self.stop_recording()
            return
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        path = Path.cwd() / f"sensor_02_{stamp}.csv"
        recording = path.open("x", newline="", encoding="utf-8")
        try:
            writer = csv.DictWriter(recording, self.fields, extrasaction="ignore")
            writer.writeheader()
        except OSError:
            recording.close()
            raise
        self.recording, self.writer = recording, writer
        log(f"Recording to {path}. Press Enter to end recording.")

    def stop_recording(self):
        if self.recording is not None:
            recording = self.recording
            self.recording = self.writer = None
            recording.close()
            log("Recording saved. Press Enter to start a new CSV.")

    async def keyboard(self):
        import msvcrt
        while True:
            if msvcrt.kbhit() and msvcrt.getwch() == "\r":
                try:
                    self.toggle_recording()
                except OSError as error:
                    log(f"CSV error: {error}")
            await asyncio.sleep(0.03)

    def enqueue(self, source, data):
        elapsed_ms = (time.perf_counter() - self.pc_zero) * 1000
        try:
            self.queue.put_nowait((source, bytes(data), elapsed_ms))
        except asyncio.QueueFull:
            self.dropped_notifications += 1

    async def process_queue(self):
        while True:
            event = await self.queue.get()
            if event is None:
                return
            source, data, pc_time_ms = event
            self.process(source, data, pc_time_ms)

    def process(self, source, data, pc_time_ms):
        if source == "battery":
            raw_adc, voltage = parse_voltage_data(data)
            if voltage is None or not math.isfinite(voltage):
                self.malformed_packets += 1
                return
            self.latest_battery = {"raw_adc": raw_adc, "voltage_v": voltage,
                                   "pc_time_ms": pc_time_ms}
            return

        special_type = SPECIAL_TYPES.get(data[:4])
        if special_type and len(data) in (SAMPLE.size, BATCH_BYTES):
            _, mcu_time, seq, *values = SAMPLE.unpack_from(data)
            if not all(map(math.isfinite, [mcu_time, *values])):
                self.malformed_packets += 1
                return
            event = {"type": special_type, "mcu_time_s": mcu_time,
                     "global_seq": seq, "pc_time_ms": pc_time_ms}
            if special_type == "neutral":
                event["neutral_vector"] = values[:3]
            elif special_type == "static_validation":
                event.update(current_vector=values[:3], angle_deg=values[3])
            elif special_type == "functional_validation":
                event.update(range_xyz=values[:3], total_amp=values[3])
            else:
                event["status_values"] = values
            self.special_events[special_type] = event
            return

        if len(data) != BATCH_BYTES:
            self.malformed_packets += 1
            return

        malformed = False
        for header, mcu_time, seq, *values in SAMPLE.iter_unpack(data):
            if header != b"im02" or not all(map(math.isfinite, [mcu_time, *values])):
                malformed = True
                continue
            distance = (seq - self.expected_seq) & SEQ_MASK
            if distance < 0x80000000:
                self.missing_samples += distance
                self.expected_seq = (seq + 1) & SEQ_MASK
            else:
                self.out_of_order += 1
            self.samples += 1
            sample = {"type": "imu", "global_seq": seq, "mcu_time_s": mcu_time,
                      "pc_time_ms": pc_time_ms, **dict(zip(AXES, values))}
            if self.writer is not None:
                try:
                    self.writer.writerow(sample)
                except OSError as error:
                    log(f"CSV write failed: {error}")
                    try:
                        self.stop_recording()
                    except OSError as close_error:
                        log(f"CSV close failed: {close_error}")
        self.malformed_packets += int(malformed)

    def summary(self):
        log(f"Samples: {self.samples}, sequence gaps (missing samples): "
            f"{self.missing_samples}, duplicate/out-of-order: {self.out_of_order}, "
            f"malformed packets: {self.malformed_packets}, "
            f"queue drops: {self.dropped_notifications}")


async def connect_with_retry(client):
    for attempt in range(1, 4):
        try:
            await client.connect()
            if client.is_connected:
                return
            raise RuntimeError("Connection did not open")
        except Exception:
            if client.is_connected:
                await client.disconnect()
            if attempt == 3:
                raise
            await asyncio.sleep(1.5)


async def send_command(client, command, *, response=True):
    try:
        await client.write_gatt_char(COMMAND_UUID, command, response=response)
    except Exception:
        if not response:
            raise
        await client.write_gatt_char(COMMAND_UUID, command, response=False)


async def cleanup(client, subscriptions, start_attempted):
    if client.is_connected and start_attempted:
        try:
            await send_command(client, b"STOP")
            await asyncio.sleep(0.35)
        except Exception as error:
            log(f"STOP failed: {error}")

    for characteristic in subscriptions:
        if client.is_connected:
            try:
                await client.stop_notify(characteristic)
            except Exception as error:
                log(f"Could not stop {characteristic}: {error}")

    if client.is_connected:
        try:
            await client.disconnect()
        except Exception as error:
            log(f"Disconnect failed: {error}")


async def main():
    from bleak import BleakClient, BleakScanner

    device = await BleakScanner.find_device_by_filter(
        lambda device, ad: (ad.local_name or device.name) == DEVICE_NAME,
        timeout=10.0,
    )
    if device is None:
        raise RuntimeError(f"{DEVICE_NAME} was not found")

    receiver = Receiver()
    disconnected = asyncio.Event()
    client = BleakClient(
        device, services=[SERVICE_UUID], timeout=20,
        disconnected_callback=lambda _: disconnected.set(),
    )
    subscriptions = []
    start_attempted = False
    worker = asyncio.create_task(receiver.process_queue())
    disconnect_wait = asyncio.create_task(disconnected.wait())
    keyboard = asyncio.create_task(receiver.keyboard()) if sys.stdin.isatty() and sys.platform == "win32" else None
    try:
        await connect_with_retry(client)
        await asyncio.sleep(1)
        if any(client.services.get_characteristic(uuid) is None
               for uuid in (DATA_UUID, COMMAND_UUID)):
            raise RuntimeError(
                "Expected FFF1 and FFF2. Upload xiao_sensor_02.ino and reconnect."
            )
        await client.start_notify(
            DATA_UUID, lambda _, data: receiver.enqueue("data", data))
        subscriptions.append(DATA_UUID)
        await asyncio.sleep(0.3)

        battery = client.services.get_characteristic(BATTERY_UUID)
        if battery is not None:
            try:
                await client.start_notify(
                    battery, lambda _, data: receiver.enqueue("battery", data))
                subscriptions.append(battery)
                await asyncio.sleep(0.2)
            except Exception as error:
                log(f"Battery notifications unavailable: {error}")
            try:
                receiver.enqueue("battery", await client.read_gatt_char(battery))
            except Exception as error:
                log(f"Initial battery read unavailable: {error}")

        start_attempted = True
        await send_command(client, b"ARM_START")
        await asyncio.sleep(0.20)  # Reference spacing: 150 ms + 50 ms.
        await send_command(client, b"FIRE_START", response=False)
        await asyncio.sleep(0.3)
        log("Press Enter to start saving. Press Enter again to end recording." if keyboard else "Open the receiver in a Windows terminal to record with Enter.")
        done, _ = await asyncio.wait(
            (worker, disconnect_wait), return_when=asyncio.FIRST_COMPLETED)
        if worker in done:
            await worker
        else:
            log("Sensor disconnected.")
    finally:
        try:
            await cleanup(client, subscriptions, start_attempted)
        finally:
            disconnect_wait.cancel()
            await asyncio.gather(disconnect_wait, return_exceptions=True)
            if not worker.done():
                await receiver.queue.put(None)
                await worker
            if keyboard is not None:
                keyboard.cancel()
                await asyncio.gather(keyboard, return_exceptions=True)
            receiver.stop_recording()
            receiver.summary()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log("Stopped by user.")
    except Exception as error:
        log(f"Receiver failed: {error}")
        raise SystemExit(1)



