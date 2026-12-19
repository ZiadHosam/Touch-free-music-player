"""Bluetooth login.

Scans for a registered phone (by advertised name, or a previously seen MAC),
then announces that user over WebSocket so the interface can restore their
checkpoint.  A scan can be requested from the UI with {"type":"bluetooth_scan"}.
"""

import asyncio
import json
import statistics

from pathlib import Path
from datetime import datetime
from collections import defaultdict

from bleak import BleakScanner
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

import user_profiles

BASE_DIR = Path(__file__).resolve().parent
SCAN_DURATION = 10
JSON_FILE = BASE_DIR / "bluetooth_users.json"
WS_URL = "ws://localhost:8765"


async def send_message(websocket, message, send_lock):
    async with send_lock:
        await websocket.send(json.dumps(message))
    print("Sent to web app:", message.get("type"))


def save_history(record):
    history = []
    if JSON_FILE.exists():
        try:
            with open(JSON_FILE, "r", encoding="utf-8") as file:
                history = json.load(file)
            if not isinstance(history, list):
                raise ValueError("Expected JSON history to be a list.")
        except (json.JSONDecodeError, ValueError, OSError) as error:
            print("Cannot read existing JSON:", error)
            return
    history.append(record)
    with open(JSON_FILE, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)
    print("Results saved to:", JSON_FILE)


async def run_scan(websocket, send_lock):
    profiles = user_profiles.load_profiles()
    rssi_samples = defaultdict(list)
    latest_devices = {}

    def detection_callback(device, advertisement_data):
        device_name = advertisement_data.local_name or device.name or ""
        address = device.address or ""

        user_id, profile = user_profiles.find_user_by_bluetooth(device_name, address)
        if not profile:
            return

        rssi = advertisement_data.rssi
        if rssi is None:
            return

        user_id = str(user_id)
        rssi_samples[user_id].append(rssi)
        latest_devices[user_id] = {
            "device_name": device_name,
            "bluetooth_address": address,
            "user_id": user_id,
            "registered_user": profile.get("name", user_id),
            "context": profile.get("context", "workout"),
        }
        print(f"Detected: {device_name} | RSSI: {rssi} dBm | UserID: {user_id}")

    scanner = BleakScanner(detection_callback=detection_callback)

    print("\nStarting BLE discovery...")
    print(f"Scanning for {SCAN_DURATION} seconds...\n")

    try:
        await scanner.start()
        await asyncio.sleep(SCAN_DURATION)
    finally:
        await scanner.stop()

    detected_users = []
    for user_id, samples in rssi_samples.items():
        detected_users.append(
            {
                **latest_devices[user_id],
                "median_rssi": statistics.median(samples),
                "average_rssi": round(statistics.mean(samples), 2),
                "samples_count": len(samples),
            }
        )

    nearest = None
    if detected_users:
        nearest = max(detected_users, key=lambda item: item["median_rssi"])

        print("\n" + "=" * 40)
        print("NEAREST REGISTERED USER")
        print("=" * 40)
        print("Name:", nearest["registered_user"])
        print("UserID:", nearest["user_id"])
        print("Device:", nearest["device_name"])
        print("Current MAC:", nearest["bluetooth_address"])
        print("Median RSSI:", nearest["median_rssi"], "dBm")

        user_id = nearest["user_id"]
        user_profiles.remember_bluetooth_address(
            user_id, nearest["bluetooth_address"], nearest["device_name"]
        )
        user_profiles.touch_login(user_id, "bluetooth")

        await send_message(
            websocket,
            {
                "type": "user",
                "id": user_id,
                "name": nearest["registered_user"],
                "context": nearest["context"],
                "method": "bluetooth",
                "checkpoint": user_profiles.load_checkpoint(user_id),
            },
            send_lock,
        )
    else:
        print("\nNo registered users detected.")
        await send_message(
            websocket,
            {
                "type": "auth_failed",
                "method": "bluetooth",
                "message": "No registered phone nearby. Add your phone name to user_profiles.json or use Face ID.",
            },
            send_lock,
        )

    save_history(
        {
            "scan_time": datetime.now().astimezone().isoformat(),
            "nearest_user": nearest,
            "detected_users": detected_users,
        }
    )


async def listen_for_requests(websocket, send_lock):
    """Keep the connection open and start a scan whenever the UI asks."""
    await send_message(
        websocket, {"type": "register", "role": "bluetooth_scanner"}, send_lock
    )

    scan_task = asyncio.create_task(run_scan(websocket, send_lock))

    async for raw in websocket:
        try:
            request = json.loads(raw)
        except json.JSONDecodeError:
            continue

        if request.get("type") == "bluetooth_scan" and (scan_task is None or scan_task.done()):
            print("Bluetooth scan requested by the interface.")
            scan_task = asyncio.create_task(run_scan(websocket, send_lock))

    if not scan_task.done():
        scan_task.cancel()


async def main():
    print("Bluetooth login service started.")
    while True:
        try:
            async with connect(WS_URL) as websocket:
                print("Connected to WebSocket hub.")
                await listen_for_requests(websocket, asyncio.Lock())
        except (OSError, ConnectionClosed) as error:
            print("Bluetooth service connection issue:", error)
            await asyncio.sleep(2)


if __name__ == "__main__":
    asyncio.run(main())
