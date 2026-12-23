"""Read legacy templates and append new recordings as JSON Lines."""

import json
import sys
from pathlib import Path


TEMPLATE_DIRECTORY = Path(__file__).resolve().parent


def load_template_records(directory=TEMPLATE_DIRECTORY):
    legacy = directory / "gesture_templates.json"
    try:
        with legacy.open(encoding="utf-8") as file:
            yield from json.load(file)
    except FileNotFoundError:
        pass
    except (OSError, ValueError) as error:
        print(f"Could not read {legacy.name}: {error}", file=sys.stderr)

    journal = directory / "gesture_templates.jsonl"
    try:
        with journal.open("rb") as file:
            for number, line in enumerate(file, 1):
                if line.strip():
                    try:
                        yield json.loads(line)
                    except ValueError as error:
                        print(f"Skipping {journal.name} line {number}: {error}",
                              file=sys.stderr)
    except FileNotFoundError:
        pass
    except OSError as error:
        print(f"Could not read {journal.name}: {error}", file=sys.stderr)


def append_template_record(record, directory=TEMPLATE_DIRECTORY):
    payload = json.dumps(record, separators=(",", ":")).encode("utf-8") + b"\n"
    with (directory / "gesture_templates.jsonl").open("a+b") as file:
        # Isolate an incomplete last line if a previous write was interrupted.
        if file.tell():
            file.seek(-1, 2)
            if file.read(1) != b"\n":
                payload = b"\n" + payload
        file.write(payload)
