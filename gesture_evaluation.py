"""Guided, labeled trials for the live gesture recognizer."""

import csv
from collections import Counter
from datetime import datetime
from pathlib import Path


class GestureEvaluation:
    def __init__(self, distances, gestures, repetitions):
        self.distances = tuple(distances)
        self.gestures = tuple(gestures)
        self.schedule = [
            (distance, gesture, repeat)
            for distance in self.distances
            for repeat in range(1, repetitions + 1)
            for gesture in self.gestures
        ]
        self.rows = []
        self.started = None
        self.hand_seen = False
        self.rejection = None
        self.latest = ""

    @property
    def done(self):
        return len(self.rows) == len(self.schedule)

    @property
    def prompt(self):
        if self.done:
            return "Evaluation complete"
        distance, gesture, _ = self.schedule[len(self.rows)]
        instruction = "SPACE when ready" if self.started is None else "Perform now"
        return f"{len(self.rows) + 1}/{len(self.schedule)} | {distance} cm | {gesture} | {instruction}"

    def start(self, now):
        self.started = now
        self.hand_seen = False
        self.rejection = None
        print("\n======", flush=True)

    def finish(self, now, predicted=None, score=None):
        distance, expected, repeat = self.schedule[len(self.rows)]
        if predicted is not None:
            outcome = "correct" if predicted == expected else "wrong_gesture"
        elif not self.hand_seen:
            outcome = "no_hand"
        else:
            outcome = self.rejection or "no_gesture"
        self.rows.append(dict(
            distance_cm=distance, expected=expected, repetition=repeat,
            predicted=predicted, similarity=score, hand_detected=self.hand_seen,
            response_seconds=round(now - self.started, 3) if predicted is not None else None,
            outcome=outcome,
        ))
        self.started = None
        self.latest = f"{outcome.replace('_', ' ')} ({predicted or 'no prediction'})"
        print(f"Result: {self.latest}", flush=True)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = directory / f"accuracy_matrix_{stamp}.csv"
        suffix = 2
        while path.exists():
            path = directory / f"accuracy_matrix_{stamp}_{suffix}.csv"
            suffix += 1
        attempted = Counter((row["expected"], row["distance_cm"]) for row in self.rows)
        correct = Counter(
            (row["expected"], row["distance_cm"])
            for row in self.rows if row["outcome"] == "correct"
        )
        with path.open("x", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["Gesture", *(f"{distance} cm" for distance in self.distances)])
            for gesture in self.gestures:
                accuracy = []
                for distance in self.distances:
                    key = (gesture, distance)
                    total = attempted[key]
                    accuracy.append(round(100 * correct[key] / total, 2) if total else 0)
                writer.writerow([gesture, *accuracy])
        print(f"Saved accuracy matrix (%): {path}")
