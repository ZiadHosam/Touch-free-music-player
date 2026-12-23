# Touch-free-music-player

The app loads existing recordings from `gesture_templates.json`. New recordings
are appended to `gesture_templates.jsonl`, one recording per line. Keep both
files when backing up your templates.

## Run the web app

```sh
.venv/bin/python main.py
```

Then open the Dev panel: each requirement has its own button. Only one camera
module runs at a time. Press Ctrl+C to stop the app.

## Measure gesture accuracy by distance

Record templates for all five gestures before testing. Use the same templates,
camera position, and lighting throughout the evaluation.

```sh
python3 2.2.gesture_recognition.py --evaluate --distances 30 60 90 --trials 5
```

For each prompt, measure from the camera lens to your hand, hold that depth,
press Space in the camera window, and perform the displayed gesture once.
Each trial has five seconds to produce a prediction. Press Q to quit and save
completed trials. Evaluation mode can run directly without the music player.

Each evaluation saves one timestamped accuracy matrix CSV to
`evaluation_results/` by default. Rows are gestures and columns are distances.
Values are percentages based on completed trials, including wrong predictions,
missed detections, and rejected movements. A combination with no completed
trials is written as zero.
