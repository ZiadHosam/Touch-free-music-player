GLASSES / HEAD TRACKING INTEGRATION

What it does
- Uses the existing YOLO glasses detector (best.pt) to detect glasses on the face.
- Calibrates a neutral head position after the glasses are detected and worn.
- Sends continuous normalized head movement to the GUI; the dot in the small
  "Glasses head control" panel follows left/right/up/down movement.
- Page navigation is OFF by default. Turn it ON in the GUI Dev Panel if wanted.
  With navigation enabled: left/right selects a page, up/down scrolls, and
  holding still after a directional movement selects the highlighted page.
- Existing hand-gesture recognition and playlist features are retained.

Setup
1. Copy your existing best.pt model into this same Touch-free-music-player folder.
2. Install/update dependencies:
      pip install -r requirements.txt
3. Start the project with glasses tracking enabled:
      python main.py --glasses
4. The camera window shows detection/calibration status. Hold your head still
   during center calibration. Press C in that window to recalibrate, Q to quit.
5. Open the Dev Panel in the GUI to enable/disable optional page navigation.

Without glasses tracking, the normal project start remains:
      python main.py

Notes
- best.pt was not included in the files provided in this chat, so it must be
  copied from your existing project/model folder beside glasses_control.py.
- Glasses tracking uses the camera index configured at the top of
  glasses_control.py (default 0).
- If the camera is already exclusively used by another program, close that
  program or change CAMERA_INDEX.
