# Optical Flow (OpenCV)

Live optical flow visualization from your camera feed using OpenCV.

- Arrows: vector flow (masked to moving regions for general human motion)
- Color Map: HSV mapping of flow (hue = direction, value = magnitude)
- Single window layout: raw | arrows | color

## Requirements

- Python 3.9+
- macOS/Linux/Windows

## Setup

```
# Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Run

```
python Find_flow.py
```

Controls:
- q: quit
- p: pause/resume

If you have multiple cameras, change `cv2.VideoCapture(0)` in `Find_flow.py:1` to another index.

## Notes
- On macOS, grant Terminal/IDE camera access: System Settings → Privacy & Security → Camera.
- Tune arrows density and threshold inside `Find_flow.py` if needed.

## License
Choose a license (e.g., MIT) and add a `LICENSE` file if you plan to share publicly.
