"""Rule-based gesture recognition from MediaPipe hand landmarks.

Landmark indices (21 points):
    0 wrist
    thumb:  1-4   (tip = 4)
    index:  5-8   (tip = 8)
    middle: 9-12  (tip = 12)
    ring:   13-16 (tip = 16)
    pinky:  17-20 (tip = 20)
"""
import math

WRIST = 0
FINGER_NAMES = ["thumb", "index", "middle", "ring", "pinky"]

# (tip, pip) pairs for the four non-thumb fingers
FINGER_JOINTS = {
    "index": (8, 6),
    "middle": (12, 10),
    "ring": (16, 14),
    "pinky": (20, 18),
}


def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def get_finger_states(landmarks):
    """Return a dict like {'thumb': False, 'index': True, ...}.

    A finger counts as extended when its tip is farther from the wrist
    than its middle joint. This works even if the hand is rotated.
    """
    states = {}

    # Thumb: compare tip and joint distance to the base of the pinky
    states["thumb"] = _dist(landmarks[4], landmarks[17]) > _dist(landmarks[3], landmarks[17])

    wrist = landmarks[WRIST]
    for name, (tip, pip) in FINGER_JOINTS.items():
        states[name] = _dist(landmarks[tip], wrist) > _dist(landmarks[pip], wrist)

    return states


def classify_gesture(landmarks):
    """Return one of: 'Open Palm', 'Pointing', 'Peace Sign', 'Unknown'.

    The thumb is ignored here because its position is less reliable.
    """
    s = get_finger_states(landmarks)
    index, middle, ring, pinky = s["index"], s["middle"], s["ring"], s["pinky"]

    if index and middle and ring and pinky:
        return "Open Palm"
    if index and not middle and not ring and not pinky:
        return "Pointing"
    if index and middle and not ring and not pinky:
        return "Peace Sign"
    return "Unknown"
