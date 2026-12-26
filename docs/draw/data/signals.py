# Copyright (c) 2026 Janat Yasser. All rights reserved.
"""Writes signals.json, the traces drawn in the README's pictures, from the simulator's own generators.

    python docs/draw/data/signals.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from ai.classifier import classify  # noqa: E402
from core.ecg_generator import ECGParameters, RhythmType, generate_ecg  # noqa: E402
from core.vitals import generate_pleth, pulse_rate  # noqa: E402

FS = 500


def simplify(t, y, eps):
    """Ramer-Douglas-Peucker on the vertical distance: keeps the shape, drops the points nobody would miss."""
    keep = np.zeros(len(t), bool)
    keep[[0, -1]] = True
    todo = [(0, len(t) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        line = np.interp(t[a : b + 1], [t[a], t[b]], [y[a], y[b]])
        gap = np.abs(y[a : b + 1] - line)
        i = a + int(gap.argmax())
        if gap[i - a] > eps:
            keep[i] = True
            todo += [(a, i), (i, b)]
    return [[round(float(x), 3), round(float(v), 3)] for x, v in zip(t[keep], y[keep])]


def cut(t, y, start, length, eps=0.012):
    a, b = int(start * FS), int((start + length) * FS)
    return simplify(t[a:b] - t[a], y[a:b], eps)


out = {"rhythms": {}}
for rhythm in RhythmType:
    params = ECGParameters(rhythm=rhythm, baseline_noise=0.006, muscle_noise=0.003)
    t, y, peaks = generate_ecg(12, params, seed=3)
    # start a third of a second before a beat, so that every strip opens on a complete one; PVC strips need the early beat
    first = peaks[2] if rhythm != RhythmType.PVC else peaks[1]
    out["rhythms"][rhythm.name] = {"trace": cut(t, y, first / FS - 0.34, 3.4), "called": classify(y, FS).label}

t, y, peaks = generate_ecg(8, ECGParameters(baseline_noise=0.004, muscle_noise=0.002), seed=1)
a, b = (peaks[2] + peaks[3]) // 2, (peaks[4] + peaks[5]) // 2
out["beats"] = simplify(t[a:b] - t[a], y[a:b], 0.008)

t, y, peaks = generate_ecg(60, ECGParameters(rhythm=RhythmType.PVC, baseline_noise=0.006, muscle_noise=0.003), seed=5)
wave, amps = generate_pleth(len(t), FS, peaks, RhythmType.PVC)
start = peaks[9] / FS - 0.4
early = [i for i in range(9, 17) if i % 4 == 3]
out["pulse"] = {
    "ecg": cut(t, y, start, 6.0), "pleth": cut(t, wave, start, 6.0, 0.015), "early": [round(peaks[i] / FS - start, 3) for i in early],
    "heart_rate": round(60 * (len(peaks) - 1) / ((peaks[-1] - peaks[0]) / FS), 1), "pulse_rate": round(pulse_rate(peaks, amps, 0, len(t), FS), 1),
}
(HERE / "signals.json").write_text(json.dumps(out) + "\n")
print({k: (v["called"], len(v["trace"])) for k, v in out["rhythms"].items()}, len(out["beats"]), out["pulse"]["heart_rate"], out["pulse"]["pulse_rate"], out["pulse"]["early"], len(out["pulse"]["ecg"]), len(out["pulse"]["pleth"]))
