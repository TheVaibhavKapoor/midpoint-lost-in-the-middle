"""Synthesize the voiceover line by line and derive the video timeline from it.

Usage: python narrate.py MODEL OUT_DIR [VOICE]
  MODEL is either a Kokoro model directory (holding kokoro-v1.0.onnx and voices-v1.0.bin,
  default voice "af_heart") or a Piper .onnx voice file.
Writes OUT_DIR/voice.wav (48 kHz mono) and OUT_DIR/timeline.json.
Scene boundaries are snapped up to the music's beat grid (0.5 s at 120 BPM).
"""
import json
import math
import os
import subprocess
import sys
import wave

import numpy as np

SR = 48000
BEAT = 0.5
GAP = 0.35        # pause between lines
LEAD = 0.6        # silence at the start of each scene
TAIL = 0.8        # hold after the last line of a scene

# (scene id, [(spoken text, subtitle text)])
SCENES = [
    ("problem", [
        ("Give a language model a long list, and ask about one item. It finds the first item, and often the last. The middle gets lost.",
         "Give a language model a long list, and ask about one item. It finds the first item, and often the last. The middle gets lost."),
        ("This is called lost in the middle. It hurts retrieval, long documents, and every agent that reads its own history.",
         "This is called \"lost in the middle\". It hurts retrieval, long documents, and every agent that reads its own history."),
    ]),
    ("context", [
        ("Two fixes have been proposed. Ask the question before the data, so the model knows what to look for.",
         "Two fixes have been proposed. Ask the question before the data, so the model knows what to look for."),
        ("Or measure the model's positional bias in attention, and divide it out. Both were shown on large, instruction-tuned models.",
         "Or measure the model's positional bias in attention, and divide it out. Both were shown on large, instruction-tuned models."),
    ]),
    ("solution", [
        ("We tested both on GPT-2 small, medium and large, with a key-value list of fifty or a hundred and fifty lines, and the answer moved through seven positions.",
         "We tested both on GPT-2 small, medium and large, with a key-value list of 50 or 150 lines, and the answer moved through seven positions."),
        ("We call it Midpoint. Every hypothesis was written down before the first run.",
         "We call it Midpoint. Every hypothesis was written down before the first run."),
    ]),
    ("results", [
        ("The middle is lost. But the curve is not a U. The first line is right every time, and the last line barely recovers. The largest model was the least accurate.",
         "The middle is lost. But the curve is not a U. The first line is right every time, and the last line barely recovers. The largest model was the least accurate."),
        ("Asking the question first helped one model of three, by twenty-two points in the middle. It hurt the others.",
         "Asking the question first helped one model of three, by 22 points in the middle. It hurt the others."),
        ("And dividing out the positional bias sent every model to chance. Across the list, attention is close to zero, and dividing by near-zero explodes.",
         "And dividing out the positional bias sent every model to chance. Across the list, attention is close to zero, and dividing by near-zero explodes."),
        ("Two checks we added afterwards. About a quarter of wrong answers simply copy the first line. And a gentler, tuned calibration avoids the collapse, and gains two to five points, mostly near the start of the list.",
         "Two checks we added afterwards. About a quarter of wrong answers simply copy the first line. And a gentler, tuned calibration avoids the collapse, and gains 2 to 5 points, mostly near the start of the list."),
    ]),
    ("outro", [
        ("Measure position bias on your own model before you trust a fix. In small models, the middle is lost because the start wins.",
         "Measure position bias on your own model before you trust a fix. In small models, the middle is lost because the start wins."),
        ("Midpoint. Paper, code, and a Colab notebook. Open source.",
         "Midpoint. Paper, code, and a Colab notebook. Open source."),
    ]),
]


_KOKORO = None


def synth(model, text, path, voice=None):
    global _KOKORO
    if os.path.isdir(model):  # Kokoro (Apache-2.0): natural prosody
        if _KOKORO is None:
            from kokoro_onnx import Kokoro
            _KOKORO = Kokoro(os.path.join(model, "kokoro-v1.0.onnx"), os.path.join(model, "voices-v1.0.bin"))
        x, sr = _KOKORO.create(text, voice=voice or "af_heart", speed=1.0, lang="en-us")
        x = np.asarray(x, dtype=float)
    else:  # Piper
        subprocess.run([sys.executable, "-m", "piper", "-m", model, "-f", path, "--length-scale", "1.02"],
                       input=text.encode(), check=True, capture_output=True)
        with wave.open(path) as w:
            sr, n = w.getframerate(), w.getnframes()
            x = np.frombuffer(w.readframes(n), dtype="<i2").astype(float) / 32768
    # resample to 48 kHz (linear interpolation is fine for speech at this ratio)
    t_new = np.arange(int(len(x) * SR / sr)) / SR
    y = np.interp(t_new, np.arange(len(x)) / sr, x)
    # trim leading/trailing silence
    idx = np.flatnonzero(np.abs(y) > 0.01)
    return y[max(0, idx[0] - 480): idx[-1] + 2400] if len(idx) else y


def main():
    model, out = sys.argv[1], sys.argv[2]
    voice = sys.argv[3] if len(sys.argv) > 3 else None
    pieces, scenes, subs = [], [], []
    t = 0.0
    for sid, lines in SCENES:
        start = t
        t += LEAD
        cues = []
        for k, (spoken, shown) in enumerate(lines):
            y = synth(model, spoken, f"{out}/line-{sid}-{k}.wav", voice)
            cues.append(round(t, 3))
            pieces.append((t, y))
            subs.append({"t0": round(t, 3), "t1": round(t + len(y) / SR, 3), "text": shown})
            t += len(y) / SR + GAP
        t += TAIL - GAP
        end = math.ceil(t / BEAT) * BEAT
        scenes.append({"id": sid, "start": start, "end": end, "cues": cues})
        t = end
    total = t + 0.5
    voice = np.zeros(int(total * SR))
    for t0, y in pieces:
        i = int(t0 * SR)
        voice[i:i + len(y)] += y
    voice /= max(1e-9, np.abs(voice).max()) / 0.9
    with wave.open(f"{out}/voice.wav", "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR)
        w.writeframes((voice * 32767).astype("<i2").tobytes())
    json.dump({"duration": total, "scenes": scenes, "subs": subs}, open(f"{out}/timeline.json", "w"), indent=1)
    print(f"voice: {total:.1f} s, scenes: " + ", ".join(f"{s['id']} {s['start']:.1f}-{s['end']:.1f}" for s in scenes))


if __name__ == "__main__":
    main()
