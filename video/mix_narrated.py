"""Synthesize a music bed for the narrated video and mix it under the voice.

Usage: python mix_narrated.py WORKDIR   (reads voice.wav + timeline.json, writes mix.wav)
A minor, 120 BPM. Each scene gets its own arrangement; the music ducks while the voice speaks.
"""
import json
import sys
import wave

import numpy as np

W = sys.argv[1]
TL = json.load(open(f"{W}/timeline.json"))
SR = 48000; BEAT = 0.5
with wave.open(f"{W}/voice.wav") as w:
    voice = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(float) / 32768
N = len(voice); DUR = N / SR
mus = np.zeros((N, 2))
rng = np.random.default_rng(0)
f = lambda n: 440 * 2 ** ((n - 69) / 12)
scene_of = lambda t: next((s["id"] for s in TL["scenes"] if s["start"] <= t < s["end"]), "outro")


def add(sig, start, gain, pan=0.0):
    i = int(start * SR); j = min(N, i + len(sig))
    if j <= i: return
    mus[i:j, 0] += sig[: j - i] * gain * np.cos((pan + 1) * np.pi / 4)
    mus[i:j, 1] += sig[: j - i] * gain * np.sin((pan + 1) * np.pi / 4)


def tone(freq, dur, harm=(1, .4, .15), det=0.0):
    tt = np.arange(int(dur * SR)) / SR
    return sum(a * np.sin(2 * np.pi * freq * (k + 1) * tt * (1 + det)) for k, a in enumerate(harm)) / sum(harm)


def adsr(n, a, r):
    e = np.ones(n); A = min(n, int(a * SR)); R = min(n - A, int(r * SR))
    e[:A] = np.linspace(0, 1, A); e[n - R:] = np.linspace(1, 0, R)
    return e


CH = [[57, 60, 64], [53, 57, 60], [48, 52, 55], [55, 59, 62]]   # Am F C G, one bar (2 s) each
bars = int(np.ceil(DUR / 2))
for bar in range(bars):
    st = bar * 2.0; sc = scene_of(st); notes = CH[bar % 4] if sc != "outro" else CH[0]
    for n in notes:  # pad, always on
        for det, pan in ((0.002, -0.5), (-0.002, 0.5)):
            s = tone(f(n), 2.6, (1, .3, .1, .05), det)
            add(s * adsr(len(s), .4, .7), st, 0.06, pan)
    if sc in ("context", "solution", "results"):  # soft bass on beats
        for k in range(4):
            s = np.tanh(2 * tone(f(notes[0] - 12), .4, (1, .3)))
            add(s * adsr(len(s), .01, .25), st + k * BEAT, 0.12)
    if sc in ("solution", "results"):  # pluck arpeggio, in key
        arp = [notes[0] + 12, notes[1] + 12, notes[2] + 12, notes[1] + 12]
        for k in range(8):
            s = tone(f(arp[k % 4]), .3, (1, .35, .1)) * np.exp(-np.arange(int(.3 * SR)) / SR * 10)
            add(s, st + k * BEAT / 2, 0.045, 0.3 if k % 2 else -0.3)
    if sc in ("context", "solution", "results"):  # kick and hats
        for k in range(4):
            tt = np.arange(int(.25 * SR)) / SR
            kick = np.sin(2 * np.pi * np.cumsum(50 + 60 * np.exp(-tt * 30)) / SR) * np.exp(-tt * 10)
            if k % 2 == 0 or sc == "results":
                add(kick, st + k * BEAT, 0.3)
            hat = np.diff(rng.standard_normal(int(.05 * SR)), prepend=0) * np.exp(-np.arange(int(.05 * SR)) / SR * 80)
            add(hat, st + k * BEAT + BEAT / 2, 0.025, 0.4)
# soft swell into each scene change, on the beat grid
for s in TL["scenes"][1:]:
    L = int(BEAT * 2 * SR); x = rng.standard_normal(L); y = np.zeros(L); acc = 0.0
    for i in range(L):
        acc += 0.04 * (x[i] - acc); y[i] = acc
    add(y * np.linspace(0, 1, L) ** 2, s["start"] - 2 * BEAT, 0.12)
# outro chime
o = next(s for s in TL["scenes"] if s["id"] == "outro")["start"]
add(tone(f(81), 2.5, (1, .1)) * np.exp(-np.arange(int(2.5 * SR)) / SR * 2), o, 0.05)

# duck the music under the voice (50 ms envelope, 150 ms release)
env = np.sqrt(np.convolve(voice ** 2, np.ones(2400) / 2400, mode="same"))
env = np.convolve(env, np.ones(7200) / 7200, mode="same")
duck = 1 - 0.55 * np.clip(env / max(env.max() * 0.35, 1e-9), 0, 1)  # silent voice: no ducking
mus *= duck[:, None]
mus[-int(1.5 * SR):] *= np.linspace(1, 0, int(1.5 * SR))[:, None]
mus /= np.abs(mus).max() / 0.5
mix = mus + 0.95 * voice[:, None]
mix = np.tanh(mix * 1.1)
mix /= np.abs(mix).max() / 0.89
with wave.open(f"{W}/mix.wav", "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((mix * 32767).astype("<i2").tobytes())
print(f"mix written: {DUR:.1f} s")
