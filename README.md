<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/pictures/hero-phone.svg">
    <img src="docs/pictures/hero.svg" width="880" alt="CardioSim. Learn to read a heart. On a black patient monitor a green heartbeat trace runs from left to right, turns into the handwritten words lub dub, and goes on as a heartbeat. Heart rate 72, oxygen 98 percent. A bedside monitor with a simulated patient, so nobody gets hurt.">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/Janat-Yasser/heart_simulator/actions/workflows/ci.yml"><img src="https://github.com/Janat-Yasser/heart_simulator/actions/workflows/ci.yml/badge.svg" alt="Tests"></a>
</p>

<p align="center">
  <a href="#nobody-tells-it-the-answer">The monitor</a> &nbsp;&nbsp;
  <a href="#eight-hearts">Eight hearts</a> &nbsp;&nbsp;
  <a href="#the-finger-misses-a-beat">The pulse</a> &nbsp;&nbsp;
  <a href="#trained-on-real-patients">Real patients</a> &nbsp;&nbsp;
  <a href="#try-it">Try it</a>
</p>

CardioSim is a bedside patient monitor you can teach with. A simulated patient runs on a black screen like the ones in intensive care: heartbeat in green, pulse in blue, breathing in yellow. Pick a rhythm, and watch what the whole monitor does about it.

> An educational simulator, **not a medical device**. Don't use it for diagnosis.

## Nobody tells it the answer

![The monitor goes from a normal rhythm to ventricular tachycardia: the alarm turns red, the heart-rate box flashes and the pulse wave goes almost flat](docs/monitor.gif)

The monitor doesn't know which rhythm is playing. It finds every beat in the trace, measures it the way a clinician reads a strip, and decides from those measurements. That is why the alarm comes a few seconds after the heart changes, as it does on a real monitor. In the tests it names all eight rhythms correctly, at different speeds and noise levels.

## Eight hearts

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/pictures/eight-phone.svg">
    <img src="docs/pictures/eight.svg" width="880" alt="Eight hearts. Eight strips of pink ECG paper, each with about three seconds of one rhythm. Normal: regular, one small P wave before every spike. Slow: the same shape, under 50 beats a minute. Fast: the same shape, over 100 beats a minute. Atrial fibrillation: no rhythm at all, and no P waves. An early beat: too soon, too wide, then a pause. First-degree block: a long wait between P wave and spike. Ventricular tachycardia: only wide beats, very fast, danger. Heart attack, STEMI: the line stays high after the spike.">
  </picture>
</p>

These strips come straight out of the simulator. In the app, a quiz hides the name, plays one of them, and explains the answer from what it measured on that very strip. You can also print any strip on ECG paper.

| The quiz | A printed strip |
|---|---|
| ![The quiz: four answers under the waveforms, and an explanation of the right one](docs/quiz.png) | ![Six seconds of heartbeat on pink ECG paper, with the time between beats and the measurements](docs/strip.png) |

## The finger misses a beat

<p align="center">
  <picture>
    <source media="(max-width: 640px)" srcset="docs/pictures/pulse-phone.svg">
    <img src="docs/pictures/pulse.svg" width="880" alt="The finger misses a beat. Two traces above each other, the heartbeat in green and the pulse at the finger in blue. Two beats come too early, and each of them leaves almost no pulse. The ECG counts 72 beats a minute, the finger 55.">
  </picture>
</p>

A beat that comes too early finds the heart half empty, so hardly any blood goes out. The ECG counts it and the finger doesn't. Doctors call this a pulse deficit. The simulator gives an early beat hardly any pulse, so the two counts drift apart on the screen, as they would at a bedside. In ventricular tachycardia the pulse wave goes almost flat.

## Trained on real patients

A small neural network labels every beat on the screen. It learned from the heartbeats of 22 real patients and was tested on 22 others it had never seen.

| Kind of beat | Beats tested | It catches | When it says so, it's right |
|---|---:|---:|---:|
| Normal | 44,217 | 97% | 95% |
| Early, from the lower chambers (V) | 3,219 | **91%** | **90%** |
| Early, from the upper chambers (S) | 1,836 | 13% | 35% |
| Half and half (fusion, F) | 388 | 2% | 1% |

The V calls are good enough to use, so the monitor marks them over the trace and counts them for an alarm. S and F beats look almost normal on a new patient, and this network doesn't solve them. The overall 92.9% sounds better than it is, because most beats are normal.

## Try it

```bash
git clone https://github.com/Janat-Yasser/heart_simulator.git && cd heart_simulator
pip install -r requirements.txt
python main.py
```

| Key | |
|---|---|
| **F** | freeze the screen |
| **Space** | silence the alarms for two minutes |
| **N** | take the blood pressure |
| **P** | print a strip |
| **Q** | start the quiz |

It also sounds like a monitor: a beep for every beat, lower when the oxygen falls, and alarm tones in the style of the IEC 60601-1-8 standard.

## What it can't do

- **Real recordings confuse the rhythm rules.** On real MIT-BIH strips they call only about a third of the normal ones normal (`paper/v2_rhythm.py`). They are tuned on the simulator.
- **S beats are mostly missed.** Learning each patient's own baseline for five minutes was tried and didn't help. The shape of the P wave is next.
- **Some rhythms are missing:** second- and third-degree block, and atrial flutter.
- **No profile for children.** You can move the heart-rate alarm limits in Setup, but only the adult set is there to start from.

## Under the hood

<details>
<summary><b>How it fits together</b></summary>

```mermaid
flowchart LR
  G[ECG generator<br/>8 rhythms, real-second timing] --> S[Sweep display<br/>II, Pleth, Resp]
  G --> V[Vitals<br/>pleth per beat, resp, SpO2, BP]
  V --> S
  S --> A[Analyser<br/>measures the last 8 s on screen]
  A --> N[Numerics<br/>HR, QTc, ST, pulse rate]
  A --> L[Alarms<br/>red / yellow / cyan]
  L --> Snd[Alarm tones]
  A --> Q[Quiz explanations]
  S --> B[Beat CNN<br/>trained on MIT-BIH]
  B --> M[V / S marks on the trace,<br/>PVCs per minute]
  M --> L
```

</details>

<details>
<summary><b>What to look for in each rhythm</b></summary>

| Rhythm | What you'll see |
|---|---|
| Normal sinus | Regular, 60–100 bpm, a P before every QRS |
| Sinus bradycardia | Under 50 bpm |
| Sinus tachycardia | Over 125 bpm, narrow QRS |
| Atrial fibrillation | Irregularly irregular RR, wavy baseline, no P waves; pulse strength varies beat to beat |
| PVCs | An early, wide beat every 4th, then a pause; weak pulse on the early beat |
| 1st-degree AV block | PR around 300 ms at a normal rate |
| Ventricular tachycardia | Wide QRS over 150 bpm; red alarm, pleth nearly flat, SpO₂ falls |
| STEMI | ST segment raised after every QRS |

</details>

<details>
<summary><b>How a strip is measured</b></summary>

`ai/classifier.py`:

| Feature | How it's measured |
|---|---|
| Heart rate / RR | QRS detection on both polarities (real PVCs often point down), a 200 ms refractory period (works to about 300 bpm) and a slope check that rejects T waves. On real MIT-BIH test patients it finds 97.8% of beats with 99.7% positive predictivity |
| QRS width | QRS onset to offset, where the slope drops below 12% of its peak |
| P wave and PR | Largest deflection up to 350 ms before the QRS, then P onset to QRS onset |
| ST level | Against the PR baseline at J+60 ms (J+40 ms above 100 bpm). Not assessed above 150 bpm, or on wide complexes |
| QT / QTc | QRS onset to T end (tangent method), Bazett-corrected |

Textbook criteria then decide the rhythm. The percentage on the Analysis page is a **rule margin**, meaning how far the features sit past the deciding threshold. It isn't a calibrated probability.

The generator (`core/ecg_generator.py`) times every wave in real seconds around each R peak, so QT follows Bazett's formula and ventricular beats stay wide at any rate. SpO₂, respiration and blood pressure (`core/vitals.py`) are simulated per rhythm and labelled "(sim)" on screen.

</details>

<details>
<summary><b>The network, and how to train it</b></summary>

```bash
pip install wfdb jax optax
python train_beats.py                       # downloads MIT-BIH from PhysioNet (~100 MB)
python train_beats.py --data path/to/mitdb  # or point it at a local copy
```

- **Input:** 0.6 s of lead II around each R peak (resampled to 360 Hz, band-passed, normalised per beat), plus five timing features: how early the beat came, how long the pause after it was, and the local rhythm.
- **Network:** three 1-D convolutions, global average pooling, then two dense layers with the timing features. About 9,000 weights. It trains in a couple of minutes on a CPU with JAX. The monitor runs it in plain NumPy (`ai/beat_model.py`), so it needs no deep-learning library.
- **Test:** the standard split between patients (de Chazal 2004). It trains on 22 patients (DS1) and is tested on 22 others (DS2), and never mixes one patient's beats across the two. Paced records are left out. The labels are the AAMI classes N, S, V and F.
- **On the simulator** it also labels the beats correctly: every fourth beat of the PVC rhythm, and every beat of ventricular tachycardia.

</details>

<details>
<summary><b>Sound</b></summary>

Everything is synthesised. To use recordings instead, put `heartbeat.wav`, `beep.wav` or `alarm.wav` in `assets/sounds/` (see `assets/sounds/README.txt` for free CC0 sources). Under Setup you can pick QRS tone, heart sounds, both or silent, and turn off the SpO₂-following pitch.

</details>

<details>
<summary><b>Tests</b></summary>

```bash
pip install pytest
pytest
```

84 tests: every rhythm at several heart rates, noise levels and seeds; the heart rate up to 220 bpm; QTc, PR and QRS measurements; the pulse deficit; alarm ranking; quiz questions and explanations; and the trained network on simulated rhythms.

</details>

<details>
<summary><b>Project layout</b></summary>

```
main.py               the monitor window: sweep, numerics, alarms, NIBP, quiz, strips
core/ecg_generator.py ECG generator, 8 rhythms
core/vitals.py        pleth, respiration, simulated SpO2 / BP
core/alarms.py        alarm rules and priorities
core/quiz.py          quiz questions and explanations
ai/classifier.py      rule-based rhythm analyser
audio/sound_engine.py synthesised tones and alarm patterns
ui/monitor.py         sweep channels, parameter boxes, alarm bar
ui/strip.py           printable ECG-paper strip
ui/widgets.py         analysis panel, conduction diagram
ui/heart_page.py      3D heart (OpenGL) or 2D cross-section
ai/beat_model.py      MIT-BIH-trained beat CNN (NumPy inference)
train_beats.py        trains it (JAX), writes ai/beat_cnn.npz
```

The pictures on this page are drawn by `docs/draw/draw.mjs`, from traces the simulator made (`docs/draw/data/signals.py`).

</details>

## Data

Real heartbeats: MIT-BIH Arrhythmia Database (Moody and Mark, 2001), from PhysioNet (Goldberger et al., 2000), under the ODC Attribution License.

© 2026 Janat Yasser. All rights reserved. See [LICENSE](LICENSE).
