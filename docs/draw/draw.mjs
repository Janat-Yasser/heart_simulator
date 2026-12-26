// Copyright (c) 2026 Janat Yasser. All rights reserved.
/*
 * Draws the pictures of the README (docs/pictures/*.svg), each for wide screens and for phones.
 *
 *     cd docs/draw && npm install && node draw.mjs
 *
 * Every trace is the simulator's own (data/signals.json, written by data/signals.py). Only the two words in the first
 * picture are drawn by hand, as one line that starts and ends where the heartbeat does.
 */
import fs from 'fs';
import { Picture, font, g, rect, circle, path, line, width, n } from './kit.mjs';

font('h', 'barlow-condensed', 600);
font('b', 'barlow', 600);
font('t', 'barlow', 400);
font('d', 'barlow', 500);

const { rhythms, beats, pulse } = JSON.parse(fs.readFileSync(new URL('./data/signals.json', import.meta.url), 'utf8'));
const GREEN = '#33ff77',
  CYAN = '#33ccff',
  YELLOW = '#ffd83d',
  RED = '#ff3b3b',
  WHITE = '#f2f6fa',
  GREY = '#8b98a5',
  BEZEL = '#1a1f25',
  PAPER = '#fff3f1',
  INK = '#2c1516';

/** The oxygen label, with a drawn subscript: the typeface has no small 2. */
const spo2 = (p, x, y, size) =>
  p.text('SpO', x, y, size, 'b', CYAN) +
  p.text('2', x + width('SpO', size, 'b') + size * 0.06, y + size * 0.22, size * 0.68, 'b', CYAN);
const trace = (pts, x0, y0, sx, sy) =>
  pts.map(([t, v], i) => `${i ? 'L' : 'M'}${n(x0 + t * sx)} ${n(y0 - v * sy)}`).join('');

// ---------- the trace that writes ----------

/** "lub dub" as one line, from (0, 0) back to the same height. One unit is the height of a small letter. */
const LUB = [
  [0.45, -0.05, 1.12, -1.35, 1.08, -2.0],
  [1.05, -2.62, 0.52, -2.62, 0.46, -1.95],
  [0.4, -1.3, 0.36, -0.62, 0.5, -0.22],
  [0.6, 0.08, 0.95, 0.04, 1.2, -0.24], // l
  [1.42, -0.5, 1.56, -0.8, 1.62, -1.02],
  [1.5, -0.55, 1.45, 0.05, 1.92, 0.05],
  [2.32, 0.05, 2.55, -0.5, 2.62, -1.02],
  [2.52, -0.52, 2.5, 0.03, 2.86, 0.03],
  [3.1, 0.03, 3.28, -0.18, 3.42, -0.42], // u
  [3.78, -0.98, 4.2, -1.6, 4.16, -2.1],
  [4.12, -2.62, 3.62, -2.62, 3.56, -1.95],
  [3.48, -1.3, 3.38, -0.7, 3.5, -0.3],
  [3.66, 0.2, 4.42, 0.12, 4.5, -0.42],
  [4.55, -0.78, 4.42, -0.95, 4.34, -1.02],
  [4.42, -0.72, 4.75, -0.72, 5.0, -0.8], // b
];
const D = [
  [0.42, 0.02, 0.95, -0.55, 1.28, -0.86],
  [1.05, -1.08, 0.42, -1.04, 0.36, -0.46],
  [0.32, 0.12, 0.95, 0.14, 1.24, -0.4],
  [1.42, -0.85, 1.5, -1.6, 1.55, -2.4],
  [1.5, -1.6, 1.32, -0.6, 1.42, -0.2],
  [1.5, 0.08, 1.8, 0.04, 2.02, -0.24],
];
const shift = (list, dx) => list.map((c) => c.map((v, i) => (i % 2 ? v : v + dx)));
const words = (x0, y0, u) => {
  const c = (list) => list.map((s) => `C${s.map((v, i) => n(i % 2 ? y0 + v * u : x0 + v * u)).join(' ')}`).join('');
  const gap = 6.15,
    second = gap + 2.02 - 1.2; // the second word starts with d, then the same u and b
  return [
    c(LUB) +
      c([
        [5.3, -0.88, 5.3, 0, 5.62, 0],
        [5.8, 0, 6.0, 0, gap, 0],
      ]) +
      c(shift(D, gap)) +
      c(shift(LUB.slice(4), second)) +
      c([[second + 5.3, -0.88, second + 5.3, 0, second + 5.62, 0]]),
    (second + 5.62) * u,
  ];
};

function hero(phone) {
  const [w, h] = phone ? [640, 900] : [880, 500];
  const p = new Picture(phone ? 'hero-phone' : 'hero', w, h, {
    bg: BEZEL,
    radius: phone ? 34 : 26,
    title:
      'CardioSim. Learn to read a heart. On a black patient monitor, a green heartbeat trace runs from left to right, turns into the handwritten words lub dub, and goes on as a heartbeat. Heart rate 72, oxygen 98 percent. A bedside monitor with a simulated patient, so nobody gets hurt.',
  });
  const m = phone ? 16 : 14,
    body = [rect(m, m, w - 2 * m, h - 2 * m, '#000', { rx: phone ? 22 : 15 })];
  p.extra = `<clipPath id="screen">${rect(m, m, w - 2 * m, h - 2 * m, '#000', { rx: phone ? 22 : 15 })}</clipPath><filter id="glow" x="-5%" y="-40%" width="110%" height="180%"><feGaussianBlur stdDeviation="${phone ? 7 : 5}"/></filter>`;
  const top = phone ? 66 : 48;
  body.push(
    p.text('CardioSim', phone ? 44 : 38, top, phone ? 30 : 19, 'b', WHITE),
    p.text('II   25 mm/s', w - (phone ? 44 : 38), top, phone ? 22 : 14.5, 'd', GREEN, { anchor: 'end' }),
  );
  // one path: beats, words, beats
  const base = phone ? 312 : 236,
    u = phone ? 36 : 33.5,
    sx = phone ? 92 : 128,
    sy = phone ? 128 : 100,
    span = beats.at(-1)[0] * sx,
    [, ww] = words(0, 0, u),
    left = (w - ww) / 2,
    y0 = base,
    lead = left - span,
    end = left + ww;
  const mid = (list) => {
    const a = list[0][1],
      b = list.at(-1)[1],
      T = list.at(-1)[0];
    return list.map(([t, v]) => [t, v - a - ((b - a) * t) / T]);
  }; // so that both ends sit on the line
  const run = mid(beats),
    again = trace(run, end, y0, sx, sy),
    before = trace(run, lead - span, y0, sx, sy);
  const d =
    before +
    trace(run, lead, y0, sx, sy).replace('M', 'L') +
    words(left, y0, u)[0] +
    again.replace('M', 'L') +
    trace(run, end + span, y0, sx, sy).replace('M', 'L');
  p.css = `.run{stroke-dasharray:1;animation:run 15s linear infinite}@keyframes run{0%,42%{stroke-dashoffset:0;opacity:1}45%{stroke-dashoffset:0;opacity:0}45.1%{stroke-dashoffset:1;opacity:0}46%{stroke-dashoffset:1;opacity:1}92%,100%{stroke-dashoffset:0;opacity:1}}.heart{animation:heart .833s ease-out infinite;transform-box:fill-box;transform-origin:50% 60%}@keyframes heart{0%{transform:scale(1.25)}45%,100%{transform:none}}`;
  const ink = (o) => line(d, GREEN, phone ? 5 : 3.6, { ...o, pathLength: 1, class: 'run' });
  body.push(`<g clip-path="url(#screen)">${ink({ filter: 'url(#glow)', opacity: 0.75 })}${ink({})}</g>`);
  // words and numbers
  const heart = (x, y, s) =>
    g(
      path(
        'M0 .95C-.35 .55 -1 .15 -1 -.35C-1 -.75 -.72 -.95 -.46 -.95C-.22 -.95 -.06 -.8 0 -.6C.06 -.8 .22 -.95 .46 -.95C.72 -.95 1 -.75 1 -.35C1 .15 .35 .55 0 .95Z',
        GREEN,
        { class: 'heart' },
      ),
      { transform: `translate(${n(x)} ${n(y)}) scale(${s})` },
    );
  if (phone) {
    body.push(p.lines(['Learn to', 'read a heart.'], 42, 520, 104, 'h', WHITE, 98, { ls: -0.012 }));
    body.push(
      p.lines(['A bedside monitor with a simulated patient,', 'so nobody gets hurt.'], 44, 674, 27, 't', GREY, 37),
    );
    body.push(
      line('M44 746H596', '#26303a', 2),
      p.text('HR', 44, 790, 26, 'b', GREEN),
      heart(94, 781, 10),
      p.text('72', 44, 862, 84, 'd', GREEN, { ls: -0.03 }),
      spo2(p, 330, 790, 26),
      p.text('98', 330, 862, 84, 'd', CYAN, { ls: -0.03 }),
    );
  } else {
    body.push(p.text('Learn to read a heart.', 36, 400, 78, 'h', WHITE, { ls: -0.012 }));
    body.push(p.text('A bedside monitor with a simulated patient, so nobody gets hurt.', 39, 440, 20, 't', GREY));
    body.push(
      line('M664 338V466', '#26303a', 1.6),
      p.text('HR', 684, 354, 16, 'b', GREEN),
      heart(717, 349, 6.5),
      p.text('72', 682, 414, 68, 'd', GREEN, { ls: -0.03 }),
      spo2(p, 778, 354, 16),
      p.text('98', 776, 414, 68, 'd', CYAN, { ls: -0.03 }),
      p.text('simulated', 684, 442, 14.5, 'd', '#66727e'),
    );
  }
  p.save(body);
}

// ---------- eight rhythms on paper ----------

const LOOK = [
  ['NORMAL_SINUS', 'Normal', 'regular, one small P wave before every spike'],
  ['BRADYCARDIA', 'Slow', 'the same shape, under 50 beats a minute'],
  ['TACHYCARDIA', 'Fast', 'the same shape, over 100 beats a minute'],
  ['AFIB', 'Atrial fibrillation', 'no rhythm at all, and no P waves'],
  ['PVC', 'An early beat', 'too soon, too wide, then a pause'],
  ['HEART_BLOCK', 'First-degree block', 'a long wait between P wave and spike'],
  ['VTACH', 'Ventricular tachycardia', 'only wide beats, very fast: danger'],
  ['STEMI', 'Heart attack (STEMI)', 'the line stays high after the spike'],
];

function eight(phone) {
  const [w, h] = phone ? [640, 1846] : [880, 850];
  const p = new Picture(phone ? 'eight-phone' : 'eight', w, h, {
    bg: '#f3c9c4',
    radius: phone ? 34 : 26,
    title: `Eight hearts. Eight strips of pink ECG paper, each with about three seconds of one simulated rhythm and what to look for. ${LOOK.map(([, a, b]) => `${a}: ${b}`).join('. ')}.`,
  });
  const body = [p.text('Eight hearts.', phone ? 42 : 37, phone ? 116 : 90, phone ? 108 : 72, 'h', INK, { ls: -0.012 })],
    cw = phone ? 552 : 392,
    ch = phone ? 122 : 116,
    mm = cw / 85; // 3.4 s at 25 mm/s
  if (!phone)
    body.push(
      p.text('Look at the space between the spikes, then at the shape.', 839, 87, 18, 't', '#6b3a38', {
        anchor: 'end',
      }),
    );
  else
    body.push(
      p.lines(['Look at the space between the spikes,', 'then at the shape.'], 44, 166, 28, 't', '#6b3a38', 37),
    );
  const small = [],
    big = [];
  for (let x = 0; x * mm < cw; x++) (x % 5 ? small : big).push(`M${n(x * mm)} 0V${ch}`);
  for (let y = 0; y * mm < ch; y++) (y % 5 ? small : big).push(`M0 ${n(y * mm)}H${cw}`);
  p.extra = `<clipPath id="paper">${rect(0, 0, cw, ch, '#000', { rx: phone ? 14 : 10 })}</clipPath><g id="sheet">${rect(0, 0, cw, ch, PAPER)}${line(small.join(''), '#fbd9d5', phone ? 0.9 : 0.7)}${line(big.join(''), '#f2aaa3', phone ? 1.3 : 1)}</g>`;
  p.css = `.pen{stroke-dasharray:1;animation:pen 12s ease-in-out infinite}@keyframes pen{0%,58%{stroke-dashoffset:0;opacity:1}61%{stroke-dashoffset:0;opacity:0}61.1%{stroke-dashoffset:1;opacity:0}62%{stroke-dashoffset:1;opacity:1}90%,100%{stroke-dashoffset:0;opacity:1}}`;
  LOOK.forEach(([id, name, look], i) => {
    const x = phone ? 44 : 40 + (i % 2) * (cw + 16),
      y = phone ? 238 + i * 198 : 130 + Math.floor(i / 2) * 178,
      pts = rhythms[id].trace,
      vs = pts.map((q) => q[1]),
      hi = Math.max(...vs),
      lo = Math.min(...vs),
      sy = Math.min((ch * 0.8) / (hi - lo), phone ? 58 : 50),
      y0 = ch / 2 + ((hi + lo) / 2) * sy,
      hot = id === 'VTACH' || id === 'STEMI';
    body.push(
      g(
        `<g clip-path="url(#paper)"><use href="#sheet"/>${line(trace(pts, 0, y0, cw / 3.4, sy), INK, phone ? 3 : 2.1, { pathLength: 1, class: 'pen', strokeLinejoin: 'round' })}</g>`,
        { transform: `translate(${n(x)} ${n(y)})` },
      ),
    );
    if (phone)
      body.push(
        p.text(name, x, y + ch + 29, 25, 'b', hot ? '#b3151c' : INK),
        p.text(look, x, y + ch + 57, 22, 't', '#6b3a38'),
      );
    else
      body.push(
        p.text(name, x, y + ch + 22, 17.5, 'b', hot ? '#b3151c' : INK),
        p.text(look, x, y + ch + 42, 15.5, 't', '#6b3a38'),
      );
  });
  p.save(body);
}

// ---------- the pulse follows the heart ----------

function weak(phone) {
  const [w, h] = phone ? [640, 1010] : [880, 520];
  const p = new Picture(phone ? 'pulse-phone' : 'pulse', w, h, {
    bg: BEZEL,
    radius: phone ? 34 : 26,
    title: `The finger misses a beat. Two traces above each other: the heartbeat in green and the pulse at the finger in blue. ${phone ? 'One beat comes early, before the heart has filled, and leaves' : 'Two beats come early, before the heart has filled, and each leaves'} almost no pulse. Over a minute the heart beats ${Math.round(pulse.heart_rate)} times, and the finger feels ${Math.round(pulse.pulse_rate)}.`,
  });
  const m = phone ? 16 : 14,
    W = w - 2 * m,
    body = [rect(m, m, W, h - 2 * m, '#000', { rx: phone ? 22 : 15 })];
  body.push(
    phone
      ? p.lines(['The finger', 'misses a beat.'], 42, 124, 96, 'h', WHITE, 90, { ls: -0.012 })
      : p.text('The finger misses a beat.', 36, 92, 66, 'h', WHITE, { ls: -0.012 }),
  );
  const x0 = phone ? 34 : 30,
    T = phone ? 4.35 : 6,
    tw = w - 2 * x0,
    sx = tw / T,
    crop = (list) => list.filter(([t]) => t <= T),
    eY = phone ? 420 : 236,
    eS = phone ? 82 : 62,
    pY = phone ? 690 : 398,
    pS = phone ? 86 : 64,
    early = pulse.early.filter((t) => t < T);
  const from = 0.17,
    wide = 0.98; // seconds: from just before the early beat to the end of its pulse
  early.forEach((t) =>
    body.push(
      rect(
        x0 + (t - from) * sx,
        eY - (phone ? 152 : 100),
        Math.min(wide, T - t + from) * sx,
        pY - eY + (phone ? 172 : 112),
        '#ffffff',
        { rx: 12, opacity: 0.12 },
      ),
    ),
  );
  p.css = `.run{stroke-dasharray:1;animation:run 12s linear infinite}@keyframes run{0%,50%{stroke-dashoffset:0;opacity:1}53%{stroke-dashoffset:0;opacity:0}53.1%{stroke-dashoffset:1;opacity:0}54%{stroke-dashoffset:1;opacity:1}94%,100%{stroke-dashoffset:0;opacity:1}}`;
  const ink = (list, y, s, c) =>
    line(trace(crop(list), x0, y, sx, s), c, phone ? 4 : 3, { pathLength: 1, class: 'run', strokeLinejoin: 'round' });
  body.push(ink(pulse.ecg, eY, eS, GREEN), ink(pulse.pleth, pY, pS, CYAN));
  const lx = phone ? 44 : 39,
    f = phone ? 23 : 15.5;
  body.push(
    p.text('the heart', lx, eY - (phone ? 124 : 82), f, 'b', GREEN),
    p.text(phone ? 'the pulse' : 'the pulse at the finger', lx, pY - (phone ? 126 : 90), f, 'b', CYAN),
  );
  if (phone) {
    body.push(
      p.lines(['too', 'early'], x0 + (early[0] + 0.24) * sx, eY - 116, 23, 'b', WHITE, 27),
      p.lines(['almost', 'nothing'], x0 + (early[0] + 0.36) * sx, pY - 66, 23, 'b', WHITE, 27, { anchor: 'middle' }),
    );
    body.push(
      line('M44 770H596', '#26303a', 2),
      p.text(String(Math.round(pulse.heart_rate)), 42, 880, 104, 'd', GREEN, { ls: -0.03 }),
      p.lines(['beats a minute,', 'says the ECG'], 44, 918, 24.5, 't', GREY, 32),
      p.text(String(Math.round(pulse.pulse_rate)), 330, 880, 104, 'd', CYAN, { ls: -0.03 }),
      p.lines(['beats a minute,', 'says the finger'], 332, 918, 24.5, 't', GREY, 32),
    );
  } else {
    early.forEach((t) =>
      body.push(
        p.text('too early', x0 + (t + 0.17) * sx, eY - 78, 16.5, 'b', WHITE),
        p.text('almost nothing', x0 + (t - from + wide / 2) * sx, pY - 54, 16.5, 'b', WHITE, { anchor: 'middle' }),
      ),
    );
    body.push(
      line('M39 426H841', '#26303a', 1.6),
      p.text(String(Math.round(pulse.heart_rate)), 38, 482, 58, 'd', GREEN, { ls: -0.03 }),
      p.text('beats a minute, says the ECG', 112, 480, 18.5, 't', GREY),
      p.text(String(Math.round(pulse.pulse_rate)), 470, 482, 58, 'd', CYAN, { ls: -0.03 }),
      p.text('beats a minute, says the finger', 544, 480, 18.5, 't', GREY),
    );
  }
  p.save(body);
}

for (const phone of [false, true]) {
  hero(phone);
  eight(phone);
  weak(phone);
}
