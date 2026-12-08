// @ts-check

/** @param {never} x @returns {never} */
function assertNever(x) { throw new Error(`Unhandled union case: ${JSON.stringify(x)}`); }
/** @param {unknown} e */
const ignoreErr = (e) => { void e; };
/** @param {string} k @returns {string | null} */
function storageGet(k) { try { return localStorage.getItem(k); } catch (e) { ignoreErr(e); return null; } }
/** @param {string} k @param {string} v */
function storageSet(k, v) { try { localStorage.setItem(k, v); } catch (e) { ignoreErr(e); } }

if (storageGet('felt-theme') === 'carbon') {
  document.documentElement.setAttribute('data-theme', 'carbon');
  document.getElementById('metaThemeColor')?.setAttribute('content', '#111110');
}

// Exact 1:1 ordinal mirror of fretmidi::ParamId in src/dsp/FeltTypes.h
const P = Object.freeze({
  InputMode: 0, TrackingMode: 1, NoiseGateDb: 2, Sensitivity: 3, TuningRange: 4,
  OpenMidi0: 5, OpenMidi1: 6, OpenMidi2: 7, OpenMidi3: 8, OpenMidi4: 9, OpenMidi5: 10,
  BendMode: 11, BendRange: 12, BendDeadzone: 13, MidiChannel: 14, EmitTimbre: 15,
  EmitPressure: 16, VirtualMpeOut: 17, DryThru: 18, SpeakerSafe: 19, PreviewSynthPatch: 20,
  SynthMkgee: 21, SynthSigur: 22, SynthSubOrgan: 23, SynthVangelis: 24, SynthGlassChoir: 25,
  SynthSpace: 26, SynthReverbTone: 27, SynthShimmer: 28, SynthShimmerColor: 29,
  SynthTone: 30, SynthRes: 31, SynthDrive: 32, SynthDriveBias: 33, SynthWarp: 34,
  SynthWarpRate: 35, SynthDelay: 36, SynthDelayTime: 37, SynthMix: 38,
  HarmMode: 39, HarmKey: 40, HarmScale: 41, HarmIntervals: 42, HarmSnap: 43, HarmMix: 44,
  InputGainDb: 45, OctaveShift: 46, VelocityMode: 47, SustainHold: 48, SplitZone: 49,
  InputProfile: 50, BassOctave: 51, ScaleType: 52, ScaleRoot: 53, HexStringMpe: 54,
  StudioMode: 55, InputChannelMode: 56,
  StrMode0: 57, StrMode1: 58, StrMode2: 59, StrMode3: 60, StrMode4: 61, StrMode5: 62,
  PitchQuantize: 63, SynthSplicer: 64, SynthSplicerMode: 65, DryLevel: 66,
  SynthSwell: 67, SynthGlide: 68, SynthBpm: 69, BassSplit: 70, PadFreeze: 71,
});

const NOTES_12 = ['C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B'];
const VOC_OCTS = ['C2', 'C3', 'C4', 'C5', 'C6'];
const ON_OFF = ['Off', 'On'];
/** @type {SixStrings} */ const DEFAULT_OPEN = [40, 45, 50, 55, 59, 64];
/** @type {ReadonlyArray<{ readonly name: string; readonly notes: SixStrings }>} */
const TUNINGS = [
  { name: 'standard', notes: [40, 45, 50, 55, 59, 64] }, { name: 'drop d', notes: [38, 45, 50, 55, 59, 64] },
  { name: 'eb std', notes: [39, 44, 49, 54, 58, 63] },   { name: 'd std', notes: [38, 43, 48, 53, 57, 62] },
  { name: 'drop c', notes: [36, 43, 48, 53, 57, 62] },   { name: 'dadgad', notes: [38, 45, 50, 55, 57, 62] },
  { name: 'open d', notes: [38, 45, 50, 54, 57, 62] },   { name: 'open g', notes: [38, 43, 50, 55, 59, 62] },
  { name: 'facgce', notes: [41, 45, 48, 55, 60, 64] },
];
const SCALE_SHORT = ['maj', 'min', 'lyd', 'dor', 'mix', 'pent+', 'pent-'];
const PULSE_NAMES = ['trance', 'techno', 'slicer', 'phaser', 'arp'];
const VOICE_NAMES = ['tape', 'bowed', 'organ', 'brass', 'glass'];
const HARM_MASKS = [0, 8, 32, 64, 96, 40, 97, 160, 0, 261, 776];
const HARM_NAMES = ['off', '3rd', '5th', 'oct halo', 'power 5th', 'triad', 'open fifths', 'velvet 9th', 'custom', 'choir below', 'close choir'];
const PLAY_NAMES = ['poly 6', 'split', 'mono'];

/** @param {string} label @param {string} sub @param {boolean} vocal @param {number} mask @param {boolean} spkSafe @param {ReadonlyArray<number>} v @returns {SoundscapePreset} */
const mkPreset = (label, sub, vocal, mask, spkSafe, v) => ({
  label, sub, vocal, mask, spkSafe,
  vals: [
    [P.SynthSpace, v[0] || 0], [P.SynthReverbTone, v[1] || 0], [P.SynthShimmer, v[2] || 0], [P.SynthShimmerColor, v[3] || 0],
    [P.SynthTone, v[4] || 0], [P.SynthRes, v[5] || 0], [P.SynthDrive, v[6] || 0], [P.SynthDriveBias, v[7] || 0],
    [P.SynthWarp, v[8] || 0], [P.SynthWarpRate, v[9] || 0], [P.SynthDelay, v[10] || 0], [P.SynthDelayTime, v[11] || 0],
    [P.SynthMix, v[12] || 1], [P.HarmMode, v[13] || 0], [P.HarmIntervals, v[14] || 0], [P.HarmMix, v[15] || 0.72],
    [P.InputProfile, v[16] || 0], [P.VelocityMode, v[17] || 0], [P.EmitPressure, v[18] || 1], [P.NoiseGateDb, v[19] || -58.5], [P.Sensitivity, v[20] || 0.5]],
});

/** @type {ReadonlyArray<SoundscapePreset>} */
const SOUNDSCAPES = [
  mkPreset('Tape Deck',     'warm vintage cassette', false, 1,  false, [0.44, 0.44, 0.14, 0.42, 0.64, 0.20, 0.56, 0.25, 0.58, 0.38, 0.30, 0.45, 1.00, 0,  0,   0.72, 0, 0, 1, -58.5, 0.50]),
  mkPreset('Still Water',   'bowed chamber strings', false, 2,  false, [0.72, 0.54, 0.34, 0.50, 0.72, 0.15, 0.18, 0.20, 0.44, 0.26, 0.38, 0.58, 1.00, 0,  0,   0.72, 0, 0, 2, -58.5, 0.50]),
  mkPreset('Warm Organ',    'tape + sub drawbar',    false, 5,  false, [0.52, 0.46, 0.12, 0.40, 0.68, 0.16, 0.38, 0.22, 0.40, 0.34, 0.22, 0.42, 1.00, 0,  0,   0.72, 0, 0, 1, -58.5, 0.50]),
  mkPreset('Velvet Ninth',  'tape + glass ninth',    false, 17, false, [0.72, 0.56, 0.62, 0.64, 0.70, 0.24, 0.42, 0.30, 0.52, 0.44, 0.42, 0.50, 1.00, 7,  160, 0.74, 0, 1, 1, -58.5, 0.50]),
  mkPreset('Brass Horizon', 'organ + brass fifth',   false, 12, false, [0.78, 0.58, 0.42, 0.58, 0.66, 0.28, 0.34, 0.36, 0.48, 0.30, 0.36, 0.52, 1.00, 4,  96,  0.72, 0, 0, 2, -58.5, 0.50]),
  mkPreset('Open Air',      'speaker-safe acoustic', false, 3,  true,  [0.58, 0.52, 0.42, 0.48, 0.68, 0.14, 0.22, 0.30, 0.30, 0.30, 0.24, 0.38, 0.88, 3,  64,  0.58, 2, 1, 1, -58.0, 0.50]),
  mkPreset('Vocal Choir',   'singing choir below',   true,  20, true,  [0.70, 0.62, 0.34, 0.52, 0.78, 0.12, 0.16, 0.18, 0.38, 0.28, 0.26, 0.46, 0.94, 9,  261, 0.80, 2, 0, 1, -54.0, 0.55]),
  mkPreset('Vocal Bloom',   'close vocal harmony',   true,  18, true,  [0.82, 0.70, 0.56, 0.66, 0.74, 0.14, 0.14, 0.20, 0.44, 0.30, 0.34, 0.54, 0.96, 10, 776, 0.78, 2, 0, 2, -54.0, 0.55]),
];

/** @param {number} m */ const noteName = (m) => (NOTES_12[((m % 12) + 12) % 12] || 'C') + (Math.floor(m / 12) - 1);
/** @param {number} v @param {number} lo @param {number} hi */ const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
/** @param {string} hex @param {number} a */ const hexAlpha = (hex, a) => `rgba(${parseInt(hex.slice(1, 3), 16) || 27},${parseInt(hex.slice(3, 5), 16) || 26},${parseInt(hex.slice(5, 7), 16) || 24},${clamp(a, 0, 1).toFixed(3)})`;
/** @param {WheelEvent} e */ const wheelSign = (e) => ([Math.sign(-e.deltaY), Math.sign(e.deltaX)][Number(Math.abs(e.deltaX) > Math.abs(e.deltaY))] ?? 0) || 1;
/** @param {number} tp @param {number} ch @param {number} a @param {number} b */ const midiBytes = (tp, ch, a, b) => [[0x90 | ch, a & 0x7f, b & 0x7f], [0x80 | ch, a & 0x7f, 0], [0xe0 | ch, a & 0x7f, (a >> 7) & 0x7f], [0xd0 | ch, b & 0x7f], [0xb0 | ch, 74, b & 0x7f]][tp];

function boot() {
  /** @param {string} id @returns {HTMLElement} */
  const el = (id) => { const n = document.getElementById(id); if (!n) throw new Error(`Missing #${id}`); return n; };
  /** @param {string} id */ const selEl = (id) => /** @type {HTMLSelectElement} */ (el(id));
  /** @param {string} id */ const btnEl = (id) => /** @type {HTMLButtonElement} */ (el(id));
  /** @param {string} id */ const cvEl = (id) => /** @type {HTMLCanvasElement} */ (el(id));
  /** @param {HTMLCanvasElement} c */ const ctx2d = (c) => { const cx = c.getContext('2d'); if (!cx) throw new Error('No 2D'); return cx; };

  const pitchCanvas = cvEl('pitchCanvas'), pitchCtx = ctx2d(pitchCanvas), voiceCanvas = cvEl('voiceCanvas'), voiceCtx = ctx2d(voiceCanvas);
  const pianoCanvas = cvEl('pianoCanvas'), pianoCtx = ctx2d(pianoCanvas), fbCanvas = cvEl('fretboard'), fbCtx = ctx2d(fbCanvas);
  const params = new Float32Array(72);
  /** @type {Float32Array} */ let telem = new Float32Array(80);
  /** @param {number} id */ const pv = (id) => params[id] || 0;
  /** @param {number} i */ const tv = (i) => telem[i] || 0;

  /** @type {ReadonlyArray<readonly [number, number]>} */ ([
    [P.NoiseGateDb, -58.5], [P.Sensitivity, 0.5], [P.BendMode, 2], [P.BendRange, 2], [P.BendDeadzone, 2],
    [P.MidiChannel, 1], [P.EmitTimbre, 1], [P.EmitPressure, 1], [P.SynthMkgee, 1], [P.SynthMix, 1],
    [P.HarmKey, 4], [P.HarmSnap, 1], [P.HarmMix, 0.72], [P.OctaveShift, 2], [P.HexStringMpe, 1],
    [P.SynthSplicerMode, 2], [P.SynthBpm, 132],
  ]).forEach(([k, v]) => { params[k] = v; });
  DEFAULT_OPEN.forEach((m, s) => { params[P.OpenMidi0 + s] = m; telem[10 + s] = telem[16 + s] = -1; });
  telem.fill(-1, 43, 55);

  /** @type {Record<number, number>} */
  const fxSaved = { [P.DryLevel]: 0.45, [P.SynthSwell]: 0.48, [P.SynthGlide]: 0.38, [P.SynthWarp]: 0.58, [P.SynthTone]: 0.64, [P.SynthShimmer]: 0.14, [P.SynthDrive]: 0.56, [P.SynthDelay]: 0.30, [P.SynthSpace]: 0.44, [P.SynthSplicer]: 0.82 };
  /** @type {PatchSelection} */ let patchSel = { kind: 'factory', index: 0, dirty: false };
  /** @type {StageView} */ let stageView = 'pitch';
  /** @type {EngineSource} */ let source = { kind: 'idle' };
  /** @type {number[]} */ const openStrings = [...DEFAULT_OPEN];
  let focusedStr = 0, tuningPopoverOpen = false, osEchoAssist = false, lastFactoryIdx = 0;

  /** @type {SavedUserPatch[]} */ let userPresets = [];
  try {
    const p = JSON.parse(storageGet('felt-user-presets-v2') || '[]');
    if (Array.isArray(p)) userPresets = p.slice(0, 8);
  } catch (e) { ignoreErr(e); userPresets = []; }

  let audioCtx = /** @type {AudioContext | null} */ (null), worklet = /** @type {AudioWorkletNode | null} */ (null);
  let synthAnalyser = /** @type {AnalyserNode | null} */ (null), wakeLock = /** @type {WakeLockSentinel | null} */ (null);
  let wasmBuf = /** @type {ArrayBuffer | null} */ (null), weightsBuf = /** @type {ArrayBuffer | null} */ (null);
  let midiAccess = /** @type {MIDIAccess | null} */ (null), midiOut = /** @type {MIDIOutput | null} */ (null);
  let workletLoaded = false, audioBusy = false;
  const synthWaveBuf = new Float32Array(1024), smoothSynthWave = new Float32Array(256);

  function readPalette() {
    const cs = getComputedStyle(document.documentElement), g = (/** @type {string} */ k, /** @type {string} */ fb) => cs.getPropertyValue(k).trim() || fb;
    const dark = document.documentElement.getAttribute('data-theme') === 'carbon';
    el('btnTheme').setAttribute('aria-pressed', String(dark));
    return { dark, bay: g('--bay', '#E5F1E8'), surface: g('--surface', '#F7FCF8'), ink: g('--ink', '#151A16'), muted: g('--muted', '#5F6E63'), border: g('--border', '#B5C8BA'), hair: g('--hair', '#CFE0D3'), persimmon: g('--persimmon', '#D94E28'), pine: g('--pine', '#1F6E5C') };
  }
  let palette = readPalette();

  /** @param {WorkletInboundMsg} msg @param {Transferable[]} [transfer] */
  const postWorklet = (msg, transfer) => { worklet?.port.postMessage(msg, transfer || []); };
  /** @param {number} id @param {number} val */
  function setParam(id, val, send = true) { params[id] = val; if (send) postWorklet({ type: 'param', id, value: val }); }
  const asSix = () => /** @type {SixStrings} */ ([openStrings[0] || 40, openStrings[1] || 45, openStrings[2] || 50, openStrings[3] || 55, openStrings[4] || 59, openStrings[5] || 64]);

  function syncAllWorkletParams() {
    if (!worklet) return;
    postWorklet({ type: 'params', pairs: Array.from(params, (v, i) => /** @type {const} */ ([i, v])) });
    postWorklet({ type: 'openStrings', notes: asSix() });
    postWorklet({ type: 'tunerMode', value: stageView === 'tuner' });
  }

  const isVocal = () => pv(P.InputMode) > 0.5, isMono = () => isVocal() || pv(P.TrackingMode) > 0.5;
  const isSplit = () => !isMono() && pv(P.BassSplit) > 0.5, isSafe = () => pv(P.SpeakerSafe) > 0.5;
  const playIdx = () => Math.min(2, 2 * Number(isMono()) + Number(isSplit()));
  const patchMask = () => VOICE_NAMES.reduce((m, _, i) => m | (Number(pv(P.SynthMkgee + i) > 0.5) << i), 0);
  function markEdited() { if (!patchSel.dirty) { patchSel = { ...patchSel, dirty: true }; renderPresetHeader(); } }

  /** @type {ReadonlyArray<readonly [HTMLSelectElement, HTMLElement]>} */
  const SELECT_PAIRS = [
    [selEl('inputSelect'), el('inputSelectLbl')], [selEl('inputSelectFull'), el('inputSelectFullLbl')],
    [selEl('midiSelect'), el('midiSelectLbl')], [selEl('harmPresetSelect'), el('harmPresetSelectLbl')],
    [selEl('keySelect'), el('keySelectLbl')], [selEl('scaleSelect'), el('scaleSelectLbl')],
  ];
  const syncSelectLabels = () => SELECT_PAIRS.forEach(([s, l]) => { l.textContent = (s.options[s.selectedIndex] || s.options[0])?.textContent || ''; });
  SELECT_PAIRS.forEach(([s]) => s.addEventListener('change', syncSelectLabels));

  /** @param {string} prefix @param {number} norm01 @param {number} zeroNorm */
  function renderRibbon(prefix, norm01, zeroNorm = 0) {
    const fill = document.getElementById(prefix + 'Fill'), thumb = document.getElementById(prefix + 'Thumb'), zero = document.getElementById(prefix + 'Zero');
    const n = clamp(norm01, 0, 1), z = clamp(zeroNorm, 0, 1);
    if (fill) { fill.style.left = (Math.min(z, n) * 100).toFixed(2) + '%'; fill.style.width = (Math.abs(n - z) * 100).toFixed(2) + '%'; }
    if (zero) zero.style.left = (z * 100).toFixed(2) + '%';
    if (thumb) thumb.style.left = clamp(n * 100, 3, 97).toFixed(2) + '%';
  }

  /** @param {HTMLElement} trackEl @param {number} min @param {number} max @param {number} step @param {number} def @param {() => number} get @param {(v: number) => void} set */
  function bindRibbon(trackEl, min, max, step, def, get, set) {
    let dragging = false, lastTap = 0;
    const commit = (/** @type {number} */ raw) => { const s = Math.round(clamp(raw, min, max) / step) * step; set(s); trackEl.setAttribute('aria-valuenow', String(Math.round(s * 10) / 10)); };
    const fromX = (/** @type {number} */ cx) => { const r = trackEl.getBoundingClientRect(); commit(min + clamp((cx - r.left - 3) / Math.max(1, r.width - 6), 0, 1) * (max - min)); };
    trackEl.addEventListener('pointerdown', (e) => {
      e.preventDefault(); const now = performance.now();
      if (e.pointerType === 'touch' && now - lastTap < 320) { lastTap = 0; commit(def); return; }
      lastTap = now; dragging = true; trackEl.setPointerCapture(e.pointerId); fromX(e.clientX);
    });
    trackEl.addEventListener('pointermove', (e) => { if (dragging) fromX(e.clientX); });
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((ev) => trackEl.addEventListener(ev, () => { dragging = false; }));
    trackEl.addEventListener('dblclick', () => commit(def));
    trackEl.addEventListener('wheel', (e) => { e.preventDefault(); commit(get() + wheelSign(e) * step); }, { passive: false });
  }

  /** @param {number} id @param {string} track @param {string} tog @param {string} row @param {string} val @param {number} def @param {boolean} cut */
  const mkFx = (id, track, tog, row, val, def, cut = false) => ({
    id, track, tog, row, val, def, cut: Number(cut), eps: 0.008 + 0.007 * Number(cut), saveEps: 0.02 + 0.02 * Number(cut), offLbl: ['off', 'open'][Number(cut)] || 'off',
  });
  const FX_ROWS = [
    mkFx(P.SynthWarp, 'fxWarp', 'togWarp', 'rowWarp', 'valWarp', 0.45), mkFx(P.SynthTone, 'fxTone', 'togTone', 'rowTone', 'valTone', 0.64, true),
    mkFx(P.SynthShimmer, 'fxShimmer', 'togShimmer', 'rowShimmer', 'valShimmer', 0.35), mkFx(P.SynthDrive, 'fxDrive', 'togDrive', 'rowDrive', 'valDrive', 0.45),
    mkFx(P.SynthDelay, 'fxDelay', 'togDelay', 'rowDelay', 'valDelay', 0.32), mkFx(P.SynthSpace, 'fxSpace', 'togSpace', 'rowSpace', 'valSpace', 0.48),
    mkFx(P.SynthSplicer, 'fxSplicer', 'togSplicer', 'rowSplicer', 'valSplicer', 0.82), mkFx(P.SynthSwell, 'fxSwell', 'togSwell', 'rowSwell', 'valSwell', 0.48),
    mkFx(P.SynthGlide, 'fxGlide', 'togGlide', 'rowGlide', 'valGlide', 0.38),
  ];

  /** @param {string} id @param {string} attr @param {number} activeVal */
  const syncSegDom = (id, attr, activeVal) => el(id).querySelectorAll('button').forEach((b) => b.classList.toggle('active', (Number(b.getAttribute(attr)) | 0) === activeVal));

  function renderAllControls() {
    const voc = isVocal(), safe = isSafe(), mask = patchMask(), pIdx = playIdx(), oct = Math.round(pv(P.OctaveShift)) - 2;
    syncSegDom('inputModeSeg', 'data-vocal', Number(voc));
    syncSegDom('polySeg', 'data-play', pIdx);
    el('polySeg').querySelectorAll('button').forEach((b) => { b.disabled = voc && (Number(b.getAttribute('data-play')) | 0) !== 2; });
    syncSegDom('quantSeg', 'data-q', Math.round(pv(P.PitchQuantize)));
    syncSegDom('octSeg', 'data-oct', oct);
    syncSegDom('modeSeg', 'data-studio', Math.round(pv(P.StudioMode)));
    syncSegDom('bendSeg', 'data-bend', Math.round(pv(P.BendMode)));

    const actVoices = VOICE_NAMES.filter((_, i) => ((mask >> i) & 1) !== 0);
    el('patchSeg').querySelectorAll('button').forEach((b, i) => b.classList.toggle('active', ((mask >> i) & 1) !== 0));
    const vLbl = ['muted', actVoices[0], actVoices.join(' + ')][actVoices.length] || `${actVoices.length} voices`;
    const octSign = ['', '+'][Number(oct > 0)] || '';
    el('layerPill').textContent = vLbl;
    el('voicesSummary').textContent = vLbl + ((oct && ` \u00B7 oct ${octSign}${oct}`) || '');

    const hMode = Math.round(pv(P.HarmMode)), hKey = Math.round(pv(P.HarmKey)), hScale = Math.round(pv(P.HarmScale)), hSnap = pv(P.HarmSnap) > 0.5;
    const effHarm = (hMode === 8 && Math.round(pv(P.HarmIntervals))) || HARM_MASKS[hMode] || 0;
    el('intervalRow').querySelectorAll('button').forEach((b) => b.classList.toggle('active', (effHarm & (Number(b.getAttribute('data-bit')) | 0)) !== 0));
    selEl('harmPresetSelect').value = String(hMode); selEl('keySelect').value = String(hKey); selEl('scaleSelect').value = String(hScale);
    syncSelectLabels();
    el('btnSnap').classList.toggle('active', hSnap);
    el('btnSnap').textContent = ['chromatic', 'in-key'][Number(hSnap)] || 'chromatic';
    el('harmPill').textContent = (effHarm && `${HARM_NAMES[hMode] || 'on'} \u00B7 ${NOTES_12[hKey] || 'E'} ${SCALE_SHORT[hScale] || 'maj'}`) || 'off';

    const gainDb = pv(P.InputGainDb), dryLvl = pv(P.DryLevel);
    renderRibbon('dialGain', (gainDb + 18) / 42, 18 / 42);
    el('dialGainVal').textContent = (['', '+'][Number(gainDb > 0)] || '') + gainDb.toFixed(1) + ' dB';
    if (dryLvl > 0.02) fxSaved[P.DryLevel] = dryLvl;
    const dryOn = !safe && dryLvl > 0.008, dryPct = `${Math.round(dryLvl * 100)}%`;
    btnEl('togDry').disabled = safe;
    el('togDry').classList.toggle('on', dryOn); el('rowDry').classList.toggle('bypassed', !dryOn); el('rowDry').classList.toggle('safe-locked', safe);
    renderRibbon('dialDry', Number(!safe) * dryLvl);
    el('dialDryVal').textContent = (safe && 'safe') || (dryOn && dryPct) || 'off';
    el('levelsSummary').textContent = (safe && 'dry muted (safe)') || (dryOn && `dry ${dryPct}`) || '';

    /** @type {ReadonlyArray<readonly [string, number]>} */ ([['dialMix', P.SynthMix], ['dialHarm', P.HarmMix], ['dialSens', P.Sensitivity]]).forEach(([pref, id]) => {
      renderRibbon(pref, pv(id)); el(pref + 'Val').textContent = `${Math.round(pv(id) * 100)}%`;
    });
    const playTags = [(voc && 'vocal mono') || PLAY_NAMES[pIdx] || 'poly 6'];
    if (pv(P.SynthSwell) > 0.008) playTags.push('swell');
    if (pv(P.SynthGlide) > 0.008) playTags.push('glide');
    el('playSummary').textContent = playTags.join(' \u00B7 ');

    let activeFx = 0, spOn = false;
    FX_ROWS.forEach((row, i) => {
      const v = pv(row.id), dist = Math.abs(row.cut - v), on = dist > row.eps;
      if (dist > row.saveEps) fxSaved[row.id] = v;
      el(row.tog).classList.toggle('on', on); el(row.row).classList.toggle('bypassed', !on);
      renderRibbon(row.track, v);
      el(row.val).textContent = (on && `${Math.round(v * 100)}%`) || row.offLbl;
      activeFx += Number(i < 7 && on);
      if (row.id === P.SynthSplicer) spOn = on;
    });
    const spMode = Math.round(pv(P.SynthSplicerMode));
    el('rowPulse').classList.toggle('dim', !spOn);
    syncSegDom('pulseSeg', 'data-m', spMode);
    el('fxSummary').textContent = (spOn && `splicer ${PULSE_NAMES[spMode] || 'slicer'} \u00B7 ${activeFx} on`) || `${activeFx} active`;

    const bpm = Math.round(clamp(pv(P.SynthBpm), 60, 180)), gateDb = pv(P.NoiseGateDb), ac = Math.round(pv(P.InputProfile)) === 2, frz = pv(P.PadFreeze) > 0.5, isTun = stageView === 'tuner';
    el('btnBpmPill').textContent = `${bpm} bpm`; el('btnBpmPill').classList.toggle('alt', bpm !== 132);
    el('meterGateLine').style.left = clamp(((gateDb + 75) / 75) * 100, 0, 100).toFixed(1) + '%';
    el('gateDbLbl').textContent = `gate ${Math.round(gateDb)}`;
    el('btnSafeHero').classList.toggle('safe-on', safe); el('btnSpeakerSafe').classList.toggle('active', safe); el('safeStrip').classList.toggle('active', safe);
    el('safeBtnLbl').textContent = `Speaker-Safe: ${ON_OFF[Number(safe)] || 'Off'}`;
    el('btnAcoustic').classList.toggle('active', ac); el('btnAcoustic').textContent = `Acoustic: ${ON_OFF[Number(ac)] || 'Off'}`;
    el('btnHold').classList.toggle('hold-on', frz); el('btnHold').setAttribute('aria-pressed', String(frz));
    el('btnTuner').classList.toggle('tuner-on', isTun); el('btnTuner').textContent = ['tuner', 'tuning'][Number(isTun)] || 'tuner';
    el('pitchStamp').textContent = (isTun && 'TUNER') || ['STAGE', 'VOCAL'][Number(voc)] || 'STAGE';
    el('screenHudTr').style.display = ['', 'none'][Number(isTun)] || '';
    el('btnTuningPill').style.display = ['', 'none'][Number(voc)] || '';
    el('stageStringNotes').style.display = ['', 'none'][Number(voc || isTun)] || '';
    if (voc && tuningPopoverOpen) setTuningPopover(false);
    renderStringTuningUi(); renderPresetHeader();
  }

  const matchingTuningIndex = () => TUNINGS.findIndex((t) => t.notes.every((m, s) => m === openStrings[s]));

  function renderStringTuningUi() {
    const pIdx = matchingTuningIndex(), pill = el('btnTuningPill');
    pill.textContent = TUNINGS[pIdx]?.name || 'custom';
    pill.classList.toggle('alt', pIdx !== 0);
    pill.setAttribute('aria-expanded', String(tuningPopoverOpen));
    el('stageStringNotes').querySelectorAll('.str-axis-btn').forEach((node) => {
      const s = Number(node.getAttribute('data-s')) | 0, m = openStrings[s] || 40;
      node.textContent = noteName(m); node.classList.toggle('alt-note', m !== (DEFAULT_OPEN[s] || 40));
    });
    syncSegDom('tuningPresetsRow', 'data-tp', pIdx);
    el('tuningStringsRow').querySelectorAll('.ts-cell').forEach((cell) => {
      const s = Number(cell.getAttribute('data-s')) | 0, nb = cell.querySelector('.ts-note');
      cell.classList.toggle('focused', s === focusedStr);
      if (nb) nb.textContent = noteName(openStrings[s] || 40);
    });
  }

  /** @param {readonly number[]} notes */
  function applyOpenStrings(notes, save = true) {
    DEFAULT_OPEN.forEach((fb, s) => { openStrings[s] = params[P.OpenMidi0 + s] = clamp(Math.round(Number(notes[s] || fb)), 36, 76); });
    const pIdx = matchingTuningIndex();
    params[P.TuningRange] = [9, pIdx][Number(pIdx >= 0)] ?? 9;
    renderStringTuningUi();
    postWorklet({ type: 'openStrings', notes: asSix() });
    if (pIdx >= 0) postWorklet({ type: 'param', id: P.TuningRange, value: pIdx });
    drawHeroPitch(); drawFretboard();
    if (save) scheduleSave();
  }

  /** @param {boolean} open @param {number} [focus] */
  function setTuningPopover(open, focus = -1) {
    tuningPopoverOpen = open && !isVocal();
    if (focus >= 0 && focus < 6) focusedStr = focus;
    el('tuningPopover').classList.toggle('open', tuningPopoverOpen);
    renderStringTuningUi();
  }

  function persistUserPresets() {
    userPresets.forEach((u, i) => { u.code = `U${i + 1}`; });
    storageSet('felt-user-presets-v2', JSON.stringify(userPresets));
  }

  function renderPresetHeader() {
    const idxEl = el('presetIdx'), titleEl = el('presetTitle');
    switch (patchSel.kind) {
      case 'factory': {
        const sc = SOUNDSCAPES[patchSel.index] || SOUNDSCAPES[0];
        idxEl.textContent = String(patchSel.index + 1).padStart(2, '0'); idxEl.classList.toggle('vocal', Boolean(sc?.vocal)); titleEl.textContent = sc?.label || 'Tape Deck';
        break;
      }
      case 'user': {
        const up = userPresets[patchSel.slot];
        idxEl.textContent = up?.code || `U${patchSel.slot + 1}`; idxEl.classList.toggle('vocal', Boolean(up?.vocal)); titleEl.textContent = up?.label || 'User Patch';
        break;
      }
      case 'random':
        idxEl.textContent = 'RN'; idxEl.classList.toggle('vocal', isVocal()); titleEl.textContent = 'Random';
        break;
      default: assertNever(patchSel);
    }
    el('btnPresetName').classList.toggle('edited', patchSel.dirty);
    renderPresetMenu();
  }

  const closePresetMenu = () => { el('presetMenu').classList.remove('open'); el('btnPresetName').setAttribute('aria-expanded', 'false'); };

  function renderPresetMenu() {
    const menu = el('presetMenu');
    menu.innerHTML = '';
    const saveBtn = Object.assign(document.createElement('button'), { type: /** @type {'button'} */ ('button'), id: 'btnSaveUserPatch', className: 'preset-save-act', innerHTML: `<span>+ save current patch</span><span class="preset-item-num">${userPresets.length}/8</span>` });
    saveBtn.onclick = (e) => { e.stopPropagation(); saveUserPatch(); };
    menu.appendChild(saveBtn);
    const addHdr = (/** @type {string} */ t) => menu.appendChild(Object.assign(document.createElement('div'), { className: 'preset-item-hdr', textContent: t }));
    const mkItem = (/** @type {string} */ code, /** @type {string} */ lbl, /** @type {string} */ sub, /** @type {boolean} */ act, /** @type {() => void} */ fn) => {
      const b = Object.assign(document.createElement('button'), { type: /** @type {'button'} */ ('button'), className: 'preset-item', innerHTML: `<span class="preset-item-left"><span class="preset-item-num">${code}</span><span>${lbl}</span></span><span class="preset-item-sub">${sub}</span>` });
      b.classList.toggle('active', act); b.onclick = () => { closePresetMenu(); fn(); };
      return b;
    };
    if (userPresets.length > 0) {
      addHdr('Saved');
      userPresets.forEach((up, uIdx) => {
        const row = Object.assign(document.createElement('div'), { className: 'preset-user-row' });
        const b = mkItem(up.code, up.label, up.sub, patchSel.kind === 'user' && patchSel.slot === uIdx && !patchSel.dirty, () => applyUserPatch(uIdx));
        const del = Object.assign(document.createElement('button'), { type: /** @type {'button'} */ ('button'), className: 'preset-del-btn', textContent: '\u00D7' });
        del.onclick = (e) => {
          e.stopPropagation(); userPresets.splice(uIdx, 1); persistUserPresets();
          if (patchSel.kind === 'user') {
            if (patchSel.slot === uIdx) patchSel = { kind: 'factory', index: lastFactoryIdx, dirty: true };
            else patchSel = { kind: 'user', slot: patchSel.slot - Number(patchSel.slot > uIdx), dirty: patchSel.dirty };
          }
          renderPresetHeader(); scheduleSave();
        };
        row.append(b, del); menu.appendChild(row);
      });
    }
    SOUNDSCAPES.forEach((sc, idx) => {
      if (idx === 0 || idx === 6) addHdr(['Guitar', 'Vocal'][Number(idx === 6)] || 'Guitar');
      menu.appendChild(mkItem(String(idx + 1).padStart(2, '0'), sc.label, sc.sub, patchSel.kind === 'factory' && patchSel.index === idx && !patchSel.dirty, () => applyFactoryPatch(idx)));
    });
  }

  /** @param {number} idx */
  function applyFactoryPatch(idx, skipSave = false) {
    const i = ((idx % SOUNDSCAPES.length) + SOUNDSCAPES.length) % SOUNDSCAPES.length, sc = SOUNDSCAPES[i];
    if (!sc) return;
    const prevVoc = isVocal(), v01 = Number(sc.vocal);
    lastFactoryIdx = i; patchSel = { kind: 'factory', index: i, dirty: false };
    params[P.InputMode] = params[P.TrackingMode] = v01;
    params[P.BassSplit] = params[P.PadFreeze] = params[P.SynthSplicer] = params[P.SynthSwell] = params[P.SynthGlide] = 0;
    params[P.SynthBpm] = 132; params[P.HarmKey] = 4; params[P.HarmScale] = 0; params[P.HarmSnap] = 1;
    params[P.SpeakerSafe] = Number(sc.spkSafe);
    if (sc.spkSafe) params[P.DryLevel] = params[P.DryThru] = 0;
    VOICE_NAMES.forEach((_, v) => { params[P.SynthMkgee + v] = (sc.mask >> v) & 1; });
    sc.vals.forEach(([id, val]) => { params[id] = val; });
    if (prevVoc !== sc.vocal) clearPitchHistory();
    syncAllWorkletParams(); renderAllControls();
    if (!skipSave) scheduleSave();
  }

  function saveUserPatch() {
    const mask = patchMask(), names = VOICE_NAMES.filter((_, i) => ((mask >> i) & 1) !== 0).map((s) => (s[0] || '').toUpperCase() + s.slice(1));
    let base = ['Dry Patch', names[0], names.join(' + ')][names.length] || `${names.length} Voices`;
    if (isVocal()) base = `Vocal ${names[0] || 'Patch'}`;
    else if (isSplit() && names.length <= 1) base += ' Split';
    let label = base, suf = 2;
    while (userPresets.some((u) => u.label === label)) label = `${base} ${suf++}`;
    /** @type {Array<readonly [number, number]>} */ const snap = [];
    params.forEach((v, i) => { if (i !== P.TuningRange && (i < P.OpenMidi0 || i > P.OpenMidi5) && i !== P.PadFreeze) snap.push([i, v]); });
    let slot = Math.min(7, userPresets.length);
    if (userPresets.length >= 8 && patchSel.kind === 'user') slot = patchSel.slot;
    userPresets[slot] = { code: `U${slot + 1}`, label, sub: `${PLAY_NAMES[playIdx()] || 'poly6'} \u00B7 ${Math.round(pv(P.SynthBpm))} bpm`, vocal: isVocal(), params: snap };
    persistUserPresets();
    patchSel = { kind: 'user', slot, dirty: false };
    closePresetMenu(); renderPresetHeader(); flashStatus(`saved U${slot + 1} ${label}`); scheduleSave();
  }

  /** @param {number} slot */
  function applyUserPatch(slot, skipSave = false) {
    const up = userPresets[slot];
    if (!up) return;
    const prevVoc = isVocal();
    up.params.forEach(([id, val]) => { if (id >= 0 && id < params.length) params[id] = val; });
    params[P.PadFreeze] = 0; patchSel = { kind: 'user', slot, dirty: false };
    if (prevVoc !== isVocal()) clearPitchHistory();
    syncAllWorkletParams(); renderAllControls();
    if (!skipSave) scheduleSave();
  }

  function randomizePatch() {
    const rr = (/** @type {number} */ a, /** @type {number} */ b) => Math.round((a + Math.random() * (b - a)) * 100) / 100;
    const ord = [0, 1, 2, 3, 4].sort(() => Math.random() - 0.5), cnt = 1 + Number(Math.random() >= 0.34) + Number(Math.random() >= 0.84);
    let nextMask = ord.slice(0, cnt).reduce((m, k) => m | (1 << k), 0);
    if (nextMask === patchMask()) nextMask ^= 1 << (ord[cnt % 5] || 0);
    VOICE_NAMES.forEach((_, i) => { params[P.SynthMkgee + i] = ((nextMask || 1) >> i) & 1; });

    /** @type {ReadonlyArray<readonly [number, number, number, number, number]>} */ ([
      [P.SynthMix, 1.0, 0.90, 1.00, 1], [P.SynthWarp, 0.78, 0.18, 0.82, 0], [P.SynthWarpRate, 1.0, 0.20, 0.78, 0.35],
      [P.SynthTone, 0.82, 0.36, 0.90, 1], [P.SynthRes, 1.0, 0.10, 0.44, 0.2], [P.SynthShimmer, 0.68, 0.12, 0.74, 0],
      [P.SynthShimmerColor, 1.0, 0.25, 0.85, 0.5], [P.SynthDrive, 0.72, 0.12, 0.66, 0], [P.SynthDriveBias, 1.0, 0.20, 0.72, 0.3],
      [P.SynthDelay, 0.70, 0.14, 0.60, 0], [P.SynthDelayTime, 1.0, 0.20, 0.82, 0.45], [P.SynthSpace, 0.86, 0.22, 0.82, 0],
      [P.SynthReverbTone, 1.0, 0.30, 0.80, 0.5], [P.SynthSplicer, 0.42, 0.62, 0.94, 0], [P.SynthGlide, 0.28, 0.20, 0.58, 0],
    ]).forEach(([id, prob, lo, hi, off]) => { params[id] = [off, rr(lo, hi)][Number(Math.random() < prob)] ?? off; });
    const qr = Math.random();
    params[P.PitchQuantize] = Number(qr >= 0.46) + Number(qr >= 0.86);
    params[P.SynthSplicerMode] = Math.floor(Math.random() * 5);
    params[P.SynthSwell] = Number(pv(P.SynthSplicer) === 0 && Math.random() < 0.36) * rr(0.24, 0.68);
    if (pv(P.SynthWarp) === 0 && pv(P.SynthSpace) === 0) { params[P.SynthWarp] = rr(0.32, 0.64); params[P.SynthSpace] = rr(0.38, 0.68); }
    const pool = [[0, 0, 1, 2, 3, 4, 5, 6, 7], [0, 9, 10, 3, 7, 5]][Number(isVocal())] || [0];
    const hm = pool[Math.floor(Math.random() * pool.length)] || 0;
    params[P.HarmMode] = hm; params[P.HarmIntervals] = HARM_MASKS[hm] || 0; params[P.HarmSnap] = 1; params[P.HarmMix] = rr(0.52, 0.84);
    patchSel = { kind: 'random', dirty: false };
    syncAllWorkletParams(); renderAllControls(); scheduleSave();
  }

  /** @type {{ symbol: string; label: string } | null} */ let heldChord = null;
  /** @type {{ root: number; scale: number } | null} */ let detectedKey = null;
  let heldChordUntil = 0, keySyncFlashUntil = 0, recActive = false, recStartMs = 0, recNoteCount = 0;
  /** @type {number | null} */ let recStartAudioSec = null;
  /** @type {Array<{ tMs: number; type: number; ch: number; a: number; b: number }>} */ let recEvents = [];
  const recOpen = new Set();

  function renderRecUi() {
    el('btnRecMidi').classList.toggle('recording', recActive);
    el('recLbl').textContent = ['rec', `rec ${recNoteCount}`][Number(recActive)] || 'rec';
    const ex = btnEl('btnExportMidi'), has = recNoteCount > 0;
    ex.disabled = !has; ex.style.display = ['none', 'inline-flex'][Number(has)] || 'none';
    ex.classList.toggle('export-ready', has); ex.textContent = ['.mid', `.mid (${recNoteCount})`][Number(has)] || '.mid';
  }

  /** @param {number} count @param {Int32Array} evs @param {number} stride @param {number} audioSec */
  function recordMidi(count, evs, stride, audioSec) {
    if (!recActive || count <= 0) return;
    if (recStartAudioSec === null) recStartAudioSec = audioSec;
    const baseMs = (audioSec - recStartAudioSec) * 1000;
    for (let i = 0; i < count; ++i) {
      const o = i * stride, type = evs[o] || 0, ch = clamp((evs[o + 1] || 1) - 1, 0, 15);
      const a = evs[o + 2] || 0, b = evs[o + 3] || 0, tMs = Math.max(0, baseMs + (evs[o + 4] || 0) * 0.001);
      if (type === 0 && b > 0) { recEvents.push({ tMs, type: 0, ch, a: a & 0x7f, b: b & 0x7f }); recOpen.add(`${ch}:${a & 0x7f}`); recNoteCount++; }
      else if (type <= 1) { recEvents.push({ tMs, type: 1, ch, a: a & 0x7f, b: 0 }); recOpen.delete(`${ch}:${a & 0x7f}`); }
      else recEvents.push({ tMs, type, ch, a: a & 0x3fff, b: b & 0x7f });
    }
    renderRecUi();
  }

  function exportMidi() {
    if (recActive) {
      let endMs = Math.max(0, performance.now() - recStartMs);
      if (recStartAudioSec !== null && audioCtx) endMs = Math.max(0, (audioCtx.currentTime - recStartAudioSec) * 1000);
      recOpen.forEach((k) => { const [c, n] = String(k).split(':'); recEvents.push({ tMs: endMs, type: 1, ch: Number(c), a: Number(n), b: 0 }); });
      recOpen.clear(); recActive = false; renderRecUi();
    }
    if (!recEvents.length) return;
    /** @type {number[]} */ const trk = [0x00, 0xff, 0x03, 9, 70, 101, 108, 116, 32, 84, 97, 107, 101, 0x00, 0xff, 0x51, 0x03, 0x07, 0xa1, 0x20];
    if (Math.round(pv(P.BendMode)) === 2) [1, 2, 3, 4, 5, 6, 7].forEach((ch) => trk.push(0, 0xb0 | ch, 101, 0, 0, 0xb0 | ch, 100, 0, 0, 0xb0 | ch, 6, 48, 0, 0xb0 | ch, 38, 0));
    const t0 = recEvents[0]?.tMs || 0;
    let prev = 0;
    recEvents.map((ev, idx) => ({ tick: Math.max(0, Math.round((ev.tMs - t0) * 0.96)), idx, ev }))
      .sort((x, y) => (x.tick - y.tick) || (x.idx - y.idx))
      .forEach(({ tick, ev: { type, ch, a, b } }) => {
        let dt = Math.max(0, tick - prev) >>> 0; prev = tick;
        const stk = [dt & 0x7f];
        while ((dt >>>= 7) > 0) stk.push((dt & 0x7f) | 0x80);
        stk.reverse().forEach((v) => trk.push(v));
        const bytes = midiBytes(type, ch, a, b);
        if (bytes) trk.push(...bytes);
      });
    trk.push(0x00, 0xff, 0x2f, 0x00);
    const L = trk.length, bytes = new Uint8Array([0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 1, 0xe0, 0x4d, 0x54, 0x72, 0x6b, (L >>> 24) & 255, (L >>> 16) & 255, (L >>> 8) & 255, L & 255, ...trk]);
    const url = URL.createObjectURL(new Blob([bytes], { type: 'audio/midi' }));
    const link = Object.assign(document.createElement('a'), { href: url, download: `felt-take-${Date.now()}.mid` });
    document.body.appendChild(link); link.click(); document.body.removeChild(link);
    setTimeout(() => URL.revokeObjectURL(url), 2500);
  }

  /** @param {'off' | 'on' | 'loading' | 'error'} st @param {string} msg */
  const setStatus = (st, msg) => { el('dot').className = 'mic-dot' + (['', ` ${st}`][Number(st !== 'off')] || ''); el('status').textContent = msg; };
  /** @param {string} msg */
  function flashStatus(msg) {
    const prev = el('status').textContent || 'ready';
    el('status').textContent = msg;
    setTimeout(() => { if (el('status').textContent === msg) el('status').textContent = prev; }, 2200);
  }

  async function requestWake() {
    if (!('wakeLock' in navigator) || wakeLock) return;
    try {
      wakeLock = await navigator.wakeLock.request('screen');
      el('wakePill').classList.add('on');
      wakeLock.addEventListener('release', () => { wakeLock = null; el('wakePill').classList.remove('on'); });
    } catch (e) { ignoreErr(e); wakeLock = null; }
  }

  function stopSource() {
    switch (source.kind) {
      case 'idle': return;
      case 'mic':
        source.node.disconnect(); source.stream.getTracks().forEach((t) => t.stop());
        el('btnStart').classList.remove('live'); el('startLbl').textContent = 'Start';
        break;
      case 'sample':
        try { source.node.stop(); } catch (e) { ignoreErr(e); }
        source.node.disconnect(); el('btnDemo').classList.remove('active'); el('btnDemo').textContent = 'Sample';
        break;
      default: assertNever(source);
    }
    source = { kind: 'idle' };
    if (wakeLock) { void wakeLock.release(); wakeLock = null; el('wakePill').classList.remove('on'); }
  }

  async function ensureEngine() {
    const Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) throw new Error('Web Audio API unsupported.');
    if (!audioCtx) audioCtx = new Ctor({ latencyHint: 'interactive' });
    if (audioCtx.state !== 'running') void audioCtx.resume();
    if (worklet) return;
    setStatus('loading', 'loading wasm engine...');
    if (!wasmBuf || !weightsBuf) {
      const [w, m] = await Promise.all([fetch('wasm/fretmidi_wasm.wasm?v=27.0'), fetch('wasm/fretmidi_browser.fmw?v=19.0')]);
      if (!w.ok || !m.ok) throw new Error('Engine files failed to load.');
      [wasmBuf, weightsBuf] = await Promise.all([w.arrayBuffer(), m.arrayBuffer()]);
    }
    if (!workletLoaded) { await audioCtx.audioWorklet.addModule('wasm/fretmidi-worklet.js?v=27.0'); workletLoaded = true; }
    const node = new AudioWorkletNode(audioCtx, 'fretmidi-processor', { numberOfInputs: 1, numberOfOutputs: 1, outputChannelCount: [2] });
    const analyser = audioCtx.createAnalyser();
    analyser.fftSize = 1024;
    node.connect(audioCtx.destination); node.connect(analyser);
    const wb = wasmBuf.slice(0), mb = weightsBuf.slice(0);
    await new Promise((resolve, reject) => {
      node.port.onmessage = (/** @type {MessageEvent<WorkletOutboundMsg>} */ e) => {
        if (e.data.type === 'ready') { node.port.onmessage = onWorkletMessage; resolve(undefined); }
        else if (e.data.type === 'error') reject(new Error(e.data.message));
      };
      /** @type {WorkletInboundMsg} */ const initMsg = { type: 'init', wasmBytes: wb, weightsBytes: mb };
      node.port.postMessage(initMsg, [wb, mb]);
    });
    worklet = node; synthAnalyser = analyser;
    if (audioCtx.state !== 'running') await audioCtx.resume();
    syncAllWorkletParams();
    btnEl('btnPanic').disabled = false;
  }

  const keyPulse = new Float32Array(128), keyOwner = new Uint8Array(128);
  let rawMeterDb = -80, smoothMeterDb = -80, smoothMeterPct = 0, peakPct = 0, peakHoldUntil = 0, lastMeterTextMs = 0, lastHudMs = 0;

  /** @param {MessageEvent<WorkletOutboundMsg>} e */
  function onWorkletMessage(e) {
    const d = e.data;
    switch (d.type) {
      case 'ready': return;
      case 'error': setStatus('error', d.message); return;
      case 'telemetry': telem = d.data; updateLiveHud(); return;
      case 'midi': {
        for (let i = 0; i < d.count; ++i) {
          const o = i * d.stride, tp = d.events[o] || 0, ch = clamp((d.events[o + 1] || 1) - 1, 0, 15), a = d.events[o + 2] || 0, b = d.events[o + 3] || 0;
          const msg = midiOut && midiBytes(tp, ch, a, b);
          if (msg && midiOut) midiOut.send(msg);
          if (tp === 0 && a >= 0 && a < 128 && b > 0) keyPulse[a] = Math.max(keyPulse[a] || 0, Math.min(1, 0.35 + (b / 127) * 0.65));
        }
        recordMidi(d.count, d.events, d.stride, d.audioTimeSec);
        return;
      }
      default: assertNever(d);
    }
  }

  function updateLiveHud(force = false) {
    const rms = tv(0), now = performance.now();
    rawMeterDb = Math.max(-80, 20 * Math.log10(Math.max(1e-4, rms)));
    if (!force && now - lastHudMs < 33) return;
    lastHudMs = now;
    el('autoGainPill').textContent = `auto-level ${(tv(1) || 1).toFixed(1)}x \u00B7 add to home screen on ios/android`;

    /** @type {number[]} */ const activeMidi = [];
    /** @type {string[]} */ const tags = [];
    let firstBendCts = 0;
    DEFAULT_OPEN.forEach((_, k) => {
      if (tv(4 + k) > 0.5) {
        const m = Math.round(tv(10 + k));
        if (!activeMidi.length) firstBendCts = Math.round(tv(22 + k) * 100);
        activeMidi.push(m); tags.push(`<span class="note-tag">${noteName(m)}</span>`);
      }
    });
    const hc = Math.min(4, clamp(Math.round(tv(42)), 0, 12));
    for (let i = 0; i < hc; ++i) {
      const hm = Math.round(tv(43 + i));
      if (hm >= 0 && hm <= 127) tags.push(`<span class="note-tag harm">\u2726${noteName(hm)}</span>`);
    }
    el('notes').innerHTML = tags.join('');

    let cppChord = '';
    for (let c = 63; c < 79 && tv(c) > 0; ++c) cppChord += String.fromCharCode(tv(c) | 0);
    let chord = null;
    if (stageView !== 'tuner') {
      if (cppChord) chord = { symbol: cppChord, label: ['chord', 'inv'][Number(cppChord.includes('/'))] || 'chord' };
      else if (isVocal() && activeMidi.length === 1) chord = { symbol: noteName(activeMidi[0] || 60), label: `${['', '+'][Number(firstBendCts >= 0)] || ''}${firstBendCts} ct` };
    }
    if (chord) {
      heldChord = chord; heldChordUntil = now + 680;
      el('chordHeroName').textContent = chord.symbol; el('chordHeroSub').textContent = chord.label;
      el('chordHero').classList.add('show'); el('chordHero').classList.remove('fading');
    } else if (heldChord && now >= heldChordUntil) {
      heldChord = null; el('chordHero').classList.remove('show', 'fading');
    }

    if (tv(60) > 0.5) {
      detectedKey = { root: tv(61) | 0, scale: Number(tv(62) > 0.5) };
      const ksBtn = btnEl('btnKeySync'), synced = Number(now < keySyncFlashUntil);
      ksBtn.style.display = ''; ksBtn.disabled = false;
      ksBtn.className = `tiny-act ${['key-ready', 'key-synced'][synced] || 'key-ready'}`;
      ksBtn.textContent = `${NOTES_12[detectedKey.root] || 'E'} ${['maj', 'min'][detectedKey.scale] || 'maj'}${[' \u00B7 sync', ' \u2713'][synced] || ''}`;
    }

    const erle = Math.max(0, tv(40)), safe = isSafe(), locked = tv(41) > 0.5 && erle >= 1.5;
    el('erleFill').style.width = `${(Number(safe) * Math.min(100, (erle / 55) * 100)).toFixed(1)}%`;
    el('erleVal').textContent = (safe && (['AEC v3 armed', `ERLE -${erle.toFixed(1)} dB`][Number(locked)] || 'AEC v3 armed')) || 'ERLE \u2014 dB';
    el('safeHeroLbl').textContent = ['safe', `safe -${Math.round(erle)}dB`][Number(safe && locked)] || 'safe';
    el('ovVoices').textContent = `${Math.round(tv(55))}/24`;
  }

  /** @param {'mic' | 'sample'} kind */
  async function toggleAudioSource(kind) {
    if (audioBusy) return;
    if (source.kind === kind) { stopSource(); postWorklet({ type: 'panic' }); setStatus('off', 'stopped'); return; }
    audioBusy = true;
    try {
      stopSource();
      await ensureEngine();
      if (!audioCtx) return;
      if (kind === 'mic') {
        setStatus('loading', 'opening audio input...');
        const devId = selEl('inputSelect').value;
        /** @type {MediaTrackConstraints} */ const audioReq = { echoCancellation: osEchoAssist, noiseSuppression: false, autoGainControl: false, channelCount: { ideal: 2 }, latency: { ideal: 0.005 } };
        if (devId) audioReq.deviceId = { exact: devId };
        const stream = await navigator.mediaDevices.getUserMedia({ audio: audioReq });
        if (audioCtx.state !== 'running') await audioCtx.resume();
        await refreshInputs();
        const node = audioCtx.createMediaStreamSource(stream);
        if (worklet) node.connect(worklet);
        source = { kind: 'mic', stream, node };
        el('btnStart').classList.add('live'); el('startLbl').textContent = 'Stop';
        setStatus('on', `${stream.getAudioTracks()[0]?.label || 'audio input'} \u00B7 ${(audioCtx.sampleRate / 1000).toFixed(1).replace(/\.0$/, '')} kHz`);
      } else {
        setStatus('loading', 'loading sample guitar...');
        const res = await fetch('demos/chord6_guitar.m4a');
        if (!res.ok) throw new Error('Sample guitar clip failed to load.');
        const node = audioCtx.createBufferSource();
        node.buffer = await audioCtx.decodeAudioData(await res.arrayBuffer());
        node.loop = true;
        if (worklet) node.connect(worklet);
        node.start();
        source = { kind: 'sample', node };
        el('btnDemo').classList.add('active'); el('btnDemo').textContent = 'Stop';
        setStatus('on', 'sample guitar live');
      }
      void requestWake();
    } catch (err) {
      stopSource();
      setStatus('error', (err instanceof Error && err.message) || 'audio start failed');
    } finally { audioBusy = false; }
  }

  async function refreshInputs() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devs = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === 'audioinput');
      const s1 = selEl('inputSelect'), s2 = selEl('inputSelectFull'), prev = s1.value || s2.value;
      s1.innerHTML = '<option value="">default mic</option>'; s2.innerHTML = '<option value="">Default Microphone / Input</option>';
      devs.forEach((d, i) => { const l = d.label || `Audio Input ${i + 1}`; s1.add(new Option(l, d.deviceId)); s2.add(new Option(l, d.deviceId)); });
      if (prev && Array.from(s1.options).some((o) => o.value === prev)) s1.value = s2.value = prev;
      syncSelectLabels();
    } catch (e) { ignoreErr(e); }
  }

  async function initMidi() {
    if (!navigator.requestMIDIAccess) return;
    try {
      midiAccess = await navigator.requestMIDIAccess();
      const refresh = () => {
        if (!midiAccess) return;
        const ms = selEl('midiSelect'), prev = ms.value;
        ms.innerHTML = '<option value="">Browser Synth Only</option>';
        Array.from(midiAccess.outputs.values()).forEach((out) => ms.add(new Option(out.name || 'MIDI Out', out.id)));
        if (prev) ms.value = prev;
        midiOut = midiAccess.outputs.get(ms.value) || null;
        syncSelectLabels();
      };
      refresh(); midiAccess.onstatechange = refresh;
    } catch (e) { ignoreErr(e); midiAccess = null; }
  }

  const HIST_LEN = 220;
  const pitchHist = Array.from({ length: HIST_LEN }, () => ({ voices: Array.from({ length: 6 }, () => ({ active: false, pitch: 0, vel: 0 })), harm: /** @type {number[]} */ ([]) }));
  let histHead = 0, pitchW = 450, pitchH = 108, voiceW = 208, voiceH = 54, pianoW = 636, pianoH = 42, fbW = 636, fbH = 86;

  const clearPitchHistory = () => pitchHist.forEach((f) => { f.voices.forEach((v) => { v.active = false; }); f.harm.length = 0; });

  function pushHistSample() {
    histHead = (histHead + 1) % HIST_LEN;
    const f = pitchHist[histHead];
    if (!f) return;
    f.voices.forEach((v, k) => { v.active = tv(4 + k) > 0.5; v.pitch = tv(10 + k) + tv(22 + k); v.vel = clamp(tv(28 + k) || 0.7, 0.2, 1.0); });
    const hc = clamp(Math.round(tv(42)), 0, 12);
    f.harm.length = 0;
    for (let i = 0; i < hc; ++i) if (tv(43 + i) >= 24 && tv(43 + i) <= 115) f.harm.push(tv(43 + i));
  }

  /** @param {HTMLCanvasElement} c @param {CanvasRenderingContext2D} cx */
  function fitCanvas(c, cx) {
    const r = c.parentElement?.getBoundingClientRect();
    if (!r || r.width <= 10 || r.height <= 10) return null;
    const dpr = Math.min(window.devicePixelRatio || 1, 3), bw = Math.round(r.width * dpr), bh = Math.round(r.height * dpr);
    if (c.width !== bw || c.height !== bh) { c.width = bw; c.height = bh; }
    cx.setTransform(bw / r.width, 0, 0, bh / r.height, 0, 0);
    return r;
  }

  function resizeCanvases() {
    const p = fitCanvas(pitchCanvas, pitchCtx), v = fitCanvas(voiceCanvas, voiceCtx), k = fitCanvas(pianoCanvas, pianoCtx), f = fitCanvas(fbCanvas, fbCtx);
    if (p) { pitchW = p.width; pitchH = p.height; }
    if (v) { voiceW = v.width; voiceH = v.height; }
    if (k) { pianoW = k.width; pianoH = k.height; }
    if (f) { fbW = f.width; fbH = f.height; }
  }
  window.addEventListener('resize', resizeCanvases);
  if (typeof ResizeObserver !== 'undefined') {
    const ro = new ResizeObserver(resizeCanvases);
    [pitchCanvas, voiceCanvas, pianoCanvas, fbCanvas].forEach((c) => { if (c.parentElement) ro.observe(c.parentElement); });
  }

  function drawHeroPitch() {
    const W = pitchW, H = pitchH, voc = isVocal();
    pitchCtx.clearRect(0, 0, W, H);
    if (stageView === 'tuner') {
      const det = tv(56) > 0.5, freq = tv(57), midi = Math.round(tv(58) || 69), cents = clamp(tv(59), -50, 50);
      const ok = det && Math.abs(cents) <= 3.0, stIdx = Number(det) * (1 + Number(ok));
      const col = [palette.muted, palette.persimmon, palette.pine][stIdx] || palette.muted, cx = W * 0.5;
      pitchCtx.font = '600 9.5px "Space Grotesk", sans-serif';
      pitchCtx.textAlign = 'right'; pitchCtx.textBaseline = 'top'; pitchCtx.fillStyle = palette.persimmon; pitchCtx.fillText('MIDI MUTED', W - 14, 10);
      pitchCtx.textAlign = 'center'; pitchCtx.textBaseline = 'middle';
      pitchCtx.font = '600 30px "Space Grotesk", sans-serif';
      pitchCtx.fillStyle = [hexAlpha(palette.muted, 0.45), palette.ink, palette.pine][stIdx] || palette.ink;
      pitchCtx.fillText((det && noteName(midi)) || '--', cx, H * 0.29);
      pitchCtx.font = '500 10.5px "Space Grotesk", sans-serif';
      pitchCtx.fillStyle = [hexAlpha(palette.muted, 0.78), col][Number(det)] || col;
      const ctTxt = (ok && 'IN TUNE') || `${['', '+'][Number(cents >= 0)] || ''}${cents.toFixed(1)} CT`;
      pitchCtx.fillText((det && `${freq.toFixed(1)} HZ  ${ctTxt}`) || ['pluck any open string...', 'sing a steady note...'][Number(voc)] || '', cx, H * 0.48);

      const sx0 = 28, sx1 = W - 28, sw = Math.max(60, sx1 - sx0), smid = (sx0 + sx1) * 0.5, sy = H * 0.64, sweet = (3.5 / 50) * (sw * 0.5);
      pitchCtx.fillStyle = hexAlpha(palette.pine, 0.11 + 0.13 * Number(ok)); pitchCtx.fillRect(smid - sweet, sy - 6, sweet * 2, 12);
      pitchCtx.strokeStyle = palette.border; pitchCtx.lineWidth = 1; pitchCtx.beginPath(); pitchCtx.moveTo(sx0, sy); pitchCtx.lineTo(sx1, sy); pitchCtx.stroke();
      [-50, -25, -10, 0, 10, 25, 50].forEach((tvTick) => {
        const z = Number(tvTick === 0), tx = smid + (tvTick / 50) * (sw * 0.5), hh = 3.5 + 2.5 * z;
        pitchCtx.strokeStyle = [palette.border, palette.pine][z] || palette.border; pitchCtx.lineWidth = 0.9 + 0.6 * z;
        pitchCtx.beginPath(); pitchCtx.moveTo(tx, sy - hh); pitchCtx.lineTo(tx, sy + hh); pitchCtx.stroke();
      });
      if (det) {
        const nx = smid + (cents / 50) * (sw * 0.5);
        pitchCtx.fillStyle = col; pitchCtx.beginPath(); pitchCtx.moveTo(nx, sy - 7.5); pitchCtx.lineTo(nx + 4.5, sy); pitchCtx.lineTo(nx, sy + 7.5); pitchCtx.lineTo(nx - 4.5, sy); pitchCtx.closePath(); pitchCtx.fill();
      }
      const items = [openStrings.map(noteName), VOC_OCTS][Number(voc)] || VOC_OCTS;
      let actIdx = [-1, clamp(Math.floor((midi - 36) / 12), 0, 4)][Number(det && voc)] ?? -1, best = 3;
      if (det && !voc) openStrings.forEach((sm, idx) => { const d = Math.abs(midi - sm); if (d < best) { best = d; actIdx = idx; } });
      const cw = Math.min(46, Math.floor((W - 44) / items.length)), rx = Math.round(cx - (items.length * cw + (items.length - 1) * 4) * 0.5), ry = Math.round(H - 25);
      pitchCtx.font = '600 9.5px "Space Grotesk", sans-serif';
      const actBg = [palette.ink, palette.pine][Number(ok)] || palette.ink;
      items.forEach((lbl, idx) => {
        const x = rx + idx * (cw + 4), isT = Number(idx === actIdx), bg = [palette.bay, actBg][isT] || palette.bay;
        pitchCtx.fillStyle = bg; pitchCtx.fillRect(x, ry, cw, 18);
        pitchCtx.strokeStyle = [palette.border, bg][isT] || palette.border; pitchCtx.strokeRect(x + 0.5, ry + 0.5, cw - 1, 17);
        pitchCtx.fillStyle = [palette.muted, palette.surface][isT] || palette.muted; pitchCtx.fillText(lbl, x + cw * 0.5, ry + 9.5);
      });
      return;
    }

    const padL = 29, plotW = Math.max(40, W - 42), nowX = padL + plotW, ivs = 5 - Number(voc), minT = 29, maxB = Math.max(minT + ivs * 8, H - 9);
    const step = Math.max(8, Math.floor((maxB - minT) / ivs)), spanTot = step * ivs, topY = Math.round(minT + ((maxB - minT) - spanTot) * 0.5) + 0.5, botY = topY + spanTot;
    const monoAsc = openStrings.every((v, i) => i === 0 || v > (openStrings[i - 1] || 0));
    const lo = [Math.min(...openStrings), 36][Number(voc)] ?? 36, hi = [Math.max(...openStrings), 84][Number(voc)] ?? 84;
    const pitchToY = (/** @type {number} */ m) => {
      if (voc || !monoAsc) return clamp(botY - ((m - lo) / Math.max(12, hi - lo)) * spanTot, 8, H - 3);
      if (m <= lo) return Math.min(H - 3, botY + (lo - m) * (step / 5));
      if (m >= hi) return topY - clamp((m - hi) / 24, 0, 1) * Math.max(4, topY - 24);
      for (let s = 0; s < 5; ++s) {
        const a = openStrings[s] || 40, b = openStrings[s + 1] || 45;
        if (m <= b) return (botY - s * step) - ((m - a) / Math.max(1, b - a)) * step;
      }
      return topY;
    };

    if (!voc) el('stageStringNotes').querySelectorAll('.str-axis-btn').forEach((n) => {
      const btn = /** @type {HTMLElement} */ (n);
      btn.style.top = `${botY - (Number(btn.getAttribute('data-s')) | 0) * step}px`;
    });
    pitchCtx.font = '500 9.5px "Space Grotesk", sans-serif'; pitchCtx.textAlign = 'right'; pitchCtx.textBaseline = 'middle';
    for (let s = 0; s <= ivs; ++s) {
      const y = botY - s * step;
      pitchCtx.strokeStyle = palette.hair; pitchCtx.lineWidth = 0.85; pitchCtx.beginPath(); pitchCtx.moveTo(padL, y); pitchCtx.lineTo(nowX, y); pitchCtx.stroke();
      if (voc) { pitchCtx.fillStyle = palette.muted; pitchCtx.fillText(VOC_OCTS[s] || '', padL - 7, y); }
    }
    pitchCtx.strokeStyle = hexAlpha(palette.ink, 0.16); pitchCtx.lineWidth = 1; pitchCtx.beginPath(); pitchCtx.moveTo(nowX + 0.5, topY); pitchCtx.lineTo(nowX + 0.5, botY); pitchCtx.stroke();

    const dx = plotW / (HIST_LEN - 1);
    for (let age = HIST_LEN - 1; age > 0; --age) {
      const f0 = pitchHist[(histHead - age + HIST_LEN) % HIST_LEN], f1 = pitchHist[(histHead - age + 1 + HIST_LEN) % HIST_LEN];
      if (!f0 || !f1) continue;
      const x0 = nowX - age * dx, x1 = nowX - (age - 1) * dx, fade = clamp(1 - age / HIST_LEN, 0.08, 1);
      f1.harm.forEach((hm) => {
        if (!f0.harm.includes(hm)) return;
        const hy = pitchToY(hm);
        pitchCtx.strokeStyle = hexAlpha(palette.pine, 0.65 * fade); pitchCtx.lineWidth = 2.2;
        pitchCtx.beginPath(); pitchCtx.moveTo(x0, hy); pitchCtx.lineTo(x1, hy); pitchCtx.stroke();
      });
      f1.voices.forEach((v1, k) => {
        const v0 = f0.voices[k];
        if (!v0?.active || !v1.active || Math.abs(v1.pitch - v0.pitch) > 3.2) return;
        pitchCtx.strokeStyle = hexAlpha(palette.ink, 0.90 * fade); pitchCtx.lineWidth = 1.9 + v1.vel * 1.6; pitchCtx.lineCap = 'round';
        pitchCtx.beginPath(); pitchCtx.moveTo(x0, pitchToY(v0.pitch)); pitchCtx.lineTo(x1, pitchToY(v1.pitch)); pitchCtx.stroke();
      });
    }
    const cur = pitchHist[histHead];
    if (!cur) return;
    cur.harm.forEach((hm) => { pitchCtx.fillStyle = palette.pine; pitchCtx.beginPath(); pitchCtx.arc(nowX, pitchToY(hm), 2.8, 0, Math.PI * 2); pitchCtx.fill(); });
    cur.voices.forEach((v) => {
      if (!v.active) return;
      const y = pitchToY(v.pitch);
      pitchCtx.fillStyle = palette.persimmon; pitchCtx.beginPath(); pitchCtx.arc(nowX, y, 3.6 + v.vel, 0, Math.PI * 2); pitchCtx.fill();
      pitchCtx.fillStyle = palette.surface; pitchCtx.beginPath(); pitchCtx.arc(nowX, y, 1.3, 0, Math.PI * 2); pitchCtx.fill();
    });
  }

  function drawWave() {
    const W = voiceW, H = voiceH;
    if (W < 20 || H < 20) return;
    voiceCtx.clearRect(0, 0, W, H);
    const midY = Math.round(13 + (H - 13) * 0.5) + 0.5, padX = 10, plotW = W - 20, half = Math.max(9, (H - 13) * 0.40);
    let peak = 0;
    if (synthAnalyser && source.kind !== 'idle') {
      synthAnalyser.getFloatTimeDomainData(synthWaveBuf);
      peak = synthWaveBuf.reduce((mx, s) => Math.max(mx, Math.abs(s)), 0);
    }
    if (source.kind === 'idle' || peak < 0.002) {
      smoothSynthWave.fill(0);
      voiceCtx.strokeStyle = hexAlpha(palette.ink, 0.28); voiceCtx.lineWidth = 1.15;
      voiceCtx.beginPath(); voiceCtx.moveTo(padX, midY); voiceCtx.lineTo(padX + plotW, midY); voiceCtx.stroke();
      return;
    }
    let start = 0;
    for (let i = 1; i < synthWaveBuf.length - smoothSynthWave.length - 2; ++i) if ((synthWaveBuf[i - 1] || 0) <= 0 && (synthWaveBuf[i] || 0) > 0) { start = i; break; }
    const scale = Math.min(half, (half * 0.90) / Math.max(0.08, Math.min(0.95, peak)));
    voiceCtx.beginPath();
    const s0 = smoothSynthWave[0] = (smoothSynthWave[0] || 0) * 0.55 + (synthWaveBuf[start] || 0) * 0.45;
    voiceCtx.moveTo(padX, midY - s0 * scale * 0.18);
    for (let i = 1; i < smoothSynthWave.length; ++i) {
      const s = smoothSynthWave[i] = (smoothSynthWave[i] || 0) * 0.55 + (synthWaveBuf[start + i] || 0) * 0.45, t = i / (smoothSynthWave.length - 1);
      voiceCtx.lineTo(padX + t * plotW, midY - s * scale * (0.18 + 0.82 * Math.sin(t * Math.PI)));
    }
    voiceCtx.strokeStyle = palette.pine; voiceCtx.lineWidth = 1.65; voiceCtx.stroke();
  }

  const BLACK_MASK = 0b010101001010;
  /** @type {Array<{ midi: number; idx: number; isC: boolean }>} */ const WHITE_KEYS = [];
  /** @type {Array<{ midi: number; afterWhite: number }>} */ const BLACK_KEYS = [];
  for (let m = 36, w = 0; m <= 88; ++m) {
    if ((BLACK_MASK >> (m % 12)) & 1) BLACK_KEYS.push({ midi: m, afterWhite: w - 1 });
    else WHITE_KEYS.push({ midi: m, idx: w++, isC: m % 12 === 0 });
  }

  /** @param {number} dtMs */
  function drawPiano(dtMs) {
    if (!el('pianoDrawer').classList.contains('open')) return;
    const W = pianoW, H = pianoH, decay = Math.pow(0.88, dtMs / 16.666), activeSet = new Set();
    DEFAULT_OPEN.forEach((_, k) => {
      const m = Math.round(tv(10 + k));
      if (tv(4 + k) > 0.5 && m >= 36 && m <= 88) { activeSet.add(m); keyPulse[m] = Math.max(keyPulse[m] || 0, clamp(tv(28 + k) || 0.72, 0.25, 1)); keyOwner[m] = 1; }
    });
    const hc = clamp(Math.round(tv(42)), 0, 12);
    for (let i = 0; i < hc; ++i) {
      const hm = Math.round(tv(43 + i));
      if (hm >= 36 && hm <= 88) { if (!activeSet.has(hm)) keyOwner[hm] = 2; activeSet.add(hm); keyPulse[hm] = Math.max(keyPulse[hm] || 0, 0.55); }
    }
    for (let m = 36; m <= 88; ++m) if (!activeSet.has(m)) keyPulse[m] = (keyPulse[m] || 0) * decay;
    pianoCtx.clearRect(0, 0, W, H);
    const ww = W / WHITE_KEYS.length, bw = ww * 0.6, bh = H * 0.6;
    const whiteBg = [palette.surface, palette.bay][Number(palette.dark)] || palette.surface, blackBg = [palette.ink, '#0B0B0A'][Number(palette.dark)] || palette.ink;
    WHITE_KEYS.forEach((k) => {
      const x = k.idx * ww, p = keyPulse[k.midi] || 0, isHarm = Number(keyOwner[k.midi] === 2);
      pianoCtx.fillStyle = whiteBg; pianoCtx.fillRect(x, 0, ww, H);
      if (p > 0.01) {
        const h = Math.max(4, p * H);
        pianoCtx.fillStyle = hexAlpha([palette.ink, palette.pine][isHarm] || palette.ink, 0.2 + 0.6 * p);
        pianoCtx.fillRect(x + 0.5, H - h, Math.max(1, ww - 1), h);
      }
      pianoCtx.strokeStyle = palette.hair; pianoCtx.strokeRect(Math.round(x) + 0.5, 0, 0, H);
      if (k.isC && ww >= 12) {
        pianoCtx.fillStyle = [palette.muted, palette.persimmon][Number(p > 0.1)] || palette.muted;
        pianoCtx.font = '600 9px "Space Grotesk", sans-serif'; pianoCtx.textAlign = 'center'; pianoCtx.textBaseline = 'bottom';
        pianoCtx.fillText(`C${Math.floor(k.midi / 12) - 1}`, x + ww * 0.5, H - 3);
      }
    });
    BLACK_KEYS.forEach((k) => {
      const x = (k.afterWhite + 1) * ww - bw * 0.5, p = keyPulse[k.midi] || 0;
      pianoCtx.fillStyle = blackBg; pianoCtx.fillRect(x, 0, bw, bh);
      if (p > 0.01) {
        const h = Math.max(3, p * bh);
        pianoCtx.fillStyle = [palette.persimmon, palette.pine][Number(keyOwner[k.midi] === 2)] || palette.persimmon;
        pianoCtx.fillRect(x + 1, bh - h, Math.max(1, bw - 2), h);
      }
    });
  }

  const FRET_MARK_MASK = (1 << 3) | (1 << 5) | (1 << 7) | (1 << 9) | (1 << 12) | (1 << 15) | (1 << 17) | (1 << 19);
  function drawFretboard() {
    if (!el('fbSection').classList.contains('open')) return;
    const W = fbW, H = fbH, padL = 12, padT = 12, iw = Math.max(60, W - 24), ih = Math.max(40, H - 28), nF = 19;
    fbCtx.clearRect(0, 0, W, H);
    for (let f = 0; f <= nF; ++f) {
      const x = Math.round(padL + (f / nF) * iw) + 0.5, z = Number(f === 0);
      fbCtx.strokeStyle = [palette.hair, palette.ink][z] || palette.hair; fbCtx.lineWidth = 1 + 1.2 * z;
      fbCtx.beginPath(); fbCtx.moveTo(x, padT); fbCtx.lineTo(x, padT + ih); fbCtx.stroke();
      if ((FRET_MARK_MASK >> f) & 1) {
        fbCtx.fillStyle = palette.muted; fbCtx.font = '500 9px "Space Grotesk", sans-serif'; fbCtx.textAlign = 'center';
        fbCtx.fillText(String(f), padL + ((f - 0.5) / nF) * iw, H - 3);
      }
    }
    DEFAULT_OPEN.forEach((_, s) => {
      const y = padT + ((5 - s) / 5) * ih;
      fbCtx.strokeStyle = hexAlpha(palette.ink, 0.20 + (5 - s) * 0.05); fbCtx.lineWidth = 0.75 + (5 - s) * 0.18;
      fbCtx.beginPath(); fbCtx.moveTo(padL, y); fbCtx.lineTo(padL + iw, y); fbCtx.stroke();
    });
    DEFAULT_OPEN.forEach((_, k) => {
      if (tv(4 + k) <= 0.5) return;
      const m = Math.round(tv(10 + k));
      let s = Math.round(tv(16 + k)), best = 99;
      if (s < 0 || s > 5) { s = 0; openStrings.forEach((om, c) => { const f = m - om; if (f >= 0 && f <= nF && f < best) { best = f; s = c; } }); }
      const fret = clamp(m - (openStrings[s] || 40), 0, nF), x = padL + Number(fret > 0) * ((fret - 0.5) / nF) * iw;
      const y = padT + ((5 - s) / 5) * ih - clamp(tv(22 + k) * 3.5, -8, 8);
      fbCtx.fillStyle = palette.ink; fbCtx.strokeStyle = palette.persimmon; fbCtx.lineWidth = 1.4;
      fbCtx.beginPath(); fbCtx.arc(x, y, 8, 0, Math.PI * 2); fbCtx.fill(); fbCtx.stroke();
      fbCtx.fillStyle = palette.surface; fbCtx.font = '600 8.5px "Space Grotesk", sans-serif';
      fbCtx.textAlign = 'center'; fbCtx.textBaseline = 'middle'; fbCtx.fillText(noteName(m), x, y + 0.5);
    });
  }

  let lastTs = 0, sampleAcc = 0;
  /** @param {number} ts */
  function animate(ts) {
    const dt = Math.min(60, (ts - lastTs) || 16.6), now = performance.now();
    lastTs = ts; sampleAcc += dt;
    while (sampleAcc >= 16.666) { pushHistSample(); sampleAcc -= 16.666; }
    if (heldChord && now >= heldChordUntil) { heldChord = null; el('chordHero').classList.remove('show', 'fading'); }
    else if (heldChord && heldChordUntil - now < 320) el('chordHero').classList.add('fading');

    const tgtDb = [-80, rawMeterDb][Number(source.kind !== 'idle')] ?? -80, tgtPct = clamp(((tgtDb + 75) / 75) * 100, 0, 100), fr = Math.max(0.25, dt / 16.666);
    const kM = 1 - Math.pow(0.945 - 0.165 * Number(tgtPct > smoothMeterPct), fr);
    smoothMeterPct += (tgtPct - smoothMeterPct) * kM; smoothMeterDb += (tgtDb - smoothMeterDb) * kM;
    el('meterFill').style.clipPath = `inset(0 ${(100 - smoothMeterPct).toFixed(1)}% 0 0)`;
    if (smoothMeterPct >= peakPct || now > peakHoldUntil) { peakPct = smoothMeterPct; peakHoldUntil = now + 950; }
    else peakPct = Math.max(smoothMeterPct, peakPct - 0.35 * fr);
    el('meterPeak').style.left = `${Math.min(99.2, peakPct).toFixed(1)}%`;
    el('meterPeak').style.opacity = ['0', '0.85'][Number(peakPct > 1.5)] || '0';
    el('vmeter').classList.toggle('hot', smoothMeterDb > -5);
    if (now - lastMeterTextMs >= 165) { lastMeterTextMs = now; el('meterDb').textContent = (smoothMeterDb > -74 && `${Math.round(smoothMeterDb)} dB`) || '--'; }

    drawHeroPitch(); drawWave(); drawPiano(dt); drawFretboard();
    requestAnimationFrame(animate);
  }

  bindRibbon(el('dialGain'), -18, 24, 0.5, 0, () => pv(P.InputGainDb), (v) => { setParam(P.InputGainDb, v); renderAllControls(); scheduleSave(); });
  bindRibbon(el('dialDry'), 0, 100, 1, 0, () => Number(!isSafe()) * pv(P.DryLevel) * 100, (v) => { if (!isSafe()) { setParam(P.DryLevel, v / 100); setParam(P.DryThru, Number(v > 0.8)); renderAllControls(); scheduleSave(); } });
  /** @type {ReadonlyArray<readonly [string, number, number, boolean]>} */ ([['dialMix', P.SynthMix, 100, true], ['dialHarm', P.HarmMix, 72, true], ['dialSens', P.Sensitivity, 50, false]]).forEach(([id, pId, def, edit]) => {
    bindRibbon(el(id), 0, 100, 1, def, () => pv(pId) * 100, (v) => { if (edit) markEdited(); setParam(pId, v / 100); renderAllControls(); scheduleSave(); });
  });
  el('togDry').onclick = () => {
    if (isSafe()) return;
    const on = pv(P.DryLevel) > 0.008;
    if (on) fxSaved[P.DryLevel] = pv(P.DryLevel);
    setParam(P.DryLevel, Number(!on) * Math.max(0.10, fxSaved[P.DryLevel] || 0.45));
    setParam(P.DryThru, Number(!on)); renderAllControls(); scheduleSave();
  };
  FX_ROWS.forEach((row) => {
    bindRibbon(el(row.track), 0, 100, 1, Math.round(row.def * 100), () => pv(row.id) * 100, (v) => { markEdited(); setParam(row.id, v / 100); renderAllControls(); scheduleSave(); });
    el(row.tog).onclick = () => {
      markEdited();
      const cur = pv(row.id), on = Math.abs(row.cut - cur) > row.eps, s = fxSaved[row.id] || row.def;
      if (on) fxSaved[row.id] = cur;
      const restore = [Math.max(0.10, s), Math.min(0.88, s)][row.cut] ?? s;
      setParam(row.id, [restore, row.cut][Number(on)] ?? restore);
      renderAllControls(); scheduleSave();
    };
  });

  bindRibbon(el('meterGateDrag'), -75, 0, 0.5, -58.5, () => pv(P.NoiseGateDb), (v) => { setParam(P.NoiseGateDb, clamp(Math.round(v), -75, -20)); renderAllControls(); scheduleSave(); });
  {
    const bp = el('btnBpmPill');
    let drag = false, moved = false, sx = 0, sv = 132;
    /** @type {number[]} */ let taps = [];
    const setBpm = (/** @type {number} */ v) => { markEdited(); setParam(P.SynthBpm, clamp(Math.round(v), 60, 180)); renderAllControls(); scheduleSave(); };
    bp.addEventListener('pointerdown', (e) => { if (e.button === 0) { drag = true; moved = false; sx = e.clientX; sv = Math.round(pv(P.SynthBpm)); bp.setPointerCapture(e.pointerId); } });
    bp.addEventListener('pointermove', (e) => { if (drag && (moved || Math.abs(e.clientX - sx) >= 4)) { moved = true; taps = []; setBpm(sv + Math.round((e.clientX - sx) / 2.2)); } });
    ['pointerup', 'pointercancel', 'lostpointercapture'].forEach((ev) => bp.addEventListener(ev, () => { drag = false; }));
    bp.addEventListener('click', (e) => {
      if (moved) { moved = false; return; }
      if (e.altKey) { taps = []; setBpm(132); return; }
      const now = performance.now();
      if (now - (taps[taps.length - 1] || 0) > 1800) taps = [];
      taps.push(now); if (taps.length > 5) taps.shift();
      bp.classList.add('tap-flash'); setTimeout(() => bp.classList.remove('tap-flash'), 160);
      if (taps.length >= 2) {
        const avg = ((taps[taps.length - 1] || now) - (taps[0] || now)) / (taps.length - 1);
        if (avg >= 260 && avg <= 1650) setBpm(60000 / avg);
      }
    });
    bp.addEventListener('contextmenu', (e) => { e.preventDefault(); taps = []; setBpm(132); });
    bp.addEventListener('wheel', (e) => { e.preventDefault(); taps = []; setBpm(pv(P.SynthBpm) + wheelSign(e)); }, { passive: false });
  }

  /** @param {string} id @param {string} attr @param {(val: number, btn: HTMLButtonElement) => void} fn */
  function onSegClick(id, attr, fn) {
    el(id).onclick = (e) => {
      const b = /** @type {HTMLButtonElement | null} */ ((/** @type {HTMLElement} */ (e.target)).closest(`button[${attr}]`));
      if (b && !b.disabled) { fn(Number(b.getAttribute(attr)) | 0, b); renderAllControls(); scheduleSave(); }
    };
  }
  onSegClick('inputModeSeg', 'data-vocal', (v) => { markEdited(); setParam(P.InputMode, v); setParam(P.TrackingMode, v); if (v) setParam(P.BassSplit, 0); setParam(P.PadFreeze, 0); clearPitchHistory(); });
  onSegClick('polySeg', 'data-play', (p) => { markEdited(); setParam(P.TrackingMode, Number(p === 2)); setParam(P.BassSplit, Number(p === 1)); });
  onSegClick('patchSeg', 'data-bit', (bit) => { const i = Math.round(Math.log2(Math.max(1, bit))); markEdited(); setParam(P.SynthMkgee + i, Number(pv(P.SynthMkgee + i) <= 0.5)); });
  onSegClick('quantSeg', 'data-q', (q) => setParam(P.PitchQuantize, clamp(q, 0, 2)));
  onSegClick('octSeg', 'data-oct', (o) => setParam(P.OctaveShift, clamp(o + 2, 0, 4)));
  onSegClick('pulseSeg', 'data-m', (m) => { markEdited(); setParam(P.SynthSplicerMode, m); if (pv(P.SynthSplicer) <= 0.008) setParam(P.SynthSplicer, Math.max(0.10, fxSaved[P.SynthSplicer] || 0.82)); });
  onSegClick('intervalRow', 'data-bit', (bit) => { markEdited(); const hm = Math.round(pv(P.HarmMode)), next = ((hm === 8 && Math.round(pv(P.HarmIntervals))) || HARM_MASKS[hm] || 0) ^ bit; setParam(P.HarmIntervals, next); setParam(P.HarmMode, 8 * Number(next !== 0)); });
  onSegClick('modeSeg', 'data-studio', (s) => setParam(P.StudioMode, Number(Boolean(s))));
  onSegClick('bendSeg', 'data-bend', (b) => setParam(P.BendMode, b));

  const stepCycle = (/** @type {number} */ d) => {
    const tot = SOUNDSCAPES.length + userPresets.length;
    let cur = lastFactoryIdx;
    if (patchSel.kind === 'user') cur = SOUNDSCAPES.length + patchSel.slot;
    const next = [((cur + d + tot) % tot), cur][Number(patchSel.kind === 'random' && d < 0)] ?? 0;
    if (next < SOUNDSCAPES.length) applyFactoryPatch(next); else applyUserPatch(next - SOUNDSCAPES.length);
  };
  el('btnPrevPreset').onclick = () => stepCycle(-1);
  el('btnNextPreset').onclick = () => stepCycle(1);
  el('btnRandom').onclick = randomizePatch;
  el('btnPresetName').onclick = (e) => { e.stopPropagation(); el('btnPresetName').setAttribute('aria-expanded', String(el('presetMenu').classList.toggle('open'))); };
  el('btnStart').onclick = () => void toggleAudioSource('mic');
  el('btnDemo').onclick = () => void toggleAudioSource('sample');
  el('btnPanic').onclick = () => { setParam(P.PadFreeze, 0); postWorklet({ type: 'panic' }); renderAllControls(); };
  el('btnTheme').onclick = () => {
    const carbon = document.documentElement.getAttribute('data-theme') !== 'carbon';
    if (carbon) document.documentElement.setAttribute('data-theme', 'carbon'); else document.documentElement.removeAttribute('data-theme');
    storageSet('felt-theme', ['alabaster', 'carbon'][Number(carbon)] || 'alabaster');
    el('metaThemeColor').setAttribute('content', ['#E1F0E5', '#111110'][Number(carbon)] || '#E1F0E5');
    palette = readPalette();
  };
  /** @type {ReadonlyArray<readonly [string, string]>} */ ([['btnSettings', 'settingsDrawer'], ['fbToggle', 'fbSection'], ['btnKeysToggle', 'pianoDrawer']]).forEach(([btnId, drwId]) => {
    el(btnId).onclick = () => { const o = el(drwId).classList.toggle('open'); el(btnId).classList.toggle('active', o); el(btnId).setAttribute('aria-expanded', String(o)); if (o) requestAnimationFrame(resizeCanvases); };
  });
  el('btnTuner').onclick = () => {
    stageView = (/** @type {const} */ (['tuner', 'pitch']))[Number(stageView === 'tuner')] || 'pitch';
    if (stageView === 'tuner') setParam(P.PadFreeze, 0);
    postWorklet({ type: 'tunerMode', value: stageView === 'tuner' }); renderAllControls();
  };
  el('btnHold').onclick = () => { const n = Number(pv(P.PadFreeze) <= 0.5); if (n) btnEl('btnPanic').disabled = false; setParam(P.PadFreeze, n); renderAllControls(); };
  const toggleSafe = () => { markEdited(); const n = Number(!isSafe()); setParam(P.SpeakerSafe, n); if (n) setParam(P.DryThru, 0); renderAllControls(); updateLiveHud(true); scheduleSave(); };
  el('btnSafeHero').onclick = el('btnSpeakerSafe').onclick = toggleSafe;
  el('btnAcoustic').onclick = () => { markEdited(); setParam(P.InputProfile, 2 * Number(Math.round(pv(P.InputProfile)) !== 2)); renderAllControls(); scheduleSave(); };
  el('btnRefreshDevs').onclick = () => void refreshInputs();
  el('btnRecMidi').onclick = () => {
    if (recActive) { exportMidi(); return; }
    recEvents = []; recNoteCount = 0; recOpen.clear(); recStartMs = performance.now();
    recStartAudioSec = (audioCtx?.state === 'running' && audioCtx.currentTime) || null;
    recActive = true; renderRecUi();
  };
  el('btnExportMidi').onclick = exportMidi;
  el('btnKeySync').onclick = () => { if (detectedKey) { markEdited(); setParam(P.HarmKey, detectedKey.root); setParam(P.HarmScale, detectedKey.scale); keySyncFlashUntil = performance.now() + 1400; renderAllControls(); updateLiveHud(true); } };

  selEl('harmPresetSelect').onchange = () => {
    markEdited(); const m = Number(selEl('harmPresetSelect').value) | 0; setParam(P.HarmMode, m);
    if (m !== 8 && m !== 0) setParam(P.HarmIntervals, HARM_MASKS[m] || 0);
    else if (m === 8 && !Math.round(pv(P.HarmIntervals))) setParam(P.HarmIntervals, 40);
    renderAllControls(); scheduleSave();
  };
  selEl('keySelect').onchange = () => { markEdited(); setParam(P.HarmKey, Number(selEl('keySelect').value) | 0); renderAllControls(); scheduleSave(); };
  selEl('scaleSelect').onchange = () => { markEdited(); setParam(P.HarmScale, Number(selEl('scaleSelect').value) | 0); renderAllControls(); scheduleSave(); };
  el('btnSnap').onclick = () => { setParam(P.HarmSnap, Number(pv(P.HarmSnap) <= 0.5)); renderAllControls(); scheduleSave(); };
  el('micModeSeg').onclick = async (e) => {
    const b = /** @type {HTMLElement | null} */ ((/** @type {HTMLElement} */ (e.target)).closest('button[data-aec]'));
    if (!b) return;
    const aec = Number(b.getAttribute('data-aec')) | 0;
    syncSegDom('micModeSeg', 'data-aec', aec); osEchoAssist = aec !== 0;
    if (source.kind === 'mic') { stopSource(); await toggleAudioSource('mic'); }
  };
  ['inputSelect', 'inputSelectFull'].forEach((id) => {
    selEl(id).onchange = async () => {
      selEl('inputSelect').value = selEl('inputSelectFull').value = selEl(id).value; syncSelectLabels();
      if (source.kind === 'mic') { stopSource(); await toggleAudioSource('mic'); }
    };
  });
  selEl('midiSelect').onchange = () => { midiOut = midiAccess?.outputs.get(selEl('midiSelect').value) || null; syncSelectLabels(); };

  const stepStr = (/** @type {number} */ s, /** @type {number} */ d) => { focusedStr = clamp(s, 0, 5); const next = [...openStrings]; next[focusedStr] = clamp((next[focusedStr] || 40) + d, 36, 76); applyOpenStrings(next, true); };
  el('btnTuningPill').onclick = (e) => { e.stopPropagation(); setTuningPopover(!tuningPopoverOpen); };
  el('btnTuningDone').onclick = (e) => { e.stopPropagation(); setTuningPopover(false); };
  el('stageStringNotes').onclick = (e) => { const b = /** @type {HTMLElement | null} */ ((/** @type {HTMLElement} */ (e.target)).closest('.str-axis-btn')); if (b) { e.stopPropagation(); const s = Number(b.getAttribute('data-s')) | 0; setTuningPopover(!(tuningPopoverOpen && focusedStr === s), s); } };
  el('stageStringNotes').addEventListener('wheel', (e) => { const b = /** @type {HTMLElement | null} */ ((/** @type {HTMLElement} */ (e.target)).closest('.str-axis-btn')); if (b && !isVocal()) { e.preventDefault(); stepStr(Number(b.getAttribute('data-s')) | 0, 2 * Number(e.deltaY < 0) - 1); } }, { passive: false });
  el('tuningPresetsRow').onclick = (e) => { const c = /** @type {HTMLElement | null} */ ((/** @type {HTMLElement} */ (e.target)).closest('.tp-chip')); if (c) { e.stopPropagation(); const t = TUNINGS[Number(c.getAttribute('data-tp')) | 0]; if (t) applyOpenStrings(t.notes, true); } };
  el('tuningStringsRow').onclick = (e) => {
    const t = /** @type {HTMLElement} */ (e.target), cell = /** @type {HTMLElement | null} */ (t.closest('.ts-cell'));
    if (!cell) return;
    e.stopPropagation();
    const s = Number(cell.getAttribute('data-s')) | 0, sb = /** @type {HTMLElement | null} */ (t.closest('.ts-step'));
    if (sb) stepStr(s, Number(sb.getAttribute('data-d')) | 0); else { focusedStr = s; renderStringTuningUi(); }
  };
  pitchCanvas.addEventListener('click', (e) => {
    if (stageView !== 'tuner' || isVocal()) return;
    const r = pitchCanvas.getBoundingClientRect(), ry = Math.round(pitchH - 25), cw = Math.min(46, Math.floor((pitchW - 44) / 6));
    const idx = Math.floor((e.clientX - r.left - Math.round(pitchW * 0.5 - (6 * cw + 20) * 0.5)) / (cw + 4));
    if (e.clientY - r.top >= ry - 2 && e.clientY - r.top <= ry + 20 && idx >= 0 && idx < 6) { e.stopPropagation(); setTuningPopover(true, idx); }
  });
  document.addEventListener('click', (e) => {
    const t = /** @type {Node} */ (e.target);
    if (!el('presetMenu').contains(t) && !el('btnPresetName').contains(t)) closePresetMenu();
    if (tuningPopoverOpen && !el('tuningPopover').contains(t) && t !== el('btnTuningPill')) setTuningPopover(false);
  });
  document.addEventListener('keydown', (e) => {
    if (!tuningPopoverOpen) return;
    if (e.key === 'Escape') setTuningPopover(false);
    else if (e.key === 'ArrowUp' || e.key === 'ArrowDown') { e.preventDefault(); stepStr(focusedStr, 2 * Number(e.key === 'ArrowUp') - 1); }
  });

  let saveTimer = 0;
  const scheduleSave = () => { window.clearTimeout(saveTimer); saveTimer = window.setTimeout(() => storageSet('felt-state-v27', JSON.stringify({ patchSel, lastFactoryIdx, params: Array.from(params), openStrings })), 250); };

  let restored = false;
  try {
    const st = JSON.parse(storageGet('felt-state-v27') || 'null');
    if (st && Array.isArray(st.params) && st.params.length === params.length) {
      params.set(st.params.map((/** @type {unknown} */ v) => Number(v) || 0));
      params[P.PadFreeze] = 0;
      if (typeof st.lastFactoryIdx === 'number') lastFactoryIdx = clamp(st.lastFactoryIdx | 0, 0, SOUNDSCAPES.length - 1);
      if (st.patchSel && (st.patchSel.kind === 'factory' || st.patchSel.kind === 'user' || st.patchSel.kind === 'random')) patchSel = st.patchSel;
      if (Array.isArray(st.openStrings) && st.openStrings.length === 6) applyOpenStrings(st.openStrings, false);
      renderAllControls(); restored = true;
    }
  } catch (e) { ignoreErr(e); restored = false; }
  if (!restored) applyFactoryPatch(0, true);

  if ('serviceWorker' in navigator && (location.protocol === 'https:' || location.hostname === 'localhost' || location.hostname === '127.0.0.1'))
    navigator.serviceWorker.register('./sw.js').catch(ignoreErr);
  resizeCanvases(); void refreshInputs(); void initMidi(); requestAnimationFrame(animate);
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
else boot();
