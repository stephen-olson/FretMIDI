// @ts-check
// Felt Zero-Allocation WebAssembly AudioWorkletProcessor (Unified 14-Function C ABI)
import createFretMIDIWasm from './fretmidi_wasm.js?v=27.0';

const TELEMETRY_FLOATS = 80;
const MIDI_STRIDE = 5;
const MAX_CHUNK = 512;

/** @param {never} x @returns {never} */
function assertNever(x) {
  throw new Error(`Unhandled worklet message: ${JSON.stringify(x)}`);
}

class FretMIDIWorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    /** @type {FretMIDIWasmModule | null} */
    this.mod = null;
    this.ready = false;
    this.inPtr = 0;
    this.outLPtr = 0;
    this.outRPtr = 0;
    this.telemPtr = 0;
    this.midiPtr = 0;
    this.frameCounter = 0;
    this.telemSnap = new Float32Array(TELEMETRY_FLOATS);
    this.ch0Ema = 0.0;
    this.ch1Ema = 0.0;
    this.curW0 = 1.0;
    this.curW1 = 0.0;
    this.port.onmessage = (/** @type {MessageEvent<WorkletInboundMsg>} */ e) => { void this._onMessage(e.data); };
  }

  /** @param {WorkletOutboundMsg} msg @param {Transferable[]} [transfer] */
  _post(msg, transfer) {
    if (transfer) this.port.postMessage(msg, transfer);
    else this.port.postMessage(msg);
  }

  _postTelemetry() {
    if (!this.ready || !this.mod) return;
    const tIdx = this.telemPtr >> 2;
    this.telemSnap.set(this.mod.HEAPF32.subarray(tIdx, tIdx + TELEMETRY_FLOATS));
    this._post({ type: 'telemetry', data: this.telemSnap });
  }

  /** @param {number} nEv @param {number} chunkOffset */
  _emitMidi(nEv, chunkOffset = 0) {
    if (nEv <= 0 || !this.mod) return;
    const base = this.midiPtr >> 2;
    const events = new Int32Array(this.mod.HEAP32.subarray(base, base + nEv * MIDI_STRIDE));
    this._post({ type: 'midi', count: nEv, stride: MIDI_STRIDE, audioTimeSec: currentTime + chunkOffset / sampleRate, events }, [events.buffer]);
  }

  /** @param {WorkletInboundMsg} msg */
  async _onMessage(msg) {
    if (msg.type === 'init') {
      try {
        /** @type {WasmInstantiateCb} */
        const instantiateWasm = (imports, okCb) => {
          WebAssembly.instantiate(msg.wasmBytes, imports)
            .then((res) => okCb(res.instance, res.module))
            .catch((err) => this._post({ type: 'error', message: String(err) }));
          return {};
        };
        const mod = await createFretMIDIWasm({ instantiateWasm });
        mod._fm_init(sampleRate, MAX_CHUNK);
        this.inPtr = mod._fm_alloc(MAX_CHUNK * 4);
        this.outLPtr = mod._fm_alloc(MAX_CHUNK * 4);
        this.outRPtr = mod._fm_alloc(MAX_CHUNK * 4);
        const wBytes = new Uint8Array(msg.weightsBytes);
        const wPtr = mod._fm_alloc(wBytes.byteLength);
        if (!this.inPtr || !this.outLPtr || !this.outRPtr || !wPtr) {
          this._post({ type: 'error', message: 'WASM buffer allocation failed.' });
          return;
        }
        mod.HEAPU8.set(wBytes, wPtr);
        const ok = mod._fm_load_weights(wPtr, wBytes.byteLength);
        mod._fm_free(wPtr);
        if (!ok) {
          this._post({ type: 'error', message: 'Failed to load neural weights in WASM.' });
          return;
        }
        this.mod = mod;
        this.telemPtr = mod._fm_get_telemetry_ptr();
        this.midiPtr = mod._fm_get_midi_out_ptr();
        this.ready = true;
        this._post({ type: 'ready', archVersion: mod._fm_get_arch_version(), sampleRate });
      } catch (err) {
        this._post({ type: 'error', message: String(err) });
      }
      return;
    }
    if (!this.ready || !this.mod) return;
    switch (msg.type) {
      case 'param':
        this.mod._fm_set_param(msg.id | 0, msg.value);
        return;
      case 'params':
        for (const [id, val] of msg.pairs) this.mod._fm_set_param(id | 0, val);
        return;
      case 'openStrings':
        this.mod._fm_set_open_strings(msg.notes[0] | 0, msg.notes[1] | 0, msg.notes[2] | 0, msg.notes[3] | 0, msg.notes[4] | 0, msg.notes[5] | 0);
        return;
      case 'tunerMode':
        this.mod._fm_set_tuner_mode(msg.value ? 1 : 0);
        return;
      case 'panic':
        this._emitMidi(this.mod._fm_panic());
        this._postTelemetry();
        return;
      case 'reset':
        this.mod._fm_reset();
        this._postTelemetry();
        return;
      default:
        assertNever(msg);
    }
  }

  /** @param {Float32Array[][]} inputs @param {Float32Array[][]} outputs */
  process(inputs, outputs) {
    const out = outputs[0], outL = out?.[0];
    if (!outL) return true;
    const outR = out[1] ?? null, totalN = outL.length;
    if (!this.ready || !this.mod || totalN <= 0) {
      outL.fill(0);
      if (outR) outR.fill(0);
      return true;
    }
    const inp = inputs[0], inCh0 = inp?.[0] ?? null, inCh1 = inp?.[1] ?? null;
    let targetW0 = 1.0, targetW1 = 0.0;
    if (inCh0 && inCh1) {
      let e0 = 0.0, e1 = 0.0;
      for (let i = 0; i < totalN; ++i) {
        const a = inCh0[i] || 0.0, b = inCh1[i] || 0.0;
        e0 += a * a; e1 += b * b;
      }
      this.ch0Ema = this.ch0Ema * 0.94 + (e0 / totalN) * 0.06;
      this.ch1Ema = this.ch1Ema * 0.94 + (e1 / totalN) * 0.06;
      const r0 = Math.sqrt(this.ch0Ema), r1 = Math.sqrt(this.ch1Ema);
      if (r0 > 1e-4 && r1 < r0 * 0.12) { targetW0 = 1.0; targetW1 = 0.0; }
      else if (r1 > 1e-4 && r0 < r1 * 0.12) { targetW0 = 0.0; targetW1 = 1.0; }
      else { targetW0 = 0.70710678; targetW1 = 0.70710678; }
    }

    let cw0 = this.curW0, cw1 = this.curW1, totalEv = 0;
    for (let offset = 0; offset < totalN;) {
      const n = Math.min(MAX_CHUNK, totalN - offset);
      const heapF = this.mod.HEAPF32, inIdx = this.inPtr >> 2;
      if (inCh0 && inCh1) {
        for (let i = 0; i < n; ++i) {
          cw0 += 0.0025 * (targetW0 - cw0);
          cw1 += 0.0025 * (targetW1 - cw1);
          heapF[inIdx + i] = cw0 * (inCh0[offset + i] || 0.0) + cw1 * (inCh1[offset + i] || 0.0);
        }
      } else if (inCh0) {
        cw0 = 1.0; cw1 = 0.0;
        heapF.set(inCh0.subarray(offset, offset + n), inIdx);
      } else {
        heapF.fill(0, inIdx, inIdx + n);
      }
      const nEv = this.mod._fm_process(this.inPtr, this.outLPtr, this.outRPtr, n);
      const outHeap = this.mod.HEAPF32;
      outL.set(outHeap.subarray(this.outLPtr >> 2, (this.outLPtr >> 2) + n), offset);
      if (outR) outR.set(outHeap.subarray(this.outRPtr >> 2, (this.outRPtr >> 2) + n), offset);
      if (nEv > 0) { this._emitMidi(nEv, offset); totalEv += nEv; }
      offset += n;
    }
    this.curW0 = cw0;
    this.curW1 = cw1;
    if (totalEv > 0 || ++this.frameCounter >= 4) { this.frameCounter = 0; this._postTelemetry(); }
    return true;
  }
}

registerProcessor('fretmidi-processor', FretMIDIWorkletProcessor);
