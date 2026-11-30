// FretMIDI Live WebAssembly AudioWorkletProcessor
// Runs the exact C++ GuitarMidiEngine + PreviewSynth in real time at 128-sample Web Audio quanta.
import createFretMIDIWasm from './fretmidi_wasm.js';

class FretMIDIWorkletProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.mod = null;
    this.ready = false;
    this.inPtr = 0;
    this.outLPtr = 0;
    this.outRPtr = 0;
    this.telemPtr = 0;
    this.midiPtr = 0;
    this.frameCounter = 0;
    this.cpuEma = 0.0;

    this.port.onmessage = (e) => this._onMessage(e.data);
  }

  async _onMessage(msg) {
    if (!msg || !msg.type) return;

    if (msg.type === 'init') {
      try {
        const wasmBytes = msg.wasmBytes;
        const weightsBytes = msg.weightsBytes;

        this.mod = await createFretMIDIWasm({
          instantiateWasm: (imports, successCallback) => {
            WebAssembly.instantiate(wasmBytes, imports)
              .then((res) => successCallback(res.instance, res.module))
              .catch((err) => this.port.postMessage({ type: 'error', message: String(err) }));
            return {};
          },
        });

        this.mod._fm_init(sampleRate, 512);

        // Allocate audio I/O scratch buffers once (zero audio-thread allocations!)
        this.inPtr = this.mod._fm_alloc(512 * 4);
        this.outLPtr = this.mod._fm_alloc(512 * 4);
        this.outRPtr = this.mod._fm_alloc(512 * 4);

        // Copy model weights into WASM heap and load
        const wBytes = new Uint8Array(weightsBytes);
        const wPtr = this.mod._fm_alloc(wBytes.byteLength);
        this.mod.HEAPU8.set(wBytes, wPtr);
        const ok = this.mod._fm_load_weights(wPtr, wBytes.byteLength);
        this.mod._fm_free(wPtr);

        if (!ok) {
          this.port.postMessage({ type: 'error', message: 'Failed to load FretMIDI neural weights in WASM.' });
          return;
        }

        this.telemPtr = this.mod._fm_get_telemetry_ptr();
        this.midiPtr = this.mod._fm_get_midi_out_ptr();
        this.ready = true;

        this.port.postMessage({
          type: 'ready',
          archVersion: this.mod._fm_get_arch_version(),
          sampleRate,
        });
      } catch (err) {
        this.port.postMessage({ type: 'error', message: String(err) });
      }
      return;
    }

    if (!this.ready || !this.mod) return;

    switch (msg.type) {
      case 'patch':
        this.mod._fm_set_patch(msg.value | 0);
        break;
      case 'patchMask':
        this.mod._fm_set_patch_mask(msg.value | 0);
        break;
      case 'studio':
        this.mod._fm_set_studio(msg.value ? 1 : 0);
        break;
      case 'gateDb':
        this.mod._fm_set_gate_db(Number(msg.value));
        break;
      case 'dryThru':
        this.mod._fm_set_dry_thru(msg.value ? 1 : 0);
        break;
      case 'gainDb':
        this.mod._fm_set_input_gain_db(Number(msg.value));
        break;
      case 'bendMode':
        this.mod._fm_set_bend_mode(msg.value | 0);
        break;
      case 'octave':
        this.mod._fm_set_octave_shift(msg.value | 0);
        break;
      case 'panic': {
        const nEv = this.mod._fm_panic();
        this._emitMidi(nEv);
        break;
      }
      case 'reset':
        this.mod._fm_reset();
        break;
    }
  }

  _emitMidi(nEv) {
    if (nEv <= 0) return;
    const base = this.midiPtr >> 2;
    const heap = this.mod.HEAP32;
    const events = new Int32Array(nEv * 4);
    for (let i = 0; i < nEv * 4; ++i) {
      events[i] = heap[base + i];
    }
    this.port.postMessage({ type: 'midi', count: nEv, events }, [events.buffer]);
  }

  process(inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out.length > 1 ? out[1] : null;
    const n = outL.length;

    if (!this.ready || !this.mod || n > 512) {
      outL.fill(0);
      if (outR) outR.fill(0);
      return true;
    }

    const inp = inputs[0];
    const inCh0 = inp && inp.length > 0 ? inp[0] : null;
    const inCh1 = inp && inp.length > 1 ? inp[1] : null;

    const heapF = this.mod.HEAPF32;
    const inIdx = this.inPtr >> 2;

    if (inCh0 && inCh1) {
      // Mono sum if stereo interface sends guitar on Ch1 or Ch2
      for (let i = 0; i < n; ++i) {
        heapF[inIdx + i] = inCh0[i] + inCh1[i];
      }
    } else if (inCh0) {
      heapF.set(inCh0, inIdx);
    } else {
      heapF.fill(0, inIdx, inIdx + n);
    }

    const nEv = this.mod._fm_process(this.inPtr, this.outLPtr, this.outRPtr, n);

    // Re-read HEAPF32 in case WASM memory ever grew (safe & cheap)
    const outHeap = this.mod.HEAPF32;
    const outLIdx = this.outLPtr >> 2;
    const outRIdx = this.outRPtr >> 2;
    outL.set(outHeap.subarray(outLIdx, outLIdx + n));
    if (outR) {
      outR.set(outHeap.subarray(outRIdx, outRIdx + n));
    }

    if (nEv > 0) {
      this._emitMidi(nEv);
    }

    // Stream lightweight 40-float fretboard telemetry IMMEDIATELY on any note event (0-block visual lag!)
    // plus every 3 blocks (~8 ms / 125 Hz) for ultra-smooth pitch bends & level meter.
    this.frameCounter++;
    if (nEv > 0 || this.frameCounter >= 3) {
      this.frameCounter = 0;
      const tIdx = this.telemPtr >> 2;
      const snap = new Float32Array(40);
      snap.set(outHeap.subarray(tIdx, tIdx + 40));
      this.port.postMessage({ type: 'telemetry', data: snap }, [snap.buffer]);
    }

    return true;
  }
}

registerProcessor('fretmidi-processor', FretMIDIWorkletProcessor);
