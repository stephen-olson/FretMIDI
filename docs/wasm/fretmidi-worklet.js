// FretMIDI v15 Live WebAssembly AudioWorkletProcessor
// Runs the exact C++ SynthBleedCanceller + GuitarMidiEngine + MidiHarmonizer + PreviewSynth
// in real time at 128-sample Web Audio quanta (zero audio-thread heap allocations in WASM).
import createFretMIDIWasm from './fretmidi_wasm.js?v=15.3';

const TELEMETRY_FLOATS = 56;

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

    this.port.onmessage = (e) => this._onMessage(e.data);
  }

  _postTelemetry() {
    if (!this.ready || !this.mod) return;
    const outHeap = this.mod.HEAPF32;
    const tIdx = this.telemPtr >> 2;
    const snap = new Float32Array(TELEMETRY_FLOATS);
    snap.set(outHeap.subarray(tIdx, tIdx + TELEMETRY_FLOATS));
    this.port.postMessage({ type: 'telemetry', data: snap }, [snap.buffer]);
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
      case 'synthMacros':
        this.mod._fm_set_synth_macros(
          Number(msg.space ?? 0.58),
          Number(msg.shimmer ?? 0.45),
          Number(msg.tone ?? 0.72),
          Number(msg.drive ?? 0.30),
          Number(msg.mix ?? 1.0)
        );
        if (this.mod._fm_set_synth_fx && (msg.warp !== undefined || msg.delay !== undefined)) {
          this.mod._fm_set_synth_fx(
            Number(msg.warp ?? 0.45),
            Number(msg.delay ?? 0.32)
          );
        }
        if (this.mod._fm_set_synth_xy2) {
          this.mod._fm_set_synth_xy2(
            Number(msg.warpRate ?? 0.42),
            Number(msg.res ?? 0.18),
            Number(msg.shimmerColor ?? 0.55),
            Number(msg.driveBias ?? 0.35),
            Number(msg.delayTime ?? 0.45),
            Number(msg.reverbTone ?? 0.52)
          );
        } else if (this.mod._fm_set_synth_res && msg.res !== undefined) {
          this.mod._fm_set_synth_res(Number(msg.res ?? 0.18));
        }
        break;
      case 'harmonizer':
        this.mod._fm_set_harmonizer(
          (msg.mode ?? 0) | 0,
          (msg.key ?? 0) | 0,
          (msg.scale ?? 0) | 0,
          (msg.customMask ?? 0) | 0,
          msg.snapToScale ? 1 : 0,
          Number(msg.mix ?? 0.76)
        );
        break;
      case 'speakerSafe':
        this.mod._fm_set_speaker_safe(msg.value ? 1 : 0);
        break;
      case 'acousticProfile':
        this.mod._fm_set_acoustic_profile(msg.value ? 1 : 0);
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
        this._postTelemetry();
        break;
      }
      case 'reset':
        this.mod._fm_reset();
        this._postTelemetry();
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
      // Equal-power mono sum handles both 2-ch USB interfaces (guitar on Ch1 or Ch2)
      // and dual-mono wireless receivers (e.g. DJI Mic USB-C) without clipping
      for (let i = 0; i < n; ++i) {
        heapF[inIdx + i] = 0.70710678 * (inCh0[i] + inCh1[i]);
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

    // Stream lightweight 56-float telemetry IMMEDIATELY on any note event (0-block visual lag!)
    // plus every 3 blocks (~8 ms / 125 Hz) for ultra-smooth pitch ribbon, bends, meter & ERLE.
    this.frameCounter++;
    if (nEv > 0 || this.frameCounter >= 3) {
      this.frameCounter = 0;
      this._postTelemetry();
    }

    return true;
  }
}

registerProcessor('fretmidi-processor', FretMIDIWorkletProcessor);
