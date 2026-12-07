// Felt v18 Live WebAssembly AudioWorkletProcessor
// Runs the exact C++ SynthBleedCanceller v2 + Guitar/Vocal Engine v2 + MidiHarmonizer + PreviewSynth v2
// in real time at 128-sample Web Audio quanta (zero audio-thread heap allocations!).
import createFretMIDIWasm from './fretmidi_wasm.js?v=26.0';

const TELEMETRY_FLOATS = 60;
const MIDI_STRIDE = 5;
const MAX_CHUNK = 512;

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
    // Reusable telemetry buffer (zero 125 Hz GC churn on audio thread!)
    this.telemSnap = new Float32Array(TELEMETRY_FLOATS);
    // Smooth stereo-to-mono auto-routing state (prevents -6 dB loss on 1-ch USB interfaces!)
    this.ch0Ema = 0.0;
    this.ch1Ema = 0.0;
    this.curW0 = 1.0;
    this.curW1 = 0.0;

    this.port.onmessage = (e) => this._onMessage(e.data);
  }

  _postTelemetry() {
    if (!this.ready || !this.mod) return;
    const outHeap = this.mod.HEAPF32;
    const tIdx = this.telemPtr >> 2;
    this.telemSnap.set(outHeap.subarray(tIdx, tIdx + TELEMETRY_FLOATS));
    this.port.postMessage({ type: 'telemetry', data: this.telemSnap });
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

        this.mod._fm_init(sampleRate, MAX_CHUNK);

        // Allocate audio I/O scratch buffers once (strict OOM check!)
        this.inPtr = this.mod._fm_alloc(MAX_CHUNK * 4);
        this.outLPtr = this.mod._fm_alloc(MAX_CHUNK * 4);
        this.outRPtr = this.mod._fm_alloc(MAX_CHUNK * 4);
        if (!this.inPtr || !this.outLPtr || !this.outRPtr) {
          this.port.postMessage({ type: 'error', message: 'WASM audio buffer allocation failed (out of memory).' });
          return;
        }

        // Copy model weights into WASM heap and load
        const wBytes = new Uint8Array(weightsBytes);
        const wPtr = this.mod._fm_alloc(wBytes.byteLength);
        if (!wPtr) {
          this.port.postMessage({ type: 'error', message: 'WASM weight buffer allocation failed (out of memory).' });
          return;
        }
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
        if (this.mod._fm_set_synth_splicer && (msg.splicer !== undefined || msg.splicerMode !== undefined)) {
          this.mod._fm_set_synth_splicer(
            Number(msg.splicer ?? 0),
            (msg.splicerMode ?? 2) | 0
          );
        }
        if (this.mod._fm_set_synth_artic && (msg.swell !== undefined || msg.glide !== undefined)) {
          this.mod._fm_set_synth_artic(
            Number(msg.swell ?? 0),
            Number(msg.glide ?? 0)
          );
        }
        if (this.mod._fm_set_bpm && msg.bpm !== undefined) {
          this.mod._fm_set_bpm(Number(msg.bpm ?? 132));
        }
        break;
      case 'synthArtic':
        if (this.mod._fm_set_synth_artic) {
          this.mod._fm_set_synth_artic(Number(msg.swell ?? 0), Number(msg.glide ?? 0));
        }
        break;
      case 'bpm':
        if (this.mod._fm_set_bpm) {
          this.mod._fm_set_bpm(Number(msg.value ?? 132));
        }
        break;
      case 'bassSplit':
        if (this.mod._fm_set_bass_split) {
          this.mod._fm_set_bass_split(msg.value ? 1 : 0);
        }
        break;
      case 'freeze':
        if (this.mod._fm_set_freeze) {
          this.mod._fm_set_freeze(msg.value ? 1 : 0);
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
      case 'vocalMode':
        if (this.mod._fm_set_vocal_mode) {
          this.mod._fm_set_vocal_mode(msg.value ? 1 : 0);
        }
        break;
      case 'monoMode':
        if (this.mod._fm_set_mono_mode) {
          this.mod._fm_set_mono_mode(msg.value ? 1 : 0);
        }
        break;
      case 'hold':
        if (this.mod._fm_set_hold) {
          this.mod._fm_set_hold(msg.value ? 1 : 0);
        }
        break;
      case 'sensitivity':
        if (this.mod._fm_set_sensitivity) {
          this.mod._fm_set_sensitivity(Number(msg.value ?? 0.5));
        }
        break;
      case 'tunerMode':
        if (this.mod._fm_set_tuner_mode) {
          this.mod._fm_set_tuner_mode(msg.value ? 1 : 0);
        }
        break;
      case 'velPressMode':
        if (this.mod._fm_set_vel_press_mode) {
          this.mod._fm_set_vel_press_mode((msg.velCurve ?? 1) | 0, (msg.pressMode ?? 1) | 0);
        }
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
      case 'dryLevel':
        if (this.mod._fm_set_dry_level) {
          this.mod._fm_set_dry_level(Number(msg.value ?? 0));
        } else {
          this.mod._fm_set_dry_thru(Number(msg.value ?? 0) > 0.005 ? 1 : 0);
        }
        break;
      case 'gainDb':
        this.mod._fm_set_input_gain_db(Number(msg.value));
        break;
      case 'bendMode':
        this.mod._fm_set_bend_mode(msg.value | 0);
        break;
      case 'pitchQuantize':
        if (this.mod._fm_set_pitch_quantize) {
          this.mod._fm_set_pitch_quantize(Number(msg.value ?? 0));
        }
        break;
      case 'octave':
        this.mod._fm_set_octave_shift(msg.value | 0);
        break;
      case 'openStrings':
        if (this.mod._fm_set_open_strings && Array.isArray(msg.notes) && msg.notes.length === 6) {
          this.mod._fm_set_open_strings(
            msg.notes[0] | 0, msg.notes[1] | 0, msg.notes[2] | 0,
            msg.notes[3] | 0, msg.notes[4] | 0, msg.notes[5] | 0
          );
        }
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

  _emitMidi(nEv, chunkOffsetSamples = 0) {
    if (nEv <= 0) return;
    const base = this.midiPtr >> 2;
    const heap = this.mod.HEAP32;
    const totalInts = nEv * MIDI_STRIDE;
    const events = new Int32Array(totalInts);
    for (let i = 0; i < totalInts; ++i) {
      events[i] = heap[base + i];
    }
    const audioTimeSec = currentTime + (chunkOffsetSamples / sampleRate);
    this.port.postMessage(
      { type: 'midi', count: nEv, stride: MIDI_STRIDE, audioTimeSec, events },
      [events.buffer]
    );
  }

  process(inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out.length > 1 ? out[1] : null;
    const totalN = outL.length;

    if (!this.ready || !this.mod || totalN <= 0) {
      outL.fill(0);
      if (outR) outR.fill(0);
      return true;
    }

    const inp = inputs[0];
    const inCh0 = inp && inp.length > 0 ? inp[0] : null;
    const inCh1 = inp && inp.length > 1 ? inp[1] : null;

    // Auto-detect single-sided stereo USB interface (e.g., guitar on Ch1 or Ch2 only)
    // vs dual-mono wireless mic (DJI Mic) so neither clips nor loses -6 dB SNR!
    let targetW0 = 1.0, targetW1 = 0.0;
    if (inCh0 && inCh1) {
      let e0 = 0.0, e1 = 0.0;
      for (let i = 0; i < totalN; ++i) {
        const a = inCh0[i], b = inCh1[i];
        e0 += a * a;
        e1 += b * b;
      }
      this.ch0Ema = this.ch0Ema * 0.94 + (e0 / totalN) * 0.06;
      this.ch1Ema = this.ch1Ema * 0.94 + (e1 / totalN) * 0.06;
      const r0 = Math.sqrt(this.ch0Ema);
      const r1 = Math.sqrt(this.ch1Ema);
      if (r0 > 1e-4 && r1 < r0 * 0.12) {
        targetW0 = 1.0; targetW1 = 0.0;
      } else if (r1 > 1e-4 && r0 < r1 * 0.12) {
        targetW0 = 0.0; targetW1 = 1.0;
      } else {
        targetW0 = 0.70710678; targetW1 = 0.70710678;
      }
    }

    let cw0 = this.curW0;
    let cw1 = this.curW1;
    const wAlpha = 0.0025;
    let totalEv = 0;
    let offset = 0;
    while (offset < totalN) {
      const n = Math.min(MAX_CHUNK, totalN - offset);
      const heapF = this.mod.HEAPF32;
      const inIdx = this.inPtr >> 2;

      if (inCh0 && inCh1) {
        for (let i = 0; i < n; ++i) {
          cw0 += wAlpha * (targetW0 - cw0);
          cw1 += wAlpha * (targetW1 - cw1);
          heapF[inIdx + i] = cw0 * inCh0[offset + i] + cw1 * inCh1[offset + i];
        }
      } else if (inCh0) {
        cw0 = 1.0; cw1 = 0.0;
        heapF.set(inCh0.subarray(offset, offset + n), inIdx);
      } else {
        heapF.fill(0, inIdx, inIdx + n);
      }

      const nEv = this.mod._fm_process(this.inPtr, this.outLPtr, this.outRPtr, n);
      const outHeap = this.mod.HEAPF32;
      const outLIdx = this.outLPtr >> 2;
      const outRIdx = this.outRPtr >> 2;
      outL.set(outHeap.subarray(outLIdx, outLIdx + n), offset);
      if (outR) {
        outR.set(outHeap.subarray(outRIdx, outRIdx + n), offset);
      }
      if (nEv > 0) {
        this._emitMidi(nEv, offset);
        totalEv += nEv;
      }
      offset += n;
    }
    this.curW0 = cw0;
    this.curW1 = cw1;

    // Stream lightweight 56-float telemetry IMMEDIATELY on any note event (0-block visual lag!)
    // plus every 4 blocks (~10 ms / ~94 Hz) for silky pitch ribbon, bends, meter & ERLE.
    this.frameCounter++;
    if (totalEv > 0 || this.frameCounter >= 4) {
      this.frameCounter = 0;
      this._postTelemetry();
    }

    return true;
  }
}

registerProcessor('fretmidi-processor', FretMIDIWorkletProcessor);
