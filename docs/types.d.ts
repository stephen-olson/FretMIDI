// Strict Domain Types, Discriminated Unions & Ambient Web Audio / WASM / SW Declarations

type PatchSelection =
  | { readonly kind: 'factory'; readonly index: number; readonly dirty: boolean }
  | { readonly kind: 'user'; readonly slot: number; readonly dirty: boolean }
  | { readonly kind: 'random'; readonly dirty: boolean };

type PlayLayout = 'poly6' | 'split' | 'mono';
type StageView = 'pitch' | 'tuner';

type EngineSource =
  | { readonly kind: 'idle' }
  | { readonly kind: 'mic'; readonly stream: MediaStream; readonly node: MediaStreamAudioSourceNode }
  | { readonly kind: 'sample'; readonly node: AudioBufferSourceNode };

type SixStrings = readonly [number, number, number, number, number, number];

type WorkletInboundMsg =
  | { readonly type: 'init'; readonly wasmBytes: ArrayBuffer; readonly weightsBytes: ArrayBuffer }
  | { readonly type: 'param'; readonly id: number; readonly value: number }
  | { readonly type: 'params'; readonly pairs: ReadonlyArray<readonly [number, number]> }
  | { readonly type: 'openStrings'; readonly notes: SixStrings }
  | { readonly type: 'tunerMode'; readonly value: boolean }
  | { readonly type: 'panic' }
  | { readonly type: 'reset' };

type WorkletOutboundMsg =
  | { readonly type: 'ready'; readonly archVersion: number; readonly sampleRate: number }
  | { readonly type: 'telemetry'; readonly data: Float32Array }
  | { readonly type: 'midi'; readonly count: number; readonly stride: number; readonly audioTimeSec: number; readonly events: Int32Array }
  | { readonly type: 'error'; readonly message: string };

interface SoundscapePreset {
  readonly label: string;
  readonly sub: string;
  readonly vocal: boolean;
  readonly mask: number;
  readonly spkSafe: boolean;
  readonly vals: ReadonlyArray<readonly [number, number]>;
}

interface SavedUserPatch {
  code: string;
  readonly label: string;
  readonly sub: string;
  readonly vocal: boolean;
  readonly params: ReadonlyArray<readonly [number, number]>;
}

interface FretMIDIWasmModule {
  HEAPU8: Uint8Array;
  HEAP32: Int32Array;
  HEAPF32: Float32Array;
  _fm_alloc(nBytes: number): number;
  _fm_free(ptr: number): void;
  _fm_init(sampleRate: number, maxBlockSize: number): number;
  _fm_load_weights(ptr: number, nBytes: number): number;
  _fm_get_arch_version(): number;
  _fm_reset(): void;
  _fm_set_param(paramId: number, rawValue: number): void;
  _fm_set_open_strings(s0: number, s1: number, s2: number, s3: number, s4: number, s5: number): void;
  _fm_set_tuner_mode(enable: number): void;
  _fm_panic(): number;
  _fm_process(inMonoPtr: number, outLPtr: number, outRPtr: number, numSamples: number): number;
  _fm_get_telemetry_ptr(): number;
  _fm_get_midi_out_ptr(): number;
  _fm_get_midi_out_count(): number;
}

type WasmInstantiateCb = (
  imports: WebAssembly.Imports,
  successCallback: (instance: WebAssembly.Instance, mod: WebAssembly.Module) => void
) => Record<string, never>;

interface EmscriptenInstantiateOpts {
  instantiateWasm?: WasmInstantiateCb;
}

declare module '*fretmidi_wasm.js?v=27.0' {
  export default function createFretMIDIWasm(opts?: EmscriptenInstantiateOpts): Promise<FretMIDIWasmModule>;
}

declare class AudioWorkletProcessor {
  readonly port: MessagePort;
  constructor();
  process(inputs: Float32Array[][], outputs: Float32Array[][], parameters: Record<string, Float32Array>): boolean;
}
declare function registerProcessor(name: string, processorCtor: typeof AudioWorkletProcessor): void;
declare const sampleRate: number;
declare const currentTime: number;

interface ExtendableEvent extends Event {
  waitUntil(f: Promise<unknown>): void;
}
interface FetchEvent extends ExtendableEvent {
  readonly request: Request;
  respondWith(r: Promise<Response> | Response): void;
}
interface Clients {
  claim(): Promise<void>;
}
interface MediaTrackConstraints {
  latency?: ConstrainDouble;
}
interface Window {
  webkitAudioContext?: typeof AudioContext;
  readonly clients: Clients;
  skipWaiting(): Promise<void>;
}
