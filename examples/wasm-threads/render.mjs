// render.mjs - run a .jolt scene on the threaded wasm build from Node.
//   node render.mjs jolteon_wasm.wasm scene.jolt out.png [--threads 8] [--load name.glb=path.glb ...]
// Works with the single-thread build too (no memory import -> plain instantiate, threads ignored).
import fs from 'node:fs'; import path from 'node:path';
import { Worker } from 'node:worker_threads'; import { fileURLToPath } from 'node:url';
import { memLimits, makeWasi } from './wasi.mjs';
import { newCtrl, makeSpawn, HDR, SLOTS } from './pool.mjs';
const HERE = path.dirname(fileURLToPath(import.meta.url));

export async function instantiate(wasmFile, threads = 8) {
  const bytes = fs.readFileSync(wasmFile);
  const module = await WebAssembly.compile(bytes);
  if (!WebAssembly.Module.imports(module).some((i) => i.kind === 'memory')) {
    return { X: (await WebAssembly.instantiate(module, {})).exports, threads: 1 };
  }
  const lim = memLimits(bytes);
  const memory = new WebAssembly.Memory({ initial: lim.min, maximum: lim.max, shared: true });
  const ctrl = newCtrl(); const workers = [];
  const addWorker = (tid, arg) => {
    const slot = Atomics.load(ctrl, 0); if (slot >= SLOTS) throw new Error('pool full'); const b = HDR + slot * 4;
    if (tid) { ctrl[b + 1] = tid; ctrl[b + 2] = arg; Atomics.store(ctrl, b, 1); } else Atomics.store(ctrl, b, 3);
    const w = new Worker(path.join(HERE, 'worker.mjs'), { workerData: { module, memory, ctrl, slot } });
    w.unref(); w.on('error', (e) => { console.error('worker error', e); process.exit(3); });
    workers.push(w); Atomics.store(ctrl, 0, slot + 1); return slot;
  };
  const spawn = makeSpawn(ctrl, addWorker);
  const wasi = makeWasi(memory, (arg) => spawn(arg));
  const X = (await WebAssembly.instantiate(module, { env: { memory }, wasi_snapshot_preview1: wasi.p1, wasi: { 'thread-spawn': wasi.spawn } })).exports;
  X._initialize();
  threads = Math.max(1, Math.min(threads | 0 || 1, 64));
  const ready = []; // pre-spawn threads-1 workers so the first render does not pay for worker start-up
  for (let k = 0; k < threads - 1; k++) { const s = addWorker(0, 0); ready.push(new Promise((r) => workers[s].once('message', r))); }
  await Promise.all(ready);
  return { X, threads: X.jolteon_set_threads(threads) };
}

async function main() {
  const a = process.argv.slice(2); const loads = []; let threads = 8; const pos = [];
  for (let i = 0; i < a.length; i++) {
    if (a[i] === '--threads') threads = +a[++i];
    else if (a[i] === '--load') loads.push(a[++i]);
    else pos.push(a[i]);
  }
  const [wasmFile, scene, out] = pos;
  if (!out) { console.error('usage: node render.mjs WASM SCENE.jolt OUT.png [--threads N] [--load name.glb=path]'); process.exit(2); }
  const { X, threads: n } = await instantiate(wasmFile, threads);
  const enc = new TextEncoder(), dec = new TextDecoder();
  const put = (b) => { const p = X.jolteon_alloc(b.length || 1); new Uint8Array(X.memory.buffer, p, b.length).set(b); return [p, b.length]; };
  const res = (what) => { const r = new Uint8Array(X.memory.buffer, X.jolteon_result_ptr(), X.jolteon_result_len()).slice();
    if (X.jolteon_result_is_err()) throw new Error(what + ': ' + dec.decode(r)); return r; };
  const sid = X.jolteon_session_new();
  for (const l of loads) {
    const [name, file] = l.includes('=') ? l.split('=') : [path.basename(l), l];
    const nm = put(enc.encode(name)), ext = put(enc.encode(path.extname(name).slice(1) || 'glb')), d = put(fs.readFileSync(file));
    X.jolteon_session_load(sid, nm[0], nm[1], ext[0], ext[1], d[0], d[1]); res('load ' + name);
  }
  const t0 = performance.now();
  const c = put(enc.encode(fs.readFileSync(scene, 'utf8'))); X.jolteon_session_eval(sid, c[0], c[1], 0); res('eval');
  const ms = performance.now() - t0;
  const f = put(enc.encode('png')); X.jolteon_session_export(sid, f[0], f[1]);
  fs.writeFileSync(out, res('export'));
  console.log(JSON.stringify({ out, threads: n, eval_ms: Math.round(ms) }));
  process.exit(0);
}
if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) main();
