// worker.mjs: one pooled WASI thread. Waits on its slot, runs wasi_thread_start(tid, arg), goes idle again.
import { workerData, parentPort } from 'node:worker_threads';
import fs from 'node:fs';
import { makeWasi } from './wasi.mjs';
import { makeSpawn, HDR } from './pool.mjs';
const { module, memory, ctrl, slot } = workerData;
const wasi = makeWasi(memory, makeSpawn(ctrl, null));
const inst = await WebAssembly.instantiate(module, { env: { memory }, wasi_snapshot_preview1: wasi.p1, wasi: { 'thread-spawn': wasi.spawn } });
const start = inst.exports.wasi_thread_start;
const b = HDR + slot * 4;
Atomics.compareExchange(ctrl, b, 3, 0); // reserved -> idle (pre-spawned workers)
parentPort.postMessage('ready');
for (;;) {
  Atomics.wait(ctrl, b, 0);
  const st = Atomics.load(ctrl, b);
  if (st === 3) continue;
  if (st !== 1) break;
  const tid = ctrl[b + 1], arg = ctrl[b + 2];
  try { start(tid, arg); } catch (e) { fs.writeSync(2, 'wasi thread ' + tid + ' trapped: ' + (e && e.stack || e) + '\n'); process.kill(process.pid); }
  Atomics.store(ctrl, b, 0);
}
