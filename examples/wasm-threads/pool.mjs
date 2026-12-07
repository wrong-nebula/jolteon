// pool.mjs - shared WASI-threads pool. ctrl (Int32Array on a SharedArrayBuffer):
// [0]=slots created, [1]=next tid, slot s at 8+s*4: [state, tid, arg, _]  state 0 idle, 1 job, 3 being claimed.
// Any thread (main or worker) can claim an idle slot; only main can add workers (workers spin-wait for a free slot).
export const HDR = 8, SLOTS = 512;
export function newCtrl() { const c = new Int32Array(new SharedArrayBuffer((HDR + SLOTS * 4) * 4)); c[1] = 1; return c; }
export function makeSpawn(ctrl, addWorker /* null inside workers */) {
  return (arg) => {
    let tid = Atomics.add(ctrl, 1, 1); if (tid > 0x1ffffff0) { Atomics.store(ctrl, 1, 2); tid = 1; }
    for (let spin = 0; ; spin++) {
      const n = Atomics.load(ctrl, 0);
      for (let s = 0; s < n; s++) {
        const b = HDR + s * 4;
        if (Atomics.compareExchange(ctrl, b, 0, 3) === 0) { ctrl[b + 1] = tid; ctrl[b + 2] = arg; Atomics.store(ctrl, b, 1); Atomics.notify(ctrl, b); return tid; }
      }
      if (addWorker && spin > 20) { addWorker(tid, arg); return tid; }
      if (!addWorker && spin > 200000) return -6; // EAGAIN-like: give up after ~20 s
      if (spin > 20) Atomics.wait(ctrl, 2, 0, 0.1); // short sleep
    }
  };
}
