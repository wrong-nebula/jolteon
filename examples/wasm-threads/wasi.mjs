// Minimal WASI preview1 shim for the jolteon threaded build (only the imports it uses) + memory limits reader.
import fs from 'node:fs'; import crypto from 'node:crypto';
export function memLimits(bytes) {
  let p = 8; const u = () => { let r = 0, s = 0, b; do { b = bytes[p++]; r |= (b & 0x7f) << s; s += 7; } while (b & 0x80); return r >>> 0; };
  const str = () => { const n = u(); const s = Buffer.from(bytes.subarray(p, p + n)).toString(); p += n; return s; };
  while (p < bytes.length) {
    const id = bytes[p++]; const size = u(); const end = p + size;
    if (id === 2) { const cnt = u(); for (let i = 0; i < cnt; i++) { str(); str(); const kind = bytes[p++];
      if (kind === 0) u(); else if (kind === 1) { p++; const f = bytes[p++]; u(); if (f & 1) u(); }
      else if (kind === 3) { p++; p++; }
      else if (kind === 2) { const f = bytes[p++]; const min = u(); const max = (f & 1) ? u() : 65536; return { min, max, shared: !!(f & 2) }; } } }
    p = end;
  }
  throw new Error('no memory import');
}
export function makeWasi(memory, spawn) {
  const dv = () => new DataView(memory.buffer); const u8 = () => new Uint8Array(memory.buffer);
  const p1 = {
    random_get(ptr, len) { const tmp = crypto.randomBytes(len); u8().set(tmp, ptr); return 0; },
    environ_sizes_get(cp, sp) { const d = dv(); d.setUint32(cp, 0, true); d.setUint32(sp, 0, true); return 0; },
    environ_get() { return 0; },
    clock_time_get(id, prec, out) { dv().setBigUint64(out, process.hrtime.bigint(), true); return 0; },
    fd_write(fd, iovs, n, nw) { const d = dv(); let tot = 0; const parts = [];
      for (let i = 0; i < n; i++) { const p = d.getUint32(iovs + i * 8, true), l = d.getUint32(iovs + i * 8 + 4, true); parts.push(Buffer.from(u8().slice(p, p + l))); tot += l; }
      try { fs.writeSync(fd === 1 ? 1 : 2, Buffer.concat(parts)); } catch {}
      d.setUint32(nw, tot, true); return 0; },
    proc_exit(code) { process.exit(code); },
    sched_yield() { return 0; },
  };
  return { p1, spawn };
}
