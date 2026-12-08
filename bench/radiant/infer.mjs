// The upstream loader and forward pass run directly with Node >= 22.18.
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [upstream, input, output] = process.argv.slice(2);
const { loadCpuModel, inferBouncesCpu, combineBounces } = await import(
  pathToFileURL(resolve(upstream, 'tests/lib/cpuModel.ts'))
);
const bytes = readFileSync(input);
const tokens = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
if (!tokens.length || tokens.length % 21) throw Error('Invalid patch tokens');
const model = loadCpuModel(resolve(upstream, 'artifacts/radiant_gi_q8.bin'));
const start = performance.now();
const sh = combineBounces(model, await inferBouncesCpu(model, tokens), 3);
console.log('forward_ms', (performance.now() - start).toFixed(2));
if (!sh.every(Number.isFinite) || sh.length !== tokens.length / 21 * 12) throw Error('Invalid SH');
writeFileSync(output, Buffer.from(sh.buffer, sh.byteOffset, sh.byteLength));
