// Run the upstream WebGPU engine and GPU timer on the tokens packed by Jolteon.
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [upstream, ...sceneDirs] = process.argv.slice(2);
const { launchHarness } = await import(pathToFileURL(resolve(upstream, 'tests/gpu/harness.mjs')));
const h = await launchHarness({ port: 4297 });
try {
  await h.page.waitForFunction(() => Boolean(window.__RADIANT_BENCH__));
  const adapter = await h.page.evaluate(() => window.__RADIANT_BENCH__.init());
  if (!adapter.timestampQuery || !adapter.isQ8Turbo) throw Error('GPU timing or RDG8 unavailable');
  for (const dir of sceneDirs) {
    const bytes = readFileSync(resolve(dir, 'tokens.f32'));
    const values = new Float32Array(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
    const result = await h.page.evaluate(async (list) => {
      const bench = window.__RADIANT_BENCH__;
      const tokens = Float32Array.from(list);
      const nTokens = tokens.length / 21;
      bench.scenes.set('jolteon', { id: 'jolteon', tokens, nTokens });
      bench.setStemCache(false);
      const timings = await bench.timeScene('jolteon', { iters: 15, warmup: 5 });
      const sh = await bench.engine.inferTokens(tokens, false, true, null, 3);
      return { timings, sh: Array.from(sh) };
    }, Array.from(values));
    if (result.sh.length !== values.length / 21 * 12 || !result.sh.every(Number.isFinite)) throw Error('Invalid GPU prediction');
    if (h.pageErrors.length || h.consoleErrors.length) throw Error([...h.pageErrors, ...h.consoleErrors].join('\n'));
    writeFileSync(resolve(dir, 'sh.f32'), Buffer.from(Float32Array.from(result.sh).buffer));
    writeFileSync(resolve(dir, 'gpu.json'), JSON.stringify({ adapter, timings: result.timings }, null, 2));
    console.log(dir, result.timings.gpuMs.median, 'ms');
  }
} finally {
  await h.close();
}
