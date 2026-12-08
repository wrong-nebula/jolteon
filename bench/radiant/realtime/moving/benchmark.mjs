// Persistent upstream WebGPU inference and Jolteon's resident Metal realtime frame loop.
import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { pathToFileURL } from 'node:url';

const [upstream, suite, output, variant = 'auto'] = process.argv.slice(2);
if (!['auto', 'fixed32', 'matched32'].includes(variant)) throw Error('Unknown sampler variant');
const dir = resolve(output, variant);
mkdirSync(dir, { recursive: true });
const glb = resolve(suite, 'cornell/scene.glb');
const { launchHarness } = await import(pathToFileURL(resolve(upstream, 'tests/gpu/harness.mjs')));
const h = await launchHarness({ port: 4298 });
let native;
let lines;
try {
  // Use one same-origin binary request per frame in both modes. Avoid CDP on the timed path.
  await h.page.unroute('**/*');
  h.server.middlewares.use(async (req, res, next) => {
    if (req.url !== '/moving-frame') return next();
    try {
      const chunks = [];
      for await (const chunk of req) chunks.push(chunk);
      native.stdin.write(Buffer.concat(chunks));
      const { value, done } = await lines.next();
      if (done) throw Error('Native renderer exited');
      res.setHeader('Content-Type', 'text/plain');
      res.end(value);
    } catch (e) { res.statusCode = 500; res.end(String(e)); }
  });
  h.server.middlewares.stack.unshift(h.server.middlewares.stack.pop());
  await h.page.waitForFunction(() => Boolean(window.__RADIANT_BENCH__));
  const adapter = await h.page.evaluate(() => window.__RADIANT_BENCH__.init());
  if (!adapter.isQ8Turbo || !adapter.timestampQuery) throw Error('Expected v4 WebGPU engine on Apple GPU');
  const init = await h.page.evaluate(async ({ b64, variant }) => {
    const { GLTFLoader } = await import('/node_modules/three/examples/jsm/loaders/GLTFLoader.js');
    const T = await import('/node_modules/three/build/three.webgpu.js');
    const { sampleMeshMultiLOD, selectObjectLOD, writeWorldTokens } = await import('/src/radiant/patchSampler.ts');
    const parsed = await new GLTFLoader().parseAsync(Uint8Array.from(atob(b64), c => c.charCodeAt(0)).buffer, '');
    const room = parsed.scene;
    room.updateMatrixWorld(true);
    const bounds = new T.Box3().setFromObject(room, true);
    const center = bounds.getCenter(new T.Vector3());
    const extent = bounds.getSize(new T.Vector3());
    const scale = 6 / Math.max(extent.x, extent.y, extent.z);
    const matched = variant === 'matched32';
    // Unit and light-strength normalization follow the prior Jolteon experiment.
    room.position.copy(center).multiplyScalar(-scale);
    room.scale.setScalar(scale);
    const root = new T.Group();
    root.add(room);
    if (matched) root.rotation.x = Math.PI / 2;
    root.updateMatrixWorld(true);
    const camera = new T.PerspectiveCamera();
    parsed.cameras[0].getWorldPosition(camera.position);
    const meshes = [];
    room.traverse(mesh => { if (mesh.isMesh) meshes.push(mesh); });
    const ranges = [];
    const items = meshes.map((mesh, i) => {
      const { meshes: meshIndex } = parsed.parser.associations.get(mesh);
      const name = parsed.parser.json.meshes[meshIndex].name;
      const item = sampleMeshMultiLOD(mesh, i, 5, 0.45);
      const emitter = item.emission.some(v => v > 0);
      return { name, mesh, item, emitter };
    });
    const strength = Math.max(1, ...items.flatMap(({ item }) => item.emission.map(v => v / 12)));
    let count = 0;
    for (const { name, mesh, item, emitter } of items) {
      item.materialOverride = { emission: item.emission.map(v => v / strength) };
      if (matched && !emitter) item.materialOverride.roughness = 1;
      for (let pass = 0; pass < 2; pass++) {
        item.activeLod = selectObjectLOD(item, camera, variant === 'auto' ? 'auto' : 'fixed32', emitter);
        item.patches = item.lods[item.activeLod];
      }
      item.patchStart = count;
      ranges.push({ name, material: mesh.material.name, objectId: item.objectId, patchStart: count, patchCount: item.patches.length });
      count += item.patches.length;
    }
    const lamp = items.find(x => x.emitter);
    if (!lamp || items.length !== 6) throw Error('Unexpected Cornell geometry');
    const lampX = lamp.mesh.position.x;
    const tokens = new Float32Array(count * 21);
    function update(offset) {
      lamp.mesh.position.x = lampX + offset;
      for (const { item } of items) writeWorldTokens(item, tokens, item.patchStart);
    }
    update(0);
    const packed = [];
    const toNative = p => matched ? p : [p[0], -p[2], p[1]];
    const nativeCenter = [center.x, -center.z, center.y];
    for (let i = 0; i < count; i++) {
      const v = j => toNative(Array.from(tokens.subarray(i * 21 + j, i * 21 + j + 3)));
      const pos = v(0).map((x, j) => x / scale + nativeCenter[j]);
      const area = tokens[i * 21 + 12];
      packed.push(...pos, 1 / (3 * Math.max(area / Math.PI, .16 ** 2) + .06),
        ...v(9), scale, ...v(3), 0, ...v(6), 0, ...Array(16).fill(0));
    }
    const bench = window.__RADIANT_BENCH__;
    bench.setStemCache(true);
    window.moving = { update, tokens, ranges, count, engine: bench.engine };
    return { packed, ranges, strength, scale, center: center.toArray(), tokens: Array.from(tokens) };
  }, { b64: readFileSync(glb).toString('base64'), variant });
  const { packed, tokens, ranges, strength, ...meta } = init;
  const binary = values => Buffer.from(Float32Array.from(values).buffer);
  writeFileSync(resolve(dir, 'packed.f32'), binary(packed));
  writeFileSync(resolve(dir, 'tokens.f32'), binary(tokens));
  writeFileSync(resolve(dir, 'strength.txt'), String(strength));
  writeFileSync(resolve(dir, 'groups.tsv'), ranges.map(r => [r.name, r.material, r.patchStart, r.patchCount].join('\t')).join('\n'));
  writeFileSync(resolve(dir, 'sampler.json'), JSON.stringify({ variant, ranges, strength, ...meta, adapter }, null, 2));
  console.log(variant, ranges.map(r => [r.name, r.patchCount]));
  native = spawn(resolve(output, 'build/target/release/examples/moving'), [glb, dir], { stdio: ['pipe', 'pipe', 'inherit'] });
  lines = createInterface({ input: native.stdout })[Symbol.asyncIterator]();
  if ((await lines.next()).value !== 'ready') throw Error('Renderer initialization failed');
  const result = await h.page.evaluate(async variant => {
    const { engine, update, tokens, ranges, count } = window.moving;
    const infer = () => engine.inferTokens(tokens, false, true, ranges, 3);
    async function render(offset, on, reset, capture, sh) {
      const buf = new ArrayBuffer(12 + (on ? count * 48 : 0));
      const dv = new DataView(buf);
      dv.setFloat32(0, offset, true);
      dv.setUint32(4, Number(on) + 2 * Number(reset), true);
      dv.setUint32(8, capture, true);
      if (on) new Float32Array(buf, 12).set(sh);
      const r = await fetch('/moving-frame', { method: 'POST', body: buf });
      const msg = await r.text();
      if (!r.ok) throw Error(msg);
      const times = msg.split(' ').map(Number);
      if (times.length !== 2 || !times.every(Number.isFinite)) throw Error(msg);
      return times;
    }
    update(0);
    const staticSH = await infer();
    if (staticSH.length !== count * 12 || !staticSH.every(Number.isFinite)) throw Error('Invalid SH buffer');
    for (const on of [false, true]) {
      for (let i=0;i<80;i++) await render(0,on,i===0,i===79 ? 1+Number(on) : 0,staticSH);
    }
    const rows = [];
    const evidence = [];
    if (variant === 'auto') {
      for (const [block,on] of [false,true,true,false,true,false,false,true].entries()) {
        for (let i=0;i<80;i++) {
          // One full sinusoidal sweep in every 64 measured frames; endpoints lie inside the room.
          const dx = Math.fround(120 * Math.sin((i-16)*2*Math.PI/64));
          const start = performance.now();
          let sh;
          if (on) { update(dx); sh = await infer(); }
          const inferMs = performance.now()-start;
          const [nativeUpdate,nativeTotal] = await render(dx,on,i===0,0,sh);
          const total = performance.now()-start;
          if (i>=16) rows.push({block,frame:i-16,on,dx,total,inferMs,nativeUpdate,nativeTotal});
          if (on && block===1 && (i===32 || i===64)) evidence.push({dx,sh:Array.from(sh),tokens:Array.from(tokens)});
        }
      }
      // Independently capture the same moving frames without PNG encoding in the timed samples.
      for (const on of [false,true]) {
        for (let i=0;i<80;i++) {
          const dx = Math.fround(120*Math.sin((i-16)*2*Math.PI/64));
          let sh;
          if(on){update(dx);sh=await infer();}
          const id=i===32 ? 3 : i===64 ? 5 : 0;
          await render(dx,on,i===0,id ? id+Number(on) : 0,sh);
        }
      }
    }
    return { rows, evidence, staticSH:Array.from(staticSH) };
  }, variant);
  writeFileSync(resolve(dir,'frames.json'),JSON.stringify(result.rows));
  writeFileSync(resolve(dir,'motion-evidence.json'),JSON.stringify(result.evidence));
  writeFileSync(resolve(dir,'static-sh.f32'),binary(result.staticSH));
  if (h.pageErrors.length || h.consoleErrors.length) throw Error([...h.pageErrors,...h.consoleErrors].join('\n'));
  native.stdin.end();
  if ((await once(native,'exit'))[0] !== 0) throw Error('Native renderer failed');
} finally {
  if (native && native.exitCode === null) native.kill();
  await h.close();
}
