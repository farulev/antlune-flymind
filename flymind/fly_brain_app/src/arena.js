import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { GTAOPass } from 'three/addons/postprocessing/GTAOPass.js';
import { loadCuticleDetail } from './fly-appearance.js';
import { loadBlenderFly, createBlenderFly, loadArenaDetail, blenderOutput } from './fly-blender.js';
import { ArenaBatches } from './arena-batches.js';
import { RenderResolution } from './render-resolution.js';
import { loadNeurons, loadGraph } from './data.js';
import { PRESETS } from './sim/world.js';
import { LifeCycleManager, stageFromAgeDays, stageLabel, STAGE_SPECS } from './lifecycle.js';
import { allocBrainMemory, MAX_FLIES } from './brainsetup.js';
import { createFlyWorker, prepareNative } from './sim/native-fly-proxy.js';
import { parseFlyVis } from './flyvis.js';
import { buildGroups } from './sim/groups.js';
import { SCAFFOLD_IDS, createScaffoldSet } from './sim/scaffold/index.js';
const BASE = import.meta.env.BASE_URL; // "/" in dev, "/fly-brain/" on GitHub Pages

const $ = s => document.querySelector(s);
const status = s => { $('#status').textContent = s; };
function showError(e) {
  console.error(e);
  status(e?.message || 'Не удалось запустить симуляцию');
  $('#loading').style.display = 'flex';
  $('#retry').hidden = false;
  $('#retry').onclick = () => location.reload();
}
const FLY_COLORS = ['#ffb347', '#5ac8fa', '#a3e635', '#f472b6', '#c084fc', '#facc15', '#fb7185', '#2dd4bf'];
const presetKey = new URLSearchParams(location.search).get('env') || 'antlune';
const PRESET = PRESETS[presetKey] || PRESETS.foraging;
// Worker-pool cap. Each fly is one worker running its own brain + MuJoCo world, so the
// practical ceiling is CPU-bound and machine-dependent: on a 16-core laptop aggregate
// throughput stops improving past ~6 flies. ?flies=N caps the pool so a slower machine can
// stay interactive. Defaults to MAX_FLIES, i.e. unchanged behaviour unless asked for, and is
// clamped there because MAX_FLIES is the designed ceiling (proxy bodies, colour cycle).
// The shared brain memory and each world's proxy bodies are both sized from FLY_CAP, so a
// lower cap also costs less memory and less per-step proxy work -- but it is fixed at load
// time and slots are never reclaimed (nothing calls worker.terminate), so this is a lifetime
// budget rather than a concurrency limit: changing it needs a page reload.
const FLY_CAP = Math.max(1, Math.floor(Number(new URLSearchParams(location.search).get('flies'))) || MAX_FLIES);
// ?vision=0 runs the flies blind: no eye raycasting (2 x 721 rays per fly per 20 ms) and no
// flyvis optic-lobe model. The ~62k optic-lobe neurons stay in the connectome and keep their
// chemical synapses -- they are simply never driven by light, so the fly navigates by smell,
// taste and touch alone. This is a behavioural change, not just an optimisation.
// Accepts the usual spellings of "off" so ?vision=false doesn't silently leave vision on.
const NO_VISION = ['0', 'false', 'off', 'no'].includes((new URLSearchParams(location.search).get('vision') || '').toLowerCase());
const env = PRESET.env();
const flies = [];          // {id, worker, group, bodies[], last, color, ready}
let flyvisMap, meta, bodymap, visual, batches, outputPass, running = true, selected = 0, tool = 'none', speed = Number($('#speed').value), brainParams;
let browserModel;
let lifecycle = null, colonySpecs = [], swarmEnabled = true, selectedSpecId = null, followSnapPending = false, animateStarted = false;

function toShared(ta) { const sab = new SharedArrayBuffer(ta.byteLength); const out = new ta.constructor(sab); out.set(ta); return out; }

// The native engine already owns the graph, physics, and visual-system weights.
// Only a browser worker needs a second copy, shared across the browser colony.
async function loadBrowserModel(data) {
  if (!crossOriginIsolated) throw new Error('Для резервной симуляции нужен SharedArrayBuffer');
  status('Загрузка коннектома для браузера…');
  const [xml, g, sz, sg, wasmBytes, fvb, fvj, fvi, nmc, reaf] = await Promise.all([
    fetch(BASE + 'body/fly_physics.xml').then(r => r.text()), fetch(BASE + 'body/gait.json').then(r => r.json()),
    fetch(BASE + 'data/neuron_size.bin').then(r => r.arrayBuffer()), fetch(BASE + 'data/ntsign.bin').then(r => r.arrayBuffer()),
    fetch(BASE + 'lif.wasm').then(r => r.arrayBuffer()),
    fetch(BASE + 'vision/flyvis.bin').then(r => r.arrayBuffer()), fetch(BASE + 'vision/flyvis.json').then(r => r.json()),
    fetch(BASE + 'vision/flyvis_inputs.json').then(r => r.json()),
    fetch(BASE + 'data/neuromod.json').then(r => r.ok ? r.json() : null).catch(() => null),
    fetch(BASE + 'data/reafference.json').then(r => r.ok ? r.json() : null).catch(() => null),
    loadGraph(data, status)]);
  // Passing null here also skips the sensoryMask that would otherwise zero these neurons'
  // incoming synapses (allocBrainMemory marks flyvis-driven neurons sensory because flyvis
  // normally replaces their input). Blind flies therefore keep an intact, wired optic lobe.
  const vision = NO_VISION ? null : { model: parseFlyVis(fvb, fvj, fvi), map: flyvisMap };
  const shared = { N: data.N, E: data.E, indptr: toShared(data.indptr), indices: toShared(data.indices), weights: toShared(data.weights), nt: toShared(data.nt),
    side: toShared(data.side), superclass: toShared(data.superclass), cls: toShared(data.cls), size: toShared(new Float32Array(sz)), sign: toShared(new Float32Array(sg)) };
  brainParams.neuromod = !!(brainParams.neuromod && nmc);
  // the fitted self-motion cancel (spec S3) rides to the reafference plugin through scaffoldParams;
  // no file = unfitted model = inert channel
  if (reaf) brainParams.scaffoldParams = { ...(brainParams.scaffoldParams || {}), reafference: { ...(brainParams.scaffoldParams?.reafference || {}), model: reaf } };
  const wasmModule = await WebAssembly.compile(wasmBytes);
  const brainMem = allocBrainMemory(data, shared.size, shared.sign, brainParams, FLY_CAP, vision);
  return { graph: shared, meta, bodymap, flyXML: xml, gait: g, brainOpts: brainParams, neuromod: nmc,
    vision: !NO_VISION, brainMem, wasmModule, flyvisMap };
}

async function loadColonyState() {
  const started = performance.now();
  while (performance.now() - started < 90000) {
    const r = await fetch('/api/flymind/state', { cache: 'no-store', signal: AbortSignal.timeout(60000) });
    if (r.status === 404 || !r.headers.get('content-type')?.includes('application/json')) return {};
    const st = await r.json();
    if (r.status !== 503 && st.status !== 'loading') {
      if (!r.ok || st.status === 'error') throw new Error(st.error || 'Не удалось загрузить колонию');
      return st;
    }
    await new Promise(resolve => setTimeout(resolve, 200));
  }
  throw new Error('Истекло время ожидания данных колонии');
}

async function main() {
  const nativeReady = prepareNative();
  const colonyState = loadColonyState().catch(error => ({ error }));
  const [data, bm, blender, levels, output, bp, fvm, detail] = await Promise.all([
    loadNeurons(status), fetch(BASE + 'data/bodymap.json').then(r => r.json()),
    loadBlenderFly(BASE, status), loadArenaDetail(BASE), blenderOutput(BASE),
    fetch(BASE + 'data/brain_params.json').then(r => r.ok ? r.json() : {}).catch(() => ({})),
    fetch(BASE + 'vision/flyvis_map.json').then(r => r.json()), loadCuticleDetail(BASE + 'body/cuticle_detail.png')]);
  meta = data.meta; bodymap = bm; flyvisMap = fvm;
  visual = createBlenderFly(blender, detail, levels); outputPass = output;
  brainParams = { ...bp, gpu: new URLSearchParams(location.search).get('gpu') !== '0' };
  // ?off=cpg,escapeGate disables scaffold plugins at load (docs/37-scaffold-ledger.md); the
  // panel checkboxes below toggle them live afterwards
  const offParam = (new URLSearchParams(location.search).get('off') || '').split(',').map(s => s.trim()).filter(Boolean);
  if (offParam.length) brainParams.scaffolds = { ...(brainParams.scaffolds || {}), ...Object.fromEntries(offParam.map(id => [id, false])) };
  status('Подготовка арены…');
  window.__data = data;
  buildBrainPanel(data);
  buildScene(data);
  buildUI();
  lifecycle = new LifeCycleManager(scene, env);
  status('Подключение коннектома и зрительной системы…');
  const [st] = await Promise.all([colonyState, nativeReady]);
  if (st.error) throw st.error;
  await initAntluneColony(st);
  $('#loading').style.display = 'none';
  window.__arena = { camera, controls, flies, env, THREE, renderer, scene, gtao, composer, metrics, resolution, batches, visual, addFly, rebuildEnv, FLY_CAP, MAX_FLIES, lifecycle };
  window.__flymind = {
    selectSpecimen: (id) => selectColonySpecimen(id),
    setSwarm: (en) => setSwarmMode(!!en, true),
    setCameraOverview: () => setOverviewCamera(),
    setCameraFollow: () => { $('#follow').checked = true; followSnapPending = true; },
    getTelemetry: () => getFullTelemetry(),
  };
  if (!animateStarted) { animateStarted = true; lastFrame=performance.now(); requestAnimationFrame(animate); }
}

// ---------------- scene ----------------
let renderer, scene, camera, controls, envGroup, raycaster, floorMesh, sun, composer, gtao, resolution;
let shadowDirty = true, lastShadow = -Infinity, shadowExtent = 0, lastBrainDraw = 0, brainDirty = true;
let brainColorFly = -1, brainColorHover = -2;
const shadowCenter = new THREE.Vector3(Infinity, Infinity, Infinity), viewPoint = new THREE.Vector3();
const viewFrustum = new THREE.Frustum(), viewProjection = new THREE.Matrix4(), flyBounds = new THREE.Sphere(new THREE.Vector3(), 0.24);
const metrics = { calls: 0, triangles: 0, renderMs: 0, shadowUpdates: 0, brainUploads: 0, brainDraws: 0 };
let brainRenderer, brainScene, brainCam, brainPts, brainAct;
function buildScene(data) {
  renderer = new THREE.WebGLRenderer({ canvas: $('#c'), antialias: false, powerPreference: 'high-performance' });
  resolution = new RenderResolution(() => resize());
  renderer.setPixelRatio(resolution.ratio); renderer.setSize(innerWidth, innerHeight);
  renderer.toneMapping = THREE.NoToneMapping;
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = THREE.PCFShadowMap; renderer.shadowMap.autoUpdate = false;
  renderer.info.autoReset = false;
  scene = new THREE.Scene(); scene.background = new THREE.Color('#1d2430');
  scene.matrixAutoUpdate = false;
  const pmrem = new THREE.PMREMGenerator(renderer), room = new RoomEnvironment();
  scene.environment = pmrem.fromScene(room, 0.04, 0.1, 100, { size: 64 }).texture; scene.environmentIntensity = 0.24;
  room.dispose(); pmrem.dispose();
  camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.005, 100); camera.up.set(0, 0, 1);
  camera.position.set(-1.2, -1.6, 1.3);
  controls = new OrbitControls(camera, renderer.domElement); controls.enableDamping = true; controls.target.set(0, 0, 0.1);
  controls.minDistance = 0.16; controls.maxDistance = env.arena.radius * 5;
  scene.add(new THREE.HemisphereLight('#f4f2ed', '#514432', 0.22));
  sun = new THREE.DirectionalLight('#fff1da', 2.7); sun.position.set(3, 2, 8); sun.castShadow = true;
  sun.shadow.mapSize.set(1024, 1024); sun.shadow.bias = -0.00002; sun.shadow.normalBias = 0.0003; sun.shadow.radius = 2;
  Object.assign(sun.shadow.camera, { left: -4, right: 4, top: 4, bottom: -4, near: 0.1, far: 20 }); scene.add(sun, sun.target);
  const rim = new THREE.DirectionalLight('#f9e5c4', 0.65); rim.position.set(-3, -2, 3); scene.add(rim);
  const rt = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 0 });
  composer = new EffectComposer(renderer, rt); composer.addPass(new RenderPass(scene, camera));
  gtao = new GTAOPass(scene, camera, 1, 1);
  gtao.updateGtaoMaterial({ radius: 0.012, distanceExponent: 1.5, thickness: 0.6, scale: 1, samples: 8 });
  // Cycles already baked body/hair occlusion. Keep the ground contact shadow; skip redundant AO.
  gtao.enabled = false; composer.addPass(gtao); composer.addPass(outputPass);
  // Only solid cuticle/environment surfaces belong in AO. Films, plume overlays and subpixel hairs do not.
  const override = gtao._renderOverride, hidden = [];
  gtao._renderOverride = function (...args) {
    scene.traverseVisible(o => { if (o.isMesh && (o.isInstancedMesh || o.material.transparent)) { hidden.push(o); o.visible = false; } });
    try { return override.apply(this, args); } finally { for (const o of hidden) o.visible = true; hidden.length = 0; }
  };
  function resize() {
    camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix();
    renderer.setPixelRatio(resolution.ratio); renderer.setSize(innerWidth, innerHeight);
    composer.setPixelRatio(renderer.getPixelRatio()); composer.setSize(innerWidth, innerHeight);
    gtao.setSize(Math.ceil(innerWidth * renderer.getPixelRatio() / 2), Math.ceil(innerHeight * renderer.getPixelRatio() / 2));
    shadowDirty = true;
  }
  addEventListener('resize', () => { resolution.reset(); resize(); }); resize();
  envGroup = new THREE.Group(); scene.add(envGroup); rebuildEnv();
  batches = new ArenaBatches(scene, visual, FLY_CAP);
  raycaster = new THREE.Raycaster();
  renderer.domElement.addEventListener('pointerdown', e => { pd = [e.clientX, e.clientY]; });
  renderer.domElement.addEventListener('pointerup', e => { if (pd && Math.hypot(e.clientX - pd[0], e.clientY - pd[1]) < 4) onClick(e); });
  // brain inset: soma point cloud colored by activity of the selected fly
  const bw = $('#brain').clientWidth || 358, bh = $('#brain').clientHeight || 220;
  brainRenderer = new THREE.WebGLRenderer({ canvas: $('#brain'), antialias: false, alpha: true }); brainRenderer.setPixelRatio(Math.min(devicePixelRatio, 1.5));
  brainRenderer.setSize(bw, bh, false);
  brainScene = new THREE.Scene(); brainCam = new THREE.PerspectiveCamera(40, bw / bh, 1, 20000);
  const pos = new Float32Array(data.N * 3), col = new Float32Array(data.N * 3); const c = new THREE.Vector3(); let n = 0;
  for (let i = 0; i < data.N; i++) { const x = data.soma[i * 3]; if (!Number.isFinite(x)) { pos[i * 3] = 1e6; continue; } pos[i * 3] = x * 8e-3; pos[i * 3 + 1] = data.soma[i * 3 + 1] * 8e-3; pos[i * 3 + 2] = data.soma[i * 3 + 2] * 8e-3; c.x += pos[i * 3]; c.y += pos[i * 3 + 1]; c.z += pos[i * 3 + 2]; n++; }
  c.divideScalar(n); for (let i = 0; i < data.N; i++) { pos[i * 3] -= c.x; pos[i * 3 + 1] -= c.y; pos[i * 3 + 2] -= c.z; col[i * 3] = col[i * 3 + 1] = col[i * 3 + 2] = 0.12; }
  const bg = new THREE.BufferGeometry(); bg.setAttribute('position', new THREE.BufferAttribute(pos, 3)); bg.setAttribute('color', new THREE.BufferAttribute(col, 3).setUsage(THREE.DynamicDrawUsage));
  brainPts = new THREE.Points(bg, new THREE.PointsMaterial({ size: 1.3, sizeAttenuation: false, vertexColors: true, transparent: true, opacity: 0.85, depthWrite: false }));
  brainPts.rotation.x = Math.PI; brainScene.add(brainPts);
  hlPts = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ size: 7, sizeAttenuation: false, transparent: true, opacity: 1, depthWrite: false, depthTest: false }));
  hlPts.visible = false; brainScene.add(hlPts);
  brainCam.position.set(0, 0, 1050); brainCam.lookAt(0, 0, 0); brainAct = new Float32Array(data.N);
}
let pd = null;
function discMesh(r, color, opacity = 1, z = 0.0015) { const m = new THREE.Mesh(new THREE.CircleGeometry(r, 48), new THREE.MeshStandardMaterial({ color, transparent: opacity < 1, opacity, roughness: 0.8 })); m.position.z = z; m.receiveShadow = true; return m; }
function buildDishMesh(r, kind, amount) {
  const g = new THREE.Group();
  // Shallow transparent glass petri dish rim
  const rimMat = new THREE.MeshStandardMaterial({ color: '#d8e8f2', transparent: true, opacity: 0.42, roughness: 0.12, metalness: 0.1, side: THREE.DoubleSide });
  const rim = new THREE.Mesh(new THREE.CylinderGeometry(r + 0.03, r + 0.03, 0.045, 48, 1, true), rimMat);
  rim.rotation.x = Math.PI / 2;
  rim.position.z = 0.0225;
  g.add(rim);
  const ring = new THREE.Mesh(new THREE.RingGeometry(r, r + 0.032, 48), new THREE.MeshStandardMaterial({ color: '#eef6fc', transparent: true, opacity: 0.55, roughness: 0.1 }));
  ring.position.z = 0.046;
  g.add(ring);
  // Dish base
  const base = new THREE.Mesh(new THREE.CircleGeometry(r + 0.028, 48), new THREE.MeshStandardMaterial({ color: '#c8d6df', transparent: true, opacity: 0.25, roughness: 0.2 }));
  base.position.z = 0.002;
  g.add(base);
  // Fill: amber sugar-yeast gel for food, clear cyan water meniscus for water
  const fillLevel = Math.max(0.15, Math.min(1, (amount ?? 10) / 10));
  const fillColor = kind === 'water' ? '#58c4e8' : '#e5b03e';
  const fillOpacity = kind === 'water' ? (0.38 + 0.32 * fillLevel) : (0.55 + 0.40 * fillLevel);
  const fill = new THREE.Mesh(
    new THREE.CylinderGeometry(r - 0.01, r - 0.01, 0.018 * fillLevel + 0.004, 48),
    new THREE.MeshStandardMaterial({ color: fillColor, transparent: true, opacity: fillOpacity, roughness: kind === 'water' ? 0.08 : 0.42, metalness: kind === 'water' ? 0.15 : 0.02 })
  );
  fill.rotation.x = Math.PI / 2;
  fill.position.z = (0.018 * fillLevel + 0.004) / 2 + 0.002;
  fill.receiveShadow = true;
  fill.userData.dishFill = true;
  g.add(fill);
  return g;
}

function rebuildEnv() {
  envGroup.traverse(o => { if (o.isMesh) { o.geometry.dispose(); o.material.map?.dispose(); o.material.dispose(); } });
  envGroup.clear(); shadowDirty = true;
  const R = env.arena.radius;
  // Natural matte laboratory agarose/acrylic substrate (no schematic checkerboard)
  const cv = document.createElement('canvas'); cv.width = cv.height = 256; const cx = cv.getContext('2d');
  cx.fillStyle = '#ddd6c7'; cx.fillRect(0, 0, 256, 256);
  for (let k = 0; k < 4800; k++) {
    const x = (k * 73) % 256, y = ((k * 137) + ((k >> 3) * 19)) % 256;
    cx.fillStyle = (k & 1) ? 'rgba(115,105,88,0.06)' : 'rgba(255,252,245,0.08)';
    cx.fillRect(x, y, 2, 2);
  }
  const tex = new THREE.CanvasTexture(cv); tex.wrapS = tex.wrapT = THREE.RepeatWrapping; tex.repeat.set(6, 6);
  tex.anisotropy = Math.min(8, renderer.capabilities.getMaxAnisotropy()); tex.colorSpace = THREE.SRGBColorSpace;
  floorMesh = new THREE.Mesh(new THREE.CircleGeometry(R + 0.06, 96), new THREE.MeshStandardMaterial({ map: tex, roughness: 0.88, metalness: 0.02 }));
  floorMesh.receiveShadow = true; envGroup.add(floorMesh);
  const bench = new THREE.Mesh(new THREE.RingGeometry(R + 0.06, R + 7.5, 96), new THREE.MeshStandardMaterial({ color: '#2b3340', roughness: 0.82, metalness: 0.05 }));
  bench.position.z = -0.008; bench.receiveShadow = true; envGroup.add(bench);
  for (const o of (env.obstacles || [])) {
    const om = new THREE.Mesh(new THREE.BoxGeometry(o.sx * 2, o.sy * 2, o.sz), new THREE.MeshStandardMaterial({ color: '#9ec5df', transparent: true, opacity: 0.42, roughness: 0.15, metalness: 0.08 }));
    om.position.set(o.x, o.y, o.sz / 2); om.castShadow = true; om.receiveShadow = true; envGroup.add(om);
  }
  for (const h of (env.hazards || [])) {
    const hm = new THREE.Mesh(new THREE.CircleGeometry(h.r, 48), new THREE.MeshStandardMaterial({ color: '#ef4444', transparent: true, opacity: 0.24, roughness: 0.6 }));
    hm.position.set(h.x, h.y, 0.003); envGroup.add(hm);
    const hr = new THREE.Mesh(new THREE.RingGeometry(h.r - 0.025, h.r, 48), new THREE.MeshBasicMaterial({ color: '#f87171', transparent: true, opacity: 0.7 }));
    hr.position.set(h.x, h.y, 0.004); envGroup.add(hr);
  }

  // Opaque visually contrasting laboratory arena wall (matches FlyVis raycast bands, low profile so camera sees inside clearly)
  const wallCanvas = document.createElement('canvas');
  wallCanvas.width = 512; wallCanvas.height = 64;
  const wctx = wallCanvas.getContext('2d');
  for (let s = 0; s < 24; s++) {
    wctx.fillStyle = (s & 1) ? '#cfd4d8' : '#262d36';
    wctx.fillRect(Math.floor(s * 512 / 24), 0, Math.ceil(512 / 24) + 1, 64);
  }
  wctx.fillStyle = 'rgba(0,0,0,0.18)'; wctx.fillRect(0, 56, 512, 8);
  const wallTex = new THREE.CanvasTexture(wallCanvas);
  wallTex.colorSpace = THREE.SRGBColorSpace;
  wallTex.wrapS = THREE.RepeatWrapping; wallTex.wrapT = THREE.ClampToEdgeWrapping;
  const innerWallMat = new THREE.MeshStandardMaterial({ map: wallTex, roughness: 0.72, metalness: 0.05, side: THREE.BackSide });
  const outerWallMat = new THREE.MeshStandardMaterial({ color: '#39414c', roughness: 0.55, metalness: 0.12, side: THREE.FrontSide });
  const visWallH = Math.min(env.arena.wallHeight, 0.52);
  const innerWall = new THREE.Mesh(new THREE.CylinderGeometry(R + 0.03, R + 0.03, visWallH, 96, 1, true), innerWallMat);
  innerWall.rotation.x = Math.PI / 2; innerWall.position.z = visWallH / 2; envGroup.add(innerWall);
  const outerWall = new THREE.Mesh(new THREE.CylinderGeometry(R + 0.06, R + 0.06, visWallH, 96, 1, true), outerWallMat);
  outerWall.rotation.x = Math.PI / 2; outerWall.position.z = visWallH / 2; envGroup.add(outerWall);
  const rimMat = new THREE.MeshStandardMaterial({ color: '#56606e', roughness: 0.45, metalness: 0.2 });
  for (const rz of [0.008, visWallH]) {
    const rim = new THREE.Mesh(new THREE.TorusGeometry(R + 0.045, 0.018, 10, 96), rimMat);
    rim.position.z = rz; envGroup.add(rim);
  }

  // ONLY food and water dishes (no obstacles, no bitter patches, no heat hazards)
  for (const f of env.food) {
    const dish = buildDishMesh(f.r, f.kind || 'food', f.amount);
    dish.position.set(f.x, f.y, 0);
    dish.userData.food = f;
    envGroup.add(dish);
  }
}
function buildFlyMesh(color, sex) {
  const appearance = visual.instantiate(sex);
  // Fine ground marker leaves the legs and contact shadow readable at macro scale.
  const ring = new THREE.Mesh(new THREE.RingGeometry(0.175, 0.177, 64), new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.6, depthWrite: false }));
  scene.add(ring);
  return { ...appearance, ring };
}

// One instanced draw per wing film across the sampled beat cycle. Poses are thorax-local and immutable.
const blurMaterial = new THREE.MeshStandardMaterial({ color: '#c0c7ce', transparent: true, opacity: 0.16, depthWrite: false, side: THREE.DoubleSide, roughness: 0.35 });
blurMaterial.forceSinglePass = true;
function buildWingBlur(f, poses) {
  if (!poses) return;
  const matrix = new THREE.Matrix4(), position = new THREE.Vector3(), rotation = new THREE.Quaternion(), scale = new THREE.Vector3(1, 1, 1);
  f.wingBlur = ['left', 'right'].map(sd => {
    const src = f.bodies[`wing_${sd}`]; if (!src || !poses[sd]?.length) return null;
    const film = f.meshes.find(m => m.name === `wing_${sd}_membrane`);
    if (!film) return null;
    const blur = new THREE.InstancedMesh(film.userData.low, blurMaterial, poses[sd].length);
    poses[sd].forEach((p, k) => { position.set(p[0], p[1], p[2]); rotation.set(p[4], p[5], p[6], p[3]); blur.setMatrixAt(k, matrix.compose(position, rotation, scale)); });
    blur.computeBoundingSphere(); blur.visible = false; blur.renderOrder = 2; f.bodies.thorax.add(blur);
    return { src, blur };
  });
}
function updateWingBlur(f, s) {
  if (!f.wingBlur) return;
  for (const w of f.wingBlur) if (w) { w.src.visible = !s.flying; w.blur.visible = !!s.flying; }
}

// ---------------- flies ----------------
let nextId = 0;
async function addFly(pos, yaw, sex = 'm', metaInfo = {}) {
  // No artificial fly-count cap: WebGPU allocates per-fly GPU buffers dynamically
  const id = nextId++; const slot = freeSlots.length ? freeSlots.pop() : (flies.length % FLY_CAP); const color = FLY_COLORS[id % FLY_COLORS.length];
  const worker = createFlyWorker();
  const f = { id, slot, worker, color, sex, specimenId: metaInfo.id || ('fly_auto_' + id), name: metaInfo.name || ('Муха #' + id), brainTier: metaInfo.brain_tier || 'bio_138k', activeInArena: true, ready: false, last: null, prev: null, stats: {}, ...buildFlyMesh(color, sex) };
  f.group.visible = false; scene.add(f.group); flies.push(f); batches.add(f);
  const init = { type: 'init', id, env, pos, yaw, nProxies: 12, mode: $('#mode').value, sex,
    brainTier: f.brainTier, ageDays: metaInfo.age_days ?? 10.0, vitality: metaInfo.vitality ?? 1.0, agingSpeed: Number($('#agingSpeedSel')?.value || 1) };
  try {
    if (!worker.native) {
      browserModel ??= loadBrowserModel(window.__data);
      Object.assign(init, await browserModel, { slot });
    }
    status(worker.native ? 'Инициализация физики MuJoCo и мозга на CUDA…' : 'Запуск резервного движка в браузере…');
    await new Promise((resolve, reject) => {
      const timer = setTimeout(() => reject(new Error('Движок не ответил при запуске мухи')), 60000);
      f.onReady = () => { clearTimeout(timer); resolve(); };
      worker.onerror = e => { clearTimeout(timer); if (f.ready) showError(e); else reject(e); };
      worker.onmessage = e => onWorker(f, e.data);
      worker.postMessage(init);
    });
  } catch (e) {
    worker.terminate(); showError(e); throw e;
  }
  worker.postMessage({ type: 'speed', speed });
  if (running) worker.postMessage({ type: 'run' });
  renderFlyList();
  return f;
}
function onWorker(f, m) {
  if (m.type === 'ready') { f.native = !!m.native; f.bodyNames = m.bodyNames; f.bodyGroups = m.bodyNames.map(n => f.bodies[n] || null); buildWingBlur(f, m.wingPoses); }
  else if (m.type === 'pose') {
    f.prev = f.last; f.last = m; shadowDirty = true; if (!f.ready) { f.ready = true; f.group.visible = true; f.onReady?.(); }
    f.backend = f.native ? 'CUDA · MuJoCo' : (m.gpuBrain ? 'WebGPU · MuJoCo WASM' : 'WASM · MuJoCo');
    const received = performance.now(); f.poseInterval = f.recvAt ? Math.max(16, Math.min(100, received-f.recvAt)) : 1000/30; f.recvAt = received;
    m.foodEaten?.forEach((d, k) => { if (d > 0 && env.food[k]) { env.food[k].amount = Math.max(0, env.food[k].amount - d); foodDirty = true; } });
    if (f.id === selected && (f.prev?.takeoffPending !== m.takeoffPending || f.prev?.flying !== m.flying)) renderFlyList();
    broadcastOthers();
  } else if (m.type === 'activity' && f.id === selected && (f.activityTime !== m.t || histFly !== f.id)) {
    f.activityTime = m.t; brainAct.set(m.trace); brainDirty = true; onActivity(f, m);
  }
}
let foodDirty = false, lastOthers = 0;
function broadcastOthers() {
  const now = performance.now(); if (now - lastOthers < 1000 / 30) return; lastOthers = now;
  const adultPoses = flies.filter(o => o.activeInArena !== false && o.last && o.last.alive !== false).map(o => ({ id:o.id, x:o.last.pos[0], y:o.last.pos[1], z:o.last.pos[2], yaw:o.last.yaw, sex:o.sex }));
  const lcPoses = lifecycle ? lifecycle.getProxyList() : [];
  const poses = [...adultPoses, ...lcPoses];
  // Clear old proxies once after removing the last neighbour.
  if (poses.length === 1 && flies.length === 1 && !flies[0].hasPeers) return;
  for (const f of flies) f.hasPeers = poses.length > 1;
  for (const f of flies) if (f.ready) f.worker.postMessage({ type:'others', others:poses.filter(o => o.id !== f.id) });
}
function syncEnv() { for (const f of flies) if (f.ready) f.worker.postMessage({ type: 'env', env }); }

// ---------------- UI ----------------
function buildUI() {
  $('#play').onclick = () => { running = !running; for (const f of flies) if (f.activeInArena !== false) f.worker.postMessage({ type: running ? 'run' : 'pause' }); $('#play').textContent = running ? '|| Пауза' : '> Запуск'; };
  $('#addFly').onclick = async () => { const a = Math.random() * Math.PI * 2, r = 0.4 + Math.random() * env.arena.radius * 0.5; const sp = { id: 'fly_m_' + (Date.now()%100000), name: 'Самец #' + (colonySpecs.length+1), sex: 'male', age_days: 10.0, brain_tier: $('#brainTier')?.value || 'bio_138k' }; colonySpecs.push(sp); const f = await addFly([r*Math.cos(a), r*Math.sin(a)], Math.random()*6.28, 'm', sp); if (f) { selected = f.id; selectedSpecId = sp.id; applySwarmVisibility(); renderColonyRoster(); updateSelectedCard(); } };
  $('#addFemale').onclick = async () => { const a = Math.random() * Math.PI * 2, r = 0.4 + Math.random() * env.arena.radius * 0.5; const sp = { id: 'fly_f_' + (Date.now()%100000), name: 'Самка #' + (colonySpecs.length+1), sex: 'female', age_days: 10.0, brain_tier: $('#brainTier')?.value || 'bio_138k' }; colonySpecs.push(sp); const f = await addFly([r*Math.cos(a), r*Math.sin(a)], Math.random()*6.28, 'f', sp); if (f) { selected = f.id; selectedSpecId = sp.id; applySwarmVisibility(); renderColonyRoster(); updateSelectedCard(); } };
  const setSpeed = () => {
    const unlimited = $('#unlimited').checked;
    $('#speed').disabled = unlimited;
    speed = unlimited ? 0 : Number($('#speed').value);
    $('#speedv').textContent = unlimited ? 'макс.' : speed.toFixed(2) + '×';
    for (const f of flies) if (f.ready) f.worker.postMessage({ type: 'speed', speed });
  };
  $('#speed').oninput = $('#unlimited').onchange = setSpeed;
  setSpeed();
  $('#preset').innerHTML = Object.entries(PRESETS).map(([k, p]) => `<option value="${k}" ${k === presetKey ? 'selected' : ''}>${p.label}</option>`).join('');
  $('#preset').onchange = e => { location.search = '?env=' + e.target.value; };
  $('#mode').onchange = e => { for (const f of flies) f.worker.postMessage({ type: 'mode', mode: e.target.value }); };
  document.querySelectorAll('.tools button').forEach(b => b.onclick = () => { tool = b.dataset.tool; document.querySelectorAll('.tools button').forEach(x => x.classList.toggle('on', x === b)); });
  setupFolds();
  setInterval(() => { const f = flies.find(x => x.id === selected); if (!document.hidden && f?.ready && !$('#brainpanel').classList.contains('folded')) f.worker.postMessage({ type: 'activity' }); }, 120);
  $('#wind').oninput = e => { const v = +e.target.value; $('#windv').textContent = v; env.wind = [v, 0]; syncEnv(); };
  $('#light').oninput = e => { env.light.sky = +e.target.value; scene.background = new THREE.Color().setHSL(0.6, 0.3, 0.02 + 0.05 * env.light.sky); syncEnv(); };
  $('#threat').onclick = () => launchThreat();
  $('#takeoff').onclick = () => flies.find(x => x.id === selected)?.worker.postMessage({ type: 'takeoff' });
  buildScaffoldUI();
  setInterval(() => { if (foodDirty) { foodDirty = false; syncEnv(); envGroup.children.forEach(m => { if (m.userData.food) m.traverse(c => { if (c.userData?.dishFill && c.material) c.material.opacity = 0.35 + 0.55 * Math.min(1, m.userData.food.amount / 10); }); }); } renderFlyList(); }, 500);
}
// Scaffold toggles: one checkbox per registered plugin (src/sim/scaffold/). Unchecking posts a new
// config to every fly's worker (FlyAgent.setScaffolds); new flies inherit via brainParams.scaffolds.
function buildScaffoldUI() {
  const box = $('#scaffolds'); if (!box) return;
  const titles = Object.fromEntries(SCAFFOLD_IDS.map(id => [id, createScaffoldSet()[id].title]));
  const state = () => Object.fromEntries(SCAFFOLD_IDS.map(id => [id, brainParams.scaffolds?.[id] !== false]));
  box.innerHTML = SCAFFOLD_IDS.map(id =>
    `<label class="scf" title="${titles[id]}"><input type="checkbox" data-scf="${id}" ${brainParams.scaffolds?.[id] === false ? '' : 'checked'}> ${id}</label>`).join('');
  box.querySelectorAll('input').forEach(cb => cb.onchange = () => {
    brainParams.scaffolds = { ...(brainParams.scaffolds || {}), [cb.dataset.scf]: cb.checked };
    const cfg = state();
    for (const f of flies) if (f.ready) f.worker.postMessage({ type: 'scaffolds', scaffolds: cfg });
  });
}
function onClick(e) {
  const m = new THREE.Vector2(e.clientX / innerWidth * 2 - 1, -(e.clientY / innerHeight) * 2 + 1); raycaster.setFromCamera(m, camera);
  // select a fly?
  for (const f of flies) { const hit = raycaster.intersectObjects(f.meshes.filter(m => m.parent?.visible), false); if (hit.length) { selected = f.id; selectedSpecId = f.specimenId; applySwarmVisibility(); renderColonyRoster(); renderFlyList(); updateSelectedCard(); zoomToSelected(); return; } }
  if (tool === 'none') return;
  const hit = raycaster.intersectObject(floorMesh); if (!hit.length) return; const p = hit[0].point;
  if (tool === 'food') { env.food.push({ x: p.x, y: p.y, r: 0.25, sugar: 1, bitter: 0, water: 0.2, amount: 5 }); env.odors.push({ x: p.x, y: p.y, odor: 'vinegar', strength: 0.8, sigma: 0.7 }); }
  if (tool === 'odor') env.odors.push({ x: p.x, y: p.y, odor: 'vinegar', strength: 1, sigma: 0.9 });
  if (tool === 'co2') env.odors.push({ x: p.x, y: p.y, odor: 'co2', strength: 1, sigma: 0.8 });
  if (tool === 'bitter') env.bitterPatches.push({ x: p.x, y: p.y, r: 0.25, bitter: 1 });
  if (tool === 'hazard') env.hazards.push({ x: p.x, y: p.y, r: 0.3, heat: 1 });
  if (tool === 'obstacle') { alert('Obstacles change the physics world; they apply to flies added after this point.'); env.obstacles.push({ type: 'box', x: p.x, y: p.y, sx: 0.2, sy: 0.2, sz: 0.3 }); }
  rebuildEnv(); syncEnv();
}
function renderFlyList() {
  $('#nfly').textContent = String(flies.filter(f => f.activeInArena !== false).length + (lifecycle ? [...lifecycle.items.values()].filter(e => e.visible).length : 0));
  $('#flies').innerHTML = flies.map(f => { const s = f.last || {}; const e = s.energy ?? 0, h = s.health ?? 1;
    return `<div class="fly ${f.id === selected ? 'sel' : ''}" data-id="${f.id}"><i class="dot" style="background:${f.color}"></i>
      <div>${f.sex === 'f' ? '♀' : '♂'} fly ${f.id} <span style="color:var(--acc)">${s.behavior || ''}</span><div class="bar"><i style="width:${e * 100}%;background:#f2c14e"></i></div><div class="bar"><i style="width:${h * 100}%;background:#4ade80"></i></div></div>
      <span style="color:var(--dim)">${s.t ? (s.t / 1000).toFixed(1) + 's' : '…'}</span></div>`; }).join('');
  $('#flies').querySelectorAll('.fly').forEach(el => el.onclick = () => { selected = +el.dataset.id; renderFlyList(); });
  const f = flies.find(x => x.id === selected); $('#selsec').hidden = !f;
  $('#takeoff').textContent = f?.last?.takeoffPending ? (running ? 'Взлёт в очереди' : 'Взлёт в очереди (нажмите Запуск)') : 'Взлёт (DN)';
  $('#takeoff').disabled = !f?.ready || f.last?.flying || f.last?.alive === false;
  if (f?.last) { const s = f.last, c = s.cmd || {};
    $('#sel').innerHTML = `<div class="kv"><span>behaviour</span><span style="color:var(--acc)">${s.behavior || ''}</span><span>energy</span><span>${(s.energy * 100).toFixed(0)}%</span><span>health</span><span>${(s.health * 100).toFixed(0)}%</span>
      <span>food eaten</span><span>${(s.eaten * 1000).toFixed(1)} mg·eq</span><span>distance travelled</span><span>${(s.dist || 0).toFixed(1)} cm</span><span>takeoffs / flights</span><span>${s.jumps || 0} / ${s.flights || 0}</span><span>endogenous state</span><span>${s.drive || '-'}</span>${s.nm ? `<span>AKH / insulin</span><span>${s.nm.akh.toFixed(2)} / ${s.nm.dilp.toFixed(2)}</span><span>octopamine (AKHR neurons)</span><span>${s.nm.oa.toFixed(1)} Hz, arousal ${(s.nm.arousal * 100).toFixed(0)}%</span>` : ''}<span>walk drive (BDN2/oDN1/P9)</span><span>${(c.drive || 0).toFixed(0)} Hz</span>
      <span>backward (MDN)</span><span>${(c.back || 0).toFixed(0)} Hz</span><span>steering (DNa01/02)</span><span>${(c.turn || 0).toFixed(2)}</span>
      <span>giant fibre</span><span>${(c.escape || 0).toFixed(0)} Hz</span><span>MN9 (proboscis)</span><span>${(s.mn9 || 0).toFixed(0)} Hz</span>
      <span>pharyngeal pump</span><span>${((s.feeding || 0) * 100).toFixed(0)}%</span><span>sensory neurons driven</span><span>${s.nSensory}</span></div>`; }
}

// ---------------- brain panel: what the selected fly sees, and its named neuron groups ----------------
const HIST = 150;                    // samples kept per trace (~18 s at the 120 ms poll)
let groups = [], hist = [], histFly = -1, hover = -1, hlShown = -1, hlPts = null, eyeDots = null;
// hovered group's neurons as large points over the inset (small groups vanish among 165k somas otherwise)
function showGroupInInset(j) {
  hlShown = j; hlPts.visible = j >= 0; if (j < 0) return;
  const g = groups[j], src = brainPts.geometry.attributes.position.array, pos = [];
  for (const ix of [g.L, g.R]) for (const i of ix) if (src[i * 3] < 1e5) pos.push(src[i * 3], src[i * 3 + 1], src[i * 3 + 2]);
  hlPts.geometry.dispose(); hlPts.geometry = new THREE.BufferGeometry(); hlPts.geometry.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  hlPts.material.color.set(g.color);
}
function buildBrainPanel(data) {
  groups = buildGroups(bodymap, meta.types, data.side);
  $('#groups').innerHTML = groups.map((g, j) => `<div class="g" data-j="${j}">
      <span class="name"><i style="background:${g.color}"></i>${g.label} <small>${g.L.length + g.R.length}</small><button class="q" title="what is this?">?</button></span>
      <canvas width="236" height="48"></canvas><span class="v"><b class="l">-</b><b class="r">-</b></span>
      <div class="info" hidden>${g.info}</div></div>`).join('');
  $('#groups').querySelectorAll('.g').forEach(el => {
    const j = +el.dataset.j;
    el.onmouseenter = () => { hover = j; }; el.onmouseleave = () => { hover = -1; };
    el.querySelector('.q').onclick = () => { const i = el.querySelector('.info'); i.hidden = !i.hidden; };
  });
  // eye columns: azimuth/elevation of each column's viewing direction; the front of each eye faces the middle
  const W = 168, H = 116;
  eyeDots = ['L', 'R'].map(sd => flyvisMap.eyes[sd].dirs.map(([x, y, z]) => {
    const az = Math.atan2(y, x) * 180 / Math.PI, el = Math.asin(Math.max(-1, Math.min(1, z))) * 180 / Math.PI;
    return [(sd === 'L' ? 165 - az : 10 - az) / 175 * (W - 8) + 4, (69 - el) / 129 * (H - 8) + 4];
  }));
  $('#brainpanel').hidden = false;
}
function onActivity(f, m) {
  if (histFly !== f.id) { histFly = f.id; hist = groups.map(() => [[], []]); $('#bpTitle').innerHTML = `Inside fly ${f.id} <i style="display:inline-block;width:8px;height:8px;border-radius:50%;background:${f.color}"></i>`; }
  const rows = $('#groups').children;
  // Native packets label each pair by group; WebAssembly uses a flat array of rates.
  const nativeRates = m.groups?.[0]?.key ? new Map(m.groups.map(x => [x.key, x])) : null;
  groups.forEach((g, j) => {
    const row = rows[j], v = row.querySelector('.v');
    const pair = nativeRates?.get(g.key) ?? (g.key === 'octopamine' ? nativeRates?.get('hunger') : null);
    const left = nativeRates ? pair?.L : m.groups[j * 2], right = nativeRates ? pair?.R : m.groups[j * 2 + 1];
    if (!Number.isFinite(left) || !Number.isFinite(right)) {
      v.children[0].textContent = v.children[1].textContent = '–';
      return;
    }
    const h = hist[j]; h[0].push(left); h[1].push(right); if (h[0].length > HIST) { h[0].shift(); h[1].shift(); }
    const cv = row.querySelector('canvas'), cx = cv.getContext('2d'), w = cv.width, hh = cv.height;
    const peak = Math.max(5, ...h[0], ...h[1]);
    cx.clearRect(0, 0, w, hh);
    [[h[0], '#6cb6ff'], [h[1], '#ff9f5a']].forEach(([ys, c]) => { cx.strokeStyle = c; cx.lineWidth = 2; cx.beginPath();
      ys.forEach((y, i) => { const px = w - (ys.length - 1 - i) * w / (HIST - 1), py = hh - 3 - y / peak * (hh - 6); i ? cx.lineTo(px, py) : cx.moveTo(px, py); }); cx.stroke(); });
    const fmt = (x) => x >= 100 ? x.toFixed(0) : x.toFixed(1);
    v.children[0].textContent = g.L.length ? fmt(left) + ' Hz' : '-'; v.children[1].textContent = g.R.length ? fmt(right) + ' Hz' : '-';
  });
  if (m.eyes) ['#eyeL', '#eyeR'].forEach((id, s) => {
    const cx = $(id).getContext('2d'), lum = m.eyes[s], dots = eyeDots[s];
    cx.fillStyle = '#05070c'; cx.fillRect(0, 0, 168, 116);
    for (let c = 0; c < dots.length; c++) { const v = Math.round(255 * Math.min(1, lum[c])); cx.fillStyle = `rgb(${v},${v},${v})`; cx.beginPath(); cx.arc(dots[c][0], dots[c][1], 3, 0, 6.2832); cx.fill(); }
  });
  else ['#eyeL', '#eyeR'].forEach(id => {   // ?vision=0: no eyes sampled, say so rather than leave a stale frame
    const cx = $(id).getContext('2d');
    cx.fillStyle = '#05070c'; cx.fillRect(0, 0, 168, 116);
    cx.fillStyle = '#5b6472'; cx.font = '11px system-ui, sans-serif'; cx.textAlign = 'center';
    cx.fillText('vision off', 84, 62);
  });
}

// ---------------- looming threat: a dark sphere swoops toward the selected fly's head from the front-side ----------------
let threatMesh = null, threatAnim = null;
function launchThreat() {
  const f = flies.find(x => x.id === selected); if (!f?.last) return;
  const p = f.last.pos, yaw = f.last.yaw, a = yaw + 0.6;
  const start = [p[0] + 3.0 * Math.cos(a), p[1] + 3.0 * Math.sin(a), 1.6], end = [p[0] + 0.25 * Math.cos(a), p[1] + 0.25 * Math.sin(a), 0.45];
  if (!threatMesh) { threatMesh = new THREE.Mesh(new THREE.SphereGeometry(0.35, 32, 16), new THREE.MeshStandardMaterial({ color: '#0d0d10', roughness: 0.6 })); threatMesh.castShadow = true; scene.add(threatMesh); }
  threatAnim = { fly: f, t0: f.last.t, start, end, dur: 700 };
}
function updateThreat() {
  if (!threatAnim) return;
  const elapsed = threatAnim.fly.last.t - threatAnim.t0;
  const u = Math.min(1, elapsed / threatAnim.dur), k = u * u;   // accelerating approach
  const pos = threatAnim.start.map((s, i) => s + (threatAnim.end[i] - s) * k);
  if (elapsed > threatAnim.dur + 600 || !flies.includes(threatAnim.fly) || !threatAnim.fly.last.alive) { threatAnim = null; env.threat = null; threatMesh.visible = false; shadowDirty = true; syncEnv(); return; }
  threatMesh.visible = true; threatMesh.position.set(...pos); env.threat = { x: pos[0], y: pos[1], z: pos[2] };
  for (const fl of flies) if (fl.ready) fl.worker.postMessage({ type: 'env', env: { threat: env.threat } });
}
// ---------------- render loop ----------------
let lastFrame = performance.now(), fpsN = 0, fpsT = 0, clockSample = null;
function updateClock(f, now) {
  const t = f?.last?.t;
  if (!clockSample || clockSample.id !== f?.id || clockSample.running !== running ||
      clockSample.speed !== speed || clockSample.backend !== f?.backend || t < clockSample.t) {
    clockSample = { id: f?.id, running, speed, backend: f?.backend, t, wall: now };
    metrics.backend = f?.backend ?? null;
    metrics.realTimeFactor = null;
    $('#backend').textContent = f?.backend || (f ? 'Подключение к движку…' : 'Нет активной взрослой мухи');
    $('#rt').textContent = running ? '–' : '0.00';
    if (t == null) $('#simt').textContent = '–';
  }
  if (t == null) return;
  if (t !== metrics.simMs) {
    metrics.simMs = t;
    $('#simt').textContent = (t / 1000).toFixed(2);
  }
  const elapsed = now - clockSample.wall;
  if (running && elapsed >= 1000) {
    metrics.realTimeFactor = (t - clockSample.t) / elapsed;
    $('#rt').textContent = metrics.realTimeFactor.toFixed(2);
    clockSample.t = t; clockSample.wall = now;
  }
}
document.addEventListener('visibilitychange', () => {
  lastFrame = performance.now(); fpsN = fpsT = 0; clockSample = null;
});
const q = new THREE.Quaternion(), previousQ = new THREE.Quaternion(), followDelta = new THREE.Vector3(), brainBase = new THREE.Color();
function updateShadows(now) {
  const extent = Math.min(env.arena.radius + 0.5, Math.max(0.35, camera.position.distanceTo(controls.target) * 0.75));
  const center = controls.target;
  // Quantise camera following to avoid constantly shifting the shadow texels.
  if (Math.abs(extent - shadowExtent) > Math.max(0.04, extent * 0.1) || center.distanceToSquared(shadowCenter) > (extent * 0.06) ** 2) {
    shadowExtent = extent; shadowCenter.copy(center);
    sun.target.position.copy(center); sun.position.copy(center).add(shadowOffset);
    Object.assign(sun.shadow.camera, { left: -extent, right: extent, top: extent, bottom: -extent });
    sun.shadow.camera.updateProjectionMatrix(); shadowDirty = true;
  }
  if (shadowDirty && now - lastShadow >= 1000 / (shareGpu ? 15 : 30)) {
    renderer.shadowMap.needsUpdate = true; shadowDirty = false; lastShadow = now; metrics.shadowUpdates++;
  }
}
const shadowOffset = new THREE.Vector3(3, 2, 8);
// CUDA shares the display adapter. Reserve time for neurons if the viewport
// cannot sustain 1x. This skips only redundant redraws, never solver steps.
let shareGpu = true, lastDisplayPolicy = 0;
function animate() {
  requestAnimationFrame(animate);
  if (document.hidden) return;
  const now = performance.now(), frameMs = now - lastFrame;
  const nativeActive = running && flies.some(f=>f.native);
  if (nativeActive && now-lastDisplayPolicy > 2400 && metrics.realTimeFactor != null) {
    const rate = metrics.realTimeFactor;
    if (rate < (speed>0 ? speed*.96 : 1.045)) shareGpu = true;
    if (rate > 1.32) shareGpu = false;
    lastDisplayPolicy = now;
  }
  if (nativeActive && shareGpu && frameMs < 29) return;
  lastFrame = now; fpsT += frameMs; fpsN++;
  if (fpsT >= 1000) { $('#fps').textContent = (1000 * fpsN / fpsT).toFixed(0); fpsN = 0; fpsT = 0; }
  for (const f of flies) {
    const s = f.last; if (!s || !f.bodyGroups) continue;
    const previous = f.prev, blend = running && previous && s.t>previous.t ? Math.min(1,(now-f.recvAt)/f.poseInterval) : 1;
    f.poseUpdated = f.drawnPose !== s || f.drawnBlend !== blend;
    if (f.poseUpdated) {
      shadowDirty = true;
      for (let b = 1; b < f.bodyGroups.length; b++) { const g = f.bodyGroups[b]; if (!g) continue;
        g.position.set(s.xpos[b * 3], s.xpos[b * 3 + 1], s.xpos[b * 3 + 2]);
        q.set(s.xquat[b * 4 + 1], s.xquat[b * 4 + 2], s.xquat[b * 4 + 3], s.xquat[b * 4]);
        if (blend<1) {
          g.position.x=previous.xpos[b*3]+(g.position.x-previous.xpos[b*3])*blend;
          g.position.y=previous.xpos[b*3+1]+(g.position.y-previous.xpos[b*3+1])*blend;
          g.position.z=previous.xpos[b*3+2]+(g.position.z-previous.xpos[b*3+2])*blend;
          previousQ.set(previous.xquat[b*4+1],previous.xquat[b*4+2],previous.xquat[b*4+3],previous.xquat[b*4]);
          q.copy(previousQ.slerp(q, blend));
        }
        g.quaternion.copy(q); g.updateMatrix();
      }
      // Keep the focus marker and camera on the same interpolated pose as the body.
      const thorax = f.bodies.thorax.position;
      f.ring.position.set(thorax.x, thorax.y, 0.003);
      updateWingBlur(f, s); f.drawnPose = s; f.drawnBlend = blend;
    }
    f.ring.visible = f.id === selected;
  }
  for (const f of flies) {
    const vis = f.ready && f.activeInArena !== false;
    f.group.visible = vis;
    if (!vis) f.ring.visible = false;
  }
  const adultPosesNow = flies.filter(o => o.activeInArena !== false && o.last).map(o => ({ x: o.last.pos[0], y: o.last.pos[1], z: o.last.pos[2] }));
  if (lifecycle) {
    // Keep immature stages on the adult simulation clock even during an unpaced run.
    const ref = flies.find(f => f.last?.alive);
    const dt = ref ? (ref.last.t - (ref.lifecycleT ?? ref.last.t)) / 1000 : frameMs * (speed || 1) / 1000;
    if (ref) ref.lifecycleT = ref.last.t;
    lifecycle.step(Math.max(0, Math.min(0.2, dt)), adultPosesNow, selectedSpecId, running);
  }

  const sf = flies.find(x => x.id === selected && x.activeInArena !== false);
  const lcSel = lifecycle && selectedSpecId ? lifecycle.getPose(selectedSpecId) : null;
  const targetPos = lcSel ? lcSel.pos : (sf?.last ? sf.bodies.thorax.position.toArray() : null);
  const desiredDist = lcSel ? lcSel.camDist : Math.max(1.05,innerHeight/840);
  if (targetPos && $('#follow').checked) {
    const tp = new THREE.Vector3(targetPos[0], targetPos[1], targetPos[2]);
    if (followSnapPending) {
      followSnapPending = false;
      controls.target.copy(tp);
      camera.position.set(tp.x - desiredDist * 0.68, tp.y - desiredDist * 0.68, tp.z + desiredDist * 0.56);
    } else {
      // A slow frame-dependent follow filter trails a fast flight by several body lengths.
      const gain = sf?.last?.flying ? 1 : 1 - Math.exp(-frameMs / 25);
      followDelta.copy(tp).sub(controls.target).multiplyScalar(gain);
      controls.target.add(followDelta);
      camera.position.add(followDelta);
    }
  }
  updateClock(sf, now);
  updateThreat(); controls.update();
  camera.updateMatrixWorld();
  viewFrustum.setFromProjectionMatrix(viewProjection.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse));
  let largest = 0;
  const projection = innerHeight / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)));
  for (const f of flies) {
    if (!f.last || f.activeInArena === false) { if (f.activeInArena === false && f.last) { f.group.visible = false; } continue; }
    flyBounds.center.copy(f.bodies.thorax.position);
    viewPoint.copy(flyBounds.center).applyMatrix4(camera.matrixWorldInverse);
    const pixels = viewPoint.z < 0 && viewFrustum.intersectsSphere(flyBounds) ? 0.3 * projection / Math.max(0.05, -viewPoint.z) : 0;
    largest = Math.max(largest, pixels);
    const changed = f.setDetail(pixels);
    if (changed) shadowDirty = true;
    batches.update(f, f.poseUpdated, changed);
  }
  batches.finish();
  // Share the GPU with CUDA. Adapt pixel density only; simulation steps never depend on FPS.
  resolution.update(now, largest > 85 || innerWidth * innerHeight > 1200000);
  if (threatAnim) shadowDirty = true;
  updateShadows(now);
  renderer.info.reset(); const renderStart = performance.now(); composer.render();
  metrics.renderMs = performance.now() - renderStart; metrics.calls = renderer.info.render.calls; metrics.triangles = renderer.info.render.triangles;
  // The trace arrives at ~8 Hz. Upload colours only when the trace, selection or highlight changes.
  // Rotate/draw the inset at 30 Hz independently from the main camera.
  if ($('#brainpanel').classList.contains('folded') || now - lastBrainDraw < 1000 / (nativeActive && shareGpu ? 12 : 30)) return;
  const elapsed = Math.min(0.1, (now - lastBrainDraw) / 1000); lastBrainDraw = now;
  if (brainDirty || brainColorFly !== selected || brainColorHover !== hover) {
    const col = brainPts.geometry.attributes.color, a = col.array;
    brainBase.set(sf?.color || '#888'); const dim = hover >= 0 ? 0.08 : 1;
    for (let i = 0; i < brainAct.length; i++) {
      const v = Math.min(1, brainAct[i] * 1.6);
      a[i * 3] = dim * (0.1 + v * (brainBase.r - 0.1)); a[i * 3 + 1] = dim * (0.11 + v * (brainBase.g - 0.11)); a[i * 3 + 2] = dim * (0.14 + v * (brainBase.b - 0.14));
    }
    col.needsUpdate = true; brainDirty = false; brainColorFly = selected; brainColorHover = hover; metrics.brainUploads++;
  }
  if (hover !== hlShown) showGroupInInset(hover);
  brainPts.rotation.y += elapsed * 0.12; hlPts.rotation.copy(brainPts.rotation); brainRenderer.render(brainScene, brainCam); metrics.brainDraws++;

}
main().catch(showError);

// side panels fold to their title bar (chevron button, or the [ and ] keys); the choice persists
function setupFolds() {
  const folds = [['#panel', '#panelFold', '[', '‹', '›', 'controls'], ['#brainpanel', '#bpFold', ']', '›', '‹', 'brain panel']];
  const apply = ([panel, btn, key, open, shut, what], folded) => {
    $(panel).classList.toggle('folded', folded); const b = $(btn);
    b.textContent = folded ? shut : open; b.title = `${folded ? 'Show' : 'Hide'} ${what} (${key})`; b.setAttribute('aria-expanded', String(!folded));
    try { localStorage.setItem(`fold${panel}`, folded ? '1' : ''); } catch {}
  };
  for (const f of folds) {
    let saved = false; try { saved = localStorage.getItem(`fold${f[0]}`) === '1'; } catch {}
    apply(f, saved);
    $(f[1]).onclick = () => apply(f, !$(f[0]).classList.contains('folded'));
  }
  addEventListener('keydown', e => {
    if (e.target.closest?.('input, select, textarea') || e.metaKey || e.ctrlKey || e.altKey) return;
    const f = folds.find(x => x[2] === e.key); if (f) apply(f, !$(f[0]).classList.contains('folded'));
  });
}


// ---------------- Antlune FlyMind Colony & Backend Sync ----------------
function setOverviewCamera() {
  $('#follow').checked = false;
  controls.target.set(0, 0, 0.12);
  camera.position.set(0, -6.2, 5.4);
  controls.update();
}

function updateSwarmButton() {
  const b = $('#swarmBtn');
  if (!b) return;
  b.textContent = swarmEnabled ? 'Рой: ВКЛ' : 'Рой: ВЫКЛ';
  b.classList.toggle('swarm-on', swarmEnabled);
  b.classList.toggle('swarm-off', !swarmEnabled);
}

function applySwarmVisibility() {
  for (const f of flies) {
    f.activeInArena = true;
    if (f.group) f.group.visible = true;
    if (f.ring) f.ring.visible = (f.id === selected);
    if (f.ready && running) f.worker.postMessage({ type: 'run' });
  }
  if (lifecycle) {
    for (const item of lifecycle.items.values()) { item.visible = true; item.group.visible = true; }
  }
  const activeCount = flies.length + (lifecycle ? lifecycle.items.size : 0);
  if ($('#nfly')) $('#nfly').textContent = String(activeCount);
  shadowDirty = true;
}
async function setSwarmMode(enabled, notifyBackend = false) {
  swarmEnabled = !!enabled;
  updateSwarmButton();
  applySwarmVisibility();
  renderColonyRoster();
  if (notifyBackend) {
    fetch('/api/flymind/swarm', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ enabled: swarmEnabled }) }).catch(() => {});
  }
}

async function selectColonySpecimen(specId) {
  const spec = colonySpecs.find(s => s.id === specId);
  if (!spec) return;
  selectedSpecId = spec.id;
  const stage = stageFromAgeDays(spec.age_days);
  if ($('#brainTier') && spec.brain_tier) $('#brainTier').value = spec.brain_tier;

  if (stage === 'adult') {
    let f = flies.find(x => x.specimenId === spec.id);
    if (!f) {
      if (true) {
        const ang = Math.random() * Math.PI * 2, r = 0.6 + Math.random() * (env.arena.radius * 0.55);
        f = await addFly([r * Math.cos(ang), r * Math.sin(ang)], Math.random() * Math.PI * 2, spec.sex === 'female' ? 'f' : 'm', spec);
      } else {
        // Reassign the oldest non-selected worker slot seamlessly to represent this colony adult
        f = flies.find(x => x.id !== selected) || flies[0];
        f.specimenId = spec.id;
        f.name = spec.name || spec.id;
        f.brainTier = spec.brain_tier || 'bio_138k';
      }
    }
    selected = f.id;
    $('#bpTitle').textContent = (f.name || ('Fly ' + f.id)) + ' (' + (f.brainTier || 'bio_138k') + ')';
  } else {
    if (lifecycle) lifecycle.syncSpecimen(spec, true);
    $('#bpTitle').textContent = (spec.name || spec.id) + ' [' + stageLabel(stage) + ']';
  }

  applySwarmVisibility();
  followSnapPending = true;
  renderColonyRoster();
  fetch('/api/specimen/select', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: spec.id }) }).catch(() => {});
}

function renderColonyRoster() {
  const box = $('#colonyList');
  if (!box) return;
  if ($('#colonyCount')) $('#colonyCount').textContent = String(colonySpecs.length);
  // Sort: pre-adult stages first so life cycle is immediately visible, then adults
  const order = { egg: 0, larva_l1: 1, larva_l2: 2, larva_l3: 3, pupa: 4, adult: 5 };
  const sorted = [...colonySpecs].sort((a, b) => (order[stageFromAgeDays(a.age_days)] ?? 5) - (order[stageFromAgeDays(b.age_days)] ?? 5));
  box.innerHTML = sorted.map(s => {
    const st = stageFromAgeDays(s.age_days);
    const isSel = s.id === selectedSpecId;
    const isPre = st !== 'adult';
    const isSent = s.brain_tier === 'sentient_1m';
    const isLiveAdult = !isPre && flies.some(f => f.specimenId === s.id && f.activeInArena !== false);
    const badgeCls = isPre ? 'colony-badge pre' : (isSent ? 'colony-badge sentient' : 'colony-badge');
    const tag = isPre ? stageLabel(st) : (isLiveAdult ? 'LIVE 165K' : 'ADULT');
    return '<div class="colony-item' + (isSel ? ' sel' : '') + '" data-sid="' + s.id + '">' +
      '<span>' + (s.name || s.id) + '</span>' +
      '<span class="colony-right"><span class="' + badgeCls + '">' + tag + '</span><button class="del-btn" data-del="' + s.id + '" title="Убрать муху">x</button></span></div>';
  }).join('');
  box.querySelectorAll('.del-btn').forEach(btn => { btn.onclick = (ev) => { ev.stopPropagation(); removeFlyById(btn.dataset.del); }; });
  box.querySelectorAll('.colony-item').forEach(el => {
    el.onclick = (ev) => { if (ev.target.dataset?.del) return; selectColonySpecimen(el.dataset.sid); zoomToSelected(); };
  });
}

function getFullTelemetry() {
  const activeAdults = flies.filter(f => f.activeInArena !== false && f.last).map(f => ({
    id: f.specimenId,
    workerId: f.id,
    name: f.name,
    sex: f.sex === 'f' ? 'female' : 'male',
    brain_tier: f.brainTier,
    stage: 'adult',
    x: +f.last.pos[0].toFixed(4),
    y: +f.last.pos[1].toFixed(4),
    z: +f.last.pos[2].toFixed(4),
    yaw: +f.last.yaw.toFixed(4),
    flying: !!f.last.flying,
    sim_t_ms: +f.last.t.toFixed(1),
  }));
  const preAdults = lifecycle ? lifecycle.exportTelemetry() : [];
  return {
    engine: 'Lulzx/fly-brain',
    backend: metrics.backend, real_time_factor: metrics.realTimeFactor,
    arena_radius_cm: env.arena.radius,
    wall_height_cm: env.arena.wallHeight,
    swarm_enabled: swarmEnabled,
    selected_id: selectedSpecId,
    colony_total: colonySpecs.length,
    active_adults: activeAdults,
    pre_adults: preAdults,
    food_dishes: env.food.map(d => ({ kind: d.kind || 'food', x: d.x, y: d.y, r: d.r, amount: +d.amount.toFixed(2) })),
  };
}

async function initAntluneColony(st) {
  wireAntluneControls();
  // Wire Antlune UI controls
  if ($('#swarmBtn')) $('#swarmBtn').onclick = () => setSwarmMode(!swarmEnabled, true);
  if ($('#camOverview')) $('#camOverview').onclick = () => setOverviewCamera();
  if ($('#refillFood')) $('#refillFood').onclick = () => {
    const fd = env.food.find(d => d.kind !== 'water');
    if (fd) { fd.amount = 10; syncEnv(); rebuildEnv(); }
    fetch('/api/flymind/feed', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ amount: 1.0, type: 'sugar' }) }).catch(() => {});
  };
  if ($('#refillWater')) $('#refillWater').onclick = () => {
    const wd = env.food.find(d => d.kind === 'water');
    if (wd) { wd.amount = 10; syncEnv(); rebuildEnv(); }
    fetch('/api/flymind/water', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ amount: 1.0 }) }).catch(() => {});
  };
  if ($('#layEgg')) $('#layEgg').onclick = async () => {
    try {
      const r = await fetch('/api/specimen/create', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ mode: 'biology', sex: Math.random() < 0.5 ? 'female' : 'male', age_days: 0.1 }) });
      const j = await r.json();
      if (j.ok && j.specimen) {
        colonySpecs.push(j.specimen);
        lifecycle.syncSpecimen(j.specimen, swarmEnabled || selectedSpecId === j.specimen.id);
        renderColonyRoster();
      }
    } catch {}
  };
  if ($('#brainTier')) $('#brainTier').onchange = e => {
    const tier = e.target.value;
    const spec = colonySpecs.find(s => s.id === selectedSpecId);
    if (spec) spec.brain_tier = tier;
    const f = flies.find(x => x.specimenId === selectedSpecId);
    if (f) { f.brainTier = tier; if (f.ready) f.worker.postMessage({ type: 'brainTier', tier }); }
    renderColonyRoster();
    fetch('/api/flymind/brain_tier', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: selectedSpecId, tier }) }).catch(() => {});
  };

  colonySpecs = Array.isArray(st.specimens) ? st.specimens : [];
  swarmEnabled = st.swarm_enabled !== false;
  selectedSpecId = st.active_id || (colonySpecs[0]?.id ?? null);

  if (!colonySpecs.length) {
    colonySpecs = [{ id: 'fly_1', name: 'Дрозофила #1', sex: 'female', age_days: 10.0, brain_tier: 'bio_138k' }];
    selectedSpecId = 'fly_1';
  }
  if (false) {
    colonySpecs = [
      { id: 'fly_1', name: 'Adult #1', sex: 'male', age_days: 10.0, brain_tier: 'bio_138k' },
      { id: 'fly_2', name: 'Adult #2', sex: 'female', age_days: 10.0, brain_tier: 'sentient_1m' },
      { id: 'egg_1', name: 'Egg #1', sex: 'female', age_days: 0.3, brain_tier: 'bio_138k' },
      { id: 'larva_1', name: 'Larva L1', sex: 'male', age_days: 1.4, brain_tier: 'bio_138k' },
      { id: 'larva_2', name: 'Larva L2', sex: 'female', age_days: 2.5, brain_tier: 'bio_138k' },
      { id: 'larva_3', name: 'Larva L3', sex: 'male', age_days: 4.1, brain_tier: 'bio_138k' },
      { id: 'pupa_1', name: 'Pupa #1', sex: 'female', age_days: 7.0, brain_tier: 'bio_138k' },
    ];
    selectedSpecId = 'fly_1';
  }

  updateSwarmButton();

  // Sync all pre-adult stages immediately on the arena floor
  const adults = [];
  for (const s of colonySpecs) {
    const st = stageFromAgeDays(s.age_days);
    if (st === 'adult') adults.push(s);
    else lifecycle.syncSpecimen(s, swarmEnabled || s.id === selectedSpecId);
  }

  // Pick up to 5 adults to run live in Lulzx/fly-brain workers (always including selected adult first!)
  const maxLiveAdults = Infinity;
  const prioritized = [];
  const selAdult = adults.find(a => a.id === selectedSpecId);
  if (selAdult) prioritized.push(selAdult);
  for (const a of adults) {
    if (prioritized.length >= maxLiveAdults) break;
    if (!prioritized.includes(a)) prioritized.push(a);
  }

  // Spawn first adult fly immediately and start animate() right away so the user sees the arena fast!
  const spawnSpots = [
    [0.0, 0.0],
    [1.15, -0.95],
    [-1.35, 0.95],
    [0.65, 1.85],
    [-1.75, -1.35],
    [2.05, 0.25],
  ];

  if (prioritized.length > 0) {
    const first = prioritized[0];
    const f0 = await addFly(spawnSpots[0], 0.4, first.sex === 'female' ? 'f' : 'm', first);
    selected = f0.id;
    if (!selectedSpecId) selectedSpecId = first.id;
    $('#bpTitle').textContent = (f0.name || 'Fly 0') + ' (' + (f0.brainTier || 'bio_138k') + ')';
    applySwarmVisibility();
    followSnapPending = true;
    renderColonyRoster();
    if (!animateStarted) { animateStarted = true; lastFrame=performance.now(); requestAnimationFrame(animate); }

    // Spawn remaining live swarm adults progressively without blocking rendering
    (async () => {
      for (let k = 1; k < prioritized.length; k++) {
        const sp = prioritized[k];
        const spot = spawnSpots[k % spawnSpots.length];
        await addFly(spot, k * 1.35, sp.sex === 'female' ? 'f' : 'm', sp);
        applySwarmVisibility();
        renderColonyRoster();
      }
    })();
  } else {
    applySwarmVisibility();
    followSnapPending = true;
    renderColonyRoster();
  }

  // Periodic telemetry sync back to flymind_service.py every 2s
  setInterval(() => {
    const tele = getFullTelemetry();
    fetch('/api/flymind/sync_engine', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(tele),
    }).catch(() => {});
  }, 2000);
}


// ==================== ANTLUNE INTERACTION, EXPERIMENTS, AGING & REPRODUCTION ====================
let grabMode = false;
let draggingDish = null;
let draggingFly = null;
const dragPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
const dragHit = new THREE.Vector3();
let activeTrial = 'none';
let trialSuccCount = 0;
let trialAvoidCount = 0;
let currentAgingSpeed = 1;
let lastMatingTime = 0;
let freeSlots = [];

function getTargetFlies() {
  const mode = $('#expTarget')?.value || 'selected';
  if (mode === 'all') return flies.filter(f => f.ready && f.activeInArena !== false);
  const f = flies.find(x => x.id === selected && x.ready);
  return f ? [f] : [];
}

function getNeuronIndices(groupKey) {
  if (!meta?.types) return [];
  const T = meta.types;
  const idx = [];
  const matchers = {
    walk: /^(P9|DNa01|DNa02|BDN2|oDN1)/,
    groom: /^(aBN|DNg07|DNg08|DNg12)/,
    court: /^(pIP10|DNp13|P1_)/,
    sugar: /^GR5a|Sugar/i,
    smell: /^(ORN_DM1|ORN_DM4|ORN_VA2)/,
    proboscis: /^MN9/,
    gf: /^GF$|^Giant/i,
  };
  const re = matchers[groupKey];
  if (groupKey === 'sugar' && bodymap?.sugar) return [...bodymap.sugar];
  if (groupKey === 'smell' && bodymap?.odor?.vinegar) return [...bodymap.odor.vinegar];
  if (groupKey === 'gf' && bodymap?.jump) return [...bodymap.jump];
  for (let i = 0; i < T.length; i++) if (re && re.test(T[i])) idx.push(i);
  return idx.slice(0, 300);
}

function updateSelectedCard() {
  const card = $('#selectedCard');
  if (!card) return;
  const f = flies.find(x => x.id === selected);
  if (!f || !f.last) {
    const pre = lifecycle?.items?.get(selectedSpecId);
    if (pre) {
      card.innerHTML = '<b>' + (pre.name || pre.id) + '</b> (' + stageLabel(pre.stage) + ')<br/>Возраст: <b>' + (pre.ageDays || 0).toFixed(2) + ' дн</b>';
    } else {
      card.textContent = 'Нет выбранной мухи. Добавьте самца или самку.';
    }
    return;
  }
  const s = f.last;
  const behavRu = {
    'standing': 'стоит', 'walking': 'идёт', 'turning left': 'поворот влево', 'turning right': 'поворот вправо',
    'walking backward': 'идёт назад', 'grooming': 'груминг', 'feeding': 'питается', 'dead': 'умерла',
    'taking off': 'взлетает', 'escape jump': 'прыжок избегания', 'righting': 'переворачивается',
    'courting': 'ухаживание', 'singing (courtship)': 'песня ухаживания'
  }[s.behavior] || (s.flying ? 'полёт' : (s.behavior || 'активна'));
  const sexStr = f.sex === 'f' ? 'Самка' : 'Самец';
  const vit = Math.round((s.vitality ?? 1) * 100);
  const age = (s.ageDays ?? 10).toFixed(1);
  card.innerHTML = '<b>' + (f.name || ('Муха #' + f.id)) + '</b> (' + sexStr + ')<br/>' +
    'Поведение: <b>' + behavRu + '</b> | Энергия: <b>' + Math.round((s.energy ?? 0) * 100) + '%</b><br/>' +
    'Возраст: <b>' + age + ' дн</b> | Жизн.: <b>' + vit + '%</b> | Путь: <b>' + (s.dist || 0).toFixed(2) + ' см</b>';

  if ($('#expBehavLbl')) $('#expBehavLbl').textContent = behavRu;
  if ($('#expDistLbl')) $('#expDistLbl').textContent = (s.dist || 0).toFixed(2) + ' см';
  if ($('#ageDaysLbl')) $('#ageDaysLbl').textContent = age + ' дн';
  if ($('#vitalityLbl')) $('#vitalityLbl').textContent = vit + '%';
  if (s.pathway) {
    if ($('#mtorLbl')) $('#mtorLbl').textContent = s.pathway.mtorc1.toFixed(2);
    if ($('#foxoLbl')) $('#foxoLbl').textContent = s.pathway.foxo.toFixed(2);
    if ($('#autoLbl')) $('#autoLbl').textContent = s.pathway.autophagy.toFixed(2);
    if ($('#ampkLbl')) $('#ampkLbl').textContent = s.pathway.ampk.toFixed(2);
  }
  if (s.feeding > 0.25) { trialSuccCount++; if ($('#trialSuccLbl')) $('#trialSuccLbl').textContent = String(trialSuccCount); }
  if (s.heat > 0.25) { trialAvoidCount++; if ($('#trialAvoidLbl')) $('#trialAvoidLbl').textContent = String(trialAvoidCount); }
}

function zoomToSelected() {
  const f = flies.find(x => x.id === selected);
  if (f && f.last) {
    const p = f.last.pos;
    controls.target.set(p[0], p[1], p[2] + 0.03);
    camera.position.set(p[0] - 0.36, p[1] - 0.42, p[2] + 0.30);
    if ($('#follow')) $('#follow').checked = true;
    controls.update();
    return;
  }
  const pre = lifecycle?.items?.get(selectedSpecId);
  if (pre) {
    const d = STAGE_SPECS[pre.stage]?.camDist || 0.6;
    controls.target.set(pre.x, pre.y, 0.03);
    camera.position.set(pre.x - d * 0.7, pre.y - d * 0.8, d * 0.65);
    if ($('#follow')) $('#follow').checked = true;
    controls.update();
  }
}

async function removeFlyById(specId) {
  const idx = flies.findIndex(x => x.specimenId === specId);
  if (idx !== -1) {
    const f = flies[idx];
    try { f.worker.terminate(); } catch {}
    if (f.group) scene.remove(f.group);
    if (f.ring) scene.remove(f.ring); batches?.remove?.(f);
    if (f.slot !== undefined) freeSlots.push(f.slot);
    flies.splice(idx, 1);
  }
  if (lifecycle && lifecycle.removeSpecimen) lifecycle.removeSpecimen(specId);
  colonySpecs = colonySpecs.filter(s => s.id !== specId);
  if (selectedSpecId === specId) {
    const next = flies[0];
    selected = next ? next.id : -1;
    selectedSpecId = next ? next.specimenId : (colonySpecs[0]?.id || null);
  }
  renderColonyRoster();
  renderFlyList();
  updateSelectedCard();
  broadcastOthers();
  fetch('/api/specimen/remove', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id: specId }) }).catch(() => {});
}

async function removeAllFlies() {
  for (const f of [...flies]) {
    try { f.worker.terminate(); } catch {}
    if (f.group) scene.remove(f.group);
    if (f.ring) scene.remove(f.ring); batches?.remove?.(f);
    if (f.slot !== undefined) freeSlots.push(f.slot);
  }
  flies.length = 0;
  if (lifecycle && lifecycle.clearAll) lifecycle.clearAll();
  colonySpecs = [];
  selected = -1;
  selectedSpecId = null;
  renderColonyRoster();
  renderFlyList();
  updateSelectedCard();
  fetch('/api/specimen/clear', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({}) }).catch(() => {});
}

function setTrialMode(mode) {
  activeTrial = mode;
  ['trialMazeBtn','trialLightBtn','trialSoundBtn','trialRewardBtn','trialDangerBtn'].forEach(id => {
    const el = $('#' + id); if (el) el.classList.remove('trial-on');
  });
  if (mode === 'reset') {
    activeTrial = 'none';
    env.obstacles = [];
    env.hazards = [];
    env.bitterPatches = []; const _fd = env.food.find(d => d.kind !== 'water'); if (_fd) { _fd.x = 1.25; _fd.y = 0.75; _fd.sugar = 1.0; } if (env.odors[0]) { env.odors[0].x = 1.25; env.odors[0].y = 0.75; env.odors[0].strength = 1.0; }
    env.light.sky = 1.0;
    if ($('#light')) $('#light').value = '1';
    sun.intensity = 2.5;
    for (const f of flies) if (f.ready) {
      f.worker.postMessage({ type: 'silence', indices: [], bias: 0 });
      f.worker.postMessage({ type: 'stimulate', indices: [], rate: 0 });
    }
    rebuildEnv(); syncEnv();
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = 'нет';
    return;
  }
  if (mode === 'maze') {
    $('#trialMazeBtn')?.classList.add('trial-on');
    env.obstacles = [
      { type: 'box', x: 0.0, y: 1.45, sx: 0.08, sy: 1.05, sz: 0.65 },
      { type: 'box', x: 0.0, y: -1.45, sx: 0.08, sy: 1.05, sz: 0.65 },
      { type: 'box', x: 1.35, y: 0.0, sx: 0.08, sy: 1.2, sz: 0.65 },
    ];
    const fd = env.food.find(d => d.kind !== 'water');
    if (fd) { fd.x = 2.35; fd.y = 0.2; fd.amount = 10; }
    if (env.odors[0]) { env.odors[0].x = 2.35; env.odors[0].y = 0.2; env.odors[0].strength = 1.4; }
    rebuildEnv(); syncEnv();
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = 'Лабиринт (проход + нектар)';
  } else if (mode === 'light') {
    $('#trialLightBtn')?.classList.add('trial-on');
    env.light.sky = env.light.sky > 1.3 ? 0.2 : 1.75;
    if ($('#light')) $('#light').value = String(env.light.sky);
    sun.intensity = 1.1 + env.light.sky * 1.4;
    syncEnv();
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = env.light.sky > 1.3 ? 'Яркий свет (фототаксис)' : 'Затемнение';
  } else if (mode === 'sound') {
    $('#trialSoundBtn')?.classList.add('trial-on');
    for (const f of getTargetFlies()) f.worker.postMessage({ type: 'sound', rate: 140, durationMs: 3000 });
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = 'Звуковой сигнал (орган Джонстона)';
  } else if (mode === 'reward') {
    $('#trialRewardBtn')?.classList.add('trial-on');
    const fd = env.food.find(d => d.kind !== 'water');
    if (fd) { fd.amount = 10; fd.sugar = 1.3; }
    if (env.odors[0]) { env.odors[0].strength = 1.5; }
    rebuildEnv(); syncEnv();
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = 'Награда нектаром (сахар + запах)';
  } else if (mode === 'danger') {
    $('#trialDangerBtn')?.classList.add('trial-on');
    env.hazards = [{ x: -0.9, y: 1.0, r: 0.72, heat: 1.0 }];
    env.bitterPatches = [{ x: -0.9, y: 1.0, r: 0.72, bitter: 1.0 }];
    rebuildEnv(); syncEnv();
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = 'Опасная зона (тепло + горечь)';
  }
}

function syncAgingToTargets(resetAge = false) {
  currentAgingSpeed = Number($('#agingSpeedSel')?.value || 1);
  const cfg = {
    type: 'agingConfig',
    dietId: $('#dietSel')?.value || 'balanced',
    agingSpeed: currentAgingSpeed,
    rapamycin: $('#chkRapa')?.checked ? 0.85 : 0,
    resveratrol: $('#chkResv')?.checked ? 0.75 : 0,
    metformin: $('#chkMetf')?.checked ? 0.80 : 0,
    resetAge,
  };
  for (const f of getTargetFlies()) f.worker.postMessage(cfg);
}

function checkBiologicalReproduction() {
  const males = flies.filter(f => f.ready && f.sex === 'm' && f.last && f.last.alive !== false);
  const females = flies.filter(f => f.ready && f.sex === 'f' && f.last && f.last.alive !== false);
  const lbl = $('#reproStatusLbl');
  if (!males.length || !females.length) {
    if (lbl) lbl.textContent = 'нужны самец и самка';
    return;
  }
  const now = performance.now();
  let closest = 99, activeCourt = 0;
  for (const m of males) {
    for (const fem of females) {
      const d = Math.hypot(m.last.pos[0] - fem.last.pos[0], m.last.pos[1] - fem.last.pos[1]);
      if (d < closest) closest = d;
      const cLevel = m.last.cmd?.court || 0;
      if (cLevel > activeCourt) activeCourt = cLevel;
      if (d < 0.65 && cLevel > 0.12 && now - lastMatingTime > 25000) {
        lastMatingTime = now;
        const eggId = 'egg_bio_' + Math.floor(now % 100000);
        const eggSpec = { id: eggId, name: 'Яйцо (F2)', sex: Math.random() < 0.5 ? 'female' : 'male', age_days: 0.05, brain_tier: fem.brainTier || 'bio_138k', x: fem.last.pos[0], y: fem.last.pos[1] };
        colonySpecs.push(eggSpec);
        if (lifecycle) lifecycle.syncSpecimen(eggSpec, true);
        renderColonyRoster();
        if (lbl) lbl.textContent = 'Спаривание! Отложено яйцо ' + eggId;
        return;
      }
    }
  }
  if (lbl) lbl.textContent = 'Дист: ' + closest.toFixed(2) + ' см | Ухаж. DN: ' + Math.round(activeCourt * 100) + '%';
}

function wireAntluneControls() {
  const tabs = [['tabBtnExp','paneExp'], ['tabBtnAge','paneAge'], ['tabBtnScaf','paneScaf']];
  for (const [bId, pId] of tabs) {
    const b = $('#' + bId);
    if (!b) continue;
    b.onclick = () => {
      for (const [b2, p2] of tabs) {
        $('#' + b2)?.classList.toggle('active', b2 === bId);
        $('#' + p2)?.classList.toggle('active', p2 === pId);
      }
    };
  }
  if ($('#camZoom')) $('#camZoom').onclick = () => zoomToSelected();
  if ($('#grabBtn')) $('#grabBtn').onclick = () => {
    grabMode = !grabMode;
    $('#grabBtn').classList.toggle('grab-on', grabMode);
    $('#grabBtn').textContent = grabMode ? 'Взять муху: ВКЛ' : 'Взять муху';
    renderer.domElement.style.cursor = grabMode ? 'grab' : '';
  };
  if ($('#removeSelected')) $('#removeSelected').onclick = () => { if (selectedSpecId) removeFlyById(selectedSpecId); };
  if ($('#removeAll')) $('#removeAll').onclick = () => removeAllFlies();

  if ($('#trialMazeBtn')) $('#trialMazeBtn').onclick = () => setTrialMode('maze');
  if ($('#trialLightBtn')) $('#trialLightBtn').onclick = () => setTrialMode('light');
  if ($('#trialSoundBtn')) $('#trialSoundBtn').onclick = () => setTrialMode('sound');
  if ($('#trialRewardBtn')) $('#trialRewardBtn').onclick = () => setTrialMode('reward');
  if ($('#trialDangerBtn')) $('#trialDangerBtn').onclick = () => setTrialMode('danger');
  if ($('#trialResetBtn')) $('#trialResetBtn').onclick = () => setTrialMode('reset');
  if ($('#expHungerBtn')) $('#expHungerBtn').onclick = () => {
    for (const f of getTargetFlies()) f.worker.postMessage({ type: 'setEnergy', energy: 0.08 });
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = 'Голод/жажда (октопамин)';
  };

  if ($('#stimNeuronBtn')) $('#stimNeuronBtn').onclick = () => {
    const key = $('#neuronGroupSel')?.value || 'walk';
    const idx = getNeuronIndices(key);
    for (const f of getTargetFlies()) f.worker.postMessage({ type: 'stimulate', indices: idx, rate: 120 });
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = 'Стимуляция: ' + key + ' (' + idx.length + ' н.)';
  };
  if ($('#silenceNeuronBtn')) $('#silenceNeuronBtn').onclick = () => {
    const key = $('#neuronGroupSel')?.value || 'walk';
    const idx = getNeuronIndices(key);
    for (const f of getTargetFlies()) f.worker.postMessage({ type: 'silence', indices: idx, bias: -25 });
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = 'Подавление: ' + key + ' (' + idx.length + ' н.)';
  };
  if ($('#clearNeuronBtn')) $('#clearNeuronBtn').onclick = () => {
    for (const f of getTargetFlies()) {
      f.worker.postMessage({ type: 'stimulate', indices: [], rate: 0 });
      f.worker.postMessage({ type: 'silence', indices: [], bias: 0 });
    }
    if ($('#trialActiveLbl')) $('#trialActiveLbl').textContent = 'Воздействие снято';
  };

  if ($('#mathAskBtn')) $('#mathAskBtn').onclick = async () => {
    const q = $('#mathInput')?.value?.trim();
    if (!q) return;
    if ($('#mathAnswer')) $('#mathAnswer').textContent = 'Думает...';
    try {
      const r = await fetch('/api/flymind/ask', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ question: q, id: selectedSpecId || '' }) });
      const j = await r.json();
      if ($('#mathAnswer')) $('#mathAnswer').textContent = j.reply || j.answer || JSON.stringify(j);
    } catch (e) {
      if ($('#mathAnswer')) $('#mathAnswer').textContent = 'Ошибка запроса';
    }
  };

  ['dietSel','agingSpeedSel','chkRapa','chkResv','chkMetf'].forEach(id => {
    const el = $('#' + id); if (el) el.onchange = () => syncAgingToTargets(false);
  });
  if ($('#resetAgeBtn')) $('#resetAgeBtn').onclick = () => syncAgingToTargets(true);

  const dom = renderer.domElement;
  const getNDC = e => {
    const r = dom.getBoundingClientRect();
    return new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
  };
  dom.addEventListener('pointerdown', e => {
    if (e.button !== 0) return;
    raycaster.setFromCamera(getNDC(e), camera);
    if (grabMode || e.shiftKey) {
      for (const f of flies) {
        if (!f.last || f.activeInArena === false) continue;
        const hits = raycaster.intersectObjects(f.meshes.filter(m => m.parent?.visible), false);
        if (hits.length) {
          draggingFly = f;
          selected = f.id; selectedSpecId = f.specimenId;
          controls.enabled = false;
          dom.style.cursor = 'grabbing';
          f.worker.postMessage({ type: 'hold', active: true, x: f.last.pos[0], y: f.last.pos[1], z: 0.42 });
          renderColonyRoster(); updateSelectedCard();
          return;
        }
      }
    }
    const dishGroups = envGroup.children.filter(c => c.userData && c.userData.food);
    for (const dg of dishGroups) {
      const hits = raycaster.intersectObjects(dg.children, true);
      if (hits.length) {
        draggingDish = dg;
        controls.enabled = false;
        dom.style.cursor = 'grabbing';
        return;
      }
    }
  });
  dom.addEventListener('pointermove', e => {
    if (!draggingDish && !draggingFly) return;
    raycaster.setFromCamera(getNDC(e), camera);
    if (!raycaster.ray.intersectPlane(dragPlane, dragHit)) return;
    const R = env.arena.radius - 0.15;
    if (draggingDish) {
      const f = draggingDish.userData.food;
      const maxR = R - (f.r || 0.4);
      let x = dragHit.x, y = dragHit.y;
      const d = Math.hypot(x, y);
      if (d > maxR) { x = x / d * maxR; y = y / d * maxR; }
      f.x = x; f.y = y;
      draggingDish.position.set(x, y, 0);
      if ((f.kind || 'food') === 'food' && env.odors[0]) { env.odors[0].x = x; env.odors[0].y = y; }
      syncEnv();
      shadowDirty = true;
    } else if (draggingFly) {
      let x = dragHit.x, y = dragHit.y;
      const d = Math.hypot(x, y);
      if (d > R - 0.1) { x = x / d * (R - 0.1); y = y / d * (R - 0.1); }
      draggingFly._heldXY = [x, y];
      draggingFly.worker.postMessage({ type: 'hold', active: true, x, y, z: 0.42 });
    }
  });
  const endDrag = () => {
    if (draggingDish) {
      draggingDish = null;
      controls.enabled = true;
      dom.style.cursor = grabMode ? 'grab' : '';
      syncEnv();
    }
    if (draggingFly) {
      const xy = draggingFly._heldXY || [draggingFly.last?.pos?.[0] || 0, draggingFly.last?.pos?.[1] || 0];
      draggingFly.worker.postMessage({ type: 'hold', active: false, x: xy[0], y: xy[1], z: 0.132 });
      draggingFly._heldXY = null;
      draggingFly = null;
      controls.enabled = true;
      dom.style.cursor = grabMode ? 'grab' : '';
    }
  };
  addEventListener('pointerup', endDrag);
  addEventListener('pointercancel', endDrag);

  setInterval(() => { updateSelectedCard(); checkBiologicalReproduction(); }, 500);
}


