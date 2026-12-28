// One embodied fly per worker: full 165,122-neuron connectome brain + MuJoCo physics world.
// Unthrottled loop using MessageChannel (no 4ms setTimeout clamping, no artificial 8-step cap).
import loadMujoco from '@mujoco/mujoco';
import { FlyAgent } from './fly.js';
import { attachBrain, attachEyes, attachEyesGpu } from '../brainsetup.js';
import { buildGroups, GroupMeter } from './groups.js';

const DIET_PRESETS = {
  longevity:    { protein: 0.18, carb: 0.92, cal: 0.85 },
  balanced:     { protein: 0.45, carb: 0.78, cal: 1.00 },
  reproduction: { protein: 0.95, carb: 0.55, cal: 1.15 },
  restriction:  { protein: 0.14, carb: 0.42, cal: 0.52 },
};

let fly = null, meter = null, running = false, speed = 1, others = [], env = null, lastReal = 0, simAhead = 0;
let proxyIds = [], lastPose = -Infinity, loopActive = false;
let heldPos = null, brainTier = 'bio_138k', soundPulseUntil = 0, soundIdx = [], silencedIdx = [];
let ageDays = 10.0, vitality = 1.0, agingSpeed = 1.0, dietId = 'balanced', rapamycin = 0, resveratrol = 0, metformin = 0;
let pathway = { dilps: 0.48, inr: 0.46, akt: 0.45, ampk: 0.42, mtorc1: 0.46, s6k: 0.44, foxo: 0.54, autophagy: 0.52 };
const POSE_EVERY = 1000 / 45;

const ch = new MessageChannel();
ch.port1.onmessage = () => { if (running) loop(); };
const scheduleLoop = () => ch.port2.postMessage(0);
const clamp01 = v => v < 0 ? 0 : (v > 1 ? 1 : v);

function stepAgingODE(dtSimSec) {
  if (!fly || !fly.alive) return;
  const dtDays = (dtSimSec / 86400) * agingSpeed;
  ageDays += dtDays;
  const diet = DIET_PRESETS[dietId] || DIET_PRESETS.balanced;
  const nutr = 0.30 + 0.70 * clamp01(fly.energy);
  const prot = diet.protein * nutr;
  const carb = diet.carb * nutr;
  const cal = diet.cal * nutr;
  const h = Math.min(0.2, Math.max(0.005, dtDays * 2.0 + 0.01));

  pathway.dilps = clamp01(pathway.dilps + h * 1.8 * (clamp01(0.12 + 0.52 * prot + 0.32 * carb + 0.14 * cal) - pathway.dilps));
  pathway.inr = clamp01(pathway.inr + h * 2.0 * (clamp01(0.08 + 0.88 * pathway.dilps) - pathway.inr));
  pathway.akt = clamp01(pathway.akt + h * 2.2 * (clamp01(0.06 + 0.90 * pathway.inr) - pathway.akt));
  pathway.ampk = clamp01(pathway.ampk + h * 1.9 * (clamp01(0.20 + 0.45 * (1 - cal) + 0.35 * (1 - fly.energy) + 0.42 * metformin + 0.25 * resveratrol) - pathway.ampk));
  const mtorTarget = clamp01((0.10 + 0.85 * pathway.akt) * (1 - 0.55 * pathway.ampk) * (1 - 0.72 * rapamycin));
  pathway.mtorc1 = clamp01(pathway.mtorc1 + h * 2.0 * (mtorTarget - pathway.mtorc1));
  pathway.s6k = clamp01(pathway.s6k + h * 2.0 * (clamp01(0.05 + 0.92 * pathway.mtorc1) - pathway.s6k));
  const foxoTarget = clamp01(0.15 + 0.65 * (1 - pathway.akt) + 0.35 * pathway.ampk + 0.18 * resveratrol);
  pathway.foxo = clamp01(pathway.foxo + h * 1.6 * (foxoTarget - pathway.foxo));
  const autoTarget = clamp01(0.15 + 0.55 * pathway.ampk + 0.40 * (1 - pathway.mtorc1) + 0.20 * pathway.foxo);
  pathway.autophagy = clamp01(pathway.autophagy + h * 1.6 * (autoTarget - pathway.autophagy));

  const wearRate = (0.011 + 0.018 * pathway.mtorc1 + 0.008 * pathway.s6k) * (1.25 - 0.65 * pathway.autophagy - 0.35 * pathway.foxo);
  const ageFactor = 1.0 + Math.pow(Math.max(0, (ageDays - 25) / 40), 1.6);
  vitality = clamp01(vitality - dtDays * wearRate * ageFactor);
  if (vitality <= 0.001 && fly.alive) {
    fly.alive = false;
    fly.health = 0;
  }
}

function applyBrainTier(tier) {
  brainTier = tier || 'bio_138k';
  if (!fly || !fly.brain) return;
  if (brainTier === 'sentient_1m') {
    fly.brain.setBackground?.(1.35);
    if (fly.neuromod?.params) fly.neuromod.params.gain = 1.35;
  } else if (brainTier === 'mega_5m') {
    fly.brain.setBackground?.(1.18);
    if (fly.neuromod?.params) fly.neuromod.params.gain = 1.18;
  } else {
    fly.brain.setBackground?.(1.0);
    if (fly.neuromod?.params) fly.neuromod.params.gain = 1.0;
  }
}

function teleportFly(x, y, z) {
  if (!fly || !fly.mjd) return;
  const d = fly.mjd;
  d.qpos[0] = x; d.qpos[1] = y; d.qpos[2] = z;
  const q0 = d.qpos[3], q3 = d.qpos[6];
  const n = Math.hypot(q0, q3) || 1;
  d.qpos[3] = q0 / n; d.qpos[4] = 0; d.qpos[5] = 0; d.qpos[6] = q3 / n;
  for (let i = 0; i < d.qvel.length; i++) d.qvel[i] = 0;
  fly.mj.mj_forward(fly.model, d);
}

onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'init') {
    const mj = await loadMujoco();
    const g = m.graph;
    const data = { N: g.N, E: g.E, meta: m.meta, indptr: g.indptr, indices: g.indices, weights: g.weights, nt: g.nt, side: g.side, superclass: g.superclass, cls: g.cls };
    env = m.env;
    ageDays = Number(m.ageDays ?? 10.0);
    vitality = Number(m.vitality ?? 1.0);
    const brain = await attachBrain(m.wasmModule, m.brainMem, m.slot, data, 101 + m.id);
    const gpuEyes = await attachEyesGpu(m.brainMem);
    const eyes = gpuEyes ? gpuEyes.eyes : (m.brainMem.fv ? attachEyes(brain.instance, m.brainMem, m.slot) : null);
    const flyvis = eyes ? { eyes, map: m.flyvisMap, gain: 150, vRest: gpuEyes?.vRest } : null;
    fly = new FlyAgent({ brain, flyvis, mj, flyXML: m.flyXML, env, data, size: g.size, sign: g.sign, bodymap: m.bodymap, gait: m.gait, id: m.id,
      pos: m.pos, yaw: m.yaw, nProxies: m.nProxies, mode: m.mode, brainOpts: m.brainOpts, vision: m.vision, neuromod: { calib: m.neuromod }, sex: m.sex });
    meter = new GroupMeter(buildGroups(m.bodymap, data.meta.types, data.side), g.N);
    soundIdx = [];
    const types = data.meta.types || [];
    for (let i = 0; i < types.length; i++) {
      if (/^(JO|aPN|aLN|AMMC)/i.test(types[i])) soundIdx.push(i);
    }
    if (soundIdx.length > 240) soundIdx = soundIdx.slice(0, 240);
    applyBrainTier(m.brainTier || 'bio_138k');
    proxyIds = Array.from({ length: m.nProxies }, (_, k) => fly.model.body_mocapid[fly.model.body('proxy' + k).id]);
    postMessage({ type: 'ready', id: m.id, nbody: fly.model.nbody, bodyNames: [...Array(fly.model.nbody).keys()].map(i => fly.model.body(i).name), wingPoses: fly.flight.wingPoses(mj) });
    postPose();
    if (running) { lastReal = performance.now(); scheduleLoop(); }
  } else if (m.type === 'run') {
    if (running) return;
    running = true; lastReal = performance.now();
    if (fly) scheduleLoop();
  } else if (m.type === 'pause') {
    running = false;
  } else if (m.type === 'speed') {
    if (speed !== m.speed) { lastReal = performance.now(); simAhead = 0; }
    speed = m.speed;
  } else if (m.type === 'env') {
    Object.assign(env, m.env); fly.env = env;
    if (fly.foodEaten.length !== env.food.length) fly.foodEaten = env.food.map(() => 0);
  } else if (m.type === 'others') {
    others = m.others; fly.others = others; setProxies();
  } else if (m.type === 'mode') {
    fly.motor.mode = m.mode;
  } else if (m.type === 'scaffolds') {
    fly.setScaffolds(m.scaffolds);
  } else if (m.type === 'brainTier') {
    applyBrainTier(m.tier);
  } else if (m.type === 'stimulate') {
    fly.brain.setDrive(m.indices, m.rate);
  } else if (m.type === 'silence') {
    for (const i of silencedIdx) fly.brain.setBias?.(i, 0);
    silencedIdx = m.indices || [];
    const bias = m.bias ?? -25;
    for (const i of silencedIdx) fly.brain.setBias?.(i, bias);
  } else if (m.type === 'sound') {
    soundPulseUntil = (fly?.t || 0) + (m.durationMs || 2500);
    if (soundIdx.length) fly?.brain.setDrive(soundIdx, m.rate || 120);
  } else if (m.type === 'setEnergy') {
    if (fly) fly.energy = clamp01(m.energy);
  } else if (m.type === 'agingConfig') {
    if (m.agingSpeed !== undefined) agingSpeed = Math.max(0, Number(m.agingSpeed));
    if (m.dietId !== undefined) dietId = String(m.dietId);
    if (m.rapamycin !== undefined) rapamycin = clamp01(Number(m.rapamycin));
    if (m.resveratrol !== undefined) resveratrol = clamp01(Number(m.resveratrol));
    if (m.metformin !== undefined) metformin = clamp01(Number(m.metformin));
    if (m.resetAge) { ageDays = 10.0; vitality = 1.0; if (fly) { fly.alive = true; fly.health = 1.0; } }
  } else if (m.type === 'hold') {
    if (m.active) {
      heldPos = [m.x, m.y, m.z ?? 0.35];
      teleportFly(heldPos[0], heldPos[1], heldPos[2]);
      postPose();
    } else {
      heldPos = null;
      teleportFly(m.x, m.y, m.z ?? 0.132);
      postPose();
    }
  } else if (m.type === 'takeoff') {
    fly.requestTakeoff(); postPose();
  } else if (m.type === 'activity') {
    const eyes = fly.fv ? fly.fv.lumEye.map(e => e.slice(0)) : null;
    postMessage({ type: 'activity', id: fly.id, trace: fly.brain.trace.slice(0), t: fly.t, groups: meter.read(fly.brain.spikeCount, fly.t), eyes });
  }
};

function setProxies() {
  const d = fly.mjd;
  proxyIds.forEach((mid, k) => {
    const o = others[k];
    if (!o) { d.mocap_pos[mid * 3] = 50 + k; d.mocap_pos[mid * 3 + 1] = 50; d.mocap_pos[mid * 3 + 2] = -5; return; }
    d.mocap_pos[mid * 3] = o.x; d.mocap_pos[mid * 3 + 1] = o.y; d.mocap_pos[mid * 3 + 2] = o.z ?? 0.13;
    d.mocap_quat[mid * 4] = Math.cos(o.yaw / 2); d.mocap_quat[mid * 4 + 1] = 0; d.mocap_quat[mid * 4 + 2] = 0; d.mocap_quat[mid * 4 + 3] = Math.sin(o.yaw / 2);
  });
}

function postPose() {
  lastPose = performance.now();
  const p = fly.pose(); const st = fly.state();
  postMessage({
    type: 'pose', id: fly.id, t: fly.t, xpos: p.xpos, xquat: p.xquat, cmd: fly.cmd,
    energy: fly.energy, health: fly.health, alive: fly.alive, eaten: fly.eaten, takeoffPending: fly.takeoffPending,
    mn9: fly.motor.mean(fly.motor.muscles.find(x => x.name.startsWith('MN9'))?.idx || []),
    feeding: fly.motor.feeding(), heat: st.heat || 0, nSensory: fly.driven.length,
    foodEaten: fly.foodEaten.splice(0, fly.foodEaten.length, ...fly.foodEaten.map(() => 0)),
    behavior: fly.behavior(st), drive: fly.intrinsic?.label(), nm: fly.neuromod?.readout(),
    flying: fly.flight.active, flights: fly.flights, dist: fly.dist, jumps: fly.jumps,
    pos: st.pos, yaw: Math.atan2(fly.mjd.xmat[fly.bid.thorax * 9 + 3], fly.mjd.xmat[fly.bid.thorax * 9]),
    ageDays, vitality, pathway, dietId, brainTier, gpuBrain: !!fly.brain?.device, gpuEyes: !!fly.fv?.eyes?.[0]?.device, physPerMs: fly.physPerMs,
  }, [p.xpos.buffer, p.xquat.buffer]);
}

let gpuFence = null, batchN = 0;
async function loop() {
  if (!running || loopActive || !fly) return;
  loopActive = true;
  const now = performance.now();
  simAhead += Math.min(250, now - lastReal) * speed;
  lastReal = now;
  const t0 = performance.now();
  let steps = 0;
  // Zero means no wall-clock pacing. Still yield between batches to accept controls.
  while (running && (speed === 0 || simAhead >= 1) && steps < 20 && performance.now() - t0 < 24) {
    if (heldPos) {
      teleportFly(heldPos[0], heldPos[1], heldPos[2]);
      fly.t += 1;
    } else {
      if (soundPulseUntil > 0 && fly.t > soundPulseUntil) {
        soundPulseUntil = 0;
        if (soundIdx.length) fly.brain.setDrive(soundIdx, 0);
      }
      fly.step();
    }
    if (speed !== 0) simAhead -= 1;
    steps++;
  }
  if (steps > 0) {
    fly.brain.flush?.();
    stepAgingODE(steps / 1000);
    if (fly.brain.device && (++batchN % 4 === 0)) {
      if (gpuFence) await gpuFence;
      gpuFence = fly.brain.device.queue.onSubmittedWorkDone();
    }
  }
  if (simAhead > 250) simAhead = 250;
  if (steps && (!running || performance.now() - lastPose >= POSE_EVERY)) postPose();
  loopActive = false;
  if (running) scheduleLoop();
}
