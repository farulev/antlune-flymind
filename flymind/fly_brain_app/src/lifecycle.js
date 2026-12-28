// Drosophila melanogaster pre-adult life cycle (Egg, Larva L1/L2/L3, Pupa) on the arena floor.
// Units match Lulzx/fly-brain flybody: cm, g, s. Floor is z = 0.
// Every pre-adult organism stays strictly grounded on z = stageRadius, inside the glass wall,
// and separated from all other organisms (adults and pre-adults).
import * as THREE from 'three';

export function stageFromAgeDays(ageDays) {
  const a = Number(ageDays) || 0;
  if (a < 1.0) return 'egg';
  if (a < 2.0) return 'larva_l1';
  if (a < 3.0) return 'larva_l2';
  if (a < 5.0) return 'larva_l3';
  if (a < 9.0) return 'pupa';
  return 'adult';
}

export function stageLabel(stage) {
  switch (stage) {
    case 'egg': return 'Egg';
    case 'larva_l1': return 'Larva L1';
    case 'larva_l2': return 'Larva L2';
    case 'larva_l3': return 'Larva L3';
    case 'pupa': return 'Pupa';
    default: return 'Adult';
  }
}

export const STAGE_SPECS = {
  egg:      { len: 0.065, rad: 0.016, speed: 0.0,  camDist: 0.42 },
  larva_l1: { len: 0.130, rad: 0.019, speed: 0.09, camDist: 0.55 },
  larva_l2: { len: 0.220, rad: 0.027, speed: 0.14, camDist: 0.72 },
  larva_l3: { len: 0.350, rad: 0.036, speed: 0.19, camDist: 0.92 },
  pupa:     { len: 0.300, rad: 0.044, speed: 0.0,  camDist: 0.85 },
};

function buildEggMesh() {
  const g = new THREE.Group();
  const bodyMat = new THREE.MeshStandardMaterial({ color: '#f5f2e6', roughness: 0.38, metalness: 0.02 });
  const body = new THREE.Mesh(new THREE.SphereGeometry(0.016, 20, 14), bodyMat);
  body.scale.set(2.05, 1.0, 0.95);
  body.castShadow = true; body.receiveShadow = true;
  g.add(body);
  // Two delicate anterior dorsal respiratory filaments (chorionic appendages)
  const filMat = new THREE.MeshStandardMaterial({ color: '#fbfaf4', roughness: 0.45 });
  for (const s of [-1, 1]) {
    const fil = new THREE.Mesh(new THREE.CylinderGeometry(0.0014, 0.0022, 0.028, 8), filMat);
    fil.position.set(0.034, s * 0.008, 0.008);
    fil.rotation.z = -Math.PI / 2.6;
    fil.rotation.x = s * 0.28;
    g.add(fil);
  }
  return { group: g, segments: [] };
}

function buildLarvaMesh(stage) {
  const spec = STAGE_SPECS[stage];
  const nSeg = stage === 'larva_l1' ? 9 : (stage === 'larva_l2' ? 10 : 11);
  const g = new THREE.Group();
  const color = stage === 'larva_l1' ? '#f7f3e3' : (stage === 'larva_l2' ? '#f2ebd2' : '#ece2be');
  const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.35, metalness: 0.02, transparent: true, opacity: stage === 'larva_l1' ? 0.88 : 0.95 });
  const segs = [];
  const step = spec.len / nSeg;
  for (let i = 0; i < nSeg; i++) {
    const u = i / (nSeg - 1); // 0 = posterior, 1 = anterior
    // Drosophila maggot tapers sharply anteriorly (mouth hooks) and rounds posteriorly
    const taper = u > 0.72 ? Math.max(0.32, 1.0 - (u - 0.72) * 2.3) : (u < 0.14 ? 0.72 + u * 2.0 : 1.0);
    const r = spec.rad * taper;
    const m = new THREE.Mesh(new THREE.SphereGeometry(r, 14, 10), mat);
    m.scale.set(1.25, 1.0, 0.92);
    const baseX = (u - 0.5) * (spec.len - spec.rad * 1.4);
    m.position.set(baseX, 0, 0);
    m.castShadow = true; m.receiveShadow = true;
    g.add(m);
    segs.push({ mesh: m, baseX, u, baseScaleX: 1.25, baseScaleY: 1.0, baseScaleZ: 0.92 });
  }
  // Dark sclerotized anterior mouth hooks (cephalopharyngeal skeleton)
  const hookMat = new THREE.MeshStandardMaterial({ color: '#1b1410', roughness: 0.5 });
  const hook = new THREE.Mesh(new THREE.ConeGeometry(spec.rad * 0.22, spec.rad * 0.75, 8), hookMat);
  hook.rotation.z = -Math.PI / 2;
  hook.position.set(spec.len * 0.49, 0, -spec.rad * 0.12);
  g.add(hook);
  // Subtle posterior spiracles
  const spirMat = new THREE.MeshStandardMaterial({ color: '#a87d44', roughness: 0.6 });
  for (const s of [-1, 1]) {
    const sp = new THREE.Mesh(new THREE.CylinderGeometry(spec.rad * 0.10, spec.rad * 0.14, spec.rad * 0.45, 6), spirMat);
    sp.rotation.z = Math.PI / 2;
    sp.position.set(-spec.len * 0.48, s * spec.rad * 0.28, spec.rad * 0.12);
    g.add(sp);
  }
  return { group: g, segments: segs, hook };
}

function buildPupaMesh() {
  const g = new THREE.Group();
  const bodyMat = new THREE.MeshStandardMaterial({ color: '#9c6628', roughness: 0.46, metalness: 0.04 });
  const ringMat = new THREE.MeshStandardMaterial({ color: '#784b19', roughness: 0.55 });
  const body = new THREE.Mesh(new THREE.CapsuleGeometry(0.044, 0.20, 12, 20), bodyMat);
  body.rotation.z = Math.PI / 2;
  body.scale.set(1.0, 1.0, 0.94);
  body.castShadow = true; body.receiveShadow = true;
  g.add(body);
  // Puparium segmental rings
  for (let i = -3; i <= 3; i++) {
    const ring = new THREE.Mesh(new THREE.TorusGeometry(0.0435, 0.0022, 6, 20), ringMat);
    ring.rotation.y = Math.PI / 2;
    ring.position.x = i * 0.032;
    g.add(ring);
  }
  // Two anterior spiracle horns
  for (const s of [-1, 1]) {
    const horn = new THREE.Mesh(new THREE.CylinderGeometry(0.003, 0.0055, 0.024, 8), ringMat);
    horn.position.set(0.145, s * 0.020, 0.014);
    horn.rotation.z = -Math.PI / 3;
    horn.rotation.x = s * 0.35;
    g.add(horn);
  }
  return { group: g, segments: [] };
}

export class LifeCycleManager {
  constructor(scene, env) {
    this.scene = scene;
    this.env = env;
    this.items = new Map(); // specimenId -> entry
    this.simTime = 0;
  }

  syncSpecimen(spec, visible = true) {
    const stage = stageFromAgeDays(spec.age_days);
    if (stage === 'adult') {
      this.remove(spec.id);
      return null;
    }
    let entry = this.items.get(spec.id);
    if (entry && entry.stage !== stage) {
      this.remove(spec.id);
      entry = null;
    }
    if (!entry) {
      const built = stage === 'egg' ? buildEggMesh() : (stage === 'pupa' ? buildPupaMesh() : buildLarvaMesh(stage));
      const specDim = STAGE_SPECS[stage];
      const ringR = Math.max(0.06, specDim.len * 0.62);
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(ringR, ringR + 0.004, 48),
        new THREE.MeshBasicMaterial({ color: '#ffb347', transparent: true, opacity: 0.7, depthWrite: false })
      );
      ring.visible = false;
      this.scene.add(built.group);
      this.scene.add(ring);

      // Convert initial position into arena cm coordinates if needed, keep strictly inside arena
      const food = (this.env.food && this.env.food[0]) || { x: 1.25, y: 0.75 };
      const ang = Math.random() * Math.PI * 2;
      const dist = stage === 'egg' ? (0.45 + Math.random() * 0.35) : (0.55 + Math.random() * 1.45);
      const x = Number.isFinite(spec.arena_x) ? spec.arena_x : (food.x * 0.6 + dist * Math.cos(ang));
      const y = Number.isFinite(spec.arena_y) ? spec.arena_y : (food.y * 0.6 + dist * Math.sin(ang));
      entry = {
        id: spec.id,
        name: spec.name || spec.id,
        sex: spec.sex || 'female',
        stage,
        age_days: Number(spec.age_days) || 0,
        x, y,
        z: specDim.rad,
        yaw: Number.isFinite(spec.yaw) ? spec.yaw : Math.random() * Math.PI * 2,
        phase: Math.random() * Math.PI * 2,
        turnBias: (Math.random() - 0.5) * 0.4,
        group: built.group,
        segments: built.segments,
        ring,
        specDim,
        visible,
      };
      this.clampToArena(entry);
      this.applyTransform(entry);
      this.items.set(spec.id, entry);
    } else {
      entry.age_days = Number(spec.age_days) || entry.age_days;
      entry.name = spec.name || entry.name;
      entry.visible = visible;
      entry.group.visible = visible;
    }
    return entry;
  }

  remove(id) {
    const e = this.items.get(id);
    if (!e) return;
    this.scene.remove(e.group);
    this.scene.remove(e.ring);
    e.group.traverse(o => { if (o.isMesh) { o.geometry.dispose(); o.material.dispose(); } });
    e.ring.geometry.dispose(); e.ring.material.dispose();
    this.items.delete(id);
  }

  clampToArena(e) {
    const maxR = Math.max(0.5, this.env.arena.radius - e.specDim.len * 0.55 - 0.14);
    const r = Math.hypot(e.x, e.y);
    if (r > maxR) {
      const s = maxR / r;
      e.x *= s; e.y *= s;
      // Steer gently inward away from glass wall
      const inward = Math.atan2(-e.y, -e.x);
      e.yaw = inward + (Math.random() - 0.5) * 0.8;
    }
    // Strictly grounded on floor z = 0
    e.z = e.specDim.rad;
  }

  applyTransform(e) {
    e.group.position.set(e.x, e.y, e.z);
    e.group.rotation.set(0, 0, e.yaw);
    e.group.updateMatrixWorld(true);
    e.ring.position.set(e.x, e.y, 0.003);
  }

  step(dt, adultPoses, selectedId, running) {
    if (running) this.simTime += dt;
    const food = (this.env.food && this.env.food[0]) || { x: 1.25, y: 0.75 };
    const list = [...this.items.values()];

    for (const e of list) {
      e.group.visible = e.visible;
      e.ring.visible = e.visible && e.id === selectedId;
      if (!e.visible) continue;

      if (running && e.specDim.speed > 0) {
        // Peristaltic crawling toward food (L1/L2) or wandering foraging (L3)
        e.phase += dt * (e.stage === 'larva_l1' ? 5.2 : (e.stage === 'larva_l2' ? 4.4 : 3.8));
        const dx = food.x - e.x, dy = food.y - e.y;
        const distFood = Math.hypot(dx, dy);
        let targetYaw = e.yaw;
        if (e.stage === 'larva_l3' && distFood < 0.75) {
          // Wandering L3 larva explores slightly outward before pupariation
          targetYaw = e.yaw + Math.sin(this.simTime * 0.7 + e.phase * 0.1) * 0.5;
        } else if (distFood > 0.35) {
          targetYaw = Math.atan2(dy, dx);
        }
        let dYaw = Math.atan2(Math.sin(targetYaw - e.yaw), Math.cos(targetYaw - e.yaw));
        e.yaw += (dYaw * 0.65 + Math.sin(this.simTime * 1.1 + e.phase * 0.25) * 0.45 + e.turnBias) * dt;
        const stride = 0.55 + 0.45 * Math.max(0, Math.sin(e.phase));
        const v = e.specDim.speed * stride;
        e.x += Math.cos(e.yaw) * v * dt;
        e.y += Math.sin(e.yaw) * v * dt;

        // Animate peristaltic wave along larval segments (posterior -> anterior)
        for (const seg of e.segments) {
          const wave = Math.sin(e.phase - seg.u * Math.PI * 2.2);
          seg.mesh.position.x = seg.baseX + wave * 0.008 * e.specDim.len;
          seg.mesh.scale.set(
            seg.baseScaleX * (1 + 0.14 * wave),
            seg.baseScaleY * (1 - 0.10 * wave),
            seg.baseScaleZ * (1 - 0.08 * wave)
          );
        }
      }
      this.clampToArena(e);
    }

    // Non-overlapping pairwise separation among pre-adult stages
    for (let i = 0; i < list.length; i++) {
      const a = list[i]; if (!a.visible) continue;
      for (let j = i + 1; j < list.length; j++) {
        const b = list[j]; if (!b.visible) continue;
        const minD = (a.specDim.len + b.specDim.len) * 0.52 + 0.05;
        const dx = b.x - a.x, dy = b.y - a.y;
        const d = Math.hypot(dx, dy);
        if (d < minD) {
          const nx = d > 1e-4 ? dx / d : Math.cos(i * 1.7);
          const ny = d > 1e-4 ? dy / d : Math.sin(i * 1.7);
          const push = (minD - d) * 0.52;
          a.x -= nx * push; a.y -= ny * push;
          b.x += nx * push; b.y += ny * push;
          this.clampToArena(a); this.clampToArena(b);
        }
      }
      // Separation from adult flies so no adult stands on or obscures a larva/pupa/egg
      for (const af of adultPoses) {
        const minD = a.specDim.len * 0.55 + 0.24;
        const dx = a.x - af.x, dy = a.y - af.y;
        const d = Math.hypot(dx, dy);
        if (d < minD) {
          const nx = d > 1e-4 ? dx / d : 1;
          const ny = d > 1e-4 ? dy / d : 0;
          a.x = af.x + nx * minD;
          a.y = af.y + ny * minD;
          this.clampToArena(a);
        }
      }
      this.applyTransform(a);
    }
  }

  getProxyList() {
    const out = [];
    for (const e of this.items.values()) {
      if (!e.visible) continue;
      if (e.stage === 'pupa' || e.stage === 'larva_l3' || e.stage === 'larva_l2') {
        out.push({ id: 'lc_' + e.id, x: e.x, y: e.y, z: e.z, yaw: e.yaw, sex: 'n' });
      }
    }
    return out;
  }

  getPose(id) {
    const e = this.items.get(id);
    if (!e || !e.visible) return null;
    return { pos: [e.x, e.y, e.z], yaw: e.yaw, stage: e.stage, camDist: e.specDim.camDist };
  }

  exportTelemetry() {
    const out = [];
    for (const e of this.items.values()) {
      out.push({ id: e.id, x: e.x, y: e.y, z: e.z, yaw: e.yaw, stage: e.stage, visible: e.visible });
    }
    return out;
  }
}
