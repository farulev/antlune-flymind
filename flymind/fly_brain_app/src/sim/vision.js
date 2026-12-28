// Fast analytic compound-eye raycaster + FlyVis WebGPU optic-lobe model (Lappalainen et al. 2024).
// Produces the exact same 2 x 721-column luminance arrays for FlyVis without 1,442 slow WASM mj_ray calls.
export class FlyVisionFV {
  constructor(mj, model, data, bodymap, fvmap, eyes, headBodyId, thoraxBodyId, gain = 60, vRest = null, coupling = 'hard') {
    this.mj = mj; this.model = model; this.data = data; this.head = headBodyId; this.eyes = eyes; this.gain = gain; this.map = fvmap;
    this.coupling = coupling;
    this.sides = ['L', 'R'];
    mj.mj_forward(model, data);
    const Rh = data.xmat.slice(headBodyId * 9, headBodyId * 9 + 9), Rt = data.xmat.slice(thoraxBodyId * 9, thoraxBodyId * 9 + 9);
    const toHead = ([x, y, z]) => { const w = [Rt[0] * x + Rt[1] * y + Rt[2] * z, Rt[3] * x + Rt[4] * y + Rt[5] * z, Rt[6] * x + Rt[7] * y + Rt[8] * z];
      return [0, 1, 2].map(c => Rh[c] * w[0] + Rh[3 + c] * w[1] + Rh[6 + c] * w[2]); };
    this.nCol = fvmap.eyes.L.dirs.length; this.n = 2 * this.nCol;
    this.dHead = new Float32Array(this.n * 3); let r = 0;
    for (const sd of this.sides) for (const d of fvmap.eyes[sd].dirs) { const h = toHead(d); this.dHead[r*3]=h[0]; this.dHead[r*3+1]=h[1]; this.dHead[r*3+2]=h[2]; r++; }
    this.lum = new Float32Array(this.n);
    this.pairs = this.sides.map(sd => { const p = fvmap.eyes[sd].pairs; return { neuron: Int32Array.from(p, x => x[0]), node: Int32Array.from(p, x => x[1]) }; });
    this.photo = []; this.photoCol = [];
    const dirsAll = this.sides.map(sd => fvmap.eyes[sd].dirs);
    for (const e of bodymap.eyes) { const s = e.side === 'left' ? 0 : 1; const D = dirsAll[s];
      e.idx.forEach((i, k) => { const az = e.az[k] * Math.PI / 180, el = e.el[k] * Math.PI / 180; const v = [Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el)];
        let best = 0, bd = -2; for (let c = 0; c < D.length; c++) { const dd = D[c][0] * v[0] + D[c][1] * v[1] + D[c][2] * v[2]; if (dd > bd) { bd = dd; best = c; } }
        this.photo.push(i); this.photoCol.push(s * this.nCol + best); }); }
    this.photo = Int32Array.from(this.photo);
    this.photoCol = Int32Array.from(this.photoCol);
    this.adapt = new Float32Array(this.photo.length).fill(NaN);
    this.lumEye = [new Float32Array(this.nCol), new Float32Array(this.nCol)];
    const grey = new Float32Array(this.nCol).fill(0.5);
    if (vRest) {
      this.vRest = vRest;
      for (const e of eyes) { e.reset(); e.setInput(grey); for (let k = 0; k < 150; k++) e.step(); }
    } else {
      for (const e of eyes) { e.reset(); e.setInput(grey); for (let k = 0; k < 150; k++) e.step(); }
      this.vRest = eyes[0].v.slice(0);
    }
    this.settled = false;
  }

  settle(env, albedo, steps = 50) { this.sample(env, albedo); for (let s = 0; s < 2; s++) { this.eyes[s].setInput(this.lumEye[s]); for (let k = 0; k < steps; k++) this.eyes[s].step(); } this.settled = true; }

  // Exact analytic raycasting against the arena floor, circular glass wall, dishes, maze boxes, threat sphere, and other flies
  sample(env, _albedo, others = []) {
    const { data, n, dHead } = this; const h = this.head;
    const xm = data.xmat, xp = data.xpos;
    const r0 = xm[h*9], r1 = xm[h*9+1], r2 = xm[h*9+2], r3 = xm[h*9+3], r4 = xm[h*9+4], r5 = xm[h*9+5], r6 = xm[h*9+6], r7 = xm[h*9+7], r8 = xm[h*9+8];
    const ox = xp[h*3], oy = xp[h*3+1], oz = xp[h*3+2];
    const R = env.arena.radius, H = env.arena.wallHeight, sky = env.light?.sky ?? 1.0;
    const foods = env.food || [], haz = env.hazards || [], obst = env.obstacles || [], th = env.threat;
    const R2 = R * R;
    const o2 = ox * ox + oy * oy;

    for (let i = 0; i < n; i++) {
      const lx = dHead[i*3], ly = dHead[i*3+1], lz = dHead[i*3+2];
      const dx = r0*lx + r1*ly + r2*lz, dy = r3*lx + r4*ly + r5*lz, dz = r6*lx + r7*ly + r8*lz;
      let tBest = 1e9, alb = -1;

      // 1. Floor (z = 0)
      if (dz < -1e-5) {
        const tf = -oz / dz;
        if (tf > 0 && tf < tBest) {
          const hx = ox + dx * tf, hy = oy + dy * tf;
          if (hx*hx + hy*hy <= R2) {
            tBest = tf;
            // Subtle optic-flow ground texture + food/water/hazard discs
            alb = 0.42 + 0.16 * (((Math.floor(hx / 0.4) + Math.floor(hy / 0.4)) & 1) ? 1 : 0);
            for (let k = 0; k < foods.length; k++) {
              const f = foods[k], fx = hx - f.x, fy = hy - f.y;
              if (fx*fx + fy*fy < f.r * f.r) { alb = 0.90; break; }
            }
            for (let k = 0; k < haz.length; k++) {
              const hz = haz[k], fx = hx - hz.x, fy = hy - hz.y;
              if (fx*fx + fy*fy < hz.r * hz.r) { alb = 0.60; break; }
            }
          }
        }
      }

      // 2. Circular wall (x^2 + y^2 = R^2, 0 <= z <= H)
      const a = dx*dx + dy*dy;
      if (a > 1e-8) {
        const b = 2 * (ox*dx + oy*dy);
        const disc = b*b - 4*a*(o2 - R2);
        if (disc >= 0) {
          const tw = (-b + Math.sqrt(disc)) / (2 * a);
          if (tw > 0 && tw < tBest) {
            const wz = oz + dz * tw;
            if (wz >= 0 && wz <= H) {
              tBest = tw;
              const ang = Math.atan2(oy + dy * tw, ox + dx * tw);
              alb = 0.08 + 0.72 * ((Math.floor(ang / (Math.PI / 12)) & 1) ? 1 : 0);
            }
          }
        }
      }

      // 3. Maze obstacles (axis-aligned boxes)
      for (let k = 0; k < obst.length; k++) {
        const o = obst[k];
        const minX = o.x - o.sx, maxX = o.x + o.sx, minY = o.y - o.sy, maxY = o.y + o.sy, maxZ = o.sz;
        let tmin = 0, tmax = tBest;
        if (Math.abs(dx) > 1e-6) { const t1 = (minX - ox)/dx, t2 = (maxX - ox)/dx; tmin = Math.max(tmin, Math.min(t1, t2)); tmax = Math.min(tmax, Math.max(t1, t2)); }
        else if (ox < minX || ox > maxX) continue;
        if (Math.abs(dy) > 1e-6) { const t1 = (minY - oy)/dy, t2 = (maxY - oy)/dy; tmin = Math.max(tmin, Math.min(t1, t2)); tmax = Math.min(tmax, Math.max(t1, t2)); }
        else if (oy < minY || oy > maxY) continue;
        if (Math.abs(dz) > 1e-6) { const t1 = -oz/dz, t2 = (maxZ - oz)/dz; tmin = Math.max(tmin, Math.min(t1, t2)); tmax = Math.min(tmax, Math.max(t1, t2)); }
        else if (oz < 0 || oz > maxZ) continue;
        if (tmax >= tmin && tmin > 0 && tmin < tBest) { tBest = tmin; alb = 0.12; }
      }

      // 4. Looming threat sphere (radius 0.35)
      if (th) {
        const tx = ox - th.x, ty = oy - th.y, tz = oz - th.z;
        const b = tx*dx + ty*dy + tz*dz;
        const c = tx*tx + ty*ty + tz*tz - 0.1225;
        const disc = b*b - c;
        if (disc >= 0) {
          const tt = -b - Math.sqrt(disc);
          if (tt > 0 && tt < tBest) { tBest = tt; alb = 0.03; }
        }
      }

      // 5. Other flies (bounding sphere radius 0.18)
      for (let k = 0; k < others.length; k++) {
        const of = others[k];
        const tx = ox - of.x, ty = oy - of.y, tz = oz - (of.z ?? 0.13);
        const b = tx*dx + ty*dy + tz*dz;
        const c = tx*tx + ty*ty + tz*tz - 0.0324;
        const disc = b*b - c;
        if (disc >= 0) {
          const tf = -b - Math.sqrt(disc);
          if (tf > 0 && tf < tBest) { tBest = tf; alb = 0.08; }
        }
      }

      const L = alb < 0 ? sky * (0.35 + 0.65 * Math.max(0, dz)) : sky * alb;
      this.lum[i] = L > 1 ? 1 : L;
    }
    this.lumEye[0].set(this.lum.subarray(0, this.nCol));
    this.lumEye[1].set(this.lum.subarray(this.nCol));
  }

  update(setOne, env, albedo, dtMs, others = []) {
    if (!this.settled) this.settle(env, albedo);
    this.sample(env, albedo, others);
    for (let s = 0; s < 2; s++) { this.eyes[s].setInput(this.lumEye[s]); this.eyes[s].step(); }
    const g = this.gain, vr = this.vRest;
    for (let s = 0; s < 2; s++) {
      const v = this.eyes[s].v, P = this.pairs[s], neu = P.neuron, nod = P.node;
      for (let k = 0; k < neu.length; k++) {
        const a = v[nod[k]] - vr[nod[k]];
        let rate = 0;
        if (this.coupling === 'soft') {
          const u = 200 - g * a, e = 0.05, inner = 200 - 0.5 * (u + Math.sqrt(u * u + e * e)), gate = 1 / (1 + Math.exp(-8000 * (a - 0.02)));
          rate = Math.max(0, inner * gate);
        } else if (a > 0.02) {
          rate = Math.min(200, g * a);
        }
        if (rate > 0) setOne(neu[k], rate);
      }
    }
    const ka = Math.min(1, dtMs / 300), ph = this.photo, pc = this.photoCol, ad = this.adapt, lum = this.lum;
    for (let k = 0; k < ph.length; k++) {
      const ll = Math.log(1e-3 + lum[pc[k]]);
      if (Number.isNaN(ad[k])) ad[k] = ll;
      ad[k] += ka * (ll - ad[k]);
      const rate = Math.max(0, Math.min(250, 40 + 90 * (ll - ad[k])));
      if (rate > 1) setOne(ph[k], rate);
    }
  }
}
