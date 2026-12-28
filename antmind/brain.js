/*
 * Diagnostic ant controller, NOT a reconstruction of a whole ant connectome.
 * CentralComplexModel and PathIntegration ported from Xuelong Sun, I2Bot
 * controllers/I2Bot/navigation.py (61afe007dd8ab4d7b9b179d6223c34c318f5dc68)
 * Copyright (c) 2024 Xuelong Sun, MIT. See I2Bot-license.txt.
 * Basis: Stone et al. (2017), doi:10.1016/j.cub.2017.08.052, a bee CX model.
 * Same weights, offset projections, zero noise. Speed and dt are rescaled
 * for a small walking arena. Bilateral odor replaces images for beacon
 * steering. Foraging, tactile escape and metabolism below are model additions.
 */
(() => {
  'use strict';
  const unit = x => Math.max(0, Math.min(1, x));
  const signed = x => Math.max(-1, Math.min(1, x));
  const sigmoid = x => 1 / (1 + Math.exp(-x));
  const cos = Float64Array.from({ length: 8 }, (_, i) => Math.cos(i * Math.PI / 4));
  const inh = cos.map(c => (1 - c) / 2);
  class AntBrain {
    constructor() {
      this.silent = false;
      this.carrying = false;
      this.delivered = 0;
      this.energy = .86;
      this.modulators = { dopamine: .12, octopamine: .55, serotonin: .4 };
      const a = this.activity = new Float64Array(88);
      this.tl2 = a.subarray(0, 16);
      this.cl1 = a.subarray(16, 32);
      this.I_tb1 = a.subarray(32, 40);
      this.II_tb1 = a.subarray(40, 48);
      this.tn1 = a.subarray(48, 50);
      this.tn2 = a.subarray(50, 52);
      this.cpu4 = a.subarray(52, 68);
      this.cpu1 = a.subarray(68, 84);
      this.motor = new Float64Array(2);
      this.memory = new Float64Array(16).fill(.5);
      this.desired_heading_memory = new Float64Array(16);
      this.current_heading_memory = this.I_tb1;
      this.next = new Float64Array(8);
      this.t = this.touch = this.turnBias = this.reward = 0;
      this.lastOdor = null;
      this.outputs = { left: 0, right: 0 };
    }
    global_current_heading(yaw) {
      const t = this.I_tb1;
      for (let i=0; i<8; i++) {
        const c = Math.cos(yaw - i*Math.PI/4);
        const tl = this.tl2[i] = this.tl2[i+8] = sigmoid(6.8*c - 3);
        const cl = this.cl1[i] = this.cl1[i+8] = sigmoid(.5 - 3*tl);
        let recurrent = 0;
        for (let j=0; j<8; j++) recurrent += inh[(j-i)&7]*t[j];
        this.next[i] = sigmoid(5*(.667*(cl+cl) - .333*recurrent));
      }
      t.set(this.next);
      return t;
    }
    local_current_heading(phaseRad) {
      for (let i=0; i<8; i++)
        this.II_tb1[i] = sigmoid(3*Math.cos(phaseRad - i*Math.PI/4) + 1);
      return this.II_tb1;
    }
    integrate(dt, yaw, speed) {
      // The supplied odometer is longitudinal. Project onto the two TN axes.
      const vx = speed*Math.cos(yaw)/10, vy = speed*Math.sin(yaw)/10;
      for (let side=0; side<2; side++) {
        const a = yaw + (side ? -1 : 1)*Math.PI/4;
        const flow = vx*Math.cos(a) + vy*Math.sin(a);
        this.tn1[side] = unit((1-flow)*.5);
        this.tn2[side] = unit(flow);
        // I2Bot memory_gain 0.04 per integration interval (40 ms here).
        const gain = .04 * dt/.04 * (.5-this.tn1[side]);
        for (let i=0; i<8; i++) {
          const j = side*8+i;
          this.cpu4[j] = this.memory[j] =
            unit(this.memory[j] + gain*(.5-this.I_tb1[i]));
        }
      }
    }
    steering_circuit_out() {
      const dh = this.desired_heading_memory, ch = this.current_heading_memory;
      let l=0, r=0;
      // CPU1a at indices 1..14, crossed CPU1b at 0 and 15.
      for (let i=0; i<8; i++) {
        l += this.cpu1[i] = sigmoid(5*dh[8+((i+7)&7)]*(1-ch[i])-2.5);
        r += this.cpu1[8+i] = sigmoid(5*dh[(i+1)&7]*(1-ch[i])-2.5);
      }
      this.motor[0]=l;
      this.motor[1]=r;
      return (l-r)*.25;
    }
    step(dt, s) {
      const out = this.outputs, a = this.activity, m = this.modulators;
      const heading = this.silent ? null : this.compass.read(s.yaw,s.turn,dt);
      if (heading==null) {
        this.compass.reset();
        a.fill(0); this.motor.fill(0);
        out.left=out.right=0;
        return out;
      }
      this.t += dt;
      const l = unit(s.left), r = unit(s.right);
      const wl = unit(s.wallL), wr = unit(s.wallR), danger = Math.max(wl,wr);
      const odor = (l+r)*.5;
      const contrast = (l-r)/(.001+l+r);
      const declining = (this.lastOdor ?? odor) - odor;
      this.lastOdor = odor;
      this.global_current_heading(heading);
      this.integrate(dt,heading,s.speed);
      if (s.nest) this.memory.fill(.5);
      if (!this.carrying && s.food || this.carrying && s.nest) {
        if (this.carrying) this.delivered++;
        this.carrying = !this.carrying;
        this.reward = 1;
        this.lastOdor = null;
        m.dopamine=1;
      }
      this.reward *= Math.exp(-dt/.18);
      this.energy = unit(this.energy + dt*((s.food ? this.reward*.55 : 0)
          - .0006 - .0005*Math.abs(s.speed) - .00022*Math.abs(s.turn)));
      m.dopamine += (unit(.08+.45*odor)-m.dopamine)*(1-Math.exp(-dt/.42));
      m.octopamine += (unit(.46+.4*danger+.25*(1-this.energy))-m.octopamine)*(1-Math.exp(-dt/.15));
      m.serotonin += (unit(.12+.48*this.energy+.4*this.reward)-m.serotonin)*(1-Math.exp(-dt/.4));
      // Compare bilateral odor. A small scan resolves a beacon exactly behind
      // the animal, where the left/right error alone is ambiguous.
      const scan = .13*Math.sin(5.1*this.t) + .08*Math.sin(10.3*this.t);
      const loss = unit(declining/(dt*(odor+.01)));
      // Tactile receptor persistence and bilateral competition keep the
      // heading cue unambiguous in symmetric frontal contact.
      this.touch += (danger-this.touch)*(1-Math.exp(-dt/(danger > this.touch ? .012 : .12)));
      const avoid = unit((this.touch-.1-.58*unit((odor-.5)*3))*3.8);
      const side = (wr-wl)*9 + .04*scan + .22*this.turnBias;
      this.turnBias += (Math.tanh(12*side)-this.turnBias)*(1-Math.exp(-dt/.035));
      const seek = 1.64*Math.tanh(16*contrast)+scan;
      const cast = Math.max(this.reward,loss) * unit(1-10*Math.abs(contrast));
      // Resolve an ambiguous receding odor by continuing the current scan.
      const scanSign = Math.tanh(10*(scan + .24*s.turn));
      const orient = seek + cast*(scanSign*1.5-seek);
      const offset = orient + avoid*(1.55*this.turnBias-orient);
      this.local_current_heading(heading + offset);
      const home = this.carrying ? .51*unit((.76-odor)/.5)*(1-avoid)*(1-cast) : 0;
      for (let j=0; j<16; j++) {
        const cue = 1-this.II_tb1[j&7];
        this.desired_heading_memory[j] = home*this.cpu4[j]+(1-home)*cue;
      }
      const command = this.steering_circuit_out();
      // I2Bot provides differential steering. Common-mode CPU1 recruitment
      // drives locomotion here, attenuated by bilateral motor antagonism.
      // Both motor components vanish if the CPU1 projection is silenced.
      const total = this.motor[0]+this.motor[1];
      const steer = Math.tanh(3.35*command);
      const vigor = unit(.77+.25*m.octopamine+.08*m.dopamine) * (.55+.45*this.energy);
      const drive = vigor*Math.tanh(.67*total)*(1-.98*Math.abs(steer))*(1-.82*this.reward);
      const fade = 1-Math.exp(-dt/.026);
      out.left += (signed(drive-steer)-out.left)*fade;
      out.right += (signed(drive+steer)-out.right)*fade;
      a[84]=Math.max(0,out.left); a[85]=Math.max(0,-out.left);
      a[86]=Math.max(0,out.right); a[87]=Math.max(0,-out.right);
      return out;
    }
  }
  globalThis.AntBrain = AntBrain;
})();

