"""
WormMind 3D physics and behaviour core driven by the MIT-licensed celegans-sim engine
(YesterdaysLemon/celegans-sim, vendored in ./celegans_sim).

Each worm owns one celegans-sim Simulation:
- inextensible active elastica body (48 rigid links, 49 nodes) in low-Reynolds agar (RFT drag)
- 95 body-wall muscle cells driven by the 302-neuron graded-potential connectome
- sensory neurons, proprioceptive wave propagation, RIV-driven omega turns
- pharyngeal pumping (pharynx.py), RIS-gated sleep (sleep.py), and HSN/VC neural egg-laying (egglaying.py)
- male ascaroside pheromone sensing injected into chemosensory neurons (AWA/ASK/ASE/AWC)
  so the nervous system itself decides whether to approach and mate, without scripted muscle steering

Coordinates: celegans-sim works in mm, WormMind scene units are 10 units per mm.
"""
import math
import os
import sys
from dataclasses import replace

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REF = os.path.join(_HERE, "celegans_sim")
if _REF not in sys.path:
    sys.path.insert(0, _REF)

from worm.engine import Simulation  # noqa: E402
from worm.params import Params  # noqa: E402
from worm.world import World  # noqa: E402
from wormmind_fast import install_fast_kernels  # noqa: E402

SCALE = 10.0            # scene units per mm
DISH_RADIUS_MM = 4.0    # 40 scene units
INTERNAL_DT = 0.005     # s, 5 ms neural and body step (stable, >1.1x realtime per worm)
MAX_SUBSTEPS_PER_CALL = 20


def make_params():
    p = Params().with_medium("agar")
    p = replace(p, neural=replace(p.neural, dt=INTERNAL_DT))
    p = replace(p, world=replace(p.world, radius=DISH_RADIUS_MM, grid=128))
    return p


class ReferenceDish:
    """Shared celegans-sim World rebuilt from the WormMind food patches."""

    def __init__(self):
        self.params = make_params()
        self.rng = np.random.default_rng(7)
        self.world = World(self.params.world, self.rng)
        self.version = 0

    def rebuild(self, patches, toxin=None):
        w = World(self.params.world, self.rng)
        w.t = self.world.t
        for p in patches:
            if not p.get("active", True):
                continue
            r_mm = max(0.15, float(p["radius"]) / SCALE)
            w.add_food_patch(float(p["x"]) / SCALE, float(p["z"]) / SCALE, r_mm,
                             density=float(p.get("density", 1.0)), attractant=1.0,
                             length_scale=1.6)
        if toxin is not None:
            w.add_repellent_source(float(toxin[0]) / SCALE, float(toxin[1]) / SCALE,
                                   strength=0.9, length_scale=0.8)
        self.world = w
        self.version += 1
        return w


class ReferenceWorm:
    """One celegans-sim animal plus neural sensory/egg-laying hooks used by WormMind."""

    def __init__(self, dish: ReferenceDish, seed: int, nose_x: float, nose_z: float, facing: float,
                 sex: str = "hermaphrodite", stage: str = "adult"):
        # Body link angles run nose to tail, so the body trails at facing + pi.
        heading = facing + math.pi
        self.sim = Simulation(dish.params, seed=seed, world=dish.world,
                              placement=(nose_x / SCALE, nose_z / SCALE, heading))
        self.world_version = dish.version
        self.sex = sex
        self.stage = stage
        self.accum = 0.0
        self.vigor = 1.0
        self.steer = 0.0          # reserved only for optional 5M Mega cortex readout; 0.0 for bio worms
        self.poke_ant_s = 0.0
        self.poke_post_s = 0.0
        self.pending_contact = np.zeros((self.sim.body.n + 1, 2))
        self._prev_dir = self.sim.direction()
        self._omega_cool = 0.0
        self._rev_cool = 0.0
        self.omega_events = 0
        self.reversal_events = 0

        # Neural egg-laying tracking (driven by sim.egglaying: HSNL/R + VC01-05 + serotonin + pharynx)
        self._laid_seen = int(self.sim.egglaying.laid)
        self.pending_eggs = 0
        self.can_lay_eggs = (sex == "hermaphrodite" and stage == "adult")
        if not self.can_lay_eggs:
            self.sim.egglaying.eggs = 0.0
        self.mated_boost = 1.0    # 1.5 when cross-fertilized by male sperm

        # Male ascaroside pheromone sensory state (injected into chemosensory neurons, not muscles)
        self.pheromone_level = 0.0
        self._prev_pheromone = 0.0
        self.tail_mate_contact = 0.0
        conn = self.sim.conn
        def _idx(*names):
            return np.asarray([conn.index[n] for n in names if n in conn.index], dtype=np.intp)
        self._idx_awa = _idx("AWAL", "AWAR")
        self._idx_ask = _idx("ASKL", "ASKR")
        self._idx_asel = _idx("ASEL")
        self._idx_aser = _idx("ASER")
        self._idx_awc = _idx("AWCL", "AWCR")
        self._idx_post_touch = _idx("PLML", "PLMR", "PVM", "PHAL", "PHAR")
        self._idx_mating_circuit = _idx("AWAL", "AWAR", "ASKL", "ASKR", "PLML", "PLMR", "AVAL", "AVAR", "AVDL", "AVDR", "PVCL", "PVCR")
        self._idx_hsn = _idx("HSNL", "HSNR")
        self._idx_vc = _idx("VC01", "VC02", "VC03", "VC04", "VC05")

        install_fast_kernels(self.sim)
        self._wrap_muscles()
        self._install_contact_hook()
        self._install_sensory_hook()
        # Let the body settle into its gait
        for _ in range(int(0.4 / INTERNAL_DT)):
            self._one_step()
        # Discard any startup transient egg-laying count before live sim starts
        self._laid_seen = int(self.sim.egglaying.laid)
        self.pending_eggs = 0

    def set_reproductive_state(self, sex: str, stage: str, mated: bool):
        self.sex = sex
        self.stage = stage
        self.can_lay_eggs = (sex == "hermaphrodite" and stage == "adult")
        self.mated_boost = 1.5 if mated else 1.0
        if not self.can_lay_eggs:
            self.sim.egglaying.eggs = 0.0
        elif self.sim.egglaying.eggs < 1.0 and self.sim.food_eaten < 0.01:
            # Newly matured adult hermaphrodite begins with initial fertilized oocytes
            self.sim.egglaying.eggs = float(self.sim.egglaying.p.eggs_initial)

    # muscles: senescence and stage vigor scale the active bending moment
    def _wrap_muscles(self):
        muscles = self.sim.muscles
        orig = muscles.joint_moment
        ref = self

        def joint_moment(kappa_rate=None):
            m = orig(kappa_rate)
            if ref.steer != 0.0:
                m = np.array(m, dtype=float, copy=True)
                n = len(m)
                head = np.exp(-0.5 * (np.arange(n) / max(1.0, n * 0.16)) ** 2)
                m = m + ref.steer * head
            return m * ref.vigor
        muscles.joint_moment = joint_moment

    # worm-worm contact forces are injected into the body step as node forces
    def _install_contact_hook(self):
        body = self.sim.body
        orig = body.step
        ref = self

        def step(muscle_torque, dt=None, node_forces=None):
            extra = ref.pending_contact
            if np.any(extra):
                node_forces = extra if node_forces is None else node_forces + extra
            return orig(muscle_torque, dt=dt, node_forces=node_forces)
        body.step = step

    # male pheromone & copulatory contact injected into sensory neurons (NOT muscles)
    def _install_sensory_hook(self):
        senses = self.sim.senses
        orig = senses.sense
        ref = self

        def sense(world, nodes, contact, *args, **kwargs):
            if np.any(ref.pending_contact):
                contact = contact + ref.pending_contact
            I = orig(world, nodes, contact, *args, **kwargs)
            if ref.sex == "male" and ref.stage in ("L4", "adult"):
                p_now = float(ref.pheromone_level)
                dp = (p_now - ref._prev_pheromone) / max(INTERNAL_DT, 1e-4)
                ref._prev_pheromone = p_now
                if p_now > 1e-4:
                    # Ascaroside sex pheromone sensed via AWA/ASK (ON) and ASE/AWC (gradient klinokinesis)
                    if ref._idx_awa.size:
                        I[ref._idx_awa] += 0.35 * p_now
                    if ref._idx_ask.size:
                        I[ref._idx_ask] += 0.30 * p_now
                    if dp > 0.0 and ref._idx_asel.size:
                        I[ref._idx_asel] += min(0.45, 0.25 * dp)
                    elif dp < 0.0:
                        fall = min(0.45, 0.25 * (-dp))
                        if ref._idx_aser.size:
                            I[ref._idx_aser] += fall
                        if ref._idx_awc.size:
                            I[ref._idx_awc] += 0.5 * fall
                if ref.tail_mate_contact > 0.0 and ref._idx_post_touch.size:
                    I[ref._idx_post_touch] += 0.40 * ref.tail_mate_contact
            return I
        senses.sense = sense

    def attach_world(self, dish: ReferenceDish):
        if self.world_version != dish.version:
            self.sim.world = dish.world
            self.world_version = dish.version

    def _one_step(self):
        s = self.sim
        if self.poke_ant_s > 0.0:
            s.poke("anterior", 1.0)
            self.poke_ant_s -= INTERNAL_DT
        if self.poke_post_s > 0.0:
            s.poke("posterior", 1.0)
            self.poke_post_s -= INTERNAL_DT
        req = s.prepare_step()
        captured = s.world.eat(req.x, req.y, req.amount) if req is not None else 0.0
        # Only adult hermaphrodites accumulate and lay eggs via HSN/VC neural circuit
        if not self.can_lay_eggs:
            s.egglaying.eggs = 0.0
        elif self.mated_boost > 1.0 and captured > 0.0:
            # Cross-fertilized hermaphrodites convert food into eggs more efficiently
            s.egglaying.eggs = min(
                s.egglaying.p.uterus_capacity,
                s.egglaying.eggs + (self.mated_boost - 1.0) * s.egglaying.p.eggs_per_food * captured,
            )
        s.finish_step(captured)
        if self.can_lay_eggs:
            cur_laid = int(s.egglaying.laid)
            if cur_laid > self._laid_seen:
                self.pending_eggs += (cur_laid - self._laid_seen)
                self._laid_seen = cur_laid
        else:
            s.egglaying.eggs = 0.0
            self._laid_seen = int(s.egglaying.laid)

        d = s.direction()
        self._rev_cool = max(0.0, self._rev_cool - INTERNAL_DT)
        self._omega_cool = max(0.0, self._omega_cool - INTERNAL_DT)
        if d == "backward" and self._prev_dir != "backward" and self._rev_cool <= 0.0:
            self.reversal_events += 1
            self._rev_cool = 1.0
        k = s.body.curvature()
        head_k = float(np.max(np.abs(k[: max(3, len(k) // 4)])))
        if head_k > 9.0 and self._omega_cool <= 0.0:
            self.omega_events += 1
            self._omega_cool = 2.5
        if d != "still":
            self._prev_dir = d

    def consume_laid_eggs(self) -> int:
        n = self.pending_eggs
        self.pending_eggs = 0
        return n

    def egglaying_readout(self) -> dict:
        act = np.asarray(self.sim.nervous.activation(), dtype=np.float32)
        hsn = float(act[self._idx_hsn].mean()) if self._idx_hsn.size else 0.0
        vc = float(act[self._idx_vc].mean()) if self._idx_vc.size else 0.0
        ro = self.sim.egglaying.readout()
        return {
            "vm": round(float(ro.get("vm", 0.0)), 3),
            "eggs_held": round(float(ro.get("eggs_held", 0.0)), 2),
            "in_phase": bool(ro.get("egl_active", 0.0) > 0.5),
            "resource": round(float(ro.get("egl_resource", 0.0)), 3),
            "hsn_activity": round(hsn, 3),
            "vc_activity": round(vc, 3),
            "can_lay": bool(self.can_lay_eggs),
        }

    def mating_neural_drive(self) -> float:
        act = np.asarray(self.sim.nervous.activation(), dtype=np.float32)
        if self._idx_mating_circuit.size == 0:
            return 0.0
        base = float(act[self._idx_mating_circuit].mean())
        da = float(self.sim.modulators.level.get("dopamine", 0.2))
        return float(min(1.0, base + 0.25 * da))

    def advance(self, dt: float):
        self.accum += dt
        n = int((self.accum + 1e-10) / INTERNAL_DT)
        if n > MAX_SUBSTEPS_PER_CALL:
            n = MAX_SUBSTEPS_PER_CALL
        self.accum -= n * INTERNAL_DT
        for _ in range(n):
            self._one_step()

    def nodes_scene(self) -> np.ndarray:
        return self.sim.body.nodes() * SCALE

    def translate(self, dx_scene: float, dz_scene: float):
        self.sim.body.pos = self.sim.body.pos + np.array([dx_scene / SCALE, dz_scene / SCALE])
        self.sim._nodes = self.sim.body.nodes()

    def food_at_head(self) -> float:
        n = self.sim._nodes[0]
        return float(self.sim.world.sample(self.sim.world.food, n[0], n[1]))
