"""
Antlune WormMind 3D - C. elegans Graded-Potential Connectome & Agar RFT Biomechanics Engine

Implements:
- Real 302-neuron graded-potential + gap-junction dynamics (Cook et al. 2019 connectome)
- 95 body-wall muscle cells driving a 28-segment (29-node) viscoelastic nematode spine
- Resistive Force Theory (RFT) anisotropic agar drag (C_N / C_T ~ 14) so dorsal-ventral
  sinusoidal undulations in the horizontal agar plane genuinely propel the worm without ice-skating
- Authentic C. elegans behaviors: forward crawling, reversal, omega-turn / pirouette,
  klinokinesis + weathervane chemotaxis, basal & enhanced slowing on bacterial food lawn,
  pharyngeal terminal bulb pumping, ASH osmotic/toxin avoidance, AFD thermosensation,
  short-term synaptic depression (habituation), and RIS/ALA quiescence
- Online reward-modulated synaptic plasticity (continual learning) persisted on disk
"""
import json
import math
import os
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from wormmind_connectome import CElegansConnectome
from wormmind_mega import WormMegaCortex, N_MEGA, N_TOTAL
from wormmind_celegans import ReferenceDish, ReferenceWorm, SCALE as REF_SCALE
from wormmind_pool import WormWorkerPool, RemoteReferenceWorm

MODE_LABELS = {"bio": "302 Био", "mega5m": "5M Мега", "supermind": "LLM Сверхразум"}
MODE_NEURONS = {"bio": 302, "mega5m": N_TOTAL, "supermind": 302}

# Developmental stages (Witvliet et al., Nature 2021): body scale and active neuron counts
STAGES = ("L1", "L2", "L3", "L4", "dauer", "adult")
STAGE_LENGTH = {"L1": 0.25, "L2": 0.38, "L3": 0.55, "L4": 0.78, "dauer": 0.48, "adult": 1.0}
STAGE_RADIUS = {"L1": 0.30, "L2": 0.42, "L3": 0.58, "L4": 0.80, "dauer": 0.55, "adult": 1.0}
STAGE_NEURONS_HERM = {"L1": 222, "L2": 255, "L3": 280, "L4": 298, "dauer": 280, "adult": 302}
STAGE_NEURONS_MALE = {"L1": 222, "L2": 255, "L3": 288, "L4": 365, "dauer": 288, "adult": 385}
STAGE_RU = {"L1": "Личинка L1", "L2": "Личинка L2", "L3": "Личинка L3", "L4": "Личинка L4", "dauer": "Дауэр", "adult": "Взрослый"}
SEX_RU = {"hermaphrodite": "Гермафродит", "male": "Самец"}
NEXT_STAGE = {"L1": "L2", "L2": "L3", "L3": "L4", "L4": "adult"}
# Accelerated stage durations in simulation seconds (real: L1 ~12 h, L2 ~8 h, L3 ~8 h, L4 ~10 h)
STAGE_DURATION_S = {"L1": 45.0, "L2": 38.0, "L3": 38.0, "L4": 45.0}
MOLT_LETHARGUS_S = 2.5
EGG_HATCH_S = 30.0
MAX_WORMS = None
MAX_EGGS = None


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class AgarEnvironment:
    """
    Petri dish agar arena (radius = 40.0 scene units = 4.0 mm; worm length = 10.0 units = 1.0 mm).
    """

    def __init__(self, radius: float = 40.0):
        self.radius = radius
        # E. coli OP50 bacterial food lawn
        self.food_pos = np.array([15.0, -10.0], dtype=np.float32)
        self.food_radius = 8.5
        self.food_strength = 1.0
        self.food_active = True

        # Osmotic / toxin repellent zone
        self.toxin_pos = np.array([-14.0, 12.0], dtype=np.float32)
        self.toxin_radius = 7.0
        self.toxin_active = False

        # Thermal gradient (AFD prefers 20.0 C)
        self.thermal_active = False
        self.thermal_pref_c = 20.0
        self.thermal_center_x = 18.0  # where T = 20 C sits

        # Active trial label for UI
        self.active_trial = "free"

        # Visible, draggable bacterial patches (кормушки). The first one mirrors food_pos.
        self.food_patches = [{
            "id": "food-1", "x": float(self.food_pos[0]), "z": float(self.food_pos[1]),
            "radius": self.food_radius, "active": True, "density": 1.0,
        }]
        self.next_patch_idx = 2
        self.patches_dirty = True

    def sync_primary_patch(self):
        if self.food_patches:
            p0 = self.food_patches[0]
            p0["x"] = float(self.food_pos[0])
            p0["z"] = float(self.food_pos[1])
            p0["active"] = bool(self.food_active)
            self.patches_dirty = True

    def food_concentration(self, x: float, z: float) -> Tuple[float, bool]:
        odor = 0.0
        on_lawn = False
        for p in self.food_patches:
            if not p.get("active", True):
                continue
            dx = x - float(p["x"])
            dz = z - float(p["z"])
            d2 = dx * dx + dz * dz
            odor = max(odor, self.food_strength * math.exp(-d2 / (2.0 * 24.0 * 24.0)))
            if math.sqrt(d2) < float(p["radius"]):
                on_lawn = True
        return odor, on_lawn

    def patch_action(self, action: str, pid=None, x=None, z=None) -> dict:
        lim = self.radius - 3.0
        if action == "add":
            if len(self.food_patches) >= 8:
                return {"ok": False, "error": "limit"}
            px = clamp(float(x if x is not None else 0.0), -lim, lim)
            pz = clamp(float(z if z is not None else 0.0), -lim, lim)
            pid = f"food-{self.next_patch_idx}"
            self.next_patch_idx += 1
            self.food_patches.append({"id": pid, "x": px, "z": pz, "radius": 7.0, "active": True, "density": 1.0})
        elif action == "move":
            for p in self.food_patches:
                if p["id"] == pid:
                    if x is not None:
                        p["x"] = clamp(float(x), -lim, lim)
                    if z is not None:
                        p["z"] = clamp(float(z), -lim, lim)
                    if p is self.food_patches[0]:
                        self.food_pos = np.array([p["x"], p["z"]], dtype=np.float32)
        elif action == "remove":
            if len(self.food_patches) > 1:
                self.food_patches = [p for p in self.food_patches if p["id"] != pid]
                p0 = self.food_patches[0]
                self.food_pos = np.array([p0["x"], p0["z"]], dtype=np.float32)
        self.patches_dirty = True
        return {"ok": True, "patches": self.patches_dict()}

    def patches_dict(self) -> list:
        return [{
            "id": p["id"], "x": round(float(p["x"]), 2), "z": round(float(p["z"]), 2),
            "radius": float(p["radius"]), "active": bool(p.get("active", True)),
        } for p in self.food_patches]

    def toxin_concentration(self, x: float, z: float) -> float:
        if not self.toxin_active:
            return 0.0
        dx = x - float(self.toxin_pos[0])
        dz = z - float(self.toxin_pos[1])
        d2 = dx * dx + dz * dz
        return math.exp(-d2 / (2.0 * (self.toxin_radius * 0.85) ** 2))

    def temperature_c(self, x: float, z: float) -> float:
        if not self.thermal_active:
            return self.thermal_pref_c
        # Linear gradient across dish: 16 C on left to 24 C on right, 20 C at thermal_center_x
        return self.thermal_pref_c + (x - self.thermal_center_x) * 0.12

    def to_dict(self) -> dict:
        return {
            "radius": self.radius,
            "active_trial": self.active_trial,
            "food_patches": self.patches_dict(),
            "food": {
                "active": self.food_active,
                "x": round(float(self.food_pos[0]), 2),
                "z": round(float(self.food_pos[1]), 2),
                "radius": self.food_radius,
                "strength": round(self.food_strength, 2),
            },
            "toxin": {
                "active": self.toxin_active,
                "x": round(float(self.toxin_pos[0]), 2),
                "z": round(float(self.toxin_pos[1]), 2),
                "radius": self.toxin_radius,
            },
            "thermal": {
                "active": self.thermal_active,
                "pref_c": self.thermal_pref_c,
                "center_x": self.thermal_center_x,
            },
        }


class WormSpecimen:
    """
    One individual C. elegans specimen with its own 302-neuron graded-potential brain,
    95 body-wall muscles, 28-segment agar RFT body, neuromodulators, and plasticity.
    """

    N_SEGMENTS = 28
    N_NODES = 29
    BODY_LENGTH = 10.0  # 10 scene units = 1.0 mm

    def __init__(
        self,
        worm_id: str,
        name: str,
        mode: str,
        connectome: CElegansConnectome,
        start_x: float = -10.0,
        start_z: float = 4.0,
        start_heading: float = 0.2,
        sex: str = "hermaphrodite",
        stage: str = "adult",
    ):
        self.sex = sex if sex in SEX_RU else "hermaphrodite"
        self.stage = stage if stage in STAGES else "adult"
        self.stage_age_s = 0.0
        self.molt_timer = 0.0
        self.starved_s = 0.0
        self.egg_timer = float(np.random.uniform(4.0, 10.0))
        self.eggs_laid = 0
        self.mated_recently_s = 0.0
        self.mate_target = None
        self.mate_contact = False
        self.mating_progress = 0.0
        self.pheromone_level = 0.0
        self.mating_drive = 0.0
        self.mating_scan_phase = 0.0
        self.born_from_egg = False
        self.ref = None
        self.dead = False
        self.dead_s = 0.0
        self.adult_age_s = 0.0
        self.lifespan_s = float(np.random.uniform(420.0, 600.0))
        self.vigor = 1.0
        self.senescent = False
        self.laid_final_egg = False
        self.worm_id = worm_id
        self.name = name
        self.mode = mode  # "bio", "mega5m" or "supermind"
        self.c = connectome

        # Graded membrane potentials V in [-1.5, 1.5], resting ~ 0.0
        self.V = np.random.normal(0.0, 0.03, size=self.c.n_neurons).astype(np.float32)
        self.S = np.zeros(self.c.n_neurons, dtype=np.float32)  # synaptic output [0, 1]

        # Online synaptic plasticity delta (continual learning)
        self.W_plastic = np.zeros((self.c.n_neurons, self.c.n_neurons), dtype=np.float32)

        # 95 body-wall muscles & 22 pharyngeal muscles
        self.muscles = np.zeros(self.c.n_muscles, dtype=np.float32)
        self.pharynx = np.zeros(self.c.n_pharynx, dtype=np.float32)

        # Short-term synaptic depression (habituation) for anterior & posterior touch
        self.std_anterior = 1.0
        self.std_posterior = 1.0
        self.habituation_taps = 0
        self.last_tap_time = -10.0

        # Neuromodulators [0, 1]
        self.dopamine = 0.22
        self.serotonin = 0.18
        self.tyramine = 0.12
        self.octopamine = 0.15

        # Physiology & telemetry
        self.age_s = 0.0
        self.satiety = 0.45
        self.food_eaten = 0.0
        self.pharynx_pump_phase = 0.0
        self.pharynx_pump_hz = 0.6
        self.omega_turn_count = 0
        self.reversal_count = 0
        self.speed_mm_s = 0.0
        self.wavelength_L = 0.85
        self.frequency_hz = 0.72
        self.chemotaxis_samples: deque = deque(maxlen=180)
        self.chemotaxis_index = 0.0

        # Behavioral state machine grounded in connectome command neurons
        self.behavior = "forward"  # forward, reversal, omega_turn, feeding, quiescence
        self.behavior_timer = 0.0
        self.omega_dir = 1.0  # +1 ventral curl direction
        self.wave_phase = float(np.random.uniform(0.0, 2.0 * math.pi))
        self.steer_bias = 0.0

        # Sensory memory for temporal derivative dC/dt (klinokinesis)
        self.prev_odor = 0.0
        self.prev_temp_err = 0.0
        self.touch_pulse_ant = 0.0
        self.touch_pulse_post = 0.0
        self.supermind_arousal = 0.0
        self.supermind_reward = 0.0

        # 5M Mega tier: real 5,000,000-neuron spiking cortex coupled to the 302 c302 brainstem
        self.mega = None
        self.mega_error = ""
        self.mega_prev_readout = {"forward": 0.0, "reverse": 0.0, "steer": 0.0}
        self.mega_sensory_prev = {"touch_ant": 0.0, "touch_post": 0.0}
        if self.mode == "mega5m":
            self._ensure_mega()

        # Articulated 28-segment spine in horizontal agar plane (x, z)
        self.body_length = self.BODY_LENGTH * STAGE_LENGTH[self.stage]
        self.ds = self.body_length / self.N_SEGMENTS
        self.head_x = start_x
        self.head_z = start_z
        self.heading = start_heading
        self.kappa = np.zeros(self.N_SEGMENTS, dtype=np.float32)
        self.nodes = np.zeros((self.N_NODES, 2), dtype=np.float32)
        self.prev_nodes = np.zeros((self.N_NODES, 2), dtype=np.float32)
        self._rebuild_spine_from_head(start_x, start_z, start_heading)
        self.prev_nodes[:] = self.nodes

        # Trail left in agar (ring buffer of midbody points)
        self.trail: deque = deque(maxlen=90)
        self._trail_accum = 0.0

        # Recent event log for Embodied Supermind grounding
        self.events: deque = deque(maxlen=16)
        self.add_event("Симуляция C. elegans запущена на агаровой пластине.")

        # Precompute segment-to-muscle interpolation weights (N_SEGMENTS x 95)
        self.seg_u = np.linspace(0.04, 0.96, self.N_SEGMENTS, dtype=np.float32)
        self.seg_muscle_w = np.zeros((self.N_SEGMENTS, self.c.n_muscles), dtype=np.float32)
        for i in range(self.N_SEGMENTS):
            dist = np.abs(self.c.muscle_u - self.seg_u[i])
            w = np.exp(-0.5 * (dist / 0.045) ** 2) * self.c.muscle_sign
            norm = np.sum(np.abs(w)) + 1e-6
            self.seg_muscle_w[i] = w / norm

    @property
    def length_scale(self) -> float:
        return STAGE_LENGTH[self.stage]

    @property
    def radius_scale(self) -> float:
        rs = STAGE_RADIUS[self.stage]
        if self.sex == "male":
            rs *= 0.84  # adult males are slimmer than hermaphrodites
        return rs

    @property
    def bio_neuron_count(self) -> int:
        table = STAGE_NEURONS_MALE if self.sex == "male" else STAGE_NEURONS_HERM
        return table[self.stage]

    @property
    def muscle_count(self) -> int:
        if self.sex == "male" and self.stage in ("L4", "adult"):
            return 135  # 95 body-wall + 40 male-specific tail / mating muscles
        if self.sex == "male" and self.stage == "L3":
            return 110
        return 95

    def set_stage(self, stage: str):
        if stage not in STAGES:
            return
        self.stage = stage
        self.stage_age_s = 0.0
        self.body_length = self.BODY_LENGTH * STAGE_LENGTH[stage]
        self.ds = self.body_length / self.N_SEGMENTS
        self._rebuild_spine_from_head(self.head_x, self.head_z, self.heading)

    def _ensure_mega(self):
        if self.mega is None:
            try:
                self.mega = WormMegaCortex(seed=3025000302 + abs(hash(self.worm_id)) % 100000)
                pass
            except MemoryError:
                self.mega = None
                self.mega_error = "Недостаточно памяти для 5M коры"

    @property
    def neuron_count(self) -> int:
        if self.mode == "mega5m":
            return N_MEGA + self.bio_neuron_count
        return int(self.bio_neuron_count)

    def add_event(self, text: str):
        self.events.append({"t": round(self.age_s, 1), "text": text})

    def _rebuild_spine_from_head(self, hx: float, hz: float, head_angle: float):
        """Constructs 29-node spine from head position, head orientation, and segment curvatures."""
        self.nodes[0, 0] = hx
        self.nodes[0, 1] = hz
        # Angle points backward from head to tail (heading + pi)
        ang = head_angle + math.pi
        for i in range(self.N_SEGMENTS):
            ang += float(self.kappa[i]) * self.ds
            self.nodes[i + 1, 0] = self.nodes[i, 0] + math.cos(ang) * self.ds
            self.nodes[i + 1, 1] = self.nodes[i, 1] + math.sin(ang) * self.ds

    def trigger_touch(self, location: str, habituation_mode: bool = False):
        if self.ref is not None and not self.dead:
            if location == "nose":
                self.ref.poke_ant_s = 0.08 * (self.std_anterior if habituation_mode else 1.0)
            else:
                self.ref.poke_post_s = 0.08
        if location == "nose":
            strength = self.std_anterior
            self.touch_pulse_ant = max(self.touch_pulse_ant, 1.45 * strength)
            if habituation_mode:
                self.habituation_taps += 1
                self.last_tap_time = self.age_s
                # Realistic short-term synaptic depression of ALM/AVM -> AVA/AVD
                self.std_anterior = max(0.18, self.std_anterior * 0.72)
                self.add_event(
                    f"Повторное касание носа #{self.habituation_taps}: чувствительность ALM/AVM снижена до {int(self.std_anterior*100)}% (привыкание)."
                )
            else:
                self.add_event("Механическое касание носа: активированы ALM/AVM -> AVA/AVD (откат и омега-разворот).")
        else:
            strength = self.std_posterior
            self.touch_pulse_post = max(self.touch_pulse_post, 1.45 * strength)
            self.add_event("Механическое касание хвоста: активированы PLM -> PVC/AVB (ускорение вперед).")

    def apply_chat_modulation(self, reward_delta: float, arousal_delta: float, note: str):
        self.supermind_reward = clamp(self.supermind_reward + reward_delta, -1.0, 1.0)
        self.supermind_arousal = clamp(self.supermind_arousal + arousal_delta, 0.0, 1.0)
        self.dopamine = clamp(self.dopamine + 0.15 * reward_delta, 0.05, 1.0)
        self.serotonin = clamp(self.serotonin + 0.10 * max(0.0, reward_delta), 0.05, 1.0)
        self.add_event(note)

    def hebbian_plasticity_step(self, lr: float = 0.004):
        """
        Reward-modulated Hebbian plasticity over real connectome synapses only
        (no fake edges created; updates only existing chemical synapses).
        """
        mod = (self.dopamine - 0.25) + 0.4 * self.supermind_reward
        if abs(mod) < 0.02:
            return
        active = self.S - 0.5
        mask = (self.c.W_chem != 0.0)
        delta = np.outer(active, active) * (lr * mod)
        self.W_plastic = np.clip(self.W_plastic + delta * mask, -0.35, 0.35)

    def step(self, dt: float, env: AgarEnvironment):
        self.age_s += dt
        hx, hz = float(self.nodes[0, 0]), float(self.nodes[0, 1])
        head_dir = np.array([math.cos(self.heading), math.sin(self.heading)], dtype=np.float32)
        left_dir = np.array([-head_dir[1], head_dir[0]], dtype=np.float32)

        # 1. Sample sensory fields at head tip (amphid sensors) & bilateral offset
        odor, on_lawn = env.food_concentration(hx, hz)
        odor_left, _ = env.food_concentration(hx + float(left_dir[0]) * 0.9, hz + float(left_dir[1]) * 0.9)
        odor_right, _ = env.food_concentration(hx - float(left_dir[0]) * 0.9, hz - float(left_dir[1]) * 0.9)
        d_odor_dt = (odor - self.prev_odor) / max(dt, 1e-3)
        self.prev_odor = odor
        odor_lat = odor_left - odor_right

        toxin = env.toxin_concentration(hx, hz)
        toxin_ahead = env.toxin_concentration(hx + float(head_dir[0]) * 2.0, hz + float(head_dir[1]) * 2.0)

        temp_c = env.temperature_c(hx, hz)
        temp_err = abs(temp_c - env.thermal_pref_c)
        temp_left = abs(env.temperature_c(hx + float(left_dir[0]) * 1.2, hz + float(left_dir[1]) * 1.2) - env.thermal_pref_c)
        temp_right = abs(env.temperature_c(hx - float(left_dir[0]) * 1.2, hz - float(left_dir[1]) * 1.2) - env.thermal_pref_c)
        d_temp_err_dt = (temp_err - self.prev_temp_err) / max(dt, 1e-3)
        self.prev_temp_err = temp_err

        # Dish wall mechanosensation (avoid escaping petri dish)
        dist_center = math.hypot(hx, hz)
        wall_touch = clamp((dist_center - (env.radius - 3.8)) / 3.2, 0.0, 1.5)

        # Recovery from short-term synaptic depression (habituation recovery tau ~ 22s)
        self.std_anterior = min(1.0, self.std_anterior + dt / 22.0)
        self.std_posterior = min(1.0, self.std_posterior + dt / 18.0)

        # 2. Build external sensory currents into real named 302-neuron groups
        I_ext = np.zeros(self.c.n_neurons, dtype=np.float32)
        g = self.c.groups

        # Chemotaxis (ASE/AWA/AWC): AWC activates on odor decrease (triggers pirouette), ASE/AWA on increase
        I_ext[g["chemo_attract"]] += 0.55 * odor + clamp(d_odor_dt * 2.2, -0.4, 0.8)
        if d_odor_dt < -0.015 and env.food_active and not on_lawn:
            I_ext[g["chemo_turn"]] += clamp(-d_odor_dt * 3.8, 0.0, 1.1)

        # Nociception (ASH/ADL/PHA/PHB)
        noci_drive = 1.45 * max(toxin, toxin_ahead * 0.85) + 0.9 * wall_touch
        I_ext[g["nociceptor"]] += noci_drive

        # Thermosensation (AFD)
        if env.thermal_active:
            I_ext[g["thermo"]] += clamp(temp_err * 0.28, 0.0, 1.0)
            if d_temp_err_dt > 0.01:
                I_ext[g["chemo_turn"]] += clamp(d_temp_err_dt * 2.5, 0.0, 0.8)

        # Anterior / posterior touch (ALM/AVM vs PLM)
        if self.touch_pulse_ant > 0.01:
            I_ext[g["touch_anterior"]] += self.touch_pulse_ant
            self.touch_pulse_ant *= math.exp(-dt * 2.4)
        if self.touch_pulse_post > 0.01:
            I_ext[g["touch_posterior"]] += self.touch_pulse_post
            self.touch_pulse_post *= math.exp(-dt * 2.4)

        # Food lawn mechanosensation (CEP/ADE/PDE -> Dopamine) & feeding (NSM -> Serotonin)
        if on_lawn:
            I_ext[g["dopamine"]] += 0.85
            I_ext[g["serotonin"]] += 0.75
            I_ext[g["pharynx_drive"]] += 0.95
            self.satiety = min(1.0, self.satiety + dt * 0.025)
            self.food_eaten += dt * 0.45
        else:
            self.satiety = max(0.05, self.satiety - dt * 0.008)
            I_ext[g["pharynx_drive"]] += 0.15

        # Quiescence drive (RIS/ALA) when very satiated
        if self.satiety > 0.88 and noci_drive < 0.1 and self.touch_pulse_ant < 0.1:
            I_ext[g["quiescence"]] += 0.75 * (self.satiety - 0.82) * 5.0

        # Tonic forward drive (AVB/PVC) vs reversal drive (AVA/AVD) modulated by neuromodulators
        I_ext[g["forward_cmd"]] += 0.42 + 0.25 * self.octopamine + 0.20 * self.supermind_arousal
        I_ext[g["reverse_cmd"]] += 0.85 * noci_drive + 0.95 * self.touch_pulse_ant
        if self.behavior == "reversal":
            I_ext[g["reverse_cmd"]] += 0.65
            I_ext[g["tyramine"]] += 0.55
        elif self.behavior == "omega_turn":
            I_ext[g["omega_motor"]] += 0.95
            I_ext[g["forward_cmd"]] += 0.35

        # Proprioceptive wave feedback into B-class (forward) & A-class (reverse) motor neurons
        # Propagates dorsal-ventral alternation along the real ventral nerve cord!
        for idx in g["db_motor"]:
            u = float(self.c.positions[idx, 0])
            I_ext[idx] += 0.55 * math.sin(self.wave_phase - u * 2.0 * math.pi / self.wavelength_L)
        for idx in g["vb_motor"]:
            u = float(self.c.positions[idx, 0])
            I_ext[idx] += -0.55 * math.sin(self.wave_phase - u * 2.0 * math.pi / self.wavelength_L)
        if self.behavior == "reversal":
            for idx in g["da_motor"]:
                u = float(self.c.positions[idx, 0])
                I_ext[idx] += 0.65 * math.sin(self.wave_phase + u * 2.0 * math.pi / self.wavelength_L)
            for idx in g["va_motor"]:
                u = float(self.c.positions[idx, 0])
                I_ext[idx] += -0.65 * math.sin(self.wave_phase + u * 2.0 * math.pi / self.wavelength_L)

        # 2b. Descending 5M cortex readout biases command and steering interneurons
        if self.mode == "mega5m" and self.mega is not None:
            ro = self.mega_prev_readout
            I_ext[g["forward_cmd"]] += 0.55 * float(ro["forward"])
            I_ext[g["reverse_cmd"]] += 0.60 * float(ro["reverse"])
            steer_names = ["SMBVL", "SMBVR", "SMDDL", "SMDDR", "RMDVL", "RMDVR", "RMDDL", "RMDDR"]
            st_idx = self.c.idx_list(steer_names) if hasattr(self.c, "idx_list") else []
            if len(st_idx):
                I_ext[st_idx] += 0.35 * float(ro["steer"])

        # 3. Integrate 302-neuron graded-potential + gap-junction differential equations (2 substeps)
        sub_dt = dt * 0.5
        tau_m = 0.085
        W_eff = self.c.W_chem_norm + self.W_plastic
        for _ in range(2):
            self.S = 1.0 / (1.0 + np.exp(-3.2 * (self.V - 0.12)))
            I_chem = W_eff @ self.S
            I_gap = 0.35 * (self.c.W_gap_norm @ self.V - self.c.gap_deg * self.V)
            noise = np.random.normal(0.0, 0.025, size=self.c.n_neurons).astype(np.float32)
            dV = (-self.V + 0.52 * I_chem + I_gap + I_ext + noise) * (sub_dt / tau_m)
            self.V = np.clip(self.V + dV, -1.6, 1.6)

        self.S = 1.0 / (1.0 + np.exp(-3.2 * (self.V - 0.12)))

        # 4. Update neuromodulators from real monoaminergic neuron firing
        da_act = float(np.mean(self.S[g["dopamine"]]))
        ser_act = float(np.mean(self.S[g["serotonin"]]))
        tyr_act = float(np.mean(self.S[g["tyramine"]]))
        oct_act = float(np.mean(self.S[g["octopamine"]]))
        qui_act = float(np.mean(self.S[g["quiescence"]]))

        self.dopamine += (clamp(0.14 + (0.68 if on_lawn else 0.0) + max(0.0, da_act - 0.50) * 0.65, 0.08, 0.96) - self.dopamine) * min(1.0, dt * 1.4)
        self.serotonin += (clamp(0.12 + (0.65 if on_lawn else 0.0) + max(0.0, ser_act - 0.50) * 0.60, 0.08, 0.96) - self.serotonin) * min(1.0, dt * 1.2)
        self.tyramine += (clamp(0.10 + (0.62 if self.behavior in ("reversal", "omega_turn") else 0.0) + max(0.0, tyr_act - 0.52) * 0.65, 0.06, 0.96) - self.tyramine) * min(1.0, dt * 1.8)
        self.octopamine += (clamp(0.12 + 0.45 * (1.0 - self.satiety) + max(0.0, oct_act - 0.50) * 0.55, 0.08, 0.94) - self.octopamine) * min(1.0, dt * 1.0)

        self.supermind_arousal *= math.exp(-dt * 0.25)
        self.supermind_reward *= math.exp(-dt * 0.20)

        # 4b. 5M Mega: ascending sensory drive from real c302 sensory neurons into the cortex
        if self.mode == "mega5m":
            if self.mega is None and not self.mega_error:
                self._ensure_mega()
            if self.mega is not None:
                chemo_act = float(np.mean(self.S[g["chemo_attract"]]))
                noci_act = float(np.mean(self.S[g["nociceptor"]]))
                ta_act = float(np.mean(self.S[g["touch_anterior"]]))
                tp_act = float(np.mean(self.S[g["touch_posterior"]]))
                th_act = float(np.mean(self.S[g["thermo"]])) if env.thermal_active else 0.0
                lat = clamp(odor_lat * 6.0, -0.5, 0.5)
                sensory = {
                    "odor_left": clamp(odor_left * (0.6 + 0.8 * chemo_act) + max(0.0, lat), 0.0, 1.5),
                    "odor_right": clamp(odor_right * (0.6 + 0.8 * chemo_act) + max(0.0, -lat), 0.0, 1.5),
                    "odor_rise": clamp(d_odor_dt * 6.0, 0.0, 1.2),
                    "odor_fall": clamp(-d_odor_dt * 6.0, 0.0, 1.2),
                    "nociception": clamp(max(noci_drive, noci_act - 0.45) , 0.0, 1.5),
                    "touch_ant": clamp(max(self.touch_pulse_ant, ta_act - 0.55), 0.0, 1.5),
                    "touch_post": clamp(max(self.touch_pulse_post, tp_act - 0.55), 0.0, 1.5),
                    "thermo": clamp(th_act, 0.0, 1.0),
                    "food_contact": 1.0 if on_lawn else 0.0,
                    "brainstem_activity": float(np.mean(self.S)),
                }
                neuromod = {
                    "dopamine": self.dopamine,
                    "serotonin": self.serotonin,
                    "octopamine": self.octopamine,
                    "tyramine": self.tyramine,
                }
                reward_signal = (0.9 if on_lawn else 0.0) + clamp(d_odor_dt * 3.0, 0.0, 0.4)
                aversion_signal = clamp(1.1 * max(toxin, toxin_ahead) + 0.5 * self.touch_pulse_ant + 0.35 * wall_touch, 0.0, 1.5)
                if env.food_active and not on_lawn and d_odor_dt < -0.012:
                    aversion_signal += clamp(-d_odor_dt * 2.0, 0.0, 0.3)
                self.mega_prev_readout = dict(self.mega.step(sensory, neuromod, reward_signal, aversion_signal, dt))

        # 5. Decode command circuit state -> authentic C. elegans behavioral transitions
        fwd_act = float(np.mean(self.S[g["forward_cmd"]]))
        rev_act = float(np.mean(self.S[g["reverse_cmd"]]))
        turn_act = float(np.mean(self.S[g["chemo_turn"]]))
        self.behavior_timer -= dt

        if self.behavior == "reversal":
            if self.behavior_timer <= 0.0:
                # Pirouette: reversal smoothly transitions into a deep Omega-turn!
                self.behavior = "omega_turn"
                self.behavior_timer = float(np.random.uniform(1.35, 1.95))
                self.omega_turn_count += 1
                # Steer omega-turn away from dish wall or toxin
                if dist_center > env.radius - 6.5:
                    to_center = math.atan2(-hz, -hx)
                    diff = math.atan2(math.sin(to_center - self.heading), math.cos(to_center - self.heading))
                    self.omega_dir = 1.0 if diff >= 0 else -1.0
                else:
                    self.omega_dir = 1.0 if np.random.random() < 0.5 else -1.0
                self.add_event(f"Омега-разворот #{self.omega_turn_count} (SMD/RIV): смена курса.")
        elif self.behavior == "omega_turn":
            if self.behavior_timer <= 0.0:
                self.behavior = "feeding" if on_lawn else "forward"
                self.behavior_timer = 0.8
        else:
            # Check triggers for reversal (anterior touch, toxin, wall, or klinokinesis pirouette)
            pirouette_prob = 0.0
            if env.food_active and not on_lawn and d_odor_dt < -0.012:
                pirouette_prob = clamp(-d_odor_dt * 4.5 + 0.25 * turn_act, 0.0, 0.65)
            elif env.thermal_active and d_temp_err_dt > 0.012:
                pirouette_prob = clamp(d_temp_err_dt * 4.0, 0.0, 0.55)

            trigger_rev = (
                noci_drive > 0.48
                or self.touch_pulse_ant > 0.42
                or (rev_act > fwd_act + 0.16 and self.behavior_timer <= 0.0)
                or (pirouette_prob > 0.05 and np.random.random() < pirouette_prob * dt)
            )
            if trigger_rev and self.touch_pulse_post < 0.35:
                self.behavior = "reversal"
                self.behavior_timer = float(np.random.uniform(0.95, 1.45))
                self.reversal_count += 1
                if toxin > 0.35 or toxin_ahead > 0.40:
                    self.add_event("Обнаружен токсин (ASH): немедленный откат назад и омега-разворот.")
            elif qui_act > 0.72 and self.satiety > 0.88 and not (noci_drive > 0.1 or self.touch_pulse_ant > 0.1):
                self.behavior = "quiescence"
            elif on_lawn:
                self.behavior = "feeding"
            else:
                self.behavior = "forward"

        # 6. Compute 95 body-wall muscle activations & 22 pharyngeal muscles via real NMJ matrices
        self.muscles = np.tanh(1.15 * (self.c.W_nmj_norm @ self.S))
        self.pharynx = 1.0 / (1.0 + np.exp(-2.5 * (self.c.W_pmj_norm @ self.S - 0.15)))

        # Pharyngeal pumping frequency (real C. elegans: ~0.4 Hz off food, 2.5-4.0 Hz on bacterial lawn)
        target_pump_hz = (2.6 + 1.2 * self.serotonin) if on_lawn else (0.35 + 0.3 * float(np.mean(self.pharynx)))
        if self.stage == "dauer":
            target_pump_hz = 0.0  # dauer pharynx is sealed and does not pump
        if self.behavior == "quiescence":
            target_pump_hz = 0.05
        self.pharynx_pump_hz += (target_pump_hz - self.pharynx_pump_hz) * min(1.0, dt * 3.0)
        self.pharynx_pump_phase = (self.pharynx_pump_phase + 2.0 * math.pi * self.pharynx_pump_hz * dt) % (2.0 * math.pi)

        # 7. Agar Crawling Biomechanics: Sinusoidal Dorsal-Ventral Curvature + Resistive Force Theory
        # Real C. elegans on agar: wavelength ~ 0.65-1.05 L, frequency ~ 0.45-1.15 Hz
        # Basal & enhanced slowing on bacterial food lawn (dopamine + serotonin)
        slowing = 1.0 - 0.42 * self.dopamine - 0.22 * self.serotonin if on_lawn else 1.0
        if self.behavior == "quiescence":
            freq = 0.06
        elif self.behavior == "reversal":
            freq = 1.05 + 0.35 * self.tyramine
        elif self.behavior == "omega_turn":
            freq = 0.85
        else:
            boost = 0.45 * self.touch_pulse_post + 0.25 * self.octopamine
            freq = clamp((0.72 + boost) * slowing, 0.28, 1.35)

        if self.stage == "L1":
            freq *= 1.45  # small larvae wiggle faster and more nimbly
        elif self.stage == "L2":
            freq *= 1.28
        elif self.stage == "L3":
            freq *= 1.14
        if self.stage == "dauer":
            freq *= 1.10
        if self.molt_timer > 0.0:
            freq = 0.04  # lethargus: brief quiescence during molting
        self.frequency_hz = freq
        self.wavelength_L = 0.78 if on_lawn else 0.88

        # Advance wave phase (forward: head-to-tail; reversal: tail-to-head)
        wave_dir = -1.0 if self.behavior == "reversal" else 1.0
        self.wave_phase = (self.wave_phase + wave_dir * 2.0 * math.pi * freq * dt) % (2.0 * math.pi)

        # Weathervane / klinotaxis steering bias (subtle curvature asymmetry toward attractant / preferred T)
        target_steer = 0.0
        if self.behavior in ("forward", "feeding"):
            if env.food_active and not on_lawn:
                target_steer += clamp(odor_lat * 18.0, -0.18, 0.18)
            if env.thermal_active:
                target_steer += clamp((temp_right - temp_left) * 1.4, -0.16, 0.16)
            if dist_center > env.radius - 7.5:
                to_center = math.atan2(-hz, -hx)
                diff = math.atan2(math.sin(to_center - self.heading), math.cos(to_center - self.heading))
                target_steer += clamp(diff * 0.25, -0.25, 0.25)
        if self.mode == "mega5m" and self.mega is not None and self.behavior in ("forward", "feeding"):
            target_steer += clamp(0.14 * float(self.mega_prev_readout["steer"]), -0.14, 0.14)
        if self.sex == "male" and self.mate_target is not None and self.stage in ("L4", "adult", "dauer"):
            tx, tz = self.mate_target
            desired = math.atan2(tz - hz, tx - hx)
            diff = math.atan2(math.sin(desired - self.heading), math.cos(desired - self.heading))
            # CEM cephalic and ray neurons drive chemotaxis toward hermaphrodite ascaroside pheromone
            target_steer += clamp(diff * 0.42, -0.32, 0.32)
        if self.sex == "male" and self.mate_contact:
            # Tail-first scanning: male presses ventral tail fan against the mate and sweeps backward
            self.mating_scan_phase += dt * 3.2
            target_steer += 0.10 * math.sin(self.mating_scan_phase)
        self.steer_bias += (target_steer - self.steer_bias) * min(1.0, dt * 3.5)

        # Combine real 95-muscle NMJ differential + proprioceptive traveling wave
        muscle_curv = self.seg_muscle_w @ self.muscles  # (28,)
        k_wave = 2.0 * math.pi / (self.wavelength_L * self.body_length)
        amp_base = 0.08 if self.behavior == "quiescence" else 0.44

        target_kappa = np.zeros(self.N_SEGMENTS, dtype=np.float32)
        for i in range(self.N_SEGMENTS):
            s = i * self.ds
            u = s / self.body_length
            # Taper amplitude slightly at very tip of head and tail
            envelope = 0.72 + 0.38 * math.sin(math.pi * clamp(u, 0.05, 0.95))
            wave = amp_base * envelope * math.sin(self.wave_phase - k_wave * s)
            # Blend neuromuscular NMJ signal + proprioceptive wave + weathervane steering
            curv = 0.72 * wave + 0.28 * float(muscle_curv[i]) * 0.55 + self.steer_bias * (1.0 - 0.5 * u)
            if self.behavior == "omega_turn":
                # Deep ventral bend sweeping head-to-tail (forms genuine Omega shape!)
                omega_env = math.exp(-0.5 * ((u - 0.35) / 0.32) ** 2)
                curv = 0.35 * wave + self.omega_dir * 0.52 * omega_env
            target_kappa[i] = clamp(curv, -0.68, 0.68)

        # Viscoelastic cuticle smoothing
        self.kappa += (target_kappa - self.kappa) * min(1.0, dt * 11.0)

        # 8. Resistive Force Theory (RFT) on Moist Agar (C_N / C_T = 14.0)
        # Compute candidate body deformation in current head frame, then solve for rigid-body
        # (vx, vz, omega) that zeroes net resistive force and torque on the agar!
        self.prev_nodes[:] = self.nodes
        self._rebuild_spine_from_head(self.head_x, self.head_z, self.heading)

        # Local deformation velocity relative to previous frame
        v_def = (self.nodes - self.prev_nodes) / max(dt, 1e-4)  # (29, 2)
        com = np.mean(self.nodes, axis=0)

        # Anisotropic agar drag coefficients (Berri et al. 2009, Shen et al. 2012)
        C_T = 1.0
        C_N = 14.0

        # Assemble 3x3 linear system A * [vx, vz, omega]^T = -b for zero net force & torque
        A = np.zeros((3, 3), dtype=np.float64)
        b = np.zeros(3, dtype=np.float64)

        for i in range(self.N_SEGMENTS):
            p0 = self.nodes[i]
            p1 = self.nodes[i + 1]
            seg = p1 - p0
            seg_len = float(math.hypot(seg[0], seg[1])) + 1e-6
            tx, tz = float(seg[0]) / seg_len, float(seg[1]) / seg_len
            nx, nz = -tz, tx

            mid = 0.5 * (p0 + p1)
            rx, rz = float(mid[0] - com[0]), float(mid[1] - com[1])
            vd = 0.5 * (v_def[i] + v_def[i + 1])
            vdx, vdz = float(vd[0]), float(vd[1])

            # Drag tensor D = C_T (t t^T) + C_N (n n^T)
            dxx = C_T * tx * tx + C_N * nx * nx
            dxz = C_T * tx * tz + C_N * nx * nz
            dzz = C_T * tz * tz + C_N * nz * nz

            # Rigid velocity at mid: [vx - omega*rz, vz + omega*rx]
            # Force = D * (v_rigid + v_def)
            A[0, 0] += dxx
            A[0, 1] += dxz
            A[0, 2] += -dxx * rz + dxz * rx

            A[1, 0] += dxz
            A[1, 1] += dzz
            A[1, 2] += -dxz * rz + dzz * rx

            # Torque = rx * Fz - rz * Fx
            tx_c = rx * dxz - rz * dxx
            tz_c = rx * dzz - rz * dxz
            A[2, 0] += tx_c
            A[2, 1] += tz_c
            A[2, 2] += -tx_c * rz + tz_c * rx

            fx_d = dxx * vdx + dxz * vdz
            fz_d = dxz * vdx + dzz * vdz
            b[0] += fx_d
            b[1] += fz_d
            b[2] += rx * fz_d - rz * fx_d

        # Solve A * u = -b with tiny regularization
        A[0, 0] += 1e-4
        A[1, 1] += 1e-4
        A[2, 2] += 1e-4
        sol = np.linalg.solve(A, -b)
        vx, vz, omega = float(sol[0]), float(sol[1]), float(sol[2])

        # Apply rigid-body RFT propulsion to head & heading
        dx_r = vx * dt
        dz_r = vz * dt
        d_ang = omega * dt

        # Rotate head around CoM by d_ang and translate by (dx_r, dz_r)
        rel_hx = self.head_x - float(com[0])
        rel_hz = self.head_z - float(com[1])
        ca, sa = math.cos(d_ang), math.sin(d_ang)
        new_hx = float(com[0]) + rel_hx * ca - rel_hz * sa + dx_r
        new_hz = float(com[1]) + rel_hx * sa + rel_hz * ca + dz_r
        new_heading = self.heading + d_ang

        # Soft petri dish boundary constraint
        r_new = math.hypot(new_hx, new_hz)
        max_r = env.radius - 1.5
        if r_new > max_r:
            scale = max_r / r_new
            new_hx *= scale
            new_hz *= scale

        self.head_x = new_hx
        self.head_z = new_hz
        self.heading = math.atan2(math.sin(new_heading), math.cos(new_heading))
        self._rebuild_spine_from_head(self.head_x, self.head_z, self.heading)

        # Measure real propulsion speed in mm/s (10 scene units = 1 mm)
        new_com = np.mean(self.nodes, axis=0)
        disp = math.hypot(float(new_com[0] - com[0]), float(new_com[1] - com[1]))
        inst_speed_mm_s = (disp / max(dt, 1e-4)) / 10.0
        self.speed_mm_s += (inst_speed_mm_s - self.speed_mm_s) * min(1.0, dt * 4.0)

        # Track chemotaxis index (fraction of time near food vs away)
        if env.food_active:
            d_food = math.hypot(self.head_x - float(env.food_pos[0]), self.head_z - float(env.food_pos[1]))
            score = clamp(1.0 - d_food / 28.0, -1.0, 1.0)
            self.chemotaxis_samples.append(score)
            self.chemotaxis_index = float(np.mean(self.chemotaxis_samples))

        # Record subtle agar crawling track
        self._trail_accum += dt
        if self._trail_accum >= 0.14:
            self._trail_accum = 0.0
            mid_pt = self.nodes[self.N_NODES // 2]
            self.trail.append([round(float(mid_pt[0]), 2), round(float(mid_pt[1]), 2)])

        # Occasional gentle online plasticity
        if int(self.age_s * 10) % 20 == 0:
            self.hebbian_plasticity_step(lr=0.0015)

    def top_active_neurons(self, k: int = 8) -> List[dict]:
        top_idx = np.argsort(self.S)[-k:][::-1]
        out = []
        for i in top_idx:
            ii = int(i)
            out.append({
                "name": self.c.neuron_names[ii],
                "activity": round(float(self.S[ii]), 3),
                "voltage": round(float(self.V[ii]), 3),
                "type": self.c.neuron_types[ii][0] if self.c.neuron_types[ii] else "interneuron",
                "nt": self.c.neuron_nt[ii][0] if self.c.neuron_nt[ii] else "ACh",
            })
        return out

    def to_state_dict(self, include_xray: bool = True) -> dict:
        # Compact spine nodes [[x, z], ...]
        spine = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in self.nodes]
        d = {
            "id": self.worm_id,
            "name": self.name,
            "mode": self.mode,
            "mode_label": MODE_LABELS.get(self.mode, self.mode),
            "neuron_count": self.neuron_count,
            "bio_neuron_count": self.bio_neuron_count,
            "sex": self.sex,
            "sex_label": SEX_RU[self.sex],
            "stage": self.stage,
            "stage_label": STAGE_RU[self.stage],
            "length_scale": round(self.length_scale, 3),
            "radius_scale": round(self.radius_scale, 3),
            "body_length_mm": round(self.body_length / 10.0, 3),
            "muscle_count": self.muscle_count,
            "molting": self.molt_timer > 0.0,
            "eggs_laid": self.eggs_laid,
            "mate_contact": bool(self.mate_contact),
            "pheromone_level": round(float(getattr(self, "pheromone_level", 0.0)), 3),
            "mating_drive": round(float(getattr(self, "mating_drive", 0.0)), 3),
            "mating_progress": round(float(getattr(self, "mating_progress", 0.0)), 2),
            "egglaying": self.ref.egglaying_readout() if getattr(self, "ref", None) is not None else {},
            "mated": self.mated_recently_s > 0.0,
            "behavior": self.behavior,
            "head": [round(self.head_x, 2), round(self.head_z, 2)],
            "heading": round(self.heading, 3),
            "speed_mm_s": round(self.speed_mm_s, 3),
            "wavelength_L": round(self.wavelength_L, 2),
            "frequency_hz": round(self.frequency_hz, 2),
            "pharynx_pump_hz": round(self.pharynx_pump_hz, 2),
            "pharynx_bulb": round(0.5 + 0.5 * math.sin(self.pharynx_pump_phase), 3),
            "omega_turn_count": self.omega_turn_count,
            "reversal_count": self.reversal_count,
            "chemotaxis_index": round(self.chemotaxis_index, 3),
            "food_eaten": round(self.food_eaten, 2),
            "satiety": round(self.satiety, 3),
            "age_s": round(self.age_s, 1),
            "dead": bool(self.dead),
            "senescent": bool(self.senescent),
            "vigor": round(float(self.vigor), 3),
            "adult_age_s": round(float(self.adult_age_s), 1),
            "lifespan_s": round(float(self.lifespan_s), 1),
            "asleep": bool(getattr(self, "asleep", False)),
            "physics": "celegans-sim",
            "habituation_sensitivity": round(self.std_anterior, 2),
            "habituation_taps": self.habituation_taps,
            "neuromodulators": {
                "dopamine": round(self.dopamine, 3),
                "serotonin": round(self.serotonin, 3),
                "tyramine": round(self.tyramine, 3),
                "octopamine": round(self.octopamine, 3),
            },
            "active_top_neurons": self.top_active_neurons(8),
            "spine": spine,
            "trail": list(self.trail),
            "recent_events": list(self.events)[-6:],
            "muscle_rms": round(float(np.sqrt(np.mean(self.muscles ** 2))), 3),
            "neural_ms": getattr(getattr(self,"ref",None),"snap",{}).get("neural_ms",0.),
            "muscle_activity": [int(round(float(x) * 100.0)) for x in self.muscles],
        }
        if self.mode == "mega5m":
            if self.mega is not None:
                d["mega"] = self.mega.telemetry(max(dt_wall_hint(self), 1e-3))
            else:
                d["mega"] = {"error": self.mega_error or "not allocated", "neuron_count": N_TOTAL}
        if include_xray:
            # Quantize 302 neuron activities to 0..100 integers for super-fast JSON transfer
            d["xray_activity"] = [int(round(float(x) * 100.0)) for x in self.S]
        return d


def dt_wall_hint(worm) -> float:
    return getattr(worm, "_last_dt", 0.04)


class WormMindWorld:
    """
    Manages the agar petri dish, multiple C. elegans specimens, background simulation loop,
    pause/resume (near-0% CPU when paused), and continual learning persistence.
    """

    def __init__(self, connectome_dir: str, data_dir: str):
        self.connectome = CElegansConnectome(connectome_dir)
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)
        self.env = AgarEnvironment(radius=40.0)
        self.dish = ReferenceDish()
        self.pool = WormWorkerPool()
        self.deaths_total = 0
        self.min_pair_clearance = 99.0
        self.max_node_jump = 0.0
        self.worms: List[WormSpecimen] = []
        self.eggs: List[dict] = []
        self.lifecycle_enabled: bool = True
        self.lifecycle_speed: float = 1.0
        self.next_worm_idx = 2
        self.eggs_laid_total = 0
        self.hatched_total = 0
        self.matings_total = 0
        self.selected_id: str = "worm-1"
        self.paused: bool = False
        self.training_steps: int = 0
        self.experience_count: int = 0
        self._load_counts()

        self.realtime_ratio: float = 1.0
        self._last_save_ts: float = time.time()
        self.pop_state_path = os.path.join(self.data_dir, "population_state.json")
        self._rebuild_dish()
        if not self._load_population():
            # Default: start with 1 adult biological hermaphrodite (302 neurons)
            w1 = WormSpecimen("worm-1", "Червь #1 (302 Био)", "bio", self.connectome,
                              start_x=-6.0, start_z=2.0, start_heading=-0.35,
                              sex="hermaphrodite", stage="adult")
            self._load_plasticity(w1)
            self.worms.append(w1)
            self._attach_reference(w1, -6.0, 2.0, -0.35)
            self.selected_id = w1.worm_id
            self.save_population()

    def _load_counts(self):
        exp_path = os.path.join(self.data_dir, "experience_memory.jsonl")
        if os.path.exists(exp_path):
            with open(exp_path, "r", encoding="utf-8") as f:
                self.experience_count = sum(1 for line in f if line.strip())
        meta_path = os.path.join(self.data_dir, "training_meta.json")
        if os.path.exists(meta_path):
            try:
                import json
                with open(meta_path, "r", encoding="utf-8") as f:
                    m = json.load(f)
                self.training_steps = int(m.get("training_steps", 0))
            except Exception:
                pass

    def _load_plasticity(self, worm: WormSpecimen):
        p = os.path.join(self.data_dir, "plasticity_weights.npz")
        if os.path.exists(p):
            try:
                arr = np.load(p)["W_plastic"]
                if arr.shape == worm.W_plastic.shape:
                    worm.W_plastic[:] = arr
            except Exception:
                pass

    def save_plasticity(self):
        w = self.get_selected()
        if w is not None:
            p = os.path.join(self.data_dir, "plasticity_weights.npz")
            np.savez_compressed(p, W_plastic=w.W_plastic)
        meta_path = os.path.join(self.data_dir, "training_meta.json")
        import json
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({"training_steps": self.training_steps, "experience_count": self.experience_count}, f)

    def save_population(self):
        try:
            worms_data = []
            for w in self.worms:
                if w.dead:
                    continue
                uterus = 0.0
                if getattr(w, "ref", None) is not None:
                    uterus = float(w.ref.uterus_eggs()) if hasattr(w.ref, 'uterus_eggs') else float(w.ref.sim.egglaying.eggs)
                worms_data.append({
                    "id": w.worm_id,
                    "name": w.name,
                    "mode": w.mode,
                    "sex": w.sex,
                    "stage": w.stage,
                    "head_x": float(w.head_x),
                    "head_z": float(w.head_z),
                    "heading": float(w.heading),
                    "age_s": float(w.age_s),
                    "adult_age_s": float(w.adult_age_s),
                    "lifespan_s": float(w.lifespan_s),
                    "stage_age_s": float(w.stage_age_s),
                    "eggs_laid": int(w.eggs_laid),
                    "mated_recently_s": float(w.mated_recently_s),
                    "food_eaten": float(w.food_eaten),
                    "uterus_eggs": uterus,
                })
            payload = {
                "version": 2,
                "selected_id": self.selected_id,
                "next_worm_idx": self.next_worm_idx,
                "lifecycle_enabled": self.lifecycle_enabled,
                "lifecycle_speed": self.lifecycle_speed,
                "eggs_laid_total": self.eggs_laid_total,
                "hatched_total": self.hatched_total,
                "matings_total": self.matings_total,
                "deaths_total": self.deaths_total,
                "worms": worms_data,
                "eggs": list(self.eggs),
            }
            tmp = self.pop_state_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp, self.pop_state_path)
            self._last_save_ts = time.time()
        except Exception:
            pass

    def maybe_save_population(self, force: bool = False):
        if force or (time.time() - getattr(self, "_last_save_ts", 0.0) >= 10.0):
            self.save_population()

    def _load_population(self) -> bool:
        if not os.path.exists(self.pop_state_path):
            return False
        try:
            with open(self.pop_state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            wlist = data.get("worms")
            if not isinstance(wlist, list) or (len(wlist) == 0 and not data.get("eggs")):
                return False
            self.lifecycle_enabled = bool(data.get("lifecycle_enabled", True))
            self.lifecycle_speed = float(data.get("lifecycle_speed", 1.0))
            self.next_worm_idx = int(data.get("next_worm_idx", len(wlist) + 1))
            self.eggs_laid_total = int(data.get("eggs_laid_total", 0))
            self.hatched_total = int(data.get("hatched_total", 0))
            self.matings_total = int(data.get("matings_total", 0))
            self.deaths_total = int(data.get("deaths_total", 0))
            self.eggs = list(data.get("eggs") or [])
            self.worms = []
            self.pool.warm_workers(len(wlist))
            for item in wlist:
                wid = str(item.get("id") or f"worm-{self.next_worm_idx}")
                name = str(item.get("name") or wid)
                mode = str(item.get("mode") or "bio")
                if mode not in MODE_LABELS:
                    mode = "bio"
                sex = str(item.get("sex") or "hermaphrodite")
                if sex not in SEX_RU:
                    sex = "hermaphrodite"
                stage = str(item.get("stage") or "adult")
                if stage not in STAGES:
                    stage = "adult"
                hx = float(item.get("head_x", -6.0))
                hz = float(item.get("head_z", 2.0))
                hd = float(item.get("heading", -0.35))
                w = WormSpecimen(wid, name, mode, self.connectome,
                                 start_x=hx, start_z=hz, start_heading=hd,
                                 sex=sex, stage=stage)
                w.age_s = float(item.get("age_s", 0.0))
                w.adult_age_s = float(item.get("adult_age_s", 0.0))
                if item.get("lifespan_s"):
                    w.lifespan_s = float(item["lifespan_s"])
                w.stage_age_s = float(item.get("stage_age_s", 0.0))
                w.eggs_laid = int(item.get("eggs_laid", 0))
                w.mated_recently_s = float(item.get("mated_recently_s", 0.0))
                w.food_eaten = float(item.get("food_eaten", 0.0))
                if wid == "worm-1":
                    self._load_plasticity(w)
                self.worms.append(w)
                self._attach_reference(w, hx, hz, hd,
                                       food_eaten=w.food_eaten,
                                       uterus_eggs=item.get("uterus_eggs"))
            sel = str(data.get("selected_id") or "")
            if any(w.worm_id == sel for w in self.worms):
                self.selected_id = sel
            elif self.worms:
                self.selected_id = self.worms[0].worm_id
            else:
                self.selected_id = ""
            return True
        except Exception:
            # Never replace an active saved population if a worker fails.
            raise

    def remove_worm(self, worm_id: Optional[str] = None) -> dict:
        target_id = worm_id or self.selected_id
        idx = next((i for i, w in enumerate(self.worms) if w.worm_id == target_id), None)
        if idx is None:
            return {"ok": False, "error": "worm not found"}
        removed = self.worms.pop(idx)
        self.pool.remove_worm(removed.worm_id)
        if self.selected_id == removed.worm_id:
            self.selected_id = self.worms[0].worm_id if self.worms else ""
        self.save_population()
        return {"ok": True, "removed_id": removed.worm_id, "selected_id": self.selected_id, "worm_count": len(self.worms)}


    def get_selected(self) -> Optional[WormSpecimen]:
        for w in self.worms:
            if w.worm_id == self.selected_id:
                return w
        return self.worms[0] if self.worms else None

    def spawn_worm(self, mode: str = "bio", sex: str = "hermaphrodite", stage: str = "adult",
                   x: Optional[float] = None, z: Optional[float] = None, select: bool = True) -> WormSpecimen:
        idx = self.next_worm_idx
        self.next_worm_idx += 1
        wid = f"worm-{idx}"
        if mode not in MODE_LABELS:
            mode = "bio"
        sex = sex if sex in SEX_RU else "hermaphrodite"
        stage = stage if stage in STAGES else "adult"
        parts = [MODE_LABELS[mode]]
        if sex == "male":
            parts.append("Самец")
        if stage != "adult":
            parts.append(stage if stage != "dauer" else "Дауэр")
        label = f"Червь #{idx} (" + ", ".join(parts) + ")"
        ang = float(np.random.uniform(0.0, 2.0 * math.pi))
        r = float(np.random.uniform(4.0, 14.0))
        sx = math.cos(ang) * r if x is None else float(x)
        sz = math.sin(ang) * r if z is None else float(z)
        w = WormSpecimen(wid, label, mode, self.connectome, start_x=sx, start_z=sz, start_heading=ang + 1.2, sex=sex, stage=stage)
        self.worms.append(w)
        sx, sz = self._free_spawn_position(sx, sz, w)
        self._attach_reference(w, sx, sz, ang + 1.2)
        if select:
            self.selected_id = wid
        self.save_population()
        return w

    def step_all(self, dt: float):
        if self.paused:
            return
        t0 = time.perf_counter()
        self._update_pheromone_fields()
        self._reference_step_all(dt)
        if self.lifecycle_enabled:
            self._lifecycle_step(dt * self.lifecycle_speed)
        else:
            self._mating_contacts(dt)
        elapsed_s = max(1e-6, time.perf_counter() - t0)
        self.last_tick_ms = elapsed_s * 1000.0
        self.tick_count = getattr(self, "tick_count", 0) + 1
        self.maybe_save_population()

    def run_trial(self, trial: str, x: Optional[float] = None, z: Optional[float] = None) -> dict:
        w = self.get_selected()
        if w is None:
            return {"ok": False, "error": "no worm"}

        if trial == "chemotaxis":
            self.env.active_trial = "chemotaxis"
            self.env.food_active = True
            self.env.toxin_active = False
            self.env.thermal_active = False
            if x is not None and z is not None:
                self.env.food_pos = np.array([clamp(x, -30.0, 30.0), clamp(z, -30.0, 30.0)], dtype=np.float32)
            else:
                # Place bacterial food lawn ~18 units ahead-right of worm
                ang = w.heading + 0.65
                fx = clamp(w.head_x + math.cos(ang) * 18.0, -24.0, 24.0)
                fz = clamp(w.head_z + math.sin(ang) * 18.0, -24.0, 24.0)
                self.env.food_pos = np.array([fx, fz], dtype=np.float32)
            self.env.sync_primary_patch()
            w.add_event("Испытание Хемотаксис: капля бактерий E. coli OP50 нанесена на агар.")
            return {"ok": True, "trial": "chemotaxis", "note": "Капля E. coli размещена на агаре."}

        if trial == "touch_nose":
            self.env.active_trial = "touch_nose"
            w.trigger_touch("nose", habituation_mode=False)
            return {"ok": True, "trial": "touch_nose", "note": "Касание носа (ALM/AVM): откат и омега-разворот."}

        if trial == "touch_tail":
            self.env.active_trial = "touch_tail"
            w.trigger_touch("tail", habituation_mode=False)
            return {"ok": True, "trial": "touch_tail", "note": "Касание хвоста (PLM): ускорение вперед."}

        if trial == "toxin":
            self.env.active_trial = "toxin"
            self.env.toxin_active = True
            # Place osmotic/toxin barrier right in front of the worm's head!
            tx = clamp(w.head_x + math.cos(w.heading) * 6.5, -26.0, 26.0)
            tz = clamp(w.head_z + math.sin(w.heading) * 6.5, -26.0, 26.0)
            self.env.toxin_pos = np.array([tx, tz], dtype=np.float32)
            self.env.patches_dirty = True
            w.add_event("Испытание Токсин: осмотический барьер перед головой (активация ASH).")
            return {"ok": True, "trial": "toxin", "note": "Осмотический барьер поставлен перед червем."}

        if trial == "thermal":
            self.env.active_trial = "thermal"
            self.env.thermal_active = True
            self.env.toxin_active = False
            self.env.thermal_center_x = -15.0 if w.head_x > 0 else 15.0
            w.add_event("Испытание Тепловой градиент: сенсоры AFD ищут комфортную зону 20 C.")
            return {"ok": True, "trial": "thermal", "note": "Включен тепловой градиент 16-24 C (цель 20 C)."}

        if trial == "habituation":
            self.env.active_trial = "habituation"
            w.trigger_touch("nose", habituation_mode=True)
            return {
                "ok": True,
                "trial": "habituation",
                "sensitivity": round(w.std_anterior, 2),
                "taps": w.habituation_taps,
                "note": f"Привыкание (удар #{w.habituation_taps}): чувствительность {int(w.std_anterior*100)}%.",
            }

        if trial == "reset":
            self.env.active_trial = "free"
            self.env.food_active = True
            self.env.food_pos = np.array([15.0, -10.0], dtype=np.float32)
            self.env.toxin_active = False
            self.env.thermal_active = False
            w.std_anterior = 1.0
            w.habituation_taps = 0
            self.env.food_patches = self.env.food_patches[:1]
            self.env.sync_primary_patch()
            w.add_event("Среда агара сброшена к стандартным условиям.")
            return {"ok": True, "trial": "reset", "note": "Среда сброшена."}

        return {"ok": False, "error": f"Unknown trial: {trial}"}

    # ------------------------------------------------------------------
    # Sex-specific behavior and live life cycle
    # ------------------------------------------------------------------
    def _hermaphrodites(self):
        return [w for w in self.worms if w.sex == "hermaphrodite"]

    def _update_pheromone_fields(self):
        """Compute local hermaphrodite ascaroside pheromone at each male's nose for sensory neurons."""
        herms = [h for h in self._hermaphrodites() if not h.dead and h.stage in ("L4", "adult")]
        for w in self.worms:
            w.mate_target = None
            if w.ref is not None:
                w.ref.set_reproductive_state(w.sex, w.stage, w.mated_recently_s > 0.0)
            if w.sex != "male" or w.dead or w.stage not in ("L4", "adult") or not herms:
                w.pheromone_level = 0.0
                if w.ref is not None:
                    w.ref.pheromone_level = 0.0
                continue
            # Gaussian pheromone plume around each adult/L4 hermaphrodite (length scale ~18 scene units = 1.8 mm)
            p_sum = 0.0
            for h in herms:
                mid = h.nodes[len(h.nodes) // 2]
                d2 = (float(mid[0]) - w.head_x) ** 2 + (float(mid[1]) - w.head_z) ** 2
                p_sum += math.exp(-d2 / (2.0 * 18.0 * 18.0))
            p_val = min(1.0, p_sum)
            w.pheromone_level = p_val
            if w.ref is not None:
                w.ref.pheromone_level = p_val

    def _mating_contacts(self, dt: float):
        """Neural mating: physical contact feeds posterior sensory neurons; sperm transfer requires sustained neural drive."""
        herms = [h for h in self._hermaphrodites() if not h.dead and h.stage in ("L4", "adult")]
        for h in herms:
            if h.mated_recently_s > 0.0:
                h.mated_recently_s = max(0.0, h.mated_recently_s - dt)
        for m in self.worms:
            if m.mated_recently_s > 0.0:
                m.mated_recently_s = max(0.0, m.mated_recently_s - dt)
            if m.sex != "male" or m.dead or m.stage not in ("L4", "adult"):
                m.mate_contact = False
                m.mating_progress = 0.0
                m.mating_drive = 0.0
                if m.ref is not None:
                    m.ref.tail_mate_contact = 0.0
                continue
            tail = m.nodes[-1]
            head = m.nodes[0]
            contact_herm = None
            for h in herms:
                d_tail = float(np.min(np.hypot(h.nodes[:, 0] - tail[0], h.nodes[:, 1] - tail[1])))
                d_head = float(np.min(np.hypot(h.nodes[:, 0] - head[0], h.nodes[:, 1] - head[1])))
                if min(d_tail, d_head) < 1.5:
                    contact_herm = h
                    break
            m.mate_contact = contact_herm is not None
            if m.ref is not None:
                m.ref.tail_mate_contact = 1.0 if contact_herm is not None else 0.0
                m.mating_drive = m.ref.mating_neural_drive()
            else:
                m.mating_drive = 0.0
            if contact_herm is not None and m.mated_recently_s <= 0.0:
                # Sperm transfer emerges when male neural mating circuit sustains drive and hermaphrodite is receptive
                if m.mating_drive >= 0.42 and contact_herm.speed_mm_s < 0.35:
                    m.mating_progress += dt * (0.6 + m.mating_drive)
                else:
                    m.mating_progress = max(0.0, m.mating_progress - 0.3 * dt)
                if m.mating_progress >= 2.5:
                    m.mating_progress = 0.0
                    self.matings_total += 1
                    m.mated_recently_s = 60.0
                    contact_herm.mated_recently_s = 120.0
                    m.add_event("Нейронный контур спаривания: контакт, поиск вульвы и передача спермы.")
                    contact_herm.add_event("Спаривание с самцом: перекрестное оплодотворение (~50% самцов в потомстве).")
                    self.save_population()
            else:
                m.mating_progress = max(0.0, m.mating_progress - 0.5 * dt)

    def _lifecycle_step(self, dt: float):
        self._mating_contacts(dt)
        changed = False
        # 1. Neural egg-laying from celegans-sim (HSNL/R + VC01-05 + serotonin + pharyngeal food intake)
        for w in list(self.worms):
            if w.dead or w.sex != "hermaphrodite" or w.stage != "adult" or w.ref is None:
                continue
            laid_now = w.ref.consume_laid_eggs()
            if laid_now > 0:
                vulva = w.nodes[len(w.nodes) // 2]
                male_prob = 0.5 if w.mated_recently_s > 0.0 else 0.002
                for _ in range(laid_now):
                    self.eggs.append({
                        "id": f"egg-{self.eggs_laid_total + 1}",
                        "x": float(vulva[0]) + float(np.random.uniform(-0.25, 0.25)),
                        "z": float(vulva[1]) + float(np.random.uniform(-0.25, 0.25)),
                        "age_s": 0.0,
                        "sex": "male" if np.random.random() < male_prob else "hermaphrodite",
                        "mode": w.mode if w.mode != "mega5m" else "bio",
                        "angle": float(np.random.uniform(0.0, math.pi)),
                    })
                    self.eggs_laid_total += 1
                    w.eggs_laid += 1
                w.add_event("Нейроны HSN/VC активировали вульву: отложено яйцо на агар.")
                changed = True

        # 2. Egg incubation and hatching into brain-controlled L1 larvae (no artificial population cap)
        remaining = []
        for e in self.eggs:
            e["age_s"] += dt
            if e["age_s"] >= EGG_HATCH_S:
                larva = self.spawn_worm(e["mode"], sex=e["sex"], stage="L1", x=e["x"], z=e["z"], select=False)
                larva.born_from_egg = True
                larva.heading = e["angle"]
                larva.add_event("Вылупление из яйца: личинка L1 с собственным мозгом.")
                self.hatched_total += 1
                changed = True
            else:
                remaining.append(e)
        self.eggs = remaining

        # 3. Growth, molting, dauer entry (under prolonged starvation) and exit
        for w in self.worms:
            if w.dead:
                continue
            _, on_lawn = self.env.food_concentration(w.head_x, w.head_z)
            fed = on_lawn and self.env.food_active
            if w.molt_timer > 0.0:
                w.molt_timer = max(0.0, w.molt_timer - dt)
                continue
            if w.stage == "dauer":
                if fed:
                    w.set_stage("L4")
                    w.molt_timer = MOLT_LETHARGUS_S
                    w.add_event("Выход из дауэра: линька в L4 при появлении пищи.")
                    changed = True
                continue
            if w.stage == "adult":
                continue
            if fed:
                w.starved_s = 0.0
                w.stage_age_s += dt
            else:
                w.starved_s += dt
                w.stage_age_s += dt * 0.25
            if w.stage in ("L1", "L2") and w.starved_s > 150.0:
                w.set_stage("dauer")
                w.molt_timer = MOLT_LETHARGUS_S
                w.add_event("Голодание: переход в устойчивую стадию дауэр.")
                changed = True
                continue
            if w.stage_age_s >= STAGE_DURATION_S.get(w.stage, 1e9):
                nxt = NEXT_STAGE[w.stage]
                w.set_stage(nxt)
                w.molt_timer = MOLT_LETHARGUS_S
                w.add_event(f"Линька: переход в стадию {STAGE_RU[nxt]} ({w.bio_neuron_count} нейронов).")
                changed = True
        if changed:
            self.save_population()

    def lifecycle_summary(self) -> dict:
        stages = {}
        for w in self.worms:
            stages[w.stage] = stages.get(w.stage, 0) + 1
        return {
            "enabled": self.lifecycle_enabled,
            "speed": self.lifecycle_speed,
            "eggs_on_agar": len(self.eggs),
            "eggs_laid_total": self.eggs_laid_total,
            "hatched_total": self.hatched_total,
            "matings_total": self.matings_total,
            "worm_count": len(self.worms),
            "male_count": sum(1 for w in self.worms if w.sex == "male"),
            "hermaphrodite_count": sum(1 for w in self.worms if w.sex == "hermaphrodite"),
            "stages": stages,
            "max_worms": MAX_WORMS,
            "max_eggs": MAX_EGGS,
        }

    def xray_topology(self) -> dict:
        """Static 302-neuron anatomical coordinates and roles sent once to the 3D client."""
        return {
            "names": self.connectome.neuron_names,
            "positions": [[round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3)] for p in self.connectome.positions],
            "roles": [int(r) for r in self.connectome.role_code],
            "muscle_names": self.connectome.muscle_names,
        }

    def get_state(self) -> dict:
        sel = self.get_selected()
        sel_dict = sel.to_state_dict(include_xray=True) if sel else {}
        return {
            "ok": True,
            "paused": self.paused,
            "connectome": self.connectome.summary(),
            "neuron_count": sel.neuron_count if sel else self.connectome.n_neurons,
            "brainstem_neuron_count": self.connectome.n_neurons,
            "mode": sel.mode if sel else "bio",
            "tick_ms": round(getattr(self, "last_tick_ms", 0.0), 2),
            "tick_count": getattr(self, "tick_count", 0),
            "muscle_count": self.connectome.n_muscles,
            "selected_id": self.selected_id,
            "selected": sel_dict,
            "worms": [w.to_state_dict(include_xray=(w.worm_id == self.selected_id)) for w in self.worms],
            "environment": self.env.to_dict(),
            "eggs": [{"id": e["id"], "x": round(e["x"], 2), "z": round(e["z"], 2), "age_s": round(e["age_s"], 1),
                      "progress": round(min(1.0, e["age_s"] / EGG_HATCH_S), 3), "sex": e["sex"], "angle": round(e["angle"], 3)} for e in self.eggs],
            "lifecycle": self.lifecycle_summary(),
            "eggs_on_agar": len(self.eggs),
            "deaths_total": self.deaths_total,
            "physics_engine": "celegans-sim (YesterdaysLemon, MIT)",
            "realtime_ratio": round(float(getattr(self, "realtime_ratio", 1.0)), 2),
            "brain_control": "302-neuron connectome (HSN/VC egg-laying, AWA/ASK/ASE pheromone chemotaxis, RIS sleep, pharyngeal pumping)",
            "limitations": "Both sexes currently run on the 302-neuron hermaphrodite connectome (the 83 male-specific tail/CEM neurons are coupled through shared sensory/motor pathways).",
            "max_node_jump": round(float(self.max_node_jump), 4),
            "min_pair_clearance": round(float(self.min_pair_clearance), 4),
            "experience_count": self.experience_count,
            "training_steps": self.training_steps,
            # Top-level convenience mirrors for easy API inspection
            "behavior_state": sel_dict.get("behavior", "forward"),
            "speed_mm_s": sel_dict.get("speed_mm_s", 0.0),
            "wavelength_L": sel_dict.get("wavelength_L", 0.85),
            "omega_turn_count": sel_dict.get("omega_turn_count", 0),
            "chemotaxis_index": sel_dict.get("chemotaxis_index", 0.0),
            "food_eaten": sel_dict.get("food_eaten", 0.0),
            "age_s": sel_dict.get("age_s", 0.0),
            "neuromodulators": sel_dict.get("neuromodulators", {}),
            "active_top_neurons": sel_dict.get("active_top_neurons", []),
            "mega": sel_dict.get("mega"),
        }


    # ------------------------------------------------------------------
    # celegans-sim reference physics
    # ------------------------------------------------------------------
    def _rebuild_dish(self):
        toxin = None
        if self.env.toxin_active:
            toxin = (float(self.env.toxin_pos[0]), float(self.env.toxin_pos[1]))
        self.dish.rebuild(self.env.food_patches, toxin)
        self.pool.rebuild_dish(self.env.food_patches, toxin)
        self.env.patches_dirty = False

    def _attach_reference(self, w: WormSpecimen, nose_x: float, nose_z: float, facing: float,
                          food_eaten=None, uterus_eggs=None):
        seed = abs(hash(w.worm_id)) % 100000 + 11
        w.ref = RemoteReferenceWorm(
            self.pool, w.worm_id, seed, nose_x, nose_z, facing,
            sex=w.sex, stage=w.stage, food_eaten=food_eaten, uterus_eggs=uterus_eggs,
        )
        w.N_NODES = len(w.ref.nodes_scene())
        self._sync_worm(w, 0.0)

    def _sync_worm(self, w: WormSpecimen, dt: float):
        ref = w.ref
        snap = ref.snap
        nodes = ref.nodes_scene().copy()
        target_ls = w.length_scale
        cur = getattr(w, "display_scale", None)
        if cur is None:
            cur = target_ls
        elif dt > 0.0:
            # grow smoothly across molts so the displayed body never jumps
            cur += (target_ls - cur) * min(1.0, dt / 1.5)
        w.display_scale = cur
        ls = cur
        if ls != 1.0:
            c = nodes.mean(axis=0)
            nodes = c + (nodes - c) * ls
        w.nodes = nodes
        w.head_x = float(nodes[0, 0])
        w.head_z = float(nodes[0, 1])
        v = nodes[0] - nodes[1]
        w.heading = math.atan2(float(v[1]), float(v[0]))
        # Solver arrays follow anatomy, the inspector follows c302 label order.
        if not hasattr(self, "_neuron_order"):
            import re
            from worm.dataset import load
            anatomy = load()
            ni = {re.sub(r"0(?=[1-9]$)", "", k):i for i,k in enumerate(anatomy.names)}
            mi = {k[1].lower()+"BWM"+k[2]+str(int(k[3:])):i
                  for i,k in enumerate(anatomy.muscle_names)}
            if set(ni)!=set(w.c.neuron_names) or set(mi)!=set(w.c.muscle_names):
                raise ValueError("Incompatible neuron/muscle names")
            self._neuron_order = np.array([ni[k] for k in w.c.neuron_names])
            self._muscle_order = np.array([mi[k] for k in w.c.muscle_names])
        act = snap["act"][self._neuron_order]
        w.V = snap["voltage_mv"][self._neuron_order] / 1000.
        if act.shape[0] == w.S.shape[0]:
            w.S = np.clip(act, 0.0, 1.0)
        tens = snap["tens"][self._muscle_order]
        if tens.shape[0] == w.muscles.shape[0]:
            mx = float(np.max(np.abs(tens))) + 1e-6
            w.muscles = tens / mx
        w.dopamine = clamp(float(snap.get("dopamine", 0.2)), 0.0, 1.0)
        w.serotonin = clamp(float(snap.get("serotonin", 0.2)), 0.0, 1.0)
        w.octopamine = clamp(float(snap.get("octopamine", 0.15)), 0.0, 1.0)
        w.pharynx_pump_hz = float(snap.get("pharynx_hz", 0.0))
        if dt > 0.0:
            w.pharynx_pump_phase = (w.pharynx_pump_phase + 2.0 * math.pi * w.pharynx_pump_hz * dt) % (2.0 * math.pi)
        w.asleep = bool(snap.get("asleep", False))
        w.food_eaten = float(snap.get("food_eaten", 0.0))
        w.satiety = clamp(0.25 + 0.08 * w.food_eaten, 0.05, 1.0)
        w.speed_mm_s = float(snap.get("path_speed", snap.get("speed", 0.0)))
        w.reversal_count = int(snap.get("reversal_events", 0))
        w.omega_turn_count = int(snap.get("omega_events", 0))
        food_here = float(snap.get("food_at_head", 0.0))
        d = snap.get("direction", "forward")
        head_k = float(snap.get("head_k", 0.0))
        if w.dead:
            w.behavior = "dead"
        elif w.asleep:
            w.behavior = "quiescence"
        elif head_k > 9.0:
            w.behavior = "omega_turn"
        elif d == "backward":
            w.behavior = "reverse"
        elif d == "still":
            w.behavior = "still"
        elif food_here > 0.25:
            w.behavior = "dwelling"
        else:
            w.behavior = "forward"
        _, on_lawn = self.env.food_concentration(w.head_x, w.head_z)
        if self.env.food_patches:
            d_food = min(math.hypot(w.head_x - float(p["x"]), w.head_z - float(p["z"])) for p in self.env.food_patches)
            w.chemotaxis_samples.append(clamp(1.0 - d_food / 28.0, -1.0, 1.0))
            w.chemotaxis_index = float(np.mean(w.chemotaxis_samples))
        if dt > 0.0:
            w._trail_accum += dt
            if w._trail_accum >= 0.14:
                w._trail_accum = 0.0
                mid = nodes[len(nodes) // 2]
                w.trail.append([round(float(mid[0]), 2), round(float(mid[1]), 2)])

    def _body_radius(self, w: WormSpecimen) -> float:
        return 0.40 * w.radius_scale

    def _free_spawn_position(self, sx: float, sz: float, newcomer: WormSpecimen):
        # Keep the whole new body away from existing bodies.
        for attempt in range(60):
            ok = True
            for o in self.worms:
                if o is newcomer or o.ref is None:
                    continue
                d = float(np.min(np.hypot(o.nodes[:, 0] - sx, o.nodes[:, 1] - sz)))
                if d < 10.0 * newcomer.length_scale + 2.0:
                    # nose distance alone is not enough, check full body below
                    pass
                dd = np.hypot(o.nodes[:, 0] - sx, o.nodes[:, 1] - sz)
                if float(dd.min()) < 11.0:
                    ok = False
                    break
            if ok and math.hypot(sx, sz) < self.env.radius - 12.0:
                return sx, sz
            ang = float(np.random.uniform(0.0, 2.0 * math.pi))
            r = float(np.random.uniform(2.0, self.env.radius - 14.0))
            sx = math.cos(ang) * r
            sz = math.sin(ang) * r
        return sx, sz

    def _worm_contacts(self):
        worms = [w for w in self.worms if w.ref is not None]
        for w in worms:
            w.ref.pending_contact[:] = 0.0
        min_clear = 99.0
        for i in range(len(worms)):
            a = worms[i]
            for j in range(i + 1, len(worms)):
                b = worms[j]
                ra = self._body_radius(a)
                rb = self._body_radius(b)
                want = ra + rb
                A = a.nodes
                B = b.nodes
                diff = A[:, None, :] - B[None, :, :]
                dist = np.sqrt((diff ** 2).sum(axis=2))
                md = float(dist.min())
                min_clear = min(min_clear, md - want)
                # soft zone starts a little before touch
                zone = want + 0.25
                hit = dist < zone
                if not np.any(hit):
                    continue
                # map displayed nodes back to physics nodes (same index)
                fa = np.zeros_like(a.ref.pending_contact)
                fb = np.zeros_like(b.ref.pending_contact)
                ii, jj = np.nonzero(hit)
                for ia, ib in zip(ii, jj):
                    d = float(dist[ia, ib])
                    if d < 1e-6:
                        dirv = np.array([1.0, 0.0])
                        d = 1e-6
                    else:
                        dirv = diff[ia, ib] / d
                    pen = zone - d
                    # stronger once actually overlapping
                    k = 9.0 if d < want else 3.0
                    f = k * pen
                    fa[ia] += dirv * f
                    fb[ib] -= dirv * f
                a.ref.pending_contact += fa
                b.ref.pending_contact += fb
        self.min_pair_clearance = min_clear

    def _separate_overlaps(self):
        # Positional safety net: if bodies still overlap, translate them apart rigidly
        # by a small capped amount so no node ever jumps.
        worms = [w for w in self.worms if w.ref is not None]
        for _ in range(2):
            for i in range(len(worms)):
                a = worms[i]
                for j in range(i + 1, len(worms)):
                    b = worms[j]
                    want = self._body_radius(a) + self._body_radius(b)
                    diff = a.nodes[:, None, :] - b.nodes[None, :, :]
                    dist = np.sqrt((diff ** 2).sum(axis=2))
                    ia, ib = np.unravel_index(int(np.argmin(dist)), dist.shape)
                    d = float(dist[ia, ib])
                    if d >= want:
                        continue
                    if d < 1e-6:
                        dirv = np.array([1.0, 0.0])
                    else:
                        dirv = (a.nodes[ia] - b.nodes[ib]) / d
                    push = min(0.5 * (want - d) + 0.01, 0.12)
                    a.ref.translate(float(dirv[0]) * push, float(dirv[1]) * push)
                    b.ref.translate(-float(dirv[0]) * push, -float(dirv[1]) * push)
                    self._sync_worm(a, 0.0)
                    self._sync_worm(b, 0.0)

    def _aging_step(self, w: WormSpecimen, dt: float):
        if w.dead:
            w.dead_s += dt
            return
        if w.stage == "adult":
            w.adult_age_s += dt
        frac = w.adult_age_s / max(1.0, w.lifespan_s)
        if frac > 0.6:
            w.senescent = True
            w.vigor = max(0.18, 1.0 - 0.82 * (frac - 0.6) / 0.4)
            if not getattr(w, "_sen_logged", False):
                w._sen_logged = True
                w.add_event("Старение: мышцы слабеют, движение постепенно замедляется.")
        else:
            w.vigor = 1.0
        stage_vigor = {"L1": 0.9, "L2": 0.95}.get(w.stage, 1.0)
        if w.ref is not None:
            w.ref.vigor = w.vigor * stage_vigor
            if w.molt_timer > 0.0:
                w.ref.vigor *= 0.15
        if w.stage == "adult" and frac >= 1.0:
            w.dead = True
            w.dead_s = 0.0
            self.deaths_total += 1
            w.add_event("Естественная смерть от старости.")
            self.save_population()

    def _reference_step_all(self, dt: float):
        if self.env.patches_dirty:
            self._rebuild_dish()
        self._worm_contacts()
        inputs = {}
        for w in self.worms:
            if w.ref is None:
                continue
            w.age_s += dt
            if w.dead:
                continue
            self._steer_extras(w)
            w.ref.flush_pokes()
            c = w.ref.pending_contact if np.any(w.ref.pending_contact) else None
            inputs[w.worm_id] = (
                w.ref.vigor, w.ref.steer, w.ref.pheromone_level, w.ref.tail_mate_contact,
                c, w.sex, w.stage, w.mated_recently_s > 0.0,
            )
        if inputs:
            snaps = self.pool.step_all(dt, inputs)
            prev = {w.worm_id: w.nodes.copy() for w in self.worms}
            for w in self.worms:
                if w.ref is not None and w.worm_id in snaps:
                    w.ref.apply_snapshot(snaps[w.worm_id])
                    self._sync_worm(w, dt)
            self._separate_overlaps()
            for w in self.worms:
                p = prev.get(w.worm_id)
                if p is not None and p.shape == w.nodes.shape:
                    self.max_node_jump = max(self.max_node_jump, float(np.linalg.norm(w.nodes - p, axis=1).max()))
        for w in self.worms:
            self._aging_step(w, dt)
        # remove corpses after a short while
        keep = []
        for w in self.worms:
            if w.dead and w.dead_s > 25.0 and (len(self.worms) > 1 or self.eggs):
                if w.worm_id == self.selected_id:
                    alive = [x for x in self.worms if not x.dead and x is not w]
                    if alive:
                        self.selected_id = alive[0].worm_id
                self.pool.remove_worm(w.worm_id)
                continue
            keep.append(w)
        self.worms = keep

    def _steer_extras(self, w: WormSpecimen):
        ref = w.ref
        steer = 0.0
        if w.mode == "mega5m":
            if w.mega is None and not w.mega_error:
                w._ensure_mega()
            if w.mega is not None:
                odor, on_lawn = self.env.food_concentration(w.head_x, w.head_z)
                sensory = {
                    "odor_left": odor, "odor_right": odor, "odor_rise": 0.0, "odor_fall": 0.0,
                    "nociception": 0.0, "touch_ant": 0.0, "touch_post": 0.0, "thermo": 0.0,
                    "food_contact": 1.0 if on_lawn else 0.0,
                    "brainstem_activity": float(np.mean(w.S)),
                }
                neuromod = {"dopamine": w.dopamine, "serotonin": w.serotonin,
                            "octopamine": w.octopamine, "tyramine": w.tyramine}
                ro = w.mega.step(sensory, neuromod, 0.8 if on_lawn else 0.0, 0.0, 0.02)
                w.mega_prev_readout = dict(ro)
                steer += clamp(0.08 * float(ro.get("steer", 0.0)), -0.08, 0.08)
        # Biological worms have zero scripted muscle steering; pheromones enter sensory neurons only.
        # Low-pass the extra head moment so steering never whips the nose
        prev = getattr(w, "_steer_smooth", 0.0)
        prev += (steer - prev) * 0.08
        w._steer_smooth = prev
        ref.steer = prev
