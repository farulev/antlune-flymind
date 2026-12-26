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
import math
import os
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

from wormmind_connectome import CElegansConnectome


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

    def food_concentration(self, x: float, z: float) -> Tuple[float, bool]:
        if not self.food_active:
            return 0.0, False
        dx = x - float(self.food_pos[0])
        dz = z - float(self.food_pos[1])
        d2 = dx * dx + dz * dz
        d = math.sqrt(d2)
        # Long-range volatile olfactory odor gradient + dense bacterial lawn
        odor = self.food_strength * math.exp(-d2 / (2.0 * 24.0 * 24.0))
        on_lawn = d < self.food_radius
        return odor, on_lawn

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
    ):
        self.worm_id = worm_id
        self.name = name
        self.mode = mode  # "bio" or "supermind"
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

        # Articulated 28-segment spine in horizontal agar plane (x, z)
        self.ds = self.BODY_LENGTH / self.N_SEGMENTS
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
        self.steer_bias += (target_steer - self.steer_bias) * min(1.0, dt * 3.5)

        # Combine real 95-muscle NMJ differential + proprioceptive traveling wave
        muscle_curv = self.seg_muscle_w @ self.muscles  # (28,)
        k_wave = 2.0 * math.pi / (self.wavelength_L * self.BODY_LENGTH)
        amp_base = 0.08 if self.behavior == "quiescence" else 0.44

        target_kappa = np.zeros(self.N_SEGMENTS, dtype=np.float32)
        for i in range(self.N_SEGMENTS):
            s = i * self.ds
            u = s / self.BODY_LENGTH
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
            "muscle_activity": [int(round(float(x) * 100.0)) for x in self.muscles],
        }
        if include_xray:
            # Quantize 302 neuron activities to 0..100 integers for super-fast JSON transfer
            d["xray_activity"] = [int(round(float(x) * 100.0)) for x in self.S]
        return d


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
        self.worms: List[WormSpecimen] = []
        self.selected_id: str = "worm-1"
        self.paused: bool = False
        self.training_steps: int = 0
        self.experience_count: int = 0
        self._load_counts()

        # Spawn primary biological worm + supermind worm option
        w1 = WormSpecimen("worm-1", "Червь #1 (302 Био)", "bio", self.connectome, start_x=-10.0, start_z=4.0, start_heading=-0.35)
        self._load_plasticity(w1)
        self.worms.append(w1)

        # Warm up 15 steps so initial frame already has a natural sinusoidal S-curve!
        for _ in range(18):
            w1.step(0.04, self.env)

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

    def get_selected(self) -> Optional[WormSpecimen]:
        for w in self.worms:
            if w.worm_id == self.selected_id:
                return w
        return self.worms[0] if self.worms else None

    def spawn_worm(self, mode: str = "bio") -> WormSpecimen:
        idx = len(self.worms) + 1
        wid = f"worm-{idx}"
        label = f"Червь #{idx} (Сверхразум)" if mode == "supermind" else f"Червь #{idx} (302 Био)"
        ang = float(np.random.uniform(0.0, 2.0 * math.pi))
        r = float(np.random.uniform(4.0, 14.0))
        w = WormSpecimen(wid, label, mode, self.connectome, start_x=math.cos(ang) * r, start_z=math.sin(ang) * r, start_heading=ang + 1.2)
        for _ in range(15):
            w.step(0.04, self.env)
        self.worms.append(w)
        self.selected_id = wid
        return w

    def step_all(self, dt: float):
        if self.paused:
            return
        for w in self.worms:
            w.step(dt, self.env)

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
            w.add_event("Среда агара сброшена к стандартным условиям.")
            return {"ok": True, "trial": "reset", "note": "Среда сброшена."}

        return {"ok": False, "error": f"Unknown trial: {trial}"}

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
            "neuron_count": self.connectome.n_neurons,
            "muscle_count": self.connectome.n_muscles,
            "selected_id": self.selected_id,
            "selected": sel_dict,
            "worms": [w.to_state_dict(include_xray=(w.worm_id == self.selected_id)) for w in self.worms],
            "environment": self.env.to_dict(),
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
        }
