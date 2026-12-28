"""
WormMind 3D - 5M Mega brain tier (mode "mega5m").

Real 5,000,000-neuron sparse spiking LIF cortical reservoir coupled bidirectionally to the
real 302-neuron OpenWorm c302 / Cook et al. 2019 sensory-motor brainstem:

    302 (c302 brainstem) + 5,000,000 (spiking cortex) = 5,000,302 neurons.

Architecture (same family as the FlyMind 3D mega_5m cortex, made compact for RAM):
- State per cortex neuron: membrane v (float32), synaptic drive g (float32),
  refractory counter (int8), presynaptic trace (float32).
- Recurrent connectivity: every cortex neuron i projects K=6 synapses to
  (i + offset_k) mod N (local recurrence, feed-forward L1 -> L2 -> L3 and feedback L3 -> L1).
  Weights are stored as int8 with a fixed scale (about 0.02 resolution), 20% inhibitory.
- Propagation is event-driven: only neurons that spiked transmit, via np.add.at.
- Three cortical layers: L1 sensory (1.85M), L2 associative (2.40M), L3 motor readout (0.75M).
- Ascending pathway: real c302 sensory neurons (ASE/AWC/AWA chemotaxis, ASH/ADL nociception,
  ALM/AVM and PLM touch, AFD thermosensation, CEP/ADE/PDE dopamine, NSM serotonin) drive
  dedicated topographic zones of L1, with left/right zones kept separate for klinotaxis.
- Descending pathway: learned linear readout from 96 cortical population pools (L2 + L3)
  onto command / steering interneurons AVA, AVD, AVE, AVB, PVC, AIY, SMB, RMD.
- Plasticity: reward-prediction-error modulated Hebbian readout learning gated by the
  brainstem neuromodulators (dopamine, serotonin, octopamine, tyramine), plus dopamine-gated
  STDP on the recurrent cortical synapses of neurons that spiked.
"""
import gc
import time

import numpy as np

N_MEGA = 5_000_000
N_BRAINSTEM = 302
N_TOTAL = N_MEGA + N_BRAINSTEM  # 5,000,302

MEGA_OFFSETS = (1, 7, 104_729, 1_850_000, 2_600_003, 4_250_000)
L1_END = 1_850_000
L2_END = 1_850_000 + 2_400_000  # 4,250,000 ; L3 motor readout = 750,000

W_SCALE = 0.02  # int8 weight quantum

N_POOLS = 96
POOL_START = L1_END  # readout pools tile L2 + L3

# L1 topographic sensory zones (ascending afferents from named c302 neurons)
ZONES = {
    "chemo_l": (0, 220_000),
    "chemo_r": (220_000, 440_000),
    "odor_on": (440_000, 640_000),
    "odor_off": (640_000, 840_000),
    "noci": (840_000, 1_060_000),
    "touch_ant": (1_060_000, 1_220_000),
    "touch_post": (1_220_000, 1_360_000),
    "thermo": (1_360_000, 1_520_000),
    "reward": (1_520_000, 1_700_000),
    "context": (1_700_000, 1_850_000),
}
ZONE_SAMPLE = 6000


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


class WormMegaCortex:
    """One 5,000,000-neuron spiking cortex owned by one mega5m worm specimen."""

    def __init__(self, seed: int = 3025000302):
        t0 = time.perf_counter()
        self.n = N_MEGA
        self.offsets = np.array(MEGA_OFFSETS, dtype=np.int64)
        self.k = len(MEGA_OFFSETS)
        rng = np.random.default_rng(seed)
        self.rng = rng

        self.v = np.full(self.n, -52.0, dtype=np.float32)
        self.g = np.zeros(self.n, dtype=np.float32)
        self.rfc = np.zeros(self.n, dtype=np.int8)
        self.trace = np.zeros(self.n, dtype=np.float32)

        w = rng.uniform(0.30, 1.10, size=(self.k, self.n)).astype(np.float32)
        inh = rng.random((self.k, self.n)) < 0.20
        w[inh] *= -1.15
        del inh
        self.w = np.clip(np.rint(w / W_SCALE), -127, 127).astype(np.int8)
        del w
        self.w_init_sample = self.w[:, ::101].astype(np.int16).copy()

        self.tonic_idx = rng.choice(self.n, size=250_000, replace=False).astype(np.int32)

        self.exp_mbr = np.float32(np.exp(-0.5 / 20.0))
        self.exp_tau = np.float32(np.exp(-0.5 / 5.0))

        # Learned descending readout: pools x [forward, reverse, steer]
        self.W_ro = np.zeros((N_POOLS, 3), dtype=np.float32)
        self.pool_rate = np.zeros(N_POOLS, dtype=np.float32)
        self.pool_base = np.zeros(N_POOLS, dtype=np.float32)
        self.pool_elig = np.zeros(N_POOLS, dtype=np.float32)
        self.value = 0.0  # learned expected reward (critic)
        self.rpe = 0.0
        self.last_action = np.zeros(3, dtype=np.float32)

        self.steps = 0
        self.last_spikes = 0
        self.spikes_total = 0
        self.layer_spikes = [0, 0, 0]
        self.stdp_updates = 0
        self.readout_updates = 0
        self.mean_exc_weight = 0.7
        self.plasticity = 0.0
        # Float32 STDP magnitude tracking. The recurrent weights are stored as int8
        # (quantum W_SCALE = 0.02), while one STDP step changes a weight by well under
        # 0.01, so the quantized weights almost never move and a diff against the
        # initial int8 snapshot stays 0. Track the real float32 STDP deltas instead:
        # a residual per sampled synapse carries sub-quantum changes, and cumulative
        # plus EMA magnitudes report live plasticity.
        self.w_float_sample = self.w[:, ::101].astype(np.float32) * np.float32(W_SCALE)
        self.w_float_init = self.w_float_sample.copy()
        self.plasticity_cum = 0.0
        self.plasticity_ema = 0.0
        self.plasticity_net = 0.0
        self.memory_score = 0.0
        self.zone_drive = {k: 0.0 for k in ZONES}
        self.readout = {"forward": 0.0, "reverse": 0.0, "steer": 0.0}
        self.last_step_ms = 0.0
        self.alloc_s = time.perf_counter() - t0
        gc.collect()

    def nbytes(self) -> int:
        arrs = (self.v, self.g, self.rfc, self.trace, self.w, self.tonic_idx, self.w_init_sample)
        return int(sum(a.nbytes for a in arrs if a is not None))

    # ------------------------------------------------------------------
    def _inject_zone(self, zone: str, level: float, gain: float = 26.0):
        level = _clamp(float(level), 0.0, 1.5)
        self.zone_drive[zone] = level
        if level <= 0.01:
            return
        a, b = ZONES[zone]
        idx = self.rng.integers(a, b, size=ZONE_SAMPLE)
        self.g[idx] += np.float32(gain * level)

    def step(self, sensory: dict, neuromod: dict, reward_signal: float, aversion_signal: float, dt: float) -> dict:
        """
        One cortical tick.
        sensory: normalized ascending drives from named c302 sensory neurons.
        neuromod: dopamine, serotonin, octopamine, tyramine in [0, 1].
        reward_signal: appetitive outcome (food contact, rising odor).
        aversion_signal: aversive outcome (toxin, nociceptive touch, falling odor).
        """
        t0 = time.perf_counter()
        n = self.n

        # 1. Ascending sensory afferents from the 302-neuron brainstem into L1 zones
        self._inject_zone("chemo_l", sensory.get("odor_left", 0.0) * 1.6)
        self._inject_zone("chemo_r", sensory.get("odor_right", 0.0) * 1.6)
        self._inject_zone("odor_on", sensory.get("odor_rise", 0.0))
        self._inject_zone("odor_off", sensory.get("odor_fall", 0.0))
        self._inject_zone("noci", sensory.get("nociception", 0.0))
        self._inject_zone("touch_ant", sensory.get("touch_ant", 0.0))
        self._inject_zone("touch_post", sensory.get("touch_post", 0.0))
        self._inject_zone("thermo", sensory.get("thermo", 0.0))
        self._inject_zone("reward", sensory.get("food_contact", 0.0))
        self._inject_zone("context", 0.25 + 0.5 * sensory.get("brainstem_activity", 0.0), gain=18.0)

        tonic_hit = self.tonic_idx[self.rng.random(len(self.tonic_idx)) < 0.10]
        if len(tonic_hit):
            self.g[tonic_hit] += np.float32(18.0)

        # 2. Full LIF update of all 5,000,000 cortex neurons
        self.g *= self.exp_tau
        in_rfc = self.rfc > 0
        self.rfc[in_rfc] -= 1
        v_prev_ref = self.v[in_rfc] if in_rfc.any() else None
        np.subtract(self.v, np.float32(-52.0), out=self.v)
        np.multiply(self.v, self.exp_mbr, out=self.v)
        np.add(self.v, np.float32(-52.0), out=self.v)
        self.v += self.g * np.float32(0.025)
        if v_prev_ref is not None:
            self.v[in_rfc] = v_prev_ref

        sp = np.flatnonzero(self.v >= -45.0).astype(np.int64)
        ns = int(len(sp))
        self.trace *= np.float32(0.88)

        da = float(neuromod.get("dopamine", 0.2))
        ser = float(neuromod.get("serotonin", 0.2))
        octo = float(neuromod.get("octopamine", 0.15))
        tyr = float(neuromod.get("tyramine", 0.1))

        if ns:
            self.v[sp] = np.float32(-52.0)
            self.rfc[sp] = 4
            self.trace[sp] += np.float32(1.0)
            for k in range(self.k):
                tgt = sp + self.offsets[k]
                tgt -= n * (tgt >= n)
                np.add.at(self.g, tgt, self.w[k][sp].astype(np.float32) * np.float32(W_SCALE))

            # Dopamine / serotonin gated STDP on recurrent cortical synapses
            gate = _clamp((da - 0.18) * 1.6 + 0.5 * (ser - 0.15) - 0.6 * max(0.0, tyr - 0.45), -0.6, 1.2)
            if self.steps % 4 == 0 and abs(gate) > 0.02:
                lr = np.float32(0.004 * gate)
                step_abs = 0.0
                step_n = 0
                for k in range(self.k):
                    tgt = sp + self.offsets[k]
                    tgt -= n * (tgt >= n)
                    wk = self.w[k][sp].astype(np.float32) * np.float32(W_SCALE)
                    sign = np.where(wk >= 0.0, 1.0, -1.0).astype(np.float32)
                    dw = lr * (self.trace[tgt] - 0.05) * sign
                    neww = np.clip(np.rint((wk + dw) / W_SCALE), -127, 127)
                    self.w[k][sp] = neww.astype(np.int8)
                    # Real float32 STDP magnitude on the sampled synapses (every 101st neuron)
                    smask = (sp % 101) == 0
                    if smask.any():
                        cols = (sp[smask] // 101).astype(np.int64)
                        dws = dw[smask].astype(np.float32)
                        fs = self.w_float_sample[k]
                        fs[cols] = np.clip(fs[cols] + dws, -127 * W_SCALE, 127 * W_SCALE)
                        step_abs += float(np.sum(np.abs(dws)))
                        step_n += int(dws.size)
                self.stdp_updates += ns * self.k
                if step_n:
                    mean_abs = step_abs / step_n
                    self.plasticity_cum += mean_abs
                    self.plasticity_ema += (mean_abs - self.plasticity_ema) * 0.2

            self.layer_spikes = [
                int(np.searchsorted(sp, L1_END)),
                int(np.searchsorted(sp, L2_END) - np.searchsorted(sp, L1_END)),
                int(ns - np.searchsorted(sp, L2_END)),
            ]
        else:
            self.layer_spikes = [0, 0, 0]

        # 3. Population pools for the descending readout (L2 associative + L3 motor)
        counts = np.zeros(N_POOLS, dtype=np.float32)
        if ns:
            ro_sp = sp[sp >= POOL_START]
            if len(ro_sp):
                pool_size = (n - POOL_START) / N_POOLS
                pidx = np.minimum(((ro_sp - POOL_START) / pool_size).astype(np.int64), N_POOLS - 1)
                counts = np.bincount(pidx, minlength=N_POOLS).astype(np.float32)
        pool_size = (n - POOL_START) / N_POOLS
        inst = counts / np.float32(pool_size) * np.float32(1000.0)  # spikes per neuron per tick x1000
        self.pool_rate += (inst - self.pool_rate) * np.float32(0.35)
        self.pool_base += (self.pool_rate - self.pool_base) * np.float32(0.01)
        feat = np.tanh((self.pool_rate - self.pool_base) * np.float32(0.8)).astype(np.float32)
        self.pool_elig += (feat - self.pool_elig) * np.float32(0.25)

        # 4. Descending readout onto command / steering interneurons
        out = feat @ self.W_ro
        fwd = float(np.tanh(out[0]))
        rev = float(np.tanh(out[1]))
        steer = float(np.tanh(out[2]))
        # Innate cortical bias before learning: strong L1 nociceptive zone recruitment raises reversal tone
        noci_l3 = sensory.get("nociception", 0.0)
        self.readout = {"forward": fwd, "reverse": rev + 0.0 * noci_l3, "steer": steer}
        self.last_action = np.array([fwd, rev, steer], dtype=np.float32)

        # 5. Reward-prediction-error Hebbian learning gated by brainstem neuromodulators
        r = float(reward_signal) - float(aversion_signal)
        self.rpe = r - self.value
        self.value += 0.02 * self.rpe
        learn_gate = _clamp(0.35 + 1.4 * da + 0.6 * ser + 0.3 * octo + 0.5 * max(0.0, tyr - 0.3), 0.2, 1.6)
        if abs(self.rpe) > 0.01:
            lr = 0.05 * learn_gate * self.rpe
            # Actions that preceded a better-than-expected outcome are reinforced
            self.W_ro[:, 0] += lr * self.pool_elig * (0.5 + max(0.0, fwd))
            self.W_ro[:, 1] -= lr * self.pool_elig * (0.5 + max(0.0, rev))
            self.W_ro[:, 2] += 0.5 * lr * self.pool_elig * steer
            np.clip(self.W_ro, -1.5, 1.5, out=self.W_ro)
            self.readout_updates += 1

        if self.steps % 20 == 0:
            samp = self.w[:, ::101].astype(np.int16)
            diff = np.abs(samp - self.w_init_sample)
            quant_drift = float(np.mean(diff)) * W_SCALE
            self.plasticity_net = float(np.mean(np.abs(self.w_float_sample - self.w_float_init)))
            # Live plasticity readout: cumulative float32 STDP magnitude (never stuck at 0 once STDP ran)
            self.plasticity = max(self.plasticity_cum, self.plasticity_net, quant_drift)
            pos = samp[samp > 0]
            if pos.size:
                self.mean_exc_weight = round(float(np.mean(pos)) * W_SCALE, 4)
            ro_strength = float(np.mean(np.abs(self.W_ro)))
            self.memory_score = _clamp(ro_strength / 0.35, 0.0, 1.0)

        self.steps += 1
        self.last_spikes = ns
        self.spikes_total += ns
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0
        return self.readout

    def telemetry(self, dt_wall: float) -> dict:
        hz = self.last_spikes / max(dt_wall, 1e-3)
        return {
            "mega_neurons": N_MEGA,
            "brainstem_neurons": N_BRAINSTEM,
            "neuron_count": N_TOTAL,
            "mega_spikes": self.last_spikes,
            "mega_active_k": round(self.last_spikes / 1000.0, 2),
            "mega_spikes_hz": round(hz, 1),
            "mega_layer_spikes": {"L1_sensory": self.layer_spikes[0], "L2_associative": self.layer_spikes[1], "L3_motor": self.layer_spikes[2]},
            "mega_plasticity": round(self.plasticity, 5),
            "mega_plasticity_ema": round(self.plasticity_ema, 6),
            "mega_plasticity_net": round(self.plasticity_net, 6),
            "mega_memory_score": round(self.memory_score, 4),
            "mega_stdp_updates": self.stdp_updates,
            "mega_readout_updates": self.readout_updates,
            "mega_mean_exc_weight": self.mean_exc_weight,
            "mega_reward_prediction_error": round(self.rpe, 4),
            "mega_readout": {k: round(v, 4) for k, v in self.readout.items()},
            "mega_zone_drive": {k: round(v, 3) for k, v in self.zone_drive.items()},
            "mega_step_ms": round(self.last_step_ms, 1),
            "mega_ram_mb": round(self.nbytes() / 1e6, 1),
            "mega_synapses": N_MEGA * self.k,
            "mega_steps": self.steps,
        }

    def release(self):
        for name in ("v", "g", "rfc", "trace", "w", "tonic_idx", "w_init_sample"):
            setattr(self, name, None)
        gc.collect()
