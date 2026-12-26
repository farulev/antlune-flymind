"""
Lazy-allocated 5,000,000-neuron sparse spiking STDP cortex (tier mega_5m).
FlyWire v783 (138,639) + 5,000,000 cortex neurons = 5,138,639 neurons.

Connectivity: each cortex neuron i sends K=6 synapses to targets (i + offset_k) mod N
(local recurrent, cross-layer feed-forward and feedback offsets). Weights are float16.
Propagation is event-driven: only neurons that actually spiked transmit, via np.add.at.
State arrays are allocated ONLY when a specimen is switched to mega_5m and freed with
gc.collect() when no specimen uses it.
"""
import gc
import time
import numpy as np

N_MEGA = 5_000_000
N_FLYWIRE = 138_639
MEGA_OFFSETS = (1, 7, 104_729, 1_850_000, 2_600_003, 4_250_000)
L1_END = 1_850_000
L2_END = 1_850_000 + 2_400_000  # 4,250,000 ; L3 motor = 750,000


class MegaSpikeCortex:
    def __init__(self, seed: int = 20265138):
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
        w = rng.uniform(0.30, 1.10, size=(self.k, self.n)).astype(np.float16)
        inh = rng.random((self.k, self.n)) < 0.20
        w[inh] *= np.float16(-1.15)
        del inh
        self.w = w
        self.tonic_idx = rng.choice(self.n, size=250_000, replace=False).astype(np.int64)
        self.exp_mbr = np.float32(np.exp(-0.5 / 20.0))
        self.exp_tau = np.float32(np.exp(-0.5 / 5.0))
        self.steps = 0
        self.last_spikes = 0
        self.spikes_total = 0
        self.layer_spikes = [0, 0, 0]
        self.stdp_updates = 0
        self.ltp = 0
        self.ltd = 0
        self.mean_exc_weight = 0.7
        self.last_step_ms = 0.0
        self.alloc_s = time.perf_counter() - t0
        self.alloc_bytes = int(sum(a.nbytes for a in (self.v, self.g, self.rfc, self.trace, self.w, self.tonic_idx)))
        gc.collect()

    def nbytes(self) -> int:
        return int(sum(a.nbytes for a in (self.v, self.g, self.rfc, self.trace, self.w, self.tonic_idx) if a is not None))

    def step(self, fw_spikes: int, drive: float = 1.0, integrity: float = 1.0, stdp_lr: float = 0.004) -> int:
        t0 = time.perf_counter()
        n = self.n
        # Sensory / FlyWire ascending drive into L1 plus background tonic drive
        n_fw_drive = min(60_000, 6_000 + int(fw_spikes) * 6)
        self.g[self.rng.integers(0, L1_END, size=n_fw_drive)] += np.float32(11.0 * drive * integrity)
        tonic_hit = self.tonic_idx[self.rng.random(len(self.tonic_idx)) < 0.10]
        if len(tonic_hit):
            self.g[tonic_hit] += np.float32(18.0 * drive)

        self.g *= self.exp_tau
        in_rfc = self.rfc > 0
        self.rfc[in_rfc] -= 1
        # Full update of all 5M neurons, then restore refractory ones (avoids boolean-copy temporaries)
        v_prev_ref = None
        if in_rfc.any():
            v_prev_ref = self.v[in_rfc]
        np.subtract(self.v, np.float32(-52.0), out=self.v)
        np.multiply(self.v, self.exp_mbr, out=self.v)
        np.add(self.v, np.float32(-52.0), out=self.v)
        self.v += self.g * np.float32(0.025)
        if v_prev_ref is not None:
            self.v[in_rfc] = v_prev_ref

        sp = np.flatnonzero(self.v >= -45.0).astype(np.int64)
        ns = int(len(sp))
        if ns:
            self.v[sp] = np.float32(-52.0)
            self.rfc[sp] = 4
        self.trace *= np.float32(0.88)
        if ns:
            self.trace[sp] += np.float32(1.0)
            gain = np.float32(0.9 * integrity)
            for k in range(self.k):
                tgt = sp + self.offsets[k]
                tgt -= n * (tgt >= n)
                np.add.at(self.g, tgt, self.w[k][sp].astype(np.float32) * gain)
            if self.steps % 4 == 0 and abs(stdp_lr) > 1e-5:
                for k in range(self.k):
                    tgt = sp + self.offsets[k]
                    tgt -= n * (tgt >= n)
                    wk = self.w[k][sp].astype(np.float32)
                    sign = np.where(wk >= 0.0, 1.0, -1.0).astype(np.float32)
                    dw = np.float32(stdp_lr) * (self.trace[tgt] - 0.05) * sign
                    neww = np.clip(wk + dw, -2.8, 2.8)
                    self.w[k][sp] = neww.astype(np.float16)
                    self.stdp_updates += ns
                    if stdp_lr > 0:
                        self.ltp += int(np.count_nonzero(dw > 0))
                    else:
                        self.ltd += int(np.count_nonzero(dw < 0))
            self.layer_spikes = [
                int(np.count_nonzero(sp < L1_END)),
                int(np.count_nonzero((sp >= L1_END) & (sp < L2_END))),
                int(np.count_nonzero(sp >= L2_END)),
            ]
            if self.steps % 25 == 0:
                samp = self.w[:, ::97]
                pos = samp[samp > 0]
                if pos.size:
                    self.mean_exc_weight = round(float(np.mean(pos)), 4)
        else:
            self.layer_spikes = [0, 0, 0]
        self.steps += 1
        self.last_spikes = ns
        self.spikes_total += ns
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0
        return ns

    def release(self):
        for name in ("v", "g", "rfc", "trace", "w", "tonic_idx"):
            setattr(self, name, None)
        gc.collect()
