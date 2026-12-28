import math
"""
Antlune FlyMind 1M+ Spiking Brain Engine
- Biology Mode: Pure FlyWire v783 whole-brain Drosophila connectome
  (138,639 neurons, 15,091,983 directed connections, 54,492,922 synapses)
- Sentient Mode: FlyWire v783 + Expanded 865,000-neuron 3-layer STDP Association Cortex
  = 1,003,639 TOTAL simulated spiking neurons & 64,492,922 synapses!
Supports cellular synaptic_integrity aging, PK/PD pharmacology modulation,
flatline on organism death, and executable bidirectional AI cortical current injection.
"""
import math
import os
import time
from collections import deque
import numpy as np
from scipy import sparse

from flymind_mega import MegaSpikeCortex, N_MEGA


class FlyMindBrain:
    N_L1_SENSORY = 320_000
    N_L2_ASSOC = 420_000
    N_L3_MOTOR = 125_000
    N_CORTEX = N_L1_SENSORY + N_L2_ASSOC + N_L3_MOTOR  # 865,000
    N_CORTEX_SYNAPSES = 10_000_000

    def __init__(self, npz_path: str, brain_map_path: str = ""):
        t0 = time.time()
        self.npz_path = npz_path
        z = np.load(npz_path, allow_pickle=False)

        shape = tuple(int(x) for x in z["shape"])
        self.n_flywire = shape[0]
        self.W_data = z["data"].astype(np.float32)
        self.W_indices = z["indices"].astype(np.int32)
        self.W_indptr = z["indptr"].astype(np.int32)
        self.W_csc = sparse.csc_matrix(
            (self.W_data, self.W_indices, self.W_indptr),
            shape=shape,
            dtype=np.float32,
        )
        self.root_ids = z["root_ids"]
        self.n_fw_connections = int(len(self.W_data))
        self.total_fw_synapses = int(z["total_synapses"][0])

        self.circuits = {}
        for k in z.files:
            if k not in (
                "data", "indices", "indptr", "shape", "root_ids",
                "total_synapses", "n_excitatory", "n_inhibitory",
            ):
                self.circuits[k] = z[k].astype(np.int32)

        self.n_cortex = self.N_CORTEX
        self.n_total_neurons = self.n_flywire + self.n_cortex
        self.total_synapses = self.total_fw_synapses + self.N_CORTEX_SYNAPSES

        # Biophysical LIF parameters (Shiu et al. Nature 2024)
        self.v_0 = -52.0
        self.v_rst = -52.0
        self.v_th = -45.0
        self.t_mbr = 20.0
        self.tau = 5.0
        self.dt = 0.5
        self.exp_mbr = math.exp(-self.dt / self.t_mbr)
        self.exp_tau = math.exp(-self.dt / self.tau)
        self.rfc_steps = 4
        self.dly_steps = 4

        self.v_fw = np.full(self.n_flywire, self.v_0, dtype=np.float32)
        self.g_fw = np.zeros(self.n_flywire, dtype=np.float32)
        self.rfc_fw = np.zeros(self.n_flywire, dtype=np.int16)
        self.delay_ring = deque(
            [np.empty(0, dtype=np.int32) for _ in range(self.dly_steps)],
            maxlen=self.dly_steps,
        )

        self.rng = np.random.default_rng(20260783)
        self.v_ctx = np.full(self.n_cortex, self.v_0, dtype=np.float32)
        self.g_ctx = np.zeros(self.n_cortex, dtype=np.float32)
        self.rfc_ctx = np.zeros(self.n_cortex, dtype=np.int16)
        self.trace_ctx = np.zeros(self.n_cortex, dtype=np.float32)

        t_ctx = time.time()
        self._build_sparse_cortex()
        self.cortex_build_s = time.time() - t_ctx

        motor_excl = set()
        for mk in ("dn_forward", "dn_left", "dn_right", "mn9_proboscis", "groom_dn", "region_descending", "region_motor"):
            if mk in self.circuits:
                motor_excl.update(int(x) for x in self.circuits[mk])
        cand_tonic = np.array([i for i in range(self.n_flywire) if i not in motor_excl], dtype=np.int32)
        self.fw_tonic_idx = self.rng.choice(cand_tonic, size=min(2600, len(cand_tonic)), replace=False).astype(np.int32)
        self.synaptic_transmission = True
        self.ctx_tonic_idx = self.rng.choice(self.n_cortex, size=9000, replace=False).astype(np.int32)

        self.fw_to_3d = np.full(self.n_flywire, -1, dtype=np.int32)
        self.n_fw_3d_points = 0
        if brain_map_path and os.path.exists(brain_map_path):
            bm = np.load(brain_map_path)
            fw_idx = bm["fw_idx"].astype(np.int32)
            self.fw_to_3d[fw_idx] = np.arange(len(fw_idx), dtype=np.int32)
            self.n_fw_3d_points = int(len(fw_idx))

        self.readout_groups = [
            "sugar_grn", "water_grn", "olfactory_left", "olfactory_right",
            "visual_proj_left", "visual_proj_right", "mechano_all",
            "region_sensory", "region_optic", "region_mushroom_body",
            "region_central_complex", "region_descending", "region_motor",
            "region_endocrine", "nt_dopamine", "nt_serotonin", "nt_octopamine",
            "dn_left", "dn_right", "dn_forward", "mn9_proboscis", "groom_dn",
        ]
        self.region_rates_hz = {k: 0.0 for k in self.readout_groups}
        self.cortex_rates_hz = {"l1_sensory": 0.0, "l2_associative": 0.0, "l3_motor": 0.0}
        self.cortex_intent_scores = {
            "fly_to_food": 0.0, "fly_to_light": 0.0, "explore": 0.0,
            "hover_near_user": 0.0, "rest": 0.0, "groom": 0.0,
        }

        self.stdp_updates_total = 0
        self.stdp_ltp_events = 0
        self.stdp_ltd_events = 0
        self.mean_ctx_weight = float(np.mean(self.ctx_w_data[self.ctx_w_data > 0]))
        self.learned_associations = 0.0

        self.active_3d_fw_points = []
        self.active_3d_ctx_points = []
        self.last_biology_only = False
        self.last_tier = "sentient_1m"
        self.mega = None
        self.mega_alloc_count = 0
        self.mega_free_count = 0
        self.mega_spikes_batch = 0
        self.mega_step_ms = 0.0
        self.last_alive = True

        self.lab_stim = {}
        self.lab_ablate = set()
        self.step_count = 0
        self.sim_time_ms = 0.0
        self.last_step_ms = 0.0
        self.total_fw_spikes_batch = 0
        self.total_ctx_spikes_batch = 0
        self.load_time_s = time.time() - t0

    def _build_sparse_cortex(self):
        N = self.n_cortex
        L1 = self.N_L1_SENSORY
        L2_end = L1 + self.N_L2_ASSOC
        deg = self.N_CORTEX_SYNAPSES // N
        rem = self.N_CORTEX_SYNAPSES - deg * N
        counts = np.full(N, deg, dtype=np.int32)
        counts[L1:L1 + rem] += 1

        indptr = np.empty(N + 1, dtype=np.int32)
        indptr[0] = 0
        np.cumsum(counts, out=indptr[1:])
        nnz = int(indptr[-1])
        indices = np.empty(nnz, dtype=np.int32)

        e1 = int(indptr[L1])
        m1_ff = int(e1 * 0.70)
        indices[:m1_ff] = self.rng.integers(L1, L2_end, size=m1_ff, dtype=np.int32)
        indices[m1_ff:e1] = self.rng.integers(0, L1, size=e1 - m1_ff, dtype=np.int32)

        e2 = int(indptr[L2_end])
        n2 = e2 - e1
        m2_rec = int(n2 * 0.60)
        m2_ff = int(n2 * 0.25)
        indices[e1:e1 + m2_rec] = self.rng.integers(L1, L2_end, size=m2_rec, dtype=np.int32)
        indices[e1 + m2_rec:e1 + m2_rec + m2_ff] = self.rng.integers(L2_end, N, size=m2_ff, dtype=np.int32)
        indices[e1 + m2_rec + m2_ff:e2] = self.rng.integers(0, L1, size=n2 - m2_rec - m2_ff, dtype=np.int32)

        n3 = nnz - e2
        m3_loc = int(n3 * 0.60)
        indices[e2:e2 + m3_loc] = self.rng.integers(L2_end, N, size=m3_loc, dtype=np.int32)
        indices[e2 + m3_loc:nnz] = self.rng.integers(L1, L2_end, size=n3 - m3_loc, dtype=np.int32)

        w = self.rng.uniform(0.35, 1.15, size=nnz).astype(np.float32)
        w[self.rng.random(nnz) < 0.20] *= -1.15

        self.ctx_indptr = indptr
        self.ctx_indices = indices
        self.ctx_w_data = w
        self.ctx_csc = sparse.csc_matrix((self.ctx_w_data, self.ctx_indices, self.ctx_indptr), shape=(N, N), dtype=np.float32)
        self.n_ctx_synapses = nnz

    def _inject_fw_poisson(self, indices: np.ndarray, rate_hz: float, drive_mv: float = 16.0):
        if len(indices) == 0 or rate_hz <= 0.0:
            return
        p = min(0.95, rate_hz * (self.dt / 1000.0))
        mask = self.rng.random(len(indices)) < p
        if np.any(mask):
            self.g_fw[indices[mask]] += drive_mv

    def _ablated_indices(self):
        keys = {
            "smell": ("olfactory_orn", "olfactory_left", "olfactory_right", "region_sensory"),
            "vision": ("visual_proj_left", "visual_proj_right", "region_optic"),
            "gng": ("mn9_proboscis", "gustatory_all", "sugar_grn"),
            "flight": ("region_descending",),
            "dn_forward": ("dn_forward",),
        }
        parts = []
        for a in self.lab_ablate:
            for k in keys.get(a, ()):
                if k in self.circuits:
                    parts.append(self.circuits[k])
        if not parts:
            return np.empty(0, dtype=np.int32)
        return np.unique(np.concatenate(parts)).astype(np.int32)

    def ensure_mega(self) -> bool:
        """Allocate the 5M cortex lazily. Returns True if newly allocated."""
        if self.mega is None:
            self.mega = MegaSpikeCortex()
            self.mega_alloc_count += 1
            return True
        return False

    def release_mega(self) -> bool:
        """Free the 5M cortex arrays when no specimen uses mega_5m."""
        if self.mega is not None:
            self.mega.release()
            self.mega = None
            self.mega_free_count += 1
            import gc
            gc.collect()
            return True
        return False

    def mega_info(self) -> dict:
        m = self.mega
        return {
            "allocated": m is not None,
            "alloc_count": self.mega_alloc_count,
            "free_count": self.mega_free_count,
            "cortex_neurons": N_MEGA,
            "synapses": (N_MEGA * m.k) if m is not None else 0,
            "bytes": m.nbytes() if m is not None else 0,
            "spikes_last_step": m.last_spikes if m is not None else 0,
            "spikes_batch": self.mega_spikes_batch,
            "spikes_total": m.spikes_total if m is not None else 0,
            "layer_spikes": list(m.layer_spikes) if m is not None else [0, 0, 0],
            "steps": m.steps if m is not None else 0,
            "mega_step_ms": round(self.mega_step_ms, 2),
            "stdp_updates": m.stdp_updates if m is not None else 0,
        }

    def create_fly_state(self, seed: int = 0) -> dict:
        rng = np.random.default_rng(20260783 + int(seed) * 997)
        # Per-fly expanded 3-layer spiking STDP association cortex (L1=640, L2=960, L3=448 -> 2048 neurons)
        n_c = 2048
        deg = 12
        indptr = np.arange(0, (n_c + 1) * deg, deg, dtype=np.int32)
        indices = np.empty(n_c * deg, dtype=np.int32)
        l1_end, l2_end = 640, 1600
        # L1 -> L2 feedforward, L2 recurrent + L2 -> L3, L3 local + feedback
        indices[:l1_end * deg] = rng.integers(l1_end, l2_end, size=l1_end * deg, dtype=np.int32)
        n2_edges = (l2_end - l1_end) * deg
        m2_rec = int(n2_edges * 0.65)
        indices[l1_end * deg:l1_end * deg + m2_rec] = rng.integers(l1_end, l2_end, size=m2_rec, dtype=np.int32)
        indices[l1_end * deg + m2_rec:l2_end * deg] = rng.integers(l2_end, n_c, size=n2_edges - m2_rec, dtype=np.int32)
        n3_edges = (n_c - l2_end) * deg
        indices[l2_end * deg:] = rng.integers(l1_end, n_c, size=n3_edges, dtype=np.int32)
        w = rng.uniform(0.40, 1.15, size=n_c * deg).astype(np.float32)
        w[rng.random(n_c * deg) < 0.20] *= -1.15
        ctx_csc = sparse.csc_matrix((w, indices, indptr), shape=(n_c, n_c), dtype=np.float32)
        return {
            "v_fw": np.full(self.n_flywire, self.v_0, dtype=np.float32),
            "g_fw": np.zeros(self.n_flywire, dtype=np.float32),
            "rfc_fw": np.zeros(self.n_flywire, dtype=np.int16),
            "delay_ring": deque([np.empty(0, dtype=np.int32) for _ in range(self.dly_steps)], maxlen=self.dly_steps),
            "rng": rng,
            "v_ctx": np.full(n_c, self.v_0, dtype=np.float32),
            "g_ctx": np.zeros(n_c, dtype=np.float32),
            "rfc_ctx": np.zeros(n_c, dtype=np.int16),
            "trace_ctx": np.zeros(n_c, dtype=np.float32),
            "ctx_csc": ctx_csc,
            "ctx_w": w,
            "ctx_indptr": indptr,
            "ctx_indices": indices,
            "ctx_n": n_c,
            "ctx_l1": l1_end,
            "ctx_l2": l2_end,
            "rates_hz": {k: 0.0 for k in ("dn_forward", "dn_left", "dn_right", "mn9_proboscis", "groom_dn", "region_descending", "region_motor", "sugar_grn", "olfactory_left", "olfactory_right", "visual_proj_left", "visual_proj_right", "region_mushroom_body", "region_central_complex", "nt_octopamine", "nt_dopamine", "nt_serotonin")},
            "fw_spikes": 0,
            "ctx_spikes": 0,
        }

    def step_fly_connectome(
        self,
        st: dict,
        sensory: dict,
        hormones: dict,
        n_steps: int = 4,
        synaptic_integrity: float = 1.0,
        brain_tier: str = "sentient_1m",
        pharma_effects: dict | None = None,
    ) -> dict:
        """Run one batch of the REAL 138,639-neuron FlyWire v783 LIF connectome (+ per-fly expanded STDP cortex
        for sentient/expanded tiers) for any colony fly sharing self.W_csc.
        Sensory and cortical inputs inject ONLY into sensory/association/neuromodulator neurons;
        ALL descending and motor spikes arise purely from synaptic propagation."""
        v_fw = st["v_fw"]
        g_fw = st["g_fw"]
        rfc_fw = st["rfc_fw"]
        delay_ring = st["delay_ring"]
        rng = st["rng"]
        pe = pharma_effects or {}
        exc_mod = float(pe.get("excitation", 0.0))
        sed_mod = float(pe.get("sedation", 0.0))
        da_mod = float(pe.get("dopamine", 0.0))

        oa = float(hormones.get("octopamine", 0.35))
        da = max(0.0, min(1.5, float(hormones.get("dopamine", 0.45)) + da_mod))
        ser = float(hormones.get("serotonin", 0.35))
        hunger = float(hormones.get("akh_hunger", 0.35))
        sleep_p = float(hormones.get("sleep_pressure", 0.1))

        integrity = max(0.15, min(1.0, float(synaptic_integrity)))
        syn_gain = (
            max(0.08, (0.85 + 0.55 * oa + 0.65 * exc_mod) * (1.0 - 0.35 * sleep_p) * (1.0 - 0.72 * min(1.0, sed_mod)) * integrity)
            if (getattr(self, "synaptic_transmission", True) and integrity > 0.0)
            else 0.0
        )
        sensory_gain = max(0.1, (0.75 + 0.75 * oa + 0.45 * hunger + 0.45 * exc_mod) * (1.0 - 0.65 * min(1.0, sed_mod)) * integrity)
        use_cortex = (brain_tier != "bio_138k") and ("v_ctx" in st)

        sugar_hz = float(sensory.get("sugar_hz", 0.0)) * (1.0 + 0.6 * hunger)
        water_hz = float(sensory.get("water_hz", 0.0))
        odor_l_hz = float(sensory.get("odor_left_hz", 0.0)) * sensory_gain
        odor_r_hz = float(sensory.get("odor_right_hz", 0.0)) * sensory_gain
        vis_l_hz = float(sensory.get("visual_left_hz", 0.0)) * sensory_gain
        vis_r_hz = float(sensory.get("visual_right_hz", 0.0)) * sensory_gain
        mechano_hz = float(sensory.get("mechano_hz", 0.0)) * sensory_gain
        pheromone_hz = float(sensory.get("pheromone_hz", 0.0)) * sensory_gain

        def inj(idx, rate_hz, drive_mv):
            if idx is None or len(idx) == 0 or rate_hz <= 0.5:
                return
            p = min(0.95, rate_hz * (self.dt / 1000.0))
            mask = rng.random(len(idx)) < p
            if np.any(mask):
                g_fw[idx[mask]] += drive_mv

        fw_spike_counts = np.zeros(self.n_flywire, dtype=np.int16)
        fw_spikes_total = 0
        ctx_spikes_total = 0
        l3_bins = np.zeros(6, dtype=np.int32)
        sil = self._ablated_indices() if self.lab_ablate else np.empty(0, dtype=np.int32)
        tonic_rate = max(1.0, (6.8 + 11.5 * oa + 18.0 * max(0.0, exc_mod)) * max(0.15, 1.0 - 0.75 * sleep_p) * (1.0 - 0.8 * min(1.0, sed_mod)))
        stdp_lr = 0.015 * (da - 0.34) * integrity

        for step_i in range(n_steps):
            # Sensory-only Poisson drive (ZERO direct injection into descending/motor neurons!)
            inj(self.circuits.get("sugar_grn"), sugar_hz, 24.0)
            inj(self.circuits.get("water_grn"), water_hz, 20.0)
            inj(self.circuits.get("olfactory_left"), odor_l_hz, 16.0)
            inj(self.circuits.get("olfactory_right"), odor_r_hz, 16.0)
            inj(self.circuits.get("olfactory_orn"), pheromone_hz, 17.0)
            inj(self.circuits.get("visual_proj_left"), vis_l_hz, 12.0)
            inj(self.circuits.get("visual_proj_right"), vis_r_hz, 12.0)
            inj(self.circuits.get("mechano_all"), mechano_hz, 14.0)
            inj(self.fw_tonic_idx, tonic_rate, 14.0)
            if da > 0.2:
                inj(self.circuits.get("nt_dopamine"), 10.0 * da, 14.0)
            if oa > 0.2:
                inj(self.circuits.get("nt_octopamine"), 16.0 * oa, 15.0)
            if ser > 0.2:
                inj(self.circuits.get("nt_serotonin"), 12.0 * ser, 13.0)

            delayed = delay_ring[0]
            if len(delayed) > 0 and len(sil) > 0:
                delayed = delayed[~np.isin(delayed, sil)]
            if len(delayed) > 0 and syn_gain > 0.0:
                sub = self.W_csc[:, delayed]
                delta_g = np.asarray(sub.sum(axis=1)).ravel()
                g_fw += delta_g * syn_gain

            g_fw *= self.exp_tau
            if sed_mod > 0.15:
                g_fw -= 0.45 * sed_mod
            in_rfc = rfc_fw > 0
            rfc_fw[in_rfc] -= 1
            active = ~in_rfc
            v_fw[active] = self.v_0 + (v_fw[active] - self.v_0) * self.exp_mbr + g_fw[active] * (self.dt / self.t_mbr)

            fw_spiked = np.where(v_fw >= self.v_th)[0].astype(np.int32)
            if len(fw_spiked) > 0 and len(sil) > 0:
                fw_spiked = fw_spiked[~np.isin(fw_spiked, sil)]
                v_fw[sil] = self.v_0
                g_fw[sil] = 0.0
            if len(fw_spiked) > 0:
                v_fw[fw_spiked] = self.v_rst
                rfc_fw[fw_spiked] = self.rfc_steps
                fw_spike_counts[fw_spiked] += 1
                fw_spikes_total += len(fw_spiked)
            delay_ring.append(fw_spiked)

            # Per-fly Expanded STDP Association Cortex (sentient_1m / mega_5m / hybrid_llm)
            if use_cortex:
                v_c = st["v_ctx"]
                g_c = st["g_ctx"]
                rfc_c = st["rfc_ctx"]
                tr_c = st["trace_ctx"]
                l1_e = st["ctx_l1"]
                l2_e = st["ctx_l2"]
                n_c = st["ctx_n"]
                n_drive = min(l1_e, 18 + int(len(fw_spiked) * 0.06))
                if n_drive > 0:
                    g_c[rng.integers(0, l1_e, size=n_drive)] += (11.0 + 7.5 * oa + 4.0 * da) * integrity
                g_c *= self.exp_tau
                tr_c *= 0.88
                in_rc = rfc_c > 0
                rfc_c[in_rc] -= 1
                ac = ~in_rc
                v_c[ac] = self.v_0 + (v_c[ac] - self.v_0) * self.exp_mbr + g_c[ac] * (self.dt / self.t_mbr)
                c_sp = np.where(v_c >= self.v_th)[0].astype(np.int32)
                if len(c_sp) > 0:
                    v_c[c_sp] = self.v_rst
                    rfc_c[c_sp] = self.rfc_steps
                    tr_c[c_sp] += 1.0
                    ctx_spikes_total += len(c_sp)
                    sub_c = st["ctx_csc"][:, c_sp]
                    g_c += np.asarray(sub_c.sum(axis=1)).ravel() * (0.9 + 0.35 * oa) * integrity
                    l2_sp = c_sp[(c_sp >= l1_e) & (c_sp < l2_e)]
                    if len(l2_sp) > 0 and abs(stdp_lr) > 1e-4:
                        ip = st["ctx_indptr"]
                        ix = st["ctx_indices"]
                        wd = st["ctx_w"]
                        for pre in l2_sp[:32]:
                            s0, s1 = ip[pre], ip[pre + 1]
                            if s1 > s0:
                                dw = stdp_lr * (tr_c[ix[s0:s1]] - 0.05)
                                wsl = wd[s0:s1]
                                exc = wsl > 0.0
                                if np.any(exc):
                                    wsl[exc] = np.clip(wsl[exc] + dw[exc], 0.15, 2.8)
                    l3_sp = c_sp[c_sp >= l2_e]
                    if len(l3_sp) > 0:
                        bsz = max(1, (n_c - l2_e) // 6)
                        bins = np.clip((l3_sp - l2_e) // bsz, 0, 5)
                        for b in range(6):
                            l3_bins[b] += int(np.sum(bins == b))
                # Upstream-only feedback from expanded cortex L3 into association/neuromodulator circuits (NEVER direct DN/motor)
                if step_i == n_steps - 1 and int(l3_bins.sum()) > 0 and syn_gain > 0.0:
                    top_b = int(np.argmax(l3_bins))
                    if top_b == 0:
                        inj(self.circuits.get("region_mushroom_body"), 14.0, 9.0 * syn_gain)
                        inj(self.circuits.get("nt_octopamine"), 10.0, 8.0 * syn_gain)
                    elif top_b in (1, 2):
                        inj(self.circuits.get("region_central_complex"), 14.0, 9.0 * syn_gain)
                    elif top_b == 3:
                        inj(self.circuits.get("nt_dopamine"), 10.0, 8.0 * syn_gain)
                    elif top_b == 4:
                        inj(self.circuits.get("nt_serotonin"), 12.0, 8.0 * syn_gain)
                    elif top_b == 5:
                        inj(self.circuits.get("mechano_all"), 14.0, 9.0 * syn_gain)

        bio_s = (n_steps * self.dt) / 1000.0
        rates = st["rates_hz"]
        for gname in list(rates.keys()):
            idx = self.circuits.get(gname)
            if idx is None or len(idx) == 0:
                rates[gname] = 0.0
                continue
            hz = float(fw_spike_counts[idx].sum()) / (len(idx) * bio_s)
            alpha_lp = min(0.24, 1.0 - math.exp(-bio_s / 0.040))
            rates[gname] = round((1.0 - alpha_lp) * rates[gname] + alpha_lp * hz, 2)
        st["fw_spikes"] = int(fw_spikes_total)
        st["ctx_spikes"] = int(ctx_spikes_total)
        return dict(rates)

    def flatline(self):
        """Brain death: zero out all neural activity & 3D flashes."""
        self.last_alive = False
        self.v_fw.fill(self.v_0)
        self.g_fw.fill(0.0)
        self.v_ctx.fill(self.v_0)
        self.g_ctx.fill(0.0)
        for k in self.region_rates_hz:
            self.region_rates_hz[k] = 0.0
        for k in self.cortex_rates_hz:
            self.cortex_rates_hz[k] = 0.0
        self.total_fw_spikes_batch = 0
        self.total_ctx_spikes_batch = 0
        self.active_3d_fw_points = []
        self.active_3d_ctx_points = []
        self.last_step_ms = 0.0

    def step_batch(
        self,
        n_steps: int,
        sensory: dict,
        hormones: dict,
        ai_modulation: dict | None = None,
        biology_only: bool = False,
        synaptic_integrity: float = 1.0,
        pharma_effects: dict | None = None,
        brain_tier: str | None = None,
    ) -> dict:
        t0 = time.perf_counter()
        if brain_tier is None:
            brain_tier = "bio_138k" if biology_only else "sentient_1m"
        self.last_tier = brain_tier
        biology_only = brain_tier in ("bio_138k", "mega_5m")
        self.last_biology_only = brain_tier == "bio_138k"
        mega_on = brain_tier == "mega_5m" and self.mega is not None
        mega_spikes_batch = 0
        mega_ms = 0.0
        self.last_alive = True

        pe = pharma_effects or {}
        exc_mod = float(pe.get("excitation", 0.0))
        sed_mod = float(pe.get("sedation", 0.0))
        da_mod = float(pe.get("dopamine", 0.0))

        oa = float(hormones.get("octopamine", 0.5))
        da = max(0.0, min(1.5, float(hormones.get("dopamine", 0.35)) + da_mod))
        ser = float(hormones.get("serotonin", 0.35))
        hunger = float(hormones.get("akh_hunger", 0.3))
        sleep_p = float(hormones.get("sleep_pressure", 0.1))

        # Synaptic integrity from cellular aging + pharmacological excitation/sedation
        integrity = max(0.15, min(1.0, float(synaptic_integrity)))
        syn_gain = (max(0.08, (0.85 + 0.55 * oa + 0.65 * exc_mod) * (1.0 - 0.35 * sleep_p) * (1.0 - 0.72 * min(1.0, sed_mod)) * integrity) if (getattr(self, "synaptic_transmission", True) and integrity > 0.0) else 0.0)
        sensory_gain = max(0.1, (0.75 + 0.75 * oa + 0.45 * hunger + 0.45 * exc_mod) * (1.0 - 0.65 * min(1.0, sed_mod)) * integrity)

        sugar_hz = float(sensory.get("sugar_hz", 0.0)) * (1.0 + 0.6 * hunger)
        water_hz = float(sensory.get("water_hz", 0.0))
        odor_l_hz = float(sensory.get("odor_left_hz", 0.0)) * sensory_gain
        odor_r_hz = float(sensory.get("odor_right_hz", 0.0)) * sensory_gain
        vis_l_hz = float(sensory.get("visual_left_hz", 0.0)) * sensory_gain
        vis_r_hz = float(sensory.get("visual_right_hz", 0.0)) * sensory_gain
        mechano_hz = float(sensory.get("mechano_hz", 0.0)) * sensory_gain
        pheromone_hz = float(sensory.get("pheromone_hz", 0.0)) * sensory_gain

        ai_mod = ai_modulation or {}
        ai_intent = ai_mod.get("intention", "")
        ai_strength = 0.0 if biology_only else float(ai_mod.get("strength", 0.0))
        cortex_boost = "" if biology_only else str(ai_mod.get("cortex_boost", ""))
        da_reward = 0.0 if biology_only else float(ai_mod.get("dopamine_reward", 0.0))

        fw_spike_counts = np.zeros(self.n_flywire, dtype=np.int32)
        fw_spikes_total = 0
        ctx_spikes_total = 0
        l1_spikes_total = 0
        l2_spikes_total = 0
        l3_spikes_total = 0
        l3_intent_bins = np.zeros(6, dtype=np.int32)

        L1 = self.N_L1_SENSORY
        L2_end = L1 + self.N_L2_ASSOC
        intent_names = ["fly_to_food", "fly_to_light", "explore", "hover_near_user", "rest", "groom"]
        l3_bin_size = self.N_L3_MOTOR // 6

        active_fw_3d_set = []
        active_ctx_3d_list = []

        da_delta = (da + da_reward) - 0.34
        stdp_lr = 0.018 * da_delta * integrity

        for step_i in range(n_steps):
            # --- 1. Sensory Poisson drive into REAL FlyWire v783 neurons ---
            if sugar_hz > 0.5:
                self._inject_fw_poisson(self.circuits["sugar_grn"], sugar_hz, 24.0)
            if water_hz > 0.5:
                self._inject_fw_poisson(self.circuits["water_grn"], water_hz, 20.0)
            if odor_l_hz > 0.5:
                self._inject_fw_poisson(self.circuits["olfactory_left"], odor_l_hz, 16.0)
            if odor_r_hz > 0.5:
                self._inject_fw_poisson(self.circuits["olfactory_right"], odor_r_hz, 16.0)
            if pheromone_hz > 0.5:
                self._inject_fw_poisson(self.circuits["olfactory_orn"], pheromone_hz, 17.0)
            if vis_l_hz > 0.5:
                self._inject_fw_poisson(self.circuits["visual_proj_left"], vis_l_hz, 12.0)
            if vis_r_hz > 0.5:
                self._inject_fw_poisson(self.circuits["visual_proj_right"], vis_r_hz, 12.0)
            if mechano_hz > 0.5:
                self._inject_fw_poisson(self.circuits["mechano_all"], mechano_hz, 14.0)

            # GB196 brain lab: optogenetic stimulation drives real FlyWire circuit neurons
            _now_lab = time.time()
            _stim = [k for k, v in self.lab_stim.items() if v > _now_lab]
            if "sugar" in _stim:
                self._inject_fw_poisson(self.circuits["sugar_grn"], 140.0, 26.0)
                self._inject_fw_poisson(self.circuits["mn9_proboscis"], 120.0, 26.0)
            if "escape" in _stim:
                self._inject_fw_poisson(self.circuits["region_descending"], 120.0, 24.0)
            if "walk" in _stim:
                self._inject_fw_poisson(self.circuits["dn_forward"], 110.0, 24.0)
            if "groom" in _stim:
                self._inject_fw_poisson(self.circuits["groom_dn"], 110.0, 24.0)
            if "dopamine" in _stim:
                self._inject_fw_poisson(self.circuits["nt_dopamine"], 90.0, 22.0)

            tonic_rate = max(1.0, (7.2 + 12.0 * oa + 20.0 * max(0.0, exc_mod)) * (1.0 - 0.8 * min(1.0, sed_mod)))
            self._inject_fw_poisson(self.fw_tonic_idx, tonic_rate, 14.0)
            if da > 0.2:
                self._inject_fw_poisson(self.circuits["nt_dopamine"], 12.0 * da, 14.0)
            if oa > 0.2:
                self._inject_fw_poisson(self.circuits["nt_octopamine"], 18.0 * oa, 15.0)
            if ser > 0.2:
                self._inject_fw_poisson(self.circuits["nt_serotonin"], 14.0 * ser, 14.0)

            if ai_strength > 0.05 and ai_intent and syn_gain > 0.0:
                # Expanded cortex modulates sensory/association circuits only (never direct motor/DN injection)
                if ai_intent in ("fly_to_food", "fly_to_light", "explore", "hover_near_user"):
                    self._inject_fw_poisson(self.circuits["olfactory_orn"], 10.0 * ai_strength, 10.0)
                elif ai_intent == "groom":
                    self._inject_fw_poisson(self.circuits["mechano_all"], 12.0 * ai_strength, 10.0)
            # --- 2. FlyWire v783 LIF update + delayed synaptic propagation ---
            delayed = self.delay_ring[0]
            if len(delayed) > 0 and self.lab_ablate:
                _sil = self._ablated_indices()
                if len(_sil) > 0:
                    delayed = delayed[~np.isin(delayed, _sil)]
            if len(delayed) > 0:
                sub = self.W_csc[:, delayed]
                delta_g = np.asarray(sub.sum(axis=1)).ravel()
                self.g_fw += delta_g * syn_gain

            self.g_fw *= self.exp_tau
            if sed_mod > 0.15:
                self.g_fw -= 0.45 * sed_mod
            in_rfc = self.rfc_fw > 0
            self.rfc_fw[in_rfc] -= 1
            active = ~in_rfc
            self.v_fw[active] = self.v_0 + (self.v_fw[active] - self.v_0) * self.exp_mbr + self.g_fw[active] * (self.dt / self.t_mbr)

            fw_spiked = np.where(self.v_fw >= self.v_th)[0].astype(np.int32)
            if len(fw_spiked) > 0 and self.lab_ablate:
                _sil2 = self._ablated_indices()
                if len(_sil2) > 0:
                    fw_spiked = fw_spiked[~np.isin(fw_spiked, _sil2)]
                    self.v_fw[_sil2] = self.v_0
                    self.g_fw[_sil2] = 0.0
            if len(fw_spiked) > 0:
                self.v_fw[fw_spiked] = self.v_rst
                self.rfc_fw[fw_spiked] = self.rfc_steps
                fw_spike_counts[fw_spiked] += 1
                fw_spikes_total += len(fw_spiked)
                pts = self.fw_to_3d[fw_spiked]
                valid_pts = pts[pts >= 0]
                if len(valid_pts) > 0:
                    active_fw_3d_set.append(valid_pts)
            self.delay_ring.append(fw_spiked)

            # --- 3. Expanded 865K Sentient STDP Cortex (only in Sentient Mode!) ---
            if mega_on:
                tm = time.perf_counter()
                mega_spikes_batch += self.mega.step(len(fw_spiked), drive=max(0.35, min(1.4, sensory_gain)), integrity=integrity, stdp_lr=stdp_lr * 0.25)
                mega_ms += (time.perf_counter() - tm) * 1000.0
            if not biology_only:
                fw_drive_count = min(4500, 350 + int(len(fw_spiked) * 1.4))
                l1_targets = self.rng.integers(0, L1, size=fw_drive_count, dtype=np.int32)
                self.g_ctx[l1_targets] += (10.5 + 8.0 * oa + 4.5 * da + 6.0 * max(0.0, exc_mod)) * integrity

                ctx_tonic_mask = self.rng.random(len(self.ctx_tonic_idx)) < max(0.005, (0.04 + 0.06 * oa + 0.05 * max(0.0, exc_mod)) * (1.0 - 0.75 * min(1.0, sed_mod)))
                if np.any(ctx_tonic_mask):
                    self.g_ctx[self.ctx_tonic_idx[ctx_tonic_mask]] += 16.0

                # Direct AI cortical current injection into specific associative layer
                if cortex_boost == "l1":
                    self.g_ctx[self.rng.integers(0, L1, size=1800, dtype=np.int32)] += 19.0
                elif cortex_boost == "l2":
                    self.g_ctx[self.rng.integers(L1, L2_end, size=2200, dtype=np.int32)] += 20.0
                elif cortex_boost == "l3":
                    self.g_ctx[self.rng.integers(L2_end, self.n_cortex, size=1500, dtype=np.int32)] += 19.0

                if ai_strength > 0.05 and ai_intent in intent_names:
                    b_idx = intent_names.index(ai_intent)
                    b_start = L2_end + b_idx * l3_bin_size
                    self.g_ctx[self.rng.integers(b_start, b_start + l3_bin_size, size=900, dtype=np.int32)] += 18.0 * ai_strength

                self.g_ctx *= self.exp_tau
                self.trace_ctx *= 0.88
                in_rfc_c = self.rfc_ctx > 0
                self.rfc_ctx[in_rfc_c] -= 1
                act_c = ~in_rfc_c
                self.v_ctx[act_c] = self.v_0 + (self.v_ctx[act_c] - self.v_0) * self.exp_mbr + self.g_ctx[act_c] * (self.dt / self.t_mbr)

                ctx_spiked = np.where(self.v_ctx >= self.v_th)[0].astype(np.int32)
                n_cs = len(ctx_spiked)
                if n_cs > 0:
                    self.v_ctx[ctx_spiked] = self.v_rst
                    self.rfc_ctx[ctx_spiked] = self.rfc_steps
                    self.trace_ctx[ctx_spiked] += 1.0
                    ctx_spikes_total += n_cs

                    prop_idx = ctx_spiked if n_cs <= 4000 else ctx_spiked[self.rng.choice(n_cs, 4000, replace=False)]
                    sub_c = self.ctx_csc[:, prop_idx]
                    delta_gc = np.asarray(sub_c.sum(axis=1)).ravel()
                    self.g_ctx += delta_gc * (0.9 + 0.4 * oa) * integrity

                    l2_sp = prop_idx[(prop_idx >= L1) & (prop_idx < L2_end)]
                    if len(l2_sp) > 0 and abs(stdp_lr) > 1e-4:
                        for pre in l2_sp[:250]:
                            s0 = self.ctx_indptr[pre]
                            s1 = self.ctx_indptr[pre + 1]
                            if s1 > s0:
                                post = self.ctx_indices[s0:s1]
                                tr = self.trace_ctx[post]
                                dw = stdp_lr * (tr - 0.05)
                                w_slice = self.ctx_w_data[s0:s1]
                                exc = w_slice > 0.0
                                if np.any(exc):
                                    w_slice[exc] = np.clip(w_slice[exc] + dw[exc], 0.15, 2.8)
                                    self.stdp_updates_total += int(np.sum(exc))
                                    if stdp_lr > 0:
                                        self.stdp_ltp_events += int(np.sum(dw[exc] > 0))
                                    else:
                                        self.stdp_ltd_events += int(np.sum(dw[exc] < 0))

                    n_l1 = int(np.sum(ctx_spiked < L1))
                    n_l3 = int(np.sum(ctx_spiked >= L2_end))
                    n_l2 = n_cs - n_l1 - n_l3
                    l1_spikes_total += n_l1
                    l2_spikes_total += n_l2
                    l3_spikes_total += n_l3

                    if n_l3 > 0:
                        l3_rel = ctx_spiked[ctx_spiked >= L2_end] - L2_end
                        bins = np.clip(l3_rel // l3_bin_size, 0, 5)
                        for b in range(6):
                            l3_intent_bins[b] += int(np.sum(bins == b))

                    sample_c = ctx_spiked if n_cs <= 60 else ctx_spiked[self.rng.choice(n_cs, 60, replace=False)]
                    for ci in sample_c:
                        if ci < L1:
                            active_ctx_3d_list.append(int((ci / L1) * 3000))
                        elif ci < L2_end:
                            active_ctx_3d_list.append(3000 + int(((ci - L1) / self.N_L2_ASSOC) * 4000))
                        else:
                            active_ctx_3d_list.append(7000 + int(((ci - L2_end) / self.N_L3_MOTOR) * 2000))

                if step_i == n_steps - 1 and l3_spikes_total > 0:
                    top_b = int(np.argmax(l3_intent_bins))
                    if syn_gain > 0.0:
                        # Expanded cortex feeds back ONLY into upstream association/sensory/neuromodulator circuits,
                        # NEVER directly into descending or motor neurons (dn_forward, groom_dn, mn9_proboscis, etc.)
                        if top_b == 0:
                            if "region_mushroom_body" in self.circuits:
                                self._inject_fw_poisson(self.circuits["region_mushroom_body"], 16.0, 9.5 * syn_gain)
                            if "nt_octopamine" in self.circuits:
                                self._inject_fw_poisson(self.circuits["nt_octopamine"], 12.0, 8.5 * syn_gain)
                        elif top_b in (1, 2):
                            if "region_central_complex" in self.circuits:
                                self._inject_fw_poisson(self.circuits["region_central_complex"], 16.0, 9.5 * syn_gain)
                        elif top_b == 3:
                            if "nt_dopamine" in self.circuits:
                                self._inject_fw_poisson(self.circuits["nt_dopamine"], 12.0, 8.5 * syn_gain)
                        elif top_b == 4:
                            if "nt_serotonin" in self.circuits:
                                self._inject_fw_poisson(self.circuits["nt_serotonin"], 14.0, 8.5 * syn_gain)
                        elif top_b == 5:
                            if "mechano_all" in self.circuits:
                                self._inject_fw_poisson(self.circuits["mechano_all"], 16.0, 9.5 * syn_gain)

            self.step_count += 1
            self.sim_time_ms += self.dt

        window_s = (n_steps * self.dt) / 1000.0
        for gname in self.readout_groups:
            idxs = self.circuits.get(gname)
            if idxs is None or len(idxs) == 0:
                self.region_rates_hz[gname] = 0.0
            else:
                cnt = int(fw_spike_counts[idxs].sum())
                hz = cnt / (len(idxs) * window_s)
                alpha_lp = min(0.24, 1.0 - math.exp(-window_s / 0.040))
                self.region_rates_hz[gname] = round((1.0 - alpha_lp) * self.region_rates_hz[gname] + alpha_lp * hz, 2)

        if biology_only:
            self.cortex_rates_hz = {"l1_sensory": 0.0, "l2_associative": 0.0, "l3_motor": 0.0}
        else:
            r_l1 = l1_spikes_total / (self.N_L1_SENSORY * window_s)
            r_l2 = l2_spikes_total / (self.N_L2_ASSOC * window_s)
            r_l3 = l3_spikes_total / (self.N_L3_MOTOR * window_s)
            self.cortex_rates_hz["l1_sensory"] = round(0.6 * self.cortex_rates_hz["l1_sensory"] + 0.4 * r_l1, 2)
            self.cortex_rates_hz["l2_associative"] = round(0.6 * self.cortex_rates_hz["l2_associative"] + 0.4 * r_l2, 2)
            self.cortex_rates_hz["l3_motor"] = round(0.6 * self.cortex_rates_hz["l3_motor"] + 0.4 * r_l3, 2)

        tot_b = max(1, int(l3_intent_bins.sum()))
        for i, name in enumerate(intent_names):
            self.cortex_intent_scores[name] = round(float(l3_intent_bins[i]) / tot_b, 3)

        if self.step_count % 20 == 0 and not biology_only:
            sample_w = self.ctx_w_data[::500]
            self.mean_ctx_weight = round(float(np.mean(sample_w[sample_w > 0])), 4)
            self.learned_associations = round(min(100.0, self.stdp_ltp_events / 120.0), 1)

        if active_fw_3d_set:
            fw_pts_flat = np.unique(np.concatenate(active_fw_3d_set))
            if len(fw_pts_flat) > 520:
                fw_pts_flat = self.rng.choice(fw_pts_flat, size=520, replace=False)
            self.active_3d_fw_points = fw_pts_flat.tolist()
        else:
            self.active_3d_fw_points = []

        if active_ctx_3d_list and not biology_only:
            self.active_3d_ctx_points = list(set(active_ctx_3d_list))[:260]
        else:
            self.active_3d_ctx_points = []

        self.total_fw_spikes_batch = int(fw_spikes_total)
        self.total_ctx_spikes_batch = int(mega_spikes_batch) if mega_on else int(ctx_spikes_total)
        self.mega_spikes_batch = int(mega_spikes_batch)
        self.mega_step_ms = mega_ms
        self.last_step_ms = (time.perf_counter() - t0) * 1000.0
        return {"fw_spikes": fw_spikes_total, "ctx_spikes": ctx_spikes_total, "step_ms": round(self.last_step_ms, 2)}

    def get_summary(self) -> dict:
        tier = getattr(self, "last_tier", "bio_138k" if self.last_biology_only else "sentient_1m")
        if tier == "bio_138k":
            active_neurons = self.n_flywire
            active_synapses = self.total_fw_synapses
            dataset = "FlyWire v783 (Pure Biology)"
        elif tier == "mega_5m":
            active_neurons = self.n_flywire + N_MEGA
            active_synapses = self.total_fw_synapses + (N_MEGA * 6)
            dataset = "FlyWire v783 + 5M sparse STDP Cortex"
        else:
            active_neurons = self.n_total_neurons
            active_synapses = self.total_synapses
            dataset = "FlyWire v783 + 865K STDP Cortex" + (" + LLM" if tier == "hybrid_llm" else "")
        summ = self._summary_base(tier, active_neurons, active_synapses, dataset)
        return summ

    def _summary_base(self, tier, active_neurons, active_synapses, dataset) -> dict:
        return {
            "brain_tier": tier,
            "mega": self.mega_info(),
            "dataset": dataset,
            "biology_only": self.last_biology_only,
            "alive": self.last_alive,
            "n_flywire_neurons": self.n_flywire,
            "n_cortex_neurons": 0 if tier == "bio_138k" else (N_MEGA if tier == "mega_5m" else self.n_cortex),
            "n_total_neurons": active_neurons,
            "n_max_neurons": self.n_total_neurons,
            "total_flywire_synapses": self.total_fw_synapses,
            "total_cortex_synapses": 0 if tier == "bio_138k" else ((N_MEGA * 6) if tier == "mega_5m" else self.n_ctx_synapses),
            "total_synapses": active_synapses,
            "sim_time_ms": round(self.sim_time_ms, 1),
            "step_count": self.step_count,
            "last_step_ms": round(self.last_step_ms, 2),
            "fw_spikes_last_batch": self.total_fw_spikes_batch,
            "ctx_spikes_last_batch": self.total_ctx_spikes_batch,
            "region_rates_hz": dict(self.region_rates_hz),
            "cortex_rates_hz": dict(self.cortex_rates_hz),
            "cortex_intent_scores": dict(self.cortex_intent_scores),
            "stdp": {
                "updates_total": self.stdp_updates_total,
                "ltp_events": self.stdp_ltp_events,
                "ltd_events": self.stdp_ltd_events,
                "mean_exc_weight": self.mean_ctx_weight,
                "learned_associations_pct": self.learned_associations,
            },
            "active_3d_fw_points": self.active_3d_fw_points,
            "active_3d_ctx_points": self.active_3d_ctx_points,
        }
