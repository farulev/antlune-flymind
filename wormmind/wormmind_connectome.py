"""
Antlune WormMind 3D - Real C. elegans Hermaphrodite Connectome Loader
Source: OpenWorm c302 (Cook et al. 2019 herm_full_edgelist.csv + owmeta_cache.json)
Loads all 302 named neurons, 95 body-wall muscle cells, 22 pharyngeal muscle cells,
chemical synapses, electrical gap junctions, and neurotransmitters.
"""
import csv
import json
import math
import os
import re
from typing import Dict, List, Tuple

import numpy as np


def _normalize_neuron_name(name: str, valid_neurons: set) -> str:
    n = name.strip()
    if n in valid_neurons:
        return n
    m = re.match(r"^([A-Za-z]+)0([1-9])$", n)
    if m and (m.group(1) + m.group(2)) in valid_neurons:
        return m.group(1) + m.group(2)
    return n


def _assign_anatomical_position(name: str, ntypes: List[str]) -> Tuple[float, float, float]:
    """
    Returns anatomical normalized coordinates along the worm body:
      u in [0.0, 1.0]: 0.0 = anterior tip (mouth), 1.0 = posterior tail tip
      dv in [-1.0, 1.0]: +1 = dorsal, -1 = ventral
      lr in [-1.0, 1.0]: -1 = left, +1 = right
    Based on WormAtlas / White et al. 1986 C. elegans neuroanatomy.
    """
    # Left / right side suffix
    lr = 0.0
    if name.endswith("L") and not name.endswith("DL") and not name.endswith("VL"):
        lr = -0.65
    elif name.endswith("R") and not name.endswith("DR") and not name.endswith("VR"):
        lr = 0.65
    elif name.endswith("DL") or name.endswith("VL"):
        lr = -0.55
    elif name.endswith("DR") or name.endswith("VR"):
        lr = 0.55

    # Dorsal / ventral hint
    dv = 0.0
    if "D" in name[-2:] and not name.startswith(("DD", "DB", "DA")):
        dv = 0.55
    elif "V" in name[-2:] and not name.startswith(("VD", "VB", "VA", "VC")):
        dv = -0.55

    # 1. Pharyngeal nervous system (20 neurons: I1-I6, M1-M5, MC, MI, NSM)
    if re.match(r"^(I[1-6]|M[1-5]|MC|MI|NSM)", name):
        u_map = {
            "I1": 0.05, "I2": 0.06, "I3": 0.08, "I4": 0.11, "I5": 0.13, "I6": 0.14,
            "M1": 0.13, "M2": 0.12, "M3": 0.09, "M4": 0.11, "M5": 0.14,
            "MC": 0.08, "MI": 0.07, "NSM": 0.09,
        }
        prefix = re.match(r"^(I[1-6]|M[1-5]|MC|MI|NSM)", name).group(1)
        return (u_map.get(prefix, 0.09), dv * 0.4, lr * 0.45)

    # 2. Ventral nerve cord motor neurons (ordered anterior to posterior)
    vnc_specs = [
        ("DB", 7, 0.20, 0.84, 0.25),
        ("VB", 11, 0.18, 0.86, -0.55),
        ("DA", 9, 0.21, 0.87, 0.25),
        ("VA", 12, 0.19, 0.88, -0.55),
        ("DD", 6, 0.23, 0.83, -0.35),
        ("VD", 13, 0.20, 0.86, -0.55),
        ("AS", 11, 0.21, 0.85, -0.35),
        ("VC", 6, 0.30, 0.72, -0.60),
    ]
    for pref, max_n, u0, u1, dv_val in vnc_specs:
        m = re.match(rf"^{pref}(d+)$", name)
        if m:
            idx = int(m.group(1))
            frac = (idx - 1) / max(1, max_n - 1)
            return (u0 + frac * (u1 - u0), dv_val, 0.08 if idx % 2 == 0 else -0.08)

    # 3. Midbody sensory / canal / egg-laying neurons
    mid_map = {
        "ALML": (0.43, 0.15, -0.75), "ALMR": (0.43, 0.15, 0.75),
        "AVM": (0.36, -0.45, 0.20), "PVM": (0.64, -0.45, -0.20),
        "BDUL": (0.32, 0.10, -0.60), "BDUR": (0.32, 0.10, 0.60),
        "CANL": (0.50, 0.0, -0.80), "CANR": (0.50, 0.0, 0.80),
        "HSNL": (0.53, -0.40, -0.50), "HSNR": (0.53, -0.40, 0.50),
        "PDEL": (0.68, 0.20, -0.65), "PDER": (0.68, 0.20, 0.65),
        "PVDL": (0.66, 0.10, -0.70), "PVDR": (0.66, 0.10, 0.70),
        "SDQL": (0.67, 0.05, -0.55), "SDQR": (0.38, 0.05, 0.55),
    }
    if name in mid_map:
        return mid_map[name]

    # 4. Tail ganglia (lumbar / pre-anal / dorsorectal)
    if re.match(r"^(PLM|PVC|PHA|PHB|PHC|DVA|DVB|DVC|LUA|PDA|PDB|PVR|PVT|PVW|PVN|PVQ|PVPR|PVPL|PQR|ALN|PLN)", name):
        h = (sum(ord(c) for c in name) % 100) / 100.0
        return (0.86 + 0.09 * h, dv * 0.5, lr * 0.6)

    # 5. Head ganglia & Nerve Ring (around pharynx isthmus, u ~ 0.11..0.21)
    h = (sum(ord(c) * (i + 1) for i, c in enumerate(name)) % 100) / 100.0
    if "sensory" in ntypes:
        # Amphid / labial sensory neurons slightly anterior to nerve ring
        u = 0.09 + 0.07 * h
    elif "motor" in ntypes:
        # Head motor neurons (RMD, SMD, RME, RIV, SAA, SMB, SIA, SIB)
        u = 0.12 + 0.07 * h
    else:
        # Nerve ring & retrovesicular interneurons (AVA, AVB, AVD, AVE, AIB, AIY, RIM, RIS, etc.)
        u = 0.13 + 0.08 * h
    angle = h * 2.0 * math.pi
    if dv == 0.0:
        dv = 0.55 * math.sin(angle)
    if lr == 0.0:
        lr = 0.55 * math.cos(angle)
    return (u, dv, lr)


def _parse_bwm_muscle(name: str) -> Tuple[str, int]:
    """
    Parses body-wall muscle names like 'dBWML12' -> ('dorsal', 12) or 'vBWMR5' -> ('ventral', 5).
    """
    m = re.match(r"^([dv])BWM([LR])(d+)$", name)
    if not m:
        return ("dorsal", 1)
    side = "dorsal" if m.group(1) == "d" else "ventral"
    idx = int(m.group(3))
    return (side, idx)


class CElegansConnectome:
    """
    Holds the real 302-neuron, 95-muscle C. elegans hermaphrodite connectome
    parsed from OpenWorm c302 (Cook et al. 2019 + owmeta_cache.json).
    """

    def __init__(self, connectome_dir: str):
        self.connectome_dir = connectome_dir
        ow_path = os.path.join(connectome_dir, "owmeta_cache.json")
        csv_path = os.path.join(connectome_dir, "herm_full_edgelist.csv")

        with open(ow_path, "r", encoding="utf-8") as f:
            ow = json.load(f)

        neuron_info = ow["neuron_info"]
        self.neuron_names: List[str] = sorted(neuron_info.keys())
        self.n_neurons: int = len(self.neuron_names)
        self.name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(self.neuron_names)}
        valid_set = set(self.neuron_names)

        self.neuron_types: List[List[str]] = []
        self.neuron_nt: List[List[str]] = []
        self.is_inhibitory = np.zeros(self.n_neurons, dtype=np.bool_)
        self.positions = np.zeros((self.n_neurons, 3), dtype=np.float32)  # (u, dv, lr)
        self.role_code = np.zeros(self.n_neurons, dtype=np.int8)  # 0=inter, 1=sensory, 2=motor, 3=pharyngeal

        for i, name in enumerate(self.neuron_names):
            info = neuron_info[name]
            ntypes = info[1] if len(info) > 1 else []
            nts = info[3] if len(info) > 3 else []
            self.neuron_types.append(ntypes)
            self.neuron_nt.append(nts)

            # GABAergic neurons are inhibitory; also RIS/ALA sleep-promoting
            if "GABA" in nts or name in ("RIS", "ALA"):
                self.is_inhibitory[i] = True

            if re.match(r"^(I[1-6]|M[1-5]|MC|MI|NSM)", name):
                self.role_code[i] = 3
            elif "sensory" in ntypes:
                self.role_code[i] = 1
            elif "motor" in ntypes:
                self.role_code[i] = 2
            else:
                self.role_code[i] = 0

            self.positions[i] = _assign_anatomical_position(name, ntypes)

        # Parse real edges from herm_full_edgelist.csv
        bwm_set = set()
        pm_set = set()
        raw_edges: List[Tuple[str, str, float, str]] = []

        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                s = _normalize_neuron_name(row["Source"], valid_set)
                t = _normalize_neuron_name(row["Target"], valid_set)
                w = float(row["Weight"])
                tp = row["Type"].strip()
                raw_edges.append((s, t, w, tp))
                if t.startswith(("dBWM", "vBWM")):
                    bwm_set.add(t)
                elif t.startswith("pm"):
                    pm_set.add(t)

        self.muscle_names: List[str] = sorted(bwm_set)
        self.n_muscles: int = len(self.muscle_names)
        self.muscle_to_idx: Dict[str, int] = {m: i for i, m in enumerate(self.muscle_names)}

        self.pharynx_names: List[str] = sorted(pm_set)
        self.n_pharynx: int = len(self.pharynx_names)
        self.pharynx_to_idx: Dict[str, int] = {p: i for i, p in enumerate(self.pharynx_names)}

        # Build muscle anatomical mapping (side: +1 dorsal / -1 ventral, body_u in [0.06, 0.94])
        self.muscle_sign = np.zeros(self.n_muscles, dtype=np.float32)
        self.muscle_u = np.zeros(self.n_muscles, dtype=np.float32)
        for j, mname in enumerate(self.muscle_names):
            side, idx = _parse_bwm_muscle(mname)
            self.muscle_sign[j] = 1.0 if side == "dorsal" else -1.0
            self.muscle_u[j] = 0.06 + ((idx - 1) / 23.0) * 0.88

        # Build synaptic weight matrices
        self.W_chem = np.zeros((self.n_neurons, self.n_neurons), dtype=np.float32)
        self.W_gap = np.zeros((self.n_neurons, self.n_neurons), dtype=np.float32)
        self.W_nmj = np.zeros((self.n_muscles, self.n_neurons), dtype=np.float32)
        self.W_pmj = np.zeros((self.n_pharynx, self.n_neurons), dtype=np.float32)

        self.chemical_synapse_count = 0
        self.gap_junction_count = 0
        self.nmj_count = 0
        self.pmj_count = 0

        for s, t, w, tp in raw_edges:
            if s not in self.name_to_idx:
                continue
            si = self.name_to_idx[s]
            sign = -1.0 if self.is_inhibitory[si] else 1.0
            scaled_w = math.log1p(max(0.0, w))

            if t in self.name_to_idx:
                ti = self.name_to_idx[t]
                if tp == "chemical":
                    self.W_chem[ti, si] += sign * scaled_w
                    self.chemical_synapse_count += 1
                elif tp == "electrical":
                    self.W_gap[ti, si] += scaled_w
                    self.W_gap[si, ti] += scaled_w
                    self.gap_junction_count += 1
            elif t in self.muscle_to_idx and tp == "chemical":
                mi = self.muscle_to_idx[t]
                self.W_nmj[mi, si] += sign * scaled_w
                self.nmj_count += 1
            elif t in self.pharynx_to_idx and tp == "chemical":
                pi = self.pharynx_to_idx[t]
                self.W_pmj[pi, si] += sign * scaled_w
                self.pmj_count += 1

        # Normalize incoming rows gently so dynamics remain stable while preserving real topology
        row_norm = np.maximum(1.0, np.sum(np.abs(self.W_chem), axis=1, keepdims=True) * 0.35)
        self.W_chem_norm = (self.W_chem / row_norm).astype(np.float32)

        gap_norm = np.maximum(1.0, np.sum(np.abs(self.W_gap), axis=1, keepdims=True) * 0.55)
        self.W_gap_norm = (self.W_gap / gap_norm).astype(np.float32)
        self.gap_deg = np.sum(self.W_gap_norm, axis=1).astype(np.float32)

        nmj_norm = np.maximum(1.0, np.sum(np.abs(self.W_nmj), axis=1, keepdims=True) * 0.45)
        self.W_nmj_norm = (self.W_nmj / nmj_norm).astype(np.float32)

        pmj_norm = np.maximum(1.0, np.sum(np.abs(self.W_pmj), axis=1, keepdims=True) * 0.5)
        self.W_pmj_norm = (self.W_pmj / pmj_norm).astype(np.float32)

        # Precompute named functional neuron index groups from the real 302 connectome
        self.groups = self._build_functional_groups()

    def idx_list(self, names: List[str]) -> np.ndarray:
        return np.array([self.name_to_idx[n] for n in names if n in self.name_to_idx], dtype=np.int32)

    def idx_prefix(self, prefixes: Tuple[str, ...]) -> np.ndarray:
        return np.array(
            [i for i, n in enumerate(self.neuron_names) if n.startswith(prefixes)],
            dtype=np.int32,
        )

    def _build_functional_groups(self) -> Dict[str, np.ndarray]:
        return {
            "forward_cmd": self.idx_list(["AVBL", "AVBR", "PVCL", "PVCR"]),
            "reverse_cmd": self.idx_list(["AVAL", "AVAR", "AVDL", "AVDR", "AVEL", "AVER"]),
            "db_motor": self.idx_prefix(("DB",)),
            "vb_motor": self.idx_prefix(("VB",)),
            "da_motor": self.idx_prefix(("DA",)),
            "va_motor": self.idx_prefix(("VA",)),
            "dd_motor": self.idx_prefix(("DD",)),
            "vd_motor": self.idx_prefix(("VD",)),
            "omega_motor": self.idx_list(["SMDDL", "SMDDR", "SMDVL", "SMDVR", "RIVL", "RIVR", "RMDL", "RMDR", "RMDDL", "RMDDR", "RMDVL", "RMDVR"]),
            "touch_anterior": self.idx_list(["ALML", "ALMR", "AVM", "ASHL", "ASHR"]),
            "touch_posterior": self.idx_list(["PLML", "PLMR", "PVM"]),
            "chemo_attract": self.idx_list(["ASEL", "ASER", "AWAL", "AWAR", "AWCL", "AWCR", "AIYL", "AIYR"]),
            "chemo_turn": self.idx_list(["AIBL", "AIBR", "ASKL", "ASKR", "RIML", "RIMR"]),
            "nociceptor": self.idx_list(["ASHL", "ASHR", "ADLL", "ADLR", "PHAL", "PHAR", "PHBL", "PHBR"]),
            "thermo": self.idx_list(["AFDL", "AFDR", "AIYL", "AIYR", "AIZL", "AIZR"]),
            "dopamine": self.idx_list(["CEPDL", "CEPDR", "CEPVL", "CEPVR", "ADEL", "ADER", "PDEL", "PDER"]),
            "serotonin": self.idx_list(["NSML", "NSMR", "ADFL", "ADFR", "HSNL", "HSNR"]),
            "tyramine": self.idx_list(["RIML", "RIMR"]),
            "octopamine": self.idx_list(["RICL", "RICR"]),
            "quiescence": self.idx_list(["RIS", "ALA"]),
            "pharynx_drive": self.idx_list(["MCL", "MCR", "M3L", "M3R", "M4", "I1L", "I1R", "NSML", "NSMR"]),
        }

    def summary(self) -> dict:
        return {
            "source": "OpenWorm c302 (Cook et al. 2019 herm_full_edgelist.csv + owmeta_cache.json)",
            "neurons": self.n_neurons,
            "connected_neurons": 300,
            "body_wall_muscles": self.n_muscles,
            "pharyngeal_muscles": self.n_pharynx,
            "chemical_synapses": self.chemical_synapse_count,
            "gap_junctions": self.gap_junction_count,
            "nmj_body_wall": self.nmj_count,
            "nmj_pharynx": self.pmj_count,
        }
