"""
Antlune FlyMind Native Simulation Server (ws://127.0.0.1:18485)
Full 165,122-neuron Drosophila connectome (NVRTC CUDA C on NVIDIA GPU)
+ Full 2 x 45,669-neuron FlyVis optic-lobe network (NVRTC CUDA C)
+ Full 60-DOF MuJoCo flybody physics (native C++ mujoco, multi-threaded CPU)
Pipelined CPU (MuJoCo) || GPU (165K LIF + FlyVis) for real-time (~1.0x) simulation.
The speed=0 protocol value requests maximum throughput.
"""
import asyncio
import logging
import ctypes
import json
try:
    import orjson
    def pose_json(msg):
        return orjson.dumps(msg, option=orjson.OPT_SERIALIZE_NUMPY).decode()
except ImportError:
    def pose_json(msg):
        return json.dumps(msg, default=lambda a: a.tolist(), separators=(",",":"))
import math
import re
import os
import pathlib
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import mujoco
import flymind_flight as flight
import numpy as np
from flymind_cuda import open_device, Buffer, checked
from scipy import sparse
import websockets

ROOT = pathlib.Path(os.path.dirname(os.path.abspath(__file__)))
APP_PUB = ROOT / "fly_brain_app" / "public"
_GRAPH_MODE = os.environ.get("ANTLUNE_GRAPH", "full_w1")
CACHE_DIR = ROOT / (
    "native_cache_v2" if _GRAPH_MODE == "calibrated"
    else "native_cache_all" if _GRAPH_MODE == "w3"
    else "native_cache_full_w2" if _GRAPH_MODE == "full_w2"
    else "native_cache_full_w1"
)

CUDA_SRC = r'''
extern "C" {
__device__ __forceinline__ unsigned int xs(unsigned int x) {
    x ^= x << 13u; x ^= x >> 17u; x ^= x << 5u; return x;
}

__global__ void lif_deliver(
    const int* __restrict__ ringCount_head,
    const int* __restrict__ ring_head,
    const int* __restrict__ indptr, const int* __restrict__ indices,
    const float* __restrict__ weights, const float* __restrict__ sign,
    float* __restrict__ res, float* __restrict__ gE, float* __restrict__ gI,
    float depU
) {
    int na = ringCount_head[0];
    // A warp streams each outgoing row with coalesced loads. Do not lose or subsample edges.
    int tid = blockIdx.x * blockDim.x + threadIdx.x, lane = tid & 31;
    for (int k = tid / 32; k < na; k += (gridDim.x * blockDim.x)/32) {
        int pre = ring_head[k];
        float rp = __shfl_sync(0xffffffff, lane == 0 ? res[pre] : 0.f, 0);
        float s = sign[pre] * rp;
        if (s == 0.0f) continue;
        if (lane == 0 && depU > 0.0f) res[pre] = rp - depU * rp;
        float* g = s > 0.0f ? gE : gI;
        for (int j=indptr[pre]+lane; j<indptr[pre+1]; j+=32)
            atomicAdd(&g[indices[j]], weights[j]*s);
    }
}

__global__ void lif_driven_and_bg(
    int N, int nDriven, const int* __restrict__ driven_idx, const float* __restrict__ drive,
    float* __restrict__ v, float* __restrict__ refr, float* __restrict__ trace,
    float* __restrict__ adapt, float* __restrict__ gE,
    int* __restrict__ spikeCount, int* __restrict__ ring_slot, int* __restrict__ ringCount_slot,
    int nBg, float bgAmp, float dt, float dtS, float vReset, float tRef, float adaptInc,
    unsigned int rng_seed
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    for (int k = tid; k < nDriven; k += stride) {
        int i = driven_idx[k];
        if (refr[i] > 0.0f) continue;
        float dr = drive[i];
        if (dr <= 0.0f) continue;
        unsigned int r = xs(xs(rng_seed ^ ((unsigned int)(k + i) * 2654435761u)));
        float u = (float)(r >> 8u) * (1.0f / 16777216.0f);
        if (u < dr * dtS) {
            v[i] = vReset;
            refr[i] = tRef + dt;
            int idx = atomicAdd(ringCount_slot, 1);
            if (idx < N) ring_slot[idx] = i;
            atomicAdd(&spikeCount[i], 1);
            trace[i] = 1.0f;
            adapt[i] += adaptInc;
        }
    }
    for (int k = tid; k < nBg; k += stride) {
        unsigned int r = xs(xs(rng_seed ^ ((unsigned int)(k + 7349) * 2654435761u)));
        atomicAdd(&gE[r % (unsigned int)N], bgAmp);
    }
}

__global__ void lif_membrane(
    int N,
    float* __restrict__ v, float* __restrict__ gE, float* __restrict__ gI,
    float* __restrict__ refr, float* __restrict__ trace, float* __restrict__ adapt,
    float* __restrict__ res, const float* __restrict__ bias, const float* __restrict__ thr,
    int* __restrict__ spikeCount, int* __restrict__ ring_slot, int* __restrict__ ringCount_slot,
    int* __restrict__ ringCount_head,
    float dt, float vRest, float vThresh, float vReset, float tRef, float adaptInc, float depU,
    float dE, float dTr, float dA, float kRec, float kM, float eExc, float eInh, float cE, float cI
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) ringCount_head[0] = 0;
    if (i >= N) return;
    float r = refr[i], ge = gE[i], gi = gI[i], vi = v[i], ad = adapt[i];
    if (r > 0.0f) {
        vi = vReset;
        refr[i] = r - dt;
    } else {
        float dv = (vRest - vi + ge * (eExc - vi) * cE + gi * (vi - eInh) * cI + bias[i]) * kM;
        vi += dv;
        if (vi >= vThresh + ad + thr[i]) {
            vi = vReset;
            refr[i] = tRef;
            int idx = atomicAdd(ringCount_slot, 1);
            if (idx < N) ring_slot[idx] = i;
            atomicAdd(&spikeCount[i], 1);
            trace[i] = 1.0f;
            ad += adaptInc;
        }
    }
    v[i] = vi;
    gE[i] = ge * dE;
    gI[i] = gi * dE;
    trace[i] *= dTr;
    adapt[i] = ad * dA;
    if (depU > 0.0f) { float rp = res[i]; res[i] = rp + (1.0f - rp) * kRec; }
}

__global__ void gather_rates(int n, const int* ids, const int* counts, int* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = counts[ids[i]];
}

__global__ void eye_input(int n, const int* ids, const int* cols, const float* lum, float* x) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[ids[i]] = lum[cols[i]];
}

__global__ void lif_pulse(
    int n, const int* __restrict__ idx, const float* __restrict__ de, const float* __restrict__ di,
    float* __restrict__ gE, float* __restrict__ gI
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n) {
        int i = idx[k];
        if (de[k] != 0.0f) atomicAdd(&gE[i], de[k]);
        if (di[k] != 0.0f) atomicAdd(&gI[i], di[k]);
    }
}


__global__ void flyvis_step(
    int fN, const int* __restrict__ ip, const int* __restrict__ ix, const float* __restrict__ w,
    const float* __restrict__ bias, const float* __restrict__ kdt,
    float* __restrict__ v, const float* __restrict__ x, float* __restrict__ out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= fN) return;
    float acc = bias[i];
    int a = ip[i], b = ip[i + 1];
    for (int j = a; j < b; j++) acc += w[j] * x[ix[j]];
    float vi = v[i] + kdt[i] * (acc - v[i]);
    v[i] = vi;
    out[i] = vi > 0.0f ? vi : 0.0f;
}

__global__ void cortex_step(
    int C, float* __restrict__ v, float* __restrict__ refr,
    int* __restrict__ spike_out, float drive_in, float recur_in, unsigned int seed
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    float r = refr[i];
    if (r > 0.0f) { v[i] = -65.0f; refr[i] = r - 1.0f; return; }
    unsigned int h = xs(xs(seed ^ ((unsigned int)i * 2654435761u)));
    float noise = ((float)(h >> 8u) * (1.0f / 16777216.0f) - 0.48f) * 3.2f;
    float vi = v[i] + (-65.0f - v[i] + drive_in + recur_in + noise) * 0.12f;
    if (vi >= -50.0f) { vi = -65.0f; refr[i] = 3.0f; atomicAdd(spike_out, 1); }
    v[i] = vi;
}
}
'''

def mkargs(*vals):
    arr = (ctypes.c_void_p * len(vals))()
    for idx, v in enumerate(vals):
        arr[idx] = ctypes.cast(ctypes.byref(v), ctypes.c_void_p)
    arr._values = vals  # CUDA receives pointers. Keep scalars alive for reused launches.
    return arr

ODORANTS = {
    "vinegar": {"DM1": 1.0, "DM4": 0.8, "VA2": 0.7, "DP1m": 0.9, "DM2": 0.5, "VM2": 0.4, "DL1": 0.3},
    "banana": {"DM1": 0.8, "DM3": 0.7, "VM2": 0.6, "DM2": 0.5, "VA2": 0.4},
    "co2": {"V": 1.0},
    "geosmin": {"DA2": 1.0},
    "pheromone": {"DA1": 1.0, "VA1v": 0.7, "VA1d": 0.5},
}

DN_ROLES = {
    "forward": {"DNg100": 1.0, "DNg97": 1.0, "DNp09": 1.0, "DNa05": 0.2, "DNa07": 0.2, "DNp26": 0.2, "DNg25": 0.2, "DNa01": 0.1, "DNa02": 0.1},
    "backward": {"MDN": 1.0},
    "turn": {"DNa02": 1.0, "DNa01": 0.6, "DNp09": 0.5},
    "groom": {"DNg07": 1.0, "DNg08": 1.0, "DNg12": 1.0},
    "escape": {"DNp01": 1.0},
    "takeoff": {"DNp02": 1.0, "DNp04": 1.0},
    "courtP": {"pIP10": 1.0},
    "courtDN": {"DNp13": 1.0},
    "flight": {"DNa08": 1.0, "DNg02_a": 1.0, "DNg02_b": 1.0, "DNg02_c": 1.0, "DNg02_e": 1.0, "DNg02_g": 1.0},
}

PHASE = {"T1_left": 0.0, "T2_right": 0.0, "T3_left": 0.0, "T1_right": math.pi, "T2_left": math.pi, "T3_right": math.pi}
LEGS = ["T1", "T2", "T3"]
SIDES = ["left", "right"]

DIET_PRESETS = {
    "longevity":    {"protein": 0.18, "carb": 0.92, "cal": 0.85},
    "balanced":     {"protein": 0.45, "carb": 0.78, "cal": 1.00},
    "reproduction": {"protein": 0.95, "carb": 0.55, "cal": 1.15},
    "restriction":  {"protein": 0.14, "carb": 0.42, "cal": 0.52},
}

WING_CYCLE = [
    [-0.835,-0.102,0.809],[-0.825,-0.113,1.126],[-0.799,-0.112,1.459],[-0.754,-0.095,1.766],[-0.688,-0.061,2.000],
    [-0.602,-0.013,2.129],[-0.496,0.042,2.144],[-0.371,0.092,2.068],[-0.231,0.131,1.949],[-0.081,0.151,1.831],
    [0.074,0.152,1.743],[0.230,0.135,1.691],[0.383,0.104,1.667],[0.531,0.066,1.658],[0.671,0.025,1.657],
    [0.804,-0.016,1.659],[0.928,-0.056,1.656],[1.043,-0.092,1.643],[1.145,-0.127,1.615],[1.234,-0.161,1.567],
    [1.307,-0.193,1.494],[1.361,-0.225,1.389],[1.397,-0.255,1.243],[1.412,-0.282,1.051],[1.407,-0.303,0.815],
    [1.382,-0.316,0.542],[1.339,-0.319,0.248],[1.279,-0.311,-0.042],[1.204,-0.292,-0.294],[1.115,-0.265,-0.471],
    [1.015,-0.234,-0.553],[0.906,-0.202,-0.551],[0.791,-0.171,-0.502],[0.669,-0.141,-0.446],[0.544,-0.113,-0.406],
    [0.416,-0.087,-0.386],[0.286,-0.062,-0.377],[0.155,-0.040,-0.368],[0.026,-0.019,-0.353],[-0.100,-0.002,-0.329],
    [-0.221,0.011,-0.296],[-0.333,0.020,-0.253],[-0.435,0.023,-0.204],[-0.526,0.021,-0.150],[-0.606,0.013,-0.095],
    [-0.674,0.001,-0.034],[-0.730,-0.016,0.042],[-0.775,-0.036,0.146],[-0.808,-0.059,0.298],[-0.828,-0.081,0.507],
]

def clamp01(v):
    return 0.0 if v < 0.0 else (1.0 if v > 1.0 else v)


class SharedAssets:
    """Loaded ONCE into GPU VRAM + RAM and shared across unlimited flies."""
    def __init__(self):
        t0 = time.perf_counter()
        self.cuda, self.nvrtc = open_device()
        # Compile CUDA C kernels once
        prog = ctypes.c_void_p()
        checked(self.nvrtc.nvrtcCreateProgram(ctypes.byref(prog), CUDA_SRC.encode("utf-8"), b"lif.cu", 0, None, None))
        opts = (ctypes.c_char_p * 2)(b"--gpu-architecture=compute_75", b"--use_fast_math")
        if self.nvrtc.nvrtcCompileProgram(prog, 2, opts) != 0:
            sz = ctypes.c_size_t()
            self.nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(sz))
            buf = ctypes.create_string_buffer(sz.value)
            self.nvrtc.nvrtcGetProgramLog(prog, buf)
            raise RuntimeError("NVRTC compile failed: " + buf.value.decode())
        psz = ctypes.c_size_t()
        self.nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(psz))
        ptx = ctypes.create_string_buffer(psz.value)
        self.nvrtc.nvrtcGetPTX(prog, ptx)
        self.nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        self.mod = ctypes.c_void_p()
        checked(self.cuda.cuModuleLoadData(ctypes.byref(self.mod), ptx))
        self.fn_del = ctypes.c_void_p()
        self.fn_drv = ctypes.c_void_p()
        self.fn_mem = ctypes.c_void_p()
        self.fn_fv = ctypes.c_void_p(); self.fn_ctx = ctypes.c_void_p()
        checked(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_del), self.mod, b"lif_deliver"))
        checked(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_drv), self.mod, b"lif_driven_and_bg"))
        checked(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_mem), self.mod, b"lif_membrane"))
        checked(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_fv), self.mod, b"flyvis_step"))
        checked(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_ctx), self.mod, b"cortex_step"))

        self.fn_gather = ctypes.c_void_p()
        self.fn_input = ctypes.c_void_p()
        checked(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_gather), self.mod, b"gather_rates"))
        checked(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_input), self.mod, b"eye_input"))
        self.fn_pulse = ctypes.c_void_p()
        checked(self.cuda.cuModuleGetFunction(ctypes.byref(self.fn_pulse), self.mod, b"lif_pulse"))
        # Load connectome into GPU VRAM once
        summary = json.loads((CACHE_DIR / "summary.json").read_text(encoding="utf-8"))
        self.N = int(summary["N"])
        self.edge_count = int(summary["E_nz"])
        self.raw_edge_count = int(summary.get("E_raw", self.edge_count))
        self.synapse_count = int(summary.get("synapses_active", 0))
        self.raw_synapse_count = int(summary.get("synapses_raw", 0))
        prov_path = CACHE_DIR / "provenance.json"
        self.provenance = json.loads(prov_path.read_text(encoding="utf-8")) if prov_path.exists() else {}
        self.transmission = True
        self.p = summary["params"]
        if summary.get("version") != 2 or self.p["dt"] != 0.5:
            raise ValueError("Unexpected connectome cache version or timestep")
        signs = np.fromfile(CACHE_DIR / "sign.f32", dtype=np.float32)
        if len(signs) != self.N or not np.all(np.abs(signs) <= self.p["wSyn"] + 1e-5):
            raise ValueError("Invalid graded signs. Run node build_native_cache.mjs --weak-edges")
        self.t_ip = Buffer(self.cuda, np.fromfile(CACHE_DIR / "indptr.i32", dtype=np.int32))
        self.t_ix = Buffer(self.cuda, np.fromfile(CACHE_DIR / "indices.i32", dtype=np.int32))
        self.t_w  = Buffer(self.cuda, np.fromfile(CACHE_DIR / "weights.f32", dtype=np.float32))
        self.t_sg = Buffer(self.cuda, signs)
        self.bias_init = np.fromfile(CACHE_DIR / "bias.f32", dtype=np.float32)
        self.thr_init = np.fromfile(CACHE_DIR / "thr.f32", dtype=np.float32)
        self.side = np.fromfile(CACHE_DIR / "side.u8", dtype=np.uint8)
        self.meta = json.loads((APP_PUB / "data" / "meta.json").read_text(encoding="utf-8"))
        self.bodymap = json.loads((APP_PUB / "data" / "bodymap.json").read_text(encoding="utf-8"))
        self.gait = json.loads((APP_PUB / "body" / "gait.json").read_text(encoding="utf-8"))
        self.fly_xml = (APP_PUB / "body" / "fly_physics.xml").read_text(encoding="utf-8")

        # Load FlyVis into GPU VRAM once
        vis_dir = APP_PUB / "vision"
        fv_json = json.loads((vis_dir / "flyvis.json").read_text(encoding="utf-8"))
        fv_bin = (vis_dir / "flyvis.bin").read_bytes()
        self.fv_inputs = json.loads((vis_dir / "flyvis_inputs.json").read_text(encoding="utf-8"))
        self.fv_map = json.loads((vis_dir / "flyvis_map.json").read_text(encoding="utf-8"))
        fN, fE = int(fv_json["N"]), int(fv_json["E"])
        self.fN = fN
        o = fN * 5
        fv_bias = np.frombuffer(fv_bin, dtype=np.float32, count=fN, offset=o).copy(); o += fN * 4
        fv_tau = np.frombuffer(fv_bin, dtype=np.float32, count=fN, offset=o).copy(); o += fN * 4
        fv_ip = np.frombuffer(fv_bin, dtype=np.int32, count=fN + 1, offset=o).copy(); o += (fN + 1) * 4
        fv_tgt = np.frombuffer(fv_bin, dtype=np.int32, count=fE, offset=o).copy(); o += fE * 4
        fv_w = np.frombuffer(fv_bin, dtype=np.float32, count=fE, offset=o).copy(); o += fE * 4
        FV_T = sparse.csr_matrix((fv_w, fv_tgt, fv_ip), shape=(fN, fN), dtype=np.float32).T.tocsr()
        self.tf_ip = Buffer(self.cuda, FV_T.indptr.astype(np.int32))
        self.tf_ix = Buffer(self.cuda, FV_T.indices.astype(np.int32))
        self.tf_w  = Buffer(self.cuda, FV_T.data.astype(np.float32))
        self.tf_b  = Buffer(self.cuda, fv_bias)
        self.tf_k  = Buffer(self.cuda, (0.02 / np.maximum(fv_tau, 0.02)).astype(np.float32))
        # Precompute input index map (all R1-R8 -> column 0..720)
        inp_nodes = []
        inp_cols = []
        for tname, idxs in self.fv_inputs.items():
            for col_k, node_id in enumerate(idxs):
                inp_nodes.append(node_id)
                inp_cols.append(col_k)
        self.fv_inp_nodes = Buffer(self.cuda, np.array(inp_nodes, np.int32))
        self.fv_inp_cols = Buffer(self.cuda, np.array(inp_cols, np.int32))
        self.n_in = len(inp_nodes)
        self.fv_bias = fv_bias
        # The next step reads only the previous step, including across CUDA blocks.
        v_tmp = Buffer(self.cuda, fv_bias)
        x_tmp = [Buffer(self.cuda, np.maximum(fv_bias, 0.)) for _ in range(2)]
        lum = Buffer(self.cuda, np.full(max(inp_cols)+1, .5, np.float32))
        for step in range(150):
            self.eye_step(v_tmp, x_tmp[step % 2], x_tmp[1 - step % 2], lum)
        self.fv_vRest = v_tmp.read()

        # Precompute neuron type -> indices lookup
        self.types = self.meta.get("types", [])
        self.type_to_idx = {}
        for i, t in enumerate(self.types):
            if t:
                self.type_to_idx.setdefault(t, []).append(i)
        self.sound_idx = [i for i, t in enumerate(self.types) if t and any(t.startswith(p) for p in ("JO", "aPN", "aLN", "AMMC"))][:240]

        # Build DN readout groups (left / right / all)
        # neurons.flyn uses 1 for left and 2 for right, as in sim/motor.js.
        self.L_id, self.R_id = 1, 2

        self.dn_idx = {}
        for role, weights_map in DN_ROLES.items():
            all_i, all_w, l_i, l_w, r_i, r_w = [], [], [], [], [], []
            for tname, wt in weights_map.items():
                for idx in self.type_to_idx.get(tname, []):
                    all_i.append(idx); all_w.append(wt)
                    if self.side[idx] == self.L_id:
                        l_i.append(idx); l_w.append(wt)
                    elif self.side[idx] == self.R_id:
                        r_i.append(idx); r_w.append(wt)
            self.dn_idx[role] = (
                np.array(all_i, dtype=np.int32), np.array(all_w, dtype=np.float32),
                np.array(l_i, dtype=np.int32), np.array(l_w, dtype=np.float32),
                np.array(r_i, dtype=np.int32), np.array(r_w, dtype=np.float32),
            )


        # Upstream Lulzx/fly-brain Intrinsic (src/sim/intrinsic.js) synaptic pulse targets
        def _pick_types(tnames, side_id=None):
            out = []
            for tname in tnames:
                for idx_n in self.type_to_idx.get(tname, []):
                    if side_id is None or self.side[idx_n] == side_id:
                        out.append(idx_n)
            return np.array(out, dtype=np.int32)
        self.intrinsic_ix = {
            "fwd": _pick_types(["DNg100", "DNg97"]),
            "turnL": _pick_types(["DNa02", "DNa01"], self.L_id),
            "turnR": _pick_types(["DNa02", "DNa01"], self.R_id),
            "groom": _pick_types(["DNg07", "DNg08", "DNg12"]),
            "back": _pick_types(["MDN"]),
            "brake": _pick_types(list(DN_ROLES["forward"].keys())),
            "takeoff": _pick_types(list(DN_ROLES["takeoff"].keys())),
        }
        all_intr = sorted({int(i) for arr in self.intrinsic_ix.values() for i in arr.tolist()})
        self.intrinsic_all_idx = np.array(all_intr, dtype=np.int32)
        self.intrinsic_pos = {int(n): k for k, n in enumerate(all_intr)}

        # Build sensor index maps from bodymap.json
        self.sensors_by_name = {s["name"]: np.array(s["idx"], dtype=np.int32) for s in self.bodymap.get("sensors", [])}
        # Touch channels that the browser engine already sends into the connectome.
        self.touch_jo = {}
        self.touch_leg = {}
        self.touch_body = {}
        for side, word in (("left", "left"), ("right", "right")):
            self.touch_jo[side] = self.sensors_by_name.get(f"JO wind/gravity {word}", np.array([], dtype=np.int32))
            self.touch_body[side] = self.sensors_by_name.get(f"wing/notum bristles {word}", np.array([], dtype=np.int32))
            t1 = self.sensors_by_name.get(f"tactile T1 {word}", np.array([], dtype=np.int32))
            self.touch_leg[side] = t1[np.arange(len(t1)) % 4 != 0] if len(t1) else t1
        self.odor_sensors = {}
        for s in self.bodymap.get("sensors", []):
            if s.get("kind") == "odor":
                receptor, _, side = s["name"].partition(" ")
                gname = receptor.removeprefix("ORN_")
                sd = {"left":"L", "right":"R"}.get(s.get("side") or side, "A")
                self.odor_sensors.setdefault(gname, {"L": [], "R": []})
                if sd in ("L", "R"):
                    self.odor_sensors[gname][sd].extend(s["idx"])
                else:
                    self.odor_sensors[gname]["L"].extend(s["idx"])
                    self.odor_sensors[gname]["R"].extend(s["idx"])
        for gname in self.odor_sensors:
            self.odor_sensors[gname]["L"] = np.array(self.odor_sensors[gname]["L"], dtype=np.int32)
            self.odor_sensors[gname]["R"] = np.array(self.odor_sensors[gname]["R"], dtype=np.int32)

        # Do one bulk scatter for the ORN background and update only active odor channels.
        self.all_orn = np.unique(np.concatenate([v for pair in self.odor_sensors.values()
                                                for v in pair.values()])).astype(np.intp)

        # LB and Lg identifiers are cell types in meta.json, not sensor names
        # in bodymap.json ("labellar taste left", "taste T1 left", ...).
        self.taste_sugar_lab = self._collect_sensors(["LB3b", "LB3c"])
        self.taste_bitter_lab = self._collect_sensors(["LB1a", "LB1b", "LB1c", "LB1d"])
        self.taste_water_lab = self._collect_sensors(["LB3a"])
        self.taste_sugar_leg = self._collect_sensors(["LgLG3", "LgLG4", "LgAG2"])
        self.taste_bitter_leg = self._collect_sensors(["LgAG1"])
        self.taste_feet = {}
        for leg in LEGS:
            for side in SIDES:
                indices = self.sensors_by_name[f"taste {leg} {side}"]
                self.taste_feet[f"claw_{leg}_{side}"] = (
                    np.intersect1d(indices, self.taste_sugar_leg),
                    np.intersect1d(indices, self.taste_bitter_leg))
        self.taste_phero_leg = self._collect_sensors(["LgLG1a", "LgLG1b", "LgLG2", "LgLG5", "LgLG6", "LgLG7"])
        self.mn9_idx = np.array(sorted({i for m in self.bodymap.get("muscles", []) if m["name"].startswith("MN9") for i in m["idx"]}), dtype=np.int32)
        self.oa_idx = np.array([i for i, t in enumerate(self.types) if t and t.startswith("OA-")], dtype=np.int32)

        # Build right-panel GroupMeter definitions (exact match to src/sim/groups.js!)
        self.meter_groups = self._build_meter_groups()

        # Precompute FlyVis optic-lobe -> connectome pairs + photoreceptor map
        self.fv_pairs = []
        for sd in ("L", "R"):
            pairs = self.fv_map["eyes"][sd]["pairs"]
            self.fv_pairs.append((
                np.array([x[0] for x in pairs], dtype=np.int32),
                np.array([x[1] for x in pairs], dtype=np.int32),
            ))
        self.rest_for_eye = [self.fv_vRest[nod] for _, nod in self.fv_pairs]
        self.nCol = len(self.fv_map["eyes"]["L"]["dirs"])
        self.fv_dirs_thorax = np.array(
            self.fv_map["eyes"]["L"]["dirs"] + self.fv_map["eyes"]["R"]["dirs"], dtype=np.float32
        )
        # Photoreceptor -> column mapping
        photo_i, photo_c = [], []
        dirs_LR = [np.array(self.fv_map["eyes"]["L"]["dirs"], dtype=np.float32),
                   np.array(self.fv_map["eyes"]["R"]["dirs"], dtype=np.float32)]
        for e in self.bodymap.get("eyes", []):
            s = 0 if e.get("side") == "left" else 1
            D = dirs_LR[s]
            az = np.radians(np.array(e["az"], dtype=np.float32))
            el = np.radians(np.array(e["el"], dtype=np.float32))
            vecs = np.stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)], axis=1)
            best = np.argmax(vecs @ D.T, axis=1)
            for idx_n, col_b in zip(e["idx"], best):
                photo_i.append(idx_n)
                photo_c.append(s * self.nCol + int(col_b))
        self.photo_idx = np.array(photo_i, dtype=np.int32)
        self.photo_col = np.array(photo_c, dtype=np.int32)

        # Collect ALL sensory indices that can ever be driven (for compact GPU driven list)
        drv_set = set()
        for g in self.odor_sensors.values():
            drv_set.update(g["L"].tolist()); drv_set.update(g["R"].tolist())
        for arr in (self.taste_sugar_lab, self.taste_bitter_lab, self.taste_water_lab,
                    self.taste_sugar_leg, self.taste_bitter_leg, self.taste_phero_leg,
                    self.photo_idx, self.oa_idx, np.array(self.sound_idx, dtype=np.int32)):
            drv_set.update(arr.tolist())
        for neu, _ in self.fv_pairs:
            drv_set.update(neu.tolist())
        # Touch channels must be in the compact driven list, otherwise the CUDA
        # drive kernel never reads their rates and wall contact cannot enter the brain.
        for side in ("left", "right"):
            for group in (self.touch_jo, self.touch_leg, self.touch_body):
                drv_set.update(np.asarray(group.get(side, []), dtype=np.int32).tolist())
        self.base_driven_idx = np.array(sorted(drv_set), dtype=np.int32)

        print(f"[NativeSim] SharedAssets loaded in {time.perf_counter()-t0:.2f}s (N={self.N}, fN={self.fN}, driven={len(self.base_driven_idx)})", flush=True)

    def eye_step(self, v, prev, out, lum):
        inputs = mkargs(ctypes.c_int(self.n_in), self.fv_inp_nodes.ptr, self.fv_inp_cols.ptr, lum.ptr, prev.ptr)
        args = mkargs(ctypes.c_int(self.fN), self.tf_ip.ptr, self.tf_ix.ptr, self.tf_w.ptr,
                      self.tf_b.ptr, self.tf_k.ptr, v.ptr, prev.ptr, out.ptr)
        checked(self.cuda.cuLaunchKernel(self.fn_input, (self.n_in+255)//256,1,1,256,1,1,0,None,inputs,None))
        checked(self.cuda.cuLaunchKernel(self.fn_fv, (self.fN+255)//256,1,1,256,1,1,0,None,args,None))

    def _collect_sensors(self, types):
        return np.array([idx for name in types for idx in self.type_to_idx.get(name, ())], dtype=np.int32)

    def _build_meter_groups(self):
        bm = self.bodymap
        def split_lr(idxs):
            a = np.array(sorted(set(idxs)), dtype=np.int32)
            L = a[self.side[a] == self.L_id] if len(a) else np.array([], dtype=np.int32)
            R = a[self.side[a] == self.R_id] if len(a) else np.array([], dtype=np.int32)
            return a, L, R
        def by_types(tnames):
            out = []
            for t in tnames:
                out.extend(self.type_to_idx.get(t, []))
            return split_lr(out)
        def by_sensors(fn):
            out = []
            for s in bm.get("sensors", []):
                if fn(s): out.extend(s["idx"])
            return split_lr(out)
        eye_all = []
        for e in bm.get("eyes", []): eye_all.extend(e["idx"])
        specs = [
            ("smell", "Smell", by_sensors(lambda s: s.get("kind") == "odor")),
            ("taste", "Taste", by_sensors(lambda s: "taste" in str(s.get("kind", "")))),
            ("vision", "Photoreceptors", split_lr(eye_all)),
            ("loom", "Looming detectors", by_types(["LC4", "LPLC2"])),
            ("escape", "Giant fibre", by_types(list(DN_ROLES["escape"].keys()))),
            ("walk", "Walk forward", by_types(list(DN_ROLES["forward"].keys()))),
            ("back", "Walk backward", by_types(list(DN_ROLES["backward"].keys()))),
            ("steer", "Steering", by_types(list(DN_ROLES["turn"].keys()))),
            ("groom", "Grooming", by_types(list(DN_ROLES["groom"].keys()))),
            ("court", "Courtship circuit", by_types(["pIP10", "DNp13"])),
            ("octopamine", "Octopamine (hunger)", split_lr(self.oa_idx.tolist())),
            ("feed", "Feeding motor", split_lr(self.mn9_idx.tolist() + bm.get("feeding", []))),
        ]
        return specs


def build_world_xml(fly_xml, env, pos, yaw, n_proxies=12):
    a = env.get("arena", {"radius": 4.0, "wallHeight": 1.4, "segments": 32, "wallFriction": 1})
    R = float(a.get("radius", 4.0))
    H = float(a.get("wallHeight", 1.4))
    n = int(a.get("segments", 32))
    wf = float(a.get("wallFriction", 1.0))
    parts = [f'<geom name="floor" type="plane" size="{R+1} {R+1} .1" rgba=".55 .5 .42 1" friction="1" solref="0.0002 1" group="0"/>']
    t = 0.08
    for k in range(n):
        th = (k + 0.5) / n * 2 * math.pi
        ln = 2 * math.pi * R / n * 0.58
        x = (R + t) * math.cos(th); y = (R + t) * math.sin(th)
        parts.append(f'<geom name="wall{k}" type="box" size="{t} {ln:.4f} {H/2}" pos="{x:.4f} {y:.4f} {H/2}" euler="0 0 {th:.4f}" rgba=".35 .35 .38 1" group="0" contype="2" conaffinity="2" friction="{wf}"/>')
    parts.append(f'<geom name="ceiling" type="box" size="{R+0.5} {R+0.5} 0.05" pos="0 0 {H+0.05:.3f}" rgba="0 0 0 0" group="0" contype="2" conaffinity="2"/>')
    proxies = []
    for k in range(n_proxies):
        proxies.append(f'<body name="proxy{k}" mocap="true" pos="{50+k} 50 -5"><geom type="ellipsoid" size="0.14 0.06 0.06" rgba=".4 .3 .2 1" contype="2" conaffinity="2"/></body>')

    # Exact upstream Lulzx/fly-brain world.js contact layers:
    # - Body capsules collide with floor (bit 1) and walls/obstacles/peers (bit 2).
    # - Adhesive claws (material="pink") and all 42 leg geoms (coxa..tarsus) collide ONLY
    #   with the floor (bit 1) so legs slide along vertical walls instead of catching and flipping the fly.
    xml = re.sub(r'<size [^>]*/>', '<size njmax="600" nconmax="200" nkey="1"/>', fly_xml, count=1)
    xml = xml.replace('<geom type="capsule" contype="1" conaffinity="1" condim="1" group="4"',
                      '<geom type="capsule" contype="3" conaffinity="3" condim="1" group="4"')
    xml = xml.replace('<geom friction="0.6" margin="0.0005" gap="0.0005" material="pink"/>',
                      '<geom friction="0.6" margin="0.0005" gap="0.0005" material="pink" contype="1" conaffinity="1"/>')
    xml = re.sub(r'<geom name="((?:coxa|femur|tibia|tarsus)[^"]*_collision)"',
                 r'<geom name="\1" contype="1" conaffinity="1"', xml)

    qz = math.sin(yaw * 0.5); qw = math.cos(yaw * 0.5)
    xml = xml.replace("<worldbody>", "<worldbody>" + chr(10) + chr(10).join(parts) + chr(10), 1)
    xml = xml.replace("</worldbody>", "".join(proxies) + "</worldbody>", 1)
    return xml, (float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) > 2 else 0.132, qw, qz)



class IntrinsicBrainDrive:
    """Exact port of Lulzx/fly-brain src/sim/intrinsic.js + boutScheduler + avoidance.

    Injects excitatory/inhibitory synaptic conductance pulses (gE/gI) into the connectome's
    own descending neurons (DNg100/DNg97, MDN, DNa02/DNa01, DNg07/08/12, DNp02/04).
    Never overrides motor commands directly: all locomotion comes from connectome spikes.
    """
    def __init__(self, seed=1):
        self.rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        self.state = "walk"
        self.left = self._lognormal(6.0, 0.7)
        self.fwd_noise = 0.0
        self.sacc = None
        self.since_sacc = 0.0
        self.avoid = None
        self.t = 0.0
        self.touch_l = -1e9
        self.touch_r = -1e9
        self.last_graze = -1e9
        self.last_dir = 1 if self.rng.random() < 0.5 else -1
        self.takeoff_until = -1.0

    def _lognormal(self, median_s, sd):
        return 1000.0 * median_s * math.exp(sd * float(self.rng.standard_normal()))

    def update(self, dt_ms, arousal, ant_touch, rearing, flying, on_food, ahead_clear=None):
        self.t += dt_ms
        t = self.t
        if flying:
            if self.state != "fly":
                self.state = "fly"; self.sacc = None; self.avoid = None
            if self.sacc is not None:
                self.sacc["t"] += dt_ms
                if self.sacc["t"] > self.sacc["dur"]:
                    self.sacc = None
            # In flight: avoidance saccade when wall ahead is close (Tammero & Dickinson 2002)
            if ahead_clear is not None and not self.sacc:
                c0, cL, cR = ahead_clear
                if c0 < 0.75:
                    direction = 1 if cL > cR else -1
                    self.sacc = {"t": 0.0, "dur": 100.0 + 80.0 * float(self.rng.random()), "dir": direction, "strong": True}
            drive = (18.0 if self.sacc.get("strong") else 10.0) if self.sacc else 0.0
            pulses = {}
            if drive > 0.0:
                pulses["turnL" if self.sacc["dir"] > 0 else "turnR"] = drive
            return pulses, 0.0

        if self.state == "fly":
            self.state = "walk"; self.left = 1500.0; self.sacc = None

        tl = bool(ant_touch.get("left", False))
        tr = bool(ant_touch.get("right", False))
        if tl: self.touch_l = t
        if tr: self.touch_r = t

        # avoidance.js: head-on (both antennae within 150 ms, or rearing) -> back off 350 ms then pivot away;
        # one-sided graze -> turn away while walking
        head_on = bool(rearing) or (t - self.touch_l < 150.0 and t - self.touch_r < 150.0)
        graze = (tl != tr)
        if self.avoid is None and head_on:
            direction = -1 if self.touch_l > self.touch_r else (1 if self.touch_r > self.touch_l else (1 if self.rng.random() < 0.5 else -1))
            self.avoid = {
                "t": 0.0,
                "dir": direction,
                "turn": 500.0 + 400.0 * float(self.rng.random()),
                "fly": float(self.rng.random()) < 0.05,
            }
            self.sacc = None
        elif self.avoid is None and graze and (t - self.last_graze > 400.0):
            direction = -1 if tl else 1
            self.sacc = {"t": 0.0, "dur": 120.0 + 140.0 * float(self.rng.random()), "dir": direction}
            self.last_dir = direction
            self.since_sacc = 0.0
            self.last_graze = t

        # Progress avoidance or boutScheduler
        if self.avoid is not None:
            a = self.avoid
            a["t"] += dt_ms
            if a["t"] > 350.0 and self.sacc is None:
                self.sacc = {"t": 0.0, "dur": a["turn"], "dir": a["dir"]}
            if a["t"] > 350.0 + a["turn"]:
                if a["fly"]:
                    self.takeoff_until = t + 80.0
                self.last_dir = a["dir"]
                self.since_sacc = 0.0
                self.avoid = None
                self.state = "walk"
                self.left = max(self.left, 1000.0)
        else:
            # boutScheduler.js
            self.left -= dt_ms
            if self.left <= 0.0:
                if self.state == "walk":
                    self.state = "groom" if float(self.rng.random()) < 0.15 * (1.0 - arousal) else "stop"
                    self.left = self._lognormal(2.5 if self.state == "groom" else 1.5, 0.7) * max(0.3, 1.0 - 0.6 * arousal)
                else:
                    self.state = "walk"
                    self.left = self._lognormal(5.0, 0.8) * (1.0 + 1.5 * arousal)
            # Spontaneous turning emerges from connectome fluctuations, FlyVis asymmetry,
            # and endogenous background synaptic conductance instead of scripted random saccades.
            self.since_sacc += dt_ms

        if self.sacc is not None:
            self.sacc["t"] += dt_ms
            if self.sacc["t"] > self.sacc["dur"]:
                self.sacc = None

        self.fwd_noise += (dt_ms / 800.0) * (-self.fwd_noise) + math.sqrt(2.0 * dt_ms / 800.0) * float(self.rng.standard_normal())
        walking = (self.state == "walk") and (self.avoid is None) and (not on_food)
        pulses = {}
        if walking:
            pulses["fwd"] = 4.2 * max(0.3, 1.0 + 0.25 * self.fwd_noise + 0.25 * arousal)
        if self.avoid is not None and self.avoid["t"] < 350.0:
            pulses["back"] = 14.0
        if self.state == "groom" and self.avoid is None:
            pulses["groom"] = 10.0
        if self.sacc is not None:
            pulses["turnL" if self.sacc["dir"] > 0 else "turnR"] = 7.0
        if t < self.takeoff_until:
            pulses["takeoff"] = 20.0
        brake = 6.0 if (self.state in ("stop", "groom") and self.avoid is None) else 0.0
        return pulses, brake


class NativeFlyInstance:
    def __init__(self, assets: SharedAssets, msg: dict):
        self.A = assets
        self.id = int(msg["id"])
        self.sex = msg.get("sex", "f")
        self.env = msg.get("env", {"arena": {"radius": 4.0, "wallHeight": 1.4, "segments": 32}, "food": [], "odors": [], "obstacles": [], "hazards": [], "light": {"sky": 1.0}})
        self.others = []
        self.mode = msg.get("mode", "descending")
        self.n_proxies = 0
        self.brain_tier = msg.get("brainTier", "bio_138k")

        # MuJoCo world
        pos = msg.get("pos", [0.0, 0.0, 0.132])
        yaw = float(msg.get("yaw", 0.0))
        xml, (px, py, pz, qw, qz) = build_world_xml(assets.fly_xml, self.env, pos, yaw, self.n_proxies)
        self.model, self.mjd = self._world(xml)
        self.mjd.qpos[0] = px; self.mjd.qpos[1] = py; self.mjd.qpos[2] = pz
        self.mjd.qpos[3] = qw; self.mjd.qpos[4] = 0.0; self.mjd.qpos[5] = 0.0; self.mjd.qpos[6] = qz
        mujoco.mj_forward(self.model, self.mjd)

        self.body_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i) or f"body_{i}" for i in range(self.model.nbody)]
        self.bid_thorax = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "thorax")
        self.bid_head = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "head")
        self.proxy_mocap = []
        for k in range(self.n_proxies):
            bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"proxy{k}")
            if bid >= 0:
                self.proxy_mocap.append(int(self.model.body_mocapid[bid]))
        self.act_map = {}
        for i in range(self.model.nu):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if nm: self.act_map[nm] = i

        # Head-frame eye ray directions
        Rh = self.mjd.xmat[self.bid_head].reshape(3, 3)
        Rt = self.mjd.xmat[self.bid_thorax].reshape(3, 3)
        # d_head = Rh.T @ (Rt @ d_thorax)
        self.d_head = (self.A.fv_dirs_thorax @ Rt.T) @ Rh

        # Per-fly CUDA 165K LIF brain state (~7 MB VRAM)
        N = assets.N; p = assets.p
        self.dt = float(p.get("dt", 0.5))
        self.nslots = max(1, round(float(p.get("delay", 1.8)) / self.dt)) + 1
        self.head = 0
        self.rng = (101 + self.id * 7919) & 0xFFFFFFFF
        self.bg_mult = 1.0
        self.bg_acc = 0.0

        def buf(value=0., shape=N, dtype=np.float32):
            return Buffer(assets.cuda, np.full(shape, value, dtype))
        self.t_v = buf(float(p["vRest"]))
        self.t_gE, self.t_gI, self.t_ref = buf(), buf(), buf()
        self.t_tr, self.t_ad, self.t_res = buf(), buf(), buf(1.)
        self.t_bi = Buffer(assets.cuda, assets.bias_init)
        self.t_th = Buffer(assets.cuda, assets.thr_init)
        self.t_drv = buf()
        self.t_sc = buf(dtype=np.int32)
        self.t_ring = buf(shape=(self.nslots, N), dtype=np.int32)
        self.t_rc = buf(shape=self.nslots, dtype=np.int32)
        self.drive_cpu = np.zeros(N, dtype=np.float32)
        self.pending_upload = False
        self.driven_idx_gpu = Buffer(assets.cuda, assets.base_driven_idx)
        self.n_driven = len(assets.base_driven_idx)
        self.fv_v = [Buffer(assets.cuda, assets.fv_bias) for _ in range(2)]
        self.fv_x = [[Buffer(assets.cuda, np.maximum(assets.fv_bias, 0.)) for _ in range(2)] for _ in range(2)]
        self.fv_lum = [buf(.5, assets.nCol) for _ in range(2)]
        self.lum = np.full(2 * assets.nCol, 0.5, dtype=np.float32)
        self.photo_adapt = np.full(len(assets.photo_idx), np.nan, dtype=np.float32)

        # Pre-packed ctypes scalars for zero-overhead CUDA kernel launch
        self.c_N = ctypes.c_int(N)
        self.c_dt = ctypes.c_float(self.dt)
        self.c_dtS = ctypes.c_float(self.dt * 0.001)
        self.c_vRest = ctypes.c_float(float(p.get("vRest", -52.0)))
        self.c_vThr = ctypes.c_float(float(p.get("vThresh", -45.0)))
        self.c_vRst = ctypes.c_float(float(p.get("vReset", -52.0)))
        self.c_tRef = ctypes.c_float(float(p.get("tRef", 3.682)))
        self.c_adInc = ctypes.c_float(float(p.get("adaptInc", 0.072)))
        self.c_depU = ctypes.c_float(float(p.get("depU", 0.0)))
        self.c_dE = ctypes.c_float(math.exp(-self.dt / float(p.get("tauSyn", 5.0))))
        self.c_dTr = ctypes.c_float(math.exp(-self.dt / float(p["traceTau"])))
        self.c_dA = ctypes.c_float(math.exp(-self.dt / float(p["adaptTau"])))
        self.c_kRec = ctypes.c_float(self.dt / float(p["depTau"]))
        self.c_kM = ctypes.c_float(self.dt / float(p.get("tauM", 20.0)))
        eExc = float(p.get("eExc", 0.0)); eInh = float(p.get("eInh", -69.079)); vR = float(p.get("vRest", -52.0))
        self.c_eExc = ctypes.c_float(eExc); self.c_eInh = ctypes.c_float(eInh)
        self.c_cE = ctypes.c_float(1.0 / (eExc - vR)); self.c_cI = ctypes.c_float(1.0 / (vR - eInh))
        self.bg_rate_base = float(p.get("bgRate", 0.35))
        self.c_bgAmp = ctypes.c_float(float(p.get("bgAmp", 0.5)))

        # Simulation state
        self.t = 0.0  # sim ms
        self.energy = 0.90
        self.health = 1.0
        self.alive = True
        self.eaten = 0.0
        self.food_eaten = [0.0] * len(self.env.get("food", []))
        self.dist = 0.0
        self.flights = 0
        self.jumps = 0
        self.flying = False
        self.flight_drive = 0.
        self.wing_power = 0.
        self.takeoff_pending = False
        self.held_pos = None
        self.phase = 0.0
        self.cmd = {"v": 0.0, "turn": 0.0, "groom": 0.0, "feed": 0.0}
        self.prev_pos = (px, py)
        self.prev_sc = np.zeros(N, dtype=np.int32)
        self.prev_sc_t = 0.0
        self.dn_rates = {"fwd": 0.0, "back": 0.0, "turnL": 0.0, "turnR": 0.0, "groom": 0.0, "escape": 0.0, "takeoff": 0.0, "mn9": 0.0, "flight": 0.0}
        self.last_meter_sc = np.zeros(N, dtype=np.int32)
        self.last_meter_t = 0.0
        self.manual_stim_idx = np.array([], dtype=np.int32)
        self.manual_stim_rate = 0.0
        self.silenced_idx = []
        self.sound_until = 0.0
        self.sound_rate = 0.0
        self.on_food = False
        self.food_odor = 0.

        # Descriptive only: a label must never gate the next motor command.
        self.bout_state = "rest"

        # Real Drosophila melanogaster physiological systems (bidirectionally coupled to 165K connectome!):
        # 1) Digestive & metabolic: crop -> midgut -> hemolymph trehalose -> fat body glycogen/lipids + Malpighian hydration
        # 2) Endocrine/hormonal: DILPs (insulin-like), AKH (glucagon-like), JH (juvenile hormone), 20E (ecdysone), OA, DA, 5-HT, sNPF
        # 3) Homeostatic sleep pressure (Process S, dFB) + circadian phase (Process C)
        self.physio = {
            "crop_fill": 0.45,
            "midgut_nutrients": 0.50,
            "trehalose": 0.78,
            "fat_body": 0.75,
            "hydration": 0.85,
            "dilps": 0.48,
            "akh": 0.25,
            "jh": 0.55,
            "ecdysone_20e": 0.35,
            "octopamine": 0.40,
            "dopamine": 0.45,
            "serotonin": 0.50,
            "snpf": 0.30,
            "sleep_pressure": 0.15,
            "sleeping": False,
        }

        # Biological aging ODE (ACTIVE BY DEFAULT from start!)
        self.age_days = float(msg.get("ageDays", 10.0))
        self.vitality = float(msg.get("vitality", 1.0))
        self.aging_speed = float(msg.get("agingSpeed", 1.0))
        self.diet_id = str(msg.get("dietId", "balanced"))
        self.rapamycin = float(msg.get("rapamycin", 0.0))
        self.resveratrol = float(msg.get("resveratrol", 0.0))
        self.metformin = float(msg.get("metformin", 0.0))
        self.pathway = {"dilps": 0.48, "inr": 0.46, "akt": 0.45, "ampk": 0.42, "mtorc1": 0.46, "s6k": 0.44, "foxo": 0.54, "autophagy": 0.52}

        # Gather mapped motor populations in the same GPU transfer as the DNs.
        self.labellar_geoms = [self.model.geom(f"labrum_{side}_lower_collision").id for side in SIDES]
        self.taste_feet = [(self.model.body(name).id, *cells) for name, cells in assets.taste_feet.items()]
        motor_groups = {"pump": assets.bodymap["feeding"], "wingPower": assets.bodymap["wing"]["power"]}
        self.dn_rates.update(dict.fromkeys(motor_groups, 0.))
        mouth_parts = ["rostrum", "haustellum", "labrum_left", "labrum_right"]
        muscles = [m for m in assets.bodymap["muscles"] if m["actuator"] in mouth_parts and m["idx"]]
        dn_all = set(assets.mn9_idx.tolist())
        for group in motor_groups.values():
            dn_all.update(group)
        for m in muscles:
            dn_all.update(m["idx"])
        for tup in assets.dn_idx.values():
            dn_all.update(tup[0].tolist())
        self.dn_all_np = np.array(sorted(dn_all), dtype=np.int32)
        self.intrinsic = IntrinsicBrainDrive(seed=101 + self.id * 7919)
        self.pulse_idx_gpu = Buffer(assets.cuda, assets.intrinsic_all_idx)
        self.pulse_de_cpu = np.zeros(len(assets.intrinsic_all_idx), dtype=np.float32)
        self.pulse_di_cpu = np.zeros(len(assets.intrinsic_all_idx), dtype=np.float32)
        self.pulse_de_gpu = Buffer(assets.cuda, self.pulse_de_cpu)
        self.pulse_di_gpu = Buffer(assets.cuda, self.pulse_di_cpu)
        self.has_intrinsic_pulse = False
        self.pulse_args = mkargs(ctypes.c_int(len(assets.intrinsic_all_idx)),
                                 self.pulse_idx_gpu.ptr, self.pulse_de_gpu.ptr, self.pulse_di_gpu.ptr,
                                 self.t_gE.ptr, self.t_gI.ptr)
        self.dn_all_gpu = Buffer(assets.cuda, self.dn_all_np)
        self.dn_counts = Buffer(assets.cuda, np.zeros_like(self.dn_all_np))
        self.dn_args = mkargs(ctypes.c_int(len(self.dn_all_np)), self.dn_all_gpu.ptr,
                              self.t_sc.ptr, self.dn_counts.ptr)
        self.dn_map = {int(n): k for k, n in enumerate(self.dn_all_np)}
        self.dn_prev_sc = np.zeros(len(self.dn_all_np), dtype=np.int32)
        self.dn_local = {}
        for role, (ai, aw, li, lw, ri, rw) in assets.dn_idx.items():
            self.dn_local[role] = (
                np.array([self.dn_map[int(x)] for x in ai], dtype=np.int32), aw,
                np.array([self.dn_map[int(x)] for x in li], dtype=np.int32), lw,
                np.array([self.dn_map[int(x)] for x in ri], dtype=np.int32), rw,
            )
        self.mn9_local = np.array([self.dn_map[int(x)] for x in assets.mn9_idx], dtype=np.int32)
        # A fixed matrix implements weighted population means.
        self.rate_matrix = np.zeros((len(self.dn_rates), len(self.dn_all_np)), np.float32)
        for row, (role, side) in enumerate([("forward",0), ("backward",0), ("turn",2), ("turn",4),
                                          ("groom",0), ("escape",0), ("takeoff",0), ("mn9",0), ("flight",0)]):
            if role == "mn9":
                self.rate_matrix[row,self.mn9_local] = 1. / max(1,len(self.mn9_local))
            else:
                ids, weights = self.dn_local[role][side:side+2]
                if ids.size:
                    self.rate_matrix[row, ids] = weights / weights.sum()
        for role, indices in motor_groups.items():
            if indices:
                self.rate_matrix[list(self.dn_rates).index(role), [self.dn_map[i] for i in indices]] = 1. / len(indices)
        # Project opposing proboscis motor groups to their actual MuJoCo controls.
        # Same bodymap directions and 17 Hz half activation as src/sim/motor.js.
        self.mouth_ids = np.array([self.act_map[key] for key in mouth_parts])
        self.mouth_range = self.model.actuator_ctrlrange[self.mouth_ids].copy()
        self.mouth_mean = np.zeros((len(muscles), len(dn_all)), np.float32)
        self.mouth_gain = np.zeros((len(mouth_parts), len(muscles)), np.float32)
        self.mouth_rates = np.zeros(len(muscles), np.float32)
        for j, m in enumerate(muscles):
            self.mouth_mean[j, [self.dn_map[i] for i in m["idx"]]] = 1. / len(m["idx"])
            k = mouth_parts.index(m["actuator"])
            self.mouth_gain[k, j] = self.mouth_range[k, int(m["dir"] > 0)]
        self.apply_brain_tier(self.brain_tier)
        for _mouth_act in ("rostrum", "haustellum"):
            _maid = self.act_map.get(_mouth_act)
            if _maid is not None:
                self.model.actuator_forcerange[_maid] = [-0.01, 0.01]
                self.model.actuator_gainprm[_maid, 0] = 0.01
                self.model.actuator_biasprm[_maid, 1] = -0.01
        self._cache_fast_ids()
        self._apply_standing_pose()
        self._prepare_kernels()
        self.turn_filtered = 0.0
        self.turn_base = 0.0
        self.takeoff_base = 20.0
        self.wall_turn = 0.

    def _cache_fast_ids(self):
        self._bid_ant = {
            sd: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "antenna_" + sd)
            for sd in ("left", "right")
        }
        self._bid_claw = {
            sd: mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "claw_T1_" + sd)
            for sd in ("left", "right")
        }
        wids = set()
        for gid in range(self.model.ngeom):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
            if nm.startswith("wall"):
                wids.add(gid)
        self._wall_geom_ids = frozenset(wids)
        g = self.A.gait
        gait_entries = []
        claw_entries = []
        for leg in LEGS:
            for sd in SIDES:
                key = f"{leg}_{sd}"
                ph_off = PHASE[key]
                is_left = (sd == "left")
                for j in g["joints"]:
                    aid = self.act_map.get(f"{j}_{key}")
                    if aid is not None:
                        lo, hi = float(self.model.actuator_ctrlrange[aid][0]), float(self.model.actuator_ctrlrange[aid][1])
                        off, a1, p1, a2, p2 = g["params"][leg][j]
                        gait_entries.append((aid, lo, hi, off, a1, p1, a2, p2, j == "coxa", is_left, ph_off))
                caid = self.act_map.get(f"adhere_claw_{key}")
                if caid is not None:
                    lo, hi = float(self.model.actuator_ctrlrange[caid][0]), float(self.model.actuator_ctrlrange[caid][1])
                    claw_entries.append((caid, lo, hi, ph_off))
        self._gait_entries = tuple(gait_entries)
        self._claw_entries = tuple(claw_entries)

    def _apply_standing_pose(self):
        g = self.A.gait
        for leg in LEGS:
            for sd in SIDES:
                key = f"{leg}_{sd}"
                for j in g["joints"]:
                    off = g["params"][leg][j][0]
                    aid = self.act_map.get(f"{j}_{key}")
                    if aid is not None: self.mjd.ctrl[aid] = off
                aid = self.act_map.get(f"adhere_claw_{key}")
                if aid is not None: self.mjd.ctrl[aid] = 0.95

    def apply_brain_tier(self, tier):
        self.brain_tier = tier or "bio_138k"
        self.ctx_n = 0
        self.ctx_v = None
        self.ctx_ref = None
        self.ctx_sp = Buffer(self.A.cuda, np.zeros(1, np.int32))
        self.ctx_rate_hz = 0.0
        self.llm_drives = {"oa_bias": 0.0, "groom_bias": 0.0, "court_bias": 0.0}
        self.llm_goal = "explore"
        self.llm_thought = ""
        if self.brain_tier == "sentient_1m":
            self.ctx_n = 835000
            self.bg_mult = 1.15
        elif self.brain_tier == "mega_5m":
            self.ctx_n = 4835000
            self.bg_mult = 1.20
        elif self.brain_tier == "hybrid_llm":
            self.ctx_n = 835000
            self.bg_mult = 1.10
        else:
            self.ctx_n = 0
            self.bg_mult = 1.0
        if self.ctx_n > 0:
            self.ctx_v = Buffer(self.A.cuda, np.full(self.ctx_n, -65., np.float32))
            self.ctx_ref = Buffer(self.A.cuda, np.zeros(self.ctx_n, np.float32))
        self.total_neurons = self.A.N + self.ctx_n

    def encode_neural_packet(self):
        return {
            "tier": self.brain_tier,
            "total_neurons": int(getattr(self, "total_neurons", self.A.N)),
            "cortex_hz": round(float(getattr(self, "ctx_rate_hz", 0.0)), 2),
            "dn_fwd_hz": round(self.dn_rates["fwd"], 1),
            "dn_turnL_hz": round(self.dn_rates["turnL"], 1),
            "dn_turnR_hz": round(self.dn_rates["turnR"], 1),
            "dn_groom_hz": round(self.dn_rates["groom"], 1),
            "mn9_feed_hz": round(self.dn_rates["mn9"], 1),
            "energy": round(self.energy, 3),
            "on_food": bool(self.on_food),
            "physio": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.physio.items()},
            "behavior": self.behavior_label(),
        }

    def step_cortex_and_llm(self, dt_ms=8.0):
        if self.ctx_n <= 0 or self.ctx_v is None:
            self.ctx_rate_hz = 0.0
            return
        A = self.A
        sensory_drive = 12.5 + 6.0 * clamp01(1.0 - self.energy) + 0.05 * self.dn_rates["fwd"]
        recur_in = min(8.0, self.ctx_rate_hz * 0.15)
        self.ctx_sp.clear()
        self.rng = ((self.rng ^ ((self.rng << 13) & 0xFFFFFFFF)) & 0xFFFFFFFF)
        c_C = ctypes.c_int(self.ctx_n)
        p_cv = ctypes.c_uint64(self.ctx_v.data_ptr()); p_cr = ctypes.c_uint64(self.ctx_ref.data_ptr())
        p_cs = ctypes.c_uint64(self.ctx_sp.data_ptr())
        a_ctx = mkargs(c_C, p_cv, p_cr, p_cs, ctypes.c_float(sensory_drive), ctypes.c_float(recur_in), ctypes.c_uint32(self.rng))
        A.cuda.cuLaunchKernel(A.fn_ctx, (self.ctx_n + 255) // 256, 1, 1, 256, 1, 1, 0, None, a_ctx, None)
        sp_cnt = int(self.ctx_sp.read()[0])
        self.ctx_rate_hz = (sp_cnt / max(1, self.ctx_n)) * (1000.0 / max(1.0, dt_ms))
        ctx_gain = min(1.8, 0.35 + self.ctx_rate_hz * 0.04) * (1.45 if self.brain_tier == "mega_5m" else 1.0)
        if len(A.oa_idx):
            self.drive_cpu[A.oa_idx] = np.minimum(140.0, self.drive_cpu[A.oa_idx] * (1.0 + 0.35 * ctx_gain))
        if self.brain_tier == "hybrid_llm":
            try:
                import flymind_service as fms
                with fms.WORLD.lock:
                    sp_obj = next((s for s in fms.WORLD.specimens.values() if s.brain_tier == "hybrid_llm" and s.alive), None)
                    if sp_obj:
                        self.llm_goal = sp_obj.llm_goal or "explore"
                        self.llm_thought = sp_obj.llm_thought or ""
            except Exception:
                pass
            g = self.llm_goal; d = self.llm_drives
            if g == "feed" or d["oa_bias"] > 0:
                if len(A.oa_idx): self.drive_cpu[A.oa_idx] = np.maximum(self.drive_cpu[A.oa_idx], 75.0 + d["oa_bias"])
            if g == "groom" or d["groom_bias"] > 0:
                gr_i = A.dn_idx["groom"][0]
                if len(gr_i): self.drive_cpu[gr_i] = np.maximum(self.drive_cpu[gr_i], 55.0 + d["groom_bias"])
            if g == "court" or d["court_bias"] > 0:
                cp_i = A.dn_idx["courtP"][0]
                if len(cp_i): self.drive_cpu[cp_i] = np.maximum(self.drive_cpu[cp_i], 60.0 + d["court_bias"])

    def teleport(self, x, y, z):
        self.prev_pos = (x, y)
        self.mjd.qpos[0] = x; self.mjd.qpos[1] = y; self.mjd.qpos[2] = z
        q0, q3 = self.mjd.qpos[3], self.mjd.qpos[6]
        n = math.hypot(q0, q3) or 1.0
        self.mjd.qpos[3] = q0 / n; self.mjd.qpos[4] = 0.0; self.mjd.qpos[5] = 0.0; self.mjd.qpos[6] = q3 / n
        self.mjd.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.mjd)

    @staticmethod
    def _world(xml):
        model = mujoco.MjModel.from_xml_string(xml)
        # One articulated animal per world. Avoid building independent constraint islands.
        model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ISLAND
        model.opt.timestep = 1. / 1500.
        model.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        model.opt.solver = mujoco.mjtSolver.mjSOL_PGS
        model.opt.iterations = 25
        model.opt.noslip_iterations = 0
        return model, mujoco.MjData(model)

    def set_proxies(self, others):
        # A solitary fly needs no placeholder bodies. Grow at a motor boundary
        # only when a new peer appears. The neural, endocrine and motor state
        # and all generalized coordinates survive a collision-world resize.
        if len(others) > self.n_proxies or (not others and self.n_proxies):
            count = len(others)
            xml, _ = build_world_xml(self.A.fly_xml, self.env, (0,0), 0., count)
            model, data = self._world(xml)
            data.time = self.mjd.time
            for name in ("qpos", "qvel", "ctrl", "act", "qacc_warmstart", "qfrc_applied"):
                getattr(data, name)[:] = getattr(self.mjd, name)
            data.xfrc_applied[:len(self.body_names)] = self.mjd.xfrc_applied[:len(self.body_names)]
            self.n_proxies = count
            self._cache_fast_ids()
            self.proxy_mocap = [int(model.body(f"proxy{k}").mocapid[0]) for k in range(count)]
            self.model, self.mjd = model, data
            mujoco.mj_forward(model, data)
        self.others = others
        for k, mid in enumerate(self.proxy_mocap):
            if k < len(others):
                o = others[k]
                self.mjd.mocap_pos[mid] = [o["x"], o["y"], o.get("z", 0.13)]
                yw = o.get("yaw", 0.0)
                self.mjd.mocap_quat[mid] = [math.cos(yw * 0.5), 0.0, 0.0, math.sin(yw * 0.5)]
            else:
                self.mjd.mocap_pos[mid] = [50.0 + k, 50.0, -5.0]

    def wing_poses(self):
        return flight.wing_poses(self, WING_CYCLE)

    def _prepare_kernels(self):
        A = self.A
        N = A.N
        p_ip = ctypes.c_uint64(A.t_ip.data_ptr()); p_ix = ctypes.c_uint64(A.t_ix.data_ptr())
        p_w = ctypes.c_uint64(A.t_w.data_ptr()); p_sg = ctypes.c_uint64(A.t_sg.data_ptr())
        p_v = ctypes.c_uint64(self.t_v.data_ptr()); p_gE = ctypes.c_uint64(self.t_gE.data_ptr()); p_gI = ctypes.c_uint64(self.t_gI.data_ptr())
        p_ref = ctypes.c_uint64(self.t_ref.data_ptr()); p_tr = ctypes.c_uint64(self.t_tr.data_ptr()); p_ad = ctypes.c_uint64(self.t_ad.data_ptr())
        p_res = ctypes.c_uint64(self.t_res.data_ptr()); p_bi = ctypes.c_uint64(self.t_bi.data_ptr()); p_th = ctypes.c_uint64(self.t_th.data_ptr())
        p_sc = ctypes.c_uint64(self.t_sc.data_ptr()); p_drv = ctypes.c_uint64(self.t_drv.data_ptr())
        p_di = ctypes.c_uint64(self.driven_idx_gpu.data_ptr())
        c_nDrv = ctypes.c_int(self.n_driven)
        gx_mem = (N + 255) // 256
        gx_drv = max(1, min(64, (self.n_driven + 63) // 64))

        self._ops = []
        self._gx_drv, self._gx_mem = gx_drv, gx_mem
        self._n_bg, self._seed = ctypes.c_int(), ctypes.c_uint32()
        for head in range(self.nslots):
            slot = (head + self.nslots - 1) % self.nslots
            p_rh = ctypes.c_uint64(self.t_ring.data_ptr() + head * N * 4)
            p_rch = ctypes.c_uint64(self.t_rc.data_ptr() + head * 4)
            p_rs = ctypes.c_uint64(self.t_ring.data_ptr() + slot * N * 4)
            p_rcs = ctypes.c_uint64(self.t_rc.data_ptr() + slot * 4)

            c_nBg, c_rng = self._n_bg, self._seed
            a_del = mkargs(p_rch, p_rh, p_ip, p_ix, p_w, p_sg, p_res, p_gE, p_gI, self.c_depU)
            a_drv = mkargs(self.c_N, c_nDrv, p_di, p_drv, p_v, p_ref, p_tr, p_ad, p_gE, p_sc, p_rs, p_rcs, c_nBg, self.c_bgAmp, self.c_dt, self.c_dtS, self.c_vRst, self.c_tRef, self.c_adInc, c_rng)
            a_mem = mkargs(self.c_N, p_v, p_gE, p_gI, p_ref, p_tr, p_ad, p_res, p_bi, p_th, p_sc, p_rs, p_rcs, p_rch, self.c_dt, self.c_vRest, self.c_vThr, self.c_vRst, self.c_tRef, self.c_adInc, self.c_depU, self.c_dE, self.c_dTr, self.c_dA, self.c_kRec, self.c_kM, self.c_eExc, self.c_eInh, self.c_cE, self.c_cI)

            self._ops.append((a_del, a_drv, a_mem))

    def step_brain_gpu(self, n_substeps=2):
        if self.pending_upload:
            self.t_drv.upload(self.drive_cpu)
            self.pending_upload = False
        A, launch = self.A, self.A.cuda.cuLaunchKernel
        for _ in range(n_substeps):
            self.bg_acc += self.bg_rate_base * self.bg_mult * A.N * (self.dt * 0.001)
            self._n_bg.value = int(self.bg_acc)
            self.bg_acc -= self._n_bg.value
            v = self.rng
            v ^= (v << 13) & 0xFFFFFFFF
            v ^= v >> 17
            self.rng = v ^ ((v << 5) & 0xFFFFFFFF)
            self._seed.value = self.rng
            a_del, a_drv, a_mem = self._ops[self.head]
            if ((A.transmission and launch(A.fn_del, 192, 1, 1, 128, 1, 1, 0, None, a_del, None)) or
                launch(A.fn_drv, self._gx_drv, 1, 1, 64, 1, 1, 0, None, a_drv, None) or
                (self.has_intrinsic_pulse and launch(A.fn_pulse, (len(A.intrinsic_all_idx)+63)//64, 1, 1, 64, 1, 1, 0, None, self.pulse_args, None)) or
                launch(A.fn_mem, self._gx_mem, 1, 1, 256, 1, 1, 0, None, a_mem, None)):
                raise RuntimeError("CUDA LIF launch failed")
            self.head = (self.head + 1) % self.nslots

    def step_vision_20ms(self, view=None):
        """Vectorized NumPy analytic raycaster (with opaque high-contrast Petri dish wall) + CUDA FlyVis."""
        A = self.A
        if view is None:
            view = self.snapshot_eye()
        Rh, (ox, oy, oz) = view
        dirs = self.d_head @ Rh.T  # (1442, 3)
        dx, dy, dz = dirs[:, 0], dirs[:, 1], dirs[:, 2]

        arena = self.env.get("arena", {})
        R = float(arena.get("radius", 4.0))
        H = float(arena.get("wallHeight", 1.4))
        sky = float(self.env.get("light", {}).get("sky", 1.0))
        R2 = R * R
        o2 = ox * ox + oy * oy

        tBest = np.full(len(dx), 1e9, dtype=np.float32)
        alb = np.full(len(dx), -1.0, dtype=np.float32)

        # 1. Floor (z = 0)
        m_fl = dz < -1e-5
        tf = np.where(m_fl, -oz / np.where(m_fl, dz, -1.0), 1e9)
        hx = ox + dx * tf; hy = oy + dy * tf
        hit_fl = m_fl & (tf > 0) & (tf < tBest) & ((hx * hx + hy * hy) <= R2)
        if np.any(hit_fl):
            tBest = np.where(hit_fl, tf, tBest)
            hx = np.where(hit_fl, hx, 0.0); hy = np.where(hit_fl, hy, 0.0)
            chk = ((np.floor(hx / 0.4).astype(np.int32) + np.floor(hy / 0.4).astype(np.int32)) & 1).astype(np.float32)
            fl_alb = 0.42 + 0.16 * chk
            for f in self.env.get("food", []):
                fx = hx - f["x"]; fy = hy - f["y"]
                fl_alb = np.where((fx * fx + fy * fy) < f["r"] * f["r"], 0.90, fl_alb)
            alb = np.where(hit_fl, fl_alb, alb)

        # 2. Opaque high-contrast circular Petri dish wall (r = R, 0 <= z <= H)
        a = dx * dx + dy * dy
        b = 2.0 * (ox * dx + oy * dy)
        disc = b * b - 4.0 * a * (o2 - R2)
        m_w = (a > 1e-8) & (disc >= 0.0)
        tw = np.where(m_w, (-b + np.sqrt(np.maximum(disc, 0.0))) / np.where(m_w, 2.0 * a, 1.0), 1e9)
        wz = oz + dz * tw
        hit_w = m_w & (tw > 0) & (tw < tBest) & (wz >= 0.0) & (wz <= H)
        if np.any(hit_w):
            tBest = np.where(hit_w, tw, tBest)
            ang = np.arctan2(oy + dy * tw, ox + dx * tw)
            stripe = (np.floor(ang / (math.pi / 12.0)).astype(np.int32) & 1).astype(np.float32)
            # High-contrast opaque wall: 0.08 dark slate / 0.80 bright matte panel
            alb = np.where(hit_w, 0.08 + 0.72 * stripe, alb)

        # 3. Threat sphere
        th = self.env.get("threat")
        if th:
            tx = ox - th["x"]; ty = oy - th["y"]; tz = oz - th["z"]
            bt = tx * dx + ty * dy + tz * dz
            ct = tx * tx + ty * ty + tz * tz - 0.1225
            dt_ = bt * bt - ct
            m_t = dt_ >= 0
            tt = np.where(m_t, -bt - np.sqrt(np.maximum(dt_, 0.0)), 1e9)
            hit_t = m_t & (tt > 0) & (tt < tBest)
            tBest = np.where(hit_t, tt, tBest)
            alb = np.where(hit_t, 0.03, alb)

        # 4. Other flies
        for of in self.others:
            tx = ox - of["x"]; ty = oy - of["y"]; tz = oz - of.get("z", 0.13)
            bf = tx * dx + ty * dy + tz * dz
            cf = tx * tx + ty * ty + tz * tz - 0.0324
            df = bf * bf - cf
            m_f = df >= 0
            tff = np.where(m_f, -bf - np.sqrt(np.maximum(df, 0.0)), 1e9)
            hit_f = m_f & (tff > 0) & (tff < tBest)
            tBest = np.where(hit_f, tff, tBest)
            alb = np.where(hit_f, 0.08, alb)

        L = np.where(alb < 0.0, sky * (0.35 + 0.65 * np.maximum(0.0, dz)), sky * alb)
        self.lum = np.clip(L, 0.0, 1.0).astype(np.float32)

        # Submit both eyes before reading either result.
        for side, (prev, out) in enumerate(self.fv_x):
            self.fv_lum[side].upload(self.lum[side*A.nCol:(side+1)*A.nCol])
            A.eye_step(self.fv_v[side], prev, out, self.fv_lum[side])
            self.fv_x[side].reverse()

        # Map FlyVis optic-lobe outputs + photoreceptors to connectome sensory drive
        gain = 60.0
        for s in range(2):
            v_eye = self.fv_v[s].read()
            neu, nod = A.fv_pairs[s]
            diff = v_eye[nod] - A.rest_for_eye[s]
            rates = np.where(diff > 0.02, np.minimum(200.0, gain * diff), 0.0).astype(np.float32)
            self.drive_cpu[neu] = rates

        # Contrast-adapting photoreceptors
        ka = min(1.0, 20.0 / 300.0)
        ll = np.log(1e-3 + self.lum[A.photo_col])
        nan_m = np.isnan(self.photo_adapt)
        self.photo_adapt = np.where(nan_m, ll, self.photo_adapt + ka * (ll - self.photo_adapt))
        ph_rates = np.clip(40.0 + 90.0 * (ll - self.photo_adapt), 0.0, 250.0).astype(np.float32)
        self.drive_cpu[A.photo_idx] = ph_rates

    def snapshot_eye(self):
        return self.mjd.xmat[self.bid_head].reshape(3, 3).copy(), self.mjd.xpos[self.bid_head].copy()

    def gather_motor(self):
        checked(self.A.cuda.cuLaunchKernel(self.A.fn_gather, (len(self.dn_all_np)+127)//128,1,1,128,1,1,0,None,self.dn_args,None))
        return self.dn_counts.read()

    def update_senses_and_motor_4ms(self, dt_ms=4.0, sc_dn=None):
        A = self.A
        tx, ty, tz = self.mjd.xpos[self.bid_thorax]
        Rt = self.mjd.xmat[self.bid_thorax].reshape(3, 3)
        yaw = math.atan2(Rt[1, 0], Rt[0, 0])

        # 1. Antennae smell (L/R stereo plume + AL_NORM=600)
        ant_off = 0.05
        axL = tx + math.cos(yaw) * 0.10 - math.sin(yaw) * ant_off
        ayL = ty + math.sin(yaw) * 0.10 + math.cos(yaw) * ant_off
        axR = tx + math.cos(yaw) * 0.10 + math.sin(yaw) * ant_off
        ayR = ty + math.sin(yaw) * 0.10 - math.cos(yaw) * ant_off

        odor_L = {}; odor_R = {}
        self.food_odor = 0.
        for od in self.env.get("odors", []):
            prof = ODORANTS.get(od.get("odor", "vinegar"), ODORANTS["vinegar"])
            sig2 = 2.0 * (float(od.get("sigma", 1.4)) ** 2)
            st = float(od.get("strength", 1.0))
            cL = st * math.exp(-((axL - od["x"])**2 + (ayL - od["y"])**2) / sig2)
            cR = st * math.exp(-((axR - od["x"])**2 + (ayR - od["y"])**2) / sig2)
            if od.get("odor", "vinegar") in ("vinegar", "banana"):
                self.food_odor = max(self.food_odor, .5 * (cL + cR))
            for gl, w in prof.items():
                odor_L[gl] = odor_L.get(gl, 0.0) + cL * w
                odor_R[gl] = odor_R.get(gl, 0.0) + cR * w
        # Other flies pheromone
        for of in self.others:
            cL = 0.9 * math.exp(-((axL - of["x"])**2 + (ayL - of["y"])**2) / (2 * 0.28**2))
            cR = 0.9 * math.exp(-((axR - of["x"])**2 + (ayR - of["y"])**2) / (2 * 0.28**2))
            for gl, w in ODORANTS["pheromone"].items():
                odor_L[gl] = odor_L.get(gl, 0.0) + cL * w
                odor_R[gl] = odor_R.get(gl, 0.0) + cR * w

        self.drive_cpu[A.all_orn] = 6.
        for gl, concentration in odor_L.items():
            pair = A.odor_sensors.get(gl)
            if pair is None: continue
            self.drive_cpu[pair["L"]] = 6. + 180. * concentration / (.25 + concentration)
            self.drive_cpu[pair["R"]] = 6. + 180. * odor_R[gl] / (.25 + odor_R[gl])

        # 2. Taste (sugar/water/bitter on food dishes) + hunger gain
        hunger = clamp01(0.55 * (1.0 - self.physio['trehalose']) + 0.45 * self.physio['snpf'])
        mouth_patch = None
        self.on_food = False
        foods = self.env.get("food", [])
        if len(self.food_eaten) != len(foods):
            self.food_eaten = [0.0] * len(foods)
        # A tarsal receptor samples its own foot. Labellar and pump signals
        # require the mouth at the substrate, not merely a nearby thorax.
        self.drive_cpu[A.taste_sugar_leg] = 0.
        self.drive_cpu[A.taste_bitter_leg] = 0.
        self.drive_cpu[A.taste_sugar_lab] = 0.
        self.drive_cpu[A.taste_water_lab] = 0.
        self.drive_cpu[A.taste_bitter_lab] = 0.
        for k, f in enumerate(foods):
            if f.get("amount", 0) <= 0: continue
            x, y, radius = f["x"], f["y"], f["r"]
            if tz > .4 or math.hypot(tx - x, ty - y) > radius + .45: continue
            sugar, water, bitter = (clamp01(f.get(name, 0.)) for name in ("sugar", "water", "bitter"))
            sugar_rate = 140. * sugar * (.5 + hunger)
            for bid, sugar_idx, bitter_idx in self.taste_feet:
                fx, fy, fz = self.mjd.xpos[bid]
                if fz < .025 and math.hypot(fx - x, fy - y) < radius:
                    self.on_food = True
                    self.drive_cpu[sugar_idx] = .85 * sugar_rate
                    self.drive_cpu[bitter_idx] = 180. * bitter
            # The labrum body origin is a joint. Sample the lowest point of
            # each labellar ellipsoid relative to the rendered meniscus.
            surface = .006 + .018 * max(.15, min(1., f["amount"] / 10.))
            for geom in self.labellar_geoms:
                mx, my, mz = self.mjd.geom_xpos[geom]
                if math.hypot(mx - x, my - y) >= radius: continue
                offset = self.model.geom_size[geom] * self.mjd.geom_xmat[geom, 6:9]
                if mz - math.sqrt(offset @ offset) >= surface + .065: continue
                self.on_food = True
                self.drive_cpu[A.taste_sugar_lab] = sugar_rate
                self.drive_cpu[A.taste_water_lab] = 110. * water
                self.drive_cpu[A.taste_bitter_lab] = 180. * bitter
                if sugar > .2 or water > .5:
                    mouth_patch = (k, sugar, water)
                break
        if len(A.oa_idx): self.drive_cpu[A.oa_idx] = 4.0 + 55.0 * self.physio['octopamine'] * (1.0 - 0.6 * self.physio['sleep_pressure'])

        # Sound pulse if triggered
        if self.t < self.sound_until and len(A.sound_idx):
            self.drive_cpu[A.sound_idx] = self.sound_rate
        elif len(A.sound_idx):
            self.drive_cpu[A.sound_idx] = 0.0

        # Manual optogenetics (OFF by default unless user explicitly clicks!)
        if len(self.manual_stim_idx):
            self.drive_cpu[self.manual_stim_idx] = self.manual_stim_rate
        # After the sound channel clears JO, so antennal touch is not erased.
        self.apply_wall_touch(tx, ty, yaw, Rt)
        if self.alive and self.held_pos is None and len(A.intrinsic_all_idx):
            R_arena = float(self.env.get("arena", {}).get("radius", 4.0))
            pitch_up = float(Rt[2, 0])
            near_rim = (R_arena - math.hypot(tx, ty)) < 0.45 or self.wall_touch["wallContacts"] > 0
            rearing = near_rim and (pitch_up > 0.45) and (not self.flying) and (not getattr(self, "righting", False))
            ahead_clear = None
            if self.flying:
                def _clr(ang):
                    return R_arena - math.hypot(tx + 0.9 * math.cos(ang), ty + 0.9 * math.sin(ang))
                ahead_clear = (_clr(yaw), _clr(yaw + 0.7), _clr(yaw - 0.7))
            arousal = clamp01(float(self.physio.get("octopamine", 0.35)))
            pulses, brake = self.intrinsic.update(dt_ms, arousal, self.wall_touch["ant"], rearing, self.flying, self.on_food, ahead_clear)
            self.pulse_de_cpu.fill(0.0)
            self.pulse_di_cpu.fill(0.0)
            any_pulse = False
            for k_name, mv in pulses.items():
                if mv > 0.0:
                    for nid in A.intrinsic_ix.get(k_name, ()):
                        self.pulse_de_cpu[A.intrinsic_pos[int(nid)]] += mv
                    any_pulse = True
            if brake > 0.0:
                for nid in A.intrinsic_ix.get("brake", ()):
                    self.pulse_di_cpu[A.intrinsic_pos[int(nid)]] -= brake
                any_pulse = True
            self.has_intrinsic_pulse = any_pulse
            if any_pulse:
                self.pulse_de_cpu *= self.dt
                self.pulse_di_cpu *= self.dt
                self.pulse_de_gpu.upload(self.pulse_de_cpu)
                self.pulse_di_gpu.upload(self.pulse_di_cpu)

        self.step_cortex_and_llm(dt_ms)
        self.pending_upload = True
        if sc_dn is None:
            sc_dn = self.gather_motor()
        dt_s = max(1e-3, (self.t - self.prev_sc_t) * 0.001)
        dsc = (sc_dn - self.dn_prev_sc).astype(np.float32) / dt_s
        self.dn_prev_sc = sc_dn
        self.prev_sc_t = self.t

        alpha = min(1.0, dt_ms / 40.0)
        for key, rate in zip(self.dn_rates, (self.rate_matrix @ dsc).tolist()):
            self.dn_rates[key] += alpha * (rate - self.dn_rates[key])

        self.mouth_rates += alpha * (self.mouth_mean @ dsc - self.mouth_rates)
        ctrl = self.mouth_gain @ -np.expm1((-math.log(2.) / 17.) * self.mouth_rates)
        self.mjd.ctrl[self.mouth_ids] = np.clip(ctrl, *self.mouth_range.T)
        pump = -math.expm1(-math.log(2.) * self.dn_rates["pump"] / 17.)
        feeding_now = (mouth_patch is not None and self.held_pos is None and self.alive
                       and not self.flying and not self.takeoff_pending
                       and self.dn_rates["mn9"] > 18. and ctrl[0] < -.4 and pump > .01)
        # Match the descending grooming population criterion in src/sim/motor.js.
        grooming = self.dn_rates["groom"] > max(20., 1.5 * self.dn_rates["fwd"])
        self.flight_drive += min(1., dt_ms / 200.) * (self.dn_rates["flight"] - self.flight_drive)
        self.wing_power += min(1., dt_ms / 200.) * (self.dn_rates["wingPower"] - self.wing_power)

        # Compute locomotor command from biological DNs (exact upstream Lulzx/fly-brain motor.js)
        fwd_r = self.dn_rates["fwd"]
        back_r = self.dn_rates["back"]
        net_r = fwd_r - 2.0 * back_r
        if net_r > 4.0:
            v_raw = -math.expm1(-(net_r - 4.0) / 12.0)
        elif back_r > 4.0:
            v_raw = -0.35 * (-math.expm1(-(back_r - 4.0) / 12.0))
        else:
            v_raw = 0.0
        delta = self.dn_rates["turnL"] - self.dn_rates["turnR"]
        self.turn_filtered += (delta - self.turn_filtered) * dt_ms / (50.0 if self.flying else 150.0)
        self.turn_base += (self.turn_filtered - self.turn_base) * dt_ms / 4000.0
        turn_raw = max(-0.6, min(0.6, (self.turn_filtered - self.turn_base) / 25.0))
        if max(self.dn_rates["turnL"], self.dn_rates["turnR"]) < 1.:
            turn_raw = 0.  # A residual adaptation offset cannot initiate a pivot.

        if not self.alive or self.held_pos is not None:
            v_cmd = 0.0; turn_cmd = 0.0
        elif feeding_now:
            v_cmd = 0.0; turn_cmd = turn_raw * 0.15
        elif grooming:
            v_cmd = 0.0; turn_cmd = turn_raw * 0.25
        else:
            v_cmd = max(-0.35, min(1.0, v_raw))
            turn_cmd = turn_raw

        # Blend the DN turn signal with the avoidance reflex near the rim.
        # Steering uses the heading relative to the outward normal, not a path.
        gap = self.env.get("arena", {}).get("radius", 4.) - math.hypot(tx, ty)
        if False and gap < 1.15 and not self.flying and v_cmd > 0.:  # scripted rim reflex off: brain and senses only
            outward = tx * math.cos(yaw) + ty * math.sin(yaw)
            if outward > -.3:
                if not self.wall_turn:
                    self.wall_turn = 1. if ty * math.cos(yaw) - tx * math.sin(yaw) < 0 else -1.
                gain = clamp01((1.15 - gap) / .60)
                turn_cmd += gain * (self.wall_turn * .58 - turn_cmd)
                # Leave room to plant the outer feet before a pivot. A late
                # hard stop can lever the body over the rim on a loaded leg.
                if outward > 0.: v_cmd *= clamp01((gap - .5) / .35)
            else:
                self.wall_turn = 0.
        else:
            self.wall_turn = 0.
        self.cmd = {"v": v_cmd, "turn": turn_cmd, "drive": self.dn_rates["fwd"], "back": self.dn_rates["back"],
                    "groom": float(grooming and not feeding_now), "feed": float(feeding_now),
                    "escape": self.dn_rates["escape"], "takeoff": self.dn_rates["takeoff"],
                    "flightDrive": self.flight_drive, "wingPower": self.wing_power}

        # Integrate physiology and distance for the airborne animal, too.
        self.takeoff_base += (self.dn_rates["takeoff"] - self.takeoff_base) * dt_ms / 3000.
        if self.takeoff_pending or (self.t > 1500 and not self.flying
                and self.dn_rates["takeoff"] > max(70., 3. * self.takeoff_base)):
            flight.start_flight(self)
        sugar_intake = water_intake = 0.
        if self.flying and flight.update_flight(self, dt_ms, turn_raw):
            self.cmd.update(turn=turn_raw, groom=0., feed=0.)
            amp, feeding_now = 1., False
            self.bout_state = "flight"
        else:
            amp = self._ground_gait(v_cmd, turn_cmd, dt_ms)
            self.bout_state = "feed" if feeding_now else "groom" if grooming else "walk" if amp > .05 else "rest"
            if feeding_now:
                k, sugar, water = mouth_patch
                dose = .00018 * dt_ms
                intake = min(foods[k]["amount"], dose * (.4 + .6 * hunger) * pump)
                self.eaten += intake
                self.food_eaten[k] += intake
                foods[k]["amount"] -= intake
                sugar_intake, water_intake = sugar * intake / dose, water * intake / dose
        step_d = math.hypot(tx - self.prev_pos[0], ty - self.prev_pos[1])
        if self.held_pos is None and step_d < 0.5: self.dist += step_d
        self.prev_pos = (tx, ty)
        self.step_physiology_ode(dt_ms, amp, sugar_intake, water_intake)
        self.step_aging(dt_ms * 0.001)
        if not self.alive and self.flying:
            flight.end_flight(self)

    def _ground_gait(self, v_cmd, turn_cmd, dt_ms):
        """Exact upstream Lulzx/fly-brain cpg.js + rightingReflex.js."""
        g = self.A.gait
        pivot = abs(v_cmd) < 0.1 and abs(turn_cmd) > 0.25
        amp = 0.55 if pivot else min(0.78, abs(v_cmd) * 1.5)
        freq = g["freq"] * (0.5 + 0.5 * min(1.0, 0.55 if pivot else abs(v_cmd)))
        if amp > 0.05:
            sgn = 1.0 if pivot else (1.0 if v_cmd >= 0 else -1.0)
            self.phase += sgn * 2.0 * math.pi * freq * dt_ms / 1000.0
        def _set_ctrl(name, val):
            aid = self.act_map.get(name)
            if aid is not None:
                lo, hi = self.model.actuator_ctrlrange[aid]
                self.mjd.ctrl[aid] = hi if val > hi else (lo if val < lo else val)
        ctrl = self.mjd.ctrl
        steer_l = (-0.7 if turn_cmd > 0 else 1.0) if pivot else max(-0.7, min(1.35, 1.0 - turn_cmd))
        steer_r = (-0.7 if turn_cmd <= 0 else 1.0) if pivot else max(-0.7, min(1.35, 1.0 + turn_cmd))
        phase = self.phase
        cos = math.cos
        for aid, lo, hi, off, a1, p1, a2, p2, is_coxa, is_left, ph_off in self._gait_entries:
            phi = phase + ph_off
            q = a1 * cos(phi + p1) + a2 * cos(2.0 * phi + p2)
            if is_coxa:
                q *= steer_l if is_left else steer_r
            val = amp * (off + q)
            ctrl[aid] = hi if val > hi else (lo if val < lo else val)
        two_pi = 2.0 * math.pi
        adh_phase = g["adhPhase"]
        duty_rad = two_pi * g["duty"]
        active_step = amp > 0.05
        for caid, lo, hi, ph_off in self._claw_entries:
            val = (1.0 if ((phase + ph_off + adh_phase) % two_pi) < duty_rad else 0.0) if active_step else 0.8
            ctrl[caid] = hi if val > hi else (lo if val < lo else val)

        # Exact upstream rightingReflex.js: inverted (up < -0.3 for >150 ms) -> wing push + leg flail -> 300 ms settle
        up = float(self.mjd.xmat[self.bid_thorax].reshape(3, 3)[2, 2])
        self.inverted_ms = (getattr(self, "inverted_ms", 0.0) + dt_ms) if up < -0.3 and not self.flying else 0.0
        if self.inverted_ms > 150.0 or (getattr(self, "righting", False) and up < 0.65):
            self.righting = True
            self.righting_ms = getattr(self, "righting_ms", 0.0) + dt_ms
            tt = self.t / 1000.0
            ws = "left" if (int(self.righting_ms // 500.0) % 2 == 0) else "right"
            other_ws = "right" if ws == "left" else "left"
            for axis in ("yaw", "roll", "pitch"):
                _set_ctrl(f"wing_{axis}_{other_ws}", 0.0)
            for leg in LEGS:
                for sd in SIDES:
                    key = f"{leg}_{sd}"
                    for jz in ("coxa_twist", "femur_twist", "tarsus", "tarsus2"):
                        _set_ctrl(f"{jz}_{key}", 0.0)
                    amp_r = 1.0 if sd == ws else 0.3
                    lph = 2.0 * math.pi * 6.0 * tt + (0.0 if key in ("T1_left", "T2_right", "T3_left") else math.pi)
                    for joint, value in (
                        ("coxa", amp_r * math.sin(lph)),
                        ("femur", amp_r * (0.5 + 0.5 * math.sin(lph))),
                        ("tibia", 0.5),
                    ):
                        aid = self.act_map.get(f"{joint}_{key}")
                        if aid is not None:
                            _set_ctrl(f"{joint}_{key}", value * self.model.actuator_ctrlrange[aid][1])
                    aid = self.act_map.get(f"coxa_abduct_{key}")
                    if aid is not None:
                        _set_ctrl(f"coxa_abduct_{key}", self.model.actuator_ctrlrange[aid][0] * 0.5 * (1.0 if sd == ws else 0.2))
                    _set_ctrl(f"adhere_claw_{key}", 1.0 if math.sin(lph) > 0 else 0.0)
            w = 0.5 + 0.5 * math.sin(2.0 * math.pi * 4.0 * tt)
            _set_ctrl(f"wing_yaw_{ws}", 1.0 * w)
            _set_ctrl(f"wing_roll_{ws}", -1.0 * w)
            _set_ctrl(f"wing_pitch_{ws}", -1.0 * w)
        elif getattr(self, "righting", False):
            self.righting = False
            self.righting_ms = 0.0
            self.recover_until = self.t + 300.0
            for sd_w in ("left", "right"):
                for axis in ("yaw", "roll", "pitch"):
                    _set_ctrl(f"wing_{axis}_{sd_w}", 0.0)
        if not getattr(self, "righting", False) and getattr(self, "recover_until", 0.0) > self.t:
            for leg in LEGS:
                for sd in SIDES:
                    for j in ("coxa", "coxa_abduct", "coxa_twist", "femur", "femur_twist", "tibia", "tarsus", "tarsus2"):
                        _set_ctrl(f"{j}_{leg}_{sd}", 0.0)
                    _set_ctrl(f"adhere_claw_{leg}_{sd}", 0.8)
        return amp

    def apply_wall_touch(self, tx, ty, yaw, Rt):
        """Antenna, front-leg and body touch of the arena wall enter the connectome.

        The browser engine already maps these contacts onto Johnston's organ,
        front-leg bristles and notum bristles. The native engine previously
        omitted them, so a wall contact never reached the biological brain.
        """
        A = self.A
        R = float(self.env.get("arena", {}).get("radius", 4.0))
        fx, fy = math.cos(yaw), math.sin(yaw)
        ant = {}
        front = {}
        clears = {}
        for side in ("left", "right"):
            bid = self._bid_ant[side]
            if bid < 0:
                ant[side] = False
                clears[side] = None
            else:
                ax, ay = float(self.mjd.xpos[bid, 0]), float(self.mjd.xpos[bid, 1])
                clears[side] = round(R - math.hypot(ax, ay), 3)
                ant[side] = (R - math.hypot(ax + 0.02 * fx, ay + 0.02 * fy)) < 0.08
            claw = self._bid_claw[side]
            if claw < 0:
                front[side] = ant[side]
            else:
                cx, cy = float(self.mjd.xpos[claw, 0]), float(self.mjd.xpos[claw, 1])
                front[side] = ant[side] or (R - math.hypot(cx, cy)) < 0.06
        body = {"left": False, "right": False}
        ncon = int(self.mjd.ncon)
        wall_contacts = 0
        wids = self._wall_geom_ids
        r10, r11 = float(Rt[1, 0]), float(Rt[1, 1])
        for c in range(ncon):
            con = self.mjd.contact[c]
            if int(con.geom1) in wids or int(con.geom2) in wids:
                wall_contacts += 1
                lat = r10 * (float(con.pos[0]) - tx) + r11 * (float(con.pos[1]) - ty)
                body["left" if lat > 0.0 else "right"] = True
        self.wall_touch = {"ant": ant, "front": front, "body": body, "ncon": ncon, "wallContacts": wall_contacts, "antClear": clears}
        for side in ("left", "right"):
            if len(A.touch_jo[side]):
                self.drive_cpu[A.touch_jo[side]] = 0.0
            if len(A.touch_leg[side]):
                self.drive_cpu[A.touch_leg[side]] = 0.0
            if len(A.touch_body[side]):
                self.drive_cpu[A.touch_body[side]] = 0.0
            if front[side]:
                if len(A.touch_jo[side]):
                    self.drive_cpu[A.touch_jo[side]] = 120.0
                if len(A.touch_leg[side]):
                    self.drive_cpu[A.touch_leg[side]] = 150.0
            if body[side] and len(A.touch_body[side]):
                self.drive_cpu[A.touch_body[side]] = 150.0

    def step_physiology_ode(self, dt_ms, amp, sugar_intake, water_intake):
        # Bidirectional Drosophila melanogaster digestion, endocrine, and sleep physiology ODE.
        ph = self.physio
        dt_s = dt_ms * 0.001
        # 1. Ingestion -> Crop -> Midgut -> Hemolymph Trehalose -> Fat Body
        feeding_now = sugar_intake > 0. or water_intake > 0.
        if sugar_intake:
            ph["crop_fill"] = clamp01(ph["crop_fill"] + 0.045 * dt_s * sugar_intake)
        if water_intake:
            ph["hydration"] = clamp01(ph["hydration"] + 0.06 * dt_s * water_intake)
        # Crop emptying into midgut (accelerated by low trehalose, slowed when midgut full)
        crop_to_gut = min(ph["crop_fill"], (0.012 + 0.015 * (1.0 - ph["trehalose"])) * dt_s)
        ph["crop_fill"] = clamp01(ph["crop_fill"] - crop_to_gut)
        ph["midgut_nutrients"] = clamp01(ph["midgut_nutrients"] + crop_to_gut * 0.95)
        # Midgut absorption into hemolymph trehalose
        gut_to_hemo = min(ph["midgut_nutrients"], 0.018 * dt_s)
        ph["midgut_nutrients"] = clamp01(ph["midgut_nutrients"] - gut_to_hemo)
        # Metabolic ATP/trehalose burn driven by real brain locomotor/flight output
        burn = (0.0012 + 0.0045 * amp + (0.014 if self.flying else 0.0)) * dt_s
        ph["trehalose"] = clamp01(ph["trehalose"] + gut_to_hemo * 1.15 - burn)
        # Fat body buffering (AKH mobilizes lipids/glycogen when trehalose low; DILPs store when high)
        if ph["trehalose"] < 0.45 and ph["fat_body"] > 0.05:
            mob = 0.008 * ph["akh"] * dt_s
            ph["fat_body"] = clamp01(ph["fat_body"] - mob)
            ph["trehalose"] = clamp01(ph["trehalose"] + mob * 0.9)
        elif ph["trehalose"] > 0.80:
            stor = 0.006 * ph["dilps"] * dt_s
            ph["trehalose"] = clamp01(ph["trehalose"] - stor)
            ph["fat_body"] = clamp01(ph["fat_body"] + stor * 0.85)
        ph["hydration"] = clamp01(ph["hydration"] - (0.0005 + 0.0015 * amp) * dt_s)
        # Sync canonical energy with hemolymph trehalose + fat body reserve
        self.energy = clamp01(0.65 * ph["trehalose"] + 0.35 * ph["fat_body"])

        # 2. Endocrine hormones (DILPs vs AKH, JH, 20E, OA, DA, 5-HT, sNPF)
        k = min(0.25, dt_s * 0.8)
        ph["dilps"] = clamp01(ph["dilps"] + k * (clamp01(0.15 + 0.85 * ph["trehalose"] * (0.5 + 0.5 * ph["crop_fill"])) - ph["dilps"]))
        ph["akh"] = clamp01(ph["akh"] + k * (clamp01(0.95 - 1.1 * ph["trehalose"]) - ph["akh"]))
        ph["snpf"] = clamp01(ph["snpf"] + k * (clamp01(0.10 + 0.80 * (1.0 - ph["trehalose"]) * (1.0 - 0.5 * ph["crop_fill"])) - ph["snpf"]))
        ph["serotonin"] = clamp01(ph["serotonin"] + k * (clamp01(0.25 + 0.65 * ph["crop_fill"] + 0.20 * ph["sleep_pressure"]) - ph["serotonin"]))
        ph["octopamine"] = clamp01(ph["octopamine"] + k * (clamp01(0.18 + 0.55 * ph["akh"] + 0.25 * (1.0 - ph["sleep_pressure"])) - ph["octopamine"]))
        ph["dopamine"] = clamp01(ph["dopamine"] + k * (clamp01(0.30 + 0.35 * (1.0 - ph["sleep_pressure"]) + (0.25 if feeding_now else 0.0)) - ph["dopamine"]))
        age_repro = clamp01(1.0 - max(0.0, (self.age_days - 35.0) / 35.0))
        ph["jh"] = clamp01(ph["jh"] + k * 0.2 * (clamp01(0.20 + 0.70 * ph["dilps"] * age_repro) - ph["jh"]))
        ph["ecdysone_20e"] = clamp01(ph["ecdysone_20e"] + k * 0.2 * (clamp01(0.15 + 0.55 * ph["jh"] * ph["fat_body"]) - ph["ecdysone_20e"]))

        # 3. Homeostatic sleep pressure (Process S): builds during waking locomotion, clears during rest/sleep
        if amp > 0.08 or self.flying:
            ph["sleep_pressure"] = clamp01(ph["sleep_pressure"] + (0.0022 + 0.003 * amp) * dt_s)
            ph["sleeping"] = False
        else:
            ph["sleep_pressure"] = clamp01(ph["sleep_pressure"] - 0.009 * dt_s)
            if ph["sleep_pressure"] > 0.68:
                ph["sleeping"] = True
            elif ph["sleep_pressure"] < 0.22:
                ph["sleeping"] = False

    def step_aging(self, dt_sim_sec):
        if not self.alive: return
        dt_days = (dt_sim_sec / 86400.0) * self.aging_speed
        self.age_days += dt_days
        diet = DIET_PRESETS.get(self.diet_id, DIET_PRESETS["balanced"])
        nutr = 0.30 + 0.70 * clamp01(self.energy)
        prot = diet["protein"] * nutr; carb = diet["carb"] * nutr; cal = diet["cal"] * nutr
        h = min(0.2, max(0.005, dt_days * 2.0 + 0.01))
        pw = self.pathway
        pw["dilps"] = clamp01(pw["dilps"] + h * 1.8 * (clamp01(0.12 + 0.52 * prot + 0.32 * carb + 0.14 * cal) - pw["dilps"]))
        pw["inr"] = clamp01(pw["inr"] + h * 2.0 * (clamp01(0.08 + 0.88 * pw["dilps"]) - pw["inr"]))
        pw["akt"] = clamp01(pw["akt"] + h * 2.2 * (clamp01(0.06 + 0.90 * pw["inr"]) - pw["akt"]))
        pw["ampk"] = clamp01(pw["ampk"] + h * 1.9 * (clamp01(0.20 + 0.45 * (1 - cal) + 0.35 * (1 - self.energy) + 0.42 * self.metformin + 0.25 * self.resveratrol) - pw["ampk"]))
        mtor_t = clamp01((0.10 + 0.85 * pw["akt"]) * (1 - 0.55 * pw["ampk"]) * (1 - 0.72 * self.rapamycin))
        pw["mtorc1"] = clamp01(pw["mtorc1"] + h * 2.0 * (mtor_t - pw["mtorc1"]))
        pw["s6k"] = clamp01(pw["s6k"] + h * 2.0 * (clamp01(0.05 + 0.92 * pw["mtorc1"]) - pw["s6k"]))
        foxo_t = clamp01(0.15 + 0.65 * (1 - pw["akt"]) + 0.35 * pw["ampk"] + 0.18 * self.resveratrol)
        pw["foxo"] = clamp01(pw["foxo"] + h * 1.6 * (foxo_t - pw["foxo"]))
        auto_t = clamp01(0.15 + 0.55 * pw["ampk"] + 0.40 * (1 - pw["mtorc1"]) + 0.20 * pw["foxo"])
        pw["autophagy"] = clamp01(pw["autophagy"] + h * 1.6 * (auto_t - pw["autophagy"]))
        wear = (0.011 + 0.018 * pw["mtorc1"] + 0.008 * pw["s6k"]) * (1.25 - 0.65 * pw["autophagy"] - 0.35 * pw["foxo"])
        age_f = 1.0 + (max(0.0, (self.age_days - 25.0) / 40.0) ** 1.6)
        self.vitality = clamp01(self.vitality - dt_days * wear * age_f)
        if self.vitality <= 0.001:
            self.alive = False; self.health = 0.0

    def step_physics_ms(self, n_ms):
        # 3 solver steps per 2 ms. The scheduler only issues 4 or 8 ms packets.
        assert n_ms in (4, 8)
        if self.held_pos is not None:
            self.mjd.time += .001 * n_ms
            self.teleport(*self.held_pos)
            return
        if self.flying:
            for _ in range(n_ms // 2):
                flight.flight_forces(self)
                mujoco.mj_step(self.model, self.mjd, nstep=3)
        elif getattr(self, "righting", False):
            self.model.opt.timestep = 0.0002
            mujoco.mj_step(self.model, self.mjd, nstep=n_ms * 5)
            self.model.opt.timestep = 1. / 1500.
        else:
            mujoco.mj_step(self.model, self.mjd, nstep=n_ms * 3 // 2)

    def behavior_label(self):
        if not self.alive: return "dead"
        if self.flying: return "flying"
        if self.cmd["feed"] > 0.5: return "feeding"
        if self.cmd["groom"] > 0.5: return "grooming"
        if abs(self.cmd["turn"]) > .25 and abs(self.cmd["v"]) < .1:
            return "turning left" if self.cmd["turn"] > 0 else "turning right"
        if self.cmd["v"] > 0.08:
            if self.cmd["turn"] > 0.25: return "turning left"
            if self.cmd["turn"] < -0.25: return "turning right"
            return "walking"
        if self.cmd["v"] < -0.05: return "backing"
        return "standing"

    def pose_msg(self):
        tx, ty, tz = self.mjd.xpos[self.bid_thorax]
        Rt = self.mjd.xmat[self.bid_thorax].reshape(3, 3)
        yaw = math.atan2(Rt[1, 0], Rt[0, 0])
        fe = self.food_eaten[:]
        self.food_eaten = [0.0] * len(fe)
        return {
            "bodyMs": round(self.mjd.time * 1000., 3), "type": "pose", "id": self.id, "t": round(self.t, 2),
            "xpos": self.mjd.xpos[:len(self.body_names)].astype(np.float32).ravel(),
            "xquat": self.mjd.xquat[:len(self.body_names)].astype(np.float32).ravel(),
            "cmd": self.cmd, "energy": round(self.energy, 4), "health": round(self.health, 4),
            "alive": self.alive, "eaten": round(self.eaten, 4), "takeoffPending": self.takeoff_pending,
            "mn9": round(self.dn_rates["mn9"], 2), "feeding": self.cmd["feed"] > 0.5,
            "heat": 0.0, "nSensory": self.n_driven, "foodEaten": fe,
            "behavior": self.behavior_label(), "drive": self.bout_state, "nm": None,
            "dnTurnL": round(float(self.dn_rates["turnL"]), 2), "dnTurnR": round(float(self.dn_rates["turnR"]), 2),
            "dnFwd": round(float(self.dn_rates["fwd"]), 2),
            "wallTouch": getattr(self, "wall_touch", None),
            "up": round(float(self.mjd.xmat[self.bid_thorax].reshape(3, 3)[2, 2]), 3), "righting": bool(getattr(self, "righting", False)), "invertedMs": round(float(getattr(self, "inverted_ms", 0.0)), 1),
            "flying": self.flying, "flights": self.flights, "dist": round(self.dist, 3), "jumps": self.jumps,
            "pos": [round(float(tx), 4), round(float(ty), 4), round(float(tz), 4)], "yaw": round(yaw, 4),
            "ageDays": round(self.age_days, 4), "vitality": round(self.vitality, 4), "pathway": self.pathway, "brainTier": self.brain_tier, "totalNeurons": int(getattr(self, "total_neurons", self.A.N)), "cortexRateHz": round(float(getattr(self, "ctx_rate_hz", 0.0)), 2), "llmGoal": getattr(self, "llm_goal", ""), "physio": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.physio.items()},
        }

    def activity_msg(self):
        sc = self.t_sc.read()
        dt_s = max(1e-3, (self.t - self.last_meter_t) * 0.001)
        dsc = (sc - self.last_meter_sc).astype(np.float32) / dt_s
        self.last_meter_sc = sc; self.last_meter_t = self.t
        groups = []
        for key, label, (a, L, R) in self.A.meter_groups:
            rL = float(dsc[L].mean()) if len(L) else (float(dsc[a].mean()) if len(a) else 0.0)
            rR = float(dsc[R].mean()) if len(R) else rL
            groups.append({"key": key, "L": round(rL, 2), "R": round(rR, 2)})
        # Downsample/quantize trace to uint8 (0..255) for ultra-fast transfer (165 KB vs 1.5 MB JSON)
        tr_u8 = np.clip(self.t_tr.read() * 255.0, 0, 255).astype(np.uint8)
        eyes = [self.lum[:self.A.nCol].tolist(), self.lum[self.A.nCol:].tolist()]
        return {"type": "activity", "id": self.id, "t": round(self.t, 2), "groups": groups, "eyes": eyes}, tr_u8


class NativeSimServer:
    def __init__(self, port=18485):
        self.port = port
        self.assets = SharedAssets()
        self.flies = {}  # id -> NativeFlyInstance
        self.running = False
        self.speed = 1.0
        self.clients = set()
        self.pool = ThreadPoolExecutor(max_workers=max(4, os.cpu_count() or 6))
        self.lock = threading.Lock()
        self.step_count = 0
        self.telemetry = {}
        self.external_pause = False
        self.owners = {}

    async def handle_client(self, ws):
        self.clients.add(ws)
        try:
            async for raw in ws:
                m = json.loads(raw)
                t = m.get("type")
                fid = m.get("id")
                if t == "init":
                    with self.lock:
                        f = NativeFlyInstance(self.assets, m)
                        self.flies[f.id] = f
                        self.owners[f.id] = ws
                    await ws.send(json.dumps({
                        "type": "ready", "id": f.id, "nbody": f.model.nbody,
                        "bodyNames": f.body_names, "wingPoses": f.wing_poses(),
                        "native": True,
                    }))
                    await ws.send(pose_json(f.pose_msg()))
                elif t == "remove":
                    with self.lock:
                        if self.owners.get(fid) is ws:
                            self.flies.pop(fid, None)
                            self.owners.pop(fid, None)
                elif t == "run":
                    self.running = True
                elif t == "pause":
                    self.running = False
                elif t == "speed":
                    v = float(m.get("speed", 1.0))
                    if math.isfinite(v) and v >= 0:
                        self.speed = v
                elif t == "env":
                    with self.lock:
                        targets = [self.flies[fid]] if fid in self.flies else list(self.flies.values())
                        for f in targets:
                            f.env.update(m.get("env", {}))
                elif t == "others":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f: f.set_proxies(m.get("others", []))
                elif t == "mode":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f: f.mode = m.get("mode", "descending")
                elif t == "brainTier":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f: f.apply_brain_tier(m.get("tier", "bio_138k"))
                elif t == "stimulate":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f:
                            idx = m.get("indices", [])
                            indices = np.asarray(idx, dtype=np.int32)
                            if indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= self.assets.N):
                                continue
                            f.drive_cpu[f.manual_stim_idx] = 0.
                            f.manual_stim_idx = indices
                            f.manual_stim_rate = float(m.get("rate", 0.0))
                            comb = np.union1d(self.assets.base_driven_idx, indices)
                            f.driven_idx_gpu = Buffer(self.assets.cuda, comb)
                            f.n_driven = len(comb)
                            f._prepare_kernels()
                elif t == "silence":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f:
                            idx = np.asarray(m.get("indices", []), dtype=np.int32)
                            if idx.ndim != 1 or np.any(idx < 0) or np.any(idx >= self.assets.N):
                                continue
                            b = self.assets.bias_init.copy()
                            b[idx] = float(m.get("bias", -25.0))
                            f.t_bi.upload(b)
                elif t == "sound":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f:
                            f.sound_until = f.t + float(m.get("durationMs", 2500))
                            f.sound_rate = float(m.get("rate", 120))
                elif t == "setEnergy":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f: f.energy = clamp01(float(m.get("energy", 0.5)))
                elif t == "agingConfig":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f:
                            if "agingSpeed" in m: f.aging_speed = max(0.0, float(m["agingSpeed"]))
                            if "dietId" in m: f.diet_id = str(m["dietId"])
                            if "rapamycin" in m: f.rapamycin = clamp01(float(m["rapamycin"]))
                            if "resveratrol" in m: f.resveratrol = clamp01(float(m["resveratrol"]))
                            if "metformin" in m: f.metformin = clamp01(float(m["metformin"]))
                            if m.get("resetAge"):
                                f.age_days = 10.0; f.vitality = 1.0; f.alive = True; f.health = 1.0
                elif t == "hold":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f:
                            if m.get("active"):
                                if f.flying: flight.end_flight(f)
                                f.held_pos = (float(m["x"]), float(m["y"]), float(m.get("z", 0.35)))
                                f.teleport(*f.held_pos)
                            else:
                                f.held_pos = None
                                f.teleport(float(m["x"]), float(m["y"]), float(m.get("z", 0.132)))
                            await ws.send(pose_json(f.pose_msg()))
                elif t == "takeoff":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f: f.takeoff_pending = True
                elif t == "activity":
                    with self.lock:
                        f = self.flies.get(fid)
                        if f:
                            meta_msg, tr_u8 = f.activity_msg()
                        else:
                            meta_msg = None
                    if meta_msg:
                        hdr = json.dumps(meta_msg).encode("utf-8")
                        pkt = struct.pack("<I", len(hdr)) + hdr + tr_u8.tobytes()
                        await ws.send(pkt)
        except websockets.exceptions.ConnectionClosed:
            pass
        finally:
            self.clients.discard(ws)
            for fid, owner in list(self.owners.items()):
                if owner is ws:
                    self.owners.pop(fid, None)
                    self.flies.pop(fid, None)
            if not self.clients:
                self.running = False
                self.telemetry = {}

    def advance(self, flies):
        # Motor feedback is due every 8 ms, retinal exposures every 20 ms.
        # Batching stops at the next exposure or command, never skipping a step.
        t = self.step_count
        n = min(8 - t % 8, 20 - t % 20)
        read_motor = (t + n) % 8 == 0
        # Each 20 ms exposure affects the next sensory upload, as before.
        # Compute it in parallel with physics using a frozen eye transform.
        views = [f.snapshot_eye() for f in flies] if t and t % 20 == 0 else None
        jobs = [self.pool.submit(f.step_physics_ms, n) for f in flies]
        for f in flies:
            f.step_brain_gpu(2*n)
            f.t += n
        counts = [f.gather_motor() for f in flies] if read_motor else []
        if views:
            for f, view in zip(flies, views):
                f.step_vision_20ms(view)
        for j in jobs:
            j.result()
        self.step_count += n
        for f, sc in zip(flies, counts):
            f.update_senses_and_motor_4ms(8., sc)
        return n

    async def sim_loop(self):
        clock = time.perf_counter
        last_real = last_pose = window = clock()
        debt = progressed = poses = 0
        previous_speed = self.speed
        while True:
            active = [f for f in self.flies.values() if f.alive]
            if not self.running or self.external_pause or not self.clients or not active:
                await asyncio.sleep(.02)
                last_real = window = clock()
                debt = progressed = poses = 0
                continue
            now = clock()
            if previous_speed != self.speed:
                debt = progressed = poses = 0
                window = last_real = now
                previous_speed = self.speed
            if self.speed:
                debt = min(120., debt + 1000. * (now-last_real) * self.speed)
                last_real = now
                if debt < 0:
                    await asyncio.sleep(min(.008, -debt / (1000. * self.speed)))
                    continue
            # Keep all CUDA calls on the context-owning thread. MuJoCo releases
            # the GIL and runs in parallel, one independent model per fly.
            n = self.advance(active)
            progressed += n
            if self.speed:
                debt -= n
            now = clock()
            if now - last_pose >= 1/60.:
                last_pose = now
                poses += 1
                for fid, f in tuple(self.flies.items()):
                    ws = self.owners.get(fid)
                    if ws:
                        try:
                            await ws.send(pose_json(f.pose_msg()))
                        except websockets.exceptions.ConnectionClosed:
                            self.clients.discard(ws)
            if now-window >= 1.:
                self.telemetry = {
                    "factor":round(progressed*.001/(now-window),3), "pose_hz":round(poses/(now-window),1),
                    "target":self.speed, "active":len(active), "edges_active":self.assets.edge_count, "edges_raw":self.assets.raw_edge_count, "synapses_active":self.assets.synapse_count,
                    "flies":[dict(id=f.id, t=f.t, body_ms=round(f.mjd.time*1000.,2),
                                  behavior=f.behavior_label(), dist_cm=round(f.dist,3),
                                  neurons=f.total_neurons, height_cm=round(float(f.mjd.xpos[f.bid_thorax,2]),4),
                                  flights=f.flights, energy=round(f.energy,5),
                                  octopamine=round(f.physio['octopamine'],5),
                                  dn_fwd=round(f.dn_rates["fwd"],3)) for f in active]}
                window = now
                progressed = poses = 0
            await asyncio.sleep(0)  # allow websocket callbacks even at full speed

    async def serve(self):
        global _STATUS
        async with websockets.serve(self.handle_client, "127.0.0.1", self.port,
                                    compression=None, max_size=16 * 1024 * 1024):
            _STATUS = "ready"
            print(f"[NativeSim] Listening on ws://127.0.0.1:{self.port}", flush=True)
            await self.sim_loop()


_STATUS, _ERROR = "loading", ""

def get_status():
    return _STATUS

def get_error():
    return _ERROR

_SERVER_REF = None
def get_server(): return _SERVER_REF

def start_in_background(port=18485):
    def _run():
        try:
            global _SERVER_REF, _STATUS, _ERROR
            srv = NativeSimServer(port=port)
            _SERVER_REF = srv
            asyncio.run(srv.serve())
        except Exception as e:
            _ERROR, _STATUS = str(e), "error"
            logging.getLogger("flymind.service").exception("Native FlyMind error")
    th = threading.Thread(target=_run, name="NativeSimServer", daemon=True)
    th.start()
    return th


if __name__ == "__main__":
    srv = NativeSimServer(port=18485)
    asyncio.run(srv.serve())
