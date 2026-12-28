"""
Multiprocessing worker pool for WormMind 3D so multiple C. elegans brains run in parallel
across CPU cores at true 1.0x real-time without Python GIL bottlenecks.
"""
import multiprocessing as mp
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))


def _worker_main(conn):
    try:
        _worker_loop(conn)
    except (BrokenPipeError, EOFError, ConnectionResetError):
        # The local service exited while this process was returning a frame.
        return
    finally:
        conn.close()

def _worker_loop(conn):
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)
    import wormmind_celegans as wc

    dish = wc.ReferenceDish()
    worms: Dict[str, wc.ReferenceWorm] = {}

    def _snapshot(rw: wc.ReferenceWorm) -> dict:
        sim = rw.sim
        nodes = rw.nodes_scene().astype(np.float32)
        act = np.asarray(sim.nervous.activation(), dtype=np.float32)
        tens = np.asarray(sim.muscles.tension, dtype=np.float32)
        lvl = sim.modulators.level
        ph = sim.pharynx.readout()
        sl = sim.sleep.readout()
        k = sim.body.curvature()
        head_k = float(np.max(np.abs(k[: max(3, len(k) // 4)])))
        return {
            "nodes": nodes,
            "act": act,
            "voltage_mv": np.asarray(sim.nervous.V, dtype=np.float32),
            "tens": tens,
            "dopamine": float(lvl.get("dopamine", 0.2)),
            "serotonin": float(lvl.get("serotonin", 0.2)),
            "octopamine": float(lvl.get("octopamine", 0.15)),
            "pharynx_hz": float(ph.get("pump_rate", 0.0)),
            "asleep": bool(sl.get("asleep", 0.0) > 0.5),
            "food_eaten": float(sim.food_eaten),
            "speed": float(sim.speed),
            "path_speed":float(sim.path_speed), "neural_ms": round(float(sim.t)*1000,3),
            "direction": sim.direction(),
            "head_k": head_k,
            "food_at_head": rw.food_at_head(),
            "reversal_events": int(rw.reversal_events),
            "omega_events": int(rw.omega_events),
            "laid_now": int(rw.consume_laid_eggs()),
            "egglaying": rw.egglaying_readout(),
            "mating_drive": float(rw.mating_neural_drive()),
            "uterus_eggs": float(sim.egglaying.eggs),
        }

    conn.send(("ready",))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None:
            break
        cmd = msg[0]
        if cmd == "rebuild":
            _, patches, toxin = msg
            dish.rebuild(patches, toxin=toxin)
            for rw in worms.values():
                rw.attach_world(dish)
            conn.send(("ok",))
        elif cmd == "create":
            _, wid, seed, nx, nz, facing, sex, stage, food_eaten, uterus_eggs = msg
            rw = wc.ReferenceWorm(dish, seed, nx, nz, facing, sex=sex, stage=stage)
            if food_eaten is not None:
                rw.sim.food_eaten = float(food_eaten)
            if uterus_eggs is not None and sex == "hermaphrodite" and stage == "adult":
                rw.sim.egglaying.eggs = max(0.0, float(uterus_eggs))
            worms[wid] = rw
            conn.send(("snap", _snapshot(rw)))
        elif cmd == "remove":
            _, wid = msg
            worms.pop(wid, None)
            conn.send(("ok",))
        elif cmd == "translate":
            _, wid, dx, dz = msg
            rw = worms.get(wid)
            if rw is not None:
                rw.translate(dx, dz)
                conn.send(("nodes", rw.nodes_scene().astype(np.float32)))
            else:
                conn.send(("nodes", None))
        elif cmd == "poke":
            _, wid, where, dur = msg
            rw = worms.get(wid)
            if rw is not None:
                if where == "anterior":
                    rw.poke_ant_s = max(rw.poke_ant_s, float(dur))
                else:
                    rw.poke_post_s = max(rw.poke_post_s, float(dur))
            conn.send(("ok",))
        elif cmd == "step_batch":
            _, dt, inputs = msg
            out = {}
            for wid, inp in inputs.items():
                rw = worms.get(wid)
                if rw is None:
                    continue
                vigor, steer, pher, tail_c, contact, sex, stage, mated = inp
                rw.set_reproductive_state(sex, stage, mated)
                rw.vigor = float(vigor)
                rw.steer = float(steer)
                rw.pheromone_level = float(pher)
                rw.tail_mate_contact = float(tail_c)
                if contact is not None:
                    rw.pending_contact[:] = contact
                else:
                    rw.pending_contact.fill(0.0)
                rw.advance(float(dt))
                out[wid] = _snapshot(rw)
            dish.world.step(float(dt))
            conn.send(("batch", out))


class WormWorkerPool:
    """Manages lazy worker processes (up to cpu_count - 2) for parallel multi-worm stepping."""

    def __init__(self, max_workers: Optional[int] = None):
        ncpu = os.cpu_count() or 8
        self.max_workers = max_workers if max_workers is not None else max(2, min(10, ncpu - 2))
        self._workers: List[Tuple[mp.Process, object]] = []
        self._worm_worker: Dict[str, int] = {}
        self._last_patches: List[dict] = []
        self._last_toxin = None
        self._ctx = mp.get_context("spawn")

    def _spawn_worker(self) -> int:
        parent_c, child_c = self._ctx.Pipe()
        p = self._ctx.Process(target=_worker_main, args=(child_c,), daemon=True)
        p.start()
        child_c.close()
        if not parent_c.poll(90) or parent_c.recv()[0] != "ready":
            raise RuntimeError("Worm worker failed to initialize")
        idx = len(self._workers)
        self._workers.append((p, parent_c))
        if self._last_patches or self._last_toxin is not None:
            parent_c.send(("rebuild", self._last_patches, self._last_toxin))
            parent_c.recv()
        return idx

    def warm_workers(self, count):
        from concurrent.futures import ThreadPoolExecutor
        count = min(self.max_workers, count)
        if count > 1:
            with ThreadPoolExecutor(max_workers=count) as threads:
                futures = [threads.submit(self._spawn_worker) for _ in range(count)]
                for f in futures: f.result()

    def _pick_worker(self) -> int:
        for i in range(len(self._workers)):
            if i not in self._worm_worker.values(): return i
        if len(self._workers) < self.max_workers:
            return self._spawn_worker()
        # Pick worker with fewest worms
        counts = [0] * len(self._workers)
        for wi in self._worm_worker.values():
            if 0 <= wi < len(counts):
                counts[wi] += 1
        return int(np.argmin(counts))

    def rebuild_dish(self, patches: List[dict], toxin=None):
        self._last_patches = list(patches)
        self._last_toxin = toxin
        for _, conn in self._workers:
            conn.send(("rebuild", self._last_patches, self._last_toxin))
        for _, conn in self._workers:
            conn.recv()

    def create_worm(self, wid: str, seed: int, nx: float, nz: float, facing: float,
                    sex: str = "hermaphrodite", stage: str = "adult",
                    food_eaten: Optional[float] = None, uterus_eggs: Optional[float] = None) -> dict:
        wi = self._pick_worker()
        self._worm_worker[wid] = wi
        _, conn = self._workers[wi]
        conn.send(("create", wid, seed, float(nx), float(nz), float(facing), sex, stage, food_eaten, uterus_eggs))
        _, snap = conn.recv()
        return snap

    def remove_worm(self, wid: str):
        wi = self._worm_worker.pop(wid, None)
        if wi is not None and wi < len(self._workers):
            _, conn = self._workers[wi]
            conn.send(("remove", wid))
            conn.recv()

    def translate(self, wid: str, dx: float, dz: float):
        wi = self._worm_worker.get(wid)
        if wi is not None and wi < len(self._workers):
            _, conn = self._workers[wi]
            conn.send(("translate", wid, float(dx), float(dz)))
            return conn.recv()[1]
        return None

    def poke(self, wid: str, where: str, dur: float):
        wi = self._worm_worker.get(wid)
        if wi is not None and wi < len(self._workers):
            _, conn = self._workers[wi]
            conn.send(("poke", wid, where, float(dur)))
            conn.recv()

    def step_all(self, dt: float, per_worm_inputs: Dict[str, tuple]) -> Dict[str, dict]:
        # Group inputs by worker index
        grouped: Dict[int, Dict[str, tuple]] = {}
        for wid, inp in per_worm_inputs.items():
            wi = self._worm_worker.get(wid)
            if wi is not None and wi < len(self._workers):
                grouped.setdefault(wi, {})[wid] = inp
        # Dispatch all workers in parallel
        for wi, sub in grouped.items():
            _, conn = self._workers[wi]
            conn.send(("step_batch", float(dt), sub))
        # Collect results
        results: Dict[str, dict] = {}
        for wi in grouped:
            _, conn = self._workers[wi]
            _, out = conn.recv()
            results.update(out)
        return results

    def close(self):
        for p, conn in self._workers:
            try:
                conn.send(None)
            except Exception:
                pass
            p.join(timeout=1.0)
        self._workers.clear()
        self._worm_worker.clear()


class RemoteReferenceWorm:
    """Drop-in proxy for ReferenceWorm backed by WormWorkerPool (parallel across CPU cores)."""

    def __init__(self, pool: WormWorkerPool, wid: str, seed: int, nose_x: float, nose_z: float,
                 facing: float, sex: str = "hermaphrodite", stage: str = "adult",
                 food_eaten: Optional[float] = None, uterus_eggs: Optional[float] = None):
        self.pool = pool
        self.wid = wid
        self.sex = sex
        self.stage = stage
        self.mated = False
        self.vigor = 1.0
        self.steer = 0.0
        self.pheromone_level = 0.0
        self.tail_mate_contact = 0.0
        self.poke_ant_s = 0.0
        self.poke_post_s = 0.0
        self.pending_contact = np.zeros((49, 2), dtype=np.float64)
        self.pending_eggs = 0
        self.snap = pool.create_worm(
            wid, seed, nose_x, nose_z, facing,
            sex=sex, stage=stage, food_eaten=food_eaten, uterus_eggs=uterus_eggs,
        )
        self.pending_contact = np.zeros((len(self.snap["nodes"]), 2), dtype=np.float64)

    def set_reproductive_state(self, sex: str, stage: str, mated: bool):
        self.sex = sex
        self.stage = stage
        self.mated = bool(mated)

    def apply_snapshot(self, snap: dict):
        self.snap = snap
        self.pending_eggs += int(snap.get("laid_now", 0))

    def consume_laid_eggs(self) -> int:
        n = self.pending_eggs
        self.pending_eggs = 0
        return n

    def egglaying_readout(self) -> dict:
        return dict(self.snap.get("egglaying") or {})

    def mating_neural_drive(self) -> float:
        return float(self.snap.get("mating_drive", 0.0))

    def uterus_eggs(self) -> float:
        return float(self.snap.get("uterus_eggs", 0.0))

    def nodes_scene(self) -> np.ndarray:
        return self.snap["nodes"]

    def translate(self, dx_scene: float, dz_scene: float):
        nodes = self.pool.translate(self.wid, dx_scene, dz_scene)
        if nodes is not None:
            self.snap["nodes"] = nodes

    def food_at_head(self) -> float:
        return float(self.snap.get("food_at_head", 0.0))

    def flush_pokes(self):
        if self.poke_ant_s > 0.0:
            self.pool.poke(self.wid, "anterior", self.poke_ant_s)
            self.poke_ant_s = 0.0
        if self.poke_post_s > 0.0:
            self.pool.poke(self.wid, "posterior", self.poke_post_s)
            self.poke_post_s = 0.0
