"""
Antlune FlyMind 3D Service (http://127.0.0.1:18481)
Stage 2 Complete Project:
- Fly #1 (Pure Biology: 138,639 FlyWire v783 + Cells/Organs/Aging/Death)
- Fly #2 (Sentient: 1,003,639 neurons + 865K STDP + True Bidirectional AI Mind)
- Multi-Specimen Shared 3D Room, Cloning/Twins, PK/PD Pharmacology (12 presets + custom),
  Biological Sex, Courtship Wing-Song, Mating & Genetic Offspring!
"""
import ast
import atexit
import json
import logging
import math
import mimetypes
import os
import re
import shutil
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FLY_BRAIN_DIST = os.path.join(BASE_DIR, "fly_brain_app", "dist")
STATIC_DIR = os.path.join(BASE_DIR, "static")
BRAIN_MAP_PATH = os.path.join(STATIC_DIR, "brain_3d_map.npz")

_CANDIDATE_NPZ = [
    os.environ.get("FLYMIND_NPZ_PATH", ""),
    "D:/FARULEV/Antlune-FlyBrain/connectome/flywire_v783_csc.npz",
    os.path.join(BASE_DIR, "connectome", "flywire_v783_csc.npz"),
    "/workspace/flybrain/bundle/flywire_v783_csc.npz",
]
NPZ_PATH = next((p for p in _CANDIDATE_NPZ if p and os.path.exists(p)), _CANDIDATE_NPZ[1])

PORT = int(os.environ.get("ANTLUNE_FLYMIND_PORT", "18481"))
NATIVE_PORT = int(os.environ.get("ANTLUNE_NATIVE_PORT", "18485"))
SNAPSHOT_PATH = os.environ.get("ANTLUNE_SNAPSHOT_PATH") or os.path.join(BASE_DIR, "state_snapshot.json")
LOG = logging.getLogger("flymind.service")
ANTLUNE_AI_URL = os.environ.get("ANTLUNE_AI_URL", "http://127.0.0.1:18400/v1/chat/completions")
OLLAMA_URLS = [
    os.environ.get("OLLAMA_URL", "http://172.24.80.1:11434/api/chat"),
    "http://127.0.0.1:11434/api/chat",
]
OLLAMA_MODELS = [
    os.environ.get("OLLAMA_MODEL", "gemma4:latest"),
    "qwen3.5:4b",
]



def _safe_math_eval(expr: str):
    """Exact arithmetic evaluator: numbers, + - * / // % ** parentheses, sqrt, sin, cos, tan, log, exp, factorial, abs."""
    import math as _m
    funcs = {
        "sqrt": _m.sqrt, "sin": _m.sin, "cos": _m.cos, "tan": _m.tan,
        "log": _m.log, "ln": _m.log, "exp": _m.exp, "abs": abs,
        "factorial": _m.factorial, "floor": _m.floor, "ceil": _m.ceil,
    }
    consts = {"pi": _m.pi, "e": _m.e}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in consts:
            return consts[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = ev(node.operand)
            return v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add): return a + b
            if isinstance(node.op, ast.Sub): return a - b
            if isinstance(node.op, ast.Mult): return a * b
            if isinstance(node.op, ast.Div): return a / b
            if isinstance(node.op, ast.FloorDiv): return a // b
            if isinstance(node.op, ast.Mod): return a % b
            if isinstance(node.op, ast.Pow):
                if abs(b) > 1000:
                    raise ValueError("power too large")
                return a ** b
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in funcs and not node.keywords:
            args = [ev(a) for a in node.args]
            if node.func.id == "factorial":
                n = int(args[0])
                if n < 0 or n > 200:
                    raise ValueError("factorial range")
                return _m.factorial(n)
            return funcs[node.func.id](*args)
        raise ValueError("unsupported expression")

    tree = ast.parse(expr, mode="eval")
    val = ev(tree)
    if isinstance(val, float) and val.is_integer() and abs(val) < 1e15:
        val = int(val)
    elif isinstance(val, float):
        val = round(val, 6)
    return val


def extract_math_expression(text: str):
    """Turn a Russian/English math question into a computable expression, or None."""
    t = (text or "").lower().replace(",", ".")
    t = t.replace("\u00d7", "*").replace("\u00f7", "/").replace("^", "**")
    words = [
        ("плюс", "+"), ("минус", "-"), ("умножить на", "*"), ("умноженное на", "*"),
        ("разделить на", "/"), ("делённое на", "/"), ("деленное на", "/"),
        ("в степени", "**"),
    ]
    for w, op in words:
        t = t.replace(w, op)
    t = re.sub(r"(\d)\s*[xх]\s*(\d)", r"\1*\2", t)
    m = re.search(r"(?:квадратный корень из|корень из|sqrt)\s*\(?\s*(\d+(?:\.\d+)?)", t)
    if m:
        return "sqrt(" + m.group(1) + ")"
    m = re.search(r"(\d+)\s*!", t)
    if m and not re.search(r"\d\s*[+\-*/]\s*\d", t):
        return "factorial(" + m.group(1) + ")"
    cands = re.findall(r"[\d.\s+\-*/%()**]+", t)
    best = ""
    for c in cands:
        c = c.strip()
        if re.search(r"\d", c) and re.search(r"[+\-*/%]", c) and len(c) > len(best):
            best = c
    best = best.strip(" .")
    while best and best[-1] in "+-*/%(":
        best = best[:-1].strip()
    return best or None


def call_llm_sync(prompt: str, system: str):
    for url in OLLAMA_URLS:
        for model in OLLAMA_MODELS:
            try:
                payload = json.dumps({
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    "stream": False,
                    "options": {"temperature": 0.7, "num_predict": 220},
                }).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        msg = (data.get("message") or {}).get("content", "")
                        if msg.strip():
                            return sanitize_text(msg), f"ollama:{model}"
            except Exception:
                continue
    try:
        payload = json.dumps({
            "model": "antlune",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.7,
            "max_tokens": 220,
        }).encode("utf-8")
        req = urllib.request.Request(ANTLUNE_AI_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"]["content"]
                if msg.strip():
                    return sanitize_text(msg), "antlune:18400"
    except Exception:
        pass
    return "", "executive-fallback"


def parse_executable_ai(raw: str) -> dict:
    """Parse executable motor, cortical, waypoint & dopamine commands from the AI mind output."""
    intent = ""
    cortex_boost = ""
    da_reward = 0.0
    waypoint = None
    for line in raw.splitlines():
        m = re.search(r"INTENT\s*:\s*([a-z_]+)", line, re.I)
        if m and m.group(1).lower() in VALID_INTENTIONS:
            intent = m.group(1).lower()
        mc = re.search(r"CORTEX_BOOST\s*:\s*(l1|l2|l3)", line, re.I)
        if mc:
            cortex_boost = mc.group(1).lower()
        md = re.search(r"DOPAMINE_REWARD\s*:\s*([0-9.]+)", line, re.I)
        if md:
            da_reward = clamp(float(md.group(1)), 0.0, 0.35)
        mw = re.search(r"WAYPOINT\s*:\s*([0-9.]+)\s*,\s*([0-9.]+)\s*,\s*([0-9.]+)", line, re.I)
        if mw:
            waypoint = [clamp(float(mw.group(1)), 0.1, 0.9), clamp(float(mw.group(2)), 0.1, 0.9), clamp(float(mw.group(3)), 0.06, 0.50)]

    clean = re.sub(r"(INTENT|CORTEX_BOOST|DOPAMINE_REWARD|WAYPOINT)\s*:[^\n]*", "", raw, flags=re.I).strip()
    return {
        "reply": sanitize_text(clean),
        "intent": intent,
        "cortex_boost": cortex_boost,
        "dopamine_reward": da_reward,
        "waypoint": waypoint,
    }


# The HTTP server and static files must be available while SciPy and CUDA load.
# Publish each completed component only once; never expose a half-restored world.
WORLD = BRAIN = None
_native = None
_world_error = _native_error = ""
_pending_pause = None
_startup_lock = threading.Lock()
_snapshot_lock = threading.Lock()


def _native_info():
    with _startup_lock:
        module, error = _native, _native_error
    status = "error" if error else "loading"
    if module is not None and not error:
        status = module.get_status()
        error = module.get_error() or ""
    srv = module.get_server() if module is not None and status == "ready" else None
    return {"status": status, "port": NATIVE_PORT, "error": error,
            "running": bool(srv and srv.running and not srv.external_pause and srv.clients),
            "graph": ({"neurons":srv.assets.N, "edges":srv.assets.edge_count,
                       "min_synapses":srv.assets.p["minSyn"],
                       "transmission":srv.assets.transmission} if srv else {}),
            "performance": srv.telemetry if srv else {}}


def _world_info():
    with _startup_lock:
        ready, error = WORLD is not None, _world_error
    status = "error" if error else ("ready" if ready else "loading")
    return {"ok": status == "ready", "status": status, "error": error}


def _save_snapshot():
    # Serialise the final file swap as well as collection of the snapshot.
    with _snapshot_lock:
        WORLD.save_snapshot(SNAPSHOT_PATH)


class FlyMindServer(ThreadingHTTPServer):
    request_queue_size = 64


class FlyMindHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 30

    def log_message(self, format, *args):
        return

    def _send_json(self, obj: dict, status: int = 200):
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, fpath: str):
        if not os.path.isfile(fpath):
            self.send_error(404, "Not found")
            return
        if fpath.endswith((".bin", ".mesh", ".flyg", ".flyn", ".flys", ".npz")):
            ctype = "application/octet-stream"
        elif fpath.endswith(".html"):
            ctype = "text/html; charset=utf-8"
        elif fpath.endswith(".wasm"):
            ctype = "application/wasm"
        elif fpath.endswith(".js") or fpath.endswith(".mjs"):
            ctype = "application/javascript; charset=utf-8"
        elif fpath.endswith(".css"):
            ctype = "text/css; charset=utf-8"
        elif fpath.endswith(".json"):
            ctype = "application/json; charset=utf-8"
        elif fpath.endswith(".xml"):
            ctype = "application/xml; charset=utf-8"
        else:
            ctype, _ = mimetypes.guess_type(fpath)
            ctype = ctype or "application/octet-stream"
        with open(fpath, "rb") as f:
            st = os.fstat(f.fileno())
            html = fpath.endswith(".html")
            tag = f'"{st.st_mtime_ns:x}-{st.st_size:x}"'
            cached = not html and self.headers.get("If-None-Match") == tag
            self.send_response(304 if cached else 200)
            if not cached:
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(st.st_size))
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.send_header("Cross-Origin-Resource-Policy", "cross-origin")
            self.send_header("Access-Control-Allow-Origin", "*")
            if html:
                self.send_header("Cache-Control", "no-store")
            else:
                self.send_header("ETag", tag)
                # Only Vite's content-hashed bundles can bypass revalidation.
                hashed = re.search(r"-[\w-]{8}\.(js|css|wasm)$", os.path.basename(fpath))
                self.send_header("Cache-Control", "max-age=31536000, immutable" if hashed else "no-cache")
            self.end_headers()
            if not cached:
                shutil.copyfileobj(f, self.wfile, length=256 * 1024)

    def _read_json(self) -> dict:
        ln = int(self.headers.get("Content-Length", "0") or "0")
        if ln <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(ln).decode("utf-8"))
        except Exception:
            return {}

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
            return

        if path == "/":
            arena_p = os.path.join(FLY_BRAIN_DIST, "arena.html")
            if os.path.isfile(arena_p):
                return self._send_file(arena_p)
            return self._send_file(os.path.join(STATIC_DIR, "index.html"))
        if path == "/legacy":
            return self._send_file(os.path.join(STATIC_DIR, "index.html"))
        if path.startswith("/static/"):
            rel = path[len("/static/"):].lstrip("/")
            if ".." in rel:
                self.send_error(403)
                return
            return self._send_file(os.path.join(STATIC_DIR, rel))
        if path == "/api/flymind/native":
            return self._send_json(_native_info())
        if path == "/api/flymind/health":
            info = _world_info()
            info.update(service="Antlune FlyMind 3D", port=PORT, native=_native_info())
            if info["status"] != "ready":
                # HTTP is healthy while the colony is still loading.
                info.update(ok=info["status"] == "loading", ready=False)
                return self._send_json(info)
            with WORLD.lock:
                active_id = WORLD.get_active().id if WORLD.specimens else ""
                count = len(WORLD.specimens)
            return self._send_json({
                **info, "ready": True,
                "active_specimen": active_id,
                "specimen_count": count,
                "n_total_neurons": BRAIN.n_total_neurons,
                "n_flywire_neurons": BRAIN.n_flywire,
                "n_cortex_neurons": BRAIN.n_cortex,
                "total_synapses": BRAIN.total_synapses,
                "last_step_ms": round(BRAIN.last_step_ms, 2),
                "paused": bool(getattr(WORLD, "paused", False)),
            })
        if path == "/api/flymind/state":
            info = _world_info()
            if not info["ok"]:
                return self._send_json(info, 503 if info["status"] == "loading" else 500)
            try:
                st = WORLD.get_state()
            except StopIteration:
                # The last specimen can be removed before the next selection.
                st = {"active_id": "", "specimens": [], "paused": bool(WORLD.paused)}
            st["server_time_ms"] = round(time.time() * 1000.0, 1)
            try:
                st["ui_version"] = int(os.path.getmtime(os.path.join(STATIC_DIR, "index.html")))
            except Exception:
                st["ui_version"] = 0
            st["engine"] = "Lulzx/fly-brain"
            return self._send_json(st)

        # Serve built Lulzx/fly-brain assets (arena.html, index.html, structures.html, assets/*, data/*, body/*, vision/*, lif.wasm)
        rel = path.lstrip("/")
        if rel and ".." not in rel:
            cand = os.path.join(FLY_BRAIN_DIST, rel)
            if os.path.isdir(cand):
                cand = os.path.join(cand, "index.html")
            if os.path.isfile(cand):
                return self._send_file(cand)

        self.send_error(404)

    def do_POST(self):
        global _pending_pause
        path = urlparse(self.path).path
        data = self._read_json()
        if path == "/api/flymind/pause":
            # The WPF tab can be switched before the saved colony has loaded.
            with _startup_lock:
                queued = WORLD is None and not _world_error
                if queued:
                    _pending_pause = bool(data.get("paused", not _pending_pause))
                    paused = _pending_pause
            if queued:
                return self._send_json({"ok": True, "paused": paused, "status": "loading"})
        info = _world_info()
        if not info["ok"]:
            return self._send_json(info, 503 if info["status"] == "loading" else 500)

        if path == "/api/flymind/sync_engine":
            # Preserve the last recoverable roster and positions from a pre-upgrade
            # browser-only session, separately from the durable colony snapshot.
            if "backend" not in data and data.get("colony_total", 0):
                with _snapshot_lock:
                    old = os.path.join(os.path.dirname(SNAPSHOT_PATH), "pre_upgrade_telemetry.json")
                    if not os.path.exists(old):
                        with open(old, "x", encoding="utf-8") as file:
                            json.dump(data, file, ensure_ascii=False)
            with WORLD.lock:
                for af in data.get("active_adults", []) or []:
                    sid = str(af.get("id", ""))
                    sp = WORLD.specimens.get(sid)
                    if sp:
                        # Map arena cm (-4..4) to normalized 0..1 room coordinates for backend state compatibility
                        R = float(data.get("arena_radius_cm", 4.0) or 4.0)
                        sp.x = max(0.02, min(0.98, 0.5 + float(af.get("x", 0.0)) / (2.0 * R)))
                        sp.y = max(0.02, min(0.98, 0.5 + float(af.get("y", 0.0)) / (2.0 * R)))
                        sp.z = max(0.0, float(af.get("z", 0.13)) / 1.4)
                        sp.yaw = float(af.get("yaw", sp.yaw))
                        sp.behavior = "flying" if af.get("flying") else "walking"
                for pa in data.get("pre_adults", []) or []:
                    sid = str(pa.get("id", ""))
                    sp = WORLD.specimens.get(sid)
                    if sp:
                        R = float(data.get("arena_radius_cm", 4.0) or 4.0)
                        sp.x = max(0.02, min(0.98, 0.5 + float(pa.get("x", 0.0)) / (2.0 * R)))
                        sp.y = max(0.02, min(0.98, 0.5 + float(pa.get("y", 0.0)) / (2.0 * R)))
                        sp.z = 0.015
                        sp.yaw = float(pa.get("yaw", sp.yaw))
            return self._send_json({"ok": True})

        # --- Room & Time ---
        if path == "/api/flymind/synaptic_transmission":
            en = bool(data.get("enabled", True))
            with WORLD.lock:
                BRAIN.synaptic_transmission = en
                srv = _native.get_server() if _native else None
                if srv is not None:
                    srv.assets.transmission = en
                if not en:
                    BRAIN.flatline()
                    for _s in WORLD.specimens.values():
                        _s.brain_rates = {}
            return self._send_json({"ok": True, "synaptic_transmission": BRAIN.synaptic_transmission})

        if path == "/api/flymind/pause":
            with WORLD.lock:
                WORLD.paused = bool(data.get("paused", not WORLD.paused))
                srv = _native.get_server() if _native else None
                if srv is not None:
                    srv.external_pause = WORLD.paused
                if not WORLD.paused:
                    WORLD.last_tick_ts = time.time()
            return self._send_json({"ok": True, "paused": bool(WORLD.paused)})

        if path == "/api/flymind/trial":
            with WORLD.lock:
                res = WORLD.set_trial(str(data.get("action", "")), data.get("enabled", None))
            return self._send_json({"ok": True, "trials": res})

        # --- Room & Time ---
        if path == "/api/flymind/feed":
            WORLD.feed(float(data.get("amount", 0.55)), str(data.get("type", "sugar")))
            return self._send_json({"ok": True, "food": WORLD.food})

        if path == "/api/flymind/water":
            WORLD.refill_water(float(data.get("amount", 0.65)))
            return self._send_json({"ok": True, "water": WORLD.water})

        if path == "/api/flymind/auto_supply":
            with WORLD.lock:
                WORLD.auto_supply = bool(data.get("enabled", not WORLD.auto_supply))
                WORLD._log("Автопополнение еды и воды: " + ("ВКЛ" if WORLD.auto_supply else "ВЫКЛ") + ".")
            return self._send_json({"ok": True, "auto_supply": WORLD.auto_supply})

        if path == "/api/flymind/move_dish":
            with WORLD.lock:
                res = WORLD.move_dish(str(data.get("kind", "food")), float(data.get("x", 0.5)), float(data.get("y", 0.5)))
            return self._send_json({"ok": True, **res})

        if path in ("/api/experiment", "/api/flymind/experiment", "/api/stimulate", "/api/ablate"):
            action = str(data.get("action", ""))
            if not action:
                action = "ablate" if path.endswith("ablate") else ("stimulate" if path.endswith("stimulate") else "reset")
            with WORLD.lock:
                if not hasattr(WORLD, "brain_exp"):
                    WORLD.brain_exp = {"stim": {}, "ablate": set()}
                res = WORLD.brain_experiment(action, str(data.get("target", "")), data.get("on", None))
            return self._send_json({"ok": True, "brain_exp": res})

        if path == "/api/flymind/stimulus":
            stype = str(data.get("type", "light"))
            WORLD.trigger_stimulus(stype, float(data.get("intensity", 0.85)), float(data.get("duration_s", 10.0)))
            return self._send_json({"ok": True, "type": stype})

        if path == "/api/flymind/time_scale":
            spd = max(1.0, min(1000000.0, float(data.get("aging_speed", 1.0))))
            with WORLD.lock:
                WORLD.aging_speed = spd
                WORLD._log(f"Скорость старения установлена: {int(spd)}x.")
            return self._send_json({"ok": True, "aging_speed": WORLD.aging_speed})

        # --- Multi-Specimen, Cloning & Courtship ---
        if path == "/api/specimen/select":
            ok = WORLD.select_specimen(str(data.get("id", "")))
            return self._send_json({"ok": ok, "active_id": WORLD.active_id})

        if path == "/api/specimen/create":
            sp = WORLD.create_specimen(
                mode=str(data.get("mode", "biology")),
                sex=str(data.get("sex", "female")),
                name=str(data.get("name", "")),
                start_stage=str(data.get("start_stage", "adult")),
            )
            if not sp:
                return self._send_json({"ok": False, "error": "Достигнут лимит особей (10)"}, status=400)
            tier = data.get("brain_tier")
            if tier:
                sp2 = WORLD.set_brain_tier(sp.id, str(tier))
                if sp2 is not None:
                    sp = sp2
            return self._send_json({"ok": True, "specimen": sp.to_dict()})

        if path == "/api/specimen/clone":
            sp = WORLD.clone_specimen(
                src_id=data.get("id"),
                fresh=bool(data.get("fresh", False)),
                sex=data.get("sex"),
            )
            if not sp:
                return self._send_json({"ok": False, "error": "Достигнут лимит особей (10)"}, status=400)
            return self._send_json({"ok": True, "specimen": sp.to_dict()})

        if path == "/api/specimen/delete":
            ok = WORLD.delete_specimen(str(data.get("id", "")))
            return self._send_json({"ok": ok, "active_id": WORLD.active_id})

        if path == "/api/specimen/courtship":
            ok, msg = WORLD.trigger_courtship(data.get("male_id"), data.get("female_id"))
            return self._send_json({"ok": ok, "message": msg})

        # --- Pharmacology PK/PD Lab ---
        if path == "/api/dose":
            key = str(data.get("substance", ""))
            dose = float(data.get("dose", 1.0))
            sid = data.get("specimen_id")
            with WORLD.lock:
                sp = WORLD.specimens.get(sid) if sid else WORLD.get_active()
                if not sp or not sp.alive:
                    return self._send_json({"ok": False, "error": "Особь мертва или не найдена"}, status=400)
                if key not in PRESET_SUBSTANCES:
                    return self._send_json({"ok": False, "error": f"Неизвестное вещество: {key}"}, status=400)
                sp.dose_substance(key, dose)
                WORLD._log(f"Введено вещество {PRESET_SUBSTANCES[key]['label']} ({dose:.1f}x) -> {sp.name}.")
            return self._send_json({"ok": True, "specimen_id": sp.id, "substances": sp.to_dict()["substances"]})

        if path == "/api/dose_custom":
            name = sanitize_text(str(data.get("name", "Своё вещество")).strip() or "Своё вещество")
            dose = float(data.get("dose", 1.0))
            sid = data.get("specimen_id")
            spec = {
                "label": name,
                "half_life_s": float(data.get("half_life_s", 45.0)),
                "dopamine": float(data.get("dopamine", 0.0)),
                "excitation": float(data.get("excitation", 0.0)),
                "sedation": float(data.get("sedation", 0.0)),
                "metabolism": float(data.get("metabolism", 0.0)),
                "aging_ros": float(data.get("aging_ros", 0.0)),
                "toxicity": float(data.get("toxicity", 0.0)),
            }
            key = "custom_" + re.sub(r"[^a-zA-Z0-9а-яА-Я_]+", "_", name.lower())[:24]
            with WORLD.lock:
                sp = WORLD.specimens.get(sid) if sid else WORLD.get_active()
                if not sp or not sp.alive:
                    return self._send_json({"ok": False, "error": "Особь мертва или не найдена"}, status=400)
                sp.dose_substance(key, dose, custom_spec=spec)
                WORLD._log(f"Введено своё вещество '{name}' ({dose:.1f}x) -> {sp.name}.")
            return self._send_json({"ok": True, "specimen_id": sp.id, "substances": sp.to_dict()["substances"]})

        # --- True Bidirectional AI Mind ---
        if path == "/api/flymind/ai/toggle":
            with WORLD.lock:
                sp = WORLD.get_active()
                if sp.mode == "biology":
                    # Allow upgrading or warn cleanly: toggling AI switches mode to sentient if enabled!
                    if bool(data.get("enabled", True)):
                        sp.mode = "sentient"
                sp.ai_enabled = bool(data.get("enabled", not sp.ai_enabled))
                if sp.ai_enabled:
                    sp.ai_strength = 0.78
                    sp.ai_intention = "hover_near_user"
                    sp.ai_cortex_boost = "l2"
                    sp.ai_thought = "Разум ИИ подключён к 1 003 639 нейронам! Я чувствую органы, гормоны и управляю полётом."
                    WORLD._log(f"Подключён двусторонний Разум ИИ для {sp.name}.")
                else:
                    sp.ai_strength = 0.0
                    sp.ai_intention = ""
                    sp.ai_waypoint = None
                    sp.ai_cortex_boost = ""
                    sp.ai_thought = "ИИ выключен: особь работает автономно на спайковой нейросети."
            return self._send_json({"ok": True, "ai_enabled": sp.ai_enabled, "mode": sp.mode})

        if path == "/api/flymind/ai/command":
            with WORLD.lock:
                sp = WORLD.get_active()
                if not sp.alive:
                    return self._send_json({"ok": False, "error": "Особь мертва"}, status=400)
                if sp.mode != "sentient":
                    sp.mode = "sentient"
                sp.ai_enabled = True
                intent = str(data.get("intention", ""))
                if intent in VALID_INTENTIONS:
                    sp.ai_intention = intent
                    sp.ai_strength = 0.85
                if "waypoint" in data and isinstance(data["waypoint"], list) and len(data["waypoint"]) == 3:
                    sp.ai_waypoint = [clamp(float(data["waypoint"][0]), 0.1, 0.9), clamp(float(data["waypoint"][1]), 0.1, 0.9), clamp(float(data["waypoint"][2]), 0.06, 0.5)]
                if data.get("cortex_boost") in ("l1", "l2", "l3", ""):
                    sp.ai_cortex_boost = str(data["cortex_boost"])
                if "dopamine_reward" in data:
                    sp.ai_dopamine_reward = clamp(float(data["dopamine_reward"]), 0.0, 0.35)
                sp.ai_thought = f"Исполняю прямую команду ИИ: цель={sp.ai_intention or 'waypoint'}, кора={sp.ai_cortex_boost or 'auto'}."
                WORLD._log(f"ИИ-команда для {sp.name}: {sp.ai_intention or 'waypoint'} (кора {sp.ai_cortex_boost or '-'}).")
            return self._send_json({"ok": True, "ai": sp.to_dict()["ai"]})

        if path == "/api/flymind/ai/chat":
            user_msg = sanitize_text(str(data.get("message", "")).strip())
            if not user_msg:
                return self._send_json({"ok": False, "error": "empty message"}, status=400)
            expr = extract_math_expression(user_msg)
            math_answer = None
            if expr:
                try:
                    math_answer = _safe_math_eval(expr)
                except Exception:
                    math_answer = None
                    expr = None
            with WORLD.lock:
                sp = WORLD.get_active()
                tier_now = getattr(sp, "brain_tier", "")
                if not sp.alive:
                    return self._send_json({"ok": True, "reply": f"{sp.name} мертва ({sp.cause_of_death}). Мозг молчит (0 Hz).", "intent": ""})
                if math_answer is not None:
                    sp.chat_history.append({"role": "user", "text": user_msg, "time": time.strftime("%H:%M:%S")})
                    if tier_now == "bio_138k":
                        reply = f"{sp.name}: я биологическая муха с коннектомом 138K FlyWire. У меня нет символьной математической коры, поэтому я не могу вычислить {expr}. Для точного счёта нужна особь LLM Сверхразум."
                        sp.chat_history.append({"role": "fly", "text": reply, "time": time.strftime("%H:%M:%S")})
                        WORLD._log(f"Математика: {sp.name} (138K Био) не имеет символьной коры.")
                        return self._send_json({"ok": True, "reply": reply, "math": False, "brain_tier": tier_now})
                    llm_note = ""
                    provider = "exact-evaluator"
                    if tier_now == "hybrid_llm":
                        raw_m, prov_m = call_prefrontal_llm(
                            f"Вычисли точно: {expr}. Ответь только числом.",
                            "Ты математическая кора мухи LLM Сверхразум. Отвечай только точным числом, без тире.",
                        )
                        if prov_m:
                            provider = prov_m
                            llm_note = (raw_m or "").strip().replace("\n", " ")[:80]
                    else:
                        provider = "stdp-calculator"
                    ans = math_answer
                    if tier_now == "hybrid_llm":
                        reply = f"{sp.name}: {expr} = {ans}."
                    else:
                        reply = f"{sp.name}: {expr} = {ans}. Точный ответ посчитан вычислительным модулем, подключённым к мозгу этой особи."
                    if llm_note:
                        reply += f" LLM кора ответила: {llm_note}."
                    reply = sanitize_text(reply).replace("\u2014", ",").replace("\u2013", "-")
                    sp.ai_thought = reply
                    sp.ai_backend = provider
                    sp.chat_history.append({"role": "fly", "text": reply, "time": time.strftime("%H:%M:%S")})
                    sp._brain_burst_until = time.time() + 2.5
                    WORLD._log(f"Математика: {sp.name} [{tier_now}] {expr} = {ans}.")
                    return self._send_json({"ok": True, "reply": reply, "math": True, "expression": expr, "answer": ans, "provider": provider, "brain_tier": tier_now, "burst": True})
                sp.ai_enabled = True
                sp.ai_strength = 0.80
                sp.chat_history.append({"role": "user", "text": user_msg, "time": time.strftime("%H:%M:%S")})
                snap = sp.to_dict()
                b = BRAIN.get_summary()

            sys_prompt = (
                "Ты двустороннее ИИ-сознание разумной мухи Drosophila melanogaster (проект Antlune FlyMind). "
                "У тебя 1 003 639 нейронов (FlyWire v783 + 865K STDP кора), реальные органы, клетки, гормоны и вещества в гемолимфе. "
                "Отвечай от первого лица по-русски (2-3 коротких предложения), опираясь на своё реальное состояние тела. "
                "НИКОГДА не используй длинное или короткое тире (только запятые, точки, двоеточие или обычный дефис). "
                "В конце ответа выдай исполняемые команды на отдельных строках:\n"
                "INTENT: <fly_to_food|fly_to_light|explore|hover_near_user|rest|groom|courtship>\n"
                "CORTEX_BOOST: <l1|l2|l3>\n"
                "DOPAMINE_REWARD: <0.00..0.30>"
            )
            subs_str = ", ".join(f"{s['label']}({s['concentration']:.1f})" for s in snap["substances"]) or "нет"
            prompt = (
                f"Особь: {snap['name']} ({snap['sex']}, возраст {snap['age_days']} дн, поведение={snap['behavior']}).\n"
                f"Клетки: митохондрии={snap['cells']['mitochondrial_health']}, ROS={snap['cells']['ros']}, синапсы={snap['cells']['synaptic_integrity']}.\n"
                f"Органы: трегалоза={snap['organs']['hemolymph_trehalose']}, вода={snap['organs']['hydration']}, "
                f"АТФ={snap['organs']['tracheal_atp']}, токсичность={snap['organs']['toxicity']}, вещества={subs_str}.\n"
                f"Гормоны: OA={snap['hormones']['octopamine']}, DA={snap['hormones']['dopamine']}, 5HT={snap['hormones']['serotonin']}, голод={snap['hormones']['akh_hunger']}.\n"
                f"STDP-обучение={b['stdp']['learned_associations_pct']}%, спайки FW={b['fw_spikes_last_batch']}, кора={b['ctx_spikes_last_batch']}.\n"
                f"Человек говорит: {user_msg}"
            )
            raw, backend = call_llm_sync(prompt, sys_prompt)
            if raw:
                parsed = parse_executable_ai(raw)
                reply = parsed["reply"]
                intent = parsed["intent"]
                c_boost = parsed["cortex_boost"]
                da_rew = parsed["dopamine_reward"]
                wp = parsed["waypoint"]
            else:
                low = user_msg.lower()
                c_boost = "l2"
                da_rew = 0.12
                wp = None
                if any(w in low for w in ("еда", "поешь", "корм", "нектар", "сахар")):
                    intent = "fly_to_food"
                    c_boost = "l3"
                    reply = f"Подаю ток в моторный слой L3 и направляюсь к нектару! Трегалоза {snap['organs']['hemolymph_trehalose']}, голод {snap['hormones']['akh_hunger']}."
                elif any(w in low for w in ("свет", "окн", "солн")):
                    intent = "fly_to_light"
                    c_boost = "l1"
                    reply = "Усиливаю зрительную кору L1 и лечу прямо в тёплый солнечный луч!"
                elif any(w in low for w in ("пару", "люб", "самк", "самц", "спар")):
                    intent = "courtship"
                    da_rew = 0.25
                    reply = "Чувствую феромоны в комнате, усиливаю дофамин и перехожу к ухаживанию!"
                elif any(w in low for w in ("отдох", "спи", "сядь")):
                    intent = "rest"
                    reply = f"Снижаю возбуждение и сажусь на жёрдочку восстановить АТФ ({snap['organs']['tracheal_atp']})."
                else:
                    intent = "hover_near_user"
                    reply = f"Я осознаю своё тело: возраст {snap['age_days']} дн, митохондрии {int(snap['cells']['mitochondrial_health']*100)}%, активна STDP-кора L2 ({b['ctx_spikes_last_batch']} спайков). Подлетаю к тебе!"

            with WORLD.lock:
                sp.ai_backend = backend
                if intent:
                    sp.ai_intention = intent
                    sp.ai_strength = 0.85
                sp.ai_cortex_boost = c_boost
                sp.ai_dopamine_reward = da_rew
                if wp:
                    sp.ai_waypoint = wp
                if intent == "courtship":
                    # Also bring pair closer if requested
                    WORLD.trigger_courtship()
                sp.ai_thought = reply
                sp.chat_history.append({
                    "role": "fly", "text": reply, "intent": intent,
                    "cortex_boost": c_boost, "backend": backend,
                    "time": time.strftime("%H:%M:%S"),
                })
                WORLD._log(f"ИИ-сознание ({sp.name} -> {intent or 'мысль'}, кора {c_boost or '-'}): {reply[:65]}")
            return self._send_json({"ok": True, "reply": reply, "intent": intent, "cortex_boost": c_boost, "backend": backend})

        if path == "/api/flymind/oxygen":
            v = WORLD.set_oxygen(data.get("oxygen_pct", 21.0))
            return self._send_json({"ok": True, "oxygen_pct": v})

        if path == "/api/flymind/diet":
            diet_id = str(data.get("diet_id", "balanced")).strip().lower()
            d = WORLD.set_diet(diet_id)
            return self._send_json({"ok": True, "diet": d})

        if path == "/api/flymind/ask":
            body = data
            q = str(body.get("question", body.get("q", ""))).strip()
            if not q:
                return self._send_json({"ok": False, "error": "empty question"}, 400)
            expr = q.replace(",", ".").replace("^", "**").replace("x", "*").replace("х", "*")
            allowed_funcs = {"sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "abs": abs, "round": round, "pow": pow, "pi": math.pi}
            try:
                tree = ast.parse(expr, mode="eval")
                def _ev(node):
                    if isinstance(node, ast.Expression): return _ev(node.body)
                    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return node.value
                    if isinstance(node, ast.BinOp):
                        l, r = _ev(node.left), _ev(node.right)
                        return {ast.Add: lambda a,b: a+b, ast.Sub: lambda a,b: a-b, ast.Mult: lambda a,b: a*b, ast.Div: lambda a,b: a/b, ast.Pow: lambda a,b: a**b, ast.Mod: lambda a,b: a%b}[type(node.op)](l, r)
                    if isinstance(node, ast.UnaryOp):
                        v = _ev(node.operand); return -v if isinstance(node.op, ast.USub) else +v
                    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in allowed_funcs:
                        return allowed_funcs[node.func.id](*[_ev(a) for a in node.args])
                    if isinstance(node, ast.Name) and node.id in allowed_funcs:
                        return allowed_funcs[node.id]
                    raise ValueError("not math")
                val = _ev(tree)
                ans = str(int(val)) if isinstance(val, float) and val.is_integer() else str(round(val, 6))
                return self._send_json({"ok": True, "answer": f"{q} = {ans}", "result": val, "mode": "math"})
            except Exception:
                neural_pkt = {}
                try:
                    srv = _native.get_server() if _native else None
                    if srv and srv.flies:
                        f0 = next(iter(srv.flies.values()))
                        neural_pkt = f0.encode_neural_packet()
                        ql = q.lower()
                        if any(k in ql for k in ("еда", "есть", "жрать", "feed", "eat", "голод")):
                            f0.llm_goal = "feed"; f0.llm_drives["oa_bias"] = 35.0
                        elif any(k in ql for k in ("чист", "groom", "умой")):
                            f0.llm_goal = "groom"; f0.llm_drives["groom_bias"] = 30.0
                        elif any(k in ql for k in ("отдох", "стоп", "rest", "стой")):
                            f0.llm_goal = "rest"
                        elif any(k in ql for k in ("ищи", "гуляй", "explore")):
                            f0.llm_goal = "explore"
                except Exception:
                    pass
                ans_text = (
                    f"[Нейро-LLM мост | {neural_pkt.get('total_neurons', 165122):,} н. | кора {neural_pkt.get('cortex_hz', 0)} Гц | "
                    f"DN ходьбы {neural_pkt.get('dn_fwd_hz', 0)} Гц | MN9 {neural_pkt.get('mn9_feed_hz', 0)} Гц] "
                    f"Состояние: {neural_pkt.get('behavior', 'active')}, трегалоза {int(neural_pkt.get('physio',{}).get('trehalose',0.78)*100)}%."
                )
                return self._send_json({"ok": True, "answer": ans_text, "neural": neural_pkt, "mode": "neural_llm"})

        if path == "/api/specimen/remove":
            sid = str(data.get("id", ""))
            with WORLD.lock:
                removed = bool(sid and WORLD.specimens.pop(sid, None) is not None)
                if removed and WORLD.active_id == sid:
                    WORLD.active_id = next(iter(WORLD.specimens.keys()), "")
            if removed:
                _save_snapshot()
                return self._send_json({"ok": True, "removed": sid, "count": len(WORLD.specimens)})
            return self._send_json({"ok": False, "error": "not_found", "count": len(WORLD.specimens)})

        if path == "/api/specimen/clear":
            with WORLD.lock:
                WORLD.specimens.clear()
                WORLD.active_id = ""
            _save_snapshot()
            return self._send_json({"ok": True, "count": 0})

        if path == "/api/flymind/brain_tier":
            sid = data.get("specimen_id") or data.get("id") or None
            tier = str(data.get("tier", "")).strip()
            if tier not in ("bio_138k", "sentient_1m", "mega_5m", "hybrid_llm"):
                return self._send_json({"ok": False, "error": "unknown tier"}, status=400)
            sp = WORLD.set_brain_tier(sid, tier)
            if not sp:
                return self._send_json({"ok": False, "error": "specimen not found"}, status=404)
            return self._send_json({"ok": True, "specimen": sp.to_dict(), "mega": BRAIN.mega_info()})

        if path == "/api/flymind/toggle_sentient":
            sid = data.get("id") or None
            sentient = data.get("sentient", None)
            sp = WORLD.toggle_sentient(sid, sentient)
            if not sp:
                return self._send_json({"ok": False, "error": "specimen not found"}, status=404)
            return self._send_json({"ok": True, "specimen": sp.to_dict()})

        if path == "/api/flymind/swarm":
            action = str(data.get("action", "")).strip().lower()
            if action == "spawn_swarm":
                cnt = int(data.get("count", 6))
                sw = WORLD.spawn_swarm(cnt)
                _save_snapshot()
                return self._send_json({"ok": True, "swarm": sw})
            if action == "seed_colony":
                WORLD.seed_observable_colony()
                _save_snapshot()
                return self._send_json({"ok": True, "specimen_count": len(WORLD.specimens)})
            enabled = bool(data.get("enabled", not WORLD.swarm_enabled))
            sw = WORLD.set_swarm(enabled)
            _save_snapshot()
            return self._send_json({"ok": True, "swarm": sw})

                # --- AI Researcher / Lab Mentor Chat (outside neurobiologist guide) ---
        if path == "/api/researcher/chat":
            user_msg = sanitize_text(str(data.get("message", "")).strip())
            if not user_msg:
                return self._send_json({"ok": False, "error": "empty message"}, status=400)
            st = WORLD.get_state()
            f = st["fly"]
            b = st["brain"]
            specs = st["specimens"]
            stage_ru = {"egg": "яйцо", "larva": "личинка", "pupa": "куколка", "adult": "взрослая (имаго)"}

            sys_prompt = (
                "Ты доброжелательный и знающий учёный-нейробиолог, гид по виртуальной лаборатории Antlune FlyMind 3D. "
                "Ты НЕ сама муха, а внешний исследователь-наставник, который объясняет пользователю на ясном русском языке, "
                "что прямо сейчас происходит в камере наблюдения, в клетках, органах и в 3D-мозге FlyWire v783 + 865K STDP, "
                "и предлагает конкретные интересные научные эксперименты в этой лаборатории. "
                "Отвечай кратко и по делу (3-5 предложений). "
                "НИКОГДА не используй длинное тире или короткое тире (используй только запятые, точки, двоеточие или обычный дефис)."
            )

            spec_lines = []
            for sp in specs:
                st_lbl = stage_ru.get(sp.get("life_stage", "adult"), "взрослая")
                alive_lbl = "жива" if sp["alive"] else ("погибла: " + sp.get("cause_of_death", ""))
                spec_lines.append(f"{sp['name']} ({sp['sex']}, {st_lbl}, {sp['age_days']} дн, {alive_lbl})")
            subs_str = ", ".join(f"{x['label']} ({x['concentration']:.1f}x)" for x in f.get("substances", [])) or "нет"

            prompt = (
                f"Живая телеметрия камеры наблюдения:\n"
                f"Особи ({len(specs)}): {'; '.join(spec_lines)}\n"
                f"Выбранная особь: {f['name']}, стадия={stage_ru.get(f.get('life_stage','adult'),'взрослая')}, "
                f"возраст={f['age_days']} дн, поведение={f['behavior']}, скорость времени={int(st['aging_speed'])}x.\n"
                f"Клетки: митохондрии={int(f['cells']['mitochondrial_health']*100)}%, ROS={int(f['cells']['ros']*100)}%, синапсы={int(f['cells']['synaptic_integrity']*100)}%.\n"
                f"Органы: трегалоза={int(f['organs']['hemolymph_trehalose']*100)}%, вода={int(f['organs']['hydration']*100)}%, "
                f"АТФ={int(f['organs']['tracheal_atp']*100)}%, токсичность={int(f['organs']['toxicity']*100)}%, вещества={subs_str}.\n"
                f"Мозг: активных нейронов={b['n_total_neurons']:,}, спайки FlyWire={b['fw_spikes_last_batch']}, "
                f"кора STDP={b['ctx_spikes_last_batch']}, обучение STDP={b['stdp']['learned_associations_pct']}%.\n"
                f"Диета (P:C)={st.get('diet',{}).get('label','Баланс')}. "
                f"Роевой интеллект: {'ВКЛ (' + st.get('swarm',{}).get('goal','') + ', синхронность ' + str(int(st.get('swarm',{}).get('coherence',0)*100)) + '%)' if st.get('swarm',{}).get('enabled') else 'ВЫКЛ'}. "
                f"Сигнальный путь старения: mTORC1={int(f.get('pathway',{}).get('mtorc1',0.5)*100)}%, "
                f"pAkt={int(f.get('pathway',{}).get('p_akt',0.5)*100)}%, "
                f"dFOXO={int(f.get('pathway',{}).get('foxo',0.5)*100)}%, "
                f"Аутофагия={int(f.get('pathway',{}).get('autophagy',0.5)*100)}%.\n"
                f"Метаболизм iDrosophila1 ({st.get('metabolism_model',{}).get('n_reactions',8230)} реакций FBA): "
                f"АТФ={f.get('fba',{}).get('atp_production',0)} ммоль/г/ч, "
                f"ЦТК={f.get('fba',{}).get('tca_flux',0)}, Гликолиз={f.get('fba',{}).get('glycolysis_flux',0)}.\n"
                f"Еда={int(st['food']['amount']*100)}%, Вода={int(st['water']['amount']*100)}%.\n"
                f"Вопрос пользователя: {user_msg}"
            )

            raw, backend = call_llm_sync(prompt, sys_prompt)
            if raw:
                reply = sanitize_text(raw)
            else:
                low = user_msg.lower()
                act_stg = stage_ru.get(f.get("life_stage", "adult"), "взрослая")
                if any(w in low for w in ("происход", "сейчас", "состоян", "вид")):
                    reply = (
                        f"Прямо сейчас в камере {len(specs)} особи, в фокусе {f['name']} ({act_stg}, возраст {f['age_days']} дн, поведение: {f['behavior']}). "
                        f"Митохондрии на уровне {int(f['cells']['mitochondrial_health']*100)}%, трегалоза {int(f['organs']['hemolymph_trehalose']*100)}%, гидратация {int(f['organs']['hydration']*100)}%, вещества в гемолимфе: {subs_str}. "
                        f"В 3D-мозге активно {b['n_total_neurons']:,} нейронов ({b['fw_spikes_last_batch']} спайков FlyWire и {b['ctx_spikes_last_batch']} в STDP-коре)."
                    )
                elif any(w in low for w in ("эксперимент", "опыт", "попроб", "предлож")):
                    reply = (
                        "Вот 3 отличных опыта прямо здесь: 1) На вкладке 'Мухи' создайте дубликат текущей особи, одному близнецу введите Рапамицин (геропротектор) во вкладке 'Вещества', включите скорость 10 000x и сравните скорость старения и срок жизни. "
                        "2) Сравните чистую биологию (Самка #1, 138 639 нейронов) и разумную особь (Самец #2, 1 003 639 нейронов + STDP) после дозы Кофеина или ГАМК, наблюдая за вспышками в 3D-мозге. "
                        "3) Создайте яйцо с нуля и проследите метаморфоз от личинки до взрослой особи."
                    )
                elif any(w in low for w in ("мозг", "нейрон", "flywire", "stdp", "спайк")):
                    reply = (
                        f"Справа показан реальный коннектом дрозофилы FlyWire v783 по точным 3D-координатам нейронов: голубые крылья по бокам это зрительные доли, золотые структуры в центре это грибовидные тела памяти, розовое кольцо это центральный комплекс навигации. "
                        f"Вокруг ядра у разумной особи светится ореол из 865 000 спайковых нейронов STDP-коры (всего 1 003 639 нейронов), где дофамин реально усиливает синаптические веса при награде (сейчас {b['stdp']['ltp_events']} событий LTP)."
                    )
                elif any(w in low for w in ("яйц", "личинк", "куколк", "выраст", "метаморфоз")):
                    reply = (
                        "Откройте вкладку 'Мухи' и нажмите '+ Яйцо (с нуля)'. Появится жемчужное яйцо у кормушки (0-1 день). "
                        "Переключите скорость времени на 100x или 10 000x во вкладке 'Организм': на 1-й день вылупится ползающая личинка и поползёт есть нектар, на 5-й день она окуклится в янтарный кокон со всплеском экдизона, а на 9-й день вылетит взрослая крылатая дрозофила."
                    )
                else:
                    reply = (
                        f"Я ваш научный гид по камере FlyMind 3D. Сейчас выбрана особь {f['name']} ({act_stg}, {f['age_days']} дн), активных нейронов: {b['n_total_neurons']:,}, еда {int(st['food']['amount']*100)}%, вода {int(st['water']['amount']*100)}%. "
                        "Спросите меня, что происходит в организме, как устроен 3D-мозг или какой эксперимент с веществами, клонированием и старением лучше провести."
                    )
                backend = "researcher-telemetry"

            return self._send_json({"ok": True, "reply": reply, "backend": backend})

        self.send_error(404)


def _extract_json_obj(raw: str) -> dict:
    txt = re.sub(r"<think>.*?</think>", "", raw or "", flags=re.S)
    m = re.search(r"\{.*\}", txt, flags=re.S)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        gm = re.search(r'"goal"\s*:\s*"([a-z_]+)"', txt)
        tm = re.search(r'"thought"\s*:\s*"([^"]+)"', txt)
        return {"goal": gm.group(1) if gm else "", "thought": tm.group(1) if tm else ""}


def call_prefrontal_llm(prompt: str, system: str):
    """Local PC LLM: Antlune :18400 first, then Ollama. Returns (text, provider)."""
    try:
        payload = json.dumps({
            "model": "universe-fast",
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "temperature": 0.7,
            "max_tokens": 260,
        }).encode("utf-8")
        req = urllib.request.Request(ANTLUNE_AI_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=20) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                msg = data["choices"][0]["message"].get("content") or ""
                if msg.strip():
                    return msg, "antlune:18400/universe-fast"
    except Exception:
        pass
    for url in OLLAMA_URLS:
        for model in ("gemma4:latest", "qwen3.5:4b"):
            try:
                payload = json.dumps({
                    "model": model,
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.7, "num_predict": 200},
                }).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=40) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        msg = (data.get("message") or {}).get("content", "")
                        if msg.strip():
                            return msg, f"ollama:{model}"
            except Exception:
                continue
    return "", ""


LLM_GOAL_RU = {
    "explore": "исследовать камеру", "feed": "поесть", "drink": "попить", "court": "ухаживать",
    "groom": "почиститься", "rest": "отдохнуть", "avoid_danger": "избежать опасности", "swarm_lead": "вести рой",
}


def _fallback_goal(snap: dict) -> tuple[str, str]:
    if snap["toxicity"] > 0.35 or snap["o2"] < 10:
        return "avoid_danger", "Чувствую опасность: токсин или мало кислорода, ухожу выше к дальней стенке."
    if snap["hydration"] < 0.62:
        return "drink", "Хочется пить, лечу к чашке с водой."
    if snap["trehalose"] < 0.62:
        return "feed", "Энергии мало, пора к кормушке."
    if snap["swarm"]:
        return "swarm_lead", "Рой рядом, поведу общее движение."
    if snap["libido"] > 0.7 and snap["mating"] == "idle":
        return "court", "Поищу партнёра для ухаживания."
    return "explore", "Всё в порядке, облечу комнату и осмотрюсь."


def llm_prefrontal_worker():
    system = (
        "Ты префронтальная кора плодовой мухи Drosophila в симуляции. "
        "По состоянию тела выбери одну цель. Ответь ТОЛЬКО JSON без пояснений: "
        "{" + '"thought": "короткая мысль от первого лица по-русски", "goal": "explore|feed|drink|court|groom|rest|avoid_danger|swarm_lead", "plan": "короткий план"' + "}. "
        "Не используй длинное тире."
    )
    while True:
        time.sleep(random_interval())
        if getattr(WORLD, "paused", False):
            continue
        try:
            with WORLD.lock:
                targets = [sp for sp in WORLD.specimens.values() if sp.brain_tier == "hybrid_llm" and sp.alive]
                snaps = []
                for sp in targets:
                    snaps.append({
                        "id": sp.id, "sex": sp.sex, "age_days": round(sp.age_days, 1),
                        "diet": WORLD.diet_id, "o2": round(WORLD.oxygen_pct, 1),
                        "mTOR": round(float(sp.pathway.get("mtorc1", sp.pathway.get("mTOR", 0.5))) if isinstance(sp.pathway, dict) else 0.5, 3),
                        "trehalose": round(sp.organs["hemolymph_trehalose"], 3),
                        "hydration": round(sp.organs["hydration"], 3),
                        "toxicity": round(sp.organs["toxicity"], 3),
                        "libido": round(sp.hormones["libido"], 3),
                        "mating": sp.repro["mating_state"],
                        "behavior": sp.behavior,
                        "swarm": bool(WORLD.swarm_enabled),
                        "swarm_goal": WORLD.swarm_state.get("goal", ""),
                        "recent_memory": [c.get("text", "")[:80] for c in list(sp.chat_history)[-3:]] + [e["text"][:80] for e in list(WORLD.event_log)[-3:]],
                        "last_goal": sp.llm_goal,
                    })
            for snap in snaps:
                prompt = "Состояние мухи: " + json.dumps(snap, ensure_ascii=False)
                raw, provider = call_prefrontal_llm(prompt, system)
                obj = _extract_json_obj(raw) if raw else {}
                goal = str(obj.get("goal", "")).strip().lower()
                thought = sanitize_text(str(obj.get("thought", "")).strip())
                plan = sanitize_text(str(obj.get("plan", "")).strip())
                if goal not in LLM_GOAL_RU or not provider:
                    if provider and goal not in LLM_GOAL_RU:
                        # model answered but without a valid goal: infer from text
                        low = (raw or "").lower()
                        goal = next((g for g in LLM_GOAL_RU if g in low), "")
                    if goal not in LLM_GOAL_RU:
                        goal, fb = _fallback_goal(snap)
                        if not provider:
                            provider = "deterministic-fallback"
                            thought = fb
                    if not thought:
                        thought = sanitize_text((raw or "")[:160]) or _fallback_goal(snap)[1]
                thought = thought.replace("\u2014", ",").replace("\u2013", "-")
                with WORLD.lock:
                    sp = WORLD.specimens.get(snap["id"])
                    if sp is None or sp.brain_tier != "hybrid_llm":
                        continue
                    sp.llm_goal = goal
                    sp.llm_thought = thought
                    sp.llm_plan = plan
                    sp.llm_provider = provider
                    sp.llm_updated = time.strftime("%H:%M:%S")
                    sp.llm_calls += 1
                    sp.ai_enabled = True
                    sp.ai_strength = max(sp.ai_strength, 0.8)
                    sp.ai_backend = provider
                    sp.ai_thought = f"LLM ({provider}): {thought} Цель: {LLM_GOAL_RU[goal]}."
                    sp.llm_feed.append({"time": sp.llm_updated, "goal": goal, "thought": thought, "plan": plan, "provider": provider})
                    WORLD._log(f"LLM-кора {sp.name} [{provider}] -> {goal}: {thought[:70]}")
        except Exception as e:
            try:
                WORLD._log(f"LLM-кора: ошибка {e}")
            except Exception:
                pass


def random_interval() -> float:
    import random as _r
    return _r.uniform(8.0, 12.0)


def brain_worker():
    while True:
        _nsrv = native_sim_server.get_server() if native_sim_server else None
        if getattr(WORLD, "paused", False) or (_nsrv is not None and _nsrv.running and _nsrv.clients):
            time.sleep(0.25)
            continue
        t0 = time.perf_counter()
        try:
            WORLD.step_brain_async()
        except Exception as e:
            try:
                WORLD._log(f"Brain error: {e}")
            except Exception:
                pass
        elapsed = time.perf_counter() - t0
        time.sleep(max(0.01, 0.06 - elapsed))


def sim_worker():
    last_save = time.time()
    while True:
        if getattr(WORLD, "paused", False):
            time.sleep(0.25)
            continue
        t0 = time.perf_counter()
        try:
            WORLD.tick()
            if time.time() - last_save > 15.0:
                _save_snapshot()
                last_save = time.time()
        except Exception as e:
            WORLD._log(f"Sim error: {e}")
        elapsed = time.perf_counter() - t0
        time.sleep(max(0.03, 0.12 - elapsed))


def _snapshot_saver():
    while True:
        time.sleep(30)
        try:
            _save_snapshot()
        except Exception:
            LOG.exception("Could not save colony")


def _start_world():
    global WORLD, BRAIN, _world_error
    global PRESET_SUBSTANCES, VALID_INTENTIONS, clamp, sanitize_text
    started = time.perf_counter()
    try:
        from flymind_engine import FlyMindBrain
        from flymind_organism import MultiFlyWorld, PRESET_SUBSTANCES, VALID_INTENTIONS, clamp, sanitize_text

        brain = FlyMindBrain(NPZ_PATH, BRAIN_MAP_PATH)
        world = MultiFlyWorld(brain)
        if not world.load_snapshot(SNAPSHOT_PATH):
            # Keep the existing empty/dead colony reset, but never overwrite an
            # unreadable snapshot or partially restored live colony.
            if os.path.exists(SNAPSHOT_PATH):
                with open(SNAPSHOT_PATH, encoding="utf-8") as file:
                    specs = json.load(file)["specimens"]
                if not isinstance(specs, list) or any(sp.get("alive", True) for sp in specs):
                    raise ValueError("Cannot restore colony. The original snapshot was preserved.")
            else:
                os.makedirs(os.path.dirname(os.path.abspath(SNAPSHOT_PATH)), exist_ok=True)
            # For an empty installation or colony, start one CNS. User-requested
            # swarm creation is separate. Preserve the previous file for recovery.
            if os.path.isfile(SNAPSHOT_PATH):
                import shutil
                shutil.copy2(SNAPSHOT_PATH, SNAPSHOT_PATH+'.empty-'+str(time.time_ns()))
            world.specimens.clear()
            world._next_num = 1
            single = world.create_specimen(mode="biology",sex="female",start_stage="adult")
            single.brain_tier = "bio_138k"
            single.age_days = 10.
            single.x, single.y, single.z = .5, .5, .1
            single.sync_stage_name()
            world.swarm_enabled = False
            world.save_snapshot(SNAPSHOT_PATH)
        world.brain_async = True
        with _startup_lock:
            if _pending_pause is not None:
                world.paused = _pending_pause
            BRAIN = brain
            WORLD = world
        atexit.register(_save_snapshot)
        # Only the native or browser engine runs physics and spiking updates.
        threading.Thread(target=_snapshot_saver, name="FlyMindSnapshot", daemon=True).start()
        threading.Thread(target=llm_prefrontal_worker, name="FlyMindLLM", daemon=True).start()
        LOG.info("World ready in %.3fs", time.perf_counter() - started)
    except Exception as exc:
        with _startup_lock:
            _world_error = f"{type(exc).__name__}: {exc}"
        LOG.exception("World initialization failed")


def _start_native():
    global _native, _native_error
    try:
        import native_sim_server

        if not hasattr(native_sim_server, "get_status") or not hasattr(native_sim_server, "get_error"):
            raise RuntimeError("The native server does not report readiness")
        worker = native_sim_server.start_in_background(NATIVE_PORT)
        with _startup_lock:
            _native = native_sim_server
        if worker is not None:
            worker.join()
            raise RuntimeError(native_sim_server.get_error() or "Native engine exited")
    except Exception as exc:
        with _startup_lock:
            _native_error = f"{type(exc).__name__}: {exc}"
        LOG.exception("Native engine unavailable")


if __name__ == "__main__":
    # Prefer the foreground simulation under contention, without changing
    # the system power plan, realtime scheduling or any other process.
    if sys.platform == "win32":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x8000)  # ABOVE_NORMAL_PRIORITY_CLASS
    # The hybrid controller imports this module by name to read the live WORLD.
    sys.modules["flymind_service"] = sys.modules[__name__]
    try:
        logdir = os.path.join(os.environ.get("LOCALAPPDATA", BASE_DIR), "Terhon", "Native")
        os.makedirs(logdir, exist_ok=True)
        handler = logging.FileHandler(os.path.join(logdir, "flymind-service.log"), encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        LOG.addHandler(handler)
        LOG.setLevel(logging.INFO)
    except OSError:
        LOG.warning("Unable to open FlyMind log", exc_info=True)
    try:
        # Bind before allocating models or touching the snapshot. A second
        # launch that loses the port race must not start another simulation.
        with FlyMindServer(("127.0.0.1", PORT), FlyMindHandler) as server:
            LOG.info("HTTP listening on %d, native port %d", PORT, NATIVE_PORT)
            threading.Thread(target=_start_world, name="FlyMindWorld", daemon=True).start()
            threading.Thread(target=_start_native, name="FlyMindNative", daemon=True).start()
            server.serve_forever()
    except Exception:
        LOG.exception("FlyMind HTTP server failed")
        raise
