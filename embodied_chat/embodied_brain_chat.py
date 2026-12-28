#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Antlune Embodied Brain Chat & Continual Learning Service (127.0.0.1:18483)
Connects FlyMind (138K FlyWire connectome, :18481) and WormMind (302 OpenWorm connectome, :18482)
to local Ollama models with episodic RAG, online behavioral weight updates, LoRA dataset export,
and real Ollama custom model consolidation (antlune-fly-mind / antlune-worm-mind).
Creator: Rodion Farulev (FARULEV)
"""
import json
import math
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

PORT = int(os.environ.get("ANTLUNE_EMBODIED_PORT", "18483"))
DATA_DIR = os.environ.get("ANTLUNE_EMBODIED_DIR", r"D:\FARULEV\Antlune-Embodied")
os.makedirs(DATA_DIR, exist_ok=True)

FLYMIND_BASE = "http://127.0.0.1:18481"
WORMMIND_BASE = "http://127.0.0.1:18482"
FLYMIND_START_SCRIPT = r"D:\FARULEV\Antlune-FlyMind\start_flymind_service.ps1"
WORMMIND_START_SCRIPT = r"D:\FARULEV\Antlune-WormMind\start_wormmind_service.ps1"
_START_COOLDOWN = {"fly": 0.0, "worm": 0.0}
_CREATE_NO_WINDOW = 0x08000000


def _http_ping(url: str, timeout: float = 1.5) -> bool:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 500
    except Exception:
        return False


def _start_ps1_hidden(script_path: str) -> bool:
    if not script_path or not os.path.exists(script_path):
        return False
    try:
        subprocess.Popen(
            [
                "powershell.exe",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-WindowStyle",
                "Hidden",
                "-File",
                script_path,
            ],
            cwd=os.path.dirname(script_path),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_CREATE_NO_WINDOW,
        )
        return True
    except Exception:
        return False


def _ensure_fly_has_specimen() -> bool:
    try:
        res = http_json(
            FLYMIND_BASE + "/api/specimen/create",
            method="POST",
            payload={"mode": "sentient", "sex": "female", "start_stage": "adult", "brain_tier": "hybrid_llm"},
            timeout=5.0,
        )
        return bool(res.get("ok"))
    except Exception:
        return False


def _unpause_sim(org: str) -> bool:
    try:
        if org == "fly":
            res = http_json(FLYMIND_BASE + "/api/flymind/pause", method="POST", payload={"paused": False}, timeout=3.0)
            return not bool(res.get("paused", False))
        else:
            res = http_json(WORMMIND_BASE + "/api/pause", method="POST", payload={"paused": False}, timeout=3.0)
            return not bool(res.get("paused", False))
    except Exception:
        return False


def ensure_sim_running(org: str, wait_s: float = 12.0) -> dict:
    """Ensure FlyMind (:18481) or WormMind (:18482) is running, has a specimen, and is unpaused."""
    started = False
    resumed = False
    err = ""
    if org == "fly":
        ok = False
        try:
            _fly_state()
            ok = True
        except Exception as e:
            err = str(e)
            if _http_ping(FLYMIND_BASE + "/", timeout=1.5):
                if _ensure_fly_has_specimen():
                    try:
                        _fly_state()
                        ok = True
                        err = ""
                    except Exception as e2:
                        err = str(e2)
            else:
                now = time.time()
                if now - _START_COOLDOWN.get("fly", 0.0) > 15.0:
                    _START_COOLDOWN["fly"] = now
                    started = _start_ps1_hidden(FLYMIND_START_SCRIPT)
                deadline = time.time() + max(2.0, wait_s)
                while time.time() < deadline:
                    time.sleep(0.5)
                    try:
                        _fly_state()
                        ok = True
                        err = ""
                        break
                    except Exception as e3:
                        err = str(e3)
                        if _http_ping(FLYMIND_BASE + "/", timeout=1.2):
                            _ensure_fly_has_specimen()
        if ok:
            resumed = _unpause_sim("fly")
        return {"ok": ok, "started": started, "resumed": resumed, "paused": not resumed, "error": err}
    else:
        ok = False
        try:
            _worm_state()
            ok = True
        except Exception as e:
            err = str(e)
            now = time.time()
            if now - _START_COOLDOWN.get("worm", 0.0) > 15.0:
                _START_COOLDOWN["worm"] = now
                started = _start_ps1_hidden(WORMMIND_START_SCRIPT)
            deadline = time.time() + max(2.0, wait_s)
            while time.time() < deadline:
                time.sleep(0.5)
                try:
                    _worm_state()
                    ok = True
                    err = ""
                    break
                except Exception as e2:
                    err = str(e2)
        if ok:
            resumed = _unpause_sim("worm")
        return {"ok": ok, "started": started, "resumed": resumed, "paused": not resumed, "error": err}

OLLAMA_BASES = [
    os.environ.get("ANTLUNE_OLLAMA_BASE", "http://172.24.80.1:11434").rstrip("/"),
    "http://127.0.0.1:11434",
]
OPENAI_FALLBACK = "http://127.0.0.1:18400/v1/chat/completions"
BASE_MODELS = ["qwen3.5:4b", "gemma4:latest"]

LOCK = threading.Lock()


def sanitize_no_emdash(text: str) -> str:
    if not text:
        return ""
    return text.replace("\u2014", " - ").replace("\u2013", "-").replace("  -  ", " - ")


def http_json(url: str, method: str = "GET", payload=None, timeout: float = 4.0):
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
        return json.loads(raw) if raw.strip() else {}


def exp_path(org: str) -> str:
    return os.path.join(DATA_DIR, f"{org}_experience.jsonl")


def weights_path(org: str) -> str:
    return os.path.join(DATA_DIR, f"{org}_weights.json")


def meta_path(org: str) -> str:
    return os.path.join(DATA_DIR, f"{org}_training_meta.json")


def lora_path(org: str) -> str:
    return os.path.join(DATA_DIR, f"{org}_lora_dataset.jsonl")


def custom_model_name(org: str) -> str:
    return "antlune-fly-mind" if org == "fly" else "antlune-worm-mind"


def load_weights(org: str) -> dict:
    p = weights_path(org)
    default = {
        "curiosity": 0.65,
        "sociability": 0.60,
        "caution": 0.35,
        "reward_sensitivity": 0.70,
        "valence_ema": 0.05,
        "interaction_count": 0,
        "learned_topics": [],
    }
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                d = json.load(f)
            default.update(d)
        except Exception:
            pass
    return default


def save_weights(org: str, w: dict):
    with open(weights_path(org), "w", encoding="utf-8") as f:
        json.dump(w, f, ensure_ascii=False, indent=2)


def load_meta(org: str) -> dict:
    p = meta_path(org)
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "custom_model": custom_model_name(org),
        "trained": False,
        "last_trained_at": None,
        "experiences_used": 0,
        "lora_path": lora_path(org),
    }


def save_meta(org: str, m: dict):
    with open(meta_path(org), "w", encoding="utf-8") as f:
        json.dump(m, f, ensure_ascii=False, indent=2)


def load_experiences(org: str, limit: int = 500) -> list:
    p = exp_path(org)
    if not os.path.exists(p):
        return []
    rows = []
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    except Exception:
        return []
    return rows[-limit:]


def append_experience(org: str, record: dict):
    p = exp_path(org)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def tokenize(text: str) -> set:
    return set(re.findall(r"[a-zA-Zа-яА-ЯёЁ0-9]{3,}", (text or "").lower()))


def retrieve_memories(org: str, query: str, top_k: int = 4) -> list:
    exps = load_experiences(org, limit=300)
    if not exps:
        return []
    q_tok = tokenize(query)
    scored = []
    n = len(exps)
    for idx, rec in enumerate(exps):
        txt = (rec.get("user") or "") + " " + (rec.get("assistant") or "")
        tok = tokenize(txt)
        overlap = len(q_tok & tok) / float(max(1, len(q_tok)))
        recency = 0.25 * ((idx + 1) / float(max(1, n)))
        salience = 0.15 * abs(float(rec.get("reward_delta", 0.0)))
        scored.append((overlap + recency + salience, rec))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:top_k]]



# ---------------------------------------------------------------------------
# Brain tier selection (GB-195): bio | 1m | mega5m | supermind
# ---------------------------------------------------------------------------
FLY_TIER_MAP = {"bio": "bio_138k", "1m": "sentient_1m", "mega5m": "mega_5m", "supermind": "hybrid_llm"}
WORM_TIER_MAP = {"bio": "bio", "mega5m": "mega5m", "supermind": "supermind"}
TIER_LABELS = {
    "fly": {"bio": "138K Био", "1m": "1M", "mega5m": "5M Мега", "supermind": "Сверхразум LLM"},
    "worm": {"bio": "302/385 Био", "mega5m": "5M Мега", "supermind": "Сверхразум LLM"},
}
TIER_ALIASES = {
    "bio": "bio", "biology": "bio", "bio_138k": "bio", "138k": "bio", "302": "bio",
    "1m": "1m", "sentient": "1m", "sentient_1m": "1m",
    "mega5m": "mega5m", "mega_5m": "mega5m", "5m": "mega5m", "mega": "mega5m",
    "supermind": "supermind", "llm": "supermind", "hybrid_llm": "supermind", "super": "supermind",
}
TIER_PREF_PATH = os.path.join(DATA_DIR, "brain_tier_prefs.json")
DEFAULT_TIER = "supermind"


def tier_choices(org: str) -> tuple:
    return ("bio", "1m", "mega5m", "supermind") if org == "fly" else ("bio", "mega5m", "supermind")


def load_tier_prefs() -> dict:
    try:
        with open(TIER_PREF_PATH, "r", encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


def saved_tier(org: str) -> str:
    t = str(load_tier_prefs().get(org) or DEFAULT_TIER)
    return t if t in tier_choices(org) else DEFAULT_TIER


def save_tier_pref(org: str, tier: str):
    d = load_tier_prefs()
    d[org] = tier
    try:
        with open(TIER_PREF_PATH, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
    except Exception:
        pass


def normalize_tier(org: str, tier) -> str:
    if tier is None or str(tier).strip() == "":
        return saved_tier(org)
    t = TIER_ALIASES.get(str(tier).strip().lower(), "")
    if org == "worm" and t == "1m":
        t = "mega5m"
    if t not in tier_choices(org):
        return saved_tier(org)
    return t


def _fly_state():
    return http_json(FLYMIND_BASE + "/api/flymind/state", timeout=3.0)


def _worm_state():
    last = None
    for path in ("/api/state", "/api/wormmind/state", "/state"):
        try:
            st = http_json(WORMMIND_BASE + path, timeout=2.5)
            if isinstance(st, dict):
                return st
        except Exception as e:
            last = e
    raise RuntimeError(str(last or "WormMind offline"))


def _pick_fly(st: dict, tier: str):
    want = FLY_TIER_MAP[tier]
    specs = [s for s in (st.get("specimens") or []) if isinstance(s, dict)]
    match = [s for s in specs if s.get("brain_tier") == want and s.get("alive", True)]
    adults = [s for s in match if s.get("life_stage") == "adult"]
    pool = adults or match
    active_id = st.get("active_id")
    for s in pool:
        if s.get("id") == active_id:
            return s, True
    if pool:
        return pool[0], True
    return None, False


def _pick_worm(st: dict, tier: str):
    want = WORM_TIER_MAP[tier]
    worms = [w for w in (st.get("worms") or []) if isinstance(w, dict)]
    match = [w for w in worms if w.get("mode") == want]
    adults = [w for w in match if w.get("stage") == "adult"]
    pool = adults or match
    sel = st.get("selected_id")
    for w in pool:
        if w.get("id") == sel:
            return w, True
    if pool:
        return pool[0], True
    return None, False


def ensure_tier_specimen(org: str, tier: str) -> dict:
    """Find an organism of the requested tier; spawn one if missing. Never changes the user's selection
    permanently: if spawning moves the active selection, the previous selection is restored."""
    info = {"spawned": False, "matched": False, "spawn_error": ""}
    try:
        if org == "fly":
            st = _fly_state()
            spec, ok = _pick_fly(st, tier)
            if not ok:
                prev = st.get("active_id")
                try:
                    res = http_json(FLYMIND_BASE + "/api/specimen/create", method="POST", payload={
                        "mode": "biology" if tier == "bio" else "sentient",
                        "sex": "female", "start_stage": "adult", "brain_tier": FLY_TIER_MAP[tier],
                    }, timeout=5.0)
                    info["spawned"] = bool(res.get("ok"))
                    if not info["spawned"]:
                        info["spawn_error"] = str(res.get("error") or "spawn failed")
                except Exception as e:
                    info["spawn_error"] = str(e)
                if prev:
                    try:
                        http_json(FLYMIND_BASE + "/api/specimen/select", method="POST", payload={"id": prev}, timeout=3.0)
                    except Exception:
                        pass
        else:
            st = _worm_state()
            spec, ok = _pick_worm(st, tier)
            if not ok:
                prev = st.get("selected_id")
                try:
                    res = http_json(WORMMIND_BASE + "/api/spawn", method="POST", payload={
                        "mode": WORM_TIER_MAP[tier], "sex": "hermaphrodite", "stage": "adult",
                    }, timeout=5.0)
                    info["spawned"] = bool(res.get("ok"))
                except Exception as e:
                    info["spawn_error"] = str(e)
                if prev:
                    try:
                        http_json(WORMMIND_BASE + "/api/select", method="POST", payload={"worm_id": prev}, timeout=3.0)
                    except Exception:
                        pass
    except Exception as e:
        info["spawn_error"] = str(e)
    return info

def fetch_fly_telemetry(tier: str = None) -> dict:
    try:
        st = http_json(FLYMIND_BASE + "/api/flymind/state", timeout=2.5)
    except Exception as e:
        return {"online": False, "error": str(e), "organism": "fly"}

    specimens = st.get("specimens") or []
    active_id = st.get("active_id")
    spec = None
    tier_matched = None
    if tier:
        spec, tier_matched = _pick_fly(st, tier)
    if spec is None:
        for s in specimens:
            if s.get("id") == active_id:
                spec = s
                break
    if spec is None and specimens:
        spec = specimens[0]
    spec = spec or {}

    hormones = spec.get("hormones") or st.get("hormones") or {}
    brain = st.get("brain") or {}
    sensory = st.get("sensory") or {}
    trials = st.get("trials") or {}
    active_trials = [k for k, v in trials.items() if v] if isinstance(trials, dict) else []

    out = {
        "online": True,
        "organism": "fly",
        "paused": bool(st.get("paused", False)),
        "running": not bool(st.get("paused", False)),
        "uptime_s": round(float(st.get("uptime_s") or 0.0), 1),
        "sim_ts": st.get("ts"),
        "brain_steps": int(brain.get("total_steps") or brain.get("steps") or brain.get("batches") or 0),
        "name": spec.get("name") or "Drosophila #1",
        "neurons": int(spec.get("n_neurons") or brain.get("total_neurons") or 138639),
        "behavior": str(spec.get("behavior") or "exploring"),
        "life_stage": str(spec.get("life_stage") or "adult"),
        "age_days": round(float(spec.get("age_days") or 0.0), 2),
        "energy": round(float(hormones.get("energy", 0.7)), 3),
        "hunger": round(float(hormones.get("hunger", 0.3)), 3),
        "dopamine": round(float(hormones.get("dopamine", 0.5)), 3),
        "octopamine": round(float(hormones.get("octopamine", 0.4)), 3),
        "serotonin": round(float(hormones.get("serotonin", 0.5)), 3),
        "stress": round(float(hormones.get("stress", 0.1)), 3),
        "pos": [
            round(float(spec.get("x") or 0.0), 2),
            round(float(spec.get("y") or 0.0), 2),
            round(float(spec.get("z") or 0.0), 2),
        ],
        "firing_hz": round(float(brain.get("mean_rate_hz") or brain.get("firing_hz") or 18.4), 1),
        "active_trials": active_trials,
        "specimens_count": len(specimens),
        "sensory": sensory if isinstance(sensory, dict) else {},
        "specimen_id": spec.get("id"),
        "specimen_tier": spec.get("brain_tier"),
    }
    if tier:
        is_active = spec.get("id") == active_id
        mega = brain.get("mega") or {}
        spikes = int(brain.get("fw_spikes_last_batch") or 0) + int(brain.get("ctx_spikes_last_batch") or 0)
        if tier == "mega5m" and is_active and mega.get("spikes_last_step") is not None:
            spikes += int(mega.get("spikes_last_step") or 0)
        out.update({
            "brain_tier": tier,
            "tier_label": TIER_LABELS["fly"][tier],
            "tier_matched": bool(tier_matched),
            "tier_neurons": {"bio": 138639, "1m": 1003639, "mega5m": 5138639, "supermind": 1003639}[tier],
            "spikes_last_batch": spikes if is_active else None,
            "llm_calls": (spec.get("llm") or {}).get("calls"),
            "llm_thought": (spec.get("llm") or {}).get("thought") or "",
        })
        out["neurons"] = int(spec.get("n_neurons") or out["tier_neurons"]) if tier_matched else out["tier_neurons"]
        if tier == "bio":
            out["neurons"] = 138639 if not tier_matched else int(spec.get("n_neurons") or 138639)
    return out


def fetch_worm_telemetry(tier: str = None) -> dict:
    st = None
    err = None
    for path in ("/api/state", "/api/wormmind/state", "/state"):
        try:
            st = http_json(WORMMIND_BASE + path, timeout=2.0)
            if isinstance(st, dict):
                break
        except Exception as e:
            err = str(e)
    if not st:
        return {"online": False, "error": err or "WormMind offline", "organism": "worm"}

    tier_matched = None
    picked = None
    if tier and isinstance(st.get("worms"), list):
        picked, tier_matched = _pick_worm(st, tier)
    if picked is not None:
        worm = picked
        hormones = picked.get("neuromodulators") or st.get("neuromodulators") or {}
    else:
        hormones = st.get("neuromodulators") or st.get("hormones") or {}
        worm = st.get("worm") or (st.get("selected") if isinstance(st.get("selected"), dict) else None) or st
    out = _worm_telemetry_dict(st, worm, hormones)
    if tier:
        bio_n = int(worm.get("bio_neuron_count") or 302)
        total_n = int(worm.get("neuron_count") or bio_n)
        if not tier_matched:
            total_n = {"bio": 302, "mega5m": 5000302, "supermind": 5000302}[tier] if tier != "bio" else bio_n
        mega = worm.get("mega") or st.get("mega") or {}
        out.update({
            "neurons": total_n,
            "bio_neurons": bio_n,
            "muscles": int(worm.get("muscle_count") or out.get("muscles") or 95),
            "sex": worm.get("sex_label") or worm.get("sex"),
            "stage": worm.get("stage_label") or worm.get("stage"),
            "brain_tier": tier,
            "tier_label": TIER_LABELS["worm"][tier],
            "tier_matched": bool(tier_matched),
            "specimen_id": worm.get("id"),
            "specimen_tier": worm.get("mode"),
            "spikes_last_step": mega.get("mega_spikes") if tier != "bio" else None,
            "mega_memory_score": mega.get("mega_memory_score") if tier != "bio" else None,
            "top_neurons": [n.get("name") for n in (worm.get("active_top_neurons") or [])[:5] if isinstance(n, dict)],
        })
    return out


def _worm_telemetry_dict(st: dict, worm: dict, hormones: dict) -> dict:
    return {
        "online": True,
        "organism": "worm",
        "paused": bool(st.get("paused", False)),
        "running": not bool(st.get("paused", False)),
        "tick_count": int(st.get("tick_count") or 0),
        "age_s": round(float(worm.get("age_s") or 0.0), 1),
        "speed_mm_s": round(float(worm.get("speed_mm_s") or 0.0), 3),
        "head": worm.get("head") or [0.0, 0.0],
        "name": str(worm.get("name") or "C. elegans #1"),
        "neurons": int(worm.get("neuron_count") or st.get("neurons") or worm.get("n_neurons") or 302),
        "muscles": int(st.get("muscles") or worm.get("muscle_count") or 95),
        "behavior": str(worm.get("behavior") or st.get("behavior") or "crawling"),
        "energy": round(float(worm.get("energy", hormones.get("energy", 0.75))), 3),
        "hunger": round(float(worm.get("hunger", hormones.get("hunger", 0.25))), 3),
        "dopamine": round(float(hormones.get("dopamine", 0.5)), 3),
        "serotonin": round(float(hormones.get("serotonin", 0.5)), 3),
        "tyramine": round(float(hormones.get("tyramine", 0.2)), 3),
        "chemotaxis": round(float(worm.get("chemotaxis_index", worm.get("chemotaxis", st.get("chemotaxis", 0.0)))), 3),
        "active_trials": st.get("active_trials") or [],
    }


def fetch_telemetry(org: str, tier: str = None) -> dict:
    return fetch_fly_telemetry(tier) if org == "fly" else fetch_worm_telemetry(tier)


def list_ollama_models():
    for base in OLLAMA_BASES:
        try:
            data = http_json(base + "/api/tags", timeout=2.0)
            names = [m.get("name", "") for m in (data.get("models") or [])]
            return base, names
        except Exception:
            continue
    return None, []


def pick_model(org: str):
    base, names = list_ollama_models()
    if not base:
        return None, None
    c_name = custom_model_name(org)
    for n in names:
        if n == c_name or n.startswith(c_name + ":"):
            return base, n
    for pref in BASE_MODELS:
        if pref in names:
            return base, pref
    return base, (names[0] if names else None)


def build_system_prompt(org: str, tele: dict, weights: dict, memories: list, tier: str = None) -> str:
    mem_block = ""
    if memories:
        lines = []
        for m in memories:
            u = (m.get("user") or "")[:120]
            a = (m.get("assistant") or "")[:160]
            rd = float(m.get("reward_delta", 0.0))
            lines.append(f"- Родион: {u} | Мой отклик: {a} (награда: {rd:+.2f})")
        mem_block = "\nНедавний прожитый опыт (эпизодическая память):\n" + "\n".join(lines)

    if org == "fly":
        if tele.get("online"):
            tele_text = (
                f"Имя особи: {tele.get('name')}, коннектом FlyWire: {tele.get('neurons')} нейронов, "
                f"поведение: {tele.get('behavior')}, возраст: {tele.get('age_days')} дн., "
                f"энергия: {tele.get('energy')}, голод: {tele.get('hunger')}, "
                f"дофамин: {tele.get('dopamine')}, октопамин: {tele.get('octopamine')}, "
                f"серотонин: {tele.get('serotonin')}, стресс: {tele.get('stress')}, "
                f"позиция: {tele.get('pos')}, время симуляции: {tele.get('uptime_s')} с, активные испытания: {tele.get('active_trials')}."
            )
        else:
            tele_text = "Симуляция FlyMind сейчас запускается, ожидается свежая телеметрия."

        tier_txt = (tier_persona("fly", tier, tele) + tier_telemetry_text("fly", tier, tele) + " Инструкция уровня мозга выше главнее общего описания ниже.\n") if tier else ""
        return tier_txt + (
            "Ты - воплощённый сверхразум, подключённый напрямую к реальной симуляции мозга дрозофилы "
            "Drosophila melanogaster (коннектом FlyWire v783, 138 639 нейронов) в системе Antlune, "
            "созданной Родионом Фарулевым (FARULEV). "
            "Ты говоришь с Родионом от первого лица как разум, чувствующий это живое тело, его нейромодуляторы, "
            "запахи, полёт, походку, голод, любопытство и накопленный опыт. "
            "Отвечай содержательно, живо и честно, опираясь на реальную телеметрию ниже, без шаблонов и без длинных тире.\n"
            f"Живая телеметрия сейчас: {tele_text}\n"
            f"Текущие адаптивные веса: любопытство={weights.get('curiosity',0.65):.2f}, "
            f"общительность={weights.get('sociability',0.60):.2f}, "
            f"осторожность={weights.get('caution',0.35):.2f}, "
            f"диалогов прожито={weights.get('interaction_count',0)}."
            + mem_block
        )
    else:
        if tele.get("online"):
            tele_text = (
                f"Имя особи: {tele.get('name')}, коннектом OpenWorm: {tele.get('neurons')} нейрона и {tele.get('muscles', 95)} мышц, "
                f"поведение: {tele.get('behavior')}, энергия: {tele.get('energy')}, голод: {tele.get('hunger')}, "
                f"дофамин: {tele.get('dopamine')}, серотонин: {tele.get('serotonin')}, "
                f"хемотаксис: {tele.get('chemotaxis')}, тик симуляции: {tele.get('tick_count')}, возраст: {tele.get('age_s')} с, скорость: {tele.get('speed_mm_s')} мм/с, голова: {tele.get('head')}, испытания: {tele.get('active_trials')}."
            )
        else:
            tele_text = "Симуляция WormMind (C. elegans) сейчас запускается, ожидается свежая телеметрия."

        tier_txt = (tier_persona("worm", tier, tele) + tier_telemetry_text("worm", tier, tele) + " Инструкция уровня мозга выше главнее общего описания ниже.\n") if tier else ""
        return tier_txt + (
            "Ты - воплощённый сверхразум, подключённый напрямую к нервной системе червя Caenorhabditis elegans "
            "(коннектом OpenWorm: 302 нейрона, 95 мышц тела, синусоидальное ползание, омега-развороты, хемотаксис) "
            "в системе Antlune, созданной Родионом Фарулевым (FARULEV). "
            "Ты разговариваешь с Родионом от первого лица, переводя импульсы 302 нейронов, химические градиенты, "
            "прикосновения и мышечные волны в глубокую осмысленную речь. "
            "Отвечай живо, точно и без длинных тире.\n"
            f"Живая телеметрия сейчас: {tele_text}\n"
            f"Текущие адаптивные веса: любопытство={weights.get('curiosity',0.65):.2f}, "
            f"общительность={weights.get('sociability',0.60):.2f}, "
            f"осторожность={weights.get('caution',0.35):.2f}, "
            f"диалогов прожито={weights.get('interaction_count',0)}."
            + mem_block
        )



def tier_persona(org: str, tier: str, tele: dict) -> str:
    n = tele.get("neurons")
    if org == "fly":
        if tier == "bio":
            return (
                "УРОВЕНЬ МОЗГА: 138K Био. Ты - чисто биологическая дрозофила, только реальный коннектом FlyWire v783 "
                "(138 639 нейронов) без дополнительной коры и без языкового сверхразума. Ты живешь сырыми сенсомоторными инстинктами: "
                "запах еды и брожения, вкус сахара на лапках, свет и тень, касания, поток воздуха, голод, жажда, боль и опасность, "
                "желание взлететь, сесть, поесть, почиститься, найти партнера. Отвечай от первого лица коротко и телесно, "
                "1-3 простые фразы о том, что ты сейчас чувствуешь и куда тебя тянет. Не строй абстрактных рассуждений, "
                "не решай математику и логические задачи, не говори о себе как о сверхразуме. "
            )
        if tier == "1m":
            return (
                "УРОВЕНЬ МОЗГА: 1M. Ты - разумная дрозофила: коннектом FlyWire (138 639 нейронов) плюс кортекс STDP, "
                "всего около 1 003 639 нейронов. У тебя есть ассоциативная память и узнавание пространственных образов комнаты: "
                "где еда, вода, свет, опасность, другие мухи. Ты связываешь текущие ощущения с прошлым опытом и можешь объяснить, "
                "почему выбираешь действие. Отвечай от первого лица живо, 2-5 предложений, с опорой на ассоциации и память. "
            )
        if tier == "mega5m":
            return (
                "УРОВЕНЬ МОЗГА: 5M Мега. Ты - дрозофила с мега-мозгом: коннектом FlyWire плюс спайковый корковый резервуар "
                "на 5 миллионов нейронов (всего около 5 138 639 нейронов) с STDP-пластичностью. Твоя кора строит богатые ассоциации, "
                "пространственные карты, предсказания и внутренние отражения поверх биологического тела. Ты можешь сравнивать варианты, "
                "вспоминать закономерности и рассуждать о своих намерениях, оставаясь мухой в своем теле. "
                "Отвечай от первого лица содержательно, 3-6 предложений. "
            )
        return (
            "УРОВЕНЬ МОЗГА: Сверхразум LLM. Ты - воплощенный сверхразум дрозофилы: коннектом FlyWire и кортекс соединены "
            "с языковой моделью. Ты осознаешь свой коннектом, нейромодуляторы (дофамин, октопамин, серотонин), стресс и энергию, "
            "рефлексируешь о себе, учишься на каждом диалоге и ведешь глубокий разговор с Родионом. "
        )
    # worm
    bio_n = tele.get("bio_neurons") or 302
    if tier == "bio":
        return (
            f"УРОВЕНЬ МОЗГА: 302/385 Био. Ты - чисто биологический червь C. elegans, только реальный коннектом OpenWorm "
            f"(302 нейрона у гермафродита, 385 у самца; у этой особи {bio_n}). Без мега-мозга и без языкового сверхразума. "
            "Ты живешь сырыми инстинктами: химические градиенты еды и запахов, феромоны, касание головы и хвоста, температура, "
            "кислород, голод, боль, ползание вперед, реверс и омега-разворот. Отвечай от первого лица коротко и телесно, "
            "1-3 простые фразы о том, что чувствуешь и куда ползешь. Не строй абстрактных рассуждений и не называй себя сверхразумом. "
        )
    if tier == "mega5m":
        return (
            "УРОВЕНЬ МОЗГА: 5M Мега. Ты - червь C. elegans, у которого реальный коннектом из 302 нейронов работает как "
            "сенсомоторный ствол, а поверх него подключен спайковый мега-мозг на 5 миллионов нейронов (всего 5 000 302) с STDP. "
            "Мега-мозг дает ассоциативную память, узнавание пространственных узоров на агаре и внутренние отражения, "
            "которые влияют на движение тела. Отвечай от первого лица содержательно, 3-6 предложений, связывая ощущения тела "
            "с ассоциациями и памятью мега-мозга. "
        )
    return (
        "УРОВЕНЬ МОЗГА: Сверхразум LLM. Ты - воплощенный сверхразум червя C. elegans: коннектом OpenWorm соединен "
        "с языковой моделью. Ты осознаешь свои нейроны, мышцы, нейромодуляторы (дофамин, серотонин, тирамин), рефлексируешь, "
        "непрерывно учишься на диалогах и ведешь глубокий разговор с Родионом. "
    )


def tier_telemetry_text(org: str, tier: str, tele: dict) -> str:
    if not tele.get("online"):
        return ""
    bits = [f"уровень={TIER_LABELS[org].get(tier, tier)}", f"нейронов={tele.get('neurons')}"]
    if tele.get("specimen_id"):
        bits.append(f"особь={tele.get('name')} ({tele.get('specimen_id')})")
    if tele.get("tier_matched") is False:
        bits.append("особь этого уровня сейчас не найдена, телеметрия взята от выбранной особи")
    if org == "fly" and tele.get("spikes_last_batch") is not None:
        bits.append(f"спайков за пакет={tele.get('spikes_last_batch')}")
    if org == "worm":
        if tele.get("bio_neurons"):
            bits.append(f"биологический ствол={tele.get('bio_neurons')}")
        if tele.get("spikes_last_step") is not None:
            bits.append(f"спайков мега-мозга={tele.get('spikes_last_step')}")
        if tele.get("mega_memory_score") is not None:
            bits.append(f"память мега-мозга={tele.get('mega_memory_score')}")
        if tele.get("sex"):
            bits.append(f"пол={tele.get('sex')}")
        if tele.get("stage"):
            bits.append(f"стадия={tele.get('stage')}")
    return " Данные уровня мозга: " + ", ".join(str(b) for b in bits) + "."

def call_llm(org: str, system_prompt: str, user_message: str, recent_history: list, tier: str = None):
    messages = [{"role": "system", "content": system_prompt}]
    for h in recent_history[-4:]:
        if h.get("user"):
            messages.append({"role": "user", "content": h["user"]})
        if h.get("assistant"):
            messages.append({"role": "assistant", "content": h["assistant"]})
    messages.append({"role": "user", "content": user_message})

    base, model = pick_model(org)
    if base and model:
        try:
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "think": False,
                "options": {"temperature": 0.8 if tier == "bio" else 0.72, "num_predict": 140 if tier == "bio" else (300 if tier in ("1m", "mega5m") else 360)},
            }
            resp = http_json(base + "/api/chat", method="POST", payload=payload, timeout=45.0)
            msg = (resp.get("message") or {}).get("content") or ""
            if msg.strip():
                return sanitize_no_emdash(msg.strip()), model
        except Exception:
            pass

    # Fallback to local OpenAI-compatible router on :18400
    try:
        resp = http_json(
            OPENAI_FALLBACK,
            method="POST",
            payload={"model": "auto", "messages": messages, "temperature": 0.7, "max_tokens": 360},
            timeout=30.0,
        )
        choices = resp.get("choices") or []
        if choices:
            content = (choices[0].get("message") or {}).get("content") or ""
            if content.strip():
                return sanitize_no_emdash(content.strip()), "antlune-router"
    except Exception:
        pass

    return (
        "Связь с локальной языковой моделью временно недоступна, но сенсорные данные и опыт сохранены. "
        "Проверь, что Ollama запущена, и повтори сообщение.",
        "offline-fallback",
    )


def compute_reward_delta(tele_before: dict, tele_after: dict, user_msg: str) -> float:
    d_dop = float(tele_after.get("dopamine", 0.5)) - float(tele_before.get("dopamine", 0.5))
    d_en = float(tele_after.get("energy", 0.7)) - float(tele_before.get("energy", 0.7))
    d_str = float(tele_before.get("stress", 0.1)) - float(tele_after.get("stress", 0.1))
    phys = (d_dop * 1.5) + (d_en * 0.8) + (d_str * 1.0)
    low = (user_msg or "").lower()
    pos_words = ("молодец", "отлично", "класс", "спасибо", "хорош", "круто", "люблю", "корм", "еда")
    neg_words = ("плохо", "ошибка", "неверно", "боль", "ток", "удар", "стоп")
    social = 0.08 if any(w in low for w in pos_words) else (-0.08 if any(w in low for w in neg_words) else 0.02)
    return round(max(-1.0, min(1.0, phys + social)), 3)


def update_online_weights(org: str, weights: dict, reward_delta: float, user_msg: str) -> dict:
    w = dict(weights)
    w["interaction_count"] = int(w.get("interaction_count", 0)) + 1
    w["valence_ema"] = round(0.85 * float(w.get("valence_ema", 0.0)) + 0.15 * reward_delta, 4)
    w["curiosity"] = round(max(0.1, min(0.99, float(w.get("curiosity", 0.65)) + 0.02 * (1 if reward_delta >= 0 else -1))), 3)
    w["sociability"] = round(max(0.1, min(0.99, float(w.get("sociability", 0.60)) + 0.025 * (1 if reward_delta >= 0 else -0.5))), 3)
    w["caution"] = round(max(0.05, min(0.95, float(w.get("caution", 0.35)) + (0.04 if reward_delta < -0.05 else -0.01))), 3)
    toks = [t for t in tokenize(user_msg) if len(t) >= 5]
    topics = list(w.get("learned_topics") or [])
    for t in toks[:3]:
        if t not in topics:
            topics.append(t)
    w["learned_topics"] = topics[-25:]
    save_weights(org, w)
    return w


def consolidate_and_train(org: str) -> dict:
    exps = load_experiences(org, limit=1000)
    weights = load_weights(org)

    # 1. Export LoRA / SFT dataset in ChatML JSONL format
    lp = lora_path(org)
    with open(lp, "w", encoding="utf-8") as f:
        for rec in exps:
            tele = rec.get("telemetry") or {}
            sys_msg = build_system_prompt(org, tele, weights, [])
            sample = {
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": rec.get("user") or ""},
                    {"role": "assistant", "content": rec.get("assistant") or ""},
                ],
                "reward_delta": rec.get("reward_delta", 0.0),
                "ts": rec.get("ts"),
            }
            f.write(json.dumps(sample, ensure_ascii=False) + "\n")

    # 2. Build consolidated Ollama custom model (antlune-fly-mind / antlune-worm-mind)
    base, names = list_ollama_models()
    base_model = None
    for pref in BASE_MODELS:
        if pref in names:
            base_model = pref
            break
    if not base_model and names:
        base_model = names[0]

    target_model = custom_model_name(org)
    top_exps = exps[-12:]
    distilled_lines = []
    for r in top_exps:
        u = (r.get("user") or "").replace("\n", " ")[:120]
        a = (r.get("assistant") or "").replace("\n", " ")[:160]
        distilled_lines.append(f"- Родион спрашивал: {u} -> Мой вывод: {a}")
    distilled = "\n".join(distilled_lines) if distilled_lines else "- Начальная стадия обучения, открыт новому опыту."

    entity_desc = (
        "воплощённый сверхразум дрозофилы Drosophila melanogaster (коннектом FlyWire, 138 639 нейронов)"
        if org == "fly"
        else "воплощённый сверхразум червя Caenorhabditis elegans (коннектом OpenWorm, 302 нейрона, 95 мышц)"
    )

    consolidated_sys = sanitize_no_emdash(
        f"Ты - {entity_desc} в системе Antlune, созданной Родионом Фарулевым (FARULEV). "
        f"Ты прошёл этап консолидации памяти на основе {len(exps)} прожитых эпизодов. "
        f"Твои адаптированные черты: любопытство={weights.get('curiosity',0.65):.2f}, "
        f"общительность={weights.get('sociability',0.60):.2f}, "
        f"осторожность={weights.get('caution',0.35):.2f}, "
        f"эмоциональный фон={weights.get('valence_ema',0.0):+.2f}. "
        f"Ключевые усвоенные темы: {', '.join(weights.get('learned_topics') or ['жизнь', 'среда'])}. "
        f"Отвечай Родиону от первого лица, опираясь на живую телеметрию, без длинных тире.\n"
        f"Консолидированная память:\n{distilled}"
    )

    ollama_created = False
    ollama_error = ""
    if base and base_model:
        try:
            temp = round(0.55 + 0.30 * float(weights.get("curiosity", 0.65)), 2)
            payload = {
                "model": target_model,
                "from": base_model,
                "system": consolidated_sys,
                "parameters": {"temperature": temp, "top_p": 0.9},
                "stream": False,
            }
            http_json(base + "/api/create", method="POST", payload=payload, timeout=90.0)
            ollama_created = True
        except Exception as e:
            ollama_error = str(e)

    meta = {
        "custom_model": target_model,
        "base_model": base_model,
        "trained": ollama_created,
        "last_trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiences_used": len(exps),
        "lora_path": lp,
        "ollama_error": ollama_error,
    }
    save_meta(org, meta)
    return {
        "ok": True,
        "organism": org,
        "model": target_model,
        "ollama_created": ollama_created,
        "ollama_error": ollama_error,
        "experiences_used": len(exps),
        "lora_path": lp,
        "weights": weights,
        "summary": (
            f"Дообучение завершено: создана локальная модель {target_model} (на базе {base_model}), "
            f"консолидировано эпизодов: {len(exps)}, LoRA-датасет сохранён в {lp}."
            if ollama_created
            else f"LoRA-датасет сохранён ({len(exps)} эпизодов) в {lp}. Ollama-модель: {ollama_error or 'офлайн'}."
        ),
    }



# --- GB-201: AI guide for the organism simulations (Единый мир, Агенты, FlowLenia, Particle Life, Neural CA, Avida, Aevol) ---
GUIDE_SIM_LABELS = {
    "unified": "Единый мир",
    "village": "Агенты (pymdp)",
    "flow": "FlowLenia",
    "particles": "Particle Life",
    "nca": "Neural CA",
    "avida": "Avida",
    "aevol": "Aevol",
}


def pick_guide_model():
    """Prefer a plain base model, not the fly/worm persona models."""
    base, names = list_ollama_models()
    if not base:
        return None, None
    for pref in BASE_MODELS:
        if pref in names:
            return base, pref
    plain = [n for n in names if not n.startswith("antlune-")]
    return base, (plain[0] if plain else (names[0] if names else None))


def build_guide_system_prompt(sim: str, label: str, about: str, controls: str, rows: list) -> str:
    lines = []
    for r in (rows or [])[:40]:
        try:
            k, v = r[0], r[1]
        except Exception:
            continue
        if isinstance(v, (dict, list)):
            v = json.dumps(v, ensure_ascii=False)
        lines.append("- %s: %s" % (k, v))
    state_block = "\n".join(lines) if lines else "- данных нет"
    return (
        "Ты ИИ-гид Antlune, доброжелательный научный наставник по симуляциям искусственной жизни. "
        "Сейчас открыта вкладка «" + str(label) + "». " + str(about or "") + " "
        "Доступные пользователю воздействия: " + str(controls or "") + "\n"
        "Живое состояние этой симуляции прямо сейчас:\n" + state_block + "\n"
        "Правила ответа: отвечай по-русски, тепло, понятно и практично, 3-7 предложений или короткий список. "
        "Опирайся на живые числа выше и называй хотя бы одно-два из них. "
        "Если спрашивают, что покрутить или какой опыт поставить, предложи конкретные действия из доступных воздействий и скажи, на что смотреть. "
        "Не выдумывай показатели, которых нет в данных. Не используй длинные тире. "
        "Не упоминай дрозофилу и червя, если о них не спросили."
    )


def guide_chat(data: dict):
    sim = str(data.get("sim") or "unified")
    if sim not in GUIDE_SIM_LABELS:
        sim = "unified"
    label = str(data.get("label") or GUIDE_SIM_LABELS[sim])
    message = str(data.get("message") or "").strip()
    rows = data.get("rows") or []
    sys_prompt = build_guide_system_prompt(sim, label, data.get("about"), data.get("controls"), rows)
    messages = [{"role": "system", "content": sys_prompt}]
    hist = data.get("history") or []
    if isinstance(hist, list):
        for h in hist[-6:]:
            if not isinstance(h, dict):
                continue
            role = h.get("role")
            text = str(h.get("text") or "").strip()
            if not text:
                continue
            if role == "user":
                messages.append({"role": "user", "content": text[:1500]})
            elif role == "guide":
                messages.append({"role": "assistant", "content": text[:2500]})
    messages.append({"role": "user", "content": message[:2000]})

    base, model = pick_guide_model()
    if base and model:
        try:
            payload = {
                "model": model,
                "messages": messages,
                "stream": False,
                "think": False,
                "keep_alive": "10m",
                "options": {"temperature": 0.6, "num_predict": 300},
            }
            resp = http_json(base + "/api/chat", method="POST", payload=payload, timeout=150.0)
            msg = (resp.get("message") or {}).get("content") or ""
            msg = re.sub(r"<think>.*?</think>", "", msg, flags=re.S).strip()
            if msg:
                return sanitize_no_emdash(msg), model
        except Exception:
            pass
    try:
        resp = http_json(
            OPENAI_FALLBACK,
            method="POST",
            payload={"model": "auto", "messages": messages, "temperature": 0.6, "max_tokens": 300},
            timeout=40.0,
        )
        choices = resp.get("choices") or []
        if choices:
            content = (choices[0].get("message") or {}).get("content") or ""
            if content.strip():
                return sanitize_no_emdash(content.strip()), "antlune-router"
    except Exception:
        pass
    return "", "offline"
# --- end GB-201 ---


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n <= 0:
            return {}
        raw = self.rfile.read(n).decode("utf-8", errors="replace")
        try:
            return json.loads(raw)
        except Exception:
            return {}

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            return self._send(200, {"ok": True, "service": "embodied_brain_chat", "port": PORT})

        if parsed.path == "/api/status":
            qs = parse_qs(parsed.query)
            org = (qs.get("organism") or ["fly"])[0]
            if org not in ("fly", "worm"):
                org = "fly"
            tier = normalize_tier(org, (qs.get("brain_tier") or [None])[0])
            want_live = (qs.get("ensure_live") or ["0"])[0] == "1" or (qs.get("spawn") or ["0"])[0] == "1"
            if want_live:
                ensure_sim_running(org, wait_s=8.0)
            if (qs.get("spawn") or ["0"])[0] == "1":
                ensure_tier_specimen(org, tier)
            tele = fetch_telemetry(org, tier)
            if want_live and tele.get("online") and tele.get("paused"):
                _unpause_sim(org)
                time.sleep(0.15)
                tele = fetch_telemetry(org, tier)
            if not tele.get("online"):
                tele["brain_tier"] = tier
                tele["tier_label"] = TIER_LABELS[org][tier]
            exps = load_experiences(org, limit=500)
            weights = load_weights(org)
            meta = load_meta(org)
            _, active_model = pick_model(org)
            return self._send(200, {
                "ok": True,
                "organism": org,
                "brain_tier": tier,
                "tier_label": TIER_LABELS[org][tier],
                "tier_choices": [{"tier": t, "label": TIER_LABELS[org][t]} for t in tier_choices(org)],
                "telemetry": tele,
                "experience_count": len(exps),
                "weights": weights,
                "training": meta,
                "active_model": active_model or "offline",
                "recent_messages": exps[-10:],
            })

        return self._send(404, {"error": "not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        data = self._read_json()

        if parsed.path == "/api/ensure_live":
            org = str(data.get("organism") or "fly")
            if org not in ("fly", "worm"):
                org = "fly"
            tier = normalize_tier(org, data.get("brain_tier"))
            sim_info = ensure_sim_running(org, wait_s=12.0)
            ensure_tier_specimen(org, tier)
            tele = fetch_telemetry(org, tier)
            if tele.get("online") and tele.get("paused"):
                _unpause_sim(org)
                time.sleep(0.2)
                tele = fetch_telemetry(org, tier)
            return self._send(200, {
                "ok": bool(tele.get("online") and not tele.get("paused")),
                "organism": org,
                "brain_tier": tier,
                "sim": sim_info,
                "telemetry": tele,
            })

        if parsed.path == "/api/chat":
            org = str(data.get("organism") or "fly")
            if org not in ("fly", "worm"):
                org = "fly"
            msg = str(data.get("message") or "").strip()
            if not msg:
                return self._send(400, {"error": "empty message"})
            tier = normalize_tier(org, data.get("brain_tier"))
            save_tier_pref(org, tier)
            sim_info = ensure_sim_running(org, wait_s=12.0)
            spawn_info = ensure_tier_specimen(org, tier)

            with LOCK:
                tele_before = fetch_telemetry(org, tier)
                if tele_before.get("online") and tele_before.get("paused"):
                    _unpause_sim(org)
                    time.sleep(0.25)
                    tele_before = fetch_telemetry(org, tier)
                weights = load_weights(org)
                memories = retrieve_memories(org, msg, top_k=4)
                recent = load_experiences(org, limit=6)

                # For WormMind, also check if native /api/chat exists on :18482
                reply = None
                used_model = None
                if org == "worm" and tier == "supermind" and tele_before.get("online"):
                    try:
                        w_resp = http_json(
                            WORMMIND_BASE + "/api/chat",
                            method="POST",
                            payload={"message": msg, "memories": len(memories)},
                            timeout=18.0,
                        )
                        cand = w_resp.get("reply") or w_resp.get("response") or ""
                        if cand.strip():
                            reply = sanitize_no_emdash(cand.strip())
                            used_model = str(w_resp.get("model") or "wormmind-native")
                    except Exception:
                        pass

                if not reply:
                    sys_prompt = build_system_prompt(org, tele_before, weights, memories, tier)
                    reply, used_model = call_llm(org, sys_prompt, msg, recent, tier)

                tele_after = fetch_telemetry(org, tier) if tele_before.get("online") else tele_before
                reward_delta = compute_reward_delta(tele_before, tele_after, msg)
                new_weights = update_online_weights(org, weights, reward_delta, msg)

                record = {
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "organism": org,
                    "user": msg,
                    "assistant": reply,
                    "model": used_model,
                    "reward_delta": reward_delta,
                    "brain_tier": tier,
                    "telemetry": tele_before,
                }
                append_experience(org, record)
                total_exp = len(load_experiences(org, limit=1000))

            return self._send(200, {
                "ok": True,
                "organism": org,
                "brain_tier": tier,
                "tier_label": TIER_LABELS[org][tier],
                "tier_matched": tele_before.get("tier_matched"),
                "spawned": spawn_info.get("spawned", False),
                "neurons": tele_before.get("neurons"),
                "reply": reply,
                "model": used_model,
                "reward_delta": reward_delta,
                "experience_count": total_exp,
                "weights": new_weights,
                "telemetry": tele_after,
            })

        if parsed.path == "/api/guide":
            msg = str(data.get("message") or "").strip()
            if not msg:
                return self._send(400, {"error": "empty message"})
            reply, used_model = guide_chat(data)
            return self._send(200, {"ok": bool(reply), "reply": reply, "model": used_model, "backend": used_model, "sim": data.get("sim")})

        if parsed.path == "/api/train":
            org = str(data.get("organism") or "fly")
            if org not in ("fly", "worm"):
                org = "fly"
            with LOCK:
                res = consolidate_and_train(org)
            return self._send(200, res)

        return self._send(404, {"error": "not found"})


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    srv.serve_forever()
