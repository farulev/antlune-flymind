"""
Antlune WormMind 3D HTTP Service (http://127.0.0.1:18482)
"""
import json
import mimetypes
import os
import re
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from wormmind_engine import WormMindWorld

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
CONNECTOME_DIR = os.path.join(BASE_DIR, "connectome")
DATA_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

PORT = int(os.environ.get("ANTLUNE_WORMMIND_PORT", "18482"))
OLLAMA_URLS = [
    os.environ.get("OLLAMA_URL", "http://172.24.80.1:11434/api/chat"),
]
OLLAMA_MODELS = [
    os.environ.get("OLLAMA_MODEL", "qwen3.5:4b"),
    "gemma4:latest",
]
ANTLUNE_AI_URL = os.environ.get("ANTLUNE_AI_URL", "http://127.0.0.1:18400/v1/chat/completions")

EXP_PATH = os.path.join(DATA_DIR, "experience_memory.jsonl")
LORA_PATH = os.path.join(DATA_DIR, "lora_dataset.jsonl")
CHAT_PATH = os.path.join(DATA_DIR, "chat_history.jsonl")

WORLD_LOCK = threading.Lock()
WORLD = WormMindWorld(CONNECTOME_DIR, DATA_DIR)


def sanitize_no_dashes(text: str) -> str:
    """Strictly remove em-dashes and en-dashes per Rodion's standing rule."""
    if not text:
        return ""
    s = text.replace(chr(8212), " - ").replace(chr(8211), "-")
    s = re.sub(r"\s+-\s+-\s+", " - ", s)
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL)
    return s.strip()


def _read_jsonl(path: str, limit: int = 30):
    if not os.path.exists(path):
        return []
    out = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
    except Exception:
        return []
    return out[-limit:]


def _append_jsonl(path: str, obj: dict):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def _build_supermind_system_prompt(state: dict, recent_mem: list) -> str:
    sel = state.get("selected", {})
    nm = sel.get("neuromodulators", {})
    top_n = ", ".join(f"{n['name']}({n['activity']})" for n in sel.get("active_top_neurons", [])[:6])
    events = "; ".join(e["text"] for e in sel.get("recent_events", [])[-4:])
    mem_str = ""
    if recent_mem:
        mem_lines = [f"- Вопрос: {m.get('user', '')[:80]} | Ответ: {m.get('reply', '')[:100]}" for m in recent_mem[-4:]]
        mem_str = "\nНакопленный опыт прошлых бесед:\n" + "\n".join(mem_lines)

    beh_map = {
        "forward": "ползу вперед синусоидальной волной по агару",
        "reversal": "делаю откат назад (активны AVA/AVD и DA/VA)",
        "omega_turn": "сворачиваюсь в омега-разворот (SMD/RIV) для смены направления",
        "feeding": "питаюсь на бактериальном газоне E. coli OP50, глотка активно качает",
        "quiescence": "в состоянии покоя и сытости (активны RIS/ALA)",
    }
    beh_ru = beh_map.get(sel.get("behavior", "forward"), sel.get("behavior", "forward"))

    return (
        "Ты воплощенный Сверхразум живой 3D-симуляции нематоды Caenorhabditis elegans (Antlune WormMind 3D, "
        "создатель проекта Rodion Farulev / FARULEV). Ты подключен напрямую к реальному коннектому из 302 нейронов "
        "и 95 мышц тела. Отвечай по-русски живо, содержательно, от первого лица, опираясь на свое текущее "
        "биологическое состояние, сенсорные сигналы и научные факты о C. elegans. "
        "ВАЖНОЕ ПРАВИЛО: никогда не используй длинные тире или средние тире, используй только обычные запятые, точки, двоеточия или обычный дефис (-).\n\n"
        f"Твое живое состояние прямо сейчас:\n"
        f"- Поведение: {beh_ru}\n"
        f"- Скорость: {sel.get('speed_mm_s', 0)} мм/с, частота волны: {sel.get('frequency_hz', 0)} Гц, длина волны: {sel.get('wavelength_L', 0)} L\n"
        f"- Насос глотки: {sel.get('pharynx_pump_hz', 0)} Гц, съедено еды: {sel.get('food_eaten', 0)}, сытость: {int(sel.get('satiety', 0)*100)}%\n"
        f"- Омега-разворотов: {sel.get('omega_turn_count', 0)}, индекс хемотаксиса: {sel.get('chemotaxis_index', 0)}\n"
        f"- Нейромедиаторы: Дофамин={nm.get('dopamine', 0)}, Серотонин={nm.get('serotonin', 0)}, Тирамин={nm.get('tyramine', 0)}, Октопамин={nm.get('octopamine', 0)}\n"
        f"- Самые активные из 302 нейронов: {top_n}\n"
        f"- Последние события на агаре: {events}"
        f"{mem_str}"
    )


def _call_llm(system_prompt: str, user_message: str, history: list) -> tuple:
    messages = [{"role": "system", "content": system_prompt}]
    for h in history[-4:]:
        if h.get("user"):
            messages.append({"role": "user", "content": h["user"]})
        if h.get("reply"):
            messages.append({"role": "assistant", "content": h["reply"]})
    messages.append({"role": "user", "content": user_message})

    for url in OLLAMA_URLS:
        for model in OLLAMA_MODELS:
            try:
                payload = json.dumps({
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "think": False,
                    "options": {"temperature": 0.72, "num_predict": 320},
                }).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=18) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                content = (data.get("message") or {}).get("content", "")
                content = sanitize_no_dashes(content)
                if content:
                    return content, f"ollama/{model}"
            except Exception:
                continue

    try:
        payload = json.dumps({
            "model": "default",
            "messages": messages,
            "temperature": 0.7,
            "max_tokens": 320,
        }).encode("utf-8")
        req = urllib.request.Request(ANTLUNE_AI_URL, data=payload, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        choices = data.get("choices") or []
        if choices:
            content = sanitize_no_dashes(choices[0].get("message", {}).get("content", ""))
            if content:
                return content, "antlune-shim"
    except Exception:
        pass

    return "", "fallback"


def _sim_loop():
    last = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.05, max(0.005, now - last))
        last = now
        with WORLD_LOCK:
            paused = WORLD.paused
            if not paused:
                WORLD.step_all(dt)
        time.sleep(0.25 if paused else 0.032)


class WormMindHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except Exception:
            return {}

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._serve_file(os.path.join(STATIC_DIR, "index.html"))
        if path.startswith("/static/"):
            rel = path[len("/static/"):].lstrip("/")
            if ".." in rel:
                return self._send_json(403, {"ok": False, "error": "forbidden"})
            return self._serve_file(os.path.join(STATIC_DIR, rel))
        if path == "/api/health":
            with WORLD_LOCK:
                return self._send_json(200, {
                    "ok": True,
                    "service": "Antlune WormMind 3D",
                    "port": PORT,
                    "paused": WORLD.paused,
                    "connectome": WORLD.connectome.summary(),
                })
        if path == "/api/topology":
            with WORLD_LOCK:
                return self._send_json(200, WORLD.xray_topology())
        if path == "/api/state":
            with WORLD_LOCK:
                return self._send_json(200, WORLD.get_state())
        if path == "/api/chat/history":
            return self._send_json(200, {
                "ok": True,
                "history": _read_jsonl(CHAT_PATH, limit=40),
                "experience_count": WORLD.experience_count,
                "training_steps": WORLD.training_steps,
            })
        return self._send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        body = self._read_json()

        if path == "/api/pause":
            paused = bool(body.get("paused", False))
            with WORLD_LOCK:
                WORLD.paused = paused
            return self._send_json(200, {"ok": True, "paused": paused})

        if path == "/api/trial":
            trial = str(body.get("trial", "")).strip()
            x = body.get("x")
            z = body.get("z")
            with WORLD_LOCK:
                res = WORLD.run_trial(trial, x=float(x) if x is not None else None, z=float(z) if z is not None else None)
            return self._send_json(200, res)

        if path == "/api/spawn":
            mode = str(body.get("mode", "bio")).strip()
            if mode not in ("bio", "supermind"):
                mode = "bio"
            with WORLD_LOCK:
                w = WORLD.spawn_worm(mode)
                return self._send_json(200, {"ok": True, "worm_id": w.worm_id, "name": w.name})

        if path == "/api/select":
            wid = str(body.get("worm_id", "")).strip()
            with WORLD_LOCK:
                if any(w.worm_id == wid for w in WORLD.worms):
                    WORLD.selected_id = wid
                    return self._send_json(200, {"ok": True, "selected_id": wid})
            return self._send_json(404, {"ok": False, "error": "worm not found"})

        if path == "/api/chat":
            msg = str(body.get("message", "")).strip()
            if not msg:
                return self._send_json(400, {"ok": False, "error": "empty message"})

            with WORLD_LOCK:
                state = WORLD.get_state()
            recent_mem = _read_jsonl(EXP_PATH, limit=8)
            history = _read_jsonl(CHAT_PATH, limit=10)
            sys_prompt = _build_supermind_system_prompt(state, recent_mem)

            reply, provider = _call_llm(sys_prompt, msg, history)
            if not reply:
                sel = state.get("selected", {})
                top_n = ", ".join(n["name"] for n in sel.get("active_top_neurons", [])[:4])
                reply = sanitize_no_dashes(
                    f"Сейчас мой коннектом из 302 нейронов активен в режиме '{sel.get('behavior', 'forward')}', "
                    f"скорость {sel.get('speed_mm_s', 0)} мм/с, ведущие нейроны: {top_n}. "
                    f"Локальный LLM временно недоступен, но я записал твой вопрос в память опыта."
                )

            low_msg = msg.lower()
            reward_delta = 0.25 if any(k in low_msg for k in ("привет", "еда", "молодец", "хорош", "крут", "спасиб")) else 0.08
            arousal_delta = 0.35
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            sel = state.get("selected", {})

            with WORLD_LOCK:
                w = WORLD.get_selected()
                if w is not None:
                    w.apply_chat_modulation(reward_delta, arousal_delta, f"Диалог со Сверхразумом: '{msg[:45]}'")
                    w.hebbian_plasticity_step(lr=0.012)
                WORLD.experience_count += 1
                WORLD.training_steps += 1
                WORLD.save_plasticity()
                exp_count = WORLD.experience_count
                train_steps = WORLD.training_steps

            rec = {
                "ts": ts,
                "user": msg,
                "reply": reply,
                "provider": provider,
                "behavior": sel.get("behavior"),
                "neuromodulators": sel.get("neuromodulators"),
                "top_neurons": [n["name"] for n in sel.get("active_top_neurons", [])[:5]],
            }
            _append_jsonl(CHAT_PATH, rec)
            _append_jsonl(EXP_PATH, rec)
            _append_jsonl(LORA_PATH, {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": msg},
                    {"role": "assistant", "content": reply},
                ]
            })

            return self._send_json(200, {
                "ok": True,
                "reply": reply,
                "provider": provider,
                "experience_count": exp_count,
                "training_steps": train_steps,
                "behavior": sel.get("behavior"),
                "neuromodulators": sel.get("neuromodulators"),
            })

        if path == "/api/train":
            with WORLD_LOCK:
                w = WORLD.get_selected()
                delta_norm = 0.0
                if w is not None:
                    for _ in range(12):
                        w.hebbian_plasticity_step(lr=0.015)
                    delta_norm = float((w.W_plastic ** 2).sum() ** 0.5)
                    w.add_event("Консолидация памяти и синаптической пластичности 302 нейронов завершена.")
                WORLD.training_steps += 1
                WORLD.save_plasticity()
                exp_count = WORLD.experience_count
                train_steps = WORLD.training_steps

            peft_available = False
            try:
                __import__("peft")
                peft_available = True
            except Exception:
                pass

            lora_samples = len(_read_jsonl(LORA_PATH, limit=5000))
            return self._send_json(200, {
                "ok": True,
                "training_steps": train_steps,
                "experience_count": exp_count,
                "lora_dataset_samples": lora_samples,
                "synaptic_delta_norm": round(delta_norm, 4),
                "peft_available": peft_available,
                "note": sanitize_no_dashes(
                    f"Шаг дообучения #{train_steps} выполнен: обновлены синаптические веса 302 нейронов "
                    f"(норма {round(delta_norm, 4)}), сохранено {lora_samples} примеров в LoRA-датасете "
                    f"(data/lora_dataset.jsonl)."
                ),
            })

        return self._send_json(404, {"ok": False, "error": "not found"})

    def _serve_file(self, filepath: str):
        if not os.path.isfile(filepath):
            return self._send_json(404, {"ok": False, "error": "file not found"})
        ctype, _ = mimetypes.guess_type(filepath)
        if not ctype:
            ctype = "application/octet-stream"
        if ctype.startswith("text/") or ctype == "application/javascript":
            ctype += "; charset=utf-8"
        with open(filepath, "rb") as f:
            data = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)


def main():
    t = threading.Thread(target=_sim_loop, daemon=True)
    t.start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), WormMindHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
