// One local socket for the entire arena. The HTTP server can become ready before CUDA.
// Probe in parallel with the display assets. Never race cold CUDA startup against WASM.
const listeners = new Map();
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
let socket, pending;
const decoder = new TextDecoder();

function onPacket({ data }) {
  let m;
  if (typeof data === 'string') {
    m = JSON.parse(data);
    if (m.type === 'pose') {
      m.xpos = new Float32Array(m.xpos);
      m.xquat = new Float32Array(m.xquat);
    }
  } else {
    const n = new DataView(data).getUint32(0, true);
    m = JSON.parse(decoder.decode(new Uint8Array(data, 4, n)));
    const bytes = new Uint8Array(data, 4 + n);
    m.trace = new Float32Array(bytes.length);
    for (let i = 0; i < bytes.length; i++) m.trace[i] = bytes[i] / 255;
    if (m.eyes) m.eyes = m.eyes.map(values => new Float32Array(values));
  }
  const proxy = listeners.get(m.id);
  if (m.type === 'error') proxy?.onerror?.(new Error(m.error || m.message || 'Ошибка симуляции'));
  else proxy?.onmessage?.({ data: m });
}

function connect(port) {
  return new Promise((resolve, reject) => {
    const ws = new WebSocket('ws://127.0.0.1:' + port);
    ws.binaryType = 'arraybuffer';
    const timer = setTimeout(() => ws.close(), 3000);
    ws.onmessage = onPacket;
    ws.onopen = () => { clearTimeout(timer); socket = ws; resolve(); };
    ws.onclose = () => {
      clearTimeout(timer);
      if (socket !== ws) return reject(new Error('Нет соединения с движком CUDA'));
      socket = null;
      // Do not silently replace a running organism with a new one.
      for (const proxy of listeners.values()) proxy.onerror?.(new Error('Связь с движком CUDA потеряна'));
      listeners.clear();
    };
  });
}

async function startNative() {
  const started = performance.now();
  let attempts = 0;
  while (performance.now() - started < 90000) {
    try {
      const r = await fetch('/api/flymind/native', { cache: 'no-store', signal: AbortSignal.timeout(3000) });
      if (r.status === 404 || !r.headers.get('content-type')?.includes('application/json')) return;
      const info = await r.json();
      if (info.status === 'error') {
        console.warn('Native FlyMind unavailable', info.error);
        return;
      }
      if (info.status === 'ready') {
        const port = Number(info.port);
        if (!Number.isInteger(port) || port < 1 || port > 65535) return;
        await connect(port);
        return;
      }
      if (info.status !== 'loading') return;
      attempts = 0;
    } catch (e) {
      if (++attempts >= 3) { console.warn('Native FlyMind unavailable', e); return; }
    }
    await delay(200);
  }
  console.warn('Native FlyMind startup timeout');
}

export function prepareNative() {
  return pending ??= startNative();
}

class NativeFlyWorker {
  constructor() { this.native = true; this.id = null; }
  postMessage(m) {
    if (m.type === 'init') {
      this.id = m.id;
      listeners.set(this.id, this);
    }
    if (this.id !== null && socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ ...m, id: this.id }));
    }
  }
  terminate() {
    this.postMessage({ type: 'remove' });
    listeners.delete(this.id);
    this.id = null;
  }
}

export function createFlyWorker() {
  if (socket?.readyState === WebSocket.OPEN) return new NativeFlyWorker();
  return new Worker(new URL('./fly.worker.js', import.meta.url), { type: 'module' });
}
