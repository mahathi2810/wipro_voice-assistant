// Browser client: captures mic + webcam, streams them over one WebSocket,
// plays the agent's audio as it arrives and flushes it instantly on `interrupt`.

const AUDIO_IN = 0x01, VIDEO_IN = 0x02, AUDIO_OUT = 0x11, HEADER = 16;
const $ = (id) => document.getElementById(id);

const ui = {
  conn: $("conn"), state: $("state"), rtt: $("rtt"), start: $("startBtn"), reset: $("resetBtn"),
  camToggle: $("camToggle"), cam: $("cam"), camPh: $("camPlaceholder"), fps: $("fpsBadge"), keep: $("keepBadge"),
  mic: $("micLevel"), vad: $("vadLevel"), kfs: $("keyframes"), chat: $("chat"), form: $("textForm"),
  input: $("textInput"), ttfab: $("ttfab"), timeline: $("timeline"), breakdown: $("breakdown"),
  sessionTable: $("sessionTable"), visionTable: $("visionTable"), engineTable: $("engineTable"),
};

// ------------------------------------------------------------------ transport
class Link {
  constructor(onMessage, onStatus) {
    this.onMessage = onMessage;
    this.onStatus = onStatus;
    this.sessionId = sessionStorage.getItem("vagent.session") || "";
    this.ws = null;
    this.seq = { [AUDIO_IN]: 0, [VIDEO_IN]: 0 };
    this.backoff = 500;
    this.closedByUser = false;
  }
  connect() {
    this.closedByUser = false;
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws?session=${this.sessionId}`);
    ws.binaryType = "arraybuffer";
    ws.onopen = () => {
      this.backoff = 500;
      this.onStatus(true);
      this.sendJSON({ type: "hello", client: "browser", sample_rate: 16000, ua: navigator.userAgent });
    };
    ws.onmessage = (e) => this.onMessage(e.data);
    ws.onclose = () => {
      this.onStatus(false);
      if (!this.closedByUser) setTimeout(() => this.connect(), (this.backoff = Math.min(this.backoff * 2, 8000)));
    };
    this.ws = ws;
  }
  close() { this.closedByUser = true; this.ws && this.ws.close(); }
  get open() { return this.ws && this.ws.readyState === WebSocket.OPEN; }
  sendJSON(obj) { if (this.open) this.ws.send(JSON.stringify(obj)); }
  sendMedia(kind, payload) {
    if (!this.open) return;
    // don't let video pile up behind a slow link; audio always goes
    if (kind === VIDEO_IN && this.ws.bufferedAmount > 256 * 1024) return;
    const buf = new ArrayBuffer(HEADER + payload.byteLength);
    const dv = new DataView(buf);
    dv.setUint8(0, kind);
    dv.setUint32(4, this.seq[kind]++ >>> 0, true);
    dv.setFloat64(8, performance.now(), true);
    new Uint8Array(buf, HEADER).set(new Uint8Array(payload));
    this.ws.send(buf);
  }
}

// ------------------------------------------------------------------ playback
class Player {
  constructor(ctx, onEvent) {
    this.ctx = ctx;
    this.onEvent = onEvent;
    this.out = ctx.createGain();
    this.out.connect(ctx.destination);
    this.sources = new Set();
    this.rid = -1;
    this.cancelled = new Set();
    this.nextTime = 0;
    this.startTime = null;
  }
  push(rid, sampleRate, pcm) {
    if (this.cancelled.has(rid)) return;          // stale packet of an interrupted reply
    if (rid !== this.rid) { this.rid = rid; this.nextTime = 0; this.startTime = null; }
    const f = new Float32Array(pcm.length);
    for (let i = 0; i < pcm.length; i++) f[i] = pcm[i] / 32768;
    const buf = this.ctx.createBuffer(1, f.length, sampleRate);
    buf.copyToChannel(f, 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;
    src.connect(this.out);
    const t = Math.max(this.ctx.currentTime + 0.015, this.nextTime);
    if (this.startTime === null) { this.startTime = t; this.onEvent("started", rid, 0); }
    src.start(t);
    this.nextTime = t + buf.duration;
    this.sources.add(src);
    src.onended = () => {
      this.sources.delete(src);
      if (this.sources.size === 0 && rid === this.rid && !this.cancelled.has(rid)) this.onEvent("drained", rid, this.playedMs());
    };
  }
  playedMs() {
    if (this.startTime === null) return 0;
    return Math.max(0, Math.min(this.nextTime, this.ctx.currentTime) - this.startTime) * 1000;
  }
  stop(rid) {
    const played = rid === this.rid ? this.playedMs() : 0;
    this.cancelled.add(rid);
    for (const s of this.sources) { try { s.stop(); } catch (_) { /* already ended */ } }
    this.sources.clear();
    this.nextTime = 0;
    return played;
  }
}

// ------------------------------------------------------------------ capture
class Capture {
  constructor(link) {
    this.link = link;
    this.ctx = null;
    this.stream = null;
    this.fps = 2;
    this.videoOn = true;
    this.timer = null;
    this.canvas = document.createElement("canvas");
  }
  async start() {
    this.ctx = new AudioContext({ latencyHint: "interactive" });
    await this.ctx.audioWorklet.addModule("worklets/capture.js");
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 15 } },
    });
    const src = this.ctx.createMediaStreamSource(this.stream);
    const node = new AudioWorkletNode(this.ctx, "capture");
    const sink = this.ctx.createGain();
    sink.gain.value = 0;
    src.connect(node).connect(sink).connect(this.ctx.destination);
    node.port.onmessage = (e) => {
      this.link.sendMedia(AUDIO_IN, e.data.pcm);
      ui.mic.style.width = `${Math.min(100, e.data.rms * 400)}%`;
    };
    ui.cam.srcObject = this.stream;
    ui.camPh.style.display = "none";
    this.loop();
    return this.ctx;
  }
  setFps(fps) { this.fps = fps; ui.fps.textContent = `${fps} fps`; }
  loop() {
    const tick = () => {
      this.timer = setTimeout(tick, 1000 / this.fps);
      const v = ui.cam;
      if (!this.videoOn || !v.videoWidth || !this.link.open) return;
      const scale = Math.min(1, 640 / v.videoWidth);
      this.canvas.width = Math.round(v.videoWidth * scale);
      this.canvas.height = Math.round(v.videoHeight * scale);
      this.canvas.getContext("2d").drawImage(v, 0, 0, this.canvas.width, this.canvas.height);
      this.canvas.toBlob((b) => b && b.arrayBuffer().then((ab) => this.link.sendMedia(VIDEO_IN, ab)), "image/jpeg", 0.7);
    };
    tick();
  }
  stop() {
    clearTimeout(this.timer);
    this.stream && this.stream.getTracks().forEach((t) => t.stop());
    this.ctx && this.ctx.close();
    ui.cam.srcObject = null;
    ui.camPh.style.display = "";
  }
}

// ------------------------------------------------------------------ app state + UI
const app = {
  link: null, capture: null, player: null, running: false,
  partialEl: null, agentEls: new Map(), keyframes: new Map(),
  turns: [], bargeins: [], engines: {}, vision: {}, specHits: 0, specTotal: 0, pingTimer: null,
};

function scrollChat() { ui.chat.scrollTop = ui.chat.scrollHeight; }
function el(tag, cls, text) { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
function clearHint() { const h = ui.chat.querySelector(".hint"); if (h) h.remove(); }

function showPartial(text) {
  clearHint();
  if (!app.partialEl) { app.partialEl = el("div", "msg user partial"); ui.chat.appendChild(app.partialEl); }
  app.partialEl.textContent = text;
  scrollChat();
}
function userTurn(text) {
  clearHint();
  const m = app.partialEl || el("div", "msg user");
  m.className = "msg user";
  m.textContent = text;
  if (!app.partialEl) ui.chat.appendChild(m);
  app.partialEl = null;
  scrollChat();
}
function agentText(rid, delta) {
  let m = app.agentEls.get(rid);
  if (!m) { clearHint(); m = el("div", "msg agent"); m.dataset.text = ""; ui.chat.appendChild(m); app.agentEls.set(rid, m); }
  m.dataset.text += delta;
  m.textContent = m.dataset.text;
  scrollChat();
}
function agentInterrupted(rid, heard) {
  const m = app.agentEls.get(rid);
  if (!m) return;
  const full = m.dataset.text || "";
  m.classList.add("cut");
  m.textContent = "";
  const h = (heard || "").trim();
  if (h && full.startsWith(h.slice(0, Math.min(20, h.length)))) {
    m.append(el("span", "heard", full.slice(0, h.length)), el("span", "unheard", full.slice(h.length)));
  } else {
    m.append(el("span", "unheard", full));
  }
  m.append(el("span", "tag", "interrupted — struck-through part was never heard"));
}

function setState(s) {
  ui.state.textContent = s.replace("_", " ");
  ui.state.className = `pill st-${s}`;
}

function addKeyframe(k) {
  const card = el("div", "kf new");
  const img = el("img"); img.src = k.thumb; card.appendChild(img);
  const meta = el("div", "meta"); meta.append(el("span", "", `#${k.id} ${k.reason.replace("_", " ")}`), el("span", "", `Δ${Math.round(k.change * 100)}%`));
  const cap = el("div", "cap pending", "describing…");
  card.append(meta, cap);
  ui.kfs.prepend(card);
  app.keyframes.set(k.id, cap);
  while (ui.kfs.children.length > 12) ui.kfs.lastChild.remove();
  const wrap = ui.cam.parentElement; wrap.classList.add("flash"); setTimeout(() => wrap.classList.remove("flash"), 250);
}
function addCaption(c) {
  const cap = app.keyframes.get(c.id);
  if (!cap) return;
  cap.className = "cap";
  cap.textContent = c.text + (c.reused ? "  (reused)" : `  · ${c.ms} ms`);
}

function fmt(v, unit = "") { return v === null || v === undefined ? "—" : `${Math.round(v)}${unit}`; }
function pct(arr, p) {
  const v = arr.filter((x) => x !== null && x !== undefined).sort((a, b) => a - b);
  if (!v.length) return null;
  return v[Math.min(v.length - 1, Math.floor((p / 100) * v.length))];
}
function rows(table, pairs) { table.innerHTML = pairs.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join(""); }

function showTurn(d) {
  app.turns.push(d);
  if (d.speculation === "hit" || d.speculation === "miss") { app.specTotal++; if (d.speculation === "hit") app.specHits++; }
  const t = d.ttfab_ms;
  ui.ttfab.textContent = fmt(t);
  ui.ttfab.className = `big ${t < 500 ? "good" : t < 800 ? "warn" : "bad"}`;
  const tl = d.timeline || {};
  const max = Math.max(600, t || 0, tl.audio_ready || 0) * 1.05;
  const x = (ms) => `${Math.max(0, (ms / max) * 100)}%`;
  ui.timeline.innerHTML = "";
  const bar = (cls, a, b) => { if (a == null || b == null) return; const e = el("div", `bar ${cls}`); e.style.left = x(a); e.style.width = `calc(${x(b)} - ${x(a)})`; ui.timeline.appendChild(e); };
  bar("endpoint", 0, tl.commit);
  bar("pipe", tl.vad_stop, tl.audio_ready);
  const mark = el("div", "mark"); mark.style.left = x(t); ui.timeline.appendChild(mark);
  const budget = el("div", "budget"); budget.style.left = x(500); ui.timeline.appendChild(budget);
  const lbl = (ms, text) => { const e = el("div", "lbl", text); e.style.left = x(ms); ui.timeline.appendChild(e); };
  lbl(0, "speech end"); lbl(500, "500"); if (t) lbl(t, `${Math.round(t)}`);
  ui.breakdown.innerHTML = [
    ["turn detected (endpoint)", d.commit_ms], ["VAD pause → transcript", d.asr_ms],
    ["waited for fresh caption", d.visual_wait_ms], ["LLM first token", d.llm_ttft_ms],
    ["first clause complete", d.first_chunk_ms], ["TTS first audio", d.tts_first_ms],
    ["audio ready (after speech end)", d.audio_ready_ms],
  ].map(([k, v]) => `<span>${k}</span><b>${fmt(v, " ms")}</b>`).join("") +
    `<span>speculation</span><b>${d.speculation}</b><span>visual tokens in prompt</span><b>${d.visual_tokens ?? 0}</b>`;
  updateSession();
}

function updateSession() {
  const tt = app.turns.map((t) => t.ttfab_ms);
  const bc = app.bargeins.map((b) => b.client_stop_ms ?? b.cancel_ms);
  rows(ui.sessionTable, [
    ["turns", app.turns.length],
    ["TTFAB p50 / p90", `${fmt(pct(tt, 50))} / ${fmt(pct(tt, 90))} ms`],
    ["under 500 ms", tt.length ? `${Math.round((100 * tt.filter((x) => x < 500).length) / tt.length)}%` : "—"],
    ["speculation hit rate", app.specTotal ? `${Math.round((100 * app.specHits) / app.specTotal)}%` : "—"],
    ["barge-ins", app.bargeins.length],
    ["barge-in → playback stopped (p50)", `${fmt(pct(bc, 50))} ms`],
  ]);
}

function updateVision(v) {
  app.vision = v;
  ui.keep.textContent = `${v.keyframes}/${v.frames_in} kept`;
  const saved = v.naive_tokens_1fps ? Math.round(100 * (1 - v.vlm_image_tokens / Math.max(1, v.naive_tokens_1fps))) : null;
  rows(ui.visionTable, [
    ["frames received", v.frames_in], ["avg input fps", v.avg_fps_in], ["requested fps", v.requested_fps],
    ["keyframes kept", `${v.keyframes} (${(100 * v.keep_ratio).toFixed(1)}%)`],
    ["captions / reused", `${v.captions} / ${v.captions_reused}`],
    ["avg caption latency", fmt(v.avg_caption_ms, " ms")],
    ["frame analysis cost", `${v.avg_analyze_ms ?? "—"} ms/frame`],
    ["VLM image tokens", v.vlm_image_tokens], ["vs. 1 fps sampling", `${v.naive_tokens_1fps}${saved !== null ? ` (−${saved}%)` : ""}`],
    ["vs. every frame", v.naive_tokens_all_frames],
  ]);
}

function onMessage(data) {
  if (data instanceof ArrayBuffer) {
    const dv = new DataView(data);
    if (dv.getUint8(0) !== AUDIO_OUT) return;
    const rid = dv.getUint32(4, true), sr = dv.getUint32(12, true);
    app.player && app.player.push(rid, sr, new Int16Array(data, HEADER));
    return;
  }
  const m = JSON.parse(data);
  switch (m.type) {
    case "ready":
      app.link.sessionId = m.session_id;
      sessionStorage.setItem("vagent.session", m.session_id);
      app.engines = m.engines;
      rows(ui.engineTable, Object.entries(m.engines).map(([k, v]) => [k, v]));
      break;
    case "state": setState(m.state); break;
    case "vad": ui.vad.style.width = `${Math.round(m.p * 100)}%`; break;
    case "transcript": if (!m.final) showPartial(m.text); break;
    case "user_turn": userTurn(m.text); break;
    case "response.text": agentText(m.response_id, m.delta); break;
    case "interrupt": {
      const played = app.player ? app.player.stop(m.response_id) : 0;
      app.link.sendJSON({ type: "playback", event: "stopped", response_id: m.response_id, played_ms: played });
      break;
    }
    case "response.done": break;
    case "keyframe": addKeyframe(m); break;
    case "caption": addCaption(m); break;
    case "video.rate": app.capture && app.capture.setFps(m.fps); break;
    case "metrics":
      if (m.kind === "turn") showTurn(m.data);
      else if (m.kind === "bargein") {
        app.bargeins.push(m.data);
        agentInterrupted(m.data.response_id, m.data.heard_text);
        updateSession();
      } else if (m.kind === "error") {
        clearHint(); ui.chat.appendChild(el("div", "msg agent cut", `⚠ ${m.data.message}`)); scrollChat();
      }
      break;
    case "stats": if (m.data.vision) updateVision(m.data.vision); break;
    case "pong": ui.rtt.textContent = `rtt ${Math.round(performance.now() - m.t)} ms`; break;
    case "error": console.warn("server:", m.message); break;
  }
}

async function start() {
  ui.start.disabled = true;
  try {
    app.link = new Link(onMessage, (up) => {
      ui.conn.textContent = up ? "connected" : "reconnecting…";
      ui.conn.className = `pill ${up ? "on" : "off"}`;
    });
    app.capture = new Capture(app.link);
    const ctx = await app.capture.start();
    app.player = new Player(ctx, (event, rid, played) =>
      app.link.sendJSON({ type: "playback", event, response_id: rid, played_ms: played }));
    app.capture.setFps(2);
    app.link.connect();
    app.pingTimer = setInterval(() => app.link.sendJSON({ type: "ping", t: performance.now() }), 2000);
    app.running = true;
    ui.start.textContent = "Stop";
    ui.start.className = "stop";
    setState("listening");
  } catch (e) {
    alert(`Could not start: ${e.message}`);
  } finally {
    ui.start.disabled = false;
  }
}

function stop() {
  clearInterval(app.pingTimer);
  app.capture && app.capture.stop();
  app.link && app.link.close();
  app.running = false;
  ui.start.textContent = "Start";
  ui.start.className = "";
  ui.conn.textContent = "offline"; ui.conn.className = "pill off";
  setState("idle");
}

ui.start.onclick = () => (app.running ? stop() : start());
ui.reset.onclick = () => { app.link && app.link.sendJSON({ type: "reset" }); ui.chat.innerHTML = ""; app.agentEls.clear(); };
ui.camToggle.onchange = () => { if (app.capture) app.capture.videoOn = ui.camToggle.checked; };
ui.form.onsubmit = (e) => {
  e.preventDefault();
  const text = ui.input.value.trim();
  if (text && app.link) { app.link.sendJSON({ type: "text", text }); userTurn(text); ui.input.value = ""; }
};
fetch("api/health").then((r) => r.json()).then((h) => rows(ui.engineTable, Object.entries(h.engines))).catch(() => {});
