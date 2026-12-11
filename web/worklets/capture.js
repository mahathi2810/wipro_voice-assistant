// Microphone capture: runs on the audio rendering thread.
// Low-pass (anti-alias) -> resample to 16 kHz -> PCM16 frames of 20 ms -> main thread.
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.target = 16000;
    this.ratio = sampleRate / this.target;
    this.frameLen = 320; // 20 ms at 16 kHz
    this.frame = new Int16Array(this.frameLen);
    this.n = 0;
    this.buf = new Float32Array(0);
    this.pos = 0;
    this.sumSq = 0;
    // 2nd-order Butterworth low-pass at 7 kHz (RBJ cookbook)
    const fc = Math.min(7000, sampleRate * 0.45);
    const w0 = (2 * Math.PI * fc) / sampleRate;
    const alpha = Math.sin(w0) / (2 * Math.SQRT1_2);
    const cos = Math.cos(w0);
    const a0 = 1 + alpha;
    this.b0 = (1 - cos) / 2 / a0;
    this.b1 = (1 - cos) / a0;
    this.b2 = this.b0;
    this.a1 = (-2 * cos) / a0;
    this.a2 = (1 - alpha) / a0;
    this.x1 = this.x2 = this.y1 = this.y2 = 0;
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    const filtered = new Float32Array(ch.length);
    for (let i = 0; i < ch.length; i++) {
      const x = ch[i];
      const y = this.b0 * x + this.b1 * this.x1 + this.b2 * this.x2 - this.a1 * this.y1 - this.a2 * this.y2;
      this.x2 = this.x1; this.x1 = x; this.y2 = this.y1; this.y1 = y;
      filtered[i] = y;
    }
    const merged = new Float32Array(this.buf.length + filtered.length);
    merged.set(this.buf, 0);
    merged.set(filtered, this.buf.length);
    while (this.pos + 1 < merged.length) {
      const i = this.pos | 0;
      const f = this.pos - i;
      const s = merged[i] * (1 - f) + merged[i + 1] * f;
      this.sumSq += s * s;
      this.frame[this.n++] = Math.max(-32768, Math.min(32767, Math.round(s * 32767)));
      if (this.n === this.frameLen) {
        const out = this.frame;
        this.port.postMessage({ pcm: out.buffer, rms: Math.sqrt(this.sumSq / this.frameLen) }, [out.buffer]);
        this.frame = new Int16Array(this.frameLen);
        this.n = 0;
        this.sumSq = 0;
      }
      this.pos += this.ratio;
    }
    const drop = Math.floor(this.pos);
    this.buf = merged.slice(drop);
    this.pos -= drop;
    return true;
  }
}

registerProcessor("capture", CaptureProcessor);
