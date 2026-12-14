// TV sound: the ball rolling and dropping, a chime for winners, and the
// croupier's voice through the browser's speech synthesis. Everything is
// synthesised, so there are no audio files.

export class Sound {
  constructor() {
    this.ctx = null;
    this.noise = null;
    this.enabled = false;
    this.voiceName = null;
  }

  get ready() {
    return Boolean(this.ctx && this.enabled);
  }

  /** Browsers only allow audio after a click or key press. */
  unlock() {
    if (!this.ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return false;
      this.ctx = new AC();
      const len = this.ctx.sampleRate * 2;
      this.noise = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const data = this.noise.getChannelData(0);
      for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
    }
    this.ctx.resume();
    this.enabled = true;
    if ('speechSynthesis' in window) {
      // Some browsers only load voices after first use.
      window.speechSynthesis.getVoices();
    }
    return true;
  }

  /** Seconds from now on the audio clock. */
  at(delayMs) {
    return this.ctx.currentTime + Math.max(0, delayMs) / 1000;
  }

  /** The ball rolling from now until it lands `durationMs` later. */
  roll(durationMs) {
    if (!this.ready || durationMs < 300) return;
    const ctx = this.ctx;
    const start = this.at(0);
    const end = this.at(durationMs);
    const src = ctx.createBufferSource();
    src.buffer = this.noise;
    src.loop = true;
    const band = ctx.createBiquadFilter();
    band.type = 'bandpass';
    band.Q.value = 0.9;
    band.frequency.setValueAtTime(2600, start);
    band.frequency.exponentialRampToValueAtTime(700, end);
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(0.0001, start);
    gain.gain.exponentialRampToValueAtTime(0.16, start + 0.25);
    gain.gain.setValueAtTime(0.16, Math.max(start + 0.3, end - 2.2));
    gain.gain.exponentialRampToValueAtTime(0.0001, end);
    src.connect(band).connect(gain).connect(ctx.destination);
    src.start(start);
    src.stop(end + 0.05);
    // The ball skipping across the frets just before it settles.
    const clicks = [-1.6, -1.15, -0.8, -0.55, -0.35, -0.2, -0.08];
    for (const offset of clicks) this.click(durationMs + offset * 1000, 0.25 + Math.random() * 0.15);
  }

  click(delayMs, volume = 0.3) {
    if (!this.ready || delayMs < 0) return;
    const ctx = this.ctx;
    const t = this.at(delayMs);
    const src = ctx.createBufferSource();
    src.buffer = this.noise;
    const hp = ctx.createBiquadFilter();
    hp.type = 'highpass';
    hp.frequency.value = 2200;
    const gain = ctx.createGain();
    gain.gain.setValueAtTime(volume, t);
    gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.035);
    src.connect(hp).connect(gain).connect(ctx.destination);
    src.start(t, Math.random());
    src.stop(t + 0.05);
  }

  chime() {
    if (!this.ready) return;
    const ctx = this.ctx;
    [659.25, 830.61, 987.77, 1318.5].forEach((freq, i) => {
      const t = this.at(i * 110);
      const osc = ctx.createOscillator();
      osc.type = 'triangle';
      osc.frequency.value = freq;
      const gain = ctx.createGain();
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.12, t + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.9);
      osc.connect(gain).connect(ctx.destination);
      osc.start(t);
      osc.stop(t + 1);
    });
  }

  say(text) {
    if (!this.enabled || !('speechSynthesis' in window)) return;
    const synth = window.speechSynthesis;
    const voices = synth.getVoices();
    const voice = voices.find((v) => v.lang === 'en-GB' && /daniel|serena|kate|arthur|google uk/i.test(v.name))
      || voices.find((v) => v.lang === 'en-GB')
      || voices.find((v) => v.lang && v.lang.startsWith('en'));
    const u = new SpeechSynthesisUtterance(text);
    if (voice) u.voice = voice;
    u.rate = 0.95;
    u.pitch = 1;
    u.volume = 1;
    synth.cancel();
    synth.speak(u);
  }
}
