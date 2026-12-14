// The roulette wheel on the TV, drawn on a canvas. Every position is a pure
// function of the server clock and the round's timestamps, so a TV that
// reloads mid-spin picks the animation up where it is.

import { WHEELS, colorOf, labelOf } from '/shared/rules.js';

const TAU = Math.PI * 2;
const WHEEL_SPEED = 0.32; // rad/s; the rotor always turns slowly clockwise
const BALL_SPEED = 10.5; // rad/s at launch, anticlockwise
const BALL_DECEL = 0.55; // rad/s^2 while the ball rolls free on the track

// Radii as fractions of the wheel radius.
const RIM_INNER = 0.93;
const TRACK = 0.866;
const DEFLECTORS = 0.828;
const NUM_OUTER = 0.8;
const NUM_INNER = 0.665;
const POCKET_INNER = 0.545;
const BALL_POCKET = 0.605;
const BALL_SIZE = 0.03;

const FILL = { red: '#b5122b', black: '#17181b', green: '#0d7a42' };
const DEEP = { red: '#5e0915', black: '#08090a', green: '#05452a' };

function wrap(a) {
  // into (-PI, PI]
  a = ((a + Math.PI) % TAU + TAU) % TAU - Math.PI;
  return a <= -Math.PI ? a + TAU : a;
}

function makeCanvas(px) {
  const c = document.createElement('canvas');
  c.width = px;
  c.height = px;
  return c;
}

export class WheelView {
  constructor(canvas) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.type = 'european';
    this.px = 0;
    this.layers = null;
    this.spin = null;
    this.rest = null;
  }

  setType(type) {
    if (WHEELS[type] && type !== this.type) {
      this.type = type;
      this.layers = null;
    }
  }

  resize(px) {
    px = Math.max(64, Math.round(px));
    if (px === this.px) return;
    this.px = px;
    this.canvas.width = px;
    this.canvas.height = px;
    this.layers = null;
  }

  /** Feed the latest round; history is the list of past numbers. */
  update(round, history) {
    const spinning = round.phase === 'spinning' || (round.phase === 'result' && round.result != null);
    this.spin = spinning && round.spinStartAt
      ? {
        start: round.spinStartAt,
        pathStart: round.pathStartAt,
        land: round.landAt,
        result: round.result,
        seed: round.seed || 0,
      }
      : null;
    this.rest = history.length ? history[history.length - 1] : null;
  }

  pocketAngle(n) {
    const order = WHEELS[this.type].order;
    const i = order.indexOf(n);
    return (i < 0 ? 0 : i) * (TAU / order.length) - Math.PI / 2;
  }

  wheelAngle(t) {
    return ((t / 1000) * WHEEL_SPEED) % TAU;
  }

  freeBall(t) {
    const s = this.spin;
    const tau = Math.min(15, Math.max(0, (t - s.start) / 1000));
    const start = ((s.seed % 997) / 997) * TAU;
    return {
      angle: start - (BALL_SPEED * tau - 0.5 * BALL_DECEL * tau * tau),
      speed: -(BALL_SPEED - BALL_DECEL * tau),
    };
  }

  /** Where the ball is at server time t: { angle, r, lift, speed } or null. */
  ballAt(t) {
    const s = this.spin;
    const resting = (n) => ({ angle: this.wheelAngle(t) + this.pocketAngle(n), r: BALL_POCKET, lift: 0, speed: 0 });
    if (!s || t < s.start) return this.rest == null ? null : resting(this.rest);
    if (s.result == null || !s.pathStart || t < s.pathStart) {
      const f = this.freeBall(t);
      return { angle: f.angle, r: TRACK, lift: 0, speed: Math.abs(f.speed) };
    }
    if (t >= s.land) return resting(s.result);

    // From pathStart the ball moves relative to the rotor along a smooth curve
    // that starts at the free-spin speed and comes to rest in the result pocket.
    const D = (s.land - s.pathStart) / 1000;
    const f = this.freeBall(s.pathStart);
    const phi0 = f.angle - this.wheelAngle(s.pathStart);
    const v = f.speed - WHEEL_SPEED;
    const nominal = (v * D) / 2;
    const travel = nominal + wrap(this.pocketAngle(s.result) - (phi0 + nominal));
    const u = (t - s.pathStart) / 1000 / D;
    let phi = phi0 + travel * (3 * u * u - 2 * u * u * u) + v * D * (u - 2 * u * u + u * u * u);
    let r = TRACK;
    let lift = 0;
    if (u >= 0.52 && u < 0.74) {
      const k = (u - 0.52) / 0.22;
      r = TRACK - (TRACK - BALL_POCKET) * k * k;
    } else if (u >= 0.74) {
      const k = (u - 0.74) / 0.26;
      const fade = (1 - k) * (1 - k);
      lift = Math.abs(Math.sin(3 * Math.PI * k)) * fade;
      r = BALL_POCKET + 0.07 * lift;
      phi += 0.05 * Math.sin(4 * Math.PI * k) * fade;
    }
    const speed = Math.abs(v * (1 - u));
    return { angle: phi + this.wheelAngle(t), r, lift, speed };
  }

  landed(t) {
    return Boolean(this.spin && this.spin.result != null && t >= this.spin.land);
  }

  render() {
    const px = this.px;
    const order = WHEELS[this.type].order;
    const n = order.length;
    const step = TAU / n;
    const c = px / 2;
    const R = c * 0.985;
    const font = '"Avenir Next", "Helvetica Neue", "Segoe UI", Arial, sans-serif';

    // Bowl: the wooden rim and the ball track. It never turns.
    const bowl = makeCanvas(px);
    let g = bowl.getContext('2d');
    g.translate(c, c);
    let grad = g.createRadialGradient(0, 0, R * 0.9, 0, 0, R);
    grad.addColorStop(0, '#2c1406');
    grad.addColorStop(0.35, '#7b4119');
    grad.addColorStop(0.7, '#5a2d0f');
    grad.addColorStop(1, '#1e0c03');
    g.fillStyle = grad;
    g.beginPath();
    g.arc(0, 0, R, 0, TAU);
    g.fill();
    g.strokeStyle = 'rgba(246,227,161,0.55)';
    g.lineWidth = R * 0.008;
    g.beginPath();
    g.arc(0, 0, R * 0.995, 0, TAU);
    g.stroke();
    grad = g.createRadialGradient(0, 0, R * NUM_OUTER, 0, 0, R * RIM_INNER);
    grad.addColorStop(0, '#0f0c0a');
    grad.addColorStop(0.35, '#3a2f27');
    grad.addColorStop(0.75, '#5b4b3e');
    grad.addColorStop(1, '#231a14');
    g.fillStyle = grad;
    g.beginPath();
    g.arc(0, 0, R * RIM_INNER, 0, TAU);
    g.fill();
    g.strokeStyle = '#d9b45a';
    g.lineWidth = R * 0.012;
    g.beginPath();
    g.arc(0, 0, R * RIM_INNER, 0, TAU);
    g.stroke();
    g.strokeStyle = 'rgba(255,255,255,0.08)';
    g.lineWidth = R * 0.004;
    g.beginPath();
    g.arc(0, 0, R * TRACK, 0, TAU);
    g.stroke();
    for (let i = 0; i < 8; i++) {
      g.save();
      g.rotate((i * TAU) / 8 + TAU / 16);
      g.translate(0, -R * DEFLECTORS);
      const w = R * 0.022;
      const h = R * (i % 2 ? 0.05 : 0.035);
      grad = g.createLinearGradient(-w, 0, w, 0);
      grad.addColorStop(0, '#8a6a22');
      grad.addColorStop(0.5, '#f6e3a1');
      grad.addColorStop(1, '#8a6a22');
      g.fillStyle = grad;
      g.beginPath();
      g.moveTo(0, -h);
      g.lineTo(w, 0);
      g.lineTo(0, h);
      g.lineTo(-w, 0);
      g.closePath();
      g.fill();
      g.restore();
    }

    // Rotor: numbers, pockets, frets, cone and turret. Turned every frame.
    const rotor = makeCanvas(px);
    g = rotor.getContext('2d');
    g.translate(c, c);
    for (let i = 0; i < n; i++) {
      const a0 = i * step - Math.PI / 2 - step / 2;
      const a1 = a0 + step;
      const col = colorOf(order[i]);
      g.fillStyle = FILL[col];
      g.beginPath();
      g.arc(0, 0, R * NUM_OUTER, a0, a1);
      g.arc(0, 0, R * NUM_INNER, a1, a0, true);
      g.closePath();
      g.fill();
      grad = g.createRadialGradient(0, 0, R * POCKET_INNER, 0, 0, R * NUM_INNER);
      grad.addColorStop(0, DEEP[col]);
      grad.addColorStop(1, FILL[col]);
      g.fillStyle = grad;
      g.beginPath();
      g.arc(0, 0, R * NUM_INNER, a0, a1);
      g.arc(0, 0, R * POCKET_INNER, a1, a0, true);
      g.closePath();
      g.fill();
    }
    g.strokeStyle = '#d9b45a';
    for (let i = 0; i < n; i++) {
      const a = i * step - Math.PI / 2 - step / 2;
      g.lineWidth = R * 0.006;
      g.beginPath();
      g.moveTo(Math.cos(a) * R * POCKET_INNER, Math.sin(a) * R * POCKET_INNER);
      g.lineTo(Math.cos(a) * R * NUM_OUTER, Math.sin(a) * R * NUM_OUTER);
      g.stroke();
    }
    for (const [rr, w] of [[NUM_OUTER, 0.012], [NUM_INNER, 0.008], [POCKET_INNER, 0.012]]) {
      g.lineWidth = R * w;
      g.beginPath();
      g.arc(0, 0, R * rr, 0, TAU);
      g.stroke();
    }
    g.fillStyle = '#ffffff';
    g.textAlign = 'center';
    g.textBaseline = 'middle';
    g.font = `700 ${Math.round(R * 0.064)}px ${font}`;
    for (let i = 0; i < n; i++) {
      g.save();
      g.rotate(i * step);
      g.translate(0, -R * ((NUM_OUTER + NUM_INNER) / 2));
      g.fillText(labelOf(order[i]), 0, R * 0.003);
      g.restore();
    }
    grad = g.createRadialGradient(-R * 0.12, -R * 0.15, R * 0.05, 0, 0, R * POCKET_INNER);
    grad.addColorStop(0, '#9a5a2a');
    grad.addColorStop(0.55, '#6a3414');
    grad.addColorStop(1, '#3a1807');
    g.fillStyle = grad;
    g.beginPath();
    g.arc(0, 0, R * (POCKET_INNER - 0.006), 0, TAU);
    g.fill();
    g.strokeStyle = 'rgba(217,180,90,0.7)';
    g.lineWidth = R * 0.006;
    for (const rr of [0.42, 0.25]) {
      g.beginPath();
      g.arc(0, 0, R * rr, 0, TAU);
      g.stroke();
    }
    for (let k = 0; k < 4; k++) {
      g.save();
      g.rotate((k * TAU) / 4 + Math.PI / 4);
      grad = g.createLinearGradient(-R * 0.02, 0, R * 0.02, 0);
      grad.addColorStop(0, '#8a6a22');
      grad.addColorStop(0.5, '#f6e3a1');
      grad.addColorStop(1, '#8a6a22');
      g.fillStyle = grad;
      g.beginPath();
      g.moveTo(-R * 0.018, 0);
      g.lineTo(-R * 0.008, -R * 0.33);
      g.lineTo(R * 0.008, -R * 0.33);
      g.lineTo(R * 0.018, 0);
      g.closePath();
      g.fill();
      g.beginPath();
      g.arc(0, -R * 0.34, R * 0.03, 0, TAU);
      g.fill();
      g.restore();
    }
    grad = g.createRadialGradient(-R * 0.03, -R * 0.04, R * 0.01, 0, 0, R * 0.1);
    grad.addColorStop(0, '#fff6cf');
    grad.addColorStop(0.5, '#d9b45a');
    grad.addColorStop(1, '#6b4f14');
    g.fillStyle = grad;
    g.beginPath();
    g.arc(0, 0, R * 0.095, 0, TAU);
    g.fill();

    // Gloss over everything.
    const gloss = makeCanvas(px);
    g = gloss.getContext('2d');
    grad = g.createRadialGradient(c * 0.62, c * 0.5, 0, c * 0.62, c * 0.5, c * 1.1);
    grad.addColorStop(0, 'rgba(255,255,255,0.10)');
    grad.addColorStop(0.5, 'rgba(255,255,255,0.03)');
    grad.addColorStop(1, 'rgba(255,255,255,0)');
    g.fillStyle = grad;
    g.beginPath();
    g.arc(c, c, R, 0, TAU);
    g.fill();

    this.layers = { bowl, rotor, gloss, R, step };
  }

  draw(t) {
    if (!this.px) return;
    if (!this.layers) this.render();
    const { bowl, rotor, gloss, R, step } = this.layers;
    const g = this.ctx;
    const c = this.px / 2;
    g.clearRect(0, 0, this.px, this.px);
    g.drawImage(bowl, 0, 0);
    const wa = this.wheelAngle(t);
    g.save();
    g.translate(c, c);
    g.rotate(wa);
    g.drawImage(rotor, -c, -c);
    if (this.landed(t)) {
      const a = this.pocketAngle(this.spin.result);
      const pulse = 0.55 + 0.45 * Math.sin(t / 220);
      g.strokeStyle = `rgba(255,224,130,${0.5 + 0.5 * pulse})`;
      g.lineWidth = R * 0.014;
      g.shadowColor = '#ffd76a';
      g.shadowBlur = R * 0.06;
      g.beginPath();
      g.arc(0, 0, R * NUM_OUTER, a - step / 2, a + step / 2);
      g.arc(0, 0, R * POCKET_INNER, a + step / 2, a - step / 2, true);
      g.closePath();
      g.stroke();
      g.shadowBlur = 0;
    }
    g.restore();

    const ball = this.ballAt(t);
    if (ball) {
      if (ball.speed > 3) {
        for (let k = 3; k >= 1; k--) {
          const ghost = this.ballAt(t - k * 14);
          if (ghost) this.drawBall(ghost, R, 0.12 * (4 - k));
        }
      }
      this.drawBall(ball, R, 1);
    }
    g.drawImage(gloss, 0, 0);
  }

  drawBall(ball, R, alpha) {
    const g = this.ctx;
    const c = this.px / 2;
    const x = c + Math.cos(ball.angle) * ball.r * R;
    const y = c + Math.sin(ball.angle) * ball.r * R;
    const br = R * BALL_SIZE * (1 + ball.lift * 0.18);
    g.save();
    g.globalAlpha = alpha;
    if (alpha === 1) {
      g.fillStyle = 'rgba(0,0,0,0.45)';
      g.beginPath();
      g.ellipse(x + br * (0.3 + ball.lift * 0.5), y + br * (0.45 + ball.lift * 0.6), br, br * 0.85, 0, 0, TAU);
      g.fill();
    }
    const grad = g.createRadialGradient(x - br * 0.35, y - br * 0.4, br * 0.08, x, y, br);
    grad.addColorStop(0, '#ffffff');
    grad.addColorStop(0.5, '#ececec');
    grad.addColorStop(1, '#8f8f8f');
    g.fillStyle = grad;
    g.beginPath();
    g.arc(x, y, br, 0, TAU);
    g.fill();
    g.restore();
  }
}
