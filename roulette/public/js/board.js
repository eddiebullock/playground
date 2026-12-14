// The betting layout. The TV draws it lying down with everyone's chips; phones
// draw it standing up (zero at the top) and turn taps into bets.

import { buildSpots, BOARD, hitTest, colorOf, labelOf } from '/shared/rules.js';
import { compact, chipClass } from './ui.js';

const COLS = BOARD.x1 - BOARD.x0; // 14 board units across
const ROWS = BOARD.y1 - BOARD.y0; // 5 board units down

function cellClass(spot) {
  if (spot.kind === 'straight') {
    const n = spot.numbers[0];
    return `num ${colorOf(n)}${n === 0 || n === 37 ? ' zero' : ''}`;
  }
  if (spot.kind === 'column') return 'out col';
  if (spot.kind === 'dozen') return 'out dozen';
  return `out even ev-${spot.key}`;
}

function cellContent(spot) {
  if (spot.kind === 'straight') return `<span>${labelOf(spot.numbers[0])}</span>`;
  if (spot.key === 'red' || spot.key === 'black') return `<i class="diamond ${spot.key}"></i>`;
  return `<span>${spot.label}</span>`;
}

export class Board {
  constructor(el, { vertical = false, onPick = null } = {}) {
    this.el = el;
    this.vertical = vertical;
    this.onPick = onPick;
    this.spots = null;
    this.cells = new Map();
    this.numberCells = new Map();
    this.chips = new Map();
    el.classList.add('board', vertical ? 'board-v' : 'board-h');
    this.cellLayer = document.createElement('div');
    this.cellLayer.className = 'board-cells';
    this.chipLayer = document.createElement('div');
    this.chipLayer.className = 'board-chips';
    el.append(this.cellLayer, this.chipLayer);
    if (onPick) this.listen();
    new ResizeObserver(() => this.layout()).observe(el);
  }

  setWheel(wheel) {
    if (this.spots && this.spots.wheel === wheel) return;
    this.spots = buildSpots(wheel);
    this.cellLayer.textContent = '';
    this.cells.clear();
    this.numberCells.clear();
    for (const spot of this.spots.list) {
      if (spot.zone.type !== 'rect') continue;
      const div = document.createElement('div');
      div.className = `cell ${cellClass(spot)}`;
      div.innerHTML = cellContent(spot);
      this.cellLayer.append(div);
      this.cells.set(spot.key, div);
      if (spot.kind === 'straight') this.numberCells.set(spot.numbers[0], div);
    }
    for (const chip of this.chips.values()) chip.remove();
    this.chips.clear();
    this.layout();
  }

  measure() {
    const w = this.el.clientWidth;
    const h = this.el.clientHeight;
    if (this.vertical) {
      this.uw = w / ROWS;
      this.uh = h / COLS;
      this.ox = 0;
      this.oy = 0;
    } else {
      const u = Math.min(w / COLS, h / ROWS);
      this.uw = u;
      this.uh = u;
      this.ox = (w - u * COLS) / 2;
      this.oy = (h - u * ROWS) / 2;
    }
  }

  /** Board units to pixels inside the board element. */
  pt(x, y) {
    if (this.vertical) return { left: (BOARD.y1 - y) * this.uw, top: (x - BOARD.x0) * this.uh };
    return { left: this.ox + (x - BOARD.x0) * this.uw, top: this.oy + (y - BOARD.y0) * this.uh };
  }

  fromPx(px, py) {
    if (this.vertical) return { x: py / this.uh + BOARD.x0, y: BOARD.y1 - px / this.uw };
    return { x: (px - this.ox) / this.uw + BOARD.x0, y: (py - this.oy) / this.uh + BOARD.y0 };
  }

  layout() {
    if (!this.spots) return;
    this.measure();
    if (!this.uw || !this.uh) return;
    for (const spot of this.spots.list) {
      const el = this.cells.get(spot.key);
      if (!el) continue;
      const z = spot.zone;
      const a = this.pt(z.x0, z.y0);
      const b = this.pt(z.x1, z.y1);
      el.style.left = `${Math.min(a.left, b.left)}px`;
      el.style.top = `${Math.min(a.top, b.top)}px`;
      el.style.width = `${Math.abs(b.left - a.left)}px`;
      el.style.height = `${Math.abs(b.top - a.top)}px`;
    }
    const u = Math.min(this.uw, this.uh);
    this.el.style.setProperty('--u', `${u}px`);
    this.el.style.setProperty('--chip', `${Math.round(u * (this.vertical ? 0.74 : 0.64))}px`);
    for (const [key, chip] of this.chips) this.placeChip(chip, key);
  }

  placeChip(el, key) {
    const spot = this.spots && this.spots.byKey.get(key);
    if (!spot || !this.uw) return;
    const p = this.pt(spot.x, spot.y);
    el.style.left = `${p.left}px`;
    el.style.top = `${p.top}px`;
  }

  /**
   * Show chips. stacks: Map of spot key -> { total, colors?: [[hex, amount]] }.
   * With colors the chip gets a ring split by player; without, it takes the
   * casino colour for its value.
   */
  setChips(stacks) {
    for (const [key, el] of this.chips) {
      if (!stacks.has(key)) {
        el.remove();
        this.chips.delete(key);
      }
    }
    for (const [key, stack] of stacks) {
      let el = this.chips.get(key);
      if (!el) {
        el = document.createElement('div');
        el.className = 'chip drop';
        el.addEventListener('animationend', () => el.classList.remove('drop'), { once: true });
        this.chipLayer.append(el);
        this.chips.set(key, el);
        this.placeChip(el, key);
      } else if (Number(el.dataset.total) !== stack.total) {
        el.classList.remove('bump');
        void el.offsetWidth; // restart the animation
        el.classList.add('bump');
      }
      el.dataset.total = String(stack.total);
      const text = compact(stack.total);
      if (el.textContent !== text) el.textContent = text;
      if (stack.colors) {
        let at = 0;
        const stops = stack.colors.map(([hex, amount]) => {
          const from = (at / stack.total) * 100;
          at += amount;
          return `${hex} ${from.toFixed(2)}% ${((at / stack.total) * 100).toFixed(2)}%`;
        });
        el.style.setProperty('--ring', `conic-gradient(${stops.join(', ')})`);
        el.classList.add('multi');
      } else {
        el.classList.remove('multi');
        for (const c of ['c1', 'c5', 'c10', 'c25', 'c100', 'c500', 'c1000']) el.classList.remove(c);
        el.classList.add(chipClass(stack.total));
      }
    }
  }

  /** Mark chips as winners or losers for a result (or clear with null). */
  markResult(result) {
    for (const [key, el] of this.chips) {
      const spot = this.spots.byKey.get(key);
      const won = result != null && spot && spot.numbers.includes(result);
      el.classList.toggle('win', result != null && won);
      el.classList.toggle('lose', result != null && !won);
    }
    for (const [n, cell] of this.numberCells) cell.classList.toggle('win', n === result);
  }

  flash(spot) {
    const cells = spot.kind === 'straight' || spot.kind === 'split' || spot.kind === 'street' || spot.kind === 'corner'
      || spot.kind === 'line' || spot.kind === 'trio' || spot.kind === 'basket' || spot.kind === 'topline'
      ? spot.numbers.map((n) => this.numberCells.get(n))
      : [this.cells.get(spot.key)];
    for (const cell of cells) {
      if (!cell) continue;
      cell.classList.remove('flash');
      void cell.offsetWidth;
      cell.classList.add('flash');
    }
  }

  listen() {
    let down = null;
    this.el.addEventListener('pointerdown', (e) => {
      down = { x: e.clientX, y: e.clientY, id: e.pointerId };
    });
    this.el.addEventListener('pointercancel', () => {
      down = null;
    });
    this.el.addEventListener('pointerup', (e) => {
      if (!down || down.id !== e.pointerId) return;
      const moved = Math.hypot(e.clientX - down.x, e.clientY - down.y);
      down = null;
      if (moved > 14 || !this.spots) return;
      const box = this.el.getBoundingClientRect();
      const { x, y } = this.fromPx(e.clientX - box.left, e.clientY - box.top);
      const pxX = this.vertical ? this.uh : this.uw; // pixels per board unit along x
      const pxY = this.vertical ? this.uw : this.uh;
      const tx = Math.min(0.3, Math.max(0.14, 12 / pxX));
      const ty = Math.min(0.3, Math.max(0.14, 14 / pxY));
      const spot = hitTest(this.spots, x, y, tx, ty);
      if (spot) {
        this.flash(spot);
        this.onPick(spot);
      }
    });
  }
}
