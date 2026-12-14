// Save the table to disk so a restart, a crash or a sleeping laptop never
// loses anyone's chips.

import fs from 'node:fs';
import path from 'node:path';

function stamp(date = new Date()) {
  const pad = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}${pad(date.getMonth() + 1)}${pad(date.getDate())}-${pad(date.getHours())}${pad(date.getMinutes())}${pad(date.getSeconds())}`;
}

export class Store {
  constructor(dir) {
    this.dir = dir;
    this.file = path.join(dir, 'table.json');
    this.timer = null;
    this.pending = null;
  }

  /** The saved table, or null. A damaged file is set aside, not thrown away. */
  load() {
    let text;
    try {
      text = fs.readFileSync(this.file, 'utf8');
    } catch (err) {
      if (err.code === 'ENOENT') return null;
      throw err;
    }
    try {
      return JSON.parse(text);
    } catch {
      const aside = path.join(this.dir, `table.damaged-${stamp()}.json`);
      fs.renameSync(this.file, aside);
      console.warn(`The saved table was damaged; moved it to ${aside} and started fresh.`);
      return null;
    }
  }

  writeNow(state) {
    fs.mkdirSync(this.dir, { recursive: true });
    const tmp = `${this.file}.tmp`;
    fs.writeFileSync(tmp, JSON.stringify(state));
    fs.renameSync(tmp, this.file);
  }

  /** Save soon, folding bursts of changes into one write. */
  save(getState, delayMs = 250) {
    this.pending = getState;
    if (this.timer) return;
    this.timer = setTimeout(() => this.flush(), delayMs);
  }

  flush() {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    if (!this.pending) return;
    const getState = this.pending;
    this.pending = null;
    try {
      this.writeNow(getState());
    } catch (err) {
      console.error('Could not save the table:', err.message);
    }
  }

  /** Keep a copy of a finished night under data/nights/. */
  archive(state) {
    const dir = path.join(this.dir, 'nights');
    fs.mkdirSync(dir, { recursive: true });
    const base = `night-${stamp()}`;
    let file = path.join(dir, `${base}.json`);
    for (let n = 2; fs.existsSync(file); n++) file = path.join(dir, `${base}-${n}.json`);
    fs.writeFileSync(file, JSON.stringify(state, null, 1));
    return file;
  }
}
