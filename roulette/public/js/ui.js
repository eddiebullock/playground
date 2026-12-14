// Small DOM and formatting helpers shared by the TV and phone pages.

export const $ = (sel, root = document) => root.querySelector(sel);
export const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

const ESC = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' };
export function esc(value) {
  return String(value ?? '').replace(/[&<>"']/g, (c) => ESC[c]);
}

const nf = new Intl.NumberFormat('en-GB');
export function fmt(n) {
  return nf.format(Math.round(n || 0));
}

export function signed(n) {
  if (n > 0) return `+${fmt(n)}`;
  if (n < 0) return `−${fmt(-n)}`;
  return '0';
}

/** 950, 1.2k, 15k, 2m: short enough to fit on a chip. */
export function compact(n) {
  if (n < 1000) return String(n);
  if (n < 10000) return `${(n / 1000).toFixed(n % 1000 === 0 ? 0 : 1).replace(/\.0$/, '')}k`;
  if (n < 1_000_000) return `${Math.floor(n / 1000)}k`;
  return `${(n / 1_000_000).toFixed(1).replace(/\.0$/, '')}m`;
}

/** Money for a number of chips, or '' when chips have no set value. */
export function money(chips, settings) {
  if (!settings || !settings.chipValue) return '';
  const value = chips * settings.chipValue;
  const digits = Math.abs(value) < 100 && Math.round(value * 100) % 100 !== 0 ? 2 : 0;
  const sign = value < 0 ? '−' : '';
  return `${sign}${settings.currency || ''}${Math.abs(value).toLocaleString('en-GB', { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
}

/** The casino chip colour for a stack worth `amount`. */
export function chipClass(amount) {
  if (amount >= 1000) return 'c1000';
  if (amount >= 500) return 'c500';
  if (amount >= 100) return 'c100';
  if (amount >= 25) return 'c25';
  if (amount >= 10) return 'c10';
  if (amount >= 5) return 'c5';
  return 'c1';
}

export function initials(name) {
  const parts = String(name).trim().split(/\s+/);
  return (parts.length > 1 ? parts[0][0] + parts[1][0] : String(name).slice(0, 2)).toUpperCase();
}

export function clockText(ms) {
  const s = Math.max(0, Math.ceil(ms / 1000));
  return s >= 60 ? `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}` : `${s}`;
}

/** Set text only when it changed, to avoid needless layout work every frame. */
export function setText(el, text) {
  if (el && el.textContent !== text) el.textContent = text;
}
