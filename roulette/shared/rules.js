// Roulette rules shared by the server and the browser: wheel layouts, colours,
// every legal bet spot on the table with its payout, and hit-testing for taps.
//
// Board coordinates (the TV draws them as-is, phones draw them turned on end):
// each number cell is 1 x 1. Numbers 1-36 fill x in [0, 12], y in [0, 3], with
// the 3-6-9 row on top (y in [0, 1]) and the 1-4-7 row at the bottom. The zero
// area is x in [-1, 0]. The "2 to 1" column bets are x in [12, 13]. Dozens sit
// in y in [3, 4] and the even-money bets in y in [4, 5].

export const DOUBLE_ZERO = 37;

export const WHEELS = {
  european: {
    name: 'European',
    detail: 'single zero',
    order: [0, 32, 15, 19, 4, 21, 2, 25, 17, 34, 6, 27, 13, 36, 11, 30, 8, 23, 10, 5, 24, 16, 33, 1, 20, 14, 31, 9, 22, 18, 29, 7, 28, 12, 35, 3, 26],
  },
  american: {
    name: 'American',
    detail: 'double zero',
    order: [0, 28, 9, 26, 30, 11, 7, 20, 32, 17, 5, 22, 34, 15, 3, 24, 36, 13, 1, 37, 27, 10, 25, 29, 12, 8, 19, 31, 18, 6, 21, 33, 16, 4, 23, 35, 14, 2],
  },
};

const RED = new Set([1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36]);

export function colorOf(n) {
  if (n === 0 || n === DOUBLE_ZERO) return 'green';
  return RED.has(n) ? 'red' : 'black';
}

export function labelOf(n) {
  return n === DOUBLE_ZERO ? '00' : String(n);
}

const SPOKEN = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',
  'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'];
const TENS = ['', '', 'twenty', 'thirty'];

/** "Seventeen, red." for the croupier voice on the TV. */
export function spokenResult(n) {
  if (n === DOUBLE_ZERO) return 'Double zero.';
  if (n === 0) return 'Zero.';
  const word = n < 20 ? SPOKEN[n] : TENS[Math.floor(n / 10)] + (n % 10 ? ' ' + SPOKEN[n % 10] : '');
  return `${word[0].toUpperCase()}${word.slice(1)}, ${colorOf(n)}.`;
}

export const CHIP_VALUES = [1, 5, 10, 25, 100, 500];

/** Winnings per chip staked, on top of the returned stake. */
export const PAYOUTS = {
  straight: 35,
  split: 17,
  street: 11,
  trio: 11,
  corner: 8,
  basket: 8,
  topline: 6,
  line: 5,
  column: 2,
  dozen: 2,
  even: 1,
};

export const KIND_NAMES = {
  straight: 'Straight up',
  split: 'Split',
  street: 'Street',
  trio: 'Trio',
  corner: 'Corner',
  basket: 'First four',
  topline: 'Top line',
  line: 'Six line',
  column: 'Column',
  dozen: 'Dozen',
  even: 'Even money',
};

// Number n (1-36) sits in board column c (0-11) and row r (0 is the 3-6-9 row).
export function cellOf(n) {
  return { c: Math.floor((n - 1) / 3), r: 2 - ((n - 1) % 3) };
}

function numAt(c, r) {
  return c * 3 + (3 - r);
}

const range = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);

function insideKey(kind, numbers) {
  return `${kind}:${numbers.map(labelOf).join('-')}`;
}

function insideLabel(kind, numbers) {
  const labels = numbers.map(labelOf);
  if (kind === 'street' || kind === 'line') return `${labels[0]}-${labels[labels.length - 1]}`;
  return labels.join(' / ');
}

const cache = new Map();

/**
 * Every legal bet on the given wheel's table.
 * Each spot: { key, kind, numbers, payout, label, x, y, zone } where (x, y) is
 * where its chips sit and zone is the area a tap must land in:
 *   { type: 'rect', x0, y0, x1, y1 }   a whole cell or box
 *   { type: 'vseg', x, y0, y1 }        a vertical line between two cells
 *   { type: 'hseg', y, x0, x1 }        a horizontal line between two cells
 *   { type: 'point', x, y }            a corner where lines meet
 */
export function buildSpots(wheel = 'european') {
  if (cache.has(wheel)) return cache.get(wheel);
  if (!WHEELS[wheel]) throw new Error(`Unknown wheel: ${wheel}`);
  const american = wheel === 'american';
  const list = [];

  const add = (kind, numbers, x, y, zone, extra = {}) => {
    const sorted = [...numbers].sort((a, b) => sortValue(a) - sortValue(b));
    list.push({
      key: extra.key || insideKey(kind, sorted),
      kind,
      numbers: sorted,
      payout: PAYOUTS[kind],
      label: extra.label || insideLabel(kind, sorted),
      name: extra.name || KIND_NAMES[kind],
      x,
      y,
      zone,
    });
  };

  // Zero area.
  if (american) {
    add('straight', [DOUBLE_ZERO], -0.5, 0.75, { type: 'rect', x0: -1, y0: 0, x1: 0, y1: 1.5 });
    add('straight', [0], -0.5, 2.25, { type: 'rect', x0: -1, y0: 1.5, x1: 0, y1: 3 });
    add('split', [0, DOUBLE_ZERO], -0.5, 1.5, { type: 'hseg', y: 1.5, x0: -1, x1: 0 });
    add('split', [0, 1], 0, 2.5, { type: 'vseg', x: 0, y0: 2, y1: 3 });
    add('split', [0, 2], 0, 1.75, { type: 'vseg', x: 0, y0: 1.5, y1: 2 });
    add('split', [DOUBLE_ZERO, 2], 0, 1.25, { type: 'vseg', x: 0, y0: 1, y1: 1.5 });
    add('split', [DOUBLE_ZERO, 3], 0, 0.5, { type: 'vseg', x: 0, y0: 0, y1: 1 });
    add('trio', [0, 1, 2], 0, 2, { type: 'point', x: 0, y: 2 });
    add('trio', [DOUBLE_ZERO, 2, 3], 0, 1, { type: 'point', x: 0, y: 1 });
    add('topline', [0, DOUBLE_ZERO, 1, 2, 3], 0, 3, { type: 'point', x: 0, y: 3 });
  } else {
    add('straight', [0], -0.5, 1.5, { type: 'rect', x0: -1, y0: 0, x1: 0, y1: 3 });
    add('split', [0, 1], 0, 2.5, { type: 'vseg', x: 0, y0: 2, y1: 3 });
    add('split', [0, 2], 0, 1.5, { type: 'vseg', x: 0, y0: 1, y1: 2 });
    add('split', [0, 3], 0, 0.5, { type: 'vseg', x: 0, y0: 0, y1: 1 });
    add('trio', [0, 1, 2], 0, 2, { type: 'point', x: 0, y: 2 });
    add('trio', [0, 2, 3], 0, 1, { type: 'point', x: 0, y: 1 });
    add('basket', [0, 1, 2, 3], 0, 3, { type: 'point', x: 0, y: 3 });
  }

  for (let c = 0; c < 12; c++) {
    for (let r = 0; r < 3; r++) {
      const n = numAt(c, r);
      add('straight', [n], c + 0.5, r + 0.5, { type: 'rect', x0: c, y0: r, x1: c + 1, y1: r + 1 });
      // Split with the number to the right (same row, next column).
      if (c < 11) add('split', [n, n + 3], c + 1, r + 0.5, { type: 'vseg', x: c + 1, y0: r, y1: r + 1 });
      // Split with the number above (same column, next row up).
      if (r > 0) add('split', [n, n + 1], c + 0.5, r, { type: 'hseg', y: r, x0: c, x1: c + 1 });
      // Corner where n, n+1, n+3, n+4 meet (top-right corner of n's cell).
      if (r > 0 && c < 11) add('corner', [n, n + 1, n + 3, n + 4], c + 1, r, { type: 'point', x: c + 1, y: r });
    }
    const first = numAt(c, 2);
    add('street', range(first, first + 2), c + 0.5, 3, { type: 'hseg', y: 3, x0: c, x1: c + 1 });
    if (c < 11) add('line', range(first, first + 5), c + 1, 3, { type: 'point', x: c + 1, y: 3 });
  }

  // Columns ("2 to 1"), named by their lowest number: column 1 is 1, 4, 7 ... 34.
  for (let k = 1; k <= 3; k++) {
    const r = 3 - k;
    const numbers = range(1, 36).filter((n) => n % 3 === k % 3);
    add('column', numbers, 12.5, r + 0.5, { type: 'rect', x0: 12, y0: r, x1: 13, y1: r + 1 },
      { key: `col${k}`, label: '2 to 1', name: `Column ${k}` });
  }

  const dozenNames = ['1st 12', '2nd 12', '3rd 12'];
  for (let d = 0; d < 3; d++) {
    add('dozen', range(d * 12 + 1, d * 12 + 12), d * 4 + 2, 3.5,
      { type: 'rect', x0: d * 4, y0: 3, x1: d * 4 + 4, y1: 4 },
      { key: `dozen${d + 1}`, label: dozenNames[d], name: dozenNames[d] });
  }

  const evens = [
    ['low', '1-18', '1 to 18', (n) => n <= 18],
    ['even', 'EVEN', 'Even', (n) => n % 2 === 0],
    ['red', 'RED', 'Red', (n) => RED.has(n)],
    ['black', 'BLACK', 'Black', (n) => !RED.has(n)],
    ['odd', 'ODD', 'Odd', (n) => n % 2 === 1],
    ['high', '19-36', '19 to 36', (n) => n >= 19],
  ];
  evens.forEach(([key, label, name, test], i) => {
    add('even', range(1, 36).filter(test), i * 2 + 1, 4.5,
      { type: 'rect', x0: i * 2, y0: 4, x1: i * 2 + 2, y1: 5 }, { key, label, name });
  });

  const byKey = new Map(list.map((s) => [s.key, s]));
  if (byKey.size !== list.length) throw new Error('Duplicate bet keys');
  const result = { wheel, list, byKey, american };
  cache.set(wheel, result);
  return result;
}

function sortValue(n) {
  // 00 sorts straight after 0 so keys read 0-00-1-2-3.
  return n === DOUBLE_ZERO ? 0.5 : n;
}

/** Board bounds in board units, for drawing. */
export const BOARD = { x0: -1, x1: 13, y0: 0, y1: 5 };

/**
 * Which spot a tap at board coordinates (x, y) means. tx and ty are how far
 * (in board units) from a line or corner a tap still counts as on it.
 */
export function hitTest(spots, x, y, tx = 0.2, ty = 0.2) {
  let best = null;
  let bestD = Infinity;
  for (const s of spots.list) {
    const z = s.zone;
    if (z.type !== 'point') continue;
    const dx = Math.abs(x - z.x) / tx;
    const dy = Math.abs(y - z.y) / ty;
    if (dx <= 1 && dy <= 1) {
      const d = dx * dx + dy * dy;
      if (d < bestD) { bestD = d; best = s; }
    }
  }
  if (best) return best;
  for (const s of spots.list) {
    const z = s.zone;
    let d = Infinity;
    if (z.type === 'vseg' && y >= z.y0 && y <= z.y1) d = Math.abs(x - z.x) / tx;
    else if (z.type === 'hseg' && x >= z.x0 && x <= z.x1) d = Math.abs(y - z.y) / ty;
    if (d <= 1 && d < bestD) { bestD = d; best = s; }
  }
  if (best) return best;
  for (const s of spots.list) {
    const z = s.zone;
    if (z.type === 'rect' && x >= z.x0 && x < z.x1 && y >= z.y0 && y < z.y1) return s;
  }
  return null;
}

/**
 * The tolerances for hitTest on a screen with pxX pixels per board unit along x
 * and pxY along y. A tap counts as on a line or corner within about 6 px across
 * a number's short side (x on a phone) and 10 px across its long side, and never
 * more than a sixth or a fifth of the cell, so most of each number bets the number.
 */
export function tapTolerance(pxX, pxY) {
  return {
    tx: Math.min(0.17, Math.max(0.1, 6 / pxX)),
    ty: Math.min(0.2, Math.max(0.1, 10 / pxY)),
  };
}

/** Chips returned for a winning bet of `amount` (stake included). */
export function winnings(spot, amount, result) {
  return spot.numbers.includes(result) ? amount * (spot.payout + 1) : 0;
}

/** Spot keys that win for a given result, for highlighting. */
export function winningKeys(spots, result) {
  return spots.list.filter((s) => s.numbers.includes(result)).map((s) => s.key);
}

/**
 * What the secret panel's rigged spins did to one player, in words: to the
 * player themselves (who omitted) or to whoever pays them out (who = name).
 */
export function riggedNote(spins, net, who = null) {
  const they = who || 'you';
  const what = net > 0 ? `${they} won ${net} chips` : net < 0 ? `${they} lost ${-net} chips` : `${they} broke even`;
  const bet = who ? `${who} bet on` : 'you bet on';
  return `${spins === 1 ? `1 spin ${bet} was` : `${spins} spins ${bet} were`} rigged tonight. On ${spins === 1 ? 'it' : 'them'} ${what}.`;
}
