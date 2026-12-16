// The slot machine: three reels, one line across the middle. Shared by the
// server (which picks the stops) and the browser (which spins to them).
//
// Every reel stops on each of its 24 places with the same chance, and the
// symbols above and below the line are the real neighbours on the reel.

export const SYMBOLS = {
  seven: 'Sevens',
  diamond: 'Diamonds',
  bell: 'Bells',
  bar: 'Bars',
  lemon: 'Lemons',
  cherry: 'Cherries',
};

/** What three of a kind pays, as a multiple of the bet (the bet itself is spent). */
export const TRIPLES = { seven: 200, diamond: 60, bell: 40, bar: 15, lemon: 10, cherry: 5 };
/** Exactly two cherries, on any two reels. */
export const CHERRY_PAIR = 2;

const CODE = { S: 'seven', D: 'diamond', B: 'bell', R: 'bar', L: 'lemon', C: 'cherry' };
const reel = (text) => [...text].map((c) => CODE[c]);

export const REELS = [
  reel('CLRCDBCLRSCLBCRDLCSLCRBD'),
  reel('CRLCBDCLSCRLCDBLCRCSLBDR'),
  reel('LCDRCLBCSLCRDCLBCRSCLDBR'),
];

/** The three symbols on the line for these stops. */
export const lineAt = (stops) => stops.map((stop, i) => REELS[i][stop]);

/** The multiple of the bet a line pays; 0 for nothing. */
export function lineMultiple(line) {
  if (line[0] === line[1] && line[1] === line[2]) return TRIPLES[line[0]];
  return line.filter((s) => s === 'cherry').length === 2 ? CHERRY_PAIR : 0;
}

/** Exact odds over every combination of stops: the share paid back, and how often a spin pays. */
export function slotOdds() {
  let paid = 0;
  let hits = 0;
  let all = 0;
  for (const a of REELS[0]) {
    for (const b of REELS[1]) {
      for (const c of REELS[2]) {
        const x = lineMultiple([a, b, c]);
        paid += x;
        hits += x > 0 ? 1 : 0;
        all += 1;
      }
    }
  }
  return { returned: paid / all, hitRate: hits / all, combinations: all };
}
