import test from 'node:test';
import assert from 'node:assert/strict';
import { Table, GameError } from '../src/table.js';
import { REELS, SYMBOLS, TRIPLES, lineAt, lineMultiple, slotOdds } from '../shared/slots.js';

const rejects = (fn, pattern) => assert.throws(fn, (err) => err instanceof GameError && pattern.test(err.message));

// A machine that stops where we tell it to.
function setup(chips = 1000) {
  const ctx = { stops: [] };
  ctx.table = new Table({ random: (n) => (n === 24 ? ctx.stops.shift() : 0) });
  ctx.id = ctx.table.join({ name: 'Sam' }).playerId;
  if (chips) ctx.table.act(ctx.id, { type: 'buy', amount: chips });
  ctx.me = () => ctx.table.player(ctx.id);
  ctx.spin = (line, bet) => {
    if (line) ctx.stops = line.map((s, i) => REELS[i].indexOf(s));
    return ctx.table.act(ctx.id, { type: 'slotSpin', bet });
  };
  return ctx;
}

test('the reels', () => {
  for (const reel of REELS) {
    assert.equal(reel.length, 24);
    reel.forEach((s, i) => {
      assert.ok(s in SYMBOLS, `${s} is a symbol`);
      assert.notEqual(s, reel[(i + 1) % reel.length], 'neighbours differ');
    });
  }
});

test('what a line pays', () => {
  for (const [s, x] of Object.entries(TRIPLES)) assert.equal(lineMultiple([s, s, s]), x);
  assert.equal(lineMultiple(['cherry', 'bar', 'cherry']), 2);
  assert.equal(lineMultiple(['cherry', 'bar', 'lemon']), 0);
  assert.equal(lineMultiple(['seven', 'seven', 'bar']), 0);
});

test('the odds are the ones in the rules and the README', () => {
  const odds = slotOdds();
  assert.equal(odds.combinations, 24 ** 3);
  assert.equal((odds.returned * 100).toFixed(1), '95.7');
  assert.equal((odds.hitRate * 100).toFixed(1), '22.4');
});

test('a spin takes the bet, pays the line and counts towards winnings', () => {
  const g = setup();
  const lost = g.spin(['cherry', 'bar', 'lemon'], 10);
  assert.equal(lost.won, 0);
  assert.equal(g.me().chips, 990);
  const won = g.spin(['bell', 'bell', 'bell'], 10);
  assert.deepEqual(lineAt(won.stops), ['bell', 'bell', 'bell']);
  assert.equal(won.won, 400);
  assert.equal(won.plays, 2);
  assert.equal(won.chips, 1380);
  assert.deepEqual(g.me().games.slots, { plays: 2, staked: 20, net: 380 });
  assert.equal(g.table.bank().houseNet, -380);
});

test('bets need chips and respect the slots limit', () => {
  const g = setup(50);
  for (const bet of [0, -1, 'x', undefined, 1e12]) rejects(() => g.spin(null, bet), /Bet must be/);
  rejects(() => g.spin(null, 51), /only have 50/);
  rejects(() => g.spin(null, 101), /most you can bet on a spin is 100/);
  assert.equal(g.me().chips, 50);
  assert.equal(g.me().games.slots.plays, 0);
  rejects(() => setup(0).spin(null, 1), /need chips/);
});

test('three sevens make the ticker, and other spins do not', () => {
  const g = setup();
  const before = g.table.s.log.length;
  g.spin(['cherry', 'cherry', 'cherry'], 1);
  assert.equal(g.table.s.log.length, before);
  g.spin(['seven', 'seven', 'seven'], 1);
  assert.match(g.table.s.log.at(-1).text, /Sam hit three sevens on the slots: \+199/);
});

test('real spins land evenly on every stop', () => {
  const table = new Table();
  const { playerId } = table.join({ name: 'Sam' });
  table.act(playerId, { type: 'buy', amount: 100000 });
  const counts = REELS.map(() => Array(24).fill(0));
  const spins = 12000;
  for (let i = 0; i < spins; i++) {
    table.player(playerId).chips = 1000;
    const { stops } = table.act(playerId, { type: 'slotSpin', bet: 1 });
    stops.forEach((s, r) => { counts[r][s] += 1; });
  }
  // 500 expected per stop, standard deviation about 22: six of those is 130.
  for (const reel of counts) for (const c of reel) assert.ok(Math.abs(c - spins / 24) < 135, `stop count ${c}`);
});
