import test from 'node:test';
import assert from 'node:assert/strict';
import { Table } from '../src/table.js';

function setup() {
  const table = new Table({ random: () => 0 });
  const join = (name, chips = 1000) => {
    const { playerId } = table.join({ name });
    if (chips) table.act(playerId, { type: 'buy', amount: chips });
    return playerId;
  };
  const row = (name) => table.leaderboard().find((r) => r.name === name);
  return { table, join, row };
}

test('winnings add up across roulette, blackjack and slots', () => {
  const { table, join, row } = setup();
  const sam = join('Sam');
  const p = table.player(sam);
  table.record(p, 'roulette', 100, 250);
  table.record(p, 'blackjack', 100, 0);
  table.record(p, 'slots', 10, 20);
  const r = row('Sam');
  assert.deepEqual([r.roulette, r.blackjack, r.slots, r.total, r.plays, r.rank], [150, -100, 10, 60, 3, 1]);
});

test('bought, gifted and corrected chips are not winnings', () => {
  const { table, join, row } = setup();
  table.setSecret('letmein');
  const joe = join('Joe');
  table.act(joe, { type: 'becomeCroupier' });
  const sam = join('Sam', 0);
  table.act(joe, { type: 'sell', playerId: sam, amount: 500 });
  table.act(joe, { type: 'adjust', playerId: sam, delta: 300 });
  table.act(joe, { type: 'secret', password: 'letmein', op: 'gift', playerId: sam, amount: 50 });
  assert.equal(table.player(sam).chips, 850);
  assert.equal(row('Sam').total, 0);
  assert.equal(row('Sam').rank, null);
});

test('the order: best first, level scores share a place, newcomers last', () => {
  const { table, join } = setup();
  const win = (name, net) => table.record(table.player(join(name)), 'slots', 100, 100 + net);
  win('Low', -50);
  win('Tie B', 20);
  win('Top', 90);
  win('Tie A', 20);
  join('New');
  assert.deepEqual(table.leaderboard().map((r) => [r.name, r.rank]), [
    ['Top', 1], ['Tie A', 2], ['Tie B', 2], ['Low', 4], ['New', null],
  ]);
});

test('cashing out keeps your place, and coming back carries on', () => {
  const { table, join, row } = setup();
  const sam = join('Sam');
  table.record(table.player(sam), 'blackjack', 100, 300);
  table.act(sam, { type: 'cashout' });
  assert.equal(row('Sam').here, false);
  assert.equal(row('Sam').total, 200);
  const again = join('sam');
  assert.notEqual(again, sam);
  table.record(table.player(again), 'slots', 50, 0);
  assert.equal(table.leaderboard().length, 1);
  assert.deepEqual([row('sam').total, row('sam').here, row('sam').plays], [150, true, 2]);
  // A third visit still finds the same profile, and a new name does not lose it.
  table.act(again, { type: 'rename', name: 'Sammy' });
  assert.equal(row('Sammy').total, 150);
  table.act(again, { type: 'cashout' });
  join('Sammy');
  assert.equal(table.leaderboard().length, 1);
});

test('someone who joined and left without playing is not listed', () => {
  const { table, join } = setup();
  table.act(join('Sam'), { type: 'cashout' });
  assert.deepEqual(table.leaderboard(), []);
});

test('a table saved before there were other games keeps its roulette winnings', () => {
  const { table, join } = setup();
  const sam = join('Sam');
  const kim = join('Kim');
  table.act(sam, { type: 'bet', key: 'straight:17', amount: 100 });
  const old = JSON.parse(JSON.stringify(table));
  for (const p of old.players) {
    delete p.games;
    delete p.profile;
  }
  delete old.blackjack;
  delete old.settings.slotMaxBet;
  old.players.find((p) => p.id === kim).chips = 1400; // up 400, 50 of it a correction
  old.players.find((p) => p.id === kim).adjusted = 50;
  old.departed = [{ id: 'pold', name: 'Gone', color: '#FFD166', boughtIn: 200, cashedOut: 50, adjusted: 0 }];
  const back = new Table({ state: old });
  const totals = Object.fromEntries(back.leaderboard().map((r) => [r.name, r.total]));
  assert.deepEqual(totals, { Kim: 350, Sam: 0, Gone: -150 });
  assert.equal(back.settings.slotMaxBet, 100);
  back.act(sam, { type: 'bjBet', amount: 10 });
  assert.equal(back.blackjack.staked(sam), 10);
});
