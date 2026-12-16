import test from 'node:test';
import assert from 'node:assert/strict';
import { Table, GameError } from '../src/table.js';
import { handReturn, outcomesFor } from '../shared/blackjack.js';

// A blackjack table with a dealer (Dee) and the named players, 1,000 chips each.
function setup(...names) {
  const ctx = { t: 1_700_000_000_000 };
  ctx.table = new Table({ now: () => ctx.t, random: () => 0 });
  ctx.join = (name, chips = 1000) => {
    const { playerId } = ctx.table.join({ name });
    ctx.table.setOnline(playerId, true);
    if (chips) ctx.act(playerId, 'buy', { amount: chips });
    return playerId;
  };
  ctx.act = (id, type, extra = {}) => {
    const out = ctx.table.act(id, { type, ...extra });
    ctx.table.tick();
    balanced(ctx.table);
    return out;
  };
  ctx.chips = (id) => ctx.table.player(id).chips;
  ctx.net = (id) => ctx.table.player(id).games.blackjack.net;
  ctx.bj = () => ctx.table.s.blackjack;
  ctx.dealer = ctx.join('Dee', 0);
  ctx.act(ctx.dealer, 'bjTakeSeat');
  ctx.deal = (type, extra) => ctx.act(ctx.dealer, type, extra);
  ctx.ids = names.map((n) => ctx.join(n));
  return ctx;
}

// Every chip sold is in a stack, on a table, cashed out or won by the house,
// and the house's result is exactly what the players lost between them.
function balanced(table) {
  const bank = table.bank();
  const lost = table.leaderboard().reduce((a, row) => a - row.total, 0);
  assert.equal(bank.houseNet + bank.adjusted, lost, 'the bank balances');
  for (const p of table.s.players) assert.ok(p.chips >= 0 && Number.isInteger(p.chips), `${p.name} has a whole number of chips`);
}

const rejects = (fn, pattern) => assert.throws(fn, (err) => err instanceof GameError && pattern.test(err.message));

test('what each result pays', () => {
  assert.equal(handReturn(100, 'blackjack'), 250);
  assert.equal(handReturn(5, 'blackjack'), 12); // 7.5 rounds down to 7
  assert.equal(handReturn(1, 'blackjack'), 2);
  assert.equal(handReturn(100, 'win'), 200);
  assert.equal(handReturn(100, 'push'), 100);
  assert.equal(handReturn(100, 'lose'), 0);
  const plain = { base: 10, stake: 10 };
  assert.ok(outcomesFor([plain], plain).includes('blackjack'));
  assert.ok(!outcomesFor([plain, plain], plain).includes('blackjack'));
  assert.ok(!outcomesFor([{ base: 10, stake: 20 }], { base: 10, stake: 20 }).includes('blackjack'));
});

test('a round: bet, deal, mark, pay', () => {
  const g = setup('Ann', 'Bob', 'Cat', 'Dan');
  const [ann, bob, cat, dan] = g.ids;
  g.act(ann, 'bjBet', { amount: 25 });
  g.act(ann, 'bjBet', { amount: 75 });
  g.act(bob, 'bjBet', { amount: 50 });
  g.act(cat, 'bjBet', { amount: 10 });
  g.act(dan, 'bjBet', { amount: 200 });
  assert.equal(g.chips(ann), 900);
  assert.equal(g.table.bank().onTable, 360);

  g.deal('bjDeal');
  rejects(() => g.act(ann, 'bjBet', { amount: 5 }), /cards are out/);
  rejects(() => g.act(ann, 'bjClear'), /cards are out/);
  rejects(() => g.deal('bjSettle'), /every hand/);
  g.deal('bjOutcome', { playerId: ann, hand: 0, outcome: 'blackjack' });
  g.deal('bjOutcome', { playerId: bob, hand: 0, outcome: 'lose' });
  g.deal('bjOutcome', { playerId: cat, hand: 0, outcome: 'push' });
  assert.equal(g.chips(ann), 900, 'nothing is paid until the dealer pays out');
  g.deal('bjRest', { outcome: 'win' });
  assert.equal(g.bj().hands[bob][0].outcome, 'lose', 'a marked hand keeps its mark');
  g.deal('bjSettle');

  assert.equal(g.chips(ann), 1150);
  assert.equal(g.chips(bob), 950);
  assert.equal(g.chips(cat), 1000);
  assert.equal(g.chips(dan), 1200);
  assert.deepEqual(g.ids.map(g.net), [150, -50, 0, 200]);
  assert.equal(g.bj().phase, 'betting');
  assert.equal(g.bj().round, 2);
  assert.deepEqual(g.bj().hands, {});
  assert.equal(g.bj().previous.hands[ann][0].returned, 250);
});

test('taking a bet back, and the same bet again', () => {
  const g = setup('Ann');
  const [ann] = g.ids;
  rejects(() => g.act(ann, 'bjClear'), /No bet/);
  rejects(() => g.act(ann, 'bjRepeat'), /No bet from the last hand/);
  g.act(ann, 'bjBet', { amount: 100 });
  g.act(ann, 'bjClear');
  assert.equal(g.chips(ann), 1000);
  g.act(ann, 'bjBet', { amount: 40 });
  g.deal('bjDeal');
  g.deal('bjRest', { outcome: 'lose' });
  g.deal('bjSettle');
  g.act(ann, 'bjBet', { amount: 10 });
  g.act(ann, 'bjRepeat');
  assert.equal(g.table.blackjack.staked(ann), 40, 'tops the bet up to the last one');
  rejects(() => g.act(ann, 'bjRepeat'), /already down/);
});

test('bets need chips and respect the table limit', () => {
  const g = setup('Ann');
  const [ann] = g.ids;
  const poor = g.join('Poor', 0);
  rejects(() => g.act(poor, 'bjBet', { amount: 5 }), /need chips/);
  rejects(() => g.act(ann, 'bjBet', { amount: 5000 }), /only have 1000/);
  for (const amount of [0, -5, 'x', null, undefined, Infinity]) rejects(() => g.act(ann, 'bjBet', { amount }), /Bet must be/);
  g.table.s.settings.maxBet = 50;
  g.act(ann, 'bjBet', { amount: 50 });
  rejects(() => g.act(ann, 'bjBet', { amount: 1 }), /limit is 50/);
  // The limit is on the bet: doubling it is still allowed.
  g.deal('bjDeal');
  g.act(ann, 'bjDouble', { hand: 0 });
  assert.equal(g.table.blackjack.staked(ann), 100);
});

test('double down and split', () => {
  const g = setup('Ann');
  const [ann] = g.ids;
  g.act(ann, 'bjBet', { amount: 100 });
  rejects(() => g.act(ann, 'bjDouble', { hand: 0 }), /Deal the cards first/);
  g.deal('bjDeal');
  g.act(ann, 'bjSplit', { hand: 0 });
  assert.equal(g.bj().hands[ann].length, 2);
  assert.equal(g.chips(ann), 800);
  g.act(ann, 'bjDouble', { hand: 1 });
  assert.equal(g.chips(ann), 700);
  rejects(() => g.act(ann, 'bjDouble', { hand: 1 }), /already doubled/);
  rejects(() => g.act(ann, 'bjSplit', { hand: 1 }), /cannot be split/);
  rejects(() => g.act(ann, 'bjDouble', { hand: 7 }), /not in play/);
  rejects(() => g.deal('bjOutcome', { playerId: ann, hand: 0, outcome: 'blackjack' }), /cannot be a blackjack/);
  rejects(() => g.deal('bjOutcome', { playerId: ann, hand: 0, outcome: 'constructor' }), /Unknown result/);
  g.deal('bjOutcome', { playerId: ann, hand: 0, outcome: 'lose' });
  rejects(() => g.act(ann, 'bjDouble', { hand: 0 }), /finished/);
  g.deal('bjOutcome', { playerId: ann, hand: 1, outcome: 'win' });
  g.deal('bjSettle');
  assert.equal(g.chips(ann), 1100); // lost 100, won 200
  assert.equal(g.net(ann), 100);
  // Repeat goes back to the first bet, not the doubled one.
  g.act(ann, 'bjRepeat');
  assert.equal(g.table.blackjack.staked(ann), 100);
});

test('splitting stops at four hands and needs the chips', () => {
  const g = setup('Ann');
  const [ann] = g.ids;
  g.act(ann, 'bjBet', { amount: 300 });
  g.deal('bjDeal');
  g.act(ann, 'bjSplit', { hand: 0 });
  g.act(ann, 'bjSplit', { hand: 0 });
  rejects(() => g.act(ann, 'bjSplit', { hand: 0 }), /only have 100/);
  g.act(ann, 'buy', { amount: 1000 });
  g.act(ann, 'bjSplit', { hand: 2 });
  rejects(() => g.act(ann, 'bjSplit', { hand: 0 }), /4 hands/);
});

test('the dealer can take back a double or split tapped by mistake', () => {
  const g = setup('Ann');
  const [ann] = g.ids;
  g.act(ann, 'bjBet', { amount: 100 });
  g.deal('bjDeal');
  rejects(() => g.deal('bjTakeBack', { playerId: ann, hand: 0 }), /not been doubled or split/);
  g.act(ann, 'bjSplit', { hand: 0 });
  g.act(ann, 'bjDouble', { hand: 1 });
  rejects(() => g.act(ann, 'bjTakeBack', { playerId: ann, hand: 1 }), /Only the blackjack dealer/);
  g.deal('bjTakeBack', { playerId: ann, hand: 1 });
  assert.equal(g.chips(ann), 800);
  g.deal('bjTakeBack', { playerId: ann, hand: 1 });
  assert.equal(g.chips(ann), 900);
  assert.equal(g.bj().hands[ann].length, 1);
});

test('only the dealer runs the table, and does not bet against it', () => {
  const g = setup('Ann', 'Bob');
  const [ann, bob] = g.ids;
  g.act(ann, 'bjBet', { amount: 10 });
  for (const type of ['bjDeal', 'bjUndeal', 'bjOutcome', 'bjRest', 'bjSettle', 'bjReopen', 'bjRefundAll', 'bjLeaveSeat']) {
    rejects(() => g.act(ann, type), /Only the blackjack dealer/);
  }
  rejects(() => g.act(ann, 'bjBet', { amount: 10, for: bob }), /Only the blackjack dealer can bet/);
  g.deal('bjBet', { amount: 10, for: bob });
  assert.equal(g.chips(bob), 990);
  rejects(() => g.deal('bjBet', { amount: 10 }), /You are dealing/);

  // Taking the seat gives your own bet back. Bets can wait for the next dealer.
  g.act(ann, 'bjTakeSeat');
  assert.equal(g.chips(ann), 1000);
  rejects(() => g.deal('bjDeal'), /Only the blackjack dealer/);
  g.act(ann, 'bjLeaveSeat');
  assert.equal(g.bj().dealerId, null);
  assert.equal(g.table.blackjack.staked(bob), 10);
});

test('the PIN covers both tables', () => {
  const g = setup('Ann');
  const [ann] = g.ids;
  g.table.setPin('1234');
  rejects(() => g.act(ann, 'bjTakeSeat'), /Wrong croupier PIN/);
  g.act(ann, 'bjTakeSeat', { pin: '1234' });
  assert.equal(g.bj().dealerId, ann);
});

test('dealt too early, or a misdeal', () => {
  const g = setup('Ann', 'Bob');
  const [ann, bob] = g.ids;
  rejects(() => g.deal('bjDeal'), /Nobody has bet/);
  g.act(ann, 'bjBet', { amount: 100 });
  g.deal('bjDeal');
  g.deal('bjUndeal');
  g.act(bob, 'bjBet', { amount: 50 });
  g.deal('bjDeal');
  g.act(ann, 'bjDouble', { hand: 0 });
  rejects(() => g.deal('bjUndeal'), /already been played/);
  g.deal('bjRefundAll');
  assert.equal(g.chips(ann), 1000);
  assert.equal(g.chips(bob), 1000);
  assert.equal(g.net(ann), 0);
  rejects(() => g.deal('bjRefundAll'), /no bets/);
});

test('a wrong payout can be taken back and paid again', () => {
  const g = setup('Ann', 'Bob');
  const [ann, bob] = g.ids;
  rejects(() => g.deal('bjReopen'), /no hand to fix/);
  g.act(ann, 'bjBet', { amount: 100 });
  g.act(bob, 'bjBet', { amount: 100 });
  g.deal('bjDeal');
  g.deal('bjRest', { outcome: 'win' });
  g.deal('bjSettle');
  g.act(ann, 'bjBet', { amount: 500 }); // a new bet goes back when the round reopens
  g.deal('bjReopen');
  assert.equal(g.chips(ann), 900);
  assert.equal(g.net(ann), 0);
  assert.equal(g.table.player(ann).games.blackjack.plays, 0);
  assert.equal(g.bj().round, 1);
  g.deal('bjOutcome', { playerId: ann, hand: 0, outcome: 'lose' });
  g.deal('bjSettle');
  assert.equal(g.chips(ann), 900);
  assert.equal(g.chips(bob), 1100);
  assert.deepEqual(g.ids.map(g.net), [-100, 100]);
});

test('a payout that has been spent cannot be taken back, and nothing changes', () => {
  const g = setup('Ann', 'Bob');
  const [ann, bob] = g.ids;
  g.act(ann, 'bjBet', { amount: 1000 });
  g.act(bob, 'bjBet', { amount: 100 });
  g.deal('bjDeal');
  g.deal('bjRest', { outcome: 'win' });
  g.deal('bjSettle');
  g.act(ann, 'bet', { key: 'straight:17', amount: 500 });
  const before = JSON.stringify(g.table.s);
  rejects(() => g.deal('bjReopen'), /Ann has already used those chips/);
  assert.equal(JSON.stringify(g.table.s), before);
});

test('leaving: bets come back between hands, and wait during one', () => {
  const g = setup('Ann', 'Bob');
  const [ann, bob] = g.ids;
  g.act(ann, 'bjBet', { amount: 100 });
  g.act(bob, 'bjBet', { amount: 100 });
  const out = g.act(ann, 'cashout');
  assert.equal(out.summary.chips, 1000);
  assert.equal(g.bj().hands[ann], undefined);
  g.deal('bjDeal');
  rejects(() => g.act(bob, 'cashout'), /blackjack hand is finished/);
  rejects(() => g.deal('removePlayer', { playerId: bob }), /blackjack hand is finished/);
  g.deal('bjRest', { outcome: 'win' });
  g.deal('bjSettle');
  g.act(bob, 'cashout');
  // Everyone in the last hand has gone, so there is nothing to take back.
  rejects(() => g.deal('bjReopen'), /no hand to fix/);
});

test('the dealer leaving frees the seat, even in the middle of a hand', () => {
  const g = setup('Ann', 'Bob');
  const [ann, bob] = g.ids;
  g.act(ann, 'bjBet', { amount: 100 });
  g.deal('bjDeal');
  g.deal('cashout');
  assert.equal(g.bj().dealerId, null);
  g.act(bob, 'bjTakeSeat');
  g.act(bob, 'bjRest', { outcome: 'push' });
  g.act(bob, 'bjSettle');
  assert.equal(g.chips(ann), 1000);
});

test('the blackjack dealer can sell chips and approve requests, but not run roulette', () => {
  const g = setup('Ann', 'Joe');
  const [ann, joe] = g.ids;
  g.act(joe, 'becomeCroupier');
  assert.deepEqual(g.act(ann, 'buy', { amount: 100 }), { pending: true });
  rejects(() => g.act(ann, 'approve', { id: g.table.s.requests[0].id }), /Only the croupier or the blackjack dealer/);
  g.deal('approve', { id: g.table.s.requests[0].id });
  assert.equal(g.chips(ann), 1100);
  g.deal('sell', { playerId: ann, amount: 50 });
  assert.equal(g.chips(ann), 1150);
  const { playerId } = g.deal('addPlayer', { name: 'Nan', chips: 100 });
  g.deal('bjBet', { for: playerId, amount: 20 });
  for (const type of ['spin', 'settings', 'resetNight', 'setPin']) rejects(() => g.deal(type), /Only the croupier can do that/);
});

test('chips on a hand and chips on the wheel are counted once each', () => {
  const g = setup('Ann');
  const [ann] = g.ids;
  g.act(ann, 'bjBet', { amount: 100 });
  g.act(ann, 'bet', { key: 'straight:17', amount: 10 });
  const p = g.table.publicState().players.find((x) => x.id === ann);
  assert.equal(p.chips, 890);
  assert.equal(p.bet, 110);
  assert.equal(p.blackjackBet, 100);
});

test('a new night clears the blackjack table', () => {
  const g = setup('Ann');
  const [ann] = g.ids;
  g.act(ann, 'becomeCroupier');
  g.act(ann, 'bjBet', { amount: 100 });
  g.table.act(ann, { type: 'resetNight' });
  assert.deepEqual(g.bj().hands, {});
  assert.equal(g.bj().dealerId, null);
});

test('a hand in play survives a restart', () => {
  const g = setup('Ann');
  const [ann] = g.ids;
  g.act(ann, 'bjBet', { amount: 100 });
  g.deal('bjDeal');
  g.act(ann, 'bjSplit', { hand: 0 });
  const table = new Table({ state: JSON.parse(JSON.stringify(g.table)), now: () => g.t });
  table.act(g.dealer, { type: 'bjRest', outcome: 'win' });
  table.act(g.dealer, { type: 'bjSettle' });
  assert.equal(table.player(ann).chips, 1200);
  balanced(table);
});
