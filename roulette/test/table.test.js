import test from 'node:test';
import assert from 'node:assert/strict';
import { Table, GameError } from '../src/table.js';
import { WHEELS, buildSpots, winnings } from '../shared/rules.js';

// A table on a fake clock whose next result we choose.
function setup(state = null) {
  const ctx = { t: 1_700_000_000_000, result: 17 };
  ctx.table = new Table({
    state,
    now: () => ctx.t,
    random: (n) => (n === 1_000_000 ? 4242 : WHEELS[ctx.table.settings.wheel].order.indexOf(ctx.result)),
  });
  ctx.join = (name) => {
    const out = ctx.table.join({ name });
    ctx.table.setOnline(out.playerId, true);
    return out.playerId;
  };
  // Like the server, follow every action with a tick of the round clock.
  ctx.act = (id, type, extra = {}) => {
    const out = ctx.table.act(id, { type, ...extra });
    ctx.table.tick();
    return out;
  };
  ctx.p = (id) => ctx.table.player(id);
  ctx.round = () => ctx.table.s.round;
  // Spin, let the ball land on `result` and settle.
  ctx.spin = (result) => {
    ctx.result = result;
    const r = ctx.round();
    if (r.phase === 'betting') {
      if (ctx.table.s.croupierId) ctx.act(ctx.table.s.croupierId, 'spin');
      else {
        assert.ok(r.autoSpinAt, 'auto spin is armed');
        ctx.t = r.autoSpinAt;
        ctx.table.tick();
      }
    }
    ctx.t = ctx.round().betsCloseAt;
    ctx.table.tick();
    assert.equal(ctx.round().result, result);
    ctx.t = ctx.round().landAt;
    ctx.table.tick();
    assert.equal(ctx.round().phase, 'result');
  };
  ctx.nextRound = () => {
    ctx.t = ctx.round().nextRoundAt;
    ctx.table.tick();
    assert.equal(ctx.round().phase, 'betting');
  };
  return ctx;
}

const rejects = (fn, pattern) => assert.throws(fn, (err) => err instanceof GameError && pattern.test(err.message));

test('joining, names and rejoining', () => {
  const g = setup();
  const alex = g.join('  Alex  ');
  assert.equal(g.p(alex).name, 'Alex');
  rejects(() => g.table.join({ name: 'alex' }), /already playing/);
  rejects(() => g.table.join({ name: '   ' }), /name/);

  // Alex's phone goes to sleep: the name can be claimed back after a check.
  g.table.setOnline(alex, false);
  const ask = g.table.join({ name: 'ALEX' });
  assert.equal(ask.needsConfirm, true);
  assert.equal(ask.existing.name, 'Alex');
  const back = g.table.join({ name: 'Alex', rejoin: true });
  assert.equal(back.playerId, alex);
  assert.equal(g.table.playerByToken(back.token).id, alex);
  assert.equal(g.table.s.players.length, 1);
});

test('names are cleaned and colours are shared out', () => {
  const g = setup();
  const a = g.join('<b>Sam</b>');
  assert.equal(g.p(a).name, 'bSam/b');
  const b = g.join('Jo');
  assert.notEqual(g.p(a).color, g.p(b).color);
  const c = g.table.join({ name: 'Kit', color: '#ff6b6b' });
  assert.equal(g.p(c.playerId).color, '#FF6B6B');
});

test('with no croupier, chips are added straight away', () => {
  const g = setup();
  const alex = g.join('Alex');
  const out = g.act(alex, 'buy', { amount: 250 });
  assert.deepEqual(out, { done: true, chips: 250 });
  assert.equal(g.p(alex).boughtIn, 250);
  rejects(() => g.act(alex, 'buy', { amount: 0 }), /between/);
});

test('with a croupier, buy-ins wait for them', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  assert.equal(g.table.s.croupierId, sam);

  assert.deepEqual(g.act(alex, 'buy', { amount: 500 }), { pending: true });
  assert.equal(g.p(alex).chips, 0);
  // A second ask replaces the first.
  g.act(alex, 'buy', { amount: 250 });
  assert.equal(g.table.s.requests.length, 1);
  const q = g.table.s.requests[0];
  assert.equal(q.amount, 250);

  rejects(() => g.act(alex, 'approve', { id: q.id }), /Only the croupier/);
  g.act(sam, 'approve', { id: q.id });
  assert.equal(g.p(alex).chips, 250);
  assert.equal(g.table.s.requests.length, 0);
  rejects(() => g.act(sam, 'approve', { id: q.id }), /already done/);

  // Declined and cancelled requests give nothing.
  g.act(alex, 'buy', { amount: 100 });
  g.act(sam, 'decline', { id: g.table.s.requests[0].id });
  g.act(alex, 'buy', { amount: 100 });
  g.act(alex, 'cancelRequest', { id: g.table.s.requests[0].id });
  assert.equal(g.p(alex).chips, 250);

  // The croupier is the bank: their own chips need no approval.
  assert.equal(g.act(sam, 'buy', { amount: 100 }).done, true);
  // Selling chips directly also clears any waiting ask.
  g.act(alex, 'buy', { amount: 100 });
  g.act(sam, 'sell', { playerId: alex, amount: 1000 });
  assert.equal(g.p(alex).chips, 1250);
  assert.equal(g.table.s.requests.length, 0);
});

test('switching approvals off lets buy-ins through with a croupier', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'settings', { settings: { croupierApproves: false } });
  assert.equal(g.act(alex, 'buy', { amount: 100 }).done, true);
});

test('pending requests are honoured when the croupier steps down', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(alex, 'buy', { amount: 300 });
  g.act(sam, 'stepDown');
  g.table.tick();
  assert.equal(g.p(alex).chips, 300);
  assert.equal(g.table.s.requests.length, 0);
});

test('bets are checked before anything changes', () => {
  const g = setup();
  const alex = g.join('Alex');
  rejects(() => g.act(alex, 'bet', { key: 'red', amount: 10 }), /need chips/);
  g.act(alex, 'buy', { amount: 100 });
  rejects(() => g.act(alex, 'bet', { key: 'purple', amount: 10 }), /not on this table/);
  rejects(() => g.act(alex, 'bet', { key: 'red', amount: 0 }), /at least 1/);
  rejects(() => g.act(alex, 'bet', { key: 'red', amount: 'lots' }), /at least 1/);
  rejects(() => g.act(alex, 'bet', { key: 'red', amount: 101 }), /only have 100/);
  rejects(() => g.act(alex, 'bet', { key: 'straight:00', amount: 5 }), /not on this table/);
  assert.equal(g.p(alex).chips, 100);
  assert.deepEqual(g.round().bets, {});

  g.act(alex, 'bet', { key: 'red', amount: 30 });
  g.act(alex, 'bet', { key: 'red', amount: 20 });
  assert.deepEqual(g.round().bets[alex], { red: 50 });
  assert.equal(g.p(alex).chips, 50);
});

test('the table limit is per spot', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'settings', { settings: { maxBet: 50 } });
  g.act(sam, 'sell', { playerId: alex, amount: 500 });
  g.act(alex, 'bet', { key: 'red', amount: 40 });
  rejects(() => g.act(alex, 'bet', { key: 'red', amount: 20 }), /limit is 50/);
  g.act(alex, 'bet', { key: 'black', amount: 50 });
  rejects(() => g.act(alex, 'double'), /limit/);
  assert.equal(g.p(alex).chips, 410);
});

test('every kind of bet settles at the right odds', () => {
  const g = setup();
  const alex = g.join('Alex');
  g.act(alex, 'buy', { amount: 1000 });
  const bets = {
    'straight:17': 10, // 35 to 1
    'split:17-20': 10, // 17 to 1
    'street:16-17-18': 10, // 11 to 1
    'corner:16-17-19-20': 10, // 8 to 1
    'line:13-14-15-16-17-18': 10, // 5 to 1
    col2: 10, // 2 to 1
    dozen2: 10, // 2 to 1
    black: 10, // even money
    odd: 10,
    low: 10,
    red: 10, // these lose
    even: 10,
    high: 10,
    'straight:0': 10,
  };
  for (const [key, amount] of Object.entries(bets)) g.act(alex, 'bet', { key, amount });
  assert.equal(g.p(alex).chips, 860);
  g.spin(17);
  const back = 360 + 180 + 120 + 90 + 60 + 30 + 30 + 20 + 20 + 20;
  assert.equal(g.p(alex).chips, 860 + back);
  assert.deepEqual(g.round().payouts[alex], { staked: 140, won: back, net: back - 140 });
  assert.deepEqual(g.table.s.history.map((h) => h.n), [17]);
  assert.match(g.table.s.log.at(-1).text, /^17 black: Alex \+790$/);
});

test('zero takes the outside bets', () => {
  const g = setup();
  const alex = g.join('Alex');
  g.act(alex, 'buy', { amount: 100 });
  g.act(alex, 'bet', { key: 'red', amount: 20 });
  g.act(alex, 'bet', { key: 'dozen1', amount: 20 });
  g.act(alex, 'bet', { key: 'basket:0-1-2-3', amount: 10 });
  g.spin(0);
  assert.equal(g.p(alex).chips, 50 + 90);
});

test('the American wheel pays on double zero', () => {
  const g = setup();
  const sam = g.join('Sam');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'settings', { settings: { wheel: 'american' } });
  g.act(sam, 'buy', { amount: 100 });
  g.act(sam, 'bet', { key: 'straight:00', amount: 2 });
  g.act(sam, 'bet', { key: 'topline:0-00-1-2-3', amount: 10 });
  g.spin(37);
  assert.equal(g.p(sam).chips, 88 + 72 + 70);
  assert.equal(g.table.publicState().history.at(-1), 37);
});

test('the wheel only changes between rounds', () => {
  const g = setup();
  const sam = g.join('Sam');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'buy', { amount: 100 });
  g.act(sam, 'bet', { key: 'red', amount: 10 });
  rejects(() => g.act(sam, 'settings', { settings: { wheel: 'american' } }), /between rounds/);
  rejects(() => g.act(sam, 'settings', { settings: { autoSpinSeconds: 2 } }), /between 5 and 120/);
  g.act(sam, 'settings', { settings: { buyInPacks: [500, 100, 100, 20], tableName: '  Friday <night>  ' } });
  assert.deepEqual(g.table.settings.buyInPacks, [20, 100, 500]);
  assert.equal(g.table.settings.tableName, 'Friday night');
});

test('undo, clear, repeat and double', () => {
  const g = setup();
  const alex = g.join('Alex');
  g.act(alex, 'buy', { amount: 200 });
  rejects(() => g.act(alex, 'undo'), /Nothing to undo/);
  rejects(() => g.act(alex, 'double'), /Place a bet first/);
  rejects(() => g.act(alex, 'repeat'), /No bets from last round/);

  g.act(alex, 'bet', { key: 'red', amount: 10 });
  g.act(alex, 'bet', { key: 'straight:7', amount: 5 });
  g.act(alex, 'double');
  assert.deepEqual(g.round().bets[alex], { red: 20, 'straight:7': 10 });
  assert.equal(g.p(alex).chips, 170);
  g.act(alex, 'undo'); // takes back the double
  assert.deepEqual(g.round().bets[alex], { red: 10, 'straight:7': 5 });
  g.act(alex, 'undo');
  assert.deepEqual(g.round().bets[alex], { red: 10 });
  g.act(alex, 'clear');
  assert.equal(g.round().bets[alex], undefined);
  assert.equal(g.p(alex).chips, 200);
  rejects(() => g.act(alex, 'clear'), /No bets/);

  g.act(alex, 'bet', { key: 'red', amount: 10 });
  g.act(alex, 'bet', { key: 'straight:7', amount: 5 });
  g.spin(7); // red 7: both win
  assert.equal(g.p(alex).chips, 185 + 20 + 180);
  g.nextRound();
  g.act(alex, 'repeat');
  assert.deepEqual(g.round().bets[alex], { red: 10, 'straight:7': 5 });
  assert.equal(g.table.publicState().repeat[alex], 15);
});

test('auto dealer: the first bet starts the clock, last bets, then the ball lands', () => {
  const g = setup();
  const alex = g.join('Alex');
  g.act(alex, 'buy', { amount: 100 });
  assert.equal(g.table.nextDeadline(), null, 'nothing happens until someone bets');

  const start = g.t;
  g.act(alex, 'bet', { key: 'red', amount: 10 });
  assert.equal(g.round().autoSpinAt, start + 25_000);
  g.act(alex, 'undo');
  assert.equal(g.round().autoSpinAt, null, 'taking the only bet back stops the clock');
  g.act(alex, 'bet', { key: 'red', amount: 10 });
  assert.equal(g.table.nextDeadline(), g.t + 25_000);

  g.t += 24_999;
  assert.equal(g.table.tick(), false);
  g.t += 1;
  g.table.tick();
  assert.equal(g.round().phase, 'spinning');
  // Last bets are still allowed for a moment after the ball is launched.
  g.act(alex, 'bet', { key: 'black', amount: 10 });
  g.t = g.round().betsCloseAt;
  g.result = 3;
  g.table.tick();
  assert.equal(g.round().result, 3);
  rejects(() => g.act(alex, 'bet', { key: 'red', amount: 10 }), /closed/);
  rejects(() => g.act(alex, 'undo'), /closed/);
  rejects(() => g.act(alex, 'cashout'), /Wait until the ball lands/);
  assert.equal(g.round().landAt, g.round().betsCloseAt + 600 + 6500);

  g.t = g.round().landAt;
  g.table.tick();
  assert.equal(g.round().phase, 'result');
  assert.equal(g.p(alex).chips, 80 + 20);
  assert.equal(g.table.nextDeadline(), g.t + 10_000);
  g.nextRound();
  assert.equal(g.round().id, 2);
});

test('a croupier table waits for the croupier to spin', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(alex, 'buy', { amount: 100 });
  g.act(alex, 'bet', { key: 'red', amount: 10 });
  assert.ok(g.round().autoSpinAt);
  g.act(sam, 'becomeCroupier');
  assert.equal(g.round().autoSpinAt, null);
  assert.equal(g.table.nextDeadline(), null);
  g.t += 10 * 60_000;
  assert.equal(g.table.tick(), false);

  rejects(() => g.act(alex, 'spin'), /Only the croupier/);
  rejects(() => g.act(sam, 'nextRound'), /still running/);
  g.act(sam, 'spin');
  rejects(() => g.act(sam, 'spin'), /already spinning/);
  g.t = g.round().landAt ?? g.round().betsCloseAt;
  g.table.tick();
  g.t = g.round().landAt;
  g.table.tick();
  assert.equal(g.round().phase, 'result');
  g.act(sam, 'nextRound');
  assert.equal(g.round().phase, 'betting');
});

test('stepping down hands the table to the auto dealer', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'sell', { playerId: alex, amount: 100 });
  g.act(alex, 'bet', { key: 'red', amount: 10 });
  assert.equal(g.round().autoSpinAt, null);
  rejects(() => g.act(alex, 'stepDown'), /not the croupier/);
  g.act(sam, 'stepDown');
  assert.equal(g.table.s.croupierId, null);
  assert.equal(g.round().autoSpinAt, g.t + 25_000);
});

test('anyone can take over as croupier unless there is a PIN', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  const kit = g.join('Kit');
  g.act(sam, 'becomeCroupier');
  g.act(alex, 'becomeCroupier');
  assert.equal(g.table.s.croupierId, alex);
  assert.match(g.table.s.log.at(-1).text, /Alex took over from Sam/);
  assert.deepEqual(g.act(alex, 'becomeCroupier'), { already: true });

  rejects(() => g.act(alex, 'setPin', { pin: '12' }), /4 to 6 digits/);
  g.act(alex, 'setPin', { pin: '480913' });
  assert.equal('pin' in g.table.publicState(), false);
  rejects(() => g.act(kit, 'becomeCroupier'), /Wrong croupier PIN/);
  for (let i = 0; i < 4; i++) rejects(() => g.act(kit, 'becomeCroupier', { pin: '0000' }), /Wrong/);
  rejects(() => g.act(kit, 'becomeCroupier', { pin: '480913' }), /Too many wrong PINs/);
  g.t += 30_001;
  g.act(kit, 'becomeCroupier', { pin: '480913' });
  assert.equal(g.table.s.croupierId, kit);
});

test('the croupier can hand the table to someone with a phone', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  const { playerId: nan } = g.act(sam, 'addPlayer', { name: 'Nan', chips: 200 });
  assert.equal(g.p(nan).managed, true);
  assert.equal(g.p(nan).chips, 200);
  rejects(() => g.act(sam, 'handOver', { playerId: nan }), /no phone/);
  rejects(() => g.act(alex, 'handOver', { playerId: alex }), /Only the croupier/);
  g.act(sam, 'handOver', { playerId: alex });
  assert.equal(g.table.s.croupierId, alex);

  // Nan later picks up a phone and claims her seat.
  const ask = g.table.join({ name: 'nan' });
  assert.equal(ask.needsConfirm, true);
  const back = g.table.join({ name: 'nan', rejoin: true });
  assert.equal(back.playerId, nan);
  assert.equal(g.p(nan).managed, false);
});

test('the croupier can bet for a player without a phone', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  const { playerId: nan } = g.act(sam, 'addPlayer', { name: 'Nan', chips: 100 });
  g.act(sam, 'bet', { for: nan, key: 'red', amount: 25 });
  assert.deepEqual(g.round().bets[nan], { red: 25 });
  assert.equal(g.p(nan).chips, 75);
  rejects(() => g.act(alex, 'bet', { for: nan, key: 'red', amount: 5 }), /Only the croupier/);
  g.act(sam, 'undo', { for: nan });
  assert.equal(g.p(nan).chips, 100);
});

test('cashing out with no croupier', () => {
  const g = setup();
  const alex = g.join('Alex');
  const { token } = g.table.join({ name: 'Jo' });
  const jo = g.table.playerByToken(token).id;
  g.act(alex, 'buy', { amount: 100 });
  g.act(jo, 'buy', { amount: 250 });
  g.act(jo, 'bet', { key: 'red', amount: 50 });
  const out = g.act(jo, 'cashout');
  assert.equal(out.done, true);
  assert.deepEqual(out.summary, { chips: 250, boughtIn: 250, cashedOut: 250, net: 0 });
  assert.equal(g.p(jo), null);
  assert.equal(g.table.playerByToken(token), null);
  assert.equal(g.table.departedByToken(token).cashedOut, 250);
  assert.equal(g.round().bets[jo], undefined);
  assert.equal(g.round().autoSpinAt, null, 'no bets left, so no auto spin');
});

test('cashing out through the croupier', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'sell', { playerId: alex, amount: 100 });
  assert.deepEqual(g.act(alex, 'cashout'), { pending: true });
  const q = g.table.s.requests[0];
  assert.equal(q.type, 'cashout');
  const out = g.act(sam, 'approve', { id: q.id });
  assert.equal(out.summary.chips, 100);
  assert.equal(g.table.s.players.length, 1);
  assert.equal(g.table.bank().cashedOut, 100);
});

test('a request from someone who already left is cleared', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(alex, 'buy', { amount: 100 });
  const q = g.table.s.requests[0];
  // Leaving clears their requests, so an old id is simply done.
  g.act(sam, 'removePlayer', { playerId: alex });
  rejects(() => g.act(sam, 'approve', { id: q.id }), /already done/);
  // A stale request that slipped through is dropped, not paid.
  g.table.s.requests.push({ ...q });
  assert.deepEqual(g.act(sam, 'approve', { id: q.id }), { gone: true });
  assert.equal(g.table.s.requests.length, 0);
});

test('the croupier leaving puts the auto dealer back', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'sell', { playerId: alex, amount: 100 });
  g.act(alex, 'bet', { key: 'red', amount: 10 });
  const out = g.act(sam, 'cashout');
  assert.equal(out.done, true);
  assert.equal(g.table.s.croupierId, null);
  assert.equal(g.round().autoSpinAt, g.t + 25_000);
});

test('nobody can leave mid-spin with chips on the table', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'sell', { playerId: alex, amount: 100 });
  g.act(alex, 'bet', { key: 'red', amount: 10 });
  g.act(sam, 'spin');
  g.t = g.round().betsCloseAt;
  g.table.tick();
  rejects(() => g.act(sam, 'removePlayer', { playerId: alex }), /Wait until the ball lands/);
  rejects(() => g.act(sam, 'refundAll'), /closed/);
  g.t = g.round().landAt;
  g.table.tick();
  assert.ok(g.act(sam, 'removePlayer', { playerId: alex }).summary);
});

test('return all bets', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  rejects(() => g.act(sam, 'refundAll'), /no bets/);
  g.act(sam, 'sell', { playerId: alex, amount: 100 });
  g.act(sam, 'sell', { playerId: sam, amount: 100 });
  g.act(alex, 'bet', { key: 'red', amount: 10 });
  g.act(sam, 'bet', { key: 'black', amount: 30 });
  g.act(sam, 'refundAll');
  assert.equal(g.p(alex).chips, 100);
  assert.equal(g.p(sam).chips, 100);
  assert.equal(g.table.tableBetTotal(), 0);
});

test('chip corrections', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'adjust', { playerId: alex, delta: 40 });
  assert.equal(g.p(alex).chips, 40);
  assert.equal(g.p(alex).adjusted, 40);
  rejects(() => g.act(sam, 'adjust', { playerId: alex, delta: -50 }), /only has 40/);
  rejects(() => g.act(sam, 'adjust', { playerId: alex, delta: 0 }), /add or take/);
  g.act(sam, 'adjust', { playerId: alex, delta: -15 });
  assert.equal(g.p(alex).chips, 25);
  assert.equal(g.table.bank().houseNet, -25);
});

test('the bank always balances over a long night', () => {
  // Deterministic pseudo-random choices so a failure can be replayed.
  let seed = 12345;
  const rnd = (n) => {
    seed = (seed + 0x6d2b79f5) | 0;
    let x = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    x = (x + Math.imul(x ^ (x >>> 7), 61 | x)) ^ x;
    return ((x ^ (x >>> 14)) >>> 0) % n;
  };
  const g = setup();
  const keys = buildSpots('european').list.map((s) => s.key);
  const ids = ['Ann', 'Bo', 'Cy', 'Di', 'Ed'].map((name) => g.join(name));
  const sam = g.join('Sam');
  let houseExpected = 0;
  const check = () => {
    const bank = g.table.bank();
    assert.equal(bank.houseNet, houseExpected);
    for (const p of g.table.s.players) assert.ok(p.chips >= 0 && Number.isInteger(p.chips));
  };

  for (let round = 0; round < 300; round++) {
    // People come and go, and the croupier role changes hands.
    if (rnd(10) === 0) {
      const live = g.table.s.players.filter((p) => p.id !== sam);
      if (live.length > 2) g.act(live[rnd(live.length)].id, 'cashout');
    }
    if (rnd(8) === 0 && g.table.s.players.length < 30) ids.push(g.join(`P${round}`));
    if (rnd(6) === 0) {
      if (g.table.s.croupierId) g.act(g.table.s.croupierId, 'stepDown');
      else g.act(sam, 'becomeCroupier');
    }
    for (const p of [...g.table.s.players]) {
      if (p.chips < 50) {
        const out = g.act(p.id, 'buy', { amount: 500 });
        if (out.pending) g.act(g.table.s.croupierId, 'approve', { id: g.table.s.requests.at(-1).id });
      }
      if (rnd(7) === 0 && g.table.s.croupierId) {
        const delta = rnd(2) ? 5 : -Math.min(5, p.chips);
        if (delta) {
          g.act(g.table.s.croupierId, 'adjust', { playerId: p.id, delta });
          houseExpected -= delta;
        }
      }
      for (let b = rnd(4); b > 0; b--) {
        const amount = 1 + rnd(20);
        if (amount <= p.chips) g.act(p.id, 'bet', { key: keys[rnd(keys.length)], amount });
      }
      if (rnd(9) === 0 && g.table.playerBetTotal(p.id)) g.act(p.id, 'undo');
    }
    check();
    if (!g.table.tableBetTotal()) continue;
    const result = WHEELS.european.order[rnd(37)];
    const staked = g.table.tableBetTotal();
    const spots = buildSpots('european');
    let paid = 0;
    for (const bets of Object.values(g.round().bets)) {
      for (const [key, amount] of Object.entries(bets)) paid += winnings(spots.byKey.get(key), amount, result);
    }
    g.spin(result);
    houseExpected += staked - paid;
    check();
    g.nextRound();
    check();
  }
  assert.ok(g.table.s.history.length > 200);
});

test('a restart picks up where the table left off', () => {
  const g = setup();
  const sam = g.join('Sam');
  const alex = g.join('Alex');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'sell', { playerId: alex, amount: 100 });
  g.act(alex, 'bet', { key: 'straight:17', amount: 10 });
  g.act(sam, 'spin');
  g.t = g.round().betsCloseAt;
  g.result = 17;
  g.table.tick();

  // The laptop sleeps through the landing and wakes much later.
  const saved = JSON.parse(JSON.stringify(g.table.toJSON()));
  const h = setup(saved);
  h.t = g.t + 60_000;
  h.table.tick();
  assert.equal(h.round().phase, 'result');
  assert.equal(h.p(alex).chips, 90 + 360);
  h.t += 10_000;
  h.table.tick();
  assert.equal(h.round().phase, 'betting');
  assert.equal(h.round().id, 2);
  assert.equal(h.table.s.croupierId, sam);
  assert.equal(h.table.playerByToken(Object.keys(saved.tokens)[1]).id, alex);
});

test('a damaged or partial save still loads', () => {
  const t = new Table({ state: { players: [{ id: 'p1', name: 'Old', color: '#FFD166' }], croupierId: 'gone', settings: { wheel: 'martian' } } });
  assert.equal(t.s.croupierId, null);
  assert.equal(t.settings.wheel, 'european');
  assert.equal(t.player('p1').chips, 0);
  assert.equal(t.s.round.phase, 'betting');
  assert.deepEqual(t.publicState().history, []);
});

test('a new night keeps the settings and PIN but clears the table', () => {
  const g = setup();
  const sam = g.join('Sam');
  g.act(sam, 'becomeCroupier');
  g.act(sam, 'setPin', { pin: '1357' });
  g.act(sam, 'settings', { settings: { autoSpinSeconds: 40 } });
  g.act(sam, 'buy', { amount: 100 });
  let archived = null;
  g.table.on('reset', (old) => { archived = old; });
  g.act(sam, 'resetNight');
  assert.equal(archived.players[0].name, 'Sam');
  assert.equal(g.table.s.players.length, 0);
  assert.equal(g.table.s.croupierId, null);
  assert.equal(g.table.s.pin, '1357');
  assert.equal(g.table.settings.autoSpinSeconds, 40);
  assert.equal(g.table.bank().boughtIn, 0);
});

test('the public state hides PINs and tokens', () => {
  const g = setup();
  const { token } = g.table.join({ name: 'Alex' });
  g.table.setPin('480913');
  const text = JSON.stringify(g.table.publicState());
  assert.equal(text.includes(token), false);
  assert.equal(text.includes('480913'), false);
  assert.equal(text.includes('"tokens"'), false);
  assert.equal(g.table.publicState().pinSet, true);
});

test('renaming and colours', () => {
  const g = setup();
  const alex = g.join('Alex');
  g.join('Sam');
  rejects(() => g.act(alex, 'rename', { name: 'sam' }), /already has that name/);
  g.act(alex, 'rename', { name: 'Lex' });
  assert.equal(g.p(alex).name, 'Lex');
  g.act(alex, 'color', { color: '#9B8CFF' });
  assert.equal(g.p(alex).color, '#9B8CFF');
  g.act(alex, 'color', { color: 'url(javascript:alert(1))' });
  assert.match(g.p(alex).color, /^#[0-9A-F]{6}$/);
  rejects(() => g.act(alex, 'fly'), /Unknown action/);
  rejects(() => g.table.act('nobody', { type: 'bet' }), /not at the table/);
});
