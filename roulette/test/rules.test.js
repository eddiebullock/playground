import test from 'node:test';
import assert from 'node:assert/strict';
import {
  WHEELS, DOUBLE_ZERO, PAYOUTS, colorOf, labelOf, spokenResult, cellOf,
  buildSpots, hitTest, tapTolerance, winnings, winningKeys,
} from '../shared/rules.js';

const countKinds = (spots) => {
  const out = {};
  for (const s of spots.list) out[s.kind] = (out[s.kind] || 0) + 1;
  return out;
};

test('each wheel has every pocket exactly once', () => {
  const eu = WHEELS.european.order;
  assert.equal(eu.length, 37);
  assert.deepEqual([...eu].sort((a, b) => a - b), Array.from({ length: 37 }, (_, i) => i));
  const us = WHEELS.american.order;
  assert.equal(us.length, 38);
  assert.deepEqual([...us].sort((a, b) => a - b), Array.from({ length: 38 }, (_, i) => i));
  assert.equal(us.indexOf(DOUBLE_ZERO), 19, '00 sits opposite 0');
});

test('colours alternate red and black round the European wheel', () => {
  const eu = WHEELS.european.order;
  for (let i = 1; i < eu.length - 1; i++) {
    assert.notEqual(colorOf(eu[i]), colorOf(eu[i + 1]), `${eu[i]} and ${eu[i + 1]} are neighbours`);
  }
  const reds = Array.from({ length: 36 }, (_, i) => i + 1).filter((n) => colorOf(n) === 'red');
  assert.equal(reds.length, 18);
  assert.equal(colorOf(0), 'green');
  assert.equal(colorOf(DOUBLE_ZERO), 'green');
});

test('labels and the spoken result', () => {
  assert.equal(labelOf(DOUBLE_ZERO), '00');
  assert.equal(labelOf(7), '7');
  assert.equal(spokenResult(0), 'Zero.');
  assert.equal(spokenResult(DOUBLE_ZERO), 'Double zero.');
  assert.equal(spokenResult(17), 'Seventeen, black.');
  assert.equal(spokenResult(32), 'Thirty two, red.');
  assert.equal(spokenResult(20), 'Twenty, black.');
});

test('the board puts 3-6-9 on the top row', () => {
  assert.deepEqual(cellOf(3), { c: 0, r: 0 });
  assert.deepEqual(cellOf(1), { c: 0, r: 2 });
  assert.deepEqual(cellOf(35), { c: 11, r: 1 });
});

test('the European table has every standard bet', () => {
  const spots = buildSpots('european');
  assert.equal(spots.list.length, 157);
  assert.deepEqual(countKinds(spots), {
    straight: 37, split: 60, trio: 2, basket: 1, corner: 22, street: 12, line: 11, column: 3, dozen: 3, even: 6,
  });
});

test('the American table adds 00 and the top line', () => {
  const spots = buildSpots('american');
  assert.equal(spots.list.length, 160);
  assert.deepEqual(countKinds(spots), {
    straight: 38, split: 62, trio: 2, topline: 1, corner: 22, street: 12, line: 11, column: 3, dozen: 3, even: 6,
  });
  assert.ok(spots.byKey.has('straight:00'));
  assert.ok(spots.byKey.has('split:0-00'));
  assert.ok(spots.byKey.has('topline:0-00-1-2-3'));
});

test('every bet pays fairly apart from the zeros', () => {
  for (const wheel of Object.keys(WHEELS)) {
    const spots = buildSpots(wheel);
    const pockets = WHEELS[wheel].order;
    for (const s of spots.list) {
      assert.equal(s.payout, PAYOUTS[s.kind]);
      // Chips returned over one spin of every pocket, for a 1-chip bet.
      const back = pockets.reduce((acc, n) => acc + winnings(s, 1, n), 0);
      assert.equal(back, s.kind === 'topline' ? 35 : 36, `${wheel} ${s.key}`);
    }
  }
});

test('winnings include the stake', () => {
  const spots = buildSpots('european');
  assert.equal(winnings(spots.byKey.get('straight:17'), 10, 17), 360);
  assert.equal(winnings(spots.byKey.get('straight:17'), 10, 18), 0);
  assert.equal(winnings(spots.byKey.get('split:17-20'), 10, 20), 180);
  assert.equal(winnings(spots.byKey.get('corner:16-17-19-20'), 10, 16), 90);
  assert.equal(winnings(spots.byKey.get('red'), 10, 0), 0);
  assert.equal(winnings(spots.byKey.get('dozen2'), 5, 24), 15);
});

test('zero only wins the bets that cover it', () => {
  const keys = winningKeys(buildSpots('european'), 0).sort();
  assert.deepEqual(keys, ['basket:0-1-2-3', 'split:0-1', 'split:0-2', 'split:0-3', 'straight:0', 'trio:0-1-2', 'trio:0-2-3']);
});

test('taps find the bet under them', () => {
  const spots = buildSpots('european');
  const at = (x, y) => hitTest(spots, x, y)?.key;
  assert.equal(at(5.5, 1.5), 'straight:17');
  assert.equal(at(6.02, 1.5), 'split:17-20');
  assert.equal(at(5.5, 1.03), 'split:17-18');
  assert.equal(at(6.05, 0.97), 'corner:17-18-20-21');
  assert.equal(at(5.5, 2.95), 'street:16-17-18');
  assert.equal(at(5.03, 3.02), 'line:13-14-15-16-17-18');
  assert.equal(at(-0.5, 1.5), 'straight:0');
  assert.equal(at(0, 2.5), 'split:0-1');
  assert.equal(at(0, 3), 'basket:0-1-2-3');
  assert.equal(at(12.5, 0.5), 'col3');
  assert.equal(at(12.5, 2.5), 'col1');
  assert.equal(at(2, 3.6), 'dozen1');
  assert.equal(at(5, 4.5), 'red');
  assert.equal(at(11.9, 4.5), 'high');
  assert.equal(at(-0.5, 4.5), undefined);
});

test('every chip position hits its own bet', () => {
  for (const wheel of Object.keys(WHEELS)) {
    const spots = buildSpots(wheel);
    for (const s of spots.list) {
      assert.equal(hitTest(spots, s.x, s.y)?.key, s.key, `${wheel} ${s.key}`);
    }
  }
});

test('on a phone, most of a number bets the number and lines stay easy to hit', () => {
  const spots = buildSpots('european');
  // Number cells on phones: about 72-74 px wide (board y) and 25-42 px tall (board x).
  for (const [pxX, pxY] of [[25, 72], [32, 74], [42, 74]]) {
    const { tx, ty } = tapTolerance(pxX, pxY);
    let straight = 0;
    let total = 0;
    for (let i = 0; i < 40; i++) {
      for (let j = 0; j < 40; j++) {
        total++;
        if (hitTest(spots, 5 + (i + 0.5) / 40, 1 + (j + 0.5) / 40, tx, ty)?.key === 'straight:17') straight++;
      }
    }
    assert.ok(straight / total >= 0.45, `${pxX}x${pxY}: ${Math.round((100 * straight) / total)}% of 17 bets 17`);
    // A tap 6 px off the centre of 17 towards a line is still 17.
    assert.equal(hitTest(spots, 5.5 + 6 / pxX, 1.5, tx, ty).key, 'straight:17');
    // Taps 3 px from a line or 4 px from a corner bet the line or corner.
    assert.equal(hitTest(spots, 6 - 3 / pxX, 1.5, tx, ty).key, 'split:17-20');
    assert.equal(hitTest(spots, 5.5, 1 + 3 / pxY, tx, ty).key, 'split:17-18');
    assert.equal(hitTest(spots, 6 - 4 / pxX, 1 + 4 / pxY, tx, ty).key, 'corner:17-18-20-21');
  }
});
