// The blackjack table. The cards are real and dealt by hand; this keeps the
// bets. Players bet from their phones, the dealer closes the bets, marks how
// each hand finished and pays everyone out.
//
// A round is 'betting' (chips can go down) or 'playing' (the cards are out).
// Paying out opens the next round's bets straight away, and the last round
// stays in `previous` so the dealer can take a wrong payout back.

import { GameError, MAX_CHIPS, intIn, sum } from './util.js';
import { MAX_HANDS, OUTCOMES, handReturn, isDoubled, outcomesFor } from '../shared/blackjack.js';

export function freshBlackjack() {
  return { round: 1, phase: 'betting', dealerId: null, hands: {}, previous: null, lastBets: {} };
}

export class Blackjack {
  constructor(table) {
    this.table = table;
  }

  get s() {
    return this.table.s.blackjack;
  }

  /** Chips a player has out on their hands. */
  staked(pid) {
    return sum((this.s.hands[pid] || []).map((h) => h.stake));
  }

  total() {
    return sum(Object.keys(this.s.hands).map((pid) => this.staked(pid)));
  }

  isDealer(p) {
    return Boolean(p) && this.s.dealerId === p.id;
  }

  needBetting() {
    if (this.s.phase !== 'betting') throw new GameError('The cards are out. Wait for the next hand.');
  }

  needPlaying() {
    if (this.s.phase !== 'playing') throw new GameError('Deal the cards first.');
  }

  /** The player an action is for: yourself, or anyone if you are the dealer. */
  target(me, action) {
    if (!action.for || action.for === me.id) return me;
    if (!this.isDealer(me)) throw new GameError('Only the blackjack dealer can bet for someone else.');
    return this.table.seated(action.for);
  }

  // Betting ---------------------------------------------------------------

  bet(me, action) {
    const p = this.target(me, action);
    this.place(p, intIn(action.amount, 1, MAX_CHIPS, 'Bet'));
    return { chips: p.chips };
  }

  place(p, amount) {
    this.needBetting();
    if (this.isDealer(p)) throw new GameError('You are dealing, so you cannot bet on a hand.');
    const max = this.table.settings.maxBet;
    const now = this.staked(p.id);
    if (max && now + amount > max) throw new GameError(`The table limit is ${max} chips per hand.`);
    this.table.needChips(p, amount);
    p.chips -= amount;
    this.s.hands[p.id] = [{ base: now + amount, stake: now + amount, outcome: null, returned: null }];
  }

  clear(me, action) {
    const p = this.target(me, action);
    this.needBetting();
    if (!this.refund(p.id)) throw new GameError('No bet to take back.');
    return { chips: p.chips };
  }

  repeat(me, action) {
    const p = this.target(me, action);
    const last = this.s.lastBets[p.id];
    if (!last) throw new GameError('No bet from the last hand to repeat.');
    this.needBetting();
    const more = last - this.staked(p.id);
    if (more <= 0) throw new GameError('Your bet is already down.');
    this.place(p, more);
    return { chips: p.chips };
  }

  /** Give a player back every chip on their hands. */
  refund(pid) {
    const total = this.staked(pid);
    const p = this.table.player(pid);
    if (p) p.chips += total;
    delete this.s.hands[pid];
    return total;
  }

  // While the cards are out -------------------------------------------------

  hand(pid, index) {
    const hands = this.s.hands[pid];
    const hand = hands && hands[Number(index) || 0];
    if (!hand) throw new GameError('That hand is not in play.');
    return { hands, hand };
  }

  double(me, action) {
    const p = this.target(me, action);
    this.needPlaying();
    const { hand } = this.hand(p.id, action.hand);
    if (hand.outcome) throw new GameError('That hand is finished.');
    if (isDoubled(hand)) throw new GameError('That hand is already doubled.');
    this.table.needChips(p, hand.base);
    p.chips -= hand.base;
    hand.stake += hand.base;
    return { chips: p.chips };
  }

  split(me, action) {
    const p = this.target(me, action);
    this.needPlaying();
    const { hands, hand } = this.hand(p.id, action.hand);
    if (hand.outcome) throw new GameError('That hand is finished.');
    if (isDoubled(hand)) throw new GameError('A doubled hand cannot be split.');
    if (hands.length >= MAX_HANDS) throw new GameError(`${MAX_HANDS} hands is the most you can split to.`);
    this.table.needChips(p, hand.base);
    p.chips -= hand.base;
    hands.splice(hands.indexOf(hand) + 1, 0, { base: hand.base, stake: hand.base, outcome: null, returned: null });
    return { chips: p.chips };
  }

  /** The dealer takes back a double, or else a split, that was tapped by mistake. */
  takeBack(me, action) {
    this.needPlaying();
    const p = this.table.seated(action.playerId);
    const { hands, hand } = this.hand(p.id, action.hand);
    if (isDoubled(hand)) {
      p.chips += hand.stake - hand.base;
      hand.stake = hand.base;
    } else if (hands.length > 1) {
      p.chips += hand.stake;
      hands.splice(hands.indexOf(hand), 1);
    } else {
      throw new GameError('That hand has not been doubled or split.');
    }
    return {};
  }

  // Dealing -----------------------------------------------------------------

  takeSeat(me, action) {
    if (this.isDealer(me)) return { already: true };
    this.table.checkPin(me, action.pin);
    const before = this.table.player(this.s.dealerId);
    // The dealer is the bank, so a bet of their own comes back to them.
    if (this.s.phase === 'betting') this.refund(me.id);
    this.s.dealerId = me.id;
    this.table.log(before ? `${me.name} took over from ${before.name} as blackjack dealer` : `${me.name} is dealing blackjack`);
    return {};
  }

  leaveSeat(me) {
    this.s.dealerId = null;
    this.table.log(`${me.name} stopped dealing blackjack`);
    return {};
  }

  deal() {
    this.needBetting();
    const entries = Object.entries(this.s.hands);
    if (!entries.length) throw new GameError('Nobody has bet yet.');
    this.s.phase = 'playing';
    this.s.previous = null;
    for (const [pid, hands] of entries) this.s.lastBets[pid] = hands[0].base;
    return {};
  }

  /** Dealt too early: open the bets again, as long as nothing has happened yet. */
  undeal() {
    this.needPlaying();
    if (Object.values(this.s.hands).some((hands) => hands.length > 1 || isDoubled(hands[0]) || hands[0].outcome)) {
      throw new GameError('Hands have already been played. Finish this round first.');
    }
    this.s.phase = 'betting';
    return {};
  }

  outcome(me, action) {
    this.needPlaying();
    const { hands, hand } = this.hand(String(action.playerId), action.hand);
    const outcome = action.outcome ? String(action.outcome) : null;
    if (outcome && !outcomesFor(hands, hand).includes(outcome)) {
      throw new GameError(Object.hasOwn(OUTCOMES, outcome) ? 'A split or doubled hand cannot be a blackjack.' : 'Unknown result.');
    }
    hand.outcome = outcome;
    return {};
  }

  /** Mark every hand that has no result yet: the dealer went bust, or beat the table. */
  rest(me, action) {
    this.needPlaying();
    const outcome = String(action.outcome || '');
    if (!['win', 'push', 'lose'].includes(outcome)) throw new GameError('Unknown result.');
    for (const hands of Object.values(this.s.hands)) {
      for (const hand of hands) hand.outcome ||= outcome;
    }
    return {};
  }

  settle() {
    this.needPlaying();
    const entries = Object.entries(this.s.hands);
    if (entries.some(([, hands]) => hands.some((h) => !h.outcome))) throw new GameError('Mark every hand first.');
    const results = [];
    for (const [pid, hands] of entries) {
      for (const hand of hands) hand.returned = handReturn(hand.stake, hand.outcome);
      const p = this.table.player(pid);
      if (!p) continue;
      const returned = sum(hands.map((h) => h.returned));
      const staked = this.staked(pid);
      p.chips += returned;
      this.table.record(p, 'blackjack', staked, returned);
      results.push([p.name, returned - staked]);
    }
    const winners = results.filter(([, net]) => net > 0).sort((a, b) => b[1] - a[1]).map(([name, net]) => `${name} +${net}`);
    this.table.log(`Blackjack: ${winners.length ? `${winners.slice(0, 4).join(', ')}${winners.length > 4 ? ' and more' : ''}` : 'nobody beat the dealer'}`);
    this.s.previous = { round: this.s.round, paidAt: this.table.now(), hands: this.s.hands };
    this.s.round += 1;
    this.s.phase = 'betting';
    this.s.hands = {};
    this.table.emit('hand', this.s.round);
    return {};
  }

  /** Take the last payout back so the dealer can correct a result. */
  reopen(me) {
    this.needBetting();
    const { previous } = this.s;
    if (!previous) throw new GameError('There is no hand to fix.');
    const entries = Object.entries(previous.hands);
    const paid = (hands) => sum(hands.map((h) => h.returned));
    // Check everyone first, so the round is either reopened whole or not at all.
    for (const [pid, hands] of entries) {
      const p = this.table.player(pid);
      if (p.chips + this.staked(pid) < paid(hands)) {
        throw new GameError(`${p.name} has already used those chips. Correct it from the player list.`);
      }
    }
    for (const pid of Object.keys(this.s.hands)) this.refund(pid);
    for (const [pid, hands] of entries) {
      const p = this.table.player(pid);
      p.chips -= paid(hands);
      this.table.record(p, 'blackjack', sum(hands.map((h) => h.stake)), paid(hands), -1);
      for (const hand of hands) hand.returned = null;
    }
    this.s.round = previous.round;
    this.s.phase = 'playing';
    this.s.hands = previous.hands;
    this.s.previous = null;
    this.table.log(`${me.name} is correcting the last blackjack hand`);
    return {};
  }

  /** A misdeal: every chip goes back and the bets open again. */
  refundAll(me) {
    if (!this.total()) throw new GameError('There are no bets on the table.');
    for (const pid of Object.keys(this.s.hands)) this.refund(pid);
    this.s.phase = 'betting';
    this.table.log(`${me.name} returned all blackjack bets`);
    return {};
  }

  // Leaving -----------------------------------------------------------------

  checkCanLeave(p) {
    if (this.s.phase === 'playing' && this.s.hands[p.id]) throw new GameError('Wait until the blackjack hand is finished.');
  }

  /** Called as a player cashes out: bets come back, and the seat is cleared. */
  removePlayer(p) {
    this.refund(p.id);
    delete this.s.lastBets[p.id];
    if (this.s.previous) {
      delete this.s.previous.hands[p.id];
      if (!Object.keys(this.s.previous.hands).length) this.s.previous = null;
    }
    if (this.isDealer(p)) this.s.dealerId = null;
  }

  publicState() {
    const { round, phase, dealerId, hands, previous, lastBets } = this.s;
    return { round, phase, dealerId, hands, previous, lastBets };
  }
}
