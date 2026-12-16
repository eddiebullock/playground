// The slot machine. Each spin is settled at once on the server; the phone then
// spins its reels to the stops it was given.

import { GameError, MAX_CHIPS, intIn } from './util.js';
import { REELS, TRIPLES, lineAt, lineMultiple } from '../shared/slots.js';

export class Slots {
  constructor(table) {
    this.table = table;
  }

  spin(me, action) {
    const { table } = this;
    const bet = intIn(action.bet, 1, MAX_CHIPS, 'Bet');
    const max = table.settings.slotMaxBet;
    if (max && bet > max) throw new GameError(`The most you can bet on a spin is ${max} chips.`);
    table.needChips(me, bet);
    const stops = REELS.map((reel) => table.random(reel.length));
    const multiple = lineMultiple(lineAt(stops));
    const won = bet * multiple;
    me.chips += won - bet;
    table.record(me, 'slots', bet, won);
    if (multiple === TRIPLES.seven) table.log(`${me.name} hit three sevens on the slots: +${won - bet}`);
    return { stops, bet, won, chips: me.chips, plays: me.games.slots.plays };
  }
}
