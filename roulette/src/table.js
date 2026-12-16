// The party: players, chips, buy-ins and cash-outs, winnings, and the roulette
// table with its croupier and round clock. Blackjack and the slots live in
// their own files and share the same players and chips. Pure game logic: the
// server feeds it a clock, a random source and player actions, and broadcasts
// whatever publicState() returns.

import { EventEmitter } from 'node:events';
import crypto from 'node:crypto';
import { buildSpots, WHEELS, labelOf, colorOf, winnings, riggedNote } from '../shared/rules.js';
import { Blackjack, freshBlackjack } from './blackjack.js';
import { Slots } from './slots.js';
import { GameError, MAX_CHIPS, cleanText, intIn, sum, toInt } from './util.js';

export { GameError };

/** The games that share the players' chips, in the order screens list them. */
export const GAMES = ['roulette', 'blackjack', 'slots'];

export const PLAYER_COLORS = [
  { hex: '#FFD166', name: 'Sun' },
  { hex: '#4CC9F0', name: 'Sky' },
  { hex: '#F72585', name: 'Rose' },
  { hex: '#7BF1A8', name: 'Mint' },
  { hex: '#FF9F1C', name: 'Tangerine' },
  { hex: '#9B8CFF', name: 'Violet' },
  { hex: '#2EC4B6', name: 'Teal' },
  { hex: '#FF6B6B', name: 'Coral' },
  { hex: '#F1F5F9', name: 'Pearl' },
  { hex: '#C5F04A', name: 'Lime' },
  { hex: '#FFADC6', name: 'Blush' },
  { hex: '#94A3B8', name: 'Slate' },
];

export const DEFAULT_SETTINGS = {
  tableName: 'Party Roulette',
  croupierName: 'Joe',
  wheel: 'european',
  autoSpinSeconds: 25,
  lastBetsSeconds: 3,
  resultSeconds: 10,
  buyInPacks: [100, 250, 500, 1000],
  starterChips: 0,
  croupierApproves: true,
  maxBet: 0,
  slotMaxBet: 100,
  chipValue: 0,
  currency: '£',
  voice: true,
  sounds: true,
};

// After bets close the ball keeps its free spin for pathDelayMs (time for every
// screen to learn the result), then takes pathMs to drop into its pocket.
export const DEFAULT_TIMING = { pathDelayMs: 600, pathMs: 6500 };

const MAX_PLAYERS = 40;
const PIN_TRIES = 5;
const PIN_LOCK_MS = 30_000;
const POPUP_MAX = 140;
const POPUP_STYLES = new Set(['note', 'alarm', 'party']);

const sameName = (a, b) => a.toLowerCase() === b.toLowerCase();

const freshGames = () => Object.fromEntries(GAMES.map((g) => [g, { plays: 0, staked: 0, net: 0 }]));
const winningsOf = (p) => sum(GAMES.map((g) => p.games[g].net));

const SETTING_RULES = {
  tableName: (v) => cleanText(v, 24) || DEFAULT_SETTINGS.tableName,
  croupierName: (v) => cleanText(v, 16),
  wheel: (v) => {
    if (!WHEELS[v]) throw new GameError('Unknown wheel.');
    return v;
  },
  autoSpinSeconds: (v) => intIn(v, 5, 120, 'Auto-spin time'),
  lastBetsSeconds: (v) => intIn(v, 0, 10, 'Last-bets time'),
  resultSeconds: (v) => intIn(v, 3, 60, 'Result time'),
  buyInPacks: (v) => {
    if (!Array.isArray(v) || v.length < 1 || v.length > 6) throw new GameError('Give between 1 and 6 buy-in amounts.');
    const packs = [...new Set(v.map((x) => intIn(x, 1, 100000, 'A buy-in amount')))].sort((a, b) => a - b);
    return packs;
  },
  starterChips: (v) => intIn(v, 0, 100000, 'Free starting chips'),
  croupierApproves: (v) => Boolean(v),
  maxBet: (v) => intIn(v, 0, 1000000, 'Table limit'),
  slotMaxBet: (v) => intIn(v, 0, 1000000, 'Slots limit'),
  chipValue: (v) => {
    const n = Number(v);
    if (!(n >= 0 && n <= 1000)) throw new GameError('Chip value must be between 0 and 1000.');
    return Math.round(n * 10000) / 10000;
  },
  currency: (v) => cleanText(v, 3),
  voice: (v) => Boolean(v),
  sounds: (v) => Boolean(v),
};

function freshRound(id) {
  return {
    id,
    phase: 'betting',
    bets: {},
    moves: {},
    autoSpinAt: null,
    spinStartAt: null,
    betsCloseAt: null,
    pathStartAt: null,
    landAt: null,
    result: null,
    seed: 0,
    payouts: null,
    settledAt: null,
    nextRoundAt: null,
  };
}

function freshState(settings = DEFAULT_SETTINGS, pin = null, secret = null) {
  return {
    v: 1,
    createdAt: Date.now(),
    seq: 0,
    settings: { ...DEFAULT_SETTINGS, ...settings },
    pin,
    secret,
    rig: null,
    croupierId: null,
    players: [],
    departed: [],
    tokens: {},
    round: freshRound(1),
    lastBets: {},
    blackjack: freshBlackjack(),
    history: [],
    requests: [],
    log: [],
  };
}

export class Table extends EventEmitter {
  constructor({ state = null, now = () => Date.now(), random = (n) => crypto.randomInt(n), timing = {} } = {}) {
    super();
    this.now = now;
    this.random = random;
    this.timing = { ...DEFAULT_TIMING, ...timing };
    this.online = new Set();
    this.pinFails = new Map();
    this.secretFails = new Map();
    this.blackjack = new Blackjack(this);
    this.slots = new Slots(this);
    this.s = state ? Table.restore(state) : freshState();
    if (!this.s.createdAt) this.s.createdAt = this.now();
  }

  static restore(raw) {
    const base = freshState();
    const s = { ...base, ...raw };
    s.settings = { ...DEFAULT_SETTINGS, ...(raw.settings || {}) };
    if (!WHEELS[s.settings.wheel]) s.settings.wheel = 'european';
    s.round = { ...freshRound(1), ...(raw.round || {}) };
    for (const key of ['players', 'departed', 'history', 'requests', 'log']) {
      if (!Array.isArray(s[key])) s[key] = [];
    }
    for (const key of ['tokens', 'lastBets']) {
      if (!s[key] || typeof s[key] !== 'object') s[key] = {};
    }
    s.blackjack = { ...freshBlackjack(), ...(raw.blackjack || {}) };
    for (const p of [...s.players, ...s.departed]) {
      p.boughtIn ??= 0; p.cashedOut ??= 0; p.adjusted ??= 0;
    }
    for (const p of s.players) p.chips ??= 0;
    for (const p of [...s.players, ...s.departed]) {
      p.profile ??= p.id;
      if (p.games) continue;
      // Saved before there were other games: all they are up or down is roulette.
      const out = s.round.phase === 'result' ? 0 : sum(Object.values(s.round.bets[p.id] || {}));
      p.games = freshGames();
      p.games.roulette.net = (p.chips || 0) + out + p.cashedOut - p.boughtIn - p.adjusted;
    }
    if (s.blackjack.dealerId && !s.players.some((p) => p.id === s.blackjack.dealerId)) s.blackjack.dealerId = null;
    if (s.croupierId && !s.players.some((p) => p.id === s.croupierId)) s.croupierId = null;
    return s;
  }

  toJSON() {
    return this.s;
  }

  // ---------------------------------------------------------------- helpers

  get settings() {
    return this.s.settings;
  }

  spots() {
    return buildSpots(this.s.settings.wheel);
  }

  player(id) {
    return id ? this.s.players.find((p) => p.id === id) || null : null;
  }

  playerByToken(token) {
    return this.player(this.s.tokens[token]);
  }

  departedByToken(token) {
    const id = this.s.tokens[token];
    if (!id) return null;
    for (let i = this.s.departed.length - 1; i >= 0; i--) {
      if (this.s.departed[i].id === id) return this.s.departed[i];
    }
    return null;
  }

  newId(prefix) {
    this.s.seq += 1;
    return `${prefix}${this.s.seq.toString(36)}${crypto.randomBytes(2).toString('hex')}`;
  }

  issueToken(playerId) {
    const token = crypto.randomBytes(18).toString('base64url');
    this.s.tokens[token] = playerId;
    return token;
  }

  log(text) {
    this.s.log.push({ at: this.now(), text });
    if (this.s.log.length > 300) this.s.log.splice(0, this.s.log.length - 300);
  }

  /** Pass lazy when nobody else is waiting to see the change, so screens can hear about it a little later. */
  changed({ lazy = false } = {}) {
    this.emit('change', { lazy });
  }

  /** The seated player with this id, or a refusal. */
  seated(id) {
    const p = this.player(id);
    if (!p) throw new GameError('That player has left.');
    return p;
  }

  needChips(p, amount) {
    if (amount <= p.chips) return;
    throw new GameError(p.chips > 0 ? `You only have ${p.chips} chips.` : 'You need chips first. Tap Buy chips.');
  }

  /** Add a finished bet to a player's winnings. Pass plays -1 to take one back. */
  record(p, game, staked, returned, plays = 1) {
    const g = p.games[game];
    g.plays += plays;
    g.staked += staked * plays;
    g.net += (returned - staked) * plays;
  }

  setOnline(playerId, isOnline) {
    const was = this.online.has(playerId);
    if (isOnline) this.online.add(playerId);
    else this.online.delete(playerId);
    return was !== isOnline;
  }

  isOnline(playerId) {
    return this.online.has(playerId);
  }

  autoApproval(p = null) {
    return !this.s.croupierId || !this.s.settings.croupierApproves || this.isBanker(p);
  }

  /** The croupier and the blackjack dealer both sell chips and cash people out. */
  isBanker(p) {
    return p != null && (p.id === this.s.croupierId || this.blackjack.isDealer(p));
  }

  betsOpen() {
    const r = this.s.round;
    if (r.phase === 'betting') return true;
    return r.phase === 'spinning' && r.result == null && this.now() < r.betsCloseAt;
  }

  tableBetTotal() {
    return sum(Object.values(this.s.round.bets).map((bets) => sum(Object.values(bets))));
  }

  playerBetTotal(pid) {
    return sum(Object.values(this.s.round.bets[pid] || {}));
  }

  pickColor(wanted) {
    const valid = PLAYER_COLORS.map((c) => c.hex);
    if (wanted && valid.includes(String(wanted).toUpperCase())) return String(wanted).toUpperCase();
    const used = new Map(valid.map((hex) => [hex, 0]));
    for (const p of this.s.players) used.set(p.color, (used.get(p.color) || 0) + 1);
    let best = valid[0];
    for (const hex of valid) if (used.get(hex) < used.get(best)) best = hex;
    return best;
  }

  // ------------------------------------------------------------------ join

  join({ name, color, rejoin = false } = {}) {
    const clean = cleanText(name, 16);
    if (!clean) throw new GameError('Type a name first.');
    const existing = this.s.players.find((p) => sameName(p.name, clean));
    if (existing) {
      if (existing.bot || this.isOnline(existing.id)) {
        throw new GameError(`${existing.name} is already playing. Pick another name.`);
      }
      if (!rejoin) {
        return { needsConfirm: true, existing: { name: existing.name, chips: existing.chips, color: existing.color } };
      }
      existing.managed = false;
      const token = this.issueToken(existing.id);
      this.log(`${existing.name} is back at the table`);
      this.changed();
      return { token, playerId: existing.id };
    }
    if (this.s.players.length >= MAX_PLAYERS) throw new GameError('The table is full.');
    const player = this.createPlayer(clean, color, { managed: false });
    const token = this.issueToken(player.id);
    this.changed();
    return { token, playerId: player.id };
  }

  createPlayer(name, color, { managed = false, bot = false } = {}) {
    const id = this.newId('p');
    // Coming back after a cash-out under the same name carries on the same winnings.
    const before = this.s.departed.findLast((d) => sameName(d.name, name));
    const player = {
      id,
      profile: before ? before.profile : id,
      name,
      color: this.pickColor(color),
      chips: 0,
      boughtIn: 0,
      cashedOut: 0,
      adjusted: 0,
      games: freshGames(),
      joinedAt: this.now(),
      managed,
    };
    if (bot) player.bot = true;
    this.s.players.push(player);
    const starter = this.s.settings.starterChips;
    if (starter > 0) {
      player.chips += starter;
      player.boughtIn += starter;
    }
    this.log(`${name} joined the table${starter > 0 ? ` with ${starter} free chips` : ''}`);
    return player;
  }

  // --------------------------------------------------------------- actions

  act(playerId, action = {}) {
    const me = this.player(playerId);
    if (!me) throw new GameError('You are not at the table any more.');
    const type = String(action.type || '');
    const entry = Object.hasOwn(ACTIONS, type) ? ACTIONS[type] : null;
    if (!entry) throw new GameError('Unknown action.');
    if (entry.croupier && this.s.croupierId !== me.id) throw new GameError('Only the croupier can do that.');
    if (entry.dealer && !this.blackjack.isDealer(me)) throw new GameError('Only the blackjack dealer can do that.');
    if (entry.banker && !this.isBanker(me)) throw new GameError('Only the croupier or the blackjack dealer can do that.');
    const owner = entry.game ? this[entry.game] : this;
    const result = owner[entry.method](me, action) || {};
    this.changed({ lazy: entry.lazy });
    return result;
  }

  /** The player an action applies to: yourself, or anyone if you are the croupier. */
  target(me, action) {
    if (!action.for || action.for === me.id) return me;
    if (this.s.croupierId !== me.id) throw new GameError('Only the croupier can bet for someone else.');
    return this.seated(action.for);
  }

  // Betting ---------------------------------------------------------------

  doBet(me, action) {
    const p = this.target(me, action);
    this.place(p, [[String(action.key), toInt(action.amount)]]);
    return { chips: p.chips };
  }

  place(p, placements) {
    if (!this.betsOpen()) throw new GameError('Bets are closed.');
    const spots = this.spots();
    const max = this.s.settings.maxBet;
    const mine = this.s.round.bets[p.id] || {};
    let total = 0;
    const merged = new Map();
    for (const [key, amount] of placements) {
      if (!spots.byKey.has(key)) throw new GameError('That bet is not on this table.');
      if (!(amount >= 1) || amount > MAX_CHIPS) throw new GameError('Bet at least 1 chip.');
      merged.set(key, (merged.get(key) || 0) + amount);
      total += amount;
    }
    this.needChips(p, total);
    if (max) {
      for (const [key, amount] of merged) {
        if ((mine[key] || 0) + amount > max) throw new GameError(`The table limit is ${max} chips per spot.`);
      }
    }
    const r = this.s.round;
    r.bets[p.id] = mine;
    for (const [key, amount] of merged) mine[key] = (mine[key] || 0) + amount;
    p.chips -= total;
    (r.moves[p.id] ||= []).push(placements);
    this.armAutoSpin();
  }

  doUndo(me, action) {
    const p = this.target(me, action);
    if (!this.betsOpen()) throw new GameError('Bets are closed.');
    const r = this.s.round;
    const moves = r.moves[p.id];
    if (!moves || !moves.length) throw new GameError('Nothing to undo.');
    const last = moves.pop();
    const mine = r.bets[p.id];
    for (const [key, amount] of last) {
      mine[key] -= amount;
      if (mine[key] <= 0) delete mine[key];
      p.chips += amount;
    }
    if (!Object.keys(mine).length) delete r.bets[p.id];
    if (!moves.length) delete r.moves[p.id];
    this.disarmIfEmpty();
    return { chips: p.chips };
  }

  doClear(me, action) {
    const p = this.target(me, action);
    if (!this.betsOpen()) throw new GameError('Bets are closed.');
    if (!this.playerBetTotal(p.id)) throw new GameError('No bets to clear.');
    this.refundBets(p.id);
    this.disarmIfEmpty();
    return { chips: p.chips };
  }

  doRepeat(me, action) {
    const p = this.target(me, action);
    const last = this.s.lastBets[p.id];
    if (!last || !Object.keys(last).length) throw new GameError('No bets from last round to repeat.');
    const spots = this.spots();
    const placements = Object.entries(last).filter(([key]) => spots.byKey.has(key));
    if (!placements.length) throw new GameError('Last round’s bets are not on this wheel.');
    this.place(p, placements);
    return { chips: p.chips };
  }

  doDouble(me, action) {
    const p = this.target(me, action);
    const mine = this.s.round.bets[p.id];
    if (!mine || !Object.keys(mine).length) throw new GameError('Place a bet first.');
    this.place(p, Object.entries(mine));
    return { chips: p.chips };
  }

  refundBets(pid) {
    const r = this.s.round;
    const p = this.player(pid);
    const total = this.playerBetTotal(pid);
    if (p) p.chips += total;
    delete r.bets[pid];
    delete r.moves[pid];
    return total;
  }

  armAutoSpin() {
    const r = this.s.round;
    if (r.phase === 'betting' && !this.s.croupierId && r.autoSpinAt == null && this.tableBetTotal() > 0) {
      r.autoSpinAt = this.now() + this.s.settings.autoSpinSeconds * 1000;
    }
  }

  disarmIfEmpty() {
    const r = this.s.round;
    if (r.phase === 'betting' && this.tableBetTotal() === 0) r.autoSpinAt = null;
  }

  // Chips -----------------------------------------------------------------

  doBuy(me, action) {
    const amount = intIn(action.amount, 1, 100000, 'Buy-in');
    if (this.autoApproval(me)) {
      this.credit(me, amount);
      return { done: true, chips: me.chips };
    }
    this.s.requests = this.s.requests.filter((q) => !(q.playerId === me.id && q.type === 'buy'));
    this.s.requests.push({ id: this.newId('r'), type: 'buy', playerId: me.id, amount, at: this.now() });
    this.log(`${me.name} asked ${this.player(this.s.croupierId)?.name ?? 'the croupier'} for ${amount} chips`);
    return { pending: true };
  }

  credit(p, amount, by = null) {
    p.chips += amount;
    p.boughtIn += amount;
    this.log(by ? `${by.name} sold ${p.name} ${amount} chips` : `${p.name} bought ${amount} chips`);
  }

  doCashout(me) {
    this.checkCanLeave(me);
    if (this.autoApproval(me)) {
      return { done: true, summary: this.cashOut(me) };
    }
    this.s.requests = this.s.requests.filter((q) => !(q.playerId === me.id && q.type === 'cashout'));
    this.s.requests.push({ id: this.newId('r'), type: 'cashout', playerId: me.id, at: this.now() });
    this.log(`${me.name} wants to cash out`);
    return { pending: true };
  }

  checkCanLeave(p) {
    if (!this.betsOpen() && this.s.round.phase === 'spinning' && this.playerBetTotal(p.id) > 0) {
      throw new GameError('Wait until the ball lands.');
    }
    this.blackjack.checkCanLeave(p);
  }

  cashOut(p, by = null) {
    this.checkCanLeave(p);
    if (this.betsOpen()) this.refundBets(p.id);
    this.blackjack.removePlayer(p);
    const chips = p.chips;
    p.cashedOut += chips;
    p.chips = 0;
    this.s.players = this.s.players.filter((x) => x.id !== p.id);
    const record = {
      id: p.id,
      profile: p.profile,
      name: p.name,
      color: p.color,
      boughtIn: p.boughtIn,
      cashedOut: p.cashedOut,
      adjusted: p.adjusted,
      games: p.games,
      joinedAt: p.joinedAt,
      leftAt: this.now(),
    };
    // Rigged spins are confessed at cash-out, to the player and whoever pays them.
    const confess = p.riggedSpins ? { riggedSpins: p.riggedSpins, riggedNet: p.riggedNet || 0 } : {};
    Object.assign(record, confess);
    this.s.departed.push(record);
    if (this.s.departed.length > 200) this.s.departed.splice(0, this.s.departed.length - 200);
    this.s.requests = this.s.requests.filter((q) => q.playerId !== p.id);
    delete this.s.lastBets[p.id];
    this.online.delete(p.id);
    if (this.s.croupierId === p.id) {
      this.s.croupierId = null;
      this.armAutoSpin();
    }
    this.disarmIfEmpty();
    this.log(by && by.id !== p.id ? `${by.name} cashed out ${p.name}: ${chips} chips` : `${p.name} cashed out ${chips} chips`);
    return {
      chips,
      boughtIn: p.boughtIn,
      cashedOut: p.cashedOut,
      net: p.cashedOut - p.boughtIn,
      ...confess,
    };
  }

  doCancelRequest(me, action) {
    const before = this.s.requests.length;
    this.s.requests = this.s.requests.filter((q) => !(q.id === action.id && q.playerId === me.id));
    if (this.s.requests.length === before) throw new GameError('That request is already done.');
    return {};
  }

  // Profile ---------------------------------------------------------------

  doColor(me, action) {
    me.color = this.pickColor(action.color);
    return {};
  }

  doRename(me, action) {
    const clean = cleanText(action.name, 16);
    if (!clean) throw new GameError('Type a name first.');
    if (this.s.players.some((p) => p.id !== me.id && sameName(p.name, clean))) {
      throw new GameError('Someone already has that name.');
    }
    if (clean !== me.name) this.log(`${me.name} is now ${clean}`);
    me.name = clean;
    return {};
  }

  // Croupier role ---------------------------------------------------------

  /** Throw unless `given` matches `expected`, locking a player out for a while after 5 misses. */
  checkCode(failMap, me, given, expected, wrong, locked) {
    const now = this.now();
    const fails = failMap.get(me.id) || { count: 0, until: 0 };
    if (fails.until > now) throw new GameError(locked);
    if (String(given ?? '') !== expected) {
      fails.count += 1;
      if (fails.count >= PIN_TRIES) {
        fails.count = 0;
        fails.until = now + PIN_LOCK_MS;
      }
      failMap.set(me.id, fails);
      throw new GameError(wrong);
    }
    failMap.delete(me.id);
  }

  /** Running a table, roulette or blackjack, takes the PIN when there is one. */
  checkPin(me, pin) {
    if (!this.s.pin) return;
    this.checkCode(this.pinFails, me, pin, this.s.pin, 'Wrong croupier PIN.', 'Too many wrong PINs. Try again in 30 seconds.');
  }

  doBecomeCroupier(me, action) {
    if (this.s.croupierId === me.id) return { already: true };
    this.checkPin(me, action.pin);
    const before = this.player(this.s.croupierId);
    this.s.croupierId = me.id;
    if (this.s.round.phase === 'betting') this.s.round.autoSpinAt = null;
    this.log(before ? `${me.name} took over from ${before.name} as croupier` : `${me.name} is the croupier`);
    return {};
  }

  doHandOver(me, action) {
    const p = this.player(action.playerId);
    if (!p) throw new GameError('That player has left.');
    if (p.id === me.id) return {};
    if (p.managed || p.bot) throw new GameError(`${p.name} has no phone to run the table from.`);
    this.s.croupierId = p.id;
    this.log(`${me.name} handed the table to ${p.name}`);
    return {};
  }

  doStepDown(me) {
    if (this.s.croupierId !== me.id) throw new GameError('You are not the croupier.');
    this.s.croupierId = null;
    this.armAutoSpin();
    this.log(`${me.name} stepped down: the auto dealer is running the table`);
    return {};
  }

  // Croupier actions ------------------------------------------------------

  doSpin() {
    const r = this.s.round;
    if (r.phase === 'spinning') throw new GameError('The ball is already spinning.');
    if (r.phase !== 'betting') throw new GameError('Start the next round first.');
    this.startSpin();
    return {};
  }

  doNextRound() {
    if (this.s.round.phase !== 'result') throw new GameError('The round is still running.');
    this.newRound();
    return {};
  }

  doApprove(me, action) {
    const q = this.s.requests.find((x) => x.id === action.id);
    if (!q) throw new GameError('That request is already done.');
    const p = this.player(q.playerId);
    if (!p) {
      this.s.requests = this.s.requests.filter((x) => x !== q);
      return { gone: true };
    }
    if (q.type === 'buy') {
      this.s.requests = this.s.requests.filter((x) => x !== q);
      this.credit(p, q.amount, me);
      return {};
    }
    const summary = this.cashOut(p, me);
    return { summary };
  }

  doDecline(me, action) {
    const q = this.s.requests.find((x) => x.id === action.id);
    if (!q) throw new GameError('That request is already done.');
    this.s.requests = this.s.requests.filter((x) => x !== q);
    const p = this.player(q.playerId);
    if (p) this.log(`${me.name} declined ${p.name}’s ${q.type === 'buy' ? 'buy-in' : 'cash-out'}`);
    return {};
  }

  doSell(me, action) {
    const p = this.player(action.playerId);
    if (!p) throw new GameError('That player has left.');
    const amount = intIn(action.amount, 1, 100000, 'Chips');
    this.s.requests = this.s.requests.filter((q) => !(q.playerId === p.id && q.type === 'buy'));
    this.credit(p, amount, me);
    return { chips: p.chips };
  }

  doAdjust(me, action) {
    const p = this.player(action.playerId);
    if (!p) throw new GameError('That player has left.');
    const delta = intIn(action.delta, -MAX_CHIPS, MAX_CHIPS, 'Adjustment');
    if (!delta) throw new GameError('Enter how many chips to add or take.');
    if (p.chips + delta < 0) throw new GameError(`${p.name} only has ${p.chips} chips.`);
    p.chips += delta;
    p.adjusted += delta;
    this.log(`${me.name} ${delta > 0 ? 'gave' : 'took'} ${Math.abs(delta)} chips ${delta > 0 ? 'to' : 'from'} ${p.name} (correction)`);
    return { chips: p.chips };
  }

  doAddPlayer(me, action) {
    const clean = cleanText(action.name, 16);
    if (!clean) throw new GameError('Type a name first.');
    if (this.s.players.some((p) => sameName(p.name, clean))) throw new GameError('Someone already has that name.');
    if (this.s.players.length >= MAX_PLAYERS) throw new GameError('The table is full.');
    const chips = action.chips ? intIn(action.chips, 0, 100000, 'Chips') : 0;
    const p = this.createPlayer(clean, action.color, { managed: true });
    if (chips) this.credit(p, chips, me);
    return { playerId: p.id };
  }

  doRemovePlayer(me, action) {
    const p = this.player(action.playerId);
    if (!p) throw new GameError('That player has already left.');
    return { summary: this.cashOut(p, me) };
  }

  doRefundAll(me) {
    if (!this.betsOpen()) throw new GameError('Bets are closed.');
    if (!this.tableBetTotal()) throw new GameError('There are no bets on the table.');
    for (const pid of Object.keys(this.s.round.bets)) this.refundBets(pid);
    this.disarmIfEmpty();
    this.log(`${me.name} returned all bets`);
    return {};
  }

  doSettings(me, action) {
    const incoming = action.settings || {};
    const next = { ...this.s.settings };
    for (const [key, value] of Object.entries(incoming)) {
      const rule = SETTING_RULES[key];
      if (!rule) continue;
      next[key] = rule(value);
    }
    if (next.wheel !== this.s.settings.wheel) {
      if (this.s.round.phase !== 'betting' || this.tableBetTotal() > 0) {
        throw new GameError('Change the wheel between rounds, with no bets on the table.');
      }
      this.log(`${me.name} switched to the ${WHEELS[next.wheel].name} wheel`);
    }
    this.s.settings = next;
    return {};
  }

  doSetPin(me, action) {
    const pin = String(action.pin ?? '').trim();
    if (pin && !/^\d{4,6}$/.test(pin)) throw new GameError('The PIN must be 4 to 6 digits.');
    this.s.pin = pin || null;
    this.log(pin ? `${me.name} set a croupier PIN` : `${me.name} removed the croupier PIN`);
    return {};
  }

  doResetNight(me) {
    // Nobody seated gets a cash-out summary tonight, so tell anyone who bet on
    // a rigged spin before their seat goes.
    for (const p of this.s.players) {
      if (p.riggedSpins) this.emit('popup', { to: p.id, style: 'note', from: null, text: `Confession: ${riggedNote(p.riggedSpins, p.riggedNet)}` });
    }
    this.emit('reset', JSON.parse(JSON.stringify(this.s)));
    this.s = freshState(this.s.settings, this.s.pin, this.s.secret);
    this.s.createdAt = this.now();
    this.online.clear();
    this.log(`${me.name} started a new night`);
    this.emit('round', this.s.round.id);
    return {};
  }

  setPin(pin) {
    this.s.pin = pin || null;
  }

  setSecret(password) {
    this.s.secret = password || null;
  }

  // ------------------------------------------------------- the secret panel
  //
  // Whoever knows the password (Joe, by default) can rig the next spin, send
  // pop-ups to phones and the TV, and slip chips to people. Rigged spins look
  // normal while they happen, but anyone who bet on one is told what it did to
  // them when they cash out (or when a new night starts), so nobody settles up
  // for real money without knowing.

  riggedCount() {
    return this.s.history.filter((h) => h.rigged).length;
  }

  /** The pocket the rig picks, or null if there is no rig or it cannot apply yet. */
  riggedResult(order) {
    const rig = this.s.rig;
    if (!rig) return null;
    if (rig.mode === 'number') return order.includes(rig.number) ? rig.number : null;
    const spots = this.spots();
    const returned = (pid, n) => Object.entries(this.s.round.bets[pid] || {})
      .reduce((acc, [key, amount]) => acc + (spots.byKey.has(key) ? winnings(spots.byKey.get(key), amount, n) : 0), 0);
    const pick = (score, best) => {
      const scores = order.map((n) => [n, score(n)]);
      const target = best(scores.map(([, v]) => v));
      const pool = scores.filter(([, v]) => v === target).map(([n]) => n);
      return pool[this.random(pool.length)];
    };
    if (rig.mode === 'house') {
      const pids = Object.keys(this.s.round.bets).filter((pid) => this.playerBetTotal(pid) > 0);
      if (!pids.length) return null;
      return pick((n) => pids.reduce((acc, pid) => acc + returned(pid, n), 0), (v) => Math.min(...v));
    }
    const staked = this.playerBetTotal(rig.playerId);
    if (!staked) return null;
    if (rig.mode === 'win') {
      const winning = order.filter((n) => returned(rig.playerId, n) > staked);
      if (winning.length) return winning[this.random(winning.length)];
      return pick((n) => returned(rig.playerId, n), (v) => Math.max(...v));
    }
    return pick((n) => returned(rig.playerId, n), (v) => Math.min(...v));
  }

  describeRig() {
    const rig = this.s.rig;
    if (!rig) return null;
    const p = rig.playerId ? this.player(rig.playerId) : null;
    return { ...rig, name: p ? p.name : null, label: rig.mode === 'number' ? labelOf(rig.number) : null };
  }

  doSecret(me, action) {
    if (!this.s.secret) throw new GameError('The secret panel is switched off.');
    this.checkCode(this.secretFails, me, String(action.password ?? '').trim(), this.s.secret, 'Wrong password.', 'Too many wrong passwords. Try again in 30 seconds.');
    const from = this.s.settings.croupierName || 'The croupier';
    switch (String(action.op || 'status')) {
      case 'status':
        break;
      case 'rig': {
        const mode = String(action.mode || '');
        if (mode === 'off') {
          this.s.rig = null;
        } else if (mode === 'number') {
          const order = WHEELS[this.s.settings.wheel].order;
          const raw = String(action.number ?? '').trim();
          const number = raw === '00' ? 37 : toInt(raw);
          if (raw === '' || !order.includes(number)) throw new GameError('Pick a number on this wheel.');
          this.s.rig = { mode, number };
        } else if (mode === 'win' || mode === 'lose') {
          const p = this.player(action.playerId);
          if (!p) throw new GameError('Pick a player at the table.');
          this.s.rig = { mode, playerId: p.id };
        } else if (mode === 'house') {
          this.s.rig = { mode };
        } else {
          throw new GameError('Unknown rig.');
        }
        break;
      }
      case 'popup': {
        const text = cleanText(action.text, POPUP_MAX);
        if (!text) throw new GameError('Type a message first.');
        const to = String(action.to || 'all');
        if (to !== 'all' && to !== 'tv' && !this.player(to)) throw new GameError('That player has left.');
        const style = POPUP_STYLES.has(action.style) ? action.style : 'note';
        this.emit('popup', { to, text, style, from: action.anon ? null : from });
        break;
      }
      case 'gift': {
        const p = this.player(action.playerId);
        if (!p) throw new GameError('Pick a player at the table.');
        const amount = intIn(action.amount, 1, 100000, 'Chips');
        p.chips += amount;
        p.adjusted += amount;
        this.log(`${p.name} got ${amount} bonus chips`);
        const text = cleanText(action.text, POPUP_MAX) || `${from} slipped you ${amount} chips.`;
        this.emit('popup', { to: p.id, text, style: 'party', from: action.anon ? null : from });
        break;
      }
      case 'password': {
        const next = String(action.next ?? '').trim();
        if (next.length < 4 || next.length > 32) throw new GameError('Use 4 to 32 characters.');
        this.s.secret = next;
        break;
      }
      default:
        throw new GameError('Unknown secret action.');
    }
    return { rig: this.describeRig(), riggedSpins: this.riggedCount() };
  }

  // ------------------------------------------------------------ the clock

  startSpin() {
    const r = this.s.round;
    const t = this.now();
    r.phase = 'spinning';
    r.autoSpinAt = null;
    r.spinStartAt = t;
    r.betsCloseAt = t + this.s.settings.lastBetsSeconds * 1000;
    r.seed = this.random(1_000_000);
  }

  closeBets() {
    const r = this.s.round;
    const order = WHEELS[this.s.settings.wheel].order;
    const rigged = this.riggedResult(order);
    if (rigged != null) {
      r.result = rigged;
      r.rigged = true;
      this.s.rig = null;
    } else {
      r.result = order[this.random(order.length)];
    }
    r.pathStartAt = Math.max(r.betsCloseAt, this.now()) + this.timing.pathDelayMs;
    r.landAt = r.pathStartAt + this.timing.pathMs;
    r.moves = {};
  }

  settle() {
    const r = this.s.round;
    const t = this.now();
    const spots = this.spots();
    const n = r.result;
    const payouts = {};
    for (const [pid, bets] of Object.entries(r.bets)) {
      let staked = 0;
      let won = 0;
      for (const [key, amount] of Object.entries(bets)) {
        staked += amount;
        const spot = spots.byKey.get(key);
        if (spot) won += winnings(spot, amount, n);
      }
      if (!staked) continue;
      const p = this.player(pid);
      if (p) {
        p.chips += won;
        this.record(p, 'roulette', staked, won);
        if (r.rigged) {
          p.riggedSpins = (p.riggedSpins || 0) + 1;
          p.riggedNet = (p.riggedNet || 0) + won - staked;
        }
      }
      payouts[pid] = { staked, won, net: won - staked };
      this.s.lastBets[pid] = { ...bets };
    }
    r.payouts = payouts;
    r.phase = 'result';
    r.settledAt = t;
    r.nextRoundAt = t + this.s.settings.resultSeconds * 1000;
    this.s.history.push(r.rigged ? { n, round: r.id, at: t, rigged: true } : { n, round: r.id, at: t });
    if (this.s.history.length > 500) this.s.history.splice(0, this.s.history.length - 500);
    const winners = Object.entries(payouts)
      .filter(([, x]) => x.net > 0)
      .sort((a, b) => b[1].net - a[1].net)
      .map(([pid, x]) => `${this.player(pid)?.name ?? 'someone'} +${x.net}`);
    const head = `${labelOf(n)} ${colorOf(n)}`;
    this.log(winners.length ? `${head}: ${winners.slice(0, 4).join(', ')}${winners.length > 4 ? ' and more' : ''}` : `${head}: the house wins`);
  }

  newRound() {
    this.s.round = freshRound(this.s.round.id + 1);
    this.emit('round', this.s.round.id);
  }

  processRequests() {
    if (!this.s.requests.length || !this.autoApproval()) return false;
    let changed = false;
    for (const q of [...this.s.requests]) {
      const p = this.player(q.playerId);
      if (!p) {
        this.s.requests = this.s.requests.filter((x) => x !== q);
        changed = true;
      } else if (q.type === 'buy') {
        this.s.requests = this.s.requests.filter((x) => x !== q);
        this.credit(p, q.amount);
        changed = true;
      } else if (q.type === 'cashout') {
        try {
          this.cashOut(p);
          changed = true;
        } catch (err) {
          if (!(err instanceof GameError)) throw err;
        }
      }
    }
    return changed;
  }

  /** Advance the round if a deadline has passed. Returns true if anything changed. */
  tick() {
    let changed = this.processRequests();
    for (let guard = 0; guard < 8; guard++) {
      const r = this.s.round;
      const t = this.now();
      if (r.phase === 'betting' && r.autoSpinAt != null && !this.s.croupierId && t >= r.autoSpinAt) {
        this.startSpin();
      } else if (r.phase === 'spinning' && r.result == null && t >= r.betsCloseAt) {
        this.closeBets();
      } else if (r.phase === 'spinning' && r.result != null && t >= r.landAt) {
        this.settle();
        this.processRequests();
      } else if (r.phase === 'result' && t >= r.nextRoundAt) {
        this.newRound();
      } else {
        break;
      }
      changed = true;
    }
    if (changed) this.changed();
    return changed;
  }

  /** When tick() next has something to do, or null if it waits on a person. */
  nextDeadline() {
    const r = this.s.round;
    if (r.phase === 'betting') return !this.s.croupierId && r.autoSpinAt != null ? r.autoSpinAt : null;
    if (r.phase === 'spinning') return r.result == null ? r.betsCloseAt : r.landAt;
    if (r.phase === 'result') return r.nextRoundAt;
    return null;
  }

  // ------------------------------------------------------------- snapshot

  bank() {
    const s = this.s;
    const everyone = [...s.players, ...s.departed];
    const boughtIn = sum(everyone.map((p) => p.boughtIn));
    const cashedOut = sum(everyone.map((p) => p.cashedOut));
    const adjusted = sum(everyone.map((p) => p.adjusted || 0));
    const inStacks = sum(s.players.map((p) => p.chips));
    const onTable = (s.round.phase === 'result' ? 0 : this.tableBetTotal()) + this.blackjack.total();
    return { boughtIn, cashedOut, adjusted, inStacks, onTable, houseNet: boughtIn - cashedOut - inStacks - onTable };
  }

  /**
   * Everyone's winnings tonight, best first: what they won minus what they lost,
   * game by game. Chips bought, given or corrected do not count, and bets count
   * once they are settled. People who cashed out stay on the list.
   */
  leaderboard() {
    const rows = new Map();
    // Seated players come last so their current name and colour are the ones shown.
    for (const p of [...this.s.departed, ...this.s.players]) {
      const row = rows.get(p.profile) || { id: p.profile, plays: 0, total: 0, ...Object.fromEntries(GAMES.map((g) => [g, 0])) };
      row.name = p.name;
      row.color = p.color;
      row.here = 'chips' in p;
      for (const g of GAMES) {
        row[g] += p.games[g].net;
        row.plays += p.games[g].plays;
      }
      row.total += winningsOf(p);
      rows.set(p.profile, row);
    }
    const played = (row) => row.plays > 0 || row.total !== 0;
    const list = [...rows.values()]
      .filter((row) => row.here || played(row))
      .sort((a, b) => played(b) - played(a) || b.total - a.total || a.name.localeCompare(b.name));
    // Level scores share a place; nobody is placed before their first bet settles.
    list.forEach((row, i) => {
      const above = list[i - 1];
      if (!played(row)) row.rank = null;
      else row.rank = above && above.total === row.total ? above.rank : i + 1;
    });
    return list;
  }

  publicState() {
    const s = this.s;
    const r = s.round;
    const live = r.phase !== 'result';
    const undo = {};
    for (const [pid, moves] of Object.entries(r.moves)) undo[pid] = moves.length;
    const repeat = {};
    for (const [pid, bets] of Object.entries(s.lastBets)) repeat[pid] = sum(Object.values(bets));
    return {
      now: this.now(),
      createdAt: s.createdAt,
      settings: s.settings,
      timing: this.timing,
      pinSet: Boolean(s.pin),
      croupierId: s.croupierId,
      colors: PLAYER_COLORS,
      players: s.players.map((p) => ({
        id: p.id,
        profile: p.profile,
        name: p.name,
        color: p.color,
        chips: p.chips,
        boughtIn: p.boughtIn,
        cashedOut: p.cashedOut,
        adjusted: p.adjusted,
        managed: Boolean(p.managed),
        bot: Boolean(p.bot),
        online: this.online.has(p.id),
        // Chips out on any table; blackjackBet is the part on a blackjack hand.
        bet: (live ? this.playerBetTotal(p.id) : 0) + this.blackjack.staked(p.id),
        blackjackBet: this.blackjack.staked(p.id),
        slotPlays: p.games.slots.plays,
        joinedAt: p.joinedAt,
      })),
      departed: s.departed.slice(-60),
      leaderboard: this.leaderboard(),
      blackjack: this.blackjack.publicState(),
      round: {
        id: r.id,
        phase: r.phase,
        bets: r.bets,
        autoSpinAt: r.autoSpinAt,
        spinStartAt: r.spinStartAt,
        betsCloseAt: r.betsCloseAt,
        pathStartAt: r.pathStartAt,
        landAt: r.landAt,
        result: r.result,
        seed: r.seed,
        payouts: r.payouts,
        nextRoundAt: r.nextRoundAt,
        undo,
      },
      repeat,
      history: s.history.slice(-120).map((h) => h.n),
      requests: s.requests,
      log: s.log.slice(-30),
      bank: this.bank(),
    };
  }
}

const ACTIONS = {
  bet: { method: 'doBet' },
  undo: { method: 'doUndo' },
  clear: { method: 'doClear' },
  repeat: { method: 'doRepeat' },
  double: { method: 'doDouble' },
  buy: { method: 'doBuy' },
  cashout: { method: 'doCashout' },
  cancelRequest: { method: 'doCancelRequest' },
  color: { method: 'doColor' },
  rename: { method: 'doRename' },
  becomeCroupier: { method: 'doBecomeCroupier' },
  stepDown: { method: 'doStepDown' },
  handOver: { method: 'doHandOver', croupier: true },
  spin: { method: 'doSpin', croupier: true },
  nextRound: { method: 'doNextRound', croupier: true },
  approve: { method: 'doApprove', banker: true },
  decline: { method: 'doDecline', banker: true },
  sell: { method: 'doSell', banker: true },
  adjust: { method: 'doAdjust', banker: true },
  addPlayer: { method: 'doAddPlayer', banker: true },
  removePlayer: { method: 'doRemovePlayer', banker: true },
  refundAll: { method: 'doRefundAll', croupier: true },
  settings: { method: 'doSettings', croupier: true },
  setPin: { method: 'doSetPin', croupier: true },
  resetNight: { method: 'doResetNight', croupier: true },
  secret: { method: 'doSecret' },

  bjBet: { game: 'blackjack', method: 'bet' },
  bjClear: { game: 'blackjack', method: 'clear' },
  bjRepeat: { game: 'blackjack', method: 'repeat' },
  bjDouble: { game: 'blackjack', method: 'double' },
  bjSplit: { game: 'blackjack', method: 'split' },
  bjTakeSeat: { game: 'blackjack', method: 'takeSeat' },
  bjLeaveSeat: { game: 'blackjack', method: 'leaveSeat', dealer: true },
  bjDeal: { game: 'blackjack', method: 'deal', dealer: true },
  bjUndeal: { game: 'blackjack', method: 'undeal', dealer: true },
  bjTakeBack: { game: 'blackjack', method: 'takeBack', dealer: true },
  bjOutcome: { game: 'blackjack', method: 'outcome', dealer: true },
  bjRest: { game: 'blackjack', method: 'rest', dealer: true },
  bjSettle: { game: 'blackjack', method: 'settle', dealer: true },
  bjReopen: { game: 'blackjack', method: 'reopen', dealer: true },
  bjRefundAll: { game: 'blackjack', method: 'refundAll', dealer: true },

  slotSpin: { game: 'slots', method: 'spin', lazy: true },
};
