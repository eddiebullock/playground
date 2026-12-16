// The phone app: sit down, buy chips, play roulette, blackjack or the slots
// with them, cash out, and, for whoever switches croupier mode on, the croupier
// console. Blackjack and the slots have their own files.

import { connect, post, serverNow } from './client.js';
import { Board } from './board.js';
import { $, $$, esc, fmt, signed, money, chipClass, compact, clockText, setText } from './ui.js';
import { blackjackUi } from './blackjack.js';
import { slotsUi } from './slots.js';
import { CHIP_VALUES, WHEELS, colorOf, labelOf, riggedNote } from '/shared/rules.js';

// Remembered between visits when the browser allows it; for this visit only otherwise.
const saved = {
  get(key) {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(key, value);
    } catch {
      // Storage is off: the phone forgets on reload, nothing else changes.
    }
  },
  remove(key) {
    try {
      localStorage.removeItem(key);
    } catch {
      // As above.
    }
  },
};

// The secret panel password is kept for this browser tab only.
const tabSaved = {
  get(key) {
    try {
      return sessionStorage.getItem(key);
    } catch {
      return null;
    }
  },
  set(key, value) {
    try {
      sessionStorage.setItem(key, value);
    } catch {
      // As above.
    }
  },
  remove(key) {
    try {
      sessionStorage.removeItem(key);
    } catch {
      // As above.
    }
  },
};

const TOKEN_KEY = 'party-roulette.token';
const SECRET_KEY = 'party-roulette.secret';
const CHIP_KEY = 'party-roulette.chip';
const NAME_KEY = 'party-roulette.name';

// Each game has its own address, so each can have its own QR code. They are all
// this one page, and a phone that has joined is known at every one of them.
const GAMES = {
  roulette: { path: '/play', name: 'Roulette', duty: 'Croupier' },
  blackjack: { path: '/blackjack', name: 'Blackjack', duty: 'Dealer' },
  slots: { path: '/slots', name: 'Slots' },
};

const app = {
  game: Object.keys(GAMES).find((g) => GAMES[g].path === location.pathname) || 'roulette',
  token: saved.get(TOKEN_KEY) || null,
  conn: null,
  state: null,
  you: null,
  me: null,
  tab: 'table',
  chip: Number(saved.get(CHIP_KEY)) || 5,
  actingFor: null,
  joinColor: null,
  shown: { phase: null, round: null },
  popped: null,
  seenRequests: null,
  sheet: null,
  sheetHtml: null,
  secret: tabSaved.get(SECRET_KEY) || null,
  secretStatus: null,
  secretKey: null,
};

const board = new Board($('#pBoard'), { vertical: true, onPick: pickSpot });
const safeColor = (c) => (/^#[0-9a-f]{6}$/i.test(c) ? c : '#cccccc');

// Ignore repeat taps on a button while its first tap is still on the way, so
// a double tap on slow Wi-Fi cannot buy chips twice or double a bet twice.
const busy = new Set();
async function once(key, fn) {
  if (busy.has(key)) return undefined;
  busy.add(key);
  try {
    return await fn();
  } finally {
    busy.delete(key);
  }
}
const sum = (values) => values.reduce((a, b) => a + b, 0);

// ------------------------------------------------------------ connection

function start() {
  if (app.conn) app.conn.close();
  app.conn = connect(app.token, {
    onMessage,
    onPopup: showPop,
    onStatus(ok) {
      $('#offline').hidden = ok;
    },
  });
}

function setToken(token) {
  app.token = token;
  saved.set(TOKEN_KEY, token);
}

function forgetToken() {
  app.token = null;
  app.me = null;
  app.you = null;
  app.actingFor = null;
  app.tab = 'table';
  saved.remove(TOKEN_KEY);
}

function onMessage(msg) {
  const first = !app.me;
  app.state = msg.state;
  app.you = msg.you;
  if (app.token && !msg.you) {
    if (msg.left) {
      showLeft(msg.left);
      return;
    }
    // The night was reset, so this seat no longer exists.
    forgetToken();
    closeSheet();
  }
  if (!app.token) {
    renderJoin();
    return;
  }
  app.me = app.state.players.find((p) => p.id === app.you) || null;
  if (!app.me) return;
  if (!onDuty()) {
    app.tab = 'table';
    app.actingFor = null;
  } else if (first && app.game === 'blackjack') {
    app.tab = 'croupier'; // the dealer does not bet, so start at the dealer's controls
  }
  if (app.actingFor && !player(app.actingFor)) app.actingFor = null;
  showScreen('play');
  render();
  if (app.sheet && app.sheet.name === 'secret') {
    // A spin can use up the rig, so look again when the round moves on.
    const key = `${app.state.round.id}:${app.state.round.phase}`;
    if (key !== app.secretKey) {
      app.secretKey = key;
      secretAct('status');
    }
  }
}

async function act(type, params = {}, { quiet = false } = {}) {
  try {
    return await post('/api/action', { ...params, token: app.token, type });
  } catch (err) {
    if (err.data && err.data.code === 'not-joined') {
      // Cashed out by the croupier, or a new night: the live feed says which.
      closeSheet();
      start();
      return null;
    }
    if (!quiet) toast(err.message, 'bad');
    return null;
  }
}

// --------------------------------------------------------------- helpers

function showScreen(id) {
  for (const s of ['loading', 'join', 'left', 'play']) $(`#${s}`).hidden = s !== id;
  // A result card left over from the last spin only belongs on the table.
  if (id !== 'play') $('#resultPop').hidden = true;
}

function player(id) {
  return app.state.players.find((p) => p.id === id) || null;
}

function croupier() {
  return player(app.state.croupierId);
}

function isCroupier() {
  return Boolean(app.me && app.state.croupierId === app.me.id);
}

/** Running the game on screen: the croupier at roulette, the dealer at blackjack. */
function onDuty() {
  return app.game === 'roulette' ? isCroupier() : app.game === 'blackjack' && blackjack.isDealer();
}

/** The croupier and the blackjack dealer can both sell chips and cash people out. */
function isBanker() {
  return isCroupier() || blackjack.isDealer();
}

/** Who to pay or ask: whoever is running this table, or else the croupier's usual name. */
function dealer() {
  const here = app.game === 'blackjack' ? blackjack.dealer() : null;
  return (here || croupier())?.name || app.state.settings.croupierName || 'the croupier';
}

/** Whether my buy-ins and cash-outs wait for someone's OK. */
function needsApproval() {
  return Boolean(croupier()) && app.state.settings.croupierApproves && !isBanker();
}

const cap = (text) => text.charAt(0).toUpperCase() + text.slice(1);

function displayPhase(now) {
  const r = app.state.round;
  if (r.phase === 'betting') return 'open';
  if (r.phase === 'spinning') {
    if (r.result != null && r.landAt && now >= r.landAt) return 'landed';
    return now < r.betsCloseAt ? 'last' : 'closed';
  }
  return 'landed';
}

function betsOpen(now) {
  const r = app.state.round;
  return r.phase === 'betting' || (r.phase === 'spinning' && r.result == null && now < r.betsCloseAt);
}

function target() {
  return (app.actingFor && player(app.actingFor)) || app.me;
}

function betTotal(pid) {
  return sum(Object.values(app.state.round.bets[pid] || {}));
}

const ordinal = (n) => `${n}${n % 100 >= 11 && n % 100 <= 13 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] || 'th'}`;

function winningsNote() {
  const list = app.state.leaderboard;
  const mine = list.find((r) => r.id === app.me.profile);
  return mine.rank ? `${signed(mine.total)} chips tonight, ${ordinal(mine.rank)} of ${list.length}` : 'Nothing won or lost yet';
}

function moneyNote(chips) {
  const m = money(chips, app.state.settings);
  return m ? ` (${m})` : '';
}

/** The chip value a tap will bet: the chosen chip, or the biggest one still affordable. */
function effectiveChip(t) {
  if (app.chip <= t.chips) return app.chip;
  const affordable = CHIP_VALUES.filter((v) => v <= t.chips);
  return affordable.length ? affordable[affordable.length - 1] : 0;
}

function setHtml(el, html) {
  if (el.dataset.html !== html) {
    el.dataset.html = html;
    el.innerHTML = html;
  }
}

let toastTimer = null;
function toast(text, tone = '') {
  const t = $('#toast');
  t.textContent = text;
  // With a sheet open, show it at the top so it never covers the sheet.
  t.className = `toast ${tone}${app.sheet ? ' top' : ''}`;
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    t.hidden = true;
  }, 2800);
}

function buzz(pattern) {
  if (navigator.vibrate) navigator.vibrate(pattern);
}

// ------------------------------------------------------------------ join

function renderJoin() {
  showScreen('join');
  const s = app.state;
  setText($('#joinEyebrow'), app.game === 'roulette' ? 'Welcome to' : s.settings.tableName);
  setText($('#joinTitle'), app.game === 'roulette' ? s.settings.tableName : GAMES[app.game].name);
  setText($('#joinLede'), app.game === 'roulette' ? 'Your colour marks your chips on the TV.' : 'Your chips work on every game.');
  setText($('#joinGame'), app.game === 'slots' ? 'the slots' : app.game);
  const used = new Set(s.players.map((p) => p.color));
  if (!app.joinColor) app.joinColor = (s.colors.find((c) => !used.has(c.hex)) || s.colors[0]).hex;
  setHtml($('#joinColors'), s.colors.map((c) => `<button type="button" class="swatch${c.hex === app.joinColor ? ' on' : ''}${used.has(c.hex) ? ' taken' : ''}"
    style="--pc:${safeColor(c.hex)}" data-color="${c.hex}" aria-label="${esc(c.name)}"></button>`).join(''));
  const n = s.players.length;
  const who = {
    roulette: croupier() ? `croupier: ${croupier().name}` : 'auto dealer',
    blackjack: blackjack.dealer() ? `dealer: ${blackjack.dealer().name}` : 'no dealer yet',
  }[app.game];
  setText($('#joinHint'), [n ? `${n} playing now` : 'Nobody playing yet', who].filter(Boolean).join(' · '));
}

$('#joinColors').addEventListener('click', (e) => {
  const b = e.target.closest('[data-color]');
  if (!b) return;
  app.joinColor = b.dataset.color;
  renderJoin();
});

$('#joinName').value = saved.get(NAME_KEY) || '';

$('#joinForm').addEventListener('submit', (e) => {
  e.preventDefault();
  once('join', () => join(false));
});

async function join(rejoin) {
  const name = $('#joinName').value.trim();
  const err = $('#joinError');
  err.hidden = true;
  if (!name) {
    err.textContent = 'Type your name first.';
    err.hidden = false;
    return;
  }
  try {
    const res = await post('/api/join', { name, color: app.joinColor, rejoin });
    if (res.needsConfirm) {
      openSheet('rejoin', res.existing);
      return;
    }
    saved.set(NAME_KEY, name);
    setToken(res.token);
    closeSheet();
    app.tab = 'table';
    app.shown = { phase: null, round: null };
    start();
  } catch (e) {
    closeSheet();
    err.textContent = e.message;
    err.hidden = false;
  }
}

function showLeft(rec) {
  showScreen('left');
  closeSheet();
  const net = rec.cashedOut - rec.boughtIn;
  setHtml($('#leftCard'), `<h2>Thanks for playing, ${esc(rec.name)}</h2>
    <p class="muted">You cashed out ${fmt(rec.cashedOut)} chips${moneyNote(rec.cashedOut)}.</p>
    <dl class="kv">
      <dt>Bought in</dt><dd>${fmt(rec.boughtIn)}</dd>
      <dt>Cashed out</dt><dd>${fmt(rec.cashedOut)}</dd>
      <dt>Your night</dt><dd class="${net >= 0 ? 'pos' : 'neg'}">${signed(net)}${moneyNote(net)}</dd>
    </dl>
    ${rec.riggedSpins ? `<p class="reveal">Confession: ${esc(riggedNote(rec.riggedSpins, rec.riggedNet || 0))}</p>` : ''}`);
}

$('#againBtn').addEventListener('click', () => {
  forgetToken();
  app.joinColor = null;
  start();
});

// ------------------------------------------------------------- play view

function render() {
  const s = app.state;
  const me = app.me;
  $('#meDot').style.setProperty('--pc', safeColor(me.color));
  setText($('#meName'), me.name);
  const chips = slots.shownChips();
  setText($('#meChips'), fmt(chips));
  setText($('#meChipsSub'), s.settings.chipValue ? `chips · ${money(chips, s.settings)}` : 'chips');
  for (const b of $$('#games button')) b.classList.toggle('on', b.dataset.game === app.game);
  $('#tabs').hidden = !onDuty();
  setText($('#dutyTab'), GAMES[app.game].duty || '');
  for (const b of $$('#tabs button')) b.classList.toggle('on', b.dataset.tab === app.tab);
  const badge = $('#reqBadge');
  badge.hidden = !(isBanker() && s.requests.length);
  setText(badge, String(s.requests.length));
  const pane = app.game === 'slots' ? 'slotsPane'
    : app.game === 'blackjack' ? (app.tab === 'table' ? 'bjPane' : 'dealerPane')
      : (app.tab === 'table' ? 'tablePane' : 'croupierPane');
  for (const id of ['tablePane', 'croupierPane', 'bjPane', 'dealerPane', 'slotsPane']) $(`#${id}`).hidden = id !== pane;
  renderBanner();
  renderGame();
  blackjack.announce();
  notifyRequests(isBanker());
  refreshSheet();
  tickUi();
}

function renderGame() {
  if (app.game === 'slots') slots.render();
  else if (app.game === 'blackjack') blackjack.render();
  else if (app.tab === 'table') renderTable();
  else renderCroupier();
}

function switchGame(game) {
  app.game = game;
  app.actingFor = null;
  app.tab = onDuty() ? 'croupier' : 'table';
  $('#resultPop').hidden = true;
  // Keep the address in step, so a reload or a shared link opens the same game.
  history.replaceState(null, '', GAMES[game].path);
  render();
}

$('#games').addEventListener('click', (e) => {
  const b = e.target.closest('[data-game]');
  if (b && b.dataset.game !== app.game) switchGame(b.dataset.game);
});

function renderBanner() {
  const s = app.state;
  const me = app.me;
  let html = '';
  let cls = '';
  const t = target();
  if (app.actingFor && t !== me) {
    cls = 'for';
    html = `<p>Betting for <b>${esc(t.name)}</b>: ${fmt(t.chips)} chips</p><button class="btn small" type="button" data-banner="done">Done</button>`;
  } else {
    const mine = s.requests.find((q) => q.playerId === me.id);
    if (mine) {
      html = `<p>${mine.type === 'buy' ? `Waiting for ${esc(dealer())} to give you <b>${fmt(mine.amount)}</b> chips` : `Waiting for ${esc(dealer())} to cash you out`}</p>
        <button class="btn small" type="button" data-banner="cancel" data-id="${esc(mine.id)}">Cancel</button>`;
    } else if (isBanker() && s.requests.length && app.tab === 'table') {
      html = `<p>${s.requests.length} ${s.requests.length === 1 ? 'request is' : 'requests are'} waiting for you</p>
        <button class="btn small gold" type="button" data-banner="requests">Open</button>`;
    } else if (!slots.shownChips() && !me.bet && app.tab === 'table' && !blackjack.isDealer()) {
      html = '<p>You have no chips yet.</p><button class="btn small gold" type="button" data-banner="buy">Buy chips</button>';
    }
  }
  const banner = $('#banner');
  banner.className = `banner ${cls}`;
  banner.hidden = !html;
  setHtml(banner, html);
}

$('#banner').addEventListener('click', async (e) => {
  const b = e.target.closest('[data-banner]');
  if (!b) return;
  const what = b.dataset.banner;
  if (what === 'done') {
    app.actingFor = null;
    app.tab = 'croupier';
    render();
  } else if (what === 'cancel') {
    if (await act('cancelRequest', { id: b.dataset.id })) toast('Request cancelled');
  } else if (what === 'requests') {
    if (!onDuty()) switchGame(isCroupier() ? 'roulette' : 'blackjack');
    app.tab = 'croupier';
    render();
  } else if (what === 'buy') {
    openSheet('buy');
  }
});

function renderTable() {
  const s = app.state;
  const t = target();
  board.setWheel(s.settings.wheel);
  const bets = s.round.bets[t.id] || {};
  board.setChips(new Map(Object.entries(bets).map(([key, total]) => [key, { total }])));
  const now = serverNow();
  board.markResult(displayPhase(now) === 'landed' ? s.round.result : null);
  const chip = effectiveChip(t);
  setHtml($('#tray'), CHIP_VALUES.map((v) => `<button type="button" class="chip ${chipClass(v)}${v === chip ? ' on' : ''}"
    data-chip="${v}" ${v > t.chips ? 'disabled' : ''} aria-label="${v} chip">${compact(v)}</button>`).join(''));
  const open = betsOpen(now);
  const total = betTotal(t.id);
  const buttons = {
    undo: open && Boolean(s.round.undo[t.id]),
    clear: open && total > 0,
    repeat: open && Boolean(s.repeat[t.id]),
    double: open && total > 0 && total <= t.chips,
  };
  for (const b of $$('.actions [data-act]')) b.disabled = !buttons[b.dataset.act];
}

$('#tray').addEventListener('click', (e) => {
  const b = e.target.closest('[data-chip]');
  if (!b || b.disabled) return;
  app.chip = Number(b.dataset.chip);
  saved.set(CHIP_KEY, String(app.chip));
  renderTable();
});

$('.actions').addEventListener('click', (e) => {
  const b = e.target.closest('[data-act]');
  if (!b || b.disabled) return;
  once(`act:${b.dataset.act}`, async () => {
    const res = await act(b.dataset.act, { for: app.actingFor || undefined });
    if (res) buzz(8);
  });
});

function describe(spot, amount) {
  let name;
  if (spot.kind === 'straight') name = `number ${spot.label}`;
  else if (['even', 'dozen', 'column'].includes(spot.kind)) name = spot.name;
  else name = `${spot.name.toLowerCase()} ${spot.label}`;
  return `${fmt(amount)} on ${name}, pays ${spot.payout} to 1`;
}

async function pickSpot(spot) {
  if (!app.state || !app.me) return;
  if (!betsOpen(serverNow())) {
    toast('Bets are closed. Wait for the next round.', 'bad');
    return;
  }
  const t = target();
  const amount = effectiveChip(t);
  if (!amount) {
    if (t === app.me) openSheet('buy');
    else toast(`${t.name} has no chips. Sell them some first.`, 'bad');
    return;
  }
  setText($('#betNote'), describe(spot, amount));
  buzz(8);
  await act('bet', { key: spot.key, amount, for: app.actingFor || undefined });
}

$('#tabs').addEventListener('click', (e) => {
  const b = e.target.closest('[data-tab]');
  if (!b) return;
  app.tab = b.dataset.tab;
  if (app.tab === 'croupier') app.actingFor = null;
  render();
});

$('#buyBtn').addEventListener('click', () => openSheet('buy'));
$('#rulesBtn').addEventListener('click', () => openSheet('rules'));
$('#rulesJoin').addEventListener('click', () => openSheet('rules'));
$('#menuBtn').addEventListener('click', () => openSheet('menu'));
$('#whoBtn').addEventListener('click', () => openSheet('me'));
$('#balBtn').addEventListener('click', () => openSheet('winnings'));
$('#slotRules').addEventListener('click', () => openSheet('rules'));

// ------------------------------------------------- the clock and results

function paintStrip({ tone, main, side }) {
  const strip = $('#strip');
  if (strip.dataset.tone !== tone) strip.dataset.tone = tone;
  setText($('#stripMain'), main);
  setText($('#stripSide'), side);
}

function updateStrip(phase, now) {
  const s = app.state;
  const r = s.round;
  const t = target();
  const total = betTotal(t.id);
  let tone = phase;
  let main;
  let side = total ? `${t === app.me ? 'Your bets' : `${t.name}'s bets`}: ${fmt(total)}` : '';
  if (phase === 'open') {
    if (!s.croupierId && r.autoSpinAt) main = `Spinning in ${clockText(r.autoSpinAt - now)}s`;
    else main = 'Place your bets';
    if (!side) side = s.croupierId ? `Croupier: ${croupier()?.name ?? ''}` : 'Auto dealer';
  } else if (phase === 'last') {
    main = `Last bets: ${clockText(r.betsCloseAt - now)}s`;
  } else if (phase === 'closed') {
    main = 'No more bets';
  } else {
    tone = colorOf(r.result);
    const col = colorOf(r.result);
    main = `${labelOf(r.result)} ${col.charAt(0).toUpperCase()}${col.slice(1)}`;
    const pay = r.payouts && r.payouts[t.id];
    side = pay ? `${pay.net > 0 ? 'Won' : 'Net'} ${signed(pay.net)}` : '';
  }
  paintStrip({ tone, main: cap(main), side });
}

function tickUi() {
  const s = app.state;
  if (!s || !app.me || $('#play').hidden) return;
  const now = serverNow();
  const phase = displayPhase(now);
  if (app.game === 'roulette') updateStrip(phase, now);
  else paintStrip((app.game === 'slots' ? slots : blackjack).strip());
  if (phase !== app.shown.phase || s.round.id !== app.shown.round) {
    const before = app.shown;
    app.shown = { phase, round: s.round.id };
    if (before.phase === null && phase === 'landed') app.popped = s.round.id;
    if (phase === 'open' && before.round !== s.round.id) {
      if (app.game === 'roulette') $('#resultPop').hidden = true;
      setText($('#betNote'), 'Tap a number, a line or a box to bet.');
    }
    if (app.game === 'roulette') renderGame();
  }
  maybePop(phase);
  if (app.game === 'roulette' && app.tab === 'croupier') updateCroupierClock(phase, now);
}
setInterval(tickUi, 200);

let popTimer = null;
function maybePop(phase) {
  const r = app.state.round;
  if (phase !== 'landed' || app.popped === r.id) return;
  if (!r.bets[app.me.id]) {
    app.popped = r.id;
    return;
  }
  if (r.phase !== 'result' || !r.payouts) return; // wait for the payout
  app.popped = r.id;
  const pay = r.payouts[app.me.id];
  if (!pay) return;
  const n = r.result;
  const won = pay.net > 0;
  let head;
  let line;
  if (won) {
    head = `You won ${fmt(pay.net)}`;
    line = `${fmt(pay.won)} chips back from a ${fmt(pay.staked)} chip bet`;
  } else if (pay.net === 0) {
    head = 'You broke even';
    line = `Your ${fmt(pay.staked)} chips came back`;
  } else {
    head = 'No win this time';
    line = pay.won ? `${fmt(pay.won)} back from ${fmt(pay.staked)} chips` : `${fmt(pay.staked)} chips go to the house`;
  }
  if (won) buzz([40, 60, 40, 60, 80]);
  if (app.game !== 'roulette') {
    toast(`Roulette, ${labelOf(n)} ${colorOf(n)}: ${pay.net ? signed(pay.net) : 'broke even'}`, won ? 'good' : '');
    return;
  }
  popResult({ won, badge: `<span class="num-ball ${colorOf(n)}">${labelOf(n)}</span>`, head, line });
}

/** The card over the table that says how a bet went. `badge` is markup; the rest is text. */
function popResult({ won, badge, head, line }) {
  const pop = $('#resultPop');
  pop.className = `result-pop${won ? ' won' : ''}`;
  pop.innerHTML = `${badge}<h2>${esc(head)}</h2><p>${esc(line)}</p>`;
  pop.hidden = false;
  clearTimeout(popTimer);
  popTimer = setTimeout(() => {
    pop.hidden = true;
  }, 4500);
}

$('#resultPop').addEventListener('click', () => {
  $('#resultPop').hidden = true;
});

function notifyRequests(banker) {
  const ids = new Set(app.state.requests.map((q) => q.id));
  if (app.seenRequests && banker) {
    const fresh = app.state.requests.find((q) => !app.seenRequests.has(q.id));
    if (fresh) {
      const p = player(fresh.playerId);
      const who = p ? p.name : 'Someone';
      toast(fresh.type === 'buy' ? `${who} wants ${fmt(fresh.amount)} chips` : `${who} wants to cash out`, 'good');
      buzz([50, 40, 50]);
    }
  }
  app.seenRequests = ids;
}

// ------------------------------------------------------- croupier console

function renderCroupier() {
  const s = app.state;
  const r = s.round;
  const st = s.settings;
  const phase = displayPhase(serverNow());
  const bettors = Object.keys(r.bets).length;
  let control;
  if (phase === 'open') {
    control = `<button class="btn primary huge" type="button" data-c="spin">Spin the wheel</button>
      <p class="phase" data-live="ctl">${bettors ? `${bettors} ${bettors === 1 ? 'player has' : 'players have'} ${fmt(sum(Object.keys(r.bets).map(betTotal)))} chips on the table` : 'No bets yet. You can still spin.'}</p>
      ${bettors ? '<button class="btn small" type="button" data-c="refund">Return all bets</button>' : ''}`;
  } else if (phase === 'last' || phase === 'closed') {
    control = '<button class="btn huge" type="button" disabled>Ball rolling</button><p class="phase" data-live="ctl"></p>';
  } else {
    control = `<button class="btn primary huge" type="button" data-c="next">Next round</button><p class="phase" data-live="ctl"></p>`;
  }

  const requests = requestsCard();
  const b = s.bank;
  const html = `
    <div class="c-card c-control">
      <h3>Round ${r.id}<small>${WHEELS[st.wheel].name} wheel</small></h3>
      ${control}
    </div>
    ${requests ? `<div class="c-card">${requests}</div>` : ''}
    ${s.pinSet ? '' : `<div class="c-card"><p>Set a PIN so nobody else can take over as croupier or blackjack dealer.</p>
      <button class="btn small" type="button" data-c="pin">Set a PIN</button></div>`}
    <div class="c-card">${playersCard()}</div>
    <div class="c-card">
      <h3>House</h3>
      <dl class="kv">
        <dt>Chips sold</dt><dd>${fmt(b.boughtIn)}${moneyNote(b.boughtIn)}</dd>
        <dt>Cashed out</dt><dd>${fmt(b.cashedOut)}${moneyNote(b.cashedOut)}</dd>
        <dt>With players now</dt><dd>${fmt(b.inStacks + b.onTable)}</dd>
        <dt>House result</dt><dd class="${b.houseNet >= 0 ? 'pos' : 'neg'}">${signed(b.houseNet)}${moneyNote(b.houseNet)}</dd>
      </dl>
    </div>
    <div class="c-card">
      <h3>Table</h3>
      <div class="stack" style="display:flex;flex-direction:column;gap:8px">
        <button class="btn" type="button" data-c="settings">Settings</button>
        <button class="btn" type="button" data-c="pin">Croupier PIN${s.pinSet ? ' (set)' : ''}</button>
        <button class="btn" type="button" data-c="stepdown">Step down and let the auto dealer run</button>
        <button class="btn danger" type="button" data-c="newnight">New night</button>
      </div>
    </div>`;
  setHtml($('#croupierPane'), html);
  updateCroupierClock(phase, serverNow());
}

/** Buy-ins and cash-outs waiting for an OK, or '' when there are none. */
function requestsCard() {
  const { requests } = app.state;
  if (!requests.length) return '';
  return `<h3>Waiting for you<small>${requests.length}</small></h3>${requests.map((q) => {
    const p = player(q.playerId);
    if (!p) return '';
    const text = q.type === 'buy'
      ? `<b>${esc(p.name)}</b> wants <b>${fmt(q.amount)}</b> chips${moneyNote(q.amount)}`
      : `<b>${esc(p.name)}</b> wants to cash out <b>${fmt(p.chips + p.bet)}</b> chips${moneyNote(p.chips + p.bet)}`;
    const yes = q.type === 'buy' ? 'Paid: give chips' : 'Cash out';
    return `<div class="c-request"><div>${text}</div><div class="btns">
      <button class="btn ok" type="button" data-c="approve" data-id="${esc(q.id)}">${yes}</button>
      <button class="btn" type="button" data-c="decline" data-id="${esc(q.id)}">Decline</button></div></div>`;
  }).join('')}`;
}

/** Everyone at the table, for selling chips, cashing out and fixing mistakes. */
function playersCard() {
  const players = app.state.players.map((p) => {
    const tags = [
      p.id === app.me.id ? '<span class="tag gold">You</span>' : '',
      p.bot ? '<span class="tag">Bot</span>' : '',
      p.managed && !p.bot ? '<span class="tag">No phone</span>' : '',
      !p.online && !p.managed ? '<span class="tag">Away</span>' : '',
    ].join('');
    const net = p.chips + p.bet + p.cashedOut - p.boughtIn;
    const sub = `${p.bet ? `${fmt(p.bet)} on the table · ` : ''}net ${signed(net)}`;
    return `<button class="c-row" type="button" data-c="player" data-id="${esc(p.id)}">
      <span class="dot" style="--pc:${safeColor(p.color)}"></span>
      <span class="grow"><span class="name">${esc(p.name)}${tags}</span><span class="sub">${sub}</span></span>
      <span class="amt">${fmt(p.chips)}</span></button>`;
  }).join('');
  return `<h3>Players<small>${app.state.players.length} joined</small></h3>
    ${players || '<p class="muted">Nobody yet.</p>'}
    <div class="c-grid" style="margin-top:10px">
      <button class="btn" type="button" data-c="add">Add a player without a phone</button>
      <button class="btn" type="button" data-c="bank">Bank and settle up</button>
    </div>`;
}

function updateCroupierClock(phase, now) {
  const el = $('#croupierPane [data-live="ctl"]');
  if (!el) return;
  const r = app.state.round;
  if (phase === 'last') setText(el, `Last bets for ${clockText(r.betsCloseAt - now)}s`);
  else if (phase === 'closed') setText(el, r.landAt ? `Lands in ${clockText(r.landAt - now)}s` : 'No more bets');
  else if (phase === 'landed') {
    setText(el, r.nextRoundAt && now < r.nextRoundAt
      ? `${labelOf(r.result)} ${colorOf(r.result)}. Opens by itself in ${clockText(r.nextRoundAt - now)}s`
      : `${labelOf(r.result)} ${colorOf(r.result)}`);
  }
}

for (const id of ['#croupierPane', '#dealerPane']) {
  $(id).addEventListener('click', (e) => {
    const b = e.target.closest('[data-c]');
    if (!b) return;
    once(`c:${b.dataset.c}:${b.dataset.id || ''}`, () => consoleClick(b));
  });
}

async function consoleClick(b) {
  const id = b.dataset.id;
  switch (b.dataset.c) {
    case 'spin':
      if (await act('spin')) buzz(20);
      break;
    case 'next':
      await act('nextRound');
      break;
    case 'refund':
      openSheet('confirm', {
        title: 'Return all bets?',
        text: 'Every chip on the table goes back to whoever bet it.',
        label: 'Return all bets',
        run: () => act('refundAll'),
      });
      break;
    case 'approve': {
      const q = app.state.requests.find((x) => x.id === id);
      const who = q && player(q.playerId);
      const res = await act('approve', { id });
      if (res && res.summary) openSheet('payout', { name: who ? who.name : 'them', summary: res.summary });
      break;
    }
    case 'decline':
      await act('decline', { id });
      break;
    case 'player':
      openSheet('player', id);
      break;
    case 'add':
      openSheet('add');
      break;
    case 'bank':
      openSheet('bank');
      break;
    case 'settings':
      openSheet('settings');
      break;
    case 'pin':
      openSheet('pin');
      break;
    case 'stepdown':
      if (await act('stepDown')) {
        app.tab = 'table';
        toast('The auto dealer is running the table');
        render();
      }
      break;
    case 'bjstepdown':
      if (await act('bjLeaveSeat')) toast('You stopped dealing');
      break;
    case 'newnight':
      openSheet('newnight');
      break;
    default:
      break;
  }
}

// ---------------------------------------------------------------- sheets

const CROUPIER_SHEETS = new Set(['settings', 'pin', 'newnight']);
const BANKER_SHEETS = new Set(['player', 'add', 'bank', 'bjHand']);
const LIVE_SHEETS = new Set(['menu', 'bank', 'cashout', 'help', 'winnings', 'bjHand']);

function openSheet(name, arg) {
  app.sheet = { name, arg };
  $('#toast').classList.add('top');
  const html = SHEETS[name](arg);
  const sheet = $('#sheet');
  sheet.innerHTML = html;
  app.sheetHtml = html;
  sheet.hidden = false;
  $('#sheetBack').hidden = false;
  sheet.scrollTop = 0;
  const first = sheet.querySelector('input[autofocus]');
  if (first) first.focus();
}

function closeSheet() {
  app.sheet = null;
  app.sheetHtml = null;
  $('#sheet').hidden = true;
  $('#sheetBack').hidden = true;
  $('#sheet').innerHTML = '';
}

function refreshSheet() {
  const open = app.sheet;
  if (!open) return;
  if ((CROUPIER_SHEETS.has(open.name) && !isCroupier()) || (BANKER_SHEETS.has(open.name) && !isBanker())) {
    closeSheet();
    return;
  }
  if (LIVE_SHEETS.has(open.name)) {
    const html = SHEETS[open.name](open.arg);
    const sheet = $('#sheet');
    if (app.sheetHtml !== html) {
      app.sheetHtml = html;
      const top = sheet.scrollTop;
      sheet.innerHTML = html;
      sheet.scrollTop = top;
    }
  } else if (open.name === 'player') {
    const p = player(open.arg);
    const el = $('#sheet [data-live="pstats"]');
    if (!p) closeSheet();
    else if (el) setHtml(el, playerStats(p));
  } else if (open.name === 'buy') {
    const el = $('#sheet [data-live="buystatus"]');
    if (el) setHtml(el, buyStatus());
  } else if (open.name === 'me') {
    const el = $('#sheet [data-live="swatches"]');
    if (el && app.me) setHtml(el, swatches(app.me.color, 'color'));
  } else if (open.name === 'secret') {
    const el = $('#sheet [data-live="rig"]');
    if (el) setHtml(el, rigStatus());
    for (const sel of $$('#sheet select[data-players]')) fillPlayers(sel);
  }
}

// ------------------------------------------------------- the secret panel

function rigStatus() {
  const st = app.secretStatus;
  if (!st) return 'Checking&hellip;';
  const rig = st.rig;
  const name = rig && esc(rig.name || 'A player who has left');
  let line;
  if (!rig) line = 'The next spin is <b>fair</b>.';
  else if (rig.mode === 'number') line = `The next spin lands on <b>${esc(rig.label)}</b>.`;
  else if (rig.mode === 'house') line = '<b>The house wins</b> the next spin with bets on it.';
  else line = `<b>${name} ${rig.mode === 'win' ? 'wins' : 'loses'}</b> the next spin they bet on.`;
  return `${line}${st.riggedSpins ? ` Rigged so far tonight: ${st.riggedSpins}.` : ''}`;
}

/** Fill a player picker, keeping the current choice while people come and go. */
function fillPlayers(sel) {
  const people = app.state.players
    .slice()
    .sort((a, b) => a.name.localeCompare(b.name))
    .map((p) => `<option value="${esc(p.id)}">${esc(p.name)}</option>`)
    .join('');
  const html = (sel.dataset.players === 'targets' ? '<option value="all">Everyone: phones and the TV</option><option value="tv">Just the TV</option>' : '') + people;
  if (sel.dataset.html === html) return;
  const keep = sel.value;
  sel.dataset.html = html;
  sel.innerHTML = html;
  if ([...sel.options].some((o) => o.value === keep)) sel.value = keep;
}

let secretTaps = [];
function secretTap() {
  const now = Date.now();
  secretTaps = secretTaps.filter((t) => now - t < 3000);
  secretTaps.push(now);
  if (secretTaps.length < 5) return;
  secretTaps = [];
  if (app.secret) openSecret();
  else openSheet('secretLogin');
}

function openSecret({ fetch = true } = {}) {
  app.secretKey = `${app.state.round.id}:${app.state.round.phase}`;
  openSheet('secret');
  refreshSheet();
  if (fetch) secretAct('status');
}

function lockSecret() {
  app.secret = null;
  app.secretStatus = null;
  tabSaved.remove(SECRET_KEY);
}

async function secretAct(op, params = {}) {
  try {
    const res = await post('/api/action', { ...params, op, password: app.secret || '', token: app.token, type: 'secret' });
    app.secretStatus = { rig: res.rig, riggedSpins: res.riggedSpins };
    refreshSheet();
    return res;
  } catch (err) {
    if (err.data && err.data.code === 'not-joined') {
      closeSheet();
      start();
      return null;
    }
    const msg = err.message || '';
    if (msg === 'Wrong password.' || msg.startsWith('Too many wrong passwords') || msg.startsWith('The secret panel is switched off')) {
      lockSecret();
      if (app.sheet && (app.sheet.name === 'secret' || app.sheet.name === 'secretLogin')) openSheet('secretLogin');
    }
    toast(msg, 'bad');
    return null;
  }
}

// Pop-ups sent from the secret panel: one at a time, each until OK is tapped.
const popQueue = [];

function showPop(popup) {
  popQueue.push(popup);
  if ($('#pop').hidden) nextPop();
}

function nextPop() {
  const back = $('#pop');
  const popup = popQueue.shift();
  if (!popup) {
    back.hidden = true;
    return;
  }
  const style = ['alarm', 'party'].includes(popup.style) ? popup.style : 'note';
  const card = $('#popCard');
  back.className = `pop-back ${style}`;
  card.className = `pop ${style}`;
  card.innerHTML = `${popup.from ? `<div class="from">From ${esc(popup.from)}</div>` : ''}<p>${esc(popup.text)}</p>
    <button class="btn primary big" type="button" data-pop="ok">OK</button>`;
  back.hidden = false;
  // Start the entrance again for a pop-up that follows straight on.
  card.style.animation = 'none';
  void card.offsetWidth;
  card.style.animation = '';
  buzz(style === 'alarm' ? [300, 120, 300, 120, 500] : style === 'party' ? [60, 50, 60, 50, 160] : 120);
}

$('#pop').addEventListener('click', (e) => {
  if (e.target.closest('[data-pop]')) nextPop();
});

$('#sheetBack').addEventListener('click', closeSheet);

function chipButtons(amounts, action) {
  const st = app.state.settings;
  return amounts.map((v) => `<button class="btn pack" type="button" data-s="${action}" data-amount="${v}">
    ${action === 'sell' ? '+' : ''}${fmt(v)}<small>${esc(money(v, st) || 'chips')}</small></button>`).join('');
}

function buyStatus() {
  const s = app.state;
  const mine = s.requests.find((q) => q.playerId === app.me.id && q.type === 'buy');
  if (!mine) return '';
  return `<div class="banner"><p>Waiting for ${esc(dealer())} to give you <b>${fmt(mine.amount)}</b> chips.</p>
    <button class="btn small" type="button" data-s="cancelbuy" data-id="${esc(mine.id)}">Cancel</button></div>`;
}

function playerStats(p) {
  const net = p.chips + p.bet + p.cashedOut - p.boughtIn;
  return `<dt>Chips</dt><dd>${fmt(p.chips)}${moneyNote(p.chips)}</dd>
    ${p.bet ? `<dt>On the table</dt><dd>${fmt(p.bet)}</dd>` : ''}
    <dt>Bought in tonight</dt><dd>${fmt(p.boughtIn)}</dd>
    <dt>Their night</dt><dd class="${net >= 0 ? 'pos' : 'neg'}">${signed(net)}${moneyNote(net)}</dd>`;
}

function swatches(selected, action) {
  const used = new Set(app.state.players.map((p) => p.color));
  return app.state.colors.map((c) => `<button type="button" class="swatch${c.hex === selected ? ' on' : ''}${used.has(c.hex) && c.hex !== selected ? ' taken' : ''}"
    style="--pc:${safeColor(c.hex)}" data-s="${action}" data-color="${c.hex}" aria-label="${esc(c.name)}"></button>`).join('');
}

const SHEETS = {
  menu() {
    const s = app.state;
    const c = croupier();
    const mine = isCroupier();
    const what = mine
      ? 'You are running the table. Tap to step down.'
      : c
        ? `${esc(c.name)} is the croupier. Tap to take over.`
        : `Nobody is. The auto dealer spins ${s.settings.autoSpinSeconds} seconds after the first bet.`;
    const dealing = blackjack.isDealer();
    const d = blackjack.dealer();
    const dealerWhat = dealing
      ? 'You are dealing. Tap to stop.'
      : d ? `${esc(d.name)} is dealing. Tap to take over.` : 'For whoever deals the cards: close the bets and pay out.';
    const modes = {
      roulette: `<button class="btn menu-item" type="button" data-s="croupier">
          <span>Croupier mode<small>${what}</small></span><span class="toggle${mine ? ' on' : ''}"></span>
        </button>`,
      blackjack: `<button class="btn menu-item" type="button" data-s="bjdealer">
          <span>Dealer mode<small>${dealerWhat}</small></span><span class="toggle${dealing ? ' on' : ''}"></span>
        </button>`,
    };
    return `<h2 class="quiet-tap" data-tap="secret">Menu</h2>
      <div class="stack">
        ${modes[app.game] || ''}
        <button class="btn menu-item" type="button" data-s="open" data-name="buy"><span>Buy chips<small>${needsApproval() ? `Pay ${esc(dealer())} for chips` : 'Chips go straight onto your stack'}</small></span></button>
        <button class="btn menu-item" type="button" data-s="open" data-name="winnings"><span>Winnings and leaderboard<small>${winningsNote()}</small></span></button>
        <button class="btn menu-item" type="button" data-s="open" data-name="rules"><span>Rules<small>Never played? The quick version</small></span></button>
        ${app.game === 'roulette' ? '<button class="btn menu-item" type="button" data-s="open" data-name="help"><span>How to play<small>Every bet: where to tap and what it pays</small></span></button>' : ''}
        <button class="btn menu-item" type="button" data-s="open" data-name="me"><span>Name and colour<small>${esc(app.me.name)}</small></span></button>
        <button class="btn menu-item" type="button" data-s="open" data-name="cashout"><span>Cash out and leave<small>${fmt(app.me.chips + app.me.bet)} chips${moneyNote(app.me.chips + app.me.bet)}</small></span></button>
      </div>
      <button class="btn close" type="button" data-s="close">Close</button>`;
  },

  winnings() {
    const list = app.state.leaderboard;
    const mine = list.find((r) => r.id === app.me.profile);
    const tone = (n) => (n > 0 ? 'pos' : n < 0 ? 'neg' : '');
    return `<h2>Winnings</h2>
      <p class="lead">What you have won minus what you have lost tonight. Chips you buy do not count.</p>
      <dl class="kv">
        ${Object.entries(GAMES).map(([g, { name }]) => `<dt>${name}</dt><dd class="${tone(mine[g])}">${signed(mine[g])}</dd>`).join('')}
        <dt><b>Total</b></dt><dd class="${tone(mine.total)}">${signed(mine.total)}${moneyNote(mine.total)}</dd>
      </dl>
      <div class="section">
        <h3>Leaderboard</h3>
        <table class="ledger standings"><tbody>${list.map((r) => `<tr class="${r === mine ? 'mine' : ''}">
          <td>${r.rank ?? ''}</td><td><span class="dot" style="--pc:${safeColor(r.color)}"></span> ${esc(r.name)}</td>
          <td class="${tone(r.total)}">${signed(r.total)}</td></tr>`).join('')}</tbody></table>
      </div>
      <button class="btn close" type="button" data-s="close">Close</button>`;
  },

  croupierPin(form) {
    return `<h2>Croupier PIN</h2>
      <p class="lead">${form === 'deal' ? 'Dealing' : 'Running the table'} needs the croupier PIN. Ask ${esc(dealer())} for it.</p>
      <form data-form="${form}" class="inline">
        <input name="pin" inputmode="numeric" pattern="[0-9]*" maxlength="6" autocomplete="off" placeholder="PIN" autofocus>
        <button class="btn primary" type="submit">Take over</button>
      </form>
      <button class="btn close" type="button" data-s="close">Cancel</button>`;
  },

  buy() {
    const s = app.state;
    const st = s.settings;
    const approves = needsApproval();
    const lead = approves
      ? `Pay ${esc(dealer())}. They tap OK and the chips land on your phone. Your chips work on every game.`
      : `Chips are added straight away. Settle up with ${esc(st.croupierName || 'the host')} at the end of the night.`;
    return `<h2>Buy chips</h2>
      <p class="lead">${lead}${st.chipValue ? ` One chip is ${esc(money(1, st))}.` : ''}</p>
      <div data-live="buystatus">${buyStatus()}</div>
      <div class="packs">${chipButtons(st.buyInPacks, 'buy')}</div>
      <form data-form="buy" class="inline">
        <input name="amount" type="number" min="1" max="100000" inputmode="numeric" placeholder="Other amount">
        <button class="btn gold" type="submit">${approves ? 'Ask' : 'Add'}</button>
      </form>
      <button class="btn close" type="button" data-s="close">Close</button>`;
  },

  cashout() {
    const me = app.me;
    const total = me.chips + me.bet;
    const net = total + me.cashedOut - me.boughtIn;
    return `<h2>Cash out</h2>
      <p class="lead">You have <b>${fmt(total)}</b> chips${moneyNote(total)}.
        ${me.bet ? 'Your bets on the table come back to you first. ' : ''}
        ${needsApproval() ? `${esc(dealer())} will check and pay you out.` : 'You leave the table straight away.'}</p>
      <dl class="kv">
        <dt>Bought in tonight</dt><dd>${fmt(me.boughtIn)}</dd>
        <dt>Your night so far</dt><dd class="${net >= 0 ? 'pos' : 'neg'}">${signed(net)}${moneyNote(net)}</dd>
      </dl>
      <div class="stack" style="margin-top:16px">
        <button class="btn danger big" type="button" data-s="docashout">Cash out and leave</button>
        <button class="btn" type="button" data-s="close">Stay at the table</button>
      </div>`;
  },

  me() {
    return `<h2>Name and colour</h2>
      <form data-form="rename" class="inline">
        <input name="name" maxlength="16" value="${esc(app.me.name)}" autocapitalize="words" autocorrect="off" spellcheck="false">
        <button class="btn gold" type="submit">Rename</button>
      </form>
      <div class="field"><span>Colour</span><div class="swatches" data-live="swatches">${swatches(app.me.color, 'color')}</div></div>
      <button class="btn close" type="button" data-s="close">Done</button>`;
  },

  help() {
    const american = app.state.settings.wheel === 'american';
    const rows = [
      ['Straight up', 'tap a number', '35 to 1'],
      ['Split', 'tap the line between two numbers', '17 to 1'],
      ['Street', 'tap the left edge of a row of three', '11 to 1'],
      ['Corner', 'tap where four numbers meet', '8 to 1'],
      ['Six line', 'tap the left edge where two rows meet', '5 to 1'],
      american ? ['Top line', 'tap the left corner of 0 and 1', '6 to 1'] : ['First four', 'tap the left corner of 0 and 1', '8 to 1'],
      ['Column', 'tap 2 to 1 under a column', '2 to 1'],
      ['Dozen', 'tap 1st, 2nd or 3rd 12', '2 to 1'],
      ['Red, black, odd, even, 1-18, 19-36', 'tap the box', '1 to 1'],
    ];
    return `<h2>How to play</h2>
      <p class="lead">Pick a chip value at the bottom, then tap the board. Every tap adds one chip. Undo takes back your last tap, Repeat puts last round's bets down again, Double doubles everything you have on the table.</p>
      <table class="payouts">${rows.map(([name, how, pays]) => `<tr><td><b>${name}</b><br><span class="muted">${how}</span></td><td>${pays}</td></tr>`).join('')}</table>
      <p class="lead" style="margin-top:14px">A ${american ? 'double zero' : 'single zero'} wheel: the house keeps ${american ? '5.3' : '2.7'}% over time. The TV shows everyone's chips in their colour.</p>
      <button class="btn close" type="button" data-s="close">Got it</button>`;
  },

  rules() {
    if (app.game === 'blackjack') return blackjack.rules();
    if (app.game === 'slots') return slots.rules();
    const s = app.state;
    const st = s.settings;
    const c = croupier();
    const american = st.wheel === 'american';
    const name = esc(st.croupierName || 'the croupier');
    const pays = c && st.croupierApproves
      ? `Tap <b>Buy chips</b> and pay ${esc(c.name)}. The chips land on your phone.`
      : `Tap <b>Buy chips</b>. Settle up with ${name} at the end of the night.`;
    const spins = c
      ? `${esc(c.name)} spins the wheel. The ball lands on one number.`
      : `The wheel spins itself ${st.autoSpinSeconds} seconds after the first bet, until ${name} takes over. The ball lands on one number.`;
    return `<h2>Rules</h2>
      <p class="lead rules-intro">Yea, I literally had no idea how to play roulette&hellip;</p>
      <ol class="rules-steps">
        <li><b>Get chips.</b> ${pays}</li>
        <li><b>Bet.</b> Pick a chip at the bottom of the screen, then tap the board. Tap as many spots as you like.</li>
        <li><b>Spin.</b> ${spins}</li>
        <li><b>Win.</b> If your chips cover that number, you get paid and keep your bet. If not, the table keeps them.</li>
      </ol>
      <table class="payouts">
        <tr><td><b>One number</b><br><span class="muted">tap the number</span></td><td>35 to 1</td></tr>
        <tr><td><b>Red or black, odd or even, <span class="nowrap">1-18</span> or <span class="nowrap">19-36</span></b></td><td>1 to 1</td></tr>
        <tr><td><b>A dozen or a column</b><br><span class="muted">1st, 2nd, 3rd 12 or 2 to 1</span></td><td>2 to 1</td></tr>
      </table>
      <p class="lead" style="margin-top:14px">35 to 1 means a 10-chip bet on one number wins 350, and you get your 10 back too. Green ${american ? '0 and 00 are' : '0 is'} not red, black, odd or even: that is how the house wins.</p>
      <div class="stack">
        <button class="btn" type="button" data-s="open" data-name="help">Every bet and where to tap</button>
        <button class="btn primary" type="button" data-s="close">Got it</button>
      </div>`;
  },

  secretLogin() {
    return `<h2>Password</h2>
      <form data-form="unlock" class="inline">
        <input name="password" type="password" autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false" placeholder="Password" autofocus>
        <button class="btn primary" type="submit">Unlock</button>
      </form>
      <button class="btn close" type="button" data-s="close">Cancel</button>`;
  },

  secret() {
    const st = app.state.settings;
    const who = st.croupierName;
    const presets = ['Feeling lucky?', 'Double or nothing?', 'Your round', 'Take a sip', `${who || 'The croupier'} is watching you`, 'Last chance to bet'];
    return `<h2>${who ? `${esc(who)}&rsquo;s secret panel` : 'Secret panel'}</h2>
      <p class="lead">Only this phone sees this. Lock it before anyone else gets hold of your phone.</p>

      <div class="section">
        <h3>Rig the next spin</h3>
        <p class="rig-now" data-live="rig">${rigStatus()}</p>
        <form data-form="rignum" class="inline">
          <input name="number" inputmode="numeric" maxlength="2" autocomplete="off" placeholder="${st.wheel === 'american' ? 'Number: 0-36 or 00' : 'Number: 0-36'}">
          <button class="btn gold" type="submit">Land on it</button>
        </form>
        <label class="field tight"><span>Player</span><select name="rigPlayer" data-players="players"></select></label>
        <div class="grid2">
          <button class="btn" type="button" data-s="rig" data-mode="win">Make them win</button>
          <button class="btn" type="button" data-s="rig" data-mode="lose">Make them lose</button>
          <button class="btn" type="button" data-s="rig" data-mode="house">House wins</button>
          <button class="btn" type="button" data-s="rig" data-mode="off">Back to fair</button>
        </div>
        <p class="fine">A rig works once, then switches itself off. Win, lose and house rigs wait for a spin with bets on it. Rigged spins look normal, but anyone who bet on one is told at cash-out what it did to them.</p>
      </div>

      <div class="section">
        <h3>Pop up on screens</h3>
        <form data-form="popup">
          <label class="field tight"><span>Who sees it</span><select name="to" data-players="targets"></select></label>
          <input name="text" maxlength="140" autocomplete="off" placeholder="Type a message">
          <div class="presets">${presets.map((t) => `<button class="btn small" type="button" data-s="preset" data-text="${esc(t)}">${esc(t)}</button>`).join('')}</div>
          <div class="seg">
            <label><input type="radio" name="style" value="note" checked><span>Message</span></label>
            <label><input type="radio" name="style" value="alarm"><span>Alarm</span></label>
            <label><input type="radio" name="style" value="party"><span>Party</span></label>
          </div>
          <label class="check"><input type="checkbox" name="anon"> Leave my name off it</label>
          <button class="btn primary" type="submit" style="width:100%">Send pop-up</button>
        </form>
      </div>

      <div class="section">
        <h3>Slip someone chips</h3>
        <form data-form="gift">
          <label class="field tight"><span>Who gets them</span><select name="playerId" data-players="players"></select></label>
          <div class="inline">
            <input name="amount" type="number" min="1" max="100000" inputmode="numeric" placeholder="Chips">
            <button class="btn gold" type="submit">Give</button>
          </div>
          <p class="fine">They get a pop-up saying so. The bank counts it as a croupier correction.</p>
        </form>
      </div>

      <div class="section">
        <h3>Password</h3>
        <form data-form="secretpw" class="inline">
          <input name="next" type="password" autocomplete="off" autocapitalize="off" autocorrect="off" spellcheck="false" placeholder="New password">
          <button class="btn" type="submit">Change</button>
        </form>
      </div>

      <div class="stack">
        <button class="btn" type="button" data-s="lock">Lock the panel</button>
        <button class="btn" type="button" data-s="close">Close</button>
      </div>`;
  },

  rejoin(existing) {
    return `<h2>Welcome back?</h2>
      <p class="lead"><b>${esc(existing.name)}</b> is already at the table with <b>${fmt(existing.chips)}</b> chips, but not on a phone right now. Is that you?</p>
      <div class="stack">
        <button class="btn primary big" type="button" data-s="rejoin">Yes, that's me</button>
        <button class="btn" type="button" data-s="close">No, I'll pick another name</button>
      </div>`;
  },

  payout({ name, summary }) {
    return `<h2>Pay ${esc(name)}</h2>
      <p class="lead">${esc(name)} cashed out <b>${fmt(summary.chips)}</b> chips${moneyNote(summary.chips)}.</p>
      <dl class="kv">
        <dt>Bought in tonight</dt><dd>${fmt(summary.boughtIn)}</dd>
        <dt>Their night</dt><dd class="${summary.net >= 0 ? 'pos' : 'neg'}">${signed(summary.net)}${moneyNote(summary.net)}</dd>
      </dl>
      ${summary.riggedSpins ? `<p class="reveal">Heads up: ${esc(riggedNote(summary.riggedSpins, summary.riggedNet || 0, name))}</p>` : ''}
      <button class="btn close" type="button" data-s="close">Done</button>`;
  },

  confirm(opts) {
    return `<h2>${esc(opts.title)}</h2><p class="lead">${esc(opts.text)}</p>
      <div class="stack">
        <button class="btn ${opts.gold ? 'primary' : 'danger'} big" type="button" data-s="confirm">${esc(opts.label)}</button>
        <button class="btn" type="button" data-s="close">Cancel</button>
      </div>`;
  },

  player(id) {
    const p = player(id);
    if (!p) return '<h2>That player has left</h2><button class="btn close" type="button" data-s="close">Close</button>';
    const st = app.state.settings;
    return `<h2><span class="dot" style="--pc:${safeColor(p.color)}"></span> ${esc(p.name)}</h2>
      <dl class="kv" data-live="pstats">${playerStats(p)}</dl>
      <div class="section">
        <h3>Sell chips</h3>
        <div class="packs">${chipButtons(st.buyInPacks, 'sell')}</div>
        <form data-form="sell" class="inline">
          <input name="amount" type="number" min="1" inputmode="numeric" placeholder="Other amount">
          <button class="btn gold" type="submit">Give</button>
        </form>
      </div>
      ${onDuty() && !(app.game === 'blackjack' && p.id === app.me.id) ? `<div class="section">
        <h3>Bets</h3>
        <button class="btn big" type="button" data-s="betfor">Place ${app.game} bets for ${esc(p.name)}</button>
      </div>` : ''}
      <div class="section">
        <h3>Fix a mistake</h3>
        <form data-form="adjust" class="inline">
          <input name="amount" type="number" min="1" inputmode="numeric" placeholder="Chips">
          <button class="btn" type="button" data-s="adjust" data-dir="add">Add</button>
          <button class="btn" type="button" data-s="adjust" data-dir="take">Take</button>
        </form>
      </div>
      <div class="section">
        ${!isCroupier() || p.id === app.me.id || p.managed || p.bot ? '' : '<button class="btn" type="button" data-s="handover" style="width:100%;margin-bottom:10px">Make them the croupier</button>'}
        <button class="btn danger big" type="button" data-s="kick">Cash out ${esc(p.name)}</button>
      </div>
      <button class="btn close" type="button" data-s="close">Close</button>`;
  },

  add() {
    return `<h2>Add a player</h2>
      <p class="lead">For someone without a phone. You place their bets from their name in the player list.</p>
      <form data-form="add">
        <label class="field"><span>Name</span><input name="name" maxlength="16" autocapitalize="words" autocorrect="off" spellcheck="false" autofocus></label>
        <label class="field"><span>Chips to start with (optional)</span><input name="chips" type="number" min="0" inputmode="numeric"></label>
        <button class="btn primary big" type="submit">Add to the table</button>
      </form>
      <button class="btn close" type="button" data-s="close">Cancel</button>`;
  },

  bank() {
    const s = app.state;
    const st = s.settings;
    const b = s.bank;
    const rows = [
      ...s.players.map((p) => ({ name: p.name, color: p.color, in: p.boughtIn, out: p.cashedOut, now: p.chips + p.bet, gone: false })),
      ...s.departed.map((p) => ({ name: p.name, color: p.color, in: p.boughtIn, out: p.cashedOut, now: 0, gone: true })),
    ].map((r) => ({ ...r, net: r.now + r.out - r.in }))
      .sort((a, b2) => b2.net - a.net);
    const body = rows.map((r) => `<tr class="${r.gone ? 'gone' : ''}">
      <td><span class="dot" style="--pc:${safeColor(r.color)}"></span> ${esc(r.name)}</td>
      <td>${fmt(r.in)}</td><td>${fmt(r.out)}</td><td>${r.gone ? 'left' : fmt(r.now)}</td>
      <td class="${r.net >= 0 ? 'pos' : 'neg'}">${signed(r.net)}</td></tr>`).join('');
    return `<h2>Bank and settle up</h2>
      <p class="lead">Net is how far each player is up or down tonight. ${st.chipValue
        ? `One chip is ${esc(money(1, st))}.`
        : 'Set a money value per chip in Settings to see cash amounts.'}</p>
      <table class="ledger">
        <thead><tr><th>Player</th><th>In</th><th>Out</th><th>Now</th><th>Net</th></tr></thead>
        <tbody>${body || '<tr><td colspan="5" class="muted">Nobody has played yet.</td></tr>'}</tbody>
      </table>
      <dl class="kv" style="margin-top:16px">
        <dt>Chips sold</dt><dd>${fmt(b.boughtIn)}${moneyNote(b.boughtIn)}</dd>
        <dt>Cashed out</dt><dd>${fmt(b.cashedOut)}${moneyNote(b.cashedOut)}</dd>
        <dt>With players now</dt><dd>${fmt(b.inStacks + b.onTable)}${moneyNote(b.inStacks + b.onTable)}</dd>
        ${b.adjusted ? `<dt>Corrections by the croupier</dt><dd>${signed(b.adjusted)}${moneyNote(b.adjusted)}</dd>` : ''}
        <dt>House result</dt><dd class="${b.houseNet >= 0 ? 'pos' : 'neg'}">${signed(b.houseNet)}${moneyNote(b.houseNet)}</dd>
      </dl>
      <button class="btn close" type="button" data-s="close">Close</button>`;
  },

  settings() {
    const st = app.state.settings;
    const sel = (v) => (st.wheel === v ? 'selected' : '');
    const chk = (v) => (v ? 'checked' : '');
    return `<h2>Settings</h2>
      <form data-form="settings">
        <label class="field"><span>Table name</span><input name="tableName" maxlength="24" value="${esc(st.tableName)}"></label>
        <label class="field"><span>Croupier&rsquo;s name, for the TV and the rules</span><input name="croupierName" maxlength="16" value="${esc(st.croupierName)}"></label>
        <label class="field"><span>Wheel</span><select name="wheel">
          <option value="european" ${sel('european')}>European: single zero</option>
          <option value="american" ${sel('american')}>American: double zero</option></select></label>
        <label class="field"><span>Auto dealer spins this many seconds after the first bet</span>
          <input name="autoSpinSeconds" type="number" min="5" max="120" inputmode="numeric" value="${st.autoSpinSeconds}"></label>
        <label class="field"><span>Last-bets seconds after Spin</span>
          <input name="lastBetsSeconds" type="number" min="0" max="10" inputmode="numeric" value="${st.lastBetsSeconds}"></label>
        <label class="field"><span>Show each result for (seconds)</span>
          <input name="resultSeconds" type="number" min="3" max="60" inputmode="numeric" value="${st.resultSeconds}"></label>
        <label class="field"><span>Buy-in amounts in chips (comma separated)</span>
          <input name="buyInPacks" value="${esc(st.buyInPacks.join(', '))}"></label>
        <label class="field"><span>Free chips for each new player</span>
          <input name="starterChips" type="number" min="0" inputmode="numeric" value="${st.starterChips}"></label>
        <label class="field"><span>Roulette limit per spot, and blackjack limit per hand (0 for no limit)</span>
          <input name="maxBet" type="number" min="0" inputmode="numeric" value="${st.maxBet}"></label>
        <label class="field"><span>Slots limit per spin (0 for no limit)</span>
          <input name="slotMaxBet" type="number" min="0" inputmode="numeric" value="${st.slotMaxBet}"></label>
        <div class="field"><span>Money per chip (0 to play for fun)</span>
          <div class="inline" style="margin:0">
            <input name="currency" maxlength="3" value="${esc(st.currency)}" style="max-width:76px" aria-label="Currency symbol">
            <input name="chipValue" type="number" min="0" step="0.01" inputmode="decimal" value="${st.chipValue}" aria-label="Money per chip">
          </div></div>
        <label class="check"><input type="checkbox" name="croupierApproves" ${chk(st.croupierApproves)}> The croupier approves buy-ins and cash-outs (turn off for play money)</label>
        <label class="check"><input type="checkbox" name="voice" ${chk(st.voice)}> The TV calls out bets and numbers</label>
        <label class="check"><input type="checkbox" name="sounds" ${chk(st.sounds)}> The TV plays wheel sounds</label>
        <button class="btn primary big" type="submit">Save settings</button>
      </form>
      <button class="btn close" type="button" data-s="close">Cancel</button>`;
  },

  pin() {
    const set = app.state.pinSet;
    return `<h2>Croupier PIN</h2>
      <p class="lead">${set
        ? 'A PIN is set. Anyone who wants to be the croupier or the blackjack dealer needs it.'
        : 'No PIN yet, so anyone can be the croupier or the blackjack dealer from their phone menu.'}</p>
      <form data-form="pin" class="inline">
        <input name="pin" inputmode="numeric" pattern="[0-9]*" maxlength="6" autocomplete="off" placeholder="4 to 6 digits" autofocus>
        <button class="btn primary" type="submit">${set ? 'Change' : 'Set PIN'}</button>
      </form>
      ${set ? '<button class="btn danger" type="button" data-s="clearpin" style="width:100%">Remove the PIN</button>' : ''}
      <button class="btn close" type="button" data-s="close">Close</button>`;
  },

  newnight() {
    return `<h2>Start a new night?</h2>
      <p class="lead">Every seat, chip count, tonight's history and the leaderboard are cleared, and everyone joins again. A copy of tonight is saved on the laptop in the data/nights folder. Settings and the PIN stay.</p>
      <div class="stack">
        <button class="btn danger big" type="button" data-s="resetnight">Yes, start a new night</button>
        <button class="btn" type="button" data-s="close">Cancel</button>
      </div>`;
  },
};

const ctx = {
  app, saved, act, once, buzz, toast, setHtml, player, target, safeColor, moneyNote,
  openSheet, closeSheet, popResult, render, requestsCard, playersCard,
};
const blackjack = blackjackUi(ctx);
const slots = slotsUi(ctx);
Object.assign(SHEETS, blackjack.sheets);

$('#sheet').addEventListener('click', (e) => {
  if (e.target.closest('[data-tap="secret"]')) secretTap();
  const b = e.target.closest('[data-s]');
  if (!b) return;
  once(`s:${b.dataset.s}`, () => sheetClick(b));
});

async function sheetClick(b) {
  const open = app.sheet;
  const what = b.dataset.s;
  switch (what) {
    case 'close':
      closeSheet();
      break;
    case 'open':
      openSheet(b.dataset.name);
      break;
    case 'croupier':
      if (isCroupier()) {
        if (await act('stepDown')) {
          closeSheet();
          app.tab = 'table';
          toast('You stepped down. The auto dealer is running the table.');
          render();
        }
      } else if (app.state.pinSet) {
        openSheet('croupierPin', 'become');
      } else if (await act('becomeCroupier')) {
        closeSheet();
        app.tab = 'croupier';
        toast('You are the croupier', 'good');
        render();
      }
      break;
    case 'bjdealer':
      if (blackjack.isDealer()) {
        if (await act('bjLeaveSeat')) {
          closeSheet();
          toast('You stopped dealing');
        }
      } else if (app.state.pinSet) {
        openSheet('croupierPin', 'deal');
      } else {
        await startDealing();
      }
      break;
    case 'bj':
      await blackjack.sheetAct(b, open.arg);
      break;
    case 'buy': {
      const res = await act('buy', { amount: Number(b.dataset.amount) });
      if (res) {
        closeSheet();
        toast(res.pending ? `Asked ${dealer()}. Pay them and they will send the chips.` : `+${fmt(Number(b.dataset.amount))} chips`, 'good');
      }
      break;
    }
    case 'cancelbuy':
      await act('cancelRequest', { id: b.dataset.id });
      break;
    case 'docashout': {
      const res = await act('cashout');
      if (res) {
        closeSheet();
        if (res.pending) toast(`${cap(dealer())} will cash you out`);
      }
      break;
    }
    case 'color':
      // Show the choice at once; the next update from the table confirms it.
      for (const el of $$('#sheet .swatch')) el.classList.toggle('on', el === b);
      if (!(await act('color', { color: b.dataset.color }))) {
        const el = $('#sheet [data-live="swatches"]');
        if (el) delete el.dataset.html; // redraw from the table's state
        refreshSheet();
      }
      break;
    case 'rejoin':
      await join(true);
      break;
    case 'confirm': {
      const run = open && open.arg && open.arg.run;
      closeSheet();
      if (run) await run();
      break;
    }
    case 'sell': {
      const res = await act('sell', { playerId: open.arg, amount: Number(b.dataset.amount) });
      if (res) toast(`Gave ${fmt(Number(b.dataset.amount))} chips`, 'good');
      break;
    }
    case 'betfor':
      app.actingFor = open.arg;
      app.tab = 'table';
      closeSheet();
      render();
      break;
    case 'handover': {
      const p = player(open.arg);
      if (!p) break;
      openSheet('confirm', {
        title: `Make ${p.name} the croupier?`,
        text: `${p.name} gets the croupier controls on their phone and you go back to being a player.`,
        label: `Hand the table to ${p.name}`,
        run: async () => {
          if (await act('handOver', { playerId: p.id })) toast(`${p.name} is the croupier now`, 'good');
        },
      });
      break;
    }
    case 'kick': {
      const p = player(open.arg);
      if (!p) break;
      openSheet('confirm', {
        title: `Cash out ${p.name}?`,
        text: `${p.name} leaves the table with all their chips. The next screen shows exactly what to pay them.`,
        label: `Cash out ${p.name}`,
        run: async () => {
          const res = await act('removePlayer', { playerId: p.id });
          if (res && res.summary) openSheet('payout', { name: p.name, summary: res.summary });
        },
      });
      break;
    }
    case 'adjust': {
      const amount = Number(new FormData(b.closest('form')).get('amount'));
      if (amount) await adjust(open.arg, amount, b.dataset.dir === 'take', b.closest('form'));
      break;
    }
    case 'clearpin':
      if (await act('setPin', { pin: '' })) {
        closeSheet();
        toast('PIN removed');
      }
      break;
    case 'resetnight':
      if (await act('resetNight')) closeSheet();
      break;
    case 'rig': {
      const mode = b.dataset.mode;
      const playerId = $('#sheet [name="rigPlayer"]')?.value || '';
      if ((mode === 'win' || mode === 'lose') && !playerId) {
        toast('Nobody to rig for yet', 'bad');
        break;
      }
      if (await secretAct('rig', { mode, playerId })) toast(mode === 'off' ? 'Back to fair' : 'Rigged. Act natural.', 'good');
      break;
    }
    case 'preset': {
      const input = $('#sheet [name="text"]');
      if (input) input.value = b.dataset.text;
      break;
    }
    case 'lock':
      lockSecret();
      closeSheet();
      toast('Locked');
      break;
    default:
      break;
  }
}

async function startDealing(pin) {
  if (!(await act('bjTakeSeat', { pin }))) return;
  closeSheet();
  app.tab = 'croupier';
  toast('You are dealing blackjack', 'good');
  render();
}

async function adjust(playerId, amount, take, form) {
  if (await act('adjust', { playerId, delta: take ? -amount : amount })) {
    form.reset();
    toast(take ? `Took ${fmt(amount)} chips` : `Added ${fmt(amount)} chips`);
  }
}

$('#sheet').addEventListener('submit', (e) => {
  e.preventDefault();
  const form = e.target;
  once(`f:${form.dataset.form}`, () => sheetSubmit(form));
});

async function sheetSubmit(form) {
  const data = new FormData(form);
  const kind = form.dataset.form;
  const open = app.sheet;
  if (kind === 'become') {
    if (await act('becomeCroupier', { pin: String(data.get('pin') || '') })) {
      closeSheet();
      app.tab = 'croupier';
      toast('You are the croupier', 'good');
      render();
    }
  } else if (kind === 'deal') {
    await startDealing(String(data.get('pin') || ''));
  } else if (kind === 'buy') {
    const amount = Number(data.get('amount'));
    if (!amount) return;
    const res = await act('buy', { amount });
    if (res) {
      closeSheet();
      toast(res.pending ? `Asked ${dealer()}. Pay them and they will send the chips.` : `+${fmt(amount)} chips`, 'good');
    }
  } else if (kind === 'rename') {
    if (await act('rename', { name: String(data.get('name') || '') })) {
      closeSheet();
      toast('Name changed');
    }
  } else if (kind === 'sell') {
    const amount = Number(data.get('amount'));
    if (!amount) return;
    if (await act('sell', { playerId: open.arg, amount })) {
      form.reset();
      toast(`Gave ${fmt(amount)} chips`, 'good');
    }
  } else if (kind === 'adjust') {
    // Enter in the amount box adds, like the first button.
    const amount = Number(data.get('amount'));
    if (amount) await adjust(open.arg, amount, false, form);
  } else if (kind === 'add') {
    const name = String(data.get('name') || '').trim();
    if (!name) return;
    const res = await act('addPlayer', { name, chips: Number(data.get('chips')) || 0 });
    if (res) {
      closeSheet();
      toast(`${name} is at the table`, 'good');
    }
  } else if (kind === 'settings') {
    const packs = String(data.get('buyInPacks') || '')
      .split(/[\s,]+/)
      .filter(Boolean)
      .map(Number);
    const settings = {
      tableName: data.get('tableName'),
      croupierName: data.get('croupierName'),
      wheel: data.get('wheel'),
      autoSpinSeconds: Number(data.get('autoSpinSeconds')),
      lastBetsSeconds: Number(data.get('lastBetsSeconds')),
      resultSeconds: Number(data.get('resultSeconds')),
      buyInPacks: packs,
      starterChips: Number(data.get('starterChips')),
      maxBet: Number(data.get('maxBet')),
      slotMaxBet: Number(data.get('slotMaxBet')),
      currency: data.get('currency'),
      chipValue: Number(data.get('chipValue')),
      croupierApproves: data.get('croupierApproves') === 'on',
      voice: data.get('voice') === 'on',
      sounds: data.get('sounds') === 'on',
    };
    if (await act('settings', { settings })) {
      closeSheet();
      toast('Settings saved', 'good');
    }
  } else if (kind === 'unlock') {
    const password = String(data.get('password') || '').trim();
    if (!password) return;
    app.secret = password;
    if (await secretAct('status')) {
      tabSaved.set(SECRET_KEY, password);
      openSecret({ fetch: false });
    }
  } else if (kind === 'rignum') {
    const number = String(data.get('number') || '').trim();
    if (!number) return;
    if (await secretAct('rig', { mode: 'number', number })) {
      form.reset();
      toast(`Next spin lands on ${number}. Act natural.`, 'good');
    }
  } else if (kind === 'popup') {
    const text = String(data.get('text') || '').trim();
    if (!text) {
      toast('Type a message first', 'bad');
      return;
    }
    const to = String(data.get('to') || 'all');
    const sent = await secretAct('popup', { to, text, style: String(data.get('style') || 'note'), anon: data.get('anon') === 'on' });
    if (sent) {
      form.elements.text.value = '';
      toast(to === 'all' ? 'Sent to everyone' : to === 'tv' ? 'Sent to the TV' : `Sent to ${player(to)?.name ?? 'them'}`, 'good');
    }
  } else if (kind === 'gift') {
    const amount = Number(data.get('amount'));
    const playerId = String(data.get('playerId') || '');
    if (!amount || !playerId) return;
    if (await secretAct('gift', { playerId, amount })) {
      form.elements.amount.value = '';
      toast(`Gave ${player(playerId)?.name ?? 'them'} ${fmt(amount)} chips`, 'good');
    }
  } else if (kind === 'secretpw') {
    const next = String(data.get('next') || '').trim();
    if (next.length < 4 || next.length > 32) {
      toast('Use 4 to 32 characters', 'bad');
      return;
    }
    if (await secretAct('password', { next })) {
      app.secret = next;
      tabSaved.set(SECRET_KEY, next);
      form.reset();
      toast('Password changed', 'good');
    }
  } else if (kind === 'pin') {
    const pin = String(data.get('pin') || '').trim();
    if (!/^\d{4,6}$/.test(pin)) {
      toast('Use 4 to 6 digits', 'bad');
      return;
    }
    if (await act('setPin', { pin })) {
      closeSheet();
      toast('PIN saved. Remember it.', 'good');
    }
  }
}

// ------------------------------------------------------------------ boot

start();
