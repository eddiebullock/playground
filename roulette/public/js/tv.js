// The TV: the wheel, everyone's chips on the layout, the players, the last
// numbers and the join code. It only watches; all play happens on phones.

import { connect, serverNow } from './client.js';
import { Board } from './board.js';
import { WheelView } from './wheel.js';
import { Sound } from './sound.js';
import { $, esc, fmt, clockText, setText } from './ui.js';
import { WHEELS, colorOf, labelOf, spokenResult } from '/shared/rules.js';

const stage = $('#stage');
const wheel = new WheelView($('#wheel'));
const board = new Board($('#board'));
const sound = new Sound();

let state = null;
let soundOn = false;
let shown = { phase: null, round: null };
const cued = { roll: null, result: null };

const safeColor = (c) => (/^#[0-9a-f]{6}$/i.test(c) ? c : '#cccccc');

function fit() {
  const s = Math.min(innerWidth / 1920, innerHeight / 1080);
  stage.style.transform = `translate(-50%, -50%) scale(${s})`;
  wheel.resize(712 * s * (window.devicePixelRatio || 1));
}
addEventListener('resize', fit);
fit();

connect(null, {
  tv: true,
  onPopup: (popup) => showPopup(popup),
  onMessage(msg) {
    state = msg.state;
    wheel.setType(state.settings.wheel);
    board.setWheel(state.settings.wheel);
    wheel.update(state.round, state.history);
    renderAll();
  },
  onStatus(ok) {
    $('#offline').hidden = ok;
  },
});

/** What the room should see right now, which can run ahead of the last update. */
function displayPhase(now) {
  const r = state.round;
  if (r.phase === 'betting') return 'open';
  if (r.phase === 'spinning') {
    if (r.result != null && r.landAt && now >= r.landAt) return 'landed';
    return now < r.betsCloseAt ? 'last' : 'closed';
  }
  return 'landed';
}

function croupier() {
  return state.players.find((p) => p.id === state.croupierId) || null;
}

function renderAll() {
  const phase = displayPhase(serverNow());
  renderHeader();
  renderBoard(phase);
  renderRoster(phase);
  renderHistory();
  renderTicker();
  renderJoin();
  resultCues(phase);
  $('#gate').hidden = soundOn || !(state.settings.sounds || state.settings.voice);
}

function renderHeader() {
  const st = state.settings;
  setText($('#tableName'), st.tableName);
  document.title = st.tableName;
  const w = WHEELS[st.wheel];
  setText($('#wheelKind'), `${w.name} wheel · ${w.detail}`);
  const c = croupier();
  const waiting = state.requests.length;
  let html;
  if (c) {
    const away = !c.online && !c.managed;
    html = `<div class="label">Croupier</div>
      <div class="name"><span class="dot" style="--pc:${safeColor(c.color)}"></span>${esc(c.name)}</div>
      ${away ? '<div class="away">away from their phone</div>' : ''}
      ${waiting ? `<div class="requests">${waiting} waiting for ${esc(c.name)}</div>` : ''}`;
  } else {
    const named = st.croupierName;
    html = `<div class="label">Croupier</div>
      <div class="name">Auto dealer</div>
      <div class="away" style="color:var(--muted)">${named ? `${esc(named)} can take over in the phone menu` : 'Croupier mode is in the phone menu'}</div>`;
  }
  const dealer = $('#dealer');
  if (dealer.dataset.html !== html) {
    dealer.dataset.html = html;
    dealer.innerHTML = html;
  }
}

function renderBoard(phase) {
  const colors = new Map(state.players.map((p) => [p.id, safeColor(p.color)]));
  const stacks = new Map();
  for (const [pid, bets] of Object.entries(state.round.bets)) {
    for (const [key, amount] of Object.entries(bets)) {
      let s = stacks.get(key);
      if (!s) {
        s = { total: 0, colors: [] };
        stacks.set(key, s);
      }
      s.total += amount;
      s.colors.push([colors.get(pid) || '#9aa5a0', amount]);
    }
  }
  board.setChips(stacks);
  board.markResult(phase === 'landed' ? state.round.result : null);
}

function renderRoster(phase) {
  const roster = $('#roster');
  const players = state.players;
  const n = players.length;
  const cols = n <= 4 ? 2 : n <= 9 ? 3 : n <= 16 ? 4 : 5;
  const rows = Math.max(1, Math.ceil(n / cols));
  const rowHeight = Math.min(92, Math.floor((300 - (rows - 1) * 12) / rows));
  roster.style.setProperty('--cols', cols);
  roster.style.setProperty('--row', `${rowHeight}px`);
  roster.classList.toggle('dense', n > 9);
  roster.classList.toggle('tight', n > 16);
  const landed = phase === 'landed';
  const payouts = (landed && state.round.payouts) || {};
  const buying = new Map(state.requests.filter((q) => q.type === 'buy').map((q) => [q.playerId, q.amount]));
  const leaving = new Set(state.requests.filter((q) => q.type === 'cashout').map((q) => q.playerId));
  let html = '';
  for (const p of players) {
    const pay = payouts[p.id];
    let line;
    let cls = '';
    if (pay) {
      if (pay.net > 0) {
        line = `+${fmt(pay.net)} this spin`;
        cls = 'won';
      } else if (pay.net === 0) {
        line = 'broke even';
      } else {
        line = `−${fmt(-pay.net)} this spin`;
        cls = 'lost';
      }
    } else if (leaving.has(p.id)) line = 'cashing out';
    else if (buying.has(p.id)) line = `asking for ${fmt(buying.get(p.id))} chips`;
    else if (p.bet) line = `${fmt(p.bet)} on the table`;
    else if (!p.chips) line = 'needs chips';
    else if (!p.online && !p.managed) line = 'away';
    else line = 'watching';
    const away = !p.online && !p.managed;
    const tags = [
      p.id === state.croupierId ? '<span class="tag">Croupier</span>' : '',
      p.bot ? '<span class="tag soft">Bot</span>' : '',
      p.managed && !p.bot ? '<span class="tag soft">No phone</span>' : '',
    ].join('');
    html += `<div class="pcard ${cls} ${away ? 'away' : ''}" style="--pc:${safeColor(p.color)}">
      <div class="pc-name"><span>${esc(p.name)}</span>${tags}</div>
      <div class="pc-chips">${fmt(p.chips)}</div>
      <div class="pc-line">${esc(line)}</div>
    </div>`;
  }
  if (!n) html = '<div class="roster-empty">Nobody at the table yet</div>';
  if (roster.dataset.html !== html) {
    roster.dataset.html = html;
    roster.innerHTML = html;
  }

  const winners = $('#winners');
  const entries = Object.entries(payouts);
  if (landed && entries.length) {
    const names = new Map(players.map((p) => [p.id, p]));
    const top = entries.filter(([, x]) => x.net > 0).sort((a, b) => b[1].net - a[1].net);
    const w = top.length
      ? top.slice(0, 5).map(([pid, x]) => `<span class="w">${esc(names.get(pid)?.name ?? 'Someone')} <b>+${fmt(x.net)}</b></span>`).join('')
        + (top.length > 5 ? `<span class="w">and ${top.length - 5} more</span>` : '')
      : '<span class="w">No winners this spin. The house takes it.</span>';
    if (winners.dataset.html !== w) {
      winners.dataset.html = w;
      winners.innerHTML = w;
    }
    winners.hidden = false;
  } else {
    winners.hidden = true;
    winners.dataset.html = '';
  }
}

function renderHistory() {
  const recent = state.history.slice(-13).reverse();
  const html = recent.length
    ? recent.map((n) => `<span class="num-ball ${colorOf(n)}">${labelOf(n)}</span>`).join('')
    : '<span class="empty">No spins yet tonight</span>';
  const el = $('#history');
  if (el.dataset.html !== html) {
    el.dataset.html = html;
    el.innerHTML = html;
  }
  const last = state.history.slice(-100);
  let stats = '';
  if (last.length) {
    const count = { red: 0, black: 0, green: 0 };
    const freq = new Map();
    for (const n of last) {
      count[colorOf(n)]++;
      freq.set(n, (freq.get(n) || 0) + 1);
    }
    const pct = (k) => Math.round((count[k] / last.length) * 100);
    const hot = [...freq].filter(([, c]) => c > 1).sort((a, b) => b[1] - a[1]).slice(0, 3).map(([n]) => labelOf(n));
    stats = `<span>Red <b>${pct('red')}%</b></span><span>Black <b>${pct('black')}%</b></span><span>Zero <b>${pct('green')}%</b></span>`
      + (hot.length ? `<span>Hot <b>${hot.join(', ')}</b></span>` : '')
      + `<span>Spins <b>${state.history.length}</b></span>`;
  }
  const s = $('#stats');
  if (s.dataset.html !== stats) {
    s.dataset.html = stats;
    s.innerHTML = stats;
  }
}

function renderTicker() {
  const items = state.log.slice(-5).reverse();
  const html = items.map((e) => {
    const d = new Date(e.at);
    const time = `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
    return `<p><time>${time}</time>${esc(e.text)}</p>`;
  }).join('');
  const el = $('#ticker');
  if (el.dataset.html !== html) {
    el.dataset.html = html;
    el.innerHTML = html;
  }
}

function renderJoin() {
  const url = state.joinUrl.replace(/^https?:\/\//, '');
  setText($('#joinUrl'), url);
  setText($('#attractCroupier'), croupier()?.name || state.settings.croupierName || 'the croupier');
  $('#attract').hidden = state.players.length > 0;
}

function updateStatus(phase, now) {
  const r = state.round;
  const st = state.settings;
  const c = croupier();
  const status = $('#status');
  let tone = phase;
  let main;
  let timer = null;
  let sub;
  if (phase === 'open') {
    main = 'Place your bets';
    if (c) sub = `${c.name} spins when everyone is ready`;
    else if (r.autoSpinAt) {
      timer = r.autoSpinAt - now;
      sub = 'Auto dealer: the wheel spins when the timer runs out';
    } else sub = `Auto dealer: spins ${st.autoSpinSeconds} seconds after the first bet`;
    if (!state.players.length) sub = 'Scan the code to hop on the table';
  } else if (phase === 'last') {
    main = 'Last bets';
    timer = r.betsCloseAt - now;
    sub = 'Quick, the ball is rolling';
  } else if (phase === 'closed') {
    main = 'No more bets';
    sub = 'Good luck';
  } else {
    const n = r.result;
    tone = colorOf(n);
    main = `${labelOf(n)} ${colorOf(n)}`;
    sub = r.nextRoundAt && now < r.nextRoundAt
      ? `Next round in ${clockText(r.nextRoundAt - now)} seconds`
      : 'Next round coming up';
  }
  if (status.dataset.tone !== tone) status.dataset.tone = tone;
  setText($('#statusMain'), main);
  setText($('#statusSub'), sub);
  const t = $('#statusTimer');
  t.hidden = timer == null;
  if (timer != null) setText(t, clockText(timer));
}

function onPhase(phase, before) {
  const r = state.round;
  const fresh = before.phase !== null;
  const badge = $('#resultBadge');
  if (phase === 'landed') {
    const n = r.result;
    badge.className = `result-badge ${colorOf(n)}`;
    setText($('#resultNum'), labelOf(n));
    setText($('#resultCol'), colorOf(n));
    badge.hidden = false;
  } else {
    badge.hidden = true;
  }
  renderBoard(phase);
  renderRoster(phase);
  if (!fresh || !soundOn) return;
  const st = state.settings;
  if (phase === 'open' && before.round !== r.id && state.players.length && st.voice) sound.say('Place your bets.');
  if ((phase === 'last' || phase === 'closed') && cued.roll !== r.id && st.sounds) {
    cued.roll = r.id;
    const land = r.landAt || r.betsCloseAt + state.timing.pathDelayMs + state.timing.pathMs;
    sound.roll(land - serverNow());
  }
  if (phase === 'closed' && st.voice) sound.say('No more bets.');
  if (phase === 'landed') resultCues(phase);
}

/** Say the number and chime for winners, once per round, once payouts are in. */
function resultCues(phase) {
  const r = state.round;
  if (phase !== 'landed' || !soundOn || shown.phase === null || cued.result === r.id) return;
  if (r.phase !== 'result' && Object.keys(r.bets).length) return; // wait for the payouts
  cued.result = r.id;
  const st = state.settings;
  const winners = Object.values(r.payouts || {}).some((x) => x.net > 0);
  if (st.voice) sound.say(spokenResult(r.result));
  if (st.sounds && winners) sound.chime();
}

function frame() {
  requestAnimationFrame(frame);
  if (!state) return;
  const now = serverNow();
  wheel.draw(now);
  const phase = displayPhase(now);
  updateStatus(phase, now);
  if (phase !== shown.phase || state.round.id !== shown.round) {
    const before = shown;
    shown = { phase, round: state.round.id };
    if (before.phase === null) {
      // First paint after loading: no sounds for what already happened.
      cued.roll = state.round.id;
      if (phase === 'landed') cued.result = state.round.id;
    }
    onPhase(phase, before);
  }
}
requestAnimationFrame(frame);

// Sound needs one click or key press; the screen should not go to sleep.
let wakeLock = null;
async function keepAwake() {
  try {
    if ('wakeLock' in navigator && document.visibilityState === 'visible' && !wakeLock) {
      wakeLock = await navigator.wakeLock.request('screen');
      wakeLock.addEventListener('release', () => {
        wakeLock = null;
      });
    }
  } catch {
    // Not allowed yet (needs a click on some browsers); tried again later.
  }
}
document.addEventListener('visibilitychange', keepAwake);
keepAwake();

// Pop-ups from the secret panel: one at a time, each on screen long enough to read.
const popQueue = [];
let popTimer = null;

function showPopup(popup) {
  popQueue.push(popup);
  if (!popTimer) nextPopup();
}

function nextPopup() {
  const el = $('#tvPop');
  const popup = popQueue.shift();
  if (!popup) {
    el.hidden = true;
    popTimer = null;
    return;
  }
  const style = ['alarm', 'party'].includes(popup.style) ? popup.style : 'note';
  el.className = `tv-pop ${style}`;
  el.innerHTML = `${popup.from ? `<div class="from">From ${esc(popup.from)}</div>` : ''}<p>${esc(popup.text)}</p>`;
  el.hidden = false;
  if (soundOn && state && state.settings.sounds) sound.chime();
  if (soundOn && state && state.settings.voice) sound.say(popup.text);
  popTimer = setTimeout(nextPopup, Math.min(14_000, 5000 + popup.text.length * 70));
}

function enableSound() {
  soundOn = sound.unlock();
  $('#gate').hidden = true;
  keepAwake();
}

stage.addEventListener('click', () => {
  if (!soundOn) enableSound();
});

addEventListener('keydown', (e) => {
  const k = e.key.toLowerCase();
  if (k === 'f') {
    if (document.fullscreenElement) document.exitFullscreen();
    else document.documentElement.requestFullscreen().catch(() => {});
  } else if (k === 's' && soundOn) {
    soundOn = false;
    if ('speechSynthesis' in window) speechSynthesis.cancel();
    if (state) $('#gate').hidden = !(state.settings.sounds || state.settings.voice);
    return;
  }
  if (!soundOn) enableSound();
});

// Hide the mouse pointer on the TV when it is not moving.
let idle = null;
addEventListener('mousemove', () => {
  document.body.style.cursor = '';
  clearTimeout(idle);
  idle = setTimeout(() => {
    document.body.style.cursor = 'none';
  }, 2500);
});
