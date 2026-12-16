// The leaderboard: everyone's winnings tonight across the three games, for a
// spare screen or a phone.

import { connect } from './client.js';
import { keepAwake, toggleFullScreen } from './screen.js';
import { $, esc, fmt, money, setText, signed } from './ui.js';

const GAMES = [['roulette', 'Roulette'], ['blackjack', 'Blackjack'], ['slots', 'Slots']];
const PAGE_MS = 10_000;
const PHONE_ROW = 72;
const MAX_ROW = 108;

const safeColor = (c) => (/^#[0-9a-f]{6}$/i.test(c) ? c : '#cccccc');
const big = matchMedia('(min-width: 900px)');
const rows = new Map(); // one element per person, kept so that overtaking can be animated
let state = null;
let page = 0;

connect(null, {
  onMessage(msg) {
    state = msg.state;
    render();
  },
  onStatus(ok) {
    $('#offline').hidden = ok;
  },
});

function rowHtml(r) {
  const cash = money(r.total, state.settings);
  const tone = r.total > 0 ? 'up' : r.total < 0 ? 'down' : '';
  return `<span class="lb-rank">${r.rank ?? ''}</span>
    <span class="lb-name"><span class="dot" style="--pc:${safeColor(r.color)}"></span><b>${esc(r.name)}</b>${r.here ? '' : '<i>cashed out</i>'}</span>
    <span class="lb-games">${GAMES.map(([g, name]) => `<span data-game="${name}" class="${r[g] ? '' : 'none'}">${signed(r[g])}</span>`).join('')}</span>
    <span class="lb-total ${tone}">${signed(r.total)}${cash && r.total ? `<small>${esc(cash)}</small>` : ''}</span>`;
}

function render() {
  if (!state) return;
  const list = state.leaderboard;
  const title = state.settings.tableName;
  setText($('#sub'), `${title}. Won minus lost tonight, in chips.`);
  $('#empty').hidden = list.length > 0;
  $('#view').hidden = !list.length;

  // A big screen fits everyone if it can, and otherwise turns the page.
  let perPage = list.length;
  let height = PHONE_ROW;
  if (big.matches && list.length) {
    const room = $('#view').clientHeight;
    const minRow = Math.max(44, innerHeight * 0.056); // readable from across the room
    perPage = Math.min(list.length, Math.max(1, Math.floor(room / minRow)));
    height = Math.min(MAX_ROW, Math.floor(room / perPage));
  }
  const pages = Math.max(1, Math.ceil(list.length / Math.max(1, perPage)));
  page %= pages;
  $('.lb').style.setProperty('--row', `${height}px`);
  $('#rows').style.height = `${perPage * height}px`;
  setText($('#pages'), pages > 1 ? `${page * perPage + 1} to ${Math.min(list.length, (page + 1) * perPage)} of ${fmt(list.length)}` : '');

  const gone = new Set(rows.keys());
  list.forEach((r, i) => {
    gone.delete(r.id);
    let row = rows.get(r.id);
    if (!row) {
      const el = document.createElement('li');
      el.className = 'lb-row';
      el.addEventListener('animationend', () => el.classList.remove('changed'));
      row = { el, html: '', total: r.total };
      rows.set(r.id, row);
      $('#rows').append(el);
    }
    const html = rowHtml(r);
    if (row.html !== html) {
      row.html = html;
      row.el.innerHTML = html;
      row.el.dataset.rank = r.rank ?? '';
    }
    if (row.total !== r.total) {
      row.total = r.total;
      row.el.classList.add('changed');
    }
    row.el.classList.toggle('off', Math.floor(i / perPage) !== page);
    row.el.style.transform = `translateY(${(i % perPage) * height}px)`;
  });
  for (const id of gone) {
    rows.get(id).el.remove();
    rows.delete(id);
  }
}

setInterval(() => {
  page += 1;
  render();
}, PAGE_MS);
addEventListener('resize', render);

keepAwake();
document.addEventListener('click', keepAwake);
addEventListener('keydown', (e) => {
  if (e.key.toLowerCase() === 'f' && !e.metaKey && !e.ctrlKey) toggleFullScreen();
});
