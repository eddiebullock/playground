// The slot machine on a phone. The server picks where the reels stop; this
// spins them there and keeps the result quiet until they do.

import { $, $$, compact, chipClass, esc, fmt, setText, signed } from './ui.js';
import { symbol } from './symbols.js';
import { CHIP_VALUES } from '/shared/rules.js';
import { CHERRY_PAIR, REELS, SYMBOLS, TRIPLES, lineAt, slotOdds } from '/shared/slots.js';

const STOPS = REELS[0].length;
const FIRST_STOP_MS = 1000;
const NEXT_STOP_MS = 420;
const mod = (n) => ((n % STOPS) + STOPS) % STOPS;

export function slotsUi(ctx) {
  const { app, saved, act, once, buzz, setHtml } = ctx;
  const BET_KEY = 'party-roulette.slot-bet';
  let chosen = Number(saved.get(BET_KEY)) || 5;
  let stops = [0, 8, 16];
  let message = '';
  let tone = 'open';
  /** The last spin, until the table's updates have caught up with it. */
  let pending = null;

  const reels = $$('#reels .reel');
  reels.forEach((el, i) => {
    el.innerHTML = `<div class="reel-strip">${stripHtml(i, stops[i], 0)}</div>`;
  });
  setHtml($('#payTable'), payTable());

  /** The reel from the stop above `to`, down to the stop below where it was `travel` places ago. */
  function stripHtml(i, to, travel) {
    let html = '';
    for (let k = 0; k < travel + 3; k++) html += `<div class="cell-sym">${symbol(REELS[i][mod(to - 1 + k)])}</div>`;
    return html;
  }

  function payTable() {
    const rows = Object.entries(TRIPLES).map(([s, x]) => [symbol(s).repeat(3), x]);
    rows.push([symbol('cherry').repeat(2), CHERRY_PAIR]);
    return rows.map(([icons, x]) => `<div><span>${icons}</span><b>${x}x</b></div>`).join('');
  }

  const limit = () => app.state.settings.slotMaxBet || Infinity;

  /** The bet a spin will use: the chosen chip, or the biggest one that is allowed and affordable. */
  function bet() {
    const top = Math.min(limit(), shownChips());
    if (chosen <= top) return chosen;
    return CHIP_VALUES.filter((v) => v <= top).pop() || 0;
  }

  /** My chips without giving away a spin that is still turning. */
  function shownChips() {
    const { me } = app;
    if (!pending) return me.chips;
    const counted = me.slotPlays >= pending.plays;
    if (pending.stopped && counted) {
      pending = null;
      return me.chips;
    }
    return (counted ? me.chips : pending.chips) - (pending.stopped ? 0 : pending.won);
  }

  function render() {
    const chips = shownChips();
    const now = bet();
    const spinning = Boolean(pending && !pending.stopped);
    const allowed = CHIP_VALUES.filter((v) => v <= limit());
    setHtml($('#slotTray'), allowed.map((v) => `<button type="button" class="chip ${chipClass(v)}${v === now ? ' on' : ''}"
      data-bet="${v}" ${v > chips || spinning ? 'disabled' : ''} aria-label="Bet ${v}">${compact(v)}</button>`).join(''));
    const button = $('#spinBtn');
    button.disabled = spinning;
    setText(button, spinning ? 'Good luck' : now ? `Spin for ${fmt(now)}` : 'Buy chips to spin');
  }

  function strip() {
    const net = app.state.leaderboard.find((r) => r.id === app.me.profile)?.slots || 0;
    const quiet = pending && !pending.stopped;
    return { tone, main: message || 'Pick a bet and spin', side: quiet || !app.me.slotPlays ? '' : `Slots tonight: ${signed(net)}` };
  }

  async function spin() {
    if (pending && !pending.stopped) return;
    const amount = bet();
    if (!amount) {
      ctx.openSheet('buy');
      return;
    }
    const res = await act('slotSpin', { bet: amount });
    if (!res) return;
    pending = { plays: res.plays, chips: res.chips, won: res.won, stopped: false };
    message = 'Spinning';
    tone = 'open';
    $('#resultPop').hidden = true;
    for (const el of $$('#reels .hit')) el.classList.remove('hit');
    ctx.render();
    buzz(12);
    await turn(res.stops);
    stops = res.stops;
    pending.stopped = true;
    showResult(res);
    ctx.render();
  }

  async function turn(next) {
    const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;
    const runs = reels.map((el, i) => {
      let travel = mod(stops[i] - next[i]);
      if (!calm) while (travel < 16 + i * 9) travel += STOPS;
      const inner = el.firstElementChild;
      inner.innerHTML = stripHtml(i, next[i], travel);
      const cell = el.clientHeight / 3;
      const duration = calm ? 200 : FIRST_STOP_MS + i * NEXT_STOP_MS;
      const run = inner.animate(
        [{ transform: `translateY(${-travel * cell}px)` }, { transform: 'translateY(0)' }],
        { duration, easing: 'cubic-bezier(0.25, 0.55, 0.25, 1)', fill: 'backwards' },
      );
      return run.finished.then(() => buzz(6), () => {});
    });
    // A phone that locks mid-spin pauses animations, so do not wait for ever.
    const longest = FIRST_STOP_MS + 2 * NEXT_STOP_MS + 600;
    await Promise.race([Promise.all(runs), new Promise((r) => setTimeout(r, longest))]);
  }

  function showResult(res) {
    if (!res.won) {
      message = 'No win this time';
      tone = 'open';
      return;
    }
    const line = lineAt(res.stops);
    const triple = line.every((s) => s === line[0]);
    message = `${triple ? `Three ${SYMBOLS[line[0]].toLowerCase()}` : 'Two cherries'}: won ${fmt(res.won)}`;
    tone = 'won';
    line.forEach((s, i) => {
      if (triple || s === 'cherry') reels[i].querySelectorAll('.cell-sym')[1].classList.add('hit');
    });
    buzz(triple ? [40, 60, 40, 60, 80] : 40);
    if (triple && TRIPLES[line[0]] >= TRIPLES.bell) {
      ctx.popResult({ won: true, badge: `<span class="pop-sym">${symbol(line[0]).repeat(3)}</span>`, head: `You won ${fmt(res.won)}`, line: `Three ${SYMBOLS[line[0]].toLowerCase()} on a ${fmt(res.bet)} chip spin` });
    }
  }

  $('#slotTray').addEventListener('click', (e) => {
    const b = e.target.closest('[data-bet]');
    if (!b || b.disabled) return;
    chosen = Number(b.dataset.bet);
    saved.set(BET_KEY, String(chosen));
    render();
  });
  $('#spinBtn').addEventListener('click', () => once('spin', spin));

  return {
    render,
    strip,
    shownChips,
    rules() {
      const odds = slotOdds();
      const rows = Object.entries(TRIPLES).map(([s, x]) => [`Three ${SYMBOLS[s].toLowerCase()}`, symbol(s).repeat(3), x]);
      rows.push(['Two cherries', symbol('cherry').repeat(2), CHERRY_PAIR]);
      const most = app.state.settings.slotMaxBet;
      return `<h2>Slots</h2>
        <ol class="rules-steps">
          <li><b>Pick a bet.</b> Tap a chip: that is what each spin costs.${most ? ` The most is ${fmt(most)}.` : ''}</li>
          <li><b>Spin.</b> Only the middle line counts.</li>
          <li><b>Win.</b> A winning line pays your bet times the number below. Anything else, the house keeps the bet.</li>
        </ol>
        <table class="payouts">${rows.map(([name, icons, x]) => `<tr><td><b>${esc(name)}</b><br><span class="pay-icons">${icons}</span></td><td>${x} times</td></tr>`).join('')}</table>
        <p class="lead" style="margin-top:14px">It uses the same chips as the tables. About ${Math.round(odds.hitRate * 100)} spins in 100 pay something, and over time the machine pays back ${(odds.returned * 100).toFixed(1)}% of what goes in.</p>
        <button class="btn primary big" type="button" data-s="close">Got it</button>`;
    },
  };
}
