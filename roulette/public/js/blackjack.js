// Blackjack on a phone. The cards are real: players put their bets down here,
// and the dealer closes the bets, marks each hand and pays out.

import { $, chipClass, compact, esc, fmt, setText, signed } from './ui.js';
import { CHIP_VALUES } from '/shared/rules.js';
import { MAX_HANDS, OUTCOMES, handReturn, isDoubled, outcomesFor } from '/shared/blackjack.js';

const sum = (values) => values.reduce((a, b) => a + b, 0);
const RESULT = { lose: 'Lost', push: 'Push', win: 'Won', blackjack: 'Blackjack' };

export function blackjackUi(ctx) {
  const { app, act, once, buzz, toast, setHtml, player, safeColor, moneyNote } = ctx;
  let seenPayout; // undefined until the first update, so an old result never pops up

  const bj = () => app.state.blackjack;
  const dealer = () => player(bj().dealerId);
  const isDealer = () => Boolean(app.me) && bj().dealerId === app.me.id;
  const handsOf = (pid) => bj().hands[pid] || [];
  const staked = (pid) => sum(handsOf(pid).map((h) => h.stake));
  const dot = (p) => `<span class="dot" style="--pc:${safeColor(p.color)}"></span>`;
  const chipsText = (n) => `${fmt(n)} ${n === 1 ? 'chip' : 'chips'}`;

  // ------------------------------------------------------------- the player

  function strip() {
    const d = dealer();
    if (app.tab === 'croupier') {
      const hands = Object.values(bj().hands).flat();
      const total = sum(hands.map((h) => h.stake));
      if (bj().phase === 'betting') return { tone: 'open', main: 'Taking bets', side: hands.length ? `${hands.length} in, ${chipsText(total)}` : '' };
      const left = unmarked();
      const net = sum(hands.map((h) => h.stake - handReturn(h.stake, h.outcome)));
      return left
        ? { tone: 'closed', main: 'Cards are out', side: `${left} of ${hands.length} to mark` }
        : { tone: 'open', main: 'Ready to pay out', side: `House: ${signed(net)}` };
    }
    const t = ctx.target();
    const total = staked(t.id);
    const whose = t === app.me ? 'Your bet' : `${t.name}'s bet`;
    const side = total ? `${whose}: ${fmt(total)}` : d ? `Dealer: ${d.name}` : '';
    if (bj().phase === 'playing') return { tone: 'closed', main: 'Cards are out', side };
    return { tone: 'open', main: d ? 'Place your bets' : 'Waiting for a dealer', side };
  }

  function lastHand(pid) {
    const hands = bj().previous && bj().previous.hands[pid];
    if (!hands) return '';
    const net = sum(hands.map((h) => h.returned - h.stake));
    return net > 0 ? `You won ${chipsText(net)} on the last hand` : net < 0 ? `You lost ${chipsText(-net)} on the last hand` : 'You got your bet back on the last hand';
  }

  function betSpot(t) {
    const total = staked(t.id);
    const spot = total
      ? `<span class="chip ${chipClass(total)}">${compact(total)}</span>`
      : `<span class="bj-hint">${t.chips ? 'Tap a chip<br>to bet it' : 'No chips<br>yet'}</span>`;
    const note = total ? `${chipsText(total)}${moneyNote(total)} on your hand` : t === app.me ? lastHand(t.id) : '';
    return `<div class="bj-spot${total ? ' on' : ''}">${spot}</div><p class="bj-note">${esc(note)}</p>`;
  }

  function handCards(t) {
    const hands = handsOf(t.id);
    if (!hands.length) {
      return `<p class="bj-wait">${t === app.me ? 'You are' : `${esc(t.name)} is`} not in this hand. Bets open again when the dealer pays out.</p>`;
    }
    return `<div class="bj-hands">${hands.map((h, i) => {
      const tags = `${isDoubled(h) ? '<span class="tag gold">Doubled</span>' : ''}${h.outcome ? `<span class="tag res-${h.outcome}">${RESULT[h.outcome]}</span>` : ''}`;
      const more = h.base <= t.chips;
      const buttons = h.outcome || isDoubled(h) ? '' : `<div class="grid2">
        <button class="btn" type="button" data-bj="double" data-hand="${i}" ${more ? '' : 'disabled'}>Double</button>
        <button class="btn" type="button" data-bj="split" data-hand="${i}" ${more && hands.length < MAX_HANDS ? '' : 'disabled'}>Split</button></div>`;
      return `<div class="bj-hand"><p><b>${hands.length > 1 ? `Hand ${i + 1}: ` : ''}${chipsText(h.stake)}</b>${tags}</p>${buttons}</div>`;
    }).join('')}</div>
    ${hands.some((h) => !h.outcome && !isDoubled(h)) ? '<p class="bj-note">Tell the dealer when you tap one.</p>' : ''}`;
  }

  function renderTable() {
    const t = ctx.target();
    const playing = bj().phase === 'playing';
    let middle;
    if (isDealer() && t === app.me && !handsOf(t.id).length) {
      middle = '<p class="bj-wait">You are dealing, so you do not bet. To bet for someone without a phone, open the Dealer tab and tap their name.</p>';
    } else {
      middle = playing ? handCards(t) : betSpot(t);
    }
    setHtml($('#bjMiddle'), middle);

    const others = Object.keys(bj().hands).filter((pid) => pid !== t.id).map((pid) => [player(pid), staked(pid)]).filter(([p]) => p);
    setHtml($('#bjSeats'), others.length
      ? others.map(([p, total]) => `<span class="bj-seat">${dot(p)}${esc(p.name)} <b>${fmt(total)}</b></span>`).join('')
      : `<span class="muted">${playing ? 'Nobody else is in this hand.' : 'Nobody else has bet yet.'}</span>`);

    const canBet = !playing && !(isDealer() && t === app.me);
    setHtml($('#bjTray'), CHIP_VALUES.map((v) => `<button type="button" class="chip ${chipClass(v)}"
      data-add="${v}" ${!canBet || v > t.chips ? 'disabled' : ''} aria-label="Bet ${v} more">${compact(v)}</button>`).join(''));
    const total = staked(t.id);
    const last = bj().lastBets[t.id] || 0;
    $('#bjClear').disabled = !canBet || !total;
    $('#bjRepeat').disabled = !canBet || last <= total || last - total > t.chips;
    setText($('#bjRepeat'), last ? `Same again: ${fmt(last)}` : 'Same again');
  }

  const forWho = () => ({ for: app.actingFor || undefined });

  $('#bjPane').addEventListener('click', (e) => {
    const chip = e.target.closest('[data-add]');
    if (chip && !chip.disabled) {
      once('bj:add', async () => {
        if (await act('bjBet', { amount: Number(chip.dataset.add), ...forWho() })) buzz(8);
      });
      return;
    }
    const b = e.target.closest('[data-bj]');
    if (!b || b.disabled) return;
    const what = b.dataset.bj;
    if (what === 'clear') once('bj:clear', () => act('bjClear', forWho()));
    else if (what === 'repeat') once('bj:repeat', () => act('bjRepeat', forWho()));
    else if (what === 'rules') ctx.openSheet('rules');
    else confirmMore(what, ctx.target(), Number(b.dataset.hand));
  });

  /** Doubling and splitting put more chips down, so check the tap was meant. */
  function confirmMore(what, t, index) {
    const hand = handsOf(t.id)[index];
    if (!hand) return;
    const id = t.id;
    ctx.openSheet('confirm', {
      title: what === 'double' ? 'Double down?' : 'Split the pair?',
      text: what === 'double'
        ? `This puts another ${chipsText(hand.base)} on the hand, for one more card.`
        : `This puts another ${chipsText(hand.base)} down and plays the two cards as two hands.`,
      label: what === 'double' ? `Double to ${fmt(hand.stake + hand.base)}` : `Split for ${fmt(hand.base)} more`,
      gold: true,
      run: async () => {
        if (await act(what === 'double' ? 'bjDouble' : 'bjSplit', { hand: index, for: id })) buzz(12);
      },
    });
  }

  // ------------------------------------------------------------- the dealer

  function dealerHands() {
    const s = bj();
    const rows = Object.entries(s.hands).map(([pid, hands]) => {
      const p = player(pid);
      if (!p) return '';
      return hands.map((h, i) => {
        const tags = `${hands.length > 1 ? `<span class="tag">Hand ${i + 1}</span>` : ''}${isDoubled(h) ? '<span class="tag gold">Doubled</span>' : ''}`;
        const allowed = outcomesFor(hands, h);
        const head = `${dot(p)}<span class="grow"><b>${esc(p.name)}</b>${tags}</span><span class="amt">${fmt(h.stake)}</span>`;
        if (s.phase === 'betting') return `<div class="bj-row"><div class="bj-who">${head}</div></div>`;
        return `<div class="bj-row"><button class="bj-who" type="button" data-d="hand" data-id="${esc(pid)}" data-hand="${i}">${head}<span class="bj-more">More</span></button>
          <div class="bj-marks">${Object.entries(OUTCOMES).map(([o, name]) => `<button type="button" class="mark res-${o}${h.outcome === o ? ' on' : ''}"
            data-d="mark" data-id="${esc(pid)}" data-hand="${i}" data-outcome="${o}" ${allowed.includes(o) ? '' : 'disabled'} aria-pressed="${h.outcome === o}">${name}</button>`).join('')}</div></div>`;
      }).join('');
    });
    return rows.join('');
  }

  /** Hands still without a mark. */
  const unmarked = () => Object.values(bj().hands).flat().filter((h) => !h.outcome).length;

  /** The way back from a slip, under the list of hands. */
  function dealerUndo() {
    const s = bj();
    if (s.phase === 'betting') return s.previous ? '<button class="btn small" type="button" data-d="reopen">Fix the last payout</button>' : '';
    const untouched = Object.values(s.hands).every((hands) => hands.length === 1 && !isDoubled(hands[0]) && !hands[0].outcome);
    return untouched
      ? '<button class="btn small" type="button" data-d="undeal">Open the bets again</button>'
      : '<button class="btn small" type="button" data-d="refund">Misdeal: return every bet</button>';
  }

  /** The next step, always in reach at the bottom of the screen. */
  function dealerNext() {
    const s = bj();
    if (s.phase === 'betting') {
      const n = Object.keys(s.hands).length;
      return `<button class="btn primary huge" type="button" data-d="deal" ${n ? '' : 'disabled'}>${n ? 'Deal' : 'Waiting for bets'}</button>`;
    }
    const left = unmarked();
    if (!left) return '<button class="btn primary huge" type="button" data-d="settle">Pay out</button>';
    const all = left === Object.values(s.hands).flat().length;
    const they = (verb) => (all ? `everyone ${verb}s` : left === 1 ? `the last one ${verb}s` : `the other ${left} ${verb}`);
    return `<div class="grid2"><button class="btn danger" type="button" data-d="rest" data-outcome="lose">Dealer wins<small>${they('lose')}</small></button>
      <button class="btn ok" type="button" data-d="rest" data-outcome="win">Dealer bust<small>${they('win')}</small></button></div>`;
  }

  let dealtPhase = null;

  function renderDealer() {
    const s = bj();
    // Separate blocks, so news from the other games never redraws a button under a thumb.
    const undo = dealerUndo();
    setHtml($('#dealHands'), `<h3>Hand ${s.round}<small>${s.phase === 'playing' ? 'tap how each one finished' : 'bets so far'}</small></h3>
      ${dealerHands() || '<p class="muted">No bets yet. Players tap their chips to bet.</p>'}${undo ? `<div class="bj-undo">${undo}</div>` : ''}`);
    setHtml($('#dealFoot'), dealerNext());
    const requests = ctx.requestsCard();
    $('#dealRequests').hidden = !requests;
    setHtml($('#dealRequests'), requests);
    setHtml($('#dealPlayers'), ctx.playersCard());
    if (dealtPhase !== s.phase) {
      dealtPhase = s.phase;
      $('#dealScroll').scrollTop = 0;
    }
  }

  $('#dealerPane').addEventListener('click', (e) => {
    const b = e.target.closest('[data-d]');
    if (!b || b.disabled) return;
    const { d, id, hand, outcome } = b.dataset;
    once(`d:${d}:${id || ''}:${hand || ''}`, () => dealerClick(d, { playerId: id, hand: Number(hand), outcome }));
  });

  let markedAt = 0;

  async function dealerClick(what, { playerId, hand, outcome }) {
    // Pay out takes the place of the last marking buttons: a double tap must not pay.
    if (what === 'settle' && Date.now() - markedAt < 700) return;
    if (what === 'mark' || what === 'rest') markedAt = Date.now();
    if (what === 'mark') {
      const now = handsOf(playerId)[hand]?.outcome;
      if (await act('bjOutcome', { playerId, hand, outcome: now === outcome ? null : outcome })) buzz(8);
    } else if (what === 'hand') {
      ctx.openSheet('bjHand', { playerId, hand });
    } else if (what === 'rest') {
      await act('bjRest', { outcome });
    } else if (what === 'refund') {
      ctx.openSheet('confirm', {
        title: 'Return every bet?',
        text: 'Every chip on the blackjack table goes back to whoever bet it, and the bets open again.',
        label: 'Return every bet',
        run: () => act('bjRefundAll'),
      });
    } else if (what === 'reopen') {
      ctx.openSheet('confirm', {
        title: 'Fix the last payout?',
        text: 'The last payout is taken back, along with any new bets. Change the marks, then pay out again.',
        label: 'Take the payout back',
        run: () => act('bjReopen'),
      });
    } else if (await act({ deal: 'bjDeal', undeal: 'bjUndeal', settle: 'bjSettle' }[what])) {
      buzz(20);
    }
  }

  const sheets = {
    /** More for one hand: double or split for someone without a phone, or undo one. */
    bjHand({ playerId, hand }) {
      const p = player(playerId);
      const hands = handsOf(playerId);
      const h = hands[hand];
      if (!p || !h || bj().phase !== 'playing') return '<h2>That hand is finished</h2><button class="btn close" type="button" data-s="close">Close</button>';
      const more = h.base <= p.chips && !h.outcome && !isDoubled(h);
      const undo = isDoubled(h) ? 'Undo the double' : hands.length > 1 ? 'Undo the split: remove this hand' : '';
      return `<h2>${dot(p)} ${esc(p.name)}</h2>
        <p class="lead">${hands.length > 1 ? `Hand ${hand + 1}: ` : ''}${chipsText(h.stake)} on the table, ${fmt(p.chips)} left.</p>
        <div class="stack">
          <button class="btn big" type="button" data-s="bj" data-do="bjDouble" ${more ? '' : 'disabled'}>Double for ${fmt(h.base)} more</button>
          <button class="btn big" type="button" data-s="bj" data-do="bjSplit" ${more && hands.length < MAX_HANDS ? '' : 'disabled'}>Split for ${fmt(h.base)} more</button>
          ${undo ? `<button class="btn danger" type="button" data-s="bj" data-do="bjTakeBack">${undo}</button>` : ''}
        </div>
        <button class="btn close" type="button" data-s="close">Close</button>`;
    },
  };

  async function sheetAct(b, { playerId, hand }) {
    if (await act(b.dataset.do, { for: playerId, playerId, hand })) ctx.closeSheet();
  }

  // ---------------------------------------------------------------- results

  /** Tell me how my hand went, once, when the dealer pays out. */
  function announce() {
    const { previous } = bj();
    const at = previous ? previous.paidAt : null;
    const fresh = seenPayout !== undefined && at && at !== seenPayout;
    seenPayout = at;
    const hands = fresh && previous.hands[app.me.id];
    if (!hands) return;
    const stake = sum(hands.map((h) => h.stake));
    const net = sum(hands.map((h) => h.returned)) - stake;
    const natural = hands.some((h) => h.outcome === 'blackjack');
    const head = net > 0 ? `You won ${fmt(net)}` : net === 0 ? 'Push' : 'The dealer wins';
    const line = net > 0
      ? `${fmt(net + stake)} chips back from a ${fmt(stake)} chip bet`
      : net === 0 ? `Your ${fmt(stake)} chips came back` : `You lost ${chipsText(-net)}`;
    if (net > 0) buzz([40, 60, 40, 60, 80]);
    if (app.game !== 'blackjack') toast(`Blackjack: ${net ? signed(net) : 'push'}`, net > 0 ? 'good' : '');
    else ctx.popResult({ won: net > 0, badge: natural ? '<span class="pop-word">Blackjack</span>' : '', head, line });
  }

  return {
    isDealer,
    dealer,
    strip,
    announce,
    sheets,
    sheetAct,
    render() {
      if (app.tab === 'croupier') renderDealer();
      else renderTable();
    },
    rules() {
      const max = app.state.settings.maxBet;
      return `<h2>Blackjack</h2>
        <p class="lead">The cards are real. Your phone is your chips.</p>
        <ol class="rules-steps">
          <li><b>Bet.</b> Tap your chips before the cards come out.${max ? ` The limit is ${fmt(max)} a hand.` : ''} When the dealer deals, bets close.</li>
          <li><b>Get closer to 21 than the dealer</b> without going over. Picture cards count 10, and an ace is 1 or 11.</li>
          <li><b>Hit or stand.</b> Ask for another card, or stay where you are. Go over 21 and you lose straight away.</li>
          <li><b>Get paid.</b> The dealer marks who won and the chips land on your phone.</li>
        </ol>
        <table class="payouts">
          <tr><td><b>Blackjack</b><br><span class="muted">an ace and a 10 as your first two cards</span></td><td>3 to 2</td></tr>
          <tr><td><b>Win</b><br><span class="muted">closer to 21, or the dealer goes over</span></td><td>1 to 1</td></tr>
          <tr><td><b>Push</b><br><span class="muted">level with the dealer</span></td><td>bet back</td></tr>
        </table>
        <p class="lead" style="margin-top:14px"><b>Double</b> puts the same bet down again for exactly one more card. <b>Split</b> turns a pair into two hands, with the same bet on each. Tap the button and tell the dealer. A 3 to 2 payout rounds down to a whole chip, and an ace and a 10 after a split pays 1 to 1.</p>
        <button class="btn primary big" type="button" data-s="close">Got it</button>`;
    },
  };
}
