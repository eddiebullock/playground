// Blackjack at a real table: the cards are dealt by hand, and phones keep the
// bets. Shared by the server and the browser: what each result pays.

/** How a hand can finish, in the order the dealer's buttons show them. */
export const OUTCOMES = {
  lose: 'Lose',
  push: 'Push',
  win: 'Win',
  blackjack: 'Blackjack',
};

export const MAX_HANDS = 4;

/** Chips handed back for a hand, stake included. Blackjack pays 3 to 2, rounded down to a whole chip. */
export function handReturn(stake, outcome) {
  if (outcome === 'blackjack') return stake + Math.floor((stake * 3) / 2);
  if (outcome === 'win') return stake * 2;
  if (outcome === 'push') return stake;
  return 0;
}

export const isDoubled = (hand) => hand.stake > hand.base;

/** A blackjack is the first two cards: not after a split, and not on a doubled hand. */
export function outcomesFor(hands, hand) {
  const natural = hands.length === 1 && !isDoubled(hand);
  return Object.keys(OUTCOMES).filter((o) => o !== 'blackjack' || natural);
}
