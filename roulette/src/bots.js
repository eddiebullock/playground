// Practice players for `npm run demo`: they buy in and bet every round so you
// can try the table, the TV and the croupier controls on your own.

const NAMES = ['Ava', 'Ben', 'Cleo', 'Dev'];
const AMOUNTS = [1, 5, 5, 10, 10, 10, 25, 25, 50, 100];

function pick(list) {
  return list[Math.floor(Math.random() * list.length)];
}

function botBet(table, id) {
  const p = table.player(id);
  if (!p || !table.betsOpen()) return;
  if (p.chips < 60) table.credit(p, 500);
  const spots = table.spots().list;
  const outside = spots.filter((s) => ['even', 'dozen', 'column'].includes(s.kind));
  const inside = spots.filter((s) => !['even', 'dozen', 'column'].includes(s.kind));
  const count = 1 + Math.floor(Math.random() * 4);
  const placements = [];
  let total = 0;
  for (let i = 0; i < count; i++) {
    const spot = Math.random() < 0.55 ? pick(outside) : pick(inside);
    const amount = pick(AMOUNTS);
    if (total + amount > p.chips) break;
    placements.push([spot.key, amount]);
    total += amount;
  }
  if (!placements.length) return;
  try {
    table.place(p, placements);
    table.changed();
  } catch {
    // The table limit or a closing bet window can refuse a bot; it just sits out.
  }
}

export function startBots(table) {
  const ids = NAMES.map((name) => {
    const found = table.s.players.find((x) => x.bot && x.name === name);
    if (found) return found.id;
    const p = table.createPlayer(name, null, { managed: true, bot: true });
    table.credit(p, 1000);
    return p.id;
  });
  table.changed();
  const timers = new Set();
  const plan = () => {
    for (const id of ids) {
      const t = setTimeout(() => {
        timers.delete(t);
        botBet(table, id);
      }, 1000 + Math.random() * 7000);
      timers.add(t);
    }
  };
  table.on('round', plan);
  plan();
  return () => {
    for (const t of timers) clearTimeout(t);
    table.off('round', plan);
  };
}
