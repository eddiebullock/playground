#!/usr/bin/env node
// Party Roulette server: serves the TV table, the phone app for roulette,
// blackjack and the slots, and the leaderboard, keeps the game state, and
// pushes every change to all screens with server-sent events.
// No packages to install: Node 18 or newer is all it needs.

import crypto from 'node:crypto';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { Table, GameError } from './src/table.js';
import { Store } from './src/store.js';
import { lanAddresses } from './src/net.js';
import { qrSvg } from './src/qr.js';
import { startBots } from './src/bots.js';

const ROOT = path.dirname(fileURLToPath(import.meta.url));

const TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.json': 'application/json; charset=utf-8',
  '.webmanifest': 'application/manifest+json',
};

const STATIC_ROOTS = [
  ['/shared/', path.join(ROOT, 'shared')],
  ['/', path.join(ROOT, 'public')],
];

const PAGES = {
  '/': 'tv.html',
  '/tv': 'tv.html',
  '/play': 'play.html',
  '/join': 'play.html',
  '/p': 'play.html',
  '/blackjack': 'play.html',
  '/slots': 'play.html',
  '/leaderboard': 'leaderboard.html',
  '/codes': 'codes.html',
};

// Slot wins reach the other screens once the reels have had time to stop, so
// the leaderboard does not give a spin away.
const LAZY_BROADCAST_MS = 2500;

const CSP = [
  "default-src 'self'",
  "img-src 'self' data:",
  "style-src 'self' 'unsafe-inline'",
  "script-src 'self'",
  "connect-src 'self'",
  "base-uri 'none'",
  "frame-ancestors 'none'",
  "form-action 'self'",
].join('; ');

function baseHeaders(type) {
  const headers = {
    'Content-Type': type,
    'Cache-Control': 'no-cache',
    'X-Content-Type-Options': 'nosniff',
    'Referrer-Policy': 'no-referrer',
  };
  if (type.startsWith('text/html')) headers['Content-Security-Policy'] = CSP;
  return headers;
}

function shortPath(file) {
  const rel = path.relative(ROOT, file);
  return rel.startsWith('..') ? file : rel;
}

function sendJson(res, status, body) {
  const text = JSON.stringify(body);
  res.writeHead(status, baseHeaders('application/json; charset=utf-8'));
  res.end(text);
}

function sendText(res, status, text, type = 'text/plain; charset=utf-8') {
  res.writeHead(status, baseHeaders(type));
  res.end(text);
}

function readJson(req, limit = 32 * 1024) {
  return new Promise((resolve, reject) => {
    const tooLarge = () => Object.assign(new Error('Request too large'), { status: 413 });
    let size = 0;
    const chunks = [];
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > limit * 32) {
        // Not a phone: someone is streaming junk. Drop the connection.
        reject(tooLarge());
        req.destroy();
        return;
      }
      // Past the limit, keep reading (and discarding) so the answer can be sent.
      if (size <= limit) chunks.push(chunk);
    });
    req.on('end', () => {
      if (size > limit) return reject(tooLarge());
      if (!chunks.length) return resolve({});
      try {
        const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
        resolve(body && typeof body === 'object' && !Array.isArray(body) ? body : {});
      } catch {
        reject(Object.assign(new Error('Bad JSON'), { status: 400 }));
      }
    });
    req.on('error', reject);
  });
}

function sendFile(req, res, file) {
  const ext = path.extname(file);
  const type = TYPES[ext];
  if (!type) return sendText(res, 404, 'Not found');
  fs.readFile(file, (err, data) => {
    if (err) return sendText(res, 404, 'Not found');
    res.writeHead(200, baseHeaders(type));
    res.end(req.method === 'HEAD' ? undefined : data);
  });
}

function staticPath(urlPath) {
  let decoded;
  try {
    decoded = decodeURIComponent(urlPath);
  } catch {
    return null;
  }
  if (decoded.includes('\0')) return null;
  for (const [prefix, dir] of STATIC_ROOTS) {
    if (!decoded.startsWith(prefix)) continue;
    const file = path.resolve(dir, '.' + decoded.slice(prefix.length - 1));
    if (file.startsWith(dir + path.sep)) return file;
    return null;
  }
  return null;
}

export async function startServer(options = {}) {
  const opts = {
    port: 8080,
    host: '0.0.0.0',
    dataDir: path.join(ROOT, 'data'),
    pin: null,
    secret: null,
    url: null,
    demo: false,
    fresh: false,
    persist: true,
    quiet: false,
    timing: undefined,
    portTries: 10,
    ...options,
  };
  const say = opts.quiet ? () => {} : (...a) => console.log(...a);

  const store = opts.persist ? new Store(opts.dataDir) : null;
  let saved = store ? store.load() : null;
  // The secret panel password survives a fresh start, so Joe does not have to learn a new one.
  const keptSecret = saved && typeof saved.secret === 'string' ? saved.secret : null;
  if (saved && opts.fresh) {
    const file = store.archive(saved);
    say(`Started a new night. The last one is saved in ${shortPath(file)}`);
    saved = null;
  }
  const table = new Table({ state: saved, timing: opts.timing });
  if (opts.pin) table.setPin(String(opts.pin));
  if (opts.secret) table.setSecret(String(opts.secret));
  else if (!table.s.secret) table.setSecret(keptSecret || String(crypto.randomInt(1000, 10000)));
  if (store) {
    // Save straight away so a made-up password is the same after a restart.
    store.save(() => table.toJSON(), 0);
    store.flush();
  }

  const clients = new Set();
  let joinUrls = {};
  let leaderboardUrl = '';
  let broadcastTimer = null;
  let broadcastAt = 0;
  let tickTimer = null;

  const snapshot = () => ({ ...table.publicState(), joinUrl: joinUrls.roulette, joinUrls, leaderboardUrl });

  function sendTo(client, stateJson) {
    const p = client.token ? table.playerByToken(client.token) : null;
    const left = !p && client.token ? table.departedByToken(client.token) : null;
    client.res.write(`data: {"you":${p ? JSON.stringify(p.id) : 'null'},"left":${left ? JSON.stringify(left) : 'null'},"state":${stateJson}}\n\n`);
  }

  function broadcast() {
    broadcastTimer = null;
    const stateJson = JSON.stringify(snapshot());
    for (const client of clients) sendTo(client, stateJson);
  }

  function scheduleBroadcast(delayMs = 15) {
    const at = Date.now() + delayMs;
    if (broadcastTimer) {
      if (broadcastAt <= at) return;
      clearTimeout(broadcastTimer);
    }
    broadcastAt = at;
    broadcastTimer = setTimeout(broadcast, delayMs);
  }

  function reschedule() {
    if (tickTimer) clearTimeout(tickTimer);
    tickTimer = null;
    const due = table.nextDeadline();
    if (due == null) return;
    tickTimer = setTimeout(() => {
      tickTimer = null;
      table.tick();
      reschedule();
    }, Math.max(0, due - Date.now()) + 5);
  }

  table.on('change', ({ lazy }) => {
    scheduleBroadcast(lazy ? LAZY_BROADCAST_MS : undefined);
    if (store) store.save(() => table.toJSON());
    reschedule();
  });
  // Pop-ups from the secret panel go to one phone, the TV, or everyone.
  table.on('popup', (popup) => {
    const data = `event: popup\ndata: ${JSON.stringify({ text: popup.text, from: popup.from, style: popup.style })}\n\n`;
    for (const client of clients) {
      if (popup.to === 'all' || (popup.to === 'tv' ? client.tv : client.playerId === popup.to)) client.res.write(data);
    }
  });
  table.on('reset', (old) => {
    if (store) say(`New night started. The last one is saved in ${shortPath(store.archive(old))}`);
  });

  function events(req, res, url) {
    const token = url.searchParams.get('token') || '';
    res.writeHead(200, {
      'Content-Type': 'text/event-stream; charset=utf-8',
      'Cache-Control': 'no-cache, no-transform',
      Connection: 'keep-alive',
      'X-Accel-Buffering': 'no',
    });
    res.write('retry: 2000\n\n');
    req.socket.setNoDelay(true);
    req.socket.setKeepAlive(true, 10_000);
    const player = token ? table.playerByToken(token) : null;
    const client = { res, token, playerId: player ? player.id : null, tv: url.searchParams.get('tv') === '1' };
    clients.add(client);
    if (client.playerId && table.setOnline(client.playerId, true)) scheduleBroadcast();
    sendTo(client, JSON.stringify(snapshot()));
    req.on('close', () => {
      clients.delete(client);
      if (!client.playerId) return;
      const stillHere = [...clients].some((c) => c.playerId === client.playerId);
      if (!stillHere && table.setOnline(client.playerId, false)) scheduleBroadcast();
    });
  }

  function handleGameError(res, err) {
    if (err instanceof GameError) return sendJson(res, 400, { ok: false, error: err.message });
    throw err;
  }

  async function route(req, res) {
    const url = new URL(req.url, 'http://table.local');
    const p = url.pathname;
    if (req.method === 'GET' || req.method === 'HEAD') {
      if (PAGES[p]) return sendFile(req, res, path.join(ROOT, 'public', PAGES[p]));
      if (p === '/events') return events(req, res, url);
      if (p === '/qr.svg') {
        const game = url.searchParams.get('game') || 'roulette';
        if (!Object.hasOwn(joinUrls, game)) return sendText(res, 404, 'Not found');
        return sendText(res, 200, qrSvg(joinUrls[game]), 'image/svg+xml');
      }
      if (p === '/api/state') return sendJson(res, 200, snapshot());
      if (p === '/health') return sendJson(res, 200, { ok: true });
      if (p === '/favicon.ico') {
        res.writeHead(204);
        return res.end();
      }
      const file = staticPath(p);
      if (file) return sendFile(req, res, file);
      return sendText(res, 404, 'Not found');
    }
    if (req.method === 'POST' && (p === '/api/join' || p === '/api/action')) {
      let body;
      try {
        body = await readJson(req);
      } catch (err) {
        if (!req.socket || req.socket.destroyed) return undefined; // dropped as junk
        if (err.status === 413) res.setHeader('Connection', 'close');
        return sendJson(res, err.status || 400, { ok: false, error: err.message });
      }
      if (p === '/api/join') {
        try {
          const out = table.join({ name: body.name, color: body.color, rejoin: body.rejoin === true });
          table.tick();
          return sendJson(res, 200, { ok: true, ...out });
        } catch (err) {
          return handleGameError(res, err);
        }
      }
      const me = table.playerByToken(String(body.token || ''));
      if (!me) {
        return sendJson(res, 401, { ok: false, code: 'not-joined', error: 'You are not at the table. Join again.' });
      }
      try {
        const out = table.act(me.id, body);
        table.tick();
        return sendJson(res, 200, { ok: true, ...out });
      } catch (err) {
        return handleGameError(res, err);
      }
    }
    return sendText(res, 405, 'Method not allowed');
  }

  const server = http.createServer((req, res) => {
    route(req, res).catch((err) => {
      console.error(err);
      if (!res.headersSent) sendJson(res, 500, { ok: false, error: 'Something went wrong on the server.' });
      else res.end();
    });
  });

  const ping = setInterval(() => {
    for (const client of clients) client.res.write('event: ping\ndata: {}\n\n');
  }, 15_000);
  ping.unref();

  const port = await listen(server, opts.port, opts.host, opts.port === 0 ? 1 : opts.portTries);
  const lan = lanAddresses();
  // --url may be the bare address or the join link itself.
  const base = opts.url
    ? opts.url.replace(/\/+$/, '').replace(/\/(play|join|p)$/, '')
    : `http://${lan[0] ? lan[0].address : 'localhost'}:${port}`;
  joinUrls = { roulette: `${base}/play`, blackjack: `${base}/blackjack`, slots: `${base}/slots` };
  leaderboardUrl = `${base}/leaderboard`;

  let stopBots = null;
  if (opts.demo) stopBots = startBots(table);

  table.tick();
  reschedule();

  say('');
  say('  Party Roulette is running.');
  say('');
  say(`  TV (open this on the laptop that is on the TV):  http://localhost:${port}`);
  say(`  Leaderboard (open on any other screen):          ${leaderboardUrl}`);
  say(`  QR codes to print or show, one for each game:    http://localhost:${port}/codes`);
  say('');
  say(`  Phones: roulette   ${joinUrls.roulette}`);
  say(`          blackjack  ${joinUrls.blackjack}`);
  say(`          slots      ${joinUrls.slots}`);
  say('');
  if (!opts.url && lan.length > 1) {
    say(`  Other addresses for this laptop: ${lan.slice(1).map((a) => `${a.address} (${a.name})`).join(', ')}`);
    say('  If phones cannot connect, restart with --url http://<the right address>:' + port);
  }
  if (!lan.length && !opts.url) say('  No Wi-Fi address found: phones will not be able to join until the laptop is on a network.');
  say(`  Croupier PIN: ${table.s.pin ? 'set' : 'none (anyone can be the croupier or the blackjack dealer; set a PIN in the croupier menu or start with --pin 1234)'}`);
  say(`  Secret panel password: ${table.s.secret}  (on a phone: open the menu and tap the word Menu five times)`);
  if (opts.demo) say('  Demo mode: four practice players (Ava, Ben, Cleo, Dev) bet on every game. Deal them some blackjack.');
  if (store) say(`  The table is saved to ${shortPath(store.file)} and survives restarts.`);
  say('  Press Ctrl+C to stop.');
  say('');

  async function close() {
    clearInterval(ping);
    if (tickTimer) clearTimeout(tickTimer);
    if (broadcastTimer) clearTimeout(broadcastTimer);
    if (stopBots) stopBots();
    if (store) {
      store.save(() => table.toJSON(), 0);
      store.flush();
    }
    for (const client of clients) client.res.end();
    clients.clear();
    await new Promise((resolve) => server.close(resolve));
  }

  return { server, table, port, joinUrl: joinUrls.roulette, close };
}

function listen(server, port, host, tries) {
  return new Promise((resolve, reject) => {
    let attempt = 0;
    const tryPort = () => {
      const target = port === 0 ? 0 : port + attempt;
      const onError = (err) => {
        server.off('listening', onListening);
        if (err.code === 'EADDRINUSE' && attempt + 1 < tries) {
          attempt += 1;
          tryPort();
        } else {
          reject(err);
        }
      };
      const onListening = () => {
        server.off('error', onError);
        resolve(server.address().port);
      };
      server.once('error', onError);
      server.once('listening', onListening);
      server.listen(target, host);
    };
    tryPort();
  });
}

function parseArgs(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    const next = () => {
      const value = argv[++i];
      if (value === undefined) throw new Error(`${arg} needs a value`);
      return value;
    };
    if (arg === '--port') out.port = Number(next());
    else if (arg === '--host') out.host = next();
    else if (arg === '--pin') out.pin = next();
    else if (arg === '--secret') out.secret = next();
    else if (arg === '--url') out.url = next();
    else if (arg === '--data') out.dataDir = path.resolve(next());
    else if (arg === '--demo') out.demo = true;
    else if (arg === '--fresh') out.fresh = true;
    else if (arg === '--help' || arg === '-h') out.help = true;
    else throw new Error(`Unknown option: ${arg}`);
  }
  if (out.pin && !/^\d{4,6}$/.test(out.pin)) throw new Error('--pin must be 4 to 6 digits');
  if (out.secret !== undefined && !(out.secret.trim().length >= 4 && out.secret.trim().length <= 32)) {
    throw new Error('--secret must be 4 to 32 characters');
  }
  if (out.secret !== undefined) out.secret = out.secret.trim();
  if (out.port !== undefined && !(Number.isInteger(out.port) && out.port >= 0 && out.port < 65536)) {
    throw new Error('--port must be a port number');
  }
  return out;
}

const HELP = `Party Roulette

  npm start                 start (or resume) the table on port 8080
  npm start -- --fresh      start a new night (the last one is archived in data/nights/)
  npm run demo              practice with four bot players

Options:
  --port 8080     port to listen on (the next free one is used if it is taken)
  --pin 1234      PIN (4-6 digits) needed to be the croupier or the blackjack dealer
  --secret WORD   password for the secret panel (4-32 characters; one is made up if you leave it out)
  --url URL       the address phones should use, if the QR codes show the wrong one
  --data DIR      where the table is saved (default: ./data)
  --fresh         archive the saved table and start a new night
  --demo          add four practice players who bet on every game
`;

const invokedDirectly = process.argv[1] && import.meta.url === pathToFileURL(path.resolve(process.argv[1])).href;
if (invokedDirectly) {
  let args;
  try {
    args = parseArgs(process.argv.slice(2));
  } catch (err) {
    console.error(err.message);
    console.error(HELP);
    process.exit(2);
  }
  if (args.help) {
    console.log(HELP);
    process.exit(0);
  }
  const running = await startServer(args).catch((err) => {
    console.error(err.code === 'EADDRINUSE' ? `Port ${args.port || 8080} and the next few are in use. Try --port 9000.` : err);
    process.exit(1);
  });
  const stop = async () => {
    console.log('\nSaving the table and stopping.');
    await running.close();
    process.exit(0);
  };
  process.on('SIGINT', stop);
  process.on('SIGTERM', stop);
}
