import test from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { startServer } from '../server.js';

function request(port, method, urlPath, body = null, rawBody = null) {
  return new Promise((resolve, reject) => {
    const data = rawBody ?? (body ? JSON.stringify(body) : null);
    const req = http.request({
      host: '127.0.0.1',
      port,
      method,
      path: urlPath,
      headers: data ? { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(data) } : {},
    }, (res) => {
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => {
        const text = Buffer.concat(chunks).toString('utf8');
        let json = null;
        try { json = JSON.parse(text); } catch { /* not JSON */ }
        resolve({ status: res.statusCode, headers: res.headers, text, json });
      });
    });
    req.on('error', reject);
    if (data) req.write(data);
    req.end();
  });
}

// A live event stream, like a phone or the TV keeps open. Pop-ups arrive as
// { popup: { text, from, style } }.
function listen(port, token = '', { tv = false } = {}) {
  const messages = [];
  const waiters = [];
  let buffer = '';
  const query = token ? `?token=${encodeURIComponent(token)}` : tv ? '?tv=1' : '';
  const req = http.get({ host: '127.0.0.1', port, path: `/events${query}` }, (res) => {
    res.setEncoding('utf8');
    res.on('data', (chunk) => {
      buffer += chunk;
      let cut;
      while ((cut = buffer.indexOf('\n\n')) >= 0) {
        const block = buffer.slice(0, cut);
        buffer = buffer.slice(cut + 2);
        const line = block.split('\n').find((l) => l.startsWith('data: '));
        if (!line || block.includes('event: ping')) continue;
        const data = JSON.parse(line.slice(6));
        const msg = block.includes('event: popup') ? { popup: data } : data;
        messages.push(msg);
        for (const w of [...waiters]) {
          if (w.test(msg)) {
            waiters.splice(waiters.indexOf(w), 1);
            w.resolve(msg);
          }
        }
      }
    });
  });
  req.on('error', () => {});
  return {
    messages,
    next(test, timeoutMs = 4000) {
      const found = messages.find(test);
      if (found) return Promise.resolve(found);
      return new Promise((resolve, reject) => {
        const w = { test, resolve };
        waiters.push(w);
        setTimeout(() => {
          const i = waiters.indexOf(w);
          if (i >= 0) {
            waiters.splice(i, 1);
            reject(new Error('timed out waiting for an update'));
          }
        }, timeoutMs).unref();
      });
    },
    close() { req.destroy(); },
  };
}

test('a night at the table over HTTP', { timeout: 20_000 }, async (t) => {
  const running = await startServer({
    port: 0,
    host: '127.0.0.1',
    persist: false,
    quiet: true,
    url: 'http://party.test:8080',
    timing: { pathDelayMs: 20, pathMs: 60 },
  });
  const { port } = running;
  const streams = [];
  t.after(async () => {
    for (const s of streams) s.close();
    await running.close();
  });
  const api = (body) => request(port, 'POST', '/api/action', body);

  await t.test('pages and files', async () => {
    const tv = await request(port, 'GET', '/');
    assert.equal(tv.status, 200);
    assert.match(tv.headers['content-type'], /text\/html/);
    assert.match(tv.text, /Party Roulette/);
    assert.ok(tv.headers['content-security-policy']);
    const phone = await request(port, 'GET', '/play');
    assert.equal(phone.status, 200);
    assert.match(phone.text, /play\.js/);
    const rules = await request(port, 'GET', '/shared/rules.js');
    assert.equal(rules.status, 200);
    assert.match(rules.headers['content-type'], /javascript/);
    const qr = await request(port, 'GET', '/qr.svg');
    assert.match(qr.headers['content-type'], /image\/svg\+xml/);
    assert.match(qr.text, /^<svg /);
    for (const page of ['/blackjack', '/slots']) assert.match((await request(port, 'GET', page)).text, /play\.js/);
    assert.match((await request(port, 'GET', '/leaderboard')).text, /leaderboard\.js/);
    assert.match((await request(port, 'GET', '/codes')).text, /codes\.js/);
    const codes = await Promise.all(['roulette', 'blackjack', 'slots'].map((g) => request(port, 'GET', `/qr.svg?game=${g}`)));
    assert.equal(codes[0].text, qr.text);
    assert.equal(new Set(codes.map((c) => c.text)).size, 3);
    for (const g of ['poker', 'constructor']) assert.equal((await request(port, 'GET', `/qr.svg?game=${g}`)).status, 404);
    assert.equal((await request(port, 'GET', '/favicon.ico')).status, 204);
    assert.equal((await request(port, 'GET', '/nope.js')).status, 404);
    assert.equal((await request(port, 'DELETE', '/api/action')).status, 405);
  });

  await t.test('files outside the public folder stay private', async () => {
    for (const p of ['/js/../../server.js', '/%2e%2e/server.js', '/shared/../server.js', '/..%2fserver.js', '/js/%2e%2e/%2e%2e/package.json']) {
      const res = await request(port, 'GET', p);
      assert.notEqual(res.status, 200, p);
      assert.ok(!res.text.includes('startServer'), p);
    }
  });

  await t.test('state carries the join link', async () => {
    const res = await request(port, 'GET', '/api/state');
    assert.equal(res.json.joinUrl, 'http://party.test:8080/play');
    assert.deepEqual(res.json.joinUrls, {
      roulette: 'http://party.test:8080/play',
      blackjack: 'http://party.test:8080/blackjack',
      slots: 'http://party.test:8080/slots',
    });
    assert.equal(res.json.leaderboardUrl, 'http://party.test:8080/leaderboard');
    assert.deepEqual(res.json.players, []);
    assert.equal(res.json.round.phase, 'betting');
  });

  const tv = listen(port);
  streams.push(tv);
  let alex;
  let sam;

  await t.test('phones join and see themselves', async () => {
    const a = await request(port, 'POST', '/api/join', { name: 'Alex', color: '#4CC9F0' });
    assert.equal(a.status, 200);
    assert.ok(a.json.token);
    alex = { token: a.json.token, id: a.json.playerId, stream: listen(port, a.json.token) };
    streams.push(alex.stream);
    const first = await alex.stream.next((m) => m.you === alex.id);
    assert.equal(first.state.players[0].name, 'Alex');
    await tv.next((m) => m.state.players.some((p) => p.name === 'Alex' && p.online));

    const s = await request(port, 'POST', '/api/join', { name: 'Sam' });
    sam = { token: s.json.token, id: s.json.playerId, stream: listen(port, s.json.token) };
    streams.push(sam.stream);
    await sam.stream.next((m) => m.you === sam.id);

    const again = await request(port, 'POST', '/api/join', { name: 'alex' });
    assert.equal(again.status, 400);
    assert.match(again.json.error, /already playing/);
  });

  await t.test('bad requests are turned away', async () => {
    const stranger = await api({ token: 'not-a-token', type: 'buy', amount: 100 });
    assert.equal(stranger.status, 401);
    assert.equal(stranger.json.code, 'not-joined');
    const broken = await request(port, 'POST', '/api/action', null, '{"token": ');
    assert.equal(broken.status, 400);
    const huge = await request(port, 'POST', '/api/action', null, JSON.stringify({ token: alex.token, pad: 'x'.repeat(40_000) }));
    assert.equal(huge.status, 413);
    // Megabytes of junk are not read to the end: the connection is dropped.
    await assert.rejects(request(port, 'POST', '/api/action', null, 'x'.repeat(2_000_000)));
    const unknown = await api({ token: alex.token, type: 'teleport' });
    assert.equal(unknown.status, 400);
    assert.match(unknown.json.error, /Unknown action/);
  });

  await t.test('a croupier runs a round', async () => {
    const become = await api({ token: sam.token, type: 'becomeCroupier' });
    assert.equal(become.status, 200);
    await api({ token: sam.token, type: 'settings', settings: { lastBetsSeconds: 0, resultSeconds: 3 } });

    const ask = await api({ token: alex.token, type: 'buy', amount: 500 });
    assert.equal(ask.json.pending, true);
    const withRequest = await sam.stream.next((m) => m.state.requests.length === 1);
    const q = withRequest.state.requests[0];
    assert.equal(q.playerId, alex.id);
    const approved = await api({ token: sam.token, type: 'approve', id: q.id });
    assert.equal(approved.status, 200);
    await alex.stream.next((m) => m.state.players.find((p) => p.id === alex.id)?.chips === 500);

    assert.equal((await api({ token: alex.token, type: 'bet', key: 'red', amount: 100 })).status, 200);
    assert.equal((await api({ token: alex.token, type: 'bet', key: 'straight:17', amount: 50 })).status, 200);
    const notYours = await api({ token: alex.token, type: 'spin' });
    assert.equal(notYours.status, 400);
    assert.match(notYours.json.error, /Only the croupier/);

    assert.equal((await api({ token: sam.token, type: 'spin' })).status, 200);
    const landed = await tv.next((m) => m.state.round.phase === 'result', 5000);
    const n = landed.state.round.result;
    assert.ok(Number.isInteger(n) && n >= 0 && n <= 36);
    const red = new Set([1, 3, 5, 7, 9, 12, 14, 16, 18, 19, 21, 23, 25, 27, 30, 32, 34, 36]);
    const expected = 350 + (red.has(n) ? 200 : 0) + (n === 17 ? 1800 : 0);
    assert.equal(landed.state.players.find((p) => p.id === alex.id).chips, expected);
    assert.equal(landed.state.history.at(-1), n);
    assert.equal(landed.state.bank.houseNet, 500 - expected);

    assert.equal((await api({ token: sam.token, type: 'nextRound' })).status, 200);
    await tv.next((m) => m.state.round.id === 2 && m.state.round.phase === 'betting');
  });

  await t.test('cashing out ends the phone session cleanly', async () => {
    const out = await api({ token: alex.token, type: 'cashout' });
    assert.equal(out.json.pending, true);
    const withRequest = await sam.stream.next((m) => m.state.requests.some((r) => r.type === 'cashout'));
    const q = withRequest.state.requests.find((r) => r.type === 'cashout');
    const paid = await api({ token: sam.token, type: 'approve', id: q.id });
    assert.equal(paid.json.summary.boughtIn, 500);
    const gone = await alex.stream.next((m) => m.you === null && m.left);
    assert.equal(gone.left.name, 'Alex');
    const after = await api({ token: alex.token, type: 'buy', amount: 100 });
    assert.equal(after.status, 401);
  });

  await t.test('closing a phone marks the player away', async () => {
    sam.stream.close();
    await tv.next((m) => m.state.players.some((p) => p.id === sam.id && !p.online));
  });
});

test('the table is saved and restored between runs', { timeout: 20_000 }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'roulette-test-'));
  try {
    const first = await startServer({ port: 0, host: '127.0.0.1', dataDir: dir, quiet: true });
    const joined = await request(first.port, 'POST', '/api/join', { name: 'Robin' });
    await request(first.port, 'POST', '/api/action', { token: joined.json.token, type: 'buy', amount: 250 });
    await first.close();
    assert.ok(fs.existsSync(path.join(dir, 'table.json')));

    const second = await startServer({ port: 0, host: '127.0.0.1', dataDir: dir, quiet: true });
    try {
      const state = await request(second.port, 'GET', '/api/state');
      assert.equal(state.json.players[0].name, 'Robin');
      assert.equal(state.json.players[0].chips, 250);
      const again = await request(second.port, 'POST', '/api/action', { token: joined.json.token, type: 'buy', amount: 50 });
      assert.equal(again.json.chips, 300, 'the old phone session still works');
    } finally {
      await second.close();
    }

    const fresh = await startServer({ port: 0, host: '127.0.0.1', dataDir: dir, quiet: true, fresh: true });
    try {
      const state = await request(fresh.port, 'GET', '/api/state');
      assert.deepEqual(state.json.players, []);
      assert.equal(fs.readdirSync(path.join(dir, 'nights')).length, 1);
    } finally {
      await fresh.close();
    }

    fs.writeFileSync(path.join(dir, 'table.json'), '{"players": [');
    const warn = console.warn;
    console.warn = () => {};
    try {
      const damaged = await startServer({ port: 0, host: '127.0.0.1', dataDir: dir, quiet: true });
      const state = await request(damaged.port, 'GET', '/api/state');
      assert.deepEqual(state.json.players, []);
      await damaged.close();
    } finally {
      console.warn = warn;
    }
    assert.ok(fs.readdirSync(dir).some((f) => f.startsWith('table.damaged-')));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('pop-ups from the secret panel reach the right screens', { timeout: 20_000 }, async (t) => {
  const running = await startServer({ port: 0, host: '127.0.0.1', persist: false, quiet: true, secret: 'badman' });
  const { port } = running;
  const streams = [];
  t.after(async () => {
    for (const s of streams) s.close();
    await running.close();
  });
  const joe = (await request(port, 'POST', '/api/join', { name: 'Joe' })).json;
  const sam = (await request(port, 'POST', '/api/join', { name: 'Sam' })).json;
  const kim = (await request(port, 'POST', '/api/join', { name: 'Kim' })).json;
  const tv = listen(port, '', { tv: true });
  const samPhone = listen(port, sam.token);
  const kimPhone = listen(port, kim.token);
  const lobby = listen(port);
  streams.push(tv, samPhone, kimPhone, lobby);
  for (const s of [tv, samPhone, kimPhone, lobby]) await s.next((m) => m.state);

  const secret = (body) => request(port, 'POST', '/api/action', { token: joe.token, type: 'secret', password: 'badman', ...body });
  const wrong = await request(port, 'POST', '/api/action', { token: joe.token, type: 'secret', op: 'status', password: 'nope' });
  assert.equal(wrong.status, 400);
  assert.match(wrong.json.error, /Wrong password/);

  assert.equal((await secret({ op: 'popup', to: sam.playerId, text: 'Your round, Sam', style: 'party' })).status, 200);
  const toSam = await samPhone.next((m) => m.popup);
  assert.deepEqual(toSam.popup, { text: 'Your round, Sam', from: 'Joe', style: 'party' });

  await secret({ op: 'popup', to: 'tv', text: 'On the big screen', anon: true });
  assert.deepEqual((await tv.next((m) => m.popup)).popup, { text: 'On the big screen', from: null, style: 'note' });

  await secret({ op: 'popup', to: 'all', text: 'Everyone drink', style: 'alarm' });
  for (const s of [tv, samPhone, kimPhone, lobby]) await s.next((m) => m.popup && m.popup.text === 'Everyone drink');
  assert.ok(!kimPhone.messages.some((m) => m.popup && m.popup.text !== 'Everyone drink'), 'Kim only saw the one for everyone');
  assert.ok(!lobby.messages.some((m) => m.popup && m.popup.text === 'On the big screen'), 'a phone on the join screen is not the TV');
  assert.ok(!samPhone.messages.some((m) => m.popup && m.popup.text === 'On the big screen'));

  const state = await request(port, 'GET', '/api/state');
  assert.ok(!state.text.includes('badman'), 'the password stays on the server');
});

test('the secret password is made up once, saved, and can be set', { timeout: 20_000 }, async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'roulette-test-'));
  const saved = () => JSON.parse(fs.readFileSync(path.join(dir, 'table.json'), 'utf8')).secret;
  try {
    const first = await startServer({ port: 0, host: '127.0.0.1', dataDir: dir, quiet: true });
    const made = first.table.s.secret;
    assert.match(made, /^\d{4}$/);
    assert.equal(saved(), made, 'saved straight away');
    await first.close();

    const second = await startServer({ port: 0, host: '127.0.0.1', dataDir: dir, quiet: true, fresh: true });
    assert.equal(second.table.s.secret, made, 'a fresh night keeps the password');
    await second.close();

    const third = await startServer({ port: 0, host: '127.0.0.1', dataDir: dir, quiet: true, secret: 'badman' });
    assert.equal(third.table.s.secret, 'badman');
    await third.close();
    assert.equal(saved(), 'badman');
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test('one phone, three games, one leaderboard over HTTP', { timeout: 20_000 }, async (t) => {
  const running = await startServer({
    port: 0, host: '127.0.0.1', persist: false, quiet: true, url: 'http://party.test:8080/play/',
  });
  const { port } = running;
  const streams = [];
  t.after(async () => {
    for (const s of streams) s.close();
    await running.close();
  });
  const join = async (name) => (await request(port, 'POST', '/api/join', { name })).json.token;
  const act = async (token, type, extra = {}) => (await request(port, 'POST', '/api/action', { token, type, ...extra })).json;

  const ann = await join('Ann');
  const dee = await join('Dee');
  const board = listen(port);
  streams.push(board);
  await act(ann, 'buy', { amount: 500 });
  assert.equal((await act(ann, 'bjDeal')).error, 'Only the blackjack dealer can do that.');
  await act(dee, 'bjTakeSeat');
  await act(ann, 'bjBet', { amount: 100 });
  await act(dee, 'bjDeal');
  await act(dee, 'bjRest', { outcome: 'win' });
  await act(dee, 'bjSettle');
  const paid = await board.next((m) => m.state.leaderboard.some((r) => r.name === 'Ann' && r.blackjack === 100));
  assert.equal(paid.state.leaderboard[0].name, 'Ann');
  assert.equal(paid.state.joinUrl, 'http://party.test:8080/play', 'a join link given as --url still works');

  // The phone gets its spin at once; the other screens wait for the reels.
  const before = board.messages.length;
  const spin = await act(ann, 'slotSpin', { bet: 10 });
  assert.equal(spin.ok, true);
  assert.equal(spin.stops.length, 3);
  assert.equal(spin.chips, 600 - 10 + spin.won);
  await new Promise((resolve) => setTimeout(resolve, 300));
  assert.equal(board.messages.length, before);
  const seen = await board.next((m) => m.state.leaderboard.some((r) => r.name === 'Ann' && r.plays === 2));
  assert.equal(seen.state.leaderboard.find((r) => r.name === 'Ann').slots, spin.won - 10);
  assert.equal((await act(ann, 'constructor')).error, 'Unknown action.');
});
