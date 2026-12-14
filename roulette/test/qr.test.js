import test from 'node:test';
import assert from 'node:assert/strict';
import { encodeQr, qrSvg } from '../src/qr.js';

// An independent reader for the codes we make: it finds the format and version
// information, unmasks, reads the codewords in zigzag order, checks every
// Reed-Solomon block by its syndromes and parses the byte-mode payload.

// Standard alignment pattern centres (ISO/IEC 18004, Annex E).
const ALIGN = {
  1: [], 2: [6, 18], 3: [6, 22], 4: [6, 26], 5: [6, 30], 6: [6, 34],
  7: [6, 22, 38], 8: [6, 24, 42], 9: [6, 26, 46], 10: [6, 28, 50],
};
// [error correction codewords per block, number of blocks] by level and version.
const BLOCKS = {
  L: [null, [7, 1], [10, 1], [15, 1], [20, 1], [26, 1], [18, 2], [20, 2], [24, 2], [30, 2], [18, 4]],
  M: [null, [10, 1], [16, 1], [26, 1], [18, 2], [24, 2], [16, 4], [18, 4], [22, 4], [22, 5], [26, 5]],
  Q: [null, [13, 1], [22, 1], [18, 2], [26, 2], [18, 4], [24, 4], [18, 6], [22, 6], [20, 8], [24, 8]],
  H: [null, [17, 1], [28, 1], [22, 2], [16, 4], [22, 4], [28, 4], [26, 5], [26, 6], [24, 8], [28, 8]],
};
const ECL_BITS = { 1: 'L', 0: 'M', 3: 'Q', 2: 'H' };
const MASKS = [
  (x, y) => (x + y) % 2 === 0,
  (x, y) => y % 2 === 0,
  (x) => x % 3 === 0,
  (x, y) => (x + y) % 3 === 0,
  (x, y) => (Math.floor(x / 3) + Math.floor(y / 2)) % 2 === 0,
  (x, y) => ((x * y) % 2) + ((x * y) % 3) === 0,
  (x, y) => (((x * y) % 2) + ((x * y) % 3)) % 2 === 0,
  (x, y) => (((x + y) % 2) + ((x * y) % 3)) % 2 === 0,
];

function bch(value, bits, poly, polyBits) {
  let rem = value << (polyBits - 1);
  for (let i = bits + polyBits - 2; i >= polyBits - 1; i--) {
    if ((rem >>> i) & 1) rem ^= poly << (i - (polyBits - 1));
  }
  return rem;
}

// GF(256) with the QR polynomial x^8 + x^4 + x^3 + x^2 + 1.
const EXP = new Array(512);
const LOG = new Array(256);
{
  let x = 1;
  for (let i = 0; i < 255; i++) {
    EXP[i] = x;
    LOG[x] = i;
    x <<= 1;
    if (x & 0x100) x ^= 0x11d;
  }
  for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
}
const gfMul = (a, b) => (a && b ? EXP[LOG[a] + LOG[b]] : 0);

function syndromesAreZero(block, eccLen) {
  for (let j = 0; j < eccLen; j++) {
    let acc = 0;
    for (const c of block) acc = gfMul(acc, EXP[j]) ^ c;
    if (acc !== 0) return false;
  }
  return true;
}

function decode(qr) {
  const { size, modules: m } = qr;
  const version = (size - 17) / 4;
  assert.ok(Number.isInteger(version) && version >= 1 && version <= 10, `version ${version}`);

  // Finder patterns at three corners.
  for (const [ox, oy] of [[0, 0], [size - 7, 0], [0, size - 7]]) {
    for (let dy = 0; dy < 7; dy++) {
      for (let dx = 0; dx < 7; dx++) {
        const ring = Math.max(Math.abs(dx - 3), Math.abs(dy - 3));
        assert.equal(m[oy + dy][ox + dx], ring !== 2, 'finder pattern');
      }
    }
  }
  // Timing patterns.
  for (let i = 8; i < size - 8; i++) {
    assert.equal(m[6][i], i % 2 === 0, 'horizontal timing');
    assert.equal(m[i][6], i % 2 === 0, 'vertical timing');
  }
  assert.equal(m[size - 8][8], true, 'dark module');

  // Format information, both copies.
  let f1 = 0;
  let f2 = 0;
  const first = [[8, 0], [8, 1], [8, 2], [8, 3], [8, 4], [8, 5], [8, 7], [8, 8], [7, 8], [5, 8], [4, 8], [3, 8], [2, 8], [1, 8], [0, 8]];
  first.forEach(([x, y], i) => { if (m[y][x]) f1 |= 1 << i; });
  for (let i = 0; i < 8; i++) if (m[8][size - 1 - i]) f2 |= 1 << i;
  for (let i = 8; i < 15; i++) if (m[size - 15 + i][8]) f2 |= 1 << i;
  assert.equal(f1, f2, 'format copies agree');
  const format = f1 ^ 0x5412;
  const fdata = format >>> 10;
  assert.equal(format & 0x3ff, bch(fdata, 5, 0x537, 11), 'format BCH');
  const ecl = ECL_BITS[fdata >>> 3];
  const mask = fdata & 7;

  // Version information (version 7 and up).
  const fn = Array.from({ length: size }, () => new Array(size).fill(false));
  const mark = (x0, y0, w, h) => {
    for (let y = y0; y < y0 + h; y++) for (let x = x0; x < x0 + w; x++) if (x >= 0 && y >= 0 && x < size && y < size) fn[y][x] = true;
  };
  if (version >= 7) {
    let v1 = 0;
    let v2 = 0;
    for (let i = 0; i < 18; i++) {
      const a = size - 11 + (i % 3);
      const b = Math.floor(i / 3);
      if (m[b][a]) v1 |= 1 << i;
      if (m[a][b]) v2 |= 1 << i;
    }
    assert.equal(v1, v2, 'version copies agree');
    assert.equal(v1 >>> 12, version);
    assert.equal(v1 & 0xfff, bch(version, 6, 0x1f25, 13), 'version BCH');
    mark(size - 11, 0, 3, 6);
    mark(0, size - 11, 6, 3);
  }

  // Everything that is not data.
  mark(0, 0, 9, 9);
  mark(size - 8, 0, 8, 9);
  mark(0, size - 8, 9, 8);
  mark(6, 0, 1, size);
  mark(0, 6, size, 1);
  const centres = ALIGN[version];
  for (const cy of centres) {
    for (const cx of centres) {
      const corner = (cx === 6 && cy === 6) || (cx === 6 && cy === centres.at(-1)) || (cx === centres.at(-1) && cy === 6);
      if (!corner) mark(cx - 2, cy - 2, 5, 5);
    }
  }

  // Zigzag read.
  const bits = [];
  for (let right = size - 1; right >= 1; right -= 2) {
    if (right === 6) right = 5;
    for (let vert = 0; vert < size; vert++) {
      for (let j = 0; j < 2; j++) {
        const x = right - j;
        const upward = ((right + 1) & 2) === 0;
        const y = upward ? size - 1 - vert : vert;
        if (!fn[y][x]) bits.push(m[y][x] !== MASKS[mask](x, y));
      }
    }
  }
  const total = Math.floor(bits.length / 8);
  const codewords = [];
  for (let i = 0; i < total; i++) {
    let b = 0;
    for (let k = 0; k < 8; k++) b = (b << 1) | (bits[i * 8 + k] ? 1 : 0);
    codewords.push(b);
  }

  // De-interleave into blocks and check each one.
  const [eccLen, numBlocks] = BLOCKS[ecl][version];
  const shortLen = Math.floor(total / numBlocks);
  const numShort = numBlocks - (total % numBlocks);
  const blocks = Array.from({ length: numBlocks }, (_, i) => new Array(shortLen + (i < numShort ? 0 : 1)));
  const dataLenOf = (i) => blocks[i].length - eccLen;
  let k = 0;
  for (let i = 0; i <= shortLen - eccLen; i++) {
    for (let b = 0; b < numBlocks; b++) if (i < dataLenOf(b)) blocks[b][i] = codewords[k++];
  }
  for (let i = 0; i < eccLen; i++) {
    for (let b = 0; b < numBlocks; b++) blocks[b][dataLenOf(b) + i] = codewords[k++];
  }
  assert.equal(k, total);
  blocks.forEach((block, i) => assert.ok(syndromesAreZero(block, eccLen), `block ${i} checks out`));

  // Byte-mode payload.
  const data = blocks.flatMap((block, i) => block.slice(0, dataLenOf(i)));
  let pos = 0;
  const read = (n) => {
    let v = 0;
    for (let i = 0; i < n; i++) {
      v = (v << 1) | ((data[pos >>> 3] >>> (7 - (pos & 7))) & 1);
      pos++;
    }
    return v;
  };
  assert.equal(read(4), 0b0100, 'byte mode');
  const count = read(version <= 9 ? 8 : 16);
  const bytes = [];
  for (let i = 0; i < count; i++) bytes.push(read(8));
  return { text: Buffer.from(bytes).toString('utf8'), ecl, mask, version };
}

test('the join link reads back', () => {
  const url = 'http://192.168.0.25:8080/play';
  const qr = encodeQr(url);
  const out = decode(qr);
  assert.equal(out.text, url);
  assert.equal(out.version, qr.version);
  assert.equal(out.ecl, qr.ecl);
  assert.equal(out.mask, qr.mask);
});

test('codes of many lengths and every level read back', () => {
  const versions = new Set();
  for (const ecl of ['L', 'M', 'Q', 'H']) {
    for (const len of [1, 7, 14, 20, 26, 33, 41, 52, 64, 80, 95, 110, 120]) {
      const text = 'http://party.local/'.concat('x'.repeat(200)).slice(0, len);
      let qr;
      try {
        qr = encodeQr(text, { ecl, boostEcl: false });
      } catch {
        continue;
      }
      if (qr.version > 10) continue;
      assert.equal(qr.ecl, ecl);
      assert.equal(decode(qr).text, text, `${ecl} ${len}`);
      versions.add(qr.version);
    }
  }
  assert.ok(versions.size >= 8, `covered versions ${[...versions].sort((a, b) => a - b)}`);
});

test('non-ASCII text is encoded as UTF-8', () => {
  const text = 'Café £ ok';
  assert.equal(decode(encodeQr(text)).text, text);
});

test('spare room goes to stronger error correction', () => {
  const rank = { L: 0, M: 1, Q: 2, H: 3 };
  assert.equal(encodeQr('http://a.b/').ecl, 'Q');
  for (const text of ['http://10.0.0.2:8080/play', 'http://192.168.100.200:18080/play', 'x']) {
    const plain = encodeQr(text, { boostEcl: false });
    const boosted = encodeQr(text);
    assert.equal(boosted.version, plain.version);
    assert.ok(rank[boosted.ecl] >= rank[plain.ecl]);
    assert.equal(decode(boosted).text, text);
  }
});

test('too much text is refused', () => {
  assert.throws(() => encodeQr('x'.repeat(4000)));
});

test('the SVG has a quiet zone and square modules', () => {
  const svg = qrSvg('http://192.168.0.25:8080/play');
  const qr = encodeQr('http://192.168.0.25:8080/play');
  const dim = qr.size + 8;
  assert.match(svg, new RegExp(`^<svg [^>]*viewBox="0 0 ${dim} ${dim}"`));
  assert.match(svg, /shape-rendering="crispEdges"/);
  assert.ok(svg.includes('<path d="M'));
});

test('the reader notices a damaged code', () => {
  const qr = encodeQr('http://192.168.0.25:8080/play');
  const last = qr.size - 1;
  qr.modules[last][last] = !qr.modules[last][last];
  assert.throws(() => decode(qr), /checks out/);
});
