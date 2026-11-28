// Checks that the browser implementation reproduces PyTorch exactly (up to float rounding).
// Fixtures are written by training/export.py.  Run: npm test
import { readFileSync } from 'node:fs';
import { GPT } from '../src/model/gpt.js';
import { Tokenizer } from '../src/model/tokenizer.js';

const read = (p) => readFileSync(new URL(p, import.meta.url));
const json = (p) => JSON.parse(read(p).toString());

const manifest = json('../public/model/manifest.json');
const weights = read('../public/model/weights.bin');
const fixtures = json('./fixtures.json');
const tokenizer = new Tokenizer(json('../public/model/tokenizer.json'));
const model = new GPT(manifest, weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength));

let failures = 0;
const check = (ok, msg) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${msg}`);
  if (!ok) failures++;
};

for (const { text, ids } of fixtures.tokenizer) {
  const got = tokenizer.encode(text);
  check(JSON.stringify(got) === JSON.stringify(ids), `encode ${JSON.stringify(text)}`);
  check(tokenizer.decode(got) === text, `round-trip ${JSON.stringify(text)}`);
}

const maxDiff = (a, b) => a.reduce((m, v, i) => Math.max(m, Math.abs(v - b[i])), 0);
for (const { ids, first_logits, last_logits } of fixtures.logits) {
  let out;
  ids.forEach((t, pos) => {
    out = model.step(t, pos);
    if (pos === 0) check(maxDiff(Array.from(out.logits), first_logits) < 1e-3, `logits at position 0 (max diff ${maxDiff(Array.from(out.logits), first_logits).toExponential(2)})`);
  });
  const d = maxDiff(Array.from(out.logits), last_logits);
  check(d < 1e-3, `logits after ${ids.length} tokens (max diff ${d.toExponential(2)})`);
}

const t0 = performance.now();
const N = 100;
for (let pos = 0; pos < N; pos++) model.step(5, pos);
console.log(`speed: ${(N / ((performance.now() - t0) / 1000)).toFixed(0)} tokens/s (Node, single thread)`);

process.exit(failures ? 1 : 0);
