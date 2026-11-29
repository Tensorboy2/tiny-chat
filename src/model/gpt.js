// Forward pass of the GPT in training/model.py, written out by hand with typed arrays.
// One token at a time with a key/value cache, so generating n tokens costs O(n) passes.
//
// Per block:  x += proj(attention(rmsnorm(x)))
//             x += out(gelu(fc(rmsnorm(x))))
// Output:     logits = tok_emb · rmsnorm(x)   (tied embeddings)

const HALF_TO_FLOAT = (() => {
  const table = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const sign = h & 0x8000 ? -1 : 1;
    const exp = (h >> 10) & 0x1f;
    const frac = h & 0x3ff;
    let v;
    if (exp === 0) v = frac * 2 ** -24;
    else if (exp === 31) v = frac ? NaN : Infinity;
    else v = (1 + frac / 1024) * 2 ** (exp - 15);
    table[h] = sign * v;
  }
  return table;
})();

/** out[o] = sum_i W[o, i] * x[i]   (W stored row-major as [out, in], like nn.Linear) */
function matvec(out, W, x, nOut, nIn) {
  for (let o = 0; o < nOut; o++) {
    let s = 0;
    const row = o * nIn;
    for (let i = 0; i < nIn; i++) s += W[row + i] * x[i];
    out[o] = s;
  }
}

function rmsnorm(out, x, w, eps = 1e-5) {
  let ss = 0;
  for (let i = 0; i < x.length; i++) ss += x[i] * x[i];
  const scale = 1 / Math.sqrt(ss / x.length + eps);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * scale * w[i];
}

const GELU_C = Math.sqrt(2 / Math.PI);
const gelu = (x) => 0.5 * x * (1 + Math.tanh(GELU_C * (x + 0.044715 * x * x * x)));

export class GPT {
  /**
   * @param {{config: object, tensors: Record<string, [number, number[]]>}} manifest
   * @param {ArrayBuffer} weights  float16 data
   */
  constructor(manifest, weights) {
    const c = (this.config = manifest.config);
    const half = new Uint16Array(weights);
    const get = (name) => {
      const [offset, shape] = manifest.tensors[name];
      const n = shape.reduce((a, b) => a * b, 1);
      const out = new Float32Array(n);
      for (let i = 0; i < n; i++) out[i] = HALF_TO_FLOAT[half[offset + i]];
      return out;
    };

    this.tokEmb = get('tok_emb.weight');
    this.posEmb = get('pos_emb.weight');
    this.normF = get('norm.weight');
    this.layers = Array.from({ length: c.n_layers }, (_, l) => ({
      norm1: get(`blocks.${l}.norm1.weight`),
      qkv: get(`blocks.${l}.qkv.weight`),
      proj: get(`blocks.${l}.proj.weight`),
      norm2: get(`blocks.${l}.norm2.weight`),
      fc: get(`blocks.${l}.fc.weight`),
      out: get(`blocks.${l}.out.weight`),
      kCache: new Float32Array(c.ctx * c.d_model),
      vCache: new Float32Array(c.ctx * c.d_model),
    }));

    const C = c.d_model;
    this.nParams = this.tokEmb.length + this.normF.length +
      this.layers.reduce((s, L) => s + L.norm1.length + L.qkv.length + L.proj.length +
        L.norm2.length + L.fc.length + L.out.length, 0);
    // scratch buffers, reused every step
    this.x = new Float32Array(C);
    this.h = new Float32Array(C);
    this.qkvBuf = new Float32Array(3 * C);
    this.att = new Float32Array(C);
    this.tmp = new Float32Array(C);
    this.mlp = new Float32Array(c.mlp_mult * C);
    this.scores = new Float32Array(c.ctx);
    this.logits = new Float32Array(c.vocab_size);
  }

  /**
   * Feed one token at position `pos` (0-based; earlier positions must already be in the cache).
   * @returns {{logits: Float32Array, attention: Float32Array | null}}
   *   attention is [layer][head][0..pos] flattened, if requested. Skip the logits (the most expensive
   *   single product) with wantLogits = false when only filling the cache.
   */
  step(token, pos, wantAttention = false, wantLogits = true) {
    const { d_model: C, n_heads: H, vocab_size: V, ctx } = this.config;
    if (pos >= ctx) throw new Error(`position ${pos} exceeds context ${ctx}`);
    const hd = C / H;
    const T = pos + 1;
    const scale = 1 / Math.sqrt(hd);
    const { x, h, qkvBuf, att, tmp, mlp, scores } = this;
    const attention = wantAttention ? new Float32Array(this.layers.length * H * T) : null;

    for (let i = 0; i < C; i++) x[i] = this.tokEmb[token * C + i] + this.posEmb[pos * C + i];

    this.layers.forEach((L, l) => {
      // --- attention ---
      rmsnorm(h, x, L.norm1);
      matvec(qkvBuf, L.qkv, h, 3 * C, C);
      L.kCache.set(qkvBuf.subarray(C, 2 * C), pos * C);
      L.vCache.set(qkvBuf.subarray(2 * C, 3 * C), pos * C);

      for (let hh = 0; hh < H; hh++) {
        const qo = hh * hd;
        let max = -Infinity;
        for (let t = 0; t < T; t++) {
          let s = 0;
          for (let i = 0; i < hd; i++) s += qkvBuf[qo + i] * L.kCache[t * C + qo + i];
          s *= scale;
          scores[t] = s;
          if (s > max) max = s;
        }
        let sum = 0;
        for (let t = 0; t < T; t++) sum += (scores[t] = Math.exp(scores[t] - max));
        for (let i = 0; i < hd; i++) att[qo + i] = 0;
        for (let t = 0; t < T; t++) {
          const p = scores[t] / sum;
          if (attention) attention[(l * H + hh) * T + t] = p;
          for (let i = 0; i < hd; i++) att[qo + i] += p * L.vCache[t * C + qo + i];
        }
      }
      matvec(tmp, L.proj, att, C, C);
      for (let i = 0; i < C; i++) x[i] += tmp[i];

      // --- MLP ---
      rmsnorm(h, x, L.norm2);
      matvec(mlp, L.fc, h, mlp.length, C);
      for (let i = 0; i < mlp.length; i++) mlp[i] = gelu(mlp[i]);
      matvec(tmp, L.out, mlp, C, mlp.length);
      for (let i = 0; i < C; i++) x[i] += tmp[i];
    });

    if (!wantLogits) return { logits: null, attention };
    rmsnorm(h, x, this.normF);
    matvec(this.logits, this.tokEmb, h, V, C);
    return { logits: this.logits, attention };
  }
}

/**
 * Sample from logits with temperature and top-k.
 * @returns {{id: number, top: {id: number, p: number}[]}} the choice and the 10 most likely candidates
 */
export function sample(logits, { temperature = 0.7, topK = 40, rng = Math.random } = {}) {
  const ids = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]);
  const t = Math.max(temperature, 1e-4);
  const max = logits[ids[0]];
  const probs = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += (probs[i] = Math.exp((logits[i] - max) / t));
  for (let i = 0; i < probs.length; i++) probs[i] /= sum;
  const top = ids.slice(0, 10).map((id) => ({ id, p: probs[id] }));

  const k = Math.max(1, Math.min(topK, ids.length));
  let mass = 0;
  for (let i = 0; i < k; i++) mass += probs[ids[i]];
  let r = rng() * mass;
  for (let i = 0; i < k; i++) {
    r -= probs[ids[i]];
    if (r <= 0) return { id: ids[i], top };
  }
  return { id: ids[0], top };
}
