// Byte-level BPE, matching the HuggingFace `tokenizers` setup in training/prepare.py
// (ByteLevel pre-tokenizer without prefix space + BPE merges). Verified by test/parity.mjs.

// GPT-2 / HuggingFace ByteLevel pre-tokenization pattern.
const PATTERN = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

// Maps every byte to a printable unicode character, so tokens are plain strings.
function bytesToUnicode() {
  const bytes = [];
  for (let b = 33; b <= 126; b++) bytes.push(b);
  for (let b = 161; b <= 172; b++) bytes.push(b);
  for (let b = 174; b <= 255; b++) bytes.push(b);
  const chars = [...bytes];
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bytes.includes(b)) {
      bytes.push(b);
      chars.push(256 + n++);
    }
  }
  const map = new Array(256);
  bytes.forEach((b, i) => (map[b] = String.fromCharCode(chars[i])));
  return map;
}

export class Tokenizer {
  /** @param {{vocab: string[], merges: [string, string][], specials: Record<string, number>}} data */
  constructor({ vocab, merges, specials }) {
    this.vocab = vocab;
    this.specials = specials;
    this.specialIds = new Set(Object.values(specials));
    this.toId = new Map(vocab.map((t, i) => [t, i]));
    this.ranks = new Map(merges.map(([a, b], i) => [a + '\u0000' + b, i]));
    this.byteToChar = bytesToUnicode();
    this.charToByte = new Map(this.byteToChar.map((c, b) => [c, b]));
    this.encoder = new TextEncoder();
    this.decoder = new TextDecoder();
    this.cache = new Map();
  }

  /** Apply merges in rank order to one pre-tokenized word. */
  bpe(word) {
    const cached = this.cache.get(word);
    if (cached) return cached;
    let parts = Array.from(word);
    while (parts.length > 1) {
      let best = Infinity;
      for (let i = 0; i < parts.length - 1; i++) {
        const r = this.ranks.get(parts[i] + '\u0000' + parts[i + 1]);
        if (r !== undefined && r < best) best = r;
      }
      if (best === Infinity) break;
      const merged = [];
      for (let i = 0; i < parts.length; i++) {
        if (i < parts.length - 1 && this.ranks.get(parts[i] + '\u0000' + parts[i + 1]) === best) {
          merged.push(parts[i] + parts[i + 1]);
          i++;
        } else {
          merged.push(parts[i]);
        }
      }
      parts = merged;
    }
    const ids = parts.map((p) => this.toId.get(p));
    this.cache.set(word, ids);
    return ids;
  }

  /** @param {string} text @returns {number[]} */
  encode(text) {
    const ids = [];
    for (const [piece] of text.matchAll(PATTERN)) {
      const mapped = Array.from(this.encoder.encode(piece), (b) => this.byteToChar[b]).join('');
      ids.push(...this.bpe(mapped));
    }
    return ids;
  }

  /** @param {number[]} ids @returns {string} */
  decode(ids) {
    const bytes = [];
    for (const id of ids) {
      if (this.specialIds.has(id)) continue;
      for (const ch of this.vocab[id]) bytes.push(this.charToByte.get(ch));
    }
    return this.decoder.decode(new Uint8Array(bytes));
  }

  /** Human-readable form of a single token, for the inspector. */
  display(id) {
    const special = Object.entries(this.specials).find(([, v]) => v === id);
    if (special) return special[0];
    return this.decode([id]);
  }
}
