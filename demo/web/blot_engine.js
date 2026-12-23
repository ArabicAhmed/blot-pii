/**
 * Blot-PII Browser Inference Engine (ES Module)
 * ---------------------------------------------
 * 100% client-side PII & secret detection:
 *  - Exact Qwen3 ByteLevel BPE tokenizer with UTF-16 character offsets
 *  - Lossless Unicode NFC normalization + index remapping
 *  - Constrained BIOES CRF Viterbi decoding + length-damped Platt calibration
 *  - 16-bin subtoken boundary trimming + dual-head merge + sliding-window stitching
 *  - ONNX Runtime Web (WebGPU Q4F16 / CPU WASM Q4) with Cache API persistence
 */

export const MODEL_REPO_ID = "ArabicAhmed/blot-pii";
export const LENGTH_DAMPED_EXACT_ALPHA = 0.35;
export const MODEL_REVISION = "14f6f9d06181f1c66011754abfba2ebabebd7784";
export const MODEL_URL = `https://huggingface.co/${MODEL_REPO_ID}/resolve/${MODEL_REVISION}`;
export const CACHE_NAME = `blot-pii-onnx-${MODEL_REVISION}`;

export const ENTITY_META = {
  // Head A — Strict Private (8 classes)
  private_person:  { group: "strict", label: "Private Person",  bg: "#FDE2E4", fg: "#8C1D2C", border: "#F4AEB6" },
  private_email:   { group: "strict", label: "Private Email",   bg: "#DBEAFE", fg: "#1D4ED8", border: "#93C5FD" },
  private_phone:   { group: "strict", label: "Private Phone",   bg: "#DCFCE7", fg: "#15803D", border: "#86EFAC" },
  private_address: { group: "strict", label: "Private Address", bg: "#FEF3C7", fg: "#92400E", border: "#FCD34D" },
  private_date:    { group: "strict", label: "Private Date",    bg: "#EDE9FE", fg: "#5B21B6", border: "#C4B5FD" },
  account_number:  { group: "strict", label: "Account / ID",    bg: "#FFEDD5", fg: "#9A3412", border: "#FDBA74" },
  private_url:     { group: "strict", label: "Private URL",     bg: "#CFFAFE", fg: "#0E7490", border: "#67E8F9" },
  secret:          { group: "strict", label: "Secret / Key",    bg: "#FECACA", fg: "#991B1B", border: "#F87171" },
  // Head B — Broad GDPR / Contextual (6 classes)
  organization:    { group: "broad",  label: "Organization",    bg: "#E0E7FF", fg: "#3730A3", border: "#A5B4FC" },
  location:        { group: "broad",  label: "Location",        bg: "#D1FAE5", fg: "#065F46", border: "#6EE7B7" },
  public_person:   { group: "broad",  label: "Public Person",   bg: "#F3E8FF", fg: "#6B21A8", border: "#D8B4FE" },
  role_title:      { group: "broad",  label: "Role / Title",    bg: "#F1F5F9", fg: "#334155", border: "#CBD5E1" },
  quasi_id:        { group: "broad",  label: "Quasi-ID",        bg: "#FCE7F3", fg: "#9D174D", border: "#F9A8D4" },
  public_date:     { group: "broad",  label: "Public Date",     bg: "#E2E8F0", fg: "#1E293B", border: "#94A3B8" },
};

// ---------------------------------------------------------------------------
// 1. Lossless Unicode NFC Normalization & UTF-16 Index Remapping
// ---------------------------------------------------------------------------

const NFC_NON_BOUNDARY_STARTERS = new Set([
  0x09BE, 0x09D7, 0x0B3E, 0x0B56, 0x0B57, 0x0BBE, 0x0BD7, 0x0CC2,
  0x0CD5, 0x0CD6, 0x0D3E, 0x0D57, 0x0DCF, 0x0DDF, 0x0F73, 0x0F75,
  0x0F81, 0x0FB5, 0x0FB7, 0x102E, 0x1B35, 0x11127, 0x1133E, 0x11357,
  0x114B0, 0x114BA, 0x114BD, 0x115AF, 0x11930,
]);

const COMBINING_RE = /\p{M}/u;

function isNfcBoundary(ch, prevCp) {
  const cp = ch.codePointAt(0);
  if (cp < 0x0300) return true;
  if (COMBINING_RE.test(ch)) return false;
  if (cp >= 0x1161 && cp <= 0x1175 && prevCp >= 0x1100 && prevCp <= 0x1112) return false;
  if (cp >= 0x11A8 && cp <= 0x11C2) {
    if (prevCp >= 0x1161 && prevCp <= 0x1175) return false;
    if (prevCp >= 0xAC00 && prevCp <= 0xD7A3 && (prevCp - 0xAC00) % 28 === 0) return false;
  }
  return !NFC_NON_BOUNDARY_STARTERS.has(cp);
}

/**
 * Normalizes `rawText` to NFC while building exact UTF-16 index maps back to `rawText`.
 * Returns { procText, n2rStart, n2rEnd } where arrays are indexed by UTF-16 offset in procText.
 */
export function normalizeNfcWithMap(rawText) {
  const nfcFull = rawText.normalize("NFC");
  if (nfcFull === rawText) {
    const n = rawText.length;
    const n2rS = new Int32Array(n + 1);
    const n2rE = new Int32Array(n + 1);
    for (let i = 0; i < n; i++) {
      n2rS[i] = i;
      n2rE[i] = i + 1;
    }
    n2rS[n] = n;
    n2rE[n] = n;
    return { procText: rawText, n2rStart: n2rS, n2rEnd: n2rE };
  }

  // Segment rawText at NFC-safe boundaries (tracking UTF-16 offsets)
  const normChunks = [];
  const n2rStart = [];
  const n2rEnd = [];

  let chunkStart = 0;
  let pos = 0;
  let prevCp = -1;

  for (const ch of rawText) {
    if (pos > chunkStart && isNfcBoundary(ch, prevCp)) {
      const seg = rawText.slice(chunkStart, pos);
      const nseg = seg.normalize("NFC");
      normChunks.push(nseg);
      for (let k = 0; k < nseg.length; k++) {
        n2rStart.push(chunkStart);
        n2rEnd.push(pos);
      }
      chunkStart = pos;
    }
    prevCp = ch.codePointAt(0);
    pos += ch.length;
  }
  if (pos > chunkStart) {
    const seg = rawText.slice(chunkStart, pos);
    const nseg = seg.normalize("NFC");
    normChunks.push(nseg);
    for (let k = 0; k < nseg.length; k++) {
      n2rStart.push(chunkStart);
      n2rEnd.push(pos);
    }
  }
  n2rStart.push(rawText.length);
  n2rEnd.push(rawText.length);

  return {
    procText: normChunks.join(""),
    n2rStart: Int32Array.from(n2rStart),
    n2rEnd: Int32Array.from(n2rEnd),
  };
}

// ---------------------------------------------------------------------------
// 2. Exact Pure-JS Qwen3 ByteLevel BPE Tokenizer (with UTF-16 Char Offsets)
// ---------------------------------------------------------------------------

function buildByteUnicodeMaps() {
  const bs = [];
  for (let b = 33; b <= 126; b++) bs.push(b);
  for (let b = 161; b <= 172; b++) bs.push(b);
  for (let b = 174; b <= 255; b++) bs.push(b);
  const cs = bs.slice();
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  const byteToChar = new Array(256);
  const charToByte = new Map();
  for (let i = 0; i < bs.length; i++) {
    const ch = String.fromCharCode(cs[i]);
    byteToChar[bs[i]] = ch;
    charToByte.set(ch, bs[i]);
  }
  return { byteToChar, charToByte };
}

const { byteToChar: BYTE_TO_CHAR } = buildByteUnicodeMaps();
const TEXT_ENCODER = new TextEncoder();

// Exact JS translation of Qwen2/Qwen3 pre-tokenizer regex:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
const QWEN3_PRETOK_RE =
  /'(?:[sStTmMdD]|[rR][eE]|[vV][eE]|[lL][lL])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

export class Qwen3ByteBPETokenizer {
  constructor(tokenizerJson) {
    this.vocab = new Map();
    const rawVocab = tokenizerJson.model.vocab;
    for (const [tok, id] of Object.entries(rawVocab)) {
      this.vocab.set(tok, id);
    }

    this.merges = new Map();
    const rawMerges = tokenizerJson.model.merges || [];
    for (let rank = 0; rank < rawMerges.length; rank++) {
      const entry = rawMerges[rank];
      const key = Array.isArray(entry) ? `${entry[0]} ${entry[1]}` : entry;
      this.merges.set(key, rank);
    }

    // Track non-special added tokens just in case; special tokens match literals if present
    this.addedTokens = new Map();
    for (const at of tokenizerJson.added_tokens || []) {
      if (at && typeof at.content === "string" && typeof at.id === "number") {
        this.addedTokens.set(at.content, at.id);
      }
    }

    this.bpeCache = new Map();
    this.unkId = this.vocab.get("<|endoftext|>") ?? 0;
  }

  _bpe(tokenStr) {
    const cached = this.bpeCache.get(tokenStr);
    if (cached !== undefined) return cached;

    let word = Array.from(tokenStr);
    if (word.length <= 1) {
      this.bpeCache.set(tokenStr, word);
      return word;
    }

    while (word.length > 1) {
      let bestRank = Infinity;
      let bestA = null;
      let bestB = null;
      for (let i = 0; i < word.length - 1; i++) {
        const key = `${word[i]} ${word[i + 1]}`;
        const rank = this.merges.get(key);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestA = word[i];
          bestB = word[i + 1];
        }
      }
      if (bestA === null) break;

      const next = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === bestA && word[i + 1] === bestB) {
          next.push(bestA + bestB);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    if (this.bpeCache.size < 65536) {
      this.bpeCache.set(tokenStr, word);
    }
    return word;
  }

  /**
   * Encodes `text` (already NFC-normalized) with exact UTF-16 character offsets.
   * Returns { ids: number[], offsets: [number, number][] }.
   */
  encode(text) {
    const ids = [];
    const offsets = [];
    if (!text) return { ids, offsets };

    // Build UTF-8 byte index -> UTF-16 char span maps for each pre-token piece
    QWEN3_PRETOK_RE.lastIndex = 0;
    let match;
    while ((match = QWEN3_PRETOK_RE.exec(text)) !== null) {
      const piece = match[0];
      const pieceCharStart = match.index;

      // Map each UTF-8 byte of `piece` to its owning UTF-16 [charStart, charEnd]
      const byteCharStart = [];
      const byteCharEnd = [];
      let relUtf16 = 0;
      const pieceBytes = [];
      for (const ch of piece) {
        const u8 = TEXT_ENCODER.encode(ch);
        const cs = pieceCharStart + relUtf16;
        const ce = cs + ch.length;
        for (let k = 0; k < u8.length; k++) {
          pieceBytes.push(u8[k]);
          byteCharStart.push(cs);
          byteCharEnd.push(ce);
        }
        relUtf16 += ch.length;
      }

      let byteStr = "";
      for (let i = 0; i < pieceBytes.length; i++) {
        byteStr += BYTE_TO_CHAR[pieceBytes[i]];
      }

      const bpePieces = this._bpe(byteStr);
      let byteCursor = 0;
      for (const bp of bpePieces) {
        const id = this.vocab.get(bp) ?? this.unkId;
        const nBytes = bp.length; // Every char in BYTE_TO_CHAR is BMP (UTF-16 len 1) representing 1 UTF-8 byte
        const bStart = byteCursor;
        const bEnd = byteCursor + nBytes - 1;
        const cStart = byteCharStart[bStart];
        const cEnd = byteCharEnd[bEnd];
        ids.push(id);
        offsets.push([cStart, cEnd]);
        byteCursor += nBytes;
      }
    }

    return { ids, offsets };
  }
}

// ---------------------------------------------------------------------------
// 3. Exact Constrained BIOES CRF Viterbi + Length-Damped Platt Confidence
// ---------------------------------------------------------------------------

function parseTag(tag) {
  if (tag === "O") return ["O", ""];
  const idx = tag.indexOf("-");
  return [tag.slice(0, idx), tag.slice(idx + 1)];
}

export function buildCalMasks(id2label) {
  const c = Object.keys(id2label).length;
  const masks = Array.from({ length: 6 }, () => new Float32Array(c * c));
  for (let i = 0; i < c; i++) {
    const [pi, ei] = parseTag(id2label[i]);
    for (let j = 0; j < c; j++) {
      const [pj, ej] = parseTag(id2label[j]);
      const legal =
        ((pi === "O" || pi === "E" || pi === "S") && (pj === "O" || pj === "B" || pj === "S")) ||
        ((pi === "B" || pi === "I") && (pj === "I" || pj === "E") && ei === ej);
      if (!legal) continue;
      const off = i * c + j;
      if (pi === "O" && pj === "O") masks[0][off] = 1.0;
      else if (pi === "O" && (pj === "B" || pj === "S")) masks[1][off] = 1.0;
      else if ((pi === "E" || pi === "S") && pj === "O") masks[2][off] = 1.0;
      else if ((pi === "E" || pi === "S") && (pj === "B" || pj === "S")) masks[3][off] = 1.0;
      else if ((pi === "B" || pi === "I") && pj === "I") masks[4][off] = 1.0;
      else if ((pi === "B" || pi === "I") && pj === "E") masks[5][off] = 1.0;
    }
  }
  return { numTags: c, masks };
}

function adaptiveImp(emRange, seqLen, potMax, fp64) {
  const scale = (Math.max(0.0, emRange) + Math.max(0.0, potMax)) * Math.max(seqLen, 1) * 4.0 + 1e6;
  return -Math.min(Math.max(1e6, scale), fp64 ? 1e100 : 1e30);
}

function logSumExp1D(arr) {
  let maxV = -Infinity;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i] > maxV) maxV = arr[i];
  }
  if (!Number.isFinite(maxV)) return -Infinity;
  let sum = 0;
  for (let i = 0; i < arr.length; i++) {
    sum += Math.exp(arr[i] - maxV);
  }
  return maxV + Math.log(sum);
}

function applyEmissionBias(emissionsFlat, L, id2label, cal) {
  const C = Object.keys(id2label).length;
  const out = new Float32Array(L * C);
  out.set(emissionsFlat);
  if (!cal) return out;

  const oBias = Number(cal.o_bias ?? 0.0);
  const cb = cal.class_biases || {};
  const hasCb = Object.values(cb).some((v) => Number(v) !== 0.0);
  if (oBias === 0.0 && !hasCb) return out;

  const bias = new Float32Array(C);
  bias[0] = oBias;
  for (let idx = 0; idx < C; idx++) {
    const tag = id2label[idx];
    if (tag !== "O") {
      const ent = tag.slice(tag.indexOf("-") + 1);
      if (ent in cb) bias[idx] = Number(cb[ent]);
    }
  }
  for (let t = 0; t < L; t++) {
    const off = t * C;
    for (let j = 0; j < C; j++) out[off + j] += bias[j];
  }
  return out;
}

const CAL_TRANS_KEYS = [
  "transition_bias_background_stay",
  "transition_bias_background_to_start",
  "transition_bias_end_to_background",
  "transition_bias_end_to_start",
  "transition_bias_inside_to_continue",
  "transition_bias_inside_to_end",
];

function buildPotentials(crfDict, calMasks, cal, tau, emRange, seqLen, fp64) {
  const C = calMasks.numTags;
  const invT = 1.0 / Math.max(Number(tau), 1e-6);
  const sOk = crfDict.start_ok;
  const eOk = crfDict.end_ok;
  const tOk = crfDict.trans_ok;

  const startF = new Float32Array(C);
  const endF = new Float32Array(C);
  const transF = new Float32Array(C * C);
  for (let i = 0; i < C; i++) {
    startF[i] = Math.fround(crfDict.start_transitions[i] * invT);
    endF[i] = Math.fround(crfDict.end_transitions[i] * invT);
    const rowT = crfDict.transitions[i];
    const off = i * C;
    for (let j = 0; j < C; j++) transF[off + j] = rowT[j];
  }

  if (crfDict.center_transitions ?? true) {
    for (let j = 0; j < C; j++) {
      let sum = 0.0;
      let cnt = 0.0;
      for (let i = 0; i < C; i++) {
        if (tOk[i][j]) {
          sum += transF[i * C + j];
          cnt += 1.0;
        }
      }
      const mean = sum / Math.max(cnt, 1.0);
      for (let i = 0; i < C; i++) {
        transF[i * C + j] = Math.fround(transF[i * C + j] - mean);
      }
    }
  }

  if (cal) {
    for (let k = 0; k < CAL_TRANS_KEYS.length; k++) {
      const bVal = Number(cal[CAL_TRANS_KEYS[k]] ?? 0.0);
      if (bVal !== 0.0) {
        const mk = calMasks.masks[k];
        for (let idx = 0; idx < C * C; idx++) {
          if (mk[idx] !== 0.0) transF[idx] = Math.fround(transF[idx] + bVal * mk[idx]);
        }
      }
    }
  }

  for (let idx = 0; idx < C * C; idx++) transF[idx] = Math.fround(transF[idx] * invT);

  let potMax = 0.0;
  for (let i = 0; i < C; i++) {
    if (sOk[i]) potMax = Math.max(potMax, Math.abs(startF[i]));
    if (eOk[i]) potMax = Math.max(potMax, Math.abs(endF[i]));
    for (let j = 0; j < C; j++) {
      if (tOk[i][j]) potMax = Math.max(potMax, Math.abs(transF[i * C + j]));
    }
  }

  const imp = adaptiveImp(emRange, seqLen, potMax, fp64);
  const Arr = fp64 ? Float64Array : Float32Array;
  const st = new Arr(C);
  const en = new Arr(C);
  const tr = new Arr(C * C);
  for (let i = 0; i < C; i++) {
    st[i] = sOk[i] ? startF[i] : imp;
    en[i] = eOk[i] ? endF[i] : imp;
    const off = i * C;
    for (let j = 0; j < C; j++) {
      tr[off + j] = tOk[i][j] ? transF[off + j] : imp;
    }
  }
  return { st, en, tr };
}

/**
 * Decodes emissions [L * C] (row-major Float32Array) with exact constrained BIOES CRF.
 */
export function viterbiDecode(emissionsFlat, L, crfDict, id2label, calMasks, cal = null) {
  const C = calMasks.numTags;
  if (L === 0) return { path: [], confs: [] };

  const em = applyEmissionBias(emissionsFlat, L, id2label, cal);
  let emRange = 0.0;
  for (let t = 0; t < L; t++) {
    const off = t * C;
    let rowMax = -Infinity;
    let rowMin = Infinity;
    for (let j = 0; j < C; j++) {
      const v = em[off + j];
      if (v > rowMax) rowMax = v;
      if (v < rowMin) rowMin = v;
    }
    if (rowMax - rowMin > emRange) emRange = rowMax - rowMin;
  }

  const { st, en, tr } = buildPotentials(crfDict, calMasks, cal, 1.0, emRange, L, false);

  let scores = new Float32Array(C);
  for (let j = 0; j < C; j++) scores[j] = st[j] + em[j];
  const bps = new Int32Array(Math.max(L - 1, 0) * C);

  for (let t = 1; t < L; t++) {
    const nextScores = new Float32Array(C);
    const emOff = t * C;
    const bpOff = (t - 1) * C;
    for (let j = 0; j < C; j++) {
      let bestVal = -Infinity;
      let bestPrev = 0;
      for (let i = 0; i < C; i++) {
        const cand = scores[i] + tr[i * C + j];
        if (cand > bestVal) {
          bestVal = cand;
          bestPrev = i;
        }
      }
      bps[bpOff + j] = bestPrev;
      nextScores[j] = bestVal + em[emOff + j];
    }
    scores = nextScores;
  }

  let bestLast = 0;
  let bestFinal = -Infinity;
  for (let j = 0; j < C; j++) {
    const v = scores[j] + en[j];
    if (v > bestFinal) {
      bestFinal = v;
      bestLast = j;
    }
  }

  const path = new Array(L);
  path[L - 1] = bestLast;
  for (let t = L - 2; t >= 0; t--) {
    path[t] = bps[t * C + path[t + 1]];
  }

  // Locate decoded BIOES token spans
  const tokSpans = [];
  let curL = null;
  let curS = -1;
  for (let i = 0; i < L; i++) {
    const tag = id2label[path[i]];
    if (tag === "O") {
      curL = null; curS = -1;
    } else if (tag.startsWith("S-")) {
      tokSpans.push([i, i]);
      curL = null; curS = -1;
    } else if (tag.startsWith("B-")) {
      curL = tag.slice(2); curS = i;
    } else if (tag.startsWith("E-") && curL === tag.slice(2) && curS >= 0) {
      tokSpans.push([curS, i]);
      curL = null; curS = -1;
    } else if (tag.startsWith("I-") && curL === tag.slice(2)) {
      continue;
    } else {
      curL = null; curS = -1;
    }
  }
  if (tokSpans.length === 0) return { path, confs: [] };

  const tau = cal ? Math.max(1e-3, Number(cal.tau_prob ?? 1.0)) : 1.0;
  const emShift = new Float64Array(L * C);
  let emRT = 0.0;
  for (let t = 0; t < L; t++) {
    const off = t * C;
    let rowMax = -Infinity;
    for (let j = 0; j < C; j++) {
      const v = Math.fround(em[off + j] / Math.fround(tau));
      emShift[off + j] = v;
      if (v > rowMax) rowMax = v;
    }
    for (let j = 0; j < C; j++) {
      const sh = emShift[off + j] - rowMax;
      emShift[off + j] = sh;
      if (-sh > emRT) emRT = -sh;
    }
  }

  const { st: st64, en: en64, tr: tr64 } = buildPotentials(crfDict, calMasks, cal, tau, emRT, L, true);

  const alpha = new Float64Array(L * C);
  for (let j = 0; j < C; j++) alpha[j] = st64[j] + emShift[j];
  const tmp = new Float64Array(C);
  for (let t = 1; t < L; t++) {
    const prevOff = (t - 1) * C;
    const curOff = t * C;
    for (let j = 0; j < C; j++) {
      for (let i = 0; i < C; i++) tmp[i] = alpha[prevOff + i] + tr64[i * C + j];
      alpha[curOff + j] = logSumExp1D(tmp) + emShift[curOff + j];
    }
  }

  for (let j = 0; j < C; j++) tmp[j] = alpha[(L - 1) * C + j] + en64[j];
  const logZ = logSumExp1D(tmp);

  const beta = new Float64Array(L * C);
  for (let j = 0; j < C; j++) beta[(L - 1) * C + j] = en64[j];
  for (let t = L - 2; t >= 0; t--) {
    const curOff = t * C;
    const nextOff = (t + 1) * C;
    for (let i = 0; i < C; i++) {
      const trOff = i * C;
      for (let j = 0; j < C; j++) {
        tmp[j] = tr64[trOff + j] + emShift[nextOff + j] + beta[nextOff + j];
      }
      beta[curOff + i] = logSumExp1D(tmp);
    }
  }

  const ps = cal ? Number(cal.platt_scale ?? 1.0) : 1.0;
  const pb = cal ? Number(cal.platt_bias ?? 0.0) : 0.0;
  const confs = [];
  for (const [s, e] of tokSpans) {
    let lp = alpha[s * C + path[s]] + beta[e * C + path[e]] - logZ;
    for (let t = s; t < e; t++) {
      lp += tr64[path[t] * C + path[t + 1]] + emShift[(t + 1) * C + path[t + 1]];
    }
    lp = Math.min(0.0, lp) / Math.pow(Math.max(1, e - s + 1), LENGTH_DAMPED_EXACT_ALPHA);
    let p = Math.min(1.0 - 1e-6, Math.max(1e-6, Math.exp(lp)));
    if (Math.abs(ps - 1.0) > 1e-12 || Math.abs(pb) > 1e-12) {
      const z = Math.max(-30.0, Math.min(30.0, ps * Math.log(p / (1.0 - p)) + pb));
      p = 1.0 / (1.0 + Math.exp(-z));
    }
    confs.push(Math.round(p * 1e6) / 1e6);
  }
  return { path, confs };
}

// ---------------------------------------------------------------------------
// 4. Subtoken Boundary Trimming, Dual-Head Merge, and Redaction
// ---------------------------------------------------------------------------

function stripMarkupSpan(text, s, e) {
  s = Math.max(0, Math.min(s, text.length));
  e = Math.max(s, Math.min(e, text.length));
  const trimChars = "<>,;|\t\r\n ";
  let changed = true;
  while (changed && s < e) {
    changed = false;
    while (s < e && trimChars.includes(text[s])) {
      s++;
      changed = true;
    }
    while (e > s && trimChars.includes(text[e - 1])) {
      e--;
      changed = true;
    }
    if (e - s >= 2 && text[s] === '"' && text[e - 1] === '"') {
      const inner = text.slice(s + 1, e - 1);
      let qCount = 0;
      for (let i = 0; i < inner.length; i++) if (inner[i] === '"') qCount++;
      if (qCount % 2 === 0) {
        s++;
        e--;
        changed = true;
      }
    }
  }
  return [s, e];
}

export function bioesToSpans(tagIds, offsets, id2label, leadTrims, trailTrims, text, confs, stripMarkup = false) {
  const spans = [];
  let curLabel = null;
  let curStart = null;
  let curFb = -1;
  let curLast = -1;
  let ci = 0;
  const n = text.length;

  function emit(lbl, s, e, score) {
    s = Math.max(0, s);
    e = Math.min(n, e);
    while (s < e && /\s/.test(text[s])) s++;
    while (e > s && /\s/.test(text[e - 1])) e--;
    if (stripMarkup && e > s) {
      [s, e] = stripMarkupSpan(text, s, e);
    }
    if (e > s) {
      spans.push({ label: lbl, start: s, end: e, text: text.slice(s, e), score });
    }
  }

  for (let idx = 0; idx < tagIds.length; idx++) {
    const tag = id2label[tagIds[idx]] ?? id2label[String(tagIds[idx])];
    const [ts, te] = offsets[idx];
    const tlen = te - ts;
    const lt = leadTrims ? Math.max(0, leadTrims[idx]) : 0;
    const rt = trailTrims ? Math.max(0, trailTrims[idx]) : 0;

    if (tag === "O") {
      curLabel = null; curStart = null; curFb = -1; curLast = -1;
    } else if (tag.startsWith("S-")) {
      const sc = ci < confs.length ? confs[ci] : 1.0;
      ci++;
      if (tlen > 0) {
        let ltUse = lt;
        let rtUse = rt;
        if (ltUse + rtUse >= tlen) {
          ltUse = Math.min(ltUse, tlen - 1);
          rtUse = Math.min(rtUse, Math.max(0, tlen - 1 - ltUse));
        }
        let s = ts + ltUse;
        let e = te - rtUse;
        if (!text.slice(s, e).trim()) {
          s = ts;
          e = te;
        }
        emit(tag.slice(2), s, e, sc);
      }
      curLabel = null; curStart = null; curFb = -1; curLast = -1;
    } else if (tag.startsWith("B-")) {
      curLabel = tag.slice(2);
      curFb = ts;
      curLast = te;
      curStart = tlen > 0 ? ts + Math.min(lt, tlen - 1) : null;
    } else if (tag.startsWith("E-") && curLabel === tag.slice(2)) {
      const sc = ci < confs.length ? confs[ci] : 1.0;
      ci++;
      if (tlen > 0) {
        const s = curStart === null ? ts : curStart;
        const e = Math.max(s + 1, te - Math.min(rt, tlen - 1));
        emit(curLabel, s, e, sc);
      } else {
        const s = curStart !== null ? curStart : curFb;
        const e = Math.max(te, curLast);
        if (s >= 0 && e > s) emit(curLabel, s, e, sc);
      }
      curLabel = null; curStart = null; curFb = -1; curLast = -1;
    } else if (tag.startsWith("I-") && curLabel === tag.slice(2)) {
      if (tlen > 0) {
        if (curStart === null) curStart = ts;
        curLast = te;
      }
    } else {
      curLabel = null; curStart = null; curFb = -1; curLast = -1;
    }
  }
  return spans;
}

export function mergeDualHead(spansA, spansB) {
  const merged = spansA.slice();
  for (const sp of spansB) {
    const overlaps = spansA.some((a) => sp.start < a.end && a.start < sp.end);
    if (!overlaps) merged.push(sp);
  }
  merged.sort((a, b) => a.start - b.start || a.end - b.end || a.label.localeCompare(b.label));
  return merged;
}

function argmaxRows(flat, nTok) {
  const nBins = flat.length / nTok;
  const out = new Int32Array(nTok);
  for (let t = 0; t < nTok; t++) {
    const off = t * nBins;
    let best = 0;
    let bestV = -Infinity;
    for (let k = 0; k < nBins; k++) {
      if (flat[off + k] > bestV) {
        bestV = flat[off + k];
        best = k;
      }
    }
    out[t] = best;
  }
  return out;
}

function remapSpans(spans, n2rStart, n2rEnd, rawText) {
  const rawLen = rawText.length;
  const out = [];
  for (const sp of spans) {
    const s = sp.start;
    const e = sp.end;
    if (e <= s) continue;
    const rs = Math.max(0, Math.min(n2rStart[s], rawLen));
    const re = Math.max(rs, Math.min(n2rEnd[e - 1], rawLen));
    if (re <= rs) continue;
    out.push({
      label: sp.label,
      start: rs,
      end: re,
      text: rawText.slice(rs, re),
      score: sp.score,
    });
  }
  return out;
}

export function decodeOutputsToSpans(
  rawText,
  procText,
  n2rStart,
  n2rEnd,
  offsets,
  outs, // [logitsA, leadA, trailA, logitsB, leadB, trailB]
  nTok,
  crfParams,
  calibration,
  calMasksA,
  calMasksB,
  id2labelA,
  id2labelB,
  { policy = "strict_private", operatingPoint = "default", confidenceThreshold = 0.0 } = {}
) {
  const [logitsA, leadAFlat, trailAFlat, logitsB, leadBFlat, trailBFlat] = outs;
  const opMap = calibration.operating_points || {};
  const calA = opMap[operatingPoint] || opMap.default || {};

  const leadA = argmaxRows(leadAFlat, nTok);
  const trailA = argmaxRows(trailAFlat, nTok);
  const decA = viterbiDecode(logitsA, nTok, crfParams.strict_private, id2labelA, calMasksA, calA);
  let spansA = bioesToSpans(decA.path, offsets, id2labelA, leadA, trailA, procText, decA.confs, false);
  spansA = remapSpans(spansA, n2rStart, n2rEnd, rawText);

  let spans;
  if (policy === "broad_gdpr") {
    const bOpName = operatingPoint === "high_recall" ? "broad_high_recall" : "broad_default";
    const calB = opMap[bOpName] || opMap.broad_default || {};
    const leadB = argmaxRows(leadBFlat, nTok);
    const trailB = argmaxRows(trailBFlat, nTok);
    const decB = viterbiDecode(logitsB, nTok, crfParams.broad_gdpr, id2labelB, calMasksB, calB);
    let spansB = bioesToSpans(decB.path, offsets, id2labelB, leadB, trailB, procText, decB.confs, true);
    spansB = remapSpans(spansB, n2rStart, n2rEnd, rawText);
    spans = mergeDualHead(spansA, spansB);
  } else {
    spans = spansA;
  }

  if (confidenceThreshold > 0.0) {
    return spans.filter((sp) => sp.score >= confidenceThreshold);
  }
  return spans;
}

export function redactText(rawText, spans, style = "[LABEL]") {
  const ordered = spans.slice().sort((a, b) => a.start - b.start || a.end - b.end);
  const out = [];
  let cursor = 0;
  for (const sp of ordered) {
    if (sp.start < cursor) continue;
    out.push(rawText.slice(cursor, sp.start));
    if (style === "███") {
      out.push("█".repeat(Math.max(3, Math.min(sp.end - sp.start, 16))));
    } else if (style === "<LABEL>") {
      out.push(`<${sp.label.toUpperCase()}>`);
    } else {
      out.push(`[${sp.label.toUpperCase()}]`);
    }
    cursor = sp.end;
  }
  out.push(rawText.slice(cursor));
  return out.join("");
}

// ---------------------------------------------------------------------------
// 5. Browser ONNX Runtime Web Session Manager (WebGPU + CPU WASM + Cache API)
// ---------------------------------------------------------------------------

export async function detectWebGpuSupport() {
  if (typeof navigator === "undefined" || !navigator.gpu) {
    return { webgpu: false, f16: false };
  }
  try {
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) return { webgpu: false, f16: false };
    return {
      webgpu: true,
      f16: adapter.features ? adapter.features.has("shader-f16") : false,
    };
  } catch {
    return { webgpu: false, f16: false };
  }
}

async function fetchUint8WithProgress(url, { token = null, onProgress = null, useCache = true } = {}) {
  let cache = null;
  if (useCache && !token && typeof caches !== "undefined") {
    try {
      cache = await caches.open(CACHE_NAME);
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        const buf = new Uint8Array(await cached.arrayBuffer());
        if (onProgress) onProgress(buf.byteLength, buf.byteLength, true);
        return buf;
      }
    } catch {
      cache = null;
    }
  }

  const headers = {};
  if (token) headers["Authorization"] = `Bearer ${token}`;

  const resp = await fetch(url, { headers, mode: "cors", cache: token ? "no-store" : "default" });
  if (resp.status === 401 || resp.status === 403 || resp.status === 404) {
    const err = new Error(`HTTP ${resp.status} fetching ${url}`);
    err.status = resp.status;
    err.authRequired = true;
    throw err;
  }
  if (!resp.ok) {
    const err = new Error(`HTTP ${resp.status} fetching ${url}`);
    err.status = resp.status;
    throw err;
  }

  const total = Number(resp.headers.get("content-length") || 0);
  if (!resp.body || !resp.body.getReader) {
    const buf = new Uint8Array(await resp.arrayBuffer());
    if (onProgress) onProgress(buf.byteLength, buf.byteLength, false);
    if (cache) {
      try {
        await cache.put(url, new Response(buf, { headers: { "Content-Type": "application/octet-stream" } }));
      } catch { /* quota */ }
    }
    return buf;
  }

  const reader = resp.body.getReader();
  const chunks = [];
  let loaded = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    loaded += value.byteLength;
    if (onProgress) onProgress(loaded, total || loaded, false);
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const c of chunks) {
    merged.set(c, offset);
    offset += c.byteLength;
  }

  if (cache) {
    try {
      await cache.put(url, new Response(merged, { headers: { "Content-Type": "application/octet-stream" } }));
    } catch { /* ignore storage quota limits */ }
  }
  return merged;
}

export class BlotBrowserEngine {
  constructor() {
    this.session = null;
    this.tokenizer = null;
    this.crfParams = null;
    this.calibration = null;
    this.calMasksA = null;
    this.calMasksB = null;
    this.id2labelA = null;
    this.id2labelB = null;
    this.runtimeLabel = "";
    this.loadedMode = null;
  }

  async load({
    ort,
    baseUrl = MODEL_URL,
    token = null,
    mode = "auto", // "auto" | "webgpu" | "wasm"
    onStatus = () => {},
  }) {
    const gpuInfo = await detectWebGpuSupport();
    const useWebGpu = mode === "webgpu" || (mode === "auto" && gpuInfo.webgpu && gpuInfo.f16);
    const plan = useWebGpu
      ? { ep: "webgpu", onnxFile: "onnx/model_q4f16.onnx", dataFile: "onnx/model_q4f16.onnx_data", dataName: "model_q4f16.onnx_data", label: "WebGPU Q4F16 (544 MiB)" }
      : { ep: "wasm",   onnxFile: "onnx/model_q4.onnx",    dataFile: "onnx/model_q4.onnx_data",    dataName: "model_q4.onnx_data",    label: "CPU WASM Q4 (377 MiB)" };

    // 1. Metadata & tokenizer (tiny files, parallel fetch)
    if (!this.tokenizer || !this.crfParams || !this.calibration) {
      onStatus({ phase: "metadata", message: "Loading tokenizer, CRF parameters & calibration...", pct: 4 });
      const [tokBytes, crfBytes, calBytes] = await Promise.all([
        fetchUint8WithProgress(`${baseUrl}/tokenizer.json`, { token }),
        fetchUint8WithProgress(`${baseUrl}/crf_params.json`, { token }),
        fetchUint8WithProgress(`${baseUrl}/viterbi_calibration.json`, { token }),
      ]);
      const dec = new TextDecoder();
      this.tokenizer = new Qwen3ByteBPETokenizer(JSON.parse(dec.decode(tokBytes)));
      this.crfParams = JSON.parse(dec.decode(crfBytes));
      this.calibration = JSON.parse(dec.decode(calBytes));

      this.id2labelA = {};
      for (const [k, v] of Object.entries(this.crfParams.strict_private.id2label)) this.id2labelA[Number(k)] = v;
      this.id2labelB = {};
      for (const [k, v] of Object.entries(this.crfParams.broad_gdpr.id2label)) this.id2labelB[Number(k)] = v;
      this.calMasksA = buildCalMasks(this.id2labelA);
      this.calMasksB = buildCalMasks(this.id2labelB);
    }

    // 2. ONNX graph + external weights
    const tryPlan = async (p) => {
      onStatus({ phase: "download", message: `Fetching ${p.onnxFile}...`, pct: 8 });
      const onnxBytes = await fetchUint8WithProgress(`${baseUrl}/${p.onnxFile}`, { token });

      const tStart = performance.now();
      const dataBytes = await fetchUint8WithProgress(`${baseUrl}/${p.dataFile}`, {
        token,
        onProgress: (loaded, total, fromCache) => {
          const mb = (loaded / 1048576).toFixed(1);
          const totMb = (total / 1048576).toFixed(1);
          const pct = Math.min(92, 10 + Math.round((loaded / Math.max(1, total)) * 82));
          if (fromCache) {
            onStatus({ phase: "cache", message: `Loaded ${totMb} MiB from browser cache`, pct: 92 });
          } else {
            const elapsed = Math.max(0.1, (performance.now() - tStart) / 1000);
            const speed = (loaded / 1048576 / elapsed).toFixed(1);
            onStatus({
              phase: "download",
              message: `Downloading ${p.label}: ${mb} / ${totMb} MiB (${speed} MiB/s)`,
              pct,
            });
          }
        },
      });

      onStatus({ phase: "compile", message: `Initializing ${p.label} ONNX Runtime session...`, pct: 95 });
      const sessOpts = {
        executionProviders: p.ep === "webgpu" ? ["webgpu", "wasm"] : ["wasm"],
        graphOptimizationLevel: "all",
        externalData: [{ path: p.dataName, data: dataBytes }],
      };
      this.session = await ort.InferenceSession.create(onnxBytes, sessOpts);
      this.runtimeLabel = p.label;
      this.loadedMode = p.ep;
    };

    try {
      await tryPlan(plan);
    } catch (err) {
      if (err && err.authRequired) throw err;
      if (plan.ep === "webgpu" && mode === "auto") {
        onStatus({ phase: "fallback", message: "WebGPU unavailable — falling back to CPU WASM Q4 (377 MiB)...", pct: 10 });
        await tryPlan({
          ep: "wasm",
          onnxFile: "onnx/model_q4.onnx",
          dataFile: "onnx/model_q4.onnx_data",
          dataName: "model_q4.onnx_data",
          label: "CPU WASM Q4 (377 MiB)",
        });
      } else {
        throw err;
      }
    }

    onStatus({ phase: "ready", message: `Ready · ${this.runtimeLabel}`, pct: 100 });
  }

  async predict(rawText, { ort, policy = "strict_private", operatingPoint = "default", confidenceThreshold = 0.0, maxWindowTokens = 2048 } = {}) {
    const t0 = performance.now();
    if (!rawText || !rawText.trim()) {
      return { spans: [], elapsedMs: 0, nTok: 0 };
    }
    if (!this.session) throw new Error("Model not loaded yet");

    const { procText, n2rStart, n2rEnd } = normalizeNfcWithMap(rawText);
    const { ids, offsets } = this.tokenizer.encode(procText);
    const nTok = ids.length;
    if (nTok === 0) {
      return { spans: [], elapsedMs: performance.now() - t0, nTok: 0 };
    }

    // Build sliding windows
    const wins = [];
    if (nTok <= maxWindowTokens) {
      wins.push([0, nTok]);
    } else {
      const stride = Math.max(1, Math.floor(maxWindowTokens / 2));
      let pos = 0;
      while (pos < nTok) {
        const end = Math.min(pos + maxWindowTokens, nTok);
        wins.push([pos, end]);
        if (end >= nTok) break;
        pos = Math.min(pos + stride, nTok - maxWindowTokens);
      }
    }

    let outsAcc = null;
    let outDims = null;
    const wSum = new Float32Array(nTok);
    const outNames = this.session.outputNames;

    for (let wi = 0; wi < wins.length; wi++) {
      const [ws, we] = wins[wi];
      const wlen = we - ws;
      const idsBig = new BigInt64Array(wlen);
      const maskBig = new BigInt64Array(wlen);
      for (let i = 0; i < wlen; i++) {
        idsBig[i] = BigInt(ids[ws + i]);
        maskBig[i] = 1n;
      }

      const feeds = {
        input_ids: new ort.Tensor("int64", idsBig, [1, wlen]),
        attention_mask: new ort.Tensor("int64", maskBig, [1, wlen]),
      };
      const resMap = await this.session.run(feeds);
      const resList = outNames.map((name) => resMap[name]);

      if (!outsAcc) {
        outDims = resList.map((t) => t.dims[t.dims.length - 1]);
        outsAcc = outDims.map((d) => new Float32Array(nTok * d));
      }

      const weights = new Float32Array(wlen);
      weights.fill(1.0);
      if (wins.length > 1) {
        if (wi > 0) {
          const ov = Math.max(0, Math.min(wlen, wins[wi - 1][1] - ws));
          for (let j = 0; j < ov; j++) {
            weights[j] *= 0.5 * (1.0 - Math.cos((Math.PI * (j + 0.5)) / ov));
          }
        }
        if (wi < wins.length - 1) {
          const ov = Math.max(0, Math.min(wlen, we - wins[wi + 1][0]));
          for (let j = 0; j < ov; j++) {
            weights[wlen - ov + j] *= 0.5 * (1.0 + Math.cos((Math.PI * (j + 0.5)) / ov));
          }
        }
      }

      for (let oi = 0; oi < resList.length; oi++) {
        const d = outDims[oi];
        const src = resList[oi].data;
        const dst = outsAcc[oi];
        for (let t = 0; t < wlen; t++) {
          const w = weights[t];
          const srcOff = t * d;
          const dstOff = (ws + t) * d;
          for (let k = 0; k < d; k++) dst[dstOff + k] += src[srcOff + k] * w;
        }
      }
      for (let t = 0; t < wlen; t++) wSum[ws + t] += weights[t];
    }

    for (let oi = 0; oi < outsAcc.length; oi++) {
      const d = outDims[oi];
      const dst = outsAcc[oi];
      for (let t = 0; t < nTok; t++) {
        const inv = 1.0 / Math.max(wSum[t], 1e-6);
        const off = t * d;
        for (let k = 0; k < d; k++) dst[off + k] *= inv;
      }
    }

    const spans = decodeOutputsToSpans(
      rawText,
      procText,
      n2rStart,
      n2rEnd,
      offsets,
      outsAcc,
      nTok,
      this.crfParams,
      this.calibration,
      this.calMasksA,
      this.calMasksB,
      this.id2labelA,
      this.id2labelB,
      { policy, operatingPoint, confidenceThreshold }
    );

    return {
      spans,
      elapsedMs: performance.now() - t0,
      nTok,
    };
  }
}
