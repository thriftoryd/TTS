import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/ort.min.mjs';
import { SentencePieceProcessor } from 'https://cdn.jsdelivr.net/npm/@sctg/sentencepiece-js@1.3.3/+esm';

ort.env.wasm.numThreads = 1;

const BASE_MULTI = 'https://huggingface.co/KevinAHM/pocket-tts-onnx/resolve/main/onnx/';

function makePack(id, cacheName, base, mimiEncoder = 'mimi_encoder.onnx', flowLmMain = 'flow_lm_main_int8.onnx') {
  return {
    id, cacheName, base,
    files: {
      mimiEncoder,
      textConditioner: 'text_conditioner.onnx',
      flowLmMain,
      flowLmFlow: 'flow_lm_flow_int8.onnx',
      mimiDecoder: 'mimi_decoder_int8.onnx',
    },
  };
}

const PACKS = {
  hi: makePack('hi', 'thriftoryd-hi-int4-v5',
    'https://huggingface.co/prasadvittaldev/pocket-tts-hindi-onnx-int4/resolve/main/',
    'mimi_encoder_int8.onnx', 'flow_lm_main_int4.onnx'),
  en: makePack('en', 'thriftoryd-en-2026-04-v5', `${BASE_MULTI}english_2026-04/`),
  fr: makePack('fr', 'thriftoryd-fr-24l-v5', `${BASE_MULTI}french_24l/`),
  de: makePack('de', 'thriftoryd-de-v5', `${BASE_MULTI}german/`),
  it: makePack('it', 'thriftoryd-it-v5', `${BASE_MULTI}italian/`),
  pt: makePack('pt', 'thriftoryd-pt-v5', `${BASE_MULTI}portuguese/`),
  es: makePack('es', 'thriftoryd-es-v5', `${BASE_MULTI}spanish/`),
};

const loaded = {};
const loading = {};
const status = (message) => self.postMessage({ type: 'status', message });

async function fetchBytes(pack, file) {
  const url = pack.base + file;
  // Caching is best effort: private mode or a full quota must not stop synthesis.
  const cache = await caches.open(pack.cacheName).catch(() => null);
  let res = cache && (await cache.match(url));
  if (!res) {
    status(`Downloading ${pack.id}/${file}...`);
    res = await fetch(url);
    if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${file}`);
    if (cache) await cache.put(url, res.clone()).catch(() => {});
  }
  return new Uint8Array(await res.arrayBuffer());
}

function parseNpy(bytes) {
  const view = new DataView(bytes.buffer);
  const major = bytes[6];
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const start = (major === 1 ? 10 : 12) + headerLen;
  const header = new TextDecoder().decode(bytes.subarray(0, start));
  if (!header.includes('<f4')) throw new Error('Unsupported BOS tensor type.');
  return new Float32Array(bytes.slice(start).buffer);
}

function toBase64(bytes) {
  let s = '';
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

async function loadPack(pack) {
  const bundle = JSON.parse(new TextDecoder().decode(await fetchBytes(pack, 'bundle.json')));
  const tokenizer = new SentencePieceProcessor();
  await tokenizer.loadFromB64StringModel(toBase64(await fetchBytes(pack, bundle.tokenizer_file || 'tokenizer.model')));
  const bos = bundle.insert_bos_before_voice && bundle.bos_before_voice_file
    ? parseNpy(await fetchBytes(pack, bundle.bos_before_voice_file))
    : null;

  const sessions = {};
  for (const [key, file] of Object.entries(pack.files)) {
    const bytes = await fetchBytes(pack, file);
    status(`Initializing ${file}...`);
    sessions[key] = await ort.InferenceSession.create(bytes, { executionProviders: ['wasm'] });
  }
  return { bundle, tokenizer, bos, sessions };
}

function ensurePack(lang) {
  const pack = PACKS[lang] || PACKS.en;
  if (loaded[pack.id]) return Promise.resolve(loaded[pack.id]);
  loading[pack.id] ||= loadPack(pack)
    .then((p) => (loaded[pack.id] = p))
    .finally(() => delete loading[pack.id]);
  return loading[pack.id];
}

function initState(manifest) {
  const state = {};
  for (const { input_name, shape, dtype, fill } of manifest) {
    const size = shape.reduce((a, b) => a * b, 1);
    let data;
    if (dtype === 'float32') {
      data = new Float32Array(size);
      if (fill === 'nan') data.fill(NaN);
      if (fill === 'ones') data.fill(1);
    } else if (dtype === 'float16') {
      const F16 = globalThis.Float16Array;
      data = new (F16 || Uint16Array)(size);
      if (fill === 'nan') data.fill(F16 ? NaN : 0x7e00);
      if (fill === 'ones') data.fill(F16 ? 1 : 0x3c00);
    } else if (dtype === 'int64') {
      data = new BigInt64Array(size);
      if (fill === 'ones') data.fill(1n);
    } else if (dtype === 'bool') {
      data = new Uint8Array(size);
      if (fill === 'ones') data.fill(1);
    } else {
      throw new Error(`Unsupported state type: ${dtype}`);
    }
    state[input_name] = new ort.Tensor(dtype, data, shape);
  }
  return state;
}

async function runStateful(session, inputs, state, manifest, offset) {
  const out = await session.run({ ...inputs, ...state });
  const names = session.outputNames;
  for (const { input_name, index } of manifest) state[input_name] = out[names[offset + index]];
  return names.slice(0, offset).map((n) => out[n]);
}

const floats = (data, dims) => new ort.Tensor('float32', data, dims);

function prepareText(lang, bundle, raw) {
  let text = raw.replace(/\s+/g, ' ').trim();
  if (lang === 'hi') {
    // The Hindi model is used without punctuation.
    return text.replace(/[।॥.,!?;:"'()\[\]{}]/g, ' ').replace(/\s+/g, ' ').trim();
  }
  if (!text) return '';
  if (bundle.remove_semicolons) text = text.replace(/;/g, ',');
  text = text[0].toUpperCase() + text.slice(1);
  if (/[\p{L}\p{N}]$/u.test(text)) text += '.';
  if (bundle.pad_with_spaces_for_short_inputs && text.split(' ').length < 5) text = ' '.repeat(8) + text;
  return text;
}

// Split on sentences first, then clauses, then words, so each chunk fits the model.
function splitText(tokenizer, text, max) {
  const count = (s) => tokenizer.encodeIds(s).length;
  const pieces = [];
  for (const sentence of text.split(/(?<=[.!?।॥…])\s+|\n+/)) {
    if (count(sentence) <= max) { pieces.push(sentence); continue; }
    for (const clause of sentence.split(/(?<=[,;:])\s+/)) {
      if (count(clause) <= max) pieces.push(clause);
      else pieces.push(...clause.split(/\s+/));
    }
  }
  const chunks = [];
  let current = '';
  for (const piece of pieces) {
    const next = current ? `${current} ${piece}` : piece;
    if (current && count(next) > max) { chunks.push(current); current = piece; }
    else current = next;
  }
  if (current) chunks.push(current);
  return chunks;
}

async function synthesize(lang, rawText, refPcm, voiceKey) {
  const pack = await ensurePack(lang);
  const { sessions, bundle, tokenizer, bos } = pack;
  const flowManifest = bundle.flow_lm_state_manifest;
  const mimiManifest = bundle.mimi_state_manifest;
  const latentDim = bundle.latent_dim;
  const condDim = bundle.conditioning_dim;
  const eosThreshold = lang === 'hi' ? -1 : -4;

  const emptySeq = () => floats(new Float32Array(0), [1, 0, latentDim]);
  const emptyText = () => floats(new Float32Array(0), [1, 0, condDim]);

  // Reuse the prepared voice when the same recording is used again.
  const encodeVoice = async () => {
    status('Encoding reference voice...');
    const enc = await sessions.mimiEncoder.run({
      [sessions.mimiEncoder.inputNames[0]]: floats(refPcm, [1, 1, refPcm.length]),
    });
    let voice = enc[sessions.mimiEncoder.outputNames[0]].data;
    if (bos) {
      const joined = new Float32Array(bos.length + voice.length);
      joined.set(bos);
      joined.set(voice, bos.length);
      voice = joined;
    }
    const state = initState(flowManifest);
    await runStateful(sessions.flowLmMain,
      { sequence: emptySeq(), text_embeddings: floats(voice, [1, voice.length / condDim, condDim]) },
      state, flowManifest, 2);
    return state;
  };
  if (pack.voiceKey !== voiceKey) {
    pack.voiceState = await encodeVoice();
    pack.voiceKey = voiceKey;
  }
  const { voiceState } = pack;

  const chunks = splitText(tokenizer, rawText, bundle.max_token_per_chunk || 50)
    .map((c) => prepareText(lang, bundle, c))
    .filter(Boolean);
  if (!chunks.length) throw new Error('Text is empty after normalization.');

  const audio = [];
  for (let c = 0; c < chunks.length; c++) {
    const ids = tokenizer.encodeIds(chunks[c]);
    const tokens = new ort.Tensor('int64', BigInt64Array.from(ids, (i) => BigInt(i)), [1, ids.length]);
    const cond = await sessions.textConditioner.run({ token_ids: tokens });
    const emb = cond[sessions.textConditioner.outputNames[0]];

    const state = { ...voiceState };
    await runStateful(sessions.flowLmMain,
      { sequence: emptySeq(), text_embeddings: floats(emb.data, [1, emb.data.length / condDim, condDim]) },
      state, flowManifest, 2);

    const mimiState = initState(mimiManifest);
    let pending = [];
    const decode = async () => {
      if (!pending.length) return;
      const latent = new Float32Array(pending.length * latentDim);
      pending.forEach((l, i) => latent.set(l, i * latentDim));
      const [pcm] = await runStateful(sessions.mimiDecoder,
        { latent: floats(latent, [1, pending.length, latentDim]) }, mimiState, mimiManifest, 1);
      audio.push(Float32Array.from(pcm.data));
      pending = [];
    };

    const words = chunks[c].trim().split(/\s+/).length;
    const afterEos = bundle.model_recommended_frames_after_eos ?? (words <= 4 ? 5 : 3);
    const maxFrames = Math.ceil((ids.length / 3 + 2) * bundle.frame_rate);
    let current = floats(new Float32Array(latentDim).fill(NaN), [1, 1, latentDim]);
    let eosAt = null;

    for (let step = 0; step < maxFrames; step++) {
      const [conditioning, eos] = await runStateful(sessions.flowLmMain,
        { sequence: current, text_embeddings: emptyText() }, state, flowManifest, 2);
      if (eosAt === null && eos.data[0] > eosThreshold) eosAt = step;
      if (eosAt !== null && step >= eosAt + afterEos) break;

      // Gaussian noise (temperature 0.7), then one flow-matching step.
      const x = Float32Array.from({ length: latentDim }, () =>
        Math.sqrt(0.7) * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()));
      const out = await sessions.flowLmFlow.run({
        c: conditioning, s: floats(new Float32Array([0]), [1, 1]),
        t: floats(new Float32Array([1]), [1, 1]), x: floats(x, [1, latentDim]),
      });
      const flow = out[sessions.flowLmFlow.outputNames[0]].data;
      const latent = x.map((v, i) => v + flow[i]);
      pending.push(latent);
      current = floats(latent, [1, 1, latentDim]);
      if (pending.length >= 12) await decode();
      if (step % 12 === 0) status(`Generating part ${c + 1} of ${chunks.length}...`);
    }
    await decode();
  }

  const result = new Float32Array(audio.reduce((n, a) => n + a.length, 0));
  let offset = 0;
  for (const a of audio) { result.set(a, offset); offset += a.length; }
  return { audio: result, sampleRate: bundle.sample_rate };
}

self.onmessage = async ({ data }) => {
  try {
    if (data.type === 'preload') {
      await ensurePack(data.lang);
      self.postMessage({ type: 'ready', lang: data.lang });
    } else if (data.type === 'synthesize') {
      const { audio, sampleRate } = await synthesize(data.lang, data.text, data.refPcm, data.voiceKey);
      self.postMessage({ type: 'done', audio, sampleRate }, [audio.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', lang: data.lang, message: `Error: ${err.message}` });
  }
};
