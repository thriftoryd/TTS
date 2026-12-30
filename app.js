const MAX_CHARS = 5000;
const MONETAG_DIRECT_LINK = 'https://uplcm.com/4/12606110';
const COUNTDOWN_SECONDS = 6;

const $ = (id) => document.getElementById(id);
const stepLang = $('stepLang'), stepStudio = $('stepStudio'), selectedLangLabel = $('selectedLangLabel');
const changeLangBtn = $('changeLangBtn'), dropzone = $('dropzone'), refWavEl = $('refWav'), fileMeta = $('fileMeta');
const consentEl = $('consentCheck'), textEl = $('text'), txtFileEl = $('txtFile'), generateBtn = $('generate');
const statusEl = $('status'), outputPanel = $('outputPanel'), player = $('player');
const openDownload = $('openDownload'), gate = $('gate'), gateAdContainer = $('gateAdContainer'), saveBtn = $('save');
let fileName = '';
let gateTimer = null;
const langBtns = document.querySelectorAll('.lang-btn');

if (ADS_ENABLED) {
  // Scripts inside a template stay inactive, so copy them into the page to run them.
  $('monetagAd').content.querySelectorAll('script').forEach((tag) => {
    const script = document.createElement('script');
    [...tag.attributes].forEach(({ name, value }) => script.setAttribute(name, value));
    script.textContent = tag.textContent;
    document.head.appendChild(script);
  });
} else {
  $('adNotice').hidden = true;
  openDownload.textContent = 'Download WAV';
}

const worker = new Worker('./worker.js', { type: 'module' });

let selectedLang = null;
let packReady = false;
let isBusy = false;
let currentUrl = null;

const setStatus = (message) => { statusEl.textContent = message; };

// `message` overrides the default hint, so results and errors stay visible.
function updateReadyState(message) {
  // maxlength does not cover Paste or Open .txt, so trim here too.
  if (textEl.value.length > MAX_CHARS) textEl.value = textEl.value.slice(0, MAX_CHARS);
  $('charCount').textContent = `${textEl.value.length} / ${MAX_CHARS}`;
  const hasFile = Boolean(refWavEl.files?.[0]);
  const hasText = textEl.value.trim().length > 0;
  generateBtn.disabled = isBusy || !(packReady && hasFile && hasText && consentEl.checked);
  changeLangBtn.disabled = isBusy;

  if (typeof message === 'string') return setStatus(message);
  if (isBusy) return;
  if (!packReady) setStatus(`Loading ${selectedLangLabel.textContent}...`);
  else if (!hasFile || !hasText) setStatus('Add your voice and text.');
  else if (!consentEl.checked) setStatus('Check the permission box to continue.');
  else setStatus('Ready to generate speech.');
}

function finish(message) {
  isBusy = false;
  updateReadyState(message);
}

langBtns.forEach((btn) => btn.addEventListener('click', () => {
  langBtns.forEach((b) => b.classList.toggle('active', b === btn));
  selectedLang = btn.dataset.lang;
  selectedLangLabel.textContent = btn.dataset.label;
  packReady = false;
  stepLang.classList.add('hidden');
  stepStudio.classList.remove('hidden');
  worker.postMessage({ type: 'preload', lang: selectedLang });
  updateReadyState();
}));

changeLangBtn.addEventListener('click', () => {
  stepStudio.classList.add('hidden');
  stepLang.classList.remove('hidden');
});

['dragenter', 'dragover'].forEach((e) => dropzone.addEventListener(e, (ev) => {
  ev.preventDefault();
  dropzone.classList.add('dragover');
}));
['dragleave', 'drop'].forEach((e) => dropzone.addEventListener(e, () => dropzone.classList.remove('dragover')));

refWavEl.addEventListener('change', () => {
  const f = refWavEl.files?.[0];
  fileMeta.textContent = f ? `${f.name} (${(f.size / 1048576).toFixed(2)} MB)` : '';
  fileMeta.classList.toggle('visible', Boolean(f));
  updateReadyState();
});
consentEl.addEventListener('change', () => updateReadyState());
textEl.addEventListener('input', () => updateReadyState());

$('pasteBtn').addEventListener('click', async () => {
  try {
    const clip = await navigator.clipboard.readText();
    if (clip) { textEl.value = clip; updateReadyState(); }
  } catch {
    setStatus('Clipboard blocked. Paste into the text box instead.');
  }
});
$('openTxtBtn').addEventListener('click', () => txtFileEl.click());
txtFileEl.addEventListener('change', async () => {
  const f = txtFileEl.files?.[0];
  if (!f) return;
  textEl.value = await f.text();
  txtFileEl.value = '';
  updateReadyState();
});
$('clearBtn').addEventListener('click', () => { textEl.value = ''; updateReadyState(); });

async function decodeReferenceTo24kMono(file) {
  const ctx = new AudioContext();
  let decoded;
  try {
    decoded = await ctx.decodeAudioData(await file.arrayBuffer());
  } finally {
    await ctx.close();
  }
  if (decoded.duration < 2) throw new Error('Use a recording of at least 2 seconds.');

  const rate = 24000;
  const offline = new OfflineAudioContext(1, Math.floor(Math.min(decoded.duration, 20) * rate), rate);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start(0);
  return (await offline.startRendering()).getChannelData(0).slice();
}

function encodeWav(samples, sampleRate) {
  const view = new DataView(new ArrayBuffer(44 + samples.length * 2));
  const str = (off, s) => [...s].forEach((c, i) => view.setUint8(off + i, c.charCodeAt(0)));
  str(0, 'RIFF'); view.setUint32(4, 36 + samples.length * 2, true);
  str(8, 'WAVE'); str(12, 'fmt ');
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true); view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  str(36, 'data'); view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([view], { type: 'audio/wav' });
}

function timestampName() {
  const d = new Date();
  const p = (n) => String(n).padStart(2, '0');
  return `thriftoryd-${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}_${p(d.getHours())}-${p(d.getMinutes())}-${p(d.getSeconds())}.wav`;
}

function clearGateAd() {
  if (gateAdContainer) gateAdContainer.innerHTML = '';
}

function mountGateAd() {
  if (!gateAdContainer || gateAdContainer.querySelector('iframe')) return;
  if (MONETAG_DIRECT_LINK.includes('YOUR_MONETAG')) return;

  const iframe = document.createElement('iframe');
  iframe.src = MONETAG_DIRECT_LINK;
  iframe.title = 'Sponsored content';
  iframe.loading = 'eager';
  iframe.referrerPolicy = 'no-referrer';
  iframe.style.cssText = 'width:100%;height:220px;border:0;display:block;background:#0d101d;';
  gateAdContainer.appendChild(iframe);
}

function resetGate() {
  clearInterval(gateTimer);
  gateTimer = null;
  gate.close();
  clearGateAd();
  saveBtn.disabled = true;
  fileName = timestampName();
  openDownload.hidden = false;
}

function downloadAudio() {
  const link = document.createElement('a');
  link.href = currentUrl;
  link.download = fileName;
  link.click();
}

openDownload.addEventListener('click', () => {
  if (!ADS_ENABLED) return downloadAudio();
  gate.showModal();
  if (gateTimer) return; // Already counting or unlocked: don't reload the ad.
  mountGateAd();

  const end = Date.now() + COUNTDOWN_SECONDS * 1000;
  const tick = () => {
    const left = Math.max(0, Math.ceil((end - Date.now()) / 1000));
    $('count').textContent = left ? `Your download unlocks in ${left}s` : 'Your download is ready.';
    $('bar').value = COUNTDOWN_SECONDS - left;
    saveBtn.disabled = left > 0;
    if (!left) clearInterval(gateTimer);
  };
  gateTimer = setInterval(tick, 250);
  tick();
});

saveBtn.addEventListener('click', () => {
  downloadAudio();
  resetGate();
});
$('closeGate').addEventListener('click', () => gate.close());

worker.onmessage = ({ data }) => {
  if (data.type === 'status') setStatus(data.message);
  else if (data.type === 'ready') {
    if (data.lang !== selectedLang) return;
    packReady = true;
    updateReadyState();
  } else if (data.type === 'done') {
    if (currentUrl) URL.revokeObjectURL(currentUrl);
    const blob = encodeWav(data.audio, data.sampleRate);
    currentUrl = URL.createObjectURL(blob);
    player.src = currentUrl;
    outputPanel.classList.add('visible');
    player.play().catch(() => {});
    finish('Done. Play the preview or download your WAV.');
    resetGate();
  } else if (data.type === 'error') {
    finish(data.message);
  }
};
worker.onerror = () => finish('The speech engine failed to load. Check your connection and reload.');

generateBtn.addEventListener('click', async () => {
  const file = refWavEl.files?.[0];
  const text = textEl.value.trim();
  if (!packReady || !file || !text || !consentEl.checked) return;

  isBusy = true;
  updateReadyState('Preparing your voice recording...');
  try {
    const refPcm = await decodeReferenceTo24kMono(file);
    worker.postMessage({ type: 'synthesize', lang: selectedLang, text, refPcm,
      voiceKey: `${file.name}:${file.size}:${file.lastModified}` }, [refPcm.buffer]);
  } catch (err) {
    finish(`Could not use that audio: ${err.message}`);
  }
});
