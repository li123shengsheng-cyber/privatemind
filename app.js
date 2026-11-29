// PrivateMind — On-Device AI Toolkit
// All inference runs locally in the browser via Transformers.js (ONNX Runtime Web).
// The library + ONNX wasm binaries are vendored in ./vendor/ (no CDN dependency);
// models are downloaded once from Hugging Face Hub, then cached by the browser.
// No server, no API key, no data ever leaves this tab.
import { pipeline, env } from './vendor/transformers.js';

// Keep the library quiet about its telemetry-free defaults; models come from HF Hub.
env.allowLocalModels = false;
// Point the ONNX runtime at the vendored wasm binaries (same folder as the lib).
env.backends.onnx.wasm.wasmPaths = './vendor/';

const MODELS = {
  sentiment: 'Xenova/distilbert-base-uncased-finetuned-sst-2-english',
  zerosht: 'Xenova/distilbert-base-uncased-mnli',
  summary: 'Xenova/t5-small',
  qa: 'Xenova/distilbert-base-uncased-distilled-squad',
};
const TASKS = {
  sentiment: 'text-classification',
  zerosht: 'zero-shot-classification',
  summary: 'text2text-generation',
  qa: 'question-answering',
};

const pipes = {};          // tool -> loaded pipeline (lazy, cached)
const loading = {};        // tool -> in-flight load promise
const state = { ready: {}, lastResult: {}, lastError: {}, lastRunRequests: null, lastRunMs: null };
window.__privatemind = state; // test hook for automated verification

// ---------- helpers ----------
const $ = (id) => document.getElementById(id);
const esc = (s) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const pct = (x) => (x * 100).toFixed(1) + '%';
const resourceCount = () => performance.getEntriesByType('resource').length;

function setStatus(tool, kind, text) {
  const el = $('status-' + tool);
  const dotClass = kind === 'ready' ? 'ready' : kind === 'loading' ? 'loading' : kind === 'error' ? 'error' : 'idle';
  el.innerHTML = `<span class="status-dot ${dotClass}"></span>${esc(text)}`;
}
function setProgress(tool, frac) {
  const bar = $('progress-' + tool);
  if (frac == null) { bar.hidden = true; return; }
  bar.hidden = false;
  bar.querySelector('.progress-bar').style.width = Math.round(frac * 100) + '%';
}

async function getPipeline(tool) {
  if (pipes[tool]) return pipes[tool];
  if (loading[tool]) return loading[tool];
  loading[tool] = (async () => {
    setStatus(tool, 'loading', 'Downloading model… (first run only)');
    const pipe = await pipeline(TASKS[tool], MODELS[tool], {
      progress_callback: (p) => {
        if (p.status === 'progress' && p.total) {
          setProgress(tool, p.loaded / p.total);
          setStatus(tool, 'loading', `Downloading model… ${Math.round((p.loaded / p.total) * 100)}%`);
        } else if (p.status === 'initiate') {
          setStatus(tool, 'loading', 'Downloading model…');
        } else if (p.status === 'done') {
          setProgress(tool, null);
        }
      },
    });
    setProgress(tool, null);
    setStatus(tool, 'ready', 'Model ready — running on your device');
    state.ready[tool] = true;
    pipes[tool] = pipe;
    return pipe;
  })();
  return loading[tool];
}

async function runTool(tool, fn) {
  const btn = $('run-' + tool);
  const resultEl = $('result-' + tool);
  btn.disabled = true;
  try {
    const t0 = performance.now();
    const reqBefore = resourceCount();
    const out = await fn();
    const ms = Math.round(performance.now() - t0);
    const reqs = resourceCount() - reqBefore;
    state.lastRunRequests = reqs;
    state.lastRunMs = ms;
    $('stat-reqs').textContent = String(reqs);
    return { out, ms, reqs };
  } finally {
    btn.disabled = false;
  }
}

function timingLine(ms, reqs) {
  return `<p class="timing">⚡ Ran on-device in ${(ms / 1000).toFixed(1)}s · ${reqs} network request${reqs === 1 ? '' : 's'} during inference (your text never left this tab)</p>`;
}

// ---------- tabs ----------
document.querySelectorAll('.tab').forEach((tab) => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach((t) => { t.classList.remove('active'); t.setAttribute('aria-selected', 'false'); });
    document.querySelectorAll('.panel').forEach((p) => p.classList.remove('active'));
    tab.classList.add('active');
    tab.setAttribute('aria-selected', 'true');
    $('panel-' + tab.dataset.tool).classList.add('active');
  });
});

// ---------- sample chips ----------
// A chip fills its target field; if it also names a second target (data-target2 /
// data-sample2), that field is filled too — used by the Q&A tool to pair a
// passage with its matching question.
document.querySelectorAll('.chip').forEach((chip) => {
  chip.addEventListener('click', () => {
    const target = chip.closest('.chips').dataset.target;
    $(target).value = chip.dataset.sample;
    if (chip.dataset.target2 && chip.dataset.sample2) $(chip.dataset.target2).value = chip.dataset.sample2;
    $(target).focus();
  });
});

// ---------- Ctrl+Enter to run ----------
// The tool is derived from the enclosing panel, so it works for every tool
// even when a panel has more than one input (the Q&A panel has two).
document.querySelectorAll('textarea, #qa-question').forEach((ta) => {
  ta.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      const tool = ta.closest('.panel').id.replace('panel-', '');
      $('run-' + tool).click();
    }
  });
});

// ---------- SENTIMENT ----------
$('run-sentiment').addEventListener('click', async () => {
  const text = $('sentiment-input').value.trim();
  const resultEl = $('result-sentiment');
  if (!text) { resultEl.innerHTML = '<p class="result-error">Please type or paste some text first.</p>'; return; }
  resultEl.innerHTML = '<p class="result-empty">Analysing… (first run downloads the model, ~67 MB)</p>';
  try {
    const clf = await getPipeline('sentiment');
    const { out, ms, reqs } = await runTool('sentiment', async () => clf(text, { topk: 2 }));
    state.lastResult.sentiment = out;
    const top = out[0];
    const isPos = top.label === 'POSITIVE';
    const posScore = isPos ? top.score : (out[1] ? out[1].score : 1 - top.score);
    const negScore = isPos ? (out[1] ? out[1].score : 1 - top.score) : top.score;
    resultEl.innerHTML = `
      <div class="verdict">
        <span class="verdict-emoji">${isPos ? '😀' : '😞'}</span>
        <span class="verdict-label ${isPos ? 'positive' : 'negative'}">${isPos ? 'Positive' : 'Negative'}</span>
        <span class="verdict-score">confidence ${pct(top.score)}</span>
      </div>
      <div class="bar-row"><span class="bar-label">👍 Positive</span><div class="bar-track"><div class="bar-fill positive" style="width:${pct(posScore)}"></div></div><span class="bar-val">${pct(posScore)}</span></div>
      <div class="bar-row"><span class="bar-label">👎 Negative</span><div class="bar-track"><div class="bar-fill negative" style="width:${pct(negScore)}"></div></div><span class="bar-val">${pct(negScore)}</span></div>
      ${timingLine(ms, reqs)}`;
  } catch (err) {
    state.lastError.sentiment = String(err);
    setStatus('sentiment', 'error', 'Model failed to load — check connection and retry');
    resultEl.innerHTML = `<p class="result-error">Couldn’t load the model: ${esc(err.message || String(err))}. Please check your connection and try again.</p>`;
  }
});

// ---------- ZERO-SHOT ----------
$('run-zerosht').addEventListener('click', async () => {
  const text = $('zerosht-input').value.trim();
  const labels = $('zerosht-labels').value.split(',').map((s) => s.trim()).filter(Boolean);
  const resultEl = $('result-zerosht');
  if (!text) { resultEl.innerHTML = '<p class="result-error">Please type or paste some text first.</p>'; return; }
  if (labels.length < 2) { resultEl.innerHTML = '<p class="result-error">Please enter at least two categories, separated by commas.</p>'; return; }
  resultEl.innerHTML = '<p class="result-empty">Sorting… (first run downloads the model, ~67 MB)</p>';
  try {
    const clf = await getPipeline('zerosht');
    const { out, ms, reqs } = await runTool('zerosht', async () => clf(text, labels));
    state.lastResult.zerosht = out;
    const rows = out.labels.map((label, i) => `
      <div class="bar-row"><span class="bar-label">${esc(label)}</span><div class="bar-track"><div class="bar-fill neutral" style="width:${pct(out.scores[i])}"></div></div><span class="bar-val">${pct(out.scores[i])}</span></div>`).join('');
    resultEl.innerHTML = `
      <div class="verdict">
        <span class="verdict-emoji">🏷️</span>
        <span class="verdict-label" style="color:var(--accent2)">Best fit: ${esc(out.labels[0])}</span>
        <span class="verdict-score">confidence ${pct(out.scores[0])}</span>
      </div>
      ${rows}
      ${timingLine(ms, reqs)}`;
  } catch (err) {
    state.lastError.zerosht = String(err);
    setStatus('zerosht', 'error', 'Model failed to load — check connection and retry');
    resultEl.innerHTML = `<p class="result-error">Couldn’t load the model: ${esc(err.message || String(err))}. Please check your connection and try again.</p>`;
  }
});

// ---------- SUMMARISER ----------
$('run-summary').addEventListener('click', async () => {
  const text = $('summary-input').value.trim();
  const resultEl = $('result-summary');
  if (!text) { resultEl.innerHTML = '<p class="result-error">Please paste some text first.</p>'; return; }
  if (text.split(/\s+/).length < 30) {
    resultEl.innerHTML = '<p class="result-error">That text is quite short — summarisation works best with at least ~30 words.</p>';
    return;
  }
  resultEl.innerHTML = '<p class="result-empty">Summarising… (first run downloads the model, ~75 MB)</p>';
  try {
    const sum = await getPipeline('summary');
    const { out, ms, reqs } = await runTool('summary', async () =>
      sum('summarize: ' + text, { max_new_tokens: 80, min_length: 20, num_beams: 1 }));
    const summary = out[0].summary_text || out[0].generated_text;
    state.lastResult.summary = summary;
    const origWords = text.split(/\s+/).length;
    const sumWords = summary.split(/\s+/).length;
    resultEl.innerHTML = `
      <p class="summary-text">“${esc(summary)}”</p>
      <div class="result-actions">
        <button class="btn btn-ghost" id="copy-summary">📋 Copy summary</button>
        <span class="hint">${origWords} words → ${sumWords} words (${Math.round((1 - sumWords / origWords) * 100)}% shorter)</span>
      </div>
      ${timingLine(ms, reqs)}`;
    $('copy-summary').addEventListener('click', async (e) => {
      try { await navigator.clipboard.writeText(summary); e.target.textContent = '✓ Copied!'; }
      catch { e.target.textContent = 'Copy failed — select the text manually'; }
    });
  } catch (err) {
    state.lastError.summary = String(err);
    setStatus('summary', 'error', 'Model failed to load — check connection and retry');
    resultEl.innerHTML = `<p class="result-error">Couldn’t load the model: ${esc(err.message || String(err))}. Please check your connection and try again.</p>`;
  }
});

// ---------- QUESTION ANSWERER ----------
$('run-qa').addEventListener('click', async () => {
  const context = $('qa-context').value.trim();
  const question = $('qa-question').value.trim();
  const resultEl = $('result-qa');
  if (!context) { resultEl.innerHTML = '<p class="result-error">Please paste a passage first — the model finds its answer inside that text.</p>'; return; }
  if (!question) { resultEl.innerHTML = '<p class="result-error">Please ask a question about the passage.</p>'; return; }
  if (context.split(/\s+/).length < 20) {
    resultEl.innerHTML = '<p class="result-error">That passage is quite short — question answering works best with at least ~20 words of context.</p>';
    return;
  }
  resultEl.innerHTML = '<p class="result-empty">Reading the passage… (first run downloads the model, ~67 MB)</p>';
  try {
    const answerer = await getPipeline('qa');
    const { out, ms, reqs } = await runTool('qa', async () => answerer(question, context));
    state.lastResult.qa = out;
    const lowConfidence = out.score < 0.2;
    resultEl.innerHTML = `
      <div class="verdict">
        <span class="verdict-emoji">🔍</span>
        <span class="verdict-label" style="color:var(--accent2)">Answer</span>
        <span class="verdict-score">confidence ${pct(out.score)}</span>
      </div>
      <p class="summary-text">“${esc(out.answer)}”</p>
      <div class="bar-row"><span class="bar-label">Confidence</span><div class="bar-track"><div class="bar-fill neutral" style="width:${pct(out.score)}"></div></div><span class="bar-val">${pct(out.score)}</span></div>
      ${lowConfidence ? '<p class="result-error" style="margin-top:10px">Low confidence — the answer may not be in this passage. Try rephrasing the question or adding more context.</p>' : ''}
      <div class="result-actions">
        <button class="btn btn-ghost" id="copy-qa">📋 Copy answer</button>
        <span class="hint">Extracted verbatim from your passage — the model never invents text</span>
      </div>
      ${timingLine(ms, reqs)}`;
    $('copy-qa').addEventListener('click', async (e) => {
      try { await navigator.clipboard.writeText(out.answer); e.target.textContent = '✓ Copied!'; }
      catch { e.target.textContent = 'Copy failed — select the text manually'; }
    });
  } catch (err) {
    state.lastError.qa = String(err);
    setStatus('qa', 'error', 'Model failed to load — check connection and retry');
    resultEl.innerHTML = `<p class="result-error">Couldn’t load the model: ${esc(err.message || String(err))}. Please check your connection and try again.</p>`;
  }
});
