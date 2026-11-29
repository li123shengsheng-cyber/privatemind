# PrivateMind — On-Device AI Toolkit

**Real AI. Zero servers.** Four working AI tools that run 100% in your browser — no server, no API key, no account, and no data ever leaves your device.

Built for **SLAY HACKS 2026** (Devpost). Original work, November 29, 2026.

## Try it

Open `index.html` in any modern browser (or serve the folder with any static server). The models download once from Hugging Face, then everything runs locally.

> **Live demo:** enable GitHub Pages on the repo (Settings → Pages → Deploy from branch → `main` / root) and the app is live at `https://<user>.github.io/<repo>/`.

## The four tools

| Tool | Model | What it does |
|---|---|---|
| **Sentiment Scanner** | DistilBERT fine-tuned on SST-2 (66M params, ~67 MB) | Judges whether text is positive or negative, with confidence bars |
| **Zero-Shot Sorter** | DistilBERT fine-tuned on MNLI (66M params, ~67 MB) | Sorts text into *your own* categories — no training data needed |
| **Smart Summarizer** | T5-small text-to-text model (60M params, ~75 MB) | Condenses long text into a short summary, with a copy button |
| **Question Answerer** | DistilBERT fine-tuned on SQuAD (66M params, ~67 MB) | Extracts the exact answer span from any passage you paste, with a confidence score — it never invents an answer |

## How it works

- Built with [Transformers.js](https://huggingface.co/docs/transformers.js) (`@xenova/transformers@2.17.2`) and ONNX Runtime Web — real transformer neural networks compiled to WebAssembly, running on your device.
- Models are lazy-loaded per tool and cached by the browser, so the second run is instant.
- **Privacy proof:** open the Network tab, run any tool, and watch — after the one-time model download, **zero requests leave your device** while your text is analysed. The header shows a live counter of network requests during the last run.
- Sample texts included for every tool; `Ctrl+Enter` runs the active tool.

## Tech

- Vanilla HTML/CSS/JS — no build step, no framework, no backend.
- The library and its ONNX wasm binaries are vendored in `vendor/` (`@xenova/transformers@2.17.2`), so the app has no CDN dependency at runtime — only the model files come from Hugging Face, once, then cached.
- Models (all open, from Hugging Face `Xenova`):
  - `Xenova/distilbert-base-uncased-finetuned-sst-2-english`
  - `Xenova/distilbert-base-uncased-mnli`
  - `Xenova/t5-small`
  - `Xenova/distilbert-base-uncased-distilled-squad`

## Verification

Verified 2026-11-29 in headless Chrome (puppeteer-core) — see `../verification-report.json` and `../screenshots/`:
- Page loads with zero console errors and zero failed requests.
- Sentiment: glowing review → **Positive, 99%+**; angry complaint → **Negative**.
- Zero-shot: business news → **business** as top label.
- Question answering: "What runs on your device?" → **"DistilBERT and T5"** extracted from the passage, 57% confidence.
- Summariser: news article → coherent summary mentioning the market reopening.
- Mobile 390px viewport: no horizontal overflow.

Known limitations (see `../NOTES.md` for detail):
- First run downloads the model for that tool (67–75 MB) — a progress bar is shown.
- Summarisation quality depends on input length; very short text (<30 words) is rejected with a hint.
- Question answering needs a passage of at least ~20 words; very low-confidence answers are flagged with a hint to rephrase.
- Requires a browser with WebAssembly; very old browsers are not supported.

## License

MIT — code is original work by the author, November 2026. Models are used under their respective open licenses via Hugging Face.
