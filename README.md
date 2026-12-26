# anki-maker

Generate Anki flashcards from topics, text files, or PDFs using local or cloud LLMs — with both a CLI (`generate_anki_cards.py`) and a local Flask web interface (`app.py`).

## Features

- **Multiple LLM backends**: Ollama (local), OpenAI, Anthropic Claude, and Google Gemini
- **Flexible inputs**: topic prompt, `.txt` / `.md` notes, or PDFs (with optional page range selection and OCR fallback via Tesseract for scanned PDFs)
- **Multiple export modes**:
  - Push directly to a running Anki desktop app via **AnkiConnect**
  - Export a standalone `.apkg` deck (`genanki`)
  - Export plain `.txt` for manual Anki import
- **Card types & controls**: basic or cloze cards, custom study priorities, tags, nested decks (`Subject::Topic`), and `--dry-run` JSON preview
- **Optional visual aids**: fetch openly licensed explanatory images from Wikimedia Commons when helpful (`--with-images`)
- **Deck analysis & cleanup**: detect near-duplicate notes, flag card-quality issues, save resumable state, and apply fixes interactively or via the web UI

## Quickstart

```bash
git clone https://github.com/dnoel5/anki-maker.git
cd anki-maker
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Optional system dependency**: For OCR on scanned PDFs, install Tesseract (`sudo apt install tesseract-ocr` / `brew install tesseract`).

### Web UI

```bash
python app.py
# Open http://127.0.0.1:5050
```

Set `HOST=0.0.0.0` only if you want to reach the UI from another device on your local network.

### CLI Examples

```bash
# Local Ollama model (default backend)
python generate_anki_cards.py --topic "x86 assembly registers" \
  --backend ollama --model qwen3:8b --num-cards 8

# From a PDF page range, exported as a standalone .apkg deck
python generate_anki_cards.py --input lecture_slides.pdf --pdf-pages 5-25 \
  --deck "Physics::E&M" --output apkg --apkg-path em_deck.apkg

# Cloud backend (reads API key from environment)
export OPENAI_API_KEY="sk-..."   # or ANTHROPIC_API_KEY / GEMINI_API_KEY
python generate_anki_cards.py --topic "Krebs cycle" \
  --backend openai --deck "Biochem::Metabolism"

# Preview JSON output without touching Anki
python generate_anki_cards.py --topic "HTTP status codes" --dry-run
```

Run `python generate_anki_cards.py --help` to see all generation, analysis, and resume options.

## Environment Variables

| Variable | Purpose | Default |
|---|---|---|
| `OLLAMA_HOST` | Ollama API base URL (or pass `--ollama-host`) | `http://localhost:11434` |
| `ANKICONNECT_URL` | AnkiConnect HTTP endpoint | `http://127.0.0.1:8765` |
| `OPENAI_API_KEY` | Required for `--backend openai` | — |
| `ANTHROPIC_API_KEY` | Required for `--backend claude` | — |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | Required for `--backend gemini` | — |
| `HOST` | Bind address for `app.py` | `127.0.0.1` |

## Architecture & Design Notes

- **Decoupled engine + UI**: `generate_anki_cards.py` contains the extraction, prompting, retry/JSON-parsing, deduplication, and Anki delivery logic; `app.py` wraps it in a lightweight Flask server with background job tracking for long-running deck analyses.
- **Resumable batch jobs**: Long deck analyses persist intermediate state so interrupted runs can resume without re-calling the LLM on already processed notes.
- **Safe defaults**: Cloud credentials are read strictly from environment variables, the web server binds to localhost by default, and `--dry-run` lets you inspect generated cards before importing.

## License

MIT — see [LICENSE](LICENSE).
