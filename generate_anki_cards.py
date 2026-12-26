#!/usr/bin/env python3
"""
generate_anki_cards.py

Generate Anki flashcards from a topic or source text using either
OpenAI (ChatGPT) or a local Ollama model, then add them to Anki.

Two delivery modes:
  1. AnkiConnect (default) - pushes cards straight into a running Anki
     instance. Requires the "AnkiConnect" add-on (code: 2055492159)
     installed in Anki, with Anki open.
  2. .apkg export (--output apkg) - builds a standalone Anki deck file
     you can double-click / import manually. Does not require Anki
     to be running. Requires the `genanki` package.

Usage examples:
  # Using ChatGPT (needs OPENAI_API_KEY env var)
  python generate_anki_cards.py --topic "Krebs cycle" --num-cards 10 \
      --backend openai --deck "Biochem::Metabolism"

  # Using Claude (needs ANTHROPIC_API_KEY env var)
  python generate_anki_cards.py --topic "Krebs cycle" --backend claude \
      --model claude-sonnet-5 --deck "Biochem::Metabolism"

  # Using Gemini (needs GEMINI_API_KEY env var)
  python generate_anki_cards.py --topic "Krebs cycle" --backend gemini

  # Using a local Ollama model
  python generate_anki_cards.py --topic "x86 assembly registers" \
      --backend ollama --model qwen3:8b --num-cards 8

  # From a text file instead of a topic, exporting to .apkg
  python generate_anki_cards.py --input notes.txt --output apkg \
      --deck "Physics::E&M" --backend ollama

  # From a PDF (text is extracted automatically)
  python generate_anki_cards.py --input lecture_slides.pdf \
      --backend ollama --deck "Physics::E&M" --num-cards 15

  # Only a page range of a PDF (1-indexed, inclusive)
  python generate_anki_cards.py --input textbook_ch4.pdf --pdf-pages 12-30

  # Export a plain .txt file for Anki's File > Import
  python generate_anki_cards.py --topic "cranial nerves" --output txt \
      --txt-path cranial_nerves.txt

  # Cloze cards instead of basic front/back
  python generate_anki_cards.py --topic "cranial nerves" --card-type cloze

  # Steer what gets covered/emphasized
  python generate_anki_cards.py --topic "WWII Pacific theater" \
      --priorities "prioritize causes and turning points over exact dates; skip minor battles"

  # Let the model decide how many cards the material actually supports
  python generate_anki_cards.py --input textbook_ch4.pdf --num-cards auto

  # Scanned book/slides with no text layer — OCR the pages that need it
  python generate_anki_cards.py --input scanned_chapter.pdf --ocr \
      --pdf-pages 5-40 --backend ollama

  # Let the model attach explanatory images where they'd actually help
  # (anatomy, diagrams) — pulled from Wikimedia Commons, openly licensed
  python generate_anki_cards.py --topic "cranial nerves" --with-images

Setup:
  pip install requests
  pip install genanki                     # only needed for --output apkg
  pip install pymupdf                     # needed for any --input *.pdf
  pip install pytesseract Pillow          # only needed for --ocr
  # --ocr also needs the tesseract binary itself (pip can't install this part):
  #   Linux:   apt install tesseract-ocr
  #   Mac:     brew install tesseract
  #   Windows: https://github.com/UB-Mannheim/tesseract/wiki
  export OPENAI_API_KEY=sk-...    # only needed for --backend openai
  export ANTHROPIC_API_KEY=sk-... # only needed for --backend claude
  export GEMINI_API_KEY=...       # only needed for --backend gemini
"""

import argparse
import io
import json
import os
import random
import re
import sys
import tempfile
import textwrap
import urllib.request
import urllib.error
import urllib.parse
import base64

ANKICONNECT_URL = os.environ.get("ANKICONNECT_URL", "http://127.0.0.1:8765")


class CardGenError(Exception):
    """Raised for any recoverable error in generation/export so callers
    (the CLI or a web app) can decide how to present it."""
    pass


# --------------------------------------------------------------------------
# Input material loading
# --------------------------------------------------------------------------

def parse_page_range(spec: str, max_page: int):
    """'12-30' -> (12, 30) 1-indexed inclusive. '5' -> (5, 5)."""
    spec = spec.strip()
    if "-" in spec:
        start_s, end_s = spec.split("-", 1)
        start, end = int(start_s), int(end_s)
    else:
        start = end = int(spec)
    start = max(1, start)
    end = min(max_page, end)
    if start > end:
        raise CardGenError(f"Invalid --pdf-pages range: {spec}")
    return start, end


def ocr_page(fitz_module, Image, doc, page_index: int, lang: str = "eng") -> str:
    """Render one page to an image and run OCR on it. Requires pymupdf,
    pytesseract, Pillow (pip), and the tesseract binary on the system
    (apt install tesseract-ocr / brew install tesseract / Windows installer)."""
    try:
        import pytesseract
    except ImportError:
        raise CardGenError(
            "pytesseract is required for OCR. Install with: pip install pytesseract Pillow\n"
            "You also need the tesseract binary itself: "
            "`apt install tesseract-ocr` (Linux), `brew install tesseract` (Mac), "
            "or the installer at https://github.com/UB-Mannheim/tesseract/wiki (Windows)."
        )

    page = doc[page_index]
    # 300 DPI-equivalent zoom for decent OCR accuracy without huge images.
    pix = page.get_pixmap(matrix=fitz_module.Matrix(300 / 72, 300 / 72))
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    try:
        return pytesseract.image_to_string(img, lang=lang).strip()
    except Exception as e:
        raise CardGenError(
            f"OCR failed on page {page_index + 1} ({e}). "
            f"Is the tesseract binary installed and on PATH?"
        )


def extract_pdf_text(path: str, page_range: str = None, ocr: bool = False, ocr_lang: str = "eng") -> str:
    try:
        import fitz as fitz_module
    except ImportError:
        raise CardGenError("pymupdf is required for PDF input. Install with: pip install pymupdf")

    Image = None
    if ocr:
        try:
            from PIL import Image as PILImage
            Image = PILImage
        except ImportError:
            raise CardGenError("Pillow is required for OCR. Install with: pip install Pillow")

    doc = fitz_module.open(path)
    total_pages = doc.page_count
    if total_pages == 0:
        raise CardGenError(f"'{path}' has no pages.")

    if page_range:
        start, end = parse_page_range(page_range, total_pages)
    else:
        start, end = 1, total_pages

    chunks = []
    ocr_page_count = 0
    empty_pages = []
    for i in range(start - 1, end):
        text = (doc[i].get_text() or "").strip()
        if not text and ocr:
            text = ocr_page(fitz_module, Image, doc, i, ocr_lang)
            if text:
                ocr_page_count += 1
        if text:
            chunks.append(text)
        else:
            empty_pages.append(i + 1)

    full_text = "\n\n".join(chunks)
    if not full_text.strip():
        hint = "" if ocr else " It looks like a scanned/image-only PDF — retry with ocr=True (--ocr on the CLI) to OCR it."
        raise CardGenError(
            f"No extractable text found in '{path}' (pages {start}-{end}).{hint}"
        )

    msg = f"Extracted text from pages {start}-{end} of {total_pages} in '{path}' ({len(full_text)} characters)."
    if ocr_page_count:
        msg += f" OCR'd {ocr_page_count} page(s) with no text layer."
    if empty_pages:
        msg += f" {len(empty_pages)} page(s) yielded nothing: {empty_pages[:10]}{'…' if len(empty_pages) > 10 else ''}."
    print(msg)
    return full_text


def load_material(args) -> str:
    if args.topic:
        return args.topic

    path = args.input
    if path.lower().endswith(".pdf"):
        return extract_pdf_text(path, args.pdf_pages, getattr(args, "ocr", False), getattr(args, "ocr_lang", "eng"))

    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# --------------------------------------------------------------------------
# LLM backends
# --------------------------------------------------------------------------

def build_prompt(topic_or_text, num_cards, card_type: str, priorities: str = "",
                  with_images: bool = False) -> str:
    """num_cards is an int for a fixed count, or None/"auto" to let the
    model decide how many cards the material actually supports."""
    auto_mode = num_cards is None or (isinstance(num_cards, str) and num_cards.strip().lower() == "auto")

    if card_type == "cloze":
        format_instructions = (
            'Each item must have a single field "text" containing a cloze '
            'deletion sentence using Anki cloze syntax, e.g. '
            '"The powerhouse of the cell is the {{c1::mitochondria}}." '
            'Use only c1 (one deletion per card).'
        )
        example = '[{"text": "The capital of France is {{c1::Paris}}."}]'
    else:
        format_instructions = (
            'Each item must have exactly two fields: "front" (the question '
            'or prompt) and "back" (the answer, concise but complete).'
        )
        example = '[{"front": "What is the powerhouse of the cell?", "back": "The mitochondria."}]'

    image_instructions = ""
    if with_images:
        image_instructions = (
            ' Additionally, ONLY for cards where a real image would genuinely '
            'aid understanding — an anatomical structure, a diagram of a process, '
            'a labeled figure — add an "image_query" field with a short, specific '
            'search phrase for finding that image (e.g. "sagittal section heart '
            'anatomy", "insulin signaling pathway diagram"). Leave this field out '
            'entirely for cards where a picture wouldn\'t add anything real (pure '
            'definitions, dates, dosage numbers, etc.) — most cards should NOT '
            'have this field. Never invent a query just to have one.'
        )

    if auto_mode:
        count_instruction = (
            "Decide the number of cards yourself, based on how much distinct, "
            "testable material is actually in the text below. Don't pad with "
            "filler cards to hit a round number, and don't skip real content "
            "to keep the count low — one card per atomic fact or concept, "
            "how many that ends up being is up to you."
        )
    else:
        count_instruction = f"Generate exactly {num_cards} high-quality flashcards."

    priorities_block = ""
    if priorities.strip():
        priorities_block = textwrap.dedent(f"""

        Priorities for this batch (follow these when deciding what to
        cover and how to weight it — use them to choose which facts in
        the material earn a card and which don't, not just as a topic
        filter):
        \"\"\"
        {priorities.strip()}
        \"\"\"
        """)

    return textwrap.dedent(f"""
        You are an expert flashcard writer creating spaced-repetition study
        cards for Anki. Based on the material below, {count_instruction}

        Rules:
        - Test one atomic fact or concept per card. Avoid vague or compound
          questions.
        - {format_instructions}{image_instructions}
        - Respond with ONLY a raw JSON array of objects, no markdown fences,
          no commentary, no explanation before or after.
        - Example of the exact shape expected: {example}
        {priorities_block}

        Material:
        \"\"\"
        {topic_or_text}
        \"\"\"
    """).strip()


def call_openai(prompt: str, model: str) -> str:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise CardGenError("Error: OPENAI_API_KEY environment variable is not set.")

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.5,
    }
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise CardGenError(f"OpenAI API error: {e.code} {e.read().decode('utf-8')}")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CardGenError(f"Could not reach OpenAI ({e}). Check your network connection and try again.")
    return data["choices"][0]["message"]["content"]


def call_ollama(prompt: str, model: str, host: str) -> str:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        # Constrains decoding to valid JSON instead of just hoping the
        # model follows the prompt's formatting instructions.
        "format": "json",
    }
    req = urllib.request.Request(
        f"{host}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CardGenError(
            f"Could not reach Ollama at {host}, or it timed out after 10 minutes ({e}). "
            f"Is `ollama serve` running and is the model pulled? Large batches on a "
            f"CPU-only or heavily loaded model can genuinely take this long — try a "
            f"smaller --analyze-chunk-size / chunk_size, or a smaller/faster model."
        )
    return data["message"]["content"]


def call_claude(prompt: str, model: str) -> str:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise CardGenError("Error: ANTHROPIC_API_KEY environment variable is not set.")

    payload = {
        "model": model,
        "max_tokens": 4096,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        "https://api.anthropic.com/v1/messages",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise CardGenError(f"Claude API error: {e.code} {e.read().decode('utf-8')}")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CardGenError(f"Could not reach the Claude API ({e}). Check your network connection and try again.")
    return "".join(block.get("text", "") for block in data.get("content", []))


def call_gemini(prompt: str, model: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise CardGenError("Error: GEMINI_API_KEY (or GOOGLE_API_KEY) environment variable is not set.")

    payload = {"contents": [{"parts": [{"text": prompt}]}]}
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise CardGenError(f"Gemini API error: {e.code} {e.read().decode('utf-8')}")
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CardGenError(f"Could not reach the Gemini API ({e}). Check your network connection and try again.")

    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts)
    except (KeyError, IndexError):
        raise CardGenError(f"Unexpected Gemini response shape: {json.dumps(data)[:500]}")


def normalize_item(item):
    """Models occasionally nest the actual front/back/text fields under an
    extra wrapper key instead of putting them at the top level — e.g.
    {"id": 1, "issue": "...", "suggested_fix": {"front": ..., "back": ...}}
    instead of {"id": 1, "issue": "...", "front": ..., "back": ...}. Flatten
    any of these known wrapper names so downstream code always finds the
    fields where it expects them."""
    if not isinstance(item, dict):
        return item
    for wrapper_key in ("suggested_fix", "fix", "suggestion", "suggested", "rewrite", "corrected"):
        nested = item.get(wrapper_key)
        if isinstance(nested, dict):
            item = {**item}
            del item[wrapper_key]
            for k, v in nested.items():
                item.setdefault(k, v)
    return item


def looks_like_card_or_issue(d: dict) -> bool:
    """True if a dict has the shape of a flashcard or a deck-analysis
    issue, once normalized — used to rescue a model returning one bare
    object instead of a properly wrapped single-item array."""
    return bool({"front", "back", "text", "issue"} & d.keys())


def filter_valid_items(items) -> list:
    """After json.loads, an array's elements should each be an object
    (a card or an issue) — but a model can still put a bare string, number,
    or null inside an otherwise well-formed array. Those have no reliable
    id/field structure to recover, so drop them (with a visible warning)
    rather than let a non-dict item crash everything downstream that
    assumes dicts (report building, the web UI, apply-fix, resume)."""
    result = []
    dropped = 0
    for item in items:
        normalized = normalize_item(item)
        if isinstance(normalized, dict):
            result.append(normalized)
        else:
            dropped += 1
    if dropped:
        print(f"Warning: dropped {dropped} malformed item(s) from model output "
              f"(not a JSON object): {items!r:.200}")
    return result


def extract_json_array(text: str) -> list:
    """LLMs sometimes wrap JSON in markdown fences, add stray text,
    (with Ollama's format=json) wrap the array in a top-level object like
    {"cards": [...]}, nest fields under an extra wrapper key, or return one
    bare object instead of a single-item array. Handle all of those and
    return a flat list of normalized items."""
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    text = text.strip()

    # Try a clean parse first; unwrap a top-level object to find the list inside.
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return filter_valid_items(parsed)
        if isinstance(parsed, dict):
            if not parsed:
                # Empty object — some models say "nothing to report" this
                # way instead of an empty array. Valid for analysis (zero
                # issues found in a batch); an empty generation result
                # still surfaces upstream since it just yields zero cards.
                return []
            for value in parsed.values():
                if isinstance(value, list):
                    return filter_valid_items(value)
            # Some models return one item as a bare object instead of a
            # single-item array. If it looks like a real card/issue once
            # normalized, wrap it.
            normalized = normalize_item(parsed)
            if looks_like_card_or_issue(normalized):
                return [normalized]
    except json.JSONDecodeError:
        pass

    # Fall back to slicing out the first [...] block from noisier output.
    start = text.find("[")
    end = text.rfind("]")
    if start == -1 or end == -1:
        raise CardGenError(f"Could not find a JSON array in model output:\n{text}")
    try:
        parsed = json.loads(text[start:end + 1])
        return filter_valid_items(parsed)
    except json.JSONDecodeError as e:
        raise CardGenError(f"Failed to parse model output as JSON ({e}):\n{text}")


DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "ollama": "qwen3:8b",
    "claude": "claude-haiku-4-5-20251001",
    "gemini": "gemini-3.5-flash-lite",
}


def generate_raw(prompt: str, backend: str, model: str = None, ollama_host: str = "http://localhost:11434") -> tuple:
    """Dispatch to the right backend. Returns (raw_text, model_used)."""
    model = model or DEFAULT_MODELS[backend]
    if backend == "openai":
        raw = call_openai(prompt, model)
    elif backend == "claude":
        raw = call_claude(prompt, model)
    elif backend == "gemini":
        raw = call_gemini(prompt, model)
    else:
        raw = call_ollama(prompt, model, ollama_host)
    return raw, model


CORRECTION_NOTE = (
    "\n\nIMPORTANT: your previous response did not follow the required format. "
    "Do not answer any question found in the material, do not explain anything, "
    "and do not return a single bare object. Respond with ONLY a raw JSON array "
    "of objects, e.g. [{...}, {...}] — nothing else, no matter what the "
    "material looks like."
)


def generate_cards_with_retry(prompt: str, backend: str, model: str = None,
                               ollama_host: str = "http://localhost:11434",
                               max_retries: int = 1) -> tuple:
    """Wraps generate_raw + extract_json_array with automatic retries: if the
    model ignores the format (common with weaker local models — e.g. it
    answers a question found in the material instead of generating cards),
    retry with a firmer corrective prompt before giving up. Returns
    (cards, model_used)."""
    last_error = None
    current_prompt = prompt
    for attempt in range(max_retries + 1):
        raw, model_used = generate_raw(current_prompt, backend, model, ollama_host)
        try:
            cards = extract_json_array(raw)
            return cards, model_used
        except CardGenError as e:
            last_error = e
            if attempt < max_retries:
                print(f"Retrying generation (attempt {attempt + 2}/{max_retries + 1}) "
                      f"after unparseable output...")
                current_prompt = prompt + CORRECTION_NOTE
    raise last_error


# --------------------------------------------------------------------------
# Explanatory images (Wikimedia Commons — openly licensed, no API key)
# --------------------------------------------------------------------------

def search_wikimedia_image(query: str) -> dict:
    """Search Wikimedia Commons for an openly-licensed image matching query.
    Returns {"url": ..., "title": ..., "license": ...} or None if nothing
    usable turned up. No API key needed — this is a public MediaWiki API.
    Deliberately conservative: only returns a result if one was actually
    found, never a best-effort guess."""
    params = urllib.parse.urlencode({
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": f"filetype:bitmap {query}", "gsrlimit": 1, "gsrnamespace": 6,
        "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": 900,
    })
    url = f"https://commons.wikimedia.org/w/api.php?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "AnkiCardGenerator/1.0 (personal study tool)"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"Image search failed for '{query}': {e}")
        return None

    pages = data.get("query", {}).get("pages", {})
    if not pages:
        return None
    page = next(iter(pages.values()))
    imageinfo = page.get("imageinfo")
    if not imageinfo:
        return None
    info = imageinfo[0]
    extmeta = info.get("extmetadata", {})
    license_name = extmeta.get("LicenseShortName", {}).get("value", "unknown license")
    return {
        "url": info.get("thumburl") or info.get("url"),
        "title": page.get("title", "").replace("File:", ""),
        "license": license_name,
    }


def download_image_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "AnkiCardGenerator/1.0 (personal study tool)"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read()


def attach_images_to_cards(cards: list, card_type: str) -> list:
    """For any card with an "image_query" field (only present when the model
    judged a visual would genuinely help), try to find and download a
    matching image from Wikimedia Commons, then embed it. Best-effort and
    silent on failure — a card that can't get an image is left exactly as
    it was, never broken or blocked on this.

    Adds two internal keys used only by the delivery functions, never by
    the person reading the card: "_image_filename" and "_image_bytes"."""
    field = "text" if card_type == "cloze" else "back"
    for card in cards:
        query = card.pop("image_query", None)
        if not query:
            continue
        result = search_wikimedia_image(query)
        if not result:
            print(f"No image found for: {query}")
            continue
        try:
            image_bytes = download_image_bytes(result["url"])
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"Could not download image for '{query}': {e}")
            continue

        safe_title = re.sub(r"[^A-Za-z0-9_.-]", "_", result["title"])[:80] or "image"
        if not re.search(r"\.\w+$", safe_title):
            safe_title += ".jpg"
        filename = f"{abs(hash(query)) % 100000}_{safe_title}"

        card["_image_filename"] = filename
        card["_image_bytes"] = image_bytes
        attribution = f'<br><small>Image: Wikimedia Commons — {result["title"]} ({result["license"]})</small>'
        card[field] = card.get(field, "") + f'<br><img src="{filename}">{attribution}'
        print(f"Attached image for '{query}': {result['title']}")
    return cards


def build_image_judgment_prompt(batch: list, priorities: str = "") -> str:
    items = "\n".join(f'{{"id": {n["note_id"]}, "front": {json.dumps(n["front"])}, '
                       f'"back": {json.dumps(n["back"])}}}' for n in batch)

    priorities_block = ""
    if priorities.strip():
        priorities_block = textwrap.dedent(f"""

        Priorities for this review:
        \"\"\"
        {priorities.strip()}
        \"\"\"
        """)

    return textwrap.dedent(f"""
        You are reviewing an EXISTING Anki deck to find cards that would
        genuinely benefit from having an explanatory image added — an
        anatomical structure, a diagram of a process, a labeled figure.
        Most cards should NOT be flagged. Only flag a card if a real image
        would meaningfully aid understanding, not as decoration.

        For each card that would benefit, respond with an object containing
        "id" (copied exactly from the card below) and "image_query" (a
        short, specific search phrase for finding that image, e.g.
        "sagittal section heart anatomy").

        Respond with ONLY a raw JSON array of these objects, no markdown
        fences, no commentary. Omit any card that doesn't need an image —
        do not include it just to say it's fine.
        {priorities_block}

        Existing cards (one per line, as JSON):
        {items}
    """).strip()


def find_and_resolve_images_for_deck(notes: list, backend: str, model: str = None,
                                      ollama_host: str = "http://localhost:11434",
                                      priorities: str = "", chunk_size: int = 40,
                                      on_batch=None, checkpoint_path: str = None,
                                      checkpoint_extra: dict = None,
                                      prior_updates: list = None) -> tuple:
    """For each batch of EXISTING notes, asks the LLM which ones would
    genuinely benefit from an image, then immediately resolves those into
    real Wikimedia matches — same per-batch checkpointing pattern as
    analyze_cards_with_llm, so an interruption loses at most one batch.

    Returns (updates, model_used, failed_notes). Each update is
    {"note_id", "is_cloze", "front_preview", "new_field_value",
    "image_filename", "image_bytes", "image_query", "image_title"} — ready
    to apply via AnkiConnect. failed_notes is every note whose JUDGMENT
    batch failed outright (not a note where the LLM said yes but no image
    was actually found on Wikimedia — that's just a normal no-match, not a
    failure needing resume)."""
    all_updates = list(prior_updates) if prior_updates else []
    failed_notes = []
    model_used = model
    batches = list(batched(notes, chunk_size))
    total_batches = len(batches)

    for i, chunk in enumerate(batches):
        prompt = build_image_judgment_prompt(chunk, priorities)
        batch_update_count = 0
        try:
            candidates, model_used = generate_cards_with_retry(prompt, backend, model, ollama_host)
            notes_by_id = {n["note_id"]: n for n in chunk}
            for cand in candidates:
                if not isinstance(cand, dict) or "id" not in cand or "image_query" not in cand:
                    continue
                try:
                    note_id = int(cand["id"])
                except (TypeError, ValueError):
                    continue
                note = notes_by_id.get(note_id)
                if not note:
                    continue

                result = search_wikimedia_image(cand["image_query"])
                if not result:
                    print(f"No image found for note {note_id}: {cand['image_query']}")
                    continue
                try:
                    image_bytes = download_image_bytes(result["url"])
                except (urllib.error.URLError, TimeoutError, OSError) as e:
                    print(f"Could not download image for note {note_id}: {e}")
                    continue

                is_cloze = "cloze" in note.get("model_name", "").lower()
                safe_title = re.sub(r"[^A-Za-z0-9_.-]", "_", result["title"])[:80] or "image"
                if not re.search(r"\.\w+$", safe_title):
                    safe_title += ".jpg"
                filename = f"{abs(hash(cand['image_query'])) % 100000}_{safe_title}"
                attribution = f'<br><small>Image: Wikimedia Commons — {result["title"]} ({result["license"]})</small>'
                # For cloze, "front" holds the Text field (see fetch_deck_notes);
                # for basic, we're only appending to Back, leaving Front untouched.
                existing_field = note["front"] if is_cloze else note["back"]
                new_value = existing_field + f'<br><img src="{filename}">{attribution}'

                all_updates.append({
                    "note_id": note_id, "is_cloze": is_cloze,
                    "front_preview": note["front"], "new_field_value": new_value,
                    "image_filename": filename, "image_bytes": image_bytes,
                    "image_query": cand["image_query"], "image_title": result["title"],
                })
                batch_update_count += 1
            print(f"Reviewed batch {i + 1}/{total_batches} ({len(chunk)} cards) — "
                  f"{batch_update_count} image(s) matched this batch.")
        except CardGenError as e:
            failed_notes.extend(chunk)
            print(f"Batch {i + 1}/{total_batches} failed ({len(chunk)} cards skipped): {e}")

        if on_batch:
            on_batch(i + 1, total_batches, batch_update_count, len(all_updates), len(failed_notes))

        if checkpoint_path:
            not_yet_attempted = [n for later_chunk in batches[i + 1:] for n in later_chunk]
            serializable_updates = []
            for u in all_updates:
                su = dict(u)
                su["image_bytes"] = base64.b64encode(u["image_bytes"]).decode("ascii")
                serializable_updates.append(su)
            checkpoint = dict(checkpoint_extra or {})
            checkpoint.update({
                "backend": backend, "model": model_used, "ollama_host": ollama_host,
                "priorities": priorities, "chunk_size": chunk_size,
                "updates": serializable_updates,
                "failed_notes": failed_notes + not_yet_attempted,
                "batches_completed": i + 1, "batches_total": total_batches,
            })
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(checkpoint, f)

    return all_updates, model_used, failed_notes


def build_image_report(deck_name: str, total_notes: int, updates: list,
                        failed_count: int, model_used: str) -> str:
    lines = [
        f"# Image candidates for deck: {deck_name}",
        "",
        f"- Total cards reviewed: {total_notes}",
        f"- Cards with a candidate image found: {len(updates)}",
        f"- Judgment pass model: {model_used}",
    ]
    if failed_count:
        lines.append(f"- **Could not be reviewed (batch errors): {failed_count}** — "
                      f"see the accompanying .state.json to resume just those.")
    lines.append("")

    if updates:
        lines.append("## Candidate images")
        lines.append("")
        for u in updates:
            lines.append(f"- **Note {u['note_id']}** — query: \"{u['image_query']}\" "
                          f"— found: {u['image_title']}")
        lines.append("")
    else:
        lines.append("No cards were judged to need an image.")

    return "\n".join(lines)


def review_image_updates_interactively(updates: list):
    if not updates:
        return
    print(f"\n--- {len(updates)} card(s) with a candidate image ---")
    for i, u in enumerate(updates, 1):
        print(f"\n[{i}/{len(updates)}] Note {u['note_id']} — {u['image_title']} "
              f"(query: \"{u['image_query']}\")")
        print(f"  Card: {u['front_preview']}")
        choice = input("  Attach this image? [y]es/[n]o/[q]uit reviewing? ").strip().lower()
        if choice == "q":
            break
        if choice == "y":
            try:
                ankiconnect_request("storeMediaFile", filename=u["image_filename"],
                                     data=base64.b64encode(u["image_bytes"]).decode("ascii"))
                if u["is_cloze"]:
                    update_note_via_ankiconnect(u["note_id"], u["new_field_value"], is_cloze=True)
                else:
                    update_note_via_ankiconnect(u["note_id"], u["front_preview"], u["new_field_value"])
                print(f"  Attached image to note {u['note_id']}.")
            except (CardGenError, KeyError, TypeError, ValueError) as e:
                print(f"  Could not attach image: {e}")
        else:
            print("  Skipped.")


def confirm_auto_apply_images(updates: list, skip_confirmation: bool = False) -> bool:
    if not updates:
        print("Nothing to apply.")
        return False
    print(f"\nAbout to attach {len(updates)} image(s) to existing card(s), overwriting "
          f"their back/text field with the image appended. No further per-item review.")
    if skip_confirmation:
        return True
    choice = input("Type CONFIRM (all caps) to proceed, anything else to cancel: ").strip()
    return choice == "CONFIRM"


def auto_apply_image_updates(updates: list):
    applied = 0
    for u in updates:
        try:
            ankiconnect_request("storeMediaFile", filename=u["image_filename"],
                                 data=base64.b64encode(u["image_bytes"]).decode("ascii"))
            if u["is_cloze"]:
                update_note_via_ankiconnect(u["note_id"], u["new_field_value"], is_cloze=True)
            else:
                update_note_via_ankiconnect(u["note_id"], u["front_preview"], u["new_field_value"])
            applied += 1
        except (CardGenError, KeyError, TypeError, ValueError) as e:
            print(f"Could not attach image to note {u.get('note_id')}: {e}")
    print(f"Attached {applied} image(s) to existing card(s).")



# AnkiConnect delivery
# --------------------------------------------------------------------------

def ankiconnect_request(action: str, **params):
    payload = {"action": action, "version": 6, "params": params}
    req = urllib.request.Request(
        ANKICONNECT_URL,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            result = json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise CardGenError(
            f"Could not reach AnkiConnect at {ANKICONNECT_URL} ({e}).\n"
            f"Make sure Anki is open and the AnkiConnect add-on "
            f"(code 2055492159) is installed, then restart Anki."
        )
    if result.get("error"):
        raise CardGenError(f"AnkiConnect error: {result['error']}")
    return result["result"]


def ensure_deck(deck_name: str):
    ankiconnect_request("createDeck", deck=deck_name)


def add_cards_via_ankiconnect(cards: list, deck: str, card_type: str, tags: list):
    ensure_deck(deck)

    image_count = 0
    for c in cards:
        if "_image_bytes" in c:
            ankiconnect_request(
                "storeMediaFile",
                filename=c["_image_filename"],
                data=base64.b64encode(c["_image_bytes"]).decode("ascii"),
            )
            image_count += 1
    if image_count:
        print(f"Uploaded {image_count} image(s) to Anki's media folder.")

    notes = []
    for c in cards:
        if card_type == "cloze":
            note = {
                "deckName": deck,
                "modelName": "Cloze",
                "fields": {"Text": c["text"], "Back Extra": ""},
                "options": {"allowDuplicate": False},
                "tags": tags,
            }
        else:
            note = {
                "deckName": deck,
                "modelName": "Basic",
                "fields": {"Front": c["front"], "Back": c["back"]},
                "options": {"allowDuplicate": False},
                "tags": tags,
            }
        notes.append(note)

    result = ankiconnect_request("addNotes", notes=notes)
    added = sum(1 for r in result if r is not None)
    skipped = len(result) - added
    print(f"Added {added} card(s) to deck '{deck}' via AnkiConnect.")
    if skipped:
        print(f"Skipped {skipped} card(s) (likely duplicates).")
    return added, skipped


# --------------------------------------------------------------------------
# Existing-deck analysis
# --------------------------------------------------------------------------

def list_decks() -> list:
    return ankiconnect_request("deckNames")


def strip_html(s: str) -> str:
    return re.sub(r"<[^>]+>", " ", s or "").strip()


def fetch_deck_notes(deck_name: str) -> list:
    """Returns a flat list of {note_id, model_name, front, back} for every
    note in the deck. 'front'/'back' are HTML-stripped: front is Front (Basic)
    or Text (Cloze); back is Back (Basic) or Back Extra (Cloze, often empty)."""
    query = f'deck:"{deck_name}"'
    note_ids = ankiconnect_request("findNotes", query=query)
    if not note_ids:
        return []

    notes = []
    # notesInfo has a practical batch-size ceiling in some AnkiConnect
    # versions; chunk defensively for large decks.
    for chunk in batched(note_ids, 500):
        infos = ankiconnect_request("notesInfo", notes=chunk)
        for info in infos:
            fields = info.get("fields", {})
            front = fields.get("Front", {}).get("value") or fields.get("Text", {}).get("value") or ""
            back = fields.get("Back", {}).get("value") or fields.get("Back Extra", {}).get("value") or ""
            notes.append({
                "note_id": info["noteId"],
                "model_name": info.get("modelName", ""),
                "front": strip_html(front),
                "back": strip_html(back),
            })
    return notes


def batched(items: list, size: int):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def find_near_duplicates(notes: list, threshold: float = 0.85, window: int = 30) -> list:
    """Cheap, LLM-free near-duplicate detection that scales to large decks:
    sort by cleaned front text, then only compare each note against the
    next `window` notes in sorted order. Near-identical text sorts close
    together, so this catches the overwhelming majority of copy-paste and
    reworded duplicates in roughly O(n * window) instead of O(n^2). It can
    miss duplicates that are semantically identical but phrased in a very
    different order — that's a tradeoff for staying fast on big decks."""
    import difflib

    keyed = [(n["note_id"], n["front"].lower().strip()) for n in notes if n["front"].strip()]
    keyed.sort(key=lambda t: t[1])

    pairs = []
    n_items = len(keyed)
    for i in range(n_items):
        id_a, text_a = keyed[i]
        for j in range(i + 1, min(i + 1 + window, n_items)):
            id_b, text_b = keyed[j]
            if not text_a or not text_b:
                continue
            longer = max(len(text_a), len(text_b))
            if longer and abs(len(text_a) - len(text_b)) / longer > 0.6:
                continue  # too different in length to bother scoring
            ratio = difflib.SequenceMatcher(None, text_a, text_b).ratio()
            if ratio >= threshold:
                pairs.append({
                    "note_a": id_a, "note_b": id_b, "similarity": round(ratio, 3),
                    "text_a": text_a, "text_b": text_b,
                })
    return pairs


def build_analysis_prompt(batch: list, priorities: str = "") -> str:
    items = "\n".join(f'{{"id": {n["note_id"]}, "front": {json.dumps(n["front"])}, '
                       f'"back": {json.dumps(n["back"])}}}' for n in batch)

    priorities_block = ""
    if priorities.strip():
        priorities_block = textwrap.dedent(f"""

        Priorities for this review:
        \"\"\"
        {priorities.strip()}
        \"\"\"
        """)

    return textwrap.dedent(f"""
        You are an expert Anki deck reviewer applying spaced-repetition best
        practices (the minimum information principle, unambiguous wording,
        one atomic fact per card). Review the existing cards below and flag
        ONLY the ones with a real problem — most cards in a healthy deck
        need no change, so don't flag cards just to have something to say.

        Look for:
        - Compound cards testing more than one fact at once (should be split)
        - Vague or ambiguous wording where multiple different answers could
          seem correct
        - Answers that are needlessly long or include unrelated information
        - Cards that are unclear without context they don't provide

        For each flagged card, respond with an object containing "id" (the
        card's id, copied exactly), "issue" (one short sentence on what's
        wrong), and a suggested fix as "front"/"back" (or "text" if the
        original card looks like a cloze — decide from its content).

        Respond with ONLY a raw JSON array of these objects, no markdown
        fences, no commentary. If a card has no real issue, omit it
        entirely — do not include it just to say it's fine.
        {priorities_block}

        Existing cards (one per line, as JSON):
        {items}
    """).strip()


def analyze_cards_with_llm(notes: list, backend: str, model: str = None,
                            ollama_host: str = "http://localhost:11434",
                            priorities: str = "", chunk_size: int = 40,
                            on_batch=None, checkpoint_path: str = None,
                            checkpoint_extra: dict = None, prior_issues: list = None) -> tuple:
    """Runs the LLM quality pass in chunks (large decks won't fit in one
    prompt) and merges the results. A batch that fails even after its own
    retry (see generate_cards_with_retry) does NOT abort the whole run —
    it's skipped and its notes are returned separately so the caller can
    keep everything that succeeded and resume just the failed part later.

    Returns (issues, model_used, failed_notes) where failed_notes is the
    flat list of note dicts from any batch that couldn't be analyzed, and
    issues includes prior_issues (if given) merged in from the start — so
    the return value and every checkpoint write are always the full set,
    never just what this particular call found.

    on_batch, if given, is called after every batch as
    on_batch(batch_num, total_batches, batch_issue_count, running_total_issues,
    running_total_failed) — used to report progress for long-running jobs.

    checkpoint_path, if given, gets a full resume-state JSON written to disk
    after EVERY batch (not just at the end) — the same format --resume-state
    reads. "Not yet analyzed" and "failed" are treated identically here: both
    just mean "still needs another attempt". This means an interruption of
    any kind — a crash, a killed process, a power outage — loses at most the
    one batch in flight, not the whole run, because the checkpoint on disk
    is never more than one batch stale. checkpoint_extra supplies the other
    fields the state file format needs (deck, duplicate_pairs, etc.) — the
    caller already has those before analysis starts, so they're passed
    through unchanged with each write. prior_issues seeds the running total
    with issues already found by an earlier call (e.g. before an
    interruption during a resume) — without this, a checkpoint written
    during a resume-of-a-resume would silently lose everything found
    before the interruption that prompted the first resume."""
    all_issues = list(prior_issues) if prior_issues else []
    failed_notes = []
    model_used = model
    batches = list(batched(notes, chunk_size))
    total_batches = len(batches)
    for i, chunk in enumerate(batches):
        prompt = build_analysis_prompt(chunk, priorities)
        batch_issue_count = 0
        try:
            issues, model_used = generate_cards_with_retry(prompt, backend, model, ollama_host)
            all_issues.extend(issues)
            batch_issue_count = len(issues)
            print(f"Analyzed batch {i + 1}/{total_batches} ({len(chunk)} cards) — "
                  f"{len(issues)} flagged so far this batch.")
        except CardGenError as e:
            failed_notes.extend(chunk)
            print(f"Batch {i + 1}/{total_batches} failed ({len(chunk)} cards skipped): {e}")
        if on_batch:
            on_batch(i + 1, total_batches, batch_issue_count, len(all_issues), len(failed_notes))
        if checkpoint_path:
            not_yet_attempted = [n for later_chunk in batches[i + 1:] for n in later_chunk]
            checkpoint = dict(checkpoint_extra or {})
            checkpoint.update({
                "backend": backend, "model": model_used, "ollama_host": ollama_host,
                "priorities": priorities, "chunk_size": chunk_size,
                "quality_issues": all_issues,
                "failed_notes": failed_notes + not_yet_attempted,
                "batches_completed": i + 1, "batches_total": total_batches,
            })
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(checkpoint, f)
    return all_issues, model_used, failed_notes


def update_note_via_ankiconnect(note_id: int, front_or_text: str, back: str = "", is_cloze: bool = False):
    fields = {"Text": front_or_text} if is_cloze else {"Front": front_or_text, "Back": back}
    ankiconnect_request("updateNoteFields", note={"id": note_id, "fields": fields})


def delete_notes_via_ankiconnect(note_ids: list):
    ankiconnect_request("deleteNotes", notes=note_ids)


def build_analysis_report(deck_name: str, total_notes: int, duplicate_pairs: list,
                           quality_issues: list, model_used: str, failed_count: int = 0) -> str:
    lines = [
        f"# Deck analysis: {deck_name}",
        "",
        f"- Total cards reviewed: {total_notes}",
        f"- Possible duplicate pairs: {len(duplicate_pairs)}",
        f"- Cards flagged for wording/quality issues: {len(quality_issues)}",
        f"- Quality pass model: {model_used}",
    ]
    if failed_count:
        lines.append(f"- **Could not be analyzed (batch errors): {failed_count}** — "
                      f"see the accompanying .state.json to resume just those.")
    lines.append("")

    if duplicate_pairs:
        lines.append("## Possible duplicates")
        lines.append("")
        for p in duplicate_pairs:
            lines.append(f"- **{p['similarity']*100:.0f}% similar** (notes {p['note_a']} / {p['note_b']})")
            lines.append(f"  - A: {p['text_a']}")
            lines.append(f"  - B: {p['text_b']}")
        lines.append("")

    if quality_issues:
        lines.append("## Cards to improve")
        lines.append("")
        skipped_malformed = 0
        for q in quality_issues:
            if not isinstance(q, dict):
                skipped_malformed += 1
                continue
            lines.append(f"- **Note {q.get('id')}** — {q.get('issue', '')}")
            if "text" in q:
                lines.append(f"  - Suggested: {q['text']}")
            else:
                lines.append(f"  - Suggested front: {q.get('front', '')}")
                lines.append(f"  - Suggested back: {q.get('back', '')}")
        if skipped_malformed:
            lines.append(f"  \n_({skipped_malformed} malformed item(s) from the model's "
                         f"output couldn't be matched to a card and were skipped.)_")
        lines.append("")

    if not duplicate_pairs and not quality_issues:
        lines.append("No issues found — the deck looks healthy by these checks.")

    return "\n".join(lines)


# --------------------------------------------------------------------------
# .apkg export delivery (no running Anki needed)
# --------------------------------------------------------------------------

def export_apkg(cards: list, deck: str, card_type: str, out_path: str):
    try:
        import genanki
    except ImportError:
        raise CardGenError("genanki is required for --output apkg. Install with: pip install genanki")

    deck_id = random.randrange(1 << 30, 1 << 31)
    model_id = random.randrange(1 << 30, 1 << 31)

    # genanki needs actual files on disk for media, keyed by filename —
    # write any attached images to a temp dir just for packaging.
    media_files = []
    media_tmpdir = None
    for c in cards:
        if "_image_bytes" in c:
            if media_tmpdir is None:
                media_tmpdir = tempfile.mkdtemp(prefix="anki_media_")
            path = os.path.join(media_tmpdir, c["_image_filename"])
            with open(path, "wb") as f:
                f.write(c["_image_bytes"])
            media_files.append(path)

    if card_type == "cloze":
        model = genanki.Model(
            model_id,
            "Simple Cloze",
            fields=[{"name": "Text"}],
            templates=[{
                "name": "Cloze",
                "qfmt": "{{cloze:Text}}",
                "afmt": "{{cloze:Text}}",
            }],
            model_type=genanki.Model.CLOZE,
        )
        genanki_deck = genanki.Deck(deck_id, deck)
        for c in cards:
            genanki_deck.add_note(genanki.Note(model=model, fields=[c["text"]]))
    else:
        model = genanki.Model(
            model_id,
            "Simple Basic",
            fields=[{"name": "Front"}, {"name": "Back"}],
            templates=[{
                "name": "Card 1",
                "qfmt": "{{Front}}",
                "afmt": "{{FrontSide}}<hr id='answer'>{{Back}}",
            }],
        )
        genanki_deck = genanki.Deck(deck_id, deck)
        for c in cards:
            genanki_deck.add_note(genanki.Note(model=model, fields=[c["front"], c["back"]]))

    package = genanki.Package(genanki_deck)
    if media_files:
        package.media_files = media_files
    package.write_to_file(out_path)
    if media_files:
        print(f"Bundled {len(media_files)} image(s) into the package.")
    print(f"Wrote {len(cards)} card(s) to {out_path}. Import it via File > Import in Anki.")


def export_txt(cards: list, card_type: str, tags: list, out_path: str):
    """Write a tab-separated .txt file in the format Anki's
    File > Import expects (Notes::Text file)."""
    tag_str = " ".join(tags)

    def clean(field: str) -> str:
        # Keep it on one line; let Anki render <br> as a line break.
        return field.replace("\t", " ").replace("\n", "<br>")

    lines = ["#separator:tab", "#html:true"]
    if card_type == "cloze":
        lines.append("#notetype:Cloze")
        lines.append("#columns:Text\tTags")
        for c in cards:
            lines.append(f"{clean(c['text'])}\t{tag_str}")
    else:
        lines.append("#notetype:Basic")
        lines.append("#columns:Front\tBack\tTags")
        for c in cards:
            lines.append(f"{clean(c['front'])}\t{clean(c['back'])}\t{tag_str}")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Wrote {len(cards)} card(s) to {out_path}.")

    images_with_bytes = [c for c in cards if "_image_bytes" in c]
    if images_with_bytes:
        media_dir = out_path + ".media"
        os.makedirs(media_dir, exist_ok=True)
        for c in images_with_bytes:
            with open(os.path.join(media_dir, c["_image_filename"]), "wb") as f:
                f.write(c["_image_bytes"])
        print(f"\n{len(images_with_bytes)} card(s) reference images saved to {media_dir}/.")
        print("Anki's text import can't embed media on its own — after importing the "
              ".txt file, copy every file from that folder into your Anki media folder "
              "(Tools > Check Media in Anki will show you where that is) so the <img> "
              "tags in the cards actually resolve instead of showing as broken.")

    print("In Anki: File > Import, select this file, pick your deck, and import.")


def review_duplicates_interactively(duplicate_pairs: list, notes_by_id: dict):
    if not duplicate_pairs:
        return
    print(f"\n--- {len(duplicate_pairs)} possible duplicate pair(s) ---")
    for i, p in enumerate(duplicate_pairs, 1):
        print(f"\n[{i}/{len(duplicate_pairs)}] {p['similarity']*100:.0f}% similar")
        print(f"  A (note {p['note_a']}): {p['text_a']}")
        print(f"  B (note {p['note_b']}): {p['text_b']}")
        choice = input("  Delete [a]/[b], [s]kip, [q]uit reviewing duplicates? ").strip().lower()
        if choice == "q":
            break
        if choice == "a":
            delete_notes_via_ankiconnect([p["note_a"]])
            print(f"  Deleted note {p['note_a']}.")
        elif choice == "b":
            delete_notes_via_ankiconnect([p["note_b"]])
            print(f"  Deleted note {p['note_b']}.")
        else:
            print("  Skipped.")


def review_quality_issues_interactively(quality_issues: list):
    if not quality_issues:
        return
    print(f"\n--- {len(quality_issues)} card(s) flagged for wording/quality issues ---")
    for i, q in enumerate(quality_issues, 1):
        if not isinstance(q, dict):
            print(f"\n[{i}/{len(quality_issues)}] Skipping malformed item (not a card object): {q!r:.200}")
            continue
        is_cloze = "text" in q
        print(f"\n[{i}/{len(quality_issues)}] Note {q.get('id')} — {q.get('issue', '')}")
        if is_cloze:
            print(f"  Suggested: {q.get('text', '')}")
        else:
            print(f"  Suggested front: {q.get('front', '')}")
            print(f"  Suggested back:  {q.get('back', '')}")
        choice = input("  Apply this fix? [y]es/[n]o/[q]uit reviewing issues? ").strip().lower()
        if choice == "q":
            break
        if choice == "y":
            try:
                note_id = int(q["id"])
                front_or_text = str(q.get("text", "") if is_cloze else q.get("front", ""))
                back = str(q.get("back", "")) if not is_cloze else ""
                update_note_via_ankiconnect(note_id, front_or_text, back, is_cloze)
                print(f"  Applied fix to note {note_id}.")
            except (CardGenError, KeyError, TypeError, ValueError) as e:
                print(f"  Could not apply fix: {e}")
        else:
            print("  Skipped.")


def confirm_auto_apply(duplicate_pairs: list, quality_issues: list, skip_confirmation: bool = False) -> bool:
    if not duplicate_pairs and not quality_issues:
        print("Nothing to apply.")
        return False
    print(f"\nAbout to automatically DELETE {len(duplicate_pairs)} note(s) — one side of each "
          f"duplicate pair — and OVERWRITE {len(quality_issues)} note(s) with the suggested "
          f"fixes. No further per-item review after this point. This cannot be undone from here.")
    if skip_confirmation:
        return True
    choice = input("Type CONFIRM (all caps) to proceed, anything else to cancel: ").strip()
    return choice == "CONFIRM"


def auto_apply_all(duplicate_pairs: list, quality_issues: list, delete_side: str = "b"):
    """Applies every finding with no per-item confirmation — call
    confirm_auto_apply() first and only proceed if it returns True.

    For duplicates, delete_side picks which note of each pair to remove
    ("a" or "b" — "b" is the default, arbitrary but consistent and logged
    clearly so it's never a silent guess)."""
    if duplicate_pairs:
        to_delete = [p["note_a"] if delete_side == "a" else p["note_b"] for p in duplicate_pairs]
        kept_side = "second (note_b)" if delete_side == "a" else "first (note_a)"
        try:
            delete_notes_via_ankiconnect(to_delete)
            print(f"Deleted {len(to_delete)} note(s): {to_delete[:10]}{'…' if len(to_delete) > 10 else ''} "
                  f"(kept the {kept_side} of each duplicate pair).")
        except CardGenError as e:
            print(f"Could not delete notes: {e}")

    applied = 0
    skipped = 0
    for q in quality_issues:
        if not isinstance(q, dict) or "id" not in q:
            skipped += 1
            continue
        is_cloze = "text" in q
        try:
            note_id = int(q["id"])  # AnkiConnect can reject a string id server-side
            front_or_text = str(q.get("text", "") if is_cloze else q.get("front", ""))
            back = str(q.get("back", "")) if not is_cloze else ""
            update_note_via_ankiconnect(note_id, front_or_text, back, is_cloze)
            applied += 1
        except (CardGenError, KeyError, TypeError, ValueError) as e:
            print(f"Could not apply fix to note {q.get('id')}: {e}")
            skipped += 1
    print(f"Applied {applied} quality fix(es), skipped {skipped} "
          f"(missing id, malformed, or note no longer exists — e.g. it was one of the "
          f"duplicates just deleted above).")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate Anki flashcards with an LLM and add them to Anki.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = parser.add_mutually_exclusive_group(required=False)
    src.add_argument("--topic", help="A topic to generate cards about")
    src.add_argument("--input", help="Path to a text file or PDF to generate cards from")

    parser.add_argument("--analyze-deck", metavar="DECK_NAME",
                         help="Instead of generating cards, review an existing Anki deck "
                              "for near-duplicates and vague/compound cards. Requires Anki "
                              "open with AnkiConnect.")
    parser.add_argument("--dup-threshold", type=float, default=0.85,
                         help="Similarity threshold (0-1) for flagging near-duplicate cards "
                              "during --analyze-deck. Default 0.85.")
    parser.add_argument("--analyze-chunk-size", type=int, default=40,
                         help="How many cards to send to the LLM per analysis batch.")
    parser.add_argument("--report-path", default="deck_analysis.md",
                         help="Where to save the --analyze-deck report.")
    parser.add_argument("--interactive", action="store_true",
                         help="After --analyze-deck, walk through each finding one at a "
                              "time in the terminal and ask whether to apply it (fixes) "
                              "or delete it (duplicates) via AnkiConnect.")
    parser.add_argument("--auto-apply", action="store_true",
                         help="Apply every finding automatically with no per-item review — "
                              "deletes one side of every duplicate pair and overwrites every "
                              "flagged card with its suggested fix. Asks ONE confirmation for "
                              "the whole batch before doing anything (skip that too with --yes). "
                              "Takes priority over --interactive if both are given.")
    parser.add_argument("--auto-delete-side", choices=["a", "b"], default="b",
                         help="With --auto-apply, which side of each duplicate pair to delete "
                              "(default: b, keeping a).")
    parser.add_argument("--yes", action="store_true",
                         help="With --auto-apply, skip even the single batch confirmation. "
                              "For scripting — use with real care.")
    parser.add_argument("--resume-state", metavar="STATE_FILE",
                         help="Resume a previous --analyze-deck run that had failed batches, "
                              "using the .state.json file it wrote. Only re-analyzes the "
                              "cards that failed last time and merges the result with what "
                              "was already found.")
    parser.add_argument("--report-from-raw", metavar="RAW_FILE",
                         help="Regenerate the markdown report from a .raw.json dump without "
                              "re-running any analysis. Use this if report formatting failed "
                              "but the raw results were saved successfully.")
    parser.add_argument("--redo-duplicates", metavar="RAW_FILE",
                         help="Re-check for duplicates at a new --dup-threshold using a saved "
                              ".raw.json, without re-running the LLM quality pass at all. Only "
                              "re-fetches the deck from Anki (fast, no LLM cost) and rebuilds "
                              "the report with the same quality-issue findings plus the new "
                              "duplicate list.")
    parser.add_argument("--add-images-to-deck", metavar="DECK_NAME",
                         help="Review an EXISTING deck for cards that would benefit from an "
                              "explanatory image and don't have one yet. Only the cards the "
                              "model judges would genuinely benefit get a candidate image — "
                              "most won't. Requires Anki open with AnkiConnect.")
    parser.add_argument("--resume-image-state", metavar="STATE_FILE",
                         help="Resume a previous --add-images-to-deck run that had failed "
                              "batches, using the .state.json file it wrote.")

    parser.add_argument("--pdf-pages", default=None,
                         help="Only use these pages of a PDF input, 1-indexed inclusive, "
                              "e.g. '12-30' or '5'. Ignored for non-PDF input.")
    parser.add_argument("--ocr", action="store_true",
                         help="OCR any PDF page with no extractable text layer "
                              "(scanned books/slides). Requires pytesseract, Pillow, "
                              "and the tesseract binary installed on the system.")
    parser.add_argument("--ocr-lang", default="eng",
                         help="Tesseract language code for OCR, e.g. 'eng', 'spa'. "
                              "Run `tesseract --list-langs` to see what's installed.")
    parser.add_argument("--num-cards", default="10",
                         help="Number of cards to generate, or 'auto' to let the "
                              "model decide based on how much material there is.")
    parser.add_argument("--card-type", choices=["basic", "cloze"], default="basic")
    parser.add_argument("--priorities", default="",
                         help="Free-text guidance on what to emphasize, e.g. "
                              "'focus on mechanisms over dates; skip trivia'")
    parser.add_argument("--with-images", action="store_true",
                         help="Let the model request an explanatory image (anatomy, "
                              "diagrams) for cards where a visual genuinely helps — "
                              "fetched from Wikimedia Commons, openly licensed. Most "
                              "cards won't get one; only ones where it's actually useful.")
    parser.add_argument("--deck", default="Default", help="Anki deck name (use '::' for subdecks)")
    parser.add_argument("--tags", nargs="*", default=["llm-generated"])

    parser.add_argument("--backend", choices=["openai", "ollama", "claude", "gemini"], default="ollama")
    parser.add_argument("--model", default=None,
                         help="Model name. Defaults: " +
                              ", ".join(f"{k}={v}" for k, v in DEFAULT_MODELS.items()))
    parser.add_argument("--ollama-host", default=os.environ.get("OLLAMA_HOST", "http://localhost:11434"))

    parser.add_argument("--output", choices=["ankiconnect", "apkg", "txt"], default="ankiconnect")
    parser.add_argument("--apkg-path", default="generated_deck.apkg")
    parser.add_argument("--txt-path", default="generated_cards.txt")

    parser.add_argument("--dry-run", action="store_true",
                         help="Print generated cards as JSON without adding them anywhere")

    args = parser.parse_args()

    if args.report_from_raw:
        with open(args.report_from_raw, "r", encoding="utf-8") as f:
            raw = json.load(f)
        report = build_analysis_report(raw["deck"], raw["total_notes"], raw["duplicate_pairs"],
                                        raw["quality_issues"], raw["model"], len(raw.get("failed_notes", [])))
        with open(raw["report_path"], "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Wrote report to {raw['report_path']}")
        return

    if args.redo_duplicates:
        with open(args.redo_duplicates, "r", encoding="utf-8") as f:
            raw = json.load(f)
        print(f"Re-fetching '{raw['deck']}' from Anki (no LLM calls needed for this)...")
        notes = fetch_deck_notes(raw["deck"])
        if not notes:
            print(f"No cards found in deck '{raw['deck']}' — can't re-check duplicates.")
            return
        print(f"Fetched {len(notes)} card(s). Checking for near-duplicates at threshold {args.dup_threshold}...")
        new_duplicate_pairs = find_near_duplicates(notes, args.dup_threshold)
        print(f"Found {len(new_duplicate_pairs)} possible duplicate pair(s) "
              f"(was {len(raw['duplicate_pairs'])} before).")

        raw["duplicate_pairs"] = new_duplicate_pairs
        raw["total_notes"] = len(notes)
        with open(args.redo_duplicates, "w", encoding="utf-8") as f:
            json.dump(raw, f)

        report = build_analysis_report(raw["deck"], raw["total_notes"], new_duplicate_pairs,
                                        raw["quality_issues"], raw["model"], len(raw.get("failed_notes", [])))
        with open(raw["report_path"], "w", encoding="utf-8") as f:
            f.write(report)
        print(f"Updated {raw['report_path']} and {args.redo_duplicates} with the new duplicate list. "
              f"Card-quality findings were left exactly as they were — nothing re-analyzed.")

        if args.auto_apply:
            if confirm_auto_apply(new_duplicate_pairs, raw["quality_issues"], args.yes):
                auto_apply_all(new_duplicate_pairs, raw["quality_issues"], args.auto_delete_side)
            else:
                print("Cancelled — nothing in Anki was changed.")
        elif args.interactive:
            notes_by_id = {n["note_id"]: n for n in notes}
            review_duplicates_interactively(new_duplicate_pairs, notes_by_id)
            review_quality_issues_interactively(raw["quality_issues"])
        else:
            print("Nothing in Anki has been changed — re-run with --interactive to review "
                  "one at a time, --auto-apply to apply everything at once, or use the web app.")
        return

    if args.add_images_to_deck or args.resume_image_state:
        if args.resume_image_state:
            print(f"Resuming from {args.resume_image_state}...")
            with open(args.resume_image_state, "r", encoding="utf-8") as f:
                state = json.load(f)
            remaining = state["failed_notes"]
            if not remaining:
                print("Nothing left to resume — that state file has no unreviewed cards.")
                return
            prior_updates = []
            for su in state["updates"]:
                u = dict(su)
                u["image_bytes"] = base64.b64decode(su["image_bytes"])
                prior_updates.append(u)
            deck_name = state["deck"]
            total_notes = state["total_notes"]
            report_path = args.report_path if args.report_path != "deck_analysis.md" else state["report_path"]
            checkpoint_path = args.resume_image_state
            print(f"Re-reviewing {len(remaining)} previously-failed card(s)...")
            updates, model_used, failed_notes = find_and_resolve_images_for_deck(
                remaining, state["backend"], state["model"], state["ollama_host"],
                state["priorities"], state["chunk_size"],
                checkpoint_path=checkpoint_path,
                checkpoint_extra={"deck": deck_name, "total_notes": total_notes, "report_path": report_path},
                prior_updates=prior_updates,
            )
        else:
            print(f"Fetching cards from deck '{args.add_images_to_deck}'...")
            notes = fetch_deck_notes(args.add_images_to_deck)
            if not notes:
                print(f"No cards found in deck '{args.add_images_to_deck}'.")
                return
            deck_name = args.add_images_to_deck
            total_notes = len(notes)
            report_path = args.report_path if args.report_path != "deck_analysis.md" else "image_candidates.md"
            checkpoint_path = report_path + ".state.json"
            print(f"Fetched {len(notes)} card(s). Judging which would benefit from an image...")
            updates, model_used, failed_notes = find_and_resolve_images_for_deck(
                notes, args.backend, args.model, args.ollama_host,
                args.priorities, args.analyze_chunk_size,
                checkpoint_path=checkpoint_path,
                checkpoint_extra={"deck": deck_name, "total_notes": total_notes, "report_path": report_path},
            )

        report = build_image_report(deck_name, total_notes, updates, len(failed_notes), model_used)
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"\nWrote report to {report_path}")
        print(f"{len(updates)} card(s) have a candidate image, "
              f"{len(failed_notes)} card(s) could not be reviewed.")

        if not failed_notes:
            stale = checkpoint_path
            if os.path.exists(stale):
                os.remove(stale)
                print(f"Removed {stale} — nothing left to resume.")
        else:
            print(f"To retry just those: python {sys.argv[0]} --resume-image-state {checkpoint_path}")

        if args.auto_apply:
            if confirm_auto_apply_images(updates, args.yes):
                auto_apply_image_updates(updates)
            else:
                print("Cancelled — nothing in Anki was changed.")
        elif args.interactive:
            review_image_updates_interactively(updates)
        else:
            print("Nothing in Anki has been changed — re-run with --interactive to review "
                  "one at a time, --auto-apply to apply everything at once, or use the web app.")
        return

    if not args.analyze_deck and not args.topic and not args.input and not args.resume_state:
        parser.error("Provide --topic or --input to generate cards, --analyze-deck to review "
                      "an existing deck, --resume-state to continue a previous analysis, or "
                      "--report-from-raw to regenerate a report from a saved raw dump.")

    try:
        if args.analyze_deck or args.resume_state:
            if args.resume_state:
                print(f"Resuming from {args.resume_state}...")
                with open(args.resume_state, "r", encoding="utf-8") as f:
                    state = json.load(f)
                remaining = state["failed_notes"]
                if not remaining:
                    print("Nothing left to resume — that state file has no unanalyzed cards.")
                    return
                print(f"Re-analyzing {len(remaining)} previously-failed card(s)...")
                deck_name = state["deck"]
                total_notes = state["total_notes"]
                duplicate_pairs = state["duplicate_pairs"]
                report_path = args.report_path if args.report_path != "deck_analysis.md" else state["report_path"]
                quality_issues, model_used, failed_notes = analyze_cards_with_llm(
                    remaining, state["backend"], state["model"], state["ollama_host"],
                    state["priorities"], state["chunk_size"],
                    checkpoint_path=args.resume_state,
                    checkpoint_extra={"deck": deck_name, "total_notes": total_notes,
                                       "duplicate_pairs": duplicate_pairs, "report_path": report_path},
                    prior_issues=state["quality_issues"],
                )
                notes_for_interactive = []
            else:
                print(f"Fetching cards from deck '{args.analyze_deck}'...")
                notes = fetch_deck_notes(args.analyze_deck)
                if not notes:
                    print(f"No cards found in deck '{args.analyze_deck}'.")
                    return
                print(f"Fetched {len(notes)} card(s). Checking for near-duplicates...")
                duplicate_pairs = find_near_duplicates(notes, args.dup_threshold)
                print(f"Found {len(duplicate_pairs)} possible duplicate pair(s). Running LLM quality pass...")
                deck_name = args.analyze_deck
                total_notes = len(notes)
                report_path = args.report_path
                checkpoint_path = report_path + ".state.json"
                quality_issues, model_used, failed_notes = analyze_cards_with_llm(
                    notes, args.backend, args.model, args.ollama_host,
                    args.priorities, args.analyze_chunk_size,
                    checkpoint_path=checkpoint_path,
                    checkpoint_extra={"deck": deck_name, "total_notes": total_notes,
                                       "duplicate_pairs": duplicate_pairs, "report_path": report_path},
                )
                notes_for_interactive = notes

            # Save everything the LLM work produced to disk BEFORE attempting
            # to format it into a report. All the expensive work (potentially
            # hundreds of LLM calls) is done at this point — a bug in report
            # formatting must never be able to lose it.
            raw_path = report_path + ".raw.json"
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump({
                    "deck": deck_name, "total_notes": total_notes,
                    "backend": args.backend, "model": model_used, "ollama_host": args.ollama_host,
                    "priorities": args.priorities, "chunk_size": args.analyze_chunk_size,
                    "duplicate_pairs": duplicate_pairs, "quality_issues": quality_issues,
                    "failed_notes": failed_notes, "report_path": report_path,
                }, f)
            print(f"Saved raw results to {raw_path} (safe even if report formatting below fails).")

            try:
                report = build_analysis_report(deck_name, total_notes, duplicate_pairs,
                                                quality_issues, model_used, len(failed_notes))
                with open(report_path, "w", encoding="utf-8") as f:
                    f.write(report)
                print(f"\nWrote report to {report_path}")
            except Exception as e:
                print(f"\nReport formatting failed ({e}), but nothing was lost — "
                      f"your results are safe in {raw_path}.")
                print(f"Regenerate the report once this is fixed with: "
                      f"python {sys.argv[0]} --report-from-raw {raw_path}")
                return

            print(f"{len(duplicate_pairs)} possible duplicate pair(s), "
                  f"{len(quality_issues)} card(s) flagged for wording/quality issues.")

            if failed_notes:
                state_path = report_path + ".state.json"
                new_state = {
                    "deck": deck_name, "total_notes": total_notes,
                    "backend": args.backend, "model": model_used, "ollama_host": args.ollama_host,
                    "priorities": args.priorities, "chunk_size": args.analyze_chunk_size,
                    "duplicate_pairs": duplicate_pairs, "quality_issues": quality_issues,
                    "failed_notes": failed_notes, "report_path": report_path,
                }
                with open(state_path, "w", encoding="utf-8") as f:
                    json.dump(new_state, f)
                print(f"\n{len(failed_notes)} card(s) could NOT be analyzed (batch errors) — "
                      f"everything else above is still yours to act on.")
                print(f"To retry just those: python {sys.argv[0]} --resume-state {state_path}")
            else:
                print("\nAll cards were analyzed successfully.")
                stale_checkpoint = args.resume_state or (report_path + ".state.json")
                if os.path.exists(stale_checkpoint):
                    os.remove(stale_checkpoint)
                    print(f"Removed {stale_checkpoint} — nothing left to resume.")

            if args.auto_apply:
                if confirm_auto_apply(duplicate_pairs, quality_issues, args.yes):
                    auto_apply_all(duplicate_pairs, quality_issues, args.auto_delete_side)
                else:
                    print("Cancelled — nothing in Anki was changed.")
            elif args.interactive:
                notes_by_id = {n["note_id"]: n for n in notes_for_interactive}
                review_duplicates_interactively(duplicate_pairs, notes_by_id)
                review_quality_issues_interactively(quality_issues)
            else:
                print("Nothing in Anki has been changed — re-run with --interactive to review "
                      "one at a time, --auto-apply to apply everything at once, or use the web app.")
            return

        material = load_material(args)
        prompt = build_prompt(material, args.num_cards, args.card_type, args.priorities, args.with_images)

        cards, model = generate_cards_with_retry(prompt, args.backend, args.model, args.ollama_host)
        print(f"Generated {len(cards)} card(s) using {args.backend}:{model}")

        if args.with_images:
            cards = attach_images_to_cards(cards, args.card_type)

        if args.dry_run:
            print(json.dumps(cards, indent=2))
            return

        if args.output == "ankiconnect":
            add_cards_via_ankiconnect(cards, args.deck, args.card_type, args.tags)
        elif args.output == "apkg":
            export_apkg(cards, args.deck, args.card_type, args.apkg_path)
        else:
            export_txt(cards, args.card_type, args.tags, args.txt_path)
    except CardGenError as e:
        sys.exit(str(e))


if __name__ == "__main__":
    main()