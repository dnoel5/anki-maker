#!/usr/bin/env python3
"""
app.py — local web interface for generate_anki_cards.py

Run it, open http://127.0.0.1:5050 in a browser, and it gives you a form
for topic/text/PDF input, an editable preview of the generated cards, and
buttons to push them into Anki (via AnkiConnect) or download an .apkg/.txt.

Everything runs on your own machine, so it can talk to a local Ollama
server and to AnkiConnect without any of the CORS headaches a browser-only
tool would hit.

Setup:
    pip install flask
    pip install pypdf      # for PDF input
    pip install genanki    # for .apkg download

Run:
    python app.py
    # then open http://127.0.0.1:5050
"""

import base64
import io
import json
import os
import tempfile
import threading
import time
import uuid

from flask import Flask, request, jsonify, send_file, Response

import generate_anki_cards as gac

app = Flask(__name__)

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------

@app.route("/api/ollama-models")
def ollama_models():
    """Best-effort lookup of locally pulled Ollama models, for the dropdown."""
    host = request.args.get("host", os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    try:
        import urllib.request
        with urllib.request.urlopen(f"{host}/api/tags", timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        names = [m["name"] for m in data.get("models", [])]
        return jsonify({"ok": True, "models": names})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "models": []})


@app.route("/api/generate", methods=["POST"])
def api_generate():
    try:
        form = request.form
        card_type = form.get("card_type", "basic")
        num_cards_raw = (form.get("num_cards") or "").strip()
        if not num_cards_raw or num_cards_raw.lower() == "auto":
            num_cards = "auto"
        else:
            try:
                num_cards = int(num_cards_raw)
            except ValueError:
                return jsonify({"ok": False, "error": f"Invalid number of cards: '{num_cards_raw}'"}), 400
        backend = form.get("backend", "ollama")
        model = form.get("model") or None
        ollama_host = form.get("ollama_host", os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
        pdf_pages = form.get("pdf_pages") or None
        ocr = form.get("ocr") == "on"
        ocr_lang = form.get("ocr_lang") or "eng"
        priorities = form.get("priorities", "")
        with_images = form.get("with_images") == "on"

        upload = request.files.get("file")
        if upload and upload.filename:
            suffix = os.path.splitext(upload.filename)[1] or ".txt"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                upload.save(tmp.name)
                tmp_path = tmp.name
            try:
                if tmp_path.lower().endswith(".pdf"):
                    material = gac.extract_pdf_text(tmp_path, pdf_pages, ocr, ocr_lang)
                else:
                    with open(tmp_path, "r", encoding="utf-8", errors="ignore") as f:
                        material = f.read()
            finally:
                os.unlink(tmp_path)
        else:
            material = form.get("topic", "").strip()
            if not material:
                return jsonify({"ok": False, "error": "Provide a topic or upload a file."}), 400

        prompt = gac.build_prompt(material, num_cards, card_type, priorities, with_images)
        cards, model = gac.generate_cards_with_retry(prompt, backend, model, ollama_host)

        if with_images:
            cards = gac.attach_images_to_cards(cards, card_type)
            for c in cards:
                if "_image_bytes" in c:
                    c["_image_b64"] = base64.b64encode(c.pop("_image_bytes")).decode("ascii")

        return jsonify({"ok": True, "cards": cards, "card_type": card_type,
                         "backend": backend, "model": model})

    except gac.CardGenError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:  # keep the server alive on unexpected failures
        return jsonify({"ok": False, "error": f"Unexpected error: {e}"}), 500


@app.route("/api/commit", methods=["POST"])
def api_commit():
    try:
        payload = request.get_json(force=True)
        cards = payload.get("cards", [])
        card_type = payload.get("card_type", "basic")
        output = payload.get("output", "ankiconnect")
        deck = payload.get("deck", "Default")
        tags = payload.get("tags") or ["llm-generated"]
        if isinstance(tags, str):
            tags = [t for t in tags.split() if t]

        if not cards:
            return jsonify({"ok": False, "error": "No cards to send — generate some first."}), 400

        for c in cards:
            if "_image_b64" in c:
                c["_image_bytes"] = base64.b64decode(c.pop("_image_b64"))

        if output == "ankiconnect":
            added, skipped = gac.add_cards_via_ankiconnect(cards, deck, card_type, tags)
            return jsonify({"ok": True, "added": added, "skipped": skipped})

        elif output == "apkg":
            with tempfile.NamedTemporaryFile(suffix=".apkg", delete=False) as tmp:
                tmp_path = tmp.name
            gac.export_apkg(cards, deck, card_type, tmp_path)
            data = io.BytesIO(open(tmp_path, "rb").read())
            os.unlink(tmp_path)
            safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in deck) or "deck"
            return send_file(data, as_attachment=True, download_name=f"{safe_name}.apkg",
                              mimetype="application/octet-stream")

        elif output == "txt":
            with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as tmp:
                tmp_path = tmp.name
            gac.export_txt(cards, card_type, tags, tmp_path)
            data = io.BytesIO(open(tmp_path, "rb").read())
            os.unlink(tmp_path)
            return send_file(data, as_attachment=True, download_name="generated_cards.txt",
                              mimetype="text/plain")

        return jsonify({"ok": False, "error": f"Unknown output mode: {output}"}), 400

    except gac.CardGenError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": f"Unexpected error: {e}"}), 500


@app.route("/api/decks")
def api_decks():
    try:
        decks = gac.list_decks()
        return jsonify({"ok": True, "decks": decks})
    except gac.CardGenError as e:
        return jsonify({"ok": False, "error": str(e), "decks": []})


ANALYSIS_JOBS = {}
ANALYSIS_JOBS_LOCK = threading.Lock()
JOB_TTL_SECONDS = 30 * 60  # stale finished jobs get swept so the dict doesn't grow forever


def _set_job(job_id: str, **fields):
    with ANALYSIS_JOBS_LOCK:
        ANALYSIS_JOBS[job_id].update(fields)


def _sweep_old_jobs():
    cutoff = time.time() - JOB_TTL_SECONDS
    with ANALYSIS_JOBS_LOCK:
        stale = [jid for jid, j in ANALYSIS_JOBS.items()
                 if j.get("status") in ("done", "error") and j.get("finished_at", 0) < cutoff]
        for jid in stale:
            del ANALYSIS_JOBS[jid]


def run_analysis_job(job_id: str, deck: str, backend: str, model: str, ollama_host: str,
                      priorities: str, dup_threshold: float, chunk_size: int):
    try:
        _set_job(job_id, status="fetching", stage="Fetching cards from Anki…")
        notes = gac.fetch_deck_notes(deck)
        if not notes:
            _set_job(job_id, status="done", total=0, duplicates=[], issues=[],
                      failed_count=0, model=None, finished_at=time.time())
            return

        _set_job(job_id, status="duplicates", stage="Checking for near-duplicates…", total=len(notes))
        duplicates = gac.find_near_duplicates(notes, dup_threshold)

        total_batches = (len(notes) + chunk_size - 1) // chunk_size
        _set_job(job_id, status="analyzing", stage="Running LLM quality pass…",
                 duplicates_found=len(duplicates), completed_batches=0,
                 total_batches=total_batches, flagged_so_far=0, failed_so_far=0)

        def on_batch(batch_num, tb, batch_flagged, running_total, running_failed):
            _set_job(job_id, completed_batches=batch_num, total_batches=tb,
                     flagged_so_far=running_total, failed_so_far=running_failed,
                     stage=f"Analyzed batch {batch_num}/{tb} — {running_total} flagged, "
                           f"{running_failed} unanalyzable so far")

        issues, model_used, failed_notes = gac.analyze_cards_with_llm(
            notes, backend, model, ollama_host, priorities, chunk_size, on_batch=on_batch
        )

        # Keep the resume-relevant params on the job even after it's "done" —
        # a resume just spawns a fresh job that reuses these plus failed_notes.
        _set_job(job_id, status="done", total=len(notes), duplicates=duplicates,
                  issues=issues, failed_notes=failed_notes, failed_count=len(failed_notes),
                  model=model_used, stage="Done", finished_at=time.time(),
                  resume_params={"backend": backend, "model": model_used,
                                 "ollama_host": ollama_host, "priorities": priorities,
                                 "chunk_size": chunk_size})

    except gac.CardGenError as e:
        # Even a hard failure during fetch/duplicate-detection is a total
        # loss (nothing was analyzed yet) — but we still label it clearly.
        _set_job(job_id, status="error", error=str(e), finished_at=time.time())
    except Exception as e:
        _set_job(job_id, status="error", error=f"Unexpected error: {e}", finished_at=time.time())


def run_resume_job(job_id: str, failed_notes: list, prior_duplicates: list,
                    prior_issues: list, resume_params: dict, original_total: int):
    """Re-analyzes just the notes that failed in a previous job, then merges
    the result with what that previous job already found successfully."""
    try:
        total_batches = (len(failed_notes) + resume_params["chunk_size"] - 1) // resume_params["chunk_size"]
        _set_job(job_id, status="analyzing", stage="Re-analyzing previously-failed cards…",
                 duplicates_found=len(prior_duplicates), completed_batches=0,
                 total_batches=total_batches, flagged_so_far=0, failed_so_far=0)

        def on_batch(batch_num, tb, batch_flagged, running_total, running_failed):
            _set_job(job_id, completed_batches=batch_num, total_batches=tb,
                     flagged_so_far=running_total, failed_so_far=running_failed,
                     stage=f"Re-analyzed batch {batch_num}/{tb} — "
                           f"{running_failed} still unanalyzable so far")

        new_issues, model_used, still_failed = gac.analyze_cards_with_llm(
            failed_notes, resume_params["backend"], resume_params["model"],
            resume_params["ollama_host"], resume_params["priorities"],
            resume_params["chunk_size"], on_batch=on_batch,
        )

        merged_issues = prior_issues + new_issues
        _set_job(job_id, status="done", total=original_total, duplicates=prior_duplicates,
                  issues=merged_issues, failed_notes=still_failed, failed_count=len(still_failed),
                  model=model_used, stage="Done", finished_at=time.time(),
                  resume_params={**resume_params, "model": model_used},
                  is_resume_result=True)

    except gac.CardGenError as e:
        _set_job(job_id, status="error", error=str(e), finished_at=time.time())
    except Exception as e:
        _set_job(job_id, status="error", error=f"Unexpected error: {e}", finished_at=time.time())


@app.route("/api/analyze/start", methods=["POST"])
def api_analyze_start():
    payload = request.get_json(force=True)
    deck = (payload.get("deck") or "").strip()
    if not deck:
        return jsonify({"ok": False, "error": "Provide a deck name."}), 400

    backend = payload.get("backend", "ollama")
    model = payload.get("model") or None
    ollama_host = payload.get("ollama_host", os.environ.get("OLLAMA_HOST", "http://localhost:11434"))
    priorities = payload.get("priorities", "")
    try:
        dup_threshold = float(payload.get("dup_threshold", 0.85))
        chunk_size = int(payload.get("chunk_size", 40))
    except (TypeError, ValueError):
        return jsonify({"ok": False, "error": "Invalid threshold or chunk size."}), 400

    _sweep_old_jobs()
    job_id = str(uuid.uuid4())
    with ANALYSIS_JOBS_LOCK:
        ANALYSIS_JOBS[job_id] = {"status": "starting", "stage": "Starting…"}

    thread = threading.Thread(
        target=run_analysis_job,
        args=(job_id, deck, backend, model, ollama_host, priorities, dup_threshold, chunk_size),
        daemon=True,
    )
    thread.start()

    return jsonify({"ok": True, "job_id": job_id})


@app.route("/api/analyze/status/<job_id>")
def api_analyze_status(job_id):
    with ANALYSIS_JOBS_LOCK:
        job = ANALYSIS_JOBS.get(job_id)
    if job is None:
        return jsonify({"ok": False, "error": "Unknown job (it may have expired)."}), 404
    return jsonify({"ok": True, **job})


@app.route("/api/analyze/resume", methods=["POST"])
def api_analyze_resume():
    payload = request.get_json(force=True)
    prior_job_id = payload.get("job_id", "")

    with ANALYSIS_JOBS_LOCK:
        prior_job = ANALYSIS_JOBS.get(prior_job_id)

    if prior_job is None:
        return jsonify({"ok": False, "error": "That job has expired — nothing left to resume."}), 404
    failed_notes = prior_job.get("failed_notes") or []
    if not failed_notes:
        return jsonify({"ok": False, "error": "That job has no unanalyzed cards to resume."}), 400
    resume_params = prior_job.get("resume_params")
    if not resume_params:
        return jsonify({"ok": False, "error": "That job is missing the info needed to resume it."}), 400

    _sweep_old_jobs()
    new_job_id = str(uuid.uuid4())
    with ANALYSIS_JOBS_LOCK:
        ANALYSIS_JOBS[new_job_id] = {"status": "starting", "stage": "Resuming…"}

    thread = threading.Thread(
        target=run_resume_job,
        args=(new_job_id, failed_notes, prior_job.get("duplicates", []),
              prior_job.get("issues", []), resume_params, prior_job.get("total", len(failed_notes))),
        daemon=True,
    )
    thread.start()

    return jsonify({"ok": True, "job_id": new_job_id})


@app.route("/api/apply-fix", methods=["POST"])
def api_apply_fix():
    try:
        payload = request.get_json(force=True)
        note_id = int(payload["note_id"])
        is_cloze = bool(payload.get("is_cloze", False))
        front_or_text = payload.get("front_or_text", "")
        back = payload.get("back", "")
        gac.update_note_via_ankiconnect(note_id, front_or_text, back, is_cloze)
        return jsonify({"ok": True})
    except gac.CardGenError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": f"Unexpected error: {e}"}), 500


@app.route("/api/delete-note", methods=["POST"])
def api_delete_note():
    try:
        payload = request.get_json(force=True)
        note_id = int(payload["note_id"])
        gac.delete_notes_via_ankiconnect([note_id])
        return jsonify({"ok": True})
    except gac.CardGenError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception as e:
        return jsonify({"ok": False, "error": f"Unexpected error: {e}"}), 500


# --------------------------------------------------------------------------
# Front end
# --------------------------------------------------------------------------

@app.route("/")
def index():
    return Response(INDEX_HTML, mimetype="text/html")


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Card Catalog — Anki generator</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Special+Elite&family=Source+Serif+4:opsz,wght@8..60,400;8..60,600&family=IBM+Plex+Mono:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root{
    --paper:#F6F1E7;
    --paper-dim:#EFE7D8;
    --card:#FBF8F1;
    --ink:#241F1C;
    --ink-soft:#5B5147;
    --rule:#C9BFA9;
    --teal:#2F6F63;
    --teal-dark:#1F4B42;
    --amber:#C1801A;
    --danger:#9B4032;
    --shadow: 2px 3px 0 rgba(36,31,28,0.12);
  }
  *{box-sizing:border-box;}
  body{
    margin:0;
    background:var(--paper);
    color:var(--ink);
    font-family:'Source Serif 4', serif;
    -webkit-font-smoothing:antialiased;
  }
  .mono{font-family:'IBM Plex Mono', monospace;}
  .type{font-family:'Special Elite', cursive;}

  header{
    padding:28px 32px 18px;
    border-bottom:2px solid var(--ink);
    display:flex;
    align-items:baseline;
    justify-content:space-between;
    flex-wrap:wrap;
    gap:8px;
  }
  header h1{
    font-family:'Special Elite', cursive;
    font-size:28px;
    letter-spacing:0.5px;
    margin:0;
  }
  header .tag{
    font-family:'IBM Plex Mono', monospace;
    font-size:11px;
    letter-spacing:1.5px;
    text-transform:uppercase;
    color:var(--ink-soft);
    border:1px solid var(--rule);
    padding:4px 10px;
    border-radius:2px;
    background:var(--paper-dim);
  }

  .mode-tabs{
    display:flex;
    gap:0;
    padding:0 32px;
    border-bottom:1px solid var(--rule);
    background:var(--paper-dim);
  }
  .mode-tab{
    font-family:'IBM Plex Mono', monospace;
    font-size:12px;
    letter-spacing:0.5px;
    text-transform:uppercase;
    padding:12px 18px;
    border:none;
    background:transparent;
    color:var(--ink-soft);
    cursor:pointer;
    border-bottom:3px solid transparent;
  }
  .mode-tab.active{
    color:var(--teal-dark);
    border-bottom-color:var(--teal-dark);
  }
  .mode-tab:hover{color:var(--ink);}

  .issue-card{
    background:var(--card);
    border:1px solid var(--rule);
    border-radius:3px;
    padding:14px 16px;
    margin-bottom:12px;
    box-shadow:var(--shadow);
  }
  .issue-card .issue-label{
    font-family:'IBM Plex Mono', monospace;
    font-size:10px;
    letter-spacing:1px;
    text-transform:uppercase;
    color:var(--amber);
    margin-bottom:6px;
  }
  .issue-card .issue-note{
    font-family:'IBM Plex Mono', monospace;
    font-size:11px;
    color:var(--ink-soft);
    margin-bottom:8px;
  }
  .issue-card .issue-body p{margin:4px 0;}
  .issue-card .actions{display:flex; gap:8px; margin-top:10px;}
  .issue-card button{padding:6px 12px; font-size:10px;}
  .dup-pair .sim{
    font-family:'IBM Plex Mono', monospace;
    font-size:10px;
    color:var(--teal-dark);
  }

  main{
    display:grid;
    grid-template-columns:380px 1fr;
    gap:28px;
    padding:28px 32px 60px;
    max-width:1280px;
    margin:0 auto;
  }
  @media (max-width:900px){
    main{grid-template-columns:1fr;}
  }

  .panel{
    background:var(--card);
    border:1px solid var(--rule);
    border-radius:3px;
    padding:22px;
    box-shadow:var(--shadow);
  }
  .panel h2{
    font-family:'IBM Plex Mono', monospace;
    font-size:12px;
    letter-spacing:1.5px;
    text-transform:uppercase;
    color:var(--teal-dark);
    margin:0 0 16px;
    border-bottom:1px dashed var(--rule);
    padding-bottom:10px;
  }

  label{
    display:block;
    font-family:'IBM Plex Mono', monospace;
    font-size:11px;
    letter-spacing:0.5px;
    text-transform:uppercase;
    color:var(--ink-soft);
    margin:16px 0 5px;
  }
  label:first-of-type{margin-top:0;}

  input[type=text], input[type=number], textarea, select{
    width:100%;
    font-family:'Source Serif 4', serif;
    font-size:15px;
    padding:9px 10px;
    border:1px solid var(--rule);
    border-radius:2px;
    background:#fff;
    color:var(--ink);
  }
  textarea{resize:vertical; min-height:70px;}
  input:focus, textarea:focus, select:focus{
    outline:2px solid var(--teal);
    outline-offset:1px;
  }

  .row{display:flex; gap:10px;}
  .row > div{flex:1;}

  .tabs{display:flex; gap:6px; margin-bottom:4px;}
  .tab{
    flex:1;
    text-align:center;
    padding:8px 6px;
    font-family:'IBM Plex Mono', monospace;
    font-size:11px;
    letter-spacing:0.5px;
    text-transform:uppercase;
    border:1px solid var(--rule);
    background:var(--paper-dim);
    color:var(--ink-soft);
    cursor:pointer;
    border-radius:2px;
  }
  .tab.active{
    background:var(--teal);
    color:#fff;
    border-color:var(--teal-dark);
  }
  .tabpane{display:none;}
  .tabpane.active{display:block;}

  button{
    font-family:'IBM Plex Mono', monospace;
    font-size:12px;
    letter-spacing:0.5px;
    text-transform:uppercase;
    padding:11px 16px;
    border:1px solid var(--ink);
    border-radius:2px;
    background:var(--ink);
    color:var(--paper);
    cursor:pointer;
  }
  button:hover{background:var(--teal-dark); border-color:var(--teal-dark);}
  button:disabled{opacity:0.5; cursor:default;}
  button.secondary{
    background:var(--paper-dim);
    color:var(--ink);
    border-color:var(--rule);
  }
  button.secondary:hover{background:var(--rule); color:var(--ink);}
  button.danger{
    background:transparent;
    color:var(--danger);
    border-color:var(--danger);
    padding:4px 8px;
    font-size:10px;
  }
  button.danger:hover{background:var(--danger); color:#fff;}

  #generate-btn{width:100%; margin-top:20px; padding:13px;}

  .stamp{
    display:inline-block;
    font-family:'IBM Plex Mono', monospace;
    font-size:11px;
    letter-spacing:1px;
    text-transform:uppercase;
    color:var(--teal-dark);
    border:1.5px solid var(--teal-dark);
    border-radius:20px;
    padding:3px 12px;
    transform:rotate(-2deg);
    margin-bottom:16px;
  }

  .empty{
    color:var(--ink-soft);
    font-style:italic;
    padding:60px 20px;
    text-align:center;
    border:1px dashed var(--rule);
    border-radius:3px;
  }

  .stack{
    display:flex;
    flex-direction:column;
    gap:16px;
  }
  .flashcard{
    background:var(--card);
    border:1px solid var(--rule);
    border-top:3px dashed var(--rule);
    border-radius:3px;
    padding:16px 18px 14px;
    box-shadow:var(--shadow);
    position:relative;
  }
  .flashcard::before{
    content:"";
    position:absolute;
    top:-3px; left:22px;
    width:34px; height:14px;
    background:var(--amber);
    opacity:0.55;
    transform:rotate(-3deg);
  }
  .flashcard:nth-child(even)::before{
    background:var(--teal);
    left:auto; right:22px;
    transform:rotate(3deg);
  }
  .fc-head{
    display:flex;
    justify-content:space-between;
    align-items:center;
    margin-bottom:10px;
  }
  .fc-num{
    font-family:'IBM Plex Mono', monospace;
    font-size:11px;
    color:var(--ink-soft);
  }
  .fc-field-label{
    font-family:'IBM Plex Mono', monospace;
    font-size:10px;
    letter-spacing:1px;
    text-transform:uppercase;
    color:var(--teal-dark);
    margin-bottom:3px;
  }
  .flashcard textarea{
    border:none;
    background:transparent;
    padding:2px 0;
    font-size:15px;
  }
  .flashcard hr{
    border:none;
    border-top:1px dashed var(--rule);
    margin:10px 0;
  }

  .action-bar{
    margin-top:22px;
    padding-top:18px;
    border-top:2px solid var(--ink);
    display:flex;
    flex-wrap:wrap;
    gap:10px;
    align-items:center;
  }
  .action-bar .row2{display:flex; gap:10px; flex-wrap:wrap; flex:1;}

  #status{
    margin-top:14px;
    font-family:'IBM Plex Mono', monospace;
    font-size:13px;
  }
  #status.ok{color:var(--teal-dark);}
  #status.err{color:var(--danger);}

  .hint{
    font-family:'IBM Plex Mono', monospace;
    font-size:11px;
    color:var(--ink-soft);
    margin-top:4px;
  }
</style>
</head>
<body>

<header>
  <h1>Card Catalog</h1>
  <span class="tag">local · LLM → Anki</span>
</header>

<nav class="mode-tabs">
  <button type="button" class="mode-tab active" data-mode="generate">Generate Cards</button>
  <button type="button" class="mode-tab" data-mode="analyze">Analyze Deck</button>
</nav>

<main id="mode-generate" class="mode-view">
  <section class="panel" id="form-panel">
    <h2>Request Slip</h2>
    <form id="gen-form">
      <div class="tabs">
        <div class="tab active" data-pane="pane-topic">Topic</div>
        <div class="tab" data-pane="pane-file">File / PDF</div>
      </div>
      <div class="tabpane active" id="pane-topic">
        <label>Topic or source text</label>
        <textarea name="topic" placeholder="e.g. The Krebs cycle, or paste your notes here"></textarea>
      </div>
      <div class="tabpane" id="pane-file">
        <label>Upload .txt or .pdf</label>
        <input type="file" name="file" accept=".txt,.pdf">
        <label>PDF page range (optional)</label>
        <input type="text" name="pdf_pages" placeholder="e.g. 12-30">
        <div class="hint">Leave blank to use the whole document.</div>
        <label style="display:flex;align-items:center;gap:6px;text-transform:none;letter-spacing:0;margin-top:14px;font-size:13px;">
          <input type="checkbox" name="ocr" style="width:auto;margin:0;"> Scanned pages — OCR any page with no text layer
        </label>
        <div class="hint">Needs Tesseract installed on the server (apt/brew install tesseract-ocr).</div>
      </div>

      <label>Priorities <span class="hint" style="display:inline;text-transform:none;letter-spacing:0;">(optional)</span></label>
      <textarea name="priorities" placeholder="e.g. focus on mechanisms over dates; weight toward exam-style application questions; skip anything already well-known" style="min-height:55px;"></textarea>

      <label style="display:flex;align-items:center;gap:6px;text-transform:none;letter-spacing:0;margin-top:14px;font-size:13px;">
        <input type="checkbox" name="with_images" style="width:auto;margin:0;"> Add explanatory images where they'd genuinely help
      </label>
      <div class="hint">Pulled from Wikimedia Commons (openly licensed). Only added to cards where a visual actually aids understanding — most won't get one.</div>

      <div class="row">
        <div>
          <label>Number of cards</label>
          <input type="number" name="num_cards" id="num-cards-input" value="10" min="1" max="50">
          <label style="display:flex;align-items:center;gap:6px;text-transform:none;letter-spacing:0;margin-top:6px;font-size:11px;">
            <input type="checkbox" id="auto-count-check" style="width:auto;margin:0;"> Let the model decide
          </label>
        </div>
        <div>
          <label>Card type</label>
          <select name="card_type">
            <option value="basic">Basic (front/back)</option>
            <option value="cloze">Cloze deletion</option>
          </select>
        </div>
      </div>

      <label>Backend</label>
      <select name="backend" id="backend-select">
        <option value="ollama">Ollama (local)</option>
        <option value="claude">Claude</option>
        <option value="gemini">Gemini</option>
        <option value="openai">OpenAI (ChatGPT)</option>
      </select>

      <div id="ollama-fields">
        <label>Ollama host</label>
        <input type="text" name="ollama_host" value="http://localhost:11434">
        <label>Model</label>
        <select name="model_ollama" id="model-select">
          <option value="">qwen3:8b (default)</option>
        </select>
        <div class="hint" id="ollama-hint">Checking for local models…</div>
      </div>
      <div id="claude-fields" style="display:none">
        <label>Model</label>
        <input type="text" name="model_claude" placeholder="claude-haiku-4-5-20251001 (default)">
        <div class="hint">Reads ANTHROPIC_API_KEY from the server environment.</div>
      </div>
      <div id="gemini-fields" style="display:none">
        <label>Model</label>
        <input type="text" name="model_gemini" placeholder="gemini-3.5-flash-lite (default)">
        <div class="hint">Reads GEMINI_API_KEY from the server environment.</div>
      </div>
      <div id="openai-fields" style="display:none">
        <label>Model</label>
        <input type="text" name="model_openai" placeholder="gpt-4o-mini (default)">
        <div class="hint">Reads OPENAI_API_KEY from the server environment.</div>
      </div>

      <button type="submit" id="generate-btn">Draw Cards</button>
      <div id="gen-status" class="hint"></div>
    </form>
  </section>

  <section class="panel" id="preview-panel">
    <h2>The Drawer</h2>
    <div id="preview-body">
      <div class="empty">No cards drawn yet — fill out the slip and click "Draw Cards".</div>
    </div>
  </section>
</main>

<main id="mode-analyze" class="mode-view" style="display:none">
  <section class="panel" id="analyze-form-panel">
    <h2>Deck Inspection</h2>
    <form id="analyze-form">
      <label>Deck</label>
      <select name="deck" id="an-deck-select">
        <option value="">Loading decks…</option>
      </select>
      <div class="hint" id="an-deck-hint"></div>

      <label>Priorities <span class="hint" style="display:inline;text-transform:none;letter-spacing:0;">(optional)</span></label>
      <textarea name="priorities" placeholder="e.g. be strict about compound questions; ignore minor phrasing nitpicks" style="min-height:55px;"></textarea>

      <div class="row">
        <div>
          <label>Duplicate threshold</label>
          <input type="number" name="dup_threshold" id="an-dup-threshold" value="0.85" min="0.5" max="1" step="0.05">
        </div>
        <div>
          <label>Cards per LLM batch</label>
          <input type="number" name="chunk_size" value="40" min="5" max="100">
        </div>
      </div>

      <label>Backend</label>
      <select name="backend" id="an-backend-select">
        <option value="ollama">Ollama (local)</option>
        <option value="claude">Claude</option>
        <option value="gemini">Gemini</option>
        <option value="openai">OpenAI (ChatGPT)</option>
      </select>

      <div id="an-ollama-fields">
        <label>Ollama host</label>
        <input type="text" name="ollama_host" id="an-ollama-host" value="http://localhost:11434">
        <label>Model</label>
        <select name="model_ollama" id="an-model-select">
          <option value="">qwen3:8b (default)</option>
        </select>
        <div class="hint" id="an-ollama-hint"></div>
      </div>
      <div id="an-claude-fields" style="display:none">
        <label>Model</label>
        <input type="text" name="model_claude" placeholder="claude-haiku-4-5-20251001 (default)">
      </div>
      <div id="an-gemini-fields" style="display:none">
        <label>Model</label>
        <input type="text" name="model_gemini" placeholder="gemini-3.5-flash-lite (default)">
      </div>
      <div id="an-openai-fields" style="display:none">
        <label>Model</label>
        <input type="text" name="model_openai" placeholder="gpt-4o-mini (default)">
      </div>

      <button type="submit" id="analyze-btn">Inspect Deck</button>
      <div id="analyze-status" class="hint"></div>
    </form>
  </section>

  <section class="panel" id="analyze-results-panel">
    <h2>Findings</h2>
    <div id="analyze-body">
      <div class="empty">Pick a deck and click "Inspect Deck" to review it for duplicates and wording issues.</div>
    </div>
  </section>
</main>

<script>
const genForm = document.getElementById('gen-form');
const previewBody = document.getElementById('preview-body');
const genStatus = document.getElementById('gen-status');
const backendSelect = document.getElementById('backend-select');
const backendFieldSets = {
  ollama: document.getElementById('ollama-fields'),
  claude: document.getElementById('claude-fields'),
  gemini: document.getElementById('gemini-fields'),
  openai: document.getElementById('openai-fields'),
};
const modelSelect = document.getElementById('model-select');
const ollamaHint = document.getElementById('ollama-hint');

let currentCards = [];
let currentCardType = 'basic';

// tabs
document.querySelectorAll('.tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelectorAll('.tabpane').forEach(p => p.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById(tab.dataset.pane).classList.add('active');
  });
});

backendSelect.addEventListener('change', () => {
  Object.entries(backendFieldSets).forEach(([key, el]) => {
    el.style.display = (key === backendSelect.value) ? 'block' : 'none';
  });
});

async function loadOllamaModels(selectEl, hintEl){
  try{
    const res = await fetch('/api/ollama-models');
    const data = await res.json();
    if (data.ok && data.models.length){
      selectEl.innerHTML = data.models.map(m => `<option value="${m}">${m}</option>`).join('');
      hintEl.textContent = data.models.length + ' model(s) found on this machine.';
    } else {
      hintEl.textContent = 'Could not list local models — enter one manually if needed, or start `ollama serve`.';
    }
  } catch(e){
    hintEl.textContent = 'Could not reach Ollama — is it running?';
  }
}
loadOllamaModels(modelSelect, ollamaHint);

const numCardsInput = document.getElementById('num-cards-input');
const autoCountCheck = document.getElementById('auto-count-check');
autoCountCheck.addEventListener('change', () => {
  // A disabled field is omitted from FormData entirely on submit, which
  // the backend already treats as "no count given" → auto mode.
  numCardsInput.disabled = autoCountCheck.checked;
});

function renderCards(cards, cardType){
  currentCards = cards;
  currentCardType = cardType;

  if (!cards.length){
    previewBody.innerHTML = '<div class="empty">No cards drawn yet.</div>';
    return;
  }

  let html = `<div class="stamp">${cards.length} card${cards.length===1?'':'s'} drawn</div><div class="stack">`;
  cards.forEach((c, i) => {
    html += `<div class="flashcard" data-idx="${i}">`;
    html += `<div class="fc-head"><span class="fc-num mono">#${i+1}</span>`;
    html += `<button type="button" class="danger" onclick="removeCard(${i})">Discard</button></div>`;
    if (cardType === 'cloze'){
      html += `<div class="fc-field-label">Cloze text</div>`;
      html += `<textarea data-field="text">${escapeHtml(c.text || '')}</textarea>`;
    } else {
      html += `<div class="fc-field-label">Front</div>`;
      html += `<textarea data-field="front">${escapeHtml(c.front || '')}</textarea>`;
      html += `<hr>`;
      html += `<div class="fc-field-label">Back</div>`;
      html += `<textarea data-field="back">${escapeHtml(c.back || '')}</textarea>`;
    }
    if (c._image_b64){
      html += `<img src="data:image/jpeg;base64,${c._image_b64}" style="max-width:100%;border-radius:2px;margin-top:8px;border:1px solid var(--rule);">`;
      html += `<div class="hint" style="margin-top:4px;">Attached from Wikimedia Commons — review before relying on it, automatic image matches aren't always exactly right.</div>`;
    }
    html += `</div>`;
  });
  html += `</div>`;

  html += `
    <div class="action-bar">
      <div class="row2">
        <input type="text" id="deck-name" placeholder="Deck name" value="Default" style="flex:1;min-width:140px;">
        <input type="text" id="tags-input" placeholder="tags (space separated)" value="llm-generated" style="flex:1;min-width:140px;">
      </div>
      <div class="row2">
        <button type="button" class="secondary" onclick="commit('txt')">Download .txt</button>
        <button type="button" class="secondary" onclick="commit('apkg')">Download .apkg</button>
        <button type="button" onclick="commit('ankiconnect')">Send to Anki</button>
      </div>
    </div>
    <div id="status"></div>
  `;

  previewBody.innerHTML = html;

  // sync edits back into currentCards as the user types
  previewBody.querySelectorAll('.flashcard').forEach(card => {
    const idx = parseInt(card.dataset.idx, 10);
    card.querySelectorAll('textarea').forEach(ta => {
      ta.addEventListener('input', () => {
        currentCards[idx][ta.dataset.field] = ta.value;
      });
    });
  });
}

function escapeHtml(s){
  return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}

function removeCard(idx){
  currentCards.splice(idx, 1);
  renderCards(currentCards, currentCardType);
}

genForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  const btn = document.getElementById('generate-btn');
  btn.disabled = true;
  btn.textContent = 'Drawing…';
  genStatus.textContent = '';

  const fd = new FormData(genForm);
  const backendVal = fd.get('backend');
  const modelByBackend = {
    ollama: fd.get('model_ollama'),
    claude: fd.get('model_claude'),
    gemini: fd.get('model_gemini'),
    openai: fd.get('model_openai'),
  };
  fd.set('model', modelByBackend[backendVal] || '');

  try {
    const res = await fetch('/api/generate', { method: 'POST', body: fd });
    const data = await res.json();
    if (!data.ok){
      genStatus.textContent = 'Error: ' + data.error;
      genStatus.className = 'hint';
      genStatus.style.color = '#9B4032';
    } else {
      genStatus.textContent = `Generated ${data.cards.length} card(s) with ${data.backend}:${data.model}`;
      genStatus.style.color = '';
      renderCards(data.cards, data.card_type);
    }
  } catch(err){
    genStatus.textContent = 'Request failed: ' + err;
  } finally {
    btn.disabled = false;
    btn.textContent = 'Draw Cards';
  }
});

async function commit(output){
  const statusEl = document.getElementById('status');
  statusEl.textContent = 'Working…';
  statusEl.className = '';

  const deck = document.getElementById('deck-name').value || 'Default';
  const tags = document.getElementById('tags-input').value || 'llm-generated';

  const payload = {
    cards: currentCards,
    card_type: currentCardType,
    output: output,
    deck: deck,
    tags: tags
  };

  try {
    const res = await fetch('/api/commit', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });

    const contentType = res.headers.get('Content-Type') || '';
    if (contentType.includes('application/json')){
      const data = await res.json();
      if (!data.ok){
        statusEl.textContent = 'Error: ' + data.error;
        statusEl.className = 'err';
      } else {
        statusEl.textContent = `Added ${data.added} card(s) to Anki` + (data.skipped ? `, skipped ${data.skipped} duplicate(s).` : '.');
        statusEl.className = 'ok';
      }
    } else {
      // file download
      const blob = await res.blob();
      const disposition = res.headers.get('Content-Disposition') || '';
      const match = disposition.match(/filename="?([^"]+)"?/);
      const filename = match ? match[1] : (output === 'apkg' ? 'deck.apkg' : 'cards.txt');
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url; a.download = filename;
      document.body.appendChild(a); a.click(); a.remove();
      URL.revokeObjectURL(url);
      statusEl.textContent = `Downloaded ${filename}`;
      statusEl.className = 'ok';
    }
  } catch(err){
    statusEl.textContent = 'Request failed: ' + err;
    statusEl.className = 'err';
  }
}

// -------------------- Mode switching --------------------
document.querySelectorAll('.mode-tab').forEach(tab => {
  tab.addEventListener('click', () => {
    document.querySelectorAll('.mode-tab').forEach(t => t.classList.remove('active'));
    tab.classList.add('active');
    document.getElementById('mode-generate').style.display = (tab.dataset.mode === 'generate') ? 'grid' : 'none';
    document.getElementById('mode-analyze').style.display = (tab.dataset.mode === 'analyze') ? 'grid' : 'none';
    if (tab.dataset.mode === 'analyze' && !decksLoaded) loadDecks();
  });
});

// -------------------- Analyze Deck --------------------
const analyzeForm = document.getElementById('analyze-form');
const analyzeBody = document.getElementById('analyze-body');
const analyzeStatus = document.getElementById('analyze-status');
const anDeckSelect = document.getElementById('an-deck-select');
const anDeckHint = document.getElementById('an-deck-hint');
const anBackendSelect = document.getElementById('an-backend-select');
const anModelSelect = document.getElementById('an-model-select');
const anOllamaHint = document.getElementById('an-ollama-hint');
const anFieldSets = {
  ollama: document.getElementById('an-ollama-fields'),
  claude: document.getElementById('an-claude-fields'),
  gemini: document.getElementById('an-gemini-fields'),
  openai: document.getElementById('an-openai-fields'),
};
let decksLoaded = false;
let currentDuplicates = [];
let currentIssues = [];

anBackendSelect.addEventListener('change', () => {
  Object.entries(anFieldSets).forEach(([key, el]) => {
    el.style.display = (key === anBackendSelect.value) ? 'block' : 'none';
  });
});

async function loadDecks(){
  try{
    const res = await fetch('/api/decks');
    const data = await res.json();
    if (data.ok && data.decks.length){
      anDeckSelect.innerHTML = data.decks.map(d => `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`).join('');
      anDeckHint.textContent = '';
      decksLoaded = true;
    } else {
      anDeckSelect.innerHTML = '<option value="">No decks found</option>';
      anDeckHint.textContent = data.error || 'Could not list decks — is Anki open with AnkiConnect installed?';
    }
  } catch(e){
    anDeckHint.textContent = 'Could not reach the server: ' + e;
  }
  loadOllamaModels(anModelSelect, anOllamaHint);
}

let currentAnalyzeJobId = null;

function renderFindings(data){
  currentDuplicates = data.duplicates || [];
  currentIssues = data.issues || [];
  const failedCount = data.failed_count || 0;

  if (!currentDuplicates.length && !currentIssues.length && !failedCount){
    analyzeBody.innerHTML = '<div class="empty">No issues found — this deck looks healthy by these checks.</div>';
    return;
  }

  let html = `<div class="stamp">${data.total} card(s) reviewed</div>`;

  if (failedCount){
    html += `<div class="issue-card" style="border-color:var(--amber);background:var(--paper-dim);">
      <div class="issue-label" style="color:var(--amber);">${failedCount} card(s) could not be analyzed</div>
      <div class="hint">Batch errors during the LLM pass — everything else here is still valid and safe to act on.</div>
      <div class="actions"><button type="button" onclick="resumeAnalysis()">Resume analysis of remaining cards</button></div>
    </div>`;
  }

  if (currentDuplicates.length){
    html += `<h3 style="font-family:'IBM Plex Mono',monospace;font-size:12px;text-transform:uppercase;color:var(--teal-dark);margin:14px 0 8px;">Possible duplicates (${currentDuplicates.length})</h3>`;
    currentDuplicates.forEach((d, i) => {
      html += `<div class="issue-card dup-pair" data-idx="${i}">
        <div class="issue-label sim">${Math.round(d.similarity*100)}% similar &middot; notes ${d.note_a} / ${d.note_b}</div>
        <div class="issue-body"><p><strong>A (${d.note_a}):</strong> ${escapeHtml(d.text_a)}</p><p><strong>B (${d.note_b}):</strong> ${escapeHtml(d.text_b)}</p></div>
        <div class="actions">
          <button type="button" class="danger" onclick="deleteDuplicate(${i}, 'a')">Delete A</button>
          <button type="button" class="danger" onclick="deleteDuplicate(${i}, 'b')">Delete B</button>
          <button type="button" class="secondary" onclick="dismissCard(this)">Dismiss</button>
        </div>
      </div>`;
    });
  }

  if (currentIssues.length){
    html += `<h3 style="font-family:'IBM Plex Mono',monospace;font-size:12px;text-transform:uppercase;color:var(--teal-dark);margin:14px 0 8px;">Cards to improve (${currentIssues.length})</h3>`;
    currentIssues.forEach((q, i) => {
      const isCloze = 'text' in q;
      html += `<div class="issue-card" data-idx="${i}">
        <div class="issue-label">Note ${q.id}</div>
        <div class="issue-note">${escapeHtml(q.issue || '')}</div>
        <div class="issue-body">`;
      if (isCloze){
        html += `<p><strong>Suggested:</strong> <span contenteditable="true" data-field="text" class="fix-field">${escapeHtml(q.text || '')}</span></p>`;
      } else {
        html += `<p><strong>Front:</strong> <span contenteditable="true" data-field="front" class="fix-field">${escapeHtml(q.front || '')}</span></p>
                  <p><strong>Back:</strong> <span contenteditable="true" data-field="back" class="fix-field">${escapeHtml(q.back || '')}</span></p>`;
      }
      html += `</div>
        <div class="actions">
          <button type="button" onclick="applyFix(${i}, ${isCloze})">Apply to Anki</button>
          <button type="button" class="secondary" onclick="dismissCard(this)">Dismiss</button>
        </div>
      </div>`;
    });
  }

  analyzeBody.innerHTML = html;
}

function dismissCard(buttonEl){
  const card = buttonEl.closest('.issue-card');
  card.style.opacity = '0.35';
  card.querySelector('.actions').innerHTML = '<span class="hint">Dismissed (no change made).</span>';
}

async function deleteDuplicate(idx, which){
  const d = currentDuplicates[idx];
  const noteId = (which === 'a') ? d.note_a : d.note_b;
  const text = (which === 'a') ? d.text_a : d.text_b;
  if (!confirm(`Permanently delete note ${noteId} from Anki?\n\n"${text}"\n\nThis cannot be undone from here.`)) return;

  const card = document.querySelectorAll('#analyze-body .dup-pair')[idx];
  try {
    const res = await fetch('/api/delete-note', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ note_id: noteId })
    });
    const data = await res.json();
    if (data.ok){
      card.style.opacity = '0.35';
      card.querySelector('.actions').innerHTML = `<span class="hint" style="color:var(--danger)">Deleted note ${noteId}.</span>`;
    } else {
      alert('Failed to delete: ' + data.error);
    }
  } catch(e){
    alert('Request failed: ' + e);
  }
}

async function applyFix(idx, isCloze){
  const q = currentIssues[idx];
  const card = document.querySelectorAll('#analyze-body .issue-card:not(.dup-pair)')[idx];
  const fields = card.querySelectorAll('.fix-field');

  let payload = { note_id: q.id, is_cloze: isCloze };
  if (isCloze){
    payload.front_or_text = fields[0].textContent;
  } else {
    payload.front_or_text = fields[0].textContent;
    payload.back = fields[1].textContent;
  }

  if (!confirm(`Write this suggested fix into note ${q.id}? This overwrites its current content in Anki.`)) return;

  try {
    const res = await fetch('/api/apply-fix', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (data.ok){
      card.style.opacity = '0.5';
      card.querySelector('.actions').innerHTML = '<span class="hint" style="color:var(--teal-dark)">Applied.</span>';
    } else {
      alert('Failed to apply: ' + data.error);
    }
  } catch(e){
    alert('Request failed: ' + e);
  }
}

let activePollTimer = null;

function stopPolling(){
  if (activePollTimer){ clearTimeout(activePollTimer); activePollTimer = null; }
}

function renderProgress(job){
  let html = `<div class="empty" style="text-align:left;padding:24px;">`;
  html += `<div class="hint" style="margin-bottom:10px;">${escapeHtml(job.stage || 'Working…')}</div>`;
  if (job.status === 'analyzing' && job.total_batches){
    const pct = Math.round((job.completed_batches / job.total_batches) * 100);
    html += `<div style="background:var(--paper-dim);border:1px solid var(--rule);border-radius:3px;height:14px;overflow:hidden;">
      <div style="background:var(--teal);height:100%;width:${pct}%;transition:width 0.3s;"></div>
    </div>`;
    html += `<div class="hint" style="margin-top:6px;">Batch ${job.completed_batches}/${job.total_batches} &middot; ${job.flagged_so_far || 0} flagged so far</div>`;
  }
  html += `</div>`;
  analyzeBody.innerHTML = html;
}

const MAX_POLL_FAILURES = 6;  // ~1min of retrying (with backoff) before giving up
let pollFailureCount = 0;

async function pollJob(jobId, backendLabel){
  currentAnalyzeJobId = jobId;
  try {
    const res = await fetch(`/api/analyze/status/${jobId}`);
    const job = await res.json();
    pollFailureCount = 0;  // reset on any successful round-trip

    if (!job.ok){
      stopPolling();
      resetAnalyzeButton();
      analyzeBody.innerHTML = '<div class="empty">Error: ' + escapeHtml(job.error) + '</div>';
      return;
    }

    if (job.status === 'done'){
      stopPolling();
      resetAnalyzeButton();
      if (job.total === 0){
        analyzeBody.innerHTML = '<div class="empty">No cards found in that deck.</div>';
      } else {
        renderFindings(job);
        analyzeStatus.textContent = `Reviewed with ${backendLabel}:${job.model || ''}`;
      }
      return;
    }

    if (job.status === 'error'){
      stopPolling();
      resetAnalyzeButton();
      analyzeBody.innerHTML = '<div class="empty">Error: ' + escapeHtml(job.error) + '</div>';
      return;
    }

    renderProgress(job);
    activePollTimer = setTimeout(() => pollJob(jobId, backendLabel), 1000);

  } catch(err){
    // A single failed fetch is very likely just a transient network blip
    // (VPN reconnect, WiFi drop) — the analysis itself runs server-side in
    // a background thread and keeps going regardless. Retry with backoff
    // instead of abandoning it immediately.
    pollFailureCount++;
    if (pollFailureCount <= MAX_POLL_FAILURES){
      const waitMs = Math.min(1000 * pollFailureCount, 8000);
      analyzeStatus.textContent = `Connection hiccup, retrying… (${pollFailureCount}/${MAX_POLL_FAILURES})`;
      activePollTimer = setTimeout(() => pollJob(jobId, backendLabel), waitMs);
    } else {
      stopPolling();
      resetAnalyzeButton();
      analyzeStatus.textContent = '';
      analyzeBody.innerHTML = `<div class="empty">
        Lost connection while polling: ${escapeHtml(String(err))}<br><br>
        The analysis may still be running on the server — it doesn't stop just because
        the browser lost touch with it.
        <br><br>
        <button type="button" onclick="resumePolling('${jobId}', '${backendLabel}')">Try reconnecting</button>
      </div>`;
    }
  }
}

function resumePolling(jobId, backendLabel){
  pollFailureCount = 0;
  const btn = document.getElementById('analyze-btn');
  btn.disabled = true;
  btn.textContent = 'Inspecting…';
  analyzeBody.innerHTML = '<div class="empty">Reconnecting…</div>';
  pollJob(jobId, backendLabel);
}

async function resumeAnalysis(){
  if (!currentAnalyzeJobId){
    alert('No job to resume — that reference has been lost. Re-run the full analysis instead.');
    return;
  }
  const btn = document.getElementById('analyze-btn');
  btn.disabled = true;
  btn.textContent = 'Resuming…';
  pollFailureCount = 0;
  analyzeBody.innerHTML = '<div class="empty">Resuming analysis of the previously-failed cards…</div>';

  try {
    const res = await fetch('/api/analyze/resume', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ job_id: currentAnalyzeJobId })
    });
    const data = await res.json();
    if (!data.ok){
      analyzeBody.innerHTML = '<div class="empty">Error: ' + escapeHtml(data.error) + '</div>';
      resetAnalyzeButton();
      return;
    }
    pollJob(data.job_id, document.getElementById('an-backend-select').value);
  } catch(err){
    analyzeBody.innerHTML = '<div class="empty">Request failed: ' + err + '</div>';
    resetAnalyzeButton();
  }
}

function resetAnalyzeButton(){
  const btn = document.getElementById('analyze-btn');
  btn.disabled = false;
  btn.textContent = 'Inspect Deck';
}

analyzeForm.addEventListener('submit', async (e) => {
  e.preventDefault();
  stopPolling();
  pollFailureCount = 0;
  const btn = document.getElementById('analyze-btn');
  btn.disabled = true;
  btn.textContent = 'Inspecting…';
  analyzeStatus.textContent = '';
  analyzeBody.innerHTML = '<div class="empty">Starting…</div>';

  const fd = new FormData(analyzeForm);
  const anBackendVal = fd.get('backend');
  const anModelByBackend = {
    ollama: fd.get('model_ollama'),
    claude: fd.get('model_claude'),
    gemini: fd.get('model_gemini'),
    openai: fd.get('model_openai'),
  };
  const payload = {
    deck: fd.get('deck'),
    priorities: fd.get('priorities'),
    dup_threshold: fd.get('dup_threshold'),
    chunk_size: fd.get('chunk_size'),
    backend: anBackendVal,
    model: anModelByBackend[anBackendVal] || '',
    ollama_host: fd.get('ollama_host'),
  };

  try {
    const res = await fetch('/api/analyze/start', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(payload)
    });
    const data = await res.json();
    if (!data.ok){
      analyzeBody.innerHTML = '<div class="empty">Error: ' + escapeHtml(data.error) + '</div>';
      resetAnalyzeButton();
      return;
    }
    pollJob(data.job_id, payload.backend);
  } catch(err){
    analyzeBody.innerHTML = '<div class="empty">Request failed: ' + err + '</div>';
    resetAnalyzeButton();
  }
});
</script>
</body>
</html>
"""



if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"Card Catalog running at http://{host}:{port}"
          f"{' (reachable from other machines)' if host != '127.0.0.1' else ' (localhost only)'}")
    app.run(host=host, port=port, debug=False, threaded=True)
