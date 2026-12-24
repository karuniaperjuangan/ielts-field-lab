"""IELTS Coach. Local web app: python app/server.py -> http://127.0.0.1:8321"""
import csv
import io
import json
import os
import queue
import re
import sqlite3
import sys
import threading
import traceback
import urllib.request
import uuid
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge as J
import local_speaking_onnx as L
import scoring as S
import speech

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv():
    env_path = ROOT / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        k = k.strip()
        v = v.strip().strip("'\"")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv()
if os.environ.get("OPENAI_API_KEY") and not os.environ.get("JUDGE_API_KEY"):
    os.environ["JUDGE_API_KEY"] = os.environ["OPENAI_API_KEY"]
DATA = Path(os.environ.get("IELTS_DATA", ROOT / "data"))
FILES = DATA / "files"
FILES.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("PORT", 8321))
LOCK = threading.RLock()
JOBS = queue.Queue()
SKILLS = ("listening", "reading", "writing", "speaking")

db = sqlite3.connect(DATA / "ielts.db", check_same_thread=False)
db.row_factory = sqlite3.Row
db.executescript("""
CREATE TABLE IF NOT EXISTS tests(id INTEGER PRIMARY KEY, day TEXT, skill TEXT, title TEXT, status TEXT,
  note TEXT, band REAL, input TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS golden(id INTEGER PRIMARY KEY, kind TEXT, title TEXT, input TEXT, human TEXT,
  status TEXT, note TEXT, raw TEXT, signature TEXT);
CREATE TABLE IF NOT EXISTS settings(k TEXT PRIMARY KEY, v TEXT);""")


def run(sql, *args):
    with LOCK, db:
        cur = db.execute(sql, args)
        return cur.lastrowid if sql.lstrip()[:6].upper() == "INSERT" else [dict(r) for r in cur.fetchall()]


DEFAULTS = {"provider": "onnx", "base_url": "http://127.0.0.1:8322/v1", "model": "local-onnx",
            "asr": "moona3k/mlx-qwen3-asr-0.6b-8bit", "module": "academic", "target": "7",
            "speaking_engine": "gop_llm"}


def settings():
    saved = {r["k"]: r["v"] for r in run("SELECT * FROM settings") if r["k"] in DEFAULTS}
    if saved.get("provider") == "ollama":          # databases from before the ONNX service
        saved.update({k: DEFAULTS[k] for k in ("provider", "base_url", "model")})
    if saved.get("speaking_engine") not in (None, "gop_llm", "local_onnx"):
        saved["speaking_engine"] = DEFAULTS["speaking_engine"]
    return {**DEFAULTS, **saved}


def signature(cfg, kind):
    if kind != "speaking":
        return f"{cfg['provider']}:{cfg['model']}"
    eng = cfg.get("speaking_engine", "gop_llm")
    if eng == "local_onnx":
        return f"local_onnx:{L.ACOUSTIC_REPO}:{L.MULTIMODAL_REPO}:{cfg['asr']}"
    return f"{cfg['provider']}:{cfg['model']}:{cfg['asr']}:{speech.PHONE_MODEL}"


def golden(kind, cfg, skip=None):
    """Examiner-scored samples already marked with the current models."""
    rows = run("SELECT * FROM golden WHERE kind=? AND status='done' AND signature=? AND id IS NOT ?",
               kind, signature(cfg, kind), skip)
    return [{"id": r["id"], "title": r["title"], "human": json.loads(r["human"]), "raw": json.loads(r["raw"]),
             **{k: json.loads(r["input"]).get(k, "") for k in ("prompt", "response")}} for r in rows]


def anchors(kind, skip=None):
    """Examiner-scored texts the judge may look at. A sample never sees itself."""
    out = []
    for r in run("SELECT * FROM golden WHERE kind=? AND id IS NOT ?", kind, skip):
        inp = json.loads(r["input"])
        if inp.get("response"):
            out.append({"prompt": inp.get("prompt", ""), "response": inp["response"], "human": json.loads(r["human"])})
    return out


# ---------- evaluation ----------
def file_path(name):
    if not name:
        return None
    if not re.fullmatch(r"[0-9a-f]{32}\.(wav|jpg)", name):
        raise ValueError("Bad file name.")
    return FILES / name


def mark_text(kind, prompt, response, image, cfg, progress, skip=None):
    facts = {}
    if kind != "speaking":
        facts = {"minimum_words": 150 if kind == "task1" else 250, "module": cfg["module"]}
    return J.judge(cfg, kind, prompt, response, anchors(kind, skip), facts, file_path(image), progress)


def _transcribe_and_free(pcm, asr_model, progress):
    progress("Writing the transcript")
    chunks = speech.transcribe(pcm, asr_model)
    speech.free_memory()
    if not chunks:
        raise ValueError("No English speech was found in the recording.")
    return chunks


def mark_speaking(prompt, audio, cfg, progress, skip=None, part_number=2):
    eng = cfg.get("speaking_engine", "gop_llm")
    wav_path = file_path(audio)
    if eng == "local_onnx":
        pcm = speech.read_wav(wav_path)
        if len(pcm) < 3 * speech.SR:
            raise ValueError("The recording is too short.")
        if float(abs(pcm).max()) < 0.005:
            raise ValueError("The recording is silent. Check the microphone.")
        chunks = _transcribe_and_free(pcm, cfg["asr"], progress)
        transcript = " ".join(c["text"].strip() for c in chunks)
        return L.evaluate_speaking_local(
            pcm=pcm, transcript=transcript, prompt=prompt, part_number=part_number,
            progress=progress, unload_after=True,
        )

    a = speech.analyse(wav_path, cfg["asr"], progress)
    facts = {**a["fluency"], "minutes": round(a["seconds"] / 60, 1)}
    r = J.judge(cfg, "speaking", prompt, a["transcript"], anchors("speaking", skip), facts, None, progress)
    r["raw"]["P"] = a["raw_pronunciation"]
    r["speech"] = a
    return r


def combine_speech(recordings):
    """One set of pronunciation and fluency measurements for several recordings."""
    def mean(pairs):
        pairs = [(v, w) for v, w in pairs if v is not None and w]
        return sum(v * w for v, w in pairs) / sum(w for _, w in pairs) if pairs else None
    spoken = [r["fluency"].get("speaking_seconds", 0) for r in recordings]
    flu = {}
    for k in {k for r in recordings for k in r["fluency"]}:
        values = [r["fluency"].get(k) for r in recordings]
        if k in ("repeated_words", "speaking_seconds"):
            flu[k] = sum(v or 0 for v in values)
        elif k == "longest_pause_seconds":
            flu[k] = max(v or 0 for v in values)
        else:
            flu[k] = round(mean(zip(values, spoken)), 1)
    acc = mean((r["sound_accuracy"], sum(len(w["phones"]) for w in r["words"])) for r in recordings)
    pitch = mean((r["pitch_movement"], r["seconds"]) for r in recordings)
    return {"sound_accuracy": round(acc, 3), "pitch_movement": None if pitch is None else round(pitch, 1),
            "fluency": flu, "seconds": sum(r["seconds"] for r in recordings),
            "problem_sounds": speech.problem_sounds([w for r in recordings for w in r["words"]])}


def pronunciation_feedback(a):
    text = f"{round(a['sound_accuracy'] * 100)}% of your sounds were clear."
    if a["problem_sounds"]:
        text += " Practise " + "; ".join(
            f"/{p['sound']}/ (unclear {p['wrong']} of {p['total']} times, as in {', '.join(p['words'][:3])})"
            for p in a["problem_sounds"][:3]) + "."
    if a["pitch_movement"] is not None and a["pitch_movement"] < 1.5:
        text += " Your voice is quite flat. Raise your pitch on important words."
    return {"reason": text + " This is measured from the audio by a model that can be wrong, so check by ear.",
            "evidence": []}


def mark_speaking_parts(items, cfg, progress):
    """items: [{part, question, audio}]. Bands per IELTS part and across all of them."""
    eng = cfg.get("speaking_engine", "gop_llm")
    if eng == "local_onnx":
        recorded = []
        for i, item in enumerate(items, 1):
            wav_path = file_path(item["audio"])
            pcm = speech.read_wav(wav_path)
            if len(pcm) < 3 * speech.SR:
                raise ValueError("The recording is too short.")
            if float(abs(pcm).max()) < 0.005:
                raise ValueError("The recording is silent. Check the microphone.")
            chunks = _transcribe_and_free(pcm, cfg["asr"], lambda s, i=i: progress(f"Recording {i} of {len(items)}: {s}"))
            tr = " ".join(c["text"].strip() for c in chunks)
            recorded.append({"part": item["part"], "question": item.get("question", ""),
                             "audio": item["audio"], "pcm": pcm, "transcript": tr,
                             "seconds": round(len(pcm) / speech.SR)})

        parts = []
        for n in sorted({r["part"] for r in recorded}):
            recs = [r for r in recorded if r["part"] == n]
            pcm_all = L.np.concatenate([r["pcm"] for r in recs])
            prompt = f"IELTS Speaking Part {n}\n" + "\n".join(r["question"] for r in recs)
            tr_all = "\n\n".join(r["transcript"] for r in recs)
            r = L.evaluate_speaking_local(
                pcm=pcm_all, transcript=tr_all, prompt=prompt, part_number=n,
                progress=lambda s, n=n: progress(f"Part {n}: {s}"), unload_after=True,
            )
            rec_summaries = [{"part": x["part"], "question": x["question"], "audio": x["audio"],
                              "transcript": x["transcript"], "words": [], "seconds": x["seconds"]} for x in recs]
            parts.append({**finish(r, "speaking", cfg), "part": n, "speech": r["speech"], "recordings": rec_summaries})

        total_sec = max(1, sum(p["speech"]["seconds"] for p in parts))
        raw = {c: sum(p["raw"][c] * max(1, p["speech"]["seconds"]) for p in parts) / total_sec
               for c in S.CRITERIA["speaking"]}
        feedback = {"P": parts[0]["feedback"]["P"]}
        for key in ("strengths", "next_steps"):
            ranked = [s for row in zip_longest(*[p["feedback"][key] for p in parts]) for s in row if s]
            feedback[key] = list(dict.fromkeys(ranked))[:4]
        total_speech = {
            "transcript": "\n\n".join(r["transcript"] for r in recorded),
            "words": [],
            "fluency": parts[0]["speech"]["fluency"],
            "pitch_movement": parts[0]["speech"]["pitch_movement"],
            "sound_accuracy": round(min(1.0, max(0.0, (raw["P"] - 1.0) / 8.0)), 3),
            "problem_sounds": [],
            "raw_pronunciation": round(raw["P"], 2),
            "seconds": total_sec,
        }
        return {**finish({"raw": raw, "feedback": feedback}, "speaking", cfg),
                "marked_by": "Local Speaking ONNX",
                "speech": total_speech, "parts": parts,
                "missing": [n for n in (1, 2, 3) if n not in {p["part"] for p in parts}]}

    progress("Loading the pronunciation model")
    phones = speech.PhoneModel()
    recorded = []
    for i, item in enumerate(items, 1):
        a = speech.analyse(file_path(item["audio"]), cfg["asr"],
                           lambda s: progress(f"Recording {i} of {len(items)}: {s}"), phone_model=phones)
        recorded.append({**a, "part": item["part"], "question": item.get("question", ""), "audio": item["audio"]})
    del phones
    speech.free_memory()

    parts = []
    for n in sorted({r["part"] for r in recorded}):
        recs = [r for r in recorded if r["part"] == n]
        a = combine_speech(recs)
        prompt = f"IELTS Speaking Part {n}\n" + "\n".join(r["question"] for r in recs)
        r = J.judge(cfg, "speaking", prompt, "\n\n".join(x["transcript"] for x in recs), anchors("speaking"),
                    {**a["fluency"], "minutes": round(a["seconds"] / 60, 1)}, None,
                    lambda s: progress(f"Part {n}: {s}"))
        r["raw"]["P"] = round(speech.pronunciation_band(a["sound_accuracy"], a["pitch_movement"], a["fluency"]), 2)
        r["feedback"]["P"] = pronunciation_feedback(a)
        parts.append({**finish(r, "speaking", cfg), "part": n, "speech": a, "recordings": recs})

    total = combine_speech(recorded)
    # IELTS rates the average performance over all parts, so longer parts weigh more
    raw = {c: sum(p["raw"][c] * p["speech"]["seconds"] for p in parts) / total["seconds"]
           for c in S.CRITERIA["speaking"]}
    feedback = {"P": pronunciation_feedback(total)}
    for key in ("strengths", "next_steps"):          # one from each part in turn
        ranked = [s for row in zip_longest(*[p["feedback"][key] for p in parts]) for s in row if s]
        feedback[key] = list(dict.fromkeys(ranked))[:4]
    return {**finish({"raw": raw, "feedback": feedback}, "speaking", cfg), "speech": total, "parts": parts,
            "missing": [n for n in (1, 2, 3) if n not in {p["part"] for p in parts}]}


def finish(r, kind, cfg):
    samples = golden(kind, cfg)
    r["criteria"] = S.apply_corrections(r["raw"], S.corrections(samples, kind))
    r["band"] = S.section_band(r["criteria"])
    rep = S.accuracy_report(samples, kind)
    r["checked"] = {"n": rep["n"], "mae": rep.get("mae"), "corrected": rep["n"] >= S.MIN_SAMPLES}
    return r


def evaluate(t, progress):
    cfg, inp = settings(), json.loads(t["input"])
    if t["skill"] in ("listening", "reading"):
        return S.mark_objective(inp["answers"], inp["key"], t["skill"], inp.get("module") or cfg["module"])
    if t["skill"] == "speaking":
        if inp.get("parts"):
            return mark_speaking_parts(inp["parts"], cfg, progress)
        return finish(mark_speaking(inp.get("prompt", ""), inp["audio"], cfg, progress), "speaking", cfg)
    out = {"tasks": {}}
    for kind in ("task1", "task2"):
        task = inp.get(kind) or {}
        if (task.get("response") or "").strip():
            label = "Task " + kind[-1]
            r = mark_text(kind, task.get("prompt", ""), task["response"], task.get("image"), cfg,
                          lambda s, label=label: progress(f"{label}: {s}"))
            out["tasks"][kind] = finish(r, kind, cfg)
    if not out["tasks"]:
        raise ValueError("There is no text to mark.")
    b = {k: v["band"] for k, v in out["tasks"].items()}
    out["band"] = S.writing_band(b.get("task1"), b.get("task2"))
    return out


def worker():
    while True:
        table, rid = JOBS.get()
        try:
            rows = run(f"SELECT * FROM {table} WHERE id=?", rid)
            if not rows:
                continue
            say = lambda s: run(f"UPDATE {table} SET status='running', note=? WHERE id=?", s, rid)
            say("Starting")
            if table == "tests":
                r = evaluate(rows[0], say)
                run("UPDATE tests SET status='done', note='', band=?, result=? WHERE id=?", r["band"], json.dumps(r), rid)
            else:
                g, cfg = rows[0], settings()
                inp = json.loads(g["input"])
                if g["kind"] == "speaking":
                    r = mark_speaking(inp.get("prompt", ""), inp["audio"], cfg, say, rid)
                    inp["response"] = r["speech"]["transcript"]
                else:
                    r = mark_text(g["kind"], inp.get("prompt", ""), inp["response"], None, cfg, say, rid)
                run("UPDATE golden SET status='done', note='', raw=?, signature=?, input=? WHERE id=?",
                    json.dumps(r["raw"]), signature(cfg, g["kind"]), json.dumps(inp), rid)
        except Exception as e:                      # one bad file must not stop the queue
            traceback.print_exc()
            run(f"UPDATE {table} SET status='error', note=? WHERE id=?", str(e)[:400] or type(e).__name__, rid)


def enqueue(table, rid):
    run(f"UPDATE {table} SET status='waiting', note='' WHERE id=?", rid)
    JOBS.put((table, rid))


def add_test(d):
    skill = d.get("skill")
    if skill not in SKILLS:
        raise ValueError("Choose a skill.")
    inp = d.get("input") or {}
    if skill in ("listening", "reading") and not (inp.get("key") or "").strip():
        raise ValueError("Add the answer key.")
    if skill == "writing" and not any(((inp.get(k) or {}).get("response") or "").strip() for k in ("task1", "task2")):
        raise ValueError("Add your Task 1 or Task 2 text.")
    recordings = inp.get("parts") or [inp]
    if skill == "speaking" and inp.get("parts") and any(r.get("part") not in (1, 2, 3) for r in recordings):
        raise ValueError("Each recording needs a part: 1, 2 or 3.")
    if skill == "speaking" and not all(r.get("audio") and file_path(r["audio"]).exists() for r in recordings):
        raise ValueError("Add a recording.")
    day = d.get("day") or date.today().isoformat()
    date.fromisoformat(day)
    rid = run("INSERT INTO tests(day,skill,title,status,note,input) VALUES(?,?,?,'waiting','',?)",
              day, skill, (d.get("title") or skill.title() + " practice").strip()[:120], json.dumps(inp))
    enqueue("tests", rid)
    return rid


# ---------- CSV import ----------
def import_csv(text):
    """Rows with a band become examiner-scored samples. Rows without one become practice tests."""
    rows = list(csv.DictReader(io.StringIO(text.lstrip("\ufeff"))))
    if not rows or "kind" not in rows[0]:
        raise ValueError("The CSV needs a 'kind' column. See examples/import_example.csv.")
    added, problems = {"tests": 0, "golden": 0}, []
    for n, row in enumerate(rows, 2):
        row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if isinstance(v, (str, type(None)))}
        try:
            kind, title = row["kind"].lower(), row.get("title", "")
            prompt, response = row.get("prompt", ""), row.get("response", "")
            audio = None
            if kind == "speaking":
                src = Path(row.get("audio", "")).expanduser()
                src = src if src.is_absolute() else DATA / src
                if not src.is_file():
                    raise ValueError(f"recording not found: {src}")
                audio = uuid.uuid4().hex + ".wav"
                speech.to_wav16(src, FILES / audio)
            elif kind in ("task1", "task2") and not response:
                raise ValueError("response is empty")
            elif kind not in ("task1", "task2", "listening", "reading"):
                raise ValueError(f"unknown kind '{kind}'")
            human = {c: float(row[c.lower()]) for c in ["band"] + S.CRITERIA.get(kind, []) if row.get(c.lower())}
            if any(not 0 <= v <= 9 for v in human.values()):
                raise ValueError("bands must be 0 to 9")
            crit = [c for c in human if c != "band"]
            if human and kind in S.CRITERIA:
                if "band" not in human and len(crit) < 4:
                    raise ValueError("give the total band, or all four criteria")
                inp = {"prompt": prompt, "response": response, "audio": audio}
                gid = run("INSERT INTO golden(kind,title,input,human,status,note) VALUES(?,?,?,?,'waiting','')",
                          kind, title or f"{kind} sample", json.dumps(inp), json.dumps(human))
                enqueue("golden", gid)
                added["golden"] += 1
                continue
            if kind in ("task1", "task2"):
                skill, inp = "writing", {kind: {"prompt": prompt, "response": response}}
            elif kind == "speaking":
                skill, inp = kind, {"prompt": prompt, "audio": audio}
            else:
                skill, inp = kind, {"answers": row.get("answers", "").replace(";", "\n"),
                                    "key": row.get("key", "").replace(";", "\n")}
            add_test({"skill": skill, "title": title, "day": row.get("date"), "input": inp})
            added["tests"] += 1
        except (ValueError, KeyError, RuntimeError) as e:
            problems.append(f"Row {n}: {e}")
    return {**added, "problems": problems}


# ---------- API ----------
def health():
    cfg = settings()
    if cfg["provider"] != "onnx":
        has = bool(os.environ.get("JUDGE_API_KEY") or os.environ.get("OPENCODE_API_KEY") or os.environ.get("OPENAI_API_KEY"))
        return "" if has else "No API key found. Add OPENAI_API_KEY (or JUDGE_API_KEY) to the .env file and restart."
    try:
        with urllib.request.urlopen(cfg["base_url"].rstrip("/") + "/models", timeout=2) as r:
            names = {m["id"] for m in json.load(r)["data"]}
    except (OSError, ValueError, KeyError, TypeError):
        return "ONNX service is not running. Prepare the model and run: bash start.sh onnx"
    return "" if cfg["model"] in names else "The ONNX service does not provide the configured scoring model."


def state():
    tests = run("SELECT id,day,skill,title,status,note,band FROM tests ORDER BY day DESC, id DESC")
    latest = {s: next((t["band"] for t in tests if t["skill"] == s and t["status"] == "done"), None) for s in SKILLS}
    have = [b for b in latest.values() if b is not None]
    return {"tests": tests, "latest": latest, "overall": S.overall_band(have), "settings": settings()}


def accuracy():
    cfg = settings()
    rows = run("SELECT id,kind,title,status,note,human,signature FROM golden ORDER BY id DESC")
    for r in rows:
        r["human"] = json.loads(r["human"])
        r["stale"] = r["status"] == "done" and r.pop("signature") != signature(cfg, r["kind"])
    return {"samples": rows, "min": S.MIN_SAMPLES,
            "report": {k: S.accuracy_report(golden(k, cfg), k) for k in S.CRITERIA}}


def save_settings(d):
    clean = {k: str(d[k]).strip() for k in DEFAULTS if d.get(k)}
    if (clean.get("provider", "onnx") not in ("onnx", "openai")
            or clean.get("module", "academic") not in ("academic", "general")
            or clean.get("speaking_engine", "gop_llm") not in ("gop_llm", "local_onnx")):
        raise ValueError("Unknown option.")
    if "base_url" in clean and not re.match(r"https?://", clean["base_url"]):
        raise ValueError("The address must start with http:// or https://")
    if "target" in clean and not 1 <= float(clean["target"]) <= 9:
        raise ValueError("Target must be 1 to 9.")
    for k, v in clean.items():
        run("INSERT OR REPLACE INTO settings VALUES(?,?)", k, v)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, kind="application/json", code=200):
        body = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def allowed(self):
        """Only this Mac's own page may talk to the app."""
        hosts = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (not origin or origin.split("//")[-1] in hosts)

    def handle_all(self):
        if not self.allowed():
            return self.send({"error": "Not allowed"}, code=403)
        size = int(self.headers.get("Content-Length") or 0)
        if size > 200_000_000:
            self.close_connection = True
            return self.send({"error": "File is too large."}, code=413)
        body = self.rfile.read(size)
        try:
            self.route(self.command, self.path.split("?")[0], body)
        except (ValueError, KeyError, RuntimeError) as e:
            self.send({"error": str(e)}, code=400)
        except Exception as e:
            traceback.print_exc()
            self.send({"error": str(e)}, code=500)

    do_GET = do_POST = do_DELETE = handle_all

    def route(self, method, path, body):
        data = lambda: json.loads(body or b"{}")
        one = re.fullmatch(r"/api/(tests|golden)/(\d+)(/retry)?", path)
        if (method, path) == ("GET", "/"):
            return self.send((ROOT / "app/index.html").read_bytes(), "text/html; charset=utf-8")
        if (method, path) == ("GET", "/api/state"):
            return self.send(state())
        if (method, path) == ("GET", "/api/health"):
            return self.send({"message": health()})
        if (method, path) == ("GET", "/api/accuracy"):
            return self.send(accuracy())
        if method == "GET" and path.startswith("/files/"):
            f = file_path(path[7:])
            if not f.exists():
                return self.send({"error": "Not found"}, code=404)
            return self.send(f.read_bytes(), "audio/wav" if f.suffix == ".wav" else "image/jpeg")
        if (method, path) == ("POST", "/api/files"):
            ext = "wav" if body[:4] == b"RIFF" else "jpg" if body[:2] == b"\xff\xd8" else None
            if not ext:
                raise ValueError("Unsupported file.")
            name = f"{uuid.uuid4().hex}.{ext}"
            (FILES / name).write_bytes(body)
            return self.send({"name": name})
        if (method, path) == ("POST", "/api/tests"):
            return self.send({"id": add_test(data())})
        if (method, path) == ("POST", "/api/import"):
            return self.send(import_csv(body.decode("utf-8-sig")))
        if (method, path) == ("POST", "/api/settings"):
            save_settings(data())
            return self.send({"ok": True})
        if (method, path) == ("POST", "/api/accuracy/run"):
            for r in run("SELECT id FROM golden WHERE status NOT IN ('waiting','running')"):
                enqueue("golden", r["id"])
            return self.send({"ok": True})
        if one:
            table, rid = one[1], int(one[2])
            rows = run(f"SELECT * FROM {table} WHERE id=?", rid)
            if not rows:
                return self.send({"error": "Not found"}, code=404)
            if method == "POST" and one[3]:
                if rows[0]["status"] in ("done", "error"):
                    enqueue(table, rid)
                return self.send({"ok": True})
            if method == "DELETE" and not one[3]:
                for name in set(re.findall(r"[0-9a-f]{32}\.(?:wav|jpg)", rows[0]["input"])):
                    (FILES / name).unlink(missing_ok=True)
                run(f"DELETE FROM {table} WHERE id=?", rid)
                return self.send({"ok": True})
            if method == "GET" and table == "tests":
                r = rows[0]
                r["input"], r["result"] = json.loads(r["input"]), json.loads(r["result"] or "null")
                return self.send(r)
        self.send({"error": "Not found"}, code=404)


def main():
    for table in ("tests", "golden"):               # resume work after a restart
        for r in run(f"SELECT id FROM {table} WHERE status IN ('waiting','running') ORDER BY id"):
            JOBS.put((table, r["id"]))
    threading.Thread(target=worker, daemon=True).start()
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"IELTS Coach is ready: http://127.0.0.1:{PORT}   (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
