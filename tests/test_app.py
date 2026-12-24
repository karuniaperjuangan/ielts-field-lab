import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

os.environ["IELTS_DATA"] = tempfile.mkdtemp()
os.environ["PORT"] = "8399"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import numpy as np

import judge as J
import scoring as S
import server
import speech as P


class Tables(unittest.TestCase):
    def test_rounding(self):
        for bands, want in (([6.5, 6.5, 5, 7], 6.5), ([4, 3.5, 4, 4], 4), ([6.5, 6.5, 5.5, 6], 6)):
            self.assertEqual(S.overall_band(bands), want)       # official examples
        self.assertIsNone(S.overall_band([6, 6]))
        self.assertEqual(S.writing_band(6, 7), 6.5)

    def test_tables(self):
        for raw, want in ((40, 9), (39, 9), (38, 8.5), (35, 8), (30, 7), (29, 6.5), (23, 6), (16, 5), (11, 4)):
            self.assertEqual(S.raw_to_band(raw, "listening"), (want, False))
        for raw, want in ((40, 9), (39, 8.5), (34, 7), (30, 6), (23, 5), (15, 4)):
            self.assertEqual(S.raw_to_band(raw, "reading", "general"), (want, False))
        bands = [S.raw_to_band(r, "listening")[0] for r in range(41)]
        self.assertEqual(bands, sorted(bands))


class Marking(unittest.TestCase):
    def test_variants(self):
        key = "1. (the) car park / parking lot\n2. TRUE\n3. {A, C}\n4. {A, C}\n5. 1,000\n6. environment\n7. books\n8. NOT GIVEN"
        r = S.mark_objective("1. Car Park\n2. t\n3. C\n4. C\n5. 1000\n6. enviroment\n7. book\n8. ng", key, "listening")
        self.assertEqual([i["ok"] for i in r["items"]], [True, True, True, False, True, False, False, True])
        self.assertIn("Spelling", r["items"][5]["why"])
        self.assertIn("plural", r["items"][6]["why"])

    def test_plain_lines_and_blanks(self):
        r = S.mark_objective("12 apples\n\n10.30", "12 apples\ncat\n10.30", "reading")
        self.assertEqual([i["ok"] for i in r["items"]], [True, False, True])


class Calibration(unittest.TestCase):
    def sample(self, raw, human):
        return {"title": "x", "raw": dict.fromkeys(S.CRITERIA["task2"], raw), "human": {"band": human}}

    def test_bias_is_corrected(self):
        data = [self.sample(b - 1, b) for b in (5, 5.5, 6, 6.5, 7, 7.5, 8, 5, 6, 7) * 2]
        rep = S.accuracy_report(data, "task2")
        self.assertLessEqual(rep["mae"], 0.1)
        self.assertEqual(S.corrections(data[:4], "task2")["CC"], 0)
        self.assertEqual(S.accuracy_report(data[:4], "task2")["mae"], 1.0)


# ---- synthetic audio evidence: a fake sound model that "hears" a given sequence ----
VOCAB = {p: i for i, p in enumerate("<pad> <s> </s> <unk> θ s ɪ ŋ k ð ə ɹ iː t w ɛ ɚ z v b aɪ".split())}


def hears(phones, gap=5):
    rows = []
    for p in phones:
        for q in ["<pad>"] * gap + [p, p]:
            row = np.full(len(VOCAB), 0.002)
            row[VOCAB[q]] = 1
            rows.append(row / row.sum())
    return np.log(np.array(rows + rows[:3]))


class Pronunciation(unittest.TestCase):
    def test_correct_and_substituted(self):
        want = [["θ", "ɪ", "ŋ", "k"], ["θ", "ɹ", "iː"]]
        good = P.score_words(hears("θ ɪ ŋ k θ ɹ iː".split()), 0, VOCAB, want)
        self.assertTrue(all(p["q"] > 0.9 for w in good for p in w["phones"]))
        bad = P.score_words(hears("s ɪ ŋ k t ɹ iː".split()), 0, VOCAB, want)
        self.assertEqual([(p["p"], p["heard"]) for w in bad for p in w["phones"] if p["q"] < 0.5], [("θ", "s"), ("θ", "t")])
        self.assertTrue(all(p["q"] > 0.9 for w in bad for p in w["phones"] if p["p"] != "θ"))

    def test_long_chunk(self):
        r = P.score_words(hears(["s", "ɪ"] * 100), 0, VOCAB, [["s", "ɪ"]] * 100)
        self.assertTrue(all(p["q"] > 0.9 for w in r for p in w["phones"]))

    def test_dropped_sound(self):
        r = P.score_words(hears("θ ɪ ŋ".split()), 0, VOCAB, [["θ", "ɪ", "ŋ", "k"]])
        self.assertLess(r[0]["phones"][-1]["q"], 0.5)
        self.assertGreater(min(p["q"] for p in r[0]["phones"][:-1]), 0.9)

    def test_repeated_sound_and_short_audio(self):
        r = P.score_words(hears("s s".split()), 0, VOCAB, [["s"], ["s"]])
        self.assertTrue(all(w["phones"][0]["q"] > 0.9 for w in r))
        self.assertEqual(P.score_words(hears(["s"])[:2], 0, VOCAB, [["s", "ɪ", "ŋ"]]), [None])

    def test_real_dictionary(self):
        us, uk = P.phonemes(["water"], "en-us")[0], P.phonemes(["water"], "en-gb")[0]
        self.assertNotEqual(us, uk)
        self.assertEqual(us[0], "w")


class FakePhones:
    vocab, blank = VOCAB, 0

    def __call__(self, audio):
        lp = hears("aɪ θ ɪ ŋ k ð ə w ɛ z ɚ".split(), 12)       # "wezer" instead of "weather"
        return lp[:len(audio) // 320]


BAND = {"value": 6, "requests": []}


class FakeONNX(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def out(self, d):
        b = json.dumps(d).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        BAND["headers"] = dict(self.headers)
        self.out({"object": "list", "data": [{"id": "local-onnx", "object": "model"}]})

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        BAND["requests"].append(d)
        BAND["headers"] = dict(self.headers)
        user = d["messages"][1]["content"]
        user = user if isinstance(user, str) else user[0]["text"]          # image requests send parts
        names = user.rsplit("Mark: ", 1)[1].rstrip(".").split(", ")
        ev = [{"quote": "people thinks", "problem": "Subject and verb do not agree.", "fix": "people think"},
              {"quote": "this was never written", "problem": "x", "fix": "y"}]
        r = {c: {"evidence": ev, "reason": "Clear but limited range.", "band": BAND["value"]} for c in names}
        content = BAND.get("reply") or json.dumps({**r, "strengths": ["Clear opinion"], "next_steps": ["Vary sentences"]})
        self.out({"choices": [{"message": {"role": "assistant", "content": content}}]})


def tone(path, seconds=6):
    t = np.arange(int(seconds * 16000)) / 16000
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
        w.writeframes((np.sin(2 * np.pi * (150 + 40 * np.sin(t)) * t) * 9000).astype("<i2").tobytes())


def call(path, data=None, method=None, headers=None):
    body = data if isinstance(data, (bytes, type(None))) else json.dumps(data).encode()
    req = urllib.request.Request("http://127.0.0.1:8399" + path, body, headers or {}, method=method)
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def fake_speech():
    P.transcribe = lambda audio, model: [{"text": "I think the weather", "start": 0, "end": len(audio) / 16000}]
    P.PhoneModel = FakePhones


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        llm = HTTPServer(("127.0.0.1", 0), FakeONNX)
        threading.Thread(target=llm.serve_forever, daemon=True).start()
        fake_speech()
        threading.Thread(target=server.main, daemon=True).start()
        time.sleep(0.5)
        call("/api/settings", {"base_url": f"http://127.0.0.1:{llm.server_port}/v1"})

    def finish(self, rid):
        for _ in range(200):
            t = call(f"/api/tests/{rid}")
            if t["status"] in ("done", "error"):
                return t
            time.sleep(0.05)
        self.fail("timed out")

    def test_writing(self):
        essay = "Some people thinks cars are bad. " * 10
        t = self.finish(call("/api/tests", {"skill": "writing", "input": {"task2": {"prompt": "Cars?", "response": essay}}})["id"])
        self.assertEqual((t["status"], t["band"]), ("done", 6.0))
        ev = t["result"]["tasks"]["task2"]["feedback"]["TR"]["evidence"]
        self.assertEqual([e["quote"] for e in ev], ["people thinks"])     # invented quote removed

    def test_speaking(self):
        f = Path(tempfile.mkdtemp()) / "a.wav"
        tone(f)
        name = call("/api/files", f.read_bytes())["name"]
        t = self.finish(call("/api/tests", {"skill": "speaking", "input": {"audio": name}})["id"])
        self.assertEqual(t["status"], "done", t["note"])
        words = t["result"]["speech"]["words"]
        self.assertEqual([p["heard"] for p in words[3]["phones"] if p["q"] < 0.5], ["z"])
        self.assertGreater(words[1]["score"], 0.9)

    def test_speaking_parts(self):
        f = Path(tempfile.mkdtemp()) / "a.wav"
        tone(f)
        name = call("/api/files", f.read_bytes())["name"]
        parts = [{"part": n, "question": f"Q{n}", "audio": name} for n in (1, 1, 3)]
        t = self.finish(call("/api/tests", {"skill": "speaking", "input": {"parts": parts}})["id"])
        self.assertEqual(t["status"], "done", t["note"])
        r = t["result"]
        self.assertEqual([(p["part"], len(p["recordings"])) for p in r["parts"]], [(1, 2), (3, 1)])
        self.assertEqual((r["missing"], r["criteria"]["FC"], r["speech"]["seconds"]), ([2], 6.0, 18))
        for x in (r, *r["parts"]):
            self.assertEqual(set(x["criteria"]), {"FC", "LR", "GRA", "P"})
            self.assertTrue(x["feedback"]["P"]["reason"])
        with self.assertRaises(urllib.error.HTTPError):
            call("/api/tests", {"skill": "speaking", "input": {"parts": [{"part": 4, "audio": name}]}})

    def test_import_and_calibration(self):
        rows = ["kind,title,response,band"] + [f'task1,s{i},"{"The chart shows people thinks " * 8} {i}",7' for i in range(6)]
        r = call("/api/import", ("\n".join(rows + ["speaking,bad,,6"])).encode())
        self.assertEqual((r["golden"], len(r["problems"])), (6, 1))
        for _ in range(200):
            a = call("/api/accuracy")
            if all(s["status"] == "done" for s in a["samples"]):
                break
            time.sleep(0.05)
        self.assertEqual(a["report"]["task1"]["n"], 6)
        self.assertEqual(a["report"]["task1"]["mae"], 0.5)
        for q in BAND["requests"]:                                  # a sample never sees its own answer
            text = q["messages"][1]["content"]
            if "<reference_1>" in text and "The chart shows" in text:
                cand = text.split("<candidate>")[1].split("</candidate>")[0].strip()
                self.assertNotIn(cand, text.split("<candidate>")[0])

    def test_other_sites_are_blocked(self):
        for h in ({"Origin": "https://evil.example"}, {"Host": "evil.example"}):
            with self.assertRaises(urllib.error.HTTPError) as e:
                call("/api/state", headers=h)
            self.assertEqual(e.exception.code, 403)

    def test_example_csv(self):
        text = (Path(__file__).parent.parent / "examples/import_example.csv").read_bytes()
        r = call("/api/import", text)
        self.assertEqual((r["tests"], r["golden"], r["problems"]), (1, 1, []))


class Providers(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.llm = HTTPServer(("127.0.0.1", 0), FakeONNX)
        threading.Thread(target=cls.llm.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.llm.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.llm.shutdown()
        cls.llm.server_close()

    def setUp(self):
        self.saved = server.run("SELECT * FROM settings")
        server.run("DELETE FROM settings")

    def tearDown(self):
        BAND.pop("reply", None)
        server.run("DELETE FROM settings")
        for r in self.saved:
            server.run("INSERT INTO settings VALUES(?,?)", r["k"], r["v"])

    def cfg(self, provider="onnx"):
        return {**server.DEFAULTS, "provider": provider, "base_url": self.url}

    def test_ollama_settings_move_to_onnx(self):
        for k, v in (("provider", "ollama"), ("base_url", "http://127.0.0.1:11434"),
                     ("model", "gemma4:12b"), ("target", "8")):
            server.run("INSERT INTO settings VALUES(?,?)", k, v)
        s = server.settings()
        self.assertEqual((s["provider"], s["base_url"], s["model"], s["target"]),
                         ("onnx", "http://127.0.0.1:8322/v1", "local-onnx", "8"))
        with self.assertRaises(ValueError):
            server.save_settings({"provider": "ollama"})

    def test_health(self):
        server.save_settings({"base_url": self.url})
        self.assertEqual(server.health(), "")
        server.save_settings({"model": "missing"})
        self.assertIn("does not provide", server.health())
        server.save_settings({"base_url": "http://127.0.0.1:1/v1"})
        self.assertIn("not running", server.health())

    def test_only_online_requests_are_authorised(self):
        user = "Mark: TR."
        J.call_model(self.cfg(), "s", user)
        self.assertNotIn("authorization", {k.lower() for k in BAND["headers"]})
        self.assertEqual(BAND["requests"][-1]["max_tokens"], 128)
        image = Path(tempfile.mkdtemp()) / "a.jpg"
        image.write_bytes(b"\xff\xd8x")
        J.call_model(self.cfg("openai"), "s", user, image)
        self.assertTrue({k.lower() for k in BAND["headers"]} >= {"authorization", "x-opencode-session"})
        content = BAND["requests"][-1]["messages"][1]["content"]
        self.assertEqual(content[1]["image_url"]["url"], "data:image/jpeg;base64,/9h4")
        sent = len(BAND["requests"])
        with self.assertRaisesRegex(RuntimeError, "text only"):
            J.call_model(self.cfg(), "s", user, image)
        self.assertEqual(len(BAND["requests"]), sent)

    def test_unusable_reply_gives_no_band(self):
        BAND["reply"] = "stairs stairs stairs"
        with self.assertRaisesRegex(RuntimeError, "usable marks"):
            J.judge(self.cfg(), "task2", "Cars?", "Cars are bad for the city. " * 10)


if __name__ == "__main__":
    unittest.main()
