"""HTTP contract of the ONNX service, with a fake generator. No model is loaded."""
import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import onnx_service as O

HELLO = [{"role": "user", "content": "Hello"}]


def fake_generate(messages, max_tokens):
    if messages[-1]["content"] == "long":
        raise O.PromptTooLong("too long")
    if messages[-1]["content"] == "crash":
        raise RuntimeError("boom")
    return f"reply to {messages[-1]['content']} ({max_tokens})"


class Service(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = O.make_server(fake_generate, 0)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/v1"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def request(self, body=None, path="/chat/completions", headers=None):
        if isinstance(body, dict):
            body = json.dumps(body).encode()
        try:
            with urllib.request.urlopen(urllib.request.Request(self.url + path, body, headers or {})) as r:
                return r.status, json.load(r)
        except urllib.error.HTTPError as e:
            return e.code, json.load(e)

    def post(self, **over):
        return self.request({"model": "local-onnx", "messages": HELLO, **over})

    def test_models_and_generation(self):
        self.assertEqual(self.request(path="/models")[1]["data"][0]["id"], "local-onnx")
        status, d = self.post()
        self.assertEqual((status, d["choices"][0]["message"]["content"]), (200, "reply to Hello (128)"))
        self.assertEqual(self.post(max_tokens=256, stream=False)[0], 200)

    def test_rejected_requests(self):
        image = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:,"}}]}]
        for over, want in (({"model": "other"}, 404), ({"messages": image}, 400), ({"messages": []}, 400),
                           ({"messages": [{"role": "tool", "content": "x"}]}, 400), ({"stream": True}, 400),
                           ({"max_tokens": 0}, 400), ({"max_tokens": 257}, 400), ({"max_tokens": True}, 400),
                           ({"messages": [{"role": "user", "content": "long"}]}, 400),
                           ({"messages": [{"role": "user", "content": "crash"}]}, 500)):
            with self.subTest(over=over):
                self.assertEqual(self.post(**over)[0], want)
        for body in (b"{bad", b"", b"[1]"):
            self.assertEqual(self.request(body)[0], 400, body)
        self.assertEqual(self.request(b"x" * (O.MAX_BODY + 1))[0], 413)

    def test_other_sites_are_blocked(self):
        for h in ({"Origin": "https://evil.example"}, {"Host": "evil.example"}):
            self.assertEqual(self.request(path="/models", headers=h)[0], 403)
            self.assertEqual(self.request({"model": "local-onnx", "messages": HELLO}, headers=h)[0], 403)


class Capacity(unittest.TestCase):
    def test_prompt_plus_output_must_fit(self):
        class Tokenizer:
            chat_template = None
            pad_token_id, eos_token_id = None, 0

            def __call__(self, text, **kw):
                return {"input_ids": SimpleNamespace(shape=(1, 1000))}

        model = SimpleNamespace(config=SimpleNamespace(n_positions=1024))      # generate must not be reached
        with self.assertRaises(O.PromptTooLong):
            O.generator(model, Tokenizer())(HELLO, 25)


if __name__ == "__main__":
    unittest.main()
