"""Local ONNX Runtime text generation with an OpenAI-compatible API.

  python app/onnx_service.py prepare   download the tiny test model and export it to ONNX
  python app/onnx_service.py           serve it on http://127.0.0.1:8322/v1
"""
import argparse
import json
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

SOURCE = "sshleifer/tiny-gpt2"      # connectivity placeholder, useless for grading
# Hugging Face's safetensors conversion (PR 2). The original .bin is a legacy pickle that torch refuses to load.
REVISION = "d1856183d08a67c27a8e4ca1492d1d32b96c7c1a"
MODEL_ID = "local-onnx"             # whatever is loaded from --model-dir
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "judge-onnx"
PORT = 8322
MAX_BODY = 1_000_000


class PromptTooLong(ValueError):
    pass


def prepare(model_dir):
    from optimum.onnxruntime import ORTModelForCausalLM
    from transformers import AutoTokenizer
    try:
        model = ORTModelForCausalLM.from_pretrained(SOURCE, revision=REVISION, export=True,
                                                    provider="CPUExecutionProvider")
        tokenizer = AutoTokenizer.from_pretrained(SOURCE, revision=REVISION)
    except Exception as e:
        sys.exit(f"Could not download and export {SOURCE}: {e}")
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"ONNX model saved to {model_dir}")


def load(model_dir):
    help_text = "Prepare the model first: bash start.sh prepare-onnx"
    if not (Path(model_dir) / "config.json").is_file() or not any(Path(model_dir).glob("*.onnx")):
        sys.exit(f"No ONNX model in {model_dir}. {help_text}")
    try:
        import onnxruntime as ort
        from optimum.onnxruntime import ORTModelForCausalLM
        from transformers import AutoTokenizer
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 4          # the M1's performance cores; 8 was no faster
        options.inter_op_num_threads = 1
        model = ORTModelForCausalLM.from_pretrained(model_dir, local_files_only=True,
                                                    provider="CPUExecutionProvider",
                                                    session_options=options)
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    except Exception as e:
        sys.exit(f"Could not load the ONNX model in {model_dir}: {e}\n{help_text}")
    return generator(model, tokenizer)


def generator(model, tokenizer):
    """Returns generate(messages, max_tokens) -> new text."""
    config = model.config
    capacity = getattr(config, "max_position_embeddings", None) or config.n_positions

    def generate(messages, max_tokens):
        if tokenizer.chat_template:
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        else:
            text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        inputs = tokenizer(text, return_tensors="pt", truncation=False,
                           add_special_tokens=not tokenizer.chat_template)
        n = inputs["input_ids"].shape[1]
        if n + max_tokens > capacity:
            raise PromptTooLong(f"The text is too long for this model: {n} prompt tokens plus "
                                f"{max_tokens} new tokens exceeds its limit of {capacity}.")
        pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        out = model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens, pad_token_id=pad)
        return tokenizer.decode(out[0][n:], skip_special_tokens=True)
    return generate


def parse_request(body):
    """Returns (status, error) or (200, (messages, max_tokens))."""
    try:
        d = json.loads(body)
    except ValueError:
        return 400, "The request is not valid JSON."
    if not isinstance(d, dict):
        return 400, "The request must be a JSON object."
    if d.get("model") != MODEL_ID:
        return 404, f"Unknown model. This service provides '{MODEL_ID}'."
    if d.get("stream") not in (None, False):
        return 400, "Streaming is not supported."
    messages = d.get("messages")
    if not (isinstance(messages, list) and messages and all(
            isinstance(m, dict) and m.get("role") in ("system", "user", "assistant")
            and isinstance(m.get("content"), str) for m in messages)):
        return 400, "messages must be a nonempty list of system/user/assistant messages with text content only."
    max_tokens = d.get("max_tokens", 128)
    if type(max_tokens) is not int or not 1 <= max_tokens <= 256:
        return 400, "max_tokens must be a whole number from 1 to 256."
    return 200, (messages, max_tokens)


class Handler(BaseHTTPRequestHandler):
    timeout = 30                    # a stalled client must not block the single thread

    def log_message(self, *a):
        pass

    def send(self, data, code=200):
        body = json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def fail(self, code, message):
        self.send({"error": {"message": message}}, code)

    def allowed(self):
        """Same local-host policy as the app."""
        port = self.server.server_port
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        return self.headers.get("Host") in hosts and (not origin or origin.split("//")[-1] in hosts)

    def do_GET(self):
        if not self.allowed():
            return self.fail(403, "Not allowed")
        if self.path != "/v1/models":
            return self.fail(404, "Not found")
        self.send({"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})

    def do_POST(self):
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            size = -1
        if size < 0:
            return self.fail(400, "Bad Content-Length.")
        if size > MAX_BODY:
            left = min(size, 10 * MAX_BODY)       # drain so the client can read the reply
            while left and (chunk := self.rfile.read(min(left, 65536))):
                left -= len(chunk)
            return self.fail(413, "The request is too large.")
        body = self.rfile.read(size)
        if not self.allowed():
            return self.fail(403, "Not allowed")
        if self.path != "/v1/chat/completions":
            return self.fail(404, "Not found")
        status, parsed = parse_request(body)
        if status != 200:
            return self.fail(status, parsed)
        try:
            text = self.server.generate(*parsed)
        except PromptTooLong as e:
            return self.fail(400, str(e))
        except Exception as e:
            traceback.print_exc()
            return self.fail(500, f"The ONNX model failed: {e}")
        self.send({"model": MODEL_ID, "choices": [{
            "index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]})


def make_server(generate, port):
    server = HTTPServer(("127.0.0.1", port), Handler)
    server.generate = generate
    return server


def main():
    ap = argparse.ArgumentParser(description="Local ONNX Runtime text service.")
    ap.add_argument("action", nargs="?", choices=("serve", "prepare"), default="serve")
    ap.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    if args.action == "prepare":
        return prepare(args.model_dir)
    server = make_server(load(args.model_dir), args.port)
    print(f"ONNX service is ready: http://127.0.0.1:{args.port}/v1   (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
