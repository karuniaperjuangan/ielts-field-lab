"""Local speech analysis: transcript, per-sound pronunciation, fluency, intonation.

1. Qwen3-ASR (MLX) writes the transcript.
2. eSpeak gives the expected sounds for every word, in US and UK English.
3. XLS-R (int4, ONNX Runtime) gives, for each 20 ms, the probability of every speech sound.
4. The expected sounds are aligned to the audio. Each sound is scored by how much of the
   evidence supports it (goodness of pronunciation, GOP).
"""
import gc
import re
import shutil
import subprocess
import unicodedata
import wave
from pathlib import Path

import numpy as np

PHONE_MODEL = "kaylazima/xlsr-english-01-c22-wide-kd-gptq-int4-onnx"    # AGPL-3.0
PHONE_REVISION = "e9a830b1f8ec86044ea5cb8e6d82c78c71569314"
PHONE_FILE = "xlsr_english_01_track_b_int4.onnx"
SR = 16000
FRAME = 0.02

# Sounds treated as the same, so a normal US, UK or international accent is not punished.
SAME = [
    "i iː ɪ ᵻ", "ɪ ᵻ ə ɐ", "ə ɐ ʌ", "ɑː ɑ ɒ ɔ ɔː", "ɔː oː ɔ", "ɚ ɜː ə ɝ", "ɛ e", "eɪ eː e", "oʊ əʊ oː o",
    "u uː ʊ", "a æ", "aɪ aɪə aɪɚ", "iə ɪə ɪɹ", "ɛɹ eə ɛə", "ʊɹ ʊə ɔːɹ", "ɔːɹ oːɹ ɔː", "ɑːɹ ɑː",
    "t ɾ", "d ɾ", "l əl ɫ", "n n̩ ən", "ɡ g", "ɹ r ɻ", "h ɦ", "tʃ tɕ", "dʒ dʑ", "ʔ t", "ʃ ɕ",
]
SAME = [set(g.split()) for g in SAME]
# Units a model may lack as one label. They are then scored as their parts.
PARTS = {"ɑːɹ": "ɑː ɹ", "ɔːɹ": "ɔː ɹ", "ɛɹ": "ɛ ɹ", "ɪɹ": "ɪ ɹ", "ʊɹ": "ʊ ɹ", "iə": "i ə", "eə": "e ə", "ʊə": "ʊ ə"}
VOWELISH = set("aeiouæɑɒɔəɚɛɜɝɪʊʌɐᵻ")
# Weak forms are normal English, so vowels in these words are not scored.
WEAK = set("a an the to of and or for from at as but than that was were are is am be been have has had do does can "
           "could would should will shall must some them us you your he him his her she we me my it its if so by in on".split())


def to_wav16(src, dst):
    """Convert any recording. macOS has afconvert built in; ffmpeg is the fallback."""
    if shutil.which("afconvert"):
        cmd = ["afconvert", "-f", "WAVE", "-d", f"LEI16@{SR}", "-c", "1", str(src), str(dst)]
    elif shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ar", str(SR), "-ac", "1", str(dst)]
    else:
        raise RuntimeError("No audio converter found.")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"Cannot read {Path(src).name}: {r.stderr.strip()[:200]}")


def read_wav(path):
    with wave.open(str(path)) as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (SR, 1, 2):
            raise ValueError("Expected a 16 kHz mono recording.")
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def transcribe(audio, model):
    from mlx_qwen3_asr import transcribe as run
    r = run(audio, model=model, language="English", return_chunks=True)
    return [{"text": c["text"], "start": c["start"], "end": c["end"]} for c in r.chunks or [] if c["text"].strip()]


# ---------- expected sounds ----------
def phonemes(tokens, lang):
    import espeakng_loader
    from phonemizer import phonemize
    from phonemizer.backend.espeak.wrapper import EspeakWrapper
    from phonemizer.separator import Separator
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    out = phonemize(tokens, language=lang, backend="espeak", strip=True, language_switch="remove-flags",
                    separator=Separator(phone=" ", word=" | ", syllable=""))
    return [[p for p in o.split() if p != "|"] for o in out]


def plain(phone):
    """Without aspiration, nasal and devoicing marks, which are normal English variants."""
    return re.sub("[ʰ\u0303\u0325]", "", unicodedata.normalize("NFD", phone))


def equivalents(phone, vocab):
    base = plain(phone)
    group = {base}.union(*[g for g in SAME if base in g])
    return sorted(i for p, i in vocab.items() if plain(p) in group)


# ---------- alignment and scoring ----------
def align(target_lp, blank_lp, same_as_prev):
    """CTC Viterbi. target_lp: frames x sounds. Returns the frame list of each sound."""
    T, N = target_lp.shape
    if N == 0 or T < N + int(sum(same_as_prev)):
        return None
    S = 2 * N + 1
    emit = np.empty((T, S))
    emit[:, 0::2], emit[:, 1::2] = blank_lp[:, None], target_lp
    can_skip = np.zeros(S, bool)
    can_skip[3::2] = ~np.asarray(same_as_prev[1:], bool)
    score = np.full(S, -np.inf)
    score[:2] = emit[0, :2]
    back = np.zeros((T, S), np.int8)
    for t in range(1, T):
        one = np.concatenate([[-np.inf], score[:-1]])
        two = np.where(can_skip, np.concatenate([[-np.inf] * 2, score[:-2]]), -np.inf)
        cand = np.stack([score, one, two])
        back[t] = cand.argmax(0)
        score = cand.max(0) + emit[t]
    s = S - 1 if score[-1] >= score[-2] else S - 2
    if not np.isfinite(score[s]):
        return None
    frames = [[] for _ in range(N)]
    for t in range(T - 1, -1, -1):
        if s % 2:
            frames[s // 2].append(t)
        s -= int(back[t, s])          # int8 would overflow past 63 sounds
    return [f[::-1] for f in frames]


def score_words(logp, blank, vocab, word_phones):
    """word_phones: list of sound lists. Returns one dict (or None) per word."""
    names = {i: p for p, i in vocab.items()}
    prob = np.exp(logp)
    flat = [(w, p, equivalents(p, vocab)) for w, ps in enumerate(word_phones) for unit in ps
            for p in ([unit] if equivalents(unit, vocab) else PARTS.get(unit, "").split())]
    flat = [f for f in flat if f[2]]
    if not flat:
        return [None] * len(word_phones)
    mass = np.stack([prob[:, ids].sum(1) for _, _, ids in flat], 1)
    same = [i > 0 and flat[i][2] == flat[i - 1][2] for i in range(len(flat))]
    frames = align(np.log(mass + 1e-10), logp[:, blank], same)
    if frames is None:
        return [None] * len(word_phones)
    speech = prob.copy()
    speech[:, [i for i, p in names.items() if p.startswith("<") or p in ("|", "")] + [blank]] = 0
    total = speech.sum(1)
    out = [None] * len(word_phones)
    for (w, p, ids), fr, k in zip(flat, frames, range(len(flat))):
        evidence = total[fr].sum()
        good = 0.0 if evidence < 0.05 else float(min(1, mass[fr, k].sum() / evidence))
        heard = "" if evidence < 0.05 else names[int(speech[fr].sum(0).argmax())]
        word = out[w] or {"phones": [], "a": fr[0], "b": fr[-1]}
        word["b"] = fr[-1]
        word["phones"].append({"p": p, "q": good, "heard": "" if good >= 0.5 else heard or "(missing)"})
        out[w] = word
    return out


def word_quality(word, text):
    ps = word["phones"]
    if text.lower() in WEAK:
        ps = [p for p in ps if not set(p["p"]) & VOWELISH] or []
    return (sum(p["q"] for p in ps) / len(ps) if ps else None), ps


class PhoneModel:
    def __init__(self):
        import json
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        get = lambda name: hf_hub_download(PHONE_MODEL, name, revision=PHONE_REVISION)
        self.vocab = json.loads(Path(get("vocab.json")).read_text())
        self.blank = self.vocab["<pad>"]
        options = ort.SessionOptions()
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 4          # the M1's performance cores; 8 was no faster
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(get(PHONE_FILE), options, providers=["CPUExecutionProvider"])

    def __call__(self, audio):
        x = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
        logits = self.session.run(["logits"], {"input_values": x[None].astype(np.float32)})[0][0]
        logits = logits.astype(np.float64)
        logits -= logits.max(-1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(-1, keepdims=True))


def analyse_chunks(audio, chunks, phone_model, get_phonemes=phonemes):
    """Every word with time, score and sounds, plus unscripted sounds between words."""
    words, loose = [], []
    for ch in chunks:
        tokens = [t for t in ch["text"].split() if re.search(r"\w", t)]
        clean = [re.sub(r"^\W+|\W+$", "", t) for t in tokens]
        piece = audio[int(ch["start"] * SR):int(ch["end"] * SR)]
        if not tokens or len(piece) < SR // 4:
            continue
        logp = phone_model(piece)
        vocab, blank = phone_model.vocab, phone_model.blank
        options = [score_words(logp, blank, vocab, get_phonemes(clean, l)) for l in ("en-us", "en-gb")]
        for i, tok in enumerate(tokens):
            cands = [o[i] for o in options if o[i]]
            if not cands:
                continue
            best = max(cands, key=lambda c: word_quality(c, clean[i])[0] or 0)
            q, scored = word_quality(best, clean[i])
            words.append({"text": tok, "start": round(ch["start"] + best["a"] * FRAME, 2),
                          "end": round(ch["start"] + (best["b"] + 1) * FRAME, 2),
                          "score": None if q is None else round(q, 2),
                          "phones": [{**p, "q": round(p["q"], 2)} for p in scored]})
        top = logp.argmax(1)
        inv = {i: p for p, i in vocab.items()}
        loose += [ch["start"] + t * FRAME for t in np.flatnonzero(top != blank)
                  if set(inv[int(top[t])]) & VOWELISH]
    return words, loose


# ---------- measurements ----------
def fluency(words, loose, duration):
    if len(words) < 2:
        return {}
    gaps = []
    for a, b in zip(words, words[1:]):
        g = b["start"] - a["end"]
        if g >= 0.5:
            filled = any(a["end"] + 0.12 < t < b["start"] - 0.12 for t in loose)
            gaps.append((g, filled, not re.search(r"[.?!,;:]$", a["text"])))
    span = max(words[-1]["end"] - words[0]["start"], 0.1)
    low = [re.sub(r"\W", "", w["text"].lower()) for w in words]
    minutes = span / 60
    return {"words_per_minute": round(len(words) / minutes),
            "pauses_per_minute": round(len(gaps) / minutes, 1),
            "pauses_inside_phrases_per_minute": round(sum(g[2] for g in gaps) / minutes, 1),
            "hesitation_sounds_per_minute": round(sum(g[1] for g in gaps) / minutes, 1),
            "longest_pause_seconds": round(max((g[0] for g in gaps), default=0), 1),
            "silence_share_percent": round(100 * sum(g[0] for g in gaps) / span),
            "repeated_words": sum(a == b and a != "" for a, b in zip(low, low[1:])),
            "speaking_seconds": round(span)}


def intonation(audio):
    """Pitch movement in semitones (standard deviation). Low means monotone."""
    import parselmouth
    f0 = parselmouth.Sound(audio.astype(np.float64), SR).to_pitch(0.01, 75, 500).selected_array["frequency"]
    f0 = f0[f0 > 0]
    if len(f0) < 50:
        return None
    st = 12 * np.log2(f0 / np.median(f0))
    return round(float(st[np.abs(st) < 12].std()), 1)


def problem_sounds(words):
    seen = {}
    for w in words:
        for p in w["phones"]:
            seen.setdefault(p["p"], []).append((p["q"], p["heard"], w["text"].strip(".,?!;:\"")))
    out = []
    for p, hits in seen.items():
        bad = [h for h in hits if h[0] < 0.5]
        if len(bad) >= 2 and len(bad) / len(hits) >= 0.25:
            heard = [h[1] for h in bad if h[1]]
            out.append({"sound": p, "wrong": len(bad), "total": len(hits),
                        "heard": max(set(heard), key=heard.count) if heard else "",
                        "words": list(dict.fromkeys(h[2] for h in bad))[:4]})
    return sorted(out, key=lambda o: -o["wrong"])[:6]


# Starting curve from sound accuracy to band. This is NOT an IELTS table. Examiner-scored
# recordings in the Accuracy tab correct it.
CURVE = ([0.30, 0.45, 0.58, 0.68, 0.78, 0.87, 0.95], [3, 4, 5, 6, 7, 8, 9])


def pronunciation_band(accuracy, pitch_sd, flu):
    band = float(np.interp(accuracy, *CURVE))
    if pitch_sd is not None and pitch_sd < 1.5:
        band -= 0.5
    if flu.get("pauses_inside_phrases_per_minute", 0) > 12:
        band -= 0.5
    return max(1.0, band)


def analyse(path, asr_model, progress=lambda s: None, chunks=None, phone_model=None):
    audio = read_wav(path)
    if len(audio) < 3 * SR:
        raise ValueError("The recording is too short.")
    if float(np.abs(audio).max()) < 0.005:
        raise ValueError("The recording is silent. Check the microphone.")
    if chunks is None:
        progress("Writing the transcript")
        chunks = transcribe(audio, asr_model)
    if not chunks:
        raise ValueError("No English speech was found in the recording.")
    progress("Checking pronunciation")
    model = phone_model or PhoneModel()
    words, loose = analyse_chunks(audio, chunks, model)
    del model
    free_memory()
    scored = [p["q"] for w in words for p in w["phones"]]
    if not scored:
        raise ValueError("The speech could not be matched to the transcript.")
    flu, pitch, acc = fluency(words, loose, len(audio) / SR), intonation(audio), float(np.mean(scored))
    return {"transcript": " ".join(c["text"].strip() for c in chunks), "words": words, "fluency": flu,
            "pitch_movement": pitch, "sound_accuracy": round(acc, 3), "problem_sounds": problem_sounds(words),
            "raw_pronunciation": round(pronunciation_band(acc, pitch, flu), 2), "seconds": round(len(audio) / SR)}


def free_memory():
    """Give memory back so the scoring model fits on a 16 GB Mac."""
    gc.collect()
    try:
        import mlx.core as mx
        from mlx_qwen3_asr.load_models import _ModelHolder
        _ModelHolder.clear()
        mx.clear_cache()
    except ImportError:
        pass
