"""Local IELTS Speaking ONNX evaluator (WavLM-base-plus + ModernBERT multimodal fusion).

Models (published on Hugging Face, 100% human-curated real datasets, 8-bit MatMulNBits ONNX):
  1. karuniaperjuangan/ielts-speaking-acoustic-onnx (155 MB)
     WavLM-base-plus + Attentive Stats Pooling + 14 DSP prosody features
     -> [pronunciation, fluency, prosody, completeness]
  2. karuniaperjuangan/ielts-speaking-evaluator-onnx (164 MB)
     Alibaba-NLP/gte-modernbert-base (512 ctx) + 18 multimodal text/acoustic features
     -> [overall, fluency, lexical, grammar, pronunciation]

Memory strategy for 8 GB Apple Silicon Macs:
  Models load strictly one stage at a time (ASR -> free -> WavLM -> free -> ModernBERT -> free)
  when `keep_loaded=False` (default), keeping peak RAM safely under ~2 GB.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

ACOUSTIC_REPO = "karuniaperjuangan/ielts-speaking-acoustic-onnx"
MULTIMODAL_REPO = "karuniaperjuangan/ielts-speaking-evaluator-onnx"
SR = 16000

COHESIVE_DEVICES: Tuple[str, ...] = (
    "however",
    "moreover",
    "furthermore",
    "nevertheless",
    "consequently",
    "therefore",
    "in contrast",
    "on the other hand",
    "by comparison",
    "whereas",
    "although",
    "despite",
    "in addition",
    "as a result",
    "overall",
    "notably",
    "conversely",
    "subsequently",
    "meanwhile",
    "similarly",
    "for instance",
    "for example",
    "in particular",
    "in conclusion",
    "to summarize",
    "nonetheless",
    "accordingly",
    "alternatively",
)

SUBORDINATORS: Tuple[str, ...] = (
    "although",
    "though",
    "whereas",
    "while",
    "because",
    "since",
    "unless",
    "until",
    "provided",
    "despite",
    "which",
    "whose",
    "whom",
    "whereby",
    "whenever",
    "wherever",
    "whether",
)

FILLER_PHRASES: Tuple[str, ...] = (
    "um",
    "uh",
    "er",
    "erm",
    "hmm",
    "you know",
    "i mean",
    "kind of",
    "sort of",
    "basically",
    "actually",
    "literally",
)

STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "were", "been",
        "their", "there", "about", "would", "could", "should", "which", "where", "when",
        "what", "will", "into", "more", "most", "some", "such", "than", "then", "them",
        "they", "your", "also", "very", "just", "only", "over", "each", "many", "much",
        "between", "below", "above", "gives", "information", "chart", "graph", "table",
        "diagram", "shows", "write", "words", "least", "summarize", "main", "features",
        "make", "comparisons", "relevant", "discuss", "both", "views", "give", "opinion",
        "extent", "agree", "disagree", "describe", "explain", "people", "think",
    }
)


def _tokenize_alpha_words(text: str) -> List[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text or "")]


def _split_sentences(text: str) -> List[str]:
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    parts = [s.strip() for s in re.split(r"[.!?]+", cleaned) if s.strip()]
    return parts if parts else [cleaned]


def _count_phrase_occurrences(lower_text: str, phrases: Sequence[str]) -> int:
    total = 0
    for phrase in phrases:
        total += len(re.findall(r"\b" + re.escape(phrase) + r"\b", lower_text))
    return total


def _prompt_overlap(prompt: str, response_words: List[str]) -> float:
    prompt_words = {
        w for w in _tokenize_alpha_words(prompt)
        if len(w) >= 4 and w not in STOPWORDS
    }
    if not prompt_words:
        return 0.0
    resp_set = set(response_words)
    overlap = sum(1 for w in prompt_words if w in resp_set)
    return float(overlap) / float(len(prompt_words))


def normalize_waveform(pcm: np.ndarray) -> np.ndarray:
    audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
    mean = float(np.mean(audio))
    std = float(np.std(audio))
    return ((audio - mean) / max(std, 1e-5)).astype(np.float32)


def extract_speaking_dsp_features(
    pcm: np.ndarray,
    sample_rate: int = SR,
) -> Tuple[List[float], Dict[str, float]]:
    """Extract 14 deterministic DSP prosody features from 16 kHz mono float32 PCM."""
    audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
    n_samples = len(audio)
    duration_sec = float(n_samples) / float(sample_rate) if sample_rate > 0 else 0.0
    if n_samples < 400 or duration_sec <= 0.05:
        return [0.0] * 14, {
            "duration_sec": duration_sec,
            "speech_ratio": 0.0,
            "pause_count": 0.0,
            "long_pause_count": 0.0,
            "pause_count_per_min": 0.0,
            "long_pause_count_per_min": 0.0,
            "mean_pause_sec": 0.0,
            "max_pause_sec": 0.0,
            "f0_mean_hz": 0.0,
            "f0_std_hz": 0.0,
            "syllable_rate_est": 0.0,
        }

    peak = float(np.max(np.abs(audio)))
    if peak > 1e-4:
        audio = audio / peak

    win = int(round(0.025 * sample_rate))  # 400 samples @ 16 kHz
    hop = int(round(0.010 * sample_rate))  # 160 samples @ 16 kHz
    n_frames = max(1, (n_samples - win) // hop + 1)

    rms = np.empty(n_frames, dtype=np.float32)
    zcr = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        seg = audio[i * hop : i * hop + win]
        rms[i] = math.sqrt(float(np.mean(seg * seg)) + 1e-12)
        signs = seg >= 0.0
        zcr[i] = float(np.sum(signs[1:] != signs[:-1])) / float(max(len(seg) - 1, 1))

    p90 = float(np.percentile(rms, 90))
    p15 = float(np.percentile(rms, 15))
    vad_thresh = max(0.02, p15 + 0.18 * max(p90 - p15, 0.01))
    voiced = rms >= vad_thresh

    speech_ratio = float(np.mean(voiced))
    pause_ratio = 1.0 - speech_ratio

    voiced_idx = np.where(voiced)[0]
    pauses_sec: List[float] = []
    if len(voiced_idx) >= 2:
        start_f, end_f = int(voiced_idx[0]), int(voiced_idx[-1])
        run = 0
        for f in range(start_f, end_f + 1):
            if not voiced[f]:
                run += 1
            else:
                if run >= 25:  # >= 250 ms
                    pauses_sec.append(run * 0.01)
                run = 0

    minutes = max(duration_sec / 60.0, 1.0 / 60.0)
    pause_count = len(pauses_sec)
    long_pause_count = sum(1 for p in pauses_sec if p >= 0.60)
    pause_count_per_min = min(float(pause_count) / minutes, 60.0)
    long_pause_count_per_min = min(float(long_pause_count) / minutes, 40.0)
    mean_pause_sec = min(float(sum(pauses_sec)) / float(pause_count), 3.0) if pause_count else 0.0
    max_pause_sec = min(max(pauses_sec), 5.0) if pauses_sec else 0.0

    active_rms = rms[voiced] if np.any(voiced) else rms
    active_zcr = zcr[voiced] if np.any(voiced) else zcr
    rms_mean = float(np.mean(active_rms))
    rms_std = float(np.std(active_rms))
    zcr_mean = float(np.mean(active_zcr))
    zcr_std = float(np.std(active_zcr))

    # Autocorrelation F0 tracker (75-400 Hz) sampled every 3rd voiced frame (30 ms)
    min_lag = int(sample_rate // 400)
    max_lag = int(sample_rate // 75)
    f0_vals: List[float] = []
    pitch_win = int(round(0.030 * sample_rate))
    for f in range(0, n_frames, 3):
        if not voiced[f]:
            continue
        s0 = f * hop
        if s0 + pitch_win > n_samples:
            break
        seg = audio[s0 : s0 + pitch_win]
        seg = seg - np.mean(seg)
        energy = float(np.dot(seg, seg))
        if energy < 1e-5:
            continue
        best_corr = 0.0
        best_lag = 0
        for lag in range(min_lag, min(max_lag, pitch_win - 1)):
            c = float(np.dot(seg[:-lag], seg[lag:])) / energy
            if c > best_corr:
                best_corr = c
                best_lag = lag
        if best_corr >= 0.45 and best_lag > 0:
            f0_vals.append(float(sample_rate) / float(best_lag))

    f0_mean_hz = float(np.mean(f0_vals)) if f0_vals else 0.0
    f0_std_hz = float(np.std(f0_vals)) if len(f0_vals) > 1 else 0.0

    if n_frames >= 5:
        kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float32)
        smooth_rms = np.convolve(rms, kernel, mode="same")
    else:
        smooth_rms = rms
    peak_thresh = max(vad_thresh * 1.15, 0.03)
    syllable_peaks = 0
    last_peak = -100
    for i in range(1, n_frames - 1):
        if (
            smooth_rms[i] >= peak_thresh
            and smooth_rms[i] > smooth_rms[i - 1]
            and smooth_rms[i] >= smooth_rms[i + 1]
            and (i - last_peak) >= 12
        ):
            syllable_peaks += 1
            last_peak = i
    syllable_rate_est = min(float(syllable_peaks) / max(duration_sec, 0.5), 12.0)

    feats = [
        math.log1p(duration_sec),
        speech_ratio,
        pause_ratio,
        pause_count_per_min,
        long_pause_count_per_min,
        mean_pause_sec,
        max_pause_sec,
        rms_mean,
        rms_std,
        zcr_mean,
        zcr_std,
        f0_mean_hz,
        f0_std_hz,
        syllable_rate_est,
    ]
    meta = {
        "duration_sec": round(duration_sec, 2),
        "speech_ratio": round(speech_ratio, 3),
        "pause_count": float(pause_count),
        "long_pause_count": float(long_pause_count),
        "pause_count_per_min": round(pause_count_per_min, 2),
        "long_pause_count_per_min": round(long_pause_count_per_min, 2),
        "mean_pause_sec": round(mean_pause_sec, 2),
        "max_pause_sec": round(max_pause_sec, 2),
        "f0_mean_hz": round(f0_mean_hz, 1),
        "f0_std_hz": round(f0_std_hz, 1),
        "syllable_rate_est": round(syllable_rate_est, 2),
    }
    return feats, meta


def extract_speaking_fusion_features(
    prompt: str,
    transcript: str,
    has_audio: bool = False,
    duration_sec: float = 0.0,
    speech_ratio: float = 0.0,
    long_pause_count_per_min: float = 0.0,
    f0_std_hz: float = 0.0,
    acoustic_pronunciation_band: float = 0.0,
    acoustic_fluency_band: float = 0.0,
    acoustic_prosody_band: float = 0.0,
) -> Tuple[List[float], Dict[str, float]]:
    """Return 18 deterministic multimodal features for Speaking text+acoustic fusion."""
    cleaned = (transcript or "").strip()
    raw_words = cleaned.split() if cleaned else []
    word_count = len(raw_words)
    alpha_words = _tokenize_alpha_words(cleaned)
    alpha_count = max(len(alpha_words), 1)
    unique_alpha = set(alpha_words)

    sentences = _split_sentences(cleaned)
    sentence_count = len(sentences)
    avg_wps = float(word_count) / float(max(sentence_count, 1))
    avg_word_len = sum(len(w) for w in alpha_words) / float(alpha_count) if alpha_words else 0.0
    long_word_ratio = sum(1 for w in alpha_words if len(w) >= 7) / float(alpha_count) if alpha_words else 0.0
    root_ttr = len(unique_alpha) / math.sqrt(float(alpha_count)) if alpha_words else 0.0

    lower_full = cleaned.lower()
    cohesive_count = _count_phrase_occurrences(lower_full, COHESIVE_DEVICES)
    subord_set = frozenset(SUBORDINATORS)
    subord_count = sum(1 for w in alpha_words if w in subord_set)
    filler_count = _count_phrase_occurrences(lower_full, FILLER_PHRASES)

    scale_100 = 100.0 / float(max(word_count, 1))
    cohesive_density = cohesive_count * scale_100
    subord_per_sent = float(subord_count) / float(max(sentence_count, 1))
    filler_rate = filler_count * scale_100
    overlap = _prompt_overlap(prompt or "", alpha_words)

    wpm = 0.0
    if has_audio and duration_sec > 0.5:
        wpm = float(word_count) / (duration_sec / 60.0)
        wpm_norm = min(wpm / 150.0, 2.5)
        aud = [
            1.0,
            wpm_norm,
            float(speech_ratio),
            min(float(long_pause_count_per_min), 40.0),
            min(float(f0_std_hz), 150.0),
            float(acoustic_pronunciation_band),
            float(acoustic_fluency_band),
            float(acoustic_prosody_band),
        ]
    else:
        aud = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    vec = [
        math.log1p(word_count),
        math.log1p(sentence_count),
        min(avg_wps, 60.0),
        min(avg_word_len, 12.0),
        long_word_ratio,
        min(root_ttr, 20.0),
        min(cohesive_density, 25.0),
        min(subord_per_sent, 5.0),
        min(filler_rate, 30.0),
        overlap,
        *aud,
    ]
    meta = {
        "word_count": float(word_count),
        "sentence_count": float(sentence_count),
        "avg_words_per_sentence": round(avg_wps, 1),
        "root_ttr": round(root_ttr, 2),
        "cohesive_count": float(cohesive_count),
        "subord_per_sent": round(subord_per_sent, 2),
        "filler_count": float(filler_count),
        "wpm": round(wpm, 1),
    }
    return vec, meta


def format_speaking_input(prompt: str, transcript: str, part_number: int = 2) -> str:
    parts = [f"IELTS Speaking Part {part_number}"]
    if prompt and prompt.strip():
        parts.append(f"Question: {prompt.strip()}")
    parts.append(f"Response: {(transcript or '').strip()}")
    return "\n".join(parts)


def standardize_features(raw: Sequence[float], mean: Sequence[float], std: Sequence[float]) -> np.ndarray:
    out = np.empty((1, len(raw)), dtype=np.float32)
    for i, v in enumerate(raw):
        s = float(std[i]) if i < len(std) and abs(float(std[i])) > 1e-5 else 1.0
        m = float(mean[i]) if i < len(mean) else 0.0
        out[0, i] = max(-6.0, min(6.0, (float(v) - m) / s))
    return out


def apply_calibration(raw_scores: Sequence[float], cal: Dict[str, List[float]]) -> List[float]:
    slopes = cal.get("slopes", [])
    intercepts = cal.get("intercepts", [])
    out: List[float] = []
    for i, v in enumerate(raw_scores):
        a = float(slopes[i]) if i < len(slopes) else 1.0
        b = float(intercepts[i]) if i < len(intercepts) else 0.0
        out.append(max(1.0, min(9.0, float(v) * a + b)))
    return out


def _resolve_repo_file(repo_id: str, filename: str, local_root: Optional[Path] = None) -> Path:
    """Resolve a model artifact from local override dir, data/models, or Hugging Face Hub."""
    slug = repo_id.split("/")[-1]
    candidates: List[Path] = []
    if local_root is not None:
        candidates.append(local_root / slug / filename)
        candidates.append(local_root / filename)
    env_dir = os.environ.get("LOCAL_SPEAKING_MODELS_DIR")
    if env_dir:
        candidates.append(Path(env_dir) / slug / filename)
    data_models = Path(os.environ.get("IELTS_DATA", Path(__file__).resolve().parent.parent / "data")) / "models"
    candidates.append(data_models / slug / filename)
    for c in candidates:
        if c.is_file():
            return c
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo_id, filename))


def _ort_options(threads: int = 4):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return opts


class AcousticONNXModel:
    """WavLM-base-plus + Attentive Stats Pooling + 14 DSP acoustic regressor."""

    def __init__(self, repo_id: str = ACOUSTIC_REPO, local_root: Optional[Path] = None, threads: int = 4):
        import onnxruntime as ort
        self.repo_id = repo_id
        cal_path = _resolve_repo_file(repo_id, "calibration.json", local_root)
        self.calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        onnx_rel = self.calibration.get("onnx_file", "onnx/model_quantized.onnx")
        onnx_path = _resolve_repo_file(repo_id, onnx_rel, local_root)
        self.session = ort.InferenceSession(str(onnx_path), _ort_options(threads), providers=["CPUExecutionProvider"])

    def predict(self, pcm: np.ndarray, sample_rate: int = SR, max_windows: int = 6) -> Dict[str, Any]:
        audio = np.asarray(pcm, dtype=np.float32).reshape(-1)
        full_dsp, full_meta = extract_speaking_dsp_features(audio, sample_rate)
        max_samples = int(round(float(self.calibration.get("max_audio_sec", 16.0)) * sample_rate))

        windows: List[np.ndarray] = []
        if len(audio) <= max_samples:
            windows.append(audio)
        else:
            n_win = min(max_windows, int(math.ceil(len(audio) / (12.0 * sample_rate))))
            step = (len(audio) - max_samples) // max(n_win - 1, 1)
            for i in range(n_win):
                s0 = min(i * step, len(audio) - max_samples)
                windows.append(audio[s0 : s0 + max_samples])

        accum = [0.0, 0.0, 0.0, 0.0]
        for win_pcm in windows:
            if len(win_pcm) < 4000:
                padded = np.zeros(4000, dtype=np.float32)
                padded[: len(win_pcm)] = win_pcm
                win_pcm = padded
            win_dsp = full_dsp if len(windows) == 1 else extract_speaking_dsp_features(win_pcm, sample_rate)[0]
            norm_wav = normalize_waveform(win_pcm)[None, :]
            std_dsp = standardize_features(
                win_dsp, self.calibration["feature_mean"], self.calibration["feature_std"]
            )
            out = self.session.run(
                None,
                {"input_values": norm_wav, "dsp_features": std_dsp},
            )[0][0]
            cal = apply_calibration(out, self.calibration["calibration"])
            for k in range(4):
                accum[k] += cal[k] / len(windows)

        return {
            "pronunciation": round(accum[0], 3),
            "fluency": round(accum[1], 3),
            "prosody": round(accum[2], 3),
            "completeness": round(accum[3], 3),
            "windows": len(windows),
            "dsp": full_meta,
        }

    def close(self) -> None:
        self.session = None
        gc.collect()


class MultimodalSpeakingONNXModel:
    """gte-modernbert-base + 18 multimodal text/acoustic fusion IELTS Speaking regressor."""

    def __init__(self, repo_id: str = MULTIMODAL_REPO, local_root: Optional[Path] = None, threads: int = 4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.repo_id = repo_id
        cal_path = _resolve_repo_file(repo_id, "calibration.json", local_root)
        self.calibration = json.loads(cal_path.read_text(encoding="utf-8"))
        tok_path = _resolve_repo_file(repo_id, "tokenizer.json", local_root)
        self.tokenizer = Tokenizer.from_file(str(tok_path))
        self.max_length = int(self.calibration.get("max_length", 512))
        self.tokenizer.enable_truncation(max_length=self.max_length)
        self.tokenizer.no_padding()

        onnx_rel = self.calibration.get("onnx_file", "onnx/model_quantized.onnx")
        onnx_path = _resolve_repo_file(repo_id, onnx_rel, local_root)
        self.session = ort.InferenceSession(str(onnx_path), _ort_options(threads), providers=["CPUExecutionProvider"])

    def predict(
        self,
        prompt: str,
        transcript: str,
        part_number: int = 2,
        acoustic: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        has_audio = acoustic is not None
        dsp = (acoustic or {}).get("dsp") or {}
        fusion_vec, fusion_meta = extract_speaking_fusion_features(
            prompt=prompt,
            transcript=transcript,
            has_audio=has_audio,
            duration_sec=float(dsp.get("duration_sec", 0.0)),
            speech_ratio=float(dsp.get("speech_ratio", 0.0)),
            long_pause_count_per_min=float(dsp.get("long_pause_count_per_min", 0.0)),
            f0_std_hz=float(dsp.get("f0_std_hz", 0.0)),
            acoustic_pronunciation_band=float((acoustic or {}).get("pronunciation", 0.0)),
            acoustic_fluency_band=float((acoustic or {}).get("fluency", 0.0)),
            acoustic_prosody_band=float((acoustic or {}).get("prosody", 0.0)),
        )

        canonical = format_speaking_input(prompt, transcript, part_number)
        enc = self.tokenizer.encode(canonical)
        input_ids = np.asarray([enc.ids], dtype=np.int64)
        attention_mask = np.asarray([enc.attention_mask], dtype=np.int64)
        std_feats = standardize_features(
            fusion_vec, self.calibration["feature_mean"], self.calibration["feature_std"]
        )
        out = self.session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "features": std_feats,
            },
        )[0][0]
        cal = apply_calibration(out, self.calibration["calibration"])
        return {
            "overall": round(cal[0], 3),
            "FC": round(cal[1], 3),
            "LR": round(cal[2], 3),
            "GRA": round(cal[3], 3),
            "P": round(cal[4], 3),
            "fusion_meta": fusion_meta,
        }

    def close(self) -> None:
        self.session = None
        self.tokenizer = None
        gc.collect()


def build_local_feedback(
    raw: Dict[str, float],
    acoustic: Optional[Dict[str, Any]],
    fusion_meta: Dict[str, float],
) -> Dict[str, Any]:
    """Deterministic diagnostic feedback compatible with ielts-field-lab's UI."""
    dsp = (acoustic or {}).get("dsp") or {}
    wpm = fusion_meta.get("wpm", 0.0)
    long_pauses = dsp.get("long_pause_count_per_min", 0.0)
    f0_std = dsp.get("f0_std_hz", 0.0)
    fillers = int(fusion_meta.get("filler_count", 0))
    word_count = int(fusion_meta.get("word_count", 0))
    root_ttr = fusion_meta.get("root_ttr", 0.0)
    subord = fusion_meta.get("subord_per_sent", 0.0)
    cohesive = int(fusion_meta.get("cohesive_count", 0))

    fc_reason = (
        f"Local ONNX estimated FC {raw['FC']:.1f} from ~{wpm:.0f} WPM, "
        f"{long_pauses:.1f} long pauses/min, {fillers} fillers, and {cohesive} discourse markers."
        if acoustic
        else f"Local ONNX estimated FC {raw['FC']:.1f} from {word_count} words and {cohesive} discourse markers."
    )
    lr_reason = (
        f"Local ONNX estimated LR {raw['LR']:.1f} with lexical diversity (root-TTR) {root_ttr:.1f} across {word_count} words."
    )
    gra_reason = (
        f"Local ONNX estimated GRA {raw['GRA']:.1f} with {fusion_meta.get('avg_words_per_sentence', 0.0):.1f} words/sentence "
        f"and {subord:.2f} subordinate clauses/sentence."
    )
    if acoustic:
        p_reason = (
            f"Local WavLM + ModernBERT ONNX estimated Pronunciation {raw['P']:.1f} "
            f"(WavLM pronunciation {acoustic['pronunciation']:.1f}, prosody {acoustic['prosody']:.1f}, pitch SD {f0_std:.0f} Hz)."
        )
    else:
        p_reason = f"Text-only fallback estimated Pronunciation {raw['P']:.1f} (no audio provided)."

    ordered = sorted(raw.items(), key=lambda kv: kv[1], reverse=True)
    labels = {
        "FC": "Fluency and coherence",
        "LR": "Lexical resource",
        "GRA": "Grammatical range and accuracy",
        "P": "Pronunciation",
    }
    strengths = [f"{labels[ordered[0][0]]} is your strongest local indicator ({ordered[0][1]:.1f})."]
    if acoustic and wpm >= 115 and long_pauses <= 3.0:
        strengths.append(f"Steady speaking pace ({wpm:.0f} WPM) with few long hesitations.")
    elif root_ttr >= 6.5:
        strengths.append("Solid lexical variety across your response.")

    next_steps = [f"Prioritize {labels[ordered[-1][0]]} ({ordered[-1][1]:.1f}) to lift your overall band."]
    if acoustic and long_pauses > 4.0:
        next_steps.append(f"Reduce long pauses ({long_pauses:.1f}/min) using short bridge phrases.")
    if acoustic and f0_std > 0 and f0_std < 22.0:
        next_steps.append("Add more pitch variation on key stressed words.")
    if word_count < 80:
        next_steps.append("Extend answers with concrete examples and reasons.")

    return {
        "FC": {"reason": fc_reason, "evidence": []},
        "LR": {"reason": lr_reason, "evidence": []},
        "GRA": {"reason": gra_reason, "evidence": []},
        "P": {"reason": p_reason, "evidence": []},
        "strengths": strengths[:3],
        "next_steps": next_steps[:3],
    }


def evaluate_speaking_local(
    pcm: Optional[np.ndarray],
    transcript: str,
    prompt: str = "",
    part_number: int = 2,
    progress: Callable[[str], None] = lambda s: None,
    local_root: Optional[Path] = None,
    acoustic_model: Optional[AcousticONNXModel] = None,
    multimodal_model: Optional[MultimodalSpeakingONNXModel] = None,
    unload_after: bool = True,
) -> Dict[str, Any]:
    """Run our 2-stage Local Speaking ONNX pipeline (WavLM -> free -> ModernBERT -> free)."""
    t0 = time.perf_counter()
    has_audio = pcm is not None and len(pcm) >= 4000
    acoustic_res: Optional[Dict[str, Any]] = None
    acoustic_ms = 0.0

    if has_audio:
        t_ac = time.perf_counter()
        progress("Local ONNX: scoring pronunciation & prosody (WavLM)")
        own_ac = acoustic_model is None
        ac = acoustic_model or AcousticONNXModel(local_root=local_root)
        try:
            acoustic_res = ac.predict(pcm, SR)
        finally:
            if own_ac and unload_after:
                ac.close()
        acoustic_ms = (time.perf_counter() - t_ac) * 1000.0

    t_mm = time.perf_counter()
    progress("Local ONNX: scoring FC, LR, GRA & P (ModernBERT fusion)")
    own_mm = multimodal_model is None
    mm = multimodal_model or MultimodalSpeakingONNXModel(local_root=local_root)
    try:
        mm_res = mm.predict(prompt=prompt, transcript=transcript, part_number=part_number, acoustic=acoustic_res)
    finally:
        if own_mm and unload_after:
            mm.close()
    multimodal_ms = (time.perf_counter() - t_mm) * 1000.0

    # Exact blend matching IELTS-Training browser ONNX worker
    if has_audio and acoustic_res is not None:
        raw_fc = 0.65 * mm_res["FC"] + 0.35 * acoustic_res["fluency"]
        raw_lr = mm_res["LR"]
        raw_gra = mm_res["GRA"]
        raw_p = 0.40 * mm_res["P"] + 0.45 * acoustic_res["pronunciation"] + 0.15 * acoustic_res["prosody"]
    else:
        raw_fc = mm_res["FC"]
        raw_lr = mm_res["LR"]
        raw_gra = mm_res["GRA"]
        raw_p = mm_res["P"]

    raw = {
        "FC": round(max(1.0, min(9.0, raw_fc)), 2),
        "LR": round(max(1.0, min(9.0, raw_lr)), 2),
        "GRA": round(max(1.0, min(9.0, raw_gra)), 2),
        "P": round(max(1.0, min(9.0, raw_p)), 2),
    }
    fusion_meta = mm_res["fusion_meta"]
    dsp = (acoustic_res or {}).get("dsp") or {}
    total_ms = (time.perf_counter() - t0) * 1000.0

    # Build a speech block compatible with ielts-field-lab's UI
    speech_summary = {
        "transcript": (transcript or "").strip(),
        "words": [],
        "fluency": {
            "words_per_minute": round(fusion_meta.get("wpm", 0.0)),
            "pauses_per_minute": round(dsp.get("pause_count_per_min", 0.0), 1),
            "longest_pause_seconds": round(dsp.get("max_pause_sec", 0.0), 1),
            "speaking_seconds": round(dsp.get("duration_sec", 0.0)),
        },
        "pitch_movement": round(dsp.get("f0_std_hz", 0.0) / 15.0, 1) if dsp.get("f0_std_hz") else None,
        "sound_accuracy": round(min(1.0, max(0.0, (raw["P"] - 1.0) / 8.0)), 3),
        "problem_sounds": [],
        "raw_pronunciation": raw["P"],
        "seconds": round(dsp.get("duration_sec", 0.0)),
    }

    return {
        "raw": raw,
        "spread": 0.0,
        "words": int(fusion_meta.get("word_count", 0)),
        "feedback": build_local_feedback(raw, acoustic_res, fusion_meta),
        "speech": speech_summary,
        "marked_by": "Local Speaking ONNX (WavLM + ModernBERT)",
        "local_onnx": {
            "acoustic_repo": ACOUSTIC_REPO,
            "multimodal_repo": MULTIMODAL_REPO,
            "acoustic": acoustic_res,
            "multimodal": {k: v for k, v in mm_res.items() if k != "fusion_meta"},
            "fusion_meta": fusion_meta,
            "latency_ms": {
                "acoustic": round(acoustic_ms, 1),
                "multimodal": round(multimodal_ms, 1),
                "total": round(total_ms, 1),
            },
        },
    }
