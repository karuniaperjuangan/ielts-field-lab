"""Unit and integration tests for Local Speaking ONNX engine and Speaking Engine routing."""
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "app"))
import judge as J
import local_speaking_onnx as L
import server
import speech as P


def _make_wav(path: Path, seconds: float = 5.0) -> None:
    t = np.arange(int(seconds * 16000), dtype=np.float32) / 16000.0
    sig = (0.35 * np.sin(2 * np.pi * (165 + 25 * np.sin(2 * np.pi * 1.5 * t)) * t))
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes((sig * 32767).astype("<i2").tobytes())


class FakeAcoustic:
    def predict(self, pcm, sample_rate=16000):
        _, meta = L.extract_speaking_dsp_features(pcm, sample_rate)
        return {
            "pronunciation": 7.4,
            "fluency": 7.2,
            "prosody": 7.1,
            "completeness": 8.2,
            "windows": 1,
            "dsp": meta,
        }

    def close(self):
        pass


class FakeMultimodal:
    def predict(self, prompt, transcript, part_number=2, acoustic=None):
        _, meta = L.extract_speaking_fusion_features(
            prompt=prompt,
            transcript=transcript,
            has_audio=acoustic is not None,
            duration_sec=(acoustic or {}).get("dsp", {}).get("duration_sec", 0.0),
        )
        return {
            "overall": 7.2,
            "FC": 7.0,
            "LR": 7.5,
            "GRA": 7.1,
            "P": 7.3,
            "fusion_meta": meta,
        }

    def close(self):
        pass


class FeatureTests(unittest.TestCase):
    def test_dsp_features_shape_and_bounds(self):
        sr = 16000
        t = np.arange(sr * 4, dtype=np.float32) / sr
        # 1.5s speech, 0.8s silence, 1.7s speech
        pcm = (0.4 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
        pcm[int(1.5 * sr) : int(2.3 * sr)] = 0.0
        vec, meta = L.extract_speaking_dsp_features(pcm, sr)
        self.assertEqual(len(vec), 14)
        self.assertTrue(all(np.isfinite(vec)))
        self.assertGreater(meta["long_pause_count"], 0)
        self.assertGreater(meta["f0_mean_hz"], 140.0)
        self.assertLess(meta["f0_mean_hz"], 220.0)

    def test_fusion_features_shape_and_text_only_zero_audio(self):
        vec_audio, meta_a = L.extract_speaking_fusion_features(
            prompt="Describe a place you visited recently.",
            transcript="However, I recently visited Kyoto because although it was crowded, the temples were unforgettable.",
            has_audio=True,
            duration_sec=10.0,
            speech_ratio=0.8,
            long_pause_count_per_min=1.0,
            f0_std_hz=35.0,
            acoustic_pronunciation_band=7.5,
            acoustic_fluency_band=7.2,
            acoustic_prosody_band=7.0,
        )
        vec_text, _ = L.extract_speaking_fusion_features(
            prompt="Describe a place you visited recently.",
            transcript="However, I recently visited Kyoto because although it was crowded, the temples were unforgettable.",
            has_audio=False,
        )
        self.assertEqual(len(vec_audio), 18)
        self.assertEqual(len(vec_text), 18)
        self.assertEqual(vec_audio[10], 1.0)
        self.assertEqual(vec_text[10:], [0.0] * 8)
        self.assertGreater(meta_a["wpm"], 50.0)

    def test_calibration_and_standardization(self):
        std = L.standardize_features([100.0, -100.0], [0.0, 0.0], [1.0, 1.0])
        self.assertEqual(list(std[0]), [6.0, -6.0])
        cal = L.apply_calibration([10.0, 0.0, 5.0], {"slopes": [1.0, 1.0, 0.9], "intercepts": [0.0, 0.0, 0.5]})
        self.assertEqual(cal, [9.0, 1.0, 5.0])

    def test_evaluate_speaking_local_blend_and_feedback(self):
        pcm = np.sin(np.linspace(0, 400, 16000 * 4)).astype(np.float32) * 0.3
        res = L.evaluate_speaking_local(
            pcm=pcm,
            transcript="However, I really enjoyed visiting the museum because it gave me a clearer historical perspective.",
            prompt="Describe a museum you visited.",
            acoustic_model=FakeAcoustic(),
            multimodal_model=FakeMultimodal(),
            unload_after=False,
        )
        # FC = 0.65*7.0 + 0.35*7.2 = 7.07; P = 0.40*7.3 + 0.45*7.4 + 0.15*7.1 = 7.315 -> 7.31 (IEEE float)
        self.assertAlmostEqual(res["raw"]["FC"], 7.07, places=2)
        self.assertAlmostEqual(res["raw"]["LR"], 7.50, places=2)
        self.assertAlmostEqual(res["raw"]["GRA"], 7.10, places=2)
        self.assertAlmostEqual(res["raw"]["P"], 7.31, places=2)
        self.assertEqual(set(res["feedback"].keys()), {"FC", "LR", "GRA", "P", "strengths", "next_steps"})
        self.assertIn("Local Speaking ONNX", res["marked_by"])


class ServerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.saved = server.run("SELECT * FROM settings")
        server.run("DELETE FROM settings")

    def tearDown(self):
        server.run("DELETE FROM settings")
        for r in self.saved:
            server.run("INSERT INTO settings VALUES(?,?)", r["k"], r["v"])

    def test_settings_and_signatures(self):
        server.save_settings({"speaking_engine": "local_onnx"})
        cfg = server.settings()
        self.assertEqual(cfg["speaking_engine"], "local_onnx")
        self.assertTrue(server.signature(cfg, "speaking").startswith("local_onnx:"))

        server.save_settings({"speaking_engine": "gop_llm"})
        cfg2 = server.settings()
        self.assertEqual(cfg2["speaking_engine"], "gop_llm")
        self.assertNotIn("local_onnx:", server.signature(cfg2, "speaking"))

        with self.assertRaises(ValueError):
            server.save_settings({"speaking_engine": "invalid_engine"})

    def test_mark_speaking_local_onnx(self):
        wav_name = "a" * 32 + ".wav"
        wav_path = server.FILES / wav_name
        _make_wav(wav_path, seconds=4.0)
        try:
            asr_calls = []

            def fake_tr(audio, model):
                asr_calls.append(model)
                return [{"text": "I really enjoy reading science books every evening.", "start": 0.0, "end": 4.0}]

            fake_local_result = {
                "raw": {"FC": 7.1, "LR": 7.4, "GRA": 7.0, "P": 7.3},
                "spread": 0.0,
                "words": 8,
                "feedback": L.build_local_feedback({"FC": 7.1, "LR": 7.4, "GRA": 7.0, "P": 7.3}, None, {"word_count": 8}),
                "speech": {"transcript": "I really enjoy reading science books every evening.", "words": [],
                           "fluency": {"words_per_minute": 120}, "pitch_movement": 2.0, "sound_accuracy": 0.8,
                           "problem_sounds": [], "raw_pronunciation": 7.3, "seconds": 4},
                "marked_by": "Local Speaking ONNX",
                "local_onnx": {"latency_ms": {"acoustic": 120.0, "multimodal": 80.0, "total": 200.0}},
            }

            with mock.patch.object(P, "transcribe", side_effect=fake_tr), \
                 mock.patch.object(L, "evaluate_speaking_local", return_value=fake_local_result):
                cfg_local = {**server.DEFAULTS, "speaking_engine": "local_onnx"}
                res_local = server.mark_speaking("What do you read?", wav_name, cfg_local, lambda s: None)
                self.assertEqual(res_local["raw"]["LR"], 7.4)
                self.assertEqual(len(asr_calls), 1)
                self.assertNotIn("comparison", res_local)
        finally:
            wav_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
