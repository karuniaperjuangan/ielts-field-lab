"""Self-check on the real models, using the Mac's built-in voice as a known speaker."""
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge
import server
import speech

RIGHT = "I think the weather is very nice today, so we should visit the river with three other friends."
WRONG = "I sink the wezzer is berry nice today, so we should bisit the liver with tree uzzer friends."
ESSAY = ("Some people thinks that car is bad for city. I am agree with this because car make many pollution. "
         "In my city there is many car and the air is not good. Government should make more bus and train.")


def report(ok, text):
    print(("PASS  " if ok else "FAIL  ") + text, flush=True)
    return ok


def main():
    cfg, results = server.settings(), []
    print("Loading speech models. The first time downloads about 2.3 GB.", flush=True)
    with tempfile.TemporaryDirectory() as d:
        phones, score = speech.PhoneModel(), {}
        for name, text in (("right", RIGHT), ("wrong", WRONG)):
            aiff, wav = f"{d}/{name}.aiff", f"{d}/{name}.wav"
            subprocess.run(["say", "-v", "Samantha", "-o", aiff, text], check=True)
            speech.to_wav16(aiff, wav)
            audio = speech.read_wav(wav)
            if name == "right":
                heard = " ".join(c["text"] for c in speech.transcribe(audio, cfg["asr"]))
                got, want = set(judge.words(heard.lower())), set(judge.words(RIGHT.lower()))
                results.append(report(len(got & want) / len(want) > 0.85, f"Transcript: {heard}"))
            # Both clips are scored against the correct sentence.
            words, _ = speech.analyse_chunks(audio, [{"text": RIGHT, "start": 0, "end": len(audio) / speech.SR}], phones)
            q = [p["q"] for w in words for p in w["phones"]]
            score[name] = sum(q) / len(q)
            if name == "wrong":
                print("      Unclear words found:", ", ".join(w["text"] for w in words if (w["score"] or 1) < 0.6))
        del phones
        speech.free_memory()
    results.append(report(score["right"] > 0.8, f"Clear speech scores {score['right']:.0%} (should be above 80%)"))
    results.append(report(score["right"] - score["wrong"] > 0.08,
                          f"Mispronounced speech scores lower: {score['wrong']:.0%}"))
    problem = server.health()
    if problem:
        results.append(report(False, problem))
    else:
        r = judge.judge(cfg, "task2", "Cars should be banned from city centres. Do you agree?", ESSAY,
                        facts={"minimum_words": 250}, progress=lambda s: print("     ", s, flush=True))
        avg = sum(r["raw"].values()) / 4
        results.append(report(2 <= avg <= 5, f"A short, weak essay gets band {avg:.1f} (should be 2 to 5)"))
    print("\nEverything works." if all(results) else "\nSomething failed. Send this text to Claude to fix it.")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
