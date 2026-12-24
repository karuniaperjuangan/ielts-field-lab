# IELTS Coach

Scores Listening, Reading, Writing and Speaking on your Mac and shows your progress.

## Start
Needs a Mac with an M-series chip and about 12 GB of free disk space. 16 GB of memory is recommended.

In Terminal, run:

    cd ~/Downloads/ielts-coach
    bash start.sh prepare-onnx    # once: installs ONNX Runtime, downloads and exports a tiny model
    bash start.sh onnx            # keep this running

Then, in a second Terminal:

    bash start.sh

If Python is missing, run `brew install python@3.12` first.

The bundled tiny model (`sshleifer/tiny-gpt2`) only tests the service. It cannot score Writing or Speaking:
those attempts end in an error, not a band. Use an online model, or your own model (below), to score them.

`start.sh check` tests the real speech and scoring models on your Mac. It needs a scoring model that can really mark.

## Use your own ONNX model
Run `.venv/bin/python app/onnx_service.py --model-dir <folder>`. The folder needs an Optimum-compatible
causal language model ONNX export and its tokenizer. The local service handles text only.

## How each skill is scored
| Skill | Method |
|---|---|
| Listening, Reading | Answer key and the published conversion table. No AI. |
| Writing | The scoring model marks each criterion from `guidelines/`, three times, and the app averages the marks. |
| Speaking: fluency, vocabulary, grammar | Same model, from the Qwen3-ASR transcript plus measured pauses and speed. |
| Speaking: pronunciation | An int4 XLS-R model (ONNX Runtime, [AGPL-3.0](https://huggingface.co/kaylazima/xlsr-english-01-c22-wide-kd-gptq-int4-onnx)) compares every sound you made with the expected US and UK sounds. |

## Add a Speaking test
In **Add test**, choose Speaking. Under Part 1, 2 or 3, add each question with its own recording, or choose several
audio files at once. They fill the empty rows in file-name order. The result shows bands for each part and for all parts.

## Make it accurate
The Accuracy tab is the important part. Import samples with real examiner bands (`examples/README.md`).
The app marks them blind, shows its average error, and corrects its later scores from 5 samples per type.

## Limits
- Writing and Speaking bands are estimates until you have checked them in the Accuracy tab.
- The curve from sound accuracy to pronunciation band is a starting guess, not an IELTS table.
- Speech recognition can write the word you meant rather than the sound you made, or a different real word. Then a mispronunciation can be missed.
- Word stress and rhythm are not scored directly. Only sounds, pauses and pitch movement are.
- Recordings should contain only your voice, not the examiner's.

## Use an online model instead
In Settings choose "Online (OpenAI-compatible)" and put `JUDGE_API_KEY=...` in a file called `.env` in this folder.
Your text and transcripts then leave the Mac. Recordings do not.

OpenCode Go: address `https://opencode.ai/inference/go/openai/v1`, model IDs at https://opencode.ai/inference/go/v1/models.
Only models served on chat/completions work here. Go is designed for coding agents, so check its terms first.

## Files
`data/` holds your scores and recordings. Back it up. `guidelines/` is the marking guide, and you can edit it.
Tests: `.venv/bin/python -m unittest discover tests`
