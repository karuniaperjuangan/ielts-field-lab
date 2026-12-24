# IELTS Coach

A local web app that scores IELTS Listening, Reading, Writing and Speaking practice and tracks your progress.
It runs on your Mac. Scores, recordings and feedback stay in the `data/` folder.

The bands are practice estimates. This is not an official IELTS product.

## What you get
- **Dashboard:** your latest band per skill, the overall band, your target and a history chart.
- **Listening and Reading:** marking against an answer key, with mistakes explained and grouped by question type.
- **Writing:** a band for each criterion, quoted mistakes with corrections, and next steps.
- **Speaking:** Parts 1 to 3 with several recordings each, bands per part and overall, a clickable transcript,
  unclear sounds and fluency measurements.
- **Accuracy:** compare the app with real examiner bands and correct its later scores.

## Requirements
- A Mac with an M-series chip. 16 GB of memory is recommended.
- Python 3.11, 3.12 or 3.13 (`brew install python@3.12`).
- About 3 GB of free disk space for packages and speech models.
- Internet for the first run, to download packages and models.
- For Writing and Speaking bands, a scoring model. See [Choose a scoring model](#choose-a-scoring-model).

## Start

    git clone https://github.com/kaylaque/ielts-field-lab.git
    cd ielts-field-lab
    bash start.sh

The first run installs the packages. The app then opens at http://127.0.0.1:8321. Press Ctrl+C to stop it.
The speech models download the first time you score a recording. After an update, restart the app.

Listening and Reading work straight away. Writing and Speaking need a scoring model.

## Choose a scoring model
The scoring model marks Writing, and Speaking fluency, vocabulary and grammar.

### Online model (needed for real scores)
1. Copy `.env.example` to `.env` and add your key.
2. Restart the app.
3. In **Settings**, choose **Online (OpenAI-compatible)**, then enter the model name and the address
   (the part before `/chat/completions`).

Your text and transcripts are sent to that service. Recordings stay on your Mac.

### Local ONNX service (for testing the setup)

    bash start.sh prepare-onnx    # once: installs ONNX Runtime, downloads and exports a tiny model
    bash start.sh onnx            # keep this running, and start the app in a second Terminal

The bundled model, `sshleifer/tiny-gpt2`, only proves that the service works. It cannot mark: Writing and Speaking
tests end in an error, not a band.

You can serve another Optimum-compatible causal language model export with its tokenizer:

    .venv/bin/python app/onnx_service.py --model-dir <folder>

The app currently asks the local service for at most 128 new tokens (the service accepts up to 256). That is too
short for a full marking reply, so raise both limits in `app/judge.py` and `app/onnx_service.py` before you rely
on a local model. The local service handles text only, so it cannot read a Task 1 chart image.

## Add a test
Open **Add test** and choose a skill.

| Skill | What to add |
|---|---|
| Listening, Reading | Your answers and the answer key, one per line |
| Writing | The question and your text for Task 1, Task 2 or both. A chart image is optional for Task 1 |
| Speaking | Under Part 1, 2 or 3, a recording for each question. Record in the browser or choose audio files |

In the answer key, use ` / ` between accepted answers, `( )` for optional words and `{ }` for answers in any order.

For Speaking, **Choose audio files** fills the empty questions in file-name order. Recordings should contain only
your voice. If marking fails, the test shows an error and no results, including pronunciation.

To add many items at once, import a CSV file. See [examples/README.md](examples/README.md).
A CSV speaking row holds one recording.

## How each skill is scored
| Skill | Method |
|---|---|
| Listening, Reading | Answer key and the published conversion table. No AI |
| Writing | The scoring model marks each criterion three times, and the app averages the marks |
| Speaking: fluency, vocabulary, grammar | The scoring model, from the transcript plus measured pauses and speed |
| Speaking: pronunciation | A speech model compares each sound you made with the expected US and UK sounds |

With several Speaking parts, each part is marked separately. The overall band for each criterion is the average
of the parts, weighted by recording length.

The marking guide is in `guidelines/`. The app reads the `.md` files, and you can edit them. The `.csv` files are
reference copies of the Speaking descriptors and are not read. After you edit the guide, mark your examiner-scored
samples again. The overall rounding rules are in [guidelines/scoring.md](guidelines/scoring.md).

## Make it accurate
Open the **Accuracy** tab and import samples with real examiner bands. The app marks them without seeing those
bands, shows its average error, and corrects its later scores from 5 samples per type. Aim for 20 or more.

## Limits
- Writing and Speaking bands are unchecked estimates until you compare them in the Accuracy tab.
- The curve from sound accuracy to pronunciation band is a starting guess, not an IELTS table.
- The pronunciation model can report the British vowel in "lot" or "not" as a mistake, even from a native speaker.
- It can also miss real mistakes. Check flagged sounds by ear.
- Speech recognition can write the word you meant rather than the sound you made.
- Word stress and rhythm are not scored directly. Only sounds, pauses and pitch movement are.

## Models

| Purpose | Model | Download |
|---|---|---|
| Transcript | `moona3k/mlx-qwen3-asr-0.6b-8bit` (a 1.7B option is in Settings) | about 800 MB |
| Pronunciation | [`kaylazima/xlsr-english-01-c22-wide-kd-gptq-int4-onnx`](https://huggingface.co/kaylazima/xlsr-english-01-c22-wide-kd-gptq-int4-onnx), AGPL-3.0 | about 180 MB |
| Local test service | `sshleifer/tiny-gpt2` | under 10 MB |

The models are not part of this repository. Each has its own license.

## Your data
- `data/` holds the database and recordings. Back it up.
- Deleting a test in the app also deletes its recordings.
- `.gitignore` excludes `data/`, `draft_data/`, `.env`, audio files and models. Keep personal files in those places.
- The app and the local service accept connections from your Mac only.

## Development

    .venv/bin/python -m unittest discover tests    # no model downloads needed
    bash start.sh check                            # real speech and scoring models

`start.sh check` also needs a scoring model that can really mark.

| Path | Contents |
|---|---|
| `app/server.py` | Web server, database, job queue and API |
| `app/judge.py` | Prompts and scoring model calls |
| `app/speech.py` | Transcript, pronunciation, fluency and pitch |
| `app/scoring.py` | Band tables, answer marking and calibration |
| `app/onnx_service.py` | Local ONNX text service, port 8322 |
| `app/index.html` | The whole web page |
| `app/check.py` | Self-check on real models |
| `guidelines/` | Marking guide |
| `tests/` | Automated tests |

Set `PORT` to change the app's port and `IELTS_DATA` to use another data folder.

### Add a Speaking test from a script
Upload each 16 kHz mono WAV file with `POST /api/files`, which returns `{"name": ...}`. Then send
`POST /api/tests`:

```json
{"skill": "speaking", "title": "Mock 1", "input": {"parts": [
  {"part": 1, "question": "Do you work or study?", "audio": "<name>"},
  {"part": 3, "question": "How has shopping changed?", "audio": "<name>"}
]}}
```

## License
This project has two licenses. Which one applies depends on the pronunciation model you use.

| How you use it | License |
|---|---|
| With `kaylazima/xlsr-english-01-c22-wide-kd-gptq-int4-onnx` (the default) | [GNU AGPL-3.0](LICENSE-AGPL-3.0), for the app together with the model |
| With a different model that does not require AGPL | [MIT](LICENSE) |

The app uses the AGPL model unless you replace it: change `PHONE_MODEL`, `PHONE_REVISION` and `PHONE_FILE` in
`app/speech.py`, and check the new model's labels and license. Under AGPL-3.0, if you share the app or let others
use a modified version over a network, you must offer them its source.

Other downloaded models have their own licenses. Neither license here covers the IELTS band descriptor wording
in `guidelines/`, which belongs to the IELTS partners.
