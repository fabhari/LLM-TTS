# llm-tts-stt

This repo now contains a **local/offline real-time Speech-to-Text (STT) app** for macOS.

## What you get
- Offline microphone capture
- WebRTC VAD (detects speech vs silence)
- Multilingual transcription using **Whisper** via **faster-whisper**

## Prereqs
- macOS + Python 3.9+ (Apple Silicon recommended)
- Homebrew

Install PortAudio (needed for mic capture):
```bash
brew install portaudio
```

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

## Run (real-time mic → transcript)
First run notes:
- macOS may prompt for **Microphone permission** (allow it for your Terminal/Python).
- The first time you run a model, it will be **downloaded from Hugging Face** and cached locally.

```bash
source .venv/bin/activate
python -m stt_agent.main listen --model small
```

CLI help:
```bash
python -m stt_agent.main listen --help
```

## Making it more responsive (lower latency)
**Bigger models are usually slower.** For responsiveness, try smaller models and shorter silence thresholds.

Recommended “fast” settings:
```bash
source .venv/bin/activate
python -m stt_agent.main listen --model base --end-silence-ms 250 --start-padding-ms 120 --trigger-ratio 0.5
```
If it triggers too easily on noise, increase filtering:
```bash
python -m stt_agent.main listen --vad-aggressiveness 3 --trigger-ratio 0.7
```

Optional flags:
- `--model tiny|base|small|medium|large-v3|large-v3-turbo` (bigger = more accurate, slower)
- `--compute-type int8` (fastest) or `--compute-type float16` (try if you want a bit more accuracy)
- `--end-silence-ms` lower = finalizes sooner
- `--start-padding-ms` lower = triggers sooner
- `--trigger-ratio` lower = triggers sooner but can false-trigger
- `--frame-ms 10` can feel faster but may be less stable in noisy environments

## Text-to-Speech (portable, offline)
This uses **Piper TTS** (ONNX) so it runs on macOS and Linux without OS-specific speech utilities.

```bash
source .venv/bin/activate
python -m stt_agent.main speak "Hello! This is offline text to speech." --voice en_US-lessac-medium
```

Notes:
- The first run downloads the voice model into `.cache/piper-voices/`.
- You can change the voice by passing `--voice <language>-<name>-<quality>`.

## List audio devices (if you need to choose the mic)
```bash
source .venv/bin/activate
python -m stt_agent.main devices
```
Then pass `--device-index <n>`.
