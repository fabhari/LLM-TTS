from __future__ import annotations

import time
from typing import Optional

import typer
from rich.console import Console
from rich.text import Text

from stt_agent.audio_vad import MicrophoneStream, VadConfig, VadSegmenter
from stt_agent.transcribe import Transcriber
from stt_agent.tts import PiperTts, play_audio

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


@app.command()
def devices() -> None:
    """List available audio devices."""

    try:
        import sounddevice as sd

        console.print(sd.query_devices())
        console.print(f"Default devices: {sd.default.device}")
    except Exception as e:  # noqa: BLE001
        console.print(f"Failed to query devices: {e}")


@app.command()
def speak(
    text: str = typer.Argument(..., help="Text to synthesize to speech."),
    voice: str = typer.Option("en_US-lessac-medium", help="Piper voice, e.g. en_US-lessac-medium"),
) -> None:
    """Offline TTS (portable) using Piper."""

    tts = PiperTts(voice=voice)
    audio = tts.synthesize(text)
    play_audio(audio)


@app.command()
def listen(
    model: str = typer.Option("small", help="Whisper model: tiny|base|small|medium|large-v3|large-v3-turbo"),
    compute_type: str = typer.Option("int8", help="Compute type for faster-whisper (e.g., int8, float16)."),
    device_index: Optional[int] = typer.Option(None, help="Sounddevice input device index (optional)."),
    vad_aggressiveness: int = typer.Option(2, min=0, max=3, help="0..3, higher filters more non-speech."),
    frame_ms: int = typer.Option(20, help="VAD frame size in ms (10/20/30). Lower can feel faster."),
    start_padding_ms: int = typer.Option(200, help="How much audio (ms) before speech trigger to keep."),
    end_silence_ms: int = typer.Option(500, help="Silence (ms) that ends an utterance. Lower = more responsive."),
    trigger_ratio: float = typer.Option(0.6, help="0..1: fraction of voiced frames needed to trigger speech start."),
) -> None:
    """Listen on your microphone and print offline multilingual transcripts."""

    cfg = VadConfig(
        aggressiveness=vad_aggressiveness,
        frame_ms=frame_ms,
        start_padding_ms=start_padding_ms,
        end_silence_ms=end_silence_ms,
        trigger_ratio=trigger_ratio,
    )
    segmenter = VadSegmenter(cfg)
    transcriber = Transcriber(model=model, device="cpu", compute_type=compute_type)

    console.print(
        Text(
            "Listening… (Ctrl+C to stop)\n"
            "Tip: speak, pause briefly to finalize an utterance.\n",
            style="bold green",
        )
    )

    try:
        with MicrophoneStream(device=device_index, sample_rate=cfg.sample_rate, frame_ms=cfg.frame_ms) as mic:
            for i, utterance in enumerate(segmenter.segment(mic.frames()), start=1):
                t0 = time.time()
                result = transcriber.transcribe_pcm16(utterance, sample_rate=cfg.sample_rate)
                dt = time.time() - t0
                if result.text:
                    lang = f" [{result.language}]" if result.language else ""
                    console.print(Text(f"{i:04d}{lang} ({dt:.2f}s): ", style="cyan") + Text(result.text))
    except KeyboardInterrupt:
        console.print("\nStopped.")


if __name__ == "__main__":
    app()
