from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from faster_whisper import WhisperModel


@dataclass
class TranscriptionResult:
    text: str
    language: Optional[str] = None


class Transcriber:
    """Offline multilingual transcriber backed by faster-whisper."""

    def __init__(
        self,
        model: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        # Note: on Apple Silicon, CPU+int8 is a good default for real-time.
        self._model = WhisperModel(model, device=device, compute_type=compute_type)

    def transcribe_pcm16(
        self,
        audio_pcm16: bytes,
        sample_rate: int = 16000,
    ) -> TranscriptionResult:
        """Transcribe a single speech segment.

        audio_pcm16: little-endian signed 16-bit PCM, mono.
        """
        # Convert PCM16 bytes -> float32 waveform in [-1, 1]
        audio_i16 = np.frombuffer(audio_pcm16, dtype=np.int16)
        audio_f32 = (audio_i16.astype(np.float32)) / 32768.0

        segments, info = self._model.transcribe(
            audio_f32,
            beam_size=1,
            vad_filter=False,
            language=None,  # auto-detect
            condition_on_previous_text=False,
            temperature=0.0,
            word_timestamps=False,
        )

        text_parts = []
        for seg in segments:
            if seg.text:
                text_parts.append(seg.text.strip())

        return TranscriptionResult(text=" ".join(text_parts).strip(), language=getattr(info, "language", None))
