from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class TtsAudio:
    """Audio ready for playback."""

    sample_rate: int
    audio_f32: np.ndarray  # shape (n,), float32 in [-1, 1]


def _default_voice_dir() -> Path:
    """Cross-platform cache dir inside the repo (portable).

    You can change this later to XDG cache dir if you prefer.
    """

    return Path(".cache") / "piper-voices"


def ensure_voice(voice: str, voice_dir: Optional[Path] = None, force: bool = False) -> Tuple[Path, Path]:
    """Ensure Piper voice model/config exist locally.

    Returns: (onnx_path, json_path)
    """

    from piper.download_voices import download_voice

    voice_dir = voice_dir or _default_voice_dir()
    voice_dir.mkdir(parents=True, exist_ok=True)

    # Download creates <voice>.onnx and <voice>.onnx.json
    download_voice(voice=voice, download_dir=voice_dir, force_redownload=force)

    onnx_path = voice_dir / f"{voice}.onnx"
    json_path = voice_dir / f"{voice}.onnx.json"

    if not onnx_path.exists() or not json_path.exists():
        raise FileNotFoundError(f"Voice download did not create expected files: {onnx_path} / {json_path}")

    return onnx_path, json_path


class PiperTts:
    """Portable, offline TTS using Piper (ONNX).

    This does NOT depend on OS-specific TTS utilities, so it can run on Linux/Fluxbox too.
    """

    def __init__(
        self,
        voice: str = "en_US-lessac-medium",
        voice_dir: Optional[Path] = None,
        use_cuda: bool = False,
    ) -> None:
        self.voice = voice
        self.voice_dir = voice_dir
        self.use_cuda = use_cuda

        self._voice = None

    def _load(self) -> None:
        if self._voice is not None:
            return

        from piper.voice import PiperVoice

        onnx_path, json_path = ensure_voice(self.voice, self.voice_dir)
        self._voice = PiperVoice.load(onnx_path, config_path=json_path, use_cuda=self.use_cuda)

    def synthesize(self, text: str) -> TtsAudio:
        self._load()

        # Piper yields AudioChunk objects; we concatenate int16 PCM and convert to float32.
        chunks = list(self._voice.synthesize(text))
        if not chunks:
            return TtsAudio(sample_rate=22050, audio_f32=np.zeros((0,), dtype=np.float32))

        sample_rate = chunks[0].sample_rate
        audio_i16 = np.concatenate([c.audio_int16_array for c in chunks]).astype(np.int16)
        audio_f32 = (audio_i16.astype(np.float32)) / 32768.0

        return TtsAudio(sample_rate=sample_rate, audio_f32=audio_f32)


def play_audio(audio: TtsAudio) -> None:
    """Play audio on the default output device."""

    import sounddevice as sd

    if audio.audio_f32.size == 0:
        return

    sd.play(audio.audio_f32, audio.sample_rate)
    sd.wait()
