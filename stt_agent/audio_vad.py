from __future__ import annotations

import collections
import queue
import time
from dataclasses import dataclass
from typing import Deque, Iterable, Iterator, Optional

import numpy as np
import sounddevice as sd
import webrtcvad


@dataclass(frozen=True)
class VadConfig:
    sample_rate: int = 16000
    frame_ms: int = 20  # 10, 20, or 30 for webrtcvad; 20ms tends to feel snappier
    aggressiveness: int = 2  # 0..3 (higher = more filtering)
    start_padding_ms: int = 200
    end_silence_ms: int = 500
    trigger_ratio: float = 0.6  # fraction of recent frames that must be voiced to trigger


class MicrophoneStream:
    """Mic capture that yields 16kHz mono PCM16 frames."""

    def __init__(
        self,
        device: Optional[int] = None,
        sample_rate: int = 16000,
        frame_ms: int = 20,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.frame_samples = int(sample_rate * frame_ms / 1000)
        self.device = device

        self._q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=100)
        self._stream: Optional[sd.InputStream] = None

    def __enter__(self) -> "MicrophoneStream":
        def callback(indata: np.ndarray, frames: int, time_info, status) -> None:  # noqa: ANN001
            if status:
                # Drop status prints to keep UI clean.
                pass
            # indata shape: (frames, channels)
            mono = indata[:, 0].copy()
            try:
                self._q.put_nowait(mono)
            except queue.Full:
                # If consumer is slower, drop audio rather than blocking.
                pass

        self._stream = sd.InputStream(
            device=self.device,
            channels=1,
            samplerate=self.sample_rate,
            dtype="float32",
            blocksize=self.frame_samples,
            callback=callback,
        )
        self._stream.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: ANN001
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def frames(self) -> Iterator[bytes]:
        """Yield raw PCM16 frames."""
        while True:
            data = self._q.get()
            # float32 [-1,1] -> int16
            pcm16 = np.clip(data, -1.0, 1.0)
            pcm16 = (pcm16 * 32767.0).astype(np.int16)
            yield pcm16.tobytes()


class VadSegmenter:
    """Segments PCM frames into utterances using WebRTC VAD."""

    def __init__(self, cfg: VadConfig) -> None:
        self.cfg = cfg
        self.vad = webrtcvad.Vad(cfg.aggressiveness)

        self.frame_bytes = int(cfg.sample_rate * (cfg.frame_ms / 1000.0) * 2)  # 16-bit
        self.start_frames = max(1, int(cfg.start_padding_ms / cfg.frame_ms))
        self.end_frames = max(1, int(cfg.end_silence_ms / cfg.frame_ms))

    def segment(self, frames: Iterable[bytes]) -> Iterator[bytes]:
        """Yield complete utterances as PCM16 bytes."""
        ring: Deque[tuple[bytes, bool]] = collections.deque(maxlen=self.start_frames)
        voiced: list[bytes] = []
        triggered = False
        silence_count = 0

        for frame in frames:
            if len(frame) != self.frame_bytes:
                # unexpected frame size; skip
                continue

            is_speech = self.vad.is_speech(frame, self.cfg.sample_rate)

            if not triggered:
                ring.append((frame, is_speech))
                num_voiced = sum(1 for _, speech in ring if speech)
                if num_voiced >= (self.cfg.trigger_ratio * ring.maxlen):
                    triggered = True
                    # include the padding frames
                    voiced.extend(f for f, _ in ring)
                    ring.clear()
            else:
                voiced.append(frame)
                if is_speech:
                    silence_count = 0
                else:
                    silence_count += 1
                    if silence_count >= self.end_frames:
                        triggered = False
                        silence_count = 0
                        utterance = b"".join(voiced)
                        voiced.clear()
                        if utterance:
                            yield utterance

        # flush
        if voiced:
            yield b"".join(voiced)
