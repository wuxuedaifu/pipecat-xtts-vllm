"""Minimal Pipecat example: synthesize one sentence with XTTSVLLMTTSService.

This example constructs a single-stage pipeline (TTS → WAV sink), queues one
TTSSpeakFrame, and writes the synthesised audio to ``output.wav`` in the
current directory.  It is intentionally minimal — no LLM, no transport daemon,
no room — so that the TTS integration can be validated in isolation.

It doubles as the manual integration smoke test run in Task 7; do NOT run it
now without a live server.

Prereqs:
  - xttsv2-vllm-streaming-server running and reachable at XTTS_VLLM_BASE_URL
    https://github.com/wuxuedaifu/xttsv2-vllm-streaming-server
  - A 6-second reference WAV at XTTS_VLLM_REFERENCE_AUDIO

Run:
  export XTTS_VLLM_BASE_URL=http://localhost:8000
  export XTTS_VLLM_REFERENCE_AUDIO=/path/to/reference.wav
  python xtts_vllm_say_one_thing.py

Transport note:
  LocalAudioTransport (pipecat-ai[local]) requires PyAudio/PortAudio.  To stay
  headless and dependency-free this example uses a lightweight WavFileSink
  processor instead: it collects TTSAudioRawFrame chunks and writes them as a
  standard WAV file when the pipeline ends.  Swap WavFileSink for
  LocalAudioTransport if you have pipecat-ai[local] installed and want live
  playback.
"""

import asyncio
import os
import wave
from dataclasses import dataclass, field
from pathlib import Path

from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    OutputAudioRawFrame,
    TTSSpeakFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.workers.runner import WorkerRunner

from pipecat_xtts_vllm import XTTSVLLMTTSService

# ---------------------------------------------------------------------------
# Headless audio sink: collects PCM chunks and writes a WAV on pipeline end.
# ---------------------------------------------------------------------------

OUTPUT_WAV = "output.wav"


@dataclass
class _AudioAccum:
    """Accumulates raw PCM bytes, sample rate, and channel count."""

    pcm: bytearray = field(default_factory=bytearray)
    sample_rate: int = 24000
    num_channels: int = 1


class WavFileSink(FrameProcessor):
    """Terminal FrameProcessor that writes received audio to a WAV file.

    Collects every OutputAudioRawFrame that flows downstream, then writes
    a mono 16-bit PCM WAV file when the pipeline finishes (EndFrame or
    CancelFrame).  All other frames are forwarded unchanged.

    Args:
        path: Destination WAV file path.
    """

    def __init__(self, path: str | Path = OUTPUT_WAV, **kwargs):
        super().__init__(**kwargs)
        self._path = Path(path)
        self._accum = _AudioAccum()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)

        if isinstance(frame, OutputAudioRawFrame) and direction is FrameDirection.DOWNSTREAM:
            # Keep track of the last-seen sample rate / channel count in case
            # it changes (it shouldn't for a single-voice TTS service).
            self._accum.sample_rate = frame.sample_rate
            self._accum.num_channels = frame.num_channels
            self._accum.pcm.extend(frame.audio)

        if isinstance(frame, (EndFrame, CancelFrame)):
            self._flush()

        await self.push_frame(frame, direction)

    def _flush(self) -> None:
        """Write accumulated PCM to disk as a WAV file."""
        if not self._accum.pcm:
            return
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(self._path), "wb") as wf:
            wf.setnchannels(self._accum.num_channels)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(self._accum.sample_rate)
            wf.writeframes(bytes(self._accum.pcm))
        print(f"Wrote {len(self._accum.pcm)} bytes of audio to {self._path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


async def main() -> None:
    base_url = os.environ["XTTS_VLLM_BASE_URL"]
    reference_audio = Path(os.environ["XTTS_VLLM_REFERENCE_AUDIO"]).read_bytes()

    tts = XTTSVLLMTTSService(
        base_url=base_url,
        reference_audio=reference_audio,
        language="en",
        sample_rate=24000,
    )

    sink = WavFileSink(OUTPUT_WAV)

    pipeline = Pipeline([tts, sink])

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_out_sample_rate=24000),
        # Disable the idle-timeout watchdog: a one-shot TTS example has no
        # ongoing user/bot speaking frames, so the default 300 s timer would
        # fire before synthesis completes on slow servers.
        idle_timeout_secs=None,
    )

    runner = WorkerRunner()
    await runner.add_workers(worker)

    async def say() -> None:
        await worker.queue_frames(
            [
                TTSSpeakFrame("Hello from the XTTSv2 vLLM streaming server."),
                EndFrame(),
            ]
        )

    # run() blocks until the worker finishes; say() queues frames concurrently.
    await asyncio.gather(runner.run(), say())

    print(f"Done. Audio saved to {OUTPUT_WAV}")


if __name__ == "__main__":
    asyncio.run(main())
