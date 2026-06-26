import base64
from dataclasses import dataclass
from typing import AsyncGenerator, Optional

import aiohttp
from loguru import logger

from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.tts_service import TTSService

DEFAULT_SAMPLE_RATE = 24000


@dataclass
class XTTSVLLMConditioning:
    """Precomputed XTTSv2 voice-cloning conditioning, reusable across requests."""

    gpt_cond_latent_b64: str
    speaker_embeddings_b64: str


class XTTSVLLMTTSService(TTSService):
    """Pipecat TTS service for the XTTSv2-vLLM streaming server.

    Streams PCM audio from POST /v1/audio/speech. Voice-cloning conditioning is
    computed once via POST /v1/tts/conditioning and cached for the service's life.
    """

    def __init__(
        self,
        *,
        base_url: str,
        reference_audio: Optional[bytes] = None,
        conditioning: Optional[XTTSVLLMConditioning] = None,
        language: str = "en",
        chunk_size: int = 20,
        speed: float = 1.0,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        aiohttp_session: Optional[aiohttp.ClientSession] = None,
        **kwargs,
    ):
        super().__init__(sample_rate=sample_rate, **kwargs)
        if reference_audio is None and conditioning is None:
            raise ValueError(
                "Provide either reference_audio (bytes) or precomputed conditioning"
            )
        self._base_url = base_url.rstrip("/")
        self._reference_audio = reference_audio
        self._conditioning = conditioning
        self._language = language
        self._chunk_size = chunk_size
        self._speed = speed
        self._session = aiohttp_session
        self._own_session = aiohttp_session is None

    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame | None, None]:
        # Placeholder — implemented in Task 3. Required here because TTSService
        # declares run_tts as @abstractmethod; without it Python refuses instantiation.
        raise NotImplementedError("run_tts will be implemented in Task 3")
        yield  # pragma: no cover — makes this an async generator as the base requires

    async def _ensure_conditioning(self) -> None:
        if self._conditioning is not None:
            return
        speaker_b64 = base64.b64encode(self._reference_audio).decode("utf-8")
        async with self._session.post(
            f"{self._base_url}/v1/tts/conditioning",
            json={"speaker_files": [speaker_b64]},
        ) as resp:
            resp.raise_for_status()
            data = await resp.json()
        self._conditioning = XTTSVLLMConditioning(
            gpt_cond_latent_b64=data["gpt_cond_latent_b64"],
            speaker_embeddings_b64=data["speaker_embeddings_b64"],
        )
