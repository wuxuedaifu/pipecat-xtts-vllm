import base64
from dataclasses import dataclass
from typing import AsyncGenerator, Optional

import aiohttp
from loguru import logger

from pipecat.frames.frames import EndFrame, ErrorFrame, Frame, StartFrame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService

DEFAULT_SAMPLE_RATE = 24000


@dataclass
class XTTSVLLMConditioning:
    """Precomputed XTTSv2 voice-cloning conditioning, reusable across requests."""

    gpt_cond_latent_b64: str
    speaker_embeddings_b64: str


class XTTSVLLMTTSSettings(TTSSettings):
    """Store-mode settings for XTTSVLLMTTSService (model/voice/language)."""

    pass


class XTTSVLLMTTSService(TTSService):
    """Pipecat TTS service for the XTTSv2-vLLM streaming server.

    Streams PCM audio from POST /v1/audio/speech. Voice-cloning conditioning is
    computed once via POST /v1/tts/conditioning and cached for the service's life.
    """

    Settings = XTTSVLLMTTSSettings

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
        # Initialize complete store-mode settings so the base class validation
        # passes (model/voice/language must be real values, not NOT_GIVEN). We
        # don't use OpenAI-style voice names (voice cloning is driven by
        # reference_audio/conditioning), so voice is None.
        default_settings = self.Settings(model="xtts", voice=None, language=language)
        super().__init__(
            sample_rate=sample_rate, settings=default_settings, **kwargs
        )
        # TTSService stores sample_rate as _init_sample_rate and only copies it to
        # _sample_rate (the backing field for the sample_rate property) inside start().
        # Set it here so run_tts can use self.sample_rate before start() is called
        # (e.g. in unit tests that call run_tts directly without a pipeline).
        self._sample_rate = sample_rate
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

    async def start(self, frame: StartFrame) -> None:
        """Open the aiohttp session and pre-compute voice-cloning conditioning."""
        await super().start(frame)
        if self._session is None:
            self._session = aiohttp.ClientSession()
        # Best-effort: pipecat's _start() logs/swallows start() exceptions; run_tts re-runs _ensure_conditioning and surfaces failures as ErrorFrame.
        await self._ensure_conditioning()

    async def stop(self, frame: EndFrame) -> None:
        """Close the owned aiohttp session, if any."""
        await super().stop(frame)
        if self._own_session and self._session is not None:
            await self._session.close()
            self._session = None

    async def run_tts(
        self, text: str, context_id: str
    ) -> AsyncGenerator[Frame | None, None]:
        """Stream synthesized PCM audio frames for the given text via the XTTSv2-vLLM server."""
        try:
            await self._ensure_conditioning()
            payload = {
                "model": "xtts",
                "input": text,
                "response_format": "pcm",
                "stream": True,
                "chunk_size": self._chunk_size,
                "language": self._language,
                "speed": self._speed,
                "gpt_cond_latent_b64": self._conditioning.gpt_cond_latent_b64,
                "speaker_embeddings_b64": self._conditioning.speaker_embeddings_b64,
            }
            await self.start_ttfb_metrics()
            async with self._session.post(
                f"{self._base_url}/v1/audio/speech", json=payload
            ) as resp:
                if resp.status != 200:
                    body = await resp.text()
                    yield ErrorFrame(
                        f"XTTS-vLLM speech error {resp.status}: {body}"
                    )
                    return
                await self.start_tts_usage_metrics(text)
                async for chunk in resp.content.iter_any():
                    if chunk:
                        await self.stop_ttfb_metrics()
                        yield TTSAudioRawFrame(
                            chunk, self.sample_rate, 1, context_id=context_id
                        )
        except Exception as exc:  # noqa: BLE001 - surface as a pipeline frame
            logger.exception("XTTS-vLLM TTS request failed")
            yield ErrorFrame(f"XTTS-vLLM request failed: {exc}")

    async def _ensure_conditioning(self) -> None:
        """Compute and cache voice-cloning conditioning from reference_audio if not already set."""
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
