import aiohttp
import pytest
from aioresponses import aioresponses

from pipecat_xtts_vllm import XTTSVLLMConditioning, XTTSVLLMTTSService


def test_init_requires_reference_or_conditioning():
    with pytest.raises(ValueError):
        XTTSVLLMTTSService(base_url="http://server")


@pytest.mark.asyncio
async def test_ensure_conditioning_calls_endpoint_once():
    svc = XTTSVLLMTTSService(base_url="http://server/", reference_audio=b"ref-audio")
    svc._session = aiohttp.ClientSession()
    try:
        with aioresponses() as m:
            m.post(
                "http://server/v1/tts/conditioning",
                payload={"gpt_cond_latent_b64": "g", "speaker_embeddings_b64": "s"},
            )
            await svc._ensure_conditioning()
            await svc._ensure_conditioning()  # second call must NOT re-request
        assert svc._conditioning.gpt_cond_latent_b64 == "g"
        assert svc._conditioning.speaker_embeddings_b64 == "s"
    finally:
        await svc._session.close()


@pytest.mark.asyncio
async def test_ensure_conditioning_noop_when_preprovided():
    cond = XTTSVLLMConditioning("g", "s")
    svc = XTTSVLLMTTSService(base_url="http://server", conditioning=cond)
    svc._session = aiohttp.ClientSession()
    try:
        await svc._ensure_conditioning()  # no HTTP mock => must not call out
        assert svc._conditioning is cond
    finally:
        await svc._session.close()
