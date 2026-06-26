import aiohttp
import pytest
from aioresponses import aioresponses

from pipecat.frames.frames import ErrorFrame, TTSAudioRawFrame
from pipecat_xtts_vllm import XTTSVLLMConditioning, XTTSVLLMTTSService


def _make_service():
    svc = XTTSVLLMTTSService(
        base_url="http://server",
        conditioning=XTTSVLLMConditioning("g", "s"),
        sample_rate=24000,
    )
    svc._session = aiohttp.ClientSession()
    return svc


@pytest.mark.asyncio
async def test_run_tts_yields_audio_frames():
    svc = _make_service()
    try:
        with aioresponses() as m:
            m.post("http://server/v1/audio/speech", body=b"PCM-BYTES", status=200)
            frames = [f async for f in svc.run_tts("hello", "ctx-1")]
    finally:
        await svc._session.close()
    audio = [f for f in frames if isinstance(f, TTSAudioRawFrame)]
    assert audio, "expected at least one audio frame"
    assert b"".join(f.audio for f in audio) == b"PCM-BYTES"
    assert audio[0].sample_rate == 24000
    assert audio[0].num_channels == 1


@pytest.mark.asyncio
async def test_run_tts_error_status_yields_error_frame():
    svc = _make_service()
    try:
        with aioresponses() as m:
            m.post("http://server/v1/audio/speech", body="boom", status=500)
            frames = [f async for f in svc.run_tts("hello", "ctx-1")]
    finally:
        await svc._session.close()
    assert any(isinstance(f, ErrorFrame) for f in frames)
    assert not any(isinstance(f, TTSAudioRawFrame) for f in frames)


@pytest.mark.asyncio
async def test_run_tts_conditioning_failure_yields_error_frame():
    # Service with reference_audio (no precomputed conditioning) so run_tts
    # must call /v1/tts/conditioning, which fails here.
    svc = XTTSVLLMTTSService(
        base_url="http://server",
        reference_audio=b"ref-audio",
        sample_rate=24000,
    )
    svc._session = aiohttp.ClientSession()
    try:
        with aioresponses() as m:
            m.post("http://server/v1/tts/conditioning", status=500, body="boom")
            frames = [f async for f in svc.run_tts("hello", "ctx-1")]
    finally:
        await svc._session.close()
    assert any(isinstance(f, ErrorFrame) for f in frames)
    assert not any(isinstance(f, TTSAudioRawFrame) for f in frames)
