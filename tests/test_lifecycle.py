"""Tests for XTTSVLLMTTSService session lifecycle (start / stop).

Why we inject a TaskManager
-----------------------------
``TTSService.start()`` calls ``_create_audio_context_task()``, which reaches
``self.create_task()``, which reads ``self.task_manager``.  That property
raises if ``_task_manager`` is None (it is normally wired by
``FrameProcessor.setup()`` inside a running pipeline).  There is no lightweight
way to call the full ``setup()`` chain from a unit test, so we directly wire a
``TaskManager`` onto the service before calling ``start()``.  This is the *only*
piece of pipeline machinery we stub out; everything else (``StartFrame``,
``EndFrame``, ``AIService.start``, ``TTSService.start``) runs for real.
"""

import asyncio

import aiohttp
import pytest

from pipecat.frames.frames import EndFrame, StartFrame
from pipecat.utils.asyncio.task_manager import TaskManager, TaskManagerParams

from pipecat_xtts_vllm import XTTSVLLMConditioning, XTTSVLLMTTSService


def _wire_task_manager(svc: XTTSVLLMTTSService) -> None:
    """Inject a real TaskManager so start()/stop() can create asyncio tasks."""
    tm = TaskManager()
    tm.setup(TaskManagerParams(loop=asyncio.get_event_loop()))
    svc._task_manager = tm


@pytest.mark.asyncio
async def test_start_opens_owned_session_and_stop_closes_it():
    svc = XTTSVLLMTTSService(
        base_url="http://server",
        conditioning=XTTSVLLMConditioning("g", "s"),
    )
    _wire_task_manager(svc)

    await svc.start(StartFrame())
    assert isinstance(svc._session, aiohttp.ClientSession)
    assert svc._session.closed is False

    await svc.stop(EndFrame())
    assert svc._session is None


@pytest.mark.asyncio
async def test_injected_session_not_closed_on_stop():
    session = aiohttp.ClientSession()
    svc = XTTSVLLMTTSService(
        base_url="http://server",
        conditioning=XTTSVLLMConditioning("g", "s"),
        aiohttp_session=session,
    )
    _wire_task_manager(svc)

    # stop() without a preceding start() — the audio context task doesn't
    # exist yet, so TTSService.stop() has nothing to cancel.  Our override
    # must only close the session when self._own_session is True.
    await svc.stop(EndFrame())
    assert session.closed is False
    await session.close()
