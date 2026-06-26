# Foundational example — `xtts_vllm_say_one_thing.py`

Minimal end-to-end smoke test for `pipecat-xtts-vllm`.  
Constructs a single-stage Pipecat pipeline (`XTTSVLLMTTSService → WavFileSink`),
synthesises one sentence, and saves the result to `output.wav`.

> **Note:** This script doubles as the manual integration smoke test described
> in Task 7.  Do **not** run it without a live server.

---

## Prerequisites

### 1. Start the XTTSv2 vLLM streaming server

Clone and follow the setup instructions at:

```
https://github.com/wuxuedaifu/xttsv2-vllm-streaming-server
```

The server must be reachable at the URL you set in `XTTS_VLLM_BASE_URL` (default: `http://localhost:8000`).

### 2. Prepare a reference audio clip

The server performs zero-shot voice cloning: it needs a short (~6 second)
sample of the target voice as a WAV file.

---

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `XTTS_VLLM_BASE_URL` | yes | Base URL of the running xttsv2-vllm-streaming-server, e.g. `http://localhost:8000` |
| `XTTS_VLLM_REFERENCE_AUDIO` | yes | Absolute path to a ~6-second reference WAV file used for voice cloning |

---

## Run

```bash
# From repo root (venv must be active)
export XTTS_VLLM_BASE_URL=http://localhost:8000
export XTTS_VLLM_REFERENCE_AUDIO=/path/to/reference.wav

python examples/foundational/xtts_vllm_say_one_thing.py
```

On success the script prints something like:

```
Wrote 96000 bytes of audio to output.wav
Done. Audio saved to output.wav
```

and `output.wav` (mono 16-bit PCM, 24 kHz) appears in the current directory.

---

## Transport note

`LocalAudioTransport` (pipecat-ai[local]) requires PyAudio/PortAudio which may
not be present in every environment.  This example uses a lightweight
`WavFileSink` processor instead, so it runs headlessly without system audio
drivers.  If you have `pipecat-ai[local]` installed, you can replace
`WavFileSink` with `LocalAudioTransport` for live speaker output.
