# Changelog

## 0.1.1 - 2026-06-26

- Docs: document XTTSv2's 17 supported languages in the README.
- `XTTSVLLMTTSService` now initializes complete `TTSSettings` (model/voice/language),
  silencing the base-class store-mode validation warning.

## 0.1.0 - 2026-06-26

- Initial release: `XTTSVLLMTTSService` streaming TTS client with cached
  voice-cloning conditioning for the XTTSv2-vLLM streaming server.
