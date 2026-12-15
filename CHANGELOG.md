# Changelog

## Unreleased

### Added

- `GET /status`: whether llama-server is reachable, what the model is doing and for how long, how its last job
  went, how fast it was and when it last failed, as numbers and as sentences to say, with
  the primer's version.
- Questions about the model itself, such as "is the LLM busy?", are answered without it, so they're answered
  while it's busy or down.

### Fixed

- With llama-server down or still loading, a conversation is told so in words rather than ending in an error,
  and within 3 seconds if its machine is off. The routing check and requests without tools still get the error.

## 0.1.0 - 2026-12-15

The first version with a number. What came before it is listed by date.

### 2026-12-15

#### Added

- With `PRIMER_DISPATCHER` set, each conversation turn's last reply is posted to the dispatcher, with the
  question and the tools called, so it can log the local model's own answers.
- Each new question is given the notes the dispatcher recalls for it, waiting at most 300 ms. They're kept
  per question, so later requests give the model the same text and the prompt stays cached.

#### Fixed

- Turns from the dispatcher's routing check (`X-Route-Check: 1`) are no longer logged as conversations.

### 2026-12-08

The primer now puts Ollama's API in front of llama-server, instead of priming Ollama.

#### Added

- `PRIMER_KEEP_EXCHANGES` keeps that many of the latest requests and replies in `exchanges/`, for
  debugging. Off by default.
- Chat log lines report the new and cached prompt tokens.

#### Changed

- **Breaking:** Ollama's chat API is translated for llama-server, so Home Assistant keeps using its Ollama
  integration. `OLLAMA_UPSTREAM` is now `LLAMA_UPSTREAM` (port 8080 by default), and `last_prefix.json` is
  replaced by `last_request.json`. Images are refused.

#### Removed

- **Breaking:** Priming, keep-warm primes and history trimming, since llama-server caches prompts itself,
  and with them `PRIMER_MODELS`, `PRIMER_INTERVAL`, `PRIMER_HISTORY_TURNS` and `PRIMER_KEEP_HISTORY`.

#### Fixed

- An unreachable upstream gets a 502 and one warning line, rather than an unhandled error.
- Home Assistant hanging up before the answer arrives is logged as info, not as an error.

### 2026-11-23

#### Added

- The first version, priming Ollama's prompt cache for Home Assistant.
- Logging to the console, a rotating file, Loki and syslog, set in `logging.json`.