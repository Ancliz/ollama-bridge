# Ollama primer

A pass-through proxy between Home Assistant and Ollama that keeps `qwen3.5:4b`'s prompt cache warm.

qwen3.5 is a hybrid model, with recurrent layers and full attention on every fourth layer. Ollama can
only resume from the exact end of an earlier prompt, not from any shared prefix. Home Assistant's
prompt is about 4,400 tokens of tools and instructions followed by the question, so every new question
re-read all of it. After each final answer the primer sends the unchanging system turn on its own,
asking for one token. The next question then resumes from that point and reads only its own tokens.

| New question, model loaded | Prompt read | First token |
| --- | --- | --- |
| Without the primer | ~17 s | ~17.5 s |
| With it | ~0.3 s | ~0.36 s |

Every other request is forwarded untouched. A prime costs ~70 ms and runs after the answer has been
sent. The first question after Home Assistant's prompt changes (an exposed entity, the prompt text, a
tool) is still slow, and the prime that follows it takes as long again.

The system turn is rebuilt the way Ollama's `qwen3.5` renderer builds it (`qwen35_prefix.py`, matching
Ollama 0.40.13). If an Ollama update changes that format, the log shows `MISS` on every chat, and
nothing else breaks.

## Conversation history

Home Assistant keeps a satellite's conversation going for 5 minutes, so each new question also carries
the earlier turns. Everything after the primed system turn is read at ~4 ms a token, so three or four
turns of history added 5–7 s. The primer forwards the system turn, the previous question and answer
(without their tool calls and results), and the latest question with its tool rounds. Older turns are
dropped. `--history-turns N` keeps more, and `--keep-history` forwards everything untouched.

## Requirements

- `num_ctx` above the prompt size. At 4096, Ollama truncates Home Assistant's prompt (every request
  reads exactly 2050 tokens), which hides most of the tools from the model and stops caching.
  Use 8192.
- Only `qwen3.5` models are primed (`--models`). Others pass straight through.

## Run

```sh
cp .env.example .env   # set OLLAMA_UPSTREAM etc.
docker compose up -d --build
```

Settings come from `.env` (see `.env.example`). Inside the container `127.0.0.1` is the container
itself, so an Ollama on the same machine is `http://host.docker.internal:11434` (the default). After
changing `.env` or the code, run `docker compose up -d --build` again. The last system turn is kept
in the `state` volume, so a restart primes straight away.

Then add a second Ollama integration in Home Assistant with the URL `http://<this machine>:11435`, give
its conversation agent the same settings (with `num_ctx` 8192), and choose it in the voice pipeline.
The original integration is kept, so switching back takes one setting.

`docker compose logs -f` shows each chat's prompt time, marked `cache hit` or `MISS`, and each prime.

## Development

```sh
conda env create -p .venv -f environment.yml   # VS Code uses .venv for IntelliSense
.venv/bin/python primer.py --upstream http://127.0.0.1:11434
```
