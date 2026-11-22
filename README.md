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

`docker compose logs -f` shows each chat's prompt time, marked `cache hit` or `MISS`, and each prime,
as JSON lines; see [Logging](#logging) for reading them and sending them to Grafana.

## Logging

Logs go to one or more sinks, each with its own level, format and filters, set in `logging.json`
next to `primer.py` (or the file `LOG_CONFIG` names). Without one, everything at `info` and above
goes to the console as text. [logging.example.json](logging.example.json) uses every sink type.

| Sink | Writes to | Options (defaults) |
| --- | --- | --- |
| `console` | stderr | |
| `file` | `<dir>/<name>.jsonl`, rolled over at `maxMb` and at each start | `dir` (`logs`), `name` (`ollama-primer`), `maxMb` (10), `keep` (5 old files) |
| `loki` | Loki's push API | `url`, `labels`, `username`, `password`, `headers`, `batchSize` (500), `batchSeconds` (1), `buffer` (10000), `timeout` (5) |
| `syslog` | RFC 5424 syslog | `host`, `protocol` (`tcp`, `udp` or `tls`), `port` (601, 514 or 6514), `facility` (`user`), `buffer`, `timeout` |

Every sink also takes:

- `level`: the lowest level it writes: `debug`, `info`, `warning`, `error` or `critical`.
- `format`: `text` or `json`. The console defaults to text, the others to JSON lines.
- `include` and `exclude`: logger names to keep or skip, such as `aiohttp.access`, the one line per
  request that aiohttp writes.

At the top level, `levels` sets a logger's own lowest level, such as `{"asyncio": "warning"}`. A
config that isn't valid stops ollama-primer at startup with a message naming the bad setting.

The environment can set `LOG_LEVEL` (the level for sinks without one, default `info`), `LOG_HOST`
(the `host` label), `LOG_SERVICE` (the `service` label, default `ollama-primer`) and `LOG_DIR` (the
default `dir`).

**Network sinks never hold up requests.** Lines wait in a buffer and a background thread sends them.
While Loki or the syslog server is down, sending is retried, backing off to every 30 s, and once
`buffer` lines are waiting the oldest are dropped. Loki gets one stream per level, labelled
`service`, `host` and `level` plus your `labels`. Lines Loki refuses outright (a 4xx answer) are
dropped instead of retried. Problems with a sink are reported on stderr.

JSON lines carry each value as its own field, so Grafana can filter on them. Chats and primes have
`event`, `model`, `prompt_tokens` and `prompt_ms`; chats add `cache`, `gen_tokens`, `gen_ms` and
`tool_call`, and primes add `total_ms`. For example:
`{service="ollama-primer"} | json | event="chat" | cache="miss"`.

### In Docker, with Grafana

`logging.docker.json`, the default in Docker, writes JSON lines to stdout and nothing else. Docker
keeps up to 5 × 10 MB of them. Collecting the container's output with Alloy is the simplest route
to Grafana, since ollama-primer then needs no network settings. To read them by eye:

```sh
docker compose logs -f --no-log-prefix | jq -Rr 'fromjson? | "\(.time) \(.level) \(.msg)"'
```

For your own config, `cp logging.example.json logging.json`, edit it, set
`LOG_CONFIG_FILE=./logging.json` in `.env`, then run `docker compose up -d --force-recreate`. Do the
same after each edit, since the file is mounted into the container.

- Use a `loki` sink on machines without Alloy, and a `syslog` sink to send to a syslog listener,
  such as Alloy's `loki.source.syslog` or Synology's Log Center. If Alloy also collects the
  container's output, drop the console sink or every line reaches Loki twice.
- Set `LOG_HOST` in `.env`, or the `host` label is the container ID.
- File sinks write to `/data/logs` in the container, which is in the `state` volume.
- Syslog over `tcp` or `udp`, and Loki over `http`, aren't encrypted. Keep them on the LAN, or use
  `tls` and `https`.

## Development

```sh
conda env create -p .venv -f environment.yml   # VS Code uses .venv for IntelliSense
.venv/bin/python primer.py --upstream http://127.0.0.1:11434
```
