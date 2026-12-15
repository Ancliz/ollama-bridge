# Ollama primer

An Ollama API in front of llama-server, so Home Assistant's Ollama integration can use a model that
llama-server runs.

Home Assistant speaks Ollama's chat API and llama-server speaks OpenAI's. The primer translates each
chat both ways: NDJSON replies to and from server-sent events, tool call arguments between objects
and JSON strings, `think` to llama-server's `enable_thinking`, and Ollama's `options` to llama-server's
request fields. It answers the other calls Home Assistant makes (`/`, `/api/tags` and `/api/version`)
itself, and anything else, such as pulling a model, gets a 404. It also says [how the model is](#status),
and answers questions about that itself.

## Prompt caching

Home Assistant's prompt is about 4,400 tokens of tools and instructions followed by the question.
llama-server resumes each prompt from the longest part it has cached, so only the first question
reads all of it, and each one after reads only its own tokens. With a 3,000-token system turn on a
GTX 1660 running qwen3.5-35b-a3b:

| Question | Prompt read | Time |
| --- | --- | --- |
| First | 3,032 tokens | 11.6 s |
| Each one after | 18 tokens, 3,015 from the cache | ~0.5 s |

The first question after Home Assistant's prompt changes (an exposed entity, the prompt text, a tool)
is still slow. Earlier turns of a conversation are forwarded untouched: they extend the cached prompt,
so they should cost little, while trimming them would change the prompt after the system turn every
time. The log's `cached_tokens` shows whether they do.

The name is left from when this primed Ollama's cache, which could only resume from the exact end of
an earlier prompt.

## Requirements

llama-server, started with:

- `--alias <name>`: the model's name in Home Assistant, such as `qwen3.5:35b-a3b`. Without it the
  name is the model file's path.
- `-c 8192` or more, above Home Assistant's prompt size.
- `-np 1`, so one conversation gets the whole context.
- `--host 0.0.0.0` (or the machine's LAN address) when the primer runs on another machine.

If tool calls come back as text instead of calls, also add `--jinja`. Images are refused.

## Works with

| | Version | Without it |
| --- | --- | --- |
| llama-server | Any with `/v1/chat/completions` and `/health` | Nothing to answer with |
| [dispatcher](../dispatcher) | 0.5.0 or later, with `PRIMER_DISPATCHER` set | Optional: the primer runs alone, without the notes it recalls for questions, and nothing keeps the model's answers |

The other way round, a dispatcher that answers "is the LLM reachable?" needs a primer with `/status`, which came
after 0.1.0.

## Status

`GET /status` says how the model is without asking it, so it works while the model is busy or down. The
dispatcher uses it to answer "is the LLM reachable?" and "is it thinking?" by voice.

| Field | |
| --- | --- |
| `version` | The primer's version |
| `server` | `up`, `loading` or `unreachable`, from llama-server's `/health`, within 2 seconds |
| `model` | The model llama-server says it has, or null |
| `busy` | What it's doing: `stage` (`reading`, `thinking`, `answering`, or `tool` while Home Assistant runs one), `seconds` so far, and how many more requests are `waiting`; or null |
| `elsewhere` | Whether it's busy with something that didn't come through here, if llama-server serves `/slots` |
| `last` | The last job: how long `ago` it started, how many `seconds` it took, and its `outcome` (`answered`, `failed`, or `gone` if Home Assistant hung up) |
| `speed` | The last reply's `tokens_per_second`, and `reading_seconds` before it |
| `failure` | How long `ago` a job last failed, and `why` |
| `say` | A sentence for each of `reachable`, `doing`, `last`, `running`, `speed`, `model` and `failure` |

A job is a whole answer, with the tools it calls on the way. It's all kept in memory, so it starts again when
the primer does, and what was asked or answered isn't in it. The dispatcher's routing check counts as busy,
but not as the last job.

A question in a conversation that's only about this ("is the LLM up?", "how long has the LLM been thinking?",
"what model is the LLM running?") is answered by the primer itself, with the same sentences. The whole question
has to be one it knows and name the model (or be "is it thinking?"), so anything else goes to the model. Each is
logged as `answered_itself`, with which it was.

If llama-server can't be reached within 3 seconds, or is still loading its model, a conversation gets a sentence
saying so as its answer. Other requests get an error, as Ollama would give.

## Run

```sh
cp .env.example .env   # set LLAMA_UPSTREAM etc.
docker compose up -d --build
```

Settings come from `.env` (see `.env.example`). Inside the container `127.0.0.1` is the container
itself, so a llama-server on the same machine is `http://host.docker.internal:8080` (the default).
After changing `.env` or the code, run `docker compose up -d --build` again.

Then add an Ollama integration in Home Assistant with the URL `http://<this machine>:11435`, choose the
model llama-server serves, and choose its conversation agent in the voice pipeline. `num_ctx` and
`keep_alive` have no effect, since llama-server sets its context at startup and keeps its model loaded.

`docker compose logs -f` shows each chat's new and cached prompt tokens and its times as JSON lines;
see [Logging](#logging) for reading them and sending them to Grafana. The last conversation request's
model, instructions and tools are kept in `last_request.json` in the `state` volume, for the
dispatcher's `tools/route_check.py`.

To see exactly what the model was given and what it did, set `PRIMER_KEEP_EXCHANGES` to a number in
`.env`. Each chat's full request from Home Assistant, the model's reply (text, thinking and tool
calls) and any error are then kept as one JSON file in `exchanges/` in the `state` volume, the newest
that many of them. For example, the tools the model called and the text it said:

```sh
docker exec ollama-primer sh -c 'cat /data/exchanges/$(ls /data/exchanges | tail -1)' \
  | jq '{asked: .received.messages[-1], said: .reply.content, called: .reply.tool_calls}'
```

## Telling the dispatcher

With `PRIMER_DISPATCHER` set in `.env` to the dispatcher's address
(`http://host.docker.internal:11437` for one on the same machine), each finished turn of a
conversation is posted to its `/conversations/local`, after the reply has gone to Home Assistant:
the question, the model's last reply (one without a tool call), the names of the tools it called on
the way and which turn of the conversation it is. The dispatcher keeps the model's own answers in its
conversation logs and leaves out house commands and questions handed to Claude. Only the outcome is
logged here (`turn_told`, or `turn_not_told` with the error), never the text. Requests with an
`X-Route-Check: 1` header, which the dispatcher's routing check sends, aren't told, so test sentences
don't end up in the logs.

It also asks the dispatcher's `/recall` what the shared memory holds that each new question clearly
refers to, waiting at most 300 ms, and adds that to the question in what llama-server reads. Home
Assistant's request isn't changed. What was recalled for a question is kept (the latest 128), so every
request of a turn, and the later turns of the conversation, give the model the same text and the
prompt stays cached. It logs `recalled` with how many notes and how long it took, or `recall_failed`,
never the question or the notes.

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

JSON lines carry each value as its own field, so Grafana can filter on them. Chats have `event`,
`model`, `prompt_tokens` (read this time), `cached_tokens`, `prompt_ms`, `cache` (`hit` when any of
the prompt came from the cache), `gen_tokens`, `gen_ms` and `tool_call`. For example:
`{service="ollama-primer"} | json | event="chat" | cache="miss"`.

| `event` | Level | Fields |
| --- | --- | --- |
| `chat` | info, or warning if it failed | Those above, or `status` or `error` |
| `refused` | warning | `model`: a chat with something that isn't supported, such as an image |
| `unreachable` | warning | `method`, `path`: llama-server couldn't be reached |
| `client_gone` | info | `method`, `path`: Home Assistant hung up before the answer |
| `tags` | warning | llama-server's models couldn't be listed |
| `answered_itself` | info | `about`: a question about the model, answered without it |
| `turn_told`, `turn_not_told` | info, warning | `turn` and `outcome`, or `error` |
| `recalled`, `recall_failed` | info, warning | `notes` and `ms`, or `error` |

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

`primer.py` is the service, `status.py` what it knows of the model's work and the questions it answers itself, and
`logsetup.py` is shared, unchanged, with the other services.

```sh
conda env create -p .venv -f environment.yml   # VS Code uses .venv for IntelliSense
.venv/bin/python primer.py --upstream http://127.0.0.1:8080
.venv/bin/python -m pytest                     # against a fake llama-server
```
