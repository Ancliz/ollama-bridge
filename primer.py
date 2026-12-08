"""A pass-through proxy for Ollama that keeps qwen3.5's prompt cache warm for Home Assistant.

qwen3.5 is a hybrid model: most layers are recurrent, so Ollama can only resume from the exact end of
an earlier prompt, not from any shared prefix. Home Assistant's prompt is ~2000 tokens of tools and
instructions followed by the question, so every new question re-read all of it (~8 s). After each
final answer this sends the unchanging system turn on its own, asking for one token. Its end is then a
point Ollama can resume from, and the next question only reads its own few tokens.

Everything else is forwarded untouched, so Home Assistant just points its Ollama integration here.
"""

import argparse, asyncio, json, logging, os, time

import aiohttp
from aiohttp import web

import logsetup
from qwen35_prefix import system_prefix

log = logging.getLogger("primer")

HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "content-length", "content-encoding", "host"}


class Primer:
    def __init__(self, upstream, models, state_file, interval, history_turns=1):
        self.upstream, self.models, self.state_file, self.interval = upstream.rstrip("/"), models, state_file, interval
        self.history_turns = history_turns  # None forwards the whole conversation
        self.session: aiohttp.ClientSession | None = None
        self.inflight = 0
        self.pending: asyncio.Task | None = None
        self.last = self._load()  # {"model", "prefix", "options", "keep_alive"}

    def _load(self):
        try:
            with open(self.state_file) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def _save(self):
        try:
            with open(self.state_file, "w") as f:
                json.dump(self.last, f)
        except OSError as err:
            log.warning("cannot save %s: %s", self.state_file, err)

    def primable(self, chat):
        return isinstance(chat, dict) and any(str(chat.get("model", "")).startswith(m) for m in self.models)

    async def handle(self, request: web.Request):
        body = await request.read()
        chat = None
        
        if request.method == "POST" and request.path == "/api/chat":
            try:
                chat = json.loads(body)
            except ValueError:
                pass
            if not self.primable(chat):
                chat = None
            elif self.history_turns is not None and trim_history(chat, self.history_turns):
                log.debug("chat %s: trimmed history to %d messages", chat.get("model"), len(chat["messages"]))
                body = json.dumps(chat).encode()

        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        response = None
        self.inflight += 1
        try:
            async with self.session.request(
                request.method,
                self.upstream + str(request.rel_url),
                data=body,
                headers=headers,
                timeout=aiohttp.ClientTimeout(total=None)
            ) as up:
                response = web.StreamResponse(status=up.status, headers={
                    k: v for k, v in up.headers.items() if k.lower() not in HOP_HEADERS})
                
                await response.prepare(request)
                watcher = ReplyWatcher() if chat is not None else None

                async for chunk in up.content.iter_any():
                    await response.write(chunk)
                    if watcher:
                        watcher.feed(chunk)

                await response.write_eof()
        except aiohttp.ClientConnectorError as err:
            # Ollama is down or unreachable. Home Assistant retries on its own, so one line per request is enough.
            log.warning("cannot reach Ollama for %s %s: %s", request.method, request.path, err,
                        extra={"event": "unreachable", "method": request.method, "path": request.path})
            return web.Response(status=502, text=f"cannot reach Ollama at {self.upstream}")
        except ConnectionResetError:
            if response is None:  # reset while sending to Ollama, not by Home Assistant
                raise
            # Home Assistant hung up before the answer came back, usually its own timeout.
            log.info("%s %s: client went away before the answer", request.method, request.path,
                     extra={"event": "client_gone", "method": request.method, "path": request.path})
            return response
        finally:
            self.inflight -= 1

        if watcher and up.status == 200:
            self.after_chat(chat, watcher)

        return response

    def after_chat(self, chat, watcher):
        final = watcher.final or {}

        if final:
            ms = final.get("prompt_eval_duration", 0) / 1e6
            gen_ms = final.get("eval_duration", 0) / 1e6
            log.info("chat %s: prompt %s tokens read in %.0f ms (%s), %s tokens generated in %.0f ms%s",
                     chat.get("model"), final.get("prompt_eval_count"), ms, "cache hit" if ms < 1000 else "MISS",
                     final.get("eval_count"), gen_ms, ", tool call" if watcher.tool_calls else "",
                     extra={"event": "chat", "model": chat.get("model"), "prompt_tokens": final.get("prompt_eval_count"),
                            "prompt_ms": round(ms), "cache": "hit" if ms < 1000 else "miss",
                            "gen_tokens": final.get("eval_count"), "gen_ms": round(gen_ms),
                            "tool_call": watcher.tool_calls})
        else:
            log.debug("chat %s: no final reply seen", chat.get("model"))

        prefix = system_prefix(chat.get("messages") or [], chat.get("tools") or [])

        if prefix is None:
            log.debug("chat %s: system turn not recognised, not priming", chat.get("model"))
            return
        self.last = {"model": chat["model"], "prefix": prefix, "options": chat.get("options") or {},
                     "keep_alive": chat.get("keep_alive")}
        self._save()
        # A tool call means Home Assistant is about to send the next round; priming now would only
        # make it wait. Prime once the answer is final.
        if not watcher.tool_calls:
            self.schedule()

    def schedule(self):
        if self.pending is None or self.pending.done():
            self.pending = asyncio.create_task(self.prime())

    async def prime(self):
        # Let a request that is already on its way go first.
        while self.inflight:
            await asyncio.sleep(0.05)
        if not self.last:
            return
        
        last = self.last
        options = {k: v for k, v in last["options"].items() if k == "num_ctx"}  # a different num_ctx reloads the model
        request = {"model": last["model"], "prompt": last["prefix"], "raw": True, "stream": False,
                   "options": {**options, "num_predict": 1, "temperature": 0}}
        
        if last.get("keep_alive") is not None:
            request["keep_alive"] = last["keep_alive"]

        start = time.perf_counter()

        try:
            async with self.session.post(
                self.upstream + "/api/generate",
                json=request,
                timeout=aiohttp.ClientTimeout(total=120)
            ) as r:
                result = await r.json(content_type=None)

            if r.status != 200:
                log.warning("prime returned HTTP %s: %s", r.status, result,
                            extra={"event": "prime", "model": last["model"], "status": r.status})
                return
            
            prompt_ms, total_ms = result.get("prompt_eval_duration", 0) / 1e6, (time.perf_counter() - start) * 1000
            log.info("primed %s: %s tokens, read in %.0f ms (%.0f ms total)", last["model"],
                     result.get("prompt_eval_count"), prompt_ms, total_ms,
                     extra={"event": "prime", "model": last["model"], "prompt_tokens": result.get("prompt_eval_count"),
                            "prompt_ms": round(prompt_ms), "total_ms": round(total_ms)})
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as err:
            # A timeout has no message of its own
            log.warning("prime failed: %s", str(err) or type(err).__name__, extra={"event": "prime", "model": last["model"]})

    async def keep_warm(self):
        # Re-prime now and then, in case something else used the model or Ollama restarted.
        while True:
            await asyncio.sleep(self.interval)
            self.schedule()

    async def start(self, app):
        log.info("forwarding to %s, priming %s", self.upstream, ", ".join(self.models) or "nothing")
        self.session = aiohttp.ClientSession(auto_decompress=False)
        if self.last:
            self.schedule()
        if self.interval > 0:
            app["keep_warm"] = asyncio.create_task(self.keep_warm())

    async def stop(self, app):
        if "keep_warm" in app:
            app["keep_warm"].cancel()
        await self.session.close()


def trim_history(chat, turns=1):
    """Drop all but the last few turns, keeping the system turn and the latest question whole.

    Home Assistant keeps a satellite's conversation going for 5 minutes, so each new question also
    carries the earlier ones. Everything after the primed system turn is read at ~4 ms a token, so a
    few turns of history cost several seconds. The kept earlier turns lose their tool calls and
    results, which are most of their tokens, leaving each question and its answer so follow-ups like
    "play it" still make sense. Returns True if anything was dropped.
    """
    messages = chat.get("messages") or []
    users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if len(users) < 2:
        return False
    
    first = users[max(0, len(users) - 1 - turns)]
    head = [m for m in messages[:users[0]] if m.get("role") == "system"]
    earlier = [m for m in messages[first:users[-1]]
               if m.get("role") == "user" or (m.get("role") == "assistant" and not m.get("tool_calls"))]
    trimmed = head + earlier + messages[users[-1]:]
    
    if len(trimmed) == len(messages):
        return False
    chat["messages"] = trimmed

    return True


class ReplyWatcher:
    """Reads Ollama's chat reply as it streams past: NDJSON when streaming, one object otherwise."""

    def __init__(self):
        self.buffer, self.final, self.tool_calls = b"", None, False

    def feed(self, chunk):
        self.buffer += chunk
        *lines, self.buffer = self.buffer.split(b"\n")

        for line in lines:
            self.line(line)

        # A non-streamed reply has no trailing newline.
        if self.buffer.strip().endswith(b"}") and self.line(self.buffer):
            self.buffer = b""

    def line(self, line):
        if not line.strip():
            return
        try:
            d = json.loads(line)
        except ValueError:
            return
        if (d.get("message") or {}).get("tool_calls"):
            self.tool_calls = True
        if d.get("done"):
            self.final = d
        return True


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    env = os.environ.get
    p.add_argument("--upstream", default=env("OLLAMA_UPSTREAM", "http://127.0.0.1:11434"))
    p.add_argument("--host", default=env("PRIMER_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(env("PRIMER_PORT", "11435")))
    p.add_argument("--models", default=env("PRIMER_MODELS", "qwen3.5"), help="comma-separated model name prefixes to prime")
    p.add_argument("--state", default=env("PRIMER_STATE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_prefix.json")))
    p.add_argument("--interval", type=float, default=float(env("PRIMER_INTERVAL", "600")), help="seconds between keep-warm primes, 0 for none")
    p.add_argument("--history-turns", type=int, default=int(env("PRIMER_HISTORY_TURNS", "1")), help="earlier questions and answers to keep")
    p.add_argument("--keep-history", action="store_true", default=env("PRIMER_KEEP_HISTORY", "") not in ("", "0", "false"),
                   help="forward earlier conversation turns untouched")
    args = p.parse_args()
    logsetup.setup("ollama-primer", os.path.dirname(os.path.abspath(__file__)))

    primer = Primer(args.upstream, [m.strip() for m in args.models.split(",") if m.strip()], args.state, args.interval,
                    history_turns=None if args.keep_history else args.history_turns)
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_route("*", "/{tail:.*}", primer.handle)
    app.on_startup.append(primer.start)
    app.on_cleanup.append(primer.stop)
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()