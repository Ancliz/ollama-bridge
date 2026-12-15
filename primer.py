"""An Ollama API in front of llama-server, so Home Assistant's Ollama integration can use it.

Home Assistant speaks Ollama's chat API: NDJSON replies, tool call arguments as objects, and think and
options fields. llama-server speaks OpenAI's: server-sent events and arguments as JSON strings. This
translates /api/chat both ways and answers the other calls Home Assistant makes (/, /api/tags and
/api/version) itself.

llama-server resumes each prompt from the longest part it has cached, so Home Assistant's tools and
instructions are read once and each new question reads only its own tokens. Unlike Ollama, it needs
no priming for that.

With a dispatcher to tell, each finished turn of a conversation (the model's last reply, with no tool
call) is posted to it, so it can keep the model's answers in its conversation logs. It also asks the
dispatcher what the shared memory holds that each new question clearly refers to, and adds that to the
question in what the model reads.

GET /status says what the model is doing, without asking it (see status.py). A question about that in a
conversation is answered here too, so it's answered while the model is busy or down.
"""

import argparse, asyncio, hashlib, json, logging, os, time
from collections import OrderedDict
from datetime import UTC, datetime

import aiohttp
from aiohttp import web

import logsetup
from status import Activity, about, check

log = logging.getLogger("primer")

VERSION = "0.1.0"

# Ollama's options with a llama-server request field of their own. The rest, such as num_ctx, are
# llama-server's startup settings.
OPTIONS = {"temperature": "temperature", "top_p": "top_p", "top_k": "top_k", "min_p": "min_p", "seed": "seed",
           "num_predict": "max_tokens", "stop": "stop", "repeat_penalty": "repeat_penalty",
           "presence_penalty": "presence_penalty", "frequency_penalty": "frequency_penalty"}


# How long a question waits for the dispatcher to recall notes for it before going without
RECALL_SECONDS = 0.3
# How long to wait for a connection to llama-server: a machine that's off doesn't refuse one, so without
# this a question would hang
CONNECT_SECONDS = 3
# Said to a conversation, which would otherwise end in an error
DOWN = "The language model isn't reachable right now."
LOADING = "The language model is still loading. Try again in a minute."
# Questions whose recalled notes are kept, so every request of a turn, and later turns of the
# conversation, give the model the same text: the same prompt, which stays cached
RECALLS_KEPT = 128


class Unsupported(ValueError):
    """A request this can't translate."""


class UpstreamError(Exception):
    """An error llama-server reported partway through a streamed reply."""


def now_iso():
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def to_openai(chat):
    """The llama-server request for an Ollama chat request."""
    messages, waiting = [], []  # waiting: (name, id) of tool calls not yet answered, oldest first
    for m in chat.get("messages") or []:
        if m.get("images"):
            raise Unsupported("images aren't supported")
        out = {"role": m.get("role"), "content": m.get("content") or ""}
        for call in m.get("tool_calls") or []:
            f = call.get("function") or {}
            # Ollama has no call ids. Numbering them by position gives a conversation the same prompt
            # each time it is sent, so it stays cached.
            id = f"call_{len(messages)}_{len(out.setdefault('tool_calls', []))}"
            waiting.append((f.get("name"), id))
            arguments = f.get("arguments")
            out["tool_calls"].append({"id": id, "type": "function", "function": {
                "name": f.get("name"),
                "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments or {})}})
        if out["role"] == "tool" and waiting:
            # A result answers the call with its tool's name, or else the oldest one
            match = next((i for i, (name, _) in enumerate(waiting) if name == m.get("tool_name")), 0)
            out["tool_call_id"] = waiting.pop(match)[1]
        messages.append(out)

    body = {"model": model_id(chat.get("model")), "messages": messages, "stream": chat.get("stream", True) is not False}
    if chat.get("tools"):
        body["tools"] = chat["tools"]
    if chat.get("format") == "json":
        body["response_format"] = {"type": "json_object"}
    elif isinstance(chat.get("format"), dict):
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": chat["format"]}}
    if chat.get("think") is not None:
        # Ollama also takes an effort level ("low" and so on), which only turns thinking on here
        body["chat_template_kwargs"] = {"enable_thinking": bool(chat["think"])}
    body.update({OPTIONS[k]: v for k, v in (chat.get("options") or {}).items() if k in OPTIONS})
    return body


def turn(chat, reply):
    """What the dispatcher is told of a finished turn: the question, the reply, the tools called on the
    way (Home Assistant sends them back with their results) and which turn of the conversation it is.
    None for a request that isn't a conversation, or a reply that isn't the turn's last."""
    messages = chat.get("messages") or []
    asked = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    content = "".join(reply.content).strip()
    if not chat.get("tools") or not asked or reply.calls or not content:
        return None
    last = asked[-1]
    tools = [(call.get("function") or {}).get("name") or "" for m in messages[last + 1:] for call in m.get("tool_calls") or []]
    return {"question": messages[last].get("content") or "", "reply": content, "tools": tools, "turn": len(asked)}


def model_id(name):
    """Home Assistant adds Ollama's default tag to a name without one."""
    return name.removesuffix(":latest") if isinstance(name, str) else name


def error_text(body):
    """The message in an OpenAI-style error body, or the body itself."""
    try:
        error = json.loads(body)["error"]
        return error.get("message") or json.dumps(error) if isinstance(error, dict) else str(error)
    except (ValueError, KeyError, TypeError):
        return body.strip() or "no details"


async def events(content):
    """llama-server's server-sent events, up to [DONE]."""
    async for raw in content:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            return
        try:
            event = json.loads(data)
        except ValueError:
            log.debug("skipped an event that isn't JSON: %s", data[:200])
            continue
        if event.get("error"):
            raise UpstreamError(error_text(data))
        yield event


class Reply:
    """Writes Ollama's chat reply from llama-server's: NDJSON lines as text arrives, or one object when not streaming."""

    def __init__(self, request, model, stream):
        self.request, self.model, self.stream = request, model, stream
        self.response = None
        self.content, self.thinking, self.calls = [], [], {}
        self.finish, self.timings, self.usage = "stop", {}, {}

    def line(self, message, done, **extra):
        return {"model": self.model, "created_at": now_iso(), "message": {"role": "assistant", **message},
                "done": done, **extra}

    async def write(self, line):
        if self.response is None:
            self.response = web.StreamResponse(headers={"Content-Type": "application/x-ndjson"})
            self.response.enable_chunked_encoding()
            await self.response.prepare(self.request)
        await self.response.write(json.dumps(line).encode() + b"\n")

    async def feed(self, event):
        """One streamed event, or the whole reply when not streaming."""
        self.timings = event.get("timings") or self.timings
        self.usage = event.get("usage") or self.usage
        for choice in event.get("choices") or []:
            part = choice.get("delta") or choice.get("message") or {}
            text, thought = part.get("content") or "", part.get("reasoning_content") or ""
            self.content.append(text)
            self.thinking.append(thought)
            # Streamed tool calls arrive in pieces, matched by index
            for i, call in enumerate(part.get("tool_calls") or []):
                slot = self.calls.setdefault(call.get("index", i), {"name": "", "arguments": ""})
                f = call.get("function") or {}
                slot["name"] += f.get("name") or ""
                slot["arguments"] += f.get("arguments") or ""
            if choice.get("finish_reason"):
                self.finish = choice["finish_reason"]
            if self.stream and (text or thought):
                await self.write(self.line({"content": text, **({"thinking": thought} if thought else {})}, False))

    def tool_calls(self):
        calls = []
        for i in sorted(self.calls):
            arguments = self.calls[i]["arguments"]
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except ValueError:
                pass  # passed on as text, for Home Assistant to report
            calls.append({"function": {"name": self.calls[i]["name"], "arguments": arguments}})
        return calls

    async def done(self, received):
        t = self.timings
        stats = {"done_reason": "length" if self.finish == "length" else "stop",
                 "total_duration": int((time.perf_counter() - received) * 1e9), "load_duration": 0,
                 "prompt_eval_count": t.get("prompt_n", self.usage.get("prompt_tokens", 0)),
                 "prompt_eval_duration": int(t.get("prompt_ms", 0) * 1e6),
                 "eval_count": t.get("predicted_n", self.usage.get("completion_tokens", 0)),
                 "eval_duration": int(t.get("predicted_ms", 0) * 1e6)}
        calls = self.tool_calls()
        if not self.stream:
            message = {"content": "".join(self.content)}
            if thinking := "".join(self.thinking):
                message["thinking"] = thinking
            if calls:
                message["tool_calls"] = calls
            return web.json_response(self.line(message, True, **stats))
        if calls:
            await self.write(self.line({"content": "", "tool_calls": calls}, False))
        await self.write(self.line({"content": ""}, True, **stats))
        await self.response.write_eof()
        return self.response

    async def fail(self, message, status=502):
        """An error Home Assistant reports as a problem talking to the Ollama server."""
        if self.response is None:
            return web.json_response({"error": message}, status=status)
        await self.response.write(json.dumps({"error": message}).encode() + b"\n")
        await self.response.write_eof()
        return self.response


class Primer:
    def __init__(self, upstream, state_file, keep_exchanges=0, dispatcher=""):
        self.upstream, self.state_file, self.keep_exchanges = upstream.rstrip("/"), state_file, keep_exchanges
        self.dispatcher = dispatcher.rstrip("/")
        self.telling = set()  # posts to the dispatcher still going, kept so they aren't collected
        self.recalled = OrderedDict()  # question: what the dispatcher recalled for it, "" for nothing
        self.exchanges = os.path.join(os.path.dirname(os.path.abspath(state_file)), "exchanges")
        self.recorded = 0  # numbers exchanges kept within the same millisecond
        self.session: aiohttp.ClientSession | None = None
        self.started = now_iso()
        self.activity = Activity()

    def save(self, chat):
        """Keep the last conversation request's model, instructions and tools, for tools/route_check.py."""
        messages = chat.get("messages") or []
        if not chat.get("tools") or not messages or messages[0].get("role") != "system":
            return
        try:
            with open(self.state_file, "w") as f:
                json.dump({"model": chat.get("model"), "system": messages[0].get("content") or "",
                           "tools": chat["tools"], "options": chat.get("options") or {}}, f)
        except OSError as err:
            log.warning("cannot save %s: %s", self.state_file, err)

    def record(self, chat, reply=None, error=None):
        """Keep the request and what the model did with it, for debugging, with the newest
        keep_exchanges kept."""
        if not self.keep_exchanges:
            return
        record = {"time": now_iso(), "received": chat}
        if reply is not None:
            record["reply"] = {"content": "".join(reply.content), "thinking": "".join(reply.thinking),
                               "tool_calls": reply.tool_calls(), "finish": reply.finish, "timings": reply.timings}
        if error is not None:
            record["error"] = error
        try:
            os.makedirs(self.exchanges, exist_ok=True)
            self.recorded += 1
            name = record["time"].replace(":", "").replace(".", "-") + f"-{self.recorded % 1000:03d}.json"
            with open(os.path.join(self.exchanges, name), "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2, ensure_ascii=False)
            for old in sorted(os.listdir(self.exchanges))[:-self.keep_exchanges]:
                os.remove(os.path.join(self.exchanges, old))
        except OSError as err:
            log.warning("cannot keep the exchange in %s: %s", self.exchanges, err)

    async def recall(self, chat, body):
        """Add to each question in `body` (the request for llama-server) the notes the dispatcher recalls
        for it, asking for the newest question if it hasn't been asked. `chat`, Home Assistant's own
        request, is left as it is."""
        if not self.dispatcher or not chat.get("tools"):
            return
        questions = [m for m in body["messages"] if m.get("role") == "user" and m.get("content")]
        if not questions:
            return
        newest = questions[-1]["content"]
        if newest not in self.recalled:
            self.recalled[newest] = await self.ask_recall(newest)
            while len(self.recalled) > RECALLS_KEPT:
                self.recalled.popitem(last=False)
        for m in questions:
            note = self.recalled.get(m["content"])
            if note:
                m["content"] = f"{m['content']}\n\n{note}"

    async def ask_recall(self, question):
        """What the dispatcher recalls for a question, or "" if nothing, or if it doesn't answer in
        RECALL_SECONDS. Logs how many notes and how long, never the question or the notes."""
        began = time.perf_counter()
        try:
            async with self.session.post(self.dispatcher + "/recall", json={"question": question},
                                         timeout=aiohttp.ClientTimeout(total=RECALL_SECONDS)) as up:
                answer = await up.json(content_type=None) if up.status == 200 else {}
            note, ids = answer.get("note") or "", answer.get("ids") or []
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, AttributeError) as err:
            log.warning("cannot recall notes for a question: %s", str(err) or type(err).__name__,
                        extra={"event": "recall_failed", "error": str(err) or type(err).__name__})
            return ""
        ms = round((time.perf_counter() - began) * 1000)
        log.info("recalled %d note(s) for a question in %d ms", len(ids), ms,
                 extra={"event": "recalled", "notes": len(ids), "ms": ms})
        return note if isinstance(note, str) else ""

    def tell(self, chat, reply):
        """Post a finished turn to the dispatcher, in the background, so the answer isn't held up."""
        if not self.dispatcher or (finished := turn(chat, reply)) is None:
            return
        task = asyncio.create_task(self.post_turn(finished))
        self.telling.add(task)
        task.add_done_callback(self.telling.discard)

    async def post_turn(self, finished):
        """Logs only the outcome, never the question or reply."""
        try:
            async with self.session.post(self.dispatcher + "/conversations/local", json=finished,
                                         timeout=aiohttp.ClientTimeout(total=10)) as up:
                outcome = (await up.json(content_type=None)).get("outcome") if up.status == 200 else f"HTTP {up.status}"
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, AttributeError) as err:
            log.warning("cannot tell the dispatcher about a turn: %s", str(err) or type(err).__name__,
                        extra={"event": "turn_not_told", "error": str(err) or type(err).__name__})
            return
        log.info("told the dispatcher about turn %s: %s", finished["turn"], outcome,
                 extra={"event": "turn_told", "turn": finished["turn"], "outcome": outcome})

    def unreachable(self, request, err):
        # llama-server is down or unreachable. Home Assistant retries on its own, so one line per request is enough.
        log.warning("cannot reach llama-server for %s %s: %s", request.method, request.path, err,
                    extra={"event": "unreachable", "method": request.method, "path": request.path})
        return web.json_response({"error": f"cannot reach llama-server at {self.upstream}"}, status=502)

    async def chat(self, request: web.Request):
        received = time.perf_counter()
        try:
            chat = json.loads(await request.read())
        except ValueError:
            return web.json_response({"error": "the request body isn't JSON"}, status=400)
        if not isinstance(chat, dict):
            return web.json_response({"error": "the request body isn't a JSON object"}, status=400)
        try:
            body = to_openai(chat)
        except Unsupported as err:
            log.warning("chat %s refused: %s", chat.get("model"), err, extra={"event": "refused", "model": chat.get("model")})
            return web.json_response({"error": str(err)}, status=400)
        self.save(chat)
        if answer := await self.answer_itself(request, chat, body["stream"], received):
            return answer
        reply = Reply(request, chat.get("model"), body["stream"])
        test = request.headers.get("X-Route-Check") == "1"  # the dispatcher's routing check, not a conversation
        work = self.activity.start(chat, reply, test)
        talking = bool(chat.get("tools")) and not test
        outcome, why = "failed", "something went wrong in the primer"
        try:
            await self.recall(chat, body)
            async with self.session.post(self.upstream + "/v1/chat/completions", json=body,
                                         timeout=aiohttp.ClientTimeout(total=None, sock_connect=CONNECT_SECONDS)) as up:
                if up.status != 200:
                    message = error_text(await up.text())
                    log.warning("chat %s: llama-server answered HTTP %s: %s", chat.get("model"), up.status, message,
                                extra={"event": "chat", "model": chat.get("model"), "status": up.status})
                    why = "it was still loading" if up.status == 503 else f"llama-server answered with error {up.status}"
                    self.record(chat, error=f"HTTP {up.status}: {message}")
                    if up.status == 503 and talking:
                        return await self.say(request, chat, body["stream"], received, LOADING)
                    return web.json_response({"error": message}, status=up.status)
                if body["stream"]:
                    async for event in events(up.content):
                        await reply.feed(event)
                else:
                    await reply.feed(await up.json(content_type=None))
            response = await reply.done(received)
            outcome = "tool" if reply.calls else "answered"
        except (aiohttp.ClientConnectorError, aiohttp.ConnectionTimeoutError) as err:
            why = "it couldn't be reached"
            error = self.unreachable(request, err)
            return await self.say(request, chat, body["stream"], received, DOWN) if talking else error
        except ConnectionResetError:
            if reply.response is None:  # reset by llama-server, not by Home Assistant
                why = "llama-server broke off"
                raise
            outcome = "gone"
            # Home Assistant hung up before the answer came back, usually its own timeout.
            log.info("%s %s: client went away before the answer", request.method, request.path,
                     extra={"event": "client_gone", "method": request.method, "path": request.path})
            return reply.response
        except asyncio.CancelledError:
            outcome = "gone"
            raise
        except (aiohttp.ClientError, UpstreamError, ValueError) as err:
            why = "its answer broke off"
            log.warning("chat %s failed: %s", chat.get("model"), str(err) or type(err).__name__,
                        extra={"event": "chat", "model": chat.get("model"), "error": str(err) or type(err).__name__})
            self.record(chat, reply, str(err) or type(err).__name__)
            return await reply.fail(str(err) or type(err).__name__)
        finally:
            self.activity.end(work, outcome, why)

        t = reply.timings
        cached, calls = t.get("cache_n", 0), bool(reply.calls)
        log.info("chat %s: %s new prompt tokens read in %.0f ms (%s cached), %s tokens generated in %.0f ms%s",
                 chat.get("model"), t.get("prompt_n"), t.get("prompt_ms", 0), cached, t.get("predicted_n"),
                 t.get("predicted_ms", 0), ", tool call" if calls else "",
                 extra={"event": "chat", "model": chat.get("model"), "prompt_tokens": t.get("prompt_n"),
                        "cached_tokens": cached, "prompt_ms": round(t.get("prompt_ms", 0)),
                        "cache": "hit" if cached else "miss", "gen_tokens": t.get("predicted_n"),
                        "gen_ms": round(t.get("predicted_ms", 0)), "tool_call": calls})
        self.record(chat, reply)
        if not test:
            self.tell(chat, reply)
        return response

    async def tags(self, request):
        """The models llama-server serves, named by their --alias (or file path)."""
        try:
            async with self.session.get(self.upstream + "/v1/models", timeout=aiohttp.ClientTimeout(total=10)) as up:
                names = [m["id"] for m in (await up.json(content_type=None)).get("data", [])]
        except aiohttp.ClientConnectorError as err:
            return self.unreachable(request, err)
        except (aiohttp.ClientError, asyncio.TimeoutError, ValueError, KeyError, TypeError, AttributeError) as err:
            log.warning("cannot list llama-server's models: %s", str(err) or type(err).__name__, extra={"event": "tags"})
            return web.json_response({"error": "cannot list llama-server's models"}, status=502)
        return web.json_response({"models": [
            {"name": m, "model": m, "modified_at": self.started, "size": 0, "digest": hashlib.sha256(m.encode()).hexdigest(),
             "details": {"format": "gguf", "family": "", "families": []}}
            for m in names]})

    async def version(self, request):
        return web.json_response({"version": "0.0.0-llama-server"})

    async def answer_itself(self, request, chat, stream, received):
        """The answer to a question about the model itself ("is the LLM busy?"), without the model, or None for
        anything else. Logs which it was, never the question."""
        messages = chat.get("messages") or []
        if not chat.get("tools") or not messages or messages[-1].get("role") != "user":
            return None
        if request.headers.get("X-Route-Check") == "1" or (name := about(str(messages[-1].get("content") or ""))) is None:
            return None
        said = (await self.report())["say"][name]
        log.info("answered a question about the model without it: %s", name, extra={"event": "answered_itself", "about": name})
        return await self.say(request, chat, stream, received, said)

    async def say(self, request, chat, stream, received, text):
        """Reply with `text`, as if the model had. It isn't told to the dispatcher, whose logs are for answers."""
        reply = Reply(request, chat.get("model"), stream)
        await reply.feed({"choices": [{"message": {"content": text}}]})
        return await reply.done(received)

    async def status(self, request):
        """What the model is doing and how its last job went, with sentences to say (see status.py)."""
        return web.json_response(await self.report())

    async def report(self):
        server, model, busy = await check(self.session, self.upstream)
        return {"version": VERSION, **self.activity.report(server, model, busy)}

    async def root(self, request):
        return web.Response(text="Ollama is running")

    async def unsupported(self, request):
        return web.json_response({"error": f"{request.method} {request.path} isn't supported in front of llama-server"},
                                 status=404)

    async def start(self, app):
        log.info("ollama-primer %s translating for llama-server at %s", VERSION, self.upstream)
        self.session = aiohttp.ClientSession()

    async def stop(self, app):
        if self.telling:
            await asyncio.wait(self.telling, timeout=10)
        await self.session.close()


def make_app(primer):
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app.router.add_get("/", primer.root)
    app.router.add_get("/status", primer.status)
    app.router.add_get("/api/tags", primer.tags)
    app.router.add_get("/api/version", primer.version)
    app.router.add_post("/api/chat", primer.chat)
    app.router.add_route("*", "/{tail:.*}", primer.unsupported)
    app.on_startup.append(primer.start)
    app.on_cleanup.append(primer.stop)
    return app


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    env = os.environ.get
    p.add_argument("--upstream", default=env("LLAMA_UPSTREAM", "http://127.0.0.1:8080"), help="llama-server's address")
    p.add_argument("--host", default=env("PRIMER_HOST", "0.0.0.0"))
    p.add_argument("--port", type=int, default=int(env("PRIMER_PORT", "11435")))
    p.add_argument("--state", default=env("PRIMER_STATE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_request.json")))
    p.add_argument("--keep-exchanges", type=int, default=int(env("PRIMER_KEEP_EXCHANGES", "0")),
                   help="keep this many of the latest requests and replies in exchanges/ next to the state file, for debugging")
    p.add_argument("--dispatcher", default=env("PRIMER_DISPATCHER", ""),
                   help="the dispatcher's address, to tell it each finished turn for its conversation logs; empty for none")
    args = p.parse_args()
    logsetup.setup("ollama-primer", os.path.dirname(os.path.abspath(__file__)))

    primer = Primer(args.upstream, args.state, args.keep_exchanges, args.dispatcher)
    web.run_app(make_app(primer), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()