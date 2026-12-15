"""A fake llama-server, and the primer in front of it. Run with: .venv/bin/python -m pytest"""

import asyncio, json, os, sys

import aiohttp
import pytest
from aiohttp import web

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from primer import Primer, make_app

TIMINGS = {"prompt_n": 40, "prompt_ms": 1000, "cache_n": 900, "predicted_n": 90, "predicted_ms": 2000}


class Llama:
    """Streams `script`: text pieces as ("thinking" or "content", text), a tool's name as ("tool", name), or an
    asyncio.Event to wait for. `health` is its status, and `slots` what /slots has, or None for a 501."""

    def __init__(self):
        self.script, self.health, self.slots, self.error = [("content", "Hello.")], 200, None, None
        self.asked = []

    async def chat(self, request):
        self.asked.append(await request.json())
        if self.error:
            return web.json_response({"error": {"message": "no"}}, status=self.error)
        response = web.StreamResponse()
        await response.prepare(request)
        for step in list(self.script):
            if isinstance(step, asyncio.Event):
                await step.wait()
                continue
            kind, text = step
            delta = ({"tool_calls": [{"index": 0, "function": {"name": text, "arguments": "{}"}}]} if kind == "tool"
                     else {"reasoning_content" if kind == "thinking" else "content": text})
            await response.write(f"data: {json.dumps({'choices': [{'delta': delta}]})}\n\n".encode())
        await response.write(f"data: {json.dumps({'choices': [], 'timings': TIMINGS})}\n\ndata: [DONE]\n\n".encode())
        return response

    def app(self):
        async def health(request):
            return web.json_response({"status": "ok"} if self.health == 200 else {"error": {}}, status=self.health)

        async def models(request):
            return web.json_response({"data": [{"id": "tiny:1b"}]})

        async def slots(request):
            return web.json_response(self.slots if self.slots is not None else {"error": {}},
                                     status=200 if self.slots is not None else 501)
        app = web.Application()
        app.router.add_post("/v1/chat/completions", self.chat)
        app.router.add_get("/health", health)
        app.router.add_get("/v1/models", models)
        app.router.add_get("/slots", slots)
        return app


async def serve(app, port=0):
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    return runner, f"http://127.0.0.1:{runner.addresses[0][1]}"


class House:
    """Home Assistant's side: asks the primer things."""

    def __init__(self, session, url, llama, stop_llama, primer):
        self.session, self.url, self.llama, self.stop_llama, self.primer = session, url, llama, stop_llama, primer

    async def ask(self, text="why is the sky blue?", *more, tools=True, stream=True, headers=None):
        """The status, and the reply's lines put together: (status, text, lines)."""
        chat = {"model": "tiny:1b", "stream": stream, "messages": [
            {"role": "system", "content": "Be brief."}, {"role": "user", "content": text}, *more]}
        if tools:
            chat["tools"] = [{"type": "function", "function": {"name": "HassTurnOff"}}]
        async with self.session.post(self.url + "/api/chat", json=chat, headers=headers) as r:
            lines = [json.loads(line) for line in (await r.text()).splitlines()]
            return r.status, "".join((x.get("message") or {}).get("content", "") for x in lines), lines

    async def status(self):
        async with self.session.get(self.url + "/status") as r:
            return await r.json()


@pytest.fixture
def house(tmp_path):
    """Runs `steps(house)` with everything up."""
    def run(steps):
        async def main():
            llama = Llama()
            behind, upstream = await serve(llama.app())
            primer = Primer(upstream, str(tmp_path / "last_request.json"))
            front, url = await serve(make_app(primer))
            try:
                async with aiohttp.ClientSession() as session:
                    return await steps(House(session, url, llama, behind.cleanup, primer))
            finally:
                await front.cleanup()
                await behind.cleanup()
        return asyncio.run(asyncio.wait_for(main(), 20))
    return run


async def until(condition):
    for _ in range(200):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("it never happened")