"""Questions the primer answers without the model, and those it must leave to it."""

import asyncio, logging

import pytest

import primer

from conftest import until
from status import about


@pytest.mark.parametrize("question, name", [
    ("Is the LLM reachable?", "reachable"), ("is the language model up right now", "reachable"), ("Is the L.L.M. down?", "reachable"),
    ("hey, can you tell me, is the local LLM working?", "reachable"), ("What's the status of the LLM?", "reachable"),
    ("Is it thinking?", "doing"), ("is the LLM still busy?", "doing"), ("What’s the LLM doing?", "doing"),
    ("When did the LLM start its last job?", "last"), ("when was the LLM last used", "last"),
    ("When did it start its last job?", "last"), ("is the LLM idle?", "doing"),
    ("How long has its last job been running?", "running"), ("how long has the LLM been running", "running"),
    ("how long did the LLM's last answer take?", "running"), ("How fast is the LLM?", "speed"),
    ("what model is the LLM running?", "model"), ("when did the LLM last fail?", "failure"),
    # For the model: not about it, or not only
    ("is it raining?", None), ("is it on?", None), ("when did it start?", None), ("when did it start raining?", None), ("is the model railway on?", None), ("is the garage door up?", None),
    ("how long has it been running?", None), ("how long has the washing machine been running?", None),
    ("is the LLM up and turn off the lights", None), ("what is a language model?", None), ("what are you thinking?", None),
    ("when did the last job start?", None), ("is the llama farm open?", None), ("is Claude thinking?", None), ("", None)
])
def test_which_questions_are_about_the_model(question, name):
    assert about(question) == name


@pytest.mark.parametrize("stream", [True, False])
def test_it_answers_while_the_model_is_busy(house, stream, caplog):
    caplog.set_level(logging.INFO)

    async def steps(h):
        gate = asyncio.Event()
        h.llama.script = [("thinking", "Hmm."), gate, ("content", "Blue.")]
        first = asyncio.create_task(h.ask())
        await until(lambda: h.primer.activity.active and h.primer.activity.active[0][1].thinking)
        got = await h.ask("Is it thinking?", stream=stream)
        gate.set()
        await first
        return got, len(h.llama.asked), await h.status()

    (code, text, lines), asked, after = house(steps)
    assert code == 200 and text.startswith("It's thinking.") and lines[-1]["done"] is True
    assert asked == 1 and after["last"]["outcome"] == "answered"  # the question itself isn't a job
    logged = [r for r in caplog.records if getattr(r, "event", "") == "answered_itself"]
    assert [r.about for r in logged] == ["doing"]


def test_it_answers_while_the_model_is_down(house):
    async def steps(h):
        await h.stop_llama()
        return await h.ask("is the LLM reachable?")
    code, text, _ = house(steps)
    assert code == 200 and text == "The language model isn't reachable: llama-server isn't answering."


def test_the_model_gets_the_rest(house):
    async def steps(h):
        told = []
        h.primer.tell = lambda chat, reply: told.append(1)
        await h.ask("is the LLM up?")
        none = len(told)
        texts = [(await h.ask("is it raining?"))[1], (await h.ask("is the LLM up?", tools=False))[1],
                 (await h.ask("is the LLM up?", headers={"X-Route-Check": "1"}))[1]]
        return none, texts, len(h.llama.asked)
    assert house(steps) == (0, ["Hello."] * 3, 3)

def test_a_conversation_is_told_the_model_is_down_and_the_rest_get_an_error(house):
    async def steps(h):
        h.llama.error = 503
        loading = await h.ask()
        h.llama.error = 500
        broken = (await h.ask())[0]
        await h.stop_llama()
        down = [(await h.ask(stream=s))[:2] for s in (True, False)]
        others = [(await h.ask(tools=False))[0], (await h.ask(headers={"X-Route-Check": "1"}))[0]]
        return loading[:2], broken, down, others, await h.status()

    loading, broken, down, others, after = house(steps)
    assert loading == (200, primer.LOADING) and broken == 500
    assert down == [(200, primer.DOWN)] * 2 and others == [502, 502]
    assert after["last"]["outcome"] == "failed" and after["failure"]["why"] == "it couldn't be reached"


def test_a_machine_that_is_off_is_given_up_on(house, monkeypatch):
    monkeypatch.setattr(primer, "CONNECT_SECONDS", 0.2)

    async def steps(h):
        loop = asyncio.get_running_loop()
        connect = loop.sock_connect

        async def silent(sock, address):
            if address[0] == "192.0.2.1":
                await asyncio.sleep(5)
            await connect(sock, address)
        monkeypatch.setattr(loop, "sock_connect", silent)
        h.primer.upstream = "http://192.0.2.1:8080"  # an address no one has
        return (await h.ask())[:2]
    assert house(steps) == (200, primer.DOWN)