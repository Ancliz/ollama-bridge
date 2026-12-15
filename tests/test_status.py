"""What /status says while the model works, after, and when it can't be reached."""

import asyncio, time

import pytest

import primer, status
from conftest import until

RESULT = [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "HassTurnOff", "arguments": {}}}]},
          {"role": "tool", "content": "done"}]


def test_idle_then_an_answer(house):
    async def steps(h):
        before = await h.status()
        await h.ask()
        return before, await h.status()

    before, after = house(steps)
    assert before["version"] == primer.VERSION
    assert before["server"] == "up" and before["model"] == "tiny:1b" and before["busy"] is None and before["last"] is None
    assert before["say"]["reachable"] == "The language model is up and idle."
    assert before["say"]["doing"] == "The language model is idle."
    assert before["say"]["last"] == "It hasn't had a job since the primer started, under a second ago."
    assert before["say"]["failure"].startswith("It hasn't failed since the primer started")
    assert after["last"]["outcome"] == "answered" and not after["last"]["running"]
    assert after["say"]["last"] == "Its last job started just now. It took under a second."
    assert after["say"]["running"] == "Nothing's running. Its last job took under a second."
    assert after["say"]["speed"] == "Its last answer came at 45 tokens a second, after 1 second reading the question."
    assert after["say"]["model"] == "It's running tiny:1b."


def test_each_stage_while_it_works(house):
    async def steps(h):
        gates = [asyncio.Event() for _ in range(3)]
        h.llama.script = [gates[0], ("thinking", "Hmm."), gates[1], ("content", "Blue."), gates[2]]
        first = asyncio.create_task(h.ask())
        await until(lambda: h.llama.asked)
        stages, seen = [], []
        second = asyncio.create_task(h.ask("and at night?"))
        await until(lambda: len(h.primer.activity.active) == 2)
        for gate in gates:
            now = await h.status()
            stages.append(now["busy"]["stage"])
            seen.append(now)
            reply = h.primer.activity.active[0][1]
            before = len(reply.content)
            gate.set()
            await until(lambda: len(reply.content) > before or not h.primer.activity.active)
        await asyncio.gather(first, second)
        return stages, seen, await h.status()

    stages, seen, after = house(steps)
    assert stages == ["reading", "thinking", "answering"] and after["busy"] is None
    assert seen[0]["busy"]["waiting"] == 1
    assert seen[1]["say"]["doing"] == "It's thinking. It's been going for under a second. 1 more is waiting."
    assert seen[1]["say"]["reachable"] == "The language model is up, and thinking."
    assert seen[1]["say"]["last"].endswith("It's still going.")


def test_a_tools_result_carries_the_same_job_on(house, monkeypatch):
    async def steps(h):
        h.llama.script = [("tool", "HassTurnOff")]
        await h.ask("turn it off")
        during = await h.status()
        began = h.primer.activity.last.began
        h.llama.script = [("content", "Done.")]
        await h.ask("turn it off", *RESULT)
        same = h.primer.activity.last.began == began
        h.llama.script = [("tool", "HassTurnOff")]
        await h.ask("and the fan")
        monkeypatch.setattr(status, "TOOL_SECONDS", 0)  # Home Assistant never comes back
        return during, same, h.primer.activity.last.began == began, await h.status()

    during, same, still, after = house(steps)
    assert during["busy"]["stage"] == "tool" and during["say"]["doing"].startswith("It's waiting on a tool.")
    assert same and not still and after["busy"] is None


def test_the_routing_check_is_not_the_last_job(house):
    async def steps(h):
        await h.ask(headers={"X-Route-Check": "1"})
        return await h.status()
    assert house(steps)["last"] is None


def test_loading_and_unreachable(house):
    async def steps(h):
        h.llama.health = h.llama.error = 503
        await h.ask()
        loading = await h.status()
        await h.stop_llama()
        await h.ask()
        return loading, await h.status()

    loading, gone = house(steps)
    assert loading["server"] == "loading" and loading["say"]["reachable"] == "The language model is still loading."
    assert loading["failure"]["why"] == "it was still loading"
    assert gone["server"] == "unreachable" and gone["model"] is None
    assert gone["say"]["reachable"] == gone["say"]["doing"] == "The language model isn't reachable: llama-server isn't answering."
    assert gone["say"]["failure"] == "It last failed just now: it couldn't be reached."
    assert gone["say"]["last"].endswith("It failed after under a second.")


def test_a_server_that_hangs_counts_as_unreachable(house, monkeypatch):
    monkeypatch.setattr(status, "CHECK_SECONDS", 0.1)

    async def steps(h):
        async def hang(*args, **kwargs):
            await asyncio.sleep(1)
        stuck = await asyncio.start_server(lambda r, w: hang(), "127.0.0.1", 0)
        h.primer.upstream = f"http://127.0.0.1:{stuck.sockets[0].getsockname()[1]}"
        began = time.monotonic()
        found = await h.status()
        stuck.close()
        return found["server"], time.monotonic() - began

    server, took = house(steps)
    assert server == "unreachable" and took < 1


@pytest.mark.parametrize("slots, elsewhere", [([{"is_processing": True}], True), ([{"is_processing": False}], False),
                                              (None, False), ({"odd": 1}, False)])
def test_work_from_elsewhere_shows_if_slots_are_served(house, slots, elsewhere):
    async def steps(h):
        h.llama.slots = slots
        return await h.status()

    found = house(steps)
    assert found["server"] == "up" and found["elsewhere"] is elsewhere
    assert ("didn't come from Home Assistant" in found["say"]["doing"]) is elsewhere


def test_nothing_asked_or_answered_is_in_it(house):
    async def steps(h):
        await h.ask("what's in the safe?")
        return str(await h.status())
    found = house(steps)
    assert "safe" not in found and "Hello" not in found


@pytest.mark.parametrize("seconds, said", [(0.2, "under a second"), (1, "1 second"), (59, "59 seconds"), (60, "1 minute"),
                                           (150, "2 minutes"), (3600, "60 minutes"), (7300, "2 hours"), (200000, "2 days")])
def test_stretches_of_time(seconds, said):
    assert status.length(seconds) == said