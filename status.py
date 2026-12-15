"""What the model is doing, so a question about it can be answered without it: whether llama-server is
reachable, what it's working on and for how long, and how its last job went.

A job is a whole answer: the request for a question, and the ones that carry it on with the results of
the tools the model called. Kept in memory, since a restart has nothing running. Only times, counts and
why something failed are kept, never what was asked or answered."""

import asyncio, hashlib, re, time
from datetime import datetime

import aiohttp

# How long llama-server has to say how it is
CHECK_SECONDS = 2
# After a reply that calls a tool, how long the job counts as still going without Home Assistant coming
# back with the result
TOOL_SECONDS = 15

STAGES = {"waiting": "waiting its turn", "reading": "reading the question", "thinking": "thinking",
          "answering": "answering", "tool": "waiting on a tool"}


class Job:
    """One answer, over the requests it takes."""

    def __init__(self, key):
        self.key = key
        self.began = time.monotonic()
        self.ended = None  # when its latest request ended, or None while one runs
        self.outcome = None  # "answered", "tool" (to be carried on), "failed" or "gone" (no one was listening any more)

    def running(self):
        return self.ended is None or (self.outcome == "tool" and time.monotonic() - self.ended < TOOL_SECONDS)

    def seconds(self):
        return (time.monotonic() if self.running() else self.ended) - self.began


class Activity:
    def __init__(self):
        self.began = time.monotonic()
        self.active = []  # (job, reply) for each request running, oldest first
        self.last = None  # the latest job that wasn't a test
        self.speed = None  # of the latest reply: tokens a second, and seconds spent reading
        self.failure = None  # the latest: when, and why

    def start(self, chat, reply, test=False):
        """A request begins. One ending in a tool's result carries on the job for the same question."""
        messages = chat.get("messages") or []
        asked = [str(m.get("content")) for m in messages if m.get("role") == "user"]
        key = (len(asked), hashlib.sha256((asked[-1] if asked else "").encode()).digest())
        carries_on = bool(messages) and messages[-1].get("role") == "tool"
        job = self.last if carries_on and self.last is not None and self.last.key == key and not test else Job(key)
        job.ended = job.outcome = None
        if not test:
            self.last = job
        work = (job, reply)
        self.active.append(work)
        return work

    def end(self, work, outcome, why=None):
        """The request is over. `why` is what went wrong, for "failed"."""
        job, reply = work
        self.active.remove(work)
        job.ended, job.outcome = time.monotonic(), outcome
        if outcome == "failed":
            self.failure = (job.ended, why)
        t = reply.timings
        if t.get("predicted_n") and t.get("predicted_ms"):
            self.speed = (t["predicted_n"] / t["predicted_ms"] * 1000, t.get("prompt_ms", 0) / 1000)

    def doing(self):
        """What it's working on: (its job, the stage it's at), or None."""
        if self.active:
            job, reply = self.active[0]
            stage = ("answering" if any(reply.content) or reply.calls else "thinking" if any(reply.thinking) else "reading")
            return job, stage
        if self.last is not None and self.last.running():
            return self.last, "tool"
        return None

    def report(self, server, model, elsewhere):
        """Everything, as ages in seconds, with the sentences to say about it."""
        now, doing, last = time.monotonic(), self.doing(), self.last
        data = {
            "server": server, "model": model, "up_seconds": round(now - self.began, 1),
            "busy": {"stage": doing[1], "seconds": round(doing[0].seconds(), 1),
                     "waiting": max(0, len(self.active) - 1)} if doing else None,
            "elsewhere": elsewhere and doing is None,
            "last": {"ago": round(now - last.began, 1), "seconds": round(last.seconds(), 1), "running": last.running(),
                     "outcome": None if last.running() else last.outcome} if last is not None else None,
            "speed": {"tokens_per_second": round(self.speed[0], 1), "reading_seconds": round(self.speed[1], 1)} if self.speed else None,
            "failure": {"ago": round(now - self.failure[0], 1), "why": self.failure[1]} if self.failure else None
        }
        return {**data, "say": {name: say(data) for name, say in SAY.items()}}


async def check(session, upstream):
    """How llama-server is: ("up", "loading" or "unreachable", its model or None, whether it's busy). It
    counts work that didn't come through here only if it serves /slots, which it may not."""
    async def get(path):
        async with session.get(upstream + path, timeout=aiohttp.ClientTimeout(total=CHECK_SECONDS)) as up:
            return up.status, await up.json(content_type=None)
    health, models, slots = await asyncio.gather(get("/health"), get("/v1/models"), get("/slots"), return_exceptions=True)
    if isinstance(health, ValueError):  # it answered, with something else
        server = "up"
    elif isinstance(health, BaseException):
        return "unreachable", None, False
    else:
        server = "loading" if health[0] == 503 else "up"
    try:
        model = models[1]["data"][0]["id"]
    except (TypeError, KeyError, IndexError):
        model = None
    try:
        busy = slots[0] == 200 and any(s.get("is_processing") for s in slots[1])
    except (TypeError, AttributeError):
        busy = False
    return server, model, busy


# The sentences. None starts with yes or no, since "is it up?", "is it down?" and "what's it doing?" share them

def length(seconds):
    """A stretch of time as it's said: "8 seconds", "2 minutes", "3 hours"."""
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= 1.5 * size or (unit == "minute" and seconds >= 60):
            count = round(seconds / size)
            return f"{count} {unit}{'' if count == 1 else 's'}"
    count = round(seconds)
    return "under a second" if count < 1 else f"{count} second{'' if count == 1 else 's'}"


def at(ago):
    """When something was: "at 14:05, 3 minutes ago", with the day if it wasn't today."""
    if ago < 20:
        return "just now"
    when, now = datetime.fromtimestamp(time.time() - ago), datetime.now()
    day = "" if when.date() == now.date() else f" on {when:%A}"
    return f"at {when.hour}:{when:%M}{day}, {length(ago)} ago"


def not_up(data):
    return {"unreachable": "The language model isn't reachable: llama-server isn't answering.",
            "loading": "The language model is still loading."}.get(data["server"])


def say_doing(data):
    if data["busy"]:
        stage, more = STAGES[data["busy"]["stage"]], data["busy"]["waiting"]
        waiting = f" {more} more {'is' if more == 1 else 'are'} waiting." if more else ""
        return f"It's {stage}. It's been going for {length(data['busy']['seconds'])}.{waiting}"
    if data["elsewhere"]:
        return "It's busy with something that didn't come from Home Assistant."
    return not_up(data) or "The language model is idle."


def say_reachable(data):
    if problem := not_up(data):
        return problem
    if data["busy"]:
        return f"The language model is up, and {STAGES[data['busy']['stage']]}."
    return "The language model is up" + (", and busy." if data["elsewhere"] else " and idle.")


def say_last(data):
    last = data["last"]
    if last is None:
        return f"It hasn't had a job since the primer started, {length(data['up_seconds'])} ago."
    began = f"Its last job started {at(last['ago'])}."
    if last["running"]:
        return f"{began} It's still going."
    return f"{began} " + {"failed": f"It failed after {length(last['seconds'])}.",
                          "gone": f"It was cut off after {length(last['seconds'])}."}.get(
        last["outcome"], f"It took {length(last['seconds'])}.")


def say_running(data):
    last = data["last"]
    if data["busy"]:
        return f"{length(data['busy']['seconds'])} so far.".capitalize()
    if last is None:
        return say_last(data)
    return f"Nothing's running. Its last job took {length(last['seconds'])}."


def say_speed(data):
    if data["speed"] is None:
        return "It hasn't answered anything since the primer started, so I can't tell."
    return (f"Its last answer came at {round(data['speed']['tokens_per_second'])} tokens a second, after "
            f"{length(data['speed']['reading_seconds'])} reading the question.")


def say_model(data):
    return f"It's running {data['model']}." if data["model"] else not_up(data) or "llama-server didn't say which model it has."


def say_failure(data):
    if data["failure"] is None:
        return f"It hasn't failed since the primer started, {length(data['up_seconds'])} ago."
    return f"It last failed {at(data['failure']['ago'])}: {data['failure']['why']}."


SAY = {"reachable": say_reachable, "doing": say_doing, "last": say_last, "running": say_running, "speed": say_speed,
       "model": say_model, "failure": say_failure}

# The questions it's asked

LLM = r"(?:(?:the|our|my|your) )?(?:(?:local|house) )?(?:llm|l l m|lm|language model|local model|llama server|llama)(?: server)?"
NOW = r"(?: (?:right now|now|at the moment|currently|today))?"
ABOUT = {name: [re.compile(p.replace("LLM", LLM) + NOW) for p in patterns] for name, patterns in {
    "reachable": [r"(?:is|are) LLM (?:still )?(?:reachable|up|up and running|online|offline|down|alive|dead|available|there|ok|okay"
                  r"|working|responding|loaded|running)",
                  r"can (?:you|we|i) (?:reach|ping|get to) LLM", r"(?:check|ping) (?:on )?LLM", r"(?:what's|what is) LLM's status",
                  r"(?:(?:what's|what is) )?the status of LLM", r"LLM status"],
    "doing": [r"is LLM (?:still )?(?:thinking|busy|idle|doing anything)", r"is it (?:still )?(?:thinking|busy thinking)",
              r"(?:what's|what is) LLM (?:doing|up to|working on)"],
    "last": [r"when did LLM(?: last)? (?:start|begin|run|get)(?: (?:its|the|a))?(?: (?:last|latest|current))?(?: (?:job|question|request))?",
             r"when did it (?:last )?(?:start|begin|run|get) (?:its|the|a) (?:last |latest |current )?(?:job|question|request)",
             r"when did (?:its|LLM's) (?:last|latest|current) (?:job|question|request) (?:start|begin|run)",
             r"when was (?:LLM last used|LLM's (?:last|latest) (?:job|question|request))"],
    "running": [r"how long has LLM been (?:running|thinking|working|going|busy)", r"how long has it been thinking",
                r"how long (?:has|did) (?:its|LLM's) (?:last|latest|current) (?:job|question|request|answer) (?:been (?:running|going)|take|run)"],
    "speed": [r"how (?:fast|slow|quick) is LLM(?: running)?", r"what speed is LLM(?: running)?(?: at)?"],
    "model": [r"(?:what|which) model is LLM(?: (?:running|using))?", r"(?:what|which) (?:llm|language model|local model) is (?:running|loaded)"],
    "failure": [r"when did LLM last (?:fail|crash|break|go down)", r"has LLM (?:failed|crashed)(?: recently| lately)?"]
}.items()}
POLITE = re.compile(r"^(?:(?:hey|hi|ok|okay|please|so|and|can you tell me|could you tell me|do you know|tell me) )+| please$")


def about(question):
    """Which of SAY a question asks for, or None if it isn't about the model itself. Strict, since anything it
    takes never reaches the model: the whole question has to match, and name the model or its job."""
    words = re.sub(r"[^a-z0-9' ]+", " ", question.lower().replace("\u2019", "'"))
    words = POLITE.sub("", " ".join(words.split()))
    return next((name for name, patterns in ABOUT.items() if any(p.fullmatch(words) for p in patterns)), None)