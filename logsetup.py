"""Logging to several sinks, each with its own level, format and filters, set in a JSON file.

The config is read from $LOG_CONFIG, else logging.json next to the app. Without one, logs go to the
console as text. A sink is one of:

    {"type": "console", "format": "text" | "json"}
    {"type": "file", "dir": "logs", "name": "<service>", "maxMb": 10, "keep": 5}
    {"type": "loki", "url": "http://loki:3100", "labels": {...}, "username": ..., "password": ...,
     "headers": {...}, "batchSize": 500, "batchSeconds": 1, "buffer": 10000, "timeout": 5}
    {"type": "syslog", "host": "alloy", "port": 601 | 514 | 6514, "protocol": "tcp" | "udp" | "tls",
     "facility": "user", "buffer": 10000, "timeout": 5}

Every sink also takes:
    "level"    lowest level it writes (debug, info, warning, error, critical); default $LOG_LEVEL or info
    "format"   "text" or "json"; console defaults to text, every other sink to json
    "include"  logger name prefixes to write, such as ["aiohttp.access"]; default all
    "exclude"  logger name prefixes to skip

The top level takes "sinks", "service" (the name in Loki labels and syslog, default the app's) and
"levels", a map of logger names to their own lowest level, such as {"aiohttp.access": "warning"}.

Network sinks never hold up the app. Lines wait in a buffer and a background thread sends them; while
the far end is down they are retried, and once the buffer is full the oldest are dropped.
"""

import collections, json, logging, logging.handlers, os, socket, ssl, sys, threading, urllib.error, urllib.request
from base64 import b64encode
from datetime import UTC, datetime

LEVELS = {"debug": logging.DEBUG, "info": logging.INFO, "warning": logging.WARNING, "warn": logging.WARNING,
          "error": logging.ERROR, "critical": logging.CRITICAL, "fatal": logging.CRITICAL}

# LogRecord attributes; anything else on a record came from extra= and goes into JSON lines
RECORD_FIELDS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}

SYSLOG_FACILITIES = {"kern": 0, "user": 1, "daemon": 3, "auth": 4, "syslog": 5, "local0": 16, "local1": 17,
                     "local2": 18, "local3": 19, "local4": 20, "local5": 21, "local6": 22, "local7": 23}
SYSLOG_PORTS = {"tcp": 601, "udp": 514, "tls": 6514}
UDP_MAX = 65000
SYSLOG_SEVERITY = {logging.DEBUG: 7, logging.INFO: 6, logging.WARNING: 4, logging.ERROR: 3, logging.CRITICAL: 2}


class ConfigError(ValueError):
    pass


class Rejected(Exception):
    """The far end refused a batch for good, so retrying it would never succeed."""


class JsonFormatter(logging.Formatter):
    """One JSON object per line, with any extra= fields alongside the message."""

    def format(self, record):
        line = {"time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
                "level": record.levelname.lower(), "logger": record.name, "msg": record.getMessage()}
        line.update((k, v) for k, v in vars(record).items() if k not in RECORD_FIELDS and k not in line)
        if record.exc_info:
            line["exc"] = self.formatException(record.exc_info)
        elif record.exc_text:
            line["exc"] = record.exc_text
        return json.dumps(line, default=str, ensure_ascii=False)


TEXT = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")


class NameFilter(logging.Filter):
    def __init__(self, include, exclude):
        super().__init__()
        self.include, self.exclude = tuple(include or ()), tuple(exclude or ())

    def filter(self, record):
        def matches(prefixes):
            return any(record.name == p or record.name.startswith(p + ".") for p in prefixes)
        return (not self.include or matches(self.include)) and not matches(self.exclude)


class NetworkHandler(logging.Handler):
    """Formats lines on the caller's thread and sends them in batches from a background thread."""

    retry_max = 30  # seconds between attempts once the far end has been down a while

    def __init__(self, buffer, batch_size=500, batch_seconds=1.0):
        super().__init__()
        self.queue = collections.deque(maxlen=buffer)
        self.batch_size, self.batch_seconds = batch_size, batch_seconds
        self.dropped, self.failing = 0, False
        self.wake, self.stopping = threading.Event(), False
        self.thread = threading.Thread(target=self.run, name=type(self).__name__, daemon=True)
        self.thread.start()

    def emit(self, record):
        try:
            entry = self.entry(record, self.format(record))
        except Exception:
            self.handleError(record)
            return
        if len(self.queue) == self.queue.maxlen:
            self.dropped += 1
        self.queue.append(entry)
        if len(self.queue) >= self.batch_size:
            self.wake.set()

    def entry(self, record, line):
        return line

    def send(self, batch):
        raise NotImplementedError

    def describe(self):
        raise NotImplementedError

    def run(self):
        batch, delay = [], 0
        while True:
            self.wake.wait(delay or self.batch_seconds)
            self.wake.clear()
            while batch or self.queue:
                if not batch:
                    while self.queue and len(batch) < self.batch_size:
                        batch.append(self.queue.popleft())
                try:
                    self.send(batch)
                except Rejected as err:
                    warn(f"{self.describe()} refused {len(batch)} lines: {err}")
                except Exception as err:
                    if not self.failing:
                        warn(f"{self.describe()} failed, retrying: {err}")
                    self.failing, delay = True, min(max(delay * 2, 1), self.retry_max)
                    break
                else:
                    if self.failing:
                        warn(f"{self.describe()} working again")
                if self.dropped:
                    warn(f"{self.describe()} dropped {self.dropped} lines because its buffer was full")
                batch, self.failing, self.dropped, delay = [], False, 0, 0
            if self.stopping:
                return

    def close(self):
        # Give the thread a moment to send what's left
        self.stopping = True
        self.wake.set()
        self.thread.join(timeout=3)
        super().close()


class LokiHandler(NetworkHandler):
    """Pushes to Loki's HTTP API, one stream per level."""

    def __init__(self, url, labels, username=None, password=None, headers=None, timeout=5, **kwargs):
        self.url = url.rstrip("/") + "/loki/api/v1/push"
        self.labels, self.timeout = labels, timeout
        self.headers = {"Content-Type": "application/json", **(headers or {})}
        if username is not None:
            self.headers["Authorization"] = "Basic " + b64encode(f"{username}:{password or ''}".encode()).decode()
        super().__init__(**kwargs)

    def entry(self, record, line):
        return record.levelname.lower(), str(int(record.created * 1e9)), line

    def send(self, batch):
        streams = {}
        for level, ts, line in batch:
            streams.setdefault(level, []).append([ts, line])
        body = {"streams": [{"stream": {**self.labels, "level": level}, "values": values}
                            for level, values in streams.items()]}
        request = urllib.request.Request(self.url, json.dumps(body).encode(), self.headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout):
                pass
        except urllib.error.HTTPError as err:
            # 4xx other than rate limiting means these lines will never be accepted
            if 400 <= err.code < 500 and err.code != 429:
                raise Rejected(f"HTTP {err.code}: {err.read(500).decode(errors='replace')}") from err
            raise

    def describe(self):
        return f"loki {self.url}"


class SyslogHandler(NetworkHandler):
    """RFC 5424 syslog. TCP and TLS use octet-counted framing, which Alloy's syslog listener expects."""

    def __init__(self, host, port, protocol, facility, app_name, hostname, timeout=5, **kwargs):
        self.address, self.protocol, self.timeout = (host, port), protocol, timeout
        # RFC 5424 header fields are printable ASCII without spaces
        self.facility, self.app_name, self.hostname = facility, syslog_field(app_name, 48), syslog_field(hostname, 255)
        self.sock = None
        super().__init__(batch_size=100, batch_seconds=0.2, **kwargs)

    def entry(self, record, line):
        pri = self.facility * 8 + SYSLOG_SEVERITY.get(record.levelno, 7 if record.levelno < logging.INFO else 3)
        ts = datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        return f"<{pri}>1 {ts} {self.hostname} {self.app_name} {os.getpid()} - - {line}".encode()

    def connect(self):
        if self.protocol == "udp":
            return socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock = socket.create_connection(self.address, timeout=self.timeout)
        if self.protocol == "tls":
            sock = ssl.create_default_context().wrap_socket(sock, server_hostname=self.address[0])
        return sock

    def send(self, batch):
        if self.sock is None:
            self.sock = self.connect()
        try:
            if self.protocol == "udp":
                for message in batch:
                    self.sock.sendto(message[:UDP_MAX], self.address)
            else:
                self.sock.sendall(b"".join(b"%d %s" % (len(m), m) for m in batch))
        except OSError:
            self.sock.close()
            self.sock = None
            raise

    def describe(self):
        return f"syslog {self.protocol}://{self.address[0]}:{self.address[1]}"

    def close(self):
        super().close()
        if self.sock:
            self.sock.close()


class RollingFileHandler(logging.handlers.RotatingFileHandler):
    def describe(self):
        return f"file {self.baseFilename}"


def syslog_field(value, length):
    return "".join(c if 33 <= ord(c) <= 126 else "_" for c in value)[:length] or "-"


def warn(message):
    # Problems with logging itself go to stderr, never back through logging
    print(f"logsetup: {message}", file=sys.stderr, flush=True)


def fail(where, message):
    raise ConfigError(f"log config {where}: {message}" if where else f"log config: {message}")


def level(value, where):
    if not isinstance(value, str) or value.lower() not in LEVELS:
        fail(where, "must be one of " + ", ".join(LEVELS))
    return LEVELS[value.lower()]


def number(spec, key, default, where, minimum=0):
    value = spec.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < minimum:
        fail(f"{where}.{key}", f"must be a number, at least {minimum}")
    return value


def string(spec, key, default, where):
    value = spec.get(key, default)
    if not isinstance(value, str) or not value:
        fail(f"{where}.{key}", "must be a non-empty string")
    return value


def string_map(spec, key, where):
    value = spec.get(key) or {}
    if not isinstance(value, dict) or not all(isinstance(v, str) for v in value.values()):
        fail(f"{where}.{key}", "must be an object of strings")
    return value


def build_sink(spec, where, base_dir, service, hostname, default_level):
    if not isinstance(spec, dict):
        fail(where, "must be an object")
    kind = spec.get("type")
    if kind not in ("console", "file", "loki", "syslog"):
        fail(f"{where}.type", 'must be "console", "file", "loki" or "syslog"')
    fmt = spec.get("format", "text" if kind == "console" else "json")
    if fmt not in ("text", "json"):
        fail(f"{where}.format", 'must be "text" or "json"')
    for key in ("include", "exclude"):
        if not isinstance(spec.get(key, []), list) or not all(isinstance(n, str) for n in spec.get(key, [])):
            fail(f"{where}.{key}", "must be a list of logger names")
    min_level = level(spec["level"], f"{where}.level") if "level" in spec else default_level
    buffer = int(number(spec, "buffer", 10000, where, 1))
    timeout = number(spec, "timeout", 5, where, 0.1)

    if kind == "console":
        handler = logging.StreamHandler(sys.stderr)
        handler.describe = lambda: "console"
    elif kind == "file":
        name = string(spec, "name", service, where)
        directory = os.path.join(base_dir, string(spec, "dir", os.environ.get("LOG_DIR", "logs"), where))
        os.makedirs(directory, exist_ok=True)
        handler = RollingFileHandler(os.path.join(directory, name + ".jsonl"), encoding="utf-8",
                                     maxBytes=int(number(spec, "maxMb", 10, where, 0.01) * 1024 * 1024),
                                     backupCount=int(number(spec, "keep", 5, where, 1)))
        # Each run starts a fresh file, so earlier runs stay separate and count towards "keep"
        if os.path.getsize(handler.baseFilename):
            handler.doRollover()
    elif kind == "loki":
        if not all(isinstance(spec.get(k, ""), str) for k in ("username", "password")):
            fail(where, "username and password must be strings")
        labels = {"service": service, "host": hostname, **string_map(spec, "labels", where)}
        handler = LokiHandler(string(spec, "url", None, where), labels, spec.get("username"), spec.get("password"),
                              string_map(spec, "headers", where), timeout, buffer=buffer,
                              batch_size=int(number(spec, "batchSize", 500, where, 1)),
                              batch_seconds=number(spec, "batchSeconds", 1, where, 0.05))
    elif kind == "syslog":
        protocol = spec.get("protocol", "tcp")
        if protocol not in ("tcp", "udp", "tls"):
            fail(f"{where}.protocol", 'must be "tcp", "udp" or "tls"')
        facility = spec.get("facility", "user")
        if facility not in SYSLOG_FACILITIES:
            fail(f"{where}.facility", "must be one of " + ", ".join(SYSLOG_FACILITIES))
        handler = SyslogHandler(string(spec, "host", None, where), int(number(spec, "port", SYSLOG_PORTS[protocol], where, 1)), protocol,
                                SYSLOG_FACILITIES[facility], service, hostname, timeout, buffer=buffer)

    handler.setFormatter(JsonFormatter() if fmt == "json" else TEXT)
    handler.setLevel(min_level)
    if spec.get("include") or spec.get("exclude"):
        handler.addFilter(NameFilter(spec.get("include"), spec.get("exclude")))
    handler.summary = f"{handler.describe()} ({fmt}, {logging.getLevelName(handler.level).lower()})"
    return handler


def setup(service, base_dir):
    """Set up the root logger from the config. Relative paths in it resolve against base_dir.

    Exits with a message naming the bad setting if the config is invalid.
    """
    path = os.environ.get("LOG_CONFIG") or os.path.join(base_dir, "logging.json")
    try:
        config = read_config(path, explicit=bool(os.environ.get("LOG_CONFIG")))
        default_level = level(os.environ.get("LOG_LEVEL", "info"), "LOG_LEVEL")
        service = string(config, "service", os.environ.get("LOG_SERVICE", service), "service")
        hostname = os.environ.get("LOG_HOST") or socket.gethostname()
        sinks = config.get("sinks", [{"type": "console"}])
        if not isinstance(sinks, list):
            fail("sinks", "must be a list")
        levels = string_map(config, "levels", "levels")
        handlers = [build_sink(s, f"sinks[{i}]", base_dir, service, hostname, default_level) for i, s in enumerate(sinks)]
        loggers = {name: level(value, f"levels.{name}") for name, value in levels.items()}
    except (ConfigError, OSError) as err:
        sys.exit(f"{err} ({path})")

    root = logging.getLogger()
    for handler in root.handlers[:]:
        root.removeHandler(handler)
    for handler in handlers:
        root.addHandler(handler)
    root.setLevel(min((h.level for h in handlers), default=logging.CRITICAL))
    for name, value in loggers.items():
        logging.getLogger(name).setLevel(value)

    logging.getLogger("logsetup").info("logging to %s", ", ".join(h.summary for h in handlers) or "nowhere")


def read_config(path, explicit):
    try:
        with open(path, encoding="utf-8") as f:
            config = json.load(f)
    except FileNotFoundError:
        if explicit:
            raise ConfigError("log config not found (LOG_CONFIG is set)") from None
        return {}
    except ValueError as err:
        raise ConfigError(f"log config is not valid JSON: {err}") from None
    if not isinstance(config, dict):
        fail("", "must be a JSON object")
    return config