"""JSON compare-and-set storage over Redis HTTPS; memory implementation for tests only."""

import copy
import json
import threading
from urllib.request import HTTPRedirectHandler, Request, build_opener


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise OSError("Redirect refused")


class RedisRepository:
    CAS = """
local old = redis.call('GET', KEYS[1])
if (not old and ARGV[1] == '') or old == ARGV[1] then
 redis.call('SET', KEYS[1], ARGV[2], 'EX', ARGV[3]); return 1
end
return 0
"""

    def __init__(self, url, token, prefix="fakeddit-web:v1:"):
        from urllib.parse import urlsplit

        parsed = urlsplit(url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
            or parsed.path not in ("", "/")
        ):
            raise ValueError("Redis REST URL must be an HTTPS origin")
        self.url, self.token, self.prefix = url.rstrip("/"), token, prefix
        self.opener = build_opener(NoRedirect)

    def command(self, *args):
        request = Request(
            self.url,
            data=json.dumps(args, allow_nan=False).encode(),
            headers={"Authorization": "Bearer " + self.token, "Content-Type": "application/json"},
        )
        with self.opener.open(request, timeout=10) as response:
            value = json.load(response)
        if value.get("error"):
            raise OSError("State storage rejected command")
        return value.get("result")

    def read(self, key, default=None):
        raw = self.command("GET", self.prefix + key)
        return json.loads(raw) if raw else copy.deepcopy(default)

    def mutate(self, key, default, change, ttl=86400):
        for _ in range(12):
            raw = self.command("GET", self.prefix + key)
            state = json.loads(raw) if raw else copy.deepcopy(default)
            result = change(state)
            encoded = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if self.command("EVAL", self.CAS, 1, self.prefix + key, raw or "", encoded, ttl):
                return result
        raise OSError("State storage busy; retry later")


class MemoryRepository:
    """Inject explicitly in unit tests, never selected by deployment configuration."""

    def __init__(self):
        self.data, self.lock = {}, threading.RLock()

    def read(self, key, default=None):
        with self.lock:
            return copy.deepcopy(self.data.get(key, default))

    def mutate(self, key, default, change, ttl=86400):
        with self.lock:
            state = copy.deepcopy(self.data.get(key, default))
            result = change(state)
            self.data[key] = state
            return copy.deepcopy(result)
