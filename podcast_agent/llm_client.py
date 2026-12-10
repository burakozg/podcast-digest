"""Ask the homelab LLM manager which model a task should use.

Vendored byte-identically into each app from homelab/llm-manager/llm_client.py
(`homelab/vendor-check.sh` reports drift). Standard library only.

    r = resolve("security-digest/news", "digest", cache_dir="data")
    if r:                       # None = keep whatever your own config says
        model = r["chain"][0]["model"]

Order of preference, so a manager outage never stops an app:
  1. the manager's answer           (source "manager", written to the cache)
  2. the last answer, from disk     (source "cache")
  3. None                           the caller falls back to its config.yaml

The result is the manager's JSON plus "source" and, for a cache hit, "cached_at".
It never raises: a missing URL, a timeout, a 404 for an unassigned task and a
corrupt cache file all end in step 3 with a log line saying why.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

log = logging.getLogger("llm_client")
DEFAULT_URL = os.environ.get("LLM_MANAGER_URL", "")


def _cache_file(cache_dir: str | Path, app: str, task: str) -> Path:
    return Path(cache_dir) / f"llm-profile.{re.sub(r'[^A-Za-z0-9._-]', '_', app)}.{re.sub(r'[^A-Za-z0-9._-]', '_', task)}.json"


def resolve(app: str, task: str, cache_dir: str | Path, base_url: str | None = None,
            timeout: float = 2.0) -> dict | None:
    base = (base_url if base_url is not None else DEFAULT_URL).rstrip("/")
    path = _cache_file(cache_dir, app, task)
    if base:
        url = f"{base}/v1/resolve?{urllib.parse.urlencode({'app': app, 'task': task})}"
        try:
            with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310 - internal URL from config
                answer = json.load(resp)
            if not (isinstance(answer.get("chain"), list) and answer["chain"]):
                raise ValueError("answer has no chain")
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps({**answer, "cached_at": time.time()}))
                tmp.replace(path)
            except OSError as exc:
                log.warning("llm manager answer not cached (%s)", exc)
            return {**answer, "source": "manager"}
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                log.info("llm manager has no assignment for %s / %s; using local config", app, task)
                return None  # deliberately unassigned: a stale cache must not resurrect it
            log.warning("llm manager answered %s for %s / %s", exc.code, app, task)
        except (OSError, ValueError) as exc:
            log.warning("llm manager unreachable (%s); trying the cached answer", exc)
    try:
        cached = json.loads(path.read_text())
        if isinstance(cached.get("chain"), list) and cached["chain"]:
            return {**cached, "source": "cache"}
    except (OSError, ValueError):
        pass
    return None
