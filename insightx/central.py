"""Server-side Gemini configuration and process-local request budget."""
import os
import time
from collections import deque
from threading import Lock

_DEFAULT = "gemini-3.5-flash-lite"
_requests = deque()
_lock = Lock()

def setting(name, default=""):
    value = os.environ.get(name)
    if value is not None:
        return value.strip()
    try:
        import streamlit as st
        return str(st.secrets.get(name, default)).strip()
    except (FileNotFoundError, KeyError):
        return default

def central_key():
    return setting("GEMINI_API_KEY")

def central_model():
    return setting("GEMINI_MODEL", _DEFAULT) or _DEFAULT

def reserve(key):
    """Bound all calls using the configured shared credential, including failures."""
    shared = central_key()
    if not shared or key != shared:
        return
    try:
        minute = int(setting("GEMINI_REQUESTS_PER_MINUTE", "10"))
        day = int(setting("GEMINI_REQUESTS_PER_DAY", "300"))
        if not (1 <= minute <= day <= 100000):
            raise ValueError
    except ValueError:
        raise RuntimeError("Invalid server Gemini request budget. Contact the administrator.") from None
    now = time.monotonic()
    with _lock:
        while _requests and _requests[0] <= now - 86400:
            _requests.popleft()
        if len(_requests) >= day or sum(t > now-60 for t in _requests) >= minute:
            raise RuntimeError("Shared Gemini request limit reached. Try later or use offline analysis.")
        _requests.append(now)
