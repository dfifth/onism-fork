"""What every HTTP request onism makes has in common: who it says it is, and what it says about a refusal.

A server that sits behind a firewall for scripts can refuse the default client name of the standard library with a bare 403
before the API sees the request, so onism names itself. A refusal usually says why in a short body ("rate limit reached",
"model not found"); that sentence is kept, unless it looks like it holds a credential.
"""

from . import __version__
from .sensitive import find_secrets

USER_AGENT = f"onism/{__version__}"
MAX_BODY_CHARS = 200


def with_user_agent(headers):
    """The headers with onism's own User-Agent first, so a User-Agent in `headers` replaces it."""
    return {"User-Agent": USER_AGENT, **headers}


def refusal_reason(error):
    """The first line of the body of an HTTPError, cut to MAX_BODY_CHARS, or "" when it is empty, unreadable or looks like a credential."""
    try:
        text = error.read(4 * MAX_BODY_CHARS).decode("utf-8", errors="replace")
    except (OSError, ValueError):
        return ""
    line = next((part.strip() for part in text.splitlines() if part.strip()), "")
    if not line or find_secrets(line):
        return ""
    return line[:MAX_BODY_CHARS]
