"""One shared password for the whole site (login page + signed cookie).

Active when REQUIRE_PASSWORD is true. If no APP_PASSWORD is set then, every request is refused,
so a public deployment can never be open by mistake.
"""
import asyncio
import hashlib
import hmac
import html
import time
from urllib.parse import parse_qs

from starlette.datastructures import Headers
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response

from app.config import settings

COOKIE = "citelens_session"
MAX_AGE = 7 * 24 * 3600
OPEN_PATHS = {"/livez"}


def _key() -> bytes:
    return hashlib.sha256(b"citelens-session|" + settings.APP_PASSWORD.encode()).digest()


def make_token(now: float | None = None) -> str:
    exp = str(int((now or time.time()) + MAX_AGE))
    return f"{exp}.{hmac.new(_key(), exp.encode(), hashlib.sha256).hexdigest()}"


def valid_token(token: str, now: float | None = None) -> bool:
    exp, _, sig = token.partition(".")
    if not (exp.isascii() and exp.isdigit() and sig):
        return False
    good = hmac.new(_key(), exp.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(sig.encode(), good.encode()) and int(exp) > (now or time.time())


def _page(error: str = "", status: int = 200) -> HTMLResponse:
    msg = f'<p class="e" role="alert">{html.escape(error)}</p>' if error else ""
    return HTMLResponse(f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sign in</title><style>*{{box-sizing:border-box}}body{{margin:0;min-height:100vh;display:grid;place-items:center;font:16px system-ui,sans-serif;background:#0b0d16;color:#e8eaf2;padding:20px}}
form{{width:min(360px,100%);padding:32px;border-radius:24px;background:#151929;border:1px solid #2a2f45}}h1{{margin:0 0 6px;font-size:22px}}p{{margin:0 0 20px;color:#9aa0b5;font-size:14px}}.e{{color:#fca5a5}}
label{{display:block;font-size:13px;font-weight:600;margin-bottom:7px}}input{{width:100%;height:46px;padding:0 14px;border-radius:13px;border:1px solid #3a4060;background:#0b0d16;color:inherit;font:inherit}}
button{{width:100%;height:46px;margin-top:16px;border:0;border-radius:13px;font:inherit;font-weight:700;color:#fff;background:#6d4aff;cursor:pointer}}input:focus,button:focus{{outline:2px solid #a78bfa;outline-offset:2px}}</style>
<form method="post" action="/login"><h1>Sign in</h1><p>Enter the password you were given.</p>{msg}<label for="p">Password</label>
<input id="p" name="password" type="password" autocomplete="current-password" autofocus required><button>Continue</button></form></html>""",
                        status_code=status, headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})


class PasswordGate:
    """Pure ASGI middleware, so streamed answers pass through untouched."""

    def __init__(self, app) -> None:
        self.app = app
        self.lock = asyncio.Lock()
        self.waiting = 0

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan" or not settings.REQUIRE_PASSWORD:
            return await self.app(scope, receive, send)
        if scope["type"] != "http":  # the app has no websockets
            return await send({"type": "websocket.close", "code": 1008})
        if scope["path"] in OPEN_PATHS:
            return await self.app(scope, receive, send)
        response = await self._check(scope, receive)
        if response is None:
            return await self.app(scope, receive, send)
        return await response(scope, receive, send)

    async def _check(self, scope, receive) -> Response | None:
        """None means the request may continue."""
        headers = Headers(scope=scope)
        if len(settings.APP_PASSWORD) < 12:
            return Response("APP_PASSWORD must be set (12+ characters).", 503, media_type="text/plain")
        if scope["path"] == "/login":
            return await self._login(scope, receive, headers)
        if headers.get("sec-fetch-site") == "cross-site" and scope["method"] not in ("GET", "HEAD"):
            return JSONResponse({"detail": "Cross-site request refused"}, 403)
        cookies = dict(c.strip().partition("=")[::2] for c in headers.get("cookie", "").split(";"))
        if valid_token(cookies.get(COOKIE, "")):
            return None
        if scope["method"] == "GET" and "text/html" in headers.get("accept", ""):
            return RedirectResponse("/login", 303, headers={"Cache-Control": "no-store"})
        return JSONResponse({"detail": "Please sign in again (reload the page)."}, 401, headers={"Cache-Control": "no-store"})

    async def _login(self, scope, receive, headers: Headers) -> Response:
        if scope["method"] == "GET":
            return _page()
        if scope["method"] != "POST":
            return Response(status_code=405)
        body, more = b"", True
        while more:
            m = await receive()
            if m["type"] == "http.disconnect":
                return Response(status_code=400)
            body += m.get("body", b"")
            more = m.get("more_body", False)
            if len(body) > 4096:
                return Response(status_code=413)
        given = parse_qs(body.decode("utf-8", "replace")).get("password", [""])[0]
        if self.waiting >= 20:
            return _page("Too many attempts. Try again in a minute.", 429)
        self.waiting += 1
        try:
            async with self.lock:  # at most one wrong guess per second, for everyone together
                ok = hmac.compare_digest(hashlib.sha256(given.encode()).digest(),
                                         hashlib.sha256(settings.APP_PASSWORD.encode()).digest())
                if not ok:
                    await asyncio.sleep(1)
        finally:
            self.waiting -= 1
        if not ok:
            return _page("That password is not correct.", 401)
        res = RedirectResponse("/", 303, headers={"Cache-Control": "no-store"})
        secure = scope.get("scheme") == "https" or headers.get("x-forwarded-proto", "").startswith("https")
        res.set_cookie(COOKIE, make_token(), max_age=MAX_AGE, httponly=True, samesite="lax", secure=secure, path="/")
        return res
