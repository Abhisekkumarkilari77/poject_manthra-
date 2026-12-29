"""Call a FastAPI app without a server (the installed starlette test client does not fit the installed httpx)."""
import asyncio

import httpx


class Client:
    def __init__(self, app):
        self.app = app

    def request(self, method, url, **kw):
        async def go():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://local", timeout=300) as c:
                return await c.request(method, url, **kw)
        return asyncio.run(go())

    def get(self, url, **kw):
        return self.request("GET", url, **kw)

    def post(self, url, **kw):
        return self.request("POST", url, **kw)
