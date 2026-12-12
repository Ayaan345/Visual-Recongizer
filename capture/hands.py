"""Screen-only browser controls. No page DOM, selectors, cookies, or text are read."""
from __future__ import annotations

from abc import ABC, abstractmethod
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image


ALLOWED_HOSTS = {"instagram.com", "www.instagram.com"}


def validate_instagram_url(value: str) -> str:
    url = value.strip()
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_HOSTS:
        raise ValueError("Target must be an HTTPS Instagram URL on instagram.com.")
    if not (parsed.path.startswith("/reel/") or parsed.path.startswith("/reels/")):
        raise ValueError("Target must be an individual Instagram Reel URL (/reel/...).")
    return url


class Hands(ABC):
    @abstractmethod
    def grab_frame(self) -> Image.Image: ...

    @abstractmethod
    def click(self, x: int, y: int) -> None: ...

    @abstractmethod
    def scroll(self, dx: int, dy: int, at: tuple[int, int] | None = None) -> None: ...

    @abstractmethod
    def key(self, key: str) -> None: ...

    @abstractmethod
    def goto(self, url: str) -> None: ...

    def current_url(self) -> str | None:
        return None

    def close(self) -> None:
        pass


class PlaywrightHands(Hands):
    """Persistent visible Chromium profile; the user signs in manually if needed."""

    def __init__(self, profile_dir: str | Path, viewport: tuple[int, int] = (1280, 800)) -> None:
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Install requirements-capture.txt and run "
                "python -m playwright install chromium."
            ) from exc

        self._playwright = sync_playwright().start()
        self._context = self._playwright.chromium.launch_persistent_context(
            str(profile_dir),
            headless=False,
            viewport={"width": viewport[0], "height": viewport[1]},
        )
        self._page = self._context.pages[0] if self._context.pages else self._context.new_page()

    def grab_frame(self) -> Image.Image:
        raw = self._page.screenshot(type="png", animations="disabled")
        return Image.open(BytesIO(raw)).convert("RGB")

    def click(self, x: int, y: int) -> None:
        self._page.mouse.click(x, y)

    def scroll(self, dx: int, dy: int, at: tuple[int, int] | None = None) -> None:
        if at is not None:
            self._page.mouse.move(at[0], at[1])
        self._page.mouse.wheel(dx, dy)

    def key(self, key: str) -> None:
        self._page.keyboard.press(key)

    def goto(self, url: str) -> None:
        self._page.goto(validate_instagram_url(url), wait_until="domcontentloaded", timeout=30000)

    def current_url(self) -> str | None:
        return self._page.url

    def close(self) -> None:
        try:
            self._context.close()
        finally:
            self._playwright.stop()
