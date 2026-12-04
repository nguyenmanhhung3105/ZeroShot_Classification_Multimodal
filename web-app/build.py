"""Copy only public UI assets into the CDN output. Never copy backend config or notebooks."""

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def build():
    public = ROOT / "public"
    public.mkdir(exist_ok=True)
    allowed = {".html", ".css", ".js", ".svg", ".jpg", ".woff2", ".txt", ".json"}
    for source in (ROOT / "landing").rglob("*"):
        if source.is_file() and source.suffix in allowed and source.name not in {"vercel.json", "robots.txt"}:
            target = public / source.relative_to(ROOT / "landing")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    for source in (ROOT / "src/fakeddit_v3/web").iterdir():
        if source.is_file() and source.suffix in allowed:
            target = public / ("classifier/index.html" if source.name == "index.html" else source.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    # Landing index must remain at /; classifier assets use absolute paths unchanged.
    shutil.copy2(ROOT / "landing/index.html", public / "index.html")
    (public / "config.js").write_text('window.DEMO_URL = "/classifier";\n')
    (public / "robots.txt").write_text("User-agent: *\nDisallow: /api/\nDisallow: /worker/\n")
    print("Built public UI assets; no environment files or notebook grants included")


if __name__ == "__main__":
    build()
