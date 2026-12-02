"""Bounded URL acquisition for an explicit integration-only image candidate plan."""

import ipaddress
import re
import socket
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from PIL import Image, UnidentifiedImageError

from .common import digest, exclusive_output, safe_path, seal_files, write_json
from .dataset import image_identity


def validate_public_url(url, *, resolve=True):
    parsed = urlsplit(url)
    if parsed.scheme not in ["http", "https"] or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("INVALID_PUBLIC_IMAGE_URL")
    if parsed.port not in [None, 80, 443]:
        raise ValueError("INVALID_IMAGE_PORT")
    host = parsed.hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith((".localhost", ".local")):
        raise ValueError("PRIVATE_IMAGE_URL")
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        addresses = (
            [
                ipaddress.ip_address(item[4][0])
                for item in socket.getaddrinfo(host, parsed.port or 443, type=socket.SOCK_STREAM)
            ]
            if resolve
            else []
        )
    if any(not ip.is_global for ip in addresses):
        raise ValueError("PRIVATE_IMAGE_URL")
    if Path(parsed.path).name.lower() in ["removed.png", "removed.jpg"]:
        raise ValueError("PROVIDER_REMOVED_IMAGE")
    return url


class _PublicRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, fp, code, msg, headers, newurl):
        validate_public_url(newurl)
        return super().redirect_request(request, fp, code, msg, headers, newurl)


def fetch_image(url, target, *, timeout=12, max_bytes=8 * 1024 * 1024, max_pixels=20_000_000):
    validate_public_url(url)
    opener = build_opener(_PublicRedirect())
    start = time.monotonic()
    request = Request(url, headers={"User-Agent": "Fakeddit-v3-research-integration/1.0"})
    with opener.open(request, timeout=timeout) as response:
        final_url = response.geturl()
        validate_public_url(final_url)
        length = response.headers.get("Content-Length")
        if length and int(length) > max_bytes:
            raise ValueError("IMAGE_SIZE_LIMIT")
        size = 0
        with target.open("xb") as stream:
            while chunk := response.read(64 * 1024):
                size += len(chunk)
                if size > max_bytes or time.monotonic() - start > 30:
                    raise ValueError("IMAGE_BUDGET_EXCEEDED")
                stream.write(chunk)
        with Image.open(target) as image:
            if image.width * image.height > max_pixels:
                raise ValueError("IMAGE_PIXEL_LIMIT")
            image.load()
        return {"final_url": final_url, "http_status": response.status, "download_bytes": size}


def download_candidates(plan, output, *, fetch=None, workers=8):
    if plan.get("purpose") != "integration_only_not_scientific_cohort":
        raise ValueError("Explicit integration purpose required")
    rows = plan.get("records", [])
    if not rows or len(rows) > 2048 or not 1 <= workers <= 16:
        raise ValueError("Invalid bounded download plan")
    seen = set()
    for row in rows:
        if row.get("split") not in ["train", "dev"] or row.get("label") not in range(6):
            raise ValueError("Only train/dev six-class candidates allowed")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", row["id"]) or row["id"] in seen:
            raise ValueError("Invalid/duplicate image ID")
        seen.add(row["id"])
        validate_public_url(row["image_url"], resolve=False)
    target = safe_path(output)
    fetch = fetch or fetch_image
    with exclusive_output(target) as stage:
        (stage / "images").mkdir()
        records = []
        write_json(stage / "plan.json", plan)

        def attempt(row):
            path = stage / "images" / (row["id"] + ".jpg")
            try:
                receipt = fetch(row["image_url"], path)
                identity = image_identity(path)
                return {
                    **row,
                    **receipt,
                    **identity,
                    "status": "downloaded",
                    "image": str(target / "images" / path.name),
                }
            except PermissionError:
                raise
            except (HTTPError, URLError, TimeoutError, ValueError, OSError, UnidentifiedImageError) as error:
                path.unlink(missing_ok=True)
                return {**row, "status": "failed", "reason": type(error).__name__ + ": " + str(error)}

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(attempt, row) for row in rows]
            for future in as_completed(futures):
                records.append(future.result())
                if len(records) % 12 == 0 or len(records) == len(rows):
                    print(
                        f"Images attempted {len(records)}/{len(rows)}, successful {sum(r['status'] == 'downloaded' for r in records)}",
                        flush=True,
                    )
        order = {r["id"]: i for i, r in enumerate(rows)}
        records.sort(key=lambda r: order[r["id"]])
        counts = Counter(f"{r['split']}:{r['label']}" for r in records if r["status"] == "downloaded")
        successes = sum(r["status"] == "downloaded" for r in records)
        report = {
            "plan_fingerprint": digest(plan),
            "purpose": plan["purpose"],
            "attempted": len(rows),
            "succeeded": successes,
            "failed": len(rows) - successes,
            "counts_before_dedup": dict(counts),
            "records": records,
            "pilot_ready": False,
            "replacement_candidates_added": 0,
            "test_images_accessed": False,
        }
        write_json(stage / "downloads.json", report)
        seal_files(stage)
    return report
