"""Fetch two preselected official test images for input quality review only."""

from pathlib import Path

from fakeddit_v3.acquisition import fetch_image
from fakeddit_v3.common import read_json, write_json
from fakeddit_v3.dataset import image_identity

rows = read_json("artifacts/fakeddit_v3/acquisition/test_refill_candidates.json")
p = Path("artifacts/fakeddit_v3/acquisition/test_refill_images")
p.mkdir(exist_ok=True)
for r in rows:
    target = p / (r["id"] + ".jpg")
    if not target.exists():
        r["receipt"] = fetch_image(r["url"], target)
    r.update(image_identity(target))
    r["local_image"] = str(target.resolve())
write_json(p / "receipts.json", rows)
print([(r["id"], r["image_size"]) for r in rows])
