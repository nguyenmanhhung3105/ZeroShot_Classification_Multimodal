"""CPU, randomly initialized tiny OpenCLIP; generated pictures only."""

import base64
import json
import re
import sys
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path.cwd() / "src"))
import numpy as np
import torch
import torch.nn.functional as F
from open_clip.model import CLIP, CustomTextCLIP
from PIL import Image

from fakeddit_v3.attribution import explain_relevance, validate_attribution
from fakeddit_v3.encoding import unit
from fakeddit_v3.serving import ServingHead
from fakeddit_v3.zero_context import ContextualZeroHead
from fakeddit_v3.zero_demo import FrozenPromptHead


class Tokenizer:
    clean_fn = staticmethod(lambda t: t)

    def __init__(self):
        self.tokenizer = self

    def __call__(self, texts, context_length=None, **kw):
        text = texts[0]
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        tokens = [1] + [3 + sum(map(ord, text[a:b])) % 26 for a, b in spans] + [2]
        ids = torch.tensor([tokens + [0] * (8 - len(tokens))])
        if context_length:
            return ids
        return {
            "input_ids": ids,
            "offset_mapping": torch.tensor([[(0, 0)] + spans + [(0, 0)] * (8 - 1 - len(spans))]),
        }


def preprocess(im):
    # Explicit resize fixture, never mistaken for the production preprocessing.
    return (
        torch.tensor(np.asarray(im.convert("RGB").resize((28, 28))).copy()).permute(2, 0, 1).float() / 127.5
        - 1
    )


def pictures(seed):
    rng = np.random.default_rng(seed)
    y, x = np.indices((28, 28))
    generated = [
        ("flat", Image.new("RGB", (28, 28), (128, 128, 128))),
        (
            "checker",
            Image.fromarray(np.repeat((((x // 7 + y // 7) % 2) * 255).astype("uint8")[..., None], 3, 2)),
        ),
        ("portrait_noise", Image.fromarray(rng.integers(0, 256, (41, 19, 3), dtype="uint8"))),
        (
            "landscape_gradient",
            Image.fromarray(np.tile(np.linspace(0, 255, 57, dtype="uint8")[None, :, None], (17, 1, 3))),
        ),
    ]
    cases = json.loads(Path("web-app/src/fakeddit_v3/web/demo-cases.json").read_text())
    return generated + [
        (f"web-{row['id']}", Image.open(BytesIO(base64.b64decode(row["image_base64"]))).convert("RGB"))
        for row in cases["samples"]
    ]


torch.set_num_threads(2)
records = []
started = time.monotonic()
for cls in [CLIP, CustomTextCLIP]:
    for seed in [7, 19]:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = (
            cls(
                embed_dim=4,
                vision_cfg=dict(layers=1, width=32, head_width=8, patch_size=14, image_size=28),
                text_cfg=dict(context_length=8, vocab_size=32, width=16, heads=2, layers=1),
            )
            .eval()
            .requires_grad_(False)
        )
        model.visual.image_mean = (0.5, 0.5, 0.5)
        model.visual.image_std = (0.5, 0.5, 0.5)
        tokenizer = Tokenizer()
        encoder = SimpleNamespace(
            model=model, tokenizer=tokenizer, device="cpu", context=8, preprocess=preprocess
        )
        anchors = unit(rng.normal(size=(6, 4)).astype("float32"))[:, None, :]
        zero = FrozenPromptHead({"image": anchors, "title": anchors[::-1].copy()})
        cv, ct = [unit(rng.normal(size=(149, 4))) for _ in range(2)]
        heads = {}
        for task, n in [("2way", 2), ("6way", 6)]:
            prior = SimpleNamespace(predict=lambda v, t, n=n: {"scores": np.full((len(v), n), 1 / n)})
            context = ContextualZeroHead(
                prior,
                unit(rng.normal(size=(n, 8))),
                task,
                batch_size=150 if n == 2 else 75,
                fusion_head=prior if n == 6 else None,
                context_weight=0.1,
            )
            heads[task] = [
                ("zero", zero),
                (
                    "fewshot",
                    ServingHead(
                        "fewshot_flat",
                        {task: {"weight": rng.normal(size=(n, 17)), "bias": rng.normal(size=n)}},
                        {},
                        None,
                        None,
                    ),
                ),
                ("contextual", ServingHead("contextual_zero", {}, {task: context}, cv, ct)),
            ]
        for kind, image in pictures(seed):
            for text in ["a ladder in the sky", "🙂 chữ giả thật"]:
                with torch.no_grad():
                    v = F.normalize(model.encode_image(preprocess(image)[None]).float(), dim=-1).numpy()
                    t = F.normalize(
                        model.encode_text(tokenizer([text], context_length=8)).float(), dim=-1
                    ).numpy()
                for task in ["2way", "6way"]:
                    for method, head in heads[task]:
                        tick = time.monotonic()
                        native = head.predict(v, t, task)
                        expected = native["logits"][0]
                        try:
                            r = explain_relevance(
                                SimpleNamespace(encoder=encoder, head=head),
                                image,
                                text,
                                task,
                                expected,
                                context_stages=native.get("context_stages"),
                                steps=16,
                                seconds=5,
                            )
                            validate_attribution(r, expected)
                            assert r.get("complete"), r.get("evidence_reason_codes")
                            compare = (
                                native["context_stages"]["anchor_scores"]
                                if method == "contextual"
                                else expected
                            )
                            assert np.allclose(r["logits"], compare, atol=2e-4, rtol=2e-4)
                            residual = np.abs(r["residual"])
                            limit = 0.001 + 0.05 * np.abs(np.array(r["logits"]) - r["baseline"])
                            embedding = model.token_embedding if cls is CLIP else model.text.token_embedding
                            assert not embedding._forward_hooks
                            assert [w["text"] for w in r["words"]] == text.split()
                            assert r["image_size"] == [28, 28]
                            assert {(q["x1"], q["y1"], q["x2"], q["y2"]) for q in r["regions"]} == {
                                (0, 0, 14, 14),
                                (14, 0, 28, 14),
                                (0, 14, 14, 28),
                                (14, 14, 28, 28),
                            }
                            row = dict(
                                model=cls.__name__,
                                seed=seed,
                                picture=kind,
                                title=text,
                                task=task,
                                method=method,
                                complete=True,
                                valid_classes=int(np.sum(residual <= limit)),
                                classes=len(expected),
                                max_error=float(max(residual)),
                                stop=r["integration_diagnostic"]["stop_reason"],
                            )
                        except Exception as error:
                            row = dict(
                                model=cls.__name__,
                                seed=seed,
                                picture=kind,
                                title=text,
                                task=task,
                                method=method,
                                error=str(error)[:300],
                            )
                        row["seconds"] = time.monotonic() - tick
                        records.append(row)
        print("progress", cls.__name__, seed, len(records), flush=True)
summary = dict(
    cases=len(records),
    errors=sum("error" in r for r in records),
    fully_converged=sum(r.get("valid_classes") == r.get("classes") for r in records if "error" not in r),
    hidden_classes=sum(r["classes"] - r["valid_classes"] for r in records if "error" not in r),
    seconds=time.monotonic() - started,
)
Path("/tmp/vlm-matrix-check.json").write_text(
    json.dumps(
        {
            "scope": "random tiny models; generated and bundled web images; fixture captions and tokenizer; not pretrained MetaCLIP2",
            "summary": summary,
            "records": records,
        },
        ensure_ascii=False,
        indent=2,
    )
    + "\n"
)
print(json.dumps(summary), flush=True)

if summary["errors"]:
    raise SystemExit(1)
