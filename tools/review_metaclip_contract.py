"""Paper/code contract audit on synthetic tokens and saved dev features; no weights or fitting."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from fakeddit_v3.binary import group_anchors
from fakeddit_v3.common import digest, exclusive_output, file_hash, read_json, seal_files, write_json
from fakeddit_v3.encoding import ARCH, TOKENIZER, unit
from fakeddit_v3.relations import derangement
from fakeddit_v3.workflow import feature_block
from fakeddit_v3.zeroshot import _normalize_relation, _rho, load_prototypes


def source_pair_auc(positive, negative):
    positive, negative = np.asarray(positive), np.asarray(negative)
    if (
        positive.ndim != 1
        or positive.shape != negative.shape
        or not len(positive)
        or not np.isfinite(positive).all()
        or not np.isfinite(negative).all()
    ):
        raise ValueError("Finite equal-length source-pair score vectors required")
    n = len(positive)
    ranks = rankdata(np.r_[positive, negative])
    return float((ranks[:n].sum() - n * (n + 1) / 2) / n**2)


def execute(output):
    import open_clip
    from open_clip.tokenizer import HFTokenizer
    from open_clip.transformer import text_global_pool

    ref = read_json("configs/fakeddit_v3/hierarchy_trials_v1.json")
    lock = read_json("artifacts/fakeddit_v3/assets/runtime-lock.json")
    config = open_clip.get_model_config(ARCH)
    text = config["text_cfg"]
    required = dict(
        hf_tokenizer_name=TOKENIZER,
        pool_type="eos",
        eos_id=2,
        context_length=77,
        vocab_size=901629,
        width=1024,
        heads=16,
        layers=24,
    )
    if (
        config["embed_dim"] != 1024
        or not config["quick_gelu"]
        or config["vision_cfg"]["image_size"] != 224
        or any(text.get(k) != v for k, v in required.items())
        or digest(config) != lock["model_config_sha256"]
    ):
        raise ValueError("Official pinned OpenCLIP3.3 WorldwideH224 contract mismatch")
    tok = HFTokenizer(lock["tokenizer_path"], context_length=77, local_files_only=True)
    bank = read_json(Path(ref["study"]) / "bank.json")
    titles = [p[k] for c in bank["classes"] for p in c["pairs"] for k in ["image", "title"]]
    titles += [
        "A dog beside a red car.",
        "Một con chó đứng cạnh chiếc xe đỏ.",
        "Un perro junto a un coche rojo.",
        "犬が赤い車の隣に立っている。",
        "这只狗站在红色汽车旁边。",
        "A photograph that is not digitally altered.",
    ]
    raw = tok.tokenizer(titles, padding="max_length", max_length=77, truncation=False, return_tensors="pt")[
        "input_ids"
    ]
    wrapped = tok(titles)
    if raw.shape != wrapped.shape or not torch.equal(raw, wrapped):
        raise ValueError("Official raw tokenizer versus current wrapper differ on bank/synthetic probes")
    if not torch.all((wrapped == 2).sum(1) == 1) or tok.tokenizer.eos_token_id != 2:
        raise ValueError("EOS contract mismatch")
    sequence = torch.arange(len(titles) * 77 * 2, dtype=torch.float32).reshape(len(titles), 77, 2)
    direct = sequence[torch.arange(len(titles)), (wrapped == 2).int().argmax(1)]
    actual = text_global_pool(sequence, wrapped, pool_type="eos", eos_token_id=2)
    torch.testing.assert_close(actual, direct, rtol=0, atol=0)
    wrong = text_global_pool(sequence, wrapped, pool_type="argmax")
    study = Path(ref["study"])
    dev = feature_block(ref["dataset"], study / "dev_cache", "dev", role="dev_model")
    proto = load_prototypes(study / "prototypes", bank)
    metadata = read_json(study / "dev_cache/metadata.json")
    query_encoder = metadata["identity"]["encoder"]
    prompt_encoder = proto["metadata"]["identity"]["encoder"]
    semantic_keys = ["checkpoint_sha256", "tokenizer_files", "model_config_sha256", "context_length", "dtype"]
    if any(query_encoder[k] != prompt_encoder[k] or prompt_encoder[k] != lock[k] for k in semantic_keys):
        raise ValueError("Prompt/query semantic encoder identity mismatch")
    v, t = np.asarray(dev["v"], dtype=float), np.asarray(dev["t"], dtype=float)
    ai, at = [np.asarray(unit(proto[k].mean(1)), dtype=float) for k in ["image", "title"]]
    si, st = v @ ai.T, t @ at.T
    order = derangement(dev["group_ids"], 101)

    def weighted(a, b):
        return 0.75 * a @ ai.T + 0.25 * b @ at.T

    cross = weighted(v, t) - weighted(v, t[order]) - weighted(v[order], t) + weighted(v[order], t[order])
    if np.max(np.abs(cross)) > 1e-10:
        raise ValueError("Additive baseline unexpectedly contains cross-modal interaction")
    observed_cosine = np.sum(v * t, axis=1)
    swapped_cosine = np.sum(v * t[order], axis=1)
    rho = _normalize_relation(_rho(v, t, "cosine"))
    anchors = _normalize_relation(_rho(proto["image"], proto["title"], "cosine"))
    relation_constant = np.einsum("nd,cpd->ncp", rho, anchors).mean(-1)
    native = weighted(v, t)
    report = dict(
        version="metaclip-paper-contract-review-v1",
        test_opened=False,
        new_encodings=0,
        weights_loaded=False,
        cohort=dev["cohort"],
        dev_fingerprint=dev["fingerprint"],
        dev_ids=dev["ids"],
        source={str(Path(__file__)): file_hash(__file__)},
        official_references={
            "paper": "https://papers.neurips.cc/paper_files/paper/2025/file/449fb670956a93b3d4d95167f72093e1-Paper-Conference.pdf",
            "metaclip1": "https://arxiv.org/html/2309.16671v4",
            "model_config": "https://raw.githubusercontent.com/mlfoundations/open_clip/v3.3.0/src/open_clip/model_configs/ViT-H-14-worldwide-quickgelu.json",
            "official_text_pool": "https://github.com/facebookresearch/MetaCLIP/blob/main/src/mini_clip/model_worldwide.py",
            "official_transform": "https://github.com/facebookresearch/MetaCLIP/blob/main/src/mini_clip/transform.py",
        },
        config=config,
        config_digest_matches_lock=True,
        tokenizer_probe_count=len(titles),
        raw_and_wrapper_tokens_equal=True,
        eos_id=int(tok.tokenizer.eos_token_id),
        eos_pool_matches_official_index=True,
        argmax_pool_wrong_probe_count=int(torch.any(wrong != direct, dim=1).sum()),
        semantic_encoder_matches=True,
        query_dependencies=query_encoder["dependencies"],
        prompt_dependencies=prompt_encoder["dependencies"],
        weighted_vt_cross_difference_max=float(np.max(np.abs(cross))),
        weighted_vt_relation_weight=0.0,
        title_branch_space="text-text; not the image-text similarity in native CLIP inference",
        legacy_normalized_cosine_branch_class_spread=float(np.max(np.ptp(relation_constant, axis=1))),
        legacy_normalized_cosine_branch_values=np.unique(relation_constant).tolist(),
        cosine_source_pair_auc=source_pair_auc(observed_cosine, swapped_cosine),
        cosine_original_mean=float(observed_cosine.mean()),
        cosine_swapped_mean=float(swapped_cosine.mean()),
        per_class_cosine_means=[float(observed_cosine[dev["labels"] == c].mean()) for c in range(6)],
        note="AUC measures original versus swapped SOURCE pairing, NOT semantic consistency or truth. Raw scores are not calibrated confidence. Historical normalized-cosine branch is audited but is not active in weightedVT.",
        score_scale_argmax_invariant=bool(np.array_equal(native.argmax(1), (100 * native).argmax(1))),
        binary_anchor_grouping="unit(mean of five Fake class anchors), distinct from directly authored binary prompts",
        binary_anchors_shape=list(group_anchors(ai).shape),
        conclusion="No detected architecture/tokenizer/EOS/normalization contract mismatch in checked metadata and synthetic probes. Current zero main is additive; historical relation prototype transfer has no paper validation. No backbone numerical parity is claimed without fresh forwards.",
    )
    with exclusive_output(output) as out:
        write_json(out / "report.json", report)
        np.savez_compressed(
            out / "diagnostics.npz",
            cosine_original=observed_cosine,
            cosine_swapped=swapped_cosine,
            permutation=order,
            image_class_scores=si,
            title_class_scores=st,
            weighted_scores=native,
            cross_difference=cross,
            legacy_cosine_scores=relation_constant,
        )
        seal_files(out)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=4):
        r = execute(args.output)
        print({k: v for k, v in r.items() if k not in {"config", "dev_ids", "source", "official_references"}})
