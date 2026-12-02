"""Observable interaction diagnostics and title-conditioned matching, not fact checking."""

import numpy as np


def reviewed_phrases(text, spans, protected=()):
    """Explicit Unicode code-point offsets; never guess multilingual NER/negation."""
    if not isinstance(text, str) or not text.strip() or not spans:
        raise ValueError("Nonempty original text and reviewed spans required")

    def valid(span):
        return len(span) == 2 and all(type(x) is int for x in span) and 0 <= span[0] < span[1] <= len(text)

    if any(not valid(s) for s in [*spans, *protected]):
        raise ValueError("Invalid Unicode offsets")
    ordered = sorted(spans)
    if any(a[1] > b[0] for a, b in zip(ordered, ordered[1:], strict=False)):
        raise ValueError("Overlapping phrase spans")
    records = []
    for a, b in ordered:
        if not text[a:b].strip() or any(a < y and b > x and not (a <= x and b >= y) for x, y in protected):
            raise ValueError("Phrase cuts a protected name or negation")
        records.append(dict(start=a, end=b, text=text[a:b], offset_unit="unicode_code_point"))
    return records


def region_phrase_grounding(regions, phrases, global_image):
    """Cosine affinities and observable pooling; no authenticity or semantic labels."""
    regions, phrases, global_image = [
        np.asarray(x, dtype=np.float64) for x in (regions, phrases, global_image)
    ]
    if (
        regions.ndim != 2
        or phrases.ndim != 2
        or not len(regions)
        or not len(phrases)
        or regions.shape[1] != phrases.shape[1]
        or global_image.shape != (regions.shape[1],)
        or any(
            not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x, axis=-1), 1, atol=1e-4)
            for x in (regions, phrases, global_image)
        )
    ):
        raise ValueError("Finite unit-norm aligned region/phrase/global vectors required")
    affinity = regions @ phrases.T
    selected = affinity.argmax(0)
    best = affinity[selected, np.arange(len(phrases))]
    global_scores = phrases @ global_image
    return dict(
        affinity=affinity,
        selected_regions=selected,
        best_affinities=best,
        global_affinities=global_scores,
        features=np.array(
            [
                best.mean(),
                best.min(),
                best.std(),
                (best - global_scores).mean(),
                (best - affinity.mean(0)).mean(),
                global_scores.mean(),
            ]
        ),
    )


def grounded_class_scores(regions, phrase_vectors, conditioned, blank, global_image):
    """Select regions using title phrases, then pool six-class residual affinities.

    Heuristic research scorer only: selection is class-independent, all classes
    see the same regions, and the shared blank controls cannot certify truth.
    """
    grounding = region_phrase_grounding(regions, phrase_vectors, global_image)
    conditioned, blank = [np.asarray(x, dtype=np.float64) for x in (conditioned, blank)]
    d = np.asarray(regions).shape[1]
    if any(x.shape != (6, d) or not np.isfinite(x).all() for x in (conditioned, blank)):
        raise ValueError("Six aligned conditioned/control embeddings required")
    selected = np.asarray(regions)[grounding["selected_regions"]]
    return selected.mean(0) @ (conditioned - blank).T, grounding


def derangement(group_ids, seed):
    n = len(group_ids)
    if n < 2:
        raise ValueError("At least two groups required")
    rng = np.random.default_rng(seed)
    groups = np.asarray(group_ids)
    for _ in range(100):
        order = rng.permutation(n)
        result = np.empty(n, dtype=int)
        result[order] = np.roll(order, 1)
        if np.all(groups != groups[result]):
            return result
    raise ValueError("Cannot construct a group-disjoint derangement")


def cross_difference(z11, z12, z21, z22):
    arrays = [np.asarray(x, dtype=np.float64) for x in [z11, z12, z21, z22]]
    if any(
        x.shape != arrays[0].shape or x.ndim != 2 or x.shape[1] != 6 or not np.isfinite(x).all()
        for x in arrays
    ):
        raise ValueError("Aligned finite six-class raw scores required")
    return arrays[0] - arrays[1] - arrays[2] + arrays[3]


def interaction_audit(predictor, v, t, indices):
    """Four paired interventions; no labels or invented swapped-pair ground truth."""
    v, t = np.asarray(v), np.asarray(t)
    ix = np.asarray(indices)
    if (
        v.ndim != 2
        or v.shape != t.shape
        or ix.shape != (len(v),)
        or not np.array_equal(np.sort(ix), np.arange(len(v)))
    ):
        raise ValueError("Aligned features and a full permutation required")
    z11 = np.asarray(predictor(v, t))
    z12 = np.asarray(predictor(v, t[ix]))
    z21 = np.asarray(predictor(v[ix], t))
    z22 = z11[ix]
    delta = cross_difference(z11, z12, z21, z22)
    return dict(original=z11, title_swapped=z12, image_swapped=z21, other_original=z22, interaction=delta)


def interaction_summary(result):
    original = result["original"]
    target = original.argmax(1)
    masked = original.copy()
    masked[np.arange(len(masked)), target] = -np.inf
    rival = masked.argmax(1)
    delta = result["interaction"]
    margin = delta[np.arange(len(delta)), target] - delta[np.arange(len(delta)), rival]
    spread = max(float(np.mean(original.std(1))), 1e-12)
    return dict(
        mean_absolute_cross_difference=float(np.abs(delta).mean()),
        mean_absolute_class_discriminative_interaction=float(
            np.abs(delta - delta.mean(1, keepdims=True)).mean()
        ),
        normalized_mean_absolute_cross_difference=float(np.abs(delta).mean() / spread),
        mean_absolute_margin_interaction=float(np.abs(margin).mean()),
        title_swap_prediction_change=float(np.mean(result["title_swapped"].argmax(1) != target)),
        image_swap_prediction_change=float(np.mean(result["image_swapped"].argmax(1) != target)),
        swapped_six_way_accuracy=None,
        interpretation="Statistical interaction/sensitivity only; not verified semantic reasoning",
    )


def contextual_prompts(titles, templates):
    if len(templates) != 6 or any(t.count("{title}") != 1 for t in templates):
        raise ValueError("Six templates preserving the original title required")
    if any(not isinstance(t, str) or not t.strip() for t in titles):
        raise ValueError("Original nonempty titles required")
    return [template.format(title=title) for title in titles for template in templates]


def conditioned_scores(images, conditioned, blank):
    images, conditioned, blank = [np.asarray(x, dtype=np.float32) for x in [images, conditioned, blank]]
    if (
        images.ndim != 2
        or conditioned.shape != (len(images), 6, images.shape[1])
        or blank.shape != (6, images.shape[1])
        or any(not np.isfinite(x).all() for x in [images, conditioned, blank])
    ):
        raise ValueError("Aligned image and title-conditioned embeddings required")
    return np.einsum("nd,ncd->nc", images, conditioned) - images @ blank.T


def fit_relation_geometry(v, t):
    """Unlabeled training-only block statistics; no label or query arguments."""
    from .adaptation import probe_features

    r = probe_features(v, t, "vtr_raw")[:, 2 * v.shape[1] :]
    mean = r.mean(0)
    scale = np.ones(r.shape[1])
    for part in [slice(0, v.shape[1]), slice(v.shape[1], 2 * v.shape[1]), slice(2 * v.shape[1], None)]:
        scale[part] = max(float(np.sqrt(np.sum(r[:, part].var(0)))), 1e-6)
    return dict(mean=mean, scale=scale)


def relation_geometry(v, t, state):
    from .adaptation import probe_features

    r = probe_features(v, t, "vtr_raw")[:, 2 * v.shape[1] :]
    value = (r - state["mean"]) / state["scale"]
    return value / np.maximum(np.linalg.norm(value, axis=1, keepdims=True), 1e-12)
