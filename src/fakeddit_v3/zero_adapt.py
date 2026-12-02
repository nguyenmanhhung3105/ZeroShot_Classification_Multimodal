"""Label-free score marginals and bounded visual-proxy transfer; frozen backbone throughout."""

import numpy as np
from scipy.special import logsumexp, softmax


def fit_score_prior(scores, prior, temperature, *, iterations=5000):
    """Fit only a class bias on unlabeled reference scores with a declared marginal."""
    z = np.asarray(scores, dtype=float)
    target = np.asarray(prior, dtype=float)
    if (
        z.ndim != 2
        or not len(z)
        or z.shape[1] not in [2, 6]
        or target.shape != (z.shape[1],)
        or not np.isfinite(z).all()
        or not np.isfinite(target).all()
        or (target <= 0).any()
        or not np.isclose(target.sum(), 1)
        or not np.isfinite(temperature)
        or temperature <= 0
        or type(iterations) is not int
        or iterations < 1
    ):
        raise ValueError("Finite reference scores,positive prior andtemperature required")
    scaled = z / temperature
    bias = np.zeros(z.shape[1])
    for _step in range(iterations):
        logp = scaled + bias
        logp -= logsumexp(logp, axis=1, keepdims=True)
        marginal = logsumexp(logp, axis=0) - np.log(len(z))
        error = float(np.max(np.abs(np.exp(marginal) - target)))
        if error < 1e-8:
            break
        bias += np.log(target) - marginal
        bias -= bias.mean()
    else:
        raise ValueError("Score marginal iteration did not converge")
    return dict(
        bias=bias,
        prior=target,
        temperature=np.array(temperature),
        residual=np.array(error),
        iterations=np.array(_step + 1),
    )


def fit_proxy(features, initial, assignments, *, steps=200, rate=10.0, temperature=0.04, hardening=0.6):
    """Projected full-batch CE from soft pseudo-labels, inspired by InMaP (not reproduction)."""
    x, a, p = [np.asarray(v, dtype=np.float64) for v in [features, initial, assignments]]
    if (
        x.ndim != 2
        or a.ndim != 2
        or x.shape[1] != a.shape[1]
        or p.shape != (len(x), len(a))
        or len(a) not in [2, 6]
        or not len(x)
        or not np.isfinite(x).all()
        or not np.isfinite(a).all()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, atol=1e-6)
        or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        or not np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
        or type(steps) is not int
        or steps < 1
        or temperature <= 0
        or rate <= 0
        or not np.isfinite([temperature, rate, hardening]).all()
        or not 0 <= hardening <= 1
    ):
        raise ValueError("Aligned unit features/anchors and normalized pseudo assignments required")
    p = p.copy()
    confident = p.max(1) > hardening
    p[confident] = np.eye(len(a))[p[confident].argmax(1)]
    previous = np.inf
    trace = []
    anchors = a.copy()
    for step in range(steps):
        prob = softmax(x @ anchors.T / temperature, axis=1)
        gradient = (prob - p).T @ x / (len(x) * temperature)
        norm = float(np.linalg.norm(gradient))
        if norm > previous:
            rate *= 0.5
        previous = norm
        anchors -= rate * gradient
        anchors /= np.maximum(np.linalg.norm(anchors, axis=1, keepdims=True), 1e-12)
        if step % 20 == 0 or step == steps - 1:
            trace.append([step, norm, rate])
    return dict(
        anchors=anchors,
        trace=np.array(trace),
        steps=np.array(steps),
        pseudo_hardened=np.array(int(confident.sum())),
    )


def predict_proxy_graph(v, t, proxy, graph, prior, *, graph_weight=0.25):
    """Inductive image/title prediction; no labels or query-to-query adaptation."""
    from .adaptation import probe_features
    from .graph_reference import predict_graph
    from .legacy_fusion import paired_space

    probe_features(v, t, "vtr_raw")

    anchors = np.asarray(graph["anchors"])
    if (
        not np.isfinite(graph_weight)
        or not 0 <= graph_weight <= 1
        or anchors.ndim != 2
        or anchors.shape[1] != 2 * np.shape(v)[1]
        or np.shape(proxy["anchors"]) != anchors.shape
        or np.shape(prior["bias"]) != (len(anchors),)
    ):
        raise ValueError("Aligned paired proxy/graph/prior required")
    dim = np.shape(v)[1]
    # paired_space validates feature norms; the dummy modality anchors only validate dimensions.
    from .encoding import unit

    dummy = unit(anchors[:, :dim])
    other = unit(anchors[:, dim:])
    query, _ = paired_space(v, t, dummy, other)
    query = np.asarray(query, dtype=float)
    teacher = query @ anchors.T
    affinities = softmax(teacher / float(prior["temperature"]) + prior["bias"], axis=1)
    values = predict_graph(graph, query, class_affinities=affinities)
    mass = values.sum(1, keepdims=True)
    if not np.isfinite(values).all() or np.any(mass <= 0):
        raise ValueError("Invalid graph scores")
    graph_scores = values / mass
    proxy_scores = softmax(query @ proxy["anchors"].T / 0.04, axis=1)
    return dict(
        scores=(1 - graph_weight) * proxy_scores + graph_weight * graph_scores,
        proxy_scores=proxy_scores,
        graph_scores=graph_scores,
    )


def predict_proxy_memory(v, t, state, *, memory_weight=0.25, memory_count=50):
    """Inductive six-way multi-proxy inference from an unlabeled reference state.

    Default v1 recipe: image/title weights .75/.25, memory beta 30,
    teacher/memory cosine blend .5, proxy temperature .04. Scores are
    normalized decision scores, not held-out calibrated probabilities.
    V4 explicitly requests memory_count=200 and memory_weight=.5.
    """
    from .adaptation import probe_features
    from .encoding import unit
    from .legacy_fusion import paired_space

    probe_features(v, t, "vtr_raw")
    teacher = np.asarray(state["teacher_anchors"], dtype=float)
    proxy = np.asarray(state["anchors"], dtype=float)
    memory = np.asarray(state["memory"], dtype=float)
    dim = np.shape(v)[1]
    if (
        teacher.shape != (6, 2 * dim)
        or proxy.shape != teacher.shape
        or type(memory_count) is not int
        or memory_count not in {50, 200}
        or memory.shape != (6, memory_count, 2 * dim)
        or not np.isfinite(memory_weight)
        or not 0 <= memory_weight <= 1
    ):
        raise ValueError("Six-way unit anchors, explicit memory count and valid weight required")
    for array in [teacher, proxy, memory]:
        if not np.isfinite(array).all() or not np.allclose(np.linalg.norm(array, axis=-1), 1, atol=1e-5):
            raise ValueError("Nonfinite or nonunit reference state")
    query, _ = paired_space(v, t, unit(teacher[:, :dim]), unit(teacher[:, dim:]))
    query = np.asarray(query, dtype=float)
    similarities = (query @ memory.reshape(-1, 2 * dim).T).reshape(len(query), 6, memory_count)
    memory_cosine = (logsumexp(30 * similarities, axis=-1) - np.log(memory_count)) / 30
    memory_scores = softmax(100 * (0.5 * memory_cosine + 0.5 * (query @ teacher.T)), axis=1)
    proxy_scores = softmax(query @ proxy.T / 0.04, axis=1)
    return dict(
        scores=(1 - memory_weight) * proxy_scores + memory_weight * memory_scores,
        proxy_scores=proxy_scores,
        memory_scores=memory_scores,
    )


def predict_refined_memory(
    v, t, state, reference, assignments, *, refined_weight=0.25, reference_weights=None
):
    """Fixed v2 inductive recipe: old proxy-memory plus refined class density.

    Reference features and assignments must come from the pinned train-only
    state. Query labels and other query samples never participate in scoring.
    """
    from .adaptation import probe_features
    from .encoding import unit
    from .legacy_fusion import paired_space
    from .pseudo_memory import memory_density

    probe_features(v, t, "vtr_raw")
    x, p = np.asarray(reference, dtype=float), np.asarray(assignments, dtype=float)
    teacher = np.asarray(state["teacher_anchors"], dtype=float)
    dim = np.shape(v)[1]
    if (
        x.ndim != 2
        or x.shape[1] != 2 * dim
        or p.shape != (len(x), 6)
        or not np.isfinite(x).all()
        or not np.isfinite(p).all()
        or (p < 0).any()
        or not np.allclose(p.sum(1), 1, atol=1e-6)
        or not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-5)
        or not np.isfinite(refined_weight)
        or not 0 <= refined_weight <= 1
    ):
        raise ValueError("Aligned unit reference and normalized six-class assignments required")
    original = predict_proxy_memory(v, t, state)["scores"]
    if reference_weights is not None:
        weights = np.asarray(reference_weights, dtype=float)
        if weights.shape != (len(x),) or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Positive finite per-reference weights required")
        p = p * weights[:, None]
    q, _ = paired_space(v, t, unit(teacher[:, :dim]), unit(teacher[:, dim:]))
    q = np.asarray(q, dtype=float)
    density = memory_density(q, x, p, beta=30)
    refined = softmax(100 * (0.25 * (q @ teacher.T) + 0.75 * density), axis=1)
    return dict(
        scores=(1 - refined_weight) * original + refined_weight * refined,
        original_scores=original,
        refined_scores=refined,
    )
