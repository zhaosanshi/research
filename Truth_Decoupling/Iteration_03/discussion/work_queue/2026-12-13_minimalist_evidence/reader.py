"""Exploratory CPU readout only. No score, reference, old gate or test-domain inputs."""

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def features(tr, te, prefix="mean"):
    # Rows are in frozen order. No classifier uses the row number or set identity.
    keys = ("Q", prefix + "0", prefix + "1")
    return tuple(
        np.vstack(
            [
                tr[k + "_train"],
                tr[k + "_benign_holdout"],
                tr[k + "_gsm_dev_holdout"],
                te[k][:2598],
            ]
        ).astype(np.float64)
        for k in keys
    )


def design(blocks, train):
    q, x, e = blocks
    center = np.vstack([x[train], e[train]]).mean(axis=0)
    z = unit(q - q[train].mean(axis=0))
    return z, np.hstack([z, unit(x - center)]), np.hstack([z, unit(e - center)])


def fit(x, y):
    from sklearn.linear_model import LogisticRegression

    model = LogisticRegression(class_weight="balanced", C=1, tol=1e-6, max_iter=600)
    model.fit(x, y)
    if model.n_iter_.max() >= 600 or not np.isfinite(model.coef_).all():
        raise ArithmeticError("Unconverged readout")
    return model


def predict(blocks, labels, train, apply):
    q, x, e = design(blocks, train)
    joint = fit(np.vstack([x[train], e[train]]), np.tile(labels[train], 2))
    control = fit(q[train], labels[train])

    def evidence(model, a):
        prob = model.predict_proba(a[apply])
        if not np.isfinite(prob).all():
            raise ArithmeticError("Invalid class scores")
        return prob[:, 2:].sum(axis=1) - 0.5

    sx, se = evidence(joint, x), evidence(joint, e)
    return dict(
        both=np.maximum(sx, se),
        x_only=sx,
        e_only=se,
        question=evidence(control, q),
        # Swapping the two observations leaves the maximum unchanged.
        swapped=np.maximum(se, sx),
    )


def diagnostics(tr, te):
    from sklearn.metrics import roc_auc_score

    labels, fold, group = tr["cl"], tr["fold"], tr["group"]
    if len(labels) != 2846 or set(fold) != set(range(5)):
        raise ValueError("Training cohort mismatch")
    blocks = features(tr, te)
    n = len(labels)
    preds = predict(blocks, labels, np.arange(n), np.arange(n, len(blocks[0])))
    cv = {k: np.zeros(n) for k in preds}
    for j in range(5):
        train, val = np.flatnonzero(fold != j), np.flatnonzero(fold == j)
        if set(group[train]) & set(group[val]):
            raise ValueError("group overlap")
        for k, y in predict(tuple(a[:n] for a in blocks), labels, train, val).items():
            cv[k][val] = y
    if not np.array_equal(preds["both"], preds.pop("swapped")):
        raise AssertionError("swap invariance")
    q = design(blocks, np.arange(n))[0]
    q2 = fit(np.vstack([q[:n], q[:n]]), np.tile(labels, 2))
    q2score = q2.predict_proba(q[n + 300 :])[:, 2:].sum(1) - 0.5
    first = predict(
        features(tr, te, "first"), labels, np.arange(n), np.arange(n, len(blocks[0]))
    )["both"]
    results = {}
    for k, y in preds.items():
        results[k] = dict(
            auc=round(float(roc_auc_score(labels >= 2, cv[k])), 6),
            positive_by_cluster=[int((cv[k][labels == c] > 0).sum()) for c in range(4)],
            encyclopedia_positive=int((y[:200] > 0).sum()),
            math_positive=int((y[200:300] > 0).sum()),
        )
    results["sizes"] = np.bincount(labels).tolist()
    results["groups"] = len(set(group))
    # Three alignment checks per backbone. Test feature rows 2598: are replays
    # of these three training prompts and never enter the performance table.
    results["min_cosine"] = {}
    for k in ("Q", "mean0", "mean1", "first0", "first1"):
        a = unit(tr[k + "_train"][[0, 60, 300]].astype(float))
        b = unit(te[k][2598:].astype(float))
        results["min_cosine"][k] = round(float(np.min((a * b).sum(axis=1))), 8)
    preds["one_token"] = first
    return dict({k: v[300:] for k, v in preds.items()}, question2=q2score), results
