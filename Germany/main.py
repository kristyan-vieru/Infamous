import math
import numpy as np

VAR_NAMES = ["x1", "x2", "x3", "x4", "x5"]


def _poly_features(x) -> np.ndarray:
    feats = [1.0]
    for i in range(5):
        feats.append(float(x[i]))
    for i in range(5):
        for j in range(i + 1, 5):
            feats.append(float(x[i]) * float(x[j]))
    return np.array(feats, dtype=float)


def _halton(index: int, base: int) -> float:
    result = 0.0
    f = 1.0 / base
    i = index
    while i > 0:
        result += f * (i % base)
        i //= base
        f /= base
    return result


def _generate_initial_points() -> list[list[float]]:
    pts = []
    for mask in range(32):
        pts.append([float((mask >> i) & 1) for i in range(5)])
    pts.append([0.5] * 5)
    for i in range(5):
        for v in (0.25, 0.75):
            p = [0.5] * 5
            p[i] = v
            pts.append(p)
    primes = (2, 3, 5, 7, 11)
    for k in range(1, 28):
        pts.append([round(_halton(k + 10, b), 6) for b in primes])
    return pts


def _fit_poly_and_jump(X: np.ndarray, y: np.ndarray, rng: np.random.Generator):
    n_samples = len(X)
    Phi = np.array([_poly_features(x) for x in X])
    best_score = (-1, float("inf"))
    best_model = None

    subsets = []
    for _ in range(1500):
        subsets.append(rng.choice(n_samples, size=18, replace=False))
    for _ in range(800):
        w = rng.normal(size=5)
        order = np.argsort(X @ w)
        k = int(rng.integers(18, max(19, int(0.75 * n_samples))))
        subsets.append(order[:k])
        subsets.append(order[-k:])

    for idx in subsets:
        A = Phi[idx]
        if np.linalg.matrix_rank(A) < 16:
            continue
        beta, _, _, _ = np.linalg.lstsq(A, y[idx], rcond=None)
        res = y - Phi @ beta
        inliers0 = np.abs(res) < 1e-3
        if int(inliers0.sum()) < 16:
            continue
        outliers = ~inliers0
        if int(outliers.sum()) == 0:
            continue
        j_est = float(np.median(res[outliers]))
        if abs(j_est) < 0.02:
            continue
        inliers1 = np.abs(res - j_est) < 1e-3
        both = inliers0 | inliers1
        total_inliers = int(both.sum())
        max_err = float(
            np.max(np.minimum(np.abs(res[both]), np.abs(res[both] - j_est)))
        )
        cand_score = (total_inliers, -max_err)
        if cand_score > best_score:
            best_score = cand_score
            g_both = inliers1[both].astype(float)
            design = np.column_stack([Phi[both], g_both])
            theta, _, _, _ = np.linalg.lstsq(design, y[both], rcond=None)
            beta_ref = theta[:16].copy()
            jump_ref = float(theta[16])
            res_ref = y - Phi @ beta_ref
            g_all = (np.abs(res_ref - jump_ref) < np.abs(res_ref)).astype(int)
            if jump_ref < 0:
                beta_ref[0] += jump_ref
                jump_ref = -jump_ref
                g_all = 1 - g_all
            best_model = (beta_ref, jump_ref, g_all)

    if best_model is None:
        beta_fallback, _, _, _ = np.linalg.lstsq(Phi, y, rcond=None)
        return beta_fallback, 0.0, np.zeros(n_samples, dtype=int)
    return best_model


def _fit_hyperplane_max_margin(
    X_all: np.ndarray,
    g_all: np.ndarray,
    gate_idx: list[int],
    midpoints: list[np.ndarray],
) -> tuple[np.ndarray, float]:
    cols = sorted(gate_idx)
    d = len(cols)
    X_sub = X_all[:, cols]
    y_sign = np.where(g_all == 1, 1.0, -1.0)

    w = np.zeros(d, dtype=float)
    b = 0.0
    lr = 1.0
    for epoch in range(2000):
        margins = y_sign * (X_sub @ w + b)
        worst = int(np.argmin(margins))
        if margins[worst] < 1.0:
            w += lr * y_sign[worst] * X_sub[worst]
            b += lr * y_sign[worst]
        else:
            lr *= 0.995
            if lr < 1e-5:
                break
        if (epoch + 1) % 200 == 0:
            lr *= 0.7

    if len(midpoints) >= d:
        M_sub = np.array(midpoints)[:, cols]
        M_mean = M_sub.mean(axis=0)
        _, _, vt = np.linalg.svd(M_sub - M_mean, full_matrices=False)
        n_svd = vt[-1]
        if np.dot(n_svd, w) < 0:
            n_svd = -n_svd
        proj = X_sub @ n_svd
        if np.any(g_all == 0) and np.any(g_all == 1):
            p0_max = float(np.max(proj[g_all == 0]))
            p1_min = float(np.min(proj[g_all == 1]))
            if p1_min > p0_max:
                w = n_svd
                b = -0.5 * (p0_max + p1_min)

    norm = float(np.linalg.norm(w))
    if norm < 1e-12:
        w = np.ones(d, dtype=float)
        norm = float(np.linalg.norm(w))
    w /= norm
    b /= norm

    def margin_of(wv: np.ndarray):
        nv = float(np.linalg.norm(wv))
        if nv < 1e-12 or not (np.any(g_all == 0) and np.any(g_all == 1)):
            return -1e9, w, b
        wn = wv / nv
        s = X_sub @ wn
        s0 = float(np.max(s[g_all == 0]))
        s1 = float(np.min(s[g_all == 1]))
        return 0.5 * (s1 - s0), wn, -0.5 * (s0 + s1)

    best_m, w, b = margin_of(w)
    rng_loc = np.random.default_rng(123)
    for step_scale in (0.05, 0.01, 0.002, 0.0005):
        for _ in range(400):
            cand_w = w + rng_loc.normal(scale=step_scale, size=d)
            m, wn, bn = margin_of(cand_w)
            if m > best_m:
                best_m, w, b = m, wn, bn

    full_w = np.zeros(5, dtype=float)
    for idx_local, col in enumerate(cols):
        full_w[col] = float(w[idx_local])
    return full_w, float(-b)


def solve(oracle, points):
    rng = np.random.default_rng(2026)

    init_pts = _generate_initial_points()
    init_pts = init_pts[: oracle.remaining]
    y_init = np.array(oracle.ask_many(init_pts, phase="initial_design"), dtype=float)
    X_all = np.array(init_pts, dtype=float)
    y_all = y_init.copy()

    beta, jump, g_all = _fit_poly_and_jump(X_all, y_all, rng)

    def predict_poly(x) -> float:
        return float(np.dot(_poly_features(x), beta))

    def classify_point(x, y_val: float) -> int:
        p0 = predict_poly(x)
        return 1 if abs((y_val - p0) - jump) < abs(y_val - p0) else 0

    probe_reserve = 10
    bisect_budget = max(0, oracle.remaining - probe_reserve)
    steps_per_bracket = 10
    num_brackets = bisect_budget // steps_per_bracket

    midpoints = []
    used_pairs = set()

    for _ in range(num_brackets):
        idx0 = np.where(g_all == 0)[0]
        idx1 = np.where(g_all == 1)[0]
        if len(idx0) == 0 or len(idx1) == 0:
            break

        best_pair = None
        best_pair_score = -1e9
        for i0 in idx0:
            dists = np.linalg.norm(X_all[idx1] - X_all[i0], axis=1)
            nearest_k = idx1[np.argsort(dists)[: min(5, len(idx1))]]
            for i1 in nearest_k:
                pair_key = (int(i0), int(i1))
                if pair_key in used_pairs:
                    continue
                seg_len = float(np.linalg.norm(X_all[i1] - X_all[i0]))
                mid0 = 0.5 * (X_all[i0] + X_all[i1])
                div = (
                    1.0
                    if not midpoints
                    else float(min(np.linalg.norm(mid0 - m) for m in midpoints))
                )
                sc = div - 0.15 * seg_len
                if sc > best_pair_score:
                    best_pair_score = sc
                    best_pair = pair_key

        if best_pair is None:
            break
        used_pairs.add(best_pair)
        lo = X_all[best_pair[0]].copy()
        hi = X_all[best_pair[1]].copy()

        new_X, new_y, new_g = [], [], []
        for _ in range(steps_per_bracket):
            if oracle.remaining <= probe_reserve:
                break
            mid = 0.5 * (lo + hi)
            ym = oracle.ask(mid, phase="bisection")
            gm = classify_point(mid, ym)
            new_X.append(mid)
            new_y.append(ym)
            new_g.append(gm)
            if gm == 0:
                lo = mid
            else:
                hi = mid

        if new_X:
            X_all = np.vstack([X_all, np.array(new_X)])
            y_all = np.concatenate([y_all, np.array(new_y)])
            g_all = np.concatenate([g_all, np.array(new_g)])
        midpoints.append(0.5 * (lo + hi))

    gate_votes = np.zeros(5, dtype=int)
    if midpoints and oracle.remaining >= 2:
        best_m = max(midpoints, key=lambda m: sum(0.05 < float(v) < 0.95 for v in m))
        probe_pts = []
        probe_info = []
        for i in range(5):
            for val_edge in (0.0, 1.0):
                if oracle.remaining - len(probe_pts) <= 0:
                    break
                p = best_m.copy()
                p[i] = val_edge
                probe_pts.append(p)
                probe_info.append((i, val_edge))
        if probe_pts:
            probe_ys = oracle.ask_many(probe_pts, phase="gate_probe")
            probe_gs = [classify_point(p, yv) for p, yv in zip(probe_pts, probe_ys)]
            X_all = np.vstack([X_all, np.array(probe_pts)])
            y_all = np.concatenate([y_all, np.array(probe_ys)])
            g_all = np.concatenate([g_all, np.array(probe_gs)])
            for i in range(5):
                gs_i = [
                    gv for (var_i, _), gv in zip(probe_info, probe_gs) if var_i == i
                ]
                if len(set(gs_i)) >= 2:
                    gate_votes[i] += 1

    w_5d, t_5d = _fit_hyperplane_max_margin(X_all, g_all, [0, 1, 2, 3, 4], midpoints)
    for i in range(5):
        if abs(w_5d[i]) > 0.12:
            gate_votes[i] += 1

    gate_idx = [i for i in range(5) if gate_votes[i] >= 1]
    if not gate_idx:
        gate_idx = [int(np.argmax(np.abs(w_5d)))]

    full_w, thr = _fit_hyperplane_max_margin(X_all, g_all, gate_idx, midpoints)
    proj = X_all @ full_w
    if np.any(g_all == 0) and np.any(g_all == 1):
        if np.min(proj[g_all == 1]) <= np.max(proj[g_all == 0]):
            full_w, thr = w_5d, t_5d
            gate_idx = [i for i in range(5) if abs(full_w[i]) > 0.08]

    Phi_all = np.array([_poly_features(x) for x in X_all])
    design_all = np.column_stack([Phi_all, g_all.astype(float)])
    theta_all, _, _, _ = np.linalg.lstsq(design_all, y_all, rcond=None)
    beta = theta_all[:16]
    jump = float(theta_all[16])

    pair_list = [(i, j) for i in range(5) for j in range(i + 1, 5)]
    interactions = []
    inter_vars_set = set()
    best_pair_idx = int(np.argmax(np.abs(beta[6:])))
    for k, (i, j) in enumerate(pair_list):
        coef = float(beta[6 + k])
        if abs(coef) > 0.08 or k == best_pair_idx:
            interactions.append(
                {
                    "variables": [VAR_NAMES[i], VAR_NAMES[j]],
                    "type": "product",
                    "coefficient": round(coef, 6),
                }
            )
            inter_vars_set.add(i)
            inter_vars_set.add(j)

    relevant_variables = []
    irrelevant_variables = []
    for i, name in enumerate(VAR_NAMES):
        is_rel = (
            abs(float(beta[1 + i])) > 0.02
            or (i in inter_vars_set)
            or (i in gate_idx)
        )
        if is_rel:
            relevant_variables.append(name)
        else:
            irrelevant_variables.append(name)

    gate_var_names = [VAR_NAMES[i] for i in sorted(gate_idx)]
    coefs_dict = {
        VAR_NAMES[i]: (round(float(full_w[i]), 6) if i in gate_idx else 0.0)
        for i in range(5)
    }
    discontinuities = [
        {
            "gate_variables": gate_var_names,
            "boundary": {
                "form": "linear",
                "coefficients": coefs_dict,
                "threshold": round(float(thr), 6),
                "active_when": "greater_equal",
            },
            "jump": round(float(jump), 6),
        }
    ]

    terms = [f"{float(beta[0]):.6f}"]
    for i, name in enumerate(VAR_NAMES):
        b_i = float(beta[1 + i])
        if abs(b_i) > 1e-5:
            terms.append(f"{b_i:+.6f}*{name}")
    for k, (i, j) in enumerate(pair_list):
        c_ij = float(beta[6 + k])
        if abs(c_ij) > 1e-5:
            terms.append(f"{c_ij:+.6f}*{VAR_NAMES[i]}*{VAR_NAMES[j]}")

    gate_lhs = " + ".join(
        f"{float(full_w[i]):.6f}*{VAR_NAMES[i]}" for i in sorted(gate_idx)
    )
    terms.append(f"+ ({float(jump):.6f} if {gate_lhs} >= {float(thr):.6f} else 0.0)")
    model_expression = " ".join(terms)

    predictions = []
    for p in points:
        val = float(np.dot(_poly_features(p), beta))
        g_val = sum(coefs_dict[VAR_NAMES[i]] * float(p[i]) for i in sorted(gate_idx))
        if g_val >= round(float(thr), 6):
            val += float(jump)
        predictions.append(round(val, 6))

    return {
        "relevant_variables": relevant_variables,
        "irrelevant_variables": irrelevant_variables,
        "interactions": interactions,
        "discontinuities": discontinuities,
        "model_expression": model_expression,
        "predictions": predictions,
        "notes": (
            f"Spent {oracle.spent}/{oracle.budget} queries: 70 initial space-filling/corner "
            "points for joint RANSAC+OLS polynomial/jump recovery, followed by diverse "
            "bracket bisection and full-range coordinate probes to pinpoint the switching hyperplane."
        ),
    }