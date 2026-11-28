"""Windowed SQP assembled from official Mink QPs and solved by OSQP.

Object-centric contact targets stay fixed. Neighboring frames are optimized
together with velocity constraints and acceleration/jerk costs. This is an
adapter of the window-optimization principle, not HOI-Retarget's official NLP.
"""

import time
import numpy as np
import scipy.sparse as sp
import mink, osqp


def project_velocity_seed(initial, times, velocity, joint_ranges):
    """Globally project pose seeds onto joint/velocity bounds before window SQP.

    A forward-only clip can propagate a bad initial pose through the whole clip.
    This sparse least-squares projection distributes corrections over time.
    """
    n, d = initial.shape
    if n < 2 or not np.all(np.diff(times) > 0):
        raise ValueError("Need at least two strictly increasing source timestamps")
    I = sp.eye(n * d, format="csc")
    D = sp.kron(
        sp.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n)),
        sp.eye(d),
        format="csc",
    )
    vmax = (np.diff(times)[:, None] * velocity).reshape(-1)
    solver = osqp.OSQP()
    solver.setup(
        P=I,
        q=-initial.reshape(-1),
        A=sp.vstack([I, D], format="csc"),
        l=np.r_[np.tile(joint_ranges[:, 0], n), -vmax],
        u=np.r_[np.tile(joint_ranges[:, 1], n), vmax],
        verbose=False,
        eps_abs=1e-6,
        eps_rel=1e-6,
        max_iter=20000,
    )
    result = solver.solve(raise_error=False)
    if result.info.status_val not in [1, 2] or result.x is None:
        raise RuntimeError("Velocity seed projection: " + result.info.status)
    q = result.x.reshape(n, d)
    if np.any(abs(np.diff(q, axis=0)) > vmax.reshape(n - 1, d) + 1e-4):
        raise RuntimeError("Velocity seed projection violated source-time bound")
    return q


def solve(
    cfg,
    tasks,
    limits,
    set_frame,
    initial,
    times,
    velocity,
    window=64,
    overlap=8,
    iterations=30,
):
    q = project_velocity_seed(initial, times, velocity, cfg.model.jnt_range)
    n, d = q.shape
    reports = []
    for start in range(0, n, window - overlap):
        end = min(n, start + window)
        m = end - start
        pin = min(overlap, m) if start else 0
        if m <= pin:
            break
        if pin:
            # Warm-start the unseen tail continuously from the pinned overlap.
            # Otherwise a valid previous window and an unrelated coarse seed
            # can contradict the trust region before optimization even begins.
            for f in range(start + pin, end):
                step = velocity * (times[f] - times[f - 1])
                q[f] = q[f - 1] + np.clip(q[f] - q[f - 1], -step, step)
        t0 = time.monotonic()
        I = sp.eye(d, format="csc")
        D1 = sp.kron(
            sp.diags([-np.ones(m - 1), np.ones(m - 1)], [0, 1], shape=(m - 1, m)),
            I,
            format="csc",
        )
        D2 = (
            sp.kron(
                sp.diags(
                    [np.ones(m - 2), -2 * np.ones(m - 2), np.ones(m - 2)],
                    [0, 1, 2],
                    shape=(m - 2, m),
                ),
                I,
                format="csc",
            )
            if m >= 3
            else sp.csc_matrix((0, m * d))
        )
        D3 = (
            sp.kron(
                sp.diags(
                    [
                        -np.ones(m - 3),
                        3 * np.ones(m - 3),
                        -3 * np.ones(m - 3),
                        np.ones(m - 3),
                    ],
                    [0, 1, 2, 3],
                    shape=(m - 3, m),
                ),
                I,
                format="csc",
            )
            if m >= 4
            else sp.csc_matrix((0, m * d))
        )
        regularizer = 100 * (D2.T @ D2) + 200 * (D3.T @ D3)
        vbound = (np.diff(times[start:end])[:, None] * velocity).reshape(-1)
        trust = np.tile(np.r_[np.full(3, 0.03), np.full(d - 3, 0.2)], m)
        low = -trust
        high = trust.copy()
        low[: pin * d] = 0
        high[: pin * d] = 0
        for iteration in range(iterations):
            problems = []
            for f in range(start, end):
                cfg.update(q[f])
                set_frame(f)
                problems.append(
                    mink.build_ik(cfg, tasks, 0.02, limits=limits, damping=0.01)
                )
            P = sp.block_diag([p.P for p in problems], format="csc") + regularizer
            linear = np.concatenate([p.q for p in problems]) + regularizer @ q[
                start:end
            ].reshape(-1)
            G = sp.block_diag(
                [
                    p.G if i >= pin and p.G is not None else np.zeros((0, d))
                    for i, p in enumerate(problems)
                ],
                format="csc",
            )
            h = np.concatenate(
                [
                    p.h if i >= pin and p.h is not None else []
                    for i, p in enumerate(problems)
                ]
            )
            current = D1 @ q[start:end].reshape(-1)
            A = sp.vstack([G, D1, sp.eye(m * d)], format="csc")
            lower = np.r_[np.full(len(h), -np.inf), -vbound - current, low]
            upper = np.r_[h, vbound - current, high]
            scale = max(1.0, float(abs(P.diagonal()).max()))
            solver = osqp.OSQP()
            solver.setup(
                P=sp.triu(P / scale, format="csc"),
                q=linear / scale,
                A=A,
                l=lower,
                u=upper,
                verbose=False,
                eps_abs=1e-6,
                eps_rel=1e-5,
                max_iter=10000,
                polishing=True,
            )
            solution = solver.solve(raise_error=False)
            if solution.info.status_val not in (1, 2):
                raise RuntimeError(
                    f"Window {start}:{end}, SQP {iteration}: {solution.info.status}"
                )
            delta = solution.x.reshape(m, d)
            if not np.isfinite(delta).all():
                raise RuntimeError("Nonfinite trajectory update")
            q[start:end] += delta
            if np.max(abs(delta)) < 1e-4:
                break
        reports.append(
            dict(
                start=start,
                end=end,
                iterations=iteration + 1,
                seconds=time.monotonic() - t0,
            )
        )
        print("WINDOW", reports[-1], flush=True)
        if end == n:
            break
    return q, reports
