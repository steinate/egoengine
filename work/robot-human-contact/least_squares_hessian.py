"""Expose upstream least-squares residuals without changing its objective.

Uses CasADi's documented custom hess_lag interface for a Gauss--Newton
approximation. Constraint values and Jacobians remain exact; their expensive
second derivatives are omitted. Native feasibility checks remain mandatory.
"""

import ast
import numpy as np


def expose_residuals(source):
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    nodes = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.AugAssign)
        and isinstance(n.target, ast.Name)
        and n.target.id == "total_cost"
    ]
    if not nodes:
        raise RuntimeError("No upstream least-squares terms found")
    for node in sorted(nodes, key=lambda n: n.lineno, reverse=True):
        value = node.value
        if not isinstance(value, ast.BinOp) or not isinstance(value.op, ast.Mult):
            raise RuntimeError("Unrecognized upstream objective term")
        weight, squared = value.left, value.right
        if (
            isinstance(squared, ast.Call)
            and isinstance(squared.func, ast.Attribute)
            and squared.func.attr == "sumsqr"
            and len(squared.args) == 1
        ):
            residual = squared.args[0]
        elif (
            isinstance(squared, ast.BinOp)
            and isinstance(squared.op, ast.Pow)
            and isinstance(squared.right, ast.Constant)
            and squared.right.value == 2
        ):
            residual = squared.left
        else:
            raise RuntimeError("Non least-squares upstream objective")
        line = (
            " " * node.col_offset
            + "worker_residuals.append(ca.sqrt("
            + ast.unparse(weight)
            + ") * ca.vec("
            + ast.unparse(residual)
            + "))\n"
        )
        lines.insert(node.end_lineno, line)
    text = "".join(lines)
    anchor = "        total_cost = 0\n"
    if text.count(anchor) != 1:
        raise RuntimeError("Upstream cost initialization changed")
    return text.replace(anchor, anchor + "        worker_residuals = []\n"), len(nodes)


def options(opti, residuals, nonlinear_indices=None):
    import casadi as ca

    residual = ca.vertcat(*residuals)
    # Check at the actual window initializer: the exposed residuals must
    # reproduce the unmodified upstream+Worker objective numerically.
    compare = ca.Function(
        "objective_equivalence", [opti.x], [opti.f, ca.sumsqr(residual)]
    )
    x = np.asarray(opti.debug.value(opti.x, opti.initial()))
    a, b = map(float, compare(x))
    if not np.isfinite([a, b]).all() or abs(a - b) > 1e-8 * max(1, abs(a), abs(b)):
        raise RuntimeError("Gauss--Newton residuals changed the objective")
    J = ca.jacobian(residual, opti.x)
    sigma = ca.MX.sym("lam_f")
    # A pure objective GN matrix can oscillate at curved active inequalities.
    # Multiplier-scaled positive damping stabilizes those constrained steps;
    # unlike adding a penalty to f, it leaves objective/feasibility unchanged.
    multipliers = (
        opti.lam_g if nonlinear_indices is None else opti.lam_g[nonlinear_indices]
    )
    damping = (
        5 * ca.fmax(1, ca.mmax(ca.fabs(multipliers))) if multipliers.numel() else 1e-8
    )
    H = sigma * (2 * J.T @ J) + damping * ca.MX.eye(opti.nx)
    hess = ca.Function(
        "nlp_hess_l",
        [opti.x, opti.p, sigma, opti.lam_g],
        [ca.triu(H)],
        ["x", "p", "lam_f", "lam_g"],
        ["triu_hess_gamma_x_x"],
    )
    return {"hess_lag": hess}


def selftest():
    import casadi as ca

    opti = ca.Opti()
    x = opti.variable(2)
    r = x - ca.DM([2, 3])
    opti.minimize(ca.sumsqr(r))
    opti.subject_to(ca.sumsqr(x) <= 1)
    opti.set_initial(x, [0.2, 0.4])
    opts = options(opti, [r])
    opts.update({"ipopt.print_level": 0, "print_time": False})
    opti.solver("ipopt", opts)
    solved = np.asarray(opti.solve().value(x))
    assert np.max(abs(solved - np.array([2, 3]) / np.sqrt(13))) < 1e-5
    try:
        options(opti, [2 * r])
    except RuntimeError as exc:
        assert "changed the objective" in str(exc)
    else:
        raise AssertionError("Incorrect residual scaling accepted")
    print(
        "GN Hessian: nonlinear constrained optimum correct; altered objective rejected"
    )


if __name__ == "__main__":
    selftest()
