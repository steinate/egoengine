"""Free-space transitions must not edit held paths or depend on world origin."""

import numpy as np
from scipy.spatial.transform import Rotation
from phase_targets import neutral_transitions

n = 240
time = np.arange(n) / 30
x = np.tile(np.eye(4), (n, 1, 1))
x[:, :3, 3] = [0.3, 0.4, 1.2]
x[:, :3, :3] = Rotation.from_euler("z", np.linspace(0, 1, n)).as_matrix()
neutral = np.eye(4)
neutral[:3, 3] = [0, -0.2, 0.7]
events = [
    dict(contact_start=90, end_exclusive=140),
    dict(contact_start=200, end_exclusive=225),
]
y = neutral_transitions(x, neutral, events, time)
for e in events:
    assert np.array_equal(
        y[e["contact_start"] : e["end_exclusive"]],
        x[e["contact_start"] : e["end_exclusive"]],
    )
assert np.allclose(y[0], neutral)
T = np.eye(4)
T[:3, :3] = Rotation.from_euler("x", 0.7).as_matrix()
T[:3, 3] = [3, 2, 1]
assert np.allclose(
    neutral_transitions(T @ x, T @ neutral, events, time), T @ y, atol=1e-12
)
assert np.max(np.linalg.norm(np.diff(y[:, :3, 3], axis=0), axis=1)) < 0.07
print(
    "PASS exact contact targets, neutral start, frame count/time, common coordinate equivariance"
)
z = neutral_transitions(x, neutral, events, time, support_top=0.9)
for e in events:
    assert np.array_equal(
        z[e["contact_start"] : e["end_exclusive"]],
        x[e["contact_start"] : e["end_exclusive"]],
    )
# First 40% of approach lifts vertically outside the table footprint.
assert np.allclose(z[30:54, :2, 3], neutral[:2, 3])
assert z[54, 2, 3] >= 1.02 - 1e-8
print("PASS source holds unchanged; vertical table-edge clearance before approach")
