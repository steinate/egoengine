"""Export the static housing/table from the exact reconstructed episode for a passive trial."""

from common import TASKS, geometry, np, sys, Path
from shapes import hulls

task = sys.argv[1]
parts, table, _ = geometry(TASKS[task][0])
tri, poses = parts["housing"]
if not np.allclose(poses, poses[0], atol=1e-6):
    raise ValueError("fixture motion requires replay")
pieces = hulls(task, tri)
assert pieces
np.savez_compressed(
    Path(sys.argv[2]),
    housing_pose=poses[0],
    table=table,
    **{"housing_piece_" + str(i): v for i, v in enumerate(pieces)}
)
print("fixture", task, len(pieces), table, flush=True)
