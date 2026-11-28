"""Recover a published close-laptop take whose base remains on its support."""

from pathlib import Path
import json
import assemble, extract
from joint_fit import fit

D = Path(__file__).resolve().parent
old = D.parent / "a1-articulation"
target = D / "inputs"
target.mkdir(exist_ok=True)
(D / "a1-five-replays").mkdir(exist_ok=True)
key = "close_the_laptop"
row = next(
    v
    for v in json.load(open(old / "joins.json"))
    if Path(v["table"]).parent.name == key and Path(v["table"]).stem == "episode_000002"
)
extract.D = target
extract.extract((key, row))
fit(key, directory=target / key)
assemble.D = target
assemble.build(key)
