from pathlib import Path
import hashlib, sys
import numpy as np

RUN = Path.cwd()
ROOT = RUN / "a1-microwave-family"
sys.path.insert(0, str(RUN / "a1-joint-replan/code"))
from joints import Rig, read, write

REG = ROOT / "input"


def keys():
    return [
        p.name
        for p in sorted(REG.glob("*microwave*"))
        if (p / "config.json").exists() and "from_scratch" not in p.name
    ]


def config(k):
    return read(REG / k / "config.json")


def door_event(cfg):
    return next(e for e in cfg["interaction_windows"] if e.get("mode") != "food")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def apply(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]
