"""Single source of working bounds for fitting, IK and exported-bone review."""

import hashlib
import json
from pathlib import Path

PATH = Path(__file__).with_name("joint_limits.json")
POLICY = json.loads(PATH.read_text())
POLICY_SHA256 = hashlib.sha256(PATH.read_bytes()).hexdigest()
