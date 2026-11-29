"""Regression for overlap replanning: committed prefixes and failure atomicity."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import MethodType
import numpy as np
from hoi_backend import load_projector


def test(upstream):
    Projector, _ = load_projector(upstream)
    from hoi_retarget.config import ProjectionConfig

    for start, end, fail_again in [(34, 54, False), (0, 20, False), (34, 54, True)]:
        worker = Projector.__new__(Projector)
        cfg = ProjectionConfig(urdf_path="unused.urdf", base_body_name="avatar")
        worker.cfg = replace(
            cfg, window=replace(cfg.window, window_size=20, max_wall_time=20.0)
        )
        original_cfg = worker.cfg
        worker.window_status = []
        calls = []
        source = np.arange(90 * 3, dtype=float).reshape(90, 3)
        accumulated = {"q": source.copy()}

        def attempt(self, prep, a, b, data):
            calls.append((a, b))
            self.window_status.append(dict(start=a, end=b, status="failed"))
            if len(calls) == 1 or fail_again:
                raise RuntimeError("Official HOI window failed; test fixture")
            self.window_status[-1]["status"] = "solved"
            result = data["q"][a:b].copy()
            pin = self.cfg.window.pin_frames if a else 0
            result[pin:] += 0.5
            return {"q": result}

        worker._solve_window_attempts = MethodType(attempt, worker)
        try:
            result = worker._solve_window(None, start, end, accumulated)
        except RuntimeError:
            assert fail_again
            assert np.array_equal(accumulated["q"], source)
        else:
            assert not fail_again and len(calls) == 2
            a, b = calls[1]
            pin = original_cfg.window.pin_frames if a else 0
            assert np.array_equal(accumulated["q"][: a + pin], source[: a + pin])
            assert np.array_equal(accumulated["q"][b:], source[b:])
            assert np.array_equal(
                accumulated["q"][a + pin : b], source[a + pin : b] + 0.5
            )
            assert np.array_equal(result["q"], accumulated["q"][start:end])
        assert worker.cfg is original_cfg
    print("Overlap retry: fixed prefix, forward extension, failed retry atomicity PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upstream", type=Path, required=True)
    test(parser.parse_args().upstream)
