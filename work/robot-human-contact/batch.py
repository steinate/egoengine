"""Fresh, isolated, unattended batches. Each shard owns its GPU and output tree."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    for name in ["run", "output", "data-python", "ik-python"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--select", nargs="*")
    p.add_argument("--motion-workers", type=int, default=4)
    p.add_argument(
        "--reuse-preparation",
        type=Path,
        help="Reuse matching completed contact/prior/fit/coarse stages; refine into a fresh directory",
    )
    p.add_argument(
        "--catalog", type=Path, help="Source-only catalog for arbitrary episodes"
    )
    p.add_argument(
        "--coarse-only",
        action="store_true",
        help="Diagnostic sequential IK only; skip shared-root window refinement",
    )
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--shard-count", type=int, default=1)
    p.add_argument(
        "--upstream", type=Path, help="Pinned GrabNet, MANO and hoi-retarget checkouts"
    )
    p.add_argument("--grabnet-models", type=Path)
    p.add_argument("--mano-model", type=Path)
    a = p.parse_args()
    use_prior = any([a.upstream, a.grabnet_models, a.mano_model])
    if use_prior:
        if not all([a.upstream, a.grabnet_models, a.mano_model]):
            p.error(
                "GrabNet mode requires --upstream, --grabnet-models and --mano-model"
            )
        required = [
            a.grabnet_models / "coarsenet.pt",
            a.grabnet_models / "refinenet.pt",
            a.mano_model,
            a.upstream / "GrabNet/grabnet/models/models.py",
            a.upstream / "hoi-retarget/hoi_retarget/optimization/window.py",
        ]
        missing = [str(f) for f in required if not f.is_file()]
        if missing:
            p.error("Missing trained dependency; no fallback: " + ", ".join(missing))
        if a.coarse_only:
            p.error("GrabNet + official HOI cohort requires complete refinement")
    if a.motion_workers < 1:
        p.error("motion-workers must be positive")
    if not 0 <= a.shard_index < a.shard_count:
        p.error("Invalid shard index/count")
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    code = out / "code"
    code.mkdir()
    for f in Path(__file__).parent.iterdir():
        if f.is_file() and (
            f.suffix in (".py", ".json", ".md", ".txt")
            or f.name == "CONTACTOPT_LICENSE"
        ):
            shutil.copy2(f, code / f.name)
    manifest = dict(
        status="running",
        started_unix=time.time(),
        shard=[a.shard_index, a.shard_count],
        motion_workers=a.motion_workers,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        code_sha256={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in code.iterdir()
        },
        stages=[],
        pipeline=(
            "grabnet_contactopt_official_hoi" if use_prior else "geometric_experimental"
        ),
    )

    def save():
        (out / "batch.json").write_text(json.dumps(manifest, indent=2))

    def stage(name, python, script, *args):
        # Keep the venv interpreter path: resolving its symlink discards venv
        # package discovery and can accidentally run the system interpreter.
        t = time.monotonic()
        command = [str(python.absolute()), str(code / script), *map(str, args)]
        with (out / (name + ".log")).open("w") as log:
            proc = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        manifest["stages"].append(
            dict(
                stage=name,
                command=command,
                seconds=time.monotonic() - t,
                exit_code=proc.returncode,
            )
        )
        save()
        if proc.returncode:
            raise RuntimeError(name + " failed; see log")

    save()
    try:
        if a.catalog:
            shutil.copy2(a.catalog, out / "catalog.json")
        else:
            stage(
                "catalog",
                a.data_python,
                "catalog.py",
                "--run",
                a.run.resolve(),
                "--output",
                out / "catalog.json",
            )
        catalog = json.loads((out / "catalog.json").read_text())
        jobs = catalog["jobs"]
        unknown = set(a.select or []) - {j["id"] for j in jobs}
        if unknown:
            raise ValueError("Unknown selections: " + str(sorted(unknown)))
        jobs = [j for j in jobs if not a.select or j["id"] in a.select]
        catalog["jobs"] = sorted(jobs, key=lambda j: j["id"])[
            a.shard_index :: a.shard_count
        ]
        (out / "catalog.json").write_text(json.dumps(catalog, indent=2))
        if a.reuse_preparation:
            prepared = a.reuse_preparation.resolve()
            previous = json.loads((prepared / "batch.json").read_text())
            if previous["pipeline"] != manifest["pipeline"]:
                raise ValueError(
                    "Prepared pipeline differs; refusing mixed prior provenance"
                )
            if json.loads((prepared / "catalog.json").read_text()) != catalog:
                raise ValueError(
                    "Prepared catalog differs; reuse requires the identical cohort"
                )
            required = {"contacts", "supports", "grasps", "motion"}
            if use_prior:
                required.add("grabnet")
            done = {r["stage"] for r in previous["stages"] if r["exit_code"] == 0}
            reused = previous.get("reused_preparation", {}).get("files", {})
            done.update("grabnet" if name == "priors" else name for name in reused)
            if not required <= done:
                raise ValueError(
                    "Preparation is incomplete; refusing live intermediate outputs"
                )
            dependencies = [
                "extract_contacts.py",
                "support_cache.py",
                "surface_cache.py",
                "geometry.py",
                "fit_grasp.py",
                "joint_limits.json",
                "joint_policy.py",
                "thumb_model.py",
                "finger_collision.py",
                "contactopt_kernel.py",
                "grabnet_prior.py",
                "prior_to_worker.py",
                "solve_motion.py",
                "worker_model.py",
                "closure.py",
                "collision_limit.py",
                "upstream.py",
                "upstream-lock.json",
                "policy.json",
                "visual_policy.py",
                "hand_sdf_limit.py",
                "wrist_limit.py",
                "motion_policy.py",
                "phase_targets.py",
            ]
            recompute_motion = any(
                previous["code_sha256"].get(name) != manifest["code_sha256"].get(name)
                for name in (
                    "solve_motion.py",
                    "phase_targets.py",
                    "closure.py",
                    "worker_model.py",
                    "wrist_limit.py",
                    "motion_policy.py",
                )
            )
            for name in dependencies:
                if name in (
                    "solve_motion.py",
                    "closure.py",
                    "worker_model.py",
                    "wrist_limit.py",
                    "motion_policy.py",
                    "phase_targets.py",
                ):
                    continue
                if previous["code_sha256"].get(name) != manifest["code_sha256"].get(
                    name
                ):
                    raise ValueError("Prepared stage dependency changed: " + name)
            reused = {}
            for name in (
                ["contacts", "supports", "grasps"]
                + ([] if recompute_motion else ["motion"])
                + (["priors"] if use_prior else [])
            ):
                source = prepared / name
                files = {
                    str(f.relative_to(source)): hashlib.sha256(
                        f.read_bytes()
                    ).hexdigest()
                    for f in source.rglob("*")
                    if f.is_file()
                }
                if not files:
                    raise ValueError("Empty prepared stage: " + name)
                (out / name).symlink_to(source, target_is_directory=True)
                reused[name] = files
            manifest["reused_preparation"] = dict(
                source=str(prepared),
                files=reused,
                source_batch_sha256=hashlib.sha256(
                    (prepared / "batch.json").read_bytes()
                ).hexdigest(),
                recomputed_stages=["motion"] if recompute_motion else [],
            )
            save()
            if recompute_motion:
                stage(
                    "motion",
                    a.ik_python,
                    "solve_motion.py",
                    "--run",
                    a.run.resolve(),
                    "--contacts",
                    out / "contacts",
                    "--grasps",
                    out / "grasps",
                    "--support-cache",
                    out / "supports",
                    "--output",
                    out / "motion",
                )
        else:
            stage(
                "contacts",
                a.data_python,
                "extract_contacts.py",
                "--catalog",
                out / "catalog.json",
                "--output",
                out / "contacts",
            )
            stage(
                "supports",
                a.data_python,
                "support_cache.py",
                "--contacts",
                out / "contacts",
                "--output",
                out / "supports",
            )
            prior_args = []
            if use_prior:
                stage(
                    "grabnet",
                    a.data_python,
                    "grabnet_prior.py",
                    "--upstream",
                    a.upstream.resolve(),
                    "--models",
                    a.grabnet_models.resolve(),
                    "--mano",
                    a.mano_model.resolve(),
                    "--contacts",
                    out / "contacts",
                    "--output",
                    out / "priors",
                )
                prior_args = ["--grabnet-priors", out / "priors"]
            stage(
                "grasps",
                a.data_python,
                "fit_grasp.py",
                "--run",
                a.run.resolve(),
                "--contacts",
                out / "contacts",
                "--support-cache",
                out / "supports",
                "--output",
                out / "grasps",
                *prior_args,
            )
            stage(
                "motion",
                a.ik_python,
                "solve_motion.py",
                "--run",
                a.run.resolve(),
                "--contacts",
                out / "contacts",
                "--grasps",
                out / "grasps",
                "--support-cache",
                out / "supports",
                "--output",
                out / "motion",
            )
        final_motion = out / "motion"
        if not a.coarse_only:
            final_motion = out / "refined-motion"
            stage(
                "refinement",
                a.ik_python,
                "whole_body.py",
                "--run",
                a.run.resolve(),
                "--contacts",
                out / "contacts",
                "--grasps",
                out / "grasps",
                "--motion",
                out / "motion",
                "--output",
                final_motion,
                "--workers",
                a.motion_workers,
                *(
                    ["--hoi-upstream", a.upstream.resolve() / "hoi-retarget"]
                    if use_prior
                    else ["--window"]
                ),
            )
        stage(
            "verification",
            a.data_python,
            "verify_motion.py",
            "--run",
            a.run.resolve(),
            "--contacts",
            out / "contacts",
            "--motion",
            final_motion,
        )
        stage(
            "summary",
            a.data_python,
            "summarize.py",
            "--coarse-motion",
            out / "motion",
            "--catalog",
            out / "catalog.json",
            "--contacts",
            out / "contacts",
            "--grasps",
            out / "grasps",
            "--motion",
            final_motion,
            "--output",
            out / "results.json",
        )
        # One source of truth for missing inputs, unsupported contacts and
        # failures. Process completion must never stand in for clip acceptance.
        tasks = json.loads((out / "results.json").read_text())["tasks"]
        manifest.update(
            status="completed_with_explicit_job_results",
            tasks=tasks,
            final_motion=str(final_motion),
            finished_unix=time.time(),
            visual_review="not_performed",
            published=False,
        )
    except Exception as exc:
        manifest.update(
            status="batch_failed", error=repr(exc), finished_unix=time.time()
        )
        save()
        raise
    save()
    print(json.dumps(manifest["tasks"], indent=2))


if __name__ == "__main__":
    main()
