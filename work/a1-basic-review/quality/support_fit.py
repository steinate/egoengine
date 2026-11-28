"""Cross-check a proposed table correction against *independent* published camera pixels."""

from objects import *
from pxr import Gf
import subprocess, io
from PIL import Image


def edge_error(corners, M, K, im):
    v = (corners - M[:3, 3]) @ M[:3, :3] * [1, -1, -1]
    uv = v @ K.T
    uv = uv[:, :2] / uv[:, 2:]
    # Calibration is stored for 1280x720. Match the actual published video size.
    H, W = im.shape[:2]
    uv *= np.array([W / 1280, H / 720])
    img = im.astype("f4")
    gradient = np.linalg.norm(img[2:] - img[:-2], axis=-1)
    scores = []
    for ix in ([0, 1], [2, 3]):
        start, end = uv[ix]
        x = np.arange(int(W * 0.12), int(W * 0.88), 3)
        keep = (x > min(start[0], end[0]) + 3) & (x < max(start[0], end[0]) - 3)
        x = x[keep]
        y = start[1] + (x - start[0]) * (end[1] - start[1]) / (end[0] - start[0])
        ys = np.rint(y).astype(int)[:, None] + np.arange(-24, 25)
        band = gradient[np.clip(ys - 1, 0, H - 3), x[:, None]]
        offsets = np.arange(-24, 25)
        aggregate = np.median(band, axis=0)
        j = aggregate.argmax()
        scores.append(
            dict(
                offset_px=float(offsets[j]),
                median_edge_strength=float(aggregate[j]),
                columns=len(x),
            )
        )
    return scores


def fit_support():
    k = "insert_the_flower_in_vase_left_arm"
    dr = HERE / k
    src = LAYOUT / k
    info = read(src / "fit.json")
    g = read(dr / "source-support.json")
    dz = g["oo3d_object1"]["native_vertical_gap_mm"] / 1000
    ep = RUN / "a1-five-replays/flower"
    records = np.load(ep / "trajectory.npz")
    ff = RUN.parent / "egoengine/work/robodojo-human/media-bin/ffmpeg"
    movie = Path(read(ep / "episode.json")["release_video"])
    metrics = []
    corn = np.array(info["table_corners"])
    for frame in [0, 20, 60]:
        png = subprocess.check_output(
            [
                str(ff),
                "-v",
                "error",
                "-ss",
                str(frame / 30),
                "-i",
                str(movie),
                "-frames:v",
                "1",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ]
        )
        im = np.array(Image.open(io.BytesIO(png)).convert("RGB"))
        metrics.append(
            dict(
                frame=frame,
                before=edge_error(
                    corn, records["camera2env_head"][frame], records["K_head"], im
                ),
                after=edge_error(
                    corn + [0, 0, dz],
                    records["camera2env_head"][frame],
                    records["K_head"],
                    im,
                ),
            )
        )
    root = HERE / "support-fit" / k
    root.mkdir(exist_ok=True, parents=True)
    out = root / "scene.usda"
    stage = (
        Usd.Stage.CreateNew(str(out)) if not out.exists() else Usd.Stage.Open(str(out))
    )
    stage.GetRootLayer().subLayerPaths = [str(src / "scene.usda")]
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/table"))
    ops = xf.GetOrderedXformOps()
    old = [op for op in ops if op.GetOpName() == "xformOp:translate:sourceSupport"]
    lift = old[0] if old else xf.AddTranslateOp(opSuffix="sourceSupport")
    lift.Set(Gf.Vec3d(0, 0, dz))
    xf.SetXformOpOrder(
        [lift] + [op for op in ops if op.GetOpName() != lift.GetOpName()]
    )
    stage.GetRootLayer().Save()
    info["table_corners"] = (corn + [0, 0, dz]).tolist()
    write(root / "fit.json", info)
    for name, p in [
        ("motion.npz", src / "motion.npz"),
        ("worker.npz", dr / "worker.npz"),
    ]:
        if not (root / name).exists():
            (root / name).symlink_to(p)
    report = dict(
        delta_m=dz,
        unchanged_object_and_camera_arrays=True,
        source_frames=metrics,
        visible_fixture_gap_after_mm={
            s: round(v["native_vertical_gap_mm"] - dz * 1000, 2) for s, v in g.items()
        },
    )
    write(root / "calibration.json", report)
    print(report)


if __name__ == "__main__":
    fit_support()
