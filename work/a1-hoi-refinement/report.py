"""Build a Chinese per-task comparison from the chosen, locally decoded episodes."""

from collect import DEST
import json
from pathlib import Path


def run():
    records = json.loads((DEST / "质量报告.json").read_text())
    metadata = json.loads((DEST / "配对核验.json").read_text())
    head = [
        "# 关节机构操作的手部验收",
        "",
        "每项使用一个发布 episode。下表的峰值是安全距离场上的穿入估计，包含桌面上方的准备姿态约束。接触率与受力方向通过率取该任务各接触阶段的最低值。5 mm 与 90% 为本轮审阅筛线。",
        "",
        "|任务|发布 episode|帧数|旧峰值 mm|新版峰值 mm|指定指腹接触|受力方向|状态|",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in records:
        k = r["task"]
        m = metadata[k]
        assert m["native_time_verified"] and m["variant"] == r["choice"]
        old = "换片" if r["old_peak_mm"] is None else str(r["old_peak_mm"])
        head.append(
            f"|[{r['name']}](视频/{k}.mp4)|{r['episode']}|{r['frames']}|{old}|{r['peak_mm']}|{r['min_patch_contact_pct']}%|{r['min_directional_support_pct']}%|{'需复核' if r['needs_review'] else '通过筛查'}|"
        )
    head += ["", "## 需要重点看哪些帧", ""]
    for r in records:
        if r["needs_review"]:
            if r.get("balanced_torque_pct") is not None:
                head.append(
                    f"- {r['name']}的平衡力偶抽查通过率为 {r['balanced_torque_pct']}%。手指绕轴转动正确，仍需查看拇指与对向指腹是否形成有效扭矩。"
                )
                continue
            d = json.loads((DEST / "核验" / r["task"] / "holdout.json").read_text())
            s, hd = max(d["hands"].items(), key=lambda p: p[1]["peak_mm"])
            head.append(
                f"- {r['name']}，{'右' if s=='R' else '左'}手。在 {hd['frames_over_5mm']} 帧中穿入估计超过 5 mm，峰值为 {hd['peak_mm']} mm，出现在第 {hd['worst_frame']} 帧。"
            )
    head += [
        "",
        "14 项沿用上一版 episode 与相机；合笔记本由 episode_000000 替换为 episode_000002，固定相机随新场景做了一次平移。各片保留所选发布 episode 的帧号和时间戳。回放场景的关节角沿用先前从源视频与原生模型得到的重建值。",
        "",
        "从头开微波炉在第 746 帧仍有约 45° 的单帧右腕局部转动。拉开储物家具这一条钩住抽屉上沿，接触位置在正面拉手上方。",
        "",
        "包装箱主 USD 直接定义了箱体与两个翻盖网格，三个网格都已渲染并检查。资产引用的 resource/v_0/link_default_0.usd 在两份服务器资产目录中均缺失，其他潜在几何覆盖未核实。",
        "",
        "平面以下的旧版峰值表示手在桌面以下的距离，不能解读为穿过实体桌板的厚度。深度是有限分辨率下的采样估计。机构受力只判断摩擦锥中能否产生所需方向的力或力矩，食物检查单位重力与力矩平衡。真实质量、接触力、摩擦与阻尼尚未经自由动力学验证。",
    ]
    (DEST / "逐任务质量对照.md").write_text("\n".join(head) + "\n")


if __name__ == "__main__":
    run()
