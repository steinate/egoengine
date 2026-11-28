# InternData-A1 关节机构的 Worker 手部重定向

输入是本项目已配对的发布 episode、原始时间戳、物体根位姿、重建的机构关节序列和 Isaac Sim 4.1 场景。输出是原生 Worker 骨架动画、固定相机的 30 fps ego 视频及逐任务检查结果。每个发布任务选择一个 episode，所有候选解复用该 episode。合笔记本采用发布的 episode_000002，原 episode_000000 的底座在第 133 至 134 帧跳变约 36.4 cm。

## 手腕与手指的联合优化

1. 由原始 TCP、夹爪开度和关节轨迹确定哪只手作用于哪个连杆。把目标指腹、局部接触点和法向保存在运动连杆坐标系中。按合、推、边缘捏持、钩拉、旋转、夹持可移动食物和双手折盖使用不同接触布局。重抓可以有多个接触时间窗。
2. 在接近阶段留出手掌通道，先预成形和闭合，再随机构运动。受约束的两骨段初值给出肘部位置。PyTorch 同时优化锁骨、肩、肘、腕和 17 个手指控制量。Worker 的蒙皮把骨骼旋转变成真实皮肤顶点位置。优化包含指腹目标、接触面法向、非接触部位的安全间距、时间平滑，和原生姿态正则。
3. 用运动盖板、静止外壳、食物及桌面构建碰撞约束。CAD 薄片和重复面会破坏射线奇偶符号。本实现先从三角网格计算无符号距离，再从体素网格边界填充外部空间，给薄片保留有限厚度。手与前臂须从桌面上方接近，桌面采用延伸平面。桌面下的深度记录为违反准备姿态净空的量。
4. 对难例继续修接触。打开笔记本按铰链的开启方向区分托举面与外侧面。香肠尝试垂直长轴的侧捏，在物体坐标中采样对置接触并检查单位重力和力矩。微波炉用连续的肘部支撑方向、腕角限制和分段候选选择来兼顾开门和重新抓握。实际材料摩擦、机构阻尼、质量与接触力没有辨识。
5. 逐帧检查每只手 1,997 个手掌、指节及前臂表面顶点。用原始三角网格独立抽查不同手指的指腹邻域。拉和捏要求拇指与食指各自到目标网格的距离不超过 5 mm。按压要求三根指定手指中至少两根满足条件。每三帧取一个接触样本，以摩擦系数 0.6 做正向关节力或力矩检查，食物做单位重力及力矩平衡检查。另计算整段接触中指腹相对连杆的漂移及旋钮绕轴转角。
6. Isaac 回放时校验输入轨迹与场景哈希、逐帧编号与时间戳，以及会话场景中物体变换和原始 USD 时间样本的差。最终导出的每个视频用 ffprobe 实际解码计数，每个下载包做 SHA-256 校验。

参考了 [ContactOpt 的接触优化](https://openaccess.thecvf.com/content/CVPR2021/papers/Grady_ContactOpt_Optimizing_Contact_To_Improve_Grasps_CVPR_2021_paper.pdf)、[ArtiGrasp 的机构交互建模](https://arxiv.org/abs/2309.03891) 和 [D-Grasp 的动力学验证问题](https://eth-ait.github.io/d-grasp/)。本实现直接作用于 Worker 骨架。受力报告是给定轨迹和摩擦假设的几何检查，完整动力学回放与人类主观自然度评测仍是独立验证项。

## 在现有工作区重跑

服务器目录为 `/mnt/data/pengjiaqi/egoengine-workspace/run/a1-hoi-refinement`。它与 `a1-articulation`、`a1-five-replays`、`human41` 和 `runtime41` 同级。前两者提供配对数据、重建 USD 和原渲染器，后两者提供 Worker、原生姿态参考与 Isaac 4.1。运行前需保留原始数据挂载、各物体引用的 USD，以及原工作区的蒙皮模板。代码目录本身不含这些大文件。生成的候选和旧版分开存储。

通常只需在该服务器目录运行 `python3 reproduce.py 发布任务名`。例如 `python3 reproduce.py open_the_microwave_from_scratch` 会依次重建开门、重抓和腕角受限的候选，输出本轮的选定版本。

以拉下层抽屉为例，分步调试时执行以下命令。最终视频位于任务名加所选版本的子目录。

```bash
k=pull_the_storagefurniture_left_arm_bottom
bash runtime.sh solve_hoi.py "$k" --iterations 360
bash runtime.sh contact_fit.py "$k" final
bash runtime.sh publish.py "$k"
v=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["variant"])' "$k/choice.json")
bash runtime.sh slip.py "$k" "$v"
bash ../run_env41.sh "$PWD/render.py" "$k" --delivery --variant "$v"
```

`laptop.py` 准备替换的笔记本 episode。`motion` 分支通过 `solve_hoi.py --iterations 460` 在已有接触段附近吸收持续运动窗。额外分支由 `polish.py`、`contact_fit.py`、`ergonomic.py`、`settle.py` 和 `combine.py` 生成。`adopt.sh` 在新的渲染通过后切换选中版本。各任务的最终版本写入其 `choice.json`。本机运行 `collect.py` 和 `review.py` 可重建 Downloads 中的离线审阅页和视频索引。

## 阅读质量报告

穿入深度是带体素余量的估计，粒度取决于物体尺度。接触率和受力方向通过率的分母是接触阶段的抽样帧。审阅页把最大深度超过 5 mm、任一阶段指定手指接触率低于 90%、受力方向通过率低于 90%，或旋钮平衡力偶通过率低于 90% 的任务标为需要复核。起始、接触、持续作用、末帧和超差帧都可以逐帧查看。对于近似模型重建的铰链角度，报告的零回放误差只说明忠实重放了这条重建轨迹。

## 复现连续动作和笔记本拨盖

在上述服务器工作区完成上一版重定向后，保留各任务的 `choice.json` 和对应的 `worker.npz`。接近与撤手采用缓起缓停的轨迹，作用阶段按活动连杆坐标拟合指面。样条控制量同时作用于肩、肘、腕和手指，优化也计算蒙皮表面的逐帧位移、二阶差分和碰撞距离。旧版动作保留供比较。

以打开笔记本为例，在服务器运行以下命令。第一行沿盖板自由边向两侧投射射线，区分食指托住的下表面与拇指稳定的上表面。第二行从独立的指面顶点和场景三角网格验证接触，生成固定侧视相机。两条视频使用同一份人体动作。

```bash
bash runtime.sh continuous.py --edge
bash runtime.sh continuity_check.py open_the_laptop edgeaction
bash render_motion_set.sh open_the_laptop edgeaction open_the_laptop edgeaction-side
```

普通任务可以按以下顺序生成。需要更密集避碰的任务可以继续用 `continuity_refit.py <task> collision` 优化高风险帧，或用 `grip` 恢复原有接触段的手指姿态。微波炉的局部混合通过 `continuity_select.py <task>` 生成，输出后缀为 `local-motion`。`motion_delivery.py` 的 `PICKS` 记录本轮每个任务选中的候选。

```bash
k=pull_the_storagefurniture_left_arm_bottom
bash runtime.sh continuous.py "$k"
bash runtime.sh continuity_check.py "$k"
bash render_motion_set.sh "$k" continuous
```

本机运行 `python3 motion_delivery.py`，将已完成的视频、接触验证和保留旧版的对照播放器输出到 Downloads。播放器帧号从 0 开始。笔记本使用发布 episode 重建的铰链角度；“首次增加 1°”是运动时序的比较基准。指腹间距与可能的受力方向可以用于筛查，不能替代由力驱动物体的动力学试验。

## 同机位机器人对照

`robot-review/isaac/prepare.py` 读取相同 episode 的发布关节角、夹爪开度、臂座与末端位姿，并用 Franka、Lift2 或 Split Aloha 的 USD 关节锚点计算各连杆变换。场景通过 USD 子层引用已校验的原回放，固定相机的外参、焦距、感光面和近裁剪距离取自相应 Worker 视图。机器人仅显示操作臂及夹爪。原始头部录像仍可在播放器内切换。

在服务器的 `run/a1-hoi-refinement/robot-review` 放入 `isaac/` 的三个脚本与本轮的 `逐任务运动与接触.json`（命名为 `jobs.json`），然后运行以下命令。每个任务生成的 `prep.json` 保存原场景路径、帧数与末端位姿误差；成功编码后才会写入 `complete.json`。

```bash
bash ../runtime.sh prepare.py
bash render_set.sh $(python3 -c 'import json; print(" ".join(r["key"] for r in json.load(open("jobs.json"))))')
```

本机的 `robot-review/deliver_renders.py` 校验下载的机器人画面与 Human ego 全部帧的 PTS，合成为单个双栏视频并更新原对照页。N/P 可切换下一个或上一个任务，左右方向键在暂停时检查相邻帧。

Franka 在人的眼位可能遮住操作物体。`contact_view.py` 给七条 Franka 回放增加相同相机与照明下的腕部、夹爪可见版本。先生成常规视图，再运行 `bash ../runtime.sh contact_view.py`，用 `render_set.sh` 渲染对应的 `<任务>-grip`，最后在本机运行 `python3 deliver_renders.py --focus`。网页在打开笔记本、盖锅盖、关垃圾桶三条默认显示接触视图，支持切回完整操作臂。

## 开微波炉、合纸箱与盖锅盖的对照回放

这四条回放使用当前审阅页上一版 Worker 动画作基线。微波炉的目标取自门把手突起的表面，纸箱和锅盖的目标取自活动盖片上表面。袖口与手部蒙皮一起参加碰撞检查。服务器在本目录中按以下顺序执行。

```bash
for key in open_the_microwave_right_arm_part1 open_the_microwave_from_scratch close_the_package close_the_pot; do
    bash runtime.sh surface_fit.py "$key"
    bash runtime.sh surface_audit.py "$key"
    if [[ "$key" == open_the_microwave* ]]; then
        bash runtime.sh surface_clear.py "$key"
        bash runtime.sh surface_clear.py --balanced "$key"
        variant=surface-grip
    else
        bash runtime.sh lid_contact.py "$key" surface-fit
        variant=surface-top
        if [[ "$key" == close_the_package ]]; then
            bash runtime.sh lid_contact.py "$key" surface-top surface-sheet
            bash runtime.sh sheet_pads.py
            variant=surface-pads
        fi
    fi
    bash runtime.sh surface_probe.py "$key" "$variant"
    bash render_motion_set.sh "$key" "$variant"
done
```

把各个选定目录的 `window-*.npz` 放到本机 `$probe_root/$key/`，在可导入 MuJoCo、SciPy 和 NumPy 的环境中运行 `python surface_dynamics.py "$probe_root/$key"`。对于微波炉，脚本同时输出独立铰链以及加入固定机身碰撞体的结果，两项都有无手对照。用 `python robot-review/deliver_surface.py "$probe_root"` 更新已有的 Downloads 网页。它使用原审阅页的机械臂片源，并核对新旧帧时间戳、场景和物体轨迹。网页里的第一人称视频回放原始物体轨迹，无驱动试验的转角单独显示。

## 肘腕稳定性对照

在上一节四条回放的基础上，于服务器运行 `bash run_stable_arms.sh 任务名`。动作分为自由接近、持物、松开和重抓。持物阶段用物体坐标系中的腕姿与指根角作为参考。肘部依照 Worker 骨长和连续的弯曲方向求解。对于盖片，腕部可沿盖面小幅移动，让肘保持平滑。微波炉重抓允许腕指调整，候选修正逐帧检查原始门把手、门板、机身与袖口，并与上一版的指腹距离比较。

`stability.json` 记录接触段的运动、接触和碰撞指标，`timeline-audit.json` 另列整段、空手和接触时段的世界坐标运动。位移二阶差分的单位为 mm/帧²，转角二阶差分的单位为度/帧²，均在原始 30 fps 上统计。固定正面机位渲染完整人物，第一人称沿用原回放机位。

无驱动试验沿用上一节的 `surface_dynamics.py`，使用这一轮导出的 `window-*.npz`。本机用 `robot-review/deliver_stability.py 任务名 选定版本 stable-front-视角版本 探针根目录` 合成对应任务，四条都完成后运行 `robot-review/deliver_stability.py publish`。每条都检查原输入哈希、相机、帧数和两侧完整视频的时间戳。
