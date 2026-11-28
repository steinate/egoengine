# Worker 接触验收

A 基础操作这一批有 35 个发布片段。每个片段各保留一条物体轨迹，在服务器 `run/a1-hoi-quality` 下独立求解 Worker。原始配对场景、视频和时间戳位于 `run/a1-layout`。

## 怎样复核

在服务器的 `run` 目录执行下列命令。几何检查使用已安装的 Isaac Sim 4.1 Python、USD、PyTorch 和原生 Worker 蒙皮。

```sh
bash a1-hoi-refinement/runtime.sh a1-hoi-quality/quality.py
bash a1-hoi-refinement/runtime.sh a1-hoi-quality/audit_batch.py
bash a1-hoi-refinement/runtime.sh a1-hoi-quality/exact.py
bash a1-hoi-refinement/runtime.sh a1-hoi-quality/self_contact.py
bash a1-hoi-refinement/runtime.sh a1-hoi-quality/bimanual.py
bash a1-hoi-refinement/runtime.sh a1-hoi-quality/cloth_audit.py
bash a1-hoi-refinement/runtime.sh a1-hoi-quality/cloth_sweep.py fold_towels fold_short_pants fold_short_shirts
bash a1-hoi-refinement/runtime.sh a1-hoi-quality/release.py
```

`quality.py` 计算旧版基线。候选的关节和桌面指标由 `quality.audit(h, key, True)` 生成。重复求解或切换 Worker 文件后，需要重新审核该文件对应的几何、动力学和最终编码。完整发布前还需要核对初始化、压紧、承重、交接及释放的实际画面。

## 检查量

- 前 9 帧测有限桌面、物体与 Worker 双侧手部及袖口的间距。空手开场使用 8 mm 的距离。两条恢复抓取的源片段开场已经持物，目标物允许接触，穿透容差取 2 mm。
- 在完整帧率下检查 Worker 原生手臂旋转轴、绝对角度、耦合指节、固定颈部与躯干姿态。局部关节转角上限取每帧 12 度，连续两帧旋转增量之差上限取 4 度。数值是这批 30 fps 调试片的工程验收线。
- 在已记录的刚体及障碍物上用距离场筛查，在原始 USD 三角网上复核开场和最差帧。符号距离在开放、薄壁与非流形网格上有局限。布料另外检测随时间变形的三角面与手部皮肤边的相交。
- 对夹持检查拇指和其他手指在物体相对两侧形成的皮肤接触区。双手托起同一物体时，另测两手能否共同平衡重力与力矩。布料检查与同一材料点两侧的接触。静态接触指标用于筛选，搬运能力另行验证。
- `current_physics.py` 在独立 MuJoCo 环境对已导出的原生指节凸包施加有限的位置、速度和转动控制。物体受到重力与接触作用。用相同试验的无手分支作对照，`control.py` 提供已知可以拿稳的立方体正对照。搬运窗口检验最大位置误差小于 25 mm、最大转角误差小于 20 度、受力接触覆盖超过 95%。释放另外核对承托。质量、摩擦与软组织参数属于建模假设。
- `release.py` 输出逐项结果。`../publication.py` 在生成 Downloads 页面前检查整批结论，并对实际嵌入的每条视频核对 SHA-256。私下试渲染的画面保存在服务器的求解目录中。

## 桌面标定

`support_origin.py` 用可见网格沿竖直方向测量源回放的物体与桌面间隙。`support_fit.py` 在独立 USD 图层中修正左手插花的桌高，并将同一桌沿投影到发布录像的第 0、20 和 60 帧。`calibrated_trial.py` 在该场景中重新求解并导出无驱动物理试验。它沿用同一个 episode 的机器人、物体、相机和时间戳。

## 关节机构的独立验收

左手拉下层抽屉的测试使用发布任务 `pull_the_storagefurniture_left_arm_bottom` 的 `episode_000000`，共 214 帧。抽屉位移由原录像的边缘和配准 CAD 估计，保留发布时钟、物体根变换和机位。机器人画面使用已核对的同机位重渲染。Worker 的拇指在前板外侧，弯曲的手指从上沿扣住内侧。前板与抽屉后板通过沿滑轨方向的投影区分。

- `articulated_contact.py` 用 Worker 本身的肩、肘、腕及手指自由度解整段动作。优化同时考虑前板、柜体、桌面和袖口。指腹接触区域及真人参考拟合提供姿态目标。
- `hook_clearance.py` 对钩握的两侧分别求解，避让前板内外侧的实体。优化包含时域二阶差分。修改骨架后重新导出蒙皮和碰撞代理。
- `solid_check.py` 对每帧的双手和袖口检查独立凸碰撞件。`articulated_gate.py` 再检查原 CAD 表面、关节限位、身体姿态和自碰撞。30 fps 下的门槛是最大关节步长 12°、相邻角步长变化 4°、开场净距 8 mm、最大实体穿透 2 mm、躯干偏离竖直 5°。主要运动帧中，至少 95% 需有两处指腹各至少四个蒙皮顶点位于活动表面 4 mm 以内。
- `three-task/fixture_export.py` 从同一场景导出整个静止柜体或灶台。`mechanism_verdict.py` 使用 MuJoCo 做全时长测试，对 Worker 指节施加有限的力和力矩，活动机构没有电机。保留静止外壳、桌面和重力。摩擦系数取 0.45、0.65、0.80。抽屉全程均方根误差和终点误差都需在 10 mm 内。旋钮对应为 8°。无手对照的终点位移需小于 1 mm 或 1°。显著运动帧的前后一帧范围内，受力接触覆盖需达到 95%，首次接触应先于或落在首次运动帧。
- 网页对照使用渲染的配对轨迹。无驱动试验单独保存结果。发布前核对骨架、物理探针、静态碰撞体、渲染片源的 SHA-256，并比较机械臂、ego 和正面视频的全部帧时间戳。正面观察站姿和桌面，ego 观察柜体遮住的指腹。

皮肤接触区域的优化借鉴 [ContactOpt](https://openaccess.thecvf.com/content/CVPR2021/papers/Grady_ContactOpt_Optimizing_Contact_To_Improve_Grasps_CVPR_2021_paper.pdf)。真人动作软约束来自此前对齐的 [EgoDex](https://github.com/apple-aiml-research/ml-egodex) 片段。数值门槛是此管线的工程验收标准。
