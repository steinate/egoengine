# 抽屉、旋钮和杯子的 Worker 对照

在既有 Isaac 4.1 工作区的 `run/a1-hoi-refinement/three-task` 下执行。抽屉基线为左臂下抽屉的 continuous，旋钮为右臂顺时针转左灶台的 clear-motion，杯子为 a1-worker-contact/cup-balanced。每个任务只读取一个 InternData-A1 episode。

真人参考来自 [Apple EgoDex 的 test split](https://github.com/apple-aiml-research/ml-egodex)。使用 test/insert_remove_drawer/0、test/screw_unscrew_fingers_fixture/1 和 test/insert_remove_cups_from_rack/0。下载单个成员时可利用 ZIP 中央目录和 HTTP Range。将这三个 HDF5 和 MP4 分别命名为“任务名-编号.hdf5”和“任务名-编号.mp4”。human_reference.py 中列有起止帧、手别和阶段对应关系。参考片段是人工选取的。杯子把右手运动映射到左手，旋钮使用固定螺纹件的一次手指转动。

在带 h5py、NumPy 和 SciPy 的环境运行 `python human_reference.py 输入目录 references`。在服务器按以下顺序生成审阅的骨架和碰撞几何。

```bash
bash ../runtime.sh shapes.py
HOI_TRIAL=-rim bash ../runtime.sh fit.py drawer
HOI_TRIAL=-rim bash ../runtime.sh export_probe.py drawer
bash ../runtime.sh fit.py knob cup
bash ../runtime.sh export_probe.py knob
HOI_TRIAL=-feedback bash ../runtime.sh wrist_path.py cup -44 22 23 11
bash ../../run_env41.sh "$PWD/render.py" drawer drawer-rim
bash ../../run_env41.sh "$PWD/render.py" knob
bash ../../run_env41.sh "$PWD/render.py" cup cup-feedback
```

fit.py 以保留的基线生成新动画，并逐数组验证相机、源帧号、时间和人体根变换。手指屈伸及腕部相对转动经阶段对齐后作为软约束，指腹接触位置取自目标资产。抽屉的手型为从上方钩住抽屉前板内侧。杯子的搜索试过持杯身、捏杯沿和穿过杯柄等候选。contact_search.py 在固定物体参数下搜索以毫米为单位的腕部路径修正，wrist_path.py 用 Worker 自身臂长再解肩、肘和腕，并重新导出最终骨架的碰撞代理。

在 MuJoCo 3.2.7 环境，将三个最终目录的 probe.npz 分别放在 rim/drawer、knob、feedback/cup 下。运行 `python passive.py 目录`。仿真使用整个片段，杯子另有仅搬运窗口的试验。输出包含逐帧运动、力和接触状态，分别覆盖旧手、新手、无手及摩擦变化。用 passive_video.py 加载相同 Worker ego 相机，记录实际的无驱动物体，导出时核对整段数值轨迹。手的碰撞模型是可平移让位的指节凸包，物体没有控制器；滑轨、铰链、质量、摩擦与手指刚度是估计值。杯子有自由根、杯架和桌面。该试验不是人体肌力或真人动作自然度的实测。

Mac 端运行 `python3 deliver.py 工作目录`，工作目录内须有上述三个验证目录、无驱动视频及三条真人参考 MP4。该脚本通过 ego-data 校验并下载对应 Isaac 视频，再使用现有的 Downloads 配对基线合成三栏视频。手型放大使用同一组固定裁剪坐标。原轨迹、修正前后视频、同步合成和无驱动录像的帧数与 PTS 都会核验。
