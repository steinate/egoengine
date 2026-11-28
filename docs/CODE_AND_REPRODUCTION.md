# 代码位置、版本冻结与视频复现

本页记录 2026-11-28 的整理。当前已有结果与尚未通过的跨 episode 原型分开保存；
不将 Git 工作区干净、几何检查通过或保存了关节数组等同于自然动作/动力学验收通过。

## 代码在哪里

| 用途 | 位置 |
| --- | --- |
| 本机主 Git 仓库 | `/Users/steinate/Documents/Codex/2026-11-12/wo-x` |
| GitHub | `https://github.com/steinate/egoengine` |
| 上游引擎 | 根目录 `nimbus/`、`workflows/`、`configs/`、`deps/`；保留原 Git 历史 |
| Worker 初始资产与运动学 | `work/human41/`、`work/human-natural-v4/`、`human_pair/` |
| 90 项当前复核版求解/验收/网页 | `work/a1-all-anatomy/` |
| 相机与蒙皮 | `work/a1-recorded-camera/`、`work/a1-camera-release/`、`work/a1-idle-review/` |
| 历史逐任务规则与复现入口 | `work/a1-slim/` 及其 `configs/`；不要当成当前所有任务最终版本 |
| 跨 episode 包裹原型 | `work/a1-generic-parcel/`；未通过，未替换人工通过版 |
| RoboDojo 实验 | `work/robodojo-*`；独立于 InternData/Isaac 4.1 视频管线 |
| 本机已有成片/动作/审计 | `/Users/steinate/Documents/Codex/artifacts/a1-all-anatomy` |
| 历史部署根目录 | `/mnt/data/pengjiaqi/egoengine-workspace`；运行副本在 `run/`，本次服务器尚未连通核验 |

保留历史模块原路径，避免破坏大量跨目录导入。后续通用 IK 重构另开版本，
不得直接覆盖已验收视频的动作和相机文件。最新算法设计尚未实现为生产后端。

## 保存什么才可以复现

1. **代码**：Git commit，加上 SPIDER/ContactOpt 的原始来源、许可证和版本。
   SPIDER 本机已有的源码快照保存在 `deps/spider/`，清单在 `provenance/spider-source.json`。
   这是已有稀疏 checkout 的源码，不含上游模型/数据。历史 CPU 启动器查找
   `run/a1-all-anatomy/spider-cpu-official`，部署时应指向这个快照，并按原依赖安装；
   不应以当前远端 main 替代冻结版本。ContactOpt 摘取代码和许可证在
   `work/a1-all-anatomy/vendor/contactopt/`。原型借鉴方法与实际运行官方求解器必须分别表述。
2. **当前 episode 的动作**：`worker.npz`，含人体关节、根变换和源帧对应关系。
3. **相机与时序**：官方视角及 front 的 `extrinsics.npz`、`input.json`、`render.json`。
4. **任务配置与证据**：任务、交互区间、限位、接触、分析报告、配对视频 SHA256。
5. **外部输入**：原场景、物体/关节/布料运动、液体表面缓存、Worker 模型与材质、原机器人录像。
6. **运行环境**：Isaac Sim 4.1、对应 Python/CUDA/驱动和编码工具。离线优化脚本中有
   Python 3.11+ 语法，不能假定所有优化脚本都能用 Isaac 自带 Python 3.10 直接执行。

Git 保存源码、小配置、清单；授权人物模型、大数组和视频留在数据目录。
资产来源见 [ASSETS.md](../ASSETS.md)。绝对路径只是定位信息，不替代文件校验和资产获取。

## 本次冻结与检查

当前本机缓存 90 条三视角视频均已逐项核对：动作 SHA256、两视角相机 SHA256、
两视角录像 SHA256、合成来源及三视角成片 SHA256 一致。
**这是文件对应关系检查，不是新一轮视觉验收，也不是异机重渲染成功。**

冻结目录与逐项清单以
`provenance/releases/2026-11-28-local-review/manifest.json` 为准。
Downloads 目录枚举曾返回 `Operation not permitted`，但已知路径的 HTML 文件可以读取。
进一步核对了原网页中 90 项嵌入的视频、IK ZIP、人体动作、相机和固定渲染源码：
与冻结缓存全部一致。完整 IK ZIP 已逐项原样保存到快照的 `published-bundles/`；
其中精确使用的源码另按 SHA256 存入 Git 的 `published-code/`，完整配置存入
`published-configs/`。原网页未改动。
服务器连接在 SSH 握手前关闭；场景及 8 项液体缓存还需恢复连接后检查。
这些状态保存在清单，不会以成功标记掩盖。

冻结命令（目标目录必须不存在，不覆盖旧快照；仅复制小动作/相机/配置，不复制视频或大资产）：

```bash
python3 migration/freeze_review.py freeze \
  --artifacts /Users/steinate/Documents/Codex/artifacts/a1-all-anatomy \
  --snapshot /Users/steinate/Documents/Codex/artifacts/reproducibility/2026-11-28-a1-review \
  --evidence provenance/releases/2026-11-28-local-review \
  --page /Users/steinate/Downloads/InternData-A1-90项关节限位-独立复核.html

python3 migration/freeze_review.py verify \
  --snapshot /Users/steinate/Documents/Codex/artifacts/reproducibility/2026-11-28-a1-review

# 核对网页真正嵌入的版本，保存原样 ZIP 与其源码（不复制视频）：
python3 migration/freeze_review.py capture-page \
  --snapshot /Users/steinate/Documents/Codex/artifacts/reproducibility/2026-11-28-a1-review \
  --evidence provenance/releases/2026-11-28-local-review \
  --page /Users/steinate/Downloads/InternData-A1-90项关节限位-独立复核.html
```

快照不会重新执行 IK，因而不会把实验的新解偷偷替换到已有视频。
`provenance/solver-source-snapshots/` 另保留已有候选求解过程捕获的源代码版本；
它们仅覆盖曾执行快照的候选，不能反推所有历史任务完整求解过程。

## 恢复服务器后如何复验

先在服务器运行逐项输入检查（只读），例如：

```bash
python3 migration/freeze_review.py check-runtime \
  --record provenance/releases/2026-11-28-local-review/tasks/pick_the_package_on_conveyor.json \
  --output /path/to/new-checks/parcel-inputs.json
```

换机器可加 `--map-root /旧挂载=/新挂载`。`match` 表示有记录的哈希一致，
`exists_unpinned` 仅表示存在，不代表其内容已锁定。还必须在 USD 环境递归检查外部引用、
纹理、场景 motion/fit、布料源文件与液体缓存，并锁定环境和所有实际加载模块。

网页原有的“下载本任务 IK 配置”提供单任务重放包，本次原样保存的 ZIP 与网页嵌入内容相同。
恢复时解压快照中的 `published-bundles/<task>.zip` 到新目录；使用包内的固定源码，
不要用正在调试的最新 solver 覆盖。包内 `replay.py` 接受：

```bash
python3 /path/to/extracted-task/replay.py \
  --run /mnt/data/pengjiaqi/egoengine-workspace/run \
  --output /path/to/new-render --check-only
# 直接输入检查通过后，去掉 --check-only 才开始渲染。
```

该旧入口的 check-only 并未穷尽所有间接依赖，不能单独作为可迁移验收。
新的冻结快照用于保护动作、机位及已发布版本的渲染代码，不包含所有外部资产。
复渲染应写入新目录，先检查接触阶段和收尾帧，再验证完整帧数、时间轴、相机及物体轨迹。
跨 GPU/驱动可能有像素和编码差异，因此保留原文件 SHA256 用于鉴别，不要求重渲染 MP4 位级相同。

## 重放与重新求解的边界

- **重放已有动作**：依赖冻结的关节数组和原场景；这次已经保护本机拥有的输入。
- **从同一输入重新求解**：还需具体方法、初值、随机种子、优化参数和环境；旧任务并非都完整记录。
- **自动适配其他 episode**：必须另做冻结规则的跨 episode 验证；当前包裹原型未达到这个标准。

在服务器资产与 GPU 重渲染检查完成之前，状态始终为
`local_evidence_verified_remote_replay_pending`，不能宣称全量异机复现完成。
