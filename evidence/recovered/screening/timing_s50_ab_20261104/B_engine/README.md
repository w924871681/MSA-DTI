# B 组：用真实 Bitbrains 历史 VM 筛选候选配置

本阶段以 A 组确定的 C1_A22 为筛库参照，分别使用 H=1 和 H=4 的 C1 源检查点。在原源训练 VM 和 A 组之外，取既有 Bitbrains 校准池的完整 20 台 VM 作为新 B 组，每台有四种 H/K 组合。这些 VM 曾参与原实验，本阶段属于历史数据的重新分析。新流程需在划分 C、D、E 时排除整组 B。VM 名单在 `cohort/roles.json`，预算、身份、原始轨迹起点、支持量、验证与后段时点在 `cohort/cases.json`。

## 实验口径

每台 VM 按既有预选预算分配规则获得一个预算，其四个任务共用。紧、中、宽预算分别分配至 7、6、7 台 VM，预算为设定的模型资源上限。先按参数量和单次推理运算量排除不可行配置，再加载源权重。每个可行模型仅用支持窗口作 50 次 SGD 更新，随后在同一套验证窗口上计算 MSE。检查段从验证数据决定时刻 T 的预测起点开始，使用的目标值全部晚于 T。运行先封存该任务全部可行候选的验证预测、适配参数指纹和验证 MSE，然后用这些固定权重对检查段作预测。输入和预测标签可从包内的真实 VM 观测前缀和检查数据复建。

每种配置分别累计两类胜出。① 检查 MSE 最低的可行挑战者，若其检查 MSE 严格低于 A22，检查胜出计数加一。② 验证 MSE 最低的可行挑战者，若其验证 MSE 和检查 MSE 均严格低于 A22，验证胜出计数加一。误差相同的挑战者依次以参数量、运算量、架构编号打破并列。任一类计数达到 2 即入围，不把两类计数相加；同一个挑战者可以在同一任务的两类计数中各获一次。A22 沿用既定参照保留一次。80 项是历史筛选案例，同台 VM 的四个案例存在依赖。

## 读哪些文件

| 文件 | 内容 |
| --- | --- |
| `outputs/retained_bank.json` | 最终保留配置、可行次数、两种计数、架构参数和每个跨度的源检查点指纹。没有指定部署参考或替换门槛。 |
| `outputs/architecture_counts.csv` | 全部 66 种架构的入围和淘汰记录，包括零次胜出者 |
| `outputs/case_winners.csv` | 每项的最佳挑战者、是否击败 A22、实际记给谁 |
| `outputs/task_scores.csv` | 每个可行配置与任务组合的验证/检查 MSE，以及适配状态是复用还是新算 |
| `results/cases/<任务>/` | 逐窗口验证/检查预测与标签、验证阶段封存和逐模型数值回执 |
| `protocol.json`、`历史适配可复用核验.json` | 本轮固定规则、A 组参照来源、已有适配满足的资格和指纹检查 |
| `engine/`、`selection/`、`cohort/` | GPU 运行引擎与历史适配复用模块、独立计数程序、VM/原始窗口准备程序和数据 |

## 怎样复现

交付 ZIP 的 `dependencies/stage_a/` 包含 A 组源码与源权重。保留配置的检查点路径以这个目录为起点；B 组各 VM 上已适配的临时参数不作为后续通用源初始化。工作目录开发版沿用同级的 `A组_真实数据预选参照`。

在解压后的 B 组根目录运行以下命令。第一条核验交付文件、血缘指纹和逐窗口 MSE，并重建结果。第二条是单独重算筛库，可在有 NumPy 的 CPU 环境运行。

```text
python -I -B selection/verify_release.py
python -I -B selection/screen.py --a-root dependencies/stage_a --results results --output replay_selection
```

使用 CUDA 从源权重重做全部可行模型的适配和预测：

```text
python -I -B -u engine/run_screen.py --a-root dependencies/stage_a --output fresh_gpu
python -I -B selection/screen.py --a-root dependencies/stage_a --results fresh_gpu --output fresh_selection
```

GPU 环境与单任务、多 worker、断点恢复用法见 `engine/README.md`。没有旧实验目录也可重做全部适配。本次复用模式只访问身份、初始化、输入与更新条件均匹配的旧适配和验证记录，并用原权重新推验证结果逐项确认。后段检查预测均由本次运行生成。并发和复用仅用于本轮算得更快，运行用时不作为部署节时结论。
