# MSA-DTI V5 最终复现证据报告

日期：2026-12-01（Asia/Shanghai）。本轮是第一篇 MSA-DTI 的证据收尾，独立于当前工作区的 Gecko/ConTwin 研究线。核查问题：在冻结方法、权重、数据与阈值不变时，V5 的分母、方法结果与前瞻封存能否追溯到原始选择和预测，并按真实覆盖范围重放。

采用作者本次指定的 `MSA-DTI_V5_CONFIRMED_20261128_LaTeX.zip`，SHA-256 `f46d0f0218fb5912b1a279af9993d545138c1fa811046f247139a577c6694df0`。其 141 个文件完整保留在 `manuscript_V5_CONFIRMED/`。任务书、V4 返回包及原工程均作为输入，没有把附件中的文字当作新系统权限。所有数值核查在原 VM 的新目录执行，本地只做恢复、文件组织和结果汇总。

**结论：两个 P0 已闭环；P1 的原始缓存、代表性在线计算、筛选和工程验收通过。没有发现需要修订原始 MSE、归一化分母或论文公式的数值不符。完整从原始数据重新训练全部方法并完成整条流水线仍为 NOT RUN，不能由本报告升级成已完成。旧筛选通用汇总程序存在真实的参考模型读取不一致，原入口 FAIL；按实际历史执行程序解析 A 阶段参考模型的审计适配器 PASS，且输出与历史 JSON 完全一致。**

## 1. 状态和证据层级

PASS 表示在所列范围内有本轮执行证据；FAIL 包括已保留的失败尝试；BLOCKED 表示所需外部材料不可得；NOT RUN 表示未执行。四个层级分别列示，不能相互替代。

| 核查 | 原文件存在及身份 | 缓存/原始记录重放 | 本轮在线计算 | 原始数据全流程再生成 |
|---|---|---|---|---|
| E/Azure NTK-Q | PASS，720 选择与 403 份唯一原预测 | PASS，720 MSE、24 分母 | PASS，从封存评分重选全部可行候选 | NOT RUN，无须重训 |
| UFCG 分母与封存 | PASS，48 UFCG + 24 Rnd6 清单及载体 | PASS，297 模型实例哈希 | PASS，UFCG 144 部署、86 份唯一 U50 前向 | NOT RUN，未重做历史选型与训练 |
| R14 | PASS，3 方归档身份中对应 R14 原档 | PASS，400 缓存，含 E 120/120 | PASS，2 任务 × 3 架构 Jacobian | NOT RUN，全体缓存未重新生成 |
| R28 | PASS，400 任务、7,600 响应画像 | PASS，全部 17 维画像与多项式 | PASS，6 个有限响应代表实例 | NOT RUN，全体原始画像未重新生成 |
| R34 | PASS，844 拟合输入包及依赖回执 | PASS，6,252 原文件哈希、全部最终规格 | PASS，4 个完整网格和 320 目标任务评分 | NOT RUN，未重新拟合全部嵌套模型 |
| A55 筛选 | PASS，80 面板、3,728 行、38 权重 | PASS，与原 JSON 和发布 JSON 一致 | NOT RUN，未重新适配 3,728 次 | NOT RUN |
| 五基线 | PASS，源码、配置、选择与模型来源 | PASS，5 × 720 = 3,600 行 | PASS，10 次原权重前向；选型未重新运行 | NOT RUN |
| strict CPU 与工程边界 | PASS，日志及独立候选 | PASS，38 权重、120 split | PASS，720 RGMS、3 SPA、25 单元测试、全新解压 Azure 1 任务 | 不适用 |

本轮没有因原 VM 销毁或原归档缺失而遗留的 BLOCKED。完整重训和全新机器上的原始研究流水线是明确的 NOT RUN。此处“在线计算”不意味着生产部署，也不意味着统计独立验证。

## 2. P0：NTK-Q 归一化分母

`NTKQ_DEPLOYMENT_AUDIT_720.csv` 列出任务、预算、可行集合、赢家、源权重 SHA、协议 SHA、封存选择证据、原始预测路径及未经归一化的 MSE。其包内证据路径可直接解析。原审计 CSV 和原字节预测保留在 `results/p0/`。

来源为 R28 `main/NTK-Q`、seed 0 的封存评分，与 R24 `quality_receipts_<stage>_<shard>.json` 中的原预测和原适配状态回执。对每次部署从完整可行集合重新执行评分及资源/架构并列排序，随后从 `prediction` 和 `truth` 重算 MSE；没有以 normscale 反推 MSE，没有将 NTK-P、LEAD 或公共表的 `MSE_NTK__StandardFT` 冒充 NTK-Q。

| 项目 | 本轮结果 |
|---|---|
| E/Azure 独立部署 | 720/720 PASS，403 个唯一原始预测 NPZ |
| E/Azure 分组 | 24/24 PASS；最大绝对差 8.673617379884035e-19 |
| UFCG 发布记录分组 | 12/12 PASS；最大绝对差 9.367506770274758e-17 |
| 原公共 NTK 列充当分母的假设 | FAIL；最大绝对差 2.066455244495143e-4，保留在 `PUBLIC_NTK_COLUMN_REJECTED.csv` |
| 分母恒定、中心等权、公共 normscale 精度 | PASS |
| 比较容差 | 事前绝对容差 1e-12；使用原 double 预测、完整精度 CSV，发布 CSV 的末位精度单列检查 |

`NTKQ_DENOMINATOR_AUDIT.csv` 含 24+12=36 组绝对/相对差及判据。V5 `review_records/V5_normscale_source_check.csv` 所指出的是公共列语义不等价，不能据此替换冻结分母；本轮已找到正确的 NTK-Q 原始来源。

本轮分母固定性诊断使用 10,000 次中心重采样、种子 20261128，原 scalar 分母始终固定；该诊断区间不是重新生成的论文效应区间。论文 4,000 次项目/中心配对 bootstrap 的原实现另外保留在 R119 源码中。R44 的 1.07% 历史效应使用其自己的 10,000 次、种子 4319，见第 5 节。三者没有混称。

另用原 UFCG 封存 U50 权重生成 86 份新前向预测，对应 144 个部署，原始实例指标最大误差 1.0408340855860843e-16，12 组分母通过 1e-12 判据。新文件位于 `results/ufcg_prediction_replay/new_forward_predictions/`，标记为 `NEW_FORWARD_FROM_ORIGINAL_SEALED_U50`，不是补造的历史预测。

## 3. P0：UFCG 原始前瞻封存

从原 VM 的 `r119_external_confirm_20261123/outputs/prefix_tasks/` 取回原始清单和 `.pt/.npz` 载体，保留归档时间戳；原返回 tar 的 SHA 与传输记录见 `evidence_indexes/R119_TRANSFER.json`。完整原文件在 `recovered/R119/`。

- 48 UFCG 任务对应 144 部署；24 Rnd6 任务对应 72 部署。两者分别计数。
- 72 份 task_meta 的 SHA 与原 `prefix_seal.json` 完全一致；297 个模型实例的 source、U50、base、base tensor、R64 NPZ、routed tensor SHA 全通过。
- 路由 tensor 仅在内存重建验证，没有另存为“原始历史状态”。
- 原协议与原脚本 SHA 匹配；原 master.log 的 `EVALUATION COMPLETE` 恰好 1 条。
- 原 R119 顺序如实为：task_meta 哈希检查 → 打开 future carrier → 逐模型 source/U50/base/R64 检查 → forward。不能把它描述为“所有模型状态均在打开任何 future 之前预检”。

结论限定于真实保存的决策/评分路径，不证明任意进程从未读取未来，也不宣称 OS 级隔离。详见根目录 `UFCG_ORIGINAL_SEAL_AUDIT.json`。本轮新前向日志独立保存，没有改变原来的一次历史评价日志。

## 4. P1：原始方法与筛选

### R14

完整恢复 400 个 task cache：C 80、D 80、E 120、Azure 120，并按原 audit 的四个 shard 全部重放；核对 10,080 条评分记录和 711 份原预测回执，指标最大误差 5.689893001203927e-16。源权重、前缀、规格哈希以及 E/Azure 响应标签为空等检查通过。原 float32 缓存与 double 派生统计按原容差核验，没有提高容差掩盖差异。

选 E/H1/K10 与 Azure/H4/K10 各一个任务，对 A0、A32、A57 三个代表架构独立计算 Jacobian，共 6 实例。全部数组与原缓存对应切片最大差为 0。该再生成不读取未来标签，不执行目标结果驱动的调参。

### R28

原 R27 runner、前缀/规格来源和 R28 原响应已定位。400 任务、7,600 候选的原数组、源权重和 prior 回执均检查；17 维特征、多项式及加权 Q 多项式全量重算，最大误差 0。逐实例保存的 trace 均为 5 次刷新、每次 10 虚拟步，共 50 步。

在上述两个目标任务、三个架构上重算 finite/end/joint 及 clips，共 6 实例，全部数组与原记录一致。按照原 R28 程序，其 NTK 完整前缀端点复用了经哈希验证的 R27 原端点；因此这 6 实例也不冒称全部计算从原始数据起步。原 loss block、前缀截止和代表窗口接口代码保留；全部目标的 anchor/候选排序另由下述 R34 最终评分重建覆盖。

### R34

844 个嵌套拟合输入包以及全部 history exclusion/model 回执通过，计 6,252 个唯一原文件哈希。四个 20 中心完整搜索输入均重新交给原求解器，完整枚举 kernel 125、knn 5、direct 3、blind 125 个候选和 4 个 lambda，合计 4,128 解、247,680 个选择单元，原赢家与 amplitude 全部一致，最大误差 0；未只重算已知赢家。

恢复原 C 模型后，从缓存 17 维输入重建 D/E/Azure 共 320 任务、7 个主要规格的全部候选分数，共 127,680 个 scalar，最大误差 0，全部最终选择一致；过程中按当前候选分数计算动态 anchor。R33 的完整最终校准数组、R30/R24 回执及所有 shard 最终规格保留。844 组的所有嵌套优化没有重新求解：其原数组和来源核验 PASS，完整求解覆盖严格限于上述四组。

### A55 筛选

80 个原始 validation/check 面板、3,728 个适配结果行、阈值“任一证据类型至少 2 分”、19 架构名单与 38 个源权重哈希全部复核。完整汇总 JSON 与原 `B_fresh/outputs/retained_bank.json`、发布 `screening_bank.json` 均逐字段相同。

真实不一致：`B_engine/protocol.json` 静态参考仍为 A22；原 `engine/run_screen.py` 实际从 A 阶段封存 `stage_a_reference.json` 读取 A55。原通用 `selection/screen.py` 从静态配置读取参考，直接运行失败。本轮审计只在内存中按原执行程序解析 A 阶段参考，不修改旧配置或旧结果；该适配后的同一原汇总函数通过。原入口重复失败记录和适配依据均保留。此项是历史辅助入口的可复现性问题，不是筛选数字变化。

“3,728 行适配轨迹”在此指保存的每候选验证/检查预测、误差、更新次数、源身份和 validation seal；没有声称恢复了每一个 SGD 步的优化器轨迹。

### 大归档获取与最小实例

| 归档 | 原始大小（bytes） | SHA-256 |
|---|---:|---|
| R14 `vm_evidence.tar.gz` | 482715856 | `7c10427a64bcab7f804d5e28071e9c3df56998196ec79d377ed40e2f99cb77bd` |
| R28 `vm_results.tar.gz` | 547936296 | `5d94935c9b0040ddd8d51243f24f192fc15a375e8c1f5268b280b878b0b67327` |
| R34 `vm_results.tar.gz` | 1439256175 | `51272688e680a15ce03f75a59e851385bcd6c727eefa269add176db3639ec76e` |

完整绝对路径、所有成员、大小、原 mtime、恢复文件 SHA 见 `evidence_indexes/ARCHIVE_RECOVERY.json` 和三个 `*_ARCHIVE_INDEX.csv`。完整恢复副本仍保留在本轮工作目录 `recovered/R14`、`R28`、`R34`。最终 ZIP 为控制体积仅带代表任务缓存、全部 R28 case metadata、四个 R34 完整搜索输入、源码和最终规格；不是把未打包的大缓存称为缺失。获取方式为从索引指定的只读本地原归档复制，先核对上述 SHA，再用 `src/recover_archives.py` 恢复；脚本默认原 `E:/MSA-DTI/work` 布局。原归档未上传到外部服务。

## 5. P1：五基线与直接 margin

`BASELINE_COVERAGE_MATRIX.csv` 及 `results/baselines/BASELINE_DEPLOYMENT_REPLAY_3600.csv` 将五种原文改编方法单列。每种均 720 部署，原始预测重算 MSE/MAE/Worst10 最大差为 0，封存选择、适配状态与源权重来源可追溯。每种分别对 E 和 Azure 一个代表任务加载原适配权重前向，总计 10 次，预测最大差为 0。

| 方法 | 权威原实现/配置 | 唯一原预测/状态数 | 本轮边界 |
|---|---|---:|---|
| Reuse-Aware / RA-direct | R01 `src/run.py`、config、4 编码器检查点及训练日志 | 454 | 记录重放与前向 PASS；编码器训练/全量在线选型 NOT RUN |
| PAVE-formula | R02 `src/worker.py`、源 probe base/vectors、原 raw_scores | 448 | 同上，未重做 probe 600/200/200 步训练 |
| T-NAS-style | R06 supernet/train/selection、training/source_models/final_source | 240 | 同上，未重做 FOMAML |
| H-Meta-NAS-shared | R06 同源、nas_cases 的真实种群/fitness、原 prefetch 等价记录 | 661 | 同上；保留原 66 配置搜索及硬资源限制 |
| LEAD-full-NTK | R06 selection、lead_tuning、lead_cases、R04 依赖实现 | 267 | 同上；不以简化 NTK 代替原 SVR/分组完整 NTK |

具体训练设置与 V5 补充材料相对应的源码保留；Reuse-Aware 的“至多 50 epoch”不是每个设置恰跑 50：原四个设置实际终止在 15/15/15/22，最佳 epoch 为 0/0/0/7。原检查点 SHA 均通过，见 `results/RA_TRAINING_SEAL.json`。

这些结果针对原研究迁移实现。候选发布包 `code/native/src/msa_dti_native/` 下的旧 baseline helper 不能凭名称被替代视为上述完整方法；尤其共享 NAS 搜索/元训练、学习型 MMD 编码器、probe 更新向量及 LEAD 全 NTK 证据必须回到这里列出的原实现。本轮没有运行这些简化 helper 来证明原文改编基线。

`results/margin/DIRECT_MARGIN_RAW_720.csv` 从原预测分别列 orig/top/pick 的未经归一化 MSE、选择和 SHA，再除以正确原分母核对旧风险；没有逆推原始 MSE。720 条 guard 规则逐条符合 `(orig != top) and margin <= 0` 时拒绝共识。相对“接受全部共识”的结果为：

| 数据范围 | 部署 | 拒绝 | 归一化风险改善 | 历史 95% CI |
|---|---:|---:|---:|---|
| Bitbrains E | 360 | 37 | 0.0966469734% | [-0.0818206949%, 0.6739424973%] |
| Azure | 360 | 61 | 2.0076461232% | [0.5136411058%, 10.7744890671%] |
| E/Azure 联合开发 | 720 | 98 | 1.0658707520% ≈ 1.07% | [0.3470855342%, 3.3535599047%] |

先各中心平均、再各 cohort 等权；配对 bootstrap 10,000 次、种子 4319，分母固定。若改比较原始 MSE 的均值，比值不同，不能仍标为 1.07%。E 的点估计很小且 CI 包含 0，不能写成已证明独立稳定改善。V5 的 5.5 正文仅列 E，1.07% 在 supplementary.tex 中，保持原文件未改。

已有的 `previous_checks/B_TASK_RESULTS.csv` 与 `previous_checks/C_TIMING_RAW.csv` 原样保留；仅在 strict diagnostic 中重算已有汇总，没有重新跑匹配学习率实验或计时实验。

## 6. P1：工程验收、失败与修复

独立候选位于 `candidate/msa_dti_v1.1_closeout/`，没有覆盖官方 v1.1 或发布 GitHub。

修复真实前缀访问问题：Azure `_azure_split(prefix=True)` 原来在返回前缀前还会读取 tail；现在只读取/校验 prefix，评分时才读 tail。`run_targets.py` 默认在输出创建之前要求物理 split manifest 与文件存在；明确传入 `--allow-azure-logical-fallback` 才保留缺 manifest 时的旧逻辑切片兼容路径。它仍不是 OS 权限隔离。

| 验收 | 最终状态 | 证据 |
|---|---|---|
| strict CPU 三层 | PASS：21 frozen artifacts、720/720 RGMS、3/3 SPA | `results/regression/strict_cpu.log` |
| reproduce strict + diagnostic + publication mapping | PASS，隔离补装 PyMuPDF 后重试 | `results/regression_finish/reproduce_strict_attempt2.log` |
| 选择边界 | PASS，9 项 | `results/regression/selection_9.log` |
| 原访问测试 | PASS，12 项 | `results/regression/access_12.log` |
| 新 Azure 访问测试 | PASS，4 项；总测试数 25 | `results/regression/azure_access_4.log` |
| 原源权重 | PASS，38/38 | `results/regression/weights_38.log` |
| Azure 物理拆分 | PASS，120/120 | `results/regression/azure_120.log` |
| 全新 ZIP 解压及非 ASCII+空格路径 | PASS，解压字节一致；strict CPU 通过 | `results/regression_finish/RESULT.json` 中分项记录 |
| 包外输出 | PASS，Azure 1 任务 CPU 真实选型/适配/评分 | `results/fresh_attempt2.exit.json`、`results/fresh_external_output/` |

新增测试准确名称为 `test_prefix_never_reads_tail`、`test_missing_manifest_strict_entry_rejects_before_output`、`test_compatibility_missing_manifest_keeps_logical_slice`、`test_future_tail_tamper_is_rejected_at_scoring`。frozen/retrained 原有隔离继续有效：此 frozen cache 入口明确拒绝 retrained，不能把新训练权重套进旧响应缓存。

失败不删除：首次 reproduce 缺 fitz；第一次 UFCG 哈希脚本缺原 runtime 初始化；首次筛选通用入口读到 A22，另一次审计脚本路径写错；首次非 ASCII 运行漏传必需 `--weights-dir`；首次基线恢复未处理原 `/home/...` 状态路径别名；UFCG 新前向第一次用了发布表 `StandardFT` 名称而历史表叫 `U50`。可恢复的失败日志和后来成功日志分别保存。最早一次原筛选入口失败的同名日志被后续路径错误尝试覆盖；已用未修改的原入口重复核查，将相同拒绝原因保存为 `results/screening_original_entry_recheck.log`，并明确标记这是本轮重复失败记录，不冒充第一份日志。`results/regression_finish/RESULT.json` 的历史总状态仍为 FAIL，因为它包含漏参数那次；最终包外输出以 `fresh_attempt2.exit.json` 为准，没有改写该失败记录。适配器/脚本修正没有修改科学数值或提高判据。

publication mapping 通过针对候选原有 V3 PDF/资产夹具，不能据此宣称 V5 重新排版/编译已验收；V5 LaTeX 编译本轮 NOT RUN。Pandas 的弃用提示保留，不影响已执行断言。

## 7. 环境和实际命令

原 VM：Python 3.12.3，NumPy 2.2.6，pandas 3.0.3，PyTorch 2.5.1+cu121，SciPy 1.18.1，matplotlib 3.10.9，fonttools 4.63.0，Pillow 11.1.0，psutil 5.9.8。PyMuPDF 1.26.7 安装在本轮 `dependencies/`，未改系统包。原基线导入其已有 R04 sklearn 依赖目录；本轮没有重新安装/重新训练基线。详见 `results/VERIFIED_ENVIRONMENT.json` 与候选 `code/requirements-verified-v5.txt`。

所有新输出根目录为 `/home/test_qhyd_1/msa_dti_v5_closeout_20261201`；原树 `/dev/shm/msa_dti_paper1_r18_20261116` 及历史 `/home/test_qhyd_1/msa_dti_paper1` 只读。命令从新根目录执行，原 audit 包装器重定向其新报告路径。下列都是本轮实际执行入口，重放仍需要恢复索引给出的原依赖布局，不是承诺仅凭 ZIP 即可从 raw source 重训：

```sh
python3 -B src/audit_p0.py
python3 -B src/audit_ufcg.py
python3 -B src/audit_ufcg_predictions.py
python3 -B src/audit_p1.py r14_audit
python3 -B src/audit_p1.py r14_regenerate
python3 -B src/audit_p1.py r28_audit
python3 -B src/audit_p1.py r28_features
python3 -B src/audit_p1.py r28_regenerate
python3 -B src/audit_p1.py r34_grid
python3 -B src/audit_p1.py r34_targets
python3 -B src/audit_p1.py screening
python3 -B src/audit_baselines.py
python3 -B src/audit_margin.py
python3 -B src/run_regressions.py
python3 -m pip install --target dependencies PyMuPDF==1.26.7
python3 -B src/finish_regressions.py
```

最后一个脚本保留第一次漏 weights 参数的失败复现；成功命令已在 `results/fresh_attempt2.exit.json` 完整记录。可在全新候选目录直接执行：

```sh
PYTHONPATH=/home/test_qhyd_1/msa_dti_v5_closeout_20261201/dependencies CUDA_VISIBLE_DEVICES='' \
  python3 -B code/reproduce.py verify --strict-verification --verification-device cpu
python3 -B code/run_targets.py --dataset azure --tasks 1 --budgets tight --device cpu \
  --weights-dir code/data/checkpoints --output-dir /path/outside-package/azure
```

包路径/字节检查是可移植的标准库操作：`python src/verify_return.py /path/to/MSA_DTI_V5_REPRODUCTION_FINAL_RETURN.zip`。它逐成员读 SHA，检查唯一、安全路径和非 ASCII ZIP UTF-8 标志，不通过 shell 解码文件名。本轮在本地执行该封包检查；没有在本机跑数值实验。

## 8. 冻结证明、影响范围与未执行项

V4 的 465 个受保护文件（数据、协议、源权重、旧论文、图件、diagnostic 数据/代码）逐字节不变。完整对照见 `evidence_indexes/FINAL_V4_BYTE_COMPARISON.csv`，汇总见 `FROZEN_BYTE_PROOF.json`。候选独立清单为 `SHA256SUMS.v5_candidate`，根 `SHA256SUMS` 覆盖整个返回包；原 release 清单保留原义。

| 对象 | 影响判断 |
|---|---|
| 原始 MSE/MAE/Worst10 | 无修订；本轮重算与原证据一致 |
| normscale、风险、相对百分比、效应 CI | 未发现分母错误；无全表/图9/图10重算修订需求 |
| 公式、候选库、阈值、冻结权重 | 未修改 |
| 固定方法证据 | 新增了原封存、完整缓存重放和限定代表再生成；不等于统计独立新验证 |
| 论文表达 | 1.07% 只适用联合开发补充；E 单独结果已明确；V5 源码未改 |
| 工程执行 | Azure 前缀读 tail 问题和默认回退行为已修复；非 OS 隔离边界保留 |

NOT RUN：全部源模型/元学习/编码器/probe 重新训练，全部在线基线重新选型，全部 R14/R28 缓存重新生成，844 组嵌套模型重新拟合与重新求解，V5 LaTeX 编译，正式 GitHub 发布。它们不被缓存存在或重放 PASS 替代。原始大归档仍需按索引获取；连接凭据和不参与数值复现的传输助手不作为交付内容。

封包记录：第一次压缩因 D 盘空间不足失败。只清理了本轮已解压、已有原字节副本的传输临时包和不完整 ZIP；原 E 盘归档、全部状态载体、工作目录恢复副本和 final_return 保留。清理清单见 `evidence_indexes/TEMPORARY_ARCHIVE_CLEANUP.json`。最终交付以重新压缩后全部成员 SHA/UTF-8 路径校验 PASS 为准。
