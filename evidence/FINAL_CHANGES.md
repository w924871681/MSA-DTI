# MSA-DTI V5 final changes

2026-12-01，独立发布候选；未发布 GitHub，未覆盖原工程、旧归档或官方 v1.1。当前论文输入为作者确认的 V5 LaTeX ZIP，141 文件原样保留；候选旧 V3 文稿是历史验证夹具。

## 候选工程修改

| 文件 | 改动与原因 |
|---|---|
| `code/inputs.py` | Azure 前缀请求只读/校验 prefix，tail 延迟至评分；增加 strict split manifest/路径/文件预检 |
| `code/run_targets.py` | Azure 默认在创建输出前拒绝缺 manifest/物理载体；新增显式 `--allow-azure-logical-fallback`；记录是否要求物理拆分 |
| `code/tests/test_access_isolation.py` | 原模拟终止案例显式启用兼容路径，避免无真实 split 的测试夹具被新默认预检截断；仍为原 12 项 |
| `README.md` | 明确 V5 独立候选、原 V3 夹具、默认严格行为与兼容边界；增加新测试命令 |

## 新增文件和证据

- `code/tests/test_v5_azure_access.py`：4 项真实文件读取回归；总测试数 9+12+4=25。
- `code/requirements-verified-v5.txt`：本轮实际使用版本，独立于历史依赖说明。
- `SHA256SUMS.v5_candidate`：独立候选全文件 SHA，原 release 清单不改义。
- `manuscript_V5_CONFIRMED/`：作者指定的完整 V5 输入。
- `NTKQ_DEPLOYMENT_AUDIT_720.csv`、`NTKQ_DENOMINATOR_AUDIT.csv`：原始 MSE 来源与 36 组分母核查；根 CSV 的证据路径加了返回包内前缀，数值未改。
- `recovered/R119/`、`UFCG_ORIGINAL_SEAL_AUDIT.json`：72 原任务清单/状态载体，48 UFCG 与 24 Rnd6 分开。
- `results/ufcg_prediction_replay/`：从原封存 U50 权重生成的新前向验证，明确不是历史预测。
- `recovered/R14`、`R28`、`R34`、`recovered/dependencies/`、`evidence_indexes/*_ARCHIVE_INDEX.csv`：原源码、最小缓存和全归档索引。完整大缓存仍在本轮工作目录与只读原归档。
- `recovered/screening/`：3,728 行筛选原面板及源权重；原汇总入口失败与显式 A55 审计适配器均保留。
- `results/baselines/`、`recovered/RA_original_training/`、`BASELINE_COVERAGE_MATRIX.csv`：五原文改编基线的源码、配置、封存选择/权重与全部原预测；3,600 行重放和 10 次代表前向。
- `results/margin/`：720 部署的 orig/top/pick 原始 MSE、原选择及历史 1.07% 配对 bootstrap；单列 E、Azure、联合。
- `previous_checks/`：既有 B_TASK_RESULTS 和 C_TIMING_RAW，未重跑实验。
- `src/audit_*.py`、`src/run_regressions.py`、`src/finish_regressions.py`、`src/verify_return.py`：本轮实际核查入口和可移植 ZIP 字节/路径核验器。
- `results/`：原始成功/失败日志，未把失败输出改写成 PASS；`FINAL_STATUS.json` 给出最终证据映射。

## 验证结果

P0：E/Azure 720 原部署、24 组分母通过；UFCG 12 组分母、72 清单、297 模型实例哈希通过。新增 UFCG 前向 144 部署/86 唯一预测通过。

方法：R14 400 缓存及 6 Jacobian 实例通过；R28 7,600 个 17 维画像及 6 个有限响应实例通过；R34 844 输入包来源、四个完整搜索网格的 4,128 解、320 任务的 127,680 个最终候选分数通过。A55 适配审计与历史 JSON 完全一致；原通用 A22 配置入口的失败不隐藏。

工程：strict CPU 720 RGMS + 3 SPA，25 项测试，38 权重，120 Azure split，通过。补装隔离 PyMuPDF 后 reproduce strict 通过。全新非 ASCII+空格路径解压字节一致，strict CPU 通过；补齐必需 weights 参数后的包外输出真实 Azure 1 任务通过。旧文稿 publication mapping 通过不代表 V5 重新编译通过。

## 冻结文件和限制

465 个受保护原文件逐字节不变。`evidence_indexes/FINAL_V4_BYTE_COMPARISON.csv` 列出 V4 每个文件与候选 SHA；`FROZEN_BYTE_PROOF.json` 给出计数。V5 输入未改。所有新结果写入本轮目录；源权重、数据、公式、阈值、图件、旧日志未修数。

没有重训整个方法，没有重新计时，没有重新运行匹配学习率实验，没有提交/发布。完整 raw-data-to-paper 从零再生成仍为 NOT RUN。具体限制、原 VM 路径和每项实际命令见 `FINAL_EVIDENCE_REPORT_ZH.md`。
