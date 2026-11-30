# 第一篇 R117 · 双机制交叉耦合（7×5）与正文全基线四指标汇总协议

## 1. 研究目标与范围

本轮作为第一篇冻结主线 **`R44（机制一） + R64（机制二）`** 的收口补证包之一（WP1），回答三个直接决定投稿论证闭环的问题：

1. **机制一在换用 R64 实例化后是否仍然提供独立净收益？** 在既有开发面板（Bitbrains E30 + Azure30，共 720 次部署决策）上，将完全相同的冻结 R64 实例化流程分别接到 7 种选型器（`RA-direct`、`Zero-step-validation`、`MSA-original`、`Full-validation`、`NTK-P`、`PairKNN`、`R44`）选出的架构上，构成完整交叉矩阵。
2. **机制二（R64 单通道保真透传）是否在各种选型器上都稳定优于 `U50`、`lr=0.02` 早停、同读出原骨干与纯 CPU 线性基线 `standalone_cpu`？**
3. **正文第一类整体基线四指标主表**：在统一口径（紧/中/宽三档预算 × Bitbrains E / Azure，MSE / MAE / Worst-10% / CVaR-10%）下，将 `R44 + R64` 与全谱系已有基线（`PT-FT`、`MeDeT-native-MAML`、`T-NAS-style`、`H-Meta-NAS-shared`、`IBFS-style`、`PAVE-formula`、`ITM-style-500`、`LEAD-full-NTK`、`TEMPLATE-paper-ext`、`Reuse-Aware (RA-direct)`、`原 MSA`、`Zero-step-validation`、`Full-validation`、`standalone_cpu`）严格对齐汇总。

## 2. 严格冻结约束与防泄漏规则

- **完全复用冻结算法**：直接只读导入 VM1 上已封存的 `states58`、`states59`、`readout62`、`fit62`、`fit63`、`route64`、`heads64` 代码与原权重，不修改任何超参数、网格或选择规则。
- **两阶段物理隔离**：
  1. `prefix` 阶段只允许读取截止前支持集与验证前缀，完成全部 1,277 个唯一 `(stage, slug, arch)` 实例的 `base02` 适配、R62 响应头、R63 旧菜单、R64 单通道改写（`low1` / `low5`）与前缀选头，生成并封存 `outputs/prefix_seal.json`（含全量参数哈希）；
  2. `future` 阶段校验 `prefix_seal.json` 后，才加载未来窗口输入，在真实的 PyTorch 模型上加载冻结参数执行 `gru-native` 物理前向，计算逐窗口误差与 `MSE / MAE / Worst-10%`。
- **与 R64 原封存结果逐项对齐核验**：R44 的全部 408 个开发实例须与 R64 原封存 `outputs/eval_dev/physical_events.csv.gz` 逐项比对，确认归一化风险误差 `< 1e-6`。
- **数据角色说明**：本轮在已有开发面板（E30 + Azure30）上完成交叉归因与正文基线对齐，不触碰封存的外部 UFCG 27 项目队列与 6 台 Rnd；外部独立前瞻确认由 R119 单独一次性执行。
