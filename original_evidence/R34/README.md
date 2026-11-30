# R34 成对质量差监督与关系联合估计

研究问题：在部署约束和有限目标观测下，利用候选响应辨认适用的历史相对质量偏差，改善适配后的模型选择。

状态：探索；全部VM执行和独立核验完成。完整设计已实现并核验；机制一额外贡献未成立。属于第一篇 MSA-DTI，不占用第二篇 Gecko 轮次。

输入只读复用 R28 响应与 R24 实际 U50 归档，经 R30 凭据核验。C20 训练，D20 辅助，E30/Azure30 已暴露开发评价。独立确认不打开。全部数值预检、训练、核验与统计在 VM；本地仅编辑、传输、文件哈希和报告整理。

protocol.json 规定公式、监督强度网格、完整三层整中心隔离、对照与验收。正监督强度的幅度求解包含选型区间内二次项驻点，不能复用 R33 的幅度解。lambda0 为兼容端点。

本轮无需作图，figures/ 保留空目录。实际命令、环境、来源 SHA-256、验证与结果在完成后补充。原轮次不覆盖，不自动开启 R35。

## 实际执行与交付

VM目录：/dev/shm/msa_dti_paper1_r18_20261116/r34_20261118

```sh
python3 -u -B src/preflight34.py
python3 -u -B src/launch34.py
python3 -u -B src/postprocess34.py
```

主体四组并行耗时 1155.109 秒；软件环境：{"python": "3.12.3 (main, Feb  4 2025, 14:48:35) [GCC 13.3.0]", "platform": "Linux-6.8.0-57-generic-x86_64-with-glibc2.39", "numpy": "2.2.6", "scipy": "1.18.1", "torch": "2.5.1+cu121", "mode": "VM CPU float64 single-thread"}

历史来源和SHA-256：outputs/source_manifest.json；实际适配状态/预测：outputs/prediction_receipts.json。完整结果：本轮结果与贡献归因.md。核验：outputs/audit.json。原始每折状态、全部候选监督结果和选择轨迹在outputs/models、fits、tuning、outer_*、scores_*。无需作图。
