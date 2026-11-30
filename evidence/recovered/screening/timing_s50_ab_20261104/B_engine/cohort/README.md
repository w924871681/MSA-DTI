# B 组真实数据与任务

沿用已经冻结的 20 台 Bitbrains fastStorage 校准 VM，整体重新指定为本轮 B 组，没有按模型输赢选择或移除任务。这些历史开发用途和统计结果已有暴露。与旧源训练 20 台、现 A 组 20 台和旧评估 30 台的身份交集均为空。后续新的 C、D、E 组应排除这些 B 组 VM。名单、原始数据版本、原始成员指纹和排除名单在 `roles.json`。

每台 VM 包含 H=1/4、K=10/20 的四种配置。沿用原 Bitbrains 实验对数据的时间解析和既有每VM筛库预算映射规则。预算按完整 VM ID 字符串的 SHA-256 整数对 3 取余，对应紧、中、宽。这里是本次按同一规则给每台 B 组 VM 指定的实验上限，不是硬件实测。共 7 台紧、6 台中、7 台宽。

每个 `prefixes/<slug>.bin` 为支持适配和验证排序可读的物理前缀，行号 0 到 T。每个 `check/<slug>.bin` 为同一前缀及其后连续记录，用来依次从 T 到 T+B−1 做 B 个滚动起点预测。这里 B 是历史代码命名的预测起点个数；首个起点的未来真实标签从 T+1 开始，检查标签和验证标签没有交叉。检查保留输入上下文，因此两种文件的**输入历史**重叠。H/K 为 1/10、1/20、4/10、4/20 时，四种任务的有效验证窗口各为 1351、1346、1346、1342，检查窗口各为 627、625、624、621。每行二进制小端 int64 时间戳和十个 float64 原始指标，88 字节。本包准备器只核对分组、标签有效性、几何和指纹，不读取任何模型分数。

`cases.json` 提供每个任务的预算、种子、VM 切片起始、窗口边界、原始数据成员和两份二进制指纹。`source_normalization.json` 来自与 B 无重叠的原 20 台源 VM，未用 B 组重新拟合。

从既有科学复现树和 A 组工作目录恢复到新目录的命令如下。只需 Python 和 NumPy，也可再次指向同一输出目录执行相同内容校验。

```text
python -I -B prepare_cohort.py --experiment-root "<历史MSA-DTI复现树>" --a-dir "<A组_真实数据预选参照>" --output "<新的cohort目录>"
```

历史复现树须包含 `data/raw/fastStorage.zip`、`data/prefix/`、`data/future/calibration/`、`data/bitbrains/data/source_normalization.json`、`expected/target_binary_hashes.json`、`paper/data/data_roles.json` 及 `protocol/target_tasks.json`。A 组使用其 `inputs/role_manifest.json`。准备器从 ZIP 内每台 VM 的原 CSV 重新构建所有前缀和检查观测，与上述历史二进制和指纹逐项比对。引擎实际执行使用这里已准备的数据，不需要重新取得全量轨迹。[Grid Workloads Archive 官方数据页面](https://atlarge-research.com/gwa-t-12/)
