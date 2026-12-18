# 用动作条件表征预测配网可行相集合

本目录仅用于本地研究。已有 VoltPilot 服务、MCP 和前端都不导入研究代码。依赖项目中的 NumPy、OpenDSS 和 Pydantic，出图需要 Matplotlib。不调用外部模型。

## 最短复核路径

在 VoltPilot 根目录、配有原始数据和训练产物时执行。核验程序会从头读取原始潮流标签，并以保存的模型参数重算网络得分。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -B -m pytest -q tests/test_phase_jepa.py
& $py -B -m evals.phase_jepa.audit
```

[试验约定](protocol.md) · [训练代码](train.py) · [模型与梯度](model.py) · [评分](evaluate.py) · [结果复核](audit.py) · [追加阈值校准](calibrate.py)

## 推断一个留出算例

示例只向模型传入已有负荷的三种先验仿真和新增功率，没有使用接入后的标签。对应的 IEEE 34 权重只从其余三条内置馈线拟合。得分用于排序，不能当作安全概率或并网许可。

```python
import numpy as np
from evals.phase_jepa.data import blocks, inputs, key, PHASES
from evals.phase_jepa.evaluate import restore, scores
from evals.phase_jepa.train import MODELS

case = next(b for b in blocks() if key(b) == ("ieee34", "848", 0.45, 75))
before = [case["states"][s]["before"] for s in PHASES]
packet = inputs(key(case), before, case["profile"], powers=(295,))
weights = {p.stem: restore(p) for p in (MODELS / "ieee34").glob("*.npz")}
out = scores(weights, packet)
for i, group in enumerate(packet.cells):
    logits = out["jepa"][i, 0]
    print("可能的已有相", [PHASES[h] for h in group])
    print("首选", PHASES[np.argmax(logits)])
    print("原始候选集", [p for p, value in zip(PHASES, logits) if value >= 0])
```

## 从头训练

使用干净的输出目录。为保护证据，训练和合成馈线生成器不会覆盖已有的 checkpoints 或 blind 子目录。复跑时可在单独的项目副本中保留第一阶段输入，并让第二阶段从新的输出目录开始。归档路径相对仓库根目录展开。代码需要基线项目、内置馈线和标准文件。

第一阶段输入位于 `outputs/research-20261216/phase1`，包含 raw 目录、design.md、generate_panel.py、transfer.csv、replays.json。第二阶段输出位于 `outputs/research-20261217`。归档提供所需的第一阶段数据，不必再次运行旧仿真。训练时不会访问新馈线的样本。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
foreach ($stage in 'blind','train','evaluate','calibrate','audit','figure') {
    & $py -B -m "evals.phase_jepa.$stage"
    if ($LASTEXITCODE -ne 0) { throw "Failed $stage" }
}
```

- blind 固定生成两条合成馈线、32 个工况组。staging 目录 circuits 里的工作副本不属于评分输入。
- train 在四个留出折与一个全量训练折上，分别训练五个固定种子的联合嵌入网络和监督对照，另存岭回归。checkpoints/manifest.json 记录代码、输入面板、模型权重和训练记录的 SHA-256。
- evaluate 先核验输入指纹与折划分，再生成每个消息的分数、三相可行标签和集合指标。original.npz、unseen.npz 与 paths.npz 的数组维度依次为消息、功率或轨迹、候选相。配套的 *_index.json 用左闭右开区间定位各组。
- calibrate 是看到主结果后追加的探索性分析。每次在外层训练集内部再留出一条馈线，选择使各训练馈线等权、正负类平衡准确率最高的阈值。不会替换原始模型和原始得分。
- audit 重算所有原始网络输出，逐状态核验集合与首选动作，并输出 per_block.csv 和 audit.json。figure 根据 results.json 生成汇总图。

复核时应同时看首选通过率、可行动作集合完整性和误纳比例。所有判断都限定在指定仿真、误差设定和已枚举状态内。
