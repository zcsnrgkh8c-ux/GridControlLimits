# 约束分解与物理裕度对照

这是离线评测包。代码使用原项目 NumPy、Pydantic、dss-python 和 PyYAML，绘图需要 Matplotlib。没有修改模型服务、MCP、Streamlit 或仿真内核。每种消息包含有限的已有相别假设。结果只覆盖这些假设及采样点。

## 复核已保存的实验

从项目根目录运行。使用归档时先解压到独立目录，将下列 $py 指向原项目虚拟环境。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -B -m pytest -q -p no:cacheprovider tests/test_constraint_regions.py
& $py -B -m evals.constraint_regions.audit
& $py -B -m evals.constraint_regions.verify_leaveout
& $py -B -m evals.constraint_regions.historical
```

第一条核验多头结构、阈值、梯度、特征隔离和计数。第二条重载权重，检查输入和结果指纹、校准集召回、物理裕度符号及动作标签。第三条重算额外的四折留出结果。最后一条从上一阶段的冻结权重核对原始阈值、原校准阈值与本轮校准阈值。

## 从头生成本轮数据

在没有本轮输出的单独副本里，保留原项目的内置馈线、两轮旧面板、旧权重以及 evals 目录。先生成训练和校准面板，拟合结束后才允许生成独立测试面板。所有命令都在本地运行。

```powershell
& $py -B -m evals.constraint_regions.simulate dev cal
& $py -B -m evals.constraint_regions.train
& $py -B -m evals.constraint_regions.simulate test
& $py -B -m evals.constraint_regions.evaluate
& $py -B -m evals.constraint_regions.leaveout
& $py -B -m evals.constraint_regions.audit
& $py -B -m evals.constraint_regions.verify_leaveout
& $py -B -m evals.constraint_regions.figure
```

[试验约定](protocol.md)在拟合前固定参数与评价规则。[网络](network.py)用四组独立编码和读出参数共用一个预测主干。[训练](train.py)只使用原始四馈线和新增开发馈线的动作标签更新参数，四条校准线路中三条有合格样本。额外的[四折检验](leaveout.py)沿用同一设置，外层每次剔除一条内置馈线，再使用其他三条和新增训练组重训，不读测试集选择方法。

## 重算一组动作标签

以下代码取出预先求解的第一组静态输入。预测函数只接收接入前构造的 inp，验证标签仅供最后对照。

```python
import numpy as np
from evals.constraint_regions.dataset import load, OUT, read
from evals.constraint_regions.train import forward_panel
from evals.constraint_regions.network import UNITS

data, _ = load("test")
example = data[0]
scores = forward_panel("heads", [example]).mean(0)
cut = read(OUT / "calibration.json")["heads"]["cutoff"]
allowed = scores.min(axis=-1) >= cut
margins = forward_panel("direct", [example]).mean(0) * UNITS
print(example.inp.ident, example.inp.cells)
print("第一个消息，新增 150 kW 的预测相集合", allowed[0, 29])
print("三种候选动作的四个预测裕度", margins[0, 29])
print("OpenDSS 对照", example.allowed[0, 29])
```

指标原始计数与逐馈线结果在 outputs/research-20261217-constraints 下。test_predictions.npz 记录五个种子的输出，按种子、消息、功率、候选相和约束排列。test_index.json 的 start、stop 是消息轴的左闭右开区间。四列依次为欠压、过压、线路热限、三相不平衡。回归输出乘以 UNITS 后，前两项为 p.u.，后两项为百分点。分类输出是排序分数，不能解释成概率。测试集排序诊断不会提供可部署的阈值。
