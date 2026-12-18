# 跨拓扑动作条件图模型

离线研究，使用 VoltPilot 0.5.0 的 OpenDSS 专用线程和项目 Python，不接入实际电网或 MCP。先看[试验约定](protocol.md)。依赖 NumPy、dss-python、Pydantic、PyYAML，测试用 pytest，出图用 Matplotlib。

## 从已保存的权重复核

仓库或独立解压目录都可运行。下列命令使用项目原有虚拟环境。独立目录中请把 $py 指向该环境的绝对路径。

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& $py -B -m pytest -q -p no:cacheprovider tests/test_graph_regions.py
& $py -B -m evals.graph_regions.audit
& $py -B -m evals.graph_regions.leaveout
```

audit 校验训练锁、原始电网标签以及每个模型的校准阈值，逐张网重算首个合格工况的图输入，并从权重重算分数和错误数。leaveout 在有清单时复用已保存权重，核验哈希并重新生成内置馈线留出表。

[validation.py](validation.py) 只处理新网标签完整性：若同一初态组有任何接入后 UNKNOWN，整组排除并记录数量，不把未知改成可行或不可行。对应的预计算图特征按相同行掩码剔除。它在评估层运行，不修改冻结的生成器、模型、阈值、原始标签或训练锁。

## 特征、图卷积与物理分支

[physics.py](physics.py) 仅使用接入前仿真。对每种已有相别，读取系统导纳矩阵 Y、全网相电压 V、线路首端电流 I 和元件原始导纳矩阵。求解 YZ = E，E 在接入母线的三个候选相放置单位注入。对每个选相动作和功率 S，按负荷注入符号以 −conj(S/V) 估计电流，再用估算的接入点电压修正一次。由 ΔV = ZΔI 和各支路的原始导纳计算支路电流增量。这里沿用求解后的网络等效导纳，近似过程固定了设备状态，未重新执行调压器控制或全网非线性迭代。实际标签始终由独立的完整潮流求解得到。

热限使用每条线路首端相电流幅值与额定电流之比，按线路第二端母线归集取最紧值。不平衡计算三相齐全母线的负序与正序电压幅值之比。按读数兼容的所有已有相别取最差裕度。在这一步预测的是各个物理量的变化，未使用真实接入后状态。

[features.py](features.py) 构建实际母线邻接，线路权重取跨端导纳耦合幅度的有界变换，变压器连接加入图中，行归一化得 P。节点特征 X 包含初始四个裕度、度数、接入标志、相覆盖、近似动作后裕度及变化量。预计算 X、PX 和 P²X，从四个估计最紧的母线和接入点读取。图上训练的是共享滤波器

```text
H = tanh(X W0 + PX W1 + P²X W2 + b)
```

[network.py](network.py) 训练这些权重，将图表示与原模型的状态编码、动作条件和物理预测合并。恒等邻接对照用 P = I，保留相同的物理计算、节点信息和参数量，因此它仍然拥有导纳信息。模型以四项物理裕度分数为起点，加上神经网络的修正。四个单独的 EMA 目标通道只在带 JEPA 的训练中启用。物理分支按 0.01 p.u.、0.01 p.u.、8 个百分点、0.50 个百分点转换为可比较尺度，属于预定建模参数。所有方法按原规则在独立校准集保留至少 95% 的真实可行动作。阈值约束不保证盲测时同样达成。

## 从头重做

在单独的干净副本中保留前期输入和权重，使用新的 outputs/research-20261217-graph 目录。第一行生成前期数据对应的图张量，train 拟合并锁定。simulate 只在锁定后运行。训练和标签数据的输入顺序与原有四头模型逐项核对。

```powershell
& $py -B -m evals.graph_regions.features original dev cal
& $py -B -m evals.graph_regions.train
& $py -B -m evals.graph_regions.simulate
& $py -B -m evals.graph_regions.features fresh test
& $py -B -m evals.graph_regions.evaluate
& $py -B -m evals.graph_regions.audit
& $py -B -m evals.graph_regions.leaveout
```

输出以 fresh 标记新建的 12 条馈线，以 test 标记上一阶段 8 条已看过的合成网。两者不得合并。候选分数的轴顺序为消息、功率、候选相和物理约束，*_index.json 中的 start、stop 是消息轴的左闭右开索引。权重和数据用于候选排序和本地评估，真实工程审批不能直接采用这些结果。
