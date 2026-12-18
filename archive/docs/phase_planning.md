# 部分量测下的单相充电接入研究

这是 VoltPilot 0.5.0 上的本地研究原型。它通过 Python 调用，沿用内置 OpenDSS 馈线和默认规则。现有 MCP 工具、服务、前端和持久化记录均保持原样。

## 运行一个例子

在仓库根目录用项目 Python 运行下列代码。请求里的功率是每一步的目标值，包含希望检查的中间水平。

```python
from voltpilot.phase_planning import ObservationBudget
from voltpilot.phase_study import PhaseRequest, run_phase_study

request = PhaseRequest(
    feeder_id="cn_10kv_demo",
    bus="b6",
    existing_kw=150,
    profile_kw=[50, 250, 300],
    load_scale=1.0,
    criterion="nonred",
    budget=ObservationBudget(sensors=("A", "B", "C"), error_pu=0.005),
)
result = run_phase_study(request)
print(result["decision"])
print(result["trajectories"]["A"]["A"]["first_rejected_step"])
```

这里假定已有充电负荷的相别未知，其他参数按输入给定。新增负荷从开始到结束固定在同一相。三个可能初态乘以三个候选相，共九条分支。每条分支先恢复相同初态，随后保留调压器状态依次求解各个功率点，并回读两笔负荷的端口有功。倍率作用于背景负荷，对 EV 额定输入作相反补偿。

在 b6 例子中，已有和新增都在 A 相时，第 2 步最低电压为 0.92670 p.u.，第 3 步恢复至 0.93140 p.u.。若把计划改为 100、200、300 kW，仿真中的三个隐藏状态都可选择 A。实际设备若包含斜坡，应将途经的功率点传入。接口不会自行补全轨迹。

## 返回结果

| decision.status | 含义 |
|---|---|
| direct | 根据首端量化读数就能在每个分组找到共同动作 |
| measure_one_bit | 需要在指定首端分组补充一次本地阈值比较 |
| more_bits | 至少需要二比特理想信息才能区分三个互不兼容的状态 |
| sensor_limit | 一比特在理论上够用，给定传感器及误差无法实现 |
| change_request | 至少一个可能初态在整条轨迹中没有可用的固定相 |
| baseline_excluded | 至少一个接入前初态已不满足指定判据 |
| incomplete | 求解、输入功率回读或证据不完整，不能作出可执行判断 |

- 只有前两种状态返回非空的 rules。无法匹配的读数没有结论。initial 保存初始量测，trajectories 按已有相别和候选相别组织各步的电压、负载、档位和红区违规项，步骤编号从 1 开始。接入前排除时不会模拟新增负荷。
- 默认以 5 kW、5 kvar、0.001 p.u. 对首端有功、无功和平均电压依次做 round(值 / 步长)，所得三个整数构成 head_bin。只在 measurement.head_bin 对应的组读本地电压。读数小于阈值时 bit 为 0，大于等于时为 1。其他组使用 bit 为空的行。actions 列出在该行全部可能状态下都符合项目判据的相。
- nonred 允许黄区预警。green 要求全绿。每个计划独立计算阈值。通信量仅计本地传感器回传，默认三个本地比较通道可选，绝对误差不超过 0.005 p.u.。将 sensors 改为 ("A",) 可只允许 A 相，空元组表示不允许补测。首端只有量化误差，未引入额外噪声。ideal_bits 给出当前三个隐藏状态下允许任意理想编码的下界。
- 若某状态的可能读数横跨阈值，两行都必须覆盖该状态，但两行允许采用不同的动作。程序逐个枚举两行的选相组合，在可行的阈值区间内取中点，优先保留最大误差余量。具体例子中，阈值为 0.9812881 p.u.，低侧可以选 C，高侧可以选 A。既有相为 B 时，两种读数都可能出现，两个动作都通过。
- 已有完备反事实表时可直接使用 [plan_observation](../voltpilot/phase_planning.py)。PhaseState.allowed 表示全程可用的相，明确失败的相可以排除，缺失、未核验的相必须填入 unknown。任何未知项均中止选相。

## 复核

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q tests/test_phase_planning.py
.\.venv\Scripts\python.exe -B -m evals.evaluate_phase_planning
```

[测试](../tests/test_phase_planning.py)包含三个状态下所有 512 种动作集合组合，对三种误差界做穷举核对。[追加评测](../evals/evaluate_phase_planning.py)在四条馈线的 16 个推荐母线上采用倍率 0.52、0.90 和已有 165 kW，测试两条此前未用于静态面板的四步曲线。该程序向标准输出打印 JSON，不依赖模型密钥。

## 边界

本地程序只使用内置馈线、各自默认规则和中压侧单相等效模型，使用 OpenDSS 专用线程和内存快照。采样点之间无连续行为保证，也未建模真实调压延时、充电终端接线和设备响应。有限假设的通过结果仅用于方案研究。调用不控制任何真实设备，不签发工程许可。
