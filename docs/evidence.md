# 证据与复算范围

[技术报告](../evidence/report.pdf) · [通信预算滑块](../evidence/experiment.html) · [测试记录](../evidence/tests.txt) · [逐文件摘要](../evidence/computed.json)

## 迁移与输入

原工程基线为 5003cc8。迁移时仅移动确认未跟踪的研究源码、测试、研究输出，保留原许可证。4,381 个文件在初次迁移后按原路径逐一校验。provenance/relocation.json 记录迁移时的摘要，不用于声称重构后字节仍相同。provenance/sources-before.zip 封存当时 182 个未跟踪源码文件。该快照、旧实验输出、原始数据、未完成的空间探索只在本机保存。活动核心依赖均沿项目目录解析。

`inputs/validity/plans.json`、`inputs/predictability/plans.json`、`inputs/predictability/continuous.csv` 按 07 和 09 上轮清单核对后冻结。重算入口再次校验。原始曲线从 [Tegene 等 v1](https://data.mendeley.com/datasets/gspyzvvrhm/1) 的 Rural.rar 与 Urban.rar 读取，校验码见 gridlimits/feeders.py。项目归档包含衍生实验记录，无原始户级曲线或访问凭据。

## 高保真压力检验

- [01](../evidence/stage01.csv) 中 full_W、voltage_W、fixed_W 分别针对全状态、三相带误差电压、固定动作。0.05 与 0.01 是单根相线总电阻 Ω。
- [05](../evidence/stage05.csv) 的 steps 每对为初次生效的瓦数与所需表数。同一表数可能因位置改变出现多次，null 或 inf 表示候选电压表全装仍有冲突。first_impossible_W 是全信息下的第一个物理失败瓦点。只对两个代表台区重算，未把两者当作总体统计。
- [09](../evidence/stage09.csv) 对先前筛中的 296 对重新计算。common 表示两个成员有共同可行相。mixed 仅断言指定一对的中心输入会让旧规则分化。both_safe、both_fail 只代表这两个成员结局相同，不排除其他扰动会翻转。
- [独立潮流端点](../evidence/dss.csv) 的 05 为物理首失效点前一瓦及当瓦的两相。10 按馈线、位置、源电压、是否换相及是否全额抽取正功率端点。error_A 包含中性线与变压器电流。判断沿途安全依赖包络，抽样端点不能代替证明。

## 第 10 章

[比较表](../evidence/comparison.csv) 每行一个方法。static 的 100% 是下发量，具有未证指令，不是安全容量。abstain 拒绝未证全额的消息。curtail 只在原相下调。update 允许切换 A、B。low、high、both 表示重整定加低阈值、高阈值、双阈值消息。原规则的输出相别按已知处理，根节点 A 相幅值的一台表可提供两个比较。若与原表同地点，可能复用。没有按安装设备的台数或金额计费。

- n 是离散场景中心数。unproved 统计至少有一个相容消息超出证书的中心。exact_bad 仅对静态策略运行中心爬坡重放，其他策略依证书判零，未声称对所有消息逐一实测。base_bad 和 background 分别是原有背景中心越限数和背景没有获得证书的中心数。
- refused、changes、trigger 以存在一条相容消息触发相应动作为准，不是实际频次。full 以所有相容消息都可全额为准。只在消息对应的原相共同可行档低于满档时重整定。served_mW 用相容消息的最坏可交付指令累加，每个 10% 档的功率舍入到毫瓦用于目标函数，物理验证用未舍入的功率。
- [前沿](../evidence/frontier.csv) 包含双结局与漂移两个独立预算问题。安全维度固定为不允许任何无证书的新增正功率，容量与实时比特为两个优化目标。metered 是部署该组策略时需要额外读数的中心比例。每组事先指定一种方案，允许各组格式不同，不允许根据未来成员选择格式。平均每次 0.5 比特指部分组无需通信。安全约束、成本和目标不覆盖设备失灵、通信丢失、物理开关动作、长期积累或任意连续控制。
- [跨窗核验](../evidence/transfer.csv) 只用第 07 章整定期模板生成解码器，后期逐窗口检查还在不在证书范围。expired 是至少一种可能消息超过后期可证上限，不代表真实违约。主表则使用后期模板构建组内候选集，二者分别报告。

## 输出与复算

在项目根目录运行 `.\.venv\Scripts\python.exe -B reproduce.py`。输出分为 outputs/fidelity 和 outputs/stage10。原始菜单 menus.json 给出每个状态的可证档位、旧相可能集合与附加表读数区间，decoders.json 各行依次记录原相、阈值区间、新相和指令档。A、B 用 0、1。allocations.json 的 ids 按对应的 mixed_order.json 或 drift_order.json 排列，0 到 3 依次表示 update、low、high、both。可重建每个前沿点的全部动作。audit.py 独立枚举消息、复核档位最优性、用字典动态规划核对前沿和回溯。查看交互页面无需启动服务。图表使用离线脚本测试，未做逐浏览器兼容验收。

[结果摘要](../evidence/audit.json) 对应同一轮配置的 392 组、49,432 次消息核对和 437 个非支配预算点。16 个计算文件均通过重复运行摘要校验。计算摘要包含 CSV、JSON 和 HTML，不含计时、渲染图与手写报告。Typst 报告从 evidence 目录运行 `typst compile report.typ report.pdf` 排版。

## 阶段 10b：跨窗盲测归因与零泄漏在线回退

在不改动原第 10 章 16 个冻结文件与哈希的前提下，新增 `evals/safe_control/online.py`（协议见 [online_protocol.md](../evals/safe_control/online_protocol.md)）并在 `outputs/online/` 与 `evidence/` 输出：

- [online_diagnosis.csv](../evidence/online_diagnosis.csv)：142 个冻结双比特失配与 38 个冻结零比特失配的逐中心归因（标称越限 vs 仅证书收缩、早晚负荷比、越界档位数）。
- [online_summary.csv](../evidence/online_summary.csv)：14 组零魔数盲测策略在双侧最坏表计噪声（±0.001 pu、±1 A）下的最坏/最好可交付容量、证书失配数、标称物理越限数及 OOD 必然/可能触发次数。
- [online_dss.csv](../evidence/online_dss.csv) 与 [online_audit.json](../evidence/online_audit.json)：64 个独立 4×4 Carson OpenDSS 对照点复核记录（最大电压差 `9.06e-11 pu`、最大电流差 `1.12e-7 A`）。
- [online_frontier.png](../evidence/online_frontier.png)：失配机理拆解与盲测安全-容量前沿对照图。

独立复算与测试：`.\.venv\Scripts\python.exe -B -m evals.safe_control.online` 与 `.\.venv\Scripts\python.exe -B -m pytest -q tests/test_online_transfer.py`。
