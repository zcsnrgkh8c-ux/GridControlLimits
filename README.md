# GridControlLimits · 电网安全控制的信息极限

**同一个读数可能对应两种未来。当它们要求相反的控制动作时，还能保证接入多少功率？**

以三相四线配电网为对象，研究最少需要多少量测、它能用多久，以及信息不足时如何通过降额、拒签和改相保住可验证的容量。项目独立运行，无需 VoltPilot、API 密钥、前端或模型服务。

[论文初稿 (IEEE PDF)](paper/main.pdf) · [答辩防御手册](paper/author_defense_guide.md) · [投稿核查清单](paper/submission_checklist.md) · [最终章与物理复核](evidence/report.pdf) · [离线预算实验](evidence/experiment.html) · [复算入口](reproduce.py) · [适用范围](docs/physics.md)

## 三条研究主线

| 主线 | 关键问题 | 实验 |
|---|---|---|
| 选择安全动作 | 哪些状态必须区分？共享一个安全动作的状态可以合并。 | [01 两母线](evals/min_information/protocol.md) · [02 三母线](evals/fork_information/protocol.md) · [03 径向网](evals/radial_information/protocol.md) · [04 独立热限区域](evals/cut_information/protocol.md) |
| 信息的价值和寿命 | 距离安全边界越近，少测一个点会损失多少容量？原有规则什么时候失效？ | [05 量测阶梯](evals/margin_information/protocol.md) · [06 连续不确定性](evals/robust_information/protocol.md) · [07 漂移与有效期](evals/validity_information/protocol.md) |
| 从预警到控制 | 历史能替代多少量测？同一过去允许相反结局时怎样控制？ | [08 时空替代](evals/spacetime_information/protocol.md) · [09 可预测性极限](evals/predictability/protocol.md) · [10 安全控制](evals/safe_control/protocol.md) |

## 最终章的答案

在 28 个公开台区、392 组条件试验中，先用交流潮流包络逐档证明同一条消息下哪些功率和相别可用。原相全功率已获证时沿用原指令，否则选取可共同保证的最高档。每次可追加根节点 A 相电压的 0、1 或 2 个阈值位。

![通信预算和可保证功率](evidence/frontier.png)

| 可保证的请求功率比例 | 09 双结局样本 | 07 漂移窗 |
|---|---:|---:|
| 原相降额 | 86.00% | 89.69% |
| 允许改相，无新增上行信息 | 87.46% | 90.02% |
| 按组分配，平均 0.5 比特 | 92.69% | 94.15% |
| 当前策略菜单的上限 | 94.48% | 94.51% |

分母为所有中心的请求功率之和。控制器知道所属组的候选集合，组内真实负荷、源电压档和误差未知。这是事后情景集上的条件保证。早期规则直接跨窗迁移时，双比特方案有 142 个中心超出证书范围。漂移试验有 2 个任务中心在接入前已经越限。研究未接入现场，不得据此直接签发设备指令。

## 跨窗盲测闭环（阶段 10b · 142 个失配中心归因与零泄漏在线回退）

对早期冻结双比特规则在后期 6,336 个漂移中心上产生的 **142 个失配** 做严格解剖后发现：**128 个（90.1%）为真实标称物理越限**（城市下午高峰占 100 个，97.2% 仅超 1 档），且细粒度 2-bit 规则失配是 0-bit（38 个）的 **3.7 倍**（细分区间把 1.00 pu 轻载样本孤立出来导致跨窗过度乐观）。

在不读取后期负荷、零经验超参、并按**双侧最坏表计噪声**（安全取最坏漏报噪声、容量取最坏误报噪声）评测下，利用早期设计窗包络触发在线回退（详见 [协议](evals/safe_control/online_protocol.md) 与 [汇总表](evidence/online_summary.csv)）：

![142 个跨窗失配归因与零泄漏在线安全前沿](evidence/online_frontier.png)

| 严格零泄漏盲测策略（6,336 漂移中心） | 最坏可交付容量 | 证书失配 | 标称物理越限（背景合规 6,334 点） |
|---|---:|---:|---:|
| 原冻结 0-bit（`update`, `dr=0`） | 88.37% | 38 | 33（31） |
| 原冻结 2-bit（`both`, `dr=0`） | 94.80% | 142 | 128（126） |
| 全局无脑降 1 档（无 OOD 监测） | 84.65% | 4 | 4（2） |
| 仅本地电压 `OOD(site_v)` −1 档 | 89.51% | 62 | 58（56） |
| 根部三相电流 `OOD(root_i)` −1 档 | **92.75%** | 13 | 13（11，**城市 0 越限**） |
| 全局包络 `OOD(V+I)` −1 档 | **91.54%** | 5 | 5（3，比无脑 −1 高 **+6.89%**） |
| 全局包络 `OOD(V+I)` −2 档 | **88.43%** | 2 | 2（1，比无脑 −2 高 **+13.78%**） |
| 分档包络 `OOD(V+I)` −2 档 | 83.43% | 1 | 1（**背景合规点 0 越限**） |
| 分档包络 `OOD(V+I)` 越界拒签 | 41.65% | **0** | **0（0）** |

独立 4×4 Carson OpenDSS 核验覆盖 64 个代表性端点（[online_dss.csv](evidence/online_dss.csv)，最大误差 `9.06×10⁻¹¹ pu` / `1.12×10⁻⁷ A`），全部 32 个冻结违规端点确认负裕度、全部 31 个正功率 OOD 回退端点恢复正安全裕度。复算命令：`.\.venv\Scripts\python.exe -B -m evals.safe_control.online`。

## 三步复算

1. 在项目根目录创建 Python 3.12 虚拟环境，使用 `uv venv --python 3.12` 和 `uv pip install -r requirements.lock`。本地已配置独立的 `.venv`。需要能读取 RAR 的 Windows tar 或兼容 bsdtar。
2. 数据来自 [Tegene 等欧洲配电网 v1](https://data.mendeley.com/datasets/gspyzvvrhm/1)，CC BY 4.0。把原始 Rural.rar、Urban.rar 放入 `data/raw/`，本地已经具备。读取前校验 SHA-256。冻结的 07、09 实验输入见 [inputs](inputs/)。
3. 运行 `.\.venv\Scripts\python.exe -B reproduce.py`，重算物理复核与第 10 章，验证结果摘要并执行测试。单独测试用 `.\.venv\Scripts\python.exe -B -m pytest -q`。不要启用 Python 优化模式。数据文件对上游归档版本和浮点环境敏感，若摘要不同须先检查差异。

## 从哪里读代码

- [gridlimits](gridlimits/) 提供四线潮流、Tegene 解析、OpenDSS 专用线程与核验、Carson 原始矩阵、连续不确定性包络和功率爬坡。01–04 保留各自可解析的简化模型，调用同一 DLL 线程。05–10 通过核心模块或兼容导出复用四线实现。
- [物理压力试验](evals/fidelity/study.py) 复核 01、05、09。原两母线反直觉结论在一组负荷上消失，另一组保留。请勿省略这个限制。
- [证书与优化](evals/safe_control/) 包含消息解码、离散最优分配、迁移对照和独立复核。[证据索引](docs/evidence.md) 说明每个字段与适用边界。
- [archive](archive/) 封存早期神经网络、主动补测及选相原型，排除在主测试与包发现范围外。01–09 原报告保存在本地 outputs。原凭证、虚拟环境和生产服务未迁入。
