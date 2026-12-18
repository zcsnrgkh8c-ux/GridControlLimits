# 投稿目标对比与提交前核查清单（`GridControlLimits`）

> **当前仓库安全策略**：仓库目前保持**本地私有（未推送公开 GitHub）**，为双盲审稿（如 ACM e-Energy）留足回旋空间。在确定目标期刊/会议并完成对应匿名化处理前，**请勿将本仓库公开推送或上传至带实名的 arXiv**。

---

## 一、四个候选投稿目标横向对比

| 候选目标 | 审稿制度 | 篇幅/格式 | 匹配度 | 优势 | 风险与补强点 |
|---|---|---|---:|---|---|
| **IEEE Transactions on Smart Grid (TSG)** | 单盲（Single-blind） | IEEE 双栏，首次投稿建议 ≤ 10 页（当前正好 **8 页**！） | ★★★★★ | 主题完美命中（LV 配网柔性接入 + 受限通信 + OpenDSS 验证 + 在线 OOD 安全）；本稿已直接按 `IEEEtran` 排版 | 审稿周期较长（首轮 2–4 个月）；审稿人常追问多时段扩展与实际馈线设备参数，须把 Section VI 边界保持极度诚实 |
| **ACM e-Energy** *(顶会)* | **严格双盲（Double-blind）** | ACM `sigconf` 双栏（通常 10–12 页含附录） | ★★★★☆ | Gu, Qin & Kekatos (2026) 刚在该会拿 Best Paper，议题热度极高；且有 **Artifact Evaluation (Reproducible Badge)**，本项目的 `116 pytest + 304 OpenDSS + SHA-256` 简直是拿奖牌利器 | 需从 `IEEEtran` 切换为 ACM `acmart` 模板；必须彻底匿名化作者/致谢/仓库链接，**绝不可先公开实名 GitHub** |
| **Electric Power Systems Research (EPSR)** | 单盲（部分双盲选项） | Elsevier 单栏/双栏无硬页限 | ★★★★☆ | Mora & Steinke (2021) 等配网最小传感代表作发在 EPSR；对纯方法论+高保真仿真验证友好，录用率比 TSG 更稳 | 影响力略低于 IEEE TSG / TPWRS；但非常适合作为首投稳妥或 TSG 转投备选 |
| **IEEE Transactions on Power Systems (TPWRS)** | 单盲（Single-blind） | IEEE 双栏，建议 ≤ 10 页 | ★★★★☆ | 电力系统传统顶刊，极其看重严格数学证明（Banach 收缩映射 + 四线 Carson + 精确 DP） | 偏好更强的理论普遍性（如一般树状/环状网连续源电压证明），审稿人对“单点接地代理几何”挑剔度高于 TSG |

### 推荐投稿路线
1. **首选冲刺**：**IEEE TSG**（现有 8 页 `IEEEtran` PDF 几乎开箱即投，单盲不冲突，主题契合度最高）**或** **ACM e-Energy**（若赶得上当年 CFP 截止日且希望借 Artifact Evaluation 脱颖而出，但必须严格双盲）。
2. **稳妥备选**：**EPSR**（Elsevier 传统电力系统名刊，对“配网信息论 + 高保真物理复核 + 开源复现”接受度很高）。

---

## 二、投稿前人工必做核查清单（Author Sign-Off）

### A. 学术与署名规范（最关键）
- [ ] **确认署名与通讯作者**：若计划与导师/合作老师共同署名，请**务必先发 `paper/main.pdf` 与 `paper/author_defense_guide.md` 给导师审阅**，征得同意后再确定作者顺序、单位全称、基金编号（如有）与通讯邮箱。
- [ ] **彻底隔离无关工作**：确认正文与参考文献中未混入此前未发表的两篇其他方向草稿或 VoltPilot 商业推广内容（本稿已检查：**0 混入**）。
- [ ] **检查匿名化开关**：
  - 投 **IEEE TSG / TPWRS / EPSR（单盲）**：打开 `paper/main.tex`，补全 `\author{...}` 中的标准英文学院与学校全称、城市、邮编、邮箱及感谢声明。
  - 投 **ACM e-Energy（双盲）**：将 `\author{...}` 替换为 `\author{Anonymous Author(s)}`，删除页脚 `GridControlLimits` 仓库名或替换为匿名 Zenodo / Anonymous GitHub 链接，且删除 PDF 元数据中的作者信息。

### B. 稿件与图表细节（本轮已完成，提交前终审）
- [x] `paper/main.tex` 通过 `pdflatex` + `bibtex` + `pdflatex × 2` 完整编译，**0 错误、0 未定义引用、0 `Overfull \hbox`**，总计 **8 页**标准 IEEE 双栏版面。
- [x] `paper/refs.bib` 全部 14 篇期刊/会议/数据集条目 DOI 均经 Crossref API 或 Mendeley Data 实测核验，**零编造文献**。
- [x] 图 1（`fig1_carson_paradox.png`）、图 2（`fig2_pareto_frontier.png`）、图 3（`fig3_online_ood_frontier.png`）均已内嵌至 `paper/figures/` 目录，整目录可直接打包上传 Overleaf 或 IEEE Author Portal。
- [x] 全部实验数据（Table I–IV、304 个 OpenDSS 核验点、116 项自动化测试、16 个 SHA-256 哈希）与磁盘 `evidence/` 逐位对齐。
- [ ] **终审通读**：作为第一作者逐句通读 `paper/main.pdf` 全部 8 页，确认自己能解释每一处公式符号与图表标注。

### C. 代码与可复现包发布节奏
- [ ] **审稿期间**：保持 `GridControlLimits` 本地私有，或仅向审稿系统提供匿名化压缩包（注意剥离 `data/raw/*.rar` 原始大包，保留 `reproduce.py` + SHA-256 校验说明让审稿人从 Tegene Mendeley Data CC BY 4.0 官方地址下载）。
- [ ] **录用后（Camera-Ready）**：将本地干净仓库推送到公开 GitHub，并同步挂上论文 DOI + Zenodo 永久归档标签（`v1.0.0`），彻底打通“论文 + 高可信可复现开源包”闭环。
