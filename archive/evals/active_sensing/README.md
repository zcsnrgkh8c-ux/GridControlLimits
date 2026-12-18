# 风险感知主动补测

本包为第二轮研究入口。[协议](protocol.md)列明数据和比较条件。结果路径为 outputs/research-20261217-risk。第一轮原始产物保留在 outputs/research-20261216-active，第一轮完整包源码和测试存于新目录的 v1_sources.zip，历史复现请在独立副本展开。

在项目根目录使用虚拟环境 Python，以 -B -m evals.active_sensing. 加以下模块名和参数运行。在全新实验目录依次执行，已有冻结目录只需 audit 和 figure。先确保已有图和分约束阶段的权重、锁与数据。并行模拟使用进程池，每个进程保留专用 OpenDSS 执行线程。

1. build cal test fresh --workers 5
2. calibrate
3. risk
4. freeze
5. simulate
6. build fresh_risk --workers 5
7. evaluate fresh_risk
8. audit
9. figure

锁校验覆盖代码、标准、权重、训练分数、校准和全部派生字段。lock.sha256 用于本地漂移检测，不能抵御同时改写代码和摘要。审计重拟合风险系数、展开隐相复算阈值、重建每个分区和模型分数、检查传感器物理切点及完整决策记录。原始接入后标签复用，审计不重复生成留出集。无设备控制或放行接口。
