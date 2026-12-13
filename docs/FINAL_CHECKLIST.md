# NightBurst 交付核对表

[离线首页](../NightBurst.html) · [现场演示与面试稿](FINAL_DEMO.md) · [项目记录](../PROJECT_STATE.md) · [数据来源与许可](SOURCES.md)

**默认方案为 E7。** 第十阶段复核已有实现，补齐交付入口与证据，沿用冻结的算法、数据划分及验收口径。自动测试通过表示代码满足对应检查。实验方案能否替换默认方案，另看各自的独立画面和预设指标。

## 从原始需求查到实现与证据

| 需求 | 如何检查 | 实现与测试 |
|---|---|---|
| 最小验证与个人分工 | [设计记录](DESIGN.md)包含系统图、坐标、手算、伪代码、空白表和三项失败假设。[复用说明](SOURCES.md)区分项目实现、开源算子及 Codex 辅助。 | [管线](../nightburst/pipeline.py) · [集成测试](../tests/test_integration.py) |
| 八帧、固定参考、真值隔离 | [配置](../configs/pilot.json)固定索引 3。在线性场景先模拟抖动、运动和遮挡，再做 CFA 采样、独立加噪、量化及剪切。真值只用于这项实验的离线对照和评测。 | [场景](../nightburst/scene.py) · [观测](../nightburst/synthetic.py) · [传感器测试](../tests/test_sensor.py) |
| 真实同曝光输入 | [冻结清单](../configs/real_scenes.json)覆盖 10 组 74 帧，各组 3–10 帧。检查帧号、曝光、增益、有效区、黑白电平、噪声模型、阴影表和参考帧显色。 | [DNG 入口](../nightburst/dng.py) · [实拍窗口](../nightburst/real.py) · [解码测试](../tests/test_dng.py) |
| CFA 相位和方差 | [传感器说明](SENSOR.md)和[合成报告](../results/pilot/report.html)给出单位、五档灰块的均值与方差。验证四种排列、奇偶起点、保留合理负值、增益平方及坏点标记。 | [传感器](../nightburst/sensor.py) · [相位测试](../tests/test_sensor.py) · [校正测试](../tests/test_pipeline.py) |
| 配准与同色重采样 | [融合说明](FUSION.md)解释从参考到源的方向和半分辨率换算。检查[配准前](../results/sample_0_42/absdiff_before.png)、[配准后](../results/sample_0_42/absdiff_after.png)、[往返误差](../results/sample_0_42/fb.png)以及[无效点](../results/sample_0_42/rejected.png)。无效点还包括饱和等原因。 | [配准](../nightburst/align.py) · [已知位移、方差与无噪声红蓝边界测试](../tests/test_fusion.py) |
| 可信度与异常回退 | [三处逐帧表](../results/sample_0_42/points.csv)可核对读数、方差、残差、权重及有效帧数。测试等权时 N_eff = N、参考独占时为 1，参考饱和时为 0。 | [融合](../nightburst/fusion.py) · [恒等、全辅助失效、饱和与有限值测试](../tests/test_fusion.py) |
| RAW、成片与诊断 | [线性 Bayer](../results/sample_0_42/fused_linear.npy)是浮点数组，配套[元数据](../results/sample_0_42/metadata.json)、[固定显色 PNG](../results/sample_0_42/E7.png)与[有效帧数图](../results/sample_0_42/neff.png)。用原始投影和权重重建输出，核对有效位置。 | [导出](../nightburst/export.py) · [核验器](../tools/verify_results.py) · [集成测试](../tests/test_integration.py) |
| 消融和同噪声对照 | [汇总表](../results/pilot/metrics.csv)含 E0–E7、仅逆方差 IV 与真值几何对照。四个变体共 200 个条件、1,600 条逐次记录。对照 2、4、8 帧及共有噪声区间，检查偏差热图、剖面、斜边、细字、色漂、RAW PSNR 和显色 SSIM。 | [实验](../nightburst/experiment.py) · [指标](../nightburst/metrics.py) · [禁止外推测试](../tests/test_metrics.py) |
| 真实失败与无参考评测 | [实拍报告](../results/real/report.html)保留同窗九法、匿名打分与揭晓记录。[逐场景统计](../results/real/scene_metrics.csv)含有效帧数分布、回退率、解码至显色分段耗时。鞋面彩点和饱和高光属于事后诊断。 | [观察记录](../configs/real_blind.json) · [实拍核验](../tools/verify_real.py) · [复核测试](../tests/test_verify_real.py) |
| 交互、追踪与讲解 | [合成工作台](../NightBurst.bat)用于任意点选、倍率、帧数、门宽、逐帧回放及仅参考帧对照。[实拍工作台](../NightBurst-Real.bat)需要本地 DNG。[面试手册](FINAL_DEMO.md)提供两段讲稿、现场操作、追问及两条简历草案。 | [服务](../nightburst/web.py) · [前端](../demo/app.js) · [接口测试](../tests/test_web.py) · [实拍测试](../tests/test_real_demo.py) |
| 可选学习方案 | [E8 训练与评测](LEARN.md)使用四幅训练图、一幅选轮图、两幅独立测试图。固定 231 个参数，推理只使用可观测特征。单列未见噪声、退化统计及同噪声复算。 | [划分与种子](../configs/learn.json) · [训练](../learn/train.py) · [推理](../learn/fusion.py) · [学习方案审计](../tests/test_learn_audit.py) |

## 如何把数字追到原始实验

以咖啡店的 62.6% 为例。在[指标 CSV](../results/pilot/metrics.csv)中筛选 `split=test`、`tau=1`，取 E0 单帧和 E7 八帧的 `wall_sigma`，计算 1 − 0.001320657 / 0.003535193。再按[复算记录](../results/delivery/replay.json)中该景的种子、输入摘要和源码指纹检查是否使用了同批输入。运动区的 93.1% 则比较 `motion_mae`，分母换成八帧 E2。交付包文件校验与重新运算分别核对文件完整性和数值可复现性。

## 如何解释未达项

- **合成范围。** 初始四个街景共用部分布局和人物几何，适合检查模块行为。不能把四个变体或不同噪声种子当作四组独立实拍。后续独立评测使用另绘素材，每轮只按当轮分组判定。旧留出图一旦用于调试，后续只当开发材料。
- **默认方案的代价。** 咖啡店八帧 E7 的暗墙噪声低于 E0，运动区偏差低于 E2，但全图 RAW PSNR 比 E0 低 0.79 dB。初始[同噪声曲线](EVALUATION.md)仅在共同区间内插值，咖啡店这一组的 E5 运动区偏差更小。后续发现曲线可能折返，见 [E8 的直接复算](LEARN.md)。[半格位移实验](../results/phase_sweep/report.html)还显示几何准确时也可能损失细节。
- **手机数据。** 没有找到符合筛选条件的远处发光灯牌，遮挡灯牌由合成图补足。实拍包含白天样本，且每景只有一次连拍。只做一轮 AI 匿名观察，没有独立人工评分或干净真值，不报告实拍 PSNR。官方合并图与成片未作真值。
- **设备限制。** [DNG 输入](DNG.md)缺可信噪声参数时需另行标定或显式提供，不自动为新机型拟合噪声模型。当前处理实拍裁块。全尺寸手机部署、整机功耗、跨机型泛化待测。参考帧已有的运动模糊、全组剪切的高光无法保证恢复。
- **各轮使用不同对照。** [R1](REFINE.md)有一景未达标。[R2](CONTOUR.md)两景均通过本轮相对 R1 的要求，仍有局部偏差上升。[E8](LEARN.md)、[E8.1](COMPACT.md)、[E8.2](STEADY.md)、[E8.3](SUBPIXEL.md)和 [E9](BOUNDARY.md)均未同时通过各自两景的全部条件。E9 巡检车通过 13 / 15，两个失败项分别对照同噪声 R2 和默认工作点 E8.3。阶段间不累加通过数。

## 三种复核范围

1. **只看结果。** 将离线包完整解压后打开 [NightBurst.html](../NightBurst.html)。保留相对目录结构。包内提供展示所需的图、报告、指标和默认合成 RAW。源 DNG、虚拟环境与大体积中间数组另备。参阅[打包与校验说明](FINAL_PACKAGE.md)。
2. **复跑默认合成。** 在独立副本中按[基础依赖](../requirements.lock)准备 Python 3.12 和 uv，先执行 `run.bat setup`。依次运行 `run.bat export`、`run.bat evaluate`、`run.bat verify` 和 `run.bat test`。前两条会更新同名样例及评测。执行 `run.bat -m delivery.replay` 可单独重算 32 组输入中 E0、E2 与 E7 的五个指定条件，共 160 份输出。已有复算记录时加上 `--verify` 只读比对。具体检查见[独立复算说明](FINAL_REPLAY.md)。
3. **核验完整实验。** 已配齐本地数据和历史档案的工作目录可运行 `run.bat -m delivery.checks --jobs 2`，逐项调用九阶段核验并复跑双帧插值实验。该命令沿用既有训练和计时记录。新环境需按[数据取回说明](HDRPLUS_FETCH.md)、[实拍说明](REAL.md)和[各阶段命令](../README.md)按序重建前置档案。需要重新训练时另装[训练依赖](../requirements-e8.lock)。核验原始交付与重新生成新结果应分开进行。

运行性能应按[实验口径](EVALUATION.md)分别查看模拟输入、真实 DNG 和纯融合计时。页面可复用配准缓存，按钮切换耗时不能代表新连拍的完整处理时间。
