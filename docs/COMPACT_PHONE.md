# 第六阶段实拍回放

## 比较条件

本轮使用[第五阶段](LEARN_PHONE.md)已经观察过的 10 组 HDR+ 实拍，共 74 帧。E8.1 在程序和文件名中记为 `E8F`。它与 E7、R2、E8 共用冻结的 768 × 512 裁块、参考帧、局部投影、方差、一致性、有效范围和 τ = 1。四种方法使用相同白平衡、显示增益、颜色矩阵、去马赛克和显示映射。

这些实拍可以检查已知问题是否重现。实拍缺少对应的干净真值，因此不报告 PSNR。参考权重降低或色差波动减小，都不能单独证明成片更好。

## 复跑方法

需要保留原始投影与相关实拍档案，包括 `results/real`、`results/contour/phone` 和 `results/learn/phone`。两份冻结模型为 `models/e8.json`、`models/e8f.json`，对应配置为 `configs/learn.json`、`configs/compact.json`。

~~~powershell
Set-Location E:\NightBurst
.\run.bat -m compact.phone
.\run.bat -m compact.phone --verify
.\run.bat -m pytest -q -p no:cacheprovider tests\test_compact_phone.py
~~~

`run(out)` 生成结果，`verify(out)` 只读复算，两者都返回和 `summary.json` 一致的字典。默认输出为 `results/compact/phone`。再次运行生成命令会刷新其中同名文件。也可指定项目内独立目录，例如 `.\run.bat -m compact.phone results\compact_repeat\phone`。

| 每组文件 | 含义 |
|---|---|
| E7.png、R2.png、E8.png、E8F.png | 同窗成片，前三张与第五阶段逐字节核对 |
| delta.png | 显色后 E8.1 与 E8 的 RGB 逐通道绝对差乘 8，再截断至 255。亮度代表改变量 |
| neff.png | E8.1 的有效帧数按 0 至组内帧数映射至 viridis 色阶 |
| fallback.png | 白色代表 E8.1 在参考有效位置完全回退到参考帧，不含剪切处 |
| points.csv | 每个观察点、每种方法和每帧各一行，记录投影值、方差、位移、一致性、残差、权重与输出 |

## 怎样判断对参考帧的依赖

四种方法共享同一套判据。参考有效且至少一帧辅助观测有效、一致性大于零时，计为有可用辅助。完全回退表示所有辅助贡献为零。参考权重达到 95% 表示输出接近参考单帧，即使此时辅助权重仍为正。参考无效时，应保留原剪切值，所有权重与有效帧数均为零。

| `summary.json` 中的字段 | 汇总范围 |
|---|---|
| `support` | 十组完整裁块 |
| `flat_support` | 四个预设低纹理框。框的场景编号见 `flat_scene_ids` |
| `short_support`、`other_support` | 两组 3 帧场景和其余八组完整裁块。短序列编号见 `short_scene_ids` |
| `scenes[i].metrics` | 单组完整裁块，另报有效帧数和参考权重的 P10、P50、P90 |
| `scenes[i].regions[框].support` | 每个框内的参考依赖程度，还保留该框内的阈值计数和分母 |

每个汇总字段下按方法名称查找。平均参考权重 `ref_weight`、完全回退率 `fallback_rate` 和 `ref_ge_95_rate` 以有效参考位置计。只在有辅助可选的位置观察 `eligible_multi_rate` 和 `eligible_ref_ge_95_rate`，分别表示采用正辅助权重、参考权重达到 95% 的比例。分母为零时报告 null。跨场景汇总直接累加位置数及参考权重，避免对大小不同的观察框等权平均。低纹理框与短序列可以重叠，两项不能相加。

## 区域与观察点

继续观察每组的固定细节和阴影位置。另有两个此前发现的诊断点，第一组鞋面 (444, 417) 与第三组高光 (586, 358)。这些坐标相对裁块左上角，从零起算，先 x 后 y。鞋面框 (395, 382, 90, 42) 保留奇数列左边界，裤腿框为 (424, 310, 42, 60)。两者与四个预设框分开报告。

区域沿用前一轮的同色邻差与色差邻差 MAD。对水平和垂直相邻差 d，取 median(|d − median(d)|)。同色邻差按 R、Gr、Gb、B 分别统计，跨方法比较取通道比值的中位数。色差邻差仅用框内完整且有效的 2 × 2 单元，按统一白平衡与增益计算 G = (Gr + Gb) / 2，再取 R − G、B − G 两种邻差 MAD 的中位数。`e8f_over_e8` 和 `chroma_e8f_over_e8` 分别比较两类量，另有相对于 R2 和 E7 的结果。邻差不足 32 对或比值分母为零时跳过该分量，全部缺失时报告 null。

## 复核边界

在原始 DN 校准与投影校验的基础上，重算 E7、R2、E8 并逐项核对第五阶段的全量数组摘要、图像、观察点、区域和全窗统计。`model_sha256` 和 `e8_model_sha256` 分别是两份模型文件原始字节的 SHA-256。另核对模型配置、原始场景配置、旧档汇总及原投影哈希。

对四种方法的每个位置独立检查权重非负、归一化、无效或零一致性辅助无贡献、参考剪切及回退分支，用双精度分块重建 Σwᵢvᵢ 和有效帧数 1 / Σwᵢ²。参考残差 z 必须与旧 E7 逐点相同。每组的 `result_sha256` 覆盖全部权重、线性结果、有效帧数、无效和回退掩码。只读验算会重新执行推理并比对所有数组摘要、成片、诊断图、逐帧记录与汇总。没有重新估计配准，复核不保证旧投影本身准确。

图像来自 Hasinoff 等人 2016 年发布的 [Google HDR+ Burst Photography Dataset](https://www.hdrplusdata.org/dataset.html)。裁剪、配准、融合、显色及诊断图按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。
