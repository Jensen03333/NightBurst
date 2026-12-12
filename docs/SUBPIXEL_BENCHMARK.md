# 第八阶段合成基准和复算

[预案](SUBPIXEL_PLAN.md)定义验收条件。[固定配置](../configs/subpixel.json)决定场景、噪声与帧数。此模块只测量 τ = 1 的固定工作点。等暗墙噪声匹配和最终判定独立执行。

| 场景 | 用途 | 种子闭区间 | a | b |
| --- | --- | --- | ---: | ---: |
| 雨巷花伞 umbrella | 第七阶段旧图，用于开发与回归检查 | 82000–82011 | 0.00105 | 0.000014 |
| 灯节热气球 balloon | 新留出 | 91000–91011 | 0.00090 | 0.000011 |
| 夜班骑手 courier | 新留出 | 92000–92011 | 0.00115 | 0.000016 |

## 帧选择和几何消融

每景 12 组独立观测。每组是一条 320 × 192 的 8 帧 RGGB 序列，参考帧下标 3。所有方法共用这条序列。2 帧用下标 3、4，4 帧用 2 至 5，8 帧全部使用。每次都先生成完整投影，融合时只给选中的有效帧分配权重。

| 条件下标 | 方法 | 配准 | 同色采样 | 融合 |
| --- | --- | --- | --- | --- |
| 0 | E0 | 参考原位 | 单帧 | 参考 RAW |
| 1–3 | R2 | E7 | 双线性 | R2 |
| 4–6 | E8G | E7 | 双线性 | E8.2 |
| 7–9 | FLOW | 新运动场及置信度 | 双线性 | E8.2 |
| 10–12 | CUBIC | E7 | 纹理引导三次混合 | E8.2 |
| 13–15 | E8H | 新运动场及置信度 | 纹理引导三次混合 | E8.2 |

每个多帧方法内部依次按 2、4、8 帧存储。E8H 为 E8.3。统计上共 3 × 16 = 48 个条件、576 次输出，包含 36 组独立观测。各方法在同一组内成对比较。

生成时锁定 E7 的原始投影摘要，核对全部投影的参考值、方差、有效性和饱和标志。E8G 与 CUBIC 共用一套 flow、fb 和 consistency，FLOW 与 E8H 共用另一套。后两者还要有相同的八个布尔值 layered，表示各帧是否使用双平移，参考帧为假。融合前将投影数组设为只读。逐次检查禁用、无效或零置信度辅助观测没有贡献，并用权重重建输出。对每个 8 帧条件还从该条件的观测及方差重算标准化残差 z。

## 指标与不确定性

公共有效区 valid 要求参考真值小于 1 且 12 次参考 DN 都低于白电平 4095。将对应区域和 valid 取交集，统一在归一化线性 RAW 上计算。所有种子统计都按双精度累加。

- edge_sigma、dark_sigma、wall_sigma 分别在 moving_edge、moving_dark、wall 逐点计算跨重复样本标准差（ddof = 1），再对区域取平均。
- edge_mae、motion_mae 分别在 moving_edge、motion 计算每点 12 次均值与真值的绝对差，再作空间平均。这一口径衡量跨重复均值偏差，单次噪声也会影响有限样本估计。
- edge_px 沿用 edge_width 在完整静态 edge 标注上评估平均图。sign_contrast 使用平均图的有效招牌区域。shift_r、shift_gr、shift_gb、shift_b 是有效 flat 区各 Bayer 相位的有符号平均漂移。
- psnr_db 在有效 RAW 上逐次计算，ssim_y 在统一显影后的整图亮度上逐次计算，再分别平均。motion_neff、edge_neff、edge_ref_weight、fallback_rate 依次记录运动区和轮廓的平均有效帧数、轮廓参考权重、有效区回退比例。
- collapse 使用 8 帧 E8H。有效 motion 区记录参考权重均值及不低于 0.95 的占比，与 E0 完全相同的样本占比，以及相对 E0 的平均和最大绝对变化。

部署点取下标 0、3、6、9、12、15。paired 比较 E8H 与 R2，paired_e8g 比较 E8H 与 E8G。两组均对上述三项 σ 和两项偏差保存 ratio、delta、ratio_se、delta_se。比值为 E8H 除以基线，差值为 E8H 减基线。逐次同步删去双方的一个种子，保持公共掩膜不变，重新计算统计量。对删一后的 n 个估计值 tᵢ，用 √[(n−1)/n × Σ(tᵢ−平均值)²] 估计标准误。它只反映给定场景上噪声重复引起的变化。

## 证据及边界

默认目录为 `results/subpixel/benchmark`。顶层 `summary.json` 包含 config、sources、scenes，`metrics.csv` 合并所有条件。每景子目录有本景的 `summary.json`、`metrics.csv`、逐条件逐种子的 `draws.csv` 及压缩数组 `evidence.npz`。曲线 curve 有 16 行，rows 为 6 个部署点。archives 记录证据文件的 SHA-256。

- outputs、neff、ref_weight、fallback 的轴为条件、种子、行、列，形状 (16, 12, 192, 320)。另保存 truth、valid 和 7 张原始区域掩膜。
- inputs 对每组记录 seed、dn_sha256、projection_sha256 及 projections。基线摘要对应 E8G。四套投影逐一按字段名排序，将字段名、类型、形状和连续字节纳入 SHA-256，包含存在时的 layered。sources 记录配置、代码依赖和原始 E8F 模型文件的指纹。
- 每组融合结束后，才由 [motion.measure](../subpixel/motion.py) 读取运动真值，写入 inputs 的 epe。E8G 和 FLOW 分别代表两种运动场。对非参考帧的真值可见且未混合像素，按实际 Bayer 采样点估计欧氏端点误差，单位是全分辨率 RAW 像素。moving 取主体与轮廓的交集，static 取背景，subject 取整个主体，不按预测有效性剔除失败点。
- [独立复算](../subpixel/audit.py) 重建参考输入与四路投影，核验配置、文件指纹、掩膜和逐次观测，检查 EPE 三字段均有限且非负。它从归档输出独立复算指标、删一标准误、回退及参考依赖统计，逐行核对 CSV 和摘要。EPE 数值重算与全算法重推理由外层验证负责，归档不含全部融合权重。
- 对开发景额外核对 `results/steady/benchmark` 上轮存档的输入、掩膜、摘要哈希以及全部像素的四类轨迹。旧条件下标 0、4、5、6、13、14、15 对应本轮 0 至 6，共 84 份输出，含有效区外像素。

## 命令

在 E 盘项目根目录执行。首条会生成正式结果并立即复算，第二条只读复算。第三条只运行替身与微型数组测试。

```powershell
.\run.bat -m subpixel.benchmark --jobs 2
.\run.bat -m subpixel.audit
.\run.bat -m pytest -q -p no:cacheprovider tests/test_subpixel_benchmark.py tests/test_subpixel_audit.py
```
