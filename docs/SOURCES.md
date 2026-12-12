# 资料、出处和复用边界

- [Hasinoff 等，2016，Burst Photography for High Dynamic Range and Low-Light Imaging on Mobile Cameras](https://research.google/pubs/burst-photography-for-high-dynamic-range-and-low-light-imaging-on-mobile-cameras/) 提供等曝光 RAW 连拍的技术背景。此项目的配准和门控不等同于论文里的 FFT 与 Wiener 管线。
- [Google HDR+ Burst Photography Dataset](https://www.hdrplusdata.org/dataset.html) 由 Hasinoff 等人提供。第二阶段采用精选集 20171106_subset 的 10 组 74 帧，见 [来源清单](../configs/hdrplus_sources.json)。本机原片、裁剪、定位框、显色、配准、融合图和基于实拍的改编图像按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。没有使用官方 merged.dng 或 final.jpg 作为真值。Git 不包含照片。
- [Wronski 等，2019，Handheld Multi-Frame Super-Resolution](https://research.google/pubs/handheld-multi-frame-super-resolution/) 提供手抖、局部运动和遮挡下鲁棒融合的参考。这里保持输入尺寸，不声称实现多帧超分辨率。
- [Mildenhall 等，2018，Burst Denoising with Kernel Prediction Networks](https://openaccess.thecvf.com/content_cvpr_2018/papers/Mildenhall_Burst_Denoising_With_CVPR_2018_paper.pdf) 提供合成噪声及学习式融合的研究背景。没有复用模型、权重或训练集。
- [DNG 与解码说明](DNG.md) 列出 TIFF 标签、LibRaw 和颜色校准的限制。外部依赖通过 requirements.lock 固定版本，许可保留在对应软件包内。

程序自行绘制街景、行人、灰阶与斜边。店名和招牌用于受控合成。合成实验中没有外部照片、网络字体或第三方训练样本。字体使用 Pillow 随包提供的默认字体。微型 DNG 由测试代码本地生成，不能视作实拍。

## 开发成果的归属

OpenCV 提供相位相关、金字塔、Farnebäck 光流、图像滤波、几何采样和编码算子。NumPy 负责向量运算和随机抽样。Pillow 用于合成场景，tifffile 和 rawpy 负责读取与解包。项目代码负责场景与真值设计、CFA 坐标与校正、位移组合、同色采样和方差传播、可信度计算、退化分支、评测、追踪以及本地演示。本版使用 Codex 多代理协作开发。对外介绍时请如实区分工具辅助代码、个人调试、亲自验证和仍待验证的部分。
