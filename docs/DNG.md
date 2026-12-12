# 真实 RAW 连拍的本地入口

从单组连拍文件夹读取输入。第二阶段对 Google HDR+ 数据集的 10 组手机连拍进行了输入验证。共 74 帧，均保留了原始曝光、噪声模型和每帧的镜头阴影表。本文记录输入解码、校准及参考帧显色的实测范围。

## 数据与运行方式

在项目目录中运行下列命令。`dng` 子命令只读取已有的本地文件。示例使用一组已验证的 Pixel XL 连拍。

~~~powershell
Set-Location E:\NightBurst
.\run.bat dng E:\NightBurst\data\hdrplus\0127_20161107_171749_524
.\run.bat dng E:\NightBurst\data\hdrplus\0127_20161107_171749_524 --roi 101 73 640 384 --shading required
~~~

- 每组输入为同一相机、同一视场、接近相同曝光的 payload_N数字.dng。可同时提供对应的 lens_shading_map_N数字.tiff 和共享的 rgb2rgb.txt。merged.dng、final.jpg 与 reference_frame.txt 不参与推理或真值计算。
- 默认选有效区中央至多 768 × 512 的偶数窗口。--roi 的四个值按 x、y、宽、高排列，相对 ActiveArea 左上角。起点可为奇数，宽高需为偶数。在传感器原方向处理。默认不执行 EXIF 旋转。
- --noise 接受归一化线性域的 a 与 b，覆盖同一组所有帧与颜色通道，供有可信校准结果时使用。缺少有效 NoiseProfile 且没有显式覆盖会停止。请先在开发集做静态平坦区均值与方差拟合，检查残差，勿套用模拟噪声参数。
- --shading auto 为默认方式。全部入选帧的表均可用时一起启用，缺表时整组跳过并写入警告。required 要求每帧都能安全应用。off 显式禁用。已存在却不符合四通道、正浮点要求的表会报错。
- 单帧文件限定 5000 万像素，入选帧数乘处理窗口面积上限为 1200 万个样本。这是运行保护，不能代替实际测量。解码一帧后仅保留窗口。默认输入窗口和所有校准的来源都可在输出元数据中检查。
- 导出目录名由 local_、文件夹名、窗口和阈值组成。同名重跑自动递增序号。加 --inspect 可在本地页面核对真实裁块，页面可点图取样，合成预设点和真值曲线不适用于真实裁块。页面默认 τ=1，若导出时使用其他阈值，请在页面中调到相同数值。

## 只检查输入

在项目环境中可调用以下接口。第一步只读文件头并检查配套文件是否存在，第二步会解码全部入选帧，验证矩阵、阴影表和噪声参数。两步均不融合或导出图像。

~~~python
from pathlib import Path
from nightburst.dng import audit_burst, load_burst

folder = Path("data/hdrplus/0127_20161107_171749_524")
report = audit_burst(folder)
print(report["reference_file"], report["excluded"])
print(report["missing_noise"], report["missing_gain"],
      report["missing_wb"], report["has_matrix"])
capture = load_burst(folder, roi=(333, 417, 320, 192), shading="required")
print(capture.dn.shape, capture.metadata["decoders"], capture.metadata["gain_checks"][0])
~~~

`audit_burst` 与 `load_burst` 共用筛帧规则。若文件夹有候选 DNG 但全部被排除，预检返回空的 `files` 和具体的 `excluded` 理由，加载会报错。缺少噪声参数、白平衡、阴影表和矩阵的情况需另外查看。预检通过不保证压缩像素或配套文件内容有效。

## 实测记录

以下 10 组均以同一奇数起点的 320 × 192 窗口、`shading="required"` 和原文件自带的 NoiseProfile 读取。表中曝光取自 N000，参考帧号取自筛帧结果。CFA 与方向保留传感器的原始约定。

| Google HDR+ 组名 | 相机 | 帧数 | 参考帧 | ISO | 曝光 ms | CFA | 方向 | 压缩码 |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| 0127_20161107_171749_524 | Pixel XL | 9 | N004 | 354 | 16.6667 | BGGR | 1 | 7 |
| 5066_20160504_181920_148 | Nexus 6P | 7 | N003 | 167 | 7.9931 | RGGB | 1 | 7 |
| 5066_20160504_184741_899 | Nexus 6P | 7 | N003 | 316 | 10.8098 | RGGB | 1 | 7 |
| 0006_20160727_200154_366 | sailfish | 7 | N003 | 439 | 16.6559 | BGGR | 6 | 7 |
| 0155_20160923_180141_698 | Pixel XL | 3 | N001 | 50 | 1.7193 | BGGR | 6 | 7 |
| 0919_20150906_193146_584 | angler | 10 | N004 | 167 | 7.9931 | RGGB | 1 | 1 |
| 0543_20150918_191324_709 | angler | 8 | N003 | 146 | 7.9931 | RGGB | 1 | 1 |
| 0043_20160825_193900_964 | Pixel XL | 3 | N001 | 50 | 7.9948 | BGGR | 1 | 7 |
| 33TJ_20150817_213745_517 | Nexus 6 | 10 | N004 | 40 | 4.2359 | BGGR | 1 | 1 |
| 9bf4_20150824_210544_967 | bullhead | 10 | N004 | 816 | 30.6594 | RGGB | 3 | 1 |

- 74 帧全部入选，均有白平衡、噪声模型、颜色矩阵和阴影表。tifffile 读取 38 帧未压缩数据（码 1），另通过 imagecodecs 解码 36 帧 JPEG 压缩的 DNG（码 7）。每组首帧 N000 额外与 rawpy 的 `raw_image` 进行全幅逐像素比对，10 张的原始 DN 完全一致。
- 0127 和 0155 两组共 12 帧的内嵌 GainMap 与外置表在四个颜色通道上的采样值完全一致。这里只核对表内样本，边界插值仍需实拍平场验证。
- 被测窗口经过线性校准和参考帧显色，结果为有限数值。该轮逐组读取的单进程峰值工作集约为 90 MiB，仅适用于此次输入检查。全幅融合、运行时预算和画质验证需另行测量。

## 人工盲评

每次本地导出都会随机打乱各方法的 PNG，放入 blind 文件夹。先在同一显示亮度和缩放下查看 P01 至 P09，在 scores.csv 填写评阅者代号、残影、噪声、细节、色斑与备注。建议各项按 1 到 5 分评，5 代表表现最好。评完后用上级目录的 reveal_after_scoring.json 对应回方法。只有一人查看时标注单人观察。当前尚无实拍评分。

## 校验顺序

1. 按数字帧号排序。优先匹配同型号、同尺寸、相同有效区、默认取景范围、方向和 CFA 的最大帧组。ISO 和曝光时间距同组候选基准的相对差不能超过 2%。并列时使用较早的基准。曝光或 ISO 缺失、非正时会记录排除理由。有效帧数为偶数时选中间较早的一帧。仅剩一帧时打印在元数据中的警告提示无法验证多帧降噪。
2. 定位 TIFF 主目录或一级子目录中尺寸最大的 Bayer CFA 数据页，从 ActiveArea 原点解释 CFA 和 BlackLevel 重复模式。CFAPattern 直接给出颜色代码，CFAPlaneColor 给出白平衡与噪声模型的通道顺序。DefaultCropOrigin 和 DefaultCropSize 记录在 `default_crop_xywh` 中，不改变 ROI 的坐标原点。`tag_sources` 标注主要标签的来源及 DNG 默认值。黑电平按 R、Gr、Gb、B 重排，白电平按每个传感器样本的上限解释。支持单值或 2 × 2 黑电平，不支持空间黑电平偏置表、查表线性化或非矩形 CFA。
3. 优先通过 tifffile 直接解包 TIFF 像素，压缩 DNG 需配套的 imagecodecs。缺少必要压缩解码器时，尝试 rawpy 的原始马赛克，核对原始尺寸及有效区相位，并在读取句柄关闭前复制窗口。此路径未使用 postprocess。如果 LibRaw 与内嵌操作码并存，无法证明是否已应用增益时，自动模式停用外部阴影表，强制模式报错。直接读取 TIFF 样本不会执行内嵌操作码，算法也未实现其余操作码所指定的坏点或几何校正。
4. NoiseProfile 支持共享一组系数或按 CFAPlaneColor 排列的三组系数，两种绿色使用同一绿色噪声模型。线性值采用 (DN−black)/(white−black)。先在未乘增益的线性域估计方差，再对观测乘 g，对方差乘 g²。镜头阴影表按 R、Gr、Gb、B 读取，将表格端点对应有效区首尾样本位置，用每个颜色的完整传感器坐标双线性插值。若 OpcodeList2 包含可识别的四张同尺寸 GainMap，逐通道检查采样值与外置阴影表的最大绝对差，超过 1e-5 会报错。`gain_checks` 中 `embedded_max_abs_by_channel` 为空表示未能比对，不能视为验证通过。数字变焦或特殊边界约定仍需用实拍平场复核。
5. 固定参考帧 AsShotNeutral 的倒数作为白平衡，随后使用行优先的 rgb2rgb.txt 从相机 RGB 转换到线性 sRGB。缺少该文件时仅显示白平衡后的相机 RGB，缺少 AsShotNeutral 时使用单位白平衡，两处都会发出元数据警告。原始 ColorMatrix1/2 只存档，其映射方向及所需光源适配与 rgb2rgb.txt 不同。

## 画质复核

冻结场景、参考帧、窗口和观察尺度，记录影像原始文件及许可，并人工检查元数据中的 files、excluded、reference_file、frames、warnings、decoders、gain_files 和 noise_source。用同一窗口比较静态噪点、边缘残影、色偏与回退分布。真实序列无干净真值，不能把数据集已有的融合结果当作真实 PSNR 基准。滚动快门、局部闪烁、重复窗格和参考帧本身模糊都可能导致失败。

## 依据

- [Google HDR+ 数据说明及许可](https://www.hdrplusdata.org/dataset.html) 给出帧文件、历史长曝光问题、阴影表通道顺序与颜色矩阵约定。使用实际数据时应按其许可保留署名和来源。
- [Adobe Digital Negative 规范入口](https://helpx.adobe.com/camera-raw/digital-negative.html) 及 [DNG 1.6 规范镜像](https://www.paulbourke.net/dataformats/dng/dng_spec_1_6_0_0.pdf) 说明 ActiveArea、CFAPattern、BlackLevel、NoiseProfile 与校准矩阵。
- [Android 所用 Adobe DNG SDK 的 CFA 校验逻辑](https://android.googlesource.com/platform/external/dng_sdk/+/80a267ed1ac714acff455e85ae28c1732777d5b6/source/dng_ifd.cpp#3407) 可用于核对颜色代码和通道顺序的关系。
- [rawpy 原始像素接口](https://letmaik.github.io/rawpy/api/rawpy.RawPy.html) 说明原始尺寸、边界和视图生命周期。此项目锁定的具体版本见 requirements.lock。
