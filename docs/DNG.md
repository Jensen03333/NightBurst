# 真实 RAW 连拍的本地入口

从单组连拍文件夹读取输入。首轮仅用程序写出的微型 DNG 验证读取、筛帧、校正、融合及显色，没有下载 Google 摄影数据。手机 DNG、压缩解码和真实场景表现均待实测。

## 数据与运行方式

在项目目录中运行下列命令。示例路径指向用户已取得的一组本地输入，程序本身没有下载功能。

~~~powershell
Set-Location E:\NightBurst
.\run.bat dng E:\NightBurst\data\burst_01
.\run.bat dng E:\NightBurst\data\burst_01 --roi 101 73 640 384 --shading required
~~~

- 每组输入为同一相机、同一视场、接近相同曝光的 payload_N数字.dng。可同时提供对应的 lens_shading_map_N数字.tiff 和共享的 rgb2rgb.txt。merged.dng、final.jpg 与 reference_frame.txt 不参与推理或真值计算。
- 默认选有效区中央至多 768 × 512 的偶数窗口。--roi 的四个值按 x、y、宽、高排列，相对 ActiveArea 左上角。起点可为奇数，宽高需为偶数。在传感器原方向处理。默认不执行 EXIF 旋转。
- --noise 接受归一化线性域的 a 与 b，覆盖同一组所有帧与颜色通道，供有可信校准结果时使用。缺少有效 NoiseProfile 且没有显式覆盖会停止。请先在开发集做静态平坦区均值与方差拟合，检查残差，勿套用模拟噪声参数。
- --shading auto 为默认方式。全部入选帧的表均可用时一起启用，缺表时整组跳过并写入警告。required 要求每帧都能安全应用。off 显式禁用。已存在却不符合四通道、正浮点要求的表会报错。
- 单帧文件限定 5000 万像素，入选帧数乘处理窗口面积上限为 1200 万个样本。这是运行保护，不能代替实际测量。解码一帧后仅保留窗口。默认输入窗口和所有校准的来源都可在输出元数据中检查。
- 导出目录名由 local_、文件夹名、窗口和阈值组成。同名重跑自动递增序号。加 --inspect 可在本地页面核对真实裁块，页面可点图取样，合成预设点和真值曲线不适用于真实裁块。页面默认 τ=1，若导出时使用其他阈值，请在页面中调到相同数值。

## 人工盲评

每次本地导出都会随机打乱各方法的 PNG，放入 blind 文件夹。先在同一显示亮度和缩放下查看 P01 至 P09，在 scores.csv 填写评阅者代号、残影、噪声、细节、色斑与备注。建议各项按 1 到 5 分评，5 代表表现最好。评完后用上级目录的 reveal_after_scoring.json 对应回方法。只有一人查看时标注单人观察。当前尚无实拍评分。

## 校验顺序

1. 按数字帧号排序。优先匹配同型号、同尺寸、相同有效区、方向和 CFA 的最大帧组。ISO 和曝光时间距同组候选基准的相对差不能超过 2%。并列时使用较早的基准。曝光和 ISO 缺失会记录排除理由。有效帧数为偶数时选中间较早的一帧。仅剩一帧时打印在元数据中的警告提示无法验证多帧降噪。
2. 定位 TIFF 主目录或一级子目录中尺寸最大的 Bayer CFA 数据页，从 ActiveArea 原点解释 CFA 和 BlackLevel 重复模式。黑电平按 R、Gr、Gb、B 重排，白电平按每个传感器样本的上限解释。支持单值或 2 × 2 黑电平，不支持空间黑电平偏置表、查表线性化或非矩形 CFA。
3. 优先直接解包 TIFF 像素。缺少必要压缩解码器时，尝试 rawpy 的原始马赛克，核对原始尺寸及有效区相位，并在读取句柄关闭前复制窗口。此路径未使用 postprocess。如果 LibRaw 与内嵌操作码并存，无法证明是否已应用增益时，自动模式停用外部阴影表，强制模式报错。直接读取 TIFF 样本不会执行内嵌操作码，算法也未实现其余操作码所指定的坏点或几何校正。
4. NoiseProfile 支持共享一组系数或按 CFAPlaneColor 排列的三组系数，两种绿色使用同一绿色噪声模型。线性值采用 (DN−black)/(white−black)。先在未乘增益的线性域估计方差，再对观测乘 g，对方差乘 g²。镜头阴影表按 R、Gr、Gb、B 读取，将表格端点对应有效区首尾样本位置，用每个颜色的完整传感器坐标双线性插值。数字变焦或特殊边界约定仍需用实拍平场复核。
5. 固定参考帧 AsShotNeutral 的倒数作为白平衡，随后使用行优先的 rgb2rgb.txt 从相机 RGB 转换到线性 sRGB。缺少该文件时仅显示白平衡后的相机 RGB，缺少 AsShotNeutral 时使用单位白平衡，两处都会发出元数据警告。原始 ColorMatrix1/2 只存档，其映射方向及所需光源适配与 rgb2rgb.txt 不同。

## 哪些证据仍需实拍

冻结场景、参考帧、窗口和观察尺度，记录影像原始文件及许可，并人工检查元数据中的 files、excluded、reference_file、frames、warnings、decoders、gain_files 和 noise_source。用同一窗口比较静态噪点、边缘残影、色偏与回退分布。真实序列无干净真值，不能把数据集已有的融合结果当作真实 PSNR 基准。滚动快门、局部闪烁、重复窗格和参考帧本身模糊都可能导致失败。

## 依据

- [Google HDR+ 数据说明及许可](https://www.hdrplusdata.org/dataset.html) 给出帧文件、历史长曝光问题、阴影表通道顺序与颜色矩阵约定。使用实际数据时应按其许可保留署名和来源。
- [Adobe Digital Negative 规范入口](https://helpx.adobe.com/camera-raw/digital-negative.html) 及 [DNG 1.6 规范镜像](https://www.paulbourke.net/dataformats/dng/dng_spec_1_6_0_0.pdf) 说明 ActiveArea、CFAPattern、BlackLevel、NoiseProfile 与校准矩阵。
- [rawpy 原始像素接口](https://letmaik.github.io/rawpy/api/rawpy.RawPy.html) 说明原始尺寸、边界和视图生命周期。此项目锁定的具体版本见 requirements.lock。
