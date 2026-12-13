# NightBurst 离线交付包

## 单文件预览

只想演示时，复制 `results/release/NightBurst-Preview.html` 就够了。用常规浏览器打开，保持 JavaScript 启用。单文件内嵌样式、脚本、全部 16 张演示图、逐帧读数和定量对照，无须本地服务器。数据来源和许可链接仅在主动点击后访问外部网页。实验目录在此版列出各项结论，分项报告和源码随完整 ZIP 提供。预览旁另有同名 `.sha256` 文件。

## 在另一台电脑上查看

保留同一目录中的 `NightBurst.zip` 和 `NightBurst.zip.sha256`。完整解压至有写入权限的目录，进入唯一的 `NightBurst` 文件夹，双击 [NightBurst.html](../NightBurst.html)。只打开 ZIP 内的 HTML 或单独复制首页可能使脚本和图片无法加载。浏览预先算好的结果无需 Python、Git 或网络。项目示例使用的 `E:\NightBurst` 可换成实际解压目录。

先看默认夜景街口的单帧、等权平均与 E7，再看行人鞋面失败点。首页可切换预先计算好的设置。任意坐标现场计算需要运行环境和对应数据，详见[演示与讲解](FINAL_DEMO.md)、[交付核对表](FINAL_CHECKLIST.md)和[复测方法](FINAL_REPLAY.md)。

## 核对文件

可在解压前从 ZIP 所在目录用 PowerShell 比较计算出的十六进制摘要和旁边文本中第一列的值，大小写不影响结果。

~~~powershell
Get-FileHash -LiteralPath .\NightBurst.zip -Algorithm SHA256
Get-Content -LiteralPath .\NightBurst.zip.sha256
~~~

解压后仍可在同一目录使用 Python 3.11 或更新版本的标准库逐文件核对原 ZIP。项目实际开发环境为 Python 3.12。这条命令只读 ZIP 和外部校验文件，无需安装图像处理库，也不调用 Git。

~~~powershell
python -I -S -B .\NightBurst\delivery\package.py --verify --archive .\NightBurst.zip
~~~

- 根目录的 `MANIFEST.json` 记录 `git_commit` 和清单自身以外每个文件的相对路径、未压缩字节数与 SHA-256。外部摘要覆盖 ZIP 整体，包括清单本身。输出的 `files` 和 `uncompressed_bytes` 同样不含清单自身。
- 核验器逐个读取成员，拒绝重复文件名、目录穿越、非普通文件、缺项和内容不符。它核对首页静态链接、合成及实拍预览的完整配图、九阶段报告与双帧相位实验记录，并根据第三至第九阶段各自的展示清单核对动态图片等资源。任何错误都会返回非零退出码。
- 同目录的摘要用于发现传输损坏。若需要确认来源，请另行通过可信渠道核实摘要。离线包检查不会执行算法或重新评定实拍图。

## 包含哪些资料

- 已跟踪的项目代码、启动器、模型、配置、依赖锁定文件、测试、技术说明和面试材料。保留 [HDR+ 来源清单](../configs/hdrplus_sources.json)和[数据许可说明](SOURCES.md)。手机实拍裁剪、显色和融合等改编图像源自 Hasinoff 等人的 [Google HDR+ 数据集](https://www.hdrplusdata.org/dataset.html)，按 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) 提供。
- 11 个历史离线报告、运行所需的图像、CSV 和 JSON 指标。本次展示数据位于 [results/delivery](../results/delivery/)。默认合成示例另带[线性 Bayer 数组](../results/sample_0_42/fused_linear.npy)、[元数据](../results/sample_0_42/metadata.json)和[逐帧结果](../results/sample_0_42/points.csv)。实拍页内嵌对比图，匿名九宫格保留，省去重复的九张匿名单图。
- 不含本机环境、Git 历史、缓存、原始实拍 DNG、实拍数组或大型 NPZ 中间档案。各阶段的原始实验清单仍记载未随包发送的数值档案。完整算法复现需要按 [README](../README.md) 准备环境和[实拍输入](HDRPLUS_FETCH.md)，依次重建依赖档案。只做展示直接使用首页即可。

## 在完整仓库中重新打包

在保留原始数据和历次实验存档的仓库中，按以下顺序构建。已有正确存档时可以只运行需要的步骤。

~~~powershell
Set-Location E:\NightBurst
.\run.bat test
.\run.bat -m delivery.checks --jobs 2
.\run.bat -m delivery.replay
.\run.bat -m delivery.snapshot
.\run.bat -m delivery.portal
.\run.bat -m delivery.portal --verify
~~~

- `delivery.checks` 启动九个独立核验进程，按指定并发度执行。双帧实验在项目临时目录重做，对照 CSV、报告和去掉内存峰值后的摘要。成功才写入[阶段复核记录](../results/delivery/checks.json)。该过程不会训练模型或更新历史计时。
- `delivery.replay` 独立检查原始五个工作点。`delivery.snapshot` 生成十组便利店设置与一组实拍记录，检查默认成片、RAW 和原始逐帧读数。两条命令都支持 `--verify` 只读复算。
- `delivery.portal` 核对来源、顺序、内容与测量程序指纹，生成首页数据脚本和独立预览文件。`--verify` 对照磁盘上的成品，不刷新文件。预览检查会解析 HTML、检查脚本和所有嵌入图像的哈希。Git 源码副本没有原始实拍和历轮存档时，应先按[核对表](FINAL_CHECKLIST.md)准备所需输入。

完成各阶段复核及首页生成后，提交需发布的源码、文档和页面。打包器检查已跟踪文件与 HEAD 一致，使用 `git ls-files` 枚举项目文件，从预定的结果目录另取展示资料。它不会重新下载、训练或运行图像算法。

~~~powershell
Set-Location E:\NightBurst
.\run.bat -m delivery.package
.\run.bat -m delivery.package --verify
~~~

默认输出在 `results\release\`，可通过 `--archive` 指定其他 ZIP 文件名。校验文件名为 ZIP 文件名再加 `.sha256`。构建时先在目标目录生成临时归档并读回验证，通过后替换同名成品。成员采用固定顺序、时间戳和文件权限，同一提交、输入文件字节和 Python 压缩环境下可重复得到相同归档。重新计时会影响实测记录和最终摘要。
