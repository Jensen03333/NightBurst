# NightBurst ｜ 手持夜景多帧 RAW 降噪与运动去鬼影

让相机在同一曝光下连续拍八帧。路边招牌需要尽量多的有效观测，刚从行人身后露出的背景则要拒绝错误内容。这里用一组程序生成的夜景街口，沿着每个像素追到原始读数、同色重采样、噪声方差和融合权重。

## 第十阶段 · 最终交付

**[下载单文件演示版](https://github.com/Jensen03333/NightBurst/releases/download/v1.0.0/NightBurst-Preview.html)**（9.6 MiB）　·　**[下载完整离线包](https://github.com/Jensen03333/NightBurst/releases/download/v1.0.0/NightBurst.zip)**（约 614 MiB）　·　[发行说明和 SHA-256 校验文件](https://github.com/Jensen03333/NightBurst/releases/tag/v1.0.0)

演示版下载后直接用浏览器打开。完整包解压后打开 `NightBurst/NightBurst.html`。Git 克隆和 GitHub 的「Download ZIP」只包含源码仓库，文中指向 `results/` 的离线报告和配图请在完整包中查看。

首页并排展示单帧、直接平均和 E7，可切换参与帧、门宽、倍率和逐帧贡献。「5 分钟演示」可以直接跳到暗墙、遮挡、招牌、同噪声对照和手机鞋面失败点。

| 用途 | 入口 |
|---|---|
| 在另一台电脑上快速演示 | 单独复制 `results/release/NightBurst-Preview.html`，用浏览器打开。内嵌合成图、实拍图和复测数据。 |
| 查阅全部 11 份报告与源码 | 将 `results/release/NightBurst.zip` 完整解压，打开包内的 [NightBurst.html](NightBurst.html)。旁边的 `.sha256` 可检查传输完整性。 |
| 任意点选与现场运行 | 本机双击 [NightBurst.bat](NightBurst.bat)。在新环境按下文安装依赖，实拍与历史实验另需准备数据。 |
| 检查交付与准备讲解 | [需求核对表](docs/FINAL_CHECKLIST.md) · [90 秒介绍、5 分钟演示和 10 分钟技术讲解](docs/FINAL_DEMO.md) · [复算过程](docs/FINAL_REPLAY.md) · [打包和核验](docs/FINAL_PACKAGE.md) |

演示文件来自已有结果。Git 只跟踪源码、配置、页面模板和文档，单独检出源码不会带上离线数据。完整离线包带有展示资料和默认合成样例的线性 RAW。原始手机 DNG、环境和大体积中间数组保留在本机完整仓库。

**默认方案为 E7。** 在常规合成咖啡店的八次重复中，暗墙噪声标准差比单帧低 62.64%，运动区平均绝对偏差比直接平均低 93.13%，运动区平均有效帧数为 3.85。全图 RAW PSNR 比单帧低 0.79 dB。同噪声插值比较中，E5 的运动偏差更低。手机实拍缺少干净真值，没有用这些数字评价手机画质。

## 历次实验

**第九阶段对照**　[运动边界与小目标](docs/BOUNDARY.md) 比较 E8.3、仅改边界、仅增局部搜索和 E9。街头乐手身旁的背景位移误差降低 46.81%，通过 15 / 15。迷你巡检车的主体误差降低 59.26%，但两项边缘偏差未达标，通过 13 / 15。E9 保留为实验方案，默认仍用 E7。

**第八阶段对照**　[斜向运动与亚像素配准](docs/SUBPIXEL.md) 比较原配准、仅改运动场、仅改插值及 E8.3。热气球和骑手的运动轮廓位移误差比 E8.2 分别下降 86.55% 和 85.29%，但前者边缘噪声降幅不足，后者的静态误差与同噪声偏差未达到预设要求。两景分别通过 13 / 14 和 12 / 14。手机实拍 64 个辅助帧均沿用原运动场。保留 E7 默认设置。

**第七阶段对照**　[运动边缘与孤立色点](docs/STEADY.md) 在两幅新画面中通过一幅。E8.2 相对 E8.1 的运动边缘噪声分别降低 0.91% 和 1.37%。雨巷花伞未达到预设的 1%，另换 48 组噪声后降幅仍为 0.93%。10 组手机实拍共 688 个色块未再触发检测，另有 649 个新增。默认保留 E7。

**第六阶段对照**　[六参数融合模型 E8.1](docs/COMPACT.md) 在新画面「月台快车」通过 12 项，「河灯夜航」通过 11 项。相对 E8，两景暗墙噪声分别降低 11.08% 和 12.85%，本机融合加速 5.48 倍和 5.06 倍。匹配暗墙噪声后，运动边缘偏差比 R2 低 5.76% 和 6.21%。夜航默认设置的边缘噪声比 R2 高 3.74%，超过 3% 上限，继续默认使用 E7。

**第五阶段对照**　[轻量网络 E8](docs/LEARN.md) 经过本机训练和独立重训，两个新场景均未通过全部验收。相对 R2，默认设置下运动边缘偏差降低，暗墙噪声却高约 13%。事后直接匹配暗墙噪声后，运动边缘偏差分别高 60.74% 和 60.13%。E8 保留为实验模型，默认 E7 不变。

**第四阶段对照**　[运动轮廓与融合速度](docs/CONTOUR.md) 的两组新合成场景均通过 10 项预设检查。R2 相对 R1 的轮廓噪声降低 11.91% 和 10.09%，完整融合分别快 3.53 倍和 3.35 倍。夜市场景的轮廓偏差增大 3.53%。实拍鞋面点仍有偏紫，原工作台继续默认使用 E7。

**第三阶段对照**　[R1 运动区融合实验](docs/REFINE.md) 在两个独立留出的合成场景中通过一个。相对 E7，夜班电车与雨夜书店的运动区偏差分别下降 52.68% 和 39.33%，移动暗部噪声分别下降 1.77% 和 15.89%。电车未达到 5% 的预设要求，运动轮廓处波动也在增加。保留 E7 默认设置，R1 作为可复查的实验方法。

**第二阶段实拍**　[真实手机 RAW 验证](docs/REAL.md) 覆盖 Google HDR+ 精选集的 10 组 74 帧、9 种方法。每组固定 768 × 512 窗口，支持点击像素查看逐帧贡献。另有 [双帧插值实验](docs/PHASE_SWEEP.md) 和原有合成消融。本阶段仅用本机 CPU，未训练模型。

## 最快查看

- **第九阶段**　双击 [NightBurst-Boundary.bat](NightBurst-Boundary.bat) 或打开 [离线报告](results/boundary/report.html)。在「迷你巡检车」选择「边界得失」，绿色表示位移误差下降，橙色表示上升。再切到「绝对偏差」和「同噪声 · 8 帧」。进入「手机实拍」可查看两处局部修正。
- **第八阶段**　双击 [NightBurst-Subpixel.bat](NightBurst-Subpixel.bat) 或打开 [离线工作台](results/subpixel/report.html)。在「夜班骑手」切换「位移误差」和「噪声波动」，再用「仅配准」与「仅插值」区分两个环节。点图可查新旧投影各自的读数和权重。「配准与速度」列出运动边缘方向、手机回退原因与实测耗时。
- **第七阶段**　双击 [NightBurst-Steady.bat](NightBurst-Steady.bat) 或打开 [离线工作台](results/steady/report.html)。在「雨巷花伞」切换噪声和偏差图，在「手机实拍」选择「新增色点」或「消失色点」查看变化图。打开「复测与速度」对照四批复测和同机耗时。
- **第六阶段实验**　双击 [NightBurst-Compact.bat](NightBurst-Compact.bat) 或直接打开 [离线报告](results/compact/report.html)。在「月台快车」切换 E8 和 R2，选择「同噪声 · 8 帧」对照边缘偏差。切到「河灯夜航」查看默认边缘噪声超限，再到「手机实拍」检查鞋面。训练设置与本机耗时见「训练与速度」。
- **第五阶段实验**　双击 [NightBurst-Learn.bat](NightBurst-Learn.bat) 或查阅 [离线对照](results/learn/report.html)。先看「雪夜缆车」和「鼓灯巡游」的暗墙与运动边缘，向下查看为何排序插值与直接复算方向相反。「训练记录」展示初始化对照和实测耗时。「手机实拍」可以对照鞋面与饱和高光。
- **第四阶段实验**　双击 [NightBurst-Contour.bat](NightBurst-Contour.bat)，任意点选渡轮和夜市的轮廓，检查 E7、R1、R2 的逐帧权重。切换「手机实拍」可复查鞋面与高光。直接打开 [离线报告](results/contour/report.html) 也能检查全部图像和 42 个固定观察点。
- **第三阶段实验**　双击 [NightBurst-Refine.bat](NightBurst-Refine.bat) 或直接打开 [离线总览](results/refine/report.html)。在「夜班电车」切换「移动暗部」「平均偏差图」，再比较「雨夜书店」。进入 [实拍对照](results/refine/real/report.html) 可看鞋面同一点从 E7 的 79.4% 参考权重变为 R1 的 84.4%。
- **手机实拍工作台**　双击 [NightBurst-Real.bat](NightBurst-Real.bat)，打开「暮色行人」，选「鞋面彩点」和 4×。9 帧连拍在该点的有效帧数只有 1.56，参考帧独占约 79.4% 权重。切到「棕榈与落日」点「饱和高光」，观察所有权重为何变成零。
- **只看结果**　打开 [实拍离线报告](results/real/report.html)、[逐场景统计](results/real/scene_metrics.csv) 或 [插值实验](results/phase_sweep/report.html)。90 张实拍同窗对照经单次 AI 匿名观察，无独立人工评分。实拍没有干净真值，以下 PSNR 只来自合成输入。
- **体验合成场景**　双击 **NightBurst.bat**。它在 127.0.0.1 的空闲端口运行并打开默认浏览器。关闭这个命令窗口或按 Ctrl+C 停止该服务。只有本机可以访问。
- 页面初始显示同一位置的单张参考、普通平均、E7 融合。点「行人经过」再点第 0、1 帧，观察为什么它们几乎不贡献背景。试试「暗墙」和「仅参考帧」。
- 点击页顶「合成评测」，或直接双击 [离线报告](results/pilot/report.html)。报告内嵌图片、数据和曲线，无须运行服务。
- [默认场景三图](results/sample_0_42/comparison.png) 从左到右是 E0、E2、E7。[像素明细](results/sample_0_42/points.csv) 列出三个观测点共 24 行贡献。

## 命令行

当前目录为 E 盘的 NightBurst。已建独立 .venv，底层使用这台电脑已有的 D 盘 Python 3.12。所有启动脚本将项目缓存和临时目录指向仓库内的 .local。运行环境为 Windows x64。新检出时需要 Python 3.12 和 uv，执行一次 `run.bat setup` 按 [锁定版本](requirements.lock) 安装依赖。

~~~powershell
Set-Location E:\NightBurst
.\run.bat test
.\run.bat -m tools.fetch_hdrplus
.\run.bat -m tools.verify_real
.\run.bat -m tools.real_demo --port 0 --open
~~~

第十阶段可用 `run.bat -m delivery.replay --verify` 只读复算默认五种设置，用 `run.bat -m delivery.checks --jobs 2` 核验九个阶段并重跑双帧插值实验。完整的展示页重建、压缩包生成和核验步骤见[交付说明](docs/FINAL_PACKAGE.md)。

第九阶段用 `run.bat -m boundary verify` 独立复算已保存的结果。重做实验及计时使用 `run.bat -m boundary run --jobs 2`，依赖本地手机数据和前序档案。详见 [复现说明](docs/BOUNDARY.md)。

第八阶段用 `run.bat -m subpixel verify` 核对合成投影、实拍与逐点记录。用 `run.bat -m subpixel run --jobs 2` 重建档案与计时，需保留本地手机数据和第七阶段存档。详见 [复现说明](docs/SUBPIXEL.md)。

第七阶段用 `run.bat -m steady verify` 重算主实验、复测和手机数据。用 `run.bat -m steady run --jobs 2` 重建结果和计时，要求已有前序实拍及第六阶段河灯存档。详见 [复现说明](docs/STEADY.md)。

第六阶段用 `run.bat -m compact verify` 核验存档。加 `--retrain` 可独立重训三种设置。用 `run.bat -m compact run --jobs 2` 重做实验和计时，要求已有原始实拍和前序投影。详见 [第六阶段复现说明](docs/COMPACT.md)。

第五阶段用 `run.bat -m learn verify` 核对证据，`run.bat -m learn verify --retrain` 还会重新训练并逐项比对冻结记录。仅重训需要可选的 [setup-e8.bat](setup-e8.bat)，本机已安装。用 `run.bat -m learn run --jobs 2` 重新测量所有 E8 对照，完整实拍部分需要之前的手机数据及第四阶段档案。详见 [第五阶段复现说明](docs/LEARN.md)。

第四阶段使用 `run.bat -m contour verify` 从已有记录和输入复算。全部重跑并重新计时用 `run.bat -m contour run --jobs 2`，只重建页面用 `run.bat -m contour report`。重跑需要第二、三阶段本地数据与档案，详见 [第四阶段说明](docs/CONTOUR.md)。

第三阶段从已保存的合成与实拍记录复算可用 `run.bat -m refine verify`。执行 `run.bat -m refine run --jobs 2` 会从已备好的第二阶段档案重算全部 R1 实验并核验。仅更新页面用 `run.bat -m refine report`。参阅 [运动区融合实验](docs/REFINE.md)。

现有机器已备齐离线数据。新检出时先看 [实拍取回说明](docs/HDRPLUS_FETCH.md)，显式补齐数据后执行 `run.bat -m tools.real_cases --reviewed` 和 `run.bat -m tools.real_review`。若渲染字节发生改变，请在新目录重新匿名观察，详见 [实拍复现](docs/REAL.md)。`run.bat -m tools.phase_sweep` 生成双帧实验。以下命令可分别重跑合成工作台与实验。

~~~powershell
.\run.bat export
.\run.bat evaluate
.\run.bat verify
.\run.bat demo --open
~~~

| 命令 | 作用 |
|---|---|
| test | 自动检查 Bayer、配准、误差传播、门控、DNG、浏览器接口、评测和导出 |
| export | 640 × 384、八帧、种子 42。写入 results/sample_0_42。可选 --variant 0 至 3、--seed 和 --tau |
| evaluate | 按 [pilot.json](configs/pilot.json) 重跑 320 × 192 的全部评测并生成离线报告，刷新 results/pilot |
| verify | 从已保存的数组独立重建 RAW 和有效帧数，核对图像、源码指纹、结果数量和关键指标 |
| report | 仅重建报告页面，不重跑算法 |
| demo --port 8765 | 固定端口运行本地服务。端口已被占用时可用 --port 0 --open |
| dng 输入目录 --inspect | 读取本地 payload_N*.dng，导出匿名盲评组，打开可取样的真实窗口。具体参数见 [DNG 说明](docs/DNG.md) |

合成样例同名重跑会刷新生成结果。使用自定义配置前请留存要比较的旧版报告。真实 DNG 同名结果会自动加序号。仓库不会将本地 DNG、环境、缓存或批量评测文件提交至版本库。

## 合成实验的结论与证据

常规咖啡店变体，320 × 192，参考索引 3，8 次独立噪声，工作点 τ = 1。比较时固定场景和显色。σ 与偏差均为去黑电平后的归一化线性值。

| 方法 | 暗墙噪声 σ | 运动区绝对偏差 | 线性 PSNR | 显色亮度 SSIM |
|---|---:|---:|---:|---:|
| E0 单张 | 0.003535 | 0.001729 | 44.32 dB | 0.9626 |
| E1 同色空间降噪 | 0.001768 | 0.001602 | 45.83 dB | 0.9833 |
| E2 直接平均 | 0.001258 | 0.053091 | 27.32 dB | 0.9142 |
| E5 固定阈值 | 0.000978 | 0.004599 | 43.57 dB | 0.9843 |
| E6 噪声归一化 | 0.001321 | 0.004090 | 43.33 dB | 0.9872 |
| E7 加正反向一致性 | 0.001321 | 0.003649 | 43.52 dB | 0.9873 |

**观察**　E7 的静态噪声比 E0 低 62.6%，运动偏差比 E2 低 93.1%。两个百分比的基线不同。E7 的 RAW PSNR 比 E0 低 0.79 dB。细节损失和残余配准误差仍需处理。

**更严格的比较**　在本组四条曲线的共同范围内，取 σ = 0.001079 插值，运动偏差从低到高为 E1、E5、E7、E6。E7 改善了 E6，在这个工作点没有超过单帧空间滤波或固定阈值。不能据此宣称多帧方案全面占优。四个变体共享场景骨架，不能拿它们计算独立实拍场景的置信区间。

## 目录与阅读顺序

1. [系统图、最小设计、像素手算、空白表格及故障假设](docs/DESIGN.md)
2. [线性街景、噪声、奇偶相位与显色](docs/SENSOR.md)
3. [配准、平方系数方差传播和 E0–E7](docs/FUSION.md)
4. [真实 DNG 输入、曝光筛选与限制](docs/DNG.md)
5. [实验控制、计时与结论边界](docs/EVALUATION.md)
6. [交互工作台使用方法](docs/DEMO.md) 和 [面试材料](docs/INTERVIEW.md)
7. [实拍实验、失败定位与复核](docs/REAL.md) 和 [亚像素重采样](docs/PHASE_SWEEP.md)
8. [第三阶段 R1 与参考帧噪声](docs/REFINE.md) 和 [第四阶段 R2 与轮廓噪声](docs/CONTOUR.md)
9. [第五阶段轻量网络、同噪声直接比较与失败分析](docs/LEARN.md)
10. [第六阶段紧凑融合、直接匹配和训练对照](docs/COMPACT.md) 与 [实拍复核](docs/COMPACT_PHONE.md)
11. [第七阶段运动边缘与孤立色点](docs/STEADY.md)、[实拍判据](docs/STEADY_PHONE.md) 与 [追加噪声复测](docs/STEADY_REPEAT.md)
12. [第八阶段斜向运动与重采样](docs/SUBPIXEL.md)、[方法和方差公式](docs/SUBPIXEL_METHOD.md)、[实拍触发诊断](docs/SUBPIXEL_PEAKS.md) 与 [计时说明](docs/SUBPIXEL_SPEED.md)
13. [第九阶段运动边界与小目标](docs/BOUNDARY.md)、[算法](docs/BOUNDARY_METHOD.md)、[独立审计](docs/BOUNDARY_BENCHMARK.md) 和 [实拍复核](docs/BOUNDARY_PHONE.md)
14. [最终交付清单](docs/FINAL_CHECKLIST.md)、[复测](docs/FINAL_REPLAY.md)、[打包](docs/FINAL_PACKAGE.md)与[现场讲稿](docs/FINAL_DEMO.md)
15. [资料、数据与许可](docs/SOURCES.md) 和 [项目状态与代码复查](PROJECT_STATE.md)

核心实现位于 nightburst。scene 与 synthetic 生成观测并隔离真值，sensor 和 pipeline 负责线性化与显色，align 和 fusion 实现几何与权重，dng 读取外部输入，experiment、metrics、export 和 report 生成证据。web 与 demo 只对本机提供只读查询。
