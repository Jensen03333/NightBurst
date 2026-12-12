# HDR+ 实拍输入的取回与核对

## 现有项目默认离线

本机已核对 10 组连拍，共 74 张原始 DNG、74 份镜头阴影校正表、10 份颜色矩阵和 10 份时间记录。合计 168 个文件、1,249,414,681 字节，约 1.16 GiB。全部文件的长度与 MD5 均符合冻结清单，本次核对没有发起下载。

在 E 盘仓库根目录运行。若已激活项目环境，命令为 `python -m tools.fetch_hdrplus`。也可直接调用本机的独立解释器。

~~~powershell
Set-Location E:\NightBurst
$env:TEMP = 'E:\NightBurst\.local\tmp'
$env:TMP = $env:TEMP
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -B -m tools.fetch_hdrplus
~~~

默认只读取本地清单与文件。缺失或不符会以非零退出码停止，并报告第一个问题。Python 调用者使用下列接口。

~~~python
from tools.fetch_hdrplus import verify_sources

counts = verify_sources()
print(counts)
~~~

成功返回 `scenes`、`files`、`dng`、`bytes`、`downloaded` 和 `manifest_sha256`。文件不存在会抛出 FileNotFoundError，摘要或文件名不符会抛出 ValueError，其他文件访问错误保留原始异常。

## 新检出或缺文件时

只有显式使用 `--download` 才会联网，也只补取清单中缺失的对象。全量下载约 1.25 GB，不包含已有管线的成片和融合 DNG。

~~~powershell
.\.venv\Scripts\python.exe -B -m tools.fetch_hdrplus --download
~~~

- 工具先逐一核验已有文件，发现尺寸或摘要不一致、意外文件名、链接或目录联接时停止。不会覆盖或删除已有图像。其他候选连拍目录不会混入本次核对。
- 缺失对象从固定的 Google Cloud HTTPS 路径逐项读取，拒绝重定向。每次最多读取 1 MiB，边接收边核对长度和 MD5。通过后才把同目录的临时文件发布到目标位置，随后重新读取磁盘文件复核。
- 下载前已有问题的文件需要先单独留存和检查。若传输途中断，只需再次执行带 `--download` 的命令，已通过校验的对象会被跳过。并发生成的同名文件不会被覆盖。校验代码使用 Python 3.12 标准库，自动化测试用内存响应模拟网络。
- 文件完整性与算法筛帧分开。此处检查所有冻结的原始文件。时间排序、元数据兼容与最终纳入融合的帧按 [DNG 读取说明](DNG.md) 处理。

## 来源与清单结构

[Google HDR+ 官方数据说明](https://www.hdrplusdata.org/dataset.html) 列出了一次快门拍摄的连拍 RAW 及对应侧车文件。来源为公开的 `gs://hdrplusdata/20171106_subset/bursts/`，授权按该页标示的 CC BY-SA。研究引用为 Hasinoff 等人的 [Burst photography for high dynamic range and low-light imaging on mobile cameras](https://research.google/pubs/burst-photography-for-high-dynamic-range-and-low-light-imaging-on-mobile-cameras/)，2016 年。使用数据或展示衍生图像时，需保留来源与相应的署名和许可说明。

[冻结文件清单](../configs/hdrplus_sources.json) 的 `scenes` 对象以官方连拍文件夹 ID 作键。每个文件名对应 `[字节数, Base64 编码的 MD5]`，这两个值来自公开对象目录的 size 和 md5Hash。文件路径为 `data/hdrplus/<连拍 ID>/<文件名>`。下载来源、场景 ID 和文件名受清单约束。传输校验采用 Google Cloud 给出的 MD5，不依靠自行推断的文件大小。工具另外校验规范化 JSON 的 SHA-256，避免误用不同的清单。

| 连拍 ID | RAW 帧数 | 总字节数，含侧车文件 |
|---|---:|---:|
| 0127_20161107_171749_524 | 9 | 73,977,224 |
| 9bf4_20150824_210544_967 | 10 | 247,377,230 |
| 33TJ_20150817_213745_517 | 10 | 262,879,667 |
| 5066_20160504_181920_148 | 7 | 56,811,590 |
| 0919_20150906_193146_584 | 10 | 244,147,537 |
| 5066_20160504_184741_899 | 7 | 54,724,286 |
| 0155_20160923_180141_698 | 3 | 21,784,132 |
| 0043_20160825_193900_964 | 3 | 22,442,996 |
| 0543_20150918_191324_709 | 8 | 195,318,143 |
| 0006_20160727_200154_366 | 7 | 69,951,876 |

规范化方法为将全部 JSON 键按字典序排序，以英文逗号和冒号紧凑序列化，使用默认 ASCII 转义，再按 UTF-8 编码。冻结的 SHA-256 为 `541787bd74b27c1addc2f292c49faa00765af583d20682df6fa974b14edeb452`。此清单仅固定原始文件来源和内容，观察窗口及参考帧由实拍评测配置单独确定。
