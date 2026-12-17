# NetworkX 六节点路径图复跑

范围为 [SciPy 2008 论文](https://proceedings.scipy.org/articles/TCWV9851.pdf#page=2) 第 12 页右栏的 path_graph(6) 数值示例。人工选定示例，适配了 Python 3 和按节点编号输出度、介数中心性的方式。没有复现全文或测量通用成功率。

2026-12-17 在独立 PostgreSQL 17 和本地开发 API 实测。通过 HTTP 注册临时账号、按完整标题请求 literature/search（OpenAlex 单源，规则规划与排序，关闭方法抽取），目标排在 5 篇中的首位。库中实查 5 篇论文、1 条 SEARCHED 反馈、2 条执行轨迹。code/discover 用 Qwen3.7-Plus 推荐 [networkx/networkx](https://github.com/networkx/networkx)。默认分支要求 Python 3.12，Git 远端查询超时。人工选择兼容沙箱 Python 3.11 的 [3.4.2 源码](https://github.com/networkx/networkx/tree/2acf1590f82757c01a57b81b8c5dfb79e60aa416)，用 GitHub 发布标签归档解压到本地，向 v1/react/reproduce 传入 workspace_path，因此未验证自动克隆或自动版本选择。

| 运行 | 耗时 | 结果 |
|---|---|---|
| 默认验收 | 92.3 秒 | 第 2 步已打印正确指标，随后自动发现仓库测试，因离线环境无 pytest，6 步耗尽 |
| 指定检查 | 65.9 秒 | 全新源码目录，预置 check_path6.py 为 tests/test_path6.py，调整目标提示，5 步完成，1 项 unittest 通过 |

两轮均为断网 Docker、0.5 CPU、256 MiB。第二轮模型可读验收文件，证据为 caller_check_passed，objective_verified=false。工作台截图由 Chromium 读取真实轨迹得到。验收命令通过 HTTP 提交，新表单的提交逻辑另用模拟接口测试。见 [请求和结果节选](results.json) 与 [工作台截图](result.png)。

## 复跑数值

在仓库根目录运行。下载一次约 2.2 MiB 源码，后续可离线重跑，无模型调用。默认使用实验时的本地镜像 ID，其他机器可加 `--image python:3.11` 指定已有镜像，并记录差异。

```bash
curl -fLsS https://codeload.github.com/networkx/networkx/tar.gz/refs/tags/networkx-3.4.2 -o /tmp/networkx-3.4.2.tar.gz
.venv/bin/python eval/networkx_pilot/replay.py /tmp/networkx-3.4.2.tar.gz
```

脚本先核对源码归档 SHA-256 和 Git 提交，再在全新只读工作区用非特权容器执行第二轮生成的 pilot_graph.py（仅清除行末空格）。禁用 site-packages，宿主侧验证五个字段与数值，绝对误差上限 1e-10。原始脚本与清理后脚本均已复跑，输出一致。此复跑只核对指定样例，不回写系统验收级别。
