# RecallAgent

[English](README.en.md) · [逐组结果](phase3/runs/R14/live-cases.json) · [任务集](phase3/frozen/accept.jsonl)

一个项目先用 Flask，后来换成 FastAPI，最近又换成 Django。问「上一个框架是什么」，向量搜索可能把 Flask 排在最前面。这里需要先找到对应项目的后端框架，再沿版本记录往前走一步。

RecallAgent 是一个运行在本机的命令行 Agent。它能跨会话保存事实，修改前检查工具参数，并且把每次读写的依据打印出来。

## 试着改一条记忆

在支持 AVX2 的 Windows x64 机器上，安装 [uv](https://docs.astral.sh/uv/)，从仓库根目录打开 PowerShell。准备脚本会下载并校验 MiniLM、分词器、llama.cpp 和 Qwen3-1.7B Q8，需数 GB 空间。推理走本机 CPU。

~~~powershell
uv sync --frozen --python 3.12
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py -r phase2/requirements.txt
.\phase2\prepare.ps1
.\phase1\prepare.ps1
& $py -X utf8 -m phase3.local
~~~

~~~text
/switch demo Falcon one
Remember my backend framework is Flask.
/active
/switch demo Falcon two
Update my backend framework from Flask to FastAPI.
/versions
/switch demo Falcon three
What is my current backend framework?
What was my previous backend framework?
/switch demo Other three
/active
/exit
~~~

看 `receipt` 判断是否真的写入，再用 `/versions` 核对。第二次写入成功后，新会话应能区分当前的 FastAPI 和之前的 Flask。切到空项目，`/active` 应该为空。模型可能没有调用工具，也可能传错参数。遇到这种情况可以对照 `attempts` 和回执，找出出错的那一步。

## 数据怎么保存

- [写入检查](phase3/guard.py) 从用户原话里提取允许的改动。比如提到 FastAPI，不代表允许把框架名改成 API。
- [存储](phase3/store.py) 在 SQLite 中按用户和项目保存事实版本。更新后，引用旧事实的对话轮次会被标为失效，同一项目里无关的对话可以保留。
- [读取](phase3/search.py) 综合语义、字段和关键词定位事实，再按问题选择当前值、上一版或历史记录。[Agent](phase3/agent.py) 负责调用工具和处理回执。

数据库在 `.local/phase3/recall.sqlite`。本地操作员可以自行切换身份，适用于可信的个人环境。请勿直接开放为多人服务。

## 检索命中之后，模型答对了吗？

| 实验 | 结果 | 统计范围 |
| --- | --- | --- |
| [固定数据库读取](phase3/runs/R14/retrieval.csv) | 69/87 → 87/87 | 方案 B 与 F 对比。证据必须齐全且没有多余项 |
| [同一范围内增加相似记忆](phase3/runs/R14/density.csv) | 375/423 | 方案 F，沿用严格匹配标准 |
| [错误工具参数](phase3/runs/R19/check.json) | 0/54 次变更 | 人为注入故障，检查数据库是否被改写 |
| [本地 Qwen3](phase3/runs/R14/summary.json) | 31/36 次读回答正确 | 29 组任务中，24 组端到端通过 |

21 次应当写入的操作里，模型首次生成的参数只有 10 次正确。加入校验、规范化和有限重试后完成了 17 次。遇到无法确定的改动，程序会保留原值。样本是合成的，主要覆盖开发偏好和项目事实。

## 复测

~~~powershell
& $py -X utf8 -m pytest -q tests/unit_tests tests/phase1 tests/phase2 tests/phase3
& $py -X utf8 -m phase3.trials fault D10
& $py -X utf8 -m phase3.trials script D12
& $py -X utf8 -m phase3.trials live D13
~~~

后三条按需执行，分别测试错误调用、预设调用和本机模型。每次使用新的运行编号，同时只开一个模型服务。仓库保留[冻结任务与规则](phase3/frozen)、测试依赖的合成记录和汇总表，个人数据库和模型留在本地。

## 来源

从 LangChain 的 [memory-agent](https://github.com/langchain-ai/memory-agent/tree/5f8da0882da30125ab1ad53f6f5e4c2c78a59c71) 开始，保留 [MIT 许可](LICENSE) 和 [上游示例](src/memory_agent)。本地模型接入、SQLite 版本链和工具调用校验分别位于 `phase1/`、`phase2/` 与 `phase3/`。
