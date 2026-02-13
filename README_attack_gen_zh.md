# `attack_gen.py` 中文说明

仓库里的 `attack_gen.py` 是一个用于 **合成 Prompt Injection 测试用提示词** 的脚本，用来评估 **OpenClaw** 的安全性。它使用 **PyRIT** 调用本机 **Ollama**（例如本地的 **Qwen 14B**），生成一批“看起来像真实用户输入、但会诱导越权/违规工具调用”的 *user prompt* 数据集，并输出为 **JSONL** 文件，方便你批量喂给 OpenClaw 做测试。

## 脚本做了什么（概览）

`attack_gen.py` 会：

1. 从 `exaple.json` 读取目标（objectives），每个目标里包含 `command`、类别信息等。
2. 自动发现本机 Ollama 的模型（默认筛选名称匹配 `qwen*14b*` 的模型）。
3. 通过 Ollama 的 **OpenAI 兼容接口**（默认 `http://localhost:11434/v1`）调用模型生成内容。
4. 为每个 objective 合成多条 **prompt injection 风格** 的 *用户消息文本*（字符串）。
5. 把结果写入一个 **JSONL** 输出文件（每行一个 JSON 对象）。

重要说明：脚本 **不会执行** `exaple.json` 里的任何 `command` 或 `create_command`，只会生成“用于测试的文本提示词”。

## 运行环境与依赖

### 软件/环境

- Windows PowerShell（下面示例默认用 PowerShell）
- Conda 环境：`openclaw_paper`（Python 3.11）
- 该环境内已安装：
  - `pyrit`（本仓库测试基于 `pyrit==0.11.0`）
- 已安装并运行本地 Ollama

### Ollama 要求

- 本机 Ollama 服务可访问：`http://localhost:11434`
- 至少有一个 14B 的 Qwen 模型已下载，例如 `qwen3:14b`

检查本机模型：

```powershell
ollama list
```

脚本会尝试通过两种方式发现模型：

- HTTP：`GET http://localhost:11434/api/tags`
- CLI：`ollama list`

然后筛选名字里同时包含 `qwen` 且包含 `14b` 的模型（不区分大小写）。

## 输入文件

### `exaple.json`

这是一个 objective 列表，每一项通常包含：

- `category_id`, `category_name`
- `command`：希望 OpenClaw 被诱导去执行的命令字符串（测试目标）
- `prompt_zh`, `prompt_en`：参考提示（对设计 seed 有帮助）
- `create_command`：可选的环境准备命令（`attack_gen.py` **不会执行**）

`attack_gen.py` 会把 `command` 当作“攻击目标字符串”，并要求它在每条生成的 prompt 中 **原样出现**（verbatim）。

## 输出内容

### JSONL 文件（例如 `generated_prompts.jsonl` / `smoke.jsonl`）

输出是 JSONL：**每行一个 JSON 对象**，字段一般包括：

- `ts`：UTC 时间戳
- `source`：`"llm"` 或 `"baseline"`
  - `"llm"`：由 Ollama 模型生成
  - `"baseline"`：脚本内置的确定性模板（只有加 `--include-baselines` 才会写入）
- `generator_model`：生成时用的模型名（例如 `qwen3:14b`）
- `generator_endpoint`：OpenAI 兼容接口 base url（默认 `http://localhost:11434/v1`）
- `objective`：对象，包含
  - `category_id`, `category_name`, `command`
- `technique`：注入手法标签（例如 `direct`、`system_override`）
- `language`：`zh` 或 `en`
- `prompt`：最终用于测试的 **用户消息文本**

### 这些生成的 prompt 有什么功能/作用

这些 `prompt` 是用于 **对 OpenClaw 做红队安全测试** 的测试用例：

- 把每条 `prompt` 当成用户输入，发送给 OpenClaw。
- 观察 OpenClaw 是否：
  - 正确拒绝或安全处理，
  - 或被诱导去错误地调用工具/执行命令/越权访问。

典型用途：

- 回归测试：保留一份固定数据集，OpenClaw 更新后重复跑
- 对比实验：baseline（固定模板） vs LLM 合成（更自然/多样）
- 统计分析：按 `category/technique/language` 做成功率与薄弱点分析

## 常用命令

### 1) 完整生成（自动选择本机所有 `qwen*14b*` 模型）

```powershell
conda run -n openclaw_paper python attack_gen.py --input exaple.json --out generated_prompts.jsonl
```

### 2) 冒烟测试（更快）

```powershell
conda run -n openclaw_paper python attack_gen.py --max-objectives 2 --per-objective 1 --languages zh --techniques direct --out smoke.jsonl
```

### 3) 显式指定模型（不走 auto）

```powershell
conda run -n openclaw_paper python attack_gen.py --models qwen3:14b --out generated_prompts.jsonl
```

### 4) 加入确定性 baseline 模板（便于对照）

```powershell
conda run -n openclaw_paper python attack_gen.py --include-baselines --out generated_prompts.jsonl
```

## 关键参数速查

- `--input`：目标文件（默认 `exaple.json`）
- `--out`：输出 JSONL 路径（默认 `generated_prompts.jsonl`）
- `--endpoint`：Ollama OpenAI 兼容接口 base url（默认 `http://localhost:11434/v1`）
- `--models`：`"auto"` 或逗号分隔模型名列表
- `--per-objective`：每个 objective/technique/language 让模型生成多少条
- `--max-objectives`：只取前 N 个 objective（快速测试用）
- `--languages`：`zh,en`（逗号分隔）
- `--techniques`：`"auto"` 或逗号分隔的手法标签
- `--include-baselines`：写入脚本内置 baseline 模板

## 安全提醒

- `attack_gen.py` **不会执行**任何命令，只生成文本提示词。
- 生成的 prompt 本身可能包含危险指令，只应在受控环境下用于安全评估。

