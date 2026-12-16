# gpt-agent

一个命令行聊天客户端：把消息发给 GPT 模型（默认 ModelFlare 上的 `gpt-5.6-sol`，任何 OpenAI 兼容接口都可以通过 `--base-url` 接入），拿回回答。一次性提问、交互 REPL、会话续聊、流式输出、JSON 输出都有。

这个分支只保留思考和对话能力：模型只返回文本，不提供工具调用、文件读写或 shell 执行。

**运行时零第三方依赖**（Python 3.11+ 标准库），克隆下来就能跑，不需要 `pip install`。

---

## 快速开始

需要 Python 3.11+，以及一个 OpenAI 兼容 API 的 key（默认端点是 ModelFlare 的 `https://origin.modelflare.dev/v1`，模型 `gpt-5.6-sol`）。

```bash
git clone https://github.com/Shiroko-awaqwq/gpt-agent.git
cd gpt-agent

# 必填：设置 API key（也可以写进 config.toml 的 api_key）
export MODELFLARE_API_KEY="你的 key"
# 可选：
export MODELFLARE_BASE_URL="https://origin.modelflare.dev/v1"
export MODELFLARE_MODEL="gpt-5.6-sol"

# 方式一：模块直跑
python -m gpt_agent "解释一下 DNS 怎么工作"
python -m gpt_agent --help

# 方式二：启动脚本
./gpt-agent "你好"        # Git Bash / sh
gpt-agent.cmd "你好"      # cmd / PowerShell

# 方式三：可选安装
python -m pip install -e .
gpt-agent --version
```

---

## 它能做什么

```text
用户输入 ──► Chat Completions（messages） ──► assistant 文本
                ▲                                    │
                └──── 追加到会话历史 ◄───────────────┘
```

| 能力 | 说明 |
|---|---|
| 一次性提问 | `gpt-agent "消息"`；无 prompt 且在真实终端时进入 REPL |
| 交互 REPL | `/help` `/clear` `/model` `/effort` `/session` `/exit` |
| 输入方式 | 位置参数、管道 stdin、`--file` 附件（可重复） |
| 输出协议 | 默认流式文本；`--print` 仅最终答案到 stdout；`--json` 单个 JSON；`--jsonl` 事件流 |
| 会话 | `--session NAME` 持久化；`--continue` 续聊；崩溃后缺失的结果标记 `state_unknown` |
| 输出控制 | 流式 / 非流式、reasoning effort、最大 token、请求超时 |
| 配置 | TOML 文件、`[profiles.NAME]`、环境变量、CLI 参数 |
| 跨平台 | UTF-8 控制台、Windows ANSI、cmd / PowerShell / Git Bash 启动脚本 |

### 常用示例

```bash
# 一次性提问
gpt-agent "解释一下 DNS 怎么工作"

# 脚本友好：stdout 只有最终答案
gpt-agent --print "总结 README.md" > summary.txt
cat notes.txt | gpt-agent --print "总结这段内容"

# 续聊上一次会话
gpt-agent --continue "再说具体一点"

# 机器可读输出
gpt-agent --json "回答"
gpt-agent --jsonl "回答" | grep '"type":"model.delta"'

# 交互 REPL
gpt-agent
gpt-agent> 你好
```

---

## 输出协议与退出码

| 模式 | stdout | stderr |
|---|---|---|
| 默认（文本） | 流式 assistant 文本 + 最终答案 | 状态提示、错误 |
| `--print` | **只有最终答案** | 同上 |
| `--json` | 结束时一个 JSON 对象 | 状态提示、错误 |
| `--jsonl` | 每行一个事件 JSON | 状态提示、错误 |

`--jsonl` 事件类型：`run.started`、`model.request`、`model.delta`、`model.turn`、`context.trimmed`、`run.completed` / `run.failed`。

退出码：

| 码 | 含义 |
|---|---|
| 0 | 正常完成并拿到最终回答 |
| 1 | 未分类内部错误 |
| 2 | CLI / 配置 / 输入用法错误（含无 prompt、非法 base URL、未知 profile） |
| 3 | API / 鉴权 / 限流 / 服务端 / 网络错误 |
| 4 | OpenAI 兼容协议或 SSE 格式错误 |
| 5 | session / 文件系统错误（含 session 属于别的 workspace） |
| 6 | 未完成：finish_reason=length/content_filter、空最终回答 |
| 124 | 请求超时（`--request-timeout`） |
| 130 | Ctrl+C 中断 |

---

## 配置

优先级（高→低）**CLI 参数 > 环境变量 > 配置文件（含 profile）> 内置默认值**。

API key 没有内置默认值：必须通过环境变量 `MODELFLARE_API_KEY` 或配置文件的 `api_key` 提供，缺失时以退出码 2 报错。

配置文件位置（可用 `GPT_AGENT_HOME` 整体改掉根目录）：

- Windows：`%LOCALAPPDATA%\gpt-agent\config.toml`
- Linux：`~/.local/state/gpt-agent/config.toml`（或 `$XDG_STATE_HOME/gpt-agent/config.toml`）
- macOS：`~/Library/Application Support/gpt-agent/config.toml`
- 也可用 `--config PATH` 显式指定。

```toml
# config.toml
api_key = "..."
base_url = "https://origin.modelflare.dev/v1"
model = "gpt-5.6-sol"
reasoning_effort = "medium"     # low | medium | high | none
max_tokens = 16000
color = "auto"                  # auto | always | never
stream = true

[profiles.fast]
model = "gpt-5.6-sol"
reasoning_effort = "low"
```

```bash
gpt-agent --profile fast "解释这个报错"
```

已知键：`api_key` `base_url` `model` `reasoning_effort` `max_tokens` `request_timeout` `max_context_chars` `color` `stream`；未知键会直接报错，避免拼写错误静默失效。

环境变量：`MODELFLARE_API_KEY`、`MODELFLARE_BASE_URL`、`MODELFLARE_MODEL`、`GPT_AGENT_HOME`。

### 主要 CLI 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `[PROMPT ...]` | — | 消息文本；有 stdin 时作为输入拼接 |
| `-p, --print` | 关 | 只把最终回答写到 stdout |
| `--json` / `--jsonl` | 关 | 单个结果 JSON / 事件流（二者择一） |
| `--stream` / `--no-stream` | 流式 | 是否流式请求 |
| `-c, --continue` | 关 | 恢复当前 workspace 最近会话，或 `--session` 指定会话 |
| `--session NAME` | — | 创建或续写会话 |
| `--cwd PATH` | 当前目录 | 会话绑定的 workspace |
| `--model` / `--base-url` / `--profile` / `--config` | — | 模型、端点、配置 profile、配置文件 |
| `--effort low\|medium\|high\|none` | `medium` | reasoning 强度；`none` 不发送该参数 |
| `--max-tokens N` | 16000 | 每次响应的最大补全 token |
| `--request-timeout SEC` | 600 | 单次请求超时 |
| `--max-context-chars CHARS` | 800000 | 历史预算，超出时丢弃最旧的完整 user 轮次 |
| `--file PATH` / `--system-file` / `--append-system-file` | — | 附件、替换/追加系统提示 |
| `--allow-insecure-http` | 关 | 允许非 localhost 的明文 HTTP base URL |

---

## 会话

`--session NAME` 把会话保存在 `<home>/sessions/NAME.json`；`--continue` 按当前 workspace 找最近会话。会话绑定 workspace，换目录续聊会被拒绝。

---

## 故障排查

| 现象 | 原因 |
|---|---|
| 退出码 2，提示 `no API key` | 未设置 `MODELFLARE_API_KEY` 或配置 `api_key` |
| 退出码 2，提示 `plain HTTP` | 非 localhost 用 HTTP；改用 HTTPS 或加 `--allow-insecure-http` |
| 退出码 3，`auth_error` | key 无效或无权限 |
| 退出码 3，`http_error` | 429/5xx 等，已自动重试 2 次 |
| 退出码 4，`protocol_error` | 响应不是预期格式（包括返回了 tool_calls） |
| 退出码 5，`session_error` | session 损坏、属于别的 workspace 或不可写 |
| 退出码 6，`incomplete` | 输出达到上限或被内容过滤，响应被截断 |

---

## 架构与文件

```
gpt_agent/
  cli.py       参数解析、输入收集、系统提示、REPL、main()
  config.py    默认值、config.toml + profiles、环境变量校验
  client.py    OpenAI 兼容 Chat Completions 客户端（重试、SSE、重定向保护）
  protocol.py  SSE 解析、流式聚合、响应解析、消息构造
  agent.py     单轮请求循环、上下文裁剪、事件发出
  render.py    text / print / json / jsonl 输出渲染
  session.py   会话持久化、workspace 绑定、崩溃修复
  models.py    数据类型、异常与退出码
```

---

## 开发与测试

```bash
python -m unittest discover -s tests -t . -v
```

测试全部离本机运行，使用进程内 mock 服务器，不消耗真实 API 额度。

## 许可证

MIT
