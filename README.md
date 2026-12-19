# gpt-agent

一个可以在命令行里**调用 AI、并让 AI 调用本地工具**的完整 CLI agent：模型（默认是 ModelFlare 上的 `gpt-5.6-sol`，任何 OpenAI 兼容接口都可通过 `--base-url` 接入）在一个任务循环里读取/搜索/修改工作区文件、运行 shell 命令，直到把任务做完，最后给出结论。

可以理解为"迷你版 Claude Code / Codex CLI"：一次性任务、交互 REPL、会话续聊、审批提示、diff 预览、流式输出、JSON 输出都有。
**运行时零第三方依赖**（Python 3.11+ 标准库），克隆下来就能跑，不需要 `pip install`。

> 最初脱胎于一个只负责"问 GPT 一个问题"的单次调用脚本；现在是一个带工具循环、审批和会话的 agent。

---

## 快速开始

需要 Python 3.11+，以及一个 OpenAI 兼容 API 的 key（默认端点是 ModelFlare 的 `https://origin.modelflare.dev/v1`，模型 `gpt-5.6-sol`；其他兼容端点用 `--base-url` 或环境变量切换）。

```bash
git clone https://github.com/Shiroko-awaqwq/gpt-agent.git
cd gpt-agent

# 必填：设置 API key（也可以写进 config.toml 的 api_key）
export MODELFLARE_API_KEY="你的 key"            # PowerShell: $env:MODELFLARE_API_KEY="你的 key"
# 可选：
export MODELFLARE_BASE_URL="https://origin.modelflare.dev/v1"
export MODELFLARE_MODEL="gpt-5.6-sol"

# 方式一：模块直跑（不需要安装）
python -m gpt_agent "看看这个目录里有什么，并总结 README"
python -m gpt_agent --help

# 方式二：启动脚本（不改变调用者当前目录）
./gpt-agent "任务"        # Git Bash / sh
gpt-agent.cmd "任务"      # cmd / PowerShell

# 方式三：可选安装（需要 setuptools 构建，仅安装时用），装好后可以直接用 `gpt-agent`
python -m pip install -e .
gpt-agent --version
```

下文示例里的 `gpt-agent` 命令等价于 `python -m gpt_agent`（未安装时用后者或 `./gpt-agent`）。

---

## 它能做什么

```text
用户输入 ──► Chat Completions（带 tools） ──► assistant 文本 + tool_calls
                ▲                                      │
                └──── tool 消息回传 ◄── 本地工具执行（审批/预览/diff/shell）
```

| 能力 | 说明 |
|---|---|
| 一次性任务 | `gpt-agent "任务"`；无 prompt 且在真实终端时进入 REPL |
| 交互 REPL | `/help` `/clear` `/model` `/effort` `/session` `/tools` `/exit` |
| 输入方式 | 位置参数、管道 stdin、`--file` 附件（可重复） |
| 输出协议 | 默认流式文本；`--print` 仅最终答案到 stdout；`--json` 单个 JSON；`--jsonl` 事件流 |
| 工具调用 | 6 个工具：`list_dir` `read_file` `write_file` `edit_file` `search_text` `run_shell` |
| 审批 | 写文件/改文件/shell 默认询问 `[y]es / [N]o / [a]lways / [q]uit`，写操作先展示 diff、shell 先展示完整命令与 cwd |
| 安全边界 | 文件工具限制在 workspace 内（解析符号链接/junction 后检查）；`run_shell` 明确无沙箱 |
| 会话 | `--session NAME` 持久化、`--continue` 续聊；崩溃恢复不会重放未知状态的工具调用 |
| 上下文编辑 | `gpt-agent context ...` 纯 JSON 查看/插入/替换/删除消息、改系统提示、批量原子修改，校验 transcript 结构 |
| 委托与复用 | `--tools delegated` 把写操作/shell 交回主 agent；`--drive` 常驻 JSON 行协议；`AgentDriver` Python 封装 |
| Windows 适配 | UTF-8 控制台、Windows ANSI、cmd / PowerShell / Git Bash 可选、超时杀进程树、NUL `isatty` 怪癖处理 |
| 健壮性 | 流式 tool_calls 分片拼装、严格参数校验、超长输出 head+tail 截断、循环检测、流式/响应字节上限 |
| 测试 | 366 个 stdlib unittest，全部走本地 mock 服务器，不消耗真实 API 额度 |

### 常用示例

```bash
# 一次性任务（默认流式显示，工具日志在 stderr）
gpt-agent "修复 tests/ 里失败的测试"

# 管道 / 脚本友好：stdout 只有最终答案
gpt-agent --print "总结 README.md" > summary.txt
git diff | gpt-agent --print "审查这个 diff 里的 bug"

# 全自动（跳过审批），改代码跑测试
gpt-agent --yes --session demo "把 src/app.py 里的函数重命名并跑测试"

# 续聊上一次会话（按当前 workspace 找最近的会话）
gpt-agent --continue "现在把失败的测试修掉"

# 只读模式（适合 code review）
gpt-agent --tools readonly "找一下这个仓库里哪里处理了鉴权"

# 机器可读输出
gpt-agent --json "运行测试并汇报结果"
gpt-agent --jsonl "列一下文件" | grep '"type":"tool.call"'

# 交互 REPL
gpt-agent
gpt-agent> 帮我把 README 里的错别字找出来
```

REPL 里输入以 `/` 开头的命令：`/help`、`/exit`、`/quit`、`/clear`、`/model [NAME]`、`/effort [low|medium|high|none]`、`/session`、`/tools`。

---

## 工具归属：本地 / 交回主 agent

每个工具调用有一个 owner：`local`（gpt-agent 自己执行）、`delegate`（交回驱动它的主 agent 执行）、`deny`（拒绝，也不出现在给模型的工具列表里）。

| `--tools` 模式 | 只读工具 | 有副作用的工具 |
|---|---|---|
| `all`（默认，与旧版一致） | local | local（走审批） |
| `readonly` | local | deny |
| `none` | deny | deny |
| `delegated` | local | delegate |
| `delegate` | delegate | delegate |

按工具名单独覆盖：`--tool-owner run_shell=delegate` 或 config.toml 里的 `[tool_owners]`（profile 里写 `[profiles.NAME.tool_owners]` 也行）。

还可以用 `--custom-tools tools.json`（或 config 的 `custom_tools = "path"`）定义只存在于主 agent 一侧的工具：JSON 数组，每项 `{name, description, parameters, read_only?}`。它们不能本地执行，owner 固定为 `delegate`（可改成 `deny`，不能改成 `local`），默认不出现、只在配置里注入，也会正常发给模型和主 agent。

REPL 里同样能接委托：挂起时会把每个调用的参数和 preview 打印出来，下一行输入 `{"c1": {"ok": true}}` 这类 JSON 继续，或者输入 `skip` 记 `delegate_no_result`。

挂起时本轮以退出码 `7` 结束，`--jsonl` 最后一行是 `run.delegated`，里面每个 pending 调用带 `id`、`name`、`arguments_json`、`target`、`preview`（写文件是 unified diff，shell 是完整命令与 cwd）、`owner`、`reason` 和可选的 `validation_error`。主 agent 看到请求后可以原样执行、把命令里的占位符补全、返回脱敏/伪造的结果，或者返回 `{"ok": false, "error": {...}}` 拒绝；返回值就是模型收到的 `tool` 消息内容。

两种交回结果的方式：

```bash
# 常驻：stdout 是事件流，stdin 吃 driver 消息
gpt-agent --tools delegated --session s --drive "任务"
#   {"type":"tool_results","results":{"c1": {"ok":true}}}
#   {"type":"prompt","text":"下一轮"}
#   {"type":"cancel"}

# 一轮一进程
gpt-agent --tools delegated --session s --jsonl "任务"      # 退出码 7 + run.delegated
gpt-agent --tools delegated --session s --continue --drive --tool-results results.json
```

Python 调用方可以直接用 `gpt_agent.driver.AgentDriver`，它排空 stderr、按顺序读写、带超时，避免父子互相等。挂起的调用记在 session 的 `pending_tool_calls` 里：进程被关掉时记为 `state_unknown`，不重试；`--continue` 重启时会先重新发 `run.delegated` 等结果。细节见 [agent.md](agent.md)。

输出协议新增事件 `tool.delegate`、`run.delegated`、`run.incomplete`、`run.cancelled`、`driver.error`；退出码新增 `7`（本轮以委托挂起结束）。


## 工具

| 工具 | 只读 | 审批 | 行为要点 |
|---|---|---|---|
| `list_dir(path=".")` | ✓ | 否 | 非递归列目录；目录名带 `/`、文件带大小；受输出预算限制（上限 1000 项） |
| `read_file(path, start_line=1, max_lines?)` | ✓ | 否 | 行号 + tab 前缀；可分段读；拒绝二进制；受 `max_tool_output` 限制 |
| `write_file(path, content)` | ✗ | 是 | 新建或整文件覆盖；覆盖前展示 unified diff；保留原文件编码/换行；原子写 |
| `edit_file(path, old_text, new_text, expected_replacements=1)` | ✗ | 是 | 精确子串替换；匹配数必须等于 `expected_replacements`，否则不改文件；保留 UTF-8/UTF-8 BOM/UTF-16 BOM/GB18030 与 CRLF；原子写 |
| `search_text(pattern, path=".", glob?, ignore_case=false, max_results=100)` | ✓ | 否 | Python 正则逐行搜索；跳过 `.git` `node_modules` `__pycache__` `.venv` 等、二进制、>1MB 文件、指向 workspace 外的符号链接 |
| `run_shell(command, timeout?)` | ✗ | 是 | 通过选定 shell 在 workspace 执行；stdin 关闭；超时杀整个进程树；stdout/stderr head+tail 截断；子进程环境剔除 `MODELFLARE_API_KEY` |

- 参数是严格 JSON：拒绝 `NaN`/`Infinity`/重复 key，按 schema 校验必填/类型/范围/多余字段；错误会作为结构化 tool 结果回传给模型让它自己修正。
- 工具结果统一是 JSON 字符串：成功 `{"ok":true,...}`，失败 `{"ok":false,"error":{"code":"...","message":"..."}}`。
- 错误码包括：`invalid_json`、`invalid_arguments`、`unknown_tool`、`tool_not_allowed`、`approval_denied`、`workspace_error`、`tool_error`、`loop_detected`、`max_tool_calls`、`incomplete_response`、`state_unknown`。
- 一轮里模型给出多个 tool_calls 时**按顺序依次执行**（不并行），全部回传后才请求下一次模型响应。

---

## 让 agent 编辑上下文

`context` 子命令纯 JSON 输出（成功/失败都是 `{"ok": ...}`），给 agent 脚本直接消费，不面向人：

```bash
gpt-agent context list --session work [--full] [--start N --end M]
gpt-agent context show --session work --index 2
gpt-agent context set-content --session work --index 2 --content '…' | --content-file f | --content-stdin
gpt-agent context insert --session work --index 1 --role user --content '…' | --message-file m.json
gpt-agent context replace --session work --index 1 --role assistant --content '…'
gpt-agent context delete --session work --index 2 | --start 3 --end 5
gpt-agent context clear --session work
gpt-agent context system --session work --content '…' | --clear
gpt-agent context apply --session work --ops-file ops.json    # 原子批处理
gpt-agent context insert --session new --create --index 0 --role user --content '…'
```

修改前会校验 transcript 结构（tool_calls 和对应 tool 消息必须配对，挂起的调用除外），失败时原文件不动；写入使 `revision` 加一，可加 `--expect-revision N` 防并发覆盖。`system` 写入会话级提示覆盖，运行时会替代默认系统提示（显式 `--system-file` 优先）。`--drive` 模式下还可在 stdin 发 `{"type": "context", "op": "...", "args": {...}}`（或 `ops` 批量、`req` 配对）实时改正在运行的上下文，回应 `context.result` 事件；`AgentDriver.context()` / `context_ops()` 已封装。细节见 [agent.md](agent.md)。

## 列出会话

`gpt-agent sessions` 同样是纯 JSON：列出已保存会话（按 `updated_at` 倒序），方便 agent 先发现名字再用 `context` / `--continue`：

```bash
gpt-agent sessions                          # {"ok":true,"count":2,"sessions":[...]}
gpt-agent sessions --workspace /path/to/ws  # 只列绑定到该 workspace 的
gpt-agent sessions --session demo           # 单个会话详情
```

每项含 `session` `workspace` `model` `revision` `messages` `pending_tool_calls` `system_prompt`（是否有会话级覆盖）`created_at` `updated_at`。

## 能力发现

`gpt-agent capabilities` 给外部 agent 列出可用工具及其 owner，纯 JSON：

```bash
gpt-agent capabilities                       # 当前配置下的工具、owner、是否可见
gpt-agent capabilities --tools delegated     # 指定模式
gpt-agent capabilities --tool-owner run_shell=delegate --schema
gpt-agent capabilities --custom-tools tools.json --schema
```

输出 `{"ok":true,"mode":"...","workspace":"...","tools":[{"name","owner","visible","read_only","reason", ...}]}`，加 `--schema` 时附 `description` 和 `parameters`。不需要 API key。

## agent 间协同：`serve` 与 `delegate_task`

反向层：让别的 agent 把任务交给 gpt-agent，或者让 gpt-agent 把子任务交给别的 agent。

**`gpt-agent serve`**：JSON 行任务服务器。启动时输出一行 `ready`，之后 stdin 收任务消息、stdout 回协议消息（进度事件包在 `{"type":"event","task":...}` 里，不会混进裸事件）：

```json
{"type":"ready","protocol":1,"pid":123,"workspace":"/w","tools":[...],"collaborators":[],"delegation_depth":0,"max_delegation_depth":2}
{"type":"task","id":"t1","task":"把 tests 修好","session":"optional"}
```

结果是一次性的 `{"type":"result","id":"t1","ok":true,"status":"completed","answer":"..."}`。若这轮里有挂起的委托调用（`--tools delegated` 等），先回 `{"type":"delegated","id":"t1","pending_tool_calls":[...]}`，调用方用 `{"type":"tool_results","id":"t1","results":{...}}` 回答，或者 `{"type":"cancel","id":"t1"}` 中止；调用方直接关 stdin 就记 `state_unknown`。`{"type":"list"}` 返回 `info`，`{"type":"shutdown"}` 返回 `bye` 并退出。任务一次一个顺序处理。超时、错误都变成 `result` 里的 `ok:false` + `error.code`，服务器不崩。

**`delegate_task` 工具**：当配置了协作者时自动出现在工具列表里，模型可以调用它把自包含子任务交给另一个 agent（对方也是 `serve` 协议进程），拿回答案继续。协作者配置：

```toml
# config.toml
[collaborators.coder]
argv = ["python", "-m", "gpt_agent", "serve", "--cwd", "/path/to/proj"]
description = "写代码的那个"
timeout = 120
```

也支持 `--collaborators collabs.json`（`{"coder": {"argv": [...], "timeout": 120}}`）和 `max_delegation_depth` / `--max-delegation-depth N`（默认 2）。每嵌套一层 `GPT_AGENT_DELEGATION_DEPTH` 加一，到上限后再调 `delegate_task` 会直接返回 `delegation_depth_exceeded`，避免无限互相委托。子任务里的委托调用不会由内层自己执行，而是返回 `nested_delegation_unsupported`。协作者启动失败、超时、中途退出都会变成工具结果里的 `ok:false` 和对应错误码（`collaborator_start_failed` / `delegation_timeout` / `collaborator_failed`）。

## 输出协议与退出码

| 模式 | stdout | stderr |
|---|---|---|
| 默认（文本） | 流式 assistant 文本（含中间说明）+ 最终答案 | 工具调用/结果摘要、审批提示、状态提示、错误 |
| `--print` | **只有最终答案** | 同上 |
| `--json` | 结束时一个 JSON 对象（`status` `reason` `answer` `steps` `tool_calls` `usage` `tool_errors` `tool_denials` `error` `exit_code` `session` `model` `workspace`） | 状态/错误提示 |
| `--jsonl` | 每行一个事件 JSON | 仅审批提示（若有） |

`--jsonl` 事件类型：`run.started`、`model.request`、`model.delta`、`model.turn`、`tool.call`（含 `preview`、`target`）、`tool.approval`（含 `decision`、`scope`）、`tool.result`、`tool.delegate`、`run.delegated`、`context.trimmed`、`context.result`、`driver.error`、`run.completed` / `run.failed` / `run.incomplete` / `run.cancelled`。

退出码：

| 码 | 含义 |
|---:|---|
| 0 | 正常完成并得到最终回答（工具被拒绝/出错是 in-band 结果，模型可以调整后完成，仍为 0） |
| 1 | 未分类内部错误 |
| 2 | CLI / 配置 / 输入用法错误（含缺 prompt、非法 base URL、未知 profile） |
| 3 | API / 鉴权 / 限流 / 服务端 / 网络错误 |
| 4 | OpenAI 兼容协议或 SSE 格式错误（含跨源重定向被拒、响应超限） |
| 5 | workspace / session / 文件系统致命错误（含 session 属于别的 workspace） |
| 6 | 未完成：`max_steps`、`max_tool_calls`、`finish_reason=length/content_filter`、空最终回答 |
| 7 | 本轮以委托挂起结束：`run.delegated`，等主 agent 返回 tool results |
| 124 | 请求超时（`--request-timeout`） |
| 130 | Ctrl+C 中断 / 审批时选 `q` |

---

## 审批与安全模型

**默认策略 `--approval ask`**：

- 只读工具（`list_dir` / `read_file` / `search_text`）自动执行。
- `write_file` / `edit_file` 先展示 unified diff 与增删行数，再询问；`run_shell` 展示 shell、cwd、完整命令、超时。
- 选项：`y`/`yes` 允许；`n`/`no` 或直接回车拒绝；`a`/`always` 本次进程内不再问——**对写/改文件是"该工具本次进程内都允许"，对 `run_shell` 只针对"这一条精确命令"**；`q`/`quit` 中止本次任务。
- stdin 被重定向时，会尝试从控制终端（`/dev/tty` 或 Windows `CONIN$`）读取确认；完全拿不到交互终端时默认**拒绝**。脚本/CI 里要用 `--yes`（等价于 `--approval allow`）或 `--approval deny`。
- 审批提示与工具日志中的不可信文本（命令、diff、路径、错误信息）会转义 ESC/CR/C1/双向控制字符，防止终端被伪造画面或掩盖真实批准内容。

**文件边界（best-effort 路径约束，不是沙箱）**：

- 所有文件工具路径都先 `Path.resolve()`（会解析符号链接/junction），再用 `commonpath` 判断是否仍在 `--cwd`（默认当前目录）内；越界拒绝。
- Windows 下额外拒绝 NTFS 备用数据流（`file.txt:stream`）、`\\.\` / `\\?\` 设备路径、`CON`/`NUL`/`AUX`/`COM1` 等保留设备名。
- `--allow-outside-workspace` 可显式放开边界（审批仍生效）。
- 这不是 OS 级沙箱：存在理论上的 TOCTOU（检查与打开之间被换目录）风险，只适合本机可信环境。

**`run_shell` 没有沙箱**：

- 用当前用户完整权限运行，能访问 workspace 之外的文件、网络和任何本用户有权限的资源；workspace 边界只约束文件工具。
- 明确使用 `shell=False` 的固定 argv 调起解释器：`cmd /d /s /c`、`powershell -NoLogo -NoProfile -NonInteractive -Command` 或 `bash -lc`；`--shell auto` 在 Git Bash 里选 bash，否则 Windows 选 PowerShell（优先 pwsh）再退回 cmd，POSIX 选 bash/sh。PowerShell 下会在用户命令之后再执行 `exit $LASTEXITCODE`，以保留被 PowerShell 宿主覆盖成 1 的子命令退出码。
- 超时（默认 120s）：Windows 用 `taskkill /PID <pid> /T /F` 杀整棵进程树，POSIX 用 `killpg`。
- 输出由两个线程持续排空到"头部 + 尾部"有界缓冲，避免管道死锁与内存爆炸。
- 子进程环境变量里会移除 `MODELFLARE_API_KEY`。
- 仓库内文件内容和命令输出会被发送到模型（离开本机）；它们也可能包含 prompt injection 文本——系统提示明确要求把文件/命令输出当作数据，但请自行判断风险。

**其他**：

- 只允许 HTTPS 的 `--base-url`；明文 HTTP 仅限 `localhost/127.0.0.1`，除非显式 `--allow-insecure-http`。
- 跨源重定向一律拒绝（Authorization 不会跟着跳到别的 host）；同源重定向才跟随。
- 429/500/502/503/504 与连接失败最多重试 2 次（尊重 `Retry-After`，最长等 30s）；401/403/400 不重试；流开始后出错不自动重试。

---

## 配置

优先级（高→低）：**CLI 参数 > 环境变量 > 配置文件（含 profile）> 内置默认值**。

API key 没有内置默认值：必须通过环境变量 `MODELFLARE_API_KEY` 或配置文件的 `api_key` 提供，缺失时以退出码 2 报错。

配置文件位置（可用 `GPT_AGENT_HOME` 整体改根目录）：

- Windows：`%LOCALAPPDATA%\gpt-agent\config.toml`
- Linux：`~/.local/state/gpt-agent/config.toml`（或 `$XDG_STATE_HOME/gpt-agent/config.toml`）
- macOS：`~/Library/Application Support/gpt-agent/config.toml`
- 也可用 `--config PATH` 显式指定。

```toml
# config.toml
api_key = "..."                 # 也可用环境变量 MODELFLARE_API_KEY
base_url = "https://origin.modelflare.dev/v1"
model = "gpt-5.6-sol"
reasoning_effort = "medium"     # low | medium | high | none
max_tokens = 16000
approval = "ask"                # ask | deny | allow
shell = "auto"                  # auto | cmd | powershell | bash
tools = "all"                   # all | readonly | none
color = "auto"                  # auto | always | never
stream = true

[profiles.fast]
model = "gpt-5.6-sol"
reasoning_effort = "low"
```

```bash
gpt-agent --profile fast "解释这个报错"
```

允许的键：`api_key` `base_url` `model` `reasoning_effort` `max_tokens` `request_timeout` `shell_timeout` `max_steps` `max_tool_calls` `max_tool_output` `max_context_chars` `approval` `shell` `tools` `tool_owners` `custom_tools` `collaborators` `max_delegation_depth` `color` `stream`；未知键会直接报错，避免拼写错误静默失效。

环境变量：`MODELFLARE_API_KEY`、`MODELFLARE_BASE_URL`、`MODELFLARE_MODEL`、`GPT_AGENT_HOME`。

### 主要 CLI 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `[PROMPT ...]` | — | 任务文本；非 TTY stdin 会作为输入（与位置参数同时存在时用 `--- stdin ---` 拼接） |
| `-p, --print` | 关 | 只把最终答案写到 stdout |
| `--json` / `--jsonl` | 关 | 单个结果 JSON / 事件流（两者互斥，也不能与 `--print`/REPL 同用） |
| `--stream` / `--no-stream` | 流式 | 是否请求 SSE |
| `-c, --continue` | 关 | 恢复当前 workspace 最近会话，或 `--session` 指定的会话 |
| `--session NAME` | — | 创建或续聊会话（名字限 `[A-Za-z0-9][A-Za-z0-9._-]{0,63}`） |
| `--cwd PATH` | 当前目录 | workspace 根目录 |
| `--model` / `--base-url` / `--profile` / `--config` | — | 模型、端点、配置 profile、配置文件 |
| `--effort low\|medium\|high\|none` | `medium` | 推理强度；`none` 不下发该参数 |
| `--max-tokens N` | 16000 | 映射为 `max_completion_tokens`（含隐藏 reasoning token，所以可见答案可能比预期短） |
| `--request-timeout SEC` | 600 | 单次请求网络超时 |
| `--shell-timeout SEC` | 120 | `run_shell` 默认超时 |
| `--max-steps N` | 20 | 每次任务最多请求模型次数 |
| `--max-tool-calls N` | 100 | 每次任务最多工具调用数 |
| `--max-tool-output BYTES` | 65536 | 单次工具结果回传给模型的最大字节数 |
| `--max-context-chars CHARS` | 800000 | 请求历史近似字符预算，超出时丢最旧的完整 user 轮次 |
| `--collaborators PATH` | — | JSON 协作者表，启用 `delegate_task` |
| `--max-delegation-depth N` | 2 | 嵌套委托最深几层 |
| `--custom-tools PATH` | — | 只存在于主 agent 一侧的工具定义 JSON |
| `--tool-owner NAME=local\|delegate\|deny` | — | 按工具覆盖归属（可重复） |
| `--drive` | 关 | stdin 收 driver JSON 消息、stdout 只出事件流 |
| `--tool-results PATH` | — | 配合 `--drive`，恢复时先注入挂起调用的结果 |
| `--capabilities` / `--sessions` / `--context`（子命令） | — | `capabilities`、`sessions`、`context` 为顶层子命令，非选项 |
| `--approval ask\|deny\|allow` / `-y, --yes` | ask | 审批策略；`--yes` 即 allow |
| `--shell auto\|cmd\|powershell\|bash` | auto | `run_shell` 的解释器 |
| `--tools all\|readonly\|none` | all | 启用全部 / 仅只读 / 禁用工具 |
| `--file PATH` | — | 把文件内容作为附件拼进 prompt（每文件上限 256KiB，超限截断并注明） |
| `--system-file` / `--append-system-file` | — | 替换 / 追加系统提示 |
| `--color auto\|always\|never` | auto | ANSI 颜色 |
| `--allow-outside-workspace` | 关 | 允许文件工具访问 workspace 外路径 |
| `--allow-insecure-http` | 关 | 允许非 localhost 的明文 HTTP 端点 |

---

## 会话

- 存放：`<home>/sessions/<NAME>.json`（`<home>` 同配置目录，可用 `GPT_AGENT_HOME` 覆盖）。
- 结构含 `schema_version`、`session_id`、`workspace`、时间戳、`model`、完整 `messages`；**不保存 API key**。
- 绑定 workspace：在别的目录 `--session` 打开会报错（退出码 5）；`--continue` 只会找当前 workspace 最近的会话。
- 原子写（同目录临时文件 + `os.replace`）；POSIX 下文件权限 0600、目录 0700；拒绝符号链接的会话文件/目录。
- **崩溃恢复**：如果会话停在"assistant 发了 tool_calls 但结果没记录"，加载时会为缺失调用补一条 `state_unknown` 的 tool 结果（并立即写回），绝不自动重放有副作用的调用；模型会被要求先核实当前状态。
- 会话文件包含对话内容、文件片段与命令输出，属于敏感数据；**不要两个进程同时写同一个会话**。

---

## 上下文与各类上限

| 限制 | 默认/说明 |
|---|---|
| 模型请求次数 / 工具调用数 | 20 / 100（`--max-steps` / `--max-tool-calls`；超限 → `incomplete` 退出 6） |
| 上下文裁剪 | 仅裁剪发给模型的副本；按完整 user 轮次裁剪，绝不拆开 assistant `tool_calls` 与对应 `tool` 消息；原历史仍保存在会话里 |
| 重复调用保护 | 同一次任务里同一工具 + 同参数第 4 次起返回 `loop_detected`，不执行 |
| 截断/过滤的响应 | `finish_reason=length` / `content_filter`：**不执行**其中的工具调用（补一条 `incomplete_response` 的 tool 结果保持历史合法），返回 `incomplete` 退出 6 |
| `read_file` | 单文件最多读 8MiB；返回内容受 `max_tool_output` 限制（默认约 64KiB） |
| `write_file` | 内容上限 4MiB |
| `search_text` | 单文件 ≤1MB、最多扫 5000 个文件、默认 100 条结果（最多 500） |
| `list_dir` | 最多 1000 项 |
| 工具参数 | ≤64KiB |
| `run_shell` 输出 | 每路 head+tail 截断后总量约 `max_tool_output` |
| stdin / 附件 / 系统文件 | stdin ≤4MiB；`--file` 每个 ≤256KiB；`--system-file` ≤1MiB（超出报错） |
| HTTP | 非流式响应 ≤32MiB；SSE 总流 ≤64MiB、单事件 ≤8MiB；错误体只读前 2KB |
| 会话文件 | 读取时 >64MiB 拒绝 |

已知限制：

- 文件边界是 best-effort 路径约束（TOCTOU 无法根除），**不是沙箱**；`run_shell` 天然在约束之外。
- `search_text` 用 Python `re`，没有正则超时；请避免灾难性回溯的正则（如 `(a+)+$` 配长行）。
- 不提供插件/MCP、多 agent、真正并行的工具执行、自动上下文摘要、TUI、token 精确计费。
- `--json` / `--jsonl` 仅用于一次性任务，不能用于 REPL。

---

## 故障排查

| 现象 | 处理 |
|---|---|
| 退出码 3，`HTTP 401/403 ... insufficient_user_quota` | API key 被拒或上游额度不足。换上有效 key（`MODELFLARE_API_KEY`）；不要循环重试 |
| 退出码 3，`HTTP 429` 重试耗尽 | 限流。等一会或降低调用频率 |
| 退出码 124 / `timeout` | 调大 `--request-timeout`，或降低 `--effort` |
| 答案被截断（`incomplete (length)`） | 调大 `--max-tokens`；reasoning 模型的高 effort 会消耗额外 token |
| 一直提示写操作被拒绝 | 交互终端下选 `y`/`a`；非交互脚本加 `--yes` 或 `--approval allow` |
| `session ... belongs to workspace ...` | 会话与当前 workspace 绑定；到原目录打开，或换个 `--session` 名 |
| Windows 终端中文/emoji 乱码 | 程序已尽量把 stdout/stderr 设成 UTF-8 并开启 ANSI；旧 conhost 里可先 `chcp 65001` |
| Git Bash 里 `python3` 弹商店 | 本仓库启动脚本会自动跳过 Windows 商店的假 `python3`，改用 `python`/`py` |

---

## 架构与文件

```text
gpt-agent/
├── pyproject.toml           # 可选安装：console script `gpt-agent`（零运行时依赖）
├── gpt-agent                # POSIX/Git Bash 启动脚本（不安装也能跑）
├── gpt-agent.cmd            # Windows cmd/PowerShell 启动脚本
├── gpt_agent/
│   ├── __main__.py          # python -m gpt_agent 与脚本直跑入口
│   ├── cli.py               # argparse、模式选择、REPL、输入收集、退出码
│   ├── config.py            # 默认值、TOML 配置 + profile、环境变量、CLI 合并与校验
│   ├── models.py            # 数据类型、错误类型、退出码常量
│   ├── protocol.py          # SSE 解析、流式 tool_calls 累加器、严格 JSON、消息解析
│   ├── client.py            # HTTP 客户端：重试、重定向防护、流式/非流式、字节上限
│   ├── agent.py             # agent 循环、上下文裁剪、循环检测、历史维护
│   ├── tools.py             # 工具 schema、参数校验、审批闸门、结果封装与截断
│   ├── workspace.py         # 路径约束、编码/换行保持的读写编辑、搜索、原子写、diff
│   ├── process.py           # shell 解析、有界输出采集、超时杀进程树
│   ├── approval.py          # 交互审批策略（ask/deny/allow、always 作用域）
│   ├── session.py           # 会话存储、原子保存、崩溃恢复、revision
│   ├── toolpolicy.py        # 每个工具调用的 owner 计算（local/delegate/deny）
│   ├── delegation.py        # driver 消息解析、结果补全、事件生成
│   ├── driver.py            # 父进程侧驱动封装（排空 stderr、超时、context 控制）
│   ├── context_edit.py      # 上下文编辑操作、结构校验、挂起调用维护
│   ├── context_cli.py       # `gpt-agent context` 子命令（纯 JSON）
│   ├── sessions_cli.py      # `gpt-agent sessions` 列表（纯 JSON）
│   ├── capabilities_cli.py  # `gpt-agent capabilities` 工具/协作者列表（纯 JSON）
│   ├── collab.py            # 协作者配置解析、serve 客户端（delegate_task 后端）、深度限制
│   ├── serve_cli.py         # `gpt-agent serve` JSON 行任务服务器
│   └── render.py            # text/print/json/jsonl 渲染、终端转义、TTY/颜色判断
└── tests/
    ├── mock_server.py       # 脚本化 OpenAI 兼容 mock 服务器（自动转 SSE / 手动分片 / 错误注入）
    ├── test_protocol.py     # SSE、累加器、严格 JSON、消息解析
    ├── test_client.py       # 请求形状、流式分片、重试、重定向、错误、上限
    ├── test_workspace.py    # 路径约束、读写编辑、编码/CRLF/BOM、搜索、原子写
    ├── test_process.py      # shell、截断、超时、杀进程树、环境变量清洗
    ├── test_tools.py        # schema/校验/审批/diff 预览/always 作用域/输出上限
    ├── test_agent.py        # 循环、并行 tool_calls 顺序、错误回灌、长度截断、循环检测、裁剪
    ├── test_session.py      # 保存/加载、workspace 绑定、崩溃恢复、符号链接与大小防护
    ├── test_config.py       # 优先级、profile、校验
    ├── test_cli.py          # 子进程端到端：模式、管道、会话、退出码、REPL、委托、context
    ├── test_toolpolicy.py   # owner 归属与 schema 可见性
    ├── test_delegation.py   # 委托挂起、结果注入、driver 消息解析
    ├── test_driver.py       # AgentDriver 端到端：委托回合、context 实时编辑、超时
    ├── test_context_edit.py # 上下文操作、原子批处理、transcript 校验
    ├── test_context_cli.py  # `gpt-agent context` JSON 输出、退出码、revision
    ├── test_capabilities_cli.py  # capabilities JSON、owner、协作者
    ├── test_collab.py       # 协作者解析、运行器、超时/退出/嵌套委托
    ├── test_delegate_task_tool.py # delegate_task 工具 schema 与执行
    ├── test_serve_cli.py    # serve 协议：ready/task/event/delegated/result/shutdown
    └── test_render.py       # 终端转义、四种输出模式、审批消息
```

## 开发与测试

```bash
python -m unittest discover -s tests -t . -v      # 366 个测试，约 20 秒
python -m compileall -q gpt_agent
```

- 测试只访问本地 `127.0.0.1` 的 mock 服务器，不消耗真实 API 额度。
- 已在 Windows 11（Python 3.12）与 Ubuntu 24.04（Python 3.12）上验证通过；GitHub Actions 覆盖 Ubuntu / Windows / macOS。
- 少数依赖符号链接权限的用例（symlink 防护）在无权限的 Windows 上自动 skip。
- 设计与实现经过 `gpt-5.6-sol` 评审；采纳的意见包括：终端控制字符转义、`run_shell` 的 `a=always` 改为"仅此一条命令"、HTTP/SSE 字节上限、会话符号链接与权限防护、会话大小上限；已知限制见上文"上下文与各类上限"。

## 许可证

[MIT](LICENSE) © 2026 Shiroko-awaqwq
