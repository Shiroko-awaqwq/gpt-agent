# gpt-agent 设计说明：可回流的工具调用

这份文档描述 dev 分支现在的实际实现：工具调用可以留在本机执行，可以交回主 agent（驱动 gpt-agent 的那一方），也可以直接拒绝。核心场景是给一个“模型脱敏壳”：主 agent 用便宜的/外部的模型跑长上下文，敏感命令、写操作、凭据补全留在主 agent 自己手里做。

## 三种归属

每个工具调用在发出前后都会被归到下面三种 owner 之一：

| owner | 发生什么 |
|---|---|
| `local` | gpt-agent 自己执行（写操作仍走审批） |
| `delegate` | gpt-agent 不执行，把调用交回主 agent；主 agent 自己决定执行、改命令、伪造结果或拒绝 |
| `deny` | 直接返回 `tool_not_allowed`，工具也不出现在给模型的 schema 里 |

归属由 `ToolPolicy`（`gpt_agent/toolpolicy.py`）计算，分两层：全局 `tools` 模式和按工具名的 `tool_owners` 覆盖。覆盖永远赢。

### 全局模式（`--tools` / `tools =`）

| 模式 | 只读工具 | 有副作用的工具 |
|---|---|---|
| `all`（默认） | local | local（审批） |
| `readonly` | local | deny |
| `none` | deny | deny |
| `delegated` | local | delegate |
| `delegate` | delegate | delegate |

`delegated` 就是主场景：`list_dir` / `read_file` / `search_text` 在 workspace 内只读执行，`write_file` / `edit_file` / `run_shell` 全部回流主 agent。

### 自定义（只在主 agent 一侧的）工具

`--custom-tools tools.json` / `custom_tools = "tools.json"` 可以注入**没有本地执行器**的工具：JSON 数组，每项 `{name, description, parameters, read_only?}`，名字不能与内置工具冲突。它们在注册表里 `handler=None`，owner 固定为 `delegate`（覆盖成 `deny` 可关掉，改成 `local` 会报配置错误），和内置工具一起出现在给模型的 schema 里，校验规则完全相同。

### 单工具覆盖

```bash
gpt-agent --tools delegated --tool-owner read_file=delegate "看看配置"
gpt-agent --tools all --tool-owner run_shell=delegate "跑一下测试"
```

```toml
# config.toml，也支持 [profiles.NAME.tool_owners]
tools = "delegated"

[tool_owners]
run_shell = "delegate"
read_file = "local"
```

所有权重 `local` 的写操作仍然要过审批；`delegate` 完全绕过本地审批，因为执行权在主 agent 手里。

## 一轮什么时候结束

模型一次返回多个 `tool_calls` 时，循环按顺序处理：

1. `local` 调用立即执行并追加 `tool` 消息，继续下一个；
2. 遇到第一个 `delegate` 调用时，**把它和这次响应里剩下的所有调用打包成一批**，其余还没执行的本地调用也不再执行，本轮结束；
3. 调用的参数已经按 schema 校验、preview 已经生成（diff / 命令+cwd），校验失败也会带上 `validation_error` 交给主 agent 判断；
4. 本轮的挂起调用记入 session 的 `pending_tool_calls`。

模型也可以在同一个响应里先要求本地读文件、再要求委托写文件：本地读先执行并入库，委托批次随后挂起。

## 主 agent 看到什么

挂起时输出一个 `run.delegated` 事件（`--jsonl` 或 `--drive` 的标准输出）：

```json
{
  "type": "run.delegated",
  "run": "e036…",
  "protocol": 1,
  "pending_tool_calls": [
    {
      "id": "c1",
      "name": "run_shell",
      "arguments": "{\"command\":\"ssh -i /home/me/.ssh/id_ed25519 deploy@host uptime\"}",
      "arguments_json": {"command": "ssh -i /home/me/.ssh/id_ed25519 deploy@host uptime"},
      "target": "ssh -i …",
      "preview": {"kind": "shell", "shell": "bash (/usr/bin/bash)", "cwd": "/home/me/proj", "command": "…", "timeout": 120},
      "owner": "delegate",
      "reason": "tools mode 'delegated' for side-effecting tool"
    }
  ],
  "exit_code": 7
}
```

`preview` 对写文件是 unified diff（`file_change`），对 shell 是完整命令 + cwd + shell + timeout。主 agent 可以：

- 原样执行；
- 把命令里的占位符/秘密补成真值后执行（上面这个例子）；
- 返回一个脱敏的、伪造的结果让模型继续推理；
- 返回 `{"ok": false, "error": {...}}` 表示拒绝；
- 不做，直接结束。

模型收到的 `tool` 消息内容就是主 agent 返回的那个值（字符串原样，对象序列化为 JSON）。如果返回 `{"ok": false, ...}`，会记入 `tool_errors`。

## 交回结果的两种方式

### 1. 常驻进程：`--drive`

`--drive` 时 stdout 只输出事件（等价 `--jsonl`），stdin 接收 JSON 行消息：

| 消息 | 作用 |
|---|---|
| `{"type":"tool_results","results":{"c1": <结果>}}` | 回答挂起的委托调用 |
| `{"type":"prompt","text":"…"}` | 下一轮用户消息 |
| `{"type":"cancel"}` | 中止 |

流程固定为：`run.delegated` → 主 agent 写 `tool_results` → 下一次 `run.completed` / `run.failed` / `run.incomplete` / `run.delegated`。状态不对时返回 `driver.error` 事件而不是崩掉。

Python 这边有 `gpt_agent.driver.AgentDriver` 封装：

```python
from gpt_agent.driver import AgentDriver

argv = ["gpt-agent", "--cwd", ".", "--tools", "delegated", "--drive", "--session", "work"]
with AgentDriver(argv) as driver:
    turn = driver.turn("把日志里报错的地方修了")
    while turn.kind == "delegated":
        results = {call["id"]: run_it_yourself(call) for call in turn.calls}
        turn = driver.resume(results)
    print(turn.event["answer"])
```

`AgentDriver` 做了三件防卡死的事：stderr 用后台线程一直排空（否则子进程写满管道就挂在那里）；只在子进程该说话时才读行，发完 `tool_results` 才等下一个事件；每次等待有超时，超时杀子进程并抛 `TimeoutError`。

### 2. 一轮一进程：`--tool-results`

主 agent 不需要常驻，也可以让每个回合一个进程：

```bash
gpt-agent --tools delegated --session s --jsonl "任务"    # 退出码 7，stdout 最后是 run.delegated
# 主 agent 处理后写 results.json：{"c1": {"ok": true, ...}}
gpt-agent --tools delegated --session s --continue --drive --tool-results results.json
```

`--tool-results` 只能在 `--drive` 下用；缺少的结果 id 会补 `delegate_no_result`，和常驻模式的语义一致。

## 编辑上下文：`context` 命令与 drive 控制消息

发现会话用 `gpt-agent sessions [--workspace PATH] [--session NAME]`，也是纯 JSON（`{"ok":true,"count":N,"sessions":[{session,workspace,model,revision,messages,pending_tool_calls,system_prompt,created_at,updated_at}]}`）。

可用性发现：`gpt-agent capabilities [--tools MODE] [--tool-owner NAME=OWNER] [--custom-tools FILE] [--schema]` 输出 `{"ok":true,"mode":...,"tools":[{name,owner,visible,read_only,reason,description,parameters}]}`，不需要 API key。

这个 CLI 是给 agent 用的，不是所见即所得的：`context` 子命令的 stdout **永远是单个 JSON 对象**，成功失败都一样，没有颜色、没有交互提问，错误也是 JSON。

```bash
# 查看
gpt-agent context list --session work                # 摘要（index/role/preview/tool_calls）
gpt-agent context list --session work --full          # 带完整 message
gpt-agent context show --session work --index 2
gpt-agent context system --session work               # 查看会话级系统提示覆盖
# 修改（--expect-revision 可选，防并发覆盖）
gpt-agent context set-content --session work --index 2 --content '…'
gpt-agent context set-content --session work --index 2 --content-file reply.txt
gpt-agent context insert --session work --index 1 --role user --content '…'
gpt-agent context delete --session work --start 3 --end 5
gpt-agent context clear --session work
gpt-agent context system --session work --content '你是一个简洁的助手'   # 覆盖系统提示
gpt-agent context system --session work --clear
gpt-agent context apply --session work --ops-file ops.json              # 原子批处理
gpt-agent context insert --session new --create --index 0 --role user --content 'hi'
```

所有写操作在落盘前按 chat-completions 结构校验：`assistant.tool_calls` 后面必须紧跟对应的 `tool` 消息（处于 `pending_tool_calls` 的除外），不会留下孤立 `tool` 或重复结果，违反时拒绝并且**不改文件**。每次成功写入 `revision` 加一，响应里带新 `revision`；`--expect-revision` 不匹配时报 `revision_conflict` 并带当前 revision。只读命令（`list`/`show`/不带参数的 `system`）不写文件、不动 revision。`delete` 删掉挂起调用会把对应 id 从 `pending_tool_calls` 里去掉；插入匹配的 `tool` 结果也会把它移出 pending。`system` 的覆盖存在会话 `system_prompt` 字段里，下次运行用它替代默认提示（命令行显式 `--system-file` 仍然优先）。

错误码都在 JSON 的 `error.code` 里：`usage_error`（2）、`session_error`（5）、`invalid_argument` / `invalid_index` / `invalid_range` / `unknown_op` / `invalid_role` / `invalid_content` / `missing_tool_result` / `orphan_tool_message` / `duplicate_tool_result` / `revision_conflict`（2）。

在 `--drive` 常驻进程里，主 agent 还可以在回合之间通过 stdin 发控制消息，直接改**正在运行**的上下文（下一次模型请求立即生效，同时写回 session）：

```json
{"type":"context","req":1,"op":"set_content","args":{"index":2,"content":"脱敏后的内容"}}
{"type":"context","req":2,"op":"list"}
{"type":"context","req":3,"op":"system","args":{"content":"更严格的提示"}}
{"type":"context","req":4,"ops":[{"op":"insert","index":1,"role":"user","content":"提示"},{"op":"list"}]}
```

孩子（gpt-agent）回 `{"type":"context.result","req":1,"ok":true,"op":"set_content","revision":3,...}`；失败时 `ok:false` 带同样结构的 `error`。`req` 原样回显，方便配对（`AgentDriver.context()` 和 `context_ops()` 已封装）。编辑掉挂起调用后该轮挂起状态解除，可以直接发下一个 `prompt`。

## 协同：给别人用（`serve`）与用别人（`delegate_task`）

`gpt-agent serve` 把一次运行变成常驻的任务服务器，JSON 行协议：

| 方向 | 消息 |
|---|---|
| 启动 | `{"type":"ready","protocol":1,"pid":…,"workspace":…,"tools":[…],"collaborators":[…],"delegation_depth":0,"max_delegation_depth":2}` |
| 调用方→ | `{"type":"task","id":"t1","task":"…","session"?:"name"}` |
| 服务→ | `{"type":"event","task":"t1","event":{原 jsonl 事件}}`（进度） |
| 服务→ | `{"type":"delegated","id":"t1","protocol":1,"pending_tool_calls":[…]}`（挂起，等调用方跑工具） |
| 调用方→ | `{"type":"tool_results","id":"t1","results":{…}}` 或 `{"type":"cancel","id":"t1"}` |
| 服务→ | `{"type":"result","id":"t1","ok":true|false,"status":…,"answer"?:…,"error"?:{…},"steps":…}`（最终） |
| 控制 | `{"type":"list"}`→`info`；`{"type":"shutdown"}`→`bye` |

一次处理一个任务；任务之间 stdin 只读控制/任务消息。调用方在挂起时关 stdin：挂起的调用记 `state_unknown` 后退出。非法 JSON、未知消息类型、错配 `id` 都回 `error` 事件，服务器继续跑。

反方向：配置 `[collaborators.NAME]`（或 `--collaborators file.json`）后注册表自动多出 `delegate_task(task, collaborator?, timeout?)` 工具（`read_only=true`，本地执行）。它用同样的 `serve` 协议拉起协作者、发 task、等 result，把 `{"ok":true,"collaborator":…,"answer":…}` 作为工具结果交给模型。嵌套层数由环境变量 `GPT_AGENT_DELEGATION_DEPTH` 传递（子进程值 = 当前 + 1），到 `max_delegation_depth` 后拒绝，返回 `delegation_depth_exceeded`。协作者若回 `delegated`（它内部也想把工具交回调用方），这里固定回答 `nested_delegation_unsupported`，不递归执行。没有配置协作者时 `delegate_task` 不出现。

## 失败、中断与恢复

- 进程在挂起时被主 agent 关掉、stdin EOF：所有挂起调用记为 `state_unknown` 的 `tool` 结果，然后正常结束。不重试，不假装成功。
- 新开一轮 `prompt` 时如果仍有上次没回答的挂起调用：先补 `state_unknown`，再追加新的 user 消息，保证 transcript 对模型协议合法。
- 用 `--session` + `--continue` 重启时，`pending_tool_calls` 里的调用不会被 `state_unknown` 填充，进程会先重新发一个 `run.delegated` 等主 agent 给结果。
- 挂起批次里超出 `max_tool_calls` 的调用按旧规则补 `max_tool_calls` 结果并以退出码 6 结束。
- `max_steps`、`max_tool_calls`、重复调用检测对本地调用照旧；重复检测不拦委托调用（那是主 agent 的判断）。

退出码新增 `7`：本轮以委托挂起结束。

## 与旧行为的关系

- 默认 `tools = all` 时行为与 main 一致，原有 228 个测试不改。
- model 仍按普通 OpenAI 兼容 `tools`/`tool_calls` 交互，委托不是新的协议层，只是“谁执行”的选择。
- 文件工具依然限制在 `--cwd` workspace 内；`run_shell` 依然用当前用户权限、无沙箱。
- 审批（`--approval`、`--yes`）只作用于本地执行的写操作。

## 代码地图

| 文件 | 内容 |
|---|---|
| `gpt_agent/toolpolicy.py` | `ToolPolicy` / `ToolRouting`，归属计算 |
| `gpt_agent/tools.py` | 注册表、校验+preview 与本地执行分离、`_finish` 统一结果 |
| `gpt_agent/agent.py` | 循环、委托批次挂起、结果注入、挂起清理 |
| `gpt_agent/delegation.py` | driver 消息解析、结果补全、事件写法 |
| `gpt_agent/driver.py` | 父进程侧封装 `AgentDriver` |
| `gpt_agent/session.py` | `pending_tool_calls` 持久化与恢复 |
| `gpt_agent/cli.py` | `--tools` / `--tool-owner` / `--drive` / `--tool-results`、事件、驱动循环 |
| `gpt_agent/config.py` | `[tool_owners]`、`[collaborators]`、profile 覆盖 |
| `gpt_agent/collab.py` | 协作者解析、serve 协议客户端（`delegate_task` 后端）、深度限制 |
| `gpt_agent/serve_cli.py` | `gpt-agent serve` JSON 行任务服务器 |
