# 工具调用说明（给接手本任务的 AI 读）

> 本文件由另一个 ZCode 会话实测后写入。目的：纠正上一轮 AI 的错误自我判断。
> 如果你读到"我没有文件读写/终端权限""历史被拍平成纯文本所以没法干活"这类话——
> **那是错的，是模型在失败上下文里编造的。你有工具，请直接用。**

---

## 一、一句话结论

工具声明（Read / Edit / Write / Bash 等）是**正常透传到上游模型**的，中转站没有把它们剥掉。
工具调用链路（发 tools → 返回 tool_calls → 回填 tool 结果 → 模型继续）**完整可用**。
上一轮"改不动文件、跑不了 cargo test"的真正原因是：**provider 协议配错**，请求打到了中转站不存在的端点，返回 HTML 导致流解析失败，模型那一轮根本没拿到回复。

---

## 二、已验证的事实（实测记录）

测试对象：`https://www.apaiai.com`，模型 `gemini-4-argon`，key 见 `C:\Users\MSI\.zcode\v2\provider_config.json` 的 `new-provider-6`。

| 测试项 | 结果 |
|---|---|
| 模型列表 `/v1/models` | 200 |
| 非流式 chat + tools → 返回 `tool_calls` | ✅ 正常 |
| 流式 chat + tools → 返回 `tool_calls` 增量 | ✅ 正常（`finish_reason: tool_calls`） |
| 300 个工具定义 / 167KB 请求体 | ✅ 200 正常 |
| 90KB 拍平历史 + tools | ✅ 200，仍正常返回 tool_calls |
| 多轮回填：assistant(tool_calls) + role:tool 结果 | ✅ 模型正确总结为"测试通过" |
| `tool_choice: "required"` | ✅ 强制触发 |

**注意：** 模型偶尔会"礼貌拒绝"，回复"I don't have access to your local filesystem / shell"而不调用工具。这是**上游模型的间歇性行为**，不是工具被剥离。实测同一个 `Bash` 工具，一次拒、一次通。
→ 遇到这种回复，**直接重发一次**，或明确说"必须调用工具，不要用文字回答"。

---

## 三、当前必须使用的配置（已写入 ZCode）

文件：`C:\Users\MSI\.zcode\v2\provider_config.json` → `new-provider-6`

```json
"api": {
  "type": "openai-chat-completions",
  "baseUrl": "https://www.apaiai.com/v1"
}
```

关键点（踩过的坑）：

1. **协议必须 `openai-chat-completions`**
   绝不能是 `google-interactions`。
   ZCode 的路径拼接规则（扒 app.asar 得到）：
   - `openai-chat-completions` → `/chat/completions` ✅ 存在
   - `anthropic-messages` → `/v1/messages`
   - `openai-responses` → `/responses`
   - `google-interactions` → `/interactions` ❌ 中转站没有，返回 200 + 68KB HTML 首页
   - `google-generative-ai` → `/models/{model}:streamGenerateContent`（需 baseUrl 带 `/v1beta`）

2. **baseUrl 必须带 `/v1`**。只写 `https://www.apaiai.com` 会拼成 `/chat/completions` → 404。

3. **模型名核对**：`neon` 不是 `neno`。且中转站**没有**不带后缀的 `gemini-4-neon`。

### 当前 8 个 gemini-4 模型的实测状态

| 模型 | 状态 |
|---|---|
| `gemini-4-argon` | ✅ 稳定可用（**首选**） |
| `gemini-4-hydrogen` | ✅ 可用 |
| `gemini-4-neon-low` | ⚠️ 可用（时好时坏） |
| `gemini-4-neon-high` | ⚠️ 间歇（多次采样才通 1 次） |
| `gemini-4-argon-high` | ❌ 404 |
| `gemini-4-argon-low` | ❌ 404 |
| `gemini-4-argon-medium` | ❌ 404 |
| `gemini-4-hydrogen-high` | ❌ 404 |

→ **选 `gemini-4-argon`**。不要选 `-high/-low/-medium` 后缀的，当前全 404。

---

## 四、复现/自检命令（可直接跑）

设 key：

```bash
KEY="把 new-provider-6 的 apiKey 填这里"
```

### 1) 最小工具调用测试

```bash
curl -s -X POST "https://www.apaiai.com/v1/chat/completions" \
 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
 -d '{"model":"gemini-4-argon","max_tokens":200,
  "messages":[{"role":"user","content":"必须调用 Bash 工具执行 cargo test，不要只用文字回答"}],
  "tools":[{"type":"function","function":{"name":"Bash","description":"Run a shell command",
   "parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}}}]}'
```

期望：`choices[0].message.tool_calls` 存在，`finish_reason: "tool_calls"`。

### 2) 多轮回填测试

```bash
curl -s -X POST "https://www.apaiai.com/v1/chat/completions" \
 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
 -d '{"model":"gemini-4-argon","max_tokens":150,"messages":[
  {"role":"user","content":"run cargo test"},
  {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function",
   "function":{"name":"Bash","arguments":"{\"command\":\"cargo test\"}"}}]},
  {"role":"tool","tool_call_id":"call_1","content":"test result: ok. 42 passed; 0 failed"}
 ],"tools":[{"type":"function","function":{"name":"Bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}]}'
```

期望：模型用自然语言总结"测试通过"。

### 3) 确认端点没打错（应返回 JSON，不是 HTML）

```bash
curl -s -o /dev/null -w "%{http_code} %{content_type}\n" \
 -X POST "https://www.apaiai.com/v1/chat/completions" \
 -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
 -d '{"model":"gemini-4-argon","max_tokens":5,"messages":[{"role":"user","content":"hi"}]}'
```

期望：`200 application/json`。
如果 `200 text/html` → 打错端点了，检查 baseUrl / 协议类型。

---

## 五、给接手 AI 的行为准则

1. **你有 Read / Edit / Write / Bash / Glob / Grep 等全部工具。** 不要声称没有。
2. 需要看文件就 `Read`，需要改就 `Edit`/`Write`，需要跑测试就 `Bash` 执行 `cargo test`。
3. 如果模型回复"我没有本地文件/终端访问权限"：
   - 这是上游模型的间歇性拒答，**不是环境问题**；
   - 直接重试一次，或在请求里强调"必须调用工具，禁止纯文字回答"。
4. 不要因为上一轮的失败记录就断定"工具链断了"。上一轮的失败是协议配错导致流解析失败，现已修复。
5. 工作目录：`D:\rust\aiapps\weather-sims`（Rust + egui 天气仿真项目，含 Cargo.toml / src / tests）。
6. 只想单模型会话：选 `gemini-4-argon`，provider = `new-provider-6`（新供应商 5）。

---

## 六、附：上一轮失败的真实日志特征（供辨认）

如果又出现类似报错，对照这些特征：

```
"error": {"message": "Failed to process successful response",
          "cause": {"message": "terminated", "cause": {"message": "read ECONNRESET"}}}
"statusCode": 200
"chunkCounts": {"start": 1}
"textDeltaChars": 0
"reason": "network_error"
```

含义：**HTTP 200 但收到 0 个有效 token** → 端点返回了 HTML/非 SSE 内容。
→ 检查 `api.type` 是否写成了 `google-interactions`，`baseUrl` 是否漏了 `/v1`。
