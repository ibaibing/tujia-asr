# 土家语 MCP 服务接入说明

三个 ModelScope 创空间都以 Gradio MCP Server 的形式对外提供工具：语音转写、语音合成、大模型问答。本文给出可直接复制的客户端配置、完整调用参数和验证结果。

| 服务 | 空间地址 | MCP 端点 | 工具 |
|---|---|---|---|
| ASR | <https://tujianlp-tujia-asr-demo.ms.show> | `/gradio_api/mcp/` | `transcribe` |
| TTS | <https://tujianlp-tujia-tts-demo.ms.show> | `/gradio_api/mcp/` | `synthesize` |
| LLM | <https://tujianlp-tujia-llm-demo.ms.show> | `/gradio_api/mcp/` | `ask` |

---

## 一、传输方式与通用约定

- 协议：MCP Streamable HTTP
- 端点：`https://<owner>-<name>.ms.show/gradio_api/mcp/`（**末尾斜杠必须保留**，去掉会 307 重定向，部分客户端 POST 重定向时会丢 body）
- 必须携带浏览器 `User-Agent`，否则平台网关返回 403
- 请求头：
  - `Content-Type: application/json`
  - `Accept: application/json, text/event-stream`
- 响应为 SSE：解析 `event: message` 之后的 `data:` 行，得到 JSON-RPC 结果
- 无状态：不需要保存 `Mcp-Session-Id`，`tools/list`、`tools/call` 可直接 POST

### 初始化（每个连接一次）

```json
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-03-26","capabilities":{},"clientInfo":{"name":"tujia-client","version":"0.1.0"}}}
```

```json
{"jsonrpc":"2.0","method":"notifications/initialized"}
```

服务端协商返回 `protocolVersion: 2025-03-26`。

---

## 二、客户端配置（mcpServers）

```json
{
  "mcpServers": {
    "tujia-asr": {
      "type": "http",
      "url": "https://tujianlp-tujia-asr-demo.ms.show/gradio_api/mcp/",
      "headers": {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
      }
    },
    "tujia-tts": {
      "type": "http",
      "url": "https://tujianlp-tujia-tts-demo.ms.show/gradio_api/mcp/",
      "headers": {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
      }
    },
    "tujia-llm": {
      "type": "http",
      "url": "https://tujianlp-tujia-llm-demo.ms.show/gradio_api/mcp/",
      "headers": {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
      }
    }
  }
}
```

说明：

- `"type": "http"` 是 Streamable HTTP 的声明方式；部分客户端使用 `"transport": "streamable-http"`，含义相同。
- 仅写 `url` + `headers` 在 Cursor、Claude Code 等客户端也可用；若客户端默认按 SSE 连接，需要补 `type`。
- 不支持 `command`/`args` 形式的 stdio 启动，这是远程 HTTP 服务。

---

## 三、tujia-asr

### 工具 `transcribe`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `audio` | string | 是 | — | `data:audio/wav;base64,<完整BASE64>`、`http(s)` URL 或容器内路径 |
| `blank_bias` | number | 否 | `0.0` / 省略 = 自动（v0.7 为 1.5） | 显式传数值才覆盖；调高减少漏字、增加错字。MCP schema 不接受 `null` |
| `tone_correct` | boolean | 否 | true | 是否做声调校正 |
| `max_seconds` | number | 否 | 300 | 最长处理时长 |

`transcribe` 固定 4 个参数，**不接收 `model`**。服务端始终使用默认/最新
模型（当前 v0.7），`blank_bias` 也跟随该模型的默认值；传 `0.0` 或省略都表示
“用默认”（旧客户端传 0.0 即可），只有显式传其他数值才覆盖。MCP 的参数
schema 把 `blank_bias` 声明为 number，传 `null` 会被网关拒绝。调用方不需要知道版本号，
也不会因为服务端换模型而需要改参数。

### 工具 `transcribe_speed`

与 `transcribe` 相同，但多一个识别前变速参数。**只改时长、不改音高，仍然
只解码一次**；`transcribe` 保持原样，旧客户端不受影响。

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `audio` | string | 是 | — | 同上 |
| `speed` | number | 否 | 1.0 | 0.5–2.0；小于 1 放慢，大于 1 加快；推荐 0.75–1.25 |
| `blank_bias` | number | 否 | `0.0` / 省略 = 自动 | 同上，不接受 `null` |
| `tone_correct` | boolean | 否 | true | 同上 |
| `max_seconds` | number | 否 | 300 | 同上 |

### 完整调用

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "transcribe",
    "arguments": {
      "audio": "data:audio/wav;base64,UklGRi...",
      "blank_bias": 0.0,
      "tone_correct": true,
      "max_seconds": 300
    }
  }
}
```

### curl

```bash
curl -N -X POST 'https://tujianlp-tujia-asr-demo.ms.show/gradio_api/mcp/' \
  -H 'User-Agent: Mozilla/5.0' \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"transcribe","arguments":{"audio":"data:audio/wav;base64,UklGRi...","blank_bias":0.0,"tone_correct":true,"max_seconds":300}}}'
```

### 返回

`result.content[0].text` 是一段 JSON 字符串，主要字段：

- `text`：带调 IPA 文本
- `text_sup`：上标声调写法
- `text_punct`：加标点文本
- `syllables`：音节、声调、置信度、起止时间
- `words`：词典匹配结果（汉字、词性、来源）
- `segments`：分段结果
- `coverage`：音节数与词典覆盖率
- `meta`：模型版本、时长、耗时、`blank_bias`、实际生效的 `speed` 等

---

## 四、tujia-tts

### 工具 `synthesize`

| 参数 | 类型 | 必填 | 默认 | 说明 |
|---|---|---|---|---|
| `text` | string | 是 | — | Ye 拼音（`hufnix davhar niev caif kax`）或带调 IPA（`xu21 ni21`） |
| `notation` | string | 否 | auto | 枚举：`auto` / `ye` / `ipa` |
| `length_scale` | number | 否 | 1.0 | 语速系数，0.7–1.4，越大越慢 |
| `model` | string | 否 | v0.5 | 枚举：`v0.5` / `v0.4` / `v0.3` |

汉字会被忽略；单次建议不超过 8 秒（约 30 音节），更长的文本按标点自动切分后拼接。

### 完整调用

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "synthesize",
    "arguments": {
      "text": "hufnix davhar niev caif kax",
      "notation": "auto",
      "length_scale": 1.0,
      "model": "v0.5"
    }
  }
}
```

### curl

```bash
curl -N -X POST 'https://tujianlp-tujia-tts-demo.ms.show/gradio_api/mcp/' \
  -H 'User-Agent: Mozilla/5.0' \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"synthesize","arguments":{"text":"hufnix davhar niev caif kax","notation":"auto","length_scale":1.0,"model":"v0.5"}}}'
```

### 返回

文本内容为两部分：

1. 文件信息（Gradio `FileData`），含可直接下载的 `url`
2. 状态行：`v0.5 · 63 个 id · 1.98 秒 · 16 kHz`

音频为 16 kHz 单声道 wav。

---

## 五、tujia-llm

### 工具 `ask`

| 参数 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `question` | string | 是 | 中文或土家语均可 |

模型为 8B Q4_K_M，运行在 2 核 CPU：约 1 token/s，单次最多 160 token；首次调用可能需 2–4 分钟下载/加载，此时返回等待提示。

### 完整调用

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/call",
  "params": {
    "name": "ask",
    "arguments": {
      "question": "土家语里的「你好」怎么说？"
    }
  }
}
```

### curl

```bash
curl -N -X POST 'https://tujianlp-tujia-llm-demo.ms.show/gradio_api/mcp/' \
  -H 'User-Agent: Mozilla/5.0' \
  -H 'Content-Type: application/json' \
  -H 'Accept: application/json, text/event-stream' \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"ask","arguments":{"question":"土家语里的「你好」怎么说？"}}}'
```

### 返回

纯文本，例如：

```
ni³⁵ tsʰa³⁵
```

---

## 六、验证记录（2026-12）

| 检查项 | 结果 |
|---|---|
| 三个端点 `initialize` | HTTP 200，协商 `2025-03-26` |
| 三个端点 `tools/list` | 正常返回各自工具 |
| ASR 真实音频（5.44 s，v0.7） | 成功，6 个音节，1.29 s，`blank_bias` 0.0 → 默认 1.5 |
| ASR 变速（同一音频 1.1×，v0.7） | 成功，`transcribe_speed` 返回 6 个音节，`meta.speed` 1.1 |
| ASR 历史版本（3.47 s，v0.4） | 成功，5 个音节，1.09 s |
| TTS `hufnix davhar niev caif kax` | 成功，63 个 id，1.98 s |
| LLM「你好怎么说」 | 成功，返回 `ni³⁵ tsʰa³⁵` |
| 去掉末尾斜杠 | 返回 307，不建议使用 |

---

## 七、常见问题

| 现象 | 原因 | 处理 |
|---|---|---|
| 403 | 缺少浏览器 `User-Agent` | 补上 Chrome UA |
| 307 | URL 少了末尾 `/` | 保留 `/gradio_api/mcp/` |
| 返回为空或 `Method Not Allowed` | 用 GET 调 `tools/call` | 必须 POST，并带 JSON-RPC 外壳 |
| 解析不到结果 | 把响应当普通 JSON | 按 SSE 解析 `data:` 行 |
| ASR 报音频错误 | base64 不完整 | 使用完整 data URL，不要省略号 |
| ASR 报参数错误 | 给 `transcribe` 传了 `model` | ASR 接口不接收 `model`，删掉即可；服务端默认用 v0.7 |
