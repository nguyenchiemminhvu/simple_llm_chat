# Local LLM Chat: Multimodal, Web Retrieval, MCP Tools and Parameters

A desktop Python application for interacting with an **OpenAI-compatible local or network-hosted LLM endpoint**. It combines a Tkinter chat interface, image attachments, public webpage retrieval, explicit Model Context Protocol (MCP) tool execution, Markdown response rendering, and configurable generation/context settings. An accompanying example MCP server exposes basic local-PC utilities.

> **Scope:** This README documents the behavior implemented in `local_llm_chat.py` and `local_mcp_tools_server.py`. It describes current functionality, not a proposed agent architecture. In particular, MCP tools are **selected and executed by the user before** the LLM request; the model does not autonomously select or call tools.

## 1. Components

| File | Purpose |
| --- | --- |
| `local_llm_chat.py` | Tkinter GUI, LLM HTTP client, conversation/context management, web retrieval, MCP client, settings persistence. |
| `local_mcp_tools_server.py` | Example FastMCP server with four local utility tools, exposed over streamable HTTP. |
| `requirements.txt` | Recommended direct Python dependencies (create as shown below). |
| `mcp_servers.json` | Client-side MCP server configuration, created by **Open Config** if missing. |
| `llm_parameters.json` | Persisted parameter values, enablement flags, context settings, advanced JSON, system prompt and preset. |
| `~/.env` | API key persistence (`COPILOT_PROVIDER_API_KEY`) in the user's home directory. |
| `~/.credentials/credentials.json` | Updatable website credentials (tokens, API keys, username/password, cookies) for authenticated webpage retrieval; see "Authenticated webpage retrieval". |

## 2. Major features

### LLM connection and model selection

- Configure host/IP, TCP port, optional bearer API key and endpoint mode.
- **Get Models** requests `GET http://<host>:<port>/v1/models` and populates the model selector.
- **Chat** sends `POST /v1/chat/completions` with system/user/assistant messages.
- **Completions** sends `POST /v1/completions` with a flattened conversation prompt.
- Responses are **streamed** (`stream: true`) from the first returned choice. Answer tokens and reasoning tokens are routed to separate tabs as they arrive; while streaming, the view follows reasoning to the **LLM Reasoning** tab and answers back to **Conversation** (only if one of those two tabs is showing). A server that ignores `stream: true` and returns one JSON body is still handled.
- HTTP operations run in a background worker so the Tkinter event loop remains responsive.

### Conversation and UI

- Chat display is tabbed: **Conversation** shows only the LLM response, and **LLM Reasoning** shows only the model's reasoning. All reasoning from the model (`reasoning_content`, `reasoning`, or `thinking` fields) goes to the reasoning tab, never mixed into the response. The main frame is gridded so only the notebook expands on resize — the message input and **Send** button stay pinned and visible at any window size. **New Chat**, **Copy Last Response**, **Copy Last Reasoning**, **Copy Conversation** (includes reasoning, labelled), and **Ctrl+Enter** to send.
- Optional Markdown rendering of headings, emphasis, inline/code blocks, blockquotes, lists, links, and basic tables using `markdown-it-py`.
- Conversation history is kept **in memory for the current session**, not written to a chat-history file.
- Status bar reports activity, errors, and token usage if supplied by the LLM API.

### Image attachments

- Attach up to **10** images per request; supported formats: PNG, JPEG, WebP and GIF.
- Each image must be nonempty and no larger than **20 MiB**.
- Images are base64-encoded as `data:<mime>;base64,...` and sent in `image_url` content parts of a Chat Completions message.
- Attaching images switches the request to **Chat** mode. The selected model/server must actually support vision input.
- No image-processing package is required by this implementation.

### Webpage retrieval

- When enabled, URLs in the prompt are detected and fetched **before** the LLM call. By default, fetching uses plain `requests` — no browser, Chromium, or JavaScript execution.
- **Fetch dynamic website** (unchecked by default): fetch with `crawl4ai` in Chromium instead, for JavaScript-rendered pages. Slower, needs `crawl4ai` + `crawl4ai-setup`, and if the library is missing each URL degrades to a per-URL error rather than aborting the Send. Unchecked keeps the plain path (no browser dependency at all).
- Processes at most **10 URLs**, at most **2 MiB downloaded per page**, up to **12,000 extracted characters per page** and **40,000 characters total**.
- Accepts HTTP/HTTPS only; blocks URL credentials and unsupported content types. Redirects (max 5) are re-validated per hop, and credential headers are recomputed per hop, so auth never leaks to a different host.
- HTML is reduced to plain text (scripts/styles dropped); JSON is pretty-printed; XML and plain text are returned as text. Fetched content is embedded as explicitly untrusted reference material in the prompt.
- Uncredentialed URLs must resolve to global (public) addresses. A URL whose host matches a stored credential (e.g. `jira.lge.com` on an intranet) skips that check — you explicitly configured the host.
- This is **URL retrieval**, not a search engine. DNS checks alone are not complete SSRF protection; apply network-level egress controls in untrusted environments.

### Authenticated webpage retrieval

Login-walled URLs are fetched with per-host credentials stored in the **Credentials** tab, in `~/.credentials/credentials.json` (atomic write, `icacls` owner-only on Windows, mode `0600` elsewhere). Modelled on `bookmarks_tool`: one host per entry (exact host, or `*.example.com` for subdomains), one secret, three types. The store is reloaded on every Send, so entries can be added, edited, or deleted without restarting. The most specific matching host wins. Secrets are never shown in the UI and never sent to the LLM — only as HTTP headers to the matching host.

| Type | Stored data | How it is applied |
| --- | --- | --- |
| `bearer` | Secret | `Authorization: Bearer …` (GitHub token, Jira personal access token) |
| `basic` | Username + secret | `Authorization: Basic base64(username:secret)` (Jira email + API token) |
| `header` | Secret + header name | `<Header>: <secret>` (GitLab `PRIVATE-TOKEN`, API keys) |

Example — LGE Jira (`jira.lge.com`): label `LGE Jira`, host `jira.lge.com`, type `basic`, username your LGE email, secret your Jira API token. Headers are sent per request (plain mode) or per browser context (dynamic mode), only to URLs matching that host.

In the default (plain) mode there is no browser, so prefer **REST API URLs**, which work with header auth:

| Service | Example URL to paste | Credential type |
| --- | --- | --- |
| Jira | `https://jira.lge.com/rest/api/2/issue/KEY-123` | `basic` (email + API token) |
| GitLab | `https://git.lge.com/api/v4/projects/1` | `header` (`PRIVATE-TOKEN`) or `bearer` |
| Confluence (Collab) | `https://collab.lge.com/rest/api/content/12345?expand=body.storage` | `basic` or `bearer` |

HTML issue/page URLs usually return a login page instead: form/session login, MFA and CAPTCHAs are not supported, and JavaScript-rendered content is not executed. If an API URL returns `401`/`403`, check the credential for that host.

### MCP tool discovery and execution

- Supports **streamable HTTP** MCP tools server and **stdio** MCP tools server configured in `mcp_servers.json`.
- **Get MCP Tools** connects to enabled servers and discovers tools, descriptions and input JSON Schemas.
- Select tools using Ctrl/Shift, then **Edit Arguments** as JSON; the dialog checks required fields but does not perform full JSON Schema validation.
- Up to **10 tools** can be selected for one LLM request.
- **Send** shows an explicit confirmation dialog before executing selected tools. Tools execute **sequentially** in the background, with a **60-second** per-operation timeout.
- Results (success/failure and text/structured content) are added to the LLM prompt, capped at **12,000 characters per result** and **40,000 total**. Binary MCP image/audio content is not injected.
- MCP execution is **pre-request, user-driven**. There is no model-driven function-calling loop or automatic tool choice.

### Generation parameters and presets

- Enable or disable individual parameters; disabled parameters are omitted from the request.
- Controls include `max_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `typical_p`, `min_tokens`, frequency/presence/repetition penalties, `seed`, `n`, `logprobs`, `top_logprobs`, `logit_bias`, `stop`, `response_format` and `user`.
- Presets: **Balanced**, **Precise**, **Creative**, **Coding**, plus **Custom**.
- **Advanced API Parameters** merges an arbitrary JSON object into the request for provider-specific fields; `model`, `messages`, `prompt`, and `stream` cannot be overridden there.
- Edit the system prompt; **Preview Request**, **Save Parameters**, and **Reset Defaults** are available.
- Provider support varies: only enable parameters your LLM endpoint accepts. Advanced JSON can override regular generation fields.

### Context management

- Client-side approximate token estimation (default **4 characters/token**) with a configurable context window (default **32,768**) and reserved output budget (default **8,192**).
- Optionally trims oldest history messages to fit the estimated input budget; recent-message preference is advisory and budget wins.
- If automatic trimming is disabled and the estimate exceeds budget, the request fails locally with an explanatory error.
- This does **not** alter the model's real server-side context limit; image tokens are only approximated.

### Example local MCP server

`local_mcp_tools_server.py` uses `FastMCP` and provides:

| Tool | Inputs | Output / behavior |
| --- | --- | --- |
| `hello` | `name` (default `User`) | Greeting text. |
| `calculator` | `a`, `b`, `operation` (`add`, `subtract`, `multiply`, `divide`) | Structured result or error, including divide-by-zero handling. |
| `get_system_info` | None | Hostname, OS/release/version, architecture, processor, Python version. |
| `get_current_time` | None | Local date, time, timezone and ISO datetime. |

The server binds to **127.0.0.1:8000**, exposes **`/mcp`**, and runs with **streamable HTTP** transport.

## 3. Architecture diagrams (PlantUML)

The following diagrams are source code suitable for a PlantUML renderer, IDE plugin, or CI documentation pipeline.

### 3.1 System context: overview

```plantuml
@startuml
!pragma layout smetana
skinparam componentStyle rectangle
actor "Desktop user" as User
rectangle "Local LLM Chat application\n(Tkinter / Python)" as App
cloud "OpenAI-compatible\nLLM service" as LLM
cloud "Public websites" as Web
rectangle "MCP tools server" as MCP
folder "Local configuration\nJSON + ~/.env" as Config
User --> App : Chat / attach images / select tools
App --> LLM : HTTP /v1/models, /v1/chat/completions, /v1/completions
App --> Web : HTTP(S) fetch explicit URLs
App --> MCP : MCP streamable HTTP or stdio
App --> Config : Read / write settings and key
@enduml
```

### 3.2 Container/component architecture

```plantuml
@startuml
skinparam componentStyle rectangle
package "local_llm_chat.py" {
  [Tkinter GUI] as GUI
  [ParameterManager] as Params
  [MarkdownTextRenderer] as Renderer
  [Background worker + event queue] as Worker
  [Web retrieval + text extraction] as Fetch
  [CredentialStore] as Creds
  [MCPManager] as Manager
  [Context estimator + trim_history] as Context
  [Image base64 encoder] as Images
  [LLM HTTP requests client] as API
}
package "local_mcp_tools_server.py" {
  [FastMCP server] as Server
  [hello / calculator / system info / time] as Tools
}
database "llm_parameters.json" as JSON
file "mcp_servers.json" as MCPJSON
file "~/.env" as ENV
file "~/.credentials/credentials.json" as CredFile
cloud "LLM API" as LLM
cloud "Public URLs" as URLs
GUI --> Params
GUI --> Renderer
GUI --> Worker : Start thread
Worker --> Fetch
Fetch --> Creds : Match host, load credentials
Creds --> CredFile
Worker --> Manager
Worker --> Context
Worker --> Images
Worker --> API
Params --> JSON
Manager --> MCPJSON
GUI --> ENV : API key load/save
Fetch --> URLs
API --> LLM
Manager --> Server : MCP over HTTP
Server --> Tools
Worker --> GUI : queue events, processed by root.after
@enduml
```

### 3.3 End-to-end Send sequence

```plantuml
@startuml
actor User
participant "Tkinter UI" as UI
participant "Background worker" as W
participant "Web retrieval" as Web
participant "MCPManager" as MCP
participant "Context manager" as Ctx
participant "LLM API" as LLM
User -> UI : Enter prompt, optional images / tools
UI -> UI : Validate settings and arguments
opt MCP tools selected
  UI -> User : Confirm tool execution
  User --> UI : Approve
end
UI -> W : Start daemon thread (send)
opt Web retrieval enabled and URLs found
  W -> Web : Fetch and extract public URL text
  Web --> W : Untrusted webpage context
end
opt MCP tools selected
  loop Each selected tool (sequential)
    W -> MCP : call_tool(name, arguments)
    MCP --> W : Result or error
  end
  W -> W : Format untrusted MCP result context
end
W -> Ctx : Estimate tokens / trim old history
Ctx --> W : Trimmed messages or error
W -> W : Encode attachments as data URLs (Chat only)
W -> LLM : POST completion request (stream=true)
LLM --> W : SSE deltas (answer and reasoning)
W -> UI : Queue answer_delta / reasoning_delta, status or error
UI -> UI : Render Markdown; update in-memory history
UI --> User : Show response and usage
@enduml
```

### 3.4 MCP discovery, configuration and execution details

```plantuml
@startuml
actor User
participant "MCP Tools tab" as UI
participant "MCPManager" as M
collections "mcp_servers.json" as Config
participant "MCP server" as Server
participant "LLM worker" as Worker
User -> UI : Get MCP Tools
UI -> M : discover_tools()
M -> Config : Read enabled server definitions
loop Each enabled server
  M -> Server : Connect (HTTP or stdio), initialize
  M -> Server : list_tools(cursor) until complete
  Server --> M : Names, descriptions, inputSchema
end
M --> UI : Tools + connection errors
User -> UI : Select tools / edit JSON arguments
UI -> UI : Check required keys
User -> UI : Send
UI -> User : Confirm selected tool calls
User --> UI : Approve
UI -> Worker : Selected tool definitions + arguments
Worker -> M : execute_tools()
loop Each selected tool
  M -> Server : call_tool(arguments)
  Server --> M : structuredContent / content / isError
end
M --> Worker : Results with success flags
Worker -> Worker : Limit and inject text as untrusted context
@enduml
```

### 3.5 Deployment topology

```plantuml
@startuml
node "User PC (Python 3.10+)" {
  artifact "local_llm_chat.py" as Client
  artifact "local_mcp_tools_server.py" as Server
  file "mcp_servers.json" as Config
  file "llm_parameters.json" as Params
  file "User home: .env" as Env
  Client --> Server : 127.0.0.1:8000/mcp\nstreamable HTTP
  Client --> Config
  Client --> Params
  Client --> Env
}
node "LLM host (local or LAN)" {
  component "OpenAI-compatible API\n:11234 by default" as LLM
}
cloud "Public Internet" as Internet
Client --> LLM : HTTP /v1/*
Client --> Internet : HTTP(S) public URL fetch
@enduml
```

## 4. Installation

**Requirements:** Python **3.10+**, pip, Tkinter available in the Python installation, an accessible OpenAI-compatible LLM service, and network access to any configured MCP tools server or public URLs. Python 3.11 is a reasonable choice on Windows.

Create `requirements.txt`:

```txt
requests
httpx
python-dotenv
markdown-it-py
mcp
crawl4ai
```

From the folder containing the scripts, on **Windows PowerShell**:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For **Windows CMD**, activate with `.venv\Scripts\activate.bat`; on Linux/macOS use `source .venv/bin/activate`. Tkinter is part of many Python distributions but may need an OS-specific package on Linux.

Check imports:

```powershell
python -c "import requests, httpx, dotenv, markdown_it, mcp, tkinter; from mcp.server.fastmcp import FastMCP; print('Imports OK')"
```

## 5. Quick start

1. In terminal A, start the example MCP tools server (Optional):

   ```powershell
   python local_mcp_tools_server.py
   ```

2. In terminal B, start the GUI:

   ```powershell
   python local_llm_chat.py
   ```

3. Enter the LLM **IP / Host**, **Port**, and optional **API Key**. The script's defaults are host `10.220.49.156`, port `11234`, and preferred model `muse-glimmer-1.5`; replace these with your own reachable service settings.
4. Click **Get Models**, choose a model, type a message and click **Send** or press **Ctrl+Enter**.
5. To use MCP, open the **MCP Tools** tab, configure a server as below, click **Get MCP Tools**, select a tool, edit its arguments, then send a prompt and approve the confirmation.
6. To use webpage retrieval, keep **Automatically retrieve webpage content from URLs** checked and include a URL in your message. For intranet/login-walled sites, add a per-host credential in the **Credentials** tab first (e.g. `jira.lge.com`, type `basic`, email + API token); it is reloaded on each Send. Prefer REST API URLs over HTML pages (see "Authenticated webpage retrieval"). Check **Fetch dynamic website** only for JavaScript-rendered pages.
7. To use vision, choose a vision-capable model and **Attach Images** in Chat mode.

### Example `mcp_servers.json`

Save next to `local_llm_chat.py`:

```json
{
  "servers": {
    "local_tools": {
      "transport": "streamable_http",
      "url": "http://127.0.0.1:8000/mcp",
      "enabled": true
    }
  }
}
```

**Note:** Clicking **Open Config** for the first time creates a similar example with `"enabled": false`. Change it to `true`, save the file, and discover tools again. For stdio servers, use `"transport": "stdio"`, `"command"`, `"args"`, and optional `"env"` fields. For HTTP servers, optional `"headers"` are supported. Remote MCP HTTP URLs must use HTTPS; plain HTTP is permitted only for localhost loopback addresses.

## 6. Configuration and defaults

| Setting | Default / behavior |
| --- | --- |
| LLM base URL | `http://10.220.49.156:11234/v1` |
| Preferred model | `muse-glimmer-1.5` if discovered; otherwise first model |
| API key variable | `COPILOT_PROVIDER_API_KEY` in `~/.env` |
| Default `max_tokens` | `8192`, enabled |
| Default `temperature` | `0.2`, enabled |
| Context window | `32768` estimated tokens |
| Reserved output | `8192` tokens |
| Token estimate | `4` characters/token |
| Auto trim | Enabled |
| Recent messages preference | `4` (not guaranteed) |
| LLM request timeout | `120` seconds |
| MCP operation timeout | `60` seconds |
| MCP tools per request | `10` maximum |
| Images per request | `10` maximum, `20 MiB` each |
| Web URLs | `10` maximum, HTTP(S); uncredentialed non-public destinations blocked |
| Credentials | `~/.credentials/credentials.json`; host-matched, reloaded on every Send |

`llm_parameters.json` and `mcp_servers.json` live beside the client script. The API key is saved in the home directory's `.env` file, not in `requirements.txt` or MCP configuration. Avoid committing secrets or private MCP headers to source control.

## 7. Internal request processing

1. **UI validation:** Checks prompt/images, selected model, host/port, parameters, MCP selection and JSON arguments.
2. **User approval:** If MCP tools are selected, displays the exact selected tools/arguments and asks for confirmation.
3. **Background work:** Starts a daemon thread and communicates progress through a `queue.Queue` polled by `root.after(100, ...)`.
4. **Web context:** Retrieves explicit URLs from the prompt if enabled, truncates extracted text, and marks it untrusted.
5. **MCP context:** Executes selected tools, captures success/errors, and marks results untrusted.
6. **Context budget:** Estimates message size and trims older conversation turns if necessary.
7. **Payload:** Constructs Chat messages (including image data URLs) or a plain Completions prompt; merges enabled and advanced parameters.
8. **LLM response:** Sends a streamed `requests.post` from the worker thread; checks HTTP status and routes answer deltas to the Conversation tab and reasoning deltas (`reasoning_content`/`reasoning`/`thinking`) to the LLM Reasoning tab. Reasoning is kept out of `history` — it is display-only and is not sent back in later requests.
9. **UI update:** On completion, re-renders the finished answer with Markdown and the reasoning tab from stored display history; stores only history actually sent plus the latest exchange, and reports token usage when present. On failure, discards any partial streamed text and restores the unsent prompt and attachments.

## 8. Security, constraints and known limitations

- **Transport:** The LLM client builds an `http://` URL, including for non-loopback hosts. If using a bearer key across a network, protect the connection with a trusted tunnel/reverse proxy or change the client to support HTTPS. Do not send production secrets over untrusted plaintext networks.
- **MCP side effects:** MCP tools may read or change local/external systems. Review the confirmation dialog and server permissions. Confirmation is per send, not an execution sandbox.
- **Prompt injection:** External web/MCP text is labeled untrusted, but a system-prompt warning alone is not a hard isolation boundary.
- **Web fetching:** Default mode has no browser/JavaScript — HTML is reduced to server-rendered text; use REST API URLs for Jira/Git/Collab. **Fetch dynamic website** (off by default) renders with crawl4ai/Chromium for JS pages. Authenticates only via stored per-host credentials (bearer/basic/custom header); sites requiring form login, MFA, or CAPTCHAs are not supported. DNS rebinding protection requires network enforcement beyond application checks.
- **Provider compatibility:** Model discovery, generation parameters, multimodal messages and usage fields depend on the target OpenAI-compatible server.
- **No automatic agent loop:** MCP tool invocation is manual, selected before the LLM request. Tool outputs are reference context rather than native tool-call messages.
- **Reasoning availability:** The LLM Reasoning tab only shows what the server exposes; models/servers that return no reasoning field leave it empty. Usage is reported only when the server sends it in a stream chunk.
- **No durable chat storage:** Chat history is in memory; **Copy Conversation** can export it to the clipboard.
- **No exact token accounting:** Context estimation uses character counts, not a model tokenizer.
- **No full MCP JSON Schema validation:** The argument editor only checks required argument names.
- **MCP result handling:** Text and structured content are injected; image/audio binary payloads are represented by placeholders.
- **Platform details:** The UI uses Segoe UI/Consolas fonts and `os.startfile` on Windows, with a browser fallback elsewhere.

## 9. Troubleshooting

| Symptom | Check |
| --- | --- |
| **Get Models** fails | Confirm LLM service is running, host/port reachable, `/v1/models` supported, and API key valid. |
| No model supports images | Use a vision-capable model and Chat endpoint; dependency installation alone does not add vision support. |
| **Get MCP Tools** returns no tools | Start `local_mcp_tools_server.py`; enable the server in `mcp_servers.json`; check `http://127.0.0.1:8000/mcp`. |
| MCP call fails | Verify selected tool arguments and JSON types, server permissions, transport and timeout. |
| HTTP 400 on completion | Disable unsupported generation parameters or adjust advanced JSON to match your provider. |
| Context budget exceeded | Enable automatic trimming, shorten prompt/attachments, or adjust context budget within real model limits. |
| URL retrieval fails | Check DNS resolution, HTTP(S) port, content type, page size, and redirects. If a Jira/Git/Collab page returns a login page or `401`/`403`, paste its REST API URL and verify the per-host credential. |
| Tkinter import fails | Install a Python distribution with Tcl/Tk support (or your OS's Tk package). |

## 10. Suggested project layout

```text
local-llm-chat/
├── local_llm_chat.py
├── local_mcp_tools_server.py
├── requirements.txt
├── README.md
├── mcp_servers.json          # created/configured locally
└── llm_parameters.json       # generated on save

~/.env                       # API key, outside project folder
~/.credentials/credentials.json  # website credentials, outside project folder
```

## 11. Future enhancements (not implemented)

Potential improvements include HTTPS-configurable LLM endpoints, durable conversation export/import, precise model-specific token counting, complete JSON Schema validation for MCP inputs, and native model-driven MCP tool calling.

---

**Implementation reference:** `local_llm_chat.py` and `local_mcp_tools_server.py`. The PlantUML diagrams above are editable architecture source, not screenshots of an automatically generated runtime trace.
