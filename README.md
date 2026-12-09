# stenel

`stenel` 是 macOS（Apple Silicon）上的**实时语音转写包**：把麦克风或系统音频的识别结果，**就地写入你当前正在编辑的 Emacs 缓冲区**，并以三方合并（3-way merge）的方式让你逐块采纳/拒绝纠错建议。

- **`stenel-mic`**：物理麦克风 HAL 采集 + 独立进程音频 Tap 作为回声参考 + WebRTC **AEC3** 回声消除，`sonora` **NS（Moderate）+ AGC2** 会议室远场增益增强，48 kHz 全链路；**Silero + GTCRN 侧链**双 VAD，配合 **Pipecat Smart Turn v3.2** 做语义判停。
- **`stenel-audio`**：全局系统音频（视频/浏览器/播放器）采集，**Tap-Only、零麦克风 API**，GTCRN 降噪侧链。
- **`stenel-app`**：从当前正在发声的进程里挑一个 App 定向采集（同样零麦克风 API）。
- **就地三方合并**：流式本地 Paraformer INT8 预览 + **渐进两步回写**（`rev=101` 云端 ASR 先落地 → `rev=102` 跨句微批 LLM 纠错），差异以 hunk 形式叠加在原位文本上，`M-x stenel-accept-hunk` 逐块定稿。
- **本地 MLX 高精后端（可选）**：Apple Silicon 上由独立 `uv` 环境托管 `mlx-qwen3-asr`，Metal GPU 跑 **`Qwen3-ASR-1.7B-8bit`**（3 s 普通话+英文专词句子约 **0.39 s**，RTF ≈ 0.13）；`M-x stenel-install-mlx` 一键安装，不装就自动回退云端/本地 Paraformer。
- **普通话优先 + 统一热词表**：`stenel-mic-asr-language` 默认 `"zh"`（普通话强锚定，句中英文专名照常原样输出）；`~/.config/stenel/hotwords.txt` 一份热词表同时注入 ASR 与 LLM 纠错，杜绝「第一阶段拼对、第二阶段改错」。
- **0 ms 启动开销**：纯 Elisp autoload 命令，无 `:pre-build`、无 `load` 期副作用、零默认键位。
- **不可见**：Helper 只装在 `.noindex` 目录中（Spotlight/Alfred 不索引），`LSUIElement = true`（Dock 无图标）。
- **零常驻**：空闲 **60 秒**自动退出，退出后 **0 个后台进程 / 0 MB RSS**。

## v0.3.0 关键改进：本地 MLX `Qwen3-ASR-1.7B`（Apple Silicon Metal GPU）

> 协议向后兼容：`start_session` 新增的 `backend` / `mlx_model` / `language` / `hotwords_path` / `hotwords` 全部为可选字段，`status` 新增的 `asr_backend` 也是可选字段，旧的 Helper 与旧的桌面配置行为不变。

### 三个后端，自动择优

| `stenel-asr-backend` | 行为 | mode line |
| --- | --- | --- |
| `auto`（默认） | 已装本地 MLX 就用本机 Metal GPU，否则云端网关，再否则纯本地 Paraformer | `[MIC·MLX]` / `[MIC·AEC]` / `[MIC·OFFLINE]` |
| `mlx` | 强制本机 MLX；起不来只发一条非致命 `mlx_unavailable`，绝不阻断录音 | `[MIC·MLX]` |
| `cloud` | 维持原云端 HTTP 网关行为 | `[MIC·AEC]` |

- **一键安装独立运行时**（自建 `uv` venv，不污染系统 Python、不加任何 `.app`、不影响 TCC 身份）：

  ```elisp
  M-x stenel-install-mlx                    ; 默认安装 mlx-community/Qwen3-ASR-1.7B-8bit
  ;; 换模型（如 4-bit 1.61 GB / 0.6B，加 C-u 前缀提示输入）：
  C-u M-x stenel-install-mlx RET mlx-community/Qwen3-ASR-1.7B-4bit
  ```

  ```bash
  ./scripts/install.sh --mlx                       # 同上（命令行等价）
  ./scripts/install.sh --mlx --mlx-model mlx-community/Qwen3-ASR-1.7B-4bit
  ./scripts/install.sh --mlx-verify-only           # 只校验已装运行时
  ```

- **零常驻**：`StenelHelper` 通过 `stdin` 匿名管道持有 MLX 子进程租约，Helper 退出或被 `kill -9` 时管道 EOF，子进程 **< 50 ms** 内退出；停录空闲 60 s 后自动销毁，**0 MB / 0 进程**。
- **量级参考**（Apple M2 Pro 16 GB 实机）：权重 2.47 GB、活跃 GPU 2.49 GB、峰值 3.23 GB；缓存冷启动约 1.6 s + 0.5 s 预热；12 s 密集专词音频 **0.80 s**（RTF = 0.066）。

### 普通话优先

- `stenel-mic-asr-language` 默认 `"zh"`：既强锚定普通话，又完整保留句中英文专有名词（实测 7/7 专名 100% 正确）；设为 `nil` 即自动语种，或填 `"en"` / `"yue"`。
- `stenel-audio-asr-language` 默认 `nil`（视频/网课中英混杂，交给模型自动判定）。

### 统一英文专名热词表

一份文件同时喂给第一阶段 ASR（`system` 上下文）与第二阶段 LLM 纠错（`[GLOSSARY]` 区块），**会话第一句就生效**：

```bash
mkdir -p ~/.config/stenel
$EDITOR ~/.config/stenel/hotwords.txt
chmod 600 ~/.config/stenel/hotwords.txt
```

```text
# 一行一个，或逗号/分号分隔；# 开头为注释；去重保序，上限 200 词 / 1500 字符
Emacs, stenel, straight.el
Kubernetes, DeepSeek, MLX, Qwen, Core Audio
```

- 位置遵循 `$XDG_CONFIG_HOME`（默认 `~/.config/stenel/hotwords.txt`），可用 `STENEL_HOTWORDS_PATH` 或 `M-x customize-variable RET stenel-hotwords-file` 覆盖；
- 临时补充几个词：`(setq stenel-hotwords '("Emacs" "stenel" "Kubernetes"))`（与文件内容合并）；
- 只把**路径**和词条发给 Helper，**不读取也不打印**任何凭据。

## v0.2.0 关键改进

### 麦克风前端：`sonora` NS + AGC2、GTCRN 侧链 VAD

- **NS + AGC2**：处理链固定为 `HPF → AEC3 → NS(Moderate) → AGC2`。会议室远场语音常常只有 `-45 ~ -60 dBFS`，中等强度降噪先压，再由 AGC2 的自适应数字增益把语音拉到可用电平；AGC2 的增益受 RNN-VAD 门控，**安静段不会把噪声底抬上来**（测试断言：噪声底增益 < 2 dB，语音段增益显著）。
- **GTCRN 侧链 VAD**：`gtcrn_simple.onnx` 只跑**侧链副本**（Role = Silero-only），给 VAD 提供去噪后的打分素材；送给 ASR 的仍然是 `sonora` 处理后的主流，因此 ASR 永远不会拿到被增强器二次改形的音频。侧链模型缺失/推理失败时**零延迟旁路**并只上报一条非致命 `gtcrn_unavailable`。
- **Smart Turn v3.2 语义判停**：Pipecat `smart-turn-v3.2-cpu.onnx`（纯 Rust Whisper log-Mel 前端 + 静态 ORT C API，无新 crate、无第三方 `.dylib`）。尾部静音满 **384 ms** 时做一次模型判定：`prob ≥ 0.50` 判为句末，**384 ms 提前收口**（只留 6 帧尾巴）；`prob < 0.50` 判为句中停顿，把 hangover 上限延到 **1,280 ms**，不再把一句话从中间剪断。

### 渐进两步回写：`rev=101` 与 `rev=102`

- **`rev=101`**：句末一到就用云端 ASR 精修结果**先落地**，文本立即可见、可编辑，不必等 LLM。
- **`rev=102`**：纠错器把 `1 ~ 4` 句、`2.5 s` 窗口内的句子聚合成**跨句微批**，带只读 `[CONTEXT]` 上文 + `[TARGET]` 逐句行发送，返回的每条 verdict 再以 `rev ≥ 102` 叠加为新的 hunk。上下文只读、逐句校验，**不跨句改写**。

### 错误隔离：单句 400 不熔断整场会话

- 只有**全局**鉴权/计费/模型错误码才会进场级熔断（`code = "asr_paused"`）；普通 `400`/`422`/`DataInspectionFailed`/`InvalidParameter` 等**单句拒收**只降级该句（回退本地 Paraformer 文本），后续句照常走云端。
- 熔断发生时 mode line 显示 `[MIC·ASR-OFF]` / `[AUDIO·ASR-OFF]`（TAP 异常可叠加为 `[MIC·ASR-OFF·TAP?]`），**录音不中断**，会话边界自动复位。


## 系统要求

| 项 | 要求 |
| --- | --- |
| 操作系统 | macOS **14.2+**（Core Audio Process Tap API 下限） |
| 芯片 | Apple Silicon（`arm64`） |
| 编辑器 | GNU Emacs **31+**（macOS 原生窗口版） |
| 可选（源码构建） | Rust 工具链、Xcode Command Line Tools（`swiftc`）、Python 3 |

`*BSD`/Linux/Windows 不受支持：`stenel-*` 命令在非 `darwin` 系统上会直接 `user-error` 报错。

## 安装

### 1. Emacs 配置（`straight.el` + `use-package`）

```elisp
(when (eq system-type 'darwin)
  (use-package stenel
    :straight (:type git
               :host github
               :repo "Dragonshock/stenel"
               :files (:defaults "scripts" "bundle" "assets.sha256"))
    :commands (stenel-mic
               stenel-audio
               stenel-app
               stenel-stop
               stenel-toggle
               stenel-accept-hunk
               stenel-reject-hunk
               stenel-accept-clean-hunks
               stenel-reject-segment
               stenel-next-hunk
               stenel-prev-hunk
               stenel-install
               stenel-build-from-source
               stenel-install-mlx
               stenel-doctor)))
```

说明：

- **零 `:pre-build`**：拉取仓库时不会编译任何东西，启动 Emacs 也不会加载 Rust/Swift 产物。
- **零默认键位**：包内不定义 `global-set-key`、不定义 minor mode，需要你自己绑：

  ```elisp
  (keymap-set global-map "C-c s m" #'stenel-mic)
  (keymap-set global-map "C-c s a" #'stenel-audio)
  (keymap-set global-map "C-c s s" #'stenel-stop)
  ```

### 2. 首次安装（两种方式，二选一）

**方式 A：在 Emacs 里**

```
M-x stenel-install
```

会下载并校验 Release 里的 `StenelHelper.app`（含 SHA-256 校验）、准备 ONNX 模型，然后自动 `codesign`。

可选：想用完全本地的 Apple Silicon Metal GPU 高精识别，再补一次

```
M-x stenel-install-mlx
```

（`C-u` 前缀或传参可指定其他 `mlx-community` 模型；不装也能用，`stenel-asr-backend` 默认 `auto` 会自动回退云端/本地 Paraformer。）

**方式 B：命令行**

```bash
# 完整安装：Helper 应用 + 全部模型
./scripts/install.sh

# 只装/校验模型（Helper 已就绪、或只想预热模型缓存）
./scripts/install.sh --models-only

# 可选：本地 Apple Silicon Metal GPU ASR（独立 uv 环境 + Qwen3-ASR-1.7B-8bit）
./scripts/install.sh --mlx
./scripts/install.sh --mlx-verify-only

# Release 还没发布时：回退到本地源码构建
./scripts/install.sh --source-fallback
```

常用可选项：

```bash
./scripts/install.sh --install-dir "$HOME/.config/emacs/var/stenel.noindex" \
                     --models-dir  "${XDG_DATA_HOME:-$HOME/.local/share}/stenel/models" \
                     --verify-only
```

模型复用：`install.sh` 会先在你机器上找**哈希一致**的旧模型（先查 `${XDG_DATA_HOME:-$HOME/.local/share}/emacs-speech/models`，再查 `~/Library/Application Support/EmacsVideoSubHelper/models`、`~/Library/Application Support/EmacsMeetingHelper/models`，以及仓库内的 `assets/`），命中就用硬链接（跨卷时退化为软链接）接入，**0 重复下载**。

### 3. 云端凭据（可选，缺失也能用）

创建 `~/.config/stenel/credentials.env` 并收紧权限：

```bash
mkdir -p ~/.config/stenel
chmod 700 ~/.config/stenel
$EDITOR ~/.config/stenel/credentials.env
chmod 600 ~/.config/stenel/credentials.env
```

```dotenv
CTAIGW_BASE_URL=https://api.your-asr-gateway.example/v1
CTAIGW_API_KEY=your-asr-api-key-placeholder
CORRECTION_API_BASE=https://api.your-llm-gateway.example/v1
CORRECTION_API_KEY=your-llm-api-key-placeholder
```

- 文件位置遵循 `$XDG_CONFIG_HOME`：默认 `~/.config/stenel/credentials.env`，可用 `STENEL_CREDENTIALS_PATH` 覆盖，或用 `M-x customize-variable RET stenel-credentials-file`。
- 找不到主文件时，会**只读**回退到 `~/.config/emacs-speech/credentials.env`，再回退到 `~/.config/emacs-meeting/credentials.env`（旧版用户的迁移路径）。
- **没有任何 API Key 时不会阻塞录音**：自动降级为纯本地离线 Paraformer INT8 转写（只做流式识别，不做云端精修/LLM 纠错）。
- 凭据**绝不出现在 Helper 的命令行参数里**（Helper 唯一支持的运行时参数是 `--log-file`），也不进入 Emacs Lisp 堆。

### 4.（推荐）持久本地签名，保住 TCC 授权

ad-hoc 签名（`-`）每次重建都会换 CDHash，macOS 会重新要求你授权麦克风/系统录音。一次性创建本地自签证书即可稳定下来：

```bash
./scripts/setup-codesign.sh
# 之后可显式导出（安装/构建脚本也会自动探测 "Stenel Local Signer"）
export STENEL_CODESIGN_ID="$(security find-identity -v -p codesigning | awk '/Stenel Local Signer/ {print $2; exit}')"
```

签名不带 `--options runtime`（Hardened Runtime），因此本地 TCC 归属保持稳定。

### 5. 源码构建（进阶）

```bash
./scripts/fetch-sherpa-onnx.sh      # 拉取 sherpa-onnx v2.0.3 arm64 静态库（已存在则跳过）
./scripts/build-app.sh --install    # cargo release + swiftc + otool 校验 + 签名 + 原子安装
./scripts/build-app.sh --release-tarball   # 额外产出 dist.noindex/stenel-helper-v<VER>-arm64-macos.tar.gz(.sha256)
```

在 Emacs 内等价操作：`M-x stenel-build-from-source`。

构建门禁（`build-app.sh` 内置，失败即终止）：

1. `otool -L` 必须**只有系统动态库**（`/System/Library/`、`/usr/lib/`），任何第三方 `.dylib` 都算失败；
2. 二进制字符串表里出现个人绝对家目录路径即失败（上游预编译 `sherpa-onnx` 静态库中自带的 GitHub Actions CI 工作目录除外）。

## 命令一览

全部 15 个交互命令，均为普通 `M-x` 命令，无键位、无前缀。

### 采集控制（5）

| 命令 | 作用 |
| --- | --- |
| `stenel-mic` | 麦克风模式：物理麦克风 + AEC3 回声消除 + NS/AGC2 远场增益，Silero+GTCRN 侧链 VAD 与 Smart Turn v3.2 语义判停，实时转写进当前可写缓冲区 |
| `stenel-audio` | 系统音频模式：全局 Tap 采集（排除 Helper 自身），零麦克风 API |
| `stenel-app` | 选择模式：列出正在发声的 App，选一个定向采集 |
| `stenel-stop` | 优雅停止（尾部音频排空与收尾转写）；排空中再调一次则强制停止 |
| `stenel-toggle` | 当前缓冲区在“录制/停止”间切换；空闲时启动最近一次用过的模式 |

### 就地三方合并（6）

| 命令 | 作用 |
| --- | --- |
| `stenel-accept-hunk` | 采纳光标所在 hunk 的纠错建议 |
| `stenel-reject-hunk` | 拒绝光标所在 hunk，保留当前文本 |
| `stenel-accept-clean-hunks` | 一次性采纳所有无冲突的干净 hunk |
| `stenel-reject-segment` | 拒绝整段（该转写片段的所有建议） |
| `stenel-next-hunk` | 跳到下一个 hunk |
| `stenel-prev-hunk` | 跳到上一个 hunk |

### 安装与自检（4）

| 命令 | 作用 |
| --- | --- |
| `stenel-install` | 安装/升级 Helper 与模型（下载 + SHA-256 校验 + 签名） |
| `stenel-build-from-source` | 从本仓库源码构建并安装 Helper |
| `stenel-install-mlx` | 可选：安装本机 MLX `Qwen3-ASR-1.7B` 运行时（独立 `uv` 环境，异步不阻塞） |
| `stenel-doctor` | 体检：Helper 版本、签名、`otool -L` 依赖、`.noindex` 索引状态、模型 SHA-256、本地 MLX 运行时与 `hotwords.txt`、IPC socket 健康度 |

## 可配置变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `stenel-asr-model` | `"qwen-audio-3.0-asr-flash"` | 云端 ASR 精修模型 ID |
| `stenel-asr-backend` | `auto` | ASR 后端：`auto`（本机 MLX 优先，回退云端/本地）、`mlx`（强制本机 Metal GPU）、`cloud`（云端网关） |
| `stenel-mlx-asr-model` | `"mlx-community/Qwen3-ASR-1.7B-8bit"` | 本机 MLX 模型仓库或本地路径（可换 4-bit / 0.6B） |
| `stenel-mic-asr-language` | `"zh"` | 麦克风模式语种：`"zh"` 普通话优先；`nil` 自动；也可填 `"en"` / `"yue"` |
| `stenel-audio-asr-language` | `nil` | 系统音频模式语种：默认自动判定 |
| `stenel-hotwords-file` | `nil` | 统一热词表路径；`nil` = `~/.config/stenel/hotwords.txt` |
| `stenel-hotwords` | `nil` | 额外英文专名列表（与文件内容合并，如 `'("Emacs" "stenel")`） |
| `stenel-mic-correction-model` | `nil` | 麦克风模式第二段 LLM 纠错模型；`nil` = 只做云端 ASR 精修 |
| `stenel-audio-correction-model` | `"deepseek-v4.1-flash-1017"` | 系统音频模式的 LLM 纠错模型 |
| `stenel-default-mode` | `mic` | `stenel-toggle` 在从未跑过会话时启动的模式（`mic` / `audio`） |
| `stenel-helper-app` | `nil` | 自定义 `StenelHelper.app` 路径；`nil` = 用默认隐藏目录里的那份 |
| `stenel-models-dir` | `nil` | 模型根目录；`nil` = `${XDG_DATA_HOME:-~/.local/share}/stenel/models` |
| `stenel-credentials-file` | `nil` | 凭据文件路径；`nil` = `~/.config/stenel/credentials.env`，缺失时按回退链查找 |

Helper 侧的少量环境变量（一般无需设置）：`STENEL_MODELS_DIR`、`STENEL_CREDENTIALS_PATH`、`STENEL_IDLE_EXIT_SECS`（默认 `60`）、`STENEL_IPC_SOCKET_DIR`、`STENEL_GTCRN_MODEL_PATH`、`STENEL_SMART_TURN_MODEL_PATH`。

本地 MLX / 热词相关（一般用默认值即可）：`STENEL_MLX_VENV_DIR`（默认 `${XDG_DATA_HOME:-~/.local/share}/stenel/mlx-venv`）、`STENEL_MLX_PYTHON`、`STENEL_MLX_SCRIPT`、`STENEL_HOTWORDS_PATH`（默认 `${XDG_CONFIG_HOME:-~/.config}/stenel/hotwords.txt`）。MLX 回环接口的 Bearer Token 由 Helper 在每次拉起子进程时随机生成，只经环境变量传入，**绝不出现命令行参数、也不会进日志或 Emacs Lisp**。

`STENEL_SMART_TURN_MODEL_PATH` 可显式指定 Smart Turn v3.2 语义判停模型（默认在模型目录下按哈希查找 `smart-turn-v3.2-cpu.onnx`）；找不到时 Helper 自动退化为固定 hangover 句末检测，录音不中断。该模型已纳入 `scripts/install.sh` 的下载/校验清单（6/6 必装模型之一），并被 `M-x stenel-doctor` 逐一校验 SHA-256。

## 架构：隐藏 Helper、隐私与生命周期

```
~/.config/emacs/var/stenel.noindex/
├── StenelHelper.app                 # LSUIElement 隐藏 Helper（Spotlight 不索引）
│   └── Contents/MacOS/stenel-helper # 单一可执行文件，无第三方 .dylib
├── helper.log                       # Swift + Rust 合并日志（0600）
└── VERSION
<DARWIN_USER_TEMP_DIR>/st-v1/
├── s.sock                           # 短路径 UDS（Unix domain socket）
└── helper.lock                      # 单实例 flock
```

- **一个 Helper，两种采集**：`stenel-mic` 走物理麦克风 HAL + 私有 Tap 聚合设备做回声参考；`stenel-audio`/`stenel-app` 走 **Tap-Only** 路径，代码里**没有任何 AVFoundation/麦克风调用**，物理上没有偷录麦克风的可能。
- **0 ms 停止**：`stenel-stop` 只发一条 IPC 命令，Helper 立刻同步销毁所有 Core Audio IOProc、移除属性监听、拆掉 Tap/聚合设备并释放 App Nap 断言，硬件路径不留残余。
- **60 s 空闲自退**：无会话时 Helper 自行有序退出（`STENEL_IDLE_EXIT_SECS` 可调），退出后 0 后台进程 / 0 MB RSS。
- **MLX 旁挂进程（可选）零残留**：MLX 运行时是 Helper 的子进程，Helper 经 `stdin` 管道持有租约——正常退出、60 s 空闲退出或被 `kill -9` 时管道 EOF，子进程 **< 50 ms** 内 `os._exit(0)` 释放全部 GPU/CPU 内存，不会留下僵尸进程。
- **UDS EOF 断连清理**：Emacs 崩溃或被 `kill -9` 时 socket 直接 EOF，Helper 检测到即完成同样的有序收尾，不会有孤儿进程或残留聚合设备。
- **私有优先**：识别与纠错只发往你配置的网关；没有 Key 就完全本地跑 Paraformer INT8，模型文件带 SHA-256 校验后才落地。
- **权限归属清晰**：TCC 弹窗归属 `Stenel Helper`（不是 Emacs），升级/重签不会把授权记到别的 App 上。

## 故障排查

1. **先跑体检**

   ```
   M-x stenel-doctor
   ```

   会输出 Helper 版本、代码签名与 `otool -L` 依赖、`.noindex` 索引状态、模型 SHA-256 校验结果、本地 MLX 运行时（venv / sidecar 脚本）与 `hotwords.txt` 状态、IPC socket 是否健康。

2. **看日志**

   ```bash
   tail -n 200 ~/.config/emacs/var/stenel.noindex/helper.log
   ```

   日志前缀：`[StenelHelper]`。Swift 与 Rust 的 stderr 都被 `dup2` 重定向到这里。

3. **权限**

   - 麦克风模式：**系统设置 → 隐私与安全性 → 麦克风** 里允许 **`Stenel Helper`**。
   - 系统音频模式：**系统设置 → 隐私与安全性 → 录屏与系统录音 → 仅系统录音** 里允许 **`Stenel Helper`**。
   - 授权后若仍报“外放参考流持续全零”，先确认输出设备真的在发声（静音/音量 0/蓝牙未连上都会触发该提示）。

4. **权限反复被要求 / 每次重装都要重新授权**

   说明当前是 ad-hoc 签名。执行一次 `./scripts/setup-codesign.sh`，再用 `M-x stenel-build-from-source` 或 `./scripts/install.sh` 重装即可稳定。

5. **Helper 起不来 / 端口被占**

   ```bash
   ls -l "${DARWIN_USER_TEMP_DIR}/st-v1/"
   pgrep -fl stenel-helper
   ```

   正常情况下同一时刻只有一个 Helper（`st-v1/helper.lock` 单实例 flock）；已有实例在运行时，新进程会以状态码 0 静默退出，这是设计行为。

6. **想彻底重来**

   ```bash
   rm -rf ~/.config/emacs/var/stenel.noindex
   ./scripts/install.sh --models-only   # 模型保留在 XDG 数据目录，不用重下
   ./scripts/install.sh
   ```

7. **本机 MLX 装了但没用上**

   - `M-x stenel-doctor` 的 `[2] Models, Local MLX Runtime & Hotwords` 段会显示 `MLX runtime venv`（`<venv>/bin/python`）与 `MLX sidecar script` 是否存在；缺了就再跑一次 `M-x stenel-install-mlx`。
   - 确认 `stenel-asr-backend` 不是 `cloud`；用本机后端时 mode line 会出现 `[MIC·MLX]` / `[AUDIO·MLX]`。
   - 若本机后端起不来，Helper 只发一条非致命 `mlx_unavailable` 并自动回退云端（有 Key）或纯本地 Paraformer，录音不会中断。

## 参与贡献

克隆后启用隐私与清洁仓库门禁（一次即可）：

```bash
ln -sf ../../scripts/pre-push .git/hooks/pre-push
```

`pre-push` 会拒绝以下推送：

1. 个人绝对家目录路径（`/Users/<name>`、`/home/<name>`）；
2. 真实邮箱地址（常见占位形式豁免）；
3. 硬编码的 API Key / secret / token（占位符与测试常量豁免）；
4. 被跟踪的二进制与产物：`.app/`、`.a`、`.dylib`、`.onnx`、`.elc`、`.eln`、`credentials.env`；
5. 单个文件超过 512 KB。

提交前建议本地先过一遍：

```bash
bash -n scripts/*.sh scripts/pre-push
python3 -m py_compile bundle/make-icon.py scripts/stenel-mlx-asr.py
cargo test
```
