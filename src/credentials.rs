//! Shared credentials resolution, graceful offline degradation, and unified model asset path
//! lookup for the `stenel-core` Rust engine.
//!
//! Zero hardcoded user home paths: all home-relative defaults are derived strictly from
//! `std::env::var_os("HOME")` / `XDG_CONFIG_HOME` / `XDG_DATA_HOME`.

use std::collections::{HashMap, HashSet};
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

/// Default cloud ASR gateway base URL.
pub const DEFAULT_ASR_BASE_URL: &str = "https://ai.ctaigw.cn";

/// Default LLM corrector gateway base URL.
pub const DEFAULT_CORRECTION_API_BASE: &str = "https://ai.ctaigw.cn";

/// Canonical Silero VAD 16 kHz ONNX filename.
pub const SILERO_VAD_FILENAME: &str = "silero_vad_16k.onnx";

/// Canonical GTCRN causal speech denoiser ONNX filename (audio mode sidechain).
pub const GTCRN_MODEL_FILENAME: &str = "gtcrn_simple.onnx";

/// Canonical Pipecat Smart Turn v3.2 semantic end-of-turn ONNX filename (mic mode).
pub const SMART_TURN_MODEL_FILENAME: &str = "smart-turn-v3.2-cpu.onnx";

/// Canonical local streaming Paraformer INT8 model directory name.
pub const PARAFORMER_MODEL_SUBDIR: &str =
    "sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en";

/// Required Paraformer INT8 files inside [`PARAFORMER_MODEL_SUBDIR`].
pub const PARAFORMER_FILE_ENCODER: &str = "encoder.int8.onnx";
pub const PARAFORMER_FILE_DECODER: &str = "decoder.int8.onnx";
pub const PARAFORMER_FILE_TOKENS: &str = "tokens.txt";

/// Environment variable overriding the unified models root directory.
pub const STENEL_MODELS_DIR_ENV: &str = "STENEL_MODELS_DIR";

/// Environment variable overriding the credentials file path.
pub const STENEL_CREDENTIALS_PATH_ENV: &str = "STENEL_CREDENTIALS_PATH";

/// Environment variable overriding the GTCRN model file path.
pub const STENEL_GTCRN_MODEL_PATH_ENV: &str = "STENEL_GTCRN_MODEL_PATH";

/// Environment variable overriding the Smart Turn v3.2 model file path.
pub const STENEL_SMART_TURN_MODEL_PATH_ENV: &str = "STENEL_SMART_TURN_MODEL_PATH";

/// Environment variable overriding the local Paraformer model directory (plus the generic fallback).
pub const STENEL_LOCAL_ASR_MODEL_DIR_ENV: &str = "STENEL_LOCAL_ASR_MODEL_DIR";
pub const LOCAL_ASR_MODEL_DIR_ENV: &str = "LOCAL_ASR_MODEL_DIR";

/// Canonical unified hotword glossary filename (`<XDG_CONFIG_HOME>/stenel/hotwords.txt`).
pub const DEFAULT_HOTWORDS_FILENAME: &str = "hotwords.txt";

/// Environment variable overriding the unified hotword glossary path.
pub const STENEL_HOTWORDS_PATH_ENV: &str = "STENEL_HOTWORDS_PATH";

/// Hard cap on the number of glossary terms forwarded to ASR / LLM prompt bias (200).
pub const MAX_HOTWORDS_COUNT: usize = 200;

/// Hard cap on the total glossary size in Unicode scalar values, separators included (1,500).
pub const MAX_HOTWORDS_CHARS: usize = 1_500;

/// Separator characters accepted inside one hotword line (ASCII + full-width CJK variants).
const HOTWORD_SEPARATORS: [char; 4] = [',', '，', ';', '；'];

/// Return `$HOME` when set and non-empty (never falls back to any hardcoded username).
pub fn user_home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Return `${XDG_CONFIG_HOME:-$HOME/.config}` if resolvable.
pub fn xdg_config_home() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg));
    }
    user_home_dir().map(|h| h.join(".config"))
}

/// Return `${XDG_DATA_HOME:-$HOME/.local/share}` if resolvable.
pub fn xdg_data_home() -> Option<PathBuf> {
    if let Some(xdg) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(xdg));
    }
    user_home_dir().map(|h| h.join(".local").join("share"))
}

/// Expand a leading `~` or `~/` path segment using `$HOME`.
pub fn expand_tilde(path: &Path) -> PathBuf {
    let Some(raw) = path.to_str() else {
        return path.to_path_buf();
    };
    if raw == "~" {
        return user_home_dir().unwrap_or_else(|| path.to_path_buf());
    }
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = user_home_dir()
    {
        return home.join(rest);
    }
    path.to_path_buf()
}

/// Append `word` to a glossary builder honoring case-insensitive first-wins dedupe plus the
/// [`MAX_HOTWORDS_COUNT`] / [`MAX_HOTWORDS_CHARS`] caps (separator `", "` = 2 chars).
fn push_hotword(
    out: &mut Vec<String>,
    seen: &mut HashSet<String>,
    total_chars: &mut usize,
    word: &str,
) {
    let word = word.trim();
    if word.is_empty() || out.len() >= MAX_HOTWORDS_COUNT {
        return;
    }
    if !seen.insert(word.to_lowercase()) {
        return;
    }
    let added = word.chars().count() + usize::from(!out.is_empty()) * 2;
    if *total_chars + added > MAX_HOTWORDS_CHARS {
        return;
    }
    *total_chars += added;
    out.push(word.to_owned());
}

/// Character budget consumed by an already-built glossary (`"a, b"` separators included).
fn hotwords_char_budget(words: &[String]) -> usize {
    words
        .iter()
        .enumerate()
        .map(|(idx, w)| w.chars().count() + usize::from(idx > 0) * 2)
        .sum()
}

/// Parse a `hotwords.txt` glossary body.
///
/// - blanks and `#` comment lines are ignored (a leading UTF-8 BOM is tolerated);
/// - one term per line, or several terms separated by `,` / `，` / `;` / `；`;
/// - terms are trimmed, deduplicated case-insensitively in first-wins order (so `"Emacs"`
///   wins over a later `"emacs"`), and capped by [`MAX_HOTWORDS_COUNT`] /
///   [`MAX_HOTWORDS_CHARS`] (separators included).
pub fn parse_hotwords_text(raw: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut total_chars = 0usize;

    for line in raw.lines() {
        let line = line.trim().trim_start_matches('\u{feff}');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        for token in line.split(HOTWORD_SEPARATORS) {
            push_hotword(&mut out, &mut seen, &mut total_chars, token);
        }
    }
    out
}

/// Read + parse a glossary file; any I/O error (missing, unreadable, directory) is a silent
/// empty glossary so a missing `hotwords.txt` can never break a session.
fn load_hotwords_file(path: &Path) -> Vec<String> {
    match fs::read_to_string(path) {
        Ok(raw) => parse_hotwords_text(&raw),
        Err(_) => Vec::new(),
    }
}

/// Deterministic hotword resolution core (no global env access, ideal for unit tests).
///
/// File precedence: `explicit_path` -> `env_path` -> `primary_path`. Terms from the file are
/// merged with `inline_extra`, deduplicated case-insensitively (first occurrence wins) and capped
/// by [`MAX_HOTWORDS_COUNT`] / [`MAX_HOTWORDS_CHARS`].
pub fn resolve_and_load_hotwords_with(
    explicit_path: Option<&Path>,
    inline_extra: &[String],
    env_path: Option<&str>,
    primary_path: Option<PathBuf>,
) -> Vec<String> {
    let normalize = |path: &Path| {
        let expanded = expand_tilde(path);
        (!expanded.as_os_str().is_empty()).then_some(expanded)
    };

    let file_path = explicit_path
        .and_then(normalize)
        .or_else(|| {
            env_path
                .map(str::trim)
                .filter(|raw| !raw.is_empty())
                .and_then(|raw| normalize(Path::new(raw)))
        })
        .or(primary_path);

    let mut out = file_path
        .as_deref()
        .map(load_hotwords_file)
        .unwrap_or_default();
    let mut seen: HashSet<String> = out.iter().map(|word| word.to_lowercase()).collect();
    let mut total_chars = hotwords_char_budget(&out);
    for word in inline_extra {
        push_hotword(&mut out, &mut seen, &mut total_chars, word);
    }
    out
}

/// Resolve the unified hotword glossary from `explicit_path` /
/// [`STENEL_HOTWORDS_PATH_ENV`] / [`primary_xdg_hotwords_path`] and merge `inline_extra`.
pub fn resolve_and_load_hotwords(
    explicit_path: Option<&Path>,
    inline_extra: &[String],
) -> Vec<String> {
    let env_path = std::env::var(STENEL_HOTWORDS_PATH_ENV)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty());
    resolve_and_load_hotwords_with(
        explicit_path,
        inline_extra,
        env_path.as_deref(),
        primary_xdg_hotwords_path(),
    )
}

/// Format the glossary as the ASR `system` bias line (`专有名词：a, b, ...`), or `""` when empty.
pub fn format_hotwords_prompt(hotwords: &[String]) -> String {
    if hotwords.is_empty() {
        return String::new();
    }
    format!("专有名词：{}", hotwords.join(", "))
}

/// Primary credentials file path (`${XDG_CONFIG_HOME:-$HOME/.config}/stenel/credentials.env`).
pub fn primary_credentials_path() -> Option<PathBuf> {
    xdg_config_home().map(|d| d.join("stenel").join("credentials.env"))
}

/// Read-only legacy credentials file path (`${XDG_CONFIG_HOME:-$HOME/.config}/emacs-speech/credentials.env`).
pub fn legacy_speech_credentials_path() -> Option<PathBuf> {
    xdg_config_home().map(|d| d.join("emacs-speech").join("credentials.env"))
}

/// Read-only legacy credentials file path (`${XDG_CONFIG_HOME:-$HOME/.config}/emacs-meeting/credentials.env`).
pub fn legacy_meeting_credentials_path() -> Option<PathBuf> {
    xdg_config_home().map(|d| d.join("emacs-meeting").join("credentials.env"))
}

/// Primary XDG unified hotword glossary path
/// (`${XDG_CONFIG_HOME:-$HOME/.config}/stenel/hotwords.txt`).
pub fn primary_xdg_hotwords_path() -> Option<PathBuf> {
    xdg_config_home().map(|d| d.join("stenel").join(DEFAULT_HOTWORDS_FILENAME))
}

/// Primary XDG unified models root (`${XDG_DATA_HOME:-$HOME/.local/share}/stenel/models`).
pub fn primary_xdg_models_dir() -> Option<PathBuf> {
    xdg_data_home().map(|d| d.join("stenel").join("models"))
}

/// Read-only legacy XDG models root (`${XDG_DATA_HOME:-$HOME/.local/share}/emacs-speech/models`).
pub fn legacy_xdg_models_dir() -> Option<PathBuf> {
    xdg_data_home().map(|d| d.join("emacs-speech").join("models"))
}

/// Read-only legacy models root (`$HOME/Library/Application Support/EmacsVideoSubHelper/models`).
pub fn legacy_video_sub_models_dir() -> Option<PathBuf> {
    user_home_dir().map(|h| {
        h.join("Library")
            .join("Application Support")
            .join("EmacsVideoSubHelper")
            .join("models")
    })
}

/// Read-only legacy models root (`$HOME/Library/Application Support/EmacsMeetingHelper/models`).
pub fn legacy_meeting_models_dir() -> Option<PathBuf> {
    user_home_dir().map(|h| {
        h.join("Library")
            .join("Application Support")
            .join("EmacsMeetingHelper")
            .join("models")
    })
}

/// Derive Helper Bundle `Contents/Resources` directory from an executable path
/// (`.../Contents/MacOS/<bin>` -> `.../Contents/Resources`) purely in Rust.
pub fn bundle_resources_dir_from_exe(executable_path: &Path) -> Option<PathBuf> {
    let macos_dir = executable_path.parent()?;
    let contents_dir = macos_dir.parent()?;
    let resources = contents_dir.join("Resources");
    resources.is_dir().then_some(resources)
}

/// Resolved API credentials for cloud ASR and LLM correction.
///
/// Missing credentials never fail startup: `asr_api_key == None` smoothly engages
/// pure-local offline Paraformer mode (`is_offline_local_only() == true`).
///
/// Custom `Debug` strictly redacts all API keys to `"<redacted>"`.
#[derive(Clone, PartialEq, Eq)]
pub struct ResolvedCredentials {
    pub asr_api_key: Option<String>,
    pub asr_base_url: String,
    pub correction_api_key: Option<String>,
    pub correction_api_base: String,
    pub matched_file: Option<PathBuf>,
}

impl ResolvedCredentials {
    /// Returns `true` when no cloud ASR API key is available and the session must run in
    /// pure-local offline Paraformer mode.
    #[inline]
    pub fn is_offline_local_only(&self) -> bool {
        self.asr_api_key.is_none()
    }
}

impl fmt::Debug for ResolvedCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResolvedCredentials")
            .field(
                "asr_api_key",
                &self.asr_api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("asr_base_url", &self.asr_base_url)
            .field(
                "correction_api_key",
                &self.correction_api_key.as_ref().map(|_| "<redacted>"),
            )
            .field("correction_api_base", &self.correction_api_base)
            .field("matched_file", &self.matched_file)
            .finish()
    }
}

impl Default for ResolvedCredentials {
    fn default() -> Self {
        Self {
            asr_api_key: None,
            asr_base_url: DEFAULT_ASR_BASE_URL.to_owned(),
            correction_api_key: None,
            correction_api_base: DEFAULT_CORRECTION_API_BASE.to_owned(),
            matched_file: None,
        }
    }
}

/// Parse simple `KEY=VALUE` lines from a `credentials.env` file (ignoring blanks, `#` comments,
/// optional `export ` prefix, and matching surrounding single/double quotes).
pub fn parse_env_file_contents(contents: &str) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for raw_line in contents.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let line = trimmed
            .strip_prefix("export ")
            .or_else(|| trimmed.strip_prefix("export\t"))
            .unwrap_or(trimmed)
            .trim_start();
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if key.is_empty() {
            continue;
        }
        let mut val = v.trim();
        if val.len() >= 2
            && ((val.starts_with('"') && val.ends_with('"'))
                || (val.starts_with('\'') && val.ends_with('\'')))
        {
            val = &val[1..val.len() - 1];
        }
        if !val.is_empty() {
            map.insert(key.to_owned(), val.to_owned());
        }
    }
    map
}

fn load_env_file(path: &Path) -> Option<HashMap<String, String>> {
    let contents = fs::read_to_string(path).ok()?;
    Some(parse_env_file_contents(&contents))
}

/// Resolve credentials using explicit env lookup and an ordered candidate list of `.env` files.
///
/// Lookup precedence per key:
/// 1. `env_lookup(key)` (process environment variable)
/// 2. Each candidate `.env` file in order (explicit `credentials_path` ->
///    `~/.config/stenel/credentials.env` -> `~/.config/emacs-speech/credentials.env` ->
///    `~/.config/emacs-meeting/credentials.env`)
pub fn resolve_credentials_with<F>(
    env_lookup: F,
    candidate_files: &[PathBuf],
) -> ResolvedCredentials
where
    F: Fn(&str) -> Option<String>,
{
    let mut loaded_maps: Vec<(PathBuf, HashMap<String, String>)> = Vec::new();
    for path in candidate_files {
        if let Some(map) = load_env_file(path) {
            loaded_maps.push((path.clone(), map));
        }
    }

    let matched_file = loaded_maps.first().map(|(p, _)| p.clone());

    let lookup = |key: &str| -> Option<String> {
        if let Some(v) = env_lookup(key) {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_owned());
            }
        }
        for (_, map) in &loaded_maps {
            if let Some(v) = map.get(key) {
                let trimmed = v.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_owned());
                }
            }
        }
        None
    };

    let asr_api_key = lookup("CTAIGW_API_KEY");
    let asr_base_url = lookup("CTAIGW_BASE_URL").unwrap_or_else(|| DEFAULT_ASR_BASE_URL.to_owned());
    let correction_api_key = lookup("CORRECTION_API_KEY").or_else(|| asr_api_key.clone());
    let correction_api_base = lookup("CORRECTION_API_BASE").unwrap_or_else(|| asr_base_url.clone());

    ResolvedCredentials {
        asr_api_key,
        asr_base_url,
        correction_api_key,
        correction_api_base,
        matched_file,
    }
}

/// Resolve credentials via the unified read-only chain:
/// 1. Process environment variables (`CTAIGW_API_KEY`, `CTAIGW_BASE_URL`, `CORRECTION_API_KEY`, `CORRECTION_API_BASE`)
/// 2. `explicit_path` (from `start_session.credentials_path`) or `STENEL_CREDENTIALS_PATH`
/// 3. `${XDG_CONFIG_HOME:-$HOME/.config}/stenel/credentials.env`
/// 4. Read-only compatibility fallback `${XDG_CONFIG_HOME:-$HOME/.config}/emacs-speech/credentials.env`
/// 5. Read-only compatibility fallback `${XDG_CONFIG_HOME:-$HOME/.config}/emacs-meeting/credentials.env`
pub fn resolve_credentials(explicit_path: Option<&Path>) -> ResolvedCredentials {
    let mut candidates = Vec::new();
    if let Some(p) = explicit_path
        && !p.as_os_str().is_empty()
    {
        candidates.push(expand_tilde(p));
    } else if let Some(env_p) =
        std::env::var_os(STENEL_CREDENTIALS_PATH_ENV).filter(|v| !v.is_empty())
    {
        candidates.push(expand_tilde(&PathBuf::from(env_p)));
    }
    for candidate in [
        primary_credentials_path(),
        legacy_speech_credentials_path(),
        legacy_meeting_credentials_path(),
    ]
    .into_iter()
    .flatten()
    {
        if !candidates.contains(&candidate) {
            candidates.push(candidate);
        }
    }
    resolve_credentials_with(|k| std::env::var(k).ok(), &candidates)
}

/// Check whether `dir` directly contains all three required non-empty Paraformer INT8 files.
pub fn has_paraformer_files(dir: &Path) -> bool {
    [
        PARAFORMER_FILE_ENCODER,
        PARAFORMER_FILE_DECODER,
        PARAFORMER_FILE_TOKENS,
    ]
    .iter()
    .all(|name| is_non_empty_file(&dir.join(name)))
}

#[inline]
fn is_non_empty_file(path: &Path) -> bool {
    fs::metadata(path)
        .map(|m| m.is_file() && m.len() > 0)
        .unwrap_or(false)
}

fn find_paraformer_in_root(root: &Path) -> Option<PathBuf> {
    let nested = root.join(PARAFORMER_MODEL_SUBDIR);
    if has_paraformer_files(&nested) {
        return Some(nested);
    }
    if has_paraformer_files(root) {
        return Some(root.to_path_buf());
    }
    None
}

/// Resolved external model asset paths with independent per-asset fallback across search roots.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ModelAssetPaths {
    pub silero_vad: Option<PathBuf>,
    pub gtcrn: Option<PathBuf>,
    pub smart_turn_model: Option<PathBuf>,
    pub paraformer_dir: Option<PathBuf>,
    pub searched_dirs: Vec<PathBuf>,
}

impl ModelAssetPaths {
    /// Resolve all four model assets (`silero_vad_16k.onnx`, `gtcrn_simple.onnx`,
    /// `smart-turn-v3.2-cpu.onnx`, and
    /// `sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en`) across the unified chain:
    ///
    /// 1. `explicit_models_dir` (from `start_session.models_dir` or `CoreEngineConfig`)
    /// 2. `STENEL_MODELS_DIR`
    /// 3. `$XDG_DATA_HOME/stenel/models` -> `$HOME/.local/share/stenel/models`
    /// 4. `$XDG_DATA_HOME/emacs-speech/models` -> `$HOME/.local/share/emacs-speech/models`
    /// 5. `$HOME/Library/Application Support/EmacsVideoSubHelper/models`
    /// 6. `$HOME/Library/Application Support/EmacsMeetingHelper/models`
    /// 7. Helper Bundle Resources (`<exe_dir>/../Resources` and `.../Resources/models`)
    pub fn resolve(explicit_models_dir: Option<&Path>, executable_path: Option<&Path>) -> Self {
        let mut roots = Vec::new();
        let mut push_unique = |p: PathBuf| {
            if !p.as_os_str().is_empty() && !roots.contains(&p) {
                roots.push(p);
            }
        };

        if let Some(dir) = explicit_models_dir
            && !dir.as_os_str().is_empty()
        {
            push_unique(expand_tilde(dir));
        }
        if let Some(env_dir) = std::env::var_os(STENEL_MODELS_DIR_ENV).filter(|v| !v.is_empty()) {
            push_unique(expand_tilde(&PathBuf::from(env_dir)));
        }
        if let Some(xdg) = primary_xdg_models_dir() {
            push_unique(xdg);
        }
        if let Some(xdg_legacy) = legacy_xdg_models_dir() {
            push_unique(xdg_legacy);
        }
        if let Some(v2_legacy) = legacy_video_sub_models_dir() {
            push_unique(v2_legacy);
        }
        if let Some(v1_legacy) = legacy_meeting_models_dir() {
            push_unique(v1_legacy);
        }

        let resolved_exe = executable_path
            .map(Path::to_path_buf)
            .or_else(|| std::env::current_exe().ok());
        let bundle_res = resolved_exe
            .as_deref()
            .and_then(bundle_resources_dir_from_exe);
        if let Some(ref res) = bundle_res {
            push_unique(res.join("models"));
            push_unique(res.clone());
        }

        let gtcrn_env = std::env::var_os(STENEL_GTCRN_MODEL_PATH_ENV);
        let paraformer_env = std::env::var_os(STENEL_LOCAL_ASR_MODEL_DIR_ENV)
            .or_else(|| std::env::var_os(LOCAL_ASR_MODEL_DIR_ENV));
        let smart_turn_env = std::env::var_os(STENEL_SMART_TURN_MODEL_PATH_ENV);

        Self::resolve_from_roots_with_overrides(
            &roots,
            gtcrn_env.as_deref(),
            paraformer_env.as_deref(),
            smart_turn_env.as_deref(),
        )
    }

    /// Backward-compatible alias of [`Self::resolve_from_roots_with_overrides`] without a
    /// Smart Turn override (existing call sites keep working unchanged).
    pub fn resolve_from_roots(
        roots: &[PathBuf],
        gtcrn_override: Option<&OsStr>,
        paraformer_override: Option<&OsStr>,
    ) -> Self {
        Self::resolve_from_roots_with_overrides(roots, gtcrn_override, paraformer_override, None)
    }

    /// Pure deterministic asset resolver operating over explicit search roots and optional
    /// per-asset environment overrides (ideal for unit tests without mutating global env).
    pub fn resolve_from_roots_with_overrides(
        roots: &[PathBuf],
        gtcrn_override: Option<&OsStr>,
        paraformer_override: Option<&OsStr>,
        smart_turn_override: Option<&OsStr>,
    ) -> Self {
        // 1. Silero VAD ONNX
        let silero_vad = roots.iter().find_map(|root| {
            let candidate = if root.is_file()
                && root.file_name().and_then(OsStr::to_str) == Some(SILERO_VAD_FILENAME)
            {
                root.clone()
            } else {
                root.join(SILERO_VAD_FILENAME)
            };
            is_non_empty_file(&candidate).then_some(candidate)
        });

        // 2. GTCRN ONNX (explicit non-empty override is authoritative so opt-out tests work)
        let gtcrn = if let Some(val) = gtcrn_override
            && !val.to_string_lossy().trim().is_empty()
        {
            let p = expand_tilde(&PathBuf::from(val));
            is_non_empty_file(&p).then_some(p)
        } else {
            roots.iter().find_map(|root| {
                let candidate = root.join(GTCRN_MODEL_FILENAME);
                is_non_empty_file(&candidate).then_some(candidate)
            })
        };

        // 3. Smart Turn v3.2 ONNX (identical authoritative-override semantics as GTCRN)
        let smart_turn_model = if let Some(val) = smart_turn_override
            && !val.to_string_lossy().trim().is_empty()
        {
            let p = expand_tilde(&PathBuf::from(val));
            is_non_empty_file(&p).then_some(p)
        } else {
            roots.iter().find_map(|root| {
                let candidate = root.join(SMART_TURN_MODEL_FILENAME);
                is_non_empty_file(&candidate).then_some(candidate)
            })
        };

        // 4. Paraformer INT8 model dir (explicit non-empty override is authoritative)
        let paraformer_dir = if let Some(val) = paraformer_override
            && !val.to_string_lossy().trim().is_empty()
        {
            let p = expand_tilde(&PathBuf::from(val));
            find_paraformer_in_root(&p)
        } else {
            roots.iter().find_map(|root| find_paraformer_in_root(root))
        };

        Self {
            silero_vad,
            gtcrn,
            smart_turn_model,
            paraformer_dir,
            searched_dirs: roots.to_vec(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(1);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let id = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("st-cred-test-{tag}-{}-{id}", std::process::id()));
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn credentials_resolution_precedence_and_debug_redaction() {
        let td = TempDir::new("prec");
        let explicit = td.0.join("explicit.env");
        let primary = td.0.join("primary.env");
        let fallback = td.0.join("fallback.env");

        fs::write(
            &fallback,
            "CTAIGW_API_KEY=fallback-key\nCTAIGW_BASE_URL=https://fallback.example\nCORRECTION_API_KEY=fb-corr\n",
        )
        .unwrap();
        fs::write(&primary, "export CTAIGW_API_KEY=\"primary-key\"\n").unwrap();

        // Explicit missing -> falls back to primary for API key and fallback for base URL & corr key.
        let creds = resolve_credentials_with(
            |_| None,
            &[explicit.clone(), primary.clone(), fallback.clone()],
        );
        assert!(!creds.is_offline_local_only());
        assert_eq!(creds.asr_api_key.as_deref(), Some("primary-key"));
        assert_eq!(creds.asr_base_url, "https://fallback.example");
        assert_eq!(creds.correction_api_key.as_deref(), Some("fb-corr"));
        assert_eq!(creds.matched_file.as_deref(), Some(primary.as_path()));

        // Env overrides everything.
        let creds_env = resolve_credentials_with(
            |k| match k {
                "CTAIGW_API_KEY" => Some("env-secret-123".to_owned()),
                _ => None,
            },
            &[primary.clone(), fallback.clone()],
        );
        assert_eq!(creds_env.asr_api_key.as_deref(), Some("env-secret-123"));

        // Debug output MUST redact secret values.
        let dbg = format!("{creds_env:?}");
        assert!(dbg.contains("<redacted>"));
        assert!(!dbg.contains("env-secret-123"));
        assert!(!dbg.contains("fb-corr"));
    }

    #[test]
    fn missing_credentials_gracefully_degrades_to_offline_local_only() {
        let td = TempDir::new("missing");
        let nonexistent = td.0.join("does-not-exist.env");
        let creds = resolve_credentials_with(|_| None, &[nonexistent]);
        assert!(creds.is_offline_local_only());
        assert!(creds.asr_api_key.is_none());
        assert!(creds.correction_api_key.is_none());
        assert_eq!(creds.asr_base_url, DEFAULT_ASR_BASE_URL);
        assert_eq!(creds.correction_api_base, DEFAULT_CORRECTION_API_BASE);
    }

    #[test]
    fn model_assets_resolve_independently_across_fallback_roots() {
        let td = TempDir::new("assets");
        let r1 = td.0.join("r1");
        let r2 = td.0.join("r2");
        let r3 = td.0.join("r3");
        let r4 = td.0.join("r4");
        fs::create_dir_all(&r1).unwrap();
        fs::create_dir_all(&r2).unwrap();
        fs::create_dir_all(&r4).unwrap();
        fs::create_dir_all(r3.join(PARAFORMER_MODEL_SUBDIR)).unwrap();

        fs::write(r1.join(SILERO_VAD_FILENAME), b"vad").unwrap();
        fs::write(r2.join(GTCRN_MODEL_FILENAME), b"gtcrn").unwrap();
        fs::write(r4.join(SMART_TURN_MODEL_FILENAME), b"smart-turn").unwrap();
        let pf = r3.join(PARAFORMER_MODEL_SUBDIR);
        fs::write(pf.join(PARAFORMER_FILE_ENCODER), b"enc").unwrap();
        fs::write(pf.join(PARAFORMER_FILE_DECODER), b"dec").unwrap();
        fs::write(pf.join(PARAFORMER_FILE_TOKENS), b"tok").unwrap();

        let roots = [r1.clone(), r2.clone(), r3.clone(), r4.clone()];
        let assets = ModelAssetPaths::resolve_from_roots(&roots, None, None);
        assert_eq!(assets.silero_vad, Some(r1.join(SILERO_VAD_FILENAME)));
        assert_eq!(assets.gtcrn, Some(r2.join(GTCRN_MODEL_FILENAME)));
        assert_eq!(
            assets.smart_turn_model,
            Some(r4.join(SMART_TURN_MODEL_FILENAME))
        );
        assert_eq!(assets.paraformer_dir, Some(pf));

        // Explicit non-existent GTCRN override deterministically disables GTCRN.
        let missing_override = td.0.join("no-gtcrn.onnx");
        let assets_no_gtcrn =
            ModelAssetPaths::resolve_from_roots(&roots, Some(missing_override.as_os_str()), None);
        assert!(assets_no_gtcrn.gtcrn.is_none());
        // ... and must not disturb the other assets.
        assert_eq!(
            assets_no_gtcrn.smart_turn_model,
            Some(r4.join(SMART_TURN_MODEL_FILENAME))
        );

        // Backward-compatible 3-argument resolver == 4-argument resolver with `None`.
        let compat = ModelAssetPaths::resolve_from_roots_with_overrides(&roots, None, None, None);
        assert_eq!(compat.smart_turn_model, assets.smart_turn_model);
        assert_eq!(compat.gtcrn, assets.gtcrn);
    }

    #[test]
    fn smart_turn_model_override_semantics_match_gtcrn() {
        let td = TempDir::new("smart-turn");
        let root = td.0.join("models");
        fs::create_dir_all(&root).unwrap();
        let fallback = root.join(SMART_TURN_MODEL_FILENAME);
        fs::write(&fallback, b"fallback-smart-turn").unwrap();

        let roots = [root.clone()];

        // 1. Fallback root search works with no override.
        let assets = ModelAssetPaths::resolve_from_roots_with_overrides(&roots, None, None, None);
        assert_eq!(assets.smart_turn_model, Some(fallback.clone()));

        // 2. A non-empty explicit override is authoritative and wins over the roots.
        let explicit = td.0.join("explicit-smart-turn.onnx");
        fs::write(&explicit, b"explicit").unwrap();
        let assets_override = ModelAssetPaths::resolve_from_roots_with_overrides(
            &roots,
            None,
            None,
            Some(explicit.as_os_str()),
        );
        assert_eq!(assets_override.smart_turn_model, Some(explicit));

        // 3. A missing explicit override deterministically yields `None` (graceful degradation).
        let missing = td.0.join("missing-smart-turn.onnx");
        let assets_missing = ModelAssetPaths::resolve_from_roots_with_overrides(
            &roots,
            None,
            None,
            Some(missing.as_os_str()),
        );
        assert!(assets_missing.smart_turn_model.is_none());

        // 4. An empty / whitespace-only override falls back to root search.
        let blank = OsStr::new("   ");
        let assets_blank =
            ModelAssetPaths::resolve_from_roots_with_overrides(&roots, None, None, Some(blank));
        assert_eq!(assets_blank.smart_turn_model, Some(fallback));

        // 5. GTCRN and Smart Turn overrides are independent.
        let gtcrn_file = td.0.join("gtcrn_simple.onnx");
        fs::write(&gtcrn_file, b"gtcrn").unwrap();
        let assets_both = ModelAssetPaths::resolve_from_roots_with_overrides(
            &[root],
            Some(gtcrn_file.as_os_str()),
            None,
            Some(missing.as_os_str()),
        );
        assert_eq!(assets_both.gtcrn, Some(gtcrn_file));
        assert!(assets_both.smart_turn_model.is_none());
    }

    // ---- Unified hotword glossary (hotwords.txt) ----

    #[test]
    fn hotwords_parser_skips_comments_handles_separators_and_dedupes_case_insensitively() {
        let raw = "\u{feff}# 统一英文专词表\n\nEmacs\nemacs\n  stenel  \nKubernetes, DeepSeek；Core Audio;API\n#Tail comment\n,;，\nstraight.el\n";
        let words = parse_hotwords_text(raw);
        assert_eq!(
            words.iter().map(String::as_str).collect::<Vec<_>>(),
            vec![
                "Emacs",
                "stenel",
                "Kubernetes",
                "DeepSeek",
                "Core Audio",
                "API",
                "straight.el",
            ],
            "first occurrence must win case-insensitively and order must be preserved"
        );
    }

    #[test]
    fn hotwords_parser_truncates_at_count_and_char_caps() {
        // 200 distinct two-character terms = 800 chars including separators (below the 1,500 cap),
        // so this exercises the count cap in isolation.
        let many: String = (0..(MAX_HOTWORDS_COUNT + 50))
            .map(|idx| {
                let first = (b'a' + (idx % 26) as u8) as char;
                let second = (b'a' + ((idx / 26) % 26) as u8) as char;
                format!("{first}{second}\n")
            })
            .collect();
        let words = parse_hotwords_text(&many);
        assert_eq!(words.len(), MAX_HOTWORDS_COUNT);
        assert_eq!(words.first().map(String::as_str), Some("aa"));
        let expected_last = {
            let idx = MAX_HOTWORDS_COUNT - 1;
            let first = (b'a' + (idx % 26) as u8) as char;
            let second = (b'a' + ((idx / 26) % 26) as u8) as char;
            format!("{first}{second}")
        };
        assert_eq!(words.last(), Some(&expected_last));

        let long = (0..5)
            .map(|idx| format!("{idx}{}", "x".repeat(599)))
            .collect::<Vec<_>>()
            .join("\n");
        let capped = parse_hotwords_text(&long);
        let total: usize = capped
            .iter()
            .enumerate()
            .map(|(idx, w)| w.chars().count() + usize::from(idx > 0) * 2)
            .sum();
        assert!(total <= MAX_HOTWORDS_CHARS, "total chars {total} exceeded cap");
        assert_eq!(capped.len(), 2, "only two 600-char terms fit into 1,500 chars");
    }

    #[test]
    fn hotwords_file_merges_with_inline_extras_and_precedence() {
        let td = TempDir::new("hotwords");
        let explicit = td.0.join("explicit-hotwords.txt");
        let env_path = td.0.join("env-hotwords.txt");
        let primary = td.0.join("primary-hotwords.txt");
        fs::write(&explicit, "Emacs\nstenel\n").unwrap();
        fs::write(&env_path, "Kubernetes\n").unwrap();
        fs::write(&primary, "Qwen\n").unwrap();
        let inline = vec![
            "stenel".to_owned(),
            "EMACS".to_owned(),
            "  DeepSeek ".to_owned(),
            "".to_owned(),
        ];

        // Explicit path beats the env var and the primary XDG path.
        let merged = resolve_and_load_hotwords_with(
            Some(&explicit),
            &inline,
            Some(env_path.to_str().unwrap()),
            Some(primary.clone()),
        );
        assert_eq!(
            merged.iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["Emacs", "stenel", "DeepSeek"]
        );

        // No explicit path -> STENEL_HOTWORDS_PATH wins over the primary XDG path.
        let from_env = resolve_and_load_hotwords_with(
            None,
            &[],
            Some(env_path.to_str().unwrap()),
            Some(primary.clone()),
        );
        assert_eq!(
            from_env.iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["Kubernetes"]
        );

        // Nothing configured -> primary XDG path.
        let from_primary = resolve_and_load_hotwords_with(None, &[], None, Some(primary));
        assert_eq!(
            from_primary.iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["Qwen"]
        );
    }

    #[test]
    fn hotwords_missing_or_empty_file_is_silently_empty() {
        let td = TempDir::new("hotwords-missing");
        let missing = td.0.join("does-not-exist.txt");
        assert!(resolve_and_load_hotwords_with(Some(&missing), &[], None, None).is_empty());

        let blank = td.0.join("blank-hotwords.txt");
        fs::write(&blank, "\n\n# only comments\n  \n").unwrap();
        assert!(resolve_and_load_hotwords_with(Some(&blank), &[], None, None).is_empty());

        // Inline-only glossary still works with no file at all.
        let inline_only = resolve_and_load_hotwords_with(
            Some(&missing),
            &["MLX".to_owned()],
            None,
            None,
        );
        assert_eq!(
            inline_only.iter().map(String::as_str).collect::<Vec<_>>(),
            vec!["MLX"]
        );

        // Public resolver must never panic on a hostile path (silent empty glossary).
        assert!(resolve_and_load_hotwords(Some(&missing), &[]).is_empty());
    }

    #[test]
    fn hotwords_prompt_formatting() {
        assert_eq!(format_hotwords_prompt(&[]), "");
        assert_eq!(
            format_hotwords_prompt(&["Emacs".to_owned(), "stenel".to_owned()]),
            "专有名词：Emacs, stenel"
        );
    }

    #[test]
    fn primary_xdg_hotwords_path_ends_with_canonical_relative_suffix() {
        if primary_xdg_hotwords_path().is_none() {
            // No `$HOME` / `$XDG_CONFIG_HOME` in this environment: nothing to assert.
            return;
        }
        let path = primary_xdg_hotwords_path().unwrap();
        assert!(path.ends_with(Path::new("stenel").join(DEFAULT_HOTWORDS_FILENAME)));
    }
}
