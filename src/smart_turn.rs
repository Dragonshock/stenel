//! Smart Turn v3.2 semantic end-of-turn prediction (`pipecat-ai/smart-turn-v3`).
//!
//! Two strictly self-contained halves:
//!
//! 1. **Pure-Rust Whisper log-Mel front-end** ([`compute_whisper_mel_80x800`]) reproducing the
//!    HuggingFace `WhisperFeatureExtractor` pipeline used by Pipecat Smart Turn v3.2 bit-for-bit
//!    in arithmetic terms: last-8-second truncation, left zero padding, `zero_mean_unit_var_norm`,
//!    reflect padding, periodic Hann, 400-point real FFT (home-grown mixed-radix Cooley-Tukey,
//!    `400 = 16 * 5 * 5`, real-input packing into a 200-point complex FFT), 80-bin Slaney
//!    mel filterbank (Slaney area normalization), `log10` clamping and Whisper's 8-dB dynamic
//!    range scaling. **Zero new crate dependencies.**
//!
//! 2. **Static ONNX Runtime C API bindings** ([`SmartTurnPredictor`]) talking to the
//!    already-statically-linked `libonnxruntime.a` (ORT 1.28.2 exported by the vendored
//!    sherpa-onnx static archive) through `OrtGetApiBase()->GetApi(17)`. No `ort` crate, no
//!    external `.dylib`, so `otool -L` on the helper stays free of ONNX Runtime entries.
//!
//! A single process-global `OrtEnv` is shared (never released) so several predictors — and
//! `sherpa-onnx`'s own ORT usage — can coexist across threads.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::OnceLock;

/// Smart Turn models are trained on 16 kHz mono audio.
pub const SMART_TURN_SAMPLE_RATE: u32 = 16_000;
/// Trailing window fed to the model (8 s @ 16 kHz).
pub const SMART_TURN_WINDOW_SAMPLES: usize = 128_000;
/// Completion-probability threshold: `>= 0.50` means "the speaker finished the turn".
pub const SMART_TURN_DEFAULT_THRESHOLD: f32 = 0.50;

/// Number of mel bins expected by the model.
pub const SMART_TURN_MEL_BINS: usize = 80;
/// Number of STFT frames expected by the model.
pub const SMART_TURN_MEL_FRAMES: usize = 800;
/// Total flat `[80, 800]` feature count.
pub const SMART_TURN_MEL_LEN: usize = SMART_TURN_MEL_BINS * SMART_TURN_MEL_FRAMES;

// ---------------------------------------------------------------------------------------------
// Whisper log-Mel constants (HuggingFace `WhisperFeatureExtractor` / Whisper `audio.py`)
// ---------------------------------------------------------------------------------------------

const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
const N_FFT_BINS: usize = N_FFT / 2 + 1; // 201 non-redundant bins of a 400-point real FFT
const REFLECT_PAD: usize = N_FFT / 2; // 200 samples of reflect padding on both ends
const MEL_POINTS: usize = SMART_TURN_MEL_BINS + 2; // 82 triangular filter edges
const TWIDDLE_LEN: usize = N_FFT / 2; // exp(-2*pi*i*k/400) for k in 0..200
const SAMPLE_RATE_HZ: f64 = SMART_TURN_SAMPLE_RATE as f64;
const FMAX_HZ: f64 = SAMPLE_RATE_HZ / 2.0; // 8000.0
const LOG_SPEC_FLOOR: f64 = 1e-10;
const NORM_EPSILON: f64 = 1e-7;
const DYNAMIC_RANGE_DB: f64 = 8.0;
const LOG_SPEC_OFFSET: f64 = 4.0;
const LOG_SPEC_DIVISOR: f64 = 4.0;

/// Slaney mel scale constants (`librosa` / HuggingFace `mel_scale="slaney"`).
const SLANEY_F_SP: f64 = 200.0 / 3.0;
const SLANEY_MIN_LOG_HZ: f64 = 1000.0;
const SLANEY_MIN_LOG_MEL: f64 = 15.0;
/// `log(6.4) / 27.0` — not a `const` item because `f64::ln` is not const-evaluable.
#[inline(always)]
fn slaney_logstep() -> f64 {
    6.4_f64.ln() / 27.0
}

// ---------------------------------------------------------------------------------------------
// Minimal complex arithmetic + mixed-radix FFT (std only)
// ---------------------------------------------------------------------------------------------

/// Single-precision complex value (kept private; the front-end never leaves `f32`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Cx {
    re: f32,
    im: f32,
}

impl Cx {
    const ZERO: Self = Self { re: 0.0, im: 0.0 };
    const ONE: Self = Self { re: 1.0, im: 0.0 };

    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self {
            re: self.re + other.re,
            im: self.im + other.im,
        }
    }

    #[inline(always)]
    fn mul(self, other: Self) -> Self {
        Self {
            re: self.re * other.re - self.im * other.im,
            im: self.re * other.im + self.im * other.re,
        }
    }

    #[inline(always)]
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    #[inline(always)]
    fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
}

/// Smallest prime factor of `n` (`n >= 2`).
fn smallest_prime_factor(n: usize) -> usize {
    if n.is_multiple_of(2) {
        return 2;
    }
    let mut p = 3;
    while p * p <= n {
        if n.is_multiple_of(p) {
            return p;
        }
        p += 2;
    }
    n
}

/// Precomputed `W_n^k = exp(-2*pi*i*k/n)` table for one transform length.
struct StageTable {
    len: usize,
    twiddles: Vec<Cx>,
}

/// Naive DFT used only for prime-length sub-transforms (`5` in practice).
fn dft_direct(out: &mut [Cx], scratch: &mut [Cx], table: &[Cx]) {
    let n = out.len();
    for (k, slot) in scratch.iter_mut().take(n).enumerate() {
        let mut acc = Cx::ZERO;
        for (j, &x) in out.iter().enumerate() {
            acc = acc.add(x.mul(table[(j * k) % n]));
        }
        *slot = acc;
    }
    out.copy_from_slice(&scratch[..n]);
}

/// In-place forward mixed-radix Cooley-Tukey FFT (`scratch.len() >= 4 * x.len()`).
fn fft_recursive(x: &mut [Cx], scratch: &mut [Cx], plan: &MelPlan) {
    let n = x.len();
    if n <= 1 {
        return;
    }
    let table = plan.stage(n);
    let p = smallest_prime_factor(n);
    let m = n / p;
    if m == 1 {
        dft_direct(x, scratch, table);
        return;
    }

    let (tmp, rest) = scratch.split_at_mut(n);
    // Decimation in time: p interleaved sub-sequences of length m.
    for r in 0..p {
        for j in 0..m {
            tmp[r * m + j] = x[j * p + r];
        }
    }
    for r in 0..p {
        fft_recursive(&mut tmp[r * m..(r + 1) * m], rest, plan);
    }

    // Combine: X[k] = sum_r W_n^(r*k) * Z_r[k mod m] (k < n, so the table is indexed directly).
    for kk in 0..m {
        for t in 0..p {
            let k = kk + t * m;
            let base = table[k];
            let mut w = Cx::ONE;
            let mut acc = Cx::ZERO;
            for r in 0..p {
                acc = acc.add(w.mul(tmp[r * m + kk]));
                w = w.mul(base);
            }
            x[k] = acc;
        }
    }
}

/// Reusable FFT workspace (stack-allocated, no per-frame heap traffic).
struct FftWork {
    z: [Cx; N_FFT / 2],
    scratch: [Cx; 2 * N_FFT],
}

impl Default for FftWork {
    fn default() -> Self {
        Self {
            z: [Cx::ZERO; N_FFT / 2],
            scratch: [Cx::ZERO; 2 * N_FFT],
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Cached Hann window, FFT twiddles and Slaney mel filterbank
// ---------------------------------------------------------------------------------------------

struct MelPlan {
    /// Periodic Hann window `w[k] = 0.5 * (1 - cos(2*pi*k/400))`.
    window: [f32; N_FFT],
    /// `exp(-2*pi*i*k/400)` for `k in 0..200` (used by the real-FFT untangling step).
    twiddle: [Cx; TWIDDLE_LEN],
    /// Per-length twiddle tables (`200 = 2 * 2 * 2 * 5 * 5`), sized once so the hot loops
    /// never pay a modulo or an integer division per butterfly.
    stages: Vec<StageTable>,
    /// Slaney-area-normalized triangular filters, row-major `[80, 201]`.
    filterbank: Vec<f32>,
    /// Per-band `[start, end)` span of exactly-non-zero weights (identical math, ~57x fewer
    /// multiply-adds: a triangular filter only touches a handful of FFT bins).
    spans: Vec<(u32, u32)>,
}

impl MelPlan {
    /// Twiddle table for a transform of length `len` (all lengths divide `400`).
    #[inline(always)]
    fn stage(&self, len: usize) -> &[Cx] {
        for stage in &self.stages {
            if stage.len == len {
                return &stage.twiddles;
            }
        }
        &[]
    }
}

#[inline(always)]
fn hz_to_mel_slaney(freq_hz: f64) -> f64 {
    if freq_hz < SLANEY_MIN_LOG_HZ {
        freq_hz / SLANEY_F_SP
    } else {
        SLANEY_MIN_LOG_MEL + (freq_hz / SLANEY_MIN_LOG_HZ).ln() / slaney_logstep()
    }
}

#[inline]
fn mel_to_hz_slaney(mel: f64) -> f64 {
    if mel < SLANEY_MIN_LOG_MEL {
        mel * SLANEY_F_SP
    } else {
        SLANEY_MIN_LOG_HZ * (slaney_logstep() * (mel - SLANEY_MIN_LOG_MEL)).exp()
    }
}

fn build_mel_plan() -> MelPlan {
    let mut window = [0.0f32; N_FFT];
    for (k, slot) in window.iter_mut().enumerate() {
        let phase = 2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64;
        *slot = (0.5 * (1.0 - phase.cos())) as f32;
    }

    let mut twiddle = [Cx::ONE; TWIDDLE_LEN];
    for (k, slot) in twiddle.iter_mut().enumerate() {
        let phase = -2.0 * std::f64::consts::PI * k as f64 / N_FFT as f64;
        *slot = Cx {
            re: phase.cos() as f32,
            im: phase.sin() as f32,
        };
    }

    // One twiddle table per transform length reached by `200 = 2 * 2 * 2 * 5 * 5`.
    let mut stages = Vec::new();
    let mut len = N_FFT / 2;
    while len >= 1 {
        let mut twiddles = Vec::with_capacity(len);
        for k in 0..len {
            let phase = -2.0 * std::f64::consts::PI * k as f64 / len as f64;
            twiddles.push(Cx {
                re: phase.cos() as f32,
                im: phase.sin() as f32,
            });
        }
        stages.push(StageTable { len, twiddles });
        if len == 1 {
            break;
        }
        len /= smallest_prime_factor(len);
    }

    // 82 linearly spaced mel points from hz_to_mel(0) to hz_to_mel(8000), converted back to Hz.
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(FMAX_HZ);
    let mut filter_freqs = [0.0f64; MEL_POINTS];
    for (i, slot) in filter_freqs.iter_mut().enumerate() {
        let mel = mel_min + (mel_max - mel_min) * i as f64 / (MEL_POINTS - 1) as f64;
        *slot = mel_to_hz_slaney(mel);
    }

    let mut fft_freqs = [0.0f64; N_FFT_BINS];
    for (k, slot) in fft_freqs.iter_mut().enumerate() {
        *slot = k as f64 * (SAMPLE_RATE_HZ / 2.0) / (N_FFT_BINS - 1) as f64;
    }

    let mut filterbank = vec![0.0f32; SMART_TURN_MEL_BINS * N_FFT_BINS];
    let mut spans = vec![(0u32, 0u32); SMART_TURN_MEL_BINS];
    for m in 0..SMART_TURN_MEL_BINS {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let left_span = f_center - f_left;
        let right_span = f_right - f_center;
        // Slaney area normalization keeps filter energy comparable across bands.
        let enorm = 2.0 / (f_right - f_left);
        let row = &mut filterbank[m * N_FFT_BINS..(m + 1) * N_FFT_BINS];
        let mut start = N_FFT_BINS;
        let mut end = 0usize;
        for (k, slot) in row.iter_mut().enumerate() {
            let f = fft_freqs[k];
            let lower = (f - f_left) / left_span;
            let upper = (f_right - f) / right_span;
            let weight = (lower.min(upper).max(0.0) * enorm) as f32;
            *slot = weight;
            if weight != 0.0 {
                start = start.min(k);
                end = k + 1;
            }
        }
        spans[m] = if end > start {
            (start as u32, end as u32)
        } else {
            (0, 0)
        };
    }

    MelPlan {
        window,
        twiddle,
        stages,
        filterbank,
        spans,
    }
}

fn mel_plan() -> &'static MelPlan {
    static PLAN: OnceLock<MelPlan> = OnceLock::new();
    PLAN.get_or_init(build_mel_plan)
}

/// Reflect index mapping for the `[200 | 128_000 | 200]` numpy-style `mode='reflect'` padding.
#[inline(always)]
fn reflect_sample(norm: &[f32], padded_index: usize) -> f32 {
    if padded_index < REFLECT_PAD {
        norm[REFLECT_PAD - padded_index]
    } else {
        let inner = padded_index - REFLECT_PAD;
        if inner < SMART_TURN_WINDOW_SAMPLES {
            norm[inner]
        } else {
            norm[SMART_TURN_WINDOW_SAMPLES - 2 - (inner - SMART_TURN_WINDOW_SAMPLES)]
        }
    }
}

/// Power spectrum (201 bins) of one windowed 400-sample frame.
fn power_spectrum_400(
    windowed: &[f32; N_FFT],
    work: &mut FftWork,
    plan: &MelPlan,
    out: &mut [f32; N_FFT_BINS],
) {
    // Real-input packing: z[n] = x[2n] + i * x[2n+1] -> one 200-point complex FFT.
    for n in 0..TWIDDLE_LEN {
        work.z[n] = Cx {
            re: windowed[2 * n],
            im: windowed[2 * n + 1],
        };
    }
    fft_recursive(&mut work.z, &mut work.scratch, plan);

    let z0 = work.z[0];
    // Bin 0 and the Nyquist bin collapse to real values.
    let dc = z0.re + z0.im;
    out[0] = dc * dc;
    let nyquist = z0.re - z0.im;
    out[N_FFT_BINS - 1] = nyquist * nyquist;

    for k in 1..TWIDDLE_LEN {
        let a = work.z[k];
        let b = work.z[TWIDDLE_LEN - k].conj();
        // E[k] = (Z[k] + conj(Z[-k])) / 2, O[k] = -i * (Z[k] - conj(Z[-k])) / 2
        let e = Cx {
            re: 0.5 * (a.re + b.re),
            im: 0.5 * (a.im + b.im),
        };
        let o = Cx {
            re: 0.5 * (a.im - b.im),
            im: -0.5 * (a.re - b.re),
        };
        let rotated = plan.twiddle[k].mul(o);
        out[k] = e.add(rotated).norm_sq();
    }
}

/// Compute the exact `[80, 800]` row-major Whisper log-Mel feature matrix for Smart Turn v3.2.
///
/// * audio longer than 8 s -> only the trailing `128_000` samples are used;
/// * audio shorter than 8 s -> the signal is **right-aligned** behind leading zeros;
/// * the padded window is normalized with `zero_mean_unit_var_norm` in `f64`;
/// * 800 STFT frames of `n_fft = 400`, `hop_length = 160` are projected onto 80 Slaney mel
///   bands, `log10`-compressed, clamped to an 8 dB dynamic range and scaled to `[-1, 1]`.
pub fn compute_whisper_mel_80x800(audio_16k_f32: &[f32]) -> Vec<f32> {
    let plan = mel_plan();

    // ---- 1. Window the tail (or left-pad a short clip) --------------------------------
    let available = audio_16k_f32.len().min(SMART_TURN_WINDOW_SAMPLES);
    let src = &audio_16k_f32[audio_16k_f32.len() - available..];
    let pad = SMART_TURN_WINDOW_SAMPLES - available;

    // ---- 2. zero_mean_unit_var_norm over the whole padded window (f64) ----------------
    let mut sum = 0.0f64;
    for &s in src {
        sum += s as f64;
    }
    let mean = sum / SMART_TURN_WINDOW_SAMPLES as f64;
    let mut var_sum = pad as f64 * mean * mean;
    for &s in src {
        let d = s as f64 - mean;
        var_sum += d * d;
    }
    let var = var_sum / SMART_TURN_WINDOW_SAMPLES as f64;

    let mut norm = vec![0.0f32; SMART_TURN_WINDOW_SAMPLES];
    if var > 0.0 {
        let inv_std = 1.0 / (var + NORM_EPSILON).sqrt();
        if pad > 0 {
            let zero_sample = (-mean * inv_std) as f32;
            norm[..pad].fill(zero_sample);
        }
        for (slot, &s) in norm[pad..].iter_mut().zip(src.iter()) {
            *slot = ((s as f64 - mean) * inv_std) as f32;
        }
    }

    // ---- 3./4. Reflect padding + STFT + mel projection --------------------------------
    let mut mel = vec![0.0f32; SMART_TURN_MEL_LEN];
    let mut windowed = [0.0f32; N_FFT];
    let mut power = [0.0f32; N_FFT_BINS];
    let mut work = FftWork::default();

    for t in 0..SMART_TURN_MEL_FRAMES {
        let start = t * HOP_LENGTH;
        for (j, slot) in windowed.iter_mut().enumerate() {
            *slot = reflect_sample(&norm, start + j) * plan.window[j];
        }
        power_spectrum_400(&windowed, &mut work, plan, &mut power);

        for m in 0..SMART_TURN_MEL_BINS {
            let (band_start, band_end) = plan.spans[m];
            let (band_start, band_end) = (band_start as usize, band_end as usize);
            let weights = &plan.filterbank[m * N_FFT_BINS + band_start..m * N_FFT_BINS + band_end];
            let bins = &power[band_start..band_end];
            let mut acc = 0.0f32;
            for (w, p) in weights.iter().zip(bins.iter()) {
                acc += w * p;
            }
            mel[m * SMART_TURN_MEL_FRAMES + t] = acc;
        }
    }

    // ---- 5. log10 + Whisper dynamic-range clamping / scaling ---------------------------
    let mut log_spec = vec![0.0f32; SMART_TURN_MEL_LEN];
    let mut max_val = f32::NEG_INFINITY;
    for (slot, &value) in log_spec.iter_mut().zip(mel.iter()) {
        let log_value = (value as f64).max(LOG_SPEC_FLOOR).log10() as f32;
        if log_value > max_val {
            max_val = log_value;
        }
        *slot = log_value;
    }
    let floor = max_val - DYNAMIC_RANGE_DB as f32;
    for slot in log_spec.iter_mut() {
        *slot = (slot.max(floor) + LOG_SPEC_OFFSET as f32) / LOG_SPEC_DIVISOR as f32;
    }
    log_spec
}

// ---------------------------------------------------------------------------------------------
// Static ONNX Runtime C API (ORT_API_VERSION = 17, append-only vtable slots)
// ---------------------------------------------------------------------------------------------

const ORT_API_VERSION: u32 = 17;
const ORT_LOGGING_LEVEL_WARNING: c_int = 2;
const ORT_SEQUENTIAL: c_int = 0;
const ORT_ENABLE_ALL: c_int = 99;
const ORT_ARENA_ALLOCATOR: c_int = 1;
const ORT_MEM_TYPE_DEFAULT: c_int = 0;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;
/// `intra_op` worker threads (feature extraction runs on the caller's thread already).
const ORT_INTRA_OP_THREADS: c_int = 2;
const ORT_INTER_OP_THREADS: c_int = 1;

#[repr(C)]
struct OrtApiBase {
    /// `unsafe extern "C" fn(u32) -> *const *const c_void`
    get_api: unsafe extern "C" fn(u32) -> *const *const c_void,
    /// `unsafe extern "C" fn() -> *const c_char`
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

unsafe extern "C" {
    fn OrtGetApiBase() -> *const OrtApiBase;
}

type GetErrorMessageFn = unsafe extern "C" fn(*const c_void) -> *const c_char;
type CreateEnvFn = unsafe extern "C" fn(c_int, *const c_char, *mut *mut c_void) -> *mut c_void;
type CreateSessionFn = unsafe extern "C" fn(
    *const c_void,
    *const c_char,
    *const c_void,
    *mut *mut c_void,
) -> *mut c_void;
type RunFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_void,
    *const *const c_char,
    *const *const c_void,
    usize,
    *const *const c_char,
    usize,
    *mut *mut c_void,
) -> *mut c_void;
type CreateSessionOptionsFn = unsafe extern "C" fn(*mut *mut c_void) -> *mut c_void;
type SessionOptionsSetIntFn = unsafe extern "C" fn(*mut c_void, c_int) -> *mut c_void;
type CreateTensorWithDataFn = unsafe extern "C" fn(
    *const c_void,
    *mut c_void,
    usize,
    *const i64,
    usize,
    c_int,
    *mut *mut c_void,
) -> *mut c_void;
type GetTensorMutableDataFn = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;
type CreateCpuMemoryInfoFn = unsafe extern "C" fn(c_int, c_int, *mut *mut c_void) -> *mut c_void;
type ReleaseFn = unsafe extern "C" fn(*mut c_void);

/// Resolved vtable (function pointers pulled out of ORT's append-only `OrtApi` table once).
struct OrtVtable {
    version: String,
    get_error_message: GetErrorMessageFn,
    create_env: CreateEnvFn,
    create_session: CreateSessionFn,
    run: RunFn,
    create_session_options: CreateSessionOptionsFn,
    set_session_execution_mode: SessionOptionsSetIntFn,
    set_session_graph_optimization_level: SessionOptionsSetIntFn,
    set_intra_op_num_threads: SessionOptionsSetIntFn,
    set_inter_op_num_threads: SessionOptionsSetIntFn,
    create_tensor_with_data: CreateTensorWithDataFn,
    get_tensor_mutable_data: GetTensorMutableDataFn,
    create_cpu_memory_info: CreateCpuMemoryInfoFn,
    /// Resolved for completeness: the shared process-global `OrtEnv` is intentionally never
    /// released (releasing it would invalidate sessions held by other threads / sherpa-onnx).
    #[allow(dead_code)]
    release_env: ReleaseFn,
    release_status: ReleaseFn,
    release_memory_info: ReleaseFn,
    release_session: ReleaseFn,
    release_value: ReleaseFn,
    release_session_options: ReleaseFn,
}

/// Copy one pointer-sized vtable slot out of ORT's `OrtApi` table.
unsafe fn ort_slot<T: Copy>(table: *const *const c_void, index: usize) -> Result<T, String> {
    let raw = unsafe { *table.add(index) };
    if raw.is_null() {
        return Err(format!("ONNX Runtime OrtApi slot {index} is null"));
    }
    Ok(unsafe { std::mem::transmute_copy::<*const c_void, T>(&raw) })
}

impl OrtVtable {
    fn get() -> Result<&'static Self, SmartTurnError> {
        static VTABLE: OnceLock<Result<OrtVtable, String>> = OnceLock::new();
        match VTABLE.get_or_init(Self::init) {
            Ok(vtable) => Ok(vtable),
            Err(err) => Err(SmartTurnError::OrtApi(err.clone())),
        }
    }

    fn init() -> Result<Self, String> {
        unsafe {
            let base = OrtGetApiBase();
            if base.is_null() {
                return Err("OrtGetApiBase() returned a null OrtApiBase".to_owned());
            }
            let version = {
                let raw = ((*base).get_version_string)();
                if raw.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(raw).to_string_lossy().into_owned()
                }
            };
            let table = ((*base).get_api)(ORT_API_VERSION);
            if table.is_null() {
                return Err(format!(
                    "OrtApiBase::GetApi({ORT_API_VERSION}) is unavailable (ORT {version})"
                ));
            }
            Ok(Self {
                version,
                get_error_message: ort_slot(table, 2)?,
                create_env: ort_slot(table, 3)?,
                create_session: ort_slot(table, 7)?,
                run: ort_slot(table, 9)?,
                create_session_options: ort_slot(table, 10)?,
                set_session_execution_mode: ort_slot(table, 13)?,
                set_session_graph_optimization_level: ort_slot(table, 23)?,
                set_intra_op_num_threads: ort_slot(table, 24)?,
                set_inter_op_num_threads: ort_slot(table, 25)?,
                create_tensor_with_data: ort_slot(table, 49)?,
                get_tensor_mutable_data: ort_slot(table, 51)?,
                create_cpu_memory_info: ort_slot(table, 69)?,
                release_env: ort_slot(table, 92)?,
                release_status: ort_slot(table, 93)?,
                release_memory_info: ort_slot(table, 94)?,
                release_session: ort_slot(table, 95)?,
                release_value: ort_slot(table, 96)?,
                release_session_options: ort_slot(table, 100)?,
            })
        }
    }
}

/// Release a raw ORT handle on drop (session options, `OrtValue`, ...) so error paths never leak.
struct OrtHandle {
    ptr: *mut c_void,
    release: ReleaseFn,
}

impl OrtHandle {
    fn new(ptr: *mut c_void, release: ReleaseFn) -> Self {
        Self { ptr, release }
    }

    fn get(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for OrtHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.release)(self.ptr) };
            self.ptr = ptr::null_mut();
        }
    }
}

/// `OrtEnv` shared by every predictor in the process (and with `sherpa-onnx`).
struct SharedOrtEnv(*mut c_void);

// SAFETY: ORT's `OrtEnv` is documented as thread-safe; it lives for the process lifetime.
unsafe impl Send for SharedOrtEnv {}
unsafe impl Sync for SharedOrtEnv {}

fn ort_status_message(vtable: &OrtVtable, status: *mut c_void) -> String {
    unsafe {
        let raw = (vtable.get_error_message)(status);
        if raw.is_null() {
            return "unknown ONNX Runtime error".to_owned();
        }
        CStr::from_ptr(raw).to_string_lossy().into_owned()
    }
}

fn check_status(vtable: &OrtVtable, status: *mut c_void) -> Result<(), SmartTurnError> {
    if status.is_null() {
        return Ok(());
    }
    let message = ort_status_message(vtable, status);
    unsafe { (vtable.release_status)(status) };
    Err(SmartTurnError::OrtRuntime(message))
}

/// Lazily create the single process-global `OrtEnv` (never released at exit).
fn shared_ort_env() -> Result<*mut c_void, SmartTurnError> {
    static ENV: OnceLock<Result<SharedOrtEnv, String>> = OnceLock::new();
    let resolved = ENV.get_or_init(|| {
        let vtable = OrtVtable::get().map_err(|err| err.to_string())?;
        let mut env: *mut c_void = ptr::null_mut();
        let status = unsafe {
            (vtable.create_env)(
                ORT_LOGGING_LEVEL_WARNING,
                c"stenel-smart-turn".as_ptr(),
                &mut env,
            )
        };
        if !status.is_null() {
            let message = ort_status_message(vtable, status);
            unsafe { (vtable.release_status)(status) };
            return Err(message);
        }
        if env.is_null() {
            return Err("CreateEnv returned a null OrtEnv".to_owned());
        }
        Ok(SharedOrtEnv(env))
    });
    match resolved {
        Ok(env) => Ok(env.0),
        Err(message) => Err(SmartTurnError::OrtApi(message.clone())),
    }
}

// ---------------------------------------------------------------------------------------------
// Public error surface
// ---------------------------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
pub enum SmartTurnError {
    /// The model file is absent on disk.
    #[error("smart turn model not found: {0}")]
    ModelMissing(PathBuf),
    /// The model path cannot be represented as a C string.
    #[error("invalid smart turn model path: {0}")]
    InvalidPath(String),
    /// ONNX Runtime's C API could not be reached (`OrtGetApiBase()` / `GetApi(17)`).
    #[error("smart turn ONNX Runtime API unavailable: {0}")]
    OrtApi(String),
    /// ONNX Runtime reported an error status.
    #[error("smart turn ONNX Runtime error: {0}")]
    OrtRuntime(String),
    /// The graph returned a value that is not a finite completion probability.
    #[error("smart turn produced a non-finite logit: {0}")]
    InvalidOutput(f32),
}

// ---------------------------------------------------------------------------------------------
// Predictor
// ---------------------------------------------------------------------------------------------

/// Smart Turn v3.2 completion-probability predictor backed by the static ONNX Runtime archive.
pub struct SmartTurnPredictor {
    session: *mut c_void,
    memory_info: *mut c_void,
    run_count: u64,
}

// SAFETY: the ORT session is used exclusively through `&mut self`; ORT sessions support
// single-threaded `Run` from any thread, so moving one between threads is sound.
unsafe impl Send for SmartTurnPredictor {}

impl SmartTurnPredictor {
    /// Load `smart-turn-v3.2-cpu.onnx` through `OrtGetApiBase()->GetApi(17)`.
    pub fn load(model_path: &Path) -> Result<Self, SmartTurnError> {
        if !model_path.is_file() {
            return Err(SmartTurnError::ModelMissing(model_path.to_path_buf()));
        }
        let vtable = OrtVtable::get()?;
        let env = shared_ort_env()?;

        let path_text = model_path
            .to_str()
            .ok_or_else(|| SmartTurnError::InvalidPath(model_path.display().to_string()))?;
        let path_c = std::ffi::CString::new(path_text)
            .map_err(|_| SmartTurnError::InvalidPath(path_text.to_owned()))?;

        let mut options: *mut c_void = ptr::null_mut();
        let status = unsafe { (vtable.create_session_options)(&mut options) };
        check_status(vtable, status)?;
        if options.is_null() {
            return Err(SmartTurnError::OrtRuntime(
                "CreateSessionOptions returned a null OrtSessionOptions".to_owned(),
            ));
        }
        let options_guard = OrtHandle::new(options, vtable.release_session_options);

        // Single-threaded execution + 2 intra-op workers + full graph optimization.
        check_status(vtable, unsafe {
            (vtable.set_session_execution_mode)(options_guard.get(), ORT_SEQUENTIAL)
        })?;
        check_status(vtable, unsafe {
            (vtable.set_session_graph_optimization_level)(options_guard.get(), ORT_ENABLE_ALL)
        })?;
        check_status(vtable, unsafe {
            (vtable.set_intra_op_num_threads)(options_guard.get(), ORT_INTRA_OP_THREADS)
        })?;
        check_status(vtable, unsafe {
            (vtable.set_inter_op_num_threads)(options_guard.get(), ORT_INTER_OP_THREADS)
        })?;

        let mut session: *mut c_void = ptr::null_mut();
        let status = unsafe {
            (vtable.create_session)(env, path_c.as_ptr(), options_guard.get(), &mut session)
        };
        check_status(vtable, status)?;
        // Session options are only needed while creating the session.
        drop(options_guard);
        if session.is_null() {
            return Err(SmartTurnError::OrtRuntime(
                "CreateSession returned a null OrtSession".to_owned(),
            ));
        }

        let mut memory_info: *mut c_void = ptr::null_mut();
        let status = unsafe {
            (vtable.create_cpu_memory_info)(
                ORT_ARENA_ALLOCATOR,
                ORT_MEM_TYPE_DEFAULT,
                &mut memory_info,
            )
        };
        if let Err(err) = check_status(vtable, status) {
            unsafe { (vtable.release_session)(session) };
            return Err(err);
        }
        if memory_info.is_null() {
            unsafe { (vtable.release_session)(session) };
            return Err(SmartTurnError::OrtRuntime(
                "CreateCpuMemoryInfo returned a null OrtMemoryInfo".to_owned(),
            ));
        }

        Ok(Self {
            session,
            memory_info,
            run_count: 0,
        })
    }

    /// Load the model when `model_path` is set, otherwise degrade gracefully to `None`.
    ///
    /// Never panics and never blocks recording: missing or unreadable models only produce one
    /// concise `stderr` note so the caller can keep its fixed hangover end-of-turn detection.
    pub fn try_load_optional(model_path: Option<&Path>) -> Option<Self> {
        match model_path {
            None => {
                eprintln!(
                    "smart-turn: model not configured; using fixed hangover end-of-turn detection"
                );
                None
            }
            Some(path) => match Self::load(path) {
                Ok(predictor) => Some(predictor),
                Err(err) => {
                    eprintln!(
                        "smart-turn: disabled ({err}); falling back to fixed hangover end-of-turn detection"
                    );
                    None
                }
            },
        }
    }

    /// Number of successful inferences (diagnostics / tests).
    #[inline]
    pub fn run_count(&self) -> u64 {
        self.run_count
    }

    /// Completion probability (`[0.0, 1.0]`) for 16 kHz mono `i16` PCM.
    ///
    /// `>= SMART_TURN_DEFAULT_THRESHOLD` means the speaker finished the turn.
    pub fn predict_completion_prob(&mut self, pcm_16k_i16: &[i16]) -> Result<f32, SmartTurnError> {
        let start = pcm_16k_i16.len().saturating_sub(SMART_TURN_WINDOW_SAMPLES);
        let mut samples = Vec::with_capacity(pcm_16k_i16.len() - start);
        samples.extend(
            pcm_16k_i16[start..]
                .iter()
                .map(|&s| f32::from(s) * (1.0 / 32_768.0)),
        );
        self.predict_completion_prob_f32(&samples)
    }

    /// Completion probability (`[0.0, 1.0]`) for 16 kHz mono `f32` PCM in `[-1.0, 1.0]`.
    pub fn predict_completion_prob_f32(
        &mut self,
        pcm_16k_f32: &[f32],
    ) -> Result<f32, SmartTurnError> {
        let features = compute_whisper_mel_80x800(pcm_16k_f32);
        self.run_features(&features)
    }

    /// Run the graph on a precomputed flat `[80, 800]` feature matrix.
    fn run_features(&mut self, features: &[f32]) -> Result<f32, SmartTurnError> {
        let vtable = OrtVtable::get()?;
        let dims: [i64; 3] = [1, SMART_TURN_MEL_BINS as i64, SMART_TURN_MEL_FRAMES as i64];
        let byte_len = std::mem::size_of_val(features);

        let mut input_ptr: *mut c_void = ptr::null_mut();
        let status = unsafe {
            (vtable.create_tensor_with_data)(
                self.memory_info,
                features.as_ptr() as *mut c_void,
                byte_len,
                dims.as_ptr(),
                dims.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &mut input_ptr,
            )
        };
        check_status(vtable, status)?;
        if input_ptr.is_null() {
            return Err(SmartTurnError::OrtRuntime(
                "CreateTensorWithDataAsOrtValue returned a null OrtValue".to_owned(),
            ));
        }
        let input_guard = OrtHandle::new(input_ptr, vtable.release_value);

        let input_names = [c"input_features".as_ptr()];
        let output_names = [c"logits".as_ptr()];
        let inputs: [*const c_void; 1] = [input_guard.get()];
        let mut outputs: [*mut c_void; 1] = [ptr::null_mut()];

        let status = unsafe {
            (vtable.run)(
                self.session,
                ptr::null(),
                input_names.as_ptr(),
                inputs.as_ptr(),
                inputs.len(),
                output_names.as_ptr(),
                output_names.len(),
                outputs.as_mut_ptr(),
            )
        };
        check_status(vtable, status)?;
        if outputs[0].is_null() {
            return Err(SmartTurnError::OrtRuntime(
                "Run returned a null output OrtValue".to_owned(),
            ));
        }
        let output_guard = OrtHandle::new(outputs[0], vtable.release_value);

        let mut raw: *mut c_void = ptr::null_mut();
        let status = unsafe { (vtable.get_tensor_mutable_data)(output_guard.get(), &mut raw) };
        check_status(vtable, status)?;
        if raw.is_null() {
            return Err(SmartTurnError::OrtRuntime(
                "GetTensorMutableData returned a null pointer".to_owned(),
            ));
        }

        let logit = unsafe { *(raw as *const f32) };
        self.run_count = self.run_count.saturating_add(1);
        if !logit.is_finite() {
            return Err(SmartTurnError::InvalidOutput(logit));
        }
        Ok(logit.clamp(0.0, 1.0))
    }
}

impl Drop for SmartTurnPredictor {
    fn drop(&mut self) {
        if let Ok(vtable) = OrtVtable::get() {
            unsafe {
                if !self.session.is_null() {
                    (vtable.release_session)(self.session);
                }
                if !self.memory_info.is_null() {
                    (vtable.release_memory_info)(self.memory_info);
                }
            }
        }
        self.session = ptr::null_mut();
        self.memory_info = ptr::null_mut();
    }
}

/// ONNX Runtime version string of the statically linked library (empty when unavailable).
pub fn ort_version() -> String {
    match OrtVtable::get() {
        Ok(vtable) => vtable.version.clone(),
        Err(_) => String::new(),
    }
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft_power(samples: &[f32]) -> Vec<f64> {
        let n = samples.len();
        let mut out = Vec::with_capacity(n / 2 + 1);
        for k in 0..=n / 2 {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (j, &x) in samples.iter().enumerate() {
                let phase = -2.0 * std::f64::consts::PI * (k * j) as f64 / n as f64;
                re += x as f64 * phase.cos();
                im += x as f64 * phase.sin();
            }
            out.push(re * re + im * im);
        }
        out
    }

    /// 400-point real FFT must match a naive DFT on synthetic multi-tone input.
    #[test]
    fn fft_400_matches_naive_dft() {
        let plan = mel_plan();
        let mut samples = [0.0f32; N_FFT];
        for (i, slot) in samples.iter_mut().enumerate() {
            let t = i as f32 / N_FFT as f32;
            *slot = 0.71 * (2.0 * std::f32::consts::PI * 5.0 * t).sin()
                + 0.33 * (2.0 * std::f32::consts::PI * 37.0 * t + 0.4).cos()
                + 0.19 * (2.0 * std::f32::consts::PI * 113.0 * t + 1.1).sin()
                + 0.07;
        }

        let mut work = FftWork::default();
        let mut power = [0.0f32; N_FFT_BINS];
        power_spectrum_400(&samples, &mut work, plan, &mut power);

        let reference = naive_dft_power(&samples);
        let mut max_err = 0.0f64;
        for (k, &expected) in reference.iter().enumerate() {
            let got = power[k] as f64;
            let scale = expected.max(1.0);
            let err = (got - expected).abs() / scale;
            if err > max_err {
                max_err = err;
            }
        }
        eprintln!("fft_400 max relative error = {max_err:.3e}");
        assert!(
            max_err < 1e-4,
            "400-point FFT deviates from naive DFT by {max_err:.3e} (relative)"
        );

        // Parseval sanity check: total power of a real signal equals sum of squared samples.
        let total: f64 = samples.iter().map(|&s| (s as f64) * (s as f64)).sum();
        let mut spectral = power[0] as f64 + power[N_FFT_BINS - 1] as f64;
        for bin in &power[1..N_FFT_BINS - 1] {
            spectral += 2.0 * f64::from(*bin);
        }
        let energy_err = (spectral - total * N_FFT as f64).abs() / (total * N_FFT as f64);
        assert!(energy_err < 1e-3, "Parseval mismatch: {energy_err:.3e}");
    }

    /// Shape, sanity bounds, left padding, silence stability and dynamic-range clamping.
    #[test]
    fn compute_whisper_mel_shape_padding_and_bounds() {
        let mel = compute_whisper_mel_80x800(&[]);
        assert_eq!(mel.len(), SMART_TURN_MEL_LEN);
        assert_eq!(mel.len(), 64_000);

        // Digital silence must normalize to the constant log-floor value (finite, no NaN).
        assert!(mel.iter().all(|v| v.is_finite()));
        let first = mel[0];
        assert!(
            mel.iter().all(|&v| (v - first).abs() < 1e-6),
            "all-silence mel must be constant"
        );

        // Short clip: speech energy must be right-aligned (last column carries the signal).
        let mut clip = vec![0.0f32; SMART_TURN_SAMPLE_RATE as usize]; // 1 s tone
        for (i, slot) in clip.iter_mut().enumerate() {
            let t = i as f32 / SMART_TURN_SAMPLE_RATE as f32;
            *slot = 0.25 * (2.0 * std::f32::consts::PI * 440.0 * t).sin();
        }
        let mel_short = compute_whisper_mel_80x800(&clip);
        assert_eq!(mel_short.len(), 64_000);
        assert!(mel_short.iter().all(|v| v.is_finite()));

        let column_energy = |features: &[f32], t: usize| -> f32 {
            let mut acc = 0.0f32;
            for m in 0..SMART_TURN_MEL_BINS {
                acc += features[m * SMART_TURN_MEL_FRAMES + t];
            }
            acc
        };
        let leading = column_energy(&mel_short, 0);
        let trailing = column_energy(&mel_short, SMART_TURN_MEL_FRAMES - 2);
        assert!(
            trailing > leading + 1.0,
            "1 s clip must be left-zero-padded (leading={leading}, trailing={trailing})"
        );

        // Dynamic-range clamp: every value lies within 8 dB of the maximum after scaling.
        let max_out = mel_short.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for (i, &v) in mel_short.iter().enumerate() {
            assert!(v <= max_out + 1e-6, "mel[{i}]={v} exceeds max {max_out}");
            assert!(
                v >= max_out - (DYNAMIC_RANGE_DB as f32 / LOG_SPEC_DIVISOR as f32) - 1e-4,
                "mel[{i}]={v} violates the 8 dB dynamic-range clamp below {max_out}"
            );
        }

        // Long input is truncated to the trailing 8 s: only the tail content matters.
        let mut long = vec![0.0f32; SMART_TURN_WINDOW_SAMPLES + 32_000];
        for (i, slot) in long.iter_mut().enumerate() {
            let t = i as f32 / SMART_TURN_SAMPLE_RATE as f32;
            *slot = 0.2 * (2.0 * std::f32::consts::PI * 330.0 * t).sin();
        }
        let mel_long = compute_whisper_mel_80x800(&long);
        assert_eq!(mel_long.len(), 64_000);
        assert!(mel_long.iter().all(|v| v.is_finite()));
    }

    /// Missing models degrade to `None` instead of panicking or blocking the caller.
    #[test]
    fn try_load_optional_missing_model_gracefully_returns_none() {
        assert!(SmartTurnPredictor::try_load_optional(None).is_none());
        let missing = std::env::temp_dir().join("stenel-smart-turn-does-not-exist.onnx");
        assert!(SmartTurnPredictor::try_load_optional(Some(missing.as_path())).is_none());
        assert!(matches!(
            SmartTurnPredictor::load(&missing),
            Err(SmartTurnError::ModelMissing(_))
        ));
    }

    /// Real model inference, ORT version wiring and warm latency budget (host-dependent).
    #[test]
    fn real_smart_turn_model_inference_and_latency() {
        let model_path = crate::credentials::ModelAssetPaths::resolve(None, None).smart_turn_model;
        let Some(model_path) = model_path else {
            eprintln!("smart turn model not present on this host; skipping real inference test");
            return;
        };

        let version = ort_version();
        assert!(
            !version.is_empty(),
            "statically linked ONNX Runtime must report a version string"
        );
        eprintln!("smart turn: ORT {version}, model {}", model_path.display());

        let mut predictor =
            SmartTurnPredictor::load(&model_path).expect("real smart turn model must load");

        // 2 s of speech-like tone followed by a 0.4 s silence tail.
        let mut speech = Vec::with_capacity(38_400);
        for i in 0..32_000 {
            let t = i as f32 / SMART_TURN_SAMPLE_RATE as f32;
            let envelope = 0.6 + 0.4 * (2.0 * std::f32::consts::PI * 3.5 * t).sin();
            speech.push(
                0.08 * envelope
                    * ((2.0 * std::f32::consts::PI * 180.0 * t).sin()
                        + 0.5 * (2.0 * std::f32::consts::PI * 900.0 * t).sin()),
            );
        }
        speech.extend(std::iter::repeat_n(0.0f32, 6_400));
        let silence = vec![0.0f32; SMART_TURN_SAMPLE_RATE as usize];

        // Warm up (first Run initializes ORT's per-session arenas).
        let warm = predictor
            .predict_completion_prob_f32(&speech)
            .expect("warm-up inference must succeed");
        assert!(warm.is_finite() && (0.0..=1.0).contains(&warm));

        // Warm latency = best of three runs (debug builds of the front-end are noisy and
        // `cargo test` runs several audio tests on parallel threads).
        let mut elapsed_ms = f64::INFINITY;
        let mut prob_speech = 0.0f32;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            prob_speech = predictor
                .predict_completion_prob_f32(&speech)
                .expect("speech inference must succeed");
            elapsed_ms = elapsed_ms.min(started.elapsed().as_secs_f64() * 1_000.0);
        }
        let prob_silence = predictor
            .predict_completion_prob_f32(&silence)
            .expect("silence inference must succeed");

        // i16 entry point must agree with the f32 path on the same audio.
        let speech_i16: Vec<i16> = speech
            .iter()
            .map(|&s| (s.clamp(-1.0, 1.0) * 32_767.0) as i16)
            .collect();
        let prob_i16 = predictor
            .predict_completion_prob(&speech_i16)
            .expect("i16 inference must succeed");

        eprintln!(
            "smart turn real inference: warm_ms={elapsed_ms:.2}, p_speech={prob_speech:.4}, p_i16={prob_i16:.4}, p_silence={prob_silence:.4}, runs={}",
            predictor.run_count()
        );

        for p in [prob_speech, prob_silence, prob_i16] {
            assert!(p.is_finite(), "completion probability must be finite: {p}");
            assert!(
                (0.0..=1.0).contains(&p),
                "completion probability must stay in [0, 1]: {p}"
            );
        }
        assert!(
            (prob_i16 - prob_speech).abs() < 0.30,
            "i16 and f32 paths disagree: {prob_i16} vs {prob_speech}"
        );
        assert!(
            elapsed_ms < 150.0,
            "warm Smart Turn inference took {elapsed_ms:.2} ms (> 150 ms budget)"
        );
    }
}
