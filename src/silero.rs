//! Shared compiled Silero VAD v6.3 ONNX model (`tract-onnx`) and canonical-path cache.
//!
//! Consumed by both `crate::meeting::vad` and `crate::voice::vad` so compiled ONNX graphs are
//! loaded lazily via `tokio::task::spawn_blocking`, reused across mode switches, and released
//! cleanly on idle exit.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use thiserror::Error;
use tract_onnx::prelude::*;

/// Required sample rate for `silero_vad_16k.onnx` (Hz).
pub const SILERO_SAMPLE_RATE: u32 = 16_000;

/// Silero VAD streaming chunk size (512 samples @ 16 kHz = 32.000 ms).
pub const SILERO_FRAME_SAMPLES: usize = 512;

/// Silero VAD LSTM context prefix length (64 samples from end of previous frame).
pub const SILERO_CONTEXT_SAMPLES: usize = 64;

/// Total input length per Silero v6.3 inference call (`64 + 512 = 576`).
pub const SILERO_INPUT_SAMPLES: usize = SILERO_CONTEXT_SAMPLES + SILERO_FRAME_SAMPLES;

/// Errors produced when loading or executing the shared Silero VAD ONNX model.
#[derive(Debug, Error)]
pub enum SileroError {
    #[error("failed to load or optimize Silero VAD ONNX model at {path}: {source}")]
    ModelLoad {
        path: PathBuf,
        #[source]
        source: TractError,
    },
    #[error("Silero VAD ONNX inference failed: {0}")]
    Inference(#[from] TractError),
    #[error("failed to join blocking Silero VAD load task: {0}")]
    Join(String),
}

/// Immutable compiled Silero VAD ONNX plan (`Send + Sync + Clone`), reused across both `meeting`
/// and `voice` sessions with fresh per-session LSTM state.
#[derive(Clone)]
pub struct CompiledSileroModel {
    plan: Arc<TypedRunnableModel>,
}

impl CompiledSileroModel {
    /// Load and optimize `silero_vad_16k.onnx` with fixed streaming input facts:
    /// - input 0: `f32[1, 576]` (64 context + 512 new samples)
    /// - input 1: `f32[2, 1, 128]` (LSTM state)
    /// - input 2: `i64[]` (scalar sample rate 16000)
    pub fn load(model_path: &Path) -> Result<Self, SileroError> {
        let plan = tract_onnx::onnx()
            .model_for_path(model_path)
            .and_then(|m| m.with_input_fact(0, f32::fact([1, SILERO_INPUT_SAMPLES]).into()))
            .and_then(|m| m.with_input_fact(1, f32::fact([2, 1, 128]).into()))
            .and_then(|m| m.with_input_fact(2, i64::fact(&[] as &[usize]).into()))
            .and_then(|m| m.into_optimized())
            .and_then(|m| m.into_runnable())
            .map_err(|source| SileroError::ModelLoad {
                path: model_path.to_path_buf(),
                source,
            })?;

        Ok(Self { plan })
    }
}

/// Stateful per-session Silero VAD v6.3 streaming ONNX runner.
pub struct SileroVadRunner {
    plan: Arc<TypedRunnableModel>,
    context: [f32; SILERO_CONTEXT_SAMPLES],
    state: tract_ndarray::Array3<f32>,
    sr_tvalue: TValue,
}

impl SileroVadRunner {
    pub fn new(model: &CompiledSileroModel) -> Self {
        let sr = tract_ndarray::arr0(SILERO_SAMPLE_RATE as i64);
        Self {
            plan: Arc::clone(&model.plan),
            context: [0.0; SILERO_CONTEXT_SAMPLES],
            state: tract_ndarray::Array3::<f32>::zeros((2, 1, 128)),
            sr_tvalue: sr.into_tensor().into(),
        }
    }

    pub fn reset(&mut self) {
        self.context.fill(0.0);
        self.state.fill(0.0);
    }

    /// L2 norm of the internal LSTM state tensor (diagnostic / unit-test verification).
    pub fn state_l2_norm(&self) -> f32 {
        self.state
            .iter()
            .map(|&v| v * v)
            .sum::<f32>()
            .sqrt()
    }

    /// L2 norm of the 64-sample context suffix (diagnostic / unit-test verification).
    pub fn context_l2_norm(&self) -> f32 {
        self.context
            .iter()
            .map(|&v| v * v)
            .sum::<f32>()
            .sqrt()
    }

    /// Run one strict 512-sample (32 ms) streaming inference step and return speech probability in `[0.0, 1.0]`.
    pub fn infer_frame(&mut self, samples_512: &[f32; SILERO_FRAME_SAMPLES]) -> Result<f32, SileroError> {
        let mut input = tract_ndarray::Array2::<f32>::zeros((1, SILERO_INPUT_SAMPLES));
        {
            let slice = input
                .as_slice_mut()
                .expect("contiguous [1, 576] input array");
            slice[..SILERO_CONTEXT_SAMPLES].copy_from_slice(&self.context);
            slice[SILERO_CONTEXT_SAMPLES..].copy_from_slice(samples_512);
        }

        let prev_state = std::mem::replace(
            &mut self.state,
            tract_ndarray::Array3::<f32>::zeros((2, 1, 128)),
        );
        let outputs = self.plan.run(tvec!(
            input.into_tensor().into(),
            prev_state.into_tensor().into(),
            self.sr_tvalue.clone(),
        ))?;

        let prob_out = outputs
            .first()
            .ok_or_else(|| TractError::msg("Silero VAD ONNX returned empty outputs"))?;
        let state_out = outputs
            .get(1)
            .ok_or_else(|| TractError::msg("Silero VAD ONNX missing state output tensor"))?;
        let prob = prob_out
            .to_plain_array_view::<f32>()?
            .iter()
            .next()
            .copied()
            .ok_or_else(|| TractError::msg("Silero VAD ONNX probability tensor is empty"))?;
        self.state = state_out
            .to_plain_array_view::<f32>()?
            .into_dimensionality::<tract_ndarray::Ix3>()
            .map_err(|e| TractError::msg(format!("unexpected Silero state shape: {e}")))?
            .to_owned();

        self.context
            .copy_from_slice(&samples_512[SILERO_FRAME_SAMPLES - SILERO_CONTEXT_SAMPLES..]);

        Ok(if prob.is_finite() {
            prob.clamp(0.0, 1.0)
        } else {
            0.0
        })
    }
}

/// Process-wide canonical-path cache for [`CompiledSileroModel`] (ADV-09).
///
/// - Never caches errors (missing/corrupt model files always retry cleanly once installed).
/// - Loads via `tokio::task::spawn_blocking` so Tokio reactor threads never stall.
/// - Rebuilds transparently whenever `canonicalize(path)` changes (e.g. user changes `models_dir`).
#[derive(Default)]
pub struct SileroModelCache {
    cached: Mutex<Option<(PathBuf, Arc<CompiledSileroModel>)>>,
}

impl SileroModelCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the cached canonical path if a model is currently loaded.
    pub fn loaded_path(&self) -> Option<PathBuf> {
        let guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().map(|(p, _)| p.clone())
    }

    /// Drop any cached model so memory is released cleanly on idle exit or shutdown.
    pub fn clear(&self) {
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    /// Load or reuse [`CompiledSileroModel`] for `path` without blocking Tokio reactor threads.
    pub async fn get_or_load(&self, path: &Path) -> Result<Arc<CompiledSileroModel>, SileroError> {
        let canonical = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        {
            let guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
            if let Some((cached_path, model)) = guard.as_ref()
                && cached_path == &canonical
            {
                return Ok(Arc::clone(model));
            }
        }

        let load_path = canonical.clone();
        let compiled = tokio::task::spawn_blocking(move || CompiledSileroModel::load(&load_path))
            .await
            .map_err(|e| SileroError::Join(e.to_string()))??;

        let arc = Arc::new(compiled);
        {
            let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
            *guard = Some((canonical, Arc::clone(&arc)));
        }
        Ok(arc)
    }
}
