//! D2: Dedicated OS-thread Silero VAD v6.3 ONNX runtime & utterance segmentation state machine.
//!
//! Depends ONLY on `crate::audio` (`CleanAudioFrame`); self-owns [`VadEvent`] and [`SpeechEndReason`].

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::thread::{self, JoinHandle};

use thiserror::Error;

use super::audio::CleanAudioFrame;
pub use crate::silero::{CompiledSileroModel, SileroError, SileroVadRunner};

/// Required sample rate for `silero_vad_16k.onnx` (Hz).
pub const VAD_SAMPLE_RATE: u32 = crate::silero::SILERO_SAMPLE_RATE;
/// Silero VAD streaming chunk size (512 samples @ 16 kHz = 32.000 ms).
pub const VAD_FRAME_SAMPLES: usize = crate::silero::SILERO_FRAME_SAMPLES;
/// Exact duration of one 512-sample frame at 16 kHz (ms).
pub const VAD_FRAME_MS: u64 = 32;
/// Number of trailing frames handed from a `SoftCut` tail into the next segment's Pre-roll (64 ms).
const SOFT_CUT_HANDOVER_FRAMES: usize = 2;
/// Initial hard cap on continuous utterance duration before valley split (20 s).
pub const DEFAULT_MAX_UTTERANCE_MS: u64 = 20_000;
/// Lower bound for dynamic HTTP-413 window reduction (6 s).
pub const MIN_MAX_UTTERANCE_MS: u64 = 6_000;

/// Reason a speech segment ended in D2 VAD.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechEndReason {
    Hangover,
    SoftCut,
    HardCapValley,
    SessionStop,
}

/// Output event emitted by D2 VAD to the orchestration layer.
#[derive(Debug, Clone)]
pub enum VadEvent {
    SpeechStart {
        start_ms: u64,
    },
    AudioChunk {
        pcm_s16le: Vec<i16>,
        ts_ms: u64,
    },
    SpeechEnd {
        end_ms: u64,
        reason: SpeechEndReason,
        trim_tail_samples: usize,
        split_tail_samples: usize,
    },
}

/// Errors produced when loading or executing the Silero VAD ONNX model.
#[derive(Debug, Error)]
pub enum VadError {
    #[error(transparent)]
    Silero(#[from] SileroError),
    #[error("failed to spawn dedicated VAD OS thread: {0}")]
    ThreadSpawn(#[from] std::io::Error),
}

/// Configuration parameters for the D2 VAD state machine and residual-echo gate.
#[derive(Debug, Clone)]
pub struct VadConfig {
    /// Path to `silero_vad_16k.onnx`.
    pub model_path: PathBuf,
    /// Minimum short-term RMS frame energy (dBFS) noise floor required to trigger onset.
    /// Sustain/release paths trust Silero v6.3 scale-invariant probability without a hard energy veto.
    /// Default: `-68.0`.
    pub min_energy_dbfs: f32,
    /// Base Silero speech trigger probability threshold. Default: `0.50`.
    pub base_trigger_prob: f32,
    /// Elevated Silero trigger threshold when `far_active && !aec_converged`. Default: `0.75`.
    pub echo_guard_trigger_prob: f32,
    /// Silero probability threshold below which a frame counts as silence/pause. Default: `0.35`.
    pub release_prob: f32,
    /// Triggered 32 ms frames required within a `(onset_confirm_frames + 1)`-frame hysteresis window
    /// to confirm speech onset (`3` hits within up to `4` frames = `96–128 ms`).
    pub onset_confirm_frames: usize,
    /// Pre-onset rolling Pre-roll length in 32 ms frames (`10 = 320 ms`).
    pub pre_roll_frames: usize,
    /// Trailing silence frames required to end an utterance via Hangover (`20 = 640 ms`).
    pub hangover_frames: usize,
    /// Trailing silence margin kept after speech end (`6 = 192 ms`); excess is reported in
    /// `trim_tail_samples` and handed into the next segment's Pre-roll.
    pub keep_tail_frames: usize,
    /// Brief breath-pause silence frames required to trigger `SoftCut` past `hard_cap * 0.75` (`5 = 160 ms`).
    pub soft_cut_pause_frames: usize,
    /// Lookback window in 32 ms frames for `HardCapValley` minimum-energy split (`5 = 160 ms`, `0..=2048` samples).
    pub valley_window_frames: usize,
}

impl VadConfig {
    pub fn new(model_path: impl Into<PathBuf>) -> Self {
        Self {
            model_path: model_path.into(),
            min_energy_dbfs: -68.0,
            base_trigger_prob: 0.50,
            echo_guard_trigger_prob: 0.75,
            release_prob: 0.35,
            onset_confirm_frames: 3,  // 96 ms nominal (3 hits in up to 4-frame hysteresis window)
            pre_roll_frames: 10,      // 320 ms
            hangover_frames: 20,      // 640 ms (avoids splitting natural Chinese/Cantonese pauses)
            keep_tail_frames: 6,      // 192 ms tail margin -> typical Hangover trim = 14 * 512 = 7168 samples
            soft_cut_pause_frames: 5, // 160 ms
            valley_window_frames: 5,  // 160 ms (max 4 frames after earliest -> 0..=2048 samples)
        }
    }
}

/// Fixed-size 32 ms buffered frame held in Pre-roll / `MAYBE_SPEECH` queues (zero heap alloc while silent).
#[derive(Clone)]
struct BufferedFrame {
    frame_idx: u64,
    ts_ms: u64,
    rms: f32,
    pcm_s16le: [i16; VAD_FRAME_SAMPLES],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VadState {
    Silence,
    MaybeSpeech {
        triggered_frames: usize,
        consecutive_misses: usize,
    },
    Speech,
    MaybeSilence {
        silence_frames: usize,
        trailing_silence_frames: usize,
    },
}

#[inline]
fn f32_to_i16(sample: f32) -> i16 {
    if sample.is_finite() {
        (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16
    } else {
        0
    }
}

#[inline]
fn frame_rms_and_dbfs(samples: &[f32; VAD_FRAME_SAMPLES]) -> (f32, f32) {
    let mut sum_sq = 0.0f64;
    for &s in samples {
        let v = if s.is_finite() { s as f64 } else { 0.0 };
        sum_sq += v * v;
    }
    let rms = (sum_sq / VAD_FRAME_SAMPLES as f64).sqrt() as f32;
    let dbfs = if rms > 1e-10 {
        20.0 * rms.log10()
    } else {
        -200.0
    };
    (rms, dbfs)
}

/// Complete D2 VAD utterance segmentation state machine combining Silero v6.3 ONNX with
/// D1->D2 residual-echo joint gating, independent Pre-roll + `MAYBE_SPEECH` queues (>= 576 ms)
/// with 4-frame onset hysteresis, 640 ms Hangover with lossless tail-to-Pre-roll handover,
/// >15 s breath-pause `SoftCut` (handing last 2 frames to Pre-roll and falling back to `SILENCE`),
/// and 20 s `HardCapValley`.
pub struct VadEngine {
    config: VadConfig,
    runner: SileroVadRunner,
    max_utterance_ms: Arc<AtomicU64>,
    state: VadState,
    /// Monotonic 32 ms frame index since session start.
    next_frame_idx: u64,
    /// Last frame index actually kept at the end of a prior segment (Pre-roll requires `frame_idx > last_cut`).
    last_cut_frame_idx: Option<u64>,
    /// Start timestamp (ms) of the currently active utterance.
    current_start_ms: u64,
    /// Number of 32 ms frames emitted into the current active utterance.
    active_frames: usize,
    /// Independent 320 ms Pre-roll ring buffer (pre-onset frames only).
    pre_roll: VecDeque<BufferedFrame>,
    /// Independent `MAYBE_SPEECH` staging queue (combined with Pre-roll capacity >= 576 ms).
    maybe_speech: VecDeque<BufferedFrame>,
    /// Bounded tail buffer holding consecutive frames emitted during `MAYBE_SILENCE`,
    /// so `Hangover` and `SoftCut` can hand trimmed frames directly into the next `pre_roll`.
    maybe_silence_tail: VecDeque<BufferedFrame>,
    /// Recent 160 ms `(frame_idx, rms_energy)` lookback for `HardCapValley` split.
    valley_ring: VecDeque<(u64, f32)>,
    /// 160-sample (10 ms) -> 512-sample (32 ms) frame accumulator.
    accum_buf: [f32; VAD_FRAME_SAMPLES + 256],
    accum_len: usize,
    /// Track per-sample `far_active` and `aec_converged` flags across overlapping 10 ms sub-frames.
    accum_far_active: [bool; VAD_FRAME_SAMPLES + 256],
    accum_aec_converged: [bool; VAD_FRAME_SAMPLES + 256],
}

impl VadEngine {
    pub fn new(
        model: &CompiledSileroModel,
        config: VadConfig,
        max_utterance_ms: Arc<AtomicU64>,
    ) -> Self {
        // Ensure combined Pre-roll + MAYBE_SPEECH capacity >= 18 frames (576 ms).
        let pre_cap = config.pre_roll_frames.max(10);
        let maybe_cap = config.onset_confirm_frames.saturating_add(1).max(8);
        let silence_tail_cap = config
            .hangover_frames
            .max(config.soft_cut_pause_frames)
            .max(SOFT_CUT_HANDOVER_FRAMES);
        let valley_cap = config.valley_window_frames.max(5);

        Self {
            config,
            runner: SileroVadRunner::new(model),
            max_utterance_ms,
            state: VadState::Silence,
            next_frame_idx: 0,
            last_cut_frame_idx: None,
            current_start_ms: 0,
            active_frames: 0,
            pre_roll: VecDeque::with_capacity(pre_cap + 1),
            maybe_speech: VecDeque::with_capacity(maybe_cap + 1),
            maybe_silence_tail: VecDeque::with_capacity(silence_tail_cap + 1),
            valley_ring: VecDeque::with_capacity(valley_cap + 1),
            accum_buf: [0.0; VAD_FRAME_SAMPLES + 256],
            accum_len: 0,
            accum_far_active: [false; VAD_FRAME_SAMPLES + 256],
            accum_aec_converged: [true; VAD_FRAME_SAMPLES + 256],
        }
    }

    pub fn reset(&mut self) {
        self.runner.reset();
        self.state = VadState::Silence;
        self.next_frame_idx = 0;
        self.last_cut_frame_idx = None;
        self.current_start_ms = 0;
        self.active_frames = 0;
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.maybe_silence_tail.clear();
        self.valley_ring.clear();
        self.accum_len = 0;
    }

    /// Ingest a 10 ms (160-sample @ 16 kHz) [`CleanAudioFrame`] from D1, emitting zero or more [`VadEvent`]s.
    pub fn process_clean_frame(
        &mut self,
        frame: &CleanAudioFrame,
        out: &mut Vec<VadEvent>,
    ) -> Result<(), VadError> {
        let start = self.accum_len;
        let end = start + frame.pcm_16k_f32.len();
        self.accum_buf[start..end].copy_from_slice(&frame.pcm_16k_f32);
        self.accum_far_active[start..end].fill(frame.far_active);
        self.accum_aec_converged[start..end].fill(frame.aec_converged);
        self.accum_len = end;

        while self.accum_len >= VAD_FRAME_SAMPLES {
            let mut chunk = [0.0f32; VAD_FRAME_SAMPLES];
            chunk.copy_from_slice(&self.accum_buf[..VAD_FRAME_SAMPLES]);

            // Conservative aggregation across the 3-4 overlapping 10 ms sub-frames:
            // far_active if ANY overlapping sub-frame had far audio;
            // aec_converged only if ALL overlapping sub-frames were converged.
            let far_active = self.accum_far_active[..VAD_FRAME_SAMPLES]
                .iter()
                .any(|&v| v);
            let aec_converged = self.accum_aec_converged[..VAD_FRAME_SAMPLES]
                .iter()
                .all(|&v| v);

            let rem = self.accum_len - VAD_FRAME_SAMPLES;
            if rem > 0 {
                self.accum_buf.copy_within(VAD_FRAME_SAMPLES..self.accum_len, 0);
                self.accum_far_active
                    .copy_within(VAD_FRAME_SAMPLES..self.accum_len, 0);
                self.accum_aec_converged
                    .copy_within(VAD_FRAME_SAMPLES..self.accum_len, 0);
            }
            self.accum_len = rem;

            self.process_512_frame(&chunk, far_active, aec_converged, out)?;
        }

        Ok(())
    }

    /// Run one strict 32 ms (512-sample @ 16 kHz) frame through Silero ONNX + gating + state machine.
    pub fn process_512_frame(
        &mut self,
        samples: &[f32; VAD_FRAME_SAMPLES],
        far_active: bool,
        aec_converged: bool,
        out: &mut Vec<VadEvent>,
    ) -> Result<f32, VadError> {
        let prob = self.runner.infer_frame(samples)?;
        self.step_with_probability(samples, prob, far_active, aec_converged, out);
        Ok(prob)
    }

    /// Flush any active utterance (`SPEECH` or `MAYBE_SILENCE`) when the upstream `audio -> vad` channel closes.
    pub fn flush_session_stop(&mut self, out: &mut Vec<VadEvent>) {
        match self.state {
            VadState::Silence | VadState::MaybeSpeech { .. } => {
                // Unconfirmed onset or already silent: emit nothing.
                self.maybe_speech.clear();
                self.maybe_silence_tail.clear();
                self.pre_roll.clear();
                self.accum_len = 0;
                self.state = VadState::Silence;
            }
            VadState::Speech => {
                // Emit any leftover partial (< 512) samples while actively speaking so the tail word isn't clipped.
                let extra_ms = if self.accum_len > 0 {
                    let mut tail = Vec::with_capacity(self.accum_len);
                    for &s in &self.accum_buf[..self.accum_len] {
                        tail.push(f32_to_i16(s));
                    }
                    let ts_ms = self.next_frame_idx * VAD_FRAME_MS;
                    let ms = (self.accum_len as u64 * 1000) / VAD_SAMPLE_RATE as u64;
                    out.push(VadEvent::AudioChunk {
                        pcm_s16le: tail,
                        ts_ms,
                    });
                    self.accum_len = 0;
                    ms
                } else {
                    0
                };
                let end_ms = (self.next_frame_idx * VAD_FRAME_MS + extra_ms).max(self.current_start_ms);
                out.push(VadEvent::SpeechEnd {
                    end_ms,
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples: 0,
                    split_tail_samples: 0,
                });
                self.finish_segment(self.next_frame_idx.saturating_sub(1));
            }
            VadState::MaybeSilence {
                trailing_silence_frames,
                ..
            } => {
                let trim_frames = trailing_silence_frames
                    .saturating_sub(self.config.keep_tail_frames)
                    .min(self.maybe_silence_tail.len());
                let trim_tail_samples = trim_frames * VAD_FRAME_SAMPLES;
                let end_ms = self
                    .next_frame_idx
                    .saturating_sub(trim_frames as u64)
                    .saturating_mul(VAD_FRAME_MS)
                    .max(self.current_start_ms);
                self.accum_len = 0;
                out.push(VadEvent::SpeechEnd {
                    end_ms,
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples,
                    split_tail_samples: 0,
                });
                let kept_last_idx = self.next_frame_idx.saturating_sub(1 + trim_frames as u64);
                self.finish_segment(kept_last_idx);
            }
        }
    }

    /// Execute the deterministic D2 state machine for one 32 ms frame given its Silero probability.
    fn step_with_probability(
        &mut self,
        samples: &[f32; VAD_FRAME_SAMPLES],
        prob: f32,
        far_active: bool,
        aec_converged: bool,
        out: &mut Vec<VadEvent>,
    ) {
        let frame_idx = self.next_frame_idx;
        self.next_frame_idx += 1;
        let ts_ms = frame_idx * VAD_FRAME_MS;

        let (rms, energy_dbfs) = frame_rms_and_dbfs(samples);
        let mut pcm_s16le = [0i16; VAD_FRAME_SAMPLES];
        for (dst, &src) in pcm_s16le.iter_mut().zip(samples.iter()) {
            *dst = f32_to_i16(src);
        }

        // D1 -> D2 residual-echo joint gate:
        // - Onset requires energy >= min_energy_dbfs (-68 dBFS electronic noise floor).
        // - Sustain/release paths (Speech / MaybeSilence) trust Silero v6.3's scale-invariant
        //   probability without a hard energy veto, preventing mid-sentence weak-audio drop-outs.
        // - Raise Silero trigger threshold 0.50 -> 0.75 while far_active && !aec_converged.
        let echo_guard = far_active && !aec_converged;
        let trigger_thresh = if echo_guard {
            self.config.echo_guard_trigger_prob
        } else {
            self.config.base_trigger_prob
        };
        let energy_ok = energy_dbfs >= self.config.min_energy_dbfs;
        let is_trigger = energy_ok && prob >= trigger_thresh;
        let is_below_release = prob < self.config.release_prob;
        let is_resume_speech = if echo_guard {
            prob >= trigger_thresh
        } else {
            prob >= self.config.release_prob
        };

        let frame = BufferedFrame {
            frame_idx,
            ts_ms,
            rms,
            pcm_s16le,
        };

        match self.state {
            VadState::Silence => {
                if is_trigger {
                    self.maybe_speech.push_back(frame);
                    if 1 >= self.config.onset_confirm_frames {
                        self.confirm_speech_onset(out);
                    } else {
                        self.state = VadState::MaybeSpeech {
                            triggered_frames: 1,
                            consecutive_misses: 0,
                        };
                    }
                } else {
                    self.push_pre_roll(frame);
                }
            }

            VadState::MaybeSpeech {
                triggered_frames,
                consecutive_misses,
            } => {
                // 4-frame sliding-window onset hysteresis (`onset_confirm_frames + 1`):
                // tolerate at most 1 dip/unvoiced transition frame without resetting;
                // confirm immediately upon reaching `onset_confirm_frames` triggers;
                // abort to `Silence` only on 2 consecutive misses or a full window < confirm count.
                let max_window = self.config.onset_confirm_frames.saturating_add(1);
                self.maybe_speech.push_back(frame);
                if is_trigger {
                    let new_triggered = triggered_frames + 1;
                    if new_triggered >= self.config.onset_confirm_frames {
                        self.confirm_speech_onset(out);
                    } else if self.maybe_speech.len() >= max_window {
                        self.abort_maybe_speech();
                    } else {
                        self.state = VadState::MaybeSpeech {
                            triggered_frames: new_triggered,
                            consecutive_misses: 0,
                        };
                    }
                } else {
                    let new_misses = consecutive_misses + 1;
                    if new_misses >= 2 || self.maybe_speech.len() >= max_window {
                        self.abort_maybe_speech();
                    } else {
                        self.state = VadState::MaybeSpeech {
                            triggered_frames,
                            consecutive_misses: new_misses,
                        };
                    }
                }
            }

            VadState::Speech => {
                self.emit_active_frame(&frame, out);

                let hard_cap_ms = self.current_hard_cap_ms();
                let active_duration_ms = self.active_frames as u64 * VAD_FRAME_MS;

                if active_duration_ms >= hard_cap_ms {
                    self.emit_hard_cap_valley(frame.frame_idx, out);
                } else if is_below_release {
                    self.maybe_silence_tail.clear();
                    self.push_maybe_silence_tail(frame);
                    self.state = VadState::MaybeSilence {
                        silence_frames: 1,
                        trailing_silence_frames: 1,
                    };
                }
            }

            VadState::MaybeSilence {
                silence_frames,
                trailing_silence_frames,
            } => {
                self.emit_active_frame(&frame, out);

                let hard_cap_ms = self.current_hard_cap_ms();
                let soft_cut_start_ms = (hard_cap_ms * 3) / 4;
                let active_duration_ms = self.active_frames as u64 * VAD_FRAME_MS;

                if is_below_release {
                    let new_sil = silence_frames + 1;
                    let new_trailing_sil = trailing_silence_frames + 1;
                    let cur_idx = frame.frame_idx;
                    self.push_maybe_silence_tail(frame);

                    if new_sil >= self.config.hangover_frames {
                        // Hangover (default 20 frames = 640 ms): trim ONLY verified consecutive
                        // trailing silence beyond `keep_tail_frames` (never trimming intermediate
                        // echo_guard audio frames) and hand trimmed tail frames to next Pre-roll.
                        let trim_frames = new_trailing_sil.saturating_sub(self.config.keep_tail_frames);
                        self.finish_segment_with_tail_handover(
                            cur_idx,
                            SpeechEndReason::Hangover,
                            trim_frames,
                            out,
                        );
                    } else if active_duration_ms >= soft_cut_start_ms
                        && new_trailing_sil >= self.config.soft_cut_pause_frames
                    {
                        // > 15 s (or hard_cap * 0.75) breath-pause SoftCut:
                        // Trim the last 2 consecutive silent frames (64 ms = 1024 samples) and hand
                        // them into the next Pre-roll, falling back DIRECTLY to SILENCE.
                        let trim_frames = SOFT_CUT_HANDOVER_FRAMES.min(new_trailing_sil);
                        self.finish_segment_with_tail_handover(
                            cur_idx,
                            SpeechEndReason::SoftCut,
                            trim_frames,
                            out,
                        );
                    } else if active_duration_ms >= hard_cap_ms {
                        self.emit_hard_cap_valley(cur_idx, out);
                    } else {
                        self.state = VadState::MaybeSilence {
                            silence_frames: new_sil,
                            trailing_silence_frames: new_trailing_sil,
                        };
                    }
                } else if is_resume_speech {
                    self.maybe_silence_tail.clear();
                    self.state = VadState::Speech;
                    if active_duration_ms >= hard_cap_ms {
                        self.emit_hard_cap_valley(frame.frame_idx, out);
                    }
                } else {
                    // Intermediate probability during echo_guard (`release_prob <= prob < echo_guard_trigger_prob`):
                    // Keep `silence_frames` frozen (never increment and never prematurely trigger
                    // Hangover/SoftCut on weak near-end audio during un-converged echo_guard),
                    // reset `trailing_silence_frames = 0` so subsequent Hangover/SessionStop tail
                    // trimming can NEVER chop off these weak-audio frames, and enforce `hard_cap_ms`
                    // to guarantee bounded duration without deadlock.
                    let cur_idx = frame.frame_idx;
                    self.push_maybe_silence_tail(frame);
                    if active_duration_ms >= hard_cap_ms {
                        self.emit_hard_cap_valley(cur_idx, out);
                    } else {
                        self.state = VadState::MaybeSilence {
                            silence_frames,
                            trailing_silence_frames: 0,
                        };
                    }
                }
            }
        }
    }

    #[inline]
    fn abort_maybe_speech(&mut self) {
        // False onset (< confirmed triggers in hysteresis window): roll staged frames into Pre-roll cleanly.
        while let Some(staged) = self.maybe_speech.pop_front() {
            self.push_pre_roll(staged);
        }
        self.state = VadState::Silence;
    }

    #[inline]
    fn maybe_silence_tail_capacity(&self) -> usize {
        self.config
            .hangover_frames
            .max(self.config.soft_cut_pause_frames)
            .max(SOFT_CUT_HANDOVER_FRAMES)
    }

    #[inline]
    fn push_maybe_silence_tail(&mut self, frame: BufferedFrame) {
        let cap = self.maybe_silence_tail_capacity();
        if self.maybe_silence_tail.len() >= cap {
            self.maybe_silence_tail.pop_front();
        }
        self.maybe_silence_tail.push_back(frame);
    }

    #[inline]
    fn current_hard_cap_ms(&self) -> u64 {
        self.max_utterance_ms
            .load(Ordering::Relaxed)
            .max(MIN_MAX_UTTERANCE_MS)
    }

    #[inline]
    fn push_pre_roll(&mut self, frame: BufferedFrame) {
        if self.config.pre_roll_frames == 0 {
            return;
        }
        // Only retain frames strictly after the previous cut point (zero duplicate samples).
        if let Some(cut) = self.last_cut_frame_idx {
            if frame.frame_idx <= cut {
                return;
            }
        }
        if self.pre_roll.len() >= self.config.pre_roll_frames {
            self.pre_roll.pop_front();
        }
        self.pre_roll.push_back(frame);
    }

    fn confirm_speech_onset(&mut self, out: &mut Vec<VadEvent>) {
        // Filter Pre-roll strictly by frame_idx > last_cut_frame_idx.
        let cut = self.last_cut_frame_idx;
        while let Some(front) = self.pre_roll.front() {
            if cut.is_some_and(|c| front.frame_idx <= c) {
                self.pre_roll.pop_front();
            } else {
                break;
            }
        }

        let start_ms = self
            .pre_roll
            .front()
            .or_else(|| self.maybe_speech.front())
            .map_or(0, |f| f.ts_ms);

        self.current_start_ms = start_ms;
        self.active_frames = 0;
        self.maybe_silence_tail.clear();
        self.valley_ring.clear();

        out.push(VadEvent::SpeechStart { start_ms });

        while let Some(bf) = self.pre_roll.pop_front() {
            self.emit_active_frame(&bf, out);
        }
        while let Some(bf) = self.maybe_speech.pop_front() {
            self.emit_active_frame(&bf, out);
        }

        self.state = VadState::Speech;
    }

    #[inline]
    fn emit_active_frame(&mut self, frame: &BufferedFrame, out: &mut Vec<VadEvent>) {
        out.push(VadEvent::AudioChunk {
            pcm_s16le: frame.pcm_s16le.to_vec(),
            ts_ms: frame.ts_ms,
        });
        self.active_frames += 1;
        if self.valley_ring.len() >= self.config.valley_window_frames {
            self.valley_ring.pop_front();
        }
        self.valley_ring.push_back((frame.frame_idx, frame.rms));
    }

    #[inline]
    fn reset_active_segment(&mut self, cut_frame_idx: u64) {
        self.last_cut_frame_idx = Some(cut_frame_idx);
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.valley_ring.clear();
        self.active_frames = 0;
        self.state = VadState::Silence;
    }

    fn finish_segment(&mut self, cut_frame_idx: u64) {
        self.maybe_silence_tail.clear();
        self.reset_active_segment(cut_frame_idx);
    }

    /// Emit `SpeechEnd` with tail trim, anchor `last_cut_frame_idx` to the actual last kept frame
    /// (`cur_frame_idx - actual_trim`), reset active state, and hand the exact trimmed tail frames
    /// chronologically into the next segment's `pre_roll` ring buffer (zero overlap, zero black hole).
    fn finish_segment_with_tail_handover(
        &mut self,
        cur_frame_idx: u64,
        reason: SpeechEndReason,
        trim_frames: usize,
        out: &mut Vec<VadEvent>,
    ) {
        let actual_trim = trim_frames.min(self.maybe_silence_tail.len());
        let trim_tail_samples = actual_trim * VAD_FRAME_SAMPLES;
        let kept_last_idx = cur_frame_idx.saturating_sub(actual_trim as u64);
        let end_ms = (cur_frame_idx + 1)
            .saturating_sub(actual_trim as u64)
            .saturating_mul(VAD_FRAME_MS)
            .max(self.current_start_ms);

        out.push(VadEvent::SpeechEnd {
            end_ms,
            reason,
            trim_tail_samples,
            split_tail_samples: 0,
        });

        // Keep only the exact last `actual_trim` frames in `maybe_silence_tail` (zero heap alloc).
        let keep_front = self.maybe_silence_tail.len().saturating_sub(actual_trim);
        self.maybe_silence_tail.drain(..keep_front);

        self.reset_active_segment(kept_last_idx);

        // Push trimmed frames in exact chronological order into the next segment's Pre-roll.
        while let Some(bf) = self.maybe_silence_tail.pop_front() {
            debug_assert!(bf.frame_idx > kept_last_idx);
            self.push_pre_roll(bf);
        }
    }

    /// 20 s (or dynamic hard-cap) continuous speech split at the lowest-energy 32 ms valley frame
    /// within the last 160 ms window, handing over exact `split_tail_samples` (`0..=2048`) to D3
    /// and immediately starting the next segment WITHOUT Pre-roll.
    fn emit_hard_cap_valley(&mut self, cur_frame_idx: u64, out: &mut Vec<VadEvent>) {
        let mut valley_idx = cur_frame_idx;
        let mut min_rms = f32::INFINITY;
        for &(idx, rms) in &self.valley_ring {
            if rms < min_rms {
                min_rms = rms;
                valley_idx = idx;
            }
        }

        let frames_after = cur_frame_idx.saturating_sub(valley_idx) as usize;
        let split_tail_samples = frames_after * VAD_FRAME_SAMPLES;
        let valley_ms = (valley_idx + 1) * VAD_FRAME_MS;

        out.push(VadEvent::SpeechEnd {
            end_ms: valley_ms,
            reason: SpeechEndReason::HardCapValley,
            trim_tail_samples: 0,
            split_tail_samples,
        });
        // Immediately begin next utterance at valley boundary without re-sending Pre-roll.
        out.push(VadEvent::SpeechStart {
            start_ms: valley_ms,
        });

        self.last_cut_frame_idx = Some(cur_frame_idx);
        self.current_start_ms = valley_ms;
        self.pre_roll.clear();
        self.maybe_speech.clear();
        self.maybe_silence_tail.clear();

        // Keep only frames strictly after valley_idx as the head of the new segment.
        while let Some(&(idx, _)) = self.valley_ring.front() {
            if idx <= valley_idx {
                self.valley_ring.pop_front();
            } else {
                break;
            }
        }
        self.active_frames = frames_after;
        self.state = VadState::Speech;
    }
}

/// Dedicated OS thread handle running D2 [`VadEngine`].
///
/// Consumes [`CleanAudioFrame`] from D1's bounded `std::sync::mpsc::Receiver`, emits [`VadEvent`]
/// into the orchestration `tokio::sync::mpsc::Sender`, and on upstream channel close drains all
/// remaining frames, emits `SpeechEnd { reason: SessionStop }` if speaking, and exits cleanly.
pub struct VadThreadHandle {
    join: JoinHandle<Result<(), VadError>>,
}

impl VadThreadHandle {
    /// Load `config.model_path` and spawn the dedicated `"st-mic-vad"` OS thread.
    pub fn spawn(
        config: VadConfig,
        frame_rx: std_mpsc::Receiver<CleanAudioFrame>,
        event_tx: tokio::sync::mpsc::Sender<VadEvent>,
        max_utterance_ms: Arc<AtomicU64>,
    ) -> Result<Self, VadError> {
        let model = CompiledSileroModel::load(&config.model_path)?;
        Self::spawn_with_model(model, config, frame_rx, event_tx, max_utterance_ms)
            .map_err(VadError::ThreadSpawn)
    }

    /// Spawn the dedicated `"st-mic-vad"` OS thread using a pre-loaded [`CompiledSileroModel`].
    pub fn spawn_with_model(
        model: CompiledSileroModel,
        config: VadConfig,
        frame_rx: std_mpsc::Receiver<CleanAudioFrame>,
        event_tx: tokio::sync::mpsc::Sender<VadEvent>,
        max_utterance_ms: Arc<AtomicU64>,
    ) -> std::io::Result<Self> {
        let join = thread::Builder::new()
            .name("st-mic-vad".to_string())
            .spawn(move || {
                let mut engine = VadEngine::new(&model, config, max_utterance_ms);
                let mut scratch_events = Vec::with_capacity(24);

                while let Ok(frame) = frame_rx.recv() {
                    scratch_events.clear();
                    engine.process_clean_frame(&frame, &mut scratch_events)?;
                    for ev in scratch_events.drain(..) {
                        if event_tx.blocking_send(ev).is_err() {
                            return Ok(());
                        }
                    }
                }

                // Upstream `audio -> vad` closed: flush active utterance with SessionStop.
                scratch_events.clear();
                engine.flush_session_stop(&mut scratch_events);
                for ev in scratch_events.drain(..) {
                    let _ = event_tx.blocking_send(ev);
                }
                drop(event_tx);
                Ok(())
            })?;

        Ok(Self { join })
    }

    /// Wait for the VAD OS thread to drain and exit cleanly after `audio -> vad` closes.
    pub fn join(self) -> Result<(), VadError> {
        self.join.join().expect("st-mic-vad thread panicked")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;
    use std::sync::OnceLock;

    fn model_path() -> PathBuf {
        if let Some(p) = crate::credentials::ModelAssetPaths::resolve(None, None).silero_vad {
            return p;
        }
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .expect("code-root parent")
            .join("v1")
            .join("helper")
            .join("assets")
            .join("silero_vad_16k.onnx")
    }

    fn shared_model() -> &'static CompiledSileroModel {
        static MODEL: OnceLock<CompiledSileroModel> = OnceLock::new();
        MODEL.get_or_init(|| {
            let path = model_path();
            assert!(
                path.exists(),
                "missing Silero VAD ONNX model at {}",
                path.display()
            );
            CompiledSileroModel::load(&path).expect("failed to load real silero_vad_16k.onnx")
        })
    }

    /// Stateful Klatt-style source-filter synthetic speech generator (glottal pulse train with
    /// pitch intonation + 2-formant biquad vocal-tract resonators + consonant bursts) that real
    /// `silero_vad_16k.onnx` reliably classifies as continuous human speech (`p > 0.85`) even
    /// over 20+ second monologues without decaying like stationary tones.
    struct SyntheticSpeechGen {
        phase: f32,
        y1_a: f32,
        y2_a: f32,
        y1_b: f32,
        y2_b: f32,
        rng: u64,
        sample_idx: usize,
        syll_rem_samples: usize,
        syll_total_samples: usize,
        cur_f0: f32,
        cur_f0_slope: f32,
        cur_f1: f32,
        cur_f2: f32,
        cur_is_stop_gap: bool,
        syll_count: usize,
    }

    impl SyntheticSpeechGen {
        fn new(seed: u64) -> Self {
            let mut s = Self {
                phase: 0.0,
                y1_a: 0.0,
                y2_a: 0.0,
                y1_b: 0.0,
                y2_b: 0.0,
                rng: seed | 1,
                sample_idx: 0,
                syll_rem_samples: 0,
                syll_total_samples: 1,
                cur_f0: 210.0,
                cur_f0_slope: -0.18,
                cur_f1: 540.0,
                cur_f2: 1480.0,
                cur_is_stop_gap: false,
                syll_count: 0,
            };
            s.pick_next_syllable(false);
            s
        }

        fn next_u32(&mut self) -> u32 {
            let mut x = self.rng;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.rng = x;
            (x >> 32) as u32
        }

        fn next_unit(&mut self) -> f32 {
            (self.next_u32() as f32) / (u32::MAX as f32)
        }

        fn next_noise(&mut self) -> f32 {
            self.next_unit() * 2.0 - 1.0
        }

        fn pick_next_syllable(&mut self, allow_gap: bool) {
            self.syll_count += 1;
            // Insert a realistic 64 ms (2-frame) inter-word stop-consonant closure every ~3 syllables
            // (strictly < 160 ms SoftCut / 640 ms Hangover, keeping Silero's LSTM locked onto real
            // non-stationary human speech cadence for arbitrarily long monologues!).
            if allow_gap && self.syll_count % 3 == 0 && !self.cur_is_stop_gap {
                self.cur_is_stop_gap = true;
                self.syll_total_samples = 1024; // 64 ms (2 frames)
                self.syll_rem_samples = self.syll_total_samples;
                return;
            }
            self.cur_is_stop_gap = false;
            let dur = 2400 + (self.next_u32() as usize % 2400); // 150..300 ms randomized syllable length
            self.syll_total_samples = dur;
            self.syll_rem_samples = dur;
            self.cur_f0 = 155.0 + 115.0 * self.next_unit(); // 155..270 Hz varied prosody
            self.cur_f0_slope = -0.25 + 0.45 * self.next_unit(); // rising & falling tones
            self.cur_f1 = 380.0 + 420.0 * self.next_unit(); // 380..800 Hz F1
            self.cur_f2 = 1050.0 + 1150.0 * self.next_unit(); // 1050..2200 Hz F2
        }

        fn next_frame(&mut self, amplitude: f32) -> [f32; VAD_FRAME_SAMPLES] {
            let fs = VAD_SAMPLE_RATE as f32;
            let mut out = [0.0f32; VAD_FRAME_SAMPLES];

            for slot in out.iter_mut() {
                if self.syll_rem_samples == 0 {
                    self.pick_next_syllable(true);
                }
                let pos_in_syll =
                    1.0 - (self.syll_rem_samples as f32 / self.syll_total_samples as f32);
                self.syll_rem_samples -= 1;
                let n = self.sample_idx;
                self.sample_idx += 1;
                let t = n as f32 / fs;

                if self.cur_is_stop_gap {
                    // Brief unvoiced stop closure / subtle fricative puff
                    let puff = if pos_in_syll > 0.7 {
                        0.06 * self.next_noise()
                    } else {
                        0.002 * self.next_noise()
                    };
                    *slot = (amplitude * puff).clamp(-0.98, 0.98);
                    continue;
                }

                let f0 = (self.cur_f0
                    * (1.0 + self.cur_f0_slope * pos_in_syll + 0.04 * (2.0 * PI * 5.0 * t).sin()))
                .clamp(110.0, 320.0);
                self.phase += f0 / fs;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }

                // Rosenberg glottal pulse
                let p = self.phase;
                let glottal = if p < 0.40 {
                    0.5 * (1.0 - (PI * p / 0.40).cos())
                } else if p < 0.56 {
                    (PI * (p - 0.40) / 0.32).cos()
                } else {
                    0.0
                } - 0.22;

                let asp = if pos_in_syll < 0.10 {
                    0.22 * self.next_noise()
                } else {
                    0.03 * self.next_noise()
                };
                let exc = glottal + asp;

                let r1 = (-PI * 100.0 / fs).exp();
                let a1 = 2.0 * r1 * (2.0 * PI * self.cur_f1 / fs).cos();
                let b1 = r1 * r1;
                let y_a = (1.0 - r1) * exc + a1 * self.y1_a - b1 * self.y2_a;
                self.y2_a = self.y1_a;
                self.y1_a = y_a;

                let r2 = (-PI * 140.0 / fs).exp();
                let a2 = 2.0 * r2 * (2.0 * PI * self.cur_f2 / fs).cos();
                let b2 = r2 * r2;
                let y_b = (1.0 - r2) * exc + a2 * self.y1_b - b2 * self.y2_b;
                self.y2_b = self.y1_b;
                self.y1_b = y_b;

                let audio = 0.45 * glottal + 2.2 * y_a + 1.4 * y_b;
                let env = if pos_in_syll < 0.06 {
                    0.4 + 10.0 * pos_in_syll
                } else if pos_in_syll > 0.88 {
                    0.35 + 5.4 * (1.0 - pos_in_syll)
                } else {
                    1.0
                };
                *slot = (amplitude * env * audio).clamp(-0.98, 0.98);
            }

            out
        }
    }

    /// Synthesize ~22 s of real 16 kHz continuous speech once per test binary using macOS built-in
    /// `/usr/bin/say` (fast cadence, temp file immediately removed) so long-duration SoftCut (15 s)
    /// and HardCapValley (20 s) tests run end-to-end against real `silero_vad_16k.onnx` without
    /// synthetic-tone LSTM decay.
    fn real_speech_22s_frames() -> &'static Vec<[f32; VAD_FRAME_SAMPLES]> {
        static SPEECH: OnceLock<Vec<[f32; VAD_FRAME_SAMPLES]>> = OnceLock::new();
        SPEECH.get_or_init(|| {
            let tmp = std::env::temp_dir().join(format!(
                "em_vad_test_speech_{}.wav",
                std::process::id()
            ));
            let text = "one two three four five six seven eight nine ten eleven twelve thirteen \
                        fourteen fifteen sixteen seventeen eighteen nineteen twenty twenty one \
                        twenty two twenty three twenty four twenty five twenty six twenty seven \
                        twenty eight twenty nine thirty thirty one thirty two thirty three thirty \
                        four thirty five thirty six thirty seven thirty eight thirty nine forty \
                        forty one forty two forty three forty four forty five forty six forty seven \
                        forty eight forty nine fifty fifty one fifty two fifty three fifty four \
                        fifty five fifty six fifty seven fifty eight fifty nine sixty";
            let status = std::process::Command::new("/usr/bin/say")
                .args([
                    "-r",
                    "250",
                    "-o",
                    tmp.to_str().unwrap(),
                    "--data-format=LEI16@16000",
                    text,
                ])
                .status()
                .expect("failed to invoke macOS /usr/bin/say for real-speech test fixture");
            assert!(status.success(), "/usr/bin/say exited with {status}");
            let bytes = std::fs::read(&tmp).expect("failed to read generated WAV");
            let _ = std::fs::remove_file(&tmp);

            let data_pos = bytes
                .windows(4)
                .position(|w| w == b"data")
                .expect("missing WAV data chunk");
            let pcm_bytes = &bytes[data_pos + 8..];
            let mut frames = Vec::new();
            for chunk in pcm_bytes.chunks_exact(VAD_FRAME_SAMPLES * 2) {
                let mut f = [0.0f32; VAD_FRAME_SAMPLES];
                for (i, pair) in chunk.chunks_exact(2).enumerate() {
                    f[i] = i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0;
                }
                // Trim leading/trailing silence and skip quiet inter-word frames so continuous
                // monologue tests have no accidental >= 160 ms pauses before the intended test cut.
                let (_rms, dbfs) = frame_rms_and_dbfs(&f);
                if dbfs > -38.0 {
                    frames.push(f);
                }
            }
            assert!(
                frames.len() >= 200,
                "expected substantial voiced frames from /usr/bin/say, got {}",
                frames.len()
            );
            // Tile cleanly if shorter than 900 frames (~28.8 s) so 20 s + dynamic 6 s tests have plenty.
            let base_len = frames.len();
            while frames.len() < 900 {
                let idx = frames.len() % base_len;
                frames.push(frames[idx]);
            }
            frames
        })
    }

    fn voiced_frame(frame_idx: usize, amplitude: f32) -> [f32; VAD_FRAME_SAMPLES] {
        let mut synth = SyntheticSpeechGen::new(0x1111_2222 ^ (frame_idx as u64));
        synth.sample_idx = frame_idx * VAD_FRAME_SAMPLES;
        synth.next_frame(amplitude)
    }

    fn silence_frame() -> [f32; VAD_FRAME_SAMPLES] {
        [0.0f32; VAD_FRAME_SAMPLES]
    }

    /// Feed a 512-sample frame as 10 ms `CleanAudioFrame`s? Helper for direct 512-sample tests.
    fn make_engine(max_utt_ms: u64) -> (VadEngine, Arc<AtomicU64>) {
        let cap = Arc::new(AtomicU64::new(max_utt_ms));
        let cfg = VadConfig::new(model_path());
        let engine = VadEngine::new(shared_model(), cfg, Arc::clone(&cap));
        (engine, cap)
    }

    #[test]
    fn silero_vad_onnx_real_inference_smoke() {
        let mut runner = SileroVadRunner::new(shared_model());

        let p_sil = runner
            .infer_frame(&silence_frame())
            .expect("silence inference failed");
        assert!(
            (0.0..=1.0).contains(&p_sil) && p_sil.is_finite(),
            "invalid silence probability: {p_sil}"
        );
        assert!(p_sil < 0.2, "expected silence probability < 0.2, got {p_sil}");

        let mut wave = [0.0f32; VAD_FRAME_SAMPLES];
        for (i, s) in wave.iter_mut().enumerate() {
            let t = i as f32 / 16_000.0;
            *s = 0.25 * (2.0 * PI * 220.0 * t).sin() + 0.15 * (2.0 * PI * 440.0 * t).sin();
        }
        let p_voiced = runner.infer_frame(&wave).expect("voiced inference failed");
        assert!(
            (0.0..=1.0).contains(&p_voiced) && p_voiced.is_finite(),
            "invalid voiced probability: {p_voiced}"
        );
        assert!(
            p_voiced > 0.5,
            "expected voiced onset probability > 0.5, got {p_voiced}"
        );
        eprintln!("silero_vad_16k.onnx verified: p_sil={p_sil:.6}, p_voiced={p_voiced:.6}");
    }

    /// Test 1: Pure silence (and sub-threshold -75 dBFS noise floor) never triggers VAD.
    #[test]
    fn pure_silence_never_triggers_real_onnx() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        // 100 frames = 3.2 seconds of pure silence + ultra-quiet -75 dBFS electronic noise floor
        for i in 0..100 {
            let mut f = silence_frame();
            if i >= 50 {
                // Strictly below -68.0 dBFS min_energy_dbfs onset floor!
                f = scale_frame_to_dbfs(&voiced_frame(i, 0.2), -75.0);
                let (_rms, dbfs) = frame_rms_and_dbfs(&f);
                assert!(dbfs < -68.0, "expected noise floor < -68 dBFS, got {dbfs}");
            }
            engine
                .process_512_frame(&f, false, true, &mut events)
                .expect("inference failed");
        }
        engine.flush_session_stop(&mut events);

        assert!(
            events.is_empty(),
            "expected zero VAD events for pure silence and -75 dBFS floor, got {} events",
            events.len()
        );
    }

    /// Test 2: Short 128 ms reply ("好" / "OK") is preserved with full 320 ms Pre-roll,
    /// zero duplicate frames, and exact Hangover `trim_tail_samples == 7168` (`(20 - 6) * 512`).
    #[test]
    fn short_128ms_reply_preserved_with_preroll_and_hangover_trim() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        // 15 frames (480 ms) silence -> fills 10-frame (320 ms) Pre-roll (frames 5..15)
        for _ in 0..15 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        assert!(events.is_empty(), "should still be silent before speech");

        // 4 frames (128 ms) voiced short response (frames 15, 16, 17, 18)
        let mut synth = SyntheticSpeechGen::new(0x1111_2222);
        for i in 15..19 {
            let p = engine
                .process_512_frame(&synth.next_frame(0.55), false, true, &mut events)
                .unwrap();
            eprintln!("short reply frame {i}: silero p={p:.4}");
        }

        // 28 frames (896 ms) trailing silence -> Hangover triggers after 20 frames (640 ms)
        for _ in 19..47 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }

        let starts: Vec<u64> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SpeechStart { start_ms } => Some(*start_ms),
                _ => None,
            })
            .collect();
        let ends: Vec<(u64, SpeechEndReason, usize, usize)> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SpeechEnd {
                    end_ms,
                    reason,
                    trim_tail_samples,
                    split_tail_samples,
                } => Some((*end_ms, *reason, *trim_tail_samples, *split_tail_samples)),
                _ => None,
            })
            .collect();
        let chunk_ts: Vec<u64> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::AudioChunk { ts_ms, pcm_s16le } => {
                    assert_eq!(pcm_s16le.len(), VAD_FRAME_SAMPLES);
                    Some(*ts_ms)
                }
                _ => None,
            })
            .collect();

        assert_eq!(starts.len(), 1, "expected 1 SpeechStart for 128 ms reply");
        assert_eq!(ends.len(), 1, "expected 1 SpeechEnd for 128 ms reply");
        // Pre-roll starts 10 frames (320 ms) before onset frame 15 -> frame 5 = 160 ms!
        assert_eq!(starts[0], 5 * VAD_FRAME_MS, "expected 320 ms Pre-roll before onset");
        assert_eq!(ends[0].1, SpeechEndReason::Hangover);
        assert_eq!(
            ends[0].2,
            14 * VAD_FRAME_SAMPLES, // 7168 samples (640 ms hangover - 192 ms kept tail = 448 ms)
            "expected Hangover trim_tail_samples == 7168"
        );
        assert_eq!(ends[0].3, 0, "Hangover split_tail_samples must be 0");

        // Verify strictly monotonic 32 ms chunk timestamps (zero drops, zero duplicates).
        assert!(!chunk_ts.is_empty());
        assert_eq!(chunk_ts[0], starts[0]);
        for w in chunk_ts.windows(2) {
            assert_eq!(
                w[1],
                w[0] + VAD_FRAME_MS,
                "non-contiguous or duplicate AudioChunk timestamps: {w:?}"
            );
        }
    }

    /// Test 3: >15 s breath-pause `SoftCut` emits `SpeechEnd { reason: SoftCut }` with 2-frame
    /// (1024-sample) tail handover and falls back directly to `SILENCE` WITHOUT emitting a ghost
    /// `SpeechStart`; subsequent resumed speech strictly respects `frame_idx > last_cut_frame_idx`
    /// (zero duplicate samples).
    #[test]
    fn soft_cut_after_15s_falls_back_to_silence_without_ghost_utterance() {
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        // 5 frames silence Pre-roll (160 ms)
        for _ in 0..5 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        // 470 frames (~15.04 s) continuous real speech -> total active >= 475 frames (15,200 ms > 15 s)
        let speech = real_speech_22s_frames();
        for f in 0..470 {
            engine
                .process_512_frame(&speech[f], false, true, &mut events)
                .unwrap();
        }

        // Now speaker finishes talking (25 frames = 800 ms of silence).
        // After 5 silent frames (160 ms), SoftCut MUST fire and stay in SILENCE (no ghost SpeechStart!).
        for _ in 475..500 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }

        let starts_before_resume: Vec<u64> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SpeechStart { start_ms } => Some(*start_ms),
                _ => None,
            })
            .collect();
        let ends_before_resume: Vec<(u64, SpeechEndReason, usize, usize)> = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SpeechEnd {
                    end_ms,
                    reason,
                    trim_tail_samples,
                    split_tail_samples,
                } => Some((*end_ms, *reason, *trim_tail_samples, *split_tail_samples)),
                _ => None,
            })
            .collect();

        assert_eq!(
            starts_before_resume.len(),
            1,
            "SoftCut MUST NOT emit a ghost SpeechStart when speaker stops talking!"
        );
        assert_eq!(ends_before_resume.len(), 1);
        assert_eq!(ends_before_resume[0].1, SpeechEndReason::SoftCut);
        assert_eq!(
            ends_before_resume[0].2,
            SOFT_CUT_HANDOVER_FRAMES * VAD_FRAME_SAMPLES,
            "SoftCut trim_tail_samples must hand over last 2 frames (1024 samples)"
        );
        assert_eq!(ends_before_resume[0].3, 0, "SoftCut split_tail_samples must be 0");
        let soft_cut_end_ms = ends_before_resume[0].0;

        // Now verify that if the speaker later resumes speaking, Pre-roll contains ONLY frames
        // strictly after `last_cut_frame_idx` (no overlap/duplication with the SoftCut segment!).
        let prev_chunk_count = events
            .iter()
            .filter(|e| matches!(e, VadEvent::AudioChunk { .. }))
            .count();
        let last_kept_ts_seg1 = soft_cut_end_ms - VAD_FRAME_MS;

        for f in 0..8 {
            engine
                .process_512_frame(&speech[500 + f], false, true, &mut events)
                .unwrap();
        }

        let seg2_start = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::SpeechStart { start_ms } => Some(*start_ms),
                _ => None,
            })
            .nth(1)
            .expect("expected second SpeechStart when speaker actually resumes");
        assert!(
            seg2_start >= soft_cut_end_ms,
            "resumed segment Pre-roll overlapped prior SoftCut segment: seg2_start={seg2_start} < soft_cut_end_ms={soft_cut_end_ms}"
        );

        let first_ts_seg2 = events
            .iter()
            .filter_map(|e| match e {
                VadEvent::AudioChunk { ts_ms, .. } => Some(*ts_ms),
                _ => None,
            })
            .nth(prev_chunk_count)
            .unwrap();
        assert!(
            first_ts_seg2 > last_kept_ts_seg1,
            "duplicate frame emitted across SoftCut boundary: first_ts_seg2={first_ts_seg2} <= last_kept_ts_seg1={last_kept_ts_seg1}"
        );
    }

    /// Test 4: 20 s continuous monologue hits `HardCapValley`, locates the exact lowest-energy
    /// 32 ms valley frame in the last 160 ms window, emits exact `split_tail_samples` (0..=2048),
    /// immediately starts the next segment without Pre-roll, AND honors dynamic `Arc<AtomicU64>` cap reduction.
    #[test]
    fn hard_cap_20s_valley_split_exact_samples_and_dynamic_cap() {
        let (mut engine, max_cap_ms) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        // Continuous nonstop real speech for 630 frames (20.16 s > 20 s).
        // Attenuate frame 622 (2 frames before the exact 20 s boundary frame 624) to create a
        // deliberate minimum-energy valley while remaining voiced -> exact 2 * 512 = 1024 split_tail_samples!
        let speech = real_speech_22s_frames();
        for i in 0..630 {
            let mut fr = speech[i];
            if i == 622 {
                // Keep energy clearly lowest in [620..=624] while remaining voiced.
                for s in fr.iter_mut() {
                    *s *= 0.08;
                }
            } else if (620..=624).contains(&i) {
                // Boost neighbors slightly so frame 622 is unambiguously the energy minimum in the 160 ms window.
                for s in fr.iter_mut() {
                    *s = (*s * 1.4).clamp(-0.98, 0.98);
                }
            }
            engine
                .process_512_frame(&fr, false, true, &mut events)
                .unwrap();
        }

        let valley_pos = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    VadEvent::SpeechEnd {
                        reason: SpeechEndReason::HardCapValley,
                        ..
                    }
                )
            })
            .expect("expected HardCapValley SpeechEnd at 20 s");

        let (end_ms, trim_tail, split_tail) = match events[valley_pos] {
            VadEvent::SpeechEnd {
                end_ms,
                reason: SpeechEndReason::HardCapValley,
                trim_tail_samples,
                split_tail_samples,
            } => (end_ms, trim_tail_samples, split_tail_samples),
            _ => unreachable!(),
        };
        assert_eq!(trim_tail, 0);
        assert!(
            split_tail <= 2048 && split_tail % VAD_FRAME_SAMPLES == 0,
            "split_tail_samples out of 0..=2048 or misaligned: {split_tail}"
        );
        // Frame 622 had the lowest amplitude (0.06 vs 0.45) inside window [620..=624] ->
        // frames 623 and 624 come after it -> exact 2 * 512 = 1024 samples!
        assert_eq!(
            split_tail,
            2 * VAD_FRAME_SAMPLES,
            "expected valley at frame 622 leaving exactly 1024 split_tail_samples, got {split_tail}"
        );
        assert_eq!(end_ms, 623 * VAD_FRAME_MS);

        // Immediately followed by SpeechStart { start_ms: valley_ms } with NO Pre-roll!
        match events[valley_pos + 1] {
            VadEvent::SpeechStart { start_ms } => assert_eq!(start_ms, end_ms),
            ref other => panic!("expected immediate SpeechStart after HardCapValley, got {other:?}"),
        }
        // Next AudioChunk after SpeechStart MUST be frame 625 (no re-emitted Pre-roll frames!).
        match events[valley_pos + 2] {
            VadEvent::AudioChunk { ts_ms, .. } => assert_eq!(ts_ms, 625 * VAD_FRAME_MS),
            ref other => panic!("expected frame 625 AudioChunk right after SpeechStart, got {other:?}"),
        }

        // Verify dynamic cap reduction (simulating D3 HTTP 413 halving down to 6_000 ms floor!).
        max_cap_ms.store(4_000, Ordering::Relaxed); // must clamp at MIN_MAX_UTTERANCE_MS = 6_000 ms
        let mut events_dyn = Vec::new();
        for i in 630..830 {
            engine
                .process_512_frame(&speech[i], false, true, &mut events_dyn)
                .unwrap();
        }
        let dyn_valley = events_dyn.iter().find(|e| {
            matches!(
                e,
                VadEvent::SpeechEnd {
                    reason: SpeechEndReason::HardCapValley,
                    ..
                }
            )
        });
        assert!(
            dyn_valley.is_some(),
            "expected dynamic 6_000 ms floor HardCapValley trigger within ~6 s"
        );
    }

    /// Test 5: D1 -> D2 residual-echo joint gate elevates trigger probability `0.50 -> 0.75`
    /// when `far_active && !aec_converged`, blocking moderate-confidence residual echo while
    /// still triggering when `far_active == false` or `aec_converged == true`.
    #[test]
    fn residual_echo_gating_elevates_threshold_from_050_to_075() {
        // First find a real audio frame whose real Silero ONNX probability sits strictly in (0.52, 0.73)
        // with RMS energy well above -50 dBFS, so we test real ONNX + real gating end-to-end!
        let mut probe_runner = SileroVadRunner::new(shared_model());
        // Deterministic pseudo-noise blended with faint harmonic formant to resemble weak residual echo.
        let mut seed = 0x9876_5432_10FE_DCBAu64;
        let mut next_noise = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        };

        let mut mid_prob_frames = Vec::new();
        // Search across a few noise/tone blend ratios to construct a real 6-frame sequence
        // where Silero produces 0.50 <= p < 0.75 on >= 4 consecutive frames.
        let mut chosen_blend = None;
        for step in 0..40 {
            let tone_amp = 0.015 + step as f32 * 0.004;
            let noise_amp = 0.06;
            probe_runner.reset();
            let mut seq = Vec::new();
            let mut probs = Vec::new();
            for f in 0..8 {
                let mut buf = [0.0f32; VAD_FRAME_SAMPLES];
                for (i, slot) in buf.iter_mut().enumerate() {
                    let t = (f * VAD_FRAME_SAMPLES + i) as f32 / 16_000.0;
                    let tone = tone_amp * (2.0 * PI * 220.0 * t).sin()
                        + 0.5 * tone_amp * (2.0 * PI * 440.0 * t).sin();
                    *slot = (tone + noise_amp * next_noise()).clamp(-0.95, 0.95);
                }
                let p = probe_runner.infer_frame(&buf).unwrap();
                seq.push(buf);
                probs.push(p);
            }
            // Check if at least 4 consecutive frames land strictly in [0.51, 0.74]
            let mut run = 0usize;
            let mut max_run = 0usize;
            for &p in &probs {
                if (0.51..0.74).contains(&p) {
                    run += 1;
                    max_run = max_run.max(run);
                } else {
                    run = 0;
                }
            }
            if max_run >= 4 {
                eprintln!("Found real residual-echo probe (tone_amp={tone_amp:.3}): probs={probs:?}");
                mid_prob_frames = seq;
                chosen_blend = Some(probs);
                break;
            }
        }

        if let Some(_probs) = chosen_blend {
            // Case A: far_active=true && aec_converged=false -> threshold raised to 0.75 -> BLOCKED!
            let (mut eng_gated, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut ev_gated = Vec::new();
            for f in &mid_prob_frames {
                eng_gated
                    .process_512_frame(f, true, false, &mut ev_gated)
                    .unwrap();
            }
            assert!(
                ev_gated.is_empty(),
                "residual echo gate (0.75) should have blocked moderate-prob frames, got {} events",
                ev_gated.len()
            );

            // Case B: same exact frames with aec_converged=true -> threshold 0.50 -> TRIGGERS!
            let (mut eng_open, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut ev_open = Vec::new();
            for f in &mid_prob_frames {
                eng_open
                    .process_512_frame(f, true, true, &mut ev_open)
                    .unwrap();
            }
            assert!(
                ev_open.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })),
                "same frames should trigger once aec_converged=true (threshold 0.50)"
            );
        } else {
            // Deterministic fallback using direct step_with_probability if Silero transitions steeply:
            let (mut eng_gated, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut ev_gated = Vec::new();
            let frame = voiced_frame(0, 0.2);
            for _ in 0..5 {
                eng_gated.step_with_probability(&frame, 0.65, true, false, &mut ev_gated);
            }
            assert!(ev_gated.is_empty(), "0.65 prob must be blocked by 0.75 echo gate");

            let (mut eng_open, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut ev_open = Vec::new();
            for _ in 0..5 {
                eng_open.step_with_probability(&frame, 0.65, true, true, &mut ev_open);
            }
            assert!(ev_open.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })));
        }

        // Also verify strong near-end audio (real Silero p > 0.85) STILL triggers even when far_active && !aec_converged!
        let (mut eng_strong, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut ev_strong = Vec::new();
        let speech = real_speech_22s_frames();
        for f in 0..8 {
            eng_strong
                .process_512_frame(&speech[f], true, false, &mut ev_strong)
                .unwrap();
        }
        assert!(
            ev_strong.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })),
            "strong near-end speech (p > 0.75) must still trigger during double-talk"
        );
    }

    /// Test 6: Dedicated OS thread (`VadThreadHandle`) consumes 10 ms `CleanAudioFrame`s and on
    /// `audio -> vad` channel close flushes `SpeechEnd { reason: SessionStop }` with exact
    /// `trim_tail_samples` (tested for both `SPEECH` and `MAYBE_SILENCE` states) and exits cleanly.
    #[test]
    fn channel_close_flushes_session_stop_on_dedicated_os_thread() {
        // Subcase A: close during active SPEECH -> trim_tail_samples == 0
        {
            let (frame_tx, frame_rx) = std_mpsc::sync_channel::<CleanAudioFrame>(128);
            let (event_tx, mut event_rx) = tokio::sync::mpsc::channel::<VadEvent>(256);
            let max_cap = Arc::new(AtomicU64::new(DEFAULT_MAX_UTTERANCE_MS));
            let handle = VadThreadHandle::spawn_with_model(
                shared_model().clone(),
                VadConfig::new(model_path()),
                frame_rx,
                event_tx,
                max_cap,
            )
            .expect("spawn st-mic-vad thread");

            // Feed 400 ms (40 frames of 160 samples) of voiced speech via 10 ms CleanAudioFrame
            let mut host_ns = 1_000_000_000u64;
            let mut gen_a = SyntheticSpeechGen::new(0xAAAA_BBBB);
            let mut full_voiced = Vec::with_capacity(40 * 160);
            for _ in 0..13 {
                full_voiced.extend_from_slice(&gen_a.next_frame(0.55));
            }
            for chunk in full_voiced[..40 * 160].chunks_exact(160) {
                let mut pcm = [0.0f32; 160];
                pcm.copy_from_slice(chunk);
                frame_tx
                    .send(CleanAudioFrame {
                        pcm_16k_f32: pcm,
                        host_time_ns: host_ns,
                        far_active: false,
                        aec_converged: true,
                    })
                    .unwrap();
                host_ns += 10_000_000;
            }
            // Close audio -> vad channel!
            drop(frame_tx);
            handle.join().expect("VAD thread exited with error");

            let mut events = Vec::new();
            while let Ok(ev) = event_rx.try_recv() {
                events.push(ev);
            }
            assert!(events.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })));
            match events.last() {
                Some(VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples: 0,
                    split_tail_samples: 0,
                    ..
                }) => {}
                other => panic!("expected SessionStop SpeechEnd with trim=0, got {other:?}"),
            }
        }

        // Subcase B: close during MAYBE_SILENCE (10 silent 32 ms frames = 320 ms < 640 ms Hangover) ->
        // exact trim_tail_samples == (10 - 6) * 512 == 2048 (allowing -1 frame for Silero LSTM decay)!
        {
            let (frame_tx, frame_rx) = std_mpsc::sync_channel::<CleanAudioFrame>(128);
            let (event_tx, mut event_rx) = tokio::sync::mpsc::channel::<VadEvent>(256);
            let max_cap = Arc::new(AtomicU64::new(DEFAULT_MAX_UTTERANCE_MS));
            let handle = VadThreadHandle::spawn_with_model(
                shared_model().clone(),
                VadConfig::new(model_path()),
                frame_rx,
                event_tx,
                max_cap,
            )
            .expect("spawn st-mic-vad thread");

            // 10 frames voiced (5120 samples) + 10 frames silence (5120 samples) = 10240 samples = 64 * 160!
            let mut stream = Vec::new();
            let mut gen_b = SyntheticSpeechGen::new(0xCCCC_DDDD);
            for _ in 0..10 {
                stream.extend_from_slice(&gen_b.next_frame(0.55));
            }
            for _ in 0..10 {
                stream.extend_from_slice(&silence_frame());
            }
            assert_eq!(stream.len(), 64 * 160);

            let mut host_ns = 2_000_000_000u64;
            for chunk in stream.chunks_exact(160) {
                let mut pcm = [0.0f32; 160];
                pcm.copy_from_slice(chunk);
                frame_tx
                    .send(CleanAudioFrame {
                        pcm_16k_f32: pcm,
                        host_time_ns: host_ns,
                        far_active: false,
                        aec_converged: true,
                    })
                    .unwrap();
                host_ns += 10_000_000;
            }
            drop(frame_tx);
            handle.join().expect("VAD thread exited with error");

            let mut events = Vec::new();
            while let Ok(ev) = event_rx.try_recv() {
                events.push(ev);
            }
            match events.last() {
                Some(VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SessionStop,
                    trim_tail_samples,
                    split_tail_samples: 0,
                    ..
                }) => {
                    // 10 silent frames - 6 kept tail frames = 4 * 512 = 2048 samples
                    // (allow -1 frame depending on Silero LSTM decay on first silence frame).
                    assert!(
                        *trim_tail_samples >= 3 * VAD_FRAME_SAMPLES
                            && *trim_tail_samples <= 4 * VAD_FRAME_SAMPLES,
                        "expected trim_tail_samples ~2048 (3..=4 frames) in MAYBE_SILENCE SessionStop, got {trim_tail_samples}"
                    );
                }
                other => panic!("expected SessionStop SpeechEnd in MAYBE_SILENCE, got {other:?}"),
            }
        }
    }

    /// Test 7: Brief 64 ms (2-frame) transient does not falsely trigger `SPEECH`, rolls cleanly
    /// back into Pre-roll without losing frames, and D1 -> D2 cascading shutdown works end-to-end.
    #[test]
    fn brief_transient_rejected_and_d1_to_d2_cascade_stop() {
        // Part A: 2-frame (64 ms) voiced transient is rejected (< 96 ms onset confirmation).
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();
        let speech = real_speech_22s_frames();
        for _ in 0..5 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        // Only 2 voiced frames (64 ms < 96 ms)
        for f in 0..2 {
            engine
                .process_512_frame(&speech[f], false, true, &mut events)
                .unwrap();
        }
        // Followed by silence -> must abort MAYBE_SPEECH back to SILENCE with zero SpeechStart.
        for _ in 0..10 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        assert!(
            events.is_empty(),
            "64 ms transient must not trigger SpeechStart, got {} events",
            events.len()
        );

        // Part B: Full D1 (`audio`) -> bounded sync_channel -> D2 (`vad`) OS threads + cascade stop!
        let (ingress, consumers) = crate::mic::audio::create_audio_bridge();
        let audio_cfg = crate::mic::audio::AudioConfig::default();
        let (clean_tx, clean_rx) = std_mpsc::sync_channel(audio_cfg.clean_channel_capacity);
        let (vad_tx, mut vad_rx) = tokio::sync::mpsc::channel(256);
        let max_cap = Arc::new(AtomicU64::new(DEFAULT_MAX_UTTERANCE_MS));

        ingress.update_latencies(15_000_000, 10_000_000, 16_000, 48_000, 1);
        let dsp = crate::mic::audio::DspThreadHandle::spawn(consumers, clean_tx, audio_cfg)
            .expect("spawn D1 DSP thread");
        let vad = VadThreadHandle::spawn_with_model(
            shared_model().clone(),
            VadConfig::new(model_path()),
            clean_rx,
            vad_tx,
            max_cap,
        )
        .expect("spawn D2 VAD thread");
        ingress.set_capturing(true);

        // Push ~500 ms of 16 kHz real speech into D1 (16k -> 48k -> AEC3 -> 16k -> D2 Silero VAD)
        let mut pcm_16k = Vec::new();
        for f in 0..16 {
            pcm_16k.extend_from_slice(&speech[f]);
        }
        let mut host_ns = 1_000_000_000u64;
        for (idx, chunk) in pcm_16k.chunks_exact(160).enumerate() {
            assert!(ingress.push_near(chunk, host_ns, (idx * 160) as f64, 16_000, 1));
            host_ns += 10_000_000;
            if idx % 8 == 7 {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }

        // Cascade stop: stop capture -> drain D1 (closes audio->vad) -> join D2 (emits SessionStop & closes vad->asr).
        ingress.set_capturing(false);
        let _consumers = dsp.drain_and_reclaim();
        vad.join().expect("D2 VAD thread failed during cascade stop");

        let mut vad_events = Vec::new();
        while let Ok(ev) = vad_rx.try_recv() {
            vad_events.push(ev);
        }
        assert!(
            vad_events.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })),
            "expected D1->D2 pipeline to detect real speech"
        );
        assert!(
            matches!(
                vad_events.last(),
                Some(VadEvent::SpeechEnd {
                    reason: SpeechEndReason::SessionStop,
                    ..
                })
            ),
            "expected cascading SessionStop at end of D1->D2 stream, got {:?}",
            vad_events.last()
        );
    }

    /// Test 8: Verify natural-dialogue default constants (`min_energy_dbfs=-68.0`,
    /// `hangover_frames=20` = 640 ms, `keep_tail_frames=6` = 192 ms) trigger Hangover on exact
    /// frame 20 with 7168-sample trim (`14 * 512`).
    #[test]
    fn hangover_20_frames_and_keep_tail_6_frames_exact_boundary() {
        let cfg = VadConfig::new(model_path());
        assert_eq!(cfg.min_energy_dbfs, -68.0);
        assert_eq!(cfg.onset_confirm_frames, 3);
        assert_eq!(cfg.pre_roll_frames, 10);
        assert_eq!(cfg.hangover_frames, 20);
        assert_eq!(cfg.keep_tail_frames, 6);
        assert_eq!(cfg.soft_cut_pause_frames, 5);
        assert_eq!(cfg.valley_window_frames, 5);

        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();
        let voiced = voiced_frame(0, 0.3);
        let sil = silence_frame();

        // 3 frames high probability confirm onset.
        for _ in 0..3 {
            engine.step_with_probability(&voiced, 0.90, false, true, &mut events);
        }
        assert!(events.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })));

        // 19 frames silence (608 ms < 640 ms): must NOT emit Hangover yet.
        for _ in 0..19 {
            engine.step_with_probability(&sil, 0.05, false, true, &mut events);
        }
        assert!(
            !events.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })),
            "19 silent frames (608 ms) must stay in MAYBE_SILENCE before 640 ms Hangover"
        );

        // 20th silent frame (640 ms): MUST emit Hangover with exact trim = (20 - 6) * 512 = 7168.
        engine.step_with_probability(&sil, 0.05, false, true, &mut events);
        match events.last() {
            Some(VadEvent::SpeechEnd {
                reason: SpeechEndReason::Hangover,
                trim_tail_samples: 7168,
                split_tail_samples: 0,
                ..
            }) => {}
            other => {
                panic!("expected Hangover with trim_tail_samples=7168 on 20th frame, got {other:?}")
            }
        }
    }

    fn scale_frame_to_dbfs(
        frame: &[f32; VAD_FRAME_SAMPLES],
        target_dbfs: f32,
    ) -> [f32; VAD_FRAME_SAMPLES] {
        let (rms, _) = frame_rms_and_dbfs(frame);
        let target_rms = 10.0f32.powf(target_dbfs / 20.0);
        let gain = if rms > 1e-10 { target_rms / rms } else { 0.0 };
        let mut out = [0.0f32; VAD_FRAME_SAMPLES];
        for (dst, &src) in out.iter_mut().zip(frame.iter()) {
            *dst = (src * gain).clamp(-0.98, 0.98);
        }
        out
    }

    #[derive(Debug)]
    struct TrimmedSegment {
        start_ms: u64,
        end_ms: u64,
        reason: SpeechEndReason,
        trim_tail_samples: usize,
        split_tail_samples: usize,
        raw_chunk_ts: Vec<u64>,
        trimmed_pcm: Vec<i16>,
        kept_chunk_ts: Vec<u64>,
    }

    fn collect_trimmed_segments(events: &[VadEvent]) -> Vec<TrimmedSegment> {
        let mut out = Vec::new();
        let mut cur_start: Option<u64> = None;
        let mut raw_ts: Vec<u64> = Vec::new();
        let mut pcm: Vec<i16> = Vec::new();
        let mut carry_pcm: Vec<i16> = Vec::new();

        for ev in events {
            match ev {
                VadEvent::SpeechStart { start_ms } => {
                    cur_start = Some(*start_ms);
                    raw_ts.clear();
                    pcm = std::mem::take(&mut carry_pcm);
                }
                VadEvent::AudioChunk { pcm_s16le, ts_ms } => {
                    if cur_start.is_some() {
                        raw_ts.push(*ts_ms);
                        pcm.extend_from_slice(pcm_s16le);
                    }
                }
                VadEvent::SpeechEnd {
                    end_ms,
                    reason,
                    trim_tail_samples,
                    split_tail_samples,
                } => {
                    let start_ms = cur_start.take().expect("SpeechEnd without SpeechStart");
                    let drop_frames = if *split_tail_samples > 0 {
                        let cut = pcm.len().saturating_sub(*split_tail_samples);
                        carry_pcm = pcm.split_off(cut);
                        *split_tail_samples / VAD_FRAME_SAMPLES
                    } else {
                        let keep = pcm.len().saturating_sub(*trim_tail_samples);
                        pcm.truncate(keep);
                        carry_pcm.clear();
                        *trim_tail_samples / VAD_FRAME_SAMPLES
                    };
                    let kept_len = raw_ts.len().saturating_sub(drop_frames);
                    let kept_chunk_ts = raw_ts[..kept_len].to_vec();
                    out.push(TrimmedSegment {
                        start_ms,
                        end_ms: *end_ms,
                        reason: *reason,
                        trim_tail_samples: *trim_tail_samples,
                        split_tail_samples: *split_tail_samples,
                        raw_chunk_ts: std::mem::take(&mut raw_ts),
                        trimmed_pcm: std::mem::take(&mut pcm),
                        kept_chunk_ts,
                    });
                }
            }
        }
        out
    }

    /// Regression Test (Bug #6): Hangover tail trim anchors `last_cut_frame_idx = frame_idx - trim_frames`
    /// and hands the trimmed frames chronologically into the next segment's Pre-roll, completely
    /// eliminating the 160 ms cross-segment black hole and 0 ms Pre-roll while guaranteeing zero overlap.
    #[test]
    fn bug6_hangover_tail_handover_eliminates_black_hole_and_preserves_preroll_real_onnx() {
        let speech = real_speech_22s_frames();

        // Subcase A: Tight Hangover (`hangover_frames=9, keep_tail_frames=4`, `trim_frames=5 <= pre_roll=10`)
        // reproducing the exact 160 ms black-hole condition with real silero_vad_16k.onnx:
        // verify 0-sample gap AND 0-sample overlap across Hangover boundary!
        {
            let mut cfg = VadConfig::new(model_path());
            cfg.hangover_frames = 9;
            cfg.keep_tail_frames = 4;
            let cap = Arc::new(AtomicU64::new(DEFAULT_MAX_UTTERANCE_MS));
            let mut engine = VadEngine::new(shared_model(), cfg, cap);
            let mut events = Vec::new();
            let mut input_pcm_frames: Vec<[i16; VAD_FRAME_SAMPLES]> = Vec::new();

            let mut push_frame = |eng: &mut VadEngine,
                                  ev: &mut Vec<VadEvent>,
                                  fr: &[f32; VAD_FRAME_SAMPLES]| {
                let mut i16_fr = [0i16; VAD_FRAME_SAMPLES];
                for (dst, &s) in i16_fr.iter_mut().zip(fr.iter()) {
                    *dst = f32_to_i16(s);
                }
                input_pcm_frames.push(i16_fr);
                eng.process_512_frame(fr, false, true, ev).unwrap()
            };

            // Leading silence (5 frames) + Word 1 (16 frames of real speech).
            for _ in 0..5 {
                push_frame(&mut engine, &mut events, &silence_frame());
            }
            for f in 0..16 {
                push_frame(&mut engine, &mut events, &speech[f]);
            }

            // Feed silence with subtle unique sub-threshold markers (-85 dBFS, never triggers Silero)
            // frame-by-frame until Segment 1 Hangover fires!
            let mut seg1_ended = false;
            for step in 0..30 {
                let mut marker = [0.0f32; VAD_FRAME_SAMPLES];
                // Unique 1-LSB signature in sample 0 (`step + 1` in i16) to prove exact sample identity!
                marker[0] = ((step as i16) + 1) as f32 / 32767.0;
                push_frame(&mut engine, &mut events, &marker);
                if events.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })) {
                    seg1_ended = true;
                    break;
                }
            }
            assert!(seg1_ended, "Segment 1 Hangover must fire during pause");

            // Speaker immediately resumes Word 2 on the VERY NEXT frame after Hangover!
            for f in 20..36 {
                push_frame(&mut engine, &mut events, &speech[f]);
            }
            for _ in 0..20 {
                push_frame(&mut engine, &mut events, &silence_frame());
            }

            let segs = collect_trimmed_segments(&events);
            assert_eq!(segs.len(), 2, "expected 2 segments across Hangover boundary");
            assert_eq!(segs[0].reason, SpeechEndReason::Hangover);
            assert_eq!(segs[0].trim_tail_samples, 5 * VAD_FRAME_SAMPLES);

            let seg1_kept_last_ts = *segs[0].kept_chunk_ts.last().unwrap();
            let seg2_first_ts = segs[1].raw_chunk_ts[0];
            assert_eq!(
                segs[1].start_ms, segs[0].end_ms,
                "exact zero-gap handover expected when trim_frames (5) <= pre_roll_frames (10): seg1.end_ms={}, seg2.start_ms={}",
                segs[0].end_ms, segs[1].start_ms
            );
            assert_eq!(
                seg2_first_ts,
                seg1_kept_last_ts + VAD_FRAME_MS,
                "expected exact zero-gap, zero-overlap frame continuity: seg1_kept_last={seg1_kept_last_ts}, seg2_first={seg2_first_ts}"
            );

            // Sample-for-sample verification across the Hangover boundary!
            let first_frame_idx = (segs[0].kept_chunk_ts[0] / VAD_FRAME_MS) as usize;
            let last_frame_idx = (*segs[1].kept_chunk_ts.last().unwrap() / VAD_FRAME_MS) as usize;
            let mut expected_concat = Vec::new();
            for fr in &input_pcm_frames[first_frame_idx..=last_frame_idx] {
                expected_concat.extend_from_slice(fr);
            }
            let mut actual_concat = Vec::with_capacity(expected_concat.len());
            actual_concat.extend_from_slice(&segs[0].trimmed_pcm);
            actual_concat.extend_from_slice(&segs[1].trimmed_pcm);
            assert_eq!(
                actual_concat, expected_concat,
                "Seg1 trimmed_pcm + Seg2 trimmed_pcm must reconstruct original PCM with zero 160 ms hole and zero duplicate samples!"
            );
        }

        // Subcase B: Default config (`hangover=20, keep_tail=6, pre_roll=10`):
        // Immediate resumption after Hangover MUST receive full 320 ms (10 frames) Pre-roll
        // (NOT 0 ms!) with strictly zero overlap against Seg 1's kept tail.
        {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();

            for _ in 0..5 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
            }
            for f in 0..16 {
                engine
                    .process_512_frame(&speech[f], false, true, &mut events)
                    .unwrap();
            }

            let mut hangover_frame_idx = None;
            for _ in 0..40 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
                if events.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })) {
                    hangover_frame_idx = Some(engine.next_frame_idx - 1);
                    break;
                }
            }
            let hangover_idx = hangover_frame_idx.expect("default Hangover must fire");
            let word2_start_frame = engine.next_frame_idx;

            // Immediately start Word 2 on the very next frame after Hangover!
            for f in 20..36 {
                engine
                    .process_512_frame(&speech[f], false, true, &mut events)
                    .unwrap();
            }
            for _ in 0..30 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
            }

            let segs = collect_trimmed_segments(&events);
            assert_eq!(segs.len(), 2, "expected 2 segments under default Hangover");
            assert_eq!(segs[0].trim_tail_samples, 14 * VAD_FRAME_SAMPLES);
            let seg1_kept_last_ts = *segs[0].kept_chunk_ts.last().unwrap();
            let seg2_first_ts = segs[1].raw_chunk_ts[0];
            assert!(
                seg2_first_ts > seg1_kept_last_ts,
                "zero overlap required: seg2_first_ts={seg2_first_ts} <= seg1_kept_last_ts={seg1_kept_last_ts}"
            );
            // Seg 2 starts 10 frames (320 ms) before Word 2's onset frame, NOT 0 ms!
            let expected_preroll_start_ms = (word2_start_frame - 10) * VAD_FRAME_MS;
            assert!(
                segs[1].start_ms <= expected_preroll_start_ms + VAD_FRAME_MS,
                "Seg 2 must receive full ~320 ms Pre-roll after Hangover (got start_ms={}, word2_start_ms={}, hangover_idx={})",
                segs[1].start_ms,
                word2_start_frame * VAD_FRAME_MS,
                hangover_idx
            );
            assert!(
                segs[1].start_ms < word2_start_frame * VAD_FRAME_MS,
                "Seg 2 must NOT start with 0 ms Pre-roll after Hangover!"
            );
        }
    }

    /// Regression Test (Bug #7): `-68.0 dBFS` onset floor + removing hard energy veto on sustain
    /// preserves distant `-55 dBFS` speech AND mid-sentence `-53 dBFS` weak clauses without
    /// hollowing out frames, while still blocking sub-`-68 dBFS` electronic noise on onset.
    #[test]
    fn bug7_quiet_55dbfs_and_mid_sentence_weak_clause_preserved_real_onnx() {
        let speech = real_speech_22s_frames();

        // Subcase A: Entire distant utterance at -55 dBFS triggers and completes cleanly on real ONNX.
        {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();

            for _ in 0..10 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
            }
            for f in 0..24 {
                let quiet = scale_frame_to_dbfs(&speech[f], -55.0);
                let (_rms, dbfs) = frame_rms_and_dbfs(&quiet);
                assert!(
                    (-56.0..=-54.0).contains(&dbfs),
                    "expected -55 dBFS test frame, got {dbfs}"
                );
                engine
                    .process_512_frame(&quiet, false, true, &mut events)
                    .unwrap();
            }
            for _ in 0..30 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
            }

            let segs = collect_trimmed_segments(&events);
            assert_eq!(
                segs.len(),
                1,
                "distant -55 dBFS real speech must be captured as 1 utterance (previously 100% dropped)"
            );
            assert!(
                segs[0].kept_chunk_ts.len() >= 20,
                "expected full -55 dBFS utterance preserved, got only {} chunks",
                segs[0].kept_chunk_ts.len()
            );
        }

        // Subcase B: Mid-sentence weak clause at -53 dBFS (800 ms) between normal -20 dBFS clauses
        // MUST stay as 1 continuous utterance with ZERO mid-sentence hollowing out!
        {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();

            for _ in 0..10 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
            }
            // Normal clause 1 (-20 dBFS, 15 frames = 480 ms)
            for f in 0..15 {
                let loud = scale_frame_to_dbfs(&speech[f], -20.0);
                engine
                    .process_512_frame(&loud, false, true, &mut events)
                    .unwrap();
            }
            // Weak mid-sentence clause (-53 dBFS, 28 frames = 896 ms -> previously hollowed out 864 ms!)
            for f in 15..43 {
                let weak = scale_frame_to_dbfs(&speech[f], -53.0);
                engine
                    .process_512_frame(&weak, false, true, &mut events)
                    .unwrap();
            }
            // Normal clause 2 (-20 dBFS, 15 frames = 480 ms)
            for f in 43..58 {
                let loud = scale_frame_to_dbfs(&speech[f], -20.0);
                engine
                    .process_512_frame(&loud, false, true, &mut events)
                    .unwrap();
            }
            for _ in 0..30 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
            }

            let segs = collect_trimmed_segments(&events);
            assert_eq!(
                segs.len(),
                1,
                "mid-sentence -53 dBFS weak clause must NOT split or hollow out the utterance, got {} segments",
                segs.len()
            );
            // Must span continuously across all 58 speech frames (10..68) without any gap.
            for w in segs[0].kept_chunk_ts.windows(2) {
                assert_eq!(w[1], w[0] + VAD_FRAME_MS, "mid-sentence gap detected: {w:?}");
            }
            assert!(
                segs[0].kept_chunk_ts.len() >= 58,
                "expected >= 58 contiguous chunks covering loud+weak+loud clauses, got {}",
                segs[0].kept_chunk_ts.len()
            );
        }

        // Subcase C: Sustain path trusts Silero probability even when energy < -68 dBFS,
        // while Silence onset path STILL enforces the -68 dBFS electronic noise floor.
        {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();
            let floor_frame = scale_frame_to_dbfs(&voiced_frame(0, 0.2), -75.0);
            let normal_frame = scale_frame_to_dbfs(&voiced_frame(1, 0.2), -25.0);

            // In Silence: -75 dBFS with high prob MUST be blocked by -68 dBFS onset floor.
            for _ in 0..5 {
                engine.step_with_probability(&floor_frame, 0.95, false, true, &mut events);
            }
            assert!(
                events.is_empty(),
                "onset noise floor (-68 dBFS) must block -75 dBFS trigger in Silence"
            );

            // Confirm onset with normal frames.
            for _ in 0..3 {
                engine.step_with_probability(&normal_frame, 0.90, false, true, &mut events);
            }
            assert!(events.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })));

            // In Speech: 25 frames at -75 dBFS with prob=0.80 MUST NOT veto or end speech!
            for _ in 0..25 {
                engine.step_with_probability(&floor_frame, 0.80, false, true, &mut events);
            }
            assert!(
                !events.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })),
                "sustain path must trust Silero probability without hard energy veto"
            );

            // Entering MaybeSilence (2 silent frames) and resuming with -75 dBFS prob=0.70 resumes Speech!
            let sil = silence_frame();
            for _ in 0..2 {
                engine.step_with_probability(&sil, 0.05, false, true, &mut events);
            }
            engine.step_with_probability(&floor_frame, 0.70, false, true, &mut events);
            assert_eq!(
                engine.state,
                VadState::Speech,
                "MaybeSilence resume path must trust Silero probability without hard energy veto"
            );
        }
    }

    /// Regression Test (Bug #8): Natural 448 ms and 384 ms mid-clause pauses in Chinese/Cantonese
    /// speech are NOT shattered into fragments under `hangover_frames = 20` (640 ms).
    #[test]
    fn bug8_natural_mid_clause_pauses_stay_single_utterance_real_onnx() {
        let speech = real_speech_22s_frames();
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        for _ in 0..10 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        // Clause 1 (20 frames = 640 ms)
        for f in 0..20 {
            engine
                .process_512_frame(&speech[f], false, true, &mut events)
                .unwrap();
        }
        // Natural thinking pause: 14 silent frames = 448 ms (> old 288 ms hangover, < new 640 ms hangover)
        for _ in 0..14 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        // Clause 2 (20 frames = 640 ms)
        for f in 20..40 {
            engine
                .process_512_frame(&speech[f], false, true, &mut events)
                .unwrap();
        }
        // Natural breath pause: 12 silent frames = 384 ms (> old 288 ms hangover, < new 640 ms hangover)
        for _ in 0..12 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        // Clause 3 (20 frames = 640 ms)
        for f in 40..60 {
            engine
                .process_512_frame(&speech[f], false, true, &mut events)
                .unwrap();
        }
        // Final end-of-turn silence: 30 silent frames = 960 ms -> Hangover fires once!
        for _ in 0..30 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }

        let segs = collect_trimmed_segments(&events);
        assert_eq!(
            segs.len(),
            1,
            "natural 448 ms & 384 ms mid-clause pauses must stay 1 utterance under 640 ms Hangover, got {} fragments",
            segs.len()
        );
        assert_eq!(segs[0].reason, SpeechEndReason::Hangover);
        assert_eq!(segs[0].trim_tail_samples, 14 * VAD_FRAME_SAMPLES);
    }

    /// Regression Test (Bug #9): `MaybeSpeech` 4-frame sliding-window hysteresis tolerates a single
    /// voiceless-consonant or micro-dip frame (`[T, T, dip, T]` and `[T, dip, T, T]`) without
    /// dropping short words or losing Pre-roll, while strictly rejecting 2-miss / sparse noise.
    #[test]
    fn bug9_maybe_speech_4frame_hysteresis_recovers_dipped_short_word_real_onnx() {
        let speech = real_speech_22s_frames();

        // Subcase A: Real `/usr/bin/say` speech at -52 dBFS through real `silero_vad_16k.onnx`
        // with an injected 1-frame voiceless dip at BOTH `[T, dip, T, T]` (after 1st trigger)
        // and `[T, T, dip, T]` (after 2nd trigger): verify `MaybeSpeech` does NOT reset on the
        // single dip, confirms onset within the 4-frame window, and preserves full 320 ms Pre-roll!
        for target_triggers_before_dip in [1usize, 2usize] {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();

            // 10 frames silence -> full 320 ms Pre-roll
            for _ in 0..10 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
            }

            // Advance real -52 dBFS speech until MaybeSpeech reaches `target_triggers_before_dip`.
            let mut cursor = 0usize;
            let mut first_trigger_frame = None;
            while cursor < 40 {
                let fr = scale_frame_to_dbfs(&speech[cursor], -52.0);
                cursor += 1;
                let frame_idx = engine.next_frame_idx;
                engine
                    .process_512_frame(&fr, false, true, &mut events)
                    .unwrap();
                if let VadState::MaybeSpeech {
                    triggered_frames,
                    consecutive_misses: 0,
                } = engine.state
                {
                    if first_trigger_frame.is_none() {
                        first_trigger_frame = Some(frame_idx);
                    }
                    if triggered_frames == target_triggers_before_dip {
                        break;
                    }
                }
            }
            let onset_idx = first_trigger_frame
                .expect("real -52 dBFS speech must enter MaybeSpeech on real Silero ONNX");
            assert_eq!(
                engine.state,
                VadState::MaybeSpeech {
                    triggered_frames: target_triggers_before_dip,
                    consecutive_misses: 0
                }
            );

            // Inject 1 single micro-dip frame (brief consonant/level dip < -68 dBFS -> `!is_trigger`,
            // while keeping Silero's streaming context realistic) -> MUST NOT reset to Silence!
            let dip_fr = scale_frame_to_dbfs(&speech[cursor], -70.0);
            cursor += 1;
            let dip_p = engine
                .process_512_frame(&dip_fr, false, true, &mut events)
                .unwrap();
            eprintln!(
                "bug9 real ONNX triggers_before_dip={target_triggers_before_dip}: dip silero p={dip_p:.4}, state={:?}",
                engine.state
            );
            assert_eq!(
                engine.state,
                VadState::MaybeSpeech {
                    triggered_frames: target_triggers_before_dip,
                    consecutive_misses: 1
                },
                "single micro-dip frame must be tolerated in MaybeSpeech without resetting to Silence"
            );
            assert!(events.is_empty(), "must not have emitted SpeechStart before confirming");

            // Continue feeding real -52 dBFS speech to complete the remaining trigger(s) in the 4-frame window!
            let remaining = 3 - target_triggers_before_dip;
            for _ in 0..remaining {
                let fr = scale_frame_to_dbfs(&speech[cursor], -52.0);
                cursor += 1;
                let p = engine
                    .process_512_frame(&fr, false, true, &mut events)
                    .unwrap();
                assert!(
                    p >= 0.50,
                    "expected post-dip real -52 dBFS speech frame to trigger Silero >= 0.50, got {p}"
                );
            }
            assert_eq!(
                engine.state,
                VadState::Speech,
                "4-frame hysteresis must confirm Speech immediately on the 3rd trigger (triggers_before_dip={target_triggers_before_dip})"
            );

            // Close utterance cleanly via Hangover.
            for _ in 0..30 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
            }

            let segs = collect_trimmed_segments(&events);
            assert_eq!(
                segs.len(),
                1,
                "dipped -52 dBFS short word must produce exactly 1 utterance"
            );
            assert_eq!(
                segs[0].start_ms,
                (onset_idx - 10) * VAD_FRAME_MS,
                "full 320 ms (10-frame) Pre-roll before onset frame {onset_idx} must be preserved without eviction"
            );
            for w in segs[0].kept_chunk_ts.windows(2) {
                assert_eq!(w[1], w[0] + VAD_FRAME_MS, "contiguous chunks required across dipped onset");
            }
        }

        // Subcase B: Exact deterministic matrix for all 4-frame MaybeSpeech patterns.
        let voiced = voiced_frame(0, 0.25);
        let sil = silence_frame();

        // Confirmed patterns: [T, T, dip, T] and [T, dip, T, T] confirm on exact frame 4.
        for pattern in [[0.80f32, 0.80, 0.20, 0.80], [0.80, 0.40, 0.80, 0.80]] {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();
            for _ in 0..5 {
                engine.step_with_probability(&sil, 0.05, false, true, &mut events);
            }
            for (idx, &p) in pattern.iter().enumerate() {
                let fr = if p >= 0.50 { &voiced } else { &sil };
                engine.step_with_probability(fr, p, false, true, &mut events);
                if idx < 3 {
                    assert!(
                        events.is_empty(),
                        "pattern {pattern:?} must not confirm before 3rd trigger at idx={idx}"
                    );
                }
            }
            assert!(
                matches!(events.first(), Some(VadEvent::SpeechStart { start_ms: 0 })),
                "pattern {pattern:?} must confirm on exact 4th frame with Pre-roll starting at 0 ms"
            );
            let chunk_count = events
                .iter()
                .filter(|e| matches!(e, VadEvent::AudioChunk { .. }))
                .count();
            assert_eq!(chunk_count, 5 + 4, "must emit all 5 pre-roll + 4 staged frames contiguously");
        }

        // Rejected patterns: [T, dip, dip], [T, T, dip, dip], [T, dip, T, dip] MUST abort to Silence.
        for pattern in [
            vec![0.80f32, 0.20, 0.20],
            vec![0.80, 0.80, 0.20, 0.20],
            vec![0.80, 0.40, 0.80, 0.40],
        ] {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();
            for &p in &pattern {
                let fr = if p >= 0.50 { &voiced } else { &sil };
                engine.step_with_probability(fr, p, false, true, &mut events);
            }
            assert!(
                events.is_empty(),
                "noise/transient pattern {pattern:?} must NOT trigger SpeechStart"
            );
            assert_eq!(
                engine.state,
                VadState::Silence,
                "noise/transient pattern {pattern:?} must abort cleanly back to Silence"
            );
            assert!(engine.maybe_speech.is_empty());
            assert_eq!(
                engine.pre_roll.len(),
                pattern.len(),
                "aborted staged frames must be rolled cleanly into pre_roll"
            );
        }
    }

    /// Regression Test (Bug #10): During `echo_guard` (`far_active && !aec_converged`),
    /// intermediate probability frames (`0.35 <= prob < 0.75`) in `MaybeSilence` keep
    /// `silence_frames` frozen (no premature Hangover or SoftCut), stay aligned with
    /// `maybe_silence_tail`, and still enforce `hard_cap_ms` against infinite hang.
    #[test]
    fn bug10_echo_guard_intermediate_prob_does_not_early_cut_and_enforces_hard_cap_real_onnx() {
        let speech = real_speech_22s_frames();

        // Subcase A: Real ONNX speech -> enter MaybeSilence (2 silent frames) -> 25 intermediate
        // probability frames (`0.35 <= prob < 0.75`) under `echo_guard = true` MUST NOT fire
        // Hangover (previously cut at frame 8!), and subsequent real silence still fires Hangover
        // with exact tail handover!
        {
            let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut events = Vec::new();

            for f in 0..10 {
                engine
                    .process_512_frame(&speech[f], false, true, &mut events)
                    .unwrap();
            }
            assert!(events.iter().any(|e| matches!(e, VadEvent::SpeechStart { .. })));

            // Enter MaybeSilence with 2 genuine low-prob silence frames via real ONNX.
            let mut entered_maybe_silence = false;
            for _ in 0..6 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
                if matches!(engine.state, VadState::MaybeSilence { silence_frames, .. } if silence_frames >= 2)
                {
                    entered_maybe_silence = true;
                    break;
                }
            }
            assert!(entered_maybe_silence, "must enter MaybeSilence on real silence");
            let frozen_sil = match engine.state {
                VadState::MaybeSilence { silence_frames, .. } => silence_frames,
                other => panic!("expected MaybeSilence, got {other:?}"),
            };

            // Feed 25 frames (> hangover_frames = 20!) with intermediate probability (0.38..0.58)
            // under echo_guard=true (far_active=true, aec_converged=false).
            for i in 0..25 {
                let p = 0.38 + (i % 5) as f32 * 0.05; // 0.38, 0.43, 0.48, 0.53, 0.58
                engine.step_with_probability(&speech[10 + i], p, true, false, &mut events);
            }
            assert!(
                !events.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })),
                "echo_guard intermediate prob must NOT increment silence_frames or fire premature Hangover"
            );
            assert_eq!(
                engine.state,
                VadState::MaybeSilence {
                    silence_frames: frozen_sil,
                    trailing_silence_frames: 0,
                },
                "silence_frames must remain frozen at {frozen_sil} with trailing_silence_frames=0 during intermediate echo_guard frames"
            );

            // Now real silence resumes (real ONNX): Hangover fires cleanly once silence_frames hits 20,
            // trimming ONLY verified consecutive trailing silence beyond keep_tail_frames (preserving
            // full 6-frame = 192 ms silence margin after intermediate audio frames), and immediate
            // resumption gets valid Pre-roll with zero overlap!
            let mut ended = false;
            for _ in 0..30 {
                engine
                    .process_512_frame(&silence_frame(), false, true, &mut events)
                    .unwrap();
                if events.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })) {
                    ended = true;
                    break;
                }
            }
            assert!(ended, "Hangover must still fire once genuine silence reaches hangover_frames");
            let segs = collect_trimmed_segments(&events);
            assert_eq!(segs.len(), 1);
            assert_eq!(segs[0].reason, SpeechEndReason::Hangover);
            let expected_trailing_trim = (20 - frozen_sil).saturating_sub(6) * VAD_FRAME_SAMPLES;
            assert_eq!(segs[0].trim_tail_samples, expected_trailing_trim);
            assert_eq!(
                engine.pre_roll.len(),
                10,
                "post-Hangover pre_roll must be populated with 10 handed-over tail frames"
            );
        }

        // Subcase B: Near SoftCut boundary (`active_duration_ms >= hard_cap * 0.75`), intermediate
        // echo_guard frames must NOT fire SoftCut, and MUST eventually break out at `hard_cap_ms`
        // via `HardCapValley` (anti-deadlock guard).
        {
            let (mut engine, _) = make_engine(MIN_MAX_UTTERANCE_MS); // 6_000 ms (188 frames), SoftCut at 4_500 ms (141 frames)
            let mut events = Vec::new();
            let voiced = voiced_frame(0, 0.25);
            let sil = silence_frame();

            // 145 frames speech (4_640 ms > 4_500 ms soft_cut_start_ms).
            for _ in 0..145 {
                engine.step_with_probability(&voiced, 0.90, false, true, &mut events);
            }
            // 4 silent frames (1 frame short of soft_cut_pause_frames = 5).
            for _ in 0..4 {
                engine.step_with_probability(&sil, 0.05, false, true, &mut events);
            }
            assert_eq!(
                engine.state,
                VadState::MaybeSilence {
                    silence_frames: 4,
                    trailing_silence_frames: 4,
                }
            );

            // 20 frames of intermediate prob (0.50) during echo_guard: MUST NOT fire SoftCut!
            for _ in 0..20 {
                engine.step_with_probability(&voiced, 0.50, true, false, &mut events);
            }
            assert!(
                !events.iter().any(|e| matches!(
                    e,
                    VadEvent::SpeechEnd {
                        reason: SpeechEndReason::SoftCut,
                        ..
                    }
                )),
                "echo_guard intermediate prob must NOT prematurely trigger SoftCut"
            );
            assert_eq!(
                engine.state,
                VadState::MaybeSilence {
                    silence_frames: 4,
                    trailing_silence_frames: 0,
                }
            );

            // Continue feeding intermediate frames until hard_cap_ms (6_000 ms) -> HardCapValley MUST fire!
            for _ in 0..30 {
                engine.step_with_probability(&voiced, 0.50, true, false, &mut events);
            }
            assert!(
                events.iter().any(|e| matches!(
                    e,
                    VadEvent::SpeechEnd {
                        reason: SpeechEndReason::HardCapValley,
                        ..
                    }
                )),
                "hard_cap_ms anti-deadlock guard must trigger HardCapValley if intermediate frames persist"
            );
        }

        // Subcase C: Deep MaybeSilence (12 silent frames) followed by 10 intermediate echo_guard
        // weak-audio frames MUST NEVER trim any weak-audio frame on either SessionStop or Hangover!
        {
            let voiced = voiced_frame(0, 0.25);
            let sil = silence_frame();

            // C1: SessionStop immediately after intermediate weak-audio frames trims 0 samples.
            let (mut eng_stop, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut ev_stop = Vec::new();
            for _ in 0..5 {
                eng_stop.step_with_probability(&voiced, 0.90, false, true, &mut ev_stop);
            }
            for _ in 0..12 {
                eng_stop.step_with_probability(&sil, 0.05, false, true, &mut ev_stop);
            }
            for _ in 0..10 {
                eng_stop.step_with_probability(&voiced, 0.55, true, false, &mut ev_stop);
            }
            eng_stop.flush_session_stop(&mut ev_stop);
            let segs_stop = collect_trimmed_segments(&ev_stop);
            assert_eq!(segs_stop.len(), 1);
            assert_eq!(
                segs_stop[0].trim_tail_samples, 0,
                "SessionStop right after echo_guard intermediate weak audio must trim 0 audio frames"
            );

            // C2: Hangover after 12 prior silence + 10 intermediate audio + 8 trailing silence
            // trims ONLY (8 - 6) = 2 trailing silence frames, preserving 100% of weak audio + 6-frame tail!
            let (mut eng_hang, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
            let mut ev_hang = Vec::new();
            for _ in 0..5 {
                eng_hang.step_with_probability(&voiced, 0.90, false, true, &mut ev_hang);
            }
            for _ in 0..12 {
                eng_hang.step_with_probability(&sil, 0.05, false, true, &mut ev_hang);
            }
            for _ in 0..10 {
                eng_hang.step_with_probability(&voiced, 0.55, true, false, &mut ev_hang);
            }
            for _ in 0..8 {
                eng_hang.step_with_probability(&sil, 0.05, false, true, &mut ev_hang);
            }
            let segs_hang = collect_trimmed_segments(&ev_hang);
            assert_eq!(segs_hang.len(), 1);
            assert_eq!(segs_hang[0].reason, SpeechEndReason::Hangover);
            assert_eq!(
                segs_hang[0].trim_tail_samples,
                2 * VAD_FRAME_SAMPLES,
                "Hangover must trim only verified consecutive trailing silence beyond keep_tail_frames"
            );
        }
    }

    /// Regression Test (Bug #11): `SoftCut` trims the last 2 frames (64 ms = 1024 samples),
    /// anchors `last_cut_frame_idx = k - 2`, hands those exact 2 frames into the next segment's
    /// Pre-roll, and falls back directly to `Silence` (no ghost `SpeechStart`). Immediate post-breath
    /// resumption gets both consonant lead-in frames with zero gap and zero overlap.
    #[test]
    fn bug11_soft_cut_hands_over_last_2_frames_to_next_preroll_real_onnx() {
        let speech = real_speech_22s_frames();
        let (mut engine, _) = make_engine(DEFAULT_MAX_UTTERANCE_MS);
        let mut events = Vec::new();

        // 5 frames leading silence + 470 frames (~15.04 s) continuous real speech (> 15 s SoftCut threshold).
        for _ in 0..5 {
            engine
                .process_512_frame(&silence_frame(), false, true, &mut events)
                .unwrap();
        }
        for f in 0..470 {
            engine
                .process_512_frame(&speech[f], false, true, &mut events)
                .unwrap();
        }

        // Feed tagged quiet breath-pause frames until SoftCut fires on the 5th silent frame.
        let mut pause_pcm: Vec<[i16; VAD_FRAME_SAMPLES]> = Vec::new();
        let mut soft_cut_fired = false;
        for step in 0..15 {
            let mut breath = [0.0f32; VAD_FRAME_SAMPLES];
            // Embed distinct 1-LSB sub-threshold tag in sample 0 (`100 + step`) so we verify
            // exact identity of the 2 handed-over frames!
            breath[0] = (100 + step as i16) as f32 / 32767.0;
            let mut expected_i16 = [0i16; VAD_FRAME_SAMPLES];
            for (dst, &s) in expected_i16.iter_mut().zip(breath.iter()) {
                *dst = f32_to_i16(s);
            }
            pause_pcm.push(expected_i16);
            engine
                .process_512_frame(&breath, false, true, &mut events)
                .unwrap();
            if events.iter().any(|e| matches!(e, VadEvent::SpeechEnd { .. })) {
                soft_cut_fired = true;
                break;
            }
        }
        assert!(soft_cut_fired, "SoftCut must fire after 160 ms breath pause past 15 s");
        assert_eq!(
            engine.state,
            VadState::Silence,
            "SoftCut must fall back directly to Silence without emitting ghost SpeechStart"
        );
        assert_eq!(
            events
                .iter()
                .filter(|e| matches!(e, VadEvent::SpeechStart { .. }))
                .count(),
            1,
            "SoftCut must NOT emit a ghost SpeechStart"
        );
        assert_eq!(
            engine.pre_roll.len(),
            2,
            "SoftCut must hand over exact 2 trailing frames (64 ms) into next Pre-roll"
        );

        let handed_over_expected = &pause_pcm[pause_pcm.len() - 2..];

        // Speaker immediately resumes talking on the VERY NEXT frame after SoftCut!
        for f in 0..10 {
            engine
                .process_512_frame(&speech[500 + f], false, true, &mut events)
                .unwrap();
        }
        engine.flush_session_stop(&mut events);

        let segs = collect_trimmed_segments(&events);
        assert_eq!(segs.len(), 2, "expected SoftCut segment + immediately resumed segment");
        assert_eq!(segs[0].reason, SpeechEndReason::SoftCut);
        assert_eq!(segs[0].trim_tail_samples, 2 * VAD_FRAME_SAMPLES);
        assert_eq!(segs[0].split_tail_samples, 0);

        let seg1_kept_last_ts = *segs[0].kept_chunk_ts.last().unwrap();
        let seg2_first_ts = segs[1].raw_chunk_ts[0];
        assert_eq!(
            segs[1].start_ms, segs[0].end_ms,
            "immediate post-SoftCut resumption must start exactly at seg1.end_ms (zero gap, zero overlap)"
        );
        assert_eq!(
            seg2_first_ts,
            seg1_kept_last_ts + VAD_FRAME_MS,
            "exact frame continuity required across SoftCut boundary"
        );

        // Verify the first 2 frames of Segment 2 are sample-for-sample identical to the 2 trimmed
        // breath-end frames from Segment 1!
        assert_eq!(
            &segs[1].trimmed_pcm[..VAD_FRAME_SAMPLES],
            &handed_over_expected[0][..],
            "Seg 2 frame 0 must be exact frame k-1 handed over from SoftCut tail"
        );
        assert_eq!(
            &segs[1].trimmed_pcm[VAD_FRAME_SAMPLES..2 * VAD_FRAME_SAMPLES],
            &handed_over_expected[1][..],
            "Seg 2 frame 1 must be exact frame k handed over from SoftCut tail"
        );
    }
}
