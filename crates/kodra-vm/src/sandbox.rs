//! Sandbox policies, cross-thread interruption, deterministic host hooks, and resource limits.
//!
//! Designed for multi-tenant serverless runtimes (such as Convex isolates) where untrusted JS/TS
//! must be strictly bounded in CPU time, deterministic fuel, heap memory, RegExp backtracking,
//! BigInt bit-width, and host capabilities — with near-zero overhead when unrestricted.

use kodra_diag::codes;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// No interrupt or budget watch active (fast path: single `load + test + jnz` predicted not-taken).
pub const INTERRUPT_NONE: u32 = 0;
/// Host explicitly cancelled execution via [`InterruptHandle::interrupt`].
pub const INTERRUPT_CANCELLED: u32 = 1 << 0;
/// CPU deadline exceeded (may be set by a watchdog thread or inline budget check).
pub const INTERRUPT_TIMEOUT: u32 = 1 << 1;
/// Deterministic fuel budget exhausted.
pub const INTERRUPT_FUEL: u32 = 1 << 2;
/// Heap memory limit exceeded.
pub const INTERRUPT_OOM: u32 = 1 << 3;
/// Mask of immediate termination bits (any non-zero bit aborts execution without JS `try/catch`).
pub const INTERRUPT_TERMINATE_MASK: u32 =
    INTERRUPT_CANCELLED | INTERRUPT_TIMEOUT | INTERRUPT_FUEL | INTERRUPT_OOM;
/// Advisory bit indicating that inline fuel or CPU timeout tracking is active.
/// Does NOT itself mean terminated — causes JIT/VM backedges to call the slow budget check.
pub const INTERRUPT_BUDGET_WATCH: u32 = 1 << 8;

/// Thread-safe handle allowing an external thread (e.g. a Tokio timer or request cancellation
/// token) to terminate a running [`crate::Vm`] — including inside Cranelift JIT loops — in
/// microseconds without locks.
#[derive(Clone, Debug)]
pub struct InterruptHandle {
    word: Arc<AtomicU32>,
}

impl Default for InterruptHandle {
    fn default() -> Self {
        Self::new()
    }
}

impl InterruptHandle {
    pub fn new() -> Self {
        Self {
            word: Arc::new(AtomicU32::new(INTERRUPT_NONE)),
        }
    }

    /// Raw pointer to the underlying `AtomicU32` for zero-indirection JIT backedge polling.
    #[inline]
    pub fn as_ptr(&self) -> *const AtomicU32 {
        Arc::as_ptr(&self.word)
    }

    #[inline]
    pub fn load(&self) -> u32 {
        self.word.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn is_terminated(&self) -> bool {
        (self.word.load(Ordering::Acquire) & INTERRUPT_TERMINATE_MASK) != 0
    }

    /// Signal external cancellation (`KODRA_E8004`). Safe to call from any thread.
    #[inline]
    pub fn interrupt(&self) {
        self.word.fetch_or(INTERRUPT_CANCELLED, Ordering::Release);
    }

    /// Signal CPU timeout (`KODRA_E8001`). Safe to call from any watchdog thread.
    #[inline]
    pub fn trigger_timeout(&self) {
        self.word.fetch_or(INTERRUPT_TIMEOUT, Ordering::Release);
    }

    /// Signal deterministic fuel exhaustion (`KODRA_E8002`).
    #[inline]
    pub fn trigger_fuel(&self) {
        self.word.fetch_or(INTERRUPT_FUEL, Ordering::Release);
    }

    /// Signal out-of-memory termination (`KODRA_E8003`).
    #[inline]
    pub fn trigger_oom(&self) {
        self.word.fetch_or(INTERRUPT_OOM, Ordering::Release);
    }

    /// Enable or disable the advisory `INTERRUPT_BUDGET_WATCH` bit.
    #[inline]
    pub fn set_budget_watch(&self, active: bool) {
        if active {
            self.word.fetch_or(INTERRUPT_BUDGET_WATCH, Ordering::Release);
        } else {
            self.word
                .fetch_and(!INTERRUPT_BUDGET_WATCH, Ordering::Release);
        }
    }

    /// Clear all termination flags and set `INTERRUPT_BUDGET_WATCH` according to `keep_watch`.
    #[inline]
    pub fn clear_termination(&self, keep_watch: bool) {
        self.word
            .fetch_and(!INTERRUPT_TERMINATE_MASK, Ordering::Release);
        self.set_budget_watch(keep_watch);
    }
}

/// Structured, uncatchable reason why sandboxed execution was terminated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminationReason {
    Timeout { elapsed_ms: u64, limit_ms: u64 },
    FuelExhausted { limit: u64 },
    OutOfMemory { used_bytes: usize, limit_bytes: usize },
    Interrupted,
    RegExpStepLimit { limit: u64 },
    BigIntBitLimit { bits: usize, limit_bits: usize },
}

impl TerminationReason {
    pub fn code(&self) -> &'static str {
        match self {
            Self::Timeout { .. } => codes::E8001_TIMEOUT,
            Self::FuelExhausted { .. } => codes::E8002_FUEL_EXHAUSTED,
            Self::OutOfMemory { .. } => codes::E8003_OUT_OF_MEMORY,
            Self::Interrupted => codes::E8004_INTERRUPTED,
            Self::RegExpStepLimit { .. } => codes::E8005_REGEXP_STEP_LIMIT,
            Self::BigIntBitLimit { .. } => codes::E8006_BIGINT_BIT_LIMIT,
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::Timeout {
                elapsed_ms,
                limit_ms,
            } => format!(
                "Execution timed out after {elapsed_ms} ms (sandbox limit: {limit_ms} ms)"
            ),
            Self::FuelExhausted { limit } => {
                format!("Execution exceeded deterministic fuel budget ({limit} ticks)")
            }
            Self::OutOfMemory {
                used_bytes,
                limit_bytes,
            } => format!(
                "Sandbox memory limit exceeded ({used_bytes} bytes > {limit_bytes} bytes limit)"
            ),
            Self::Interrupted => "Execution interrupted by host".to_owned(),
            Self::RegExpStepLimit { limit } => {
                format!("RegExp matching exceeded anti-ReDoS step limit ({limit} steps)")
            }
            Self::BigIntBitLimit { bits, limit_bits } => format!(
                "BigInt bit-length limit exceeded ({bits} bits > {limit_bits} bits limit)"
            ),
        }
    }
}

/// Declarative sandbox configuration for [`crate::Vm::configure_sandbox`].
#[derive(Debug, Clone)]
pub struct SandboxConfig {
    /// Deterministic execution fuel budget (ticks across loops/calls). `None` = unlimited.
    pub max_fuel: Option<u64>,
    /// CPU time limit in milliseconds (excluding paused host I/O periods). `None` = unlimited.
    pub timeout_ms: Option<u64>,
    /// Hard isolate memory limit in bytes. `None` = unlimited.
    pub max_heap_bytes: Option<usize>,
    /// Maximum RegExp backtracking steps per match (anti-ReDoS). `None` = unlimited.
    pub max_regexp_steps: Option<u64>,
    /// Maximum BigInt bit-length (anti-DoS against `1n << 1e9`). `None` = unlimited.
    pub max_bigint_bits: Option<usize>,
    /// Maximum single JS string allocation in bytes. `None` = engine default (64 MiB for repeat).
    pub max_string_bytes: Option<usize>,
    /// Optional fixed epoch timestamp in ms for deterministic `Date.now()` / `new Date()`.
    pub fixed_now_ms: Option<f64>,
    /// Optional deterministic PRNG seed for `Math.random()` & `crypto.getRandomValues`.
    pub rng_seed: Option<u64>,
    /// Route all `console.*` output into in-memory VM buffers instead of process stdout/stderr.
    pub capture_console: bool,
    /// Maximum captured console output bytes before truncation.
    pub max_output_bytes: usize,
    /// Whether dynamic code evaluation (`eval`, `new Function`) is allowed.
    pub allow_eval: bool,
    /// Maximum nested JS call frames (defaults to 4096 when `None`).
    pub max_call_depth: Option<usize>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self::unrestricted()
    }
}

impl SandboxConfig {
    /// Default CLI/developer mode: zero sandbox limits, zero hot-path overhead.
    pub fn unrestricted() -> Self {
        Self {
            max_fuel: None,
            timeout_ms: None,
            max_heap_bytes: None,
            max_regexp_steps: None,
            max_bigint_bits: None,
            max_string_bytes: None,
            fixed_now_ms: None,
            rng_seed: None,
            capture_console: false,
            max_output_bytes: 16 * 1024 * 1024,
            allow_eval: true,
            max_call_depth: None,
        }
    }

    /// Production multi-tenant serverless preset modeled on Convex isolate limits:
    /// 64 MiB heap, 1000 ms CPU timeout, anti-ReDoS RegExp cap, 1 Mbit BigInt cap,
    /// 16 MiB string cap, captured console (1 MiB), `eval`/`new Function` disabled, deterministic hooks ready.
    pub fn convex_default() -> Self {
        Self {
            max_fuel: None,
            timeout_ms: Some(1_000),
            max_heap_bytes: Some(64 * 1024 * 1024),
            max_regexp_steps: Some(5_000_000),
            max_bigint_bits: Some(1_048_576),
            max_string_bytes: Some(16 * 1024 * 1024),
            fixed_now_ms: None,
            rng_seed: None,
            capture_console: true,
            max_output_bytes: 1024 * 1024,
            allow_eval: false,
            max_call_depth: Some(1024),
        }
    }
}

/// Pluggable host clock for deterministic `Date.now()` / `new Date()` / `performance.now()`.
pub trait HostClock: Send {
    fn now_ms(&self) -> f64;
    fn performance_now_ms(&self) -> f64;
}

/// Pluggable host RNG for deterministic `Math.random()` and `crypto.getRandomValues()`.
pub trait HostRng: Send {
    fn next_f64(&mut self) -> f64;
    fn fill_bytes(&mut self, dst: &mut [u8]);
}

/// Outgoing HTTP request passed from JS `fetch()` to [`HostFetch`].
#[derive(Debug, Clone)]
pub struct FetchRequest {
    pub url: String,
    pub method: String,
    pub headers: Vec<(String, String)>,
    pub body: Option<Vec<u8>>,
}

/// HTTP response returned from [`HostFetch`] back to JS `fetch()`.
#[derive(Debug, Clone)]
pub struct FetchResponse {
    pub status: u16,
    pub status_text: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub url: String,
}

/// Pluggable host `fetch()` transport. Without a registered `HostFetch`, JS `fetch()`
/// fails cleanly with a sandbox error (zero ambient network access by default).
pub trait HostFetch: Send {
    fn fetch(&mut self, req: FetchRequest) -> Result<FetchResponse, String>;
}

/// Runtime sandbox state stored on [`crate::Vm`].
pub struct SandboxState {
    pub config: SandboxConfig,
    pub interrupt: InterruptHandle,
    pub termination: Option<TerminationReason>,
    pub fuel_limit: u64,
    pub cpu_timer_started: Option<Instant>,
    pub cpu_elapsed_ns: u64,
    pub cpu_timer_paused: bool,
    pub budget_check_stride: u32,
    pub clock: Option<Box<dyn HostClock>>,
    pub rng: Option<Box<dyn HostRng>>,
    pub fetch: Option<Box<dyn HostFetch>>,
}

impl Default for SandboxState {
    fn default() -> Self {
        Self::new()
    }
}

impl SandboxState {
    pub fn new() -> Self {
        Self {
            config: SandboxConfig::unrestricted(),
            interrupt: InterruptHandle::new(),
            termination: None,
            fuel_limit: 0,
            cpu_timer_started: None,
            cpu_elapsed_ns: 0,
            cpu_timer_paused: false,
            budget_check_stride: 0,
            clock: None,
            rng: None,
            fetch: None,
        }
    }

    /// Whether any inline execution budget (fuel, CPU timeout, or heap cap) requires backedge polling.
    #[inline]
    pub fn needs_budget_watch(&self) -> bool {
        self.config.max_fuel.is_some()
            || self.config.timeout_ms.is_some()
            || self.config.max_heap_bytes.is_some()
    }

    /// Reset per-invocation sandbox accounting (termination, CPU timer, stride, and interrupt bits)
    /// while preserving the active `SandboxConfig` and installed host hooks (`clock`, `rng`, `fetch`).
    pub fn reset_invocation(&mut self) {
        self.termination = None;
        self.budget_check_stride = 0;
        let watch = self.needs_budget_watch();
        self.interrupt.clear_termination(watch);
        self.start_cpu_timer();
    }

    /// Begin or reset the active CPU execution timer for a new invocation.
    pub fn start_cpu_timer(&mut self) {
        self.cpu_elapsed_ns = 0;
        self.cpu_timer_paused = false;
        self.cpu_timer_started = Some(Instant::now());
    }

    /// Pause CPU accounting while awaiting external host I/O (e.g. Convex DB/storage reads).
    pub fn pause_cpu_timer(&mut self) {
        if !self.cpu_timer_paused {
            if let Some(started) = self.cpu_timer_started.take() {
                self.cpu_elapsed_ns = self
                    .cpu_elapsed_ns
                    .saturating_add(started.elapsed().as_nanos() as u64);
            }
            self.cpu_timer_paused = true;
        }
    }

    /// Resume CPU accounting after external host I/O completes.
    pub fn resume_cpu_timer(&mut self) {
        if self.cpu_timer_paused {
            self.cpu_timer_started = Some(Instant::now());
            self.cpu_timer_paused = false;
        }
    }

    /// Total CPU nanoseconds consumed by JS execution (excluding paused host I/O time).
    #[inline]
    pub fn elapsed_cpu_ns(&self) -> u64 {
        let live = if !self.cpu_timer_paused {
            self.cpu_timer_started
                .map_or(0, |s| s.elapsed().as_nanos() as u64)
        } else {
            0
        };
        self.cpu_elapsed_ns.saturating_add(live)
    }

    #[inline]
    pub fn elapsed_cpu_us(&self) -> u64 {
        self.elapsed_cpu_ns() / 1_000
    }

    #[inline]
    pub fn elapsed_cpu_ms(&self) -> u64 {
        self.elapsed_cpu_ns() / 1_000_000
    }

    #[inline]
    pub fn remaining_cpu_ms(&self) -> Option<u64> {
        self.config
            .timeout_ms
            .map(|limit| limit.saturating_sub(self.elapsed_cpu_ms()))
    }

    /// System wall clock fallback (whole milliseconds since UNIX epoch, per ECMA-262 `Date.now()`).
    #[inline]
    pub fn system_now_ms() -> f64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as f64)
            .unwrap_or(0.0)
    }
}
