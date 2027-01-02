//! Multi-VM 48-VM Shared JIT Code Pool Benchmark & Parity Harness (`v14_shared_jit_bench`).
//!
//! Measures real hardware metrics across 48 concurrent VMs executing the same bundle (Case A:
//! high-concurrency Convex pool scaling from 1 -> 48 VMs on a hot module) and 48 distinct
//! modules sharing common `_chunks/shared_*.js` via `CompiledModuleCache` (Case B: L100):
//! - Cold-VM 1st-request tail latency (p50 / p95 / p99 / max)
//! - Total warmup wall time for 48 VMs
//! - 8-thread x 6-VM round-robin steady-state throughput (L1i/L2 cache pressure)
//! - Exact Linux `/proc/self/status` VmRSS and `/proc/self/smaps` `rwxp` resident JIT memory!

use kodra_apex::{ApexBackend, SharedJitCodePool};
use kodra_vm::{CompiledModuleCache, InMemoryModuleLoader, Value, Vm};
use std::sync::{Arc, Barrier};
use std::time::Instant;

fn read_rss_kib() -> u64 {
    let Ok(s) = std::fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(tok) = rest.split_whitespace().next() {
                return tok.parse::<u64>().unwrap_or(0);
            }
        }
    }
    0
}

/// Returns `(rwx_mapped_kib, rwx_rss_kib, rwx_vma_count)` from `/proc/self/smaps`.
fn read_rwx_smaps_kib() -> (u64, u64, usize) {
    let Ok(s) = std::fs::read_to_string("/proc/self/smaps") else {
        return (0, 0, 0);
    };
    let mut in_rwx = false;
    let mut mapped_kib = 0u64;
    let mut rss_kib = 0u64;
    let mut vmas = 0usize;
    for line in s.lines() {
        if line.contains('-') && (line.contains(" rwxp ") || line.contains(" r-xp ") || line.contains(" rw-p ") || line.contains(" ---p ")) {
            in_rwx = line.contains(" rwxp ");
            if in_rwx {
                vmas += 1;
            }
        } else if in_rwx {
            if let Some(rest) = line.strip_prefix("Size:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    mapped_kib += tok.parse::<u64>().unwrap_or(0);
                }
            } else if let Some(rest) = line.strip_prefix("Rss:") {
                if let Some(tok) = rest.split_whitespace().next() {
                    rss_kib += tok.parse::<u64>().unwrap_or(0);
                }
            }
        }
    }
    (mapped_kib, rss_kib, vmas)
}

fn percentile(sorted: &[u64], pct: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let idx = ((sorted.len() as f64 - 1.0) * pct).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

/// Realistic multi-module Convex-like app exercising Tier-1 Baseline, Tier-2 Loop/Apex,
/// Tier-3 Turbo, closures, shapes, RegExp, JSON, Map/Set, sorting, classes, and generators.
fn build_realistic_app_modules() -> Vec<(String, String)> {
    let shared_validator = r#"
export class ValidationError {
  constructor(path, msg) {
    this.path = path;
    this.msg = msg;
  }
}

export function validateString(v, minLen, maxLen, field) {
  if (typeof v !== "string") return new ValidationError(field, "not_string");
  if (v.length < minLen || v.length > maxLen) return new ValidationError(field, "len");
  return null;
}

export function validateInt(v, min, max, field) {
  if (typeof v !== "number" || (v | 0) !== v) return new ValidationError(field, "not_int");
  if (v < min || v > max) return new ValidationError(field, "range");
  return null;
}

export function validateOrder(item) {
  const e1 = validateString(item.sku, 3, 24, "sku");
  if (e1) return e1;
  const e2 = validateInt(item.qty, 1, 1000, "qty");
  if (e2) return e2;
  const e3 = validateInt(item.priceCents, 1, 10000000, "priceCents");
  if (e3) return e3;
  const e4 = validateString(item.region, 2, 8, "region");
  if (e4) return e4;
  return null;
}

export function makeTaxCalculator(rateBps, flatFee) {
  return function calcTax(subtotal, qty) {
    const raw = Math.imul(subtotal, rateBps);
    const pct = (raw / 10000) | 0;
    return pct + Math.imul(flatFee, qty);
  };
}
"#;

    let shared_analytics = r#"
const SKU_RE = /^SKU-[A-Z0-9]{3,8}-(\d{2,4})$/;

export function parseSkuBucket(sku) {
  const m = SKU_RE.exec(sku);
  if (!m) return 0;
  return parseInt(m[1], 10) % 17;
}

export function* batchStream(items, stride) {
  let acc = 0;
  for (let i = 0; i < items.length; i += stride) {
    const it = items[i];
    acc += Math.imul(it.qty, it.priceCents);
    yield acc;
  }
}

export function aggregateByRegion(items, taxFn) {
  const map = new Map();
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    const sub = Math.imul(it.qty, it.priceCents);
    const tax = taxFn(sub, it.qty);
    const total = sub + tax;
    const prev = map.get(it.region);
    if (prev === undefined) {
      map.set(it.region, { region: it.region, count: 1, revenue: total, bucketSum: parseSkuBucket(it.sku) });
    } else {
      prev.count += 1;
      prev.revenue += total;
      prev.bucketSum += parseSkuBucket(it.sku);
    }
  }
  const out = [];
  for (const v of map.values()) out.push(v);
  out.sort((a, b) => (b.revenue - a.revenue) || (a.region < b.region ? -1 : 1));
  return out;
}

export function scoreTree(depth, seed) {
  if (depth <= 0) return (seed * 31 + 7) & 0xffff;
  const l = scoreTree(depth - 1, seed + 1);
  const r = scoreTree(depth - 1, seed + 3);
  return ((l * 3 + r * 5 + depth) & 0xffff);
}
"#;

    let entry_module = r#"
import { validateOrder, makeTaxCalculator } from "./validator.js";
import { aggregateByRegion, batchStream, scoreTree } from "./analytics.js";

const REGIONS = ["BR-SP", "BR-RJ", "BR-MG", "BR-PR", "US-VA", "EU-DE"];
const taxCalc = makeTaxCalculator(825, 15);

function buildOrders(seed, count) {
  const arr = new Array(count);
  let x = (seed * 1664525 + 1013904223) | 0;
  for (let i = 0; i < count; i++) {
    x = (Math.imul(x, 1664525) + 1013904223) | 0;
    const ux = x >>> 0;
    const region = REGIONS[ux % REGIONS.length];
    const num = 100 + (ux % 899);
    const sku = "SKU-AB" + (i % 9) + "-" + num;
    const qty = 1 + (ux % 7);
    const priceCents = 500 + ((ux >>> 4) % 9500);
    arr[i] = { sku, qty, priceCents, region, flags: i & 3 };
  }
  return arr;
}

export function handleRequest(seed) {
  const raw = buildOrders(seed, 48);
  const json = JSON.stringify(raw);
  const items = JSON.parse(json);

  let valid = 0;
  let invalid = 0;
  for (let i = 0; i < items.length; i++) {
    if (validateOrder(items[i]) === null) valid++;
    else invalid++;
  }

  const summary = aggregateByRegion(items, taxCalc);
  let genSum = 0;
  for (const v of batchStream(items, 3)) {
    genSum = (genSum + v) | 0;
  }

  let check = (valid * 131 + invalid * 17 + scoreTree(6, seed & 15)) | 0;
  for (let i = 0; i < summary.length; i++) {
    const s = summary[i];
    check = (Math.imul(check, 31) + s.count + s.revenue + s.bucketSum) | 0;
  }
  return (check ^ genSum) | 0;
}

globalThis.__handleRequest = handleRequest;
"#;

    vec![
        ("validator.js".to_string(), shared_validator.to_string()),
        ("analytics.js".to_string(), shared_analytics.to_string()),
        ("entry.js".to_string(), entry_module.to_string()),
    ]
}

fn create_loaded_vm(
    base_img: &kodra_vm::BaseRuntimeImage,
    modules: &[(String, String)],
    cache: &CompiledModuleCache,
    shared_pool: Option<&Arc<SharedJitCodePool>>,
) -> (Vm, kodra_vm::RequestCheckpoint, Value) {
    let mut vm = Vm::from_base_image(base_img);
    vm.jit_enabled = true;
    match shared_pool {
        Some(pool) => vm.set_jit_backend(Box::new(ApexBackend::with_shared_pool(Arc::clone(pool)))),
        None => vm.set_jit_backend(Box::new(ApexBackend::new())),
    }
    let mut loader = InMemoryModuleLoader::new();
    for (p, s) in modules {
        loader.insert(p.clone(), s.clone());
    }
    vm.module_state.loader = Some(Box::new(loader));
    kodra_vm::modules::eval_module_with_cache(&mut vm, "entry.js", cache)
        .expect("eval_module_with_cache");
    let fn_val = vm.eval("globalThis.__handleRequest").expect("get handler");
    vm.collect_garbage();
    let ckpt = vm.capture_request_checkpoint();
    if shared_pool.is_some() {
        vm.hydrate_shared_jit();
    }
    (vm, ckpt, fn_val)
}

fn invoke_req(vm: &mut Vm, ckpt: &kodra_vm::RequestCheckpoint, fn_val: Value, seed: i32) -> i32 {
    let res = vm
        .call_value(fn_val, Value::UNDEFINED, &[Value::from_int(seed)])
        .expect("handleRequest");
    vm.restore_request_checkpoint(ckpt);
    res.as_int().expect("i32 result")
}

fn run_48_vm_storm(shared: bool) {
    const N_VMS: usize = 48;
    const WARM_ITERS_VM0: usize = 300;
    const STORM_ITERS_PER_VM: usize = 25;
    const N_THREADS: usize = 8;
    const STEADY_ROUNDS_PER_THREAD: usize = 120;

    let mut base_vm = Vm::new();
    base_vm.jit_enabled = false;
    let base_img = base_vm.capture_base_image();
    let modules = build_realistic_app_modules();
    let cache = Arc::new(CompiledModuleCache::from_base_image(&base_img));
    let pool = if shared {
        Some(Arc::new(SharedJitCodePool::new()))
    } else {
        None
    };

    // Expected checksums from interpreter reference (seed 0..32)
    let mut ref_vm = Vm::from_base_image(&base_img);
    ref_vm.jit_enabled = false;
    let mut ref_loader = InMemoryModuleLoader::new();
    for (p, s) in &modules {
        ref_loader.insert(p.clone(), s.clone());
    }
    ref_vm.module_state.loader = Some(Box::new(ref_loader));
    kodra_vm::modules::eval_module_with_cache(&mut ref_vm, "entry.js", &cache).unwrap();
    let ref_fn = ref_vm.eval("globalThis.__handleRequest").unwrap();
    let ref_ckpt = ref_vm.capture_request_checkpoint();
    let expected: Vec<i32> = (0..32)
        .map(|s| invoke_req(&mut ref_vm, &ref_ckpt, ref_fn, s))
        .collect();
    drop(ref_vm);

    let rss_before = read_rss_kib();
    let (rwx_map_before, rwx_rss_before, rwx_vma_before) = read_rwx_smaps_kib();

    // Phase 0: Warm VM #0 thoroughly (reaches Tier-1, Tier-2, Tier-3)
    let t_vm0 = Instant::now();
    let (mut vm0, ckpt0, fn0) = create_loaded_vm(&base_img, &modules, &cache, pool.as_ref());
    for i in 0..WARM_ITERS_VM0 {
        let seed = (i % 32) as i32;
        let got = invoke_req(&mut vm0, &ckpt0, fn0, seed);
        assert_eq!(got, expected[seed as usize], "VM #0 parity mismatch at i={i}");
    }
    let vm0_ms = t_vm0.elapsed().as_secs_f64() * 1000.0;

    // Phase A: 47 cold VMs arrive (simulating Convex pool scaling 1 -> 48 under burst)
    let mut vms = Vec::with_capacity(N_VMS);
    vms.push((vm0, ckpt0, fn0));
    let mut first_req_us = Vec::with_capacity(N_VMS - 1);
    let mut warm_req_us = Vec::with_capacity((N_VMS - 1) * (STORM_ITERS_PER_VM - 1));

    let t_storm = Instant::now();
    for v_idx in 1..N_VMS {
        let (mut vm, ckpt, fn_val) = create_loaded_vm(&base_img, &modules, &cache, pool.as_ref());
        for iter in 0..STORM_ITERS_PER_VM {
            let seed = ((v_idx * 7 + iter) % 32) as i32;
            let t0 = Instant::now();
            let got = invoke_req(&mut vm, &ckpt, fn_val, seed);
            let us = t0.elapsed().as_micros() as u64;
            assert_eq!(got, expected[seed as usize], "VM #{v_idx} parity mismatch");
            if iter == 0 {
                first_req_us.push(us);
            } else {
                warm_req_us.push(us);
            }
        }
        vms.push((vm, ckpt, fn_val));
    }
    let storm_ms = t_storm.elapsed().as_secs_f64() * 1000.0;

    let rss_after = read_rss_kib();
    let (rwx_map_after, rwx_rss_after, rwx_vma_after) = read_rwx_smaps_kib();

    first_req_us.sort_unstable();
    warm_req_us.sort_unstable();

    // Phase B: 8 concurrent threads, each owning 6 VMs (48 total) executing round-robin
    let vms_per_thread = N_VMS / N_THREADS;
    let barrier = Arc::new(Barrier::new(N_THREADS));
    let expected_arc = Arc::new(expected);
    let base_img_arc = Arc::new(base_img);
    let modules_arc = Arc::new(modules);

    // Drop sequential VMs so Phase B runs fresh 48 VMs across 8 worker threads cleanly
    drop(vms);

    let mut handles = Vec::with_capacity(N_THREADS);
    for tid in 0..N_THREADS {
        let bar = Arc::clone(&barrier);
        let exp = Arc::clone(&expected_arc);
        let bimg = Arc::clone(&base_img_arc);
        let mods = Arc::clone(&modules_arc);
        let c = Arc::clone(&cache);
        let p = pool.clone();
        handles.push(std::thread::spawn(move || {
            let mut local_vms = Vec::with_capacity(vms_per_thread);
            for _ in 0..vms_per_thread {
                local_vms.push(create_loaded_vm(&bimg, &mods, &c, p.as_ref()));
            }
            // Light warmup so each VM runs a few reqs before timed steady-state
            for (k, (vm, ckpt, fn_val)) in local_vms.iter_mut().enumerate() {
                for r in 0..20 {
                    let seed = ((tid * 13 + k * 5 + r) % 32) as i32;
                    let got = invoke_req(vm, ckpt, *fn_val, seed);
                    assert_eq!(got, exp[seed as usize]);
                }
            }
            bar.wait();
            let t_start = Instant::now();
            let mut lats = Vec::with_capacity(STEADY_ROUNDS_PER_THREAD * vms_per_thread);
            for round in 0..STEADY_ROUNDS_PER_THREAD {
                for (k, (vm, ckpt, fn_val)) in local_vms.iter_mut().enumerate() {
                    let seed = ((tid * 17 + round * 3 + k) % 32) as i32;
                    let t0 = Instant::now();
                    let got = invoke_req(vm, ckpt, *fn_val, seed);
                    let us = t0.elapsed().as_micros() as u64;
                    assert_eq!(got, exp[seed as usize]);
                    lats.push(us);
                }
            }
            let elapsed_s = t_start.elapsed().as_secs_f64();
            let (m, r, v) = read_rwx_smaps_kib();
            // Keep local_vms alive until barrier so all 48 VMs are resident simultaneously!
            bar.wait();
            (elapsed_s, lats, m, r, v)
        }));
    }

    let mut max_elapsed_s = 0.0f64;
    let mut all_steady_us = Vec::new();
    let mut conc_rwx_rss = 0u64;
    let mut conc_rwx_map = 0u64;
    let mut conc_rwx_vma = 0usize;
    for h in handles {
        let (el, lats, m, r, v) = h.join().expect("worker thread");
        if el > max_elapsed_s {
            max_elapsed_s = el;
        }
        all_steady_us.extend(lats);
        conc_rwx_map = conc_rwx_map.max(m);
        conc_rwx_rss = conc_rwx_rss.max(r);
        conc_rwx_vma = conc_rwx_vma.max(v);
    }
    all_steady_us.sort_unstable();
    let total_reqs = all_steady_us.len();
    let rps = total_reqs as f64 / max_elapsed_s;

    let label = if shared {
        "SHARED JIT CODE POOL"
    } else {
        "PRIVATE PER-VM JIT BASELINE"
    };
    println!("=== 48-VM SAME-BUNDLE STORM ({label}) ===");
    println!("VM #0 warmup ({WARM_ITERS_VM0} reqs):        {vm0_ms:.1} ms");
    println!("47 cold VMs x {STORM_ITERS_PER_VM} reqs total:   {storm_ms:.1} ms");
    println!(
        "Cold-VM 1st req (µs):        p50={} p95={} p99={} max={}",
        percentile(&first_req_us, 0.50),
        percentile(&first_req_us, 0.95),
        percentile(&first_req_us, 0.99),
        *first_req_us.last().unwrap_or(&0)
    );
    println!(
        "Cold-VM req 2..25 (µs):      p50={} p95={} p99={}",
        percentile(&warm_req_us, 0.50),
        percentile(&warm_req_us, 0.95),
        percentile(&warm_req_us, 0.99)
    );
    println!(
        "48-VM VmRSS delta:           {:.2} MiB (before={:.1}, after={:.1})",
        rss_after.saturating_sub(rss_before) as f64 / 1024.0,
        rss_before as f64 / 1024.0,
        rss_after as f64 / 1024.0,
    );
    println!(
        "48-VM RWX smaps delta:       mapped={:.2} MiB, rss={:.2} MiB, vmas={} (after: map={:.2} MiB, rss={:.2} MiB, vmas={})",
        rwx_map_after.saturating_sub(rwx_map_before) as f64 / 1024.0,
        rwx_rss_after.saturating_sub(rwx_rss_before) as f64 / 1024.0,
        rwx_vma_after.saturating_sub(rwx_vma_before),
        rwx_map_after as f64 / 1024.0,
        rwx_rss_after as f64 / 1024.0,
        rwx_vma_after,
    );
    println!(
        "8T x 6VM Steady-State:       {:.1} req/s ({total_reqs} reqs in {:.3}s) | p50={}µs p95={}µs p99={}µs | peak RWX rss={:.2} MiB (map={:.2} MiB, vmas={})",
        rps,
        max_elapsed_s,
        percentile(&all_steady_us, 0.50),
        percentile(&all_steady_us, 0.95),
        percentile(&all_steady_us, 0.99),
        conc_rwx_rss as f64 / 1024.0,
        conc_rwx_map as f64 / 1024.0,
        conc_rwx_vma,
    );
    if let Some(p) = &pool {
        let st = p.stats();
        println!(
            "SharedPool stats:            mapped_exec_bytes={}B (used={}B) | baseline(entries={}, compiles={}, hits={}, hydrated={}, dedup={}, code={}B) | loop(entries={}, compiles={}, hits={}, hydrated={}, dedup={}, code={}B) | turbo(entries={}, compiles={}, hits={}, hydrated={}, dedup={}, code={}B)",
            st.mapped_exec_bytes,
            st.used_exec_bytes,
            st.baseline.entries,
            st.baseline.compiles,
            st.baseline.hits,
            st.baseline.hydrated,
            st.baseline.dedup_races,
            st.baseline.code_bytes,
            st.loop_pool.entries,
            st.loop_pool.compiles,
            st.loop_pool.hits,
            st.loop_pool.hydrated,
            st.loop_pool.dedup_races,
            st.loop_pool.code_bytes,
            st.turbo.entries,
            st.turbo.compiles,
            st.turbo.hits,
            st.turbo.hydrated,
            st.turbo.dedup_races,
            st.turbo.code_bytes,
        );
    }
}

#[test]
#[ignore]
fn bench_48_vms_same_bundle_storm_baseline() {
    run_48_vm_storm(false);
}

#[test]
#[ignore]
fn bench_48_vms_same_bundle_storm_shared() {
    run_48_vm_storm(true);
}

#[test]
fn shared_jit_pool_8_threads_48_vms_soundness_and_hydration() {
    let mut base_vm = Vm::new();
    base_vm.jit_enabled = false;
    let base_img = Arc::new(base_vm.capture_base_image());
    let modules = Arc::new(build_realistic_app_modules());
    let cache = Arc::new(CompiledModuleCache::from_base_image(&base_img));
    let pool = Arc::new(SharedJitCodePool::new());

    let mut ref_vm = Vm::from_base_image(&base_img);
    ref_vm.jit_enabled = false;
    let mut ref_loader = InMemoryModuleLoader::new();
    for (p, s) in modules.iter() {
        ref_loader.insert(p.clone(), s.clone());
    }
    ref_vm.module_state.loader = Some(Box::new(ref_loader));
    kodra_vm::modules::eval_module_with_cache(&mut ref_vm, "entry.js", &cache).unwrap();
    let ref_fn = ref_vm.eval("globalThis.__handleRequest").unwrap();
    let ref_ckpt = ref_vm.capture_request_checkpoint();
    let expected: Arc<Vec<i32>> = Arc::new(
        (0..16)
            .map(|s| invoke_req(&mut ref_vm, &ref_ckpt, ref_fn, s))
            .collect(),
    );

    // Warm VM #0 so shared pool gets populated
    {
        let (mut vm0, ckpt0, fn0) = create_loaded_vm(&base_img, &modules, &cache, Some(&pool));
        for i in 0..80 {
            let s = (i % 16) as i32;
            assert_eq!(invoke_req(&mut vm0, &ckpt0, fn0, s), expected[s as usize]);
        }
    }
    let st_after_vm0 = pool.stats();
    assert!(
        st_after_vm0.baseline.entries >= 5,
        "expected shared baseline entries (normal + gen), got {:?}",
        st_after_vm0.baseline
    );

    // Spawn 8 concurrent threads x 6 VMs = 48 VMs sharing the pool simultaneously!
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for tid in 0..8 {
        let bar = Arc::clone(&barrier);
        let bimg = Arc::clone(&base_img);
        let mods = Arc::clone(&modules);
        let c = Arc::clone(&cache);
        let p = Arc::clone(&pool);
        let exp = Arc::clone(&expected);
        handles.push(std::thread::spawn(move || {
            let mut vms = Vec::new();
            for _ in 0..6 {
                vms.push(create_loaded_vm(&bimg, &mods, &c, Some(&p)));
            }
            bar.wait();
            for r in 0..12 {
                for (k, (vm, ckpt, fn_val)) in vms.iter_mut().enumerate() {
                    let s = ((tid * 5 + r * 3 + k) % 16) as i32;
                    assert_eq!(invoke_req(vm, ckpt, *fn_val, s), exp[s as usize]);
                }
            }
            // Drop half the VMs while others keep running, then run more requests to prove zero UAF
            vms.truncate(3);
            bar.wait();
            for (k, (vm, ckpt, fn_val)) in vms.iter_mut().enumerate() {
                let s = ((tid + k) % 16) as i32;
                assert_eq!(invoke_req(vm, ckpt, *fn_val, s), exp[s as usize]);
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }

    let st_final = pool.stats();
    let total_hydrated =
        st_final.baseline.hydrated + st_final.loop_pool.hydrated + st_final.turbo.hydrated;
    assert!(
        total_hydrated >= 48 * st_after_vm0.baseline.entries,
        "expected instant hydration across all 48 VMs (baseline + loop + turbo), got baseline={:?} loop={:?} turbo={:?}",
        st_final.baseline,
        st_final.loop_pool,
        st_final.turbo,
    );
    assert!(
        st_final.loop_pool.hydrated > 0,
        "expected Tier-2 Loop entries to hydrate directly ahead of Baseline, got {:?}",
        st_final.loop_pool
    );
    assert!(
        st_final.turbo.hydrated > 0,
        "expected Tier-3 Turbo entries to hydrate directly ahead of Baseline, got {:?}",
        st_final.turbo
    );
    // Drop pool after all VMs are gone: must cleanly unmap without UAF
    drop(pool);
}

/// Wave 2 adversarial soundness test for Shared Tier-3 Turbo:
/// 1. Divergent post-checkpoint `ShapeId` ordering across VMs (`CanonicalShapeRecipe` resolution).
/// 2. Concurrent Tier-3 deopt + deopt-hardened recompile across 8 threads (zero UAF / zero loop).
/// 3. Single-VM `Object.prototype` mutation isolation while sibling VMs keep hitting Turbo.
/// 4. Tight `max_heap_bytes` GC safepoint / rescue-GC unwind inside shared Tier-3 code.
#[test]
fn shared_turbo_divergent_shapes_deopt_proto_mutation_and_gc_soundness() {
    let turbo_mod = r#"
export function scorePoly(items) {
  let sum = 0;
  for (let i = 0; i < items.length; i++) {
    const it = items[i];
    sum += (it.x * 3 + it.y * 5) | 0;
  }
  return sum;
}

export function makeSummary(items) {
  const arr = items.slice();
  arr.sort((a, b) => (b.score - a.score) || (a.id - b.id));
  let total = 0;
  for (let i = 0; i < arr.length; i++) {
    const r = arr[i];
    total = (total + r.score * (i + 1) + r.id) | 0;
  }
  return { total, topId: arr[0].id, count: arr.length };
}

export function runWorkload(seed, extraMode) {
  // Build polymorphic shapes AFTER checkpoint so each VM can assign different ShapeIds!
  const poly = [];
  for (let i = 0; i < 40; i++) {
    const v = (seed + i) & 31;
    if ((i & 3) === 0) poly.push({ x: v, y: v + 1, tag: 1 });
    else if ((i & 3) === 1) poly.push({ y: v + 2, x: v, extra: 2 });
    else if ((i & 3) === 2) poly.push({ pad: 0, x: v, y: v + 3 });
    else if (extraMode === 1 && i === 39) poly.push({ k1: 1, k2: 2, k3: 3, x: v + 10, y: v + 4 });
    else poly.push({ a: 1, b: 2, x: v, y: v + 4 });
  }
  const s1 = scorePoly(poly);

  const recs = [];
  for (let i = 0; i < 24; i++) {
    const sc = ((seed * 17 + i * 31) % 97) + 1;
    recs.push({ id: i, score: sc, label: "r" + i });
  }
  const sum = makeSummary(recs);
  return ((s1 ^ sum.total) + sum.topId * 13 + sum.count) | 0;
}

globalThis.__runTurbo = runWorkload;
"#;

    let mut base_vm = Vm::new();
    base_vm.jit_enabled = false;
    let base_img = Arc::new(base_vm.capture_base_image());
    let cache = Arc::new(CompiledModuleCache::from_base_image(&base_img));
    let pool = Arc::new(SharedJitCodePool::new());

    let spawn_vm = |use_pool: Option<&Arc<SharedJitCodePool>>, pollute_shapes: usize| {
        let mut vm = Vm::from_base_image(&base_img);
        vm.jit_enabled = use_pool.is_some();
        if let Some(p) = use_pool {
            vm.set_jit_backend(Box::new(ApexBackend::with_shared_pool(Arc::clone(p))));
        }
        let mut loader = InMemoryModuleLoader::new();
        loader.insert("turbo_entry.js".to_string(), turbo_mod.to_string());
        vm.module_state.loader = Some(Box::new(loader));
        kodra_vm::modules::eval_module_with_cache(&mut vm, "turbo_entry.js", &cache).unwrap();
        let fn_val = vm.eval("globalThis.__runTurbo").unwrap();
        vm.collect_garbage();
        let ckpt = vm.capture_request_checkpoint();
        // Deliberately allocate different numbers of post-checkpoint shapes BEFORE hydrating!
        if pollute_shapes > 0 {
            let mut script = String::new();
            for j in 0..pollute_shapes {
                script.push_str(&format!("({{ __noise_{j}: {j}, __extra_{j}: 1 }});"));
            }
            vm.eval(&script).unwrap();
        }
        if use_pool.is_some() {
            vm.hydrate_shared_jit();
        }
        (vm, ckpt, fn_val)
    };

    // Reference interpreter oracle for both normal (extraMode=0) and 5th-shape deopt (extraMode=1)
    let mut ref_vm = spawn_vm(None, 0);
    let mut expected_m0 = Vec::new();
    let mut expected_m1 = Vec::new();
    for s in 0..16i32 {
        let r0 = ref_vm
            .0
            .call_value(ref_vm.2, Value::UNDEFINED, &[Value::from_int(s), Value::from_int(0)])
            .unwrap()
            .as_int()
            .unwrap();
        ref_vm.0.restore_request_checkpoint(&ref_vm.1);
        let r1 = ref_vm
            .0
            .call_value(ref_vm.2, Value::UNDEFINED, &[Value::from_int(s), Value::from_int(1)])
            .unwrap()
            .as_int()
            .unwrap();
        ref_vm.0.restore_request_checkpoint(&ref_vm.1);
        expected_m0.push(r0);
        expected_m1.push(r1);
    }

    // Warm VM #0 cleanly -> populates SharedTurboPool with `scorePoly` and/or comparator!
    {
        let (mut vm0, ckpt0, fn0) = spawn_vm(Some(&pool), 0);
        for i in 0..80 {
            let s = (i % 16) as i32;
            let got = vm0
                .call_value(fn0, Value::UNDEFINED, &[Value::from_int(s), Value::from_int(0)])
                .unwrap()
                .as_int()
                .unwrap();
            assert_eq!(got, expected_m0[s as usize], "VM #0 mismatch at i={i}");
            vm0.restore_request_checkpoint(&ckpt0);
        }
    }
    let st_warm = pool.stats();
    assert!(
        st_warm.turbo.entries >= 1,
        "expected >= 1 shared Tier-3 Turbo entry after VM #0 warmup, got {:?}",
        st_warm.turbo
    );

    // 8 threads x 4 VMs = 32 VMs with DIFFERENT post-checkpoint ShapeId noise, concurrent
    // 5th-shape Turbo deopts + hardened recompiles, and single-VM Object.prototype mutation!
    let expected_m0 = Arc::new(expected_m0);
    let expected_m1 = Arc::new(expected_m1);
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let bar = Arc::clone(&barrier);
        let bimg = Arc::clone(&base_img);
        let c = Arc::clone(&cache);
        let p = Arc::clone(&pool);
        let exp0 = Arc::clone(&expected_m0);
        let exp1 = Arc::clone(&expected_m1);
        let src = turbo_mod.to_string();
        handles.push(std::thread::spawn(move || {
            let mut vms = Vec::new();
            for k in 0..4usize {
                let mut vm = Vm::from_base_image(&bimg);
                vm.jit_enabled = true;
                vm.set_jit_backend(Box::new(ApexBackend::with_shared_pool(Arc::clone(&p))));
                let mut loader = InMemoryModuleLoader::new();
                loader.insert("turbo_entry.js".to_string(), src.clone());
                vm.module_state.loader = Some(Box::new(loader));
                kodra_vm::modules::eval_module_with_cache(&mut vm, "turbo_entry.js", &c).unwrap();
                let fn_val = vm.eval("globalThis.__runTurbo").unwrap();
                vm.collect_garbage();
                let ckpt = vm.capture_request_checkpoint();
                // Distinct post-checkpoint shapes per (tid, k) BEFORE hydration!
                let noise = tid * 5 + k * 2 + 1;
                let mut script = String::new();
                for j in 0..noise {
                    script.push_str(&format!("({{ __n_{tid}_{k}_{j}: {j}, __m_{j}: 1 }});"));
                }
                vm.eval(&script).unwrap();
                vm.hydrate_shared_jit();
                vms.push((vm, ckpt, fn_val));
            }
            bar.wait();

            // Round 1: normal + concurrent 5th-shape deopt storm on odd threads!
            for r in 0..16usize {
                for (k, (vm, ckpt, fn_val)) in vms.iter_mut().enumerate() {
                    let s = ((tid * 3 + r + k) % 16) as i32;
                    let mode = if (tid & 1) == 1 && r >= 4 { 1 } else { 0 };
                    let got = vm
                        .call_value(*fn_val, Value::UNDEFINED, &[Value::from_int(s), Value::from_int(mode)])
                        .unwrap()
                        .as_int()
                        .unwrap();
                    let want = if mode == 1 { exp1[s as usize] } else { exp0[s as usize] };
                    assert_eq!(got, want, "tid={tid} k={k} r={r} mode={mode} diverged");
                    vm.restore_request_checkpoint(ckpt);
                }
            }

            // Round 2: On thread 0, mutate Object.prototype on VM #0 while VM #1..#3 stay clean!
            if tid == 0 {
                let (vm_mut, ckpt_mut, fn_mut) = &mut vms[0];
                vm_mut.eval("Object.prototype.__poisoned = 999;").unwrap();
                let got_p = vm_mut
                    .call_value(*fn_mut, Value::UNDEFINED, &[Value::from_int(3), Value::from_int(0)])
                    .unwrap()
                    .as_int()
                    .unwrap();
                assert_eq!(got_p, exp0[3]);
                vm_mut.restore_request_checkpoint(ckpt_mut);
            }
            bar.wait();

            // Round 3: Tight 4 MiB heap limit rescue-GC test inside shared Turbo!
            {
                let (vm_gc, ckpt_gc, fn_gc) = &mut vms[1];
                vm_gc.configure_sandbox(kodra_vm::SandboxConfig {
                    max_heap_bytes: Some(4 * 1024 * 1024),
                    ..kodra_vm::SandboxConfig::default()
                });
                for i in 0..10 {
                    let s = ((tid + i) % 16) as i32;
                    let got = vm_gc
                        .call_value(*fn_gc, Value::UNDEFINED, &[Value::from_int(s), Value::from_int(0)])
                        .unwrap()
                        .as_int()
                        .unwrap();
                    assert_eq!(got, exp0[s as usize]);
                }
                vm_gc.restore_request_checkpoint(ckpt_gc);
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }

    let st_final = pool.stats();
    assert!(
        st_final.turbo.hydrated >= 32,
        "expected >= 32 shared Tier-3 Turbo hydrations across 32 divergent-shape VMs, got {:?}",
        st_final.turbo
    );
    drop(pool);
}

/// Wave 3 adversarial soundness test for Shared Tier-2 Loop Compiler (`SharedLoopPool`):
/// 1. Divergent post-checkpoint `ShapeId` numbering across 32 concurrent VMs (`CanonicalShapeRecipe`
///    for `LoopObjLitIcCell`, `MonoGetFast`, `MonoSetFast`, `TransitionInline` with `alloc_required`,
///    `LoopCseGroupCell` self-healing, `LoopInlineShapeCell` self-healing).
/// 2. Aux slab pointers (`raw[0..24]`): `LoopStrSwitchCell`, `LoopPropSwitchCell`, `LoopFusedRegExpCell`,
///    plus `LoopFusedCharCodeAtCell`, `LoopFusedMapSetCell`, `LoopStrElemIcCell`, `LoopSetStrElemIcCell`,
///    `LoopInIcCell`, `LoopInstanceofIcCell`, `ConstructIcCell`, and derived `LoopSuperIcCell`.
/// 3. Single-VM `Object.prototype` / `String.prototype` mutation isolation while sibling VMs keep hitting
///    shared Tier-2 Loop fast paths.
/// 4. Tight `max_heap_bytes` GC safepoint + checkpoint restore across 8 concurrent threads.
#[test]
fn shared_loop_divergent_shapes_switches_classes_proto_and_gc_soundness() {
    let loop_mod = r#"
const TOK_ENUM = { ALPHA: 101, BETA: 202, GAMMA: 303, DELTA: 404, EPS: 505, ZETA: 606 };
const CODE_RE = /^[A-Z]{2}-\d{3}$/;

class BaseItem {
  constructor(id, base) {
    this.id = id;
    this.base = base;
  }
  weight() {
    return this.base * 2 + (this.id & 7);
  }
}

class DerivedItem extends BaseItem {
  constructor(id, base, bonus) {
    super(id, base);
    this.bonus = bonus;
  }
  totalScore() {
    return this.weight() + this.bonus * 3;
  }
}

function dispatchStr(tag) {
  switch (tag) {
    case "north": return 11;
    case "south": return 22;
    case "east": return 33;
    case "west": return 44;
    case "up": return 55;
    case "down": return 66;
    case "center": return 77;
    default: return 1;
  }
}

function dispatchEnum(k) {
  switch (k) {
    case TOK_ENUM.ALPHA: return 3;
    case TOK_ENUM.BETA: return 5;
    case TOK_ENUM.GAMMA: return 7;
    case TOK_ENUM.DELTA: return 11;
    case TOK_ENUM.EPS: return 13;
    case TOK_ENUM.ZETA: return 17;
    default: return 1;
  }
}

function processLoopBatch(seed) {
  const tags = ["north", "south", "east", "west", "up", "down", "center", "other"];
  const enums = [101, 202, 303, 404, 505, 606, 999];
  const m = new Map();
  const s = new Set();
  const dynKey = "k" + (seed & 3);
  let acc = 0;

  for (let i = 0; i < 36; i++) {
    // TransitionInline (alloc_required shape transition): empty {} -> .a -> .b -> .c
    const tr = {};
    tr.a = (seed + i) & 63;
    tr.b = (i * 3) & 31;
    tr.c = tr.a + tr.b;

    // LoopObjLitIcCell + CSE group + dynamic str-elem get/set + `in` + `instanceof`
    const lit = { x: tr.a, y: tr.b, z: tr.c, k0: 1, k1: 2, k2: 3, k3: 4 };
    lit[dynKey] = (lit[dynKey] + i) | 0;
    const hasZ = ("z" in lit) ? 1 : 0;

    // Derived class Construct + super() + inlined method
    const obj = new DerivedItem(i + seed, tr.a, tr.b);
    const isBase = (obj instanceof BaseItem) ? 1 : 0;

    // StrSwitch + PropSwitch + FusedRegExpTest + FusedCharCodeAt + FusedMapSet
    const tag = tags[(i + seed) % tags.length];
    const codeStr = (i & 1) === 0 ? "AB-123" : "bad";
    const reHit = CODE_RE.test(codeStr) ? 7 : 0;
    const ch = tag.charCodeAt(0);
    m.set(i, tr.c);
    s.add(i & 15);
    const mv = m.get(i) || 0;
    const sh = s.has(i & 15) ? 1 : 0;

    acc = (acc
      + obj.totalScore()
      + dispatchStr(tag)
      + dispatchEnum(enums[(i + seed) % enums.length])
      + lit.x + lit.y + lit.z + lit[dynKey]
      + hasZ + isBase + reHit + ch + mv + sh) | 0;
  }
  return acc;
}

globalThis.__runLoop = processLoopBatch;
globalThis.__DerivedItem = DerivedItem;
"#;

    let mut base_vm = Vm::new();
    base_vm.jit_enabled = false;
    let base_img = Arc::new(base_vm.capture_base_image());
    let cache = Arc::new(CompiledModuleCache::from_base_image(&base_img));
    let pool = Arc::new(SharedJitCodePool::new());

    // Interpreter reference oracle
    let mut ref_vm = Vm::from_base_image(&base_img);
    ref_vm.jit_enabled = false;
    let mut ref_loader = InMemoryModuleLoader::new();
    ref_loader.insert("loop_entry.js".to_string(), loop_mod.to_string());
    ref_vm.module_state.loader = Some(Box::new(ref_loader));
    kodra_vm::modules::eval_module_with_cache(&mut ref_vm, "loop_entry.js", &cache).unwrap();
    let ref_fn = ref_vm.eval("globalThis.__runLoop").unwrap();
    let ref_ckpt = ref_vm.capture_request_checkpoint();
    let expected: Arc<Vec<i32>> = Arc::new(
        (0..16i32)
            .map(|s| {
                let r = ref_vm
                    .call_value(ref_fn, Value::UNDEFINED, &[Value::from_int(s)])
                    .unwrap()
                    .as_int()
                    .unwrap();
                ref_vm.restore_request_checkpoint(&ref_ckpt);
                r
            })
            .collect(),
    );

    // Warm VM #0 -> populates SharedLoopPool with `processLoopBatch`, `dispatchStr`, `dispatchEnum`,
    // `BaseItem`, `DerivedItem`, `totalScore`, `weight`!
    {
        let mut vm0 = Vm::from_base_image(&base_img);
        vm0.jit_enabled = true;
        vm0.set_jit_backend(Box::new(ApexBackend::with_shared_pool(Arc::clone(&pool))));
        let mut loader = InMemoryModuleLoader::new();
        loader.insert("loop_entry.js".to_string(), loop_mod.to_string());
        vm0.module_state.loader = Some(Box::new(loader));
        kodra_vm::modules::eval_module_with_cache(&mut vm0, "loop_entry.js", &cache).unwrap();
        let fn0 = vm0.eval("globalThis.__runLoop").unwrap();
        vm0.collect_garbage();
        let ckpt0 = vm0.capture_request_checkpoint();
        for i in 0..80 {
            let s = (i % 16) as i32;
            let got = vm0
                .call_value(fn0, Value::UNDEFINED, &[Value::from_int(s)])
                .unwrap()
                .as_int()
                .unwrap();
            assert_eq!(got, expected[s as usize], "VM #0 loop mismatch at i={i}");
            vm0.restore_request_checkpoint(&ckpt0);
        }
    }
    let st_warm = pool.stats();
    assert!(
        st_warm.loop_pool.entries >= 3,
        "expected >= 3 shared Tier-2 Loop entries after VM #0 warmup, got full stats={:?}",
        st_warm
    );

    // Pre-first-instantiation prototype mutation soundness check:
    // Hydrate a fresh VM BEFORE `new DerivedItem()` has ever run on it, then immediately mutate
    // `DerivedItem.prototype.weight` on Request #1 — durable `FLAG_IS_PROTO` marking during
    // hydration must bump `proto_epoch` immediately so inlined `this.weight()` NEVER returns stale data!
    {
        let mut vm_pre = Vm::from_base_image(&base_img);
        vm_pre.jit_enabled = true;
        vm_pre.set_jit_backend(Box::new(ApexBackend::with_shared_pool(Arc::clone(&pool))));
        let mut loader = InMemoryModuleLoader::new();
        loader.insert("loop_entry.js".to_string(), loop_mod.to_string());
        vm_pre.module_state.loader = Some(Box::new(loader));
        kodra_vm::modules::eval_module_with_cache(&mut vm_pre, "loop_entry.js", &cache).unwrap();
        let fn_pre = vm_pre.eval("globalThis.__runLoop").unwrap();
        vm_pre.collect_garbage();
        let ckpt_pre = vm_pre.capture_request_checkpoint();
        vm_pre.hydrate_shared_jit();

        let epoch_before = vm_pre.proto_epoch;
        vm_pre
            .eval("globalThis.__DerivedItem.prototype.weight = function() { return 1000; };")
            .unwrap();
        assert_ne!(
            vm_pre.proto_epoch, epoch_before,
            "mutating hydrated class prototype before first instantiation must bump proto_epoch"
        );
        let got_mut = vm_pre
            .call_value(fn_pre, Value::UNDEFINED, &[Value::from_int(5)])
            .unwrap()
            .as_int()
            .unwrap();
        assert_ne!(
            got_mut, expected[5],
            "mutated DerivedItem.prototype.weight must override inlined shared loop fast path"
        );
        // Reference check with pure interpreter for the exact mutated value:
        ref_vm
            .eval("globalThis.__DerivedItem.prototype.weight = function() { return 1000; };")
            .unwrap();
        let exp_mut = ref_vm
            .call_value(ref_fn, Value::UNDEFINED, &[Value::from_int(5)])
            .unwrap()
            .as_int()
            .unwrap();
        ref_vm.restore_request_checkpoint(&ref_ckpt);
        assert_eq!(got_mut, exp_mut, "mutated prototype result must match interpreter");

        // After restore_request_checkpoint, shared code must recover clean checkpoint parity!
        vm_pre.restore_request_checkpoint(&ckpt_pre);
        let got_restored = vm_pre
            .call_value(fn_pre, Value::UNDEFINED, &[Value::from_int(5)])
            .unwrap()
            .as_int()
            .unwrap();
        assert_eq!(
            got_restored, expected[5],
            "post-restore shared Tier-2 Loop must match clean checkpoint oracle"
        );
    }

    // 8 threads x 4 VMs = 32 VMs with DIFFERENT post-checkpoint ShapeId noise before hydration,
    // single-VM prototype mutation isolation, and tight 4 MiB heap GC rescue!
    let barrier = Arc::new(Barrier::new(8));
    let mut handles = Vec::new();
    for tid in 0..8usize {
        let bar = Arc::clone(&barrier);
        let bimg = Arc::clone(&base_img);
        let c = Arc::clone(&cache);
        let p = Arc::clone(&pool);
        let exp = Arc::clone(&expected);
        let src = loop_mod.to_string();
        handles.push(std::thread::spawn(move || {
            let mut vms = Vec::new();
            for k in 0..4usize {
                let mut vm = Vm::from_base_image(&bimg);
                vm.jit_enabled = true;
                vm.set_jit_backend(Box::new(ApexBackend::with_shared_pool(Arc::clone(&p))));
                let mut loader = InMemoryModuleLoader::new();
                loader.insert("loop_entry.js".to_string(), src.clone());
                vm.module_state.loader = Some(Box::new(loader));
                kodra_vm::modules::eval_module_with_cache(&mut vm, "loop_entry.js", &c).unwrap();
                let fn_val = vm.eval("globalThis.__runLoop").unwrap();
                vm.collect_garbage();
                let ckpt = vm.capture_request_checkpoint();
                // Distinct post-checkpoint shapes per (tid, k) BEFORE hydrating!
                let noise = tid * 7 + k * 3 + 2;
                let mut script = String::new();
                for j in 0..noise {
                    script.push_str(&format!("({{ __lp_{tid}_{k}_{j}: {j}, __q_{j}: 1 }});"));
                }
                vm.eval(&script).unwrap();
                vm.hydrate_shared_jit();
                vms.push((vm, ckpt, fn_val));
            }
            bar.wait();

            for r in 0..16usize {
                for (k, (vm, ckpt, fn_val)) in vms.iter_mut().enumerate() {
                    let s = ((tid * 5 + r * 3 + k) % 16) as i32;
                    let got = vm
                        .call_value(*fn_val, Value::UNDEFINED, &[Value::from_int(s)])
                        .unwrap()
                        .as_int()
                        .unwrap();
                    assert_eq!(got, exp[s as usize], "loop tid={tid} k={k} r={r} diverged");
                    vm.restore_request_checkpoint(ckpt);
                }
            }

            // Mutate Object.prototype on 1 VM (tid=0, k=0) while sibling 31 VMs keep clean shared code!
            if tid == 0 {
                let (vm_mut, ckpt_mut, fn_mut) = &mut vms[0];
                vm_mut.eval("Object.prototype.__loopPoison = 777;").unwrap();
                let got_p = vm_mut
                    .call_value(*fn_mut, Value::UNDEFINED, &[Value::from_int(5)])
                    .unwrap()
                    .as_int()
                    .unwrap();
                assert_eq!(got_p, exp[5]);
                vm_mut.restore_request_checkpoint(ckpt_mut);
            }
            bar.wait();

            // Tight 4 MiB heap GC stress on shared Tier-2 Loop code!
            {
                let (vm_gc, ckpt_gc, fn_gc) = &mut vms[1];
                vm_gc.configure_sandbox(kodra_vm::SandboxConfig {
                    max_heap_bytes: Some(4 * 1024 * 1024),
                    ..kodra_vm::SandboxConfig::default()
                });
                for i in 0..12 {
                    let s = ((tid + i) % 16) as i32;
                    let got = vm_gc
                        .call_value(*fn_gc, Value::UNDEFINED, &[Value::from_int(s)])
                        .unwrap()
                        .as_int()
                        .unwrap();
                    assert_eq!(got, exp[s as usize]);
                }
                vm_gc.restore_request_checkpoint(ckpt_gc);
            }
        }));
    }
    for h in handles {
        h.join().expect("worker thread panicked");
    }

    let st_final = pool.stats();
    assert!(
        st_final.loop_pool.hydrated >= 32 * st_warm.loop_pool.entries,
        "expected instant Tier-2 Loop hydration across all 32 divergent-shape VMs, got {:?}",
        st_final.loop_pool
    );
    drop(pool);
}

/// Case B (L100-style): 48 DISTINCT entry modules sharing a common `BaseRuntimeImage` runtime
/// (simulating Convex `setup.js`) plus common `_chunks/shared_*.js` libraries.
/// Proves cross-entrypoint sharing via `base_snapshot_fp` (Tier-1/2/3) + `SharedBaselinePool`!
#[test]
fn shared_jit_pool_case_b_48_distinct_entrypoints_base_image_sharing() {
    let setup_runtime = r#"
function __rtJsonToVal(raw) {
  let acc = 0;
  for (let i = 0; i < raw.length; i++) {
    const it = raw[i];
    acc = (acc + ((it.qty * it.price) | 0) + (it.tag ? it.tag.length : 0)) | 0;
  }
  return acc;
}
function __rtInvoke(fn, payloadStr) {
  const arr = JSON.parse(payloadStr);
  const base = __rtJsonToVal(arr);
  return (fn(arr) ^ base) | 0;
}
globalThis.__rtInvoke = __rtInvoke;
"#;

    let mut base_vm = Vm::new();
    base_vm.jit_enabled = false;
    base_vm.eval(setup_runtime).unwrap();
    let base_img = Arc::new(base_vm.capture_base_image());
    let cache = Arc::new(CompiledModuleCache::from_base_image(&base_img));
    let pool = Arc::new(SharedJitCodePool::new());

    let shared_chunk = r#"
export function sharedScore(items) {
  let total = 0;
  for (let i = 0; i < items.length; i++) {
    const o = items[i];
    total = (total + o.qty * 13 + o.price) | 0;
  }
  return total;
}
"#;

    let payload = r#"[{"qty":2,"price":150,"tag":"alpha"},{"qty":5,"price":420,"tag":"beta"},{"qty":1,"price":99,"tag":"gamma"},{"qty":3,"price":210,"tag":"delta"}]"#;
    let mut ref_vm = Vm::from_base_image(&base_img);
    ref_vm.jit_enabled = false;

    let mut vms = Vec::with_capacity(48);
    let mut first_req_us = Vec::with_capacity(47);
    let (rwx_map_before, rwx_rss_before, _) = read_rwx_smaps_kib();

    for m in 0..48usize {
        let entry_src = format!(
            r#"
import {{ sharedScore }} from "./shared.js";
export function handler_{m}(items) {{
  return (sharedScore(items) + {m} * 17) | 0;
}}
globalThis.__handler = handler_{m};
"#
        );
        // Reference answer
        let exp = {
            let mut r = Vm::from_base_image(&base_img);
            r.jit_enabled = false;
            let mut loader = InMemoryModuleLoader::new();
            loader.insert("shared.js".to_string(), shared_chunk.to_string());
            loader.insert(format!("mod_{m}.js"), entry_src.clone());
            r.module_state.loader = Some(Box::new(loader));
            kodra_vm::modules::eval_module_with_cache(&mut r, &format!("mod_{m}.js"), &cache).unwrap();
            let inv = r.eval("globalThis.__rtInvoke").unwrap();
            let h = r.eval("globalThis.__handler").unwrap();
            let p_str = r.alloc_string_val(payload);
            r.call_value(inv, Value::UNDEFINED, &[h, p_str])
                .unwrap()
                .as_int()
                .unwrap()
        };

        let mut vm = Vm::from_base_image(&base_img);
        vm.jit_enabled = true;
        vm.set_jit_backend(Box::new(ApexBackend::with_shared_pool(Arc::clone(&pool))));
        let mut loader = InMemoryModuleLoader::new();
        loader.insert("shared.js".to_string(), shared_chunk.to_string());
        loader.insert(format!("mod_{m}.js"), entry_src);
        vm.module_state.loader = Some(Box::new(loader));
        kodra_vm::modules::eval_module_with_cache(&mut vm, &format!("mod_{m}.js"), &cache).unwrap();
        let inv = vm.eval("globalThis.__rtInvoke").unwrap();
        let h = vm.eval("globalThis.__handler").unwrap();
        vm.collect_garbage();
        let ckpt = vm.capture_request_checkpoint();
        vm.hydrate_shared_jit();

        let reps = if m == 0 { 60 } else { 5 };
        for rep in 0..reps {
            let t0 = Instant::now();
            let p_str = vm.alloc_string_val(payload);
            let got = vm
                .call_value(inv, Value::UNDEFINED, &[h, p_str])
                .unwrap()
                .as_int()
                .unwrap();
            let us = t0.elapsed().as_micros() as u64;
            vm.restore_request_checkpoint(&ckpt);
            assert_eq!(got, exp, "Case B mod_{m} rep={rep} diverged");
            if m > 0 && rep == 0 {
                first_req_us.push(us);
            }
        }
        vms.push(vm);
    }

    let (rwx_map_after, rwx_rss_after, _) = read_rwx_smaps_kib();
    first_req_us.sort_unstable();
    let st = pool.stats();
    eprintln!(
        "[CASE B 48 DISTINCT MODULES] 1st req p50={}µs p95={}µs | RWX delta map={:.2} MiB rss={:.2} MiB | base(entries={}, hyd={}) loop(entries={}, hyd={}) turbo(entries={}, hyd={})",
        percentile(&first_req_us, 0.50),
        percentile(&first_req_us, 0.95),
        rwx_map_after.saturating_sub(rwx_map_before) as f64 / 1024.0,
        rwx_rss_after.saturating_sub(rwx_rss_before) as f64 / 1024.0,
        st.baseline.entries,
        st.baseline.hydrated,
        st.loop_pool.entries,
        st.loop_pool.hydrated,
        st.turbo.entries,
        st.turbo.hydrated,
    );
    // All 47 distinct modules MUST hydrate `setup_runtime` (`__rtJsonToVal`, `__rtInvoke`) AND
    // `shared.js` (`sharedScore`) directly from the shared pool!
    assert!(
        st.baseline.hydrated + st.loop_pool.hydrated + st.turbo.hydrated >= 47 * 2,
        "expected cross-entrypoint hydration of BaseRuntimeImage + shared.js chunks across 47 distinct modules, got {:?}",
        st
    );
    assert!(
        st.loop_pool.hydrated + st.turbo.hydrated >= 47,
        "expected BaseRuntimeImage Tier-2/Tier-3 cross-entrypoint hydration across 47 distinct modules, got {:?}",
        st
    );
    drop(vms);
    drop(pool);
}
