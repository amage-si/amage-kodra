//! Permanent "Positive Memory Ceiling & Accounting Divergence" regression test suite
//! across Interpreter (`jit_enabled = false`) and full tiered JIT (`ApexBackend`).
//!
//! Covers:
//! 1. Nested JIT loops (`jit_depth >= 2` and mixed `async -> JIT -> Interp -> JIT`) under
//!    64 MiB and 16 MiB memory caps, verifying bit-exact JIT/Interpreter parity and bounded GC.
//! 2. `async` + `Array.map` + closures (`has_captured_locals == true`) + `for..of` under
//!    memory caps, including live captured-local mutations and `try/catch/finally` exception
//!    propagation across multi-frame GC unwind boundaries.
//! 3. Inventory-sync-style 5-Unicode-regex client & fleet vehicle normalization (1,516 clients
//!    plus a 250-vehicle fleet client inside `Array.map`) under 64 MiB and 16 MiB caps.
//! 4. Spatial-routing-style 5,571-city spatial grid index + `withOrderCity` +
//!    `buildStops` (customers & cities with `nearestHub`) over 1,000 orders inside an
//!    `async` handler under 64 MiB and 16 MiB caps (plus `RequestCheckpoint` reuse).
//! 5. Honest OOM controls proving genuinely retained live allocations inside nested JIT,
//!    captured-local JIT, async->JIT, and distinct compiled regexps STILL deterministically
//!    terminate with `TerminationReason::OutOfMemory` without infinite unwind/deopt loops.

use kodra_apex::ApexBackend;
use kodra_vm::{SandboxConfig, TerminationReason, Vm};

const MIB: usize = 1024 * 1024;

fn make_sandboxed_vm(jit: bool, max_heap_mb: usize, timeout_ms: Option<u64>) -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = jit;
    if jit {
        vm.set_jit_backend(Box::new(ApexBackend::new()));
    }
    let mut cfg = SandboxConfig::default();
    cfg.max_heap_bytes = Some(max_heap_mb * MIB);
    cfg.timeout_ms = timeout_ms;
    vm.configure_sandbox(cfg);
    vm
}

fn eval_and_drain(vm: &mut Vm, script: &str) -> Result<String, String> {
    let val = vm.eval(script).map_err(|e| e.message)?;
    vm.drain_microtasks();
    if let Some(reason) = vm.termination_reason() {
        return Err(reason.message());
    }
    Ok(vm.val_to_rust_string(val))
}

#[test]
fn nested_jit_loops_and_mixed_async_depth_survive_tight_caps_with_parity() {
    let script = r#"
        function leafAlloc(n, tag) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                const obj = { a: i, b: tag + "_" + i + "_payload_0123456789abcdef", c: [i, i + 1, i + 2] };
                s += obj.b.length;
            }
            return s;
        }
        function midLayer(rounds, n) {
            let total = 0;
            for (let r = 0; r < rounds; r++) {
                total += leafAlloc(n, "row" + r);
            }
            return total;
        }
        async function asyncEntry(rounds, n) {
            await Promise.resolve(1);
            return midLayer(rounds, n);
        }

        globalThis.__out = null;
        (async () => {
            // Warm all tiers so asyncEntry (jit_depth=1) -> midLayer (2) -> leafAlloc (3) run hot.
            for (let w = 0; w < 20; w++) {
                await asyncEntry(1, 10);
            }
            const syncRes = midLayer(2, 60000);
            const asyncRes = await asyncEntry(2, 60000);
            globalThis.__out = syncRes + ":" + asyncRes;
        })();
    "#;

    let mut expected: Option<String> = None;
    for cap_mb in [64usize, 16usize] {
        for jit in [false, true] {
            let mut vm = make_sandboxed_vm(jit, cap_mb, Some(15_000));
            let res = eval_and_drain(&mut vm, script);
            assert!(
                res.is_ok(),
                "cap_mb={cap_mb} jit={jit} failed: {:?} (term={:?}, alloc={}, peak={}, gc={})",
                res.err(),
                vm.termination_reason(),
                vm.heap.allocated_bytes,
                vm.heap.peak_allocated_bytes,
                vm.heap.total_gc_runs,
            );
            assert_eq!(vm.jit_depth, 0, "jit_depth leaked");
            assert!(vm.termination_reason().is_none());
            let v = vm.eval("globalThis.__out").unwrap();
            let out = vm.val_to_rust_string(v);
            assert!(
                out.contains(':') && !out.starts_with("null"),
                "cap_mb={cap_mb} jit={jit} async result missing: {out}"
            );
            if let Some(ref exp) = expected {
                assert_eq!(&out, exp, "JIT/Interp divergence at cap_mb={cap_mb}");
            } else {
                expected = Some(out);
            }
            if cap_mb == 16 {
                assert!(
                    vm.heap.total_gc_runs >= 2,
                    "cap_mb=16 jit={jit} expected rescue GCs, got {}",
                    vm.heap.total_gc_runs
                );
            }
        }
    }
}

#[test]
fn captured_locals_for_of_array_map_and_exception_across_gc_unwind() {
    let script = r#"
        function runCapturedWork(rounds) {
            let counter = 0;
            let prefix = "PFX";
            const bumpAndFormat = (x) => {
                counter += 1;
                return prefix + "_" + counter + "_" + x;
            };
            let total = 0;
            const items = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
            for (let i = 0; i < rounds; i++) {
                if (i === Math.floor(rounds / 2)) {
                    prefix = "MID";
                }
                const arr = [];
                for (const k of items) {
                    arr.push(bumpAndFormat(i * 10 + k));
                }
                total += arr.join(",").length;
            }
            return counter + ":" + total + ":" + prefix;
        }

        function throwAfterChurn(n) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                const o = { k: "churn_" + i + "_0123456789abcdef" };
                s += o.k.length;
            }
            throw new Error("boom:" + s);
        }

        function midCatcher(n) {
            let finallyRan = 0;
            let caught = "";
            try {
                throwAfterChurn(n);
            } catch (e) {
                caught = e.message;
            } finally {
                finallyRan = 1;
            }
            return caught + "|fin=" + finallyRan;
        }

        async function asyncWrapper(n) {
            await Promise.resolve();
            const mapped = [1, 2].map((m) => runCapturedWork(m === 1 ? 200 : 300));
            const cap = runCapturedWork(n);
            const exc = midCatcher(45000);
            return mapped.join(";") + "|" + cap + "|" + exc;
        }

        globalThis.__res = null;
        (async () => {
            for (let w = 0; w < 15; w++) {
                runCapturedWork(5);
                midCatcher(10);
            }
            globalThis.__res = await asyncWrapper(14000);
        })();
    "#;

    let mut expected: Option<String> = None;
    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 16, Some(15_000));
        let res = eval_and_drain(&mut vm, script);
        assert!(
            res.is_ok(),
            "jit={jit} failed: {:?} (term={:?}, gc={})",
            res.err(),
            vm.termination_reason(),
            vm.heap.total_gc_runs
        );
        assert_eq!(vm.jit_depth, 0);
        let v = vm.eval("globalThis.__res").unwrap();
        let out = vm.val_to_rust_string(v);
        assert!(out.contains("|fin=1"), "finally did not run: {out}");
        assert!(out.contains(":MID|boom:"), "captured mutation or catch lost: {out}");
        if let Some(ref exp) = expected {
            assert_eq!(&out, exp, "JIT/Interp divergence");
        } else {
            expected = Some(out);
        }
    }
}

#[test]
fn inventory_sync_five_unicode_regex_clients_and_fleet_under_64mb_and_16mb() {
    let script = r#"
        const MAX_PRODUCT_SEARCH_TOKENS = 512;
        const MAX_PRODUCT_SEARCH_TEXT_LENGTH = 32000;

        function stringOrNull(value) {
            if (typeof value !== "string") return null;
            const trimmed = value.trim();
            return trimmed.length > 0 ? trimmed : null;
        }
        function foldSearchText(value) {
            return value.normalize("NFD").replace(/\p{M}/gu, "").toUpperCase();
        }
        function compactSearchText(value) {
            return foldSearchText(value).replace(/[^\p{L}\p{N}]/gu, "");
        }
        function addSearchSuffixes(value, add) {
            if (value.length < 3 || value.length > 64) return;
            for (let index = 1; index <= value.length - 2; index += 1) add(value.slice(index));
        }
        function buildProductSearchText(textValues, codeValues) {
            const tokens = [];
            const seen = new Set();
            let length = 0;
            const add = (value) => {
                const token = stringOrNull(value)?.normalize("NFKC").toUpperCase();
                if (!token || seen.has(token) || tokens.length >= MAX_PRODUCT_SEARCH_TOKENS) return;
                const additionalLength = token.length + (tokens.length > 0 ? 1 : 0);
                if (length + additionalLength > MAX_PRODUCT_SEARCH_TEXT_LENGTH) return;
                seen.add(token);
                tokens.push(token);
                length += additionalLength;
            };
            const normalizedTextValues = textValues
                .map((v) => stringOrNull(v)?.normalize("NFKC").toUpperCase() ?? null)
                .filter((v) => v !== null);
            const normalizedCodeValues = codeValues
                .map((v) => stringOrNull(v)?.normalize("NFKC").toUpperCase() ?? null)
                .filter((v) => v !== null);
            for (const value of normalizedTextValues) {
                add(value);
                add(foldSearchText(value));
                for (const w of value.split(/\s+/u)) {
                    if (w.length >= 2) add(w);
                }
            }
            for (const value of normalizedCodeValues) {
                add(value);
                add(foldSearchText(value));
                add(compactSearchText(value));
                for (const part of value.match(/[\p{L}]+|\p{N}+/gu) ?? []) add(part);
            }
            for (const value of normalizedCodeValues) {
                for (const variant of new Set([compactSearchText(value), ...(value.match(/[\p{L}\p{N}]+/gu) ?? [])])) {
                    addSearchSuffixes(variant, add);
                }
            }
            for (const value of normalizedTextValues) {
                for (const word of foldSearchText(value).match(/[\p{L}\p{N}]+/gu) ?? []) {
                    addSearchSuffixes(word, add);
                }
            }
            return tokens.join(" ");
        }

        function normalizeClient(record) {
            const vehicles = record.veiculos.map((v) => ({
                id: String(v.id),
                plate: v.placa,
                searchText: buildProductSearchText(
                    [v.marca, v.descricao, v.cor],
                    [String(v.id), v.placa, v.renavam, v.chassi]
                ),
            }));
            const searchText = buildProductSearchText(
                [
                    record.nomeFantasia,
                    record.razaoSocial,
                    record.email,
                    ...record.enderecos.flatMap((a) => [a.street, a.city, a.state]),
                    ...vehicles.flatMap((v) => [v.plate]),
                ],
                [String(record.id), record.cnpj, ...record.enderecos.map((a) => a.cep)]
            );
            return { id: String(record.id), searchText, vehicles };
        }

        function makeClient(i, nVeh) {
            const veiculos = [];
            for (let v = 0; v < nVeh; v++) {
                veiculos.push({
                    id: i * 1000 + v,
                    placa: "ABC" + ((1000 + i + v) % 9999),
                    marca: v % 2 === 0 ? "SCANIA" : "VOLVO",
                    descricao: "CAMINHÃO TRUCADO HIDRÁULICO R450 " + v,
                    cor: "BRANCO PEROLIZADO",
                    renavam: "00123456" + (i * 1000 + v),
                    chassi: "9BSR4X200L" + (100000 + i * 1000 + v),
                });
            }
            return {
                id: 10000 + i,
                nomeFantasia: "Acme Freight Branch " + i,
                razaoSocial: "ACME FREIGHT LOGISTICS LLC " + i,
                cnpj: "12.345.678/0001-" + String(i % 90 + 10),
                email: "contact" + i + "@example.test",
                enderecos: [
                    { street: "West Main Avenue km " + (i % 300), city: "Sample City Zero", state: "State Alpha", cep: "99025-" + String(100 + i % 899) }
                ],
                veiculos,
            };
        }

        async function applySyncClients(total) {
            await Promise.resolve();
            let totalChars = 0;
            // Includes 1,516 regular clients plus 1 large 250-vehicle fleet client inside Array.map.
            for (let i = 0; i < total; i++) {
                const nVeh = i === total - 1 ? 250 : (i % 4 === 0 ? 3 : 1);
                const c = normalizeClient(makeClient(i, nVeh));
                totalChars += c.searchText.length;
                for (const v of c.vehicles) totalChars += v.searchText.length;
                if ((i & 127) === 127) await Promise.resolve();
            }
            return totalChars;
        }

        globalThis.__invSyncOut = null;
        applySyncClients(1516).then((n) => { globalThis.__invSyncOut = String(n); });
    "#;

    let mut expected: Option<String> = None;
    for cap_mb in [64usize, 16usize] {
        for jit in [false, true] {
            let mut vm = make_sandboxed_vm(jit, cap_mb, Some(30_000));
            let res = eval_and_drain(&mut vm, script);
            assert!(
                res.is_ok(),
                "inventory_sync cap_mb={cap_mb} jit={jit} failed: {:?} (term={:?}, gc={})",
                res.err(),
                vm.termination_reason(),
                vm.heap.total_gc_runs
            );
            assert_eq!(vm.jit_depth, 0);
            let v = vm.eval("globalThis.__invSyncOut").unwrap();
            let out = vm.val_to_rust_string(v);
            let parsed: usize = out.parse().expect("numeric inventory_sync totalChars");
            assert!(parsed > 1_000_000, "unexpected inventory_sync char total: {parsed}");
            if let Some(ref exp) = expected {
                assert_eq!(&out, exp, "inventory_sync JIT/Interp divergence at cap_mb={cap_mb}");
            } else {
                expected = Some(out);
            }
        }
    }
}

#[test]
fn spatial_routing_5571_cities_and_1000_orders_async_under_64mb_and_16mb() {
    let setup = r#"
        const CITIES = [];
        for (let i = 0; i < 5571; i++) {
            const lat = -33.0 + (i % 380) * 0.095;
            const lon = -72.0 + Math.floor(i / 380) * 2.4;
            const region = i % 2 === 0 ? "R1" : "R2";
            CITIES.push([4300000 + i, lat, lon, "City São José #" + i + " Áéî", region]);
        }
        CITIES[0] = [4314100, -28.2628, -52.4067, "Sample City Zero", "R1"];

        function rad(g) { return g * Math.PI / 180; }
        function distanceKm(a, b) {
            const dLat = rad(b.lat - a.lat);
            const dLon = rad(b.lon - a.lon);
            const s1 = Math.sin(dLat / 2);
            const s2 = Math.sin(dLon / 2);
            const h = s1 * s1 + Math.cos(rad(a.lat)) * Math.cos(rad(b.lat)) * s2 * s2;
            return 2 * 6371 * Math.asin(Math.min(1, Math.sqrt(h)));
        }
        function gridCell(lat, lon) { return `${Math.floor(lat)}:${Math.floor(lon)}`; }
        function normalizeCityName(name) {
            return name.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toUpperCase().replace(/[^A-Z0-9]/g, "");
        }
        function buildIndex() {
            const byCode = new Map();
            const byCell = new Map();
            for (const [code, lat, lon, name, region] of CITIES) {
                const m = { code, lat, lon, name, region };
                byCode.set(code, m);
                const k = gridCell(lat, lon);
                const list = byCell.get(k);
                if (list) list.push(m); else byCell.set(k, [m]);
            }
            return { byCode, byCell };
        }
        let indexCache;
        function cityIndex() {
            indexCache ??= buildIndex();
            return indexCache;
        }
        const byNameCache = new WeakMap();
        function byName(index) {
            let m = byNameCache.get(index);
            if (!m) {
                m = new Map();
                for (const city of index.byCode.values()) {
                    m.set(`${normalizeCityName(city.name)}:${city.region}`, city);
                }
                byNameCache.set(index, m);
            }
            return m;
        }
        function matchCity(name, region, index) {
            const r = region?.trim().toUpperCase();
            if (!name?.trim() || !r) return undefined;
            return byName(index).get(`${normalizeCityName(name)}:${r}`);
        }
        function nearestHub(p, index) {
            const la = Math.floor(p.lat);
            const lo = Math.floor(p.lon);
            let best;
            for (let r = 0; r <= 40; r++) {
                for (let i = -r; i <= r; i++) {
                    for (let j = -r; j <= r; j++) {
                        if (Math.max(Math.abs(i), Math.abs(j)) !== r) continue;
                        for (const m of index.byCell.get(`${la + i}:${lo + j}`) ?? []) {
                            const km = distanceKm(p, m);
                            if (!best || km < best.km) best = { city: m, km };
                        }
                    }
                }
                if (best && best.km <= r * 90) break;
            }
            return best;
        }
        function pointIssue(point, index) {
            const hub = index.byCode.get(point.code);
            if (!hub) return undefined;
            const p = { lat: point.lat, lon: point.lon };
            const km = distanceKm(p, hub);
            if (km <= 30) return undefined;
            const near = nearestHub(p, index);
            if (!near || near.city.code === hub.code || near.km >= km) return undefined;
            return { type: "outside_city", nearestCity: near.city.name };
        }
        function withOrderCity(points, orders, index) {
            const orderById = new Map(orders.map((p) => [p.txId, p]));
            return points.map((point) => {
                const order = orderById.get(point.txId);
                const code = matchCity(order?.city, order?.region, index)?.code ?? point.code;
                return code === point.code ? point : { ...point, code };
            });
        }
        function orderPoint(p, index) {
            const c = p.profile;
            const hub = index.byCode.get(c.code);
            const issue = pointIssue(c, index);
            if (issue && hub) return { lat: hub.lat, lon: hub.lon, source: "city", code: hub.code };
            return { lat: c.lat, lon: c.lon, source: "profile", code: hub?.code };
        }
        function buildStops(orders, layer, index) {
            const groups = new Map();
            for (const p of orders) {
                const pt = orderPoint(p, index);
                const key = layer === "customers"
                    ? `p:${pt.lat.toFixed(4)},${pt.lon.toFixed(4)}`
                    : `c:${pt.code}`;
                let g = groups.get(key);
                if (!g) { g = { key, count: 0, amount: 0 }; groups.set(key, g); }
                g.count += 1;
                g.amount += p.amountCents;
            }
            return groups.size;
        }
        function makeOrders(n) {
            const orders = [];
            const points = [];
            for (let i = 0; i < n; i++) {
                // Coordinates ~35 km from Sample City Zero to exercise nearestHub ring search.
                const lat = -28.0 - (i % 33) / 500;
                const lon = -52.0 - (i % 23) / 500;
                orders.push({ txId: i + 1, city: "Sample City Zero", region: "R1", amountCents: 12000 });
                points.push({ txId: i + 1, lat, lon, code: 4314100 });
            }
            return { orders, points };
        }
        async function loadStops(n) {
            await Promise.resolve();
            const { orders, points } = makeOrders(n);
            const index = cityIndex();
            const pointById = new Map(withOrderCity(points, orders, index).map((p) => [p.txId, p]));
            const entries = [];
            for (const p of orders) {
                const pt = pointById.get(p.txId);
                entries.push({ ...p, profile: pt });
            }
            const c1 = buildStops(entries, "customers", index);
            const c2 = buildStops(entries, "cities", index);
            return c1 + ":" + c2;
        }
        async function truckSummaries(n) {
            await Promise.resolve();
            const { orders, points } = makeOrders(n);
            const index = cityIndex();
            const pointById = new Map(withOrderCity(points, orders, index).map((p) => [p.txId, p]));
            let outside = 0;
            for (const p of orders) {
                const pt = pointById.get(p.txId);
                const issue = pointIssue(pt, index);
                if (issue) outside += 1;
            }
            return `${orders.length}:${outside}`;
        }
    "#;

    let run_all = r#"
        globalThis.__spatialOut = null;
        (async () => {
            const out = [];
            for (const n of [1, 2, 5, 10, 100, 300, 600, 1000]) {
                out.push(n + "=" + (await loadStops(n)) + "/" + (await truckSummaries(n)));
            }
            globalThis.__spatialOut = out.join(",");
        })();
    "#;

    let mut expected: Option<String> = None;
    for cap_mb in [64usize, 16usize] {
        for jit in [false, true] {
            let mut vm = make_sandboxed_vm(jit, cap_mb, Some(30_000));
            vm.eval(setup).expect("setup");
            let ckpt = vm.capture_request_checkpoint();

            for req in 0..2 {
                if req > 0 {
                    vm.restore_request_checkpoint(&ckpt);
                }
                let res = eval_and_drain(&mut vm, run_all);
                assert!(
                    res.is_ok(),
                    "spatial_routing cap_mb={cap_mb} jit={jit} req={req} failed: {:?} (term={:?}, gc={})",
                    res.err(),
                    vm.termination_reason(),
                    vm.heap.total_gc_runs
                );
                assert_eq!(vm.jit_depth, 0);
                let v = vm.eval("globalThis.__spatialOut").unwrap();
                let out = vm.val_to_rust_string(v);
                assert!(out.contains("1000="), "incomplete output: {out}");
                if let Some(ref exp) = expected {
                    assert_eq!(&out, exp, "spatial_routing JIT/Interp divergence at cap_mb={cap_mb} req={req}");
                } else {
                    expected = Some(out);
                }
            }
        }
    }
}

#[test]
fn honest_oom_controls_still_terminate_deterministically_without_infinite_unwind() {
    let cases: [(&str, usize, &str); 4] = [
        (
            "nested_jit_live_leak",
            16,
            r#"
            function innerLeak(arr, n) {
                for (let i = 0; i < n; i++) {
                    arr.push({ idx: i, s: "LEAK_" + i + "_0123456789abcdef0123456789abcdef" });
                }
                return arr.length;
            }
            function outerLeak(rounds, n) {
                const kept = [];
                for (let r = 0; r < rounds; r++) innerLeak(kept, n);
                return kept.length;
            }
            for (let w = 0; w < 20; w++) outerLeak(1, 5);
            outerLeak(200, 2000)
            "#,
        ),
        (
            "captured_locals_live_leak",
            16,
            r#"
            function leakCaptured(n) {
                let tag = "KEEP";
                const make = (i) => ({ tag, i, data: tag + "_" + i + "_0123456789abcdef0123456789abcdef" });
                const kept = [];
                for (let i = 0; i < n; i++) kept.push(make(i));
                return kept.length;
            }
            for (let w = 0; w < 20; w++) leakCaptured(5);
            leakCaptured(200000)
            "#,
        ),
        (
            "async_nested_jit_live_leak",
            16,
            r#"
            function leakSync(n) {
                const kept = [];
                for (let i = 0; i < n; i++) {
                    kept.push({ i, payload: "ASYNC_LEAK_" + i + "_0123456789abcdef0123456789" });
                }
                return kept.length;
            }
            async function asyncLeak(n) {
                await Promise.resolve();
                return leakSync(n);
            }
            (async () => {
                for (let w = 0; w < 15; w++) await asyncLeak(5);
                await asyncLeak(250000);
            })();
            "#,
        ),
        (
            "distinct_unicode_regexps_live_leak",
            8,
            r#"
            const kept = [];
            for (let i = 0; i < 12000; i++) {
                const re = new RegExp("(?:u_tok_" + i + "_[\\p{L}]+|u_num_" + i + "_\\p{N}+)", "gu");
                re.test("u_tok_" + i + "_abc");
                kept.push(re);
            }
            kept.length
            "#,
        ),
    ];

    for (name, cap_mb, script) in cases {
        for jit in [false, true] {
            let mut vm = make_sandboxed_vm(jit, cap_mb, Some(5_000));
            let t0 = std::time::Instant::now();
            let res = eval_and_drain(&mut vm, script);
            let elapsed = t0.elapsed();
            assert!(
                res.is_err(),
                "honest OOM control '{name}' jit={jit} MUST fail with OOM (alloc={}, peak={})",
                vm.heap.allocated_bytes,
                vm.heap.peak_allocated_bytes
            );
            assert!(
                matches!(
                    vm.termination_reason(),
                    Some(TerminationReason::OutOfMemory { .. })
                ),
                "honest OOM control '{name}' jit={jit} expected OutOfMemory, got {:?} (elapsed={elapsed:?})",
                vm.termination_reason()
            );
            assert_eq!(vm.jit_depth, 0, "jit_depth leaked after OOM in '{name}'");
            assert!(
                elapsed.as_secs() < 4,
                "honest OOM control '{name}' jit={jit} took too long ({elapsed:?}) — possible unwind loop!"
            );
        }
    }
}

fn assert_vm_unwind_state_clean(vm: &Vm, ctx: &str) {
    let (
        jit_depth,
        native_depth,
        unwind_stack_len,
        vm_jit_entries,
        safe_depth,
        barrier,
        gc_unwinding,
        bailout_call_dst,
        gen_call_dst,
    ) = vm.debug_gc_unwind_state();
    assert_eq!(jit_depth, 0, "{ctx}: jit_depth leaked");
    assert_eq!(native_depth, 0, "{ctx}: native_depth leaked");
    assert_eq!(
        unwind_stack_len, 0,
        "{ctx}: gc_unwind_stack leaked ({unwind_stack_len} entries)"
    );
    assert_eq!(
        vm_jit_entries, 0,
        "{ctx}: gc_unwind_vm_jit_entries leaked"
    );
    assert_eq!(safe_depth, 0, "{ctx}: gc_unwind_safe_depth leaked");
    assert_eq!(barrier, 0, "{ctx}: gc_unwind_barrier leaked");
    assert!(!gc_unwinding, "{ctx}: gc_unwinding stayed true");
    assert_eq!(
        bailout_call_dst,
        u16::MAX,
        "{ctx}: gc_bailout_call_dst leaked"
    );
    assert_eq!(
        gen_call_dst,
        u16::MAX,
        "{ctx}: gc_unwind_gen_call_dst leaked"
    );
    assert!(
        vm.can_collect_garbage(),
        "{ctx}: can_collect_garbage() must be true at quiescent top-level"
    );
}

#[test]
fn redteam_01_gc_root_integrity_30_unwinds_full_live_graph_parity() {
    // Rich live graph containing every major heap object kind, held across locals, stack temps,
    // mutable open/closed upvalues, jit_depth = 1, 2, 4, 8, async/await, function* generators,
    // try/catch/finally, and for..of iterators while forcing 30+ rescue-GC unwinds under 8 MiB.
    let script = r#"
        const SYM_A = Symbol("symA");
        const SYM_B = Symbol("symB");

        function buildLiveGraph(seed) {
            let capturedCounter = seed * 10;
            let capturedText = "init_" + seed;
            const nested = {
                a: seed + 1,
                b: seed + 2,
                c: seed + 3,
                d: seed + 4,
                e: seed + 5,
                f: seed + 6,
                // Overflow properties (> 6 inline slots)
                g: "ov_" + seed,
                h: { deep: [seed, seed * 2, seed * 3], tag: "deep_" + seed },
                [SYM_A]: seed + 77,
                [SYM_B]: "sb_" + seed,
            };
            const dense = [];
            for (let i = 0; i < 64; i++) dense.push((i * 7 + seed) | 0);
            const sparse = [];
            sparse[0] = seed + 11;
            sparse[4096] = "far_" + seed;
            const map = new Map();
            const set = new Set();
            for (let i = 0; i < 32; i++) {
                map.set("k_" + i, { v: i * 3 + seed, label: "m_" + i });
                set.add("s_" + (i + seed));
            }
            const u8 = new Uint8Array(64);
            const i32 = new Int32Array(16);
            const f64 = new Float64Array(8);
            for (let i = 0; i < 64; i++) u8[i] = (i * 5 + seed) & 255;
            for (let i = 0; i < 16; i++) i32[i] = (i * 1000 - seed * 13) | 0;
            for (let i = 0; i < 8; i++) f64[i] = i * 1.25 + seed;
            const big = 123456789012345678901234567890123456789n + BigInt(seed);
            const re = /tok_(\d+)/g;
            re.exec("xx tok_123 yy tok_456"); // advance lastIndex!
            const resolvedProm = Promise.resolve(seed * 99 + 1);
            const bump = (dx, suffix) => {
                capturedCounter += dx;
                capturedText = capturedText.slice(0, 12) + ":" + suffix;
                return capturedCounter;
            };
            const readCap = () => capturedCounter + "|" + capturedText;
            return {
                nested, dense, sparse, map, set, u8, i32, f64, big, re, resolvedProm,
                bump, readCap,
            };
        }

        function checksumGraph(g) {
            let h = 0;
            h = (h * 31 + g.nested.a + g.nested.b + g.nested.c + g.nested.d + g.nested.e + g.nested.f) | 0;
            h = (h * 31 + g.nested.g.length + g.nested.h.deep[2] + g.nested[SYM_A] + g.nested[SYM_B].length) | 0;
            for (let i = 0; i < g.dense.length; i++) h = (h * 31 + g.dense[i]) | 0;
            h = (h * 31 + g.sparse[0] + g.sparse[4096].length) | 0;
            for (const [k, v] of g.map) h = (h * 31 + k.length + v.v + v.label.length) | 0;
            for (const s of g.set) h = (h * 31 + s.length) | 0;
            for (let i = 0; i < g.u8.length; i++) h = (h * 31 + g.u8[i]) | 0;
            for (let i = 0; i < g.i32.length; i++) h = (h * 31 + g.i32[i]) | 0;
            for (let i = 0; i < g.f64.length; i++) h = (h * 31 + Math.trunc(g.f64[i] * 4)) | 0;
            const m2 = g.re.exec("xx tok_123 yy tok_456");
            const rePart = (m2 ? m2[1] : "none") + ":" + g.re.lastIndex;
            g.re.lastIndex = 10; // keep deterministic for repeated checksums
            return h + "|" + g.big.toString() + "|" + rePart + "|" + g.readCap();
        }

        function churnLeaf(n, tag, graph, capBump) {
            let localKeep = "KEEP_" + tag + "_" + n;
            let s = 0;
            for (let i = 0; i < n; i++) {
                const dead = {
                    i,
                    p: tag + "_" + i + "_0123456789abcdef0123456789abcdef0123456789abcdef",
                    arr: [i, i + 1, i + 2, i + 3],
                };
                s = (s + dead.p.length + (dead.arr[3] & 7)) | 0;
            }
            if (capBump) graph.bump(1, tag);
            return (s + localKeep.length) | 0;
        }

        function recurseDepth(depth, n, graph) {
            let localVal = depth * 17 + 3;
            let mutLocal = depth;
            const touch = () => { mutLocal += 1; return mutLocal; };
            let r = 0;
            try {
                if (depth <= 1) {
                    r = churnLeaf(n, "d" + depth, graph, true);
                } else {
                    const tmp = { d: depth, keep: "frame_" + depth };
                    r = (recurseDepth(depth - 1, n, graph) + tmp.keep.length + localVal + touch()) | 0;
                }
            } finally {
                r = (r + mutLocal) | 0;
            }
            return r;
        }

        function* genWorker(rounds, n, graph) {
            let acc = 0;
            for (let i = 0; i < rounds; i++) {
                acc = (acc + recurseDepth(4, n, graph)) | 0;
                yield acc;
            }
            return acc;
        }

        async function asyncDriver(graph) {
            await Promise.resolve();
            let sum = 0;
            // Warm all JIT tiers before stress waves.
            for (let w = 0; w < 25; w++) {
                sum = (sum + recurseDepth(2, 4, graph)) | 0;
            }
            // Depth 1, 2, 4, 8 waves forcing 30+ GC unwinds under 8 MiB cap!
            for (const d of [1, 2, 4, 8]) {
                for (let wave = 0; wave < 4; wave++) {
                    sum = (sum + recurseDepth(d, 16000, graph)) | 0;
                }
            }
            // for..of over Array and Set holding live iterator across GC unwinds
            const iterArr = [10, 20, 30, 40];
            for (const item of iterArr) {
                sum = (sum + churnLeaf(14000, "arr_" + item, graph, true) + item) | 0;
            }
            const iterSet = new Set(["aa", "bb", "cc", "dd"]);
            for (const s of iterSet) {
                sum = (sum + churnLeaf(14000, "set_" + s, graph, true) + s.length) | 0;
            }
            // Generator + for..of across deep unwinds
            for (const y of genWorker(4, 14000, graph)) {
                sum = (sum + y) | 0;
            }
            const pval = await graph.resolvedProm;
            return sum + "|" + pval + "|" + checksumGraph(graph);
        }

        globalThis.__rt01 = null;
        (async () => {
            const graph = buildLiveGraph(7);
            globalThis.__rt01 = await asyncDriver(graph);
        })();
    "#;

    let mut expected: Option<String> = None;
    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 8, Some(30_000));
        let res = eval_and_drain(&mut vm, script);
        assert!(
            res.is_ok(),
            "redteam_01 jit={jit} failed: {:?} (term={:?}, alloc={}, peak={}, gc={})",
            res.err(),
            vm.termination_reason(),
            vm.heap.allocated_bytes,
            vm.heap.peak_allocated_bytes,
            vm.heap.total_gc_runs
        );
        assert_vm_unwind_state_clean(&vm, if jit { "rt01_jit" } else { "rt01_interp" });
        let v = vm.eval("globalThis.__rt01").unwrap();
        let out = vm.val_to_rust_string(v);
        if jit {
            assert!(
                vm.heap.total_gc_runs >= 30,
                "redteam_01 jit must force >= 30 rescue GCs under 8 MiB cap, got {}",
                vm.heap.total_gc_runs
            );
            assert_eq!(
                Some(out),
                expected,
                "redteam_01 GC root corruption / JIT-vs-Interp divergence!"
            );
        } else {
            expected = Some(out);
        }
    }
}

#[test]
fn redteam_02_adversarial_unwind_boundaries_try_rest_getters_proxy_spread_eval_class_with() {
    // Targets every boundary bug uncovered during red-team auditing:
    // - BUG #1: async non-GC bailout (Op::PushHandler) while gc_requested >= 2
    // - BUG #2: VirtualObjKeys (Object.keys(obj)) live across allocating call unwind
    // - BUG #4: Re-entrant generator call during unwind must throw TypeError
    // - BUG #5: BoundFn wrapping gen.next, JS closure, and Proxy
    // - BUG #6/7: Loops & calls inside try/catch, try/finally (normal, throw, return-through-finally, nested finally)
    // - BUG #8: Rest parameters (...rest) loop & call unwind
    // - BUG #9: Getters, setters, Proxy traps (get/set/apply), CallSpread, and eval(...)
    // - Plus: VirtualMatch + SROA + with(...) + class/super() + arguments + destructuring defaults
    let script = r#"
        function churn(n, tag) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                const o = { a: i, p: tag + "_" + i + "_0123456789abcdef0123456789abcdef" };
                s = (s + o.p.length) | 0;
            }
            return s;
        }
        function churnAndThrow(n, tag) {
            const c = churn(n, tag);
            throw new Error("boom:" + tag + ":" + c);
        }

        // 1. try/catch loop + try/catch/finally normal, caught-throw, return-through-finally, nested finally
        function testTryCatchLoop(n) {
            let sum = 0;
            try {
                for (let i = 0; i < n; i++) {
                    const o = { s: "tc_" + i + "_0123456789abcdef0123456789abcdef0123456789" };
                    sum = (sum + o.s.length) | 0;
                }
            } catch (e) {
                sum = -1;
            }
            return sum;
        }
        function testTryFinallyAllPaths(n) {
            let trace = [];
            // (a) normal try -> finally churn
            let a = 0;
            try {
                a = churn(n, "tfa");
            } finally {
                a = (a + churn(n, "tfa_f")) | 0;
                trace.push("a");
            }
            // (b) throw inside try -> catch unwind -> finally churn
            let b = "";
            try {
                try {
                    churnAndThrow(n, "tfb");
                } catch (e) {
                    b = e.message;
                    churn(n, "tfb_c");
                } finally {
                    churn(n, "tfb_f");
                    trace.push("b");
                }
            } catch (e2) {
                b = "unexpected:" + e2.message;
            }
            // (c) pending throw through finally (no catch) with GC unwind INSIDE finally!
            let c = "";
            try {
                try {
                    throw new Error("pending_err");
                } finally {
                    churn(n, "tfc_f");
                    trace.push("c_fin");
                }
            } catch (e) {
                c = e.message;
            }
            // (d) pending return through nested finally with GC unwind INSIDE inner & outer finally!
            function retThroughNestedFinally(m) {
                try {
                    try {
                        return 4242;
                    } finally {
                        churn(m, "tfd_in");
                        trace.push("d_in");
                    }
                } finally {
                    churn(m, "tfd_out");
                    trace.push("d_out");
                }
            }
            const d = retThroughNestedFinally(n);
            return a + "|" + b + "|" + c + "|" + d + "|" + trace.join(",");
        }

        // 2. Rest params + CallSpread + arguments + destructuring defaults
        function testRestSpreadArgs(n, ...rest) {
            let s = rest.length;
            for (let i = 0; i < n; i++) {
                const o = { x: "rp_" + i + "_0123456789abcdef0123456789abcdef" };
                s = (s + o.x.length) | 0;
            }
            const args = [n, "sp"];
            s = (s + churn(...args)) | 0;
            const obj = { m: churn };
            s = (s + obj.m(...args)) | 0;
            return s + ":" + arguments.length + ":" + rest[0];
        }
        function testDestructDefaults(n) {
            const { a = churn(n, "dd1") } = {};
            const [b = churn(n, "dd2")] = [];
            return (a + b) | 0;
        }

        // 3. VirtualObjKeys live across allocating call unwind (BUG #2)
        function testVirtualObjKeys(obj, n) {
            const keys = Object.keys(obj);
            let total = 0;
            for (let i = 0; i < keys.length; i++) {
                const k = keys[i];
                total = (total + obj[k] + churn(n, "vk_" + k)) | 0;
            }
            return total + ":" + keys.join(",");
        }

        // 4. VirtualMatch + SROA interacting with allocating calls
        function testVirtualMatchAndSroa(input, n) {
            const re = /(\w+)=(\d+)/;
            let acc = 0;
            for (let i = 0; i < 6; i++) {
                const m = re.exec(input);
                const box = { k: m ? m[1].length : 0, v: m ? Number(m[2]) : 0 };
                const c = churn(n, "vms_" + i);
                acc = (acc + box.k + box.v + c) | 0;
            }
            return acc;
        }

        // 5. Getters, setters, Proxy (get/set/apply), BoundFn
        function testGettersSettersProxyBound(n) {
            let setAcc = 0;
            const ownObj = {};
            Object.defineProperty(ownObj, "g", {
                get() { return churn(n, "own_get"); },
            });
            Object.defineProperty(ownObj, "s", {
                set(v) { setAcc = (setAcc + churn(n, "own_set") + v) | 0; },
            });
            class ProtoHolder {
                get pg() { return churn(n, "proto_get"); }
                set ps(v) { setAcc = (setAcc + churn(n, "proto_set") + v) | 0; }
            }
            const ph = new ProtoHolder();
            const px = new Proxy({ base: 11 }, {
                get(t, p) { return (t.base + churn(n, "px_get_" + String(p))) | 0; },
                set(t, p, v) { setAcc = (setAcc + churn(n, "px_set") + v) | 0; t[p] = v; return true; },
            });
            const pxFn = new Proxy(churn, {
                apply(target, thisArg, argList) {
                    return target.apply(thisArg, argList);
                },
            });
            const boundChurn = churn.bind(null);
            const boundPxFn = pxFn.bind(null);
            let sum = 0;
            sum = (sum + ownObj.g) | 0;
            ownObj.s = 3;
            sum = (sum + ph.pg) | 0;
            ph.ps = 5;
            sum = (sum + px.foo) | 0;
            px.bar = 7;
            sum = (sum + pxFn(n, "px_call")) | 0;
            sum = (sum + boundChurn(n, "bnd_c")) | 0;
            sum = (sum + boundPxFn(n, "bnd_px")) | 0;
            return sum + "|" + setAcc + "|" + px.bar;
        }

        // 6. class / super() + with(...) + eval(...)
        class BaseC {
            constructor(n) {
                this.v = churn(n, "base_ctor");
            }
        }
        class SubC extends BaseC {
            constructor(n) {
                super(n);
                this.v = (this.v + churn(n, "sub_ctor")) | 0;
            }
        }
        function testWithAndEval(n) {
            const env = { mult: 3 };
            let r = 0;
            with (env) {
                r = (churn(n, "with_b") * mult) | 0;
            }
            const evRes = eval("churn(" + n + ", 'ev_b')");
            return (r + evRes) | 0;
        }

        // 7. Re-entrant generator attempt during unwind (BUG #4 + BUG #5 bound gen.next)
        let activeGen = null;
        function reenterDuringChurn(n) {
            const c = churn(n, "reent_g");
            try {
                activeGen.next();
                return c + "|NO_ERR";
            } catch (e) {
                return c + "|" + e.name + ":" + e.message;
            }
        }
        function* reentrantGen(n) {
            yield "start";
            const r = reenterDuringChurn(n);
            yield r;
        }
        function testReentrantGenAndBoundNext(n) {
            activeGen = reentrantGen(n);
            const a = activeGen.next().value;
            const boundNext = activeGen.next.bind(activeGen);
            const b = boundNext().value;
            return a + ";;" + b;
        }

        // 8. Async function with try/catch (Op::PushHandler bailout under gc_requested >= 2 — BUG #1)
        async function asyncWithTryCatch(n) {
            let acc = 0;
            for (let i = 0; i < 4; i++) {
                acc = (acc + churn(n, "atc_" + i)) | 0;
                try {
                    if (i === 2) throw new Error("ok_catch");
                } catch (e) {
                    acc = (acc + e.message.length) | 0;
                }
            }
            return acc;
        }

        globalThis.__rt02 = null;
        (async () => {
            const vkObj = { alpha: 10, beta: 20, gamma: 30, delta: 40 };
            // Warm all tiers with tiny n first!
            for (let w = 0; w < 30; w++) {
                testTryCatchLoop(10);
                testTryFinallyAllPaths(5);
                testRestSpreadArgs(5, 99, 100);
                testDestructDefaults(5);
                testVirtualObjKeys(vkObj, 5);
                testVirtualMatchAndSroa("foo=123", 5);
                testGettersSettersProxyBound(5);
                new SubC(5);
                testWithAndEval(5);
                testReentrantGenAndBoundNext(5);
                await asyncWithTryCatch(5);
            }
            // Now hit every single boundary with 25k-120k allocs under a tight 10 MiB cap!
            const parts = [];
            globalThis.__rt02_step = "1_try_catch_loop";
            parts.push("1:" + testTryCatchLoop(120000));
            globalThis.__rt02_step = "2_try_finally_all";
            parts.push("2:" + testTryFinallyAllPaths(35000));
            globalThis.__rt02_step = "3_rest_spread_args";
            parts.push("3:" + testRestSpreadArgs(45000, 77, 88));
            globalThis.__rt02_step = "4_destruct_defaults";
            parts.push("4:" + testDestructDefaults(45000));
            globalThis.__rt02_step = "5_virtual_obj_keys";
            parts.push("5:" + testVirtualObjKeys(vkObj, 35000));
            globalThis.__rt02_step = "6_virtual_match_sroa";
            parts.push("6:" + testVirtualMatchAndSroa("hello=456", 35000));
            globalThis.__rt02_step = "7_getters_setters_proxy_bound";
            parts.push("7:" + testGettersSettersProxyBound(35000));
            globalThis.__rt02_step = "8_class_super";
            parts.push("8:" + (new SubC(45000)).v);
            globalThis.__rt02_step = "9_with_eval";
            parts.push("9:" + testWithAndEval(45000));
            globalThis.__rt02_step = "10_reentrant_gen";
            parts.push("10:" + testReentrantGenAndBoundNext(60000));
            globalThis.__rt02_step = "11_async_try_catch";
            parts.push("11:" + (await asyncWithTryCatch(45000)));
            globalThis.__rt02_step = "done";
            globalThis.__rt02 = parts.join(" ## ");
        })();
    "#;

    let mut expected: Option<String> = None;
    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 10, Some(30_000));
        let res = eval_and_drain(&mut vm, script);
        let step_dbg = vm
            .interner
            .lookup("__rt02_step")
            .and_then(|a| vm.get_global(a))
            .map(|v| vm.val_to_rust_string(v))
            .unwrap_or_else(|| "<missing>".to_owned());
        assert!(
            res.is_ok(),
            "redteam_02 jit={jit} step={step_dbg} failed: {:?} (term={:?}, alloc={}, peak={}, gc={})",
            res.err(),
            vm.termination_reason(),
            vm.heap.allocated_bytes,
            vm.heap.peak_allocated_bytes,
            vm.heap.total_gc_runs
        );
        assert_vm_unwind_state_clean(&vm, if jit { "rt02_jit" } else { "rt02_interp" });
        let v = vm.eval("globalThis.__rt02").unwrap();
        let out = vm.val_to_rust_string(v);
        assert!(!out.contains("NaN"), "redteam_02 jit={jit} produced NaN: {out}");
        assert!(
            out.contains("TypeError:"),
            "redteam_02 jit={jit} missed re-entrant generator TypeError: {out}"
        );
        if jit {
            assert!(
                vm.heap.total_gc_runs >= 15,
                "redteam_02 jit expected >= 15 GCs under 10 MiB cap, got {}",
                vm.heap.total_gc_runs
            );
            assert_eq!(
                Some(out),
                expected,
                "redteam_02 JIT-vs-Interp divergence!"
            );
        } else {
            expected = Some(out);
        }
    }
}

#[test]
fn redteam_03_native_hof_reentrancy_and_no_sentinel_leak() {
    // 1. Exact BUG #3 regression: Tier-3 Turbo callback invoked via Array.prototype.map
    //    (JitHofEntry with native_depth == 1) while gc_requested >= 2 MUST NEVER leak raw
    //    JIT_GC_SAFEPOINT_BITS sentinel into user JS arrays!
    let sentinel_script = r#"
        function f(x) {
            if (x === 0) {
                return [1, 2, 3, 4].map(f);
            }
            let s = x;
            for (let i = 0; i < 4000; i++) {
                s = (s + i) | 0;
            }
            return s;
        }
        // Warm f past Tier-3 Turbo promotion threshold.
        for (let w = 0; w < 600; w++) f(1);
        // Push heap pressure above 75% of 8 MiB cap so gc_requested >= 2 before calling f(0)!
        let pressure = [];
        for (let i = 0; i < 32000; i++) {
            pressure.push("P_" + i + "_0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef");
        }
        const out = f(0);
        // Validate every single element is an exact finite number (never leaked sentinel / undefined).
        let ok = Array.isArray(out) && out.length === 4;
        for (let i = 0; i < out.length; i++) {
            if (typeof out[i] !== "number" || !Number.isFinite(out[i])) {
                throw new Error("SENTINEL_LEAK idx=" + i + " typeof=" + typeof out[i]);
            }
        }
        ok + ":" + out.join(",")
    "#;
    let mut exp_sent: Option<String> = None;
    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 8, Some(15_000));
        let out = eval_and_drain(&mut vm, sentinel_script).unwrap_or_else(|e| {
            panic!(
                "redteam_03 sentinel jit={jit} failed: {e} (term={:?})",
                vm.termination_reason()
            )
        });
        assert_vm_unwind_state_clean(&vm, "rt03_sentinel");
        if jit {
            assert_eq!(Some(out), exp_sent, "redteam_03 sentinel parity mismatch!");
        } else {
            exp_sent = Some(out);
        }
    }

    // 2. Multi-wave HOF re-entrancy (map, filter, reduce, sort, flatMap) inside outer JIT loops
    //    with cumulative 5x-cap dead churn across waves -> GC cleans between HOF waves!
    let hof_waves_script = r#"
        function runHofWaves(rounds) {
            let acc = 0;
            const base = [];
            for (let i = 0; i < 120; i++) base.push(i);
            for (let r = 0; r < rounds; r++) {
                const mapped = base.map((x) => ({
                    v: (x * 3 + r) | 0,
                    s: "m_" + r + "_" + x + "_0123456789abcdef0123456789abcdef",
                }));
                const filtered = mapped.filter((o) => (o.v & 1) === 0);
                const flat = filtered.flatMap((o) => [o.v, o.s.length]);
                flat.sort((a, b) => (a - b));
                const reduced = flat.reduce((p, c) => (p + c) | 0, 0);
                acc = (acc + reduced) | 0;
            }
            return acc;
        }
        for (let w = 0; w < 10; w++) runHofWaves(2);
        runHofWaves(120)
    "#;
    let mut exp_hof: Option<String> = None;
    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 10, Some(20_000));
        let out = eval_and_drain(&mut vm, hof_waves_script).unwrap_or_else(|e| {
            panic!(
                "redteam_03 hof_waves jit={jit} failed: {e} (term={:?}, gc={})",
                vm.termination_reason(),
                vm.heap.total_gc_runs
            )
        });
        assert_vm_unwind_state_clean(&vm, "rt03_hof_waves");
        if jit {
            assert!(vm.heap.total_gc_runs > 0, "redteam_03 hof_waves expected GC");
            assert_eq!(Some(out), exp_hof, "redteam_03 hof_waves parity mismatch!");
        } else {
            exp_hof = Some(out);
        }
    }

    // 3. Honest OOM inside a single native Array.map call (native_depth == 1, can_collect_garbage == false):
    //    MUST terminate deterministically with OutOfMemory in BOTH JIT and Interp without corruption.
    let hof_oom_script = r#"
        const arr = new Array(200000).fill(1);
        arr.map((x, i) => ({ x, s: "MAP_OOM_" + i + "_0123456789abcdef0123456789abcdef" })).length
    "#;
    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 8, Some(10_000));
        let res = eval_and_drain(&mut vm, hof_oom_script);
        assert!(res.is_err(), "redteam_03 hof_oom jit={jit} must fail with OOM");
        assert!(
            matches!(
                vm.termination_reason(),
                Some(TerminationReason::OutOfMemory { .. })
            ),
            "redteam_03 hof_oom jit={jit} expected OutOfMemory, got {:?}",
            vm.termination_reason()
        );
        assert_vm_unwind_state_clean(&vm, "rt03_hof_oom");
    }
}

#[test]
fn redteam_04_turbo_tier3_hot_loops_calls_spread_overflow_transitions() {
    // Forces Tier-3 `kodra-turbo` compilation across:
    // - Outer Turbo caller invoking allocating inner function via CallJs / CallDirectChunk / CallSelf (BUG #10)
    // - 50k+ iteration Turbo hot loop hitting `turbo_set_prop_ov_trans_fast` (> 6 overflow props)
    // - 50k+ iteration Turbo hot loop hitting `turbo_object_spread_fast` (`{ ...base, k: i }`)
    // - PEA virtual object allocation + mid-loop speculative deopt (`turbo_deopt_materialize`) under GC pressure
    // - Tight 60k-iteration Turbo loop hitting `Op::GcSafepoint` under 10 MiB cap
    let script = r#"
        function allocLeaf(n, tag) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                const o = { a: i, b: tag + "_" + i + "_0123456789abcdef0123456789abcdef" };
                s = (s + o.b.length) | 0;
            }
            return s;
        }
        function turboOuterCallJs(rounds, n, fn) {
            let total = 0;
            for (let r = 0; r < rounds; r++) {
                total = (total + fn(n, "tcj_" + r)) | 0;
            }
            return total;
        }
        function turboOuterDirect(rounds, n) {
            let total = 0;
            for (let r = 0; r < rounds; r++) {
                total = (total + allocLeaf(n, "tdir_" + r)) | 0;
            }
            return total;
        }
        function turboSelfRec(d, n) {
            if (d <= 0) return allocLeaf(n, "tself");
            return (turboSelfRec(d - 1, n) + d) | 0;
        }
        function turboOverflowAndSpread(n, base) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                const o = { a: i, b: i + 1, c: i + 2, d: i + 3, e: i + 4, f: i + 5 };
                // Overflow transitions: 7th, 8th, 9th, 10th own properties
                o.g = i + 6;
                o.h = i + 7;
                o.k = "ov_" + i;
                o.m = i + 9;
                const sp = { ...base, extra: i, tag: o.k };
                acc = (acc + o.g + o.h + o.m + sp.x + sp.extra + sp.tag.length) | 0;
            }
            return acc;
        }
        function turboPeaDeoptUnderPressure(n, flipAt) {
            let acc = 0;
            for (let i = 0; i < n; i++) {
                // Non-escaping literal candidate for PEA until speculative guard flips!
                const tmp = { x: i, y: i * 2 };
                const v = (i === flipAt) ? "deopt_now" : (tmp.x + tmp.y);
                const pad = "pea_" + i + "_0123456789abcdef0123456789abcdef";
                acc = (acc + (typeof v === "number" ? v : v.length) + pad.length) | 0;
            }
            return acc;
        }

        const base = { x: 11, y: 22, z: 33 };
        // Warm past Tier-3 Turbo threshold (~500+ calls / hot backedges)
        for (let w = 0; w < 650; w++) {
            turboOuterCallJs(1, 2, allocLeaf);
            turboOuterDirect(1, 2);
            turboSelfRec(2, 2);
            turboOverflowAndSpread(2, base);
            turboPeaDeoptUnderPressure(4, -1);
        }

        // Now execute heavy >40 MiB cumulative churn under tight 12 MiB cap!
        const r1 = turboOuterCallJs(4, 30000, allocLeaf);
        const r2 = turboOuterDirect(4, 30000);
        const r3 = turboSelfRec(5, 80000);
        const r4 = turboOverflowAndSpread(60000, base);
        const r5 = turboPeaDeoptUnderPressure(60000, 45000);
        r1 + "|" + r2 + "|" + r3 + "|" + r4 + "|" + r5
    "#;

    let mut expected: Option<String> = None;
    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 12, Some(30_000));
        let out = eval_and_drain(&mut vm, script).unwrap_or_else(|e| {
            panic!(
                "redteam_04 turbo jit={jit} failed: {e} (term={:?}, alloc={}, peak={}, gc={})",
                vm.termination_reason(),
                vm.heap.allocated_bytes,
                vm.heap.peak_allocated_bytes,
                vm.heap.total_gc_runs
            )
        });
        assert_vm_unwind_state_clean(&vm, if jit { "rt04_jit" } else { "rt04_interp" });
        if jit {
            assert!(
                vm.heap.total_gc_runs >= 10,
                "redteam_04 turbo expected >= 10 GCs under 12 MiB cap, got {}",
                vm.heap.total_gc_runs
            );
            assert_eq!(Some(out), expected, "redteam_04 Turbo parity mismatch!");
        } else {
            expected = Some(out);
        }
    }
}

#[test]
fn redteam_05_oom_boundary_single_huge_alloc_deep_live_loops_and_hard_cap() {
    // 1. Single huge allocation right over boundary (string, Array, TypedArray) -> deterministic OOM
    let single_huge_cases: [(&str, usize, &str); 3] = [
        ("huge_string_repeat", 8, r#""a".repeat(9 * 1024 * 1024).length"#),
        ("huge_uint8array", 8, r#"new Uint8Array(9 * 1024 * 1024).byteLength"#),
        (
            "huge_dense_array_growth",
            8,
            r#"
            const a = [];
            for (let i = 0; i < 1500000; i++) a.push(i);
            a.length
            "#,
        ),
    ];
    for (name, cap_mb, script) in single_huge_cases {
        for jit in [false, true] {
            let mut vm = make_sandboxed_vm(jit, cap_mb, Some(5_000));
            let res = eval_and_drain(&mut vm, script);
            assert!(res.is_err(), "{name} jit={jit} MUST OOM");
            assert!(
                matches!(
                    vm.termination_reason(),
                    Some(TerminationReason::OutOfMemory { .. })
                ),
                "{name} jit={jit} expected OutOfMemory, got {:?}",
                vm.termination_reason()
            );
            assert_vm_unwind_state_clean(&vm, name);
        }
    }

    // 2. Hold ~90% live data then allocate in tight JIT loops at jit_depth = 1, 2, 5 AND inside try/catch
    //    -> MUST terminate deterministically with OutOfMemory in < 3s with strictly bounded overshoot!
    for depth in [1usize, 2, 5] {
        for in_try_catch in [false, true] {
            let script = format!(
                r#"
                const live = [];
                function fillLive() {{
                    // Retain ~7 MiB live under 8 MiB cap
                    for (let i = 0; i < 4200; i++) {{
                        live.push("LIVE_" + i + "_" + "x".repeat(1600));
                    }}
                }}
                function tightAlloc(d) {{
                    if (d > 1) return tightAlloc(d - 1);
                    {try_open}
                    for (let i = 0; i < 500000; i++) {{
                        live.push("MORE_" + i + "_0123456789abcdef0123456789abcdef0123456789");
                    }}
                    {try_close}
                    return live.length;
                }}
                for (let w = 0; w < 25; w++) {{
                    // Warm JIT before filling live heap
                    if (w < 0) tightAlloc({depth});
                }}
                // Warm tightAlloc with tiny iteration via wrapper
                function warmCall(d) {{
                    if (d > 1) return warmCall(d - 1);
                    return d;
                }}
                for (let w = 0; w < 30; w++) warmCall({depth});
                fillLive();
                tightAlloc({depth})
                "#,
                depth = depth,
                try_open = if in_try_catch { "try {" } else { "" },
                try_close = if in_try_catch { "} catch (e) {}" } else { "" },
            );
            for jit in [false, true] {
                let cap_mb = 8usize;
                let mut vm = make_sandboxed_vm(jit, cap_mb, Some(5_000));
                let t0 = std::time::Instant::now();
                let res = eval_and_drain(&mut vm, &script);
                let elapsed = t0.elapsed();
                assert!(
                    res.is_err(),
                    "near-cap live depth={depth} try={in_try_catch} jit={jit} MUST OOM"
                );
                assert!(
                    matches!(
                        vm.termination_reason(),
                        Some(TerminationReason::OutOfMemory { .. })
                    ),
                    "near-cap live depth={depth} try={in_try_catch} jit={jit} expected OOM, got {:?}",
                    vm.termination_reason()
                );
                assert!(
                    elapsed.as_secs() < 3,
                    "near-cap live depth={depth} try={in_try_catch} jit={jit} took {elapsed:?} (hang/unwind loop!)"
                );
                // Hard-cap overshoot bound: cap (8 MiB) + headroom (4 MiB) + 1 MiB slack = 13 MiB max!
                let hard_bound = (cap_mb + 5) * MIB;
                assert!(
                    vm.heap.peak_allocated_bytes <= hard_bound,
                    "near-cap live depth={depth} try={in_try_catch} jit={jit} overshot hard bound: peak={} > {hard_bound}",
                    vm.heap.peak_allocated_bytes
                );
                assert_vm_unwind_state_clean(&vm, "rt05_live_loop");
            }
        }
    }
}

#[test]
fn redteam_06_request_checkpoint_25_sequential_oom_and_valid_waves() {
    // Warm all tiers (Baseline, Loop, Turbo), capture RequestCheckpoint, then run 25 sequential
    // requests alternating honest OOM crashes (from deep JIT, async, native .map, captured closure
    // try/finally, Turbo outer caller) and heavy valid multi-GC requests -> ZERO leaked unwind state
    // and 100% parity with --no-jit on every valid request!
    let setup = r#"
        function churnValid(n, tag) {
            let s = 0;
            for (let i = 0; i < n; i++) {
                const o = { a: i, b: tag + "_" + i + "_0123456789abcdef0123456789abcdef" };
                s = (s + o.b.length) | 0;
            }
            return s;
        }
        function deepLeak(d, sink) {
            if (d > 1) return deepLeak(d - 1, sink);
            for (let i = 0; i < 300000; i++) {
                sink.push({ i, s: "DLEAK_" + i + "_0123456789abcdef0123456789abcdef" });
            }
            return sink.length;
        }
        async function asyncLeak() {
            await Promise.resolve();
            const sink = [];
            return deepLeak(4, sink);
        }
        function mapLeak() {
            return new Array(180000).fill(1).map((_, i) => "MLEAK_" + i + "_0123456789abcdef0123456789abcdef").length;
        }
        function capturedTryFinallyLeak() {
            let tag = "CL";
            const kept = [];
            const mk = (i) => ({ tag, s: tag + "_" + i + "_0123456789abcdef0123456789abcdef" });
            try {
                for (let i = 0; i < 300000; i++) kept.push(mk(i));
            } finally {
                tag = "DONE";
            }
            return kept.length;
        }
        function turboOuterCall(rounds, n) {
            let s = 0;
            for (let r = 0; r < rounds; r++) s = (s + churnValid(n, "t_" + r)) | 0;
            return s;
        }
        async function validHeavyRequest(reqId) {
            await Promise.resolve();
            let cap = reqId;
            const inc = () => { cap += 1; return cap; };
            let sum = 0;
            try {
                const keys = Object.keys({ a: 1, b: 2, c: 3 });
                for (let i = 0; i < keys.length; i++) {
                    sum = (sum + turboOuterCall(2, 18000) + inc()) | 0;
                }
            } finally {
                sum = (sum + churnValid(15000, "fin_" + reqId)) | 0;
            }
            return reqId + ":" + sum + ":" + cap;
        }
        // Warm JIT tiers BEFORE capturing RequestCheckpoint
        for (let w = 0; w < 600; w++) {
            turboOuterCall(1, 2);
        }
    "#;

    let mut valid_expected: Vec<(usize, String)> = Vec::new();
    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 10, Some(15_000));
        vm.eval(setup).expect("rt06 setup");
        let ckpt = vm.capture_request_checkpoint();

        for req in 0..25usize {
            vm.restore_request_checkpoint(&ckpt);
            assert_vm_unwind_state_clean(&vm, "rt06_after_restore");
            assert!(
                !vm.heap.oom_triggered,
                "rt06 jit={jit} req={req}: oom_triggered leaked across checkpoint restore!"
            );
            assert!(
                vm.termination_reason().is_none(),
                "rt06 jit={jit} req={req}: termination_reason leaked across checkpoint restore!"
            );

            match req % 6 {
                0 => {
                    // Valid heavy multi-GC request
                    let script = format!(
                        "globalThis.__r = null; (async () => {{ globalThis.__r = await validHeavyRequest({req}); }})();"
                    );
                    let res = eval_and_drain(&mut vm, &script);
                    assert!(
                        res.is_ok(),
                        "rt06 valid req={req} jit={jit} failed: {:?} (term={:?}, gc={})",
                        res.err(),
                        vm.termination_reason(),
                        vm.heap.total_gc_runs
                    );
                    let v = vm.eval("globalThis.__r").unwrap();
                    let out = vm.val_to_rust_string(v);
                    if !jit {
                        valid_expected.push((req, out));
                    } else {
                        let exp = valid_expected
                            .iter()
                            .find(|(r, _)| *r == req)
                            .map(|(_, s)| s.as_str())
                            .unwrap();
                        assert_eq!(
                            out, exp,
                            "rt06 valid req={req} diverged from --no-jit after prior OOM waves!"
                        );
                    }
                }
                1 => {
                    let res = eval_and_drain(&mut vm, "deepLeak(5, [])");
                    assert!(
                        res.is_err()
                            && matches!(
                                vm.termination_reason(),
                                Some(TerminationReason::OutOfMemory { .. })
                            ),
                        "rt06 req={req} deepLeak jit={jit} must OOM, got {:?} / {:?}",
                        res,
                        vm.termination_reason()
                    );
                }
                2 => {
                    let res = eval_and_drain(&mut vm, "(async () => { await asyncLeak(); })();");
                    assert!(
                        res.is_err()
                            && matches!(
                                vm.termination_reason(),
                                Some(TerminationReason::OutOfMemory { .. })
                            ),
                        "rt06 req={req} asyncLeak jit={jit} must OOM, got {:?} / {:?}",
                        res,
                        vm.termination_reason()
                    );
                }
                3 => {
                    let res = eval_and_drain(&mut vm, "mapLeak()");
                    assert!(
                        res.is_err()
                            && matches!(
                                vm.termination_reason(),
                                Some(TerminationReason::OutOfMemory { .. })
                            ),
                        "rt06 req={req} mapLeak jit={jit} must OOM, got {:?} / {:?}",
                        res,
                        vm.termination_reason()
                    );
                }
                4 => {
                    let res = eval_and_drain(&mut vm, "capturedTryFinallyLeak()");
                    assert!(
                        res.is_err()
                            && matches!(
                                vm.termination_reason(),
                                Some(TerminationReason::OutOfMemory { .. })
                            ),
                        "rt06 req={req} capturedTryFinallyLeak jit={jit} must OOM, got {:?} / {:?}",
                        res,
                        vm.termination_reason()
                    );
                }
                _ => {
                    // Valid heavy request immediately after capturedTryFinallyLeak OOM
                    let script = format!(
                        "globalThis.__r = null; (async () => {{ globalThis.__r = await validHeavyRequest({req}); }})();"
                    );
                    let res = eval_and_drain(&mut vm, &script);
                    assert!(
                        res.is_ok(),
                        "rt06 valid-post-oom req={req} jit={jit} failed: {:?} (term={:?})",
                        res.err(),
                        vm.termination_reason()
                    );
                    let v = vm.eval("globalThis.__r").unwrap();
                    let out = vm.val_to_rust_string(v);
                    if !jit {
                        valid_expected.push((req, out));
                    } else {
                        let exp = valid_expected
                            .iter()
                            .find(|(r, _)| *r == req)
                            .map(|(_, s)| s.as_str())
                            .unwrap();
                        assert_eq!(
                            out, exp,
                            "rt06 valid-post-oom req={req} diverged from --no-jit!"
                        );
                    }
                }
            }
            assert_vm_unwind_state_clean(&vm, &format!("rt06_after_req_{req}_jit_{jit}"));
        }
    }
}

/// RED-TEAM #7: `invalidate_sticky()` (called by `capture_request_checkpoint()` -> `hide_free_ids()`
/// and `restore_request_checkpoint()`) MUST NEVER let a subsequent auto-triggered GC treat empty
/// `old_marked_*` as `sticky_valid == true` and run a Minor GC with `can_fast_accessors == true`.
///
/// Before the fix, `invalidate_sticky()` cleared `old_marked_*` and `prev_obj_len = 0` WITHOUT
/// resetting `sticky_expected_gc_runs`, so `gc=2` after `capture_request_checkpoint()` ran a Minor
/// GC with empty `old_marked_objects`, sweeping 223/236 built-in accessor getters (`RegExp.prototype.flags`,
/// `crypto.subtle`, `PerformanceEntry.prototype.*`, `WritableStream`, etc.) into `FLAG_GC_FREE`
/// while leaving dangling OIDs in `heap.accessors` (Use-After-Free + permanent pinning leaks!).
#[test]
fn redteam_07_checkpoint_capture_and_restore_preserve_all_accessors_across_minor_gc() {
    use kodra_vm::heap::FLAG_GC_FREE;

    fn assert_all_accessors_live(vm: &Vm, stage: &str) {
        assert!(
            !vm.heap.accessors.is_empty(),
            "{stage}: expected builtin accessors to exist"
        );
        for (&(oid, atom), acc) in &vm.heap.accessors {
            let o = vm.heap.objects[oid as usize];
            assert_eq!(
                o.flags & FLAG_GC_FREE,
                0,
                "{stage}: accessor owner oid={oid} atom={atom:?} kind={:?} has FLAG_GC_FREE!",
                o.kind
            );
            if let Some(goid) = acc.getter.and_then(|v| v.as_obj_id()) {
                let g = vm.heap.objects[goid as usize];
                assert_eq!(
                    g.flags & FLAG_GC_FREE,
                    0,
                    "{stage}: accessor getter oid={goid} (owner={oid} atom={atom:?}) kind={:?} has FLAG_GC_FREE (UAF)!",
                    g.kind
                );
            }
            if let Some(soid) = acc.setter.and_then(|v| v.as_obj_id()) {
                let s = vm.heap.objects[soid as usize];
                assert_eq!(
                    s.flags & FLAG_GC_FREE,
                    0,
                    "{stage}: accessor setter oid={soid} (owner={oid} atom={atom:?}) kind={:?} has FLAG_GC_FREE (UAF)!",
                    s.kind
                );
            }
        }
    }

    let setup = r#"
        globalThis.__oldHolder = {};
        let __v = 10;
        Object.defineProperty(globalThis.__oldHolder, "x", {
            get() { return __v; },
            set(n) { __v = n; },
            configurable: true,
        });
        function churnAndCheck(tag, rounds) {
            let sum = 0;
            for (let r = 0; r < rounds; r++) {
                const dead = [];
                for (let i = 0; i < 4000; i++) {
                    dead.push({
                        id: tag + "_" + r + "_" + i,
                        pad: "x".repeat(96) + i,
                        arr: [i, i + 1, i + 2],
                    });
                }
                sum += dead.length;
                if (r === 2) {
                    // Also overwrite an old-gen accessor getter with a young closure and add a new one.
                    const bonus = r * 100;
                    Object.defineProperty(globalThis.__oldHolder, "x", {
                        get() { return __v + bonus; },
                        set(n) { __v = n; },
                        configurable: true,
                    });
                    Object.defineProperty(globalThis.__oldHolder, "y", {
                        get() { return tag + ":" + bonus; },
                        configurable: true,
                    });
                }
            }
            // Exercise built-in accessors across RegExp, crypto, URL, Headers, Intl, and user accessors!
            const reFlags = (/abc/gim).flags;
            const subtleType = typeof globalThis.crypto.subtle;
            const u = new URL("https://example.com/a?k=1");
            const urlHost = u.hostname;
            const intlType = typeof (new Intl.NumberFormat("en")).format;
            globalThis.__oldHolder.x = 7;
            const oldX = globalThis.__oldHolder.x;
            const oldY = globalThis.__oldHolder.y;
            return [sum, reFlags, subtleType, urlHost, intlType, oldX, oldY].join("|");
        }
    "#;

    for jit in [false, true] {
        for cap_mb in [None, Some(10usize)] {
            let mut vm = Vm::new();
            vm.jit_enabled = jit;
            if jit {
                vm.set_jit_backend(Box::new(ApexBackend::new()));
            }
            if let Some(mb) = cap_mb {
                let mut cfg = SandboxConfig::default();
                cfg.max_heap_bytes = Some(mb * MIB);
                cfg.timeout_ms = Some(15_000);
                vm.configure_sandbox(cfg);
            }
            eval_and_drain(&mut vm, setup).expect("rt07 setup must succeed");

            // Exact production module-load sequence: collect_garbage() (gc=1) -> capture_request_checkpoint().
            vm.collect_garbage();
            assert_all_accessors_live(&vm, &format!("rt07_after_gc1_jit{jit}_cap{cap_mb:?}"));
            let ckpt = vm.capture_request_checkpoint();
            assert_all_accessors_live(&vm, &format!("rt07_after_capture_jit{jit}_cap{cap_mb:?}"));

            // First request immediately after capture_request_checkpoint (without restore):
            let gc_before = vm.heap.total_gc_runs;
            let out0 = eval_and_drain(&mut vm, "churnAndCheck('cap', 10)")
                .expect("rt07 post-capture churn must succeed");
            assert_eq!(out0, "40000|gim|object|example.com|function|207|cap:200");
            assert!(
                vm.heap.total_gc_runs > gc_before + 1,
                "rt07 jit={jit} cap={cap_mb:?}: expected multiple auto-GCs after capture (before={gc_before}, after={})",
                vm.heap.total_gc_runs
            );
            assert_all_accessors_live(&vm, &format!("rt07_after_req0_jit{jit}_cap{cap_mb:?}"));

            // 3 consecutive warm request restores, each triggering multiple Minor/Major GCs!
            for req in 1..=3 {
                vm.restore_request_checkpoint(&ckpt);
                assert_all_accessors_live(
                    &vm,
                    &format!("rt07_after_restore_{req}_jit{jit}_cap{cap_mb:?}"),
                );
                let gc_b = vm.heap.total_gc_runs;
                let out = eval_and_drain(&mut vm, &format!("churnAndCheck('r{req}', 10)"))
                    .unwrap_or_else(|e| {
                        panic!("rt07 restore req={req} jit={jit} cap={cap_mb:?} failed: {e}")
                    });
                assert_eq!(out, format!("40000|gim|object|example.com|function|207|r{req}:200"));
                assert!(
                    vm.heap.total_gc_runs > gc_b + 1,
                    "rt07 req={req} jit={jit} cap={cap_mb:?}: expected multiple auto-GCs after restore"
                );
                assert_all_accessors_live(
                    &vm,
                    &format!("rt07_after_req_{req}_jit{jit}_cap{cap_mb:?}"),
                );
            }
        }
    }
}

/// RED-TEAM #8: A large allocation (`Uint8Array(6 MiB)`) when dead old-gen garbage sits below
/// 50% of `max_heap_bytes` (`10 MiB`) MUST force a Full Major GC in `ensure_heap_budget_or_oom_cold`
/// rather than running a Minor GC (which cannot free old-gen garbage) and triggering a false OOM.
#[test]
fn redteam_08_large_alloc_under_50pct_forces_major_gc_not_false_oom() {
    for jit in [false, true] {
        let mut vm = make_sandboxed_vm(jit, 10, Some(15_000));
        // Step 1: Allocate ~3.8 MiB of Uint8Array (under 50% of 10 MiB) and promote it to old gen via GC.
        eval_and_drain(
            &mut vm,
            "globalThis.__oldGarbage = new Uint8Array(3800 * 1024);",
        )
        .expect("rt08 step1 alloc must succeed");
        vm.collect_garbage(); // promotes __oldGarbage into old_marked_objects/old_marked_array_buffers!

        // Step 2: Drop reference so ~3.8 MiB is dead in old gen, churn enough tiny objects to pass
        // gc_threshold while staying < 5 MiB, then allocate a 6 MiB Uint8Array.
        let ok = eval_and_drain(
            &mut vm,
            r#"
                globalThis.__oldGarbage = null;
                let s = 0;
                for (let i = 0; i < 2000; i++) {
                    s += ({ a: i }).a;
                }
                const big = new Uint8Array(6 * 1024 * 1024);
                big[0] = 42;
                big[big.length - 1] = 99;
                s + "|" + big.length + "|" + big[0] + "|" + big[big.length - 1];
            "#,
        );
        assert_eq!(
            ok.as_deref(),
            Ok("1999000|6291456|42|99"),
            "rt08 jit={jit}: 6 MiB alloc after dropping 3.8 MiB old-gen garbage must reclaim via Major GC, got {:?} (term={:?})",
            ok,
            vm.termination_reason()
        );

        // Honest OOM control: when 3.8 MiB IS retained, requesting 7 MiB MUST OOM!
        let mut vm2 = make_sandboxed_vm(jit, 10, Some(15_000));
        let oom = eval_and_drain(
            &mut vm2,
            r#"
                globalThis.__live = new Uint8Array(3800 * 1024);
                new Uint8Array(7 * 1024 * 1024).length;
            "#,
        );
        assert!(
            oom.is_err()
                && matches!(
                    vm2.termination_reason(),
                    Some(TerminationReason::OutOfMemory { .. })
                ),
            "rt08 honest OOM control jit={jit} must fail with OutOfMemory, got {:?} / {:?}",
            oom,
            vm2.termination_reason()
        );
    }
}
