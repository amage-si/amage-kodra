use kodra_jit::CraneliftJit;
use kodra_vm::Vm;
use std::process::Command;

fn run_kodra(src: &str, use_jit: bool) -> String {
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.jit_enabled = use_jit;
    if use_jit {
        vm.set_jit_backend(Box::new(CraneliftJit::new().expect("CraneliftJit init")));
    }
    vm.eval(src)
        .unwrap_or_else(|e| panic!("kodra(jit={use_jit}) failed: {e}\nsource:\n{src}"));
    vm.output_lines.join("\n")
}

fn run_node(src: &str) -> String {
    let out = Command::new("node")
        .arg("-e")
        .arg(src)
        .output()
        .expect("node must be installed for V8 parity tests");
    assert!(
        out.status.success(),
        "node failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout)
        .trim_end_matches('\n')
        .to_owned()
}

fn assert_parity(name: &str, src: &str) {
    let v8 = run_node(src);
    let interp = run_kodra(src, false);
    let jit = run_kodra(src, true);
    assert_eq!(interp, v8, "[{name}] Kodra interpreter diverged from V8");
    assert_eq!(jit, v8, "[{name}] Kodra JIT diverged from V8");
}

#[test]
fn pic_4way_own_and_overflow_reads_and_writes() {
    assert_parity(
        "pic_4way_own_and_overflow",
        r#"
        function makeItems(n) {
          const out = [];
          for (let i = 0; i < n; i++) {
            const m = i % 4;
            if (m === 0) {
              out.push({ a: i, b: 1, c: 2, d: 3, e: 4, f: 5, ov1: i + 10, ov2: i * 0.5, tag: 1 });
            } else if (m === 1) {
              out.push({ b: 1, a: i, d: 3, c: 2, f: 5, e: 4, ov2: i * 0.5, ov1: i + 20, extra: 7, tag: 2 });
            } else if (m === 2) {
              out.push({ c: 2, d: 3, a: i, b: 1, ov1: i + 30, e: 4, f: 5, tag: 3, ov2: i * 0.25 });
            } else {
              out.push({ x: 9, y: 8, z: 7, w: 6, q: 5, r: 4, a: i, ov1: i + 40, ov2: i * 0.75, tag: 4 });
            }
          }
          return out;
        }

        function sumReadOnly(items) {
          let s1 = 0;
          let s2 = 0;
          let st = 0;
          for (let i = 0; i < items.length; i++) {
            const it = items[i];
            s1 += it.a + it.ov1;
            s2 += it.ov2;
            st += it.tag;
          }
          return s1 + Math.round(s2) + st;
        }

        function mutatePoly(items, delta) {
          let total = 0;
          for (let i = 0; i < items.length; i++) {
            const it = items[i];
            it.ov1 = it.ov1 + delta;
            it.ov2 = it.ov2 + 1.5;
            it.a = it.a + 1;
            total += it.ov1 + it.a;
          }
          return total;
        }

        const items = makeItems(80);
        // Warmup & steady-state JIT runs (4-way PIC inline + overflow)
        for (let r = 0; r < 6; r++) {
          sumReadOnly(items);
        }
        console.log("ro4", sumReadOnly(items));

        for (let r = 0; r < 6; r++) {
          mutatePoly(items, 2);
        }
        console.log("mut4", mutatePoly(items, 3));
        console.log("ro4_after", sumReadOnly(items));

        // 5th distinct shape -> megamorphic slow fallback must remain exact
        items.push({ m0: 1, m1: 2, m2: 3, m3: 4, m4: 5, m5: 6, m6: 7, ov2: 9.5, tag: 5, a: 100, ov1: 200 });
        console.log("ro5", sumReadOnly(items));
        console.log("mut5", mutatePoly(items, 1));
        "#,
    );
}

#[test]
fn guarded_poly_method_inlining_and_monkey_patching() {
    assert_parity(
        "guarded_poly_inlining_monkey_patch",
        r#"
        class Payment {
          constructor(id, tenantId, amount, fee, settled, meta) {
            this.id = id;
            this.tenantId = tenantId;
            this.amount = amount;
            this.fee = fee;
            this.settled = settled;
            this.pad = 0;
            this.meta = meta;
          }
          netAmount() {
            return this.settled === 1 ? this.amount - this.fee : this.amount * 0.5;
          }
          score(w) {
            return this.netAmount() * w + (this.tenantId % 17);
          }
        }

        class Refund {
          constructor(id, tenantId, amount, fee, partial, meta) {
            this.tenantId = tenantId;
            this.reasonCode = (id % 5) + 1;
            this.id = id;
            this.fee = fee;
            this.amount = amount;
            this.pad = 1;
            this.partial = partial;
            this.meta = meta;
          }
          netAmount() {
            return this.partial === 1 ? -(this.amount * 0.5 + this.fee) : -(this.amount + this.fee);
          }
          score(w) {
            return this.netAmount() * w - this.reasonCode * 2;
          }
        }

        class Usage {
          constructor(id, tenantId, units, unitPrice, tier, meta) {
            this.units = units;
            this.unitPrice = unitPrice;
            this.amount = units * unitPrice;
            this.id = id;
            this.pad = 2;
            this.tenantId = tenantId;
            this.tier = tier;
            this.meta = meta;
          }
          netAmount() {
            return this.amount * (this.tier === 2 ? 0.9 : 1.0);
          }
          score(w) {
            return this.netAmount() * w + this.units * 0.25;
          }
        }

        function aggregate(events) {
          let total = 0;
          let prio = 0;
          for (let i = 0; i < events.length; i++) {
            const ev = events[i];
            total += ev.score(1.05);
            prio += ev.meta.priority + ev.meta.source;
          }
          return Math.round(total * 100) + prio;
        }

        // Boxed-body caller (mutates a property so it compiles via compile_boxed_body)
        function evalOne(ev, w, sink) {
          const s = ev.score(w);
          sink.last = s;
          return Math.round(s * 100);
        }

        // Helper that will itself be JIT-compiled to test FLAG_IS_PROTO guard in JIT SetProp!
        function patchScore(protoObj, newFn) {
          protoObj.score = newFn;
        }

        const events = [];
        for (let i = 0; i < 60; i++) {
          const m = i % 3;
          if (m === 0) {
            events.push(new Payment(i, i % 50, 40.5 + i * 0.5, 2.25, i % 2, { source: 1, priority: i % 4 }));
          } else if (m === 1) {
            events.push(new Refund(i, i % 50, 20.25 + i * 0.25, 1.5, i % 2, { priority: i % 4, source: 2 }));
          } else {
            events.push(new Usage(i, i % 50, 10 + (i % 7), 1.25, i % 3, { region: 1, source: 3, priority: i % 4 }));
          }
        }

        const sink = { last: 0 };
        // Warm up JIT for aggregate, evalOne, and patchScore (on dummy non-proto objects first)
        for (let r = 0; r < 6; r++) {
          aggregate(events);
          evalOne(events[r % 3], 1.05, sink);
          patchScore({ score: 0 }, 1);
        }
        console.log("before", aggregate(events), evalOne(events[0], 1.05, sink), evalOne(events[1], 1.05, sink), evalOne(events[2], 1.05, sink));

        // 1. Monkey-patch depth-1 prototype method directly
        Payment.prototype.score = function(w) { return 777 + w * 10; };
        console.log("patch1", aggregate(events), evalOne(events[0], 2.0, sink));

        // 2. Monkey-patch depth-2 nested callee (`netAmount` called by `Refund.prototype.score`)
        Refund.prototype.netAmount = function() { return 500; };
        console.log("patch2", aggregate(events), evalOne(events[1], 1.5, sink));

        // 3. Monkey-patch via JIT-compiled helper (`FLAG_IS_PROTO` guard must bump `vm.proto_epoch`!)
        patchScore(Usage.prototype, function(w) { return 1234 + w * 100; });
        console.log("patch3", aggregate(events), evalOne(events[2], 1.5, sink));

        // 4. Instance-level shadowing on a single object (shape transition)
        events[0].score = function(w) { return -999 * w; };
        console.log("shadow", aggregate(events), evalOne(events[0], 1.0, sink), evalOne(events[3], 1.0, sink));
        "#,
    );
}

#[test]
fn spec_unboxing_and_deferred_bailout_soundness() {
    assert_parity(
        "spec_unboxing_deferred_bailout",
        r#"
        class RecA {
          constructor(amount, tenantId, settled, fee, meta) {
            this.amount = amount;
            this.tenantId = tenantId;
            this.settled = settled;
            this.fee = fee;
            this.kind = 1;
            this.pad = 0;
            this.meta = meta;
          }
          net() { return this.settled === 1 ? this.amount - this.fee : this.amount * 0.5; }
          val(w) { return this.net() * w + (this.tenantId % 17); }
        }

        class RecB {
          constructor(amount, tenantId, tier, meta) {
            this.tenantId = tenantId;
            this.amount = amount;
            this.kind = 2;
            this.pad1 = 0;
            this.pad2 = 0;
            this.pad3 = 0;
            this.tier = tier;
            this.meta = meta;
          }
          net() { return this.amount * (this.tier === 2 ? 0.9 : 1.0); }
          val(w) { return this.net() * w + 3; }
        }

        function agg(arr) {
          let gross = 0;
          let tfold = 0;
          let psum = 0;
          let wsum = 0;
          let c1 = 0;
          let c2 = 0;
          for (let i = 0; i < arr.length; i++) {
            const r = arr[i];
            gross += r.amount;
            tfold += r.tenantId;
            psum += r.meta.priority + r.meta.source;
            wsum += r.val(1.25);
            if (r.kind === 1) c1++; else c2++;
          }
          return [Math.round(gross * 100), tfold, psum, Math.round(wsum * 100), c1, c2].join(",");
        }

        const base = [];
        for (let i = 0; i < 40; i++) {
          if (i % 2 === 0) {
            base.push(new RecA(10.5 + i * 0.25, i + 1, i % 2, 1.25, { source: 1, priority: i % 4 }));
          } else {
            base.push(new RecB(20.5 + i * 0.5, i + 2, i % 3, { priority: i % 4, source: 2 }));
          }
        }

        // Warmup -> compiles SpecLoopPlan + LoopShapeSpec + AlwaysInt/AlwaysF64/AlwaysObjShape + deferred_bail
        for (let r = 0; r < 5; r++) {
          agg(base);
        }
        console.log("normal", agg(base));

        // Bailout 1: float injected into AlwaysInt slot (`tenantId`)
        const b1 = base.slice();
        b1[0] = new RecA(10.5, 3.5, 1, 1.25, { source: 1, priority: 2 });
        console.log("bail_float_in_int", agg(b1));

        // Bailout 2: integer injected into AlwaysF64 slot (`amount`)
        const b2 = base.slice();
        b2[0] = new RecA(50, 7, 1, 1.25, { source: 1, priority: 2 });
        console.log("bail_int_in_f64", agg(b2));

        // Bailout 3: negative tenantId hitting `tenantId % 17`
        const b3 = base.slice();
        b3[0] = new RecA(10.5, -25, 1, 1.25, { source: 1, priority: 2 });
        console.log("bail_neg_mod", agg(b3));

        // Bailout 4: i32 accumulator overflow in `tfold`
        const b4 = base.slice();
        b4[0] = new RecA(10.5, 2147483640, 1, 1.25, { source: 1, priority: 2 });
        console.log("bail_i32_ovf", agg(b4));

        // Bailout 5: unexpected child `meta` shape
        const b5 = base.slice();
        b5[0] = new RecA(10.5, 5, 1, 1.25, { extra: 9, priority: 3, source: 8 });
        console.log("bail_meta_shape", agg(b5));

        // Bailout 6: unseen receiver shape
        const b6 = base.slice();
        b6[0] = {
          amount: 12.5,
          tenantId: 4,
          kind: 1,
          meta: { source: 5, priority: 6 },
          val(w) { return 99 * w; }
        };
        console.log("bail_recv_shape", agg(b6));
        "#,
    );
}

#[test]
fn direct_jit_table_dispatch_for_mutating_poly_methods() {
    assert_parity(
        "direct_jit_table_dispatch",
        r#"
        class WorkerA {
          constructor(v) { this.v = v; this.hits = 0; }
          step(x) {
            this.hits = this.hits + 1;
            this.v = this.v + x;
            return this.v * 2 + this.hits;
          }
        }
        class WorkerB {
          constructor(v) { this.hits = 0; this.v = v; this.bias = 5; }
          step(x) {
            this.hits = this.hits + 1;
            this.v = this.v + x + this.bias;
            return this.v + this.hits * 3;
          }
        }
        class WorkerC {
          constructor(v) { this.tag = 9; this.v = v; this.hits = 0; }
          step(x) {
            this.hits = this.hits + 1;
            this.v = this.v + x * 2;
            return this.v - this.hits;
          }
        }

        function runAll(workers, x) {
          let sum = 0;
          for (let i = 0; i < workers.length; i++) {
            sum += workers[i].step(x);
          }
          return sum;
        }

        const ws = [];
        for (let i = 0; i < 30; i++) {
          if (i % 3 === 0) ws.push(new WorkerA(i));
          else if (i % 3 === 1) ws.push(new WorkerB(i));
          else ws.push(new WorkerC(i));
        }

        for (let r = 0; r < 6; r++) {
          runAll(ws, 3);
        }
        console.log("before_patch", runAll(ws, 4), ws[0].hits, ws[1].hits, ws[2].hits);

        // Overwrite prototype method after direct JIT dispatch has been compiled
        WorkerB.prototype.step = function(x) {
          this.hits = this.hits + 10;
          return this.v + x + 1000;
        };
        console.log("after_patch", runAll(ws, 4), ws[0].hits, ws[1].hits, ws[2].hits);
        "#,
    );
}

#[test]
fn fast_pos_mod_const_and_edge_cases() {
    assert_parity(
        "fast_pos_mod_const_edges",
        r#"
        class ModBox {
          constructor(x) { this.x = x; }
          rem17() { return this.x % 17; }
          remAll() {
            return (this.x % 1) + (this.x % 2) + (this.x % 3) + (this.x % 7)
              + (this.x % 16) + (this.x % 17) + (this.x % 100) + (this.x % 1000003);
          }
        }

        function sumMods(boxes) {
          let s = 0;
          for (let i = 0; i < boxes.length; i++) {
            const b = boxes[i];
            s += b.rem17() + b.remAll();
          }
          return s;
        }

        const vals = [0, 1, 2, 16, 17, 18, 99, 100, 101, 65535, 1000002, 1000003, 1000004, 2147483646, 2147483647];
        const boxes = [];
        for (let i = 0; i < vals.length; i++) {
          boxes.push(new ModBox(vals[i]));
        }
        for (let r = 0; r < 5; r++) {
          sumMods(boxes);
        }
        console.log("pos", sumMods(boxes));

        // Negative values must bail out cleanly and produce JS signed remainder
        const negBoxes = [new ModBox(-1), new ModBox(-17), new ModBox(-18), new ModBox(-1000004)];
        console.log("neg", sumMods(negBoxes));
        "#,
    );
}
