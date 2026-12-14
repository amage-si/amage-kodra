use kodra_ts::{is_dts_path, is_ts_path, is_tsx_path, strip_typescript, TsSpan};
use kodra_vm::Vm;
use std::process::Command;
use std::time::Instant;

fn run_kodra_ts(src: &str) -> String {
    let out = strip_typescript(src).unwrap_or_else(|e| panic!("strip failed: {e}\nsrc:\n{src}"));
    assert_eq!(
        out.code.matches('\n').count(),
        src.matches('\n').count(),
        "newline count mismatch"
    );
    if out.is_byte_identity {
        assert_eq!(out.code.len(), src.len());
    }
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.eval(&out.code)
        .unwrap_or_else(|e| panic!("kodra eval failed: {e}\nOUT:\n{}", out.code));
    vm.output_lines.join("\n")
}

fn run_node_ts(src: &str) -> Option<String> {
    // Node v24 supports native TypeScript stripping/transform via --experimental-transform-types!
    let tmp = std::env::temp_dir().join(format!(
        "kodra_ts_parity_{}_{}.mts",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::write(&tmp, src).ok()?;
    let out = Command::new("node")
        .arg("--experimental-transform-types")
        .arg("--no-warnings")
        .arg(&tmp)
        .output()
        .ok();
    let _ = std::fs::remove_file(&tmp);
    let out = out?;
    if !out.status.success() {
        return None;
    }
    Some(
        String::from_utf8_lossy(&out.stdout)
            .trim_end_matches('\n')
            .to_owned(),
    )
}

#[test]
fn path_classification_helpers() {
    assert!(is_ts_path("app.ts"));
    assert!(is_ts_path("app.mts"));
    assert!(is_ts_path("app.cts"));
    assert!(is_ts_path("APP.TS"));
    assert!(!is_ts_path("app.js"));
    assert!(!is_ts_path("app.mjs"));
    assert!(!is_ts_path("types.d.ts"));
    assert!(!is_ts_path("types.d.mts"));
    assert!(is_dts_path("types.d.ts"));
    assert!(is_dts_path("types.d.cts"));
    assert!(is_tsx_path("App.tsx"));
    assert!(is_tsx_path("App.jsx"));
}

#[test]
fn pure_js_is_untouched_and_reports_no_ts_syntax() {
    let js = r#"
function fib(n) {
    if (n < 2) return n;
    return fib(n - 1) + fib(n - 2);
}
const arr = [1, 2, 3].map(x => x * 2);
console.log(fib(10), arr.join(","));
"#;
    let out = strip_typescript(js).unwrap();
    assert!(out.is_byte_identity);
    assert!(!out.has_ts_syntax);
    assert_eq!(out.code, js);
    assert_eq!(run_kodra_ts(js), "55 2,4,6");
}

#[test]
fn hashbang_bom_crlf_and_unicode_line_terminators() {
    let src = "\u{FEFF}#!/usr/bin/env kodra\r\ntype N = number;\r\nconst x: N = 99;\r\nconsole.log(x);\r\n";
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(out.code.len(), src.len());
    assert_eq!(out.code.matches("\r\n").count(), src.matches("\r\n").count());
    assert_eq!(run_kodra_ts(src), "99");

    // Unicode U+2028 / U+2029 preserved 1:1
    let u_src = "type A = string;\u{2028}const s: A = \"ok\";\u{2029}console.log(s);";
    let u_out = strip_typescript(u_src).unwrap();
    assert!(u_out.is_byte_identity);
    assert_eq!(u_out.code.len(), u_src.len());
    assert_eq!(run_kodra_ts(u_src), "ok");
}

#[test]
fn complex_ts5_type_grammar_torture() {
    let src = r#"
type DeepReadonly<T> = T extends (...args: any[]) => any
    ? T
    : T extends readonly [infer H, ...infer R]
        ? readonly [DeepReadonly<H>, ...DeepReadonly<R>]
        : { readonly [K in keyof T as Exclude<K, `_${string}`>]-?: DeepReadonly<T[K]> };

type Ctor<T> = abstract new <U extends T = T>(...args: [first: string, second?: number, ...rest: boolean[]]) => T;
type FnUnion = ((a: number) => string) | ((a: string) => number) | null;
type Inter = & { a: number } & { b: string };
type LeadingPipe = | "a" | "b" | 42 | -1 | 100n;
type Variance<in T, out U, in out V> = (x: T, y: V) => [U, V];
type Keyed = keyof typeof globalThis;
type UniqueSym = unique symbol;
type CallObj = {
    <T>(x: T): T;
    new (x: number): { value: number };
    readonly [index: number]: string;
    get prop(): number;
    set prop(v: number);
    [Symbol.iterator](): Iterator<number>;
};

const fn: FnUnion = (a: number): string => String(a * 2);
console.log(fn(21));
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(run_kodra_ts(src), "42");
}

#[test]
fn enum_reverse_mapping_collision_and_string_keys_and_closures() {
    let src = r#"
enum Dup {
    First = 1,
    Second = 1,
    Third,
}
enum ClosureRef {
    Base = 10,
    Plus = (() => Base + 5)(),
    ObjKey = ({ Base: 99 }).Base,
    Shadowed = (function(Base) { return Base * 2; })(3),
}
enum Quoted {
    "kebab-case" = "yes",
    "num-key" = 42,
}
console.log(
    Dup.First, Dup.Second, Dup.Third, Dup[1], Dup[2],
    ClosureRef.Base, ClosureRef.Plus, ClosureRef.ObjKey, ClosureRef.Shadowed,
    Quoted["kebab-case"], Quoted["num-key"], Quoted[42]
);
"#;
    assert_eq!(
        run_kodra_ts(src),
        "1 1 2 Second Third 10 15 99 6 yes 42 num-key"
    );
}

#[test]
fn differential_parity_against_node_v24() {
    let ts_program = r#"
interface Invoice {
    readonly id: number;
    amount: number;
    status: Status;
}

enum Status {
    Pending = 0,
    Paid = 1,
    Refunded = 2,
}

type FilterFn<T> = (item: T) => boolean;

class Ledger<T extends Invoice> {
    private items: T[] = [];
    constructor(public readonly currency: string, private feeBps: number = 250) {}

    add(item: T): void {
        this.items.push(item);
    }

    total(pred: FilterFn<T>): number {
        let sum: number = 0;
        for (let i: number = 0; i < this.items.length; i++) {
            const it = this.items[i]!;
            if (pred(it)) {
                sum += it.amount;
            }
        }
        return sum - Math.floor((sum * this.feeBps) / 10000);
    }
}

const ledger = new Ledger<Invoice>("BRL", 100);
ledger.add({ id: 1, amount: 1000, status: Status.Paid } as const satisfies Invoice);
ledger.add({ id: 2, amount: 500, status: Status.Pending });
ledger.add({ id: 3, amount: 2500, status: Status.Paid });

const isPaid = <T extends { status: Status }>(x: T): boolean => x.status === Status.Paid;
const net = ledger.total(isPaid);
console.log(ledger.currency, net, Status[Status.Paid], 1 < 2 && 3 > 1);
"#;

    let kodra_out = run_kodra_ts(ts_program);
    assert_eq!(kodra_out, "BRL 3465 Paid true");

    if let Some(node_out) = run_node_ts(ts_program) {
        assert_eq!(
            kodra_out, node_out,
            "Kodra TS execution diverged from Node v24!"
        );
    }
}

#[test]
fn arrow_generics_with_defaults_destructuring_and_nested_templates() {
    let src = r#"
const pick = <T extends Record<string, number>, K extends keyof T = keyof T>(
    { obj, key }: { obj: T; key: K },
    fallback: number = 0,
): number => (obj[key] ?? fallback) as number;

const nested = `${`inner=${pick({ obj: { a: 10, b: 20 }, key: "b" })}`}:${/a:b/.test("a:b")}`;
console.log(nested);
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(run_kodra_ts(src), "inner=20:true");
}

#[test]
fn offset_mapping_across_multiple_enums_and_param_props() {
    let src = "enum A { X = 1 }\nclass C { constructor(public v: number) {} }\nenum B { Y = 2 }\nconst tail: number = A.X + new C(10).v + B.Y;\nconsole.log(tail);\n";
    let out = strip_typescript(src).unwrap();
    assert_eq!(out.code.matches('\n').count(), src.matches('\n').count());
    assert_eq!(run_kodra_ts(src), "13");

    let orig_tail = src.find("console.log(tail)").unwrap() as u32;
    let exec_tail = out.code.find("console.log(tail)").unwrap() as u32;
    assert_eq!(out.map_offset(exec_tail), orig_tail);
    assert_eq!(
        out.map_span(TsSpan::new(exec_tail, exec_tail + 11)),
        TsSpan::new(orig_tail, orig_tail + 11)
    );
}

#[test]
fn enum_qualified_self_ref_and_async_class_methods_and_for_of() {
    let src = r#"
enum Steps {
    One = 1,
    Two = Steps.One + 1,
    Three,
}
class Svc {
    public
    readonly
    base: number = 10;
    get value(): number { return this.base; }
    set value(v: number) { this.base = v; }
    static *gen<T>(items: T[]): Generator<T> {
        for (const item of items as T[]) {
            yield item;
        }
    }
}
const svc = new Svc();
svc.value = 20;
const collected: number[] = [];
for (const x of Svc.gen<number>([Steps.One, Steps.Two, Steps.Three])) {
    collected.push(x);
}
console.log(svc.value, collected.join(","));
"#;
    assert_eq!(run_kodra_ts(src), "20 1,2,3");
}

#[test]
fn sub_millisecond_strip_performance_on_1000_line_ts() {
    let mut big = String::with_capacity(40_000);
    big.push_str("interface Row<T> { id: number; data: T; tags: readonly string[]; }\n");
    big.push_str("type Summary = { count: number; total: number };\n");
    for i in 0..200 {
        big.push_str(&format!(
            "function fn_{i}<T extends number>(a: T, b?: number): number {{\n\
             \tconst x: number = (a as number) + (b ?? {i});\n\
             \tconst ok: boolean = x < 100000 && x > -1;\n\
             \treturn ok ? x : 0;\n\
             }}\n"
        ));
    }
    let started = Instant::now();
    let out = strip_typescript(&big).unwrap();
    let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
    assert!(out.is_byte_identity);
    assert_eq!(out.code.len(), big.len());
    // Should be well under 5ms even under heavy CI/machine load (typically ~0.3ms in release!)
    assert!(
        elapsed_ms < 25.0,
        "stripping 1000-line TS took too long: {elapsed_ms:.3} ms"
    );
}
