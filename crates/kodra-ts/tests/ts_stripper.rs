use kodra_ast::Interner;
use kodra_ts::{strip_typescript, strip_typescript_with_options, StripOptions, TsSpan};
use kodra_vm::modules::{eval_module_source, InMemoryModuleLoader};
use kodra_vm::Vm;

fn eval_ts(src: &str) -> String {
    let out = strip_typescript(src).unwrap_or_else(|e| panic!("strip failed: {e}\nsrc:\n{src}"));
    // Verify line counts ALWAYS match 1:1!
    assert_eq!(
        out.code.matches('\n').count(),
        src.matches('\n').count(),
        "line count mismatch!\nORIG:\n{src}\nOUT:\n{}",
        out.code
    );
    if out.is_byte_identity {
        assert_eq!(
            out.code.len(),
            src.len(),
            "byte-identity output length mismatch!\nORIG:\n{src}\nOUT:\n{}",
            out.code
        );
    }
    let mut vm = Vm::new();
    vm.capture_output = true;
    vm.eval(&out.code)
        .unwrap_or_else(|e| panic!("vm.eval failed: {e}\nORIG:\n{src}\nOUT:\n{}", out.code));
    vm.output_lines.join("\n")
}

fn parse_ts_module(src: &str) -> kodra_ts::StripOutput {
    let out = strip_typescript(src).unwrap_or_else(|e| panic!("strip failed: {e}\nsrc:\n{src}"));
    assert_eq!(
        out.code.matches('\n').count(),
        src.matches('\n').count(),
        "module line count mismatch!\nORIG:\n{src}\nOUT:\n{}",
        out.code
    );
    let mut interner = Interner::new();
    kodra_parser::parse_module(&out.code, &mut interner)
        .unwrap_or_else(|e| panic!("parse_module failed: {e}\nORIG:\n{src}\nOUT:\n{}", out.code));
    out
}

#[test]
fn basic_annotations_destructuring_and_byte_identity() {
    let src = r#"
const x: number = 42;
let y!: string;
y = "hello";
const { a, b: renamed = 10 }: { a: number; b?: number } = { a: 5 };
const [first, ...rest]: [number, ...string[]] = [1, "x", "y"];
function add(a: number, b: number = 1, ...extra: number[]): number {
    return a + b + extra.reduce((acc: number, v: number): number => acc + v, 0);
}
console.log(x, y, a, renamed, first, rest.join(","), add(2, 3, 4, 5));
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity, "pure erasure must be 1:1 byte identity");
    assert!(out.offset_segments.is_empty());
    // Byte offset of `console.log` must be IDENTICAL!
    let orig_pos = src.find("console.log").unwrap();
    let out_pos = out.code.find("console.log").unwrap();
    assert_eq!(orig_pos, out_pos);
    assert_eq!(eval_ts(src), "42 hello 5 10 1 x,y 14");
}

#[test]
fn utf8_multibyte_erasure_preserves_exact_byte_offsets() {
    // Non-ASCII characters inside erased types MUST be replaced with equal UTF-8 byte count!
    let src = "type 类型<参数> = { descrição: string; café: number };\nconst valor: 类型<number> = { descrição: \"ok\", café: 7 };\nconsole.log(valor.café);\n";
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(out.code.len(), src.len());
    assert_eq!(src.find("console.log"), out.code.find("console.log"));
    assert_eq!(eval_ts(src), "7");
}

#[test]
fn this_parameter_and_optional_params_and_predicates() {
    let src = r#"
function greet(this: { name: string }, greeting?: string): string {
    return (greeting ?? "Hi") + " " + this.name;
}
function onlyThis(this: { v: number }): number {
    return this.v * 2;
}
function isStr(x: unknown): x is string {
    return typeof x === "string";
}
function assertNonNull(x: unknown): asserts x is object {
    if (x == null) throw new Error("null!");
}
const obj = { name: "Kodra", v: 21 };
assertNonNull(obj);
console.log(greet.call(obj, "Ola"), greet.call(obj), onlyThis.call(obj), isStr("a"), isStr(1));
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(eval_ts(src), "Ola Kodra Hi Kodra 42 true false");
}

#[test]
fn interfaces_type_aliases_declare_and_overloads() {
    let src = r#"
interface Animal<T = string> {
    readonly id: number;
    name: T;
    speak(): string;
    [key: string]: unknown;
}
interface Dog extends Animal<string> {
    breed: string;
}
type Result<T> = T extends Promise<infer U> ? U : T;
type Flags<T> = {
    +readonly [K in keyof T as `has_${string & K}`]-?: boolean;
};
type EventName = `on${Capitalize<string>}`;
type Imported = import("./model").User;
declare const __EXTERNAL__: number;
declare function externalFn(x: number): void;
declare class ExternalClass {
    x: number;
    foo(): void;
}
declare namespace GlobalNS {
    export const version: string;
}
declare module "virtual-mod" {
    export default function(): void;
}
declare global {
    interface Window { __kodra?: boolean; }
}
function double(x: number): number;
function double(x: string): string;
function double(x: number | string): number | string {
    return typeof x === "number" ? x * 2 : x + x;
}
console.log(double(21), double("ha"));
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(eval_ts(src), "42 haha");
}

#[test]
fn asi_barriers_prevent_statement_merging() {
    // Classic ASI traps from GPT-6.3-Astra review!
    let src = r#"
let log = []
function run() { log.push("run") }
function next() { return () => log.push("next") }
run()
type T = number
(next)()()
const values = [10, 20]
interface Result { id: number }
[1, 2].forEach(v => log.push("i" + v))
console.log(log.join(","), values.length)
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(eval_ts(src), "run,next,i1,i2 2");
}

#[test]
fn multiline_arrow_return_type_relocates_newlines_safely() {
    let src = r#"
const fn1 = (x: number):
    number => x + 1;
const fn2 = (a: number, b: number):
    Promise<number> |
    number =>
        a + b;
console.log(fn1(41), fn2(10, 32));
"#;
    let out = strip_typescript(src).unwrap();
    assert_eq!(out.code.matches('\n').count(), src.matches('\n').count());
    assert_eq!(eval_ts(src), "42 42");
    // Verify offset mapping maps `console.log` back to exact original offset!
    let orig_pos = src.find("console.log").unwrap() as u32;
    let exec_pos = out.code.find("console.log").unwrap() as u32;
    assert_eq!(out.map_offset(exec_pos), orig_pos);
}

#[test]
fn generics_vs_comparisons_and_instantiation_expressions() {
    let src = r#"
function identity<const T>(x: T): T { return x; }
function pair<A, B>(a: A, b: B): [A, B] { return [a, b]; }
const arrow1 = <T,>(x: T): T => x;
const arrow2 = <T extends Record<string, unknown>>(x: T): T => x;
const arrow3 = async <T,>(x: T): Promise<T> => x;
const tag = <T,>(strings: TemplateStringsArray, val: T): string => strings[0] + String(val);

const x = 1, y = 2, z = 0;
const cmp1 = x < y && y > z;
const cmp2 = (x < y) > z;
const cmp3 = x < y >= false;
const cmp4 = 16 >> 2;
const cmp5 = x < y ? 10 : 20;

const c1 = pair<string, Map<string, Array<number>>>("k", new Map<string, Array<number>>());
const obj = { method: <T,>(v: T): T => v };
const c2 = obj?.method<number>(99);
const c3 = identity?.<string>("opt");
const c4 = tag<number>`val=${7}`;
const makeId = identity<string>;
const c5 = makeId("inst");
const c6 = arrow1<number>(5) + (arrow2<{ n: number }>({ n: 3 }).n);

console.log(cmp1, cmp2, cmp3, cmp4, cmp5, c1[0], c2, c3, c4, c5, c6);
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(eval_ts(src), "true true true 4 10 k 99 opt val=7 inst 8");
}

#[test]
fn as_satisfies_non_null_and_asi_newlines() {
    let src = r#"
interface Config { mode: string; retries: number }
const cfg = { mode: "prod", retries: 3 } as const satisfies Config;
const num = ("42" as unknown as string).length;
const arr: Array<number | null> = [10, 20];
const sum = arr[0]! + arr[1]!;
const notEq = (1 != 2) && (1 !== 2) && !false;
const nested = { a: { b: (n: number) => n * 2 } };
const v = nested!.a!.b!(21);

// Line terminator before `as` / `satisfies` / `!` must NOT treat them as TS postfix ops!
let a = 1
let as = 2
let flag = true
a
!flag
console.log(cfg.mode, cfg.retries, num, sum, notEq, v, as);
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(eval_ts(src), "prod 3 2 30 true 42 2");
}

#[test]
fn regexp_division_templates_and_comments_never_corrupted() {
    let src = r#"
const ok: boolean = true;
let matched: boolean = false;
if (ok) matched = /a:b<T> as number/.test("a:b<T> as number");
const n: number = (100 + 20) / 3 / 4;
const r: RegExp = /[<>:!{}]/g;
const t: string = `${/a:b/.test("a:b") ? ("yes" as string) : ("no" as string)}`;
const u: string = `${`${("deep" as string)}`}`;
// comment with interface Foo { x: number } and <T>
/* block comment
   type Bar = string;
   enum Fake { A }
*/
const s: string = "const x: number = 1; enum Fake { A }";
console.log(matched, n, r.test("<"), t, u, s.includes("enum"));
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(eval_ts(src), "true 10 true yes deep true");
}

#[test]
fn contextual_keywords_as_identifiers_properties_and_methods() {
    let src = r#"
const type = 123;
const as = 456;
const satisfies = true;
const interface = "iface";
const declare = "decl";
const obj = {
    type: "invoice",
    readonly: false,
    abstract: 42,
    as: "field",
};
const { type: kind } = obj;
const ternary = satisfies ? type : as;
class Example {
    public = 1;
    readonly() { return 2; }
    abstract() { return 3; }
    private() { return 4; }
    override() { return 5; }
}
let lblOut = 0;
label: for (let i = 0; i < 3; i++) {
    lblOut = i;
    if (i === 1) break label;
}
const ex = new Example();
console.log(type, as, interface, declare, kind, obj.readonly, obj.abstract, ternary, ex.public, ex.readonly(), ex.abstract(), ex.private(), ex.override(), lblOut);
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(eval_ts(src), "123 456 iface decl invoice false 42 123 1 2 3 4 5 1");
}

#[test]
fn class_modifiers_abstract_declare_overloads_and_fields() {
    let src = r#"
abstract class Base<T> {
    public readonly id: number = 1;
    protected secret!: string;
    declare ambientOnly: number;
    abstract compute(x: T): T;
    [key: string]: unknown;
    helper(x: number): number;
    helper(x: string): string;
    helper(x: number | string): number | string {
        return x;
    }
}
interface Runner { run(): number }
class Impl extends Base<number> implements Runner {
    #count: number = 10;
    constructor() {
        super();
    }
    override compute(x: number): number {
        return x + this.#count;
    }
    run(): number {
        return this.compute(this.id) + (this.helper(5) as number);
    }
}
const inst = new Impl();
console.log(inst.run(), "ambientOnly" in inst, inst.id);
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(eval_ts(src), "16 false 1");
}

#[test]
fn parameter_properties_base_and_simple_derived() {
    let src = r#"
class Point {
    constructor(
        public x: number,
        private readonly y: number = 10,
        protected label?: string,
    ) {}
    sum(): number {
        return this.x + this.y;
    }
}
class NamedPoint extends Point {
    constructor(x: number, y: number, public readonly tag: string) {
        super(x, y, tag);
    }
    describe(): string {
        return `${this.tag}:${this.sum()}`;
    }
}
const p = new Point(5);
const np = new NamedPoint(3, 4, "P");
console.log(p.x, p.sum(), np.tag, np.describe());
"#;
    let out = strip_typescript(src).unwrap();
    assert_eq!(out.code.matches('\n').count(), src.matches('\n').count());
    assert_eq!(eval_ts(src), "5 15 P P:7");
    // Verify offset mapping after lowered constructor maps `console.log` back accurately!
    let orig_pos = src.find("console.log").unwrap() as u32;
    let exec_pos = out.code.find("console.log").unwrap() as u32;
    assert_eq!(out.map_offset(exec_pos), orig_pos);
}

#[test]
fn parameter_properties_conditional_super_fails_explicitly() {
    let src = r#"
class Base { constructor(public a: number) {} }
class Bad extends Base {
    constructor(flag: boolean, public extra: string) {
        if (flag) {
            super(1);
        } else {
            super(2);
        }
    }
}
"#;
    let err = strip_typescript(src).unwrap_err();
    assert_eq!(err.code, "KODRA_E2002");
    assert!(err.message.contains("super"));
    assert!(err.hint.is_some());
}

#[test]
fn enums_numeric_string_bitflags_side_effects_and_shadowing() {
    let src = r#"
let sideCalls = 0;
function sideEffect(): number {
    sideCalls++;
    return 77;
}
enum Dir {
    Up,
    Down = 5,
    Left,
    Right,
}
enum Flags {
    None = 0,
    Read = 1 << 0,
    Write = 1 << 1,
    ReadWrite = Read | Write,
    Next,
}
enum HttpStatus {
    Ok = "OK",
    NotFound = "NOT_FOUND",
}
enum Tricky {
    A = 1,
    B = (() => {
        const A = 40;
        return A + 2;
    })(),
    C = sideEffect(),
    D = A + 9,
}
console.log(
    Dir.Up, Dir.Down, Dir.Left, Dir.Right, Dir[0], Dir[6],
    Flags.ReadWrite, Flags.Next,
    HttpStatus.Ok, HttpStatus["OK"],
    Tricky.A, Tricky.B, Tricky.C, Tricky[77], Tricky.D, sideCalls
);
"#;
    let out = strip_typescript(src).unwrap();
    assert_eq!(out.code.matches('\n').count(), src.matches('\n').count());
    assert_eq!(
        eval_ts(src),
        "0 5 6 7 Up Left 3 4 OK undefined 1 42 77 C 10 1"
    );
    // Verify `sideEffect()` inside enum maps to exact original span!
    let orig_se = src.find("sideEffect()").unwrap() as u32;
    let exec_se = out.code.find("sideEffect()").unwrap() as u32;
    assert_eq!(out.map_offset(exec_se), orig_se);
    // And code after enum maps back to exact original offset!
    let orig_log = src.find("console.log").unwrap() as u32;
    let exec_log = out.code.find("console.log").unwrap() as u32;
    assert_eq!(out.map_offset(exec_log), orig_log);
}

#[test]
fn imports_and_exports_type_erasure_and_verbatim_module_syntax() {
    let mod_a = r#"
export interface User { id: number; name: string }
export type ID = number;
export enum Role { Admin = "ADMIN", Guest = "GUEST" }
export const type = "value-named-type";
export function greet(u: User): string {
    return `${u.name}#${u.id}`;
}
export type { User as UserAlias };
export { type ID as IdOnly, Role as UserRole };
"#;
    let mod_b = r#"
import type { User, ID } from "./a.ts";
import type DefaultType from "./nonexistent_types_only.ts";
import { type UserAlias, greet, type as renamedType, UserRole } from "./a.ts";
import { type IdOnly } from "./a.ts";
export const out: string = `${greet({ id: 7 as ID, name: "Ian" } as User)}:${renamedType}:${UserRole.Admin}`;
"#;

    let stripped_a = parse_ts_module(mod_a);
    let stripped_b = parse_ts_module(mod_b);
    assert!(stripped_b.is_byte_identity);

    let mut loader = InMemoryModuleLoader::new();
    loader.insert("./a.ts", stripped_a.code);
    loader.insert("./b.ts", stripped_b.code.clone());

    let mut vm = Vm::new();
    vm.module_state.loader = Some(Box::new(loader));
    let ns_oid = eval_module_source(&mut vm, "./b.ts", &stripped_b.code).unwrap();
    let atom = vm.interner.intern("out");
    let val = vm.heap.get_own_prop(ns_oid, atom).unwrap();
    assert_eq!(vm.val_to_rust_string(val), "Ian#7:value-named-type:ADMIN");
}

#[test]
fn catch_annotation_and_object_methods() {
    let src = r#"
const svc = {
    compute<T>(x: T): T { return x; },
    get version(): number { return 4; },
};
let caught = "";
try {
    throw new Error("boom");
} catch (e: unknown) {
    caught = (e as Error).message;
}
console.log(svc.compute<string>("ok"), svc.version, caught);
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    assert_eq!(eval_ts(src), "ok 4 boom");
}

#[test]
fn explicit_errors_for_unsupported_constructs() {
    // 1. Runtime namespace
    let e1 = strip_typescript("namespace Foo { export const x = 1; }").unwrap_err();
    assert_eq!(e1.code, "KODRA_E2002");

    // 2. Decorators
    let e2 = strip_typescript("@sealed class Foo {}").unwrap_err();
    assert_eq!(e2.code, "KODRA_E2002");

    // 3. Angle-bracket assertion / JSX
    let e3 = strip_typescript("const x = <number>y;").unwrap_err();
    assert_eq!(e3.code, "KODRA_E2002");

    // 4. export = / import =
    let e4 = strip_typescript("export = foo;").unwrap_err();
    assert_eq!(e4.code, "KODRA_E2002");
    let e5 = strip_typescript("import fs = require('fs');").unwrap_err();
    assert_eq!(e5.code, "KODRA_E2002");

    // 5. .d.ts and .tsx filenames rejected cleanly
    let e6 = strip_typescript_with_options(
        "export interface A {}",
        &StripOptions {
            filename: Some("types.d.ts".into()),
        },
    )
    .unwrap_err();
    assert_eq!(e6.code, "KODRA_E2002");

    let e7 = strip_typescript_with_options(
        "const el = <div />;",
        &StripOptions {
            filename: Some("App.tsx".into()),
        },
    )
    .unwrap_err();
    assert_eq!(e7.code, "KODRA_E2002");
}

#[test]
fn adversarial_many_lt_does_not_hang_or_misparse() {
    // 200 chained `<` comparisons must stay linear and not misparse as generics!
    let mut expr = String::from("const ok = 0");
    for i in 1..=200 {
        expr.push_str(&format!(" < {i}"));
    }
    expr.push_str(";\nconsole.log(ok);\n");
    let out = strip_typescript(&expr).unwrap();
    assert!(out.is_byte_identity);
    assert!(!out.has_ts_syntax);
    assert_eq!(eval_ts(&expr), "true");
}

#[test]
fn map_span_on_synthetic_and_linear_segments() {
    let src = "enum E { A = 1 }\nconst z: number = E.A;\n";
    let out = strip_typescript(src).unwrap();
    let orig_z = src.find("const z").unwrap() as u32;
    let exec_z = out.code.find("const z").unwrap() as u32;
    let mapped = out.map_span(TsSpan::new(exec_z, exec_z + 7));
    assert_eq!(mapped, TsSpan::new(orig_z, orig_z + 7));
}
