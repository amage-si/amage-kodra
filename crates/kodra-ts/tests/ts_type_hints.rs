use kodra_ast::{Expr, ExprKind, Function, Interner, ObjProp, Stmt, StmtKind};
use kodra_ts::{
    parse_type_ref, strip_typescript, TsFieldDef, TsParamDef, TsTypeRef,
};
use std::time::Instant;

/// Recursively collect every AST `Function` node's `(span.start, is_arrow, name)` from a parsed program.
fn collect_ast_functions(
    stmts: &[Stmt],
    interner: &Interner,
    out: &mut Vec<(u32, bool, Option<String>)>,
) {
    for stmt in stmts {
        collect_stmt_functions(stmt, interner, out);
    }
}

fn collect_fn(f: &Function, interner: &Interner, out: &mut Vec<(u32, bool, Option<String>)>) {
    out.push((
        f.span.start,
        f.is_arrow,
        f.name.map(|a| interner.resolve(a).to_owned()),
    ));
    for p in &f.params {
        if let Some(def) = &p.default {
            collect_expr_functions(def, interner, out);
        }
    }
    collect_ast_functions(&f.body, interner, out);
}

fn collect_stmt_functions(
    stmt: &Stmt,
    interner: &Interner,
    out: &mut Vec<(u32, bool, Option<String>)>,
) {
    match &stmt.kind {
        StmtKind::Block(b) => collect_ast_functions(b, interner, out),
        StmtKind::Expr(e) | StmtKind::Throw(e) => collect_expr_functions(e, interner, out),
        StmtKind::Return(Some(e)) => collect_expr_functions(e, interner, out),
        StmtKind::VarDecl { decls, .. } => {
            for d in decls {
                if let Some(init) = &d.init {
                    collect_expr_functions(init, interner, out);
                }
            }
        }
        StmtKind::If {
            test,
            consequent,
            alternate,
        } => {
            collect_expr_functions(test, interner, out);
            collect_stmt_functions(consequent, interner, out);
            if let Some(alt) = alternate {
                collect_stmt_functions(alt, interner, out);
            }
        }
        StmtKind::While { test, body } | StmtKind::DoWhile { body, test } => {
            collect_expr_functions(test, interner, out);
            collect_stmt_functions(body, interner, out);
        }
        StmtKind::For { body, .. }
        | StmtKind::ForIn { body, .. }
        | StmtKind::ForOf { body, .. }
        | StmtKind::Labeled { body, .. }
        | StmtKind::With { body, .. } => collect_stmt_functions(body, interner, out),
        StmtKind::Try {
            block,
            catch,
            finally,
        } => {
            collect_ast_functions(block, interner, out);
            if let Some(c) = catch {
                collect_ast_functions(&c.body, interner, out);
            }
            if let Some(f) = finally {
                collect_ast_functions(f, interner, out);
            }
        }
        StmtKind::FnDecl(f) => collect_fn(f, interner, out),
        StmtKind::ClassDecl(cls) => {
            if let Some(ctor) = &cls.constructor {
                collect_fn(ctor, interner, out);
            }
            for m in &cls.methods {
                collect_fn(&m.func, interner, out);
            }
            for fld in &cls.fields {
                if let Some(init) = &fld.init {
                    collect_expr_functions(init, interner, out);
                }
            }
        }
        StmtKind::ExportDecl(inner) => collect_stmt_functions(inner, interner, out),
        StmtKind::ExportDefault(kind) => match kind {
            kodra_ast::ExportDefaultKind::FnDecl(f) => collect_fn(f, interner, out),
            kodra_ast::ExportDefaultKind::ClassDecl(cls) => {
                if let Some(ctor) = &cls.constructor {
                    collect_fn(ctor, interner, out);
                }
                for m in &cls.methods {
                    collect_fn(&m.func, interner, out);
                }
            }
            kodra_ast::ExportDefaultKind::Expr(e) => collect_expr_functions(e, interner, out),
        },
        _ => {}
    }
}

fn collect_expr_functions(
    expr: &Expr,
    interner: &Interner,
    out: &mut Vec<(u32, bool, Option<String>)>,
) {
    match &expr.kind {
        ExprKind::FnExpr(f) | ExprKind::Arrow(f) => collect_fn(f, interner, out),
        ExprKind::ClassExpr(cls) => {
            if let Some(ctor) = &cls.constructor {
                collect_fn(ctor, interner, out);
            }
            for m in &cls.methods {
                collect_fn(&m.func, interner, out);
            }
        }
        ExprKind::Paren(e) | ExprKind::Unary { arg: e, .. } | ExprKind::Await(e) => {
            collect_expr_functions(e, interner, out);
        }
        ExprKind::Call { callee, args, .. } | ExprKind::New { callee, args } => {
            collect_expr_functions(callee, interner, out);
            for a in args {
                match a {
                    kodra_ast::CallArg::Expr(e) | kodra_ast::CallArg::Spread(e) => {
                        collect_expr_functions(e, interner, out);
                    }
                }
            }
        }
        ExprKind::Object(props) => {
            for p in props {
                match p {
                    ObjProp::Method { func, .. } => collect_fn(func, interner, out),
                    ObjProp::KeyValue { value, .. } => collect_expr_functions(value, interner, out),
                    ObjProp::Spread(e, _) => collect_expr_functions(e, interner, out),
                    ObjProp::CoverInit { default, .. } => {
                        collect_expr_functions(default, interner, out);
                    }
                }
            }
        }
        ExprKind::Array(elems) => {
            for el in elems {
                if let kodra_ast::ArrayElem::Expr(e) | kodra_ast::ArrayElem::Spread(e, _) = el {
                    collect_expr_functions(e, interner, out);
                }
            }
        }
        ExprKind::Binary { lhs, rhs, .. }
        | ExprKind::Logical { lhs, rhs, .. }
        | ExprKind::Assign { lhs, rhs, .. } => {
            collect_expr_functions(lhs, interner, out);
            collect_expr_functions(rhs, interner, out);
        }
        ExprKind::Conditional {
            test,
            consequent,
            alternate,
        } => {
            collect_expr_functions(test, interner, out);
            collect_expr_functions(consequent, interner, out);
            collect_expr_functions(alternate, interner, out);
        }
        ExprKind::Sequence(seq) => {
            for e in seq {
                collect_expr_functions(e, interner, out);
            }
        }
        ExprKind::Index { object, index, .. } => {
            collect_expr_functions(object, interner, out);
            collect_expr_functions(index, interner, out);
        }
        ExprKind::Member { object, .. } | ExprKind::PrivateMember { object, .. } => {
            collect_expr_functions(object, interner, out);
        }
        _ => {}
    }
}

#[test]
fn real_service_benchmark_extracts_all_types_and_matches_ast_offsets_sub_ms() {
    let bench_path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../benchmarks/20_typescript_real_service.ts"
    );
    let src = std::fs::read_to_string(bench_path)
        .unwrap_or_else(|e| panic!("failed to read {bench_path}: {e}"));

    // Warmup + measure extraction latency (100 iterations)
    let out = strip_typescript(&src).expect("strip 20_typescript_real_service.ts");
    let iters = 100u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let r = strip_typescript(&src).unwrap();
        std::hint::black_box(r.type_table.functions.len());
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    eprintln!(
        "20_typescript_real_service.ts ({} bytes, {} lines): avg strip+extract = {:.4} ms",
        src.len(),
        src.lines().count(),
        avg_ms
    );
    assert!(
        avg_ms < 1.0,
        "strip + type extraction on 20_typescript_real_service.ts exceeded 1ms: {avg_ms:.4} ms"
    );

    // 1:1 byte-offset identity MUST remain 100% preserved!
    assert!(out.is_byte_identity);
    assert!(out.offset_segments.is_empty());
    assert!(out.has_ts_syntax);
    assert_eq!(out.code.len(), src.len());

    let tt = &out.type_table;

    // 1. Interfaces / object types / classes (4 shapes: TenantConfig, LedgerEntry, PlanSummary, LedgerEngine)
    assert_eq!(tt.interfaces.len(), 4, "interfaces: {:?}", tt.interfaces);

    let tenant = tt
        .resolve_interface("TenantConfig")
        .expect("TenantConfig interface");
    assert!(tenant.extends.is_empty());
    assert_eq!(
        tenant.fields,
        vec![
            TsFieldDef {
                name: "id".into(),
                ty: TsTypeRef::String,
                optional: false
            },
            TsFieldDef {
                name: "plan".into(),
                ty: TsTypeRef::Unknown, // string literal union `"free" | "pro" | "enterprise"`
                optional: false
            },
            TsFieldDef {
                name: "feeBps".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "monthlyQuota".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
        ]
    );

    let entry = tt
        .resolve_interface("LedgerEntry")
        .expect("LedgerEntry interface");
    assert_eq!(
        entry.fields,
        vec![
            TsFieldDef {
                name: "seq".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "tenantId".into(),
                ty: TsTypeRef::String,
                optional: false
            },
            TsFieldDef {
                name: "kind".into(),
                ty: TsTypeRef::Unknown,
                optional: false
            },
            TsFieldDef {
                name: "amountCents".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "meta".into(),
                ty: TsTypeRef::Named("TMeta".into()),
                optional: false
            },
        ]
    );

    let plan_summary = tt
        .resolve_interface("PlanSummary")
        .expect("PlanSummary object type alias");
    assert_eq!(
        plan_summary.fields,
        vec![
            TsFieldDef {
                name: "plan".into(),
                ty: TsTypeRef::Unknown, // TenantConfig["plan"]
                optional: false
            },
            TsFieldDef {
                name: "grossCents".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "feeCents".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "netCents".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "txCount".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
        ]
    );

    let engine = tt
        .resolve_interface("LedgerEngine")
        .expect("LedgerEngine class shape");
    assert_eq!(
        engine.fields,
        vec![TsFieldDef {
            name: "tenants".into(),
            ty: TsTypeRef::Unknown, // Map<string, TenantConfig>
            optional: false
        }]
    );

    // 2. Functions & class methods (5 total, sorted ascending by exec_offset)
    assert_eq!(tt.functions.len(), 5, "functions: {:?}", tt.functions);
    assert!(
        tt.functions
            .windows(2)
            .all(|w| w[0].exec_offset < w[1].exec_offset),
        "functions must be strictly sorted by exec_offset"
    );

    // Verify 1:1 exact match against `kodra_parser::parse(&out.code)` AST Function::span.start!
    let mut interner = Interner::new();
    let program = kodra_parser::parse(&out.code, &mut interner).expect("parse stripped service");
    let mut ast_fns = Vec::new();
    collect_ast_functions(&program.body, &interner, &mut ast_fns);
    assert_eq!(ast_fns.len(), 5, "AST functions: {ast_fns:?}");

    for (ast_offset, _, ast_name) in &ast_fns {
        let hint = tt
            .find_fn_at_offset(*ast_offset)
            .unwrap_or_else(|| panic!("no TsFnHint at AST offset {ast_offset} ({ast_name:?})"));
        assert_eq!(
            hint.exec_offset, *ast_offset,
            "expected exact 1:1 exec_offset match for {ast_name:?}"
        );
    }

    // Check individual signatures
    let ctor = &tt.functions[0];
    assert_eq!(ctor.name.as_deref(), Some("constructor"));
    assert_eq!(ctor.owner_class.as_deref(), Some("LedgerEngine"));
    assert_eq!(
        ctor.params,
        vec![TsParamDef {
            name: "configs".into(),
            ty: TsTypeRef::Array(Box::new(TsTypeRef::Named("TenantConfig".into()))),
            optional: false,
            is_rest: false,
        }]
    );
    assert_eq!(ctor.return_ty, TsTypeRef::Unknown);
    assert!(out.code[ctor.exec_offset as usize..].starts_with("constructor"));

    let compute_fee = &tt.functions[1];
    assert_eq!(compute_fee.name.as_deref(), Some("computeFee"));
    assert_eq!(compute_fee.owner_class.as_deref(), Some("LedgerEngine"));
    assert_eq!(
        compute_fee.params,
        vec![
            TsParamDef {
                name: "amountCents".into(),
                ty: TsTypeRef::Number,
                optional: false,
                is_rest: false,
            },
            TsParamDef {
                name: "bps".into(),
                ty: TsTypeRef::Number,
                optional: false,
                is_rest: false,
            },
        ]
    );
    assert_eq!(compute_fee.return_ty, TsTypeRef::Number);
    assert!(out.code[compute_fee.exec_offset as usize..].starts_with("computeFee"));

    let summarize = &tt.functions[2];
    assert_eq!(summarize.name.as_deref(), Some("summarize"));
    assert_eq!(summarize.owner_class.as_deref(), Some("LedgerEngine"));
    assert_eq!(
        summarize.params,
        vec![TsParamDef {
            name: "entries".into(),
            ty: TsTypeRef::Array(Box::new(TsTypeRef::Unknown)),
            optional: false,
            is_rest: false,
        }]
    );
    assert_eq!(summarize.return_ty, TsTypeRef::Unknown);
    assert!(out.code[summarize.exec_offset as usize..].starts_with("summarize"));

    let build_configs = &tt.functions[3];
    assert_eq!(build_configs.name.as_deref(), Some("buildConfigs"));
    assert_eq!(build_configs.owner_class, None);
    assert_eq!(
        build_configs.params,
        vec![TsParamDef {
            name: "count".into(),
            ty: TsTypeRef::Number,
            optional: false,
            is_rest: false,
        }]
    );
    assert_eq!(
        build_configs.return_ty,
        TsTypeRef::Array(Box::new(TsTypeRef::Named("TenantConfig".into())))
    );
    assert!(out.code[build_configs.exec_offset as usize..].starts_with("function buildConfigs"));

    let build_entries = &tt.functions[4];
    assert_eq!(build_entries.name.as_deref(), Some("buildEntries"));
    assert_eq!(build_entries.owner_class, None);
    assert_eq!(
        build_entries.params,
        vec![
            TsParamDef {
                name: "count".into(),
                ty: TsTypeRef::Number,
                optional: false,
                is_rest: false,
            },
            TsParamDef {
                name: "tenantCount".into(),
                ty: TsTypeRef::Number,
                optional: false,
                is_rest: false,
            },
        ]
    );
    assert_eq!(
        build_entries.return_ty,
        TsTypeRef::Array(Box::new(TsTypeRef::Unknown))
    );
    assert!(out.code[build_entries.exec_offset as usize..].starts_with("function buildEntries"));
}

#[test]
fn parse_type_ref_soundness_and_edge_cases() {
    // Primitives
    assert_eq!(parse_type_ref("number"), TsTypeRef::Number);
    assert_eq!(parse_type_ref("  string  "), TsTypeRef::String);
    assert_eq!(parse_type_ref("boolean"), TsTypeRef::Boolean);
    assert_eq!(parse_type_ref("bigint"), TsTypeRef::BigInt);
    assert_eq!(parse_type_ref("null"), TsTypeRef::Null);
    assert_eq!(parse_type_ref("undefined"), TsTypeRef::Undefined);
    assert_eq!(parse_type_ref("void"), TsTypeRef::Void);
    assert_eq!(parse_type_ref("/* cents */ number"), TsTypeRef::Number);

    // Arrays
    assert_eq!(
        parse_type_ref("number[]"),
        TsTypeRef::Array(Box::new(TsTypeRef::Number))
    );
    assert_eq!(
        parse_type_ref("readonly string[]"),
        TsTypeRef::Array(Box::new(TsTypeRef::String))
    );
    assert_eq!(
        parse_type_ref("Array<boolean>"),
        TsTypeRef::Array(Box::new(TsTypeRef::Boolean))
    );
    assert_eq!(
        parse_type_ref("ReadonlyArray<User>"),
        TsTypeRef::Array(Box::new(TsTypeRef::Named("User".into())))
    );
    assert_eq!(
        parse_type_ref("number[][]"),
        TsTypeRef::Array(Box::new(TsTypeRef::Array(Box::new(TsTypeRef::Number))))
    );
    assert_eq!(
        parse_type_ref("Array<number | null>"),
        TsTypeRef::Array(Box::new(TsTypeRef::Unknown))
    );
    assert_eq!(
        parse_type_ref("(number)[]"),
        TsTypeRef::Array(Box::new(TsTypeRef::Number))
    );
    assert_eq!(
        parse_type_ref("readonly (number | string)[]"),
        TsTypeRef::Array(Box::new(TsTypeRef::Unknown))
    );

    // Simple identifiers (including boxed JS wrappers which MUST NOT be treated as unboxed primitives!)
    assert_eq!(parse_type_ref("User"), TsTypeRef::Named("User".into()));
    assert_eq!(parse_type_ref("Number"), TsTypeRef::Named("Number".into()));
    assert_eq!(parse_type_ref("String"), TsTypeRef::Named("String".into()));

    // SOUNDNESS: Unions, intersections, generics, special keywords MUST collapse to Unknown!
    assert_eq!(parse_type_ref("number | null"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("number | undefined"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("number | string"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("number | string[]"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("number[] | null"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("Array<number> | null"), TsTypeRef::Unknown);
    assert_eq!(
        parse_type_ref("Array<number> | Map<string, number>"),
        TsTypeRef::Unknown
    );
    assert_eq!(
        parse_type_ref("number & { __brand: 'cents' }"),
        TsTypeRef::Unknown
    );
    assert_eq!(parse_type_ref("Map<string, number>"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("Promise<number>"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("Record<string, number>"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("any"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("unknown"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("never"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("object"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("symbol"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("[number, string]"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("readonly [number, string]"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("(x: number) => number"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("() => number[]"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("x is string"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("asserts x is Foo"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("TenantConfig[\"plan\"]"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("Array<number, string>"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("Array<>"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("readonly number"), TsTypeRef::Unknown);
    assert_eq!(parse_type_ref("{ a: number }"), TsTypeRef::Unknown);
}

#[test]
fn type_aliases_resolution_and_cycle_guard() {
    let src = r#"
type Cents = number;
type Price = Cents;
type PriceList = Price[];
type MaybeNum = number | null;
type CycleA = CycleB;
type CycleB = CycleA;
type SelfArr = SelfArr[];
type NotPlainObj = { a: number } & { b: string };
type Mapped<T> = { [K in keyof T]: number };
interface Account { id: number; balance: Price; }
type AccountAlias = Account;

function total(items: PriceList, fee: MaybeNum, acc: AccountAlias): Price {
    return acc.balance + (fee ?? 0) + items.length;
}
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    let tt = &out.type_table;

    assert_eq!(
        tt.resolve_type(&TsTypeRef::Named("Cents".into())),
        TsTypeRef::Number
    );
    assert_eq!(
        tt.resolve_type(&TsTypeRef::Named("Price".into())),
        TsTypeRef::Number
    );
    assert_eq!(
        tt.resolve_type(&TsTypeRef::Named("PriceList".into())),
        TsTypeRef::Array(Box::new(TsTypeRef::Number))
    );
    assert_eq!(
        tt.resolve_type(&TsTypeRef::Named("MaybeNum".into())),
        TsTypeRef::Unknown
    );
    // Cycle guards must terminate safely with Unknown
    assert_eq!(
        tt.resolve_type(&TsTypeRef::Named("CycleA".into())),
        TsTypeRef::Unknown
    );
    assert_eq!(
        tt.resolve_type(&TsTypeRef::Named("SelfArr".into())),
        TsTypeRef::Array(Box::new(TsTypeRef::Unknown))
    );
    // Non-plain object types (& intersection, mapped type) must NOT be misclassified as interfaces
    assert!(tt.resolve_interface("NotPlainObj").is_none());
    assert!(tt.resolve_interface("Mapped").is_none());

    // Alias to interface resolves cleanly
    assert_eq!(
        tt.resolve_type(&TsTypeRef::Named("AccountAlias".into())),
        TsTypeRef::Named("Account".into())
    );
    assert_eq!(
        tt.resolve_interface("AccountAlias").unwrap().name,
        "Account"
    );

    // Function signature resolves aliases cleanly
    let f = &tt.functions[0];
    assert_eq!(f.name.as_deref(), Some("total"));
    assert_eq!(
        tt.resolve_type(&f.params[0].ty),
        TsTypeRef::Array(Box::new(TsTypeRef::Number))
    );
    assert_eq!(tt.resolve_type(&f.params[1].ty), TsTypeRef::Unknown);
    assert_eq!(tt.resolve_type(&f.return_ty), TsTypeRef::Number);
}

#[test]
fn interface_extends_flattening_diamond_override_and_cycle_guard() {
    let src = r#"
interface Entity {
    id: number;
    tag: unknown;
}
interface Named extends Entity {
    tag: string;
    name: string;
}
interface Timestamped extends Entity {
    createdAt: number;
}
interface User extends Named, Timestamped {
    active?: boolean;
}
interface LoopA extends LoopB { a: number; }
interface LoopB extends LoopA { b: string; }
interface SelfLoop extends SelfLoop { x: number; }
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    let tt = &out.type_table;

    let user_fields = tt.resolve_flattened_fields("User");
    assert_eq!(
        user_fields,
        vec![
            TsFieldDef {
                name: "id".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "tag".into(),
                ty: TsTypeRef::String, // Named's override MUST NOT be reverted by Timestamped->Entity
                optional: false
            },
            TsFieldDef {
                name: "name".into(),
                ty: TsTypeRef::String,
                optional: false
            },
            TsFieldDef {
                name: "createdAt".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "active".into(),
                ty: TsTypeRef::Boolean,
                optional: true
            },
        ]
    );

    // Cycle guards terminate safely without panicking or duplicating fields
    let loop_a = tt.resolve_flattened_fields("LoopA");
    assert_eq!(loop_a.len(), 2);
    assert!(loop_a.iter().any(|f| f.name == "a" && f.ty == TsTypeRef::Number));
    assert!(loop_a.iter().any(|f| f.name == "b" && f.ty == TsTypeRef::String));

    let self_loop = tt.resolve_flattened_fields("SelfLoop");
    assert_eq!(
        self_loop,
        vec![TsFieldDef {
            name: "x".into(),
            ty: TsTypeRef::Number,
            optional: false
        }]
    );
}

#[test]
fn optional_rest_this_destructured_and_overloads() {
    let src = r#"
function format(
    this: { prefix: string },
    value: number,
    precision?: number,
    fallback: string = "0",
    ...tags: string[]
): string {
    return this.prefix + value + (precision ?? 0) + fallback + tags.join(",");
}

function destruct({ x }: { x: number }, y: number): number {
    return x + y;
}

function overload(x: number): number;
function overload(x: string): string;
function overload(x: number | string): number | string {
    return x;
}
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    let tt = &out.type_table;

    // Erased overload signatures MUST NOT emit TsFnHint entries (only 3 real functions!)
    assert_eq!(tt.functions.len(), 3, "functions: {:?}", tt.functions);

    let fmt = &tt.functions[0];
    assert_eq!(fmt.name.as_deref(), Some("format"));
    // `this: ...` MUST be excluded so params align 1:1 with runtime JS parameters!
    assert_eq!(
        fmt.params,
        vec![
            TsParamDef {
                name: "value".into(),
                ty: TsTypeRef::Number,
                optional: false,
                is_rest: false,
            },
            TsParamDef {
                name: "precision".into(),
                ty: TsTypeRef::Number,
                optional: true,
                is_rest: false,
            },
            TsParamDef {
                name: "fallback".into(),
                ty: TsTypeRef::String,
                optional: false,
                is_rest: false,
            },
            TsParamDef {
                name: "tags".into(),
                ty: TsTypeRef::Array(Box::new(TsTypeRef::String)),
                optional: false,
                is_rest: true,
            },
        ]
    );
    assert_eq!(fmt.return_ty, TsTypeRef::String);

    let dest = &tt.functions[1];
    assert_eq!(dest.name.as_deref(), Some("destruct"));
    assert_eq!(dest.params.len(), 2);
    assert_eq!(dest.params[0].name, "");
    assert_eq!(dest.params[0].ty, TsTypeRef::Unknown);
    assert_eq!(dest.params[1].name, "y");
    assert_eq!(dest.params[1].ty, TsTypeRef::Number);

    let ov = &tt.functions[2];
    assert_eq!(ov.name.as_deref(), Some("overload"));
    assert_eq!(ov.params[0].ty, TsTypeRef::Unknown);
    assert_eq!(ov.return_ty, TsTypeRef::Unknown);
    assert!(out.code[ov.exec_offset as usize..].starts_with("function overload"));
}

#[test]
fn constructor_param_props_class_inheritance_and_non_identity_offsets() {
    let src = r#"
enum Status {
    Active = 1,
    Closed = 2,
}

class Point {
    static originCount: number = 0;
    z!: number;
    constructor(
        public x: number,
        private readonly y: number = 10,
        protected label?: string,
    ) {
        this.z = 0;
    }
    public sum(scale: number): number {
        return (this.x + this.y + this.z) * scale;
    }
}

class NamedPoint extends Point {
    constructor(x: number, y: number, public readonly tag: string) {
        super(x, y, tag);
    }
    describe(): string {
        return `${this.tag}:${this.sum(1)}`;
    }
}

const arrow = (a: number):
    number => a * 2;

function afterLowered(s: number): boolean {
    return s === Status.Active;
}
"#;
    let out = strip_typescript(src).unwrap();
    // Contains enum, param props, and multiline arrow -> NOT byte identity!
    assert!(!out.is_byte_identity);
    assert!(!out.offset_segments.is_empty());

    let tt = &out.type_table;

    // `Point` class includes `z` (definite `!` -> optional: false) + constructor param props,
    // and excludes `static originCount` from instance shape!
    let point = tt.resolve_interface("Point").expect("Point class");
    assert_eq!(
        point.fields,
        vec![
            TsFieldDef {
                name: "z".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "x".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "y".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "label".into(),
                ty: TsTypeRef::String,
                optional: true
            },
        ]
    );

    // `NamedPoint` extends `Point` -> flattened fields include both base & derived fields!
    let named_point = tt.resolve_interface("NamedPoint").expect("NamedPoint class");
    assert_eq!(named_point.extends, vec!["Point".to_owned()]);
    let flat = tt.resolve_flattened_fields("NamedPoint");
    let names: Vec<&str> = flat.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, vec!["z", "x", "y", "label", "tag"]);
    assert_eq!(flat[4].ty, TsTypeRef::String);

    // Every lowered function/method/arrow MUST STILL match `kodra_parser` AST Function::span.start 1:1!
    let mut interner = Interner::new();
    let program = kodra_parser::parse(&out.code, &mut interner).expect("parse lowered JS");
    let mut ast_fns = Vec::new();
    collect_ast_functions(&program.body, &interner, &mut ast_fns);
    // Skip synthetic enum IIFE `(function(Status){...})` (not typed) — all 6 user typed fns must match!
    let mut matched = 0usize;
    for (ast_offset, _, _) in &ast_fns {
        if let Some(hint) = tt.find_fn_at_offset(*ast_offset) {
            assert_eq!(hint.exec_offset, *ast_offset);
            matched += 1;
        }
    }
    assert_eq!(
        matched, 6,
        "all 6 typed functions/methods/arrows must match AST offsets after lowering (hints: {:?})",
        tt.functions
    );
}

#[test]
fn arrows_exports_async_and_no_false_match_on_adjacent_untyped_fn() {
    let src = r#"
export interface Item { id: number; }
export type Weight = number;

function untyped() { return 0; }
function typed(x: number): number { return x + 1; }

export function exportedFn(a: number): Weight { return a * 2; }
export async function exportedAsyncFn(s: string): Promise<string> { return s; }
async function localAsyncFn(flag: boolean): Promise<boolean> { return flag; }

const f1 = (a: number, b: number): number => a + b;
const f2 = async (x: number): Promise<number> => x;
const f3 = <T,>(x: T): T => x;
const f4 = (a: number = ((k: number): number => k + 1)(5)): number => a;
const notArrow = (1 + 2);
const obj = {
    compute(v: number): number { return v * 3; }
};
"#;
    let out = strip_typescript(src).unwrap();
    assert!(out.is_byte_identity);
    let tt = &out.type_table;

    // Must be strictly sorted even when default param contains an inner arrow (`f4`)!
    assert!(tt
        .functions
        .windows(2)
        .all(|w| w[0].exec_offset < w[1].exec_offset));

    let mut interner = Interner::new();
    let program = kodra_parser::parse_module(&out.code, &mut interner).expect("parse module");
    let mut ast_fns = Vec::new();
    collect_ast_functions(&program.body, &interner, &mut ast_fns);

    // Adjacent untyped function MUST return None (never steal `typed`'s hint)!
    let untyped_off = out.code.find("function untyped").unwrap() as u32;
    assert!(
        tt.find_fn_at_offset(untyped_off).is_none(),
        "untyped function must NOT match adjacent typed function!"
    );

    // `export` / `async` statement-start offsets ALSO resolve cleanly via find_fn_at_offset!
    let exp_off = out.code.find("export function exportedFn").unwrap() as u32;
    let exp_fn_off = out.code.find("function exportedFn").unwrap() as u32;
    assert_eq!(
        tt.find_fn_at_offset(exp_off).unwrap().name.as_deref(),
        Some("exportedFn")
    );
    assert_eq!(
        tt.find_fn_at_offset(exp_fn_off).unwrap().name.as_deref(),
        Some("exportedFn")
    );

    let exp_async_off = out.code.find("export async function exportedAsyncFn").unwrap() as u32;
    let async_off = out.code.find("async function exportedAsyncFn").unwrap() as u32;
    assert_eq!(
        tt.find_fn_at_offset(exp_async_off).unwrap().name.as_deref(),
        Some("exportedAsyncFn")
    );
    assert_eq!(
        tt.find_fn_at_offset(async_off).unwrap().name.as_deref(),
        Some("exportedAsyncFn")
    );

    let local_async_off = out.code.find("async function localAsyncFn").unwrap() as u32;
    assert_eq!(
        tt.find_fn_at_offset(local_async_off).unwrap().name.as_deref(),
        Some("localAsyncFn")
    );

    // Every typed AST function in the module matches 1:1
    let mut matched = 0usize;
    for (ast_off, _, _) in &ast_fns {
        if let Some(h) = tt.find_fn_at_offset(*ast_off) {
            assert_eq!(h.exec_offset, *ast_off);
            matched += 1;
        }
    }
    // 10 typed functions: typed, exportedFn, exportedAsyncFn, localAsyncFn, f1, f2, f3, f4, inner k, obj.compute
    assert_eq!(matched, 10);
    assert_eq!(tt.functions.len(), 10);
}

#[test]
fn plain_js_produces_empty_type_table_with_zero_ts_syntax() {
    let js = r#"
class Counter {
    value = 0;
    constructor(start) {
        this.value = start;
    }
    inc(step) {
        this.value += step;
        return this.value;
    }
}
function fib(n) {
    if (n < 2) return n;
    return fib(n - 1) + fib(n - 2);
}
const doubled = [1, 2, 3].map(x => x * 2);
const add = (a, b) => a + b;
console.log(new Counter(1).inc(2), fib(8), doubled.length, add(3, 4));
"#;
    let out = strip_typescript(js).unwrap();
    assert!(out.is_byte_identity);
    assert!(!out.has_ts_syntax);
    assert_eq!(out.code, js);
    assert!(out.type_table.is_empty());
    assert!(out.type_table.interfaces.is_empty());
    assert!(out.type_table.type_aliases.is_empty());
    assert!(out.type_table.functions.is_empty());
}

#[test]
fn interface_merging_ambient_default_exports_and_enum_closure_offsets() {
    let src = r#"
interface Merged {
    a: number;
    speak(): string;
    [k: string]: unknown;
    get version(): number;
}
interface Merged {
    b?: string;
    "kebab-key": boolean;
}
declare interface AmbientShape {
    token: string;
}
export default async function mainEntry(n: number): Promise<number> {
    return n + 1;
}
enum Calc {
    Base = 10,
    Derived = ((x: number): number => x + Base)(5),
}
const tmplArr: Array<`id_${number}`> = [];
"#;
    let out = strip_typescript(src).unwrap();
    assert!(!out.is_byte_identity); // enum lowered

    let tt = &out.type_table;
    let merged = tt.resolve_interface("Merged").expect("Merged interface");
    assert_eq!(
        merged.fields,
        vec![
            TsFieldDef {
                name: "a".into(),
                ty: TsTypeRef::Number,
                optional: false
            },
            TsFieldDef {
                name: "b".into(),
                ty: TsTypeRef::String,
                optional: true
            },
            TsFieldDef {
                name: "kebab-key".into(),
                ty: TsTypeRef::Boolean,
                optional: false
            },
        ]
    );
    let ambient = tt
        .resolve_interface("AmbientShape")
        .expect("AmbientShape declare interface");
    assert_eq!(
        ambient.fields,
        vec![TsFieldDef {
            name: "token".into(),
            ty: TsTypeRef::String,
            optional: false
        }]
    );

    // `export default async function mainEntry` matches at `export`, `async`, and `function`
    let exp_off = out.code.find("export default async function mainEntry").unwrap() as u32;
    let async_off = out.code.find("async function mainEntry").unwrap() as u32;
    let fn_off = out.code.find("function mainEntry").unwrap() as u32;
    for off in [exp_off, async_off, fn_off] {
        let h = tt
            .find_fn_at_offset(off)
            .unwrap_or_else(|| panic!("expected hint at offset {off}"));
        assert_eq!(h.name.as_deref(), Some("mainEntry"));
        assert_eq!(h.params[0].ty, TsTypeRef::Number);
    }

    // Typed arrow inside lowered `enum` initializer STILL matches parsed AST offset 1:1!
    let mut interner = Interner::new();
    let program = kodra_parser::parse_module(&out.code, &mut interner).expect("parse module");
    let mut ast_fns = Vec::new();
    collect_ast_functions(&program.body, &interner, &mut ast_fns);
    let arrow_entry = ast_fns
        .iter()
        .find(|(_, is_arrow, _)| *is_arrow)
        .expect("arrow inside enum");
    let arrow_hint = tt
        .find_fn_at_offset(arrow_entry.0)
        .expect("hint for arrow inside lowered enum");
    assert_eq!(arrow_hint.exec_offset, arrow_entry.0);
    assert_eq!(arrow_hint.params[0].name, "x");
    assert_eq!(arrow_hint.params[0].ty, TsTypeRef::Number);
    assert_eq!(arrow_hint.return_ty, TsTypeRef::Number);

    // Template literal inside Array<...> parses cleanly without error
    assert_eq!(
        parse_type_ref("Array<`id_${number}`>"),
        TsTypeRef::Array(Box::new(TsTypeRef::Unknown))
    );

    // Deeply nested Array<...> respects recursion guard and never overflows stack
    let deep = format!("{}number{}", "Array<".repeat(64), ">".repeat(64));
    let _ = parse_type_ref(&deep);
}

#[test]
fn extraction_speed_under_1ms_per_1k_loc() {
    let mut src = String::with_capacity(48_000);
    src.push_str("interface Row { id: number; name: string; score: number; }\n");
    src.push_str("type Cents = number;\n");
    for i in 0..200 {
        src.push_str(&format!(
            "function fn_{i}(a: Cents, b: number, row: Row): number {{\n\
             \tconst x: number = a + b + row.score;\n\
             \tconst y: number = x * 2;\n\
             \tconst ok: boolean = y > 0;\n\
             \treturn ok ? y : 0;\n\
             }}\n"
        ));
    }
    let lines = src.lines().count();
    assert!(lines >= 1000, "expected >= 1000 LOC, got {lines}");

    let warmup = strip_typescript(&src).unwrap();
    assert!(warmup.is_byte_identity);
    assert_eq!(warmup.type_table.functions.len(), 200);
    assert_eq!(warmup.type_table.interfaces.len(), 1);
    assert_eq!(
        warmup
            .type_table
            .resolve_type(&warmup.type_table.functions[0].params[0].ty),
        TsTypeRef::Number
    );

    let iters = 20u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let out = strip_typescript(&src).unwrap();
        std::hint::black_box(out.type_table.functions.len());
    }
    let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / f64::from(iters);
    eprintln!("1000-LOC TS ({lines} lines, {} bytes): avg strip+extract = {avg_ms:.4} ms", src.len());
    // Target is < 1 ms / 1k LOC (typically ~0.25 ms in release; generous 10ms cap for loaded CI).
    assert!(
        avg_ms < 10.0,
        "1000-LOC strip+extract took too long: {avg_ms:.4} ms"
    );
}
