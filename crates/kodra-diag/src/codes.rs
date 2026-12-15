//! Stable diagnostic error & warning code registry (`kodra explain <CODE>`).

use crate::Phase;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CodeInfo {
    pub code: &'static str,
    pub title: &'static str,
    pub phase: Phase,
    pub explanation: &'static str,
    pub example: &'static str,
    pub fix: &'static str,
}

// E1xxx: Lexer & Parser
pub const E1000_LEX_ERROR: &str = "KODRA_E1000";
pub const E1001_UNEXPECTED_TOKEN: &str = "KODRA_E1001";
pub const E1002_UNCLOSED_DELIMITER: &str = "KODRA_E1002";
pub const E1003_EARLY_ERROR: &str = "KODRA_E1003";
pub const E1004_TS_SYNTAX_IN_JS: &str = "KODRA_E1004";

// E2xxx: TypeScript & Transform
pub const E2001_TS_SYNTAX: &str = "KODRA_E2001";
pub const E2002_TS_UNSUPPORTED: &str = "KODRA_E2002";
pub const E2003_TS_DTS_EXECUTION: &str = "KODRA_E2003";

// E3xxx: Runtime JS Errors
pub const E3001_REFERENCE_ERROR: &str = "KODRA_E3001";
pub const E3002_TYPE_ERROR: &str = "KODRA_E3002";
pub const E3003_RANGE_ERROR: &str = "KODRA_E3003";
pub const E3004_SYNTAX_ERROR: &str = "KODRA_E3004";
pub const E3005_URI_ERROR: &str = "KODRA_E3005";
pub const E3006_EVAL_ERROR: &str = "KODRA_E3006";
pub const E3007_UNCAUGHT_ERROR: &str = "KODRA_E3007";
pub const E3008_STACK_OVERFLOW: &str = "KODRA_E3008";
pub const E3009_UNSETTLED_AWAIT: &str = "KODRA_E3009";

// E4xxx: Module Resolution & Linking
pub const E4001_MODULE_NOT_FOUND: &str = "KODRA_E4001";
pub const E4002_MODULE_IO: &str = "KODRA_E4002";
pub const E4003_MISSING_EXPORT: &str = "KODRA_E4003";
pub const E4004_AMBIGUOUS_EXPORT: &str = "KODRA_E4004";

// E5xxx: Bytecode Compilation & Wasm AOT
pub const E5001_COMPILE_ERROR: &str = "KODRA_E5001";
pub const E5002_BYTECODE_LIMIT: &str = "KODRA_E5002";
pub const E5003_UNDECLARED_PRIVATE: &str = "KODRA_E5003";
pub const E5004_WASM_INELIGIBLE: &str = "KODRA_E5004";

// E6xxx: Test Runner
pub const E6001_TEST_FAILED: &str = "KODRA_E6001";
pub const E6002_TEST_TIMEOUT: &str = "KODRA_E6002";
pub const E6003_TEST_WORKER_CRASH: &str = "KODRA_E6003";

// E7xxx: CLI & Infrastructure
pub const E7001_CLI_USAGE: &str = "KODRA_E7001";
pub const E7002_IO_ERROR: &str = "KODRA_E7002";
pub const E7003_INTERNAL_ERROR: &str = "KODRA_E7003";

// E8xxx: Sandbox & Resource Limits
pub const E8001_TIMEOUT: &str = "KODRA_E8001";
pub const E8002_FUEL_EXHAUSTED: &str = "KODRA_E8002";
pub const E8003_OUT_OF_MEMORY: &str = "KODRA_E8003";
pub const E8004_INTERRUPTED: &str = "KODRA_E8004";
pub const E8005_REGEXP_STEP_LIMIT: &str = "KODRA_E8005";
pub const E8006_BIGINT_BIT_LIMIT: &str = "KODRA_E8006";

// Wxxxx: Warnings / Lints
pub const W0001_UNREACHABLE_CODE: &str = "KODRA_W0001";
pub const W0002_UNUSED_IMPORT: &str = "KODRA_W0002";
pub const W0003_WASM_PARTIAL_EXPORT: &str = "KODRA_W0003";

pub const REGISTRY: &[CodeInfo] = &[
    CodeInfo {
        code: E1000_LEX_ERROR,
        title: "Lexical syntax error",
        phase: Phase::Lexer,
        explanation: "The source contains an invalid token, unterminated string/template/RegExp literal, or illegal character escape.",
        example: "const s = \"unterminated;",
        fix: "Close the literal or fix the malformed escape/number sequence.",
    },
    CodeInfo {
        code: E1001_UNEXPECTED_TOKEN,
        title: "Unexpected token",
        phase: Phase::Parser,
        explanation: "The parser encountered a token that is not valid in the current grammatical position.",
        example: "const x = (1 + 2;",
        fix: "Check for missing punctuation, operators, or mismatched brackets around the highlighted span.",
    },
    CodeInfo {
        code: E1002_UNCLOSED_DELIMITER,
        title: "Unclosed delimiter",
        phase: Phase::Parser,
        explanation: "An opening '(', '{', or '[' was not matched by a corresponding closing delimiter before the end of the block or file.",
        example: "function f(a, b {\n  return a + b;\n}",
        fix: "Add the matching closing delimiter at the end of the parameter list, expression, or block.",
    },
    CodeInfo {
        code: E1003_EARLY_ERROR,
        title: "ECMAScript early syntax error",
        phase: Phase::Parser,
        explanation: "The program violates a static semantic rule of ECMAScript (such as duplicate lexical bindings, illegal return/break/continue, or strict-mode restrictions).",
        example: "let x = 1;\nlet x = 2;",
        fix: "Remove the duplicate binding or move the statement into a valid enclosing scope.",
    },
    CodeInfo {
        code: E1004_TS_SYNTAX_IN_JS,
        title: "TypeScript syntax detected in JavaScript file",
        phase: Phase::Parser,
        explanation: "TypeScript-only syntax (such as type annotations, `interface`, or `type` aliases) appeared while parsing in plain JavaScript mode.",
        example: "const count: number = 42;",
        fix: "Rename the file to `.ts` / `.mts` or invoke `kodra` with `--ts`.",
    },
    CodeInfo {
        code: E2001_TS_SYNTAX,
        title: "TypeScript syntax error",
        phase: Phase::TypeScript,
        explanation: "A TypeScript type expression, declaration, or modifier could not be parsed cleanly during type erasure/lowering.",
        example: "type Pair<T = [T, T];",
        fix: "Fix the malformed TypeScript type or declaration syntax.",
    },
    CodeInfo {
        code: E2002_TS_UNSUPPORTED,
        title: "Unsupported TypeScript construct",
        phase: Phase::TypeScript,
        explanation: "Kodra refuses to silently approximate non-erasable TypeScript syntax that requires unsupported runtime lowering (such as decorators, JSX/TSX, runtime namespaces, `import =`, or complex subclass parameter properties).",
        example: "@sealed class Service {}",
        fix: "Rewrite using standard ECMAScript / erasable TypeScript syntax or pre-compile with `tsc`.",
    },
    CodeInfo {
        code: E2003_TS_DTS_EXECUTION,
        title: "Cannot execute TypeScript declaration file",
        phase: Phase::TypeScript,
        explanation: "`.d.ts` files contain ambient type declarations only and have no executable runtime code.",
        example: "kodra run types.d.ts",
        fix: "Run the corresponding `.ts` or `.js` implementation file instead.",
    },
    CodeInfo {
        code: E3001_REFERENCE_ERROR,
        title: "ReferenceError",
        phase: Phase::Runtime,
        explanation: "An identifier was referenced that is not declared in any enclosing lexical scope or on `globalThis`, or was accessed before initialization (TDZ).",
        example: "const totalAmount = 10;\nconsole.log(totalAmunt);",
        fix: "Check the spelling of the identifier or declare/import it before use.",
    },
    CodeInfo {
        code: E3002_TYPE_ERROR,
        title: "TypeError",
        phase: Phase::Runtime,
        explanation: "An operation was performed on a value of an incompatible type (such as reading properties of `null`/`undefined`, calling a non-function, or writing to a read-only/const binding).",
        example: "const user = undefined;\nconsole.log(user.name);",
        fix: "Guard nullish values (`?.`, `??`) or verify the property/method name and runtime type.",
    },
    CodeInfo {
        code: E3003_RANGE_ERROR,
        title: "RangeError",
        phase: Phase::Runtime,
        explanation: "A numeric value or length fell outside its allowed ECMAScript range.",
        example: "new Array(-1);",
        fix: "Validate array lengths, radix arguments, and numeric bounds before calling the operation.",
    },
    CodeInfo {
        code: E3004_SYNTAX_ERROR,
        title: "Runtime SyntaxError",
        phase: Phase::Runtime,
        explanation: "Dynamic parsing failed at runtime (e.g., `JSON.parse`, `RegExp`, `eval`, or `Function`).",
        example: "JSON.parse('{bad}');",
        fix: "Validate the dynamic input string before parsing.",
    },
    CodeInfo {
        code: E3005_URI_ERROR,
        title: "URIError",
        phase: Phase::Runtime,
        explanation: "A global URI encoding/decoding function received a malformed URI sequence.",
        example: "decodeURIComponent('%E0%A4%A');",
        fix: "Ensure URI percent-escape sequences are valid UTF-8.",
    },
    CodeInfo {
        code: E3006_EVAL_ERROR,
        title: "EvalError",
        phase: Phase::Runtime,
        explanation: "An `EvalError` was constructed or thrown at runtime.",
        example: "throw new EvalError('invalid eval');",
        fix: "Handle the thrown `EvalError` or fix the code that raised it.",
    },
    CodeInfo {
        code: E3007_UNCAUGHT_ERROR,
        title: "Uncaught exception",
        phase: Phase::Runtime,
        explanation: "An `Error` or arbitrary value was thrown and never caught by a `try`/`catch` block.",
        example: "throw new Error('boom');",
        fix: "Handle the error in a `try`/`catch` block or resolve the failing precondition.",
    },
    CodeInfo {
        code: E3008_STACK_OVERFLOW,
        title: "Maximum call stack size exceeded",
        phase: Phase::Runtime,
        explanation: "Function recursion exceeded the VM/JIT safe call stack limit.",
        example: "function loop() { return loop(); }\nloop();",
        fix: "Add a base case to recursive functions or convert deep recursion to an explicit loop.",
    },
    CodeInfo {
        code: E3009_UNSETTLED_AWAIT,
        title: "Awaited Promise never settled",
        phase: Phase::Runtime,
        explanation: "An `async` function awaited a Promise that remained `pending` after all queued microtasks finished.",
        example: "await new Promise(() => {});",
        fix: "Ensure the Promise calls `resolve(...)` or `reject(...)` on every execution path.",
    },
    CodeInfo {
        code: E4001_MODULE_NOT_FOUND,
        title: "Module not found",
        phase: Phase::Module,
        explanation: "The module loader could not resolve the requested import specifier to an existing file or registered module.",
        example: "import { x } from './missing.ts';",
        fix: "Verify the relative path, filename, and extension.",
    },
    CodeInfo {
        code: E4002_MODULE_IO,
        title: "Module read error",
        phase: Phase::Module,
        explanation: "The resolved module file could not be read from disk (permissions, directory instead of file, or invalid UTF-8).",
        example: "import './unreadable.ts';",
        fix: "Check file permissions and ensure the target is a readable UTF-8 source file.",
    },
    CodeInfo {
        code: E4003_MISSING_EXPORT,
        title: "Missing module export",
        phase: Phase::Module,
        explanation: "An `import` statement requested a named binding that the target module does not export.",
        example: "import { nonExistent } from './math.ts';",
        fix: "Export the binding from the target module or fix the imported name.",
    },
    CodeInfo {
        code: E4004_AMBIGUOUS_EXPORT,
        title: "Ambiguous star re-export",
        phase: Phase::Module,
        explanation: "Multiple `export * from ...` statements re-export different bindings with the same name.",
        example: "export * from './a.ts';\nexport * from './b.ts';",
        fix: "Disambiguate by explicitly re-exporting the desired binding.",
    },
    CodeInfo {
        code: E5001_COMPILE_ERROR,
        title: "Bytecode compilation error",
        phase: Phase::Compile,
        explanation: "Valid syntax could not be lowered into bytecode due to a semantic compilation constraint.",
        example: "break unknownLabel;",
        fix: "Fix the offending control-flow or class construct.",
    },
    CodeInfo {
        code: E5002_BYTECODE_LIMIT,
        title: "Bytecode encoding limit exceeded",
        phase: Phase::Compile,
        explanation: "A single function exceeded an internal 16-bit bytecode table limit (e.g., > 65,535 property inline caches or exception handler target offset).",
        example: "// Single function with > 65,535 distinct property accesses",
        fix: "Split the oversized function into smaller helper functions.",
    },
    CodeInfo {
        code: E5003_UNDECLARED_PRIVATE,
        title: "Undeclared private class field",
        phase: Phase::Compile,
        explanation: "A `#private` identifier was referenced outside a class that declares it.",
        example: "class A { m() { return this.#missing; } }",
        fix: "Declare `#missing` in the enclosing class body.",
    },
    CodeInfo {
        code: E5004_WASM_INELIGIBLE,
        title: "Function ineligible for WebAssembly AOT",
        phase: Phase::Wasm,
        explanation: "A required export uses dynamic features not supported in the chosen Wasm AOT compilation mode.",
        example: "kodra wasm build app.js --mode standalone --require-export handler",
        fix: "Use `--mode dynamic` for dynamic JS objects/JSON or refactor the function into numeric/pure code.",
    },
    CodeInfo {
        code: E6001_TEST_FAILED,
        title: "Test assertion failed",
        phase: Phase::TestRunner,
        explanation: "A test case threw an assertion error or uncaught exception.",
        example: "expect(1 + 1).toBe(3);",
        fix: "Inspect the expected vs actual values and stack trace.",
    },
    CodeInfo {
        code: E6002_TEST_TIMEOUT,
        title: "Test timed out",
        phase: Phase::TestRunner,
        explanation: "The test worker exceeded the configured `--timeout` and was terminated.",
        example: "test('hang', () => { while (true) {} });",
        fix: "Fix the infinite loop or raise `--timeout` if the test legitimately needs more time.",
    },
    CodeInfo {
        code: E6003_TEST_WORKER_CRASH,
        title: "Test worker terminated unexpectedly",
        phase: Phase::TestRunner,
        explanation: "The isolated test worker exited abnormally without reporting completion.",
        example: "kodra test suite.test.ts",
        fix: "Re-run the single failing test file directly with `kodra run` to inspect the failure.",
    },
    CodeInfo {
        code: E7001_CLI_USAGE,
        title: "Invalid CLI usage",
        phase: Phase::Cli,
        explanation: "An unknown command, missing argument, or invalid flag value was passed to `kodra`.",
        example: "kodra run",
        fix: "Run `kodra --help` to inspect valid subcommands and flags.",
    },
    CodeInfo {
        code: E7002_IO_ERROR,
        title: "I/O error",
        phase: Phase::Cli,
        explanation: "Reading an input file or writing an output file failed.",
        example: "kodra run missing.js",
        fix: "Verify the file path and filesystem permissions.",
    },
    CodeInfo {
        code: E7003_INTERNAL_ERROR,
        title: "Internal engine error",
        phase: Phase::Cli,
        explanation: "An unexpected internal failure occurred inside the engine or test runner infrastructure.",
        example: "// Internal invariant failure",
        fix: "Report a minimal reproduction to the AMAGE team.",
    },
    CodeInfo {
        code: E8001_TIMEOUT,
        title: "Sandbox CPU timeout exceeded",
        phase: Phase::Runtime,
        explanation: "Execution exceeded the configured CPU time budget (excluding paused host I/O waits) and was terminated cleanly by the sandbox.",
        example: "while (true) {}",
        fix: "Optimize the loop/recursion or raise the configured sandbox CPU timeout.",
    },
    CodeInfo {
        code: E8002_FUEL_EXHAUSTED,
        title: "Sandbox fuel budget exhausted",
        phase: Phase::Runtime,
        explanation: "Execution consumed all deterministic fuel ticks allowed by the sandbox policy.",
        example: "for (let i = 0; i < 1e9; i++) {}",
        fix: "Reduce the amount of work per invocation or increase the fuel limit.",
    },
    CodeInfo {
        code: E8003_OUT_OF_MEMORY,
        title: "Sandbox memory limit exceeded",
        phase: Phase::Runtime,
        explanation: "Heap allocations exceeded the configured isolate memory cap even after running garbage collection.",
        example: "const arr = []; while (true) arr.push(new Array(1024));",
        fix: "Bound working-set allocations or stream data in smaller chunks.",
    },
    CodeInfo {
        code: E8004_INTERRUPTED,
        title: "Execution interrupted by host",
        phase: Phase::Runtime,
        explanation: "The embedding host cancelled execution via `InterruptHandle` (for example, request cancellation or shutdown).",
        example: "// Cancelled externally via InterruptHandle::interrupt()",
        fix: "Retry the request if appropriate.",
    },
    CodeInfo {
        code: E8005_REGEXP_STEP_LIMIT,
        title: "RegExp backtracking step limit exceeded",
        phase: Phase::Runtime,
        explanation: "Regular expression matching exceeded the anti-ReDoS backtracking step limit.",
        example: "/(a+)+$/.test('a'.repeat(40) + 'b')",
        fix: "Rewrite the regular expression to eliminate catastrophic nested quantifiers.",
    },
    CodeInfo {
        code: E8006_BIGINT_BIT_LIMIT,
        title: "BigInt bit-length limit exceeded",
        phase: Phase::Runtime,
        explanation: "A BigInt operation would produce an integer larger than the sandbox bit-length limit.",
        example: "1n << 10_000_000n",
        fix: "Bound BigInt exponents and shift counts.",
    },
    CodeInfo {
        code: W0001_UNREACHABLE_CODE,
        title: "Unreachable code",
        phase: Phase::Compile,
        explanation: "Statements appear after an unconditional `return`, `throw`, `break`, or `continue`.",
        example: "function f() { return 1; console.log('never'); }",
        fix: "Remove the dead code or move it before the control-flow exit.",
    },
    CodeInfo {
        code: W0002_UNUSED_IMPORT,
        title: "Duplicate or shadowed declaration warning",
        phase: Phase::Parser,
        explanation: "Potential static issue detected during `kodra check`.",
        example: "var x = 1; var x = 2;",
        fix: "Clean up redundant declarations.",
    },
    CodeInfo {
        code: W0003_WASM_PARTIAL_EXPORT,
        title: "Partial WebAssembly AOT export",
        phase: Phase::Wasm,
        explanation: "Some functions in the source file were excluded from the emitted `.wasm` module because they were not eligible for the selected mode.",
        example: "kodra wasm build app.js --mode standalone",
        fix: "Review the `excluded` list or pass `--strict` to turn partial exports into an error.",
    },
];

pub fn explain(code: &str) -> Option<&'static CodeInfo> {
    let normalized = code.trim();
    REGISTRY.iter().find(|c| {
        c.code.eq_ignore_ascii_case(normalized)
            || c.code
                .strip_prefix("KODRA_")
                .is_some_and(|short| short.eq_ignore_ascii_case(normalized))
    })
}

pub fn all_codes() -> &'static [CodeInfo] {
    REGISTRY
}
