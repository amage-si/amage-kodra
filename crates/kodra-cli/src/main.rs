use kodra_ast::Interner;
use kodra_jit::CraneliftJit;
use kodra_vm::Vm;
use std::env;
use std::fs;
use std::process;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "kodra — AMAGE JavaScript Engine\n\
         Usage:\n  \
         kodra run [--no-jit] [--time] <file.js>\n  \
         kodra eval [--no-jit] [--time] <code>\n  \
         kodra disasm <file.js>"
    );
    process::exit(2);
}

fn make_vm(use_jit: bool) -> Vm {
    let mut vm = Vm::new();
    vm.jit_enabled = use_jit;
    if use_jit {
        match CraneliftJit::new() {
            Ok(jit) => vm.set_jit_backend(Box::new(jit)),
            Err(e) => eprintln!("warning: JIT disabled ({e})"),
        }
    }
    vm
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }

    let cmd = args[0].as_str();
    let mut use_jit = true;
    let mut show_time = false;
    let mut rest = Vec::new();
    for a in &args[1..] {
        match a.as_str() {
            "--no-jit" => use_jit = false,
            "--time" => show_time = true,
            _ => rest.push(a.as_str()),
        }
    }

    match cmd {
        "run" => {
            let path = rest.first().copied().unwrap_or_else(|| usage());
            let src = fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("error: cannot read '{path}': {e}");
                process::exit(1);
            });
            let mut vm = make_vm(use_jit);
            let started = Instant::now();
            match vm.eval(&src) {
                Ok(_) => {
                    if show_time {
                        eprintln!("[kodra{}] {:.3} ms", if use_jit { "+jit" } else { "-interp" }, started.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    process::exit(1);
                }
            }
        }
        "eval" | "-e" => {
            let code = rest.first().copied().unwrap_or_else(|| usage());
            let mut vm = make_vm(use_jit);
            let started = Instant::now();
            match vm.eval(code) {
                Ok(val) => {
                    if !val.is_undefined() {
                        println!("{}", vm.val_to_rust_string(val));
                    }
                    if show_time {
                        eprintln!("[kodra{}] {:.3} ms", if use_jit { "+jit" } else { "-interp" }, started.elapsed().as_secs_f64() * 1000.0);
                    }
                }
                Err(e) => {
                    eprintln!("{e}");
                    process::exit(1);
                }
            }
        }
        "disasm" => {
            let path = rest.first().copied().unwrap_or_else(|| usage());
            let src = fs::read_to_string(path).unwrap_or_else(|e| {
                eprintln!("error: cannot read '{path}': {e}");
                process::exit(1);
            });
            let mut interner = Interner::new();
            let ast = kodra_parser::parse(&src, &mut interner).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            let prog = kodra_bytecode::compile(&ast, &mut interner).unwrap_or_else(|e| {
                eprintln!("{e}");
                process::exit(1);
            });
            print!("{}", kodra_bytecode::disassemble_program(&prog, &interner));
        }
        other => {
            // Shorthand: `kodra file.js`
            if fs::metadata(other).is_ok() {
                let src = fs::read_to_string(other).unwrap();
                let mut vm = make_vm(use_jit);
                if let Err(e) = vm.eval(&src) {
                    eprintln!("{e}");
                    process::exit(1);
                }
            } else {
                usage();
            }
        }
    }
}
