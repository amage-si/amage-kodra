use kodra_ast::Interner;
use kodra_jit::CraneliftJit;
use kodra_vm::{FileSystemModuleLoader, Vm};
use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

fn usage() -> ! {
    eprintln!(
        "kodra — AMAGE JavaScript Engine\n\
         Usage:\n  \
         kodra run [--no-jit] [--time] [--module] <file.js|file.mjs>\n  \
         kodra eval [--no-jit] [--time] [--module] <code>\n  \
         kodra disasm [--module] <file.js|file.mjs>"
    );
    process::exit(2);
}

fn is_mjs_path(path: &str) -> bool {
    Path::new(path)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mjs"))
}

fn configure_fs_loader(vm: &mut Vm, file_path: Option<&str>) {
    let base_dir = file_path
        .and_then(|p| Path::new(p).parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(Path::to_path_buf)
        .unwrap_or_else(|| env::current_dir().unwrap_or_default());
    vm.module_state.loader = Some(Box::new(FileSystemModuleLoader::new(base_dir)));
}

fn run_file(path: &str, use_jit: bool, force_module: bool, show_time: bool) {
    let is_mod = force_module || is_mjs_path(path);
    let mut vm = make_vm(use_jit);
    configure_fs_loader(&mut vm, Some(path));
    let started = Instant::now();
    let res = if is_mod {
        let canonical = fs::canonicalize(path)
            .map(|p| p.to_string_lossy().into_owned())
            .unwrap_or_else(|_| path.to_owned());
        kodra_vm::modules::eval_module(&mut vm, &canonical)
    } else {
        let src = fs::read_to_string(path).unwrap_or_else(|e| {
            eprintln!("error: cannot read '{path}': {e}");
            process::exit(1);
        });
        vm.eval(&src)
    };
    match res {
        Ok(_) => {
            if show_time {
                eprintln!(
                    "[kodra{}] {:.3} ms",
                    if use_jit { "+jit" } else { "-interp" },
                    started.elapsed().as_secs_f64() * 1000.0
                );
            }
        }
        Err(e) => {
            eprintln!("{e}");
            process::exit(1);
        }
    }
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
    let mut force_module = false;
    let mut rest = Vec::new();
    for a in &args[1..] {
        match a.as_str() {
            "--no-jit" => use_jit = false,
            "--time" => show_time = true,
            "--module" | "--esm" => force_module = true,
            _ => rest.push(a.as_str()),
        }
    }

    match cmd {
        "run" => {
            let path = rest.first().copied().unwrap_or_else(|| usage());
            run_file(path, use_jit, force_module, show_time);
        }
        "eval" | "-e" => {
            let code = rest.first().copied().unwrap_or_else(|| usage());
            let mut vm = make_vm(use_jit);
            configure_fs_loader(&mut vm, None);
            let started = Instant::now();
            let res = if force_module {
                let cwd = env::current_dir().unwrap_or_default();
                let id = cwd.join("<eval>.mjs").to_string_lossy().into_owned();
                kodra_vm::modules::eval_module_source(&mut vm, &id, code)
                    .map(kodra_vm::Value::from_obj_id)
            } else {
                vm.eval(code)
            };
            match res {
                Ok(val) => {
                    if !force_module && !val.is_undefined() {
                        println!("{}", vm.val_to_rust_string(val));
                    }
                    if show_time {
                        eprintln!(
                            "[kodra{}] {:.3} ms",
                            if use_jit { "+jit" } else { "-interp" },
                            started.elapsed().as_secs_f64() * 1000.0
                        );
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
            let ast = if force_module || is_mjs_path(path) {
                kodra_parser::parse_module(&src, &mut interner)
            } else {
                kodra_parser::parse(&src, &mut interner)
            }
            .unwrap_or_else(|e| {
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
            // Shorthand: `kodra file.js` or `kodra file.mjs`
            if fs::metadata(other).is_ok() {
                run_file(other, use_jit, force_module, show_time);
            } else {
                usage();
            }
        }
    }
}
