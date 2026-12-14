mod args;
mod cmd_check;
mod cmd_repl;
mod cmd_run;
mod cmd_test;
mod cmd_wasm;
mod diag_bridge;
mod json;
mod loader;

use args::{parse_cli, print_help, print_version, Command, EXIT_CLI_ERROR, EXIT_OK};
use diag_bridge::CliDiag;
use json::JsonWriter;
use std::env;
use std::process;

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let exit_code = match parse_cli(&raw_args) {
        Ok(cmd) => match cmd {
            Command::Run(opts) => cmd_run::cmd_run(opts),
            Command::Eval(opts) => cmd_run::cmd_eval(opts),
            Command::Check(opts) => cmd_check::cmd_check(opts),
            Command::Test(opts) => cmd_test::cmd_test(opts),
            Command::TestWorker(opts) => cmd_test::cmd_test_worker(opts),
            Command::WasmBuild(opts) => cmd_wasm::cmd_wasm_build(opts),
            Command::Repl(opts) => cmd_repl::cmd_repl(opts),
            Command::Disasm(opts) => cmd_run::cmd_disasm(opts),
            Command::Explain { code, json, color } => cmd_run::cmd_explain(&code, json, color),
            Command::Version { json } => {
                print_version(json);
                EXIT_OK
            }
            Command::Help { topic, json } => {
                print_help(topic.as_deref(), json);
                EXIT_OK
            }
        },
        Err(err) => {
            let diag = CliDiag::simple("KODRA_E7001", "CliError", "cli", err.message)
                .with_hint(err.hint);
            if err.json {
                let mut w = JsonWriter::new();
                w.begin_object();
                w.kv_u64("schema_version", 1);
                w.kv_str("command", &err.command);
                w.kv_bool("ok", false);
                w.kv_i64("exit_code", EXIT_CLI_ERROR as i64);
                w.key("diagnostics");
                w.begin_array();
                diag.write_json(&mut w);
                w.end_array();
                w.end_object();
                println!("{}", w.into_string());
            } else {
                let color = args::default_color(false, false);
                eprint!("{}", diag.render_human(color));
            }
            EXIT_CLI_ERROR
        }
    };
    process::exit(exit_code);
}
