mod args;
mod cmd_check;
mod cmd_profile;
mod cmd_repl;
mod cmd_run;
mod cmd_test;
mod cmd_wasm;
mod diag_bridge;
mod json;
mod loader;
mod ts_hints;

use args::{parse_cli, print_help, print_version, Command, EXIT_CLI_ERROR, EXIT_OK};
use diag_bridge::{diag_cli_error, render_human};
use kodra_diag::json::{write_diagnostic_json, JsonWriter, SCHEMA_VERSION};
use kodra_diag::SourceTable;
use std::env;
use std::process;

fn main() {
    let raw_args: Vec<String> = env::args().skip(1).collect();
    let exit_code = match parse_cli(&raw_args) {
        Ok(cmd) => match cmd {
            Command::Run(opts) => cmd_run::cmd_run(opts),
            Command::Eval(opts) => cmd_run::cmd_eval(opts),
            Command::Profile(opts) => cmd_profile::cmd_profile(opts),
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
            let diag = diag_cli_error(err.message, err.hint);
            let empty_sources = SourceTable::new();
            if err.json {
                let mut w = JsonWriter::new();
                w.begin_obj();
                w.key_u32("schema_version", SCHEMA_VERSION);
                w.key_str("command", &err.command);
                w.key_bool("ok", false);
                w.key_i64("exit_code", EXIT_CLI_ERROR as i64);
                w.key_arr("diagnostics", |w| {
                    write_diagnostic_json(w, &diag, &empty_sources);
                });
                w.end_obj();
                println!("{}", w.finish());
            } else {
                let color = args::default_color(false, false);
                eprint!("{}", render_human(&diag, &empty_sources, color));
            }
            EXIT_CLI_ERROR
        }
    };
    process::exit(exit_code);
}
