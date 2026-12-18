pub mod compiler;
pub mod disasm;
pub mod op;

pub use compiler::{compile, compile_with_hints, CompileError};
pub use disasm::{disassemble_program, disassemble_program_with_sources};
pub use op::*;

#[cfg(test)]
mod tests {
    use super::*;
    use kodra_ast::Interner;
    use kodra_diag::{SourceKind, SourceTable};

    #[test]
    fn instr_stays_8_bytes_and_call_site_survives_complex_args() {
        assert_eq!(std::mem::size_of::<Instr>(), 8);

        let src = "function run(usuario, config) {\n  let total = 1;\n  return usuario.salavr(config.timeout);\n}\n";
        let mut interner = Interner::new();
        let ast = kodra_parser::parse(src, &mut interner).unwrap();
        let mut prog = compile(&ast, &mut interner).unwrap();

        let mut sources = SourceTable::new();
        let sid = sources.register("app.js", src, SourceKind::Js, None);
        prog.set_source_id(sid);

        // Chunk 1 is `run`
        let run_chunk = &prog.chunks[1];
        assert!(run_chunk.local_names.iter().any(|&a| interner.resolve(a) == "usuario"));
        assert!(run_chunk.local_names.iter().any(|&a| interner.resolve(a) == "config"));
        assert!(run_chunk.local_names.iter().any(|&a| interner.resolve(a) == "total"));
        assert!(!run_chunk.spans.is_empty());

        // Find CallThis instruction and confirm CallSiteInfo names `salavr`, NOT `timeout`!
        let call_pc = run_chunk
            .code
            .iter()
            .position(|ins| ins.op == Op::CallThis)
            .expect("expected CallThis");
        let site = run_chunk
            .call_site_at_pc(call_pc)
            .expect("expected CallSiteInfo at CallThis");
        assert_eq!(interner.resolve(site.prop), "salavr");

        let sp = run_chunk.span_at_pc(call_pc);
        assert!(sp.is_valid());

        let dis = disassemble_program_with_sources(&prog, &interner, &sources);
        assert!(dis.contains("; app.js:3:"));
    }
}
