use crate::op::*;
use kodra_ast::Interner;
use kodra_diag::{SourceSpan, SourceTable};
use std::fmt::Write;

pub fn disassemble_program(prog: &CompiledProgram, interner: &Interner) -> String {
    disassemble_inner(prog, interner, None)
}

pub fn disassemble_program_with_sources(
    prog: &CompiledProgram,
    interner: &Interner,
    sources: &SourceTable,
) -> String {
    disassemble_inner(prog, interner, Some(sources))
}

fn disassemble_inner(
    prog: &CompiledProgram,
    interner: &Interner,
    sources: Option<&SourceTable>,
) -> String {
    let mut out = String::new();
    for (i, chunk) in prog.chunks.iter().enumerate() {
        let name = chunk
            .name
            .map(|a| interner.resolve(a))
            .unwrap_or(match chunk.kind {
                ChunkKind::Script => "<script>",
                ChunkKind::ModuleBody => "<module>",
                ChunkKind::ModuleFactory => "<module-factory>",
                _ => {
                    if i == 0 {
                        "<script>"
                    } else {
                        "<anonymous>"
                    }
                }
            });
        let source_hdr = sources
            .and_then(|st| st.get(chunk.source_id))
            .map(|sf| format!(", src='{}'", sf.name))
            .unwrap_or_default();
        let _ = writeln!(
            out,
            "=== chunk #{i} {name} (params={}, regs={}, ics={}, upvalues={}, spans={}{source_hdr}) ===",
            chunk.param_count,
            chunk.max_regs,
            chunk.prop_ic_count(),
            chunk.upvalues.len(),
            chunk.spans.len()
        );
        let mut last_loc: Option<(u32, u32)> = None;
        for (pc, ins) in chunk.code.iter().enumerate() {
            let mut line_buf = String::with_capacity(64);
            let _ = write!(line_buf, "  {pc:04}: {:?}", ins.op);
            match ins.op {
                Op::LoadInt => {
                    let _ = write!(line_buf, " r{}, {}", ins.dst, ins.get_i32());
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    let _ = write!(line_buf, " r{}, const[{ci}] ({:?})", ins.dst, chunk.consts.get(ci));
                }
                Op::LoadBool => {
                    let _ = write!(line_buf, " r{}, {}", ins.dst, ins.flags != 0);
                }
                Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadThis
                | Op::LoadArguments
                | Op::LoadImportMeta
                | Op::NewObject
                | Op::Inc
                | Op::Dec => {
                    let _ = write!(line_buf, " r{}", ins.dst);
                }
                Op::GetGlobal | Op::SetGlobal | Op::DefineGlobal | Op::TypeofGlobal => {
                    let atom = kodra_ast::Atom(ins.get_u32());
                    let _ = write!(line_buf, " r{}, '{}'", ins.dst, interner.resolve(atom));
                }
                Op::Jump => {
                    let _ = write!(line_buf, " -> {:04}", ins.get_u32());
                }
                Op::JumpIfFalse | Op::JumpIfTrue | Op::JumpIfNullish | Op::JumpIfNotNullish => {
                    let _ = write!(line_buf, " r{} -> {:04}", ins.dst, ins.get_u32());
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let _ = write!(line_buf, " r{}, r{} -> {:04}", ins.dst, ins.a, ins.b);
                }
                Op::GetProp | Op::SetProp | Op::DefineProp | Op::DeleteProp => {
                    let prop = chunk
                        .prop_ic_atom_opt(ins.b as usize)
                        .map(|atom| interner.resolve(atom))
                        .unwrap_or("?");
                    let _ = write!(line_buf, " r{}, r{}, .'{prop}' (ic={})", ins.dst, ins.a, ins.b);
                }
                Op::AddIntImm => {
                    let _ = write!(line_buf, " r{}, r{}, {}", ins.dst, ins.a, ins.b as i16);
                }
                Op::Call | Op::CallThis | Op::Construct => {
                    let _ = write!(
                        line_buf,
                        " r{}, fn=r{}, base=r{}, argc={}",
                        ins.dst, ins.a, ins.b, ins.flags
                    );
                }
                Op::CreateClosure => {
                    let _ = write!(
                        line_buf,
                        " r{}, chunk#{}",
                        ins.dst,
                        chunk.resolve_closure_chunk(ins.get_u32())
                    );
                }
                Op::Return => {
                    let _ = write!(line_buf, " r{}", ins.a);
                }
                Op::Yield => {
                    if ins.flags == 1 {
                        let _ = write!(line_buf, " (initial)");
                    } else {
                        let _ = write!(line_buf, " r{}, r{}", ins.dst, ins.a);
                    }
                }
                Op::YieldStar => {
                    let _ = write!(line_buf, " r{}, r{}", ins.dst, ins.a);
                }
                Op::IterClose => {
                    let _ = write!(line_buf, " iter=r{}, done=r{} (flags={})", ins.a, ins.b, ins.flags);
                }
                Op::RequireObjectCoercible => {
                    let _ = write!(line_buf, " r{}", ins.a);
                }
                Op::ReturnUndefined | Op::PopHandler | Op::EndFinally => {}
                _ => {
                    let _ = write!(line_buf, " r{}, r{}, r{} (f={})", ins.dst, ins.a, ins.b, ins.flags);
                }
            }

            if let Some(st) = sources {
                let sp = chunk.span_at_pc(pc);
                if sp.is_valid() && chunk.source_id.is_valid() {
                    if let Some(loc) = st.resolve_location(SourceSpan::new(chunk.source_id, sp)) {
                        let pair = (loc.start.line, loc.start.col);
                        if last_loc != Some(pair) {
                            last_loc = Some(pair);
                            let pad = 46usize.saturating_sub(line_buf.len()).max(2);
                            let _ = write!(
                                line_buf,
                                "{:pad$}; {}:{}:{}",
                                "", loc.file, loc.start.line, loc.start.col
                            );
                        }
                    }
                }
            }
            out.push_str(&line_buf);
            out.push('\n');
        }
    }
    out
}
