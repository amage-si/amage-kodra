use crate::op::*;
use kodra_ast::Interner;
use std::fmt::Write;

pub fn disassemble_program(prog: &CompiledProgram, interner: &Interner) -> String {
    let mut out = String::new();
    for (i, chunk) in prog.chunks.iter().enumerate() {
        let name = chunk
            .name
            .map(|a| interner.resolve(a))
            .unwrap_or(if i == 0 { "<script>" } else { "<anonymous>" });
        let _ = writeln!(
            out,
            "=== chunk #{i} {name} (params={}, regs={}, ics={}, upvalues={}) ===",
            chunk.param_count,
            chunk.max_regs,
            chunk.prop_ics.len(),
            chunk.upvalues.len()
        );
        for (pc, ins) in chunk.code.iter().enumerate() {
            let _ = write!(out, "  {pc:04}: {:?}", ins.op);
            match ins.op {
                Op::LoadInt => {
                    let _ = writeln!(out, " r{}, {}", ins.dst, ins.get_i32());
                }
                Op::LoadConst => {
                    let ci = ins.get_u32() as usize;
                    let _ = writeln!(out, " r{}, const[{ci}] ({:?})", ins.dst, chunk.consts.get(ci));
                }
                Op::LoadBool => {
                    let _ = writeln!(out, " r{}, {}", ins.dst, ins.flags != 0);
                }
                Op::LoadUndefined
                | Op::LoadNull
                | Op::LoadThis
                | Op::LoadArguments
                | Op::LoadImportMeta
                | Op::NewObject
                | Op::Inc
                | Op::Dec => {
                    let _ = writeln!(out, " r{}", ins.dst);
                }
                Op::GetGlobal | Op::SetGlobal | Op::DefineGlobal | Op::TypeofGlobal => {
                    let atom = kodra_ast::Atom(ins.get_u32());
                    let _ = writeln!(out, " r{}, '{}'", ins.dst, interner.resolve(atom));
                }
                Op::Jump => {
                    let _ = writeln!(out, " -> {:04}", ins.get_u32());
                }
                Op::JumpIfFalse | Op::JumpIfTrue | Op::JumpIfNullish | Op::JumpIfNotNullish => {
                    let _ = writeln!(out, " r{} -> {:04}", ins.dst, ins.get_u32());
                }
                Op::LtJumpFalse
                | Op::LteJumpFalse
                | Op::GtJumpFalse
                | Op::GteJumpFalse
                | Op::StrictEqJumpFalse
                | Op::StrictNeqJumpFalse => {
                    let _ = writeln!(out, " r{}, r{} -> {:04}", ins.dst, ins.a, ins.b);
                }
                Op::GetProp | Op::SetProp | Op::DefineProp | Op::DeleteProp => {
                    let prop = chunk
                        .prop_ics
                        .get(ins.b as usize)
                        .map(|ic| interner.resolve(ic.atom))
                        .unwrap_or("?");
                    let _ = writeln!(out, " r{}, r{}, .'{prop}' (ic={})", ins.dst, ins.a, ins.b);
                }
                Op::AddIntImm => {
                    let _ = writeln!(out, " r{}, r{}, {}", ins.dst, ins.a, ins.b as i16);
                }
                Op::Call | Op::CallThis | Op::Construct => {
                    let _ = writeln!(out, " r{}, fn=r{}, base=r{}, argc={}", ins.dst, ins.a, ins.b, ins.flags);
                }
                Op::CreateClosure => {
                    let _ = writeln!(out, " r{}, chunk#{}", ins.dst, ins.get_u32());
                }
                Op::Return => {
                    let _ = writeln!(out, " r{}", ins.a);
                }
                Op::Yield => {
                    if ins.flags == 1 {
                        let _ = writeln!(out, " (initial)");
                    } else {
                        let _ = writeln!(out, " r{}, r{}", ins.dst, ins.a);
                    }
                }
                Op::YieldStar => {
                    let _ = writeln!(out, " r{}, r{}", ins.dst, ins.a);
                }
                Op::IterClose => {
                    let _ = writeln!(out, " iter=r{}, done=r{} (flags={})", ins.a, ins.b, ins.flags);
                }
                Op::RequireObjectCoercible => {
                    let _ = writeln!(out, " r{}", ins.a);
                }
                Op::ReturnUndefined | Op::PopHandler | Op::EndFinally => {
                    let _ = writeln!(out);
                }
                _ => {
                    let _ = writeln!(out, " r{}, r{}, r{} (f={})", ins.dst, ins.a, ins.b, ins.flags);
                }
            }
        }
    }
    out
}
