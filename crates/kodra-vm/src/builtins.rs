use crate::heap::{
    map_key_hash, BoundFnData, MapData, NativeFnPtr, ObjKind, PromiseReaction, PromiseState,
    SetData, NO_EXTRA,
};
use crate::json::{json_parse, json_stringify};
use crate::shape::INVALID_OBJ;
use crate::value::{Value, JIT_EXCEPTION_BITS};
use crate::vm::{JitFn, Vm};
use kodra_ast::{atoms, Atom};
use rustc_hash::FxHashMap;
use std::borrow::Cow;
use std::time::{SystemTime, UNIX_EPOCH};

fn def_fn(vm: &mut Vm, obj: u32, name: Atom, func: NativeFnPtr) {
    let f = vm.heap.alloc_native_fn(name, func);
    vm.heap.set_own_prop(obj, name, Value::from_obj_id(f));
}

fn def_fn_named(vm: &mut Vm, obj: u32, name: &str, func: NativeFnPtr) {
    let atom = vm.interner.intern(name);
    def_fn(vm, obj, atom, func);
}

fn def_const_named(vm: &mut Vm, obj: u32, name: &str, val: Value) {
    let atom = vm.interner.intern(name);
    vm.heap.set_own_prop(obj, atom, val);
}

fn def_global_fn_named(vm: &mut Vm, global_obj: u32, name: &str, func: NativeFnPtr) {
    let atom = vm.interner.intern(name);
    let f = Value::from_obj_id(vm.heap.alloc_native_fn(atom, func));
    vm.set_global(atom, f);
    vm.heap.set_own_prop(global_obj, atom, f);
}

#[inline]
fn is_callable(vm: &Vm, v: Value) -> bool {
    v.as_obj_id().is_some_and(|oid| {
        matches!(
            vm.heap.objects[oid as usize].kind,
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
        )
    })
}

/// If `cb` is a closure with no captured upvalues and JIT is enabled, return its `chunk_idx`.
#[inline]
fn resolve_jit_chunk(vm: &Vm, cb: Value) -> Option<usize> {
    if !vm.jit_enabled {
        return None;
    }
    let oid = cb.as_obj_id()?;
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Closure {
        let cl = &vm.heap.closures[obj.extra as usize];
        if cl.upvalues.is_empty() {
            return Some(cl.chunk_idx as usize);
        }
    }
    None
}

/// Invoke an already-compiled Cranelift `JitFn` directly, assuming `vm.sync_jit_ptrs()`
/// was called before entering the loop (and JIT helpers re-sync on allocation).
#[inline(always)]
fn call_jit_direct(
    vm: &mut Vm,
    jit_fn: JitFn,
    this_bits: u64,
    args: &[Value],
) -> Result<Value, Value> {
    let ret_bits = jit_fn(
        vm as *mut Vm,
        this_bits,
        args.as_ptr() as *const u64,
        args.len() as u32,
    );
    if ret_bits == JIT_EXCEPTION_BITS {
        let err = Value::from_bits(vm.pending_exception_bits);
        vm.pending_exception_bits = 0;
        return Err(err);
    }
    Ok(Value::from_bits(ret_bits))
}

#[inline]
fn val_as_cow_str<'a>(vm: &'a Vm, v: Value) -> Cow<'a, str> {
    if let Some(sid) = v.as_str_id() {
        Cow::Borrowed(vm.heap.str_ref(sid))
    } else {
        Cow::Owned(vm.val_to_rust_string(v))
    }
}

/// Stack-backed small substring to avoid intermediate heap allocation when `len <= 32`
/// (which `Heap::alloc_str` interns directly without allocating on hit).
enum SmallSub {
    Empty,
    Stack([u8; 32], usize),
    Owned(String),
}

impl SmallSub {
    #[inline]
    fn from_str(s: &str) -> Self {
        let len = s.len();
        if len == 0 {
            Self::Empty
        } else if len <= 32 {
            let mut buf = [0u8; 32];
            buf[..len].copy_from_slice(s.as_bytes());
            Self::Stack(buf, len)
        } else {
            Self::Owned(s.to_owned())
        }
    }

    #[inline]
    fn alloc(self, vm: &mut Vm) -> Value {
        match self {
            Self::Empty => Value::from_str_id(0),
            Self::Stack(buf, len) => {
                // SAFETY: `buf[..len]` was copied verbatim from a valid UTF-8 `&str`.
                let s = unsafe { std::str::from_utf8_unchecked(&buf[..len]) };
                Value::from_str_id(vm.heap.alloc_str(s))
            }
            Self::Owned(s) => Value::from_str_id(vm.heap.alloc_string(s)),
        }
    }
}

pub fn install_builtins(vm: &mut Vm) {
    // 1. Create prototype chain roots
    let null_root = vm.heap.shapes.root_for_proto(INVALID_OBJ);
    let obj_proto = vm.heap.alloc_obj(null_root, ObjKind::Plain, NO_EXTRA);
    vm.heap.object_proto = obj_proto;
    vm.heap.plain_root_shape = vm.heap.shapes.root_for_proto(obj_proto);

    let fn_proto = vm.heap.alloc_plain_obj();
    vm.heap.function_proto = fn_proto;
    vm.heap.fn_root_shape = vm.heap.shapes.root_for_proto(fn_proto);

    let arr_proto = vm.heap.alloc_plain_obj();
    vm.heap.array_proto = arr_proto;
    vm.heap.array_root_shape = vm.heap.shapes.root_for_proto(arr_proto);

    let str_proto = vm.heap.alloc_plain_obj();
    vm.heap.string_proto = str_proto;

    let num_proto = vm.heap.alloc_plain_obj();
    vm.heap.number_proto = num_proto;

    let map_proto = vm.heap.alloc_plain_obj();
    vm.heap.map_proto = map_proto;
    vm.heap.map_root_shape = vm.heap.shapes.root_for_proto(map_proto);

    let set_proto = vm.heap.alloc_plain_obj();
    vm.heap.set_proto = set_proto;
    vm.heap.set_root_shape = vm.heap.shapes.root_for_proto(set_proto);

    let date_proto = vm.heap.alloc_plain_obj();
    vm.heap.date_proto = date_proto;
    vm.heap.date_root_shape = vm.heap.shapes.root_for_proto(date_proto);

    let regexp_proto = vm.heap.alloc_plain_obj();
    vm.heap.regexp_proto = regexp_proto;
    vm.heap.regexp_root_shape = vm.heap.shapes.root_for_proto(regexp_proto);

    let err_proto = vm.heap.alloc_plain_obj();
    vm.heap.error_proto = err_proto;
    vm.heap.error_root_shape = vm.heap.shapes.root_for_proto(err_proto);

    let prom_proto = vm.heap.alloc_plain_obj();
    vm.heap.promise_proto = prom_proto;
    vm.heap.promise_root_shape = vm.heap.shapes.root_for_proto(prom_proto);

    let global_obj = vm.heap.alloc_plain_obj();
    vm.global_obj = global_obj;

    // 2. Object.prototype & Object constructor
    def_fn(vm, obj_proto, atoms::HAS_OWN_PROPERTY, obj_has_own_property);
    def_fn(vm, obj_proto, atoms::TO_STRING, obj_to_string);

    let object_ctor = vm.heap.alloc_native_fn(atoms::OBJECT, object_ctor_fn);
    vm.heap.set_own_prop(object_ctor, atoms::PROTOTYPE, Value::from_obj_id(obj_proto));
    def_fn(vm, object_ctor, atoms::KEYS, object_keys);
    def_fn(vm, object_ctor, atoms::VALUES, object_values);
    def_fn(vm, object_ctor, atoms::ENTRIES, object_entries);
    def_fn(vm, object_ctor, atoms::FROM_ENTRIES, object_from_entries);
    def_fn(vm, object_ctor, atoms::ASSIGN, object_assign);
    def_fn(vm, object_ctor, atoms::CREATE, object_create);
    def_fn(vm, object_ctor, atoms::HAS_OWN, object_has_own);
    def_fn(vm, object_ctor, atoms::IS, object_is);
    def_fn(vm, object_ctor, atoms::FREEZE, object_freeze);
    def_fn(vm, object_ctor, atoms::GET_PROTOTYPE_OF, object_get_proto);
    def_fn(vm, object_ctor, atoms::SET_PROTOTYPE_OF, object_set_proto);
    def_fn(vm, object_ctor, atoms::DEFINE_PROPERTY, object_define_property);
    def_fn_named(vm, object_ctor, "getOwnPropertyNames", object_get_own_property_names);
    def_fn_named(vm, object_ctor, "groupBy", object_group_by);
    vm.set_global(atoms::OBJECT, Value::from_obj_id(object_ctor));

    // 3. Function.prototype
    def_fn(vm, fn_proto, atoms::CALL, fn_call);
    def_fn(vm, fn_proto, atoms::APPLY, fn_apply);
    def_fn(vm, fn_proto, atoms::BIND, fn_bind);

    // 4. Array.prototype & Array constructor
    def_fn(vm, arr_proto, atoms::PUSH, arr_push);
    def_fn(vm, arr_proto, atoms::POP, arr_pop);
    def_fn(vm, arr_proto, atoms::SHIFT, arr_shift);
    def_fn(vm, arr_proto, atoms::UNSHIFT, arr_unshift);
    def_fn(vm, arr_proto, atoms::MAP_FN, arr_map);
    def_fn(vm, arr_proto, atoms::FILTER, arr_filter);
    def_fn(vm, arr_proto, atoms::REDUCE, arr_reduce);
    def_fn_named(vm, arr_proto, "reduceRight", arr_reduce_right);
    def_fn(vm, arr_proto, atoms::FOR_EACH, arr_for_each);
    def_fn(vm, arr_proto, atoms::FIND, arr_find);
    def_fn(vm, arr_proto, atoms::FIND_INDEX, arr_find_index);
    def_fn(vm, arr_proto, atoms::SOME, arr_some);
    def_fn(vm, arr_proto, atoms::EVERY, arr_every);
    def_fn(vm, arr_proto, atoms::INCLUDES, arr_includes);
    def_fn(vm, arr_proto, atoms::INDEX_OF, arr_index_of);
    def_fn(vm, arr_proto, atoms::LAST_INDEX_OF, arr_last_index_of);
    def_fn(vm, arr_proto, atoms::SLICE, arr_slice);
    def_fn(vm, arr_proto, atoms::SPLICE, arr_splice);
    def_fn(vm, arr_proto, atoms::CONCAT, arr_concat);
    def_fn(vm, arr_proto, atoms::JOIN, arr_join);
    def_fn(vm, arr_proto, atoms::REVERSE, arr_reverse);
    def_fn(vm, arr_proto, atoms::SORT, arr_sort);
    def_fn(vm, arr_proto, atoms::FLAT, arr_flat);
    def_fn(vm, arr_proto, atoms::FLAT_MAP, arr_flat_map);
    def_fn(vm, arr_proto, atoms::FILL, arr_fill);
    def_fn(vm, arr_proto, atoms::AT, arr_at);
    def_fn(vm, arr_proto, atoms::TO_STRING, arr_to_string);
    def_fn_named(vm, arr_proto, "findLast", arr_find_last);
    def_fn_named(vm, arr_proto, "findLastIndex", arr_find_last_index);
    def_fn_named(vm, arr_proto, "toSorted", arr_to_sorted);
    def_fn_named(vm, arr_proto, "toReversed", arr_to_reversed);
    def_fn_named(vm, arr_proto, "with", arr_with);
    def_fn(vm, arr_proto, atoms::KEYS, arr_keys);
    def_fn(vm, arr_proto, atoms::VALUES, arr_values);
    def_fn(vm, arr_proto, atoms::ENTRIES, arr_entries);

    let array_ctor = vm.heap.alloc_native_fn(atoms::ARRAY, array_ctor_fn);
    vm.heap.set_own_prop(array_ctor, atoms::PROTOTYPE, Value::from_obj_id(arr_proto));
    def_fn(vm, array_ctor, atoms::IS_ARRAY, array_is_array);
    def_fn(vm, array_ctor, atoms::FROM, array_from);
    def_fn_named(vm, array_ctor, "of", array_of);
    vm.set_global(atoms::ARRAY, Value::from_obj_id(array_ctor));

    // 5. String.prototype & String constructor
    def_fn(vm, str_proto, atoms::REPEAT, str_repeat);
    def_fn(vm, str_proto, atoms::PAD_START, str_pad_start);
    def_fn(vm, str_proto, atoms::PAD_END, str_pad_end);
    def_fn(vm, str_proto, atoms::SLICE, str_slice);
    def_fn(vm, str_proto, atoms::SUBSTRING, str_substring);
    def_fn(vm, str_proto, atoms::SPLIT, str_split);
    def_fn(vm, str_proto, atoms::INDEX_OF, str_index_of);
    def_fn(vm, str_proto, atoms::LAST_INDEX_OF, str_last_index_of);
    def_fn(vm, str_proto, atoms::INCLUDES, str_includes);
    def_fn(vm, str_proto, atoms::STARTS_WITH, str_starts_with);
    def_fn(vm, str_proto, atoms::ENDS_WITH, str_ends_with);
    def_fn(vm, str_proto, atoms::TRIM, str_trim);
    def_fn(vm, str_proto, atoms::TRIM_START, str_trim_start);
    def_fn(vm, str_proto, atoms::TRIM_END, str_trim_end);
    def_fn(vm, str_proto, atoms::TO_LOWER_CASE, str_to_lower);
    def_fn(vm, str_proto, atoms::TO_UPPER_CASE, str_to_upper);
    def_fn(vm, str_proto, atoms::CHAR_AT, str_char_at);
    def_fn(vm, str_proto, atoms::CHAR_CODE_AT, str_char_code_at);
    def_fn(vm, str_proto, atoms::REPLACE, str_replace);
    def_fn(vm, str_proto, atoms::REPLACE_ALL, str_replace_all);
    def_fn(vm, str_proto, atoms::CONCAT, str_concat);
    def_fn(vm, str_proto, atoms::AT, str_at);
    def_fn(vm, str_proto, atoms::TO_STRING, str_to_string);
    def_fn_named(vm, str_proto, "codePointAt", str_code_point_at);

    let string_ctor = vm.heap.alloc_native_fn(atoms::STRING, string_ctor_fn);
    vm.heap.set_own_prop(string_ctor, atoms::PROTOTYPE, Value::from_obj_id(str_proto));
    def_fn(vm, string_ctor, atoms::FROM_CHAR_CODE, string_from_char_code);
    def_fn_named(vm, string_ctor, "fromCodePoint", string_from_code_point);
    vm.set_global(atoms::STRING, Value::from_obj_id(string_ctor));

    // 6. Number.prototype & Number constructor
    def_fn(vm, num_proto, atoms::TO_STRING, num_to_string);
    def_fn(vm, num_proto, atoms::TO_FIXED, num_to_fixed);

    let number_ctor = vm.heap.alloc_native_fn(atoms::NUMBER, number_ctor_fn);
    vm.heap.set_own_prop(number_ctor, atoms::PROTOTYPE, Value::from_obj_id(num_proto));
    def_fn(vm, number_ctor, atoms::IS_INTEGER, number_is_integer);
    def_fn(vm, number_ctor, atoms::IS_SAFE_INTEGER, number_is_safe_integer);
    def_fn(vm, number_ctor, atoms::IS_FINITE, number_is_finite);
    def_fn(vm, number_ctor, atoms::IS_NAN, number_is_nan);
    def_fn(vm, number_ctor, atoms::PARSE_INT, global_parse_int);
    def_fn(vm, number_ctor, atoms::PARSE_FLOAT, global_parse_float);
    vm.heap.set_own_prop(number_ctor, atoms::MAX_SAFE_INTEGER, Value::from_f64(9007199254740991.0));
    vm.heap.set_own_prop(number_ctor, atoms::MIN_SAFE_INTEGER, Value::from_f64(-9007199254740991.0));
    vm.heap.set_own_prop(number_ctor, atoms::EPSILON, Value::from_f64(f64::EPSILON));
    vm.heap.set_own_prop(number_ctor, atoms::NAN, Value::NAN);
    def_const_named(vm, number_ctor, "MAX_VALUE", Value::from_f64(f64::MAX));
    def_const_named(vm, number_ctor, "MIN_VALUE", Value::from_f64(f64::from_bits(1)));
    def_const_named(vm, number_ctor, "POSITIVE_INFINITY", Value::from_f64(f64::INFINITY));
    def_const_named(vm, number_ctor, "NEGATIVE_INFINITY", Value::from_f64(f64::NEG_INFINITY));
    vm.set_global(atoms::NUMBER, Value::from_obj_id(number_ctor));

    // 7. Boolean constructor
    let bool_ctor = vm.heap.alloc_native_fn(atoms::BOOLEAN, boolean_ctor_fn);
    vm.set_global(atoms::BOOLEAN, Value::from_obj_id(bool_ctor));

    // 8. Math object
    let math_obj = vm.heap.alloc_plain_obj();
    def_fn(vm, math_obj, atoms::FLOOR, math_floor);
    def_fn(vm, math_obj, atoms::CEIL, math_ceil);
    def_fn(vm, math_obj, atoms::ROUND, math_round);
    def_fn(vm, math_obj, atoms::ABS, math_abs);
    def_fn(vm, math_obj, atoms::MIN, math_min);
    def_fn(vm, math_obj, atoms::MAX, math_max);
    def_fn(vm, math_obj, atoms::SQRT, math_sqrt);
    def_fn(vm, math_obj, atoms::POW, math_pow);
    def_fn(vm, math_obj, atoms::RANDOM, math_random);
    def_fn(vm, math_obj, atoms::LOG, math_log);
    def_fn(vm, math_obj, atoms::MATH_LOG, math_log2);
    def_fn(vm, math_obj, atoms::LOG10, math_log10);
    def_fn(vm, math_obj, atoms::TRUNC, math_trunc);
    def_fn(vm, math_obj, atoms::SIGN, math_sign);
    def_fn(vm, math_obj, atoms::IMUL, math_imul);
    def_fn(vm, math_obj, atoms::CLZ32, math_clz32);
    def_fn(vm, math_obj, atoms::SIN, math_sin);
    def_fn(vm, math_obj, atoms::COS, math_cos);
    def_fn_named(vm, math_obj, "exp", math_exp);
    def_fn_named(vm, math_obj, "cbrt", math_cbrt);
    def_fn_named(vm, math_obj, "hypot", math_hypot);
    def_fn_named(vm, math_obj, "tan", math_tan);
    def_fn_named(vm, math_obj, "asin", math_asin);
    def_fn_named(vm, math_obj, "acos", math_acos);
    def_fn_named(vm, math_obj, "atan", math_atan);
    def_fn_named(vm, math_obj, "atan2", math_atan2);
    def_fn_named(vm, math_obj, "fround", math_fround);
    def_fn_named(vm, math_obj, "sinh", math_sinh);
    def_fn_named(vm, math_obj, "cosh", math_cosh);
    def_fn_named(vm, math_obj, "tanh", math_tanh);
    vm.heap.set_own_prop(math_obj, atoms::PI, Value::from_f64(std::f64::consts::PI));
    vm.heap.set_own_prop(math_obj, atoms::E, Value::from_f64(std::f64::consts::E));
    def_const_named(vm, math_obj, "LN2", Value::from_f64(std::f64::consts::LN_2));
    def_const_named(vm, math_obj, "LN10", Value::from_f64(std::f64::consts::LN_10));
    def_const_named(vm, math_obj, "LOG2E", Value::from_f64(std::f64::consts::LOG2_E));
    def_const_named(vm, math_obj, "LOG10E", Value::from_f64(std::f64::consts::LOG10_E));
    def_const_named(vm, math_obj, "SQRT2", Value::from_f64(std::f64::consts::SQRT_2));
    def_const_named(vm, math_obj, "SQRT1_2", Value::from_f64(std::f64::consts::FRAC_1_SQRT_2));
    vm.set_global(atoms::MATH, Value::from_obj_id(math_obj));

    // 9. JSON object
    let json_obj = vm.heap.alloc_plain_obj();
    def_fn(vm, json_obj, atoms::PARSE, json_parse_fn);
    def_fn(vm, json_obj, atoms::STRINGIFY, json_stringify_fn);
    vm.set_global(atoms::JSON, Value::from_obj_id(json_obj));

    // 10. Map & Set
    def_fn(vm, map_proto, atoms::GET, map_get);
    def_fn(vm, map_proto, atoms::SET_FN, map_set);
    def_fn(vm, map_proto, atoms::HAS, map_has);
    def_fn(vm, map_proto, atoms::DELETE, map_delete);
    def_fn(vm, map_proto, atoms::CLEAR, map_clear);
    def_fn(vm, map_proto, atoms::FOR_EACH, map_for_each);
    def_fn(vm, map_proto, atoms::KEYS, map_keys);
    def_fn(vm, map_proto, atoms::VALUES, map_values);
    def_fn(vm, map_proto, atoms::ENTRIES, map_entries);
    let map_ctor = vm.heap.alloc_native_fn(atoms::MAP, map_ctor_fn);
    vm.heap.set_own_prop(map_ctor, atoms::PROTOTYPE, Value::from_obj_id(map_proto));
    vm.set_global(atoms::MAP, Value::from_obj_id(map_ctor));

    def_fn(vm, set_proto, atoms::ADD, set_add);
    def_fn(vm, set_proto, atoms::HAS, set_has);
    def_fn(vm, set_proto, atoms::DELETE, set_delete);
    def_fn(vm, set_proto, atoms::CLEAR, set_clear);
    def_fn(vm, set_proto, atoms::FOR_EACH, set_for_each);
    def_fn(vm, set_proto, atoms::KEYS, set_values);
    def_fn(vm, set_proto, atoms::VALUES, set_values);
    def_fn(vm, set_proto, atoms::ENTRIES, set_entries);
    let set_ctor = vm.heap.alloc_native_fn(atoms::SET_FN, set_ctor_fn);
    vm.heap.set_own_prop(set_ctor, atoms::PROTOTYPE, Value::from_obj_id(set_proto));
    vm.set_global(atoms::SET, Value::from_obj_id(set_ctor));

    // 11. Date
    def_fn(vm, date_proto, atoms::GET_TIME, date_get_time);
    def_fn(vm, date_proto, atoms::VALUE_OF, date_get_time);
    def_fn(vm, date_proto, atoms::TO_ISO_STRING, date_to_iso_string);
    def_fn_named(vm, date_proto, "getUTCFullYear", date_get_utc_full_year);
    def_fn_named(vm, date_proto, "getUTCMonth", date_get_utc_month);
    def_fn_named(vm, date_proto, "getUTCDate", date_get_utc_date);
    def_fn_named(vm, date_proto, "getUTCHours", date_get_utc_hours);
    def_fn_named(vm, date_proto, "getUTCMinutes", date_get_utc_minutes);
    def_fn_named(vm, date_proto, "getUTCSeconds", date_get_utc_seconds);
    def_fn_named(vm, date_proto, "getUTCMilliseconds", date_get_utc_milliseconds);
    def_fn_named(vm, date_proto, "getUTCDay", date_get_utc_day);
    let date_ctor = vm.heap.alloc_native_fn(atoms::DATE, date_ctor_fn);
    vm.heap.set_own_prop(date_ctor, atoms::PROTOTYPE, Value::from_obj_id(date_proto));
    def_fn(vm, date_ctor, atoms::NOW, date_now);
    def_fn(vm, date_ctor, atoms::PARSE, date_parse_fn);
    vm.set_global(atoms::DATE, Value::from_obj_id(date_ctor));

    // 12. Promise
    def_fn(vm, prom_proto, atoms::THEN, promise_then);
    def_fn(vm, prom_proto, atoms::CATCH, promise_catch);
    def_fn(vm, prom_proto, atoms::FINALLY, promise_finally);
    let prom_ctor = vm.heap.alloc_native_fn(atoms::PROMISE, promise_ctor_fn);
    vm.heap.set_own_prop(prom_ctor, atoms::PROTOTYPE, Value::from_obj_id(prom_proto));
    def_fn(vm, prom_ctor, atoms::RESOLVE, promise_resolve);
    def_fn(vm, prom_ctor, atoms::REJECT, promise_reject);
    def_fn(vm, prom_ctor, atoms::ALL, promise_all);
    vm.set_global(atoms::PROMISE, Value::from_obj_id(prom_ctor));

    // 13. Error constructors
    for (atom, fn_ptr) in [
        (atoms::ERROR, error_ctor as NativeFnPtr),
        (atoms::TYPE_ERROR, type_error_ctor),
        (atoms::RANGE_ERROR, range_error_ctor),
        (atoms::REFERENCE_ERROR, reference_error_ctor),
        (atoms::SYNTAX_ERROR, syntax_error_ctor),
    ] {
        let ctor = vm.heap.alloc_native_fn(atom, fn_ptr);
        vm.heap.set_own_prop(ctor, atoms::PROTOTYPE, Value::from_obj_id(err_proto));
        vm.set_global(atom, Value::from_obj_id(ctor));
    }

    // 14. RegExp
    def_fn(vm, regexp_proto, atoms::TEST, regexp_test);
    let regexp_ctor = vm.heap.alloc_native_fn(atoms::REGEXP, regexp_ctor_fn);
    vm.heap.set_own_prop(regexp_ctor, atoms::PROTOTYPE, Value::from_obj_id(regexp_proto));
    vm.set_global(atoms::REGEXP, Value::from_obj_id(regexp_ctor));

    // 15. Symbol
    let sym_ctor = vm.heap.alloc_native_fn(atoms::SYMBOL, symbol_ctor_fn);
    vm.set_global(atoms::SYMBOL, Value::from_obj_id(sym_ctor));

    // 16. console & performance
    let console_obj = vm.heap.alloc_plain_obj();
    def_fn(vm, console_obj, atoms::LOG, console_log);
    def_fn(vm, console_obj, atoms::WARN, console_log);
    def_fn(vm, console_obj, atoms::ERROR_FN, console_log);
    vm.set_global(atoms::CONSOLE, Value::from_obj_id(console_obj));

    let perf_obj = vm.heap.alloc_plain_obj();
    def_fn(vm, perf_obj, atoms::NOW, performance_now);
    vm.set_global(atoms::PERFORMANCE, Value::from_obj_id(perf_obj));

    // 17. Global values & helper functions
    vm.set_global(atoms::UNDEFINED, Value::UNDEFINED);
    vm.set_global(atoms::NAN, Value::NAN);
    vm.set_global(atoms::INFINITY, Value::from_f64(f64::INFINITY));
    vm.set_global(atoms::GLOBAL_THIS, Value::from_obj_id(global_obj));

    let parse_int_fn = vm.heap.alloc_native_fn(atoms::PARSE_INT, global_parse_int);
    vm.set_global(atoms::PARSE_INT, Value::from_obj_id(parse_int_fn));
    let parse_float_fn = vm.heap.alloc_native_fn(atoms::PARSE_FLOAT, global_parse_float);
    vm.set_global(atoms::PARSE_FLOAT, Value::from_obj_id(parse_float_fn));
    let is_nan_fn = vm.heap.alloc_native_fn(atoms::IS_NAN, global_is_nan);
    vm.set_global(atoms::IS_NAN, Value::from_obj_id(is_nan_fn));
    let is_fin_fn = vm.heap.alloc_native_fn(atoms::IS_FINITE, global_is_finite);
    vm.set_global(atoms::IS_FINITE, Value::from_obj_id(is_fin_fn));

    def_global_fn_named(vm, global_obj, "atob", global_atob);
    def_global_fn_named(vm, global_obj, "btoa", global_btoa);
    def_global_fn_named(vm, global_obj, "encodeURIComponent", global_encode_uri_component);
    def_global_fn_named(vm, global_obj, "decodeURIComponent", global_decode_uri_component);
    def_global_fn_named(vm, global_obj, "structuredClone", global_structured_clone);
}

// ---------- console & performance ----------

fn console_log(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut parts = Vec::with_capacity(args.len());
    for &a in args {
        parts.push(vm.val_to_rust_string(a));
    }
    let line = parts.join(" ");
    if vm.capture_output {
        vm.output_lines.push(line);
    } else {
        println!("{line}");
    }
    Ok(Value::UNDEFINED)
}

fn performance_now(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let ms = vm.start_instant.elapsed().as_secs_f64() * 1000.0;
    Ok(Value::from_f64(ms))
}

// ---------- Object ----------

fn object_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if let Some(&v) = args.first() {
        if v.is_obj() {
            return Ok(v);
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_plain_obj()))
}

fn obj_has_own_property(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    let k = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    let atom = vm.interner.intern(&k);
    Ok(Value::from_bool(vm.heap.get_own_prop(oid, atom).is_some()))
}

fn obj_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let tag = if this.is_undefined() {
        "[object Undefined]"
    } else if this.is_null() {
        "[object Null]"
    } else if this.is_bool() {
        "[object Boolean]"
    } else if this.is_number() {
        "[object Number]"
    } else if this.is_str() {
        "[object String]"
    } else if let Some(oid) = this.as_obj_id() {
        match vm.heap.objects[oid as usize].kind {
            ObjKind::Array => "[object Array]",
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => "[object Function]",
            ObjKind::Map => "[object Map]",
            ObjKind::Set => "[object Set]",
            ObjKind::Date => "[object Date]",
            ObjKind::RegExp => "[object RegExp]",
            ObjKind::Error => "[object Error]",
            ObjKind::Promise => "[object Promise]",
            _ => "[object Object]",
        }
    } else {
        "[object Object]"
    };
    Ok(Value::from_str_id(vm.heap.alloc_str(tag)))
}

/// ECMA-262 §10.1.11.1 `OrdinaryOwnPropertyKeys`: ascending canonical array indices
/// (`0..=u32::MAX-1`) first, followed by remaining string keys in insertion order.
fn ordered_own_slots(vm: &Vm, oid: u32) -> Vec<(Atom, u16)> {
    let shape = vm.heap.objects[oid as usize].shape;
    let prop_order = &vm.heap.shapes.get(shape).prop_order;
    let mut indices: Vec<(u32, Atom, u16)> = Vec::new();
    let mut strings: Vec<(Atom, u16)> = Vec::with_capacity(prop_order.len());
    for (slot, &atom) in prop_order.iter().enumerate() {
        let s = vm.interner.resolve(atom);
        if let Some(idx) = parse_canonical_array_index(s) {
            indices.push((idx, atom, slot as u16));
        } else {
            strings.push((atom, slot as u16));
        }
    }
    if indices.is_empty() {
        return strings;
    }
    indices.sort_unstable_by_key(|&(idx, _, _)| idx);
    let mut out = Vec::with_capacity(indices.len() + strings.len());
    for (_, atom, slot) in indices {
        out.push((atom, slot));
    }
    out.extend(strings);
    out
}

#[inline]
fn parse_canonical_array_index(s: &str) -> Option<u32> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 10 {
        return None;
    }
    if b.len() > 1 && b[0] == b'0' {
        return None;
    }
    let mut v: u64 = 0;
    for &c in b {
        if !c.is_ascii_digit() {
            return None;
        }
        v = v * 10 + (c - b'0') as u64;
    }
    if v < u32::MAX as u64 {
        Some(v as u32)
    } else {
        None
    }
}

fn object_keys(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    let mut keys = Vec::new();
    if let Some(oid) = target.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array {
            let len = vm.heap.arrays[obj.extra as usize].len();
            for i in 0..len {
                let s = vm.heap.alloc_string(i.to_string());
                keys.push(Value::from_str_id(s));
            }
        }
        let ordered = ordered_own_slots(vm, oid);
        for (atom, _) in ordered {
            let s = vm.interner.resolve(atom).to_owned();
            keys.push(Value::from_str_id(vm.heap.alloc_str(&s)));
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(keys)))
}

fn object_values(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    let mut vals = Vec::new();
    if let Some(oid) = target.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array {
            vals.extend_from_slice(&vm.heap.arrays[obj.extra as usize]);
        }
        let ordered = ordered_own_slots(vm, oid);
        for (_, slot) in ordered {
            vals.push(vm.heap.get_slot(oid, slot));
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(vals)))
}

fn object_entries(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    let mut out = Vec::new();
    if let Some(oid) = target.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array {
            let arr = vm.heap.arrays[obj.extra as usize].clone();
            for (i, v) in arr.into_iter().enumerate() {
                let ks = Value::from_str_id(vm.heap.alloc_string(i.to_string()));
                out.push(Value::from_obj_id(vm.heap.alloc_array(vec![ks, v])));
            }
        }
        let ordered = ordered_own_slots(vm, oid);
        for (atom, slot) in ordered {
            let s = vm.interner.resolve(atom).to_owned();
            let ks = Value::from_str_id(vm.heap.alloc_str(&s));
            let v = vm.heap.get_slot(oid, slot);
            out.push(Value::from_obj_id(vm.heap.alloc_array(vec![ks, v])));
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn object_from_entries(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let iter = args.first().copied().unwrap_or(Value::UNDEFINED);
    let items = vm.collect_iterable(iter)?;
    let obj = vm.heap.alloc_plain_obj();
    for pair in items {
        let k = vm.get_elem(pair, Value::from_int(0))?;
        let v = vm.get_elem(pair, Value::from_int(1))?;
        let ks = vm.val_to_rust_string(k);
        let atom = vm.interner.intern(&ks);
        vm.heap.set_own_prop(obj, atom, v);
    }
    Ok(Value::from_obj_id(obj))
}

fn object_assign(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(&target) = args.first() else {
        return Err(vm.throw_type_error("Cannot convert undefined or null to object"));
    };
    let Some(toid) = target.as_obj_id() else {
        return Err(vm.throw_type_error("Object.assign target must be an object"));
    };
    for &src in &args[1..] {
        if let Some(soid) = src.as_obj_id() {
            let shape = vm.heap.objects[soid as usize].shape;
            let keys = vm.heap.shapes.get(shape).prop_order.clone();
            for (slot, atom) in keys.into_iter().enumerate() {
                let v = vm.heap.get_slot(soid, slot as u16);
                vm.heap.set_own_prop(toid, atom, v);
            }
        }
    }
    Ok(target)
}

fn object_create(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let proto_arg = args.first().copied().unwrap_or(Value::NULL);
    let proto = if proto_arg.is_null() {
        INVALID_OBJ
    } else if let Some(oid) = proto_arg.as_obj_id() {
        oid
    } else {
        return Err(vm.throw_type_error("Object prototype may only be an Object or null"));
    };
    let shape = vm.heap.shapes.root_for_proto(proto);
    let obj = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    Ok(Value::from_obj_id(obj))
}

fn object_has_own(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = args.first().and_then(|v| v.as_obj_id()) else {
        return Ok(Value::FALSE);
    };
    let k = vm.val_to_rust_string(args.get(1).copied().unwrap_or(Value::UNDEFINED));
    let atom = vm.interner.intern(&k);
    Ok(Value::from_bool(vm.heap.get_own_prop(oid, atom).is_some()))
}

fn object_is(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = args.first().copied().unwrap_or(Value::UNDEFINED);
    let b = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if a.is_number() && b.is_number() {
        let fa = a.as_number().unwrap();
        let fb = b.as_number().unwrap();
        if fa.is_nan() && fb.is_nan() {
            return Ok(Value::TRUE);
        }
        if fa == 0.0 && fb == 0.0 {
            return Ok(Value::from_bool(fa.is_sign_positive() == fb.is_sign_positive()));
        }
        return Ok(Value::from_bool(fa == fb));
    }
    Ok(Value::from_bool(vm.strict_eq(a, b)))
}

fn object_freeze(_vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(args.first().copied().unwrap_or(Value::UNDEFINED))
}

fn object_get_proto(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = args.first().and_then(|v| v.as_obj_id()) else {
        return Ok(Value::NULL);
    };
    let p = vm.heap.get_proto(oid);
    if p == INVALID_OBJ {
        Ok(Value::NULL)
    } else {
        Ok(Value::from_obj_id(p))
    }
}

fn object_set_proto(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let proto = args.get(1).copied().unwrap_or(Value::NULL);
    if let Some(oid) = obj.as_obj_id() {
        let p = proto.as_obj_id().unwrap_or(INVALID_OBJ);
        vm.heap.set_proto(oid, p);
    }
    Ok(obj)
}

fn object_define_property(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let desc = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = obj.as_obj_id() else {
        return Err(vm.throw_type_error("Object.defineProperty called on non-object"));
    };
    let ks = vm.val_to_rust_string(key);
    let atom = vm.interner.intern(&ks);
    if let Some(doid) = desc.as_obj_id() {
        let getter = vm.heap.get_prop_chain(doid, atoms::GET).map(|(v, _, _)| v);
        let setter = vm.heap.get_prop_chain(doid, atoms::SET_FN).map(|(v, _, _)| v);
        if getter.is_some() || setter.is_some() {
            vm.heap.accessors.insert(
                (oid, atom),
                crate::heap::Accessor { getter, setter },
            );
        } else if let Some((val, _, _)) = vm.heap.get_prop_chain(doid, atoms::VALUE) {
            vm.heap.set_own_prop(oid, atom, val);
        }
    }
    Ok(obj)
}

fn object_get_own_property_names(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(vm.throw_type_error("Cannot convert undefined or null to object"));
    }
    let mut keys = Vec::new();
    if let Some(oid) = target.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        let mut has_length = false;
        if obj.kind == ObjKind::Array {
            let len = vm.heap.arrays[obj.extra as usize].len();
            keys.reserve(len + 1);
            for i in 0..len {
                let mut buf = [0u8; 36];
                let s = format_i32_radix(i as i32, 10, &mut buf);
                keys.push(Value::from_str_id(vm.heap.alloc_str(s)));
            }
            keys.push(Value::from_str_id(vm.heap.alloc_str("length")));
            has_length = true;
        }
        let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();
        for atom in prop_order {
            if has_length && atom == atoms::LENGTH {
                continue;
            }
            let s = vm.interner.resolve(atom).to_owned();
            keys.push(Value::from_str_id(vm.heap.alloc_str(&s)));
        }
    } else if let Some(sid) = target.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let len = if s.is_ascii() {
            s.len()
        } else {
            s.encode_utf16().count()
        };
        keys.reserve(len + 1);
        for i in 0..len {
            let mut buf = [0u8; 36];
            let s = format_i32_radix(i as i32, 10, &mut buf);
            keys.push(Value::from_str_id(vm.heap.alloc_str(s)));
        }
        keys.push(Value::from_str_id(vm.heap.alloc_str("length")));
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(keys)))
}

fn object_group_by(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let iterable = args.first().copied().unwrap_or(Value::UNDEFINED);
    let cb = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    if !is_callable(vm, cb) {
        return Err(vm.throw_type_error("Object.groupBy callback must be a function"));
    }
    let items = vm.collect_iterable(iterable)?;
    let mut groups: Vec<(Atom, Vec<Value>)> = Vec::new();
    let mut group_idx: FxHashMap<Atom, usize> = FxHashMap::default();

    let push_group = |vm: &mut Vm,
                      groups: &mut Vec<(Atom, Vec<Value>)>,
                      group_idx: &mut FxHashMap<Atom, usize>,
                      key_val: Value,
                      item: Value| {
        let atom = if let Some(sid) = key_val.as_str_id() {
            let s: &str = &vm.heap.strings[sid as usize];
            vm.interner.intern(s)
        } else {
            let s = vm.val_to_rust_string(key_val);
            vm.interner.intern(&s)
        };
        if let Some(&g) = group_idx.get(&atom) {
            groups[g].1.push(item);
        } else {
            let g = groups.len();
            group_idx.insert(atom, g);
            groups.push((atom, vec![item]));
        }
    };

    let len = items.len();
    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut i = 0usize;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let item = items[i];
            let key_val = vm.call_value(cb, Value::UNDEFINED, &[item, Value::from_int(i as i32)])?;
            push_group(vm, &mut groups, &mut group_idx, key_val, item);
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let undef_bits = Value::UNDEFINED.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED];
            while i < len {
                let item = items[i];
                call_args[0] = item;
                call_args[1] = Value::from_int(i as i32);
                let key_val = call_jit_direct(vm, f, undef_bits, &call_args)?;
                push_group(vm, &mut groups, &mut group_idx, key_val, item);
                i += 1;
            }
        }
    }

    let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
    let out = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
    for (atom, elems) in groups {
        let arr_oid = vm.heap.alloc_array(elems);
        vm.heap.set_own_prop(out, atom, Value::from_obj_id(arr_oid));
    }
    Ok(Value::from_obj_id(out))
}

// ---------- Function ----------

fn fn_call(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let recv = args.first().copied().unwrap_or(Value::UNDEFINED);
    let call_args = if args.len() > 1 { &args[1..] } else { &[] };
    vm.call_value(this, recv, call_args)
}

fn fn_apply(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let recv = args.first().copied().unwrap_or(Value::UNDEFINED);
    let call_args = if let Some(&arr_v) = args.get(1) {
        if arr_v.is_nullish() {
            Vec::new()
        } else {
            vm.collect_iterable(arr_v)?
        }
    } else {
        Vec::new()
    };
    vm.call_value(this, recv, &call_args)
}

fn fn_bind(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(target) = this.as_obj_id() else {
        return Err(vm.throw_type_error("Bind must be called on a function"));
    };
    let bound_this = args.first().copied().unwrap_or(Value::UNDEFINED);
    let bound_args = if args.len() > 1 { args[1..].to_vec() } else { Vec::new() };
    let bid = vm.heap.bound_fns.len() as u32;
    vm.heap.bound_fns.push(BoundFnData { target, bound_this, bound_args });
    let oid = vm.heap.alloc_obj(vm.heap.fn_root_shape, ObjKind::BoundFn, bid);
    Ok(Value::from_obj_id(oid))
}

// ---------- Array ----------

fn get_array_id(vm: &mut Vm, this: Value) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array {
            return Ok(obj.extra as usize);
        }
    }
    Err(vm.throw_type_error("Array method called on non-array"))
}

fn array_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.len() == 1 && args[0].is_number() {
        let n = vm.to_i32(args[0]).max(0) as usize;
        return Ok(Value::from_obj_id(vm.heap.alloc_array(vec![Value::UNDEFINED; n])));
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(args.to_vec())))
}

fn array_is_array(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let is_arr = args
        .first()
        .and_then(|v| v.as_obj_id())
        .is_some_and(|oid| vm.heap.objects[oid as usize].kind == ObjKind::Array);
    Ok(Value::from_bool(is_arr))
}

fn array_of(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_obj_id(vm.heap.alloc_array(args.to_vec())))
}

fn array_from(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let src = args.first().copied().unwrap_or(Value::UNDEFINED);
    let map_fn = args.get(1).copied().filter(|v| !v.is_undefined());
    let this_arg = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let mut items = vm.collect_iterable(src)?;
    if let Some(cb) = map_fn {
        let len = items.len();
        let mut mapped = Vec::with_capacity(len);
        let jit_chunk = resolve_jit_chunk(vm, cb);
        let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
        let mut i = 0usize;

        if jit_fn.is_none() {
            let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
            while i < len {
                let v = vm.call_value(cb, this_arg, &[items[i], Value::from_int(i as i32)])?;
                mapped.push(v);
                i += 1;
                if checks_left > 0 {
                    checks_left -= 1;
                    if let Some(c) = jit_chunk {
                        if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                            jit_fn = Some(f);
                            break;
                        }
                    }
                }
            }
        }

        if let Some(f) = jit_fn {
            if i < len {
                vm.pending_exception_bits = 0;
                vm.sync_jit_ptrs();
                let this_bits = this_arg.bits();
                let mut call_args = [Value::UNDEFINED, Value::UNDEFINED];
                while i < len {
                    call_args[0] = items[i];
                    call_args[1] = Value::from_int(i as i32);
                    let v = call_jit_direct(vm, f, this_bits, &call_args)?;
                    mapped.push(v);
                    i += 1;
                }
            }
        }
        items = mapped;
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(items)))
}

fn arr_push(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    vm.heap.arrays[aid].extend_from_slice(args);
    vm.heap.sync_array_header(aid);
    Ok(Value::from_int(vm.heap.arrays[aid].len() as i32))
}

fn arr_pop(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let out = vm.heap.arrays[aid].pop().unwrap_or(Value::UNDEFINED);
    vm.heap.sync_array_header(aid);
    Ok(out)
}

fn arr_shift(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    if vm.heap.arrays[aid].is_empty() {
        Ok(Value::UNDEFINED)
    } else {
        let out = vm.heap.arrays[aid].remove(0);
        vm.heap.sync_array_header(aid);
        Ok(out)
    }
}

fn arr_unshift(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let arr = &mut vm.heap.arrays[aid];
    arr.splice(0..0, args.iter().copied());
    let len = arr.len() as i32;
    vm.heap.sync_array_header(aid);
    Ok(Value::from_int(len))
}

fn arr_map(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    let mut out = Vec::with_capacity(len);
    if len == 0 {
        return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut i = 0usize;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                i += 1;
                continue;
            };
            let v = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
            out.push(v);
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let this_bits = this_arg.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                call_args[0] = elem;
                call_args[1] = Value::from_int(i as i32);
                let v = call_jit_direct(vm, f, this_bits, &call_args)?;
                out.push(v);
                i += 1;
            }
        }
    }

    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn arr_filter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    let mut out = Vec::new();
    if len == 0 {
        return Ok(Value::from_obj_id(vm.heap.alloc_array(out)));
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut i = 0usize;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                i += 1;
                continue;
            };
            let keep = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
            if vm.is_truthy(keep) {
                out.push(elem);
            }
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let this_bits = this_arg.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                call_args[0] = elem;
                call_args[1] = Value::from_int(i as i32);
                let keep = call_jit_direct(vm, f, this_bits, &call_args)?;
                if vm.is_truthy(keep) {
                    out.push(elem);
                }
                i += 1;
            }
        }
    }

    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn arr_reduce(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    let (mut acc, mut i) = if args.len() >= 2 {
        (args[1], 0usize)
    } else if len > 0 {
        (vm.heap.arrays[aid][0], 1usize)
    } else {
        return Err(vm.throw_type_error("Reduce of empty array with no initial value"));
    };
    if i >= len {
        return Ok(acc);
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                i += 1;
                continue;
            };
            acc = vm.call_value(cb, Value::UNDEFINED, &[acc, elem, Value::from_int(i as i32), this])?;
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let undef_bits = Value::UNDEFINED.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, Value::UNDEFINED, this];
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                call_args[0] = acc;
                call_args[1] = elem;
                call_args[2] = Value::from_int(i as i32);
                acc = call_jit_direct(vm, f, undef_bits, &call_args)?;
                i += 1;
            }
        }
    }

    Ok(acc)
}

fn arr_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    if len == 0 {
        return Ok(Value::UNDEFINED);
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut i = 0usize;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                i += 1;
                continue;
            };
            vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let this_bits = this_arg.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                call_args[0] = elem;
                call_args[1] = Value::from_int(i as i32);
                call_jit_direct(vm, f, this_bits, &call_args)?;
                i += 1;
            }
        }
    }

    Ok(Value::UNDEFINED)
}

fn arr_reduce_right(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    let (mut acc, mut rem) = if args.len() >= 2 {
        (args[1], len)
    } else if len > 0 {
        (vm.heap.arrays[aid][len - 1], len - 1)
    } else {
        return Err(vm.throw_type_error("Reduce of empty array with no initial value"));
    };
    while rem > 0 {
        rem -= 1;
        let Some(&elem) = vm.heap.arrays[aid].get(rem) else {
            continue;
        };
        acc = vm.call_value(cb, Value::UNDEFINED, &[acc, elem, Value::from_int(rem as i32), this])?;
    }
    Ok(acc)
}

fn arr_find(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    if len == 0 {
        return Ok(Value::UNDEFINED);
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut i = 0usize;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let elem = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
            let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
            if vm.is_truthy(ok) {
                return Ok(elem);
            }
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let this_bits = this_arg.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
            while i < len {
                let elem = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                call_args[0] = elem;
                call_args[1] = Value::from_int(i as i32);
                let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                if vm.is_truthy(ok) {
                    return Ok(elem);
                }
                i += 1;
            }
        }
    }

    Ok(Value::UNDEFINED)
}

fn arr_find_index(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    if len == 0 {
        return Ok(Value::from_int(-1));
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut i = 0usize;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let elem = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
            let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
            if vm.is_truthy(ok) {
                return Ok(Value::from_int(i as i32));
            }
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let this_bits = this_arg.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
            while i < len {
                let elem = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                call_args[0] = elem;
                call_args[1] = Value::from_int(i as i32);
                let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                if vm.is_truthy(ok) {
                    return Ok(Value::from_int(i as i32));
                }
                i += 1;
            }
        }
    }

    Ok(Value::from_int(-1))
}

fn arr_find_last(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    if len == 0 {
        return Ok(Value::UNDEFINED);
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut rem = len;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while rem > 0 {
            let i = rem - 1;
            let elem = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
            let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
            if vm.is_truthy(ok) {
                return Ok(elem);
            }
            rem -= 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if rem > 0 {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let this_bits = this_arg.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
            while rem > 0 {
                let i = rem - 1;
                let elem = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                call_args[0] = elem;
                call_args[1] = Value::from_int(i as i32);
                let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                if vm.is_truthy(ok) {
                    return Ok(elem);
                }
                rem -= 1;
            }
        }
    }

    Ok(Value::UNDEFINED)
}

fn arr_find_last_index(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    if len == 0 {
        return Ok(Value::from_int(-1));
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut rem = len;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while rem > 0 {
            let i = rem - 1;
            let elem = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
            let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
            if vm.is_truthy(ok) {
                return Ok(Value::from_int(i as i32));
            }
            rem -= 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if rem > 0 {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let this_bits = this_arg.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
            while rem > 0 {
                let i = rem - 1;
                let elem = vm.heap.arrays[aid].get(i).copied().unwrap_or(Value::UNDEFINED);
                call_args[0] = elem;
                call_args[1] = Value::from_int(i as i32);
                let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                if vm.is_truthy(ok) {
                    return Ok(Value::from_int(i as i32));
                }
                rem -= 1;
            }
        }
    }

    Ok(Value::from_int(-1))
}

fn arr_some(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    if len == 0 {
        return Ok(Value::FALSE);
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut i = 0usize;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                i += 1;
                continue;
            };
            let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
            if vm.is_truthy(ok) {
                return Ok(Value::TRUE);
            }
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let this_bits = this_arg.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                call_args[0] = elem;
                call_args[1] = Value::from_int(i as i32);
                let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                if vm.is_truthy(ok) {
                    return Ok(Value::TRUE);
                }
                i += 1;
            }
        }
    }

    Ok(Value::FALSE)
}

fn arr_every(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    if len == 0 {
        return Ok(Value::TRUE);
    }

    let jit_chunk = resolve_jit_chunk(vm, cb);
    let mut jit_fn = jit_chunk.and_then(|c| vm.jit_entries.get(c).copied().flatten());
    let mut i = 0usize;

    if jit_fn.is_none() {
        let mut checks_left = jit_chunk.map_or(0, |_| vm.jit_threshold.saturating_add(1));
        while i < len {
            let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                i += 1;
                continue;
            };
            let ok = vm.call_value(cb, this_arg, &[elem, Value::from_int(i as i32), this])?;
            if !vm.is_truthy(ok) {
                return Ok(Value::FALSE);
            }
            i += 1;
            if checks_left > 0 {
                checks_left -= 1;
                if let Some(c) = jit_chunk {
                    if let Some(f) = vm.jit_entries.get(c).copied().flatten() {
                        jit_fn = Some(f);
                        break;
                    }
                }
            }
        }
    }

    if let Some(f) = jit_fn {
        if i < len {
            vm.pending_exception_bits = 0;
            vm.sync_jit_ptrs();
            let this_bits = this_arg.bits();
            let mut call_args = [Value::UNDEFINED, Value::UNDEFINED, this];
            while i < len {
                let Some(&elem) = vm.heap.arrays[aid].get(i) else {
                    i += 1;
                    continue;
                };
                call_args[0] = elem;
                call_args[1] = Value::from_int(i as i32);
                let ok = call_jit_direct(vm, f, this_bits, &call_args)?;
                if !vm.is_truthy(ok) {
                    return Ok(Value::FALSE);
                }
                i += 1;
            }
        }
    }

    Ok(Value::TRUE)
}

fn arr_includes(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let needle = args.first().copied().unwrap_or(Value::UNDEFINED);
    let arr = &vm.heap.arrays[aid];
    let len = arr.len() as i32;
    let from = args.get(1).map(|&v| vm.to_i32(v)).unwrap_or(0);
    let start = if from < 0 { (len + from).max(0) } else { from.min(len) } as usize;
    for &e in &arr[start..] {
        if vm.strict_eq(e, needle) || (e.as_f64().is_some_and(f64::is_nan) && needle.as_f64().is_some_and(f64::is_nan)) {
            return Ok(Value::TRUE);
        }
    }
    Ok(Value::FALSE)
}

fn arr_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let needle = args.first().copied().unwrap_or(Value::UNDEFINED);
    let arr = &vm.heap.arrays[aid];
    let len = arr.len() as i32;
    let from = args.get(1).map(|&v| vm.to_i32(v)).unwrap_or(0);
    let start = if from < 0 { (len + from).max(0) } else { from.min(len) } as usize;
    for (i, &e) in arr.iter().enumerate().skip(start) {
        if vm.strict_eq(e, needle) {
            return Ok(Value::from_int(i as i32));
        }
    }
    Ok(Value::from_int(-1))
}

fn arr_last_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let needle = args.first().copied().unwrap_or(Value::UNDEFINED);
    let arr = &vm.heap.arrays[aid];
    if arr.is_empty() {
        return Ok(Value::from_int(-1));
    }
    let len = arr.len() as i32;
    let from = args.get(1).map(|&v| vm.to_i32(v)).unwrap_or(len - 1);
    let idx = if from < 0 { len + from } else { from.min(len - 1) };
    if idx < 0 {
        return Ok(Value::from_int(-1));
    }
    for i in (0..=idx as usize).rev() {
        if vm.strict_eq(arr[i], needle) {
            return Ok(Value::from_int(i as i32));
        }
    }
    Ok(Value::from_int(-1))
}

fn clamp_index(idx: i32, len: usize) -> usize {
    let l = len as i32;
    if idx < 0 {
        (l + idx).max(0) as usize
    } else {
        idx.min(l) as usize
    }
}

fn arr_slice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let len = vm.heap.arrays[aid].len();
    let start = args.first().filter(|v| !v.is_undefined()).map(|&v| clamp_index(vm.to_i32(v), len)).unwrap_or(0);
    let end = args.get(1).filter(|v| !v.is_undefined()).map(|&v| clamp_index(vm.to_i32(v), len)).unwrap_or(len);
    let slice = if start < end {
        vm.heap.arrays[aid][start..end].to_vec()
    } else {
        Vec::new()
    };
    Ok(Value::from_obj_id(vm.heap.alloc_array(slice)))
}

fn arr_splice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let len = vm.heap.arrays[aid].len();
    let start = args.first().map(|&v| clamp_index(vm.to_i32(v), len)).unwrap_or(0);
    let delete_count = if let Some(&dc) = args.get(1) {
        vm.to_i32(dc).max(0).min((len - start) as i32) as usize
    } else {
        len - start
    };
    let insert = if args.len() > 2 { &args[2..] } else { &[] };
    let removed: Vec<Value> = vm.heap.arrays[aid]
        .splice(start..start + delete_count, insert.iter().copied())
        .collect();
    vm.heap.sync_array_header(aid);
    Ok(Value::from_obj_id(vm.heap.alloc_array(removed)))
}

fn arr_concat(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let mut out = vm.heap.arrays[aid].clone();
    for &a in args {
        if let Some(oid) = a.as_obj_id() {
            let o = vm.heap.objects[oid as usize];
            if o.kind == ObjKind::Array {
                out.extend_from_slice(&vm.heap.arrays[o.extra as usize]);
                continue;
            }
        }
        out.push(a);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn arr_join(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let sep = match args.first().copied() {
        Some(v) if !v.is_undefined() => vm.val_to_rust_string(v),
        _ => ",".to_owned(),
    };
    let elems = vm.heap.arrays[aid].clone();
    let mut out = String::new();
    for (i, e) in elems.into_iter().enumerate() {
        if i > 0 {
            out.push_str(&sep);
        }
        if !e.is_nullish() {
            out.push_str(&vm.val_to_rust_string(e));
        }
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn arr_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    arr_join(vm, this, &[])
}

fn arr_reverse(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    vm.heap.arrays[aid].reverse();
    Ok(this)
}

fn sort_values(vm: &mut Vm, elems: &mut Vec<Value>, cmp: Option<Value>) -> Result<(), Value> {
    if let Some(cb) = cmp {
        // Stable merge sort with JS comparator
        merge_sort_js(vm, elems, cb)?;
    } else {
        // Default lexicographic string sort (ECMA-262)
        let mut keyed: Vec<(String, Value)> = elems
            .drain(..)
            .map(|v| (vm.val_to_rust_string(v), v))
            .collect();
        keyed.sort_by(|a, b| a.0.cmp(&b.0));
        *elems = keyed.into_iter().map(|(_, v)| v).collect();
    }
    Ok(())
}

fn arr_sort(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    let mut elems = vm.heap.arrays[aid].clone();
    sort_values(vm, &mut elems, cmp)?;
    vm.heap.arrays[aid] = elems;
    vm.heap.sync_array_header(aid);
    Ok(this)
}

fn arr_to_sorted(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let cmp = args.first().copied().filter(|v| !v.is_undefined());
    if let Some(cb) = cmp {
        if !is_callable(vm, cb) {
            return Err(vm.throw_type_error(
                "The comparison function must be either a function or undefined",
            ));
        }
    }
    let mut elems = vm.heap.arrays[aid].clone();
    sort_values(vm, &mut elems, cmp)?;
    Ok(Value::from_obj_id(vm.heap.alloc_array(elems)))
}

fn arr_to_reversed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let mut out = vm.heap.arrays[aid].clone();
    out.reverse();
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn arr_with(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let len = vm.heap.arrays[aid].len();
    let idx_num = args.first().map(|&v| vm.to_number(v)).unwrap_or(0.0);
    let rel = if idx_num.is_nan() || idx_num == 0.0 {
        0.0
    } else {
        idx_num.trunc()
    };
    let len_f = len as f64;
    let actual = if rel < 0.0 { len_f + rel } else { rel };
    if !actual.is_finite() || actual < 0.0 || actual >= len_f {
        return Err(vm.throw_range_error("Invalid index"));
    }
    let mut out = vm.heap.arrays[aid].clone();
    out[actual as usize] = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn arr_keys(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let len = vm.heap.arrays[aid].len();
    let keys: Vec<Value> = (0..len).map(|i| Value::from_int(i as i32)).collect();
    Ok(Value::from_obj_id(vm.heap.alloc_array(keys)))
}

fn arr_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let vals = vm.heap.arrays[aid].clone();
    Ok(Value::from_obj_id(vm.heap.alloc_array(vals)))
}

fn arr_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let elems = vm.heap.arrays[aid].clone();
    let mut out = Vec::with_capacity(elems.len());
    for (i, v) in elems.into_iter().enumerate() {
        let pair = vm.heap.alloc_array(vec![Value::from_int(i as i32), v]);
        out.push(Value::from_obj_id(pair));
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn merge_sort_js(vm: &mut Vm, slice: &mut [Value], cb: Value) -> Result<(), Value> {
    let n = slice.len();
    if n <= 1 {
        return Ok(());
    }
    let mid = n / 2;
    merge_sort_js(vm, &mut slice[..mid], cb)?;
    merge_sort_js(vm, &mut slice[mid..], cb)?;
    let left = slice[..mid].to_vec();
    let right = slice[mid..].to_vec();
    let (mut i, mut j, mut k) = (0, 0, 0);
    while i < left.len() && j < right.len() {
        let ord = vm.call_value(cb, Value::UNDEFINED, &[left[i], right[j]])?;
        let d = vm.to_number(ord);
        if d <= 0.0 || d.is_nan() {
            slice[k] = left[i];
            i += 1;
        } else {
            slice[k] = right[j];
            j += 1;
        }
        k += 1;
    }
    while i < left.len() {
        slice[k] = left[i];
        i += 1;
        k += 1;
    }
    while j < right.len() {
        slice[k] = right[j];
        j += 1;
        k += 1;
    }
    Ok(())
}

fn arr_flat(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let depth = args.first().map(|&v| vm.to_i32(v).max(0) as usize).unwrap_or(1);
    let elems = vm.heap.arrays[aid].clone();
    let mut out = Vec::new();
    flatten_into(vm, &elems, depth, &mut out);
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn flatten_into(vm: &Vm, elems: &[Value], depth: usize, out: &mut Vec<Value>) {
    for &e in elems {
        if depth > 0 {
            if let Some(oid) = e.as_obj_id() {
                let o = vm.heap.objects[oid as usize];
                if o.kind == ObjKind::Array {
                    let sub = vm.heap.arrays[o.extra as usize].clone();
                    flatten_into(vm, &sub, depth - 1, out);
                    continue;
                }
            }
        }
        out.push(e);
    }
}

fn arr_flat_map(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mapped = arr_map(vm, this, args)?;
    arr_flat(vm, mapped, &[Value::from_int(1)])
}

fn arr_fill(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let len = vm.heap.arrays[aid].len();
    let start = args.get(1).filter(|v| !v.is_undefined()).map(|&v| clamp_index(vm.to_i32(v), len)).unwrap_or(0);
    let end = args.get(2).filter(|v| !v.is_undefined()).map(|&v| clamp_index(vm.to_i32(v), len)).unwrap_or(len);
    for slot in &mut vm.heap.arrays[aid][start..end.max(start)] {
        *slot = val;
    }
    Ok(this)
}

fn arr_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let arr = &vm.heap.arrays[aid];
    let len = arr.len() as i32;
    let idx = args.first().map(|&v| vm.to_i32(v)).unwrap_or(0);
    let resolved = if idx < 0 { len + idx } else { idx };
    if resolved < 0 || resolved >= len {
        Ok(Value::UNDEFINED)
    } else {
        Ok(arr[resolved as usize])
    }
}

// ---------- String ----------

fn string_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.is_empty() {
        return Ok(Value::from_str_id(0));
    }
    let s = vm.val_to_rust_string(args[0]);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn string_from_char_code(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut out = String::with_capacity(args.len());
    for &a in args {
        let code = (vm.to_i32(a) as u32) & 0xFFFF;
        out.push(char::from_u32(code).unwrap_or('\u{FFFD}'));
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn string_from_code_point(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.is_empty() {
        return Ok(Value::from_str_id(0));
    }
    let mut out = String::with_capacity(args.len());
    for &a in args {
        let n = vm.to_number(a);
        if !n.is_finite() || n.fract() != 0.0 || n < 0.0 || n > 0x10_FFFF as f64 {
            return Err(vm.throw_range_error(format!("Invalid code point {n}")));
        }
        let cp = n as u32;
        out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_str() {
        return Ok(this);
    }
    let s = vm.val_to_rust_string(this);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn str_repeat(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let count = args.first().map(|&v| vm.to_i32(v)).unwrap_or(0);
    if count < 0 {
        return Err(vm.throw_range_error("Invalid count value"));
    }
    if count == 0 {
        return Ok(Value::from_str_id(0));
    }
    if count == 1 && this.is_str() {
        return Ok(this);
    }
    let s = val_as_cow_str(vm, this);
    let out = s.repeat(count as usize);
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_pad_start(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().map(|&v| vm.to_i32(v).max(0) as usize).unwrap_or(0);
    let s = val_as_cow_str(vm, this);
    let pad = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => val_as_cow_str(vm, v),
        _ => Cow::Borrowed(" "),
    };
    if s.is_ascii() && pad.is_ascii() {
        let cur_len = s.len();
        if target <= cur_len || pad.is_empty() {
            return if this.is_str() {
                Ok(this)
            } else {
                let owned = s.into_owned();
                drop(pad);
                Ok(Value::from_str_id(vm.heap.alloc_string(owned)))
            };
        }
        let need = target - cur_len;
        let pad_bytes = pad.as_bytes();
        let pad_len = pad_bytes.len();
        if target <= 32 {
            let mut buf = [0u8; 32];
            if pad_len == 1 {
                buf[..need].fill(pad_bytes[0]);
            } else {
                let mut pos = 0;
                while pos + pad_len <= need {
                    buf[pos..pos + pad_len].copy_from_slice(pad_bytes);
                    pos += pad_len;
                }
                if pos < need {
                    buf[pos..need].copy_from_slice(&pad_bytes[..need - pos]);
                }
            }
            buf[need..target].copy_from_slice(s.as_bytes());
            drop(pad);
            drop(s);
            // SAFETY: both `pad` and `s` are ASCII.
            let res = unsafe { std::str::from_utf8_unchecked(&buf[..target]) };
            return Ok(Value::from_str_id(vm.heap.alloc_str(res)));
        }
        let mut out = String::with_capacity(target);
        if pad_len == 1 {
            // SAFETY: `pad_bytes[0]` is ASCII (valid 1-byte UTF-8).
            unsafe { out.as_mut_vec().resize(need, pad_bytes[0]) };
        } else {
            let full = need / pad_len;
            let rem = need % pad_len;
            for _ in 0..full {
                out.push_str(&pad);
            }
            if rem > 0 {
                out.push_str(&pad[..rem]);
            }
        }
        out.push_str(&s);
        drop(pad);
        drop(s);
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let cur_len = s.chars().count();
    if target <= cur_len || pad.is_empty() {
        return if this.is_str() {
            Ok(this)
        } else {
            let owned = s.into_owned();
            drop(pad);
            Ok(Value::from_str_id(vm.heap.alloc_string(owned)))
        };
    }
    let need = target - cur_len;
    let mut out = String::with_capacity(s.len() + need);
    let pad_chars: Vec<char> = pad.chars().collect();
    for i in 0..need {
        out.push(pad_chars[i % pad_chars.len()]);
    }
    out.push_str(&s);
    drop(pad);
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_pad_end(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().map(|&v| vm.to_i32(v).max(0) as usize).unwrap_or(0);
    let s = val_as_cow_str(vm, this);
    let pad = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => val_as_cow_str(vm, v),
        _ => Cow::Borrowed(" "),
    };
    if s.is_ascii() && pad.is_ascii() {
        let cur_len = s.len();
        if target <= cur_len || pad.is_empty() {
            return if this.is_str() {
                Ok(this)
            } else {
                let owned = s.into_owned();
                drop(pad);
                Ok(Value::from_str_id(vm.heap.alloc_string(owned)))
            };
        }
        let need = target - cur_len;
        let pad_bytes = pad.as_bytes();
        let pad_len = pad_bytes.len();
        if target <= 32 {
            let mut buf = [0u8; 32];
            buf[..cur_len].copy_from_slice(s.as_bytes());
            if pad_len == 1 {
                buf[cur_len..target].fill(pad_bytes[0]);
            } else {
                let mut pos = cur_len;
                while pos + pad_len <= target {
                    buf[pos..pos + pad_len].copy_from_slice(pad_bytes);
                    pos += pad_len;
                }
                if pos < target {
                    buf[pos..target].copy_from_slice(&pad_bytes[..target - pos]);
                }
            }
            drop(pad);
            drop(s);
            // SAFETY: both `pad` and `s` are ASCII.
            let res = unsafe { std::str::from_utf8_unchecked(&buf[..target]) };
            return Ok(Value::from_str_id(vm.heap.alloc_str(res)));
        }
        let mut out = String::with_capacity(target);
        out.push_str(&s);
        if pad_len == 1 {
            // SAFETY: `pad_bytes[0]` is ASCII (valid 1-byte UTF-8).
            unsafe { out.as_mut_vec().resize(target, pad_bytes[0]) };
        } else {
            let full = need / pad_len;
            let rem = need % pad_len;
            for _ in 0..full {
                out.push_str(&pad);
            }
            if rem > 0 {
                out.push_str(&pad[..rem]);
            }
        }
        drop(pad);
        drop(s);
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let cur_len = s.chars().count();
    if target <= cur_len || pad.is_empty() {
        return if this.is_str() {
            Ok(this)
        } else {
            let owned = s.into_owned();
            drop(pad);
            Ok(Value::from_str_id(vm.heap.alloc_string(owned)))
        };
    }
    let need = target - cur_len;
    let mut out = String::with_capacity(s.len() + need);
    out.push_str(&s);
    let pad_chars: Vec<char> = pad.chars().collect();
    for i in 0..need {
        out.push(pad_chars[i % pad_chars.len()]);
    }
    drop(pad);
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_slice(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    if s.is_ascii() {
        let len = s.len();
        let start = args
            .first()
            .filter(|v| !v.is_undefined())
            .map(|&v| clamp_index(vm.to_i32(v), len))
            .unwrap_or(0);
        let end = args
            .get(1)
            .filter(|v| !v.is_undefined())
            .map(|&v| clamp_index(vm.to_i32(v), len))
            .unwrap_or(len);
        if start >= end {
            return Ok(Value::from_str_id(0));
        }
        if start == 0 && end == len && this.is_str() {
            return Ok(this);
        }
        let sub = SmallSub::from_str(&s[start..end]);
        drop(s);
        return Ok(sub.alloc(vm));
    }
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    let start = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|&v| clamp_index(vm.to_i32(v), len))
        .unwrap_or(0);
    let end = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|&v| clamp_index(vm.to_i32(v), len))
        .unwrap_or(len);
    drop(s);
    if start >= end {
        return Ok(Value::from_str_id(0));
    }
    let out: String = chars[start..end].iter().collect();
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_substring(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    if s.is_ascii() {
        let len = s.len();
        let mut a = args
            .first()
            .filter(|v| !v.is_undefined())
            .map(|&v| vm.to_i32(v).max(0) as usize)
            .unwrap_or(0)
            .min(len);
        let mut b = args
            .get(1)
            .filter(|v| !v.is_undefined())
            .map(|&v| vm.to_i32(v).max(0) as usize)
            .unwrap_or(len)
            .min(len);
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        if a == b {
            return Ok(Value::from_str_id(0));
        }
        if a == 0 && b == len && this.is_str() {
            return Ok(this);
        }
        let sub = SmallSub::from_str(&s[a..b]);
        drop(s);
        return Ok(sub.alloc(vm));
    }
    let chars: Vec<char> = s.chars().collect();
    let len = chars.len();
    let mut a = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|&v| vm.to_i32(v).max(0) as usize)
        .unwrap_or(0)
        .min(len);
    let mut b = args
        .get(1)
        .filter(|v| !v.is_undefined())
        .map(|&v| vm.to_i32(v).max(0) as usize)
        .unwrap_or(len)
        .min(len);
    if a > b {
        std::mem::swap(&mut a, &mut b);
    }
    drop(s);
    if a == b {
        return Ok(Value::from_str_id(0));
    }
    let out: String = chars[a..b].iter().collect();
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_split(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = vm.val_to_rust_string(this);
    let sep_arg = args.first().copied();
    let limit = args.get(1).filter(|v| !v.is_undefined()).map(|&v| vm.to_i32(v).max(0) as usize);
    let Some(sep_v) = sep_arg.filter(|v| !v.is_undefined()) else {
        let id = vm.heap.alloc_string(s);
        return Ok(Value::from_obj_id(vm.heap.alloc_array(vec![Value::from_str_id(id)])));
    };
    let sep = vm.val_to_rust_string(sep_v);
    let mut parts: Vec<Value> = if sep.is_empty() {
        let mut buf = [0u8; 4];
        s.chars()
            .map(|c| Value::from_str_id(vm.heap.alloc_str(c.encode_utf8(&mut buf))))
            .collect()
    } else {
        s.split(&sep)
            .map(|p| Value::from_str_id(vm.heap.alloc_str(p)))
            .collect()
    };
    if let Some(lim) = limit {
        parts.truncate(lim);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(parts)))
}

fn str_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let from = args.get(1).map(|&v| vm.to_i32(v).max(0) as usize).unwrap_or(0);
    let s = val_as_cow_str(vm, this);
    let needle = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    if s.is_ascii() {
        if !needle.is_ascii() {
            return Ok(Value::from_int(-1));
        }
        let byte_start = from.min(s.len());
        return match s[byte_start..].find(needle.as_ref()) {
            Some(rel) => Ok(Value::from_int((byte_start + rel) as i32)),
            None => Ok(Value::from_int(-1)),
        };
    }
    let byte_start = s.char_indices().nth(from).map(|(b, _)| b).unwrap_or(s.len());
    if let Some(rel) = s[byte_start..].find(needle.as_ref()) {
        let char_idx = s[..byte_start + rel].chars().count();
        Ok(Value::from_int(char_idx as i32))
    } else {
        Ok(Value::from_int(-1))
    }
}

fn str_last_index_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    let needle = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let pos_arg = args.get(1).copied().filter(|v| !v.is_undefined());
    if s.is_ascii() {
        if !needle.is_ascii() {
            return Ok(Value::from_int(-1));
        }
        let len = s.len();
        let pos = match pos_arg {
            Some(v) => {
                let n = vm.to_number(v);
                if n.is_nan() || n >= len as f64 {
                    len
                } else if n <= 0.0 {
                    0
                } else {
                    n.trunc() as usize
                }
            }
            None => len,
        };
        if needle.is_empty() {
            return Ok(Value::from_int(pos as i32));
        }
        let end_bound = pos.saturating_add(needle.len()).min(len);
        return match s[..end_bound].rfind(needle.as_ref()) {
            Some(p) => Ok(Value::from_int(p as i32)),
            None => Ok(Value::from_int(-1)),
        };
    }
    if let Some(pos) = s.rfind(needle.as_ref()) {
        Ok(Value::from_int(s[..pos].chars().count() as i32))
    } else {
        Ok(Value::from_int(-1))
    }
}

fn str_includes(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    let needle = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_bool(s.contains(needle.as_ref())))
}

fn str_starts_with(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    let prefix = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let pos_arg = args.get(1).copied().filter(|v| !v.is_undefined());
    if s.is_ascii() {
        let pos = pos_arg.map(|v| vm.to_i32(v).max(0) as usize).unwrap_or(0).min(s.len());
        return Ok(Value::from_bool(s[pos..].starts_with(prefix.as_ref())));
    }
    let pos = pos_arg.map(|v| vm.to_i32(v).max(0) as usize).unwrap_or(0);
    let byte_start = s.char_indices().nth(pos).map(|(b, _)| b).unwrap_or(s.len());
    Ok(Value::from_bool(s[byte_start..].starts_with(prefix.as_ref())))
}

fn str_ends_with(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    let suffix = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let end_arg = args.get(1).copied().filter(|v| !v.is_undefined());
    if s.is_ascii() {
        let end = end_arg.map(|v| vm.to_i32(v).max(0) as usize).unwrap_or(s.len()).min(s.len());
        return Ok(Value::from_bool(s[..end].ends_with(suffix.as_ref())));
    }
    let len = s.chars().count();
    let end = end_arg.map(|v| vm.to_i32(v).max(0) as usize).unwrap_or(len).min(len);
    let byte_end = s.char_indices().nth(end).map(|(b, _)| b).unwrap_or(s.len());
    Ok(Value::from_bool(s[..byte_end].ends_with(suffix.as_ref())))
}

fn str_trim(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    let trimmed = s.trim();
    if trimmed.len() == s.len() && this.is_str() {
        return Ok(this);
    }
    let sub = SmallSub::from_str(trimmed);
    drop(s);
    Ok(sub.alloc(vm))
}

fn str_trim_start(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    let trimmed = s.trim_start();
    if trimmed.len() == s.len() && this.is_str() {
        return Ok(this);
    }
    let sub = SmallSub::from_str(trimmed);
    drop(s);
    Ok(sub.alloc(vm))
}

fn str_trim_end(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    let trimmed = s.trim_end();
    if trimmed.len() == s.len() && this.is_str() {
        return Ok(this);
    }
    let sub = SmallSub::from_str(trimmed);
    drop(s);
    Ok(sub.alloc(vm))
}

fn str_to_lower(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this).to_lowercase();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn str_to_upper(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this).to_uppercase();
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn str_char_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let idx = args.first().map(|&v| vm.to_i32(v)).unwrap_or(0);
    if idx < 0 {
        return Ok(Value::from_str_id(0));
    }
    let s = val_as_cow_str(vm, this);
    if s.is_ascii() {
        let Some(&b) = s.as_bytes().get(idx as usize) else {
            return Ok(Value::from_str_id(0));
        };
        drop(s);
        let buf = [b];
        // SAFETY: `b` is ASCII.
        let cs = unsafe { std::str::from_utf8_unchecked(&buf) };
        return Ok(Value::from_str_id(vm.heap.alloc_str(cs)));
    }
    let ch_opt = s.chars().nth(idx as usize);
    drop(s);
    if let Some(ch) = ch_opt {
        let mut buf = [0u8; 4];
        Ok(Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf))))
    } else {
        Ok(Value::from_str_id(0))
    }
}

fn str_char_code_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let idx = args.first().map(|&v| vm.to_i32(v)).unwrap_or(0);
    if idx < 0 {
        return Ok(Value::NAN);
    }
    let s = val_as_cow_str(vm, this);
    if s.is_ascii() {
        return match s.as_bytes().get(idx as usize) {
            Some(&b) => Ok(Value::from_int(b as i32)),
            None => Ok(Value::NAN),
        };
    }
    if let Some(unit) = s.encode_utf16().nth(idx as usize) {
        Ok(Value::from_int(unit as i32))
    } else {
        Ok(Value::NAN)
    }
}

fn str_code_point_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let idx = args.first().map(|&v| vm.to_i32(v)).unwrap_or(0);
    if idx < 0 {
        return Ok(Value::UNDEFINED);
    }
    let target = idx as usize;
    let s = val_as_cow_str(vm, this);
    if s.is_ascii() {
        return match s.as_bytes().get(target) {
            Some(&b) => Ok(Value::from_int(b as i32)),
            None => Ok(Value::UNDEFINED),
        };
    }
    let mut utf16_pos = 0usize;
    for ch in s.chars() {
        let len_u16 = ch.len_utf16();
        if utf16_pos == target {
            return Ok(Value::from_int(ch as u32 as i32));
        }
        if len_u16 == 2 && utf16_pos + 1 == target {
            let mut buf = [0u16; 2];
            ch.encode_utf16(&mut buf);
            return Ok(Value::from_int(buf[1] as i32));
        }
        utf16_pos += len_u16;
    }
    Ok(Value::UNDEFINED)
}

fn str_replace(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    let search = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let repl = val_as_cow_str(vm, args.get(1).copied().unwrap_or(Value::UNDEFINED));
    let out = s.replacen(search.as_ref(), repl.as_ref(), 1);
    drop(repl);
    drop(search);
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_replace_all(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    let search = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let repl = val_as_cow_str(vm, args.get(1).copied().unwrap_or(Value::UNDEFINED));
    let out = s.replace(search.as_ref(), repl.as_ref());
    drop(repl);
    drop(search);
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_concat(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut out = vm.val_to_rust_string(this);
    for &a in args {
        out.push_str(val_as_cow_str(vm, a).as_ref());
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_at(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let idx = args.first().map(|&v| vm.to_i32(v)).unwrap_or(0);
    let s = val_as_cow_str(vm, this);
    if s.is_ascii() {
        let len = s.len() as i32;
        let r = if idx < 0 { len + idx } else { idx };
        if r < 0 || r >= len {
            return Ok(Value::UNDEFINED);
        }
        let b = s.as_bytes()[r as usize];
        drop(s);
        let buf = [b];
        // SAFETY: `b` is ASCII.
        let cs = unsafe { std::str::from_utf8_unchecked(&buf) };
        return Ok(Value::from_str_id(vm.heap.alloc_str(cs)));
    }
    let len = s.chars().count() as i32;
    let r = if idx < 0 { len + idx } else { idx };
    if r < 0 || r >= len {
        return Ok(Value::UNDEFINED);
    }
    let ch = s.chars().nth(r as usize).unwrap();
    drop(s);
    let mut buf = [0u8; 4];
    Ok(Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf))))
}

// ---------- Number & Global Numeric Helpers ----------

fn number_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let n = args.first().map(|&v| vm.to_number(v)).unwrap_or(0.0);
    Ok(Value::from_number(n))
}

fn boolean_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_bool(args.first().is_some_and(|&v| vm.is_truthy(v))))
}

/// Stack-buffer `i32` radix formatter (max 33 bytes for `i32::MIN` in base 2). Zero heap allocations!
#[inline]
fn format_i32_radix(n: i32, radix: u32, buf: &mut [u8; 36]) -> &str {
    const DIGITS: &[u8; 36] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    if n == 0 {
        buf[35] = b'0';
        // SAFETY: b'0' is valid ASCII.
        return unsafe { std::str::from_utf8_unchecked(&buf[35..36]) };
    }
    let neg = n < 0;
    let mut mag: u32 = n.unsigned_abs();
    let mut pos = buf.len();
    while mag > 0 {
        pos -= 1;
        buf[pos] = DIGITS[(mag % radix) as usize];
        mag /= radix;
    }
    if neg {
        pos -= 1;
        buf[pos] = b'-';
    }
    // SAFETY: all written bytes are ASCII digits or '-'.
    unsafe { std::str::from_utf8_unchecked(&buf[pos..]) }
}

fn num_to_string(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let radix = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|&v| vm.to_i32(v))
        .unwrap_or(10);
    if !(2..=36).contains(&radix) {
        return Err(vm.throw_range_error("toString() radix must be between 2 and 36"));
    }
    if let Some(i) = this.as_int() {
        let mut buf = [0u8; 36];
        let s = format_i32_radix(i, radix as u32, &mut buf);
        return Ok(Value::from_str_id(vm.heap.alloc_str(s)));
    }
    let n = vm.to_number(this);
    if radix == 10 || !n.is_finite() {
        let s = crate::value::format_js_number(n);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }
    if n == 0.0 {
        return Ok(Value::from_str_id(vm.heap.alloc_str("0")));
    }
    if n.fract() == 0.0 && n >= (i32::MIN as f64) && n <= (i32::MAX as f64) {
        let mut buf = [0u8; 36];
        let s = format_i32_radix(n as i32, radix as u32, &mut buf);
        return Ok(Value::from_str_id(vm.heap.alloc_str(s)));
    }
    let s = format_radix_number(n, radix as u32);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn format_radix_number(n: f64, radix: u32) -> String {
    const DIGITS: &[u8] = b"0123456789abcdefghijklmnopqrstuvwxyz";
    if n == 0.0 {
        return "0".to_owned();
    }
    let neg = n < 0.0;
    let abs = n.abs();
    let mut int_part = abs.trunc() as u64;
    let mut buf = Vec::new();
    if int_part == 0 {
        buf.push(b'0');
    } else {
        while int_part > 0 {
            buf.push(DIGITS[(int_part % radix as u64) as usize]);
            int_part /= radix as u64;
        }
        buf.reverse();
    }
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    out.push_str(std::str::from_utf8(&buf).unwrap());
    let mut frac = abs.fract();
    if frac > 0.0 {
        out.push('.');
        for _ in 0..16 {
            frac *= radix as f64;
            let d = frac.trunc() as usize;
            out.push(DIGITS[d.min(35)] as char);
            frac -= d as f64;
            if frac <= 1e-12 {
                break;
            }
        }
    }
    out
}

fn num_to_fixed(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let n = vm.to_number(this);
    let digits = args.first().map(|&v| vm.to_i32(v)).unwrap_or(0);
    if !(0..=100).contains(&digits) {
        return Err(vm.throw_range_error("toFixed() digits argument must be between 0 and 100"));
    }
    let s = if !n.is_finite() {
        crate::value::format_js_number(n)
    } else {
        format!("{:.*}", digits as usize, n)
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn number_is_integer(_vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let ok = v.as_number().is_some_and(|n| n.is_finite() && n.fract() == 0.0);
    Ok(Value::from_bool(ok))
}

fn number_is_safe_integer(_vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let ok = v
        .as_number()
        .is_some_and(|n| n.is_finite() && n.fract() == 0.0 && n.abs() <= 9007199254740991.0);
    Ok(Value::from_bool(ok))
}

fn number_is_finite(_vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(v.as_number().is_some_and(f64::is_finite)))
}

fn number_is_nan(_vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(v.as_number().is_some_and(f64::is_nan)))
}

fn global_is_nan(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let n = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_bool(n.is_nan()))
}

fn global_is_finite(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let n = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_bool(n.is_finite()))
}

fn global_parse_int(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    let mut s = s.trim_start();
    let neg = if let Some(rest) = s.strip_prefix('-') {
        s = rest;
        true
    } else if let Some(rest) = s.strip_prefix('+') {
        s = rest;
        false
    } else {
        false
    };
    let mut radix = args.get(1).map(|&v| vm.to_i32(v)).unwrap_or(0);
    if radix == 0 {
        if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            s = rest;
            radix = 16;
        } else {
            radix = 10;
        }
    } else if radix == 16 {
        if let Some(rest) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            s = rest;
        }
    }
    if !(2..=36).contains(&radix) {
        return Ok(Value::NAN);
    }
    let r = radix as u32;
    let mut acc = 0.0f64;
    let mut count = 0usize;
    for ch in s.chars() {
        let Some(d) = ch.to_digit(r) else { break };
        acc = acc * (r as f64) + (d as f64);
        count += 1;
    }
    if count == 0 {
        return Ok(Value::NAN);
    }
    Ok(Value::from_number(if neg { -acc } else { acc }))
}

fn global_parse_float(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    let s = s.trim_start();
    if s.starts_with("Infinity") || s.starts_with("+Infinity") {
        return Ok(Value::from_f64(f64::INFINITY));
    }
    if s.starts_with("-Infinity") {
        return Ok(Value::from_f64(f64::NEG_INFINITY));
    }
    // Find longest valid numeric prefix
    let mut end = 0;
    let bytes = s.as_bytes();
    if matches!(bytes.first(), Some(b'+' | b'-')) {
        end += 1;
    }
    let mut seen_dot = false;
    let mut seen_exp = false;
    while end < bytes.len() {
        match bytes[end] {
            b'0'..=b'9' => end += 1,
            b'.' if !seen_dot && !seen_exp => {
                seen_dot = true;
                end += 1;
            }
            b'e' | b'E' if !seen_exp => {
                seen_exp = true;
                end += 1;
                if matches!(bytes.get(end), Some(b'+' | b'-')) {
                    end += 1;
                }
            }
            _ => break,
        }
    }
    while end > 0 && !bytes[end - 1].is_ascii_digit() && bytes[end - 1] != b'.' {
        end -= 1;
    }
    let val = s[..end].parse::<f64>().unwrap_or(f64::NAN);
    Ok(Value::from_f64(val))
}

// ---------- Math ----------

fn math_floor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_number(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).floor()))
}
fn math_ceil(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_number(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).ceil()))
}
fn math_round(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let x = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    // JS Math.round rounds half toward +Infinity: floor(x + 0.5)
    let r = if !x.is_finite() || x == 0.0 { x } else { (x + 0.5).floor() };
    Ok(Value::from_number(r))
}
fn math_abs(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_number(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).abs()))
}
fn math_min(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut best = f64::INFINITY;
    for &a in args {
        let n = vm.to_number(a);
        if n.is_nan() {
            return Ok(Value::NAN);
        }
        if n < best || (n == 0.0 && best == 0.0 && n.is_sign_negative()) {
            best = n;
        }
    }
    Ok(Value::from_number(best))
}
fn math_max(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mut best = f64::NEG_INFINITY;
    for &a in args {
        let n = vm.to_number(a);
        if n.is_nan() {
            return Ok(Value::NAN);
        }
        if n > best || (n == 0.0 && best == 0.0 && n.is_sign_positive()) {
            best = n;
        }
    }
    Ok(Value::from_number(best))
}
fn math_sqrt(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).sqrt()))
}
fn math_pow(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    let b = vm.to_number(args.get(1).copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_number(a.powf(b)))
}
fn math_random(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.next_random()))
}
fn math_log(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).ln()))
}
fn math_log2(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).log2()))
}
fn math_log10(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).log10()))
}
fn math_trunc(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_number(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).trunc()))
}
fn math_sign(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let x = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    let r = if x.is_nan() || x == 0.0 { x } else if x > 0.0 { 1.0 } else { -1.0 };
    Ok(Value::from_number(r))
}
fn math_imul(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = vm.to_i32(args.first().copied().unwrap_or(Value::UNDEFINED));
    let b = vm.to_i32(args.get(1).copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_int(a.wrapping_mul(b)))
}
fn math_clz32(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let a = vm.to_i32(args.first().copied().unwrap_or(Value::UNDEFINED)) as u32;
    Ok(Value::from_int(a.leading_zeros() as i32))
}
fn math_sin(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).sin()))
}
fn math_cos(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).cos()))
}
fn math_exp(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).exp()))
}
fn math_cbrt(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).cbrt()))
}
fn math_hypot(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    if args.is_empty() {
        return Ok(Value::from_int(0));
    }
    if args.len() == 2 {
        let a = vm.to_number(args[0]);
        let b = vm.to_number(args[1]);
        if a.is_infinite() || b.is_infinite() {
            return Ok(Value::from_f64(f64::INFINITY));
        }
        if a.is_nan() || b.is_nan() {
            return Ok(Value::NAN);
        }
        return Ok(Value::from_number(a.hypot(b)));
    }
    let mut vals = Vec::with_capacity(args.len());
    let mut has_inf = false;
    let mut has_nan = false;
    let mut max_abs = 0.0f64;
    for &a in args {
        let n = vm.to_number(a);
        if n.is_infinite() {
            has_inf = true;
        } else if n.is_nan() {
            has_nan = true;
        } else {
            let abs = n.abs();
            if abs > max_abs {
                max_abs = abs;
            }
            vals.push(abs);
        }
    }
    if has_inf {
        return Ok(Value::from_f64(f64::INFINITY));
    }
    if has_nan {
        return Ok(Value::NAN);
    }
    if max_abs == 0.0 {
        return Ok(Value::from_int(0));
    }
    let mut sum = 0.0f64;
    for v in vals {
        let r = v / max_abs;
        sum += r * r;
    }
    Ok(Value::from_number(max_abs * sum.sqrt()))
}
fn math_tan(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).tan()))
}
fn math_asin(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).asin()))
}
fn math_acos(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).acos()))
}
fn math_atan(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).atan()))
}
fn math_atan2(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let y = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    let x = vm.to_number(args.get(1).copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_f64(y.atan2(x)))
}
fn math_fround(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let x = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_f64((x as f32) as f64))
}
fn math_sinh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).sinh()))
}
fn math_cosh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).cosh()))
}
fn math_tanh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).tanh()))
}

// ---------- JSON ----------

fn json_parse_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    json_parse(&s, &mut vm.heap, &mut vm.interner).map_err(|e| vm.throw_syntax_error(e))
}

fn json_stringify_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let space_arg = args.get(2).copied().filter(|v| !v.is_nullish());
    let indent: Option<String> = space_arg.and_then(|sv| {
        if sv.is_number() {
            let n = vm.to_i32(sv).clamp(0, 10) as usize;
            if n == 0 { None } else { Some(" ".repeat(n)) }
        } else if sv.is_str() {
            let s = vm.val_to_rust_string(sv);
            let cut: String = s.chars().take(10).collect();
            if cut.is_empty() { None } else { Some(cut) }
        } else {
            None
        }
    });

    // Fast path: no space argument and no custom `.toJSON()` method in the value graph!
    if indent.is_none() && !has_custom_to_json(vm, val, 0) {
        return match json_stringify(val, &vm.heap, &vm.interner) {
            Ok(Some(s)) => Ok(Value::from_str_id(vm.heap.alloc_string(s))),
            Ok(None) => Ok(Value::UNDEFINED),
            Err(e) => Err(vm.throw_type_error(e)),
        };
    }

    // General ECMA-262 path with `.toJSON()` resolution and optional pretty-printing indent
    let mut out = String::with_capacity(128);
    match stringify_with_hooks(vm, val, indent.as_deref(), 0, &mut out)? {
        true => Ok(Value::from_str_id(vm.heap.alloc_string(out))),
        false => Ok(Value::UNDEFINED),
    }
}

fn has_custom_to_json(vm: &Vm, val: Value, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    let Some(oid) = val.as_obj_id() else {
        return false;
    };
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Date => false, // already handled by fast json_stringify
        ObjKind::Array => {
            let arr = &vm.heap.arrays[obj.extra as usize];
            for &e in arr {
                if has_custom_to_json(vm, e, depth + 1) {
                    return true;
                }
            }
            false
        }
        ObjKind::Plain => {
            if vm.heap.get_prop_chain(oid, atoms::TO_JSON).is_some() {
                return true;
            }
            let n = vm.heap.shapes.get(obj.shape).prop_count();
            for s in 0..n {
                if has_custom_to_json(vm, vm.heap.get_slot(oid, s as u16), depth + 1) {
                    return true;
                }
            }
            false
        }
        _ => false,
    }
}

fn stringify_with_hooks(
    vm: &mut Vm,
    mut val: Value,
    indent: Option<&str>,
    depth: usize,
    out: &mut String,
) -> Result<bool, Value> {
    if depth > 256 {
        return Err(vm.throw_type_error("Converting circular structure to JSON"));
    }
    // Invoke custom `.toJSON()` if present on non-Date objects
    if let Some(oid) = val.as_obj_id() {
        let kind = vm.heap.objects[oid as usize].kind;
        if kind != ObjKind::Date {
            if let Some((to_json_fn, _, _)) = vm.heap.get_prop_chain(oid, atoms::TO_JSON) {
                if to_json_fn.as_obj_id().is_some_and(|foid| {
                    matches!(
                        vm.heap.objects[foid as usize].kind,
                        ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn
                    )
                }) {
                    val = vm.call_value(to_json_fn, val, &[])?;
                }
            }
        }
    }
    if val.is_undefined() || val.is_sym() {
        return Ok(false);
    }
    if let Some(oid) = val.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        match obj.kind {
            ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => return Ok(false),
            ObjKind::Date => {
                let ms = vm.heap.dates[obj.extra as usize];
                if ms.is_finite() {
                    let iso = format_iso_date(ms);
                    push_json_escaped_str(&iso, out);
                } else {
                    out.push_str("null");
                }
                return Ok(true);
            }
            ObjKind::Array => {
                let elems = vm.heap.arrays[obj.extra as usize].clone();
                if elems.is_empty() {
                    out.push_str("[]");
                    return Ok(true);
                }
                out.push('[');
                for (i, e) in elems.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = indent {
                        out.push('\n');
                        for _ in 0..=depth {
                            out.push_str(ind);
                        }
                    }
                    let mark = out.len();
                    if !stringify_with_hooks(vm, e, indent, depth + 1, out)? {
                        out.truncate(mark);
                        out.push_str("null");
                    }
                }
                if let Some(ind) = indent {
                    out.push('\n');
                    for _ in 0..depth {
                        out.push_str(ind);
                    }
                }
                out.push(']');
                return Ok(true);
            }
            _ => {
                let ordered = ordered_own_slots(vm, oid);
                out.push('{');
                let mut count = 0usize;
                for (atom, slot) in ordered {
                    let v = vm.heap.get_slot(oid, slot);
                    let mut val_buf = String::new();
                    if !stringify_with_hooks(vm, v, indent, depth + 1, &mut val_buf)? {
                        continue;
                    }
                    if count > 0 {
                        out.push(',');
                    }
                    if let Some(ind) = indent {
                        out.push('\n');
                        for _ in 0..=depth {
                            out.push_str(ind);
                        }
                    }
                    let key_s = vm.interner.resolve(atom).to_owned();
                    push_json_escaped_str(&key_s, out);
                    if indent.is_some() {
                        out.push_str(": ");
                    } else {
                        out.push(':');
                    }
                    out.push_str(&val_buf);
                    count += 1;
                }
                if count > 0 {
                    if let Some(ind) = indent {
                        out.push('\n');
                        for _ in 0..depth {
                            out.push_str(ind);
                        }
                    }
                }
                out.push('}');
                return Ok(true);
            }
        }
    }
    if let Some(s) = json_stringify(val, &vm.heap, &vm.interner).map_err(|e| vm.throw_type_error(e))? {
        out.push_str(&s);
        Ok(true)
    } else {
        Ok(false)
    }
}

fn push_json_escaped_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = std::fmt::Write::write_fmt(out, format_args!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------- Map ----------

fn get_map_id(vm: &mut Vm, this: Value) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Map {
            return Ok(obj.extra as usize);
        }
    }
    Err(vm.throw_type_error("Map method called on non-Map"))
}

fn map_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = vm.heap.maps.len() as u32;
    vm.heap.maps.push(MapData::default());
    let oid = vm.heap.alloc_obj(vm.heap.map_root_shape, ObjKind::Map, mid);
    let map_val = Value::from_obj_id(oid);
    if let Some(&init) = args.first() {
        if !init.is_nullish() {
            let pairs = vm.collect_iterable(init)?;
            for pair in pairs {
                let k = vm.get_elem(pair, Value::from_int(0))?;
                let v = vm.get_elem(pair, Value::from_int(1))?;
                map_set(vm, map_val, &[k, v])?;
            }
        }
    }
    Ok(map_val)
}

#[inline]
fn canonicalize_zero(v: Value) -> Value {
    if v.as_f64().is_some_and(|f| f == 0.0) {
        Value::from_int(0)
    } else {
        v
    }
}

fn map_set(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let key = canonicalize_zero(args.first().copied().unwrap_or(Value::UNDEFINED));
    let val = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let kh = map_key_hash(&vm.heap, key);
    let m = &mut vm.heap.maps[mid];
    if let Some(&idx) = m.index.get(&kh) {
        m.entries[idx].1 = val;
    } else {
        let idx = m.entries.len();
        m.entries.push((key, val));
        m.index.insert(kh, idx);
        m.live_count += 1;
    }
    Ok(this)
}

fn map_get(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    let kh = map_key_hash(&vm.heap, key);
    let m = &vm.heap.maps[mid];
    if let Some(&idx) = m.index.get(&kh) {
        Ok(m.entries[idx].1)
    } else {
        Ok(Value::UNDEFINED)
    }
}

fn map_has(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    let kh = map_key_hash(&vm.heap, key);
    Ok(Value::from_bool(vm.heap.maps[mid].index.contains_key(&kh)))
}

fn map_delete(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    let kh = map_key_hash(&vm.heap, key);
    let m = &mut vm.heap.maps[mid];
    if let Some(idx) = m.index.remove(&kh) {
        m.entries[idx] = (Value::EMPTY, Value::UNDEFINED);
        m.live_count -= 1;
        Ok(Value::TRUE)
    } else {
        Ok(Value::FALSE)
    }
}

fn map_clear(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let m = &mut vm.heap.maps[mid];
    m.entries.clear();
    m.index.clear();
    m.live_count = 0;
    Ok(Value::UNDEFINED)
}

fn map_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let entries = vm.heap.maps[mid].entries.clone();
    for (k, v) in entries {
        if k != Value::EMPTY {
            vm.call_value(cb, this_arg, &[v, k, this])?;
        }
    }
    Ok(Value::UNDEFINED)
}

fn map_keys(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let keys: Vec<Value> = vm.heap.maps[mid]
        .entries
        .iter()
        .filter(|&&(k, _)| k != Value::EMPTY)
        .map(|&(k, _)| k)
        .collect();
    Ok(Value::from_obj_id(vm.heap.alloc_array(keys)))
}

fn map_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let vals: Vec<Value> = vm.heap.maps[mid]
        .entries
        .iter()
        .filter(|&&(k, _)| k != Value::EMPTY)
        .map(|&(_, v)| v)
        .collect();
    Ok(Value::from_obj_id(vm.heap.alloc_array(vals)))
}

fn map_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let mid = get_map_id(vm, this)?;
    let pairs: Vec<(Value, Value)> = vm.heap.maps[mid]
        .entries
        .iter()
        .copied()
        .filter(|&(k, _)| k != Value::EMPTY)
        .collect();
    let mut out = Vec::with_capacity(pairs.len());
    for (k, v) in pairs {
        out.push(Value::from_obj_id(vm.heap.alloc_array(vec![k, v])));
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

// ---------- Set ----------

fn get_set_id(vm: &mut Vm, this: Value) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Set {
            return Ok(obj.extra as usize);
        }
    }
    Err(vm.throw_type_error("Set method called on non-Set"))
}

fn set_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = vm.heap.sets.len() as u32;
    vm.heap.sets.push(SetData::default());
    let oid = vm.heap.alloc_obj(vm.heap.set_root_shape, ObjKind::Set, sid);
    let set_val = Value::from_obj_id(oid);
    if let Some(&init) = args.first() {
        if !init.is_nullish() {
            let items = vm.collect_iterable(init)?;
            for item in items {
                set_add(vm, set_val, &[item])?;
            }
        }
    }
    Ok(set_val)
}

fn set_add(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let val = canonicalize_zero(args.first().copied().unwrap_or(Value::UNDEFINED));
    let kh = map_key_hash(&vm.heap, val);
    let s = &mut vm.heap.sets[sid];
    if !s.index.contains_key(&kh) {
        let idx = s.items.len();
        s.items.push(val);
        s.index.insert(kh, idx);
        s.live_count += 1;
    }
    Ok(this)
}

fn set_has(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let kh = map_key_hash(&vm.heap, val);
    Ok(Value::from_bool(vm.heap.sets[sid].index.contains_key(&kh)))
}

fn set_delete(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let kh = map_key_hash(&vm.heap, val);
    let s = &mut vm.heap.sets[sid];
    if let Some(idx) = s.index.remove(&kh) {
        s.items[idx] = Value::EMPTY;
        s.live_count -= 1;
        Ok(Value::TRUE)
    } else {
        Ok(Value::FALSE)
    }
}

fn set_clear(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let s = &mut vm.heap.sets[sid];
    s.items.clear();
    s.index.clear();
    s.live_count = 0;
    Ok(Value::UNDEFINED)
}

fn set_for_each(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    let this_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let items = vm.heap.sets[sid].items.clone();
    for v in items {
        if v != Value::EMPTY {
            vm.call_value(cb, this_arg, &[v, v, this])?;
        }
    }
    Ok(Value::UNDEFINED)
}

fn set_values(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let vals: Vec<Value> = vm.heap.sets[sid]
        .items
        .iter()
        .copied()
        .filter(|&v| v != Value::EMPTY)
        .collect();
    Ok(Value::from_obj_id(vm.heap.alloc_array(vals)))
}

fn set_entries(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let sid = get_set_id(vm, this)?;
    let items: Vec<Value> = vm.heap.sets[sid]
        .items
        .iter()
        .copied()
        .filter(|&v| v != Value::EMPTY)
        .collect();
    let mut out = Vec::with_capacity(items.len());
    for v in items {
        out.push(Value::from_obj_id(vm.heap.alloc_array(vec![v, v])));
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

// ---------- Date ----------

fn current_epoch_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as f64)
        .unwrap_or(0.0)
}

fn date_now(_vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(current_epoch_ms()))
}

fn parse_iso_date_str(s: &str) -> f64 {
    let s = s.trim();
    // Parse ISO-8601 `YYYY-MM-DD[THH:MM[:SS[.sss]][Z|±HH:MM]]`
    let (date_part, time_part) = match s.find('T').or_else(|| s.find(' ')) {
        Some(idx) => (&s[..idx], Some(&s[idx + 1..])),
        None => (s, None),
    };
    let d_parts: Vec<&str> = date_part.split('-').collect();
    if d_parts.is_empty() || d_parts.len() > 3 {
        return f64::NAN;
    }
    let Ok(year) = d_parts[0].parse::<i64>() else { return f64::NAN; };
    let month: i64 = if d_parts.len() >= 2 {
        match d_parts[1].parse::<i64>() { Ok(m) if (1..=12).contains(&m) => m, _ => return f64::NAN }
    } else { 1 };
    let day: i64 = if d_parts.len() == 3 {
        match d_parts[2].parse::<i64>() { Ok(d) if (1..=31).contains(&d) => d, _ => return f64::NAN }
    } else { 1 };

    let mut hour = 0i64;
    let mut min = 0i64;
    let mut sec = 0i64;
    let mut ms = 0i64;
    let mut tz_offset_ms = 0i64;

    if let Some(mut tp) = time_part {
        if let Some(stripped) = tp.strip_suffix('Z').or_else(|| tp.strip_suffix('z')) {
            tp = stripped;
        } else if let Some(sign_pos) = tp.rfind('+').or_else(|| tp.rfind('-')) {
            if sign_pos >= 5 {
                let sign = if &tp[sign_pos..sign_pos + 1] == "+" { 1i64 } else { -1i64 };
                let tz = &tp[sign_pos + 1..];
                let tz_parts: Vec<&str> = tz.split(':').collect();
                if tz_parts.len() == 2 {
                    if let (Ok(th), Ok(tm)) = (tz_parts[0].parse::<i64>(), tz_parts[1].parse::<i64>()) {
                        tz_offset_ms = sign * (th * 3_600_000 + tm * 60_000);
                        tp = &tp[..sign_pos];
                    }
                }
            }
        }
        let (hms, frac) = match tp.split_once('.') {
            Some((a, b)) => (a, Some(b)),
            None => (tp, None),
        };
        let t_parts: Vec<&str> = hms.split(':').collect();
        if t_parts.len() < 2 || t_parts.len() > 3 {
            return f64::NAN;
        }
        hour = match t_parts[0].parse::<i64>() { Ok(v) if (0..=24).contains(&v) => v, _ => return f64::NAN };
        min = match t_parts[1].parse::<i64>() { Ok(v) if (0..=59).contains(&v) => v, _ => return f64::NAN };
        if t_parts.len() == 3 {
            sec = match t_parts[2].parse::<i64>() { Ok(v) if (0..=59).contains(&v) => v, _ => return f64::NAN };
        }
        if let Some(f) = frac {
            let mut digits = [b'0'; 3];
            for (i, b) in f.bytes().take(3).enumerate() {
                if !b.is_ascii_digit() { return f64::NAN; }
                digits[i] = b;
            }
            ms = ((digits[0] - b'0') as i64) * 100
                + ((digits[1] - b'0') as i64) * 10
                + ((digits[2] - b'0') as i64);
        }
    }

    // Howard Hinnant `days_from_civil`
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = (y - era * 400) as u64;
    let m_adj = if month > 2 { (month - 3) as u64 } else { (month + 9) as u64 };
    let doy = (153 * m_adj + 2) / 5 + (day as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + (doe as i64) - 719_468;
    let total = days * 86_400_000 + hour * 3_600_000 + min * 60_000 + sec * 1000 + ms - tz_offset_ms;
    total as f64
}

fn date_parse_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_f64(parse_iso_date_str(&s)))
}

fn date_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let ms = if let Some(&arg) = args.first() {
        if let Some(sid) = arg.as_str_id() {
            let s = vm.heap.str_ref(sid).to_owned();
            parse_iso_date_str(&s)
        } else {
            vm.to_number(arg)
        }
    } else {
        current_epoch_ms()
    };
    let did = vm.heap.dates.len() as u32;
    vm.heap.dates.push(ms);
    let oid = vm.heap.alloc_obj(vm.heap.date_root_shape, ObjKind::Date, did);
    Ok(Value::from_obj_id(oid))
}

fn get_date_ms(vm: &mut Vm, this: Value) -> Result<f64, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Date {
            return Ok(vm.heap.dates[obj.extra as usize]);
        }
    }
    Err(vm.throw_type_error("Date prototype method called on non-Date"))
}

fn decompose_utc(ms: f64) -> Option<(i64, i64, i64, i64, i64, i64, i64, i64)> {
    if !ms.is_finite() {
        return None;
    }
    let total_ms = ms.trunc() as i64;
    let days = total_ms.div_euclid(86_400_000);
    let rem_ms = total_ms.rem_euclid(86_400_000);
    let hour = rem_ms / 3_600_000;
    let min = (rem_ms % 3_600_000) / 60_000;
    let sec = (rem_ms % 60_000) / 1000;
    let millis = rem_ms % 1000;
    let dow = (days + 4).rem_euclid(7); // 1970-01-01 was Thursday (4)

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as i64;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as i64;
    let year = if m <= 2 { y + 1 } else { y };
    Some((year, m - 1, d, hour, min, sec, millis, dow))
}

fn date_get_utc_full_year(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.0 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_month(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.1 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_date(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.2 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_hours(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.3 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_minutes(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.4 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_seconds(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.5 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_milliseconds(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.6 as i32)).unwrap_or(Value::NAN))
}
fn date_get_utc_day(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(decompose_utc(get_date_ms(vm, this)?).map(|p| Value::from_int(p.7 as i32)).unwrap_or(Value::NAN))
}

fn date_get_time(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Date {
            return Ok(Value::from_f64(vm.heap.dates[obj.extra as usize]));
        }
    }
    Err(vm.throw_type_error("Date.prototype.getTime called on non-Date"))
}

fn date_to_iso_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Date {
            let ms = vm.heap.dates[obj.extra as usize];
            if !ms.is_finite() {
                return Err(vm.throw_range_error("Invalid time value"));
            }
            let iso = format_iso_date(ms);
            return Ok(Value::from_str_id(vm.heap.alloc_string(iso)));
        }
    }
    Err(vm.throw_type_error("Date.prototype.toISOString called on non-Date"))
}

/// Civil calendar conversion from Unix epoch ms (Howard Hinnant algorithm).
pub fn format_iso_date(ms: f64) -> String {
    let total_ms = ms.trunc() as i64;
    let days = total_ms.div_euclid(86_400_000);
    let rem_ms = total_ms.rem_euclid(86_400_000);
    let hour = rem_ms / 3_600_000;
    let min = (rem_ms % 3_600_000) / 60_000;
    let sec = (rem_ms % 60_000) / 1000;
    let millis = rem_ms % 1000;

    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{millis:03}Z")
}

// ---------- Promise ----------

fn promise_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let exec = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (oid, pid) = vm.alloc_pending_promise();
    let resolve_fn = vm.heap.alloc_native_fn(atoms::RESOLVE, promise_resolve_bound);
    let reject_fn = vm.heap.alloc_native_fn(atoms::REJECT, promise_reject_bound);
    vm.heap.set_own_prop(resolve_fn, atoms::VALUE, Value::from_int(pid as i32));
    vm.heap.set_own_prop(reject_fn, atoms::VALUE, Value::from_int(pid as i32));

    let resolve_bound = {
        let bid = vm.heap.bound_fns.len() as u32;
        vm.heap.bound_fns.push(BoundFnData {
            target: resolve_fn,
            bound_this: Value::from_int(pid as i32),
            bound_args: Vec::new(),
        });
        Value::from_obj_id(vm.heap.alloc_obj(vm.heap.fn_root_shape, ObjKind::BoundFn, bid))
    };
    let reject_bound = {
        let bid = vm.heap.bound_fns.len() as u32;
        vm.heap.bound_fns.push(BoundFnData {
            target: reject_fn,
            bound_this: Value::from_int(pid as i32),
            bound_args: Vec::new(),
        });
        Value::from_obj_id(vm.heap.alloc_obj(vm.heap.fn_root_shape, ObjKind::BoundFn, bid))
    };

    if let Err(err) = vm.call_value(exec, Value::UNDEFINED, &[resolve_bound, reject_bound]) {
        vm.settle_promise(pid, PromiseState::Rejected, err);
    }
    Ok(Value::from_obj_id(oid))
}

fn promise_resolve_bound(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let pid = this.as_int().unwrap_or(0) as u32;
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    vm.settle_promise(pid, PromiseState::Fulfilled, val);
    Ok(Value::UNDEFINED)
}

fn promise_reject_bound(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let pid = this.as_int().unwrap_or(0) as u32;
    let reason = args.first().copied().unwrap_or(Value::UNDEFINED);
    vm.settle_promise(pid, PromiseState::Rejected, reason);
    Ok(Value::UNDEFINED)
}

fn promise_resolve(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(vm.alloc_resolved_promise(args.first().copied().unwrap_or(Value::UNDEFINED)))
}

fn promise_reject(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(vm.alloc_rejected_promise(args.first().copied().unwrap_or(Value::UNDEFINED)))
}

fn promise_all(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let items = vm.collect_iterable(args.first().copied().unwrap_or(Value::UNDEFINED))?;
    let mut results = Vec::with_capacity(items.len());
    for item in items {
        if let Some(oid) = item.as_obj_id() {
            let o = vm.heap.objects[oid as usize];
            if o.kind == ObjKind::Promise {
                let pd = vm.heap.promises[o.extra as usize].clone();
                match pd.state {
                    PromiseState::Fulfilled => results.push(pd.result),
                    PromiseState::Rejected => return Ok(vm.alloc_rejected_promise(pd.result)),
                    PromiseState::Pending => results.push(Value::UNDEFINED),
                }
                continue;
            }
        }
        results.push(item);
    }
    let arr = Value::from_obj_id(vm.heap.alloc_array(results));
    Ok(vm.alloc_resolved_promise(arr))
}

fn promise_then(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(vm.throw_type_error("Promise.prototype.then called on non-Promise"));
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::Promise {
        return Err(vm.throw_type_error("Promise.prototype.then called on non-Promise"));
    }
    let pid = obj.extra as usize;
    let on_fulfilled = args.first().copied().filter(|v| !v.is_nullish());
    let on_rejected = args.get(1).copied().filter(|v| !v.is_nullish());
    let (next_oid, next_pid) = vm.alloc_pending_promise();

    let state = vm.heap.promises[pid].state;
    let result = vm.heap.promises[pid].result;
    match state {
        PromiseState::Pending => {
            vm.heap.promises[pid].reactions.push(PromiseReaction {
                on_fulfilled,
                on_rejected,
                target_promise: next_pid,
            });
        }
        PromiseState::Fulfilled => {
            if let Some(cb) = on_fulfilled {
                vm.enqueue_microtask(cb, result, next_pid);
            } else {
                vm.settle_promise(next_pid, PromiseState::Fulfilled, result);
            }
        }
        PromiseState::Rejected => {
            if let Some(cb) = on_rejected {
                vm.enqueue_microtask(cb, result, next_pid);
            } else {
                vm.settle_promise(next_pid, PromiseState::Rejected, result);
            }
        }
    }
    Ok(Value::from_obj_id(next_oid))
}

fn promise_catch(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let on_rejected = args.first().copied().unwrap_or(Value::UNDEFINED);
    promise_then(vm, this, &[Value::UNDEFINED, on_rejected])
}

fn promise_finally(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let cb = args.first().copied().unwrap_or(Value::UNDEFINED);
    if !cb.is_nullish() {
        vm.drain_microtasks();
        let _ = vm.call_value(cb, Value::UNDEFINED, &[]);
    }
    Ok(this)
}

// ---------- Errors, RegExp, Symbol ----------

fn make_error(vm: &mut Vm, name: &str, args: &[Value]) -> Result<Value, Value> {
    let msg = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|&v| vm.val_to_rust_string(v))
        .unwrap_or_default();
    Ok(Value::from_obj_id(vm.heap.alloc_error(name, msg)))
}

fn error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "Error", args)
}
fn type_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "TypeError", args)
}
fn range_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "RangeError", args)
}
fn reference_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "ReferenceError", args)
}
fn syntax_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "SyntaxError", args)
}

fn regexp_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let pat = args.first().filter(|v| !v.is_undefined()).map(|&v| vm.val_to_rust_string(v)).unwrap_or_default();
    let flags = args.get(1).filter(|v| !v.is_undefined()).map(|&v| vm.val_to_rust_string(v)).unwrap_or_default();
    let rid = vm.heap.regexps.len() as u32;
    vm.heap.regexps.push(crate::heap::RegExpData {
        pattern: pat.into_boxed_str(),
        flags: flags.into_boxed_str(),
        last_index: 0,
    });
    Ok(Value::from_obj_id(vm.heap.alloc_obj(vm.heap.regexp_root_shape, ObjKind::RegExp, rid)))
}

fn regexp_test(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(vm.throw_type_error("RegExp.prototype.test called on non-RegExp"));
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::RegExp {
        return Err(vm.throw_type_error("RegExp.prototype.test called on non-RegExp"));
    }
    let pat = vm.heap.regexps[obj.extra as usize].pattern.clone();
    let ci = vm.heap.regexps[obj.extra as usize].flags.contains('i');
    let input = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    let matched = if ci {
        input.to_lowercase().contains(&pat.to_lowercase())
    } else {
        input.contains(&*pat)
    };
    Ok(Value::from_bool(matched))
}

fn symbol_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let desc = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|&v| vm.val_to_rust_string(v).into_boxed_str());
    let id = vm.heap.symbols.len() as u32;
    vm.heap.symbols.push(desc);
    Ok(Value::from_sym_id(id))
}

// ---------- Global Web / Convex Builtins (atob, btoa, URI, structuredClone) ----------

fn global_btoa(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    const B64_ENC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let s = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let owned_bytes: Vec<u8>;
    let bytes: &[u8] = if s.is_ascii() {
        s.as_bytes()
    } else {
        let mut tmp = Vec::with_capacity(s.len());
        for ch in s.chars() {
            let cp = ch as u32;
            if cp > 0xFF {
                drop(s);
                let err = vm.heap.alloc_error(
                    "InvalidCharacterError",
                    "The string to be encoded contains characters outside of the Latin1 range.".into(),
                );
                return Err(Value::from_obj_id(err));
            }
            tmp.push(cp as u8);
        }
        owned_bytes = tmp;
        &owned_bytes
    };
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
        out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
        out.push(B64_ENC[(n & 63) as usize] as char);
        i += 3;
    }
    match bytes.len() - i {
        1 => {
            let n = (bytes[i] as u32) << 16;
            out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
            out.push(B64_ENC[((n >> 18) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 12) & 63) as usize] as char);
            out.push(B64_ENC[((n >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn global_atob(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    #[inline]
    fn b64_val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let s = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let mut clean: Vec<u8> = Vec::with_capacity(s.len());
    for b in s.bytes() {
        if matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0C) {
            continue;
        }
        clean.push(b);
    }
    drop(s);

    if clean.len() % 4 == 0 {
        if clean.ends_with(b"==") {
            clean.truncate(clean.len() - 2);
        } else if clean.ends_with(b"=") {
            clean.truncate(clean.len() - 1);
        }
    }
    if clean.len() % 4 == 1 {
        let err = vm.heap.alloc_error(
            "InvalidCharacterError",
            "The string to be decoded is not correctly encoded.".into(),
        );
        return Err(Value::from_obj_id(err));
    }

    let mut decoded: Vec<u8> = Vec::with_capacity((clean.len() * 3) / 4);
    let mut all_ascii = true;
    let mut i = 0usize;
    while i + 4 <= clean.len() {
        let (Some(a), Some(b), Some(c), Some(d)) = (
            b64_val(clean[i]),
            b64_val(clean[i + 1]),
            b64_val(clean[i + 2]),
            b64_val(clean[i + 3]),
        ) else {
            let err = vm.heap.alloc_error(
                "InvalidCharacterError",
                "The string to be decoded is not correctly encoded.".into(),
            );
            return Err(Value::from_obj_id(err));
        };
        let b0 = (a << 2) | (b >> 4);
        let b1 = (b << 4) | (c >> 2);
        let b2 = (c << 6) | d;
        if (b0 | b1 | b2) >= 0x80 {
            all_ascii = false;
        }
        decoded.push(b0);
        decoded.push(b1);
        decoded.push(b2);
        i += 4;
    }
    match clean.len() - i {
        2 => {
            let (Some(a), Some(b)) = (b64_val(clean[i]), b64_val(clean[i + 1])) else {
                let err = vm.heap.alloc_error(
                    "InvalidCharacterError",
                    "The string to be decoded is not correctly encoded.".into(),
                );
                return Err(Value::from_obj_id(err));
            };
            let b0 = (a << 2) | (b >> 4);
            if b0 >= 0x80 {
                all_ascii = false;
            }
            decoded.push(b0);
        }
        3 => {
            let (Some(a), Some(b), Some(c)) = (
                b64_val(clean[i]),
                b64_val(clean[i + 1]),
                b64_val(clean[i + 2]),
            ) else {
                let err = vm.heap.alloc_error(
                    "InvalidCharacterError",
                    "The string to be decoded is not correctly encoded.".into(),
                );
                return Err(Value::from_obj_id(err));
            };
            let b0 = (a << 2) | (b >> 4);
            let b1 = (b << 4) | (c >> 2);
            if (b0 | b1) >= 0x80 {
                all_ascii = false;
            }
            decoded.push(b0);
            decoded.push(b1);
        }
        _ => {}
    }

    let out = if all_ascii {
        // SAFETY: every byte is `< 0x80` (valid ASCII / UTF-8).
        unsafe { String::from_utf8_unchecked(decoded) }
    } else {
        let mut s_out = String::with_capacity(decoded.len() * 2);
        for b in decoded {
            s_out.push(char::from(b));
        }
        s_out
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn global_encode_uri_component(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let s = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        let unescaped = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')');
        if unescaped {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn global_decode_uri_component(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    #[inline]
    fn hex_val(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }

    let s = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let bytes = s.as_bytes();
    let mut out_bytes = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                drop(s);
                let err = vm.heap.alloc_error("URIError", "URI malformed".into());
                return Err(Value::from_obj_id(err));
            }
            let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) else {
                drop(s);
                let err = vm.heap.alloc_error("URIError", "URI malformed".into());
                return Err(Value::from_obj_id(err));
            };
            out_bytes.push((hi << 4) | lo);
            i += 3;
        } else {
            out_bytes.push(bytes[i]);
            i += 1;
        }
    }
    drop(s);
    match String::from_utf8(out_bytes) {
        Ok(decoded) => Ok(Value::from_str_id(vm.heap.alloc_string(decoded))),
        Err(_) => {
            let err = vm.heap.alloc_error("URIError", "URI malformed".into());
            Err(Value::from_obj_id(err))
        }
    }
}

fn global_structured_clone(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let mut seen: FxHashMap<u32, Value> = FxHashMap::default();
    structured_clone_inner(vm, val, &mut seen, 0)
}

fn structured_clone_inner(
    vm: &mut Vm,
    val: Value,
    seen: &mut FxHashMap<u32, Value>,
    depth: usize,
) -> Result<Value, Value> {
    if depth > 256 {
        return Err(vm.throw_range_error("Maximum structuredClone depth exceeded"));
    }
    if val.is_sym() {
        let err = vm.heap.alloc_error("DataCloneError", "Symbol cannot be cloned".into());
        return Err(Value::from_obj_id(err));
    }
    let Some(oid) = val.as_obj_id() else {
        // Primitives (undefined, null, bool, int, f64, string) are immutable values.
        return Ok(val);
    };
    if let Some(&cloned) = seen.get(&oid) {
        return Ok(cloned);
    }
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn => {
            let err = vm.heap.alloc_error("DataCloneError", "Function could not be cloned".into());
            Err(Value::from_obj_id(err))
        }
        ObjKind::Promise => {
            let err = vm.heap.alloc_error("DataCloneError", "Promise could not be cloned".into());
            Err(Value::from_obj_id(err))
        }
        ObjKind::Date => {
            let ms = vm.heap.dates[obj.extra as usize];
            let did = vm.heap.dates.len() as u32;
            vm.heap.dates.push(ms);
            let new_oid = vm.heap.alloc_obj(vm.heap.date_root_shape, ObjKind::Date, did);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }
        ObjKind::RegExp => {
            let r = vm.heap.regexps[obj.extra as usize].clone();
            let rid = vm.heap.regexps.len() as u32;
            vm.heap.regexps.push(crate::heap::RegExpData {
                pattern: r.pattern,
                flags: r.flags,
                last_index: 0,
            });
            let new_oid = vm.heap.alloc_obj(vm.heap.regexp_root_shape, ObjKind::RegExp, rid);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }
        ObjKind::Error => {
            let e = vm.heap.errors[obj.extra as usize].clone();
            let new_oid = vm.heap.alloc_error(&e.name, e.message.into_string());
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            Ok(new_val)
        }
        ObjKind::Array => {
            let elems = vm.heap.arrays[obj.extra as usize].clone();
            let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();
            let new_oid = vm.heap.alloc_array(Vec::with_capacity(elems.len()));
            let new_aid = vm.heap.objects[new_oid as usize].extra as usize;
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            let mut cloned_elems = Vec::with_capacity(elems.len());
            for e in elems {
                cloned_elems.push(structured_clone_inner(vm, e, seen, depth + 1)?);
            }
            vm.heap.arrays[new_aid] = cloned_elems;
            vm.heap.sync_array_header(new_aid);
            for (slot, atom) in prop_order.into_iter().enumerate() {
                let v = vm.heap.get_slot(oid, slot as u16);
                let cv = structured_clone_inner(vm, v, seen, depth + 1)?;
                vm.heap.set_own_prop(new_oid, atom, cv);
            }
            Ok(new_val)
        }
        ObjKind::Map => {
            let entries: Vec<(Value, Value)> = vm.heap.maps[obj.extra as usize]
                .entries
                .iter()
                .copied()
                .filter(|&(k, _)| k != Value::EMPTY)
                .collect();
            let new_mid = vm.heap.maps.len() as u32;
            vm.heap.maps.push(MapData::default());
            let new_oid = vm.heap.alloc_obj(vm.heap.map_root_shape, ObjKind::Map, new_mid);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            for (k, v) in entries {
                let ck = structured_clone_inner(vm, k, seen, depth + 1)?;
                let cv = structured_clone_inner(vm, v, seen, depth + 1)?;
                let kh = map_key_hash(&vm.heap, ck);
                let m = &mut vm.heap.maps[new_mid as usize];
                if let Some(&idx) = m.index.get(&kh) {
                    m.entries[idx].1 = cv;
                } else {
                    let idx = m.entries.len();
                    m.entries.push((ck, cv));
                    m.index.insert(kh, idx);
                    m.live_count += 1;
                }
            }
            Ok(new_val)
        }
        ObjKind::Set => {
            let items: Vec<Value> = vm.heap.sets[obj.extra as usize]
                .items
                .iter()
                .copied()
                .filter(|&v| v != Value::EMPTY)
                .collect();
            let new_sid = vm.heap.sets.len() as u32;
            vm.heap.sets.push(SetData::default());
            let new_oid = vm.heap.alloc_obj(vm.heap.set_root_shape, ObjKind::Set, new_sid);
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            for item in items {
                let ci = structured_clone_inner(vm, item, seen, depth + 1)?;
                let kh = map_key_hash(&vm.heap, ci);
                let s = &mut vm.heap.sets[new_sid as usize];
                if !s.index.contains_key(&kh) {
                    let idx = s.items.len();
                    s.items.push(ci);
                    s.index.insert(kh, idx);
                    s.live_count += 1;
                }
            }
            Ok(new_val)
        }
        _ => {
            let prop_order = vm.heap.shapes.get(obj.shape).prop_order.clone();
            let new_oid = vm.heap.alloc_plain_obj();
            let new_val = Value::from_obj_id(new_oid);
            seen.insert(oid, new_val);
            for (slot, atom) in prop_order.into_iter().enumerate() {
                let v = vm.heap.get_slot(oid, slot as u16);
                let cv = structured_clone_inner(vm, v, seen, depth + 1)?;
                vm.heap.set_own_prop(new_oid, atom, cv);
            }
            Ok(new_val)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::JitBackend;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn eval_str(src: &str) -> String {
        let mut vm = Vm::new();
        let val = vm.eval(src).unwrap_or_else(|e| panic!("eval failed: {e}"));
        vm.val_to_rust_string(val)
    }

    #[test]
    fn ascii_string_and_number_fast_paths() {
        assert_eq!(
            eval_str(r#"
                const a = (255).toString(16);
                const b = (0).toString(36);
                const c = (-2147483648).toString(2);
                const d = (12).toString(36).padStart(29, "x");
                const e = "ab".padEnd(7, "12");
                const f = "ab".padStart(40, "0");
                const g = "hello world".slice(1, -1);
                const h = "hello world".substring(5, 0);
                const i = "abcdef".charAt(2) + "|" + "abcdef".charCodeAt(2) + "|" + "abcdef".at(-1);
                const j = "banana".indexOf("na", 3) + "|" + "canal".lastIndexOf("a", 2);
                const u = "😀a".padStart(4, "★") + "|" + "😀a".slice(0, 1);
                [a, b, c, d.length, d.startsWith("xxxx"), e, f.length, g, h, i, j, u].join(",")
            "#),
            "ff,0,-10000000000000000000000000000000,29,true,ab12121,40,ello worl,hello,c|99|f,4|1,★★😀a|😀"
        );
    }

    #[test]
    fn es2025_array_object_string_number_math_builtins() {
        assert_eq!(
            eval_str(r#"
                const of1 = Array.of(7).join(":");
                const arr = [10, 20, 30, 20, 5];
                const fl = arr.findLast(x => x > 15);
                const fli = arr.findLastIndex(x => x > 15);
                const ts = arr.toSorted((a, b) => a - b).join("-");
                const tr = arr.toReversed().join("-");
                const w1 = arr.with(-1, 99).join("-");
                const orig = arr.join("-");
                let withErr = false;
                try { arr.with(99, 1); } catch (e) { withErr = e.name === "RangeError"; }
                const ks = [...[10, 20].keys()].join("-");
                const vs = [...[10, 20].values()].join("-");
                const es = [...[10, 20].entries()].map(p => p[0] + "=" + p[1]).join(",");

                const gopnObj = Object.getOwnPropertyNames({ a: 1, b: 2 }).join(",");
                const gopnArr = Object.getOwnPropertyNames([1, 2]).join(",");
                const grp = Object.groupBy([1, 2, 3, 4], x => (x % 2 === 0 ? "even" : "odd"));
                const grpOk = Object.getPrototypeOf(grp) === null
                    && grp.odd.join(",") === "1,3"
                    && grp.even.join(",") === "2,4";

                const cp = "😀A".codePointAt(0) + "|" + "😀A".codePointAt(1) + "|" + "😀A".codePointAt(2);
                const fcp = String.fromCodePoint(0x1F600, 65);

                const numOk = Number.MAX_VALUE > 1e308
                    && Number.MIN_VALUE > 0 && Number.MIN_VALUE < 1e-323
                    && Number.POSITIVE_INFINITY === Infinity
                    && Number.NEGATIVE_INFINITY === -Infinity;

                const mathOk = Math.abs(Math.exp(1) - Math.E) < 1e-12
                    && Math.cbrt(27) === 3
                    && Math.hypot(3, 4) === 5
                    && Math.hypot(Infinity, NaN) === Infinity
                    && Math.abs(Math.tan(0)) === 0
                    && Math.abs(Math.asin(1) - Math.PI / 2) < 1e-12
                    && Math.abs(Math.acos(1)) === 0
                    && Math.abs(Math.atan(1) - Math.PI / 4) < 1e-12
                    && Math.abs(Math.atan2(1, 1) - Math.PI / 4) < 1e-12
                    && Math.fround(1.5) === 1.5
                    && Math.sinh(0) === 0 && Math.cosh(0) === 1 && Math.tanh(0) === 0
                    && Math.abs(Math.LN2 - Math.log(2)) < 1e-12
                    && Math.abs(Math.LN10 - Math.log(10)) < 1e-12
                    && Math.abs(Math.LOG2E - Math.log2(Math.E)) < 1e-12
                    && Math.abs(Math.LOG10E - Math.log10(Math.E)) < 1e-12
                    && Math.abs(Math.SQRT2 - Math.sqrt(2)) < 1e-12
                    && Math.abs(Math.SQRT1_2 - Math.sqrt(0.5)) < 1e-12;

                [of1, fl, fli, ts, tr, w1, orig, withErr, ks, vs, es, gopnObj, gopnArr, grpOk, cp, fcp, numOk, mathOk].join(";")
            "#),
            "7;20;3;5-10-20-20-30;5-20-30-20-10;10-20-30-20-99;10-20-30-20-5;true;0-1;10-20;0=10,1=20;a,b;0,1,length;true;128512|56832|65;😀A;true;true"
        );
    }

    #[test]
    fn web_globals_base64_uri_and_structured_clone() {
        assert_eq!(
            eval_str(r#"
                const b64 = btoa("hello world!");
                const rt = atob("  " + b64 + "\n");
                let btoaErr = false;
                try { btoa("😀"); } catch (e) { btoaErr = e.name === "InvalidCharacterError"; }
                let atobErr = false;
                try { atob("abcde"); } catch (e) { atobErr = e.name === "InvalidCharacterError"; }

                const enc = encodeURIComponent("a b/c?é=😀&!");
                const dec = decodeURIComponent(enc);
                let uriErr = false;
                try { decodeURIComponent("%E0%A4%A"); } catch (e) { uriErr = e.name === "URIError"; }

                const src = {
                    n: 42,
                    arr: [1, { k: "v" }],
                    d: new Date(1700000000000),
                    m: new Map([["x", [1, 2]]]),
                    s: new Set(["p", "q"]),
                };
                src.self = src;
                const copy = structuredClone(src);
                copy.arr[1].k = "changed";
                copy.m.get("x").push(3);
                const cloneOk = copy !== src
                    && copy.self === copy
                    && src.arr[1].k === "v"
                    && copy.arr[1].k === "changed"
                    && copy.d.getTime() === 1700000000000 && copy.d !== src.d
                    && src.m.get("x").length === 2 && copy.m.get("x").length === 3
                    && copy.s.has("p") && copy.s.has("q") && copy.s !== src.s;
                let fnCloneErr = false;
                try { structuredClone(() => 1); } catch (e) { fnCloneErr = e.name === "DataCloneError"; }

                [b64, rt, btoaErr, atobErr, enc, dec, uriErr, cloneOk, fnCloneErr].join("|")
            "#),
            "aGVsbG8gd29ybGQh|hello world!|true|true|a%20b%2Fc%3F%C3%A9%3D%F0%9F%98%80%26!|a b/c?é=😀&!|true|true|true"
        );
    }

    static DIRECT_JIT_CALLS: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn mock_jit_double(
        _vm: *mut Vm,
        _this: u64,
        args: *const u64,
        argc: u32,
    ) -> u64 {
        DIRECT_JIT_CALLS.fetch_add(1, Ordering::Relaxed);
        if argc == 0 {
            return Value::UNDEFINED.bits();
        }
        let v = Value::from_bits(unsafe { *args });
        Value::from_int(v.as_int().unwrap_or(0) * 2).bits()
    }

    extern "C" fn mock_jit_throw_on_3(
        vm_ptr: *mut Vm,
        _this: u64,
        args: *const u64,
        _argc: u32,
    ) -> u64 {
        let v = Value::from_bits(unsafe { *args }).as_int().unwrap_or(0);
        if v == 3 {
            let vm = unsafe { &mut *vm_ptr };
            let err = vm.throw_range_error("boom-at-3");
            vm.pending_exception_bits = err.bits();
            return JIT_EXCEPTION_BITS;
        }
        Value::from_int(v + 10).bits()
    }

    struct MockJit {
        throw_mode: bool,
    }

    impl JitBackend for MockJit {
        fn compile_chunk(&mut self, vm: &Vm, chunk_idx: usize) -> Option<JitFn> {
            // Only compile arrow callbacks (chunk_idx > 0), not top-level script chunk 0.
            if chunk_idx == 0 || !vm.program.chunks[chunk_idx].upvalues.is_empty() {
                return None;
            }
            if self.throw_mode {
                Some(mock_jit_throw_on_3)
            } else {
                Some(mock_jit_double)
            }
        }
    }

    #[test]
    fn direct_jit_fast_path_warmup_and_exception() {
        DIRECT_JIT_CALLS.store(0, Ordering::Relaxed);
        let mut vm = Vm::new();
        vm.set_jit_backend(Box::new(MockJit { throw_mode: false }));
        // 5 elements: elem 0 warms interpreter, elem 1 compiles & runs JIT, elems 2..4 hit tight direct JIT loop!
        // Second call hits direct JIT loop from elem 0!
        let v = vm
            .eval(r#"
                const fn = (x) => x * 2;
                const r1 = [1, 2, 3, 4, 5].map(fn);
                const r2 = [6, 7, 8].map(fn);
                r1.concat(r2).join(",")
            "#)
            .unwrap();
        assert_eq!(vm.val_to_rust_string(v), "2,4,6,8,10,12,14,16");
        // Elem 1 (via call_closure JIT) + elems 2,3,4 (direct) + elems 0,1,2 of r2 (direct) = 7 JIT calls
        assert_eq!(DIRECT_JIT_CALLS.load(Ordering::Relaxed), 7);

        // Verify JIT_EXCEPTION_BITS propagates cleanly from the tight JIT loop
        let mut vm2 = Vm::new();
        vm2.set_jit_backend(Box::new(MockJit { throw_mode: true }));
        let v2 = vm2
            .eval(r#"
                let caught = "";
                try {
                    [1, 2, 3, 4].map((x) => x + 10);
                } catch (e) {
                    caught = e.name + ":" + e.message;
                }
                caught
            "#)
            .unwrap();
        assert_eq!(vm2.val_to_rust_string(v2), "RangeError:boom-at-3");
    }
}
