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

/// Object integrity flags stored in unused upper bits of `JsObject.flags`
/// (bits 0..=2 are reserved by `heap.rs` for `FLAG_IS_PROTO`, `FLAG_GC_MARK`, `FLAG_GC_FREE`).
const FLAG_NON_EXTENSIBLE: u8 = 1 << 3;
const FLAG_SEALED: u8 = 1 << 4;
const FLAG_FROZEN: u8 = 1 << 5;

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

fn def_accessor(
    vm: &mut Vm,
    proto: u32,
    name: &str,
    getter: Option<NativeFnPtr>,
    setter: Option<NativeFnPtr>,
) {
    let atom = vm.interner.intern(name);
    let get_val = getter.map(|f| {
        let gname = vm.interner.intern(&format!("get {name}"));
        Value::from_obj_id(vm.heap.alloc_native_fn(gname, f))
    });
    let set_val = setter.map(|f| {
        let sname = vm.interner.intern(&format!("set {name}"));
        Value::from_obj_id(vm.heap.alloc_native_fn(sname, f))
    });
    vm.heap.accessors.insert(
        (proto, atom),
        crate::heap::Accessor {
            getter: get_val,
            setter: set_val,
        },
    );
}

fn throw_error_kind(vm: &mut Vm, name: &str, msg: impl Into<String>) -> Value {
    let oid = vm.heap.alloc_error(name, msg.into());
    if let Some(ctor_atom) = vm.interner.lookup(name) {
        if let Some(ctor_val) = vm.get_global(ctor_atom) {
            if let Some(ctor_oid) = ctor_val.as_obj_id() {
                if let Some(proto_oid) = vm
                    .heap
                    .get_own_prop(ctor_oid, atoms::PROTOTYPE)
                    .and_then(Value::as_obj_id)
                {
                    vm.heap.set_proto(oid, proto_oid);
                }
            }
        }
    }
    Value::from_obj_id(oid)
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
///
/// Maintains `vm.jit_depth` around the native call on BOTH `Ok` and `Err` paths so the
/// arena GC never runs while native Cranelift CPU registers hold live `Value`s.
#[inline(always)]
fn call_jit_direct(
    vm: &mut Vm,
    jit_fn: JitFn,
    this_bits: u64,
    args: &[Value],
) -> Result<Value, Value> {
    vm.jit_depth += 1;
    let ret_bits = jit_fn(
        vm as *mut Vm,
        this_bits,
        args.as_ptr() as *const u64,
        args.len() as u32,
    );
    vm.jit_depth -= 1;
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
    def_fn(vm, obj_proto, atoms::VALUE_OF, obj_value_of);
    def_fn_named(vm, obj_proto, "isPrototypeOf", obj_is_prototype_of);
    def_fn_named(vm, obj_proto, "propertyIsEnumerable", obj_property_is_enumerable);

    let object_ctor = vm.heap.alloc_native_fn(atoms::OBJECT, object_ctor_fn);
    vm.heap.set_own_prop(object_ctor, atoms::PROTOTYPE, Value::from_obj_id(obj_proto));
    vm.heap.set_own_prop(obj_proto, atoms::CONSTRUCTOR, Value::from_obj_id(object_ctor));
    def_fn(vm, object_ctor, atoms::KEYS, object_keys);
    def_fn(vm, object_ctor, atoms::VALUES, object_values);
    def_fn(vm, object_ctor, atoms::ENTRIES, object_entries);
    def_fn(vm, object_ctor, atoms::FROM_ENTRIES, object_from_entries);
    def_fn(vm, object_ctor, atoms::ASSIGN, object_assign);
    def_fn(vm, object_ctor, atoms::CREATE, object_create);
    def_fn(vm, object_ctor, atoms::HAS_OWN, object_has_own);
    def_fn(vm, object_ctor, atoms::IS, object_is);
    def_fn(vm, object_ctor, atoms::FREEZE, object_freeze);
    def_fn_named(vm, object_ctor, "seal", object_seal);
    def_fn_named(vm, object_ctor, "preventExtensions", object_prevent_extensions);
    def_fn_named(vm, object_ctor, "isExtensible", object_is_extensible);
    def_fn_named(vm, object_ctor, "isSealed", object_is_sealed);
    def_fn_named(vm, object_ctor, "isFrozen", object_is_frozen);
    def_fn(vm, object_ctor, atoms::GET_PROTOTYPE_OF, object_get_proto);
    def_fn(vm, object_ctor, atoms::SET_PROTOTYPE_OF, object_set_proto);
    def_fn(vm, object_ctor, atoms::DEFINE_PROPERTY, object_define_property);
    def_fn_named(vm, object_ctor, "defineProperties", object_define_properties);
    def_fn_named(vm, object_ctor, "getOwnPropertyDescriptor", object_get_own_property_descriptor);
    def_fn_named(vm, object_ctor, "getOwnPropertyDescriptors", object_get_own_property_descriptors);
    def_fn_named(vm, object_ctor, "getOwnPropertyNames", object_get_own_property_names);
    def_fn_named(vm, object_ctor, "groupBy", object_group_by);
    vm.set_global(atoms::OBJECT, Value::from_obj_id(object_ctor));

    // 3. Function.prototype & Function constructor
    def_fn(vm, fn_proto, atoms::CALL, fn_call);
    def_fn(vm, fn_proto, atoms::APPLY, fn_apply);
    def_fn(vm, fn_proto, atoms::BIND, fn_bind);
    def_fn(vm, fn_proto, atoms::TO_STRING, fn_to_string);
    def_accessor(vm, fn_proto, "name", Some(fn_name_getter), None);
    let fn_ctor = vm.heap.alloc_native_fn(atoms::FUNCTION, fn_ctor_fn);
    vm.heap.set_own_prop(fn_ctor, atoms::PROTOTYPE, Value::from_obj_id(fn_proto));
    vm.heap.set_own_prop(fn_proto, atoms::CONSTRUCTOR, Value::from_obj_id(fn_ctor));
    vm.set_global(atoms::FUNCTION, Value::from_obj_id(fn_ctor));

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
    def_fn_named(vm, arr_proto, "copyWithin", arr_copy_within);
    def_fn(vm, arr_proto, atoms::AT, arr_at);
    def_fn(vm, arr_proto, atoms::TO_STRING, arr_to_string);
    def_fn_named(vm, arr_proto, "findLast", arr_find_last);
    def_fn_named(vm, arr_proto, "findLastIndex", arr_find_last_index);
    def_fn_named(vm, arr_proto, "toSorted", arr_to_sorted);
    def_fn_named(vm, arr_proto, "toReversed", arr_to_reversed);
    def_fn_named(vm, arr_proto, "toSpliced", arr_to_spliced);
    def_fn_named(vm, arr_proto, "with", arr_with);
    def_fn(vm, arr_proto, atoms::KEYS, arr_keys);
    def_fn(vm, arr_proto, atoms::VALUES, arr_values);
    def_fn(vm, arr_proto, atoms::ENTRIES, arr_entries);

    let array_ctor = vm.heap.alloc_native_fn(atoms::ARRAY, array_ctor_fn);
    vm.heap.set_own_prop(array_ctor, atoms::PROTOTYPE, Value::from_obj_id(arr_proto));
    vm.heap.set_own_prop(arr_proto, atoms::CONSTRUCTOR, Value::from_obj_id(array_ctor));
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
    def_fn_named(vm, str_proto, "substr", str_substr);
    def_fn(vm, str_proto, atoms::SPLIT, str_split);
    def_fn(vm, str_proto, atoms::INDEX_OF, str_index_of);
    def_fn(vm, str_proto, atoms::LAST_INDEX_OF, str_last_index_of);
    def_fn(vm, str_proto, atoms::INCLUDES, str_includes);
    def_fn(vm, str_proto, atoms::STARTS_WITH, str_starts_with);
    def_fn(vm, str_proto, atoms::ENDS_WITH, str_ends_with);
    def_fn(vm, str_proto, atoms::TRIM, str_trim);
    def_fn(vm, str_proto, atoms::TRIM_START, str_trim_start);
    def_fn(vm, str_proto, atoms::TRIM_END, str_trim_end);
    def_fn_named(vm, str_proto, "trimLeft", str_trim_start);
    def_fn_named(vm, str_proto, "trimRight", str_trim_end);
    def_fn(vm, str_proto, atoms::TO_LOWER_CASE, str_to_lower);
    def_fn(vm, str_proto, atoms::TO_UPPER_CASE, str_to_upper);
    def_fn(vm, str_proto, atoms::CHAR_AT, str_char_at);
    def_fn(vm, str_proto, atoms::CHAR_CODE_AT, str_char_code_at);
    def_fn(vm, str_proto, atoms::REPLACE, str_replace);
    def_fn(vm, str_proto, atoms::REPLACE_ALL, str_replace_all);
    def_fn(vm, str_proto, atoms::MATCH, str_match);
    def_fn_named(vm, str_proto, "matchAll", str_match_all);
    def_fn(vm, str_proto, atoms::SEARCH, str_search);
    def_fn(vm, str_proto, atoms::CONCAT, str_concat);
    def_fn(vm, str_proto, atoms::AT, str_at);
    def_fn(vm, str_proto, atoms::TO_STRING, str_to_string);
    def_fn(vm, str_proto, atoms::VALUE_OF, str_value_of);
    def_fn_named(vm, str_proto, "codePointAt", str_code_point_at);
    def_fn_named(vm, str_proto, "localeCompare", str_locale_compare);
    def_fn_named(vm, str_proto, "normalize", str_normalize);
    def_fn_named(vm, str_proto, "isWellFormed", str_is_well_formed);
    def_fn_named(vm, str_proto, "toWellFormed", str_to_well_formed);

    let string_ctor = vm.heap.alloc_native_fn(atoms::STRING, string_ctor_fn);
    vm.heap.set_own_prop(string_ctor, atoms::PROTOTYPE, Value::from_obj_id(str_proto));
    vm.heap.set_own_prop(str_proto, atoms::CONSTRUCTOR, Value::from_obj_id(string_ctor));
    def_fn(vm, string_ctor, atoms::FROM_CHAR_CODE, string_from_char_code);
    def_fn_named(vm, string_ctor, "fromCodePoint", string_from_code_point);
    def_fn_named(vm, string_ctor, "raw", string_raw);
    vm.set_global(atoms::STRING, Value::from_obj_id(string_ctor));

    // 6. Number.prototype & Number constructor
    def_fn(vm, num_proto, atoms::TO_STRING, num_to_string);
    def_fn(vm, num_proto, atoms::TO_FIXED, num_to_fixed);
    def_fn_named(vm, num_proto, "toExponential", num_to_exponential);
    def_fn_named(vm, num_proto, "toPrecision", num_to_precision);
    def_fn(vm, num_proto, atoms::VALUE_OF, num_value_of);

    let number_ctor = vm.heap.alloc_native_fn(atoms::NUMBER, number_ctor_fn);
    vm.heap.set_own_prop(number_ctor, atoms::PROTOTYPE, Value::from_obj_id(num_proto));
    vm.heap.set_own_prop(num_proto, atoms::CONSTRUCTOR, Value::from_obj_id(number_ctor));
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

    // 7. Boolean.prototype & Boolean constructor
    let bool_proto = vm.heap.alloc_plain_obj();
    vm.heap.mark_as_proto(bool_proto);
    def_fn(vm, bool_proto, atoms::TO_STRING, bool_to_string);
    def_fn(vm, bool_proto, atoms::VALUE_OF, bool_value_of);
    let bool_ctor = vm.heap.alloc_native_fn(atoms::BOOLEAN, boolean_ctor_fn);
    vm.heap.set_own_prop(bool_ctor, atoms::PROTOTYPE, Value::from_obj_id(bool_proto));
    vm.heap.set_own_prop(bool_proto, atoms::CONSTRUCTOR, Value::from_obj_id(bool_ctor));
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
    def_fn_named(vm, math_obj, "log1p", math_log1p);
    def_fn(vm, math_obj, atoms::TRUNC, math_trunc);
    def_fn(vm, math_obj, atoms::SIGN, math_sign);
    def_fn(vm, math_obj, atoms::IMUL, math_imul);
    def_fn(vm, math_obj, atoms::CLZ32, math_clz32);
    def_fn(vm, math_obj, atoms::SIN, math_sin);
    def_fn(vm, math_obj, atoms::COS, math_cos);
    def_fn_named(vm, math_obj, "exp", math_exp);
    def_fn_named(vm, math_obj, "expm1", math_expm1);
    def_fn_named(vm, math_obj, "cbrt", math_cbrt);
    def_fn_named(vm, math_obj, "hypot", math_hypot);
    def_fn_named(vm, math_obj, "tan", math_tan);
    def_fn_named(vm, math_obj, "asin", math_asin);
    def_fn_named(vm, math_obj, "acos", math_acos);
    def_fn_named(vm, math_obj, "atan", math_atan);
    def_fn_named(vm, math_obj, "atan2", math_atan2);
    def_fn_named(vm, math_obj, "asinh", math_asinh);
    def_fn_named(vm, math_obj, "acosh", math_acosh);
    def_fn_named(vm, math_obj, "atanh", math_atanh);
    def_fn_named(vm, math_obj, "fround", math_fround);
    def_fn_named(vm, math_obj, "f16round", math_f16round);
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

    // 13. Error.prototype & Error constructors (with proper subclass prototype chains)
    let err_name_val = Value::from_str_id(vm.heap.alloc_str("Error"));
    let empty_str_val = Value::from_str_id(0);
    vm.heap.set_own_prop(err_proto, atoms::NAME, err_name_val);
    vm.heap.set_own_prop(err_proto, atoms::MESSAGE, empty_str_val);
    def_fn(vm, err_proto, atoms::TO_STRING, error_to_string);

    let error_ctor_obj = vm.heap.alloc_native_fn(atoms::ERROR, error_ctor);
    vm.heap.set_own_prop(error_ctor_obj, atoms::PROTOTYPE, Value::from_obj_id(err_proto));
    vm.heap.set_own_prop(err_proto, atoms::CONSTRUCTOR, Value::from_obj_id(error_ctor_obj));
    def_fn_named(vm, error_ctor_obj, "isError", error_is_error);
    vm.set_global(atoms::ERROR, Value::from_obj_id(error_ctor_obj));

    let sub_err_shape = vm.heap.shapes.root_for_proto(err_proto);
    for (name_str, fn_ptr) in [
        ("TypeError", type_error_ctor as NativeFnPtr),
        ("RangeError", range_error_ctor),
        ("ReferenceError", reference_error_ctor),
        ("SyntaxError", syntax_error_ctor),
        ("URIError", uri_error_ctor),
        ("EvalError", eval_error_ctor),
    ] {
        let atom = vm.interner.intern(name_str);
        let sub_proto = vm.heap.alloc_obj(sub_err_shape, ObjKind::Plain, NO_EXTRA);
        vm.heap.mark_as_proto(sub_proto);
        let nval = Value::from_str_id(vm.heap.alloc_str(name_str));
        vm.heap.set_own_prop(sub_proto, atoms::NAME, nval);
        vm.heap.set_own_prop(sub_proto, atoms::MESSAGE, empty_str_val);
        let ctor = vm.heap.alloc_native_fn(atom, fn_ptr);
        vm.heap.set_proto(ctor, error_ctor_obj);
        vm.heap.set_own_prop(ctor, atoms::PROTOTYPE, Value::from_obj_id(sub_proto));
        vm.heap.set_own_prop(sub_proto, atoms::CONSTRUCTOR, Value::from_obj_id(ctor));
        vm.set_global(atom, Value::from_obj_id(ctor));
    }

    // 14. RegExp.prototype & RegExp constructor
    def_fn(vm, regexp_proto, atoms::TEST, regexp_test);
    def_fn(vm, regexp_proto, atoms::EXEC, regexp_exec);
    def_fn(vm, regexp_proto, atoms::TO_STRING, regexp_to_string);
    def_accessor(vm, regexp_proto, "source", Some(regexp_source_getter), None);
    def_accessor(vm, regexp_proto, "flags", Some(regexp_flags_getter), None);
    def_accessor(vm, regexp_proto, "global", Some(regexp_global_getter), None);
    def_accessor(vm, regexp_proto, "ignoreCase", Some(regexp_ignore_case_getter), None);
    def_accessor(vm, regexp_proto, "multiline", Some(regexp_multiline_getter), None);
    def_accessor(vm, regexp_proto, "dotAll", Some(regexp_dot_all_getter), None);
    def_accessor(vm, regexp_proto, "unicode", Some(regexp_unicode_getter), None);
    def_accessor(vm, regexp_proto, "sticky", Some(regexp_sticky_getter), None);
    def_accessor(vm, regexp_proto, "hasIndices", Some(regexp_has_indices_getter), None);
    def_accessor(
        vm,
        regexp_proto,
        "lastIndex",
        Some(regexp_last_index_getter),
        Some(regexp_last_index_setter),
    );
    let regexp_ctor = vm.heap.alloc_native_fn(atoms::REGEXP, regexp_ctor_fn);
    vm.heap.set_own_prop(regexp_ctor, atoms::PROTOTYPE, Value::from_obj_id(regexp_proto));
    vm.heap.set_own_prop(regexp_proto, atoms::CONSTRUCTOR, Value::from_obj_id(regexp_ctor));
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
    def_global_fn_named(vm, global_obj, "encodeURI", global_encode_uri);
    def_global_fn_named(vm, global_obj, "decodeURI", global_decode_uri);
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

fn has_own_key(vm: &mut Vm, target: Value, key_val: Value) -> bool {
    let ks = vm.val_to_rust_string(key_val);
    if let Some(sid) = target.as_str_id() {
        if ks == "length" {
            return true;
        }
        if let Some(idx) = parse_canonical_array_index(&ks) {
            let s = vm.heap.str_ref(sid);
            let len = if s.is_ascii() { s.len() } else { s.encode_utf16().count() };
            return (idx as usize) < len;
        }
        return false;
    }
    let Some(oid) = target.as_obj_id() else {
        return false;
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array {
        if ks == "length" {
            return true;
        }
        if let Some(idx) = parse_canonical_array_index(&ks) {
            if (idx as usize) < vm.heap.arrays[obj.extra as usize].len() {
                return true;
            }
        }
    } else if obj.kind == ObjKind::RegExp && ks == "lastIndex" {
        return true;
    }
    let atom = vm.interner.intern(&ks);
    vm.heap.get_own_prop(oid, atom).is_some() || vm.heap.accessors.contains_key(&(oid, atom))
}

fn obj_has_own_property(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let key = args.first().copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(has_own_key(vm, this, key)))
}

fn obj_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    Ok(this)
}

fn obj_is_prototype_of(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(mut cur) = v.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    if this.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let Some(target) = this.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    let mut depth = 0;
    while depth < 64 {
        cur = vm.heap.get_proto(cur);
        if cur == INVALID_OBJ {
            break;
        }
        if cur == target {
            return Ok(Value::TRUE);
        }
        depth += 1;
    }
    Ok(Value::FALSE)
}

fn obj_property_is_enumerable(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let ks = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    if let Some(sid) = this.as_str_id() {
        if let Some(idx) = parse_canonical_array_index(&ks) {
            let s = vm.heap.str_ref(sid);
            let len = if s.is_ascii() { s.len() } else { s.encode_utf16().count() };
            return Ok(Value::from_bool((idx as usize) < len));
        }
        return Ok(Value::FALSE);
    }
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array {
        if ks == "length" {
            return Ok(Value::FALSE);
        }
        if let Some(idx) = parse_canonical_array_index(&ks) {
            if (idx as usize) < vm.heap.arrays[obj.extra as usize].len() {
                return Ok(Value::TRUE);
            }
        }
    } else if obj.kind == ObjKind::RegExp && ks == "lastIndex" {
        return Ok(Value::FALSE);
    }
    let atom = vm.interner.intern(&ks);
    Ok(Value::from_bool(
        vm.heap.get_own_prop(oid, atom).is_some() || vm.heap.accessors.contains_key(&(oid, atom)),
    ))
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
    let proto_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let proto = if proto_arg.is_null() {
        INVALID_OBJ
    } else if let Some(oid) = proto_arg.as_obj_id() {
        oid
    } else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Object prototype may only be an Object or null",
        ));
    };
    let shape = vm.heap.shapes.root_for_proto(proto);
    let obj = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let obj_val = Value::from_obj_id(obj);
    if let Some(&props) = args.get(1) {
        if !props.is_undefined() {
            object_define_properties(vm, Value::UNDEFINED, &[obj_val, props])?;
        }
    }
    Ok(obj_val)
}

fn object_has_own(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    Ok(Value::from_bool(has_own_key(vm, target, key)))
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

fn obj_has_any_own_props(vm: &Vm, oid: u32) -> bool {
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::Array && !vm.heap.arrays[obj.extra as usize].is_empty() {
        return true;
    }
    if !vm.heap.shapes.get(obj.shape).prop_order.is_empty() {
        return true;
    }
    vm.heap.accessors.keys().any(|&(o, _)| o == oid)
}

fn object_prevent_extensions(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = v.as_obj_id() {
        vm.heap.objects[oid as usize].flags |= FLAG_NON_EXTENSIBLE;
    }
    Ok(v)
}

fn object_seal(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = v.as_obj_id() {
        vm.heap.objects[oid as usize].flags |= FLAG_NON_EXTENSIBLE | FLAG_SEALED;
    }
    Ok(v)
}

fn object_freeze(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    if let Some(oid) = v.as_obj_id() {
        vm.heap.objects[oid as usize].flags |= FLAG_NON_EXTENSIBLE | FLAG_SEALED | FLAG_FROZEN;
    }
    Ok(v)
}

fn object_is_extensible(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = v.as_obj_id() else {
        return Ok(Value::FALSE);
    };
    Ok(Value::from_bool((vm.heap.objects[oid as usize].flags & FLAG_NON_EXTENSIBLE) == 0))
}

fn object_is_sealed(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = v.as_obj_id() else {
        return Ok(Value::TRUE);
    };
    let flags = vm.heap.objects[oid as usize].flags;
    if (flags & FLAG_SEALED) != 0 {
        return Ok(Value::TRUE);
    }
    if (flags & FLAG_NON_EXTENSIBLE) != 0 && !obj_has_any_own_props(vm, oid) {
        return Ok(Value::TRUE);
    }
    Ok(Value::FALSE)
}

fn object_is_frozen(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let v = args.first().copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = v.as_obj_id() else {
        return Ok(Value::TRUE);
    };
    let flags = vm.heap.objects[oid as usize].flags;
    if (flags & FLAG_FROZEN) != 0 {
        return Ok(Value::TRUE);
    }
    if (flags & FLAG_NON_EXTENSIBLE) != 0 && !obj_has_any_own_props(vm, oid) {
        return Ok(Value::TRUE);
    }
    Ok(Value::FALSE)
}

fn object_get_proto(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    if target.is_str() {
        return Ok(Value::from_obj_id(vm.heap.string_proto));
    }
    if target.is_number() {
        return Ok(Value::from_obj_id(vm.heap.number_proto));
    }
    let Some(oid) = target.as_obj_id() else {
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
    if obj.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Object.setPrototypeOf called on null or undefined"));
    }
    if !proto.is_null() && !proto.is_obj() {
        return Err(throw_error_kind(vm, "TypeError", "Object prototype may only be an Object or null"));
    }
    if let Some(oid) = obj.as_obj_id() {
        if (vm.heap.objects[oid as usize].flags & FLAG_NON_EXTENSIBLE) != 0 {
            let p = proto.as_obj_id().unwrap_or(INVALID_OBJ);
            if vm.heap.get_proto(oid) != p {
                return Err(throw_error_kind(vm, "TypeError", "Cannot set prototype of non-extensible object"));
            }
            return Ok(obj);
        }
        let p = proto.as_obj_id().unwrap_or(INVALID_OBJ);
        vm.heap.set_proto(oid, p);
        vm.note_proto_mutation(oid);
    }
    Ok(obj)
}

fn define_property_inner(vm: &mut Vm, oid: u32, atom: Atom, desc: Value) -> Result<(), Value> {
    let Some(doid) = desc.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Property description must be an object"));
    };
    let flags = vm.heap.objects[oid as usize].flags;
    let exists = vm.heap.get_own_prop(oid, atom).is_some()
        || vm.heap.accessors.contains_key(&(oid, atom));
    if !exists && (flags & FLAG_NON_EXTENSIBLE) != 0 {
        let name = vm.interner.resolve(atom).to_owned();
        return Err(throw_error_kind(
            vm,
            "TypeError",
            format!("Cannot define property {name}, object is not extensible"),
        ));
    }
    let getter = vm.heap.get_prop_chain(doid, atoms::GET).map(|(v, _, _)| v).filter(|v| !v.is_undefined());
    let setter = vm.heap.get_prop_chain(doid, atoms::SET_FN).map(|(v, _, _)| v).filter(|v| !v.is_undefined());
    let has_get_or_set = vm.heap.get_prop_chain(doid, atoms::GET).is_some()
        || vm.heap.get_prop_chain(doid, atoms::SET_FN).is_some();
    if has_get_or_set {
        vm.heap.accessors.insert(
            (oid, atom),
            crate::heap::Accessor { getter, setter },
        );
        vm.note_proto_mutation(oid);
    } else if let Some((val, _, _)) = vm.heap.get_prop_chain(doid, atoms::VALUE) {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array {
            let ks = vm.interner.resolve(atom);
            if let Some(idx) = parse_canonical_array_index(ks) {
                let u = idx as usize;
                let aid = obj.extra as usize;
                if u >= vm.heap.arrays[aid].len() {
                    vm.heap.arrays[aid].resize(u + 1, Value::UNDEFINED);
                    vm.heap.sync_array_header(aid);
                }
                vm.heap.arrays[aid][u] = val;
                return Ok(());
            }
        }
        vm.heap.set_own_prop(oid, atom, val);
        vm.note_proto_mutation(oid);
    } else if !exists {
        vm.heap.set_own_prop(oid, atom, Value::UNDEFINED);
        vm.note_proto_mutation(oid);
    }
    Ok(())
}

fn object_define_property(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let key = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let desc = args.get(2).copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = obj.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Object.defineProperty called on non-object"));
    };
    let ks = vm.val_to_rust_string(key);
    let atom = vm.interner.intern(&ks);
    define_property_inner(vm, oid, atom, desc)?;
    Ok(obj)
}

fn object_define_properties(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let obj = args.first().copied().unwrap_or(Value::UNDEFINED);
    let props = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let Some(oid) = obj.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Object.defineProperties called on non-object"));
    };
    if props.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    if let Some(poid) = props.as_obj_id() {
        let ordered = ordered_own_slots(vm, poid);
        for (atom, slot) in ordered {
            let desc = vm.heap.get_slot(poid, slot);
            define_property_inner(vm, oid, atom, desc)?;
        }
    }
    Ok(obj)
}

fn build_data_descriptor(
    vm: &mut Vm,
    value: Value,
    writable: bool,
    enumerable: bool,
    configurable: bool,
) -> Value {
    let d = vm.heap.alloc_plain_obj();
    let a_w = vm.interner.intern("writable");
    let a_e = vm.interner.intern("enumerable");
    let a_c = vm.interner.intern("configurable");
    vm.heap.set_own_prop(d, atoms::VALUE, value);
    vm.heap.set_own_prop(d, a_w, Value::from_bool(writable));
    vm.heap.set_own_prop(d, a_e, Value::from_bool(enumerable));
    vm.heap.set_own_prop(d, a_c, Value::from_bool(configurable));
    Value::from_obj_id(d)
}

fn build_accessor_descriptor(
    vm: &mut Vm,
    getter: Value,
    setter: Value,
    enumerable: bool,
    configurable: bool,
) -> Value {
    let d = vm.heap.alloc_plain_obj();
    let a_e = vm.interner.intern("enumerable");
    let a_c = vm.interner.intern("configurable");
    vm.heap.set_own_prop(d, atoms::GET, getter);
    vm.heap.set_own_prop(d, atoms::SET_FN, setter);
    vm.heap.set_own_prop(d, a_e, Value::from_bool(enumerable));
    vm.heap.set_own_prop(d, a_c, Value::from_bool(configurable));
    Value::from_obj_id(d)
}

fn get_own_property_descriptor_inner(vm: &mut Vm, target: Value, ks: &str) -> Value {
    if let Some(sid) = target.as_str_id() {
        let s = vm.heap.str_ref(sid);
        let u16_len = if s.is_ascii() { s.len() } else { s.encode_utf16().count() };
        if ks == "length" {
            return build_data_descriptor(vm, Value::from_int(u16_len as i32), false, false, false);
        }
        if let Some(idx) = parse_canonical_array_index(ks) {
            let i = idx as usize;
            if i < u16_len {
                let ch_val = if s.is_ascii() {
                    let b = s.as_bytes()[i];
                    let buf = [b];
                    let cs = unsafe { std::str::from_utf8_unchecked(&buf) };
                    Value::from_str_id(vm.heap.alloc_str(cs))
                } else {
                    let ch = s.chars().nth(i).unwrap_or('\0');
                    let mut buf = [0u8; 4];
                    Value::from_str_id(vm.heap.alloc_str(ch.encode_utf8(&mut buf)))
                };
                return build_data_descriptor(vm, ch_val, false, true, false);
            }
        }
        return Value::UNDEFINED;
    }
    let Some(oid) = target.as_obj_id() else {
        return Value::UNDEFINED;
    };
    let obj = vm.heap.objects[oid as usize];
    let frozen = (obj.flags & FLAG_FROZEN) != 0;
    let sealed = (obj.flags & FLAG_SEALED) != 0;
    let atom = vm.interner.intern(ks);

    if let Some(acc) = vm.heap.accessors.get(&(oid, atom)).cloned() {
        return build_accessor_descriptor(
            vm,
            acc.getter.unwrap_or(Value::UNDEFINED),
            acc.setter.unwrap_or(Value::UNDEFINED),
            true,
            !sealed,
        );
    }
    match obj.kind {
        ObjKind::Array => {
            if atom == atoms::LENGTH {
                let len = vm.heap.arrays[obj.extra as usize].len();
                return build_data_descriptor(vm, Value::from_int(len as i32), !frozen, false, false);
            }
            if let Some(idx) = parse_canonical_array_index(ks) {
                let arr = &vm.heap.arrays[obj.extra as usize];
                if (idx as usize) < arr.len() {
                    let val = arr[idx as usize];
                    return build_data_descriptor(vm, val, !frozen, true, !sealed);
                }
            }
        }
        ObjKind::RegExp => {
            if atom == atoms::LAST_INDEX {
                let li = vm.heap.regexps[obj.extra as usize].last_index;
                return build_data_descriptor(vm, Value::from_number(li as f64), !frozen, false, false);
            }
        }
        ObjKind::Closure => {
            if atom == atoms::LENGTH {
                let cl = &vm.heap.closures[obj.extra as usize];
                let n = vm.program.chunks[cl.chunk_idx as usize].param_count as i32;
                return build_data_descriptor(vm, Value::from_int(n), false, false, true);
            }
            if atom == atoms::NAME {
                let cl = &vm.heap.closures[obj.extra as usize];
                let nm = vm.program.chunks[cl.chunk_idx as usize]
                    .name
                    .map(|a| vm.interner.resolve(a).to_owned())
                    .unwrap_or_default();
                let s = Value::from_str_id(vm.heap.alloc_string(nm));
                return build_data_descriptor(vm, s, false, false, true);
            }
        }
        ObjKind::NativeFn => {
            if atom == atoms::NAME {
                let na = vm.heap.native_fns[obj.extra as usize].name;
                let nm = vm.interner.resolve(na).to_owned();
                let s = Value::from_str_id(vm.heap.alloc_string(nm));
                return build_data_descriptor(vm, s, false, false, true);
            }
        }
        _ => {}
    }
    if let Some(val) = vm.heap.get_own_prop(oid, atom) {
        return build_data_descriptor(vm, val, !frozen, true, !sealed);
    }
    Value::UNDEFINED
}

fn object_get_own_property_descriptor(
    vm: &mut Vm,
    _this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let ks = vm.val_to_rust_string(args.get(1).copied().unwrap_or(Value::UNDEFINED));
    Ok(get_own_property_descriptor_inner(vm, target, &ks))
}

fn object_get_own_property_descriptors(
    vm: &mut Vm,
    _this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let names_val = object_get_own_property_names(vm, Value::UNDEFINED, &[target])?;
    let names = if let Some(aid) = names_val.as_obj_id().map(|o| vm.heap.objects[o as usize].extra as usize) {
        vm.heap.arrays[aid].clone()
    } else {
        Vec::new()
    };
    let out = vm.heap.alloc_plain_obj();
    for nv in names {
        let ks = vm.val_to_rust_string(nv);
        let desc = get_own_property_descriptor_inner(vm, target, &ks);
        if !desc.is_undefined() {
            let atom = vm.interner.intern(&ks);
            vm.heap.set_own_prop(out, atom, desc);
        }
    }
    Ok(Value::from_obj_id(out))
}

fn object_get_own_property_names(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let target = args.first().copied().unwrap_or(Value::UNDEFINED);
    if target.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let mut keys = Vec::new();
    let mut seen: rustc_hash::FxHashSet<Atom> = rustc_hash::FxHashSet::default();
    if let Some(oid) = target.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::Array {
            let len = vm.heap.arrays[obj.extra as usize].len();
            keys.reserve(len + 1);
            for i in 0..len {
                let mut buf = [0u8; 36];
                let s = format_i32_radix(i as i32, 10, &mut buf);
                let atom = vm.interner.intern(s);
                seen.insert(atom);
                keys.push(Value::from_str_id(vm.heap.alloc_str(s)));
            }
            seen.insert(atoms::LENGTH);
            keys.push(Value::from_str_id(vm.heap.alloc_str("length")));
        } else if obj.kind == ObjKind::RegExp {
            seen.insert(atoms::LAST_INDEX);
            keys.push(Value::from_str_id(vm.heap.alloc_str("lastIndex")));
        }
        let ordered = ordered_own_slots(vm, oid);
        for (atom, _) in ordered {
            if seen.insert(atom) {
                let s = vm.interner.resolve(atom).to_owned();
                keys.push(Value::from_str_id(vm.heap.alloc_str(&s)));
            }
        }
        let acc_atoms: Vec<Atom> = vm
            .heap
            .accessors
            .keys()
            .filter_map(|&(o, a)| if o == oid { Some(a) } else { None })
            .collect();
        for atom in acc_atoms {
            if seen.insert(atom) {
                let s = vm.interner.resolve(atom).to_owned();
                keys.push(Value::from_str_id(vm.heap.alloc_str(&s)));
            }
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

fn fn_ctor_fn(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    let f = vm.heap.alloc_native_fn(atoms::EMPTY, |_vm, _this, _args| Ok(Value::UNDEFINED));
    Ok(Value::from_obj_id(f))
}

fn fn_name_of_obj(vm: &Vm, oid: u32) -> String {
    let obj = vm.heap.objects[oid as usize];
    match obj.kind {
        ObjKind::Closure => {
            let cl = &vm.heap.closures[obj.extra as usize];
            vm.program.chunks[cl.chunk_idx as usize]
                .name
                .map(|a| vm.interner.resolve(a).to_owned())
                .unwrap_or_default()
        }
        ObjKind::NativeFn => {
            let a = vm.heap.native_fns[obj.extra as usize].name;
            vm.interner.resolve(a).to_owned()
        }
        ObjKind::BoundFn => {
            let target = vm.heap.bound_fns[obj.extra as usize].target;
            format!("bound {}", fn_name_of_obj(vm, target))
        }
        _ => String::new(),
    }
}

fn fn_name_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::from_str_id(0));
    };
    let name = fn_name_of_obj(vm, oid);
    Ok(Value::from_str_id(vm.heap.alloc_string(name)))
}

fn fn_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Function.prototype.toString requires that 'this' be a Function",
        ));
    };
    let kind = vm.heap.objects[oid as usize].kind;
    if !matches!(kind, ObjKind::Closure | ObjKind::NativeFn | ObjKind::BoundFn) {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Function.prototype.toString requires that 'this' be a Function",
        ));
    }
    let name = fn_name_of_obj(vm, oid);
    let s = if name.is_empty() || kind == ObjKind::BoundFn {
        "function () { [native code] }".to_owned()
    } else {
        format!("function {name}() {{ [native code] }}")
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn fn_bind(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(target) = this.as_obj_id() else {
        return Err(throw_error_kind(vm, "TypeError", "Bind must be called on a function"));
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

fn to_relative_index(n: f64, len: usize) -> usize {
    if n.is_nan() || n == 0.0 {
        return 0;
    }
    if n.is_infinite() {
        return if n.is_sign_negative() { 0 } else { len };
    }
    let rel = n.trunc();
    let len_f = len as f64;
    if rel < 0.0 {
        (len_f + rel).max(0.0) as usize
    } else {
        rel.min(len_f) as usize
    }
}

fn arr_to_spliced(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let len = vm.heap.arrays[aid].len();
    let actual_start = args
        .first()
        .map(|&v| to_relative_index(vm.to_number(v), len))
        .unwrap_or(0);
    let skip_count = if args.is_empty() {
        0usize
    } else if args.len() == 1 {
        len - actual_start
    } else {
        let dc = vm.to_number(args[1]);
        if dc.is_nan() || dc <= 0.0 {
            0
        } else if dc.is_infinite() {
            len - actual_start
        } else {
            (dc.trunc() as usize).min(len - actual_start)
        }
    };
    let insert = if args.len() > 2 { &args[2..] } else { &[] };
    let new_len = len - skip_count + insert.len();
    let mut out = Vec::with_capacity(new_len);
    {
        let arr = &vm.heap.arrays[aid];
        out.extend_from_slice(&arr[..actual_start]);
        out.extend_from_slice(insert);
        out.extend_from_slice(&arr[actual_start + skip_count..]);
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(out)))
}

fn arr_copy_within(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let aid = get_array_id(vm, this)?;
    let len = vm.heap.arrays[aid].len();
    let to = args
        .first()
        .map(|&v| to_relative_index(vm.to_number(v), len))
        .unwrap_or(0);
    let from = args
        .get(1)
        .map(|&v| to_relative_index(vm.to_number(v), len))
        .unwrap_or(0);
    let fin = args
        .get(2)
        .filter(|v| !v.is_undefined())
        .map(|&v| to_relative_index(vm.to_number(v), len))
        .unwrap_or(len);
    let count = fin.saturating_sub(from).min(len.saturating_sub(to));
    if count > 0 {
        vm.heap.arrays[aid].copy_within(from..from + count, to);
    }
    Ok(this)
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
    let depth = match args.first().copied() {
        Some(v) if !v.is_undefined() => {
            let n = vm.to_number(v);
            if n.is_nan() || n <= 0.0 {
                0
            } else if n.is_infinite() {
                256
            } else {
                (n.trunc() as usize).min(256)
            }
        }
        _ => 1,
    };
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

fn string_raw(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let template = args.first().copied().unwrap_or(Value::UNDEFINED);
    if template.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let raw_key = Value::from_str_id(vm.heap.alloc_str("raw"));
    let raw = vm.get_elem(template, raw_key)?;
    if raw.is_nullish() {
        return Err(throw_error_kind(vm, "TypeError", "Cannot convert undefined or null to object"));
    }
    let len_key = Value::from_str_id(vm.heap.alloc_str("length"));
    let len_val = vm.get_elem(raw, len_key)?;
    let len_num = vm.to_number(len_val);
    let len = if len_num.is_nan() || len_num <= 0.0 {
        0usize
    } else if len_num.is_infinite() {
        0usize
    } else {
        len_num.trunc() as usize
    };
    if len == 0 {
        return Ok(Value::from_str_id(0));
    }
    let subs = if args.len() > 1 { &args[1..] } else { &[] };
    let mut out = String::new();
    for i in 0..len {
        let seg = vm.get_elem(raw, Value::from_int(i as i32))?;
        out.push_str(&vm.val_to_rust_string(seg));
        if i + 1 < len {
            if let Some(&sub) = subs.get(i) {
                out.push_str(&vm.val_to_rust_string(sub));
            }
        }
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

fn str_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_str() {
        return Ok(this);
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        "String.prototype.valueOf requires that 'this' be a String",
    ))
}

fn str_substr(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let s = val_as_cow_str(vm, this);
    if s.is_ascii() {
        let len = s.len();
        let start = args
            .first()
            .filter(|v| !v.is_undefined())
            .map(|&v| to_relative_index(vm.to_number(v), len))
            .unwrap_or(0);
        let max_len = len - start;
        let count = match args.get(1).copied() {
            Some(v) if !v.is_undefined() => {
                let n = vm.to_number(v);
                if n.is_nan() || n <= 0.0 {
                    0
                } else if n.is_infinite() {
                    max_len
                } else {
                    (n.trunc() as usize).min(max_len)
                }
            }
            _ => max_len,
        };
        if count == 0 {
            return Ok(Value::from_str_id(0));
        }
        let sub = SmallSub::from_str(&s[start..start + count]);
        drop(s);
        return Ok(sub.alloc(vm));
    }
    let units: Vec<u16> = s.encode_utf16().collect();
    drop(s);
    let len = units.len();
    let start = args
        .first()
        .filter(|v| !v.is_undefined())
        .map(|&v| to_relative_index(vm.to_number(v), len))
        .unwrap_or(0);
    let max_len = len - start;
    let count = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let n = vm.to_number(v);
            if n.is_nan() || n <= 0.0 {
                0
            } else if n.is_infinite() {
                max_len
            } else {
                (n.trunc() as usize).min(max_len)
            }
        }
        _ => max_len,
    };
    if count == 0 {
        return Ok(Value::from_str_id(0));
    }
    let out = String::from_utf16_lossy(&units[start..start + count]);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_locale_compare(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.localeCompare called on null or undefined",
        ));
    }
    let a = val_as_cow_str(vm, this);
    let b = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let ord = {
        let mut ca = a.chars();
        let mut cb = b.chars();
        let mut primary = std::cmp::Ordering::Equal;
        let mut case_tie = std::cmp::Ordering::Equal;
        loop {
            match (ca.next(), cb.next()) {
                (None, None) => break,
                (None, Some(_)) => {
                    primary = std::cmp::Ordering::Less;
                    break;
                }
                (Some(_), None) => {
                    primary = std::cmp::Ordering::Greater;
                    break;
                }
                (Some(x), Some(y)) => {
                    if x == y {
                        continue;
                    }
                    let lx = x.to_lowercase().next().unwrap_or(x);
                    let ly = y.to_lowercase().next().unwrap_or(y);
                    if lx != ly {
                        primary = lx.cmp(&ly);
                        break;
                    }
                    if case_tie == std::cmp::Ordering::Equal {
                        // In en-US ICU default collation, lowercase sorts before uppercase ('a' < 'A').
                        let x_lower = x.is_lowercase();
                        let y_lower = y.is_lowercase();
                        case_tie = if x_lower && !y_lower {
                            std::cmp::Ordering::Less
                        } else if !x_lower && y_lower {
                            std::cmp::Ordering::Greater
                        } else {
                            x.cmp(&y)
                        };
                    }
                }
            }
        }
        if primary != std::cmp::Ordering::Equal {
            primary
        } else {
            case_tie
        }
    };
    let res = match ord {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    };
    Ok(Value::from_int(res))
}

fn str_normalize(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.normalize called on null or undefined",
        ));
    }
    let form = match args.first().copied() {
        Some(v) if !v.is_undefined() => vm.val_to_rust_string(v),
        _ => "NFC".to_owned(),
    };
    if !matches!(form.as_str(), "NFC" | "NFD" | "NFKC" | "NFKD") {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            format!("The normalization form should be one of NFC, NFD, NFKC, NFKD."),
        ));
    }
    if this.is_str() {
        return Ok(this);
    }
    let s = vm.val_to_rust_string(this);
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn str_is_well_formed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.isWellFormed called on null or undefined",
        ));
    }
    // Rust UTF-8 strings never contain unpaired UTF-16 surrogates.
    Ok(Value::TRUE)
}

fn str_to_well_formed(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.toWellFormed called on null or undefined",
        ));
    }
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
    let limit = match args.get(1).copied() {
        Some(v) if !v.is_undefined() => {
            let n = vm.to_number(v);
            let u = if !n.is_finite() || n == 0.0 {
                0u32
            } else {
                (n.trunc().rem_euclid(4294967296.0)) as u32
            };
            Some(u as usize)
        }
        _ => None,
    };
    if limit == Some(0) {
        return Ok(Value::from_obj_id(vm.heap.alloc_array(Vec::new())));
    }
    let Some(sep_v) = sep_arg.filter(|v| !v.is_undefined()) else {
        let id = vm.heap.alloc_string(s);
        return Ok(Value::from_obj_id(vm.heap.alloc_array(vec![Value::from_str_id(id)])));
    };
    // RegExp separator (ECMA-262 RegExp.prototype[@@split])
    if let Some(oid) = sep_v.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            let pat = vm.heap.regexps[obj.extra as usize].pattern.clone();
            let flags_raw = vm.heap.regexps[obj.extra as usize].flags.clone();
            let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
                .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
            let lim = limit.unwrap_or(u32::MAX as usize);
            let input = regexp_engine::InputText::new(&s);
            let mut parts: Vec<Value> = Vec::new();
            if input.chars.is_empty() {
                if compiled.find_from(&input, 0, false).is_none() {
                    parts.push(Value::from_str_id(0));
                }
                return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
            }
            let mut p = 0usize;
            let mut q = 0usize;
            let len = input.chars.len();
            while q < len {
                let Some(m) = compiled.find_from(&input, q, false) else {
                    break;
                };
                if m.end == p {
                    q += 1;
                    continue;
                }
                let seg = input.slice(p, m.start);
                parts.push(Value::from_str_id(vm.heap.alloc_str(seg)));
                if parts.len() >= lim {
                    return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
                }
                for cap in &m.captures {
                    match cap {
                        Some((cs, ce)) => {
                            let cseg = input.slice(*cs, *ce);
                            parts.push(Value::from_str_id(vm.heap.alloc_str(cseg)));
                        }
                        None => parts.push(Value::UNDEFINED),
                    }
                    if parts.len() >= lim {
                        return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
                    }
                }
                p = m.end;
                q = p;
            }
            let tail = input.slice(p, len);
            parts.push(Value::from_str_id(vm.heap.alloc_str(tail)));
            return Ok(Value::from_obj_id(vm.heap.alloc_array(parts)));
        }
    }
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

fn str_match(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.match called on null or undefined",
        ));
    }
    let s = vm.val_to_rust_string(this);
    let rx_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (pat, flags_raw, rx_extra) = if let Some(oid) = rx_arg.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            let r = &vm.heap.regexps[obj.extra as usize];
            (r.pattern.clone(), r.flags.clone(), Some(obj.extra as usize))
        } else {
            (vm.val_to_rust_string(rx_arg).into_boxed_str(), Box::from(""), None)
        }
    } else if rx_arg.is_undefined() {
        (Box::from(""), Box::from(""), None)
    } else {
        (vm.val_to_rust_string(rx_arg).into_boxed_str(), Box::from(""), None)
    };
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let input = regexp_engine::InputText::new(&s);
    if !compiled.flags.global {
        let start_u16 = if compiled.flags.sticky {
            rx_extra.map_or(0, |ex| vm.heap.regexps[ex].last_index)
        } else {
            0
        };
        let m_opt = input
            .utf16_to_char_pos(start_u16)
            .and_then(|cp| compiled.find_from(&input, cp, compiled.flags.sticky));
        if let Some(ex) = rx_extra {
            if compiled.flags.sticky {
                vm.heap.regexps[ex].last_index =
                    m_opt.as_ref().map_or(0, |m| input.utf16_offsets[m.end]);
            }
        }
        return match m_opt {
            Some(m) => Ok(build_regexp_match_array(vm, &input, &compiled, &m)),
            None => Ok(Value::NULL),
        };
    }
    if let Some(ex) = rx_extra {
        vm.heap.regexps[ex].last_index = 0;
    }
    let mut results = Vec::new();
    let mut pos = 0usize;
    let len = input.chars.len();
    loop {
        let Some(m) = compiled.find_from(&input, pos, compiled.flags.sticky) else {
            break;
        };
        let matched = input.slice(m.start, m.end);
        results.push(Value::from_str_id(vm.heap.alloc_str(matched)));
        if m.end == m.start {
            if m.end >= len {
                break;
            }
            pos = m.end + 1;
        } else {
            pos = m.end;
        }
    }
    if let Some(ex) = rx_extra {
        vm.heap.regexps[ex].last_index = 0;
    }
    if results.is_empty() {
        Ok(Value::NULL)
    } else {
        Ok(Value::from_obj_id(vm.heap.alloc_array(results)))
    }
}

fn str_match_all(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.matchAll called on null or undefined",
        ));
    }
    let s = vm.val_to_rust_string(this);
    let rx_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (pat, flags_raw, start_u16) = if let Some(oid) = rx_arg.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            let r = &vm.heap.regexps[obj.extra as usize];
            if !r.flags.contains('g') {
                return Err(throw_error_kind(
                    vm,
                    "TypeError",
                    "String.prototype.matchAll called with a non-global RegExp argument",
                ));
            }
            (r.pattern.clone(), r.flags.clone(), r.last_index)
        } else {
            (vm.val_to_rust_string(rx_arg).into_boxed_str(), Box::from("g"), 0)
        }
    } else if rx_arg.is_undefined() {
        (Box::from(""), Box::from("g"), 0)
    } else {
        (vm.val_to_rust_string(rx_arg).into_boxed_str(), Box::from("g"), 0)
    };
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let input = regexp_engine::InputText::new(&s);
    let mut matches = Vec::new();
    let Some(mut pos) = input.utf16_to_char_pos(start_u16) else {
        return Ok(Value::from_obj_id(vm.heap.alloc_array(matches)));
    };
    let len = input.chars.len();
    loop {
        let Some(m) = compiled.find_from(&input, pos, compiled.flags.sticky) else {
            break;
        };
        matches.push(build_regexp_match_array(vm, &input, &compiled, &m));
        if m.end == m.start {
            if m.end >= len {
                break;
            }
            pos = m.end + 1;
        } else {
            pos = m.end;
        }
    }
    Ok(Value::from_obj_id(vm.heap.alloc_array(matches)))
}

fn str_search(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.search called on null or undefined",
        ));
    }
    let s = vm.val_to_rust_string(this);
    let rx_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let (pat, flags_raw) = if let Some(oid) = rx_arg.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            let r = &vm.heap.regexps[obj.extra as usize];
            (r.pattern.clone(), r.flags.clone())
        } else {
            (vm.val_to_rust_string(rx_arg).into_boxed_str(), Box::from(""))
        }
    } else if rx_arg.is_undefined() {
        (Box::from(""), Box::from(""))
    } else {
        (vm.val_to_rust_string(rx_arg).into_boxed_str(), Box::from(""))
    };
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let input = regexp_engine::InputText::new(&s);
    match compiled.find_from(&input, 0, compiled.flags.sticky) {
        Some(m) => Ok(Value::from_int(input.utf16_offsets[m.start] as i32)),
        None => Ok(Value::from_int(-1)),
    }
}

fn invoke_replacer_for_match(
    vm: &mut Vm,
    repl_val: Value,
    repl_is_fn: bool,
    repl_str: &str,
    orig_val: Value,
    input: &regexp_engine::InputText<'_>,
    compiled: Option<&regexp_engine::CompiledRegex>,
    m_start: usize,
    m_end: usize,
    captures: &[Option<(usize, usize)>],
) -> Result<String, Value> {
    if repl_is_fn {
        let matched = input.slice(m_start, m_end);
        let mut call_args = Vec::with_capacity(captures.len() + 4);
        call_args.push(Value::from_str_id(vm.heap.alloc_str(matched)));
        for cap in captures {
            match cap {
                Some((cs, ce)) => {
                    let cs_str = input.slice(*cs, *ce);
                    call_args.push(Value::from_str_id(vm.heap.alloc_str(cs_str)));
                }
                None => call_args.push(Value::UNDEFINED),
            }
        }
        call_args.push(Value::from_int(input.utf16_offsets[m_start] as i32));
        call_args.push(orig_val);
        if let Some(c) = compiled {
            if c.has_named_groups() {
                call_args.push(build_regexp_groups_obj(vm, input, c, captures));
            }
        }
        let ret = vm.call_value(repl_val, Value::UNDEFINED, &call_args)?;
        Ok(vm.val_to_rust_string(ret))
    } else {
        let group_names = compiled.map(|c| c.group_names.as_slice()).unwrap_or(&[]);
        Ok(regexp_engine::expand_substitution(
            repl_str,
            input,
            m_start,
            m_end,
            captures,
            group_names,
        ))
    }
}

fn str_replace_impl(vm: &mut Vm, this: Value, args: &[Value], all: bool) -> Result<Value, Value> {
    if this.is_nullish() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "String.prototype.replace called on null or undefined",
        ));
    }
    let search_arg = args.first().copied().unwrap_or(Value::UNDEFINED);
    let repl_arg = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let repl_is_fn = is_callable(vm, repl_arg);

    let is_regexp = search_arg
        .as_obj_id()
        .is_some_and(|oid| vm.heap.objects[oid as usize].kind == ObjKind::RegExp);

    if is_regexp {
        let oid = search_arg.as_obj_id().unwrap();
        let ex = vm.heap.objects[oid as usize].extra as usize;
        let pat = vm.heap.regexps[ex].pattern.clone();
        let flags_raw = vm.heap.regexps[ex].flags.clone();
        let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
            .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
        if all && !compiled.flags.global {
            return Err(throw_error_kind(
                vm,
                "TypeError",
                "String.prototype.replaceAll called with a non-global RegExp argument",
            ));
        }
        let s = vm.val_to_rust_string(this);
        let orig_val = if this.is_str() {
            this
        } else {
            Value::from_str_id(vm.heap.alloc_str(&s))
        };
        let repl_str = if repl_is_fn {
            String::new()
        } else {
            vm.val_to_rust_string(repl_arg)
        };
        let input = regexp_engine::InputText::new(&s);
        let global = compiled.flags.global;
        let sticky = compiled.flags.sticky;

        if global {
            vm.heap.regexps[ex].last_index = 0;
        }
        let start_u16 = if !global && sticky {
            vm.heap.regexps[ex].last_index
        } else {
            0
        };
        let Some(mut search_pos) = input.utf16_to_char_pos(start_u16) else {
            if !global && sticky {
                vm.heap.regexps[ex].last_index = 0;
            }
            return Ok(orig_val);
        };

        let mut matches = Vec::new();
        let len = input.chars.len();
        loop {
            let Some(m) = compiled.find_from(&input, search_pos, sticky) else {
                break;
            };
            matches.push(m);
            if !global {
                if sticky {
                    vm.heap.regexps[ex].last_index =
                        input.utf16_offsets[matches.last().unwrap().end];
                }
                break;
            }
            let last = matches.last().unwrap();
            if last.end == last.start {
                if last.end >= len {
                    break;
                }
                search_pos = last.end + 1;
            } else {
                search_pos = last.end;
            }
        }
        if global {
            vm.heap.regexps[ex].last_index = 0;
        } else if sticky && matches.is_empty() {
            vm.heap.regexps[ex].last_index = 0;
        }
        if matches.is_empty() {
            return Ok(orig_val);
        }

        let mut out = String::with_capacity(s.len());
        let mut cursor = 0usize;
        for m in matches {
            if m.start >= cursor {
                out.push_str(input.slice(cursor, m.start));
                let rep = invoke_replacer_for_match(
                    vm,
                    repl_arg,
                    repl_is_fn,
                    &repl_str,
                    orig_val,
                    &input,
                    Some(&compiled),
                    m.start,
                    m.end,
                    &m.captures,
                )?;
                out.push_str(&rep);
                cursor = m.end;
            }
        }
        out.push_str(input.slice(cursor, len));
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }

    // String search fast path (no function replacer and no `$` substitution sequences)
    if !repl_is_fn {
        let s = val_as_cow_str(vm, this);
        let search = val_as_cow_str(vm, search_arg);
        let repl = val_as_cow_str(vm, repl_arg);
        if !repl.contains('$') && (!all || !search.is_empty()) {
            let out = if all {
                s.replace(search.as_ref(), repl.as_ref())
            } else {
                s.replacen(search.as_ref(), repl.as_ref(), 1)
            };
            drop(repl);
            drop(search);
            drop(s);
            return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
        }
    }

    // General string search path (supports `$&`, `` $` ``, `$'`, `$$`, function replacer, and empty search in replaceAll)
    let s = vm.val_to_rust_string(this);
    let orig_val = if this.is_str() {
        this
    } else {
        Value::from_str_id(vm.heap.alloc_str(&s))
    };
    let search = vm.val_to_rust_string(search_arg);
    let repl_str = if repl_is_fn {
        String::new()
    } else {
        vm.val_to_rust_string(repl_arg)
    };
    let input = regexp_engine::InputText::new(&s);
    let search_chars = search.chars().count();
    let len = input.chars.len();

    let mut positions: Vec<(usize, usize)> = Vec::new();
    if search.is_empty() {
        if all {
            for i in 0..=len {
                positions.push((i, i));
            }
        } else {
            positions.push((0, 0));
        }
    } else {
        let mut byte_cursor = 0usize;
        while byte_cursor <= s.len() {
            let Some(rel) = s[byte_cursor..].find(&search) else {
                break;
            };
            let b_start = byte_cursor + rel;
            let c_start = input.byte_offsets.binary_search(&b_start).unwrap_or(0);
            let c_end = c_start + search_chars;
            positions.push((c_start, c_end));
            if !all {
                break;
            }
            byte_cursor = b_start + search.len();
        }
    }
    if positions.is_empty() {
        return Ok(orig_val);
    }

    let mut out = String::with_capacity(s.len());
    let mut cursor = 0usize;
    for (m_start, m_end) in positions {
        out.push_str(input.slice(cursor, m_start));
        let rep = invoke_replacer_for_match(
            vm,
            repl_arg,
            repl_is_fn,
            &repl_str,
            orig_val,
            &input,
            None,
            m_start,
            m_end,
            &[],
        )?;
        out.push_str(&rep);
        cursor = m_end;
    }
    out.push_str(input.slice(cursor, len));
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn str_replace(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    str_replace_impl(vm, this, args, false)
}

fn str_replace_all(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    str_replace_impl(vm, this, args, true)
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

fn bool_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(b) = this.as_bool() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Boolean.prototype.toString requires that 'this' be a Boolean",
        ));
    };
    Ok(Value::from_str_id(vm.heap.alloc_str(if b { "true" } else { "false" })))
}

fn bool_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_bool() {
        Ok(this)
    } else {
        Err(throw_error_kind(
            vm,
            "TypeError",
            "Boolean.prototype.valueOf requires that 'this' be a Boolean",
        ))
    }
}

fn num_value_of(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.is_number() {
        Ok(this)
    } else {
        Err(throw_error_kind(
            vm,
            "TypeError",
            "Number.prototype.valueOf requires that 'this' be a Number",
        ))
    }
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
    if !this.is_number() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Number.prototype.toString requires that 'this' be a Number",
        ));
    }
    let radix = match args.first().copied() {
        Some(v) if !v.is_undefined() => {
            let f = vm.to_number(v);
            if !f.is_finite() {
                return Err(throw_error_kind(
                    vm,
                    "RangeError",
                    "toString() radix must be between 2 and 36",
                ));
            }
            let t = f.trunc();
            if !(2.0..=36.0).contains(&t) {
                return Err(throw_error_kind(
                    vm,
                    "RangeError",
                    "toString() radix must be between 2 and 36",
                ));
            }
            t as i32
        }
        _ => 10,
    };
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
    let r_f64 = radix as f64;
    let mut buf = Vec::new();
    let mut int_f = abs.trunc();
    if int_f == 0.0 {
        buf.push(b'0');
    } else if int_f <= (u64::MAX as f64) {
        let mut int_part = int_f as u64;
        while int_part > 0 {
            buf.push(DIGITS[(int_part % radix as u64) as usize]);
            int_part /= radix as u64;
        }
        buf.reverse();
    } else {
        while int_f >= 1.0 {
            let rem = (int_f % r_f64) as usize;
            buf.push(DIGITS[rem.min(35)]);
            int_f = (int_f / r_f64).floor();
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
        for _ in 0..52 {
            frac *= r_f64;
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
    if !this.is_number() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Number.prototype.toFixed requires that 'this' be a Number",
        ));
    }
    let n = this.as_number().unwrap();
    let digits = match args.first().copied() {
        Some(v) if !v.is_undefined() => {
            let f = vm.to_number(v);
            if f.is_nan() { 0.0 } else { f.trunc() }
        }
        _ => 0.0,
    };
    if !digits.is_finite() || digits < 0.0 || digits > 100.0 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "toFixed() digits argument must be between 0 and 100",
        ));
    }
    let s = if !n.is_finite() {
        crate::value::format_js_number(n)
    } else if n == 0.0 {
        let d = digits as usize;
        if d == 0 {
            "0".to_owned()
        } else {
            format!("0.{}", "0".repeat(d))
        }
    } else {
        format!("{:.*}", digits as usize, n)
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(s)))
}

fn normalize_rust_exp(raw: &str) -> String {
    if let Some(ep) = raw.find('e') {
        let (mant, exp_part) = raw.split_at(ep);
        let exp_s = &exp_part[1..];
        if exp_s.starts_with('-') || exp_s.starts_with('+') {
            raw.to_owned()
        } else {
            format!("{mant}e+{exp_s}")
        }
    } else {
        raw.to_owned()
    }
}

fn shortest_decimal_digits_and_exp(abs: f64) -> (String, i32) {
    let mut buf = ryu::Buffer::new();
    let s = buf.format_finite(abs);
    let (mant, base_exp) = if let Some(ep) = s.find('e') {
        (&s[..ep], s[ep + 1..].parse::<i32>().unwrap_or(0))
    } else {
        (s, 0)
    };
    let mut digits = String::with_capacity(mant.len());
    let mut dot_pos: Option<usize> = None;
    for ch in mant.chars() {
        if ch == '.' {
            dot_pos = Some(digits.len());
        } else {
            digits.push(ch);
        }
    }
    let int_digits = dot_pos.unwrap_or(digits.len()) as i32;
    let leading_zeros = digits.bytes().take_while(|&b| b == b'0').count();
    let trimmed = digits[leading_zeros..].trim_end_matches('0');
    if trimmed.is_empty() {
        return ("0".to_owned(), 0);
    }
    let exp = base_exp + int_digits - 1 - (leading_zeros as i32);
    (trimmed.to_owned(), exp)
}

fn num_to_exponential(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_number() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Number.prototype.toExponential requires that 'this' be a Number",
        ));
    }
    let x = this.as_number().unwrap();
    let frac_arg = args.first().copied().filter(|v| !v.is_undefined());
    let frac_num = frac_arg.map(|v| {
        let f = vm.to_number(v);
        if f.is_nan() { 0.0 } else { f.trunc() }
    });
    if !x.is_finite() {
        let s = crate::value::format_js_number(x);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }
    if let Some(f) = frac_num {
        if !f.is_finite() || f < 0.0 || f > 100.0 {
            return Err(throw_error_kind(
                vm,
                "RangeError",
                "toExponential() argument must be between 0 and 100",
            ));
        }
        let d = f as usize;
        let out = if x == 0.0 {
            if d == 0 {
                "0e+0".to_owned()
            } else {
                format!("0.{}e+0", "0".repeat(d))
            }
        } else {
            normalize_rust_exp(&format!("{x:.*e}", d))
        };
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let out = if x == 0.0 {
        "0e+0".to_owned()
    } else {
        let neg = x < 0.0;
        let (digits, exp) = shortest_decimal_digits_and_exp(x.abs());
        let mut s = String::new();
        if neg {
            s.push('-');
        }
        s.push_str(&digits[..1]);
        if digits.len() > 1 {
            s.push('.');
            s.push_str(&digits[1..]);
        }
        if exp >= 0 {
            let _ = std::fmt::Write::write_fmt(&mut s, format_args!("e+{exp}"));
        } else {
            let _ = std::fmt::Write::write_fmt(&mut s, format_args!("e{exp}"));
        }
        s
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn num_to_precision(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    if !this.is_number() {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Number.prototype.toPrecision requires that 'this' be a Number",
        ));
    }
    let x = this.as_number().unwrap();
    let Some(prec_arg) = args.first().copied().filter(|v| !v.is_undefined()) else {
        let s = crate::value::format_js_number(x);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    };
    let p_num = {
        let f = vm.to_number(prec_arg);
        if f.is_nan() { 0.0 } else { f.trunc() }
    };
    if !x.is_finite() {
        let s = crate::value::format_js_number(x);
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }
    if !p_num.is_finite() || p_num < 1.0 || p_num > 100.0 {
        return Err(throw_error_kind(
            vm,
            "RangeError",
            "toPrecision() argument must be between 1 and 100",
        ));
    }
    let p = p_num as usize;
    if x == 0.0 {
        let s = if p == 1 {
            "0".to_owned()
        } else {
            format!("0.{}", "0".repeat(p - 1))
        };
        return Ok(Value::from_str_id(vm.heap.alloc_string(s)));
    }
    let neg = x < 0.0;
    let abs = x.abs();
    let raw = format!("{abs:.*e}", p - 1);
    let ep = raw.find('e').unwrap();
    let mant = &raw[..ep];
    let e: i32 = raw[ep + 1..].parse().unwrap_or(0);
    let digits: String = mant.chars().filter(|&c| c != '.').collect();
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if e < -6 || e >= p as i32 {
        out.push_str(&digits[..1]);
        if p > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        if e >= 0 {
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("e+{e}"));
        } else {
            let _ = std::fmt::Write::write_fmt(&mut out, format_args!("e{e}"));
        }
    } else if e == (p as i32) - 1 {
        out.push_str(&digits);
    } else if e >= 0 {
        let split = (e as usize) + 1;
        out.push_str(&digits[..split]);
        out.push('.');
        out.push_str(&digits[split..]);
    } else {
        out.push_str("0.");
        for _ in 0..((-e - 1) as usize) {
            out.push('0');
        }
        out.push_str(&digits);
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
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
    // Exact ECMA-262 Math.round: rounds half toward +Infinity, preserves -0 for [-0.5, -0].
    let r = if !x.is_finite() || x == 0.0 || x.abs() >= 4503599627370496.0 {
        x
    } else if x < 0.0 && x >= -0.5 {
        -0.0
    } else if x > 0.0 && x < 0.5 {
        0.0
    } else if x > 0.0 {
        let f = x.floor();
        if x - f >= 0.5 { f + 1.0 } else { f }
    } else {
        let c = x.ceil();
        let res = if c - x > 0.5 { c - 1.0 } else { c };
        if res == 0.0 { -0.0 } else { res }
    };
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
    let r = if b.is_nan() {
        f64::NAN
    } else if b == 0.0 {
        1.0
    } else if a.abs() == 1.0 && b.is_infinite() {
        f64::NAN
    } else {
        a.powf(b)
    };
    Ok(Value::from_number(r))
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
fn f64_to_f16_round(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let bits = x.to_bits();
    let sign = (bits >> 63) & 1;
    let mut exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let frac = bits & ((1u64 << 52) - 1);
    let sig = (1u64 << 52) | frac;

    if exp > 15 {
        return if sign != 0 { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    if exp < -25 {
        return if sign != 0 { -0.0 } else { 0.0 };
    }
    if exp >= -14 {
        let mut q = sig >> 42;
        let rem = sig & ((1u64 << 42) - 1);
        let half = 1u64 << 41;
        if rem > half || (rem == half && (q & 1) == 1) {
            q += 1;
            if q == 2048 {
                q = 1024;
                exp += 1;
                if exp > 15 {
                    return if sign != 0 { f64::NEG_INFINITY } else { f64::INFINITY };
                }
            }
        }
        let out_bits = (sign << 63) | (((exp + 1023) as u64) << 52) | ((q & 0x3FF) << 42);
        return f64::from_bits(out_bits);
    }
    // Binary16 subnormal range: exp in -25..=-15
    let shift = (28 - exp) as u32;
    let mut q = sig >> shift;
    let half = 1u64 << (shift - 1);
    let rem = sig & ((1u64 << shift) - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q += 1;
    }
    if q == 0 {
        return if sign != 0 { -0.0 } else { 0.0 };
    }
    let mag = (q as f64) * f64::from_bits(((1023 - 24) as u64) << 52);
    if sign != 0 { -mag } else { mag }
}
fn math_f16round(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let x = vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED));
    Ok(Value::from_f64(f64_to_f16_round(x)))
}
fn math_log1p(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).ln_1p()))
}
fn math_expm1(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).exp_m1()))
}
fn math_asinh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).asinh()))
}
fn math_acosh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).acosh()))
}
fn math_atanh(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_f64(vm.to_number(args.first().copied().unwrap_or(Value::UNDEFINED)).atanh()))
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
    Ok(throw_error_kind(vm, name, msg))
}

fn error_is_error(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let ok = args
        .first()
        .and_then(|v| v.as_obj_id())
        .is_some_and(|oid| vm.heap.objects[oid as usize].kind == ObjKind::Error);
    Ok(Value::from_bool(ok))
}

fn error_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "Error.prototype.toString requires that 'this' be an Object",
        ));
    };
    let name = match vm.heap.get_prop_chain(oid, atoms::NAME) {
        Some((v, _, _)) if !v.is_undefined() => vm.val_to_rust_string(v),
        _ => "Error".to_owned(),
    };
    let msg = match vm.heap.get_prop_chain(oid, atoms::MESSAGE) {
        Some((v, _, _)) if !v.is_undefined() => vm.val_to_rust_string(v),
        _ => String::new(),
    };
    let out = if name.is_empty() {
        msg
    } else if msg.is_empty() {
        name
    } else {
        format!("{name}: {msg}")
    };
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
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
fn uri_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "URIError", args)
}
fn eval_error_ctor(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    make_error(vm, "EvalError", args)
}

// ---------- Backtracking NFA RegExp Engine (Zero External Dependencies) ----------

mod regexp_engine {
    const MAX_BACKTRACK_STEPS: usize = 1_000_000;

    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct RegExpFlags {
        pub has_indices: bool, // d
        pub global: bool,      // g
        pub ignore_case: bool, // i
        pub multiline: bool,   // m
        pub dot_all: bool,     // s
        pub unicode: bool,     // u
        pub unicode_sets: bool,// v
        pub sticky: bool,      // y
    }

    impl RegExpFlags {
        pub fn parse(s: &str) -> Result<Self, String> {
            let mut f = Self::default();
            for ch in s.chars() {
                match ch {
                    'd' => {
                        if f.has_indices {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.has_indices = true;
                    }
                    'g' => {
                        if f.global {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.global = true;
                    }
                    'i' => {
                        if f.ignore_case {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.ignore_case = true;
                    }
                    'm' => {
                        if f.multiline {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.multiline = true;
                    }
                    's' => {
                        if f.dot_all {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.dot_all = true;
                    }
                    'u' => {
                        if f.unicode {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.unicode = true;
                    }
                    'v' => {
                        if f.unicode_sets {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.unicode_sets = true;
                    }
                    'y' => {
                        if f.sticky {
                            return Err(format!("Duplicate regular expression flag '{ch}'"));
                        }
                        f.sticky = true;
                    }
                    _ => return Err(format!("Invalid regular expression flag '{ch}'")),
                }
            }
            if f.unicode && f.unicode_sets {
                return Err("Invalid regular expression flags: cannot combine 'u' and 'v'".into());
            }
            Ok(f)
        }

        pub fn canonical(&self) -> String {
            let mut s = String::with_capacity(8);
            if self.has_indices { s.push('d'); }
            if self.global { s.push('g'); }
            if self.ignore_case { s.push('i'); }
            if self.multiline { s.push('m'); }
            if self.dot_all { s.push('s'); }
            if self.unicode { s.push('u'); }
            if self.unicode_sets { s.push('v'); }
            if self.sticky { s.push('y'); }
            s
        }
    }

    pub fn escape_regexp_pattern(pat: &str) -> String {
        if pat.is_empty() {
            return "(?:)".to_owned();
        }
        let mut out = String::with_capacity(pat.len() + 4);
        let mut in_class = false;
        let mut escaped = false;
        for ch in pat.chars() {
            if escaped {
                match ch {
                    '\n' => out.push('n'),
                    '\r' => out.push('r'),
                    '\u{2028}' => out.push_str("u2028"),
                    '\u{2029}' => out.push_str("u2029"),
                    _ => out.push(ch),
                }
                escaped = false;
                continue;
            }
            match ch {
                '\\' => {
                    out.push('\\');
                    escaped = true;
                }
                '[' => {
                    in_class = true;
                    out.push('[');
                }
                ']' => {
                    in_class = false;
                    out.push(']');
                }
                '/' if !in_class => {
                    out.push_str("\\/");
                }
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\u{2028}' => out.push_str("\\u2028"),
                '\u{2029}' => out.push_str("\\u2029"),
                _ => out.push(ch),
            }
        }
        out
    }

    pub struct InputText<'a> {
        pub src: &'a str,
        pub chars: Vec<char>,
        pub byte_offsets: Vec<usize>,
        pub utf16_offsets: Vec<usize>,
    }

    impl<'a> InputText<'a> {
        pub fn new(src: &'a str) -> Self {
            let cap = src.len();
            let mut chars = Vec::with_capacity(cap);
            let mut byte_offsets = Vec::with_capacity(cap + 1);
            let mut utf16_offsets = Vec::with_capacity(cap + 1);
            let mut u16_pos = 0usize;
            for (b_idx, ch) in src.char_indices() {
                chars.push(ch);
                byte_offsets.push(b_idx);
                utf16_offsets.push(u16_pos);
                u16_pos += ch.len_utf16();
            }
            byte_offsets.push(src.len());
            utf16_offsets.push(u16_pos);
            Self {
                src,
                chars,
                byte_offsets,
                utf16_offsets,
            }
        }

        #[inline]
        pub fn utf16_len(&self) -> usize {
            *self.utf16_offsets.last().unwrap()
        }

        #[inline]
        pub fn utf16_to_char_pos(&self, u16_pos: usize) -> Option<usize> {
            let total = self.utf16_len();
            if u16_pos > total {
                return None;
            }
            if self.src.is_ascii() {
                return Some(u16_pos);
            }
            match self.utf16_offsets.binary_search(&u16_pos) {
                Ok(idx) => Some(idx),
                Err(idx) => Some(idx.min(self.chars.len())),
            }
        }

        #[inline]
        pub fn slice(&self, c_start: usize, c_end: usize) -> &'a str {
            &self.src[self.byte_offsets[c_start]..self.byte_offsets[c_end]]
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum ClassItem {
        Single(char),
        Range(char, char),
        Digit(bool), // true = \d, false = \D
        Word(bool),  // true = \w, false = \W
        Space(bool), // true = \s, false = \S
    }

    #[derive(Clone, Debug)]
    struct CharClassData {
        negated: bool,
        items: Vec<ClassItem>,
    }

    #[derive(Clone, Debug)]
    enum Node {
        Empty,
        Seq(Vec<Node>),
        Alt(Vec<Node>),
        Char(char),
        Dot,
        AnchorStart,
        AnchorEnd,
        WordBoundary(bool), // true = \B (negated), false = \b
        CharClass(CharClassData),
        BuiltinClass(ClassItem),
        Group {
            index: Option<usize>, // 1-based capturing group index
            body: Box<Node>,
        },
        DecimalEscape(u32, String),
        NamedBackref(String),
        Backref(usize), // 1-based capture group index
        Lookaround {
            positive: bool,
            lookbehind: bool,
            body: Box<Node>,
        },
        Repeat {
            body: Box<Node>,
            min: usize,
            max: Option<usize>,
            greedy: bool,
            first_cap: usize, // 0-based inclusive
            last_cap: usize,  // 0-based exclusive
        },
    }

    #[inline]
    fn is_line_terminator(c: char) -> bool {
        matches!(c, '\n' | '\r' | '\u{2028}' | '\u{2029}')
    }

    #[inline]
    fn is_word_char(c: char) -> bool {
        c.is_ascii_alphanumeric() || c == '_'
    }

    #[inline]
    fn is_js_whitespace(c: char) -> bool {
        matches!(
            c,
            '\t' | '\n' | '\x0B' | '\x0C' | '\r' | ' ' | '\u{00A0}' | '\u{FEFF}' | '\u{2028}' | '\u{2029}'
        ) || c.is_whitespace()
    }

    #[inline]
    fn chars_eq(a: char, b: char, ignore_case: bool) -> bool {
        if !ignore_case {
            return a == b;
        }
        if a.is_ascii() && b.is_ascii() {
            return a.eq_ignore_ascii_case(&b);
        }
        a == b || a.to_lowercase().eq(b.to_lowercase()) || a.to_uppercase().eq(b.to_uppercase())
    }

    #[inline]
    fn match_class_item(item: ClassItem, ch: char, ignore_case: bool) -> bool {
        match item {
            ClassItem::Single(c) => chars_eq(ch, c, ignore_case),
            ClassItem::Range(lo, hi) => {
                if ch >= lo && ch <= hi {
                    return true;
                }
                if ignore_case {
                    if ch.is_ascii() {
                        let l = ch.to_ascii_lowercase();
                        let u = ch.to_ascii_uppercase();
                        return (l >= lo && l <= hi) || (u >= lo && u <= hi);
                    }
                    let l = ch.to_lowercase().next().unwrap_or(ch);
                    let u = ch.to_uppercase().next().unwrap_or(ch);
                    return (l >= lo && l <= hi) || (u >= lo && u <= hi);
                }
                false
            }
            ClassItem::Digit(pos) => ch.is_ascii_digit() == pos,
            ClassItem::Word(pos) => is_word_char(ch) == pos,
            ClassItem::Space(pos) => is_js_whitespace(ch) == pos,
        }
    }

    impl CharClassData {
        #[inline]
        fn matches(&self, ch: char, ignore_case: bool) -> bool {
            let mut hit = false;
            for &it in &self.items {
                if match_class_item(it, ch, ignore_case) {
                    hit = true;
                    break;
                }
            }
            if self.negated { !hit } else { hit }
        }
    }

    struct RxParser {
        chars: Vec<char>,
        pos: usize,
        flags: RegExpFlags,
        capture_count: usize,
        group_names: Vec<Option<String>>,
    }

    impl RxParser {
        fn new(pattern: &str, flags: RegExpFlags) -> Self {
            Self {
                chars: pattern.chars().collect(),
                pos: 0,
                flags,
                capture_count: 0,
                group_names: Vec::new(),
            }
        }

        #[inline]
        fn peek(&self) -> Option<char> {
            self.chars.get(self.pos).copied()
        }

        #[inline]
        fn bump(&mut self) -> Option<char> {
            let c = self.chars.get(self.pos).copied()?;
            self.pos += 1;
            Some(c)
        }

        fn parse(mut self) -> Result<(Node, usize, Vec<Option<String>>), String> {
            let ast = self.parse_disjunction()?;
            if let Some(ch) = self.peek() {
                return Err(format!("Unexpected character '{ch}' in regular expression"));
            }
            let total_caps = self.capture_count;
            let names = self.group_names;
            let finalized = finalize_node(ast, total_caps, &names, self.flags)?;
            Ok((finalized, total_caps, names))
        }

        fn parse_disjunction(&mut self) -> Result<Node, String> {
            let first = self.parse_alternative()?;
            if self.peek() != Some('|') {
                return Ok(first);
            }
            let mut alts = vec![first];
            while self.peek() == Some('|') {
                self.pos += 1;
                alts.push(self.parse_alternative()?);
            }
            Ok(Node::Alt(alts))
        }

        fn parse_alternative(&mut self) -> Result<Node, String> {
            let mut items = Vec::new();
            while let Some(ch) = self.peek() {
                if ch == '|' || ch == ')' {
                    break;
                }
                items.push(self.parse_term()?);
            }
            match items.len() {
                0 => Ok(Node::Empty),
                1 => Ok(items.pop().unwrap()),
                _ => Ok(Node::Seq(items)),
            }
        }

        fn parse_term(&mut self) -> Result<Node, String> {
            let first_cap = self.capture_count;
            let (node, quantifiable) = self.parse_atom_or_assertion()?;
            let last_cap = self.capture_count;
            if let Some((min, max, greedy)) = self.try_parse_quantifier()? {
                if !quantifiable {
                    return Err("Nothing to repeat in regular expression".into());
                }
                return Ok(Node::Repeat {
                    body: Box::new(node),
                    min,
                    max,
                    greedy,
                    first_cap,
                    last_cap,
                });
            }
            Ok(node)
        }

        fn parse_atom_or_assertion(&mut self) -> Result<(Node, bool), String> {
            let ch = self.bump().ok_or_else(|| "Unexpected end of regular expression".to_owned())?;
            match ch {
                '^' => Ok((Node::AnchorStart, false)),
                '$' => Ok((Node::AnchorEnd, false)),
                '.' => Ok((Node::Dot, true)),
                '*' | '+' | '?' => Err(format!("Nothing to repeat before '{ch}'")),
                '{' => {
                    // Check if lone `{n,m}` at start of term -> error; otherwise literal `{` in non-u mode
                    self.pos -= 1;
                    if self.try_parse_quantifier()?.is_some() {
                        return Err("Nothing to repeat before '{'".into());
                    }
                    self.pos += 1;
                    if self.flags.unicode {
                        return Err("Lone quantifier bracket '{'".into());
                    }
                    Ok((Node::Char('{'), true))
                }
                '}' | ']' => {
                    if self.flags.unicode {
                        return Err(format!("Lone bracket '{ch}' in unicode RegExp"));
                    }
                    Ok((Node::Char(ch), true))
                }
                '[' => {
                    let cc = self.parse_char_class()?;
                    Ok((Node::CharClass(cc), true))
                }
                '(' => self.parse_group(),
                '\\' => self.parse_escape(),
                _ => Ok((Node::Char(ch), true)),
            }
        }

        fn parse_group(&mut self) -> Result<(Node, bool), String> {
            let (node, quantifiable) = if self.peek() == Some('?') {
                self.pos += 1;
                match self.bump() {
                    Some(':') => {
                        let body = self.parse_disjunction()?;
                        (Node::Group { index: None, body: Box::new(body) }, true)
                    }
                    Some('=') => {
                        let body = self.parse_disjunction()?;
                        (
                            Node::Lookaround {
                                positive: true,
                                lookbehind: false,
                                body: Box::new(body),
                            },
                            !self.flags.unicode,
                        )
                    }
                    Some('!') => {
                        let body = self.parse_disjunction()?;
                        (
                            Node::Lookaround {
                                positive: false,
                                lookbehind: false,
                                body: Box::new(body),
                            },
                            !self.flags.unicode,
                        )
                    }
                    Some('<') => match self.peek() {
                        Some('=') => {
                            self.pos += 1;
                            let body = self.parse_disjunction()?;
                            (
                                Node::Lookaround {
                                    positive: true,
                                    lookbehind: true,
                                    body: Box::new(body),
                                },
                                false,
                            )
                        }
                        Some('!') => {
                            self.pos += 1;
                            let body = self.parse_disjunction()?;
                            (
                                Node::Lookaround {
                                    positive: false,
                                    lookbehind: true,
                                    body: Box::new(body),
                                },
                                false,
                            )
                        }
                        _ => {
                            // Named capturing group `(?<name>...)`
                            let mut name = String::new();
                            while let Some(c) = self.bump() {
                                if c == '>' {
                                    break;
                                }
                                name.push(c);
                            }
                            if name.is_empty() {
                                return Err("Invalid capture group name".into());
                            }
                            if self.group_names.iter().any(|n| n.as_deref() == Some(name.as_str())) {
                                return Err(format!("Duplicate capture group name '{name}'"));
                            }
                            self.capture_count += 1;
                            let idx = self.capture_count;
                            self.group_names.push(Some(name));
                            let body = self.parse_disjunction()?;
                            (Node::Group { index: Some(idx), body: Box::new(body) }, true)
                        }
                    },
                    _ => return Err("Invalid group in regular expression".into()),
                }
            } else {
                self.capture_count += 1;
                let idx = self.capture_count;
                self.group_names.push(None);
                let body = self.parse_disjunction()?;
                (Node::Group { index: Some(idx), body: Box::new(body) }, true)
            };
            if self.bump() != Some(')') {
                return Err("Unterminated group in regular expression".into());
            }
            Ok((node, quantifiable))
        }

        fn try_parse_quantifier(&mut self) -> Result<Option<(usize, Option<usize>, bool)>, String> {
            let Some(ch) = self.peek() else {
                return Ok(None);
            };
            let (min, max) = match ch {
                '*' => {
                    self.pos += 1;
                    (0usize, None)
                }
                '+' => {
                    self.pos += 1;
                    (1usize, None)
                }
                '?' => {
                    self.pos += 1;
                    (0usize, Some(1))
                }
                '{' => {
                    let saved = self.pos;
                    self.pos += 1;
                    let n_start = self.pos;
                    while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        self.pos += 1;
                    }
                    if self.pos == n_start {
                        self.pos = saved;
                        return Ok(None);
                    }
                    let n_str: String = self.chars[n_start..self.pos].iter().collect();
                    let min_val = n_str.parse::<usize>().unwrap_or(usize::MAX);
                    match self.peek() {
                        Some('}') => {
                            self.pos += 1;
                            (min_val, Some(min_val))
                        }
                        Some(',') => {
                            self.pos += 1;
                            if self.peek() == Some('}') {
                                self.pos += 1;
                                (min_val, None)
                            } else {
                                let m_start = self.pos;
                                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                                    self.pos += 1;
                                }
                                if self.pos == m_start || self.peek() != Some('}') {
                                    self.pos = saved;
                                    return Ok(None);
                                }
                                let m_str: String = self.chars[m_start..self.pos].iter().collect();
                                let max_val = m_str.parse::<usize>().unwrap_or(usize::MAX);
                                self.pos += 1; // consume '}'
                                if max_val < min_val {
                                    return Err("Numbers out of order in {} quantifier".into());
                                }
                                (min_val, Some(max_val))
                            }
                        }
                        _ => {
                            self.pos = saved;
                            return Ok(None);
                        }
                    }
                }
                _ => return Ok(None),
            };
            let greedy = if self.peek() == Some('?') {
                self.pos += 1;
                false
            } else {
                true
            };
            Ok(Some((min, max, greedy)))
        }

        fn parse_hex(&mut self, count: usize) -> Option<u32> {
            if self.pos + count > self.chars.len() {
                return None;
            }
            let mut v = 0u32;
            for i in 0..count {
                let d = self.chars[self.pos + i].to_digit(16)?;
                v = (v << 4) | d;
            }
            self.pos += count;
            Some(v)
        }

        fn parse_unicode_escape(&mut self) -> Result<Option<char>, String> {
            if self.peek() == Some('{') {
                let saved = self.pos;
                self.pos += 1;
                let h_start = self.pos;
                while self.peek().is_some_and(|c| c != '}') {
                    self.pos += 1;
                }
                if self.peek() != Some('}') || self.pos == h_start {
                    if self.flags.unicode {
                        return Err("Invalid unicode escape in regular expression".into());
                    }
                    self.pos = saved;
                    return Ok(None);
                }
                let hex: String = self.chars[h_start..self.pos].iter().collect();
                self.pos += 1;
                match u32::from_str_radix(&hex, 16) {
                    Ok(cp) if cp <= 0x10_FFFF => {
                        Ok(Some(char::from_u32(cp).unwrap_or('\u{FFFD}')))
                    }
                    _ => {
                        if self.flags.unicode {
                            Err("Invalid unicode escape in regular expression".into())
                        } else {
                            self.pos = saved;
                            Ok(None)
                        }
                    }
                }
            } else {
                let saved = self.pos;
                if let Some(code) = self.parse_hex(4) {
                    // Handle surrogate pair `\uD800..\uDBFF\uDC00..\uDFFF`
                    if (0xD800..=0xDBFF).contains(&code)
                        && self.pos + 2 <= self.chars.len()
                        && self.chars[self.pos] == '\\'
                        && self.chars[self.pos + 1] == 'u'
                    {
                        let s2 = self.pos;
                        self.pos += 2;
                        if let Some(low) = self.parse_hex(4) {
                            if (0xDC00..=0xDFFF).contains(&low) {
                                let cp = 0x10000 + (((code - 0xD800) << 10) | (low - 0xDC00));
                                return Ok(Some(char::from_u32(cp).unwrap_or('\u{FFFD}')));
                            }
                        }
                        self.pos = s2;
                    }
                    Ok(Some(char::from_u32(code).unwrap_or('\u{FFFD}')))
                } else {
                    self.pos = saved;
                    if self.flags.unicode {
                        Err("Invalid unicode escape in regular expression".into())
                    } else {
                        Ok(None)
                    }
                }
            }
        }

        fn parse_escape(&mut self) -> Result<(Node, bool), String> {
            let ch = self.bump().ok_or_else(|| "\\ at end of pattern".to_owned())?;
            match ch {
                'b' => Ok((Node::WordBoundary(false), false)),
                'B' => Ok((Node::WordBoundary(true), false)),
                'd' => Ok((Node::BuiltinClass(ClassItem::Digit(true)), true)),
                'D' => Ok((Node::BuiltinClass(ClassItem::Digit(false)), true)),
                'w' => Ok((Node::BuiltinClass(ClassItem::Word(true)), true)),
                'W' => Ok((Node::BuiltinClass(ClassItem::Word(false)), true)),
                's' => Ok((Node::BuiltinClass(ClassItem::Space(true)), true)),
                'S' => Ok((Node::BuiltinClass(ClassItem::Space(false)), true)),
                'n' => Ok((Node::Char('\n'), true)),
                'r' => Ok((Node::Char('\r'), true)),
                't' => Ok((Node::Char('\t'), true)),
                'f' => Ok((Node::Char('\x0C'), true)),
                'v' => Ok((Node::Char('\x0B'), true)),
                '0' => {
                    if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        if self.flags.unicode {
                            return Err("Invalid decimal escape in unicode RegExp".into());
                        }
                        // Legacy octal escape starting with \0
                        let mut val = 0u32;
                        for _ in 0..2 {
                            if let Some(d) = self.peek().and_then(|c| c.to_digit(8)) {
                                val = val * 8 + d;
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                        Ok((Node::Char(char::from_u32(val).unwrap_or('\0')), true))
                    } else {
                        Ok((Node::Char('\0'), true))
                    }
                }
                '1'..='9' => {
                    let mut digits = String::new();
                    digits.push(ch);
                    while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        digits.push(self.bump().unwrap());
                    }
                    let n = digits.parse::<u32>().unwrap_or(u32::MAX);
                    Ok((Node::DecimalEscape(n, digits), true))
                }
                'k' if self.peek() == Some('<') => {
                    let saved = self.pos;
                    self.pos += 1;
                    let mut name = String::new();
                    let mut closed = false;
                    while let Some(c) = self.bump() {
                        if c == '>' {
                            closed = true;
                            break;
                        }
                        name.push(c);
                    }
                    if closed && !name.is_empty() {
                        Ok((Node::NamedBackref(name), true))
                    } else {
                        self.pos = saved;
                        if self.flags.unicode {
                            Err("Invalid named backreference".into())
                        } else {
                            Ok((Node::Char('k'), true))
                        }
                    }
                }
                'c' => {
                    if let Some(c) = self.peek().filter(|c| c.is_ascii_alphabetic()) {
                        self.pos += 1;
                        let code = (c as u32) % 32;
                        Ok((Node::Char(char::from_u32(code).unwrap_or('\0')), true))
                    } else if self.flags.unicode {
                        Err("Invalid control escape".into())
                    } else {
                        Ok((Node::Char('c'), true))
                    }
                }
                'x' => {
                    if let Some(code) = self.parse_hex(2) {
                        Ok((Node::Char(char::from_u32(code).unwrap_or('\u{FFFD}')), true))
                    } else if self.flags.unicode {
                        Err("Invalid hex escape in regular expression".into())
                    } else {
                        Ok((Node::Char('x'), true))
                    }
                }
                'u' => {
                    if let Some(c) = self.parse_unicode_escape()? {
                        Ok((Node::Char(c), true))
                    } else {
                        Ok((Node::Char('u'), true))
                    }
                }
                other => Ok((Node::Char(other), true)),
            }
        }

        fn parse_class_atom(&mut self) -> Result<ClassItem, String> {
            let ch = self.bump().ok_or_else(|| "Unterminated character class".to_owned())?;
            if ch != '\\' {
                return Ok(ClassItem::Single(ch));
            }
            let esc = self.bump().ok_or_else(|| "Unterminated character class".to_owned())?;
            match esc {
                'd' => Ok(ClassItem::Digit(true)),
                'D' => Ok(ClassItem::Digit(false)),
                'w' => Ok(ClassItem::Word(true)),
                'W' => Ok(ClassItem::Word(false)),
                's' => Ok(ClassItem::Space(true)),
                'S' => Ok(ClassItem::Space(false)),
                'b' => Ok(ClassItem::Single('\x08')), // Backspace inside [...]!
                'n' => Ok(ClassItem::Single('\n')),
                'r' => Ok(ClassItem::Single('\r')),
                't' => Ok(ClassItem::Single('\t')),
                'f' => Ok(ClassItem::Single('\x0C')),
                'v' => Ok(ClassItem::Single('\x0B')),
                '0' => {
                    if self.peek().is_some_and(|c| c.is_ascii_digit()) {
                        if self.flags.unicode {
                            return Err("Invalid escape in character class".into());
                        }
                        let mut val = 0u32;
                        for _ in 0..2 {
                            if let Some(d) = self.peek().and_then(|c| c.to_digit(8)) {
                                val = val * 8 + d;
                                self.pos += 1;
                            } else {
                                break;
                            }
                        }
                        Ok(ClassItem::Single(char::from_u32(val).unwrap_or('\0')))
                    } else {
                        Ok(ClassItem::Single('\0'))
                    }
                }
                'c' => {
                    if let Some(c) = self.peek().filter(|c| c.is_ascii_alphabetic()) {
                        self.pos += 1;
                        Ok(ClassItem::Single(char::from_u32((c as u32) % 32).unwrap_or('\0')))
                    } else if self.flags.unicode {
                        Err("Invalid control escape in character class".into())
                    } else {
                        Ok(ClassItem::Single('c'))
                    }
                }
                'x' => {
                    if let Some(code) = self.parse_hex(2) {
                        Ok(ClassItem::Single(char::from_u32(code).unwrap_or('\u{FFFD}')))
                    } else if self.flags.unicode {
                        Err("Invalid hex escape in character class".into())
                    } else {
                        Ok(ClassItem::Single('x'))
                    }
                }
                'u' => {
                    if let Some(c) = self.parse_unicode_escape()? {
                        Ok(ClassItem::Single(c))
                    } else {
                        Ok(ClassItem::Single('u'))
                    }
                }
                other => Ok(ClassItem::Single(other)),
            }
        }

        fn parse_char_class(&mut self) -> Result<CharClassData, String> {
            let negated = if self.peek() == Some('^') {
                self.pos += 1;
                true
            } else {
                false
            };
            let mut items = Vec::new();
            while let Some(ch) = self.peek() {
                if ch == ']' {
                    self.pos += 1;
                    return Ok(CharClassData { negated, items });
                }
                let first = self.parse_class_atom()?;
                if self.peek() == Some('-') && self.chars.get(self.pos + 1).copied() != Some(']') {
                    self.pos += 1; // consume '-'
                    let second = self.parse_class_atom()?;
                    match (first, second) {
                        (ClassItem::Single(lo), ClassItem::Single(hi)) => {
                            if lo > hi {
                                return Err("Range out of order in character class".into());
                            }
                            items.push(ClassItem::Range(lo, hi));
                        }
                        _ => {
                            if self.flags.unicode {
                                return Err("Invalid character class range".into());
                            }
                            items.push(first);
                            items.push(ClassItem::Single('-'));
                            items.push(second);
                        }
                    }
                } else {
                    items.push(first);
                }
            }
            Err("Unterminated character class".into())
        }
    }

    fn finalize_node(
        node: Node,
        total_caps: usize,
        group_names: &[Option<String>],
        flags: RegExpFlags,
    ) -> Result<Node, String> {
        match node {
            Node::Seq(xs) => {
                let mut out = Vec::with_capacity(xs.len());
                for x in xs {
                    out.push(finalize_node(x, total_caps, group_names, flags)?);
                }
                Ok(Node::Seq(out))
            }
            Node::Alt(xs) => {
                let mut out = Vec::with_capacity(xs.len());
                for x in xs {
                    out.push(finalize_node(x, total_caps, group_names, flags)?);
                }
                Ok(Node::Alt(out))
            }
            Node::Group { index, body } => Ok(Node::Group {
                index,
                body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
            }),
            Node::Lookaround {
                positive,
                lookbehind,
                body,
            } => Ok(Node::Lookaround {
                positive,
                lookbehind,
                body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
            }),
            Node::Repeat {
                body,
                min,
                max,
                greedy,
                first_cap,
                last_cap,
            } => Ok(Node::Repeat {
                body: Box::new(finalize_node(*body, total_caps, group_names, flags)?),
                min,
                max,
                greedy,
                first_cap,
                last_cap,
            }),
            Node::DecimalEscape(n, digits) => {
                if n >= 1 && (n as usize) <= total_caps {
                    Ok(Node::Backref(n as usize))
                } else if flags.unicode {
                    Err(format!("Invalid decimal escape '\\{digits}'"))
                } else {
                    // Legacy octal fallback in non-unicode mode
                    let bytes = digits.as_bytes();
                    let mut val = 0u32;
                    let mut consumed = 0usize;
                    for &b in bytes {
                        if (b'0'..=b'7').contains(&b) && val * 8 + (b - b'0') as u32 <= 255 {
                            val = val * 8 + (b - b'0') as u32;
                            consumed += 1;
                        } else {
                            break;
                        }
                    }
                    if consumed == 0 {
                        let mut seq: Vec<Node> = digits.chars().map(Node::Char).collect();
                        return Ok(if seq.len() == 1 { seq.pop().unwrap() } else { Node::Seq(seq) });
                    }
                    let mut seq = vec![Node::Char(char::from_u32(val).unwrap_or('\0'))];
                    for ch in digits[consumed..].chars() {
                        seq.push(Node::Char(ch));
                    }
                    Ok(if seq.len() == 1 { seq.pop().unwrap() } else { Node::Seq(seq) })
                }
            }
            Node::NamedBackref(name) => {
                if let Some(pos) = group_names.iter().position(|n| n.as_deref() == Some(name.as_str())) {
                    Ok(Node::Backref(pos + 1))
                } else {
                    Err(format!("Invalid named capture referenced '\\k<{name}>'"))
                }
            }
            other => Ok(other),
        }
    }

    #[derive(Clone, Debug)]
    enum RxInst {
        Char(char),
        Dot,
        Class(usize),
        BuiltinClass(ClassItem),
        AnchorStart,
        AnchorEnd,
        WordBoundary(bool),
        Backref(usize),
        SaveStart(usize),
        SaveEnd(usize),
        Split(usize, usize),
        Jump(usize),
        LoopInit(usize),
        LoopHead {
            slot: usize,
            min: usize,
            max: Option<usize>,
            greedy: bool,
            body_pc: usize,
            after_pc: usize,
        },
        LoopEnter {
            slot: usize,
            min: usize,
            first_cap: usize,
            last_cap: usize,
        },
        LoopTail {
            slot: usize,
            head_pc: usize,
        },
        Lookahead {
            positive: bool,
            sub_pc: usize,
            after_pc: usize,
        },
        Lookbehind {
            positive: bool,
            sub_pc: usize,
            after_pc: usize,
        },
        Match,
    }

    #[derive(Clone, Copy, Debug)]
    struct LoopState {
        count: usize,
        start_pos: usize,
    }

    pub struct RxMatch {
        pub start: usize,
        pub end: usize,
        pub captures: Vec<Option<(usize, usize)>>,
    }

    pub struct CompiledRegex {
        pub flags: RegExpFlags,
        pub num_captures: usize,
        pub group_names: Vec<Option<String>>,
        code: Vec<RxInst>,
        classes: Vec<CharClassData>,
        num_loops: usize,
    }

    impl CompiledRegex {
        pub fn compile(pattern: &str, flags_str: &str) -> Result<Self, String> {
            let flags = RegExpFlags::parse(flags_str)?;
            let (ast, num_captures, group_names) = RxParser::new(pattern, flags).parse()?;
            let mut compiler = RxCompiler {
                code: Vec::new(),
                classes: Vec::new(),
                num_loops: 0,
            };
            compiler.emit_node(&ast);
            compiler.code.push(RxInst::Match);
            Ok(Self {
                flags,
                num_captures,
                group_names,
                code: compiler.code,
                classes: compiler.classes,
                num_loops: compiler.num_loops,
            })
        }

        pub fn has_named_groups(&self) -> bool {
            self.group_names.iter().any(|n| n.is_some())
        }

        pub fn find_from(
            &self,
            input: &InputText<'_>,
            start_pos: usize,
            sticky: bool,
        ) -> Option<RxMatch> {
            let mut steps = 0usize;
            if sticky {
                return self.exec_at_with_steps(input, start_pos, &mut steps);
            }
            let len = input.chars.len();
            for pos in start_pos..=len {
                if steps >= MAX_BACKTRACK_STEPS {
                    return None;
                }
                if let Some(m) = self.exec_at_with_steps(input, pos, &mut steps) {
                    return Some(m);
                }
            }
            None
        }

        fn exec_at_with_steps(
            &self,
            input: &InputText<'_>,
            start_pos: usize,
            steps: &mut usize,
        ) -> Option<RxMatch> {
            let init_caps = vec![None; self.num_captures];
            let (end_pos, caps) =
                self.run_vm(input, 0, start_pos, None, init_caps, steps)?;
            Some(RxMatch {
                start: start_pos,
                end: end_pos,
                captures: caps,
            })
        }

        fn run_vm(
            &self,
            input: &InputText<'_>,
            start_pc: usize,
            start_pos: usize,
            required_end: Option<usize>,
            mut caps: Vec<Option<(usize, usize)>>,
            steps: &mut usize,
        ) -> Option<(usize, Vec<Option<(usize, usize)>>)> {
            struct Frame {
                pc: usize,
                pos: usize,
                caps: Vec<Option<(usize, usize)>>,
                loops: Vec<LoopState>,
            }

            let chars = &input.chars;
            let len = chars.len();
            let ic = self.flags.ignore_case;
            let ml = self.flags.multiline;
            let dot_all = self.flags.dot_all;

            let mut pc = start_pc;
            let mut pos = start_pos;
            let mut loops = vec![
                LoopState {
                    count: 0,
                    start_pos: usize::MAX,
                };
                self.num_loops
            ];
            let mut stack: Vec<Frame> = Vec::new();

            loop {
                *steps += 1;
                if *steps > MAX_BACKTRACK_STEPS {
                    return None;
                }

                let failed = match &self.code[pc] {
                    RxInst::Char(c) => {
                        if pos < len && chars_eq(chars[pos], *c, ic) {
                            pos += 1;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::Dot => {
                        if pos < len && (dot_all || !is_line_terminator(chars[pos])) {
                            pos += 1;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::Class(cid) => {
                        if pos < len && self.classes[*cid].matches(chars[pos], ic) {
                            pos += 1;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::BuiltinClass(item) => {
                        if pos < len && match_class_item(*item, chars[pos], ic) {
                            pos += 1;
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::AnchorStart => {
                        if pos == 0 || (ml && pos > 0 && is_line_terminator(chars[pos - 1])) {
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::AnchorEnd => {
                        if pos == len || (ml && pos < len && is_line_terminator(chars[pos])) {
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::WordBoundary(negated) => {
                        let prev_w = pos > 0 && is_word_char(chars[pos - 1]);
                        let next_w = pos < len && is_word_char(chars[pos]);
                        let is_b = prev_w != next_w;
                        if is_b != *negated {
                            pc += 1;
                            false
                        } else {
                            true
                        }
                    }
                    RxInst::Backref(group_1based) => {
                        if let Some((cs, ce)) = caps[*group_1based - 1] {
                            let blen = ce - cs;
                            if pos + blen <= len {
                                let mut ok = true;
                                for i in 0..blen {
                                    if !chars_eq(chars[pos + i], chars[cs + i], ic) {
                                        ok = false;
                                        break;
                                    }
                                }
                                if ok {
                                    pos += blen;
                                    pc += 1;
                                    false
                                } else {
                                    true
                                }
                            } else {
                                true
                            }
                        } else {
                            // Unmatched capture matches empty string in JS!
                            pc += 1;
                            false
                        }
                    }
                    RxInst::SaveStart(g) => {
                        caps[*g] = Some((pos, pos));
                        pc += 1;
                        false
                    }
                    RxInst::SaveEnd(g) => {
                        if let Some((s, _)) = caps[*g] {
                            caps[*g] = Some((s, pos));
                        }
                        pc += 1;
                        false
                    }
                    RxInst::Split(first, second) => {
                        stack.push(Frame {
                            pc: *second,
                            pos,
                            caps: caps.clone(),
                            loops: loops.clone(),
                        });
                        pc = *first;
                        false
                    }
                    RxInst::Jump(target) => {
                        pc = *target;
                        false
                    }
                    RxInst::LoopInit(slot) => {
                        loops[*slot] = LoopState {
                            count: 0,
                            start_pos: usize::MAX,
                        };
                        pc += 1;
                        false
                    }
                    RxInst::LoopHead {
                        slot,
                        min,
                        max,
                        greedy,
                        body_pc,
                        after_pc,
                    } => {
                        let c = loops[*slot].count;
                        if c < *min {
                            pc = *body_pc;
                        } else if max.is_some_and(|m| c >= m) {
                            pc = *after_pc;
                        } else if *greedy {
                            stack.push(Frame {
                                pc: *after_pc,
                                pos,
                                caps: caps.clone(),
                                loops: loops.clone(),
                            });
                            pc = *body_pc;
                        } else {
                            stack.push(Frame {
                                pc: *body_pc,
                                pos,
                                caps: caps.clone(),
                                loops: loops.clone(),
                            });
                            pc = *after_pc;
                        }
                        false
                    }
                    RxInst::LoopEnter {
                        slot,
                        min,
                        first_cap,
                        last_cap,
                    } => {
                        let c = loops[*slot].count;
                        loops[*slot].count = c + 1;
                        loops[*slot].start_pos = if c < *min { usize::MAX } else { pos };
                        for slot_cap in &mut caps[*first_cap..*last_cap] {
                            *slot_cap = None;
                        }
                        pc += 1;
                        false
                    }
                    RxInst::LoopTail { slot, head_pc } => {
                        if loops[*slot].start_pos != usize::MAX && pos == loops[*slot].start_pos {
                            true
                        } else {
                            pc = *head_pc;
                            false
                        }
                    }
                    RxInst::Lookahead {
                        positive,
                        sub_pc,
                        after_pc,
                    } => {
                        let sub = self.run_vm(input, *sub_pc, pos, None, caps.clone(), steps);
                        match (*positive, sub) {
                            (true, Some((_, new_caps))) => {
                                caps = new_caps;
                                pc = *after_pc;
                                false
                            }
                            (false, None) => {
                                pc = *after_pc;
                                false
                            }
                            _ => true,
                        }
                    }
                    RxInst::Lookbehind {
                        positive,
                        sub_pc,
                        after_pc,
                    } => {
                        let mut matched_caps = None;
                        for s_pos in 0..=pos {
                            if *steps >= MAX_BACKTRACK_STEPS {
                                return None;
                            }
                            if let Some((_, new_caps)) =
                                self.run_vm(input, *sub_pc, s_pos, Some(pos), caps.clone(), steps)
                            {
                                matched_caps = Some(new_caps);
                                break;
                            }
                        }
                        match (*positive, matched_caps) {
                            (true, Some(new_caps)) => {
                                caps = new_caps;
                                pc = *after_pc;
                                false
                            }
                            (false, None) => {
                                pc = *after_pc;
                                false
                            }
                            _ => true,
                        }
                    }
                    RxInst::Match => {
                        if let Some(req) = required_end {
                            if pos != req {
                                true
                            } else {
                                return Some((pos, caps));
                            }
                        } else {
                            return Some((pos, caps));
                        }
                    }
                };

                if failed {
                    if let Some(frame) = stack.pop() {
                        pc = frame.pc;
                        pos = frame.pos;
                        caps = frame.caps;
                        loops = frame.loops;
                    } else {
                        return None;
                    }
                }
            }
        }
    }

    struct RxCompiler {
        code: Vec<RxInst>,
        classes: Vec<CharClassData>,
        num_loops: usize,
    }

    impl RxCompiler {
        fn emit_node(&mut self, node: &Node) {
            match node {
                Node::Empty => {}
                Node::Seq(xs) => {
                    for x in xs {
                        self.emit_node(x);
                    }
                }
                Node::Alt(xs) => {
                    if xs.is_empty() {
                        return;
                    }
                    let mut end_jumps = Vec::with_capacity(xs.len());
                    for (i, branch) in xs.iter().enumerate() {
                        let is_last = i + 1 == xs.len();
                        if !is_last {
                            let split_idx = self.code.len();
                            self.code.push(RxInst::Split(split_idx + 1, 0));
                            self.emit_node(branch);
                            let j_end = self.code.len();
                            self.code.push(RxInst::Jump(0));
                            end_jumps.push(j_end);
                            let next_branch = self.code.len();
                            if let RxInst::Split(_, ref mut second) = self.code[split_idx] {
                                *second = next_branch;
                            }
                        } else {
                            self.emit_node(branch);
                        }
                    }
                    let after_pc = self.code.len();
                    for j in end_jumps {
                        self.code[j] = RxInst::Jump(after_pc);
                    }
                }
                Node::Char(c) => self.code.push(RxInst::Char(*c)),
                Node::Dot => self.code.push(RxInst::Dot),
                Node::AnchorStart => self.code.push(RxInst::AnchorStart),
                Node::AnchorEnd => self.code.push(RxInst::AnchorEnd),
                Node::WordBoundary(neg) => self.code.push(RxInst::WordBoundary(*neg)),
                Node::CharClass(cc) => {
                    let cid = self.classes.len();
                    self.classes.push(cc.clone());
                    self.code.push(RxInst::Class(cid));
                }
                Node::BuiltinClass(item) => self.code.push(RxInst::BuiltinClass(*item)),
                Node::Group { index, body } => {
                    if let Some(idx) = index {
                        let g = *idx - 1;
                        self.code.push(RxInst::SaveStart(g));
                        self.emit_node(body);
                        self.code.push(RxInst::SaveEnd(g));
                    } else {
                        self.emit_node(body);
                    }
                }
                Node::Backref(idx) => self.code.push(RxInst::Backref(*idx)),
                Node::Lookaround {
                    positive,
                    lookbehind,
                    body,
                } => {
                    let la_idx = self.code.len();
                    let sub_pc = la_idx + 1;
                    self.code.push(if *lookbehind {
                        RxInst::Lookbehind {
                            positive: *positive,
                            sub_pc,
                            after_pc: 0,
                        }
                    } else {
                        RxInst::Lookahead {
                            positive: *positive,
                            sub_pc,
                            after_pc: 0,
                        }
                    });
                    self.emit_node(body);
                    self.code.push(RxInst::Match);
                    let after_pc = self.code.len();
                    match &mut self.code[la_idx] {
                        RxInst::Lookahead { after_pc: ap, .. }
                        | RxInst::Lookbehind { after_pc: ap, .. } => *ap = after_pc,
                        _ => unreachable!(),
                    }
                }
                Node::Repeat {
                    body,
                    min,
                    max,
                    greedy,
                    first_cap,
                    last_cap,
                } => {
                    let slot = self.num_loops;
                    self.num_loops += 1;
                    self.code.push(RxInst::LoopInit(slot));
                    let head_pc = self.code.len();
                    let body_pc = head_pc + 1;
                    self.code.push(RxInst::LoopHead {
                        slot,
                        min: *min,
                        max: *max,
                        greedy: *greedy,
                        body_pc,
                        after_pc: 0,
                    });
                    self.code.push(RxInst::LoopEnter {
                        slot,
                        min: *min,
                        first_cap: *first_cap,
                        last_cap: *last_cap,
                    });
                    self.emit_node(body);
                    self.code.push(RxInst::LoopTail { slot, head_pc });
                    let after_pc = self.code.len();
                    if let RxInst::LoopHead {
                        after_pc: ref mut ap,
                        ..
                    } = self.code[head_pc]
                    {
                        *ap = after_pc;
                    }
                }
                Node::DecimalEscape(_, _) | Node::NamedBackref(_) => unreachable!(),
            }
        }
    }

    pub fn expand_substitution(
        repl: &str,
        input: &InputText<'_>,
        m_start: usize,
        m_end: usize,
        captures: &[Option<(usize, usize)>],
        group_names: &[Option<String>],
    ) -> String {
        if !repl.contains('$') {
            return repl.to_owned();
        }
        let matched = input.slice(m_start, m_end);
        let before = input.slice(0, m_start);
        let after = input.slice(m_end, input.chars.len());
        let has_named = group_names.iter().any(|n| n.is_some());
        let bytes = repl.as_bytes();
        let mut out = String::with_capacity(repl.len() + matched.len());
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'$' && i + 1 < bytes.len() {
                match bytes[i + 1] {
                    b'$' => {
                        out.push('$');
                        i += 2;
                        continue;
                    }
                    b'&' => {
                        out.push_str(matched);
                        i += 2;
                        continue;
                    }
                    b'`' => {
                        out.push_str(before);
                        i += 2;
                        continue;
                    }
                    b'\'' => {
                        out.push_str(after);
                        i += 2;
                        continue;
                    }
                    b'0'..=b'9' if !captures.is_empty() => {
                        let d1 = (bytes[i + 1] - b'0') as usize;
                        if i + 2 < bytes.len() && bytes[i + 2].is_ascii_digit() {
                            let d2 = (bytes[i + 2] - b'0') as usize;
                            let nn = d1 * 10 + d2;
                            if nn >= 1 && nn <= captures.len() {
                                if let Some((cs, ce)) = captures[nn - 1] {
                                    out.push_str(input.slice(cs, ce));
                                }
                                i += 3;
                                continue;
                            }
                        }
                        if d1 >= 1 && d1 <= captures.len() {
                            if let Some((cs, ce)) = captures[d1 - 1] {
                                out.push_str(input.slice(cs, ce));
                            }
                            i += 2;
                            continue;
                        }
                    }
                    b'<' if has_named => {
                        if let Some(close_rel) = repl[i + 2..].find('>') {
                            let name = &repl[i + 2..i + 2 + close_rel];
                            if let Some(idx) =
                                group_names.iter().position(|n| n.as_deref() == Some(name))
                            {
                                if let Some((cs, ce)) = captures[idx] {
                                    out.push_str(input.slice(cs, ce));
                                }
                            }
                            i = i + 2 + close_rel + 1;
                            continue;
                        }
                    }
                    _ => {}
                }
            }
            let ch = repl[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
        out
    }
}

fn get_regexp_extra(vm: &mut Vm, this: Value, method: &str) -> Result<usize, Value> {
    if let Some(oid) = this.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            return Ok(obj.extra as usize);
        }
    }
    Err(throw_error_kind(
        vm,
        "TypeError",
        format!("Method RegExp.prototype.{method} called on incompatible receiver"),
    ))
}

fn regexp_ctor_fn(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let first = args.first().copied().unwrap_or(Value::UNDEFINED);
    let second = args.get(1).copied().unwrap_or(Value::UNDEFINED);
    let (pat, flags_raw) = if let Some(oid) = first.as_obj_id() {
        let obj = vm.heap.objects[oid as usize];
        if obj.kind == ObjKind::RegExp {
            let r = &vm.heap.regexps[obj.extra as usize];
            let p = r.pattern.to_string();
            let f = if second.is_undefined() {
                r.flags.to_string()
            } else {
                vm.val_to_rust_string(second)
            };
            (p, f)
        } else {
            let p = vm.val_to_rust_string(first);
            let f = if second.is_undefined() {
                String::new()
            } else {
                vm.val_to_rust_string(second)
            };
            (p, f)
        }
    } else {
        let p = if first.is_undefined() {
            String::new()
        } else {
            vm.val_to_rust_string(first)
        };
        let f = if second.is_undefined() {
            String::new()
        } else {
            vm.val_to_rust_string(second)
        };
        (p, f)
    };
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let canonical_flags = compiled.flags.canonical();
    let rid = vm.heap.regexps.len() as u32;
    vm.heap.regexps.push(crate::heap::RegExpData {
        pattern: pat.into_boxed_str(),
        flags: canonical_flags.into_boxed_str(),
        last_index: 0,
    });
    Ok(Value::from_obj_id(vm.heap.alloc_obj(
        vm.heap.regexp_root_shape,
        ObjKind::RegExp,
        rid,
    )))
}

fn regexp_source_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.as_obj_id() == Some(vm.heap.regexp_proto) {
        return Ok(Value::from_str_id(vm.heap.alloc_str("(?:)")));
    }
    let ex = get_regexp_extra(vm, this, "source")?;
    let pat = vm.heap.regexps[ex].pattern.clone();
    let escaped = regexp_engine::escape_regexp_pattern(&pat);
    Ok(Value::from_str_id(vm.heap.alloc_string(escaped)))
}

fn regexp_flags_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    if this.as_obj_id() == Some(vm.heap.regexp_proto) {
        return Ok(Value::from_str_id(0));
    }
    let ex = get_regexp_extra(vm, this, "flags")?;
    let raw = vm.heap.regexps[ex].flags.clone();
    let canonical = regexp_engine::RegExpFlags::parse(&raw)
        .map(|f| f.canonical())
        .unwrap_or_else(|_| raw.into_string());
    Ok(Value::from_str_id(vm.heap.alloc_string(canonical)))
}

fn regexp_flag_bool_getter(
    vm: &mut Vm,
    this: Value,
    flag: char,
    name: &str,
) -> Result<Value, Value> {
    if this.as_obj_id() == Some(vm.heap.regexp_proto) {
        return Ok(Value::UNDEFINED);
    }
    let ex = get_regexp_extra(vm, this, name)?;
    Ok(Value::from_bool(vm.heap.regexps[ex].flags.contains(flag)))
}

fn regexp_global_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'g', "global")
}
fn regexp_ignore_case_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'i', "ignoreCase")
}
fn regexp_multiline_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'm', "multiline")
}
fn regexp_dot_all_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 's', "dotAll")
}
fn regexp_unicode_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'u', "unicode")
}
fn regexp_sticky_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'y', "sticky")
}
fn regexp_has_indices_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    regexp_flag_bool_getter(vm, this, 'd', "hasIndices")
}

fn regexp_last_index_getter(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::RegExp {
        return Ok(Value::UNDEFINED);
    }
    Ok(Value::from_number(vm.heap.regexps[obj.extra as usize].last_index as f64))
}

fn regexp_last_index_setter(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Ok(Value::UNDEFINED);
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::RegExp {
        return Ok(Value::UNDEFINED);
    }
    let val = args.first().copied().unwrap_or(Value::UNDEFINED);
    let n = vm.to_number(val);
    let li = if n.is_nan() || n <= 0.0 {
        0usize
    } else if n.is_infinite() {
        usize::MAX
    } else {
        n.trunc() as usize
    };
    vm.heap.regexps[obj.extra as usize].last_index = li;
    Ok(Value::UNDEFINED)
}

fn regexp_to_string(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let Some(oid) = this.as_obj_id() else {
        return Err(throw_error_kind(
            vm,
            "TypeError",
            "RegExp.prototype.toString requires that 'this' be an Object",
        ));
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind == ObjKind::RegExp {
        let pat = vm.heap.regexps[obj.extra as usize].pattern.clone();
        let raw_flags = vm.heap.regexps[obj.extra as usize].flags.clone();
        let src = regexp_engine::escape_regexp_pattern(&pat);
        let flags = regexp_engine::RegExpFlags::parse(&raw_flags)
            .map(|f| f.canonical())
            .unwrap_or_else(|_| raw_flags.into_string());
        let out = format!("/{src}/{flags}");
        return Ok(Value::from_str_id(vm.heap.alloc_string(out)));
    }
    let src_v = vm.heap.get_prop_chain(oid, atoms::SOURCE).map(|(v, _, _)| v).unwrap_or(Value::UNDEFINED);
    let flg_v = vm.heap.get_prop_chain(oid, atoms::FLAGS).map(|(v, _, _)| v).unwrap_or(Value::UNDEFINED);
    let out = format!("/{}/{}", vm.val_to_rust_string(src_v), vm.val_to_rust_string(flg_v));
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn build_regexp_groups_obj(
    vm: &mut Vm,
    input: &regexp_engine::InputText<'_>,
    compiled: &regexp_engine::CompiledRegex,
    captures: &[Option<(usize, usize)>],
) -> Value {
    let null_shape = vm.heap.shapes.root_for_proto(INVALID_OBJ);
    let g_oid = vm.heap.alloc_obj(null_shape, ObjKind::Plain, NO_EXTRA);
    for (i, name_opt) in compiled.group_names.iter().enumerate() {
        if let Some(name) = name_opt {
            let atom = vm.interner.intern(name);
            let val = match captures[i] {
                Some((cs, ce)) => Value::from_str_id(vm.heap.alloc_str(input.slice(cs, ce))),
                None => Value::UNDEFINED,
            };
            vm.heap.set_own_prop(g_oid, atom, val);
        }
    }
    Value::from_obj_id(g_oid)
}

fn build_regexp_match_array(
    vm: &mut Vm,
    input: &regexp_engine::InputText<'_>,
    compiled: &regexp_engine::CompiledRegex,
    m: &regexp_engine::RxMatch,
) -> Value {
    let mut elems = Vec::with_capacity(1 + m.captures.len());
    elems.push(Value::from_str_id(vm.heap.alloc_str(input.slice(m.start, m.end))));
    for cap in &m.captures {
        match cap {
            Some((cs, ce)) => {
                elems.push(Value::from_str_id(vm.heap.alloc_str(input.slice(*cs, *ce))));
            }
            None => elems.push(Value::UNDEFINED),
        }
    }
    let arr_oid = vm.heap.alloc_array(elems);
    let a_index = vm.interner.intern("index");
    let a_input = vm.interner.intern("input");
    let a_groups = vm.interner.intern("groups");
    let input_val = Value::from_str_id(vm.heap.alloc_str(input.src));
    let groups_val = if compiled.has_named_groups() {
        build_regexp_groups_obj(vm, input, compiled, &m.captures)
    } else {
        Value::UNDEFINED
    };
    vm.heap.set_own_prop(arr_oid, a_index, Value::from_int(input.utf16_offsets[m.start] as i32));
    vm.heap.set_own_prop(arr_oid, a_input, input_val);
    vm.heap.set_own_prop(arr_oid, a_groups, groups_val);
    Value::from_obj_id(arr_oid)
}

fn regexp_exec_inner(
    vm: &mut Vm,
    ex: usize,
    input_str: &str,
) -> Result<Option<(regexp_engine::CompiledRegex, regexp_engine::RxMatch, usize)>, Value> {
    let pat = vm.heap.regexps[ex].pattern.clone();
    let flags_raw = vm.heap.regexps[ex].flags.clone();
    let compiled = regexp_engine::CompiledRegex::compile(&pat, &flags_raw)
        .map_err(|e| throw_error_kind(vm, "SyntaxError", e))?;
    let global = compiled.flags.global;
    let sticky = compiled.flags.sticky;
    let last_index = if global || sticky {
        vm.heap.regexps[ex].last_index
    } else {
        0
    };
    let input = regexp_engine::InputText::new(input_str);
    let Some(start_char_pos) = input.utf16_to_char_pos(last_index) else {
        if global || sticky {
            vm.heap.regexps[ex].last_index = 0;
        }
        return Ok(None);
    };
    match compiled.find_from(&input, start_char_pos, sticky) {
        Some(m) => {
            let end_u16 = input.utf16_offsets[m.end];
            if global || sticky {
                vm.heap.regexps[ex].last_index = end_u16;
            }
            Ok(Some((compiled, m, end_u16)))
        }
        None => {
            if global || sticky {
                vm.heap.regexps[ex].last_index = 0;
            }
            Ok(None)
        }
    }
}

fn regexp_exec(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ex = get_regexp_extra(vm, this, "exec")?;
    let input_str = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    match regexp_exec_inner(vm, ex, &input_str)? {
        Some((compiled, m, _)) => {
            let input = regexp_engine::InputText::new(&input_str);
            Ok(build_regexp_match_array(vm, &input, &compiled, &m))
        }
        None => Ok(Value::NULL),
    }
}

fn regexp_test(vm: &mut Vm, this: Value, args: &[Value]) -> Result<Value, Value> {
    let ex = get_regexp_extra(vm, this, "test")?;
    let input_str = vm.val_to_rust_string(args.first().copied().unwrap_or(Value::UNDEFINED));
    let matched = regexp_exec_inner(vm, ex, &input_str)?.is_some();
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

#[inline]
fn is_uri_reserved_or_hash(b: u8) -> bool {
    matches!(b, b';' | b',' | b'/' | b'?' | b':' | b'@' | b'&' | b'=' | b'+' | b'$' | b'#')
}

fn global_encode_uri(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let s = val_as_cow_str(vm, args.first().copied().unwrap_or(Value::UNDEFINED));
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        let unescaped = b.is_ascii_alphanumeric()
            || matches!(b, b'-' | b'_' | b'.' | b'!' | b'~' | b'*' | b'\'' | b'(' | b')')
            || is_uri_reserved_or_hash(b);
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

fn decode_uri_impl(vm: &mut Vm, arg: Value, preserve_reserved: bool) -> Result<Value, Value> {
    #[inline]
    fn hex_val(b: u8) -> Option<u8> {
        match b {
            b'0'..=b'9' => Some(b - b'0'),
            b'a'..=b'f' => Some(b - b'a' + 10),
            b'A'..=b'F' => Some(b - b'A' + 10),
            _ => None,
        }
    }

    let s = val_as_cow_str(vm, arg);
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(bytes.len());
    let mut pending_utf8: Vec<u8> = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                drop(s);
                return Err(throw_error_kind(vm, "URIError", "URI malformed"));
            }
            let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) else {
                drop(s);
                return Err(throw_error_kind(vm, "URIError", "URI malformed"));
            };
            let byte = (hi << 4) | lo;
            if byte < 0x80 {
                if !pending_utf8.is_empty() {
                    match std::str::from_utf8(&pending_utf8) {
                        Ok(valid) => out.push_str(valid),
                        Err(_) => {
                            drop(s);
                            return Err(throw_error_kind(vm, "URIError", "URI malformed"));
                        }
                    }
                    pending_utf8.clear();
                }
                if preserve_reserved && is_uri_reserved_or_hash(byte) {
                    out.push('%');
                    out.push(bytes[i + 1] as char);
                    out.push(bytes[i + 2] as char);
                } else {
                    out.push(byte as char);
                }
            } else {
                pending_utf8.push(byte);
            }
            i += 3;
        } else {
            if !pending_utf8.is_empty() {
                match std::str::from_utf8(&pending_utf8) {
                    Ok(valid) => out.push_str(valid),
                    Err(_) => {
                        drop(s);
                        return Err(throw_error_kind(vm, "URIError", "URI malformed"));
                    }
                }
                pending_utf8.clear();
            }
            let ch = s[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    if !pending_utf8.is_empty() {
        match std::str::from_utf8(&pending_utf8) {
            Ok(valid) => out.push_str(valid),
            Err(_) => {
                drop(s);
                return Err(throw_error_kind(vm, "URIError", "URI malformed"));
            }
        }
    }
    drop(s);
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

fn global_decode_uri(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    decode_uri_impl(vm, args.first().copied().unwrap_or(Value::UNDEFINED), true)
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
    decode_uri_impl(vm, args.first().copied().unwrap_or(Value::UNDEFINED), false)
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
        vm_ptr: *mut Vm,
        _this: u64,
        args: *const u64,
        argc: u32,
    ) -> u64 {
        let vm = unsafe { &*vm_ptr };
        assert!(vm.jit_depth >= 1, "jit_depth must be >= 1 inside direct JIT call");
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
        let vm = unsafe { &mut *vm_ptr };
        assert!(vm.jit_depth >= 1, "jit_depth must be >= 1 inside direct JIT call");
        let v = Value::from_bits(unsafe { *args }).as_int().unwrap_or(0);
        if v == 3 {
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
        assert_eq!(vm.jit_depth, 0, "jit_depth must return to 0 after normal direct JIT calls");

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
        assert_eq!(vm2.jit_depth, 0, "jit_depth must return to 0 after throwing direct JIT calls");
    }
}
