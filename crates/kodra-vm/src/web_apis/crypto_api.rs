//! W3C Web Crypto API (`crypto`, `crypto.getRandomValues`, `crypto.randomUUID`,
//! `crypto.subtle` / `SubtleCrypto`, and `CryptoKey`).

use crate::builtins::{
    alloc_builtin_fn, def_accessor, def_accessor_atom, def_fn_named_len, make_rejected_promise,
    make_resolved_promise, set_prop_attrs, sym_key_atom, to_number_checked, to_string_checked,
    SYM_TO_STRING_TAG,
};
use crate::heap::{ObjKind, TypedArrayKind, NO_EXTRA};
use crate::typed_array::resolve_typed_array_raw;
use crate::value::Value;
use crate::vm::Vm;
use crate::web_apis::crypto_primitives::{
    aes_cbc_decrypt, aes_cbc_encrypt, aes_ctr_crypt, aes_gcm_decrypt, aes_gcm_encrypt,
    base64url_decode, base64url_encode, ct_eq, ed25519_public_from_seed, ed25519_sign,
    ed25519_verify, hkdf, hmac, hmac_verify, pbkdf2, HashAlg,
};
use crate::web_apis::dom_exception::throw_dom_exception;
use crate::web_apis::{
    alloc_array_buffer_from_vec, finalize_lazy_prototype, get_prop_str, is_valid_oid,
    read_buffer_source, register_global_ctor,
};
use kodra_ast::atoms;
use zeroize::{ZeroizeOnDrop, Zeroizing};

const PROP_CK_ID: &str = "\x01ckid";

// RFC 8410 DER headers for Ed25519 SPKI (public) and PKCS#8 (private)
const ED25519_SPKI_PREFIX: [u8; 12] = [
    0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
];
const ED25519_PKCS8_PREFIX: [u8; 16] = [
    0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22, 0x04, 0x20,
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum KeyAlgorithm {
    Hmac { hash: HashAlg, length_bits: usize },
    AesGcm { length_bits: usize },
    AesCbc { length_bits: usize },
    AesCtr { length_bits: usize },
    Pbkdf2,
    Hkdf,
    Ed25519,
}

impl KeyAlgorithm {
    fn canonical_name(&self) -> &'static str {
        match self {
            Self::Hmac { .. } => "HMAC",
            Self::AesGcm { .. } => "AES-GCM",
            Self::AesCbc { .. } => "AES-CBC",
            Self::AesCtr { .. } => "AES-CTR",
            Self::Pbkdf2 => "PBKDF2",
            Self::Hkdf => "HKDF",
            Self::Ed25519 => "Ed25519",
        }
    }

    fn jwk_alg(&self) -> Option<&'static str> {
        match self {
            Self::Hmac { hash, .. } => Some(hash.jwk_hmac_alg()),
            Self::AesGcm { length_bits: 128 } => Some("A128GCM"),
            Self::AesGcm { length_bits: 192 } => Some("A192GCM"),
            Self::AesGcm { length_bits: 256 } => Some("A256GCM"),
            Self::AesCbc { length_bits: 128 } => Some("A128CBC"),
            Self::AesCbc { length_bits: 192 } => Some("A192CBC"),
            Self::AesCbc { length_bits: 256 } => Some("A256CBC"),
            Self::AesCtr { length_bits: 128 } => Some("A128CTR"),
            Self::AesCtr { length_bits: 192 } => Some("A192CTR"),
            Self::AesCtr { length_bits: 256 } => Some("A256CTR"),
            Self::Ed25519 => Some("EdDSA"),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KeyType {
    Secret,
    Public,
    Private,
}

impl KeyType {
    fn as_str(self) -> &'static str {
        match self {
            Self::Secret => "secret",
            Self::Public => "public",
            Self::Private => "private",
        }
    }
}

#[derive(Clone, ZeroizeOnDrop)]
pub(crate) struct CryptoKeyData {
    #[zeroize(skip)]
    pub(crate) key_type: KeyType,
    #[zeroize(skip)]
    pub(crate) extractable: bool,
    #[zeroize(skip)]
    pub(crate) algorithm: KeyAlgorithm,
    #[zeroize(skip)]
    pub(crate) usages: Vec<&'static str>,
    pub(crate) raw_bytes: Vec<u8>,
}

impl std::fmt::Debug for CryptoKeyData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CryptoKeyData")
            .field("key_type", &self.key_type)
            .field("extractable", &self.extractable)
            .field("algorithm", &self.algorithm)
            .field("usages", &self.usages)
            .field("raw_bytes", &"[REDACTED]")
            .finish()
    }
}

// ============================================================================
// Startup Installation (Ultra-Lean: 11 Objects Total, `subtle` Lazy!)
// ============================================================================

pub(crate) fn install_crypto_apis(vm: &mut Vm) {
    // 1. `crypto` object with `getRandomValues`, `randomUUID`, and lazy `.subtle` getter
    let crypto_obj = vm.heap.alloc_plain_obj();
    vm.web_apis_state.crypto_obj = crypto_obj;

    def_fn_named_len(vm, crypto_obj, "getRandomValues", 1, crypto_get_random_values);
    def_fn_named_len(vm, crypto_obj, "randomUUID", 0, crypto_random_uuid);
    def_accessor(vm, crypto_obj, "subtle", Some(crypto_get_subtle), None);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("Crypto"));
    vm.heap.set_own_prop(crypto_obj, k_tag, tag_val);
    set_prop_attrs(vm, crypto_obj, k_tag, false, false, true);

    let crypto_atom = vm.interner.intern("crypto");
    let crypto_val = Value::from_obj_id(crypto_obj);
    vm.set_global(crypto_atom, crypto_val);
    vm.heap.set_own_prop(vm.global_obj, crypto_atom, crypto_val);
    set_prop_attrs(vm, vm.global_obj, crypto_atom, true, false, true);

    // 2. `CryptoKey` constructor (illegal to call directly, lazy `.prototype`)
    let ck_name = vm.interner.intern("CryptoKey");
    let ck_ctor = alloc_builtin_fn(vm, ck_name, 0, crypto_key_illegal_ctor);
    vm.web_apis_state.crypto_key_ctor = ck_ctor;
    def_accessor_atom(
        vm,
        ck_ctor,
        atoms::PROTOTYPE,
        "prototype",
        Some(crypto_key_proto_getter),
        None,
    );
    register_global_ctor(vm, "CryptoKey", ck_ctor);
}

fn crypto_key_illegal_ctor(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Err(vm.throw_type_error("Illegal constructor"))
}

fn crypto_key_proto_getter(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    Ok(Value::from_obj_id(ensure_crypto_key_proto(vm)))
}

fn ensure_crypto_key_proto(vm: &mut Vm) -> u32 {
    if is_valid_oid(vm.web_apis_state.crypto_key_proto) {
        return vm.web_apis_state.crypto_key_proto;
    }
    let proto = vm.heap.alloc_plain_obj();
    vm.web_apis_state.crypto_key_proto = proto;

    def_accessor(vm, proto, "type", Some(ck_get_type), None);
    def_accessor(vm, proto, "extractable", Some(ck_get_extractable), None);
    def_accessor(vm, proto, "algorithm", Some(ck_get_algorithm), None);
    def_accessor(vm, proto, "usages", Some(ck_get_usages), None);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("CryptoKey"));
    vm.heap.set_own_prop(proto, k_tag, tag_val);
    set_prop_attrs(vm, proto, k_tag, false, false, true);

    let ctor = vm.web_apis_state.crypto_key_ctor;
    finalize_lazy_prototype(vm, ctor, proto);
    proto
}

fn crypto_get_subtle(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    if is_valid_oid(vm.web_apis_state.subtle_crypto_obj) {
        return Ok(Value::from_obj_id(vm.web_apis_state.subtle_crypto_obj));
    }
    let subtle = vm.heap.alloc_plain_obj();
    vm.web_apis_state.subtle_crypto_obj = subtle;

    def_fn_named_len(vm, subtle, "digest", 2, subtle_digest);
    def_fn_named_len(vm, subtle, "importKey", 5, subtle_import_key);
    def_fn_named_len(vm, subtle, "exportKey", 2, subtle_export_key);
    def_fn_named_len(vm, subtle, "generateKey", 3, subtle_generate_key);
    def_fn_named_len(vm, subtle, "sign", 3, subtle_sign);
    def_fn_named_len(vm, subtle, "verify", 4, subtle_verify);
    def_fn_named_len(vm, subtle, "encrypt", 3, subtle_encrypt);
    def_fn_named_len(vm, subtle, "decrypt", 3, subtle_decrypt);
    def_fn_named_len(vm, subtle, "deriveBits", 3, subtle_derive_bits);
    def_fn_named_len(vm, subtle, "deriveKey", 5, subtle_derive_key);

    let k_tag = sym_key_atom(vm, SYM_TO_STRING_TAG);
    let tag_val = Value::from_str_id(vm.heap.alloc_str("SubtleCrypto"));
    vm.heap.set_own_prop(subtle, k_tag, tag_val);
    set_prop_attrs(vm, subtle, k_tag, false, false, true);

    Ok(Value::from_obj_id(subtle))
}

// ============================================================================
// `crypto.getRandomValues` & `crypto.randomUUID`
// ============================================================================

fn crypto_get_random_values(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    let Some(&arg) = args.first() else {
        return Err(vm.throw_type_error("crypto.getRandomValues requires 1 argument"));
    };
    let Some(oid) = arg.as_obj_id() else {
        return Err(throw_dom_exception(
            vm,
            "TypeMismatchError",
            "crypto.getRandomValues argument must be an integer TypedArray",
        ));
    };
    let obj = vm.heap.objects[oid as usize];
    if obj.kind != ObjKind::TypedArray {
        return Err(throw_dom_exception(
            vm,
            "TypeMismatchError",
            "crypto.getRandomValues argument must be an integer TypedArray",
        ));
    }
    let ta = vm.heap.typed_arrays[obj.extra as usize];
    if matches!(
        ta.kind,
        TypedArrayKind::Float16 | TypedArrayKind::Float32 | TypedArrayKind::Float64
    ) {
        return Err(throw_dom_exception(
            vm,
            "TypeMismatchError",
            "crypto.getRandomValues does not accept floating-point TypedArrays",
        ));
    }
    let Some((_, elem_len, kind)) = resolve_typed_array_raw(vm, oid) else {
        return Err(vm.throw_type_error("TypedArray buffer is detached or out of bounds"));
    };
    let byte_len = elem_len * kind.element_size();
    if byte_len > 65_536 {
        return Err(throw_dom_exception(
            vm,
            "QuotaExceededError",
            "The ArrayBufferView's byte length exceeds the maximum allowed (65536 bytes)",
        ));
    }
    if byte_len > 0 {
        let mut tmp = Zeroizing::new(vec![0u8; byte_len]);
        vm.fill_random_bytes(&mut tmp);
        let buf_extra = vm.heap.objects[ta.buffer_oid as usize].extra as usize;
        let offset = ta.byte_offset;
        vm.heap.array_buffers[buf_extra].data[offset..offset + byte_len].copy_from_slice(&tmp);
    }
    Ok(arg)
}

fn crypto_random_uuid(vm: &mut Vm, _this: Value, _args: &[Value]) -> Result<Value, Value> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut b = [0u8; 16];
    vm.fill_random_bytes(&mut b);
    // RFC 4122 version 4 & variant 10xx
    b[6] = (b[6] & 0x0F) | 0x40;
    b[8] = (b[8] & 0x3F) | 0x80;

    let mut out = String::with_capacity(36);
    for (idx, &byte) in b.iter().enumerate() {
        if matches!(idx, 4 | 6 | 8 | 10) {
            out.push('-');
        }
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0F) as usize] as char);
    }
    Ok(Value::from_str_id(vm.heap.alloc_string(out)))
}

// ============================================================================
// `CryptoKey` Allocation, Accessors & Structured Clone Hook
// ============================================================================

fn alloc_crypto_key(vm: &mut Vm, data: CryptoKeyData) -> Value {
    let proto = ensure_crypto_key_proto(vm);
    let shape = vm.heap.shapes.root_for_proto(proto);
    let oid = vm.heap.alloc_obj(shape, ObjKind::Plain, NO_EXTRA);
    let ckid = vm.web_apis_state.crypto_keys.len();
    vm.web_apis_state.crypto_keys.push(data);
    let k_ckid = vm.interner.intern(PROP_CK_ID);
    vm.heap.set_own_prop(oid, k_ckid, Value::from_int(ckid as i32));
    Value::from_obj_id(oid)
}

fn get_crypto_key_id(vm: &Vm, val: Value) -> Option<usize> {
    let oid = val.as_obj_id()?;
    let k = vm.interner.lookup(PROP_CK_ID)?;
    let idx = vm.heap.get_own_prop(oid, k)?.as_int()?;
    if idx >= 0 && (idx as usize) < vm.web_apis_state.crypto_keys.len() {
        Some(idx as usize)
    } else {
        None
    }
}

pub(crate) fn try_clone_crypto_key(vm: &mut Vm, oid: u32) -> Option<Value> {
    let idx = get_crypto_key_id(vm, Value::from_obj_id(oid))?;
    let cloned_data = vm.web_apis_state.crypto_keys[idx].clone();
    Some(alloc_crypto_key(vm, cloned_data))
}

fn require_crypto_key(vm: &mut Vm, val: Value) -> Result<usize, Value> {
    get_crypto_key_id(vm, val)
        .ok_or_else(|| vm.throw_type_error("Expected a CryptoKey object"))
}

fn ck_get_type(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let idx = require_crypto_key(vm, this)?;
    let s = vm.web_apis_state.crypto_keys[idx].key_type.as_str();
    Ok(Value::from_str_id(vm.heap.alloc_str(s)))
}

fn ck_get_extractable(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let idx = require_crypto_key(vm, this)?;
    Ok(Value::from_bool(vm.web_apis_state.crypto_keys[idx].extractable))
}

fn ck_get_algorithm(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let idx = require_crypto_key(vm, this)?;
    let alg = vm.web_apis_state.crypto_keys[idx].algorithm.clone();
    let obj = vm.heap.alloc_plain_obj();
    let name_val = Value::from_str_id(vm.heap.alloc_str(alg.canonical_name()));
    vm.heap.set_own_prop(obj, atoms::NAME, name_val);

    match alg {
        KeyAlgorithm::Hmac { hash, length_bits } => {
            let hash_obj = vm.heap.alloc_plain_obj();
            let h_name = Value::from_str_id(vm.heap.alloc_str(hash.canonical_name()));
            vm.heap.set_own_prop(hash_obj, atoms::NAME, h_name);
            let k_hash = vm.interner.intern("hash");
            vm.heap.set_own_prop(obj, k_hash, Value::from_obj_id(hash_obj));
            vm.heap
                .set_own_prop(obj, atoms::LENGTH, Value::from_int(length_bits as i32));
        }
        KeyAlgorithm::AesGcm { length_bits }
        | KeyAlgorithm::AesCbc { length_bits }
        | KeyAlgorithm::AesCtr { length_bits } => {
            vm.heap
                .set_own_prop(obj, atoms::LENGTH, Value::from_int(length_bits as i32));
        }
        KeyAlgorithm::Pbkdf2 | KeyAlgorithm::Hkdf | KeyAlgorithm::Ed25519 => {}
    }
    Ok(Value::from_obj_id(obj))
}

fn ck_get_usages(vm: &mut Vm, this: Value, _args: &[Value]) -> Result<Value, Value> {
    let idx = require_crypto_key(vm, this)?;
    let usages = vm.web_apis_state.crypto_keys[idx].usages.clone();
    let elems: Vec<Value> = usages
        .into_iter()
        .map(|u| Value::from_str_id(vm.heap.alloc_str(u)))
        .collect();
    let arr = vm.heap.alloc_array(elems);
    Ok(Value::from_obj_id(arr))
}

// ============================================================================
// SubtleCrypto Parameter Parsing Helpers
// ============================================================================

#[inline]
fn wrap_subtle_promise(
    vm: &mut Vm,
    f: impl FnOnce(&mut Vm) -> Result<Value, Value>,
) -> Result<Value, Value> {
    match f(vm) {
        Ok(v) => Ok(make_resolved_promise(vm, v)),
        Err(e) => Ok(make_rejected_promise(vm, e)),
    }
}

fn parse_alg_name(vm: &mut Vm, alg: Value) -> Result<String, Value> {
    if alg.is_str() {
        return to_string_checked(vm, alg);
    }
    if alg.is_obj() {
        let name_val = get_prop_str(vm, alg, "name")?;
        if name_val.is_undefined() {
            return Err(vm.throw_type_error("Algorithm object is missing 'name' property"));
        }
        return to_string_checked(vm, name_val);
    }
    Err(vm.throw_type_error("Algorithm must be a string or an object with a 'name' property"))
}

fn parse_hash_alg(vm: &mut Vm, alg: Value) -> Result<HashAlg, Value> {
    let name = parse_alg_name(vm, alg)?;
    HashAlg::from_name(&name).ok_or_else(|| {
        throw_dom_exception(
            vm,
            "NotSupportedError",
            &format!("Unsupported digest algorithm '{name}'"),
        )
    })
}

fn parse_optional_u32(vm: &mut Vm, obj: Value, prop: &str) -> Result<Option<u32>, Value> {
    if !obj.is_obj() {
        return Ok(None);
    }
    let v = get_prop_str(vm, obj, prop)?;
    if v.is_undefined() {
        return Ok(None);
    }
    let n = to_number_checked(vm, v)?;
    if !n.is_finite() || n < 0.0 || n > (u32::MAX as f64) {
        return Err(vm.throw_type_error(format!("Invalid numeric parameter '{prop}'")));
    }
    Ok(Some(n.trunc() as u32))
}

fn parse_key_usages(
    vm: &mut Vm,
    val: Value,
    allowed: &[&'static str],
) -> Result<Vec<&'static str>, Value> {
    let items = vm.collect_strict_iterable(val)?;
    let mut out: Vec<&'static str> = Vec::new();
    for item in items {
        let s = to_string_checked(vm, item)?;
        let canonical = match s.as_str() {
            "encrypt" => "encrypt",
            "decrypt" => "decrypt",
            "sign" => "sign",
            "verify" => "verify",
            "deriveKey" => "deriveKey",
            "deriveBits" => "deriveBits",
            "wrapKey" => "wrapKey",
            "unwrapKey" => "unwrapKey",
            _ => {
                return Err(vm.throw_type_error(format!("Invalid key usage '{s}'")));
            }
        };
        if !allowed.contains(&canonical) {
            return Err(throw_dom_exception(
                vm,
                "SyntaxError",
                &format!("Key usage '{canonical}' is not valid for this algorithm"),
            ));
        }
        if !out.contains(&canonical) {
            out.push(canonical);
        }
    }
    Ok(out)
}

fn check_aes_key_bits(vm: &mut Vm, bits: usize) -> Result<usize, Value> {
    match bits {
        128 | 192 | 256 => Ok(bits),
        _ => Err(throw_dom_exception(
            vm,
            "OperationError",
            &format!("AES key length must be 128, 192, or 256 bits (got {bits})"),
        )),
    }
}

fn require_key_usage(vm: &mut Vm, key: &CryptoKeyData, usage: &str) -> Result<(), Value> {
    if key.usages.contains(&usage) {
        Ok(())
    } else {
        Err(throw_dom_exception(
            vm,
            "InvalidAccessError",
            &format!("CryptoKey does not have '{usage}' usage"),
        ))
    }
}

// ============================================================================
// SubtleCrypto.digest
// ============================================================================

fn subtle_digest(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 2 {
            return Err(vm.throw_type_error("SubtleCrypto.digest requires 2 arguments"));
        }
        let hash = parse_hash_alg(vm, args[0])?;
        let data = read_buffer_source(vm, args[1])?;
        let digest = hash.digest(&data);
        alloc_array_buffer_from_vec(vm, digest)
    })
}

// ============================================================================
// SubtleCrypto.generateKey
// ============================================================================

fn subtle_generate_key(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 3 {
            return Err(vm.throw_type_error("SubtleCrypto.generateKey requires 3 arguments"));
        }
        let alg_val = args[0];
        let extractable = vm.is_truthy(args[1]);
        let usages_val = args[2];
        let name = parse_alg_name(vm, alg_val)?;

        if name.eq_ignore_ascii_case("HMAC") {
            let usages = parse_key_usages(vm, usages_val, &["sign", "verify"])?;
            if usages.is_empty() {
                return Err(throw_dom_exception(
                    vm,
                    "SyntaxError",
                    "Usages cannot be empty when generating an HMAC key",
                ));
            }
            let hash_val = get_prop_str(vm, alg_val, "hash")?;
            let hash = parse_hash_alg(vm, hash_val)?;
            let length_bits = match parse_optional_u32(vm, alg_val, "length")? {
                Some(0) => {
                    return Err(throw_dom_exception(
                        vm,
                        "OperationError",
                        "HMAC key length cannot be 0",
                    ));
                }
                Some(bits) => bits as usize,
                None => hash.block_len() * 8,
            };
            let byte_len = length_bits.div_ceil(8);
            let mut raw = vec![0u8; byte_len];
            vm.fill_random_bytes(&mut raw);
            if length_bits % 8 != 0 {
                let extra_bits = 8 - (length_bits % 8);
                if let Some(last) = raw.last_mut() {
                    *last &= !((1u8 << extra_bits) - 1);
                }
            }
            return Ok(alloc_crypto_key(
                vm,
                CryptoKeyData {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm: KeyAlgorithm::Hmac { hash, length_bits },
                    usages,
                    raw_bytes: raw,
                },
            ));
        }

        if name.eq_ignore_ascii_case("AES-GCM")
            || name.eq_ignore_ascii_case("AES-CBC")
            || name.eq_ignore_ascii_case("AES-CTR")
        {
            let usages = parse_key_usages(
                vm,
                usages_val,
                &["encrypt", "decrypt", "wrapKey", "unwrapKey"],
            )?;
            if usages.is_empty() {
                return Err(throw_dom_exception(
                    vm,
                    "SyntaxError",
                    "Usages cannot be empty when generating an AES key",
                ));
            }
            let bits = parse_optional_u32(vm, alg_val, "length")?
                .ok_or_else(|| vm.throw_type_error("AES generateKey requires 'length' property"))?
                as usize;
            check_aes_key_bits(vm, bits)?;
            let mut raw = vec![0u8; bits / 8];
            vm.fill_random_bytes(&mut raw);
            let algorithm = if name.eq_ignore_ascii_case("AES-GCM") {
                KeyAlgorithm::AesGcm { length_bits: bits }
            } else if name.eq_ignore_ascii_case("AES-CBC") {
                KeyAlgorithm::AesCbc { length_bits: bits }
            } else {
                KeyAlgorithm::AesCtr { length_bits: bits }
            };
            return Ok(alloc_crypto_key(
                vm,
                CryptoKeyData {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm,
                    usages,
                    raw_bytes: raw,
                },
            ));
        }

        if name.eq_ignore_ascii_case("Ed25519") {
            let usages = parse_key_usages(vm, usages_val, &["sign", "verify"])?;
            let priv_usages: Vec<&'static str> =
                usages.iter().copied().filter(|&u| u == "sign").collect();
            let pub_usages: Vec<&'static str> =
                usages.iter().copied().filter(|&u| u == "verify").collect();
            if priv_usages.is_empty() {
                return Err(throw_dom_exception(
                    vm,
                    "SyntaxError",
                    "Ed25519 key pair requires 'sign' usage for privateKey",
                ));
            }
            let mut seed = Zeroizing::new([0u8; 32]);
            vm.fill_random_bytes(&mut *seed);
            let pk = ed25519_public_from_seed(&seed);
            let pub_key = alloc_crypto_key(
                vm,
                CryptoKeyData {
                    key_type: KeyType::Public,
                    extractable: true,
                    algorithm: KeyAlgorithm::Ed25519,
                    usages: pub_usages,
                    raw_bytes: pk.to_vec(),
                },
            );
            let priv_key = alloc_crypto_key(
                vm,
                CryptoKeyData {
                    key_type: KeyType::Private,
                    extractable,
                    algorithm: KeyAlgorithm::Ed25519,
                    usages: priv_usages,
                    raw_bytes: seed.to_vec(),
                },
            );
            let pair = vm.heap.alloc_plain_obj();
            let k_pub = vm.interner.intern("publicKey");
            let k_priv = vm.interner.intern("privateKey");
            vm.heap.set_own_prop(pair, k_pub, pub_key);
            vm.heap.set_own_prop(pair, k_priv, priv_key);
            return Ok(Value::from_obj_id(pair));
        }

        Err(throw_dom_exception(
            vm,
            "NotSupportedError",
            &format!("Unsupported algorithm '{name}' for generateKey"),
        ))
    })
}

// ============================================================================
// SubtleCrypto.importKey & exportKey
// ============================================================================

fn read_jwk_str_field(vm: &mut Vm, jwk: Value, field: &str) -> Result<Option<String>, Value> {
    let v = get_prop_str(vm, jwk, field)?;
    if v.is_undefined() {
        return Ok(None);
    }
    Ok(Some(to_string_checked(vm, v)?))
}

fn validate_jwk_common(
    vm: &mut Vm,
    jwk: Value,
    expected_alg: Option<&str>,
    extractable: bool,
    requested_usages: &[&'static str],
) -> Result<(), Value> {
    if let Some(alg_str) = read_jwk_str_field(vm, jwk, "alg")? {
        if let Some(exp) = expected_alg {
            if alg_str != exp {
                return Err(throw_dom_exception(
                    vm,
                    "DataError",
                    &format!("JWK 'alg' mismatch: expected '{exp}', got '{alg_str}'"),
                ));
            }
        }
    }
    let ext_v = get_prop_str(vm, jwk, "ext")?;
    if !ext_v.is_undefined() && !vm.is_truthy(ext_v) && extractable {
        return Err(throw_dom_exception(
            vm,
            "DataError",
            "JWK 'ext' is false, cannot import as extractable",
        ));
    }
    let ops_v = get_prop_str(vm, jwk, "key_ops")?;
    if !ops_v.is_undefined() {
        let items = vm.collect_strict_iterable(ops_v)?;
        let mut ops = Vec::with_capacity(items.len());
        for it in items {
            ops.push(to_string_checked(vm, it)?);
        }
        for &u in requested_usages {
            if !ops.iter().any(|o| o == u) {
                return Err(throw_dom_exception(
                    vm,
                    "DataError",
                    &format!("Requested usage '{u}' is not permitted by JWK 'key_ops'"),
                ));
            }
        }
    }
    Ok(())
}

fn subtle_import_key(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 5 {
            return Err(vm.throw_type_error("SubtleCrypto.importKey requires 5 arguments"));
        }
        let format = to_string_checked(vm, args[0])?;
        let key_data = args[1];
        let alg_val = args[2];
        let extractable = vm.is_truthy(args[3]);
        let usages_val = args[4];
        let name = parse_alg_name(vm, alg_val)?;

        // --- HMAC ---
        if name.eq_ignore_ascii_case("HMAC") {
            let usages = parse_key_usages(vm, usages_val, &["sign", "verify"])?;
            if usages.is_empty() {
                return Err(throw_dom_exception(
                    vm,
                    "SyntaxError",
                    "HMAC importKey usages cannot be empty",
                ));
            }
            let hash_val = get_prop_str(vm, alg_val, "hash")?;
            let hash = parse_hash_alg(vm, hash_val)?;
            let mut raw = Zeroizing::new(match format.as_str() {
                "raw" => read_buffer_source(vm, key_data)?,
                "jwk" => {
                    if !key_data.is_obj() {
                        return Err(vm.throw_type_error("JWK keyData must be an object"));
                    }
                    let kty = read_jwk_str_field(vm, key_data, "kty")?;
                    if kty.as_deref() != Some("oct") {
                        return Err(throw_dom_exception(
                            vm,
                            "DataError",
                            "HMAC JWK 'kty' must be 'oct'",
                        ));
                    }
                    let k = read_jwk_str_field(vm, key_data, "k")?.ok_or_else(|| {
                        throw_dom_exception(vm, "DataError", "HMAC JWK missing 'k' field")
                    })?;
                    validate_jwk_common(
                        vm,
                        key_data,
                        Some(hash.jwk_hmac_alg()),
                        extractable,
                        &usages,
                    )?;
                    base64url_decode(&k)
                        .map_err(|m| throw_dom_exception(vm, "DataError", m))?
                }
                _ => {
                    return Err(throw_dom_exception(
                        vm,
                        "NotSupportedError",
                        &format!("Unsupported key format '{format}' for HMAC"),
                    ));
                }
            });
            if raw.is_empty() {
                return Err(throw_dom_exception(
                    vm,
                    "DataError",
                    "HMAC key data cannot be empty",
                ));
            }
            let default_bits = raw.len() * 8;
            let length_bits = match parse_optional_u32(vm, alg_val, "length")? {
                Some(len) => {
                    let l = len as usize;
                    if l == 0 || l > default_bits || l <= default_bits.saturating_sub(8) {
                        return Err(throw_dom_exception(
                            vm,
                            "DataError",
                            "HMAC specified length does not match key byte length",
                        ));
                    }
                    l
                }
                None => default_bits,
            };
            return Ok(alloc_crypto_key(
                vm,
                CryptoKeyData {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm: KeyAlgorithm::Hmac { hash, length_bits },
                    usages,
                    raw_bytes: std::mem::take(&mut *raw),
                },
            ));
        }

        // --- AES-GCM / AES-CBC / AES-CTR ---
        if name.eq_ignore_ascii_case("AES-GCM")
            || name.eq_ignore_ascii_case("AES-CBC")
            || name.eq_ignore_ascii_case("AES-CTR")
        {
            let usages = parse_key_usages(
                vm,
                usages_val,
                &["encrypt", "decrypt", "wrapKey", "unwrapKey"],
            )?;
            if usages.is_empty() {
                return Err(throw_dom_exception(
                    vm,
                    "SyntaxError",
                    "AES importKey usages cannot be empty",
                ));
            }
            let mut raw = Zeroizing::new(match format.as_str() {
                "raw" => read_buffer_source(vm, key_data)?,
                "jwk" => {
                    if !key_data.is_obj() {
                        return Err(vm.throw_type_error("JWK keyData must be an object"));
                    }
                    let kty = read_jwk_str_field(vm, key_data, "kty")?;
                    if kty.as_deref() != Some("oct") {
                        return Err(throw_dom_exception(
                            vm,
                            "DataError",
                            "AES JWK 'kty' must be 'oct'",
                        ));
                    }
                    let k = read_jwk_str_field(vm, key_data, "k")?.ok_or_else(|| {
                        throw_dom_exception(vm, "DataError", "AES JWK missing 'k' field")
                    })?;
                    let mut bytes = Zeroizing::new(
                        base64url_decode(&k)
                            .map_err(|m| throw_dom_exception(vm, "DataError", m))?,
                    );
                    let bits = bytes.len() * 8;
                    if !matches!(bits, 128 | 192 | 256) {
                        return Err(throw_dom_exception(
                            vm,
                            "DataError",
                            "AES key length must be 128, 192, or 256 bits",
                        ));
                    }
                    let tmp_alg = if name.eq_ignore_ascii_case("AES-GCM") {
                        KeyAlgorithm::AesGcm { length_bits: bits }
                    } else if name.eq_ignore_ascii_case("AES-CBC") {
                        KeyAlgorithm::AesCbc { length_bits: bits }
                    } else {
                        KeyAlgorithm::AesCtr { length_bits: bits }
                    };
                    validate_jwk_common(vm, key_data, tmp_alg.jwk_alg(), extractable, &usages)?;
                    std::mem::take(&mut *bytes)
                }
                _ => {
                    return Err(throw_dom_exception(
                        vm,
                        "NotSupportedError",
                        &format!("Unsupported key format '{format}' for AES"),
                    ));
                }
            });
            let bits = raw.len() * 8;
            if !matches!(bits, 128 | 192 | 256) {
                return Err(throw_dom_exception(
                    vm,
                    "DataError",
                    &format!("AES key length must be 128, 192, or 256 bits (got {bits})"),
                ));
            }
            let algorithm = if name.eq_ignore_ascii_case("AES-GCM") {
                KeyAlgorithm::AesGcm { length_bits: bits }
            } else if name.eq_ignore_ascii_case("AES-CBC") {
                KeyAlgorithm::AesCbc { length_bits: bits }
            } else {
                KeyAlgorithm::AesCtr { length_bits: bits }
            };
            return Ok(alloc_crypto_key(
                vm,
                CryptoKeyData {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm,
                    usages,
                    raw_bytes: std::mem::take(&mut *raw),
                },
            ));
        }

        // --- PBKDF2 & HKDF ---
        if name.eq_ignore_ascii_case("PBKDF2") || name.eq_ignore_ascii_case("HKDF") {
            if format != "raw" {
                return Err(throw_dom_exception(
                    vm,
                    "NotSupportedError",
                    &format!("Only 'raw' format is supported for {name}"),
                ));
            }
            if extractable {
                return Err(throw_dom_exception(
                    vm,
                    "SyntaxError",
                    &format!("{name} keys cannot be extractable"),
                ));
            }
            let usages = parse_key_usages(vm, usages_val, &["deriveKey", "deriveBits"])?;
            if usages.is_empty() {
                return Err(throw_dom_exception(
                    vm,
                    "SyntaxError",
                    "Usages cannot be empty for key derivation base key",
                ));
            }
            let raw = read_buffer_source(vm, key_data)?;
            let algorithm = if name.eq_ignore_ascii_case("PBKDF2") {
                KeyAlgorithm::Pbkdf2
            } else {
                KeyAlgorithm::Hkdf
            };
            return Ok(alloc_crypto_key(
                vm,
                CryptoKeyData {
                    key_type: KeyType::Secret,
                    extractable: false,
                    algorithm,
                    usages,
                    raw_bytes: raw,
                },
            ));
        }

        // --- Ed25519 ---
        if name.eq_ignore_ascii_case("Ed25519") {
            match format.as_str() {
                "raw" => {
                    let usages = parse_key_usages(vm, usages_val, &["verify"])?;
                    let raw = read_buffer_source(vm, key_data)?;
                    if raw.len() != 32 {
                        return Err(throw_dom_exception(
                            vm,
                            "DataError",
                            "Ed25519 raw public key must be 32 bytes",
                        ));
                    }
                    return Ok(alloc_crypto_key(
                        vm,
                        CryptoKeyData {
                            key_type: KeyType::Public,
                            extractable,
                            algorithm: KeyAlgorithm::Ed25519,
                            usages,
                            raw_bytes: raw,
                        },
                    ));
                }
                "spki" => {
                    let usages = parse_key_usages(vm, usages_val, &["verify"])?;
                    let der = read_buffer_source(vm, key_data)?;
                    if der.len() != 44 || !der.starts_with(&ED25519_SPKI_PREFIX) {
                        return Err(throw_dom_exception(
                            vm,
                            "DataError",
                            "Invalid Ed25519 SPKI key data",
                        ));
                    }
                    return Ok(alloc_crypto_key(
                        vm,
                        CryptoKeyData {
                            key_type: KeyType::Public,
                            extractable,
                            algorithm: KeyAlgorithm::Ed25519,
                            usages,
                            raw_bytes: der[12..44].to_vec(),
                        },
                    ));
                }
                "pkcs8" => {
                    let usages = parse_key_usages(vm, usages_val, &["sign"])?;
                    if usages.is_empty() {
                        return Err(throw_dom_exception(
                            vm,
                            "SyntaxError",
                            "Ed25519 private key requires 'sign' usage",
                        ));
                    }
                    let der = Zeroizing::new(read_buffer_source(vm, key_data)?);
                    if der.len() != 48 || !der.starts_with(&ED25519_PKCS8_PREFIX) {
                        return Err(throw_dom_exception(
                            vm,
                            "DataError",
                            "Invalid Ed25519 PKCS#8 key data",
                        ));
                    }
                    return Ok(alloc_crypto_key(
                        vm,
                        CryptoKeyData {
                            key_type: KeyType::Private,
                            extractable,
                            algorithm: KeyAlgorithm::Ed25519,
                            usages,
                            raw_bytes: der[16..48].to_vec(),
                        },
                    ));
                }
                "jwk" => {
                    if !key_data.is_obj() {
                        return Err(vm.throw_type_error("JWK keyData must be an object"));
                    }
                    let kty = read_jwk_str_field(vm, key_data, "kty")?;
                    let crv = read_jwk_str_field(vm, key_data, "crv")?;
                    if kty.as_deref() != Some("OKP") || crv.as_deref() != Some("Ed25519") {
                        return Err(throw_dom_exception(
                            vm,
                            "DataError",
                            "Ed25519 JWK must have kty='OKP' and crv='Ed25519'",
                        ));
                    }
                    let x_str = read_jwk_str_field(vm, key_data, "x")?.ok_or_else(|| {
                        throw_dom_exception(vm, "DataError", "Ed25519 JWK missing 'x'")
                    })?;
                    let x_bytes = base64url_decode(&x_str)
                        .map_err(|m| throw_dom_exception(vm, "DataError", m))?;
                    if x_bytes.len() != 32 {
                        return Err(throw_dom_exception(
                            vm,
                            "DataError",
                            "Ed25519 JWK 'x' must decode to 32 bytes",
                        ));
                    }
                    if let Some(d_str) = read_jwk_str_field(vm, key_data, "d")? {
                        let usages = parse_key_usages(vm, usages_val, &["sign"])?;
                        if usages.is_empty() {
                            return Err(throw_dom_exception(
                                vm,
                                "SyntaxError",
                                "Ed25519 private key requires 'sign' usage",
                            ));
                        }
                        validate_jwk_common(vm, key_data, None, extractable, &usages)?;
                        let mut d_bytes = Zeroizing::new(
                            base64url_decode(&d_str)
                                .map_err(|m| throw_dom_exception(vm, "DataError", m))?,
                        );
                        if d_bytes.len() != 32 {
                            return Err(throw_dom_exception(
                                vm,
                                "DataError",
                                "Ed25519 JWK 'd' must decode to 32 bytes",
                            ));
                        }
                        let seed = Zeroizing::new(<[u8; 32]>::try_from(d_bytes.as_slice()).unwrap());
                        let expected_pk = ed25519_public_from_seed(&seed);
                        if !ct_eq(&expected_pk, &x_bytes) {
                            return Err(throw_dom_exception(
                                vm,
                                "DataError",
                                "Ed25519 JWK 'x' does not match public key derived from 'd'",
                            ));
                        }
                        return Ok(alloc_crypto_key(
                            vm,
                            CryptoKeyData {
                                key_type: KeyType::Private,
                                extractable,
                                algorithm: KeyAlgorithm::Ed25519,
                                usages,
                                raw_bytes: std::mem::take(&mut *d_bytes),
                            },
                        ));
                    } else {
                        let usages = parse_key_usages(vm, usages_val, &["verify"])?;
                        validate_jwk_common(vm, key_data, None, extractable, &usages)?;
                        return Ok(alloc_crypto_key(
                            vm,
                            CryptoKeyData {
                                key_type: KeyType::Public,
                                extractable,
                                algorithm: KeyAlgorithm::Ed25519,
                                usages,
                                raw_bytes: x_bytes,
                            },
                        ));
                    }
                }
                _ => {
                    return Err(throw_dom_exception(
                        vm,
                        "NotSupportedError",
                        &format!("Unsupported key format '{format}' for Ed25519"),
                    ));
                }
            }
        }

        Err(throw_dom_exception(
            vm,
            "NotSupportedError",
            &format!("Unsupported algorithm '{name}' for importKey"),
        ))
    })
}

fn subtle_export_key(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 2 {
            return Err(vm.throw_type_error("SubtleCrypto.exportKey requires 2 arguments"));
        }
        let format = to_string_checked(vm, args[0])?;
        let idx = require_crypto_key(vm, args[1])?;
        let key = vm.web_apis_state.crypto_keys[idx].clone();
        if !key.extractable {
            return Err(throw_dom_exception(
                vm,
                "InvalidAccessError",
                "Key is not extractable",
            ));
        }

        match (&key.algorithm, format.as_str()) {
            (
                KeyAlgorithm::Hmac { .. }
                | KeyAlgorithm::AesGcm { .. }
                | KeyAlgorithm::AesCbc { .. }
                | KeyAlgorithm::AesCtr { .. },
                "raw",
            ) => alloc_array_buffer_from_vec(vm, key.raw_bytes.clone()),

            (
                KeyAlgorithm::Hmac { .. }
                | KeyAlgorithm::AesGcm { .. }
                | KeyAlgorithm::AesCbc { .. }
                | KeyAlgorithm::AesCtr { .. },
                "jwk",
            ) => {
                let obj = vm.heap.alloc_plain_obj();
                let set_s = |vm: &mut Vm, prop: &str, val: &str| {
                    let a = vm.interner.intern(prop);
                    let v = Value::from_str_id(vm.heap.alloc_str(val));
                    vm.heap.set_own_prop(obj, a, v);
                };
                set_s(vm, "kty", "oct");
                let k_b64 = base64url_encode(&key.raw_bytes);
                let a_k = vm.interner.intern("k");
                let v_k = Value::from_str_id(vm.heap.alloc_string(k_b64));
                vm.heap.set_own_prop(obj, a_k, v_k);
                if let Some(alg) = key.algorithm.jwk_alg() {
                    set_s(vm, "alg", alg);
                }
                let a_ext = vm.interner.intern("ext");
                vm.heap.set_own_prop(obj, a_ext, Value::from_bool(key.extractable));
                let ops_elems: Vec<Value> = key
                    .usages
                    .iter()
                    .map(|u| Value::from_str_id(vm.heap.alloc_str(u)))
                    .collect();
                let ops_arr = vm.heap.alloc_array(ops_elems);
                let a_ops = vm.interner.intern("key_ops");
                vm.heap
                    .set_own_prop(obj, a_ops, Value::from_obj_id(ops_arr));
                Ok(Value::from_obj_id(obj))
            }

            (KeyAlgorithm::Ed25519, "raw") if key.key_type == KeyType::Public => {
                alloc_array_buffer_from_vec(vm, key.raw_bytes.clone())
            }
            (KeyAlgorithm::Ed25519, "spki") if key.key_type == KeyType::Public => {
                let mut der = Vec::with_capacity(44);
                der.extend_from_slice(&ED25519_SPKI_PREFIX);
                der.extend_from_slice(&key.raw_bytes);
                alloc_array_buffer_from_vec(vm, der)
            }
            (KeyAlgorithm::Ed25519, "pkcs8") if key.key_type == KeyType::Private => {
                let mut der = Vec::with_capacity(48);
                der.extend_from_slice(&ED25519_PKCS8_PREFIX);
                der.extend_from_slice(&key.raw_bytes);
                alloc_array_buffer_from_vec(vm, der)
            }
            (KeyAlgorithm::Ed25519, "jwk") => {
                let obj = vm.heap.alloc_plain_obj();
                let set_s = |vm: &mut Vm, prop: &str, val: &str| {
                    let a = vm.interner.intern(prop);
                    let v = Value::from_str_id(vm.heap.alloc_str(val));
                    vm.heap.set_own_prop(obj, a, v);
                };
                set_s(vm, "kty", "OKP");
                set_s(vm, "crv", "Ed25519");
                if key.key_type == KeyType::Private {
                    let seed =
                        Zeroizing::new(<[u8; 32]>::try_from(key.raw_bytes.as_slice()).unwrap());
                    let pk = ed25519_public_from_seed(&seed);
                    let x_b64 = base64url_encode(&pk);
                    let d_b64 = base64url_encode(seed.as_slice());
                    let a_x = vm.interner.intern("x");
                    let v_x = Value::from_str_id(vm.heap.alloc_string(x_b64));
                    vm.heap.set_own_prop(obj, a_x, v_x);
                    let a_d = vm.interner.intern("d");
                    let v_d = Value::from_str_id(vm.heap.alloc_string(d_b64));
                    vm.heap.set_own_prop(obj, a_d, v_d);
                } else {
                    let x_b64 = base64url_encode(&key.raw_bytes);
                    let a_x = vm.interner.intern("x");
                    let v_x = Value::from_str_id(vm.heap.alloc_string(x_b64));
                    vm.heap.set_own_prop(obj, a_x, v_x);
                }
                let a_ext = vm.interner.intern("ext");
                vm.heap.set_own_prop(obj, a_ext, Value::from_bool(key.extractable));
                let ops_elems: Vec<Value> = key
                    .usages
                    .iter()
                    .map(|u| Value::from_str_id(vm.heap.alloc_str(u)))
                    .collect();
                let ops_arr = vm.heap.alloc_array(ops_elems);
                let a_ops = vm.interner.intern("key_ops");
                vm.heap
                    .set_own_prop(obj, a_ops, Value::from_obj_id(ops_arr));
                Ok(Value::from_obj_id(obj))
            }

            _ => Err(throw_dom_exception(
                vm,
                "NotSupportedError",
                &format!(
                    "Cannot export '{}' ({}) key in format '{format}'",
                    key.algorithm.canonical_name(),
                    key.key_type.as_str()
                ),
            )),
        }
    })
}

// ============================================================================
// SubtleCrypto.sign & verify
// ============================================================================

fn subtle_sign(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 3 {
            return Err(vm.throw_type_error("SubtleCrypto.sign requires 3 arguments"));
        }
        let name = parse_alg_name(vm, args[0])?;
        let idx = require_crypto_key(vm, args[1])?;
        let key = vm.web_apis_state.crypto_keys[idx].clone();
        require_key_usage(vm, &key, "sign")?;
        let data = read_buffer_source(vm, args[2])?;

        match (&key.algorithm, name.as_str()) {
            (KeyAlgorithm::Hmac { hash, .. }, s) if s.eq_ignore_ascii_case("HMAC") => {
                let sig = hmac(*hash, &key.raw_bytes, &data);
                alloc_array_buffer_from_vec(vm, sig)
            }
            (KeyAlgorithm::Ed25519, s)
                if s.eq_ignore_ascii_case("Ed25519") && key.key_type == KeyType::Private =>
            {
                let seed = Zeroizing::new(
                    <[u8; 32]>::try_from(key.raw_bytes.as_slice()).map_err(|_| {
                        throw_dom_exception(vm, "OperationError", "Invalid Ed25519 private key")
                    })?,
                );
                let sig = ed25519_sign(&seed, &data);
                alloc_array_buffer_from_vec(vm, sig.to_vec())
            }
            _ => Err(throw_dom_exception(
                vm,
                "InvalidAccessError",
                &format!(
                    "Key algorithm '{}' does not match sign algorithm '{name}'",
                    key.algorithm.canonical_name()
                ),
            )),
        }
    })
}

fn subtle_verify(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 4 {
            return Err(vm.throw_type_error("SubtleCrypto.verify requires 4 arguments"));
        }
        let name = parse_alg_name(vm, args[0])?;
        let idx = require_crypto_key(vm, args[1])?;
        let key = vm.web_apis_state.crypto_keys[idx].clone();
        require_key_usage(vm, &key, "verify")?;
        let sig = read_buffer_source(vm, args[2])?;
        let data = read_buffer_source(vm, args[3])?;

        match (&key.algorithm, name.as_str()) {
            (KeyAlgorithm::Hmac { hash, .. }, s) if s.eq_ignore_ascii_case("HMAC") => {
                Ok(Value::from_bool(hmac_verify(
                    *hash,
                    &key.raw_bytes,
                    &data,
                    &sig,
                )))
            }
            (KeyAlgorithm::Ed25519, s)
                if s.eq_ignore_ascii_case("Ed25519") && key.key_type == KeyType::Public =>
            {
                Ok(Value::from_bool(ed25519_verify(&key.raw_bytes, &data, &sig)))
            }
            _ => Err(throw_dom_exception(
                vm,
                "InvalidAccessError",
                &format!(
                    "Key algorithm '{}' does not match verify algorithm '{name}'",
                    key.algorithm.canonical_name()
                ),
            )),
        }
    })
}

// ============================================================================
// SubtleCrypto.encrypt & decrypt (AES-GCM, AES-CBC, AES-CTR)
// ============================================================================

fn subtle_encrypt(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 3 {
            return Err(vm.throw_type_error("SubtleCrypto.encrypt requires 3 arguments"));
        }
        let alg_val = args[0];
        let name = parse_alg_name(vm, alg_val)?;
        let idx = require_crypto_key(vm, args[1])?;
        let key = vm.web_apis_state.crypto_keys[idx].clone();
        require_key_usage(vm, &key, "encrypt")?;
        let data = Zeroizing::new(read_buffer_source(vm, args[2])?);

        match (&key.algorithm, name.as_str()) {
            (KeyAlgorithm::AesGcm { .. }, s) if s.eq_ignore_ascii_case("AES-GCM") => {
                let iv_val = get_prop_str(vm, alg_val, "iv")?;
                let iv = read_buffer_source(vm, iv_val)?;
                let aad_val = get_prop_str(vm, alg_val, "additionalData")?;
                let aad = if aad_val.is_undefined() {
                    Vec::new()
                } else {
                    read_buffer_source(vm, aad_val)?
                };
                let tag_len = parse_optional_u32(vm, alg_val, "tagLength")?.unwrap_or(128);
                let out = aes_gcm_encrypt(&key.raw_bytes, &iv, &aad, &data, tag_len)
                    .map_err(|m| throw_dom_exception(vm, "OperationError", m))?;
                alloc_array_buffer_from_vec(vm, out)
            }
            (KeyAlgorithm::AesCbc { .. }, s) if s.eq_ignore_ascii_case("AES-CBC") => {
                let iv_val = get_prop_str(vm, alg_val, "iv")?;
                let iv = read_buffer_source(vm, iv_val)?;
                let out = aes_cbc_encrypt(&key.raw_bytes, &iv, &data)
                    .map_err(|m| throw_dom_exception(vm, "OperationError", m))?;
                alloc_array_buffer_from_vec(vm, out)
            }
            (KeyAlgorithm::AesCtr { .. }, s) if s.eq_ignore_ascii_case("AES-CTR") => {
                let ctr_val = get_prop_str(vm, alg_val, "counter")?;
                let counter = read_buffer_source(vm, ctr_val)?;
                let length = parse_optional_u32(vm, alg_val, "length")?
                    .ok_or_else(|| vm.throw_type_error("AES-CTR requires 'length' parameter"))?;
                let out = aes_ctr_crypt(&key.raw_bytes, &counter, length, &data)
                    .map_err(|m| throw_dom_exception(vm, "OperationError", m))?;
                alloc_array_buffer_from_vec(vm, out)
            }
            _ => Err(throw_dom_exception(
                vm,
                "InvalidAccessError",
                &format!(
                    "Key algorithm '{}' does not match encrypt algorithm '{name}'",
                    key.algorithm.canonical_name()
                ),
            )),
        }
    })
}

fn subtle_decrypt(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 3 {
            return Err(vm.throw_type_error("SubtleCrypto.decrypt requires 3 arguments"));
        }
        let alg_val = args[0];
        let name = parse_alg_name(vm, alg_val)?;
        let idx = require_crypto_key(vm, args[1])?;
        let key = vm.web_apis_state.crypto_keys[idx].clone();
        require_key_usage(vm, &key, "decrypt")?;
        let data = read_buffer_source(vm, args[2])?;

        match (&key.algorithm, name.as_str()) {
            (KeyAlgorithm::AesGcm { .. }, s) if s.eq_ignore_ascii_case("AES-GCM") => {
                let iv_val = get_prop_str(vm, alg_val, "iv")?;
                let iv = read_buffer_source(vm, iv_val)?;
                let aad_val = get_prop_str(vm, alg_val, "additionalData")?;
                let aad = if aad_val.is_undefined() {
                    Vec::new()
                } else {
                    read_buffer_source(vm, aad_val)?
                };
                let tag_len = parse_optional_u32(vm, alg_val, "tagLength")?.unwrap_or(128);
                let out = aes_gcm_decrypt(&key.raw_bytes, &iv, &aad, &data, tag_len)
                    .map_err(|m| throw_dom_exception(vm, "OperationError", m))?;
                alloc_array_buffer_from_vec(vm, out)
            }
            (KeyAlgorithm::AesCbc { .. }, s) if s.eq_ignore_ascii_case("AES-CBC") => {
                let iv_val = get_prop_str(vm, alg_val, "iv")?;
                let iv = read_buffer_source(vm, iv_val)?;
                let out = aes_cbc_decrypt(&key.raw_bytes, &iv, &data)
                    .map_err(|m| throw_dom_exception(vm, "OperationError", m))?;
                alloc_array_buffer_from_vec(vm, out)
            }
            (KeyAlgorithm::AesCtr { .. }, s) if s.eq_ignore_ascii_case("AES-CTR") => {
                let ctr_val = get_prop_str(vm, alg_val, "counter")?;
                let counter = read_buffer_source(vm, ctr_val)?;
                let length = parse_optional_u32(vm, alg_val, "length")?
                    .ok_or_else(|| vm.throw_type_error("AES-CTR requires 'length' parameter"))?;
                let out = aes_ctr_crypt(&key.raw_bytes, &counter, length, &data)
                    .map_err(|m| throw_dom_exception(vm, "OperationError", m))?;
                alloc_array_buffer_from_vec(vm, out)
            }
            _ => Err(throw_dom_exception(
                vm,
                "InvalidAccessError",
                &format!(
                    "Key algorithm '{}' does not match decrypt algorithm '{name}'",
                    key.algorithm.canonical_name()
                ),
            )),
        }
    })
}

// ============================================================================
// SubtleCrypto.deriveBits & deriveKey (PBKDF2 & HKDF)
// ============================================================================

fn derive_raw_bits(
    vm: &mut Vm,
    alg_val: Value,
    base_key: &CryptoKeyData,
    length_bits: usize,
) -> Result<Vec<u8>, Value> {
    if length_bits % 8 != 0 {
        return Err(throw_dom_exception(
            vm,
            "OperationError",
            "Derived bit length must be a multiple of 8",
        ));
    }
    let byte_len = length_bits / 8;
    let name = parse_alg_name(vm, alg_val)?;

    match (&base_key.algorithm, name.as_str()) {
        (KeyAlgorithm::Pbkdf2, s) if s.eq_ignore_ascii_case("PBKDF2") => {
            let salt_val = get_prop_str(vm, alg_val, "salt")?;
            let salt = read_buffer_source(vm, salt_val)?;
            let iterations = parse_optional_u32(vm, alg_val, "iterations")?
                .ok_or_else(|| vm.throw_type_error("PBKDF2 requires 'iterations' parameter"))?;
            let hash_val = get_prop_str(vm, alg_val, "hash")?;
            let hash = parse_hash_alg(vm, hash_val)?;
            pbkdf2(hash, &base_key.raw_bytes, &salt, iterations, byte_len)
                .map_err(|m| throw_dom_exception(vm, "OperationError", m))
        }
        (KeyAlgorithm::Hkdf, s) if s.eq_ignore_ascii_case("HKDF") => {
            let salt_val = get_prop_str(vm, alg_val, "salt")?;
            let salt = read_buffer_source(vm, salt_val)?;
            let info_val = get_prop_str(vm, alg_val, "info")?;
            let info = read_buffer_source(vm, info_val)?;
            let hash_val = get_prop_str(vm, alg_val, "hash")?;
            let hash = parse_hash_alg(vm, hash_val)?;
            hkdf(hash, &base_key.raw_bytes, &salt, &info, byte_len)
                .map_err(|m| throw_dom_exception(vm, "OperationError", m))
        }
        _ => Err(throw_dom_exception(
            vm,
            "InvalidAccessError",
            &format!(
                "Base key algorithm '{}' does not match derivation algorithm '{name}'",
                base_key.algorithm.canonical_name()
            ),
        )),
    }
}

fn subtle_derive_bits(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 3 {
            return Err(vm.throw_type_error("SubtleCrypto.deriveBits requires 3 arguments"));
        }
        let alg_val = args[0];
        let idx = require_crypto_key(vm, args[1])?;
        let base_key = vm.web_apis_state.crypto_keys[idx].clone();
        require_key_usage(vm, &base_key, "deriveBits")?;
        if args[2].is_null() {
            return Err(throw_dom_exception(
                vm,
                "OperationError",
                "deriveBits length cannot be null for PBKDF2/HKDF",
            ));
        }
        let n = to_number_checked(vm, args[2])?;
        if !n.is_finite() || n < 0.0 || n > (u32::MAX as f64) {
            return Err(throw_dom_exception(
                vm,
                "OperationError",
                "Invalid deriveBits length",
            ));
        }
        let bits = n.trunc() as usize;
        let derived = derive_raw_bits(vm, alg_val, &base_key, bits)?;
        alloc_array_buffer_from_vec(vm, derived)
    })
}

fn subtle_derive_key(vm: &mut Vm, _this: Value, args: &[Value]) -> Result<Value, Value> {
    wrap_subtle_promise(vm, |vm| {
        if args.len() < 5 {
            return Err(vm.throw_type_error("SubtleCrypto.deriveKey requires 5 arguments"));
        }
        let alg_val = args[0];
        let idx = require_crypto_key(vm, args[1])?;
        let base_key = vm.web_apis_state.crypto_keys[idx].clone();
        require_key_usage(vm, &base_key, "deriveKey")?;
        let derived_type_val = args[2];
        let extractable = vm.is_truthy(args[3]);
        let usages_val = args[4];
        let target_name = parse_alg_name(vm, derived_type_val)?;

        if target_name.eq_ignore_ascii_case("AES-GCM")
            || target_name.eq_ignore_ascii_case("AES-CBC")
            || target_name.eq_ignore_ascii_case("AES-CTR")
        {
            let usages = parse_key_usages(
                vm,
                usages_val,
                &["encrypt", "decrypt", "wrapKey", "unwrapKey"],
            )?;
            if usages.is_empty() {
                return Err(throw_dom_exception(
                    vm,
                    "SyntaxError",
                    "Derived AES key usages cannot be empty",
                ));
            }
            let bits = parse_optional_u32(vm, derived_type_val, "length")?
                .ok_or_else(|| vm.throw_type_error("derivedKeyType requires 'length' property"))?
                as usize;
            check_aes_key_bits(vm, bits)?;
            let raw = derive_raw_bits(vm, alg_val, &base_key, bits)?;
            let algorithm = if target_name.eq_ignore_ascii_case("AES-GCM") {
                KeyAlgorithm::AesGcm { length_bits: bits }
            } else if target_name.eq_ignore_ascii_case("AES-CBC") {
                KeyAlgorithm::AesCbc { length_bits: bits }
            } else {
                KeyAlgorithm::AesCtr { length_bits: bits }
            };
            return Ok(alloc_crypto_key(
                vm,
                CryptoKeyData {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm,
                    usages,
                    raw_bytes: raw,
                },
            ));
        }

        if target_name.eq_ignore_ascii_case("HMAC") {
            let usages = parse_key_usages(vm, usages_val, &["sign", "verify"])?;
            if usages.is_empty() {
                return Err(throw_dom_exception(
                    vm,
                    "SyntaxError",
                    "Derived HMAC key usages cannot be empty",
                ));
            }
            let hash_val = get_prop_str(vm, derived_type_val, "hash")?;
            let hash = parse_hash_alg(vm, hash_val)?;
            let bits = match parse_optional_u32(vm, derived_type_val, "length")? {
                Some(0) => {
                    return Err(throw_dom_exception(
                        vm,
                        "OperationError",
                        "Derived HMAC key length cannot be 0",
                    ));
                }
                Some(l) => l as usize,
                None => hash.block_len() * 8,
            };
            let raw = derive_raw_bits(vm, alg_val, &base_key, bits)?;
            return Ok(alloc_crypto_key(
                vm,
                CryptoKeyData {
                    key_type: KeyType::Secret,
                    extractable,
                    algorithm: KeyAlgorithm::Hmac {
                        hash,
                        length_bits: bits,
                    },
                    usages,
                    raw_bytes: raw,
                },
            ));
        }

        Err(throw_dom_exception(
            vm,
            "NotSupportedError",
            &format!("Unsupported derivedKeyType '{target_name}'"),
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use zeroize::Zeroize;

    #[test]
    fn crypto_key_data_debug_redacts_secret_and_drop_zeroizes() {
        let secret = vec![0xDE, 0xAD, 0xBE, 0xEF, 0x42, 0x99, 0x11, 0x77];
        let mut key = CryptoKeyData {
            key_type: KeyType::Secret,
            extractable: false,
            algorithm: KeyAlgorithm::AesGcm { length_bits: 256 },
            usages: vec!["encrypt", "decrypt"],
            raw_bytes: secret,
        };

        let dbg = format!("{key:?}");
        assert!(dbg.contains("[REDACTED]"), "Debug must redact raw_bytes: {dbg}");
        assert!(!dbg.contains("222"), "Debug must not leak key byte values: {dbg}");

        // Exercise zeroize on `raw_bytes` and verify the backing allocation is scrubbed
        // (same operation generated by `#[derive(ZeroizeOnDrop)]` in `Drop::drop`).
        key.raw_bytes.zeroize();
        assert!(key.raw_bytes.is_empty());
        assert!(key.raw_bytes.capacity() >= 8);
        let scrubbed = unsafe { std::slice::from_raw_parts(key.raw_bytes.as_ptr(), 8) };
        assert!(
            scrubbed.iter().all(|&b| b == 0),
            "raw_bytes backing memory must be zeroed"
        );
    }
}
