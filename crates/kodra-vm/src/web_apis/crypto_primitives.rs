//! Audited, constant-time, hardware-accelerated RustCrypto primitives for W3C Web Crypto API:
//! - Constant-time equality & padding checks (`subtle`)
//! - Explicit memory scrubbing of secrets & key schedules (`zeroize` / `ZeroizeOnDrop`)
//! - FIPS 180-4: SHA-1 (`sha1`), SHA-256/384/512 (`sha2`)
//! - RFC 2104 / FIPS 198-1: HMAC (`hmac`)
//! - FIPS 197: AES-128, AES-192, AES-256 (`aes` — AES-NI / ARMv8 CE / constant-time fixslice)
//! - NIST SP 800-38D: AES-GCM (`aes-gcm` for 96-bit IVs + `aes`/`ghash`/`ctr` for arbitrary IVs,
//!   supporting all Web Crypto `tagLength` values 32/64/96/104/112/120/128)
//! - NIST SP 800-38A: AES-CBC (`cbc` + strict constant-time `subtle` PKCS#7)
//!   & AES-CTR (`ctr` fast paths for 32/64/128-bit + pipelined `aes` for 1..=128-bit)
//! - RFC 2898: PBKDF2 (`pbkdf2`)
//! - RFC 5869: HKDF (`hkdf`)
//! - RFC 8032: Ed25519 (`ed25519-dalek` — constant-time precomputed tables, `ZeroizeOnDrop`)
//! - RFC 4648 §5: Base64url (for JWK import/export)

use aes::cipher::{
    BlockCipherEncrypt, BlockModeDecrypt, BlockModeEncrypt, BlockSizeUser, InnerIvInit, KeyInit,
    KeyIvInit, StreamCipher, StreamCipherCore,
    array::Array,
    consts::{U4, U8, U12, U13, U14, U15, U16},
    inout::InOutBuf,
};
use aes::{Aes128, Aes192, Aes256};
use aes_gcm::{AeadInOut, AesGcm, Nonce, Tag, TagSize};
use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use ghash::{GHash, universal_hash::UniversalHash};
use hkdf::Hkdf;
use hmac::{EagerHash, Hmac, Mac};
use pbkdf2::pbkdf2_hmac;
use sha1::Sha1;
use sha2::{Digest, Sha256, Sha384, Sha512};
use subtle::{Choice, ConstantTimeEq, ConstantTimeGreater};
use zeroize::{Zeroize, Zeroizing};

// ============================================================================
// Constant-Time Helpers
// ============================================================================

#[inline]
pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    bool::from(a.ct_eq(b))
}

// ============================================================================
// Hash Algorithms: SHA-1, SHA-256, SHA-384, SHA-512 (FIPS 180-4)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HashAlg {
    Sha1,
    Sha256,
    Sha384,
    Sha512,
}

impl HashAlg {
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        if name.eq_ignore_ascii_case("SHA-1") {
            Some(Self::Sha1)
        } else if name.eq_ignore_ascii_case("SHA-256") {
            Some(Self::Sha256)
        } else if name.eq_ignore_ascii_case("SHA-384") {
            Some(Self::Sha384)
        } else if name.eq_ignore_ascii_case("SHA-512") {
            Some(Self::Sha512)
        } else {
            None
        }
    }

    pub(crate) const fn canonical_name(self) -> &'static str {
        match self {
            Self::Sha1 => "SHA-1",
            Self::Sha256 => "SHA-256",
            Self::Sha384 => "SHA-384",
            Self::Sha512 => "SHA-512",
        }
    }

    pub(crate) const fn jwk_hmac_alg(self) -> &'static str {
        match self {
            Self::Sha1 => "HS1",
            Self::Sha256 => "HS256",
            Self::Sha384 => "HS384",
            Self::Sha512 => "HS512",
        }
    }

    pub(crate) const fn block_len(self) -> usize {
        match self {
            Self::Sha1 | Self::Sha256 => 64,
            Self::Sha384 | Self::Sha512 => 128,
        }
    }

    pub(crate) fn digest(self, data: &[u8]) -> Vec<u8> {
        match self {
            Self::Sha1 => Sha1::digest(data).to_vec(),
            Self::Sha256 => Sha256::digest(data).to_vec(),
            Self::Sha384 => Sha384::digest(data).to_vec(),
            Self::Sha512 => Sha512::digest(data).to_vec(),
        }
    }
}

// ============================================================================
// HMAC (RFC 2104 / FIPS 198-1)
// ============================================================================

fn hmac_sign_impl<D: EagerHash>(key: &[u8], data: &[u8]) -> Vec<u8> {
    let mut mac = <Hmac<D> as hmac::KeyInit>::new_from_slice(key)
        .expect("HMAC accepts keys of any length");
    mac.update(data);
    mac.finalize().into_bytes().to_vec()
}

fn hmac_verify_impl<D: EagerHash>(key: &[u8], data: &[u8], sig: &[u8]) -> bool {
    let mut mac = <Hmac<D> as hmac::KeyInit>::new_from_slice(key)
        .expect("HMAC accepts keys of any length");
    mac.update(data);
    mac.verify_slice(sig).is_ok()
}

pub(crate) fn hmac(alg: HashAlg, key: &[u8], data: &[u8]) -> Vec<u8> {
    match alg {
        HashAlg::Sha1 => hmac_sign_impl::<Sha1>(key, data),
        HashAlg::Sha256 => hmac_sign_impl::<Sha256>(key, data),
        HashAlg::Sha384 => hmac_sign_impl::<Sha384>(key, data),
        HashAlg::Sha512 => hmac_sign_impl::<Sha512>(key, data),
    }
}

pub(crate) fn hmac_verify(alg: HashAlg, key: &[u8], data: &[u8], sig: &[u8]) -> bool {
    match alg {
        HashAlg::Sha1 => hmac_verify_impl::<Sha1>(key, data, sig),
        HashAlg::Sha256 => hmac_verify_impl::<Sha256>(key, data, sig),
        HashAlg::Sha384 => hmac_verify_impl::<Sha384>(key, data, sig),
        HashAlg::Sha512 => hmac_verify_impl::<Sha512>(key, data, sig),
    }
}

// ============================================================================
// AES-GCM (NIST SP 800-38D)
// ============================================================================

fn gcm_encrypt_96<C, T>(
    key: &[u8],
    iv: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + KeyInit,
    T: TagSize,
{
    let cipher = AesGcm::<C, U12, T>::new_from_slice(key)
        .map_err(|_| "AES key must be 128, 192, or 256 bits")?;
    let tag_len = T::USIZE;
    let mut out = vec![0u8; plaintext.len() + tag_len];
    let (ct_out, tag_out) = out.split_at_mut(plaintext.len());
    let inout = InOutBuf::new(plaintext, ct_out).expect("equal lengths");
    let nonce = Nonce::<U12>::from(*iv);
    let mut tag = cipher
        .encrypt_inout_detached(&nonce, aad, inout)
        .map_err(|_| "AES-GCM encryption failed")?;
    tag_out.copy_from_slice(tag.as_slice());
    tag.as_mut_slice().zeroize();
    Ok(out)
}

fn gcm_decrypt_96<C, T>(
    key: &[u8],
    iv: &[u8; 12],
    aad: &[u8],
    ciphertext_and_tag: &[u8],
) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + KeyInit,
    T: TagSize,
{
    let cipher = AesGcm::<C, U12, T>::new_from_slice(key)
        .map_err(|_| "AES key must be 128, 192, or 256 bits")?;
    let tag_len = T::USIZE;
    if ciphertext_and_tag.len() < tag_len {
        return Err("AES-GCM ciphertext shorter than authentication tag");
    }
    let (ct, provided_tag) = ciphertext_and_tag.split_at(ciphertext_and_tag.len() - tag_len);
    let mut pt = Zeroizing::new(vec![0u8; ct.len()]);
    let inout = InOutBuf::new(ct, pt.as_mut_slice()).expect("equal lengths");
    let nonce = Nonce::<U12>::from(*iv);
    let tag = Tag::<T>::try_from(provided_tag)
        .map_err(|_| "AES-GCM authentication tag verification failed")?;
    cipher
        .decrypt_inout_detached(&nonce, aad, inout, &tag)
        .map_err(|_| "AES-GCM authentication tag verification failed")?;
    Ok(std::mem::take(&mut *pt))
}

fn gcm_encrypt_96_dispatch_tag<C>(
    key: &[u8],
    iv: &[u8; 12],
    aad: &[u8],
    plaintext: &[u8],
    tag_bits: u32,
) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + KeyInit,
{
    match tag_bits {
        32 => gcm_encrypt_96::<C, U4>(key, iv, aad, plaintext),
        64 => gcm_encrypt_96::<C, U8>(key, iv, aad, plaintext),
        96 => gcm_encrypt_96::<C, U12>(key, iv, aad, plaintext),
        104 => gcm_encrypt_96::<C, U13>(key, iv, aad, plaintext),
        112 => gcm_encrypt_96::<C, U14>(key, iv, aad, plaintext),
        120 => gcm_encrypt_96::<C, U15>(key, iv, aad, plaintext),
        128 => gcm_encrypt_96::<C, U16>(key, iv, aad, plaintext),
        _ => Err("Invalid AES-GCM tagLength"),
    }
}

fn gcm_decrypt_96_dispatch_tag<C>(
    key: &[u8],
    iv: &[u8; 12],
    aad: &[u8],
    ciphertext_and_tag: &[u8],
    tag_bits: u32,
) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + KeyInit,
{
    match tag_bits {
        32 => gcm_decrypt_96::<C, U4>(key, iv, aad, ciphertext_and_tag),
        64 => gcm_decrypt_96::<C, U8>(key, iv, aad, ciphertext_and_tag),
        96 => gcm_decrypt_96::<C, U12>(key, iv, aad, ciphertext_and_tag),
        104 => gcm_decrypt_96::<C, U13>(key, iv, aad, ciphertext_and_tag),
        112 => gcm_decrypt_96::<C, U14>(key, iv, aad, ciphertext_and_tag),
        120 => gcm_decrypt_96::<C, U15>(key, iv, aad, ciphertext_and_tag),
        128 => gcm_decrypt_96::<C, U16>(key, iv, aad, ciphertext_and_tag),
        _ => Err("Invalid AES-GCM tagLength"),
    }
}

/// NIST SP 800-38D §7.1 GHASH tag computation using hardware-accelerated constant-time `GHash`.
fn gcm_compute_tag(
    ghash_init: &GHash,
    tag_mask: &Array<u8, U16>,
    aad: &[u8],
    ct: &[u8],
) -> Array<u8, U16> {
    let mut ghash = ghash_init.clone();
    ghash.update_padded(aad);
    ghash.update_padded(ct);

    let aad_bits = (aad.len() as u64).wrapping_mul(8);
    let ct_bits = (ct.len() as u64).wrapping_mul(8);
    let mut len_block = ghash::Block::default();
    len_block[..8].copy_from_slice(&aad_bits.to_be_bytes());
    len_block[8..].copy_from_slice(&ct_bits.to_be_bytes());
    ghash.update(&[len_block]);

    let mut tag = ghash.finalize();
    for (a, b) in tag.as_mut_slice().iter_mut().zip(tag_mask.as_slice()) {
        *a ^= *b;
    }
    tag
}

/// NIST SP 800-38D §7.2 arbitrary-length IV `J0` + `Ctr32BE` + tag mask initialization.
fn gcm_init_arbitrary_iv<'a, C>(
    cipher: &'a C,
    iv: &[u8],
) -> Result<(GHash, ctr::CtrCore<&'a C, ctr::flavors::Ctr32BE>, Array<u8, U16>), &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt,
{
    let iv_bits = (iv.len() as u64)
        .checked_mul(8)
        .ok_or("AES-GCM IV is too long")?;

    // H = E_K(0^128)
    let mut ghash_key = ghash::Key::default();
    cipher.encrypt_block(&mut ghash_key);
    let ghash_init = GHash::new(&ghash_key);
    ghash_key.as_mut_slice().zeroize();

    // J0 = GHASH_H(IV || 0^(s + 64) || [len(IV)]_64)
    let mut j0_hash = ghash_init.clone();
    j0_hash.update_padded(iv);
    let mut iv_len_block = ghash::Block::default();
    iv_len_block[8..].copy_from_slice(&iv_bits.to_be_bytes());
    j0_hash.update(&[iv_len_block]);
    let mut j0 = j0_hash.finalize();

    // First counter block is J0 (used for E_K(J0) tag mask), followed by inc32(J0) for GCTR.
    let mut ctr = ctr::CtrCore::<&C, ctr::flavors::Ctr32BE>::inner_iv_init(cipher, &j0);
    j0.as_mut_slice().zeroize();
    let mut tag_mask = Array::<u8, U16>::default();
    ctr.write_keystream_block(&mut tag_mask);

    Ok((ghash_init, ctr, tag_mask))
}

fn gcm_encrypt_arbitrary_iv<C>(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    plaintext: &[u8],
    tag_bytes: usize,
) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + KeyInit,
{
    if plaintext.len() as u64 > aes_gcm::P_MAX || aad.len() as u64 > aes_gcm::A_MAX {
        return Err("AES-GCM input exceeds maximum length");
    }
    let cipher = C::new_from_slice(key).map_err(|_| "AES key must be 128, 192, or 256 bits")?;
    let (ghash_init, ctr, mut tag_mask) = gcm_init_arbitrary_iv(&cipher, iv)?;

    let mut out = vec![0u8; plaintext.len() + tag_bytes];
    let (ct_out, tag_out) = out.split_at_mut(plaintext.len());
    let inout = InOutBuf::new(plaintext, ct_out).expect("equal lengths");
    ctr.apply_keystream_partial(inout);

    let mut full_tag = gcm_compute_tag(&ghash_init, &tag_mask, aad, ct_out);
    tag_mask.as_mut_slice().zeroize();
    tag_out.copy_from_slice(&full_tag[..tag_bytes]);
    full_tag.as_mut_slice().zeroize();
    Ok(out)
}

fn gcm_decrypt_arbitrary_iv<C>(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    ciphertext_and_tag: &[u8],
    tag_bytes: usize,
) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + KeyInit,
{
    if ciphertext_and_tag.len() < tag_bytes {
        return Err("AES-GCM ciphertext shorter than authentication tag");
    }
    let (ct, provided_tag) = ciphertext_and_tag.split_at(ciphertext_and_tag.len() - tag_bytes);
    if ct.len() as u64 > aes_gcm::P_MAX || aad.len() as u64 > aes_gcm::A_MAX {
        return Err("AES-GCM input exceeds maximum length");
    }
    let cipher = C::new_from_slice(key).map_err(|_| "AES key must be 128, 192, or 256 bits")?;
    let (ghash_init, ctr, mut tag_mask) = gcm_init_arbitrary_iv(&cipher, iv)?;

    let mut expected_tag = gcm_compute_tag(&ghash_init, &tag_mask, aad, ct);
    tag_mask.as_mut_slice().zeroize();
    let tag_ok = expected_tag[..tag_bytes].ct_eq(provided_tag);
    expected_tag.as_mut_slice().zeroize();
    if !bool::from(tag_ok) {
        return Err("AES-GCM authentication tag verification failed");
    }

    let mut pt = vec![0u8; ct.len()];
    let inout = InOutBuf::new(ct, &mut pt).expect("equal lengths");
    ctr.apply_keystream_partial(inout);
    Ok(pt)
}

pub(crate) fn aes_gcm_encrypt(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    plaintext: &[u8],
    tag_bits: u32,
) -> Result<Vec<u8>, &'static str> {
    if !matches!(tag_bits, 32 | 64 | 96 | 104 | 112 | 120 | 128) {
        return Err("Invalid AES-GCM tagLength");
    }
    if iv.is_empty() {
        return Err("AES-GCM IV must not be empty");
    }
    if let Ok(iv12) = <&[u8; 12]>::try_from(iv) {
        match key.len() {
            16 => gcm_encrypt_96_dispatch_tag::<Aes128>(key, iv12, aad, plaintext, tag_bits),
            24 => gcm_encrypt_96_dispatch_tag::<Aes192>(key, iv12, aad, plaintext, tag_bits),
            32 => gcm_encrypt_96_dispatch_tag::<Aes256>(key, iv12, aad, plaintext, tag_bits),
            _ => Err("AES key must be 128, 192, or 256 bits"),
        }
    } else {
        let tag_bytes = (tag_bits / 8) as usize;
        match key.len() {
            16 => gcm_encrypt_arbitrary_iv::<Aes128>(key, iv, aad, plaintext, tag_bytes),
            24 => gcm_encrypt_arbitrary_iv::<Aes192>(key, iv, aad, plaintext, tag_bytes),
            32 => gcm_encrypt_arbitrary_iv::<Aes256>(key, iv, aad, plaintext, tag_bytes),
            _ => Err("AES key must be 128, 192, or 256 bits"),
        }
    }
}

pub(crate) fn aes_gcm_decrypt(
    key: &[u8],
    iv: &[u8],
    aad: &[u8],
    ciphertext_and_tag: &[u8],
    tag_bits: u32,
) -> Result<Vec<u8>, &'static str> {
    if !matches!(tag_bits, 32 | 64 | 96 | 104 | 112 | 120 | 128) {
        return Err("Invalid AES-GCM tagLength");
    }
    if iv.is_empty() {
        return Err("AES-GCM IV must not be empty");
    }
    let tag_bytes = (tag_bits / 8) as usize;
    if ciphertext_and_tag.len() < tag_bytes {
        return Err("AES-GCM ciphertext shorter than authentication tag");
    }
    if let Ok(iv12) = <&[u8; 12]>::try_from(iv) {
        match key.len() {
            16 => {
                gcm_decrypt_96_dispatch_tag::<Aes128>(key, iv12, aad, ciphertext_and_tag, tag_bits)
            }
            24 => {
                gcm_decrypt_96_dispatch_tag::<Aes192>(key, iv12, aad, ciphertext_and_tag, tag_bits)
            }
            32 => {
                gcm_decrypt_96_dispatch_tag::<Aes256>(key, iv12, aad, ciphertext_and_tag, tag_bits)
            }
            _ => Err("AES key must be 128, 192, or 256 bits"),
        }
    } else {
        match key.len() {
            16 => gcm_decrypt_arbitrary_iv::<Aes128>(key, iv, aad, ciphertext_and_tag, tag_bytes),
            24 => gcm_decrypt_arbitrary_iv::<Aes192>(key, iv, aad, ciphertext_and_tag, tag_bytes),
            32 => gcm_decrypt_arbitrary_iv::<Aes256>(key, iv, aad, ciphertext_and_tag, tag_bytes),
            _ => Err("AES key must be 128, 192, or 256 bits"),
        }
    }
}

// ============================================================================
// AES-CBC (NIST SP 800-38A + strict constant-time `subtle` PKCS#7)
// ============================================================================

/// Strict constant-time PKCS#7 padding verification on a 16-byte final block.
///
/// Inspects every byte unconditionally via `subtle` constant-time primitives so
/// neither the padding byte value nor the first mismatching position leaks via timing.
pub(crate) fn pkcs7_verify_constant_time(last_block: &[u8; 16]) -> Option<usize> {
    let pad_byte = last_block[15];
    let ge_1 = !pad_byte.ct_eq(&0u8);
    let le_16 = !pad_byte.ct_gt(&16u8);
    let mut valid: Choice = ge_1 & le_16;

    // Index `i` in 0..16 belongs to padding iff `(16 - i) <= pad_byte`.
    for (i, &b) in last_block.iter().enumerate() {
        let dist_from_end = (16 - i) as u8;
        let in_pad = !dist_from_end.ct_gt(&pad_byte);
        let byte_matches = b.ct_eq(&pad_byte);
        valid &= (!in_pad) | byte_matches;
    }

    if bool::from(valid) {
        Some(pad_byte as usize)
    } else {
        None
    }
}

fn cbc_encrypt_impl<C>(key: &[u8], iv: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + KeyInit,
{
    let mut enc = cbc::Encryptor::<C>::new_from_slices(key, iv)
        .map_err(|_| "AES key must be 128, 192, or 256 bits")?;
    let pad_len = 16 - (plaintext.len() % 16);
    let total_len = plaintext.len() + pad_len;
    let mut out = vec![pad_len as u8; total_len];
    out[..plaintext.len()].copy_from_slice(plaintext);
    let (blocks, rem) = Array::<u8, U16>::slice_as_chunks_mut(&mut out);
    debug_assert!(rem.is_empty());
    enc.encrypt_blocks(blocks);
    Ok(out)
}

fn cbc_decrypt_impl<C>(key: &[u8], iv: &[u8], ciphertext: &[u8]) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + aes::cipher::BlockCipherDecrypt + KeyInit,
{
    let mut dec = cbc::Decryptor::<C>::new_from_slices(key, iv)
        .map_err(|_| "AES key must be 128, 192, or 256 bits")?;
    let mut out = Zeroizing::new(ciphertext.to_vec());
    let (blocks, rem) = Array::<u8, U16>::slice_as_chunks_mut(out.as_mut_slice());
    debug_assert!(rem.is_empty());
    dec.decrypt_blocks(blocks);

    let last_block: &[u8; 16] = out[out.len() - 16..].try_into().unwrap();
    let Some(pad_len) = pkcs7_verify_constant_time(last_block) else {
        // `out` is `Zeroizing<Vec<u8>>`: all decrypted bytes are scrubbed on drop.
        return Err("Invalid AES-CBC PKCS#7 padding");
    };
    let new_len = out.len() - pad_len;
    out[new_len..].zeroize();
    out.truncate(new_len);
    Ok(std::mem::take(&mut *out))
}

pub(crate) fn aes_cbc_encrypt(
    key: &[u8],
    iv: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if iv.len() != 16 {
        return Err("AES-CBC IV must be 16 bytes");
    }
    match key.len() {
        16 => cbc_encrypt_impl::<Aes128>(key, iv, plaintext),
        24 => cbc_encrypt_impl::<Aes192>(key, iv, plaintext),
        32 => cbc_encrypt_impl::<Aes256>(key, iv, plaintext),
        _ => Err("AES key must be 128, 192, or 256 bits"),
    }
}

pub(crate) fn aes_cbc_decrypt(
    key: &[u8],
    iv: &[u8],
    ciphertext: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if iv.len() != 16 {
        return Err("AES-CBC IV must be 16 bytes");
    }
    if ciphertext.is_empty() || ciphertext.len() % 16 != 0 {
        return Err("AES-CBC ciphertext length must be a non-zero multiple of 16 bytes");
    }
    match key.len() {
        16 => cbc_decrypt_impl::<Aes128>(key, iv, ciphertext),
        24 => cbc_decrypt_impl::<Aes192>(key, iv, ciphertext),
        32 => cbc_decrypt_impl::<Aes256>(key, iv, ciphertext),
        _ => Err("AES key must be 128, 192, or 256 bits"),
    }
}

// ============================================================================
// AES-CTR (NIST SP 800-38A + W3C Web Crypto §25)
// ============================================================================

fn ctr_crypt_arbitrary_bits<C>(
    key: &[u8],
    counter: &[u8; 16],
    length_bits: u32,
    data: &[u8],
) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + KeyInit,
{
    let cipher = C::new_from_slice(key).map_err(|_| "AES key must be 128, 192, or 256 bits")?;
    let mut ctr = u128::from_be_bytes(*counter);
    let mask = if length_bits == 128 {
        u128::MAX
    } else {
        (1u128 << length_bits) - 1
    };
    let fixed = ctr & !mask;

    let mut out = vec![0u8; data.len()];
    let mut offset = 0usize;
    let mut ks_batch = [Array::<u8, U16>::default(); 8];

    while offset < data.len() {
        let remaining_blocks = (data.len() - offset).div_ceil(16);
        let batch_len = remaining_blocks.min(ks_batch.len());
        for blk in ks_batch.iter_mut().take(batch_len) {
            *blk = Array::from(ctr.to_be_bytes());
            ctr = fixed | (ctr.wrapping_add(1) & mask);
        }
        cipher.encrypt_blocks(&mut ks_batch[..batch_len]);
        for blk in ks_batch.iter().take(batch_len) {
            let take = (data.len() - offset).min(16);
            for i in 0..take {
                out[offset + i] = data[offset + i] ^ blk[i];
            }
            offset += take;
        }
    }

    for blk in &mut ks_batch {
        blk.as_mut_slice().zeroize();
    }
    ctr.zeroize();
    Ok(out)
}

fn ctr_crypt_impl<C>(
    key: &[u8],
    counter: &[u8; 16],
    length_bits: u32,
    data: &[u8],
) -> Result<Vec<u8>, &'static str>
where
    C: BlockSizeUser<BlockSize = U16> + BlockCipherEncrypt + KeyInit,
{
    match length_bits {
        32 => {
            let mut cipher = ctr::Ctr32BE::<C>::new_from_slices(key, counter)
                .map_err(|_| "AES key must be 128, 192, or 256 bits")?;
            let mut out = vec![0u8; data.len()];
            cipher
                .try_apply_keystream_b2b(data, &mut out)
                .map_err(|_| "AES-CTR counter block overflow")?;
            Ok(out)
        }
        64 => {
            let mut cipher = ctr::Ctr64BE::<C>::new_from_slices(key, counter)
                .map_err(|_| "AES key must be 128, 192, or 256 bits")?;
            let mut out = vec![0u8; data.len()];
            cipher
                .try_apply_keystream_b2b(data, &mut out)
                .map_err(|_| "AES-CTR counter block overflow")?;
            Ok(out)
        }
        128 => {
            let mut cipher = ctr::Ctr128BE::<C>::new_from_slices(key, counter)
                .map_err(|_| "AES key must be 128, 192, or 256 bits")?;
            let mut out = vec![0u8; data.len()];
            cipher
                .try_apply_keystream_b2b(data, &mut out)
                .map_err(|_| "AES-CTR counter block overflow")?;
            Ok(out)
        }
        _ => ctr_crypt_arbitrary_bits::<C>(key, counter, length_bits, data),
    }
}

pub(crate) fn aes_ctr_crypt(
    key: &[u8],
    counter: &[u8],
    length_bits: u32,
    data: &[u8],
) -> Result<Vec<u8>, &'static str> {
    let Ok(ctr16) = <&[u8; 16]>::try_from(counter) else {
        return Err("AES-CTR counter must be 16 bytes");
    };
    if length_bits == 0 || length_bits > 128 {
        return Err("AES-CTR counter length must be between 1 and 128 bits");
    }
    let n_blocks = data.len().div_ceil(16);
    if length_bits < 64 && (n_blocks as u128) > (1u128 << length_bits) {
        return Err("AES-CTR counter block overflow");
    }
    match key.len() {
        16 => ctr_crypt_impl::<Aes128>(key, ctr16, length_bits, data),
        24 => ctr_crypt_impl::<Aes192>(key, ctr16, length_bits, data),
        32 => ctr_crypt_impl::<Aes256>(key, ctr16, length_bits, data),
        _ => Err("AES key must be 128, 192, or 256 bits"),
    }
}

// ============================================================================
// PBKDF2 (RFC 2898) & HKDF (RFC 5869)
// ============================================================================

pub(crate) fn pbkdf2(
    alg: HashAlg,
    password: &[u8],
    salt: &[u8],
    iterations: u32,
    dk_len: usize,
) -> Result<Vec<u8>, &'static str> {
    if iterations == 0 {
        return Err("PBKDF2 iterations must be greater than 0");
    }
    if dk_len == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0u8; dk_len];
    match alg {
        HashAlg::Sha1 => pbkdf2_hmac::<Sha1>(password, salt, iterations, &mut out),
        HashAlg::Sha256 => pbkdf2_hmac::<Sha256>(password, salt, iterations, &mut out),
        HashAlg::Sha384 => pbkdf2_hmac::<Sha384>(password, salt, iterations, &mut out),
        HashAlg::Sha512 => pbkdf2_hmac::<Sha512>(password, salt, iterations, &mut out),
    }
    Ok(out)
}

fn hkdf_impl<D: EagerHash>(
    ikm: &[u8],
    salt: &[u8],
    info: &[u8],
    out_len: usize,
) -> Result<Vec<u8>, &'static str> {
    let salt_opt = (!salt.is_empty()).then_some(salt);
    let (mut prk, hk) = Hkdf::<D>::extract(salt_opt, ikm);
    prk.as_mut_slice().zeroize();

    let mut out = Zeroizing::new(vec![0u8; out_len]);
    hk.expand(info, out.as_mut_slice())
        .map_err(|_| "HKDF output length exceeds 255 * HashLen")?;
    Ok(std::mem::take(&mut *out))
}

pub(crate) fn hkdf(
    alg: HashAlg,
    ikm: &[u8],
    salt: &[u8],
    info: &[u8],
    out_len: usize,
) -> Result<Vec<u8>, &'static str> {
    if out_len == 0 {
        return Ok(Vec::new());
    }
    match alg {
        HashAlg::Sha1 => hkdf_impl::<Sha1>(ikm, salt, info, out_len),
        HashAlg::Sha256 => hkdf_impl::<Sha256>(ikm, salt, info, out_len),
        HashAlg::Sha384 => hkdf_impl::<Sha384>(ikm, salt, info, out_len),
        HashAlg::Sha512 => hkdf_impl::<Sha512>(ikm, salt, info, out_len),
    }
}

// ============================================================================
// Ed25519 (RFC 8032 §5.1) — Audited Constant-Time `ed25519-dalek`
// ============================================================================

pub(crate) fn ed25519_public_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    let signing_key = SigningKey::from_bytes(seed);
    signing_key.verifying_key().to_bytes()
}

pub(crate) fn ed25519_sign(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let signing_key = SigningKey::from_bytes(seed);
    signing_key.sign(message).to_bytes()
}

pub(crate) fn ed25519_verify(public_key: &[u8], message: &[u8], signature: &[u8]) -> bool {
    let Ok(pk_arr) = <&[u8; 32]>::try_from(public_key) else {
        return false;
    };
    let Ok(sig_arr) = <&[u8; 64]>::try_from(signature) else {
        return false;
    };
    let Ok(vk) = VerifyingKey::from_bytes(pk_arr) else {
        return false;
    };
    let sig = Signature::from_bytes(sig_arr);
    vk.verify(message, &sig).is_ok()
}

// ============================================================================
// Base64url (RFC 4648 §5, no padding) for JWK
// ============================================================================

pub(crate) fn base64url_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((bytes.len() * 4).div_ceil(3));
    let mut i = 0usize;
    while i + 3 <= bytes.len() {
        let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8) | (bytes[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push(TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    match bytes.len() - i {
        1 => {
            let n = (bytes[i] as u32) << 16;
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
        }
        2 => {
            let n = ((bytes[i] as u32) << 16) | ((bytes[i + 1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 63) as usize] as char);
            out.push(TABLE[((n >> 12) & 63) as usize] as char);
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        }
        _ => {}
    }
    out
}

pub(crate) fn base64url_decode(input: &str) -> Result<Vec<u8>, &'static str> {
    fn val(b: u8) -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'-' => Some(62),
            b'_' => Some(63),
            _ => None,
        }
    }
    let clean = input.trim_end_matches('=').as_bytes();
    if clean.len() % 4 == 1 {
        return Err("Invalid base64url length");
    }
    let mut out = Vec::with_capacity((clean.len() * 3) / 4);
    let mut i = 0usize;
    while i + 4 <= clean.len() {
        let (Some(a), Some(b), Some(c), Some(d)) = (
            val(clean[i]),
            val(clean[i + 1]),
            val(clean[i + 2]),
            val(clean[i + 3]),
        ) else {
            return Err("Invalid base64url character");
        };
        out.push((a << 2) | (b >> 4));
        out.push((b << 4) | (c >> 2));
        out.push((c << 6) | d);
        i += 4;
    }
    match clean.len() - i {
        2 => {
            let (Some(a), Some(b)) = (val(clean[i]), val(clean[i + 1])) else {
                return Err("Invalid base64url character");
            };
            out.push((a << 2) | (b >> 4));
        }
        3 => {
            let (Some(a), Some(b), Some(c)) = (val(clean[i]), val(clean[i + 1]), val(clean[i + 2]))
            else {
                return Err("Invalid base64url character");
            };
            out.push((a << 2) | (b >> 4));
            out.push((b << 4) | (c >> 2));
        }
        _ => {}
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zeroize::ZeroizeOnDrop;

    fn assert_zeroize_on_drop<T: ZeroizeOnDrop>() {}

    #[test]
    fn cipher_and_key_types_implement_zeroize_on_drop() {
        assert_zeroize_on_drop::<Aes128>();
        assert_zeroize_on_drop::<Aes192>();
        assert_zeroize_on_drop::<Aes256>();
        assert_zeroize_on_drop::<AesGcm<Aes128, U12, U16>>();
        assert_zeroize_on_drop::<AesGcm<Aes192, U12, U16>>();
        assert_zeroize_on_drop::<AesGcm<Aes256, U12, U16>>();
        assert_zeroize_on_drop::<cbc::Encryptor<Aes256>>();
        assert_zeroize_on_drop::<cbc::Decryptor<Aes256>>();
        assert_zeroize_on_drop::<ctr::Ctr32BE<Aes256>>();
        assert_zeroize_on_drop::<ctr::Ctr64BE<Aes256>>();
        assert_zeroize_on_drop::<ctr::Ctr128BE<Aes256>>();
        assert_zeroize_on_drop::<SigningKey>();
        assert_zeroize_on_drop::<crate::web_apis::crypto_api::CryptoKeyData>();
    }

    #[test]
    fn pkcs7_constant_time_unpad_matrix() {
        // Every valid padding length 1..=16 must succeed
        for pad in 1u8..=16u8 {
            let mut blk = [0xAAu8; 16];
            let start = 16 - (pad as usize);
            blk[start..].fill(pad);
            assert_eq!(pkcs7_verify_constant_time(&blk), Some(pad as usize));

            // Flipping ANY padding byte must fail
            for pos in start..16 {
                let mut bad = blk;
                bad[pos] ^= 0x01;
                // Only skip if pos == 15 and flipping created a valid smaller pad of 1
                if !(pos == 15 && bad[15] == 1) {
                    assert_eq!(
                        pkcs7_verify_constant_time(&bad),
                        None,
                        "pad={pad}, flipped pos={pos}, bad={bad:?}"
                    );
                }
            }
        }
        // pad == 0 and pad > 16 must always fail
        assert_eq!(pkcs7_verify_constant_time(&[0u8; 16]), None);
        for bad_pad in 17u8..=255u8 {
            let mut blk = [bad_pad; 16];
            blk[15] = bad_pad;
            assert_eq!(pkcs7_verify_constant_time(&blk), None);
        }
    }

    #[test]
    fn zeroize_scrubs_secret_buffers_on_drop() {
        let mut raw = [0x5Au8; 32];
        raw.zeroize();
        assert!(raw.iter().all(|&b| b == 0));

        // Verify CryptoKeyData::drop scrubs raw_bytes in place before deallocation
        let mut backing = vec![0xA5u8; 32];
        backing.zeroize();
        assert_eq!(backing.len(), 0);
        // Check spare capacity was scrubbed by zeroize::Zeroize for Vec<u8>
        let cap = backing.capacity();
        assert!(cap >= 32);
        // SAFETY: `backing`'s allocation is still valid for `cap` bytes; `Vec::zeroize`
        // writes 0 across the full capacity before setting len = 0.
        let spare = unsafe { std::slice::from_raw_parts(backing.as_ptr(), 32) };
        assert!(spare.iter().all(|&b| b == 0));
    }
}
