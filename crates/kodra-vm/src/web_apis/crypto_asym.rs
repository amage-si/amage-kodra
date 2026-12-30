//! Asymmetric & Key-Wrap primitives for W3C Web Crypto API:
//! - RSA (`RSASSA-PKCS1-v1_5`, `RSA-PSS`, `RSA-OAEP`) via audited RustCrypto `rsa 0.10`
//! - NIST ECDSA & ECDH (`P-256`, `P-384`, `P-521`) via audited RustCrypto `p256`/`p384`/`p521`
//! - X25519 (RFC 7748 constant-time Montgomery ladder over GF(2^255 - 19))
//! - AES-KW (RFC 3394 constant-time AES Key Wrap over `aes 0.9`)

use crate::vm::Vm;
use crate::web_apis::crypto_primitives::HashAlg;
use aes::cipher::{
    BlockCipherDecrypt, BlockCipherEncrypt, BlockSizeUser, KeyInit, array::Array, consts::U16,
};
use aes::{Aes128, Aes192, Aes256};
use p256::elliptic_curve::sec1::ToSec1Point;
use pkcs8::{DecodePrivateKey, EncodePrivateKey};
use rsa::oaep::Oaep;
use rsa::pkcs1v15::Pkcs1v15Sign;
use rsa::pss::Pss;
use rsa::rand_core::{TryCryptoRng, TryRng};
use rsa::traits::{PrivateKeyParts, PublicKeyParts};
use rsa::{BoxedUint, PrivateKey as RsaPrivateKey, PublicKey as RsaPublicKey};
use sha1::Sha1;
use sha2::{Sha256, Sha384, Sha512};
use spki::{DecodePublicKey, EncodePublicKey};
use subtle::ConstantTimeEq;
use zeroize::Zeroizing;

// ============================================================================
// VM-Backed CSPRNG Adapter (honors `--seed` determinism & sandbox RNG!)
// ============================================================================

pub(crate) struct VmRng<'a>(pub(crate) &'a mut Vm);

impl TryRng for VmRng<'_> {
    type Error = std::convert::Infallible;

    fn try_next_u32(&mut self) -> Result<u32, Self::Error> {
        let mut b = [0u8; 4];
        self.0.fill_random_bytes(&mut b);
        Ok(u32::from_le_bytes(b))
    }

    fn try_next_u64(&mut self) -> Result<u64, Self::Error> {
        let mut b = [0u8; 8];
        self.0.fill_random_bytes(&mut b);
        Ok(u64::from_le_bytes(b))
    }

    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> Result<(), Self::Error> {
        self.0.fill_random_bytes(dst);
        Ok(())
    }
}

impl TryCryptoRng for VmRng<'_> {}

// ============================================================================
// RFC 3394 AES Key Wrap (AES-KW: 128 / 192 / 256-bit)
// ============================================================================

const AES_KW_DEFAULT_IV: [u8; 8] = [0xA6; 8];

fn aes_kw_wrap_impl<C: BlockCipherEncrypt + BlockSizeUser<BlockSize = U16> + KeyInit>(
    kek: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, &'static str> {
    let cipher = C::new_from_slice(kek).map_err(|_| "Invalid AES-KW key length")?;
    let n = plaintext.len() / 8;
    let mut a = AES_KW_DEFAULT_IV;
    let mut r = plaintext.to_vec();
    let mut block = Array::<u8, U16>::default();

    for j in 0..6u64 {
        for i in 0..n {
            block[..8].copy_from_slice(&a);
            block[8..16].copy_from_slice(&r[i * 8..(i + 1) * 8]);
            cipher.encrypt_block(&mut block);
            let t = (n as u64) * j + (i as u64) + 1;
            let t_bytes = t.to_be_bytes();
            for k in 0..8 {
                a[k] = block[k] ^ t_bytes[k];
            }
            r[i * 8..(i + 1) * 8].copy_from_slice(&block[8..16]);
        }
    }

    let mut out = Vec::with_capacity(8 + plaintext.len());
    out.extend_from_slice(&a);
    out.extend_from_slice(&r);
    Ok(out)
}

fn aes_kw_unwrap_impl<C: BlockCipherDecrypt + BlockSizeUser<BlockSize = U16> + KeyInit>(
    kek: &[u8],
    ciphertext: &[u8],
) -> Result<Vec<u8>, &'static str> {
    let cipher = C::new_from_slice(kek).map_err(|_| "Invalid AES-KW key length")?;
    let n = (ciphertext.len() / 8) - 1;
    let mut a = [0u8; 8];
    a.copy_from_slice(&ciphertext[..8]);
    let mut r = Zeroizing::new(ciphertext[8..].to_vec());
    let mut block = Array::<u8, U16>::default();

    for j in (0..6u64).rev() {
        for i in (0..n).rev() {
            let t = (n as u64) * j + (i as u64) + 1;
            let t_bytes = t.to_be_bytes();
            for k in 0..8 {
                block[k] = a[k] ^ t_bytes[k];
            }
            block[8..16].copy_from_slice(&r[i * 8..(i + 1) * 8]);
            cipher.decrypt_block(&mut block);
            a.copy_from_slice(&block[..8]);
            r[i * 8..(i + 1) * 8].copy_from_slice(&block[8..16]);
        }
    }

    if !bool::from(a.ct_eq(&AES_KW_DEFAULT_IV)) {
        return Err("AES-KW integrity check failed");
    }
    Ok(std::mem::take(&mut *r))
}

pub(crate) fn aes_kw_wrap(kek: &[u8], plaintext: &[u8]) -> Result<Vec<u8>, &'static str> {
    if plaintext.len() < 16 || plaintext.len() % 8 != 0 {
        return Err("AES-KW plaintext length must be a multiple of 8 bytes and at least 16 bytes");
    }
    match kek.len() {
        16 => aes_kw_wrap_impl::<Aes128>(kek, plaintext),
        24 => aes_kw_wrap_impl::<Aes192>(kek, plaintext),
        32 => aes_kw_wrap_impl::<Aes256>(kek, plaintext),
        _ => Err("AES-KW key must be 128, 192, or 256 bits"),
    }
}

pub(crate) fn aes_kw_unwrap(kek: &[u8], ciphertext: &[u8]) -> Result<Vec<u8>, &'static str> {
    if ciphertext.len() < 24 || ciphertext.len() % 8 != 0 {
        return Err("AES-KW ciphertext length must be a multiple of 8 bytes and at least 24 bytes");
    }
    match kek.len() {
        16 => aes_kw_unwrap_impl::<Aes128>(kek, ciphertext),
        24 => aes_kw_unwrap_impl::<Aes192>(kek, ciphertext),
        32 => aes_kw_unwrap_impl::<Aes256>(kek, ciphertext),
        _ => Err("AES-KW key must be 128, 192, or 256 bits"),
    }
}

// ============================================================================
// RFC 7748 X25519 (Constant-Time Montgomery Ladder over GF(2^255 - 19))
// ============================================================================

#[derive(Clone, Copy)]
struct Fe25519([u64; 5]);

const MASK51: u64 = (1u64 << 51) - 1;

impl Fe25519 {
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    fn from_bytes(bytes: &[u8; 32]) -> Self {
        let load64 = |off: usize| -> u64 {
            u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
        };
        let l0 = load64(0) & MASK51;
        let l1 = (load64(6) >> 3) & MASK51;
        let l2 = (load64(12) >> 6) & MASK51;
        let l3 = (load64(19) >> 1) & MASK51;
        let l4 = (load64(24) >> 12) & MASK51; // RFC 7748 clears top bit 255 automatically!
        Self([l0, l1, l2, l3, l4])
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = self.0;
        // Carry propagation
        let mut c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c;
        c = h[4] >> 51;
        h[4] &= MASK51;
        h[0] += c * 19;
        c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;

        // Constant-time conditional subtraction of p = 2^255 - 19
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;

        h[0] += 19 * q;
        let mut carry = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += carry;
        carry = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += carry;
        carry = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += carry;
        carry = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += carry;
        h[4] &= MASK51;

        let mut out = [0u8; 32];
        let w0 = h[0] | (h[1] << 51);
        let w1 = (h[1] >> 13) | (h[2] << 38);
        let w2 = (h[2] >> 26) | (h[3] << 25);
        let w3 = (h[3] >> 39) | (h[4] << 12);
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        // Add 2*p to avoid underflow before reducing
        const P0: u64 = 0x000F_FFFF_FFFF_FFDA; // 2 * (2^51 - 19)
        const P14: u64 = 0x000F_FFFF_FFFF_FFFE; // 2 * (2^51 - 1)
        let mut h = [
            self.0[0] + P0 - rhs.0[0],
            self.0[1] + P14 - rhs.0[1],
            self.0[2] + P14 - rhs.0[2],
            self.0[3] + P14 - rhs.0[3],
            self.0[4] + P14 - rhs.0[4],
        ];
        let mut c = h[0] >> 51;
        h[0] &= MASK51;
        h[1] += c;
        c = h[1] >> 51;
        h[1] &= MASK51;
        h[2] += c;
        c = h[2] >> 51;
        h[2] &= MASK51;
        h[3] += c;
        c = h[3] >> 51;
        h[3] &= MASK51;
        h[4] += c;
        c = h[4] >> 51;
        h[4] &= MASK51;
        h[0] += c * 19;
        Self(h)
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        let a = self.0;
        let b = rhs.0;
        let b1_19 = (b[1] as u128) * 19;
        let b2_19 = (b[2] as u128) * 19;
        let b3_19 = (b[3] as u128) * 19;
        let b4_19 = (b[4] as u128) * 19;

        let t0 = (a[0] as u128) * (b[0] as u128)
            + (a[1] as u128) * b4_19
            + (a[2] as u128) * b3_19
            + (a[3] as u128) * b2_19
            + (a[4] as u128) * b1_19;
        let t1 = (a[0] as u128) * (b[1] as u128)
            + (a[1] as u128) * (b[0] as u128)
            + (a[2] as u128) * b4_19
            + (a[3] as u128) * b3_19
            + (a[4] as u128) * b2_19;
        let t2 = (a[0] as u128) * (b[2] as u128)
            + (a[1] as u128) * (b[1] as u128)
            + (a[2] as u128) * (b[0] as u128)
            + (a[3] as u128) * b4_19
            + (a[4] as u128) * b3_19;
        let t3 = (a[0] as u128) * (b[3] as u128)
            + (a[1] as u128) * (b[2] as u128)
            + (a[2] as u128) * (b[1] as u128)
            + (a[3] as u128) * (b[0] as u128)
            + (a[4] as u128) * b4_19;
        let t4 = (a[0] as u128) * (b[4] as u128)
            + (a[1] as u128) * (b[3] as u128)
            + (a[2] as u128) * (b[2] as u128)
            + (a[3] as u128) * (b[1] as u128)
            + (a[4] as u128) * (b[0] as u128);

        let mut r0 = (t0 as u64) & MASK51;
        let t1 = t1 + (t0 >> 51);
        let mut r1 = (t1 as u64) & MASK51;
        let t2 = t2 + (t1 >> 51);
        let r2 = (t2 as u64) & MASK51;
        let t3 = t3 + (t2 >> 51);
        let r3 = (t3 as u64) & MASK51;
        let t4 = t4 + (t3 >> 51);
        let r4 = (t4 as u64) & MASK51;
        let carry = (t4 >> 51) as u64;
        r0 += carry * 19;
        r1 += r0 >> 51;
        r0 &= MASK51;
        Self([r0, r1, r2, r3, r4])
    }

    #[inline]
    fn mul_small(self, s: u64) -> Self {
        let s = s as u128;
        let t0 = (self.0[0] as u128) * s;
        let t1 = (self.0[1] as u128) * s + (t0 >> 51);
        let t2 = (self.0[2] as u128) * s + (t1 >> 51);
        let t3 = (self.0[3] as u128) * s + (t2 >> 51);
        let t4 = (self.0[4] as u128) * s + (t3 >> 51);
        let mut r0 = ((t0 as u64) & MASK51) + ((t4 >> 51) as u64) * 19;
        let r1 = ((t1 as u64) & MASK51) + (r0 >> 51);
        r0 &= MASK51;
        Self([
            r0,
            r1,
            (t2 as u64) & MASK51,
            (t3 as u64) & MASK51,
            (t4 as u64) & MASK51,
        ])
    }

    #[inline]
    fn square(self) -> Self {
        self.mul(self)
    }

    fn pow_p_minus_2(self) -> Self {
        let mut t0 = self.square();
        let mut t1 = t0.square().square();
        t1 = self.mul(t1);
        t0 = t0.mul(t1);
        let t2 = t0.square();
        t1 = t1.mul(t2);
        let mut t2 = t1.square();
        for _ in 1..5 {
            t2 = t2.square();
        }
        t1 = t2.mul(t1);
        t2 = t1.square();
        for _ in 1..10 {
            t2 = t2.square();
        }
        t2 = t2.mul(t1);
        let mut t3 = t2.square();
        for _ in 1..20 {
            t3 = t3.square();
        }
        t2 = t3.mul(t2);
        t2 = t2.square();
        for _ in 1..10 {
            t2 = t2.square();
        }
        t1 = t2.mul(t1);
        t2 = t1.square();
        for _ in 1..50 {
            t2 = t2.square();
        }
        t2 = t2.mul(t1);
        t3 = t2.square();
        for _ in 1..100 {
            t3 = t3.square();
        }
        t2 = t3.mul(t2);
        t2 = t2.square();
        for _ in 1..50 {
            t2 = t2.square();
        }
        t1 = t2.mul(t1);
        t1 = t1.square();
        for _ in 1..5 {
            t1 = t1.square();
        }
        t1.mul(t0)
    }

    #[inline]
    fn cswap(swap: u64, a: &mut Self, b: &mut Self) {
        let mask = 0u64.wrapping_sub(swap & 1);
        for i in 0..5 {
            let x = mask & (a.0[i] ^ b.0[i]);
            a.0[i] ^= x;
            b.0[i] ^= x;
        }
    }
}

fn x25519_scalarmult(scalar_in: &[u8; 32], u_in: &[u8; 32]) -> [u8; 32] {
    let mut k = Zeroizing::new(*scalar_in);
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;

    let x_1 = Fe25519::from_bytes(u_in);
    let mut x_2 = Fe25519::ONE;
    let mut z_2 = Fe25519::ZERO;
    let mut x_3 = x_1;
    let mut z_3 = Fe25519::ONE;
    let mut swap = 0u64;

    for t in (0..255).rev() {
        let k_t = ((k[t >> 3] >> (t & 7)) & 1) as u64;
        swap ^= k_t;
        Fe25519::cswap(swap, &mut x_2, &mut x_3);
        Fe25519::cswap(swap, &mut z_2, &mut z_3);
        swap = k_t;

        let a = x_2.add(z_2);
        let aa = a.square();
        let b = x_2.sub(z_2);
        let bb = b.square();
        let e = aa.sub(bb);
        let c = x_3.add(z_3);
        let d = x_3.sub(z_3);
        let da = d.mul(a);
        let cb = c.mul(b);
        x_3 = da.add(cb).square();
        z_3 = x_1.mul(da.sub(cb).square());
        x_2 = aa.mul(bb);
        z_2 = e.mul(aa.add(e.mul_small(121_665)));
    }
    Fe25519::cswap(swap, &mut x_2, &mut x_3);
    Fe25519::cswap(swap, &mut z_2, &mut z_3);

    x_2.mul(z_2.pow_p_minus_2()).to_bytes()
}

pub(crate) fn x25519_public_from_scalar(scalar: &[u8; 32]) -> [u8; 32] {
    let mut base = [0u8; 32];
    base[0] = 9;
    x25519_scalarmult(scalar, &base)
}

pub(crate) fn x25519_diffie_hellman(
    scalar: &[u8; 32],
    peer_public: &[u8; 32],
) -> Result<[u8; 32], &'static str> {
    let shared = x25519_scalarmult(scalar, peer_public);
    let zeros = [0u8; 32];
    if bool::from(shared.ct_eq(&zeros)) {
        return Err("X25519 derived all-zero shared secret (low-order public key)");
    }
    Ok(shared)
}

// ============================================================================
// NIST Elliptic Curves: P-256, P-384, P-521 (ECDSA & ECDH)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EcCurve {
    P256,
    P384,
    P521,
}

impl EcCurve {
    pub(crate) fn from_name(name: &str) -> Option<Self> {
        match name {
            "P-256" => Some(Self::P256),
            "P-384" => Some(Self::P384),
            "P-521" => Some(Self::P521),
            _ => None,
        }
    }

    pub(crate) const fn canonical_name(self) -> &'static str {
        match self {
            Self::P256 => "P-256",
            Self::P384 => "P-384",
            Self::P521 => "P-521",
        }
    }

    pub(crate) const fn coord_len(self) -> usize {
        match self {
            Self::P256 => 32,
            Self::P384 => 48,
            Self::P521 => 66,
        }
    }

    pub(crate) const fn jwk_ecdsa_alg(self) -> &'static str {
        match self {
            Self::P256 => "ES256",
            Self::P384 => "ES384",
            Self::P521 => "ES512",
        }
    }
}

pub(crate) fn ec_generate_keypair(
    curve: EcCurve,
    vm: &mut Vm,
) -> (Vec<u8>, Vec<u8>) {
    let mut rng = VmRng(vm);
    match curve {
        EcCurve::P256 => {
            use p256::elliptic_curve::Generate;
            let sk = p256::SecretKey::generate_from_rng(&mut rng);
            let pk = sk.public_key();
            let pub_sec1 = pk.to_sec1_point(false).as_bytes().to_vec();
            let priv_be = sk.to_bytes().to_vec();
            (pub_sec1, priv_be)
        }
        EcCurve::P384 => {
            use p384::elliptic_curve::Generate;
            let sk = p384::SecretKey::generate_from_rng(&mut rng);
            let pk = sk.public_key();
            let pub_sec1 = pk.to_sec1_point(false).as_bytes().to_vec();
            let priv_be = sk.to_bytes().to_vec();
            (pub_sec1, priv_be)
        }
        EcCurve::P521 => {
            use p521::elliptic_curve::Generate;
            let sk = p521::SecretKey::generate_from_rng(&mut rng);
            let pk = sk.public_key();
            let pub_sec1 = pk.to_sec1_point(false).as_bytes().to_vec();
            let priv_be = sk.to_bytes().to_vec();
            (pub_sec1, priv_be)
        }
    }
}

pub(crate) fn ec_public_from_private(
    curve: EcCurve,
    priv_be: &[u8],
) -> Result<Vec<u8>, &'static str> {
    match curve {
        EcCurve::P256 => {
            let sk = p256::SecretKey::from_slice(priv_be).map_err(|_| "Invalid P-256 private key")?;
            Ok(sk.public_key().to_sec1_point(false).as_bytes().to_vec())
        }
        EcCurve::P384 => {
            let sk = p384::SecretKey::from_slice(priv_be).map_err(|_| "Invalid P-384 private key")?;
            Ok(sk.public_key().to_sec1_point(false).as_bytes().to_vec())
        }
        EcCurve::P521 => {
            let sk = p521::SecretKey::from_slice(priv_be).map_err(|_| "Invalid P-521 private key")?;
            Ok(sk.public_key().to_sec1_point(false).as_bytes().to_vec())
        }
    }
}

pub(crate) fn ec_import_raw_public(curve: EcCurve, raw: &[u8]) -> Result<Vec<u8>, &'static str> {
    match curve {
        EcCurve::P256 => {
            let pk = p256::PublicKey::from_sec1_bytes(raw)
                .map_err(|_| "Invalid P-256 raw public key")?;
            Ok(pk.to_sec1_point(false).as_bytes().to_vec())
        }
        EcCurve::P384 => {
            let pk = p384::PublicKey::from_sec1_bytes(raw)
                .map_err(|_| "Invalid P-384 raw public key")?;
            Ok(pk.to_sec1_point(false).as_bytes().to_vec())
        }
        EcCurve::P521 => {
            let pk = p521::PublicKey::from_sec1_bytes(raw)
                .map_err(|_| "Invalid P-521 raw public key")?;
            Ok(pk.to_sec1_point(false).as_bytes().to_vec())
        }
    }
}

pub(crate) fn ec_import_spki(curve: EcCurve, der: &[u8]) -> Result<Vec<u8>, &'static str> {
    match curve {
        EcCurve::P256 => {
            let pk = p256::PublicKey::from_public_key_der(der)
                .map_err(|_| "Invalid P-256 SPKI public key")?;
            Ok(pk.to_sec1_point(false).as_bytes().to_vec())
        }
        EcCurve::P384 => {
            let pk = p384::PublicKey::from_public_key_der(der)
                .map_err(|_| "Invalid P-384 SPKI public key")?;
            Ok(pk.to_sec1_point(false).as_bytes().to_vec())
        }
        EcCurve::P521 => {
            let pk = p521::PublicKey::from_public_key_der(der)
                .map_err(|_| "Invalid P-521 SPKI public key")?;
            Ok(pk.to_sec1_point(false).as_bytes().to_vec())
        }
    }
}

pub(crate) fn ec_export_spki(curve: EcCurve, pub_sec1: &[u8]) -> Result<Vec<u8>, &'static str> {
    match curve {
        EcCurve::P256 => {
            let pk = p256::PublicKey::from_sec1_bytes(pub_sec1)
                .map_err(|_| "Invalid P-256 public key")?;
            let doc = pk.to_public_key_der().map_err(|_| "SPKI encoding failed")?;
            Ok(doc.as_bytes().to_vec())
        }
        EcCurve::P384 => {
            let pk = p384::PublicKey::from_sec1_bytes(pub_sec1)
                .map_err(|_| "Invalid P-384 public key")?;
            let doc = pk.to_public_key_der().map_err(|_| "SPKI encoding failed")?;
            Ok(doc.as_bytes().to_vec())
        }
        EcCurve::P521 => {
            let pk = p521::PublicKey::from_sec1_bytes(pub_sec1)
                .map_err(|_| "Invalid P-521 public key")?;
            let doc = pk.to_public_key_der().map_err(|_| "SPKI encoding failed")?;
            Ok(doc.as_bytes().to_vec())
        }
    }
}

pub(crate) fn ec_import_pkcs8(curve: EcCurve, der: &[u8]) -> Result<Vec<u8>, &'static str> {
    match curve {
        EcCurve::P256 => {
            let sk = p256::SecretKey::from_pkcs8_der(der)
                .map_err(|_| "Invalid P-256 PKCS#8 private key")?;
            Ok(sk.to_bytes().to_vec())
        }
        EcCurve::P384 => {
            let sk = p384::SecretKey::from_pkcs8_der(der)
                .map_err(|_| "Invalid P-384 PKCS#8 private key")?;
            Ok(sk.to_bytes().to_vec())
        }
        EcCurve::P521 => {
            let sk = p521::SecretKey::from_pkcs8_der(der)
                .map_err(|_| "Invalid P-521 PKCS#8 private key")?;
            Ok(sk.to_bytes().to_vec())
        }
    }
}

pub(crate) fn ec_export_pkcs8(curve: EcCurve, priv_be: &[u8]) -> Result<Vec<u8>, &'static str> {
    match curve {
        EcCurve::P256 => {
            let sk = p256::SecretKey::from_slice(priv_be)
                .map_err(|_| "Invalid P-256 private key")?;
            let doc = sk.to_pkcs8_der().map_err(|_| "PKCS#8 encoding failed")?;
            Ok(doc.as_bytes().to_vec())
        }
        EcCurve::P384 => {
            let sk = p384::SecretKey::from_slice(priv_be)
                .map_err(|_| "Invalid P-384 private key")?;
            let doc = sk.to_pkcs8_der().map_err(|_| "PKCS#8 encoding failed")?;
            Ok(doc.as_bytes().to_vec())
        }
        EcCurve::P521 => {
            let sk = p521::SecretKey::from_slice(priv_be)
                .map_err(|_| "Invalid P-521 private key")?;
            let doc = sk.to_pkcs8_der().map_err(|_| "PKCS#8 encoding failed")?;
            Ok(doc.as_bytes().to_vec())
        }
    }
}

pub(crate) fn ec_import_jwk(
    curve: EcCurve,
    x: &[u8],
    y: &[u8],
    d: Option<&[u8]>,
) -> Result<(bool, Vec<u8>), &'static str> {
    let clen = curve.coord_len();
    if x.len() != clen || y.len() != clen {
        return Err("EC JWK x/y coordinate length does not match curve");
    }
    let mut sec1 = Vec::with_capacity(1 + 2 * clen);
    sec1.push(0x04);
    sec1.extend_from_slice(x);
    sec1.extend_from_slice(y);
    // Verify point lies on curve
    let validated_pub = ec_import_raw_public(curve, &sec1)?;
    if let Some(d_bytes) = d {
        if d_bytes.len() != clen {
            return Err("EC JWK d length does not match curve");
        }
        let derived_pub = ec_public_from_private(curve, d_bytes)?;
        if !bool::from(derived_pub.as_slice().ct_eq(validated_pub.as_slice())) {
            return Err("EC JWK private key 'd' does not match public point (x, y)");
        }
        Ok((true, d_bytes.to_vec()))
    } else {
        Ok((false, validated_pub))
    }
}

pub(crate) fn ec_export_jwk_coords(
    curve: EcCurve,
    is_private: bool,
    raw: &[u8],
) -> Result<(Vec<u8>, Vec<u8>, Option<Vec<u8>>), &'static str> {
    let clen = curve.coord_len();
    let (pub_sec1, d_opt) = if is_private {
        let p = ec_public_from_private(curve, raw)?;
        (p, Some(raw.to_vec()))
    } else {
        (raw.to_vec(), None)
    };
    if pub_sec1.len() != 1 + 2 * clen || pub_sec1[0] != 0x04 {
        return Err("Invalid uncompressed EC point");
    }
    let x = pub_sec1[1..1 + clen].to_vec();
    let y = pub_sec1[1 + clen..1 + 2 * clen].to_vec();
    Ok((x, y, d_opt))
}

pub(crate) fn ecdsa_sign(
    curve: EcCurve,
    hash: HashAlg,
    priv_be: &[u8],
    data: &[u8],
) -> Result<Vec<u8>, &'static str> {
    let digest = hash.digest(data);
    match curve {
        EcCurve::P256 => {
            use p256::ecdsa::signature::hazmat::PrehashSigner;
            let sk = p256::ecdsa::SigningKey::from_slice(priv_be)
                .map_err(|_| "Invalid P-256 signing key")?;
            let sig: p256::ecdsa::Signature = sk
                .sign_prehash(&digest)
                .map_err(|_| "P-256 ECDSA signing failed")?;
            Ok(sig.to_bytes().to_vec())
        }
        EcCurve::P384 => {
            use p384::ecdsa::signature::hazmat::PrehashSigner;
            let sk = p384::ecdsa::SigningKey::from_slice(priv_be)
                .map_err(|_| "Invalid P-384 signing key")?;
            let sig: p384::ecdsa::Signature = sk
                .sign_prehash(&digest)
                .map_err(|_| "P-384 ECDSA signing failed")?;
            Ok(sig.to_bytes().to_vec())
        }
        EcCurve::P521 => {
            use p521::ecdsa::signature::hazmat::PrehashSigner;
            let sk = p521::ecdsa::SigningKey::from_slice(priv_be)
                .map_err(|_| "Invalid P-521 signing key")?;
            let sig: p521::ecdsa::Signature = sk
                .sign_prehash(&digest)
                .map_err(|_| "P-521 ECDSA signing failed")?;
            Ok(sig.to_bytes().to_vec())
        }
    }
}

pub(crate) fn ecdsa_verify(
    curve: EcCurve,
    hash: HashAlg,
    pub_sec1: &[u8],
    sig_bytes: &[u8],
    data: &[u8],
) -> bool {
    let digest = hash.digest(data);
    match curve {
        EcCurve::P256 => {
            use p256::ecdsa::signature::hazmat::PrehashVerifier;
            let Ok(vk) = p256::ecdsa::VerifyingKey::from_sec1_bytes(pub_sec1) else {
                return false;
            };
            let Ok(sig) = p256::ecdsa::Signature::from_slice(sig_bytes) else {
                return false;
            };
            vk.verify_prehash(&digest, &sig).is_ok()
        }
        EcCurve::P384 => {
            use p384::ecdsa::signature::hazmat::PrehashVerifier;
            let Ok(vk) = p384::ecdsa::VerifyingKey::from_sec1_bytes(pub_sec1) else {
                return false;
            };
            let Ok(sig) = p384::ecdsa::Signature::from_slice(sig_bytes) else {
                return false;
            };
            vk.verify_prehash(&digest, &sig).is_ok()
        }
        EcCurve::P521 => {
            use p521::ecdsa::signature::hazmat::PrehashVerifier;
            let Ok(vk) = p521::ecdsa::VerifyingKey::from_sec1_bytes(pub_sec1) else {
                return false;
            };
            let Ok(sig) = p521::ecdsa::Signature::from_slice(sig_bytes) else {
                return false;
            };
            vk.verify_prehash(&digest, &sig).is_ok()
        }
    }
}

pub(crate) fn ecdh_derive_raw(
    curve: EcCurve,
    priv_be: &[u8],
    peer_pub_sec1: &[u8],
) -> Result<Vec<u8>, &'static str> {
    match curve {
        EcCurve::P256 => {
            let sk = p256::SecretKey::from_slice(priv_be)
                .map_err(|_| "Invalid P-256 private key")?;
            let pk = p256::PublicKey::from_sec1_bytes(peer_pub_sec1)
                .map_err(|_| "Invalid P-256 peer public key")?;
            let shared = p256::ecdh::diffie_hellman(sk.to_nonzero_scalar(), pk.as_affine());
            Ok(shared.raw_secret_bytes().to_vec())
        }
        EcCurve::P384 => {
            let sk = p384::SecretKey::from_slice(priv_be)
                .map_err(|_| "Invalid P-384 private key")?;
            let pk = p384::PublicKey::from_sec1_bytes(peer_pub_sec1)
                .map_err(|_| "Invalid P-384 peer public key")?;
            let shared = p384::ecdh::diffie_hellman(sk.to_nonzero_scalar(), pk.as_affine());
            Ok(shared.raw_secret_bytes().to_vec())
        }
        EcCurve::P521 => {
            let sk = p521::SecretKey::from_slice(priv_be)
                .map_err(|_| "Invalid P-521 private key")?;
            let pk = p521::PublicKey::from_sec1_bytes(peer_pub_sec1)
                .map_err(|_| "Invalid P-521 peer public key")?;
            let shared = p521::ecdh::diffie_hellman(sk.to_nonzero_scalar(), pk.as_affine());
            Ok(shared.raw_secret_bytes().to_vec())
        }
    }
}

// ============================================================================
// RSA (RSASSA-PKCS1-v1_5, RSA-PSS, RSA-OAEP) via `rsa 0.10`
// ============================================================================

fn trim_leading_zeros(b: &[u8]) -> &[u8] {
    let mut i = 0;
    while i + 1 < b.len() && b[i] == 0 {
        i += 1;
    }
    &b[i..]
}

fn rsa_meta_from_pub(pk: &RsaPublicKey) -> (usize, Vec<u8>) {
    let bits = pk.n().bit_width() as usize;
    let e = pk.e_bytes().to_vec();
    (bits, e)
}

pub(crate) fn rsa_generate_keypair(
    vm: &mut Vm,
    modulus_bits: usize,
    exp_be: &[u8],
) -> Result<(Vec<u8>, Vec<u8>, usize, Vec<u8>), &'static str> {
    if modulus_bits < 256 || modulus_bits > 8192 || modulus_bits % 8 != 0 {
        return Err("RSA modulusLength must be a multiple of 8 between 256 and 8192 bits");
    }
    let exp_trimmed = trim_leading_zeros(exp_be);
    if exp_trimmed.is_empty() || (exp_trimmed[exp_trimmed.len() - 1] & 1) == 0 {
        return Err("RSA publicExponent must be an odd integer >= 3");
    }
    let exp_uint = BoxedUint::from_be_slice_vartime(exp_trimmed);
    if exp_uint < BoxedUint::from(3u32) {
        return Err("RSA publicExponent must be at least 3");
    }
    let mut rng = VmRng(vm);
    let priv_key = RsaPrivateKey::new_with_exp(&mut rng, modulus_bits, exp_uint)
        .map_err(|_| "RSA key generation failed")?;
    let pub_key = priv_key.to_public_key();
    let (actual_bits, actual_e) = rsa_meta_from_pub(&pub_key);
    let spki = pub_key
        .to_public_key_der()
        .map_err(|_| "RSA SPKI encoding failed")?
        .as_bytes()
        .to_vec();
    let pkcs8 = priv_key
        .to_pkcs8_der()
        .map_err(|_| "RSA PKCS#8 encoding failed")?
        .as_bytes()
        .to_vec();
    Ok((spki, pkcs8, actual_bits, actual_e))
}

pub(crate) fn rsa_import_spki(der: &[u8]) -> Result<(Vec<u8>, usize, Vec<u8>), &'static str> {
    let pub_key = RsaPublicKey::from_public_key_der(der)
        .map_err(|_| "Invalid RSA SPKI public key")?;
    let (bits, e) = rsa_meta_from_pub(&pub_key);
    let canonical = pub_key
        .to_public_key_der()
        .map_err(|_| "RSA SPKI re-encoding failed")?
        .as_bytes()
        .to_vec();
    Ok((canonical, bits, e))
}

pub(crate) fn rsa_import_pkcs8(der: &[u8]) -> Result<(Vec<u8>, usize, Vec<u8>), &'static str> {
    let priv_key = RsaPrivateKey::from_pkcs8_der(der)
        .map_err(|_| "Invalid RSA PKCS#8 private key")?;
    let pub_key = priv_key.to_public_key();
    let (bits, e) = rsa_meta_from_pub(&pub_key);
    let canonical = priv_key
        .to_pkcs8_der()
        .map_err(|_| "RSA PKCS#8 re-encoding failed")?
        .as_bytes()
        .to_vec();
    Ok((canonical, bits, e))
}

pub(crate) fn rsa_import_jwk_public(
    n_bytes: &[u8],
    e_bytes: &[u8],
) -> Result<(Vec<u8>, usize, Vec<u8>), &'static str> {
    let n = BoxedUint::from_be_slice_vartime(trim_leading_zeros(n_bytes));
    let e = BoxedUint::from_be_slice_vartime(trim_leading_zeros(e_bytes));
    let pub_key = RsaPublicKey::new(n, e).map_err(|_| "Invalid RSA JWK public key")?;
    let (bits, e_out) = rsa_meta_from_pub(&pub_key);
    let spki = pub_key
        .to_public_key_der()
        .map_err(|_| "RSA SPKI encoding failed")?
        .as_bytes()
        .to_vec();
    Ok((spki, bits, e_out))
}

pub(crate) fn rsa_import_jwk_private(
    n_bytes: &[u8],
    e_bytes: &[u8],
    d_bytes: &[u8],
    p_bytes: &[u8],
    q_bytes: &[u8],
) -> Result<(Vec<u8>, usize, Vec<u8>), &'static str> {
    let n = BoxedUint::from_be_slice_vartime(trim_leading_zeros(n_bytes));
    let e = BoxedUint::from_be_slice_vartime(trim_leading_zeros(e_bytes));
    let d = BoxedUint::from_be_slice_vartime(trim_leading_zeros(d_bytes));
    let p = BoxedUint::from_be_slice_vartime(trim_leading_zeros(p_bytes));
    let q = BoxedUint::from_be_slice_vartime(trim_leading_zeros(q_bytes));
    let priv_key = RsaPrivateKey::from_components(n, e, d, vec![p, q])
        .map_err(|_| "Invalid RSA JWK private key components")?;
    let pub_key = priv_key.to_public_key();
    let (bits, e_out) = rsa_meta_from_pub(&pub_key);
    let pkcs8 = priv_key
        .to_pkcs8_der()
        .map_err(|_| "RSA PKCS#8 encoding failed")?
        .as_bytes()
        .to_vec();
    Ok((pkcs8, bits, e_out))
}

pub(crate) struct RsaJwkComponents {
    pub(crate) n: Vec<u8>,
    pub(crate) e: Vec<u8>,
    pub(crate) priv_parts: Option<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)>,
}

pub(crate) fn rsa_export_jwk(
    is_private: bool,
    der: &[u8],
) -> Result<RsaJwkComponents, &'static str> {
    if !is_private {
        let pk = RsaPublicKey::from_public_key_der(der)
            .map_err(|_| "Invalid RSA public key")?;
        return Ok(RsaJwkComponents {
            n: pk.n_bytes().to_vec(),
            e: pk.e_bytes().to_vec(),
            priv_parts: None,
        });
    }
    let sk = RsaPrivateKey::from_pkcs8_der(der)
        .map_err(|_| "Invalid RSA private key")?;
    let n = sk.n_bytes().to_vec();
    let e = sk.e_bytes().to_vec();
    let d = sk.d().to_be_bytes_trimmed_vartime().to_vec();
    let primes = sk.primes();
    if primes.len() < 2 {
        return Err("RSA private key missing prime factors");
    }
    let p = primes[0].as_ref().to_be_bytes_trimmed_vartime().to_vec();
    let q = primes[1].as_ref().to_be_bytes_trimmed_vartime().to_vec();
    let dp = sk
        .dp()
        .ok_or("RSA private key missing dp")?
        .to_be_bytes_trimmed_vartime()
        .to_vec();
    let dq = sk
        .dq()
        .ok_or("RSA private key missing dq")?
        .to_be_bytes_trimmed_vartime()
        .to_vec();
    let qi = sk
        .qinv()
        .ok_or("RSA private key missing qi")?
        .retrieve()
        .to_be_bytes_trimmed_vartime()
        .to_vec();
    Ok(RsaJwkComponents {
        n,
        e,
        priv_parts: Some((d, p, q, dp, dq, qi)),
    })
}

pub(crate) fn rsa_pkcs1v15_sign(
    vm: &mut Vm,
    pkcs8_der: &[u8],
    hash: HashAlg,
    data: &[u8],
) -> Result<Vec<u8>, &'static str> {
    let sk = RsaPrivateKey::from_pkcs8_der(pkcs8_der)
        .map_err(|_| "Invalid RSA private key")?;
    let digest = hash.digest(data);
    let scheme = match hash {
        HashAlg::Sha1 => Pkcs1v15Sign::new::<Sha1>(),
        HashAlg::Sha256 => Pkcs1v15Sign::new::<Sha256>(),
        HashAlg::Sha384 => Pkcs1v15Sign::new::<Sha384>(),
        HashAlg::Sha512 => Pkcs1v15Sign::new::<Sha512>(),
    };
    let mut rng = VmRng(vm);
    sk.sign_with_rng(&mut rng, scheme, &digest)
        .map_err(|_| "RSASSA-PKCS1-v1_5 signing failed")
}

pub(crate) fn rsa_pkcs1v15_verify(
    spki_der: &[u8],
    hash: HashAlg,
    sig: &[u8],
    data: &[u8],
) -> bool {
    let Ok(pk) = RsaPublicKey::from_public_key_der(spki_der) else {
        return false;
    };
    let digest = hash.digest(data);
    let scheme = match hash {
        HashAlg::Sha1 => Pkcs1v15Sign::new::<Sha1>(),
        HashAlg::Sha256 => Pkcs1v15Sign::new::<Sha256>(),
        HashAlg::Sha384 => Pkcs1v15Sign::new::<Sha384>(),
        HashAlg::Sha512 => Pkcs1v15Sign::new::<Sha512>(),
    };
    pk.verify(scheme, &digest, sig).is_ok()
}

pub(crate) fn rsa_pss_sign(
    vm: &mut Vm,
    pkcs8_der: &[u8],
    hash: HashAlg,
    salt_len: usize,
    data: &[u8],
) -> Result<Vec<u8>, &'static str> {
    let sk = RsaPrivateKey::from_pkcs8_der(pkcs8_der)
        .map_err(|_| "Invalid RSA private key")?;
    let digest = hash.digest(data);
    let mut rng = VmRng(vm);
    match hash {
        HashAlg::Sha1 => sk.sign_with_rng(&mut rng, Pss::<Sha1>::new_with_salt(salt_len), &digest),
        HashAlg::Sha256 => {
            sk.sign_with_rng(&mut rng, Pss::<Sha256>::new_with_salt(salt_len), &digest)
        }
        HashAlg::Sha384 => {
            sk.sign_with_rng(&mut rng, Pss::<Sha384>::new_with_salt(salt_len), &digest)
        }
        HashAlg::Sha512 => {
            sk.sign_with_rng(&mut rng, Pss::<Sha512>::new_with_salt(salt_len), &digest)
        }
    }
    .map_err(|_| "RSA-PSS signing failed")
}

pub(crate) fn rsa_pss_verify(
    spki_der: &[u8],
    hash: HashAlg,
    salt_len: usize,
    sig: &[u8],
    data: &[u8],
) -> bool {
    let Ok(pk) = RsaPublicKey::from_public_key_der(spki_der) else {
        return false;
    };
    let digest = hash.digest(data);
    match hash {
        HashAlg::Sha1 => pk.verify(Pss::<Sha1>::new_with_salt(salt_len), &digest, sig),
        HashAlg::Sha256 => pk.verify(Pss::<Sha256>::new_with_salt(salt_len), &digest, sig),
        HashAlg::Sha384 => pk.verify(Pss::<Sha384>::new_with_salt(salt_len), &digest, sig),
        HashAlg::Sha512 => pk.verify(Pss::<Sha512>::new_with_salt(salt_len), &digest, sig),
    }
    .is_ok()
}

pub(crate) fn rsa_oaep_encrypt(
    vm: &mut Vm,
    spki_der: &[u8],
    hash: HashAlg,
    label: &[u8],
    data: &[u8],
) -> Result<Vec<u8>, &'static str> {
    let pk = RsaPublicKey::from_public_key_der(spki_der)
        .map_err(|_| "Invalid RSA public key")?;
    let mut rng = VmRng(vm);
    let lbl: Box<[u8]> = label.to_vec().into_boxed_slice();
    match hash {
        HashAlg::Sha1 => pk.encrypt(&mut rng, Oaep::<Sha1>::new_with_label(lbl), data),
        HashAlg::Sha256 => pk.encrypt(&mut rng, Oaep::<Sha256>::new_with_label(lbl), data),
        HashAlg::Sha384 => pk.encrypt(&mut rng, Oaep::<Sha384>::new_with_label(lbl), data),
        HashAlg::Sha512 => pk.encrypt(&mut rng, Oaep::<Sha512>::new_with_label(lbl), data),
    }
    .map_err(|_| "RSA-OAEP encryption failed")
}

pub(crate) fn rsa_oaep_decrypt(
    vm: &mut Vm,
    pkcs8_der: &[u8],
    hash: HashAlg,
    label: &[u8],
    data: &[u8],
) -> Result<Vec<u8>, &'static str> {
    let sk = RsaPrivateKey::from_pkcs8_der(pkcs8_der)
        .map_err(|_| "Invalid RSA private key")?;
    let mut rng = VmRng(vm);
    let lbl: Box<[u8]> = label.to_vec().into_boxed_slice();
    match hash {
        HashAlg::Sha1 => sk.decrypt_blinded(&mut rng, Oaep::<Sha1>::new_with_label(lbl), data),
        HashAlg::Sha256 => sk.decrypt_blinded(&mut rng, Oaep::<Sha256>::new_with_label(lbl), data),
        HashAlg::Sha384 => sk.decrypt_blinded(&mut rng, Oaep::<Sha384>::new_with_label(lbl), data),
        HashAlg::Sha512 => sk.decrypt_blinded(&mut rng, Oaep::<Sha512>::new_with_label(lbl), data),
    }
    .map_err(|_| "RSA-OAEP decryption failed")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3394_aes128_kw_vector() {
        // RFC 3394 §4.1: 128-bit KEK wrapping 128-bit key data
        let kek = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0A, 0x0B, 0x0C, 0x0D,
            0x0E, 0x0F,
        ];
        let pt = [
            0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xAA, 0xBB, 0xCC, 0xDD,
            0xEE, 0xFF,
        ];
        let expected = [
            0x1F, 0xA6, 0x8B, 0x0A, 0x81, 0x12, 0xB4, 0x47, 0xAE, 0xF3, 0x4B, 0xD8, 0xFB, 0x5A,
            0x7B, 0x82, 0x9D, 0x3E, 0x86, 0x23, 0x71, 0xD2, 0xCF, 0xE5,
        ];
        let wrapped = aes_kw_wrap(&kek, &pt).unwrap();
        assert_eq!(wrapped.as_slice(), &expected);
        let unwrapped = aes_kw_unwrap(&kek, &wrapped).unwrap();
        assert_eq!(unwrapped.as_slice(), &pt);
        // Tampered ciphertext must fail integrity check
        let mut bad = wrapped.clone();
        bad[0] ^= 1;
        assert!(aes_kw_unwrap(&kek, &bad).is_err());
    }

    #[test]
    fn rfc7748_x25519_test_vector() {
        // RFC 7748 §6.1 Alice/Bob key exchange vector
        let alice_priv: [u8; 32] = [
            0x77, 0x07, 0x6d, 0x0a, 0x73, 0x18, 0xa5, 0x7d, 0x3c, 0x16, 0xc1, 0x72, 0x51, 0xb2,
            0x66, 0x45, 0xdf, 0x4c, 0x2f, 0x87, 0xeb, 0xc0, 0x99, 0x2a, 0xb1, 0x77, 0xfb, 0xa5,
            0x1d, 0xb9, 0x2c, 0x2a,
        ];
        let alice_pub_exp: [u8; 32] = [
            0x85, 0x20, 0xf0, 0x09, 0x89, 0x30, 0xa7, 0x54, 0x74, 0x8b, 0x7d, 0xdc, 0xb4, 0x3e,
            0xf7, 0x5a, 0x0d, 0xbf, 0x3a, 0x0d, 0x26, 0x38, 0x1a, 0xf4, 0xeb, 0xa4, 0xa9, 0x8e,
            0xaa, 0x9b, 0x4e, 0x6a,
        ];
        let bob_priv: [u8; 32] = [
            0x5d, 0xab, 0x08, 0x7e, 0x62, 0x4a, 0x8a, 0x4b, 0x79, 0xe1, 0x7f, 0x8b, 0x83, 0x80,
            0x0e, 0xe6, 0x6f, 0x3b, 0xb1, 0x29, 0x26, 0x18, 0xb6, 0xfd, 0x1c, 0x2f, 0x8b, 0x27,
            0xff, 0x88, 0xe0, 0xeb,
        ];
        let bob_pub_exp: [u8; 32] = [
            0xde, 0x9e, 0xdb, 0x7d, 0x7b, 0x7d, 0xc1, 0xb4, 0xd3, 0x5b, 0x61, 0xc2, 0xec, 0xe4,
            0x35, 0x37, 0x3f, 0x83, 0x43, 0xc8, 0x5b, 0x78, 0x67, 0x4d, 0xad, 0xfc, 0x7e, 0x14,
            0x6f, 0x88, 0x2b, 0x4f,
        ];
        let shared_exp: [u8; 32] = [
            0x4a, 0x5d, 0x9d, 0x5b, 0xa4, 0xce, 0x2d, 0xe1, 0x72, 0x8e, 0x3b, 0xf4, 0x80, 0x35,
            0x0f, 0x25, 0xe0, 0x7e, 0x21, 0xc9, 0x47, 0xd1, 0x9e, 0x33, 0x76, 0xf0, 0x9b, 0x3c,
            0x1e, 0x16, 0x17, 0x42,
        ];
        let alice_pub = x25519_public_from_scalar(&alice_priv);
        let bob_pub = x25519_public_from_scalar(&bob_priv);
        assert_eq!(alice_pub, alice_pub_exp);
        assert_eq!(bob_pub, bob_pub_exp);
        assert_eq!(x25519_diffie_hellman(&alice_priv, &bob_pub).unwrap(), shared_exp);
        assert_eq!(x25519_diffie_hellman(&bob_priv, &alice_pub).unwrap(), shared_exp);
        // Low-order all-zero public key must be rejected
        assert!(x25519_diffie_hellman(&alice_priv, &[0u8; 32]).is_err());
    }
}
