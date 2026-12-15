//! Pure Rust cryptographic primitives (zero external crates) for W3C Web Crypto API:
//! - Constant-time comparison (`ct_eq`)
//! - FIPS 180-4: SHA-1, SHA-256, SHA-384, SHA-512
//! - RFC 2104 / FIPS 198-1: HMAC (with precomputed key-state for fast PBKDF2)
//! - FIPS 197: AES-128, AES-192, AES-256
//! - NIST SP 800-38D: AES-GCM (arbitrary IV length, AAD, tagLength 32/64/96..128)
//! - NIST SP 800-38A: AES-CBC (strict constant-time PKCS#7) & AES-CTR (1..=128-bit counter)
//! - RFC 2898: PBKDF2
//! - RFC 5869: HKDF (Extract + Expand)
//! - RFC 8032: Ed25519 (GF(2^255-19) + twisted Edwards + SHA-512)
//! - RFC 4648 §5: Base64url (for JWK import/export)

use std::hint::black_box;

// ============================================================================
// Constant-Time Helpers
// ============================================================================

#[inline(never)]
pub(crate) fn ct_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    black_box(diff) == 0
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

    pub(crate) const fn output_len(self) -> usize {
        match self {
            Self::Sha1 => 20,
            Self::Sha256 => 32,
            Self::Sha384 => 48,
            Self::Sha512 => 64,
        }
    }

    pub(crate) fn digest(self, data: &[u8]) -> Vec<u8> {
        let mut h = Hasher::new(self);
        h.update(data);
        h.finalize()
    }
}

#[derive(Clone)]
pub(crate) enum Hasher {
    Sha1(Sha1State),
    Sha256(Sha256State),
    Sha512(Sha512State, bool), // bool = is_384
}

impl Hasher {
    pub(crate) fn new(alg: HashAlg) -> Self {
        match alg {
            HashAlg::Sha1 => Self::Sha1(Sha1State::new()),
            HashAlg::Sha256 => Self::Sha256(Sha256State::new()),
            HashAlg::Sha384 => Self::Sha512(Sha512State::new_384(), true),
            HashAlg::Sha512 => Self::Sha512(Sha512State::new_512(), false),
        }
    }

    pub(crate) fn update(&mut self, data: &[u8]) {
        match self {
            Self::Sha1(s) => s.update(data),
            Self::Sha256(s) => s.update(data),
            Self::Sha512(s, _) => s.update(data),
        }
    }

    pub(crate) fn finalize(self) -> Vec<u8> {
        match self {
            Self::Sha1(s) => s.finalize().to_vec(),
            Self::Sha256(s) => s.finalize().to_vec(),
            Self::Sha512(s, true) => s.finalize_512()[..48].to_vec(),
            Self::Sha512(s, false) => s.finalize_512().to_vec(),
        }
    }
}

// ---------- SHA-1 ----------

#[derive(Clone)]
pub(crate) struct Sha1State {
    h: [u32; 5],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha1State {
    fn new() -> Self {
        Self {
            h: [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let [mut a, mut b, mut c, mut d, mut e] = self.h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDCu32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            self.compress(block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 20] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 20];
        for (i, &word) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

// ---------- SHA-256 ----------

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub(crate) struct Sha256State {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha256State {
    fn new() -> Self {
        Self {
            h: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: &[u8; 64] = data[..64].try_into().unwrap();
            self.compress(block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, &word) in self.h.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

// ---------- SHA-512 / SHA-384 ----------

const K512: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

#[derive(Clone)]
pub(crate) struct Sha512State {
    h: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_len: u128,
}

impl Sha512State {
    pub(crate) fn new_512() -> Self {
        Self {
            h: [
                0x6a09e667f3bcc908,
                0xbb67ae8584caa73b,
                0x3c6ef372fe94f82b,
                0xa54ff53a5f1d36f1,
                0x510e527fade682d1,
                0x9b05688c2b3e6c1f,
                0x1f83d9abfb41bd6b,
                0x5be0cd19137e2179,
            ],
            buf: [0u8; 128],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn new_384() -> Self {
        Self {
            h: [
                0xcbbb9d5dc1059ed8,
                0x629a292a367cd507,
                0x9159015a3070dd17,
                0x152fecd8f70e5939,
                0x67332667ffc00b31,
                0x8eb44a8768581511,
                0xdb0c2e0d64f98fa7,
                0x47b5481dbefa4fa4,
            ],
            buf: [0u8; 128],
            buf_len: 0,
            total_len: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes(block[8 * i..8 * i + 8].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K512[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
        self.h[5] = self.h[5].wrapping_add(f);
        self.h[6] = self.h[6].wrapping_add(g);
        self.h[7] = self.h[7].wrapping_add(h);
    }

    pub(crate) fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u128);
        if self.buf_len > 0 {
            let need = 128 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 128 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 128 {
            let block: &[u8; 128] = data[..128].try_into().unwrap();
            self.compress(block);
            data = &data[128..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub(crate) fn finalize_512(mut self) -> [u8; 64] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 112 {
            self.buf[self.buf_len..128].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..112].fill(0);
        self.buf[112..128].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 64];
        for (i, &word) in self.h.iter().enumerate() {
            out[8 * i..8 * i + 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

// ============================================================================
// HMAC (RFC 2104 / FIPS 198-1) with Precomputed Key Pads
// ============================================================================

#[derive(Clone)]
pub(crate) struct HmacState {
    inner_init: Hasher,
    outer_init: Hasher,
}

impl HmacState {
    pub(crate) fn new(alg: HashAlg, key: &[u8]) -> Self {
        let block_len = alg.block_len();
        let mut key_block = [0u8; 128];
        if key.len() > block_len {
            let hashed = alg.digest(key);
            key_block[..hashed.len()].copy_from_slice(&hashed);
        } else {
            key_block[..key.len()].copy_from_slice(key);
        }

        let mut ipad = [0x36u8; 128];
        let mut opad = [0x5cu8; 128];
        for i in 0..block_len {
            ipad[i] ^= key_block[i];
            opad[i] ^= key_block[i];
        }

        let mut inner_init = Hasher::new(alg);
        inner_init.update(&ipad[..block_len]);
        let mut outer_init = Hasher::new(alg);
        outer_init.update(&opad[..block_len]);
        Self {
            inner_init,
            outer_init,
        }
    }

    pub(crate) fn mac(&self, data: &[u8]) -> Vec<u8> {
        let mut inner = self.inner_init.clone();
        inner.update(data);
        let inner_hash = inner.finalize();

        let mut outer = self.outer_init.clone();
        outer.update(&inner_hash);
        outer.finalize()
    }

    pub(crate) fn mac_two(&self, part1: &[u8], part2: &[u8]) -> Vec<u8> {
        let mut inner = self.inner_init.clone();
        inner.update(part1);
        inner.update(part2);
        let inner_hash = inner.finalize();

        let mut outer = self.outer_init.clone();
        outer.update(&inner_hash);
        outer.finalize()
    }
}

pub(crate) fn hmac(alg: HashAlg, key: &[u8], data: &[u8]) -> Vec<u8> {
    HmacState::new(alg, key).mac(data)
}

// ============================================================================
// AES-128 / AES-192 / AES-256 (FIPS 197)
// ============================================================================

const AES_SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
    0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
    0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
    0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
    0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
    0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
    0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
    0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
    0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
    0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
    0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

const AES_INV_SBOX: [u8; 256] = [
    0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb,
    0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb,
    0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e,
    0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25,
    0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92,
    0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84,
    0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06,
    0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b,
    0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73,
    0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e,
    0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b,
    0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4,
    0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f,
    0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef,
    0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61,
    0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d,
];

const AES_RCON: [u8; 11] = [0x00, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36];

#[inline(always)]
fn xtime(x: u8) -> u8 {
    (x << 1) ^ (((x >> 7) & 1).wrapping_neg() & 0x1b)
}

#[inline(always)]
fn gf_mul(mut a: u8, mut b: u8) -> u8 {
    let mut p = 0u8;
    for _ in 0..8 {
        p ^= (b & 1).wrapping_neg() & a;
        a = xtime(a);
        b >>= 1;
    }
    p
}

pub(crate) struct AesKey {
    round_keys: [[u8; 16]; 15],
    rounds: usize,
}

impl AesKey {
    pub(crate) fn new(key: &[u8]) -> Result<Self, &'static str> {
        let (nk, rounds) = match key.len() {
            16 => (4usize, 10usize),
            24 => (6usize, 12usize),
            32 => (8usize, 14usize),
            _ => return Err("AES key must be 128, 192, or 256 bits"),
        };
        let total_words = 4 * (rounds + 1);
        let mut w = [[0u8; 4]; 60];
        for i in 0..nk {
            w[i].copy_from_slice(&key[4 * i..4 * i + 4]);
        }
        for i in nk..total_words {
            let mut temp = w[i - 1];
            if i % nk == 0 {
                temp = [
                    AES_SBOX[temp[1] as usize] ^ AES_RCON[i / nk],
                    AES_SBOX[temp[2] as usize],
                    AES_SBOX[temp[3] as usize],
                    AES_SBOX[temp[0] as usize],
                ];
            } else if nk > 6 && i % nk == 4 {
                temp = [
                    AES_SBOX[temp[0] as usize],
                    AES_SBOX[temp[1] as usize],
                    AES_SBOX[temp[2] as usize],
                    AES_SBOX[temp[3] as usize],
                ];
            }
            for b in 0..4 {
                w[i][b] = w[i - nk][b] ^ temp[b];
            }
        }
        let mut round_keys = [[0u8; 16]; 15];
        for r in 0..=rounds {
            for c in 0..4 {
                round_keys[r][4 * c..4 * c + 4].copy_from_slice(&w[4 * r + c]);
            }
        }
        Ok(Self { round_keys, rounds })
    }

    pub(crate) fn encrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.round_keys[0][i];
        }
        for r in 1..self.rounds {
            // SubBytes
            for b in &mut s {
                *b = AES_SBOX[*b as usize];
            }
            // ShiftRows
            s = [
                s[0], s[5], s[10], s[15], s[4], s[9], s[14], s[3], s[8], s[13], s[2], s[7], s[12],
                s[1], s[6], s[11],
            ];
            // MixColumns
            for c in 0..4 {
                let i = 4 * c;
                let (s0, s1, s2, s3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                let t = s0 ^ s1 ^ s2 ^ s3;
                s[i] = s0 ^ t ^ xtime(s0 ^ s1);
                s[i + 1] = s1 ^ t ^ xtime(s1 ^ s2);
                s[i + 2] = s2 ^ t ^ xtime(s2 ^ s3);
                s[i + 3] = s3 ^ t ^ xtime(s3 ^ s0);
            }
            // AddRoundKey
            for i in 0..16 {
                s[i] ^= self.round_keys[r][i];
            }
        }
        // Final round (no MixColumns)
        for b in &mut s {
            *b = AES_SBOX[*b as usize];
        }
        s = [
            s[0], s[5], s[10], s[15], s[4], s[9], s[14], s[3], s[8], s[13], s[2], s[7], s[12],
            s[1], s[6], s[11],
        ];
        for i in 0..16 {
            s[i] ^= self.round_keys[self.rounds][i];
        }
        s
    }

    pub(crate) fn decrypt_block(&self, input: &[u8; 16]) -> [u8; 16] {
        let mut s = *input;
        for i in 0..16 {
            s[i] ^= self.round_keys[self.rounds][i];
        }
        for r in (1..self.rounds).rev() {
            // InvShiftRows
            s = [
                s[0], s[13], s[10], s[7], s[4], s[1], s[14], s[11], s[8], s[5], s[2], s[15], s[12],
                s[9], s[6], s[3],
            ];
            // InvSubBytes
            for b in &mut s {
                *b = AES_INV_SBOX[*b as usize];
            }
            // AddRoundKey
            for i in 0..16 {
                s[i] ^= self.round_keys[r][i];
            }
            // InvMixColumns
            for c in 0..4 {
                let i = 4 * c;
                let (s0, s1, s2, s3) = (s[i], s[i + 1], s[i + 2], s[i + 3]);
                s[i] = gf_mul(s0, 0x0e) ^ gf_mul(s1, 0x0b) ^ gf_mul(s2, 0x0d) ^ gf_mul(s3, 0x09);
                s[i + 1] =
                    gf_mul(s0, 0x09) ^ gf_mul(s1, 0x0e) ^ gf_mul(s2, 0x0b) ^ gf_mul(s3, 0x0d);
                s[i + 2] =
                    gf_mul(s0, 0x0d) ^ gf_mul(s1, 0x09) ^ gf_mul(s2, 0x0e) ^ gf_mul(s3, 0x0b);
                s[i + 3] =
                    gf_mul(s0, 0x0b) ^ gf_mul(s1, 0x0d) ^ gf_mul(s2, 0x09) ^ gf_mul(s3, 0x0e);
            }
        }
        // Final inverse round
        s = [
            s[0], s[13], s[10], s[7], s[4], s[1], s[14], s[11], s[8], s[5], s[2], s[15], s[12],
            s[9], s[6], s[3],
        ];
        for b in &mut s {
            *b = AES_INV_SBOX[*b as usize];
        }
        for i in 0..16 {
            s[i] ^= self.round_keys[0][i];
        }
        s
    }
}

// ============================================================================
// AES-GCM (NIST SP 800-38D)
// ============================================================================

/// Constant-time multiplication in GF(2^128) with NIST SP 800-38D bit ordering (`R = 0xE1 << 120`).
#[inline]
fn gf128_mul(x: u128, y: u128) -> u128 {
    let mut z: u128 = 0;
    let mut v: u128 = y;
    for i in 0..128 {
        let bit = (x >> (127 - i)) & 1;
        z ^= v & 0u128.wrapping_sub(bit);
        let lsb = v & 1;
        v >>= 1;
        v ^= 0xE100_0000_0000_0000_0000_0000_0000_0000u128 & 0u128.wrapping_sub(lsb);
    }
    z
}

fn ghash_update(mut acc: u128, h: u128, data: &[u8]) -> u128 {
    let mut chunks = data.chunks_exact(16);
    for chunk in &mut chunks {
        let blk = u128::from_be_bytes(chunk.try_into().unwrap());
        acc = gf128_mul(acc ^ blk, h);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut last = [0u8; 16];
        last[..rem.len()].copy_from_slice(rem);
        let blk = u128::from_be_bytes(last);
        acc = gf128_mul(acc ^ blk, h);
    }
    acc
}

fn gcm_compute_j0(h: u128, iv: &[u8]) -> Result<[u8; 16], &'static str> {
    if iv.is_empty() {
        return Err("AES-GCM IV must not be empty");
    }
    if iv.len() == 12 {
        let mut j0 = [0u8; 16];
        j0[..12].copy_from_slice(iv);
        j0[15] = 1;
        return Ok(j0);
    }
    let mut acc = ghash_update(0, h, iv);
    let len_bits = (iv.len() as u64).wrapping_mul(8);
    acc = gf128_mul(acc ^ (len_bits as u128), h);
    Ok(acc.to_be_bytes())
}

#[inline]
fn inc32(counter: &mut [u8; 16]) {
    let c = u32::from_be_bytes([counter[12], counter[13], counter[14], counter[15]]);
    counter[12..16].copy_from_slice(&c.wrapping_add(1).to_be_bytes());
}

fn gctr(aes: &AesKey, icb: &[u8; 16], input: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; input.len()];
    let mut cb = *icb;
    let mut offset = 0usize;
    while offset < input.len() {
        let ks = aes.encrypt_block(&cb);
        let take = (input.len() - offset).min(16);
        for i in 0..take {
            out[offset + i] = input[offset + i] ^ ks[i];
        }
        offset += take;
        inc32(&mut cb);
    }
    out
}

fn gcm_tag(aes: &AesKey, h: u128, j0: &[u8; 16], aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let mut s = ghash_update(0, h, aad);
    s = ghash_update(s, h, ct);
    let aad_bits = (aad.len() as u64).wrapping_mul(8);
    let ct_bits = (ct.len() as u64).wrapping_mul(8);
    let lengths = ((aad_bits as u128) << 64) | (ct_bits as u128);
    s = gf128_mul(s ^ lengths, h);
    let mask = aes.encrypt_block(j0);
    let s_bytes = s.to_be_bytes();
    let mut tag = [0u8; 16];
    for i in 0..16 {
        tag[i] = s_bytes[i] ^ mask[i];
    }
    tag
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
    let aes = AesKey::new(key)?;
    let h = u128::from_be_bytes(aes.encrypt_block(&[0u8; 16]));
    let j0 = gcm_compute_j0(h, iv)?;
    let mut icb = j0;
    inc32(&mut icb);
    let mut out = gctr(&aes, &icb, plaintext);
    let tag = gcm_tag(&aes, h, &j0, aad, &out);
    let tag_bytes = (tag_bits / 8) as usize;
    out.extend_from_slice(&tag[..tag_bytes]);
    Ok(out)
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
    let tag_bytes = (tag_bits / 8) as usize;
    if ciphertext_and_tag.len() < tag_bytes {
        return Err("AES-GCM ciphertext shorter than authentication tag");
    }
    let aes = AesKey::new(key)?;
    let h = u128::from_be_bytes(aes.encrypt_block(&[0u8; 16]));
    let j0 = gcm_compute_j0(h, iv)?;
    let split = ciphertext_and_tag.len() - tag_bytes;
    let (ct, provided_tag) = ciphertext_and_tag.split_at(split);
    let expected_tag = gcm_tag(&aes, h, &j0, aad, ct);
    if !ct_eq(provided_tag, &expected_tag[..tag_bytes]) {
        return Err("AES-GCM authentication tag verification failed");
    }
    let mut icb = j0;
    inc32(&mut icb);
    Ok(gctr(&aes, &icb, ct))
}

// ============================================================================
// AES-CBC (NIST SP 800-38A + strict constant-time PKCS#7)
// ============================================================================

pub(crate) fn aes_cbc_encrypt(
    key: &[u8],
    iv: &[u8],
    plaintext: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if iv.len() != 16 {
        return Err("AES-CBC IV must be 16 bytes");
    }
    let aes = AesKey::new(key)?;
    let pad_len = 16 - (plaintext.len() % 16);
    let total_len = plaintext.len() + pad_len;
    let mut out = Vec::with_capacity(total_len);
    let mut prev: [u8; 16] = iv.try_into().unwrap();

    let mut offset = 0usize;
    while offset < total_len {
        let mut block = [pad_len as u8; 16];
        if offset < plaintext.len() {
            let take = (plaintext.len() - offset).min(16);
            block[..take].copy_from_slice(&plaintext[offset..offset + take]);
        }
        for i in 0..16 {
            block[i] ^= prev[i];
        }
        let ct = aes.encrypt_block(&block);
        out.extend_from_slice(&ct);
        prev = ct;
        offset += 16;
    }
    Ok(out)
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
    let aes = AesKey::new(key)?;
    let mut out = Vec::with_capacity(ciphertext.len());
    let mut prev: [u8; 16] = iv.try_into().unwrap();

    for chunk in ciphertext.chunks_exact(16) {
        let ct_blk: [u8; 16] = chunk.try_into().unwrap();
        let mut pt = aes.decrypt_block(&ct_blk);
        for i in 0..16 {
            pt[i] ^= prev[i];
        }
        out.extend_from_slice(&pt);
        prev = ct_blk;
    }

    // Constant-time strict PKCS#7 padding check on final block
    let last_block = &out[out.len() - 16..];
    let pad_byte = last_block[15];
    let mut bad: u8 = if pad_byte == 0 || pad_byte > 16 { 1 } else { 0 };
    let pad_usize = pad_byte as usize;
    for (idx, &b) in last_block.iter().enumerate() {
        let in_pad = (idx + pad_usize >= 16) as u8;
        bad |= in_pad & ((b ^ pad_byte) != 0) as u8;
    }
    if black_box(bad) != 0 {
        return Err("Invalid AES-CBC PKCS#7 padding");
    }
    out.truncate(out.len() - pad_usize);
    Ok(out)
}

// ============================================================================
// AES-CTR (NIST SP 800-38A + W3C Web Crypto §25)
// ============================================================================

pub(crate) fn aes_ctr_crypt(
    key: &[u8],
    counter: &[u8],
    length_bits: u32,
    data: &[u8],
) -> Result<Vec<u8>, &'static str> {
    if counter.len() != 16 {
        return Err("AES-CTR counter must be 16 bytes");
    }
    if length_bits == 0 || length_bits > 128 {
        return Err("AES-CTR counter length must be between 1 and 128 bits");
    }
    let n_blocks = data.len().div_ceil(16);
    if length_bits < 64 && (n_blocks as u128) > (1u128 << length_bits) {
        return Err("AES-CTR counter block overflow");
    }
    let aes = AesKey::new(key)?;
    let mut ctr = u128::from_be_bytes(counter.try_into().unwrap());
    let mask = if length_bits == 128 {
        u128::MAX
    } else {
        (1u128 << length_bits) - 1
    };
    let fixed = ctr & !mask;

    let mut out = vec![0u8; data.len()];
    let mut offset = 0usize;
    while offset < data.len() {
        let ks = aes.encrypt_block(&ctr.to_be_bytes());
        let take = (data.len() - offset).min(16);
        for i in 0..take {
            out[offset + i] = data[offset + i] ^ ks[i];
        }
        offset += take;
        ctr = fixed | (ctr.wrapping_add(1) & mask);
    }
    Ok(out)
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
    let h_len = alg.output_len();
    let num_blocks = dk_len.div_ceil(h_len);
    let prf = HmacState::new(alg, password);
    let mut out = Vec::with_capacity(num_blocks * h_len);

    for block_idx in 1..=(num_blocks as u32) {
        let mut u = prf.mac_two(salt, &block_idx.to_be_bytes());
        let mut t = u.clone();
        for _ in 1..iterations {
            u = prf.mac(&u);
            for (tb, &ub) in t.iter_mut().zip(u.iter()) {
                *tb ^= ub;
            }
        }
        out.extend_from_slice(&t);
    }
    out.truncate(dk_len);
    Ok(out)
}

pub(crate) fn hkdf(
    alg: HashAlg,
    ikm: &[u8],
    salt: &[u8],
    info: &[u8],
    out_len: usize,
) -> Result<Vec<u8>, &'static str> {
    let h_len = alg.output_len();
    if out_len == 0 {
        return Ok(Vec::new());
    }
    let n = out_len.div_ceil(h_len);
    if n > 255 {
        return Err("HKDF output length exceeds 255 * HashLen");
    }
    // Extract: PRK = HMAC-Hash(salt, IKM) (empty salt == HashLen zeros, identical in HMAC)
    let prk = hmac(alg, salt, ikm);
    let prf = HmacState::new(alg, &prk);

    let mut out = Vec::with_capacity(n * h_len);
    let mut prev: Vec<u8> = Vec::new();
    for i in 1..=(n as u8) {
        let mut inner = prf.inner_init.clone();
        inner.update(&prev);
        inner.update(info);
        inner.update(&[i]);
        let inner_hash = inner.finalize();
        let mut outer = prf.outer_init.clone();
        outer.update(&inner_hash);
        prev = outer.finalize();
        out.extend_from_slice(&prev);
    }
    out.truncate(out_len);
    Ok(out)
}

// ============================================================================
// Ed25519 (RFC 8032 §5.1) — 100% Pure Rust GF(2^255-19) & Twisted Edwards
// ============================================================================

const MASK51: u64 = (1u64 << 51) - 1;

/// Field element in GF(2^255 - 19) stored in 5 radix-2^51 limbs.
#[derive(Clone, Copy, Debug)]
struct Fe([u64; 5]);

impl Fe {
    const ZERO: Self = Self([0, 0, 0, 0, 0]);
    const ONE: Self = Self([1, 0, 0, 0, 0]);

    const fn from_u64(v: u64) -> Self {
        Self([v & MASK51, v >> 51, 0, 0, 0])
    }

    fn from_bytes_le(b: &[u8; 32]) -> Self {
        let load8 = |off: usize| -> u64 { u64::from_le_bytes(b[off..off + 8].try_into().unwrap()) };
        let l0 = load8(0) & MASK51;
        let l1 = (load8(6) >> 3) & MASK51;
        let l2 = (load8(12) >> 6) & MASK51;
        let l3 = (load8(19) >> 1) & MASK51;
        let l4 = (load8(24) >> 12) & MASK51;
        Self([l0, l1, l2, l3, l4])
    }

    fn reduce_limbs(mut l: [u64; 5]) -> Self {
        let c0 = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c0;
        let c1 = l[1] >> 51;
        l[1] &= MASK51;
        l[2] += c1;
        let c2 = l[2] >> 51;
        l[2] &= MASK51;
        l[3] += c2;
        let c3 = l[3] >> 51;
        l[3] &= MASK51;
        l[4] += c3;
        let c4 = l[4] >> 51;
        l[4] &= MASK51;
        l[0] += c4 * 19;
        let c0b = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c0b;
        Self(l)
    }

    fn to_bytes_le(self) -> [u8; 32] {
        let mut l = Self::reduce_limbs(self.0).0;
        // Canonical reduction mod p = 2^255 - 19: compute q = (l + 19) >> 255
        let mut q = (l[0] + 19) >> 51;
        q = (l[1] + q) >> 51;
        q = (l[2] + q) >> 51;
        q = (l[3] + q) >> 51;
        q = (l[4] + q) >> 51;

        l[0] += 19 * q;
        let c0 = l[0] >> 51;
        l[0] &= MASK51;
        l[1] += c0;
        let c1 = l[1] >> 51;
        l[1] &= MASK51;
        l[2] += c1;
        let c2 = l[2] >> 51;
        l[2] &= MASK51;
        l[3] += c2;
        let c3 = l[3] >> 51;
        l[3] &= MASK51;
        l[4] = (l[4] + c3) & MASK51;

        let w0 = l[0] | (l[1] << 51);
        let w1 = (l[1] >> 13) | (l[2] << 38);
        let w2 = (l[2] >> 26) | (l[3] << 25);
        let w3 = (l[3] >> 39) | (l[4] << 12);
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&w0.to_le_bytes());
        out[8..16].copy_from_slice(&w1.to_le_bytes());
        out[16..24].copy_from_slice(&w2.to_le_bytes());
        out[24..32].copy_from_slice(&w3.to_le_bytes());
        out
    }

    fn add(self, rhs: Self) -> Self {
        Self::reduce_limbs([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
            self.0[4] + rhs.0[4],
        ])
    }

    fn sub(self, rhs: Self) -> Self {
        // Add 2*p so every limb subtraction stays strictly non-negative
        const TWO_P: [u64; 5] = [
            0x000F_FFFF_FFFF_FFDA,
            0x000F_FFFF_FFFF_FFFE,
            0x000F_FFFF_FFFF_FFFE,
            0x000F_FFFF_FFFF_FFFE,
            0x000F_FFFF_FFFF_FFFE,
        ];
        let a = Self::reduce_limbs(self.0).0;
        let b = Self::reduce_limbs(rhs.0).0;
        Self::reduce_limbs([
            a[0] + TWO_P[0] - b[0],
            a[1] + TWO_P[1] - b[1],
            a[2] + TWO_P[2] - b[2],
            a[3] + TWO_P[3] - b[3],
            a[4] + TWO_P[4] - b[4],
        ])
    }

    fn neg(self) -> Self {
        Self::ZERO.sub(self)
    }

    fn mul(self, rhs: Self) -> Self {
        let a = Self::reduce_limbs(self.0).0;
        let b = Self::reduce_limbs(rhs.0).0;
        let (a0, a1, a2, a3, a4) = (
            a[0] as u128,
            a[1] as u128,
            a[2] as u128,
            a[3] as u128,
            a[4] as u128,
        );
        let (b0, b1, b2, b3, b4) = (
            b[0] as u128,
            b[1] as u128,
            b[2] as u128,
            b[3] as u128,
            b[4] as u128,
        );
        let (b1_19, b2_19, b3_19, b4_19) = (b1 * 19, b2 * 19, b3 * 19, b4 * 19);

        let mut t0 = a0 * b0 + a1 * b4_19 + a2 * b3_19 + a3 * b2_19 + a4 * b1_19;
        let mut t1 = a0 * b1 + a1 * b0 + a2 * b4_19 + a3 * b3_19 + a4 * b2_19;
        let mut t2 = a0 * b2 + a1 * b1 + a2 * b0 + a3 * b4_19 + a4 * b3_19;
        let mut t3 = a0 * b3 + a1 * b2 + a2 * b1 + a3 * b0 + a4 * b4_19;
        let mut t4 = a0 * b4 + a1 * b3 + a2 * b2 + a3 * b1 + a4 * b0;

        t1 += t0 >> 51;
        t0 &= MASK51 as u128;
        t2 += t1 >> 51;
        t1 &= MASK51 as u128;
        t3 += t2 >> 51;
        t2 &= MASK51 as u128;
        t4 += t3 >> 51;
        t3 &= MASK51 as u128;
        t0 += (t4 >> 51) * 19;
        t4 &= MASK51 as u128;
        t1 += t0 >> 51;
        t0 &= MASK51 as u128;

        Self([t0 as u64, t1 as u64, t2 as u64, t3 as u64, t4 as u64])
    }

    fn sq(self) -> Self {
        self.mul(self)
    }

    fn pow_u256_be(self, exp_be: [u64; 4]) -> Self {
        let mut res = Self::ONE;
        for word in exp_be {
            for bit in (0..64).rev() {
                res = res.sq();
                if ((word >> bit) & 1) != 0 {
                    res = res.mul(self);
                }
            }
        }
        res
    }

    /// Multiplicative inverse `self^(p - 2) mod p` (`p - 2 = 2^255 - 21`).
    fn inv(self) -> Self {
        self.pow_u256_be([
            0x7FFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFEB,
        ])
    }

    /// `self^((p - 5) / 8) = self^(2^252 - 3)`.
    fn pow_p58(self) -> Self {
        self.pow_u256_be([
            0x0FFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFD,
        ])
    }

    /// `sqrt(-1) = 2^((p - 1) / 4) = 2^(2^253 - 5)`.
    fn sqrt_m1() -> Self {
        Self::from_u64(2).pow_u256_be([
            0x1FFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFF,
            0xFFFF_FFFF_FFFF_FFFB,
        ])
    }

    fn is_zero(self) -> bool {
        self.to_bytes_le() == [0u8; 32]
    }

    fn eq_ct(self, other: Self) -> bool {
        ct_eq(&self.to_bytes_le(), &other.to_bytes_le())
    }

    fn is_negative(self) -> u8 {
        self.to_bytes_le()[0] & 1
    }
}

#[derive(Clone, Copy)]
struct EdPoint {
    x: Fe,
    y: Fe,
    z: Fe,
    t: Fe,
}

impl EdPoint {
    const IDENTITY: Self = Self {
        x: Fe::ZERO,
        y: Fe::ONE,
        z: Fe::ONE,
        t: Fe::ZERO,
    };

    fn curve_d() -> Fe {
        Fe::from_u64(121665).neg().mul(Fe::from_u64(121666).inv())
    }

    fn basepoint() -> Self {
        let d = Self::curve_d();
        let y = Fe::from_u64(4).mul(Fe::from_u64(5).inv());
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = d.mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p58());
        if !v.mul(x.sq()).eq_ct(u) {
            x = x.mul(Fe::sqrt_m1());
        }
        if x.is_negative() != 0 {
            x = x.neg();
        }
        Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        }
    }

    fn add(self, other: Self, d2: Fe) -> Self {
        let a = self.y.sub(self.x).mul(other.y.sub(other.x));
        let b = self.y.add(self.x).mul(other.y.add(other.x));
        let c = self.t.mul(d2).mul(other.t);
        let d = self.z.mul(other.z);
        let d = d.add(d);
        let e = b.sub(a);
        let f = d.sub(c);
        let g = d.add(c);
        let h = b.add(a);
        Self {
            x: e.mul(f),
            y: g.mul(h),
            t: e.mul(h),
            z: f.mul(g),
        }
    }

    fn scalar_mul(self, scalar_le: &[u8; 32]) -> Self {
        let d = Self::curve_d();
        let d2 = d.add(d);
        let mut q = Self::IDENTITY;
        let mut p = self;
        for &byte in scalar_le {
            for bit in 0..8 {
                if ((byte >> bit) & 1) != 0 {
                    q = q.add(p, d2);
                }
                p = p.add(p, d2);
            }
        }
        q
    }

    fn encode(self) -> [u8; 32] {
        let zi = self.z.inv();
        let x = self.x.mul(zi);
        let y = self.y.mul(zi);
        let mut out = y.to_bytes_le();
        out[31] |= x.is_negative() << 7;
        out
    }

    fn decode(bytes: &[u8; 32]) -> Option<Self> {
        // Canonical check: y < p = 2^255 - 19
        let sign = bytes[31] >> 7;
        let mut y_bytes = *bytes;
        y_bytes[31] &= 0x7F;
        let y = Fe::from_bytes_le(&y_bytes);
        if y.to_bytes_le() != y_bytes {
            return None;
        }
        let d = Self::curve_d();
        let y2 = y.sq();
        let u = y2.sub(Fe::ONE);
        let v = d.mul(y2).add(Fe::ONE);
        let v3 = v.sq().mul(v);
        let v7 = v3.sq().mul(v);
        let mut x = u.mul(v3).mul(u.mul(v7).pow_p58());
        let vx2 = v.mul(x.sq());
        if !vx2.eq_ct(u) {
            if vx2.eq_ct(u.neg()) {
                x = x.mul(Fe::sqrt_m1());
            } else {
                return None;
            }
        }
        if x.is_zero() && sign == 1 {
            return None;
        }
        if x.is_negative() != sign {
            x = x.neg();
        }
        Some(Self {
            x,
            y,
            z: Fe::ONE,
            t: x.mul(y),
        })
    }

    fn eq_projective(self, other: Self) -> bool {
        // X1*Z2 == X2*Z1 && Y1*Z2 == Y2*Z1
        self.x.mul(other.z).eq_ct(other.x.mul(self.z))
            && self.y.mul(other.z).eq_ct(other.y.mul(self.z))
    }
}

/// Ed25519 group order L = 2^252 + 27742317777372353535851937790883648493 (little-endian 4×u64).
const ED25519_L: [u64; 4] = [
    0x5812_631a_5cf5_d3ed,
    0x14de_f9de_a2f7_9cd6,
    0x0000_0000_0000_0000,
    0x1000_0000_0000_0000,
];

fn u256_lt(a: &[u64; 4], b: &[u64; 4]) -> bool {
    for i in (0..4).rev() {
        if a[i] != b[i] {
            return a[i] < b[i];
        }
    }
    false
}

/// Reduce a 512-bit little-endian unsigned integer modulo `ED25519_L` via exact bit-by-bit division.
fn scalar_reduce_512_mod_l(bytes: &[u8; 64]) -> [u8; 32] {
    let mut rem = [0u64; 5]; // 256+ bits of remainder
    for byte_idx in (0..64).rev() {
        let byte = bytes[byte_idx];
        for bit in (0..8).rev() {
            // rem = (rem << 1) | bit
            let mut carry = ((byte >> bit) & 1) as u64;
            for limb in &mut rem {
                let next_carry = *limb >> 63;
                *limb = (*limb << 1) | carry;
                carry = next_carry;
            }
            // If rem >= L, subtract L
            let ge = rem[4] > 0 || !u256_lt(&[rem[0], rem[1], rem[2], rem[3]], &ED25519_L);
            if ge {
                let mut borrow = 0u128;
                for i in 0..4 {
                    let sub = (ED25519_L[i] as u128) + borrow;
                    if (rem[i] as u128) >= sub {
                        rem[i] = ((rem[i] as u128) - sub) as u64;
                        borrow = 0;
                    } else {
                        rem[i] = ((1u128 << 64) + (rem[i] as u128) - sub) as u64;
                        borrow = 1;
                    }
                }
                rem[4] -= borrow as u64;
            }
        }
    }
    let mut out = [0u8; 32];
    for i in 0..4 {
        out[8 * i..8 * i + 8].copy_from_slice(&rem[i].to_le_bytes());
    }
    out
}

/// Compute `(r + k * a) mod L` where `r`, `k`, `a` are 32-byte little-endian scalars.
fn scalar_mul_add_mod_l(r: &[u8; 32], k: &[u8; 32], a: &[u8; 32]) -> [u8; 32] {
    let mut kl = [0u64; 4];
    let mut al = [0u64; 4];
    let mut rl = [0u64; 4];
    for i in 0..4 {
        kl[i] = u64::from_le_bytes(k[8 * i..8 * i + 8].try_into().unwrap());
        al[i] = u64::from_le_bytes(a[8 * i..8 * i + 8].try_into().unwrap());
        rl[i] = u64::from_le_bytes(r[8 * i..8 * i + 8].try_into().unwrap());
    }
    let mut prod = [0u64; 8];
    for i in 0..4 {
        let mut carry = 0u128;
        for j in 0..4 {
            let acc = (prod[i + j] as u128) + (kl[i] as u128) * (al[j] as u128) + carry;
            prod[i + j] = acc as u64;
            carry = acc >> 64;
        }
        prod[i + 4] = prod[i + 4].wrapping_add(carry as u64);
    }
    // Add r
    let mut carry = 0u128;
    for i in 0..4 {
        let acc = (prod[i] as u128) + (rl[i] as u128) + carry;
        prod[i] = acc as u64;
        carry = acc >> 64;
    }
    for p in prod.iter_mut().skip(4) {
        let acc = (*p as u128) + carry;
        *p = acc as u64;
        carry = acc >> 64;
    }
    let mut wide = [0u8; 64];
    for i in 0..8 {
        wide[8 * i..8 * i + 8].copy_from_slice(&prod[i].to_le_bytes());
    }
    scalar_reduce_512_mod_l(&wide)
}

fn ed25519_expand_seed(seed: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
    let mut h = Sha512State::new_512();
    h.update(seed);
    let digest = h.finalize_512();
    let mut a = [0u8; 32];
    a.copy_from_slice(&digest[..32]);
    a[0] &= 248;
    a[31] &= 127;
    a[31] |= 64;
    let mut prefix = [0u8; 32];
    prefix.copy_from_slice(&digest[32..64]);
    (a, prefix)
}

pub(crate) fn ed25519_public_from_seed(seed: &[u8; 32]) -> [u8; 32] {
    let (a, _) = ed25519_expand_seed(seed);
    EdPoint::basepoint().scalar_mul(&a).encode()
}

pub(crate) fn ed25519_sign(seed: &[u8; 32], message: &[u8]) -> [u8; 64] {
    let (a, prefix) = ed25519_expand_seed(seed);
    let base = EdPoint::basepoint();
    let pk = base.scalar_mul(&a).encode();

    let mut hr = Sha512State::new_512();
    hr.update(&prefix);
    hr.update(message);
    let r = scalar_reduce_512_mod_l(&hr.finalize_512());

    let r_enc = base.scalar_mul(&r).encode();

    let mut hk = Sha512State::new_512();
    hk.update(&r_enc);
    hk.update(&pk);
    hk.update(message);
    let k = scalar_reduce_512_mod_l(&hk.finalize_512());

    let s = scalar_mul_add_mod_l(&r, &k, &a);
    let mut sig = [0u8; 64];
    sig[..32].copy_from_slice(&r_enc);
    sig[32..64].copy_from_slice(&s);
    sig
}

pub(crate) fn ed25519_verify(public_key: &[u8], message: &[u8], signature: &[u8]) -> bool {
    if public_key.len() != 32 || signature.len() != 64 {
        return false;
    }
    let pk_arr: &[u8; 32] = public_key.try_into().unwrap();
    let r_arr: &[u8; 32] = signature[..32].try_into().unwrap();
    let s_arr: &[u8; 32] = signature[32..64].try_into().unwrap();

    // Reject non-canonical S >= L (RFC 8032 §5.1.7)
    let mut s_limbs = [0u64; 4];
    for i in 0..4 {
        s_limbs[i] = u64::from_le_bytes(s_arr[8 * i..8 * i + 8].try_into().unwrap());
    }
    if !u256_lt(&s_limbs, &ED25519_L) {
        return false;
    }

    let Some(a_pt) = EdPoint::decode(pk_arr) else {
        return false;
    };
    let Some(r_pt) = EdPoint::decode(r_arr) else {
        return false;
    };

    let mut hk = Sha512State::new_512();
    hk.update(r_arr);
    hk.update(pk_arr);
    hk.update(message);
    let k = scalar_reduce_512_mod_l(&hk.finalize_512());

    let d = EdPoint::curve_d();
    let d2 = d.add(d);
    let lhs = EdPoint::basepoint().scalar_mul(s_arr);
    let rhs = r_pt.add(a_pt.scalar_mul(&k), d2);
    lhs.eq_projective(rhs)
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
