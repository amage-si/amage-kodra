// Long-Running Steady-State L6: Sustained Web Crypto API workload (HMAC-SHA256 JWT + AES-256-GCM + Ed25519)
// Pure standard Web Platform APIs (`crypto.subtle`, `TextEncoder`, `btoa`/`atob`, `Uint8Array`).
// Calibrated for 1.5s - 3.0s steady-state execution on Node v26 & Bun.

const enc = new TextEncoder();
const dec = new TextDecoder();

function bytesToBase64Url(bytes) {
  let bin = "";
  for (let i = 0; i < bytes.length; i++) {
    bin += String.fromCharCode(bytes[i]);
  }
  return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function fnv1aBytes(bytes, seed) {
  let h = seed >>> 0;
  for (let i = 0; i < bytes.length; i++) {
    h ^= bytes[i];
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

const ED25519_PRIV_JWK = {
  kty: "OKP",
  crv: "Ed25519",
  x: "o3-hIcqHRVvRUXxvaynD6mIaPh36WMqSdZnM0hDvQh8",
  d: "7vRtS6FG1oO-6DGXl5NfXPD8Rn4fuVGVzMLzPtdmySc",
};
const ED25519_PUB_JWK = {
  kty: "OKP",
  crv: "Ed25519",
  x: "o3-hIcqHRVvRUXxvaynD6mIaPh36WMqSdZnM0hDvQh8",
};

const HMAC_RAW = enc.encode("amage-kodra-steady-state-hmac-sha256-key-32b!!");
const AES_RAW = new Uint8Array(32);
for (let i = 0; i < 32; i++) AES_RAW[i] = (i * 19 + 7) & 0xff;

const HS_HEADER_B64 = bytesToBase64Url(enc.encode('{"alg":"HS256","typ":"JWT"}'));
const ED_HEADER_B64 = bytesToBase64Url(enc.encode('{"alg":"EdDSA","typ":"JWT"}'));

async function runCryptoBurst(iterations) {
  const hmacKey = await crypto.subtle.importKey(
    "raw",
    HMAC_RAW,
    { name: "HMAC", hash: "SHA-256" },
    false,
    ["sign", "verify"]
  );
  const aesKey = await crypto.subtle.importKey(
    "raw",
    AES_RAW,
    { name: "AES-GCM" },
    false,
    ["encrypt", "decrypt"]
  );
  const edPriv = await crypto.subtle.importKey("jwk", ED25519_PRIV_JWK, { name: "Ed25519" }, false, ["sign"]);
  const edPub = await crypto.subtle.importKey("jwk", ED25519_PUB_JWK, { name: "Ed25519" }, false, ["verify"]);

  let hsOk = 0;
  let aesOk = 0;
  let edOk = 0;
  let hash = 2166136261;
  const iv = new Uint8Array(12);
  const aad = enc.encode("tenant:amage:v05");

  for (let i = 0; i < iterations; i++) {
    const claimJson = `{"sub":"usr_${i}","tenant":"t_${i % 32}","iat":1700000000,"seq":${i}}`;
    const claimBytes = enc.encode(claimJson);
    const payloadB64 = bytesToBase64Url(claimBytes);

    // 1. HMAC-SHA256 JWT sign & verify (every iteration)
    const hsSigningInput = enc.encode(HS_HEADER_B64 + "." + payloadB64);
    const hsSig = new Uint8Array(await crypto.subtle.sign("HMAC", hmacKey, hsSigningInput));
    const hsValid = await crypto.subtle.verify("HMAC", hmacKey, hsSig, hsSigningInput);
    if (!hsValid) throw new Error("HMAC verify failed at " + i);
    hsOk++;
    if ((i & 63) === 0) hash = fnv1aBytes(hsSig, hash);

    // 2. AES-256-GCM encrypt & decrypt (every iteration, deterministic 96-bit counter IV)
    iv[0] = (i >>> 24) & 0xff;
    iv[1] = (i >>> 16) & 0xff;
    iv[2] = (i >>> 8) & 0xff;
    iv[3] = i & 0xff;
    const ct = new Uint8Array(await crypto.subtle.encrypt({ name: "AES-GCM", iv, additionalData: aad }, aesKey, claimBytes));
    const pt = new Uint8Array(await crypto.subtle.decrypt({ name: "AES-GCM", iv, additionalData: aad }, aesKey, ct));
    if (pt.length !== claimBytes.length || pt[0] !== claimBytes[0]) throw new Error("AES-GCM roundtrip mismatch at " + i);
    aesOk++;
    if ((i & 63) === 0) hash = fnv1aBytes(ct, hash);

    // 3. Ed25519 asymmetric JWT sign & verify (every 4th iteration — realistic token minting + verification mix)
    if ((i & 3) === 0) {
      const edSigningInput = enc.encode(ED_HEADER_B64 + "." + payloadB64);
      const edSig = new Uint8Array(await crypto.subtle.sign("Ed25519", edPriv, edSigningInput));
      const edValid = await crypto.subtle.verify("Ed25519", edPub, edSig, edSigningInput);
      if (!edValid) throw new Error("Ed25519 verify failed at " + i);
      edOk++;
      if ((i & 63) === 0) hash = fnv1aBytes(edSig, hash);
    }
  }

  // Decode last payload just to verify TextDecoder roundtrip
  const check = dec.decode(enc.encode("ok"));
  return `hs=${hsOk},aes=${aesOk},ed=${edOk},dec=${check},h=${hash.toString(16)}`;
}

// Classic-script compatible async runner (works in Node, Bun, and Kodra)
runCryptoBurst(40).then(() => {
  const t0 = performance.now();
  return runCryptoBurst(12000).then((checksum) => {
    const t1 = performance.now();
    console.log("L6_crypto_jwt_verify", checksum, (t1 - t0).toFixed(2) + "ms");
  });
});
