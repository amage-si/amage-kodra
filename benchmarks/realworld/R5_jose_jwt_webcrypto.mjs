// Real-World Parity R5: Unmodified jose@6.3.1 JWT Sign & Verify over Web Crypto (HS256 + EdDSA/Ed25519)
import { SignJWT, jwtVerify, generateKeyPair, exportJWK, importJWK } from "./vendor/jose.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

// Deterministic RFC 8032 Ed25519 test keypair (signatures are 100% deterministic across Node, Bun, and Kodra)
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

const HMAC_SECRET = new TextEncoder().encode("amage-kodra-v05-hmac-sha256-test-secret-key!!");
const FIXED_IAT = 1700000000;
const FIXED_EXP = 1700003600;
const FIXED_NOW = new Date(1700000120 * 1000);

async function runJoseSuite(rounds) {
  const edPriv = await importJWK(ED25519_PRIV_JWK, "EdDSA");
  const edPub = await importJWK(ED25519_PUB_JWK, "EdDSA");

  let hsVerified = 0;
  let edVerified = 0;
  let tamperRejected = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    // 1. HS256 SignJWT + jwtVerify
    const hsToken = await new SignJWT({ sub: `usr_${r}`, role: r % 2 === 0 ? "admin" : "member", seq: r })
      .setProtectedHeader({ alg: "HS256", typ: "JWT" })
      .setIssuer("urn:amage:kodra")
      .setAudience("urn:amage:api")
      .setIssuedAt(FIXED_IAT)
      .setExpirationTime(FIXED_EXP)
      .sign(HMAC_SECRET);

    hash = fnv1a(hsToken, hash);
    const hsRes = await jwtVerify(hsToken, HMAC_SECRET, {
      issuer: "urn:amage:kodra",
      audience: "urn:amage:api",
      currentDate: FIXED_NOW,
    });
    if (hsRes.payload.sub !== `usr_${r}` || hsRes.payload.seq !== r) {
      throw new Error("HS256 payload mismatch");
    }
    hsVerified++;

    // 2. EdDSA (Ed25519) SignJWT + jwtVerify (deterministic RFC 8032 signature!)
    const edToken = await new SignJWT({ sub: `svc_${r}`, scope: "rw", seq: r })
      .setProtectedHeader({ alg: "EdDSA", typ: "JWT", kid: "ed-v1" })
      .setIssuer("urn:amage:kodra")
      .setIssuedAt(FIXED_IAT)
      .setExpirationTime(FIXED_EXP)
      .sign(edPriv);

    hash = fnv1a(edToken, hash);
    const edRes = await jwtVerify(edToken, edPub, {
      issuer: "urn:amage:kodra",
      currentDate: FIXED_NOW,
    });
    if (edRes.payload.sub !== `svc_${r}` || edRes.protectedHeader.kid !== "ed-v1") {
      throw new Error("EdDSA payload mismatch");
    }
    edVerified++;

    // 3. Tamper detection (flip a character in the middle of the signature — avoiding trailing base64url pad bits)
    if (r % 8 === 0) {
      const mid = edToken.length - 20;
      const badChar = edToken[mid] === "A" ? "B" : "A";
      const tampered = edToken.slice(0, mid) + badChar + edToken.slice(mid + 1);
      let rejected = false;
      try {
        await jwtVerify(tampered, edPub, { issuer: "urn:amage:kodra", currentDate: FIXED_NOW });
      } catch (_e) {
        rejected = true;
      }
      if (!rejected) throw new Error("Tampered JWT unexpectedly verified!");
      tamperRejected++;
    }
  }

  // 4. Live ephemeral Ed25519 keygen + exportJWK + re-import + sign/verify
  const fresh = await generateKeyPair("EdDSA", { crv: "Ed25519", extractable: true });
  const pubJwk = await exportJWK(fresh.publicKey);
  const reimportedPub = await importJWK(pubJwk, "EdDSA");
  const liveJwt = await new SignJWT({ ping: "ok" })
    .setProtectedHeader({ alg: "EdDSA" })
    .setIssuedAt(FIXED_IAT)
    .setExpirationTime(FIXED_EXP)
    .sign(fresh.privateKey);
  const liveVerified = await jwtVerify(liveJwt, reimportedPub, { currentDate: FIXED_NOW });
  if (liveVerified.payload.ping !== "ok") throw new Error("Live keygen verify failed");

  return `hs=${hsVerified},ed=${edVerified},tamper=${tamperRejected},live=${liveVerified.payload.ping},h=${hash.toString(16)}`;
}

async function main() {
  // Warmup
  await runJoseSuite(4);

  const t0 = performance.now();
  const checksum = await runJoseSuite(40);
  const t1 = performance.now();
  console.log("R5_jose_jwt_webcrypto", checksum, (t1 - t0).toFixed(2) + "ms");
}

main().catch((err) => {
  console.error(err && err.stack ? err.stack : String(err));
  throw err;
});
