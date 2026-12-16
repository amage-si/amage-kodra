// Real-World Parity R6: Unmodified yaml@2.9.1 YAML 1.2 multi-doc config parser, anchors/aliases & stringifier
import { parse, stringify, parseAllDocuments } from "./vendor/yaml.mjs";

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function makeYamlManifest(idx) {
  return `# Multi-document deployment & CI pipeline #${idx}
apiVersion: apps/v1
kind: Deployment
metadata:
  name: kodra-worker-${idx}
  namespace: amage-prod
  labels: { app: kodra, shard: "s${idx % 4}", tier: compute } # inline flow comment
spec:
  replicas: ${2 + (idx % 6)}
  defaults: &defaults
    timeoutMs: ${50 + (idx % 5) * 25}
    maxHeapMb: 64
    sandbox: true
  template:
    spec:
      runtime: *defaults
      containers:
        - name: engine
          image: ghcr.io/amage-si/kodra:v0.5.${idx}
          ports: [8080, 8443, ${9000 + idx}]
          env:
            - name: LOG_LEVEL
              value: "info"
            - name: RATE_LIMIT
              value: ${1000 + idx * 50}
            - name: ENABLE_JIT
              value: true
            - name: EMPTY_VAL
              value: null
          script: |
            echo "booting shard ${idx}"
            kodra run --sandbox handler.ts
          summary: >
            Isolated serverless runtime for
            multi-tenant workload ${idx}.
---
pipeline:
  name: ci-release-${idx}
  triggers: [push, pull_request]
  matrix:
    os: [ubuntu-24.04, archlinux]
    hexCode: 0x1a
    ratio: 0.95
  steps:
    - id: build
      cmd: "cargo build --release"
    - id: test
      cmd: "cargo nextest run --release --workspace"
`;
}

const MANIFESTS = [];
for (let i = 0; i < 20; i++) {
  MANIFESTS.push(makeYamlManifest(i));
}

function runYaml(rounds) {
  let docsTotal = 0;
  let outLen = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    for (let i = 0; i < MANIFESTS.length; i++) {
      const docs = parseAllDocuments(MANIFESTS[i]);
      docsTotal += docs.length;
      const obj0 = docs[0].toJS();
      const obj1 = docs[1].toJS();
      const canon = JSON.stringify({ d0: obj0, d1: obj1 });
      hash = fnv1a(canon, hash);

      const dumped = stringify(obj0);
      outLen += dumped.length;
      const roundtrip = parse(dumped);
      if (roundtrip.metadata.name !== `kodra-worker-${i}` || roundtrip.spec.template.spec.runtime.sandbox !== true) {
        throw new Error(`yaml roundtrip mismatch at i=${i}`);
      }
      hash = fnv1a(dumped, hash);
    }
  }
  return `docs=${docsTotal},len=${outLen},h=${hash.toString(16)}`;
}

// Warmup
runYaml(1);

const t0 = performance.now();
const checksum = runYaml(4);
const t1 = performance.now();
console.log("R6_yaml_config_serde", checksum, (t1 - t0).toFixed(2) + "ms");
