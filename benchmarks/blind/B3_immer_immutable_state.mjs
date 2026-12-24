// Blind Real-World Suite B3: Unmodified immer@11.2.26 Proxy-based immutable state updates, structural sharing & RFC-6902 patches
import { produce, produceWithPatches, applyPatches, enablePatches } from "./vendor/immer.mjs";

enablePatches();

function fnv1a(str, seed = 2166136261) {
  let h = seed >>> 0;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function buildInitialStore(count) {
  const orders = {};
  const queue = [];
  for (let i = 0; i < count; i++) {
    const id = "ord_" + i;
    orders[id] = {
      id,
      status: i % 4 === 0 ? "pending" : "open",
      totalCents: 1200 + i * 75,
      region: i % 2 === 0 ? "sa-east-1" : "us-east-1",
      tags: ["web", "v" + (i % 5)],
      items: [
        { sku: "SKU-" + (100 + i), qty: 1 + (i % 4), price: 250 + (i % 10) * 30 },
        { sku: "ADD-" + (i % 12), qty: 1, price: 120 },
      ],
    };
    queue.push(id);
  }
  return {
    rev: 0,
    orders,
    queue,
    metrics: { updates: 0, revenueCents: 0, closedCount: 0 },
  };
}

const INITIAL_STORE = buildInitialStore(96);

function runImmutableWorkflow(rounds) {
  let state = INITIAL_STORE;
  let totalPatches = 0;
  let replayVerified = 0;
  let sharedUnchanged = 0;
  let hash = 2166136261;

  for (let r = 0; r < rounds; r++) {
    const prev = state;
    const untouchedKey = "ord_" + ((r * 19 + 3) % 96);

    const [next, patches, inversePatches] = produceWithPatches(state, (draft) => {
      draft.rev++;
      for (let k = 0; k < 5; k++) {
        const idx = (r * 7 + k * 17) % 96;
        const key = "ord_" + idx;
        if (key === untouchedKey) continue;
        const o = draft.orders[key];
        o.items[0].qty = (o.items[0].qty % 6) + 1;
        o.totalCents = o.items[0].qty * o.items[0].price + o.items[1].qty * o.items[1].price;
        if ((r + k) % 4 === 0) {
          if (o.status !== "closed") {
            o.status = "closed";
            draft.metrics.closedCount++;
          } else {
            o.status = "open";
            draft.metrics.closedCount--;
          }
        }
        if ((r + k) % 9 === 0 && o.tags.length < 4) {
          o.tags.push("r" + (r % 10));
        }
        draft.metrics.updates++;
        draft.metrics.revenueCents += o.totalCents;
      }
      const head = draft.queue.shift();
      draft.queue.push(head);
    });

    // Verify structural sharing: untouched order subtree preserves reference identity
    if (next.orders[untouchedKey] === prev.orders[untouchedKey]) {
      sharedUnchanged++;
    }

    // Periodically verify forward + inverse RFC-6902 patch replay matches produce()
    if ((r & 15) === 0) {
      const replayed = applyPatches(prev, patches);
      const undone = applyPatches(replayed, inversePatches);
      if (replayed.rev === next.rev && undone.rev === prev.rev && undone.metrics.revenueCents === prev.metrics.revenueCents) {
        replayVerified++;
      }
      // Also exercise plain produce() without patches
      const tagged = produce(next, (d) => {
        d.metrics.updates += 0;
      });
      if (tagged === next) sharedUnchanged++;
    }

    state = next;
    totalPatches += patches.length;
    if ((r & 7) === 0) {
      hash = fnv1a(`${state.rev}:${state.metrics.revenueCents}:${state.metrics.closedCount}:${patches.length}:${state.queue[0]}`, hash);
    }
  }

  return `rev=${state.rev},patches=${totalPatches},revn=${state.metrics.revenueCents},closed=${state.metrics.closedCount},shared=${sharedUnchanged},replay=${replayVerified},base0=${INITIAL_STORE.orders.ord_0.totalCents},h=${hash.toString(16)}`;
}

// Warmup
runImmutableWorkflow(20);

const t0 = performance.now();
const checksum = runImmutableWorkflow(420);
const t1 = performance.now();
console.log("B3_immer_immutable_state", checksum, (t1 - t0).toFixed(2) + "ms");
