// Benchmark 09: Binary buffer processing with TypedArrays + DataView (CRC32 + 1D convolution + packet framing)
const CRC_TABLE = new Uint32Array(256);
for (let i = 0; i < 256; i++) {
  let c = i;
  for (let k = 0; k < 8; k++) {
    c = (c & 1) ? (0xEDB88320 ^ (c >>> 1)) : (c >>> 1);
  }
  CRC_TABLE[i] = c >>> 0;
}

function crc32(bytes) {
  let crc = 0xFFFFFFFF;
  const len = bytes.length;
  for (let i = 0; i < len; i++) {
    crc = CRC_TABLE[(crc ^ bytes[i]) & 0xFF] ^ (crc >>> 8);
  }
  return (crc ^ 0xFFFFFFFF) >>> 0;
}

function runBinaryWorkload(rounds) {
  const buf = new ArrayBuffer(65536);
  const u8 = new Uint8Array(buf);
  const dv = new DataView(buf);
  const f64In = new Float64Array(4096);
  const f64Out = new Float64Array(4096);

  for (let i = 0; i < u8.length; i++) {
    u8[i] = (i * 73 + 19) & 0xFF;
  }
  for (let i = 0; i < f64In.length; i++) {
    f64In[i] = (i % 97) * 0.125 + 1.0;
  }

  let acc = 0;
  for (let r = 0; r < rounds; r++) {
    for (let p = 0; p < 512; p++) {
      const off = p * 16;
      dv.setUint32(off, (r * 1000 + p) >>> 0, true);
      dv.setUint16(off + 4, (p * 3) & 0xFFFF, true);
      dv.setFloat64(off + 8, f64In[p], true);
      acc = (acc + dv.getUint32(off, true) + dv.getUint16(off + 4, true)) | 0;
    }
    acc = (acc ^ crc32(u8)) | 0;
    let fsum = 0;
    for (let i = 1; i < f64In.length - 1; i++) {
      const v = f64In[i - 1] * 0.25 + f64In[i] * 0.5 + f64In[i + 1] * 0.25;
      f64Out[i] = v;
      fsum += v;
    }
    acc = (acc + Math.round(fsum)) | 0;
  }
  return acc;
}

// Warmup
runBinaryWorkload(2);

const t0 = performance.now();
const res = runBinaryWorkload(25);
const t1 = performance.now();
console.log("typed_array_binary", res, (t1 - t0).toFixed(2) + "ms");
