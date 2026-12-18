// Voice Guard in the browser: the same steps as voiceguard/detector.py, run on the visitor's own device.
// The audio is never uploaded. The model is the tested one, cut down to the layers it uses (layer 7)
// and stored with 8-bit weights (scripts/export_web_model.py; checked in experiments/check_web_model.py).
(function () {
  const SR = 16000;
  const WINDOW = 6.0, HOP = 3.0;          // seconds, as in detector.py
  const MAX_SECONDS = 60;
  const ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.wasm.min.js";
  const CACHE = "vg-model-v1";

  let head = null, session = null, loading = null;

  function loadScript(src) {
    return new Promise((ok, fail) => {
      const s = document.createElement("script");
      s.src = src;
      s.onload = ok;
      s.onerror = () => fail(new Error("Could not load the AI runtime. Check your internet connection."));
      document.head.appendChild(s);
    });
  }

  async function fetchPart(cache, url, onBytes) {
    let res = cache ? await cache.match(url) : null;
    if (!res) {
      res = await fetch(url);
      if (!res.ok) throw new Error("Could not download the model.");
      if (cache) {
        try { await cache.put(url, res.clone()); } catch (e) { /* storage full: just don't keep it */ }
      }
    }
    const reader = res.body.getReader();
    const parts = [];
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      onBytes(value.length);
    }
    return parts;
  }

  // Download (or read from the browser's cache) the model, once per visit.
  function ready(onProgress) {
    if (session) return Promise.resolve();
    if (loading) return loading;
    loading = (async () => {
      const [manifest, h] = await Promise.all([
        fetch("model/manifest.json").then((r) => r.json()),
        fetch("model/head.json").then((r) => r.json()),
        window.ort ? null : loadScript(ORT_URL),
      ]);
      head = h;
      ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      ort.env.wasm.wasmPaths = ORT_URL.replace(/[^/]+$/, "");
      const cache = "caches" in self ? await caches.open(CACHE).catch(() => null) : null;
      let got = 0;
      const all = new Uint8Array(manifest.bytes);
      let at = 0;
      for (const p of manifest.parts) {
        const chunks = await fetchPart(cache, "model/" + p, (n) => {
          got += n;
          onProgress && onProgress(got / manifest.bytes);
        });
        for (const c of chunks) { all.set(c, at); at += c.length; }
      }
      session = await ort.InferenceSession.create(all, { executionProviders: ["wasm"] });
    })();
    loading.catch(() => { loading = null; });
    return loading;
  }

  // ---------- audio ----------
  async function decode(blob) {
    const buf = await blob.arrayBuffer();
    // An offline context makes no sound. Decoding into a 16 kHz context also resamples to 16 kHz.
    const ctx = new OfflineAudioContext(1, SR, SR);
    let ab;
    try {
      ab = await ctx.decodeAudioData(buf);
    } catch (e) {
      throw new Error("Could not read that file as audio. Try WAV, MP3, M4A, OGG or FLAC.");
    }
    const n = ab.length, x = new Float32Array(n);
    for (let c = 0; c < ab.numberOfChannels; c++) {
      const d = ab.getChannelData(c);
      for (let i = 0; i < n; i++) x[i] += d[i] / ab.numberOfChannels;
    }
    return x;
  }

  // Cut quiet parts at the start and end (audio.trim_silence).
  function trimSilence(x, topDb = 40, frame = 400, hop = 160, keep = 0.05) {
    if (x.length < frame) return x;
    const n = 1 + Math.floor((x.length - frame) / hop);
    const db = new Float64Array(n);
    let max = -Infinity;
    for (let i = 0; i < n; i++) {
      let s = 0;
      for (let k = 0; k < frame; k++) { const v = x[i * hop + k]; s += v * v; }
      db[i] = 10 * Math.log10(s / frame + 1e-12);
      if (db[i] > max) max = db[i];
    }
    let first = -1, last = -1;
    for (let i = 0; i < n; i++) if (db[i] > max - topDb) { if (first < 0) first = i; last = i; }
    if (first < 0) return x;
    const pad = Math.round(keep * SR);
    const a = Math.max(0, first * hop - pad), b = Math.min(x.length, last * hop + frame + pad);
    const y = x.subarray(a, b);
    return y.length >= SR / 2 ? y : x;
  }

  function pieces(n) {
    const w = WINDOW * SR, h = HOP * SR;
    if (n <= w + h / 2) return [[0, n]];
    const starts = [];
    for (let s = 0; s <= n - w; s += h) starts.push(s);
    if (starts[starts.length - 1] + w < n) starts.push(n - w);
    return starts.map((s) => [s, s + w]);
  }

  // Share of the sound energy above 4 kHz (detector.band_share_above). Zero-padded FFT: same idea, tiny differences.
  function bandShareAbove(x, hz = 4000) {
    let N = 1;
    while (N < x.length) N <<= 1;
    const re = new Float64Array(N), im = new Float64Array(N);
    for (let i = 0; i < x.length; i++) re[i] = x[i] * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (x.length - 1)));
    fft(re, im);
    let hi = 0, all = 0;
    for (let k = 0; k <= N / 2; k++) {
      const p = re[k] * re[k] + im[k] * im[k];
      all += p;
      if ((k * SR) / N > hz) hi += p;
    }
    return hi / (all + 1e-12);
  }

  function fft(re, im) {
    const n = re.length;
    for (let i = 1, j = 0; i < n; i++) {
      let bit = n >> 1;
      for (; j & bit; bit >>= 1) j ^= bit;
      j ^= bit;
      if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
    }
    for (let len = 2; len <= n; len <<= 1) {
      const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
      for (let i = 0; i < n; i += len) {
        let cr = 1, ci = 0;
        for (let k = 0; k < len / 2; k++) {
          const a = i + k, b = a + len / 2;
          const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
          re[b] = re[a] - tr; im[b] = im[a] - ti;
          re[a] += tr; im[a] += ti;
          const t = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = t;
        }
      }
    }
  }

  // 3.8 kHz low-pass, run forwards then backwards (like scipy's sosfiltfilt, with a simpler start-up).
  function lowpass(x) {
    const pad = Math.min(1000, x.length - 1);
    const n = x.length + 2 * pad, y = new Float64Array(n);
    for (let i = 0; i < pad; i++) {
      y[i] = 2 * x[0] - x[pad - i];
      y[n - 1 - i] = 2 * x[x.length - 1] - x[x.length - 1 - (pad - i)];
    }
    for (let i = 0; i < x.length; i++) y[pad + i] = x[i];
    const pass = (v) => {
      for (const [b0, b1, b2, , a1, a2] of head.lowpass_sos) {
        let z1 = 0, z2 = 0;
        for (let i = 0; i < v.length; i++) {
          const inp = v[i], out = b0 * inp + z1;
          z1 = b1 * inp - a1 * out + z2;
          z2 = b2 * inp - a2 * out;
          v[i] = out;
        }
      }
    };
    pass(y); y.reverse(); pass(y); y.reverse();
    return Float32Array.from(y.subarray(pad, pad + x.length));
  }

  // ---------- model ----------
  async function score(wave) {
    const out = await session.run({ audio: new ort.Tensor("float32", Float32Array.from(wave), [1, wave.length]) });
    const e = out.emb.data;
    let s = head.b;
    for (let i = 0; i < e.length; i++) s += e[i] * head.w[i];
    return s;
  }
  const prob = (s) => 1 / (1 + Math.exp(-Math.max(-50, Math.min(50, head.platt_a * s + head.platt_b))));
  const r100 = (p) => Math.round(100 * p);

  // Same verdict, timeline and reasons as detector.Detector.check.
  async function check(blob, onStatus) {
    const say = onStatus || (() => {});
    say("Getting the model ready…");
    await ready((f) => say(`Downloading the model (first time only)… ${Math.round(100 * f)}%`));
    say("Reading the audio…");
    let x = await decode(blob);
    if (x.length < SR / 2) throw new Error("The clip is too short. Use at least half a second of speech.");
    const trimmedTo60 = x.length > MAX_SECONDS * SR;
    if (trimmedTo60) x = x.subarray(0, MAX_SECONDS * SR);
    x = trimSilence(x);
    const dur = x.length / SR;
    const spans = pieces(x.length);
    const scores = [];
    for (let i = 0; i < spans.length; i++) {
      say(spans.length > 1 ? `Listening… part ${i + 1} of ${spans.length}` : "Listening…");
      scores.push(await score(x.subarray(spans[i][0], spans[i][1])));
    }
    const mean = (a) => a.reduce((s, v) => s + v, 0) / a.length;
    const p = prob(mean(scores));
    const timeline = spans.map(([a, b], i) => ({ start: a / SR, end: b / SR, p_ai: prob(scores[i]) }));

    const high = bandShareAbove(x);
    const phoneLike = high < 0.0005;
    let pLow = null;
    if (!phoneLike && p >= 0.5) {
      say("Checking where the clues are…");
      const low = [];
      for (const [a, b] of spans) low.push(await score(lowpass(x.subarray(a, b))));
      pLow = prob(mean(low));
    }

    const reasons = [];
    if (phoneLike) {
      reasons.push("This sounds like phone-quality audio: almost no sound above 4 kHz. Phone audio hides many of " +
        "the clues the model listens for, so treat this result with extra caution.");
    }
    if (timeline.length > 1) {
      const top = timeline.reduce((m, t) => (t.p_ai > m.p_ai ? t : m));
      const low = timeline.reduce((m, t) => (t.p_ai < m.p_ai ? t : m));
      if (top.p_ai - low.p_ai > 0.3) {
        reasons.push(`The part from ${top.start.toFixed(1)} s to ${top.end.toFixed(1)} s sounded the most machine-made ` +
          `(${r100(top.p_ai)}%), the part from ${low.start.toFixed(1)} s to ${low.end.toFixed(1)} s the least (${r100(low.p_ai)}%).`);
      }
    }
    if (pLow !== null) {
      if (p - pLow > 0.25) {
        reasons.push("Most of the evidence is in the high frequencies (above about 4 kHz): with those removed, " +
          `the AI score falls from ${r100(p)}% to ${r100(pLow)}%. Speech generators often leave faint artefacts up there ` +
          "that people rarely notice.");
      } else {
        reasons.push("The evidence is spread through the voice itself, not only the high frequencies: with " +
          `everything above 4 kHz removed the AI score stays at ${r100(pLow)}%.`);
      }
    }
    if (p <= 0.3) {
      reasons.unshift("The patterns it learned to link with computer-made speech did not stand out in this " +
        "voice. That is not proof: in tests it let some fakes through, more often on phone audio.");
    } else if (p < 0.7) {
      reasons.unshift("Some patterns linked with computer-made speech are there, but not clearly enough to say either way.");
    }
    if (dur < 2) reasons.push(`The clip is short (${dur.toFixed(1)} s of sound after trimming silence). Short clips give less to go on.`);

    const verdict = p >= 0.7 ? "ai" : p <= 0.3 ? "real" : "unsure";
    return { verdict, p_ai: p, seconds: dur, phone_like: phoneLike, high_freq_share: high, p_ai_without_high: pLow,
             timeline, reasons, model: head.model, trimmed_to_60s: trimmedTo60 };
  }

  window.VGEngine = { check, ready };
})();
