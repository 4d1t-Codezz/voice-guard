// Voice Guard front end. No sound plays and the microphone is not touched until the user clicks.
(function () {
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const pct = (p) => Math.round(100 * p) + "%";
  // "browser": the online demo. No server; the model runs inside the visitor's browser (engine.js).
  const BROWSER = document.documentElement.dataset.mode === "browser";
  if (BROWSER) {
    $("#where").textContent = "It is checked inside your browser and never leaves your device. " +
      "The first check downloads the model once (about 140 MB), so use Wi-Fi on a phone.";
  }

  let samplesLoaded = false; // set up before the opening runs: a returning visitor jumps straight to the samples

  // ---------- guided opening ----------
  const intro = $("#intro");
  function showStep(n) {
    $$(".step", intro).forEach((s) => (s.hidden = s.dataset.step !== String(n)));
    $$(".steps li", intro).forEach((li) => {
      const k = +li.dataset.step;
      li.classList.toggle("on", k === n);
      li.classList.toggle("done", k < n);
    });
    if (n === 3) loadSamples();
  }
  $$("[data-go]", intro).forEach((b) => b.addEventListener("click", () => showStep(+b.dataset.go)));
  $$("[data-skip]", intro).forEach((b) =>
    b.addEventListener("click", () => {
      localStorage.setItem("vg-intro-seen", "1");
      $("#check").scrollIntoView();
    })
  );
  $("#replay-intro").addEventListener("click", () => {
    showStep(1);
    intro.scrollIntoView();
  });
  if (localStorage.getItem("vg-intro-seen")) {
    // returning visitor: start on the samples, the opening is still there above
    showStep(3);
  }

  // ---------- samples ----------
  async function loadSamples() {
    if (samplesLoaded) return;
    samplesLoaded = true;
    const box = $("#samples");
    let list = [];
    try {
      list = await (await fetch("samples/samples.json")).json();
    } catch (e) {
      box.innerHTML = '<p class="muted">Sample clips are missing.</p>';
      return;
    }
    list.forEach((s, i) => {
      const card = document.createElement("div");
      card.className = "sample";
      card.innerHTML = `<h3>Clip ${String.fromCharCode(65 + i)}</h3>
        <audio controls preload="none" src="samples/${s.file}"></audio>
        <button class="btn small ghost" type="button">Check this clip</button>
        <div class="out" aria-live="polite"></div>`;
      const btn = $("button", card);
      const out = $(".out", card);
      btn.addEventListener("click", async () => {
        btn.disabled = true;
        out.innerHTML = '<span class="spinner"></span>Listening…';
        try {
          const r = await checkSample(s, (t) => (out.innerHTML = `<span class="spinner"></span>${t}`));
          const right = (r.verdict === "ai" && r.truth === "ai") || (r.verdict === "real" && r.truth === "real");
          const wrong = (r.verdict === "ai" && r.truth === "real") || (r.verdict === "real" && r.truth === "ai");
          out.innerHTML = `<span class="verdict ${r.verdict}">${verdictWord(r.verdict)}</span> ${pct(r.p_ai)} chance it's AI
            <span class="truth">Answer: ${r.truth === "ai" ? "made by a computer" : "a real person"}. ${r.truth_detail}
            ${right ? "Voice Guard got this one right." : wrong ? "Voice Guard got this one wrong." : "Voice Guard was unsure."}</span>`;
        } catch (e) {
          out.innerHTML = `<span class="error">${BROWSER ? e.message : "Could not check this clip. Is the server running?"}</span>`;
          btn.disabled = false;
        }
      });
      box.appendChild(card);
    });
  }

  async function checkSample(s, onStatus) {
    if (!BROWSER) return (await fetch(`api/sample/${s.id}`, { method: "POST" })).json();
    const blob = await (await fetch(`samples/${s.file}`)).blob();
    const r = await VGEngine.check(blob, onStatus);
    return Object.assign(r, { truth: s.truth, truth_detail: s.detail });
  }

  function verdictWord(v) {
    return v === "ai" ? "Signs of an AI voice" : v === "real" ? "No signs of AI found" : "Can't tell";
  }

  // ---------- checking a clip ----------
  const result = $("#result");

  async function send(blob, name) {
    result.hidden = false;
    result.innerHTML = '<p><span class="spinner"></span>Listening to the clip…</p>';
    try {
      if (BROWSER) {
        if (blob.size > 25 * 1024 * 1024) throw new Error("That file is too big. Use a clip under 25 MB.");
        const status = (t) => (result.innerHTML = `<p><span class="spinner"></span>${t}</p>`);
        showResult(await VGEngine.check(blob, status));
        return;
      }
      const fd = new FormData();
      fd.append("file", blob, name || "clip");
      const res = await fetch("api/check", { method: "POST", body: fd });
      const r = await res.json();
      if (!res.ok) throw new Error(r.detail || "Something went wrong.");
      showResult(r);
    } catch (e) {
      result.innerHTML = `<p class="error">${e.message}</p>`;
    }
  }

  function colourFor(p) {
    // light colours for the timeline: green (real) to brick (AI)
    const a = [227, 236, 226], b = [214, 150, 130];
    const t = Math.max(0, Math.min(1, p));
    return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * t)).join(",")})`;
  }

  function showResult(r) {
    const head = {
      ai: "The voice shows signs of being made by AI.",
      real: "We found no signs that this voice was made by AI.",
      unsure: "We can't tell either way.",
    }[r.verdict];
    const tl = r.timeline.length > 1
      ? `<h4>Moment by moment</h4>
         <div class="timeline">${r.timeline.map((t) => `<div title="${t.start.toFixed(1)}–${t.end.toFixed(1)} s: ${pct(t.p_ai)} AI" style="background:${colourFor(t.p_ai)}"></div>`).join("")}</div>
         <div class="timeline-scale"><span>0 s</span><span>${r.seconds.toFixed(1)} s</span></div>`
      : "";
    const reasons = r.reasons.length ? `<h4>What we noticed</h4><ul>${r.reasons.map((x) => `<li>${x}</li>`).join("")}</ul>` : "";
    result.innerHTML = `
      <span class="verdict ${r.verdict}">${verdictWord(r.verdict)}</span>
      <p style="margin:0 0 4px">${head}</p>
      <div class="meter" aria-label="Chance the voice is AI: ${pct(r.p_ai)}">
        <div class="bar"><div class="dot" style="left:${(100 * r.p_ai).toFixed(1)}%"></div></div>
        <div class="scale"><span>Real</span><span>${pct(r.p_ai)} chance it's AI</span><span>AI</span></div>
      </div>
      ${reasons}
      ${tl}
      <p class="note">This is an estimate, not proof. If a call asks for money, hang up and call the person back on a
        number you already have.${r.trimmed_to_60s ? " Only the first 60 seconds were checked." : ""}</p>`;
  }

  // file picker + drag and drop
  const drop = $("#drop");
  $("#file").addEventListener("change", (e) => {
    const f = e.target.files[0];
    if (f) send(f, f.name);
    e.target.value = "";
  });
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => {
    const f = e.dataTransfer.files[0];
    if (f) send(f, f.name);
  });

  // microphone: only after a click
  const recBtn = $("#rec");
  const recStatus = $("#rec-status");
  let rec = null, chunks = [], timer = null, stream = null;
  recBtn.addEventListener("click", async () => {
    if (rec && rec.state === "recording") {
      rec.stop();
      return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false } });
    } catch (e) {
      recStatus.textContent = "The browser did not allow the microphone.";
      return;
    }
    chunks = [];
    rec = new MediaRecorder(stream);
    rec.ondataavailable = (e) => chunks.push(e.data);
    rec.onstop = () => {
      clearInterval(timer);
      stream.getTracks().forEach((t) => t.stop());
      recBtn.classList.remove("recording");
      recBtn.textContent = "Record from microphone";
      recStatus.textContent = "Recording finished.";
      send(new Blob(chunks, { type: rec.mimeType }), "recording.webm");
    };
    rec.start();
    let s = 0;
    recBtn.classList.add("recording");
    recBtn.textContent = "Stop recording";
    recStatus.textContent = "Recording… 0 s";
    timer = setInterval(() => {
      s += 1;
      recStatus.textContent = `Recording… ${s} s`;
      if (s >= 30) rec.stop();
    }, 1000);
  });

  // ---------- test results summary ----------
  async function loadSummary() {
    const box = $("#summary");
    let s;
    try {
      s = await (await fetch(BROWSER ? "summary.json" : "api/summary")).json();
    } catch (e) {
      box.innerHTML = '<p class="muted">Could not load the test results.</p>';
      return;
    }
    if (!s.rows) {
      box.innerHTML = '<p class="muted">Test results are not ready yet.</p>';
      return;
    }
    box.innerHTML = `<div class="tablewrap"><table>
      <thead><tr><th>Test</th><th>Clips</th><th>Fakes caught</th><th>Real voices wrongly flagged</th><th>Equal error rate</th></tr></thead>
      <tbody>${s.rows.map((r) => `<tr><td>${r.name}<span class="sub">${r.what}</span></td>
        <td class="num">${r.n.toLocaleString()}</td><td class="num">${pct(r.fakes_caught)}</td>
        <td class="num">${pct(r.reals_flagged)}</td><td class="num">${(100 * r.eer).toFixed(1)}%</td></tr>`).join("")}</tbody>
      </table></div>
      <p class="muted" style="font-size:.88rem">Equal error rate: the error rate when the setting is tuned so that
      missed fakes and false alarms are equally common. 0% is perfect, 50% is guessing. ${s.note || ""}</p>`;
  }
  loadSummary();
})();
