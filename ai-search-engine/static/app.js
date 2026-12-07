const queryInput = document.getElementById("queryInput");
const modeSelect = document.getElementById("modeSelect");
const scopeSelect = document.getElementById("scopeSelect");
const providerSelect = document.getElementById("providerSelect");
const searchForm = document.getElementById("searchForm");
const searchBtn = document.getElementById("searchBtn");

const pipelineBox = document.getElementById("pipelineBox");
const pipelinePulse = document.getElementById("pipelinePulse");
const statusText = document.getElementById("statusText");
const subqueriesWrap = document.getElementById("subqueriesWrap");
const metricsLine = document.getElementById("metricsLine");

const answerCard = document.getElementById("answerCard");
const answerBody = document.getElementById("answerBody");
const followupsWrap = document.getElementById("followupsWrap");

const sourcesList = document.getElementById("sourcesList");
const sourceCount = document.getElementById("sourceCount");
const kbCount = document.getElementById("kbCount");
const kbMeta = document.getElementById("kbMeta");
const kbFileInput = document.getElementById("kbFileInput");
const reindexBtn = document.getElementById("reindexBtn");

let currentAnswer = "";
let currentSources = [];

function escapeHtml(str) {
  return str
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function renderMarkdown(md) {
  const escaped = escapeHtml(md);
  const codeBlocks = [];
  let text = escaped.replace(/```([\s\S]*?)```/g, (_, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
    return `@@CODEBLOCK_${idx}@@`;
  });

  text = text
    .replace(/^#### (.*)$/gm, "<h4>$1</h4>")
    .replace(/^### (.*)$/gm, "<h3>$1</h3>")
    .replace(/^## (.*)$/gm, "<h2>$1</h2>")
    .replace(/^# (.*)$/gm, "<h1>$1</h1>")
    .replace(/^&gt; (.*)$/gm, "<blockquote>$1</blockquote>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*(.+?)\*/g, "<em>$1</em>")
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\[(\d+)\]/g, (_, n) => `<a class="cite-badge" href="#source-${n}">[${n}]</a>`);

  // Convert simple bullet lines into lists and paragraphs
  const lines = text.split("\n");
  const out = [];
  let inList = false;
  for (const line of lines) {
    if (/^\s*[-*] /.test(line)) {
      if (!inList) {
        out.push("<ul>");
        inList = true;
      }
      out.push(`<li>${line.replace(/^\s*[-*] /, "")}</li>`);
    } else {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
      if (line.trim() === "") {
        out.push("<br/>");
      } else if (/^<(h\d|blockquote|pre)/.test(line)) {
        out.push(line);
      } else {
        out.push(`<p>${line}</p>`);
      }
    }
  }
  if (inList) out.push("</ul>");

  let html = out.join("\n");
  codeBlocks.forEach((blk, idx) => {
    html = html.replace(`@@CODEBLOCK_${idx}@@`, blk);
  });
  return html;
}

function renderSources(sources) {
  currentSources = sources;
  sourceCount.textContent = String(sources.length);
  if (!sources.length) {
    sourcesList.innerHTML = `<p class="muted">No external sources matched.</p>`;
    return;
  }
  sourcesList.innerHTML = sources
    .map(
      (s) => `
      <div class="source-item" id="source-${s.index}">
        <div><a href="${escapeHtml(s.url)}" target="_blank" rel="noopener">[${s.index}] ${escapeHtml(s.title)}</a></div>
        <div class="source-meta">${escapeHtml(s.domain)} • ${s.source_type} • score ${s.relevance_score}</div>
        <p class="source-snippet">${escapeHtml(s.snippet)}</p>
      </div>`
    )
    .join("");
}

async function refreshHardware() {
  try {
    const res = await fetch("/api/hardware");
    if (!res.ok) return;
    const hw = await res.json();
    document.getElementById("hwCpu").textContent = `${hw.cpu_percent.toFixed(0)}% (${hw.cpu_cores}T)`;
    document.getElementById("hwRam").textContent = `${hw.ram_used_gb}/${hw.ram_total_gb} GB`;
    if (hw.gpu_name) {
      const vram = hw.vram_total_mb ? `${Math.round(hw.vram_used_mb || 0)}/${Math.round(hw.vram_total_mb)} MB` : "CUDA";
      const temp = hw.gpu_temp_c ? ` • ${hw.gpu_temp_c}°C` : "";
      document.getElementById("hwGpu").textContent = `${hw.gpu_name.replace("NVIDIA GeForce ", "")} (${vram}${temp})`;
    } else {
      document.getElementById("hwGpu").textContent = "CPU Mode";
    }
    document.getElementById("hwLlm").textContent = hw.active_llm || "auto";
  } catch {
    // Ignore transient polling errors
  }
}

async function refreshKB() {
  try {
    const res = await fetch("/api/kb/stats");
    if (!res.ok) return;
    const kb = await res.json();
    kbCount.textContent = `${kb.documents_count} docs`;
    kbMeta.textContent = `${kb.chunks_count} chunks • ${kb.knowledge_base_dir}`;
  } catch {
    // Ignore
  }
}

async function runSearch(query) {
  currentAnswer = "";
  searchBtn.disabled = true;
  pipelineBox.classList.remove("hidden");
  pipelinePulse.classList.remove("done");
  answerCard.classList.remove("hidden");
  answerBody.innerHTML = `<p class="muted">Gathering evidence...</p>`;
  followupsWrap.innerHTML = "";
  subqueriesWrap.innerHTML = "";
  metricsLine.textContent = "";
  statusText.textContent = "Starting search pipeline...";

  try {
    const response = await fetch("/api/search/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query,
        mode: modeSelect.value,
        scope: scopeSelect.value,
        provider: providerSelect.value || null,
      }),
    });

    if (!response.ok || !response.body) {
      throw new Error(`HTTP ${response.status}`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const events = buffer.split("\n\n");
      buffer = events.pop() || "";

      for (const rawEvent of events) {
        const line = rawEvent.trim();
        if (!line.startsWith("data:")) continue;
        const payload = JSON.parse(line.slice(5).trim());

        if (payload.type === "status") {
          statusText.textContent = payload.data.message || payload.data.stage;
        } else if (payload.type === "subqueries") {
          subqueriesWrap.innerHTML = payload.data
            .map((q) => `<span class="chip">${escapeHtml(q)}</span>`)
            .join("");
        } else if (payload.type === "sources") {
          renderSources(payload.data);
        } else if (payload.type === "metrics") {
          const m = payload.data;
          metricsLine.textContent =
            `Crawled ${m.documents_crawled} pages • ${m.chunks_indexed} chunks • ` +
            `Embed: ${m.embedding_device} • Rerank: ${m.reranker_device} • ` +
            `LLM: ${m.provider}:${m.model} • Retrieval: ${m.retrieval_ms} ms`;
        } else if (payload.type === "token") {
          currentAnswer += payload.data;
          answerBody.innerHTML = renderMarkdown(currentAnswer);
        } else if (payload.type === "followups") {
          followupsWrap.innerHTML =
            `<strong class="small muted">Suggested Follow-ups</strong>` +
            payload.data
              .map(
                (q) =>
                  `<button class="followup-btn" type="button" data-q="${escapeHtml(q)}">↳ ${escapeHtml(q)}</button>`
              )
              .join("");
          followupsWrap.querySelectorAll(".followup-btn").forEach((btn) => {
            btn.addEventListener("click", () => {
              queryInput.value = btn.dataset.q;
              runSearch(btn.dataset.q);
            });
          });
        } else if (payload.type === "done") {
          pipelinePulse.classList.add("done");
          statusText.textContent = `Completed in ${(payload.data.total_ms / 1000).toFixed(2)}s`;
          refreshHardware();
        } else if (payload.type === "error") {
          pipelinePulse.classList.add("done");
          statusText.textContent = `Error: ${payload.data.message}`;
        }
      }
    }
  } catch (err) {
    pipelinePulse.classList.add("done");
    statusText.textContent = `Search failed: ${err.message}`;
  } finally {
    searchBtn.disabled = false;
  }
}

searchForm.addEventListener("submit", (e) => {
  e.preventDefault();
  const q = queryInput.value.trim();
  if (q) runSearch(q);
});

queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    const q = queryInput.value.trim();
    if (q) runSearch(q);
  }
});

reindexBtn.addEventListener("click", async () => {
  reindexBtn.disabled = true;
  reindexBtn.textContent = "Indexing...";
  try {
    await fetch("/api/kb/reindex", { method: "POST" });
    await refreshKB();
  } finally {
    reindexBtn.disabled = false;
    reindexBtn.textContent = "Re-index Docs";
  }
});

kbFileInput.addEventListener("change", async () => {
  const file = kbFileInput.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  kbMeta.textContent = `Uploading & indexing ${file.name}...`;
  await fetch("/api/kb/upload", { method: "POST", body: form });
  kbFileInput.value = "";
  await refreshKB();
});

refreshHardware();
refreshKB();
setInterval(refreshHardware, 4000);
