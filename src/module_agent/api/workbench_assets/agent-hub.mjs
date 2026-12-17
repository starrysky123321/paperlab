import { WorkbenchApi, escapeHtml as e, safeUrl, exampleTestCommand, reproductionStatus } from "./core.mjs";
import { addTopicOptions, fillResearchProfile, readResearchProfile } from "./profile-fields.mjs";

const $ = (id) => document.getElementById(id);
const api = new WorkbenchApi();
const chips = (values) => values.length ? values.map((v) => `<span class="agent-chip">${e(v)}</span>`).join("") : '<span>暂无</span>';
const status = (id, message, error = false) => { $(id).textContent = message; $(id).classList.toggle("error", error); };
const user = () => { if (!currentUser) throw new Error("请先登录。"); return currentUser.id; };
let currentUser = null;
const tokenKey = "module-agent.auth.token.v1";
const pathUser = (value) => encodeURIComponent(value);
const link = (url, label) => { const safe = safeUrl(url); return safe ? `<a href="${e(safe)}" target="_blank" rel="noopener noreferrer">${e(label)}</a>` : e(label); };
let currentDigests = [];
let searchResults = [];
let traces = [];
const pollTimers = new Map();
const cancelling = new Set();
const githubUrls = (paper) => [...new Set([...(paper.github_urls || []), ...((paper.abstract || "").match(/https:\/\/github\.com\/[A-Za-z0-9][A-Za-z0-9-]{0,38}\/[A-Za-z0-9_.-]+/gi) || [])].map((url) => url.replace(/[.,;:]+$/, "")).filter((url) => /^https:\/\/github\.com\/[A-Za-z0-9][A-Za-z0-9-]{0,38}\/[A-Za-z0-9_.-]+$/i.test(url)))];
let selectedPaper = null;
let discoveryVersion = 0;
let suggestedRepo = "";
const repoField = $("agent-repo-url");
const discoverButton = $("agent-discover");
function resetDiscovery(paper) {
  discoveryVersion++;
  selectedPaper = paper;
  discoverButton.disabled = false;
  if (repoField.value === suggestedRepo) repoField.value = "";
  suggestedRepo = "";
  $("agent-empty").checked = false;
  $("agent-empty-option").hidden = !paper;
  $("agent-candidates").innerHTML = "";
  status("agent-discovery-status", "");
  if (paper) showCandidates(githubUrls(paper));
}

function showCandidates(urls, sources = []) {
  const candidates = githubUrls({ github_urls: urls });
  $("agent-candidates").innerHTML = [
    ...candidates.map(url => link(url, url.slice("https://github.com/".length))),
    ...sources.filter(safeUrl).map((url, i) => link(url, `依据 ${i + 1}`)),
  ].join(" ");
}

for (const id of ["agent-paper-title", "agent-pdf-url"]) {
  $(id).addEventListener("input", () => {
    const needsConfirmation = !$("agent-empty-option").hidden;
    resetDiscovery(id === "agent-pdf-url" ? selectedPaper : null);
    if (needsConfirmation) $("agent-empty-option").hidden = false;
  });
}
repoField.addEventListener("input", () => {
  discoveryVersion++;
  suggestedRepo = "";
  discoverButton.disabled = false;
  status("agent-discovery-status", "");
});

discoverButton.addEventListener("click", async () => {
  const title = $("agent-paper-title").value.trim();
  const report = (message, error = false) => status("agent-discovery-status", message, error);
  if (!title) return report("请先填写论文标题。", true);
  const version = ++discoveryVersion;
  const paper = selectedPaper || {};
  const urls = githubUrls(paper);
  discoverButton.disabled = true;
  $("agent-empty-option").hidden = false;
  $("agent-empty").checked = false;
  if (repoField.value === suggestedRepo) repoField.value = "";
  suggestedRepo = "";
  showCandidates(urls);
  report("正在核对论文与仓库的对应关系…");
  try {
    const result = await api.request("/code/discover", {
      method: "POST", timeoutMs: 120000,
      body: {
        title, source: paper.source || "manual", source_id: paper.source_id || paper.arxiv_id || "preview",
        pdf_url: $("agent-pdf-url").value.trim() || null, landing_page_url: paper.landing_page_url,
        doi: paper.doi, authors: (paper.authors || []).slice(0, 100), abstract: paper.abstract,
        supplementary_urls: (paper.github_urls || []).slice(0, 20),
      },
    });
    if (version !== discoveryVersion) return;
    const url = githubUrls({ github_urls: [result.repository_url || ""] })[0];
    showCandidates([...urls, ...(result.candidates || []), ...(url ? [url] : [])], result.sources);
    if (url && !repoField.value.trim() && !$("agent-workspace").value.trim()) {
      repoField.value = suggestedRepo = url;
    }
    report([url ? `推荐仓库：${url}。请核对后启动。` : "未能确认可用仓库，请手动核对候选链接。", result.reason].filter(Boolean).join(" "));
  } catch (error) {
    if (version === discoveryVersion) report(`仓库识别失败，可手动填写链接。 ${error.message}`, true);
  } finally {
    if (version === discoveryVersion) discoverButton.disabled = false;
  }
});

function handoff(paper) {
  $("agent-paper-title").value = paper.title;
  repoField.value = "";
  resetDiscovery(paper);
  $("agent-pdf-url").value = paper.pdf_url || "";
  $("agent-workspace").value = "";
  $("agent-test-file").value = "";
  $("agent-protocol").value = "";
  $("agent-objective").value = `复现论文：${paper.title}`;
  switchAgentTab("react");
  status("agent-react-status", "已填写论文。可识别仓库或手动填写，候选链接可能属于对比方法。");
  run("agent-tools", loadTools);
  run("agent-react-status", loadTraces);
}

const profileForm = $("agent-profile-form");
const onboardingForm = $("onboarding-form");
addTopicOptions(profileForm);
addTopicOptions(onboardingForm);
const profilePath = (id) => `/v1/memory/profiles/${pathUser(id)}`;

async function loadProfile(id = user()) {
  status("agent-profile-status", "正在加载画像…");
  const profile = await api.request(profilePath(id));
  if (user() !== id) return;
  fillResearchProfile(profileForm, profile);
  $("agent-save-profile").disabled = false;
  status("agent-profile-status", "");
}

async function loadDigests(id = user()) {
  status("agent-digest-status", "正在加载日报…");
  const reports = await api.request(`/v1/digest/users/${pathUser(id)}?limit=3`);
  if (user() !== id) return;
  showDigests(reports);
}

function showDigests(reports) {
  currentDigests = reports;
  const filter = $("agent-filter-topic");
  const selected = filter.value;
  const topics = [...new Set(reports.flatMap((report) => report.topics_queried || []))];
  filter.replaceChildren(new Option("全部方向", ""), ...topics.map((topic) => new Option(topic, topic)));
  filter.value = topics.includes(selected) ? selected : "";
  $("agent-digest-filter").hidden = !topics.length;
  renderDigests();
  status("agent-digest-status", reports.length ? "" : "暂无日报。保存订阅方向后，可立即更新今日推荐。");
}

function renderCard(paper, index) {
  const fallbackUrl = paper.source === "arxiv" ? `https://arxiv.org/abs/${encodeURIComponent(paper.arxiv_id)}` : "";
  const type = paper.formally_published ? paper.venue || "正式发表" : paper.source === "arxiv" ? "预印本" : "发表状态未核验";
  const summaryLabel = paper.summary_source === "abstract" ? "摘要摘录（原文）" : "论文概括";
  const summary = paper.paper_summary
    ? `<p class="digest-summary"><strong>${summaryLabel}</strong><br>${e(paper.paper_summary)}</p>` : "";
  const showReason = paper.why_recommended && (paper.reason_source === "llm" || !paper.paper_summary);
  const reasonLabel = paper.reason_source === "llm" ? "阅读建议" : "入选依据";
  const reason = showReason
    ? `<p class="digest-reason"><strong>${reasonLabel}</strong><br>${e(paper.why_recommended)}</p>` : "";
  const evidence = paper.reason_evidence
    ? `<details class="digest-evidence"><summary>查看论文原文依据</summary><p>${e(paper.reason_evidence)}</p></details>` : "";
  const related = paper.related_topics?.length ? `<p>也相关 · ${e(paper.related_topics.join("、"))}</p>` : "";
  const code = (paper.github_urls || []).map((url) => `<span class="agent-chip">${link(url, "代码链接")}</span>`).join("");
  return `<article class="agent-card">
    <h5>${link(paper.landing_page_url || fallbackUrl, paper.title)}</h5>
    <p>${e(type)} · ${e((paper.published_at || "").slice(0, 10))}</p>
    <p>${e((paper.authors || []).join("、") || "作者未知")}${paper.institutions?.length ? ` · ${e(paper.institutions.join("、"))}` : ""}</p>
    ${summary}${reason}
    ${evidence}${related}
    <div class="agent-actions">
      ${paper.pdf_url ? `<span class="agent-chip">${link(paper.pdf_url, "PDF")}</span>` : ""}${code}
      <button class="button small" type="button" data-agent-like="${index}">喜欢</button>
      <button class="button small" type="button" data-agent-dismiss="${index}">不感兴趣</button>
      <button class="button primary small" type="button" data-agent-select="${index}">复现这篇论文</button>
    </div>
  </article>`;
}

function renderDigests() {
  const selectedTopic = $("agent-filter-topic").value;
  $("agent-digests").innerHTML = currentDigests.map((report, ri) => {
    const hasGroups = report.items.some((paper) => paper.topic) || !report.items.length;
    const groups = hasGroups ? report.topics_queried : [""];
    if (selectedTopic && !groups.includes(selectedTopic)) return "";
    const sections = groups.filter((topic) => !selectedTopic || topic === selectedTopic).map((topic) => {
      const cards = report.items.map((paper, pi) => (paper.topic || "") === topic ? renderCard(paper, `${ri}:${pi}`) : "").join("");
      return `<section class="digest-topic"><h4>${e(topic || "论文")}</h4>${cards || '<p class="field-hint">该方向今天没有达到推荐门槛的新论文。</p>'}</section>`;
    }).join("");
    return `<div><h3>${e(report.digest_date)} 科研日报</h3>${sections}</div>`;
  }).join("");
}
$("agent-filter-topic").addEventListener("change", renderDigests);

async function loadTools() {
  const tools = await api.request("/v1/react/tools");
  $("agent-tools").innerHTML = chips(tools.map((tool) => tool.name));
}
function renderTraces() {
  $("agent-stop").hidden = !traces.some((trace) => trace.status === "RUNNING");
  const expandedLogs = new Set([...$("agent-traces").querySelectorAll(".agent-log[open]")].map((node) => node.parentElement.dataset.traceId));
  const openIds = new Set([...$("agent-traces").querySelectorAll("details.agent-trace[open]")].map((node) => node.dataset.traceId));
  $("agent-traces").innerHTML = traces.map((trace) => {
    const memory = trace.working_memory_snapshot || {};
    const last = memory.last_execution;
    const env = memory.environment;
    const experiment = memory.experiment;
    const running = trace.status === "RUNNING";
    const summary = trace.status === "COMPLETED" && trace.final_summary?.startsWith("Unverified completion (")
      ? "本次没有独立验证复现目标。请结合下方执行记录和实验产物判断结果。"
      : trace.final_summary;
    const details = (memory.recent_steps || []).map((step) => `
      <div class="agent-step">
        <strong>第 ${e(step.step)} 步 · ${e(step.action_name || "无")}</strong>
        <pre>${e(JSON.stringify(step.action_args || {}, null, 2))}</pre>
        <p>${e(step.observation || "")}</p>
      </div>`).join("");
    return `<details class="agent-card agent-trace" data-trace-id="${e(trace.trace_id)}" ${openIds.has(trace.trace_id) || running ? "open" : ""}>
      <summary>${e(trace.paper_title)} · ${e(reproductionStatus(trace))} · ${e(trace.steps_taken)} 步</summary>
      <p>${e(new Date(trace.created_at).toLocaleString("zh-CN"))}</p>
      ${running ? `<button type="button" class="button small react-stop" data-cancel-trace="${e(trace.trace_id)}">停止复现</button>` : ""}
      ${env ? `<p><strong>运行环境</strong>　Python ${e(env.python_version)} · ${e(env.cpu_limit)} CPU · ${e(env.memory_limit_mb)} MiB</p>
        <div class="agent-chips">${chips(env.packages || [])}</div>` : ""}
      ${last ? `<p><strong>最近执行</strong>　第 ${e(last.step)} 步 · 退出码 ${e(last.exit_code)}</p>
        <pre class="agent-result">${e(last.command)}
${e(last.output)}</pre>` : ""}
      ${experiment?.case_count ? `<p><strong>独立验收</strong>　${e(experiment.matches)} / ${e(experiment.case_count)} 组匹配</p>` : ""}
      ${experiment?.reason ? `<p>验收未通过 · ${e(experiment.reason)}</p>` : ""}
      ${summary ? `<p>${e(summary)}</p>` : ""}
      <details class="agent-log" ${expandedLogs.has(trace.trace_id) ? "open" : ""}><summary>查看执行记录与工作记忆</summary>
        <p>固定事实</p><div class="agent-chips">${chips(memory.pinned_facts || [])}</div>
        <p>压缩摘要</p><pre>${e(memory.compressed_summary || "暂无")}</pre>
        ${details || "<p>暂无最近步骤。</p>"}
      </details>
    </details>`;
  }).join("") || '<p class="field-hint">暂无轨迹。</p>';
}
function updateTrace(trace) {
  traces = [trace, ...traces.filter((item) => item.trace_id !== trace.trace_id)];
  renderTraces();
  if (trace.status === "RUNNING") schedulePoll(trace.trace_id);
  else { clearTimeout(pollTimers.get(trace.trace_id)); pollTimers.delete(trace.trace_id); }
}
function schedulePoll(id) {
  if (pollTimers.has(id) || cancelling.has(id)) return;
  pollTimers.set(id, setTimeout(async () => {
    pollTimers.delete(id);
    try {
      const trace = await api.request(`/v1/react/traces/${encodeURIComponent(id)}`);
      if (cancelling.has(id)) return;
      updateTrace(trace);
      status("agent-react-status", trace.status === "RUNNING" ? "复现进行中…" : `复现已结束 · ${reproductionStatus(trace)}`);
    } catch (error) {
      if (cancelling.has(id)) return;
      status("agent-react-status", `轨迹更新失败，将重试：${error.message}`, true);
      schedulePoll(id);
    }
  }, 2000));
}
async function cancelTrace(id) {
  cancelling.add(id);
  clearTimeout(pollTimers.get(id)); pollTimers.delete(id);
  try {
    const trace = await api.request(`/v1/react/traces/${encodeURIComponent(id)}/cancel`, { method: "POST" });
    updateTrace(trace);
    status("agent-react-status", `复现已结束 · ${reproductionStatus(trace)}`);
  } catch (error) {
    cancelling.delete(id); schedulePoll(id); throw error;
  }
}
$("agent-stop").addEventListener("click", () => {
  const trace = traces.find((item) => item.status === "RUNNING");
  if (trace) run("agent-react-status", () => cancelTrace(trace.trace_id));
});
$("agent-traces").addEventListener("click", (event) => {
  const button = event.target.closest("[data-cancel-trace]");
  if (button) run("agent-react-status", () => cancelTrace(button.dataset.cancelTrace));
});
$("agent-cleanup").addEventListener("click", () => run("agent-react-status", async () => {
  const result = await api.request("/v1/react/workspaces/cleanup", { method: "POST" });
  status("agent-react-status", `已清理 ${result.removed_count} 个工作区，释放 ${(result.freed_bytes / 1048576).toFixed(2)} MB。`);
}));
async function loadTraces() {
  const loaded = await api.request("/v1/react/traces");
  traces = loaded;
  renderTraces();
  traces.filter((trace) => trace.status === "RUNNING").forEach((trace) => schedulePoll(trace.trace_id));
}
window.addEventListener("pagehide", () => { for (const timer of pollTimers.values()) clearTimeout(timer); pollTimers.clear(); });
async function run(statusId, fn) { try { await fn(); } catch (error) { status(statusId, `操作失败：${error.message}`, true); } }
$("agent-memory").addEventListener("toggle", () => {
  if ($("agent-memory").open && currentUser) run("agent-profile-status", () => loadProfile());
});
profileForm.addEventListener("submit", (event) => {
  event.preventDefault();
  run("agent-profile-status", async () => {
    const id = user();
    const button = $("agent-save-profile");
    button.disabled = true;
    try {
      await api.request(profilePath(id), { method: "PUT", body: readResearchProfile(profileForm) });
      status("agent-profile-status", "偏好已保存。可更新今日推荐以立即应用。");
    } finally { button.disabled = false; }
  });
});
$("agent-clear-memory").addEventListener("click", () => {
  if (!window.confirm("清空用于推荐的检索、选文和反馈记录？")) return;
  run("agent-profile-status", async () => {
    await api.request(`${profilePath(user())}/feedback`, { method: "DELETE" });
    status("agent-profile-status", "个性化记录已清空。");
  });
});
async function generateDigest(id) {
  status("agent-digest-status", "正在生成今日推荐…");
  const report = await api.request("/v1/digest/generate", { method: "POST", body: { refresh: true }, timeoutMs: 240000 });
  if (user() === id) showDigests([report, ...currentDigests.filter((entry) => entry.digest_date !== report.digest_date)].slice(0, 3));
}
$("agent-generate").addEventListener("click", (event) => {
  const button = event.currentTarget;
  run("agent-digest-status", async () => {
    button.disabled = true;
    try { await generateDigest(user()); } finally { button.disabled = false; }
  });
});
const settingsDialog = $("digest-settings-dialog");
const settingsButtons = [$("digest-settings-save"), $("digest-settings-generate")];
const topicRows = $("digest-topic-rows");
const topicValues = () => [...topicRows.querySelectorAll("input")].map((input) => input.value.trim()).filter(Boolean);
function updateTopicHint() {
  const count = new Set(topicValues().map((value) => value.toLocaleLowerCase())).size;
  const quota = Number($("digest-setting-per-topic").value) || 0;
  $("digest-topic-hint").textContent = `当前 ${count} 个方向 × ${quota} 篇 = 最多 ${count * quota} 篇`;
}
function addTopicRow(value = "", focus = false) {
  const row = document.createElement("div");
  row.className = "digest-topic-row";
  const input = document.createElement("input");
  input.type = "text";
  input.maxLength = 120;
  input.value = value;
  input.placeholder = "输入研究方向";
  input.setAttribute("aria-label", "研究方向");
  input.addEventListener("input", updateTopicHint);
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "digest-icon-button";
  remove.textContent = "×";
  remove.setAttribute("aria-label", "移除研究方向");
  remove.addEventListener("click", () => { row.remove(); updateTopicHint(); });
  row.append(input, remove);
  topicRows.append(row);
  updateTopicHint();
  if (focus) input.focus();
}
$("digest-add-topic").addEventListener("click", () => addTopicRow("", true));
$("digest-setting-per-topic").addEventListener("input", updateTopicHint);
$("digest-settings-close").addEventListener("click", () => settingsDialog.close());
$("digest-settings-cancel").addEventListener("click", () => settingsDialog.close());
$("digest-settings-toggle").addEventListener("click", () => {
  settingsDialog.showModal();
  settingsButtons.forEach((button) => { button.disabled = true; });
  run("digest-settings-status", async () => {
    status("digest-settings-status", "正在加载设置…");
    const id = user();
    const profile = await api.request(profilePath(id));
    if (user() !== id || !settingsDialog.open) return;
    topicRows.replaceChildren();
    (profile.research_topics || []).forEach((topic) => addTopicRow(topic));
    $("digest-setting-per-topic").value = profile.digest_per_topic_k ?? 3;
    $("digest-setting-excluded").value = (profile.excluded_keywords || []).join("，");
    $("digest-setting-require-code").checked = Boolean(profile.digest_require_code);
    updateTopicHint();
    settingsButtons.forEach((button) => { button.disabled = false; });
    status("digest-settings-status", "");
  });
});
$("digest-settings-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const generate = event.submitter === $("digest-settings-generate");
  run("digest-settings-status", async () => {
    const id = user();
    const terms = (value) => value.split(/[,，\n]/).map((term) => term.trim()).filter(Boolean);
    settingsButtons.forEach((button) => { button.disabled = true; });
    try {
      const profile = await api.request(profilePath(id), { method: "PUT", body: {
        digest_per_topic_k: Number($("digest-setting-per-topic").value),
        research_topics: topicValues(),
        excluded_keywords: terms($("digest-setting-excluded").value),
        digest_require_code: $("digest-setting-require-code").checked,
      } });
      if (user() !== id) return;
      if ($("agent-memory").open) fillResearchProfile(profileForm, profile);
      settingsDialog.close();
      if (generate) run("agent-digest-status", () => generateDigest(id));
      else status("agent-digest-status", "日报设置已保存。");
    } finally { settingsButtons.forEach((button) => { button.disabled = false; }); }
  });
});
$("agent-digests").addEventListener("click", (event) => {
  const button = event.target.closest("[data-agent-select], [data-agent-dismiss], [data-agent-like]");
  if (!button) return;
  run("agent-digest-status", async () => {
    const [ri, pi] = (button.dataset.agentSelect || button.dataset.agentDismiss || button.dataset.agentLike).split(":").map(Number);
    const report = currentDigests[ri], paper = report?.items[pi], id = user();
    if (report?.user_id !== id || !paper) throw new Error("请先重新加载日报。");
    button.disabled = true;
    try {
      if (button.dataset.agentSelect) {
        const choice = { ...paper, selectionPending: true };
        handoff(choice);
        try {
          const result = await api.request(`/v1/digest/${encodeURIComponent(report.digest_id)}/select`, {
            method: "POST", body: { arxiv_id: paper.arxiv_id },
          });
          paper.selected_for_repro = result.selected_for_repro;
          if (result.selected_for_repro) choice.selected_source_id = paper.arxiv_id;
        } catch {
          if (selectedPaper === choice) {
            status("agent-react-status", "选文记录未保存。仍可复现，本次结果不会更新推荐。", true);
          }
        } finally {
          choice.selectionPending = false;
        }
      } else {
        const disliked = Boolean(button.dataset.agentDismiss);
        await api.request(`${profilePath(id)}/feedback`, {
          method: "POST", body: {
            paper_source_id: paper.arxiv_id, title: paper.title, action: disliked ? "DISMISSED" : "LIKED",
            keywords: [...new Set([paper.topic, ...(paper.feature_tags || []), ...(paper.matched_terms || [])].filter(Boolean))],
          },
        });
        if (disliked) {
          for (const digest of currentDigests) digest.items = digest.items.filter((item) => item.arxiv_id !== paper.arxiv_id);
          renderDigests();
        }
        status("agent-digest-status", disliked ? "已隐藏这篇论文。" : "已记录喜欢。");
      }
    } finally { button.disabled = false; }
  });
});
$("agent-search-form").addEventListener("submit", (event) => {
  event.preventDefault();
  run("agent-search-status", async () => {
    const button = event.currentTarget.querySelector('button[type="submit"]');
    const topic = $("agent-search-topic").value.trim();
    if (!topic) throw new Error("请填写研究主题。");
    button.disabled = true; status("agent-search-status", "正在检索、去重并筛选论文…");
    try {
      const today = new Date().toISOString().slice(0, 10);
      const result = await api.request("/literature/search", { method: "POST", body: { topic, description: topic, start_date: "2000-01-01", end_date: today, keywords: [], exclusion_keywords: [], venues: [], max_results: 20 }, timeoutMs: 240000 });
      searchResults = result.selected_papers || [];
      $("agent-search-results").innerHTML = searchResults.map((paper, index) => `<article class="agent-card"><h3>${link(paper.landing_page_url, paper.title)}</h3><p>${e((paper.authors || []).join("、") || "作者未知")} · ${e(paper.publication_year || "年份未知")}</p>${paper.abstract ? `<p>${e(paper.abstract)}</p>` : ""}<div class="agent-actions">${paper.pdf_url ? `<span class="agent-chip">${link(paper.pdf_url, "PDF")}</span>` : ""}${githubUrls(paper).map((url) => `<span class="agent-chip">${link(url, "GitHub")}</span>`).join("")}<button class="button primary small" type="button" data-search-reproduce="${index}">复现这篇论文</button></div></article>`).join("");
      status("agent-search-status", `${searchResults.length ? `筛选出 ${searchResults.length} 篇论文。` : "没有符合筛选条件的论文。"}${result.warnings?.length ? ` ${result.warnings.join("；")}` : ""}`);
    } finally { button.disabled = false; }
  });
});
$("agent-search-results").addEventListener("click", (event) => {
  const button = event.target.closest("[data-search-reproduce]");
  if (button && searchResults[Number(button.dataset.searchReproduce)]) handoff(searchResults[Number(button.dataset.searchReproduce)]);
});
$("agent-react-form").addEventListener("submit", (event) => { event.preventDefault(); run("agent-react-status", async () => {
  const button = event.currentTarget.querySelector('button[type="submit"]');
  const repo = $("agent-repo-url").value.trim(), workspace = $("agent-workspace").value.trim();
  if (discoverButton.disabled) throw new Error("请等待仓库识别完成。");
  if (!repo && !workspace && !$("agent-empty-option").hidden && !$("agent-empty").checked) {
    throw new Error("请填写仓库或本地目录，或确认从空白工作区开始。");
  }
  const acceptance = exampleTestCommand($("agent-test-file").value);
  const protocol = $("agent-protocol").value || null;
  if (protocol && selectedPaper?.selectionPending) throw new Error("请等待日报选文记录保存后再启动独立验收。");
  if (protocol && (acceptance || $("agent-network").value !== "none")) {
    throw new Error("独立验收需要断网模式，请清空 unittest 文件名。");
  }
  button.disabled = true; status("agent-react-status", "正在启动复现…");
  try {
    const trace = await api.request("/v1/react/reproduce", { method: "POST", body: { experiment_protocol: protocol, selected_source_id: selectedPaper?.selected_source_id, acceptance_command: acceptance, paper_title: $("agent-paper-title").value.trim(), pdf_url: $("agent-pdf-url").value.trim() || null, repo_url: repo || null, workspace_path: workspace || null, objective: $("agent-objective").value.trim() || null, sandbox_mode: $("agent-sandbox").value, network_mode: $("agent-network").value, cpu_limit: Number($("agent-cpu").value), memory_limit_mb: Number($("agent-memory-limit").value), command_timeout_seconds: Number($("agent-timeout").value), max_steps: Number($("agent-max-steps").value), async_mode: true } });
    updateTrace(trace); status("agent-react-status", "复现已启动，正在更新轨迹…");
  } finally { button.disabled = false; }
}); });

function switchAgentTab(name, closeSidebar = true) {
  $("agent-hub").hidden = false;
  $("create-view").hidden = true;
  $("run-view").hidden = true;
  $("digest-panel").hidden = name !== "digest";
  $("search-panel").hidden = name !== "search";
  $("react-panel").hidden = name !== "react";
  for (const id of ["nav-digest", "nav-search", "nav-react", "new-task"]) {
    const active = id === `nav-${name}`;
    $(id).classList.toggle("active", active);
    if (active) $(id).setAttribute("aria-current", "page");
    else $(id).removeAttribute("aria-current");
  }
  if (closeSidebar && document.body.classList.contains("sidebar-open")) $("menu-toggle").click();
}
let activeTab = "digest";
function openAgentTab(name, closeSidebar = true) {
  activeTab = name;
  switchAgentTab(name, closeSidebar);
  if (!currentUser) return;
  if (name === "digest") run("agent-digest-status", () => loadDigests());
  else if (name === "react") {
    run("agent-tools", () => loadTools());
    run("agent-react-status", () => loadTraces());
  }
}
for (const name of ["digest", "search", "react"]) {
  $(`nav-${name}`).addEventListener("click", () => openAgentTab(name));
}
$("account-action").addEventListener("click", () => {
  localStorage.removeItem(tokenKey);
  window.location.replace("/login");
});
function finishOnboarding(skip) {
  run("onboarding-status", async () => {
    const buttons = onboardingForm.querySelectorAll(".onboarding-actions button");
    buttons.forEach((button) => { button.disabled = true; });
    try {
      const profile = readResearchProfile(onboardingForm);
      if (!skip && !profile.research_topics.length) throw new Error("请填写至少一个兴趣方向。");
      currentUser = await api.request("/v1/auth/onboarding", { method: "POST", body: skip ? { skip: true } : profile });
      $("onboarding-dialog").close();
      if (!skip) openAgentTab("digest");
    } finally { buttons.forEach((button) => { button.disabled = false; }); }
  });
}
onboardingForm.addEventListener("submit", (event) => { event.preventDefault(); finishOnboarding(false); });
$("onboarding-skip").addEventListener("click", () => finishOnboarding(true));
api.token = localStorage.getItem(tokenKey) || "";
if (!api.token) {
  window.location.replace("/login");
} else {
  try {
    const response = await fetch("/ui/config", { cache: "no-store" });
    if (!response.ok) throw new Error("无法读取 API 配置");
    api.prefix = (await response.json()).api_prefix.replace(/\/$/, "");
    currentUser = await api.request("/v1/auth/me");
    $("agent-input-root").textContent = `服务端输入目录为 workspaces/inputs/${currentUser.id}/，只允许使用该目录的子目录。指定后优先使用本地文件。`;
    $("account-status").textContent = currentUser.display_name || currentUser.username;
    openAgentTab(activeTab, false);
    if (!currentUser.onboarding_completed) {
      fillResearchProfile(onboardingForm, currentUser.research_profile);
      $("onboarding-dialog").showModal();
    }
  } catch (error) {
    if (error.status === 401) {
      localStorage.removeItem(tokenKey);
      window.location.replace("/login");
    } else {
      status("agent-digest-status", `无法验证账号：${error.message}`, true);
    }
  }
}
