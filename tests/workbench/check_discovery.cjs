// Optional test with playwright-core. Set CHROME to the Chromium binary
// and WORKBENCH_URL to the local workbench. API responses are synthetic.
const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");

async function check(page) {
  const target = "https://github.com/authors/graph";
  const manual = "https://github.com/manual/repo";
  const errors = [];
  let calls = 0;
  let started = false;
  let release;
  const delayed = new Promise(resolve => { release = resolve; });
  page.setDefaultTimeout(5000);
  page.on("pageerror", error => errors.push(error.message));
  await page.addInitScript(() => localStorage.setItem("module-agent.auth.token.v1", "test"));
  await page.route("**/api/**", async route => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    let json = [];
    if (path.endsWith("/auth/me")) {
      json = { id: "demo", username: "demo", onboarding_completed: true };
    } else if (path.endsWith("/digest/users/demo")) {
      json = [{ user_id: "demo", digest_id: "day", topics_queried: ["matching"],
        items: [{ topic: "matching", arxiv_id: "paper", title: "Levenshtein edit distance" }] }];
    } else if (path.endsWith("/digest/day/select")) {
      json = { selected_for_repro: true };
    } else if (path.endsWith("/literature/search")) {
      json = {
        candidates: [{ title: "Noise" }],
        selected_papers: [{
          title: "Graph", source: "arxiv", source_id: "42",
          abstract: "Compare https://github.com/base/old with " + target,
        }],
      };
    } else if (path.endsWith("/code/discover")) {
      calls++;
      assert.equal(request.postDataJSON().source_id, "42");
      if (calls === 3) await delayed;
      json = { repository_url: calls === 1 ? null : target, candidates: [target], sources: [] };
    } else if (path.endsWith("/reproduce")) {
      started = request.postDataJSON();
      json = { trace_id: "check", status: "COMPLETED", paper_title: "Graph", steps_taken: 2,
        working_memory_snapshot: { verification: { evidence_level: "caller_check_passed" } } };
    }
    await route.fulfill({ json });
  });

  await page.goto(process.env.WORKBENCH_URL || "http://127.0.0.1:18081/");
  await page.click("#nav-search");
  await page.fill("#agent-search-topic", "graph");
  await page.click("#agent-search-form button");
  await page.click("[data-search-reproduce]");
  assert.equal(await page.inputValue("#agent-paper-title"), "Graph");
  assert.equal(await page.inputValue("#agent-repo-url"), "");
  assert.equal(calls, 0);

  await page.click("#agent-discover");
  await page.waitForSelector("#agent-discover:enabled");
  assert.equal(await page.inputValue("#agent-repo-url"), "");
  await page.click("#agent-react-form button[type=submit]");
  assert.match(await page.textContent("#agent-react-status"), /确认从空白/);
  assert(!started);

  await page.click("#agent-discover");
  await page.waitForSelector("#agent-discover:enabled");
  assert.equal(await page.inputValue("#agent-repo-url"), target);

  const finished = page.waitForEvent("requestfinished", req => req.url().endsWith("/code/discover"));
  await page.click("#agent-discover");
  await page.fill("#agent-repo-url", manual);
  release();
  await finished;
  await page.evaluate(() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve))));
  assert.equal(await page.inputValue("#agent-repo-url"), manual);
  assert.equal(await page.textContent("#agent-discovery-status"), "");
  assert.equal(calls, 3);
  await page.locator("details:has(#agent-test-file) summary").click();
  await page.fill("#agent-test-file", "test_path6.py");
  await page.click("#agent-react-form button[type=submit]");
  await page.getByText(/指定检查通过 · 目标未验证/).waitFor();
  assert.equal(started.acceptance_command, "python -m unittest discover -s tests -p test_path6.py");
  assert.equal(started.selected_source_id, undefined);
  await page.click("#nav-digest");
  const selected = page.waitForResponse(response => response.url().endsWith("/digest/day/select"));
  await page.click("[data-agent-select]");
  await selected;
  assert.equal(await page.inputValue("#agent-test-file"), "");
  await page.selectOption("#agent-protocol", "levenshtein-distance-v1");
  await page.fill("#agent-repo-url", manual);
  const submitted = page.waitForResponse(response => response.url().endsWith("/react/reproduce"));
  await page.click("#agent-react-form button[type=submit]");
  await submitted;
  assert.equal(started.selected_source_id, "paper");
  assert.equal(started.experiment_protocol, "levenshtein-distance-v1");
  assert.equal(started.acceptance_command, null);
  assert.deepEqual(errors, []);
  console.log("Passed search, abstention, blank guard, recommendation and stale response checks");
}

(async () => {
  const browser = await chromium.launch({ executablePath: process.env.CHROME });
  try {
    await check(await browser.newPage());
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
