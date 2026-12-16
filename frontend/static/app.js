/* CivicAssist Web Portal Client */

(() => {
  "use strict";

  const DEFAULT_CATEGORIES = [
    "Garbage & Sanitation",
    "Roads & Potholes",
    "Water & Drainage",
    "Streetlights & Electricity",
    "Traffic & Encroachment",
    "Public Spaces & Parks",
    "Public Nuisance & Safety",
    "Other",
  ];
  const DEFAULT_PRIORITIES = ["Low", "Medium", "High", "Critical"];
  const DEFAULT_STATUSES = [
    "Open",
    "In Progress",
    "Pending Validation",
    "Resolved",
    "Rejected",
  ];

  const state = {
    activeView: "report",
    currentUser: null,
    health: null,
    categories: [...DEFAULT_CATEGORIES],
    priorities: [...DEFAULT_PRIORITIES],
    statuses: [...DEFAULT_STATUSES],
    complaints: [],
    validateComplaints: [],
    selectedValidateId: null,
    selectedFile: null,
    activeComplaintId: null,
    chatHistory: [],
    communityBoard: [],
  };

  /* -------------------- Utilities -------------------- */

  function escapeHtml(value) {
    return String(value ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function percent(value) {
    const number = Number(value);
    return Number.isFinite(number) ? `${(number * 100).toFixed(1)}%` : "—";
  }

  function renderImageAssessment(assessment) {
    if (!assessment) return `<p class="wf-step-note">No CNN image assessment is stored for this photo.</p>`;
    const authenticity = assessment.authenticity;
    const severity = assessment.severity;
    const authenticityText = authenticity
      ? `${authenticity.verdict === "plausible_authentic" ? "Authentic-like" : authenticity.verdict === "suspicious" ? "Suspicious" : "Inconclusive"} · ${percent(authenticity.confidence)}`
      : "Not trained for this task";
    const severityText = severity
      ? `${escapeHtml(severity.label === "inconclusive" ? `Inconclusive (predicted ${severity.predicted_class})` : severity.label)} · ${percent(severity.confidence)}`
      : "Not trained for this task";
    return `<div class="vision-inline"><strong>Image CNN review</strong><div><span>Authenticity</span><b>${authenticityText}</b></div><div><span>Severity</span><b>${severityText}</b></div><small>${escapeHtml(assessment.message || "Advisory only; human review required.")}</small></div>`;
  }

  function renderVisionMetrics(status) {
    const badge = document.getElementById("vision-status-badge");
    const summary = document.getElementById("vision-model-status");
    const metricsContainer = document.getElementById("vision-model-metrics");
    if (!badge || !summary || !metricsContainer) return;
    const ready = Boolean(status?.trained);
    badge.textContent = ready ? "CNN trained" : "Not trained";
    badge.className = `source-badge${ready ? " vision-ready" : " vision-untrained"}`;
    const counts = status?.dataset_counts || {};
    const countText = ["train", "validation", "test"].map((split) => {
      const row = counts[split];
      return row ? `${split}: ${row.images} images` : null;
    }).filter(Boolean).join(" · ");
    summary.innerHTML = `<p>${escapeHtml(status?.message || "CNN status unavailable.")}</p>${countText ? `<small>${escapeHtml(countText)} · ${escapeHtml(status.epochs_completed ?? "")} epochs · best epoch ${escapeHtml(status.best_epoch ?? "—")}</small>` : `<small>Training data: <code>data/vision/manifest.csv</code> · Start with the guide in <code>docs/CNN_IMAGE_REVIEW.md</code>.</small>`}`;

    const test = status?.metrics || {};
    const cards = [
      ["Authenticity", test.authenticity],
      ["Issue severity", test.severity],
    ];
    const metricCards = cards.map(([label, metric]) => metric
      ? `<article class="vision-metric"><h3>${label}</h3><div class="vision-accuracy">${percent(metric.accuracy)}</div><small>Held-out test accuracy · balanced ${percent(metric.balanced_accuracy)} · n=${escapeHtml(metric.samples)}</small><div class="vision-class-scores">${Object.entries(metric.classes || {}).map(([name, values]) => `<span>${escapeHtml(name)} P ${percent(values.precision)} / R ${percent(values.recall)} / F1 ${percent(values.f1)} (n=${escapeHtml(values.support)})</span>`).join("")}</div>${renderConfusionMatrix(metric.confusion_matrix)}</article>`
      : `<article class="vision-metric"><h3>${label}</h3><div class="vision-accuracy">—</div><small>${ready ? "No held-out metrics for this task; train it with labeled examples." : "No trained checkpoint. No accuracy is claimed."}</small></article>`
    ).join("");
    const history = status?.history || [];
    const historyPanel = ready && history.length ? `<details class="vision-history"><summary>Training history (${history.length} epochs) · test loss ${Number(status.test_loss).toFixed(4)}</summary><div class="vision-history-scroll"><table><thead><tr><th>Epoch</th><th>Train loss</th><th>Validation loss</th><th>Learning rate</th></tr></thead><tbody>${history.map((epoch) => `<tr><td>${escapeHtml(epoch.epoch)}</td><td>${Number(epoch.train_loss).toFixed(4)}</td><td>${Number(epoch.validation_loss).toFixed(4)}</td><td>${Number(epoch.learning_rate).toExponential(2)}</td></tr>`).join("")}</tbody></table></div></details>` : "";
    metricsContainer.innerHTML = metricCards + historyPanel;
  }

  function renderConfusionMatrix(matrix) {
    if (!matrix?.labels?.length || !matrix?.counts?.length) return "";
    const headings = matrix.labels.map((label) => `<th>${escapeHtml(label)}</th>`).join("");
    const rows = matrix.counts.map((row, index) => `<tr><th>${escapeHtml(matrix.labels[index])}</th>${row.map((value) => `<td>${escapeHtml(value)}</td>`).join("")}</tr>`).join("");
    return `<details class="vision-confusion"><summary>Test confusion matrix (rows: actual, columns: predicted)</summary><div class="vision-history-scroll"><table><thead><tr><th>Actual / Predicted</th>${headings}</tr></thead><tbody>${rows}</tbody></table></div></details>`;
  }

  function formatSimpleMarkdown(text) {
    const escaped = escapeHtml(text || "");
    return escaped
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\n/g, "<br>");
  }

  function formatTimestamp(iso) {
    if (!iso) return "—";
    return iso.slice(0, 19).replace("T", " ");
  }

  function formatBytes(bytes) {
    if (!bytes) return "0 KB";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function priorityBadge(priority) {
    const slug = String(priority || "Medium").toLowerCase();
    return `<span class="badge badge-priority-${escapeHtml(slug)}">${escapeHtml(priority)}</span>`;
  }

  function statusBadge(status) {
    const slug = String(status || "Open").toLowerCase().replace(/\s+/g, "-");
    return `<span class="badge badge-status-${escapeHtml(slug)}">${escapeHtml(status)}</span>`;
  }

  function issueDomainLabel(domain) {
    return ({
      roads_traffic_pedestrian: "Roads, traffic & pedestrian facilities",
      water_drainage: "Water supply & urban drainage",
      solid_waste_sanitation: "Solid waste & sanitation",
      air_environment: "Air pollution & environmental control",
      public_health_animals: "Public health & stray animal management",
      planning_building: "Urban planning & building governance",
    })[domain] || "General assistance";
  }

  function validationBadge(valStatus) {
    const map = {
      Pending: "badge-val-pending",
      "Verified Solved": "badge-val-solved",
      "Not Solved": "badge-val-reopened",
      "Not Requested": "badge-val-none",
    };
    const cls = map[valStatus] || "badge-val-none";
    return `<span class="badge ${cls}">${escapeHtml(valStatus || "Not Requested")}</span>`;
  }

  function workflowStepTitle(step) {
    return /langchain|pdf decision/i.test(step.title || "")
      ? "Issue-specific procedure"
      : step.title;
  }

  function renderMiniWorkflowDots(steps = []) {
    if (!steps.length) return "";
    return `<div class="mini-workflow" title="5-stage issue solving workflow">
      ${steps
        .map(
          (s) =>
          `<span class="wf-dot is-${escapeHtml(s.state)}" title="${escapeHtml(workflowStepTitle(s))}: ${escapeHtml(s.state)}"></span>`
        )
        .join("")}
    </div>`;
  }

  function renderWorkflowTimeline(steps = []) {
    if (!steps.length) {
      return `<p style="font-size:0.84rem;color:var(--text-muted);">No workflow steps recorded.</p>`;
    }
    const symbolMap = {
      completed: "✓",
      in_progress: "•",
      reopened: "!",
      rejected: "×",
      pending: "○",
    };
    return `<div class="workflow-timeline">
      ${steps
        .map(
          (s, idx) => `
          <div class="wf-step-card is-${escapeHtml(s.state)}">
            <div class="wf-step-icon">${symbolMap[s.state] || idx + 1}</div>
            <div style="flex:1;min-width:0;">
              <div class="wf-step-head">
                <span class="wf-step-title">${idx + 1}. ${escapeHtml(workflowStepTitle(s))}</span>
                <span class="wf-step-time">${escapeHtml(formatTimestamp(s.timestamp))}</span>
              </div>
              <div class="wf-step-note">${escapeHtml(s.note || "Pending")}</div>
              ${
                s.actor
                  ? `<div class="wf-step-actor">Owner: ${escapeHtml(s.actor)}</div>`
                  : ""
              }
            </div>
          </div>`
        )
        .join("")}
    </div>`;
  }

  function renderResolutionGuidance(decision) {
    if (!decision) return "";
    const blueprintSteps = (decision.workflow_blueprint || [])
      .filter((step) => !["triage", "user_validation"].includes(step.key))
      .map((step) => `${step.title}: ${step.guidance}`);
    const steps = (decision.action_steps || []).filter(Boolean);
    const instructions = steps.length ? steps : blueprintSteps;
    const citations = decision.citations || [];
    return `<div class="drawer-section resolution-guidance">
      <h3>Resolution Steps from Municipal Guidelines</h3>
      ${instructions.length
        ? `<ol>${instructions.map((step) => `<li>${escapeHtml(step)}</li>`).join("")}</ol>`
        : `<p class="wf-step-note">No step-by-step guidance was found. Review the source PDFs before assigning work.</p>`}
      ${citations.length
        ? `<details class="resolution-sources"><summary>PDF sources (${citations.length})</summary><div class="citation-list">${citations.map((citation) => `<div class="citation-item"><div class="citation-head">${escapeHtml(citation.source)}${citation.page ? ` · p. ${citation.page}` : ""}</div><div>${escapeHtml(citation.excerpt)}</div></div>`).join("")}</div></details>`
        : `<p class="wf-step-note">No relevant PDF passage was retrieved.</p>`}
    </div>`;
  }

  function renderWorkflowActions(c) {
    const stage = c.current_workflow_stage || "inspect";
    if (c.status === "Pending Validation" || c.status === "Resolved" || c.status === "Rejected") {
      return `<div class="drawer-section"><h3>Next Workflow Action</h3><p class="wf-step-note">${c.status === "Pending Validation" ? "The citizen has been asked to confirm the fix. If they report that it is unresolved, the work returns to the field team." : c.status === "Resolved" ? "The citizen confirmed the resolution. This complaint is closed." : "This complaint was rejected."}</p></div>`;
    }

    if (stage === "inspect") {
      const step = c.workflow_steps.find((item) => item.key === "inspect");
      return `<form class="drawer-section workflow-action-form" data-workflow-action="complete_inspection">
        <h3>1. ${escapeHtml(step?.title || "Inspect the reported issue")}</h3>
        <p class="wf-step-note">${escapeHtml(step?.note || "Inspect the site and record findings before assigning a crew.")}</p>
        <label class="field"><span>Inspection findings</span><textarea name="notes" rows="3" placeholder="Record site condition, measurements, safety risks, or evidence captured..."></textarea></label>
        <button class="btn btn-primary btn-sm" type="submit">Complete Inspection</button>
      </form>`;
    }

    if (stage === "assign_workers") {
      const step = c.workflow_steps.find((item) => item.key === "assign_workers");
      return `<form class="drawer-section workflow-action-form" data-workflow-action="assign_workers">
        <h3>2. ${escapeHtml(step?.title || "Assign workers and equipment")}</h3>
        <p class="wf-step-note">${escapeHtml(step?.note || "Assign the crew and equipment suited to this issue type.")}</p>
        <label class="field"><span>Assigned workers / team</span><input name="assigned_workers" required maxlength="200" value="${escapeHtml(c.assigned_workers || "")}" placeholder="Team name or worker names" /></label>
        <label class="field"><span>Dispatch notes</span><textarea name="notes" rows="2" placeholder="Equipment, route, or timing details..."></textarea></label>
        <button class="btn btn-primary btn-sm" type="submit">Assign Team &amp; Start Work</button>
      </form>`;
    }

    const step = c.workflow_steps.find((item) => item.key === "execute_fix");
    return `<form class="drawer-section workflow-action-form" data-workflow-action="submit_resolution">
      <h3>3. ${escapeHtml(step?.title || "Complete the field work")}</h3>
      <p class="wf-step-note">${escapeHtml(step?.note || "Complete the category-specific repair and record the action taken.")}</p>
      <div class="field"><span>Assigned team</span><strong>${escapeHtml(c.assigned_workers || step?.actor || c.department)}</strong></div>
      <label class="field"><span>Work completed &amp; evidence</span><textarea name="notes" required rows="3" placeholder="Describe the repair, materials used, safety checks, and evidence recorded..."></textarea></label>
      <button class="btn btn-primary btn-sm" type="submit">Submit Work for Citizen Validation</button>
    </form>`;
  }

  function showToast(message, isError = false) {
    const container = document.getElementById("toast-container");
    const toast = document.createElement("div");
    toast.className = `toast${isError ? " is-error" : ""}`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
      toast.remove();
    }, 3800);
  }

  function setButtonLoading(btn, loading) {
    if (!btn) return;
    btn.disabled = loading;
    btn.classList.toggle("is-loading", loading);
  }

  async function apiRequest(path, options = {}) {
    const method = String(options.method || "GET").toUpperCase();
    const headers = new Headers(options.headers || {});
    if (!["GET", "HEAD", "OPTIONS"].includes(method)) {
      const csrf = document.cookie.split(";").map((item) => item.trim())
        .find((item) => item.startsWith("civicassist_csrf="))?.split("=").slice(1).join("=");
      if (csrf) headers.set("X-CSRF-Token", decodeURIComponent(csrf));
    }
    const response = await fetch(path, { ...options, method, headers, credentials: "same-origin" });
    if (!response.ok) {
      let detail = `Request failed (${response.status})`;
      try {
        const body = await response.json();
        if (body && body.detail) {
          detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
        }
      } catch (_) {
        // ignore JSON parse error
      }
      if (response.status === 401 && state.currentUser) {
        showAuthScreen("Your session expired. Sign in again to continue.");
      }
      throw new Error(detail);
    }
    return response.json();
  }

  function showAuthError(message) {
    const error = document.getElementById("auth-error");
    if (!error) return;
    error.textContent = message || "";
    error.classList.toggle("hidden", !message);
  }

  function showAuthScreen(message = "") {
    state.currentUser = null;
    document.querySelector(".app-shell")?.classList.add("hidden");
    document.getElementById("auth-screen")?.classList.remove("hidden");
    showAuthError(message);
  }

  function setAuthMode(mode) {
    const register = mode === "register";
    document.getElementById("login-form")?.classList.toggle("hidden", register);
    document.getElementById("register-form")?.classList.toggle("hidden", !register);
    document.querySelectorAll("[data-auth-mode]").forEach((button) => {
      const active = button.dataset.authMode === mode;
      button.classList.toggle("is-active", active);
      button.setAttribute("aria-selected", String(active));
    });
    showAuthError("");
  }

  async function handleAuthSubmit(form, endpoint) {
    const button = form.querySelector('button[type="submit"]');
    setButtonLoading(button, true);
    showAuthError("");
    try {
      const payload = Object.fromEntries(new FormData(form).entries());
      const account = await apiRequest(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      form.reset();
      initializePortal(account);
    } catch (err) {
      showAuthError(err.message);
    } finally {
      setButtonLoading(button, false);
    }
  }

  function initAuthScreen() {
    document.querySelectorAll("[data-auth-mode]").forEach((button) => {
      button.addEventListener("click", () => setAuthMode(button.dataset.authMode));
    });
    document.getElementById("login-form").addEventListener("submit", (event) => {
      event.preventDefault();
      handleAuthSubmit(event.currentTarget, "/auth/login");
    });
    document.getElementById("register-form").addEventListener("submit", (event) => {
      event.preventDefault();
      handleAuthSubmit(event.currentTarget, "/auth/register");
    });
    document.getElementById("btn-logout").addEventListener("click", async () => {
      try {
        await apiRequest("/auth/logout", { method: "POST" });
      } catch (_) {
        // Return to the sign-in screen even if the server session has already expired.
      }
      showAuthScreen();
      setAuthMode("login");
    });
  }

  function initializePortal(account) {
    state.currentUser = account;
    document.getElementById("auth-screen").classList.add("hidden");
    document.querySelector(".app-shell").classList.remove("hidden");
    document.getElementById("current-account-name").textContent = `${account.full_name} · ${account.role === "admin" ? "Admin" : "Citizen"}`;
    document.querySelectorAll('[data-role="admin"]').forEach((element) => {
      element.classList.toggle("hidden", account.role !== "admin");
    });
    const hashView = window.location.hash.replace("#", "");
    const initialView = account.role === "admin" && hashView !== "user" ? "dashboard" : "user";
    switchView(initialView);
    refreshHealthAndSummary();
  }

  async function bootstrapAuth() {
    try {
      const response = await fetch("/auth/me", { credentials: "same-origin" });
      if (!response.ok) {
        showAuthScreen();
        return;
      }
      initializePortal(await response.json());
    } catch (_) {
      showAuthScreen("CivicAssist could not reach the server. Start the backend, then refresh this page.");
    }
  }

  /* -------------------- Navigation & Views -------------------- */

  function switchView(viewName, focusComplaintId = null) {
    if (!state.currentUser) return;
    if (viewName === "dashboard" && state.currentUser.role !== "admin") return;
    if (!["user", "dashboard"].includes(viewName)) return;
    state.activeView = viewName;
    document.querySelectorAll(".nav-tab").forEach((tab) => {
      tab.classList.toggle("is-active", tab.dataset.view === viewName);
    });
    document.querySelectorAll(".view-section").forEach((section) => {
      section.classList.toggle("is-active", section.id === `view-${viewName}`);
    });
    if (viewName === "dashboard") {
      loadDashboard();
      loadCommunityBoard();
    } else if (viewName === "user") {
      loadCommunityBoard();
    }
    if (window.location.hash !== `#${viewName}`) {
      history.replaceState(null, "", `#${viewName}`);
    }
  }

  async function loadCommunityBoard() {
    const list = document.getElementById("community-issue-list");
    if (!list) return;
    try {
      const [issues, leaders] = await Promise.all([
        apiRequest("/community/board"), apiRequest("/community/leaderboard"),
      ]);
      state.communityBoard = issues;
      list.innerHTML = issues.length ? issues.map((issue) => `
        <article class="card community-issue-card"><div class="community-card-top"><span class="badge badge-priority-${escapeHtml(issue.priority.toLowerCase())}">${escapeHtml(issue.priority)}</span><span class="id-badge">${escapeHtml(issue.id)}</span></div>
          <h3>${escapeHtml(issue.title || issue.category)}</h3><p>${escapeHtml(issue.description)}</p><div class="community-location">${escapeHtml(issue.category)} · ${escapeHtml(issue.location)}</div>
          <div class="community-instructions"><strong>Municipal instructions</strong><p>${escapeHtml(issue.community_instructions)}</p></div>
          ${issue.review_status === "Pending" ? `<div class="community-pending">Proof submitted by ${escapeHtml(issue.contributor)} · Awaiting verification</div>` : ""}
          ${issue.review_status === "Verified" ? `<div class="community-pending">Verified fix by ${escapeHtml(issue.contributor)} · +10 credits</div>` : ""}
          ${!issue.review_status ? `<form class="community-proof-form" data-community-id="${escapeHtml(issue.id)}"><input type="file" name="image" accept="image/*" required/><textarea name="notes" maxlength="500" placeholder="What did you do? (optional)"></textarea><button class="btn btn-primary" type="submit">Upload Fix Photo</button></form>` : ""}
          ${issue.photo_url ? `<img class="community-proof-preview" src="${escapeHtml(issue.photo_url)}" alt="Submitted community fix proof"/>` : ""}
        </article>`).join("") : `<div class="card community-empty">No community-solvable issues are open right now. Check back soon.</div>`;
      document.getElementById("community-leaderboard").innerHTML = leaders.length ? leaders.map((person, i) => `<div class="leader-row"><span>${i + 1}. ${escapeHtml(person.contributor)}</span><strong>${person.credits} pts</strong></div>`).join("") : `<p class="wf-step-note">No verified contributions yet.</p>`;
      list.querySelectorAll(".community-proof-form").forEach((form) => form.addEventListener("submit", async (event) => {
        event.preventDefault(); const data = new FormData(form);
        try { const result = await apiRequest(`/community/${encodeURIComponent(form.dataset.communityId)}/proof`, { method: "POST", body: data }); showToast(result.message); await loadCommunityBoard(); }
        catch (err) { showToast(`Proof upload failed: ${err.message}`, true); }
      }));
    } catch (err) { list.innerHTML = `<p class="table-empty">Community board unavailable: ${escapeHtml(err.message)}</p>`; }
  }

  /* -------------------- System Health & Hero Stats -------------------- */

  async function refreshHealthAndSummary() {
    if (!state.currentUser) return;
    const dot = document.getElementById("health-dot");
    const label = document.getElementById("health-label");

    if (state.currentUser.role !== "admin") {
      try {
        const summary = await apiRequest("/portal/summary");
        document.getElementById("hero-stat-total").textContent = summary.total ?? 0;
        document.getElementById("hero-stat-resolved").textContent = summary.resolved ?? 0;
        document.getElementById("hero-stat-pending").textContent = summary.pending_validation ?? 0;
      } catch (err) {
        showToast(`Could not refresh portal summary: ${err.message}`, true);
      }
      return;
    }

    try {
      const [health, stats] = await Promise.all([
        apiRequest("/health"),
        apiRequest("/stats"),
      ]);
      state.health = health;

      if (Array.isArray(health.categories) && health.categories.length) {
        state.categories = health.categories;
      }
      if (Array.isArray(health.priorities) && health.priorities.length) {
        state.priorities = health.priorities;
      }
      if (Array.isArray(health.statuses) && health.statuses.length) {
        state.statuses = health.statuses;
      }
      populateFilterSelects();

      if (health.ollama_connected) {
        dot.className = "status-dot is-online";
        label.textContent = `Online · ${health.ollama_models[0]}`;
      } else {
        dot.className = "status-dot is-warn";
        label.textContent = "Online · Automated triage";
      }

      document.getElementById("nav-total-badge").textContent = stats.total ?? 0;
      document.getElementById("hero-stat-total").textContent = stats.total ?? 0;
      document.getElementById("hero-stat-resolved").textContent =
        stats.by_status?.Resolved ?? 0;
      renderHealthModalBody(health);
    } catch (err) {
      dot.className = "status-dot is-error";
      label.textContent = "API Offline";
      renderHealthModalError(err.message);
    }
  }

  function renderHealthModalBody(health) {
    const body = document.getElementById("health-modal-body");
    const models = health.ollama_connected
      ? health.ollama_models.join(", ")
      : "Rule-based fallback";

    body.innerHTML = `
      <div class="diag-row">
        <span>FastAPI Backend</span>
        <span class="badge badge-status-resolved">Connected</span>
      </div>
      <div class="diag-row">
        <span>Ollama Local LLM</span>
        <span>${escapeHtml(models)}</span>
      </div>
      <div class="diag-row">
        <span>Total Complaints (SQLite)</span>
        <strong>${escapeHtml(health.complaints_count)}</strong>
      </div>
      <div class="diag-row">
        <span>Complaint FAISS Vectors</span>
        <strong>${escapeHtml(health.faiss_vectors)}</strong>
      </div>
      <div class="diag-row">
        <span>Markdown SOP Chunks</span>
        <strong>${escapeHtml(health.rag_chunks)}</strong>
      </div>
    `;
  }

  function renderHealthModalError(message) {
    const body = document.getElementById("health-modal-body");
    body.innerHTML = `
      <div class="diag-row">
        <span>FastAPI Backend</span>
        <span class="badge badge-priority-critical">Unreachable</span>
      </div>
      <p style="font-size:0.85rem;color:var(--text-muted);">${escapeHtml(message)}</p>
    `;
  }

  /* -------------------- Citizen Report Form -------------------- */

  function setSelectedImage(file) {
    const emptyEl = document.getElementById("dropzone-empty");
    const previewEl = document.getElementById("dropzone-preview");
    const imgEl = document.getElementById("preview-img");
    const removeBtn = document.getElementById("btn-remove-image");

    if (!file) {
      state.selectedFile = null;
      document.getElementById("image-input").value = "";
      emptyEl.classList.remove("hidden");
      previewEl.classList.add("hidden");
      removeBtn.classList.add("hidden");
      imgEl.removeAttribute("src");
      return;
    }

    state.selectedFile = file;
    document.getElementById("preview-filename").textContent = file.name;
    document.getElementById("preview-filesize").textContent = formatBytes(file.size);

    const reader = new FileReader();
    reader.onload = (e) => {
      imgEl.src = e.target.result;
      emptyEl.classList.add("hidden");
      previewEl.classList.remove("hidden");
      removeBtn.classList.remove("hidden");
    };
    reader.readAsDataURL(file);
  }

  function renderSubmissionResult(result) {
    const container = document.getElementById("submission-result");
    if (!result.in_scope || !result.complaint) {
      container.innerHTML = `<div class="drawer-section"><span class="eyebrow-pill"><span class="eyebrow-dot"></span>CivicAssist AI Help</span><h2 style="margin:.8rem 0;color:var(--green-900);">Here’s some general guidance</h2><p style="font-size:.95rem;line-height:1.7;">${escapeHtml(result.assistant_reply || "I can help with general questions, but this does not appear to fit the six municipal service areas handled by this portal.")}</p><p class="wf-step-note" style="margin-top:.8rem;">This message did not create a municipal complaint.</p></div>`;
      container.classList.remove("hidden");
      container.scrollIntoView({ behavior: "smooth", block: "nearest" });
      return;
    }
    const c = result.complaint;
    const similar = result.similar_complaints || [];

    const similarHtml = similar.length
      ? `<div class="similar-list">
          ${similar
            .map(
              (item) => `
              <div class="similar-item">
                <div class="similar-item-top">
                  <span class="id-badge">${escapeHtml(item.complaint_id)}</span>
                  <span class="score-pill">${Math.round(item.similarity_score * 100)}% match</span>
                </div>
                <div style="font-weight:600;font-size:0.86rem;">${escapeHtml(item.title)}</div>
                <div style="font-size:0.79rem;color:var(--text-muted);margin-top:0.15rem;">
                  ${escapeHtml(item.category)} · ${escapeHtml(item.status)} · ${escapeHtml(item.location)}
                </div>
              </div>`
            )
            .join("")}
        </div>`
      : `<p style="font-size:0.85rem;color:var(--text-muted);">No similar past complaints detected in FAISS index yet.</p>`;

    container.innerHTML = `
      <div class="result-banner">
        <div class="result-title-group">
          <div class="result-check" aria-hidden="true">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4">
              <path d="M5 13l4 4L19 7" stroke-linecap="round" stroke-linejoin="round" />
            </svg>
          </div>
          <div>
            <h2>${result.duplicate_detected ? "Report Grouped with Existing Issue" : "Complaint Registered"}</h2>
            <p style="font-size:0.86rem;color:var(--text-muted);">
              Tracking ID: <span class="id-badge">${escapeHtml(c.id)}</span>
              <button type="button" class="inline-link-btn" id="btn-copy-tracking" data-copy-id="${escapeHtml(c.id)}">Copy ID</button>
            </p>
          </div>
        </div>
        <div style="display:flex;gap:0.5rem;flex-wrap:wrap;">
          <button type="button" class="btn btn-primary btn-sm" id="btn-track-submitted">
            Return to My Portal
          </button>
          ${state.currentUser?.role === "admin" ? `<button type="button" class="btn btn-outline btn-sm" id="btn-view-in-dashboard">
            Open in Admin Dashboard
          </button>` : ""}
        </div>
      </div>

      ${result.duplicate_detected ? `<div class="duplicate-issue-notice">This issue was already reported at the same place. Your report is grouped under <strong>${escapeHtml(result.grouped_with_complaint_id || c.id)}</strong> and it has been reported by <strong>${escapeHtml(result.reported_by_count || c.reported_by_count || 1)} citizens</strong>.</div>` : ""}

      <div class="result-metrics">
        <div class="result-metric-box">
          <div class="label">Municipal Service Area</div>
          <div class="value">${escapeHtml(issueDomainLabel(c.issue_domain))}</div>
        </div>
        <div class="result-metric-box">
          <div class="label">Priority</div>
          <div class="value">${priorityBadge(c.priority)}</div>
        </div>
        <div class="result-metric-box">
          <div class="label">SLA &amp; Escalation</div>
          <div class="value" style="font-size:0.83rem;">${escapeHtml(c.sla_window)}</div>
        </div>
        <div class="result-metric-box">
          <div class="label">Assigned Wing</div>
          <div class="value" style="font-size:0.83rem;">${escapeHtml(c.department)}</div>
        </div>
      </div>

      ${c.image_assessment ? `<div style="margin-top:.9rem;">${renderImageAssessment(c.image_assessment)}</div>` : ""}

      <div class="result-split" style="margin-top:1.1rem;">
        <div class="sub-panel">
          <h3>Live 5-Stage Solving Workflow</h3>
          ${renderWorkflowTimeline(c.workflow_steps)}
        </div>
        <div class="sub-panel">
          <h3>Similar Past Reports (FAISS)</h3>
          ${similarHtml}
        </div>
      </div>
    `;

    container.classList.remove("hidden");
    container.scrollIntoView({ behavior: "smooth", block: "nearest" });

    document.getElementById("btn-copy-tracking")?.addEventListener("click", (e) => {
      const id = e.currentTarget.dataset.copyId;
      navigator.clipboard?.writeText(id);
      showToast(`Copied tracking ID ${id}`);
    });

    document.getElementById("btn-track-submitted")?.addEventListener("click", () => {
      switchView("user");
    });

    document.getElementById("btn-view-in-dashboard")?.addEventListener("click", () => {
      switchView("dashboard");
    });
  }

  function initReportForm() {
    const form = document.getElementById("complaint-form");
    const desc = document.getElementById("description");
    const charCount = document.getElementById("desc-char-count");
    const dropzone = document.getElementById("image-dropzone");
    const fileInput = document.getElementById("image-input");

    desc.addEventListener("input", () => {
      charCount.textContent = `${desc.value.length} / 3000`;
    });

    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) {
        setSelectedImage(fileInput.files[0]);
      }
    });

    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      dropzone.classList.add("is-dragover");
    });

    dropzone.addEventListener("dragleave", () => {
      dropzone.classList.remove("is-dragover");
    });

    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("is-dragover");
      const file = e.dataTransfer?.files?.[0];
      if (file) {
        setSelectedImage(file);
      }
    });

    document.getElementById("btn-remove-image").addEventListener("click", () => {
      setSelectedImage(null);
    });

    document.getElementById("btn-reset-form").addEventListener("click", () => {
      form.reset();
      charCount.textContent = "0 / 3000";
      setSelectedImage(null);
      document.getElementById("submission-result").classList.add("hidden");
    });

    document.getElementById("btn-geolocate").addEventListener("click", () => {
      if (!navigator.geolocation) {
        showToast("Geolocation is not supported by your browser.", true);
        return;
      }
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          document.getElementById("latitude").value = pos.coords.latitude.toFixed(6);
          document.getElementById("longitude").value = pos.coords.longitude.toFixed(6);
          showToast("GPS coordinates attached.");
        },
        (err) => {
          showToast(`Unable to get location: ${err.message}`, true);
        },
        { enableHighAccuracy: true, timeout: 8000 }
      );
    });

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const descriptionVal = desc.value.trim();
      const locationVal = document.getElementById("location").value.trim();

      if (descriptionVal.length < 5 || locationVal.length < 2) {
        showToast("Please enter both a location (min 2 chars) and description (min 5 chars).", true);
        return;
      }

      const fd = new FormData();
      fd.append("title", document.getElementById("title").value.trim());
      fd.append("location", locationVal);
      fd.append("description", descriptionVal);

      const lat = document.getElementById("latitude").value.trim();
      const lon = document.getElementById("longitude").value.trim();
      if (lat) fd.append("latitude", lat);
      if (lon) fd.append("longitude", lon);
      if (state.selectedFile) {
        fd.append("image", state.selectedFile);
      }

      const submitBtn = document.getElementById("btn-submit-complaint");
      setButtonLoading(submitBtn, true);

      try {
        const result = await apiRequest("/complaints", {
          method: "POST",
          body: fd,
        });
        renderSubmissionResult(result);
        showToast(`Complaint ${result.complaint.id} submitted.`);
        refreshHealthAndSummary();
      } catch (err) {
        showToast(`Submission failed: ${err.message}`, true);
      } finally {
        setButtonLoading(submitBtn, false);
      }
    });
  }

  /* -------------------- Citizen Track & Validate View -------------------- */

  async function loadValidateView() {
    const query = document.getElementById("validate-search-input").value.trim();
    const statusFilter = document.getElementById("validate-status-filter").value;
    const params = new URLSearchParams();
    if (query) params.set("query", query);
    if (statusFilter) params.set("status", statusFilter);

    try {
      const list = await apiRequest(
        `/complaints${params.toString() ? `?${params.toString()}` : ""}`
      );
      state.validateComplaints = list;
      renderValidateList(list);

      if (state.selectedValidateId) {
        const found = list.find((c) => c.id === state.selectedValidateId);
        if (found) {
          renderValidateDetail(found);
          return;
        }
      }
      if (list.length) {
        state.selectedValidateId = list[0].id;
        renderValidateList(list);
        renderValidateDetail(list[0]);
      } else {
        document.getElementById("validate-detail-panel").innerHTML = `
          <div class="validate-empty">
            No complaints match the current lookup. Try switching the filter to "All Tracked Issues" or searching by Tracking ID.
          </div>
        `;
      }
    } catch (err) {
      showToast(`Failed to load tracked issues: ${err.message}`, true);
    }
  }

  function renderValidateList(list) {
    const container = document.getElementById("validate-complaint-list");
    document.getElementById("validate-list-count").textContent = `${list.length} complaint${
      list.length === 1 ? "" : "s"
    }`;

    if (!list.length) {
      container.innerHTML = `<div class="validate-empty">No issues found.</div>`;
      return;
    }

    container.innerHTML = list
      .map(
        (c) => `
        <button type="button" class="validate-list-item${
          c.id === state.selectedValidateId ? " is-selected" : ""
        }" data-validate-id="${escapeHtml(c.id)}">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;margin-bottom:0.3rem;">
            <span class="id-badge">${escapeHtml(c.id)}</span>
            ${statusBadge(c.status)}
          </div>
          <div style="font-weight:700;font-size:0.88rem;color:var(--text-primary);">
            ${escapeHtml(c.title || "Civic Complaint")}
          </div>
          <div style="font-size:0.78rem;color:var(--text-muted);margin-top:0.15rem;">
            ${escapeHtml(c.location)} · ${escapeHtml(c.category)}
          </div>
          <div style="display:flex;justify-content:space-between;align-items:center;margin-top:0.45rem;">
            ${renderMiniWorkflowDots(c.workflow_steps)}
            ${validationBadge(c.user_validation_status)}
          </div>
        </button>
      `
      )
      .join("");

    container.querySelectorAll("[data-validate-id]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.dataset.validateId;
        state.selectedValidateId = id;
        const selected = state.validateComplaints.find((item) => item.id === id);
        renderValidateList(state.validateComplaints);
        if (selected) renderValidateDetail(selected);
      });
    });
  }

  function renderValidateDetail(c) {
    const panel = document.getElementById("validate-detail-panel");
    const canValidate = c.status !== "Resolved" && c.status !== "Rejected";

    const validationSection = canValidate
      ? `
        <div class="validation-box">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.45rem;">
            <strong style="color:var(--green-900);font-size:0.95rem;">
              Citizen Resolution Validation
            </strong>
            ${validationBadge(c.user_validation_status)}
          </div>
          <p style="font-size:0.84rem;color:var(--text-secondary);margin-bottom:0.75rem;">
            ${
              c.status === "Pending Validation"
                ? "The municipal team has marked this issue as completed. Please verify whether the problem is actually solved on site."
                : "You can confirm resolution once solved, or flag that the issue is still unresolved to escalate it."
            }
          </p>
          <div class="field" style="margin-bottom:0.6rem;">
            <label for="val-citizen-name">Your Name (optional)</label>
            <input id="val-citizen-name" type="text" value="${escapeHtml(c.reporter_name)}" maxlength="100" />
          </div>
          <div class="field" style="margin-bottom:0.4rem;">
            <label for="val-feedback">Validation Remarks / Inspection Feedback</label>
            <textarea id="val-feedback" rows="2" placeholder="Describe whether the issue was cleanly fixed or what remains unresolved...">${escapeHtml(
              c.user_validation_feedback || ""
            )}</textarea>
          </div>
          <div class="validation-actions">
            <button type="button" class="btn btn-primary" id="btn-validate-solved">
              Yes, Issue is Solved
            </button>
            <button type="button" class="btn btn-danger-outline" id="btn-validate-not-solved">
              No, Not Solved (Reopen &amp; Escalate)
            </button>
          </div>
        </div>
      `
      : `
        <div class="validation-box" style="border-color:var(--border-medium);background:var(--bg-page);">
          <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
            <strong style="color:var(--green-900);font-size:0.92rem;">Citizen Validation Record</strong>
            ${validationBadge(c.user_validation_status)}
          </div>
          <p style="font-size:0.84rem;color:var(--text-secondary);">
            ${escapeHtml(c.user_validation_feedback || "No additional remarks provided.")}
          </p>
          ${
            c.user_validated_at
              ? `<p style="font-size:0.75rem;color:var(--text-muted);margin-top:0.3rem;">Validated at ${escapeHtml(
                  formatTimestamp(c.user_validated_at)
                )}</p>`
              : ""
          }
        </div>
      `;

    panel.innerHTML = `
      <div class="card-header">
        <div>
          <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;margin-bottom:0.3rem;">
            <span class="id-badge">${escapeHtml(c.id)}</span>
            ${statusBadge(c.status)}
            ${priorityBadge(c.priority)}
          </div>
          <h2>${escapeHtml(c.title || "Civic Complaint")}</h2>
          <p>${escapeHtml(c.location)} · ${escapeHtml(c.department)}</p>
        </div>
      </div>

      <div style="margin-bottom:1rem;">
        <p style="font-size:0.86rem;color:var(--text-secondary);">${escapeHtml(c.description)}</p>
        ${
          c.admin_notes
            ? `<div class="ai-summary-panel" style="margin-top:0.75rem;margin-bottom:0;">
                <strong style="font-size:0.82rem;color:var(--green-900);">Municipal Field Officer Notes:</strong>
                <p style="font-size:0.84rem;margin-top:0.2rem;">${escapeHtml(c.admin_notes)}</p>
              </div>`
            : ""
        }
      </div>

      <div style="margin-bottom:1.1rem;">
        <h3 style="font-size:0.92rem;color:var(--green-900);margin-bottom:0.6rem;">Issue-Solving Workflow Progress</h3>
        ${renderWorkflowTimeline(c.workflow_steps)}
      </div>

      ${validationSection}
    `;

    const submitValidation = async (solved) => {
      const feedback = document.getElementById("val-feedback")?.value || "";
      const citizenName = document.getElementById("val-citizen-name")?.value || "";
      try {
        const updated = await apiRequest(`/complaints/${encodeURIComponent(c.id)}/validate`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            solved,
            feedback,
            citizen_name: citizenName,
          }),
        });
        showToast(
          solved
            ? `Thank you! ${c.id} verified solved and closed.`
            : `${c.id} reopened and escalated to ${updated.escalation_level}.`
        );
        await refreshHealthAndSummary();
        state.selectedValidateId = updated.id;
        await loadValidateView();
      } catch (err) {
        showToast(`Validation failed: ${err.message}`, true);
      }
    };

    document.getElementById("btn-validate-solved")?.addEventListener("click", () => {
      submitValidation(true);
    });
    document.getElementById("btn-validate-not-solved")?.addEventListener("click", () => {
      submitValidation(false);
    });
  }

  function initValidateView() {
    document.getElementById("validate-lookup-form").addEventListener("submit", (e) => {
      e.preventDefault();
      loadValidateView();
    });
    document.getElementById("validate-status-filter").addEventListener("change", loadValidateView);
    document.getElementById("btn-refresh-validate").addEventListener("click", loadValidateView);
  }

  /* -------------------- Admin Dashboard -------------------- */

  function populateFilterSelects() {
    const catSelect = document.getElementById("filter-category");
    const priSelect = document.getElementById("filter-priority");
    const statusSelect = document.getElementById("filter-status");

    const syncOptions = (selectEl, items, defaultLabel) => {
      const current = selectEl.value;
      selectEl.innerHTML = `<option value="">${escapeHtml(defaultLabel)}</option>`;
      items.forEach((item) => {
        const opt = document.createElement("option");
        opt.value = item;
        opt.textContent = item;
        selectEl.appendChild(opt);
      });
      if (items.includes(current)) {
        selectEl.value = current;
      }
    };

    syncOptions(catSelect, state.categories, "All Categories");
    syncOptions(priSelect, state.priorities, "All Priorities");
    syncOptions(statusSelect, state.statuses, "All Statuses");
  }

  function renderDashboardWorkflowPipeline(stats, allComplaints) {
    const container = document.getElementById("dashboard-workflow-pipeline");
    const total = stats.total || 0;
    const inProgress = stats.by_status?.["In Progress"] || 0;
    const open = stats.by_status?.Open || 0;
    const pendingVal = stats.by_status?.["Pending Validation"] || 0;
    const resolved = stats.by_status?.Resolved || 0;
    const reopenedCount = allComplaints.filter(
      (c) => c.user_validation_status === "Not Solved"
    ).length;

    const stages = [
      {
        num: 1,
        title: "Review & Triage",
        count: total,
        desc: "Issue type, priority, and target service window",
      },
      {
        num: 2,
        title: "Site Inspection & Crew Assignment",
        count: open,
        desc: "Inspect each site, then dispatch the right team",
      },
      {
        num: 3,
        title: "Field Resolution",
        count: inProgress,
        desc: reopenedCount
          ? `${reopenedCount} reopened/escalated by citizens`
          : "Department crews actively resolving",
      },
      {
        num: 4,
        title: "Citizen Validation",
        count: pendingVal,
        desc: "Awaiting user Solved / Not Solved check",
      },
      {
        num: 5,
        title: "Verified Closure",
        count: resolved,
        desc: "Confirmed solved and closed",
      },
    ];

    container.innerHTML = stages
      .map(
        (st) => `
        <div class="pipeline-stage">
          <div class="pipeline-stage-top">
            <span class="pipeline-num">${st.num}</span>
            <span class="pipeline-count">${st.count}</span>
          </div>
          <div class="pipeline-title">${escapeHtml(st.title)}</div>
          <div class="pipeline-desc">${escapeHtml(st.desc)}</div>
        </div>
      `
      )
      .join("");
  }

  function renderBarChart(containerId, entries, mode = "category") {
    const container = document.getElementById(containerId);
    if (!entries.length) {
      container.innerHTML = `<p style="font-size:0.85rem;color:var(--text-muted);">No complaints recorded yet.</p>`;
      return;
    }

    const maxVal = Math.max(...entries.map(([, count]) => count), 1);
    container.innerHTML = entries
      .map(([label, count]) => {
        const pct = Math.round((count / maxVal) * 100);
        const priClass =
          mode === "priority" ? ` pri-${label.toLowerCase()}` : "";
        return `
          <div class="bar-row">
            <span class="bar-label" title="${escapeHtml(label)}">${escapeHtml(label)}</span>
            <div class="bar-track">
              <div class="bar-fill${priClass}" style="width:${pct}%"></div>
            </div>
            <span class="bar-count">${count}</span>
          </div>
        `;
      })
      .join("");
  }

  async function loadDashboard() {
    if (state.currentUser?.role !== "admin") return;
    const params = new URLSearchParams();
    const cat = document.getElementById("filter-category").value;
    const pri = document.getElementById("filter-priority").value;
    const status = document.getElementById("filter-status").value;
    const query = document.getElementById("filter-query").value.trim();

    if (cat) params.set("category", cat);
    if (pri) params.set("priority", pri);
    if (status) params.set("status", status);
    if (query) params.set("query", query);

    try {
      const [stats, complaints, allComplaints, visionStatus] = await Promise.all([
        apiRequest("/stats"),
        apiRequest(`/complaints${params.toString() ? `?${params.toString()}` : ""}`),
        apiRequest("/complaints?limit=500"),
        apiRequest("/vision/status"),
      ]);

      renderVisionMetrics(visionStatus);

      state.complaints = complaints;

      const total = stats.total || 0;
      const open = stats.by_status?.Open || 0;
      const inProgress = stats.by_status?.["In Progress"] || 0;
      const pendingVal = stats.by_status?.["Pending Validation"] || 0;
      const resolved = stats.by_status?.Resolved || 0;
      const rate = total > 0 ? Math.round((resolved / total) * 100) : 0;
      const citizenReports = Number(stats.citizen_reports) || allComplaints.reduce(
        (sum, complaint) => sum + (Number(complaint.reported_by_count) || 1),
        0
      );
      const reopenedCount = allComplaints.filter(
        (c) => c.user_validation_status === "Not Solved"
      ).length;

      document.getElementById("kpi-total").textContent = total;
      document.getElementById("kpi-total-sub").textContent = `${citizenReports} citizen reports across ${total} unique issues`;
      document.getElementById("kpi-open").textContent = open;
      document.getElementById("kpi-progress").textContent = inProgress;
      document.getElementById("kpi-reopened-sub").textContent = reopenedCount
        ? `${reopenedCount} reopened by citizen`
        : "Active field execution";
      document.getElementById("kpi-pending-val").textContent = pendingVal;
      document.getElementById("kpi-resolved").textContent = resolved;
      document.getElementById("kpi-resolution-rate").textContent = `${rate}% verified resolution`;
      document.getElementById("nav-total-badge").textContent = total;

      renderDashboardWorkflowPipeline(stats, allComplaints);

      const catEntries = state.categories.map((c) => [c, stats.by_category?.[c] || 0]);
      const priEntries = [...state.priorities]
        .reverse()
        .map((p) => [p, stats.by_priority?.[p] || 0]);

      renderBarChart("chart-category", catEntries, "category");
      renderBarChart("chart-priority", priEntries, "priority");
      renderComplaintsTable(complaints);
    } catch (err) {
      showToast(`Failed to load dashboard: ${err.message}`, true);
    }
  }

  function renderComplaintsTable(complaints) {
    const tbody = document.getElementById("complaints-tbody");
    const countLabel = document.getElementById("complaints-count-label");
    const citizenReports = complaints.reduce(
      (sum, complaint) => sum + (Number(complaint.reported_by_count) || 1),
      0
    );
    countLabel.textContent = `Showing ${complaints.length} unique issue${complaints.length === 1 ? "" : "s"} · ${citizenReports} citizen reports`;

    if (!complaints.length) {
      tbody.innerHTML = `
        <tr>
          <td colspan="7" class="table-empty">No complaints match the current filters.</td>
        </tr>
      `;
      return;
    }

    tbody.innerHTML = complaints
      .map(
        (c) => `
        <tr data-complaint-id="${escapeHtml(c.id)}">
          <td>
            <span class="id-badge">${escapeHtml(c.id)}</span>
            <div style="font-size:0.74rem;color:var(--text-muted);margin-top:0.25rem;">
              ${escapeHtml(formatTimestamp(c.created_at))}
            </div>
            ${c.reported_by_count > 1 ? `<div class="report-count-note">Reported by ${escapeHtml(c.reported_by_count)} citizens</div>` : ""}
          </td>
          <td>
            <span class="issue-cell-title">${escapeHtml(c.title || "Untitled Complaint")}</span>
            <span class="issue-cell-loc">${escapeHtml(c.location)}</span>
          </td>
          <td>
            <div style="font-weight:600;font-size:0.83rem;margin-bottom:0.25rem;">${escapeHtml(
              c.category
            )}</div>
            ${priorityBadge(c.priority)}
          </td>
          <td>
            ${statusBadge(c.status)}
            ${renderMiniWorkflowDots(c.workflow_steps)}
          </td>
          <td style="max-width:210px;">
            <div style="font-weight:600;font-size:0.8rem;color:var(--green-900);">${escapeHtml(
              c.escalation_level || "Level 1"
            )}</div>
            <div style="font-size:0.76rem;color:var(--text-muted);">${escapeHtml(
              c.sla_window || "—"
            )}</div>
          </td>
          <td>
            ${validationBadge(c.user_validation_status)}
            ${
              c.user_validation_feedback
                ? `<div style="font-size:0.75rem;color:var(--text-muted);margin-top:0.2rem;max-width:160px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${escapeHtml(
                    c.user_validation_feedback
                  )}">${escapeHtml(c.user_validation_feedback)}</div>`
                : ""
            }
          </td>
          <td class="col-actions">
            <button type="button" class="btn btn-outline btn-sm btn-inspect" data-complaint-id="${escapeHtml(
              c.id
            )}">
              Handle
            </button>
          </td>
        </tr>
      `
      )
      .join("");

    tbody.querySelectorAll("tr[data-complaint-id]").forEach((row) => {
      row.addEventListener("click", (e) => {
        const id = row.dataset.complaintId;
        if (id) openInspector(id);
        e.stopPropagation();
      });
    });
  }

  async function openInspector(complaintId) {
    let c = state.complaints.find((item) => item.id === complaintId);
    if (!c) {
      try {
        c = await apiRequest(`/complaints/${encodeURIComponent(complaintId)}`);
      } catch (_) {
        return;
      }
    }
    state.activeComplaintId = complaintId;

    document.getElementById("drawer-id").textContent = c.id;
    document.getElementById("drawer-title").textContent = c.title || "Civic Complaint";

    const coordsText =
      c.latitude !== null && c.longitude !== null
        ? `${c.latitude}, ${c.longitude}`
        : "Not provided";

    const imageBlock = c.image_url
      ? `<img class="drawer-image" src="${escapeHtml(c.image_url)}" alt="Citizen uploaded evidence" />`
      : `<p style="font-size:0.84rem;color:var(--text-muted);">No image attached to this complaint.</p>`;

    const categoryOptions = state.categories
      .map(
        (cat) =>
          `<option value="${escapeHtml(cat)}"${cat === c.category ? " selected" : ""}>${escapeHtml(cat)}</option>`
      )
      .join("");

    const priorityOptions = state.priorities
      .map(
        (p) =>
          `<option value="${escapeHtml(p)}"${p === c.priority ? " selected" : ""}>${escapeHtml(p)}</option>`
      )
      .join("");

    const drawerBody = document.getElementById("drawer-body");
    drawerBody.innerHTML = `
      <div class="drawer-section">
        <h3>Citizen &amp; Location Metadata</h3>
        <div class="meta-kv-grid">
          <div class="meta-kv"><span>Reporter</span><strong>${escapeHtml(c.reporter_name)}</strong></div>
          <div class="meta-kv"><span>Contact</span><strong>${escapeHtml(c.reporter_contact || "N/A")}</strong></div>
          <div class="meta-kv"><span>Location</span><strong>${escapeHtml(c.location)}</strong></div>
          <div class="meta-kv"><span>Coordinates</span><strong>${escapeHtml(coordsText)}</strong></div>
          <div class="meta-kv"><span>Department</span><strong>${escapeHtml(c.department)}</strong></div>
          <div class="meta-kv"><span>Service area</span><strong>${escapeHtml(issueDomainLabel(c.issue_domain))}</strong></div>
          <div class="meta-kv"><span>Submitted</span><strong>${escapeHtml(formatTimestamp(c.created_at))}</strong></div>
        </div>
        <div style="margin-top:0.85rem;padding-top:0.75rem;border-top:1px solid var(--border-light);">
          <span style="display:block;font-size:0.74rem;color:var(--text-muted);margin-bottom:0.25rem;">Description</span>
          <p style="font-size:0.88rem;">${escapeHtml(c.description)}</p>
        </div>
        ${c.reported_by_count > 1 ? `<div class="duplicate-issue-notice">This issue has been reported by <strong>${escapeHtml(c.reported_by_count)} citizens</strong>. Their reports are grouped under this issue.</div>` : ""}
      </div>

      <div class="drawer-section">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">
          <h3 style="margin-bottom:0;">Issue-Solving Workflow</h3>
          ${statusBadge(c.status)}
        </div>
        <div class="meta-kv-grid" style="margin-bottom:0.75rem;">
          <div class="meta-kv"><span>Service target</span><strong>${escapeHtml(c.sla_window || "Under review")}</strong></div>
          <div class="meta-kv"><span>Responsible officer</span><strong>${escapeHtml(c.escalation_level || c.department)}</strong></div>
        </div>
        ${renderWorkflowTimeline(c.workflow_steps)}
      </div>

      ${renderWorkflowActions(c)}

      ${renderResolutionGuidance(c.langchain_decision)}

      ${(() => { const community = state.communityBoard.find((item) => item.id === c.id); return community?.review_status === "Pending" ? `<div class="drawer-section community-review"><h3>Community fix proof review</h3><p><strong>${escapeHtml(community.contributor)}</strong>: ${escapeHtml(community.notes || "No notes")}</p><img class="drawer-image" src="${escapeHtml(community.photo_url || "")}" alt="Community fix proof"/>${renderImageAssessment(community.image_assessment)}<div class="quick-actions-row"><button type="button" class="btn btn-primary" data-review-community="true">Verify &amp; Award 10 Credits</button><button type="button" class="btn btn-outline" data-review-community="false">Decline Proof</button></div></div>` : ""; })()}

      <div class="drawer-section">
        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
          <h3 style="margin-bottom:0;">Citizen Validation Status</h3>
          ${validationBadge(c.user_validation_status)}
        </div>
        <p style="font-size:0.84rem;color:var(--text-secondary);">
          ${
            c.user_validation_feedback
              ? escapeHtml(c.user_validation_feedback)
              : c.user_validation_status === "Pending"
              ? "Validation request sent to citizen. Waiting for user confirmation in Track & Validate."
              : "User validation has not been requested yet. Mark work done to request confirmation."
          }
        </p>
      </div>

      <div class="drawer-section">
        <h3>Uploaded Photo Evidence</h3>
        ${imageBlock}
        ${renderImageAssessment(c.image_assessment)}
      </div>

      <form id="drawer-update-form" class="drawer-section">
        <h3>Issue Classification</h3>
        <p class="wf-step-note">Correct the category or priority if the site review changes the initial assessment. The handling procedure will update to match.</p>
        <div class="form-row-2">
          <div class="field">
            <label for="upd-priority">Priority</label>
            <select id="upd-priority">${priorityOptions}</select>
          </div>
        </div>
        <div class="field">
          <label for="upd-category">Category (Type)</label>
          <select id="upd-category">${categoryOptions}</select>
        </div>
        <label class="community-admin-toggle"><input id="upd-community-eligible" type="checkbox"${c.community_eligible ? " checked" : ""}/> Allow community members to solve this issue</label>
        <div class="field"><label for="upd-community-instructions">Community solution instructions</label><textarea id="upd-community-instructions" rows="3" maxlength="1000" placeholder="Describe safe, specific steps citizens can take. Leave unchecked for work requiring municipal crews.">${escapeHtml(c.community_instructions || "")}</textarea>${c.langchain_decision?.community_suitable ? `<button type="button" class="btn btn-outline btn-sm" id="btn-use-pdf-community-plan">Use PDF suggested steps</button>` : ""}</div>
        <div style="display:flex;justify-content:space-between;align-items:center;gap:0.75rem;flex-wrap:wrap;">
          <button type="button" class="btn btn-outline btn-sm" id="btn-find-similar">
            Find Similar (FAISS)
          </button>
          <button type="submit" class="btn btn-primary" id="btn-save-update">
            <span class="btn-spinner" aria-hidden="true"></span>
            <span class="btn-label">Save Classification</span>
          </button>
        </div>
      </form>

      <div id="drawer-similar-container" class="drawer-section hidden">
        <h3>Similar Past Complaints (FAISS)</h3>
        <div id="drawer-similar-list" class="similar-list"></div>
      </div>
    `;

    document.getElementById("inspector-backdrop").classList.remove("hidden");

    const applyUpdate = async () => {
      const saveBtn = document.getElementById("btn-save-update");
      setButtonLoading(saveBtn, true);
      const nextCategory = document.getElementById("upd-category").value;
      const nextPriority = document.getElementById("upd-priority").value;

      try {
        await apiRequest(`/complaints/${encodeURIComponent(c.id)}/status`, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            status: c.status,
            category: nextCategory,
            priority: nextPriority,
            admin_notes: c.admin_notes || "",
            re_evaluate_decision: nextCategory !== c.category || nextPriority !== c.priority,
            community_eligible: document.getElementById("upd-community-eligible").checked,
            community_instructions: document.getElementById("upd-community-instructions").value,
          }),
        });
        showToast(`Updated issue classification for ${c.id}.`);
        await Promise.all([loadDashboard(), refreshHealthAndSummary()]);
        await openInspector(c.id);
      } catch (err) {
        showToast(`Update failed: ${err.message}`, true);
      } finally {
        setButtonLoading(saveBtn, false);
      }
    };

    document.getElementById("drawer-update-form").addEventListener("submit", (e) => {
      e.preventDefault();
      applyUpdate();
    });

    document.getElementById("btn-use-pdf-community-plan")?.addEventListener("click", () => {
      document.getElementById("upd-community-eligible").checked = true;
      document.getElementById("upd-community-instructions").value = c.langchain_decision.community_instructions;
    });

    drawerBody.querySelectorAll(".workflow-action-form").forEach((form) => {
      form.addEventListener("submit", async (event) => {
        event.preventDefault();
        const button = form.querySelector('button[type="submit"]');
        setButtonLoading(button, true);
        const formData = new FormData(form);
        try {
          await apiRequest(`/complaints/${encodeURIComponent(c.id)}/workflow`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              action: form.dataset.workflowAction,
              assigned_workers: formData.get("assigned_workers") || "",
              notes: formData.get("notes") || "",
            }),
          });
          const message = form.dataset.workflowAction === "submit_resolution"
            ? `${c.id} submitted for citizen validation.`
            : form.dataset.workflowAction === "assign_workers"
            ? `Field team assigned to ${c.id}.`
            : `Inspection recorded for ${c.id}.`;
          showToast(message);
          await Promise.all([loadDashboard(), refreshHealthAndSummary()]);
          await openInspector(c.id);
        } catch (err) {
          showToast(`Workflow update failed: ${err.message}`, true);
        } finally {
          setButtonLoading(button, false);
        }
      });
    });

    drawerBody.querySelectorAll("[data-review-community]").forEach((button) => button.addEventListener("click", async () => {
      const data = new FormData(); data.set("approved", button.dataset.reviewCommunity);
      try { await apiRequest(`/community/${encodeURIComponent(c.id)}/review`, { method: "POST", body: data }); showToast(button.dataset.reviewCommunity === "true" ? "Fix verified. 10 credits awarded." : "Proof declined."); await loadDashboard(); await loadCommunityBoard(); await openInspector(c.id); }
      catch (err) { showToast(`Review failed: ${err.message}`, true); }
    }));

    document.getElementById("btn-find-similar").addEventListener("click", async () => {
      const container = document.getElementById("drawer-similar-container");
      const list = document.getElementById("drawer-similar-list");
      container.classList.remove("hidden");
      list.innerHTML = `<p style="font-size:0.84rem;color:var(--text-muted);">Searching FAISS vector index...</p>`;

      try {
        const matches = await apiRequest(`/complaints/${encodeURIComponent(c.id)}/similar`);
        if (!matches.length) {
          list.innerHTML = `<p style="font-size:0.84rem;color:var(--text-muted);">No similar complaints found yet.</p>`;
          return;
        }
        list.innerHTML = matches
          .map(
            (m) => `
            <div class="similar-item">
              <div class="similar-item-top">
                <span class="id-badge">${escapeHtml(m.complaint_id)}</span>
                <span class="score-pill">${Math.round(m.similarity_score * 100)}% match</span>
              </div>
              <div style="font-weight:600;font-size:0.85rem;">${escapeHtml(m.title)}</div>
              <div style="font-size:0.78rem;color:var(--text-muted);">${escapeHtml(
                m.status
              )} · ${escapeHtml(m.location)}</div>
            </div>`
          )
          .join("");
      } catch (err) {
        list.innerHTML = `<p style="font-size:0.84rem;color:#dc2626;">${escapeHtml(err.message)}</p>`;
      }
    });
  }

  function closeInspector() {
    document.getElementById("inspector-backdrop").classList.add("hidden");
    state.activeComplaintId = null;
  }

  function initDashboard() {
    populateFilterSelects();

    let searchTimer = null;
    document.getElementById("filter-query").addEventListener("input", () => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(loadDashboard, 250);
    });

    ["filter-category", "filter-priority", "filter-status"].forEach((id) => {
      document.getElementById(id).addEventListener("change", loadDashboard);
    });

    document.getElementById("btn-clear-filters").addEventListener("click", () => {
      document.getElementById("filter-query").value = "";
      document.getElementById("filter-category").value = "";
      document.getElementById("filter-priority").value = "";
      document.getElementById("filter-status").value = "";
      loadDashboard();
    });

    document.getElementById("btn-refresh-dashboard").addEventListener("click", () => {
      loadDashboard();
      refreshHealthAndSummary();
    });

    document.getElementById("btn-close-drawer").addEventListener("click", closeInspector);
    document.getElementById("btn-refresh-community")?.addEventListener("click", loadCommunityBoard);
    document.getElementById("inspector-backdrop").addEventListener("click", (e) => {
      if (e.target.id === "inspector-backdrop") {
        closeInspector();
      }
    });
  }

  /* -------------------- AI Assistant & RAG -------------------- */

  function renderChatMessages() {
    const container = document.getElementById("chat-messages");
    if (!state.chatHistory.length) {
      container.innerHTML = `
        <div class="chat-welcome">
          <div class="welcome-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8">
              <path d="M12 3v3m0 12v3M4.93 4.93l2.12 2.12m9.9 9.9 2.12 2.12M3 12h3m12 0h3M4.93 19.07l2.12-2.12m9.9-9.9 2.12-2.12" stroke-linecap="round" />
            </svg>
          </div>
          <h3>CivicAssist Operations Agent</h3>
          <p>
            Ask me to search complaints, run FAISS similarity checks, look up municipal SOPs,
            register a new complaint, or update a tracking ID status (e.g., <code>Mark CIV-XXXXXXXX as Pending Validation</code>).
          </p>
        </div>
      `;
      return;
    }

    container.innerHTML = state.chatHistory
      .map((turn) => {
        const isUser = turn.role === "user";
        const toolsHtml =
          turn.tool_calls && turn.tool_calls.length
            ? `<details class="tool-details">
                <summary>Executed Backend Tool Calls (${turn.tool_calls.length} · ${escapeHtml(
                turn.model_used || "agent"
              )})</summary>
                <pre>${escapeHtml(JSON.stringify(turn.tool_calls, null, 2))}</pre>
              </details>`
            : "";

        return `
          <div class="chat-msg ${isUser ? "is-user" : "is-assistant"}">
            <div class="chat-bubble">${
              isUser ? escapeHtml(turn.content) : formatSimpleMarkdown(turn.content)
            }</div>
            ${toolsHtml}
            <div class="chat-meta">${isUser ? "You" : "CivicAssist Agent"}</div>
          </div>
        `;
      })
      .join("");

    container.scrollTop = container.scrollHeight;
  }

  async function sendAgentMessage(message) {
    const trimmed = message.trim();
    if (!trimmed) return;

    const sendBtn = document.getElementById("btn-agent-send");
    const inputEl = document.getElementById("agent-input");
    inputEl.value = "";

    state.chatHistory.push({ role: "user", content: trimmed });
    renderChatMessages();
    setButtonLoading(sendBtn, true);

    try {
      const res = await apiRequest("/agent/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: trimmed }),
      });
      state.chatHistory.push({
        role: "assistant",
        content: res.reply,
        tool_calls: res.tool_calls || [],
        model_used: res.model_used || "fallback",
      });
      renderChatMessages();
      refreshHealthAndSummary();
    } catch (err) {
      state.chatHistory.push({
        role: "assistant",
        content: `Error: ${err.message}`,
      });
      renderChatMessages();
    } finally {
      setButtonLoading(sendBtn, false);
    }
  }

  async function runRagSearch(queryText) {
    const trimmed = queryText.trim();
    if (trimmed.length < 3) {
      showToast("Please enter at least 3 characters for a RAG query.", true);
      return;
    }

    const btn = document.getElementById("btn-rag-search");
    const topK = Number(document.getElementById("rag-topk").value || 3);
    const resultsEl = document.getElementById("rag-results");
    setButtonLoading(btn, true);

    try {
      const res = await apiRequest("/rag/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: trimmed, top_k: topK }),
      });

      const sourcesHtml = (res.sources || [])
        .map(
          (src) => `
          <div class="rag-source-card">
            <h4>${escapeHtml(src.section)}</h4>
            <div class="rag-source-meta">
              <span>${escapeHtml(src.source)}</span>
              <span class="score-pill">Score ${src.score.toFixed(2)}</span>
            </div>
            <div class="sop-box">${escapeHtml(src.content)}</div>
          </div>
        `
        )
        .join("");

      resultsEl.innerHTML = `
        <div class="rag-answer-card">
          <div class="rag-answer-head">
            <strong style="color:var(--green-900);">Synthesized Municipal Guidance</strong>
            <span class="source-badge">${res.used_llm ? "Ollama LLM + RAG" : "Extractive RAG"}</span>
          </div>
          <div style="font-size:0.9rem;">${formatSimpleMarkdown(res.answer)}</div>
        </div>
        <h3 style="font-size:0.95rem;color:var(--green-900);margin-bottom:0.75rem;">Retrieved PDF &amp; SOP Sources</h3>
        <div class="rag-sources-grid">${sourcesHtml}</div>
      `;
    } catch (err) {
      showToast(`RAG search failed: ${err.message}`, true);
    } finally {
      setButtonLoading(btn, false);
    }
  }

  function initAssistant() {
    document.querySelectorAll("[data-assistant-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.assistantTab;
        document.querySelectorAll("[data-assistant-tab]").forEach((b) => {
          const active = b.dataset.assistantTab === target;
          b.classList.toggle("is-active", active);
          b.setAttribute("aria-selected", String(active));
        });
        document.getElementById("assistant-tab-agent").classList.toggle("is-active", target === "agent");
        document.getElementById("assistant-tab-rag").classList.toggle("is-active", target === "rag");
      });
    });

    document.getElementById("agent-chat-form").addEventListener("submit", (e) => {
      e.preventDefault();
      sendAgentMessage(document.getElementById("agent-input").value);
    });

    document.querySelectorAll("[data-agent-prompt]").forEach((chip) => {
      chip.addEventListener("click", () => {
        sendAgentMessage(chip.dataset.agentPrompt || "");
      });
    });

    document.getElementById("btn-clear-chat").addEventListener("click", () => {
      state.chatHistory = [];
      renderChatMessages();
    });

    document.getElementById("rag-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runRagSearch(document.getElementById("rag-input").value);
    });

    document.querySelectorAll("[data-rag-prompt]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const prompt = chip.dataset.ragPrompt || "";
        document.getElementById("rag-input").value = prompt;
        runRagSearch(prompt);
      });
    });
  }

  /* -------------------- Modals & Global Init -------------------- */

  function initModalsAndNav() {
    document.querySelectorAll(".nav-tab, [data-nav]").forEach((el) => {
      el.addEventListener("click", (e) => {
        e.preventDefault();
        const view = el.dataset.view || el.dataset.nav;
        if (view) switchView(view);
      });
    });

    const healthBackdrop = document.getElementById("health-modal-backdrop");
    document.getElementById("health-pill").addEventListener("click", () => {
      healthBackdrop.classList.remove("hidden");
      refreshHealthAndSummary();
    });
    document.getElementById("btn-close-health-modal").addEventListener("click", () => {
      healthBackdrop.classList.add("hidden");
    });
    healthBackdrop.addEventListener("click", (e) => {
      if (e.target.id === "health-modal-backdrop") {
        healthBackdrop.classList.add("hidden");
      }
    });
    document.getElementById("btn-refresh-health").addEventListener("click", refreshHealthAndSummary);

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeInspector();
        healthBackdrop.classList.add("hidden");
      }
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    initAuthScreen();
    initModalsAndNav();
    initReportForm();
    initDashboard();
    initAssistant();
    bootstrapAuth();
  });
})();
