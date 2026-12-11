"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const CLIENT_VERSION = "0.2.7";
  const DEFAULT_HOST = {name: "Escherichia coli str. K-12 substr. MG1655", id: 7917};
  const IMAGE_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);
  const MAX_IMAGES = 3, MAX_IMAGE_BYTES = 5 * 1024 * 1024, MAX_IMAGE_TOTAL = 10 * 1024 * 1024;
  const MAX_RETRY_IMAGE_BYTES = 40 * 1024 * 1024;
  const ui = {
    state: null, health: null, preferredHost: {...DEFAULT_HOST}, hostChosen: false,
    connected: false, sending: false, pollTimer: null, pollActive: false,
    renderSignature: "", receivedAt: Date.now(), dismissedError: "", toastTimer: null,
    selectedRegions: new Map(), expandedIssues: new Set(), hostSearchTimer: null,
    hostSearchId: 0, currentConversationId: null, healthTimer: null,
    settings: null, settingsBusy: false, setupShown: false,
    pendingImages: [], readingImages: false, attachmentEpoch: 0, imageReaders: new Set(),
    retryRequests: new Map(), retryImageBytes: 0, retryEpoch: 0,
  };
  const iconPaths = {
    copy: '<rect x="7" y="7" width="10" height="11" rx="2"/><path d="M13 7V4a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v8a2 2 0 0 0 2 2h2"/>',
    document: '<path d="M12 2H5a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7l-5-5Z"/><path d="M12 2v5h5M7 11h6M7 14h6"/>',
    dna: '<path d="M6 3c0 7 8 7 8 14M14 3c0 7-8 7-8 14M7 5h6M8 9h4M7 15h6"/>',
    image: '<rect x="2" y="3" width="16" height="14" rx="2"/><circle cx="7" cy="7" r="1.5"/><path d="m3 15 4-4 3 3 3-5 4 6"/>',
    retry: '<path d="M16.5 8a6.7 6.7 0 1 0 .1 4M16.5 3.5V8H12"/>',
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }
  function icon(name) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    node.setAttribute("viewBox", "0 0 20 20");
    node.setAttribute("fill", "none");
    node.setAttribute("stroke", "currentColor");
    node.setAttribute("stroke-width", "1.35");
    node.setAttribute("stroke-linecap", "round");
    node.setAttribute("stroke-linejoin", "round");
    node.setAttribute("aria-hidden", "true");
    // Only the fixed icon strings above enter this markup; user text never does.
    node.innerHTML = iconPaths[name] || iconPaths.document;
    return node;
  }
  function textParagraphs(parent, text) {
    String(text || "").split(/\n\s*\n/).forEach((part) => {
      if (!part.trim()) return;
      const p = el("p", "", part.trim());
      p.style.whiteSpace = "pre-wrap";
      parent.append(p);
    });
  }
  function friendlyHost(host) {
    const name = host?.name || DEFAULT_HOST.name;
    if (name === DEFAULT_HOST.name) return {short: "E. coli K-12", detail: "MG1655", full: name};
    if (name.startsWith("Escherichia coli")) return {short: name.replace("Escherichia coli", "E. coli"), detail: "Expression host", full: name};
    return {short: name, detail: "Expression host", full: name};
  }
  function formatNumber(value, digits = 0) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    return Number.isFinite(number) ? number.toLocaleString(undefined, {maximumFractionDigits: digits}) : "—";
  }
  function elapsedLabel(seconds) {
    const s = Math.max(0, Math.floor(Number(seconds) || 0));
    return s < 60 ? `${s}s` : `${Math.floor(s / 60)}m ${String(s % 60).padStart(2, "0")}s`;
  }
  function timeLabel(value) {
    const d = new Date(value);
    return Number.isNaN(d.getTime()) ? "" : d.toLocaleTimeString([], {hour: "2-digit", minute: "2-digit"});
  }
  function toast(message) {
    clearTimeout(ui.toastTimer);
    $("toast").textContent = message;
    $("toast").hidden = false;
    ui.toastTimer = setTimeout(() => { $("toast").hidden = true; }, 3500);
  }
  function showError(message) {
    if (!message || message === ui.dismissedError || (ui.health && !clientMatchesServer())) {
      $("error-banner").hidden = true;
      return;
    }
    $("error-text").textContent = message;
    $("error-banner").hidden = false;
  }
  async function api(path, options = {}) {
    if (options.method === "POST" && path !== "/api/settings/clear") {
      // The server can restart between opening this page and sending a message.
      ui.health = await api("/api/health");
      if (!clientMatchesServer()) {
        renderConnection();
        throw new Error("The page and the running server use different versions.");
      }
    }
    const {timeoutMs = 20000, ...fetchOptions} = options;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const response = await fetch(path, {
        credentials: "same-origin", cache: "no-store", signal: controller.signal,
        ...fetchOptions,
        headers: {"Content-Type": "application/json", "X-Robot-Client-Version": CLIENT_VERSION, ...(fetchOptions.headers || {})},
      });
      const raw = await response.text();
      let value;
      try { value = JSON.parse(raw); } catch { throw new Error("The local server returned an unreadable response. Check that CodonTransformer Robot is running."); }
      if (!response.ok) {
        const reason = typeof value?.error === "string" ? value.error : value?.message;
        throw new Error(reason || `The request could not complete (HTTP ${response.status}).`);
      }
      return value;
    } catch (error) {
      if (error.name === "AbortError") throw new Error("The workspace connection timed out. Your model job may still be running; check the connection before retrying.");
      if (error instanceof TypeError) throw new Error("Cannot reach CodonTransformer Robot. Keep the launch terminal open on this computer, then check the connection.");
      throw error;
    } finally { clearTimeout(timer); }
  }

  function nearBottom() {
    const panel = $("conversation-scroll");
    return panel.scrollHeight - panel.scrollTop - panel.clientHeight < 140;
  }
  function scrollToBottom(force = false) {
    if (force || nearBottom()) {
      requestAnimationFrame(() => { $("conversation-scroll").scrollTop = $("conversation-scroll").scrollHeight; });
    }
  }
  function isBusy() { return ui.sending || Boolean(ui.state?.busy); }
  function clientMatchesServer() { return ui.health?.version === CLIENT_VERSION; }
  function llmConfigured() { return Boolean(ui.settings?.connection?.configured || ui.health?.llm?.configured); }
  function ct2Ready() { return Boolean(ui.health?.ct2?.ready ?? ui.settings?.ct2?.ready); }
  function setControlStates() {
    const busy = isBusy() || !clientMatchesServer();
    const chatReady = llmConfigured();
    const designReady = chatReady && ct2Ready();
    $("send-button").disabled = busy || ui.readingImages || ui.settingsBusy || !chatReady || (!$("message-input").value.trim() && !ui.pendingImages.length);
    $("send-button").textContent = ui.readingImages ? "Reading..." : ui.sending ? "Sending" : "Send";
    $("upload-image").disabled = busy || ui.readingImages || ui.settingsBusy || !chatReady || ui.pendingImages.length >= MAX_IMAGES;
    $("image-file").disabled = $("upload-image").disabled;
    $("upload-image").title = !chatReady ? "Connect an AI model in Model & setup to send an image." : "Upload a PNG, JPEG or WebP screenshot, or paste it into your message";
    $("composer-form").setAttribute("aria-busy", String(busy || ui.readingImages));
    $("image-attachments").querySelectorAll("button").forEach((button) => { button.disabled = busy; });
    $("new-chat").disabled = busy;
    $("start-chat").disabled = busy || !chatReady;
    ["start-example", "start-protein", "upload-protein"].forEach((id) => { $(id).disabled = busy || ui.readingImages || !designReady; $(id).title = !designReady ? "Connect an AI model and add your CT2 files in Model & setup." : ""; });
    ["sidebar-host", "composer-host"].forEach((id) => { $(id).disabled = busy || !ct2Ready(); });
    $("open-settings").disabled = busy;
    $("health-open-settings").disabled = busy;
    document.querySelectorAll('[data-action="resend"]').forEach((button) => {
      button.disabled = busy || ui.readingImages || ui.settingsBusy || !chatReady;
    });
    document.querySelectorAll('[data-action="refine"],[data-action="review"]').forEach((button) => {
      const current = button.dataset.designId === ui.state?.design?.id;
      button.disabled = busy || !current || button.dataset.unavailable === "true" || (button.dataset.action === "refine" && !designReady);
    });
  }
  function updateHostUI() {
    const host = friendlyHost(ui.preferredHost);
    $("sidebar-host-name").textContent = host.short;
    $("sidebar-host-strain").textContent = host.detail;
    $("sidebar-host").title = host.full;
    $("composer-host-name").textContent = host.short;
    $("composer-host").title = host.full;
  }

  function issueLabel(issue) {
    return ({homopolymer: "Long single-base run", direct_repeat: "Repeated DNA stretch", tandem_repeat: "Repeated sequence pattern", gc_window: "Extreme GC in a local window", gc_global: "Extreme overall GC", global_gc: "Extreme overall GC"})[issue.kind] || String(issue.kind || "Sequence concern").replaceAll("_", " ");
  }
  function issueRanges(issue, length) {
    return [[issue.start, issue.end], [issue.other_start, issue.other_end]]
      .filter(([a, b]) => Number.isInteger(a) && Number.isInteger(b) && a >= 1 && b >= a && a <= length)
      .map(([a, b]) => [a, Math.min(b, length)]);
  }
  function regionsLabel(issue) {
    const pieces = [];
    if (Number.isInteger(issue.start) && Number.isInteger(issue.end)) pieces.push(`${issue.start}–${issue.end}`);
    if (Number.isInteger(issue.other_start) && Number.isInteger(issue.other_end)) pieces.push(`${issue.other_start}–${issue.other_end}`);
    return pieces.length ? `${pieces.join(" / ")} nt` : "Whole insert";
  }
  function findDesign(id) {
    if (ui.state?.design?.id === id) return ui.state.design;
    return (ui.state?.designs || []).find((design) => design.id === id);
  }
  function designTitle(design, compact = false) {
    const status = design.status || design.provenance?.status;
    if (status === "failed" || status === "interrupted") return "Last validated DNA";
    if (design.operation === "refine" && design.changes_count === 0) {
      return compact ? "Sequence retained" : "DNA retained after refinement";
    }
    if (design.operation === "refine") return compact ? "Refined sequence" : "Refined DNA design";
    return compact ? "DNA sequence" : "Your CT2 DNA design";
  }
  function downloadPath(design, file) {
    return design?.report_id ? `/download/${encodeURIComponent(design.report_id)}/${file}` : "";
  }
  function downloadLink(design, file, text, className = "small-button") {
    const a = el("a", className, text);
    const path = downloadPath(design, file);
    if (path) a.href = path;
    else { a.setAttribute("aria-disabled", "true"); a.classList.add("disabled"); }
    if (file === "report.html") { a.target = "_blank"; a.rel = "noopener"; }
    return a;
  }
  function renderSequence(display, design) {
    display.replaceChildren();
    const dna = String(design.dna || "");
    const issues = design.audit?.issues || [];
    const index = ui.selectedRegions.get(design.id);
    const spans = Number.isInteger(index) && issues[index] ? issueRanges(issues[index], dna.length) : [];
    const width = window.matchMedia("(max-width:590px)").matches ? 30 : 60;
    for (let start = 0; start < dna.length; start += width) {
      const row = el("div", "sequence-line");
      row.append(el("span", "sequence-line-number", start + 1));
      const content = el("span", "sequence-line-content");
      let buffer = "", highlighted = false;
      const flush = () => {
        if (buffer) content.append(el(highlighted ? "mark" : "span", "", buffer));
        buffer = "";
      };
      for (let p = start; p < Math.min(start + width, dna.length); p++) {
        const selected = spans.some(([a, b]) => p + 1 >= a && p + 1 <= b);
        if (selected !== highlighted) { flush(); highlighted = selected; }
        buffer += dna[p];
      }
      flush();
      row.append(content);
      display.append(row);
    }
  }
  function designCard(design) {
    const current = design.id === ui.state?.design?.id;
    const issues = Array.isArray(design.audit?.issues) ? design.audit.issues : [];
    const metrics = design.audit?.metrics || {};
    const card = el("section", `design-card${current ? "" : " past-design"}`);
    card.dataset.designId = design.id;
    const header = el("div", "design-card-header");
    const titleBlock = el("div");
    const title = el("h3", "design-title");
    const mini = el("span", "design-mini-icon", "⌁");
    mini.setAttribute("aria-hidden", "true");
    title.append(mini, document.createTextNode(designTitle(design)));
    titleBlock.append(title, el("p", "design-subtitle", design.host?.name || ui.preferredHost.name));
    const preserved = design.protein_preserved === true;
    const badge = el("span", `preserved-badge${preserved ? "" : " invalid"}`, preserved ? "✓ Protein preserved" : "Protein check incomplete");
    header.append(titleBlock, badge);
    card.append(header);
    const metricRow = el("div", "design-metrics");
    [[design.length_nt ?? design.dna?.length, "bp", "DNA length"], [design.protein_length_aa ?? design.protein?.length, "aa", "Protein length"], [metrics.gc_percent, "%", "GC content"]].forEach(([value, unit, label], i) => {
      const metric = el("div", "design-metric");
      const strong = el("strong", "", formatNumber(value, i === 2 ? 1 : 0));
      strong.append(el("small", "", unit));
      metric.append(strong, el("span", "", label));
      metricRow.append(metric);
    });
    card.append(metricRow);

    const sequence = el("details", "sequence-details");
    sequence.dataset.detailKey = `dna-${design.id}`;
    sequence.append(el("summary", "", "View DNA sequence"));
    const sequenceDisplay = el("div", "sequence-display");
    sequenceDisplay.dataset.sequenceId = design.id;
    renderSequence(sequenceDisplay, design);
    sequence.append(sequenceDisplay, el("p", "sequence-caption", "Positions are 1-based within your DNA insert. Select a concern below to highlight its region."));
    if (ui.selectedRegions.has(design.id)) sequence.open = true;
    card.append(sequence);

    const concerns = el("div", "concerns-section");
    const heading = el("div", `concern-heading${issues.length ? "" : " clear"}`);
    const concernTitle = el("strong");
    if (issues.length) concernTitle.append(el("span", "warning-glyph", "!"));
    concernTitle.append(document.createTextNode(issues.length ? `${issues.length} potential synthesis concern${issues.length === 1 ? "" : "s"}` : "✓ Local checks passed"));
    heading.append(concernTitle, el("span", "local-badge", "LOCAL REVIEW"));
    concerns.append(heading);
    if (issues.length) {
      const list = el("div", "concern-list");
      const shown = ui.expandedIssues.has(design.id) ? issues : issues.slice(0, 6);
      shown.forEach((issue, index) => {
        const button = el("button", `concern-item${ui.selectedRegions.get(design.id) === index ? " selected" : ""}`);
        button.dataset.action = "region";
        button.dataset.designId = design.id;
        button.dataset.issueIndex = index;
        button.title = "Highlight this region in the DNA sequence";
        button.append(el("span", "", issueLabel(issue)), el("span", "region-label", regionsLabel(issue)));
        list.append(button);
      });
      concerns.append(list);
      if (issues.length > 6) {
        const more = el("button", "more-issues", ui.expandedIssues.has(design.id) ? "Show fewer regions" : `Show all ${issues.length} regions`);
        more.dataset.action = "more-issues"; more.dataset.designId = design.id;
        concerns.append(more);
      }
    } else concerns.append(el("p", "clear-description", "Robot checked this insert against its local thresholds. Refer to the vendor’s report for its complexity rating."));
    concerns.append(el("p", "concern-description", "These local checks flag potential concerns in the coding insert. They do not establish Twist acceptance or assess vector context."));
    card.append(concerns);

    const actions = el("div", "design-actions");
    const left = el("div", "design-actions-group");
    const copy = el("button", "small-button");
    copy.dataset.action = "copy"; copy.dataset.designId = design.id;
    copy.append(icon("copy"), document.createTextNode("Copy DNA"));
    left.append(copy);
    if (design.report_id) left.append(downloadLink(design, "candidate.fasta", "FASTA"));
    const right = el("div", "design-actions-group");
    if (design.report_id) right.append(downloadLink(design, "report.html", "View report", "report-link"));
    if (current && issues.length && preserved) {
      const refine = el("button", "small-button primary", "Refine this sequence");
      refine.dataset.action = "refine"; refine.dataset.designId = design.id;
      refine.disabled = isBusy();
      right.append(refine);
    }
    actions.append(left, right);
    card.append(actions);
    if (design.operation === "refine") {
      const changed = Number.isFinite(Number(design.changes_count)) ? `${formatNumber(design.changes_count)} codons changed. ` : "";
      card.append(el("p", "design-footnote", `${changed}Python verifies that the complete protein sequence is preserved, independently of the AI assistant.`));
    } else if (!current) card.append(el("p", "design-footnote", "Previous design. The current version is shown later in the conversation."));
    const detail = el("details", "design-meta-details");
    detail.dataset.detailKey = `checks-${design.id}`;
    detail.append(el("summary", "", "Checks and provenance"));
    detail.append(el("p", "", "CT2 generates codons for the chosen host. Python checks the complete encoded protein and measures DNA repeats, homopolymers, and GC content. These local heuristics do not predict protein expression or reproduce Twist’s proprietary scoring."));
    if (design.report_id) {
      const links = el("p");
      links.append(downloadLink(design, "bundle.zip", "Download complete report folder", ""), document.createTextNode(" · "), downloadLink(design, "report.json", "Report JSON", ""));
      detail.append(links);
    }
    card.append(detail);
    return card;
  }

  function renderMessageBody(body, message) {
    if (message.role === "user" && Array.isArray(message.attachments) && message.attachments.length) {
      const attachments = el("div", "message-attachments");
      message.attachments.slice(0, MAX_IMAGES).forEach((attachment) => {
        if (!attachment || !IMAGE_TYPES.has(attachment.mime_type)) return;
        const label = el("span", "message-attachment");
        label.append(icon("image"), document.createTextNode(String(attachment.name || "Screenshot").slice(0, 120)));
        label.title = "Use Send again to resend this screenshot while it remains in this page's memory. After reloading, attach it again.";
        attachments.append(label);
      });
      if (attachments.childNodes.length) body.append(attachments);
    }
    const text = String(message.text || "");
    if (message.role === "user" && text.length > 500) {
      const lines = text.split("\n");
      const sequenceLike = lines.some((line) => /^\s*>/.test(line) || /^[ACDEFGHIKLMNPQRSTVWY*\s]{60,}$/i.test(line));
      if (sequenceLike) {
        const narrative = lines.filter((line) => line.trim() && !/^\s*>/.test(line) && !/^[ACDEFGHIKLMNPQRSTVWY*\s]{20,}$/i.test(line));
        textParagraphs(body, narrative.join("\n") || "Here is the protein sequence I’d like to work with.");
        const details = el("details");
        details.dataset.detailKey = `submission-${message.id}`;
        details.append(el("summary", "", "View submitted sequence"), el("pre", "submitted-protein", text));
        body.append(details);
        return;
      }
    }
    textParagraphs(body, text);
  }
  function renderMessages(force = false) {
    const messages = ui.state?.messages || [];
    const signature = JSON.stringify([messages, ui.state?.designs, ui.state?.design, Array.from(ui.expandedIssues)]);
    if (!force && signature === ui.renderSignature) return;
    const stick = nearBottom();
    const openKeys = new Set(Array.from($("messages").querySelectorAll("details[open][data-detail-key]")).map((node) => node.dataset.detailKey));
    ui.renderSignature = signature;
    $("welcome").hidden = messages.length > 0;
    $("messages").replaceChildren();
    const renderedDesigns = new Set();
    let precedingUser = null;
    messages.forEach((message) => {
      const isUser = message.role === "user";
      if (isUser) precedingUser = message;
      const article = el("article", `message ${isUser ? "user" : "assistant"}`);
      article.dataset.messageId = message.id || "";
      const header = el("div", "message-header");
      const avatar = el("span", `message-avatar ${isUser ? "user" : "assistant"}`, isUser ? "Y" : "");
      if (!isUser) {
        const logo = el("img", "official-logo");
        logo.src = "/codontransformer-logo.png";
        logo.alt = "";
        avatar.append(logo);
      }
      avatar.setAttribute("aria-hidden", "true");
      header.append(avatar, el("span", "message-author", isUser ? "You" : "CodonTransformer Robot"));
      const timestamp = timeLabel(message.created_at);
      if (timestamp) header.append(el("span", "message-time", timestamp));
      if (precedingUser?.id) {
        const resend = el("button", "message-retry");
        const label = isUser ? "Send again" : "Retry response";
        resend.type = "button";
        resend.dataset.action = "resend";
        resend.dataset.messageId = precedingUser.id;
        resend.setAttribute("aria-label", label);
        resend.title = `${label}: resend the same message using the current model settings and design. May use API credits.`;
        resend.append(icon("retry"), el("span", "", label));
        header.append(resend);
      }
      const body = el("div", "message-body");
      renderMessageBody(body, message);
      if (message.design_id && !renderedDesigns.has(message.design_id)) {
        const design = findDesign(message.design_id);
        if (design) { body.append(designCard(design)); renderedDesigns.add(design.id); }
      }
      article.append(header, body);
      $("messages").append(article);
    });
    if (ui.state?.design && !renderedDesigns.has(ui.state.design.id)) {
      const standalone = el("div", "message-body");
      standalone.append(designCard(ui.state.design));
      $("messages").append(standalone);
    }
    $("messages").querySelectorAll("details[data-detail-key]").forEach((detail) => { if (openKeys.has(detail.dataset.detailKey)) detail.open = true; });
    setControlStates();
    if (stick) scrollToBottom(true);
  }
  function updateOverview() {
    const design = ui.state?.design;
    if (!design) return;
    const box = el("div", "overview-card");
    const header = el("div", "overview-heading");
    header.append(el("span", "", designTitle(design, true)), el("span", "overview-tag", "CT2"));
    box.append(header);
    [["Length", `${formatNumber(design.length_nt || design.dna?.length)} bp`], ["Protein", `${formatNumber(design.protein_length_aa || design.protein?.length)} aa`], ["Translation", design.protein_preserved === true ? "Preserved" : "Check needed"]].forEach(([label, value]) => {
      const row = el("div", "overview-row"); row.append(el("span", "", label), el("strong", "", value)); box.append(row);
    });
    const n = design.audit?.issues?.length || 0;
    box.append(el("p", `overview-concerns${n ? "" : " clear"}`, n ? `${n} potential concern${n === 1 ? "" : "s"} in local checks` : "No local concerns detected"));
    if (design.report_id) box.append(downloadLink(design, "report.html", "Open design report", "overview-link"));
    $("design-overview").replaceChildren(box);
  }
  function resetOverview() {
    const empty = el("div", "empty-design");
    empty.append(el("span", "empty-design-icon", "⌁"));
    const p = el("p"); p.append(document.createTextNode("A sequence starts"), document.createElement("br"), document.createTextNode("a new possibility."));
    empty.append(p, el("small", "", "Your design summary will appear here."));
    $("design-overview").replaceChildren(empty);
  }
  function updateJob() {
    const job = ui.state?.job;
    const active = Boolean(ui.state?.busy);
    $("job-card").hidden = !active;
    if (!active) return;
    const seconds = Math.max(0, Number(job?.elapsed_seconds || 0) + (Date.now() - ui.receivedAt) / 1000);
    const phase = String(job?.phase || "").toLowerCase();
    $("job-label").textContent = job?.label || "Working on your request";
    const descriptions = {
      qwen: "Your selected model is preparing a response.", conversation: "Your selected model is preparing a response.",
      generate: "CT2 is designing codons for your protein and expression host.", generation: "CT2 is designing codons for your protein and expression host.",
      refine: "Exploring synonymous changes and checking the complete sequence.", refinement: "Exploring synonymous changes and checking the complete sequence.",
      review: "Reviewing the DNA for potential synthesis concerns.",
      loading: "Preparing CT2 for this design.", queued: "Your request is waiting to begin.",
    };
    $("job-detail").textContent = descriptions[phase] || "Your request is in progress.";
    $("job-elapsed").textContent = elapsedLabel(seconds);
    $("cold-load-note").hidden = seconds < 35 || !["qwen", "conversation", "loading", "queued"].includes(phase);
    $("job-technical").hidden = !job?.detail;
    $("job-technical-text").textContent = job?.detail || "";
  }
  function acceptSnapshot(snapshot) {
    if (!snapshot || !Array.isArray(snapshot.messages)) throw new Error("The workspace state was incomplete. Check the local server version.");
    const previousHost = ui.state?.host?.name;
    const newConversation = ui.currentConversationId && snapshot.session_id !== ui.currentConversationId;
    if (newConversation) {
      clearPendingImages();
      clearRetryHistory();
      ui.selectedRegions.clear(); ui.expandedIssues.clear(); ui.renderSignature = ""; ui.dismissedError = "";
      ui.settings = null; ui.health = null;
      loadSettings(); refreshHealth();
    }
    ui.currentConversationId = snapshot.session_id;
    if (snapshot.host?.name && (!ui.hostChosen || (previousHost && snapshot.host.name !== previousHost))) {
      ui.preferredHost = snapshot.host; ui.hostChosen = false;
    }
    ui.state = snapshot;
    ui.receivedAt = Date.now();
    ui.connected = true;
    updateHostUI();
    renderMessages();
    if (snapshot.design) updateOverview(); else resetOverview();
    updateJob(); setControlStates(); showError(snapshot.error);
    if (snapshot.busy) schedulePoll(); else { clearTimeout(ui.pollTimer); ui.pollTimer = null; }
  }
  function schedulePoll() {
    clearTimeout(ui.pollTimer);
    ui.pollTimer = setTimeout(pollState, 1200);
  }
  async function pollState() {
    if (ui.pollActive) return;
    ui.pollActive = true;
    const wasBusy = Boolean(ui.state?.busy);
    try {
      acceptSnapshot(await api("/api/state"));
      if (wasBusy && !ui.state.busy) refreshHealth();
    } catch (error) {
      ui.connected = false; showError(error.message); renderConnection();
      if (wasBusy) ui.pollTimer = setTimeout(pollState, 5000);
    } finally { ui.pollActive = false; }
  }
  async function sendMessage(text) {
    if (!clientMatchesServer() || isBusy() || ui.readingImages || ui.settingsBusy || (!text.trim() && !ui.pendingImages.length)) return;
    if (!llmConfigured()) { openSettings(); return; }
    const epoch = ui.attachmentEpoch;
    const retryEpoch = ui.retryEpoch;
    ui.sending = true; ui.dismissedError = ""; setControlStates();
    try {
      const payload = {text: text.trim()};
      if (ui.pendingImages.length) payload.attachments = ui.pendingImages.map(({name, mime_type, data_base64}) => ({name, mime_type, data_base64}));
      if (ct2Ready()) payload.host_query = ui.preferredHost.name;
      const snapshot = await api("/api/message", {method: "POST", body: JSON.stringify(payload)});
      if (epoch === ui.attachmentEpoch) clearPendingImages();
      $("message-input").value = ""; autosize();
      acceptSnapshot(snapshot); rememberMessageRequest(snapshot, payload, retryEpoch); scrollToBottom(true);
    } catch (error) { showError(error.message); } finally { ui.sending = false; setControlStates(); }
  }
  async function action(name, designId) {
    if (!clientMatchesServer() || isBusy()) return;
    if (name === "new_chat") { clearPendingImages(); clearRetryHistory(); }
    if ((name === "example" || name === "refine") && (!llmConfigured() || !ct2Ready())) { openSettings(); return; }
    ui.sending = true; ui.dismissedError = ""; setControlStates();
    try {
      const payload = {action: name};
      if (name === "example") payload.host_query = ui.preferredHost.name;
      if (designId) payload.design_id = designId;
      const snapshot = await api("/api/action", {method: "POST", body: JSON.stringify(payload)});
      if (name === "new_chat") {
        ui.selectedRegions.clear(); ui.expandedIssues.clear(); ui.renderSignature = "";
        $("message-input").value = ""; autosize();
        ui.hostChosen = false;
      }
      acceptSnapshot(snapshot); scrollToBottom(true);
      if (name === "new_chat") $("message-input").focus();
    } catch (error) { showError(error.message); } finally { ui.sending = false; setControlStates(); }
  }

  function imageByteLength(encoded) {
    return encoded.length / 4 * 3 - (encoded.endsWith("==") ? 2 : encoded.endsWith("=") ? 1 : 0);
  }
  function matchingAttachments(metadata, attachments) {
    return Array.isArray(metadata) && Array.isArray(attachments) && metadata.length === attachments.length &&
      metadata.every((item, index) => {
        const attachment = attachments[index];
        return attachment && typeof attachment.data_base64 === "string" &&
          item.name === attachment.name.trim() && item.mime_type === attachment.mime_type &&
          item.size_bytes === imageByteLength(attachment.data_base64);
      });
  }
  function clearRetryHistory() {
    ui.retryEpoch++;
    ui.retryRequests.clear();
    ui.retryImageBytes = 0;
  }
  function rememberMessageRequest(snapshot, payload, expectedEpoch = ui.retryEpoch) {
    if (expectedEpoch !== ui.retryEpoch || !payload.attachments?.length) return;
    const message = [...(snapshot.messages || [])].reverse().find((item) => item.role === "user");
    if (!message?.id || (payload.text.trim() && message.text !== payload.text.trim()) ||
        !matchingAttachments(message.attachments, payload.attachments)) return;
    const attachments = payload.attachments.map(({name, mime_type, data_base64}) => ({name, mime_type, data_base64}));
    const sizeBytes = attachments.reduce((total, attachment) => total + imageByteLength(attachment.data_base64), 0);
    if (sizeBytes > MAX_RETRY_IMAGE_BYTES) return;
    const previous = ui.retryRequests.get(message.id);
    if (previous) { ui.retryImageBytes -= previous.sizeBytes; ui.retryRequests.delete(message.id); }
    while (ui.retryRequests.size && ui.retryImageBytes + sizeBytes > MAX_RETRY_IMAGE_BYTES) {
      const oldest = ui.retryRequests.keys().next().value;
      ui.retryImageBytes -= ui.retryRequests.get(oldest).sizeBytes;
      ui.retryRequests.delete(oldest);
    }
    ui.retryRequests.set(message.id, {attachments, sizeBytes});
    ui.retryImageBytes += sizeBytes;
  }
  function buildResendPayload(message, cached, hostQuery) {
    if (!message || message.role !== "user" || typeof message.text !== "string") {
      throw new Error("That message is no longer available in this conversation.");
    }
    const payload = {text: message.text};
    if (message.attachments?.length) {
      if (!matchingAttachments(message.attachments, cached?.attachments)) {
        throw new Error("The original screenshots are no longer in this page's memory. Copy this message into the composer and reattach its screenshots before sending it again.");
      }
      payload.attachments = cached.attachments.map(({name, mime_type, data_base64}) => ({name, mime_type, data_base64}));
    }
    if (hostQuery) payload.host_query = hostQuery;
    return payload;
  }
  async function resendMessage(message) {
    if (!clientMatchesServer() || isBusy() || ui.readingImages || ui.settingsBusy) return;
    if (!llmConfigured()) { openSettings(); return; }
    const retryEpoch = ui.retryEpoch;
    try {
      const payload = buildResendPayload(message, ui.retryRequests.get(message?.id), ct2Ready() ? ui.preferredHost.name : "");
      ui.sending = true; ui.dismissedError = ""; setControlStates();
      const snapshot = await api("/api/message", {method: "POST", body: JSON.stringify(payload)});
      acceptSnapshot(snapshot); rememberMessageRequest(snapshot, payload, retryEpoch); scrollToBottom(true);
    } catch (error) { showError(error.message); }
    finally { ui.sending = false; setControlStates(); }
  }

  async function copyDNA(design) {
    try {
      if (navigator.clipboard?.writeText) await navigator.clipboard.writeText(design.dna);
      else {
        const temporary = el("textarea"); temporary.value = design.dna;
        temporary.style.cssText = "position:fixed;left:-9999px;top:0";
        document.body.append(temporary); temporary.select();
        const copied = document.execCommand("copy"); temporary.remove();
        if (!copied) throw new Error("Clipboard permission was unavailable.");
      }
      toast("DNA copied to clipboard.");
    } catch { toast("Clipboard unavailable. Open the DNA sequence and select its text to copy."); }
  }
  function autosize() {
    const input = $("message-input"); input.style.height = "auto"; input.style.height = Math.min(input.scrollHeight, 170) + "px";
    setControlStates();
  }
  function clearPendingImages() {
    ui.attachmentEpoch++;
    for (const reader of ui.imageReaders) { if (reader.readyState === FileReader.LOADING) reader.abort(); }
    ui.imageReaders.clear();
    ui.pendingImages = []; ui.readingImages = false;
    $("image-file").value = "";
    renderPendingImages();
  }
  function renderPendingImages() {
    const list = $("image-attachments");
    list.replaceChildren();
    list.hidden = !ui.pendingImages.length;
    ui.pendingImages.forEach((attachment) => {
      const card = el("div", "pending-image");
      const preview = el("img", "pending-image-preview");
      preview.src = `data:${attachment.mime_type};base64,${attachment.data_base64}`;
      preview.alt = "Preview of " + attachment.name;
      const label = el("span", "pending-image-name", attachment.name);
      label.title = attachment.name;
      const remove = el("button", "pending-image-remove", "\u00d7");
      remove.type = "button"; remove.setAttribute("aria-label", "Remove " + attachment.name);
      remove.addEventListener("click", () => {
        if (isBusy()) return;
        ui.pendingImages = ui.pendingImages.filter((item) => item !== attachment);
        renderPendingImages(); $("message-input").focus();
      });
      card.append(preview, label, remove); list.append(card);
    });
    const count = ui.pendingImages.length;
    $("image-attachment-status").textContent = ui.readingImages ? "Reading screenshots..." : count ? `${count} image${count === 1 ? "" : "s"} ready to send. Sent images remain in this page's memory for Send again; reloading, disconnecting, or starting a new conversation clears them.` : "";
    $("image-attachment-status").hidden = !count && !ui.readingImages;
    setControlStates();
  }
  function readImageFile(file, mime) {
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      ui.imageReaders.add(reader);
      reader.onload = () => {
        const result = String(reader.result || "");
        const comma = result.indexOf(",");
        const encoded = comma >= 0 ? result.slice(comma + 1) : "";
        if (!/^data:image\/(?:png|jpeg|webp);base64,/.test(result) || !encoded) reject(new Error("That image could not be read. Try a PNG, JPEG or WebP screenshot."));
        else resolve({name: String(file.name || `screenshot.${mime === "image/jpeg" ? "jpg" : mime.split("/")[1]}`).split(/[\\/]/).pop().replace(/[\x00-\x1f\x7f]/g, "").slice(0, 120) || "Screenshot", mime_type: mime, data_base64: encoded, size: file.size});
      };
      reader.onerror = () => reject(new Error("That image could not be read. Try choosing it again."));
      reader.onabort = () => reject(new Error("Image attachment cancelled."));
      reader.onloadend = () => ui.imageReaders.delete(reader);
      reader.readAsDataURL(file);
    });
  }
  async function addImages(files) {
    if (isBusy() || ui.settingsBusy) { toast("Let the current request finish before adding a screenshot."); return; }
    if (ui.readingImages) { toast("Wait for the current screenshots to finish loading."); return; }
    if (!llmConfigured()) { openSettings(); return; }
    files = Array.from(files || []);
    if (!files.length) return;
    if (files.length + ui.pendingImages.length > MAX_IMAGES) { toast("Attach up to 3 images per message."); return; }
    if (files.some((file) => !IMAGE_TYPES.has(file.type))) { toast("Choose PNG, JPEG or WebP images. SVG and other file types are not supported."); return; }
    if (files.some((file) => !file.size || file.size > MAX_IMAGE_BYTES)) { toast("Each image must be nonempty and no larger than 5 MB."); return; }
    if (files.reduce((total, file) => total + file.size, ui.pendingImages.reduce((total, item) => total + item.size, 0)) > MAX_IMAGE_TOTAL) { toast("Keep the images in one message under 10 MB in total."); return; }
    const epoch = ui.attachmentEpoch;
    ui.readingImages = true; renderPendingImages();
    try {
      const images = await Promise.all(files.map((file) => readImageFile(file, file.type)));
      if (epoch !== ui.attachmentEpoch) return;
      ui.pendingImages.push(...images);
      toast("Screenshot added. Review your message, then send it.");
      $("message-input").focus();
    } catch (error) { if (epoch === ui.attachmentEpoch) toast(error.message); }
    finally { if (epoch === ui.attachmentEpoch) { ui.readingImages = false; renderPendingImages(); } }
  }
  function renderConnection() {
    const compatible = clientMatchesServer();
    const mismatch = Boolean(ui.health && !compatible);
    $("version-notice").hidden = !mismatch;
    if (mismatch) {
      $("version-details").textContent = `This page is v${CLIENT_VERSION}. The local server reports ${ui.health.version ? "v" + ui.health.version : "an unknown version"}. Refresh the page. If the versions still differ, press Ctrl+C in the server terminal, launch CodonTransformer Robot again, and refresh.`;
      $("error-banner").hidden = true;
    }
    const configured = compatible && ui.connected && llmConfigured();
    const ready = configured && ct2Ready();
    $("connection-dot").className = `connection-dot ${ready ? "ready" : ui.connected ? "partial" : "offline"}`;
    $("connection-label").textContent = mismatch ? "Version mismatch" : !ui.connected ? "Workspace offline" : !compatible ? "Checking version" : ready ? "Ready to design" : configured ? "Chat ready · Add CT2" : "Connect your AI";
    const connection = ui.settings?.connection;
    $("sidebar-model").textContent = connection?.configured ? connection.model : "Connect your own AI";
    $("sidebar-model").title = connection?.configured ? connection.model : "";
    $("setup-notice").hidden = ready || !ui.connected || !compatible;
    $("setup-notice-title").textContent = configured ? "Chat is ready. Add CT2 to design sequences." : "Bring your own AI model";
    $("setup-notice-text").textContent = configured ? "Connect your CT2 checkpoint and assets in setup. You can already ask questions using your selected assistant." : "Connect an API account or a local model to get started. Your connection is used only in this browser session.";
    setControlStates();
    renderHealthDialog();
  }
  function renderHealthDialog() {
    $("health-content").replaceChildren();
    const rows = [
      {name: "AI conversation", ready: llmConfigured(), label: ui.settings?.connection?.tested ? "Tested" : "Configured", detail: ui.health?.llm?.detail || ui.settings?.connection?.model || "Choose a provider and model in Model & setup."},
      {name: "CT2 sequence design", ready: ui.health?.ct2?.ready, detail: ui.health?.ct2?.detail || "Waiting for checkpoint and model assets."},
      {name: "Twist feedback", ready: false, detail: "Local sequence checks are available. This demo does not submit DNA to Twist; actual vendor reassessment is a separate step.", manual: true},
    ];
    rows.forEach((item) => {
      const row = el("section", "health-row");
      const title = el("div", "health-row-title");
      title.append(el("span", "", item.name), el("span", `health-status${item.ready ? "" : " unavailable"}`, item.ready ? (item.label || "Available") : item.manual ? "Manual check" : "Not connected"));
      row.append(title, el("p", "", item.detail));
      $("health-content").append(row);
    });
  }
  async function refreshHealth() {
    clearTimeout(ui.healthTimer);
    $("refresh-health").disabled = true;
    try { ui.health = await api("/api/health"); ui.connected = true; }
    catch { ui.health = null; ui.connected = false; }
    finally {
      renderConnection(); $("refresh-health").disabled = false;
      renderCT2Setup();
    }
  }
  function providerMetadata() {
    return (ui.settings?.providers || []).find((item) => item.id === $("provider-select").value) || {};
  }
  function updateProviderFields(reset = false) {
    const provider = $("provider-select").value;
    const metadata = providerMetadata();
    const custom = Boolean(metadata.editable_base_url);
    const requiresKey = metadata.requires_key ?? true;
    $("base-url-field").hidden = !custom;
    $("base-url-input").required = custom;
    $("key-optional").hidden = requiresKey;
    if (reset) {
      $("api-key-input").value = "";
      $("model-input").value = metadata.default_model || "";
      $("output-token-input").value = "4096";
      $("base-url-input").value = metadata.base_url || "";
      const mode = typeof metadata.structured_output === "string" ? metadata.structured_output : "json_schema";
      $("structured-output-select").value = ["json_schema", "json_object", "text"].includes(mode) ? mode : "json_schema";
    }
    const connection = ui.settings?.connection;
    const sameConnection = Boolean(connection?.configured && connection.provider === provider && (!custom || connection.base_url?.replace(/\/$/, "") === $("base-url-input").value.trim().replace(/\/$/, "")));
    $("api-key-input").required = requiresKey && !sameConnection;
    $("api-key-input").placeholder = sameConnection && requiresKey ? "Leave blank to keep the current key" : requiresKey ? "Paste your API key" : "Optional for this connection";
    const keyLink = $("provider-key-link");
    const url = metadata.key_url;
    keyLink.hidden = !requiresKey || !url || !/^https:\/\//.test(url);
    if (!keyLink.hidden) keyLink.href = url;
    const modelHints = {
      lmstudio: "Start the local server with lms server start --port 1234. Use the exact model ID listed by the server at /v1/models.",
      ollama: "Run ollama list in Terminal and copy the installed model’s full name, including its tag.",
      qwen: "Use a model and key from your Singapore workspace. For another region, choose OpenAI-compatible API and enter that workspace’s base URL.",
    };
    const keyHints = {
      lmstudio: "Leave this blank for the default local server. If you enabled authentication in LM Studio, enter its API token here.",
      ollama: "Leave this blank for models running directly in Ollama on this computer.",
    };
    $("model-hint").textContent = modelHints[provider] || "Use the exact API model ID from your provider.";
    $("key-hint").textContent = keyHints[provider] || "The app holds the key in memory for this browser session.";
    $("model-input").placeholder = "Enter the exact model ID";
    $("structured-output-select").disabled = ui.settingsBusy || provider === "ollama";
    if (provider === "ollama") $("structured-output-select").value = "json_schema";
  }
  function renderCT2Setup() {
    const ct2 = ui.health?.ct2 || ui.settings?.ct2;
    const ready = Boolean(ct2?.ready);
    $("ct2-setup-status").textContent = ready ? "Model files are available for this workspace." : "CT2 files are needed for generation and refinement.";
    $("ct2-setup-badge").textContent = ready ? "Available" : "Needs files";
    $("ct2-setup-badge").className = `health-status${ready ? "" : " unavailable"}`;
    $("asset-root").textContent = ui.settings?.asset_root || "Check the launch terminal or README.";
  }
  function fillSettings() {
    const previousProvider = $("provider-select").value;
    const providers = ui.settings?.providers || [];
    if (providers.length) {
      $("provider-select").replaceChildren(...providers.map((provider) => {
        const option = el("option", "", provider.label || provider.id); option.value = provider.id; return option;
      }));
    }
    const connection = ui.settings?.connection || {};
    const selected = connection.provider || previousProvider || "openai";
    if ([...$("provider-select").options].some((option) => option.value === selected)) $("provider-select").value = selected;
    updateProviderFields(true);
    if (connection.configured) {
      $("model-input").value = connection.model || "";
      $("base-url-input").value = connection.base_url || "";
      $("structured-output-select").value = connection.structured_output || "json_schema";
      $("output-token-input").value = String(connection.max_output_tokens || 4096);
    }
    $("disconnect-provider").hidden = !connection.configured;
    updateProviderFields();
    renderCT2Setup();
  }
  function settingsStatus(message, error = false) {
    const box = $("settings-status");
    box.textContent = message || "";
    box.hidden = !message;
    box.className = `settings-status${error ? " is-error" : ""}`;
  }
  function settingsBusy(busy) {
    ui.settingsBusy = busy;
    ["provider-select", "model-input", "api-key-input", "base-url-input", "structured-output-select", "output-token-input", "save-settings", "test-settings", "disconnect-provider"].forEach((id) => { $(id).disabled = busy; });
    $("test-settings").textContent = busy ? "Connecting..." : "Test & connect";
    $("settings-form").setAttribute("aria-busy", String(busy));
    if (!busy) updateProviderFields();
    setControlStates();
  }
  async function loadSettings(autoOpen = false) {
    try {
      ui.settings = await api("/api/settings");
      renderConnection(); renderCT2Setup();
      if (autoOpen && clientMatchesServer() && !ui.setupShown && !ui.settings.connection?.configured) {
        ui.setupShown = true; fillSettings(); $("settings-dialog").showModal();
      }
    } catch (error) {
      if ($("settings-dialog").open) settingsStatus(error.message, true);
      else showError(error.message);
    }
  }
  async function openSettings() {
    if (!clientMatchesServer()) return;
    if (isBusy()) { toast("Let the current request finish before changing your model."); return; }
    ui.setupShown = true;
    $("health-dialog").close();
    $("sidebar").classList.remove("mobile-open"); $("mobile-menu").setAttribute("aria-expanded", "false");
    settingsStatus("");
    if (!$("settings-dialog").open) $("settings-dialog").showModal();
    await loadSettings();
    fillSettings();
    if (ui.settingsBusy) settingsBusy(true);
    else requestAnimationFrame(() => $(ui.settings?.connection?.configured ? "model-input" : "provider-select").focus());
  }
  async function saveSettings(test = false) {
    if (ui.settingsBusy) return;
    if (!$("output-token-input").validity.valid) $("advanced-settings").open = true;
    if (!$("settings-form").reportValidity()) return;
    const payload = {provider: $("provider-select").value, model: $("model-input").value.trim(), api_key: $("api-key-input").value.trim(), base_url: $("base-url-input").value.trim(), structured_output: $("structured-output-select").value, max_output_tokens: Number($("output-token-input").value)};
    settingsBusy(true);
    settingsStatus(test ? "Sending a small connection test to your selected model..." : "Saving your connection for this session...");
    try {
      ui.settings = await api(test ? "/api/settings/test" : "/api/settings", {method: "POST", body: JSON.stringify(payload), timeoutMs: test ? 125000 : 20000});
      $("api-key-input").value = "";
      fillSettings();
      await refreshHealth();
      settingsStatus(test ? "Connected. Your model returned a valid response. You can start chatting." : "Connection saved in memory for this session. Start chatting or run a connection test.");
      toast(test ? "AI model connected." : "Connection saved for this session.");
    } catch (error) {
      settingsStatus(error.message, true);
    } finally {
      payload.api_key = "";
      settingsBusy(false); setControlStates();
    }
  }
  async function disconnectProvider() {
    if (ui.settingsBusy) return;
    settingsBusy(true);
    try {
      ui.settings = await api("/api/settings/clear", {method: "POST", body: "{}"});
      clearPendingImages();
      clearRetryHistory();
      $("api-key-input").value = "";
      fillSettings(); await refreshHealth();
      settingsStatus("Disconnected. The saved API key has been cleared from this session.");
    } catch (error) { settingsStatus(error.message, true); }
    finally { settingsBusy(false); setControlStates(); }
  }
  async function searchHosts(query) {
    const requestId = ++ui.hostSearchId;
    $("host-results").replaceChildren(el("p", "empty-results", "Looking up available hosts…"));
    try {
      const result = await api(`/api/hosts?q=${encodeURIComponent(query)}`);
      if (requestId !== ui.hostSearchId) return;
      $("host-results").replaceChildren();
      const matches = Array.isArray(result.matches) ? result.matches : [];
      if (!matches.length) $("host-results").append(el("p", "empty-results", "No matching host was found. Try a species name or another strain."));
      matches.forEach((host) => {
        const button = el("button", `host-result${host.name === ui.preferredHost.name ? " selected" : ""}`, host.name);
        button.addEventListener("click", () => {
          ui.preferredHost = host; ui.hostChosen = true; updateHostUI();
          $("host-dialog").close(); toast("Host selected for your next design."); $("message-input").focus();
        });
        $("host-results").append(button);
      });
    } catch (error) { if (requestId === ui.hostSearchId) $("host-results").replaceChildren(el("p", "empty-results", error.message)); }
  }
  function openHostDialog() {
    if (isBusy() || !ct2Ready()) return;
    $("host-dialog").showModal(); $("host-search").value = ""; searchHosts("");
    requestAnimationFrame(() => $("host-search").focus());
  }

  $("composer-form").addEventListener("submit", (event) => { event.preventDefault(); sendMessage($("message-input").value); });
  $("message-input").addEventListener("input", autosize);
  $("message-input").addEventListener("paste", (event) => {
    const images = Array.from(event.clipboardData?.items || []).filter((item) => item.kind === "file" && item.type.startsWith("image/"));
    if (!images.length) return;
    event.preventDefault();
    addImages(images.map((item) => item.getAsFile()).filter(Boolean));
  });
  $("message-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); sendMessage(event.currentTarget.value); }
  });
  $("new-chat").addEventListener("click", () => action("new_chat"));
  $("start-protein").addEventListener("click", () => {
    $("message-input").value = "I'd like to use CT2 to design DNA for this protein.\n\n";
    autosize(); $("message-input").focus();
  });
  $("start-example").addEventListener("click", () => action("example"));
  $("start-chat").addEventListener("click", () => sendMessage("Hi! Can you help me think through codon optimization and potential synthesis concerns?"));
  $("upload-protein").addEventListener("click", () => $("protein-file").click());
  $("upload-image").addEventListener("click", () => $("image-file").click());
  $("image-file").addEventListener("change", (event) => {
    const files = Array.from(event.target.files || []); event.target.value = "";
    addImages(files);
  });
  $("protein-file").addEventListener("change", async (event) => {
    const file = event.target.files?.[0]; event.target.value = "";
    if (!file) return;
    if (file.size > 32000) { toast("Please upload a single protein sequence file smaller than 32 KB."); return; }
    try {
      const text = (await file.text()).trim();
      if (!text) { toast("That file is empty."); return; }
      $("message-input").value = "Please use CT2 to design DNA for this protein.\n\n" + text;
      autosize(); $("message-input").focus(); toast("Protein added. Review your message, then send it.");
    } catch { toast("That file could not be read. Try pasting the sequence instead."); }
  });
  $("sidebar-host").addEventListener("click", openHostDialog);
  $("composer-host").addEventListener("click", openHostDialog);
  $("host-search").addEventListener("input", () => {
    clearTimeout(ui.hostSearchTimer);
    ui.hostSearchTimer = setTimeout(() => searchHosts($("host-search").value.trim()), 250);
  });
  $("connection-details").addEventListener("click", () => { renderHealthDialog(); $("health-dialog").showModal(); });
  $("refresh-health").addEventListener("click", refreshHealth);
  $("open-settings").addEventListener("click", openSettings);
  $("setup-notice-button").addEventListener("click", openSettings);
  $("health-open-settings").addEventListener("click", openSettings);
  $("provider-select").addEventListener("change", () => { updateProviderFields(true); settingsStatus(""); });
  $("base-url-input").addEventListener("input", () => {
    $("api-key-input").value = "";
    updateProviderFields();
  });
  $("settings-form").addEventListener("submit", (event) => { event.preventDefault(); saveSettings(false); });
  $("test-settings").addEventListener("click", () => saveSettings(true));
  $("disconnect-provider").addEventListener("click", disconnectProvider);
  $("settings-dialog").addEventListener("close", () => { $("api-key-input").value = ""; });
  document.querySelectorAll(".close-dialog").forEach((button) => button.addEventListener("click", () => $(button.dataset.dialog).close()));
  document.querySelectorAll("dialog").forEach((dialog) => dialog.addEventListener("click", (event) => {
    if (event.target !== dialog) return;
    const bounds = dialog.getBoundingClientRect();
    if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
  }));
  $("mobile-menu").addEventListener("click", () => {
    const open = $("sidebar").classList.toggle("mobile-open"); $("mobile-menu").setAttribute("aria-expanded", String(open));
  });
  document.addEventListener("click", (event) => {
    if (!$("sidebar").contains(event.target) && !$("mobile-menu").contains(event.target)) {
      $("sidebar").classList.remove("mobile-open"); $("mobile-menu").setAttribute("aria-expanded", "false");
    }
  });
  $("messages").addEventListener("click", (event) => {
    const button = event.target.closest("[data-action]");
    if (!button || button.disabled) return;
    const kind = button.dataset.action;
    if (kind === "resend") {
      const message = (ui.state?.messages || []).find((item) => item.id === button.dataset.messageId && item.role === "user");
      resendMessage(message);
      return;
    }
    const design = findDesign(button.dataset.designId); if (!design) return;
    if (kind === "copy") copyDNA(design);
    else if (kind === "refine" || kind === "review") action(kind, design.id);
    else if (kind === "more-issues") {
      if (ui.expandedIssues.has(design.id)) ui.expandedIssues.delete(design.id); else ui.expandedIssues.add(design.id);
      renderMessages(true);
    } else if (kind === "region") {
      const index = Number(button.dataset.issueIndex);
      ui.selectedRegions.set(design.id, index);
      const card = button.closest(".design-card");
      const detail = card.querySelector(".sequence-details"); detail.open = true;
      renderSequence(card.querySelector(".sequence-display"), design);
      card.querySelectorAll(".concern-item").forEach((item) => item.classList.toggle("selected", item === button));
      detail.scrollIntoView({behavior: "smooth", block: "nearest"});
    }
  });
  $("dismiss-error").addEventListener("click", () => { ui.dismissedError = $("error-text").textContent; $("error-banner").hidden = true; });
  $("retry-connection").addEventListener("click", async () => { ui.dismissedError = ""; await pollState(); await refreshHealth(); });
  document.addEventListener("visibilitychange", () => { if (!document.hidden && ui.state?.busy) pollState(); });
  window.addEventListener("pagehide", () => { clearPendingImages(); clearRetryHistory(); });
  window.addEventListener("resize", () => {
    document.querySelectorAll(".sequence-display[data-sequence-id]").forEach((display) => {
      const design = findDesign(display.dataset.sequenceId); if (design) renderSequence(display, design);
    });
  });
  setInterval(updateJob, 1000);
  updateHostUI(); autosize();
  // Establish the session and verify its server before prompting for a provider.
  (async () => { await pollState(); await refreshHealth(); await loadSettings(true); })();
})();
