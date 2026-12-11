"""Exercise the browser's real resend handlers without a live model or browser."""
from pathlib import Path
import shutil
import subprocess
import unittest


NODE = shutil.which("node")
APP_JS = Path(__file__).resolve().parents[1] / "web" / "app.js"


@unittest.skipUnless(NODE, "Node.js is required for the browser resend regression checks")
class MessageRetryTests(unittest.TestCase):
    def test_browser_resend_contract(self):
        result = subprocess.run(
            [NODE, "-", str(APP_JS)], input=NODE_TESTS, text=True,
            capture_output=True, timeout=30, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("resend regression checks passed", result.stdout)


NODE_TESTS = r'''
"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(process.argv[2], "utf8");
const bootstrap = source.indexOf('  $("composer-form").addEventListener');
assert.ok(bootstrap > 0, "Locate browser listener bootstrap without executing network startup");
const nodes = new Map();
const node = () => ({value: "", textContent: "", hidden: false, disabled: false,
  dataset: {}, style: {}, childNodes: [], options: [], scrollHeight: 0,
  classList: {add() {}, remove() {}, toggle() {}},
  append() {}, replaceChildren() {}, setAttribute() {}, querySelectorAll() { return []; },
  focus() {}, close() {}, showModal() {}, addEventListener() {}});
const document = {getElementById(id) { if (!nodes.has(id)) nodes.set(id, node()); return nodes.get(id); }};
const context = {console, document, AbortController, setTimeout() { return 0; }, clearTimeout() {},
  requestAnimationFrame(fn) { fn(); }, FileReader: {LOADING: 1},
  errors: [], settingsOpened: 0};
vm.createContext(context);
vm.runInContext(source.slice(0, bootstrap) + `
  const realApi = api;
  const realRenderConnection = renderConnection;
  renderHealthDialog = () => {};
  updateHostUI = renderMessages = updateOverview = resetOverview = updateJob =
    setControlStates = scrollToBottom = autosize = renderPendingImages =
    renderConnection = fillSettings = renderCT2Setup = schedulePoll = () => {};
  refreshHealth = loadSettings = async () => {};
  showError = (value) => { if (value) globalThis.errors.push(value); };
  openSettings = () => { globalThis.settingsOpened++; };
  toast = (value) => { globalThis.errors.push(value); };
  settingsStatus = () => {};
  settingsBusy = (value) => { ui.settingsBusy = value; };
  globalThis.h = {ui, buildResendPayload, rememberMessageRequest, clearRetryHistory,
    resendMessage, sendMessage, action, disconnectProvider, acceptSnapshot,
    clientVersion: CLIENT_VERSION, restoreApi() { api = realApi; },
    renderConnection: realRenderConnection, setApi(impl) { api = impl; }};
})();`, context, {filename: "app.js"});
const h = context.h;
const plain = value => JSON.parse(JSON.stringify(value));
const message = (id, text, attachments = []) => ({id, role: "user", text, attachments});
const image = (name = "warning.png", bytes = "AQID") => ({name, mime_type: "image/png", data_base64: bytes});
const metadata = attachment => ({name: attachment.name, mime_type: attachment.mime_type,
  size_bytes: Buffer.from(attachment.data_base64, "base64").length});
const snapshot = (messages, extra = {}) => ({session_id: "session-a", messages, busy: false,
  host: {name: "Current host", id: 8}, ...extra});
const reset = () => {
  h.clearRetryHistory(); h.ui.sending = false; h.ui.settingsBusy = false;
  h.ui.readingImages = false; h.ui.pendingImages = []; h.ui.state = snapshot([]);
  h.ui.currentConversationId = "session-a"; h.ui.preferredHost = {name: "Current host", id: 8};
  h.ui.settings = {connection: {configured: true}}; h.ui.health = {version: h.clientVersion, ct2: {ready: true}};
  h.ui.imageReaders.clear(); context.errors.length = 0;
  document.getElementById("message-input").value = "Unsent composer draft";
};

(async () => {
  reset();
  let prematurePosts = 0;
  h.setApi(async () => { prematurePosts++; });
  for (const health of [null, {version: "0.2.3"}, {}]) {
    h.ui.health = health;
    await h.sendMessage("hello");
    await h.resendMessage(message("a", "hello"));
    await h.action("new_chat");
  }
  assert.equal(prematurePosts, 0, "No request may start before a compatible health result");
  h.ui.health = {version: "0.2.3"};
  h.renderConnection();
  assert.equal(document.getElementById("version-notice").hidden, false);
  assert.ok(document.getElementById("version-details").textContent.includes(h.clientVersion));
  assert.match(document.getElementById("version-details").textContent, /0\.2\.3.*Ctrl\+C/);
  assert.equal(document.getElementById("connection-label").textContent, "Version mismatch");
  assert.equal(document.getElementById("setup-notice").hidden, true);
  reset(); h.restoreApi();
  const traffic = [];
  context.fetch = async (path, options) => {
    traffic.push([path, options.method || "GET"]);
    return {ok: true, text: async () => JSON.stringify({version: "0.2.3"})};
  };
  await h.sendMessage("open tab, replaced server");
  assert.deepEqual(traffic, [["/api/health", "GET"]], "A downgraded server receives no message body");
  assert.equal(document.getElementById("message-input").value, "Unsent composer draft");
  reset();
  const text = "Please explain this.\n\nKeep this exact spacing.";
  assert.deepEqual(plain(h.buildResendPayload(message("text", text), undefined, "Current host")),
    {text, host_query: "Current host"});
  const attached = image();
  const pictured = message("pictured", "Resolve the warnings", [metadata(attached)]);
  const cached = {attachments: [attached], sizeBytes: 3};
  assert.deepEqual(plain(h.buildResendPayload(pictured, cached, "Current host")),
    {text: pictured.text, attachments: [attached], host_query: "Current host"});
  assert.throws(() => h.buildResendPayload(pictured, undefined, "Current host"), /attach|screenshot|image/i);
  assert.throws(() => h.buildResendPayload(pictured, {attachments: [image("different.png")], sizeBytes: 3}, "Current host"), /attach|screenshot|image/i);
  assert.deepEqual(plain(h.buildResendPayload(message("text", text), cached, "Current host")),
    {text, host_query: "Current host"}, "A text message never acquires an unrelated cached image");
  assert.deepEqual(plain(h.buildResendPayload(message("chat-only", text), undefined, "")), {text});
  assert.throws(() => h.buildResendPayload({role: "assistant", text}, undefined, ""), /message/i);

  h.rememberMessageRequest(snapshot([message("previous", "Previous"), pictured]),
    {text: pictured.text, attachments: [attached]});
  assert.ok(h.ui.retryRequests.has("pictured"));
  assert.equal(h.ui.retryRequests.has("previous"), false);
  assert.equal(h.ui.retryImageBytes, 3);
  h.rememberMessageRequest(snapshot([message("unrelated", "Different message", pictured.attachments)]),
    {text: pictured.text, attachments: [attached]});
  assert.equal(h.ui.retryRequests.has("unrelated"), false,
    "A mismatched response must not attach old image bytes to another user's message");
  const imageOnly = message("image-only", "Describe the attached screenshots without changing DNA.", pictured.attachments);
  h.rememberMessageRequest(snapshot([imageOnly]), {text: "", attachments: [attached]});
  assert.ok(h.ui.retryRequests.has("image-only"), "The server's image-only prompt remains repeatable");
  assert.deepEqual(plain(h.buildResendPayload(imageOnly, h.ui.retryRequests.get("image-only"), "")),
    {text: imageOnly.text, attachments: [attached]});
  h.clearRetryHistory();
  assert.equal(h.ui.retryRequests.size, 0); assert.equal(h.ui.retryImageBytes, 0);

  reset();
  let calls = [];
  h.ui.pendingImages = [{...attached, size: 3}];
  h.setApi(async (path, options) => {
    calls.push({path, body: JSON.parse(options.body)});
    return snapshot([pictured]);
  });
  await h.sendMessage(pictured.text);
  assert.equal(calls.length, 1); assert.equal(calls[0].path, "/api/message");
  assert.deepEqual(calls[0].body.attachments, [attached]);
  assert.ok(h.ui.retryRequests.has("pictured"), "An accepted send remembers images under the server message ID");
  assert.equal(h.ui.pendingImages.length, 0); assert.equal(h.ui.sending, false);

  document.getElementById("message-input").value = "Do not replace my draft";
  const pending = image("draft.png"); h.ui.pendingImages = [{...pending, size: 3}];
  h.ui.preferredHost = {name: "Newly selected host", id: 9};
  h.setApi(async (path, options) => {
    calls.push({path, body: JSON.parse(options.body)});
    return snapshot([pictured, message("again", pictured.text, pictured.attachments)]);
  });
  await h.resendMessage(pictured);
  assert.equal(calls.length, 2);
  assert.deepEqual(calls[1].body, {text: pictured.text, attachments: [attached], host_query: "Newly selected host"});
  assert.equal(document.getElementById("message-input").value, "Do not replace my draft");
  assert.equal(h.ui.pendingImages[0].name, "draft.png");
  assert.ok(h.ui.retryRequests.has("again"), "The appended message can itself be retried");
  assert.equal(h.ui.state.messages.length, 2, "Resend appends and does not roll back history");

  h.ui.state.busy = true; await h.resendMessage(pictured);
  assert.equal(calls.length, 2, "No duplicate request while the model is working");
  h.ui.state.busy = false; h.ui.sending = true; await h.resendMessage(pictured);
  assert.equal(calls.length, 2); h.ui.sending = false;
  h.clearRetryHistory(); await h.resendMessage(pictured);
  assert.equal(calls.length, 2, "Missing screenshots must not silently become a text-only retry");
  assert.match(context.errors.at(-1), /attach|screenshot|image/i);

  h.setApi(async () => { throw new Error("Deliberate offline failure"); });
  await h.resendMessage(message("plain", "Try again"));
  assert.equal(h.ui.sending, false); assert.match(context.errors.at(-1), /offline failure/);
  assert.equal(document.getElementById("message-input").value, "Do not replace my draft");

  for (const operation of ["send", "resend"]) {
    for (const lifecycle of ["clear", "session_change"]) {
      reset();
      h.ui.pendingImages = [{...attached, size: 3}];
      h.rememberMessageRequest(snapshot([pictured]), {text: pictured.text, attachments: [attached]});
      let completeRequest;
      h.setApi(() => new Promise(resolve => { completeRequest = resolve; }));
      const request = operation === "send" ? h.sendMessage(pictured.text) : h.resendMessage(pictured);
      assert.equal(h.ui.sending, true);
      if (lifecycle === "clear") h.clearRetryHistory();
      completeRequest(snapshot([pictured, message("late-response", pictured.text, pictured.attachments)],
        lifecycle === "session_change" ? {session_id: "different-session"} : {}));
      await request;
      assert.equal(h.ui.retryRequests.size, 0,
        `${operation}/${lifecycle}: a late response must not restore cleared or cross-session image bytes`);
      assert.equal(h.ui.retryImageBytes, 0);
      assert.equal(h.ui.sending, false);
    }
  }

  reset();
  const encoded = Buffer.alloc(5 * 1024 * 1024).toString("base64");
  for (let index = 0; index < 5; index++) {
    const pictures = [image(`a${index}.png`, encoded), image(`b${index}.png`, encoded)];
    const current = message(`large${index}`, `Large ${index}`, pictures.map(metadata));
    h.rememberMessageRequest(snapshot([current]), {text: current.text, attachments: pictures});
  }
  assert.ok(h.ui.retryImageBytes <= 40 * 1024 * 1024, "Image history has a bounded memory budget");
  assert.equal(h.ui.retryRequests.has("large0"), false, "Oldest image set is evicted first");
  assert.ok(h.ui.retryRequests.has("large4"));

  reset();
  const seed = () => h.rememberMessageRequest(snapshot([pictured]), {text: pictured.text, attachments: [attached]});
  seed(); h.setApi(async () => snapshot([])); await h.action("new_chat");
  assert.equal(h.ui.retryRequests.size, 0, "New conversation clears raw image history");
  seed(); h.acceptSnapshot(snapshot([], {session_id: "session-b"}));
  assert.equal(h.ui.retryRequests.size, 0, "A changed browser session cannot reuse another session's images");
  reset(); seed(); h.setApi(async () => ({connection: {configured: false}}));
  await h.disconnectProvider();
  assert.equal(h.ui.retryRequests.size, 0, "Disconnect clears raw image history");
  assert.equal(h.ui.retryImageBytes, 0);
  console.log("resend regression checks passed");
})().catch(error => { console.error(error); process.exitCode = 1; });
'''


if __name__ == "__main__":
    unittest.main()
