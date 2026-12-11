"""Exercise the browser form with the same provider catalog served by the app."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

STUDIO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDIO))
from providers import provider_catalog


@unittest.skipUnless(shutil.which("node"), "Node.js is required for browser form checks")
class ProviderFormTests(unittest.TestCase):
    def test_changing_provider_or_endpoint_clears_typed_key(self):
        result = subprocess.run(
            [shutil.which("node"), "-", str(STUDIO / "web/app.js"), json.dumps(provider_catalog())],
            input=FORM_TEST, text=True, capture_output=True, timeout=15,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


FORM_TEST = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(process.argv[2], "utf8");
const catalog = JSON.parse(process.argv[3]);
const nodes = new Map();
function field(id) {
  if (!nodes.has(id)) nodes.set(id, {
    value: "", addEventListener(event, callback) { this[event] = callback; }
  });
  return nodes.get(id);
}
const document = {getElementById: field, addEventListener() {}, querySelectorAll() { return []; }};
const startup = source.indexOf("  setInterval(updateJob,");
assert.ok(startup > 0);
vm.runInNewContext(source.slice(0, startup) + "ui.settings = {providers: catalog}; })();",
  {document, window: {addEventListener() {}}, catalog});

const provider = field("provider-select");
const key = field("api-key-input");
const base = field("base-url-input");
for (const meta of catalog) {
  key.value = "test-only-credential";
  provider.value = meta.id;
  provider.change();
  assert.equal(key.value, "");
  assert.equal(key.required, meta.requires_key);
  assert.equal(base.value, meta.base_url);
  assert.equal(field("model-input").value, meta.default_model);
  assert.equal(field("base-url-field").hidden, !["lmstudio", "ollama", "compatible"].includes(meta.id));
}
provider.value = "lmstudio";
provider.change();
key.value = "test-only-local-token";
base.value = "http://localhost:1235/v1";
base.input();
assert.equal(key.value, "");
assert.equal(key.required, false);
assert.equal(field("provider-key-link").hidden, true);
"""
