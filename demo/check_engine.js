/* Cross-check of engine.js + the embedded policies against the Python code.
 * Prints JSON {"CFR+ vs TAG": seat-averaged value for the first named agent, ..., "_missing": n}. */
const fs = require("fs"), path = require("path");
const E = require("./engine.js");
const data = JSON.parse(fs.readFileSync(path.join(__dirname, "policies.json"), "utf8"));
const P = data.policies;
const out = { _missing: 0 };
for (const pair of data.check_pairs) {
  const [a, b] = pair;
  const r1 = E.expectedValue(P[a], P[b]), r2 = E.expectedValue(P[b], P[a]);
  out[a + " vs " + b] = 0.5 * (r1.value - r2.value);
  out._missing += r1.missing.length + r2.missing.length;
}
console.log(JSON.stringify(out));
