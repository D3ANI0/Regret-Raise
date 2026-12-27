// Compare every pair of policies embedded in the actual offline coach.
// The first two inline scripts contain the game engine and policy data.
const fs = require('node:fs');
const vm = require('node:vm');
const html = fs.readFileSync(process.argv[2], 'utf8');
const scripts = Array.from(html.matchAll(/<script>([\s\S]*?)<\/script>/gi), m => m[1]);
const engine = scripts.find(s => s.includes('function expectedValue('));
const data = scripts.find(s => s.includes('const DATA ='));
if (!engine || !data) throw new Error('Missing Leduc engine or policy data');
const {expectedValue, policies} = vm.runInNewContext(
  engine + '\n' + data + '\n;({expectedValue: LeducEngine.expectedValue, policies: DATA.policies})',
  {}, {timeout: 5000}
);
const names = Object.keys(policies);
const results = {_missing: 0};
for (let i = 0; i < names.length; i++) {
  for (const b of names.slice(i + 1)) {
    const a = names[i];
    const forward = expectedValue(policies[a], policies[b]);
    const reverse = expectedValue(policies[b], policies[a]);
    results._missing += forward.missing.length + reverse.missing.length;
    results[a + ' vs ' + b] = (forward.value - reverse.value) / 2;
  }
}
console.log(JSON.stringify(results));
