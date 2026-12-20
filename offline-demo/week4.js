// Browser port of the supplied Leduc duplicate-deal evaluator.
(() => {
  const node = typeof module === 'object';
  const poker = node ? require('./game') : globalThis.Poker;

  // Python random.Random for the Arena's unsigned 32-bit integer seeds.
  function pythonRandom(seed) {
    const state = new Uint32Array(624);
    state[0] = 19650218;
    for (let i = 1; i < state.length; i++) {
      state[i] = Math.imul(1812433253, state[i - 1] ^ (state[i - 1] >>> 30)) + i;
    }
    let cursor = 1;
    function mixSeed(multiplier, rounds, extra) {
      for (let i = 0; i < rounds; i++) {
        const prev = state[cursor - 1];
        state[cursor] = (state[cursor] ^ Math.imul(prev ^ (prev >>> 30), multiplier)) + extra(cursor);
        if (++cursor === state.length) {
          state[0] = state[state.length - 1];
          cursor = 1;
        }
      }
    }
    mixSeed(1664525, 624, () => seed);
    mixSeed(1566083941, 623, index => -index);
    state[0] = 0x80000000;
    cursor = state.length;

    function uint32() {
      if (cursor === state.length) {
        for (let i = 0; i < state.length; i++) {
          const pair = (state[i] & 0x80000000) | (state[(i + 1) % 624] & 0x7fffffff);
          state[i] = state[(i + 397) % 624] ^ (pair >>> 1) ^ ((pair & 1) ? 0x9908b0df : 0);
        }
        cursor = 0;
      }
      let value = state[cursor++];
      value ^= value >>> 11;
      value ^= (value << 7) & 0x9d2c5680;
      value ^= (value << 15) & 0xefc60000;
      return (value ^ (value >>> 18)) >>> 0;
    }
    function random() {
      return ((uint32() >>> 5) * 67108864 + (uint32() >>> 6)) / 9007199254740992;
    }
    function below(limit) {
      const shift = Math.clz32(limit);
      let index;
      do index = uint32() >>> shift; while (index >= limit);
      return index;
    }
    function deal() {
      const pool = [0, 1, 2, 3, 4, 5];
      return Array.from({ length: 3 }, (_, i) => {
        const j = below(pool.length - i);
        const card = pool[j];
        pool[j] = pool[pool.length - 1 - i];
        return card;
      });
    }
    return { random, deal };
  }

  const policyAction = { check: 'check/call', call: 'check/call', bet: 'bet/raise', raise: 'bet/raise', fold: 'fold' };
  function playLeg(agents, [first, second, board], rng) {
    const hand = poker.newHand({ kuhn: false, cards: [first, second], nextBoard: board });
    const trace = [];
    while (!hand.finished) {
      const row = agents[hand.player][poker.key(hand)];
      const actions = poker.legal(hand);
      const weights = actions.map(action => row[policyAction[action]]);
      const target = rng.random() * weights.reduce((sum, weight) => sum + weight, 0);
      let total = 0;
      const index = weights.findIndex(weight => (total += weight) > target);
      const action = actions[index < 0 ? actions.length - 1 : index];
      trace.push(`Seat ${hand.player + 1} ${action}`);
      poker.play(hand, action);
    }
    return { value: poker.payoff(hand, 0), trace: trace.join('; ') };
  }

  function matcher({ hero, villain, seed }) {
    const rng = pythonRandom(seed);
    return () => {
      const cards = rng.deal();
      const a = playLeg([hero, villain], cards, rng);
      const b = playLeg([villain, hero], cards, rng);
      return { cards, first: a.value, swapped: -b.value, firstTrace: a.trace, swappedTrace: b.trace };
    };
  }

  function summarize(rows) {
    const n = rows.length;
    if (n < 2) throw new Error('At least two duplicate deals are needed');
    const first = rows.reduce((sum, row) => sum + row.first, 0) / n;
    const swapped = rows.reduce((sum, row) => sum + row.swapped, 0) / n;
    let firstSS = 0;
    let swappedSS = 0;
    let pairSS = 0;
    let products = 0;
    for (const row of rows) {
      const x = row.first - first;
      const y = row.swapped - swapped;
      firstSS += x * x;
      swappedSS += y * y;
      pairSS += ((x + y) / 2) ** 2;
      products += x * y;
    }
    const sd = Math.sqrt(pairSS / (n - 1));
    return {
      mean: (first + swapped) / 2,
      ci95: 1.96 * sd / Math.sqrt(n),
      std_per_pair: sd,
      variance_reduction: firstSS + swappedSS ? 1 - 4 * pairSS / (firstSS + swappedSS) : null,
      corr_XY: firstSS && swappedSS ? products / Math.sqrt(firstSS * swappedSS) : null,
      num_deals: n,
    };
  }

  const api = { matcher, summarize };
  if (node) module.exports = api;
  else globalThis.BluffWeek4 = api;
})();
