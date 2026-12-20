(() => {
  const node = typeof module === 'object';
  const poker = node ? require('./game') : globalThis.Poker;
  const holdem = node ? require('./holdem') : globalThis.FlopHoldem;

  function random(seed) {
    let state = seed >>> 0;
    return () => {
      state = (state + 0x6d2b79f5) >>> 0;
      let x = Math.imul(state ^ (state >>> 15), state | 1);
      x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
  }

  function choose(mix, draw) {
    let remaining = draw * mix.reduce((sum, [, p]) => sum + p, 0);
    for (const [action, probability] of mix) {
      remaining -= probability;
      if (remaining < 0) return action;
    }
    return mix.findLast(([, probability]) => probability > 0)[0];
  }

  function distribution(hand, policy) {
    const actions = poker.legal(hand);
    if (policy.kind === 'uniform') return actions.map(action => [action, 1 / actions.length]);
    if (policy.kind === 'passive') return actions.map(action => [action, Number(action === 'call' || action === 'check')]);
    if (policy.kind === 'preflop-cfr') {
      const row = policy.rows[holdem.key(hand)];
      return actions.map((action, i) => [action, row?.[i] ?? 1 / actions.length]);
    }
    if (policy.kind === 'flop-cfr' || policy.kind === 'postflop-cfr') {
      const p = policy.rows[holdem.key(hand)] ?? .5;
      return [[actions[0], 1 - p], [actions[1], p]];
    }
    return poker.distribution(hand, policy);
  }

  function playLeg(deal, players, rng) {
    const hand = { ...deal, paid: [...deal.paid] };
    const trace = [];
    while (!hand.finished) {
      const player = hand.player;
      const action = choose(distribution(hand, players[player]), rng());
      const street = hand.flop ? `${['Preflop', 'Flop', 'Turn', 'River'][hand.street + 1]} · ` : '';
      trace.push(`${street}${player + 1} ${action}`);
      poker.play(hand, action);
    }
    return { score: poker.payoff(hand, 0), trace: trace.join('; ') };
  }

  function formatDeal(deal) {
    const view = deal.flop ? holdem.formatCard : card =>
      poker.ranks[poker.rank(card, deal.kuhn)] + (deal.kuhn ? '' : card % 2 ? '♥' : '♠');
    return {
      seat1: [deal.cards[0]].flat().map(view).join(' '),
      seat2: [deal.cards[1]].flat().map(view).join(' '),
      board: deal.flop ? (deal.runout ?? deal.flop).map(view).join(' ') : deal.kuhn ? '' : view(deal.nextBoard),
    };
  }

  function matcher({ game, agentA, agentB, seed }) {
    if (!['kuhn', 'leduc', 'flop', 'postflop', 'preflop'].includes(game)) throw new Error('Unknown arena game');
    const chance = random(seed);
    const firstActions = random(seed ^ 0x2eb78481);
    const secondActions = random(seed ^ 0xa57f2c13);
    return () => {
      const deal = game === 'preflop' ? holdem.dealWithBlinds(chance)
        : game === 'flop' || game === 'postflop' ? holdem.deal(chance, game === 'postflop')
        : poker.deal(game === 'kuhn', chance);
      const first = playLeg(deal, [agentA, agentB], firstActions);
      const second = playLeg(deal, [agentB, agentA], secondActions);
      // Convert the second leg's Seat 1 payoff to Agent A's perspective.
      const swapped = -second.score;
      return { ...formatDeal(deal), first: first.score, swapped,
        score: (first.score + swapped) / 2, firstTrace: first.trace, swappedTrace: second.trace };
    };
  }

  const mean = values => values.reduce((sum, value) => sum + value, 0) / values.length;
  function summarize(rows) {
    if (rows.length < 2) throw new Error('At least two duplicate deals are required');
    const first = mean(rows.map(row => row.first));
    const swapped = mean(rows.map(row => row.swapped));
    const average = (first + swapped) / 2;
    let pairSS = 0;
    let marginalSS = 0;
    let products = 0;
    for (const row of rows) {
      const x = row.first - first;
      const y = row.swapped - swapped;
      pairSS += (row.score - average) ** 2;
      marginalSS += x ** 2 + y ** 2;
      products += x * y;
    }
    const count = rows.length;
    const pairedVariance = pairSS / (count - 1);
    const independentVariance = marginalSS / (4 * (count - 1));
    const interval = 1.96 * Math.sqrt(pairedVariance / count);
    return { count, hands: count * 2, average, first, swapped,
      low: average - interval, high: average + interval,
      pairedVariance, independentVariance, covariance: products / (count - 1),
      reduction: independentVariance > 0 ? 1 - pairedVariance / independentVariance : null };
  }

  const api = { random, distribution, playLeg, matcher, summarize };
  if (node) module.exports = api;
  else globalThis.BluffArena = api;
})();
