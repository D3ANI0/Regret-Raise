(() => {
  const Poker = globalThis.Poker;
  const hold = globalThis.FlopHoldem;
  const data = globalThis.OfflineData;
  const streetNames = ['Preflop', 'Flop', 'Turn', 'River'];
  const actionIds = { fold: 0, check: 1, call: 1, raise: 2, bet: 2 };
  const historyLetters = { fold: 'f', check: 'k', call: 'c', raise: 'r', bet: 'b' };
  const baseline = {
    Random: (actions) => actions.map(() => 1 / actions.length),
    'Always-Call': (actions) => actions.map(a => Number(actionIds[a] === 1)),
    'Always-Raise': (actions) => actions.map(a => Number(a === actions.at(-1))),
    TAG: (actions, bucket) => actions.map(a => Number(actionIds[a] ===
      (bucket >= Math.ceil(0.6 * data.buckets) && actionIds[actions.at(-1)] === 2 ? 2 :
        actions[0] === 'fold' && bucket < Math.ceil(0.3 * data.buckets) ? 0 : 1))),
  };
  const agents = [...Object.keys(data.tables), ...Object.keys(baseline)];
  function deal(random = Math.random) {
    return { ...hold.dealWithBlinds(random), archiveHistory: '' };
  }
  function apply(hand, action) {
    const oldStreet = hand.street;
    Poker.play(hand, action);
    hand.archiveHistory += historyLetters[action] + (hand.street !== oldStreet ? '/' : '');
  }
  function key(hand) {
    return (hand.street + 1) + ':' + hand.archiveHistory;
  }
  function tree(hand = deal(() => 0)) {
    if (hand.finished) return {
      payoff: hand.showdown ? null : Poker.payoff(hand, 0),
      stake: hand.paid[0],
    };
    const actions = Poker.legal(hand);
    return { seat: hand.player, street: hand.street + 1, key: key(hand), actions,
      children: actions.map(action => {
        const next = { ...hand, paid: hand.paid.slice() };
        apply(next, action);
        return tree(next);
      }) };
  }
  function preflopClass(hole) {
    const [hi, lo] = hole.map(card => card >> 2).sort((a, b) => b - a);
    if (hi === lo) return hi;
    return (hole[0] % 4 === hole[1] % 4 ? 13 : 91) + hi * (hi - 1) / 2 + lo;
  }
  function equity(hole, board, random = Math.random) {
    if (!board.length) return data.preflop[preflopClass(hole)];
    const known = new Set([...hole, ...board]);
    const unseen = Array.from({ length: 52 }, (_, i) => i).filter(card => !known.has(card));
    const drawCount = 7 - board.length;
    let wins = 0;
    for (let i = 0; i < 250; i++) {
      for (let j = 0; j < drawCount; j++) {
        const k = j + Math.floor(random() * (unseen.length - j));
        [unseen[j], unseen[k]] = [unseen[k], unseen[j]];
      }
      const runout = [...board, ...unseen.slice(2, drawCount)];
      const a = hold.sortable(hold.score([...hole, ...runout]));
      const b = hold.sortable(hold.score([...unseen.slice(0, 2), ...runout]));
      wins += a === b ? 0.5 : Number(a > b);
    }
    return Math.fround(wins / 250);
  }
  function weights(name, stateKey, actions, bucket) {
    const table = data.tables[name];
    if (!table) return baseline[name](actions, bucket);
    const row = table[stateKey][bucket];
    const legal = actions.map(action => row[actionIds[action]]);
    const total = legal.reduce((sum, p) => sum + p, 0);
    return legal.map(p => p / total);
  }
  function bot(hand, name, cache, random = Math.random) {
    const street = hand.street + 1;
    if (cache[street] === undefined && (data.tables[name] || name === 'TAG')) {
      const strength = equity(hand.cards[hand.player], hold.visibleBoard(hand), random);
      cache[street] = data.edges[street].filter(edge => edge <= strength).length;
    }
    const actions = Poker.legal(hand);
    const probs = weights(name, key(hand), actions, cache[street] ?? 0);
    let draw = random();
    const picked = probs.findIndex(p => (draw -= p) < 0);
    return { actions, probs, action: actions[picked < 0 ? actions.length - 1 : picked] };
  }
  const root = tree();
  function prepare(node, names) {
    if (!node.children) return node;
    return { ...node, offset: node.seat * 4 + node.street,
      rows: Array.from({ length: data.buckets }, (_, b) => weights(names[node.seat], node.key, node.actions, b)),
      children: node.children.map(child => prepare(child, names)) };
  }
  function expected(node, pool, dealOffset, outcome) {
    if (!node.children) return node.payoff ?? outcome * node.stake;
    const row = node.rows[pool[dealOffset + node.offset]];
    let total = 0;
    for (let i = 0; i < row.length; i++) {
      if (row[i]) total += row[i] * expected(node.children[i], pool, dealOffset, outcome);
    }
    return total;
  }
  async function match(hero, villain, pool, progress = () => {}, yieldControl = () => Promise.resolve()) {
    const first = prepare(root, [hero, villain]);
    const second = prepare(root, [villain, hero]);
    const count = pool.length / 9;
    let sx = 0, sy = 0, sd = 0, xx = 0, yy = 0, dd = 0;
    for (let i = 0; i < count; i++) {
      const offset = i * 9;
      const outcome = pool[offset + 8] - 1;
      const x = expected(first, pool, offset, outcome);
      const y = -expected(second, pool, offset, outcome);
      const d = (x + y) / 2;
      sx += x; sy += y; sd += d; xx += x * x; yy += y * y; dd += d * d;
      if ((i + 1) % 2000 === 0) {
        progress((i + 1) / count);
        await yieldControl();
      }
    }
    const v = Math.max(0, (dd - sd * sd / count) / (count - 1));
    const independent = Math.max(0, (xx + yy - (sx * sx + sy * sy) / count) / (4 * (count - 1)));
    return { count, chips: sd / count, ci: 1.96 * Math.sqrt(v / count), reduction: independent ? 1 - v / independent : null };
  }
  globalThis.OfflinePoker = { agents, streetNames, deal, apply, key, root, equity, bot, match };
})();
