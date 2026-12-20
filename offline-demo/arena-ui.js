(() => {
  const $ = id => document.getElementById(id);
  const arena = globalThis.BluffArena;
  const wait = () => new Promise(resolve => setTimeout(resolve, 0));
  const integer = new Intl.NumberFormat('en');
  const decimal = new Intl.NumberFormat('en', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const sign = value => (value >= .005 ? '+' : '') + decimal.format(Math.abs(value) < .005 ? 0 : value);
  const count = value => integer.format(value);
  const baselines = {
    uniform: { label: 'Uniform random', kind: 'uniform' },
    passive: { label: 'Always check or call', kind: 'passive' },
  };
  const rules = {
    flop: '52 cards, two hole cards, a shared flop and one fixed bet. Flop CFR was trained on 250,000 sampled deals.',
    postflop: `52 cards, two hole cards and betting on the flop, turn and river. Postflop CFR trained on ${count(globalThis.BLUFFNET_POSTFLOP_POLICY.deals)} sampled deals.`,
    preflop: `Small blind 1, big blind 2, one capped preflop raise, then fixed bets of 2 / 4 / 4. Four-street CFR trained on ${count(globalThis.BLUFFNET_PREFLOP_POLICY.deals)} sampled deals.`,
  };
  const trainedPolicies = {
    flop: globalThis.BLUFFNET_FLOP_POLICY,
    postflop: globalThis.BLUFFNET_POSTFLOP_POLICY,
    preflop: globalThis.BLUFFNET_PREFLOP_POLICY,
  };
  const configInputs = ['arena-game', 'agent-a', 'agent-b', 'arena-count', 'arena-seed', 'arena-run'];
  let catalog;
  let latest = null;
  let cancelled = false;

  function updatePolicies() {
    const game = $('arena-game').value;
    const trained = trainedPolicies[game];
    const entries = [[trained.kind, trained], ...Object.entries(baselines)];
    catalog = Object.fromEntries(entries);
    $('arena-rule').textContent = rules[game];
    for (const [index, id] of ['agent-a', 'agent-b'].entries()) {
      $(id).replaceChildren(...entries.map(([key, policy]) => new Option(policy.label, key)));
      $(id).value = index === 0 ? trained.kind : 'uniform';
    }
  }

  function setRunning(running) {
    for (const id of configInputs) $(id).disabled = running;
    $('arena-cancel').hidden = !running;
    $('arena-progress').hidden = !running;
  }

  function render(result) {
    const { rows, stats, game, agentA, agentB, seed } = result;
    const gameLabel = { flop: 'Flop-only Hold’em', postflop: 'Flop to river', preflop: 'Four-street Hold’em with blinds' }[game];
    $('arena-matchup').textContent = `${gameLabel} · ${catalog[agentA].label} vs ${catalog[agentB].label} · ${count(stats.hands)} hands · seed ${seed}`;
    $('arena-rate').textContent = sign(stats.average * 100);
    $('arena-ci').textContent = `${sign(stats.low * 100)} to ${sign(stats.high * 100)}`;
    $('arena-reduction').textContent = stats.reduction === null ? '—' : `${sign(stats.reduction * 100)}%`;
    $('arena-reduction-note').textContent = stats.reduction === null
      ? 'Both seat scores had zero variance' : 'relative to independent deals';
    $('arena-seats').textContent = `Agent A by seat (chips per 100 hands) · Seat 1 ${sign(stats.first * 100)} · Seat 2 ${sign(stats.swapped * 100)}`;
    $('arena-interpretation').textContent = stats.low > 0 ? 'Agent A leads within this sample.'
      : stats.high < 0 ? 'Agent B leads within this sample.' : 'The interval includes zero. This sample does not establish a lead.';
    const table = $('arena-deals');
    table.replaceChildren();
    rows.slice(0, 5).forEach((row, index) => {
      const tr = table.insertRow();
      for (const value of [index + 1, row.seat1, row.seat2, row.board || '—', sign(row.first), sign(row.swapped), sign(row.score)]) {
        tr.insertCell().textContent = value;
      }
    });
    $('arena-empty').hidden = true;
    $('arena-result').hidden = false;
  }

  $('arena-form').addEventListener('submit', async event => {
    event.preventDefault();
    const seed = $('arena-seed').valueAsNumber;
    const total = $('arena-count').valueAsNumber;
    const game = $('arena-game').value;
    const agentA = $('agent-a').value;
    const agentB = $('agent-b').value;
    const pair = arena.matcher({ game, agentA: catalog[agentA], agentB: catalog[agentB], seed });
    const rows = [];
    cancelled = false;
    $('arena-progress').max = total;
    $('arena-progress').value = 0;
    setRunning(true);
    try {
      while (rows.length < total && !cancelled) {
        const chunkEnd = Math.min(total, rows.length + 250);
        while (rows.length < chunkEnd) rows.push(pair());
        $('arena-progress').value = rows.length;
        $('arena-status').textContent = `${count(rows.length)} of ${count(total)} pairs complete.`;
        await wait();
      }
      if (cancelled) {
        $('arena-status').textContent = 'Match cancelled.';
        return;
      }
      latest = { rows, stats: arena.summarize(rows), game, agentA, agentB, seed };
      render(latest);
      $('arena-status').textContent = `Completed ${count(total)} duplicate deals.`;
    } catch (error) {
      console.error('Arena match failed', error);
      $('arena-status').textContent = 'The match stopped before it completed. Please run it again.';
    } finally {
      setRunning(false);
    }
  });

  $('arena-game').addEventListener('change', updatePolicies);
  $('arena-cancel').addEventListener('click', () => { cancelled = true; });
  $('arena-csv').addEventListener('click', () => {
    if (!latest) return;
    const { rows, game, agentA, agentB, seed } = latest;
    const quote = value => `"${String(value).replaceAll('"', '""')}"`;
    const lines = ['game,seed,agent_a,agent_b,pair,seat_1_cards,seat_2_cards,predealt_board,a_seat_1,a_seat_2,paired_mean,first_leg_actions,second_leg_actions'];
    rows.forEach((row, index) => lines.push([game, seed, agentA, agentB, index + 1, row.seat1,
      row.seat2, row.board, row.first, row.swapped, row.score, row.firstTrace, row.swappedTrace].map(quote).join(',')));
    const url = URL.createObjectURL(new Blob([lines.join('\r\n')], { type: 'text/csv;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `bluffnet-${game}-seed-${seed}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  updatePolicies();
})();
