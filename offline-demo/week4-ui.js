(() => {
  const $ = id => document.getElementById(id);
  const { tournament, policies } = globalThis.BLUFFNET_WEEK4;
  const engine = globalThis.BluffWeek4;
  const names = Object.keys(policies);
  const controls = ['arena-preset', 'agent-a', 'agent-b', 'arena-count', 'arena-seed', 'arena-run'];
  const signed = value => `${value > 0 ? '+' : ''}${value.toFixed(4)}`;
  const percent = value => value === null ? '—' : `${(100 * value).toFixed(1)}%`;
  const count = value => value.toLocaleString('en');
  const card = id => `${'JQK'[Math.floor(id / 2)]}${id % 2 ? '♥' : '♠'}`;
  const wait = () => new Promise(resolve => setTimeout(resolve, 0));
  let latest;
  let cancelled;

  function row(container, values) {
    const tr = container.appendChild(document.createElement('tr'));
    for (const value of values) tr.insertCell().textContent = value;
    return tr;
  }

  function loadPreset(index) {
    const match = tournament.matches[index];
    if (!match) return;
    $('agent-a').value = match.hero;
    $('agent-b').value = match.villain;
    $('arena-count').value = match.num_deals;
    $('arena-seed').value = match.seed;
  }

  function renderRecorded() {
    const { matches, num_deals: pairs } = tournament;
    const sorted = matches.map(match => match.variance_reduction).sort((a, b) => a - b);
    const within = matches.filter(match => Math.abs(match.mean - match.exact) <= match.ci95).length;
    const median = (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.ceil((sorted.length - 1) / 2)]) / 2;
    $('arena-tournament-summary').textContent = `${count(pairs * 2)} hands per matchup. The paired intervals covered the exact value in ${within} of ${matches.length} matches. Median variance reduction: ${percent(median)}.`;
    for (const match of matches) {
      row($('arena-recorded'), [match.hero, match.villain, `${signed(match.mean)} ± ${match.ci95.toFixed(4)}`,
        signed(match.exact), percent(match.variance_reduction), match.seed]);
    }
    const matrix = $('arena-matrix');
    const header = matrix.createTHead().insertRow();
    for (const title of ['Hero', 'Exploitability', ...names]) {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = title;
      header.append(th);
    }
    const body = matrix.createTBody();
    for (const hero of names) {
      row(body, [hero, tournament.exploitability[hero].toPrecision(3),
        ...names.map(villain => signed(tournament.exact[hero][villain]))]);
    }
  }

  function setRunning(running) {
    controls.forEach(id => { $(id).disabled = running; });
    $('arena-cancel').hidden = !running;
    $('arena-progress').hidden = !running;
  }

  function render({ rows, stats, hero, villain, seed }) {
    const exact = tournament.exact[hero][villain];
    $('arena-matchup').textContent = `${hero} vs ${villain} · ${count(rows.length * 2)} hands · seed ${seed}`;
    $('arena-rate').textContent = signed(stats.mean);
    $('arena-ci').textContent = `chips/hand · 95% CI ${signed(stats.mean - stats.ci95)} to ${signed(stats.mean + stats.ci95)}`;
    $('arena-exact').textContent = signed(exact);
    $('arena-reduction').textContent = percent(stats.variance_reduction);
    $('arena-interpretation').textContent = Math.abs(stats.mean - exact) <= stats.ci95 + 1e-12
      ? 'The exact value falls inside the sampled confidence interval.'
      : 'The exact value falls outside the sampled confidence interval.';
    const corr = stats.corr_XY;
    $('arena-diagnostics').textContent = `Pair standard deviation: ${stats.std_per_pair.toFixed(3)} chips · Seat-payoff correlation: ${corr === null ? '—' : corr.toFixed(3)}`;
    $('arena-deals').replaceChildren();
    rows.slice(0, 5).forEach((deal, i) => row($('arena-deals'),
      [i + 1, ...deal.cards.map(card), deal.first, deal.swapped, (deal.first + deal.swapped) / 2]));
    $('arena-empty').hidden = true;
    $('arena-result').hidden = false;
  }

  $('arena-form').addEventListener('submit', async event => {
    event.preventDefault();
    if ($('arena-run').disabled || !event.currentTarget.checkValidity()) return;
    const hero = $('agent-a').value;
    const villain = $('agent-b').value;
    const total = $('arena-count').valueAsNumber;
    const seed = $('arena-seed').valueAsNumber;
    const pair = engine.matcher({ hero: policies[hero], villain: policies[villain], seed });
    const rows = [];
    cancelled = false;
    $('arena-progress').max = total;
    $('arena-progress').value = 0;
    setRunning(true);
    try {
      while (rows.length < total && !cancelled) {
        const target = Math.min(total, rows.length + 250);
        while (rows.length < target) rows.push(pair());
        $('arena-progress').value = rows.length;
        $('arena-status').textContent = `${count(rows.length)} of ${count(total)} pairs complete.`;
        await wait();
      }
      if (cancelled) {
        $('arena-status').textContent = 'Match cancelled.';
        return;
      }
      latest = { rows, stats: engine.summarize(rows), hero, villain, seed };
      render(latest);
      $('arena-status').textContent = `Completed ${count(total)} duplicate deals.`;
    } catch (error) {
      console.error('Week 4 match failed', error);
      $('arena-status').textContent = 'The match could not finish.';
    } finally {
      setRunning(false);
    }
  });

  for (const id of ['agent-a', 'agent-b']) {
    $(id).replaceChildren(...names.map(name => new Option(name, name)));
  }
  $('arena-preset').replaceChildren(new Option('Custom matchup', ''), ...tournament.matches.map((match, i) =>
    new Option(`${match.hero} vs ${match.villain} · seed ${match.seed}`, String(i))));
  $('arena-preset').value = '0';
  loadPreset(0);
  $('arena-preset').addEventListener('change', event => loadPreset(event.target.value));
  for (const id of ['agent-a', 'agent-b', 'arena-count', 'arena-seed']) {
    $(id).addEventListener('input', () => { $('arena-preset').value = ''; });
  }
  $('arena-cancel').addEventListener('click', () => { cancelled = true; });
  $('arena-csv').addEventListener('click', () => {
    if (!latest) return;
    const { rows, hero, villain, seed } = latest;
    const quote = value => `"${String(value).replaceAll('"', '""')}"`;
    const lines = ['pair,hero,opponent,seed,seat_1_card,seat_2_card,predealt_board,hero_seat_1,hero_seat_2,pair_mean,first_leg_actions,second_leg_actions'];
    rows.forEach((deal, i) => lines.push([i + 1, hero, villain, seed, ...deal.cards.map(card), deal.first, deal.swapped,
      (deal.first + deal.swapped) / 2, deal.firstTrace, deal.swappedTrace].map(quote).join(',')));
    const url = URL.createObjectURL(new Blob([lines.join('\r\n')], { type: 'text/csv;charset=utf-8' }));
    const link = document.createElement('a');
    link.href = url;
    link.download = `bluffnet-week4-seed-${seed}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });
  renderRecorded();
})();
