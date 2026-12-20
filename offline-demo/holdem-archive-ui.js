(() => {
  const $ = id => document.getElementById(id);
  const { OfflinePoker: archive, OfflineData: data } = globalThis;
  const record = data.holdem;
  const signed = n => (n > 0 ? '+' : '') + n.toFixed(2);
  const percent = n => (100 * n).toFixed(1) + '%';
  for (const [id, initial] of [['archive-hero', 'DCFR'], ['archive-villain', 'Random']]) {
    $(id).replaceChildren(...archive.agents.map(agent => new Option(agent, agent)));
    $(id).value = initial;
  }
  function table(id, headings, entries) {
    const target = $(id);
    const row = target.createTHead().insertRow();
    for (const heading of headings) {
      const cell = document.createElement('th');
      cell.scope = 'col';
      cell.textContent = heading;
      row.append(cell);
    }
    const body = target.createTBody();
    for (const entry of entries) {
      const row = body.insertRow();
      for (const value of entry) row.insertCell().textContent = value;
    }
  }
  table('archive-recorded', ['Hero', 'Opponent', 'BB/100 ± 95% CI', 'Variance reduction'],
    record.matches.map(m => [m.hero, m.villain, `${signed(m.bb100)} ± ${m.ci95_bb100.toFixed(2)}`,
      percent(m.variance_reduction)]));
  const agents = Object.keys(record.matrix);
  table('archive-matrix', ['Hero', ...agents], agents.map(hero =>
    [hero, ...agents.map(villain => signed(record.matrix[hero][villain] * 50))]));
  const chips = n => n.toFixed(4);
  table('archive-response', ['Agent', 'Training chips/hand', 'Held-out chips/hand', 'Cross-fit chips/hand'],
    Object.entries(record.exploitability).map(([agent, row]) =>
      [agent, chips(row.train_in_sample), chips(row.heldout_in_sample), row.cross_fit.map(chips).join(' / ')]));

  let pool;
  $('archive-form').addEventListener('submit', async event => {
    event.preventDefault();
    if ($('archive-run').disabled) return;
    const controls = ['archive-hero', 'archive-villain', 'archive-run'].map($);
    const [hero, villain] = controls.map(control => control.value);
    for (const control of controls) control.disabled = true;
    const status = $('archive-status');
    const progress = $('archive-progress');
    progress.hidden = false;
    progress.value = 0;
    status.textContent = `Evaluating ${hero} vs ${villain}…`;
    const pause = () => new Promise(resolve => setTimeout(resolve, 0));
    try {
      await pause();
      pool ??= Uint8Array.from(atob(data.pool), char => char.charCodeAt(0));
      const result = await archive.match(hero, villain, pool, fraction => { progress.value = fraction; }, pause);
      const reduction = result.reduction === null ? '' : ` · ${percent(result.reduction)} variance reduction`;
      status.textContent = `${hero} vs ${villain} · ${signed(result.chips * 50)} ± ${(result.ci * 50).toFixed(2)} BB/100 (95% CI) · ${result.count.toLocaleString()} pairs${reduction}`;
    } catch (error) {
      console.error(error);
      status.textContent = 'The match stopped before it completed. Please run it again.';
    } finally {
      progress.hidden = true;
      for (const control of controls) control.disabled = false;
    }
  });
})();
