const $ = id => document.getElementById(id);
const poker = window.Poker;
const holdem = window.FlopHoldem;
const archive = window.OfflinePoker;
const archivePolicies = Object.fromEntries((archive?.agents ?? []).map(agent => [
  `holdem_archive_${agent}`, { agent, label: `${agent} · archive`, kind: 'archive-holdem', week: 5 },
]));
const policies = { ...window.BLUFFNET_POLICIES,
  ...(window.BLUFFNET_PREFLOP_POLICY ? { w4_preflop_cfr: { ...window.BLUFFNET_PREFLOP_POLICY, week: 4 } } : {}),
  w4_postflop_cfr: { ...window.BLUFFNET_POSTFLOP_POLICY, week: 4 },
  w4_flop_cfr: { ...window.BLUFFNET_FLOP_POLICY, week: 4 },
  ...archivePolicies,
};
const buttons = [...document.querySelectorAll('[data-action]')];
const number = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 2 });
const epsilon = value => value < 0.001 ? value.toExponential(2) : value.toFixed(3);
const capitalize = word => word[0].toUpperCase() + word.slice(1);
const streetNames = ['Flop', 'Turn', 'River'];
let hand;
let policy;
let handNumber = 0;
let human = 0;
let timer;
let trace = [];
let decisions = [];
let lensSelection = null;
let archiveBuckets;

function name(player) {
  return player === human ? 'You' : 'Regret & Raise';
}

function cardParts(card) {
  if (hand.flop) {
    const [rank, suit] = holdem.formatCard(card);
    return { rank, suit, red: '♥♦'.includes(suit) };
  }
  const rank = poker.ranks[poker.rank(card, hand.kuhn)];
  const red = !hand.kuhn && card % 2 === 1;
  return { rank, red, suit: hand.kuhn ? '' : red ? '♥' : '♠' };
}

function cardFace(card) {
  const { rank, suit } = cardParts(card);
  return rank + suit;
}

function renderCard(id, card, label) {
  const element = $(id);
  const { rank, red, suit } = card === null ? { rank: '?', red: false, suit: '' } : cardParts(card);
  const rankName = { T: 'ten', J: 'jack', Q: 'queen', K: 'king', A: 'ace' }[rank] ?? rank;
  const suitName = { '♥': 'hearts', '♦': 'diamonds', '♠': 'spades', '♣': 'clubs' }[suit];
  const face = suit ? `${rankName} of ${suitName}` : rankName;
  element.classList.toggle('face-down', card === null);
  element.classList.toggle('red-suit', red);
  element.classList.toggle('rank-only', !suit && card !== null);
  element.setAttribute('aria-label', `${label}: ${face || 'face down'}`);
  element.querySelector('.card-rank').textContent = rank;
  element.querySelector('.card-suit').textContent = suit;
}

function renderCards(ids, cards, label) {
  ids.forEach((id, index) => {
    $(id).hidden = index >= cards.length;
    if (index < cards.length) renderCard(id, cards[index], `${label} ${index + 1}`);
  });
}

function record(actor, message) {
  $('trace').querySelector('.empty-trace')?.remove();
  trace.push({ actor, message });
  const row = document.createElement('div');
  row.className = 'trace-row';
  const who = document.createElement('span');
  who.textContent = actor.toUpperCase();
  const what = document.createElement('strong');
  what.textContent = message;
  row.append(who, what);
  $('trace').append(row);
  $('trace-count').textContent = `${trace.length} events`;
}

function result() {
  if (hand.winner === null) return 'Split pot at showdown.';
  const net = hand.paid[1 - hand.winner];
  return hand.winner === human ? `You win ${net} chips net.` : `Regret & Raise wins ${net} chips net.`;
}

function streetName() {
  if (hand.flop) return hand.street < 0 ? 'Preflop' : streetNames[hand.street];
  return hand.kuhn ? 'Kuhn' : hand.street ? 'Flop' : 'Pre-flop';
}

function renderLens(yourTurn, legal, due) {
  const picker = $('lens-picker');
  const select = $('lens-decision');
  picker.hidden = !hand.finished || decisions.length < 2;
  select.replaceChildren();
  let decision;
  if (!hand.finished) {
    $('lens-title').textContent = yourTurn ? 'Your decision' : 'Regret & Raise’s turn';
    const options = legal.map(capitalize).join(' / ');
    $('lens-copy').textContent = yourTurn
      ? `${due ? `${due} chips to call. ` : ''}Available: ${options}. Regret & Raise’s action probabilities unlock when the hand ends.`
      : 'Regret & Raise is choosing an action. Its probabilities unlock when the hand ends.';
  } else if (decisions.length) {
    const index = lensSelection ?? decisions.length - 1;
    decision = decisions[index];
    if (!picker.hidden) {
      select.replaceChildren(...decisions.map((entry, i) =>
        new Option(`${i + 1}. ${entry.street} · ${capitalize(entry.action)}`, String(i))));
      select.value = String(index);
    }
    $('lens-title').textContent = `${decision.street} · Regret & Raise chose ${capitalize(decision.action)}`;
    $('lens-copy').textContent = `${capitalize(decision.action)} was sampled from this mix. Information set ${decision.key}.`;
  } else {
    $('lens-title').textContent = 'No opponent decision';
    $('lens-copy').textContent = 'Regret & Raise did not act in this hand.';
  }
  const groups = [['fold'], ['call', 'check'], ['raise', 'bet']];
  for (const group of groups) {
    const id = group[0];
    const entry = decision?.distribution.find(([action]) => group.includes(action));
    const percent = entry ? Math.round(100 * entry[1]) : 0;
    $(id + '-label').textContent = entry ? capitalize(entry[0]) : group.map(capitalize).join(' / ');
    $(id + '-prob').textContent = entry ? percent + '%' : '—';
    $(id + '-bar').style.width = percent + '%';
    $(id + '-prob').closest('.prob-row').classList.toggle('sampled', Boolean(entry && entry[0] === decision.action));
  }
}

function render() {
  const pot = hand.paid[0] + hand.paid[1];
  const yourTurn = !hand.finished && hand.player === human;
  const legal = yourTurn ? poker.legal(hand) : [];
  const due = yourTurn ? poker.toCall(hand) : 0;
  $('playing-table').dataset.state = hand.finished ? 'finished' : yourTurn ? 'your-turn' : 'waiting';
  $('action-label').textContent = hand.finished ? 'HAND RESULT' : yourTurn ? 'YOUR TURN' : 'OPPONENT’S TURN';
  $('pot').textContent = $('pot-top').textContent = pot;
  $('street-label').textContent = hand.finished ? 'HAND COMPLETE'
    : hand.runout ? `${streetName().toUpperCase()} · ROUND ${hand.street + (hand.blinds ? 2 : 1)} OF ${hand.blinds ? 4 : 3}`
    : hand.flop ? 'FLOP · ONE ROUND' : hand.kuhn ? 'KUHN · ONE ROUND' : hand.street ? 'FLOP · ROUND 2' : 'PRE-FLOP · ROUND 1';
  const hole = [hand.cards[human]].flat();
  const opponent = hand.finished ? [hand.cards[1 - human]].flat() : hole.map(() => null);
  renderCards(['hole-card', 'hole-card-2'], hole, 'Your private card');
  renderCards(['bot-card', 'bot-card-2'], opponent, 'Regret & Raise’s private card');
  $('board').hidden = hand.kuhn;
  const board = hand.flop ? holdem.visibleBoard(hand) : [hand.board];
  if (hand.runout) board.push(...Array(5 - board.length).fill(null));
  renderCards(['board-card', 'board-card-2', 'board-card-3', 'board-card-4', 'board-card-5'], board, 'Public card');
  const role = seat => hand.blinds ? (seat === 0 ? 'SB' : 'BB') : `Seat ${seat + 1}`;
  $('user-stack').textContent = `${role(human)} · ${hand.paid[human]} committed`;
  $('bot-stack').textContent = `${role(1 - human)} · ${hand.paid[1 - human]} committed`;
  $('bot-thinking').textContent = hand.finished ? 'DONE' : yourTurn ? 'WAITING' : 'ACTING';
  $('prompt').textContent = hand.finished ? result() : yourTurn
    ? (due ? `${due} ${due === 1 ? 'chip' : 'chips'} to call.` : `Your action. ${legal.map(capitalize).join(' or ')}.`)
    : 'Regret & Raise is choosing an action.';
  $('new-hand').disabled = !hand.finished;
  $('mode').disabled = !hand.finished && trace.length > 0;
  const labels = { fold: 'fold', call: due ? 'call' : 'check', raise: due || hand.street < 0 ? 'raise' : 'bet' };
  for (const button of buttons) {
    const action = labels[button.dataset.action];
    const cost = action === 'call' ? due : ['bet', 'raise'].includes(action) ? due + poker.betSize(hand) : 0;
    button.textContent = capitalize(action) + (cost ? ` · ${cost}` : '');
    button.disabled = !legal.includes(action);
    button.dataset.move = action;
  }
  renderLens(yourTurn, legal, due);
}

function apply(action) {
  const actor = hand.player;
  const before = hand.paid[actor];
  const board = hand.board;
  const street = hand.street;
  if (policy.agent) archive.apply(hand, action);
  else poker.play(hand, action);
  const cost = hand.paid[actor] - before;
  record(name(actor), capitalize(action) + (cost ? ` · ${cost} chips` : ''));
  if (board !== hand.board) record('Dealer', `Board ${cardFace(hand.board)}`);
  if (hand.runout && street !== hand.street) {
    const revealed = holdem.visibleBoard(hand);
    const newCards = street < 0 ? revealed : revealed.slice(-1);
    record('Dealer', `${streetName()} ${newCards.map(cardFace).join(' ')}`);
  }
  if (hand.finished) record('Result', result());
  render();
  queueBot();
}

function queueBot() {
  clearTimeout(timer);
  if (hand.finished || hand.player === human) return;
  timer = setTimeout(() => {
    if (policy.agent) {
      const pick = archive.bot(hand, policy.agent, archiveBuckets);
      decisions.push({ key: archive.key(hand), street: streetName(), action: pick.action,
        distribution: pick.actions.map((action, index) => [action, pick.probs[index]]) });
      apply(pick.action);
      return;
    }
    const mix = window.BluffArena.distribution(hand, policy);
    const total = mix.reduce((sum, [, probability]) => sum + probability, 0);
    let ticket = Math.random() * total;
    const action = (mix.find(([, probability]) => (ticket -= probability) < 0)
      || mix.findLast(([, probability]) => probability > 0))[0];
    decisions.push({ key: hand.flop ? holdem.key(hand) : poker.key(hand), street: streetName(), action, distribution: mix });
    apply(action);
  }, 375);
}

function start(rotate = true) {
  clearTimeout(timer);
  policy = policies[$('mode').value];
  if (rotate) human = handNumber++ % 2;
  hand = policy.agent ? archive.deal() : policy.kind === 'preflop-cfr' ? holdem.dealWithBlinds()
    : policy.week === 4 ? holdem.deal(Math.random, policy.kind === 'postflop-cfr') : poker.deal(policy.week === 1);
  $('playing-table').dataset.game = hand.runout ? 'postflop' : hand.flop ? 'flop' : hand.kuhn ? 'kuhn' : 'leduc';
  trace = [];
  decisions = [];
  archiveBuckets = [];
  lensSelection = null;
  $('trace').replaceChildren();
  const empty = document.createElement('p');
  empty.className = 'empty-trace';
  empty.textContent = 'Actions will appear here as the hand plays out.';
  $('trace').append(empty);
  $('trace-count').textContent = '0 events';
  $('hand-id').textContent = '#' + String(handNumber).padStart(3, '0');
  $('game-type').textContent = hand.runout ? 'RESTRICTED HOLD’EM' : hand.flop ? 'FLOP HOLD’EM' : hand.kuhn ? 'KUHN POKER' : 'LEDUC HOLD’EM';
  $('deck-rule').textContent = hand.flop ? '52 cards' : hand.kuhn ? 'J Q K' : 'J Q K × 2';
  $('bets-rule').textContent = hand.blinds ? 'Raise to 4 · 2 / 4 / 4 after flop'
    : hand.runout ? '2 / 4 / 4 chips' : hand.flop ? '2 chips · one round' : hand.kuhn ? '1 chip · one round' : '2 / 4 chips';
  $('raise-rule').textContent = hand.blinds ? 'One preflop raise'
    : hand.flop || hand.kuhn ? 'One bet per round' : 'Two bets/raises per round';
  $('forced-bets').textContent = hand.blinds ? '1 SB / 2 BB' : '1-chip ante each';
  $('policy-name').textContent = policy.label;
  document.querySelector('.mini-chart').hidden = Boolean(hand.flop);
  if (policy.agent) {
    const trained = Boolean(window.OfflineData.tables[policy.agent]);
    $('policy-note').textContent = trained
      ? 'Trained archive policy · 10 equity buckets per street'
      : 'Rule-based benchmark opponent from the archive';
    $('policy-expl').textContent = '—';
    $('policy-nodes').textContent = '—';
  } else if (hand.flop) {
    $('policy-note').textContent = `Week 4 · seed ${policy.seed} · ${number.format(policy.deals)} training deals`;
    $('policy-expl').textContent = 'Not measured';
    $('policy-nodes').textContent = '—';
  } else {
    updateResearch();
  }
  render();
  queueBot();
}

function updateResearch() {
  $('policy-note').textContent = `Week ${policy.week} · seed ${policy.seed} · ${number.format(policy.iterations)} iterations`;
  $('policy-expl').textContent = epsilon(policy.exploitability);
  $('policy-nodes').textContent = policy.nodes === null ? '—' : number.format(policy.nodes);
  const log = policy.reported;
  const max = Math.max(...log.map(point => Math.log10(point.expl)));
  const min = Math.min(...log.map(point => Math.log10(point.expl)));
  const coordinates = log.map(point => {
    const x = 260 * (point.iter - log[0].iter) / (log.at(-1).iter - log[0].iter || 1);
    const y = 8 + 58 * (max - Math.log10(point.expl)) / (max - min || 1);
    return `${x.toFixed(2)} ${y.toFixed(2)}`;
  });
  const line = 'M' + coordinates.join(' L');
  $('chart-line').setAttribute('d', line);
  $('chart-area').setAttribute('d', line + ' V76 H0 Z');
  $('eps-value').textContent = epsilon(log.at(-1).expl);
  $('last-iteration').textContent = log.at(-1).iter.toLocaleString();
}

const sections = ['Week 1 · Kuhn', 'Week 2 · Tabular Leduc', 'Week 3 · Deep CFR Leduc',
  'Restricted Hold’em · browser benchmarks', 'Restricted Hold’em · research archive'];
for (const [index, label] of sections.entries()) {
  const group = document.createElement('optgroup');
  group.label = label;
  const runs = Object.entries(policies).filter(([, entry]) => entry.week === index + 1);
  for (const [id, entry] of runs) {
    group.append(new Option(entry.agent ? entry.label : `${entry.label} (seed ${entry.seed})`, id));
  }
  if (runs.length) $('mode').append(group);
}
$('mode').addEventListener('change', () => start(Boolean(hand?.finished)));
$('new-hand').addEventListener('click', () => start());
$('lens-decision').addEventListener('change', event => {
  lensSelection = Number(event.target.value);
  renderLens(false, [], 0);
});
buttons.forEach(button => button.addEventListener('click', () => {
  if (hand.player === human && !button.disabled) apply(button.dataset.move);
}));
if ($('mode').options.length) {
  $('mode').value = policies.w3_deepcfr_s0 ? 'w3_deepcfr_s0' : $('mode').options[0].value;
  start();
} else {
  $('prompt').textContent = 'The trained policy bundle is missing.';
}
