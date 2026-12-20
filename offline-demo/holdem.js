// Restricted heads-up Hold’em with at most one fixed bet per street.
(() => {
  const poker = typeof module === 'object' ? require('./game') : globalThis.Poker;
  const value = card => 2 + Math.floor(card / 4);
  const suits = '♠♥♦♣';
  const ranks = '23456789TJQKA';
  const formatCard = card => ranks[value(card) - 2] + suits[card % 4];
  function straightHigh(ordered) {
    let run = 1;
    for (let i = 1; i < ordered.length; i++) {
      run = ordered[i - 1] - ordered[i] === 1 ? run + 1 : 1;
      if (run === 5) return ordered[i - 4];
    }
    return ordered[0] === 14 && [2, 3, 4, 5].every(rank => ordered.includes(rank)) ? 5 : 0;
  }

  // Evaluate the best five-card hand from five to seven cards.
  function score(cards) {
    const counts = Array(15).fill(0);
    const suited = [[], [], [], []];
    for (const card of cards) {
      const rank = value(card);
      counts[rank]++;
      suited[card % 4].push(rank);
    }
    const ordered = [];
    const singles = [];
    const pairs = [];
    const trips = [];
    let quads = 0;
    for (let rank = 14; rank >= 2; rank--) {
      if (!counts[rank]) continue;
      ordered.push(rank);
      if (counts[rank] === 4) quads = rank;
      else [singles, pairs, trips][counts[rank] - 1].push(rank);
    }
    const flush = suited.find(ranks => ranks.length >= 5)?.sort((a, b) => b - a);
    const straightFlush = flush && straightHigh(flush);
    if (straightFlush) return [8, straightFlush];
    if (quads) return [7, quads, ordered.find(rank => rank !== quads)];
    const housePair = Math.max(trips[1] ?? 0, pairs[0] ?? 0);
    if (trips.length && housePair) return [6, trips[0], housePair];
    if (flush) return [5, ...flush.slice(0, 5)];
    const straight = straightHigh(ordered);
    if (straight) return [4, straight];
    if (trips.length) return [3, trips[0], ...singles.slice(0, 2)];
    if (pairs.length >= 2) return [2, pairs[0], pairs[1], Math.max(pairs[2] ?? 0, singles[0] ?? 0)];
    if (pairs.length) return [1, pairs[0], ...singles.slice(0, 3)];
    return [0, ...ordered.slice(0, 5)];
  }

  // Base 15 packs the category and up to five tiebreaks into a sortable integer.
  function sortable(parts) {
    let encoded = parts[0];
    for (let i = 1; i <= 5; i++) encoded = encoded * 15 + (parts[i] ?? 0);
    return encoded;
  }

  const bucket = hand => hand[0] * 15 + hand[1];

  function deal(random = Math.random, full = false) {
    const drawCount = full ? 9 : 7;
    const deck = Array.from({ length: 52 }, (_, i) => i);
    for (let i = 0; i < drawCount; i++) {
      const j = i + Math.floor(random() * (52 - i));
      [deck[i], deck[j]] = [deck[j], deck[i]];
    }
    const cards = [deck.slice(0, 2), deck.slice(2, 4)];
    const flop = deck.slice(4, 7);
    const parts = cards.map(hole => score([...hole, ...flop]));
    const hand = poker.newHand({ cards, flop, scores: parts.map(sortable), buckets: parts.map(bucket) });
    if (full) {
      hand.runout = deck.slice(4, 9);
      const streets = [parts, ...[4, 5].map(size => cards.map(hole => score([...hole, ...hand.runout.slice(0, size)])))];
      hand.streetScores = streets.map(pair => pair.map(sortable));
      hand.streetBuckets = streets.map(pair => pair.map(bucket));
    }
    return hand;
  }

  function dealWithBlinds(random = Math.random) {
    const hand = deal(random, true);
    hand.street = -1;
    hand.blinds = true;
    hand.paid = [1, 2];
    return hand;
  }

  const visibleBoard = hand => hand.street < 0 ? [] : hand.runout ? hand.runout.slice(0, hand.street + 3) : hand.flop;
  function startingClass(cards) {
    const [high, low] = cards.map(value).sort((a, b) => b - a);
    const suit = high === low ? '' : cards[0] % 4 === cards[1] % 4 ? 's' : 'o';
    return ranks[high - 2] + ranks[low - 2] + suit;
  }
  function key(hand) {
    const strength = hand.street < 0 ? startingClass(hand.cards[hand.player])
      : (hand.streetBuckets?.[hand.street] ?? hand.buckets)[hand.player];
    return `${hand.player}|${strength}:${hand.history}`;
  }
  const api = { score, sortable, deal, dealWithBlinds, key, formatCard, visibleBoard };
  if (typeof module === 'object') module.exports = api;
  else globalThis.FlopHoldem = api;
})();
