/* Leduc Hold'em rules, a line-for-line port of src/games.py (LeducState).
 * Cards 0..5 = J♠ J♥ Q♠ Q♥ K♠ K♥ (rank = card >> 1).  Actions: 0 fold, 1 call/check, 2 raise/bet.
 * Pure logic, no DOM: the same file runs in the browser demo and in Node for testing. */
(function (root) {
  "use strict";
  const RANKS = "JQK", BET = [2, 4], MAX_RAISES = 2;
  const FOLD = 0, CALL = 1, RAISE = 2;

  const rank = (c) => c >> 1;
  const clone = (s) => Object.assign({}, s, { priv: s.priv.slice(), contrib: s.contrib.slice() });
  const toCall = (s) => s.contrib[1 - s.player] - s.contrib[s.player];

  function newState(c0, c1) {
    return { stage: "play", priv: [c0, c1], board: null, pub: "", contrib: [1, 1],
             player: 0, raises: 0, acted: 0, rnd: 0, folder: -1 };
  }

  function legalActions(s) {
    const out = toCall(s) > 0 ? [FOLD, CALL] : [CALL];
    if (s.raises < MAX_RAISES) out.push(RAISE);
    return out;
  }

  function apply(s, a) {
    const n = clone(s), p = s.player, opp = 1 - p, tc = toCall(s);
    n.pub = s.pub + "fcr"[a];
    if (a === FOLD) { n.stage = "terminal"; n.folder = p; return n; }
    if (a === CALL) {
      n.contrib[p] = n.contrib[opp];
      n.acted = s.acted + 1;
      if (tc > 0 || n.acted >= 2) {                     // betting round is over
        n.player = 0; n.raises = 0; n.acted = 0;
        n.stage = s.rnd === 0 ? "board" : "terminal";
      } else {
        n.player = opp;
      }
      return n;
    }
    n.contrib[p] = n.contrib[opp] + BET[s.rnd];         // raise / bet
    n.raises = s.raises + 1; n.acted = s.acted + 1; n.player = opp;
    return n;
  }

  function dealBoard(s, card) {
    const n = clone(s);
    n.board = card; n.rnd = 1; n.stage = "play";
    n.pub = s.pub + "/" + RANKS[rank(card)];
    n.player = 0; n.raises = 0; n.acted = 0;
    return n;
  }

  const score = (card, board) => (rank(card) === rank(board) ? 10 + rank(card) : rank(card));

  /* payoffs [seat0, seat1] at a terminal state */
  function returns(s) {
    const c = s.contrib;
    if (s.folder >= 0) {
      const r = [0, 0];
      r[1 - s.folder] = c[s.folder]; r[s.folder] = -c[s.folder];
      return r;
    }
    const s0 = score(s.priv[0], s.board), s1 = score(s.priv[1], s.board);
    if (s0 > s1) return [c[1], -c[1]];
    if (s0 < s1) return [-c[0], c[0]];
    return [0, 0];
  }

  const infosetKey = (s, player) => RANKS[rank(s.priv[player])] + ":" + s.pub;

  function randomDeal(rng) {
    rng = rng || Math.random;
    const cards = [0, 1, 2, 3, 4, 5];
    for (let i = cards.length - 1; i > 0; i--) {         // Fisher-Yates shuffle
      const j = Math.floor(rng() * (i + 1));
      [cards[i], cards[j]] = [cards[j], cards[i]];
    }
    return [cards[0], cards[1], cards[2]];               // [seat0 card, seat1 card, board]
  }

  /* sample an action from probs (indexed by action id) restricted to the legal actions */
  function sampleAction(probs, legal, rng) {
    rng = rng || Math.random;
    let total = 0;
    for (const a of legal) total += probs[a];
    let u = rng() * total;
    for (const a of legal) { u -= probs[a]; if (u <= 0) return a; }
    return legal[legal.length - 1];
  }

  /* exact expected payoff of seat 0 when seat 0 plays policy p0 and seat 1 plays p1 (full enumeration) */
  function expectedValue(p0, p1) {
    const policies = [p0, p1];
    const missing = new Set();
    function rec(s) {
      if (s.stage === "terminal") return returns(s)[0];
      if (s.stage === "board") {
        const left = [0, 1, 2, 3, 4, 5].filter((c) => c !== s.priv[0] && c !== s.priv[1]);
        return left.reduce((t, c) => t + rec(dealBoard(s, c)), 0) / left.length;
      }
      const key = infosetKey(s, s.player), probs = policies[s.player][key];
      if (!probs) { missing.add(key); return 0; }
      return legalActions(s).reduce((t, a) => t + probs[a] * rec(apply(s, a)), 0);
    }
    let total = 0, n = 0;
    for (let c0 = 0; c0 < 6; c0++) for (let c1 = 0; c1 < 6; c1++) {
      if (c0 === c1) continue;
      total += rec(newState(c0, c1)); n++;
    }
    return { value: total / n, missing: Array.from(missing) };
  }

  const api = { RANKS, BET, FOLD, CALL, RAISE, rank, toCall, newState, legalActions, apply,
                dealBoard, returns, score, infosetKey, randomDeal, sampleAction, expectedValue };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.LeducEngine = api;
})(typeof window !== "undefined" ? window : globalThis);
