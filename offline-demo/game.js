(() => {
  const ranks = 'JQK';
  const rank = (card, kuhn) => kuhn ? card : Math.floor(card / 2);

  function deal(kuhn, random = Math.random) {
    const deck = Array.from({ length: kuhn ? 3 : 6 }, (_, i) => i);
    for (let i = deck.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [deck[i], deck[j]] = [deck[j], deck[i]];
    }
    return newHand({ kuhn, cards: deck.slice(0, 2), nextBoard: deck[2] });
  }

  function newHand(cards) {
    return {
      board: null,
      history: '', player: 0, street: 0, raises: 0, acted: 0,
      paid: [1, 1], winner: null, finished: false, showdown: false,
      ...cards,
    };
  }

  const singleBet = hand => hand.kuhn || Boolean(hand.flop);
  const toCall = hand => hand.paid[1 - hand.player] - hand.paid[hand.player];
  const betSize = hand => hand.flop ? (hand.street <= 0 ? 2 : 4) : hand.kuhn ? 1 : [2, 4][hand.street];
  function legal(hand) {
    if (hand.finished) return [];
    const facing = toCall(hand) > 0;
    const actions = facing ? ['fold', 'call'] : ['check'];
    if (hand.raises < (singleBet(hand) ? 1 : 2)) actions.push(facing || hand.street < 0 ? 'raise' : 'bet');
    return actions;
  }

  function actionIndex(hand, action) {
    return singleBet(hand) ? Number(!['check', 'fold'].includes(action))
      : ['fold', 'call', 'raise'].indexOf({ check: 'call', bet: 'raise' }[action] || action);
  }

  function key(hand) {
    const card = ranks[rank(hand.cards[hand.player], hand.kuhn)];
    return `${hand.player}|${card}${hand.kuhn ? '' : ':'}${hand.history}`;
  }

  function showdown(hand) {
    const board = hand.board === null ? -1 : rank(hand.board, false);
    const scores = hand.streetScores?.[hand.street] ?? hand.scores ?? hand.cards.map(card => {
      const value = rank(card, hand.kuhn);
      return value === board ? 10 + value : value;
    });
    hand.winner = scores[0] === scores[1] ? null : Number(scores[1] > scores[0]);
    hand.showdown = true;
    hand.finished = true;
  }

  function play(hand, action) {
    if (!legal(hand).includes(action)) throw new Error('Illegal poker action');
    if (hand.street < 0) {
      playPreflop(hand, action);
      return;
    }
    const player = hand.player;
    const facing = toCall(hand) > 0;
    const index = actionIndex(hand, action);
    hand.history += (singleBet(hand) ? 'pb' : 'fcr')[index];
    hand.acted++;
    if (action === 'fold') {
      hand.winner = 1 - player;
      hand.finished = true;
    } else if (action === 'bet' || action === 'raise') {
      hand.paid[player] = hand.paid[1 - player] + betSize(hand);
      hand.raises++;
      hand.player = 1 - player;
    } else {
      hand.paid[player] = hand.paid[1 - player];
      if (facing || hand.acted >= 2) {
        const lastStreet = hand.runout ? 2 : hand.kuhn || hand.flop ? 0 : 1;
        if (hand.street === lastStreet) {
          showdown(hand);
        } else {
          hand.street++;
          hand.history += '/';
          if (!hand.runout) {
            hand.board = hand.nextBoard;
            hand.history += ranks[rank(hand.board, false)];
          }
          hand.player = hand.blinds ? 1 : 0;
          hand.raises = hand.acted = 0;
        }
      } else {
        hand.player = 1 - player;
      }
    }
  }

  function playPreflop(hand, action) {
    const seat = hand.player;
    const opponent = 1 - seat;
    hand.history += { fold: 'f', call: 'c', raise: 'r', check: 'x' }[action];
    if (action === 'fold') {
      hand.winner = opponent;
      hand.finished = true;
      return;
    }
    if (action === 'raise') {
      hand.paid[seat] = hand.paid[opponent] + betSize(hand);
      hand.raises = 1;
      hand.player = opponent;
      return;
    }
    hand.paid[seat] = hand.paid[opponent];
    // Completing the small blind gives the big blind a check-or-raise option.
    if (seat === 0 && hand.raises === 0) {
      hand.player = 1;
      return;
    }
    hand.history += '/';
    hand.street = 0;
    hand.player = 1;
    hand.raises = hand.acted = 0;
  }

  function distribution(hand, policy) {
    const info = key(hand);
    const row = policy.rows[info];
    if (!row) throw new Error(`Missing policy row ${info}`);
    return legal(hand).map(action => [action, row[actionIndex(hand, action)]]);
  }

  function payoff(hand, seat) {
    if (!hand.finished) throw new Error('A payoff requires a completed hand');
    if (hand.winner === null) return 0;
    return hand.winner === seat ? hand.paid[1 - seat] : -hand.paid[seat];
  }

  const api = { ranks, rank, deal, newHand, toCall, betSize, legal, key, play, distribution, payoff };
  if (typeof module === 'object') module.exports = api;
  else globalThis.Poker = api;
})();
