"""
The trained restricted-Hold'em agent as a small, usable object.

    agent = HoldemAgent.load()                              # CFR agent trained by run_holdem.py
    agent.action_probs(hole=[51, 47], board=[0, 5, 9], history="ck/")   # -> {1: 0.62, 2: 0.38, ...}
    agent.act(hole, board, history)                         # samples an action

Cards are ints 0..51 (rank = card // 4 with 0 = deuce ... 12 = ace, suit = card % 4).  `history`
uses the betting-tree notation: f fold, c call, r raise (preflop), k check, b bet, '/' between
streets, e.g. "ck/kb" = preflop limp-check, then on the flop a check followed by a bet.
Actions: 0 fold, 1 call/check, 2 raise/bet.

  python src/holdem_agent.py export     # writes results/holdem/dcfr_policy.json for other front ends
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from holdem_abstraction import bucket_of, equity_mc, preflop_class      # noqa: E402
from holdem_cfr import BettingTree                                     # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "holdem"


class HoldemAgent:
    def __init__(self, table, edges, class_eq, rollouts=250, seed=None):
        self.tree = BettingTree()
        self.table, self.edges, self.class_eq = np.asarray(table), np.asarray(edges), np.asarray(class_eq)
        self.rollouts = rollouts
        self.rng = np.random.default_rng(seed)

    @classmethod
    def load(cls, name="dcfr", **kw):
        ab = np.load(OUT / "abstraction.npz")
        return cls(np.load(OUT / f"{name}.npy"), ab["edges"], ab["class_eq"], **kw)

    def equity(self, hole, board):
        """Strength estimate used for the bucket: preflop table lookup, else Monte Carlo equity."""
        if len(board) == 0:
            return float(self.class_eq[preflop_class(np.array([hole]))[0]])
        return float(equity_mc(np.array([hole], dtype=np.int8), np.array([board], dtype=np.int8),
                               self.rollouts, self.rng)[0])

    def action_probs(self, hole, board, history):
        street = history.count("/")
        assert len(board) == [0, 3, 4, 5][street], "board does not match the betting history"
        node = self.tree.by_key[f"{street}:{history}"]
        bucket = bucket_of(self.equity(hole, board), street, self.edges)
        return {int(a): float(self.table[node.idx, bucket, a]) for a in node.actions}

    def act(self, hole, board, history):
        probs = self.action_probs(hole, board, history)
        acts = list(probs)
        return acts[self.rng.choice(len(acts), p=np.array([probs[a] for a in acts]))]

    def export(self):
        """Plain-JSON policy for other front ends (browser, other languages)."""
        return {
            "game": "restricted heads-up Hold'em: blinds 1/2, one preflop raise to 4, one bet per street (2/4/4), "
                    "big blind acts first after the flop",
            "actions": {"0": "fold", "1": "call/check", "2": "raise/bet"},
            "cards": "int 0..51, rank = card // 4 (0 = deuce), suit = card % 4",
            "strength": "equity vs a random hand with random board completion, ties count half; "
                        f"preflop from the 169-class table, otherwise {self.rollouts} Monte Carlo rollouts",
            "preflop_class": "pairs: rank (0..12); suited: 13 + hi*(hi-1)/2 + lo; offsuit: 91 + hi*(hi-1)/2 + lo",
            "n_buckets": int(self.table.shape[1]),
            "bucket_edges": np.round(self.edges, 6).tolist(),        # per street; bucket = #edges <= equity
            "preflop_class_equity": np.round(self.class_eq, 6).tolist(),
            "nodes": {key: {"actions": list(node.actions),
                            "table": np.round(self.table[node.idx], 5).tolist()}   # [bucket][action 0..2]
                      for key, node in self.tree.by_key.items()},
        }


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "export":
        path = OUT / "dcfr_policy.json"
        path.write_text(json.dumps(HoldemAgent.load().export(), separators=(",", ":")))
        print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB)")
