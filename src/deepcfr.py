"""
Deep CFR (Brown et al., 2019) on the game/tree interface from Weeks 1-2.

  * one advantage network per player, trained (from scratch or warm-started) every
    iteration on a reservoir buffer of sampled instantaneous regrets, weight t (eq. 20)
  * one strategy network trained on a reservoir buffer of the opponent's sampled
    strategies, weight t (eq. 21); this is the deployed policy
  * external-sampling traversals (same sampling scheme as mccfr.py)

Information sets are fed to the networks as hand-built feature vectors (own card,
public card, betting history, player), NOT as table indices, so the networks must
generalise across information sets, which is the whole point of Deep CFR.
Because each traversal needs the current strategies of both networks and they do not
change during a traversal phase, the strategies for *all* information sets are computed
in one batched forward pass per phase and looked up during traversal.
"""
import random
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from games import RANKS
from tree import exploitability

torch.set_num_threads(1)
N_ACTIONS = {"kuhn": 2, "leduc": 3}
PAYOFF_SCALE = 10.0                      # regret targets are divided by this


# ----------------------------------------------------------------------------
# features
# ----------------------------------------------------------------------------
def _featurize_kuhn(player, key):
    card = RANKS.index(key[0])
    hist = key[1:]
    x = np.zeros(3 + 2 + 3 * 2, dtype=np.float32)
    x[card] = 1.0
    x[3 + player] = 1.0
    for pos, ch in enumerate(hist):
        x[5 + 2 * pos + "pb".index(ch)] = 1.0
    return x


_LEDUC_TOKENS = "crf/"
_LEDUC_MAXLEN = 10


def _featurize_leduc(player, key):
    card = RANKS.index(key[0])
    pub = key.split(":", 1)[1]
    x = np.zeros(3 + 3 + 2 + _LEDUC_MAXLEN * len(_LEDUC_TOKENS), dtype=np.float32)
    x[card] = 1.0
    x[6 + player] = 1.0
    pos, i = 0, 0
    while i < len(pub):
        ch = pub[i]
        if ch == "/":
            x[3 + RANKS.index(pub[i + 1])] = 1.0          # public card
            tok = "/"
            i += 1
        else:
            tok = ch
        x[8 + pos * len(_LEDUC_TOKENS) + _LEDUC_TOKENS.index(tok)] = 1.0
        pos += 1
        i += 1
    return x


FEATURIZERS = {"kuhn": _featurize_kuhn, "leduc": _featurize_leduc}


def build_tables(tree, game_name):
    """Feature matrix X[n_infosets, d] and legal-action mask M[n_infosets, A]."""
    A = N_ACTIONS[game_name]
    feat = FEATURIZERS[game_name]
    X = np.stack([feat(p, k) for (p, k) in tree.info_keys])
    M = np.zeros((tree.n_infosets, A), dtype=np.float32)
    for i, acts in enumerate(tree.info_actions):
        M[i, list(acts)] = 1.0
    flat_action = np.concatenate([np.array(a) for a in tree.info_actions])
    return torch.from_numpy(X), torch.from_numpy(M), flat_action


# ----------------------------------------------------------------------------
# reservoir buffer (eq. 22): uniform sample of an unbounded stream
# ----------------------------------------------------------------------------
class Reservoir:
    def __init__(self, capacity, n_act, rng):
        self.cap, self.rng = capacity, rng
        self.info = np.zeros(capacity, dtype=np.int32)
        self.t = np.zeros(capacity, dtype=np.int32)
        self.tgt = np.zeros((capacity, n_act), dtype=np.float32)
        self.size = 0
        self.seen = 0

    def add(self, info, t, vec):
        self.seen += 1
        if self.size < self.cap:
            i = self.size
            self.size += 1
        else:
            i = self.rng.randrange(self.seen)
            if i >= self.cap:
                return
        self.info[i], self.t[i], self.tgt[i] = info, t, vec


# ----------------------------------------------------------------------------
# networks
# ----------------------------------------------------------------------------
class MLP(nn.Module):
    def __init__(self, d_in, n_out, hidden=64, depth=3):
        super().__init__()
        layers, d = [], d_in
        for _ in range(depth - 1):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, n_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class _ResBlock(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.norm, self.fc = nn.LayerNorm(h), nn.Linear(h, h)

    def forward(self, x):
        return x + self.fc(nn.functional.silu(self.norm(x)))


class ResNet(nn.Module):
    """LayerNorm residual trunk as in the monograph's Figure 4."""

    def __init__(self, d_in, n_out, hidden=64, depth=3):
        super().__init__()
        self.inp = nn.Linear(d_in, hidden)
        self.blocks = nn.Sequential(*[_ResBlock(hidden) for _ in range(depth)])
        self.out = nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.out(self.blocks(self.inp(x)))


def make_net(d_in, n_out, cfg):
    cls = {"mlp": MLP, "res": ResNet}[cfg.arch]
    return cls(d_in, n_out, cfg.hidden, cfg.depth)


# ----------------------------------------------------------------------------
# strategies from networks
# ----------------------------------------------------------------------------
@torch.no_grad()
def regret_matching_table(net, X, M):
    """sigma[i, a] from predicted advantages: positive part, normalised over legal moves."""
    pos = torch.relu(net(X)) * M
    tot = pos.sum(1, keepdim=True)
    unif = M / M.sum(1, keepdim=True)
    return torch.where(tot > 0, pos / tot.clamp_min(1e-12), unif).numpy()


@torch.no_grad()
def softmax_table(net, X, M):
    logits = net(X).masked_fill(M == 0, -1e9)
    return torch.softmax(logits, dim=1).numpy()


def table_to_flat(tab, tree, flat_action):
    return tab[tree.flat_infoset, flat_action].astype(np.float64)


# ----------------------------------------------------------------------------
# training
# ----------------------------------------------------------------------------
def train_net(net, buf, X, M, steps, batch, lr, mode, gen, decay=True):
    """
    Weighted (by iteration t) masked MSE, eq. 20 / 21.
    mode 'adv'  : net output is regressed to the stored regrets.
    mode 'strat': masked softmax of the output is regressed to the stored strategies.
    """
    if buf.size == 0:
        return float("nan")
    info = torch.from_numpy(buf.info[:buf.size]).long()
    t = torch.from_numpy(buf.t[:buf.size]).float()
    tgt = torch.from_numpy(buf.tgt[:buf.size])
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    last = float("nan")
    for k in range(steps):
        if decay:                                   # cosine decay lowers the SGD noise floor
            for g in opt.param_groups:
                g["lr"] = lr * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * k / steps)))
        b = torch.randint(0, buf.size, (batch,), generator=gen)
        ib, mb, wb, yb = info[b], M[info[b]], t[b], tgt[b]
        out = net(X[ib])
        if mode == "strat":
            out = torch.softmax(out.masked_fill(mb == 0, -1e9), dim=1)
        err = ((out - yb) ** 2 * mb).sum(1)
        loss = (wb / wb.mean() * err).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        last = loss.item()
    net.eval()
    return last


@dataclass
class Config:
    iterations: int = 100          # T
    traversals: int = 1000         # K, per player per iteration
    adv_cap: int = 400_000
    strat_cap: int = 1_000_000
    hidden: int = 64
    depth: int = 3
    arch: str = "mlp"              # "mlp" or "res"
    adv_steps: int = 300
    adv_batch: int = 1024
    adv_lr: float = 1e-3
    warm_start: bool = False       # False = retrain from scratch every iteration (paper)
    lr_decay: bool = True
    strat_steps: int = 1500
    strat_batch: int = 1024
    strat_lr: float = 1e-3
    checkpoints: list = field(default_factory=list)


class DeepCFR:
    def __init__(self, game, tree, cfg, seed=0):
        self.game, self.tree, self.cfg = game, tree, cfg
        self.rng = random.Random(seed)
        self.gen = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        self.A = N_ACTIONS[game.name]
        self.X, self.M, self.flat_action = build_tables(tree, game.name)
        self.d = self.X.shape[1]
        self.adv_net = [make_net(self.d, self.A, cfg).eval() for _ in range(2)]
        self.adv_buf = [Reservoir(cfg.adv_cap, self.A, self.rng) for _ in range(2)]
        self.strat_buf = Reservoir(cfg.strat_cap, self.A, self.rng)
        self.sigma = [self._uniform_table()] * 2
        self.t = 0
        self.nodes_touched = 0
        self.adv_loss = [float("nan")] * 2

    def _uniform_table(self):
        return (self.M / self.M.sum(1, keepdim=True)).numpy()

    # -- external-sampling traversal ------------------------------------------------
    def _traverse(self, s, p):
        self.nodes_touched += 1
        if s.is_terminal():
            return s.returns()[p]
        if s.is_chance():
            outs = s.chance_outcomes()
            a = self.rng.choices([o[0] for o in outs], [o[1] for o in outs])[0]
            return self._traverse(s.child(a), p)
        q = s.current_player()
        acts = s.legal_actions()
        i = self.tree.index[(q, s.infoset_key(q))]
        sig = self.sigma[q][i]
        if q == p:
            vals = {a: self._traverse(s.child(a), p) for a in acts}
            v = sum(sig[a] * vals[a] for a in acts)
            vec = np.zeros(self.A, dtype=np.float32)
            for a in acts:
                vec[a] = (vals[a] - v) / PAYOFF_SCALE
            self.adv_buf[p].add(i, self.t, vec)
            return v
        self.strat_buf.add(i, self.t, sig)
        a = self.rng.choices(acts, [sig[a] for a in acts])[0]
        return self._traverse(s.child(a), p)

    # -- one iteration (Algorithm 1, lines 3-9) -----------------------------------------
    def step(self):
        self.t += 1
        cfg = self.cfg
        for p in (0, 1):
            # networks that have not been trained yet play uniformly
            self.sigma = [self._uniform_table() if self.adv_buf[q].size == 0 else
                          regret_matching_table(self.adv_net[q], self.X, self.M)
                          for q in (0, 1)]
            for _ in range(cfg.traversals):
                self._traverse(self.game.initial_state(), p)
            if not cfg.warm_start:
                self.adv_net[p] = make_net(self.d, self.A, cfg)
            self.adv_loss[p] = train_net(self.adv_net[p], self.adv_buf[p], self.X, self.M,
                                         cfg.adv_steps, cfg.adv_batch, cfg.adv_lr, "adv", self.gen,
                                         cfg.lr_decay)

    # -- strategy network (Algorithm 1, line 11) -----------------------------------------
    def train_strategy_net(self):
        net = make_net(self.d, self.A, self.cfg)
        loss = train_net(net, self.strat_buf, self.X, self.M, self.cfg.strat_steps,
                         self.cfg.strat_batch, self.cfg.strat_lr, "strat", self.gen,
                         self.cfg.lr_decay)
        return net, loss

    def strategy_policy(self, net):
        return table_to_flat(softmax_table(net, self.X, self.M), self.tree, self.flat_action)

    def evaluate(self):
        net, loss = self.train_strategy_net()
        pol = self.strategy_policy(net)
        self.last_policy = pol                    # flat policy, reusable by the tournament
        return exploitability(self.tree, pol), loss


# ----------------------------------------------------------------------------
# Reference: Deep CFR with a *perfect* function approximator
# ----------------------------------------------------------------------------
class _TableNet(nn.Module):
    """'Network' that returns a fixed table; ignores its input (rows = infosets)."""

    def __init__(self, tab):
        super().__init__()
        self.tab = torch.from_numpy(tab).float()

    def forward(self, x):
        return self.tab


def _weighted_mean_table(buf, n_info, n_act):
    n = buf.size
    num, den = np.zeros((n_info, n_act)), np.zeros(n_info)
    np.add.at(num, buf.info[:n], buf.tgt[:n] * buf.t[:n, None])
    np.add.at(den, buf.info[:n], buf.t[:n])
    return num / np.maximum(den, 1e-12)[:, None]


class OracleDeepCFR(DeepCFR):
    """
    Identical sampling, buffers and weighting as DeepCFR, but the 'networks' are replaced
    by the exact t-weighted mean of the stored samples per information set.  It isolates
    the error caused by *sampling* from the error caused by *function approximation*.
    """

    def step(self):
        self.t += 1
        for p in (0, 1):
            self.sigma = [self._uniform_table() if self.adv_buf[q].size == 0 else
                          regret_matching_table(self.adv_net[q], self.X, self.M)
                          for q in (0, 1)]
            for _ in range(self.cfg.traversals):
                self._traverse(self.game.initial_state(), p)
            self.adv_net[p] = _TableNet(_weighted_mean_table(self.adv_buf[p],
                                                             self.tree.n_infosets, self.A))

    def evaluate(self):
        from tree import normalize
        tab = _weighted_mean_table(self.strat_buf, self.tree.n_infosets, self.A)
        pol = normalize(self.tree, table_to_flat(tab, self.tree, self.flat_action))
        self.last_policy = pol
        return exploitability(self.tree, pol), float("nan")
