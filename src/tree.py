"""
Compile a game into flat numpy arrays ("tree") and evaluate policies on it.

Every decision node belongs to an information set; every (information set, action)
pair has one slot in a *flat* table of size F.  A policy / regret table / strategy
sum is simply a length-F vector, and one CFR iteration or one best-response
computation is a handful of vectorised passes over the tree levels.
"""
import numpy as np


class Tree:
    pass


def build_tree(game):
    P, DEP, U0, INF = [], [], [], []
    EP, EC, EIA, EPR, EACT = [], [], [], [], []
    index = {}                       # (player, key) -> infoset id
    info_player, info_nact, info_offset, info_actions, info_keys = [], [], [], [], []
    flat = [0]

    def new_node(depth):
        P.append(-9); DEP.append(depth); U0.append(0.0); INF.append(-1)
        return len(P) - 1

    def rec(s, depth):
        nid = new_node(depth)
        if s.is_terminal():
            P[nid] = -2
            U0[nid] = float(s.returns()[0])
            return nid
        if s.is_chance():
            P[nid] = -1
            for a, pr in s.chance_outcomes():
                c = rec(s.child(a), depth + 1)
                EP.append(nid); EC.append(c); EIA.append(-1); EPR.append(pr); EACT.append(2)
            return nid
        p = s.current_player()
        key = (p, s.infoset_key(p))
        acts = tuple(s.legal_actions())
        if key not in index:
            index[key] = len(info_player)
            info_player.append(p); info_nact.append(len(acts)); info_offset.append(flat[0])
            info_actions.append(acts); info_keys.append(key)
            flat[0] += len(acts)
        i = index[key]
        assert info_actions[i] == acts, f"inconsistent legal actions at {key}"
        P[nid], INF[nid] = p, i
        for k, a in enumerate(acts):
            c = rec(s.child(a), depth + 1)
            EP.append(nid); EC.append(c); EIA.append(info_offset[i] + k)
            EPR.append(1.0); EACT.append(p)
        return nid

    rec(game.initial_state(), 0)

    t = Tree()
    t.n_nodes = len(P)
    t.node_player = np.array(P)
    t.node_depth = np.array(DEP)
    t.util0 = np.array(U0)
    t.node_infoset = np.array(INF)
    t.e_parent, t.e_child = np.array(EP), np.array(EC)
    t.e_ia, t.e_prob, t.e_actor = np.array(EIA), np.array(EPR), np.array(EACT)
    t.n_edges = len(EP)

    t.n_infosets = len(info_player)
    t.info_player = np.array(info_player)
    t.info_nact = np.array(info_nact)
    t.info_offset = np.array(info_offset)
    t.info_actions, t.info_keys = info_actions, info_keys
    t.index = index                                  # (player, key) -> infoset id
    t.F = flat[0]
    t.flat_infoset = np.repeat(np.arange(t.n_infosets), t.info_nact)
    t.flat_player = t.info_player[t.flat_infoset]
    t.flat_nact = t.info_nact[t.flat_infoset]

    maxa = int(t.info_nact.max())
    mat = -np.ones((t.n_infosets, maxa), dtype=np.int64)
    for i in range(t.n_infosets):
        mat[i, :t.info_nact[i]] = t.info_offset[i] + np.arange(t.info_nact[i])
    t.ia_matrix = mat

    # decision edges (those that carry a policy probability)
    dec = np.where(t.e_ia >= 0)[0]
    t.dec_par, t.dec_ch = t.e_parent[dec], t.e_child[dec]
    t.dec_ia, t.dec_actor = t.e_ia[dec], t.e_actor[dec]
    t.dec_sign = 1.0 - 2.0 * t.dec_actor            # +1 for player 0, -1 for player 1

    # edges grouped by the depth of their parent (for top-down / bottom-up sweeps)
    t.max_depth = int(t.node_depth.max())
    edge_depth = t.node_depth[t.e_parent]
    t.levels = []
    for d in range(t.max_depth):
        idx = np.where(edge_depth == d)[0]
        lv = Tree()
        lv.idx, lv.par, lv.ch = idx, t.e_parent[idx], t.e_child[idx]
        lv.ia, lv.actor = t.e_ia[idx], t.e_actor[idx]
        lv.m0, lv.m1, lv.mc = lv.actor == 0, lv.actor == 1, lv.actor == 2
        t.levels.append(lv)
    return t


# ----------------------------------------------------------------------------
# policy helpers
# ----------------------------------------------------------------------------
def normalize(tree, x):
    """Per-infoset normalisation of a non-negative flat vector (uniform if all 0)."""
    tot = np.add.reduceat(x, tree.info_offset)
    tot_f = np.repeat(tot, tree.info_nact)
    ok = tot_f > 0
    return np.where(ok, x / np.where(ok, tot_f, 1.0), 1.0 / tree.flat_nact)


def regret_matching(tree, R):
    return normalize(tree, np.maximum(R, 0.0))


def uniform_policy(tree):
    return 1.0 / tree.flat_nact


def edge_sigma(tree, sigma):
    es = tree.e_prob.copy()
    m = tree.e_ia >= 0
    es[m] = sigma[tree.e_ia[m]]
    return es


def reach_probs(tree, es):
    """pi0, pi1, pic: each player's / chance's own contribution to reaching a node."""
    n = tree.n_nodes
    pi0, pi1, pic = np.ones(n), np.ones(n), np.ones(n)
    for lv in tree.levels:
        e = es[lv.idx]
        pi0[lv.ch] = pi0[lv.par] * np.where(lv.m0, e, 1.0)
        pi1[lv.ch] = pi1[lv.par] * np.where(lv.m1, e, 1.0)
        pic[lv.ch] = pic[lv.par] * np.where(lv.mc, e, 1.0)
    return pi0, pi1, pic


def utilities(tree, es):
    """Expected utility for player 0 at every node when everyone follows `es`."""
    u = tree.util0.copy()
    for lv in reversed(tree.levels):
        u += np.bincount(lv.par, weights=es[lv.idx] * u[lv.ch], minlength=tree.n_nodes)
    return u


def expected_value(tree, sigma):
    return utilities(tree, edge_sigma(tree, sigma))[0]


def best_response_value(tree, sigma, br):
    """Exact expected utility of a best response for player `br` against `sigma`."""
    es = edge_sigma(tree, sigma)
    pi0, pi1, pic = reach_probs(tree, es)
    opp_reach = pic * (pi1 if br == 0 else pi0)       # chance x opponent reach
    val = (1.0 if br == 0 else -1.0) * tree.util0
    mat = tree.ia_matrix
    ar = np.arange(tree.n_infosets)
    for lv in reversed(tree.levels):
        isbr = lv.actor == br
        nb = ~isbr
        contrib = np.bincount(lv.par[nb], weights=es[lv.idx][nb] * val[lv.ch[nb]],
                              minlength=tree.n_nodes).astype(float)
        if isbr.any():
            par, ch, ia = lv.par[isbr], lv.ch[isbr], lv.ia[isbr]
            q = np.bincount(ia, weights=opp_reach[par] * val[ch], minlength=tree.F)
            qpad = np.where(mat >= 0, q[np.maximum(mat, 0)], -np.inf)
            best = mat[ar, qpad.argmax(axis=1)]       # best flat slot per infoset
            sel = ia == best[tree.node_infoset[par]]
            contrib += np.bincount(par[sel], weights=val[ch[sel]], minlength=tree.n_nodes)
        val += contrib
    return val[0]


def exploitability(tree, sigma):
    """epsilon(sigma) = 1/2 [ u0(BR0, s1) + u1(s0, BR1) ]   (eq. 10 in the monograph)."""
    return 0.5 * (best_response_value(tree, sigma, 0) + best_response_value(tree, sigma, 1))
