# Monograph corrections (LaTeX-ready)

> Historical review notes. The updated, consolidated document is [Regret & Raise – Extended](Regret_and_Raise_Extended.pdf). The restricted Hold’em section distinguishes feasible-response diagnostics from exact exploitability.

Each item gives the location, the problem, and replacement text you can paste into the
`.tex` source. Add `\bibliography{references}` and `\cite{...}` keys from `references.bib`.

---

## 1. Section 1.3: "linearly increase" is wrong

**Original:** "Larger bet sizes linearly increase the optimal bluff share, approaching 50% as $B\to\infty$."

**Replace with:**
```latex
Larger bet sizes increase the optimal bluff share with diminishing returns, since
$B/(P+2B)$ is concave in $B$, approaching $50\%$ as $B\to\infty$.
```

## 2. Section 3, "Why Bluffing Emerges Mathematically": bluffing is not strictly required

$\alpha=0$ is itself an equilibrium (Player 1 never bets), so Player 1 bluffing is not
forced. What *is* forced is the ratio, and Player 2's bluff.

**Replace the final paragraph of the box (from "If Player 1 never bluffed..." onward) with:**
```latex
The indifference condition pins down the \emph{ratio} of Player~1's bluffs to value bets.
If Player~1 bluffed too rarely relative to its King bets, Player~2 would fold every Queen
and Player~1's King bets would win only the ante; if it bluffed too often, Player~2
would call every Queen and profit from the bluffs. (The degenerate case $\alpha=0$,
where Player~1 never bets, is also an equilibrium, so Player~1's bluffing is not
strictly required in Kuhn Poker.) Player~2's Jack bluff after a check,
$p_J=\tfrac13$, however, is forced in every equilibrium. Randomized bluffing is thus an
algebraic consequence of indifference, not psychological deception.
```

Also change the Table 1 row text "Regret Matching on Kuhn Poker enforces exact indifference
ratios ($\alpha$ bluffs to $3\alpha$ value bets)" -> keep, it is correct.

## 3. Equation (23): unit mismatch

$\sigma\approx 75$--$110$ is quoted in BB per 100 hands, but $N$ counts single hands.

**Replace the sentence and equation with:**
```latex
Standard poker has an immense per-block standard deviation
($\sigma_{100}\approx 75$--$110$ BB/100). Measuring win rate $\hat\mu$ (in BB/100) over
$N$ hands, i.e.\ $N/100$ blocks, yields the 95\% confidence interval
\begin{equation}
\mathrm{CI}_{95\%}=\hat\mu\pm 1.96\,\frac{\hat\sigma_{100}}{\sqrt{N/100}}.
\end{equation}
For example, $N=20{,}000$ and $\hat\sigma_{100}=80$ give $\approx\pm 11$ BB/100, so
20{,}000 hands resolve only large win-rate gaps (e.g.\ against Random or a weak
rule-based bot).
```

## 4. Perfect recall is used but never defined; theorem labels

**Add after the information-set bullet in Section 2:**
```latex
\item \textbf{Perfect recall.} For every player $i$ and every $h,h'\in I\in\mathcal I_i$,
the sequence of $i$'s own information sets and actions leading to $h$ equals that leading
to $h'$. We assume perfect recall throughout.
```

**Appendix A intro:** replace "Recall from Section 2 that a game satisfies perfect recall if no player ever forgets..." with
```latex
Throughout, we assume perfect recall (Section~2): no player forgets their own past
observations or actions. Formally, for any information set $I\in\mathcal I_i$ ...
```
(keep the rest of the sentence).

**Label the global regret decomposition:** change the theorem title to
`Theorem A.1 (Global Regret Decomposition, Zinkevich et al., 2007, Thm.~3)`
so that "Combining Theorem A.1 and Lemma A.2" is correct.

## 5. Overclaims

**5a. DCFR (Section 4.2, item 3).** Original: "The canonical setting ($\alpha=\tfrac32,\beta=0,\gamma=2$) dominates across poker benchmarks."
```latex
The canonical setting ($\alpha=\tfrac32,\beta=0,\gamma=2$) performed best on most of the
benchmark games in \cite{brown2019dcfr}, although CFR+ remains competitive or better in
some settings.
```

**5b. Duplicate deals (Section 6.2).** Original: "...cutting evaluation variance by up to 60--80\% without biasing the expected win rate."
```latex
...which reduces evaluation variance without biasing the expected win rate. The size of
the reduction depends on the game and opponents; we report the measured reduction from
our own matches. AIVAT \cite{burch2018aivat} reduces variance further.
```

**5c. Deep CFR scale (Section 5 intro, Section 5.1, Table 1).** Deep CFR was evaluated on
Leduc and a reduced Hold'em (flop-only) in \cite{brown2019deepcfr}, not on full HUNL.

Section 5 intro, add:
```latex
Deep CFR was evaluated in \cite{brown2019deepcfr} on Leduc Hold'em and a reduced flop
Hold'em; full HUNL additionally requires abstraction, search, and large-scale compute
\cite{brown2018libratus}. Our experiments target Leduc and a reduced Hold'em variant.
```

Table 1, row "Scaling to Texas Hold'em ($10^{161}$ states)":
- Goal: `Scaling beyond tabular games`
- Mechanism: keep as is
- Metric: `Deep CFR exploitability on Leduc vs.\ tabular CFR; stable weighted MSE loss; positive BB/100 vs.\ Random and rule-based opponents on the reduced Hold'em variant.`

**5d. Exploitability beyond small games.** Add to Section 2.1 after the exploitability definition:
```latex
Exact best responses are tractable for Kuhn and Leduc. For larger games, exploitability
can only be lower-bounded, e.g.\ via Local Best Response \cite{lisy2017lbr}, or estimated
through head-to-head play.
```

## 6. Smaller fixes

- **Figure 4:** change "Regret Matching+" to "Regret Matching" (text uses plain RM).
- **Table 1, Statistical Rigor row:** change "across 20,000+ hands" to "across 20,000+ hands (more for close matchups)".
- **Section 1.1:** "$|\mathcal B_{\text{runout}}|=\binom{50}{5}$" holds *given Hero's two hole
  cards*; write "$\binom{50}{5}=2{,}118{,}760$ boards given Hero's hole cards".
- **Add a Results section** with the Week 1 numbers (value $-0.05555$ vs $-1/18$,
  exploitability $6.3\times10^{-4}$, slope $-0.52$) and Figure `results/kuhn_cfr_convergence.png`.

## 7. Bibliography

Add `references.bib` from this folder and cite:
Zinkevich 2007, Kuhn 1950, Tammelin 2014 (CFR+), Lanctot 2009 (MCCFR), Brown & Sandholm 2019
(DCFR), Brown 2019 (Deep CFR), Heinrich & Silver 2016 (NFSP), Brown & Sandholm 2017/2018/2019
(subgame solving, Libratus, Pluribus), Brown 2020 (ReBeL), Burch 2018 (AIVAT),
Lisy & Bowling 2017 (LBR), Johanson 2013 (game size), Lanctot 2019 (OpenSpiel).
Verify each entry against the original paper before submitting.
