"""Generate arxiv_paper_20261125.tex combining the results summary and the
algorithm/measurement reference into an arXiv-style LaTeX article."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures_readable_20261127"
OUT = ROOT / "arxiv_paper_20261128.tex"


def esc(text: str) -> str:
    return text.replace("_", "\\_")


def table_for(group: str, metric: str, caption: str, top: int = 6) -> str:
    meta_path = FIG / f"{group}__{metric}" / "metadata.json"
    if not meta_path.exists():
        return ""
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rows = []
    for rec in meta["methods"][:top]:
        name = esc(rec.get("config_abbrev", rec["config"]))
        rows.append(f"{rec['id']} & \\texttt{{{name}}} & {rec['n']} & {rec['mean']:.5f} & $\\pm${rec['two_se']:.5f} \\\\")
    body = "\n".join(rows)
    return f"""\\begin{{table}}[ht]
\\centering
\\caption{{{caption}}}
\\small
\\begin{{tabular}}{{llrrr}}
\\hline
ID & Method & $n$ & Mean & 2SE \\\\
\\hline
{body}
\\hline
\\end{{tabular}}
\\end{{table}}
"""


PREAMBLE = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{hyperref}
\usepackage{float}

\title{Adaptive Multi-Component Loss Weighting for Physics-Informed Neural
Prediction of Charged-Particle Dynamics: \\ A Large-Scale Empirical Study with a
Reversible-RNN Weight Controller}
\author{Gad Licht\\
\small George Washington University (GWU)\\
\small \href{mailto:glicht@wesleyan.edu}{glicht@wesleyan.edu}
\and
Jesse Sites}
\date{November 25, 2026}

\begin{document}
\maketitle

\begin{abstract}
We study how to schedule the weights of a three-component loss (RMSE, MAE, and a
physics-consistency term) when training multilayer perceptrons to predict the
final state of charged particles moving in a uniform magnetic field. Across
roughly 1.5 million training runs we compare static weightings, periodic
(cyclic) schedules built from shifted-sine (Ssine) and rectified-sine (Asine)
waves, a polynomial (least-squares) adaptive controller, and a novel adaptive
controller based on an exactly invertible (reversible) recurrent network that
predicts next-step losses for candidate weight vectors and selects the largest
predicted improvement on the probability simplex. The reversible-RNN family
dominates cyclic and polynomial-adaptive families on total loss (family means
$0.99$ vs.\ $1.47$ vs.\ $1.70$ at 1000 epochs, fully separated at $\pm2$SE). We
further tune frequency (1--18 rad/epoch), phase, and per-component static
multipliers, and run multi-day targeted-sampling campaigns (up to $n=54{,}600$
runs per configuration) showing that the top tuned variants are statistically
indistinguishable on fit metrics (gaps $\sim 5\times10^{-4}$), while total- and
physics-loss rankings are definitively resolved. Initial-weight profiles have no
measurable effect. We release all per-run data, readability-audited figures, and
the full methodology.
\end{abstract}

\section{Introduction}
Composite losses are common in physics-informed learning, but the relative
weighting of their components is usually hand-tuned. We treat the weight vector
$w \in \Delta^2$ (the probability simplex) as a per-epoch control variable and
compare families of scheduling policies at scale, with rigorous
standard-error-based separation criteria.

\section{Physical System and Learning Task}
Charged particles (default 400) with random position, velocity, mass, and
charge evolve in a uniform field $\mathbf{B}=(0,0,1)$ under the Boris pusher
(1000 steps, $\Delta t = 0.01$). Given the initial state
$(\mathbf{x}_0,\mathbf{v}_0,m,q)$, a tanh MLP ($\geq 4$ hidden layers, width 24)
predicts the final state $(\mathbf{x}_1,\mathbf{v}_1)$, trained full-batch
(lr $=0.01$) on a 30/70 validation/testing split.

\section{Loss Components and Measurements}
\subsection{Components}
With residual $r = \hat{y}-y$:
\begin{align*}
\mathrm{RMSE} &= \sqrt{\overline{r^2}}, \qquad \mathrm{MAE} = \overline{|r|},\\
\mathrm{Physics} &= \tfrac12\!\left(\overline{\tfrac{|E_{\mathrm{pred}}-E_0|}{|E_0|+\epsilon}}
 + \overline{\left|\tfrac{\mathbf{v}_{\mathrm{pred}}-\mathbf{v}_0}{T}
 - \tfrac{q}{m}\,\mathbf{v}_{\mathrm{pred}}\times\mathbf{B}\right|}\right),
\end{align*}
combining kinetic-energy conservation and the Lorentz equation of motion over
the full duration $T$. The training objective is
$L = w_1\,\mathrm{RMSE} + w_2\,\mathrm{MAE} + w_3\,\mathrm{Physics}$ with
$w \in \Delta^2$. Accuracy is the bounded transform
$100\exp(-\mathrm{RMSE}/(5\,s))$ for target scale $s$ (plateaus near 82\% here).

\subsection{Statistical methodology}
Runs are grouped per configuration; we report means $\pm2$SE
($\mathrm{SE}=\mathrm{SD}/\sqrt{n}$). Two methods are \emph{separated} on a
metric when their $\pm2$SE intervals are disjoint. Required sample size to
separate a gap $g$ is estimated as $n > (2(s_1+s_2)/g)^2$. Weight-equivalent
configurations (identical effective weights after multiplier renormalization)
are excluded from separation targets. A fixed simulation seed reproduces
identical particle data; training seeds vary across campaigns.

\section{Weight-Scheduling Algorithms}
\subsection{Static} One-hot (\texttt{single\_*}), two-component
(\texttt{binary\_\{pair\}\_\{a\}\_\{b\}}), and three-component
(\texttt{ternary\_\{1,2,3\}}) fixed weightings.

\subsection{Cyclic schedules (base wave functions)}
Per epoch $e$, $t=e/(E-1)$, component phases $(0,\frac{2\pi}{3},\frac{4\pi}{3})$:
Ssine $= \sin(2\pi t + \phi_i)+1.10$; Asine $=|\sin(2\pi t+\phi_i)|+0.08$;
exp-freq Asine uses $|\sin(2\pi e^{1.6t}t+\phi_i)|+0.08$. Raw values are
projected to $\Delta^2$ and smoothed ($0.75$ schedule $+\ 0.25$ previous $w$).

\subsection{Polynomial adaptive (\texttt{polynomial\_lstsq})}
Least-squares fit of total loss on the last 10 $(w,\mathrm{epoch})$ points;
move toward the vertex of the most loss-increasing component with gain
$0.12(0.5+0.5\sin 0.35e)$, blended $35\%$ into the cyclic base.

\subsection{Reversible-RNN adaptive (\texttt{reversible\_rnn}, novel)}
Inputs $x_t = [w, \mathrm{RMSE}, \mathrm{MAE}, \mathrm{Physics},
\mathrm{Total}]_t$. The hidden state $(h_1,h_2)$ (8+8 units) uses additive
coupling:
\[ h_1' = h_1 + \tanh([h_2,x_t]W_f+b_f), \qquad h_2' = h_2 + \tanh([h_1',x_t]W_g+b_g), \]
which is exactly invertible; BPTT reconstructs hidden states through the
inverse instead of storing them (round-trip error $\sim10^{-17}$). A head maps
$[h_1,h_2,w_{\mathrm{next}}]$ to predicted next component losses. Each epoch
the model trains on the window anchored at the latest values going back at most
$(3)^2\times2=18$ steps (one clipped BPTT pass, lr $0.02$), then evaluates
$\sim$27 simplex candidates (vertices, uniform, Dirichlet samples, local
perturbations) and proposes the candidate with the largest predicted total-loss
drop, blended $35\%$ into the cyclic base.

\subsection{Tuning dimensions}
Fixed angular frequency $f\in\{1,4,6,8,10,12,14,16,18\}$ rad/epoch
(\texttt{\_\_freqN}); phase offsets $j\cdot 2\pi/k$, $k=6$ (ternary/global) or
$4$ (binary) (\texttt{\_\_ph\{j\}of\{k\}}); per-component static multipliers
$m\in\{0.5,1,2,3\}^3$ applied as $w \leftarrow \Pi_{\Delta}(m\odot w)$
(\texttt{\_\_mult\_a\_b\_c}).

\section{Experimental Campaigns}
(1) 140-epoch baseline and periodic studies; (2) a $\sim$360k-run autoscaled
140-epoch repeat campaign fully separating the six baseline methods; (3)
20-epoch repeats of all families ($\geq$10 trials each); (4) reversible-RNN
grids at 20 and 1000 epochs over all binary/ternary bases $\times$ 3 schedules,
plus worst-case top-ups halving the widest error bars; (5) a matched
polynomial-adaptive 1000-epoch grid; (6) a four-stage tuning pipeline
(selection $\to$ frequency $\to$ phase $\to$ multipliers, 100 epochs); (7)
targeted separation campaigns including 24-hour and 36-hour autonomous daemons
($\sim$800k runs on finalists; max $n=54{,}600$ per configuration).

\section{Results}
"""

MIDDLE = r"""
\subsection{Family comparison}
At 1000 epochs the reversible-RNN variants average total loss $0.991\pm0.012$
vs.\ cyclic $1.466\pm0.019$ and static bases $1.736\pm0.048$ (fully separated).
At 20 epochs the ordering is identical ($1.067$ vs.\ $1.502$ vs.\ $1.897$).

\subsection{Tuning outcomes}
Frequency: 14--18 rad/epoch best for fit metrics; $\sim$6 for total loss; the
champion family peaked at 18. Phase: strongly frequency-dependent (total-loss
range $0.82$--$1.42$ across phases); the original phase is optimal at
frequencies 1 and 18, a half-period shift wins at 16. Initial-weight profiles:
no measurable effect ($\leq 0.0012$ difference at $n=1200$, inside $\pm2$SE).

\subsection{Separation study}
Total and physics rankings fully separated (last physics pair resolved at
$n=3600$: gap $0.0036$ vs.\ bars $0.0023$). On MAE/RMSE/accuracy the top
$\sim$5 tuned reversible-RNN variants remain statistically indistinguishable
after 60+ hours of targeted sampling: top-two gaps $4.8\times10^{-4}$ (MAE),
$9.7\times10^{-4}$ (RMSE), $0.006$ (accuracy points) with $\pm2$SE already at
$\sim 10^{-3}$; separation would require $n\sim10^6$ per configuration. We
interpret these variants as functionally identical.

\subsection{Convergence-milestone study}
Measuring epochs/time to reach fractions of each run's accuracy gain
(10 trials per model, 1000 epochs): physics-weighted statics converge fastest
(95\% of gain by epoch $\sim$12, 0.05\,s); the tuned reversible-RNN variant
\texttt{mult\_0.5\_2\_2} is the fastest non-trivial method (epoch $\sim$50);
\texttt{single\_rmse} is slowest (epoch $\sim$900) but reaches the highest
best accuracy. Serialized model size is constant ($\sim$18.3\,KiB) at every
milestone (fixed architecture).

\section{External Controller Study (done\_done BiRNN handoff)}
A second controller family was integrated from an external handoff: a
bidirectional RNN whose forward/backward directional parameters are constrained
to $\pm[0.5,2]$ and synchronized as $w_{\mathrm{bwd}} \approx
-1/w_{\mathrm{fwd}}$. A bounded positive policy assigns the largest weight to
the component with the largest predicted next loss (floor $\epsilon$ on the
rest, normalized to the simplex). Across a base study plus a 24-hour
variation/boost campaign (37{,}480 runs, 39 configurations):
\begin{itemize}
\item \textbf{New best fit-metric method}: the policy blended 50\% into the
cyclic Ssine base (\texttt{ddrnn\_blend50}) reaches RMSE $2.6174\pm0.027$,
MAE $1.4951$, accuracy $82.10\pm0.17$ ($n{=}20$), clearing the previous
champion cluster ($\approx 2.6499$) at $\pm2$SE.
\item Parameter map: blend $0.50 \gg 0.35 > 0.20 \approx 0.80$; policy floor
$\epsilon$ optimal at $0.02$--$0.05$; history window 36 best at $4\times$ cost.
\item \textbf{Learned batch-size controllers never help}: three objectives
(maximizing $\log(L)\cdot b/t$, $L\cdot b/t$, and $L/t$ with a bidirectional
GRU scorer) all converge to near-full batch and are statistically identical to
the full-batch control ($n\approx6{,}200$, $\pm2$SE $0.002$) at $4$--$5\times$
the wall time, in a workload whose epoch cost is batch-insensitive.
\item \textbf{Sine-cycled batch sizes} ($b(e) = \mathrm{round}(8 +
A(1+\sin fe))$) with $A{=}16$, $f{=}0.5$ rad/epoch run $\sim$33\% faster than
full batch at statistically equal quality; an apparent quality gain at $n{=}20$
regressed at $n{=}60$ (winner's curse). Amplitude and frequency interact;
mid-amplitude ($A{=}32$) is consistently the worst band.
\end{itemize}

\section{Reproducibility and Artifacts}
All per-run rows carry \texttt{adaptive\_method}, schedule, frequency, phase,
multiplier, and seed fields. Figures (300 DPI + SVG, $\geq$12 pt text, split
legend panels, readability-audited) are in
\texttt{figures\_readable\_20261126/}; merged finalist data in
\texttt{combined\_results\_20261117/}; the full numeric listing in
\texttt{results\_summary\_20261126.txt}.

\section{Conclusion}
A reversible-RNN weight controller that learns the local mapping from loss-
component weights to next-step losses, trained online in a short reversible
window, substantially outperforms periodic and polynomial-adaptive weight
scheduling on total loss, and ties the best known configurations on fit
metrics. Because pure physics-weighted training trivially minimizes the
physics-dominated total, the practically interesting recommendation is the
tuned reversible-RNN family (Ssine base, frequency 18 or 1 rad/epoch, original
phase); its multiplier variants may be chosen freely, as they are statistically
equivalent.

\end{document}
"""


def main() -> int:
    tables = [
        table_for("separation_final", "final_total",
                  "Finalists, total loss (boosted data; lower is better)."),
        table_for("nn1000_nn_vs_cyclic", "final_total",
                  "Reversible-RNN vs.\\ cyclic variants at 1000 epochs, total loss."),
        table_for("repeat20_baseline", "final_total",
                  "Baseline methods at 20 epochs (combined with top-ups), total loss."),
        table_for("stage2_frequency_sweep", "final_total",
                  "Stage-2 frequency sweep winners (100 epochs), total loss."),
        table_for("separation_final", "final_mae",
                  "Finalists, MAE: the leading cluster is statistically tied."),
    ]
    OUT.write_text(PREAMBLE + "\n".join(t for t in tables if t) + MIDDLE, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
