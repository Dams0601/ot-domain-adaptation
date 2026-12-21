// Build: typst compile report/report.typ   (or: python -c "import typst; typst.compile('report/report.typ', output='report/report.pdf')")
#set document(title: "Optimal transport for unsupervised domain adaptation", author: "Damien Roy")
#set page(paper: "a4", margin: (x: 2cm, y: 1.8cm), numbering: "1")
#set text(size: 10pt, lang: "en")
#set par(justify: true, leading: 0.6em)
#set heading(numbering: "1.")
#show heading: set block(above: 1.1em, below: 0.6em)
#show figure.caption: set text(size: 9pt)

#align(center)[
  #text(size: 15pt, weight: "bold")[When does optimal transport help unsupervised domain adaptation?]
  #v(0.2em)
  #text(size: 11pt)[A controlled study with exact, entropic and class-regularised OT]
  #v(0.3em)
  Damien Roy · M2 IASD (Université Paris Dauphine–PSL, ENS) · December 2026 \
  #link("https://github.com/Dams0601/ot-domain-adaptation")[github.com/Dams0601/ot-domain-adaptation]
]

#block(inset: (x: 1.2em))[
  *Abstract.* We study whether aligning a labelled source distribution onto an unlabelled target with optimal transport (OT) improves a 1-NN classifier, comparing exact OT, entropic OT and class-regularised OT (POT library) on rotated two-moons and MNIST → USPS. Hyperparameters are selected without any target label by reverse validation, and every result is reported over 10 seeds with Student 95% confidence intervals and paired gains. OT gains up to $+30.1 plus.minus 3.5$ points at 60° rotation, but degrades accuracy for small rotations ($lt.eq 30°$), at 90°, and under target class imbalance. On MNIST → USPS only class-regularised OT helps ($+3.3 plus.minus 2.0$ points of balanced accuracy). Reverse validation systematically selects the smallest ε of the grid, which an oracle sweep shows to be the worst choice: the selection rule, not the transport, is the weak point.
]

= Question and setting

In unsupervised domain adaptation we observe labelled source samples $(x_i, y_i)_(i lt.eq n_s)$ and unlabelled target samples $(x'_j)_(j lt.eq n_t)$ drawn from a different distribution. Following Courty et al. (2017), we look for a transport plan between the two empirical measures, move each source point to the target domain, and train the classifier on the moved source points with their labels. We ask: _when_ does this help, and can the entropic regularisation ε be chosen without target labels?

= Method

*Optimal transport.* With uniform weights $a = bb(1)/n_s$, $b = bb(1)/n_t$ and cost $C_(i j) = ||x_i - x'_j||^2 \/ "median"(C)$, exact OT solves
$ min_(P in U(a,b)) chevron.l C, P chevron.r, quad U(a,b) = {P gt.eq 0 : P bb(1) = a, P^top bb(1) = b}. $
Entropic OT adds $-epsilon H(P)$, $H(P) = -sum_(i j) P_(i j)(log P_(i j) - 1)$, and is solved by Sinkhorn iterations $P_epsilon = "diag"(u) e^(-C\/epsilon) "diag"(v)$. As $epsilon -> 0$, $P_epsilon$ tends to an exact plan; as $epsilon -> infinity$, to $a b^top$. Class-regularised OT (`SinkhornLpl1Transport`) adds $eta sum_j sum_c ||P_(I_c, j)||_(1\/2)$, which pushes each target point to receive mass from a single source class. Each source point is moved by the barycentric map $hat(T)(x_i) = n_s sum_j P_(i j) x'_j$. Dividing the cost by its median makes ε comparable across datasets.

*Hyperparameter selection.* Using target labels to pick ε would leak test information. We fix in advance a reverse-validation rule (Zhong et al., 2010): on two source folds, adapt train → target, pseudo-label the target with 1-NN, adapt the pseudo-labelled target back onto the source train fold, and score 1-NN on the held-out source fold. Grids are written in the configuration files before running.

*Verified properties.* The test suite (53 pytest tests) checks the mathematical properties the method relies on: the plans satisfy their marginals; the exact plan has at most $n_s + n_t - 1$ non-zero entries; $chevron.l C, P_epsilon chevron.r gt.eq chevron.l C, P_0 chevron.r$ and decreases to it as ε decreases; for a translated target, exact OT recovers the translation to $10^(-10)$; changing test labels does not change the selected hyperparameters.

= Protocol

*Two moons.* Source: 300 points of `make_moons` (noise 0.1). Target: an _independent_ draw rotated by θ ∈ {0°, 15°, …, 90°} around the distribution centre; 300 unlabelled points for adaptation and 1,000 held-out test points. Imbalance experiment: θ = 30° and target class-0 share from 50% to 90%, source at 50%.

*MNIST → USPS.* MNIST resized to 16×16; 2,000 source images, 1,800 USPS images for adaptation, 1,800 disjoint USPS images for testing; PCA with 50 components fitted on source + adaptation target only.

*Statistics.* 10 seeds per condition; all methods share the same draws. We report means with Student 95% intervals ($t_(0.975, 9) = 2.262$) and _paired_ intervals on the gain over no adaptation, which remove the variance due to the draw. Same 1-NN classifier for all methods.

= Results

#figure(image("../results/moons_rotation.png", width: 82%), caption: [Rotated two moons: target test accuracy vs rotation angle (mean and 95% CI, 10 seeds).]) <rot>

*Rotation (@rot).* Three regimes appear. For small shifts OT hurts: at 30°, EMD loses $4.7 plus.minus 0.8$ points and is worse than no adaptation on all 10 seeds, because matching two independent noisy samples moves points more than the shift itself. For medium shifts OT helps strongly: at 60°, Sinkhorn gains $+30.1 plus.minus 3.5$ points (75.2% vs 45.1%), and the gain reaches $+39.1 plus.minus 1.5$ at 75°; entropic OT is slightly better than EMD. At 90° all OT methods are at chance (≈ 51%): the quadratic cost prefers short displacements, so half of each moon is transported onto the other class.

*Class imbalance.* OT must transport all the mass: with a 50/50 source and a 90/10 target, part of class 1 is necessarily sent onto class 0. At 30°, Sinkhorn's balanced accuracy falls from 90.5% (balanced target) to 79.2% (90/10), $-14.2 plus.minus 1.5$ points below the baseline, which stays at 93–94%.

#figure(
  table(
    columns: 5, align: (left, center, center, center, center), stroke: none,
    table.hline(),
    [*Method*], [*Accuracy*], [*Δ vs none*], [*Balanced acc.*], [*Δ vs none*],
    table.hline(stroke: 0.5pt),
    [No adaptation], [66.8 ± 0.6], [], [63.0 ± 0.6], [],
    [EMD], [47.9 ± 1.3], [−18.8 ± 1.4], [46.3 ± 1.0], [−16.7 ± 1.3],
    [Sinkhorn (ε = 0.01)], [50.7 ± 1.1], [−16.1 ± 0.9], [49.3 ± 0.9], [−13.7 ± 0.8],
    [Sinkhorn + class reg.], [67.5 ± 2.0], [+0.8 ± 1.9], [66.4 ± 1.9], [*+3.3 ± 2.0*],
    table.hline(),
  ),
  caption: [MNIST → USPS, target test set, % (mean ± 95% CI over 10 seeds; Δ = paired gain).],
) <digits>

*MNIST → USPS (@digits).* Exact and entropic OT degrade accuracy on every seed. Only class-regularised OT helps, by $+3.3 plus.minus 2.0$ points of balanced accuracy (better on 8 seeds out of 10); its accuracy gain is not significant. On a diagnostic draw, EMD matches identical digits for only 47% of the mass while class proportions would allow 91%: Euclidean distance between PCA pixel features does not bring the same digit together across the two domains, and the class penalty is what corrects the matching.

#figure(
  table(
    columns: 3, align: center, stroke: none,
    table.hline(),
    [*ε*], [*Reverse-validation score*], [*Test accuracy (oracle)*],
    table.hline(stroke: 0.5pt),
    [0.01], [76.0 ± 0.8], [50.7 ± 1.1],
    [0.03], [72.9 ± 0.7], [56.9 ± 1.3],
    [0.1], [64.6 ± 0.9], [65.0 ± 1.4],
    [0.3], [47.2 ± 2.0], [61.6 ± 2.3],
    [1.0], [34.2 ± 1.8], [49.4 ± 1.7],
    table.hline(),
  ),
  caption: [Sinkhorn on MNIST → USPS: selection score vs test accuracy for each ε (10 seeds). The test column reads target labels and is a diagnostic only; no headline number uses it.],
) <sens>

*Choosing ε.* Reverse validation selected the smallest ε of the grid on every seed, both with a grid starting at 0.03 and after adding 0.01 to check the boundary; Sinkhorn then fell from 56.9% to 50.7%. @sens shows why: the selection score _decreases_ with ε while test accuracy peaks at ε = 0.1. A sharp plan is close to a permutation, so the round trip source → target → source is easy to invert and scores well even when the matching between classes is wrong. Even the oracle ε (65.0%) stays below no adaptation (66.8%).

= Limitations

Reverse validation rewards reversibility rather than correct class matching; it can also be fooled by a class swap that the return trip swaps back (large rotations). On moons, `reg_cl` is mostly selected at the lowest value of its grid. We use a single classifier (1-NN) and a single representation (PCA of pixels); features learnt by a CNN on the source would likely make the transport cost more meaningful. MNIST digits stay smaller than USPS digits after resizing; this is part of the shift and is not corrected.

= Conclusion

OT-based adaptation is not a free improvement: it helps for medium geometric shifts, hurts for small ones and under label shift, and on real digits only the class-regularised variant helps, modestly. The practical bottleneck is model selection without target labels: the reverse-validation rule we pre-registered selects the worst ε in our grid. Robust unsupervised selection of ε, and unbalanced OT for label shift, are natural next steps.

#v(0.5em)
#set text(size: 9pt)
*References.*
N. Courty, R. Flamary, D. Tuia, A. Rakotomamonjy. Optimal transport for domain adaptation. _IEEE TPAMI_, 2017.
R. Flamary et al. POT: Python Optimal Transport. _JMLR_, 2021.
G. Peyré, M. Cuturi. Computational optimal transport. _Foundations and Trends in ML_, 2019.
E. Zhong et al. Cross validation framework to choose amongst models and datasets for transfer learning. _ECML PKDD_, 2010.
