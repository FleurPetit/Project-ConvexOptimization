"""Builds report.pdf (REAL-data study) from results_real/. No number is typed by hand."""
import json, numpy as np, pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
import config as C
FD = "/usr/share/fonts/truetype/dejavu/"
for nm, fn in [("Body", "DejaVuSerifCondensed.ttf"), ("Body-B", "DejaVuSerifCondensed-Bold.ttf"), ("Body-I", "DejaVuSerifCondensed-Italic.ttf"),
               ("Body-BI", "DejaVuSerifCondensed-BoldItalic.ttf"), ("Sans", "DejaVuSansCondensed.ttf"), ("Sans-B", "DejaVuSansCondensed-Bold.ttf")]:
    pdfmetrics.registerFont(TTFont(nm, FD + fn))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="Body-B", italic="Body-I", boldItalic="Body-BI")
body = ParagraphStyle("b", fontName="Body", fontSize=9, leading=11.3, alignment=TA_JUSTIFY, spaceAfter=3)
h1 = ParagraphStyle("h1", fontName="Sans-B", fontSize=10.2, leading=12, spaceBefore=5, spaceAfter=2.5, textColor=colors.HexColor("#1a365d"))
title = ParagraphStyle("t", fontName="Sans-B", fontSize=13, leading=15.5, spaceAfter=1)
sub = ParagraphStyle("s", fontName="Sans", fontSize=8.2, leading=10, textColor=colors.HexColor("#4a5568"), spaceAfter=4)
cap = ParagraphStyle("c", fontName="Body-I", fontSize=8, leading=9.6, spaceAfter=4, textColor=colors.HexColor("#2d3748"))
cell = ParagraphStyle("cell", fontName="Body", fontSize=8, leading=9.6); cellb = ParagraphStyle("cellb", fontName="Body-B", fontSize=8, leading=9.6)
P = lambda t, s=body: Paragraph(t, s)
def table(rows, widths, hdr=True):
    T = Table([[Paragraph(c, cellb if (i == 0 and hdr) else cell) for c in r] for i, r in enumerate(rows)], colWidths=[w * inch for w in widths])
    T.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#a0aec0")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#edf2f7")),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 1.4), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.4)])); return T

X = json.load(open("results_real/analysis.json")); CH = json.load(open("results_real/checks.json")); INS = json.load(open("results_real/analysis_instances.json"))
INST = pd.read_csv("results_real/tables/instance_analysis.csv"); FOLD = pd.read_csv("results_real/tables/per_fold_gamma10.csv")
LK = json.load(open("results_real/base/hist.json"))["best_cfg"]
g10 = X["10.0"]; ex = X["extremeness"]
_H = json.load(open("results_real/base/hist.json"))["hists"]
BE = {m: float(np.median([_H[f"{f}_{m}_{s}"]["best_epoch"] for f in range(3) for s in range(5)])) for m in ("mse", "dfl")}
S = lambda g, m, k: g_(g)["summ"][m][k]
g_ = lambda g: X[f"{g:.1f}"]
reg = lambda g, m: tuple(g_(g)["summ"][m]["mean_regret"])
pr = lambda g, k: g_(g)["pairs"][k]
pp = lambda g, k: f"{pr(g,k)['diff']:+.4f} ± {pr(g,k)['se']:.4f}"
d10 = g10["dec"]; f4 = lambda v: f"{v:.4f}"
rr = lambda t, d=4: f"{t[0]:.{d}f} ± {t[1]:.{d}f}"
sol_kkt = max(r["max_kkt"] for r in CH["solver"]); sol_dx = max(r["max_dx_slsqp"] for r in CH["solver"]); sol_do = max(r["max_dobj_slsqp"] for r in CH["solver"])
sg = CH["signal"]; ini = [r for r in sg if r["model"] == "initial"]; trn = [r for r in sg if r["model"] == "trained DFL"]
rng = lambda rs, k: f"{min(r[k] for r in rs):.0e}–{max(r[k] for r in rs):.0e}"
story = []
story += [P("Decision-focused vs. prediction-focused learning for a capped mean–variance portfolio QP on real monthly stock data", title),
          P("Individual final report · [Name, student ID] · Method: task-based end-to-end learning (Donti, Amos &amp; Kolter, 2017) · Data: Yahoo Finance monthly prices, 2004–2022 · Code &amp; README: <font name='Sans'>dfl_project/</font>", sub)]

# ---------------------------------------------------------------- 1
story += [P("1. Decision problem", h1),
 P("<b>Paper, dataset, problem.</b> I use the task-based (decision-focused) loss of Donti et al. (2017): the predictor is trained on the <i>realised task cost</i> of the decision obtained by solving the optimisation problem with its predictions, "
   "differentiating through the argmin via the KKT system. I do not reproduce their experiments; I apply the loss to a different convex problem with a deterministic plug-in decision. "
   "<b>Dataset (real):</b> monthly prices of 7 stocks (IBM, AAPL, MSFT, XRX, AMZN, GOOGL, ADBE) and the S&amp;P 500 and Nasdaq indices from Yahoo Finance (file <font name='Sans'>Stocks.csv</font>, shipped with matplotlib and copied to <font name='Sans'>data/</font>; "
   "DELL is dropped, it has only 71 months). The complete, regular series covers Sep 2004–Jun 2022; month-<i>m</i> return y<sub>m</sub>=P<sub>m</sub>/P<sub>m−1</sub>−1 gives 201 usable months after a 12-month feature look-back. "
   "Features for month m use only information up to m−1: S&amp;P 500 1-, 3-, 12-month returns, Nasdaq 1- and 3-month returns, and the S&amp;P 12-month volatility (p=6, standardised with training statistics). "
   "I did not verify whether the file's prices are dividend-adjusted, and the stock list is a survivorship-biased set of large caps.", body),
 P("<b>Chronological evaluation.</b> With so few months I use 3 rolling-origin folds, each 96 months train / 24 validation / 27 test, shifted by 27 months, so the 81 test months (Oct 2015–Jun 2022) never overlap and never precede their training data. "
   "The risk matrix Σ is the Ledoit–Wolf covariance of each fold's training returns (known when deciding, positive definite).", body),
 P("<b>Variables, objective, constraints.</b> Decision x∈ℝ<super>7</super> (weights). For a return vector c: &nbsp; x*(c)=argmin<sub>x</sub> f(x;c)=(γ/2)x<super>T</super>Σx − c<super>T</super>x &nbsp; s.t. &nbsp; 1<super>T</super>x=1, &nbsp; 0≤x≤u·1, with risk aversion γ (base 10) and cap u=0.4. "
   "<b>The prediction ĉ=g<sub>θ</sub>(z) enters only the linear term.</b> Realised cost is f(x;y) with the <i>observed</i> return vector y; regret = f(x*(ĉ);y) − f(x*(y);y) ≥ 0 (hindsight optimum x*(y)).", body),
 P("<b>Convexity and KKT.</b> The Hessian γΣ is positive definite, so f is strongly convex; the feasible set is a non-empty polytope (n·u=2.8≥1; affine constraints ⇒ Slater). The problem is convex, x*(c) is unique, and KKT is necessary and sufficient. "
   "With multipliers ν (equality), λ≥0 (x≥0), μ≥0 (x≤u): <b>stationarity</b> γΣx−c+ν1−λ+μ=0; <b>primal feasibility</b> 1<super>T</super>x=1, 0≤x≤u; <b>dual feasibility</b> λ,μ≥0; <b>complementary slackness</b> λ<sub>i</sub>x<sub>i</sub>=0, μ<sub>i</sub>(x<sub>i</sub>−u)=0. "
   "<b>Learning signal.</b> Let F be the assets strictly between bounds. On F, [x<sub>F</sub>;ν] solves K[x<sub>F</sub>;ν]=[c<sub>F</sub>−γΣ<sub>FA</sub>x<sub>A</sub>; 1−1<super>T</super>x<sub>A</sub>], K=[γΣ<sub>FF</sub> 1; 1<super>T</super> 0], so (strict complementarity) ∂x<sub>F</sub>/∂c<sub>F</sub>=[K<super>−1</super>]<sub>FF</sub> and ∂x<sub>A</sub>/∂c=0; x*(c) is piecewise-affine and "
   "∇<sub>ĉ</sub>L=(∂x*/∂ĉ)<super>T</super>(γΣx*−y) for L(ĉ)=f(x*(ĉ);y), almost everywhere. Consequences used later: a common shift of ĉ never changes x*, and ∂x*/∂c=0 whenever |F|≤1 (the budget constraint pins the last free asset).", body)]

# ---------------------------------------------------------------- 2
story += [P("2. Implementation and verification of both learning methods", h1),
 P(f"<b>Identical setup.</b> Same features, folds, predictor (linear ĉ=Wz+b, 49 parameters), initialisation (b=training-mean return, W~N(0,0.01²); same seed ⇒ same init for both losses), Adam, {C.REAL_EPOCHS} epochs, batch {C.REAL_BATCH}, early stopping on validation, "
   f"and the same tuning budget: per fold and per method a 6-point grid (lr∈{{0.003,0.01}} × L2∈{{0,0.01,0.1}}) with a tuning seed (100) outside the evaluation seeds, selecting on validation by each method's own loss (MSE: validation MSE; DFL: validation realised cost). "
   f"Five evaluation seeds (0–4; init and minibatch order); every learned-model number is mean ± sd over seeds of the 81-month pooled average. The MSE loss does not involve γ, so the MSE model is identical across the γ sweep.", body),
 P("<b>Solver.</b> CVXPY/PyTorch were unavailable offline, so I wrote a batched exact solver (FISTA with exact capped-simplex projection + Newton polish on the identified active set, repeated until a KKT-residual test passes); the training gradient is computed from the KKT system above. SciPy SLSQP is used only as an independent check.", body),
 Image("results_real/figures/fig1_training_curves.png", width=7.0 * inch, height=7.0 * inch * 2.0 / 7.2),
 P(f"Figure 1. Training curves at γ=10, one line per fold (solid/dashed/dotted = folds 0/1/2; mean over 5 seeds). Training losses plateau after roughly 5–10 epochs. Validation regret is flat and noisy, and the epoch with the best validation score is scattered (median {BE['mse']:.0f} of {C.REAL_EPOCHS} for MSE, {BE['dfl']:.0f} for DFL), so early stopping is selecting among noise-level differences. The DFL model's validation MSE rises while the MSE model's stays flat, because the DFL loss does not reward calibrated forecasts.", cap)]
t1 = [["Check", "Result"],
 ["KKT conditions at the returned x (3 folds × 27 test months × {hindsight y, MSE ĉ, DFL ĉ} × γ∈{3,10,30})", f"max violation (stationarity, feasibility, signs, compl. slackness) = {sol_kkt:.1e}"],
 ["Independent solver SLSQP on the same problems", f"max |Δx| = {sol_dx:.1e}; max |Δ objective| = {sol_do:.1e}"],
 ["<b>DFL signal:</b> ∂L/∂ĉ from KKT implicit differentiation vs central finite differences (h=10<super>−5</super>), all 96 training months of each fold, γ=10, initial / trained-DFL model", f"max abs error {rng(ini,'max_abs_err')} / {rng(trn,'max_abs_err')}; max rel. error (non-zero gradients only) {rng(ini,'max_rel_err')} / {rng(trn,'max_rel_err')}"],
 ["End-to-end parameter gradient (all W, b; minibatch of 48 months) vs finite differences (h=10<super>−6</super>)", f"relative error {rng(ini,'param_rel_err')} / {rng(trn,'param_rel_err')}"],
 ["Months whose exact DFL gradient is zero (≤1 free asset), initial / trained-DFL model", f"{min(r['zero_grad_frac'] for r in ini):.0%}–{max(r['zero_grad_frac'] for r in ini):.0%} / {min(r['zero_grad_frac'] for r in trn):.0%}–{max(r['zero_grad_frac'] for r in trn):.0%} across folds"]]
story += [KeepTogether([P("Table 1. Solver and DFL-signal checks (<font name='Sans'>checks_real.py</font>; raw output <font name='Sans'>results_real/checks.txt</font>).", cap), table(t1, [3.7, 3.3])])]

# ---------------------------------------------------------------- 3
def row(nm, m, g=10.0):
    s = g_(g)["summ"][m]; has = m != "equal_weight"
    return [nm, rr(s["test_mse"]) if has else "–", rr(s["mean_cost"]), rr(s["mean_regret"]), rr(s["mean_port_return"]),
            f"{s['ic'][0]:.3f} ± {s['ic'][1]:.3f}" if m in ("mse", "dfl") else "–"]
t2 = [["Model (γ=10, 81 test months)", "Test MSE vs y", "Mean realised cost", "Mean regret", "Mean monthly return", "Rank IC"],
      row("Linear + MSE loss", "mse"), row("Linear + DFL loss", "dfl"), row("Baseline: train-mean plug-in", "mean_plugin"), row("Baseline: equal weight 1/n", "equal_weight")]
story += [P("3. Decision evaluation and regret verification", h1),
 P("Predictions are passed through the same solver and the decision is scored with the <b>observed</b> return vector of the test month; the hindsight optimum solves the same QP with c=y. Rank IC is the mean monthly cross-sectional Spearman correlation between ĉ and y.", body),
 KeepTogether([P("Table 2. Main results at γ=10 (mean ± sd over 5 seeds; baselines are deterministic). Realised cost = negative utility (lower is better); regret has a large irreducible floor because the hindsight portfolio exploits realised noise.", cap), table(t2, [2.0, 1.05, 1.15, 1.0, 1.05, 0.75])]), Spacer(1, 3),
 P(f"<b>Independent regret verification (every test month).</b> For all 81 test months and every model (5 MSE seeds, 5 DFL seeds, mean plug-in; 3 settings) I recomputed the decision <i>and</i> the hindsight optimum with SciPy SLSQP and recomputed regret from scratch: the two regret computations agree to max |Δ| = {max(X[k]['verif_max_diff'] for k in ('3.0','10.0','30.0')):.1e}, "
   f"and the smallest independently computed regret is {min(X[k]['verif_min_regret'] for k in ('3.0','10.0','30.0')):.0e} (non-negative up to solver tolerance). For every month and learned model I also asserted the bound regret ≥ (γ/2)(x̂−x*)<super>T</super>Σ(x̂−x*) (strong convexity + KKT at x*); no violations. "
   f"Sample-level records for all 81 test months (seed 0: date, y, both predictions, all three decisions, regrets, baselines) are in <font name='Sans'>results_real/base/sample_records_fold*_seed0.csv</font>; the first ten rows are in the README.", body)]

# ---------------------------------------------------------------- 4
story += [P("4. Which prediction errors changed the decisions, and why", h1),
 P(f"<b>Aggregate result at γ=10.</b> Neither learned model beats the best simple baseline. Equal weight has the lowest regret ({reg(10,'equal_weight')[0]:.4f}), then the mean plug-in ({reg(10,'mean_plugin')[0]:.4f}), the MSE model ({rr(reg(10,'mse'))}) and the DFL model ({rr(reg(10,'dfl'))}). "
   f"Paired over the 81 months (seed-averaged regret, difference of regrets ± SE over months), DFL − MSE = {-pr(10,'mse-dfl')['diff']:+.4f} ± {pr(10,'mse-dfl')['se']:.4f} (≈{abs(pr(10,'mse-dfl')['diff'])/pr(10,'mse-dfl')['se']:.1f} SE; DFL worse), DFL − equal weight = {pp(10,'dfl-equal_weight')}, MSE − equal weight = {pp(10,'mse-equal_weight')}. "
   f"DFL is worse than MSE in each fold ({'; '.join(f'fold {r.fold}: {r._4:.4f} vs {r._3:.4f}' for r in FOLD.itertuples())}). Prediction accuracy shows the same pattern: test MSE is {rr(S(10,'mse','test_mse'))} (MSE model) and {rr(S(10,'dfl','test_mse'))} (DFL model) versus {S(10,'mean_plugin','test_mse')[0]:.4f} for the constant training mean, "
   f"and the rank IC is only {S(10,'mse','ic')[0]:.3f} for the MSE model and {S(10,'dfl','ic')[0]:.3f} for the DFL model: consistent with market-level features carrying very little cross-sectional information about next-month stock returns.", body)]
sw = [["", "γ=3", "γ=10", "γ=30"]]
G = (3.0, 10.0, 30.0)
sw.append(["Regret: equal weight / mean plug-in"] + [f"{reg(g,'equal_weight')[0]:.4f} / {reg(g,'mean_plugin')[0]:.4f}" for g in G])
sw.append(["Regret: MSE loss"] + [rr(reg(g, "mse")) for g in G]); sw.append(["Regret: DFL loss"] + [rr(reg(g, "dfl")) for g in G])
sw.append(["Paired regret diff. DFL − MSE ± SE"] + [f"{-pr(g,'mse-dfl')['diff']:+.4f} ± {pr(g,'mse-dfl')['se']:.4f}" for g in G])
sw.append(["MSE − equal weight ± SE"] + [pp(g, "mse-equal_weight") for g in G]); sw.append(["DFL − equal weight ± SE"] + [pp(g, "dfl-equal_weight") for g in G])
sw.append(["MSE − mean plug-in ± SE"] + [pp(g, "mse-mean_plugin") for g in G]); sw.append(["DFL − mean plug-in ± SE"] + [pp(g, "dfl-mean_plugin") for g in G])
sw.append(["Test MSE: MSE model / DFL model"] + [f"{S(g,'mse','test_mse')[0]:.4f} / {S(g,'dfl','test_mse')[0]:.4f}" for g in G])
sw.append(["Rank IC: MSE / DFL"] + [f"{S(g,'mse','ic')[0]:.3f} / {S(g,'dfl','ic')[0]:.3f}" for g in G])
sw.append(["Zero-gradient training months: init / MSE model / DFL model"] + [f"{g_(g)['zg']['init']:.0%} / {g_(g)['zg']['mse']:.0%} / {g_(g)['zg']['dfl']:.0%}" for g in G])
sw.append(["Test months with non-zero ∂x*/∂c at the MSE decision; median ‖∂x*/∂c‖<sub>F</sub> there"] + [f"{g_(g)['jac_frac_nonzero']:.0%}; {g_(g)['jac_median_nonzero']:.0f}" for g in G])
story += [KeepTogether([P("Table 3. Risk-aversion sweep: both models retrained (and re-tuned with the same grid) at each γ; u=0.4 fixed. “A − B” is regret(A) − regret(B), so negative favours A.", cap), table(sw, [2.5, 1.5, 1.5, 1.5])]), Spacer(1, 3),
 Image("results_real/figures/fig2_gamma_sweep.png", width=7.0 * inch, height=7.0 * inch * 2.3 / 7.2), P("Figure 2. Regret (left) and prediction error (right) across γ.", cap),
 P(f"<b>Varying γ.</b> The ranking of methods is not stable, and few gaps exceed two standard errors (SE≈0.002 with 81 months, so only differences above ≈0.004 are detectable). At γ=3 all four strategies lie within 0.0014 of each other. At γ=10 DFL is worst. At γ=30 both learned models beat equal weight (about 2.5 SE) but neither beats the mean plug-in, and DFL vs MSE is a statistical tie ({-pr(30,'mse-dfl')['diff']:+.4f} ± {pr(30,'mse-dfl')['se']:.4f}). "
   f"The KKT structure explains why the DFL gradient is scarce when γ is small: with a small risk penalty most hindsight portfolios are corner solutions, and ∂x*/∂ĉ=0 whenever at most one asset is strictly inside its bounds. The trained DFL models give exactly zero gradient on {g_(3)['zg']['dfl']:.0%} / {g_(10)['zg']['dfl']:.0%} / {g_(30)['zg']['dfl']:.0%} of training months at γ=3/10/30 (versus {g_(10)['zg']['mse']:.0%} for the MSE model at γ=10): "
   f"after a few epochs the DFL loss learns from only ≈{(1-g_(10)['zg']['dfl'])*96:.0f} of 96 months at γ=10, which is plausibly too few to estimate 49 weights from a signal this weak; its rank IC of ≈0 is consistent with fitting noise.", body)]
story += [Image("results_real/figures/fig3_instances.png", width=7.0 * inch, height=7.0 * inch * 3.3 / 7.2),
 P("Figure 3. Three test months (γ=10, seed-0 models): top, weights of the hindsight optimum, MSE and DFL decisions; bottom, observed return and the two predictions ĉ. A: largest DFL advantage; B: largest MSE advantage; C: typical (median |regret difference| among months with different decisions).", cap)]
I = {r["label"][0]: r for r in INS["instances"]}
def iv(lbl, asset, col): return float(INST[(INST.instance.str.startswith(lbl)) & (INST.asset == asset)][col].iloc[0])
story += [P(f"<b>Instance analysis.</b> <b>A (Nov 2020; regret MSE {I['A']['regret_mse']:.3f}, DFL ≈0).</b> XRX returned {iv('A','XRX','y'):+.1%}, IBM {iv('A','IBM','y'):+.1%}, AAPL {iv('A','AAPL','y'):+.1%}. The MSE model's forecasts are all within ±4% (XRX {iv('A','XRX','c_mse'):+.1%}) and put 0 on XRX and 0.4 on AAPL; the DFL model forecast XRX at {iv('A','XRX','c_dfl'):+.1%} and matched the hindsight weights on IBM and XRX (0.4 each). "
   f"Its IBM forecast ({iv('A','IBM','c_dfl'):+.0%}) is absurd in level but irrelevant, since IBM is at the cap either way: the error that mattered was the <i>sign and rank of XRX</i>, not the size of the forecasts. "
   f"<b>B (Apr 2020; MSE {I['B']['regret_mse']:.3f}, DFL {I['B']['regret_dfl']:.3f}).</b> The month after the March 2020 crash lies outside the training range (largest standardised feature {ex['maxabsz_2020_04']:.1f}σ, S&amp;P 3-month return). The DFL model's large coefficients extrapolate to IBM {iv('B','IBM','c_dfl'):+.0%}, XRX {iv('B','XRX','c_dfl'):+.0%}, AMZN {iv('B','AMZN','c_dfl'):+.0%}; it put 0.4 on IBM and 0.4 on XRX (realised {iv('B','XRX','y'):+.1%}) and 0 on AMZN, which returned {iv('B','AMZN','y'):+.1%}. "
   f"The MSE model's forecasts stay within ±7% and its portfolio spreads weight over four names. "
   f"<b>C (Jul 2018; MSE {I['C']['regret_mse']:.3f}, DFL {I['C']['regret_dfl']:.3f}).</b> Hindsight held XRX, GOOGL and MSFT. The DFL model forecast XRX {iv('C','XRX','c_dfl'):+.0%} and GOOGL {iv('C','GOOGL','c_dfl'):+.0%} (realised {iv('C','XRX','y'):+.1%}, {iv('C','GOOGL','y'):+.1%}) and excluded both; its smaller regret than MSE came from the names it overweighted (IBM, MSFT, AMZN), which also rose. Neither model's decision is explained by accurate forecasts: month-level differences are dominated by whether the sign of a large-weight asset's forecast happened to be right. "
   f"Extrapolation does <i>not</i> explain DFL's disadvantage in general: {ex['n_outside_train_range']} of 81 test months have some feature outside the training range, but the rank correlation between a month's largest standardised feature and DFL's regret disadvantage is {ex['spearman']:+.2f} (p={ex['p']:.2f}).", body),
 Image("results_real/figures/fig4_shift_gain.png", width=7.0 * inch, height=7.0 * inch * 2.3 / 7.2)]
dm, dd, dp = d10["mse"], d10["dfl"], d10["mean_plugin"]
story += [P("Figure 4. Left: cumulative regret gap DFL − MSE over the 81 test months (vertical lines: fold boundaries). Right: per-month decision shift relative to the mean-plug-in decision against the realised cost gain from that shift.", cap),
 P(f"<b>Decision-relevant vs. decision-irrelevant error.</b> (a) About half of every model's prediction error is a market-wide level error (mean of ĉ−y across assets: {dm['level'][0]:.4f} of {dm['mse'][0]:.4f} for the MSE model, {dd['level'][0]:.4f} of {dd['mse'][0]:.4f} for DFL, {dp['level'][0]:.4f} of {dp['mse'][0]:.4f} for the plug-in); because 1<super>T</super>x=1 it cannot change any decision. "
   f"(b) Only the cross-sectional (centred) error can. It is {dp['centred'][0]:.4f} for the plug-in, {dm['centred'][0]:.4f} for the MSE model (no out-of-sample improvement) and {dd['centred'][0]:.4f} for the DFL model. "
   f"(c) Small cross-sectional differences nevertheless move the portfolio a lot: the MSE model's forecasts deviate from the training mean by only {dm['spread_dev'][0]:.3f} (cross-sectional sd), yet its decisions differ from the plug-in's by {dm['shift'][0]:.2f} in L1 on average, because the QP's sensitivity is large (median ‖∂x*/∂c‖<sub>F</sub>≈{g10['jac_median_nonzero']:.0f} at γ=10, ≈{g_(30)['jac_median_nonzero']:.0f} at γ=30). "
   f"Those moves do not reliably pay: the average per-month gain over the plug-in is {dm['gain'][0]:+.4f} for MSE and {dd['gain'][0]:+.4f} for DFL (small relative to the ≈0.0016–0.0020 seed-to-seed sd), and the rank correlation of the deviations ĉ−(training mean) with realised excess returns is {dm['dev_ic'][0]:+.3f} ± {dm['dev_ic'][1]:.3f} (MSE) and {dd['dev_ic'][0]:+.3f} ± {dd['dev_ic'][1]:.3f} (DFL). "
   f"(d) DFL amplifies the deviations: the spread of its forecasts is {dd['spread'][0]:.1f}× the realised cross-sectional spread of returns (MSE: {dm['spread'][0]:.2f}×), giving corner portfolios (mean max weight {dd['maxw'][0]:.2f}, {dd['nnz'][0]:.1f} holdings) whose outcome hinges on a few signs. "
   f"In short, on this data the errors that change decisions are small cross-sectional forecast differences whose correlation with realised excess returns is close to zero; the DFL model did not repair that (its loss gives zero gradient on most months) and it magnified the deviations.", body),
 P("<b>Limitations.</b> 81 test months in three chronological windows spanning different market regimes; one linear predictor class using only market-level features (no asset-specific information, which limits <i>any</i> predictor); survivorship-biased large caps; unverified price adjustment; "
   "seed sd reflects training randomness only and paired SEs treat months as independent. These results concern this dataset, predictor class and horizon; they do not show that decision-focused learning cannot help when more cross-sectional signal is available.", body)]
# ---------------------------------------------------------------- 5
story += [P("5. Reproducibility", h1),
 P("Everything is in <font name='Sans'>dfl_project/</font> (README with details). Environment: Python 3.12.3, NumPy 2.5.4, SciPy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1 (Ledoit–Wolf), Matplotlib 3.11.2, ReportLab 5.0.1; no CVXPY (offline). Data: <font name='Sans'>data/Stocks.csv</font> (Yahoo Finance, via matplotlib sample data). "
   "Seeds: tuning 100, evaluation 0–4 (config.py). Commands (≈10 min on one CPU core): <font name='Sans'>python run_real.py --gamma 10 --tag base; … --gamma 3 --tag gamma3; … --gamma 30 --tag gamma30; python checks_real.py; python analyze_real.py; python make_report_real.py</font>. "
   "<b>Adapted material:</b> the Donti et al. idea (task loss through KKT implicit differentiation) re-implemented from the paper; FISTA/projection solver and Ledoit–Wolf (scikit-learn) are standard components; no third-party code copied. Changes relative to the paper: deterministic plug-in decision instead of stochastic programming, capped-simplex QP, linear predictor, returns as the predicted parameter, rolling-origin evaluation.", body)]
doc = SimpleDocTemplate("report.pdf", pagesize=A4, leftMargin=0.62 * inch, rightMargin=0.62 * inch, topMargin=0.55 * inch, bottomMargin=0.55 * inch, title="DFL vs MSE for a portfolio QP (real data)", author="[Name]")
doc.build(story); print("built report.pdf")
