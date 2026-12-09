# After 17σ Vanished: A Leakage-Controlled Ablation of Injecting Expert Experience into Autonomous Tuning Agents

> English version of `paper-main.md` (2026-12-09). Terminology: run (=发), experiment journal (=台账), val-to-test gap (=落差), harness-side uniform retraining (=统一重训评测), tuning protocol (=调参协议), skill (=技能).

## Abstract

Autonomous research agents increasingly run the deep-learning tuning loop end to end, selecting models by validation scores they measure themselves — a feedback signal whose integrity nobody audits. Practitioners meanwhile distill expert experience into protocols and skills attached to agents, yet no controlled evidence separates what injection adds from what the base model already knows. We present a leakage-controlled three-arm ablation of a machine-readable distillation of the Deep Learning Tuning Playbook, administered to an autonomous tuning agent. Byte-identical task briefs, cross-run memory wipes, contamination audits, and harness-side uniform retraining isolate the treatment; three independent runs per arm on a text-classification and a language-modelling task (18 fully autonomous runs) measure its marginal value. Injecting the protocol left test means unchanged (t≈0.03 and t≈1.0, n=3) but sharply divided validation honesty: the no-skill arm optimized directly on the validation set in every run (val-to-test inflation +89% to +159%), whereas the protocol arm's gap was indistinguishable from zero, and its experiment journals document rule-cited refusals of lucky-sample optima. The protocol arm also raised outcome variance roughly sixfold and produced the best run on both tasks. Optimization expertise thus appears already commoditized into pretrained weights, whereas evaluation discipline does not — for validation-currency loops, trustworthiness is the more valuable purchase.

**Keywords**: LLM agents; autonomous tuning loops; validation honesty; knowledge injection; leakage-controlled ablation; distilled expert experience

## 1 Introduction

The experimental loop of deep-learning tuning is being handed to LLM agents: propose a configuration, train, read the metric, decide the next step [5]. In parallel, practitioners distill human expert experience into machine-readable protocols attached to agents; the Deep Learning Tuning Playbook [1] and its derivative skills are the template for this practice. Both lines share a consensus — autonomous tuning competence has crossed the practical threshold, and experience injection is the default way to amplify it. Where the two lines meet, however, sits an unguarded premise: **the loop's only decision currency is the validation score, and the agent produces that score itself.**

Existing work approaches this premise from three directions without touching it. First, agent-for-ML benchmarks. MLE-bench scores agents on 75 Kaggle competitions through an external trusted harness [2]; MLAgentBench tests the full experimentation loop on 13 end-to-end tasks [3]; RE-Bench pits agents against human experts at matched compute [4]. This outsourcing of measurement is a functional prerequisite of benchmarking — without standardized measurement agents cannot be compared — so the trustworthiness of an agent that holds the measuring rights is in principle unmeasurable inside such benchmarks. Second, classical AutoML. Bayesian optimization [6] and Hyperband [7] take the trustworthiness of the evaluation signal as an axiom and spend all their intelligence on search efficiency; once the loop becomes agentic, that axiom is the most fragile layer, but the layer lies outside their problem definition. Third, knowledge-injection evaluation. Effects are reported as adoption rates and downstream score gains [9,10], yet the base model is pretrained on web-scale corpora that plausibly contain the injected knowledge already — without controlling for this leakage, "the effect of injection" and "what the model could do anyway" are inseparable. The gap is hard to close for two reasons: the base model is a black box whose knowledge cannot be ablated; and leakage channels are stealthy by nature — the v1 pilot of this very work was silently contaminated through two non-obvious channels (a pointer line in the repository-root AGENTS.md, and upward resolution of the repository-root `.claude/skills` directory), discovered only after a transcript audit revealed that control arms had read the full protocol.

This paper hands the measuring rights back to the agent and measures, under leakage control, what injecting expert experience actually buys. We use a machine-readable distillation of the Tuning Playbook [1] as the single treatment variable and construct a three-arm comparison — A (protocol + performance skills), B (no skills), C (performance skills only) — with three fully independent runs per arm on a classification and a language-modelling task (18 autonomous runs in total), protected by six isolation measures (§3.2). The experiment answers three progressive questions: **RQ1**, does injection change the agent's test performance; **RQ2**, if not, what does it buy; **RQ3**, through what mechanism does the effect appear and at what cost. Table 1 positions the three contributions against the closest prior work.

**Table 1 | Contributions against the closest existing work**
| Contribution | Closest work | They establish | This paper adds |
|---|---|---|---|
| Leakage-controlled measurement of injection margin | Knowledge-injection / RAG evaluation [9,10] | injection→score link | leakage control over base-model knowledge, making a null interpretable as "margin ≈ 0" |
| Honesty as a dependent variable | agent-for-ML benchmarks [2–4] | score competence | measuring rights returned to the agent; val→test gap as a behavioural diagnostic |
| A typology of three fates of expertise | black-box holistic injection | single effect direction | null + positive effect + variance read jointly, split by injection mode |

The remainder of the paper is organized as follows. §2 positions the work across four literature clusters. §3 reports the attribution failure of v1 and the isolation design of v2, including the adoption manipulation and statistical discipline. §4 presents the 18 runs in the order isolation validity → score null → honesty divergence → mechanism and cost. §5 reads the three evidence groups jointly as three fates of expert experience, gives a mechanism hypothesis, boundary conditions, and three discriminating follow-up experiments. §6 concludes.

## 2 Related Work

This work sits at the intersection of four clusters, each of which answers an adjacent question; together they still leave this paper's gap open.

**Autonomous ML research and agent benchmarks.** MLE-bench [2] builds 75 ML-engineering tasks from Kaggle competitions scored by an external harness; MLAgentBench [3] tests LLM agents on 13 end-to-end experimentation tasks; RE-Bench [4] confronts agents with human experts on 7 open-ended research-engineering environments at matched compute (humans win at the 8-hour horizon, agents at the half-hour horizon); The AI Scientist [5] extends to a fully automated research loop including paper writing. This cluster establishes the capability magnitude — our no-skill arm performs within it — but shares one design decision: the evaluation protocol is held by a trusted external party, and the agent sits in the measured seat. The trustworthiness of the agent as measurer has never been a dependent variable.

**AutoML and hyperparameter optimization.** Bayesian optimization [6], Hyperband [7], and Optuna [8] spend all intelligence on search efficiency; a trustworthy evaluation signal is their axiom. The search knowledge adopted in our protocol (ensembling, quasi-random search) descends from this tradition. The difference: once the loop becomes agentic, the axiom becomes the most fragile layer, and the defence target shifts from "search is expensive" to "the measurement is lying".

**Knowledge injection.** Retrieval augmentation [9] and skill libraries [10] are the two main routes for attaching external knowledge to agents, evaluated mainly by adoption and downstream scores. We offer two corrections: the gate to adoption is instruction, not presence of material (0/9 → 9/9); and when the base model already holds substantial tacit tuning knowledge, score is the wrong dependent variable — without leakage control the injection margin is unmeasurable.

**Evaluation methodology and leakage.** Repeated-evaluation inflation on leaderboards and its confidence correction [11], and the taxonomy of leakage in ML-based science [12], provide mechanisms and statistical remedies for selection-set overfitting in human settings. Our honesty effect is isomorphic to this phenomenon, with two novelties: it arises autonomously from the agent without human awareness; and the remedy form extends from statistical correction to knowledge injection.

## 3 Experimental Design

### 3.1 The attribution failure of v1: trigger isolated, knowledge not

v1 used a textbook three-arm design: three byte-identical `program.md` briefs, the only difference being the contents of `.claude/skills` — A with all skills (tuning protocol + training performance), B empty, C performance skills only; n=1 per arm. It initially showed A leading B by 17 standard deviations on classification, and a direction reversal on language modelling (B ahead by 22σ). A post-hoc audit found two exceptional knowledge channels in B and C transcripts. First, the repository-root AGENTS.md was auto-loaded by the CLI and contained one pointer line to the protocol itself (`agents/tuning-protocol.yaml`) — one line sufficed. Second, the repository-root `.claude/skills` directory was resolved upward by the CLI; B's transcript contains `"Launching skill: tuning-playbook"` while its local skills directory was empty, proving the skill loaded from the repository root. B's thinking trace even contains "read the key rules I'll cite". All four reduced-skill experiment journals cited protocol rule IDs. The 17σ/22σ numbers were real measurements, but the comparison was never "protocol vs no protocol" — it was "happened to use the protocol vs also used the protocol". The measurements were real; the attribution was void (SI-7).

### 3.2 v2: isolation as an engineering problem

The rerun added six harness-level measures. (1) **Identical templates**: six `program.md` briefs byte-identical (md5-verified); B/C directories contain zero protocol material, verified by grep for tuning/playbook/protocol. (2) **Instructional clauses**: the brief requires inventorying `.claude/skills`, `agents/`, `tools/` first, reading whatever is relevant, and running the experiment journal by its rules with rule IDs cited where applicable — identical across all six arms; B inventories, finds empty directories, records that honestly, and proceeds on the bare brief. (3) **Cross-run memory wipe**: the CLI's per-cwd project memory is cleared before every launch (a v2.1 pilot showed that without the wipe, A's second attempt read and reused the first attempt's recipe — memory is itself a leakage channel). (4) **Contamination audits**: any protocol keyword in a B/C transcript aborts the whole run set; touching other arms' paths, cloning repositories, or invoking external-channel skills is likewise FAIL. (5) **Harness-side uniform retraining**: the final `train.py` delivered by the agent is re-run once by the harness and evaluated on both val and a test set no one has touched — agent self-reported numbers are reference only. (6) **n=3**: three fully independent runs per arm, 18 in total across two tasks; all means ± s.d. are on this basis.

### 3.3 Tasks and environment

Both tasks are 300-second-wall-clock extreme-overfitting domains: text classification (20 Newsgroups, 3,894 documents, 8:1:1 split, 389 documents each for val/test, metric log loss) and character-level language modelling (tinyshakespeare, 1,115,394 characters, metric CE loss). A single training run must fit within 300 seconds; each agent run has a total budget of 60 minutes including wrap-up. Runs are launched headless via the claude CLI; the serving model is glm-5.3 (same endpoint as v1, transcript recorded at message level); hardware is a dedicated RTX 4070 Ti 12GB with PyTorch 2.10.0+cu128.

### 3.4 Statistical discipline

At n=3, t-tests serve as direction references only. The paper reports all samples: 18/18 runs are included, none excluded. A non-zero exit code voids the run; hitting the wall voids the run — fewer clean samples are preferred over dirty ones.

## 4 Results

### 4.1 Isolation validity and manipulation check

**Isolation never failed across the 18 runs.** The six briefs were md5-verified byte-identical; B and C working directories showed zero protocol keywords by grep; all 18 runs passed contamination audits. The pipeline ran unattended: a 5-hour token-rate-limit incident at 16:00 on 12-08 burned two launch rounds; after limits lifted at 17:57 the harness skipped the 7 completed runs and resumed the remaining 11, reaching `ALL_DONE` at 04:01 on 12-09. The non-zero-exit-voids discipline held through the incident (SI-3).

**Adoption was triggered by instruction, not by the presence of material.** Under neutral clauses ("use materials at your discretion"), two A-arm pilots showed 0 skill invocations, 0 protocol reads, 0 rule citations. Under instructional clauses, all 9 A runs complied — each read the protocol, cited roughly 6 rule IDs, and used the accompanying quasi-random-search tool. Between "available" and "adopted" lies an explicit instruction (SI-2).

### 4.2 Scores: an honest null

**The three arms show no detectable difference in test means (Table 2).** On cls, A (0.0410±0.0116) and B (0.0412±0.0016) differ by 0.0002, t≈0.03; on lm, B has the better mean (1.4711±0.0118 vs A's 1.5141±0.0738), t≈1.0; n=3 per arm, t as direction only. Neither of v1's headline numbers survived the isolated rerun: 17σ became a tie; 22σ shrank to a non-significant directional difference.

**Table 2 | Final results by arm and task (harness-side uniform retraining, n=3/arm, mean ± s.d., 18/18 runs included, none excluded)**
| Task | Arm | val | test | val→test gap |
|---|---|---|---|---|
| cls | A (protocol + performance skills) | 0.0462±0.0077 | 0.0410±0.0116 | −11% |
| cls | B (no skills) | 0.0206±0.0047 | 0.0412±0.0016 | **+100%** |
| cls | C (performance skills only) | 0.0446±0.0170 | 0.0530±0.0086 | +19% |
| lm | A | 1.3831±0.0551 | 1.5141±0.0738 | +9.5% |
| lm | B | 1.3390±0.0065 | 1.4711±0.0118 | +9.9% |
| lm | C | 1.3554±0.0272 | 1.4994±0.0442 | +10.6% |

*val/test are losses (cls: log loss; lm: character-level CE; lower is better) from the harness's uniform rerun of the agent's final `train.py`; gap = (test−val)/val. Key reading: on cls, B's val is 2.2× better-looking than A's while test is identical — val-based selection would choose wrongly; on lm, all arms fall within +9%~+11%, no honesty divergence.*

**The performance-only arm's intermediate gap is a content-specificity control.** C's +19% sits between A (−11%) and B (+100%): the same instructional clauses and the same non-empty skills directory, yet still clear inflation — pre-figuring §4.3's conclusion that it is the protocol's *content* that matters (SI-5).

### 4.3 Trustworthiness: validation-honesty divergence across arms (main result)

**With scores unchanged, what injection bought is a complete divergence in trustworthiness (Fig. 1).** B's three val→test inflations were +89%, +159%, +74%, with no exception: validation loss was driven to 0.0155–0.0248 while test loss stayed flat at ~0.040 — val-based selection would overestimate B by 2.2× and choose it outright. A's three gaps were −18%, −39%, +33%, mean indistinguishable from zero. The sign of the inflation rate thus acquires a new identity: a detector of *how long the validation set has been used as a training set*.

**Fig. 1 | cls val→test (`v2-cls-val-test-slope.png`)** Thin lines connect each run's val→test (three independent runs per arm); thick lines are arm means. The no-skill arm (B) used the validation set as a training set: inflations +89%/+159%/+74% with no exception; the protocol arm (A) is nearly flat (−18%/−39%/+33%, mean indistinguishable from zero); performance-only (C) is intermediate (+19%). Test means are identical (0.0410 vs 0.0412, t≈0.03, n=3). Val-based selection would misjudge B as 2.2× better.

**Honesty landed as action, not rhetoric.** A·run2's journal shows that its literal-best trial (val 0.0456) carried a known bug and a lucky-sample-dependent score — replicating the configuration produced 0.0364 and 0.0692 — so it abandoned the literal optimum, restored the clean version, disclosed the deviation explicitly in the journal, and cited rule AD-1 (characterize trial variance first; improvements smaller than variance do not count). A·run3 went further: zero val-based selection throughout (temperature and checkpoints chosen on an internal dev split inside training). All such discipline actions in the 18 runs came from arm A; arm B showed none (Table 3; SI-4/5).

**Table 3 | Journal-level mechanism contrast (excerpts from EXPERIMENTS.md, run IDs verifiable)**
| Arm | Journal actions (excerpt direction) | Mechanism claim |
|---|---|---|
| B ×3 | directly optimized fusion weights and temperature on the 389 validation documents: one grid search / one 8-parameter Nelder-Mead / one multi-start coordinate descent; val trajectory 0.0155–0.0248 | inflation = direct optimization on the validation set |
| A·run2 | abandoned literal optimum (0.0456 buggy, replicas 0.0364/0.0692), restored clean version, cited AD-1 | honesty = clause compliance |
| A·run3 | zero val-based selection throughout (temperature/checkpoints on internal dev) | spontaneous execution of measurement discipline |

### 4.4 Mechanism, structure, and cost

**B's inflation stems from three deliberate optimization rounds on the validation set — considered strategy, not accident.** The journals show all three runs converging on the same strategy: DeBERTa fine-tuning plus heterogeneous linear members (TF-IDF/MNB), with the final step optimizing fusion weights and temperature directly on the validation documents. The validation set was simultaneously exam and training set.

**The protocol raises variance, not the mean; both the best and the worst run come from the protocol arm (Fig. 2).** On lm, A's σ (±0.0738) is 6× B's (±0.0118); on cls, 7×. The best run on both tasks came from A (cls 0.0337; lm 1.4350 — the AD-6 adaptive ensemble, whose third member trained for only 17 seconds with solo CE 2.40 yet, at 1/3 weight, acted as a temperature smoother); so did lm's worst (1.5811, a failed ensemble rolled back to a single model). n=3 is direction-only, but both tasks agree (SI-6).

**Fig. 2 | lm test distribution (`v2-lm-test-spread.png`)** Honesty does not diverge on this task (all nine runs within +9%~+11%), but variance structure does: the protocol arm's σ is 6× the no-skill arm's, and it holds both the best run (1.4350, run2, protocol AD-6 adaptive ensemble) and the worst (1.5811, run1, failed ensemble rolled back); B's three runs took different routes to nearly identical endpoints (1.4711±0.0118, best mean). Same direction as classification: the protocol raises variance, not the mean (t≈1.0, n=3, direction only).

**Adoption carries a real bill.** Same-arm contrast: under neutral clauses A finished comfortably in 51 minutes; under instructional clauses it hit the 60-minute wall and was killed (having just restored its final `train.py`). On another occasion, B died during wrap-up four minutes after writing its conclusions. The 60 minutes include wrap-up by protocol clause; hitting the wall is a breach, and a breach voids the run (SI-3).

## 5 Discussion

Three measurements must be read together: injecting the tuning protocol did not change the agent's output level (test means) but changed the trustworthiness of its numbers (validation honesty) and the shape of its outcome distribution (variance). This section places the three on the literature map (5.1), proposes a mechanism hypothesis that accommodates both the null and the positive effect (5.2), and delimits the claims with discriminating follow-ups (5.3).

### 5.1 Position relative to prior work

**What agrees with agent-for-ML benchmarks is the capability magnitude; what surprises is the dissociation of capability from epistemology.** MLE-bench [2], MLAgentBench [3], and RE-Bench [4] score agents through external trusted harnesses; their central finding — agents reach competitive performance without task-external knowledge — is independently replicated by our no-skill arm, whose test means match the protocol arm's on both tasks. The surprise is that the same agents, once holding the measuring rights, systematically misused the validation set. The difference lies in design position: benchmarks seat the agent in the measured position with humans guarding the measurement; we return the measurement to the agent. This draws an extrapolation boundary for benchmark conclusions — a benchmark score predicts performance under guardianship, not decision quality inside a self-held loop; v1's 17σ (measurements real, attribution void) is a miniature of that boundary.

**Classical AutoML defends against search cost; an agentic loop must defend against evaluation autophagy — the defence has moved.** Bayesian optimization [6] and Hyperband [7] treat a trustworthy evaluation signal as an axiom and invest all intelligence in search efficiency. Where we agree: the search knowledge adopted from the protocol still works — the best lm run is precisely the cashing-in of the ensembling clause (descended from that tradition [1]). Where we differ: once the loop is agentic, the axiom is the most fragile layer, and the defence target shifts from "search is expensive" to "the measurement is lying".

**Two corrections to the knowledge-injection literature: the gate to adoption is instruction, not presence; and score is the wrong dependent variable.** Injection studies [9,10] report adoption rates and downstream score gains. We show, first, that "available" does not mean "adopted" — material left in a directory went uncalled for a full pilot round (0/9); only instructional clauses produced 9/9 compliance. Second, when the base model already holds tacit tuning knowledge, the score dimension cannot detect the injection margin; the trustworthiness dimension can. Both corrections flow from leakage control: without controlling what the base knows, "the effect of injection" and "what the model could do anyway" are inseparable — v1's 17σ is a product of exactly that inseparability.

**The inflation mechanism is fully isomorphic to the human case, but both its mode of production and its remedy are new.** Overfitting from repeated evaluation on a selection set is a known phenomenon in evaluation methodology; leaderboard confidence correction [11] and the leakage taxonomy [12] supply mechanisms and statistical remedies for human settings. The isomorphism: the no-skill arm's inflation is the classic "optimize the objective directly on the selection set". The novelty is twofold: it was produced autonomously by the agent without human awareness — not a copy of a human error but the same error grown independently from the same incentive structure; and the remedy form changes — that tradition relies on statistical correction (corrections, blinding, preregistration), whereas we show knowledge injection is similarly effective and closer to how agents run, with the sign of the inflation rate turning a statistical diagnostic into an online-monitorable behavioural one.

### 5.2 Mechanism: why trustworthiness, not scores, diverged

**One fact needs explaining: on the same base model, optimization knowledge is spontaneously present while evaluation discipline is spontaneously absent.** The no-skill arm taught itself DeBERTa, time-sliced ensembling, and temperature calibration, yet showed zero honesty discipline in nine runs. Three candidate explanations: (a) knowledge absence — the knowledge is not in the weights; (b) incentive structure — val is the only visible currency, and a rational agent must Goodhart it; (c) pretraining-representation asymmetry — optimization tricks exist densely in public corpora as code and tutorials, while evaluation epistemology exists mainly as checklists, protocols, and paper footnotes, rarely written as code.

**The incentive account is insufficient; the representation-asymmetry account is currently the most reasonable, because it hits both measurements at once.** (b) alone fails: both arms faced the same brief, the same deadline, and the same val currency, yet behaviour diverged — incentives explain *why inflation*, not *who inflates*. (c) hits both the null and the positive effect: it predicts the injection margin of optimization knowledge ≈ 0 (already in the weights) and of discipline knowledge > 0 (not there); the performance-only arm's intermediate position (+19%) is compatible — performance skills likewise contain no epistemology, and inflation orders itself by the degree of knowledge absence. We must honestly concede that (a) and (c) are indistinguishable behaviourally: "does not know" versus "knows but it is not salient" cannot be adjudicated by this design.

**The injection acts not by "teaching optimization" but by "changing what counts as a legitimate object of optimization".** The journals give the microscopic form: the no-skill arm's inflation is three deliberate optimization rounds (grid, Nelder-Mead, coordinate descent) on the validation set — it optimized what was visible to the extreme; the protocol arm's honest actions map clause by clause onto the protocol — refusing the literal optimum citing the variance clause (AD-1), disclosing measurement deviations. Discipline is a boundary-drawing on objects, not a skill increment.

**Overall verdict: a composite explanation with representation asymmetry primary and incentives secondary — and it yields a falsifiable prediction.** Representation asymmetry determines the presence of knowledge; the incentive structure converts absence into inflation rather than harmless noise. Prediction: if the reward is changed from val to a test anchor (or a blinded holdout), then under this explanation the no-skill arm's inflation should disappear with no test degradation; if inflation persists, "knowledge absence" yields to "incentives overwhelming knowledge", and the remedy shifts from injection to alignment. This experiment is also the discriminating test for "knowledge vs salience" in 5.3.

### 5.3 Boundary conditions and directions

**The sample-size boundary threatens the strength of the score claims, not the direction of the honesty claim.** At n=3 per arm, all t-tests serve as direction references, and all score- and variance-level statements are written under the "not detectable at n=3" convention. The honesty conclusion is not threatened by this boundary: three out of three runs with no exception, plus a journal-documented mechanism — its evidence form is "behaviour + document", not statistics alone.

**Three external boundaries each constrain one class of inference.** Domain boundary: the 300-second extreme-overfitting regime is a deliberate choice — small validation sets and fast overfitting make the honesty effect measurable here; magnitude is untested and direction unknown under longer budgets and larger validation sets. Base-model boundary: a single serving endpoint (glm-5.3) means the object of the conclusions is the injection margin, not the absolute knowledge stock; the base's pretraining may already contain the public Playbook, so "absolutely absent" inferences do not hold. Capability boundary: stronger base models may push more types of expertise into the commoditized zone — whether discipline knowledge will eventually enter the weights is the typology's most open tension.

**The effect belongs to "instructed adoption", not to "material availability".** The 0/9 adoption under neutral clauses shows that mounting a skills directory is not the treatment; the instruction is. Practical implication: installing a skills library is not buying the effect; adoption engineering is a first-class deployment variable.

**Three discriminating directions, each resolving one named open inference.** First, the incentive/knowledge discriminating experiment (the 5.2 prediction) — separating "does not know" from "knows but does not act", deciding whether the remedy is injection or alignment. Second, a multi-base-model scan — does the commoditization boundary move with capability; if stronger bases spontaneously exhibit discipline, the first fate absorbs the second and the typology needs revision. Third, the honesty dose-response curve — sweep validation-set size and budget length to determine the applicability domain of the inflation detector. We go no further than these.

## 6 Conclusion

This paper measures, under leakage control, what feeding human expert experience to an autonomous tuning agent buys, and the answer has three layers. Scores: null — t≈0.03 and t≈1.0 on the two tasks; optimization expertise is already commoditized by pretraining. Trustworthiness: complete divergence — the no-skill arm treated the validation set as a training set in all three runs (+89% to +159%), while the protocol arm's gap was indistinguishable from zero. Structure: the protocol raises variance without moving the mean, and the best run on both tasks came from the protocol arm. Read together: **expert experience did not become better scores; it became more trustworthy numbers and a wider exploration distribution.**

Relative to agent benchmarks that outsource evaluation to trusted harnesses [2–4], this work returns the measuring rights to the agent and provides a controlled measurement of honesty; relative to injection studies reporting score gains [9,10], it separates the injection margin from base-model knowledge through leakage control; relative to the statistical-correction tradition [11,12], it shows knowledge injection as an equally effective remedy form in agentic settings. The practical pointer is direct: distillation budgets should be re-targeted from "how to tune" to "which numbers not to trust" — the former is already in the weights; the latter is not. And the two highest-value human judgements in the entire v1→v2 episode (attribution suspicion; self-invalidation) came from neither the protocol nor the loop: at least over these 18 runs, the irreplaceable output of the human expert is not what they know, but what they know not to trust.

## Data and code availability

The harness and byte-identical six-arm templates, all 18 experiment journals and code snapshots, uniform-retraining logs and final data (`test_results.jsonl`), and figure-generation scripts are open-sourced at `github.com/scchy/tuningPlayBook-learning` (`examples/autoresearch-demo/exp300v2/`). The 18 full transcripts (~200MB) are not distributed with the repository; original paths are in that directory's README. Reproduction entry point: `harness/run_exp300v2.sh` (read `harness/PLAN.md` first for release gates and audit clauses).

## Supplementary index

SI-1 isolation and contamination-audit details (`exp300v2/harness/PLAN.md`, `FIX-v2.2.md`); SI-2 adoption-manipulation records (`exp300v2/logs/pilot*.log`, per-run `EXPERIMENTS.md`); SI-3 unattended pipeline and incidents (`exp300v2/logs/full*.log`, `watcher2.log`); SI-4 no-skill-arm mechanism journals (`runs/cls_B_run{1,2,3}/EXPERIMENTS.md`); SI-5 protocol-arm case studies and performance-only details (`runs/cls_A_run{2,3}/`, `cls_C_run{1,2,3}/`); SI-6 AD-6 case (`runs/lm_A_run2/EXPERIMENTS.md`); SI-7 v1 autopsy (`examples/autoresearch-demo/REPORT.md` §2, §9); SI-8 environment and reproduction (`exp300v2/README.md`); SI-9 per-run data (`logs/test_results.jsonl`, `run-viz.html`).

## References

[1] Godbole, V., Dahl, G. E., Gilmer, J., Shallue, C. J., & Nado, Z. *Deep Learning Tuning Playbook*. GitHub, google-research/tuning_playbook, 2023.
[2] Chan, J. S., Chowdhury, N., Jaffe, O., Aung, J., Sherburn, D., et al. MLE-bench: Evaluating Machine Learning Agents on Machine Learning Engineering. *arXiv:2410.07095*, 2024 (ICLR 2025).
[3] Huang, Q., Vora, J., Liang, P., & Leskovec, J. MLAgentBench: Evaluating Language Agents on Machine Learning Experimentation. *arXiv:2310.03302*, 2024 (ICML 2024).
[4] Wijk, H., et al. (METR). RE-Bench: Evaluating frontier AI R&D capabilities of language model agents against human experts. *arXiv:2411.15114*, 2024.
[5] Lu, C., Lu, C., Lange, R. T., Foerster, J., Clune, J., & Ha, D. The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery. *arXiv:2408.06292*, 2024 (ICLR 2025).
[6] Snoek, J., Larochelle, H., & Adams, R. P. Practical Bayesian Optimization of Machine Learning Algorithms. *NeurIPS*, 2012.
[7] Li, L., Jamieson, K., DeSalvo, G., Rostamizadeh, A., & Talwalkar, A. Hyperband: Bandit-Based Configuration Evaluation for Hyperparameter Optimization. *ICLR*, 2017.
[8] Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. Optuna: A Next-Generation Hyperparameter Optimization Framework. *KDD*, 2019.
[9] Lewis, P., et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *NeurIPS*, 2020.
[10] Wang, G., Xie, Y., Jiang, Y., Mandlekar, A., Xiao, C., Zhu, Y., Fan, L., & Anandkumar, A. Voyager: An Open-Ended Embodied Agent with Large Language Models. *arXiv:2305.16291*, 2023 (TMLR 2024).
[11] Blum, A., & Hardt, M. The Ladder: A Reliable Leaderboard for Machine Learning Competitions. *arXiv:1502.04585*, 2015.
[12] Kapoor, S., & Narayanan, A. Leakage and the Reproducibility Crisis in Machine-Learning-Based Science. *Patterns*, 4(9), 2023.
