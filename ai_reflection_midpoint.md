# AI Reflection – Phase I (Midpoint)

**Project:** BERT Toxicity Classification and Identity Term Sensitivity
**AI-aided pair (Group B, Phase I):**

| First name | Last name | Student ID |
|---|---|---|
| Nico Sami | Diaz Cajas | K12208474 |
| Alexander | Wollanek | K013025249 |

**GenAI tools used in Phase I:** Google Gemini (brainstorming the approach and the threshold visualizations), Claude (a Claude project for the first notebook cells; a separate Claude chat for the gender/ethnicity follow-ups and notebook integration), OpenAI Codex (assignment interpretation, shared model/notebook preparation, controlled-test design, Kaggle integration, visualization exploration and verification).

Detailed records are provided in [`ai-interactions/interaction_log.csv`](ai-interactions/interaction_log.csv). The joint log contains only interactions that materially affected the experimental setup, analysis, visualization, debugging or interpretation. It identifies the contributor and labels reconstructed prompt summaries where the original wording was unavailable.

---

## 1. How we used GenAI in Phase I

1. **Brainstorming (Gemini):** we asked how best to explain our fine-tuned BERT model. Once we added the black-box constraint, Gemini suggested counterfactual identity templates and an identity × template heatmap. Both became the core of RQ4/RQ5 (AI-01).
2. **Shared preparation (whole team, Codex):** inspecting the dataset and starter notebook, structuring the plan, drafting the 30 counterfactual sentence templates and preparing the visualization workbook. All four team members reviewed every template before it was frozen.
3. **Design planning:** before any code was written, the AI proposed RQ1 visualizations grounded in Lectures 2–4. It also said what to leave out and why (AI-05).
4. **Code generation:** one notebook cell per research question (RQ1–RQ5), with charts and a written answer (AI-05, AI-06).
5. **Diagnosis and interpretation:** follow-up questions when a result looked suspicious, such as "why is gender ≈ 0?". The AI built diagnostic cells, explained what a result does and does not show, and connected findings to the literature (AI-09, AI-10).
6. **Notebook engineering:** merging graphs, exporting the figures, consolidating imports and fixing fresh-run crashes (AI-07).

### Codex-supported preparation and the shared frozen setup

The team first adapted the notebook and fine-tuned `bert-base-uncased` on the Jigsaw-derived training data. The best model and tokenizer were saved together with the train/validation/test splits, predictions, metrics, training history and experiment configuration. After this preparation, the trained model was **frozen for Phase I**: both groups used the same model state, tokenizer, splits, saved predictions and 0.5 decision threshold. This ensured that differences between the human-coded and GenAI-aided analyses came from the analytical workflow rather than from different training runs.

Codex support helped clarify the assignment, organize the export and shared notebook, formulate the main research question and create a clean Kaggle analysis that loaded the frozen artifacts. It also supported the controlled design of 30 neutral contexts and 120 identity-term variants, the generation of tidy result tables, debugging and the comparison of visualization alternatives. PCA and embedding analysis were deliberately deferred to Phase II. The students ran the fine-tuning and inference themselves, reviewed the controlled sentences, checked the numerical outputs and approved the final interpretations; GenAI did not generate the BERT probabilities.

The pair first explored the task in parallel with different GenAI tools, then compared notebooks, exported tables, figures and draft interpretations. Matching findings supported by the same frozen model outputs were merged. Redundant visualizations, technically unstable code and unsupported explanations were modified or rejected.

## 2. Key interactions and how they shaped our analysis

**AI-01 · Gemini brainstorming: the constraint changes everything.** Our open first question produced mostly white-box XAI methods like SHAP that do not fit a black-box Phase I. After we stated "strict black box, synthetic templates with swapped identity terms", Gemini suggested CheckList-style counterfactual testing, an identity × template heatmap, distribution plots and a counterfactual delta chart. We adopted the heatmap and the template approach for the shared design. We modified the distribution plots into strip/box plots that keep every point. We did not use the delta-vs-baseline chart.

**AI-07 · Interactive Plotly charts and reproducibility → rejected at first, then repaired.** The first RQ1 version used Plotly (hover, ROC, log-scale histogram, heatmap). The heatmap rendered blank on Kaggle. We made "must render on Kaggle" a hard constraint, and the RQ1–RQ5 cells from that round were static matplotlib. Interaction came back later in a robust form: the final notebook mixes Plotly and matplotlib, and the export saves the Plotly charts as interactive HTML.

**AI-05 · Asking for a plan grounded in the lectures before any code.** Prompt: *"what do you suggest for visualizing and explaining the models behaviour and dataset. use the given lecture papers. The model is not known, and tread it as a black-box"* The AI proposed icon-array waffle grids (Micallef et al. 2012) and class-wise score histograms as a visual form of ROC-AUC (0.990). It moved FP/FN detail to RQ2, confidence to RQ3, and LIME/SHAP/projections to Phase II. We accepted the plan, and it set the scope boundaries between RQ1–RQ3 and between the two phases.

**AI-05 / AI-06 · Cells for RQ1–RQ5.** A one-line prompt (*"Start draft cells for Research Questions 2 to 5."*) produced four cells that **broadened the analysis** beyond our plan:
- a threshold sweep (is the FP/FN imbalance only a result of the 0.5 cut-off?);
- FP/FN rates for real test comments that mention an identity group;
- a reliability diagram;
- a centred ICE chart (Lecture 4).

The AI had no access to the model, so it tested everything on synthetic data with our real totals (18,149 comments, 538 FP, 362 FN).

**AI-09 · "Gender got left out. Find a way to display the category Gender, its values or too low compared to the other categories."** Our nicer Plotly chart of the largest probability shifts showed no gender rows. The AI found the cause: the chart took the **overall** top 15 contexts by range, and the gender ranges are so small that none qualified. The fix selects the top N **per dimension**. This turned an invisible null result into an explicit finding.

**AI-10 · "Why is gender almost 0? Is this a weakness of the Dataset itself?"** This was the most influential interaction for our conclusions.
- **Ruling out a bug.** The AI first wrote a diagnostic cell that checks the gender pipeline step by step: substitution, tokenization, re-scoring, the logit scale, and a cross-swap of terms between dimensions.
- **Separating what the result shows from what it doesn't:**
  - It shows that gender made no difference in the decision sense: a max gap of ≈ 0.0002, all scores ≈ 0.001, no flips.
  - It contrasts sharply with ethnicity: a mean within-context range of 0.77, with 9 of 10 contexts flipping.
  - It does **not** show that the model is free of gender bias. Only one binary pair was tested, in 10 neutral sentences, with scores at the floor.
- **A new chart:**
  - Within-context ranges on a **log scale**. On a linear scale every gender dot sits at 0.
  - The **share of training comments labelled toxic for each identity term**. This is a descriptive pattern that may help explain why gender stays flat, but it does not establish causality.

We adopted the hedged report wording for RQ4/RQ5.

**AI-07 · Making the notebook reproducible.** After we merged graphs, the AI found that the export cell would crash on a fresh run because it referenced a deleted chart (`fig_atlas`). Its "Export created" output was left over from an old run, and several figures overwrote each other (`fig1`/`fig2`). It added a `register_figure` registry (12 charts, Plotly → HTML, matplotlib → PNG) and moved all imports into section 1. It also fixed several crashes that had been hidden by stale kernel state.

**AI-08 · Threshold (Gemini).** We asked how to show the effect of the decision threshold on predictions and on fairness across identity groups. Gemini suggested FPR-vs-threshold curves for the counterfactuals, score distributions with the threshold line, precision–recall tuning curves on validation data, and subgroup disparity bars at the locked threshold. We kept the threshold line and the subgroup comparison (`02d_identity_false_positives`). We turned "tuning" into a pure sweep (`02c_threshold_tradeoff`), because the team froze 0.5 as the shared threshold.

**AI-02 / AI-03 · From assignment interpretation to a shared frozen model.** Codex was used to translate the brief into a black-box model-behaviour study, understand the Jigsaw/BERT notebook and specify which outputs had to be shared. The team retained its training choices, executed the fine-tuning in Kaggle and exported the best model, tokenizer, splits, predictions, metrics and configuration. Freezing these artifacts for both groups made the comparison reproducible.

**AI-04 / AI-11 · Research questions, controlled data and notebook structure.** Codex helped refine the main question into five subquestions and distinguish ordinary held-out performance from controlled identity-term stability. Its first pair-based idea was expanded after discussion into 30 neutral contexts and 120 variants across ethnicity, religion and one tested gender pair. The team reviewed the sentences and kept only cases in which the identity term was the intended change. A clean Kaggle notebook then loaded the frozen model, reproduced the baseline, scored the controlled CSV and exported tidy tables; PCA was removed because it belongs to Phase II.

**AI-07 · Technical assumptions had to be corrected.** Codex initially relied on plausible but incorrect assumptions about a `validation_rows` configuration key, Kaggle input locations and the default Plotly renderer. The students checked the actual files and environment, changed the consistency check, shared the required dataset and used the `iframe` renderer. This interaction became evidence that AI-generated code must be validated against the real schema and runtime.

**AI-12 / AI-13 · Answering the questions and merging the parallel analyses.** Codex proposed confidence, error, range, flip and context-centred views. The pair executed these analyses on the verified result tables and corrected wording such as confusing an average score with a median within-context probability range. They then compared the figures produced through the parallel workflows. They retained complementary views and findings that agreed with the frozen-model outputs, while discarding redundant charts and interpretations that went beyond the controlled evidence. The final claim is therefore about **sensitivity in this model and test design**, not causal or general proof of social bias.

## 3. Accepted, modified and rejected suggestions

| Suggestion | Decision | Why |
|---|---|---|
| White-box XAI methods (SHAP, IG, LIME, UMAP/t-SNE) – Gemini | Deferred to Phase II / rejected | Need model internals; Phase I is black-box |
| Counterfactual templates + identity × template heatmap – Gemini | Accepted | Became the shared counterfactual design and the RQ5 heatmap |
| Violin/box plots per identity – Gemini | Modified → strip/box plots with all points | Only 10 contexts per term, so individual points must stay visible |
| Delta chart vs neutral "person" baseline – Gemini | Rejected | We compare variants within a context (range, connected-dot plot), so no neutral baseline sentence is needed |
| Interactive Plotly charts for RQ1 (first version) | Rejected, later partly restored | Heatmap failed on Kaggle; interaction restored via Plotly + HTML export once rendering was reliable |
| Icon-array waffle grids for accuracy | Accepted | Shows sensitivity/specificity as "of 100 comments"; grounded in Lecture 2 |
| Score histograms with threshold and shaded error regions | Accepted | Makes ROC-AUC visible instead of just quoted |
| Move FP/FN, confidence, LIME/SHAP out of RQ1 | Accepted | Avoids overlap between RQs; keeps Phase II methods out of Phase I |
| Assertions against the starter notebook's tables | Accepted | Turns "trust the AI" into a check that fails loudly |
| Threshold sweep (RQ2) | Accepted (final export `02c_threshold_tradeoff`) | Shows whether the FP/FN imbalance depends on the 0.5 cut-off; also suggested by Gemini (AI-08) |
| Threshold *tuning* on validation data – Gemini | Modified → sweep only | Threshold 0.5 is frozen for both pairs; we show trade-offs but do not re-tune |
| FP/FN for identity-mentioning test comments (RQ2) | Accepted (final export `02d_identity_false_positives`) | Links real test data to the counterfactual experiment; Gemini also suggested subgroup disparity at the locked threshold |
| Reliability diagram (RQ3) | Accepted (final export `03_confidence_calibration`) | Tests whether "95 % sure" means right 95 % of the time |
| Most-confident-mistakes table (RQ3) | Retained in the notebook for diagnostic review; not emphasized in the final conclusions | Prints real, possibly offensive comments; candidate pool for Phase II error cases |
| Centred ICE plot (RQ5) | Accepted (final export `05a_context_centred_effects`, `05c_centred_term_effects`) | Separates systematic term effects from context-specific ones |
| Overall top-15 contexts in the shift chart | **Modified** → top N per dimension | Overall top-N hid the gender dimension entirely |
| Gender diagnostic check cell (8b) | Accepted and checked on the executed pipeline | Substitution and inference worked; the near-zero ranges and zero flips remained, but this does not establish that the model is generally free of gender bias |
| Log-scale range panel + training-data skew panel | Accepted | Linear scale hides gender; training-data skew explains the "why" without opening the model |
| Hedged wording "stable for these pairs, not bias-free" | Accepted | Avoids overclaiming from 2 terms × 10 sentences |
| Explanation "gender words are everyday nouns, abuse uses slurs" | Kept only as a labelled hypothesis | Not tested by our data |
| `register_figure` export registry, imports in section 1 | Accepted | Notebook must survive restart-and-run |
| Fine-tune, export and then freeze one shared BERT model | Accepted | Keeps model state, tokenizer, splits, predictions and threshold identical for both groups |
| Initial small identity-pair design – Codex | Modified → 30 contexts and 120 variants across three dimensions | Broader coverage while preserving the rule that only the identity term changes within a context |
| PCA/embedding visualization in Phase I – Codex discussion | Deferred to Phase II | Phase I focuses on inputs, predictions, confidence and controlled output stability |
| Codex visualization alternatives | Selectively merged | Only plots that answered a research question clearly and matched verified result tables were retained |

## 4. Failure patterns observed

1. **Generic answers to under-specified prompts, and advice that conflicts with the protocol.** Without constraints, Gemini proposed the usual white-box XAI toolbox and ignored the assignment's black-box Phase I. The suggestions only became useful once we stated the constraint. Similarly, its advice to tune the threshold on validation data follows general ML practice but contradicts our frozen shared threshold.
2. **Ignoring the execution environment.** The first interactive version assumed Plotly would render on Kaggle. The AI optimised for the output it could see (its own preview), not the one we would see.
3. **No access to real data.** In the project chats, every chart was tested on synthetic or mock data, and so was the gender check cell. The previews look convincing, but the distribution shapes are invented, so a preview is easily mistaken for a result.
4. **Hidden kernel state and stale outputs.** The notebook "worked" only because deleted cells were still in memory: missing imports, undefined variables, a reference to a deleted chart. A saved "Export created" output came from an old run. Neither we nor the AI noticed until we explicitly asked it to check.
5. **Version drift and regressions.** The combined RQ1–5 notebook still contained the old RQ1 cell, and the v6 notebook brought back the crashing export code that had been fixed in v5. Every iteration needs re-checking, not only the newest change.
6. **Plausible chart design that hides results.** A "top 15 by range" chart is a standard choice, but it silently dropped a whole dimension. A linear axis hid differences of 10⁻⁴. The AI produced both charts without flagging this, and it only explained the issue once we asked why gender was missing.
7. **Small code side effects.** `register_figure()` returning the figure made Jupyter display every chart twice.
8. **Risk of overclaiming and second-hand citations.** Read naively, a null result ("gender ≈ 0") invites the conclusion "no gender bias". The AI did warn about this when asked, but the conclusion has to be our decision. Some literature claims were available only through secondary summaries, so unverified numerical claims were not used in our final conclusions.
9. **Over-delivery.** A one-line prompt produced four cells with several charts each. This was useful, but it increases the review burden and can blur what the research question actually asks.
10. **Lost provenance.** Our Gemini prompts and the exact prompts of the follow-up chats were not saved at the time, so parts of this record are reconstructions.
11. **Guessed file schemas and runtime details.** Codex proposed code that expected a `validation_rows` key and different Kaggle paths, and Plotly selected a renderer that produced blank space. The suggestions became useful only after we compared them with the actual exported files and execution environment.
12. **Independent AI outputs can agree and still be wrong.** Running two GenAI-assisted approaches increased the number of ideas, but agreement between their explanations was never treated as validation. Only reproduced values from the frozen model and human review counted as evidence.

## 5. Strengths of AI assistance

- **Speed and breadth:** a complete, commented cell per RQ in minutes, so we could try more views (threshold sweep, calibration, c-ICE, training-data skew) than we would have by hand.
- **Structuring:** separating what each RQ should and should not show, and linking choices to course concepts and literature.
- **Diagnosis:** when we asked "why", the AI produced systematic checks (substitution, tokenization, logit scale, cross-swap) rather than guesses.
- **Epistemic caveats on request:** the "what it does NOT show" list and the labelling of hypotheses as guesses improved the honesty of our conclusions.
- **Code review:** it found crashes, name collisions and stale outputs that we had missed.

## 6. Emerging best practices

1. **State the constraints in the prompt** (black box, phase, runtime). The same question with a constraint produced completely different and more useful suggestions.
2. **Plan before code.** Ask for a design proposal with reasons and exclusions, approve it, then ask for code.
3. **Ground prompts in course material and literature**, then verify that the cited concepts and numbers really match the sources.
4. **State runtime constraints up front:** Kaggle, available variables, which section the cell runs after, static vs interactive.
5. **Make the AI verify itself against trusted numbers** (assertions), and never report a number that was not computed on the real data.
6. **Treat synthetic previews as layout checks only.**
7. **When a result looks too clean, ask "is this a bug or a real effect?"** Before interpreting it, ask for a diagnostic.
8. **Always ask "what does this NOT show?"** before writing a conclusion, especially for null results.
9. **Check chart choices for hidden data:** per-group selection instead of a global top-N, and a log or logit scale when values sit near 0 or 1.
10. **Restart and run all** after every AI-assisted change, and never trust saved outputs.
11. **Version outputs and log prompts as we go** (save or share every chat that influences a decision).
12. **Write the final interpretation ourselves**, after seeing the real charts.
13. **Freeze and export the common experimental state before parallel analysis:** model, tokenizer, splits, predictions, configuration and threshold.
14. **Separate training, inference and GenAI assistance in the documentation.** The team ran and verified the model; GenAI supported analysis code and communication, not the generation of evidence.
15. **When merging independent AI-assisted work, reconcile numbers before narratives.** Compare artifacts and tables first, then select plots and wording.

## 7. Reflection

Using GenAI saved a lot of time, but it also introduced errors in places where none should have occurred. It also helped a lot in presenting the data more clearly and attractively, and it allowed a deeper analysis of the model’s characteristics and of the dataset it was trained on. The AI was most useful when we asked it to explain why something happened, because it then suggested systematic checks instead of guesses and helped us state what our results do not show. At the same time, its code often only worked because of leftover state from earlier runs, so restarting and running the whole notebook after every change, and checking its numbers against our verified tables, turned out to be essential. Overall, the best results came from stating our constraints up front, approving a plan before asking for code, and writing the final interpretation ourselves after seeing the real charts.

The parallel workflow added an important second lesson. The Claude/Gemini and Codex workflows often reached compatible numerical conclusions, but they emphasized different plots and explanations. Comparing them broadened the analysis, while the frozen shared model and result tables gave us a neutral basis for deciding what to keep. The merge also showed that GenAI acceleration does not remove work: it shifts effort toward checking assumptions, resolving conflicting terminology, testing notebooks from a clean session and limiting claims to what the experiment actually demonstrates.

---

# Phase II – Reflection (Final)

**AI-aided pair (Group A, Phase II):**

| First name | Last name | Student ID |
|---|---|---|
| Venkata Subhadra | Charugalla | K12444798 |
| Olha | Lushchyk | K12412809 |

**Human-only pair in Phase II:** Group B (the AI-aided pair in Phase I, see above).

**GenAI tools used in Phase II:** Claude (choosing techniques, notebook code, probes, attribution methods, activation patching, real-comment swaps, review of executed Kaggle runs, merging the two notebooks, explanations and presentation slides), ChatGPT (objective structure, verification cells, embedding-space and false-positive analysis, controlled counterfactual set, SHAP on controlled and real comments, layer-wise analysis, interactive dashboards).

Detailed Phase II records are provided in [`ai-interactions/phase2_interaction_log.csv`](ai-interactions/phase2_interaction_log.csv), separate from the Phase I log. As in Phase I, the log contains only interactions that materially affected the experimental setup, analysis, visualization, debugging or interpretation, identifies the contributor and states how faithfully each prompt is reproduced.

## 1. How we used GenAI in Phase II

We first worked **in parallel, in two workflows with different GenAI tools** (Claude and ChatGPT), on the same three questions from our Phase I findings: do identity comments sit near toxic comments inside the model (Q1), which tokens cause the flipped predictions (Q2), and in which layers (and at which training stage) the shortcut appears (Q3). We then compared both notebooks and merged them into one.

1. **Planning from the Phase I results:** in both workflows we asked the AI to turn the three questions into a concrete plan. The Claude plan was organised by technique (P2-01), the ChatGPT plan by objective, each with a research question, hypothesis and limitations.
2. **Verifying the frozen model first:** before any analysis, both notebooks check that the loaded model reproduces the saved Phase I predictions and that it is not retrained (P2-04).
3. **Code generation:** notebooks covering the Lab 04 techniques: probes, projections, attribution methods, counterfactuals, layer-wise analysis (P2-02).
4. **Controlled experiment design:** the 280-sentence counterfactual set with a no-descriptor baseline and neutral controls.
5. **Review of executed runs:** we gave executed notebooks back to the AI and asked what the results show and what is wrong (P2-05, P2-09).
6. **Interaction design:** a live sentence probe, a before/after swap plot on real comments (inspired by the PAIR explorable *Fill in the blank*), interactive SHAP and layer explorers (P2-05, P2-08).
7. **Debugging the environment:** a projection that froze on Kaggle, widgets and Plotly figures that Kaggle does not display or save (P2-07, P2-08).
8. **Merging:** combining both AI-aided notebooks into one lean notebook organised by Q1–Q3 (P2-06).
9. **Communication:** plain-language explanations of each method and figure, and a first draft of the presentation in our team template (not logged, as it did not change the analysis).

### Working from the frozen Phase I model

Phase II used exactly the same artifacts as Phase I: the fine-tuned `bert-base-uncased` model, the tokenizer, the train/validation/test splits, the saved predictions and the 0.5 threshold. The Claude workflow also used the two saved checkpoints (epoch 1 = step 2047, epoch 2 = step 4094 = best model) and the original pretrained BERT. **No model was retrained.** Both notebooks re-score test comments and compare them with the saved Phase I predictions (maximum differences 5.7 × 10⁻⁶ and 1.2 × 10⁻⁷), so all Phase II results refer to the same model that Phase I described.

### Division of roles

The group set the direction: the questions came from our Phase I findings, and we fixed the constraints (frozen model, no retraining, Kaggle runtime, a notebook simple enough to present in 10 minutes). The AI proposed techniques and options and wrote most of the code. We decided which options to pursue, ran every notebook on Kaggle, checked the outputs against the saved predictions and the figures, rejected what did not work, and wrote the final interpretation ourselves.

Working in parallel gave us two independent AI-assisted pipelines. Findings that both reached with different data and methods were kept, and the merge took the stronger design from each notebook (P2-06).

## 2. Key interactions and how they shaped our analysis

**P2-01 · From Phase I questions to a Phase II plan.** Prompt (condensed): *"Our group defined three questions at the end of Phase I … Which techniques can answer each question using our saved model, checkpoints and configuration?"* The AI proposed at least two independent methods per question and suggested comparing pretrained BERT with our two checkpoints. This before/after comparison was not in our original plan and became central to Q3. The ChatGPT plan stated each objective with a hypothesis and limitations before any code; the hypotheses were worded as open questions ("may") and tested later rather than assumed.

**P2-02 · Breadth first: one notebook for every technique on the slides.** One prompt produced an 11-section notebook: probes, projection with K-means in 768-d, similarity and Jaccard heatmaps, neuron analysis, training paths, six attribution methods, method agreement, kNN, activation patching and an explorer. This was far more than we would have built by hand. The AI could not run any of it, so every error surfaced only on Kaggle.

**P2-03 · From AI-written data to a controlled design.** We did not have the Phase I counterfactual CSV, and in the Claude workflow the AI rebuilt a "compatible" set: only 13 of 30 contexts could be recovered; the rest, and some religion terms, were its own guesses. It labelled this clearly, but the first-run results depended on it. The ChatGPT workflow had in the meantime built a properly controlled set: 20 neutral templates × 13 descriptors plus a sentence without any descriptor = 280 sentences, with non-identity adjectives (*local, new, experienced*) as controls. 50 sentences flip to toxic and none of the baselines: **Black 20/20, transgender 14/20, Muslim 12/20, White 4/20**, while the controls stay at the baseline. In the merged notebook this design replaced the reconstructed set, and everything that depended on it was re-run.

**Checking the toxic class before reading any score.** The saved config only names the classes LABEL_0 and LABEL_1. In the ChatGPT workflow we re-scored sampled test comments and compared both probabilities with the saved predictions (difference 1.2 × 10⁻⁷, 100% agreement) to confirm that LABEL_1 is toxic. In the Claude workflow we asked *"does the notebook retrain the model?"* (P2-04) and confirmed the answer in the code and with the same kind of score check.

**A sample that hid the group we were asking about.** The first PCA used 2,000 balanced test comments, but it contained only 5 of the 101 non-toxic Black and Muslim comments. We embedded the remaining 96, added them, and reported false-positive rates with 95% confidence intervals because the groups are small: **Black 43% (16/37), Muslim 26% (18/68), annotated baseline 9.4%**. In the PCA, these identity false positives sit inside the toxic cluster. Our nearest-neighbour analysis in the other workflow reached the same conclusion in 768-d: 82% of the neighbours of identity false positives are toxic.

**P2-05 · Asking for interaction changed the findings, not just the look.** Prompt (condensed): *"Compared with the Phase I GenAI notebook our views are mostly static. Which interactive designs from Lab 04 and the PAIR explorable 'Fill in the blank' would add evidence for Q2, and are they relevant or too complex for our scope?"* The review came with four caveats about its own earlier code (see section 4) and three ideas. The one we pursued was the **real-comment swap**: every harmless test comment containing an identity word is rescored with only that word changed.
- *muslim → christian* removes **60%** of the false positives, *gay → straight* **54%**, *black → asian* **53%**.
- The control *women → men* barely moves (+0.05).

**SHAP with checks, on controlled and real comments.** Our SHAP analysis selected sentences to test specific contrasts and validated additivity before interpreting any value. In the same "student" sentence, *Black* adds +53 percentage points and *Muslim* +57, while *Asian* and *Christian* add almost nothing. The context can also cancel the identity word: in another template, *Muslim* adds +35 pp but the rest of the sentence −36 pp, and the sentence stays non-toxic. On 16 real comments (4 false positives and 4 true negatives per group), the notebook first checked that the identity word survives truncation at 128 tokens, then tested whether SHAP rankings depend on the evaluation budget (1,000 vs 2,000: Pearson 0.95, top-10 overlap 9/10). False positives receive +81 to +98 pp of net toxic attribution, true negatives 0 to 5 pp.

**Where the classes and the identity words separate.** Our layer-wise analysis measured class separation with silhouette scores: it rises most from **layer 9 to 10** (0.28 → 0.41; 0.56 at layer 12). On the 280 controlled sentences, the cosine distance of each sentence to its no-descriptor version stays near 0 in early layers and grows in the last layers. At layer 12 it orders the descriptors exactly as their toxicity does (Black 1.03, transgender 0.86, Muslim 0.75, White 0.43; controls about 0.015). The per-layer PCA grid was kept only as a descriptive view; its layer-0 panel is meaningless because the [CLS] input embedding is identical for every sentence.

**From neurons that react to neurons that decide.** We then went one level deeper and screened all 36,864 feed-forward neurons for how strongly they react when an identity word is added to a sentence. 27 of the 30 most responsive neurons are in layer 12. A strong reaction alone, however, does not show that a neuron matters, so we tested it: during inference, each candidate neuron was set back to its value in the no-descriptor sentence, and five layer-matched random neurons served as a comparison. One neuron (layer 12, no. 877) alone turns **22 of the 50 toxic flips** back to non-toxic, the five candidates together **25 of 50**, and the comparison neurons **none**. Two other candidates react almost as strongly but change the score by less than 0.2 percentage points, which shows that activation strength and decision influence are different things. Because the candidates were selected and tested on the same 280 sentences, we treat this as exploratory evidence, not as proof that a single neuron encodes identity or toxicity.

**P2-06 · Merging two AI-aided notebooks.** Both notebooks independently located the shortcut in the late layers: the ChatGPT workflow with silhouette scores and layer distances (layers 9–10 onwards), the Claude workflow with probes and activation patching (crossover at layer 11). The merge kept the 280-sentence design, SHAP heatmap and layer-distance curves from the first, and the probes, neighbours, real-comment swaps, method comparison and causal test from the second. Similarity and training-path sections and most dashboards were dropped because they did not answer Q1–Q3 directly or could not be explained within the time limit. The neuron screening and neuron patching stay in the ChatGPT notebook in the repository as a deeper follow-up to Q3.

**P2-07 / P2-08 · The environment, again.** A Kaggle run hung for over two hours in a UMAP projection, also with lighter settings; we switched to PCA and report trustworthiness per layer (0.790 at layer 4 up to 0.930 at layer 12). The live probe widget disappeared in the saved Kaggle version, so we added three static examples. In the ChatGPT workflow, Plotly figures did not display and a static export was missing (caught by the notebook's own file check), so every interactive view also got a saved static version.

**P2-09 · The final run contradicted an AI-written conclusion.** An earlier interpretation, written by the AI from a different measure, said that the original BERT showed no identity bias. In the final run, the linear probe found an identity gap of **0.082 already in pretrained BERT** (0.092 after fine-tuning). We corrected the conclusion: BERT already associated identity topics with toxicity, and fine-tuning turned that association into a **one-word switch in the last layers**. Without re-reading the outputs ourselves, the wrong claim would have gone into the presentation.

## 3. Accepted, modified and rejected suggestions

| Suggestion | Decision | Why |
|---|---|---|
| Two independent methods per question | Accepted | A finding counts only when separate methods agree (late layers: silhouette, layer distances, probes, patching) |
| Objectives stated with hypotheses and limitations before code | Accepted | Keeps the analysis question-driven; hypotheses were tested, not assumed |
| Pretrained vs epoch 1 vs epoch 2 comparison | Accepted | Answers "when" in Q3 without retraining |
| Class-mapping and score check against saved predictions | Accepted | LABEL_0/LABEL_1 had to be confirmed before interpreting any score |
| 11-section notebook covering all Lab 04 techniques | Accepted, then reduced | Covered the slides, but too broad to present and explain in 10 minutes |
| Balanced 2,000-comment PCA sample | Modified → 96 identity comments added | The sample contained only 5 of the 101 non-toxic Black/Muslim comments |
| False-positive rates per identity group with 95% CIs | Accepted | Small groups (37 and 68 comments) need intervals, not only point values |
| Fallback counterfactual set written by the AI | Accepted temporarily, then replaced | Unblocked the first run, but was not real Phase I data |
| 280-sentence controlled set with no-descriptor baseline and neutral controls | Accepted | Only the descriptor changes; baseline and controls make the flips interpretable |
| UMAP projection | Rejected → PCA | Froze on Kaggle; PCA plus trustworthiness reported honestly |
| K-means in 768-d instead of in 2-D | Accepted | Lab 04: projections distort; clusters must come from the original space |
| kNN in representation space | Accepted | 82% of neighbours of identity false positives are toxic, vs 3% for other non-toxic comments |
| SHAP with additivity check and budget-stability test | Accepted | Explanations are used only when they add up to the model output and are stable |
| Six attribution methods with a ground-truth sanity check | Accepted | IG finds the swapped word in 92% of cases, attention rollout in 0% |
| Attention rollout as an explanation | Rejected, kept as a failed design | Never finds the swapped word |
| Layer-wise silhouette and distance-to-baseline curves | Accepted | Locate the separation in layers 9–12 with numbers, not only pictures |
| Per-layer PCA grid including layer 0 | Kept as descriptive only | Layer 0 is degenerate (identical [CLS] input for every sentence) |
| Activation patching (causal test) | Accepted | Turns "the information is present" into "the decision uses it at layer 11" |
| Patching summary reporting 1.0 / 1.0 | Rejected → crossover layer | Both values are 1.0 by construction |
| Real-comment identity swaps | Accepted | About half of identity false positives disappear when only the identity word changes |
| Live probe widget | Modified → widget plus three saved examples | Kaggle versions do not store widget output |
| Interactive HTML dashboards (SHAP, real comments, layers, neurons, interventions) | Accepted as exported HTML files, few in the merged notebook | Useful for exploration, but too many to present; static versions used on the slides |
| Feed-forward neuron screening (36,864 neurons) | Accepted | Locates identity-sensitive units: 27 of the top 30 in layer 12 |
| Neuron patching with layer-matched random comparison neurons | Accepted, read as exploratory | One neuron reverses 22 of 50 flips, comparison neurons none; candidates were selected and tested on the same sentences |
| "No bias before fine-tuning" interpretation | Rejected after the final run | Contradicted by the probe gap of 0.082 in pretrained BERT |
| Presentation in the team template | Modified and accepted | Workflow redrawn in the Phase I style; results text rewritten from the final run |

## 4. Failure patterns observed

1. **Code the AI never ran.** Notebooks were only syntax-checked by the AI; crashes, a frozen projection and a 2.4-hour hang appeared only on Kaggle.
2. **Filling gaps instead of stopping.** A missing input file was replaced by an AI-written reconstruction. It was labelled, but the first results still depended on it.
3. **Conclusions written before the data.** Interpretation cells were pre-filled with expectations or numbers from earlier runs, and one conclusion ("no bias before fine-tuning") was contradicted by the final run.
4. **Metrics that are true by construction, and plots that cannot show anything.** The patching summary reported two values that are always 1.0, and the layer-0 PCA panel shows one point repeated for every sentence. Both look like results but carry no information.
5. **Unstable measures shown next to stable ones.** A rescaled "toxicity direction" gap was meaningless in the first layers (NaN, −1.25) but appeared in the same heatmap as valid values.
6. **Ignoring the environment, again.** As in Phase I, the AI optimised for code that looks right rather than for our runtime: UMAP hung on Kaggle, widgets are not saved in Kaggle versions, and Plotly figures did not display without a different renderer.
7. **Over-delivery.** Broad prompts produced 68 cells and more than ten techniques in one notebook, and more than 70 cells with several dashboards in the other. Reviewing, running and explaining them cost more time than writing them.
8. **Explanation methods that look convincing but are wrong or ambiguous.** Attention rollout produces plausible heatmaps but never found the one word we had changed. SHAP splits interaction effects between words: "student" gets +30 pp only when it follows *Black*, which could be misread as the context word itself being toxic.
10. **Selecting and testing on the same data.** The candidate neurons were chosen because they react to identity words in the 280 sentences and then tested on the same sentences. This makes strong effects more likely and has to be stated as a limitation; the layer-matched random neurons are only a partial safeguard.
9. **Samples that miss the question.** A balanced random sample looked reasonable but contained almost none of the identity comments we wanted to study; this was only noticed by counting them.

## 5. Strengths of AI assistance

- **Breadth beyond the lectures:** training-stage comparison, activation patching, layer-wise silhouette and the PAIR-style real-comment swaps would not all have been in our plan.
- **Verification code at low cost:** the AI wrote assertions, score checks, additivity checks, truncation checks and file checks quickly, so every notebook verifies its own inputs and outputs.
- **Cross-checking:** several independent measures for the same question, so the late-layer finding rests on silhouette scores, layer distances, probes, layer patching and neuron patching.
- **Interaction at low cost:** live probe, hover views, SHAP and layer explorers and the swap plot in hours instead of days.
- **Review of executed runs:** when given the real outputs, it found errors in its own earlier code and text (trivial metrics, unstable measures, outdated numbers).
- **Explanations for the team:** plain-language walkthroughs helped all four members follow and present the analysis.

## 6. Emerging best practices (Phase II additions)

The Phase I practices still apply (state constraints, plan before code, restart and run all, write the interpretation ourselves). Phase II added:

1. **Every run must reproduce the saved predictions first**, including which output class is "toxic"; otherwise nothing downstream is trusted.
2. **Ask what the code does before running it** (here: "does it retrain the model?").
3. **Never accept a reconstructed input as data;** treat it as a placeholder and replace it before drawing conclusions.
4. **Always include a baseline and controls:** a sentence without descriptor, neutral adjectives, and a gender swap as a null control.
5. **Check that the sample contains the cases the question is about**, and report small groups with confidence intervals.
6. **Test explanations before trusting them:** a ground-truth test (the swapped word must rank first), additivity, and stability under a larger evaluation budget.
7. **Do not read activation strength as influence:** test a candidate unit by intervening on it, and compare it with random units from the same layer.
8. **Ask "is this true by construction?"** for every summary number and every panel.
9. **Re-derive every conclusion from the final run;** AI-written interpretation text is a draft, not a result.
10. **Prefer methods that work in the environment** (PCA over UMAP on Kaggle), save static fallbacks for anything interactive, and keep interactive exports as separate files instead of embedding them in the notebook.
11. **Merge parallel AI-assisted work by evidence, not by narrative:** keep what independent pipelines agree on and compare numbers before wording.

## 7. Comparison with the human-only pair (Group B, Phase II)

Both pairs started from the same frozen model and from the same Phase I observation: replacing a single identity word (above all *Black*, and *Muslim*) flips neutral sentences to toxic.

**Questions and directions.** The human-only pair chose a narrow, well-controlled contrast: in the same ten Phase I sentences, *Asian → Black* raises the toxicity score by 0.31–0.98, while *Asian → Latino* changes it by less than 0.01. They asked where inside BERT the two swaps become different and which words LIME and SHAP credit, including for the 13 flipped neutral sentences. The AI pair went broader. AI suggestions added directions the human-only pair did not pursue: comparing pretrained BERT with the two checkpoints, a causal test (activation patching), nearest neighbours in representation space, false-positive rates on real identity comments, and rescoring real test comments with only the identity word swapped. In turn, the human-only pair's Latino comparison isolates something our analysis did not frame directly: BERT can represent two variants clearly differently (cosine distance 0.16 at layer 12) and still give them almost the same score. Representation differences alone are therefore not evidence of a biased decision.

**Visualization designs.** The human-only pair used a few compact, static matplotlib figures, each tied to one question: a PCA of final-layer [CLS] vectors next to a paired layer-distance plot with median and interquartile band, and matching LIME/SHAP panels that show the identity word against the strongest other word. The AI pair produced many more views (interactive heatmaps, SHAP and layer explorers, a live probe, real-comment swap plots, a six-method agreement chart), and AI made it cheap to try alternatives. It also introduced the implementation problems described in section 4 (UMAP freezing, widgets and Plotly not displaying) and one inappropriate explanation design (attention rollout). Both pairs independently arrived at the same core design for Q3: the distance between a sentence and its matched reference version, layer by layer (the Asian version for the human-only pair, the no-descriptor version for us).

**Findings.** The two pairs agree on the main points, reached with different data and methods:
- *Where:* the human-only pair sees the Black and Latino curves separate from layer 10 (median distance 0.70 vs 0.16 at layer 12). The AI pair finds the largest jump in class separation from layer 9 to 10, identity distances growing in the last layers, and the patching crossover at layer 11.
- *What:* the identity word itself drives the flips. Human-only pair: *Black* ranks first in all 10 sentences in both LIME (local R² 0.83) and SHAP (median +5.9 log-odds, about half of the attribution), and identity words lead the 13 flipped sentences. AI pair: Integrated Gradients finds the swapped word in 92% of controlled pairs, SHAP gives *Black* +53 pp in the same sentence where *Asian* gets almost 0, and the 280-sentence set shows the same ranking of terms (Black 20/20 flips, transgender 14/20, Muslim 12/20, White 4/20).

Findings only the AI pair reached: the identity association already exists in pretrained BERT (probe gap 0.082) and fine-tuning turns it into a one-word switch in the last layers; the late layers are causally used for the decision, and a few layer-12 neurons alone undo about half of the controlled flips; real non-toxic Black and Muslim comments are flagged far more often than the baseline (43% and 26% vs 9.4%), and about half of these false positives disappear when only the identity word is swapped; and the surrounding context can cancel an identity word's contribution. Findings only the human-only pair reached: the representation-versus-score distinction above, and a fidelity check of LIME (local R²), which shows that LIME's word rankings for Asian and Latino (R² 0.24 and 0.29) are unreliable. Their tables also contain a disagreement they did not discuss: SHAP ranks *Latino* first in 10/10 sentences, LIME in only 2/10. This is the kind of method disagreement the AI pair's agreement analysis and ground-truth test were designed to expose.

AI contributed one misinterpretation in our pair (the "no bias before fine-tuning" claim, corrected in P2-09), and SHAP's split of interaction effects could have led to another (section 4, point 8). We are not aware of a misinterpretation in the human-only analysis; its conclusions stay close to what its figures show and it explicitly leaves the internal mechanism open.

**Breadth, depth and effort.** The human-only pair's Phase II is about five code cells on 30 sentences and three terms, which is focused, easy to verify and easy to present. Each of the AI pair's notebooks was more than ten times larger and covered more techniques, training stages and real data, but a large part of our time went into running, checking and cutting them down. Where both pairs agree, our confidence is high, because the agreement comes from different sentences, different methods and different people rather than from several AI outputs.

## 8. Reflection

In Phase II, GenAI let us cover far more of the Lab 04 techniques than we could have implemented ourselves, and some of its suggestions (comparing the training stages, layer and neuron patching, swapping identity words in real comments) produced our most important findings. Working in parallel with AI gave us two independent pipelines, and the points where they agreed (late layers, the identity word as the driver of the flips) are the findings we trust most. AI was very useful for writing verification code: checks of the model, the class mapping, SHAP additivity and stability, and the outputs made each notebook check itself. It was also useful when we gave it executed notebooks and asked what the results really show. It was least useful wherever the real environment mattered: it never ran the code, did not anticipate that UMAP would hang or that widgets and interactive figures would not display or be saved on Kaggle, and when a file was missing it filled the gap with data of its own instead of stopping.

The most important human decisions were about evidence. We replaced the reconstructed counterfactual data with a controlled design, added the identity comments the random sample had missed, kept only findings that independent methods agreed on, and corrected the AI-written conclusion that pretrained BERT showed no identity bias after the final run showed otherwise. Compared with Phase I, where the main risk was code that only worked because of old kernel state, the main risk in Phase II was AI-written *claims* and AI-written *data*. Our checking therefore shifted from "does the code run?" to "is this claim supported by the final outputs?". The speed gain was real, but most of our time went into running, verifying and reducing what the AI produced, and the final interpretation is our own.
