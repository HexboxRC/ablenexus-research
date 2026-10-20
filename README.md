# AbleNexus-V — complete research project

Everything behind the IEEE BigData 2026 High School Symposium paper
*"AbleNexus-V: Evidence-Graded Verification of Heterogeneous Assistive Technology
Product Listings, from Simulation to Real Marketplaces"* — Aarav Bansal (Plano West
Senior High School) and Madhava Bhadriraju (Blue Valley West High School).

The submitted paper is `paper/ablenexus_v.pdf`. It was rebuilt from this folder and
its text is identical to the submitted version: every number in it is produced from
the files in `results/` by `fill_paper.py`.

There is no public repository; this folder is the archive referred to in the paper
("available from the authors").

## Layout

| Path | What it is |
| --- | --- |
| `atsim/schema.py` | 12 product types, their schema attributes, seed aliases, unit lexicon, currency table, physical bounds, cross-field constraints |
| `atsim/generate.py` | Simulator: heterogeneous listings with 10 ground-truth defect classes |
| `atsim/pipeline.py` | **AbleNexus-V**, stages S1–S7 and the decision rule |
| `atsim/baselines.py` | B0 (port of the app's placeholder interpreter), B1 static rules, B2 Isolation Forest |
| `atsim/metrics.py` | Detection metrics, per-defect recall, paired bootstrap |
| `run_experiments.py` | Threshold tuning on validation, 5 × 100k test corpora, ablations |
| `run_sweeps.py` | Prevalence / heterogeneity sweeps, scaling benchmark |
| `run_all.sh` | Runs the simulation study end to end |
| `make_figures.py` | Figures in `figures/` |
| `fill_paper.py` | Writes every result number and table into `paper/ablenexus_v.tex` from `paper/ablenexus_v.template.tex` |
| `realdata/raw_listings.jsonl` | The 136 real listings (72 products, 86 sellers, 10 countries), verbatim, with source URLs |
| `realdata/build.py`, `add.py`, `addm.py` | Raw listings → `real_listings.csv`, `real_specs.csv` |
| `realdata/annotate_*.py`, `make_gold.py` | Gold attribute and value labels → `real_specs_gold.csv` |
| `realdata/audit_labels.py` | Product identity and per-listing audit labels with evidence |
| `realdata/AUDIT_SHEET_verify_me.csv` | The audit in spreadsheet form, for checking by hand |
| `realdata/split.csv` | Development / test split by product |
| `realdata/r1_split.py`, `r2_split.py`, `real_inject.py`, `real_eval.py` | R1 normalisation, R2 audit comparison, R3 injected defects |
| `realdata/llm_prep.py`, `realdata/llm/` | R4 LLM baseline: the exact prompts sent, the model's raw verdicts, the scoring |
| `realdata/s1_embed_probe.py`, `s1_embed_export.py` | Exploratory S1 embedding test (not in the paper) |
| `results/` | Simulation results |
| `results/real/` | Real-data results |
| `figures/` | Figure files |
| `paper/` | LaTeX source, bibliography, IEEE class files, compiled PDF |
| `archive/` | Superseded material kept for the record (see below) |

## Where each part of the paper comes from

| In the paper | Source file |
| --- | --- |
| Abstract and conclusion numbers | all of the below, via `fill_paper.py` |
| Table 1 (example specification rows) | `realdata/real_specs_gold.csv` (rows quoted directly) |
| Table 2 (simulation results), bootstrap | `results/main.csv`, `results/bootstrap.csv` |
| Fig. 2 (recall per defect class) | `results/per_defect.csv` |
| Table 3 (ablations), key/value accuracy, blocking | `results/main.csv`, `results/canonicalisation.csv`, `results/entity_resolution.csv` |
| Robustness and scale | `results/sweeps.csv`, `results/scaling.csv` |
| Tuned thresholds | `results/thresholds.json` |
| R1 normalisation | `results/real/r1_normalisation.csv` |
| Table 4 (R3 injected defects, R2 audit) | `results/real/r3_test.csv`, `r3_test_per_defect.csv`, `r3_dev.csv`, `r2_audit.csv`, `r2_flags_detail.csv` |
| Table 5 (R4 LLM baseline) | `results/real/r4_llm_inject.csv`, `r4_llm_audit.csv`, `r4_llm_per_defect.csv` |

## Reproduce

Python 3.10+:

```bash
pip install numpy pandas scikit-learn scipy matplotlib

./run_all.sh                    # simulation study, ~1 h on 2 cores
                                # (the 1M-listing scaling point needs >8 GB RAM)
cd realdata
python r1_split.py              # R1
python r2_split.py              # R2
python real_inject.py dev 200   # R3, development split
python real_inject.py test 200  # R3, test split
python llm_prep.py audit        # R4: writes prompts to llm/batches/;
python llm_prep.py inject 2     #     an LLM's verdicts go in llm/raw/, then
python llm_prep.py score
cd ..

python make_figures.py
python fill_paper.py
cd paper && latexmk -pdf ablenexus_v.tex
```

The embedding probe additionally needs `pip install spacy` and the
`en_core_web_md` model.

All randomness is seeded: validation 100, test 1–5, sweeps 1001–1003, scaling 7.
Simulated products, brands and values are fictional.

## The archive folder

Kept because the paper's sim-to-real discussion refers to earlier versions, not
because anything current depends on it.

| Path | What it is |
| --- | --- |
| `archive/results_v1_simulator/` | Results from the first simulator, before the real-data revisions |
| `archive/results_real_prior/` | Real-data outputs from before the development/test split, and an earlier copy of the embedding probe output |
| `archive/paper_v1_tables/` | Table files from an earlier layout; the final paper builds its tables in `fill_paper.py` |
| `archive/dev_scripts/` | Small scripts used while tuning |

## Connecting to the AbleNexus app

`pipeline.run()` plus `pipeline.decide()` give, for each listing, the information the
app's `VerificationAnalysis` type expects: issues found, recommended level, confidence.
A TypeScript port of S1–S7 registered with `setInterpreter()` in
`src/lib/ai/interpreter.ts` would replace the current placeholder without changes to
the interface. S4–S6 need catalogue statistics and product groupings, which have to be
precomputed from the published catalogue and refreshed on a schedule, since a single
submission cannot supply them. As of this archive the port has not been done; the app
still runs the placeholder.
