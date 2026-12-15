# Weight-Space Programming: Reproduction and Transfer

Can a language model improve a neural network by editing its weights directly? Can it build a useful policy from scratch? This project investigates both questions through selected experiments from MIT CSAIL's *Sparks of Weight-Space Programming* and an extension to chemical reaction representation.

**The strongest result is the replay of a published weight edit.** Applying the authors' p50c patch to Qwen3.5-0.8B improved performance on all three benchmarks in our paired evaluation. Whether an independent editor can rediscover a comparably effective patch remains open. Our experiments with small game policies also show how quickly performance can drop when the environment changes.

[Original experiment logs at the pinned revision](https://github.com/RikiyaT/lm_understand-logs/tree/4d09ba6d6a7e891dd8063974dfe81b3d78e3494f) · [Reproduction notes](docs/reproduction.md) · [ChemXRG study](docs/chemxrg.md)

The detailed study notes linked here are in Chinese. The tables below summarize the results and limitations in English.

## Replaying the Qwen weight edits

We evaluated the original and patched models on Gadi in November 2026 using the same prompts, sampling settings and hardware configuration. The denominators count generated answers. We sampled four answers per MATH-500 question and two per GSM8K and IFEval question.

| Benchmark | Original | p50c | Gain (pp) | 95% CI (pp) | Authors' gain (pp) |
|---|---:|---:|---:|---:|---:|
| [MATH-500](results/e8/MATH_PAIRED_RESULT.json) | 164/2,000 (8.20%) | 1,019/2,000 (50.95%) | **+42.75** | 39.50–46.05 | +40.2 |
| [GSM8K](results/e8/GSM_PAIRED_RESULT.json) | 329/2,638 (12.47%) | 1,785/2,638 (67.66%) | **+55.19** | 52.96–57.43 | +53.3 |
| [IFEval, strict prompt accuracy](results/e8/IFEVAL_PAIRED_RESULT.json) | 246/1,082 (22.74%) | 674/1,082 (62.29%) | **+39.56** | 35.77–43.25 | +41.3 |

Gains are in percentage points (pp). We used 20,000 paired bootstrap resamples of questions, keeping all answers to each question together. All three intervals exclude zero and contain the corresponding gain reported by the authors.

The p50c patch changed **130,188 BF16 values** across two MLP output projections. The [other published patches](results/e8/AUX_MATH_PAIRED_RESULT.json) changed 72,986,982 values for p10c and 262,144 for p25c, with MATH-500 gains of 5.10 and 6.50 points respectively. The edits also differ in location and content, so these comparisons cannot isolate the effect of edit size.

An earlier [strict baseline check](results/e8/strict-baseline.json) failed on GSM8K. The authors' baseline of 13.8% fell outside our 95% interval of 10.73–13.57%. We retained that failure and evaluated the local paired effects separately. The independent editing study and the full scripted control remain incomplete.

## Independent edits and transfer

### E4 · Repairing a car policy

The original policy succeeded in 0 of 1,024 episodes at the default gravity. Replaying the authors' edit raised that to 1,024 of 1,024. **All three independent edits failed in every episode** at the default gravity. With gravity increased by 20%, the authors' edit also failed in all 1,024 episodes. [Episode records and summary](results/e4/)

### E5 · Writing game policies from scratch

An isolated editor wrote three policies per MinAtar game without tools or environment feedback. We evaluated each fixed policy for 1,000 episodes at each of three action repetition probabilities. The table reports mean returns at the original probability of 0.1, including all independent attempts.

| Game | Authors' policy, local replay | Attempt 1 | Attempt 2 | Attempt 3 |
|---|---:|---:|---:|---:|
| Breakout | 511.334 | 538.505 | 489.546 | 451.672 |
| Seaquest | 52.837 | 2.067 | 11.644 | 21.797 |
| Asterix | 53.341 | 56.188 | 42.992 | 65.529 |

All nine policies scored lower when the probability of repeating the previous action increased to 0.25. All three Seaquest attempts fell short of the authors' policy under the original setting. The 10,000-step cap affected Breakout scores. With only three independent policies per game and no locally reproduced PPO baseline, we cannot establish a reliable advantage over PPO.

[Independent edit instructions](edits/) · [Episode records](results/e5/) · [Transfer comparisons](results/e5/transfer.json)

### Other experiments

For [E7, identifying sycophancy](results/E7_RELEASE_AUDIT_20261109.json), we audited the authors' released records. The editor identified one of three model pairs correctly in each of three rounds using weights alone. A fourth round stopped early. With access to attention measurements, the editor identified all three pairs correctly. The original fine-tuned checkpoints were unavailable for an independent replay.

For E1–E3 and E6, we reviewed the available materials and execution requirements only.

## Extension to ChemXRG

We used a language model to write a constructor that compiles a transformation algorithm into the weights of a small recurrent network. Given **both the reactants and the observed products**, the network emits a structured reaction description in the ChemXRG domain-specific language. The task tests representation conversion. It does not evaluate prediction of unknown products.

- After adding support for charged aromatic atoms and silicon, the largest model passed **128/128 and 64/64** cases on two new [held-out sets](results/chemxrg/round2.json).
- On a larger [test of previously unseen molecular scaffolds](results/chemxrg/main.jsonl), strict accuracy fell to **899/1,024 (87.79%)**. A subsequent numerical failure required a separate [repair and evaluation](results/chemxrg/repair.json). The original and repaired results are reported separately.
- A later model supported unmapped reactant atoms. It passed **195/256 (76.17%)** cases on a [fresh holdout](results/chemxrg/unmapped.json) drawn from distinct patents. This evaluation used a separate metric for unobserved residues, so its scores are not directly comparable with the earlier strict accuracy.

These experiments show that a constructed network can perform a narrowly defined transformation. Generalization to broader inputs and other projects remains an open question.

[Model constructors and runtime](reference/chemxrg/) · [Results by evaluation set](results/chemxrg/)

## Verify the results locally

Run the following commands from the repository root with Python 3.10 or later. The verification requires NumPy and runs on CPU without cluster access or a model API.

```bash
python -m pip install -r requirements.txt
python verify.py
```

The script checks [file hashes](SHA256SUMS), recomputes five paired benchmark comparisons and their confidence intervals, verifies 54,576 game episode records including repeated controls, and counts passes, failures and unscored cases for the main ChemXRG evaluations.

Verification uses stored scores and episode records. Full generation and scoring require the original models, datasets, environments and external evaluators. The [reference scripts](reference/wsp/) retain their original research interfaces. The repository excludes model binaries, full model conversations and raw reaction datasets.
