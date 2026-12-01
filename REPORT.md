# Shrinking BERT for NER (CoNLL-2003): Results so far

Task: token classification (NER) on CoNLL-2003, metric: entity-level micro F1 (`seqeval`).
Target: a model of at most 20M parameters that loses as little quality as possible compared to
fine-tuned `bert-base-cased`. All metrics below come from the
[Comet project](https://www.comet.com/timur-lidzhiev/shrinking-bert/view/new/panels). All runs were
trained on Colab on a single NVIDIA L4.

## Results

| Run | What it is | Params, M | Non-emb, M | Steps | Val F1 (best) | Test F1 | Test loss |
|---|---|---|---|---|---|---|---|
| `baseline` | `bert-base-cased`, fine-tuned (the teacher) | 107.73 | 85.06 | 2000 | 0.9448 | **0.9009** | 0.1905 |
| `factorized_embed` | `bert-base-cased` with embeddings factorized to rank E=64 (SVD init), fine-tuned | 87.36 | 85.11 | 2000 | 0.9211 | **0.8714** | 0.2280 |
| `factorized_linear` | `bert-base-cased` with every encoder linear layer (Q/K/V, attention output, FFN) factorized to rank 100 (SVD init), fine-tuned | 39.38 | 16.72 | 2000 | 0.8862 | **0.8368** | 0.2215 |
| `factorized_linear_embed` | `factorized_linear` + embeddings E=64 | 19.02 | 16.77 | 2000 | 0.8849 | **0.8337** | 0.2283 |
| `shared` | `bert-base-cased` with the 12 layers tied into 2 groups of 6 (each group reuses its first pretrained layer, 0 and 6), fine-tuned | 36.85 | 14.18 | 2000 | 0.8615 | **0.8064** | 0.2588 |
| `shared_factorized_embed` | `shared` + embeddings E=64 | 16.48 | 14.23 | 2000 | 0.8687 | **0.8151** | 0.2293 |
| `all` | embeddings E=64 + linear rank 100 + 2 unique layers | 5.09 | 2.84 | 2000 | 0.8082 | **0.7481** | 0.2348 |
| `all_nul_4` | `all` with 4 unique layers (groups of 3) | 7.88 | 5.63 | 2000 | 0.8512 | **0.8029** | 0.2324 |
| `all_nul_6` | `all` with 6 unique layers (groups of 2) | 10.66 | 8.41 | 2000 | 0.8686 | **0.8165** | 0.2220 |
| `student_kd` | BERT 4 layers, hidden 384, random init, distilled from the teacher | 18.43 | 7.10 | 20000 | 0.7913 | **0.7137** | 0.4970 |
| `student_kd_factorized_embed` | BERT 10 layers, hidden 384, embeddings E=64, random init, distilled | 19.83 | 17.77 | 20000 | 0.8070 | **0.7405** | 0.5004 |

Validation F1 is the best checkpoint (`load_best_model_at_end`); test F1 is computed once for that
checkpoint. Each run is a single seed (42). Parameter counts were not logged to Comet; they are
`model.num_parameters()` of the same architectures rebuilt locally (shared layers are counted once).

### Within the 20M budget

Sorted by test F1; Δ is the drop in test F1 against `baseline` (0.9009), in F1 points.

| Run | Params, M | Test F1 | Δ |
|---|---|---|---|
| `factorized_linear_embed` | 19.02 | **0.8337** | −6.72 |
| `all_nul_6` | 10.66 | 0.8165 | −8.44 |
| `shared_factorized_embed` | 16.48 | 0.8151 | −8.58 |
| `all_nul_4` | 7.88 | 0.8029 | −9.80 |
| `all` | 5.09 | 0.7481 | −15.28 |
| `student_kd_factorized_embed` | 19.83 | 0.7405 | −16.04 |
| `student_kd` | 18.43 | 0.7137 | −18.72 |

## Takeaways

- The best model under 20M is `factorized_linear_embed`: 19.02M parameters, 5.7× smaller than the
  baseline, with test F1 0.8337, 6.7 points below `bert-base-cased`.
- Compressing the pretrained model does much better than distilling into a random-init student.
  Every compressed `bert-base-cased` variant within the budget scores higher than both distilled
  students, after 2000 training steps against their 20000. `all` has 5.09M parameters, 3.6× fewer
  than `student_kd`, and scores 3.4 points higher on test.
- Once the encoder is compressed, factorizing the embeddings costs little. On the full model it
  costs 2.95 points (0.9009 → 0.8714). On top of linear factorization it costs 0.31 points
  (0.8368 → 0.8337), and on top of layer sharing the score goes up by 0.87 points
  (0.8064 → 0.8151); with a single seed, neither of these two differences is reliable. With E=64
  the word embeddings shrink from 22.3M to 1.9M parameters, so this is the main way to get under 20M.
- At a similar size, low-rank linear layers lose less than layer sharing. `factorized_linear`
  (39.38M) keeps 3.0 points more test F1 than `shared` (36.85M): 0.8368 against 0.8064.
- Among the runs that combine all three methods, the number of unique layers makes a large
  difference. Each step from 2 to 4 to 6 unique layers adds 2.8M parameters, and test F1 goes
  0.7481 → 0.8029 → 0.8165. `all_nul_6` matches `shared_factorized_embed` with 6M fewer
  parameters (10.66M against 16.48M).
- Validation F1 is 4.4 to 7.8 points higher than test F1, and the gap is largest for the distilled
  students. Runs rank the same on both splits, except `all_nul_6` and `shared_factorized_embed`:
  they are within 0.2 points of each other on both splits and swap places.

## How to run the experiments

Run each experiment with the `train` script: `uv run train ARGUMENTS`.
The distillation runs (`-cn=distill`) need the fine-tuned teacher in `comet_export/baseline`.

| Run | Arguments |
|---|---|
| `baseline` | `writer.run_name=baseline` |
| `factorized_embed` | `model=factorized_embed writer.run_name=factorized_embed` |
| `student_kd` | `-cn=distill` |
| `student_kd_factorized_embed` | `-cn=distill model.config_overrides.num_hidden_layers=10 model.embedding_rank=64 writer.run_name=student_kd_factorized_embed` |
| `shared` | `model=shared writer.run_name=shared` |
| `shared_factorized_embed` | `model=shared model.embedding_rank=64 writer.run_name=shared_factorized_embed` |
| `factorized_linear` | `model=factorized_linear writer.run_name=factorized_linear` |
| `factorized_linear_embed` | `model=factorized_linear model.embedding_rank=64 writer.run_name=factorized_linear_embed` |
| `all` | `model.embedding_rank=64 model.linear_rank=100 model.num_unique_layers=2 writer.run_name=all` |
| `all_nul_4` | `model.embedding_rank=64 model.linear_rank=100 model.num_unique_layers=4 writer.run_name=all_nul_4` |
| `all_nul_6` | `model.embedding_rank=64 model.linear_rank=100 model.num_unique_layers=6 writer.run_name=all_nul_6` |
