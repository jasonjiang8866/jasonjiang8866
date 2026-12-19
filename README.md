# Jason Jiang

**ML Systems & AI Infrastructure** · Python · PyTorch · Triton · Go

I build automation software for semiconductor manufacturing. My open-source projects explore GPU performance, training efficiency and how well defect classifiers generalize to new wafer lots.

## Selected work

### [FlashAttentionAnyCard](https://github.com/jasonjiang8866/flashattentionanycard) · Inference profiling

A single CUDA Graph launch ran **466 GPU kernels** for a 128-token prefill on MiniMind-3 64M. Replacing 16 decoder RMSNorms with a fused Triton kernel cut that count to **354**. On one RTX 4090, prefill throughput during replay rose **22.5% at 128 tokens** and **16.1% at 512 tokens**. [Profiler results (PR #37)](https://github.com/jasonjiang8866/flashattentionanycard/pull/37)

### [Muon vs. AdamW](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/blob/main/experiments/minimind_64m_muon/README.md) · Training from scratch

I compared Muon and AdamW on the attention and MLP matrices of MiniMind-3 64M and 115M, giving each optimizer the same tuning budget. Muon reached a frozen validation-loss target sooner in all four paired seeds at each size: **46.84% less training time at 64M** and **40.54% less at 115M** (median paired savings). At 115M, Muon needed **49.51% fewer updates** despite **17.72% higher time per update**. [64M study](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/blob/main/experiments/minimind_64m_muon/EXTENDED.md) · [64M GPU run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/49336913046) · [115M study](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/blob/main/experiments/minimind_64m_muon/DENSE115M.md) · [Interactive report](https://jasonjiang8866.github.io/peft-fine-tuning-recipes-classification/MiniMind-115M-4090.html)

### [waferVLM](https://github.com/jasonjiang8866/waferVLM) · Wafer defect classification

I tested 12 frozen DINOv3 classifiers on **350 WM-811K wafer maps from 332 unseen lot groups**. Across three seeds, Base LoRA led Small LoRA by 0.016–0.029 in seven-class macro-F1. All three 95% bootstrap intervals included zero. [Holdout design](https://github.com/jasonjiang8866/waferVLM/blob/main/docs/dinov3-independent-lots.md) · [GPU run](https://github.com/jasonjiang8866/waferVLM/actions/runs/49107745149)

<details>
<summary>Timings, per-seed results and measurement limits</summary>

**MiniMind inference** · FP16, batch 1, full logits. Each comparison changes only the decoder norms within one execution mode. The [December 15, 2026 report](https://github.com/jasonjiang8866/flashattentionanycard/blob/991645004e1f62f5f5c108fcb900dfac1cde48b3/examples/MINIMIND.md) uses 30 alternating pairs per length. Graph timings exclude capture and setup.

| Tokens | Eager gain | Replay gain | Kernels per replay |
| ---: | ---: | ---: | ---: |
| 128 | +6.59% | +22.50% | 466 → 354 |
| 512 | +6.61% | +16.13% | 474 → 362 |

Both gains measure prefill tokens per second. An [earlier run](https://github.com/jasonjiang8866/flashattentionanycard/blob/4a3378fb7dd8335df0c5cfd82614323ea1f35a8b/examples/MINIMIND.md) on a different RTX 4090 showed under 0.5% improvement in eager mode. Neither run measured decode.

**MiniMind training** · Each pair shared the initial weights and sample order on one physical GPU. A separate AdamW reference per size froze the primary validation cross-entropy (CE) target at update 1,000 (64M: 4.264990; 115M: 4.313321 nats per valid token). I checked validation loss every 20 updates and excluded validation time from the training clock. The table below is the 64M result.

| Seed | AdamW (s) | Muon (s) | Time saved |
| ---: | ---: | ---: | ---: |
| 789 | 227.67 | 121.57 | 46.60% |
| 1011 | 242.33 | 129.84 | 46.42% |
| 1213 | 245.15 | 128.92 | 47.41% |
| 1415 | 243.23 | 128.74 | 47.07% |

At 115M, all four primary crossing intervals were disjoint within their pairs. At the later reference targets, three AdamW runs at 64M and two at 115M were right-censored at 1,600 updates; aggregate savings for those targets were withheld. The two sizes ran on different physical RTX 4090 hosts with separately selected learning rates and different initial weights across sizes, so the savings estimates do not isolate the effect of depth. These are validation-loss results on a shared corpus, not evidence of downstream task quality. [115M GPU run](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/actions/runs/50316997635)

**DINOv3 replication** · Each of seven classes contributed 50 maps. The classifiers kept all eight outputs, but no eligible `near-full` maps remained to estimate recall for that class. For each seed, I bootstrapped the macro-F1 difference by resampling whole lot groups 10,000 times.

| Seed | Small LoRA | Base LoRA | Base − Small (95% CI) |
| ---: | ---: | ---: | ---: |
| 17 | 0.8396 | 0.8689 | −0.0051 to +0.0641 |
| 42 | 0.8358 | 0.8517 | −0.0231 to +0.0546 |
| 123 | 0.8185 | 0.8377 | −0.0234 to +0.0608 |

**Cross-GPU tuning** · In a separate [RTX 4090 to 5090 study](https://github.com/jasonjiang8866/flashattentionanycard/blob/main/runpod/INITIALIZATION_RESULTS.md), starting from the 4090’s top three configurations showed no consistent advantage over random starts for GEMM or RMSNorm across six seeds. The workflow verified the measurements, then failed during cleanup. A recovery run removed the GPU instance.

</details>

## ML experiments and teaching

- **[Qwen3.5-2B LoRA](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification)** — I replayed [94,208 AG News predictions](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/blob/main/runpod/qwen/history/README.md) across training budgets. At 200 steps, Muon beat AdamW on test weighted F1 in 11 of 17 pairs. The [error analysis](https://github.com/jasonjiang8866/peft-fine-tuning-recipes-classification/blob/main/runpod/qwen/history/ERROR_STABILITY.md) found 32 examples both optimizers missed on every seed.
- **[spleeterpt](https://github.com/jasonjiang8866/spleeterpt)** — Processing audio in chunks cut [peak allocated CUDA memory by 96.7%](https://github.com/jasonjiang8866/spleeterpt/blob/main/docs/bounded-memory.md) versus my original PyTorch implementation on a ten-minute synthetic clip (two and four stems). The experimental [five-stem CPU precision mode](https://github.com/jasonjiang8866/spleeterpt/blob/main/docs/five-stem-frozen-reference-20261215.md) passed 25/25 waveform checks on two Intel hosts.
- **[simplexLoRA-bench](https://github.com/jasonjiang8866/simplexLoRA-bench)** — [Nine paired comparisons](https://github.com/jasonjiang8866/simplexLoRA-bench/blob/main/docs/results/clipping-benchmark-41622525767.md) showed no consistent macro-F1 benefit from grouped gradient clipping across LoRA, SimplexLoRA and DoRA.
- **[MLsysZero2Hero](https://github.com/jasonjiang8866/MLsysZero2Hero)** — English and Chinese labs pair [20 RTX 4090 traces](https://github.com/jasonjiang8866/MLsysZero2Hero/blob/main/docs/results/e02-48283962034.md) with a [CPU-only MiniMind exercise](https://github.com/jasonjiang8866/MLsysZero2Hero/blob/main/lessons/e02/minimind/README.md) on the gap between kernel and model speedups.

## Infrastructure and applications

- **[runpod-ci-broker](https://github.com/jasonjiang8866/runpod-ci-broker)** — A budget-aware GPU scheduler for GitHub Actions. [Two CUDA jobs](https://github.com/jasonjiang8866/runpod-ci-broker/actions/runs/44842622651) shared one slot in sequence, with an [independent cleanup check](https://github.com/jasonjiang8866/runpod-ci-broker/actions/runs/44843153249).
- **[smbfileserver](https://github.com/jasonjiang8866/smbfileserver)** — A Go client and `net/http` handler let authenticated applications stream files from SMB shares without mounting them. [Samba integration tests](https://github.com/jasonjiang8866/smbfileserver/actions/runs/43739229025)
- **[MiniMind zh2en agent](https://github.com/jasonjiang8866/minimind-zh2en-agent)** — LangGraph and a local vLLM endpoint translate Chinese training data into English, then check and revise the output.
- **[RatePro](https://github.com/jasonjiang8866/ratepro)** — Mortgage calculators and [open datasets](https://github.com/jasonjiang8866/ratepro/blob/main/public/data/open/v1/manifest.json) for Singapore and Japan. Separate feeds track observation times and [collection failures](https://github.com/jasonjiang8866/ratepro/blob/main/public/data/open/v1/health.json).
- **[BubbiFeed](https://github.com/jasonjiang8866/BubbiFeed)** — A React Native feeding tracker. [History edits](https://github.com/jasonjiang8866/BubbiFeed/pull/14) update caregiver handoffs and detect conflicting changes before saving.
