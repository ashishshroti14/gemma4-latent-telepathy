# Gemma-4 Latent Telepathy

**Direct Inter-Model Continuous Thought Communication Across 2026 Frontier Models**
*(`google/gemma-4-26B-A4B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-E2B-it`, and `Qwen/Qwen3.5-9B`)*

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE) [![Hugging Face Bridges](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Telepathy%20Bridges-yellow)](https://huggingface.co/ashishshroti14/gemma4-telepathy-bridges)

> 🤗 **Pre-fitted `.safetensors` Bridge Checkpoints:** https://huggingface.co/ashishshroti14/gemma4-telepathy-bridges (`26B→E4B`, `26B→E2B`, `26B→E4B GSM8K`, `Qwen3.5-9B→E4B`)

Can two distinct open-weight models communicate directly via continuous latent vectors — **without transmitting discrete text and without updating a single weight of the receiving model?**

Using a **1.3-second closed-form geometric Ridge alignment** and a bit-exact Gemma-4 `per_layer_inputs` (PLE) continuous-injection protocol (`max_diff = 0.000000`), we demonstrate direct mind-to-mind communication across scales, architectures, modalities, and multi-agent teams — paired with strict `0.0%` **Shuffled-Sham** and **Gaussian Noise** causal controls and an **AI Safety "Telepathy Wiretap" Stealth Audit**.

![Direct Vector Transfer Overview and Empirical Results](assets/telepathy_post1_clean.png)

![Four Scenarios Tested](assets/telepathy_social_scenarios.png)

![Empirical Curves: Scaling, Layer Depth, and Safety Monitoring](assets/telepathy_social_graphs.png)

![Flagship 2x2 Showcase](assets/telepathy_fig1_flagship_overview.png)

> 🎬 **20-Second Broadcast Explainer Video:** [`assets/gemma4_telepathy_demo.mp4`](assets/gemma4_telepathy_demo.mp4)
> 📄 **Full Technical Report:** [`REPORT.md`](REPORT.md) | **Canonical Verified JSON:** [`results/FINAL_TELEPATHY_MASTER.json`](results/FINAL_TELEPATHY_MASTER.json)

---

## Headline Verified Results (100% Frozen Receivers)

| Experiment | Sender → Frozen Receiver | Blind Solo | Shuffled-Sham | **Latent Telepathy** | Causal Delta |
|---|---|---:|---:|---:|---:|
| **Cloud-to-Edge SQuAD (Zero-Shot)** | `Gemma-4-26B-A4B` → `E4B` | 4.2% EM | 0.0% EM | **74.2% EM** *(0 grad steps!)* | **+74.2 pp** |
| **Cloud-to-Edge SQuAD (3-Seed FT)** | `Gemma-4-26B-A4B` → `E4B` | 4.2% EM | 0.0% EM | **78.6% ± 1.0% EM** (78.9% F1) | **+78.6 pp** |
| **Ultra-Tiny Edge (2B)** | `Gemma-4-26B-A4B` → `E2B` | 3.3% EM | 0.0% EM | **70.8% EM** (65.8% ZS) | **+70.8 pp** |
| **GSM8K Math-Thought Telepathy** | `Gemma-4-26B-A4B` → `E4B` | 16.7% | 13.3% | **86.7%** *(2.66 tok, 157 ms!)* | **+73.4 pp** |
| **Cross-Species Mind-Link (3-Seed)** | `Qwen/Qwen3.5-9B` → `Gemma-4-E4B` | 8.9% F1 | 0.7% F1 | **41.2% ± 0.3% F1** (cos `0.841`) | **+40.5 pp** |
| **Private 2-Hop Hive-Mind (`HotpotQA`)** | `Agent A [Doc1] + B [Doc2]` → `Blind C` | 10.0% EM | 17.1% EM | **55.7% EM** (65.1% F1) | **+38.6 pp** |
| **Blind-Image Vision (Scenes)** | `E4B Vision` → `Blind Text E4B` | 16.7% | 22.2% | **93.3%** *(80.0% @ 8× comp)* | **+71.1 pp** |
| **Real `ChartQA` Cross-Scale Vision** | `26B-A4B Vision` → `Blind Text E4B` | 7.5% | 7.5% | **47.5%** *(E4B→E4B: 48.8%)* | **+40.0 pp** |

- **GSM8K 37× Speedup Over CoT:** Receiving `26B-A4B`'s private continuous math trace lifts frozen `E4B` from `16.7%` (Blind) and `27.5%` (`E4B` English-CoT @ `5,832 ms`) to **`86.7%` in `157.0 ms` (`2.66` output tokens)** — beating even the `26B-A4B` teacher's own `81.3%`!
- **Distilled Bandwidth Compression:** Having `26B-A4B` distill passages into ~33 dense latent slots lifts `K=16` (80 KB) **`9.3×`** (`3.3% → 30.8% EM / 40.9% F1`, beating matched-16-token prefix text F1 `36.2%`) and `K=32` to `42.5% EM / 51.2% F1` (`0.0%` Sham), while exposing why naive average-pooling (`AdaptiveAvgPool1d`) destroys token identity (`0.0%` at `K=16`).

---

## Key Scientific & AI Safety Findings

### 1. U-Shaped Layer-Depth Tomography & Rate-Distortion
![Layer-Depth Tomography and Rate-Distortion](assets/telepathy_fig2_tomography_and_ratedistortion.png)
Probing 6 depths of `Gemma-4-26B-A4B` reveals a clean **U-shaped information bottleneck**: early residual streams (`L1 = 74.2%`, `L4 = 62.5%`) preserve crystal-clear entity representations, deep middle layers compress into an abstract bottleneck (`L20 = 10.8%`), and late layers rebound back toward lexical space (`L26 = 38.3%`). All Shuffled-Sham controls remain strictly `0.0%`.

### 2. Cross-Species Alignment (`Qwen3.5-9B` → `Gemma-4-E4B`)
![Cross-Species Alignment](assets/telepathy_fig3_crossspecies_and_alignment.png)
Using exact character-span whitespace word alignment across two completely different model families (Hybrid Gated-DeltaNet vs. Gemma 4), vocabularies (`248k` vs. `262k`), and widths (`4096 → 2560`), closed-form Ridge hits `0.775` held-out word cosine (`0.841` with Residual Translator), enabling **100% frozen `Gemma-4-E4B`** to read `Qwen3.5-9B`'s thoughts (`41.2% ± 0.3% F1` across 3 seeds vs `0.7%` Sham).

### 3. AI Safety: "Telepathy Wiretap" & Adversarial Stealth Resistance
![Sensory Telepathy and Wiretap Safety](assets/telepathy_fig4_sensory_and_wiretap_safety.png)
![Boost: Distilled Compression, ChartQA Cross-Scale Vision, and Stealth Audit](assets/telepathy_fig5_boost_distill_chartqa_stealth.png)

A major multi-agent AI safety concern is whether models communicating in continuous vectors can develop **unreadable covert steganography**. We tested both **mid-layer smuggling** (`L4, L8, L14, L20`) and **explicit adversarial anti-wiretap optimization** (`λ ∈ {0, 0.5, 1.5, 4.0, 10.0}`):
- **Zero-shot mid-layer smuggling fails:** Injecting into `L4..L20` drops naive Layer-0 wiretap leakage to `0.0%`, **while collapsing task utility to `0.0–2.2%`**.
- **Adversarial stealth hits a hard transparency floor:** Even when explicitly penalizing cosine similarity to true vocabulary embeddings (`λ = 4..10`), **`55.6%–71.1%` of secret answers still leak** to a trivial nearest-neighbor vocabulary wiretap while task utility drops **`-20.0 pp`** (`57.8% → 37.8%`).
- **Takeaway:** Keeping receiver weights frozen naturally anchors inter-model continuous telepathy to the auditable Layer-0 vocabulary manifold (`98.3%` token auditability at `λ = 0`).

---

## Quickstart (`telepathy_bridge.py`)

```python
import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from telepathy_bridge import fit_ridge_bridge, train_translator, gemma4_continuous_forward, wiretap_nearest_tokens

# 1. Solve 1.3-second closed-form geometric alignment (Sender [N, d_s] -> Receiver [N, d_r])
W_ridge, b_ridge = fit_ridge_bridge(H_sender_train, E_receiver_train, lam=1e2)

# Optional (~3s): refine with zero-init Residual Translator
translator = train_translator(W_ridge, b_ridge, H_sender_train, E_receiver_train, steps=450)

# 2. Inject continuous thought packet bit-exactly into 100% Frozen Gemma-4 (PLE zeroed on latent slots!)
z_lat = translator(h_sender_doc).unsqueeze(0)  # [1, K, d_r] bf16
out = gemma4_continuous_forward(mdl_receiver, pre_ids, z_lat, mid_ids, pad_id=tok_r.pad_token_id)

# 3. Audit packet transparency with a Layer-0 vocabulary wiretap
leaked_token_ids = wiretap_nearest_tokens(z_lat[0], mdl_receiver.get_input_embeddings().weight)
```

---

## Implications & Potential Applications

Grounded strictly in our verified measurements (including wire-size math: `5 KB`/slot bf16 on `E4B` — larger than raw UTF-8 text on a WAN, but **20–100× smaller than multi-layer KV caches** and `<1–3 ms` over cluster LAN/RDMA):

### 1. Inference Systems & Edge Serving
- **Cross-Scale Vision Disaggregation (Heterogeneous EPD):** Current serving stacks (vLLM / SGLang EPD) lock vision encoders 1-to-1 to the same VLM scale. Our `26B-A4B Vision → Blind Text E4B` result (`47.5%` on real `ChartQA` vs `7.5%` sham; `93.3%` full / `80.0%` at `8×` compression on scenes) enables a centralized multimodal encoder tier serving **vision-stripped, text-only edge models** through a tiny bridge — saving edge ViT compute and VRAM.
- **Disaggregated Cloud Reasoning → Sub-200ms Edge Finalization:** Eliminates slow autoregressive CoT loops on small edge models (`86.7%` GSM8K in `157 ms / 2.7 tok` vs `5,832 ms / 101 tok` CoT). Most practical for **batched, cached, or async cloud reasoning** where the edge model handles local formatting, structured tool calls, or user-private follow-ups in 2–4 tokens.
- **Zero-Retrain Fleet Upgrades (`<5s` Bridge Recalibration):** Because the receiving model stays **100% frozen** and closed-form Ridge fits in `1.3s` (`+3s` Residual MLP), upgrading a cloud flagship only requires shipping a ~26–40 MB `.safetensors` bridge — zero edge re-certification, zero LoRA swapping, and zero regression on native text serving.
- **Serving-Stack Rule — Tap Early (`L1–L4`), Not Deep:** Our U-shaped tomography (`L1: 74.2% → L20: 10.8% → L26: 38.3%`) shows mid-MoE layers are a model-private bottleneck unsuitable for frozen handoff. Tapping `L1–L4` enables early-exit factual prefill and a ~5-line PLE-zeroed `inputs_embeds` integration without intrusive per-layer KV-cache hooks.

### 2. Multi-Agent Orchestration & Cross-Ecosystem Interoperability
- **Parallel Read-and-Forward Worker Pools (Composable 2-Hop RAG):** Isolated workers encode separate documents in parallel and stream latent packets `[V_A ; V_B]` straight into a frozen synthesizer (`HotpotQA`: `55.7% EM / 65.1% F1` vs `17.1%` sham) without autoregressive summary generation. *(Scaling past 2 hops requires sender-side distillation + gating to avoid distractor interference.)*
- **Cross-Vendor Routing & 1.3s Compatibility Screening:** Word-span Ridge alignment (`Qwen3.5-9B → Frozen Gemma-4-E4B`, `41.2% F1` vs `0.7%` sham, `cos = 0.841`) turns the Platonic Representation Hypothesis into a practical sub-2-second compatibility diagnostic for heterogeneous open-weight fleets (strong for lexical/entity grounding; cross-species multi-step arithmetic remains harder).
- **Workflow & Context Isolation (Not Cryptographic Secrecy):** Worker A never sees Worker B's raw documents and neither pollutes a shared chat prompt — reducing peer-to-peer context leakage and indirect prompt-injection sprawl while keeping Solver C's Layer-0 input auditable in real time. *(Because Layer-0 vectors are `98.3%` token-readable, confidentiality still requires standard TLS/RBAC/TEEs.)*

### 3. Frontier AI Safety, Governance & Interpretability
- **A "Glass-Box" Governance Standard for Latent Multi-Agent Channels:** Continuous vector handoffs *do* blind output-only CoT monitors (`101 tok → 2.7 tok` on GSM8K). However, mandating **weight-frozen receivers + Layer-0-only latent ingress** anchors traffic to the immutable vocabulary table: a zero-cost nearest-neighbor wiretap decodes **`98.3%` of exact tokens (`91.1%` of answers)** before the receiver even runs, letting existing text safety classifiers audit latent traffic in real time.
- **Structural Barrier Against Deep Smuggling — and the Co-Training Boundary:** Zero-shot mid-layer injection (`L4–L20`) collapses utility (`0–2%`), and adversarial stealth training (`λ = 0..10`) hits a hard transparency floor (`55.6–71.1%` answers remain readable at `-20 pp` EM cost). Conversely, any architecture that **co-trains receiver weights** breaks this vocabulary anchor and must be treated as an opaque, unmonitored channel.
- **Mapping the Mechanistic "Monitorability Trough":** Our `L1 → L20 → L26` U-curve shows embedding-anchored oversight tools (wiretaps, logit-lens) work cleanly at boundary layers (`L0–L4`, `L26+`) but lose ~85% of recoverable factual fidelity in the `L14–L20` abstract core — highlighting where recurrent-depth or mid-layer latent communication creates interpretability blind spots.

---

## Honest Caveats & Limitations
- **Token-aligned vs. magic compression:** Raw uncompressed Layer-1 telepathy is token-aligned (which is why Layer-0 is `98.3%` wiretappable and naive average-pooling collapses to `0.0%`). Beating matched-`K` discrete text at `K=8/16` requires **sender-side distillation** first.
- **Frozen-receiver scope:** Our stealth resistance result holds for **100% frozen receivers**; co-training both sender and receiver weights remains an open safety frontier.

---

## Repository Structure
- `telepathy_bridge.py` — Drop-in PyTorch module (`gemma4_continuous_forward`, `fit_ridge_bridge`, `ResidualTranslator`, `wiretap_nearest_tokens`)
- `REPORT.md` — Full publication report
- `experiments/` — Reproducible Modal H100 experiment scripts (`day0_telepathy_v5_ridge.py`, `run_telepathy_suite.py`, `run_ticagentd_boost.py`, figure & video builders)
- `results/FINAL_TELEPATHY_MASTER.json` — All verified metrics across 5 flagship workers + 4 boost extensions
- `assets/` — 5 visually audited 300-DPI figures + 20-second 1280×720 broadcast MP4 explainer
