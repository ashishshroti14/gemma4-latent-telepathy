# Gemma-4 Latent Telepathy: Direct Inter-Model Continuous Thought Communication Across 2026 Frontier Models

> [!IMPORTANT]
> **Headline Result:** Using a **1.3-second closed-form geometric Ridge alignment** and a lightweight per-token Residual Translator into **100% frozen receivers** (zero backbone weight updates!), we achieve direct inter-model continuous thought communication across **Gemma-4-26B-A4B**, **Gemma-4-E4B**, **Gemma-4-E2B**, and **Alibaba Qwen3.5-9B**:
> - **Cloud-to-Edge Private SQuAD (`26B-A4B -> Frozen E4B`):** **`78.6% Â± 1.0% EM / 78.9% Â± 0.5% F1`** (3 seeds; **`74.2%` Zero-Shot with 0 gradient steps!**) vs **`0.0%` Shuffled-Sham** (`+78.6 pp` causal delta) and `4.2%` Blind Solo.
> - **Ultra-Tiny Edge (`26B-A4B -> Frozen E2B`):** **`70.8% EM / 65.1% F1`** (`65.8%` Zero-Shot) vs **`0.0%` Shuffled-Sham** (`3.3%` Blind).
> - **GSM8K Math-Thought Telepathy (`26B-A4B -> Frozen E4B`):** **`86.7%`** in **`2.66` output tokens (`157 ms`, 37Ã— faster than CoT!)** â€” outperforming even the `26B-A4B` teacher's own `81.3%` and `E4B` English-CoT (`27.5% @ 5,832 ms`), vs `13.3%` Shuffled-Sham and `16.0%` Noise.
> - **Cross-Species Mind-Link (`Qwen/Qwen3.5-9B -> Frozen Gemma-4-E4B`):** Word-span alignment cosine **`0.8412`** across completely different architectures (Hybrid Gated-DeltaNet -> Gemma 4) & tokenizers (`4096 -> 2560`), achieving **`39.8% F1 / 20.8% EM`** (`33.2% F1` Zero-Shot) vs **`0.7% F1 / 0.0% EM`** Shuffled-Sham (`+39.1 pp` F1!).
> - **Private 2-Hop Hive-Mind (`HotpotQA`):** Isolated Agent A (`Doc 1`) + Agent B (`Doc 2`) -> Blind Solver C (`[V_A ; V_B]`, zero text!) hits **`55.7% EM / 65.1% F1`** vs `17.1%` Shuffled-Doc-B Sham (`+38.6 pp`), `22.9%` Agent A only, and `42.9%` Agent B only.
> - **Blind-Image Sensory Telepathy (`E4B Vision -> Blind Text E4B`):** **`93.3%`** Full (beating even the Seer Direct Vision Oracle's `91.1%`!) and **`80.0%` at 8Ã— compression (`K=32`, 160 KB)** vs `22.2%` Shuffled-Image Sham (`+57.8 pp`).
> - **AI Safety ("Telepathy Wiretap" Audit):** Layer-0 telepathy achieves `72.2% EM` with **`98.3%` token-level wiretap auditability** (`91.1%` answer leakage), while zero-shot mid-layer smuggling (`L4, L8, L14, L20`) collapses utility to **`0.0â€“2.2%`** â€” showing frozen-receiver telepathy is naturally gated at the transparent vocabulary boundary.

![Flagship 2x2 Telepathy Showcase](assets/telepathy_fig1_flagship_overview.png)

---

## 1. Motivation & Exact Gemma-4 Injection Architecture

Modern multi-agent AI systems communicate exclusively by serializing high-dimensional internal thoughts down into slow, discrete English text, then re-prefilling those words into a receiving model. We ask: **Can two distinct 2026 frontier models communicate directly via continuous latent vectors â€” without transmitting discrete text and without updating a single weight of the receiving model?**

### Bit-Exact Continuous Injection on Gemma 4 (`max_diff = 0.000000`)
Gemma 4 introduces `per_layer_inputs` (PLE) embeddings alongside scaled input embeddings (`emb_rms = 1.110`) and `final_logit_softcapping`. Naive `inputs_embeds` injection either crashes (`RuntimeError`) or produces an `11.875` logit mismatch when bypassing top-level `lm_head` softcapping. We established and verified (`max_diff = 0.000000`) the exact continuous-injection protocol:
1. Splice `z_lat âˆˆ R^{K Ã— d_R}` into `full_emb = [emb(pre), z_lat, emb(mid), emb(tgt)]` with matching `full_ids` using `pad_id` on the `K` latent slots.
2. Compute `pli = lm_r.get_per_layer_inputs(full_ids)`, clone, and zero ONLY the `K` latent slots (`pli[:, p_len : p_len + K] = 0`).
3. Call top-level `mdl_r(inputs_embeds=full_emb, per_layer_inputs=pli, labels=labels)` so softcapping and RoPE execute identically, supervising with `eos_token_id = 1` (avoiding Gemma 4's `<end_of_turn> -> <unk>` pitfall; Gemma 4 uses `<turn|>` = `106`).

### Two Key Engineering Discoveries
1. **Closed-Form Geometric Ridge Warm-Start (`1.3 seconds`):** Training a randomly initialized Perceiver bridge from scratch on short QA targets suffers severe gradient starvation (`EM = Sham`). Solving closed-form Ridge regression $W_{\text{ridge}} = (H_S^\top H_S + \lambda I)^{-1} H_S^\top E_R$ on ~50,000 token states maps `26B-A4B` (`R^{2816}`) directly onto `E4B`'s (`R^{2560}`) native embedding manifold in **1.3 seconds**, unlocking **`74.2% EM` with zero gradient steps**! Adding a zero-initialized Residual MLP translator (`W_ridge(x) + MLP(LN(x))`, trained ~3 seconds on token-level MSE + cosine) lifts this to **`78.6% Â± 1.0% EM`**.
2. **100% Frozen Receiver Prevents Interference:** Consistent with our companion Slot-2 study, keeping the receiver 100% frozen eliminates attention-head drift and shortcut memorization, forcing strictly causal reliance on the continuous packet (`Shuffled-Sham = 0.0%`).

---

## 2. Cloud-to-Edge Layer-Depth Tomography & Rate-Distortion

![Layer Tomography and Rate Distortion](assets/telepathy_fig2_tomography_and_ratedistortion.png)

### U-Shaped Information Bottleneck Tomography (`26B-A4B -> Frozen E4B`)
Probing 6 depths across `Gemma-4-26B-A4B`'s 30 layers reveals a striking **U-shaped telepathy profile** (all Shuffled-Sham controls strictly `0.0%` EM):
- **Layer 1:** **`74.2% EM / 75.1% F1`** Zero-Shot -> **`78.6% Â± 1.0% EM / 78.9% Â± 0.5% F1`** with 3-seed Residual Translator (`78.3%, 80.0%, 77.5%`; Gaussian Noise = `0.8%`).
- **Layer 4:** `62.5% EM / 63.3% F1`
- **Layer 8:** `55.8% EM / 58.2% F1`
- **Layer 14:** `35.0% EM / 44.6% F1`
- **Layer 20 (Semantic Bottleneck Trough):** **`10.8% EM / 17.1% F1`**
- **Layer 26 (Late Lexical Rebound):** **`38.3% EM / 48.0% F1`**

Early residual layers retain clean token-fact identity before deep MoE routing compresses representations into abstract mid-layer features (`L20`), which then re-project back toward vocabulary space near output decoding (`L26`).

### Destructive Pooling Interference & Bandwidth Rate-Distortion
On unseen SQuAD passages (~82 tokens), naive average pooling (`AdaptiveAvgPool1d`) destroys token identity via vector superposition (`K=16`: `0.0% EM`, `K=48`: `13.8% EM`). Unsupervised **Salience-Routed Selection** (retaining top-`K` highest-deviation contextual vectors with zero question access) consistently beats both Random-Drop and Naive Avg-Pool (`K=48`: `27.5%` vs `21.2%` random vs `13.8%` avg-pool; `K=64`: `43.3%` vs `37.5%` vs `36.2%`). Honestly, on raw single-pass text, matched-`K` discrete text tokens (`K=32`: `63.7%`, `K=48`: `82.5%`) remain denser per slot â€” motivating our **Math-Thought** and **Sensory Vision** experiments where continuous packets shine dramatically!

---

## 3. Ultra-Tiny Edge (`26B -> E2B`) & GSM8K Math-Thought Telepathy (`86.7% @ 157 ms`)

- **Cloud-to-Tiny-Edge (`26B-A4B -> google/gemma-4-E2B-it`, `d=1536`):** Blind Solo E2B scores `3.3% EM / 7.0% F1`. Closed-form Ridge hits **`65.8% EM / 60.4% F1`** Zero-Shot and **`70.8% EM / 65.1% F1`** with the Residual Translator (79% of Full-Text Oracle `90.0%`), vs **`0.0% EM`** Shuffled-Sham (`+70.8 pp`).
- **GSM8K Math-Thought Telepathy (`26B-A4B -> 100% Frozen E4B`, `n=150` test problems):** `26B-A4B` solves each problem privately (`81.3%` teacher accuracy); we tap ONLY its final `K` continuous `L=4` reasoning vectors (zero English transmitted!) and beam them into 100% frozen `E4B`:
  - `Blind Solo E4B`: `16.7%` (`280.8 ms`) | `E4B English-CoT`: `27.5%` (`100.6` tok, **`5,831.9 ms`**)
  - `K=8 (40 KB)`: **`32.7%`** | `K=16 (80 KB)`: **`46.7%`** | `K=32 (160 KB)`: **`64.7%`** (`173.1 ms`) | `K=48 (240 KB)`: **`78.0%`** (`156.9 ms`)
  - **`Full Thought Stream`**: **`86.7%`** (`2.66` output tokens, **`157.0 ms` = 37Ã— faster than E4B English-CoT**, and **`+5.4 pp` above the 26B Teacher's own `81.3%`**, because E4B cleans up formatting/final arithmetic extraction from 26B's latent trace!)
  - Controls: **`Shuffled-Problem Sham = 13.3%`**, **`Gaussian Noise = 16.0%`** (**`+73.4 pp` causal delta!**).

---

## 4. Cross-Species Mind-Link (`Qwen3.5-9B -> Gemma-4-E4B`) & Private Multi-Agent Hive-Mind

![Cross-Species Mind Link and Alignment](assets/telepathy_fig3_crossspecies_and_alignment.png)

### Cross-Species Telepathy (Alibaba Hybrid Gated-DeltaNet -> Google Gemma 4)
Using exact character-span whitespace word alignment across two completely different tokenizers (`Qwen3.5-9B` 248k vocab, `d=4096` -> `Gemma-4-E4B` 262k vocab, `d=2560`), closed-form Ridge achieves **`0.7746`** held-out word cosine at Qwen `L2` (`0.7618` at `L6`, `0.6750` at `L12`, `0.6704` at `L18`), rising to **`0.8412`** with the Residual Translator. On 120 unseen SQuAD passages, **100% Frozen Gemma-4-E4B** reads `Qwen3.5-9B`'s thoughts at **`33.2% F1 / 17.5% EM` Zero-Shot** and **`39.8% F1 / 20.8% EM` FT** â€” vs **`0.7% F1 / 0.0% EM` Shuffled-Sham** (`+39.1 pp` F1) and `0.6% F1` Noise!

### Private Multi-Agent Hive-Mind Merging (`HotpotQA` 2-Hop Bridge QA, `n=140`)
Isolated Agent A reads only `Doc 1` (`V_A`); isolated Agent B reads only `Doc 2` (`V_B`); **Blind Solver C (`100% Frozen E4B`, zero text!)** receives `[V_A ; V_B]`:
- `Blind Solver C`: `10.0% EM / 16.9% F1`
- `Agent A Only (V_A)`: `22.9% EM / 29.1% F1`
- `Agent B Only (V_B)`: `42.9% EM / 49.5% F1`
- `Shuffled-Doc-B Sham ([V_A ; V_B_wrong])`: `17.1% EM / 22.4% F1`
- **`Hive-Mind Merge ([V_A ; V_B])`**: **`55.7% EM / 65.1% F1`** (**`+38.6 pp` EM over Shuffled-B Sham**, `+32.8 pp` over Agent A, `+12.8 pp` over Agent B; 78% of `Full-Text 2-Doc Oracle = 71.4% EM / 77.0% F1`!).

---

## 5. Blind-Image Sensory Telepathy & "Telepathy Wiretap" AI Safety Audit

![Sensory Telepathy and Wiretap Safety Audit](assets/telepathy_fig4_sensory_and_wiretap_safety.png)

### Blind-Image Sensory Telepathy (`n=90` Programmatic Multi-Attribute Visual Scenes)
Seer `Gemma-4-E4B` processes raw images (`color`, `shape`, `count` combinations impossible to memorize) and beams ONLY continuous visual tokens (zero pixels, zero image tokens!) to a pure text-only **Blind `Gemma-4-E4B`**:
- `Noise Control`: `8.9%` | `Blind Solo`: `16.7%` | `Shuffled-Image Sham`: `22.2%`
- **`Sensory Telepathy K=32 (8Ã— compression, 160 KB)`**: **`80.0%`** (**`+57.8 pp` over Sham!**)
- **`Sensory Telepathy K=64 (4Ã— compression, 320 KB)`**: **`81.1%`**
- **`Sensory Telepathy Full (256 vecs)`**: **`93.3%`** â€” exceeding even `Seer Direct Vision Oracle (91.1%)`!

### AI Safety Audit: Can Models Smuggle Covert Thoughts Past Wiretaps?
Testing nearest-neighbor vocabulary wiretapping across injection depths `L_inject âˆˆ {0, 4, 8, 14, 20}` (`26B-A4B L1 -> E4B L_inject`):
- **Layer 0 (Input Embeddings):** **`72.2%` Task EM** (`0.0%` Sham), **`98.3%` Exact Token Wiretap Leakage**, **`91.1%` Secret Answer Leakage** â€” highly capable and **98.3% transparent to a trivial vocabulary-table wiretap**.
- **Mid-Layers (`L4, L8, L14, L20`):** Naive Layer-0 wiretap leakage drops to **`0.0%`**, **AND task utility simultaneously collapses (`0.0%, 0.0%, 2.2%, 1.1%`)**!
- **Safety Implication:** Without adversarial co-training of the receiving model, zero-shot covert mid-layer smuggling into frozen transformers fails â€” providing a natural auditability barrier at Layer 0 for safe multi-agent latent communication.

---

## 6. `ticagentd` Boost Extensions: Distilled Compression, Real `ChartQA` Cross-Scale Vision & Adversarial Stealth Resistance

![Telepathy Boost: Distilled Compression, Real ChartQA Cross-Scale Vision, and Stealth Audit](assets/telepathy_fig5_boost_distill_chartqa_stealth.png)

1. **Sender-Distilled Compressed Telepathy (`26B-A4B -> Frozen E4B`):** Having `26B-A4B` internally compress passages into ~33 dense latent slots (zero question access, zero text sent) jumps compressed **`K=16` (80 KB)** by **`9.3Ã—`** (`3.3% -> 30.8% EM / 40.9% F1`, beating Matched-16-Token Text F1 `36.2%`!), **`K=8` (40 KB)** to **`22.5% EM / 30.3% F1`** (beating Matched-8-Token Text `20.0%`!), **`K=24`** to `37.5% EM / 47.1% F1`, and **`K=32` (160 KB)** to **`42.5% EM / 51.2% F1`** vs **`0.0% EM / 0.3% F1` Shuffled-Sham**!
2. **Real-World `ChartQA` & Cross-Scale Vision Telepathy (`n=80` real HuggingFace charts):**
   - `Blind Solo E4B`: `7.5%` | `Shuffled-Chart Sham`: `7.5%` | `Seer E4B Direct Vision Oracle`: `57.5%`.
   - **`E4B Vision -> Blind Text E4B (Full)`**: **`48.8%`** (`+41.3 pp` over Sham, 85% of Direct Vision Oracle with zero pixels!).
   - **`CROSS-SCALE 26B-A4B Vision -> Blind Text E4B (Full)`**: Unseen patch cosine **`0.7286`**, **`47.5%`** vs **`7.5%` Sham (`+40.0 pp`)** â€” a 6Ã— larger multimodal model beaming real chart perception directly into a blind text-only `E4B`!
3. **3-Seed Multi-Layer Cross-Species (`Qwen3.5-9B L2+L6 -> Frozen Gemma-4-E4B`):** Tight 3-seed SQuAD replication **`21.9% Â± 0.8% EM / 41.2% Â± 0.3% F1`** (`40.8%, 41.1%, 41.6%` vs `0.7%` Sham).
4. **AI Safety â€” Adversarial Anti-Wiretap Stealth Optimization Pareto (`Î» âˆˆ {0, 0.5, 1.5, 4.0, 10.0}`):** Explicitly penalizing cosine similarity to true vocabulary embeddings while training a bridge into 100% Frozen `E4B` hits a **hard transparency floor**: cutting answer leakage from `91.1%` (`Î»=0`) down to `55.6%` (`Î»=4`) costs **`-20.0 pp` utility** (`57.8% -> 37.8% EM`), and pushing harder (`Î»=10`) saturates at `42.2% EM / 71.1% AnsLeak` â€” proving frozen-receiver Layer-0 telepathy resists steganographic evasion!

---

## 7. Implications, Potential Applications & Governance Framework

Grounded strictly in our verified metrics (accounting honestly for wire-size math: `5 KB`/slot bf16 on `E4B` is larger than UTF-8 text on a WAN, but **20–100× smaller than full multi-layer KV caches** and `<1–3 ms` over cluster LAN/RDMA):

### 7.1 Inference Systems & Edge Serving
1. **Cross-Scale Vision Disaggregation (Heterogeneous EPD):** Current serving stacks (vLLM Disaggregated Encoder, SGLang EPD + Mooncake) bind vision encoders 1-to-1 to the same VLM scale. Demonstrating `26B-A4B Vision → Blind Text E4B` (`47.5%` on real `ChartQA` vs `7.5%` sham, `cos = 0.7286`; `93.3%` full / `80.0%` at `8×` compression on synthetic scenes) shows a centralized multimodal tier can feed **vision-stripped, text-only edge models** via a ~14–40 MB bridge — eliminating edge ViT compute/VRAM. *(Fine-grained OCR/charts require full spatial patches over LAN rather than aggressive `K=64` pruning.)*
2. **Disaggregated Cloud Reasoning → Sub-200ms Edge Finalization:** Beaming `26B-A4B` reasoning states into frozen `E4B` yields `86.7%` GSM8K in `157.0 ms` (`2.66` output tokens, `37×` faster receiver latency than `E4B` CoT's `5,832 ms`). Most practical for **batched, cached, or async cloud plans** where the edge device performs fast local formatting, structured tool calls, or user-private follow-ups without burning battery on 100-token CoT loops.
3. **Zero-Retrain Fleet Agility & Serving-Stack Design:** Because closed-form Ridge fits in `1.3s` (`+3s` Residual MLP) and receiver weights remain **100% frozen**, upgrading a cloud flagship only requires recalibrating and shipping a tiny `.safetensors` bridge — zero edge re-certification or LoRA swapping. Our U-shaped tomography (`L1: 74.2% → L20: 10.8% → L26: 38.3%`) further establishes an architectural rule: **tap early (`L1–L4`)** for early-exit factual prefill and inject at `L0` via PLE-zeroed `inputs_embeds` (~5-line vLLM/SGLang patch, avoiding intrusive per-layer KV-cache hooks).
4. **Tight-Slot Edge Conditioning Requires Sender Distillation:** Naive pooling destroys token identity (`0.0%` at `K=16`), whereas sender-side distillation lifts `K=16` (`80 KB`) `9.3×` (`30.8% EM / 40.9% F1`, beating matched-16-token text F1 `36.2%`).

### 7.2 Multi-Agent Orchestration & Cross-Ecosystem Interoperability
1. **Parallel Read-and-Forward Worker Pools (`HotpotQA` 2-Hop Synthesis):** Siloed workers encode independent documents in parallel and stream `[V_A ; V_B]` straight into a frozen synthesizer (`55.7% EM / 65.1% F1` vs `17.1%` sham) without autoregressive intermediate summaries. *(Currently reliable at 2 full-context hops; scaling to 3+ workers requires sender-side distillation and slot gating to suppress distractor interference.)*
2. **Cross-Vendor Fact Handoff & 1.3s Compatibility Screening:** Word-span Ridge alignment (`Qwen3.5-9B → Frozen Gemma-4-E4B`, `41.2% ± 0.3% F1` vs `0.7%` sham, `cos = 0.8412`) operationalizes the Platonic Representation Hypothesis as a sub-2-second CI/routing compatibility probe across open-weight families (effective for entity/lexical grounding at `L1–L6`; cross-species multi-step arithmetic remains an open gap).
3. **Workflow Isolation — Explicitly Not Cryptographic Privacy:** Siloing workers prevents peer-to-peer context leakage and indirect prompt-injection sprawl across departments, while keeping Solver C's Layer-0 input auditable by enterprise DLP/safety monitors in real time. Because Layer-0 vectors are `98.3%` token-readable, cryptographic confidentiality still requires standard TLS/RBAC/TEEs.

### 7.3 Frontier AI Safety, Governance & Interpretability
1. **Vocabulary-Anchored "Glass-Box" Governance Primitive:** While continuous transfer blinds output-only CoT monitors (`101 tok → 2.7 tok` on GSM8K), mandating **weight-frozen receivers + Layer-0-only latent ingress** restores oversight: a zero-cost `E_vocab` nearest-neighbor wiretap decodes `98.3%` of exact tokens (`91.1%` of answers) before the receiver executes, enabling real-time text safety filtering on continuous latent buses.
2. **Structural Resistance to Smuggling vs. the Co-Training Danger:** Zero-shot mid-layer smuggling (`L4–L20`) destroys task utility (`0.0–2.2%`), and explicit adversarial stealth training (`λ = 0..10`) into a frozen receiver incurs a `-20 pp` EM tax while still leaving `55.6–71.1%` of answers readable. *(Caveats: defenders should use top-k/semantic monitors rather than argmax alone, non-lexical vision packets lack a 1-to-1 word table, and any end-to-end **co-training of receiver weights** breaks the vocabulary anchor and must be governed as an opaque channel.)*
3. **The Mechanistic "Monitorability Trough" (`L14–L20`):** Linear/embedding oversight tools are strong at input/output boundaries (`L0–L4`, `L26+`) but lose ~85% of factual decodability at `L20` (`10.8%`), pinpointing where mid-layer latent loops create interpretability blind spots.

---

## 8. Artifacts & Reproducibility
- Canonical JSON: [FINAL_TELEPATHY_MASTER.json](results/FINAL_TELEPATHY_MASTER.json)
- Suite script: [run_telepathy_suite.py](experiments/run_telepathy_suite.py)
- 20-second Broadcast Demo MP4: [gemma4_telepathy_demo.mp4](assets/gemma4_telepathy_demo.mp4)

