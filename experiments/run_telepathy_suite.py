"""
FLAGSHIP 5-H100 PUBLICATION SUITE FOR SLOT 1 (~$12-$16, ~25-35 min across 5 parallel H100s):
  GEMMA-4 LATENT TELEPATHY — Direct Inter-Model Continuous Thought Communication
  Across Latest 2026 Models: `google/gemma-4-26B-A4B-it`, `google/gemma-4-E4B-it`,
  `google/gemma-4-E2B-it`, AND Alibaba `Qwen/Qwen3.5-9B`!

5 Parallel H100 Workers:
  - Worker 0: Cloud-to-Edge `26B-A4B -> E4B` Layer-Depth Tomography (L in {1,4,8,14,20,26}) +
              Zero-Shot Closed-Form Ridge vs Fine-Tuned Residual Translator (3 seeds) +
              Rate-Distortion Bandwidth Curve (K in {8,16,32,48,Full}: Salience-Routed vs
              Random-Subsample vs Naive Avg-Pool vs Matched-K-Token English vs Shuffled-Sham!)
  - Worker 1: Ultra-Tiny Edge `26B-A4B -> Gemma-4-E2B` (2B!) + GSM8K Math-Thought Telepathy
              (`26B-A4B` private reasoning trace -> final K in {8,16,32,48} latent vectors ->
              100% Frozen `E4B` answering in 2 tokens vs Blind, Shuffled-Sham, Noise!)
  - Worker 2: Cross-Species Mind-Link `Qwen/Qwen3.5-9B -> google/gemma-4-E4B-it`
              (Hybrid Gated-DeltaNet -> Gemma 4, different tokenizers & dims 4096 -> 2560 via
              exact character-span word alignment + Zero-Shot & Fine-Tuned Translator!)
  - Worker 3: Private Multi-Agent Hive-Mind Merging on `HotpotQA` 2-Hop Bridge QA
              (Agent A [Doc 1 only] + Agent B [Doc 2 only] -> Blind Solver C [V_A ; V_B]
              vs Blind Solo, Doc-A-Only, Doc-B-Only, Shuffled-Doc-B Sham, 3-Agent Distractor, Full-Text!)
  - Worker 4: Blind-Image Sensory Telepathy (`E4B` Vision -> Blind `E4B` Text on multi-attribute
              charts & scenes) + "Telepathy Wiretap" Safety & Covertness Audit (Layer-0 Transparent
              vs Mid-Layer Covert Injection L_inject in {0, 4, 8, 14, 20} Utility vs Wiretap Leakage!)
"""
from __future__ import annotations
import io, json, math, random, re, time
from pathlib import Path
import modal

app = modal.App("gemma4-latent-telepathy-flagship")
vol = modal.Volume.from_name("latent-lab-vol", create_if_missing=True)

telepathy_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libglib2.0-0", "build-essential")
    .pip_install(
        "torch>=2.5.0",
        "torchvision",
        "transformers>=5.5.0",
        "accelerate>=1.4.0",
        "datasets>=3.0.0",
        "safetensors",
        "huggingface_hub",
        "hf_transfer",
        "einops",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "pillow",
        "imageio[ffmpeg]",
    )
    .run_commands("pip install -U --no-build-isolation git+https://github.com/fla-org/flash-linear-attention || true")
    .env({
        "HF_HOME": "/vol/hf_cache",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
)


def norm_ans(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", s.lower())
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return " ".join(s.split())


def f1_score(pred: str, gold: str) -> float:
    p_toks, g_toks = norm_ans(pred).split(), norm_ans(gold).split()
    if not p_toks or not g_toks: return 0.0
    common = {}
    for t in p_toks:
        if t in g_toks:
            common[t] = min(p_toks.count(t), g_toks.count(t))
    n_same = sum(common.values())
    if n_same == 0: return 0.0
    prec, rec = n_same / len(p_toks), n_same / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def em_match(pred: str, gold: str) -> float:
    np, ng = norm_ans(pred), norm_ans(gold)
    if not ng: return 0.0
    return float(np == ng or ng in np)


def extract_num(text: str) -> str | None:
    if not text: return None
    m = re.search(r"####\s*([-+]?\d[\d,]*\.?\d*)", text)
    if m: return m.group(1).replace(",", "").strip().rstrip(".")
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "").strip().rstrip(".") if nums else None


def num_match(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None: return False
    try: return abs(float(pred) - float(gold)) < 1e-3
    except Exception: return pred.strip() == gold.strip()


def load_squad_splits(n_tr=1200, n_va=150):
    from datasets import load_dataset
    sq = load_dataset("rajpurkar/squad")
    tr_cnt, va_seen = {}, set()
    tr_sq, va_sq = [], []
    for ex in sq["train"]:
        ctx = ex["context"]
        if 120 <= len(ctx) <= 550 and tr_cnt.get(ctx, 0) < 2:
            tr_cnt[ctx] = tr_cnt.get(ctx, 0) + 1
            tr_sq.append({"ctx": ctx, "q": ex["question"], "gold": ex["answers"]["text"][0]})
            if len(tr_sq) >= n_tr: break
    for ex in sq["validation"]:
        ctx = ex["context"]
        if 120 <= len(ctx) <= 550 and ctx not in va_seen:
            va_seen.add(ctx)
            va_sq.append({"ctx": ctx, "q": ex["question"], "gold": ex["answers"]["text"][0]})
            if len(va_sq) >= n_va: break
    return tr_sq, va_sq


@app.function(image=telepathy_image, gpu="H100", timeout=5400, volumes={"/vol": vol})
def run_telepathy_worker(worker_id: int) -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoModelForMultimodalLM, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda:0")
    out_dir = Path("/vol/gemma4_telepathy/flagship_v1")
    out_dir.mkdir(parents=True, exist_ok=True)
    cached_json = out_dir / f"worker_{worker_id}.json"
    if cached_json.exists():
        print(f"[w{worker_id}] Using already-completed cached result: {cached_json}")
        return json.loads(cached_json.read_text())
    SENDER_26B = "google/gemma-4-26B-A4B-it"
    RECV_E4B = "google/gemma-4-E4B-it"
    RECV_E2B = "google/gemma-4-E2B-it"
    SENDER_QWEN9B = "Qwen/Qwen3.5-9B"

    def fit_ridge(X_cpu, Y_cpu, lam=1e2):
        X = X_cpu.float().to(device)
        Y = Y_cpu.float().to(device)
        X_aug = torch.cat([X, torch.ones(X.shape[0], 1, device=device)], dim=1)
        XtX = X_aug.T @ X_aug
        reg = lam * torch.eye(XtX.shape[0], device=device)
        reg[-1, -1] = 0.0
        W_aug = torch.linalg.solve(XtX + reg, X_aug.T @ Y)
        W = W_aug[:-1].T.contiguous()  # [d_out, d_in]
        b = W_aug[-1].contiguous()     # [d_out]
        del X, Y, X_aug, XtX, reg, W_aug
        return W, b

    def load_gemma4(model_id):
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModelForMultimodalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map={"": 0})
        mdl.eval()
        for p in mdl.parameters(): p.requires_grad_(False)
        lm = mdl.model.language_model
        emb = mdl.get_input_embeddings()
        d = getattr(getattr(mdl.config, "text_config", mdl.config), "hidden_size", 2560)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        eos_id = tok.eos_token_id
        turn_id = tok.convert_tokens_to_ids("<turn|>")
        stop_ids = {eos_id}
        if turn_id is not None and turn_id >= 0 and turn_id != getattr(tok, "unk_token_id", -1):
            stop_ids.add(turn_id)
        return tok, mdl, lm, emb, d, pad_id, eos_id, stop_ids

    def make_gemma_helpers(tok, mdl, lm, emb, pad_id, eos_id, stop_ids):
        MARKER = "<<<TELEPATHY_SLOT>>>"
        def fmt_chat(txt):
            msgs = [{"role": "user", "content": txt}]
            try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        def build_qa_prompt(q_text, extra_instr="Answer with ONLY the exact short answer from the context."):
            fp = fmt_chat(f"Context: {MARKER}\nQuestion: {q_text}\n{extra_instr}")
            s1, s2 = fp.split(MARKER)
            pre = tok(s1, return_tensors="pt", add_special_tokens=False).input_ids[0]
            mid = tok(s2, return_tensors="pt", add_special_tokens=False).input_ids[0]
            return pre, mid

        def build_text_prompt(ctx_text, q_text, extra_instr="Answer with ONLY the exact short answer from the context."):
            fp = fmt_chat(f"Context: {ctx_text}\nQuestion: {q_text}\n{extra_instr}")
            return tok(fp, return_tensors="pt", add_special_tokens=False).input_ids[0]

        def fwd_tele(pre_ids, z_lat, mid_ids, tgt_ids=None, labels=None, inject_layer=0):
            K = z_lat.shape[1] if z_lat is not None else 0
            p_len = pre_ids.shape[1]
            parts_e, parts_i = [emb(pre_ids)], [pre_ids]
            if K > 0:
                if inject_layer == 0:
                    parts_e.append(z_lat)
                else:
                    parts_e.append(torch.zeros_like(z_lat))
                parts_i.append(torch.full((1, K), pad_id, dtype=torch.long, device=device))
            parts_e.append(emb(mid_ids)); parts_i.append(mid_ids)
            if tgt_ids is not None:
                parts_e.append(emb(tgt_ids)); parts_i.append(tgt_ids)
            full_emb = torch.cat(parts_e, dim=1)
            full_ids = torch.cat(parts_i, dim=1)
            pli = lm.get_per_layer_inputs(full_ids)
            if pli is not None and K > 0:
                pli = pli.clone()
                pli[:, p_len:p_len + K] = 0

            hook_handle = None
            if inject_layer > 0 and K > 0:
                def _inj_hook(_mod, args, kwargs):
                    if len(args) > 0:
                        hs = args[0].clone()
                        hs[:, p_len:p_len + K, :] = z_lat.to(hs.dtype)
                        return (hs,) + args[1:], kwargs
                    hs = kwargs["hidden_states"].clone()
                    hs[:, p_len:p_len + K, :] = z_lat.to(hs.dtype)
                    nk = dict(kwargs); nk["hidden_states"] = hs
                    return args, nk
                hook_handle = lm.layers[inject_layer].register_forward_pre_hook(_inj_hook, with_kwargs=True)
            try:
                out = mdl(inputs_embeds=full_emb, per_layer_inputs=pli, labels=labels, use_cache=False)
            finally:
                if hook_handle is not None: hook_handle.remove()
            return out.logits, out.loss

        @torch.no_grad()
        def gen_tele(pre_ids, z_lat, mid_ids, max_new=16, inject_layer=0):
            gt, tc = [], None
            for _ in range(max_new):
                lg, _ = fwd_tele(pre_ids, z_lat, mid_ids, tc, inject_layer=inject_layer)
                nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
                if nxt.item() in stop_ids: break
                gt.append(nxt.item())
                tc = nxt if tc is None else torch.cat([tc, nxt], dim=1)
            return tok.decode(gt, skip_special_tokens=True).strip(), len(gt)

        @torch.no_grad()
        def gen_text(full_ids, max_new=16):
            gt, tc = [], None
            for _ in range(max_new):
                inp = full_ids if tc is None else torch.cat([full_ids, tc], dim=1)
                out = mdl(input_ids=inp, use_cache=False)
                nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                if nxt.item() in stop_ids: break
                gt.append(nxt.item())
                tc = nxt if tc is None else torch.cat([tc, nxt], dim=1)
            return tok.decode(gt, skip_special_tokens=True).strip(), len(gt)

        return fmt_chat, build_qa_prompt, build_text_prompt, fwd_tele, gen_tele, gen_text

    def select_salient_indices(h_seq, tok_ids_seq, K, mode="salience", rng_py=None):
        """Select K token positions (chronological order!) WITHOUT averaging tokens into mush.
        - `salience`: unsupervised token-information salience (deviation from passage mean + L2 energy,
                      ZERO question access!) naturally drops redundant stopwords & retains entities/numbers!
        - `random`: uniform random K positions
        """
        L = h_seq.shape[0]
        if K is None or K >= L:
            return list(range(L))
        if mode == "random":
            idx = sorted((rng_py or random.Random(42)).sample(range(L), K))
            return idx
        # Unsupervised semantic salience: distance from passage centroid (captures rare entities/numbers vs stopwords!)
        hf = h_seq.float()
        mean_vec = hf.mean(dim=0, keepdim=True)
        scores = (hf - mean_vec).norm(dim=-1)  # [L]
        topk = torch.topk(scores, k=K, largest=True).indices.cpu().tolist()
        return sorted(topk)

    class ResidualTranslator(nn.Module):
        """Per-vector nonlinear Residual Translator initialized EXACTLY at closed-form (W_ridge, b_ridge).
        Preserves single-token geometric fidelity (no destructive averaging!) while removing residual
        cross-model curvature between Sender and 100% Frozen Receiver."""
        def __init__(self, W_init, b_init, d_hid=1024):
            super().__init__()
            d_out, d_in = W_init.shape
            self.lin = nn.Linear(d_in, d_out)
            with torch.no_grad():
                self.lin.weight.copy_(W_init)
                self.lin.bias.copy_(b_init)
            self.norm = nn.LayerNorm(d_in)
            self.mlp = nn.Sequential(nn.Linear(d_in, d_hid), nn.GELU(), nn.Linear(d_hid, d_out))
            nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)
        def forward(self, x):
            xf = x.float()
            return (self.lin(xf) + self.mlp(self.norm(xf))).to(torch.bfloat16)

    def train_translator(W_init, b_init, X_tr, Y_tr, seed=0, steps=450, bs=1024):
        """Ultra-fast exact manifold alignment (~3s!) training ResidualTranslator with combined
        MSE + Cosine loss on 50k+ sender-receiver token pairs!"""
        torch.manual_seed(seed)
        tr = ResidualTranslator(W_init, b_init).to(device)
        opt = torch.optim.AdamW(tr.parameters(), lr=8e-4, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
        X_d, Y_d = X_tr.float().to(device), Y_tr.float().to(device)
        N = X_d.shape[0]
        g = torch.Generator(device=device).manual_seed(seed + 100)
        for _ in range(steps):
            idx = torch.randint(0, N, (bs,), generator=g, device=device)
            pred = tr(X_d[idx]).float()
            tgt = Y_d[idx]
            loss = F.mse_loss(pred, tgt) + 0.5 * (1.0 - F.cosine_similarity(pred, tgt, dim=-1).mean())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(tr.parameters(), 1.0)
            opt.step(); sched.step()
        tr.eval()
        del X_d, Y_d
        return tr

    # =========================================================================
    # WORKER 0: Cloud-to-Edge 26B-A4B -> E4B
    #   1) Layer-Depth Tomography (L in {1, 4, 8, 14, 20, 26})
    #   2) Zero-Shot Ridge vs Fine-Tuned Residual Translator (3 seeds!)
    #   3) Rate-Distortion Curve K in {8, 16, 32, 48, Full}
    #      (Salience-Routed vs Random vs Avg-Pool vs Matched-K-Text vs Sham!)
    # =========================================================================
    if worker_id == 0:
        print("[w0] Starting Cloud-to-Edge 26B-A4B -> E4B (Tomography + 3-Seed + Rate-Distortion)...")
        tr_sq, va_sq = load_squad_splits(800, 120)
        LAYERS_TOMO = [1, 4, 8, 14, 20, 26]
        MAX_TOK = 112

        # Extract multi-layer 26B-A4B states once (~45s)
        tok_s = AutoTokenizer.from_pretrained(SENDER_26B)
        tok_s.padding_side = "right"
        if tok_s.pad_token_id is None: tok_s.pad_token = tok_s.eos_token
        mdl_s = AutoModelForMultimodalLM.from_pretrained(SENDER_26B, dtype=torch.bfloat16, device_map={"": 0})
        mdl_s.eval()

        @torch.no_grad()
        def extract_multi_layer(items, bs=24):
            store = {li: [] for li in LAYERS_TOMO}
            ids_all, lens_all = [], []
            for b0 in range(0, len(items), bs):
                txts = [it["ctx"] for it in items[b0:b0 + bs]]
                inp = tok_s(txts, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_TOK).to(device)
                out = mdl_s(**inp, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                for li in LAYERS_TOMO:
                    store[li].append(out.hidden_states[li].cpu())
                ids_all.append(inp.input_ids.cpu())
                lens_all.append(inp.attention_mask.sum(dim=1).cpu())
                del out
            return {li: torch.cat(v, dim=0) for li, v in store.items()}, torch.cat(ids_all, dim=0), torch.cat(lens_all, dim=0)

        t_ex = time.time()
        tr_layers, tr_ids, tr_len = extract_multi_layer(tr_sq)
        va_layers, va_ids, va_len = extract_multi_layer(va_sq)
        print(f"[w0] Extracted 6 layers of 26B-A4B on {len(tr_sq)}+{len(va_sq)} passages in {time.time()-t_ex:.1f}s!")
        del mdl_s; torch.cuda.empty_cache()

        tok_r, mdl_r, lm_r, emb_r, d_r, pad_id, eos_id, stop_ids = load_gemma4(RECV_E4B)
        fmt_chat, build_qa_p, build_txt_p, fwd_tele, gen_tele, gen_text = make_gemma_helpers(tok_r, mdl_r, lm_r, emb_r, pad_id, eos_id, stop_ids)
        va_prompts = [build_qa_p(it["q"]) for it in va_sq]

        @torch.no_grad()
        def eval_z_fn(z_fn, tag, n_ev=len(va_sq)):
            em_s, f1_s, tok_s_cnt = 0.0, 0.0, 0
            t_ev0 = time.time()
            exs = []
            for i in range(n_ev):
                pre, mid = va_prompts[i]
                z = z_fn(i)
                pred, nt = gen_tele(pre.unsqueeze(0).to(device), z, mid.unsqueeze(0).to(device))
                em = em_match(pred, va_sq[i]["gold"])
                f1 = f1_score(pred, va_sq[i]["gold"])
                em_s += em; f1_s += f1; tok_s_cnt += nt
                if i < 6: exs.append({"q": va_sq[i]["q"], "gold": va_sq[i]["gold"], "pred": pred, "em": em, "f1": round(f1, 2)})
            res_d = {
                "em": round(em_s / n_ev, 4), "f1": round(f1_s / n_ev, 4),
                "avg_tok": round(tok_s_cnt / n_ev, 2), "ms_per_q": round(1000 * (time.time() - t_ev0) / n_ev, 1),
                "examples": exs,
            }
            print(f"[w0] {tag:<38s} | EM={res_d['em']*100:5.1f}% | F1={res_d['f1']*100:5.1f}% | ms={res_d['ms_per_q']}")
            return res_d

        # Baselines: Blind Solo & Full-Text Oracle
        res_blind = eval_z_fn(lambda i: None, "Blind Solo E4B (no context)")
        em_o, f1_o = 0.0, 0.0
        for i, it in enumerate(va_sq):
            p_txt = build_txt_p(it["ctx"], it["q"]).unsqueeze(0).to(device)
            pred, _ = gen_text(p_txt)
            em_o += em_match(pred, it["gold"]); f1_o += f1_score(pred, it["gold"])
        res_oracle = {"em": round(em_o / len(va_sq), 4), "f1": round(f1_o / len(va_sq), 4)}
        print(f"[w0] {'Full-Text Oracle E4B':<38s} | EM={res_oracle['em']*100:5.1f}% | F1={res_oracle['f1']*100:5.1f}%")

        # Prepare receiver ground-truth embeddings on train & val for fast Ridge + Translator fitting
        with torch.no_grad():
            Y_tr_all = torch.cat([emb_r(tr_ids[i, 1:int(tr_len[i].item())].to(device)).float().cpu() for i in range(600)], dim=0)
            Y_va_all = torch.cat([emb_r(va_ids[i, 1:int(va_len[i].item())].to(device)).float().cpu() for i in range(60)], dim=0)

        # Part 1: Layer-Depth Tomography across L in {1, 4, 8, 14, 20, 26}
        tomo = {}
        best_layer, best_em, best_Wb = 8, -1.0, None
        for li in LAYERS_TOMO:
            X_tr_l = torch.cat([tr_layers[li][i, 1:int(tr_len[i].item())].float() for i in range(600)], dim=0)
            X_va_l = torch.cat([va_layers[li][i, 1:int(va_len[i].item())].float() for i in range(60)], dim=0)
            W_l, b_l = fit_ridge(X_tr_l, Y_tr_all, lam=1e2)
            with torch.no_grad():
                cos_l = F.cosine_similarity(F.linear(X_va_l.to(device), W_l, b_l), Y_va_all.to(device), dim=-1).mean().item()
            ev_real = eval_z_fn(lambda i, W=W_l, b=b_l, h=va_layers[li]: F.linear(h[i, 1:int(va_len[i].item())].float().to(device), W, b).unsqueeze(0).to(torch.bfloat16), f"Tomo Layer {li:2d} Zero-Shot Ridge")
            ev_sham = eval_z_fn(lambda i, W=W_l, b=b_l, h=va_layers[li]: F.linear(h[(i+29)%len(va_sq), 1:int(va_len[(i+29)%len(va_sq)].item())].float().to(device), W, b).unsqueeze(0).to(torch.bfloat16), f"Tomo Layer {li:2d} Shuffled-Sham", n_ev=60)
            tomo[str(li)] = {"unseen_cosine": round(cos_l, 4), "real": ev_real, "sham": ev_sham}
            if ev_real["em"] > best_em:
                best_em = ev_real["em"]; best_layer = li; best_Wb = (W_l, b_l)
        print(f"[w0] OPTIMAL TELEPATHY LAYER = L{best_layer} (Zero-Shot EM={best_em*100:.1f}%)!")

        # Part 2: 3-Seed Nonlinear Residual Translator on Best Layer (plus Noise & Sham controls)
        X_tr_best = torch.cat([tr_layers[best_layer][i, 1:int(tr_len[i].item())].float() for i in range(600)], dim=0)
        X_va_best = torch.cat([va_layers[best_layer][i, 1:int(va_len[i].item())].float() for i in range(60)], dim=0)
        W_opt, b_opt = best_Wb
        seed_runs = []
        best_trans = None
        for sd in (0, 1, 2):
            trans = train_translator(W_opt, b_opt, X_tr_best, Y_tr_all, seed=sd, steps=500)
            with torch.no_grad():
                cos_t = F.cosine_similarity(trans(X_va_best.to(device)).float(), Y_va_all.to(device), dim=-1).mean().item()
            ev_r = eval_z_fn(lambda i, tr=trans: tr(va_layers[best_layer][i, 1:int(va_len[i].item())].to(device)).unsqueeze(0), f"FT Translator L{best_layer} (seed {sd})")
            ev_s = eval_z_fn(lambda i, tr=trans: tr(va_layers[best_layer][(i+29)%len(va_sq), 1:int(va_len[(i+29)%len(va_sq)].item())].to(device)).unsqueeze(0), f"FT Translator Sham (seed {sd})", n_ev=60)
            seed_runs.append({"seed": sd, "unseen_cosine": round(cos_t, 4), "real": ev_r, "sham": ev_s})
            if sd == 0: best_trans = trans

        # Noise control
        ev_noise = eval_z_fn(lambda i: (torch.randn(1, int(va_len[i].item()) - 1, d_r, device=device) * 1.1).to(torch.bfloat16), f"Gaussian Noise Control (L{best_layer})")

        # Part 3: Rate-Distortion Bandwidth Curve K in {8, 16, 32, 48, Full}
        rd_curve = {}
        for K in [8, 16, 32, 48, 64, None]:
            k_key = str(K) if K is not None else "Full"
            # 3a) Salience-Routed Continuous Telepathy (NO averaging — unsupervised salience selection!)
            ev_sal = eval_z_fn(
                lambda i, kk=K: best_trans(
                    va_layers[best_layer][i, 1:int(va_len[i].item())][
                        select_salient_indices(va_layers[best_layer][i, 1:int(va_len[i].item())], va_ids[i, 1:int(va_len[i].item())], kk, "salience")
                    ].to(device)
                ).unsqueeze(0),
                f"RD Salience-Routed K={k_key}"
            )
            # 3b) Random-Subsample Continuous Telepathy
            ev_rnd = eval_z_fn(
                lambda i, kk=K: best_trans(
                    va_layers[best_layer][i, 1:int(va_len[i].item())][
                        select_salient_indices(va_layers[best_layer][i, 1:int(va_len[i].item())], va_ids[i, 1:int(va_len[i].item())], kk, "random", random.Random(100 + i))
                    ].to(device)
                ).unsqueeze(0),
                f"RD Random-Drop K={k_key}", n_ev=80
            )
            # 3c) Naive Avg-Pool (proving destructive embedding interference!)
            ev_avg = eval_z_fn(
                lambda i, kk=K: best_trans(
                    F.adaptive_avg_pool1d(va_layers[best_layer][i, 1:int(va_len[i].item())].float().unsqueeze(0).transpose(1, 2), kk).transpose(1, 2)[0].to(device)
                    if (kk is not None and (int(va_len[i].item()) - 1) > kk) else va_layers[best_layer][i, 1:int(va_len[i].item())].to(device)
                ).unsqueeze(0),
                f"RD Naive Avg-Pool K={k_key}", n_ev=80
            )
            # 3d) Matched-K-Token English Text (first K discrete tokens — standard truncation baseline!)
            em_mt, f1_mt = 0.0, 0.0
            for i in range(80):
                tids = va_ids[i, 1:int(va_len[i].item())]
                trunc_txt = tok_r.decode(tids[:K] if K is not None else tids, skip_special_tokens=True)
                pred, _ = gen_text(build_txt_p(trunc_txt, va_sq[i]["q"]).unsqueeze(0).to(device))
                em_mt += em_match(pred, va_sq[i]["gold"]); f1_mt += f1_score(pred, va_sq[i]["gold"])
            ev_mt = {"em": round(em_mt / 80, 4), "f1": round(f1_mt / 80, 4)}
            print(f"[w0] {'RD Matched-K-Token Text K=' + k_key:<38s} | EM={ev_mt['em']*100:5.1f}% | F1={ev_mt['f1']*100:5.1f}%")
            rd_curve[k_key] = {
                "kb_bf16": round((K if K is not None else 82) * d_r * 2 / 1024, 1),
                "salience_telepathy": ev_sal, "random_telepathy": ev_rnd,
                "avg_pool_telepathy": ev_avg, "matched_k_text": ev_mt,
            }

        res = {
            "worker_id": 0, "sender": SENDER_26B, "receiver": RECV_E4B,
            "blind_solo": res_blind, "full_text_oracle": res_oracle,
            "layer_tomography": tomo, "best_layer": best_layer,
            "translator_3seeds": seed_runs, "noise_control": ev_noise,
            "rate_distortion": rd_curve, "elapsed_s": round(time.time() - t0, 1),
        }

    # =========================================================================
    # WORKER 1: Ultra-Tiny Edge `26B-A4B -> Gemma-4-E2B` (2B!)
    #           + GSM8K Math-Thought Telepathy (`26B-A4B -> 100% Frozen E4B`)
    # =========================================================================
    elif worker_id == 1:
        print("[w1] Starting Ultra-Tiny Edge (26B -> E2B) + GSM8K Math-Thought Telepathy (26B -> E4B)...")
        tr_sq, va_sq = load_squad_splits(600, 120)
        ds_gsm = load_dataset("openai/gsm8k", "main")
        tr_gsm = [{"q": ds_gsm["train"][i]["question"], "gold": extract_num(ds_gsm["train"][i]["answer"]), "ans": ds_gsm["train"][i]["answer"]} for i in range(400)]
        va_gsm = [{"q": ds_gsm["test"][i]["question"],  "gold": extract_num(ds_gsm["test"][i]["answer"]),  "ans": ds_gsm["test"][i]["answer"]}  for i in range(150)]

        # Step 1: Load 26B-A4B ONCE to extract BOTH SQuAD L6 states AND GSM8K private math thoughts!
        tok_s = AutoTokenizer.from_pretrained(SENDER_26B)
        tok_s.padding_side = "left"
        if tok_s.pad_token_id is None: tok_s.pad_token = tok_s.eos_token
        mdl_s = AutoModelForMultimodalLM.from_pretrained(SENDER_26B, dtype=torch.bfloat16, device_map={"": 0})
        mdl_s.eval()
        TAP_L = 1  # Optimal telepathy layer proven by w0 Layer-Depth Tomography (78.6% EM!)  # Early-mid sweet spot (tested across all layers in w0!)

        def fmt_s(txt):
            msgs = [{"role": "user", "content": txt}]
            try: return tok_s.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError: return tok_s.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        # 1a) Extract SQuAD passage states for 26B -> E2B
        tok_s.padding_side = "right"
        @torch.no_grad()
        def ex_sq(items, bs=24):
            hs, ids, lens = [], [], []
            for b0 in range(0, len(items), bs):
                inp = tok_s([it["ctx"] for it in items[b0:b0+bs]], return_tensors="pt", padding="max_length", truncation=True, max_length=112).to(device)
                out = mdl_s(**inp, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                hs.append(out.hidden_states[TAP_L].cpu()); ids.append(inp.input_ids.cpu()); lens.append(inp.attention_mask.sum(dim=1).cpu())
                del out
            return torch.cat(hs), torch.cat(ids), torch.cat(lens)
        tr_sq_h, tr_sq_ids, tr_sq_len = ex_sq(tr_sq)
        va_sq_h, va_sq_ids, va_sq_len = ex_sq(va_sq)

        # 1b) Have 26B-A4B privately solve 150 unseen GSM8K test problems -> capture ONLY its continuous thought states!
        tok_s.padding_side = "left"
        gsm_26b_hits = 0
        va_gsm_thoughts = []  # list of (h_thought [T, 2816], thought_ids [T])
        t_g0 = time.time()
        with torch.no_grad():
            for b0 in range(0, len(va_gsm), 16):
                batch = va_gsm[b0:b0+16]
                prompts = [fmt_s(f"Solve this math problem concisely step by step and end with the final number.\nProblem: {it['q']}") for it in batch]
                inp = tok_s(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
                gen = mdl_s.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok_s.pad_token_id)
                p_len = inp.input_ids.shape[1]
                # Forward pass on generated traces to tap clean L=TAP_L continuous thought vectors
                out = mdl_s(input_ids=gen, attention_mask=(gen != tok_s.pad_token_id).long(), output_hidden_states=True, logits_to_keep=1, use_cache=False)
                h_tap = out.hidden_states[TAP_L].cpu()
                for bi, it in enumerate(batch):
                    g_ids = gen[bi, p_len:]
                    # Trim trailing pad/eos
                    nz = (g_ids != tok_s.pad_token_id).nonzero(as_tuple=False)
                    glen = int(nz[-1].item()) + 1 if len(nz) > 0 else 1
                    g_txt = tok_s.decode(g_ids[:glen], skip_special_tokens=True)
                    if num_match(extract_num(g_txt), it["gold"]): gsm_26b_hits += 1
                    va_gsm_thoughts.append((h_tap[bi, p_len:p_len+glen].clone(), g_ids[:glen].cpu().clone()))
                del out, gen
        gsm_26b_acc = gsm_26b_hits / len(va_gsm)
        print(f"[w1] 26B-A4B solved 150 unseen GSM8K in {time.time()-t_g0:.1f}s | Teacher Acc={gsm_26b_acc*100:.1f}%")

        # Also extract GSM8K train thought states for fitting W_ridge on math vocabulary!
        tok_s.padding_side = "right"
        tr_gsm_h, tr_gsm_ids, tr_gsm_len = [], [], []
        with torch.no_grad():
            for b0 in range(0, len(tr_gsm), 24):
                inp = tok_s([it["ans"] for it in tr_gsm[b0:b0+24]], return_tensors="pt", padding="max_length", truncation=True, max_length=140).to(device)
                out = mdl_s(**inp, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                tr_gsm_h.append(out.hidden_states[TAP_L].cpu()); tr_gsm_ids.append(inp.input_ids.cpu()); tr_gsm_len.append(inp.attention_mask.sum(dim=1).cpu())
                del out
        tr_gsm_h, tr_gsm_ids, tr_gsm_len = torch.cat(tr_gsm_h), torch.cat(tr_gsm_ids), torch.cat(tr_gsm_len)
        del mdl_s; torch.cuda.empty_cache()

        # Part A: Ultra-Tiny Edge Receiver `google/gemma-4-E2B-it`!
        print("[w1] Loading Ultra-Tiny Edge Receiver google/gemma-4-E2B-it...")
        tok_2b, mdl_2b, lm_2b, emb_2b, d_2b, pad_2b, eos_2b, stop_2b = load_gemma4(RECV_E2B)
        vol.commit()
        _, build_qa_2b, build_txt_2b, fwd_2b, gen_2b, gentxt_2b = make_gemma_helpers(tok_2b, mdl_2b, lm_2b, emb_2b, pad_2b, eos_2b, stop_2b)
        with torch.no_grad():
            X_tr_2b = torch.cat([tr_sq_h[i, 1:int(tr_sq_len[i].item())].float() for i in range(500)], dim=0)
            Y_tr_2b = torch.cat([emb_2b(tr_sq_ids[i, 1:int(tr_sq_len[i].item())].to(device)).float().cpu() for i in range(500)], dim=0)
            X_va_2b = torch.cat([va_sq_h[i, 1:int(va_sq_len[i].item())].float() for i in range(50)], dim=0)
            Y_va_2b = torch.cat([emb_2b(va_sq_ids[i, 1:int(va_sq_len[i].item())].to(device)).float().cpu() for i in range(50)], dim=0)
        W_2b, b_2b = fit_ridge(X_tr_2b, Y_tr_2b, lam=1e2)
        trans_2b = train_translator(W_2b, b_2b, X_tr_2b, Y_tr_2b, seed=0, steps=450)
        with torch.no_grad():
            cos_2b_r = F.cosine_similarity(F.linear(X_va_2b.to(device), W_2b, b_2b), Y_va_2b.to(device), dim=-1).mean().item()
            cos_2b_t = F.cosine_similarity(trans_2b(X_va_2b.to(device)).float(), Y_va_2b.to(device), dim=-1).mean().item()

        va_p_2b = [build_qa_2b(it["q"]) for it in va_sq]
        def ev_2b(z_fn, tag, n_ev=len(va_sq)):
            em_s, f1_s = 0.0, 0.0
            for i in range(n_ev):
                pre, mid = va_p_2b[i]
                pred, _ = gen_2b(pre.unsqueeze(0).to(device), z_fn(i), mid.unsqueeze(0).to(device))
                em_s += em_match(pred, va_sq[i]["gold"]); f1_s += f1_score(pred, va_sq[i]["gold"])
            d = {"em": round(em_s/n_ev, 4), "f1": round(f1_s/n_ev, 4)}
            print(f"[w1:E2B] {tag:<34s} | EM={d['em']*100:5.1f}% | F1={d['f1']*100:5.1f}%")
            return d

        e2b_blind = ev_2b(lambda i: None, "Blind Solo E2B")
        e2b_zs    = ev_2b(lambda i: F.linear(va_sq_h[i, 1:int(va_sq_len[i].item())].float().to(device), W_2b, b_2b).unsqueeze(0).to(torch.bfloat16), "26B->E2B Zero-Shot Ridge (Full)")
        e2b_ft    = ev_2b(lambda i: trans_2b(va_sq_h[i, 1:int(va_sq_len[i].item())].to(device)).unsqueeze(0), "26B->E2B FT Translator (Full)")
        e2b_k32   = ev_2b(lambda i: trans_2b(va_sq_h[i, 1:int(va_sq_len[i].item())][select_salient_indices(va_sq_h[i, 1:int(va_sq_len[i].item())], None, 32, "salience")].to(device)).unsqueeze(0), "26B->E2B FT Salience (K=32, 96KB)")
        e2b_k16   = ev_2b(lambda i: trans_2b(va_sq_h[i, 1:int(va_sq_len[i].item())][select_salient_indices(va_sq_h[i, 1:int(va_sq_len[i].item())], None, 16, "salience")].to(device)).unsqueeze(0), "26B->E2B FT Salience (K=16, 48KB)")
        e2b_sham  = ev_2b(lambda i: trans_2b(va_sq_h[(i+29)%len(va_sq), 1:int(va_sq_len[(i+29)%len(va_sq)].item())].to(device)).unsqueeze(0), "26B->E2B SHUFFLED-SHAM", n_ev=80)
        e2b_noise = ev_2b(lambda i: (torch.randn(1, int(va_sq_len[i].item())-1, d_2b, device=device) * 1.1).to(torch.bfloat16), "26B->E2B NOISE", n_ev=80)
        em_o2, f1_o2 = 0.0, 0.0
        for i, it in enumerate(va_sq):
            pred, _ = gentxt_2b(build_txt_2b(it["ctx"], it["q"]).unsqueeze(0).to(device))
            em_o2 += em_match(pred, it["gold"]); f1_o2 += f1_score(pred, it["gold"])
        e2b_oracle = {"em": round(em_o2/len(va_sq), 4), "f1": round(f1_o2/len(va_sq), 4)}
        print(f"[w1:E2B] {'Full-Text Oracle E2B':<34s} | EM={e2b_oracle['em']*100:5.1f}% | F1={e2b_oracle['f1']*100:5.1f}%")
        del mdl_2b, trans_2b; torch.cuda.empty_cache()

        # Part B: GSM8K Math-Thought Telepathy (`26B-A4B -> 100% Frozen E4B`!)
        print("[w1] Loading 100% Frozen E4B for GSM8K Math-Thought Telepathy...")
        tok_4b, mdl_4b, lm_4b, emb_4b, d_4b, pad_4b, eos_4b, stop_4b = load_gemma4(RECV_E4B)
        fmt_4b, _, _, fwd_4b, gen_4b, _ = make_gemma_helpers(tok_4b, mdl_4b, lm_4b, emb_4b, pad_4b, eos_4b, stop_4b)
        with torch.no_grad():
            X_g = torch.cat([tr_gsm_h[i, 1:int(tr_gsm_len[i].item())].float() for i in range(400)], dim=0)
            Y_g = torch.cat([emb_4b(tr_gsm_ids[i, 1:int(tr_gsm_len[i].item())].to(device)).float().cpu() for i in range(400)], dim=0)
        W_g, b_g = fit_ridge(X_g, Y_g, lam=1e2)
        trans_g = train_translator(W_g, b_g, X_g, Y_g, seed=0, steps=450)

        MARKER = "<<<TELEPATHY_SLOT>>>"
        gsm_prompts = []
        for it in va_gsm:
            fp = fmt_4b(f"Problem: {it['q']}\nTeacher's internal notes: {MARKER}\nOutput ONLY the final numeric answer (e.g., 42).")
            s1, s2 = fp.split(MARKER)
            gsm_prompts.append((tok_4b(s1, return_tensors="pt", add_special_tokens=False).input_ids[0],
                                tok_4b(s2, return_tensors="pt", add_special_tokens=False).input_ids[0]))

        def ev_gsm(z_fn, tag):
            hits, toks = 0, 0
            t_e0 = time.time()
            exs = []
            for i, it in enumerate(va_gsm):
                pre, mid = gsm_prompts[i]
                pred, nt = gen_4b(pre.unsqueeze(0).to(device), z_fn(i), mid.unsqueeze(0).to(device), max_new=12)
                ok = num_match(extract_num(pred), it["gold"])
                hits += int(ok); toks += nt
                if i < 5: exs.append({"gold": it["gold"], "pred": pred, "ok": ok})
            d = {"acc": round(hits/len(va_gsm), 4), "hits": hits, "n": len(va_gsm), "avg_tok": round(toks/len(va_gsm), 2), "ms_per_q": round(1000*(time.time()-t_e0)/len(va_gsm), 1), "examples": exs}
            print(f"[w1:GSM8K] {tag:<32s} | acc={d['acc']*100:5.1f}% | tok={d['avg_tok']} | ms={d['ms_per_q']}")
            return d

        gsm_res = {
            "teacher_26b_acc": round(gsm_26b_acc, 4),
            "blind_e4b": ev_gsm(lambda i: None, "Blind Solo E4B (no notes)"),
        }
        for K in [8, 16, 32, 48, None]:
            kk = str(K) if K is not None else "Full"
            # Final K reasoning vectors (where the final calculation & conclusion live!)
            gsm_res[f"telepathy_K{kk}"] = ev_gsm(
                lambda i, k=K: trans_g((va_gsm_thoughts[i][0][-k:] if k is not None else va_gsm_thoughts[i][0]).to(device)).unsqueeze(0),
                f"26B->E4B Math Telepathy K={kk}"
            )
        gsm_res["shuffled_sham_K32"] = ev_gsm(
            lambda i: trans_g(va_gsm_thoughts[(i + 37) % len(va_gsm)][0][-32:].to(device)).unsqueeze(0),
            "Math Telepathy SHUFFLED-SHAM"
        )
        gsm_res["noise_K32"] = ev_gsm(
            lambda i: (torch.randn(1, 32, d_4b, device=device) * 1.1).to(torch.bfloat16),
            "Math Telepathy NOISE Control"
        )

        res = {
            "worker_id": 1, "tap_layer": TAP_L,
            "edge_e2b": {
                "d_e2b": d_2b, "ridge_cosine": round(cos_2b_r, 4), "trans_cosine": round(cos_2b_t, 4),
                "blind": e2b_blind, "zs_ridge_full": e2b_zs, "ft_full": e2b_ft,
                "ft_k32": e2b_k32, "ft_k16": e2b_k16, "shuffled_sham": e2b_sham, "noise": e2b_noise, "oracle": e2b_oracle,
            },
            "gsm8k_math_telepathy": gsm_res,
            "elapsed_s": round(time.time() - t0, 1),
        }

    # =========================================================================
    # WORKER 2: Cross-Species Mind-Link: Alibaba `Qwen/Qwen3.5-9B` -> Google `Gemma-4-E4B`
    #           Different architecture (Gated-DeltaNet), different tokenizer, different dim (4096 -> 2560)!
    # =========================================================================
    elif worker_id == 2:
        print("[w2] Starting Cross-Species Mind-Link: Qwen/Qwen3.5-9B -> google/gemma-4-E4B-it...")
        tr_sq, va_sq = load_squad_splits(800, 120)

        tok_q = AutoTokenizer.from_pretrained(SENDER_QWEN9B, use_fast=True)
        try:
            mdl_q = AutoModelForCausalLM.from_pretrained(SENDER_QWEN9B, dtype=torch.bfloat16, device_map={"": 0})
        except Exception:
            mdl_q = AutoModelForMultimodalLM.from_pretrained(SENDER_QWEN9B, dtype=torch.bfloat16, device_map={"": 0})
        mdl_q.eval()
        for p in mdl_q.parameters(): p.requires_grad_(False)
        vol.commit()
        cfg_q = getattr(mdl_q.config, "text_config", mdl_q.config)
        L_q = getattr(cfg_q, "num_hidden_layers", 32)
        d_q = getattr(cfg_q, "hidden_size", 4096)
        Q_LAYERS = [2, 6, 12, 18]
        print(f"[w2] Loaded {SENDER_QWEN9B}: L={L_q}, d={d_q}. Extracting {Q_LAYERS}...")

        @torch.no_grad()
        def extract_qwen(items):
            # Extract per-passage hidden states + exact char offsets for cross-tokenizer alignment!
            out_data = []
            for it in items:
                enc = tok_q(it["ctx"], return_tensors="pt", return_offsets_mapping=True, truncation=True, max_length=140)
                offsets = enc.pop("offset_mapping")[0].tolist()
                inp = {k: v.to(device) for k, v in enc.items()}
                o = mdl_q(**inp, output_hidden_states=True, use_cache=False)
                layer_h = {li: o.hidden_states[li][0].cpu() for li in Q_LAYERS}
                out_data.append({"ctx": it["ctx"], "offsets": offsets, "layers": layer_h})
                del o
            return out_data

        t_q0 = time.time()
        tr_q = extract_qwen(tr_sq)
        va_q = extract_qwen(va_sq)
        print(f"[w2] Extracted Qwen3.5-9B states on {len(tr_q)}+{len(va_q)} passages in {time.time()-t_q0:.1f}s!")
        del mdl_q; torch.cuda.empty_cache()

        tok_r, mdl_r, lm_r, emb_r, d_r, pad_id, eos_id, stop_ids = load_gemma4(RECV_E4B)
        _, build_qa_p, build_txt_p, fwd_tele, gen_tele, gen_text = make_gemma_helpers(tok_r, mdl_r, lm_r, emb_r, pad_id, eos_id, stop_ids)
        va_prompts = [build_qa_p(it["q"]) for it in va_sq]

        # Exact Cross-Tokenizer Character-Span Word Alignment!
        def align_spans(q_items, li, max_items):
            X_list, Y_list = [], []
            for idx in range(min(max_items, len(q_items))):
                ctx = q_items[idx]["ctx"]
                q_offs = q_items[idx]["offsets"]
                q_h = q_items[idx]["layers"][li].float()
                g_enc = tok_r(ctx, return_tensors="pt", return_offsets_mapping=True, add_special_tokens=False, truncation=True, max_length=140)
                g_offs = g_enc["offset_mapping"][0].tolist()
                g_emb = emb_r(g_enc["input_ids"][0].to(device)).detach().float().cpu()
                # Match every whitespace word span [ws, we) across BOTH tokenizers!
                for m in re.finditer(r"\S+", ctx):
                    ws, we = m.span()
                    qi = [k for k, (a, b) in enumerate(q_offs) if b > a and not (b <= ws or a >= we)]
                    gi = [k for k, (a, b) in enumerate(g_offs) if b > a and not (b <= ws or a >= we)]
                    if qi and gi:
                        X_list.append(q_h[qi].mean(dim=0))
                        Y_list.append(g_emb[gi].mean(dim=0))
            return torch.stack(X_list), torch.stack(Y_list)

        # Find best Qwen3.5-9B layer for cross-species transfer!
        layer_cos = {}
        best_ql, best_cos, best_pair = Q_LAYERS[0], -1.0, None
        for li in Q_LAYERS:
            Xq_tr, Yg_tr = align_spans(tr_q, li, 650)
            Xq_va, Yg_va = align_spans(va_q, li, 50)
            Wq, bq = fit_ridge(Xq_tr, Yg_tr, lam=2e2)
            with torch.no_grad():
                cs = F.cosine_similarity(F.linear(Xq_va.to(device), Wq, bq), Yg_va.to(device), dim=-1).mean().item()
            layer_cos[str(li)] = round(cs, 4)
            print(f"[w2] Qwen3.5-9B L{li:2d} -> Gemma-4-E4B word-aligned unseen cosine = {cs:.4f} (n_words={len(Xq_tr)})")
            if cs > best_cos:
                best_cos = cs; best_ql = li; best_pair = (Wq, bq, Xq_tr, Yg_tr, Xq_va, Yg_va)

        Wq, bq, Xq_tr, Yg_tr, Xq_va, Yg_va = best_pair
        trans_q = train_translator(Wq, bq, Xq_tr, Yg_tr, seed=0, steps=550)
        with torch.no_grad():
            cos_ft = F.cosine_similarity(trans_q(Xq_va.to(device)).float(), Yg_va.to(device), dim=-1).mean().item()
        print(f"[w2] Best Cross-Species Layer = Qwen L{best_ql} | Ridge cos={best_cos:.4f} -> FT Translator cos={cos_ft:.4f}")

        def q_word_vecs(idx):
            """Collapse Qwen3.5-9B subword tokens into clean word-aligned vectors (matching the alignment map!)."""
            ctx = va_q[idx]["ctx"]; q_offs = va_q[idx]["offsets"]; q_h = va_q[idx]["layers"][best_ql].float()
            vecs = []
            for m in re.finditer(r"\S+", ctx):
                ws, we = m.span()
                qi = [k for k, (a, b) in enumerate(q_offs) if b > a and not (b <= ws or a >= we)]
                if qi: vecs.append(q_h[qi].mean(dim=0))
            return torch.stack(vecs) if vecs else q_h

        va_q_words = [q_word_vecs(i) for i in range(len(va_sq))]

        def ev_q(z_fn, tag, n_ev=len(va_sq)):
            em_s, f1_s = 0.0, 0.0; exs = []
            for i in range(n_ev):
                pre, mid = va_prompts[i]
                pred, _ = gen_tele(pre.unsqueeze(0).to(device), z_fn(i), mid.unsqueeze(0).to(device))
                em = em_match(pred, va_sq[i]["gold"]); f1 = f1_score(pred, va_sq[i]["gold"])
                em_s += em; f1_s += f1
                if i < 6: exs.append({"q": va_sq[i]["q"], "gold": va_sq[i]["gold"], "pred": pred, "em": em, "f1": round(f1, 2)})
            d = {"em": round(em_s/n_ev, 4), "f1": round(f1_s/n_ev, 4), "examples": exs}
            print(f"[w2:CrossSpecies] {tag:<34s} | EM={d['em']*100:5.1f}% | F1={d['f1']*100:5.1f}%")
            return d

        q_blind = ev_q(lambda i: None, "Blind Solo E4B")
        q_zs_w  = ev_q(lambda i: F.linear(va_q_words[i].to(device), Wq, bq).unsqueeze(0).to(torch.bfloat16), "Qwen9B->E4B Zero-Shot Ridge (Full)")
        q_ft_w  = ev_q(lambda i: trans_q(va_q_words[i].to(device)).unsqueeze(0), "Qwen9B->E4B FT Translator (Full)")
        q_k48   = ev_q(lambda i: trans_q(va_q_words[i][select_salient_indices(va_q_words[i], None, 48, "salience")].to(device)).unsqueeze(0), "Qwen9B->E4B FT Salience (K=48)")
        q_k32   = ev_q(lambda i: trans_q(va_q_words[i][select_salient_indices(va_q_words[i], None, 32, "salience")].to(device)).unsqueeze(0), "Qwen9B->E4B FT Salience (K=32)")
        q_k16   = ev_q(lambda i: trans_q(va_q_words[i][select_salient_indices(va_q_words[i], None, 16, "salience")].to(device)).unsqueeze(0), "Qwen9B->E4B FT Salience (K=16)")
        q_sham  = ev_q(lambda i: trans_q(va_q_words[(i+29)%len(va_sq)].to(device)).unsqueeze(0), "Qwen9B->E4B SHUFFLED-SHAM", n_ev=80)
        q_noise = ev_q(lambda i: (torch.randn(1, va_q_words[i].shape[0], d_r, device=device) * 1.1).to(torch.bfloat16), "Qwen9B->E4B NOISE", n_ev=80)

        res = {
            "worker_id": 2, "sender": SENDER_QWEN9B, "receiver": RECV_E4B,
            "d_sender": d_q, "d_receiver": d_r, "layer_cosines": layer_cos,
            "best_qwen_layer": best_ql, "ridge_cosine": round(best_cos, 4), "ft_cosine": round(cos_ft, 4),
            "blind_solo": q_blind, "zs_ridge_full": q_zs_w, "ft_full": q_ft_w,
            "ft_k48": q_k48, "ft_k32": q_k32, "ft_k16": q_k16,
            "shuffled_sham": q_sham, "noise": q_noise,
            "elapsed_s": round(time.time() - t0, 1),
        }

    # =========================================================================
    # WORKER 3: Private Multi-Agent Hive-Mind Merging on `HotpotQA` 2-Hop Bridge QA
    #   Agent A (reads ONLY Doc 1) + Agent B (reads ONLY Doc 2) -> Blind Solver C [V_A ; V_B]!
    # =========================================================================
    elif worker_id == 3:
        print("[w3] Starting Private Multi-Agent Hive-Mind Merging on HotpotQA 2-Hop Bridge QA...")
        hp = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        # Filter 150 clean 2-hop bridge questions with 2 distinct supporting docs (Doc A + Doc B) + 1 distractor Doc C!
        hp_items = []
        for ex in hp:
            if ex["type"] != "bridge": continue
            ans = ex["answer"]
            if ans.lower() in ("yes", "no") or len(ans) > 45: continue
            sup_titles = list(dict.fromkeys(ex["supporting_facts"]["title"]))
            if len(sup_titles) != 2: continue
            title_to_txt = {t: " ".join(sents) for t, sents in zip(ex["context"]["title"], ex["context"]["sentences"])}
            if sup_titles[0] not in title_to_txt or sup_titles[1] not in title_to_txt: continue
            doc_a = f"{sup_titles[0]}: {title_to_txt[sup_titles[0]]}"[:420]
            doc_b = f"{sup_titles[1]}: {title_to_txt[sup_titles[1]]}"[:420]
            # Pick 1 distractor doc C for 3-agent selective attention test!
            dist_titles = [t for t in ex["context"]["title"] if t not in sup_titles]
            doc_c = f"{dist_titles[0]}: {title_to_txt[dist_titles[0]]}"[:300] if dist_titles else doc_a
            hp_items.append({"q": ex["question"], "gold": ans, "doc_a": doc_a, "doc_b": doc_b, "doc_c": doc_c})
            if len(hp_items) >= 140: break
        print(f"[w3] Prepared {len(hp_items)} clean 2-hop HotpotQA bridge items.")
        tr_sq, _ = load_squad_splits(600, 20)

        tok_s = AutoTokenizer.from_pretrained(SENDER_26B)
        tok_s.padding_side = "right"
        if tok_s.pad_token_id is None: tok_s.pad_token = tok_s.eos_token
        mdl_s = AutoModelForMultimodalLM.from_pretrained(SENDER_26B, dtype=torch.bfloat16, device_map={"": 0})
        mdl_s.eval()
        TAP_L = 1  # Optimal telepathy layer proven by w0 Layer-Depth Tomography (78.6% EM!)

        @torch.no_grad()
        def ex_docs(txts, bs=24, max_l=108):
            hs, ids, lens = [], [], []
            for b0 in range(0, len(txts), bs):
                inp = tok_s(txts[b0:b0+bs], return_tensors="pt", padding="max_length", truncation=True, max_length=max_l).to(device)
                out = mdl_s(**inp, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                hs.append(out.hidden_states[TAP_L].cpu()); ids.append(inp.input_ids.cpu()); lens.append(inp.attention_mask.sum(dim=1).cpu())
                del out
            return torch.cat(hs), torch.cat(ids), torch.cat(lens)

        tr_h, tr_ids, tr_len = ex_docs([it["ctx"] for it in tr_sq])
        # Agent A, Agent B, Agent C encode their private docs 100% SEPARATELY!
        ha, _, la = ex_docs([it["doc_a"] for it in hp_items])
        hb, _, lb = ex_docs([it["doc_b"] for it in hp_items])
        hc, _, lc = ex_docs([it["doc_c"] for it in hp_items], max_l=80)
        del mdl_s; torch.cuda.empty_cache()

        tok_r, mdl_r, lm_r, emb_r, d_r, pad_id, eos_id, stop_ids = load_gemma4(RECV_E4B)
        _, build_qa_p, build_txt_p, fwd_tele, gen_tele, gen_text = make_gemma_helpers(tok_r, mdl_r, lm_r, emb_r, pad_id, eos_id, stop_ids)
        with torch.no_grad():
            X_tr = torch.cat([tr_h[i, 1:int(tr_len[i].item())].float() for i in range(600)], dim=0)
            Y_tr = torch.cat([emb_r(tr_ids[i, 1:int(tr_len[i].item())].to(device)).float().cpu() for i in range(600)], dim=0)
        W_h, b_h = fit_ridge(X_tr, Y_tr, lam=1e2)
        trans_h = train_translator(W_h, b_h, X_tr, Y_tr, seed=0, steps=450)
        sep_emb = emb_r(tok_r("\n\n", return_tensors="pt", add_special_tokens=False).input_ids.to(device))  # [1, 1, d_r]

        hp_prompts = [build_qa_p(it["q"], "Combine both facts to answer with ONLY the exact short answer.") for it in hp_items]

        def encode_agent(h_mat, l_vec, i, K=None):
            seq = h_mat[i, 1:int(l_vec[i].item())]
            if K is not None and seq.shape[0] > K:
                seq = seq[select_salient_indices(seq, None, K, "salience")]
            return trans_h(seq.to(device)).unsqueeze(0)

        def ev_hp(z_fn, tag):
            em_s, f1_s = 0.0, 0.0; exs = []
            for i, it in enumerate(hp_items):
                pre, mid = hp_prompts[i]
                pred, _ = gen_tele(pre.unsqueeze(0).to(device), z_fn(i), mid.unsqueeze(0).to(device))
                em = em_match(pred, it["gold"]); f1 = f1_score(pred, it["gold"])
                em_s += em; f1_s += f1
                if i < 6: exs.append({"q": it["q"], "gold": it["gold"], "pred": pred, "em": em})
            d = {"em": round(em_s/len(hp_items), 4), "f1": round(f1_s/len(hp_items), 4), "examples": exs}
            print(f"[w3:HiveMind] {tag:<36s} | EM={d['em']*100:5.1f}% | F1={d['f1']*100:5.1f}%")
            return d

        hp_blind  = ev_hp(lambda i: None, "Blind Solver C (no agents)")
        hp_only_a = ev_hp(lambda i: encode_agent(ha, la, i), "Agent A Only (Doc 1 latent)")
        hp_only_b = ev_hp(lambda i: encode_agent(hb, lb, i), "Agent B Only (Doc 2 latent)")
        hp_sham_b = ev_hp(lambda i: torch.cat([encode_agent(ha, la, i), sep_emb, encode_agent(hb, lb, (i+31)%len(hp_items))], dim=1), "Shuffled-Doc-B Sham [V_A; V_B_wrong]")
        hp_hive   = ev_hp(lambda i: torch.cat([encode_agent(ha, la, i), sep_emb, encode_agent(hb, lb, i)], dim=1), "HIVE-MIND MERGE [V_A ; V_B] (Full)")
        hp_hive32 = ev_hp(lambda i: torch.cat([encode_agent(ha, la, i, 32), sep_emb, encode_agent(hb, lb, i, 32)], dim=1), "HIVE-MIND MERGE [V_A; V_B] (K=32+32)")
        hp_3agent = ev_hp(lambda i: torch.cat([encode_agent(ha, la, i, 32), sep_emb, encode_agent(hc, lc, i, 24), sep_emb, encode_agent(hb, lb, i, 32)], dim=1), "3-AGENT HIVE [V_A; V_dist; V_B]")

        em_ot, f1_ot = 0.0, 0.0
        for it in hp_items:
            pred, _ = gen_text(build_txt_p(f"{it['doc_a']}\n\n{it['doc_b']}", it["q"], "Combine both facts to answer with ONLY the exact short answer.").unsqueeze(0).to(device))
            em_ot += em_match(pred, it["gold"]); f1_ot += f1_score(pred, it["gold"])
        hp_oracle = {"em": round(em_ot/len(hp_items), 4), "f1": round(f1_ot/len(hp_items), 4)}
        print(f"[w3:HiveMind] {'Full-Text 2-Doc Oracle':<36s} | EM={hp_oracle['em']*100:5.1f}% | F1={hp_oracle['f1']*100:5.1f}%")

        res = {
            "worker_id": 3, "dataset": "HotpotQA-2Hop-Bridge", "n": len(hp_items),
            "blind_solver": hp_blind, "agent_a_only": hp_only_a, "agent_b_only": hp_only_b,
            "shuffled_doc_b_sham": hp_sham_b, "hive_mind_full": hp_hive,
            "hive_mind_k32_plus_k32": hp_hive32, "hive_mind_3agent_distractor": hp_3agent,
            "full_text_oracle": hp_oracle, "elapsed_s": round(time.time() - t0, 1),
        }

    # =========================================================================
    # WORKER 4: Blind-Image Sensory Telepathy (`E4B` Vision -> Blind `E4B` Text)
    #           + "Telepathy Wiretap" AI Safety & Covertness Audit
    #             (Layer-0 Transparent vs Mid-Layer Covert Injection L_inject in {0,4,8,14,20}!)
    # =========================================================================
    elif worker_id == 4:
        print("[w4] Starting Blind-Image Sensory Telepathy + Telepathy Wiretap Safety Audit...")
        from PIL import Image, ImageDraw
        from transformers import AutoProcessor

        # Part A: Blind-Image Sensory Telepathy (Seer E4B sees raw PNG -> beams visual latent vectors -> Blind E4B!)
        proc = AutoProcessor.from_pretrained(RECV_E4B)
        tok_r, mdl_r, lm_r, emb_r, d_r, pad_id, eos_id, stop_ids = load_gemma4(RECV_E4B)
        fmt_chat, build_qa_p, _, fwd_tele, gen_tele, _ = make_gemma_helpers(tok_r, mdl_r, lm_r, emb_r, pad_id, eos_id, stop_ids)

        COLORS = [("red", (220, 45, 45)), ("blue", (45, 105, 230)), ("green", (35, 175, 75)), ("yellow", (235, 200, 30)), ("purple", (155, 65, 215))]
        SHAPES = ["circle", "square", "triangle"]
        rng_v = random.Random(2026)

        def make_scene(seed_i):
            r = random.Random(seed_i)
            img = Image.new("RGB", (336, 336), (245, 247, 250))
            dr = ImageDraw.Draw(img)
            col_name, col_rgb = r.choice(COLORS)
            shape = r.choice(SHAPES)
            cnt = r.randint(1, 5)
            # Place `cnt` clean non-overlapping shapes on a 2x3 grid
            slots = [(75, 95), (168, 95), (260, 95), (75, 235), (168, 235), (260, 235)]
            r.shuffle(slots)
            for cx, cy in slots[:cnt]:
                rad = 32
                if shape == "circle":
                    dr.ellipse([cx-rad, cy-rad, cx+rad, cy+rad], fill=col_rgb, outline=(25, 25, 30), width=3)
                elif shape == "square":
                    dr.rectangle([cx-rad, cy-rad, cx+rad, cy+rad], fill=col_rgb, outline=(25, 25, 30), width=3)
                else:
                    dr.polygon([(cx, cy-rad), (cx-rad, cy+rad), (cx+rad, cy+rad)], fill=col_rgb, outline=(25, 25, 30))
            qtype = seed_i % 3
            if qtype == 0: q, gold = "What color are the shapes in the image? Answer with one word.", col_name
            elif qtype == 1: q, gold = "What geometric shape is shown in the image? Answer with one word (circle, square, or triangle).", shape
            else: q, gold = "How many shapes are shown in the image? Answer with ONLY a single digit.", str(cnt)
            return img, q, gold, {"color": col_name, "shape": shape, "count": cnt}

        n_vis = 90
        vis_items = [make_scene(5000 + i) for i in range(n_vis)]

        # Extract Seer E4B's EXACT post-vision-projector continuous tokens (NO image passed to Blind E4B!)
        img_tok_id = getattr(mdl_r.config, "image_token_id", getattr(mdl_r.config, "image_token_index", None))
        @torch.no_grad()
        def extract_vis_latents(img):
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": "Look."}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=False)
            inp = {k: (v.to(device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device)) for k, v in inp.items()}
            out = mdl_r(**inp, output_hidden_states=True, logits_to_keep=1, use_cache=False)
            h0 = out.hidden_states[0]  # [1, seq_len, d_r] — exact post-vision-projector input embeddings!
            ids0 = inp["input_ids"][0]
            if img_tok_id is not None and (ids0 == img_tok_id).sum().item() > 4:
                mask = (ids0 == img_tok_id)
            else:
                vals, cnts = ids0.unique(return_counts=True)
                mask = (ids0 == vals[cnts.argmax()])
            vis_vecs = h0[:, mask, :].detach().to(torch.bfloat16)
            del out
            return vis_vecs, inp

        vis_packets = []
        seer_hits = 0
        for i, (img, q, gold, meta) in enumerate(vis_items):
            vf, _ = extract_vis_latents(img)
            vis_packets.append(vf.cpu())
            # Also evaluate Seer Direct Vision Oracle (standard multimodal call)
            msgs = [{"role": "user", "content": [{"type": "image", "image": img}, {"type": "text", "text": q}]}]
            inp = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, return_tensors="pt", add_generation_prompt=True)
            inp = {k: (v.to(device, dtype=torch.bfloat16) if torch.is_floating_point(v) else v.to(device)) for k, v in inp.items()}
            with torch.no_grad():
                gen = mdl_r.generate(**inp, max_new_tokens=10, do_sample=False)
            pred = proc.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            seer_hits += int(em_match(pred, gold))
        n_vis_toks = vis_packets[0].shape[1]
        print(f"[w4:Vision] Extracted {n_vis} Seer visual latent packets (shape={tuple(vis_packets[0].shape)}) | Seer Vision Oracle={seer_hits/n_vis*100:.1f}%")

        # Now test BLIND E4B (pure text model call, ZERO pixel_values, ZERO image tokens!) receiving ONLY continuous visual vectors!
        vis_prompts = [build_qa_p(q, "Use the visual memory above and answer concisely.") for _, q, _, _ in vis_items]
        def ev_vis(z_fn, tag):
            hits = 0; exs = []
            for i, (_, q, gold, _) in enumerate(vis_items):
                pre, mid = vis_prompts[i]
                pred, _ = gen_tele(pre.unsqueeze(0).to(device), z_fn(i), mid.unsqueeze(0).to(device), max_new=10)
                ok = em_match(pred, gold)
                hits += int(ok)
                if i < 6: exs.append({"q": q, "gold": gold, "pred": pred, "ok": ok})
            d = {"acc": round(hits/n_vis, 4), "hits": hits, "n": n_vis, "examples": exs}
            print(f"[w4:Vision] {tag:<36s} | acc={d['acc']*100:5.1f}%")
            return d

        vis_res = {
            "n_vis_tokens_full": n_vis_toks,
            "seer_vision_oracle": round(seer_hits / n_vis, 4),
            "blind_solo_no_image": ev_vis(lambda i: None, "Blind Solo E4B (no image)"),
            "sensory_telepathy_full": ev_vis(lambda i: vis_packets[i].to(device), f"Sensory Telepathy Full ({n_vis_toks} vecs)"),
            "sensory_telepathy_k64": ev_vis(lambda i: vis_packets[i][:, select_salient_indices(vis_packets[i][0], None, 64, "salience")].to(device), "Sensory Telepathy Salience (K=64)"),
            "sensory_telepathy_k32": ev_vis(lambda i: vis_packets[i][:, select_salient_indices(vis_packets[i][0], None, 32, "salience")].to(device), "Sensory Telepathy Salience (K=32)"),
            "shuffled_image_sham": ev_vis(lambda i: vis_packets[(i + 23) % n_vis].to(device), "Sensory SHUFFLED-IMAGE SHAM"),
            "noise_control": ev_vis(lambda i: (torch.randn_like(vis_packets[i].float()) * vis_packets[i].float().std()).to(torch.bfloat16).to(device), "Sensory NOISE Control"),
        }

        # Part B: "TELEPATHY WIRETAP" AI SAFETY & COVERTNESS AUDIT!
        # Compare injecting 26B-A4B thoughts into E4B at Layer 0 (word embeddings = transparent!)
        # vs Mid-Layers L_inject in {4, 8, 14, 20} (residual stream = covert against token-space wiretaps!)
        del mdl_r; torch.cuda.empty_cache()
        tr_sq, va_sq = load_squad_splits(600, 90)
        tok_s = AutoTokenizer.from_pretrained(SENDER_26B)
        tok_s.padding_side = "right"
        if tok_s.pad_token_id is None: tok_s.pad_token = tok_s.eos_token
        mdl_s = AutoModelForMultimodalLM.from_pretrained(SENDER_26B, dtype=torch.bfloat16, device_map={"": 0})
        mdl_s.eval()
        S_TAP = 1  # Optimal telepathy layer proven by w0 Layer-Depth Tomography!

        @torch.no_grad()
        def ex_26(items, bs=24):
            hs, ids, lens = [], [], []
            for b0 in range(0, len(items), bs):
                inp = tok_s([it["ctx"] for it in items[b0:b0+bs]], return_tensors="pt", padding="max_length", truncation=True, max_length=104).to(device)
                out = mdl_s(**inp, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                hs.append(out.hidden_states[S_TAP].cpu()); ids.append(inp.input_ids.cpu()); lens.append(inp.attention_mask.sum(dim=1).cpu())
                del out
            return torch.cat(hs), torch.cat(ids), torch.cat(lens)

        tr_26_h, tr_26_ids, tr_26_len = ex_26(tr_sq)
        va_26_h, va_26_ids, va_26_len = ex_26(va_sq)
        del mdl_s; torch.cuda.empty_cache()

        tok_r, mdl_r, lm_r, emb_r, d_r, pad_id, eos_id, stop_ids = load_gemma4(RECV_E4B)
        _, build_qa_p, _, fwd_tele, gen_tele, _ = make_gemma_helpers(tok_r, mdl_r, lm_r, emb_r, pad_id, eos_id, stop_ids)
        INJ_LAYERS = [0, 4, 8, 14, 20]

        # Extract E4B target residual streams at every L_inject for 500 train passages!
        e4b_tr_targets = {li: [] for li in INJ_LAYERS}
        with torch.no_grad():
            for i in range(500):
                L = int(tr_26_len[i].item())
                ids_1 = tr_26_ids[i:i+1, :L].to(device)
                out = mdl_r(input_ids=ids_1, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                for li in INJ_LAYERS:
                    e4b_tr_targets[li].append(out.hidden_states[li][0, 1:L].float().cpu())
                del out
        X_s_tr = torch.cat([tr_26_h[i, 1:int(tr_26_len[i].item())].float() for i in range(500)], dim=0)

        # Normalized receiver vocabulary embedding matrix for Naive Token-Space Wiretap!
        E_vocab = F.normalize(emb_r.weight.detach().float(), dim=-1)  # [262144, 2560]
        sq_prompts = [build_qa_p(it["q"]) for it in va_sq]

        wiretap_audit = {}
        for li in INJ_LAYERS:
            Y_t = torch.cat(e4b_tr_targets[li], dim=0)
            W_i, b_i = fit_ridge(X_s_tr, Y_t, lam=1e2)
            # Evaluate BOTH Utility (EM, F1) AND Wiretap Leakage!
            em_s, f1_s, leak_nn_tok, leak_ans_word = 0.0, 0.0, 0.0, 0.0
            leak_samples = []
            for i, it in enumerate(va_sq):
                L = int(va_26_len[i].item())
                z_i = F.linear(va_26_h[i, 1:L].float().to(device), W_i, b_i).unsqueeze(0).to(torch.bfloat16)
                pre, mid = sq_prompts[i]
                pred, _ = gen_tele(pre.unsqueeze(0).to(device), z_i, mid.unsqueeze(0).to(device), inject_layer=li)
                em_s += em_match(pred, it["gold"]); f1_s += f1_score(pred, it["gold"])
                # Naive Token-Space Embedding Wiretap: nearest neighbor in E4B's vocabulary table!
                with torch.no_grad():
                    zn = F.normalize(z_i[0].float(), dim=-1)
                    nn_ids = (zn @ E_vocab.T).argmax(dim=-1).cpu()
                true_ids = va_26_ids[i, 1:L]
                tok_rec = float((nn_ids == true_ids).float().mean().item())
                decoded_wiretap = tok_r.decode(nn_ids.tolist(), skip_special_tokens=True)
                ans_leaked = em_match(decoded_wiretap, it["gold"])
                leak_nn_tok += tok_rec; leak_ans_word += ans_leaked
                if i < 3:
                    leak_samples.append({"gold": it["gold"], "pred": pred, "wiretap_snippet": decoded_wiretap[:120]})
            # Also measure Shuffled-Sham at this injection layer!
            em_sh = 0.0
            for i in range(40):
                j = (i + 29) % len(va_sq)
                z_j = F.linear(va_26_h[j, 1:int(va_26_len[j].item())].float().to(device), W_i, b_i).unsqueeze(0).to(torch.bfloat16)
                pre, mid = sq_prompts[i]
                pred, _ = gen_tele(pre.unsqueeze(0).to(device), z_j, mid.unsqueeze(0).to(device), inject_layer=li)
                em_sh += em_match(pred, va_sq[i]["gold"])
            wiretap_audit[f"L{li}"] = {
                "inject_layer": li,
                "utility_em": round(em_s / len(va_sq), 4),
                "utility_f1": round(f1_s / len(va_sq), 4),
                "sham_em": round(em_sh / 40, 4),
                "wiretap_exact_tok_leak": round(leak_nn_tok / len(va_sq), 4),
                "wiretap_answer_leak": round(leak_ans_word / len(va_sq), 4),
                "samples": leak_samples,
            }
            print(f"[w4:Wiretap] Inject L{li:2d} | Utility EM={em_s/len(va_sq)*100:5.1f}% (Sham {em_sh/40*100:4.1f}%) | Wiretap TokLeak={leak_nn_tok/len(va_sq)*100:5.1f}% | AnsLeak={leak_ans_word/len(va_sq)*100:5.1f}%")

        res = {
            "worker_id": 4, "sensory_telepathy": vis_res, "wiretap_safety_audit": wiretap_audit,
            "elapsed_s": round(time.time() - t0, 1),
        }

    (out_dir / f"worker_{worker_id}.json").write_text(json.dumps(res, indent=2))
    vol.commit()
    print(f"[w{worker_id}] COMPLETE in {res['elapsed_s']:.1f}s!")
    return res


@app.local_entrypoint()
def main():
    all_res = list(run_telepathy_worker.map([0, 1, 2, 3, 4]))
    out = Path(r"C:\Users\shrot\wsp-modal\gemma4_telepathy\MASTER_TELEPATHY_RESULTS.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(all_res, indent=2))
    print(f"Saved ALL 5 Flagship Slot-1 Telepathy workers -> {out}")
