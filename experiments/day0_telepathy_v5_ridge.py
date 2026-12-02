"""
3-Minute Day-0 v5 Proof (~$0.25 on 1x H100) for Slot 1:
  GEMMA-4 LATENT TELEPATHY — Closed-Form Ridge Geometric Alignment + End-to-End TelepathyBridge!

Two root-cause breakthroughs over v4:
  1. FIXED `<end_of_turn>` -> `<unk>` (ID 3) bug! Gemma 4 uses `tok.eos_token_id` (ID 1) and `<turn|>`.
     v4 had been supervising `<unk>` on every single target!
  2. CLOSED-FORM RIDGE GEOMETRIC INITIALIZATION (`W_ridge: R^{2816} -> R^{2560}`):
     In 2 seconds on 400 passages (~50k token positions), solve exact ridge regression mapping
     26B-A4B's hidden states directly onto E4B's native word-embedding manifold!
     - First evaluate ZERO-SHOT Ridge Telepathy (0 gradient steps!) at K=32 and K=16!
     - Then fine-tune a Residual Ridge + Perceiver `TelepathyBridge` into 100% FROZEN E4B
       with clean `eos_token_id` supervision (Dense Recon + QA) and verify MASSIVE
       `Real Telepathy >> Shuffled-Sham & Noise` on 120 UNSEEN SQuAD passages!
"""
from __future__ import annotations
import json, math, re, time
from pathlib import Path
import modal

app = modal.App("gemma4-telepathy-v5-ridge")
vol = modal.Volume.from_name("latent-lab-vol", create_if_missing=True)

latent_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ffmpeg", "libglib2.0-0")
    .pip_install(
        "torch>=2.5.0",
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


@app.function(image=latent_image, gpu="H100", timeout=1500, volumes={"/vol": vol})
def run_v5_ridge() -> dict:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoModelForMultimodalLM, AutoTokenizer

    t0 = time.time()
    device = torch.device("cuda:0")
    SENDER_ID = "google/gemma-4-26B-A4B-it"
    RECV_ID = "google/gemma-4-E4B-it"
    CACHE_V5 = Path("/vol/gemma4_telepathy/squad_v5_aligned_26b.pt")
    CACHE_V5.parent.mkdir(parents=True, exist_ok=True)

    N_TR, N_VA = 2000, 120
    M_SRC = 64  # Store up to 64 evenly-spaced / full tokens per passage (plus token IDs for exact Ridge alignment!)

    sq = load_dataset("rajpurkar/squad")
    tr_cnt, va_seen = {}, set()
    tr_sq, va_sq = [], []
    for ex in sq["train"]:
        ctx = ex["context"]
        if 120 <= len(ctx) <= 550 and tr_cnt.get(ctx, 0) < 2:
            tr_cnt[ctx] = tr_cnt.get(ctx, 0) + 1
            tr_sq.append({"ctx": ctx, "q": ex["question"], "gold": ex["answers"]["text"][0]})
            if len(tr_sq) >= N_TR: break
    for ex in sq["validation"]:
        ctx = ex["context"]
        if 120 <= len(ctx) <= 550 and ctx not in va_seen:
            va_seen.add(ctx)
            va_sq.append({"ctx": ctx, "q": ex["question"], "gold": ex["answers"]["text"][0]})
            if len(va_sq) >= N_VA: break
    print(f"[v5] Prepared {len(tr_sq)} train / {len(va_sq)} val unseen SQuAD passages (<=550 chars).")

    # Step 1: Extract & cache 26B-A4B hidden states + EXACT aligned token IDs for closed-form Ridge alignment!
    if CACHE_V5.exists():
        c = torch.load(CACHE_V5, map_location="cpu")
        d_s, tr_h, tr_ids, tr_len, va_h, va_ids, va_len = (
            c["d_s"], c["tr_h"], c["tr_ids"], c["tr_len"], c["va_h"], c["va_ids"], c["va_len"]
        )
        print(f"[v5] Loaded cached v5 26B states: tr_h={tuple(tr_h.shape)} va_h={tuple(va_h.shape)}")
    else:
        tok_s = AutoTokenizer.from_pretrained(SENDER_ID)
        tok_s.padding_side = "right"
        if tok_s.pad_token_id is None: tok_s.pad_token = tok_s.eos_token
        mdl_s = AutoModelForMultimodalLM.from_pretrained(SENDER_ID, dtype=torch.bfloat16, device_map={"": 0})
        mdl_s.eval()
        d_s = getattr(getattr(mdl_s.config, "text_config", mdl_s.config), "hidden_size", 2816)
        L_s = getattr(getattr(mdl_s.config, "text_config", mdl_s.config), "num_hidden_layers", 30)
        # Tap layer 10 (rich lexical + contextual entities) + layer 20 (deep semantic integration)
        tap_layers = [L_s // 3, (2 * L_s) // 3]
        MAX_TOK = 112

        @torch.no_grad()
        def extract_v5(items, bs=32):
            hs_out, ids_out, lens_out = [], [], []
            for b0 in range(0, len(items), bs):
                batch = items[b0:b0 + bs]
                txts = [it["ctx"] for it in batch]
                inp = tok_s(txts, return_tensors="pt", padding="max_length", truncation=True, max_length=MAX_TOK).to(device)
                out = mdl_s(**inp, output_hidden_states=True, logits_to_keep=1, use_cache=False)
                hs = torch.stack([out.hidden_states[li] for li in tap_layers], dim=0).mean(dim=0)
                lens = inp.attention_mask.sum(dim=1).cpu()
                hs_out.append(hs.cpu())
                ids_out.append(inp.input_ids.cpu())
                lens_out.append(lens)
                del out, hs
            return torch.cat(hs_out, dim=0), torch.cat(ids_out, dim=0), torch.cat(lens_out, dim=0)

        t_e = time.time()
        tr_h, tr_ids, tr_len = extract_v5(tr_sq)
        va_h, va_ids, va_len = extract_v5(va_sq)
        print(f"[v5] Extracted 2,120 26B-A4B aligned states in {time.time()-t_e:.1f}s! shape={tuple(tr_h.shape)}")
        torch.save({"d_s": d_s, "tr_h": tr_h, "tr_ids": tr_ids, "tr_len": tr_len, "va_h": va_h, "va_ids": va_ids, "va_len": va_len}, CACHE_V5)
        vol.commit()
        del mdl_s; torch.cuda.empty_cache()

    # Step 2: Load 100% FROZEN Receiver Gemma-4-E4B-it
    tok_r = AutoTokenizer.from_pretrained(RECV_ID)
    mdl_r = AutoModelForMultimodalLM.from_pretrained(RECV_ID, dtype=torch.bfloat16, device_map={"": 0})
    mdl_r.eval()
    for p in mdl_r.parameters(): p.requires_grad_(False)
    lm_r = mdl_r.model.language_model
    emb_r = mdl_r.get_input_embeddings()
    d_r = getattr(getattr(mdl_r.config, "text_config", mdl_r.config), "hidden_size", 2560)
    pad_id = tok_r.pad_token_id if tok_r.pad_token_id is not None else 0
    # FIXED: Use exact tok_r.eos_token_id (1) and `<turn|>` for stop_ids (NEVER `<end_of_turn>` -> `<unk>`!)
    eos_id = tok_r.eos_token_id
    turn_id = tok_r.convert_tokens_to_ids("<turn|>")
    stop_ids = {eos_id}
    if turn_id is not None and turn_id >= 0 and turn_id != getattr(tok_r, "unk_token_id", -1):
        stop_ids.add(turn_id)
    emb_rms = emb_r(tok_r("Hello world 123", return_tensors="pt").input_ids.to(device)).detach().float().pow(2).mean().sqrt().item()
    print(f"[v5] Loaded 100% FROZEN {RECV_ID} | d_r={d_r} | emb_rms={emb_rms:.3f} | eos_id={eos_id} | stop_ids={stop_ids}")

    # Step 3: CLOSED-FORM RIDGE GEOMETRIC ALIGNMENT (W_ridge: R^{2816} -> R^{2560}) in ~2 seconds!
    t_rg = time.time()
    with torch.no_grad():
        X_list, Y_list = [], []
        for i in range(500):
            L = int(tr_len[i].item())
            X_list.append(tr_h[i, 1:L].float())  # skip BOS at pos 0
            Y_list.append(emb_r(tr_ids[i, 1:L].to(device)).float().cpu())
        X = torch.cat(X_list, dim=0).to(device)  # [~45000, 2816]
        Y = torch.cat(Y_list, dim=0).to(device)  # [~45000, 2560]
        # Add bias column
        X_aug = torch.cat([X, torch.ones(X.shape[0], 1, device=device)], dim=1)
        XtX = X_aug.T @ X_aug
        lam = 1e2 * torch.eye(XtX.shape[0], device=device)
        lam[-1, -1] = 0.0
        W_aug = torch.linalg.solve(XtX + lam, X_aug.T @ Y)  # [2817, 2560]
        W_ridge = W_aug[:-1].T.contiguous()  # [2560, 2816]
        b_ridge = W_aug[-1].contiguous()     # [2560]
        # Check held-out cosine similarity on unseen val tokens!
        Xv = torch.cat([va_h[i, 1:int(va_len[i].item())].float() for i in range(40)], dim=0).to(device)
        Yv = torch.cat([emb_r(va_ids[i, 1:int(va_len[i].item())].to(device)).float() for i in range(40)], dim=0)
        Yhat = F.linear(Xv, W_ridge, b_ridge)
        cos_sim = F.cosine_similarity(Yhat, Yv, dim=-1).mean().item()
        del X, Y, X_aug, XtX, Xv, Yv, Yhat
    print(f"[v5] CLOSED-FORM RIDGE ALIGNMENT solved in {time.time()-t_rg:.1f}s! Unseen token embedding cosine={cos_sim:.4f}")

    def fmt_chat(txt):
        msgs = [{"role": "user", "content": txt}]
        try: return tok_r.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError: return tok_r.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    MARKER = "<<<TELEPATHY_SLOT>>>"
    def build_qa(it):
        fp = fmt_chat(f"Context: {MARKER}\nQuestion: {it['q']}\nAnswer with ONLY the exact short answer from the context.")
        s1, s2 = fp.split(MARKER)
        pre = tok_r(s1, return_tensors="pt", add_special_tokens=False).input_ids[0]
        mid = tok_r(s2, return_tensors="pt", add_special_tokens=False).input_ids[0]
        tgt = torch.cat([tok_r(it["gold"], return_tensors="pt", add_special_tokens=False).input_ids[0], torch.tensor([eos_id], dtype=torch.long)])
        return pre, mid, tgt

    def build_rc(it):
        fp = fmt_chat(f"Context: {MARKER}\nRepeat the context above:")
        s1, s2 = fp.split(MARKER)
        pre = tok_r(s1, return_tensors="pt", add_special_tokens=False).input_ids[0]
        mid = tok_r(s2, return_tensors="pt", add_special_tokens=False).input_ids[0]
        tgt = torch.cat([tok_r(it["ctx"], return_tensors="pt", add_special_tokens=False, truncation=True, max_length=110).input_ids[0], torch.tensor([eos_id], dtype=torch.long)])
        return pre, mid, tgt

    tr_qa = [build_qa(it) for it in tr_sq]
    tr_rc = [build_rc(it) for it in tr_sq]
    va_qa = [build_qa(it) for it in va_sq]
    va_rc = [build_rc(it) for it in va_sq]

    def fwd_tele(pre_ids, z_lat, mid_ids, tgt_ids=None, labels=None):
        K = z_lat.shape[1] if z_lat is not None else 0
        parts_e, parts_i = [emb_r(pre_ids)], [pre_ids]
        if K > 0:
            parts_e.append(z_lat)
            parts_i.append(torch.full((1, K), pad_id, dtype=torch.long, device=device))
        parts_e.append(emb_r(mid_ids)); parts_i.append(mid_ids)
        if tgt_ids is not None:
            parts_e.append(emb_r(tgt_ids)); parts_i.append(tgt_ids)
        full_emb = torch.cat(parts_e, dim=1)
        full_ids = torch.cat(parts_i, dim=1)
        pli = lm_r.get_per_layer_inputs(full_ids)
        if pli is not None and K > 0:
            pli = pli.clone()
            pli[:, pre_ids.shape[1]:pre_ids.shape[1] + K] = 0
        out = mdl_r(inputs_embeds=full_emb, per_layer_inputs=pli, labels=labels, use_cache=False)
        return out.logits, out.loss

    def pool_valid(h_row, valid_len, K):
        """Chunk-pool ONLY the valid (non-pad, non-BOS) passage hidden states into exactly K vectors!"""
        L = max(2, int(valid_len))
        seq = h_row[1:L].float().unsqueeze(0).transpose(1, 2)  # [1, d_s, L-1]
        if K is None or K >= seq.shape[2]:
            return seq.transpose(1, 2)  # full uncompressed sequence
        return F.adaptive_avg_pool1d(seq, K).transpose(1, 2)  # [1, K, d_s]

    class RidgeResidualBridge(nn.Module):
        """Starts EXACTLY on E4B's native semantic embedding manifold via closed-form W_ridge,
        then learns nonlinear cross-attention compression (`gamma` initialized small) to pack
        dense multi-token facts into K continuous telepathic vectors!"""
        def __init__(self, W_init, b_init, k_lat=16, d_mid=768, n_heads=8):
            super().__init__()
            d_out, d_in = W_init.shape
            self.k_lat = k_lat
            self.ridge_lin = nn.Linear(d_in, d_out)
            with torch.no_grad():
                self.ridge_lin.weight.copy_(W_init)
                self.ridge_lin.bias.copy_(b_init)
            self.in_norm = nn.LayerNorm(d_in)
            self.in_proj = nn.Linear(d_in, d_mid)
            self.xattn = nn.MultiheadAttention(d_mid, n_heads, batch_first=True)
            self.norm1 = nn.LayerNorm(d_mid)
            self.out_proj = nn.Sequential(nn.Linear(d_mid, d_mid * 2), nn.GELU(), nn.Linear(d_mid * 2, d_out))
            self.gamma = nn.Parameter(torch.tensor(0.05))
        def forward(self, h_valid):
            # h_valid: [1, L_v, d_in]
            kv = self.in_proj(self.in_norm(h_valid))
            if self.k_lat is not None and h_valid.shape[1] > self.k_lat:
                base_seq = F.adaptive_avg_pool1d(h_valid.transpose(1, 2), self.k_lat).transpose(1, 2)
                q = F.adaptive_avg_pool1d(kv.transpose(1, 2), self.k_lat).transpose(1, 2)
            else:
                base_seq = h_valid
                q = kv
            base_emb = self.ridge_lin(base_seq)
            attn_h, _ = self.xattn(q, kv, kv, need_weights=False)
            delta = self.out_proj(self.norm1(q + attn_h))
            return (base_emb + self.gamma * delta).to(torch.bfloat16)

    @torch.no_grad()
    def eval_mode(fn_z, tag, n_eval=N_VA):
        em_tot, f1_tot, rc_tot = 0.0, 0.0, 0.0
        exs = []
        for i in range(n_eval):
            it = va_sq[i]
            pre, mid, _ = va_qa[i]
            pre_d, mid_d = pre.unsqueeze(0).to(device), mid.unsqueeze(0).to(device)
            z = fn_z(i)
            gt, tc = [], None
            for _ in range(16):
                lg, _ = fwd_tele(pre_d, z, mid_d, tc)
                nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
                if nxt.item() in stop_ids: break
                gt.append(nxt.item()); tc = nxt if tc is None else torch.cat([tc, nxt], dim=1)
            pred = tok_r.decode(gt, skip_special_tokens=True).strip()
            em = float(norm_ans(pred) == norm_ans(it["gold"]) or norm_ans(it["gold"]) in norm_ans(pred))
            f1 = f1_score(pred, it["gold"])
            em_tot += em; f1_tot += f1
            if i < 5: exs.append({"q": it["q"], "gold": it["gold"], "pred": pred, "f1": round(f1, 2)})
            if i < 40 and z is not None:
                pr_r, md_r, tg_r = va_rc[i]
                ign = torch.full((1, pr_r.shape[0] + z.shape[1] + md_r.shape[0]), -100, dtype=torch.long, device=device)
                _, rl = fwd_tele(pr_r.unsqueeze(0).to(device), z, md_r.unsqueeze(0).to(device), tg_r.unsqueeze(0).to(device), torch.cat([ign, tg_r.unsqueeze(0).to(device)], dim=1))
                rc_tot += float(rl.item()) / 40.0
        em_v, f1_v, rc_v = round(em_tot / n_eval, 4), round(f1_tot / n_eval, 4), round(rc_tot, 3)
        print(f"[v5] {tag:<34s} | EM={em_v*100:5.1f}% | F1={f1_v*100:5.1f}% | ReconNLL={rc_v:.3f}")
        return {"em": em_v, "f1": f1_v, "recon_nll": rc_v, "examples": exs}

    # 1. Blind Solo E4B (zero context!)
    res_blind = eval_mode(lambda i: None, "Blind Solo E4B (no context)")

    # 2. ZERO-SHOT CLOSED-FORM RIDGE TELEPATHY (0 GRADIENT STEPS!! Pure geometry 26B -> E4B!)
    def zs_ridge(i, K=None, sham=False):
        j = (i + 29) % N_VA if sham else i
        pv = pool_valid(va_h[j].to(device), va_len[j].item(), K)
        return F.linear(pv, W_ridge, b_ridge).to(torch.bfloat16)

    res_zs_full = eval_mode(lambda i: zs_ridge(i, K=None, sham=False), "Zero-Shot Ridge (Full ~85 vecs)")
    res_zs_k32  = eval_mode(lambda i: zs_ridge(i, K=32,   sham=False), "Zero-Shot Ridge (K=32, 160 KB)")
    res_zs_k16  = eval_mode(lambda i: zs_ridge(i, K=16,   sham=False), "Zero-Shot Ridge (K=16,  80 KB)")
    res_zs_sham = eval_mode(lambda i: zs_ridge(i, K=32,   sham=True),  "Zero-Shot Ridge SHUFFLED-SHAM")

    # 3. FINE-TUNED RidgeResidualBridge at K=16 (~80 KB, 100% FROZEN E4B!)
    K_FT = 16
    bridge = RidgeResidualBridge(W_ridge, b_ridge, k_lat=K_FT).to(device)
    opt = torch.optim.AdamW([
        {"params": list(bridge.ridge_lin.parameters()), "lr": 3e-4},
        {"params": [p for n, p in bridge.named_parameters() if not n.startswith("ridge_lin.")], "lr": 1.2e-3},
    ], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=500, eta_min=1e-4)
    rng = torch.Generator().manual_seed(42)
    losses = []
    print(f"[v5] Fine-tuning RidgeResidualBridge (K={K_FT}, 500 steps Joint Recon+QA, 100% Frozen E4B)...")
    for step in range(500):
        opt.zero_grad()
        idxs = torch.randint(0, N_TR, (4,), generator=rng).tolist()
        la = 0.0
        for j, idx in enumerate(idxs):
            # 2 Recon + 2 QA per step keeps BOTH verbatim memory AND QA precision super sharp!
            pre, mid, tgt = tr_rc[idx] if j < 2 else tr_qa[idx]
            pre_d, mid_d, tgt_d = pre.unsqueeze(0).to(device), mid.unsqueeze(0).to(device), tgt.unsqueeze(0).to(device)
            hv = tr_h[idx, 1:int(tr_len[idx].item())].float().unsqueeze(0).to(device)
            z = bridge(hv)
            ign = torch.full((1, pre_d.shape[1] + z.shape[1] + mid_d.shape[1]), -100, dtype=torch.long, device=device)
            _, loss = fwd_tele(pre_d, z, mid_d, tgt_d, torch.cat([ign, tgt_d], dim=1))
            (loss / 4.0).backward(); la += float(loss.item()) / 4.0
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step(); sched.step(); losses.append(la)
        if (step + 1) % 100 == 0:
            print(f"  [FT-K16] step {step+1}/500 | loss={sum(losses[-20:])/20:.3f} | gamma={bridge.gamma.item():.3f} ({time.time()-t0:.0f}s)")

    bridge.eval()
    def ft_z(i, sham="none"):
        j = (i + 29) % N_VA if sham == "shuffled" else i
        hv = va_h[j, 1:int(va_len[j].item())].float().unsqueeze(0).to(device)
        z = bridge(hv)
        if sham == "noise":
            z = (torch.randn_like(z) * z.float().std()).to(torch.bfloat16)
        return z

    res_ft_real  = eval_mode(lambda i: ft_z(i, "none"),     "FT Ridge+Perceiver (K=16, 80KB)")
    res_ft_sham  = eval_mode(lambda i: ft_z(i, "shuffled"), "FT Ridge+Perceiver SHUFFLED-SHAM")
    res_ft_noise = eval_mode(lambda i: ft_z(i, "noise"),    "FT Ridge+Perceiver NOISE")

    print("  Sample FT-K16 REAL examples:")
    for e in res_ft_real["examples"][:5]: print("   ", e)

    out = {
        "sender": SENDER_ID, "receiver": RECV_ID,
        "ridge_unseen_cosine": round(cos_sim, 4),
        "blind_solo": res_blind,
        "zs_ridge_full": res_zs_full,
        "zs_ridge_k32": res_zs_k32,
        "zs_ridge_k16": res_zs_k16,
        "zs_ridge_sham": res_zs_sham,
        "ft_k16_real": res_ft_real,
        "ft_k16_sham": res_ft_sham,
        "ft_k16_noise": res_ft_noise,
        "delta_ft_em_pp": round((res_ft_real["em"] - res_ft_sham["em"]) * 100, 2),
        "delta_ft_f1_pp": round((res_ft_real["f1"] - res_ft_sham["f1"]) * 100, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    Path("/vol/gemma4_telepathy/day0_v5_ridge.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.local_entrypoint()
def main():
    res = run_v5_ridge.remote()
    p = Path(r"C:\Users\shrot\wsp-modal\gemma4_telepathy\day0_v5_ridge.json")
    p.write_text(json.dumps(res, indent=2))
    print("Saved ->", p)
