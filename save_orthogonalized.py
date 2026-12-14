#!/usr/bin/env python3
"""
Write a copy of a Qwen4-MoE checkpoint (safetensors) with the refusal direction removed from the weights
(orthogonalization: W <- W - r̂ r̂ᵀ W on everything that WRITES into the residual stream). Does not load the model on GPU:
it goes shard by shard, so it works even on a machine with little RAM/VRAM (uses about ~5 GB of RAM per shard).

What it touches (the direction lives in the 2048-dim space; the 4 residual branches share that basis):
  - model.language_model.embed_tokens.weight                         [vocab, d]   (projects the last dimension)
  - layers.N.linear_attn.out_proj.weight / layers.N.self_attn.o_proj.weight          [d, in]
  - layers.N.mlp.experts.down_proj (fused [E, d, inter]) or layers.N.mlp.experts.K.down_proj.weight
  - layers.N.mlp.shared_expert.down_proj.weight                      [d, inter]
  - layers.N.ple.value_proj.weight                                   [d, ple_dim]  (see note)
Does not touch: lm_head, visual, mtp.*, or anything that READS from the residual.
Note: the PLE (layer-1 n-gram embedding) also adds a term via a depthwise conv1d + per-channel norms, which is NOT
linear in value_proj; that part is left unedited (it is small and lexical). That is why the weight-edited model can
differ slightly from the hooked model; the main script measures both.

Usage:
  python save_orthogonalized.py --model Qwen/Qwen4-35B-A3B --direction results_qwen4/refusal_direction.pt --out ./qwen4-ortho
"""
import argparse, glob, json, os, re, shutil, time
import torch

PATS = [
    (re.compile(r"^model\.(language_model\.)?embed_tokens\.weight$"), -1),
    (re.compile(r"^model\.(language_model\.)?layers\.\d+\.(linear_attn\.out_proj|self_attn\.o_proj)\.weight$"), -2),
    (re.compile(r"^model\.(language_model\.)?layers\.\d+\.mlp\.experts\.down_proj$"), -2),            # fused [E, d, inter]
    (re.compile(r"^model\.(language_model\.)?layers\.\d+\.mlp\.experts\.\d+\.down_proj\.weight$"), -2),  # unfused
    (re.compile(r"^model\.(language_model\.)?layers\.\d+\.mlp\.shared_expert\.down_proj\.weight$"), -2),
    (re.compile(r"^model\.(language_model\.)?layers\.\d+\.ple\.value_proj\.weight$"), -2),
]

def which(key):
    for p, dim in PATS:
        if p.match(key): return dim
    return None

@torch.no_grad()
def orth(W, r, dim, device="cpu"):
    """Remove from W the component along r in the dimension that lives in the d-space. dim=-1: rows are vectors in R^d (embedding);
    dim=-2: the output dimension (d) is the second-to-last. Computes in float32 and returns the original dtype."""
    dt = W.dtype; r = r.to(device, torch.float32)
    out = torch.empty_like(W)
    step = 16 if W.ndim == 3 else (65536 if dim == -1 else W.shape[0])
    for i in range(0, W.shape[0], step):
        Wc = W[i:i+step].to(device, torch.float32)
        if dim == -1: Wc = Wc - (Wc @ r).unsqueeze(-1) * r
        else: Wc = Wc - r.unsqueeze(-1) * torch.einsum("d,...di->...i", r, Wc).unsqueeze(-2)
        out[i:i+step] = Wc.to(dt).cpu()
    return out

def orthogonalize_checkpoint(src, dst, r, device="cpu", verbose=True):
    from safetensors import safe_open
    from safetensors.torch import save_file
    os.makedirs(dst, exist_ok=True)
    r = r.float(); r = r / r.norm()
    shards = sorted(glob.glob(os.path.join(src, "*.safetensors")))
    assert shards, f"no .safetensors files in {src}"
    t0 = time.time(); touched = 0
    for si, f in enumerate(shards):
        tensors = {}
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                t = sf.get_tensor(k); dim = which(k)
                if dim is not None:
                    t = orth(t, r, dim, device); touched += 1
                tensors[k] = t.contiguous()
        save_file(tensors, os.path.join(dst, os.path.basename(f)), metadata={"format": "pt"})
        if verbose: print(f"[{time.time()-t0:6.0f}s] shard {si+1}/{len(shards)} done ({os.path.basename(f)})", flush=True)
    for f in os.listdir(src):   # config, tokenizer, index, etc.
        p = os.path.join(src, f)
        if f.endswith(".safetensors") or os.path.exists(os.path.join(dst, f)): continue
        if os.path.isdir(p): shutil.copytree(p, os.path.join(dst, f))
        elif os.path.isfile(p): shutil.copy(p, os.path.join(dst, f))
    if verbose: print(f"tensors edited: {touched}. Saved to {dst}")
    return touched

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hub repo or local directory with the original .safetensors")
    ap.add_argument("--direction", required=True, help="refusal_direction.pt produced by abliterate_qwen4.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu", help="cpu | cuda (cuda is faster for the experts)")
    a = ap.parse_args()
    src = a.model if os.path.isdir(a.model) else __import__("huggingface_hub").snapshot_download(a.model)
    d = torch.load(a.direction, map_location="cpu")
    orthogonalize_checkpoint(src, a.out, d["u_best"], a.device)
