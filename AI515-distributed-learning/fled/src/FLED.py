"""FLED: Counterfactual Replay for Client Removal in Federated Speculative Decoding

Start here (Python + NumPy, no network or GPU)
    python src/FLED.py quick
    python src/FLED.py selftest

quick refits Fed3R and FedAvg on PolicyQA group M1 (512 train, 128 test).
It compares removal with fresh retraining for all three logging policies.
The compressed input contains lengths, ranks and numerical feature data,
not fitted heads, raw text or results. It covers one group, not the paper
averages. Use quick --out m1.json for counts, or quick --check-policy policy
after extraction to compare the embedded arrays with the full pipeline.

Code guide
    prepare, independent, prepare_topics     client partitions
    plan, simulate                         logging and local data
    stats, solve, local_average, new_rounds Fed3R, FedAvg and other updates
    safe_mask, retention_plan, replay_bytes Design and Replay
    quick_main, compare_arms               offline evaluation

Report guide (run the workflow below in order in a writable directory)
    Table 1       study cpu
    Table 2       routes, controls
    Tables 3-4    matrix, multi, expansion main / multi / summary
    Table 5       frozen-fit (also included in design)
    Figure 2      design, study cross, figure2
    Tables 6, 9   token service / timing, then token audit
    Tables 7-8    design, matrix, expansion analysis
    Table 10      prior
    Table 11      study ablation
    Section 6     controls21 partition / gap

Run with --workflow for commands, dependencies and data sources.
"""

import argparse
import hashlib
import io
import itertools
import json
import os
import subprocess
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"
os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_DISABLE_PROGRESS_BARS="1")
import numpy as np

ROOT = Path("policy")
SHA = "3f02da0a544eb6f05ee8b7b5f329594fdbe568d82c071a47b6668966809cd70d"
REVS = {
    "0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "32B": "9216db5781bf21249d130ec9da846c4624c16137",
    "4B": "1cfa9a7208912126459214e8b04321603b3df60c",
}
D, C = 128, 8


def H(s):
    return hashlib.sha256(s.encode()).hexdigest()


def dump(path, v):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.new")
    tmp.write_text(
        json.dumps(v, ensure_ascii=False, indent=1, default=lambda x: x.item(), allow_nan=False)
    )
    os.replace(tmp, path)


def save(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".new")
    with tmp.open("wb") as f:
        np.savez(f, **kw)
    os.replace(tmp, path)


# Public data and frozen model extraction


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    path = ROOT / "train.json"
    if not path.exists():
        data = urllib.request.urlopen(
            "https://raw.githubusercontent.com/wasiahmad/PolicyQA/master/data/train.json",
            timeout=90,
        ).read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise ValueError("unexpected PolicyQA version")
        path.write_bytes(data)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SHA
    sites = defaultdict(lambda: defaultdict(list))
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while a != parent[a]:
            a = parent[a]
        return a

    for site in json.loads(path.read_text())["data"]:
        for p in site["paragraphs"]:
            for ex in p["qas"]:
                q, t = ex["question"], ex["type"]
                qa, tb = find("q|" + q), find("t|" + t)
                parent[max(qa, tb)] = min(qa, tb)
                sites[site["title"]][q].append((ex["id"], p["context"], t))
    families = defaultdict(set)
    for s in sites.values():
        for q in s:
            families[find("q|" + q)].add(q)
    held = {q for fam in families.values() if int(H(min(fam)), 16) % 5 == 0 for q in fam}
    out = []
    for site, s in sites.items():
        bank = [[q for q in s if len(s[q]) == 1 and (q in held) == test] for test in [False, True]]
        if len(bank[0]) < 64 or len(bank[1]) < 16:
            continue
        rows = []
        for split, qs, n in zip(["train", "test"], bank, [64, 16]):
            for q in sorted(qs, key=lambda x: H("515|" + site + "|" + x))[:n]:
                i, ctx, t = s[q][0]
                rows.append(dict(id=i, q=q, ctx=ctx, typ=t, split=split))
        out.append(dict(name=site, n=sum(map(len, bank)), rows=rows))
    out.sort(key=lambda s: (-s["n"], s["name"]))
    assert len(out) == 45 and len(families) == 138
    for key in ["q", "typ", "id"]:
        a, b = [
            {r[key] for s in out for r in s["rows"] if r["split"] == z} for z in ["train", "test"]
        ]
        assert not a & b
    dump(ROOT / "sites.json", out)
    print(len(out), "eligible, first 40 grouped in blocks of 8, last 5 held for calibration")
    print([s["name"] for s in out[:8]])


def modelref(name):
    loc = (
        Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache/huggingface/hub"))
        / ("models--Qwen--Qwen3-" + name)
        / "snapshots"
        / REVS[name]
    )
    index = loc / "model.safetensors.index.json"
    weights = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.is_file()
        else {"model.safetensors"}
    )
    required = weights | {"config.json", "tokenizer_config.json", "tokenizer.json"}
    return (
        str(loc) if weights and all((loc / f).is_file() for f in required) else "Qwen/Qwen3-" + name
    )


def llms(name, precision=None):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False

    torch.set_num_threads(1)
    torch.manual_seed(515)
    tok = AutoTokenizer.from_pretrained(modelref(name), revision=REVS[name])
    little = AutoTokenizer.from_pretrained(modelref("0.6B"), revision=REVS["0.6B"])
    assert tok.get_vocab() == little.get_vocab()

    def model(size):
        return AutoModelForCausalLM.from_pretrained(
            modelref(size),
            revision=REVS[size],
            dtype=precision or torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="eager",
        ).eval()

    drafter = model("0.6B")
    target = model(name)
    return tok, drafter, target


def prompt(tok, r, mode="shared", form="qa"):
    ctx = "" if mode == "blind" else "Privacy policy excerpt:\n" + r["ctx"] + "\n\n"
    ins = {
        "topic": "Use the passage to answer the question. Explain the answer in two to four sentences with the relevant evidence from the passage. Do not invent details.",
        "qa": "Answer the privacy question in one or two concise English sentences based on the policy. Give only the answer.",
        "quote": "Answer with the shortest exact quotation from the privacy policy that addresses the question. Output only the quoted text, without quotation marks.",
        "brief": "Write a short, plain-English answer for the customer using the policy. Explain the relevant practice and any caveats. Do not add facts.",
    }[form]
    if form == "topic":
        ctx = ctx.replace("Privacy policy excerpt:", "Passage:", 1)
    msg = ins + "\n\n" + ctx + "Question: " + r["q"]
    a = tok.apply_chat_template(
        [dict(role="user", content=msg)],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tok.encode(a, add_special_tokens=False)


def pad(tok, rows):
    import torch

    n = max(map(len, rows))
    x = torch.tensor(
        [[tok.pad_token_id] * (n - len(r)) + r for r in rows], dtype=torch.long, device="cuda"
    )
    am = (
        torch.arange(n, device="cuda")[None, :]
        >= n - torch.tensor(list(map(len, rows)), device="cuda")[:, None]
    ).long()
    return x, am


def target_tape(tok, target, ps, length):
    x, am = pad(tok, ps)
    ys = (
        target.generate(
            input_ids=x,
            attention_mask=am,
            max_new_tokens=length,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
        )[:, x.shape[1] :]
        .cpu()
        .tolist()
    )
    eos = set(np.atleast_1d(target.generation_config.eos_token_id).tolist())
    return [row[: next((j + 1 for j, v in enumerate(row) if v in eos), len(row))] for row in ys]


def draft_tape(tok, drafter, ps, ys):
    import torch

    x, am = pad(tok, ps)
    n = x.shape[1]
    t = max(map(len, ys))
    y = torch.tensor([a + [tok.pad_token_id] * (t - len(a)) for a in ys], device="cuda")
    xx = torch.cat([x, y[:, :-1]], 1)
    mask = torch.cat([am, torch.ones_like(y[:, :-1])], 1)
    h = drafter.model(
        input_ids=xx,
        attention_mask=mask,
        position_ids=(mask.cumsum(1) - 1).clamp_min(0),
        use_cache=False,
    ).last_hidden_state[:, n - 1 :]
    sel = (
        torch.arange(t, device="cuda")[None, :]
        < torch.tensor(list(map(len, ys)), device="cuda")[:, None]
    )
    h = h[sel].contiguous()
    vals = []
    idx = []
    other = []
    for part in h.split(512):
        logits = drafter.lm_head(part).float()
        # Stable ordering of ties among the selected candidates.
        top, ix = logits.topk(16, dim=1)
        order = ix.argsort(dim=1)
        order = order.gather(1, top.gather(1, order).argsort(dim=1, descending=True, stable=True))
        ix = ix.gather(1, order)
        top = top.gather(1, order)
        lse = logits.logsumexp(dim=1, keepdim=True)
        vals.append(top - lse)
        idx.append(ix)
        other.append((lse - (logits.softmax(-1) * logits).sum(1, keepdim=True)))
    return dict(
        top=torch.cat(idx).int().cpu().numpy(),
        lp=torch.cat(vals).cpu().numpy(),
        ent=torch.cat(other).cpu().numpy(),
    )


def runid(name, form):
    return name + "_" + form


def extract(a):
    import torch

    sites = json.loads((ROOT / "sites.json").read_text())
    root = ROOT / runid(a.target, a.form)
    tok, draft, target = (topic_llms if getattr(a, "legacy_sdpa", False) else llms)(a.target)
    start = time.time()
    print("models loaded", a.target, a.form, "gpu", a.gpu, torch.cuda.get_device_name(), flush=True)
    with torch.inference_mode():
        for i in range(a.gpu, a.sites, a.world):
            rows = sites[i]["rows"]
            f = root / f"{i:02}.npz"
            if f.exists():
                with np.load(f) as z:
                    assert list(z["ids"]) == [r["id"] for r in rows] and int(z["limit"]) == a.limit
                continue
            ps = [prompt(tok, r, form=a.form) for r in rows]
            order = sorted(range(len(rows)), key=lambda j: len(ps[j]))
            blocks = {}
            for st in range(0, len(order), a.batch):
                ids = order[st : st + a.batch]
                batch = [ps[j] for j in ids]
                ys = target_tape(tok, target, batch, a.limit)
                data = dict(y=np.array(sum(ys, []), dtype="int32"))
                for mode in ["shared"]:
                    p = (
                        batch
                        if mode == "shared"
                        else [prompt(tok, rows[j], mode, a.form) for j in ids]
                    )
                    data.update(
                        {mode + "_" + k: v for k, v in draft_tape(tok, draft, p, ys).items()}
                    )
                j = 0
                for u, y in zip(ids, ys):
                    blocks[u] = {k: v[j : j + len(y)] for k, v in data.items()}
                    j += len(y)
                if i < 4:
                    print(
                        " batch",
                        i,
                        st,
                        len(ids),
                        "max prompt",
                        len(batch[-1]),
                        "sec",
                        round(time.time() - start, 1),
                        flush=True,
                    )
            data = {k: np.concatenate([blocks[j][k] for j in range(len(rows))]) for k in blocks[0]}
            ln = np.array([len(blocks[j]["y"]) for j in range(len(rows))])
            assert min(ln) > 0 and sum(ln) == len(data["y"])
            save(
                f,
                **data,
                lens=ln,
                ids=np.array([r["id"] for r in rows]),
                limit=a.limit,
                prompt_len=np.array(list(map(len, ps))),
                prompt_ids=np.array(sum(ps, []), dtype=np.int32),
            )
            print(
                "done",
                i,
                sites[i]["name"],
                sum(ln),
                "tokens",
                "top1",
                *[
                    round(float((data[m + "_top"][:, 0] == data["y"]).mean()), 4)
                    for m in (["shared"])
                ],
                "sec",
                round(time.time() - start, 1),
                "GB",
                round(torch.cuda.max_memory_allocated() / 1e9, 1),
                flush=True,
            )


# Independent sites and features


def common_tokens(a):
    if (ROOT / "dictionary.json").exists():
        return np.array(json.loads((ROOT / "dictionary.json").read_text())[runid(a.target, a.form)])
    # A fixed public dictionary. Never uses any FL client's data, answers or evaluation labels.
    cnt = Counter()
    for i in range(40, 45):
        with np.load(ROOT / runid(a.target, a.form) / f"{i:02}.npz") as z:
            ids = z["prompt_ids"][: z["prompt_len"][:64].sum()]
            cnt.update(ids.tolist())
    return np.array([i for i, _ in cnt.most_common(36)])


def independent(a):
    """Lock an external replication. No target responses are read in designing the split."""
    prep = json.loads((ROOT / "sites.json").read_text())
    seen = json.loads((ROOT / "train.json").read_text())["data"]
    original = {p["context"] for s in seen for p in s["paragraphs"]}
    nn = {s["title"] for s in seen}
    edges = defaultdict(set)
    for s in seen:
        for p in s["paragraphs"]:
            for q in p["qas"]:
                x, y = "Q" + q["question"], "T" + q["type"]
                edges[x].add(y)
                edges[y].add(x)
    held = {}
    for u in edges:
        if u in held:
            continue
        group = {u}
        stack = [u]
        while stack:
            for v in edges[stack.pop()]:
                if v not in group:
                    stack.append(v)
                    group.add(v)
        key = min(k[1:] for k in group if k.startswith("Q"))
        held.update(dict.fromkeys(group, int(H(key), 16) % 5 == 0))
    out = []
    for src, digest in [
        ("dev", "5ced8cbe6617c132999a57b3ab910fc242501357fc99cbc5a1802f0a1b9ce4bf"),
        ("test", "92929068b7dffa1843f81d661f23da86a64f4a35ffae59fa8d78878277ab9a7f"),
    ]:
        path = ROOT / (src + ".json")
        if not path.exists():
            b = urllib.request.urlopen(
                "https://raw.githubusercontent.com/wasiahmad/PolicyQA/master/data/" + src + ".json",
                timeout=90,
            ).read()
            assert hashlib.sha256(b).hexdigest() == digest
            path.write_bytes(b)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        eligible = []
        for s in json.loads(path.read_text())["data"]:
            site = s["title"]
            assert site not in nn
            cnt = Counter(q["question"] for p in s["paragraphs"] for q in p["qas"])
            b = [[], []]
            for p in s["paragraphs"]:
                if p["context"] in original:
                    continue
                for ex in p["qas"]:
                    q = ex["question"]
                    t = ex["type"]
                    if cnt[q] != 1 or "Q" + q not in held or held["Q" + q] != held.get("T" + t):
                        continue
                    test = held["Q" + q]
                    b[int(test)].append(
                        dict(
                            id=ex["id"],
                            q=q,
                            ctx=p["context"],
                            typ=t,
                            split="test" if test else "train",
                        )
                    )
            if len(b[0]) >= 64 and len(b[1]) >= 16:
                rows = sum(
                    [
                        sorted(v, key=lambda r: H("515|" + site + "|" + r["q"]))[:m]
                        for v, m in zip(b, [64, 16])
                    ],
                    [],
                )
                eligible.append(dict(name=site, n=sum(map(len, b)), rows=rows))
        eligible.sort(key=lambda r: (-r["n"], r["name"]))
        print(src, len(eligible), [r["name"] for r in eligible[:8]])
        assert len(eligible) >= 8
        out.extend(eligible[:8])
    assert len(set(r["name"] for r in out)) == 16
    for k in ["typ", "q", "id"]:
        i, j = [
            {r[k] for s in out + prep for r in s["rows"] if r["split"] == z}
            for z in ["train", "test"]
        ]
        assert not i & j
    dest = ROOT / "replication"
    dump(dest / "sites.json", out)
    dump(dest / "dictionary.json", {runid("4B", "qa"): common_tokens(a).tolist()})
    print("manifest", hashlib.sha256((dest / "sites.json").read_bytes()).hexdigest())


def more_features(a, z, top, lp, ent):
    if a.feature != "copy" or a.mode != "shared":
        raise ValueError(a.feature + " supports shared contexts only")
    loc = ROOT / "features" / runid(a.target, a.form) / (str(z["ids"][0]) + ".npy")
    if loc.exists():
        return np.load(loc)
    loc.parent.mkdir(parents=True, exist_ok=True)
    y = z["y"]
    ln = z["lens"]
    ps = np.split(z["prompt_ids"], z["prompt_len"].cumsum()[:-1])
    # Base probabilities, first-position indicators, source matches and token identities.
    vocab = common_tokens(a)
    ident = np.column_stack([(top[:, i, None] == vocab).astype(float) for i in range(2)])
    pos = np.concatenate([np.arange(n) for n in ln])
    m = np.column_stack([pos == 0, pos == 1, pos == 2, pos < 5, np.log1p(pos) / 4, 1 / (pos + 1)])
    prior = np.exp(lp)
    gap = np.minimum(3, (lp[:, 0:1] - lp[:, 1:8]) / 5)
    hits = np.zeros((len(y), C, 4))
    j = 0
    for p, n in zip(ps, ln):
        occ = defaultdict(list)
        for idx, v in enumerate(p.tolist()):
            occ[v].append(idx)
        seq = []
        for _ in range(n):
            for k, v in enumerate(top[j].tolist()):
                locs = occ.get(v, [])
                hits[j, k, 0] = min(len(locs), 4) * 0.25
                hits[j, k, 1] = v in seq
                for idx in locs:
                    if seq and idx and seq[-1] == p[idx - 1]:
                        hits[j, k, 2] = 1
                        if len(seq) > 1 and idx > 1 and seq[-2] == p[idx - 2]:
                            hits[j, k, 3] = 1
                            break
            seq.append(int(y[j]))
            j += 1
    x = np.column_stack(
        [np.ones(len(y)), prior, gap, ent / 3, m, hits.reshape(len(y), -1), ident, prior[:, 0] ** 2]
    )
    assert x.shape == (len(y), D), x.shape
    tmp = loc.with_suffix(f".{os.getpid()}.npy")
    np.save(tmp, x)
    os.replace(tmp, loc)
    return x


def data_for_site(a, s):
    file = ROOT / runid(a.target, a.form) / f"{s:02}.npz"
    with np.load(file) as z:
        lens = z["lens"]
        top = z[a.mode + "_top"][:, :C]
        y = z["y"]
        keep = top == y[:, None]
        rank = np.where(keep.any(1), keep.argmax(1), -1)
        lp = z[a.mode + "_lp"][:, :C]
        ent = z[a.mode + "_ent"]
        x = more_features(a, z, top, lp, ent)
        assert x.shape == (len(rank), D) and len(lens) == 80 and np.isfinite(x).all()
        return dict(x=x, y=rank, ln=lens, lp=lp.astype(float), id=z["ids"])


def load_group(a, group):
    data = [data_for_site(a, i + 8 * group) for i in range(8)]
    lens = np.stack([g["ln"] for g in data])
    x = np.vstack([g["x"] for g in data])
    y = np.concatenate([g["y"] for g in data])
    lp = np.vstack([g["lp"] for g in data])
    assert len(set(q for g in data for q in g["id"])) == 640
    return assemble_group(group, lens, x, y, lp)


def assemble_group(group, lens, x, y, lp):
    offset = np.r_[0, lens.ravel().cumsum()]
    indices = np.split(np.arange(offset[-1]), offset[1:-1])
    prob = np.exp(lp - lp[:, 0:1])
    prob /= prob.sum(1, keepdims=True)
    ev = np.arange(640).reshape(8, 80)[:, 64:].ravel()
    test = np.concatenate([indices[j] for j in ev])
    reqids = np.repeat(np.arange(640), lens.ravel())
    site = reqids // 80
    assert not ((reqids[test] % 80) < 64).any()
    return dict(
        x=x,
        y=y,
        L=lens,
        idx=indices,
        test=test,
        lp=lp,
        prob=prob,
        site=site,
        req=reqids,
        evlens=lens[:, 64:].ravel(),
        group=group,
        evsite=ev // 80,
    )


# Collection, weighted regression and evaluation


def plan(g, seed):
    blocks = []
    for s in range(8):
        keys = [515, seed, s + 8 * g["group"]]
        order = np.random.default_rng(keys).permutation(64).reshape(8, 8)
        for r, qs in enumerate(order):
            ids = np.concatenate([g["idx"][80 * s + j] for j in qs])
            pos = np.flatnonzero(g["y"][ids] >= 0)
            rand = np.random.default_rng(keys + [r, 7]).permutation(pos)
            blocks.append((r, s, ids, g["L"][s, qs], rand))
    return sorted(blocks, key=lambda u: (u[0], u[1]))


def schedule(matches, lens, k=4, bonus=True, need_mask=False):
    """Sequential speculative verification. Every correction is committed.
    The extra token after a fully accepted block is never a proposal."""
    matches = matches.tolist()
    m = np.ones(len(matches), dtype=bool) if need_mask else None
    calls = []
    p = 0
    for n in lens.tolist():
        end = p + n
        iters = 0
        while p < end:
            iters += 1
            for _ in range(k):
                if p >= end:
                    break
                p += 1
                if not matches[p - 1]:
                    break
            else:
                if bonus and p < end:
                    if need_mask:
                        m[p] = False
                    p += 1
        calls.append(iters)
    assert p == len(matches)
    return (np.asarray(calls), m) if need_mask else np.asarray(calls)


def stratify(rand, err, frac, rule, share):
    # Two simple random samples without replacement. Restore the population
    # totals of the two strata; the *statistics*, not their inverse, are unbiased.
    m = len(rand)
    n = min(m, max(2, int(m * frac)))
    if not m:
        return rand, np.array([])
    if rule == "uniform":
        return rand[:n], np.full(n, m / n)
    err_idx = rand[err[rand]]
    ok = rand[~err[rand]]
    ne = min(len(err_idx), max(n - len(ok), min(n - 1, max(1, round(n * share)))))
    nc = n - ne
    assert 0 <= ne <= len(err_idx) and 0 <= nc <= len(ok)
    assert (ne > 0 or not len(err_idx)) and (nc > 0 or not len(ok))
    return np.r_[err_idx[:ne], ok[:nc]], np.r_[
        np.full(ne, len(err_idx) / max(1, ne)), np.full(nc, len(ok) / max(1, nc))
    ]


def stats(g, ids, a, weights=None):
    x = g["x"][ids]
    y = g["y"][ids]
    assert np.all(y >= 0)
    lab = np.eye(C)[y]
    if a.policy.startswith("resid"):
        lab -= g["prob"][ids]
    w = x if weights is None else x * weights[:, None]
    return w.T @ x, w.T @ lab


def solve(A, B, a):
    return np.linalg.solve(A + a.regularizer * np.eye(D), B)


def processed(W, a):
    if a.policy == "norm":
        return W / np.maximum(1e-8, np.linalg.norm(W[1:], axis=0, keepdims=True))
    return W


def prediction(x, prior, W, a):
    if W is None:
        return np.zeros(len(x), dtype=np.int64)
    sc = x @ processed(W, a)
    if a.policy.startswith("resid"):
        sc += prior
    if a.mix != 1:
        sc = a.mix * sc + (1 - a.mix) * prior
    r = sc.argmax(1)
    cap = getattr(a, "gap", 1.0)
    if cap < 1:
        # A fixed contract on allowable rerankings. The main setting uses a 0.20 bound.
        r = np.where(prior[:, 0] - prior[np.arange(len(r)), r] <= cap, r, 0)
    return r


def predict(g, ids, W, a):
    return prediction(g["x"][ids], g["prob"][ids], W, a)


def summarize_pred(g, a, W):
    t = g["test"]
    pred = predict(g, t, W, a)
    hit = pred == g["y"][t]
    return pred, hit, schedule(hit, g["evlens"], a.k, not a.no_bonus)


def utility(g, res, drop=-1):
    tok = g["site"][g["test"]] != drop
    ex = g["evsite"] != drop
    p, h, c = res
    return dict(
        accuracy=h[tok].mean(),
        edit=(p[tok] != 0).mean(),
        calls=c[ex].mean(),
        tpc=tok.sum() / c[ex].sum(),
        tok=tok.sum(),
        requests=ex.sum(),
    )


def local_average(prev, As, Bs, counts, a):
    """FedAvg. Client matrix products are a fast local way to compute full-batch
    gradients of exactly the same empirical quadratic. Send only W and mass.
    Default five steps, common learning rate 0.04, sample-mass weighted server update.
    """
    W = np.zeros((D, C)) if prev is None else prev
    total = counts.sum()
    assert total > 0
    for rep in range(a.inner):
        avg = np.zeros_like(W)
        for i, n in enumerate(counts):
            if not n:
                continue
            wi = W.copy()
            for _ in range(a.steps):
                wi -= getattr(a, "lr", 0.04) * (
                    (As[i] @ wi - Bs[i]) / n + a.regularizer / total * wi
                )
            avg += n / total * wi
        assert np.isfinite(avg).all() and np.abs(avg).max() < 100
        W = avg
    return W


def simulate(g, a, blocks, rule, drop=-1, last_only=-1, pulse=None, fedavg=False, trace=None):
    A = np.zeros((8, D, D))
    B = np.zeros((8, D, C))
    all_ids = [[] for _ in range(8)]
    rnd = []
    w = None
    local = [None] * 8
    localpick = rule.startswith("local")
    nbonus = 0
    nerror = 0
    errors_selected = 0
    weights = np.zeros(len(g["y"]), dtype=float)
    mass = np.zeros(8)
    removed = {drop} if isinstance(drop, (int, np.integer)) else set(drop)
    advance = new_rounds(a)
    for r in range(8):
        counts = []
        for _, s, ids, ln, rand in blocks[r * 8 : (r + 1) * 8]:
            if s in removed or (s == last_only and r < 7):
                continue
            if rule in ("all", "uniform"):
                err = None
            else:
                p = predict(g, ids, w, a)
                true = g["y"][ids]
                selector = (
                    predict(g, ids, local[s], a)
                    if localpick
                    else (p if rule.startswith("shared") else np.zeros_like(p))
                )
                err = selector != true
                if rule.endswith(".proposed"):
                    _, proposed = schedule(p == true, ln, a.k, not a.no_bonus, True)
                    nbonus += int((~proposed).sum())
                    err &= proposed
                nerror += int(err[rand].sum())
            if rule == "shared.rejections_only.proposed":
                # Sensitivity test: keep every eligible rejection, no quota or reweighting.
                use = np.flatnonzero(err & (true >= 0))
                scales = np.ones(len(use))
            elif a.weighting in ("strata", "equal") and rule != "all":
                use, scales = stratify(rand, err, a.frac, rule, a.share)
                if a.weighting == "equal" and len(use):
                    scales.fill(len(rand) / len(use))
            else:
                raise ValueError("Expected stratified sampling")
            if err is not None:
                errors_selected += int(err[use].sum())
            z = ids[use]
            weights[z] = scales
            mass[s] += scales.sum()
            ga, gb = stats(g, z, a, scales)
            A[s] += ga
            B[s] += gb
            if localpick:
                local[s] = solve(A[s], B[s], a)
            all_ids[s].extend(z.tolist())
            counts.append((s, len(z)))
        if pulse is not None and r == pulse[0]:
            assert drop >= 0
            A[drop] = pulse[1]
            B[drop] = pulse[2]
        w = advance(w, A, B, mass, a) if fedavg else solve(A.sum(0), B.sum(0), a)
        if trace is not None:
            trace.append(w.copy())
        rnd.append(counts)
    chosen = np.zeros(len(g["y"]), dtype=bool)
    for ids in all_ids:
        chosen[ids] = True
    assert int(chosen.sum()) == sum(map(len, all_ids))
    return dict(
        A=A,
        B=B,
        ids=all_ids,
        wt=weights,
        W=w,
        mask=chosen,
        bonus=nbonus,
        nerror=nerror,
        kept=errors_selected,
    )


def refit_average(g, a, blocks, ledger, drop=-1, preserve=False):
    """Replay the realized historical training records without recollecting them."""
    As = np.zeros((8, D, D))
    Bs = np.zeros((8, D, C))
    n = np.zeros(8)
    W = None
    offset = np.zeros(8, dtype=int)
    advance = new_rounds(a)
    for r in range(8):
        for _, s, idx, _, _ in blocks[8 * r : 8 * r + 8]:
            if s in (drop if isinstance(drop, tuple) else (drop,)):
                continue
            z = idx[ledger["mask"][idx]]
            # Reproduce the original sampler's reduction order when comparing
            # bit for bit. Reordering rows changes floating point summation.
            if preserve:
                p = offset[s]
                offset[s] += len(z)
                saved = np.asarray(ledger["ids"][s][p : offset[s]], dtype=np.int64)
                assert np.array_equal(np.sort(z), np.sort(saved))
                z = saved
            wt = ledger["wt"][z]
            U, V = stats(g, z, a, wt)
            As[s] += U
            Bs[s] += V
            n[s] += wt.sum()
        W = advance(W, As, Bs, n, a)
    return W


# Conservative retention and counterfactual replay


def possible_errors(lens, always_hit, can_change, k):
    """Propagate possible streak lengths. Streak k means a bonus is due now.
    False positives are harmless: they retain extra rows. No false negatives
    are allowed. Reset the streak independently for each new request."""
    may = np.zeros(len(always_hit), bool)
    must = np.zeros_like(may)
    j = 0
    bonus = 1 << k
    regular = bonus - 1
    for n in lens:
        state = 1
        for _ in range(n):
            active = state & regular
            guaranteed = bool(always_hit[j]) and not can_change[j]
            possible_hit = bool(always_hit[j] or can_change[j])
            may[j] = bool(active) and not guaranteed
            must[j] = not (state & bonus) and not possible_hit
            state = (1 if state & bonus or may[j] else 0) | ((active << 1) if possible_hit else 0)
            assert state
            j += 1
    assert j == len(always_hit)
    return may, must


def cover_indices(rand, may, must, frac, share):
    """Retain every row that could make the sample under the stratum quotas.
    The largest possible quota accounts for shortages in the other stratum.
    A row can be skipped if enough guaranteed members precede it in priority."""
    m = len(rand)
    n = min(m, max(2, int(m * frac)))
    if m <= n:
        return rand
    may = may[rand]
    must = must[rand]
    k = min(n - 1, max(1, round(n * share)))
    upper_bad = min(int(may.sum()), max(k, n - int((~may).sum())))
    upper_rest = min(int((~must).sum()), max(n - k, n - int(must.sum())))

    def prior_count(mask):
        return np.cumsum(mask) - mask

    possible = (may & (prior_count(must) < upper_bad)) | (~must & (prior_count(~may) < upper_rest))
    return rand[possible]


def retention_plan(g, a, blocks):
    """This pass is local and ex ante. It sees neither a trained head nor
    the subsequently requested deletion. No replay oracle is used."""
    save = np.zeros(len(g["y"]), bool)
    mutable = np.zeros_like(save)
    first = np.zeros_like(save)
    greedy = g["y"] == 0
    for r, _, ids, lens, rand in blocks:
        if r == 0:
            # The first incoming model is always the same frozen draft.
            first[ids[rand]] = True
            _, p = schedule(greedy[ids], lens, a.k, True, True)
            ix, _ = stratify(rand, p & ~greedy[ids], a.frac, "shared.proposed", a.share)
            save[ids[ix]] = True
            continue
        q = g["prob"][ids]
        y = g["y"][ids]
        # True rank 0 can be displaced iff rank 1 is close enough.
        # Other true ranks can be selected only if they themselves qualify.
        gap = q[:, 0] - q[np.arange(len(q)), np.maximum(1, y)]
        change = (y >= 0) & (gap <= a.gap)
        mutable[ids] = change
        may, must = possible_errors(lens, greedy[ids], change, a.k)
        possible = cover_indices(rand, may, must, a.frac, a.share)
        save[ids[possible]] = True
        save[ids[change]] = True
    assert not save[g["test"]].any()
    return save, mutable, first


def pack_client(g, site, blocks, selected, mutable):
    """Serialize only this client's training rows. Each packet is usable
    without text, token IDs, the original model outputs, or a live server.
    The group and random seed are public protocol information."""

    stream = io.BytesIO()
    local = [b for b in blocks if b[1] == site]
    ids = np.concatenate([b[2] for b in local])
    keep = selected[ids]
    index = ids[keep]
    assert len(keep) == g["L"][site, :64].sum()
    z = np.stack([g["y"][ids] >= 0, g["y"][ids] == 0, mutable[ids], keep])
    lengths = np.stack([b[3] for b in local])
    assert int(lengths.max()) <= 255
    np.savez(
        stream,
        flags=np.packbits(z, axis=1),
        lengths=lengths.astype("uint8"),
        x=g["x"][index],
        p=g["prob"][index],
        y=g["y"][index].astype("uint8"),
    )
    return stream.getvalue()


def read_packets(packets, seed, group, drop):
    """Opaque byte strings are the only data-dependent inputs.
    Simulate all surviving silos in one Python process."""

    slices = defaultdict(list)
    records = []
    offset = 0
    for s, payload in enumerate(packets):
        if s in ({drop} if isinstance(drop, int) else drop):
            assert payload is None
            continue
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            ls = z["lengths"].astype("int64")
            flags = np.unpackbits(z["flags"], axis=1, count=int(ls.sum())).astype(bool)
            for key, item in [
                ("greedy", flags[1]),
                ("mutable", flags[2]),
                ("available", flags[3]),
                ("x", z["x"]),
                ("prob", z["p"]),
                ("y", z["y"].astype(np.int64)),
            ]:
                slices[key].append(item)
            j = 0
            for r, ln in enumerate(ls):
                n = int(ln.sum())
                rand = np.random.default_rng([515, seed, s + 8 * group, r, 7]).permutation(
                    np.flatnonzero(flags[0, j : j + n])
                )
                records.append((r, s, np.arange(offset, offset + n), ln, rand))
                offset += n
                j += n
            assert len(z["x"]) == flags[3].sum()
    ar = {k: np.concatenate(v) for k, v in slices.items()}
    keep = ar.pop("available")
    ar["lookup"] = np.full(len(keep), -1, dtype=np.int64)
    ar["lookup"][keep] = np.arange(int(keep.sum()))
    records.sort(key=lambda v: (v[0], v[1]))
    return ar, records


def restricted_replay(archive, a, blocks, drop, fedavg=False, ordered=None):
    """No access to the full data. The archive is packed: a missing position
    does not have any hidden vector, candidate probability vector, or rank."""
    lookup = archive["lookup"]
    seen = archive["greedy"]
    mutable = archive["mutable"]
    A = np.zeros((8, D, D))
    B = np.zeros((8, D, C))
    W = None
    ledger = np.zeros(len(seen))
    reads = 0
    mass = np.zeros(8)
    advance = new_rounds(a)
    for r in range(8):
        for _, s, ids, lens, rand in (b for b in blocks if b[0] == r):
            assert s not in ({drop} if isinstance(drop, int) else drop)
            hit = seen[ids].copy()
            flexible = mutable[ids]
            if flexible.any():
                indexes = lookup[ids[flexible]]
                assert np.all(indexes >= 0)
                hit[flexible] = predict(archive, indexes, W, a) == archive["y"][indexes]
                reads += len(indexes)
            _, proposed = schedule(hit, lens, a.k, True, True)
            use, wt = stratify(rand, proposed & ~hit, a.frac, "shared.proposed", a.share)
            z = ids[use]
            idx = lookup[z]
            assert np.all(idx >= 0)
            ledger[z] = wt
            if ordered is not None:
                ordered[s].append(z)
            mass[s] += wt.sum()
            da, db = stats(archive, idx, a, wt)
            A[s] += da
            B[s] += db
        W = advance(W, A, B, mass, a) if fedavg else solve(A.sum(0), B.sum(0), a)
    return W, ledger, reads


def replay_bytes(packets, seed, group, drop, a, fedavg=False, ordered=None):
    archive, blocks = read_packets(packets, seed, group, drop)
    return restricted_replay(archive, a, blocks, drop, fedavg, ordered)


# --- Offline correctness checks ---


def selftest():
    """Exhaustive short sequences, including the quota spillover cases.
    Permutations only rename positions for the purely priority-based sampler."""
    import itertools as it

    schedules = covers = 0
    for n in range(1, 7):
        order = np.arange(n)
        for status in it.product(range(3), repeat=n):
            status = np.array(status)
            fixed = status == 1
            variable = status == 2
            cases = []
            for choices in it.product([False, True], repeat=int(variable.sum())):
                realized = fixed.copy()
                realized[variable] = choices
                cases.append(realized)
            for k in [1, 2, 4]:
                for lengths in [np.array([n])] + (
                    [np.array([n // 2, n - n // 2])] if n > 1 else []
                ):
                    may, must = possible_errors(lengths, fixed, variable, k)
                    obs = []
                    for match in cases:
                        _, p = schedule(match, lengths, k, True, True)
                        obs.append(p & ~match)
                        schedules += 1
                    assert np.array_equal(np.any(obs, axis=0), may)
                    assert np.array_equal(np.all(obs, axis=0), must)
            for frac, share in [(0.25, 0.5), (0.5, 0.5), (0.8, 0.3), (0.8, 0.7), (1.0, 0.5)]:
                cover = cover_indices(order, fixed | variable, fixed, frac, share)
                retain = np.zeros(n, bool)
                retain[cover] = True
                for err in cases:
                    use, wt = stratify(order, err, frac, "shared.proposed", share)
                    assert retain[use].all()
                    assert len(use) == min(n, max(2, int(frac * n)))
                    assert abs(sum(wt) - n) < 1e-9
                    covers += 1
    print(
        "Exhaustive short-sequence checks passed:",
        schedules,
        "schedule cases and",
        covers,
        "sampling cases.",
    )


def total(rows, key):
    return sum(r[key] for r in rows)


COHORTS = (("main", 5, 3), ("replication", 2, 10))


# --- PolicyQA extraction and continued training ---


def protocol(root):
    return SimpleNamespace(
        root=root,
        target="4B",
        form="qa",
        mode="shared",
        feature="copy",
        batch=20,
        limit=64,
        k=4,
        frac=0.25,
        share=0.5,
        regularizer=4.0,
        mix=0.5,
        policy="resid",
        gap=0.20,
        weighting="strata",
        no_bonus=False,
        label="packed",
        inner=5,
        steps=5,
    )


def extract_cohort(root, world, sites):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(world)))).split(",")
    if (
        world < 1
        or len(devices) < world
        or len(set(devices[:world])) != world
        or not all(devices[:world])
    ):
        raise ValueError("Check CUDA_VISIBLE_DEVICES and --world")

    def launch(rank):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank], PYTHONUNBUFFERED="1")
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "_extract",
                "--root",
                str(root),
                "--world",
                str(world),
                "--gpu",
                str(rank),
                "--sites",
                str(sites),
            ],
            env=env,
            check=True,
        )

    with ThreadPoolExecutor(max_workers=world) as pool:
        list(pool.map(launch, range(world)))


def policy_main():
    global ROOT
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("action", choices=["selftest", "reproduce", "_extract"])
    p.add_argument("--root", type=Path, default=Path("policy"))
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--jobs", type=int, help=argparse.SUPPRESS)
    p.add_argument("--gpu", type=int, help=argparse.SUPPRESS)
    p.add_argument("--sites", type=int, help=argparse.SUPPRESS)
    args = p.parse_args()
    ROOT = root = args.root.resolve()
    if args.action == "selftest":
        return selftest()
    if args.action == "_extract":
        a = protocol(root)
        a.gpu, a.world, a.sites = args.gpu, args.world, args.sites
        return extract(a)
    selftest()
    prepare()
    extract_cohort(root, args.world, 45)
    independent(protocol(root))
    extract_cohort(root / "replication", args.world, 16)


FINAL_ROUNDS = (5, 25, 100, 500)


def continue_fit(g, a, ledger, d, start):
    """Keep FedAvg's weighted data and first seven stages fixed. Extend stage eight."""
    As, Bs = ledger["A"].copy(), ledger["B"].copy()
    masses = np.bincount(g["site"], weights=ledger["wt"], minlength=8)
    As[d], Bs[d], masses[d] = 0, 0, 0
    hessian = As.sum(0) + a.regularizer * np.eye(D)
    optimum = solve(As.sum(0), Bs.sum(0), a)
    # Excess regularized quadratic as a fraction of the gap at W=0.
    denom = np.sum(optimum * (hessian @ optimum))
    assert denom > 0 and a.inner == FINAL_ROUNDS[0]
    w, prev = start, a.inner
    out = []
    for rounds in FINAL_ROUNDS:
        if rounds > prev:
            extra = SimpleNamespace(**vars(a))
            extra.inner = rounds - prev
            w = local_average(w, As, Bs, masses, extra)
        err = w - optimum
        gap = np.sum(err * (hessian @ err)) / denom
        distance = np.linalg.norm(err) / np.linalg.norm(optimum)
        assert np.isfinite(gap) and gap >= 0
        calls = summarize_pred(g, a, w)[2][g["evsite"] != d]
        out.append((calls, gap, distance))
        prev = rounds
    return out


# --- SQuAD splits and extraction ---


def topic_llms(name, precision=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    torch.manual_seed(515)
    tok = AutoTokenizer.from_pretrained(modelref(name), revision=REVS[name])
    little = AutoTokenizer.from_pretrained(modelref("0.6B"), revision=REVS["0.6B"])
    assert tok.get_vocab() == little.get_vocab()

    def model(size):
        return AutoModelForCausalLM.from_pretrained(
            modelref(size),
            revision=REVS[size],
            dtype=precision or torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
        ).eval()

    drafter = model("0.6B")
    target = model(name)
    return tok, drafter, target


def prepare_topics(a):
    """SQuAD 1.1 train only. Natural clients are topics, not real organizations."""
    root = a.root
    out = root / "squad"
    out.mkdir(exist_ok=True, parents=True)
    f = out / "train-v1.1.json"
    if not f.exists():
        f.write_bytes(
            urllib.request.urlopen(
                "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json", timeout=120
            ).read()
        )
    assert (
        hashlib.sha256(f.read_bytes()).hexdigest()
        == "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
    )
    sites = []
    seen = set()
    docs = set()
    for topic in sorted(
        json.loads(f.read_text())["data"], key=lambda x: H("515topic" + x["title"])
    ):
        rows = [[], []]
        for par in sorted(topic["paragraphs"], key=lambda x: H("515doc" + x["context"])):
            ctx = par["context"]
            if len(ctx) > 1650 or ctx in docs:
                continue
            part = int(int(H("515split" + ctx), 16) % 4 == 0)
            for t in sorted(par["qas"], key=lambda t: H("515id" + t["id"])):
                if t["question"] in seen:
                    continue
                rows[part].append(
                    dict(q=t["question"], ctx=ctx, id=t["id"], split="test" if part else "train")
                )
                seen.add(t["question"])
            docs.add(ctx)
        if len(rows[0]) >= 64 and len(rows[1]) >= 16:
            sample = [
                i
                for p, n in zip(rows, [64, 16])
                for i in sorted(p, key=lambda t: H("515take" + t["id"]))[:n]
            ]
            sites.append(dict(name=topic["title"], rows=sample))
        if len(sites) == 64:
            break
    assert len(sites) == 64
    for field in ("q", "id", "ctx"):
        tr, te = [
            {t[field] for s in sites for t in s["rows"] if t["split"] == sp}
            for sp in ("train", "test")
        ]
        assert tr.isdisjoint(te)
    dump(out / "sites.json", sites)
    # Public vocabulary from the five held-out PolicyQA calibration sites.
    d = [
        279,
        11,
        311,
        476,
        13,
        1995,
        323,
        498,
        198,
        315,
        697,
        304,
        4842,
        271,
        151644,
        382,
        389,
        1231,
        1039,
        12345,
        990,
        825,
        30,
        20678,
        1172,
        25,
        429,
        448,
        582,
        3405,
        264,
        1378,
        47832,
        872,
        16141,
        63594,
    ]
    dump(out / "dictionary.json", {name + "_topic": d for name in ("4B", "32B")})


def topic_trial(job):
    global ROOT
    ROOT, model, group, seed = job
    a = protocol(ROOT)
    a.target, a.form, a.limit = model, "topic", 128
    g = load_group(a, group)
    b = plan(g, seed)
    keep, mutable, _ = retention_plan(g, a, b)
    packets = [pack_client(g, i, b, keep, mutable) for i in range(8)]
    row = dict(group=group, seed=seed, saved=int(keep.sum()), eligible=sum(len(x[4]) for x in b))
    for name, avg in (("Fed3R", False), ("FedAvg", True)):
        history = simulate(g, a, b, "shared.proposed", fedavg=avg)
        counts = Counter()
        for d in range(8):
            fresh = simulate(g, a, b, "shared.proposed", drop=d, fedavg=avg)
            if avg:
                fixed = refit_average(g, a, b, history, d, preserve=True)
            else:
                fixed = solve(
                    history["A"].sum(0) - history["A"][d], history["B"].sum(0) - history["B"][d], a
                )
            order = np.concatenate(
                [z[2] for z in sorted(b, key=lambda z: (z[1], z[0])) if z[1] != d]
            )
            w, ledger, _ = replay_bytes(
                [None if i == d else p for i, p in enumerate(packets)], seed, group, d, a, avg
            )
            assert np.array_equal(w, fresh["W"]) and np.array_equal(ledger, fresh["wt"][order])
            change = summarize_pred(g, a, w)[2] != summarize_pred(g, a, fixed)[2]
            counts.update(exact=1, cases=1, mismatch=int(change[g["evsite"] != d].sum()), pairs=112)
        row[name] = dict(counts)
    return row


def topic_main():
    global ROOT
    p = argparse.ArgumentParser()
    p.add_argument("action")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--world", type=int, default=1)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--model", choices=["4B", "32B"])
    p.add_argument("--attention", choices=("sdpa", "eager"), default="eager")
    p.add_argument("--cached", action="store_true")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    ROOT = args.root.resolve() / "squad"
    if args.action == "_topic":
        a = protocol(ROOT)
        a.target, a.form, a.limit = args.model, "topic", 128
        a.sites, a.gpu, a.world = 64, args.gpu, args.world
        a.legacy_sdpa = args.attention == "sdpa"
        extract(a)
        return
    config = args.root / "extraction.json"
    if not args.cached:
        if config.exists() and json.loads(config.read_text())["attention"] != args.attention:
            raise ValueError("Choose a separate root per extraction setting.")
        prepare_topics(args)
        dump(config, dict(attention=args.attention, batch=20))
    if args.prepare_only:
        return
    results = {}
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(args.world)))).split(
        ","
    )
    assert 1 <= args.world <= len(set(devices[: args.world]))
    for model in ("4B", "32B"):
        if not args.cached:

            def launch(rank, model=model):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank], PYTHONUNBUFFERED="1")
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "_topic",
                        "--root",
                        str(args.root),
                        "--model",
                        model,
                        "--gpu",
                        str(rank),
                        "--world",
                        str(args.world),
                        "--attention",
                        args.attention,
                    ],
                    check=True,
                    env=env,
                )

            with ThreadPoolExecutor(args.world) as pool:
                list(pool.map(launch, range(args.world)))
        sites = json.loads((ROOT / "sites.json").read_text())
        for i, site in enumerate(sites):
            with np.load(ROOT / (model + "_topic") / f"{i:02}.npz") as z:
                assert int(z["limit"]) == 128 and list(z["ids"]) == [r["id"] for r in site["rows"]]
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(
                pool.map(topic_trial, [(ROOT, model, i, j) for i in range(8) for j in range(3)])
            )
        result = {}
        for method in ("Fed3R", "FedAvg"):
            result[method] = {
                k: sum(r[method][k] for r in rows) for k in ("exact", "cases", "mismatch", "pairs")
            }
        result["row_fraction"] = total(rows, "saved") / total(rows, "eligible")
        results[model] = result
        print(model, result, flush=True)
        dump(args.root / ("topic_" + model + ".json"), rows)
    dump(args.root / "transfer.json", results)


# Matched removal experiments
torch = DynamicCache = None
# Workers set process-local paths and inference hooks here.
module = sys.modules[__name__]
POLICY = Path(os.environ.get("FLED_POLICY", "policy"))
TOPICS = Path(os.environ.get("FLED_TOPICS", "topics")) / "squad"
OUT = Path(os.environ.get("FLED_COMPARISON", "comparison"))
JOBS = int(os.environ.get("FLED_WORKERS", "12"))


def check_proposals():
    assignments = histories = 0
    for n in range(1, 9):
        for seq in itertools.product(range(3), repeat=n):
            # fixed miss, fixed hit, or mutable top-1.
            y = np.where(np.array(seq) == 0, -1, 0)
            p = np.tile(np.array([0.9, 0.1]), (n, 1))
            p[np.array(seq) == 2] = [0.55, 0.45]
            guaranteed = safe_mask(y, p, [n], 0.2)
            assignments += 1
            for choices in itertools.product([False, True], repeat=seq.count(2)):
                it = iter(choices)
                streak = 0
                obs = np.ones(n, bool)
                for j, s in enumerate(seq):
                    hit = next(it) if s == 2 else s == 1
                    if streak == 4:
                        obs[j] = False
                        streak = 0
                    elif hit:
                        streak += 1
                    else:
                        streak = 0
                assert obs[guaranteed].all()
                assert np.array_equal(
                    guaranteed,
                    safe_mask(np.where(obs, y, -9), np.where(obs[:, None], p, np.nan), [n], 0.2),
                )
                histories += 1
    print(assignments, histories)


def load(name, q, seed):
    module.ROOT = POLICY / ("" if name == "main" else name)
    a = protocol(ROOT)
    g = load_group(a, q)
    return a, g, plan(g, seed)


def safe_mask(y, p, lens, cap, initial=False):
    # Reachable streaks under all allowed heads. At a potential bonus the feature
    # is unobservable on some paths, so allow either outcome without inspecting it.
    keep = np.zeros(len(y), bool)
    j = 0
    for n in lens:
        states = 1
        for _ in range(n):
            active = states & 15
            if states & 16:
                states = 1 | ((active << 1) if active else 0)
            else:
                keep[j] = True
                rank = int(y[j])
                assert rank != -9
                can = not initial and rank >= 0 and p[j, 0] - p[j, max(1, rank)] <= cap
                states = (active << 1 if rank == 0 or can else 0) | (1 if rank != 0 or can else 0)
            j += 1
    assert j == len(y)
    return keep


def safe_positions(g, a, b):
    safe = np.zeros(len(g["y"]), bool)
    for r, s, idx, ln, _ in b:
        safe[idx] = safe_mask(g["y"][idx], g["prob"][idx], ln, a.gap, r == 0)
    return safe


def safe_data(g, a, b):
    safe = safe_positions(g, a, b)
    filtered = dict(g)
    for k in ["y", "prob", "x"]:
        filtered[k] = g[k].copy()
        filtered[k][~safe] = -1 if k == "y" else 0
    return filtered, safe


def score_tpc(g, a, W):
    return float(utility(g, summarize_pred(g, a, W))["tpc"])


def visibility_run(g, a, blocks, policy, rule, avg, drop=-1, with_stats=False, advance=None):
    A = np.zeros((8, 128, 128))
    B = np.zeros((8, 128, 8))
    M = np.zeros(8)
    W = None
    if with_stats:
        ids_by_site = [[] for _ in range(8)]
        weights = np.zeros(len(g["y"]))
    obs = np.zeros(len(g["y"]), bool)
    selected = obs.copy()
    for r, s, ids, ln, order, safe, n in blocks:
        if s != drop:
            y = g["y"][ids]
            h = predict(g, ids, W, a) == y
            seen = schedule(h, ln, 4, True, True)[1]
            assert seen[safe].all()
            obs[ids] = seen
            view = order if policy == "full" else order[(safe if policy == "safe" else seen)[order]]
            pool = view[y[view] >= 0]
            assert n <= len(pool) and n >= 2
            ix, wt = stratify(
                pool,
                (seen & ~h) if rule == "live" else y != 0,
                (n + 0.1) / len(pool),
                rule,
                0.5,
            )
            assert len(ix) == n
            z = ids[ix]
            selected[z] = True
            if with_stats:
                ids_by_site[s].extend(z.tolist())
                weights[z] = wt
            u, v = stats(g, z, a, wt)
            A[s] += u
            B[s] += v
            M[s] += wt.sum()
        if s == 7:
            W = (advance or local_average)(W, A, B, M, a) if avg else solve(A.sum(0), B.sum(0), a)
    if with_stats:
        return dict(A=A, B=B, W=W, mask=selected, ids=ids_by_site, wt=weights)
    return W, obs, selected


def visibility_job(args):
    c, q, j, avg = args
    a, g, b = load(c, q, j)
    _, safe = safe_data(g, a, b)
    blocks = []
    for r, s, ids, ln, rand in b:
        order = np.random.default_rng([515, j, s + 8 * q, r, 7]).permutation(len(ids))
        n = max(2, int(safe[ids[rand]].sum()) // 4)
        blocks.append((r, s, ids, ln, order, safe[ids], n))
    scores = {}
    for policy in ("observed", "safe"):
        for rule in ("uniform", "frozen", "live"):
            w, seen, sel = visibility_run(g, a, blocks, policy, rule, avg)
            row = Counter(tpc=score_tpc(g, a, w), count=int(sel.sum()))
            for d in range(8):
                _, _, fresh = visibility_run(g, a, blocks, policy, rule, avg, d)
                changed = fresh ^ (sel & (g["site"] != d))
                lost = fresh & ~seen
                if policy == "safe":
                    assert not lost.any()
                    if rule != "live":
                        assert not changed.any()
                row.update(
                    cases=1,
                    changed=int(changed.any()),
                    missing=int(lost.any()),
                    absent=int(lost.sum()),
                )
            scores[policy + "_" + rule] = row
    assert len({x["count"] for x in scores.values()}) == 1
    return scores


def visibility_report():
    tasks = [
        (c, q, j, avg)
        for c, n, k in COHORTS
        for q in range(n)
        for j in range(k)
        for avg in (False, True)
    ]
    with ProcessPoolExecutor(JOBS) as p:
        rows = list(p.map(visibility_job, tasks))
    report = {}
    for c, n, k in COHORTS:
        for avg, m in enumerate(("Fed3R", "FedAvg")):
            d = {}
            for key in rows[0]:
                cnt = Counter()
                for t, r in zip(tasks, rows):
                    if t[0] == c and t[3] == avg:
                        cnt.update(r[key])
                cnt["tpc"] /= n * k
                d[key] = dict(cnt)
                print(c, m, key, cnt["missing"], cnt["changed"], round(cnt["tpc"], 5))
            report[c + "/" + m] = d
    dump(OUT / "matched.json", dict(report=report, tasks=tasks, rows=rows))


# Hold the Frozen training history fixed and vary only final-stage fitting.


# --- Learning budgets, local baselines and solver comparisons ---


def frozen_fit_job(task):
    a, g, orig = load(*task)
    h, _ = safe_data(g, a, orig)
    blocks = plan(h, task[2])
    ridge = simulate(g, a, blocks, "frozen")
    fed = simulate(g, a, blocks, "frozen", fedavg=True)
    for k in ("A", "B", "wt"):
        assert np.array_equal(fed[k], ridge[k])
    A, B = fed["A"], fed["B"]
    mass = np.bincount(g["site"], weights=fed["wt"], minlength=8)
    H = A.sum(0) + a.regularizer * np.eye(D)
    star = ridge["W"]
    scale = np.sum(star * (H @ star))
    base = summarize_pred(g, a, None)[1]

    def score(w):
        _, hit, calls = summarize_pred(g, a, w)
        diff = w - star
        return dict(
            gap=float(np.sum(diff * (H @ diff)) / scale),
            agreement=float(hit.mean()),
            tpc=float(len(hit) / calls.sum()),
            repaired=int((hit & ~base).sum()),
            lost=int((~hit & base).sum()),
            tokens=len(hit),
            calls=int(calls.sum()),
        )

    w = fed["W"]
    prev = a.inner
    rows = {}
    for r in (5, 25, 100, 500, 2500):
        assert r >= prev
        if r > prev:
            extra = SimpleNamespace(**vars(a))
            extra.inner = r - prev
            w = local_average(w, A, B, mass, extra)
        rows[str(r)] = score(w)
        prev = r
    # A full-batch round is affine. Solve its fixed point to separate
    # finite optimization from the effect of taking several local steps.
    total = mass.sum()
    eye = np.eye(D)
    lhs = np.zeros_like(eye)
    rhs = np.zeros_like(star)
    for i, n in enumerate(mass):
        L = eye - getattr(a, "lr", 0.04) * (A[i] / n + a.regularizer / total * eye)
        S = eye.copy()
        for _ in range(1, a.steps):
            S = eye + L @ S
        lhs += n / total * (S - L @ S)
        rhs += getattr(a, "lr", 0.04) / total * (S @ B[i])
    assert np.linalg.norm(eye - lhs, ord=2) < 1
    limit = np.linalg.solve(lhs, rhs)
    one = SimpleNamespace(**vars(a))
    one.inner = 1
    assert np.allclose(limit, local_average(limit, A, B, mass, one), atol=1e-12, rtol=0)
    rows["limit"] = score(limit)
    rows["Fed3R"] = score(star)
    return rows


def frozen_fit_report():
    tasks = [(c, q, j) for c, n, k in COHORTS for q in range(n) for j in range(k)]
    with ProcessPoolExecutor(JOBS) as pool:
        rows = list(pool.map(frozen_fit_job, tasks))
    summary = {}
    for c, n, k in COHORTS:
        cells = [r for t, r in zip(tasks, rows) if t[0] == c]
        assert len(cells) == n * k
        summary[c] = {
            name: {m: float(np.mean([v[name][m] for v in cells])) for m in cells[0][name]}
            for name in cells[0]
        }
    dump(OUT / "frozen_fit.json", dict(summary=summary, tasks=tasks, rows=rows))
    for c, table in summary.items():
        for name, v in table.items():
            print(c, name, *[round(x, 6) for x in v.values()])


# PolicyQA controls. All arms use the same guaranteed IDs and seeded priorities.


def client_control(task):
    _, _, j = task
    a, g, orig = load(*task)
    h, _ = safe_data(g, a, orig)
    blocks = plan(h, j)
    test = g["test"]
    out = {"Unadapted": score_tpc(g, a, None)}
    for name, rule in RULES.items():
        result = {}
        for avg, local, shared in (
            (False, "Local ridge", "Fed3R"),
            (True, "Local GD", "FedAvg"),
        ):
            fed = simulate(g, a, blocks, rule, fedavg=avg)
            result[shared] = score_tpc(g, a, fed["W"])
            pred = np.full(len(test), -2, dtype=int)
            for i in range(8):
                solo = simulate(g, a, blocks, rule, drop=set(range(8)) - {i}, fedavg=avg)
                assert np.all(g["site"][solo["mask"]] == i)
                mine = g["site"] == i
                assert solo["mask"].sum() == fed["mask"][mine].sum()
                if name != "Live":
                    assert np.array_equal(solo["wt"][mine], fed["wt"][mine])
                m = mine[test]
                pred[m] = predict(g, test[m], solo["W"], a)
            assert (pred >= 0).all()
            calls = schedule(pred == g["y"][test], g["evlens"], a.k, not a.no_bonus)
            result[local] = float(len(test) / calls.sum())
        out[name] = result
    return out


def client_report():
    tasks = [(c, q, j) for c, n, k in COHORTS for q in range(n) for j in range(k)]
    with ProcessPoolExecutor(JOBS) as pool:
        rows = list(pool.map(client_control, tasks))
    results = {}
    for c, n, k in COHORTS:
        cells = [v for t, v in zip(tasks, rows) if t[0] == c]
        cohort = {"Unadapted": float(np.mean([r["Unadapted"] for r in cells]))}
        for name in RULES:
            table = {
                m: np.array([r[name][m] for r in cells]).reshape(n, k).mean(1)
                for m in cells[0][name]
            }
            cohort[name] = {m: float(vals.mean()) for m, vals in table.items()}
            for shared, local in (("Fed3R", "Local ridge"), ("FedAvg", "Local GD")):
                cohort[name][shared + "_gain_by_group"] = (table[shared] - table[local]).tolist()
        results[c] = cohort
    # Pair within each group and order, then give every group one vote.
    paired = {}
    for name in RULES:
        gaps = {}
        for c, n, k in COHORTS:
            for q in range(n):
                cells = [v[name] for t, v in zip(tasks, rows) if t[:2] == (c, q)]
                assert len(cells) == k
                gaps[c[0].upper() + str(q + 1)] = float(
                    np.mean([1000 * (v["Fed3R"] - v["FedAvg"]) for v in cells])
                )
        vals = np.array(list(gaps.values()))
        paired[name] = dict(
            per_1000_calls=gaps,
            mean=float(vals.mean()),
            sd=float(vals.std(ddof=1)),
            positive=int((vals > 0).sum()),
        )
    dump(OUT / "groups.json", paired)
    dump(OUT / "clients.json", results)
    dump(OUT / "client_rows.json", dict(tasks=tasks, rows=rows))
    print(json.dumps(results, indent=2))


def grid_control(task):
    c, q, j, lr, steps = task
    a, g, orig = load(c, q, j)
    a.lr, a.steps = lr, steps
    h, _ = safe_data(g, a, orig)
    blocks = plan(h, j)
    result = {}
    for name, rule in RULES.items():
        hist = simulate(g, a, blocks, rule, fedavg=True)
        result[name] = score_tpc(g, a, hist["W"])
        if name == "Live":
            mismatches = pairs = 0
            for d in range(8):
                fixed = refit_average(g, a, blocks, hist, d, preserve=True)
                fresh = simulate(g, a, blocks, rule, drop=d, fedavg=True)["W"]
                valid = g["evsite"] != d
                mismatch = summarize_pred(g, a, fixed)[2] != summarize_pred(g, a, fresh)[2]
                mismatches += int(mismatch[valid].sum())
                pairs += int(valid.sum())
            result.update(mismatch=mismatches, pairs=pairs)
    return result


def grid_report():
    settings = list(itertools.product((0.02, 0.04, 0.08), (1, 5, 10)))
    tasks = [
        (c, q, j, lr, steps)
        for c, n, k in COHORTS
        for q in range(n)
        for j in range(k)
        for lr, steps in settings
    ]
    with ProcessPoolExecutor(JOBS) as pool:
        rows = list(pool.map(grid_control, tasks))
    data = {}
    for c, n, k in COHORTS:
        data[c] = []
        for lr, steps in settings:
            cells = [r for t, r in zip(tasks, rows) if t[0] == c and t[3:] == (lr, steps)]
            assert len(cells) == n * k
            values = {name: float(np.mean([row[name] for row in cells])) for name in RULES}
            values.update(
                lr=lr,
                steps=steps,
                mismatch=sum(v["mismatch"] for v in cells),
                pairs=sum(v["pairs"] for v in cells),
            )
            data[c].append(values)
            print(c, values, flush=True)
    dump(OUT / "grid.json", data)
    dump(OUT / "grid_rows.json", dict(tasks=tasks, rows=rows))


# Controls on the guaranteed proposal pool, assembled into the standalone release.


def pool_control(g, a, orig, safe, seed, avg, draw):
    # All candidates share a permutation BEFORE eligibility/visibility filtering.
    # The full-position arm needs scores at bonuses. Live prioritizes rejections.
    blocks = []
    for r, s, ids, ln, rand in orig:
        order = np.random.default_rng([515, seed, s + 8 * g["group"], r, 7, 701, draw]).permutation(
            len(ids)
        )
        n = max(2, int(safe[ids[rand]].sum()) // 4)
        blocks.append((r, s, ids, ln, order, safe[ids], n))
    scores = {}
    for pool in ("full", "observed", "safe"):
        for rule in ("frozen", "live"):
            w, _, selected = visibility_run(g, a, blocks, pool, rule, avg)
            assert selected.sum() == sum(t[-1] for t in blocks)
            scores[pool + "_" + rule] = score_tpc(g, a, w)
    return scores


def questions_job(task):
    cohort, group, seed = task
    a, g, orig = load(*task)
    h, safe = safe_data(g, a, orig)
    blocks = plan(h, seed)
    out = dict(task=task, pool={}, cross={}, curve={}, residual={})
    for avg, name in enumerate(("Fed3R", "FedAvg")):
        out["pool"][name] = [pool_control(g, a, orig, safe, seed, avg, draw) for draw in range(16)]
        hist = simulate(g, a, blocks, "shared.proposed", fedavg=avg)
        counts = Counter()
        curve = {str(r): Counter() for r in FINAL_ROUNDS}
        for size in range(1, 2 if avg else 8):
            for drop in itertools.combinations(range(8), size):
                ref = simulate(g, a, blocks, "shared.proposed", drop=drop, fedavg=avg)
                A, B = hist["A"].copy(), hist["B"].copy()
                A[list(drop)] = B[list(drop)] = 0
                A, B = A.sum(0), B.sum(0)
                ridge = solve(A, B, a)
                target = solve(ref["A"].sum(0), ref["B"].sum(0), a)
                if not avg:
                    assert np.array_equal(target, ref["W"])
                    da, db = A - ref["A"].sum(0), B - ref["B"].sum(0)
                    residual = db - da @ target
                    error = ridge - target
                    assert np.allclose(
                        (A + a.regularizer * np.eye(D)) @ error,
                        residual,
                        atol=1e-9,
                        rtol=1e-9,
                    )
                    values = (
                        float(np.linalg.norm(residual)),
                        float(np.linalg.norm(error)),
                    )
                    record = out["residual"].setdefault(
                        str(size),
                        dict(
                            n=0,
                            different=0,
                            min_residual=values[0],
                            min_distance=values[1],
                        ),
                    )
                    record["n"] += 1
                    record["different"] += int(min(values) > 1e-9)
                    for k, v in zip(("min_residual", "min_distance"), values):
                        record[k] = min(record[k], v)
                if size != 1:
                    continue
                d = drop[0]
                valid = g["evsite"] != d
                fixed = refit_average(g, a, blocks, hist, d, preserve=True)
                fresh = refit_average(g, a, blocks, ref, d, preserve=True)
                counts["pairs"] += int(valid.sum())
                for fit, x, y in (("Fed3R", ridge, target), ("FedAvg", fixed, fresh)):
                    calls = summarize_pred(g, a, x)[2] != summarize_pred(g, a, y)[2]
                    counts[fit] += int(calls[valid].sum())
                if avg:
                    assert np.array_equal(fresh, ref["W"])
                    left = continue_fit(g, a, hist, d, fixed)
                    right = continue_fit(g, a, ref, d, fresh)
                    for r, (x, u, _), (y, v, _) in zip(FINAL_ROUNDS, left, right):
                        curve[str(r)].update(mismatch=int((x != y).sum()), gap=u + v, fits=2)
        out["cross"][name] = counts
        if avg:
            assert curve["5"]["mismatch"] == counts[name]
            out["curve"] = curve
    dump(OUT / "questions" / f"{cohort}_{group}_{seed}.json", out)
    return out


def questions_report():
    tasks = [(c, q, j) for c, n, k in COHORTS for q in range(n) for j in range(k)]
    with ProcessPoolExecutor(JOBS) as pool:
        rows = list(pool.map(questions_job, tasks))
    results = {}
    for c, n, k in COHORTS:
        cells = [v for v in rows if v["task"][0] == c]
        cross, scores, curves = {}, {}, {}
        for name in ("Fed3R", "FedAvg"):
            cross[name] = {
                s: sum(v["cross"][name][s] for v in cells) for s in ("Fed3R", "FedAvg", "pairs")
            }
            scores[name] = {}
            per_seed = {
                s: np.mean([[draw[s] for draw in v["pool"][name]] for v in cells], axis=0)
                for s in cells[0]["pool"][name][0]
            }
            for rule in ("frozen", "live"):
                row = {
                    p: float(per_seed[p + "_" + rule].mean()) for p in ("full", "observed", "safe")
                }
                delta = 1000 * (per_seed["safe_" + rule] - per_seed["full_" + rule])
                row.update(
                    delta=float(delta.mean()),
                    low=float(delta.min()),
                    high=float(delta.max()),
                )
                scores[name][rule] = row
        for r in cells[0]["curve"]:
            stats_r = [v["curve"][r] for v in cells]
            curves[r] = dict(
                mismatch=sum(v["mismatch"] for v in stats_r),
                gap=sum(v["gap"] for v in stats_r) / sum(v["fits"] for v in stats_r),
            )
        tests = [t for v in cells for t in v["residual"].values()]
        assert sum(t["n"] for t in tests) == n * k * 254
        results[c] = dict(
            cross=cross,
            pool=scores,
            curve=curves,
            residual={
                s: fn(t[s] for t in tests)
                for s, fn in (
                    ("n", sum),
                    ("different", sum),
                    ("min_residual", min),
                    ("min_distance", min),
                )
            },
        )
    dump(OUT / "questions.json", results)
    print(json.dumps(results, indent=2))


# --- Figure 2. Collector and fitter interactions ---


def figure2_main():
    """Regenerate Figure 2 from both measured studies, without running training."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    parser = argparse.ArgumentParser(description=figure2_main.__doc__)
    parser.add_argument("--questions", type=Path, default=Path("comparison/questions.json"))
    parser.add_argument("--cross", type=Path, default=Path("study/cross.json"))
    parser.add_argument("--out", type=Path, default=Path("comparison"))
    args = parser.parse_args(sys.argv[2:])
    results = json.loads(args.questions.read_text())
    cross = json.loads(args.cross.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("FLED_FONT_DIR"):
        for path in font_manager.findSystemFonts(fontpaths=[os.environ["FLED_FONT_DIR"]]):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral"],
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#56616B",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.labelpad": 2,
            "pdf.fonttype": 42,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
        }
    )
    # Dimensions in PDF points. Both heatmaps use equal cell sizes and a shared scale.
    ink = "#152A3D"
    plt.rcParams.update(
        {
            "text.color": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "axes.labelcolor": ink,
        }
    )

    def canvas(w, h):
        fig = plt.figure(figsize=(w / 72, h / 72))

        def axes(x, y, width, height):
            return fig.add_axes([x / w, y / h, width / w, height / h])

        return fig, axes

    def save(fig, key):
        fig.savefig(args.out / ("optimizer_" + key + ".pdf"), metadata={"CreationDate": None})
        plt.close(fig)

    palette = LinearSegmentedColormap.from_list(
        "disagreement",
        ["#f4f8fc", "#cee5f2", "#8bc3de", "#438dbb", "#225e95", "#12345f"],
    )
    norm = Normalize(1, 4.2)
    methods = ("FedAvg", "FedProx", "FedAvgM", "FedAdam", "Fed3R")
    names = ("Avg", "Prox", "AvgM", "Adam", "3R")
    for j, model in enumerate(("4B", "32B")):
        data = np.array(
            [[cross[model][collector][fit] for fit in methods] for collector in methods]
        )
        assert np.isfinite(data).all() and norm.vmin <= data.min() <= data.max() <= norm.vmax
        left = 47 if j == 0 else 1
        fig, axes = canvas(left + 121, 111)
        ax = axes(left, 24, 120, 86)
        ax.pcolormesh(
            np.arange(6),
            np.arange(6),
            data,
            cmap=palette,
            norm=norm,
            edgecolors="white",
            linewidth=0.65,
        )
        ax.set(xlim=(0, 5), ylim=(5, 0))
        ax.set_xticks(np.arange(5) + 0.5, names, fontsize=8.1)
        ax.set_yticks(np.arange(5) + 0.5, methods if j == 0 else [], fontsize=8.1)
        ax.tick_params(axis="both", length=0, pad=2)
        ax.set_xlabel("Fitting algorithm", fontsize=8.7, labelpad=1.7)
        if j == 0:
            ax.set_ylabel("Collector", fontsize=8.7, labelpad=2)
        for spine in ax.spines.values():
            spine.set_visible(False)
        for (r, c), value in np.ndenumerate(data):
            rgb = np.array(palette(norm(value))[:3])
            luminosity = (((rgb + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722])
            ax.text(
                c + 0.5,
                r + 0.5,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=8.7,
                color="white" if luminosity < 0.19 else "#041522",
            )
        save(fig, "heat_" + model)

    styles = [
        dict(color="#216FC0", marker="o", ls="-"),
        dict(color="#D83A35", marker="s", ls="--"),
    ]
    fig, axes = canvas(432, 19)
    fig.text(46 / 432, 0.54, "Call disagreement (%)", fontsize=8.8, va="center")
    bar = axes(136, 10, 145, 6)
    bar.pcolormesh(
        np.linspace(1, 4.2, 161),
        [0, 1],
        np.linspace(1, 4.2, 160)[None, :],
        norm=norm,
        cmap=palette,
        edgecolors="face",
        linewidth=0.25,
    )
    bar.set_xticks([1, 2, 3, 4], ["1", "2", "3", "4"], fontsize=7.8)
    bar.tick_params(length=0, pad=1)
    bar.set_yticks([])
    for spine in bar.spines.values():
        spine.set_visible(False)
    handles = [
        Line2D([], [], lw=1.25, ms=3.5, label=label, **style)
        for label, style in zip(("Main sites", "Replication sites"), styles)
    ]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.847, 0.54),
        ncol=2,
        frameon=False,
        borderpad=0,
        handlelength=1.45,
        columnspacing=0.95,
        handletextpad=0.4,
        fontsize=8.3,
    )
    save(fig, "legend")

    fig, axes = canvas(130, 111)
    ax = axes(22, 24, 105, 85)
    ax.grid(axis="y", color="#d6dfe8", lw=0.5)
    ax.set_ylim(0, 3.5)
    ax.set_yticks([0, 1, 2, 3], ["0", "1", "2", "3"], fontsize=8)
    ax.set_ylabel("Disagreement (%)", fontsize=8.7)
    ax.set_xlabel("Final FedAvg rounds", fontsize=8.7, labelpad=1.7)
    ax.set_xticks(range(4), [str(r) for r in FINAL_ROUNDS], fontsize=8.1)
    ax.tick_params(axis="x", length=0, pad=2)
    ax.set_xlim(-0.24, 3.24)
    for cohort, style in zip(("main", "replication"), styles):
        row = results[cohort]
        y = [
            100 * row["curve"][str(r)]["mismatch"] / row["cross"]["FedAvg"]["pairs"]
            for r in FINAL_ROUNDS
        ]
        ax.plot(range(len(y)), y, lw=1.35, ms=3.8, **style)
    save(fig, "rounds")


RULES = {"Uniform": "uniform", "Frozen": "frozen", "Live": "shared.proposed"}
SETS = [(c, n, k) for c, n, k in COHORTS] + [("4B", 8, 3), ("32B", 8, 3)]


def read(c, q, j):
    if c in ("4B", "32B"):
        module.ROOT = TOPICS
        a = protocol(ROOT)
        a.target = c
        a.form = "topic"
        a.limit = 128
        g = load_group(a, q)
        return a, g, plan(g, j)
    return load(c, q, j)


# --- Removal against fresh retraining ---


def fixed_head(history, drop, a):
    A = history["A"].copy()
    B = history["B"].copy()
    A[list(drop)] = 0
    B[list(drop)] = 0
    return solve(A.sum(0), B.sum(0), a)


def job(task):
    c, q, j, avg = task
    dest = OUT / "fixed" / f"{c}_{q}_{j}_{int(avg)}.json"
    if dest.exists():
        return dest.name
    a, g, orig = read(c, q, j)
    dump(dest, compare_arms(task, a, g, orig))
    return dest.name


def compare_arms(task, a, g, orig):
    c, q, j, avg = task
    h, safe = safe_data(g, a, orig)
    b = plan(h, j)
    # Same priorities, eligibility and quotas across all three policies.
    keep, mutable, _ = retention_plan(h, a, b)
    pk = [pack_client(h, s, b, keep, mutable) for s in range(8)]
    common = dict(
        eligible=sum(len(t[4]) for t in orig),
        pool=sum(len(t[4]) for t in b),
        stored=int(keep.sum()),
        archive=sum(map(len, pk)),
    )
    exhaustive = not avg and c in ("main", "replication")
    drops = list(
        itertools.chain.from_iterable(
            itertools.combinations(range(8), n) for n in range(1, 8 if exhaustive else 2)
        )
    )
    if c == "multi":
        drops = [drop for size in range(2, 8) for drop in itertools.combinations(range(8), size)]
    flat = [np.concatenate([t[2] for t in b if t[1] == s]) for s in range(8)]
    results = {}
    for name, rule in RULES.items():
        tr = []
        # Full features for scheduling, guaranteed candidate IDs for training.
        hist = simulate(g, a, b, rule, fedavg=avg, trace=tr)
        counts = Counter()
        for r, s, ids, lens, rand in b:
            hit = predict(g, ids, tr[r - 1] if r else None, a) == g["y"][ids]
            obs = schedule(hit, lens, 4, True, True)[1]
            assert obs[safe[ids]].all()
            sel = hist["mask"][ids]
            assert sel.sum() == max(2, len(rand) // 4)
            counts.update(
                errors=int((~hit[rand]).sum()),
                captured=int((sel & ~hit).sum()),
                all_rejected=int((obs & ~hit & (g["y"][ids] >= 0)).sum()),
            )
        counts.update(selected=int(hist["mask"].sum()))
        if name == "Live":
            assert not (hist["mask"] & ~keep).any()
        before = summarize_pred(g, a, hist["W"])
        counts.update(tokens=len(g["test"]), calls=int(before[2].sum()))
        emax = 0.0
        for drop in drops:
            ref = simulate(g, a, b, rule, drop=drop, fedavg=avg)
            surv = [s for s in range(8) if s not in drop]
            order = np.concatenate([flat[s] for s in surv])
            changed = not np.array_equal(hist["wt"][order], ref["wt"][order])
            counts.update(changed=int(changed))
            if name == "Live":
                ordered = [[] for _ in range(8)]
                w, wt, _ = replay_bytes(
                    [x if i in surv else None for i, x in enumerate(pk)],
                    j,
                    q,
                    drop,
                    a,
                    fedavg=avg,
                    ordered=ordered,
                )
                # Replay indexes client-major packets. Map back to the original
                # position IDs only after the fit, preserving stage and draw order.
                for client in surv:
                    assert len(ordered[client]) == 8
                    assert np.array_equal(
                        order[np.concatenate(ordered[client])], ref["ids"][client]
                    )
                assert np.array_equal(wt, ref["wt"][order])
            else:
                assert not changed
                assert all(hist["ids"][i] == ref["ids"][i] for i in surv)
                if avg:
                    w = refit_average(g, a, b, hist, drop, preserve=True)
                else:
                    w = fixed_head(hist, drop, a)
                    # Direct subtraction in FP64 can differ from a new sum in the last bits.
                    u = hist["A"]
                    v = hist["B"]
                    sub = solve(
                        u.sum(0) - u[list(drop)].sum(0),
                        v.sum(0) - v[list(drop)].sum(0),
                        a,
                    )
                    emax = max(emax, float(np.abs(sub - ref["W"]).max()))
                    assert np.allclose(sub, ref["W"], atol=1e-10, rtol=0)
            assert np.array_equal(w, ref["W"])
            counts.update(exact=1, ordered_exact=1)
            if c == "multi" and name == "Live":
                fixed = (
                    refit_average(g, a, b, hist, drop, preserve=True)
                    if avg
                    else fixed_head(hist, drop, a)
                )
                counts.update(stale_exact=int(np.array_equal(fixed, w)))
            if len(drop) == 1:
                d = drop[0]
                fixed = (
                    refit_average(g, a, b, hist, d, preserve=True)
                    if avg
                    else fixed_head(hist, drop, a)
                )
                pred = summarize_pred(g, a, w)[2]
                valid = g["evsite"] != d
                counts.update(
                    single=1,
                    single_changed=int(changed),
                    fixed_head_diff=int(not np.array_equal(fixed, w)),
                    missing=int((ref["mask"][order] & ~hist["mask"][order]).any()),
                    diff=int(((summarize_pred(g, a, fixed)[2] != pred) & valid).sum()),
                    pairs=int(valid.sum()),
                    after_calls=int(pred[valid].sum()),
                    after_tokens=int(g["evlens"][valid].sum()),
                )
        results[name] = dict(counts, sub_error=emax)
    assert len({v["selected"] for v in results.values()}) == 1
    return dict(task=task, common=common, arms=results)


def fit_comparison():
    tasks = [
        (c, q, j, avg)
        for c, n, k in SETS
        for q in range(n)
        for j in range(k)
        for avg in (False, True)
    ]
    with ProcessPoolExecutor(JOBS) as pool:
        futures = [pool.submit(job, t) for t in tasks]

        for i, f in enumerate(as_completed(futures)):
            print(i + 1, f.result(), flush=True)


def common_errors(task):
    c, q, j, avg = task
    a, g, orig = read(c, q, j)
    h, _ = safe_data(g, a, orig)
    b = plan(h, j)
    out = {}
    for name, rule in RULES.items():
        trace = []
        res = simulate(g, a, b, rule, fedavg=avg, trace=trace)
        if name == "Live":
            errors = np.zeros(len(g["y"]), bool)
            for r, s, ids, ln, rand in b:
                ix = ids[rand]
                errors[ix] = predict(g, ix, trace[r - 1] if r else None, a) != g["y"][ix]
            novel = errors & (g["y"] == 0)
        out[name] = res["mask"]
    return dict(
        n=int(errors.sum()),
        novel=int(novel.sum()),
        captured={k: int((m & errors).sum()) for k, m in out.items()},
        novel_captured={k: int((m & novel).sum()) for k, m in out.items()},
    )


def report():
    files = sorted((OUT / "fixed").glob("*.json"))
    rows = [json.loads(f.read_text()) for f in files]
    assert len(rows) == sum(n * k * 2 for c, n, k in SETS)
    with ProcessPoolExecutor(JOBS) as p:
        for row, v in zip(rows, p.map(common_errors, [r["task"] for r in rows])):
            assert v["captured"]["Live"] == row["arms"]["Live"]["captured"]
            row["shared"] = v
    report = {}
    for c, n, k in SETS:
        for avg, algo in enumerate(("Fed3R", "FedAvg")):
            rr = [r for r in rows if r["task"][0] == c and r["task"][3] == avg]
            assert len(rr) == n * k
            base = {z: sum(r["common"][z] for r in rr) for z in rr[0]["common"]}
            out = dict(common=base, groups=n, seeds=k)
            for name in RULES:
                items = [r["arms"][name] for r in rr]
                cnt = {z: sum(v[z] for v in items) for z in items[0]}
                cnt["sub_error"] = max(v["sub_error"] for v in items)
                shared = {z: sum(r["shared"][z] for r in rr) for z in ("n", "novel")}
                shared.update(
                    {
                        z: sum(r["shared"][z][name] for r in rr)
                        for z in ("captured", "novel_captured")
                    }
                )
                cnt["shared"] = shared
                for st, tag in (("", "pre"), ("after_", "post")):

                    def tpc(r, arm, st=st):
                        v = r["arms"][arm]
                        return v[st + "tokens"] / v[st + "calls"]

                    vals = [[tpc(r, name), tpc(r, "Live")] for r in rr]
                    cnt[tag] = float(np.mean(vals, 0)[0])
                    diff = np.array(
                        [
                            np.mean(
                                [tpc(r, "Live") - tpc(r, name) for r in rr if r["task"][1] == q]
                            )
                            for q in range(n)
                        ]
                    )
                    cnt[tag + "_live_minus_arm"] = diff.tolist()
                out[name] = cnt
                print(
                    c,
                    algo,
                    name,
                    round(cnt["pre"], 5),
                    round(cnt["post"], 5),
                    cnt["exact"],
                    cnt["single_changed"],
                    cnt["diff"],
                    cnt["pairs"],
                    round(100 * shared["captured"] / shared["n"], 2),
                    round(100 * shared["novel_captured"] / shared["novel"], 2),
                )
            report[c + "/" + algo] = out
    dump((OUT / "fixed.json"), report)
    dump(OUT / "paired_rows.json", rows)


def trial(t):
    c, q, j = t
    a, g, orig = read(c, q, j)
    h, _ = safe_data(g, a, orig)
    b = plan(h, j)
    result = []
    for seed in range(16):
        blocks = [
            (
                r,
                s,
                ids,
                ln,
                np.random.default_rng([515, j, s + 8 * q, r, 7, 999, seed]).permutation(
                    np.sort(rand)
                ),
            )
            for r, s, ids, ln, rand in b
        ]
        row = []
        for avg in (False, True):
            vals = []
            for rule in RULES.values():
                run = simulate(g, a, blocks, rule, fedavg=avg)
                vals.append(len(g["test"]) / summarize_pred(g, a, run["W"])[2].sum())
            row.append(vals)
        result.append(row)
    return result


def seed_report():
    tasks = [(c, q, j) for c, n, k in SETS for q in range(n) for j in range(k)]
    with ProcessPoolExecutor(JOBS) as p:
        results = list(p.map(trial, tasks))
    dump(OUT / "sensitivity_rows.json", dict(tasks=tasks, results=results))
    report = {}
    for c, n, k in SETS:
        arr = np.array([v for t, v in zip(tasks, results) if t[0] == c]).reshape(n, k, 16, 2, 3)
        for i, algo in enumerate(("Fed3R", "FedAvg")):
            # Average within each federation first. The seed range describes MC variation.
            z = arr[:, :, :, i, :].mean(1)
            row = dict(tpc=z.mean((0, 1)).tolist())
            for b, name in enumerate(("Uniform", "Frozen")):
                d = z[:, :, 2] - z[:, :, b]
                per_seed = d.mean(0)
                row[name] = dict(
                    mean=float(d.mean()),
                    low=float(per_seed.min()),
                    high=float(per_seed.max()),
                    positive_seeds=int((per_seed > 0).sum()),
                    by_group=d.mean(1).tolist(),
                )
            report[c + "/" + algo] = row
            print(c, algo, row["tpc"], row["Frozen"], flush=True)
    dump((OUT / "sensitivity.json"), report)


def pack(a, b):
    stream = io.BytesIO()
    np.savez(stream, A=a, B=b)
    return stream.getvalue()


def unpack(p):
    with np.load(io.BytesIO(p), allow_pickle=False) as z:
        return z["A"], z["B"]


def run(c, q):
    a, g, o = read(c, q, 0)
    h, _ = safe_data(g, a, o)
    b = plan(h, 0)
    result = {}
    states = {}
    archive = {}

    def build(name):
        if name == "Live":
            save, m, _ = retention_plan(h, a, b)
            return [pack_client(h, i, b, save, m) for i in range(8)]
        return [pack(u, v) for u, v in zip(states[name]["A"], states[name]["B"])]

    for name, rule in RULES.items():
        states[name] = simulate(g, a, b, rule)
        archive[name] = build(name)
        result[name] = dict(nbytes=sum(map(len, archive[name])), per_drop_ms=[], ready_ms=[])

    def remove(name, d, p):
        if name == "Live":
            return replay_bytes(p, 0, q, d, a)[0]
        A = np.zeros((8, 128, 128))
        B = np.zeros((8, 128, 8))
        for s, data in enumerate(p):
            if s != d:
                A[s], B[s] = unpack(data)
        return solve(A.sum(0), B.sum(0), a)

    rng = np.random.default_rng([515, q])
    ready = {k: [] for k in RULES}
    for i in range(8):
        for name in rng.permutation(list(RULES)):
            t = perf_counter_ns()
            p = build(name)
            ms = (perf_counter_ns() - t) / 1e6
            assert p == archive[name]
            if i:
                ready[name].append(ms)
    for name in RULES:
        result[name]["ready_ms"] = float(np.median(ready[name]))
    for d in range(8):
        packets = {
            k: [None if i == d else v for i, v in enumerate(ar)] for k, ar in archive.items()
        }
        ref = {k: simulate(g, a, b, v, drop=d)["W"] for k, v in RULES.items()}
        times = {k: [] for k in RULES}
        for i in range(10):
            for name in rng.permutation(list(RULES)):
                t = perf_counter_ns()
                w = remove(name, d, packets[name])
                ms = (perf_counter_ns() - t) / 1e6
                assert np.array_equal(w, ref[name])
                if i:
                    times[name].append(ms)
        for name in RULES:
            result[name]["per_drop_ms"].append(float(np.median(times[name])))
    return result


def cost_report():
    rows = [run(c, q) for c, n, k in COHORTS for q in range(n)]
    summary = {
        k: dict(
            bytes_per_group=float(np.mean([v[k]["nbytes"] for v in rows])),
            ms_group=float(np.median([v[k]["ready_ms"] for v in rows])),
            ms_remove=float(np.median([t for v in rows for t in v[k]["per_drop_ms"]])),
        )
        for k in RULES
    }
    print(summary)
    dump((OUT / "cost.json"), dict(summary=summary, groups=rows))


# --- Autoregressive verification and native generation ---


def live_copy(ctx, top, lp, ent):
    occ, ps, seq, vocab = ctx
    hits = np.zeros((C, 4))
    j = len(seq)
    for k, v in enumerate(top.tolist()):
        locs = occ.get(v, [])
        hits[k, 0] = min(len(locs), 4) * 0.25
        hits[k, 1] = v in seq
        for idx in locs:
            if seq and idx and seq[-1] == ps[idx - 1]:
                hits[k, 2] = 1
                if j > 1 and idx > 1 and seq[-2] == ps[idx - 2]:
                    hits[k, 3] = 1
                    break
    prior = np.exp(lp)
    gap = np.minimum(3, (lp[0] - lp[1:8]) / 5)
    misc = [j == 0, j == 1, j == 2, j < 5, np.log1p(j) / 4, 1 / (j + 1)]
    return np.r_[
        1.0,
        prior,
        gap,
        np.float32(ent) / np.float32(3.0),
        misc,
        hits.ravel(),
        top[0] == vocab,
        top[1] == vocab,
        prior[0] ** 2,
    ][None, :].astype(float)


def step(draft, hidden, ctx, head, a):
    logits = draft.lm_head(hidden).float()
    v, t = logits.topk(16, dim=1)
    order = t.argsort(dim=1)
    order = order.gather(1, v.gather(1, order).argsort(dim=1, descending=True, stable=True))
    top = t.gather(1, order)[0, :8].cpu().numpy()
    lse = logits.logsumexp(1, keepdim=True)
    lp = (v.gather(1, order) - lse)[0, :8].cpu().numpy()
    ent = (lse - (logits.softmax(1) * logits).sum(1, keepdim=True)).item()
    x = live_copy(ctx, top, lp, ent)
    p = np.exp(lp.astype(float) - float(lp[0]))
    p /= p.sum()
    j = prediction(x, p[None, :], head, a)[0]
    return int(top[j]), (x[0], p, top)


def decode(models, prompt, a, w, mode="log", initial=False, split=False, aligned=False):
    _, draft, target = models
    eos = set(np.atleast_1d(target.generation_config.eos_token_id).tolist())
    occ = defaultdict(list)
    for i, v in enumerate(prompt):
        occ[v].append(i)
    dc = DynamicCache(config=draft.config)
    tc = DynamicCache(config=target.config)
    y = []
    rows = []
    draft_calls = target_calls = bonus = catchup = 0
    while len(y) < a.limit:
        prefix = prompt + y
        prop = []
        dbg = []
        for _ in range(min(a.k, a.limit - len(y))):
            uncached = (prefix + prop)[dc.get_seq_length() :]
            assert len(uncached) in (1, 2) or not y and not prop
            tokens = torch.tensor([uncached], device="cuda")
            if split and len(uncached) == 2 and y and not prop:
                assert mode in ("log", "base")
                draft.model(input_ids=tokens[:, :1], past_key_values=dc, use_cache=True)
                draft_calls += 1
                tokens = tokens[:, 1:]
            h = draft.model(input_ids=tokens, past_key_values=dc, use_cache=True).last_hidden_state
            draft_calls += 1
            if len(uncached) == 2 and y and not prop:
                assert rows[-1] is None
                catchup += 1
                if mode == "extra":
                    _, rows[-1] = step(
                        draft, h[:, -2, :], (occ, prompt, y[:-1], a.dictionary), w, a
                    )
            v, row = step(draft, h[:, -1, :], (occ, prompt, y + prop, a.dictionary), w, a)
            prop.append(v)
            dbg.append(row if mode != "base" else True)
            if v in eos:
                break
        if aligned:
            # Work on the same absolute blocks regardless of acceptance history.
            # The last prompt token predicts answer position zero.
            assert len(prompt) >= 2
            base = len(prompt) - 1
            width = a.k + 1
            if not y:
                target(
                    input_ids=torch.tensor([prompt[:-1]], device="cuda"),
                    past_key_values=tc,
                    use_cache=True,
                    logits_to_keep=1,
                )
                target_calls += 1
            begin = base + (len(y) // width) * width
            tc.crop(begin)
            assert tc.get_seq_length() == begin
            verify = []
            stream = prefix + prop
            while begin < len(stream):
                block = stream[begin : begin + width]
                padded = block + [0] * (width - len(block))
                scores = target(
                    input_ids=torch.tensor([padded], device="cuda"),
                    past_key_values=tc,
                    use_cache=True,
                    logits_to_keep=width,
                ).logits[0]
                target_calls += 1
                offset = max(0, len(prefix) - 1 - begin)
                verify.extend(scores[offset : len(block)].argmax(-1).tolist())
                if any(v != t or t in eos for v, t in zip(prop, verify)):
                    break
                begin += width
        else:
            fresh = (prefix + prop)[tc.get_seq_length() :]
            assert len(fresh) >= len(prop) + 1
            target_ids = torch.tensor([fresh], device="cuda")
            verify = (
                target(
                    input_ids=target_ids,
                    past_key_values=tc,
                    use_cache=True,
                    logits_to_keep=len(prop) + 1,
                )
                .logits[0]
                .argmax(-1)
                .tolist()
            )
            target_calls += 1
        for j, v in enumerate(prop):
            y.append(verify[j])
            rows.append(dbg[j])
            if v != verify[j] or verify[j] in eos:
                break
        else:
            if len(y) < a.limit:
                y.append(verify[-1])
                rows.append(None)
                bonus += 1
        if y[-1] in eos or len(y) == a.limit:
            break
        # Keep only the verified prefix. After a full block, draft lacks
        # both the last proposal and the bonus. Consume them together.
        size = len(prompt) + len(y) - 1
        dc.crop(size)
        tc.crop(size)
        assert tc.get_seq_length() == size
        assert size - dc.get_seq_length() in (0, 1)
    assert len(rows) == len(y) and bonus == catchup + int(rows[-1] is None)
    meta = dict(calls=target_calls, draft_calls=draft_calls, bonus=bonus, catchup=catchup)
    if mode == "base":
        return y, meta, None
    n = len(y)
    ranks = np.full(n, -9, dtype=np.int64)
    p = np.full((n, 8), np.nan)
    x = np.full((n, 128), np.nan)
    for i, row in enumerate(rows):
        if row is None:
            continue
        x[i], p[i], top = row
        hit = np.flatnonzero(top == y[i])
        ranks[i] = hit[0] if len(hit) else -1
    safe = safe_mask(ranks, p, [n], a.gap, initial)
    assert (ranks[safe] != -9).all()
    meta.update(safe=int(safe.sum()), observed=int((ranks != -9).sum()))
    if mode == "extra":
        assert (ranks[:-1] != -9).all()
    return (
        y,
        meta,
        dict(
            y=np.where(safe, ranks, -1),
            x=np.where(safe[:, None], x, 0),
            prob=np.where(safe[:, None], p, 0),
            safe=safe,
            rank=ranks,
        ),
    )


def make_block(rows, r, s, seed=0, group=0):
    lens = np.array([len(row["y"]) for row in rows])
    g = {k: np.concatenate([row[k] for row in rows]) for k in ("x", "prob", "y")}
    g["test"] = np.array([], int)
    pool = np.flatnonzero(g["y"] >= 0)
    rand = np.random.default_rng([515, seed, s + 8 * group, r, 7]).permutation(pool)
    return g, (r, s, np.arange(len(g["y"])), lens, rand)


def compress(g, b, a):
    save, m, _ = retention_plan(g, a, [b])
    keep = np.flatnonzero(save)
    return dict(
        flags=np.packbits(np.stack([g["y"] >= 0, g["y"] == 0, m, save]), axis=1),
        x=g["x"][keep],
        p=g["prob"][keep],
        y=g["y"][keep].astype("uint8"),
        lengths=b[3].astype("uint8"),
    )


def sample(g, b, a, w):
    _, _, ids, ln, rand = b
    hit = predict(g, ids, w, a) == g["y"]
    obs = schedule(hit, ln, 4, True, True)[1]
    assert obs[rand].all()
    take, wt = stratify(rand, (~hit) & obs, a.frac, "live", a.share)
    ledger = np.zeros(len(ids))
    ledger[take] = wt
    return (*stats(g, take, a, wt), ledger)


def setup(cohort):
    module.ROOT = POLICY / ("" if cohort == "main" else cohort)
    a = protocol(ROOT)
    a.dictionary = common_tokens(a)
    return a


def prompts(site):
    with np.load(ROOT / "4B_qa" / f"{site:02}.npz") as data:
        return [x.tolist() for x in np.split(data["prompt_ids"], data["prompt_len"].cumsum()[:-1])]


def train(rank):
    cohort = "main" if rank < 2 else "replication"
    drop = rank % 2 == 1
    dest = OUT / "native" / cohort / ("clean" if drop else "all")
    dest.mkdir(parents=True, exist_ok=True)
    a = setup(cohort)
    models = llms("4B", torch.bfloat16)
    A = np.zeros((8, 128, 128))
    B = np.zeros((8, 128, 8))
    w = None
    start = time.time()
    with torch.inference_mode():
        for r in range(8):
            for s in range(int(drop), 8):
                ps = prompts(s)
                ids = np.random.default_rng([515, 0, s]).permutation(64).reshape(8, 8)[r]
                rows = []
                for idx in ids:
                    path = dest / f"{s}_{idx}.npz"
                    if not path.exists():
                        y, meta, features = decode(models, ps[idx], a, w, initial=r == 0)
                        save(
                            path,
                            **features,
                            output=np.array(y),
                            **{"n_" + k: v for k, v in meta.items()},
                        )
                    with np.load(path) as z:
                        rows.append({k: z[k] for k in ("x", "y", "prob")})
                g, b = make_block(rows, r, s)
                u, v, ledger = sample(g, b, a, w)
                A[s] += u
                B[s] += v
                pkt = compress(g, b, a)
                assert len(pkt["y"]) >= int((ledger > 0).sum())
                print(rank, r, s, round(time.time() - start, 1), flush=True)
            w = solve(A.sum(0), B.sum(0), a)
            save(dest / f"head{r}.npz", w=w)


def collect(folder, skip):
    blocks = []
    ys = []
    xs = []
    ps = []
    offset = 0
    lens = np.zeros((8, 80), int)
    for r in range(8):
        for s in range(skip, 8):
            rows = []
            ids = np.random.default_rng([515, 0, s]).permutation(64).reshape(8, 8)[r]
            for idx in ids:
                with np.load(folder / f"{s}_{idx}.npz") as z:
                    rows.append({k: z[k] for k in ("x", "y", "prob")})
                    lens[s, idx] = len(z["y"])
            g, b = make_block(rows, r, s)
            blocks.append((r, s, b[2] + offset, b[3], b[4]))
            ys.append(g["y"])
            xs.append(g["x"])
            ps.append(g["prob"])
            offset += len(g["y"])
    return dict(
        y=np.concatenate(ys), x=np.vstack(xs), prob=np.vstack(ps), L=lens, test=np.array([], int)
    ), blocks


def design_train(rank):
    cohort = "main" if rank < 2 else "replication"
    condition = "clean" if rank % 2 else "all"
    start = time.time()
    a = setup(cohort)
    models = llms("4B", torch.bfloat16)
    with torch.inference_mode():
        for rule in ("frozen", "uniform"):
            dest = OUT / rule / cohort / condition
            dest.mkdir(parents=True, exist_ok=True)
            A = np.zeros((8, 128, 128))
            B = np.zeros((8, 128, 8))
            w = None
            for r in range(8):
                for s in range(rank % 2, 8):
                    ps = prompts(s)
                    rows = []
                    for idx in np.random.default_rng([515, 0, s]).permutation(64).reshape(8, 8)[r]:
                        path = dest / f"{s}_{idx}.npz"
                        if not path.exists():
                            if r == 0:
                                # Before the first update there is no model difference.
                                original = OUT / "native" / cohort / condition / path.name
                                path.symlink_to(original.resolve())
                            else:
                                y, meta, features = decode(models, ps[idx], a, w)
                                save(
                                    path,
                                    **features,
                                    output=np.array(y),
                                    **{"n_" + k: v for k, v in meta.items()},
                                )
                        with np.load(path) as z:
                            rows.append({k: z[k] for k in ("x", "y", "prob")})
                    g, b = make_block(rows, r, s)
                    take, wt = stratify(b[4], g["y"] != 0, a.frac, rule, a.share)
                    u, v = stats(g, take, a, wt)
                    A[s] += u
                    B[s] += v
                    print(rule, r, s, round(time.time() - start, 1), flush=True)
                w = solve(A.sum(0), B.sum(0), a)
                save(dest / f"head{r}.npz", w=w)
                if r == 0 and rule == "frozen":
                    with np.load(OUT / "native" / cohort / condition / "head0.npz") as z:
                        assert np.array_equal(w, z["w"])


def audit(cohort, name):
    a = setup(cohort)
    base = (OUT / "native" if name == "Live" else OUT / name.lower()) / cohort
    rule = RULES[name]
    g, b = collect(base / "all", 0)
    cg, cb = collect(base / "clean", 1)
    padded = [v for r in range(8) for v in [(r, 0, None, None, None)] + cb[7 * r : 7 * r + 7]]

    def fit(folder, g, b, drop):
        tr = []
        res = simulate(g, a, b, rule, drop=drop, trace=tr)
        for r, h in enumerate(tr):
            with np.load(base / folder / f"head{r}.npz") as z:
                assert np.array_equal(z["w"], h)
        return res

    hist = fit("all", g, b, -1)
    fresh = fit("clean", cg, padded, 0)
    ref = simulate(g, a, b, rule, drop=0)
    order = np.concatenate([v[2] for v in sorted(b, key=lambda x: (x[1], x[0])) if v[1]])
    if name == "Live":
        keep, m, _ = retention_plan(g, a, b)
        pk = [None] + [pack_client(g, s, b, keep, m) for s in range(1, 8)]
        w, wt, _ = replay_bytes(pk, 0, 0, 0, a)
    else:
        w = fixed_head(hist, (0,), a)
        wt = hist["wt"][order]
    assert np.array_equal(w, ref["W"]) and np.array_equal(wt, ref["wt"][order])
    counts = Counter()
    for s in range(1, 8):
        for j in range(64):
            file = f"{s}_{j}.npz"
            with np.load(base / "all" / file) as u, np.load(base / "clean" / file) as v:
                eq = np.array_equal(u["output"], v["output"])
                mask = np.array_equal(u["y"] >= 0, v["y"] >= 0)
                diff = any(not np.array_equal(u[k], v[k]) for k in ("x", "prob", "y"))
                counts.update(
                    n=1,
                    output_diff=int(not eq),
                    feature_diff=int(diff),
                    pool_diff=int(not mask),
                    same_output_feature_diff=int(eq and diff),
                    calls_all=int(u["n_calls"]),
                    calls_clean=int(v["n_calls"]),
                    tokens_all=len(u["output"]),
                    tokens_clean=len(v["output"]),
                )
                if j in np.random.default_rng([515, 0, s]).permutation(64)[:8]:
                    assert not diff and eq
    ev = load_group(a, 0)
    p1, _, c1 = summarize_pred(ev, a, w)
    p2, _, c2 = summarize_pred(ev, a, fresh["W"])
    qr = ev["evsite"] != 0
    test = ev["site"][ev["test"]] != 0
    block_diff = 0
    for v, u in zip([x for x in b if x[1]], cb):
        assert v[:2] == u[:2]
        assert sum(hist["mask"][v[2]]) == max(2, len(v[4]) // 4)
        assert sum(fresh["mask"][u[2]]) == max(2, len(u[4]) // 4)
        block_diff += int(sum(ref["mask"][v[2]]) != sum(fresh["mask"][u[2]]))
    return dict(
        counts,
        exact_fixed=True,
        exact_regenerated=bool(np.array_equal(w, fresh["W"])),
        fixed_sample=int(ref["mask"].sum()),
        fresh_sample=int(fresh["mask"].sum()),
        quota_changed_blocks=block_diff,
        relative_norm=float(np.linalg.norm(w - fresh["W"]) / np.linalg.norm(fresh["W"])),
        heldout_n=int(qr.sum()),
        heldout_call_diff=int((c1[qr] != c2[qr]).sum()),
        heldout_rank_diff=int((p1[test] != p2[test]).sum()),
        heldout_tokens=int(test.sum()),
        calls_fixed=int(c1[qr].sum()),
        calls_fresh=int(c2[qr].sum()),
    )


def native_report():
    out = {}
    for name in RULES:
        for c in ("main", "replication"):
            row = audit(c, name)
            out[c + "/" + name] = row
            print(c, name, row, flush=True)
    dump((OUT / "online.json"), out)


# Paired removal benchmarks. The same decoder traces feed every paired comparison.


# --- Archive costs and removal baselines ---


def pack_ledger(g, history, blocks, site):
    """Store only the selected records, in stage and sampler order."""
    ids = np.asarray(history["ids"][site], dtype=np.int64)
    sizes = [int(history["mask"][idx].sum()) for _, s, idx, _, _ in blocks if s == site]
    assert len(sizes) == 8 and sum(sizes) == len(ids) and np.all(g["site"][ids] == site)
    buf = io.BytesIO()
    np.savez(
        buf,
        x=g["x"][ids],
        prob=g["prob"][ids],
        y=g["y"][ids].astype("uint8"),
        wt=history["wt"][ids],
        sizes=np.array(sizes, dtype=np.int32),
    )
    return buf.getvalue()


def restore_ledger(packets, a):
    """Rebuild each local objective and optimizer state from survivor packets only."""
    clients = {}
    for s, payload in enumerate(packets):
        if payload is None:
            continue
        with np.load(io.BytesIO(payload), allow_pickle=False) as data:
            rec = dict(data)
        rec["bounds"] = np.cumsum(np.r_[0, rec.pop("sizes")])
        clients[s] = rec
    A = np.zeros((8, D, D))
    B = np.zeros((8, D, C))
    mass = np.zeros(8)
    advance = new_rounds(a)
    w = None
    for stage in range(8):
        for s, rec in clients.items():
            lo, hi = rec["bounds"][stage : stage + 2]
            wt = rec["wt"][lo:hi]
            da, db = stats(rec, np.arange(lo, hi), a, wt)
            A[s] += da
            B[s] += db
            mass[s] += wt.sum()
        w = advance(w, A, B, mass, a)
    return w


def route_job(key):
    panel, model, group, seed, method = key
    iterative = method != "Fed3R"
    a, g, orig = matrix_data(panel, model, group, seed)
    a.update = method
    h, safe = safe_data(g, a, orig)
    blocks = plan(h, seed)
    eligible = h["y"] >= 0
    keep, mutable, _ = retention_plan(h, a, blocks)
    assert not eligible[g["test"]].any() and np.all(eligible[keep])
    order = [np.concatenate([t[2] for t in blocks if t[1] == s]) for s in range(8)]
    # As in the visibility study, assign priorities before filtering in both arms.
    pre = []
    for r, s, ids, ln, rand in orig:
        perm = np.random.default_rng([515, seed, s + 8 * group, r, 7]).permutation(len(ids))
        pre.append((r, s, ids, ln, perm, safe[ids], max(2, int(safe[ids[rand]].sum()) // 4)))

    def fit(name, d=-1):
        if name in ("observed", "design"):
            return visibility_run(
                g,
                a,
                pre,
                "observed" if name == "observed" else "safe",
                "frozen",
                iterative,
                d,
                with_stats=True,
                advance=new_rounds(a),
            )
        return simulate(g, a, blocks, "shared.proposed", drop=d, fedavg=iterative)

    histories = {k: fit(k) for k in ("observed", "design", "stale")}
    assert len({int(x["mask"].sum()) for x in histories.values()}) == 1
    simple = histories["stale"]["mask"] | mutable
    assert np.all(keep[simple])

    def build(name):
        if name in histories:
            state = histories[name]
            if iterative:
                return [pack_ledger(g, state, blocks, s) for s in range(8)]
            return [pack(u, v) for u, v in zip(state["A"], state["B"])]
        if name == "compact":
            mask, flex, _ = retention_plan(h, a, blocks)
        else:
            # All candidates or selected + mutable. No priority-cover search.
            flex = np.zeros_like(eligible)
            for r, _, ids, _, rand in blocks:
                if r:
                    z = ids[rand]
                    flex[z] = h["prob"][z, 0] - h["prob"][z, np.maximum(1, h["y"][z])] <= a.gap
            mask = eligible if name == "full" else histories["stale"]["mask"] | flex
        return [pack_client(h, i, blocks, mask, flex) for i in range(8)]

    def restore(name, pk, d):
        if name in histories:
            if iterative:
                return restore_ledger(pk, a)
            u = np.zeros((8, D, D))
            v = np.zeros((8, D, C))
            for s, data in enumerate(pk):
                if s != d:
                    u[s], v[s] = unpack(data)
            return solve(u.sum(0), v.sum(0), a)
        return replay_bytes(pk, seed, group, d, a, fedavg=iterative)[0]

    names = ["observed", "design", "stale", "full", "compact", "simple"]
    packets = {k: build(k) for k in names}
    rows = {k: dict(nbytes=sum(map(len, p)), pack_ms=[], removals=[]) for k, p in packets.items()}
    for k in ("live_ref", "frozen_ref"):
        rows[k] = dict(removals=[])
    rng = np.random.default_rng([515, seed, group, 32 if model == "32B" else 4])
    for i in range(6):
        for name in rng.permutation(names):
            t = perf_counter_ns()
            data = build(name)
            elapsed = (perf_counter_ns() - t) / 1e6
            assert data == packets[name]
            if i:
                rows[name]["pack_ms"].append(elapsed)
    for d in range(8):
        surv = np.concatenate([order[s] for s in range(8) if s != d])
        refs = {k: fit(k, d) for k in histories}
        live = refs["stale"]
        assert np.array_equal(histories["design"]["wt"][surv], refs["design"]["wt"][surv])
        for site in range(8):
            if site != d:
                assert histories["design"]["ids"][site] == refs["design"]["ids"][site]
        if iterative:
            # Independent in-memory control, never available to packet recovery.
            for name in histories:
                check = refit_average(g, a, blocks, histories[name], d, preserve=True)
                assert np.array_equal(
                    check,
                    restore(
                        name,
                        [None if s == d else data for s, data in enumerate(packets[name])],
                        d,
                    ),
                )
        pk = {k: [None if s == d else p for s, p in enumerate(pp)] for k, pp in packets.items()}
        missing = int((live["mask"] & ~simple).sum())
        for name in ("full", "compact", "simple"):
            # For the ablation, a missing selected feature makes exact log reconstruction impossible.
            if name == "simple" and missing:
                continue
            ids = [[] for _ in range(8)]
            w, wt, _ = replay_bytes(pk[name], seed, group, d, a, fedavg=iterative, ordered=ids)
            assert np.array_equal(w, live["W"]) and np.array_equal(wt, live["wt"][surv])
            for s in range(8):
                if s != d:
                    assert np.array_equal(surv[np.concatenate(ids[s])], live["ids"][s])
        timings = {k: [] for k in rows if k != "simple"}
        output = {}
        for i in range(6):
            for name in rng.permutation(list(timings)):
                t = perf_counter_ns()
                if name == "live_ref":
                    w = fit("stale", d)["W"]
                elif name == "frozen_ref":
                    w = fit("design", d)["W"]
                else:
                    w = restore(name, pk[name], d)
                elapsed = (perf_counter_ns() - t) / 1e6
                if i:
                    timings[name].append(elapsed)
                if name in output:
                    assert np.array_equal(w, output[name])
                output[name] = w
        for name, w in output.items():
            target = {"frozen_ref": "design", "live_ref": "stale"}.get(name, name)
            ref = refs.get(target, live)["W"]
            exact = np.array_equal(w, ref)
            if name not in ("observed", "stale"):
                assert exact

            def calls(head, d=d):
                return summarize_pred(g, a, head)[2][g["evsite"] != d]

            mismatch = int((calls(w) != calls(ref)).sum())
            rows[name]["removals"].append(
                dict(exact=int(exact), diff=mismatch, ms=float(np.median(timings[name])))
            )
        rows["simple"]["removals"].append(dict(missing=missing))
    row = dict(
        key=key,
        eligible=int(eligible.sum()),
        kept=int(keep.sum()),
        simple=int(simple.sum()),
        results=rows,
    )
    dump(OUT / "routes" / ("_".join(map(str, key)) + ".json"), row)
    return row


def route_report():
    tasks = [
        (c, v, q, j, method)
        for j in range(10)
        for v in ("4B", "32B")
        for c, n, k in MATRIX_PANELS[:2]
        if j < k
        for q in range(n)
        for method in MATRIX_METHODS
    ]
    np.random.default_rng(515).shuffle(tasks)
    with ProcessPoolExecutor(JOBS) as pool:
        rows = []
        for row in pool.map(route_job, tasks):
            rows.append(row)
            print(len(rows), row["key"], flush=True)
    results = {
        method: summarize_routes([r for r in rows if r["key"][-1] == method])
        for method in MATRIX_METHODS
    }
    dump(OUT / "routes.json", results["Fed3R"])
    dump(OUT / "all_routes.json", results)


def summarize_routes(rows):
    assert len(rows) == 70
    out = {}
    for v in ("4B", "32B", "all"):
        sub = [r for r in rows if v == "all" or r["key"][1] == v]
        n = len(sub) * 8
        summary = {}
        for name in sub[0]["results"]:
            cells = [r["results"][name] for r in sub]
            drops = [d for c in cells for d in c["removals"]]
            ans = dict(n=n)
            if "nbytes" in cells[0]:
                ans.update(
                    mb=float(np.mean([c["nbytes"] for c in cells])) / 1e6,
                    pack_ms=float(np.median([np.median(c["pack_ms"]) for c in cells])),
                )
            if name == "simple":
                ans.update(
                    complete=sum(d["missing"] == 0 for d in drops),
                    missing=sum(d["missing"] for d in drops),
                )
            else:
                ans.update(
                    exact=sum(d["exact"] for d in drops),
                    diff=sum(d["diff"] for d in drops),
                    pairs=n * 112,
                    ms=float(np.median([d["ms"] for d in drops])),
                )
            summary[name] = ans
        out[v] = summary
        print(v, summary)
    return out


# Counterfactual controls. Run against the same policy and policy32 roots.


def control_job(key):
    panel, model, q, j, method = key
    a, g, orig = matrix_data(panel, model, q, j)
    a.update = method
    avg = method != "Fed3R"
    h, safe = safe_data(g, a, orig)
    blocks = plan(h, j)
    pre = {k: [] for k in ("observed", "design", "prefix", "matched")}
    counts = []
    for r, s, ids, ln, rand in orig:
        perm = np.random.default_rng([515, j, s + 8 * q, r, 7]).permutation(len(ids))
        prefix = np.concatenate([np.arange(t) < a.k for t in ln])
        assert safe[ids][prefix].all()
        m, p = int(safe[ids[rand]].sum()), int(prefix[rand].sum())
        n = max(2, m // 4)
        counts.append([m, p, n, min(n, p)])
        for k in pre:
            pre[k].append(
                (
                    r,
                    s,
                    ids,
                    ln,
                    perm,
                    prefix if k == "prefix" else safe[ids],
                    min(n, p) if k in ("prefix", "matched") else n,
                )
            )

    def fit(k, d=-1):
        if k == "live":
            return simulate(g, a, blocks, "shared.proposed", drop=d, fedavg=avg)
        return visibility_run(
            g,
            a,
            pre[k],
            "observed" if k == "observed" else "safe",
            "frozen",
            avg,
            d,
            with_stats=True,
            advance=new_rounds(a),
        )

    hist = {
        k: fit(k)
        for k in (
            ["prefix", "matched", "design", "live"]
            if avg
            else ["prefix", "matched", "design", "live", "observed"]
        )
    }
    pool = {}
    for k in ("prefix", "matched", "design"):
        st = hist[k]
        pool[k] = dict(
            tpc=score_tpc(g, a, st["W"]),
            rows=int(st["mask"].sum()),
            errors=int((st["mask"] & (g["y"] != 0)).sum()),
        )
    assert pool["matched"]["rows"] == pool["prefix"]["rows"]
    keep, flex, first = retention_plan(h, a, blocks)
    loose = flex | (hist["live"]["mask"] & first)
    for r, s, ids, ln, rand in blocks:
        if not r:
            continue
        ix = ids[rand]
        fixed = ix[~flex[ix]]
        n = min(len(ix), max(2, int(a.frac * len(ix))))
        for hit in (True, False):
            loose[fixed[(h["y"][fixed] == 0) == hit][:n]] = True
    assert loose[keep].all()
    masks = {"loose": loose, "compact": keep, "full": h["y"] >= 0}
    packs = {
        k: [pack_client(h, i, blocks, mask, flex) for i in range(8)] for k, mask in masks.items()
    }
    st = hist["prefix"]
    packs["prefix"] = (
        [pack_ledger(g, st, blocks, i) for i in range(8)]
        if avg
        else [pack(u, v) for u, v in zip(st["A"], st["B"])]
    )
    times = {k: [] for k in packs}
    sub = {}
    rng = np.random.default_rng([515, q, j])
    for d in range(8):
        pk = {k: [None if i == d else u for i, u in enumerate(p)] for k, p in packs.items()}
        lp = fit("live", d)
        pref = fit("prefix", d)
        surv = np.concatenate(
            [ids for site in range(8) if site != d for _, s, ids, _, _ in blocks if s == site]
        )
        assert np.array_equal(st["wt"][surv], pref["wt"][surv])
        assert all(st["ids"][s] == pref["ids"][s] for s in range(8) if s != d)
        sel = [[] for _ in range(8)]
        w, wt, _ = replay_bytes(pk["loose"], j, q, d, a, fedavg=avg, ordered=sel)
        assert np.array_equal(w, lp["W"]) and np.array_equal(wt, lp["wt"][surv])
        assert all(
            np.array_equal(surv[np.concatenate(sel[s])], lp["ids"][s]) for s in range(8) if s != d
        )
        if not avg:
            for k in ("observed", "design", "live"):
                u = hist[k]
                w = solve(u["A"].sum(0) - u["A"][d], u["B"].sum(0) - u["B"][d], a)
                ref = (lp if k == "live" else fit(k, d))["W"]
                err = np.linalg.norm(w - ref) / max(1e-16, np.linalg.norm(ref))
                diff = int(
                    (
                        (summarize_pred(g, a, w)[2] != summarize_pred(g, a, ref)[2])
                        & (g["evsite"] != d)
                    ).sum()
                )
                sub.setdefault(k, []).append([err, diff])
        ts = {k: [] for k in pk}
        for t in range(6):
            for k in rng.permutation(list(pk)):
                start = perf_counter_ns()
                if k == "prefix":
                    if avg:
                        w = restore_ledger(pk[k], a)
                    else:
                        A = np.zeros((8, D, D))
                        B = np.zeros((8, D, C))
                        for i, b in enumerate(pk[k]):
                            if b is not None:
                                A[i], B[i] = unpack(b)
                        w = solve(A.sum(0), B.sum(0), a)
                else:
                    w = replay_bytes(pk[k], j, q, d, a, fedavg=avg)[0]
                elapsed = (perf_counter_ns() - start) / 1e6
                assert np.array_equal(w, (pref if k == "prefix" else lp)["W"])
                if t:
                    ts[k].append(elapsed)
        for k in ts:
            times[k].append(float(np.median(ts[k])))
    row = dict(
        key=key,
        counts=counts,
        pool=pool,
        sub=sub,
        times=times,
        storage={k: sum(map(len, p)) for k, p in packs.items()},
    )
    dump(OUT / "control_rows" / ("_".join(map(str, key)) + ".json"), row)
    return row


def challenge_report():
    tasks = [
        (c, v, q, j, m)
        for c, n, l in MATRIX_PANELS[:2]
        for q in range(n)
        for j in range(l)
        for v in ("4B", "32B")
        for m in MATRIX_METHODS
    ]
    np.random.default_rng(515).shuffle(tasks)
    with ProcessPoolExecutor(JOBS) as pool:
        rows = []
        for r in pool.map(control_job, tasks):
            rows.append(r)
            if len(rows) % 10 == 0:
                print("controls", len(rows), len(tasks), flush=True)
    dump(OUT / "controls.json", control_summary(rows))


def control_summary(rows):
    out = {}
    for method in MATRIX_METHODS:
        part = [r for r in rows if r["key"][-1] == method]
        assert len(part) == 70
        c = np.vstack([r["counts"] for r in part])
        res = dict(
            totals=c.sum(0).tolist(),
            short=int((c[:, 2] > c[:, 3]).sum()),
            n=len(part) * 8,
        )
        for k in part[0]["times"]:
            res[k] = dict(
                mb=np.mean([r["storage"][k] for r in part]) / 1e6,
                ms=np.median([r["times"][k] for r in part]),
            )
        for k in part[0]["pool"]:
            metrics = {f: np.mean([r["pool"][k][f] for r in part]) for f in part[0]["pool"][k]}
            res.setdefault(k, {}).update(metrics)
        for k in part[0]["sub"]:
            e, d = np.vstack([r["sub"][k] for r in part]).T
            res["subtract_" + k] = dict(
                matches=int((e <= 1e-9).sum()),
                median=np.median(e),
                maximum=e.max(),
                diff=int(d.sum()),
            )
        out[method] = res
    return out


# Prior-method controls for the staged rank-head problem.


def prior_collect(h, a, blocks, r, w, live, d):
    items = {}
    for _, s, ids, _, rand in (b for b in blocks if b[0] == r):
        if s == d:
            continue
        if "lookup" in h:
            hit = h["greedy"][ids].copy()
            flex = h["mutable"][ids]
            z = h["lookup"][ids[flex]]
            assert (z >= 0).all() and live
            if z.size:
                hit[flex] = predict(h, z, w, a) == h["y"][z]
            ix, wt = stratify(rand, ~hit, a.frac, "shared.proposed", a.share)
            indices = h["lookup"][ids[ix]]
            assert (indices >= 0).all()
            items[s] = (indices, wt)
            continue
        y = h["y"][ids]
        err = (predict(h, ids, w, a) != y) if live else y != 0
        ix, wt = stratify(rand, err, a.frac, "shared.proposed", a.share)
        items[s] = (ids[ix], wt)
    return items


def head_metrics(g, a, w, ref, d):
    assert np.isfinite(w).all()
    diff = (summarize_pred(g, a, w)[2] != summarize_pred(g, a, ref)[2]) & (g["evsite"] != d)
    return dict(
        err=float(np.linalg.norm(w - ref) / max(1e-16, np.linalg.norm(ref))),
        diff=int(diff.sum()),
        exact=int(np.array_equal(w, ref)),
    )


def eraser_fit(h, a, blocks, live, d=-1, archive=None, interval=1, steps=5, refresh=False):
    # Liu et al., Algorithm 1. Only update magnitudes are needed at removal.
    w = np.zeros((D, C))
    A = np.zeros((8, D, D))
    B = np.zeros((8, D, C))
    mass = np.zeros(8)
    records = []
    norms = {}
    for r in range(8):
        rows = (
            prior_collect(h, a, blocks, r, w, live, d)
            if archive is None or refresh
            else archive[0][r]
        )
        records.append(rows)
        for s, (z, wt) in rows.items():
            if s == d:
                continue
            u, v = stats(h, z, a, wt)
            A[s] += u
            B[s] += v
            mass[s] += wt.sum()
        total = mass.sum()
        for t in range(r * a.inner, (r + 1) * a.inner):
            if archive is not None and t % interval:
                continue
            avg = np.zeros_like(w)
            for s, n in enumerate(mass):
                if not n:
                    continue
                u = w.copy()
                for _ in range(steps):
                    u -= 0.04 * ((A[s] @ u - B[s]) / n + a.regularizer / total * u)
                delta = u - w
                norm = np.linalg.norm(delta)
                if archive is None:
                    norms[t, s] = norm
                    avg += n / total * u
                else:
                    assert norm > 0
                    avg += n / total * (archive[1][t, s] / norm) * delta
            w = avg if archive is None else w + avg
    return w, (records, norms)


def fats_fit(h, a, blocks, live, draws, keys, d=-1, history=None, start=0, fixed=False):
    # FATS-CU, Algorithms 1 and 3. Keep the penalty independent of who is present.
    # Reuse the checkpoints and stage logs strictly before the affected round.
    w = np.zeros((D, C)) if not start else history[0][start - 1].copy()
    check = []
    records = []
    pools = {}
    for r in range(8):
        if "lookup" in h and r * a.inner < start:
            old_w = history[0][r * a.inner - 1] if r else np.zeros((D, C))
            rows = prior_collect(h, a, blocks, r, old_w, live, d)
        elif fixed or r * a.inner < start:
            rows = history[1][r]
        else:
            rows = prior_collect(h, a, blocks, r, w, live, d)
        records.append(rows)
        for s, (ids, wt) in rows.items():
            if s == d:
                continue
            if s in pools:
                old, weights = pools[s]
                ids = np.r_[old, ids]
                wt = np.r_[weights, wt]
            pools[s] = ids, wt
        for t in range(r * a.inner, (r + 1) * a.inner):
            if t < start:
                continue
            rng = np.random.default_rng(keys[t])
            local = []
            for s in draws[t]:
                assert s != d
                z, wt = pools[s]
                u = w.copy()
                scale = len(z) / wt.sum()
                for _ in range(a.steps):
                    ix = rng.choice(len(z), 8, replace=False)
                    pick = z[ix]
                    x = h["x"][pick]
                    target = np.eye(C)[h["y"][pick]] - h["prob"][pick]
                    grad = (x * (wt[ix] * scale / 8)[:, None]).T @ (x @ u - target)
                    u -= 0.04 * (grad + (4 / 2048) * u)
                local.append(u)
            w = np.mean(local, axis=0)
            check.append(w)
    return w, (check, records)


def prior_job(key):
    _, _, q, j = key
    a, g, orig = matrix_data(*key)
    h, _ = safe_data(g, a, orig)
    blocks = plan(h, j)
    keep, mutable, _ = retention_plan(h, a, blocks)
    packets = [pack_client(h, i, blocks, keep, mutable) for i in range(8)]
    results = {}
    for live in (False, True):
        name = "live" if live else "frozen"
        scores = {}
        w, hist = eraser_fit(h, a, blocks, live)
        rule = "shared.proposed" if live else "frozen"
        ledger = simulate(h, a, blocks, rule, fedavg=True)
        assert np.array_equal(w, ledger["W"])
        for d in range(8):
            ref = simulate(h, a, blocks, rule, drop=d, fedavg=True)["W"]
            for interval, steps, refresh in [
                (2, 2, False),
                (2, 3, False),
                (1, 3, False),
                (1, 5, False),
                (1, 5, True),
            ]:
                k = f"eraser_{interval}_{steps}" + ("_refresh" if refresh else "")
                t = perf_counter_ns()
                pred, _ = eraser_fit(h, a, blocks, live, d, hist, interval, steps, refresh)
                ms = (perf_counter_ns() - t) / 1e6
                scores.setdefault(k, []).append(dict(**head_metrics(g, a, pred, ref, d), ms=ms))
            w = refit_average(h, a, blocks, ledger, d, preserve=True)
            scores.setdefault("fixed", []).append(head_metrics(g, a, w, ref, d))
        for k in (2, 8):
            rng = np.random.default_rng([515, 912, q, j, k])
            draws = rng.integers(0, 8, (40, k))
            keys = rng.integers(2**62, size=40)
            _, history = fats_fit(h, a, blocks, live, draws, keys)
            for d in range(8):
                affected = np.flatnonzero((draws == d).any(axis=1))
                start = int(affected[0]) if len(affected) else 40
                # Conditional on the first hit, the untouched prefix is uniform on survivors.
                sub = draws.copy()
                seeds = keys.copy()
                rr = np.random.default_rng([515, 913, q, j, k, d])
                sub[start:] = rr.choice(np.delete(np.arange(8), d), size=(40 - start, k))
                seeds[start:] = rr.integers(2**62, size=40 - start)
                ref, _ = fats_fit(h, a, blocks, live, sub, seeds, d)
                if live:
                    ar, ab = read_packets(
                        [None if i == d else b for i, b in enumerate(packets)], j, q, d
                    )
                    replayed, _ = fats_fit(
                        ar,
                        a,
                        ab,
                        True,
                        sub,
                        seeds,
                        d,
                        (history[0][:start], None),
                        start,
                    )
                    assert np.array_equal(replayed, ref)
                    scores.setdefault(f"fats_{k}_compact", []).append(
                        dict(**head_metrics(g, a, replayed, ref, d), rounds=40 - start)
                    )
                for frozen in (True, False):
                    label = "fixed" if frozen else "refresh"
                    pred, _ = fats_fit(h, a, blocks, live, sub, seeds, d, history, start, frozen)
                    if frozen and live:
                        # Verify CU against a fresh run on its own fixed local datasets.
                        fixed_ref, _ = fats_fit(h, a, blocks, live, sub, seeds, d, history, 0, True)
                        assert np.array_equal(pred, fixed_ref)
                    stats_row = head_metrics(g, a, pred, ref, d)
                    if not frozen or not live:
                        assert stats_row["exact"]
                    scores.setdefault(f"fats_{k}_{label}", []).append(
                        dict(**stats_row, rounds=40 - start)
                    )
        results[name] = scores
    row = dict(key=key, results=results)
    dump(OUT / "prior_rows" / ("_".join(map(str, key)) + ".json"), row)
    return row


def prior_summary(rows):
    assert len(rows) == 70
    out = {}
    for policy in ("frozen", "live"):
        out[policy] = {}
        for k in rows[0]["results"][policy]:
            cells = [d for r in rows for d in r["results"][policy][k]]
            result = dict(
                n=len(cells),
                exact=sum(z["exact"] for z in cells),
                diff=sum(z["diff"] for z in cells),
                median_error=np.median([z["err"] for z in cells]),
                max_error=max(z["err"] for z in cells),
            )
            if "rounds" in cells[0]:
                result["rounds"] = np.mean([z["rounds"] for z in cells])
            if "ms" in cells[0]:
                result["ms"] = np.median([z["ms"] for z in cells])
            out[policy][k] = result
    return out


def prior_report():
    tasks = [
        (c, v, q, j)
        for c, n, l in MATRIX_PANELS[:2]
        for q in range(n)
        for j in range(l)
        for v in ("4B", "32B")
    ]
    with ProcessPoolExecutor(JOBS) as pool:
        rows = []
        for r in pool.map(prior_job, tasks):
            rows.append(r)
            print("prior", len(rows), len(tasks), flush=True)
    dump(OUT / "prior.json", prior_summary(rows))


# Matched verifier, client composition and federated update comparisons.


# --- Model and optimizer comparisons ---


def policy32_extract(rank, world):
    for sub, n in (("", 40), ("replication", 16)):
        module.ROOT = OUT / "policy32" / sub
        a = protocol(ROOT)
        a.target = "32B"
        a.sites, a.gpu, a.world = n, rank, world
        extract(a)


def policy32_launch(world):
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(world)))).split(",")
    if world < 1 or len(set(devices[:world])) != world:
        raise ValueError("Check --world")
    vocab = common_policy_vocab()
    for sub in ("", "replication"):
        root = OUT / "policy32" / sub
        root.mkdir(parents=True, exist_ok=True)
        for file, data in [
            ("sites.json", json.loads((POLICY / sub / "sites.json").read_text())),
            ("dictionary.json", {"32B_qa": vocab}),
        ]:
            dest = root / file
            if dest.exists():
                assert json.loads(dest.read_text()) == data
            else:
                dump(dest, data)

    def launch(rank):
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "_policy32",
                "--rank",
                str(rank),
                "--world",
                str(world),
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank]),
            check=True,
        )

    with ThreadPoolExecutor(world) as pool:
        list(pool.map(launch, range(world)))


def common_policy_vocab():
    module.ROOT = POLICY
    return common_tokens(protocol(POLICY)).tolist()


MATRIX_METHODS = ("FedAvg", "FedProx", "FedAvgM", "FedAdam", "Fed3R")
MATRIX_PANELS = (
    ("main", 5, 3),
    ("replication", 2, 10),
    ("topics", 8, 3),
    ("mixed", 8, 3),
)


def new_rounds(a):
    """Private optimizer state for one training, replay or fixed-log trajectory."""
    method = getattr(a, "update", "FedAvg")
    if method in ("FedAvg", "Fed3R"):
        return local_average
    assert method in MATRIX_METHODS
    momentum = np.zeros((D, C))
    second = np.full((D, C), 1e-6)

    def run(prev, As, Bs, counts, a):
        nonlocal momentum, second
        w = np.zeros((D, C)) if prev is None else prev
        total = counts.sum()
        assert total > 0
        for _ in range(a.inner):
            avg = np.zeros_like(w)
            for i, n in enumerate(counts):
                if not n:
                    continue
                u = w.copy()
                for _ in range(a.steps):
                    grad = (As[i] @ u - Bs[i]) / n + a.regularizer / total * u
                    if method == "FedProx":
                        grad += 1.0 * (u - w)
                    u -= 0.04 * grad
                avg += n / total * u
            delta = avg - w
            if method == "FedAvgM":
                momentum = 0.9 * momentum + delta
                w = w + momentum
            elif method == "FedAdam":
                momentum = 0.9 * momentum + 0.1 * delta
                second = 0.99 * second + 0.01 * delta**2
                w = w + 0.01 * momentum / (np.sqrt(second) + 0.001)
            else:
                w = avg
            assert np.isfinite(w).all() and np.abs(w).max() < 100
        return w

    return run


def matrix_data(panel, model, q, j):
    # Pair PolicyQA g and SQuAD g by swapping the last four clients.
    # Each site keeps its original RNG key 8*g+s and all of its requests.
    group = q % 4 if panel == "mixed" else q
    records = []
    for s in range(8):
        topic = panel == "topics" or (panel == "mixed" and ((s >= 4) != (q >= 4)))
        root = POLICY if model == "4B" else OUT / "policy32"
        if panel == "replication":
            root = root / "replication"
        module.ROOT = TOPICS if topic else root
        a = protocol(ROOT)
        a.target = model
        if topic:
            a.form, a.limit = "topic", 128
        records.append(data_for_site(a, 8 * group + s))
    assert len({i for rec in records for i in rec["id"]}) == 640
    g = assemble_group(
        group,
        np.stack([v["ln"] for v in records]),
        np.vstack([v["x"] for v in records]),
        np.concatenate([v["y"] for v in records]),
        np.vstack([v["lp"] for v in records]),
    )
    return a, g, plan(g, j)


def matrix_job(task):
    panel, model, q, j, method = task
    path = OUT / "matrix_rows" / ("_".join(map(str, task)) + ".json")
    if path.exists():
        cached = json.loads(path.read_text())
        assert cached["key"] == list(task)
        return cached
    a, g, orig = matrix_data(panel, model, q, j)
    a.update = method
    row = compare_arms(("matrix", g["group"], j, method != "Fed3R"), a, g, orig)
    out = dict(key=list(task), common=row["common"], arms=row["arms"])
    dump(path, out)
    return out


def matrix_report():
    vocab = common_policy_vocab()
    for model in ("4B", "32B"):
        assert json.loads((TOPICS / "dictionary.json").read_text())[model + "_topic"] == vocab
    tasks = [
        (panel, model, q, j, m)
        for model in ("4B", "32B")
        for panel, n, k in MATRIX_PANELS
        for q in range(n)
        for j in range(k)
        for m in MATRIX_METHODS
    ]
    with ProcessPoolExecutor(JOBS) as pool:
        rows = []
        for i, row in enumerate(pool.map(matrix_job, tasks)):
            rows.append(row)
            if (i + 1) % 25 == 0:
                print("matrix", i + 1, len(tasks), flush=True)
    populations = {}
    for task, row in zip(tasks, rows):
        assert row["key"] == list(task)
        invariant = (row["common"], row["arms"]["Uniform"]["selected"])
        assert populations.setdefault(task[:-1], invariant) == invariant
    out = {}
    for panel, n, k in MATRIX_PANELS:
        for model in ("4B", "32B"):
            for method in MATRIX_METHODS:
                group = [
                    r for r in rows if r["key"][:2] == [panel, model] and r["key"][-1] == method
                ]
                assert len(group) == n * k
                summary = {}
                for name in RULES:
                    cells = [r["arms"][name] for r in group]
                    assert all(v["ordered_exact"] == v["exact"] == v["single"] == 8 for v in cells)
                    d = {
                        field: sum(v[field] for v in cells)
                        for field in (
                            "diff",
                            "pairs",
                            "single",
                            "single_changed",
                            "fixed_head_diff",
                            "ordered_exact",
                        )
                    }
                    d["pre"] = float(np.mean([v["tokens"] / v["calls"] for v in cells]))
                    d["post"] = float(
                        np.mean([v["after_tokens"] / v["after_calls"] for v in cells])
                    )
                    d["stale_exact"] = d["single"] - d["fixed_head_diff"]
                    if name != "Live":
                        assert d["diff"] == d["single_changed"] == d["fixed_head_diff"] == 0
                    summary[name] = d
                out["/".join((panel, model, method))] = summary
    matched = {}
    for model in ("4B", "32B"):
        for method in MATRIX_METHODS:
            # Both populations contain the same 32 sites per domain.
            selected = [
                r
                for r in rows
                if r["key"][1] == model
                and r["key"][-1] == method
                and r["key"][2] < 4
                and r["key"][0] in ("main", "topics")
            ]
            mix = [
                r
                for r in rows
                if r["key"][1] == model and r["key"][-1] == method and r["key"][0] == "mixed"
            ]
            assert len(selected) == len(mix) == 24
            for key in ("eligible", "pool", "stored"):
                assert sum(r["common"][key] for r in selected) == sum(r["common"][key] for r in mix)

            def count(rr):
                return {
                    k: sum(v["arms"]["Live"][k] for v in rr)
                    for k in (
                        "diff",
                        "pairs",
                        "tokens",
                        "calls",
                        "after_tokens",
                        "after_calls",
                    )
                }

            paired = [count(rr) for rr in (selected, mix)]
            for key in ("pairs", "tokens", "after_tokens"):
                assert paired[0][key] == paired[1][key]
            matched[model + "/" + method] = dict(separate=paired[0], mixed=paired[1])
    dump(OUT / "composition.json", matched)
    dump(OUT / "matrix.json", out)
    print("Verified settings", len(out))


def multi_job(task):
    panel, model, q, j, method = task
    path = OUT / "multi_rows" / ("_".join(map(str, task)) + ".json")
    if path.exists():
        cached = json.loads(path.read_text())
        assert cached["key"] == list(task)
        return cached
    a, g, orig = matrix_data(panel, model, q, j)
    a.update = method
    row = compare_arms(("multi", q, j, method != "Fed3R"), a, g, orig)
    out = dict(key=list(task), arms=row["arms"])
    dump(path, out)
    return out


def multi_report():
    tasks = [
        (panel, model, q, j, m)
        for model in ("4B", "32B")
        for panel, n, k in MATRIX_PANELS[:2]
        for q in range(n)
        for j in range(k)
        for m in MATRIX_METHODS
    ]
    matrix = json.loads((OUT / "matrix.json").read_text())
    with ProcessPoolExecutor(JOBS) as pool:
        rows = []
        for i, row in enumerate(pool.map(multi_job, tasks)):
            rows.append(row)
            if (i + 1) % 10 == 0:
                print("multi", i + 1, len(tasks), flush=True)
    out = {}
    for panel, n, k in MATRIX_PANELS[:2]:
        for model in ("4B", "32B"):
            for method in MATRIX_METHODS:
                tag = "/".join((panel, model, method))
                group = [
                    r for r in rows if r["key"][:2] == [panel, model] and r["key"][-1] == method
                ]
                assert len(group) == n * k
                out[tag] = {}
                for rule in RULES:
                    single = matrix[tag][rule]
                    vals = [r["arms"][rule] for r in group]
                    assert all(v["exact"] == v["ordered_exact"] == 246 for v in vals)
                    total = sum(v["exact"] for v in vals) + single["ordered_exact"]
                    assert total == n * k * 254
                    changed = sum(v["changed"] for v in vals) + single["single_changed"]
                    stale = single["stale_exact"] + sum(v.get("stale_exact", 246) for v in vals)
                    out[tag][rule] = dict(exact=total, changed=changed, stale_exact=stale)
    dump(OUT / "multi.json", out)
    print(json.dumps(out))


# Multi-site BF16 check on the first order. All paths can resume by request.


# --- Generation across PolicyQA groups ---


def wide_cases():
    return [
        (c, q, rule, d)
        for c, n, _ in COHORTS
        for q in range(n)
        for d in (-1, 0, 7)
        for rule in ("Uniform", "Frozen", "Live")
    ]


def wide_path(c, q, name, d):
    if q == 0 and d in (-1, 0):
        return (
            OUT / ("native" if name == "Live" else name.lower()) / c / ("all" if d < 0 else "clean")
        )
    return OUT / "wide" / f"{c}_{q}_{name}_{d}"


def wide_indices(q, s, r):
    return np.random.default_rng([515, 0, 8 * q + s]).permutation(64).reshape(8, 8)[r]


def wide_train(models, case):
    c, q, name, d = case
    a = setup(c)
    dest = wide_path(*case)
    dest.mkdir(parents=True, exist_ok=True)
    A = np.zeros((8, D, D))
    B = np.zeros((8, D, C))
    w = None
    ps = {s: prompts(8 * q + s) for s in range(8) if s != d}
    start = time.time()
    for r in range(8):
        for s in ps:
            rows = []
            for idx in wide_indices(q, s, r):
                path = dest / f"{s}_{idx}.npz"
                if not path.exists():
                    y, meta, features = decode(models, ps[s][idx], a, w, initial=r == 0)
                    save(
                        path,
                        **features,
                        output=np.array(y),
                        **{"n_" + k: v for k, v in meta.items()},
                    )
                with np.load(path) as z:
                    rows.append({k: z[k] for k in ("x", "y", "prob")})
            g, b = make_block(rows, r, s, group=q)
            if name == "Live":
                u, v, _ = sample(g, b, a, w)
            else:
                take, wt = stratify(b[4], g["y"] != 0, a.frac, name.lower(), a.share)
                u, v = stats(g, take, a, wt)
            A[s] += u
            B[s] += v
        w = solve(A.sum(0), B.sum(0), a)
        checkpoint = dest / f"head{r}.npz"
        if checkpoint.exists():
            with np.load(checkpoint) as z:
                assert np.array_equal(w, z["w"])
        else:
            save(checkpoint, w=w)
        print(case, r + 1, round(time.time() - start, 1), flush=True)


def wide_worker(rank):
    import torch
    from transformers import DynamicCache

    module.torch, module.DynamicCache = torch, DynamicCache
    models = llms("4B", torch.bfloat16)
    with torch.inference_mode():
        for i, case in enumerate(wide_cases()):
            if i % 4 == rank and not (wide_path(*case) / "head7.npz").exists():
                wide_train(models, case)


def wide_trace(c, q, name, d, a):
    """Rebuild schedule in client/stage order and verify every stored head."""
    folder = wide_path(c, q, name, d)
    feats = {"x": [], "y": [], "prob": []}
    outputs = {}
    rows_at = {}
    blocks = []
    L = np.zeros((8, 80), int)
    offset = 0
    for r in range(8):
        for s in range(8):
            if s == d:
                blocks.append((r, s, None, None, None))
                continue
            rows = []
            for idx in wide_indices(q, s, r):
                with np.load(folder / f"{s}_{idx}.npz") as z:
                    row = {k: z[k] for k in feats}
                    outputs[s, idx] = z["output"]
                L[s, idx] = len(row["y"])
                rows.append(row)
                rows_at[s, idx] = row
            g, b = make_block(rows, r, s, group=q)
            blocks.append((r, s, b[2] + offset, b[3], b[4]))
            for k in feats:
                feats[k].append(g[k])
            offset += len(g["y"])
    tape = {k: np.concatenate(v) for k, v in feats.items()}
    tape.update(L=L, test=np.array([], int))
    trace = []
    fit = simulate(tape, a, blocks, RULES[name], drop=d, trace=trace)
    for r, head in enumerate(trace):
        with np.load(folder / f"head{r}.npz") as z:
            assert np.array_equal(z["w"], head), (c, q, name, d, r)
    return tape, blocks, fit, outputs, rows_at


def wide_pair(task):
    c, q, name = task
    a = setup(c)
    ev = load_group(a, q)
    g, b, hist, original, features = wide_trace(c, q, name, -1, a)
    if name == "Live":
        keep, m, _ = retention_plan(g, a, b)
        packets = [pack_client(g, i, b, keep, m) for i in range(8)]
    cases = []
    for d in (0, 7):
        _, _, fresh, new, rows = wide_trace(c, q, name, d, a)
        ref = simulate(g, a, b, RULES[name], drop=d)
        order = np.concatenate([t[2] for t in sorted(b, key=lambda t: (t[1], t[0])) if t[1] != d])
        if name == "Live":
            w, weights, _ = replay_bytes(
                [v if s != d else None for s, v in enumerate(packets)], 0, q, d, a
            )
        else:
            w = fixed_head(hist, (d,), a)
            weights = hist["wt"][order]
        assert np.array_equal(w, ref["W"]) and np.array_equal(weights, ref["wt"][order])
        output_diff = feature_only = 0
        for key, y in new.items():
            same = np.array_equal(original[key], y)
            changed = any(not np.array_equal(features[key][k], rows[key][k]) for k in rows[key])
            if key[1] in wide_indices(q, key[0], 0):
                assert same and not changed
            output_diff += int(not same)
            feature_only += int(same and changed)
        valid = ev["evsite"] != d
        left = summarize_pred(ev, a, w)[2][valid]
        right = summarize_pred(ev, a, fresh["W"])[2][valid]
        assert len(new) == 448 and valid.sum() == 112
        cases.append(
            dict(
                cohort=c,
                group=q,
                policy=name,
                drop=d,
                n=len(new),
                output_diff=output_diff,
                same_output_feature_diff=feature_only,
                exact_fixed=True,
                exact_regenerated=bool(np.array_equal(w, fresh["W"])),
                relative_norm=float(np.linalg.norm(w - fresh["W"]) / np.linalg.norm(fresh["W"])),
                heldout_n=int(valid.sum()),
                heldout_call_diff=int((left != right).sum()),
                calls_fixed=int(left.sum()),
                calls_fresh=int(right.sum()),
            )
        )
    return cases


def wide_report():
    tasks = [
        (c, q, name)
        for c, n, _ in COHORTS
        for q in range(n)
        for name in ("Uniform", "Frozen", "Live")
    ]
    with ProcessPoolExecutor(min(8, JOBS)) as pool:
        rows = [r for pair in pool.map(wide_pair, tasks) for r in pair]
    # The original six comparisons are a strict subset. Check all common fields.
    if (OUT / "online.json").exists():
        original = json.loads((OUT / "online.json").read_text())
        for row in rows:
            if row["group"] == 0 and row["drop"] == 0:
                old = original[row["cohort"] + "/" + row["policy"]]
                for k in row.keys() & old.keys():
                    assert row[k] == old[k], (row["cohort"], row["policy"], k)
    totals = {}
    for name in ("Uniform", "Frozen", "Live"):
        for d in (0, 7):
            cells = [r for r in rows if r["policy"] == name and r["drop"] == d]
            assert len(cells) == 7
            totals[f"{name}/{d}"] = {
                k: sum(v[k] for v in cells)
                for k in (
                    "n",
                    "output_diff",
                    "same_output_feature_diff",
                    "exact_fixed",
                    "exact_regenerated",
                    "heldout_n",
                    "heldout_call_diff",
                    "calls_fixed",
                    "calls_fresh",
                )
            }
    dump(OUT / "wide.json", dict(cases=rows, totals=totals))
    print(json.dumps(totals, indent=2))


def wide_launch():
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    if len(set(devices[:4])) != 4:
        raise ValueError("Expected four visible GPUs")

    def worker(rank):
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "_wide",
                "--rank",
                str(rank),
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank]),
            check=True,
        )

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(worker, range(4)))
    wide_report()


# --- Offline M1 reproduction ---


def unpack_quick(buf):
    with np.load(io.BytesIO(buf), allow_pickle=False) as z:
        lengths = z["lengths"].astype(int)
        y = z["rank"].astype(int)
        lp = z["logp"].T.copy()
        ent = z["entropy_feature"]
        indicators = z["indicators"].T.astype(float) / 4
    assert lengths.shape == (8, 80) and lengths.sum() == len(y)
    pos = np.concatenate([np.arange(n) for n in lengths.ravel()])
    m = np.column_stack([pos == 0, pos == 1, pos == 2, pos < 5, np.log1p(pos) / 4, 1 / (pos + 1)])
    prior = np.exp(lp)
    gap = np.minimum(3, (lp[:, :1] - lp[:, 1:]) / 5)
    x = np.column_stack([np.ones(len(y)), prior, gap, ent, m, indicators, prior[:, 0] ** 2])
    return assemble_group(0, lengths, x, y, lp.astype(float))


def quick_main():
    import base64
    import lzma

    parser = argparse.ArgumentParser(description="Offline PolicyQA, group M1. NumPy only.")
    parser.add_argument("action")
    parser.add_argument("--order", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--out", type=Path, help="Optional JSON output file")
    parser.add_argument(
        "--check-policy",
        type=Path,
        help="Compare inputs against fresh PolicyQA extraction",
    )
    args = parser.parse_args()
    buf = lzma.decompress(base64.b85decode(QUICK_B85))
    if hashlib.sha256(buf).hexdigest() != QUICK_SHA256:
        raise ValueError("Damaged numerical input")
    g = unpack_quick(buf)
    a = protocol(Path("."))
    if args.check_policy:
        module.ROOT = args.check_policy.resolve()
        fresh = load_group(protocol(ROOT), 0)
        for key in ("L", "x", "y", "prob", "lp", "test"):
            if not np.array_equal(g[key], fresh[key]):
                raise ValueError("Fresh input differs: " + key)
        print("Reconstructed arrays match the full extraction.")
    blocks = plan(g, args.order)
    print("PolicyQA M1, order", args.order, "| 8 clients, 512 train and 128 test requests")
    print("Policy     Fit        TPC    Changed logs   Exact heads   Stale call differences")
    results = {}
    for avg, method in enumerate(("Fed3R", "FedAvg")):
        result = compare_arms(("main", 0, args.order, bool(avg)), a, g, blocks)
        results[method] = result
        n = 8 if avg else 254
        for name, v in result["arms"].items():
            assert v["exact"] == n
            print(
                f"{name:10} {method:7} {v['tokens'] / v['calls']:.4f}    "
                f"{v['changed']:3}/{n:<3}        {v['exact']:3}/{n:<3}       {v['diff']:3}/{v['pairs']}"
            )
    print(
        "Changed logs compare original and recollected weights. Exact heads use Design or Replay."
    )
    print("Stale call differences compare fixed logs with recollection for single departures.")
    if args.out:
        dump(args.out, results)


REMOVAL_ACTIONS = [
    "design",
    "native",
    "audit",
    "_rank",
    "questions",
    "clients",
    "grid",
    "prior",
    "controls",
    "routes",
    "multi",
    "matrix",
    "policy32",
    "_policy32",
    "frozen-fit",
    "wide",
    "_wide",
    "wide-audit",
]


def removal_main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=REMOVAL_ACTIONS)
    p.add_argument("--policy", type=Path, default=POLICY)
    p.add_argument("--topics", type=Path, default=TOPICS.parent)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--jobs", type=int, default=JOBS)
    p.add_argument("--rank", type=int)
    p.add_argument("--world", type=int, default=4)
    p.add_argument("--policy-only", action="store_true", help="Run design without SQuAD traces")
    args = p.parse_args()
    os.environ.update(
        FLED_POLICY=str(args.policy.resolve()),
        FLED_TOPICS=str(args.topics.resolve()),
        FLED_COMPARISON=str(args.out.resolve()),
        FLED_WORKERS=str(args.jobs),
    )
    module.POLICY = args.policy.resolve()
    module.TOPICS = args.topics.resolve() / "squad"
    module.OUT = args.out.resolve()
    module.JOBS = args.jobs
    OUT.mkdir(exist_ok=True, parents=True)
    if args.action == "routes":
        return route_report()
    if args.action == "controls":
        return challenge_report()
    if args.action == "prior":
        return prior_report()
    if args.action == "multi":
        return multi_report()
    if args.action == "matrix":
        return matrix_report()
    if args.action == "policy32":
        return policy32_launch(args.world)
    if args.action == "_policy32":
        return policy32_extract(args.rank, args.world)
    if args.action == "wide":
        return wide_launch()
    if args.action == "_wide":
        return wide_worker(args.rank)
    if args.action == "wide-audit":
        return wide_report()
    if args.action == "frozen-fit":
        return frozen_fit_report()
    if args.action == "grid":
        return grid_report()
    if args.action == "clients":
        return client_report()
    if args.action == "questions":
        return questions_report()
    if args.action == "design":
        if args.policy_only:
            module.SETS = list(COHORTS)
        if (OUT / "fixed").exists():
            raise FileExistsError("Use a new output for the comparison")
        visibility_report()
        fit_comparison()
        report()
        seed_report()
        cost_report()
        questions_report()
        client_report()
        grid_report()
        frozen_fit_report()
    elif args.action == "_rank":
        import torch
        from transformers import DynamicCache

        module.torch = torch
        module.DynamicCache = DynamicCache
        train(args.rank)
        design_train(args.rank)
    else:
        if args.action == "native":
            devices = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
            if len(set(devices[:4])) != 4:
                raise ValueError("Expected four visible GPUs")

            def worker(rank):
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "_rank",
                        "--rank",
                        str(rank),
                    ],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank]),
                    check=True,
                )

            with ThreadPoolExecutor(4) as pool:
                list(pool.map(worker, range(4)))
        native_report()


original_load = load_group
standard_decode = decode


# --- Additional SQuAD clients and federation sizes ---


def topic_prefix(raw, limit):
    """Preserve the submission hash order and global de-duplication across cohorts."""
    assert (
        hashlib.sha256(raw.read_bytes()).hexdigest()
        == "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
    )
    sites = []
    seen = set()
    docs = set()
    for topic in sorted(
        json.loads(raw.read_text())["data"], key=lambda x: H("515topic" + x["title"])
    ):
        rows = [[], []]
        for par in sorted(topic["paragraphs"], key=lambda x: H("515doc" + x["context"])):
            ctx = par["context"]
            if len(ctx) > 1650 or ctx in docs:
                continue
            part = int(int(H("515split" + ctx), 16) % 4 == 0)
            for t in sorted(par["qas"], key=lambda t: H("515id" + t["id"])):
                if t["question"] in seen:
                    continue
                rows[part].append(
                    dict(
                        q=t["question"],
                        ctx=ctx,
                        id=t["id"],
                        split="test" if part else "train",
                    )
                )
                seen.add(t["question"])
            docs.add(ctx)
        if len(rows[0]) >= 64 and len(rows[1]) >= 16:
            sample = [
                i
                for p, n in zip(rows, [64, 16])
                for i in sorted(p, key=lambda t: H("515take" + t["id"]))[:n]
            ]
            sites.append(dict(name=topic["title"], rows=sample))
        if len(sites) == limit:
            break
    assert len(sites) == limit
    for field in ("q", "id", "ctx"):
        tr, te = [
            {t[field] for s in sites for t in s["rows"] if t["split"] == sp}
            for sp in ("train", "test")
        ]
        assert tr.isdisjoint(te)
    return sites


def prepare_heldout(source, root, start, count):
    d = root / "squad"
    d.mkdir(parents=True, exist_ok=True)
    raw = d / "train-v1.1.json"
    if not raw.exists():
        raw.symlink_to((source / "squad" / raw.name).resolve())
    assert start >= 64 and count > 0
    all_sites = topic_prefix(raw, start + count)
    assert all_sites[:64] == json.loads((source / "squad/sites.json").read_text())
    extra = all_sites[start:]
    assert len(extra) == count
    for k in ("id", "q", "ctx"):
        old = {row[k] for site in all_sites[:start] for row in site["rows"]}
        assert not any(row[k] in old for site in extra for row in site["rows"])
    if (d / "sites.json").exists():
        assert json.loads((d / "sites.json").read_text()) == extra
    dump(d / "sites.json", extra)
    dump(
        d / "dictionary.json",
        json.loads((source / "squad/dictionary.json").read_text()),
    )
    dump(root / "split.json", dict(start=start, count=count, attention="eager", batch=20))


def extended_data(panel, model, q, j):
    assert panel == "external"
    module.ROOT = TOPICS
    a = protocol(ROOT)
    a.target, a.form, a.limit = model, "topic", 128
    g = load_group(a, q % 8)
    g["group"] = q
    return a, g, plan(g, j)


def extra_load(model, q, j):
    return extended_data("external", model, q, j)


def expanded_grid(k):
    import traceback

    result = {}
    # Preserve the original sweep and add a lower rate, never score a divergent run.
    for lr, steps in itertools.product((0.01, 0.02, 0.04, 0.08), (1, 5, 10)):
        try:
            result[f"{lr}_{steps}"] = grid_control((*k, lr, steps))
        except AssertionError as e:
            last = traceback.extract_tb(e.__traceback__)[-1]
            if last.name != "local_average" or "np.isfinite(avg)" not in last.line:
                raise
            result[f"{lr}_{steps}"] = {"unstable": True}
    a, g, b = extra_load(*k)
    h, _ = safe_data(g, a, b)
    hist = simulate(g, a, plan(h, k[2]), "frozen")
    mass = np.bincount(g["site"], weights=hist["wt"], minlength=8)
    result["curvature"] = [
        float(np.linalg.eigvalsh(x / n)[-1] + a.regularizer / mass.sum())
        for x, n in zip(hist["A"], mass)
    ]
    return result


def compute(task):
    root, model, q, j, kind, method = task
    module.TOPICS = root / "squad"
    module.OUT = root / "external"
    module.matrix_data = extended_data
    module.load = module.read = extra_load
    k = ("external", model, q, j)
    if kind in ["routes", "control_rows", "matrix_rows", "multi_rows", "prior_rows"]:
        if kind != "prior_rows":
            k += (method,)
        p = OUT / kind / ("_".join(map(str, k)) + ".json")
        if not p.exists():
            {
                "routes": route_job,
                "control_rows": control_job,
                "matrix_rows": matrix_job,
                "multi_rows": multi_job,
                "prior_rows": prior_job,
            }[kind](k)
        assert json.loads(p.read_text())["key"] == list(k)
    else:
        k = (model, q, j)
        p = OUT / kind / f"{model}_{q}_{j}.json"
        if not p.exists():
            if kind == "visibility":
                v = {m: visibility_job((*k, m == "FedAvg")) for m in ("Fed3R", "FedAvg")}
            elif kind == "grid":
                v = expanded_grid(k)
            elif kind == "questions":
                v = questions_job(k)
            elif kind == "sensitivity":
                v = trial(k)
            elif kind == "local":
                v = client_control(k)
            elif kind == "fit":
                v = frozen_fit_job(k)
            elif kind == "errors":
                v = {m: common_errors((*k, m == "FedAvg")) for m in ("Fed3R", "FedAvg")}
            else:
                raise ValueError(kind)
            if kind != "questions":
                dump(p, v)
        assert json.loads(p.read_text())
    return str(p)


def external(root, model, jobs, which):
    start = json.loads((root / "split.json").read_text())["start"]
    assert start % 64 == 0
    base = start // 8
    assert all((root / "squad" / f"{model}_topic" / f"{i:02}.npz").exists() for i in range(64))
    groups = {
        "main": ["matrix_rows", "routes", "control_rows", "prior_rows"],
        "analysis": [
            "visibility",
            "local",
            "grid",
            "fit",
            "sensitivity",
            "questions",
            "errors",
        ],
        "multi": ["multi_rows"],
    }
    with ProcessPoolExecutor(jobs) as pool:
        for kind in groups[which]:
            methods = (
                MATRIX_METHODS
                if kind in ("matrix_rows", "multi_rows", "routes", "control_rows")
                else ["all"]
            )
            tasks = [
                (root, model, q, j, kind, m)
                for j in range(3)
                for q in range(base, base + 8)
                for m in methods
            ]
            np.random.default_rng(515).shuffle(tasks)
            futures = [pool.submit(compute, t) for t in tasks]
            for i, fn in enumerate(as_completed(futures), 1):
                fn.result()
                if i % 8 == 0 or i == len(tasks):
                    print(model, kind, i, len(tasks), flush=True)
    dump(
        root / "external" / f"{model}_{which}.json",
        dict(model=model, start=start, done=groups[which]),
    )


def load_cohort(root, model, offset, n, start):
    module.ROOT = root / "squad"
    a = protocol(ROOT)
    a.form, a.limit, a.target = "topic", 128, model
    sites = json.loads((ROOT / "sites.json").read_text())
    parts = [data_for_site(a, i) for i in range(offset, offset + n)]
    for i, rec in enumerate(parts, offset):
        assert list(rec["id"]) == [z["id"] for z in sites[i]["rows"]]
    assert len({q for z in parts for q in z["id"]}) == 80 * n
    L = np.stack([z["ln"] for z in parts])
    lp = np.vstack([z["lp"] for z in parts])
    prob = np.exp(lp - lp[:, :1])
    prob /= prob.sum(1, keepdims=True)
    y = np.concatenate([z["y"] for z in parts])
    g = dict(
        x=np.vstack([z["x"] for z in parts]),
        prob=prob,
        y=y,
        L=L,
        group=(offset + start) // 8,
    )
    idx = np.split(np.arange(len(y)), L.ravel().cumsum()[:-1])
    safe = np.zeros(len(y), bool)
    ev = []
    blocks = []
    for s in range(n):
        keys = [515, 0, start + offset + s]
        ev.extend(idx[s * 80 + 64 : s * 80 + 80])
        for r, qs in enumerate(np.random.default_rng(keys).permutation(64).reshape(8, 8)):
            ids = np.concatenate([idx[s * 80 + j] for j in qs])
            ln = L[s, qs]
            safe[ids] = safe_mask(y[ids], prob[ids], ln, a.gap, r == 0)
            perm = np.random.default_rng(keys + [r, 7]).permutation(
                np.flatnonzero(safe[ids] & (y[ids] >= 0))
            )
            blocks.append((r, s, ids, ln, perm))
    g.update(site=np.repeat(np.arange(n), L.sum(1)), evsite=np.repeat(np.arange(n), 16))
    g.update(test=np.concatenate(ev), evlens=L[:, 64:].ravel())
    h = dict(
        g,
        y=np.where(safe, y, -1),
        prob=np.where(safe[:, None], prob, 0),
        x=np.where(safe[:, None], g["x"], 0),
    )
    return a, g, h, sorted(blocks, key=lambda z: z[:2])


def fit_cohort(g, a, blocks, n, drop, avg, mode, archive=False, old=None):
    A = np.zeros((n, 128, 128))
    B = np.zeros((n, 128, 8))
    mass = np.zeros(n)
    w = None
    log = {}
    heads = []
    advance = new_rounds(a) if avg else None
    for r in range(8):
        for step, s, ids, ln, perm in blocks:
            if r != step or s in drop:
                continue
            if old is not None:
                use, wt = old[r, s]
            else:
                if archive:
                    hit = g["greedy"][ids].copy()
                    mutable = g["mutable"][ids]
                    z = g["lookup"][ids[mutable]]
                    assert np.all(z >= 0)
                    if len(z):
                        hit[mutable] = predict(g, z, w, a) == g["y"][z]
                else:
                    hit = (predict(g, ids, w, a) if mode == "live" else 0) == g["y"][ids]
                use, wt = stratify(perm, ~hit, a.frac, mode, a.share)
            z = ids[use]
            if archive:
                z = g["lookup"][z]
                assert np.all(z >= 0)
            da, db = stats(g, z, a, wt)
            A[s] += da
            B[s] += db
            mass[s] += wt.sum()
            log[r, s] = use, wt
        w = advance(w, A, B, mass, a) if avg else solve(A.sum(0), B.sum(0), a)
        heads.append(w)
    return heads, log


def run_panel(task):
    root, model, offset, n, start, shard, parts = task[:7]
    out = root / "scale" / f"{model}_{offset}_{n}.json"
    if len(task) > 7:
        out = task[7] / out.name
    if parts > 1:
        out = out.with_name(out.stem + f"_part{shard}.json")
    if out.exists():
        return json.loads(out.read_text())
    a, g, h, blocks = load_cohort(root, model, offset, n, start)
    keep, flex, _ = retention_plan(h, a, blocks)
    pk = [pack_client(h, i, blocks, keep, flex) for i in range(n)]
    full = sum(len(pack_client(h, i, blocks, h["y"] >= 0, flex)) for i in range(n))
    rng = np.random.default_rng([515, 447, start + offset, n])
    subsets = set()
    while len(subsets) < 16:
        subsets.add(tuple(sorted(map(int, rng.choice(n, n // 4, replace=False)))))
    drops = [(d,) for d in range(n)] + sorted(subsets)
    results = {}
    for name in task[8] if len(task) > 7 else ("Fed3R", "FedAvg"):
        avg = name != "Fed3R"
        a.update = name
        head, old = fit_cohort(h, a, blocks, n, set(), avg, "live")
        design, fr = fit_cohort(h, a, blocks, n, set(), avg, "frozen")
        if n == 8:
            for rule, ws in [("shared.proposed", head), ("frozen", design)]:
                assert np.array_equal(ws[-1], simulate(h, a, blocks, rule, fedavg=avg)["W"])
        row = dict(
            live_tpc=score_tpc(g, a, head[-1]),
            frozen_tpc=score_tpc(g, a, design[-1]),
            tests=[],
        )
        for ds in drops[shard::parts]:
            drop = set(ds)
            ref, log = fit_cohort(h, a, blocks, n, drop, avg, "live")
            ar, ab = read_packets(
                [None if i in drop else v for i, v in enumerate(pk)],
                0,
                (start + offset) // 8,
                drop,
            )
            ws, rec = fit_cohort(ar, a, ab, n, drop, avg, "live", True)
            assert rec.keys() == log.keys() and all(
                np.array_equal(x, y) for k in log for x, y in zip(log[k], rec[k])
            )
            assert all(np.array_equal(x, y) for x, y in zip(ws, ref))
            stale, _ = fit_cohort(h, a, blocks, n, drop, avg, "live", old=old)
            fro, flog = fit_cohort(h, a, blocks, n, drop, avg, "frozen")
            assert all(np.array_equal(x, y) for k in flog for x, y in zip(flog[k], fr[k]))
            fixed, _ = fit_cohort(h, a, blocks, n, drop, avg, "frozen", old=fr)
            assert np.array_equal(fixed[-1], fro[-1])
            if n == 8:
                assert np.array_equal(
                    ref[-1],
                    simulate(h, a, blocks, "shared.proposed", drop=ds, fedavg=avg)["W"],
                )
            calls = [summarize_pred(g, a, w[-1])[2].reshape(n, 16) for w in [ref, stale]]
            diff = calls[0] != calls[1]
            row["tests"].append(
                dict(
                    drop=ds,
                    live_exact=True,
                    frozen_exact=True,
                    stale_exact=np.array_equal(stale[-1], ref[-1]),
                    diff=int(diff.sum() - diff[list(ds)].sum()),
                    pairs=(n - len(ds)) * 16,
                )
            )
        results[name] = row
    report = dict(
        model=model,
        n=n,
        offset=offset,
        compact=sum(map(len, pk)),
        full=full,
        results=results,
    )
    dump(out, report)
    return report


def run_scale(root, model, jobs):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    meta = json.loads((root / "split.json").read_text())
    count = meta["count"]
    start = meta["start"]
    assert count % 64 == 0 and start % 8 == 0
    tasks = [
        (root, model, i, n, start, shard, parts)
        for n, parts in [(64, 8), (32, 3), (16, 1), (8, 1)]
        for i in range(0, count, n)
        for shard in range(parts)
    ]
    with ProcessPoolExecutor(jobs) as pool:
        work = [pool.submit(run_panel, t) for t in tasks]

        rows = []
        for job in as_completed(work):
            v = job.result()
            rows.append(v)
            print(model, v["offset"], v["n"], len(rows), flush=True)
    merged = {}
    for row in rows:
        key = row["n"], row["offset"]
        if key not in merged:
            merged[key] = row
        else:
            z = merged[key]
            assert z["full"] == row["full"] and z["compact"] == row["compact"]
            for m in row["results"]:
                assert z["results"][m]["live_tpc"] == row["results"][m]["live_tpc"]
                z["results"][m]["tests"].extend(row["results"][m]["tests"])
    rows = list(merged.values())
    for z in rows:
        for v in z["results"].values():
            assert len({tuple(t["drop"]) for t in v["tests"]}) == len(v["tests"]) == z["n"] + 16
    report = {}
    for n in (8, 16, 32, 64):
        group = sorted([r for r in rows if r["n"] == n], key=lambda z: z["offset"])
        r = dict(
            federations=len(group),
            compact=sum(z["compact"] for z in group),
            full=sum(z["full"] for z in group),
        )
        for m in ("Fed3R", "FedAvg"):
            v = [z["results"][m] for z in group]
            r[m] = {k: np.mean([z[k] for z in v]) for k in ["live_tpc", "frozen_tpc"]}
            for size, label in [(1, "single"), (n // 4, "quarter")]:
                tests = [t for z in v for t in z["tests"] if len(t["drop"]) == size]
                stats = {
                    k: sum(t[k] for t in tests)
                    for k in (
                        "live_exact",
                        "frozen_exact",
                        "stale_exact",
                        "diff",
                        "pairs",
                    )
                }
                stats.update(tests=len(tests), pct=100 * stats["diff"] / stats["pairs"])
                r[m][label] = stats
        report[n] = r
    dump(root / f"scale_{model}.json", report)


# --- Communication measurements ---


def transport_client(pipe, site):
    tri = np.triu_indices(128)
    while True:
        task = pipe.recv()
        if task is None:
            return
        packet, q, j, cfg, method = task
        packets = [None] * 8
        packets[site] = packet
        ar, blocks = read_packets(packets, j, q, set(range(8)) - {site})
        A = np.zeros((128, 128))
        B = np.zeros((128, 8))
        mass = 0.0
        W = None
        for r, s, ids, ln, rand in blocks:
            assert s == site
            flex = ar["mutable"][ids]
            hit = ar["greedy"][ids].copy()
            ix = ar["lookup"][ids[flex]]
            assert (ix >= 0).all()
            if len(ix):
                hit[flex] = predict(ar, ix, W, cfg) == ar["y"][ix]
            use, wt = stratify(rand, ~hit, cfg.frac, "shared.proposed", cfg.share)
            idx = ar["lookup"][ids[use]]
            assert (idx >= 0).all()
            da, db = stats(ar, idx, cfg, wt)
            if method not in ("Dense", "Triangle"):
                A += da
                B += db
                mass += wt.sum()
                pipe.send_bytes(np.asarray([mass], dtype=np.float64))
                total = np.frombuffer(pipe.recv_bytes(), dtype=np.float64)[0]
                for _ in range(cfg.inner):
                    U = W.copy() if W is not None else np.zeros_like(B)
                    initial = U.copy()
                    for _ in range(cfg.steps):
                        gradient = (A @ U - B) / mass + cfg.regularizer / total * U
                        if method == "FedProx":
                            gradient += U - initial
                        U -= getattr(cfg, "lr", 0.04) * gradient
                    pipe.send_bytes(U)
                    W = np.frombuffer(pipe.recv_bytes(), dtype=np.float64).reshape(128, 8)
            else:
                pipe.send_bytes(
                    np.concatenate((da[tri] if method == "Triangle" else da.ravel(), db.ravel()))
                )
                W = np.frombuffer(pipe.recv_bytes(), dtype=np.float64).reshape(128, 8)


def transport_session(pipes, packets, q, j, a, m, d):
    active = [s for s in range(8) if s != d]
    for s in active:
        pipes[s].send((packets[s], q, j, a, m))
    received = sent = 0
    A = np.zeros((8, 128, 128))
    B = np.zeros((8, 128, 8))
    tri = np.triu_indices(128)
    heads = []
    mass = np.zeros(8)
    prev = np.zeros((128, 8))
    mom = np.zeros_like(prev)
    sec = np.full_like(prev, 1e-6)
    for _ in range(8):
        if m not in ("Dense", "Triangle"):
            for s in active:
                v = pipes[s].recv_bytes()
                received += len(v)
                mass[s] = np.frombuffer(v, dtype=np.float64)[0]
            total = mass.sum()
            for s in active:
                pipes[s].send_bytes(np.array([total]))
                sent += 8
            for _ in range(a.inner):
                W = np.zeros((128, 8))
                for s in active:
                    v = pipes[s].recv_bytes()
                    received += len(v)
                    W += mass[s] / total * np.frombuffer(v, dtype=np.float64).reshape(128, 8)
                delta = W - prev
                if m == "FedAvgM":
                    mom = 0.9 * mom + delta
                    W = prev + mom
                elif m == "FedAdam":
                    mom = 0.9 * mom + 0.1 * delta
                    sec = 0.99 * sec + 0.01 * delta**2
                    W = prev + 0.01 * mom / (np.sqrt(sec) + 0.001)
                prev = W
                for s in active:
                    pipes[s].send_bytes(W)
                    sent += W.nbytes
        else:
            for s in active:
                v = pipes[s].recv_bytes()
                received += len(v)
                msg = np.frombuffer(v, dtype=np.float64)
                if m == "Triangle":
                    x = np.empty((128, 128))
                    x[tri] = msg[:-1024]
                    x[tri[1], tri[0]] = msg[:-1024]
                else:
                    x = msg[:-1024].reshape(128, 128)
                A[s] += x
                B[s] += msg[-1024:].reshape(128, 8)
            W = solve(A.sum(0), B.sum(0), a)
            for s in active:
                pipes[s].send_bytes(W)
                sent += W.nbytes
        heads.append(W)
    return heads, received // len(active), sent // len(active)


def run_transport(dirs, destination, extra=False):
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    pipes = []
    children = []
    for s in range(8):
        server, client = ctx.Pipe()
        p = ctx.Process(target=transport_client, args=(client, s))
        p.start()
        client.close()
        pipes.append(server)
        children.append(p)
    try:
        result = []
        for path in dirs:
            module.TOPICS = path / "squad"
            start = json.loads((path / "split.json").read_text())["start"] // 8
            for model in ("4B", "32B"):
                for q in range(start, start + 8):
                    out = path / "transport" / f"{model}_{q}.json"
                    if extra:
                        out = destination / "transport" / out.name
                    if out.exists():
                        row = json.loads(out.read_text())
                        assert row["key"] == [model, q]
                        result.append(row)
                        continue
                    a, g, orig = extended_data("external", model, q, 0)
                    h, _ = safe_data(g, a, orig)
                    b = plan(h, 0)
                    keep, mut, _ = retention_plan(h, a, b)
                    packets = [pack_client(h, s, b, keep, mut) for s in range(8)]
                    row = dict(key=[model, q], cases=[])
                    for d in (0, 7):
                        for m in (
                            ("FedProx", "FedAvgM", "FedAdam")
                            if extra
                            else ("FedAvg", "Dense", "Triangle")
                        ):
                            a.update = m if extra else "FedAvg"
                            actual, up, down = transport_session(pipes, packets, q, 0, a, m, d)
                            exact = []
                            base = stats

                            def triangular(g, ids, a, weights=None, *, base=base):
                                A, B = base(g, ids, a, weights)
                                return np.triu(A) + np.triu(A, 1).T, B

                            try:
                                if m == "Triangle":
                                    module.stats = triangular
                                simulate(
                                    g,
                                    a,
                                    b,
                                    RULES["Live"],
                                    drop=d,
                                    fedavg=m not in ("Dense", "Triangle"),
                                    trace=exact,
                                )
                            finally:
                                module.stats = base
                            assert len(exact) == len(actual) == 8
                            assert all(np.array_equal(x, y) for x, y in zip(exact, actual)), (
                                model,
                                q,
                                d,
                                m,
                            )
                            if m == "Dense":
                                dense = actual[-1]
                            case = dict(drop=d, method=m, up=up, down=down, stages=len(actual))
                            if m == "Triangle":
                                ev = g["evsite"] != d
                                case.update(
                                    relative=float(
                                        np.linalg.norm(actual[-1] - dense) / np.linalg.norm(dense)
                                    ),
                                    diff=int(
                                        (
                                            summarize_pred(g, a, dense)[2][ev]
                                            != summarize_pred(g, a, actual[-1])[2][ev]
                                        ).sum()
                                    ),
                                    pairs=int(ev.sum()),
                                )
                            row["cases"].append(case)
                    dump(out, row)
                    print("transport", model, q, flush=True)
                    result.append(row)
        dump(destination / "transport.json", result)
    finally:
        for pipe in pipes:
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError):
                pass
            pipe.close()
        for p in children:
            p.join(3)
            if p.is_alive():
                p.terminate()


# --- Budget and position controls ---


def budget_job(task):
    path, model, q, j = task[:4]
    method = task[4] if len(task) > 4 else "Fed3R"
    avg = method != "Fed3R"
    out = path / "budgets" / f"{model}_{q}_{j}.json"
    if len(task) > 4:
        out = task[5] / method / out.name
    if out.exists():
        old = json.loads(out.read_text())
        assert old["task"] == [model, q, j]
        return old
    module.TOPICS = path / "squad"
    a, g, orig = extended_data("external", model, q, j)
    a.update = method
    h, _ = safe_data(g, a, orig)
    b = plan(h, j)
    flat = [np.concatenate([t[2] for t in b if t[1] == s]) for s in range(8)]
    result = dict(task=[model, q, j], budgets={})
    for frac in (0.0625, 0.125, 0.5, 0.75, 1.0):
        a.frac = frac
        keep, mutable, _ = retention_plan(h, a, b)
        packets = [pack_client(h, i, b, keep, mutable) for i in range(8)]
        hist = simulate(g, a, b, RULES["Live"], fedavg=avg)
        assert not (hist["mask"] & ~keep).any()
        frozen = simulate(g, a, b, RULES["Frozen"], fedavg=avg)
        assert hist["mask"].sum() == frozen["mask"].sum()
        counts = dict(
            mb=sum(map(len, packets)) / 1e6,
            stored=int(keep.sum()),
            draws=int(hist["mask"].sum()),
            pool=sum(len(t[4]) for t in b),
            live=score_tpc(g, a, hist["W"]),
            frozen=score_tpc(g, a, frozen["W"]),
            tests=0,
            changed=0,
            changed_order=0,
            tol_match=0,
            mismatch=0,
            pairs=0,
            max_relative=0.0,
        )
        for d in range(8):
            drop = (d,)
            ref = simulate(g, a, b, RULES["Live"], drop=drop, fedavg=avg)
            surv = [s for s in range(8) if s != d]
            order = np.concatenate([flat[s] for s in surv])
            sel = [[] for _ in range(8)]
            w, wt, _ = replay_bytes(
                [x if i != d else None for i, x in enumerate(packets)],
                j,
                q,
                drop,
                a,
                ordered=sel,
                fedavg=avg,
            )
            assert np.array_equal(w, ref["W"]) and np.array_equal(wt, ref["wt"][order])
            assert all(np.array_equal(order[np.concatenate(sel[s])], ref["ids"][s]) for s in surv)
            stale = (
                refit_average(g, a, b, hist, drop, preserve=True)
                if avg
                else fixed_head(hist, drop, a)
            )
            err = float(np.linalg.norm(w - stale) / np.linalg.norm(w))
            valid = g["evsite"] != d
            diff = (summarize_pred(g, a, w)[2] != summarize_pred(g, a, stale)[2])[valid]
            counts["changed"] += int(not np.array_equal(hist["wt"][order], wt))
            counts["changed_order"] += int(any(hist["ids"][s] != ref["ids"][s] for s in surv))
            counts["tests"] += 1
            counts["max_relative"] = max(err, counts["max_relative"])
            counts["tol_match"] += int(err <= 1.0e-9)
            counts["mismatch"] += int(diff.sum())
            counts["pairs"] += len(diff)
        if frac == 1:
            assert counts["changed"] == 0 and counts["tol_match"] == 8
        result["budgets"][str(frac)] = counts
    dump(out, result)
    return result


def run_budget(dirs, destination, jobs):
    tasks = []
    for root in dirs:
        start = json.loads((root / "split.json").read_text())["start"] // 8
        tasks.extend(
            (root, m, q, j)
            for m in ("4B", "32B")
            for q in range(start, start + 8)
            for j in range(3)
        )
    with ProcessPoolExecutor(jobs) as pool:
        rows = list(pool.map(budget_job, tasks))
    assert len(set(tuple(r["task"]) for r in rows)) == len(rows)
    report = {}
    for m in ("4B", "32B"):
        report[m] = {}
        for key in rows[0]["budgets"]:
            vals = [r["budgets"][key] for r in rows if r["task"][0] == m]
            report[m][key] = {
                k: (max if k == "max_relative" else sum)(v[k] for v in vals)
                if k not in ("mb", "live", "frozen")
                else float(np.mean([v[k] for v in vals]))
                for k in vals[0]
            }
    dump(destination / "budget.json", report)


def position_job(task):
    root, model, q, j, panel, policy, comparison = task[:7]
    out = root / "interventions" / f"{panel}_{model}_{q}_{j}.json"
    if len(task) > 7:
        out = task[7] / out.name
    if out.is_file():
        return json.loads(out.read_text())
    if panel == "external":
        module.TOPICS = root / "squad"
        a, g, orig = extended_data(panel, model, q, j)
    else:
        module.POLICY = policy
        module.OUT = comparison
        a, g, orig = matrix_data(panel, model, q, j)
    safe = safe_positions(g, a, orig)
    variants = ["prefix", "move", "design"]
    logs = {k: [] for k in variants}
    counts = {k: dict(draws=0, errors=0, late=0) for k in variants}
    for r, s, ids, ln, rand in orig:
        perm = np.random.default_rng([515, j, s + 8 * q, r, 7]).permutation(len(ids))
        pref = np.concatenate([np.arange(x) < a.k for x in ln])
        assert safe[ids][pref].all()
        z = g["y"][ids]
        ok = z >= 0
        eligible = perm[(ok & safe[ids])[perm]]
        first = perm[(ok & pref)[perm]]
        n = min(len(first), max(2, len(eligible) // 4))
        err = z != 0
        assert n >= 2
        ix, wt = stratify(first, err, (n + 0.1) / len(first), "frozen", 0.5)
        nd = int(err[ix].sum())
        new = np.r_[eligible[err[eligible]][:nd], eligible[~err[eligible]][: n - nd]]
        assert np.array_equal(err[ix], err[new])
        full, new_wt = stratify(eligible, err, (n + 0.1) / len(eligible), "frozen", 0.5)
        for k, t, u in [
            ("prefix", ix, wt),
            ("move", new, wt),
            ("design", full, new_wt),
        ]:
            assert len(t) == len(u) == n
            logs[k].append((r, s, ids[t], u))
            counts[k]["draws"] += n
            counts[k]["errors"] += int(err[t].sum())
            counts[k]["late"] += int((~pref[t]).sum())
    ev = g["test"]
    early = np.concatenate([np.arange(x) < a.k for x in g["evlens"]])
    scores = {}
    methods = task[8] if len(task) > 8 else ("FedAvg", "Fed3R")
    for k, records in logs.items():
        A = np.zeros((8, 128, 128))
        B = np.zeros((8, 128, 8))
        mass = np.zeros(8)
        heads = {m: None for m in methods}
        advances = {}
        for m in methods:
            a.update = m
            advances[m] = new_rounds(a)

        for r, s, ids, wt in records:
            da, db = stats(g, ids, a, wt)
            A[s] += da
            B[s] += db
            mass[s] += wt.sum()
            if s == 7:
                for m in methods:
                    if m == "Fed3R":
                        heads[m] = solve(A.sum(0), B.sum(0), a)
                    else:
                        a.update = m
                        heads[m] = advances[m](heads[m], A, B, mass, a)
        for m, head in heads.items():
            _, hit, calls = summarize_pred(g, a, head)
            scores.setdefault(m, {})[k] = dict(
                tpc=len(ev) / calls.sum(),
                early=int(hit[early].sum()),
                late=int(hit[~early].sum()),
                calls=int(calls.sum()),
            )
    envelope = {}
    for gap in [0.0, 0.05, 0.1, 0.2, 0.4]:
        a.gap = gap
        hh, _ = safe_data(g, a, orig)
        b = plan(hh, j)
        mask, flex, first = retention_plan(hh, a, b)
        eligible = hh["y"] >= 0
        archive = sum(len(pack_client(hh, i, b, mask, flex)) for i in range(8))
        total = sum(len(pack_client(hh, i, b, eligible, flex)) for i in range(8))
        gap_scores = {}
        for m in task[9] if len(task) > 9 else ("Fed3R",):
            a.update = m
            fit = simulate(g, a, b, "shared.proposed", fedavg=m != "Fed3R")
            assert np.all(mask[fit["mask"]])
            gap_scores[m] = score_tpc(g, a, fit["W"])
        envelope[str(gap)] = dict(
            eligible=int(eligible.sum()),
            features=int(mask.sum()),
            mutable=int(flex.sum()),
            mb=archive / 1e6,
            full_mb=total / 1e6,
            tpc=gap_scores if len(task) > 7 else gap_scores["Fed3R"],
        )
    reference = (root / "external" if panel == "external" else comparison) / "control_rows"
    for m in scores:
        file = reference / f"{panel}_{model}_{q}_{j}_{m}.json"
        if file.exists():
            v = json.loads(file.read_text())
            for k, old in [("prefix", "prefix"), ("design", "matched")]:
                assert scores[m][k]["tpc"] == v["pool"][old]["tpc"]
                assert counts[k]["errors"] == v["pool"][old]["errors"]
    result = dict(
        key=[panel, model, q, j],
        counts=counts,
        scores=scores,
        envelope=envelope,
        early=int(early.sum()),
        late=int((~early).sum()),
    )
    dump(out, result)
    return result


def run_positions(dirs, policy, comparison, jobs):
    tasks = [
        (comparison, m, q, j, panel, policy, comparison)
        for m in ("4B", "32B")
        for panel, n, l in MATRIX_PANELS[:2]
        for q in range(n)
        for j in range(l)
    ]
    for path in dirs:
        start = json.loads((path / "split.json").read_text())["start"] // 8
        for model in ["4B", "32B"]:
            if (path / "external" / f"{model}_main.json").exists():
                tasks.extend(
                    (path, model, q, j, "external", policy, comparison)
                    for q in range(start, start + 8)
                    for j in range(3)
                )
    with ProcessPoolExecutor(jobs) as pool:
        for i, row in enumerate(pool.map(position_job, tasks), 1):
            if i % 10 == 0 or i == len(tasks):
                print(i, len(tasks), flush=True)


def signed_job(t):
    root, panel, m, q, j, method, policy, old_topics, matrix = t
    name = "_".join(map(str, (panel, m, q, j, method))) + ".json"
    p = root / "signed" / name
    if p.is_file():
        return
    if panel == "external":
        module.TOPICS = root / "squad"
        a, g, orig = extended_data(panel, m, q, j)
        ref = root / "external" / "matrix_rows" / name
    else:
        module.POLICY, module.TOPICS, module.OUT = policy, old_topics / "squad", matrix
        a, g, orig = matrix_data(panel, m, q, j)
        ref = matrix / "matrix_rows" / name
    a.update = method
    avg = method != "Fed3R"
    h, _ = safe_data(g, a, orig)
    b = plan(h, j)
    hist = simulate(g, a, b, "shared.proposed", fedavg=avg)
    rows = []
    for d in range(8):
        fresh = simulate(g, a, b, "shared.proposed", drop=d, fedavg=avg)
        w = refit_average(g, a, b, hist, d, preserve=True) if avg else fixed_head(hist, (d,), a)
        ev = g["evsite"] != d
        x, y = [summarize_pred(g, a, W)[2][ev] for W in (w, fresh["W"])]
        shift = x - y
        changed = []
        weights = []
        for r in range(8):
            ids = np.concatenate([z[2] for z in b[8 * r : 8 * r + 8] if z[1] != d])
            changed.append(int(np.count_nonzero(fresh["mask"][ids] & ~hist["mask"][ids])))
            weights.append(int(np.count_nonzero(fresh["wt"][ids] != hist["wt"][ids])))
        assert changed[0] == weights[0] == 0
        rows.append(
            dict(
                drop=d,
                more=int((shift > 0).sum()),
                less=int((shift < 0).sum()),
                net=int(shift.sum()),
                absolute=int(np.abs(shift).sum()),
                reference=int(y.sum()),
                pairs=len(y),
                changed=changed,
                weights=weights,
            )
        )
    src = json.loads(ref.read_text())["arms"]["Live"]
    assert sum(x["more"] + x["less"] for x in rows) == src["diff"]
    assert sum(x["reference"] for x in rows) == src["after_calls"]
    dump(p, dict(key=[panel, m, q, j, method], rows=rows))


def run_signed(dirs, policy, topics, matrix, out, jobs):
    tasks = [
        (out, panel, m, q, j, method, policy, topics, matrix)
        for panel, n, l in MATRIX_PANELS
        for m in ["4B", "32B"]
        for q in range(n)
        for j in range(l)
        for method in MATRIX_METHODS
    ]
    for root in dirs:
        start = json.loads((root / "split.json").read_text())["start"] // 8
        for m in ["4B", "32B"]:
            if (root / "external" / f"{m}_main.json").exists():
                tasks.extend(
                    (root, "external", m, q, j, method, policy, topics, matrix)
                    for q in range(start, start + 8)
                    for j in range(3)
                    for method in MATRIX_METHODS
                )
    np.random.default_rng(515).shuffle(tasks)
    with ProcessPoolExecutor(jobs) as pool:
        for i, _ in enumerate(pool.map(signed_job, tasks), 1):
            if not i % 100 or i == len(tasks):
                print(i, len(tasks), flush=True)


# --- Cross-cohort aggregation ---


def external_read(path):
    return json.loads(path.read_text())


def paired(values):
    # Average order replicates before resampling groups. No removal-level IID assumption.
    v = np.asarray(values).reshape(-1, 3).mean(axis=1)
    dist = np.random.default_rng(515).choice(v, (10000, len(v)), replace=True).mean(axis=1)
    return dict(
        mean=float(v.mean()),
        ci95=np.quantile(dist, [0.025, 0.975]).tolist(),
        positive=int((v > 0).sum()),
        groups=len(v),
    )


def merge(groups, model, multi=True, analysis=True):
    idx = [
        (root / "external", q, j)
        for root in groups
        for q in range(
            external_read(root / "split.json")["start"] // 8,
            external_read(root / "split.json")["start"] // 8 + 8,
        )
        for j in range(3)
    ]
    N = len(idx)

    def cells(name, method=None):
        a = []
        for path, q, j in idx:
            fn = f"{model}_{q}_{j}" + (f"_{method}" if method else "")
            if name.endswith("_rows") or name == "routes":
                fn = "external_" + fn
            v = external_read(path / name / (fn + ".json"))
            if isinstance(v, dict) and "key" in v:
                assert v["key"][1:4] == [model, q, j]
            a.append(v)
        return a

    out = dict(groups=N // 3, orders=3, models={}, transfer={})
    for m in MATRIX_METHODS:
        matrix = cells("matrix_rows", m)
        exhaustive = cells("multi_rows", m) if multi else []
        route = cells("routes", m)
        control = cells("control_rows", m)
        summ = {}
        for k in ("Uniform", "Frozen", "Live"):
            vals = [r["arms"][k] for r in matrix]
            assert all(z["ordered_exact"] == z["exact"] == 8 for z in vals)
            rest = [r["arms"][k] for r in exhaustive]
            assert all(z["ordered_exact"] == z["exact"] == 246 for z in rest)
            tpc = [z["tokens"] / z["calls"] for z in vals]
            summ[k] = dict(
                tpc=np.mean(tpc),
                cases=sum(z["exact"] for z in vals + rest),
                changed=sum(z["changed"] for z in vals + rest),
                call_pct=100 * sum(z["diff"] for z in vals) / sum(z["pairs"] for z in vals),
                stale_exact_single=sum(z["single"] - z["fixed_head_diff"] for z in vals),
            )
            if k == "Live":
                summ[k]["stale_exact_multi"] = sum(z["stale_exact"] for z in rest)
            if k == "Frozen":
                out["transfer"][m] = tpc
        for arm in [
            "observed",
            "design",
            "stale",
            "simple",
            "full",
            "compact",
            "frozen_ref",
            "live_ref",
        ]:
            rr = [r["results"][arm] for r in route]
            dd = [d for z in rr for d in z["removals"]]
            result = dict(n=len(dd))
            assert len(dd) == N * 8
            if "nbytes" in rr[0]:
                result["mb"] = np.mean([z["nbytes"] for z in rr]) / 1e6
            if arm == "simple":
                result.update(
                    complete=sum(z["missing"] == 0 for z in dd),
                    missing=sum(z["missing"] for z in dd),
                )
            else:
                result.update(
                    exact=sum(z["exact"] for z in dd),
                    ms=np.median([z["ms"] for z in dd]),
                    diff=sum(z["diff"] for z in dd),
                )
            summ[arm] = result
        for k in ["prefix", "loose", "full", "compact"]:
            s = [v["storage"][k] for v in control]
            if k in ("full", "compact"):
                assert s == [v["results"][k]["nbytes"] for v in route]
            summ[k + "_control"] = dict(
                mb=np.mean(s) / 1e6, ms=np.median([v["times"][k] for v in control])
            )
        summ["prefix_tpc_gain"] = paired(
            [z["pool"]["matched"]["tpc"] - z["pool"]["prefix"]["tpc"] for z in control]
        )
        summ["matched_rows"] = sum(z["pool"]["prefix"]["rows"] for z in control)
        for key in ("prefix", "matched"):
            summ[key + "_errors"] = sum(z["pool"][key]["errors"] for z in control)
        if m == "Fed3R":
            for k in ("design", "live", "observed"):
                err, change = np.vstack([r["sub"][k] for r in control]).T
                summ["sub_" + k] = dict(
                    matched=int((err <= 1e-9).sum()),
                    median=np.median(err),
                    maximum=err.max(),
                    diff=int(change.sum()),
                )
        out["models"][m] = summ
    out["paired_Frozen_TPC"] = paired(
        np.subtract(out["transfer"]["Fed3R"], out["transfer"]["FedAvg"])
    )
    del out["transfer"]
    p = cells("prior_rows")
    for pol in ["live", "frozen"]:
        out[pol + "_prior"] = {}
        for k in p[0]["results"][pol]:
            x = [v for r in p for v in r["results"][pol][k]]
            assert len(x) == N * 8
            out[pol + "_prior"][k] = dict(
                n=len(x),
                exact=sum(v["exact"] for v in x),
                median=np.median([v["err"] for v in x]),
                pct=sum(v["diff"] for v in x) * 100 / (112 * len(x)),
                rounds=np.mean([v.get("rounds", 0) for v in x]),
            )
    if not analysis:
        return out
    loc = cells("local")
    grid = cells("grid")
    qs = cells("questions")
    err = cells("errors")
    vis = cells("visibility")
    fit = cells("fit")
    sens = np.array(cells("sensitivity")).reshape(-1, 3, 16, 2, 3).mean(axis=1)
    out["local"] = {"Unadapted": np.mean([z["Unadapted"] for z in loc])}
    for pol in RULES:
        out["local"][pol] = {m: np.mean([z[pol][m] for z in loc]) for m in loc[0][pol]}
    out["grid"] = {}
    for k in grid[0]:
        if k == "curvature":
            v = np.stack([x[k] for x in grid])
            out["curvature"] = dict(
                min=v.min(),
                max=v.max(),
                median=np.median(v),
                gt25=int((v > 25).sum()),
                n=v.size,
            )
            continue
        valid = [z[k] for z in grid if not z[k].get("unstable")]
        entry = dict(stable=len(valid), unstable=N - len(valid))
        if valid:
            entry.update({pol: np.mean([z[pol] for z in valid]) for pol in RULES})
            entry["pct"] = 100 * sum(z["mismatch"] for z in valid) / sum(z["pairs"] for z in valid)
        out["grid"][k] = entry
    out["fit"] = {k: {s: np.mean([z[k][s] for z in fit]) for s in ("gap", "tpc")} for k in fit[0]}
    out["curve"] = {
        k: dict(
            disagreement=sum(z["curve"][k]["mismatch"] for z in qs)
            / sum(z["cross"]["FedAvg"]["pairs"] for z in qs),
            gap=sum(z["curve"][k]["gap"] for z in qs) / sum(z["curve"][k]["fits"] for z in qs),
        )
        for k in qs[0]["curve"]
    }
    out["residual_min"] = min(v["min_residual"] for z in qs for v in z["residual"].values())
    for i, m in enumerate(("Fed3R", "FedAvg")):
        a = out["models"][m]
        a["cross"] = {k: sum(v["cross"][m][k] for v in qs) for k in qs[0]["cross"][m]}
        a["pools"] = {
            k: np.mean([p[k] for z in qs for p in z["pool"][m]]) for k in qs[0]["pool"][m][0]
        }
        a["visibility"] = {k: sum(z[m][k]["missing"] for z in vis) for k in vis[0][m]}
        for src, total in [("captured", "n"), ("novel_captured", "novel")]:
            a[src] = {
                pol: sum(z[m][src][pol] for z in err) / sum(z[m][total] for z in err)
                for pol in RULES
            }
        a["seeds"] = {}
        for b, k in enumerate(("Uniform", "Frozen")):
            delta = (sens[:, :, i, 2] - sens[:, :, i, b]).mean(0)
            a["seeds"][k] = dict(
                min=delta.min(),
                max=delta.max(),
                mean=delta.mean(),
                positive=int((delta > 0).sum()),
            )
    return out


def scale(groups, model):
    rows = [external_read(p / f"scale_{model}.json") for p in groups]
    out = {}
    for k in rows[0]:
        d = [r[k] for r in rows]
        v = dict(
            federations=sum(r["federations"] for r in d),
            saving=1 - sum(r["compact"] for r in d) / sum(r["full"] for r in d),
        )
        for m in ("Fed3R", "FedAvg"):
            v[m] = {}
            for key in ["single", "quarter"]:
                sums = sum((Counter(r[m][key]) for r in d), Counter())
                sums["pct"] = 100 * sums["diff"] / sums["pairs"]
                assert sums["tests"] == sums["live_exact"] == sums["frozen_exact"]
                v[m][key] = sums
        out[k] = v
    return out


def dissection(dirs, comparison):
    intervals = {}
    signed = defaultdict(Counter)
    arms = defaultdict(list)
    checked = set()
    for root in [comparison, *dirs]:
        for p in sorted((root / "signed").glob("*.json")):
            v = json.loads(p.read_text())
            panel, model, _, _, m = v["key"]
            assert tuple(v["key"]) not in checked
            checked.add(tuple(v["key"]))
            tag = "PolicyQA" if panel in ("main", "replication") else panel
            for row in v["rows"]:
                stats = signed["/".join((tag, model, m))]
                stats.update(
                    {
                        k: row[k]
                        for k in (
                            "more",
                            "less",
                            "pairs",
                            "absolute",
                            "reference",
                            "net",
                        )
                    }
                )
                stats.update({f"stage{i + 1}": v for i, v in enumerate(row["changed"])})
                stats["n"] += 1
        for p in sorted((root / "interventions").glob("*.json")):
            v = json.loads(p.read_text())
            panel, model, _, _ = v["key"]
            group = "PolicyQA" if panel in ("main", "replication") else panel
            arms[group + "/" + model].append(v)
    assert len(checked) == 830 + len(dirs) * 8 * 3 * 2 * 5
    assert set(arms) == {"PolicyQA/4B", "PolicyQA/32B", "external/4B", "external/32B"}
    for group, rows in arms.items():
        rows.sort(key=lambda r: r["key"])
        assert len(rows) == (35 if group.startswith("PolicyQA") else 24 * len(dirs))
        out = {"draws": sum(v["counts"]["prefix"]["draws"] for v in rows)}
        for name in ("prefix", "move", "design"):
            out[name + "_errors"] = sum(v["counts"][name]["errors"] for v in rows)
            out[name + "_late"] = sum(v["counts"][name]["late"] for v in rows)
        assert out["move_errors"] == out["prefix_errors"]
        for method in ["Fed3R", "FedAvg"]:
            s = [v["scores"][method] for v in rows]
            stats = {k: np.mean([z[k]["tpc"] for z in s]) for k in s[0]}
            for where in ("early", "late"):
                stats[where] = dict(
                    count=sum(z[where] for z in rows),
                    **{k: sum(z[k][where] for z in s) for k in s[0]},
                )
            if group.startswith("external"):
                for k in ("move", "design"):
                    stats[k + "_gain"] = paired([v[k]["tpc"] - v["prefix"]["tpc"] for v in s])
            out[method] = stats
        out["margin"] = {}
        for k in rows[0]["envelope"]:
            v = [z["envelope"][k] for z in rows]
            out["margin"][k] = {metric: float(np.mean([z[metric] for z in v])) for metric in v[0]}
        intervals[group] = out
    return dict(signed=dict(signed), position=intervals)


def plot_size(report, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D

    if os.environ.get("FLED_FONT_DIR"):
        for path in font_manager.findSystemFonts(fontpaths=[os.environ["FLED_FONT_DIR"]]):
            font_manager.fontManager.addfont(path)
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "STIXGeneral"],
            "font.size": 9.5,
            "axes.labelsize": 9.5,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#56616B",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.labelpad": 2,
            "pdf.fonttype": 42,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
        }
    )
    lines = [
        (method, kind, dict(color=color, marker=marker, ls=ls, markerfacecolor=face))
        for method, color, marker in [
            ("Fed3R", "#216FC0", "o"),
            ("FedAvg", "#D83A35", "s"),
        ]
        for kind, ls, face in [("single", "-", color), ("quarter", "--", "white")]
    ]
    destination.mkdir(parents=True, exist_ok=True)

    def save(fig, key):
        fig.savefig(destination / ("size_" + key + ".pdf"), metadata={"CreationDate": None})
        plt.close(fig)

    legend = plt.figure(figsize=(6.55, 0.22))
    legend.legend(
        handles=[
            Line2D(
                [],
                [],
                lw=1.3,
                ms=4,
                label=m + (" (one)" if kind == "single" else " (25%)"),
                **sty,
            )
            for m, kind, sty in lines
        ],
        loc="center",
        ncol=4,
        frameon=False,
        borderpad=0,
        handlelength=1.65,
        columnspacing=1.35,
        handletextpad=0.48,
    )
    save(legend, "legend")
    for model in ("4B", "32B"):
        fig, ax = plt.subplots(figsize=(3.23, 1.62))
        fig.subplots_adjust(left=0.155, bottom=0.24, right=0.96, top=0.96)
        ax.grid(axis="y", color="#DBE1E7", lw=0.5)
        ax.set_ylim(0, 6.5)
        ax.set_yticks(range(0, 7, 2))
        ax.set_xticks(range(4), ["8", "16", "32", "64"])
        ax.set_xlim(-0.15, 3.15)
        ax.set_xlabel("Clients per federation")
        if model == "4B":
            ax.set_ylabel("Call disagreement (%)")
        for m, kind, style in lines:
            y = [report[model][str(k)][m][kind]["pct"] for k in (8, 16, 32, 64)]
            assert max(y) < 6.5
            ax.plot(range(4), y, lw=1.35, ms=4, **style)
        save(fig, model)


# --- Numerical controls for generation ---


def install(root):
    module.ROOT = root / "squad"
    module.OUT = root / "online"

    def setup(cohort):
        a = protocol(ROOT)
        a.target, a.form, a.limit = "4B", "topic", 128
        a.dictionary = common_tokens(a)
        return a

    def prompts(site):
        with np.load(ROOT / "4B_topic" / f"{site % 64:02}.npz") as z:
            assert list(z["ids"]) == [
                u["id"] for u in json.loads((ROOT / "sites.json").read_text())[site % 64]["rows"]
            ]
            return [v.tolist() for v in np.split(z["prompt_ids"], z["prompt_len"].cumsum()[:-1])]

    module.setup = setup
    module.prompts = prompts
    module.load_group = lambda a, q: original_load(a, q % 8)
    return json.loads((root / "split.json").read_text())["start"] // 8


def topic_run(root, policy, audit_only):
    q = install(root)
    assert q >= 8
    if not audit_only:
        import torch
        from transformers import DynamicCache

        module.torch, module.DynamicCache = torch, DynamicCache
        models = llms("4B", torch.bfloat16)
        with torch.inference_mode():
            for drop in (-1, 0, 7):
                case = ("external", q, policy, drop)
                if not (wide_path(*case) / "head7.npz").exists():
                    wide_train(models, case)
    result = wide_pair(("external", q, policy))
    dump(root / "online" / f"{policy}.json", result)
    print(result, flush=True)


def stable_worker(dirs, root, lane, count):
    import torch
    from transformers import DynamicCache

    module.torch, module.DynamicCache = torch, DynamicCache
    module.decode = lambda *args, **kwargs: standard_decode(
        *args, split=True, aligned=True, **kwargs
    )
    models = llms("4B", torch.bfloat16)
    # All workers see the same case list. Never repartition on completed counts.
    pqa = [v for v in wide_cases() if not (v[1] == 0 and v[2] == "Live")]
    original = (setup, prompts, load_group)
    with torch.inference_mode():
        tasks = [(r, k) for k in ("Live", "Frozen", "Uniform") for r in dirs]
        for d in (-1, 0, 7):
            for r, k in tasks[lane::count]:
                q = install(r)
                module.OUT = r / "aligned"
                case = ("external", q, k, d)
                if not (wide_path(*case) / "head7.npz").exists():
                    wide_train(models, case)
        module.setup, module.prompts, module.load_group = original
        module.OUT = root / "aligned"
        for case in pqa[lane::count]:
            if not (wide_path(*case) / "head7.npz").exists():
                wide_train(models, case)


def stable_audit(dirs, root, comparison):
    def audit_case(c, q, k, out, base):
        module.OUT = out
        cases = wide_pair((c, q, k))
        # Comparisons across protocols measure numerical changes, not correctness.
        for row in cases:
            d = row["drop"]
            aligned = wide_path(c, q, k, d)
            module.OUT = base
            standard = wide_path(c, q, k, d)
            module.OUT = out
            count = 0
            for label in ("standard", "aligned"):
                row[label] = dict(tokens=0, calls=0, draft=0)
            for s in range(8):
                if s == d:
                    continue
                for j in range(64):
                    file = f"{s}_{j}.npz"
                    with np.load(aligned / file) as x, np.load(standard / file) as y:
                        count += int(not np.array_equal(x["output"], y["output"]))
                        for label, z in (("standard", y), ("aligned", x)):
                            row[label]["tokens"] += len(z["output"])
                            row[label]["calls"] += int(z["n_calls"])
                            row[label]["draft"] += int(z["n_draft_calls"])
            row["protocol_output_diff"] = count
        return cases

    rows = []
    for c, q, k, d in wide_cases():
        if d == -1:
            rows.extend(audit_case(c, q, k, root / "aligned", comparison))
    for r in dirs:
        q = install(r)
        for k in ("Live", "Frozen", "Uniform"):
            rows.extend(audit_case("external", q, k, r / "aligned", r / "online"))
    assert len(rows) == len({(v["cohort"], v["group"], v["policy"], v["drop"]) for v in rows}) == 66
    dump(root / "stable.json", rows)


def split_decode(*args, **kwargs):
    return standard_decode(*args, split=True, **kwargs)


def catchup_run(rank, aligned=False, split=True):
    import torch
    from transformers import DynamicCache

    module.torch, module.DynamicCache = torch, DynamicCache
    models = llms("4B", torch.bfloat16)
    module.decode = (
        (lambda *args, **kwargs: standard_decode(*args, split=split, aligned=True, **kwargs))
        if aligned
        else split_decode
    )
    with torch.inference_mode():
        cohorts = ("main", "replication")
        cases = [(cohorts[rank // 2], 0, "Live", rank % 2 - 1)]
        if rank % 2:
            cases.append((cohorts[rank // 2], 0, "Live", 7))
        for case in cases:
            if not (wide_path(*case) / "head7.npz").exists():
                wide_train(models, case)


def catchup_audit():
    stats = []
    for c in ("main", "replication"):
        pairs = wide_pair((c, 0, "Live"))
        for row in pairs:
            d = row["drop"]
            for mode, t in [("full", -1), ("fresh", d)]:
                folder = wide_path(c, 0, "Live", t)
                calls, tokens, draft, bonus = 0, 0, 0, 0
                for s in range(8):
                    if s == t:
                        continue
                    for i in range(64):
                        with np.load(folder / f"{s}_{i}.npz") as z:
                            calls += int(z["n_calls"])
                            draft += int(z["n_draft_calls"])
                            tokens += len(z["output"])
                            bonus += int(z["n_catchup"])
                row[mode] = dict(calls=calls, tokens=tokens, draft=draft, catchups=bonus)
        stats.extend(pairs)
    return stats


def expansion_main():
    """Operate on four independent 64-topic blocks after the reference SQuAD run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("action")
    parser.add_argument(
        "phase",
        choices=[
            "prepare",
            "data",
            "scale",
            "main",
            "analysis",
            "multi",
            "position",
            "signed",
            "budget",
            "transport",
            "summary",
            "online",
            "online-audit",
            "catchup",
            "catchup-audit",
            "aligned",
            "aligned-audit",
            "verifier",
            "verifier-audit",
            "stable",
            "stable-audit",
        ],
    )
    parser.add_argument("--root", type=Path, default=Path("expansion"))
    parser.add_argument("--topics", type=Path, default=Path("topics"))
    parser.add_argument("--policy", type=Path, default=Path("policy"))
    parser.add_argument("--out", type=Path, default=Path("comparison"))
    parser.add_argument("--block", type=int, choices=range(4))
    parser.add_argument("--model", choices=["4B", "32B"])
    parser.add_argument("--jobs", type=int, default=16)
    parser.add_argument("--world", type=int, default=4)
    parser.add_argument(
        "--lanes", type=int, default=1, help="Concurrent workers per GPU for stable only"
    )
    parser.add_argument("--rank", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--rule", choices=list(RULES))
    a = parser.parse_args()
    a.root.mkdir(exist_ok=True, parents=True)
    dirs = [a.root / f"block_{i}" for i in range(4)]
    chosen = [a.block] if a.block is not None else list(range(4))
    models = [a.model] if a.model else ["4B", "32B"]
    devices = os.environ.get("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(a.world)))).split(",")

    def child(item):
        rank, extra = item
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            "expansion",
            a.phase,
            "--root",
            str(a.root),
            "--topics",
            str(a.topics),
            "--policy",
            str(a.policy),
            "--out",
            str(a.out),
            "--world",
            str(a.world),
            "--rank",
            str(rank),
            *extra,
        ]
        subprocess.run(
            cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[rank % len(devices)]), check=True
        )

    def launch_children(items):
        if a.world < 1 or len(set(devices[: a.world])) < a.world:
            raise ValueError("Check --world")
        with ThreadPoolExecutor(a.world) as pool:
            list(pool.map(child, items))

    if a.phase in ("stable", "stable-audit"):
        module.POLICY = a.policy.resolve()
        total = a.lanes * a.world
        if a.rank is not None:
            return stable_worker(dirs, a.root, a.rank, total)
        if a.phase == "stable":
            if a.world < 1 or a.lanes < 1 or len(set(devices[: a.world])) < a.world:
                raise ValueError("Check --world and --lanes")
            devices = devices[: a.world]
            with ThreadPoolExecutor(total) as pool:
                list(pool.map(child, [(i, ["--lanes", str(a.lanes)]) for i in range(total)]))
        return stable_audit(dirs, a.root, a.out)
    if a.phase in ("data", "prepare"):
        if a.rank is not None:
            module.ROOT = dirs[a.block] / "squad"
            cfg = protocol(ROOT)
            cfg.target, cfg.form, cfg.limit = a.model, "topic", 128
            cfg.sites, cfg.gpu, cfg.world = 64, a.rank, a.world
            return extract(cfg)
        for i in chosen:
            prepare_heldout(a.topics, dirs[i], 64 * (1 + i), 64)
            if a.phase == "data":
                for m in models:
                    launch_children(
                        [(rank, ["--block", str(i), "--model", m]) for rank in range(a.world)]
                    )
        return
    if a.phase in ("online", "online-audit"):
        if a.rank is not None:
            return topic_run(dirs[a.block], a.rule, False)
        for policy in ("Live", "Frozen", "Uniform"):
            if a.phase == "online-audit":
                for i in chosen:
                    topic_run(dirs[i], policy, True)
            else:
                launch_children(
                    [(i % a.world, ["--block", str(i), "--rule", policy]) for i in chosen]
                )
        return
    if a.phase in (
        "catchup",
        "catchup-audit",
        "aligned",
        "aligned-audit",
        "verifier",
        "verifier-audit",
    ):
        module.POLICY = a.policy.resolve()
        mode = a.phase.split("-")[0]
        module.OUT = a.root / mode
        OUT.mkdir(exist_ok=True)
        if a.rank is not None:
            return catchup_run(a.rank, mode in ("aligned", "verifier"), mode != "verifier")
        if a.phase == mode:
            launch_children([(i, []) for i in range(4)])
        split = catchup_audit()
        module.OUT = a.out
        return dump(
            a.root / mode / (mode + ".json"),
            {("split" if mode == "catchup" else mode): split, "standard": catchup_audit()},
        )
    if a.phase == "transport":
        return run_transport(dirs, a.root)
    if a.phase == "budget":
        return run_budget(dirs, a.root, a.jobs)
    if a.phase == "signed":
        return run_signed(dirs, a.policy, a.topics, a.out, a.out, a.jobs)
    if a.phase == "position":
        return run_positions(dirs, a.policy, a.out, a.jobs)
    if a.phase == "summary":
        sizes = {}
        for model in models:
            dump(a.root / (model + ".json"), merge(dirs, model))
            sizes[model] = scale(dirs, model)
            dump(a.root / ("scale_" + model + ".json"), sizes[model])
        if len(models) == 2:
            dump(a.root / "dissection.json", dissection(dirs, a.out))
            plot_size(sizes, a.root)
        return
    for i in chosen:
        for model in models:
            if a.phase == "scale":
                run_scale(dirs[i], model, a.jobs)
            else:
                external(dirs[i], model, a.jobs, a.phase)


# --- Crossed optimizers, transfer and ablations ---


def study_native_train(models, case, a, mode):
    _, q, name, d = case
    dest = wide_path(*case)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "head7.npz").exists():
        return
    A = np.zeros((8, 128, 128))
    B = np.zeros((8, 128, 8))
    mass = np.zeros(8)
    w = None
    advance = new_rounds(a)
    ps = {s: prompts(8 * q + s) for s in range(8) if s != d}
    start = time.time()
    for r in range(8):
        for s in ps:
            rows = []
            for idx in wide_indices(q, s, r):
                path = dest / f"{s}_{idx}.npz"
                if not path.exists():
                    y, meta, features = decode(
                        models,
                        ps[s][idx],
                        a,
                        w,
                        initial=r == 0,
                        split=mode in ("split", "aligned"),
                        aligned=mode in ("verifier", "aligned"),
                    )
                    save(
                        path,
                        **features,
                        output=np.array(y),
                        **{"n_" + k: v for k, v in meta.items()},
                    )
                with np.load(path) as z:
                    rows.append({k: z[k] for k in ("x", "y", "prob")})
            g, b = make_block(rows, r, s, group=q)
            hit = predict(g, b[2], w, a) == g["y"]
            obs = schedule(hit, b[3], 4, True, True)[1]
            assert obs[b[4]].all()
            ix, wt = stratify(
                b[4],
                (~hit) & obs if name == "Live" else g["y"] != 0,
                a.frac,
                name.lower(),
                a.share,
            )
            da, db = stats(g, ix, a, wt)
            A[s] += da
            B[s] += db
            mass[s] += wt.sum()
        w = advance(w, A, B, mass, a)
        ck = dest / f"head{r}.npz"
        if ck.exists():
            with np.load(ck) as z:
                assert np.array_equal(z["w"], w)
        else:
            save(ck, w=w)
        print(
            time.ctime(),
            a.update,
            mode,
            case,
            r + 1,
            round(time.time() - start, 1),
            flush=True,
        )


def study_native_iterative_trace(c, q, name, d, a):
    """Rebuild schedule in client/stage order and verify every stored head."""
    folder = wide_path(c, q, name, d)
    feats = {"x": [], "y": [], "prob": []}
    outputs = {}
    rows_at = {}
    blocks = []
    L = np.zeros((8, 80), int)
    offset = 0
    for r in range(8):
        for s in range(8):
            if s == d:
                blocks.append((r, s, None, None, None))
                continue
            rows = []
            for idx in wide_indices(q, s, r):
                with np.load(folder / f"{s}_{idx}.npz") as z:
                    row = {k: z[k] for k in feats}
                    outputs[s, idx] = z["output"]
                L[s, idx] = len(row["y"])
                rows.append(row)
                rows_at[s, idx] = row
            g, b = make_block(rows, r, s, group=q)
            blocks.append((r, s, b[2] + offset, b[3], b[4]))
            for k in feats:
                feats[k].append(g[k])
            offset += len(g["y"])
    tape = {k: np.concatenate(v) for k, v in feats.items()}
    tape.update(L=L, test=np.array([], int))
    trace = []
    fit = simulate(tape, a, blocks, RULES[name], drop=d, trace=trace, fedavg=True)
    for r, head in enumerate(trace):
        with np.load(folder / f"head{r}.npz") as z:
            assert np.array_equal(z["w"], head), (c, q, name, d, r)
    return tape, blocks, fit, outputs, rows_at


def study_native_check(a, c, q, name):
    ev = load_group(a, q)
    g, b, hist, original, features = study_native_iterative_trace(c, q, name, -1, a)
    if name == "Live":
        keep, mut, _ = retention_plan(g, a, b)
        packs = [pack_client(g, i, b, keep, mut) for i in range(8)]
    result = []
    for d in (0, 7):
        _, _, fresh, new, rows = study_native_iterative_trace(c, q, name, d, a)
        ref = simulate(g, a, b, RULES[name], drop=d, fedavg=True)
        order = np.concatenate([t[2] for t in sorted(b, key=lambda x: (x[1], x[0])) if t[1] != d])
        if name == "Live":
            ordered = [[] for _ in range(8)]
            w, wt, _ = replay_bytes(
                [p if i != d else None for i, p in enumerate(packs)],
                0,
                q,
                d,
                a,
                fedavg=True,
                ordered=ordered,
            )
            assert np.array_equal(wt, ref["wt"][order])
            for i in range(8):
                if i != d:
                    assert np.array_equal(order[np.concatenate(ordered[i])], ref["ids"][i])
        else:
            w = refit_average(g, a, b, hist, d, preserve=True)
            assert np.array_equal(hist["wt"][order], ref["wt"][order])
        assert np.array_equal(w, ref["W"])
        dif = drift = calls = draft = tokens = 0
        for key, y in new.items():
            same = np.array_equal(original[key], y)
            changed = any(not np.array_equal(features[key][k], rows[key][k]) for k in rows[key])
            if key[1] in wide_indices(q, key[0], 0):
                assert same and not changed
            dif += int(not same)
            drift += int(same and changed)
            with np.load(wide_path(c, q, name, d) / f"{key[0]}_{key[1]}.npz") as z:
                calls += int(z["n_calls"])
                draft += int(z["n_draft_calls"])
                tokens += len(y)
        valid = ev["evsite"] != d
        left, right = [summarize_pred(ev, a, x)[2][valid] for x in (w, fresh["W"])]
        assert len(new) == 448 and len(left) == 112
        result.append(
            dict(
                cohort=c,
                group=q,
                policy=name,
                drop=d,
                n=len(new),
                output_diff=dif,
                same_output_feature_diff=drift,
                exact_fixed=True,
                exact_regenerated=bool(np.array_equal(w, fresh["W"])),
                heldout_n=len(left),
                heldout_call_diff=int((left != right).sum()),
                calls=calls,
                draft=draft,
                tokens=tokens,
            )
        )
    return result


def study_cross_fit(a, g, b):
    methods = MATRIX_METHODS
    result = {}
    for m in methods:
        a.update = m
        hist = simulate(g, a, b, RULES["Live"], fedavg=m != "Fed3R")
        total = Counter()
        for d in range(8):
            a.update = m
            ref = simulate(g, a, b, RULES["Live"], fedavg=m != "Fed3R", drop=d)
            valid = g["evsite"] != d
            total["pairs"] += int(valid.sum())
            for fitter in methods:
                a.update = fitter
                if fitter == "Fed3R":
                    x, y = [fixed_head(z, (d,), a) for z in (hist, ref)]
                else:
                    x, y = [refit_average(g, a, b, z, d, preserve=True) for z in (hist, ref)]
                if m == fitter:
                    assert np.array_equal(y, ref["W"])
                left, right = [summarize_pred(g, a, w)[2][valid] for w in (x, y)]
                total[fitter] += int((left != right).sum())
        result[m] = total
    return result


def study_math_prepare(arrow_dir):
    import pyarrow.ipc as ipc
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(modelref("0.6B"), revision=REVS["0.6B"])

    def questions(split):
        if arrow_dir:
            return (
                ipc.open_stream(str(arrow_dir / f"gsm8k-{split}.arrow"))
                .read_all()["question"]
                .to_pylist()
            )
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            "openai/gsm8k",
            f"main/{split}-00000-of-00001.parquet",
            repo_type="dataset",
            revision="740312add88f781978c0658806c59bc2815b9866",
        )
        return pq.read_table(path, columns=["question"])["question"].to_pylist()

    def prompt(q):
        return tok.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "Solve the following math problem. Show your work briefly and end with the final numeric answer.\n\n"
                    + q,
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    rng = np.random.default_rng(515)
    sites = [[] for _ in range(80)]
    used = set()
    norm = lambda x: " ".join(x.casefold().split())
    holdout = set(map(norm, questions("test")))
    vocab = Counter()
    for split, n in [("train", 64), ("test", 16)]:
        rows = questions(split)
        pool = []
        for i, q in enumerate(rows):
            key = norm(q)
            if key in used or (split == "train" and key in holdout):
                continue
            used.add(key)
            ids = tok.encode(prompt(q), add_special_tokens=False)
            pool.append(dict(id=split + "_" + str(i), tokens=ids))
        rng.shuffle(pool)
        for row in pool[80 * n :]:
            if split == "train":
                vocab.update(row["tokens"])
        chosen = sorted(pool[: 80 * n], key=lambda r: len(r["tokens"]))
        assert len(chosen) == 80 * n
        for i in range(8):
            block = chosen[10 * i * n : 10 * (i + 1) * n]
            rng.shuffle(block)
            for group in range(10):
                sites[group * 8 + i].extend(block[n * group : n * (group + 1)])
    assert all(len(s) == 80 for s in sites) and len(set(z["id"] for s in sites for z in s)) == 6400
    dump(ROOT / "sites.json", sites)
    dump(
        ROOT / "dictionary.json",
        {v + "_math": [int(i) for i, _ in vocab.most_common(36)] for v in ["4B", "32B"]},
    )


def study_math_collect(rank, v):
    import torch

    sites = json.loads((ROOT / "sites.json").read_text())
    tok, net, target = llms(v)
    start = time.time()
    for s in range(rank, 80, 4):
        path = ROOT / (v + "_math") / f"{s:02}.npz"
        if path.exists():
            continue
        ps = [z["tokens"] for z in sites[s]]
        order = sorted(range(80), key=lambda j: len(ps[j]))
        blocks = {}
        with torch.inference_mode():
            for st in range(0, 80, 20):
                batch = order[st : st + 20]
                xs = [ps[j] for j in batch]
                ys = target_tape(tok, target, xs, 128)
                u = draft_tape(tok, net, xs, ys)
                offset = 0
                for j, y in zip(batch, ys):
                    blocks[j] = dict(
                        y=np.asarray(y, dtype="int32"),
                        **{"shared_" + k: a[offset : offset + len(y)] for k, a in u.items()},
                    )
                    offset += len(y)
        save(
            path,
            ids=np.array([x["id"] for x in sites[s]]),
            limit=np.array(128),
            prompt_ids=np.concatenate(ps),
            prompt_len=np.array(list(map(len, ps))),
            lens=np.array([len(blocks[j]["y"]) for j in range(80)]),
            **{k: np.concatenate([blocks[j][k] for j in range(80)]) for k in blocks[0]},
        )
        print(v, s, round(time.time() - start, 1), flush=True)


# All per-stage statistics below are accumulated in the original sample order.
def study_feedback(g, a, b):
    """Fed3R Live, deletion after 2 or 7 stages. Compare fresh vs repaired history."""
    a.update = "Fed3R"
    rule = RULES["Live"]
    history = simulate(g, a, b, rule)

    def unpack(log):
        rec = {}
        pos = [0] * 8
        for r, s, ids, _, _ in b:
            n = int(log["mask"][ids].sum())
            ix = np.asarray(log["ids"][s][pos[s] : pos[s] + n], int)
            pos[s] += n
            rec[r, s] = (ix, log["wt"][ix])
        return rec

    hist = unpack(history)
    result = Counter()
    for d in range(8):
        trace = []
        fresh = unpack(simulate(g, a, b, rule, drop=d, trace=trace))
        valid = g["evsite"] != d

        def calls(w, valid=valid):
            return summarize_pred(g, a, w)[2][valid]

        for cut in (2, 7):
            A = np.zeros((8, D, D))
            B = np.zeros((8, D, C))
            cleanA = np.zeros_like(A)
            cleanB = np.zeros_like(B)
            w = None  # assigned at the end of each stage before continued collection
            changed = False
            for r, s, ids, ln, rand in b:
                if s != d:
                    ix, wt = fresh[r, s]
                    if r < cut:
                        take, mass = hist[r, s]
                    else:
                        hit = predict(g, ids, w, a) == g["y"][ids]
                        seen = schedule(hit, ln, a.k, True, True)[1]
                        assert seen[rand].all()
                        z, mass = stratify(rand, seen & ~hit, a.frac, rule, a.share)
                        take = ids[z]
                        changed |= not (np.array_equal(take, ix) and np.array_equal(mass, wt))
                    u, v = stats(g, take, a, mass)
                    A[s] += u
                    B[s] += v
                    # Repair only the prefix. Keep exactly what the stale model collected later.
                    if r < cut:
                        u, v = stats(g, ix, a, wt)
                    cleanA[s] += u
                    cleanB[s] += v
                if s == 7:
                    w = solve(A.sum(0), B.sum(0), a)
                    if r + 1 == cut:
                        assert np.array_equal(solve(cleanA.sum(0), cleanB.sum(0), a), trace[r])
                        same = calls(w).sum() == calls(trace[r]).sum()
            if cut == 7:
                result.update(
                    deletions=1, same_total=int(same), same_total_new_log=int(same and changed)
                )
            else:
                diff = int(
                    (calls(solve(cleanA.sum(0), cleanB.sum(0), a)) != calls(trace[-1])).sum()
                )
                result.update(affected=int(diff > 0), queries=diff, pairs=int(valid.sum()))
    return dict(result)


def study_case(task):
    t, policy, comparison, dirs, output = task
    c, v, q, j = t
    module.POLICY = policy
    module.OUT = comparison
    if c == "external":
        module.TOPICS = dirs[q // 8 - 1] / "squad"
        a, g, b = extended_data(*t)
    else:
        a, g, b = matrix_data(*t)
    h, safe = safe_data(g, a, b)
    blocks = plan(h, j)
    out = {"key": t, "feedback": study_feedback(g, a, blocks), "methods": {}}

    def priorities(draw=None):
        batch = []
        for r, s, ids, ln, rand in b:
            keys = [515, j, s + 8 * q, r, 7] + ([] if draw is None else [701, draw])
            perm = np.random.default_rng(keys).permutation(len(ids))
            batch.append((r, s, ids, ln, perm, safe[ids], max(2, int(safe[ids[rand]].sum()) // 4)))
        return batch

    default = priorities()
    draws = [priorities(i) for i in range(16)] if c == "external" or v == "4B" else []
    for m in MATRIX_METHODS:
        a.update = m

        def fit(log, pool, rule="frozen", drop=-1, detail=False, *, m=m):
            return visibility_run(
                g, a, log, pool, rule, m != "Fed3R", drop, with_stats=detail, advance=new_rounds(a)
            )

        rec = {}
        if c != "external":
            for pool in ["observed", "safe"]:
                for rule in ["uniform", "frozen", "live"] if v == "4B" else ["frozen"]:
                    _, seen, chosen = fit(default, pool, rule)
                    history = fit(default, pool, rule, detail=True)
                    counts = Counter()
                    for d in range(8):
                        new = fit(default, pool, rule, d, True)
                        surv = g["site"] != d
                        if (new["mask"] & ~seen).any():
                            counts["unseen"] += 1
                        elif (new["mask"] ^ (chosen & surv)).any():
                            counts["seen_changed"] += 1
                        elif not np.array_equal(new["wt"][surv], history["wt"][surv]):
                            counts["weights_only"] += 1
                        else:
                            counts["same"] += 1
                    rec[pool + "_" + rule] = dict(counts)
        for pool in ("observed", "safe"):
            if draws:
                rec[pool] = float(np.mean([score_tpc(g, a, fit(log, pool)[0]) for log in draws]))
        out["methods"][m] = rec
    dump(output / "rows" / ("_".join(map(str, t)) + ".json"), out)
    return out


def study_report(rows, output):
    results = {}
    for cohort in ("PolicyQA", "external"):
        group = [r for r in rows if (r["key"][0] == "external") == (cohort == "external")]
        results[cohort] = dict(sum((Counter(r["feedback"]) for r in group), Counter()))
    results["visibility"] = {}
    results["pools"] = {}
    for m in MATRIX_METHODS:
        vis = {}
        for key in (
            "observed_uniform",
            "observed_frozen",
            "observed_live",
            "safe_uniform",
            "safe_frozen",
            "safe_live",
        ):
            vis[key] = sum(
                r["methods"][m][key].get("unseen", 0)
                for r in rows
                if r["key"][0] != "external" and r["key"][1] == "4B"
            )
        results["visibility"][m] = vis
        for c, v in (
            ("main", "4B"),
            ("replication", "4B"),
            ("external", "4B"),
            ("external", "32B"),
        ):
            src = [r["methods"][m] for r in rows if tuple(r["key"][:2]) == (c, v)]
            results["pools"].setdefault(c + "/" + v, {})[m] = {
                k: np.mean([z[k] for z in src]) for k in ("observed", "safe")
            }
    results["mechanism"] = dict(
        sum(
            (
                Counter(z["observed_frozen"])
                for r in rows
                if r["key"][0] != "external"
                for z in r["methods"].values()
            ),
            Counter(),
        )
    )
    dump(output / "study.json", results)


def study_main():
    p = argparse.ArgumentParser()
    p.add_argument("action")
    p.add_argument(
        "phase",
        choices=["cpu", "cross", "ablation", "factorial", "factorial-audit", "math", "math-audit"],
    )
    p.add_argument("--policy", type=Path, default=Path("policy"))
    p.add_argument("--out", type=Path, default=Path("comparison"))
    p.add_argument("--root", type=Path, default=Path("expansion"))
    p.add_argument("--dest", type=Path, default=Path("study"))
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--rank", type=int)
    p.add_argument("--model", choices=["4B", "32B"])
    p.add_argument("--gsm-data", type=Path)
    a = p.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    if a.phase not in ("cpu", "cross", "ablation"):
        return study_extra(a)
    dirs = [a.root / f"block_{i}" for i in range(4)]
    tasks = [
        ((c, v, q, j), a.policy, a.out, dirs, a.dest)
        for c, start, end, k in (
            ("main", 0, 5, 3),
            ("replication", 0, 2, 10),
            ("external", 8, 40, 3),
        )
        for q in range(start, end)
        for v in ("4B", "32B")
        for j in range(k)
    ]
    if a.phase == "ablation":
        return study_ablation_report(tasks, a)
    if a.phase == "cross":
        with ProcessPoolExecutor(a.jobs) as pool:
            rows = list(pool.map(study_cross_case, [t for t in tasks if t[0][0] == "external"]))
        scores = {}
        for v in ("4B", "32B"):
            same = [r for model, r in rows if model == v]
            assert len(same) == 96
            scores[v] = {
                m: {
                    fit: 100 * sum(r[m][fit] for r in same) / sum(r[m]["pairs"] for r in same)
                    for fit in MATRIX_METHODS
                }
                for m in MATRIX_METHODS
            }
        return dump(a.dest / "cross.json", scores)
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(study_case, tasks))
    study_report(rows, a.dest)


def study_math_case(t):
    root, v, q, j = t
    module.ROOT = root
    a = protocol(root)
    a.target, a.form, a.limit = v, "math", 128
    g = load_group(a, q)
    h, _ = safe_data(g, a, plan(g, j))
    b = plan(h, j)
    test = g["test"]
    result = {"original": score_tpc(g, a, None), "methods": {}}
    keep, mut, _ = retention_plan(h, a, b)
    packets = [pack_client(h, i, b, keep, mut) for i in range(8)]
    for m in MATRIX_METHODS:
        a.update = m
        avg = m != "Fed3R"
        scores = {}
        for policy in ("Frozen", "Live"):
            rule = RULES[policy]
            hist = simulate(g, a, b, rule, fedavg=avg)
            scores[policy] = score_tpc(g, a, hist["W"])
            if not avg and policy == "Frozen":
                pred = np.zeros(len(test), int)
                for i in range(8):
                    sel = g["site"][test] == i
                    pred[sel] = predict(g, test[sel], solve(hist["A"][i], hist["B"][i], a), a)
                result["local"] = len(test) / schedule(pred == g["y"][test], g["evlens"]).sum()
            diff = exact = stale_exact = 0
            for d in range(8):
                ref = simulate(g, a, b, rule, drop=d, fedavg=avg)
                stale = (
                    refit_average(g, a, b, hist, d, preserve=True)
                    if avg
                    else fixed_head(hist, (d,), a)
                )
                w = stale
                if policy == "Live":
                    w = replay_bytes(
                        [x if i != d else None for i, x in enumerate(packets)],
                        j,
                        q,
                        d,
                        a,
                        fedavg=avg,
                    )[0]
                assert np.array_equal(w, ref["W"])
                exact += 1
                stale_exact += int(np.array_equal(stale, ref["W"]))
                valid = g["evsite"] != d
                diff += int(
                    np.count_nonzero(
                        (summarize_pred(g, a, stale)[2] != summarize_pred(g, a, w)[2]) & valid
                    )
                )
            scores[policy + "_exact"] = exact
            scores[policy + "_fixed"] = stale_exact
            scores[policy + "_diff"] = diff
        result["methods"][m] = scores
    dump(root / "scores" / f"{v}_{q}_{j}.json", result)
    return result


def study_math_report(a, root):
    summary = {}
    for v in [a.model] if a.model else ["4B", "32B"]:
        tasks = [(root, v, q, j) for q in range(10) for j in range(3)]
        with ProcessPoolExecutor(a.jobs) as pool:
            rows = list(pool.map(study_math_case, tasks))
        report = {k: np.mean([r[k] for r in rows]) for k in ("original", "local")}
        for m in MATRIX_METHODS:
            z = [r["methods"][m] for r in rows]
            report[m] = {
                k: (np.mean if k in ("Frozen", "Live") else sum)([r[k] for r in z]) for k in z[0]
            }
            report[m]["live_diff_pct"] = 100 * report[m]["Live_diff"] / (len(rows) * 8 * 112)
        summary[v] = report
    dump(a.dest / ("math" + ("_" + a.model if a.model else "") + ".json"), summary)


def study_native_tasks():
    return [
        (m, mode, c)
        for m in MATRIX_METHODS[:-1]
        for mode in ("standard", "split", "verifier", "aligned")
        for c in ("main", "replication")
    ]


def study_native_read(t):
    root, policy, m, mode, c = t[:5]
    module.POLICY = policy
    module.OUT = t[5] if m == "Fed3R" else root / m / mode
    if m == "Fed3R":
        return wide_pair((c, 0, "Live"))
    cfg = setup(c)
    cfg.update = m
    return study_native_check(cfg, c, 0, "Live")


def study_extra(a):
    module.POLICY = a.policy.resolve()
    root = a.dest / "gsm" if a.phase.startswith("math") else a.dest / "native"
    if a.rank is not None:
        if a.phase == "math":
            module.ROOT = root
            return study_math_collect(a.rank, a.model)
        import torch
        from transformers import DynamicCache

        module.torch, module.DynamicCache = torch, DynamicCache
        models = llms("4B", torch.bfloat16)
        with torch.inference_mode():
            for m, mode, c in study_native_tasks()[a.rank :: 4]:
                module.OUT = root / m / mode
                cfg = setup(c)
                cfg.update = m
                for d in (-1, 0, 7):
                    study_native_train(models, (c, 0, "Live", d), cfg, mode)
        return
    if a.phase in ("math", "factorial"):
        if a.phase == "math":
            module.ROOT = root
            if not (root / "sites.json").exists():
                study_math_prepare(a.gsm_data)
        devices = os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
        assert len(set(devices[:4])) == 4

        def launch(i):
            for model in ([a.model] if a.model else ["4B", "32B"]) if a.phase == "math" else ["4B"]:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "study",
                        a.phase,
                        "--policy",
                        str(a.policy),
                        "--dest",
                        str(a.dest),
                        "--rank",
                        str(i),
                        "--model",
                        model,
                    ],
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices[i]),
                    check=True,
                )

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(launch, range(4)))
    if a.phase.startswith("math"):
        return study_math_report(a, root)
    tasks = [(root, a.policy, *t) for t in study_native_tasks()]
    # Reuse the four original Fed3R runs from wide and the expansion commands.
    for mode, src in (
        ("standard", a.out),
        ("split", a.root / "catchup"),
        ("verifier", a.root / "verifier"),
        ("aligned", a.root / "aligned"),
    ):
        for c in ("main", "replication"):
            tasks.append((src.parent, a.policy, "Fed3R", mode, c, src))
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(study_native_read, tasks))
    result = {}
    for t, row in zip(tasks, rows):
        mode = t[3]
        assert {x["drop"] for x in row} == {0, 7} and all(
            x["n"] == 448 and x["exact_fixed"] for x in row
        )
        s = result.setdefault(mode, Counter())
        for x in row:
            s.update(
                tests=1,
                **{
                    k: int(x[k])
                    for k in ("output_diff", "same_output_feature_diff", "exact_regenerated", "n")
                },
            )
    dump(a.dest / "factorial.json", result)


def study_cross_case(task):
    t, _, _, dirs, _ = task
    module.TOPICS = dirs[t[2] // 8 - 1] / "squad"
    a, g, orig = extended_data(*t)
    h, _ = safe_data(g, a, orig)
    return t[1], study_cross_fit(a, g, plan(h, t[-1]))


def study_ablation_case(task):
    t, policy, comparison, dirs, output = task
    c, v, q, j = t
    root = dirs[q // 8 - 1] if c == "external" else comparison
    row = position_job(
        (root, v, q, j, c, policy, comparison, output / "position", MATRIX_METHODS, ())
    )
    result = {}
    for m in MATRIX_METHODS:
        score = row["scores"][m]
        s = {"move_gain": score["move"]["tpc"] - score["prefix"]["tpc"]}
        if c == "external":
            b = budget_job((root, v, q, j, m, output / "budget"))["budgets"]
            default = json.loads(
                (root / "external" / "matrix_rows" / f"external_{v}_{q}_{j}_{m}.json").read_text()
            )["arms"]["Live"]
            assert b["0.0625"]["pairs"] == default["pairs"] == 896
            s.update(
                low=b["0.0625"]["mismatch"],
                standard=default["diff"],
                full_error=b["1.0"]["max_relative"],
                full_diff=b["1.0"]["mismatch"],
            )
        result[m] = s
    return c, v, result


def study_ablation_report(tasks, a):
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(study_ablation_case, tasks))
    result = {}
    for c in ("PolicyQA", "external"):
        for v in ("4B", "32B"):
            same = [
                row
                for panel, model, row in rows
                if (panel == "external") == (c == "external") and model == v
            ]
            for m in MATRIX_METHODS:
                x = [r[m] for r in same]
                stats = {"move_gain": np.mean([z["move_gain"] for z in x])}
                if c == "external":
                    stats.update(
                        ratio=sum(z["low"] for z in x) / sum(z["standard"] for z in x),
                        max_error=max(z["full_error"] for z in x),
                        full_diff=sum(z["full_diff"] for z in x),
                    )
                result[c + "/" + v + "/" + m] = stats
    dump(a.dest / "ablation.json", result)


# --- Token correction, timing and serving ---


def token_main():
    """Token calibration, fresh removal and serving. Use a separate process for each worker."""
    import platform
    import struct

    parser = argparse.ArgumentParser(description=token_main.__doc__)
    parser.add_argument(
        "action", choices=["fit", "timing", "native", "service", "audit", "trace", "precision"]
    )
    parser.add_argument("--root", type=Path, default=Path("expansion"))
    parser.add_argument("--policy", type=Path, default=Path("policy"))
    parser.add_argument("--study", type=Path, default=Path("study"))
    parser.add_argument("--dest", type=Path, default=Path("token"))
    parser.add_argument("--model", choices=["4B", "32B"], required=True)
    parser.add_argument("--worker", type=int, choices=range(4))
    parser.add_argument("--pair", choices=["bf-fp", "fp-fp", "fp-bf"])
    parser.add_argument("--departure", choices=["all", "first", "audit", "serve"])
    args = parser.parse_args(sys.argv[2:])
    module.POLICY = args.policy
    RUN = RES = args.dest
    MODEL = args.model
    K = 2048
    PHASE = "native" if MODEL == "4B" else "native32"
    cases = [("main", 0), ("external", 8)] if MODEL == "4B" else [("external", 8), ("math", 0)]
    assign = [
        ("frozen", "standard"),
        ("frozen", "aligned"),
        ("live", "standard"),
        ("live", "aligned"),
    ]
    base_step = module.step
    DT = np.dtype([("id", "<u2"), ("y", "u1"), ("keys", "<u2", 8), ("p", "<f8", 8)])
    HDR = struct.Struct("<HHH")

    def source(c, v, q, s):
        if c == "external":
            return (
                args.root
                / f"block_{q // 8 - 1}"
                / "squad"
                / (v + "_topic")
                / f"{8 * (q % 8) + s:02}.npz"
            )
        if c == "math":
            return args.study / "gsm" / (v + "_math") / f"{8 * q + s:02}.npz"
        return POLICY / (v + "_qa") / f"{8 * q + s:02}.npz"

    def inputs(t):
        c, v, q, j = t
        module.TOPICS = source(c, v, q, 0).parents[1]
        a, g, b = extended_data(c, v, q, j)
        top = []
        for s in range(8):
            with np.load(source(c, v, q, s)) as z:
                assert np.array_equal(z["lens"], g["L"][s])
                top.append(z["shared_top"][:, :8].astype("int64"))
        h, _ = safe_data(g, a, b)
        return a, g, np.concatenate(top), simulate(g, a, plan(h, j), "frozen")

    def tasks():
        return [("external", MODEL, q, j) for q in range(8, 40) for j in range(3)]

    def update(bank, mass, W, r, alg):
        assert alg == "direct"
        return direct(bank)

    def mapping(seed):
        return np.random.default_rng(seed).integers(0, K, 160000)

    def read(p):
        return json.loads(p.read_text())

    def write(p, x):
        p.parent.mkdir(exist_ok=True, parents=True)
        tmp = p.with_suffix(".tmp" + str(os.getpid()))
        tmp.write_text(json.dumps(x, indent=1, allow_nan=False, default=lambda v: v.tolist()))
        tmp.replace(p)

    def stats(p, y, keys, w):
        assert (y >= 0).all()
        return np.stack(
            [
                np.bincount(keys.ravel(), weights=(z * w[:, None]).ravel(), minlength=K)
                for z in (np.eye(8)[y] - p, p * (1 - p))
            ]
        )

    def direct(bank):
        d, h = bank.sum(0)
        return d / (h + 4)

    def pred(p, k, W, cap):
        r = (np.log(np.maximum(p, 1e-30)) + W[k]).argmax(1)
        return np.where(p[:, 0] - p[np.arange(len(p)), r] <= cap, r, 0)

    def archive(a, g, k, b, kind):
        packets = []
        for r, s, ix, ln, rand in b:
            i = ix[rand]
            p = g["prob"][i]
            y = g["y"][i]
            keys = k[i]
            n = len(i)
            assert n < 65536 and np.all(y >= 0)
            m = np.arange(n)
            change = (p[:, 0] - p[m, np.maximum(y, 1)] <= a.gap) & (r != 0)
            change &= np.any((keys != keys[:, :1]) & (p[:, :1] - p <= a.gap), axis=1)
            # A non-leading target sharing the leading bucket can never overtake it.
            change &= (y == 0) | (keys[m, y] != keys[:, 0])
            fixed = (y != 0) & ~change
            if kind == "full":
                keep = np.ones(n, bool)
            elif kind == "compact":
                may = fixed | change
                keep = change.copy()
                keep[cover_indices(m, may, fixed, a.frac, a.share)] = True
            elif kind == "quota":
                u = min(n, max(2, int(n * a.frac)))
                keep = change.copy()
                for cls in (fixed, ~(change | fixed)):
                    keep[np.flatnonzero(cls)[:u]] = True
            elif kind == "frozen":
                keep = np.zeros(n, bool)
                keep[stratify(m, y != 0, a.frac, "frozen", a.share)[0]] = True
            else:
                raise ValueError(kind)
            z = np.empty(keep.sum(), DT)
            z["id"] = m[keep]
            z["y"] = y[keep]
            z["keys"] = keys[keep]
            z["p"] = p[keep]
            packets.append(HDR.pack(n, int(((~keep) & (y != 0)).sum()), len(z)) + z.tobytes())
        return packets

    def unpack(packet, W, a, live):
        n, missing, count = HDR.unpack_from(packet)
        z = np.frombuffer(packet, dtype=DT, offset=HDR.size, count=count)
        y = z["y"]
        p = z["p"]
        keys = z["keys"]
        fail = pred(p, keys, W, a.gap) != y if live else y != 0
        e = int(fail.sum()) + missing
        u = min(n, max(2, int(n * a.frac)))
        ne = min(e, max(u - n + e, min(u - 1, max(1, round(u * a.share))))) if n else 0
        nc = u - ne
        sel = np.r_[np.flatnonzero(fail)[:ne], np.flatnonzero(~fail)[:nc]]
        assert len(sel) == u
        w = np.r_[np.full(ne, e / max(1, ne)), np.full(nc, (n - e) / max(1, nc))]
        return z["id"][sel], w, stats(p[sel], y[sel], keys[sel], w)

    def replay(packets, a, drop, alg, live):
        clients = [s for s in range(8) if s not in drop]
        bank = np.zeros((len(clients), 2, K))
        mass = np.zeros(len(clients))
        W = np.zeros(K)
        trace = []
        for r in range(8):
            records = []
            for i, s in enumerate(clients):
                ids, w, H = unpack(packets[8 * r + s], W, a, live)
                bank[i] += H
                mass[i] += w.sum()
                records.append((ids, w))
            W = update(bank, mass, W, r, alg)
            trace.append((records, W))
        return trace

    def equal(ref, obs):
        assert len(ref) == len(obs) == 8
        for (r, W), (s, U) in zip(ref, obs):
            assert len(r) == len(s) and np.array_equal(W, U)
            for (ix, w), (jx, v) in zip(r, s):
                assert np.array_equal(ix, jx) and np.array_equal(w, v)

    def directory(c, policy, mode, d):
        return RUN / PHASE / c / policy / mode / str(d)

    def step(draft, hidden, ctx, W, a):
        v, t = draft.lm_head(hidden).float().topk(16, dim=1)
        order = t.argsort(dim=1)
        order = order.gather(1, v.gather(1, order).argsort(dim=1, descending=True, stable=True))
        top = t.gather(1, order)[0, :8].cpu().numpy()
        z = v.gather(1, order)[0, :8].cpu().numpy().astype(float)
        p = np.exp(z - z[0])
        p /= p.sum()
        keys = mapping(515)[top]
        rank = pred(p[None, :], keys[None, :], W, a.gap)[0]
        x = np.zeros(128)
        x[:8] = keys
        return int(top[rank]), (x, p, top)

    def prompts(c, q, s):
        path = (
            source(c, MODEL, q, s)
            if c != "math"
            else (args.study / "gsm") / (MODEL + "_math") / f"{8 * q + s:02}.npz"
        )
        with np.load(path) as z:
            return [p.tolist() for p in np.split(z["prompt_ids"], z["prompt_len"].cumsum()[:-1])]

    def config(c):
        a = protocol(RUN)
        a.target = MODEL
        a.dictionary = None
        a.limit = 64 if c == "main" else 128
        return a

    def training(c, q, policy, mode, d, models=None):
        a = config(c)
        folder = directory(c, policy, mode, d)
        active = [s for s in range(8) if s != d]
        ps = {s: prompts(c, q, s) for s in active} if models is not None else {}
        bank = np.zeros((len(active), 2, K))
        W = np.zeros(K)
        trace = []
        packets = [None] * 64
        counts = np.zeros(3, dtype=int)
        aligned = mode == "aligned"
        live = policy == "live"
        for r in range(8):
            records = []
            for i, s in enumerate(active):
                parts = []
                for idx in wide_indices(q, s, r):
                    dest = folder / f"{s}_{idx}.npz"
                    if not dest.exists():
                        assert models is not None
                        y, m, z = decode(
                            models,
                            ps[s][idx],
                            a,
                            W,
                            initial=r == 0,
                            split=aligned,
                            aligned=aligned,
                        )
                        save(
                            dest,
                            output=np.array(y),
                            y=z["y"],
                            keys=z["x"][:, :8].astype(np.uint16),
                            p=z["prob"],
                            calls=np.array(m["calls"]),
                            draft_calls=np.array(m["draft_calls"]),
                            head=W,
                        )
                    with np.load(dest) as z:
                        assert np.array_equal(W, z["head"])
                        parts.append((z["y"], z["keys"], z["p"]))
                        counts += [len(z["y"]), int(z["calls"]), int(z["draft_calls"])]
                y, keys, p = [np.concatenate(arr) for arr in zip(*parts)]
                rand = np.random.default_rng([515, 0, 8 * q + s, r, 7]).permutation(
                    np.flatnonzero(y >= 0)
                )
                b = (r, s, np.arange(len(y)), None, rand)
                pk = archive(a, dict(prob=p, y=y), keys, [b], "compact" if live else "frozen")[0]
                packets[8 * r + s] = pk
                hit = pred(p[rand], keys[rand], W, a.gap) == y[rand]
                chosen, w = stratify(
                    np.arange(len(rand)),
                    ~hit if live else y[rand] != 0,
                    a.frac,
                    "frozen",
                    a.share,
                )
                ix = rand[chosen]
                bank[i] += stats(p[ix], y[ix], keys[ix], w)
                records.append((chosen, w))
            W = direct(bank)
            trace.append((records, W))
            if models is not None:
                print(c, policy, mode, d, r, round(time.time(), 1), flush=True)
        equal(trace, replay(packets, a, () if d < 0 else (d,), "direct", live))
        return packets, trace, counts

    def compare(c, q, policy, mode):
        a = config(c)
        full = directory(c, policy, mode, -1)
        packets, _, _ = training(c, q, policy, mode, -1)
        result = []
        for d in (0, 7):
            reduced = [p if i % 8 != d else None for i, p in enumerate(packets)]
            recovered = replay(reduced, a, (d,), "direct", policy == "live")
            _, fresh, counts = training(c, q, policy, mode, d)
            pair = dict(
                drop=d,
                n=0,
                output=0,
                record_only=0,
                heads=[],
                payload=sum(len(z) for z in packets),
                tokens=counts[0],
                calls=counts[1],
            )
            for (ra, u), (rb, v) in zip(recovered, fresh):
                pair["heads"].append(bool(np.array_equal(u, v)))
            pair["exact"] = pair["heads"][-1]
            pair["sample_exact"] = all(
                np.array_equal(x, y) and np.array_equal(w, z)
                for (ra, u), (rb, v) in zip(recovered, fresh)
                for (x, w), (y, z) in zip(ra, rb)
            )
            pair["relative"] = np.linalg.norm(recovered[-1][1] - fresh[-1][1]) / max(
                1e-15, np.linalg.norm(fresh[-1][1])
            )
            for s in range(8):
                if s == d:
                    continue
                for j in range(64):
                    name = f"{s}_{j}.npz"
                    with (
                        np.load(full / name) as x,
                        np.load(directory(c, policy, mode, d) / name) as y,
                    ):
                        pair["n"] += 1
                        if not np.array_equal(x["output"], y["output"]):
                            pair["output"] += 1
                        elif any(not np.array_equal(x[z], y[z]) for z in ["keys", "p", "y"]):
                            pair["record_only"] += 1
            assert pair["n"] == 448
            result.append(pair)
        return result

    def native_worker(i):
        import torch
        from transformers import DynamicCache

        module.torch = torch
        module.DynamicCache = DynamicCache
        module.step = step
        models = llms(MODEL, torch.bfloat16)
        with torch.inference_mode():
            for ix, (c, q) in enumerate(cases):
                policy, mode = assign[(i + ix) % 4]
                for d in (-1, 0, 7):
                    training(c, q, policy, mode, d, models)
                write(
                    RUN / PHASE / c / policy / (mode + ".json"),
                    compare(c, q, policy, mode),
                )

    def recover(c, q, policy, mode, d):
        a = config(c)
        packets, full, _ = training(c, q, policy, mode, -1)
        packets = [p if j % 8 != d else None for j, p in enumerate(packets)]
        recovered = replay(packets, a, (d,), "direct", policy == "live")
        _, fresh, _ = training(c, q, policy, mode, d)
        fixed = np.zeros((7, 2, K))
        for r in range(8):
            w = full[r - 1][1] if r else np.zeros(K)
            for i, s in enumerate(z for z in range(8) if z != d):
                _, _, z = unpack(packets[8 * r + s], w, a, policy == "live")
                fixed[i] += z
        return dict(replay=recovered[-1][1], fresh=fresh[-1][1], fixed=direct(fixed))

    def serving_step(net, h, ctx, head, a):
        if isinstance(head, np.ndarray):
            return base_step(net, h, ctx, head, a)
        logits = net.lm_head(h).float()
        if head is None:
            return int(logits.argmax(1).item()), None
        v, t = logits.topk(16, dim=1)
        order = t.argsort(dim=1)
        order = order.gather(1, v.gather(1, order).argsort(dim=1, descending=True, stable=True))
        ids = t.gather(1, order)[0, :8]
        z = v.gather(1, order)[0, :8]
        return int(ids[(z.double() + head[ids]).argmax()].item()), None

    def greedy(models, prompt, a):
        target = models[2]
        eos = set(np.atleast_1d(target.generation_config.eos_token_id).tolist())
        cache = module.DynamicCache(config=target.config)
        y = []
        x = module.torch.tensor([prompt], device="cuda")
        for _ in range(a.limit):
            z = target(input_ids=x, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[
                0, -1
            ]
            v = int(z.argmax().item())
            y.append(v)
            if v in eos:
                break
            x = module.torch.tensor([[v]], device="cuda")
        return y, dict(calls=len(y), draft_calls=0), None

    def get_heads(t):
        a, g, top, log = inputs(t)
        a.dictionary = common_tokens(a)
        keys = mapping(515)[top]
        bank = np.stack(
            [stats(g["prob"][ix], g["y"][ix], keys[ix], log["wt"][ix]) for ix in log["ids"]]
        )
        W = direct(bank)
        return a, {
            "draft": None,
            "current": log["W"],
            "token": module.torch.tensor(
                W[mapping(515)], device="cuda", dtype=module.torch.float64
            ),
        }

    def request(t, s):
        c, v, q, _ = t
        name = (
            source(c, v, q, s)
            if c != "math"
            else (args.study / "gsm") / (v + "_math") / f"{q * 8 + s:02}.npz"
        )
        r = int(np.random.default_rng([515, q, s, 2026]).integers(64, 80))
        with np.load(name) as z:
            return np.split(z["prompt_ids"], z["prompt_len"].cumsum()[:-1])[r].tolist(), r

    def filename(t, s):
        return RUN / "latency" / t[1] / f"{t[0]}_{t[2]}_{s}.json"

    def timing_worker(i, v):
        import torch
        from transformers import DynamicCache

        module.DynamicCache = DynamicCache
        module.torch = torch
        module.step = serving_step
        # Keep the original generation loop; bypass only its logging-mode assertion for split KV catch-up.
        todo = [t for t in tasks() if t[1] == v and t[3] == 0]
        if all(filename(t, s).exists() for t in todo for s in [i, i + 4]):
            return
        models = llms(v, torch.bfloat16)
        t0 = time.monotonic()
        warm = False
        metadata = dict(
            model=v,
            torch=str(torch.__version__),
            gpu=torch.cuda.get_device_name(0),
            rank=i,
            host=platform.node(),
            pid=os.getpid(),
        )
        with torch.inference_mode():
            for t in todo:
                if all(filename(t, s).exists() for s in [i, i + 4]):
                    continue
                a, heads = get_heads(t)
                for s in (i, i + 4):
                    dest = filename(t, s)
                    if dest.exists():
                        continue
                    prompt, r = request(t, s)

                    def generate(arm, align=False, *, prompt=prompt, a=a, heads=heads):
                        if arm == "target":
                            return greedy(models, prompt, a)
                        return decode(
                            models,
                            prompt,
                            a,
                            heads[arm],
                            mode="base",
                            split=align,
                            aligned=align,
                        )

                    if not warm:
                        cap = a.limit
                        a.limit = 20
                        for name in (
                            "target",
                            "draft",
                            "token",
                            "current",
                            "aligned",
                            "draft",
                            "current",
                            "token",
                            "target",
                        ):
                            generate("token" if name == "aligned" else name, name == "aligned")
                        a.limit = cap
                        torch.cuda.synchronize()
                        warm = True
                    rng = np.random.default_rng([20265541, i, s, t[2], int(v[:-1])])
                    first = list(rng.permutation(["target", "draft", "current", "token"]))
                    aligned = list(rng.permutation(["draft", "current", "token"]))
                    record = dict(
                        t=t,
                        site=s,
                        request=r,
                        prompt_len=len(prompt),
                        meta=metadata,
                        series=[],
                    )
                    for stage, arms in enumerate([first, first[::-1], aligned]):
                        for arm in arms:
                            torch.cuda.synchronize()
                            start = time.perf_counter_ns()
                            y, m, _ = generate(arm, stage == 2)
                            torch.cuda.synchronize()
                            ms = (time.perf_counter_ns() - start) / 1e6
                            record["series"].append(
                                dict(
                                    arm=str(arm),
                                    stage=stage,
                                    ms=ms,
                                    tokens=len(y),
                                    digest=hashlib.sha256(
                                        np.asarray(y, dtype="<i4").tobytes()
                                    ).hexdigest(),
                                    **m,
                                )
                            )
                    write(dest, record)
                    print(v, i, t[0], t[2], s, round(time.monotonic() - t0, 1), flush=True)

    def path(c, q, d, mode, s, r):
        return RUN / "service" / MODEL / c / mode / str(d) / f"{s}_{r}.json"

    def service_worker(i):
        import torch
        from transformers import DynamicCache

        module.torch = torch
        module.DynamicCache = DynamicCache
        module.step = serving_step
        model = llms(MODEL, torch.bfloat16)
        with torch.inference_mode():
            for c, q in cases:
                a = config(c)
                a.gap = 1.0
                for d in [0, 7]:
                    for mode in ["standard", "aligned"]:
                        aligned = mode == "aligned"
                        heads = recover(c, q, "live", mode, d)
                        device = {
                            k: torch.tensor(x[mapping(515)], device="cuda", dtype=torch.float64)
                            for k, x in heads.items()
                        }
                        for s in range(8):
                            if s == d:
                                continue
                            site_prompts = prompts(c, q, s)
                            for r in range(64 + i, 80, 4):
                                dest = path(c, q, d, mode, s, r)
                                if dest.exists():
                                    continue
                                obs = {}
                                for arm in np.random.default_rng([515, q, s, r, d]).permutation(
                                    ["fresh", "fixed", "replay"]
                                ):
                                    y, m, _ = decode(
                                        model,
                                        site_prompts[r],
                                        a,
                                        device[arm],
                                        mode="base",
                                        split=aligned,
                                        aligned=aligned,
                                    )
                                    obs[str(arm)] = dict(
                                        tokens=len(y),
                                        output=hashlib.sha256(
                                            np.asarray(y, dtype="<i4").tobytes()
                                        ).hexdigest(),
                                        calls=m["calls"],
                                        draft_calls=m["draft_calls"],
                                    )
                                write(dest, obs)
                            print(MODEL, i, c, d, mode, s, flush=True)

    def report():
        results = {}
        for v, cases in [("4B", ["main", "external"]), ("32B", ["external", "math"])]:
            if v != MODEL:
                continue
            for c in cases:
                for mode in ["standard", "aligned"]:
                    rows = []
                    for d in (0, 7):
                        for s in range(8):
                            if s == d:
                                continue
                            for r in range(64, 80):
                                rows.append(
                                    read(RUN / "service" / v / c / mode / str(d) / f"{s}_{r}.json")
                                )
                    out = {"n": len(rows)}
                    for m in ("fixed", "replay"):
                        out[m] = {
                            k: sum(row[m][k] != row["fresh"][k] for row in rows)
                            for k in ("output", "calls", "draft_calls")
                        }
                        out[m]["net"] = sum(row[m]["calls"] - row["fresh"]["calls"] for row in rows)
                    results[f"{v}/{c}/{mode}"] = out
        write(RES / ("service" + MODEL + ".json"), results)

    def selection_trace(c, q, mode, d):
        # Packet IDs index a local permutation, so map back to request positions
        # before comparing samples from different collection trajectories.
        a = config(c)
        packets, full, _ = training(c, q, "live", mode, -1)
        packets = [p if i % 8 != d else None for i, p in enumerate(packets)]
        repaired = replay(packets, a, (d,), "direct", True)
        _, fresh, _ = training(c, q, "live", mode, d)

        def labels(drop, r, s):
            eligible = []
            for idx in wide_indices(q, s, r):
                with np.load(directory(c, "live", mode, drop) / f"{s}_{idx}.npz") as z:
                    eligible.extend((s, int(idx), int(k)) for k in np.flatnonzero(z["y"] >= 0))
            order = np.random.default_rng([515, 0, 8 * q + s, r, 7]).permutation(len(eligible))
            return [eligible[i] for i in order]

        rows = {k: {} for k in ("fixed", "replay", "fresh")}
        fixed = np.zeros((7, 2, K))
        for r in range(8):
            w = full[r - 1][1] if r else np.zeros(K)
            for i, s in enumerate(z for z in range(8) if z != d):
                u, wt, part = unpack(packets[8 * r + s], w, a, True)
                fixed[i] += part
                old = labels(-1, r, s)
                new = labels(d, r, s)
                for name, (idx, weights), ids in (
                    ("fixed", (u, wt), old),
                    ("replay", repaired[r][0][i], old),
                    ("fresh", fresh[r][0][i], new),
                ):
                    rows[name].update((ids[t], v) for t, v in zip(idx, weights))
        ref = fresh[-1][1]
        out = {}
        for name, W in (("fixed", direct(fixed)), ("replay", repaired[-1][1])):
            x, y = rows[name], rows["fresh"]
            same = x.keys() & y.keys()
            out[name] = dict(
                shared=len(same),
                union=len(x.keys() | y.keys()),
                weight_diff=sum(x[t] != y[t] for t in same),
                relative=np.linalg.norm(W - ref) / np.linalg.norm(ref),
            )
        return out

    if args.action == "precision":
        if MODEL != "4B" or not args.pair or not args.departure:
            parser.error("precision needs --model 4B, --pair and --departure")
        RUN = RES = args.dest / args.pair
        if args.departure == "audit":
            x = recover("main", 0, "live", "standard", 0)
            errors = {
                k: float(np.linalg.norm(w - x["fresh"]) / np.linalg.norm(x["fresh"]))
                for k, w in x.items()
            }
            counts = [0, 0, 0]
            for site in range(1, 8):
                for i in range(64):
                    fn = f"{site}_{i}.npz"
                    with (
                        np.load(directory("main", "live", "standard", -1) / fn) as u,
                        np.load(directory("main", "live", "standard", 0) / fn) as v,
                    ):
                        counts[0] += 1
                        if not np.array_equal(u["output"], v["output"]):
                            counts[1] += 1
                        elif any(not np.array_equal(u[k], v[k]) for k in ("keys", "y", "p")):
                            counts[2] += 1
            errors.update(n=counts[0], outputs=counts[1], record_only=counts[2], tf32=False)
            write(RES / "comparison.json", errors)
            print(errors)
            return
        import torch
        from transformers import AutoModelForCausalLM, DynamicCache

        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.set_num_threads(1)
        torch.manual_seed(515)
        module.torch = torch
        module.DynamicCache = DynamicCache
        module.step = step

        def model(size, kind):
            dtype = torch.float32 if kind == "fp" else torch.bfloat16
            return AutoModelForCausalLM.from_pretrained(
                modelref(size),
                revision=REVS[size],
                dtype=dtype,
                device_map={"": "cuda:0"},
                attn_implementation="eager",
            ).eval()

        p, t = args.pair.split("-")
        nets = (None, model("0.6B", p), model("4B", t))
        if args.departure == "serve":
            if args.worker not in (0, 1):
                parser.error("Use workers 0 and 1 for the held-out precision check")
            weights = recover("main", 0, "live", "standard", 0)
            tensors = {
                k: torch.tensor(w[mapping(515)], device="cuda", dtype=torch.float64)
                for k, w in weights.items()
            }
            module.step = serving_step
            a = config("main")
            a.gap = 1.0
            with torch.inference_mode():
                for site in range(1, 8):
                    ps = prompts("main", 0, site)
                    for r in range(64 + args.worker, 80, 2):
                        dest = RUN / "heldout" / f"{site}_{r}.json"
                        if dest.exists():
                            continue
                        obs = {}
                        for arm in ("fresh", "fixed", "replay", "target"):
                            if arm == "target":
                                y, m, _ = greedy(nets, ps[r], a)
                            else:
                                y, m, _ = decode(nets, ps[r], a, tensors[arm], mode="base")
                            obs[arm] = dict(
                                calls=m["calls"],
                                output=hashlib.sha256(
                                    np.asarray(y, dtype="<i4").tobytes()
                                ).hexdigest(),
                            )
                        write(dest, obs)
            return
        with torch.inference_mode():
            training("main", 0, "live", "standard", -1 if args.departure == "all" else 0, nets)
        return
    if args.action == "trace":
        results = {}
        for c, q in cases:
            for mode in ("standard", "aligned"):
                for d in (0, 7):
                    results[f"{MODEL}/{c}/{mode}/{d}"] = selection_trace(c, q, mode, d)
        write(RES / ("trace" + MODEL + ".json"), results)
        return

    if args.action == "fit":
        rows = []
        for t in tasks():
            a, g, top, log = inputs(t)
            k = mapping(515)[top]
            W = direct(
                np.stack(
                    [stats(g["prob"][ix], g["y"][ix], k[ix], log["wt"][ix]) for ix in log["ids"]]
                )
            )
            te = g["test"]
            row = [score_tpc(g, a, log["W"])]
            for cap in (0.2, 1.0):
                r = pred(g["prob"][te], k[te], W, cap)
                row.append(len(te) / schedule(r == g["y"][te], g["evlens"], 4, True).sum())
            rows.append(row)
        write(RUN / ("fit" + MODEL + ".json"), rows)
        print("Mean TPC, rank / token capped / token released", np.mean(rows, axis=0))
    elif args.action == "audit":
        for c, q in cases:
            for policy, mode in assign:
                x = compare(c, q, policy, mode)
                print(MODEL, c, policy, mode, "exact heads", sum(r["exact"] for r in x), "/ 2")
        report()
        for name, x in read(RES / ("service" + MODEL + ".json")).items():
            if name.startswith(MODEL + "/"):
                print(name, x)
        samples = {}
        for t in tasks()[::3]:
            for s in range(8):
                for row in read(filename(t, s))["series"]:
                    samples.setdefault((row["arm"], row["stage"] == 2), []).append(row["ms"])
        for key, x in samples.items():
            assert len(x) == (256 if key[1] else 512)
            print(key, "mean ms", np.mean(x))
    else:
        if args.worker is None:
            parser.error("Run each GPU action with --worker 0 through 3")
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if args.action == "timing":
            timing_worker(args.worker, MODEL)
        elif args.action == "native":
            native_worker(args.worker)
        else:
            service_worker(args.worker)


# --- Non-IID partition and margin controls ---


def balanced_requests(stages, typ, rng):
    # Each stage and each block of eight type-sorted requests must give
    # one request to each site. Decompose the regular bipartite multigraph.
    src = stages.ravel()
    perm = rng.permutation(len(src))
    perm = perm[np.argsort(typ[src[perm]], kind="stable")]
    bins = np.empty(len(src), int)
    bins[perm] = np.arange(len(src)) // 8
    out = np.empty((8, 8, 8), int)
    remaining = np.ones(len(src), bool)
    for s in range(8):
        match = {}
        adj = [
            rng.permutation(np.flatnonzero(remaining[k : k + 8]) + k) for k in range(0, len(src), 8)
        ]

        def augment(left, seen, adj=adj, match=match):
            for edge in adj[left]:
                right = bins[edge]
                if right in seen:
                    continue
                seen.add(right)
                if right not in match or augment(match[right] // 8, seen):
                    match[right] = edge
                    return True
            return False

        for left in rng.permutation(64):
            if not augment(left, set()):
                raise ValueError("No balanced assignment for this stage")
        for e in match.values():
            out[e // 64, s, (e // 8) % 8] = src[e]
            remaining[e] = False
    for x, y in zip(out, stages):
        assert np.array_equal(np.sort(x.ravel()), np.sort(y.ravel()))
    return out


# PolicyQA controls: preserve every request and the global stage schedule.
def partition_control(task):
    name, q, j, trial = task
    a, g, orig = load(name, q, j)
    labels = json.loads((ROOT / "sites.json").read_text())[8 * q : 8 * q + 8]
    typ = np.array([r["typ"] for s in labels for r in s["rows"][:80]])
    train = np.arange(640).reshape(8, 80)[:, :64].copy()
    ev = np.arange(640).reshape(8, 80)[:, 64:].copy()
    h, _ = safe_data(g, a, orig)
    b = plan(h, j)
    if trial:
        rng = np.random.default_rng([515, q, j, trial, 936])
        # Permute the same 64 requests at each stage. Preserve client capacities.
        slots = np.array(
            [
                np.random.default_rng([515, j, 8 * q + s]).permutation(64).reshape(8, 8)
                for s in range(8)
            ]
        )
        if trial > 5:
            stages = np.array([80 * np.arange(8)[:, None] + slots[:, r] for r in range(8)])
            balanced = balanced_requests(stages, typ, rng)
        for r in range(8):
            dest = (80 * np.arange(8)[:, None] + slots[:, r]).ravel()
            train[np.arange(8)[:, None], slots[:, r]] = (
                rng.permutation(dest).reshape(8, 8) if trial <= 5 else balanced[r]
            )
        ev = rng.permutation(ev.ravel()).reshape(8, 16)
    order = np.column_stack([train, ev]).ravel()
    assert np.array_equal(np.sort(order), np.arange(640))
    ix = np.concatenate([g["idx"][i] for i in order])
    v = assemble_group(q, g["L"].ravel()[order].reshape(8, 80), g["x"][ix], g["y"][ix], g["lp"][ix])
    vh, _ = safe_data(v, a, plan(v, j))
    vb = plan(vh, j)
    assert np.array_equal(vh["y"], h["y"][ix])
    hist = [Counter(typ[u]) for u in train]
    tv = np.mean(
        [
            sum(abs(l[k] - r[k]) for k in l.keys() | r.keys()) / 128
            for l, r in itertools.combinations(hist, 2)
        ]
    )
    row = dict(task=task, tv=tv)
    frozen = simulate(g, a, b, "frozen")
    # Keep all selected rows, original weights and collection stages fixed.
    matched = {k: frozen[k][ix] for k in ("wt", "mask")}
    row["matched_fedavg"] = score_tpc(v, a, refit_average(v, a, vb, matched))
    models = []
    for avg in (False, True):
        tr = []
        log = simulate(v, a, vb, "frozen", fedavg=avg, trace=tr)
        models.append(log)
        tag = "avg" if avg else "ridge"
        row[tag] = [score_tpc(v, a, w) for w in tr]
        live = simulate(v, a, vb, RULES["Live"], fedavg=avg)
        diff = 0
        for d in range(8):
            ref = simulate(v, a, vb, RULES["Live"], drop=d, fedavg=avg)
            if avg:
                w = refit_average(v, a, vb, live, d, True)
            else:
                surv = np.arange(8) != d
                w = solve(live["A"][surv].sum(0), live["B"][surv].sum(0), a)
            diff += int(
                (
                    (summarize_pred(v, a, w)[2] != summarize_pred(v, a, ref["W"])[2])
                    & (v["evsite"] != d)
                ).sum()
            )
        row[tag + "_live_changed"] = diff
    z, m = models
    assert np.array_equal(z["wt"], m["wt"])
    star = z["W"]
    delta = m["W"] - star
    H = z["A"].sum(0) + a.regularizer * np.eye(D)
    row["gap"] = np.sum(delta * (H @ delta)) / np.sum(star * (H @ star))
    calls = 0
    for s in range(8):
        local = solve(z["A"][s], z["B"][s], a)
        calls += summarize_pred(v, a, local)[2][v["evsite"] == s].sum()
    row["local"] = len(v["test"]) / calls
    row["natural_ridge"] = score_tpc(g, a, frozen["W"])
    if not trial:
        assert row["matched_fedavg"] == row["avg"][-1]
    return row


def gap_control(task):
    name, model, q, j, cap = task
    a, g, orig = matrix_data(name, model, q, j)
    a.gap = cap
    h, _ = safe_data(g, a, orig)
    b = plan(h, j)
    keep, mutable, _ = retention_plan(h, a, b)
    pk = [pack_client(h, s, b, keep, mutable) for s in range(8)]
    full = sum(len(pack_client(h, s, b, h["y"] >= 0, mutable)) for s in range(8))
    row = dict(
        task=task,
        pool=(h["y"] >= 0).sum(),
        eligible=sum(len(t[4]) for t in orig),
        mutable=mutable.sum(),
        compact=sum(map(len, pk)),
        full=full,
    )
    for avg in (False, True):
        tag = "avg" if avg else "ridge"
        for r in ("Frozen", "Live"):
            log = simulate(g, a, b, RULES[r], fedavg=avg)
            row[tag + r] = score_tpc(g, a, log["W"])
        count = 0
        for d in range(8):
            ref = simulate(g, a, b, RULES["Live"], drop=d, fedavg=avg)
            w, _, _ = replay_bytes(
                [p if i != d else None for i, p in enumerate(pk)], j, q, (d,), a, avg
            )
            count += int(np.array_equal(w, ref["W"]))
        row[tag + "Recovered"] = count
    return row


def control_main():
    global POLICY, OUT
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["partition", "gap"])
    p.add_argument("--policy", type=Path, default=Path("policy"))
    p.add_argument("--out", type=Path, default=Path("comparison"))
    p.add_argument("--jobs", type=int, default=12)
    opt = p.parse_args(sys.argv[2:])
    POLICY, OUT = opt.policy, opt.out
    base = [(c, q, j) for c, n, k in COHORTS for q in range(n) for j in range(k)]
    if opt.kind == "partition":
        jobs = [(*t, s) for t in base for s in range(11)]
        fn = partition_control
    else:
        jobs = [
            (c, v, q, j, x)
            for c, q, j in base
            for v in ("4B", "32B")
            for x in (0.05, 0.10, 0.20, 0.30, 0.50)
        ]
        fn = gap_control
    with ProcessPoolExecutor(opt.jobs) as pool:
        rows = list(pool.map(fn, jobs))
    dump(OUT / (opt.kind + ".json"), rows)


# --- Command line ---


def dispatch():
    if not __debug__:
        raise RuntimeError("Run without -O so all correctness checks are active.")
    action = sys.argv[1] if len(sys.argv) > 1 else "--help"
    if action in ("-h", "--help"):
        print(__doc__)
        return
    if action == "--workflow":
        print(WORKFLOW)
        return
    if action in REMOVAL_ACTIONS:
        return removal_main()
    handlers = {
        "selftest": policy_main,
        "reproduce": policy_main,
        "_extract": policy_main,
        "squad": topic_main,
        "_topic": topic_main,
        "quick": quick_main,
        "figure2": figure2_main,
        "controls21": control_main,
        "token": token_main,
        "study": study_main,
        "expansion": expansion_main,
    }
    if action not in handlers:
        raise SystemExit(f"Unknown command {action!r}. Run with --workflow for examples.")
    handlers[action]()
    if action == "selftest":
        check_proposals()


WORKFLOW = r"""Full workflow (four GPUs for collection, CPU for fitting and analysis)
    python src/FLED.py reproduce --root policy --world 4
    python src/FLED.py squad --root topics --world 4 --jobs 12
    python src/FLED.py design --policy policy --topics topics --out comparison --jobs 16
    python src/FLED.py policy32 --policy policy --out comparison --world 4
    python src/FLED.py matrix --policy policy --topics topics --out comparison --jobs 16
    python src/FLED.py routes --policy policy --out comparison --jobs 16
    python src/FLED.py controls --policy policy --out comparison --jobs 16
    python src/FLED.py prior --policy policy --out comparison --jobs 16
    python src/FLED.py multi --policy policy --out comparison --jobs 16
    python src/FLED.py native --policy policy --out comparison
    python src/FLED.py wide --policy policy --out comparison

After the reference runs, use the following expansion phases in order:
    python src/FLED.py expansion data --root expansion --topics topics --world 4
    python src/FLED.py expansion PHASE --root expansion --jobs 16
Replace PHASE with scale, main, analysis, multi, position, signed, budget, transport, summary,
then online, catchup, verifier, aligned and stable for native 4B. Use --out comparison --policy policy
--topics topics for non-default paths. The first four CPU phases and data
can resume one --block (0-3) and --model at a time. Use clean roots.
multi:     extend the PolicyQA matrix to all 254 nontrivial removal sets.
policy32:  generate PolicyQA 32B traces on the same 56 sites after reproduce.
controls:  prefix, conservative priority archive and direct ridge subtraction.
prior:     FedEraser and FATS-CU adaptations. Both actions require policy32.
routes:    Table 2, five optimizers. Run after reproduce and policy32. CPU timings vary.
After the reference runs, generate the new analyses with:
    python src/FLED.py study cpu --jobs 10
    python src/FLED.py study cross --jobs 10  # S256 collector by fitter
    python src/FLED.py figure2  # after design and study cross
    python src/FLED.py study ablation --jobs 10  # after expansion main
    python src/FLED.py study factorial
    python src/FLED.py study math
study/study.json: visibility (Table 1), mechanism, paired pool TPC
and continued learning after deletion (PolicyQA and external=S256).
Table 4: use Frozen pre in matrix.json and Frozen tpc in expansion/{4B,32B}.json.
factorial: Section 7 numerical controls, after wide and expansion catchup, verifier and aligned.
math: GSM8K transfer (https://huggingface.co/datasets/openai/gsm8k).
Install pyarrow==25.0.0 for this step. Optionally pass --gsm-data DIRECTORY
containing gsm8k-{train,test}.arrow. Both GPU commands use four devices.
Use factorial-audit or math-audit to recompute from saved traces on CPU.
After reproduce and policy32, run the PolicyQA controls on CPU:
    python src/FLED.py controls21 partition --jobs 12
    python src/FLED.py controls21 gap --jobs 12
In comparison/partition.json the last task field is 0 for natural, 1-5
for random and 6-10 for balanced assignments. Compare the last ridge
and avg TPC in each row, averaging over orders and then repetitions.
For comparison/gap.json group by the last task field (delta).
Compute storage savings as 1 - sum(compact)/sum(full).

Section 7, after expansion data, reproduce and study math. Bash:
    for v in 4B 32B; do
        python src/FLED.py token fit --model "$v"
        for phase in timing native service; do
            for i in 0 1 2 3; do
                CUDA_VISIBLE_DEVICES=$i python src/FLED.py token "$phase" --model "$v" --worker "$i" &
            done
            wait
        done
        python src/FLED.py token audit --model "$v"
        python src/FLED.py token trace --model "$v"
    done
fit recomputes S256 TPC on CPU. timing measures Table 9. native generates
independent training records before service runs the Table 6 comparisons.
audit reconstructs heads from these records and summarizes both tables on CPU.
trace compares the selected rows and computes relative errors from native
records. Average relative errors over the eight Live deletions per mode.
For the M1 precision control use one GPU at a time (draft-verifier):
    for pair in bf-fp fp-bf fp-fp; do
        for d in all first audit; do
            python src/FLED.py token precision --model 4B --pair "$pair" --departure "$d"
        done
    done
For the two shards of the FP32 serving check after both training runs:
    for i in 0 1; do
        python src/FLED.py token precision --model 4B --pair fp-fp --departure serve --worker "$i"
    done
The 112 files in token/fp-fp/heldout contain output digests and call counts.
Compare fixed, replay and target with fresh within each file.
matrix:    Table 3. Requires reproduce, squad and policy32. Reuse their roots.
           Each completed matrix_rows entry resumes under identical settings.
wide:      extend native to all seven groups and two departures (wide.json).
           Use wide-audit to rerun the CPU comparison on existing traces.
reproduce: download PolicyQA, build the site splits and extract 4B traces.
squad:     build the topic split and cache 4B and 32B verifier traces.
design:    write matched results to comparison. See fixed.json (records, heads,
           TPC), questions.json (solver swaps, residuals and pool comparison),
           clients.json and groups.json, grid.json (FedAvg),
           frozen_fit.json (last-stage budget), sensitivity.json and cost.json.
           Use a fresh output. Resume extraction with the same roots. After
           an interrupted design use a new --out with the cached inputs.
frozen-fit: rerun only the Frozen final-stage comparison on PolicyQA.
Resources: quick uses one CPU thread (~10 s here). For extraction each worker
           loads both models on one GPU. The 32B weights alone take about
           65 GB in BF16. Allow 100 GB free for model downloads and work files.
           native and wide require four visible GPUs. Both reuse completed
           requests. Use the original settings and keep the output paths stable.
native:    separate BF16 diagnostic on four GPUs. Writes comparison/online.json.
           No native traces are needed for the fixed-prefix results.
For PolicyQA alone, run selftest, reproduce and then:
    python src/FLED.py design --policy-only --policy policy --out main --jobs 16
To rerun just the solver, residual and pool controls, use the questions action.
Use --world 1 for serial extraction. Timings depend on hardware. Keep each
root tied to one configuration. BF16 outputs may vary across environments.

SQuAD 1.1: https://rajpurkar.github.io/SQuAD-explorer/
32B verifier: https://huggingface.co/Qwen/Qwen3-32B
Python 3.13.5, NumPy 2.5.1, Matplotlib 3.11.1,
PyTorch 2.11.0+cu130, Transformers 5.5.4 and Accelerate 1.13.0 were used.
Install PyTorch for your CUDA platform, then pip install numpy==2.5.1
matplotlib==3.11.1 transformers==5.5.4 accelerate==1.13.0.

Data: https://github.com/wasiahmad/PolicyQA
Models: https://huggingface.co/Qwen/Qwen3-0.6B and Qwen/Qwen3-4B
FedAvg: https://proceedings.mlr.press/v54/mcmahan17a.html
Fed3R: https://proceedings.mlr.press/v235/fani-24a.html
Speculative decoding: https://proceedings.mlr.press/v202/leviathan23a.html
"""


# M1 inputs (LZMA-compressed NumPy arrays). See unpack_quick and quick_main.
QUICK_SHA256 = '4923f5dd7e9708e6b013576866f37111d3b1b45939db2c45e62fed3ed3c3bb2e'
QUICK_B85 = (
    b'{Wp48S^xk9=GL@E0stWa761SMbT8$j;v+Wi|6Kqm61-q3Zsr8L*@GUAN@y$ut?JZz4&{;}*F_HxRHsYIw_(F@oCztpYeQahWVA7_<BKhkLrf^kcZLU@k>?vK'
    b'rLIE0|I<gI2yYA3l!wfYnA2qNwP%3?cmyTIY~HSki*diQ{&kT_QnFSjERZ>Ys}%_Pkh$3UfyP}TEyK`)uBbUxBujeKp(gVq(wTSjT*J$HoPbHo3u+Lb3iD&*'
    b'&3}}ouGLD;7TN5WRiqKJ#-^~G_;1!gUB`X>ogeW338L^m#71W>NxT!GR|^iGYJ9o66B9&D)d9GJ3HvQ<02Zk$0;_`iH~zSf#?ZGu57{x5E^%>oY@4Jw@mrgd'
    b'43*uW)P#Wrc7Vz4E>EJ;+^b`b171+m$F~8!nR*Lx%96ea(h@^=EgTE?qwM7Vp#Tq4!3!y1S@?Ut<|C(Y_|y+{b7Xg*Zb|QJO~>|`nleSfA~`iYuTsX^6=_{A'
    b'80oy2N|=ivAKxtx(Y2-zw4x}9W*n}i$^ZAI2SKMkIU&oniVO_fLvv0;IJ%wb)i*dY@sFp1Y1Dya6qXZbtvki-$vD{AZ!+#Pfmr8G4C#f9_1lu5lUeEBizj(G'
    b'Ch&WiqpMG%QHuCm)hAjYBl8xCqcK=7kf0{hN@Um<FWjq7KBc@ak$l7$0%~i3xZV~2jLM&ul<tZQly@wxr?H?8Jos*XR(o#LKQm}Q;e?M*!_jGW0$4UF+2R@Z'
    b'e59N<%4Et$YrhN}<-W7#7U48Z4J!tUmIohNMg1VOpAKy{(8rEoo-`2ed3-wxjXQP1Kl)iyDd=y5gGT(8f~5?ZbpyBkza|5s@4pdfX_|v~#J8(+^S8U}-MPUw'
    b'2tZtmpH~VyW(%lk9FymQf+x|PK3OmHD{*zA{_@soQptTvdEWvgn9+LnbV>@IDYpTLSYzQN<ic{@e)1IgL8+bGXNM}x!F@FB2WbuR7RG&^;ZW}<70p&hfVH0Y'
    b'RMrnLg|$b~;+D{L`c4u5R;3BC9-dW0q0Je&8vip7Tn@ir>V}R*`xp{kdK&g5K8T*G2qQvDxXYhEv531}{c>Kv58*sdG`l}GiWit6nl6j;an@hbA(8%HUYlW!'
    b'+KN%`SdbvN1YnM*pJ2LK(G4MUB-tn1-2~o}>tpnrVwuK|bycw^rk=j#CEV-3VijSvG8=G;i+f@1!8x2g<%;i=P|49zxM&e}-S95~V<sjB*x%_{#qle8a{}pz'
    b'zC{A;R=jCtap@eoEF&1865U4U6uzuOBVvJi>0ZHbR47aeM)u)}X{|fWsu-)3HBH_%%n;$nVX2cnE|haPXJ|_&FoC<ZIvr5?*PN=c;bOY=JEZS7hB86+l#S!l'
    b'fW5n#&oKhPGf%Jm)0BpHGS&KjgRVnwpl82*SHBq&6DPc9x@d1EZi_)@NiQ@Khyk6va0%7J0}n_`ZH;%?K>#u>>!{^&zuee6DQu-4S~1a)AFG{q?WuDm|JE*o'
    b'nB|^As12$ajt&uT;e{69JFjx^-2KjNdG;&V490!O<F=GLB><w{E_MtBy#HT=f>Opw{R+XkzJyIQ>SJrMBOK>ixt}XM^4$k<P_u~(FtF(54Y4vn;?OT1<MMxR'
    b'Jq&t3C=ZGS8|vOqq$8KAEtVkAdfI*vjG7aYp*rU*jz?LJ(~84K%nj=WM>wD&(Fh{36ED2~p2A=(?ligizp2O8Q-S@H8qioXqfFYNGw7E5BpGSi8_2q-sS>z>'
    b'lYJ7BaHCC?dUi?WY7D}Bj{;$Eb&81%<WQCTPA^HN)zDBPA#?fz>4C54m;2G&)BPmx9EJa0)T5r?c_^F8i7x%(g^FT3Fe)C>52?-bG9uCm$PZ5O1-E`Au_c=X'
    b'b;8M!qsmp=QW`*fG9FeQ+6TML5HSd-VV-ucHZ+INGxNDW85nEc0}pkF{Zq;m$64X6W>*I}v*wD1VCTxY)yVY%BWNWLoI|J>9`3{UvGKR<=$pkZ=YoWGmk?~C'
    b'@=fv&-{#2by4TwawLzA*yVT1qcPw=zYltMCz!z}jwRA*Wd?D+fOE<<vT=btSSmCZL&Y;F;?Z#;An2L@;F~SrbQ;k4wTk-W*F9>Jj{XS-z)}XgQo%VNG887!i'
    b'x;3Z=%kXS}z;<ATma;P|+FH2o&?5da@Vhk;iVF-zjhws_6vMqOOp5KX;bR(bt$`fbSg4KTlM{Cs?K+B4c%#Tv`S%`)Ye~pxQlte_QIdoq*Zl$mjV%)B|0>){'
    b'I0LxsO@KaoLZ^+>f%{y`5VsF3(d1L)f%Z+;!Fu|Pq=TY&TNnq21<IZ5y4Uqfw%us{qA!|K8o)WYKGo77)x3%Qn|$r`;gmN$errGf9uTvW+YFj{Ji1#>rBBoh'
    b'j}Fk10H#m*vvqAAomS2j?Sl;P<M|vNYv;_-CC2A7c+aGa8pXpTBee9%=V34@(h^!;Q*DXc&!C78Pf#v|kC<KoPaZsld@(1p+7Oxq(2Ad!?v3)5HCb3I|CQQ4'
    b'd0@drJ*&^WhD|(*-9v2>*|a8q%=Iq1y8iAT-#t9EvMv7>Rm%hA`Z3`~Bo_9JC>Asu`_UzIdMc-HrM;8>p~pMz-+|^gxkG-rl61;)F!9uGXv$!fu!tQ4A2+$)'
    b'Fz3ZB4CEpV8unRNsXc6<=0oybFJ;;a&V*$Nfng>e>T*slBL!Y^-sj~QNAcJwch)qU&3i>tO8kPBGqZ>8Fa(^-pxw5jjN72(d%k^t0Ia6SPI|GkA&rFztN&AI'
    b'4K1y!!p#nfSrCMsD$Nu)9zyX9wKzfHCVcbQmn$RwFje#H??F|s-(;VYTqHj&RUc%$p+ZwS9{z@MX%Z34l!o818R21kVz&095m47)kH=i>{pNI7){*N8PQvZT'
    b'9q&~JOz~5a)~L?45r#|apF8NLpgQ``fXAcwg^w7|QB5e`jPV-6DSRYDszPhwQm+v5Yo0D)k2Cn2qyz@zI(8s!rSBF~K~rMiMJ<9T_|7CJ0VIWN6D?phprc!O'
    b'su5&#gKQn7vb1ki*<ThSvEUv-=(Lp)y_qJb+}G$<=M6q=_Zh>JCmf&5IQeI>jFVBCJ@A|Ct(6CdbBSLgueY`UYfI?L%kI*!I6SWqd)6lldER05Fid{KHR$2t'
    b'p6U37RN={8O*w|-U$se>Y=DQfCy4Sepdx12bZzLj3Eh?bjpB0C&hhK$L732xRbgx;U9N!L(Z-pX(;ldI!JkWbFjujywle*_WnFjt2i>`UNKR;n&s3Cm$+bli'
    b'RgyfV1W%O<20nc_JP1%ICHB`G)MAGMlzuzQ?8+mt=Nf~dEpT+C{vqohBEO_F&QJ0_Dr#Eos#Q^WFikSkgZ1$D_?!xe@MRCPgPdyLV9I4b3L6hNc`+#v->#6;'
    b'+t47rIV1PZ4~>m3W#SeXq9%SxvSMK~l<EN<3AU4`AZy$*3|s8p)jz$gv2V|^6nMw;Fhu2!KA&vBb?R`tKE%$f;e;5(8m@(&Tn}dHR$F_7zb1V*H41g`-SqT*'
    b'Y06^A|9eeW<3}$}T|=r<rf@<G24s7n_H84BVTk4m7+-)K;Dll|4GjeN&RZ|Y-D0d^!@<=@{tEhhcdDUf3(BwvsMo<*=*{@irvf}l8i9$_$On3l?O4uKY)<3C'
    b'v4@aoZ!6+yY-*}1IN*U{*!ttxS#=OjloPavwg_F3=Rv>V5nuAOk%ceGpWo8C^fmD^G~YY!zvs-&CW?Ey{S3gHa(iwan5)^3=w9KX?^nN6Hm(MBA?Ez_BgZnZ'
    b'0nzopf5>$@zR>Uj`ym9^z-iL1hELxav;@h6qc0R%`izP>CJpB?#eJ2Go*}HN!Sp2z2cygG13caDZ8`*9;vvaXsYC+vQi6`+g~#XBe>8}<P3WtfKdmT+sK&*m'
    b')0sdN`tQAr7a<Y&o#(l>j+)%;XU+f)pbzaN%x@!Pt0C#=$preoCLOE>40kbpcn}%Dq&KC6<95Jqc|+{TS0~b&nw$9m1EH<gu|iLO6UYu4(xGs>p^4pJ4oHJ>'
    b'gyT6#ME&c>fBx|iKp}7ge!amO7a^%L6*cX~N9iMdh=a=fp!7<q<0C8?&q^E~sc`!>1=R*%hvSJM%PhgB+){^+-1run81rzp2@--J6zR+tw$zN4Q*5A|0zi<A'
    b'EJO{0z91%Mx3Vy|Fkl6X?_no(|KHpy6@X%_ZK0Of=2;U6@iuhA$(Y^7W{bQ6?WRoZ_3q;qFySpIw(mDtEK*z4KKdLAB{2BUrneFo<$l(TY}BMEBc>f}yJCC8'
    b'#x|&d#}T8I54b-M|L(FySGzF*EA~f{{C^5=$|=im*SN8At#)#sg<8ik9>IK+=L{-k7j!}5u#GcvI1csW#W9&wP8c~Ym?GM!4?kBKR5PBrBBDG+)<fX7<<XEl'
    b'5JrU`0rzhZq^)`P4WpBf#VX*0<-TJt|C3WMdEq%p{)mVc*dWWGJ;=>NRyrC_m>nnXpJ`9sA_kR_sw|?>5eLw?k1VU(q;Bx-*1Vgt5AUefcqyi`$5ZN;d_+=V'
    b'k(CskYP<#C?q5S6Z;z{xR%G_+&gscTS>vWDpl{r1TT71<pG=dz*Uo}7<1)7YfRef>D4S>M52FSkz`}liLBYfO*B}%ZQV)`pd%v}_r*37X^Z^|=@~uaYU}5p!'
    b'sh18&a}kFGeXem4^9G=<xCv8D!51mP3B{S}!-Z6l6$H3NqUlS;v5jT$QBymCV0^Q`tVF5RHPhyB+G-_6*l1A527Mk8KQTyuo-ZM&CZqB05TaGG0j9+&F*h@e'
    b'KFzZ&RtUVUUsiQ6zn~_ZWuwtP4|eH7sT~{_iuGDpEnf%3?gi(3fwTt%xJ6q1(+6!~>s-7o1XKz*YY&^sx{%?Rxw0Hb@$8&QH}f=&CZpk*`X7z3c#>lSr;=;v'
    b';xcmkR*|DtVS-pdckp8(5NZjt*^P)QmmkZHS2Fd86Tv^}kJp`NEUO=P$j#zn-h?R~H8^b0eR3hLdSyaKi?tff@4QM+%2V7GEV~Jnfxh6ea{D=;U-=&hx2YyX'
    b'OWr})XEO(kV)sJ8L;Cd`k5)0-v{DCweRF)LXlFtJebawvFw~m+G0(h-`4Xfg4H$B{@|P%7Ol3QPxg@uf(U=h5TbbDrY|z|RyOcgQRY|!S)4H(3{#~NF0ubI$'
    b'_!Pi5#C~ZV%Y=e9deW`155RDe*LY%*w7*55wQXP;tC@OjrDN{nZ^`f}FSm_fCLx>)^ZQIhr@fv@=~h`m&D=(%t^_Na!Ug$c1pztk=4f`CG|0x{P<H?y$-Z<^'
    b'8_b_3Wgon#L>QJlR9+Dc=7GZ7em62n{*18aCl*D8G>#(J)qI~M6=FMR2xI{sL49J<iEW&8%S22%|DtVO$n=B;;e^Ap@|#Vi^cIH7%)SIF3vFKvzf>J|#I};4'
    b'O9r(SEXJ{;lCnJj*C(&IDsX-X6dix9JN?S6vdM_0E-=H<aYS?q=yV)P9F;WnOJZ>toB{NlMA&ovMf>NcY|t!V<~8pHA)xJ_DjtX(@UH@7Vlr@i&`J6-O*F>n'
    b'n#S3o_fi<uJpXv|E-rHH3b@rO!7M_TCvq9qog`!b&6x{`b5!#CCB0Pfb|_bPF$$0bvfKoh!I;&U!_d2#ah`AK9CMK_mZS_U>52qhVO3wwFq(?r_oAj$5<|G&'
    b'kXkqUmuj1%I!AbpZu=9oNcN@TJNx=q)r}N3ekx^0Ewk)tWM~iKd+4DZ$&NM)+#U{175w*Ch^im{HonmNI4B6l`-g#2?vzMHXm_o)gXbfcd@d4)m3e!?pU(Mp'
    b'Dv}}(_m~5oWbwN#d+f(tG}1mB$WM&u1n&?KaU>H7EOjsS>tzaW-n#WPs|N&lA;vi1M>=^RE@0-B3t<FlS2(%<oGQcB(rm+gjkq^8@Qej|(}I7?f2_5zKJV;&'
    b'%54z>+x?B#v9wbdD#RyozajH<GV|vIf>I51{eM;dy~(p&m=DA~;+-vTe4e7T+@$lxre)oQsL4|Ww(tW8bY0uEXEbZYV0E7qEqPhb7IAzPrh4)#g1d=}bJ$Ot'
    b'wS<Ublk>+w^yT7zm;3kF^W7=$Cl`|#&N$zMvd{sy!L8-qJq2aB2}98Sd!v1Q*Y%|GqoK6i>pvQXMQmz-hODHBJw7_43OL2cUwO@$#H!)hxvin6%~b{ko3eJF'
    b'G)okztEBj2Ca6q_*!s#!$#+O7=1=tkn!^)nHU1C=;I<Ny6~G|V?#@4Af}kFoUW9WjvoIn4=jBN)p8YUrts!36?@5#w3;$-6Tk-&bCRWdO%0Ji{ec<io<Jr&n'
    b'w@MUe^qDEj+Z*XYc^>d5+u=sj$glARV<7OtZ543Uw+gbjehAOWSnxA-k@1HIM@4!c@q)2>xbe|i<$s^)|B*<dc2c4<#~$QK!o>1=Qu4=G^pvYO<kP<tRc22X'
    b'-h8b1L*v{-jJ?#=(sx1?qnSuJs}Xx)%%P=~ifswnrx(LK1gv?*z(*M*+lvDP3G&JESF%A7Uo0S?TJYt7@Jr24$*`AuAAb!Ff2<YB1gbu)y6!;?T(Vz<BM{H@'
    b'^xXbXn478{wWbq46JJYUa?{Gf$)sM<wwo&1y4<xUC;T8+-5;)R0*g@Ane_6wdnNnuMXYdQThms4oUGkIa6pPBBU05foXVBTPy~ir2pm5X=s@32LibW%B?5B%'
    b'KCd#z71#|IXt-Zs%lv1lY~i-#`$;`7e5iF(gIBs2N$$dO9R1)AYu0?o3A_D3##z4;W6RU&<MtJf@|*6YTBR7x`$UMe$oGPnulBP^!T`V?n~b%T6RpVf5Vv77'
    b'&!2$zHrM2vBPfB>)MQ}<r1w%+3)j<~E0+$@^4DDSc;2yCc*vpePN$aEG)erB14SmI8a-Y0g@E>+n3RAhEkO-m!HqA+PaTMcF*sfnJ_<A>nJBE(6N*i2$O?wM'
    b'?(iRTV%7p~?@?m`rhEEeyaN=Srq#m}g`fPKi&cxF(U3BWM1-~IB2B9zz>jsLe$0UtCj|icUzXeaHkdgey4j!GG1>&%Kn5$8eLT%w;!_z4d*j^s3YmS>CHclt'
    b's_%}_M*nu-@`EozRxAcP7FXRWX&9QONng+cT5^EeT<h!FL0Fp@R^{F=7E-8X^qRQu;f=gsPe+Znk!RwcfdM|KHM?d}uq_=ebcTaZ=N5TrYXTlNQd=28p+-}5'
    b'^lR*($&^TE(+GU7Cso%mV67Zn@XOkP(?ceWH)+F4J$ey9%--N#+<kjWg;}^Pj+I23pN}BkW{mkZh}H1AW(Jr&!d?msYjVCSP7eeML)TsL)uZn7S`MT0m4IK)'
    b'Vs@34lyY>wV0inV><|^J^>Ak2YUuz{%y|p=V=Qq)1)oWQa$=O9^K3YBj|wp_U{LnU7{y|-fA{qPeK;^iJ1#HPaUoF<o_a9GO5N)_`I4Puq+YE^>Eb;&?4!vw'
    b'lzRGM(%t2{8ysi<C#_sF<HEpHe<o`QF|t^5d}yxqKp~*>Fmm_vMtcfR;><{jgyL=HHiQV6r`~bM;FwyZ|KDNq4F4(TXz2jEZ&)=s5$!++Khd4(+PK_$`2*oC'
    b'<1zM&kVl@PTK8y#J?N^)do9D2peNr0$pc+dx};kIy%hN#U?xeFpROHxK&<5fkm6U+bBLDDilUDUTMQ2ZY%|B3zLfWlckvpkS7U@&Vwhqw^VM4WkLhgex$_OU'
    b'l@oKil;wosIVK452K&m4NReCRZ1KMyA1`*NGnf9%+NR}%jZcI_kNQskm|Nt+oH7-DdG~O6b0e#SzA}rPRSuvpFT2t{#0VbZZtKX;)rMPFMkWh(qEC{6KK|%<'
    b'l2#bNJ$GOC)0L9a*2cs@{=#}x>di(O6)r#s8rf%*lLpWdkei1!!U2_qS6o_+{GFelos?{Uk@IyXCapB_42?YAv7I{l0=1(kita1i9}!?L2Ri0*cN%=MNV<pt'
    b'>>mY+(Tggryz@I%Y9HH+)t184GC*Rz_G_EvHH;@Y6ZwHUv)f%y@F!TS&g~0ayV5%F>_4C9HNkV@u3Bx3T}VKoIE`rPd|*}ZpWsere4sHuhq3sBm3cFD$)9QD'
    b'*d(H*v>+I3yxD&U>a=*)0PA4O6G0f$o0d34^gfuqmAkl^CCp`t7>H)vObBn!{GB+5fd*hdzH5-@Mmp0`i8uhxggcRaSmB~q%O4^IwjO5tTRsX2wLgqapd?Xs'
    b'!yFe6M;tO!Y@>1IJ9*Z?erEutLsI~0AujB^%c%fP3kfv;XANGRb>syQ8g`OS^nPcn_WRL_hL_LF!pmJnzkVptunfG%*q)*V{o%nA4by91l>yQ(d`#Pd(utj1'
    b'Z$id=dKn)pfKPbtbQn~Pg&Q^-rGdBuBR36Xd1}VC4&}v#EFCXXa#fxABi~RkGUYA65JCg`GV@P#XFZJTI01>cXp)kS^OwP^<}j_8gXarG>1Mk9PT454(lDcw'
    b'v(Nv0r-)`m9{9^nx_hz2QIe((O>Nz2Tu5Ft+@2u>hN$#o{TY@!)EvsEZ(GGv)3Kqn?Z3Bo>(De=b$BN0E`te5W88+}XrOW&qaSqgFK{j(GuP~HWt};+VduNX'
    b'XZ>Co_NX-q@x=I#5rO-8LA=CeOd@zLna=)1<y+=a5ho(83e2d8R`xQ`0EH5rEo)a9j>xGD`cp)>aBYQvz`5xtwNGtKINdbjM+Plvy1QYu%fzo)V(|{YFxZKB'
    b'{h&j(P*(Y%3eu1morVb%{Q{qoPsaAg_H)Y->A-gz_=$;qTrNn%MCKg-!@+T=j<=WF%m0PFV1hdUCjKhxGIOKa28~bkaQi@gL-^G??pcrNR_{gEsb&1f-;s?Q'
    b'nUIkAz`7%}Ckhh{@}e~X^;sS8bJPGrFU`yfj?bZOy;o!-aST~7q-^62u6Llr4>T^;#aLm?D&dtDo}_M`9Gfa84kdW@m?Y+L1(b%1sdvqr@iemTPAXa{A@$B&'
    b'Bm3M>^YnXGH#%cgtxZ;{NSN2`I#~(id6stvZK@!mjJC$WEp1>)h6MV5PX(fgp3s1`f@*XWf0EgWk)$0{uFIae^IYQT*w}-FCvWh^IDNzxhI6wb=Rq%3BVA(='
    b'IFMCnI;J*9(<0yJ)!j&-N533*7ay&RfZQ}7DpsoO0p|z8DT_I@pT*^^5a;LFu2+y5u}%{7{W5Gm1%o_--z)i*NsYvi)3Z-=jII;#tX3V{lwa^Kxw_gGUgf?^'
    b'Sl|*KV&csQA`YkDuwh-QOYd}TuU)y}M&%5$8NF)Db~gQRI;~@~Bo4bWvU<3!_sysu(ZWdxHLfXIh6XvAHqL9=#+L3UUEPeQS_;bx<wyY(t?M076B<H2kMWb-'
    b'163xZVq?!YSp$Bo8><sHl($W7)TB^pZ;JNgA{YqxXUKHJO*pWSl(aRM)SZD#mf3BSMC?>JEF+p&UVm59Y)Tk67!3?58);r~3hes>jU7hmXY4o$l}^~g5l0IK'
    b'CMk_W31jLdli3%Lj~4;i@r;h#&Szf=<<w=w`8sOeV&wv*I2pr4d)Ja9?-)JZ+z6;wXbyqE!uz&SmU%ni1292X>Wd1k{W4Mf@C9Ds%;s+g>~)0bpl-Ub2;mk&'
    b'LQVhNo)Q$bvA?n0FKOsN=M%7-bHq=px$3slG@llDAm}fMV9$A|fu3t-Er@D-lLzR}-gIt3z`F7FD8RA(s&G3Q?0;uUX_F>g;ZOhbtu#s-j30bEQ?Sdqao`$d'
    b'pcHlqLo2fSL7_~J9ML=W&BOtpPPqzVR%fJR$%VpBTdItwCuj&jlbmGd2<3E0Du?#QcyN~J{s_x7de0H^X}?((r~6MV9@DTp^SPmeLB$YBHYDEaTv_U~=z5tY'
    b'<9vWx!FwQH?M<R6kg~*wlrr6og24(3Pg>Iu9PLA<({gc%+;D8<1cXF3P&t9_anh_}%Eeb`N+n#Vy9Le8VJ#%IPB?cRON_#8)-;Sbd=t=Tx_*_h5wL6P8Rs!E'
    b'n$?@Ut;!I%2<05BBA3hDl9Y2-XZOpMfUCk<x!Mz3;)FywuZA9x(ipnx0{XwTm(5RU<l`z4pEq6h*g!EZo$pF#DjnGygIr_1hJ=S{k~pHt`HNf&P79W36C<I^'
    b'it<vet@4NWDYL>yqk2Wk9@#EDmzx8}L$vmsc_RjNVc5wH=mjRvZe_wCud)^Szu^pxu(6HACY*-|<e$Y7vY6Q(b2+X=j-a~Op$Mp-S~+KzRxuXEZT8%7CmDJ3'
    b'RIfUFi5@E%n{N_`f#Mo7UwmEQ<Tgh&bJ}N~;IUQm)6;FUT#{CjZza#bbC{t!1=Jgp$0t%Cg=v%*tR!iHgM5sN?K{WHlc!C$n8F46o_cw!DLi43s!^FDfmWT!'
    b'%GV2R5-?65m=;-9-n2)oyG}`E0om3;e!{Qp+akyW&vcOGq=V_+S(4c2BDN%mkw8({Y9E~d8%l1o;I9F0b4-U8S}`mS`g|~7{K-5K_35vPSF}<tO4^rBlayu;'
    b'KhioTt$j?myU_{o8wDw#_ZTf$rv}y_uPY7gN*=LIEDoND*4QNR;IW=ruVEpmp@V>z2nNPSL=(IXq)U*@`cGuEXO}B*>N8Dm{gYXc*oY(r^TbnBUE7hCMyr~9'
    b'I2y;Ca_X+x;%6Lwg}@&Q5i}cWQMgY=aM*3BoOej$Zf*`Bn-D_Bj75p7X+$meYO{I`>8>)DlB+LHWb(Z}-Gkp;C6Vu$)D0PK<Z+CI9;1+=joR0^;V;aU$Y~ae'
    b'tV5gkBT*D!NG>Bvm311QFSgZrx;`~Fg*Rb*-LrGJZzHrvT`fThxUALuM#m4f#aR=@<-ha^MfvSz%4vA5>In5-O}^`5c$p9bWjW@j^6-|pX<qK5vJ|9eh&LM)'
    b'mIjG)DwQvbEpk*P1W?c3DX*Cmf7ZdnV?H9MKcPIP12@<1Hb%6$Y5GaIG9U=NOMLeILVUWXbFsRu5$Hf~SC!=@tn$|tJIlrzXz@3032SOD7gCbupIcIW!S5bD'
    b'7q|FhaCUyydHut+!7ip(ey?0Hl)^mOpE_Cx>=FjT7RHhgBICIFRg}Mc4H}%lKi9?(wKEd(C+axPhc%4&nNgCded2pk6|1`07np}5rIvwo^Yyi!s43ble-*FL'
    b'qu#Ry+!<b$##{ek<X{{d*m^X7lkeiZ=`=$6^{>7LL7^ODUqhpymVsB;oU+Y-k<kzrmNvXTI>VBS2_HMFXoSF%q`A?3vR{-5(v18_q<&Zej?)3UJjjFZYuYO>'
    b'Rx0pTRUPd7m44`3@-NK69uMb%nZFL+IMymDK5rqM`&6m!yIbZ_8k)>{Y<b5J`?9i&Taor-qkpqUi4(~a=8@Oy13~o4NlyM6wKQW$Zd!s*sYK47(;q#$aitk1'
    b'`5ueyg0?F&2E$Thd89y)?~5cl0*(v|=x^%-b}n0~M%j*w;#c)F$=G{Z@VZvv8h+E6B4AvsD|>c|jXo8zS2m_nu%xe&3|gQ4X(fH)4@Z?q2mI2FF#1uFS3IBP'
    b'Sw}y_++W3!l8K2ce?xbeY6dNmnZYknad_+W6vKB6Ylvoc>r*ERrOdTq%x(IS-%5?fXgobpYDWg&`w^5oJ;4&hwu^v1bOHiziw6@i0asi5MwrSPZE0SBS#NZB'
    b'VC8lUnYb^5c96=v^>YAZ6FkOrq{SNiJyQd+xE_uD+9_te6k#cubhU4VP7~D(mV52?71)|OB4~5++5mJp=Y_LsP$oZXb~tB6bL38MV*U>=NezZX7fM5Rqz$e5'
    b'h61mu(6cRniR<Tef5L%eFDSs^g0K_2l^e*J!+j`()#pj1Nde$x^mt+-Ej+yhPXJ@)t~>K0nfH;YOjQR#knsc3q$8|cS!(+i|3aWNHX2y<!LqzdNTxdN-n#Fe'
    b'xj;V)QFu+<C*-#Wi0oGSrf3a<qQupgmiu*8A)f0qYr+!so~OM^Hwl}$Jnkt94VktSxcE9gB`d6-7*A6UfS1N@We{0(T+2wIW5X(+$(4}<By=GM`K*aY^O${3'
    b'gS@c?UJsmfgPlvsDLfI-=}{rcG%d)%FuXipbwG4#^qwiqY4xylE==1-tuy_#(kGhavp1@>)cj;UW<l(op+MqOaOiBp{2=pJLxojhg%8ARdpsVdVB9L_Dya;Q'
    b'*J^OyHx8yjX(Q^u6`gQ;VOGYDK>%Z5xGH9W=o;Dw2r~8Pdnk!CUI+MnlU*<SCRmw!1#|RFvU?jY;S-Hx(KjS#_s>K$))Oa00Lo}!mc0^Oo!*yUeGp)^UUi_-'
    b'!Ko#yU5&KK7gs0wUhvd$7iJb)o3bBK(ev<-4jsq%3JnYxv6f?;@U@Tezoov@i&0jty71O59A)o9S9CmpfyUJbv1a^Pev5yS*r*ymtoVquAgVuWEgb61x<z<q'
    b'lR)2LJa`H2UnYpTk?m4ORo}6*Q5#mIH;MfKm#D;SMG)4?=34wXf@&)~LhH}hs$I6c_?l#3xP1F#pIy+lr}PU*`GwQe6=-PIDpB4q7J*Y*vD*%<$YHhcL2L!e'
    b's|+`l+ye7Op!MZt<>tYDmc1Q3xjq{^nTx#Naugj_Pg~v{OSFTmif<`HSgW?&_4bt$uo|~{8ZP-YtmPg?8}^w+WM^wZVG|fhr5rN3EAoY*Qos$EIx;_j4pRhl'
    b'vw0_%7a{`)p0w!{O0tq0sVJ1P*_$aI8y~+?4(V2cP$v3yLd7aJk!GJUf~4UTY^s;gSkHB7Y{;kNeGTe}PwbYbM8gzY;qDP;y?P~sJe?wox%50#m_E|q!B2ZV'
    b'k)Kd~ufVALb{Xv)djOqVef47LhmwVQYAIrprKh*tRl#Ix*sNJanV)s_+u1~V_^d{Z7$ikt1cac(<H4i}P##Bomdgx-kP<w@v(9Ndn_(eFmd-Yxh4X7z5+`MQ'
    b'|NVLSb2+DJfiKZeBGL;huH?&a4)T0mFAiH3<}G?Ir{l9fVzI*gbRvkCf4Sa-^LC@Vfqg;wzyA?e^Gw!P3UEFN)4)&o5G{@&YMTHZr}SPZC6u|6*+6!5Y?8wa'
    b'VC@Z|-qoi9x<M&XPn|)V!1+?CMN&UcN8G|G;Fjhy%vd#>7q(!Mft~+K?xj|v*viS|ss(m-gf4}?ul9yCquy;6Q^ILSXiV_&Qu@asRUfXJeL6Pa<(wt})pYUF'
    b'(U^=;*|aaG$$r~d&ruWB+@{czfH}{l7)T}_Y>YIG@9)IEZAwEI1eZf@N*3fK!f?LVrvH&fQGZwo2(DGwXoPq;arPa#xOX+qGqX@7cfknsmLFIZ>LkW?Eua5h'
    b'y|&Ysyg}y<+xLPn-Y|tpz(&UMMi~NF(^yb&AGVT8h0}kAkaxxi!7_JW(kqn=o-Vw!4dBtYa<vUUT`ls&NEDb9DH9nrQ2C|wy84+EjM~=k1)~z){-ulKD>Q#r'
    b'CMNyXc8k3#%!ml1B11#64%%fZ^*!XnZ59=(D|MwX<|RN}@=j1&{4YLh&`jl;JO4oAuCclA=St8J*Jj23o8w&l61HT{D)nm^ptEqK%EH@p{Xa9RgHGIUrqqBN'
    b'hhD)b@0^kvsLZndGGy#?z!~TnG_i8C;5dBJ1f}^%#&aSB?*{QBVaH2&^cnK-j)7h8Mp~HM4gDPgP42~`)r-=CJt)c0!<r@n16+kc9P$Oo+ESlU)$OIb)ct>e'
    b'b`p(3^swt}rjIyu=V_jm)4F6Bvej2%jOy`S5MX;|&$_~5_O*Y0K207Z(*$%srp~#HZ8SyAtV>~NIFEkgS%06}z&`emF&w4`G*6T?5C>u<wRa6%wB-el-C<J#'
    b'3e`5k1JD57b?k87tDX`A$Qm!r<&Ar4I4)OL7%D2x9IQ}K_WaK=!*vi__923V!whWQRIS0_XZRS~JZWx*b9Crkuuv=fa)Tj4^FHJ&_mlu>gS9Qk;@!mCf%8^W'
    b'kH66-a~@>1(mU&&rnPSl#7gI*9$t5B-k@2mH$Y<ER}V_Wz=Qo^OzP<SZtPJr?o=uu5A^=@WG30#fS@YoR}j2y)gD`G`WI2I`lMPcke#0dtFt!(yy%G&gAv?f'
    b'clclxu5Y~mG+F+j-!y90;`m16{u55xeIeUkYnG~zBcBb4en@V0#0?g|J)iz>Rv%sD7iiq|AkO6~MaF<Dup%mu0Pe00G#2msHP%v^t}I-G#(#+^411;YMu_{R'
    b'y9M5^bJiA;5W#|y(Tx72_AX?TL48t`qjkgXqJqHd<0MB#bJq;j()4POvM_9O`)M`Q0emL)Ekm=_3ejVDFxZ^~*lk!cGUNDI<sf#D%PcFk<o-51Fn0%1^LzJ+'
    b'fJ0y923f3yfKHJd-dAHvqCl7=o+(jEr7t03np6+Wo5pKCAg}^!e0t<JmITXjG7ZU10)*siJLZ*2K8`SO_FsMjNIo<<hj`cxLvYB!ScR>VSfex!Uys{HX-7_J'
    b'%GP%yNMt4M-APOAe&QRg-B$&huY`~*8)Z1{&3Fm~lSMD0B_8Qm*N+rYnA#nb3$zv8W5$^R3NN=97i{FqD+CQ(WJQX}uA^w<2Fk#qgKxpr-ch&5#p+NqH}bbN'
    b'D<1AzeVJr&z=I(^&~?I#+k=dWbC2iw5ahM?Aqh%u(2#O7i{ApMniYJKc3So#w18yxmcAA9cDg0c%Pk)853KDCvVmD#W=S(PFHDOw#VF2lPRQQLT883Oz{Rqr'
    b'rvL|AB~ZIP4m={<PEv0UC8d~};Z%O0HlHE0mO$DxV+l@tgZ&<xO%7df6{c*9v(y)ifAK<@QEig>8QT@boyS{n4)giK+%#ZbMVOt}5>Vgk2jgwotih2!RbO#D'
    b'>xqLpW5)nWH<wkJ0Xj(tiEbR~mv%<v;dzXJ9p})E#&FV?5h0QWslIBMWRVXhrv59KjY?#t$kga97E47c3Eip)LPs)wxC8FK$2al@UI;_U7f1E8T8OH4mp15_'
    b'Q(pD-@*W#$bbhs^Oixn&foMrBneY%J-wifT#nw=>*K(n4hD#fR_ICs7oA+{IRC)TPl}{9SZTEr?p~YJ&|FjhJH;>1J&t+jdtq}$D?omo9nt7)Sf=jMvkVMs}'
    b'nK0x}#L<U|vFLE^nAZdjL5bZ;TV=8KdHGqm)L-cgnr5Chs!$JQnEzKEheo=qtOfmgQw9T|j%zfU@xlkX;EL~%5IIYk@QhaV&LmqXrI0yYfEt*o<ks|TPrR~='
    b'BM(x^@{5s;IK}0&@}A;IVxjcl=2Im3e$NGG6+PPe5}C6zCz#nHZX$8PCi^Nz_vwM|MyN;6_)a9FZh@1wP1uhhUg(wnFW)*govWwx##(kfOm=03Mqat+^Z$Rp'
    b'EFJxG6d`!)xWIG?t_VXvMionS(o31}R1!hAmTq5Yx5^}8UL;Y&9;}B+z8(9`N{C!*hN);gBZ)ACwOPu4r~><|KvSscEd%0gN-0l%mkQTp)}KotCBy5CkQ^8w'
    b'$`#?y9ohaY{p}<Ds)+OsYJ(g?+XN1AJ>i_xBC#6@ma=y=M9<73#TTIS2Z^4+x|Zl|L{H94Y8gAD)q&hG5#%^2f7lu1gpxtOB4(&_SmU^k&t?1Xebx<b%hL3|'
    b'TRFlv&=G(Dv|H=diE1D9U#N!!$$cc(Y#~g0z)Slnq5c6~^;(P!Ufgn^kbIM$8Ku)nY?yI4o2*5a?7b52gc!jj?92g%LweSd;S(>j&`*44keH@r;0-9;$POSz'
    b'TCX`dz86N<joEOOkfTt2Hf$=Y#Ve_(VN}0~X(}a_LHC$0eF|e+SS|Nx0}dGues25)wy81kuDMOpoAY+!S%5K3TCX1+6au*S2pzZIz32`vLq?$%is3DXh~9z4'
    b'%lU(7gbOEWp#G5craoxCis#(6$#`+Mf>yaQaH~MC95Z19r<0cL_A}m5LEr_n@4cB5kWmVS@@OrP=v07kk_n>*GqEEILq9XwmNw=TSSt{o=Va;7C&MfDR=GQ!'
    b'%2cf#4AdT(>iNzP?;a<TdFMTBm5Dti_&h>-vXHD-0b%|)WgEUB(C_JDBA=DfEWtH+Wq^NH=p*Lye@@ywZU|BypZQ8wl|*whQHM8_n-r+2R1<w$EmJr!cjJrx'
    b'TOR5-<YVYtg9ob;MJ+q^{DiyBTvLfYOxHcL(PHnLgFDH{8yb@(9pdGRY*JDEq=(hgeHe$^$TZo-2e~exKEHvcrA(QoR#MLX_nYND)$4fpn7()@;{Qh;1_){%'
    b'3qFl3c^ROwUU5=+Ae<kfmE==})BiBAJb*Sm;Xc3+6F>3#h$UXe7n_cIoKTWSxTSc#7D#lObS9)#ticE-NJk+C5l{SC<*FkZVWLoh07OJpPt4#1S(Dbo9=`ig'
    b'-tugqIL5BS2xc*@nTVt|tW9vlM(Z1TrBf@yiL8?46ns}J1tMC>e2$Nx1N-&2Os1(S$=&Im8abhusAuZ*)a$z^1Z|+Cuf9tkfr2Q;&W~PRRjw8{uiD9*@7<uT'
    b'B)+csW<8RLDGjXPjuPBsW~7X@Pxs69#)bL9QwA<*K2A<*j#}XSB=-rKZ)|?{#jYoAL<bu}8_feTjT}p4R0^B}DodZvj|A3bo*uQ_TcK%}tyc;ydnbWBKc?}y'
    b'Znxal2vN!~hHq0~OI@_eb6wCFOZAoupl4Qru`|<Xb&9!L`vxB2!ti6A>`JXkJw8biuMCaUq_elQ*tO26z8Pq;>myG<fe-S}%4y;3;yJGSpyo^vx2{M&*XYs1'
    b'vjo=WLTncY@v%1Q?Zx8A4a!%teQ$S9;rrLaA~k`EG+$9is)R6D3Ut~0w31VWt-+K{$2uN-qG_rpp>j)({AZGbNkZ=rUJD}gj*hypPq3%}%I^N|6WHD}SkPD$'
    b'8#MNAtbRF8-o1O*zIo1{(1&idwXCY@4imf=Hp)7NBt^;DqXH13J;X>{;$e%*UGFM#5!x-oDk#3jmH03x_KS70e<6o9ZVkf$St}R#Us)C^XLcjS`n=l2?d7Lb'
    b'6lzNp>CrV+u0ma48)G2wLMJ_)`G#@H0PHR{3T>JsOH+}2lw0c0#2_>b9YSbXcdY!s9zzr(*M<=122u_C$Vn%*y*6qOsSuEQ??R)ztk2@Y$7eN5Pm!Bx4QkO`'
    b'%(zZE=~T(H*`>y=yKNJOs}|fEk$e99R-RbN_A|Pd&Y8m~LJ)00z~UHK*H8-_$`#H@a$N1!ibk<ndd)PnG4TVBkv;lM0)GG;I5>^j@A`zsc9onvbJ|D8&tLdR'
    b'Yff}W7fi%Aq({Pl(o|rSF<U}vR?#D0^D=xCuqZEegZ;g{oqlnvhvV3)QudPHo$Z<tCYR_$jU*~mkhbbnw;Zhv0iYMuHw$0k!z;5AkE^L!<!mm32vcbNp(n^M'
    b'=lrsd{bL-E+8x2A%=ugw^9cLk(5HHquXVMo-@>ZW{$LlebkSogDn(K(m2Po>^ohv2j=o4I6ic$5Rl)At)R0}!+Z0ZuBs&ZYNzIo%)b=E|LSD|-$0vjU@aA9?'
    b'<TzFIvE_`hd0+TsI`3OCNk~w~d<())x`_Q+IiG^aS|2(v3@Zq%{3bVzUq=BC5Tuy;Q)Q)JTS*!w^FfhV8r*LoX~Ski5#;#VLx17L%4o$f5s?KXFtMj;VeORN'
    b'xQ(F{%}LSqP~_#$9qNl8&~UxNRR5osd@4Y57a<a!xiikN1|fRnS{*~z26mv+o@4(XV3$$V>!0sVrUi<TS%q61^hSh^d=*(8Dm=>H3d5$xCvO2v%IGNM|0lV>'
    b'5KMD1{(<;4eY_}sS6);$vrF&EcK+vEo<UYFDDXF9hwKi3W4!j2kva5?L^f8<A81_zrKUBK*_}yLZwn@z!Fvq3?3jC|k8kcP=N-YNDDXNmZLV?KVo^<p1CH81'
    b'0Hh+S0Qmz-DAs&*=;*1>52@gs)l#Spzw$mBAtZ3H5Zbc=UQ9OK;~4beAghc(jqCWoxY*+jjTU0m2%$dE@bkZTU@8I^`G(2NYgt-bn4R{2pl&J&M4E?&GAmz>'
    b'17wgvBeAX45h-93uH#+4WNDhtFWIuL08Hr2@$TvxV>PiYSCjVMF~)mC`3r|67LBf40%q`kdIl+839i9Ln&oaL5N_Y{p~pZ>*~lu(OoYY_<V?kjYn%>kvgANv'
    b'DX;+I?GDI=vrBF60&E0#eYHuhz@0fcmVY4xKKO{QY<vpYc|XGxfM4BHIDq4K!aq+;7j}S7W0zBPor5%H$%&}n`;r@E160RB_zenh{Ab(ctuM<QdZwiEU0vF;'
    b'&-G|7IBHSBYc1<Yq?&zLvE>Ndw1VT(Jna_dVV4s_fJqk-<~c0vhVwBumaNv%qXhCnIz8q=%muKb&U-Dp##{N}dw4@k29i{b_AJM&ZSODbLj65o_Kz}CRcUM;'
    b'n<j>%?ldA^eY@)=@lknCVy>-J4&~HT@G7}vIywa|Tyiz*+<)EM=8LkLiv?9GB4&Iqc7d8Cm*n`gqCp%$)*20>)?zr)-W<NuB<+>#>WQwi63Dl|{u|lI1FxbS'
    b'FaEtFy%%;f>3dG|v-anwAN@<ObwEwzRipU;(tYI~gZX&K$f`XJ7(I!lX!j^Fl`XN-Gs4wjxb3a#X+hb8zaBPm5NZ!H_1Vuu<iq?2X-5yEbA3J)xJbTk8f(!C'
    b'eNDgPaTUaxqUCx9pkqrmf5tgv(#7<JG%Jh5d14EQ={rCfgvJ6}+$vyTP>%&m1BILaymADbDAeT@{bD+><Nl5MHYpd;Zs&z*$hLV6>U{~*^!7vmm(KdLxVm%w'
    b'-sf4+m3qWqwtEn1l}fe_C0BO?>sjq@w<QiPx-=*4<C(Zm<N#IP6rNIzeM6n_XEi~Kl~O;vyO8%v)SEcG1=Q}{{5;|b{EW;fDE531(<`jmMsd0GD8dI)C861`'
    b'W`;Hv6YuIx?T`dc$9Rqc#`bCe#e3~)A7Sx_nuW)}nr=UXwLI0sk3H?+NjxT`r`aop_dqHy8aWA2D%7NEiE5?uIQovsY#fjV_R?f%mPPTvChzRTGAZ;VXOt2V'
    b'3rJbdNM>@u_oi-wX*TmK?oyj0&V|7F(6Xve?TKSbyWI@J{63qi`ErgG*Am0VS+{Mc$(<E{qztZ_MTlu9`Js>SytW$@DJ-IJSY3sRe$jm6P_DHt2<d2x|4>dz'
    b'!@6BCK@RAeeX5F(dxQT4{t7P-n-#7n7u79jO(aae7XL$gK^CES_&M8Xb$>U!yYwm&5+sz`qL%PA;hD%xuXe$ev4D0eWu$OiTp|!$3w$G_!3C)_>hyO1Jf4Q0'
    b'U5o0};uRaQ)8t!B`!djk#*Qx-I2Ow2Eppjl@u-ihAw{q)0R|&_c=!NcqxZB`U(l2N3<@a4eY|DBO1hU@4#Cy-2IA?c38?4@l!Jr<4mqn*b)-x1QI%e@su1(!'
    b'Rm#af-r5ON|1k9AjU9p;Ra#38c=0{3k6-C4E)LS|XDp6VT536Z(q+236lMA0IlkZr;Kzsb=>KUynOAlOQc7pkCKd}|*}P3twlb-5<-}I~%m^YASXDKzN2r0m'
    b'DnNu4`w<UV6)Cm7SX`dc#HIwp*|TEj+;B$*qDXi>T_zsMr-7%$-4;OLm4;-e=BeCg0t0V5orNujSTWE$);x88$ggg`Q!UFI5L}*mu;pt}@3oiJ-x*|HhcC9|'
    b'+G-%cU@(h{2^3{lP$iRmR2#S9LO)ls`qJuTTaPgOO8+=TP{x>DMv1L3=wK%T(~SI3r!jTsDxbY&Q<pK^HV<s=5u)<NkT&k>sW2G|+Alg|V>SHHE&r@_v4-p)'
    b'h|i0L@EREOVBjPPVSV#~C33XTC?z!S8+L1*cJY;l0&LwFV}o<4Qon0)#Ak=yncn^;#y$dEhGimcNwc1Qh^6JoYs))seCY~mHb#|yPuXuDny|^L5UN1AwbhOx'
    b'pvExRDY5{bFsP8xe|~FH|1WzrU+6j-A{jpGrE}_2me!-BA~A0GoM-yV)6nvODuradKPsaf<k_NovU&(sMtwb-Q%5}I25j6N`Otf(Xtw;yD|wo8%yLGeOu#P^'
    b'rR%<>+Ogsv%ax02p51y%lg>c>!5kqZKkt|7yDzz%4vJKSD)RIQkyYo3fVZsNOL)~dbGIw_x2ut}&$iMvgOgcDozEf(OS3V1{oW`;eGckCoEx=NZ{M<$R*2&X'
    b'V9q0(toql>X~%c7?vc<{86e7w+=vbCO_QAnAysb)vHw2CFao~!pie3G<&^`_F_(B6R|<ggFr;YrkpcR~S06H925<l0_l!u_MOI0o2s$kt72q*Bs+vS!JRA|U'
    b'A%jBV>1U>!ote}Q0=wnov}Vaw!I4%q@|s}I4e0&>2$Ru-cPPm_^5(y<tdEF%Qq)4-(4udFF5-1@W9O#TsGsqIcv7Ekd)<x!6g3#A=y?){S$XRUW(m4VBz4@*'
    b'XqJT)_+VTkw>0bfTqUr5c=g9bgr`&EEt)E_()gO@U~h-lx|@`|!%gn#XqRZ@j(X_V1J+nejZoRnIVtBrDJw6$CpBAzXEM_(m?->i)E9m5jA9k3njK(fhAoTb'
    b'YqqQEH*ML7#R$u1bf>2NG}QIiEl%Y0Gl3l)YxYY}L~EJbrbh1ID16t>AWAPz&VbDO@V%tQrfyH*?R5prGRn1F8S6W(10vUQPa~-xj~b+H(`JXj)IbIyMc$f8'
    b'm`glMY`W3CTcwn9J#Ju_B{BukHf#L=8hkzMWsWzDEl-hKNskl9kTOrIcWn3_=v$X2ipfSY*(W)jj)Loy$N1`G*1{HqBq=LOrc#VO9=Fe&`f>uZmhTwE@kaVU'
    b'u{VLV>-DSLUcN9x2TUL0@k<GTIEE{2_&%bB`YPCb&Gz(fMV&4~bjXI!4#KOX$s0O`*3QSvbQy){o3vM+HL(`0lx>Wu^%d5DPr<r4$0ZG2oaCI~q>;sR-)`28'
    b'HnL&LyUo6%t+?uV4nBh5!YW*t_S>70mnQUAg&6Kl(p_vtx2l3-+*IA#)08Tj-A`HjW<SO{q=Tg|M&bj;ptSXZI;qk(r7OTZF_oD{*b3sWAl>zo_BPl)IO}5o'
    b'd<S95V+ao)nHAgIv$H%fdd*!;u#Rq0!p8;!HQD~}oQiQTp9FZ~`CYx{g5EAqw-?l=5t-TeL7Se(4(zsa=8z?DVf+E_&I~7pOH2N?|K5kUab^4`8Jpz<S>hG!'
    b'E~w@}OD92UO`K2x5LURTO*vov)mE|sU@_iY`h#9WWo%0+>roM@ZQ~%6f*_yPK(Y2@kurAVpKX+s=jET-lchYqjdN2-b0dd>nO(I@Ev1gvXyDt^csQpEU$wyS'
    b'p96EIqFgrU1tyUNDCCa?j474lJqhw<fnw-ECDlPcC!Bcq6(cF;>8XnY65lHVLqqII>ZQd-*cM~qxcQ)?;FC9l4ckz;<`JbCv%?jM%T#B6eq_a|#ieZf`nA?h'
    b'&&dq|`QFl{zP!%9)2YYKB|Qb*{@tY7QKdjTJGguXD;ZSH%rF#(lP+-zkS1LvgTClew2{K>R|sMTnAIvs)&fztOBKfryoa)umLV><-;u&tcF%5dH=j*oRyEbg'
    b'VQctv3lvK4z^>b4S48J3bqPN5Z8G$NDGhYsY#z_}wgBlr0Ta>}+V<wrx;-`43-BvtT8;Iy9EZw9tx$R$4V+1k34KRdWNKEoBG~k;HNDprz-t5!IdulhN@^3e'
    b'K{vosfv98@XPw8v#U!Yz?g-gVaIbV}Za+(}QFNdj*cw&|*1tnW3|GXfT4b*;(UF7T2KB8U3~58nggf!ylq7U8inqeb6+L0Kt;D7pTEs*^1_6HqWuJoA<nDQJ'
    b'(wSW&xgjZ@K<%DWoo+ixbS2nsrGy|ctXVGm3pU6QXcN2iEf|8Xve+z`tH>Sa-;&1ipA0D4olC{^6FCFGNsq_;fve{n%1JZ4%>RIK+l^#!-ZSv&dfHihLCsIo'
    b'%`aGMe}_!De-w~#OXx_3X0MM2CxfM+r9|3^KfQ&YMg$^>y@jPv$keu4U)!%2h|{-+Yy|l;$~p*|OmBh?@-`caRrG(ssF59vuZX7%J-tn1{?DfZ3fv@THg{HE'
    b'gAYtC4Ss71)9Hrl^WkwWb*afNBWz_M8em<^S_VL#wlpnAQp>-i+?}j;1)YL!zTOaqz=woDh&b|KUo*Zxl4i3}THGOFp7D=un*=a&aVnVg4Ubqf@0?oL>_s7D'
    b'4KE6kcZD##{3wXd5CDX8gd|Xzk!55v*NN4Mz)qn|gNZj5tD%0JV}+>S<qwTw)aKBGODKPM>l|+eP_IXd#}E~!OX>S{Bw(Jn#-BW>9LN3A8w84jA#=*ks)liH'
    b'SAbK0#a`GnUN;R}P61+JKKMu`-uhGb*LRtTJ$gP!U1>oMN=Sv$X(|y2y}--T)<p$%TbGxc%gtaDPK0cqCNrb=*6?J3x;pWI!#%iPzurU3eu+v|n`&wFnK%Jt'
    b'#U6L5<ZGn*-UqH2`FB+jb%34GlUmgRU-Mpgy(7Z!!C=$XjeV<&l*U$Xywr|5)C&J%z2>avqK2iI3F{kSZ<_76udgROFYrfG%Paj<=!9efR9Oas@E#LTWFib#'
    b'B#hmKFa;D&|MhXUtm6_Lv_bu@azndJw9f=~o|*>7RIsZ^A3CdbKnNDqg@VaG0b{a@cvl`ZFavmpB}D7;WmD0_YGi2MHMpOykt+#A4YLvPiv2^HqO;}Liwypj'
    b'36~KK&AS?ko=BmJAx+>exoFAgrs4?=f=DiX1CxcfySzj`-!2UtY}aA2Rf;62c~5(R5zK`APrSXh7yl%#rLIcqPwrDm^=gxMgn4n6aSk1Yz(b;~`fbgN&Tdnb'
    b'TxY#DyTOS@N@Y1CdZbCD(Z<<zc|;zuVox-HO1U@#Uld|+u5U6u8R699w9t=3GIQr3*J#mQKASTbb$k^!HcB{BN~V_mvl4`;m5aWMCnOJow#_$6=Z!GiF;Kh1'
    b'Yy0E>^SOe(aM;&9#JQu4Zth2X&JaXxtLVh^BB=KLKKLZUGh=d+@~-O)TVL}^BpV)E4irWyK5^8AO7UTXEExvvt$i+2_XNMEBPD2Fc!&Tflwo30YmJ3EU+$@A'
    b'rabk2IrCmKB}GbG;6ha$K)C9_0cJpGD4tZ=Mjg5VXst<6t}d0*rjope%8m3wHtbZ$XKe^Y5qyIcBH{sze=0#({kkS*uJHQYp)SSY$jvI7Rxd_CRXyaWb?EG4'
    b'qjA^@t>*(8{)Yjl9LNG4;~p3yq|nU!W!vQ$n*M5r@wT$J_}6c&PBs=4!e1*`v05y&wCC$0@76mofV?kQJc+ljT0y;8RWRzp1Yk$|HXmbJL*ai@$Q4h|Ex2Zk'
    b's}k1Ad&^6<x!$IkS%i=4IrM1P>a*7JC%pZEqZqX828fPfbpk0{5f%H@7;Tuo2(WQ;)y&aeNlTFpBt>ocq#cgmzWY);PAdC$<JYw)eY!P}v`!q4X5~CZ9X7AW'
    b'9ZH_^!YwO3gS(fv$j34%L^;sr`OPAov1l(xOh-)zzQa34w8nANCsPD4#vLhb_st-4FZ@!Li0UhFi~TO*KHSP2eNXq+cKDvVTm~G93&Z^z;;*u0Nd&Nv$?g2h'
    b'7P~~t1uwW1!>tX)Ka`iM-#x=@(WSw_^<FBBc_4Rrn&}<2B4ZnoSGo!=`q1M@!7vm*bKko2Qe%D_h$MAC8H*Tp2lOr$H4AI<oI?a)cP8xF)WeQu&eA1bVfS~3'
    b'2=TTDsrSu(`cc*nsS@jt>coctum=tevi}pCqy}wiLHaN*(a5K3BMMiatuq>oJ@ji#JgaEi4~3#ZE?dKT@7VR#J-WkO2skGyOyjktzr#as^V#Z2z6AhZl#}t#'
    b'#eHPO<w!~H4k0%>6RaN=?dBZF=ScwS%MkqCy!<O?s7p03CKg^?#yPW?##W>tv<xT~{?F&I)jcon=D{KL|J~}rrFep7!u?v2Byx~(we%j1LHfHiKXGFxOY!Pl'
    b'AY<J@N%Qq?3~SBWD!wS!gLq!6blc)_E3sSu^~Y*A3Zo#51v+`1DtHKDA-$k65FGAdv@SzJBC<MT)*6AniM#Wg4pQ4$=tOB_&?tS2fOmF&*=5-Buo3!S+0pAh'
    b'gV;V)MA;Q!m(HS{kh#Is`A^`!E(!VBii6-gE0T$I%WH*GVY1nL0O6Xl_A->v0YE&gr4k^yHP1XP$28H3oF^h^#~HW>BU<HJQ!o8pwAEM7#B;rDTD1Y$R7`of'
    b'=nJ=N8rl-ON_6OZIa<8>U(QknboJ9j_rj)2RLE%sQh189l##M=y)({{>wFR9o!;W8v-sGsY>`W3=zRaYaF*HBph*wVnmg`(Yj6`cDISbR@D(?b^UvF1-JubH'
    b'R<@NKB@+fqL^}<IICIb{K0x1%*|d-G7%{J_K%v&!ZAd|nx6r&*rZGV$a=8HlHhB@rI@TGb7KMPS`8u0pe>TV{E$wc3aqZQsi=PtB<zbXAIc61w&C=QcCA2o9'
    b'iM_Dd^Y=&Y>HnfVHn0;1%D<%iehF8w#?+U)s^6aXb*iAwS?mEbEGM?Cb&HK^XE;K@Z0%-}okv|j3=B^qPmQ#3SLewuv;#J&m~7uJS5v<aQD4|jDAF{XOQ>*r'
    b'#7Wl}tLU&iTSZu_mVt5B1R8nA_?a+d@!(PK7hgkXj{Wh=({S50o#9Aq4hqqX$3G4|AvwK38jQ|D%IZsUCW+Sm2dySF)bf%4wZG%x!^G}>Sv!(m%wSU{g4P1Y'
    b'n%q(i{`8{CXz2KeFlzVBJV=}Ds7i`N38hU7g$tnPQwk)%%u2BcD*-@~)2vUDXcnRxr+8F7i#fK~64X*k2M?}9b?TD*o9`Iu1oRUVXq0BQ^fKoB-9B%0csK9<'
    b'O2x~?J)oVep4bfhi+Jp@4Qvks+GQmV11W{WR-q^7@SB}QwJ5t%I-#D_)h@;9PoRgspj#nY?VqAHH!W@Tq=@8@MR(j~h-GUtWgBqEH9EVcI-We(e?*J3{jzeY'
    b'YKe&!2i&Uuuh`zt)-Tk(&}PuG=1@+a!lHX6FU>DhrND=EDD}%h3%?nkY;yRL0ZWY_n2rLeCyKOjpj%<i$SS>{OYs#+wx~x;)JO4!aLGVtTDX<H(v1J(2ayiS'
    b'5-PwBMEn`?76e!=#z(b|c38`Vk3|9|g7-^3h87+4L!A1auT|SyBU5v+P(6U&APh6pzID`?TvO{Fi9e@{ArdLZ8k;82>UbJopT5f)ZP(TB#$iAZRP0xg;%W8('
    b'*e9S+MYutQNK)82M!*fjbf=%pv8HR#30pCJTFc4QI0CM)Oxq^9A~Oh*1*-MFe;()v>8+5uGfrR#YXKGck;{majx~qpQ1<{V03s3iL$s!ahocROfLngn0>qHb'
    b'81KVHKXKWHaRNr9T$^?rkBYkn0%$RC(JyA_Clk}dxAq%g%3y;&6c2F?LXToMbkY6YADl6_(J|4E?`9lLk%TSE9xz*O*LGv0f>O1;_Iv}W<<iS?6H72(bAVp4'
    b'*2B7)vN9vx^3b<fzJjLJgs7@%6k^~RWJ{YIrJoyG6ejFO?+e!p;L4uhkBG;iB#;@i#+wo;xGSE<MQI1foO2HmJ^;&pLcpZz4O(6!sIdt;Ek6q+VD^rr&Ty3~'
    b'6LmQ4kb^nYQQS>#16NdCseOTR`a4*ssW7<BB~N#v1ITE$5D~>3jONug0y8yz(W`l5K+ItS!8Cp(67uwZ^`$g`@Q+H`#qWc-@hX1ja>@d)Wuhir<jxZ#l_&|6'
    b'8`$MESX(|+`MmSIz&SEf3;c!}mH$={E#Iocw~<U2GN|lBAKIrSI5$N4wGwDp2a5~?YNDyq188v4MUS(lf)`YW0H=y#GU^Cxw38abG0+ojczI16=;))??O$%!'
    b'+rMu~qJoYItMxWacf;t}EPOU*#ZT5$!T_zS8kg~LB+><44{wKU^2nVRRGn9;HVYS+;0?P{=3CZ_X8$X;{cf#p{ZQM(fz$3ZvxA?Q!Wc4}rAFol@8-6te$Aka'
    b'oO=O<P+@^G!W?)ek0%KuY|H|>!JcV+dTaH8SC4G<v36E?bsR7r0;R*nUIXY_tR+ZLrnW{#E8yZ_vSE+pV_wmk<wG!Gm*6FY&{G&aBpT9l_a}`Ybbj%w9GL`E'
    b'rl_mCO&}0be(g<hqB~zETN+c@IHO~t^tv!v-KTPV1lUvPq!l?|;i?6Wk;!S4K!f?)L6NF@Z1)(|zd>&1=63>pt0VC{MdIx?+kXpiBfbSw0g5(b^=FJ2PJ}Tg'
    b'PK(ZoVr@OijH`_c`U@<m?!g54wLYoZTI~Z;y=P#2uLEtz3|bgw6>*ySk$@~!ZsFyJ?BaWdmk;+2L}8Tq<t0~z&fS*-8iNFPpohcOlcn`S-9fHTXH0)zz@7BQ'
    b'{xA&-mhwZI)KrG}R_~9kh_#*6GuI|CwDSfi;hMFg+906Po~LjMwK_%fNjav->x-e@3SKHl#roCX-jB*I_=nz@Ug^gQwu4oQI;z<+;ufN!35%H!vbO)6ce$yy'
    b'?@#8vvx=NfUoqTTfuO-*<OmhdzYe@sx0B3}w|}<%iM|6Lm4V&IrBP;N9u+G_cI|8NUHt?cYSri!E7{xK%?ufM!zTXmBQUe~RLqS%6Nd_S0Eq+1pOZ%HUU4ZD'
    b'wTJ{7iI`)l{xXpm=lYo~Zr-TYt^KPSdFvFH4yGf$sJ6Np5ifF1sO3y1;?2P>@t2Nyg+jP{{I!5pt&O&b&~LX%8`LiojJi`IhyEB0o4xL_Wbh%|wmw51L0rNV'
    b'tIC+Baz2magPKdeSfsdn1ygJ*fNYQ;&XhLwYn#tF4qZ5ohioX;px+AltDKmx8jstUPYj>0UYZHnOCw$wg<aSm;{sI~vnr)1NO0Y{)p8?3>e@zg&cB!aEbB>!'
    b'icNGuN{g1Zz+J&CqfwqoiK53Mf3ALSm(Ytpd!}<EntQZPFbNzaaI*8MJ{LdF-|6Ne4YZ^xk1mI(Du>9-5)6BL==E;Xe(l%1&^oE=`317T#+zVIr`NJ|SN2;K'
    b'$rg(*36i5#aeiP3;^p(YcZ{n#t<oJ788fE;??NsWLIRTTbs>4kFHicTQ3}zOm<5Ld1m4#e88Uzx2?&y!5Zzj}xB6saHmP!C<L(VfIBiHRJpwoI*@=Hf$XIWY'
    b'5|{2p0zCJjd+e^f5a-Y@`<-u1Y5cQ<(c%2qhEYZFl~32C=boulJ$F~Aa<`HKg5q3<EL6uXwMwl!oZlk(XY`VV8{Oy%Zx=sz30i(m8vTrOO?050#pwrDWybBl'
    b'#qZS;yEx?r^k;0o&c1=$QkB08k{)q2r-Bhhb3z^421guK-u(oL+kkAcg*+I^t^G+-_y9OT=yCG$loUosmJV^P7*xpLB!@Ul(>hJ<Iw#aWnktV98zZyWf!)8Q'
    b'Z+Ha`pEAO7#tYfM!<5R>a^Fl2ox$6wusv7CJ+tp-g<o$nkb9u{4)umaX{o+Xm@;;O3Q&6fwHTMx$9i%4jjR|8`C~`PLiL@Ad{db`i1{<Y{gGO2O!`dRcq!PE'
    b'vEyzXMT5`5n#YNm(us08HVHL5UC6AGT}97r9%Nog_|ALBb;4IGvQVhFfvuKh70N6=QHSNY_2T#ke{2m$in$Go!aSWkb2!e3%IpJue~)nBk8-v?8R#%c{Io8}'
    b'<|?KVG>1Ge;Mez?$Go<)z|yc;URQClw?X>tUBknBh%Alam*+1O)U}1P!01Wie!sh0kPIFEpApOPhKQ?&{2#4?H4)hQQ*)$6Tf$FUMCamsNB?&icWz1#LB!DA'
    b'&YCoPGAq3P9!dEpjZ9l+$~!moTvo$23WTI08SC(k_}M+4qtKcKth(~))`^fX@rr24_N(6(33dUz2K;Ai#@fTN4>n*U8DS+)3;ZDy^wkfukF1sk9)96W<r4Mv'
    b'_+kJpU#@!uSS-<}J1vMIv#?Bl8yf=84?--4Fy7KQl_qk2qOzEFBk=He+)sd|xU*^TOTiSid;t4ql%5S%VRQk{QA4j;Q)E;5`qE*05@D#u(8h3R4=H{Qh+9?v'
    b'(fvT)X*dI0S~bM4|Ah&%b&em;|HiaDC>#;9<#*h{GTQ@&QoX=;1M3!@PtkRu<`%Vi1`S}ehR|yrA^fG%6KN$QZ<bxtTx-Vw9^te;7J@NIA(hR_a(_8hg8O1D'
    b'U#PC@6Iiu@n%nl48v%aIS9e57E9zhE^66@9thQwHpxr=WD96i(QdkA_TyjZ@xWQ!nx4>S~@jNjO7}@y_j=W~UYWve7G&|94o;?Y#(Mi-4p;%eC!(>>~R3V+J'
    b'@_TUvbiwzUMp)pV_r$%^i4<~{qu$4<E3aK7z9G~apuC`cYdXFppGplu7B)%`?rzf;MIQ0l@&jIGNPhcDXaYnQu*6;?$B~nfMU8^{3EuZhk<HCFboVhBu~e-<'
    b'h$Z<xn(FvXV9r1VD~^@{ht-(^+1nG3+zVbFwxJnkz8jHuuTfFP+(Bt`oc#tZK$PSF^be!qWCX9SciFnlPni0y*6#D{81=TFMDwpy7JgD2A70^(jVd^BHS@L}'
    b'T2(5qob~CL$k%O`C(~Htm<u<AB#=otbIt^3XSa<x<>E8a_1lH?&~f6%5;WbxK7OaQoPjdH!p0<z1@2Q1@V-&KnURC4e_9L8igl@abBDt)&UTZnxhYSKv9^0A'
    b'7T+a~v8$*aPFsoWHA{MU@II=57hDVM&?tBkOYLXa&^X_;bqi}8Du`gl)G^W0vW?muhcy&lnIcy!<*w%e&+`l%g(9?9M5l12PZ|XxLtzbx3T?i=FgW%KiE$=|'
    b'dhT3#)Sxf)TLBoqTkbW*RB?k0=fE~%CnGM$fU$rsp~T6oK?38tP7y1S&eSZ@B2}e6z1)W<*NwO}a?d~gu@$S!-0F$?ay--N-+1&7FBS}QGIH!sogOYST7QpS'
    b'yf-_OiFO28BBzL%wwDOnB)*s`f1?j=C_p~{x+_H<0b*1VK3cyPjLSb>EO!1=4eDXH*+!}ycM`4aR;b#f+liYbaR!W=gm!fPshe@c!;$h?xVlQ|Dl7FpG^yhI'
    b'0g}iy9#EYKZ64h{prI;=&P@K=jw&5#b@{5?lVmaP^(e*0WhoY~Cyg1vY%P*|3_D)smk^~$R7LHsAEB?W$+H~>!LX%dHK7q&g(qGzhz#JN&arI6?GY5lTt!63'
    b'MJ8=Rp%wh8m=g4zU=CO;1lBNfr2vL2&a1g%J)Z$qOh0456@@by@sH+9slnXh8awJixzag3FQ2s7(M%x*SmdLh!Il*ttwEDot`EkMhFfdd7;ZCS7@(9Wr5i{^'
    b'`)`u`n<2(S_aSHLL+Z(*%F^&FPUxBIs~4l_b5vCV86q4dhQ)JD5g<I!e9FRe$*jf;^B^t(2K+&1BhrG&rd0q^m{e4cZdJPuAKO{e7Tn|cf`?YSpe}W(4$axX'
    b'Cx$Ca2GJ<E2J?GOxrqFc`e><C7f-^OS@`pH>EVM=Ok{|TFxkrINexjOd|(UpXN5WRR!+<%1k<iX>r>jb@cUHR$U=HUl@j_DgRPjQOM#@WZaG&)BxZn$bBr=4'
    b'lhEm78IbP+ikdp)F-}~;g#cB+$}{!YD5h{rmKgl<Dp3nW@j5}Ca>N2V?AuPvRy?Yjub?np>|Z8=hS`k&a`7Z(_9HHGmQKiYtnXmS&E&|kOhpYS0lKKcj5qP='
    b'VY_z>)Y0yMU2#FXo2U$NCEwK5ZY)@UX1Zaq0$O%EMsddff(%;5;gY<aZal&nQ4NOqy?1a3`N`k!00_9*DLu11V>btd#NQzD^@i)q4;I)fZGl0JknUe6q;IQx'
    b'-%4!3u}1l^x&IlCbyRj`_Xhn~y2vmAYQ-!`(}O2$HTZfKLL!$DLg_8}*l?8ED-H>zP-|M7;sE{uP>OicVR@PQCW!&T9UggrSA#BJz!_HzHnY&m$M3QqPq0v>'
    b'#oQ}H7L7rB)3+#Ce(m_@8#skVv0(x~gYY~)ENN(H&!v2@N8d*n|Nr?1btY)bk~>ZL+gDZWSi}kfh-_}+Qpik~uCA%#2wc(--kR|b$=ABM7MM_<wA^J!ak9``'
    b'qQM0eE%2;n2neVcYH?oj{=EfwTrQL9l!cXC@0y)hLiaNI9BMyf&r9Vu2SrpG4<q%8J<<Ec^0?8;J9->776N6>f*qgY9|Fm!FMX`?fIIEMVE&7Z43n9}j(kh&'
    b'pnN;8yy|EM5n>Co`;@JXO_0g9Ws?K+x?^Me&}HeyV~AS2@^fFE)va;SOKlLu%Mhl&;MFBq8%b@p5HnUMGK2t_QCJ)Lu^VJk#f5t;XRq&xrjl3b2&#f-{>s;Q'
    b'L5;S*R^*GJ-p`4|K+%*h(dMMzhpWxjqv6_&<~}1a`2Y_YVP4{8s~xIB7x%l11Cz8;WuY--6PRe;!%Rb4`>QbpVNfzxWe<g=zJ@QCySSz$mk;`JF3Niv=ZyV8'
    b'td9I(@nZ|BZpHeo>tN@FAmVPQnHh&2oVW|9AY#p!6In~1Kd6gzGA`6{GH?g3I<+ql-VJ|9;b>Cg+Z0iTq7>CG1~SKFG?$RaZ;%Wl&M!JD1pBC(0zk!fyP5P)'
    b'6dPvMAokqp0KNv&b#*IZP;S=Dgh2U%i9H3oI#PbWnoU!poAFo~wg^)&=Sl8zhmDI(rvGUY2=06G#hV)*b?tRQmq+NIRP6e6a3YwwbNTB2qIjlnqlYhhS8E>F'
    b'{wY@Xh)7~gnLf`&%Qn{F2z?1V^K%aHcx(SewxrIajGjZ|9Bq<I%02-3Sosdr-?utNJ^_MYdG_m}?>`C!>BMPdbt?fbw*SL**e=i|T!BNO;aI$SWY&ukCWQgg'
    b'aMb1E>c%5O@XC&SAe7g^Tw}h%3Fq8(?$~R=o|>zMFm}LKwgM#JB#0ULjee6-OM^K#(QCBSOVsIM`5&dci{PliMCMRse`7#Kyl~a+H=lQij^758@`Z%!xP@9}'
    b'!28ey9eB6QEKsK5yv-}>sl*H#pdF_hd`8{aOp(QMBQo&C8_;;sMJ}wK_JzF|%_D@uHr7|Bp!KG|M;rFjHk=%)QQI5WB3bM}l4~+Pp>Ke&Uzx|8!(-uoZ}A_t'
    b'gccm|v?dz`fo@Mh$3iL-s#T%ZJvlSE4Rt1IYcIJ=i=V>M?vmTPWAyPUNU8mpNPc2V<FhoYeW*C0H&tM4aYQ|QI^%)ZcQwWq6`grvp;RGali6f5@>ksT0as-`'
    b'L!uRhPBQv<-%B`nbt@puOXxoKWI4uo%wUHqln2%Ne&!Cz{3)`pnYJ^e3bx&s3O_X5Rr`AIPBsI4iZ3?xFHPyEAjGcYV0gt0$wk(n?m4FhwOVghUteZ#?6QSe'
    b'h&GNgNKuLRXL@6CSONuY#8NU4L}7&Wr~V4!sTG(b--61?%Mm!X%_pxGBFV8zq=zi(`372Li4fL1JZOny1PJ1ojY#x5;az=y!!7%q$=5RwVV0(x1;AIu_=)e;'
    b'*0pdFyE{73vqF_J#e8sFbRL4a%-9QghNK!a71wo4FV`k=q8UgcIh=LT`7fO}VsvP4I1;w_g8x<#pJ$bONOm@k_~~E2+Cmmwt<$OHsSa-?p+FPPchPN~Yz#o%'
    b'3cv-&hQ>cXXx3|&#zbX$|NJ}iy3EW+^s^D4J#Lgf1}U!-{Tl&6gTgblkaS_tq8u};6J*QYM4F~_`Sjs9{m8qBUEx4Bht{!f(cV%emeq8}`s{><OTKHOTaeO^'
    b'jE0ZoY<<1z7MhIx{gprSJhcHRVY$`~7++y#33Q5Yti?Dxe*;?|F;RxyKGP2a@Ap=}3XR4;k2W2R86UmlQ7+vY7{`*VR^(DP%u){IM6U2OCu;5=%WpPSD5lZ;'
    b'xcQlBd*m{f8vbDhjSxZLzN6&T5S&>LDjZj5P0m(Hvf9z{&B6|0Hf5`+O};O0YC?JeDFh!9lwS^gjr@U228hgq6`+Z^BI_|}$+c#XnGuvn<?7)e(b%ePBMq3~'
    b'f<m;kwDK1{LF$){yL>;Be?cFewE&VHlz_>k<7PBoGv{+o>Do&)cE$+@t8G0tL@@*I2#+Mb&|yMTzy+0RZb{+Blh|hi(hU;q+8VM#?9mbTj;qlz?<A++Nfsz*'
    b'2R5DaYS<C)5q{u3Fc?JahOZQ0spS7Jsc!B~-b4eg);Wf}bB^$3LYVjKWN}U+>*l{={;*#$wCL*%c$DpUw^ys=B+kzZpcaULgZ{lN$ta}Z?_Rpx9j0nZDzIFa'
    b')8^Z-RkRhZp+Bl@^apXVnOooF_6(;io3G*<58w5re1ou@ZepIX@6ovBA=s;<7wA{=FRw@U`L^Ix-?0Ua=6&4$x3I7TmI+A)q-i1cyzbwa#IMb2dOGjka?(*|'
    b'*$p9kP4@X7S+Gkvc$5AJ`Hp`7>2YIW)(Z79-5|w<vO1rmNMbsF2GHw3e!-V-J6~PQFl<$&EOchErY+3t>U@CXZKrhGCsPMy^}Il^rqzgaqI>@c*2`2|+&viB'
    b'F8;aFr>-^0R}xI%4(rbqF!xo2hzcd48TS;XKizjnmssKuen<rdbF9exw~Ox&2N;ZTB5h0PYQMsfg#X90J3|irA>dQQI&On&L<*xq9Rg2ZTQWw<=S30=7)f>A'
    b'jqOp-VAe)<-RQ2;lW1zf>i@@On`k`djW3)Ws??jW=|}n&3U#dO58Qu-PeA*91hh9AH-6-NLI!k3Hjdj#il|R^-a5KE6`k9%wPi%<8r%U?%-2_iKL@31vJz8x'
    b'xcwj3*_U;1W#bi3+T6~pj=(!(Uaz5#V=W`+qz2j$%qkqQBZxl@)ZFeqP-)m-9z@Oo=^>jq73#&IxuoL516Y7bo7}p^T-NkXE%2diPI4q?TF%jguwP@N1F@|m'
    b'U@TnF7897S)jEJK35SZUjnAHT#5VpqaHK<>1AZqNf2P87;(AW$Av0LX8KyzP_+>R8c9`Wp>Zm@UBZZ1lxM46C*611&jWdp^NHay52D*<_NDU-nP8T)NqI3Iw'
    b'2(4J~Q>HY@$|R@H-AB>={szrnIP-EWb$HGsU)v>7@$&~|;z#SR)u4F;6c#EglyK8J|AOk#7UbEypxHfGYtsrM3M-x-_1^{1ss`h0iyYnm#-IwO*f^1*Y`qgZ'
    b'HA!1nZ@WHxR$$BOxK0g5*;A*iK#Q1u-KsmOjM9wn4o*rA)ckd4H%!{ZJ<>gap@XV}9h*u`>Tg`QUPmpJOX<i;N*t^y;NCB3)5A>4ej2XyE1rgNQO^yFx-;fB'
    b'#9QdANww@PXOLyIfWCTHbQJ;2;+|>yaHbwL9`<txs>yj+zazGeUhpQMhU$l+p7BR)ryqxN^Z{yg6<xgI?-T&z6qI-6RW*jAC=W1W%o>S-`bftOp}B?%Q-?5D'
    b'>q{*RjVI~0_lhn@i44O)e#y~D6;}(Nw@`Gq+N*b(KS(G+WJEixhVbPAnCo{&ODcB#n|Jv*LqN%_g>8^jMADP)NQISlM4c4QO)Ka9UF@evzm^Yut|?-z-LI~y'
    b'WTqe?yTtCKcF=e<a@G!J1eu9oP2K(Po?yC6C4dsWBH@Otl&-6oLWTehqxq#9$9beZ?$yxzrVuOK70^xdQt}&RP=j3rqenw5gT<+7qrAURml%9O(<uq=cA#sF'
    b'FE>T=you>Z0po`r%>g&W>t|9e98U!hY2}pjc{h_S+qpd>C%e_Yr1XqbI#yGNjy$QXufRh~aNAfg-}0zAwkaH1m^p#=lKMuF?oTysii>tBH^@7;WcA{SLpU!e'
    b'Q^3^*Md@Bq)UWmze-#9j45v$^2fZOXntL$$N;MtNE<bbrj`NQduG&%-e^gem_sTH`qcvv^JlJU-;@e4E1F!QX@k#;^iQ-*pf=AW4Z(eHvm$JiOA8;XES{?>T'
    b'#?}iW{GrN$%+Pn9C{`PVVd=m{e40IJKA-bz^q2u6U@8@$Zzzbzj&{mlmaM2K0+Scpb`~_XZM=3Tfa7ckAK1^gX@(C|Vyy1<_!G-xTyJV-*EgCD5<oNqnXlKh'
    b'82eMD`cg09U2EOJBv|SZsGOdRdk_-tu+%X89ap`hGh1DObuO|SBl_oWh82XePOC?c9(7>mN~`Pa)dN)ndQeSby?B9cU~|y9Cy@d|XDMpzNDRjUL4_wbCTWaW'
    b'VG*mdBW;+p_>oK$!}zmResqIjSiLz2ska0qGY}O#;ZlG0$A!1zAK-5&j;DSz%`4s&rY8KA5yA*EN3UeobL_Yz4R9>B8}w#ifNH{Pm)7x`M99cXJoEN2imHhg'
    b'2M!c}SLE4<9gN3f*j6ax9ID)tSf2aXYKlE=%zp>>jrQUt{}Ta{F)BJ$Ln|blK@G)ZL_YHx#dR;Z9Dh8!H+4`Z_WFl7ISXPN)EBX@3y4T%9Ireb+_qh2?0=bg'
    b'hBJVFZn0zhmDQJXuQ08~^`w%b>sD_j#i+W76>?=saWOCMV#!_eiyEgt10J=kiN6lFZ8l~YJxq%HuzJCx2%4Z3Tw;{#mDs=eGwYMpdnyD&7|eV~I|ajl7q`mn'
    b'wUp1q6J939afm_^9KrtUIi@V{=*aU+oF8lDkvzSw0X=w3Qa;l<n}&msdAy-ka=s$Pf#?dxx{O#hp7a^6q=PlIwJP~TB}D}%bqkyV!#U#EKL-B7WLS5s=p~Vo'
    b')5koIwaldQbg5FSkS*}oh?<{QPH9V<$vdU_16@6R34GNt1nTde#}#8_N}vc>l*8@BG8_$4mV66L8g%TUqG8@kSl~S3w)zEalkZI}eW_(}NVV-LC;W;*GOC6F'
    b'o7rNrU@6{2V;AIBAl=>Hy4=HX!nIahXp91CfFR*Q^`#4IC=(bW{c9FZEKH`=+GH*Eh@ZZrQTCBQg&jrtO|esz1$>a^b=C6h@#82+5n8S-{$%vohW@8q5F3^%'
    b'>S-&j<8MKmvuy7mW3E*0Gos<I4tU|f@ZFHviBIACxONv(%D9HcKbb}A3PZ^llrD|($;3R&d5*&Yr>|2wT>pK$lQ!q3q3Ni2S7Sif3?t+3)YFDqhv14GON|_M'
    b'W2%D6J|u){=jHJS?ZJ`MCUWZcuxuS+k-#R3zckDP|Cn<weBbH}zyy2mOJK+|IEaGrCstBQCHfwAaUbFSrPIb(N<KWs&<1aSX7Keq^aC7ASwT)PY^wX6!Yvr0'
    b'phB~hNAOIsrZwa-)H-hZ+nPt;zok^DS~p~0lrriqBEFY9gg&jmfe7xB1Z$c$aQuaW8zF)wTb+}@nGzX7!&c6<i0pRA$l3ljg4#F{+6;nnVNmR{N>*|r%3LQI'
    b'z`u3j{2H9|<a9IX{VUk+%JQ5n3_+LmR<$y1_m-WplfG`XnGB-z;QU=KafV^jHqWRpMibW!@ak~FtWVP+TRDjNOR)?-#?Z9Tqg=HxN#>0CghnJ<q%2FH5-#;l'
    b'(xunUk0lb!U08Z_=ca;El){WI`0M*w@-OuN$s`@;7l>u`2--k_R$y)|>O0RTj*9h+&b08S=<?S09XxiO-**U|d&4|zZ=o3C)ZG!#wI=?ZX!ctHtFx;JcwFYa'
    b'3}$CsiSKRm<s&O*Cp@IOCEuYW@CnqC!g=FS=J*W3IKoqhgL_5bo1aS>GDy|0u589z#RTq-`TaCm4vJP&;zy^tanm5F`Jcm=1z){xuZuYxoSC~MX6Mz>sJeFc'
    b'$fCeMDw9#Q@aP1n##c~nGHLyr<}R+Z5|=!tk-?Bte9|`jG)as<%2WD<!gj@2_TLu#XitY2I`(_-Et;-%Ec?2t+1>8h!319ytMV(M=9yv_CE3_DTvC#t{is(a'
    b'nkKdl>nRd~dJP&H^Ubd-kkMz~JNY|oaZ}g1vAPq+kX3F5)|{Nu5D#d@(X{(Ywb#+bg13kP(&ndEpncTa?$%#{3Q1<D9s)mI1lI|E?9IY<`&hRjPE#7|A6%tn'
    b'&K8M4s!qfzJ_^Il?K26HAa&D!k-+=!9$KX1QaeF9B3<QAZpYZsfXx2APG1nan4SP1OuA*?0#T4}LY4g0TMVA}Sx}M+Y3q)P$yuj^7;e(Bx1BBWGzjZgoBfbB'
    b'`o(aoQC#;B7I!_Qo*DSD!sixYj2v8daeLrMxNZ>*(>P<$&cnzr!_shg;T0}7Vyf&4Qt82*hF64e^;6aWzth*}j(^D#RU@^^=77%+XKI7F>S5jdeB$jMM1Q9N'
    b'z47Pj>V1-v#bvpttMy-8d%xB{Te3=*vC$9Ei#fgi3;{)WQE<n_wmWnHfwZ9&qrMtf*OJ`$8-vUHkY|~6Z@`0u7hr8TXDAtkf)!~Xrxv!S$ey3wZW%>azPREe'
    b'C^VwljxT3##8t)38SY9X)6fxkE)~A;9$edyoefZB>W>vQ<%e`FIIz+*>${6r=j}|TKEu}YdE3{whmsOe+|He7kP?5U>&P@co|CHMsIjjd-JhzHyS29}MW20Y'
    b'K)L|uSX#^g*n9TBNzVy5$}VSnqNPgL@Gv&SB*|TAD5d*EfFBs^Sn6J#qYbrgIevuFHU2N@A&tQX^p843ht5){!p)_yHD(yZ1VKs3R~WQ#=g<$ROL0!cK6o(M'
    b'<PMU((IkosZ5#*wFtVOeZ>NOpEgr5I>g1mBImhR@F^T0Yx=c*lRLh`uL7(eY#O&?ujlA8Q^-D1b6bSlZ7Y)*0ABQ+qosRH{*OzwNm-wEZE_ym)Z!1tV$4A0V'
    b'Z<DZK=dDcE2r$77QPBY(E_}M`k8=0R$lULW<)L!&CtIGt=WNAV`_b(d1cg2i(K3cIjJ!9kfSqC!QsP+!V?go|yjc*+%hUAK#p{-7z71?pRm!Ca46n(W8pT7='
    b'11}++v9w$%ZxFXAoMQd4*KO34CmPkCrP)4i7IgTjnR|-}e~A-*r8>WF>t}_$#m0MukDa-j?E{FprOM15yw>dAfKMnDU|=)uyLME9chiwhAG-;Y)PSh^!k`W('
    b'z{d`SC3;u)q3&Q`3f6qi^3UaRmK{Ffr@PvBbORGM=f$Mu#);)lh3gT5005&Eii4Fd5boSO0(}_f1Q>s~nT`Zvn7Fsq6c{r^T~Z&ODSlmdZpV%#eM-|%ncaM0'
    b'`VJzb*VVWZ=Tr%{)xQAFvz@UQk=etuubNyzLrA2#{K{a*`}n|KTmSknCxSl^+^o1bP|re!W*khEqdRsF{h-tvP)thNJnOYM9_dIpnjhgDZKh+Ly+21Ol1m?`'
    b'prWp_Uo&P3<#i+2P~aXvBu9?Mx|inNi&8}riWh>5L?keiSM$Xp`P%cPyI0=sBtDaAB0Ux$%$T}7OUdpBPPd=0V%P5CY4F@847yk~Wrq#1B{To}((MfJ{P0Id'
    b'n8?$m*En*xx0}<^uz&%R@`8Fwqq3K*<x=;1;D`Io_q4~cQdUK>i0ya*hYC==938e0YQeZ#;*p9|O~8fJ=OASByltttpRUPb^2ddL#|j5|f7}DyIu!kldYv@I'
    b'w!66649~L5LXk#O#Y=X#Dz%(M(3jCTQDWly;NDGT2Z^TGcwKX!Gl^&-c^68AXN~eS^lC}ej7sm!vT2>%Ld@go_v>8m1b|p^0#VVo9ghnpnF8hnFz{AJKpd&k'
    b'Hb~JB6}4>%pb#C8G!J?gW1PA56lF=#-W1ZfWj5K$n0)}x^;l{#KkE7v+6qn4tfO-Ka{<{NF<B|D5H&UIa+H=_7qHxB9Xc_J8PD##+^<7LlsdR@i_ENQrBJ)!'
    b'txZQC)H?1wh=K(*M%g&tln@BJRgpbwU?+o&28dTK*9LIb>a6g|I{VbDsXNY`TdFZssK3<f0R7_Har;TEapy`v6@6d9T>n?$IAg*wa)LN8qoWlH=57>h4$>!_'
    b'2}Ws`Q-VpF5j3A^{AC%sNchJ)(VHVe-RVTcw^(eeN2G<2u5EF_Ff0P7#WcfJFOQMN*{iOFz^3(8M|i<Ng^pQSTG7*lIJ8`i1>NAyd=3YDFjIYuoT1fv#v*ef'
    b'=dfU>Cm+vgixvai)mr*o*c#YH4a~YlNP)IP*#MgUZ~7<<q$}Dzd)}#la@Qwk6}r@H$S(7HaEdZL^{$|$bbd0@nSu{subQ&zy-&&}U{xOQSZkA$pz1ZDpd~rm'
    b'EU^c!xCJtCD6oS=Vv&r%c-s!2=6NJq5B&;d7@N4-9|_-a+@Jz85g$#ce!N*&JFl8Bi{f}>a=mN!k5%Xxka)p^C=kLHFwV&7#f0hGAs=(Sx5@%0bM2_bKd@o+'
    b'ep1~mR(@$yt+X_9OI-2<n{tu|%Hc<Z-k&K;tvYEX-Gm#E@cXnLD;)td#ToV8p)uF`K75%b(TTQP<9luk>H^(|LV-hX)LqMP^e5dI2nBj88R$3sBBKnMs4vMJ'
    b'8IGuf&(4M@ih@O^n_f^I5l1{3Cu{8Knq9I;xqxwbt;{#fD|ew0EWn4H6$ga|N(Jg3>dP_<Hck#>0A9K`=NRApn@4=bUVO^|62WZ$`-w%;oAStQ_Nb_rV!7vC'
    b'aK-mv_}U0O?bwT@JM+HAi8@Q6*2<quNv-Es%v!*(7|Z3Vq|WQGJb)7-QIVj1ds0FK&3r109@_x^K8cL<Fi&EGWAzau`^qP|q2RI|P!A#h$C{rQ?QLzhP)p=W'
    b'567nW<t3f3uS@zu1|SexdWK_S(}bv67Jv3ZCaJ5Cv2IDyep0$dU45d26aP7<-8D0T#fme!y{8~7KROU;;M=nk8fD|PqIm1c`KK30c8wBN)(lyz6}Abc_Ydt3'
    b'<p_V!Ca{gRAQa`K)H=BHV4bZl349EfOQWT0U)fpX1yj<>zw8YznmU)wEsd1;b`OckXVTC_wl=H%&ne}@(yoqyB4iwzBcLJ}u!MjfRLQGHa9eHrr-7a#3lx8+'
    b'*1@LV$IyCed#1*dxM!=Tz-ttZ5wijK{jNqU7*XG|Gs=l6eM-j<0v@<jQH_yq(NL;~c)R|Z(?Uy9mf0-+fd3mn1CeXwk^!<H!uQ`0-fh%xf{PI8pA`Jy$FJR%'
    b'!o72B4R<L5!!tn6-n2@DBV<^~HLm)5jDIUAlfnEk(gcQQOY4e4&1$PP_R10me4p2XJuzOb$A_vfRc{21UlAShpYS8eRMxwSzKb`Y;!~ND&n9-wjQ7F0-{r)4'
    b')1fII4ii;`N(~}eA(0RPp<*?fRPE6&sVKVy?O;{cMhV+CVbd@EG56wQ5XU@r(){*^c4v)wh{*9K_+%s%0;Shwa5T%hyxpE0@^=*9Z`|{K4%v-Vkucf6V_?D^'
    b'V;)zJhO`q6yth_-NAn%E5mY?*VXHs&z1VL{#u5aA30*9Ta}EztO>)VaFd<wYOIlN^gb^PZm9*KxZ7R5Pc*|1Spf38y5Tq~6snV7F<9SXaxtw?8)(YuDj#&^R'
    b'OHE6au{`s$bO0%a9#nDIqDywhv)28+fv%1fTp2~S#SWBoM5#R-(_o4O!W@8I7u#HgL7J5?k|Q}c$#0b2lkgon9#@_5yP05PMA~PV5Z*uJV9Wim`NUN4mc&-O'
    b'3Z(>qQ_iqZ>mx8WuDS${A*vjW@CJz@^*TmVf&riLtX^gdFs!q)OaQ&*C%;h<4NOA4e>eWd`H{!8-~e{g+QQbq>Rd@4wOZwxp$VkXvgFfWoF-jX*tu*_5zH{_'
    b'vVxwcrs{JQCY#T50|k!O(YUo%pINhI(L!n&Kh<b>^iLw<Iuc@sk5|s9Q1EJc{+{;TTKnrlxWRe;yT`NmA~F=K!m{C(0Zp`~O|c-B0|o_7PAxD2McBLQ&^g^|'
    b'eniKOs8LS0A)!@4s2oIZ7s2H~*~@a;q@+nZ_b*`cWN62Uf)bKBGfMI(pI{l_Z=+~+S;aEc#aX9@GTmmM>Jz0c1o9prHSfK2>A^R2CFDY0^$#5$lN~%}qEe2m'
    b'w?19vU_nnOi1?t^M3LE7&&;iV?5n+eYD~cJ7AeEji%_%mq^Td4O!m+R@-#8(zdr%Wsj<MdemvxUm!m?0AS=vU1#!ZmPSrWf20F#`k@xqZcN7Nt7e$xHF`Zs8'
    b'oh-IbP^u1^bCuH3htd{rsFA3Hmxymtx!$kaG@Av}hFdu5Dp3bE+IlvIV$?ZhW3K-}Onacb^*j#ii!(XjQDgAAohu0H(|6GU$Ww+6^&gee;J>$ud!k2fKeA(Q'
    b'O3ofZTu<M-MuX&XT*)$hHwz!lhPmx;_MJ>!L;E=+y%Ihva{xd-CyAcT0&CdlhhenEZn$DWs60KtTU39<$`vQ+97#1<2vQm2lwLNXy@T(WUm-=Ac<ul;sp1Zg'
    b'BmJp0gi40nIqt<~i#QdW^B-PIi!(_J#G8o5==5DtHS*uApuJaVxdGSLgId=V#Qu>@Bu`QaJv#S+5!U$kCh`~&AZa}Q-nqbG@#ST*j%%dKE#!gzE6wO8@sWB*'
    b'X5>nD@i<)O=KcBHgkZGKoM}h?a(r&8J_H^qjEJ_lFa`w844e+lYVi2+AZG9Ai-(|oA-@@LeAVw=mA-PLseoziA^XPn^eGT|aN(^;yR-}6Nm((jiX-`=Fg9r{'
    b'Uwj^#ungM(WsE;=d_XmInTAYIwqs&(iwf$|U<t4r@e6O<O`#c;KJ0v}nEq&mEBPCFI}i2v)!RRsqFXCzl!gnH9??)Si$e6%*fl73UXM`F(eN)%KDaaiGf}#3'
    b'tir*G#yqx!Mm$pmnC^t}4S6eGgvkTlh;YHV>BzO(;!Moh=RhEfy7hf>0r=3&t!kodJ_D4Bbc#bILn-#ccD?A##|*2Wa*pKPr%{4({a}s(Uuj+^Ujraqd!HcZ'
    b'TW`;7!NtxU3MEl)z7j0<<t5JiE1*ap8G|w?X8P)%!rV-EVHNi_)3xHRHQWxX<21-flD_1Ko#+^&zRl!hi$*$IV7B4v*NA(nh_QpkAP3qKhgNv283!Ou1K%^b'
    b'?1r<XA+uRwvr$L%#9BH{_2ouIe6&>=<0S4Md&2J*@L~CI!+7zk1wdv1{^DyM@91(#dN(B0Nmr9g`kdbEV~!WKwjYYit`zo8Se%o&Ldyzxa(M-^{=UpG+^EE3'
    b'Y=Jv@NsF@bC=rp?&gqD|t9u_Qyjbu%IYo9F8yV=!UZi6Fkg-FD%bLpr_;Uhc>$<LG#_|?T()CVefiq8nBbR}iTsI&vjXB{J&Ol{>r^^&j6Ky~WjKQ{)mNm*l'
    b'Cid!Ap7IPG#T~lj<2_h%sqDeYu>QFkt$`=p;n25r5}K=RnZk)=S2=CP^{PbT^QT>y4Hr}0=B5q_e+MV%xi!rbdN<2W8Iea1b}Dlp0;huI&VC79cap;M0((ig'
    b'Tr_ft`WsvBy`d%umnEE>|K~+n7<7I$yBN*iXiUDT4k!sB?@{n)K@BYX8%dA3$`E8wfZjW$Bm%6uR4=C-6n!;=W>-hy8^3W8C%|e9xeUfj5<FTvnaU%GLetwP'
    b'*@nG2xD~gc);IH`|Kfbc1!z}BRur?vAXQ9tTiuAs1=(zNa)~Y7V4N#l;(UZQMVlM0lWNC>;><V-!WuA+0l+7Pyh()oJJX|9P*#ee&a;i*y8b#vzwTX90=SFx'
    b';dNgie3r%-1!@Zu|Eo?QyH=$Ew!eVvC-f{GyPO^HC0?P-;dD=4e282T3(z_T<^EAsv*z;o76DR1{}kIwWk?1}!pqYF%CMJvB6T15|Gc3=4-}nF#mr^hXdX9%'
    b'fRvi{_x0-V?&#U51~)6<$(F5C=LUKps$PVZ>edJQPk0pHK@AK<4I9_lNz|6_FbV8O_g~X0C-(#ZO#U&cRg~yj@_$%JdTpbsImBP3sP<Iw<_ZV@e4ocGSD!`Q'
    b'25@6|`7!%i^0E)pfvSDNMfkAW$OMEzyubB~u;-M$j3KJu)gbd^T+&dXocIJzi>)OyMjX1N2-8;a;Kzqys8WKdTV!(_z5$6@7Xk|t+}7dNORYCD>!?6GYw$RR'
    b'ca%w=&ZD#~e9}kY^dGt_GkStV5{j-bi9Ug0dcl^d1A)~S=~ji~YuDNOy~qDa&1;sG?_oI~7v+{TUpwUmx^QB+Mtxt;MS*wwIz6~0`T(t&1RLVlpJO<lP4ysN'
    b'VCj?s(4jJyN=cY$C)dw8X!JX9=?{CW$=$AMzTBCH;7TQPcqoKIn-iTgdJ4OUG?16^<cMS`&yrwQNGHsic(x1lGVZIAR|#+4!xw`E7^xIKj(1}L8SrfpU2uSn'
    b'M3`}on9Ac2kmhWcL!#xGu82+RgNqd!TyNamrSjQ5&MAff2Ez~)yvgnaY-zX0cpJJU|DZB+$wnk87#(#kxFnY0E9wXeDlPwqi;8CeB{d$IAC}}*fusM-*~n5p'
    b'*Kyz6LH2B{oX3QTHzo^E8xRRM)Z1eOEoa@k2o891nBnPm={f>ar1DWNUNMoTJCc@#a_MJ1a3=YA-%7$t6;(MoO_J<t$q`2N>s-w)0@j;I7GWRmf|%Zi$(R*!'
    b'oJeXI))CHh&4Ew4{jtOq%kUSRkr6bLv)2N*$Jt#aCR%RMkU<$r7x;24#amEf6YuzI_am3_+s}C{zV1sbmS-Lp_?2@nxtk6aGoB4K4>zpzOua)=A1&Z8J5knp'
    b'ky#V$4P(o#JciHK7+{%*Q3^SBB9M#GM0i51UpI}QirTdl|0t9gkZB|jPd=rXz+L@SUmkkrihvYh^Vc8%uV|3Um4)GCXAV!t$3*>O#i+$frKw^(0~@C>G|W!@'
    b'dfZBb(Yb92jIi5~_Qp);DI23<!^^sg5BaUd!;=7d=WPx>{dUG?G?rf=)-`DqyE377ma#_UKzO11no^Y}LX|HD<YX@tj|DW0y*3l^p=FhJ9MiUng&?&FCRZYF'
    b'5B=M7KGrR4A660vnZ#$|@1DCESL2-+&<6?oG=lW-lQorV+RS)}c2L*nts6*O*D6~AaKA@mM;Pow(xT`&Kl{G<gY5Mak^j)ny1#5?y+t@0`bWKJ73c$loX1s0'
    b'D;8@{x?ri26A%fyG`qxW9~nB3l44(FFeE=tP+<X<Pn-7@<FGo1SZx~8-`mB!4>N%%ldM9yO%Nx`{mKUL2vNgo63uAuj*md~3+GwK64uAYnxn#$8(y$0l>S6j'
    b'k;$gV$2%Q1PO%;j9w6Ln@A|EQPsMtbndhTFs?iA{pI(r}hL&Ojxe9_igwbz}n(F$Ry>oI-3d-obGGGRlXBPsu`FgTBaR50SZ&Ci#M1Jmp-6A&1LSZSabc`Nx'
    b'G(SO3Q@+V;h;dTlkBzDky&w1As9uyl80Qd&bg+1cw|yTy1&JQbYCm;rs<QfZ_-IeeY{pZP>H??jU2PNhNlUc2rGi(pd9GO$pLx16NhfDj^P=QPk?{OYYX9w`'
    b'bTZ%wh+z54{*(MEP~`IZ709#WbE6Xb)H}t!PmVixXZ0z9PM5)`g(s`#)q@dq(hhXp(*}Wb>z2WR3qZh$AX#_b@UeI%J|@$b^8eQ~?b{C*GY+?_F0s?vT+f}F'
    b'AWKV}6%N?YcS$+bM*oN8MWqL^rpOFLm-#I4Y`Zqcc-`E>X!ix2T$X(&>A%soY|l`Xp*NLXf3~#%5SaA2eU9}tfa=jvgRy)HB(Y&6f8B@W2Mmn;k671>qaxQ?'
    b'^uocc4})mfnp`P}Vy;6Ex(8i%4NHzhV^rt19A9B7B{c5d(p(_;RUylK2_9{?1=>iV(-Wo2)K6Z+;6u04)te1qeNLM@py!cr6MbHStSM>XVEr*nbz@Ux5U{S~'
    b'F<k)cow`!Rn03O!VI}x83mNB-+`)HVcJ$@s4CoPuiay%`E7jY&eIeCYb8drj>yqxdN4MXssD@uhw6)wkn#XymgA@Y?9}jsjT_;DZXnUpanq^5RwBHH#R7Yf$'
    b'?RmydZw9}zh9YDY-?y4$N$t!~nFa*mx`WJ~{c>sCt#jc2s|`!tR~JEKIw!OZn!)H7p!8X!JI?oQ=tebZ*H6<YKV(oy#^t3OXv7M1Mu5W%0`am;fJTrgArx?$'
    b'tUaLyrp>^;2u*uc(KCj*&NoP$N*39%;F&4yP>c>0UelHneyY4<fmPLHJQG*Z^B_JpqLx8h?5E+Qyx!<kyJbntZ+If%3Q+&?u$23M+Kj-p8e07%1G49o4UmdZ'
    b'mB>t*CGtD3Akve25}D!)mV;~N_7?MGpGScKC0^H^UcPnaqPk_Z8F<C66kRDu+EtpTmO*`zC4zGd%jDseW7DXI_PmWkW5OsP*zzjzp6f1N4a&ZT(z-TJRc)7a'
    b'<sD*`%4vQ-%3;VPhDgJpjVEUy+!dwozD7AdL%#|xi1ggq>ZFm5=Pae(QMLt3G4`as%$ys!u+qJL#Nw;UKH%A7j=FY(YIqGfD1C3KekNwc|7WA>lN?}-`Lsn@'
    b'Bh#S1x*~SL1+C{!ZRV~)$)a1M#Vg*z+3;@4ZcoMul3E{u>ux#;NzHLT)WK$RMyrHoEV2_^LqSU${pO+a<v1j%_rVSA;(7ER{?X^YFb+EoVue-|IWm0oL(Tf0'
    b'f(;`IK_q^!A&zHmM@Q7SnsBWNphIe#Un>iUVef%XEI5(s$;6ra#Kvw*qZw`o18H-(2YK(t@S(2@Hr}e(Ckow&d!fM|_}33*Pj|rXeh_r<=|sffDKXA-F+NnF'
    b'JoPSBNK?AL<S&5tcG=^mM>W!vGswIoqaXc-h*ZFSl|gnWz%%#t!d8jZCwfhG>GmG+?b|v;q;S=#oZX~5I1#GxVI%1k?VHqX49fud${%KE`&nG&IP3nDUQD=1'
    b'fjLN{8;FPDM{8XLA@sFZC!nX=gUrC-#a|moZWEDrO9N0{^)aX56Xr6k$i%t3xC&4I#v1F3oZq>FZRiONJ9Ag`Wmio@*<uQ9O%iXhf&+4XNsm_t{W5QmRHK%&'
    b'mRCa9d}ZzS=AG3B=qFq<?mX{xKQut9r2#i|%iv6-GZJ!>?q(RJsE6P;)5FFh`#@S&1HTG%0~-P1q%9w5#M%lCC5E3?G9R_TUwJ$#{4LmID!TMHA(LXz(Ndh$'
    b'NqoOxYfBoOepLHe;5i^UOv1$I(n3B;!F!${6b3K`e$-(ECVF>hbre@sb&yPSsy-t@>{H1uB4GEv3TeJqgi@XxbuQ3AFW!dM&aI2JEucvK9G9MmCTRE%1P!LT'
    b'0w)wTl|pVN(4Z3eBU%Xfkm^41N?D@iu7R#ZrPr;0YsElUibc>s4;Bx`_ge84kc`hI1u)Q2#-4k;@=h7=!)z~!M>|URP$fy6s_V}L&n7)W76I^R*{57t&8PyJ'
    b'alp1cZ3jEPQFPh(Z=pdtx0o0<EZE1|$5M)$WhdPE?qz&C0E5R9C|k_W57=g<kL*&BlXn*)f3Z``h%=d2lFgS~L=6yftc?@~bn6;w=E+){wv@vmX0V8ElS(`3'
    b'yYrVLV^JVld}^A5{%tM=OjMIrP13;2IjwwRuT*1rqB4I8OUSFh=aejb<p6suHJC{q>3vjw2@N}rdI`N#YcTZnH;QOqa4}B6RI5B3fT3X)LgwDk%}+YO5C{H~'
    b'v*pvKrR%HQ7Q~8oq#~&)$rJLSvY*5;H!iD__b7X{uu-F*6;B^J?S)EB)CHPBDajg1o<nkaV>8HLcZS%Axq1rTLdl*qHaM0iUq0g}r{Ns0?e<RGG9ydhq!oM8'
    b'22QCH{Yk9JcyxsX{ei~g*5#}ssG=-OOe<7Ro9XCinx?R-*=VddeCWA9vq1(ug1f#l-2>@%Szs2Pg}rfcR!x@pI%!K~<3(ZW8}`^;K#RynomT?8`D3N+xyStW'
    b'RWD1u-*Qcvnc3(Wl|SJ)uNb1Pm17RG4Lk8jbR2;68YXtY$asFn>m?zNF1OGx#>9Ml0U{J4MuwQgUMMPbZm(Um$z*AkUz3CfAf@csXS+YFKLT*TD#&O&>C#kU'
    b'IFfmx1bw71bth}S$^O^4(hM6F!}mg9aU5+#z+;BJdBPSAp*wZwzMr<(lXt?gvulU~Bm?z-I|IHyrQie~a*L_(h<=xXS?Xh2_;?YpyR!Z}@o&*QBMeOkt%5>j'
    b'{sSlsyfF7kXex*mXN!L*Z2%1QKsG7p>ssrNtG;9$Xi0^0*_(&ZB`D_r{to6+ql%!(PGHAn!&(uWV5-_v$j42iV3@540up?b)%}IIh4GRofc2oIoPTN$mW&PQ'
    b'f2M{-75Wu#t^dN(EJZbQ_nv<>`FDDVtYnFGgt4wc{lDaA6d!Z^i<r0b;h)qxCjukrGm#s)Nz2&;&#P}3l4<%nq?9pz0$K#ne0Bs7pUS)(qOBfdI1qULQFkH&'
    b'>!gE-G75$g+_^t<V8GC$NSyL2N9T-Zp(y%-z>tdu$K~>|ZhV=b+cD|W7id;6>feh0+|8usUPnf(rlZOFbs#S|9<ky5=>(QSkLNq`#b15y-4jmP_g%fjm~{Mj'
    b'*t`kM5&*C4u6UF&rU)Hy7;<e&NJ~z+^Feezs9w7m{_3y`3}O3fdVi6bC8%FCH0hUIV8%C<4_vl)Cw_HvmoAeJMWPJg7;UJD0B7w*|BTr%T~%IlfN$_SchLvn'
    b'&oz|`2sUq6QtcAgDyqZ7xs7sULspf{CsG+F(2DCchXK3TCtA2Ij6E4eTePLMcy`glc>c*(^X+AuCSmQhU43X(f*zqLcNht{fO!q}>S5(~Z%5A%<9E18W+-i$'
    b'c#InR_?KXXVT&J>txXYQltGOLq!Lq!FKCpJwNQWJ)zqAAq1M}7b!gh4%?Mqw5MN+x?gj7B|LpisgX^vLEwl8LX%_Pb49XTpc4&m|TI`0_T`#@j8cO<F2$u$V'
    b'F{<+R<}N`)r(YG%WlousqwsBgljvtny}R}P6v^Y#9G37C2=@gh-vxP`=AU3{0fOjE+9YoIFBozD8g^HC=1^L$la;W1Cb^8$`L!IZ=Y?a*QmHXmPSfqvFVn9l'
    b'peoY8hfBwg8wiJ0MXzI>f_nH$63Pd#`oj^{ijF}lPBqBDG*pgl%uwyE8`fSsE><J}48-UmGtEz5%W#u!662-YYnru_`4uXPc{dj^F8uLAepfh-J*c@VY*zqE'
    b'3svmHEq+cWfF4EknY;6hC)K#t7BHK1x~s5X_y@&gmkLsgsNB~)e80Y-<wb=P60#C2FC-e!m69uFW$JB$$sNNs$p1|sn=Ta_+e6@3^b`5g{BZ{kO~6*cec-jl'
    b'2b2}3DJaj4K`w4ViRg?cZr8K~LnoNw4(AhtpY1mpHEerYt#%WO^ig@L<M_^{Ft%cq5<*3a-Oo==UEgjVglF$Qe7+Guq;218xoIIOxbqUQDa!J<90YkM)ofz;'
    b'dr%SB?5zzIyG5yh14u;>D#x){)eq1YsB1&({7dN_$KSxWYR3yNN%Q@m1k!%aByk@^uTP)&L>SMs=SNG%-W;K1bK<zS#JZv{>mbeOWuy~aT*>v`6OvW{{<@@t'
    b'Ae)(xWo$0DYaR^kR~R((>|LfXlGpXIWES&#UceBhOYQ6jQKc9EyU^9FoWMMx$DXU*Boq&5v83wL|H#XA<oyNtc7oPnuny!Js#qh-1E;XTl6W{t&@22~gHaEV'
    b'<g0UqP8%YGK@5db@Q|T2{y8=vQ&>UzmgUV{fAKEiaa%W^qqus1gyrd(WQ8p*1Y<Z1+Wm8*3exeYI{%y0Sb^5?1YoT;QG#(MCox9yhKy2kP=$BY0tXWi2_}#8'
    b'ur&?a@~<dd5>Gahm~avNFQ;}YM{9Z=Wdh+u)}yZoFc$i)>T4mGlJ0Ax{Ru_Qy`-TK?^gl~Hh95se7~9h%#@U8`HVSsFyBPWmPc7>%tvXS(dxl(M?=g+8n*@G'
    b'mrIE{;9$fJkj7az?d3HHd{;C*2FqxJ>#&QJf@VzuzJ-LBCv*%J{9~T=Y}#^!IF1?W?8E9^wbtLfV@ecg6uKkUtCKZRwwV+!|C2DP$v-Ppq#Gjl6iJCB!ag|g'
    b'Oy=vg9o?&O<g3CDFEtQ1N^J9SM(%+uqs92|i+|0|E8%B=aXbEsTvt!vJ|Ow!P0e$oj>o71H_`~Kr8)j5jh$sayJrHn`*n2}JhZYbOY#cJ6Ex=@XiLK0`fK7l'
    b'gy>Y$*lKlIS?>#u=bP1H2XXy7hswW7ir1(KJa8YTj*Xz?vOi$Cu>Iq}zFdUiR&mEMTuUa<vUQ7HsKAbu&rq8D=R8mLUi2vGRUD=K>squv@ho-zkYxM!+zr3O'
    b'B{@h8&qC7cf3f$3gLC4^DKt`JiAr_aIiVPu^LO~BL#|mtJ|c`MZ0c5yAPkK(1@Kga&)=TD^hz<T+}|Nwx}n7DSjCe&%UPpaKFeH!70}u&#*=szN9XpAhy1-?'
    b'>n=N|>$fxQ*~jleLjuM|Cx<r0p;5>fg~97UoRQRQ4?-qWNE3ZenvWhe|5_K7P)?yyD<qhk%uEfd63l1<^O7_EV?16W$@-ptg_r$a`|AK(a)#F}JTVHq)BWc&'
    b'D2<?2N^PEyL8l{1uVGm10fRWoW3VJQkKQbJ690jzh)&{mE4iHL8i!Hil8q4Xm``w&4YEzJr1b;X*v*{-Nu7ZKNF*}|qr0rHwb@huQotxQs|i=&$S(Tn0mQ0s'
    b'UUKOkQHIo^pzB%;NQh^XNbl!;LT%fj!FOk97I?TlyiLRom^&;c4xKe@x*q*Da3KB#PGMtcan@)%noy56#e_GiEU*m-kZAOrb^O8y+wL*+sl>4D2Bi|IFahJY'
    b'c%<E9J#^wNHRR4zT8-59kTx50qhN_SR$+o8AzI@w9VUM4Mf2d07C2V5-eWKvR`yHYBG5wZGuCTD%?OB+O=;r`xS5^eLeAzE+OZ5^-UB($$u+?M^sK_49Di~w'
    b'BbiDyevM`@&$$@b7{<JPK;G{ZvMSZ-Ljgzx2{BwRYYR%8srCK%YD0N-dJ4~-&SLx!1Ces@N6sO0>Wvg*{)7ZG(v{jCEISzmrKXFCw?U6-Rr`k{emyc0ep!9C'
    b'YfCn^01#C013~|y^P7jwWEE}CZ6W70qn#*|H-rGnC`%-`ymQm9kOd&79$&9e>(Ln5tv<ZdV)z<5HXY2qc;FV%QOTE54U4CF8hp+P*fjBbtd1Qy;q{8>GZUM>'
    b'%S_ke6004u6;>edxJx*Pgr@+RJ!@C3+oK-N7Pr^Rx`d8<NIk*Fdaf33|DFoCIYh0oY3`%bWRt>8$bf5&+;+PKC*5<h#tcZsefJ>?4*AQD4%p2Z6I(PFNZxwD'
    b'jA#Ra_SmRv9n(}H5v~C;m>+d{s%r^cOT{|lMn|AN+mb%RGRzm5J|?}Diw9BmXi;UH&i3SAb4+cI=Lo8au0fu^25xK7f<6z>cifM!DPs^wrvj+t-<aikeE=E@'
    b'q~Q#++)3x+aU!mZ1Zd*2R;^-2wBG8GVp(aX#>DVXzCM{pvWW53ofqhqKBm`7TF!R?^;&hZ)aVYI9oJkd`~6+#kUHj()9Y9ZzyST2Za=Mw8qi?7V53W!vXfS9'
    b'b`5iJM!4y0tEwZz93LP|iMFI6xqvKxwNMVd^rbO~LN=Ueec0DxwoKWOYjJoTr?<>QUzhdG*@4Qylo&So#H0NLD1cZN^FZeS3l6=%0zP>=RYzGlt(ZJ&%s^hs'
    b'ka?&cITZS6X$LCVer@8N@d=?{ZpU|<P5w&hM9k+%dEIbGXv}g_g_Uf{3U7uQ08ygH31kK=E>y^x$=nO(4R;qKBYXlqHO$v~o%@1PJUo41N;Eb=ywlKhA6Pzx'
    b'WB>9EtARPOzmH6hGLd=HK#p9)(TS0eFE{g?aMf|`R4*rjhZV5dGC-{S-as^)IRo&I$&O}>z(c2I+#SflJH|A++E2We(N<Z(db4h-9*~}XU;O*=gyWvv;L$cj'
    b'ZMz{LMUM4K<nk!JEAj~__IzIt!U^w;!q(Oj!Oyy<u9+VsfIAmZ9iJ-}8}CN6ph=#c4}qhmYEDS&0~QHucr`L@-**(Hu97ieA>7adJ!)5<xoKF*k*@b2UTT=Q'
    b'89FQVv_r>^W*;@_-xS<NF0ZG=I3%-K2<K`1z4d@YB`o+`pkX`(Gbv6S3rQa|%J6b!_GzSMue_~VejmierAL`L(W%Jdfr!*ce~KUo7VRO2PFQSU(Co5PBT;kE'
    b'@U%m{EHxa2Ak^t#F4)Df?t9)AMbmwPo;TsWGRz&aJ(5fa7jF+2rdFF2B?#?BcrlYso6giB%KtOAse9O717rzVwr7%_xwCS#d3)Yn(~g=;gqJb7`6A~DPbA*P'
    b'7V_r@(g~|49%tKDUQG5&-~suu$5PK0QdSfxL#LfP=7*_vm@zM|Fl1CRQp@aKwceL)7|Qx502}a<n*8|X_--H>pHylhSqt+_8bJB_k1xNsT%cfC>`SZt?uSuH'
    b'zK-I7jTrW)K$Gt!u%poafmT*um!(u)TNP5XSGtT41)u-!<_a*72}f|KDCT@DF|W*jwLPDz>x9)_5$zg1WI5QhkqGt|@-XaJxzfq^j04up*q;D$M(I0wCu3Zp'
    b'ogT#AE#JYG7w*726#~K`AelQ%#yVZFEfcfVs8FHM^loL|ExB4wqto)cy8&o*z~JjtMnQ?6myEkLKB}4OAI$o~7?xSGSPjG#kEB&n9mQR{TQjkj^&fOsoz1H&'
    b'FUC2%X@<5!gSVwXHrg_~16Ws_wEHWHhUm&bioD^2J`d63oCNVzgUpw1Aw5%ZUxN^Ab~pfGmUO#J8>q4RkrwuSKsRYQ_8kQSKbg_B4~yV#gZ%0uz;0H@+3l95'
    b'sX(=N7J1fJ0)m-GixazvKojnuTW)%%)Aw@b(q{A;rc=uU`}yEDw1xlO=Q<qMUSUR8PoG_9&Va_(75xi>`n7ZOskz__<dr``?|Her6699-V<QCh<0K-HzsaJs'
    b'Q)+Cm5g1Ce61XF=M!IC0vdh*cm`Tg0Z@p-zUhfWXBRzJ(BA)SSkR?$1=R^THfmk6>1mUObd}+$>e-6ys);z&qr{UJ>lL~p?-Qus92F<~r1r!nI=QYu7^W*9='
    b'0F_u5q#=^YaF4p^C_{5MY!|HVFFnDJ4-723KpBATiUrfHAeXU0Rrcl=9Yq}bPT$KyX?V2hYw3|qSF&pJXvuUz6U}EP8%!%9vdcS+pdqRzb?Jh~%o-P^Y>*?4'
    b'B9Kd`%^<hTN$7g~Q~|omn{pcA6oT79rw!<U(|YvY<tGa{P<Q^a`)mGk-cdt}VAGbM!j++YqBPM)Rq!xIhY|%8T?^22H>`nT0jAQNH{EA1PS{xCeC|XD4HHm|'
    b'INbHm=l-PtPrZ{FvyvSuc1)=bIw7d#+?UJ=&A?OC!%SEhY;u;4{ug!wfKzvmT)+(+PcNcAc!S}~P5=K-T%8EBa@%0aDZ;m}h5Pq7N3bx${@IrIai+c?uQy2('
    b'XPZr;zp1dl`AyfCqM{N1PQ3u%h5M-kid)JrPL<y~C4>=plob8R7{y}-SWD~X5i`*CGoX(3b`aH@V$5jD%xXeIP!?kL4j|bCnz$|A7u+uglOfH3OX5CBMxS8Y'
    b'qs<QWsuL_RRh^-nJAovJyKu#7JiW<{>scwND(C2XixXJ_W9#neOl&L#n6~%B6x9GRpJ>p<2NmG+{(Z#$kyJ)L+~)ikU3x05QfpT*q>~Dfj%F+ha2O;%tF_>S'
    b'J)?3$s{^`{b~0t6RE>a=?CP9bxIoWnP<7UPNcr&g?q}P>Ky}QHsAV7#Yo<@n(w|+}^aH1bT)o7;+X7TOvCKPUZ>|w}wOF^6NjzE<-OCC;3J(@kjuBj}uQTes'
    b'd3QX?rhZKcb8RJTgTh`KQ6wrc!a%9c8GAp=bTu_kc&)A}?qsc?RgDJLnrhLUfG9H)HNDl<LsVI``&>NYpa^AC4a!P|#CDpswrpq(Z=*!tj#{WD7vR>(NTe64'
    b'_Rq`vidp^y_yqM>7CIOWeXq9GOE+a(@BIM}u+ec7d@#w&I&cre#eTb=-7pC7E!e|5e_=7mU^N$tIm^^7V}Z+Nj0RW6lqa;h)pws{4)z`Dpwd9C4|1S0zGze>'
    b'=9sv&ZRID)Aeao_Kotr!i>gNjlm%rzSR{M6`3Tm~H18_4`<S=p`ar|*Sm%M~wxs&V9p<Z;WOJJ(LiKKKV0Qo|db)D=Hg&Ooo*Tw!+5ud+Rj3v;0yOC^wHKZf'
    b'WMFT`lG&|x5}vcfp^R7YxV~KU8;$cDO_XLhyiQ0eo)8BFsdeR9b|KJc$B~*`qu!5NFnzk}r-G04f?T8uB+wJzTz3G-Q7;aAbAP$JjQ29_7Dm&hgNt)I5drJ$'
    b'Cx(zxqdJX@63WgfyO=ejdW)UlrX0NStCB#Nfo{0JIhykdh>+?#30qn~uMRw!OP>1MTTIpzhGlbBSQyhCl4d03Z7`kJx622ux|jca6_6eCZ1TX0+hJUvU%;nk'
    b'w90S4$iJ5eu6yHQQP<*W|HIH_nLy+vxf9xXE&ePK;o2!>iWY4>eR_Pc;Q+v<X#@2@vOV|!@Bpp(ii%nB82<OqH4{Ig2lb#n%w>(0eB)&Dm&txJP?rdMpR8}N'
    b'x<I7#<hP=MgJ5v2QXPPtD{!xdk_U;0f}#s>C18yFVxMB8y0hL;DDztwF4`wHZ1jI?60>Zh`a?mU4$>*ZU35$3H{my27K}%uuNFC@yRDvw%qF^B_pNGvPuj9U'
    b'6H%w$gxpMN<FP~G;@{3e1vy4T1uPOgEDw+9K4Q*ZegRN%{douh+7liJgE@YXcMZIpGe^Q~hMgxq!m_if@*sjavscDME{dRZC(H>ptd9WKT>?Snyz=2+U@fIN'
    b'$YtL&VyCN;?*WEG`Vojyk%pq<0p9LMg?GGuH36z`i_@!Co?FLF;wr%{z)T+KuEg$9prqNgm|)8n)?;hexn$t&hkt$Q3Txtt(Y+{^232*LeXfoiHB{80wAHj&'
    b'{nYjQQrni_msQKLGb96<LB4s=s{#O3PI-}DGow;sd*%18b~p5fpFZFnMQEcbu?-}N@#|c-fFU04M3&1n79RBDgl4p52W$_x8YwjU8F|O{jG|GCm8*;bv`(60'
    b'A_xWoc!BTAt3twGI+6-^F<snV^+H_W&i3aaF@w!7PZ$W+L=9~%2U9j&|G3KU?uH5v9V$?&z@oGPuxx7bn!>jhjh<DZIqhYIU{%ne@?RlX$*@!0kxq_XcC`-O'
    b';*-%C4j9+{G4&bVqdkc&ij!V5LwG+Ne5D`?9Lo3SwRVBILN)huF;Of_qe5a{ATQfrlJZ>w11r@bxNPCG8(C+*=$yiRGSKHzS;5yswT+48=VyIX<$J};_{39f'
    b'J{5Yp<2&bVIj>~}A(@xAlCN|58)QNPOfNEYykVNX>M#1?%U?{{bem%x6?yYhy#IdqoL35sInXocFxWK81vpHkE|5@4ABl-n+P;Wbi*U=r&NIkrg&G{>ZPxlK'
    b'9By4cpUsG46;NjJM<oRw!7>e!2n83M&AIl-eQ^849lV_s$Wpj7(&(CW`O_ihjrDV5Aop%&ZQcGQgz!=)QE?$mrFwTkyFlKdBF?k;9|s&4T2x%(SH9V^t7`kO'
    b'iWj{z&j5Zd_i7i5FaT-@1q(I1j24=P!KCk_DZF{c`l~SNq3%3L_5C{%<<~XMOtF*~{E0ot<P2cwna(q~nX1$5ow*%I%BSOBnB1&7ysYF7r-Q9@$T@Tbv*~Kh'
    b'scxY94Ej5EBDsm3O0*+q*%7nTM6BV}K3t$(!6Hu5A`p#^Aw~rr&dge)>raw(DD@MmmZxDO=b2HLj+S&oyJgmwxp>So^~}URP{C|r77TlFtBGyP;dpM>B_CVh'
    b'HYgVl$HAVEml=Zxas!RZPGxbuX=5{e1uzZ7zOZ8s7s&)gR#@XCs7?|7hjw>A#p*iQofx5*oq(c>iHjQ@nY0KR4=J9p`J5pHU$q<(j|9GFcESZ<TU_)5<(K~='
    b'I7^uCzq_~VDOux>IP#A{m=ywfBTv|*fzFzcS6(hShcO4-PuSZ9;0mJ-&V`hlOdtWLxLit@9=0VT-8nKIXz!xsItL&$$v45w8vD750{(+(ycuBomw^Yz)@C$#'
    b'<s~<|<%G*Ejm}2a7lRmyDYuh9;E$n~(-Gb!e}@nBfR{}{(k`yfxm>9sq@xB8?cq6FS>ZKCk1k|AqVmY0mc|7d$rw_Mm>7^hiGB&0EV)T6_RzPk0zWzWHJ3l<'
    b'y&?XPhS%^^jOk$=O*0$Gn!E^L<yB<jv-7T7$`R!HpgZIK!v<3dRA8PNuB*obcz8Nx6=!6q!5<(rc$o0#NWXnWO9rAbf^wn{X@#~E!T;$A>V)GZaZDVu)e~1S'
    b'1NIuy&R^N0D32iibIR;VK`fJoXD^Ze?Oc-b*8&$me<NtXM?unc;IF0nC0!BH*vSfktb}6A?{f|rjbapt3U=~-QvMJ2?r4N%C<;k#&=@{M_ht<hNgJ6Pgv$dB'
    b'ETmEzeAB$LXbYD$bs|p;d<}@{15=|BEoyRarI}l`C5cx_4JyGyaYRt8AJCZ+e3Drug6j&sd6rPkTlJy=Na5rL;kcmRH4(cQirc+^s*&k-J2(j~%oi9mR=F51'
    b'RdcLhL3k{NE>FAos@5EN+f8z&9sVY4G1)8FoHpp{{Y<z4ixnL?2xI|89D8gR0uELd&?XT2azgA+la^H|wxNge#SkMyk*pvp%T3x5T*$5X*kG8SdlDj9FF=R|'
    b'HHztvaK~N9NQmG%RC*e6yZh#H351Jqz9!C9UHQr7njvIORN;8}z7HrR4sU%!rCkFL-(%3|h_qTmP*;T9??6`rP7FYk?=wm@1h%1BL0D@Ww+z9PN{p2mP~3NC'
    b'-h1QBc4vU%msUQg6(^$R8Q6J+Ym0Ry^EDC~Y^b7P-qZddAUt8a?9*hz=PVJ;%s^`aQ~oBjSRe8ZKE8Evwe6>x9HQBIn)pxeq!zSYdqg=^(@4Un)zInOKJUIv'
    b'h~ds*=XuGHes0Fe-eS-Oa{$I9>x+Z0-Fef9NG#-z(yN_fcgWWjTSqkK(=S)#{-=RaD7Hp%jJXunQ$d7F`zwQUAfdw9x@o}-QAB$Hbr1#o^KQuA!c>&Zv;-}O'
    b'>Cn5h2DUGkI4-zeHYxA7g7<`r%^dsU8)=-}6=?32>amzVwnU*qp5R=`q{935Y51`v#HXg5Qs{iHzNtzgbz|5E@OZEGkIbVN{Y${j<$q$)KC8W%4xf&oVv^p1'
    b'23BmNQi7rV7{=QKKhHYZ)OIA0w~iT=r}hx~Pr{;@srhGkP=zgorVo1IJ>53WMcZ2r^&@*zRVh>a;h??#FP!U?MWvgnjYErKu0O-ZBalO*WpAkA%g|mOQ#7|i'
    b'Y?6t&E1+W7^+Gg3m)NPFX95PUO{MW3_*%0@BGESkey7AcR-Nlm;b58-an2STcbq`i=euyzBcdjjrkHal)i|8)bgD*g8xYve43QrE55BAp5y`)=R08IgnjX|g'
    b'=1(2@2o&2lXMUVq`{UGExeNqYPj0}{wi+1WY9Sn%ZVfNVqGIi0{>Wt!W1Lq3l?KXuX+V!FE~8>bw_Tc*`3<US#Jj<2-BL@@>>4W({5!mM9X@_=X5Y%uFIGM@'
    b'e4=w>A{aDZGaqTSb*b8xOeL(SaA?0y<eX9DWcU`PrfZBc`k=DVav78Ygs~GnU1JPML#buBpy|AkK@TnIS4G{HC_*e5xw@ea<N*Q#*F`VXWBG3C<#*l=(JQIw'
    b'VZ;!|UG8y2ORjYeM{<d%boxLeRW(Y$3xBk*e78t^*fl&%4b6Wz7FB~zO?H<jTZ$u<FA_l>jW7m2oUxhhkzr}3w?Q4;eQsa=T&NI_CNhM=Jv%Q8ITor$0HM9L'
    b'GJYs&@7NajvomFsOTB^NTZofpPNFrU7G4-{1qK6vAn$`8nHv}e5ubN(UvkMXsP_%1MRYRaM=Zuu4Mmm9?D|Ib%hsVB_|Q0IXMT7g%?gFZai>;=UCM_vLp-N4'
    b'B*^(z^J9*-%NgbjVh6$zmyyH&og<oLNXpRF?5!HRDiWM8wN6Nz<5RJBB<M;-Q*7=ImC-t&D`IO5z*LaW5=^B(cSEb!0BKiZ4>jm*6H>k}V#{g)cl4A`yWw_l'
    b'K!MR|^}hP@hZt81!_Sa%V#}_RO*uhYvs$JL%_@>Zaolm@158COnxzqTuFdz^EQ;)CfGi8c<JE5_xd$mYYV1o*Mmu-4p=o6#mfCiCy+O($^~ZF_)7_T@B7_L*'
    b'm?<kBYgO$9mweAG)$F3#BItR0(eiFliXD{qYhvtoi6IM%pSWqcvCRVIh-5fEOe~&m6*2*($^R4(eb00g+W;)^X4DRHMroQE!o{((6=5eT5NG;=Mz?5v`u;Go'
    b'cdgX&$bz1(s<peA?Q(p|noo7vv|6%J((uTRRVPZxYR=+GovQu6N>cR)DH0IPMB$_zkHzvNTmSC=NiJ)7Yh3+l+qdMF1B10$kN?>iTqx`1610OvPgxLlQ)f3+'
    b'iwcNVsl4tJF1gKK@LeEDl4PsOy(<)L0(f*dX^0v%%`V(g|Cfsv;uA+3_9#Nmhzp6bqXHBBYv+A&(hXkPb)g@v*Ia)z`A8}{v-q{q%$R2wDAtOhd&x?Ap+H;T'
    b'cIkfNX_DJl)0e$Mpy+G7mj*{cI-<Uiojl3%b1Iv4Tr%4(9kXX7G;`kT<}Q}skcAmWbH@wtH7Wpo=gf0}Do3E?c*n&vt<ktWAC&2|ht!gAdJ+Pja@ZLt|KWfy'
    b')-9eJYx0Ag>#65YlJb$G!Or+Hl1Vnm6&Ry><6N{%MYkGeoeJ1q-+R3t7<){%R;(ZyeFZvU97|^}V=!=|Y}JBU0=9i{ElwJl19BL@t)@qRlDXzZ_LuWt4x3e%'
    b'wi@Y*Bwc81fi4Aw=1ILdxf9&8h48!9=fB6ni4MSgQ>=(5k+1@7sH+LoV+IE+RSk~9A3wwLh>KL_Flo$Y2nb*4!R^<6R+xlimxSQ&T~u`aH|s~Pu3#f!f8v|+'
    b'zPA9+N(Sh(q?S-FWbm4Ker>WC7z+<zscP*&W-%(%^l^zd%{7G<%ywbqW^lo#f@{X89jD(f(3^`kn5C=>*z9_~G4AWe6aax0T)MrQk2(3p5GC^1PbB&)h(nnJ'
    b'E4uo~gKD?{Al|gP648x#xZ?4_%&kV_=X_|6W&?v59nYD%NQ}=`HnH?0JHMrcSdl^2H5QomIngDl=5|4`YaqWZMv<TS^>$jU<6o|hc5QG|OL*{)RKx(H10fsN'
    b'D)fDLkupHjZXQ#gE&C7cYg+1R?|Ud*Hxr`G;m0^O9*Z6mo1jT<fA4-2SI|Lef70>z@yPGOVSAVw1>QA>d6=h8M=~km9G2IFPV{?|AIC)Lks+3P{W1Yu9|zF{'
    b';l^pi<OTG1cGf|`$U&T4lFT<JJtb>nj+kia1t+V#K2rLGIp=Ia#%rdNAhwMf3V6=C-D7Cawx__|=my)8;O%P8K%GZ<0*O5JMvg3RV|X}R33~`97{D9vc+R&$'
    b'N$FFFQjzeLki9csg7UOOvTVVnDc1z#LY@1^{Ui)(nL7U*uj@<o7fiEE#ml3J$&zj!uvn0s4Q=VP*yEI_6?O2~UiuA9O=Y<sDM&psNbmRtK3cMxXBTetat-1y'
    b'aX7!ojy7?G$Gj|TVi?d2QF2HtJi=Toa91%9mWe!kji$@GDHK0$q@WMA-&@pro;S`3Xr!+!4zg^1%(a+r4qif(>y!IvG{ZuxSbXa2K*SR7z<cYTM1SiV(;a=Z'
    b'!hyrEe{u<ASu0nZ__K0^i$h5T`_`RCaxKL8>C^(ItMn2{Zc_*D_wu_l#o((mc<8AeNBK)zkzQ@rY50QcYV0{P8ag}TE79MtM-9!o8i8@{2FOFhqu3^EXWn&z'
    b'SO7wP`zs(mFAL!QzGhi%1X6&S@}1asaI)@yVp`Xy6pvb%@uy<I@yhS5$Jl7MtN`%tY?R&h@O{oEhf<GO;;aky;fr={8*kLbc}Q(GC%(TNr5EjG>UI!NsZ~|l'
    b'Z_FoWw+k@}H@lJ+h>aa3&b(k{X2Bv|MoBm4#fO|si!IRnw6bcHKkmGxj^2a*zlHEl*{gJ~zJHJh>wk@T_rWD(x^}G>{V63+$Oz83k4N#OV;``#mT{>bE+WM&'
    b'Jz4R7y@ml6cf)`P9qplZ`q}7qJ$AFciQw9Q+p_P=UFa?7TkYBzH`L5uCp#g##AMjN5N7a)A5j^U6q$VpD%b>~VizY!wSU>;YMGfTwF_D+?z(?-`RA=YEL2^X'
    b'kPtd`a)_!zB`herEoDR>*N<Yn%qRPF%6G!kd}iewxRmJ1^b;tQBBJ*01M*_iQfifE7E|)Hu;u$MH~O%dHoKI~I5o6A%+f{>paO~^CPOX032Pq#=)2qxhB$se'
    b'bNhlzr;g(S0Hxi-@wa2c>kDH8s3O#ID`@2s_hwW}gm^L3M#Bc=+!J!b!o|HD;KBnFz|>fyBP+vbO7LhDPRrtUAeuRWq*u!Yp+Mr6+~CvrsriQUL4=lD82FaO'
    b'{$LGwn~F)gMB_E?uP01fG;EiHRzVN+T=JX`2a3lT*{&7cjJIl|NfU|veaTICn6bD;gk-NAuGe3%g!KQZ3e5Potl<dZ^)tQ+#b;d1F%9}V=0g3nC_m~Pi*Nxx'
    b'l_O6g0%^Qw9IZZDY73wAo#s8!Ez#C<+hm;*`v;mJNT|0!t+~;Ms^kQ|tsTu5b&Mc5iNd7Y4MI$&6z!1vl#30<TZ{%>Ub)jsHuJP6_zm1n#uV<ZON{tRGHoq;'
    b'9oYA|4P?l=f^0_tT)DVjhCM3_1nQL}c!-L_xil*i$N7BGb5I$g&Ry8Q&MR&{&lrtl=<G$^o*r0hfA0kZw$(Y}@jp92Z-ZMbWWKAo^)$l>t`JWPFc{CNMP-KQ'
    b'@0a=>0e^Y_``+a`0@Au|0y<X~b;s|Gm_3al($(W0!=U=4H}qLVJk_A~{WJ#@DWf<tn^|I!u%E?RX??1|oQb=VO!-O!`J8;3Pe8*MJEOGg(PBQ3pjS7&0oT<o'
    b'yNoKKX6LnRWmnAQ9Wo=Z)=JndxxdO5SVQpaSqa}KXX71>em8mn!dHF*E>@^j-gN&@%0v)kZoiMnH=(yui0KJQZJ3~adUt-KP+qE#nrOvp4s1<ICZGjB8J9t>'
    b'%r@j+DFt!ih89kiO<NAyH~J|elYj$2&4txjR3jgF+$JslAFwsV#2rupKb=>-H&)M_`fl2hbQ$>A_^Ir8fy4xPg1%vT#%{qo(xG3ggT0S~M0$O(2X&KObKHF#'
    b'i!rs2U2Q~T)PRv<m!F$bHoiIL$l5|@heI|Eu<y-jDPDcXl=+w14fMl?ugtLC?MOqvY@(#iKW4N^@^L751uv3{d5P9N<p-jl$kM??*BwE)%!jmEfG2V5ZmB0L'
    b'@0(YyQkcnHfYEdrF-5H`k0I&2+H6^+JkYJng-M6sb&%mZhsmlgMon_FbedP7_23e1WiuOXxRHrLNt_jHVtovBtfi&>%bC#WmaYe%8+&Up640A)<kkd}Hd`Oh'
    b'M;jX1gE(rl>KW4Pwxtc*p4*z9<ZY9&{k3A8^M62GDN&p4yJBJmODkqCwggagJVluE^gq;k*Ld-EQ<`2B#?RY{d}}FPz91vY;%IrEq?)$q$?-eye}$Scp&)Xn'
    b'1e0$B1op@s(sClhzPj8)HO_<ktKmViS`^=u{%S(?D=fzVX^gyC`^78=1)jgu05w6{GZ#!gRM|<vl!^KPgEa<$Gt;%|B#hs@dGafmF2k98#SNs5os{_BH}<J<'
    b'3OkV!Mb(!@EJg)=VmhhOue%FVEe0w<0NIK><e4wsUYl(FgN&pvqo}O42b5o1Um^Mg-I!58s&>34&^uYh;>n(Z5Und8yjUJ|Qr>OK<y5{WVf<9|f>M`4TAP7j'
    b'D%mrZce*-fKp$eugZ?MqHUm|Qze$Nj3xXVLQEb!vM)<Ni{v5ZDX9d)#-mNd8`Ak7%b<00xt_0*U-GB2B4}MUacb3e(2?E4nY}#Ka_8X#`8=n8baVeXhqMnG_'
    b'I)ttDv)jpLV8$rsES}U~-bZKT=li&=Vo@Yu-lGzo&BA6CHgbxR)7L$eQ|DFFgqWgInUveRVG0*fZn9J;$hZw&PjYF(mE*XQ`(PHN{((5Y2)%m{)@mt2SvNid'
    b'YS4L>H%VuU;wTG|jL*66q|B-4I%040yg!mBk|(+$<3xX@#_8Z27+Bm3BMF;4Bs!RfJ+b<-r$N+6nXPqL=*s><ejb0)?X$lu<X$<-jpXXXuFVKFZXJEY$0rrB'
    b'k{PFDQU1oz9+IDbLL1$g<6xV<kA)MfD*3SqM4Imr@}#Fgqb6f8z!W>L3jtW(!=Sd<QDMz)Hg=l>IjM<dOTl{E6v%v&9O407r=GJp%SeGS$BVN9rQLX0gXDBR'
    b'VvUu;D9;lJ3_~^N$(VqPc~};mxWdRBU9BRP#~f-BXWHcYanN-?bA>#a?L)&?5a#aE6Z6fyts{?kHW%y>4V@64(@m%dapnF%lg|0-<TVQU<!Fv|=pm+=se>@y'
    b';k7+k26#UpM|`d(t`RfrPclbwQFpYDY||q5{()EFh~lvxa_%KT{29qGMZt5t`GerI<3C4tsoEYO&$NQKC~68|jqE)*TNlB{L;A-gKt4_NZ&z;If5BoR`B(!w'
    b'5{JK4^`J?`v6u%N4}eWEu-J9~SoAq^x%t>=)VjnGr2qg+kcMTM4M*JcdSO0q8e=|sF4oP^P^su>%N-z!7OLCJq~VpzXQp*+@00WFVClprBT^YkSPY0`8Bgil'
    b'lf$5%F|XjPbd(U(Ri#+`i=c!>(+sC_7$x43#AV4U`V+%PUPDoUFI%7bW&Zp~Of#ZSQ9qet#c3Yi*aE8Sv8!R7DI&_g(gVT8UiRD@Z~m<1%Bj+G^hsKpBv-z1'
    b'Hf<G+yI+{AoXwWkU#mKItrf4-YV=U55XWcIBtcZFokRkgsI$9|TwPZVtMaTwu#@}T?Z^t>o5DhBlK{Br4!1T-rTIRiFd>PXbe!@8$-SRi-tTKoiMNEjwW|!p'
    b'Z%#JY=;UMTAPB!0V#x%&m36fZ^itZu)g)6{MKohVi4K-{ChVY@#JC%%-X94Zz=BsS7I1X*&Eqs474L6#NdU)X=XfK$-AGTJ)1ZC`3?QGyUct+A5)!%$CpX?o'
    b'`p2cU795$_2FQ~{zAdM$S*dKWzQ%UM*=!6NG<#jWP+M2vl)jY+F=R5_Ms$q!c$Qvcj{Qt?`C`Xm*KK?hjR@T~4!gJkKDG)OMiR0$oxJ8+91$}_6$n*;;sC5P'
    b'&WM()D#<*SEaZ<P%OS%~T)D6{W`v9caY3)-KhLE`RvS|I2Oz?x9a-F$)2sKzq3edlq}dk2UUswVXBv!wztGp2Gpe)!oARh7A^7iMpV;h4{TXl+BlKBzjq4Cc'
    b'ED=Ee{vE*IMl-JPNkOM2_U)8;0sMZLXD;eh-PJa(w8!3sYt@+BEDkflNYqSEL1=4)Q^?J`Qf1@lU}zcchGFRojK3Jl__0Pv$Uj`8$T;HGCq=xB<?ROaECH{r'
    b'z*$OWp3s|C+e#IP@t_(~TLGP=v@b_Wc4mlUmglo54+6V^jN$M7+@F7~`%eJm7eXzgrJFho#11d;TZqQtL}=X$aP`a)p0|;@fm#xFG%)?gxYWSO+Hw=Z>fS6#'
    b'Ljnzr*z?*cC%{Z#nhN3;(Z;3CuX3T1<xrY@G`ixy7AdGMAX4!hL_E7o|E2<tCpO*XBK9gQR-^0zA&Nv~EcIWDPdGt)obt9>eWZZ;s^U2tt7OVfjp-2{;Fvex'
    b'9EoPqeQe0)@Cb=kCj&l@?wRD5B|Ru0>K8kI5-|hXG_trRQK+#$e2j78eboYIPgi1+D|-BPZ|idw{!Ok0cU3L;56T>mT}V5-Jz|>T@!My*uEJvT|G2=u^iXQ@'
    b'YH;-^C{T+>($b<es5x%BbXJV$1cLXa_})fP9}=j$Noy=YEKKO7Y=3!#@^MxFIXK&m`#90HdX1!R52f(8Be8!k01G=*l(S<#hyDqRO4|An2qbgK3G!ZXO#Mi`'
    b'qmspq<U4GG?e7s|mWUF|%hvO|&NHS@=8jkiv8qJQWovv?A^~qT#e+Fs_Y+XIBc7K&p>Bag!Rd-L!QKke*O58=4$nCA5*D@t(?W9(6%US$1z^kZocjN}=(|6q'
    b'KQ=8`ojFMj_}^EP*e$d|28P4Mlo3fk3g5x?BC@mR;lIl5O+&r-5H_3JTg^l!*a$V^3kiOnls5I8-pf%MVq>?dcaXE|pm`^b3%Ss+=GNi`M7_P6w4Y26O9fvz'
    b'W{C!q1BSJZkA2_<zD_C!JVSDR=4J_;ji_$WE?vh5E<mnaV)V)m!rpY*IDxY4wrnPKkgO|yM1;nEqj+%po)4G%O^nRYQ>uqnMWgPXJWEfNAY@KVSVs}50`l^~'
    b'iWA|pIxmLCC8!!24QfA%<pPOJ**F;EZJ06%aAL35*s%mrDu&*5p<E5_O<Z@r0F%`1)Y#o`8)97#2tiW=TW+EZ+wYNKg(l8o8h%prU;6z<I=uG`+e3sxy~R8P'
    b'nkk<0X2gLA-gs6bYRSmCEql={(E-@o&nBmDk@8jqA$&xx5UK4KuhMc)?YAwhG{yr}#KlbDlw{QEDBcIdE*SG&w<Qx`DG}JQ&s%1eyy$y(Y;*K#8{Ku;Je%mx'
    b'c2zv{_pg#TqfV_AM#VPgUTMI|IQo7~UOUsmWE}q`D69M{^{>`AKkwUD=t%oVeNV;XNM&5J$$$};%sd)Skbzt^DMA810EbM72Og46t&z;2+7g*-Ifln>qNM3*'
    b'CqKBXG|x2@3?4yKRcDQ7G$WafWC(o~xOs;Mrr8uE-+>Ml-Xz^%xVuWpA9vBm7ZW(7Q@Xj?3u|dhV99o}J#~2EpwR0<K13I5zxhu*6m=^Cem(1M89~#ZGdn6c'
    b'&vhJir2Ms2n{7i|wmM2Qs{sIsrTr>tSbhMO4M=l4`IvtBEU&c7<!vUd4+&GJgT#(7Hc>_xwm+C8ncATU?Tq8mY8osHQO)>Lay^vbq5~cedV%v~_YbXde0?fT'
    b'aDLy1YI;6CPF{~Bzaa{@7#x4e^CXTCny9b~DRjWHeoStm{qkRCi8SrLKI=YQ>jP-V6*bU7t8`E<8n3mR$uHe;P)@KJ!fJ8+eQQN&YW*WI;02J-M<4p1T(%p9'
    b'YNn+iW7K_ts20oAbP}H7|8zT7N-_<EiWMOfw!_%zwFQq^;@(XglyZ;2WGoKK2g-D#VfR{C3zI=BE(sgb*HVSyFnsG|_AG&#tdR0lRrG1E@C?l*B+p0QT;wBu'
    b'Bz~CPh<Woe$!f6hNMb-kZqF$584B-y2HKDlnp^zcp<<ki_mJ@!XZD(B!gksMdi^nQ@tIlS5&}{__TQLmxA@@4;W|b(z#90?eTvqER*zEOeYi@%J^QWWU^cg7'
    b'3Ru%D6Zhw`(O0d-i7dpGAXY%zk!9w@dz$;FSz9M^j%W2iXVE!pF*z3rksWeE*Q5c5zuc?sH239N1sru_58ef7NJ|hv>M9)(0?uZd<acn#$3w$w3`}3EIBs_D'
    b'<AN6wz)pv-c1fOazHepP!w;)_OACHS8*<v{G?2hV?EdBML90;9>Qtif0_?szLfSeqA9jQz1ixg+qGi!({>t2TH|RcrE`nNF%SchdlHm~u#_JKXI&6rPacdE$'
    b'd+{J{W5v#dUXV<{oTf}1#rbTZ=_eJbJ5V|@RU3OZ&Zib=_)c&wZ>(H2=OiA1Haq-qMJbMOBX2l}=y7MR*LC?{1!#!lZQ|n%QbvJb^zTjyRu|@V4Hy9Zo+r%V'
    b'_^ZN-hl-I|Lm%1(XP1Ld^979`AINde(KDJz+5U;WivLqL?XS-9k!QLRO;~Qaxb^!|<X<?Q2{w98)RGiu-FwG9sXq^^zp&v?YPs~CpH3@sc(Dr0QtoPYW%c>d'
    b'NEw?i3`+s@@gD(eT~j%>k3;C|pQ3xY;0np!$!A$`Kan+q0SQCh4Jn7M8RIp2As4`vX?iYqN`DQSc0iAsP(rSU%unYqYsejT*Dh|-+MJm+uMM+c)ifKX+2G#0'
    b'Vhgg9=%Pd;Bj`8~(Fje@Wvjaxf`}NjOCBmRLmhus3G{E3G&L@k?{hY}FE0LY!Qfe<9FudAhcK}g^K38yRs05U>*mPHW}_EHplKZ(W99^RoXWHg*^t%ENfc4H'
    b'zHs1^L$GMdcq*vq=}s)vGGcvB4S#-9HF(f&2y)PH5(8ZtnWP>fy)W}GD0#nY!MseQu;EVisF;fYxlNg)aHGxYbud1tj%(A{p0t(&R9>D|1Oyt8CsLx6p7;FG'
    b'I>RawC3Bk~3a&P%T$^$rz3}NF-kChwsoq_5Fa3yDEb;7pImIQdaF*d$8=kSN5pN%B71Cc*JxOJvJ3_nK(XB0gpnT9F99z$3fB9NdImk!(lO{L0Z~H|qs%B8q'
    b'h}9i14w>C@x8zU54%&z4zg2M+!3I>e2CnobSZIhqO{P_^5)l`2wuCBE00XGt-|~y^#P9<6O|G5iTZX^=*?|<uT6?%0X6#cM4TM}>rPzmm+=t5N2!^{~edXl-'
    b'v+-@ORrBRf@!#u4_TaRWPN0~l(|QxU`Hc9q;Ao*$6G+@vl+Jk^y#HnRn<y9KNdu5g8V+lv^HX?XG2%@s%D)FZLqnuj?unQ%tv^7dEoNQKg84|ypx5K#jPNF}'
    b'PAp&->}3U=shkjJY)Mi*QX;`X$9dT&5mS3s1T1L7tM^+OUno5y-7wzx*`JkypDXu#k~lU>V?c^!H+HT(M5suklLhcS`i@p*EWcO6W^+<rZp^~@5|6@GN0r4#'
    b'rY$sN-SdvGtphJId6?1M!T~mLYuAcvWgI$LBJAw@{YZe<lzg7vGAV}sQs?G4k^-4wCf436Hc|pWB!nAI;Vi&?HZmMsguk3SHnHcyu?HHx4H+qvOfa?Lt>JfQ'
    b'b%L`qyrAfqyw3L!BjcCz9Js2?o^p%FWZf`dgZlQ83RT15qW5<W^b%$v%k`1QlFt+E=UBAoWM4X2@9u$Kxukh-b@|f=Bk|5P%ddCr_**FQ=uC9%tcDwqk-Y|;'
    b'&ZjxE)+2P?<LI}E-NrgTkeJX{6`S*>Ywuy|E1X<N<s$^w6-+hJcK!0YP`zeS1e&=150)+{OoeL!+_^5oqz)iNlH6r_uz5#6=GD9*p5D`l<hv0pPGFgTT{%;u'
    b'5aLi^_amBFa<4uMZ911*O(1}Jr00-idrn!iA&sZrKH5WY-i^3t1xmxFrL5{tObdFWKN-GN|F-;U`X67ea;};gMQ>At5Sqa}-qa++c-kT1+5{!e`2E0WRAUM?'
    b'&&76UF?XZ3Pigr3Vac|)$tMpeH#xEI6Wi;nxcq{mqNomc**q@hG^3loeV9N1D`HktKm~C)cKYXf6bZMEFsqVtpt%Hb6`fau{`F~RM#anxK|b>(!&ri4(<34i'
    b'ByI5mFTdIOEhwEVWz^cEbNql5H!e=vyj_qdqE5})Qwg^9NN-688eZ?KXf3QIMtpL=QC?3pH}bCp;jd0l8m{id9BHx+mB@{vHiNgEODitzIR=n67-RvOtvL`l'
    b'*7AqBBrd_UJ2iuVN5C=O!)B;N^)#(bj<6~toJP6&?FK>wKL($(R2@UT+fxN`rCRK*PA@6sauBdp-Hxe>rMkCo?GNJbatiIhE7RIrsGi7d?G?7<8k?I__fvtS'
    b'0Cx)4YqdyVD<zb7$AvavsWi3)17W`$zqhN@+|8?n@t|k&P*h76$edlcJT1LH-Y$S_ETwyye55~b!f3j{{IIV+tT?$jMhI1=_Ucj1iU~7deppRFm?<khjO9Oz'
    b'TiI>+sEn@yBc^dSi;Nm>9#MB<R+w<C1gY(gIGpTqb{KB0{p~Jm7T8!_B+Gdp5N&>>7{VzZv@QO^yo?Ws&w8jgB3PLi?I{U5t^Uw;IF=oTGn}2gby_cCW*wZ1'
    b'(cYt-JV#2;<z2j`w-UI=;BA6c4lcfLqmf@jl*Oqz@A+U$@2%!)(m~QHSK`I?Wo$2$gkZfK8%ESkgBN<rgk<`~LlvpUgH`?b96cMcteDvY0S`{A;y3_2V#9c$'
    b'tMSo2U+Ugr5XPv|fQB%gNGS94$O);sSS0cR;5^IJ=q+2p-j$|Xf_o$;Z1QxhOxZ?oh^neWA=c(RVduLJL4LD2lU7Xd(koWK>|oVJ+gW%fQ?P}v>HmzVN8~S%'
    b'E;3diWUnXfb1(~v5P)jtU)gy?wi!oOuC{uj1nbpImyi(S$A$xEVMwrf+&jDih}P!(<5|T)vNSSO{}I}m1=8<zJHnL<fyEyc!mz92@DW2UD4+=$Vsc8O$LM@a'
    b'l=BEKnP0L9wDEM2s$ljim?3Suv0~4~6Ey%;&2xV-A<3!NttBLhtO&IB_BLgTXsA&pg&%0G$1*fsqP|4SG1`9CCWi%}Xu%I=nPNsrUr4$1d8WtfiovEC#ABUh'
    b'arOIu`NNAI&iIAc>cl`SaegS&Ds4G7GsBN-uvwO2tsClZfwmpwCfYglgo1^sL^rykMa08A>%5{iPA;YK$R9+!R(X+F6|E=y%6u+|G9sM-k9ZVHazd10kG~;N'
    b'^}7m)pdfPoKghDYr<*k_tc=z};0FE_JE>4eJ5rXy+O*KR;0JIY5o+GRvA?NRjz|Lrg_bS`zD?h>2jgn&1kx^vZYv?wno^jVHIosak<ie_>58gt@PuTf7FJ>D'
    b'++xaRN<Am;<~kCnbbRzv2B4$b`8&|`OO!`y#y!=ccS|-IGNBSl$1^i?RDW<mG8e(Gafj&K?fz!5ooa>iXna)O1SK>S-d}K*vs9jF!1SanH_Zm_OeyiGOUQI_'
    b'Lx$cqi9ecM!(#^iytEb$x=FQe@obB~agOkDhA-Bxzskopc{S5fbZ-4`bb6p-^T$3<SaodCLfH~Hrn<GMNhr$*)F>|(RrO83wG4Qy4Wwe+4)eEA03EKn8~P_*'
    b'c<cs!tgB3IQc0`6?%Xby&E@K%e$y0+`~d$3-A@xvVV-SPKJ{O6XnP05Rcmy)U@LQORW}1OJak5SKd&$~Fa4z8<q)v;K=ZVQAH38SlQQHxumxj5OU2OIX;!JQ'
    b'dAfG@T2>doU$QZ{8fKLJjh1ifbzRXl37n1Y&n*-e5itSo&RklHA@S0}5IjZg&8!G^*^;o9P;Zn^E?Er<`cOt-#X{enp87pay`b<(+AuzCc6})#FuP#qT=^QX'
    b'D68INyUuJ#qffQ`$5#4O(R$nrPLN=J!Ne!Skjg0!E!>qa=Lgvx-eUE%9NafEyY^!tP~z16QNC`PYcs)}p)*3)_Mj&@0TR{opG)+^N*o>JiiWZ$aU-_Db$a%G'
    b'FWJotbBkLfv<0aZp_Lhs2tTI@uEkOFY5#}*xHwYj!gq8bd;`cg=oJo>{?_93t$eerQ;(^Kx!_UIs}*RuL_L5&m_RjIOk&cpxI)IyBTz<MUGVTUYAIZqT~_zR'
    b'(k>2lG!gTfV`mr*qX8d;VbqYURArcI<hm2wc=&0nYU0s9CDtLuCaEZ#OSKb5@SVWO{zK+eUlBf}GGpKpR!(TZIFS486&M&`DhuY_25h0TN7T<6{@dEC(Tc%^'
    b'*vBYXKz}ac(V9Z_|FmKinDF@qbnRn}9*hbQtb0DLt|Z5_V9c8TXJ7R$MM4I;hQjnBOzw!keWi?Bjpg<RXpvwA)$}ZtJ7-08AFM<oVcYHHra9E001o6#F}1Mh'
    b'z_q5u%Qti0GP;b~*8s@^VLNFDuDiDqJ4iB)m*Hw5{hhJ9iNrR&3?xuqkhj-TF)S!@rVn~Vs;pB6Pnz<nW%7qo%-pT^8XkM8G>bkkx`TK<S`XEt%t*X`S2XrV'
    b'dqS{@ivw^+$ZXUI*!PO_^aJV<r1BRh#&C5F<@1!=+5EDG39W**Vp)J|VlE#CzuZT{?cWj}Fh&*$TH$f}<{@zwAX(JtVEBQGv02{|bGZW1(zHmlXyQH=Vu60E'
    b'g^gH<?}y%`$=E^@ii~vGN<}xt;tQ538H7Ht6k1;$*iW-GTHD&}^F8&cxVI~bPNl7=8;ObOX!`T$Jp!sK$|^BsyLo?XzIa&8i-3NG#;pV@)i;7INlC*!VA$L='
    b'V}bJ=e&YvWO}8zRRwt9RJSuH>LwyX+hOJ(AU-bn71qLdBCoL~Uj%3Y<oKdFgiKccO1S~PYqTpMH=$`Tg0a|4bJ_6b!+bpLeCkDFOvUu*98;XS}D2Y~p>hosm'
    b'Lsn+>^h`O_!M+4OO(V~Ay~Pg@YyR1Z4(VCEVGn{L_>-M|;Sahe`JyI};{F*ZB?x=EV5zL+{T9GgUb2SheU|CqXxi6!*w*P|_zve*p5%<qM>8B}*hfWJjbS-%'
    b'mUmcEiip|c9P)qOG@Ha{(JbCuEzJHGEG4YGkxk@}5*L<i<e}-`N#OZZGrCR_xDXMm(fNqifEm)MFZ`R~(+{dcRp3l{nc#X~fpMxY9Zv9_;Mq0a;xPmqi_3Qy'
    b'6{9Q-LOhZdzgTMD;7)jcff}znsOnJ)oI8X30<jgYhz!nEXvksI?q=7ky{t*xxq=uu>n!C6>D@~=BNeLXcxC?}BBAGP`|4V-9CdFY5i*dj{rEy2azEoaVT#uk'
    b'xqxD6Q*@#994PZ;`KS8%Ad7F)-r(r4mu>~BYtyA0nm!XmR0-k$Enu8ES(Z94eeQf&gg${(*5aTkAlZGodKoUAfMgCq8DM;pL?>X*U1ww^%AUt4A~q~&fG06m'
    b';8@q{P@V(}29zpW3G3EC*I@aU=ZIGI)W;&BqO1FHEJ(t73`(n@H!ay$(^5Vh6=Evub%zR_8CM>hU5s5c5qXJsTgf+6ZTqZ0j-whgFipZ-k4O@<J5b`EO4l`L'
    b'%9Z)ZogogSR<P?gmvxN*zG#_YlVYT5NVQZtyq&`_hoyi&!9+Ia3F5l!Xd`Yr=HK?-0!FTAKmtJmMrF1ofIHUq8d3!$*o3`9--lh|MwXYwRXLJsn)|iN&>z5G'
    b'*-S4WJ&PdZ3z2a5pUinw-Ar&y7lqyRRO96zD4dw;Is&?{^0+Dtk+Q+lggO3Pld?5qJKO;5EMtZy?46nv3fk^DCwRZ%m%}WylIJTWRM%caF@z5yP#5a#{~VYy'
    b'*+8s_2SsbCYl4iRLx8?yzQd4YsL^%pTjt7vPhx}Pp%`5!Ai@65dJq^EZJ)ER8&2BqK<BtPE+$$=#46mYMKK4#p(E=xr*t0-<1hcI2VOSWP~z!6|FX}%^WL70'
    b'$6nr^RPy4vEc&QDTo6wl5sNtQrLBJ$8S~f3k$}A4-_50Oo^=kp^Zx=$T0$4pK+!hKhp@ub$dt~LEmPaK<d%YM(Oi0++oEAeho`US(mRrkxBDPLUvI!N#)>Yi'
    b'Jq=h6c+zP83p-Zb7EqZueSf3UPQmd*rTt=^7(GhylwHzQh>*@8!0nwJbQzL`h_8WUGqy2WoQIOq3tKf$K^({mLz*LAsU)&3;p^$fMo$F(TsOvd8G(iX<S4|<'
    b'eJJCU#-RuhPc;RmM8<!CBfMeB+Z}Pk27GW^D<k-nbvo@#KeFh-EIk}EvN&A(Wp_6*su#7Q&H6e>ggn@IZYP%E{JlEXaX{uu%ma#~%pCdE*0ImXC#QJhFF7&-'
    b'0?g+!>t`LF_5*}r+wOM)f6L#0wkFgVs<%+baq&9+AUhrk+%|*gly2=uo*4)M(dsENV0@ti^SipkiSNtC8lKwo(dY`#%?S%ZtQlLV=;I<w`kOU!lN{K1KR4{I'
    b'<tDT1JR2NZwj6>U0U?-sOwSyPVZ2D3N1~0kHvNmp^{&9UXAf*z)^VVWYJ{??`yjVUCB0OP{l6l=w@^}>z!BTE7ZdKUhE(l<_Xhv7=KM@9X5apiolFG;XSGXl'
    b'vYMTh1c3N}W$y>=Bk$T$z?3W2eFG2Z{t~V+)a$E}c_W~$JTI&$s@dXayk#tNK6;G=$4gq}dzewSIrSGCuLD}a;buu;$_S1jFf+8~Ybt9)9rpopm(=CBgh&?J'
    b'F45Fc{`fDsk$?et1QRpLhLP%0AoMW}O$xfiOgZUEy_Dm9c;^&G_7ra6=i-M!-*dW>Y`eB(@L~TiJk9L;V{v2wdL>8M!%sAxsHt~g_J>>iO?Ovq{VP5|If5>^'
    b'%Ycw<Yb=t!Y5fkRUwTlhr|752=A)xa-LR!bmdM{ip-7f{z6<SVXMD%YV7+TN*Hlhu7l?vO18J4v=s`7H0rfhpoN@AxCQci`c}W(3l{biD5o&9<10OcrGQ;YH'
    b'8|op&Ignu)Ci;y!|5znbf7*T9P1I<-6)%sKSS_hdo+P~szd3J^S}GlHWq5Pq;m3W_=n>4;GaMX@4V~ZyiR#9wZCriibOZ6|T~lN|C3r;W46<CS|K8f8dfQS>'
    b'RWlO-<d-b@=R7fYAeAxYe0ToFwS~ls1d8y-Z>es4t@Fq|$nZ#YmPnY@Ij>TAFsV^=UN`bLHk03PN9>|iK7nl&zug&)aQT)wci0%}Rq`0&2JF@D?kt>_5K_%P'
    b'+yqj6=_S+S@GaY3m5`hpz>67)-~`1V=(ArTPj(51l&^Y<B?l{Lcqxe#1=VsY)plJxeCbi1d@+N435FfDPOmq(>Ch3I0vP?(2WjeG!Mq~$bKWemV7?Otyx3OR'
    b'@#R!Mh+O&a{}>T7vd8We@^1oN<zHzF07qi?kmM*dx`qUFjLp6Jzo!fiQI+=viqD*|yraL44!j2$jxB8+8GW01R2dX-=hYhgXXy5P_a9Kn)@gTncE9uP@w+z='
    b'-&ywKQP_o>zW-ZzXtmhg?wKvNBmPJhWjnXHy8t@vmc3h25Dfi1wPLGY^*r!4M}{=orRz6VU0F)GTTJs|)UEiOpsHu$&S`p&__ypGY@Kt4@y1OK&DucAbGTQv'
    b'^1%^V$wA+Jb0C@u?E$^u=^yQkD_4e?9D5wnAqc_^(F^?7Msv=j1nl!KJoLk7n)M$;?2t)6@vIx>Vff~h8`bx(8qJX}CCsq&zQI(?3}=)GENV=VJ+r#7`U0^-'
    b'^+(MNPbH{SN^9fnobOAFnhOKeF5_+eKy)y38XLbA%#6pdIo49Ofd$<b0k~qtmK}ZbG=o662$kq_=#!eO&=6qXO2ZoYU1n9@7iHD-x*hl8ofGS@v)+s_aO?%T'
    b'6trSdKme$IZ)}Y@eIz*G)L=Xis=>LV4Qf@b7_}X2ymq9jR2CR_>5j1^1T;PYhO4LC%Rj2yapEVn;Sbg4(xX8(GAQrA+gJ_rRyd6TMdSfiYZSb}ca&a2jtOq7'
    b'eVt^MF+j%Esrct@Ae6$h{NtvXf3Y(P9izQb=(Dv%9^j6K3TNf_xj@bHDSEwZqppr_A`O6v!Q@0Mse$fS$MzCeKTtoJKVm4tmAN(srqopEAkjg~B`=G#VR{T;'
    b'<qhSQ!EZGa;6>>HPj{}_m;YbWhQ)n{ym-VX-<JkGRz{%n;Yr&SA8IBSm5e?3_96N3<*G`&^hn;QmYi=FGwv@0Oy-d*%n7X55x}M4^#xMud5Ah2<zWe=w=p3v'
    b'3hp5&Pe9ZSXNwKxBO=-@krlqzCo9$oU(ku~lo5Dpn)bJ&kWyRQldkiblYYe}rl3XW=gS<$EGDhG))l5G01oZLHd(qWtJ2<7s);dm)TD_&3lLt>War2_cFXWx'
    b'Jca^RU)=tU?OU%!vM6x3M*#2)!(4z49t`Ch`sN^q2fxyfN?Ngh8h!o;KP!cRy%)_T*6k?+QiB?<#_ZLyjUd>ZF#COA8?0?=k*!Wv?2mCZlyym|HDGJGR{7nu'
    b'qwxIod3;O%CvzTRz{0$4&SZ@aS;M%EU&bD!V?bTwf?uiLE1;3FMF4eSPd8-JBxAP=fh)g~wzYIMmaVg}s70{jl;?r_AT5R<(lsdUWGCMe%2FT}+N=klOcgc0'
    b'7LkRrS%-}n=L4Jau7Wh5-;WZDp4VBz34J{dePdt9Ri09R9dK<-$j(r*q|B|owPAgj^r~Z70VqeeAQ@(v|Ekz=9f+cjL=2x#0fq$ln#GQ*P^>O{l{}x3^#Ujx'
    b'7g+{pZQ*+_+MYY|w*$nmsP)B|IES%X7uhe&&+E7ijC^N>J76)Q0GGP;WIY)%!Y)F)Cz;y5IoG>9M2LEN^e`BD-ZvN5D`GY>`}QtMTr|^U!BaM|+@4*!2<60='
    b'XG8)hR<Y1-t-*YWklYTX_&AyiThx0&!pQ1Vo$#Uiea@Dn=<~B*A-oQRiQA(F`xt?znc1oIhFp+AlP+_r$ySB|Z_^6!PR)}pw|oDgzZ0UeP#?;{U`~p@p)cE-'
    b'^vj*ktdLGd$mAf!XMelF!4ungnJ4x1+qOW*9lTOg$&fc@2_8ig@MxHo^qj>4KL1GXMtY^xl_xhF7ze9WC#=8eXh^2CqDeTtzSkKAORF6$jGX}d9oS6BC8Tp#'
    b'OEi>$W`6&6d=L|7I3D^q)AlYL>JQe~-{^3F!qUGl{5-8SeEz8P)hFCMv{5o2<o>pOcem>JEk<~LGm|8n)+F!HVjDgYB1RDz{~JDdW9V&JizK4oE2w}Yh?rDj'
    b'L=omMQ3aMkJ0~6o);VZ$f)BhjypAkB8QeMbTmMZ?pn{=)=(e=5g1V;pMf7?OKC(Te@qDd?`{R3&uCvAtwqTsklF*82+=*~>!u$XW9>9*BWU7u|-S)JXxQ_!r'
    b'fa5+EUCNCtj{$Q6xEeHK3sYyx{MHQ>N8J8J+!25UX6E&}Mr)Z#9T~rHpceDH&c~hDE4kg5KZs-&Ne291Y1Rh@%p}Becq%;4h+a~eeTzYl>CDy!qIPOJhdbTL'
    b'OrbgsM<(<|u<8Cqqm~(LPKybCT1#`p%!(|pAhYr!4^|-a8)$dB3dP_%sss_e>w6gU(Ptm2=yTk8#OcTKU#o2Z+eVuT4J;uW(XGF0!5wjLzd)XvmawyL`T0I$'
    b'$;_X{?h;m6;ARKH0>xcj<xTa&#f;%!__Y@zgRa_G2OsKkw(W-W_vj-K>~tNRi^6TalU9#B5xMx=u&~$J>YFee3eNpr$2i3p=bC~y=n6W!m*>bEK!|2)o3vM)'
    b'b4_Xh9quyv^%B?j;63P0jn(qo*ifQdVlr+^x>F8EEXz=)(an(A+SYi2_F6I;svxAONO7bxG3uoNGCi>5LEijFwjaBSW#r(mndOwI)yIhmf=R_coH_LIhAY_q'
    b'6n_2vL7e!A5~Q3JT!iji6<bGa(+KgMwLNho?Z*(AMpOE|0$<1g3AeRsks~_jsp!<L1a2~>1lVgfjE)pV_TZNXVnj$TBUiPPRfNmI99-y#jw0s9`X||XJaePG'
    b'{KA=}PNA$&o>5~aFzry#FhHf<7KoJ{MFEyq#|z8<Uv8rtoD%#PtUk&Zug$4i8dd1JS_uNdi|i4}q9;wX-K-PH$+#0TB|<xS6p3Jle`#SMS>a0pX3>(-l~xNN'
    b'_bF|X`@1PH&*j=TnNn+mZ(@_*F>{d4eS{w&q>Z!!UF4|`{64R)WokI?C>VQ$_TZUkS7rbi?l5|GjU_hBykKaQL4QZa&rlGnequ6FmM8D5WR$x+Xz661bC~H*'
    b'mwsWS*tfF|n&uq3QvHOsqCR^N>>!#Vjmx;z<REpek>$&zOxlw&|C$<XozoJllFdyQ9_y24U_^`Q<10o<iw>Ch&NL5A8$+4v?M%k!g+V8laoiEyT*8WZzISk!'
    b'EhY!>&;~Ut>;bYUx3fv4ZIhMRom4!@cXLk6;4=%TbM<R2z*}wlLWWJxIdHtEqP1%K`PUwTk#R))-1k^UNygO7+{o6W^0i?KFC;_9E2+M<5udaE!CuY~?XQwC'
    b'J|=fPkaO5CHqM;}q+{sY>b*KFnktWp6(mCj_Wmhq-gbyV13jA>ZQz{U2EXJUU7b}Nu<j(0A^iMc12}~V5r19zg`-Xy-l$0fBAL~(FIF!779n4UWEK?`5UI68'
    b'<XR5`&;i~u2H3<7^$0~Jt!K#og^(w=g(|jtY&y5gS59eJKDWBo>`$C;c27Elo^fg4N#m1X!{MHq(Sdyl_A7F^;|=c7^JTveONbVqg>gbqMPVSmh_Qx^D_=8%'
    b'bz$TQZF!MhDV1e09^&+5rBoo6i<N%b5!E7BI-O`ysXs7SJ+?Nm7}X|vGz51$+XXC<>4p_5dS#pVD0t32h@M@(0uf}i%~>@$aV|DAk=7SNUJ>$qP5mpv%&*?o'
    b'g2N{f0@JuL40cTNovrY+RnS)a_E`woNi@QTmBN=TnaXQBDG|@^kyG$Rf5z(S0~z2a9m<%q^sZzHauKABoQj(URJ<3+c%1!A93q-p@_;=s_<bOz8OiLj_p$Pn'
    b'!DKS5!vIo9c8^$Qc1B+m;Lk7x>fhd0kp}(~;iXSx)80$o?*z4v&ZlWDVV=Kp(+6V|RvS(>NA^zR0G7fL=!`DU)xbX8o&V$U9lyo=MaZ&!<?pJIi;E`%I|Iiz'
    b'vS*9h<9b!a69!*$=1r|YM!@Uat9v>4S$Mo=i4NRv_?vv)YDrC(Z8#h~^i@9y#}{OYh6c^Ve;3g!vEtI%-n>rpc(Y%y#S~1Ddq!KAn7oK9v01TWt!9g=T{4eb'
    b'diy)b*o8hKT3uiDKB-O%R$V*$PRcpdOIXew{$62K;|d)PVQZyxM?W9B0wcIFEG~z9s9}GwA>jfg95(;Q_m*P$u`5+P@3DXDC}3d@stj&CN)2NZ5wx2&1wKtL'
    b'N;~q>q@2eL3`?y{uc^4-8MOwZ8=ehgZUTeqLd?3R$^l{RM0_E$lMb{3j(O~_ZtC4J%DsWO3Vei#S<(8{A*RfP6;8CHSlV$(eYeb<Q~q=_uRbN_KY-*IA>kg|'
    b'Bv%jR`2v=&*Q-Ncm%Zny$V7VKxtlIIMX~ME8vb!Np~6Ec!GC{GqSX6k(gi_$$pydSdPUYX^zn9aX}*5`O%+zpMo4KN<mELa{S&+xBmvy=?G#(E&{jOQow|<&'
    b'CvG_&?yS>cC~qBN9#s(h;BSK@?BdpwG`nL060iU61Gyb(7lw#Qvjh@CBP+@(4D+wlYL3^V(&d^q{-FKN!8#(BUVq1aexxh&tP;wvuQRx5-%hJi*gBTEeH9B?'
    b'gI(C0WECJi(^x4b;xS2}P14({aEHATJfmy!=QS3aTsm}+%BY_?dJYpB6Vy;D3EOjw66adOgnbzkvFJ9sWo9y5E2R0k&s)=$sW6$LXER4I*x8iCjNY*ZmTwI0'
    b'57=r0#i$49+sF`{v9TsFQDHY{Hp`aiy3}K3SE_Ckn{mlOONBjwJPHmx4Wng;n-hdh)*lwMJ|gMCt9LT5;I+${$%6<+ySGHH+Ok3Rc16+a<+#IXY4sxeLEhrp'
    b'AG5oRdLk*5KBV<Y&;4t1T(Q(5g<_*Mk9wI<7%p40GXIXXrat*#u;JX3%Soj9S1hWdIWh_{i~9mx((7R{lzYws;uFaxk9i#oXxh^#Mhf62j(bv7#F{_ck~M!a'
    b'%ysQ%Zph|ZGI-5dcpk<Q@d^W&%?f8|7UJ7tt<<`{hq;&+<PL-ovg%dkCeB3sNetjrM)bsYbS>$%XlEDZ4Tv{Uq)c0{u3jZjKLC{?dyz|xO7W3l8zK3VE}Cpt'
    b')Vs}dF&qQYoyuCMQe#_q){>y<XzB3aVbb{@!qmATD>NBOX6O;x-DIt%8S9iU<aY`NQnQHU6|GI~UiC>7T7ew3{3esWbmi!y-6F^M>>psoNVNH8CVUh`U8G@X'
    b'w-mb1wUeWt-F?_EE^((&UpMG?g8*_NAK3&3b#=pj{#PQH&bC#P5Rz91C$qtFbL`GqP-seLXo+869S1&C<_Mh*nsf=3Js%-Cy)Z%MchF{>7q*Z*Z~;+%*e4J!'
    b'd@)NkwA~+4=IGvTRf&>IdrvFKR~hf{4!h!iOa)!&o{eFLod?=<p$q8T{=FmtC`!~JE>aT^)do3q%KPhL>CO!TI2B*@9;wF+|4`jYYWU~;)rSG!cdf;DETJ{A'
    b'ZTe@vv;VkIA3*8_1`-f%!i~Z*B-fWitiw=N3vBbh3EAUVwBJCrIR(Qyc(_idpGV%0%m9ga_th+8hqbZ5_?Qx`_Lx#7-3(7{eKcJFv^9AsNfNsblbp@Ygdyhv'
    b'YQktQz&bnPbfi*>QujPX`=|(*U`sFLAeq)mcj-l*O}P7Bt!~T5VVz9JNffa9|3>=TyFF=;XQ<?0z70eK>|y=hph%M^W#dBeI^0pC0)S}Ay?YjWBQ+91GY=rG'
    b'oxTA?zfL(U=1%5YL8fFjzMD_)8Oa^Y(=IX?8gn7CxzD+JTRCGSg<ypHtdsc?g6acMBJgiP!g(*mMt<*CSo;WhtpB<DS$SGxfjqzfEH`lPlUw-O%sG-j9d#hr'
    b'jXdi_w(m<jgF!h3Q2T))BK#YGC?xLjiZ_K+)XTo2K}@7RQfO{Gm8?VVD<7W7fesByKkxR@hCrg!zzT!j-ZcH>cNJK=3CXWh3Eun?o$HTDDc`kpDH_Nsn|;5T'
    b'pIzlCR?n8{SoB|_$)YQx?k)CgKmoT?)9oN#X6ej#c0vGq5I67zIL@)Re>E?K^Pb<QmEs$Oh13Vs3BTM4?HVLM==@%zmA^p*N*NU7I~E7p>6$mlV_n!idMB7M'
    b';By|BC?d>$q4G$pxR-W^*2h?MM$|8dDNGe_ymHKrglc<udUbLpZ_)JGd04Ap_rmfU)?#pZ-^Ml^?6m>Tx?`fi;f@a(G&SZ0N?Z+suDuCx9wD|Vf8)?9EyU<{'
    b'tWu^#k5WiW!^2$xzf=bM1?*O*CluKQH*=y|Q;Wt!D59c3x^?Au(O5H~`Un(f$`xIK$FZ6x_l^hB^r{#5-l}9g+|IxMErQ8gqZ#>n(j}v!jQ>HBQ*5@B_e*=V'
    b'A2yZYKP8`ZU%|7v4LHZ6DU&?k#Mmk9(4-?#Z=&?5!xVEgissn^*NSfq2KYOrblfdRpk~q#Qro^r&Hfd^!@((jPD(>1h4U-9SrPqW2a~P%?(_J$+TcRiI@HZS'
    b'm5Jot*RTX(P(cHx9!2}hEXMG}f!|v+Y_9>KlK9DP%*>NdTN7FM*{T=;s#M<WZugjy^)V2vJb)7|?0HA==9AF+`AQCHf=zPy1hAkt<&`BTnPO)Vb70R}xs40v'
    b'x;Ycu6us7%CCmd|;<RAx@!;w`(YEF5QP>4{8nWb_vF*M%PAgLt+$&`sxU<GN%viKWbZ~w^WRsjg_5T3V{nJe(c{e-0<pCY?LvdkR-Z<rR?4W03fn^fn!Dm<F'
    b'qyPZ!fgVdVdpk9iiV(w;hh>wB_{1G?f`z}{-heG3t@lEAQkJoH#+Cu~WNQD?yuQ<97M;{m(r^T;rY&QNe-3XS2clP01=&GtoZw>K79P0TMjI>mz9g{q-rye7'
    b'wGhT)VQuSH8HH)GY)O0^&h=>pCRPq51M(~I8UBg<ChrBi(GF%;P5xyV#$6*d3X^d3uh{hSUa&N-7~x?VAId-#m4B5+KJEo--u%{qWWT<W=yopzqD`mEuPU#I'
    b'yLOGeYgM0DYHqF?um+*v*d*o+joZ9JuM7+*%=U@hH_h%fg!vsL4P+^4{7hZ2S=BIqhdzFXZ?+2d*tOqpO#_dQ_wlt2=H5`4)McVb>2nddkeZKSD!GRgF1?_2'
    b'oY8o?7Zt()Q%3PFSUD&^_kGk55e=-dM!YG?o@)qFxRX1yaBi^|886R^<VZL}NaxOT>=f89IAYMOlYe^zeZxKMfwfKTQyDrDPbs6XulMdF6I~brQu>0E@04zp'
    b'PjkmhUpem3;LMH@Q(#wu0Xsvb#rg%Xqt|Hoa&&G-7bk+8Y~7QBj$(=j1d2^v0Nn6BEZyZQgd@A>AHgmC%4SA_f3+qd>qdp6wa2rvP)9CWVegLrb=qnJ3{N|P'
    b'7gK~W0}(uxtf;T#-NO+sR6oB(%fco8bK579#V5>F4AyvkI$+5Bd-e->;$`(<I9Y=~Exkh%3x^YmtKRmSs|~BhUi-R=+t>Y}+O)njBuKZ-n4;@d8*;HIouufp'
    b'=oN%KZwMG4Y#JPb&?G+PtIZ1It1K=NDkerZ^~j=sYu%96@a50;{mNDX*sePQUUUdB)4ytr`hs+eLVxbNV9a_Pifkh%9(VzQ^;X#|Blv1xQjbO_o$*KB1b_j('
    b'=g!3?pdnz#ufkFT!ReL)xZu?v@gv2trw+Qmj45Yr1=elgCE=13K=?IuZKLwG1jbjvST=XsR5}Gw3JE^3n~m+u#Rp-^>kYps?8qieIjif*fD0kpK@nLU0$yQz'
    b'kPnYygSqhhVgM|hLz_vf^l!4Q+KcRDbwzAUEo-%4FE~nx3ZT9`_Jkz6;fBrq1dhx25u(XzKE0o%v%SMJ<qfv=BQ(B#`V2Ogecxe`L&ft0xjb?Mo$upqN^Vf^'
    b'y@^KPUzTeqjxPgakDfD`3Y)dA_8f$g%(*(##{9ZaR7D+z&X|TjCi$<2c${y6rBoVV9Mj7^h&*ya^8)EoRk?q^$!R}%5Nsq5BO~+O$%i69!1n6rUg!|P;>BVj'
    b'O~L`tQ`2yMdEBr@gd_5PqCHak*T)?6-u3Qw)sA8mS?YMKSZ29F<j%wVZ9+3v{#KH?F@&zz;m5sx0MMI`S=&e(Kqlz;sI+51SZ<XK{Ajw1z&ru=#Xy3_oH<OP'
    b'qnj7>x2YTuVp+}_?h2d0Z0Al`)nw#(>Qay$Nk5?nEc9o<LvPVe7fdd6@jcC{n}t{2?)w+i@`a767^TrFb0>pjpX`I~XLhoU>@5&4Gplpb(8@ST#vaiFA_M4B'
    b'mYq-tv6XLCjHSK)TFf+@+7wN}IR5dfDFxGa%D11<vg=>!2t*EA)_PkZ!yzC08{|o#sqwisk-Z*ocv^~_i33NT1UiUMR}bpv1XV4gs8&`mBWhRPMYgjauri51'
    b'i>(6fjNpXw`P1WfkIlh4ZZFQ}Et54adVxXF^&dXBxKo0|#OVi4uqQ><>v6FRA}S^P$-xbTlUo@7eMddaGZ+%ko}(kp1}WA(q7`+IjhZ3Eib4|PkAnj{)VKEc'
    b'm(KJ&M#1!X?98IzDAKkKYp%>cjsbB-eXZ^UFhd>B5|~ZtDGiiFd{(#$Tonq6b}`~Y)YoTWW99nl_i>Q}uZWIaYC_bNkCEDwh(~XVt(Ud_RR6`XRvVv5xQW?*'
    b'XF$C;3oYkn0Xl3fca$5;(8Q{h&>c(wYDl~%34Li|-jkNj+Y~fH5Dr=*T{fzKdMjQyrxp4xZPQ>FHeYDN59a3Y+8s+(lg5Lm^#0iVFy*%dAJ%S@8kfTrv-KMm'
    b'@?yeySYro7u>pKo^-)dX+hEadTVM7x&FkwY#>a5#Gu3eK$3!Mj_BeQWxl2Dv4BpKG+OP=L%AQvq0bI}6gBrXOLb0QaJRQzu>(Bg^Rr1B4siQFG$HGzP!o+Yt'
    b'q^Sil;+5M0KgP~|%&$4uFdw7KAQ$f=sk`i?ESO9n&i<iBgd0?6X|j~^`|fL7cK}Wld?a{He?a97)Pcn?!CN%n=yw{0m!6*2T}+BkXpna%%&_dP!yTDuYVo$%'
    b'JhR6Ef?`%JnY8PmsB(Vr?M+E&634o&B3N&Pq?^ZDP&PJ3)pceuUMSxcT?8PPV$3(~^LlbVIWueabx`Y4Go&6y`jFoYxG2;s6k#p*+osGzi7+)HzFWRk@XKiY'
    b'UBX8g{#P424weEF<l4qz0WXY=siZRaEXuA(gC#~Kn~JfUB&M4O->dg)Q}342Hrr0!B=0Xd*fgzS!1vkBvY0q%ejfv8fr%7p9A5l|Yr&YH!6f>&A?S4U@TPr*'
    b'N<>l(%mo_aL3=~`H}lfbtDdQtow*ZMmt~JML&gf^FjyByrfZ@UhNy&*v*+>%ET^Jgsck9#D`>5l^Wh)O)ISpMdHJU4;H(etQ7Z1K6_61-V3Qm}mjIVkeh0c8'
    b'9`&_$BIlLJJ(3(V0s5+dh5Gi4j9ku|WvaPCnI6i91L$|EqNG;<>}V~FNdm<oFc6~mqk{V1s3L|@40#3(L`-Hzc_w2S7q{G1QVQBAy?HFyl!aKgqJQB{{n8RF'
    b'sE<bj$<B07&xrm;A!moO2!w6~rG+lRjx#QBi%Qs%0AOJ-IHRCYz*aW!o#%VerPOJ2+x9wWGzePBNZI-CnLOK5`T??tNuThUz?NFZyj2+w$?}8h*7(}3x=8S{'
    b'CzseTzaVS6=oiO;%=0mGCrXq*_mnSqnycciNOer<3OSy|A}$#E=HJ4_A|L#t)S`|6E^rtHF`+eboRoH^IO=P9bnisU)8HUjNc%jqv70?oyiL9k+9z;Fmd@U)'
    b'%Pr-)9=XeDW2oK^OA&eBzP>HZK|HMjV%lj>Q<ZmfY2BM4l^OqcoK0;E;`w}+jj@3ZivwvE<O+-ny8bmdk#{!z5lmZNmG=F27NfeLV;k9i>}Eq9mx=Lzr@fZw'
    b'D#StxrB%VqW|KhhG&xB&@zBhT>LqM4^hK^RxB5d&AMG%{c{;H^E;r)grrN{wm9kkXs66eoLXJ`~Sbvc}s_F<rGveLuC((_r4<xuX?fjwmDWuE;2=Ir3cR-L!'
    b'KP;*ln<9!OdIWK?xy|H%l%D<x9k3_?=A|AKxNtpV+XEzPKtIQgdbNm?GBMU`puI^&V$xK>E*7uR7U3lpY?JbkF9N{SMwMi20espRY(`P2QYjE@S|>rsfZ+7l'
    b'N){#gs$K$51Uk#q5GrX3FW^l@`r3#n<5`UDAQ!UY?Zh$4?s2A!x0!@CcTZrOAn`x;5qM<UxHNl3PJ0z5r`lEx*9_OS+vOY^iH}rDP5<3RyC>a?2riv6%)#Y`'
    b'y|@~zY?@Jg_|>2NiJy_N8jdQf@JL4X|Lzs8!4)JI12qi(ndu(HMGm2RAwtR*8U!W&an$-eIxP%@#~^a)0*Tn0d!X2?IwOuyu~T8B5#2IS^(FN@rD~q*S{tNe'
    b'VTjOQLc`3J@^NX?gMr{~T9p-`_L>Kvxr4>^vGI<2iXD1wCG*1KU)}#CJE0MaT;AHlT#s)^(;}FDbFIZ{LTX`;3Lcq3ct#sAXLJ=vwL>WmyV&;=IRbP9Hh6_c'
    b'Ca$Oyl@j+6^T(yw;B|rS1_tyfQ>=et;X7&PYtUx#9W22*s&Do2A}98~(>^~x4u~Hmv}$-oL?tEevZ6m_piI^H${z2&_an2QBtEwvN0mAkIu0sfF$hXj*MoZB'
    b'4?t50nhf5Es$En)6m!^$k(ZS!w@DZBb%3lxX)f7RM{m^m!795{i`!*U0x9ibEjEWx<ph@P$Xe$Uz0d@fJFDByu(y+i;1^3mbISwYUWfL=9Bp_A8}c@-Ox>H5'
    b'=CL0{*W<NqYNXImcW#E3YTd-HY|&8{*%wg^wE%(-xbOY|$P%AT2{DO}BUmc-T>(mXxDB$7h_@$fZXZj>ofvTOP&0sXM@0PIyRd=YIQp929%~Q*%*s5^2_445'
    b'Uno?$5%e)8-<P@ufSW335JYibLH<=TDySNx?1`MdRs92gg%IQVYU<XNmsAZ3?0hShWY~q6{lR^JVLg|X?+2j(DkEl|i!9dIbmRD1YSL61_|Mp#5C1!04$SsR'
    b'xG$BgmmsZT6<sVc!Vpm!9KjQ*)fyZ~vWWzA@|Kikh7ri&kY+L-C17|>lXPcRia$kICU*hlcl7EC?7K(&?IWcfEoSZ(;h)!!FpDKvB9+7eO&%a4FqHpwJHxra'
    b'_OXD1EW50EDdCCcZN$2G%vx9u7|hW`LCRy=v`gjFhEIcv&^SZ!&<@2fQpm9m*2MYM!F(R~Z=}@QA=?9F%nh=aYQnckf&fu)B_+(dmC))9QJ9W*ljfK6NY?83'
    b'R66)B{_U?%recvLOd&}J>Qw1oXrQ<O3h4&|+FxWJqA+JR$MOCC6ck7xgGW@a{<YBW_Aae0=E=K>r+=^#Lj=q(&O!XxJbNBh4;qq0XHsyR?jJ*=kno5iV)H9L'
    b'_l@!<=MsX=c=0-^soXS07*|8y4{P#@1nkG`8UIM#ueEbH+y(7eXTe0_xP{b*^|XCL=nWX@VYGTd80Gl2gqb%+=9$yy^`+tqE`0<^ZF4?fq$9sP6_wWR^Z-yo'
    b'`2z!ygEO-@ihqKiB^Q#jK~T^(lt!#S3OtoR55F7oF6X3uh_GHUtHf3mBQ7y8WOjaKx6BsH1Y91sBnSN*|A6c-``noheoo=WPaOv37^H4&{H4BG<nLl<F6a2`'
    b'isujsDl^B^4IAeMOC(qVcj7-<$1<wzK;r0G4{lKdH&&u-)Y$ebAKt3=#g!R#Y2=fStv(L{gE94+e-3K=4qpP*Hab?Tmt=sg)pysB)1Qn8oLfvZ?)9?iK*_aZ'
    b'h*&0#L~^))b*rqFDMM!AR31eLYz(fcfCE>xEAw>d4_9)ZtA0=x(#pSEbHtf63qiQr3v!ZwF(wh@dxbg;!2?FH;&2bw0@atk%KP8F;Efq>eA87D4`w!mNJn@w'
    b'ghk@tV=i%1Z;?RHcTlfTTlL;+ky>W>f=6JtEBWH%y@vSsi}d|w3|=zWe@G5)dKBZW(IWK8GIi|{Twah>N}V*iHxf?shQgSXG`4kVGjM_%HE0V{=2oxnM6F#Q'
    b'cYb}<&Wl96=S_@Sp3hynNI$*F&3DI!dL9&&xpHzu%~JNM;$ez=z3+~S-%L<hc!J^2$Vs)^rYD_>hI<Y3UG9*0M`e>+%EI`h%q6Ktt$q0~q;&{&yfN=HMDZ*d'
    b'g!f{HVSqI`Xr4p(@f&@x#joE<_0@I}i3%g6?bULoXoOM$8TUGN)#rClf6u}}oXPvieO9)^q61vPQLp(Nx1_I9F^T16IuNRBvzt%PQz8;&CBo*L;X0dBrejLY'
    b'%lDG-F*N7PKe(4%BX6fRm=N8CBky?l;i-YmMu7-r$<WVJ{u1p0WpdfH9}K=?HbKV)o2#TSZ}VkO<XR{Wyy&$M#eDII3o_43bx>d>_u&;KiVon{8x~J7a?zq2'
    b'fa?53G!$D)kr2DZoF_%N+__5I(TU@brM3g0s`A42GK6rlBE_80Y`nH7YUe+48&h{~#dtmWqcz2akq2|^o@q+`eLKx5q?1K`uOQUTgPePGvC+jRUe9&+@kzRZ'
    b'X#njim+SfEB&5+D-4Ie+aDga*KAD*I8lEOQwCy*3cxD>3?ZnS40)BX{4h|67{N-&$;cmRzzyyd%LCbF;WS-39Ahj%lts`mOr%y4$*$eGO5lHdsn`hZ_xg9NR'
    b'$Btg*>=Mey(%p;_IE=U4`;A7Rsl$eZQN;`a1yHJUFnH#8OEOdh6^ReSwc!#uQ2TKrTpdH~4-k=$np<do*8_r^px<jlH+5?EEa2h6E%nhM^#ma&5d?e@mTyFZ'
    b'r+XC81z(AF0VPIamr&YqT#s^(hPC?={XS}h+)x}FgrgJ`SEdYiP$H3!q7|Rkx5gb}@cs{95G|P&!B8pS@(0J;+S5rR(Cu=782xr&3r!^pta?h$8Lg0n8(<1I'
    b'#s?s!9*$d+=FzEfkSYb>w^TPNj+Gg~fo(U9D0(e&n-}|9@p;8@RR_ov4ylX>5=-Cf=1SMRw#eWLr;#DCyrBcJ4uVYEo9yStRpv6cXB6db7hqyucq7zjT|ZN&'
    b'0Tg=O*6RaJ&5P0!<lgpyxs6!xv5wK6XXCujy#k8S>N!<5Y#`wu;sgiFxZnp#69klDk7b?N&@qrxE~u;0J%WCMx7JA}3|ow}tuq7PDduWf$)tmdio07ZK=Sa&'
    b'1g$CO+vBBxuRivUj-oia`)foDege#o6$y}(+jrFav)B~!M{@qxEqql;CrjTJPg7{z!&TMrUJ0ZF)6>NHdaGLlxNXImDMot6j6%mRGS(zHP?a2_udmhqa`vI%'
    b'`P@yQI7)bv@T%XfUDe!sbnFWs<p^7K)HWXoYWcdo+!;v@*vm#Ki{WXay_wE6X{q*n6}&XEm<8xN&fB4)ZYfkzIjWe}VARKf4je8W)5NIS4;#mD^3nzEZn^=|'
    b')0wK3;`cWsHG3pZVdP>{8Yf><8hD?KcsMo*^_2&N{|HF42*J^nrB=6}zLjBrqK@Av{$Bn0z>zn5C#-Ey-ST<=MF46aEjRq|b>!y1S2y66KHj(yKy;0%og-~k'
    b'<>pK~sewXgR0N?&qD$7mG*9yT=I671)*;dER~7%32Wx>$R6Ce_n>rNVpu>j&48EsR+gqMEgHax^7w!emq%rG$G*3eZyt>BJjTyu<M?D^}>@t1PuXtR&3%1rz'
    b'VJY;t8npV5Y`F*|Gy-)!C3H}V6@)x7Iz@%kw8G7HByR~!N+q$y2y852zM>jU`c(rU5%Ge%<CV}Lsvc>+HpzhvI`o2MT6=(z37AZ)KDFXqG$g=1iQy6y_M@lr'
    b'F>~7@QIkeo?ZS2ETm}5<KJQk!I4`^KVor?bivUrHtg4Ah;;v2?x9PK&e)2qR2Md_KEvR;(f3aCWq~a&zt0YggLjY9CRaZvYv6p{J7i#+yl6zmx4bgViE%x=W'
    b'8?0!frXGmX%+(X_S+|gr<b2)pxvRMJ6TA4H8sL;S5o9Rgj`1O~Cw>fincF%ng%_}E<AVR`<E;<Df3t?zEd8n_Fjl%KYD#>Rl_i+5eeZfN2Mco3CeQhw&De9;'
    b'wnH*Sg5)BJ)nu4BswV(#|1@j+wg$rfX@{{r?%0hOTfa820KihdUJYD)O=W6&gO5Q9(c{cCqTDaB$Ff@YOhEnodg0a;v)zUHjV02r)+&fVVcGN+zsyTVkiT!n'
    b'UVk!)WRg1h!~r$Db2@QhyiABpD8AwBDh}}D+f@0SbN3XlpTkSQov-I<gm9YN{>q`SWhaz6ZJ5wcN`xgpPi0h0{j2eU6M4MHKF4w3gw?FYd8#Ln^Bx8nYgE%~'
    b'Zsz?~B4QoTp4tR+-rb>3O9<^s_?`SMq=Jx)P&xgQKPts_fK6#=<I+$Uh0G8W=@#h7hpV4&3IZ%cTFy?v!HdSVqnS7QY;x+4^C7W}Q=weg+^!b5$IL8jSGp{f'
    b'E>A==!ODi@$B^^0)bz)}!g6oKI9EQqlKotoQ4nN=S+8mRb=b~XXe8+AgoyyZl%xwmu*!vl>ElT{g%B@?0GhC67)h*7h9UdlrH&7tG`*AD(~xqfa+ifNNJo1^'
    b'#;+pz)Y}KBimO}2WZvTt>xFQ|yjW+qL4fJZ>?mz$y>D+iF}Ffv_f3iVO-06S=@|S2`Rk1s)2f1=Ev<pa%5nlTS;C03r?Y7mNJ9y#xY+Mc-N-SfQ1C4=TD6&D'
    b'x61*xJ5(}v#TP0T@M}~1GCc_10g<}QExja9+hnS()Cc6<9)1{!#IlQbH?~o1P&B+?_&#wi6~dfyvLX%uu^l%J&vUTo$Lr@}idNvc7l>egT4?hKGnfCE?QKLq'
    b'iZc8_t)*0cfzr@B)rGYPb~++RH0gCn$2R^?@o%;QRfyl1{m9wjAd=1k)T^ze1VS1)qe%gi&bK$oH;>?KnC0q98tQYKbWce{09V6qv$%<V`rGja*kc)!0}NN6'
    b')xM-Cj+^|Q7cx4fE`#;JWPms&OWH^~0CDh<g^fm^!i;>Ff=a7qN2|`N?qmE56SKvy`|RA~j?CkP+JJdvg%s_S#&#4sg8CR5QN7m45$!Mpu5+Ls1khs^)Xx$W'
    b'mWT;h_<m~S=HU@efI1exO`C759LoiO_MUr?V@NWiZcd@)r6L6GFw)tx2ebxHQR%qnDZllLH|_X<0cdl`f-{4qvG@OQF-Z5Fj*RlrNmP<^e;s$bbvuX+;z-@t'
    b'gUGoD1&OxQIM#&k2PTQ4a8>-{-WbUA!|TAkdJ~dmnFud}->WuT>p=yZ^@pMaKE|9`1u~}P=qflS%B6?QiIYm?ZVI}x;c8W{C&YqLYkQJZt7sbq^@~LacKmpY'
    b'`@zEafC`A3eF&)HUXghoH0e&<`Gs>XQ_@?Em`tbgA;-6kZ<5Y>80e~=(G&I9cvPprMKC;$MoS_&WZPng5M!h(hl1i>T~k;lc9b(T#YUi7msuW$`Yb78JnU8`'
    b'g(-^cGd~d#d*dt;nucWofdF{QC<LF-<n)}yascmd$ozu(<HCDek4uj^L<lq=?OnizIl5k1bL!lKx*`n_7Pv;2u8#hCXJ*qGdt&7EAGEU_Mm|%$JArHGoS9Ef'
    b'Z)7bXZl!Q!JIQW`8xvHD-<PjzQeqz`8$c%0@jLKRhGZth<#nEYufUEjiroGqbh1rmg?96MMLD|E`#T=J=HhwFn7VUlM-|Exg&tVEw&}~>{QT(f26GljO#*jL'
    b'PY1p^?nSEp9Np>4>{Q~UL~|=LMj15MU8oa(?dG$1aQdqx300E&rMmiyOpQNu{-iQ&flhxs$0YcI|B5m)tNE&Z+aLtqX@E{{)zCUtb{r!N)d1?X+eeWo6cF34'
    b'MtrZtI`B`@>~>A%k7+o)U%A*?FnhpwpO^{FE^hWG8{^mxOmBlKV)3eT?Ma528Oz~B@)BhGfOEL~E}u(S_0-@<({s=Dy2!%^P`ev&S|ZK^Zd5x-wuwqddoon&'
    b'0+`D`gy*{DcOWqviyeK55;We)hYXm|3ZCk)w}I$ymy2KUT{W$|h+pB-<0zms=36YfQ|`EBxRLh!KcD8!LXn)`n#o+gC30rn{>&yUxGTMO1tms_K+N+2gp5%t'
    b'bKlZbS_Czt;Q&glrWEbHYBZ;)^!>o9n9u>UA!e+N+QpJ_GkBJVGqW|{k}X|QHr-=W@I3q@9^j&Gxg9!w0lr&VKx@5x{=9hfo^JYs1=Btq*Vr!6CN(g+Uti8Y'
    b'#Cqug+ZE|tu9%vkLNVdJ54@8JU_L8iteBV?t+bvKs0U{<tFJw^pxi(IIzDWL3uzc1ex|=N3#}|0MGo<?WSPTPZyI$bQ?+CG>p2P33=RM{Nw5^E4kJ5jydyd;'
    b'@k3m$d@rkT7uwBRGo(vLBJM9TS2`>z<=P#t&l_?^MAX}^Jt7Zo$5cO#`@R~EqZKn|2J5UcKw^^^k$qs)1a@!7(=%XdH=hAQg2Q;i^kdeRnQGsMl4W|U#WPdm'
    b'Mx-nZG?|yXjw%cpyYDLYpdd^4rhCrqF)aWC6?hb~%;GPbsVqUciBHt6yOHe?&Kznto&g76H#<R_hHFDj2h&!KZ;>hf4c_?-gO#f#<iO*Z0|`bL0nmW?8k$s1'
    b'E215#){Ygn*8$$L&ZKDA4OQESnbrsLj`+c8l>byD;{%InON>fnN{;l`@z-h~bR&(w=K}!yEFBjcgsD1OHehOZ#~G&#5&$lr576JA^);(%kn*pC`fn*Ca2Qd?'
    b'O*{U8&glE$oNUT|YqDeHYuNzoYg+dQ6LiOOEI2o}DTEh9E#sL|8RP&+)R;^d1N6rD7br9xI9JN}r@Vukk^_y5qU<NS?|=Le4+uMRT#QaryY>cLeY&}=@R63w'
    b'KFlTb;Yg#Bm%A2b&&qFO<);kf;`;#?j_lAWXipcILZK9pW+V#OF@`<ns%Y0M%w#_$hwNqS&XL~;j{()Ya?OB(3$11X@Et@lp(9wM8yKz?ZCy9Q=D{39I=)~s'
    b'g>~AF()(y@$ce60J7H>NQ=wIS1-57Iem#Jy^d;(P^2Kb2ts1TxF7X5^Mbkj&J*nxyoRcH0DG#So^4Dtr^Nl1FC3)=5tX{Y_KcgQ8pgUGaEbH{hGivK=!21)c'
    b'*!t%u&zS~6YYq6g%}XbaFMzQ<kOS8PyMM!4L+63=e~5+N`PD`bIToRaU!GR|(8I}@4>DpRFCLEvXK?R>w7flA3D$(oeE3K(%}u(;#C4jtblG=J@jy7ws(M|3'
    b'VtpU$%@?HyJUDECHOU|O?L@wyDJF#TqQC?n$Zw+ro)SaTKi6(~uAWaf2J1PBBs4&7MYth?!TS~hPSvB2iC%kYydeq?;LU_kJGvL6+%`x8UZl%E)m%V?A}I}H'
    b'd}1@#gQPWHDJ{5ThT)q@2IEaw@7Z2+=rL2B;mRQ*zx~1!Us<aD<$V^`46VRE$EiUHui2V2)o~hPeL+dBL#x`Cf2N+OGIcI>#S5=|Fa%2YFc-$sRS`O+j(wGc'
    b'&9*+)XV}|KE$$p#N+PVVH(FUxuT}k5tv1&G=3>Cn=miFuNo<!*+e`7wi$9leIJ7<EcJ63mLIJr}iqU2KJyT!#(qy_+I^&bQVR;W?xTQaGM=4JDk+vx_&u@z)'
    b'JCACDSlKO;n~nsp5lb^1(DQ0prdxd>jddqrbP<k1n{!mClTn+a1KA`#MJvvei<qD6|5|Hg91PaJi2loprMnXs?Tn=Mu2_!lO#c>hC>OPRh~J+Z_NzJ=gM0Lc'
    b'oxTFACqZ<DIz;-?vxZCeJq*8QI#~WqtN{g`Jgmr3J^VS%-SA+iuxa;huSN9QZ>JNUT1)tmXSTkQk|0p0lL^2Pf=&UC><5SGD@EqiUZwe?tdo@CzXqf0C-S~$'
    b'LjJEoUJLw-04N*|O-3c^7P<#s&wvo(b*nS8Vv*u|KNhK`E~q8$Vk$_sm(b<ZOHyt)xgKZu{C!~v5>7b5*c5SoyK9N4UuksL<qI!CNO|`$*(%>k0&j5b<mnHJ'
    b'sC*8oz?i-Xe(DyH6t0YtfH()+-L5Q#Kz0HoRrIfjOP4frMfdvO$mZISnIQ*189t$<LQL;(+G(w6Oj$zid7-TR@a2j%3jBb=_5Ihn#^F?d*?4TqIw(~oF>ATi'
    b'oR%veKfIJ;ChB@ddsGkPD`TpXh&Nvi;?Q7b<mj{a>&9iNZ=)Iv<JURbDDW4S3;a0{cR#<>H8U*Ac4~!Dqot39OssPtuwqlVTd{3-y7tDW?diq&bD<%fWKJ31'
    b'LlrpURU|k^-}~@?3hn=l=o$Phq?Qpbg3^;FQS=?r_+D&zw&?WC&Ofx4QB@mivJJ<#I{{V=gQ+Ob6BHj`DE;`!T2hvn)0u%0ms0J(Qm=v&ckpXn!rlDhCdX3C'
    b'qodLa3<+E8&Ssp?#P%i;8*AGk4%6@)vXlGN@K1AvfOep8DN%#eKDfn5mCjCCQ_($f#Fy?FOC_N#PVMkFKRmhe_PmaB`YG6JeK)<2z{ZQe%0lw6LzLBUFWm<m'
    b'%o=V@5v<^Y-zA4=8y6k_-Mk5ZXphzZ;p#89cAj>BcAg^N_&kpLJIy5DxrN+I!mT5PnDe<xb04(KPi)R>ce)3_>TT(j>eVbS`eOk@lL&gQ+|q=`v}v{bBD4Am'
    b'y}+0=t4>Ybz!B6Ll^F<`a^C{6LyJv%e{i=Ma;{QLL3_WAz<?Yr;OTsd*5%2MI%b;=t*ZZQIK`%R39o}lIf=BxPHx_J+_Kw!T;ij~&;h=~kbfR8VDHSf??LNM'
    b'0WLo90lHCx^L==9&^9p?6DUA7oDV10r?FRf3EmiY@&L(U<<3L2#2G9u!pk9J4RfYcq*x()jKl00w_nj=7dVPpUdC4^eCYx&Gl$LBk`4qeO+KL76NeMpyez0P'
    b'4$mH0?wTzUE*`TmebTqNEA@|^G*g!G9RGp$d~p9);1&h~P9wFV^q{{(?>SH~$I4p!tw7)JLb}ZV1ajNgoa?m<w>Z+YiSRT)uCOrClX$qGkaD)Id_p&B+Qz($'
    b'ZV)2&7?bzDxW`>f@^E6r)$)}Vl=g@>wlV!iiO8;Sv9GQijtF8DWji2M`>Z`qj^e8E?#YR$4teI!!s^}yt$Hq<=xJzb*y#N4CTCL)m=d1cyyj^aku8=Yl)c^#'
    b'Q@20T+F{ywI8xH?1pZsXadws@XF|)UJLbAE*!WLd+h4!{V)<cSEH)i7Bq%oVj@3|P?QFW#B)Q#2y{s=4*PCa%;)Dxw%tnk<ja@pI4Qdc$I{7{`2#<5VQ1<L%'
    b'haUAQfQ8jh;S()FMKYr95Y1jl-lf{;kf>mEA`%;cpI%wi&<fs@k%o&F4=&kFP6Z^lx0}S1>>NjNsBRAWXzb@*>_u8Y$n7f-3IU0?=E}qK&`ViXNw)u`ruvdO'
    b'sTMqhO}$QU3p$hFx2kp4i`1EYX6wK3XukuXzekF|Sn;tV+yB~dg+8+J^|_zvyg0(eaBxuJv>i=?R>4S`40`y(_jF+fc2j=Qa{@7H6>+e*k&1tbitFqJ#c|Hj'
    b'4I-uFyG$%m{LQT4pHK+#bD*;)e$$#zfkfj5LV2C&ugZ4LMjUY0LEpNT)Y|U8%t61}H}J2=)WMOqyn`ol|M(|x)@VYq=%D`V-#}9OB|_%tPWsLLHv9Ma=goD|'
    b'0UmQl#|^^y&QWL8<t5KcEi8-7=HW-?iCzl>VQmV6{5lx6Qplj=mG(*M1@QGopM&t=Q1LV1tKc8T%)Kv*8lt{~xOet4w{Db}?a!ByKn>K~-Q-n6w<_rHpICG9'
    b'P8gL={m&bZ@3X`vJJP30z1NV~6VogRRnwlnOu^&$&^pD^luG0?G)6VQx?v(bE(9sbeB`4N&}Awp{?6+L@kY1nk2}j2d`2Tm%bvl~K=DUR9k6O|y!=QoPB8wD'
    b'bV;X&-jwXY_i~h)nJX?UZ^k<}oG{3{9ju?V?64ck@Gvc@9pjQb8jx$OMoEC}@(n(_*TBM;nk?V6nq@&uW9dvQwEp@ePJV|HOJ|I>v@3a~soMHeAS_xTeFexp'
    b'AK6W?ZZMt`nO3AJ&S`pzPk&F~S~M585VU5`yzxF1l0mHtM9{UY*F#G2YxOVt>dXf~PocH<ph{7dAF=oq<NzXtTMkK)p#wqbFdQ+|lOR}7K~V0_wQ2O9P*UC('
    b'_x*7HX;k?NU4lyWxO>&5Z$Eccen{#SY?;*!@aVl8eM&!a<LFoqG0pZ5(r!_t7(|Y?Dcr^fR>F;wiJ(sEfh$2yfqcRzL-brB)4au_l3fobxcl(Oy1`x;OuHK2'
    b'PeMjd&hdk(M8j=-NvN%QfDAnsV2f7f=V9oBJu2D@C=JT(9+%8p%Td)sMnUD!N112}GDug;xD!CV4Fz5hwwLrav=%=f8ip;f8|c%SM?&Fl?Km`&M6wuR=BnmL'
    b'l01yTK^bUC@p-BXqPqm=F$)}vY05?Gy8?*}Cr|ruv1jg`R(ZoR|0A%4=rsY%rtGDWd7LBz+_cv43P{7aPt&Y&azLZe|MB|yHd!Ancf%Lotfs-n4@0G&)xr09'
    b'++%B}w~30<l#nEZQzUK{D{;=A_;j(;SdAa=`G-@(+Py*;`9&~xYB@a-I?(YY>t0PZq0)^tNDr8haOatL=KEuF$OF~#{RE6<IDCFHUGsQxm67+ptfvT!Y`tR$'
    b'MWQe}e&AyqA<FcFWc<Wf+4ZyJA&9Wq390_Pn;}UjOp&2X{E;6il#jk+h(ccJ3<ho+I*77J4TrTP<(en2huuoxia3t*$tYod+V-c{sz=}NnuqW5Tr@YDXY?4?'
    b'VFmbnk3Oll-`h&hupm^C=krnU1PZ|00z!)*el`Aa<aJrHvlhzEu|@xH=;W$TPwE5os~(mgmxqHUu-V1(eAvUr&6vLxm=JDnH?)ybg=bl7tZkP57wn{zA02b-'
    b'@5vurHML~mg=q&?;{+nflb<6+X>8jL9p0*hmA22gH|m6<Z@J@oQkwpe^x<x1(Cli6Qw*HFLlK8tul@G{n07hnCl^P;KN!#Sc)k9b0}hnB`n!;|n@8*6pWURO'
    b'(iJROzvA&eFuL`^WL+QHAgfI3<LqTczI@|78?&YjN_fA^jEtQJ_)4v@=z2aMP3GP(>pZa8oE>d{!-_W+7q}v;hNlY~(LY8bIm4193}W!NL;9CBdVYpwIxNup'
    b'6?=-}df5fYVGa;EH63~`2So7#o*90hYgtD&+26@QQ2^SCrD%As7P-mz7YwcliR3@5Hc>C1t+iCazTNr|SQ~i-z#KqunxLaaAN0_4pmi?nHcFXQA|H>*!Ax;p'
    b'u8gm_6M!&f+1t2iIDM_H@9;wAGL5&sShku_;25$7ZIjv*G7To*uKP+jFNP?+CBP}-p7jVgthsM6aBvtI_Y4t>1wHtRW2c9|hg{O>$wC&6`HDo2xPxbg=0y6_'
    b'Nd|}G12@qafbu0smoesjD0ns$jZNTuO6)#FDP|8ZC(znSJfNsdMYU;($EIhaG82w?<~GD^th{R`wL%s+=e?ObT#)VwWEdd@srLY%_Mg>K4lxoSz$2VRW385='
    b'at37}!jH2qZGmHfDAJ^|o7RjjE!K;kn40B;)Vm@qSil$Ep}I&KC%rQ>{Qns0)Z)`$)_vHeSC^Q){3$TjHU2mL-=ndZ4<{cVefH*Tl=%T{DM$rbh<Z_ff)6$8'
    b'rS`WFwZO5d)5VTwb^qa4vFeYnQtd5xBafQzELjJgd7xr9V`M7KrIArN7>@GSxCm&Mj9$0W8(>WE+ej?M?`Eowz@+5pBhm6u-H4|WyXJHFP(L<rEv$;Xv;Cd)'
    b'@hT%vgUg_z18=P5&(Pe%AQHus5Or!U{HuH_i3OPL=+X5cuDQB91SLy6;PLZYNwYQ~eqg<?wC!6+5G6<_ks>8Us^P4<SYJcG5z{E63&N;-=k*{(&njkaSfo?{'
    b'PPpr)Bl5k<qj#W3*N{Gc(ltB$#{&7DzswIuo?2+Kh)Cv$Yi<bYVP$EnGE=YzlQwal$PuNg;pY?r#Pu<)E!%GYdnZtmnAr*wJJf_$Y796Ky09CHG>`=4tEZXp'
    b'8mFY=q?(GNK?QiNZzgx{-q-Z@`cK_G^P@qNB=G?+KT_6%`@CQhWFN29xU5Hw3ql<BApBk$K;RjV3MJXCiQGe9l!UbUiCy^--lMh<zFPX1w4=?+@hWBzVO?if'
    b';;63M?N-7+u|?Ks5@N*twK<DU5&z#h8pGYfJHY@D)+^l*Ouf)NC#a7TX1Utld#0h8Sp#1^?Y(2D`xe8FR_<p2+*`$e(FS7Fnc)Lh(w{ql!T~PtXj=qoyAHy<'
    b'`3!6)PuVFJs*tVxuquQ9B<P9#x0)gDG!5X?a*0GByzJ3N>XPF56ktb^B51>gQP@Dvz^iCFp851%_$sUl%zJv7#3-D6z@w7*jWfoSQfAPV-XLzOt*Oq6^auf?'
    b'=)v?wfx?)aaZ43wZ1OGIQrtAV?OKQ>dyRzTfFrFuHk^JBl+=Q@QvEfECQWBU9kbzo_C~MfuS|RW9>@L?vxl>94S^mYKetRJhS%5a%u;S-#X;wzNXh`!v>YnU'
    b'9@$EgS^nCg@d0sN|D=VKMw8w@?z8)q^J{qg^eLOG>6eW(Qbeu5d}jZDY<3dx#G!$?8xgiIckOsE5F2z9i#ExFEu8uhf=+IzPu7sYE=_%@v{|Ise1aD;OV`Xn'
    b'yaPkZp7ed~7L9JbLF^hr2Dl{SFL<uhuoa>Bv{;e<a-P)0m9bn#Yg2FiZ}uDpsHUn?f0~*wZ%aP~SqH_0M#P`kcwz}^8fv#&EG*xDB`BY}Is-s;zw%dFNNO;X'
    b'VIPJgWnu>SlS#^Hv;HQ>E|<2%=VY0#VDgw`cp8;c$*rAf{Q3<y9vQJ-?F^1ptyQXL|5p4acna#d9y1WP<idoNO{ShE_0~be^MWd)$3&!KLr`&`-T*@TnBV4k'
    b'EdJ>NuYU$tmX;kd`sD`lKa~57*RhXgQNOf}9P0ukvz||rFibPZtkRv?0;L1+K_NQRFBg0^>nvF7hL?Oz!)ynw+mMd*4-VFgtMlP75*$+Z9aO%TR?%?k<9?dD'
    b'D4b0i^Osz?TB$E~Pt&*dz*;7ty$oS^5AsLaB`Ja#aOdx%&qp%d4){Q2iRj75zZnRJf53Ln@X=hT43nw8@}sS;WI#=mR+C<(t9naQ>fly9W#Ovg!&1|989HGM'
    b'C9!gR782C@PmqBwUDn^J@2QP3i5vZ&P%SoyU(AdSZ71{x0(Dd!x-mu)kK&m2g%L;1){HaF)zN)dMe%@X4-r%t{8p6k-I*TRN59uNGek}X2DR6F!9)%SfB+9@'
    b'F<4z<4^zsoXG`UjZ;dkUe9wk57?S2SJ~vSdC?SE_3O&;9vlJ;ihiLKJotWhyjl;_0m;8@(mRqrQkk}u<rGLHXd3w$KF&3tlP+V~T-pqm@Vb}YAgI@xkCjY?d'
    b'ehupB?VL!-=H|PHGK1UXiUdc{w<YOx_We8|WiwVei2Tt#Vu6YO$b3BdsDEFS)c@>B*rAH-!Ovq6xDd1itOk|(A0Uzy%$`QQUTtC4X$jK;2|)t~y&KmHM2-ui'
    b'b0r7NpSnd6VyG>9U*?DrlB@{{`%9V|5m!@*bDFFqT;tb5xMtLG2c7;0M?@TTnx%S_!9EHU(0&*K7#5Y~BaJTBMwk^N9x|$alHK4Ce?xUKOH!$G<D|%Vj=I|Q'
    b'89Mhp4G{fl@I;<K2)<|$)p(BMX3<LoFg);ccr9gtQ*fr*IY-cEWsFBlqasx*Y;*Ed2OPs7n_ELm-s<x;P1{j;@h8wR1Y5Ik<oje>k_SS5`UkwoQI;-O{E4r2'
    b'WDQArg}Q)@z*7m}6F;>v&&Gb}L_>DksE^E9r)jZ4omfVOfanHfLXyITrsAM2dNCpmW?M4&qVw3KbHNf3>%KHdO@wivUPs^!l*KE^?q3|To_e;)({hKT6kW3O'
    b'z{Fae`c5On1}hJen1|d%`^nIJ_J9I@WnZ&Lx%RBJJT2g0)B3uOY8{DccSYe;^DZiwC@|*%G5=C9!JPt}yAjx!+LaBi3^c62oR9*+oIWYRd-<{qocX}E_p&oe'
    b'<f~^FtM0+=V{6Jv0}bn#-wqfn9OUHmR||<E7yu*z(ULa|!T$`TI-U4TPD-IYYiLExGt#3p7{!7(Y^L!~J6mW*rj0NbzXH0hH^Q_fj9MVt^u-{PL1f7PyeWtU'
    b'nsdb*@3<1M3fx5aMQIj8)Q!98;{EO0ne&0-9oRuK4Q<?XBKIiyVhifTv5_NL$8A2hM45Bfu=}e@w|IUKn0C3Id*Pn{zdy7rl;;!b%xgWR#z4H&K*RnDbst(W'
    b'St*8iv*irE!;VlklJ%(y8sNpa!~5^^_b9nVEM*0&)VGdo!@S8dTc;f=a>-OIFiz9JXW0@iQ5^=QuR@6UtpkEwO5O^j#~%4OkJMD8eC+y_*X@e&wU8s=sQ`sO'
    b'Z7oOO{&B$5-1kt`Hb@I4E49pnXb7u#hlEN%4s&tyY^q%kA_DjL+CeqoX>kV_b?hl9m+cHqr7RAb*c?C0@udUGSrz%+nJ!y0?U{jpO;TC7q;)_yT3Q?dL9gR^'
    b'kRWXVLJH%S_jP^5Hm6v(KRqrUC@yW9F~t2vxa_yR>mZ|QB;;s`yXkORB*GQoX}FYsC&NFz)7n^Cz+{x1Yhj&8603AZ%3T<05XGssKz<qZWO2dgCV<&zFQ!}('
    b')h?{G&C2HE-NYe$mJb;y<3Upb%>n6zDt9=PGNOP9!OU3(#V>;WLphN@wmM9bT#}Ij3|tX`7f~ov+LdDAd#I7o@ef1?^7Y#fa96CeGdbk9g+O9vi^1K_%Gdbo'
    b'NuTjs1iH1tr@5knd*#MS@Bjs5Gt|h?SaalaX!lIdZ65H-gYH`68tNGb9l*3h5}X{?deeZSNRW}{A&LB(zDoa`-Ds{a0K7R0s4c?+CQb97izCrVl(v5$G(vIb'
    b'z03x?{HfsEgd=oSZ?C+H^z;AnATtpk_?+&$B&PmFcG+s&rDQ|m-I-i=&7Mg%NnFtF$soo=>Rb7o+ePm2R@rix^gNaB9ziF;Zd1@t4z_ozs&}nWpQBPgIQAbU'
    b';m{|55XShr$$PB<65AxjXM3Tnf&H2a=N8ptyE5s5NlvdMrlQ+bU(yaEkRGk&Pws%RlnQ>l-fDKeyNAX3pb&qjVIQA9Q_1j}nc=8w+uwbYTPgcS7Zf8fX#@+7'
    b'EiRjpCN9g`9H4RW9JAoH#&osG<lzdYoerLIx6IqgQ!Dv6XwkfN{dqQ#8o|FpiIXGXwI_s$>qrai5)y7bbv7siFm!pbq<F$H`p)48cq^1DvoX6@+ghI4r)OrV'
    b'oz1~$2L*%<x*83x^beb{s&`+=Dy_0xr4BJ@@sRAAU4@CB?nrNzLdQruVL3&F_M!R$NGLBNG<hBBZP`TAO`+y~ljG8QXH^q%)nr4#vB!rJ&57<G_G&5K1=jf#'
    b'SqZ)tdV}#nro<<~ZLtE2*%s45sD#6ABH4U+>1lIhDP_@|LaChY0j<75sAaTe&FOoEk32d5At)loPhAzbv~8tBIl7SKwDoSkGyG7RyB>z=yEWq5JrC5(z2Gd7'
    b'D826f#eoHb_4{RQh12l?IgCHTCakDPpbZcp7T*pYt;gK;Xo`=N{wYBRtAfmIKF@TB&BYdk6oghvCH9T2q2D|b4F_6yDbqX-$CbJ1gd_KQ0_TPpRT`MPE=IaO'
    b'Zft0CE$_GwG$Y`{v<~utO)i4bkb)4`0~Fw~=XCqaXmJ$uvF|e{42j2Fr!}<QFY}8EIFRTh^6BXYhjW5IkjMk#;NKxp(9^WtpgqK%q){u}8n3FR(5XSL@1;jS'
    b'F(oBJ!zn|C0~*Df8CXQ=<5aL9R5#y};<|f68gGta;u1qLmia{pMmT@7c75eMFe2PgkrKS4io^J%zaH6YR}7>l*Q3%DX9I`{ju6Bq#K3NFAqnLrCbCT`+{^IU'
    b'M{ml(2~zO{AM`4DIO}T@(y1NN>q^woQhgOV>c+I_L<t+O^KBN4b96yOeW>$N5C2Th==7NcmX#YrmZig-7O4((3*)8R9s$Pq!KY5GQc4nxNm(%cQwNcF%kPZO'
    b'2<p3jT3t_Vl!r75XaXBGDNW|dQN*+_nOv=nODV31Lp>@ETs%^zwITEvvP(r0lNX;j^ag5NY~PT_UI`1l=3Ytv@6Q0?`!I7FwQxyHho-dDs7|sFXB1o7gSW*f'
    b'D&JWWYt6=Gdz{`a7VuhQd?|lD2iQXUxGpqR?H;9+jJ`@>tvjM^sok3|;R#qK&+i38Req#fecb+jCrVg0$ea=DVVwBFC>@&Z#vV=#QE>4-U$V7<@{93AZi}HE'
    b'1<V?&vWY`%u=EG<*an{oMAb`{184bB?{ruu6#*V+6G%MW6?y!YNvbw;HNs@DGS_C=K2efe)zNAKP%2oP3QKQV0+QX-E-6AneALm`WIN}S7=beFvc&dKDb=jR'
    b'T7UL~BnNH0p61AIv`K&h;LZ{PJx%q~w$|-$wLa@#?HNfj!%+0P_Cv_8dP3?j+M`l;DPSpgoPq=gQo>I;q$0z$m;^uY9j(!b%&a>W2PKITP%Q(!kq`nI1r8IM'
    b'%5kK10W-xIcFQGD6Oz5vqx~KX+k(P4Tm1`BJRD>=IN-LZ|HZ<UVIx0ODFvKQ^28EQDUnj}eal+cY!==MG-OZFfuzM^0F{MiS6K<|2x?hYSB_lN*$9ETv1(X%'
    b'w}Q@08t8KY%VUK5Phvp{nyK=xyOQc%Fb~jiD<MI-OfOq)^J}<Bh*nY*cj#F!SvLvoFIor2HY(`QSyL=nTZTn_*Z=7g%)D!1<YVJAoi5}cXxY>e!o`ZYywPW@'
    b'iLIRPNO2oJKdIOqc<~I)@Pf&`l!Zj&O5VVUmwa-$x^uA5VNfHMSGKqboHp2m{n5F0dlXnn|A?kE|5=XMGpWRn1^t~sKb#Esk&3rRwXthaVEhCjG8nT*O#3sF'
    b'4I`8R$k;Vh^wtELHKCrODD@Lehp!VWZG{cPE{uI_>iwQ({z}q%b$`t8P3MOV=01WdZ0lx=&a#{hh7U~MnRG^kiHs~#MFL4&vb;talWkIm30phI;?nqgA-o4I'
    b'(OxdVNwkqa-{Lh-R(u!(>I`#OjC5w?rL&OQv?08$2K^kxH=P6i5UWD6W-NB5;C#;z4&2PzF%#XafDv`$kysoOW69(Ow4fR07eCGMmy&)-{o~4Rh?YlZF$(dJ'
    b'+SHIau;IXaW-o<u^UenGuSHhyoHnThONR)jip&ZhMEL)ZX005_$=7?pL&S;&k<rdU9@m-9mLD<9?SL~WsyJr`NJ592_W4R$NF30m&H6$y%>RzfVy}zNKViMm'
    b'xSg38L~3g05q&B9N!e(L>dyCeM04$daY)KDazsrJ{sunp7$tVOjtvU=QFUY3F6P}Dm~@<KiN@z0qkDm)(0eU3B;+!RX!A0V3py-FZQKG4yiH2i`w%59T`F3='
    b'M_-@;_hOE5#hg;5o@;_Bw(?;5Cn~#?rwWq#V5aRQ*<eyj3p9gEOt+Gz8?ScfSJX**e)N{cge9Tbuqj>24T`2{(8uL#*^K{EBS0ZZY}E4)(J9{Evdc-~#Brll'
    b'g<)vm(gZ_>dEOrEW&wdce)lLGNHknC*9GpFOL?&j#MrD3crlGu#R8xJ8DGGt5*}rAFM<E$rr|m}A&fz`7x}xrVrK+X91Y9PWSzCOxnOd=loW`;i%A)}(gajA'
    b'myO{4$ED_lXa1PXS}M_`N66l@@tqs^qu0;SQuPA)Z0A15MmpS@9lat17?pSm998in<5DW17j$&~)^tk$Rc5trGVO*5V9%*;P(-}?A_hyQAjMDXo^nvr3HK0>'
    b'3siBElw{$5iQHT~ex3{O)hDv(m2;ySN8L{Wm#0q4T#63D;0dfW6V^l8+R0X|)*lXbRVs^ZiKug+7sUTvk}daB74^RrI~)aa-gp`+8X23Gk<SVgCzWYzRdkn;'
    b'uE4=U3uF3d3EH;Xs6lnQl~IbVhT4ajQUW|FsJGD#BaNqszl)!#Q{0)bpNE#CX-C(9dlsEV!F~lAfM)S{J{sbsZ>)=|T*xP4or9qN=fTs~zwa6UC|3~MQXk6I'
    b's$*1uVj86jazg?sr$w_YUgEsF*@M=CS>Ul`3DYn*v_oX_MA;*e$;RgmKp@&F>4=_Hv0s2qy&QGOjJxZu`09$fBD`sm`P-|lbcoyo+i!LU;5X903SPgdlF`if'
    b'P<wiKI@>tT`qJ>fw?2}EmLLng)YT5jw?iJ+`QHfoF8U=K3jD+q0W8YI#A}<7>mLHLBBrs9#E?AM{^)If>M#boFcnYYJTH>Tn(OKU6Y+B8sCuKd+c4+&1wQN~'
    b'8S||S?r*R+ez3`fdvX(Yk9fL@HfblmfxF9MJIQKMW9?9Kb<x-K%>4D9x=OKZhiluG>OS+{ii$n(N6vC#wkU5(k>~?n99b6O#s4S!8O~23kY>bxk0=dR<>z9E'
    b'cpcbgDBMw+$yQH%U#6vl=6zlA11Srwno09VMmCd3$J_?0wz+{t+>x9(<za=?<mbR+JL<}gWFa!4rfvv_T%}IX_F)?NEXsYE@tab?iI0(V$LviQH!N69{Iqqc'
    b'Rze0>`jA99DJ>-_H;0KzDtcbtSeWuCA+FgwnnuS8ch>vS6E(5hQR8z1j3D@o9;pWe?Or9|yDG-a(o)lfW3JT>-I~v9n0FGc1|4d=j)3`2#rBJ^l&1M&<FQW?'
    b'duUzFGS89L#+ADy@Ny(4Hc41;mHIJIig#ZZA4@U&=ljkNTg46mP5a=Y3CrUNSTfy!;n}2z&B@ttj{YeKy?8_7MA9Z-pF3>1c$vg5@*-c+%Ug306JW(>-Zilu'
    b'Q-mMHW3#}#!}L;%%^<VYTaj_B^hercc{j11OflK@{S?+Rk1cgsrjgF<Zpss1st77}Hw_=$K1yWemq%UY{4((qoEc-Yd&6EWHY4-;Y0J$19Du;-L`ew}^9$o7'
    b't7}TMRC&_-H&=-u`pUTIx>E31yz0qKbwPcS`9-%lRNF2+dW}$aX2%OM?hsph?3t>^>a!pZdxj$dz*isaB@d^rGl0^$H^NUYDeGTz8C}~$YtuQ7L<wZtV>kx>'
    b'TI?*>kGLhb@D7w?4s5?LbCUHIsap_NC!ttVq5_Xq<rsGWfGxS;bxv%X$V<My*3H698^j02qIiW-d7o2u0|iwXFyYT(gSs|WPmnf4aMv+t_>q_T^*#zRd3yM%'
    b'<y#G((3$;rs4wuMa-Palc2eOjNhZd;jM^=nFA&lkOx!`OG@T?H`rN+Fr##4#BK)VG$4qrq^j%PYCjD?)BrKmSvV~<j86tX%;SW)|NcFuJ#XB;?9k8DjsaEdZ'
    b'{+cCytXtSqj&{@wqI`Dli5+%6A0to!z?FMx+uV!G`Ea&J5)@BGgG-<=#v$4tEAyvQX38YewX7BS>ewfiu6{nMl&>e8q(fn`s$FicdWrppiCZ7a?AIvomn#}M'
    b'Sbkc)%vfR*)vwNAWxS3h$8mM-0N;XVyg@{$<O_#CfezHLRrGw3M=fap_O%riUXvFc@nl!hOBhA`w=@pepNbupfGK(+)~g}Tdb;+@?$Z_TmvmpoQ?i&)ol1_q'
    b'I+vqB;tPQ_38}1J-Q*QtAA`?OQh3o<9Nba+g|_6#kIe~VJ*F5JX1_JdsFJzph0O|KZO=7<k!5L5giQ*cUA@bbPeZgYbgY~awJ-Iic$4ZmbN3{*Ojb&#4Y#EX'
    b'-d(0)b3c75{NEbK9{mzUp`q)+L=tH`8kxR+&j{{0e>A<Yf6}yzJy3%Ex=1rv!gNj>!Zz9xRa-EHNJ%B2*|2fT&qVY5$K$aQ97SCt`IOXgu@cukYYS}a)rth<'
    b'QQ3H)?s|RDa0?q}!>ml%HdX~G0!VoTi~M-T*xf8c&S>Pt)Ym+iWI;!=n$SJM)_x{CPdd6AaMF0ho@r%!`Y>4`HvSiZ5}zZ=DI+PO_FiVP7H?t`Y5Eb6T4oSn'
    b'A+X7rJrV;etO>U@%(*R!1ii84Q~(_TyqjZ4;6`1m;?;`Gz%941@qP4@RLV-$QZ&O;&i{zsvyeq_6_g_xP3?LGI5#QNE>_`^o0R*!JW%}Fme?A73ByZ7xw-3i'
    b'W#%mIGFcduAXec3l?(I!VyqaXa;ZFh+R0K^&=Gt1ohG=9Yd^?{V)wymo{Bvvu(I;aw{DrX&|#rtlA#}3>FbkiCt@lbj;W8t$?b-5o(7(p=;OL8u-=EcTKZ3B'
    b'XWtGzF(QGR{_?6v;z~^^i!m|P)T&P;TY~$jL1!_rA`EUi@`7Ws&^|*nW_3m=id3=4P9`GCmnyj_;R40^nm<%M03eE`@m;tRFEb2oX=mkaYnqmRwp{DBUI#S_'
    b'Q~H3mMm{1cDYDo?Wx>txTmX{m19rN(R@Z__s6`{Q=yX6xtsL0@F$_8x4v#A1ln>kycRQfcH1wi1qNf3I4}uSAi@d+$+k?JV){4Aj>&#fxvDYqY_(*OP0tp+c'
    b'=8zr}c~QBVQDag+mB~n|{U|Ig{YNu>z7c~BDbT?3Ei8TD;6#CUEK?rxPxpQ6hP@!a=4Do&j8_HGiuln5OoD$J7dHv)ux{D*^>N`r%_PSGaznsA_R7DyL{oBg'
    b'p28qTOQO?y#n({*9BI_h^kM#0CxUhvdLKyp!iHfB{B$p_98@*fLUfT|-%S`;zmF%^us<pnMpNN#hIHO3k@tyj-RS<I)w^ndiYOJSkHs;cKE6)B`YXpSVw>5|'
    b'xk{3@kQ9W9y1*T_(rLHFu!pgOP0>oYf4pK+bZC*$kw#%UL!Q39RhEHP!(VXW0|9LlUTD$+pD=Ba453e5VE8%qvAG>@p;=f<T8VQ8<1p#KEXdmoYv=ci5c6*A'
    b'?h4u9rml<V%Z_Es@5C=Ut9GO9f6G#i6n4rNZ+!-y2!JNZN7JrIgifV6D3*NC#B6gwa!vOqIckOV&<qU7o`UxxW!ytWMIdHt{`1LrZeSXw6N+?<8WtY*V+ml@'
    b'lTJT}L4r;_%f5)upBxfazrRh-W9UBR69du7{4+n~on0UNobcTTCWVZt6b%XHll=!owMXaR`h@TZITN<*Sw)Scdjz&*=oOzEr=+J*fCuaCz<G_S8@P<D6s(E2'
    b'9Yy*G^bcKf1A>h92;*&IoRPbc@`#L8ZeuH*fcDVgAw!g`@;l5O7*1!CPadL<BfiW}OgggA?0A-G?ke^UrYtD#6_Jktg^x$5t^F<#)X#!c74rMq&JYqk$`Lkp'
    b'zUvc#MuY%xDk0b8kfSZ3<!_77e%OJWlzWt8?;pL8usCFh@7?wdEKj`_0J+(-WD7A_beN}>eZOvm5nJH?pn&HSo_Sv7Tr=+vkw0OOe0cjXWN0fLDG{T)L3yge'
    b'-uex$=!e@Y)&@u!1^qAZEkMs14MOSSFAJD5KPVMqxgX#Lf?|!XiA&j744UOBlQ=V=OXR75U{<Zc8Wi1}HeT76Aw7pGHR2dcMGyR#;n+zT2#UO2djz_om>|4U'
    b'SUwXsv>dO{2LYt=s=%3ZKQNd?MK|E&RkO+f;3{J~z~Mu)n5Q5QvUEFXH>Y!F<<B#z^4ULynY%n-%gDmLO;EAW&osmJt?J!-F;(bi&3T0uA2C7Ql%4K&fUoq8'
    b'bXM;BD;MIZ7cGxTDD3V?BvkBA8B=BOMU1);yP1&7Z9@Tke{Ko`=FPzBfSm5b5Xi{n%cVHTbG?JsRyCqdh&vWLZr2C$ftN)WpB6g1C@N4ts$AN`A@093z0<Cc'
    b'36MmS22J-ePJnF4)2><oZ{rMG-H(Z*TJIEdF>&-v0SWH<zTeGfSz?Gn3EWUriD~t$<MTD&Vw%Y6ni%ek$rFHVi_J7JD|^~JrF^HRq@o`#z}HW8V)2B#q-QO&'
    b'MDfiN!O9j!en>7_EsEnT100r7vHL^U`Bun~<QN<05Y}BO@Q^8;02jjkNVdkX!NMTYf`vHOQD0^Sc)Y1x`ct<<OZT*KCay`l#CIAd26H0ST{&l<Xm33?49A=0'
    b'gtM5pD8%GorAEEMqk}R|SPQaM_&&l3t~X>cs-2uikHNWlT;eUtm+yMiH#=+~1%>M)bLotCRcLS^Ehuf^pJ0h~9AudEyvl<J(GX!_yf^>wnzPkD5avq(Ge05n'
    b'OZuL1pRrnWQ=04M`x1L%Bw&4gq&^KF=7)qMX5W+vGj0#lBGxljA-)h<#Sv(Fs<wCVew9Uu`^Hn?#`FzGM+hW`?h>%hgQ=Hk+yk+Mb4pSWC1ok=r1ZB&mA(%K'
    b'3BTCU<5yX}N62D6{J^o5M+|hpC<OnLh65C7Wn-ii3~q23P*&y@R1{;6Ygh(tI_=nDJZNfbpvGWEfllh?lIEpuJBcKqOnSq{`qVHZSv(Z(Ai{;|X5XaFsNW;F'
    b'!=D(WF7{X;&w&qx#ujVF=`2I#@XU4J&IqGlOf<9s$>Xkx%0*a8N!jneJtrti6tbEpd@T`Dj312~fB0hVSu()L3Ex+b-nVsJ+_y<3mME%*p&k0{K=24N^YKNO'
    b'mt0s-q(Dz~ASjlZ*e)3U`54Z0S@hys{u)wbSDEi7Zu*ER7VXk$A*#lhk-d0I);V66gF3#bDeQVR=)2?fba^v)aq8a@%ylD#+TOhBO4`Nk296PUHdXWgQnk2o'
    b'X-KW~ZJ!%>YL3pemfQqTK<j!BrIHTs3AZsRL5?-TGEd4*mer7-E)RoAeaz`<n&Hs}7A8WO#YZ@(2d0H}_4B%MtWv2u+J#iN5^><Xncbue&dnIfvfC(b;gM~R'
    b'w7up;&a0suy$2`{7_z1A#E)hOCJLReU@7=0FuCEkC{VeBA$J+B&|q%o-6N(*?H98|nz=Qeg}KF4|3=9}!AuyHO^kkcAv(&JK#*Q=h;KT;q_%1VFl8L8E3ddn'
    b'-KlZqMF&kLo%8bP6STqg6-(~&U(4NFos0{O>ygtaSCVR*DMBL`D=QQgA`R6(mlQ~EbAll(bbo>LLn2cmvo-%J5(%{0*NO7nlKhW^3=)s5$+(^Xfu#9*Q*oYl'
    b'gA~r~VuPv;aql><Cn2T<LAG}ZDwqzERjw4B3H65m*F)FuX<j5<Ol_hHHWI3y0;!7v1D77)stTrnaT!3HO86Udu-;W3BbhO$${!3Suu@qKzUflA(uE`JY|j`P'
    b'MU^7kYJ0(-X#Zy<a0mkV7HSv`uGq#j?&uwcK`_%7)F$6t69<&joAHPm1GvHJd1nw>$YzG31vjMx!C=3qall(@Cx5<7^{xLQzWya046MiQP9-py@0K4Y?ENJH'
    b'chn;QWK@5f5>61__+fcYof^%<#9BM^Src_+GRyt>ItV4t=4ebm3{t3#?OTXsN85NtJY5W~(ow_%D}+l`aTdf#C2o(cylV(Fr_OBP_a0EIfA|AB93q*L0uZij'
    b'Y~3$3B=K;bZEvujQbj|Oh~N0D-02EWO%-~qBwPakHCMd+X6*ZL-9*=1Pt%Tc@|Vk{q^*;7-~Q*xv>?qe_Qi~)I}tG78t}9}rMAN``AuG_{1mcq*N1Dj61la|'
    b'!}`L{ld^FCJ(dbgobJ$ysE7Q1bTC9ZN*Ih4*95VC(wUeI01ZRt6YKTT1*V7IUHO=K3yLQWhtbST2M5|Fha^k?u6Zef_4oVvDTa_wnWVMvBsQbz`j+(nb3Mf<'
    b'VCRW=LJalS18e3I4I|~j(ExV`O>nt)YHZjH(=Qfikp0}eXPm#&3p@STM0?lpClqB#$yzz4|BnUi^!hHTirJ@5cla#UhA^XPf)pyT47Rpt&yosOyjM%b4`MtJ'
    b'`vHk>xP?P3i{RKG2*0dcwRQ&9ZKlBFpAhAK=TI}rGEym8EovOdX7VQttm`pr<?sNZD0P2|P^R5?u-AlQIpbN4^R}xd4vQwg(zLz@#XRXK=?a4C!2}TeX_OSV'
    b'IoS`jf*`aT9H~kNm;`{=4I;^$)geq~%bW}g3T><AT~}^*7ojcTYd`omSm!tBS`e@a>O-#L;*QwyhJs*L@OZo}&d7D?xWnF`n5xvmM`AbdQJF__LugkEMSJ39'
    b'4p<0*<X19)JG4cX!aUXG=qD;2YFNq_0tkuE=f9OHS{w~@!U8o^X6FdO6&}OclcbcpWQku{Yue<|_loPm<*4(mJJN}7wI|rQ<iw@K$7cq$`HYI%=7W{TL)dAS'
    b'wGW{fDFP8e%NN6e%o4teR&IxS2yx?!@ZJh`d;ysGrK=q#qhMlWuZQ6*lMkH-|5(?5Z#gO-3+bBSlc)4$SkHu<rJ}a|6HscV7XJRTEa=O-jGp92J>PPpD-{2l'
    b'{$&N5^51@BNyNi_^>piKcOGnDCagjEmwPIVzmG_i9saFhiS28tBjq1Hdl7Y6tKB3LG_N&s<uBapU2Sgn`cZ-1NqST@3GwMN`Qwnc<*lB;cHCP(g$mk^`1&cT'
    b'oMvtVv&}?Op+|;xLwlpL-Ize2iThwqaz){=;XA+&Z46Nf%Oh9CG`4E3ReqeV-%~U6>k&-^rR`i}+KK6L7IlNmI2@9$36JQ`&0!s4ONPp&Jxz3M7_>-?6b5WS'
    b'bb+e@%7`wKEAs8X@@Q=*Go`?+RyavspLTKL)xb#4xzi;CCUp_(<Xp*${v%w_SnQ=FdZAC7(KqX_VCr|GKxA91CgHv1TtY{fXqeNSqo)m?N3?H+TzJehv)0}&'
    b'%R6ltjpkK$JyQ{P{>zYaO_qJJcimw$vvSqK4m4?Lj~cT|YTCUO5NK8%&?^!NA$egx!b?O`dUN)kJoBWHX>vydNC0F9y%cweMD;SJlTDTxD5Nh0r3z=8Zmw!R'
    b'GQW-bfzvg+k})s@AC2FEvpDLQ1eApxBxcnrFb1*-8eCsonL*)LQkguRMh4hZIM9r3_uS7Le$i2$iU%A7kBDe)NqG!oDoAZ`Z-k!!X>)JZ&QS2|qM+J!x?>2W'
    b';mU)M=L-}@FV#s23`}FMu7^<zb6~5fQ-92*<0r)a){^vq>%;z2>3dRjQKMo?a*?bLaw)~NZxm1$F{s`KaB)jDG*uzTIFyHdYqP4t*`OE^_4-<5A8Zj+mKN*`'
    b'sZ&6Fs|Q@pq+{=_W~h$0c*ewaGydXkviLVyl=DNTyTE8gR3v!Herkr+>FsE7E_nxm<w5jFe?=Yh>KDGyn2aTVO-@U4VJy)@^zwYhOoI)v;E+`04T3t7LcoO+'
    b'&kNtVo@wLds5|nc>rOKH6WCzy_lFvIr897$?4pihvpa-p<L8s_xaRtLKDSNHEyBn`vP<U~;?Eo$ZgaoR<yaE5BhpzC&FwipeuDCIO<9gvnT#T6*-#m~WI=(e'
    b'&|d8q1{OV2CRnJfVuQ@;$z)p_bit>@FuJwt8FUNQ9A|AV%_PBXy=_YUfAcW3_F=sAWV}5^xLf4%uA^2p`-%TkE)-b-mu>=+?{fCsRX$;9Y~!GoQWEWp5UHC&'
    b'u3sx&4`mKj<@YJADHo0`2N@G=XONz?p0@69(~M*K+P03R&d%njk7}qwmV0q%ZOm0%#5z=dP#+!4(xYNV*GKFzbNCQ8AwVUVuB7_b62%MI38Fp!;e4CUPo3_{'
    b'^&2*vQ_ISga?!wH4tp7FVT^LCL;M|<Gp`f$Igc#V&`-??hSiYflRr6W>VlmlMUem6fYY`E0N-$chiJ|$IgXN_Ir<REYb#_!kAy89VY@4-sotrkH~NUp(9=42'
    b'KYX=XLc@`uZ`0s%)o88D>J*Qd1ExjclDF!CP435_i>^Z^l;Ck_)J_l~#jIvlrqmH0Q5<+-3|*f5TnZG1gP8pkaAJz~#CNQ^jv7mf^Z)n~38dK<B+aq4Z7j8_'
    b'$tao_UWK-&D6YfKvux^_rX?ZCl>XI7W_4&1@du(TH@-pfLIIUXen>GOQGdj`a#Q-!hzm-DgxGi&1=Ej<O80eJ#8)tAH=J*SD%E_;N<@cEYc19YCRA{lX87KN'
    b'Ehl^q5csGCw?y5HlC5&q!7f6~?Y?8inRiDewV?8)TEijMelH2t4FyQiq3S9v$p}1!n3IwhaYDB%QYbotPc}_F$W?2QuCKoL4~8M=AA#aNRN{vlg#!`27K>r6'
    b'fZmq`5O=vSk}wVx#}<zJi!QV(P{@;vH@#gt<_#$VI|J!E<tFRb7_!v<Dmy>|UNF1v=XL3yJ*dst4WCZ<g~bB|2zZ7UKujI*+qJP{SmGmKC%Hffl$r1C2=4ed'
    b'cizPijgZ^8ObgWvj6~Lv2>X!syL$M9qy5JsaWR%72G=rj`%?Ps3L!ZY#9CCBKx5p>%?+AF#6p9<KP_5TZWs>Y6JfPdm9B_Y4~}LuMmi*&<Rt0yy5Hh`=b)lh'
    b'&%d;}e9y0+I-v(W;iP!+Z?p=Td@!QmFPW(tY#==9Z^a!%ZS?cyB<;8U@EQo10XL+r!;Zs~W`jYL>D>0b)DXG$5Nl$q|4?44Z<-5Wee}%|01as1*Q^NlaSc*n'
    b'gFX~gt+8xm08K@p2hZ)tekiXZtHKpJh5H`gFxE=uR82?Ba6?zWrgzQy)UJKYqRGuo7TDVu&(Y?S7iF(g+l-9IYfRNKv2kCup5)OfQ6ZmYfS^Y}7aen%BT?9Y'
    b'Cm|q20SpVZ>eKhKsPhEz&4PV9Db{^!xH0eJWxwGw1uT7FDw)#(oY^!H={7h=b5ok<pOuZBcU8U}yKeau$+fW*szOp{RKlktl__)Wf7B4maqO?J`%Rb}4noqz'
    b')A6ZwZD%IQNWo!C$pFn2R#9!uD5eOb20vD>t{Z9TLXd9&J_W|P7$yFCyP7Y=8;Akog`%SxbC|X>@Rv&wcJ~~(^h1=8o_hn~LFX$=xtkC(6Xc39rDF|Mvvv@{'
    b'4d6Oq=nm=8r1=PeR$U#Hv+`ZGXa(;4-2SA_&DjOLd8!>BE0UQg$VYjePxZK%yK$So{^k%TSn%B8*qsMHM!iRCcZO&iulr@sl-0q}w8}GlQ#U-u#P=J4srRVX'
    b'lfb5x3O|u}4RAA|ma7jmyTH^!=|@7$Ma96i&KuJ_LOntINzZ&mmj<mwwAf{3{>?Q?IGZcbXcV(nBvxxKD!Srpv?ho-1~cws<qJjv47THn`ZzszKEMwTft#Me'
    b'=m_919Ctf^o;Hzc02d7QYGA>T*zx{R)eo}gJu_pF0XNe^7u^%jaE}RwzB{oY<w<qdw9uw|Sf1dc=y<woV~sTtO(y?$jagk7DRM_R1x3Ay%HH^}2rMYN$tdix'
    b'Bi&&kd5>4)UB6XFlAjVTX0AaU4sa8<po?oCb4(o@nGb1>9`NaXI$e<Ml<X8wv72zwJ2KM&2V%-8R-V8ln5=*u#0Dss=^Gaa9vog^0usO4SLf<PX9gGy)40S^'
    b'LYp|KB?0^1)(O{+^@xSA%^M13(&>%cf7Xqrl1s0r7&N!|IerfAG3Vcm$Dii`EA=e)UNHSu;p8r*h@B62w87&{Ywpsv!fBD6#<BZclo~PxiNt|Z+h*7~W6_E`'
    b'A5>;7OET+F__{Cm!VwasZ80Zy?xpt~{$C$eC5w*~OQ-}tc$5&5EhV<hvocA|p$C3HlY`WkRJ_C@SAo9ktk*-RUx@c|MypmnW3z7ZKR*$zN5uyE$V>BzCmD$9'
    b'Mr&H4Y-Q=DyiZ^CnG}w6!B4G(p{v?SdKtO;bh}BBQYOJ$vlwj#?8!?QjKxBjGCJxw@q|!@amZYQ?MTp%3R`F3mngb6<4^g&fK~duaT9G$s#wKIu2-1sc-Spo'
    b'K)WHH404yD;A|`XgTcoY;_MMQR&>T73|ZLcx9DQK^60hub4abxNBeP(&q!$E{`5_`Ga&-bWV(TLnta<nV$d&7lT=zYH=BBIJi-lP`P7ZRS$bSY5K`iWy%udm'
    b'aYX~eSrn@e=q6Yb+-J0u$j4LHG}EPB0H7UDov9(~7HJ{EMm{9TAC`;WY8q~-aIRwVq|LRsIxc&f_Blu24XQyWr#?l;aRECH8|%4dY%267OB7FsAyF6!NvRi@'
    b'H1{ibND#|$o=z8=ykB9dIjeh4%plB@5R_=1z>IALy)CxjfegJ_D;{-tTQ?peN>>+be+5~+v0?gjEFFDx8JZai!fq)!hs{y8#zhDGAd&YcU|;fx$V%ni$;ZN>'
    b'%^@m|Zl@SQelrxD*C5rp_`a)bW+uj?C5JgrY6sDVUuHm+#ltu%W+xNaObNt2rP^4WQ|6GP1RjpcBW!M)GyKa{+;Z&wkZNYnjfwjtW1#;Eno7?(45Z+o)~y)U'
    b'^8Zd(+=}IgZ3AjMR^3GyzG}Z&3;w4N>yGrpP%-Ez97$^CKpS^5M42Vntk6R6XhOEf+uuX0gERsn{l0B8?_%*0gWZO++X=$-|Hq6-WFd`|UvooM%kqoVM1Yik'
    b'bEs`0(3MLkU#3_zS1Z5l^Ger0QjH(p#0k}{n7)>?TM(OmmWzS!eFq_(f=cS2D3WVW(Uxy+<4!+9?LQ)Lkag+%Z_o$!8>gwLXxBo<nX9JQ<UUqF37B<e6=LS~'
    b'wq52QBWqhF0W@ZMjfo_gbKiA|?#DeFnQM^JE7S`{OY<>RAAd(_l}cGqVkh;jo8pbM`6DWxB2+^EiT@%1Br?wUvfPBNhGBMVk?b#hogf!O@UrpI@BFu=w3XQo'
    b'{CE*&r!=!B>TJhz2Ej(RcW?oJD*?bznwRKd|880<EgU>p%547(8%yR#RV_N95>et23n|KZ<h_4>#Inl3$#CPC$MmWZf5hxqyLhU8T#iz8hrxB(Ig-quF-)hz'
    b'uz)^zI?$u@px;tqUf_w<9D22paof<>dJ138q{qpykBA|%__?4wr^4|s$X!#9sN$mJxyEyB(;<4PIvE}qo)l%qWZT~-4d?HS-6=ApH?DY$Z<hR43T_#PfN9gn'
    b'eF)hxZ4x<t1$p_%lla6={z<=}r;E;~4moQL{`yfFxV7^3N;paQC1`B01#rs#3Mo@XGFltIBGtEL=k_T8RXr1q2n?=|SJH=GdY%IwVD#p28<|Sz#=OB*ncpdR'
    b'PmduAL}SRsLX9bAXBEV|*OCpaWoHzC5ZC?{c&4{RHmmGH*-s>1>L=Q)k%0a3*{{WEpC3HLD_p40rM|Gk<zB4@*i{KT%TYBUo8l?2UMQ%mRIO!-L&6CBdc93T'
    b'{Aa=R^v~y!eALHm6omq!mZbxO$0>D)>iv=eq4_%9`pqW#Q3I5^mC^Yv)vWHkO*Yx}Ppn5l<@qLF38i65v?dk&2sAFJP}Pb1Zs?(25o(rb=`xk)K%3RKo^vDL'
    b'xZ>j7g_E0DZ+ddkT9T!CoDm&jyW85I4Vv&@S<+KaH;J%*#GI*I9UL;J{RsjJ{)HTaRpkgg%u9%?;N04Lfdql?g*_M7&w0h2Rv7=NK?_cBJw;S_t8R82(ROT>'
    b'SD!-=BJu*<QpGA8DPHf<Qr;Q|c-YFQfR+b{WV%e=J`QLPx5j%pt?fTr&U^lG7i_5-5&VT>nkB4-OYvjr*wni2-vYuE7dYf&66TX?XcR(`><p7;`rS50zQ~7Z'
    b'HA!%7)*s(v?;=8}<bV&BO{{=vU}RDB!!!`(9e&m{w16evC7BLep98J{^@OoOiaol@;RU3Pf7u<lzkls*LOF9qUi~PGEow71dwIHG`JAh`FKLyJ@4~o+3KO+;'
    b'3!A|$!s|){9BV4w<`olbWyKK9ozU&Ru_5vVHS8W*KtP3uffkD=45@^<l@Xb#crlUE?do$%C&QKvsVfZh{6%jSSz3)cjmW-b3;IXtVnGZt*4~B3#}H&-QFY(@'
    b'db8@_AHpvpMus{z&3%~m!pSC~a`acrlQ};RYWQ+O#R=kG!Od0n+2cJ(zC#$3XFa#WD%a(FXETCKA~%la;P|>z$V~58=$wvU9P;y2P2g&7&Jau8Kw0s<MwQlN'
    b'3uIiGhGUZ+pcw|8(^HRfoZ-8Vtc)tX^l>BOa+j#H+_KDMx`q&EBY=Aarw=_!E35tH%j^%I+84n>97=Ny(tNTttRmGHgY9lZ7z{=Ztht2bJfb9gG)6&3H-U>U'
    b'_PR4lk@qf@5yago53yQ2e*z0`l@RT&vrcp5es8Sn>0Qcb=n-JDTmof#FImVsOT7Lcck(ta3vmV^(4uO`44(c}&zCq9<fQb$S>uD2jHs+yy}FAJ!wwgWrri{9'
    b'!F#fTmS%!8^Vy3u?#}e02^Jz9cXp3;cTbLu`nnG~_3CeU{ZYh&_&icHERm~PG-85zeVGOgB)7BlXM|ELJ1yb;3Z0@=;`bGJ3DFm;ayFMRY^D3Bvi%G3ID#k<'
    b'9~=6aoW#{shfJwS?y6Z1<^}?$$|N6I7~J02>-rokL4~i_<gHd2_dFvKeM`twlfpcHE`Nmz`DLpmFRUxz5Lequ{#bHtvf~#!|HZD7Ymm=<)HrNEpLeRrH;eK}'
    b'8oSiLk0Gd+-od4(CsdlAJj1V3?N8yt{nc}0%cyFB|2=Z-FU(xtB~_S#l$OnR+6NW?3Ay$o841+x!7>C;i8XaPg%(C9qBvRYp5Teu>m{lMd*50AT@$7Nnl!qk'
    b'1rO_|6C1Y(0@?AUs{q+@bltpke}5DsyIB0Z0zNxHV^hfPV7-Z1vDzoyAw=|bSW?d)yp94mX2q+c{78^xe`IUOj#`c3bCcvF<S~4x>{j^$E0_dO>`^xIW%p9g'
    b'XaiP?SzdA7tbW3jgG9stt`uHD!0y1l2tR#t>E2gWe4zF<Sa~C?nLGK5kJemNS{+yxp&FmAFOgr@1$Fq|%(abZ77$e;ETCF^Z4*@>XQxSNXNx1G^LMW%+$Gfx'
    b'=E(hXjMr@IU*V{vl8Xps?1+R)?>j@rg|I@s;ru$W$5+%e!!;>OQT>Uvj8$FvRlN7+fl`&40B8FIz_ooT&WdWLPihKLW`e^8xwt9e;i;qUH=2L|!QE$ljjmKp'
    b'uE22mD(Xepr{GDhFS)<-xSU6~@toyYnpC<K_NrP*$#QyU@zE40FPFn(RaPoR8PxL<F=Su1#Xv@O-c;wTah=kW$seGq7V6p9(UcuUIW4nQ0}_lalS8-{(l@r('
    b'P&sd4ACxv{=L%k~?4s~#GguY&yWwK(-~PBcZ0DJk60Aj}lDm5(KVc=p^474Ehc(=z5#eLPBo`=7$V=k>XFp#n;Y#ZDSp4px0raX`u5|S~l5q#|O2NDL>v?EC'
    b'`sXb7YF?FJg+Tr_;P78b3))KUt(~^6UpuS8Y)EE~iUT9{3Dr_kF1>ZpHR^pzXVL_CX&TzE<qnvW^pc%6cmAFFA5a)nvHkP7Af%tIz=pZD-O}xmQ6|K26|+u*'
    b'7Y&Y1M6dP=e4bXMkbP5#X=ea2Du_(X<eSIgLnNLO5&?q|$BPZ7=yBsturo-j-P&oz4hBIB$7sT~GlW$u@0LgjGEh*OMzF!N1@6OHthNA2^ZWH1_hlLK_({lh'
    b'$3$fsn<%VgF@!(jh~N~ba-mh`cn-b?`T%94_5H_^`xQEqOxe`EDo77{$F=<PH?l2G!;BwZY8*fej9|jWq$NS5DMx)^n&Gwgsw`3G@Ho26W#V(SpAhMEKJgS<'
    b'{XzME-vrmh$u}tt(tULeoG-IrFEq;{D2OiG4z2g&M#ge7VozU2c!MRB99S`FFz=Y(BrP>q2mFaP;k0PbSL~3||7>C^{>B8+z*H`TfCd-Y9?+!;4fY3>(CJ4k'
    b'jY-z>35wx9^5`E!*0GeG0KJ9>0&xuZ;0TtJat9P`@e2%Ql_;IweJDy%frwxXlv2Adu;<g1*WtzK-P5dvHC5fBd1h{Dz7Y`zMC1j?Y=ENo>!T6m*X;Eh!yn`K'
    b'+1{2b0?vdyBZSE%qx2_*Y4dvLBIm6M6&7vj1s?VsOGd4rc92srog(;{^wU&DV|W6%{EHqWYXkVb!pV$z9C@KM{w>j!EfkC>Mr5G>sjRYR_;60yt4YWm($v^B'
    b'-3TV6MC8b4wwY9e3kKnk+9r;i%c|2R?Y*`RIJwP`_}M=>`zK-Tl58Kd?|IdW(D(pca<MV)q)}Cssn=J(HNCstcWH);^>HxeU?e2G=VLUvQjiznlAV=5v`=C='
    b'?a=4O@%~8G^;<*=m0sryI;*-n#jdd!zr}|zvhVT2s?@Bj8vY<h?t=u6+^)=Xhky0{sD8YzELEJU-9psVPkrm<L5mZ<mixL{Mm$Fr%c4hvaYl&X=)<d~0-c8j'
    b'QMP;Q?p^1Kx!i3{OdSilY;3d2S)8Kx9{@NOdtIAaL2@R<rY5_EuCW9@+Ab`A=Tfjy6rqhF%ECK1-5*RHt0@fco`2$}?}cgxH(@sg>8!`Pg+Dy`iLpi^9|03z'
    b'2ZX=<@p9aT!Q(wTXhe36-c%j4uW3Rwt&igND;YTx)$tER6-@u#xN*~Z@IPvy-`lZnCUZ`3mcMGV2(#>HR%7!!m!+{9E0wP^;*69O5O=})5Mm%FXyG21Fpxn|'
    b'O0`zbK$7Pi4D)xBs-_55D-lk#fq7g?b{Bh|GxEUrFP*eudr*sJD$`Zb7Bk%)|G~ISd~+{7c->XpnD%d0n=5!nH!y}Y%t1py3}a=_h?vadrk_jJ*+c;ulSS?)'
    b'qbDi-01B0u_>fqbo}0!XyzIy7;PHgp8b$=PH$D@ORGUhQIeBkPVV%g(%wzB7fRMGHydl`*iAE2cZC!ae0D$_y>numZ$uM$7BCtm6Q$4{nc$d}ABEJDY=6&}`'
    b'KAc01?dbCDR-=k1!43(xICF8o9w6!t8%{<z_;OuSW0tNcG9o3cy~s1Bo?&HaTac2m8j_jSA>WEWE>Txs0mnzdh}X~TfT^St4T0IP?|5}5007DH@!67lPX&^R'
    b'17?txgSMQKvrdFN6Cm&Wb@Nm-OT%fb+@^7k#}Ppwfxp^m8!!oSu4N|&Cr_qsF|gYfxy$NfNK8x`<vQq6_mn;GiGluH#l);|dVQZ!2S=W}`m4$3D+sXU-mA$m'
    b'dJChHp~ClsGoSNR;>QH@8LRn8e8l;mVpMm&=1o`J9t$Drpy5|n1lRguc}@^CF0vmKYTnLi%F@<Bblh8Nom~Hc7r*0;ItFFL8IjZ%+7det<PBx6+b8uzKAW%M'
    b'K>2i7kk%S#V;MU#0wMrEoZi7&^x>wifsE`;Q*qnkIyYa>@6&5dj>GVo))cmziGIu%UGqFe9Fjx7ae7^fDnB3Jq{NX8ujKdU6cSS}81P2DQ{h+^yd6c~UaVCh'
    b'A_~mMoeh*f20Ai^z?iM`H?4(n?r&2Bsbc7u4b<IpWD<<PS0Bzm*!hTw+z<E;1;>uUjjs>Co6S(_Iek<XU!ouVdQ6B;AYk+)t(tr6yP{^(Iyl|*J;pl1I%YT3'
    b'_`t4ZUC-2fEg#20Hhy9sC*}D@?!>?&WMD;o5aa=2Jn?8A#YA_Po~g`TEZdi$l0v8Fh66<8rgU7+`TH74io_`_>eD<9Hc6jW*3Nr0zUPkL$7vc0``7@swy0HK'
    b'i9ik915*)cM#XNL2LLBW;VB1mE8Sz1j-1RA)K)YuHgLIuvpCLSqANsKp|G;*l>-|-lRoZievGx&M-ez@$Ll6hLbni%!Fj`zpt}*sKga!z%CyNO4;|C%;W@~v'
    b'w|49>g<uKaa*jaMxKC-Qefe18{eKFdIM|Vgj+_ZBUl=18RvWM!b%l*HkhMv=ryyixTm+`elkF}lQ#mK(IB|HVo$x#wKIDh`uhfp$5k_B)_)xy|<q^KG{>pR`'
    b'=B%Z0RM7C0+!Ex)kIF#5uEV2Kb98I%5PR3hV6@)YM^R^?NGCyvlD`IZjhpd1z~_c~kbFZ@80)74676vXbxGD*O=Sx1?h72vl0;9{Q-sF}TRRbm66`W(rqpQv'
    b'l=jWDOdBRsdI`W<+~e5k+=6O{M5GmthNv7aPF;!033m}qOeHmc?niY^+P-?fr7u2VCTkI$UQx4mN5;k0RCdG@+tMav|8d0xUdMO{s?zP#55E!|D-~~aq)JA6'
    b'bPIZt-^_A!#Rx)E7EWx7!AJ!&R3l=xWCEd$QD+7$S$??ITNyD{fEjhx_;vZ77QXE02rZ*%9lq-?S;)8D!^wgZIhP87<*l6H?|Pe>?j0Gn^y!9l%+}N_#;4Lj'
    b'+QkL%yw`6PuOW>X7~J=2t<FPM6K~SvNfC!3kV?wF6^%+p6`zFGH+aPQttNRMA<}*>%1nfeP0h;<AfD7);?%MjGI-FQc;jX=WW@iw8yv&Gwwj_j`)fsdh#8j{'
    b'v2@T|pUky0EyK1njaLXkB_?qWo+=m6t8eW?6esgLw-5WxJ_>f0x&+jy9izNppa*@_^B()#r6gGwllN?Z|15DV3OXU<^9-|>uFqy0#>?}TI%MNr35w;H60}Jq'
    b'%pTO<t)Z5Ud|EM!Z)NP?bfLh+Q~>pomi<|*-RqWwS{vqVvcgD#h}h7~1|If4u(W|x-4n~@=MraBUOvqdce0LlKE-8k$2Kx;Ygc1{8M?&Bh(jZFNAU75@}0-l'
    b'@)Rn;n`Y$|-F4~uzHattp@2T$nU7#M!A<!aZrdq|;$9VQJJ)o4*t%Km;sP?n;kftgf>sFW6mI%dir<SZHj0C1{9|y2P3(ppYo^yl{sVU2aL5jN8(SW2Kd(Rk'
    b'XASTtRggiTG!WZs2Ft94zR5RUaDGkp>Z>SLceI|W)J&~z7(Xo0N9?%F5(r7jf-$?GB|3C9qvPxqtz>W<LNx%0loTx2nhm=_-9j755Re`=HRG1c+v&2w&HH9a'
    b'9>_0taO13M^ZHiYPwt@W>&{rP76>uz2_DYR`g1%?G@gX3RL$TyVCzZ-=1uS9nTWOI2@4zq3-UZ>d3^h$Jj<^&0LU$aql;EBAlY-1^Y}0Lo^xAUN`eDRHyH4#'
    b'i+DtCV$GD4s*9RD2kaz8wN7YQRs%ZbkQsThBq7?cT~%=EI9@5MX8epzS1$?^%4I-$Z1AklOvW#X7$m#jl-5e)XRfF0#u23(BVa6x;v4}?zwF?d@Z57mf(QDZ'
    b'6O0EwbhI?S#UCBe?c_0Ogbuh{Vpd6y&I5Nq3Ez#wvJ`{A-Ro9{%{F-w*SNIwzyM4@Lwb(pTEI`Kvu=HmfB61M(c_ei!G|>Q`Hz&ZpL{SGY_A-GhYZ{5!!gsS'
    b'Jy1(Ee(~Co0r8rlo!Y%l?uDruJ#08x#cZhxg3%`{0^G%JYm|w^3VNf=@^5=VpiCQGZgt`XVTR|iNH}<I)~6^UTg3g9(Fpr)pc2RUWr{QyP8Ldtber}zBFoG2'
    b'_Ny7gc3@SxeHGSp@3a2OH_BA`2(NO_R7=REhG4<a@)eRUltPI28XYP1@Qwfa$FsBSr1y$j&4zSj-J|H34x9o(f<|R4d`B3{UTtZ~9UuqefFosC1Pwqj=lNGr'
    b'$Z@2@wb(SC5ECm__BF4RBZ=~yS=i$8rhN@KL4LL0#Gy?9C`A>UIM2|FV%CU|shJ<uG}z0zs=-1~U&=eIo?=c6d_z~;$@T9fneMa1PJzM;E?jiKC7mnWG<fz8'
    b'#o0XP7-I%hj0xRSXO*h5^W9~_LX<^=amjGI3J&8P+QH9MH}J*FyDcwktr*UUwVfWMD$$7{k%7s_ty^nJR{S_h-RS=&geAnc5@nVF<d}xaF;wY734>$j;t15k'
    b'0Wf{Y2$y2K!Jau~)Z4i;F-L5i<?W0D7Kz4sXQ0j`*;_<MXZ(Vp1bG=AL&2Ik=SQmVJJ5fBzxj9far|{gjcMjyBF$)Sj%Dz#fV6`ce(ueTfktEcPi5U*HtrMX'
    b'>7e__D<zyecUXyCx^&;_9ShY~$kQ`7-$Ad9SKxsV=Ej0|%M3GZ?>WSfmoEDi5@Nmx5fe~8{Dhwewup1ZQ_D3cxyq*NYDY?e1*a3z`K{Ery<X{POi;n$W-giM'
    b'FSnbPV-*cLM1Ngz-)?)ym@pt%Xy%%%27>O@Kv_}<=-3kJ+oCow6FI?!VN$qfC!vxbkVSL*KO*I<)T?YU#I}6Lb%rT}Y(M_tA?C?#E*y@zR$sA5V(-A4H#=&w'
    b'L!>SQK9K}}S%fhijv2!eUbtnSJs(jC^htAIw_*yR=&r&>JC@p}k~#v(9oBYtdhQbCR{a5+I1*4_$h}Pi$Rh0H5mbIQNVx`sRK%;hm0FD84TPaKaD!cgN@I}~'
    b'3E2s9Xl4Lu36K|h6<p)cWD!K>r}Ff8HzuMqyz7pVdwLY}kanvV*z`=jyamYHMFRM)w#cSwO@aha$+z0FlcWHJZjRuIzkHU?RnBpUq1sw3doSK%X>vYvM&TyI'
    b'f~lpb4S}cTj!0!q!sfy^0P5Q}f%Kwg)u9%P&I<SD9)WJ<CD_&y;23C4r<_>7@CB%Uz%kKG7_J}x8vJFpE%XRfyGC=JxtPi=TsvQT{z|6PE^ch$m2ss&+Y(Aw'
    b'V(0;08=Ux1^Wsg*(jUC#7EX%xN{Wrzs>Tt5cHOXOS)u5Xy~i0-r_eU2%HZ*spy|=nt|Y0P0g}p<Y3Mzwof+<@F17@7h~@M>k&ISa`0=MapQg)0M{}me6=_i#'
    b'__2N}yYBq{Gy8JRsHitk*{j1dW8hvaG&S-1C;2SrqmgU3$nptWB$Zj<EhwG%h8YCO$)wmwU*6kTYQPg+zJNnFO0$_5haxB!{VBO?9`(K468Fi{<MiR$-_766'
    b'UQV<V*~e={<jy}^R6g1<f70h{>miRb8%&{UNPB9KM_YUcVd%sfYf*IuPZHiYinNKvP>Wyc+AoZ=9%K=l<Y!o3@p7~LOD_oRhRyZ%(}XUjx4&}r*ywzam|e~~'
    b'+@5QjdFW;a8+aApoMqhhs#K(klu#XDwA|B}hWe$J6`j`694KaU(EA!VI&3J5#AXRwznD@8u$~}REn&CeBo%g9Y)g%U0v5685cGJEl(p1_f^Ww@OZ17sOr%xO'
    b'G}yEVPzjuKZOchs+?Sd@f**jD%F=$2EXU}rO?cKegN|+=Zcx(Q!XCWxGqDx@-I{?a%5JvxL6sB6U08(@(AWx267=#5Pj2s@?&#a5f=kLtO7Et#`iZ`GAgDX%'
    b'cqk>FDLEd2b2Ouxrp!=+#QDcOD378%x7`q+g9G_P^9(l4cF>g~&!<GEud(-bZ)(O72Qtd>1t2H5!x3QUUtP!J@`}nzDhH10!Xoo+s__7bELf;;+js$KDt%L2'
    b'd^CnX58paoA`^HuNdRY~Z4Uy?LDDCD-;)475Yt@|+BkDKk^!&eTH24T8I!$kD!OdOel4gA6A2m}@4twrze|yBtAhh1vk0b&u5LH2Bo;<P^u9$cBq{HsQschE'
    b'{-e8C0p?Lq9t7lFy?4w0CrI9qIn$NrGGB*U2WV&gEj8lvO?R6PI%;fp>zbK~hc551fZ{iLr&A_qS$%{ue7IfKvi(9QH`}+fmR#wxx^jV!XV!lfR>AHj$`Iy?'
    b'N|+}*5xwkMOO9-?y2(TSi*|XvrMh`*vbOF(3FQb%_%Ptq+VwZT;mL9>087Sg_J=Z*L2D^9jO7StlUzb^)KcAsS-l!#w6+Tj!2L0I;|dr;R;QU3L3<EBbL>|='
    b'Q{6>q>b&Ii)>(yP9yM^V2=4F>vNut_hJxFl8>dSk#*7@+8S_u6L@CvJ_*JG)Q#I04i3jjP9>a%mgs`Qp4`j#5)bo6?K27@e+ZuQ`U#Z1E!$QI9TfpYgA}iHO'
    b'CvJEvOox>T7hrb2J^^^_n5-UX1-!_5&HqmS<AhgoT$FFs1jeS!%F%0zUtD2b-`NQ_25c7o@};CK3_w*(I723A3|zJTIf0M?A5bz&pC5|`y51^-`iKmy)aTFB'
    b'curV)w`s7b_vC9El+KeiQyh($Wt022CDMnHljr1X%;Khs6wn7A3_gQ5_ZNKKkw@hANdNDA24Rz}Qtxnk<{KwbIoR~5acl5utrl&p_zP-7F`8<$QP>kIRRc)$'
    b'h74x3Cv*R0g6U7)f@YCd2^5|bZm!s8<O3{jTH-w3r$&n;4T6RK7B8B}w$=>%;pD>?Gt&ftI&Ce;dqZXjkBq&h3BVCNg+-MMTQDz$L@xy;9y<Q!_rY^q0tE7$'
    b')A}fFvc3yq3DtN+r`_VyJs3bVM24qN>H9U@u~aa}r=Lx%$#^ncs=A28?i!e8awKsdPV1hYx5rRYq(lmj*~q<S`eSqer#d#-cPHc)Sbw3^s*D4M*4?y~R@`A|'
    b'xsc-=)&5h9tt8lr!=1y8&10c|{<E7tTZZKONB>D$Dbgf5xbU+}>()V=b3(N`V-Dc$1~l310h@1gR)Un91WEOM;<^^EDv)Ay_^~dHZ;|Jh<H#ZliKFsM=j#%Y'
    b'%ykMELH91n72x<gb)b-jWltF{FFs(1dhueL5Zt2bHwW1WUE3JgJQ2*2ZxQ|WXlBD*<->@dE<Ae_5sN=N@gd1kat(`-G7Fh5Bo99wyt_vA2wq9W$`S80J5@1A'
    b'q)C7oRQ)>xb`alS7tRrQLR-aHR|hgAO>#Nz#T!!e(ZTm)(MR1w2v-831tY*;LJN`yTlEtm)Q!M82ft&cA6@9(k%~8AOW{ECh;3t<vXO1;x9KkDI|{s6ju$y}'
    b'Zfgz$7dD>WX)o@~^_swHjB_Tm@>cGG(nsJIuiJ*A=ZK!~TbE|9?;iob?qP5G@9vqh5FBTg0uMdv1~jM#w!NSdtSeiQ55QM{4Qhg3ERe{f<BeMd!Qiro8-(10'
    b'nA|QJOH+D%+8ra8HuJ{ijB51c+u!jeGru}aYzOXNw8+QN;B&_UV?5}Ksrvo+W%b}2m^{;UR-N!%`5l&|y?a5hCKro<TfaFkIoFzjZb^vZyT0(rbLP|2w1wZ9'
    b'4BU^eVlcp5qKhH7GL&xC86;gcUJ!Mei^(lvL8zHl`OWq96S|_BiQBX#Gx@NB_HMGw<>TiN8dHN)NWz!^PKSQ%0V`Yzvq4f^_lO*XG{|>0FZeL$dlPK-tno-N'
    b'w;HGtdIh#D`T~EwZq7<ez5}AV?i0mSeStbevUnxr_7Phm)>dWx(#w_zukn=@)%6wHQt4<>8f=o)*(JZgLdUhXt5*k5V|;19J@PP!*?N2SKwr2Baon9`4t<U>'
    b'Xz9&XHQv#jY>c4#A}cHj#siucgQm+QG5}m-+-9`L{x&NbWHlr`-phIy9y?4v=@@AY0hKIKcn<aNB98VY(BWU=igaz8=8A5vNn$D?;*6h@S2;XuZxUCdD93oK'
    b'XH??=+f0-81#QRGdmx|RXIGp2(`Ed)HU|ei0s%OVt7^4pgHN*-PNcJ5*mN|Qs}b-Ws21Eqjtzg}Z{PewKq_y6{QjUg&`vmEC&P4{>I%=*n0!qK!8!ZR>t-(n'
    b'fY`s^Ob(c$pHqIoN;73oUfNpf2Rh9JZXCrwJ1GSJ*wo5p@;r}Jih-0`#G{V4>#GRX39iO%juvpWDN-4W^IjdUQ=(%}+d5XqRTa-*IVWQE?l;$JYv#s`la25*'
    b'Q!N0g!H~`@G3UER8S=CwCtq}Yc7-DwB=F_^e<9bYL0ej(L{$rhHXGeWe%rxnlpT<Tupg{s;>_0=Y$FQf&hA$ILd*O;vPX9x{xQ2co0ZYhyJG4i(Uq-p`o{<6'
    b'YPQp-P-*w}7)y36#|S{gxq@e!@5D=y?}Tq9aA!Uz$N{iYpQ@`v$*p<JVOBK*kh}AqUgLMVX76W*)&BylX%$1~XkMO}?7(k;8<21BG%#hQAIkA~C*w9lMf)2G'
    b'J?25`lv8*Gh&&A$#uznWZ0$Ol-F;701*&7rH{YWyb)9M|)LoUAR5eq31Z+`Ic9dOUx1a*up;yEu!JFBNq+eMNp+&v1xrx`)Wi1gy+MAW~bn4cMccS$Sr@e-6'
    b'$`C$<qB*@?G{1PS*;_zBII2rvFOU8!*D*?=_ThQ)UbA<-jP^rFxiIpOpj8I#eLgo<BCs~*T6M<Q6}8R@UpwZ!n$R9twh9$SEov>usR&AKm$*EQ99CMZE@!}h'
    b'b+W=ru<TJQ5lLc~kkF1-8yNquo*?gSioPO%FxaN(?QsZ)@=&oJn$L_!ls!XP3f{1iSRTq)$+Vqn^JzrA8E=7F9`blmP!%+G!MY|0ac5nZAWG2JHRzKvZMh}!'
    b'BNt|gP0I8vmIgiwK1IypDjku^<+y~b=k_M}e4GH^G%kfcv<D-GKw|~<P+G3i6H%hxsq<T?K@mjpyBswCoPCm<mrterYLBXoIG9K^PaB(Bd`}Jd@!SNln%h=@'
    b'&biFIpty0Nv2hc(**1qxi|qsLY<8)|(=<%OP(fGj8k`9@9<c)s;XiIw6&&TB<H5C>y0X#9BQUZsIHG2$w|-kl;I!AaZ2@mkry5zgVViax+7MucyNsklpm}Sh'
    b'R;L{Mcz{m?tNp2VP?Z2nc&4Rv_+rCx@8$g&UD*Fa(VeLh=#(6tt2TV|XD4?}DYIr*TMzZ?u7_2A`?7wZh?vV{_f+|;BlC+}Jk3G0#J9bK3=A%{Y9D@tJxne7'
    b'Fo&N=dCuq;6gK>CmK|Kz38f&rg>O#XL5roW2ck%Tg30w7V!o1*GsY~dk)zLMAP+@6QmF}Py38)dA#hb7$xdw|U><AAC1=n1yWAA&A0yqtHpTnE0%$D*_LeRp'
    b'MzQ7BKqm|(KUj%SnBpirg%Rkd*PJCwH6R{>C|#^EOg7B53tZP>n(T$+JfrSHjKAIn=gOh+m6fek<Z#C_Ij)Xt`t-y`qthk2Z<(1&a)Nb6n@}hI-p;XId>DEw'
    b'U4<)2YgBZqoQp>od?DU<5;Bq{jjKuMo=w58t&M_p(^9qzBC)B3CXfty^}A!f<Z^L`aDghbN*c}`O4%n`juvytp|Dk!+2rPW`GVnsD;+K-Rw;wSz~6Va<-Fqj'
    b'RrUL0%Fhse6TQ_0sW$|3*&7Di%nB`27S41*j9JvY{ihyov8yE9PhHMTmT|@cM#R<HYshZ}ogv~;H9R)=tbg3V^l2NbBg@3d71P#xtrjW_TDQNO5q`53_{Soz'
    b'vA4Ba#iuTY{&JcY5rX=vUOw=@@|aJvDFMJhsO8I~<LvvvlF+x~W)4S%*j>m9jawiirwjRB5t{Jbp__1X(Mx=EBjPg;t1)68n2uCf!<N1In01OQfc;JTL)@bJ'
    b'D%q|NAT!N^&;2Opo14Ig-3!T2nCX>@ffu3z#W?wG|D9mE9Oa#<_DIyVFH-Zsdk4!M&Jf>7&Xuc6Rr=!J8;+4?DBS37w5%q6t@^a-sC1>*4z~#ZEj0LR|Gk8s'
    b'B;g22l!^{Hp6TST=ci=mxO`|_QC1B3$|~X{rJM{8p2!$;(+8Q}=8rEr>0|};9wPwXQw1&B06S=`k6@1ckDC%KAvd8Zs4%0Y2_FAH-+e^dNb7Wn0X0n@)nmWm'
    b'O8A9~mqr;#k&NQYNZ;zT`_?3@WN22$=(k7`3BO5J%)Et!Vj)`gwLaxDJ;EzX!%~N;8%mAYgg?}95WA>vYVfA*IEylwz>6FbQ&IZJTsO)Dj2m2SpK-yxhp&@Q'
    b'SOxmB6j2l0=Ihp21Mm60A<<dZ9DSZo`q#an>@{V5DHBD@`lKpmcza+qjHidY3b~Fn9nSC#)>!8p)gzDf34zn{BIjWU1^3BWF%uNs>0NR8BNxMBm*jWdTC7Ca'
    b'WXlml3iTQYcqio#yu(m5yL_HP4)iN@Q|D!YTG|NwJ-9YCDF&ti!bY(>ao-8M4?-;Wv{r2y@86yd18<}IpaDyqizsC`RX}iwbSfQ~W6>L|gki+~Sty_~F8yY)'
    b'zoPx~*C2^7LvP+6VU_c&PPv@NYexU7HHe8DHl>mFpt!`INp}?aFXDOdp5O^LRJRv52{*Bb7$jv!L_a#dzzl@8QvJe8jz~ctDwJJ}SbVK?!Ph7SC@s5_vx4qL'
    b'V<b#TL3LfPS3`a#FZO`}!7C9z#1YH-5XqFwvMU}`^496VG=N3eK^VQ2Xt(jmH@m5L1+{l*=wiIOQy~@*4c@o-T<Ws#`nO<B7OZc8e7hk*2=6P);jb?fW+A90'
    b'TkC9m!oLF%SbBH%pb&inH;b4zx4bi6BX|VEi_S!ZR-Mcpdc90P=u;Z4_o{6K6J8;Mi#HSAVeDu11d)W?T<c82ry&`<`hjCEzVTNBpc)B8YyDzE9w*{Ug+HDk'
    b'2gL!p$%Gwc4*b%f2pf0u3be?zS1h!)QgsZjKY?cTIvxYrXu`)XbI2I^3C$1^US&>76A(>UhnbIO+~=le>jJJqvbYrf6H{fPublHRhC<MwR4q#s{Ak=LNuMlE'
    b'R+sb3a(YboB$i%OQG^8C!AyNL!iGO3udsqRLh5e(it{hmpa3KYoBqJbDD}s7O>=jB@<n$uGd@|2DM+Und{k&Az_nYWa^3ZN*4kUW=w(Ll&YO(#-&;GH%CgR{'
    b'DGfY7`cD=y=Xi#7KPvVhiAUy`z@e9B9C!c-zBrUsroE5Z8=JxB%5dPJvp!c-HVR6upC{!L4q+dvQ$P?m6>9qD7360=qz*Evp**D8c-)Uw9?alr$0}J?ElXW$'
    b'b9n8uWZ@#*qF~WXkSu(QbV!`>>oW(P$YO~(FqnqzWkpluK4{=vqP}qHXhN$?)h0i85P_wk@p92_D)eha?yC301s?cUt58}RcP#(NbRb3S@d#wE7RcB2g_Iu3'
    b'kv?w;bu^w)$LdPQ_{;=uFP6N*b5T3P{WLQfM2a3;6A+_Y-<cQsd5m6g(CArSx;2}#Ar=*!y7-q(0jSa~%PBNjz&i);FoyokK^*zt5lEyH)a_MO7dYg=f2D9G'
    b'soX|A99jkZEdG`m^zq}1W%6oFXEO^t-!n0GE#4)8&;4w?KUiXu14=2r;VTVu2`Ec-ZiD&2>Ufw1xc{DiO8nzO$fI!ENvov(t&i!zD-T7e4vAl@c54Y@Du{23'
    b'c>TmH%RQ^upzoU0DgL>(#|-&^zNWW?_=hsl<PblB5je4Tkt+*>MEMi(sj$Q-5_uMnNiW&b@kq}=+JJuX?IQnujUxkV0yig!`M5%h-<z5T+&4D-l|T9KxOq+S'
    b'boe8o>Zk-9J;5feOe_M~h9h!cIN^%;P^TfSNuFFsF4;|AtO>_K`N}noW*KCzH__v(tD(ulrt&L;js`A(sjk1r)!(l-TCZi{w7O{IB1G;#JLg9!b{MP&w@^g@'
    b'Sh=_%U*J-<>Nw3R;+Vcv$Rv`gg5??|92chu*)U_bj?{%wibBzOLcLfFQy`Wtg((c(T=|O5$JF?NQ68mGT8v09sL=tc3;LDz>Aw*mm@-9(B36qwI+vGNA~yYF'
    b'9z-YyhpZ3tCR=UbmLXtzHbX+sm<V{tM+;}3^UXp&6Iepyt~yO)5R!l0g2NgGBKbz~2J>;ep#UrvkVbG<gLeDaeCK~b)9Byjft;+W&`u(`5f938Yc!>Utk7R1'
    b'1p*O*kf<*udd1S8FheUC=6IMnY9L>Anx%F*>TfRK`&d-iu)U_xSV{K~Lwle%26{hx*2oeMKFKw4=f+Or%`yEMWEWkJ$6k#(Py2WUDE6?ZOJ>wv(+EPp)DqzS'
    b'0-D?a+pXBB%Tw0KGARDz*|chqw+NsO)K@Kb=~bL|*6vgjm$4diH^EOWSDyc8=y6un-M|uUzB(zcl^7VSka$#fZDw%jj3vmd?Paaptqyai{5sfVJ%6s=1dI}j'
    b'a7}8|UlI|UaRkB(<{wOOLA5X@FXk%3Tubsmab{8KKb+Z2g0`igAq;?*Z%N3aH?#|4)!`4F83BMgn1sJW1>{RU`4F{%f@M`+4tKl6<A$&dM*d)BVf!g%0`x<~'
    b'f&?}x*8D&)=?a31SnS}omfj2fDm5gdvYvh1@W1XH7y6QIO%MaMZg~!}ah4vZo$mPU<f`JiCvLzz$p=qH-9Wi9U5JE^D;o{qCUyY_C%z_{A+1WI9;`8Sj&+>F'
    b'fhT}qQvQy+<OTrjfq?M0r$Y!_1)^@K8HBem+4|@mgFa2Z$V2`g{%bJbz$(zl$}DV?=+XYgyNbEYlvAF&8Q<(lZhhS(I3H=xs6)4nW6P`yzK?0-+#J_S)qB;Y'
    b'ul7MlY<J({QGi%hh;fRi$cWtrmpMKKrpx5({nilP%C~$Qo%zapPm(Q4{b5#ZZ(%Zq!p#^#v1s%;Nh(%9Wr(1uaqpu`>~w@o{FB=*y24Uu_-wK^FxNH*x_g3;'
    b';;Y|k2Lg>MDG#0>5@^hi*43B)DLLlonEPHM;psUAQa%+yyORk7!z;*m3pSrWaKGA7^b(kGOn5f!BKei8=+l0h`sl&=0Bd{8)f57esAITcn@M{Msiw@(4%gc`'
    b'QSH;@na)c!c6p@c9JG{+Jh+W96h*3rsPBu?>z0dF0%kLT)ymAK5ijyI46$31qtN_%pj>)hJ()NoH9DpB-F8GKwNW+sWB*aM6!@`0!I*ha$&3BT3WC>}vRMSZ'
    b'{$+^U85WyS)5g7^K1wCo1w-^hp9b`}dc;c#Ik5jyy_*Em>PIC=x)LJtWJEVnC078ktlLxr#{!7W`V_W(q>(_ZG%cWl|4$6S^n*!*#5}uuqtIF+Q{3&vnLJgB'
    b'&fm-6%A(jJ9PeqA%!*{e5$LV@pH^`;4RAb2%((<sZjm0lxT_5TR$P(A)~8Ib5$`?rutjndq~XJs>9o9MQ}Um!AW4Jx+s-FoMa>6RVj3jC7spFzCCwRcj9UHI'
    b't7>BCe|3W22ndWin7tjP^he0e&r@`@JE_R&Q3KWGH^8AXfs7ixgXR+;%nvC>3fn~tlz#QvxsI(!W0)CnuJ|5{lgE5f|7lDs?o&{}RJt~){4>#LVU}5Spx~24'
    b'0?IsbU%xfoos*4VqylK&O)gInM5W`xIDSPDQc^h{Y8bsSo2hk<Q1(X9c%EDeV(m6FR5#B@$ecu$$#|hHq}+2M<5-n39gUeJ>Y?)mO4?sVw3O}u9m+|-m?5tF'
    b'$>_JZ^c2W4eD`H&lDYG}sF)tRz92?=;2I=jBY`57+1%~+jfOv=sEmF+ehnFSh$?HND%)eN(>!j2bp$#UTco+WJzJLPqA7!#G1NkpD98}ms-^<L6Syxj6<DS5'
    b'2zpufSxUL(B{a0L5cuwLAvy;rj851eZxE*ON#$HvRI0GBs3b?HO?$*<!<ucbtVSKBtA<5R(vKJw9Wn)arm+L7pUOfM@IG@JBDrN)L)?{i<SjMa=)<z-r4CqG'
    b'FrN$AaX%`v61E!UWI(=_CQwb7zN%q3GN@n0R<6#<Da2R>O&DuBJiNOut^dL*RO!z~39a`3i}*gN2^k~_^wb{gG;zU|xJunY<G69uwXZn9RMP&X&dQO-GXZI&'
    b'+Y%hnX4iZ&Hq+3?w|)#8B3%1!Sfx{;&Gx2AkpT4n+Wv1*Yc(~|UAmGPP0b-E9coHn=c{B34=&0VFNiPeL?)QxS#!->K;+8z{zD6rbybClWw@HIJZ9^<U#gu5'
    b'^n~h*YYs_YWqyDW!`RW8k@+uvk;SL+a$D;eJ1uDHddx-yAI_p=+T#nh!1`e@w~s0aG9%skEI_xtHs?<5$T%`$x+RnqFnEcw4{@lw!`^6Yb?pL=$JD+c_RTXA'
    b'T5K}1<u!t?qCf!tqu(Cm0p|B{Ezy|XnKe$TMS4D><&-Hf(Uf<TSoi%sfNH5L7e!;r_i9xJ&dZdctjjFu<5Im#0eB6}3)#5j|KauOb^Y|;P7aP8{1#b9hQ-&T'
    b'M2-;e`1nRo43#7v1)6oL$it!G70|^|;WHvhU5qwB;;~(NC7tT?r}X+)AWx^T?mzwB3YYMLk~6GUeHONx`%xYk@L?9FH#PY5AkFS|*UOS%a&m5TZy|!=H)I>n'
    b'rqDJfsWU%TB~%eFgtytGG>61{PcIBQR%&X%Doi~eIqn$@+Z*2jPaW`egx`GP`TXI{2;MOtJ1%{B*3<FVL|(^Rv4I<(IOnAogtJnscFF7TQ{@eJ?QHWAC31JO'
    b'YY0{*vT%X)1MsRx`BM)ji1Sla52@!){934N8z>YqdBeYE1u0>U^S8oAcvi@k^cI*MV48ok@#h}JO@$z0y^s5@%UA*J0l2e>S-o~ycAs3f-!*Vf>-GnD3o2eS'
    b'Qxql@LRq!uqJ9{hnI|tr$7%FWR+OH;*QkH03Fe%^Mk?pP-$<JRZL8S1>eo}Mt19rYZ8u=0dHOD3v|<7$;npuEvY)S_Cghh54Ol9(5<9$Q*C|8R#R1MBsgfB-'
    b';P*$K+NqTMtPvj^wWB-4eD{ivn+_v!Sli0~NU^ygK4QIOJ+PC8U-g!hrp2_78Nb#<7sYM7ATd1*>#nj+pmXi+hs%KC9lVV~B2GG5*m-!tddIk4QY`AS!=l4K'
    b'GU;6S`yqeeRc&6Wq%V{#E3VP!?Ym!<i<v4g4<bZy__sSW11Nh^&yJ$IDB&Tsi4|(POYz#;)<kdS*6xnfovPg=$PyZo_h^k=pry86-*7m7K{Q@=Qp8g>Z(-3M'
    b'&ao!cRS@^jQ^+0Qx0I#l<MeP&l6H0~3Q;NFY9mjy7sT{AMa<cq1H>}xi5`Z6>Yjj|`UXfJhu$zP+|Y_Kn?>e5+ChOj40B85R{WH?{&AHx!g+N4t8-zdqrd*D'
    b'e8)1A!uA7RPbtl@dc)sF)(I&MsC37Et97W&mL4jb(DJdPiA|w~)As8r(a2cPlgB^pC|-*hj3CtM-25|}Z%Et~S(AW`I^O<upoU2HG<=Z#84Mns%QWUFLrw3A'
    b'#_rz_N{6&rJ@7qP2CN~aPIwa8^sIJvq>|Xi2jzRC=4L7gpKl2;0id1R&3Fi2NK6|{*?RSTfh7y(;?FVmo_laQQpKVg!v1lj*jtb~^WS~qfgUB%(X#dM<nl`N'
    b'tEf1uva+6}VIlvI?4(}?GuMjI|30_aOsiOWn~)3dEP2Su6B_hN{Bi;#xlNKN?Bw961LN8xGFCd$BTusFgQO-x{%9A=k32TNM<#1Gvyu~}I)Ivv-z4@KbP^IV'
    b'@b(0~6BGWieJ)T7H&%gsn=j?NhG&?yew`Jp>7YLKXHm+Xn{kl%H|(+r9V3KiNfv_ihZ5F9F_ca&Me4!=GuShJ6kGg~nC#IJB4upV;f2VS7V7AI?T(TZbCRFu'
    b'FVa0`DfErKm)o$3>c=S2%$Qg%y%5=K+vW&o*e#roFYA*_wPd;d(V^oFbT&Fg(2}EJS2a5UcI{sd<-AbRG2MMji^me^8?l1l7`x`5#^!lZ7CLfu`&T%zYeZX{'
    b'wtOtQgc<;3SK<tPq~-8bY{mFaHlYoIXdn)#REEFtAmpbNS7uR<9U`5(X-jDZkcotSvkvW^*+zk}s*8jP4aH&`{Ntz-T<DR2DG(tn|2rZ=^)NA?3UZr7c`@2A'
    b';)vVsls&<2{hw`Q@zz2$lC6RX-0^e+IUUnvl`e46>#>aBS3Yw2NV}U-u_s^H4c<kI8MjuP*@+d8IEIzIQ|1uTp{`VrS&SW+W%dyI5x`Y~Mr~Sg;&4K%m;@6q'
    b'co(q#|Kkj{78%-1JVq;IiA}iU3+e`(7W-tp9$Objh@&4uU#Etc;fh)@%FGC|fW%LHyhR%k_5=HTbyP6&ZsL>+jD}`XkvF<TTA~s1*$!5?>D}@)AoccRP2TIN'
    b'$P$qTcxy&T0zG(szJ@Iyyj@0*@O7~@KqOw!V-0~cUsUQa{GC4&gF-UGV#`2;qZab{SDT>q<1@Fb@k+Pk4*%$N0HA7dsP+vd{E%?{QZIi+p1@&ri!hgElH{Yv'
    b's`L1*TwyI6DPS)$SE+867g#>5XxZ-^Eav3OqEsJr3}1dYFrCjm3z_!e>vb(b_x<&y2i{QQ$<z=<2y_v1H|<dR*IP7b1w_MVJ*(&*Y*uFs1tnt1NMv86S)eqY'
    b'169S?=6{tmYf3jGFet<t3Z)>;6|6zfv!lXEZ@+$f#<g@XC`kEHv?=4B!9>r5#Qm9*q4A7tQN<Zfb&SzE{}#y7nL6=2*nUP%>a?sN%s;wQfn4Vk>sa9Dy0Ya|'
    b'yv_~qcgnyJCCik?%*q-0z=7TRN$)wWsFelk?pu22zZ(VaJw$Kil`-l>3XCKqI&6da0lTs~W4C0~13cAt2gv9hJwH7cB^lbUW<k-2>WP3|>(HsCu@1e-TM7x5'
    b'71z3cT8rm|=dfnKEhs<mk!UA#6u$NlQ^JIDOA3e`jC`Tre}CJAndTkEz|&vi_n->a(wvgUn^UEIZkFD!jnf!~`<&7~S2wOY>07WD1hbj&OS7w{0hj|wd|`>S'
    b'ADrU#ewb^mGYbVwrd)W~tp%blVco-N+I?<wrW2IFD`R93wBthuwasKq-4uN&o3_756>7k3vUX?ag2d%h_#;6l@wO@1M%y;GcEU&NqFwl^z+j|mGY<FzSkg^d'
    b'EL#&)5<b(hz9ay@EBgcv_Y_UG-~H!^@L7*|$(p3A%zL5GXVv-)yuobm)<u{`>X#3G|K!b41Ye6h3%Y@;h?)Of?8KW#Wx_EG>7sx-n=$eogJt63Ma$}3QmJM6'
    b'Gd}*&DWlfV+vUn!$&KVL&*}&V7P{}zrT+_2iD0q8OUlFZ&acc~bKMu2ipg^5o!n`q{bAnuoD`S~bS2ysdQAw~!CoCCaulLXJ3YvtpoXC445VI}CC;R(&q&-5'
    b'T(p4pEx_J8ubRvdJx<BwW@^1aPsb8>$TgdIq}S~Vy^`vBRbrvW11#{|7u}3!R9KBMkLHa;XblM)Kx7@1&1Bf>Qyq(K)1}IH?J;IpHJ@Bw;T`yp;HHBD376^&'
    b'cP=HtUX8WqqtU9KSo~A79LE+i_Hdx_VS^KVmMJT@(d6%%XI6p3`myw~m^&eJYQJhvedO}FcJZxAQw;1U1Jo##Y%m=yZXG>7qHA7$6EKFNinW_0JGwzps;Ggq'
    b'>ti5o@xngKUq|E4oy&3d^seP*`tw<2H81R>%iHV7{3{Cf26C4*ILn`|m8Y6g(RZ<e5m1%1T$x&InGPshTHSdZn1=it3&X4K32((l#EuI)+F$40f*-{)WUuca'
    b'YGGL~=htHT1%1*4MVn`URMry)L4UDRdZTAal_N{J24bZ1Y7ffA5c9j%lXEb-#T&pv%sVo`3g!RX64R?|Y0I7P55OEqqNxjncWz$|dp=Y?o_ui24kR__Wh)u0'
    b'<XdebqsJ_o?Fdn*mg$0Py74=N`2YU>C2V;y`qX+6Q-_yoy~r7#v-2;;7|jZKOt?(bWQM!7{#DQteuj}k|9<gL-<JWS0Z_k?Z4(Y@wd@p%+3@l8_(-RmKTvvg'
    b'{BU#{)vUAPJkQP;$p#gBst3heOy?IykvvpZT<H6PsRCHb4a7j~DSk(B0Y?F_Fu1m(-WIvWIcPb`$FMJEwdutFc;dqGMw1Zu%f)Cx+IVlC6t$)QXrcrga08|`'
    b'4E-IVHyV!xEdS*N3H!@X|65G(z*5(`5K*@&Wu76&lelq?$-=vo-eJRCjMBEF#1C|~h@_)(?&wr2mxT?IeKnyZ0d^3qcPMazv~Ema+g%-@595Kl75OVeFD2#S'
    b'rCvZ#>CPcb5RlFtpSuJ9jypd~3?k9LKdlTIuA&&m4r&FUv^lbDhhOhf5)fVTsCGwq*6=kT^(R&E+$eU)9Kfkpi7HJ4K%a{W4$HP_z?lKY+wX^RYSD&EY2Si7'
    b'*gj}z$Tel7pOp+gz&zT3ePwYc?NgXngs%2y0|o7$PftWM>KV7h)m5rS2fb`uem9KT=Eim_ni=%kz0wQGj+9l7j2xy&kqUAPZEKDa0SxV)+J|uJI+sCGz+XBK'
    b'#9=BwV<wuoT5D)ebzD*t@vC^$d66=0-8)#I|If7D*sb3H&aC`W0_fLS0da=sws7@Gg$Zs<sg&s%?YC&iv!Yh^rMZN!X_fRgUf~)sQF*1XNnQ21hlF$&3u|Ls'
    b'0)MM%W4FFeRd%z8olvA<@<rzyK%a)R|M6TDEH1jUM3L!8Z*@m*zWF>*pMEYx#mnQKQnj_=Zk(nHWZHO~>V#yHsI!MJYgy>i9H8bzNP65N@UciEiLNp#%VGaH'
    b'!R%yPT3qIY@C9uBSqP~ke$_U7SZc{Rs{EGF)Jp8U_vzRpoHj%JqJpwsdNr10)g$jjm5zHLJxT=KpL6$?T4zS(n{2UcWsV(b-#)ibJ<hwS;-@4IT`%zT;4-V`'
    b'G2;5@M*reC@>-cbF*QsE%~MXq*!EPwKaTi)^uC5VhvLVM>!T30@qZ^kps|mhe6p;E(7$%n*y9+@WFVC5vCW!aT<fRulg!C@x@~t@&2TssFQgp_4TlI$?1q=n'
    b'EISmOtlTTS#%?Q~ZTuDcdnm;p!`BQrNTu`>YNsuNP3Mxx2Xz>J7_P{VLCp6NRyBOTwwZol9poMD2@p6$jRj@ya_hAK&_eDglHPzWZw+9e%y>sMGIU<Hiz<mx'
    b'h;o5F37xPPy#5oUB2M3MLkL#MD?Tx_PPWeHOoURN#v1z&Q`ol~Nv3l5EIK7UW=8ZJN&@1h5Nl2%mDSA^NsJkBBz!{eOSgaAQgG8owQ#OMZZffxYwnKT31pMD'
    b'nFmNZ<fOW@@xj%>Wm9+NF3=kP1cdy7h~kxiH(z{K5^y&=#R#_Au;uHE;wzKlOU^|&oW;R2aL-u<%aYw4`ao@ZvAN)>&jZ%UGHW0pYwB^*B(Fk4HH+7v#fpH('
    b'`q%y%Rf3E)3MuXCm3udU{0(1{ScwK6loDFAVS^2;QIe9rCd0?k9<wk~>Mc%PFvgHX?gPqbF_C!YapEr@<+^w&3Zc^+YVP5qZ}ovR_tApPuKkxI2MMcL#me+('
    b'8`}O~4uA~$trjmp%aB3kxmkjy*lK#A#mSS~Kc5Dh$GTL9$gHC@)+OUisfd{d-^KG`hj3|iY8$sIP_ocB5hKhyoeH5&3wd1W9krbWs&l502o+a-r{$&=l3(ni'
    b'FOnj=Wy%6cA%Rp1HakF?F^;~|)T+fq(=xSHC*Dm6jk<a2=~WFKD+n@~tPofbf3^HE2UU|lzf{`zX<=&_#%bPV5D$BvzA}=LRamI`^Nxuyv*NfJN1D+oWN5L`'
    b'658!pR_o`{Z14iM)WZVX<>SYp{Gvj5Gk}-$)?B_Q&Kq&=6vIhwVq7ZzFu%XEC@-d)SGin<chn!)wwhN~zC#KrHh=ptD9BYo5+&)FlMR`V6gpeu9MTGJ>GphN'
    b'TeUi&yjm!Cz7V&pxmr@g^NDRwv-bwk&4WpH8iNOKBg8j{RaD^S6h;Db2F{6!#gW9Aby9T<tXNFjlKcbf%ZMIDf)>Ca&&Y@bRNE8)2p=ljmMd#%R<W#y&9)=p'
    b'RP{wV%P+_~>t>Sf4%#*X1800@TTS~dWIx{GBhH}fFnnUV9^`E(XT^20A!cTd_zcP-hfaF@$BiqyC6M7i*LQYRH=w`Arkg+U&xdF;SQ6Z1?<|g%@;shUX(-OT'
    b'CR!tMIYf{7HKcLSo<`Ze?*x#_nIY4gcuk~q3)Z9n-5m+9_+F1gpB9Qx-T%Lu*)D<)(~y}|+9yHuPQVA8<!LbT>c-j1HR2F7C7W<}imweDX~*wODQauhKpJ|B'
    b'sBgKKoV<j~&?7yuWbBIbClp}*e_KpMg|tMB!E<%swbfrYafRGpub{v~5yz#C!Nim|=vQER+4m5wRdleZxE>ZmN))H~QcsQrdg#1;D;-#p@-xqvDUYi_7Bsh?'
    b'I5Lfn(7lgRByF27h(wT=VoxjAv;u+lUPsxG!|OJ7zT*1nv#4DaK6+3JL+&`?B8qz+#mS0#gPlAM0}PY7{M=MbY)Ia+C&SITE^`mTen{XFy%9lO?%|2hi@*i8'
    b'HHtOP9(y4OqlzRz<KLZ%CoU)j(8Y=11NO(;h>cm|Hrwl%Ln~11<S?YZdeNbNGcb{<PP?GiNzNQv>rAC!$L*8o-tC+PJvM*M0F2E60zgBs6bOH;*UbAHUGR^~'
    b'V=q@ad;W~${!m<uPpq;NWW#*=amcVPag0>6IVwzocr5ARM0Cm0BY^}Rd(FYsblqoR)CSb*YJ9F4l<)9dawKS6GyO&tWO?t0$2E!@>vBLLH{qhrA2C#n5VN-;'
    b'V7`A6?(2Y}ljj@|m8dQ!+`58#z^}BIcqv)Z>mtTsPs@_Gq>fertBcmOJ{AZaC9(+FmX54LsLJ1r4ny`KGk+se?AS)2u20V<-Tm|IDQQ}7e`yzc{w1wFn*h^E'
    b'FNWT%53f4IuYs&ac}wWw@W$#-G)(s46@fYUWUUgCsV^`KqcGk=P8j^j&v?{@x31AgF$n&RQ#AQ3!6eNq+`1_x4GuW!%@aucfhEA|UlcgnJ+{J8B=%7w%QPDY'
    b'$+yx*FCVOABpxP~0GG*TFR}`E&t3PF+AINnRKsXwOYGZ7!(VH7^?;o6*p29RqEz_Gz$-)(q?#l$ufU-Jn_&ai16KdHmQ}7Oub6Uy%hsZ#f-hT3wFe<)&wtjl'
    b'w>6^txlD9=gVr{0<&ZwIiSiz~Df(WsSeVuFt$csRSi9rOJUp>cnpC{%GR2$DE)?Bb1*@J_X?C*rM>z5$yzT|YyHSM9{(~mI;EmP1=h<O!6Fz&3+ba4g=Sn$W'
    b'+>9FfuWm<E1eXkMRgJ;$(R!+ikb#bpFOLS8BNPMxeOY<Q;hwi2p_EQ(w_dpeKTE1`LIW<MAIda`a;0nJSg*&Rv$2aMbcnPUNA3342jh@VTS4xvqtM#UX1pf?'
    b'a%X}6eMj?uL9sMX9I{r9nwXj7%Q`k{SE-xB2Hr*?Njg~hN@ub?uWmN`VmzbahP14`M6oAR1Kd^GS6xHF`n~e0l^2g?11m}}FRU0NW8c33P^O4%K`tv(i=mO$'
    b'G~4+oK1o1mfF)Jgl0zBMWH#b}AojfV)wQ{i@<<2I+Drc1QGHGjdByZ#ZjhX^5PqhhDBUxcxNH#8;|X)Eo6{{WwkT+^+||G+W;9D$b&a<MSy(t1q5Zem8_cK('
    b'%C*Fv*Whyb@m;7;A*`A`Xr5;!=}xZkV_N{woF@2Oha>8L!08t1-ZbX0p;$GE9P`Ka#4`OLUXH<G@XH<Sj$<cG-a9WF(E!nRWkhG4YyS=eJ7s}QV8EAh3O7ec'
    b'l5cN2lCX7==*~+{Qfp7t6rlT(Vh)8RIA0}XDSY}-XY(-`R6mb^-&0K|oO`@a@95l6MNB(*hxBHvY{{sKqKT|aI?;a(rTEo?)-E9OA?$a+)yx1WvM2!6Mab#c'
    b'#3Ze}rkrM2SAvZuFoIsFPYbJ@`9eDVIAJ3e)B=kcSv&HijmcZDSV{Osrz`w&unDmEusM`)c@}W2_I~D9eSI|S-HC|3D^4qp_&Y>(B_!L-H@2~-i_M_r<cRNi'
    b'N9+Mtfo-gJNjES;uT|Ia{3rKVb*Yj3`=XfQ9G|UZ36C>a3hoYH6PacuM>Xm}2TUJCm+(!*7twDBRT8zid^PrFde`{DiQ5Jb8}!O`VQh%Fl&%0IwX7`Aef__+'
    b'mdK(@YRA3&^udZG7w>*EO2*2$p5}vo6cy-py4U;+5W7;7u*G-nqr4+^_qmky(;n!16ejnYhh$M}ue|&vH&v}6|0ur8sB~d@@EIpzN(AnHuhV2X54HRO|Kn5U'
    b'aI<>BT0?b@@0KauaxE2`hr__}{;EA)!jnl~kEzXvi;QwT-Ibwd<=ne6EKZt>+Eh+eWEbe-$zMvIlj~5)Kjp5sZhn<x!wlJX$3?eV63(cDKVzFt6a`T{zyYyA'
    b'G4J~OV@8EGGG+q5(3#cyg~QRzQYvnhl19{$yY~X=Q&QHa_#VHOW7K^Wk>O)z@tJ)NKZJH!87iWbfqG_$90jty9ojkffiUQe&ruog6kMSAJW#o6smOy$c3tTT'
    b'vx@O}`3Kq60Y@GOh4lK_glKlz*RGV^)2Bg7s7ja)$ql1-;;;ztzHJSfByZh>&0&8^UW?_CUmaRVNB>YHaV8glhYd2z<_dd8&w$)C2tMZU1^I_culG?ch_lL&'
    b'7#*f#<pBxeU@^{W6cpUsS&Z|UY_u#TQ3G5IT1Ak`d*s>;ZN%QOtXYAU%lA#7w<lQLwXztuQcg+mnZP7a7gFui<@`i4`WGR&HC2Gq{X19f)!kE)G}CIa$&|Ab'
    b'-nojWg(cjzx!YotMp{5pgi59Kgx<7-FScVj$bjZhQihBQg)0HD{UY1&7>>`FX3MobfMPSdaCre=e@O%Gu&dEVe@YI8r{PNuR0O#4Y*@UFVGgdB8d#4ff0=^h'
    b'$T`OSV7znke$6n-mEis_o=ecN#H}HQM^Gjj9O$`?48br^?fxIiu;zdNq{ir?-HE~eW<fXK$V&2tV{^-eOa4E?MX9TzHF`LsTyqyavc)xcw#{y(=J0OPzA8w{'
    b'{6|&Qm{=%`v%y{(Uxe22tblHAc!Lw)cwTgMW3ITGwOL@G#aE{oxv~?=!1U}uU)tlXF87J2JTrs!H7E~MYK(^jz&xJm?Wv|IsFKQK1r{@*V(G*YD8V>tNv0*e'
    b'e)S<9Bi_#>lDy~7X$P`=l!78gnlv2J<Pw*#^5z%GjO={8q!D(HM$aZXmPe5<eAxBVLz{$~sbr7#4&lbJ(If4EN5;)dR?%h9Ff6)EgEiL*QHU?~U%oLqWD{ls'
    b'1r04D6f~Yw;6HyMuBrzG?EBe!>#rQ#)Drv<uSwi|{mT`>O4M^EY5Me^xk)Fu_97gi!%%28g2(f?na#WPn8^+SV2S~wl*P&i?&`UHvQ+!H|L;)qPcr`1DQG<k'
    b'UcM#u{vTq0aKO11p@z>Zo|7Xzal{~=Y$Yr>R{_*8u%Ct}1^LEyN+GCacSeXf{*(VY4f1nC7)wc(oe0I>c;7D`;Rt*s!64TnWSo7km4B*u0Bi4{39gls9*?KQ'
    b'{e>h_YcSQmsSta#J9!seT$l*8TwVS?x(6wKW)Fo&@>j<CUgG+bSf1h(2%oHUtCqIIYVouUwzpZ!99n@w^82jiTD;rHzHc&8n9Vlx-D&txI$_iHINz!aq*`Nv'
    b'Q#6?89+sr3O7()q;%Vc;3YW;CLnh>kDvIZ`1En@8NX8|3q^eLqIRi^plziR%0pd~UyUIOiRUc#H82J-1&JE8TJ60(X$h=yW0<BfALHWPETopj&mkiZuOPh%1'
    b'xSd=7&qe5u^pNb_e9D3kn74f^1v9L0k_|mAw)k)qr4d`s3xP#g0k8-Ni_R^bQB_l5^5d)gLh^_@D8KgYXuC<N(4Xb#WYw8PmbY25;`x{UUxNEL|Fm#iyWOiR'
    b'HwW+J98&;0dh&WCkn2(A`>#p=(Weun03&<BsoR{7QMmEZ?;GQ!K!q!tYi{$Iuvzm(8`?ExCU0<)$tQ3bK~ty3pYIn~OMhD`kj=X~%RyEN#&M??@iTS-M<!9F'
    b'gQh~`F<jp;ieKvQg9e&NAcAg4?GA0gp@4o}I<*iN>HMdIxR<o<ZTodh|CNVXD`Bte+QL;D*!QuG>*q{hO7(%ZMGw<F0LxZ7u>Ap+%Z!RE1WP|Ff6_b19Sc1Y'
    b'<13f=aDjyAk9pB+L#2{2cVhdvcie|bx@5w?hm|-v&m<@<e3gD@@h?@2-VfKfPpxUWQWpX%VlL=SLh>L6J!oGt5F2xy2Y^mtd7e1>dl=8wCEPeZw@BpYQO7C;'
    b'Srv=T+>>>3rIECCHnU(YK0zuPv{H&i69gMythB_vI#_A`{)j1I<i2uW#qS+MCv<xC?Ra}}fT~=NW)5+7+<)O(s;Y3aH`c`CU2^h9F_|;fcl@HD^pChL-i<c?'
    b'sHH-QB-LST<Q5=AjcCF;d}>?zw*ayrl8Inh2>8}BhlW?uz6ss6Sj=pq_Tb7ZTy({`^!KIa&bZhfhLA)Iy~dE&;jE$68Z#8ob!wiU8-C#N<o@xuw@JWvnOzxh'
    b'gDtImi)Fn9k$(PlQ8%%~oxd;*)fQJ+H`P;yr?I-9FKO2f>dnc^)8gJ2R=&|T1#ujRQrPLe7@;zi#G`D*%K7gu+n;0H8&6IQui+T#d|3lnv4M|`$~kj$$1v&1'
    b'0qiaeZ$4OGU~7n*@5g=eo6Hhzcz}tPI-SLsNO6_m!K0W()*nJ+-<`@k*rQm1`CpPeiHQ}X&u0u_ktVU7+OPegtuIJSDP8r5(pI27+aP<+Pvblb=2<~z13djW'
    b'X)Ymd|N3s?eax#Ws4&Xw<l!pFmtno<YE<_667(v@Fg|RGOv8VMC~aH(!ul(&ep3@1CIVG<`A(EgC_^r|u)-O;Vq{VcC2mW4!UR9lQMCN5$Us9y;lAIrv_mgY'
    b'9To0G=nNM#0@K6>rznH*ve7o$*o=>OzVkZK3hOl`6A=}YbOBWK%EX*isU7-~#btg_Ra4L}{8n&@Mi=bfDG+A3`YIHGNQHlffo*y-)AoS9KKprq-0MBe!>DJc'
    b'GKEpT2@~1oKBR+1vkaW&({D=Tyg7D<EIphOH!@{7!aj|(X51taq?p?PzUXL~q%yX>V%$60(uzXBzy2wg%Tmb)LVzRTkaDRRvq&dzl0Ne$7J44I^$uAdLB8As'
    b'a^448gwc3c9=_xR=Jpq!eOy}}FAObuph>)!^n&&K)JKmKC(Rg(SskG@V|0tMh2jJbQ8DJ%hDyfSd^V0T$ou2m@FmX<lDvSupz2n|-1lx}aUcn(Y0HH6Za*5R'
    b'`n0|IOq#>#yo>0;cDLPBoKe6IJKq$+Sp?_H`NRLsx{d6u5VD<13}F$l*m0dR@Lh*1Fd`E)GgR(WhJh>_U&JNt$3TQxxNU(J1zQl)-P-Ume9X!dM`-mlu7zk>'
    b'8;dwx3L~P0&Xgv}CYK!RwAIf@I4>w|n~qFo5R_2L41@<@pWCNXtBIrYZOIBbliP)RKtIv}$s>f5viZk(a%<(zg`xR=W|y~JZG$rq)tx+b+_Rj%^+gF|h&9Ir'
    b'pM<?b<H7=mTe9xd?xw6W55)~Fj;=}g3e>kon*^B8zVT~D-u5H<@~Y9nOC+Uru^NO#jh5}pikqf_(1^VYe;^4GWg#4t_cd;_Gq*q54DoCQ5KsF<@^5wlZoxf<'
    b'&9QkRUg1bA*uQX&vlq*?shdvcZR^S15z{;lVrA^oVdSlcVo>mMrm+X<h}>0Dwr~a4uS&>tlN08{VB_<Ae<&&eQTC9*6ktao!I_iQfb7*^ItCmOU$IyFSBHFB'
    b'p0Axj>7=ieovyGV#?BR)icW<kPuQ79oC-SDx981<47d!2KIJ?EY2<!eUZC(01L+(PGbUQx`*_U20*7pp^j%3jDEwZk2I1f<Q~o`r`pP!53DSyne$dH68kz81'
    b'K)Hz^%5lEj-BZY2&i@$EBa(Q!`)3Qi6`3Xwabhmg6@`A=Sls$?da?kT2uf(<6>;_~g!Xxk272}eOu)R*dG`(Ia9KLJ!6b+j!-a7mgYtqQ=~l&Anb#$!fTC0R'
    b'zclD{psE63<}T<;j!p;wp8QC9K$db3w9-V9ew(h-PL`9-fcihqWW%~v=nU)q%8rv-5@-dioZOHxLxw)Kd+%PFgc+9zs|*VnE($IW6`+|N^@Tkq*A6tfaxFMy'
    b'1*Wb!-o5?Q9D>pnkjo1jv3_sQ)lhs9`6Mi(vv0CLPpti)W&faSzTG`ILz^omYJG!wiO7yd9XtCk45cg2yrJ@8RoMAs=oaMwHJek+M{wqX`tz5t9+uDm7vdvM'
    b'p2lR<?<`B{CGxHphs)eN*-4GS7gdIzX(W+2+gm-3Yw5O^-1&Fz2?1m72EZCqHGLuf{Api6@~oSND$%lzg*aEvQ42QJil|Pn2ulblj}mq{BRA7EU1wtsn=^=r'
    b'gA-X}Z9>-l*9$wm_Yo%nGS{v=Y^_bLi(!l*>(hqgN3Ia&UJBK^pjXJS%u7vXB^~Z}>fq&!#=ptZ<=R7O`Y%}v|678Ye^SHp=?$G$tYpLYa&1Vj9<;1ClL;Lw'
    b'1pah9okch#MN;j?I}jG7&fcNZJX*2Y&1&X8^axfjSe9?~8$EY;dU$$nte%pT6b{jcKa=HYg|rD5Z}d~eYoPsftZr2)`~Dn<L7sl)4uZpMNNN!wim3pu>9jJ#'
    b')_{?*Dp-K*p3Cw?a(?dR&f@p=djux&4>Nqf;(5>5TGc^ln5(c6iV@}fte9gOpkY8<itsbWZJEvwV>9rg9>TwpjE$XL3r2A?+GW5!%D2KXsUC$<3pI@LJG~-H'
    b'n*bC4mDId0!N0%qv{!Ccb(9z2Fj%lk4off#YZMR_XjkTTeMpgIHiH>+rP~!H7c07px@r#kUB}W_nYQp6wo#cTS`V+~vamhc_A*2RZ~$O%-t)D3%d;ZwSHH*X'
    b'o)x=h8^RAjdn&C46!<#(2aoJaisL!j;<46qaPxB8NHKpP!5b2;glWiXddm)Of}sAT9+ZL+Dr3Qc5gb-_Y2<<25fShp#7AXp^<5deE;0Z!fJ<al`Nhx>|GyT_'
    b'T{16*Kz+PT2<+&yP@^aS4s7d6j|nMYvD`PoYd`6*8N;Z}`1>GJ$q(+(IlF03vmsP4m~QRvS~9AeLSe?LI`?fBYo1Hgr7b0NH)6wVftNn03V0R9oQew5Cs<V0'
    b'aBYrw`A46>fFhSUP`=XZPDTWEO5<BX_9L$~eT=Dz=TFqJy7t+aJcjl%i7>>5^iMZOniKO_`UY7hmuPi>Hy>ax#Kb<c<}is+$87bqC_CN>Ds-BV#@)oY4tD6T'
    b';w_vA^Tc%kx_0S_dMr3WR4Io8s-Q5sFX5^ih_p6EY|yT6Bn!ao!!1~9-eo35bia5h6*++dWq11{@Tg;6LX^rmvR^Aa?i`~k&eXHLy~6aN%=77zAak~%^*ekX'
    b'%!wCVfuH5U@z+r~oLdp!AL$%1qh5gQOto7Hb!kqVwD$5aJ6_?sd6F_RDTF%;22{5sF{llh4GUmN1~-C!3#3)CecD!OQp^GAsbLB&iUqDLe3BBxb4)gwYm9_X'
    b'aXaGx4LKb!8KgB#nusE#VMKTz`5UI+-zwB45}|Ct&-E^ci5gIpP^;?Zn>N6#z(291==Ku%BjQuS@wOt5o$6Y*Z<{F)y6kW!3A2@bum2kSYD=@T<9jt0+Inbz'
    b'UAqOZZNAE<q`5cbIG3J`{Fz-D?;^!~YT@BG>Jg&U)eHU4@d3#Yi=`5E{zQ3L8_{?Ot$)yY2BX-Ba)AeWWJC>uq&>+av+M>6u#A)9DOd{S1B|yw-C@{kvBIdC'
    b'y@s<4kS;T=SQuS@JratS4GnF#KcVPR$KZy8wj-*>n4p50BV<gqm(-F@0txP9?OoWnRu0AKZ)Y{uSYb4<hcod?VtVPqC_hXNr;3L0RF285NDJzk^mBo`eMw@P'
    b'((yI-&@tf_w;aI;_%GZEfX9e|QEhv0O3N*L-@CBxFf!x;UM_F?ilOmcP8%MipfEapgfi{73tuBCU?jM<rO5eKNrf{-4>G+351%qkiGt(nWrNV%A=o0Yb39um'
    b'wdTiT=FVl>*>HOMOu6D6b<vqdhgxkZMAcsd7g|zQ28txx$W6tK@Jw9~T2$ocn=CP_;TM|?#WeYa!!dZ`eTxnbSWhDSC6T4|L?DQ=gd{tMcqWPtHAGTz^Mm5;'
    b'RIB|*Iv6AZEg|h&I^n!g=J>aS^_4WDi!zj`E{%<m#ah_drC!$`XR2IyrzsvOa@pe?`hdUJ7iho5|7oTrR1a_@vi)kDgdUzzyK5miTA^z?$`1{OFbu>Lo((;r'
    b'-j-}0P+OXqf0a#Mmh~9bAdJwWy<Zoz>)WyzRM#S5?|2>i0B|@-tSXBt*A~?}agz%I?Qc2WgJH>O%_Is7Hf{zeAQ{=fP&r12Vq@$snuy$$Dwo7LmpxRQ@|hxk'
    b'Q+s{##!T92V(jS#)JF>`ctKY(wD0}~nuB04aYjz`OM5nSB9$g0zM?ny2NM78d@9wDfI<dckB!~n(f2+aVIW}ngyAfra~42=z5b=?NGT*xLg+NP9^NrH&|41P'
    b'UfjoWs3wb?=uPDRhh1*@;Pi@@Hr&$(v0UzOV9W}I_^p)Xal4z@0mfQ=y64Dyz$}R2M}&7nFx_`#-c|E!bwey>IZ%sp?dRRoO&4$G?+Hi(0R-m4l!wckoI1S('
    b'#Cb4qMspMJWP1mh%5&7j&~SYdKFf=#h5nD(WCV9b#Jtx~ln8J_-SnmxP-p+T7qWq?ir!fG>{rM_Rb*p%%W2klR$8_aW*M~t{@C_qO?o+rvR4`hwnhRDJ8Ui|'
    b'SV;M41T@F~5i<IptleHMfF#EA2RFyr5wNK4>-?ruy`Ag3w6OE8GYiT+q(|=g$W~7@9y2}A{TLm{tIws*Bv$t_(Bw~H@`Kc5N8Ikd=)PSZ7Ko^n?s1=B*V>eW'
    b'lIGM~Je|Qr#gryQRkT{}TgE+g!;23|Y+90p*yo)HVC-91z9VJOcn$5fH!z^*%jlU`EM`j(2qiP8toZ=2Cyd`~3)qm8F#qC>fzHL5QS_l$w;{F#FTIUq*sYMc'
    b'O-O-4syvGUo>9L~t+mtWj}>VO#AA%~&@|v(4^B@;1K;Iih5P#Q#jPvIXIK2aY)iB;9R$xMPvjln^i;_$odYAyzk=2-TX6Jb`8V7q9krWbV<3s8_cYrMK;<fC'
    b'T^rKqQ_YS&s!rfY-far!*0h#}g<^-b%NDsZT`WpjmH!w#Up_CL*NaH3*J``RFuVcM#LGI{dk%;|#m{Xtz+g;}<L-HIcIcENzPZm6o9F^Tc`b0X7B7C4c#2p;'
    b'!3q6ms&S2JgT(`Ze(lo|W@<`FnHpSIFNj+p*_Lmo-sOee!W_Y8kBW9(ECcUSE9GXgQAT=$hz#dJeBvDbI+%}9xVu|fqU9$ilN>Ye0I8}!XLVlzABOlP>%VK^'
    b'V^yTse6Rq3PW|WiyCPp@GEPE>wmYo?I_ew(CE*QZh-$E5ZmZ9x3x2snI|2>+=;71>n#8u<6n8ffVq|<(k=FocJ{JY0f&6%sZCS>n4Bmlb1>_*H@3Wc`>_rGL'
    b'VJgUM6XyR64dgo5G$cI|YV-S}x<L7pa?KeBO3nj$jf)H^RM81u0sJy{mVtGw8)*lGBAvuMkT*R@Q5cgQ{va^(!jiVu7(cK4FQrOc1CMI_R^Qc`5u5d;M`l@q'
    b'yQwmc27e~{hP=idzMV5QG7XbtbAE~Ezj+jvaamBU=YbRmHOuMB+W$Xh4|?nJ<=b}*_-A6Qz7x(1iOJS};^JC^;NVAHv<~4Qvx9k;Ts}pTwj99f7N1>iYbOkt'
    b'ngB!@<1#YXfyP2L96doQJnP`PLA>DFpM@e`NQ^ZG3BKyP4YL(ABYpm-H5cPx1XY`$Vg!-8J5z9I^o<tu7S|CL>UJq*(#v-_41T4SD99G;HwsW(Kv1?}NMi;V'
    b'HpulP-Ws#p!gfNHcw_UO)D`jGzy7KGPX6h`_ga9xIGTHhlc6{o0fr2Bj$|&Y){@1(7#Z6urjI~A$sGQX)ITBsMe)-^c+VaYFHh4ToZ5zV4wK5vmM&B+tQoU#'
    b'pUgKzE=l($H96dqoC>ui>7jZc(vSR!1b{zOxAODalMA@Vgor5gjS1_x<l&6*jNbyDpWz(AITkQp>$BSBP7r_?eVQ<|n$_BJe7}s(zVMzvbq$9?Jrvx(j&2v`'
    b'>G>7b>wWKo2vDRZf%?TfZ-Rrzg56{wj_fs$*hEz#mEr_u<1BGI<X&~U1YKlS;gLXGOiT2Wh8?H9DsTK$jn>aAu@qeQ?Y}BsBM2sEq*PAFn}any0WesgO)q=R'
    b'LsdXh5Ba+1OVuDX@CU^3o!N|c9)v*fpk#$<XIi3)4B4DT9vc#CgPja@a;K`KaWFcv$)q&EX}ek+(|t(m=-OHV3{W6pVkoCGZ<50^)IgKzma8OrqcYrRfjR-*'
    b'z1pX~e7HM_gq|lQ6;!mhuZ`JeVJUL9Xr&bhVQoD~x6O57PvUj6GdK!lgwhC-dhXbV>F*p_ra9a-6j*^rh7$*#bqI(S$@Ip(X}$UQ7)^9+nwQrV0D*IoTXQ-u'
    b'&Sov_)6Q{4__KMd^w`YD++ZHVTs#S&)TMfMyyTv`@6?q=F38^4zMD0h<l6X|pzrgQC%k~$k5R~uP}0+|fVJ~i>+>9hoarCY?fp?)+yivtpC^)u#mNb;L9NAW'
    b'>^seHIw_v}!VdTi2>34sW<)~rlp8zcaJN1j8)&FaZbdZ(D#JjI;*fG-PI_r&!|~bj2?J);l5;98(Fo_uD?#Cz4YQgFN8oB&&#mhAv1JRF8B+>7MF);IgbP*W'
    b'$Yv@MLBuVMx#Mjv0AtVGOEH%wE!xk%t|={!K6wMnulUm!@xMdHkC7(7-g3d?Qt3(WBGO~8l;!KyOu0P0)mpXzS)A@cAdjE6lnr<9nr%7#R%t^fUOKiMLxEaZ'
    b'--|x@dbon5)BzxuPTvz_HJHa9Hm7Wi1f_(Hc6$+jJ?1JB>a{=N=apkw@X|cbg!m$SCCG|q!L5jP9WYn?yuGj1%6)q90Yrt`awM$k-}5;%V$(9q?^Kr1^hTN#'
    b'{4N)mVOVs`vq&BCkbVL-;!gsfZ0osjqGXi}-BRnL_T6YLriRj$pFln!0`ltpiL8VIg6&8TR&~)TR)fxv!bgEsB{KtT<o@gx-`AQ@6G-rpxBzaClj))Rw^H;2'
    b'+L7_u+I3p7GkhD|W7M#cRysOGkt}W%fF}JHmzEPCbg>DJSy6(?YlOoBO1`hMJtG-Hf-kECA-eS*Qy$|u)|9*UYfKUm0!EVlqKeT(P71*$__I~}8Nuvl+g0RN'
    b'rTek&IF>X@%wn7kjH|DDyZc2AHxY&3I?YRS@zIev;d8I||NFWc+T7$yxE0G0%+Ew26VX#!&hOJTX%Q%R!*N0!HlFRS;Vg!z-Kez)8rRp>{AH3PAj(y{D6hlG'
    b'tl{>#ulOnYLX6_}!WMWeGYZxq50eDs>Jxm0d&wypKAU`YQ7^uQ+2S?OsYGF8KV((w(}jXk<&%GPSZg!nNog?P;(ye6e3^>3*m@W%)8Z}_UlS^qX?GNNFTWiK'
    b'@XbvPOn->fx;obs$Qu&GdOgd3uuNZ8PU7=w!L>t-iWLZj;rbS|OYymbWd~md4#OvGt`$qQdZ$el0|t*x$`GF{0jF}elU1%1z=H~3$=a}YqAE2M!R$VdZQTE4'
    b';=t8OV}lmT`Qm5ZYt;B<rAS(yfp9C6(XS(%N77sCx4>I+iqO_ZhDSlE#7Y53{?x8R`C9-)3fLYA2PJMnqv$lSb-5av&u-y}wP%?8&j{IL7ryq{kfqzVj6ac}'
    b'FjAbj*Y~E@PGxM~KY-9E+ziqR(XEoMeeZkfN|Mt~Eos8OQ#vA~?8a!PfCA#I4Plu3z{3+n6^pCsQ=&S<_VC*U4hjNjQDNr`Q)}&f@<og098E5|Oc!vfXA;Ux'
    b'V%T?Vr~6hsjipWR#2)aw-BX%TE|?qY+(0g8Y?@PwPEr<E9ao{<?{oO}+^55jC|+|elI{8I&njF$C^ZSXKe&v7m?Rx<n_@ZJViWfMLYaiOL4zM1LOt=L!^%pB'
    b'`OM+=<77<B)b;3RVd1GA>O@3#4&SpI22sEAL~ea#VqpaIPz>Cwbc6hpssCThqC3w8(hle;DkJhD@XrMlt}E;I)NSk-PlFM&MnaEwR3K)dQwNI40@!NxxiT=T'
    b';ZWazwKdhiHJ#9|1NZrJdx(0u%Azxy>O^D=l|=X$W?s<SU%6CH`f_S#seLfLTy1nGrC6VNkVJ@cD(Io(2GmM)Y=3Oyln(Zpb7RjB0JXF(v8btYI=W|&<!Xnh'
    b'hy@p94F+yUqfje>xYPc$3vRah-V=}gOX4istrrhl(8X-|+%ZZ@*B`8n{x?b?cNU?>A0HMO{bYvjGZI-=s9;L%Mz#SuoNNH+HC4U<3D_(h&bC<BQEH@`BLlqL'
    b'VD60o3>IL>72nNcxjla|D=1Sco1<^n9|N6%?gIb-uNYl^Vl`D^oM1Vjs-%l8C%#;Ft|q=0qQbfdm=n&FWfb6g$As}84Grhj`wmZg9$RR@p{;^fHLuR8!fFkg'
    b'pBisSuez0qs)_&Z@<N_bnJ_N?YwPAho_=}Q&{pEXbGZG8@ZPfq_cb=+OFe?e*^S#XR$HHK9r6_vgtLC%{$8vFEBbVznW>qp7#RDh{m#U|Ug3soNSyOte&BF|'
    b'1cYhkj*Bi^k%$ES@T1j8^PSFtDk^7AW-%DxGrV`%q$e8O1);wTIMNQsMh~R5E;qhYKyg6fFrW+^C7wR;(y!o)JoTSx{{Z&;Vet0Ys+~YC&XeyqMBjEi-Z3sg'
    b'j@<Hw5?K{Xd}H@abmwDhdVKN|vLWx9Q1ZrKIjzlu?*5+4vpoEIe!qTE==02q={}G(_`wjsj|9wH7aS98zCzXZ!V<no5m})Xx3`k(H|XD>w^+njp#gYM<7Tg^'
    b')xEz$SPT-IQx*#7o$CxK=#uBB?N9Qi?9)0#n$QEE9dWf!j;kc$M_bv7t0IN(;!@`*Pgt@ADMJoH$WP^}(fpi;&u2a1iYNmRr3}jKw9jW%QpdtGG7jluo|ij='
    b's@EbuPvqs~bGG!vtm;EK*hL<lrk<bKBn9EZ^z>%BDz2=Nc++vKI2AiIw(UpE&!M5(aG0}E0y2*u-;z!7N<gq<-_;Y0$BRpR2FYZyy(wR0p+Owojz=XX@1q?Q'
    b'$WtbCqENSr?2Y+a?b)A=8G?iEfYN&{TqSb?wvBIcH1S~JYTHDvc3<i-8QWf5pr4e*j5a|`FRnFU`Z6ciYvD}4`{#z~ePW|7EG*U7@|(W3D_DtMA-Yh&q%<&6'
    b'%)Jf_P}^gH;N=K=H+|!(#^xYe)OEKbgxHEJq+>~{!0cUL3G?AM%};#W*hGrRBzyjTo_YE*p6Gw-5SfjQ<D+SNv<*lU5a20YOCE_C#GGZ=S5@*$fqf2-Ms%h>'
    b'=QA}ct-=rUwT*s~K}8N_RmHCU=#?t7A&THG;cBH|%18k$(!>qaKM<^?#sUAdnSqz$Y2-!)w;_o7@-p**Nk|0zEV1b`)7lZvN+s()k}`W;3%tV)JuGo1?69S-'
    b'U%~>bOPcGVS&@-y)OOA(zv8BbAYK4gRE8Gl<}>-$$6c>7*AR?w_)se{M1ORIJcWFfTaj~rU*!L@fYY2*&vajd)IVY@zjjW*5(xX+`~tK<Cf~UZ^eRQ5gbJL4'
    b'4vH1SmfL;DsSMgg#2*H(+tWgwAF??tm@ZhbN$9P6mn5Pqf|d7M#v<gFV0zwF_w;FNt*-vp(;AllBlA~i%F<5Q+yRyU`SD_IuOf2u@|oZ|m-QA`;m(zu_x=eo'
    b'`kxObDYD6$o6+U)GR^yjZ%C)!w6F7&1v=~-F~z#yyVwysnmGw1!a!!yjIEjJ0?#RlH?Is#Wcs^z;n|mA>phiQ=aS5^a`MFe&;8jE&VMJju73Uu)zi_x@&6x;'
    b'ubB3Zb@KKYZMx^mbb+B1Lsr4Rk%(2q5flW=eD`?BMT_hIkjyw*u#IEkzS>1CQ184P1B4Mf9o_rP+g$S`Tpg66I&lktbxjpV%|HOSg@GQ^dD~yV>73e1{>iCY'
    b'*1Vez<21stT^1stu_ePadfdmzzGwaU5Lh%O5JXx|RP|ZkJU<t6HSm9D?(PtIP^UUfa}=^3fd(Igcr<CCo9^oXw@M%gDm@d*-~OM-t@3e&Y->W@)zZfO>$uq%'
    b'7H9@pd$K_^r`Hv=H^g`w9<{TNWE>?>S<9p>98)7w<4o?y*GMlBSQg7}W8`C5S8vA1GV!Y3jy5G(#$qDs{L-(5JB5coIvHNKU@`GiXer!O2h%`WHj6qIE9!_n'
    b'D@swzyjGy*bM#j^e>ye^FSLjvMP9<7p?+_|5ue&(=f9Q@BB__JT*QqUUgiZ63?YOHUmzSYdsgsaJw*drr}fV5g?BN$kGrGk!s9Us{VZYebFaY!*v_iTZe^3O'
    b'l6m`q8_1}j<Q;Yw85+j=$T;PRK=W*B+FsPysG|?Z(D-K`t`%I3yPpePnvdXOF%o9{=SINEk~JgtCD2)#H3x!>*-KKN4w=a&vAgkv$bg;E#Pk%3a@$tP|0hO0'
    b'HIyHyG{tqde9L<`IU6FC^-lkf@&#J^?8^n8OJbgw&}~(u3+d8RSf8Iw=*2O>uiT?{)v@-Dgumt<#)Z0MM)3S-N)^8QBH*7{OgEi%u!O10X>T_rTkBFH++C81'
    b';GS2Edd3TeW|)k^3dJ^vzVa@uCn*q&isaqI#E4BxowZm`vT)cmyH>I*hpXLfn*24`V^4qkcY_xsslY%0-vStOJ+I_++ED8SH$^Gk^Xz7AZh!-YtuuaD$`Npa'
    b'h$grKRwL{g(zQ`ZwX$W+q>&5%yjvZvL<4b{u-E|8JL_(i2+sLq^c96cYq}e|_nJaS)LWGe1$9Gfs@Q{^+9gwj&xllYskskEA`dk_HS`pf0`FmH5DhXCLMnk+'
    b'ipMUW+29~eVrNyE^+5YWb{Ib8!0NzG&++=B@sfdK9VQg_jQd|Ng#ffGtVyIV?t9mFgk0OWo{m--^`=t18K8~L=(YAQI*@BMSlAyAeNoADH?)0MEoAV6S^*#b'
    b'LsFR^5&)=&Auh02{8)e~CuJ%vPV&h5A{0)J5POE|1Bbw2arF#qqrH@`%bq_h(%jmyswC3H#qjeDAZ@W=jE6JfsMnwn&1ebdzItnEHfSQ6?!SV!nel!9>Llqp'
    b'p!D?5tAmT#2T?h*x#%gkZ+t4P^h-C<^c~f}@lRq^)$WVDWtF99XZb|c*3&mcW_3bFj14Uhat^w0wc;rL+=888EMS&Aoqj{OBpTLRxKy(LcO~)67|~I-lRzMm'
    b'wElJ_E1;)N4vB7%+X6}j-Z>Kl_Q0VsXL#L2KT*R~T>u9VPQaZd3?H>y%L7!XXwRbO<hkM8F?Pw_Be$D;>6r2O=0*t~)_g4T0L^nEzM9@10{s@1k(f=%W}hT0'
    b's@Si4FrVhi1X*(UlKu@xp_zP4tV5$XtX7^fVCsliINN53uX<puLsSIsZkb0IpjhG8`z7rN1OAc(Pr9AdlFIEItVJJmCbKMLnC3l;W>E(O0pHvNDg<cPRUuU5'
    b'QZMzT3If10%IUvDFrHNMlQW?*=bA&@=q{9mYz03SnUt{ZDu`gynS6}<F6b`9d#7|*nnw^MwwZm$BQe51`WYsPVg&K7Lxv2t`gy)?4?X`bI#+mtr?bhj-i-&0'
    b'#fJM-)Mj>=zynNfgorM`I(;&qshBrG9`1B=3jPm^kM{aRbGx$rH&Kpf&*Lv-#7oH|oZI8umBf!DpOzbh5wZ~FDNHx6h&8{=T)S6D7$yyGU(7|r{t*g6eg8Hj'
    b'mY5cK>_NJNQ9u;qkj^g(RC;!Ve41-bnS#@iJuUSExgufz*tZ-%o<nO~D{**@(@}<zwu=TYuWAp28@R@cRVeCufucw+|BN|{Q`HrJyfEK8{&@&qyuc|?;-jDY'
    b'ZnzHq>Ksh$b>PvgD}bTwd`5+gHrDCQ_NNd*Q2yF0tuTMzKKx_*jp%mm8pJaBiw!8vHC#Ug{Q%)Rpj7u3nPUMbUMB9eq<9FRog$w@bV(taO^Eh1`NRxFv4NMi'
    b'WfR=t-OR=7IHTFb%TZ6`t~|JyFVs#Zdq*HZ(Vf|cOr8L2GR2P;{p9~$AX_t@aw7(5Abqx_xN|emvN>TvWcrEKJ-fNxt@^S~Sv0&8GW-$0<0kMc=;u3?yG!iO'
    b'Ke-XI9|&LsTX7;y8~a9lHf&kXMcn;G4683F$-7ciWYg0DAhSWz$(I=IgRe|?l1uZy{e1|oC~NgX^>SHXzTrzgPnA&3QaA=?z`lyvr!9c}+R=dRT@5|x+22GS'
    b'<({%(8$X;ZN?0B+`j4;3JfsfjPJ!!!b)yBkHwGN7l$tyq_JbL_H|%lO1Gt8Ww;<IWin!*D94;Ziw>(jd6@3sb$U9yCfoGe{6|-u5syr|8Pm29WL~)cJ!S=52'
    b'J$0Jonlub&n-%FYBy;vrh`(Tc2dyWnHgf9y;7B+qiL?U50g@DC#yg7RK$4A6$$tUXx&E9^2_a^5t;0}hO<#s_x0YDxxibmv_iCRWvl{7xe%f*53l0ePa%OCD'
    b'543?#%ayR2kl(9c&aPPhk?L<8&^$hi(=g?Syvuaid@>)s#_p>JPc)@`In6R@#wGEy0~Kals!^s_<YS|P$=FD7d$}^CbBGIru7HLp%u?(qb~!z8l1zR_jDG`7'
    b'aewg;y&VoqHN7g*1gch50pQDT5@txgxobsjwU+1xP{!%hanp~DzckXZz#n)uGZY!}?Zh{6bDlC&4#K)hUn!3&R=q^e?7CSHrta_3OYb&!7ta9C<b`sxycu~*'
    b'$V(lf%}S4?uM_&$Y!UJZ!<S@IK)2e)v2p<?K8yh$?-%>QRb@NoXaj={MdBWI@fXC!I*z2xq~Bsxe;34+Aqg6XGzLu<;DqOrG;VWSnWQ)TpbQbPXVlgiuSzDA'
    b'$^Y<9yk$WHExPcs0^&_uJ?!stXO7`ht|+xAjRH5--rw0y=;J5I3(|Zd=-dU?vqQ`xG!Z}V=*wHzmiy@oGim{^98ZKsga1<1M%@2y7^79yQvK-j+D{oRUt3Ad'
    b'_H~7*eH7#9Ld#G7!L-UOzu*DZJ*ua}==D)EQB$Rmn*7@|yP*w!#8lf=2R@rjOY4UO;eZtxlxMn#6=(8iHorJVa)Mjgc*)Sv0fL0bjIYcJ+14JA3lYkctn)z%'
    b'4Y?6Zhra+3SW%^p+;3$nPb^ZIl$_2gQGX8sd`XA*Z*{;<7(tvEVMizrhNvh<a?CRoOsS*<ax*|p94jFeA6*F<@_C)W!aX>zG+jowj&Mls;_T0I<7--_5=zwH'
    b';9^UmKiV_|$V9QrRhj3)xd4?EnPWK`cHZAJ*cZ~41Ck_uJ-vg#|EI8HU%Frla-Ob)_hHbD!hWWOQDh=+f1O;)m-RZGp`9?GTIOz;0Zq|RAznlnYkmj0E;+u8'
    b'u``_p*>e2U_0q|z2KiA1t+<2jlPd<LHWtFjYlLXvOYxEqT;rG_7FUTjD`~3}VwN!dB}|ryc$wpsH1Iz(j-G;7nx*&CRS;2Sy)F)DzqbN-rMD`3O`+~!n_YH+'
    b'hYafJq>>dlEvlMILa7J@m6#=KtpZa`RD{D|)?c6^<gUm<ZFA534+<5OSG;~lbup2N3AGpxSLHLM5Tf7OnFJB3pVo$8Pzpzr*p>bQ%+R$Drd}@47Ro`q^zt1$'
    b'e*VC5sn9(DVen2IBI0qFsXic<(5xucS5|8`8KH-`*w+mTFLlZpFvtwN*ze&ZJg+RXZIT0tFj9b#p233D-Bo)eEs`(eI>&8DyCto+{2HB(?ThMjADYr>wQ*s3'
    b'qG!rYP#WSMhG%vj!m!ZB#$pS;O2YHXq_s@Od!KcfVPJrbxSyLy71U2{qxJNsy<g3ME*4CHNZ-S<YagZ+W%p{x^MP~&3g5n4eMm9M42dh6JPF|T7T357V61Db'
    b'lnR3Q0mBMc_4IVhNNE7Ya;fI-?MTJ`*_jWA3FH>CTcO#}xeM;~EO%)Xa~{HromajJoNSNunQVo-;Wp7Gnym`U=4D7$G$NYR_+7<cqvW?(%8sF3clsA+pTku1'
    b'^1e(j^zhl2^3(muLr9N;nM<{Sv3|TZSjNu;>xI!9q|k1a$=;Kt=wY>J`?IrCXJ*!J_I`l6?u$Oc&7?YU(yP7ueLy9!Hucb^tREqB#HCJ8UDj4vO$5h?hT~${'
    b'yMm!FnIw+qCfV@E&KXJVro<n*IbydkG~3X$IhK4BE|=};D0#8@>BgE;xgZtr=9A-h(Yi5e_`QRCh|6k~&d+V|hK{tW{mPb?g#_s7L(x4Eo+@6FbUfvMMX;3<'
    b'Q`LZ8<k=zgkjeDcZ5F!N%=8u|>Z!W;wxSGt&bEE+SjmNfNxq%%V1FPsD&qx>&MAGP6gx-)$$ulPV0(!t)`*{9j<kx@nI<6@-a_+S{;K+OwS4qfwSv{rFjv+m'
    b'A@|9cbKA{%QFiu#5LdA{VfDl4VeU6Kat*GAD3Gp3Z!?~O<pFc4*LNyx2Mk#v?-oB0+tF=Pw`6xNeH9$eeZG|l79p<s5UuqAB+cjHYalh!QwsAYjpPA0Z%&oL'
    b'2kLEMnc1vOFVDaI6IP{v!x6xF8vqJMiQL`_A$C}SfHs=I{IpYN4F($O6v#RBIh3kNo~)uL868FW8);>5%aC({JxSiT>_S*R{KoZ*#e!taA;jdc8RP}jml{7j'
    b'pgSnYZhlt;w7!9`aA=@gK6C!<>R&e@oN=2SzO4t@dnThP#;R4NW(?SoGNL9Cv^euWn;=b2x>+^Zf(#$lL?g>(;ZBZ_<;xH_?m1JZ3_;v!U$|M$W#<Yu7Jw;w'
    b'4B;~28Sq3*@KAo|vDh)9=FZ=`5ok&ed8i>_EeXE5&NjULC;hew{9~y9d8c8}<8)2r4az<{AA7K1_n$Wle!GanDb+MoqL`^#`TAAdsUKQ+*(vl#qBnS17X|fs'
    b'1i@;L*UY_#qzMmkXN;Ru1t~n$orsbV$QORNsF0LY<*_*b;S(tZ(!w${aD1xt2<>EvpE;Ss0Ur}@T^CiW6A8wu{@Q?)PO^NHFNij%RZ<>_b<~(Q(J*adJhj^a'
    b'a2@E4M&_-t%+;On9#!}O{ab#&_yeTyhWBL~9E8wY-HoANbli33S>iWTAO;LP>JO$3Yh(Ku-|jg+oHrxH3^njVPjjenW@v8_N@MBS&kf(UfRbc2nTAZUo=O~3'
    b'1e`o!)37F+#ON<EM9Ta<3B)V+#TH8}fA_yehDv5v1451$KgbF8hCA-VK8j!l*NOsvDp(HlQ}~*!A=bcJSB%H$qrbpG1bN(S2KSviT_Q}~BHI^^hO^F{Jf6LW'
    b'hPhHuhE}|hFl<l*MBqW@Q{msMj#J<EB}0eb*_^AN1@wb{X(cgv2MWV2m35An;>F8`zLcEDNy7f&BpJU%B5{3Eo8E!y3utCU5G>wloL1REt_UXBUbjbGt`cV4'
    b'PmU5x$rmkilvaPR9A|FP7J&?lf|<k|;O%hw;r>_bGo23()D-OeprEnx4k6>#u2=iE#3By1oGs5;kG(B-OJw0G^0<;nm!g;qOA~nrI;cYm4%IaP?2rYX;#rTK'
    b'V-O!6_$VXSy-X6KtO3f&>Yajv55O+D@GcCzG}B`^q7CA7DRX|wojLG;57|#XWK#C$9)CP^=+VkjYTR3O&GqlkM@s(JnerQh)y2sCU)d|m+Fg_~ok7mr2=JOJ'
    b'M~T$DdXFpHU~K6eg>vTbu(@(KI++8TJRW^eItSyg_xVhZ3`LR;u{KE_`UfIQmVzy}gst*MWi<cPbLRH8NVRMN{*fPI=1Z|7+MPvpk?)&Oprzy_sGp9(VNZbL'
    b'cZ^#OiW-XEkG`8&nGh9q%Dem1i8yz~;K2ik8KTHNMRS%xWATgdtl5-g2*?KpcT&KDaN3yOR=Sn(8JW&UolN)ni43b#eL+-vFF1ln{IE}l+Gk*=<)GF`yk81p'
    b'ykPR$dQ%fG9gaScIROA^!VDs>3tY~92Wa~mQCyw9;NSY^cm1(zd{8R_<?F#;NkVlJuPOFspc1QvZxoDPIPfB9M3A;@5(sQxeXhxGiVh?1KKlZ(s`ho7;)8}B'
    b'>2sX)Ky_V3i{PIF+0kt}YE7%QlYj@O5b;5uN-hW%7`zOY4lnyB1J|Z8Ro&PcdO?C9W&NQ;fh*?u7wH3kSQQt=o7BRN(`(+y*z2{C_21G_>5NUA-efSuifJJ~'
    b'@!f6^{CMh=TBzffmX{bq5hKU18KUv~v7`(L0M`ZeqpX8Lf=7dJQIpYLxoEgv!KFqx=?&krPP~sfMRF`SK700gZd=o3o?h4!TeMjLMp3LTGSk63uKr$nAKSps'
    b'+QVYdNs~QNP<O%Q#G6RO=z=+uzdTLa&@|-kQx@vZZXt{dz2Xz6MC8aVEvIeD-utFQl>4@`<EorLWlL`Gam3(D;yr0}lpBH<4bQ7*6TlYx!aJF_@WO)VuNkJA'
    b'RYE0$Ji(jf+JrGLmH?OF_!ll9{{sB>Bn?aVJe!;d&DJXspl}{!aqXZq#N8PbMvOd`H$u0Jj8C8MQwUE5`y+nJ$X=A3ARz7PkIL9zCK26wvi9B|mE^s`=Y7K9'
    b'Bz7jozHm(`zW7bjJV5mhuHa`zi@uW~V0>baXjf49PPlr2zCBK)ST_1@{rTBBpa{oYjNJ>AoZG_8ZUs@5KEwS5Q==NA5x(3r^7^wIH`&tXCVv|Dcq~zvfD(Jd'
    b'^j%<a)Wf~i%Lv@=$lsYz9aBDraViLWv`5?NM!HvRpV8%R`!&(;X**0T7PqK$Ys2)4A*wpVWWYo1!s=^pOk1_(ll!@QYe2?eCg+wi2bBaHU>bM%_Y6imQXGY('
    b'k|=7iv298n%M4x`5cU%%8;MCBztrMsNgCf$wYx-EJ(KwiMSCFp$Vm{=IqT@EvA@T;Ncwh~L-1KnQ1@7}uBlJ*9a-x27k4weSU=)P6lFf~B@KH5c54^3zYOX?'
    b'X+hW@UC}t8A?2^(*sY5f$Q=7Hvvssn8P##F1m-y^7=N9>nOeJ9CS#oXC02(j<@jJ}9bHtaPHB&Pf~2()Zww_IqQy|%i}zjT53+JhiXjyO71&Lpgzv}(R=btb'
    b'dL*f(B|bS#_KAG=bK!Pba~}kC^Nh$7@b|T^ZBXBrVn9c@uSW)$TH^SGd;vbji|d58awaLjNYUB*9YtFyu%YPdw~${yTU}V;8GFE=Hv1EUI+zkm`}b?h#p6ZW'
    b'-*SM!q^bCNn`{Pude3->8uueZZ<l7&X7#htM^{0dJlLWSwpRK8U7}gm?QW2*y>d%mb@vW!VTG4IG``?bwy$8^fkcULGjci2`rEHfdexHZ{nxh%L_@i9!*Vn-'
    b'yMedsZ0l>isrf2Q73qxyM;gn9<ZMZ_u;8r$$#%D1NH;|;6^HCMEd@7npLnx|6VbwzLw{e1r!stu><kfD&vH|L$k}!5ps!CnotZFXkX-0eO~!n)1zr1bau&mk'
    b's?4~%!o2_x)-iaZ3?PK;Xl}iec<dr!&0Xyg%9?PWm#}@il`X8v?A|*BTM-torKl<i&K9vC#^jcy9@jK`%Eawi9LeAS5j;7-&W408r^_`eMW13wV1o?)W8dN^'
    b'As1xL`r-0f*PX|K3nh&%KMA9%M^TUOnQkYs`Fdu*#s+_0-E%4Z0TGEEPpFxcj=}UbXD*SfDe+7LI(~)}W6ALmUsCXGD^k%cV`Q0rhCupwV(2kdqEt9_Es1Fg'
    b'g0lYA7e1ep&OQ(HZlS2b^-0BNCFew_<M6niih6@$7Z!Hzt8?qms9>E=quvMrE6b`-P<(lw;N?EFSmU?8w9E$@X}lnmTTC+7kPhT1QR&peMQirRVWlH+q=4_5'
    b'>pMGy=-)Pp_ok{Ti=wrX$9Ua_E4YY|ix!{14Xe>}5YmbrLhzK)T+e;3R86mM#x)O3%G$g}2~OS<{QwD;eXYK-xG%GXgC^Bt<-cbYlEN&oh3+FlHokO3<3-%H'
    b'Ib%-J-z3N{=02$#3+XWF80I@ECe87|Nt&^9wy8jLkjN!D`M%9U+(9{X1YJBa)TpsCG|YO7+3;FwX4&4M5c=`xl3x;=BYn?HerrqO3?>v6?;t$PNXkT}!1c}?'
    b'UXkvsBO73G4K#3`gk`s;_}dEX(WE{0y;sPXR&(T+ZC<bAWF=}FOZsuP`Fr#@#0-15+yEz(G<aF)BNy%g4ZJpw1QRUu$b5wEcTRhOD2g3GQQ|-y)ZIXIKnl4('
    b'p|v*iYdE*w-u4?au!Ee#G_u1Qisy-dw1f;y+tvxP9>VsTU2(Ap!obWs=iwwGJWD(`+57U?1iVZz3y5_v-_1@-yi*?x7<xr;H%xxOI*1hZr=iKfl9<xm_o_h^'
    b'jfl!bKMjqx>r;uu9kt}$p%$?!)Xv9Tg}jIASlBRL)Ui65WffH0#1VJbW~rV-z`zM^0>Z9^em(Kxl2~rK1$fRf!+MzrEw44kNOedzeEElV_IB{g1?t!1Qq%3x'
    b'k8w2iGZMaTxKIOT#*kAa9+Rr>pj2o9hpbR$?WP7JwzINg>^Oj%jRtUzs(pHl1niXBS(<ym56ri+<VZ&=+$ewl1>&y=O__Z56m=Heusu=Ph>`VNz8kHdDPVcw'
    b'I$H<a<9OaON$pWxw@Uup&vV}31v7p+e3Pl#oY^#+SW~3=97f96<6{jF=MWN-DsMgvQoD(j9Z-lL%p@6=p7xoHcPMqrvSB~uU2P%|QxJ=w??<+wk8^QlO&|v7'
    b'|EYH=61ft5b7tfIlSWnGLTd-@qRpozIHm$s=JBE;z}UL^b(9y=wEh=WNXT%gz0ml*rj4u<hu9;tHBKX5MFwX0Szz5*oJrn`3jW|sq)dQrOKpIaV>&Rtg)zgQ'
    b'@rh)ZTQITp#zYm{$5v;0*d}Sc2fuu{gc-6&3@G7DBzU2btQSzvM*LL}D#otKPm(d<i@BxZZhW=7lE50r(lfS(vj4;@VX9B{@z1{+OH0k^>Zo|1WzIblzdCHO'
    b'Gsb3VsW&L)WTLT=8-SH+u3E-H;vl;D<EP=V4NgkXiAAX+jnP<DEVrUxYQX553pu)mS}6F?r1{jS>}M2kOhYyCF*s+OI_7bD<%iOmy1327JCrugxS~6>JXPLl'
    b'&M=e_6UpWKj4uX<XCnt;&4(Wu;~>DL5i~`%$!f$aTc!3tqA+v#5g8nBb6(Pb)AQ~`yg`?1tA4-egnH1Jv%Am#S}A3VW_p<O`_dFI%dtOv(f%bk;T?4F1g)(^'
    b'%zCw%HdQ%VNy8U<MRtw&voz}MHIX+Rs4=a$)vI;Kva9&sg(h&!7#d+J2vdhdBdncHRo*hJ+9i~<ZE#2OQuYYMMKl~VW=^ekV<X;WTm*$r`Y(3~{|;ovf>bO!'
    b'W)t%wSHB=!->^Yc`$e{HFzqe4`*kMhnydzF_7%$MTi>}F7CY>j+5u1~z+1_(0_;>9ZrKv~Sr<T>5WH0`qG%GC|GM};97d}<zn_{l*E6mXm!aw#KTbjiAVK(p'
    b't>@`O9_)`5tsL$Ks=_!jSr`ahXl;98SCgOC`;u49;u6oI5I#kdvhz))HHLq;DEMh~v0`v<CE4ppq~Gb|vaME#9uH8WH7^&<dmv%8PAeMrIq*}X1EWYX1UP^u'
    b'(bJfG??)Y0wHnOe{GtDcprdtAKNJmsUy=jFDU3p1;NI-oVuL#v{mI6P4UN<UUu?Xs@oDBjg9HIM9y9#>8tlB2)fd!(o)6z%#*?srK?mDaE<7D?rhwIPiA%^X'
    b'Hb4b%mjgfWh?fdIs;6SgMuZ3(%H6`{y?H1eYEs)yNvX;e-<p`~Y0k_0tIZ70{-@z`@+lSWU^j~@k>0shx3d&pC>e+ifkK9jL@~^xBk+Ne^Xqq<K3y$N(z#aW'
    b'Po+g;inXsn6h`-jTma@jF$%!9e+^TD94KEN7T$O8^C*E3y@~Kw!sw7PEsz#5=YGV^5RyBv<-%c^=4KSo#cajHKm$X?!p1!_Lud0xk~xPUBYE0swFH>^#+~1k'
    b'k9!&amtNlwFMh!xq)mN>A0PRDTGl+uL99B8&rc!4;jpxEnGCCEnN<~=tE0xOvs9q31O4bPa0e2=Eiv@P@HViXi6D^>tr)w>Q?L|F_4ZT!^mVf`R&)6S<SDZW'
    b'OON#y%Cw2EoQ->gBK(Mp3Ajpv_&l?hApG7n7(aA01fY63wL~<zZ>GV8MDO%cy^XsQIfUqq>mM6^cd?Z>Bs68y9vCGZwW=E_c<)DNn<|R_3?9GDi^du|@G#CQ'
    b'OXA(nHdi<!_l#2ZY=mB*m9!nullKCS8naEETdOF4r4$s`Iw}lgk&Zv^$nOFeG4V_;!t&?H2~~UO|7l{D#tHOV(!;f(0lzyLf!-;%-yf(d{+(=?bsM{>^?*EK'
    b'wNB)j>^oOpx_2}5Qf1U+nW-X?KXuPKcu!3gG`=4AE4<)3ji`HgbHTuJPIMhD5rY4PC<EDXDTFPmRk_78gs)5sj+C2Bvp?xwHV*irTONP^ot?ZVkI&a8R(R2<'
    b'?W;~luIN1wK_^1rH{D&}JMG`)K#7}=7Nb9o1wn6{B2=Kwpa(JA@7=%BtC#UJ2L8uZ#-u4zdvzfY1a=1jN6G+@RP*B#cf}QO^(IzKaK~<m2pSDj$`Jb)RfYfX'
    b'ESgHTH34>63EfC1WIB~tp8a;XyCh0j8LBZu^6(a{bH3M}<;iEizsDUXtI-sNyibRQM5Wd?E(aSGJpVTo@BnIwuE%H6jWEB>3;E?KoffgOB3M>VXDBw|aO?P)'
    b'nMZIv4dHq0vg+zu#H#1CN0AkBDHdNUZiAPycZt2wiG7amE?hxf99VQ4D{Z(wLf=}ua%C7pW_~>Y(;sxRH9Iz^3aQjUR&Z04vatNAKvPr=SbXkrsxa{Zj+lmB'
    b'{?-8%wG;kR8D}bHfskEOw2FI$jb&bjr@N|J7XkxQ6E;7>V@Pb?dVEWh#+&FG000z9#S3mZ+HDX?2VwRPlqehrMj`@+_Ba&*1<D}BV|}vy6wB)o8DloEaF*Nd'
    b'fxj!eWGpP_UC(xz6OitS4bklqS<G@6XOw>S7i!sraE#1As^pp@k@OGvMHotN%B^VJJQ;8&&qiWkq8KGv;{w#ru3v|X`>_9<76lW?vyX|WphK#Q3wjmrnSqz#'
    b'>?%~>6yJ`5Dl@Nd;ha<a_bs6tadY*>9S{KBH#xr`5C{U8W9c$w_1*&!Rtc469L^qN3Ogy(u9veLEiuMXMj(psf0m73Ss@d!kc4wO^%|Ii>Iq(k<m<OHBiH(C'
    b'lu2$d1Y=wSfk9{xF=240V|(bT$>at|D0PEiHdPTND9~%-h$eRhFSDS(b$9dB*&kswuhlxYsf;y%So_6E<k>Cyk17EHEkePGDeaO!R5%Xa?*2Ibi&zVe;!W`^'
    b'%k>{~G^c51!MvP<`elJOuSst5Jtx$W3f)+=QX=?MY8F0X38OV+Zl?dXty<;rTCFq3L9rQPK$^12b`;Yc^Osg1!sQ!Oj7_IR26Iv*E)cTXHhshpb*#Di(mf-G'
    b'%Fe<b1a9vUJ+IF?Vy&OLcXI2n*c%|599VHSje^qMpUk+^&qIiZe+|$7B-EG`MSmzpA5_Q^Sq_{maJv2zlRIt-ccQuPT0+N9b}zx|op`?DR336OlP%6!j7}hx'
    b'9i~W)IRI5!>+^9PPFn4rGjSA-5z!{YGrn1k^#qbQ>zr7`l+Ao3HtRx30}l+qHf-5}6y2EqV%0*>uuBUDh0pOwclz~_89GcJnMguiv{?O9)DCzh728&)$F!G;'
    b'o*wWpN{Yhrfufe4KWMhpjZdc|utRN9!yL){I05@u)b(lL+2yNalo}%JKY@d#l$hbvVz4~JA?EDzZVshL1j+1+T~MDs^O<@Qz@P4eyJRIY{keB4a#GFFn$>t%'
    b'>{B5(O!LDj3E}^!wsRw%dg@#0nQfR=$l?Qq!3i%53N=4@rJul(x696zYKI*~jI=p@1T+h0*nZcl7+7cIzVHX;eyItbaHmk;7z|5*W5EpHGpPR7f(aWf*jHh8'
    b'?;cwUmpMl0eoCVfNugH7rOnBJ_#ZFNBVxSw=$^cGlQ#lyo56U+`H$Ganj^%>EXw$AM+6tTgl@#lD7&1ddk)<5I8?^Gm3wzrmibn4gDN>=CGH0xV!4U$l_^Pa'
    b'@&iS!vM``jR%TDouIoI{BprwcE#<ko|DqR!${G#gOy>X?<nc53*=FC4SO)oL!foGLnijULW5MXvUYn$Wx-{hcl4T^4cY=vLlu@Fz)-z*-7>yN-L+9SQuB|q`'
    b'Co4cGXGs}*)rI*>60$|XZZ`&cmu2L=IT*^|2H{JV=z(Mr_!F&N{NAM}sHU~7Z>k{D2a`^O!8=B~pMbL#+q&DuIOfIa6BFG<s>X>NB4inH_hjfg<TWPp!@a2J'
    b'R`1HHyh&KNuWu!x0cjwV3(tuu3wjwy5<t3^qMf~Zf*M1fNtPh9qwIx^D6T}P+)(|*`AFRDEg4a3He*x3u!<qCekX1muu!FTMRF^YF8P`2xw<Ez7^cX^qn1T3'
    b'XE;EdZ?fVaWSG5iCSGc6gu`C}TAE%rk)s=tv3)1?(V7^Z%VmhIYZ^M<Kt((2lN+HF=c>vv#5Qe17o3>fc$D9LP-^Rcm{9Y_XQ;w6TQ!Q(q|&OnAfe?(^f^B_'
    b'I9ES-Ias-x?ykIC@u%WLq~SY?+1f*}Bz*4$VX9*QIF*|(RQ_q_vP9);f?KiKY$$|_;j!ZytTKl+`Vv4JT~MD#LzHekvcsB4K>I@XN>tkUycgZY9MnEn=z|C~'
    b'Y4K3BiT)QfTHJp@I`?fJH$`Zd^5)FI>cL7sd;4vCJuJYh#f*A7Gwcn<UFTC82JCkU$ONE9ki|+gk3Wd<sPkqVJI`bzpeTYFP|+@_fK#Ydn|hmfLW_nc{J`4Y'
    b'=={h}!H|%014G~84#7uI)X&OPPK?%gEGp#@UA0@!lf^RI?>cX={~6dyQA@3Y->>;-eB#b57&d06!f6-X!+YBz1Q9hzjoBD4!*+{!mjs!p@Eg6kis5#I8r1F`'
    b'Vu-lF-+MVSh|{BE&*oUMG}V<OR79EKn8R4p+1p~FJ7r{lvT0HGvUh-VjkrMiMek*|D5N04ks`ZvYzkRRdOIUa5Zz59!bAwlt!aTt@ZT@4P3fZut5p|)Ek&D1'
    b'D_JSE-mJXCWxdC;-;I2*b=w}h5IV#h>*NcnSn_EbGZVL!Cb<O^f@mn7C0@o!^)rw$?3i!COjY;b^3V{2>f<(+TXxQ%KWanKLP6SYfLdo@EmBZPIv`EEt-1CS'
    b'YnCO7>ce$0$ClD?#Vi0gFF#An@qwZ!Kb%$CU1vwTa~@(<7p-_)@P7>Y`|wZk@5_iU?tsVnqNpHr;r`ks>Vm+{PNDFGQcy>yb^Z<Ly}@Cs#w^;9=`*^M93()1'
    b'l(RCR)Wo$2zF!&k0i9yFr^-~eJZ`m8nAyM>S&5B=1@M#{?n}Z)LcoB?3s~i8ps7JYyFRF(O&^nG$`ZG{W(WJ@en-;`4K52*f+lmu3Z)W+Qd~Nn!<5lJY;(n0'
    b'mx!@Q-dI%2F!SaF;+NV`b;JM|*O${7me3>zQEfPTt6w8|&e3Ow7AS0zfsmA36b>S6KGX%cDYUItPIsRoXy+22m9zx7_6nIr0ju1s(M8wf;WYxd9uy+ayq=`;'
    b'DsDurg98*b<_S^|<kDBSjg6THGc7^aw8~uzV!=zxuH}`WJZl4JnQ|upTWM(|yCPC;#|i`b5jJp6OG59I%Y^-`oG5C<80}mFfeSMHVSG%XIRxMQV+5sgy6Q%2'
    b'Stxz9BVTp^&F}b0Z1pCOt-z&vTQ74gqW^#sV+c$aKR!wn>(U+x<pV+MU?RE!4}iNL?7BT^G5Klmb1k=O`QMAr_iD9~qv(2;<l9LJg%g793r19;$Qr}&`K8t>'
    b'5Dy$b`#)bgba95|44(|?4$OQV3^Hqu$aqL{PF>^1yT6j9caQxJDigf`QLMqQmoR;I$^b~;x6yEVF}s8QfhP|UI7k(k0`;^Q+MRSNX2**%19Fa}rn>|N#gyc!'
    b'w$oz#pzbjGWpDW5pFj{6N->5@T{e}j%~!N3_y{A?z+x0>MZvB&xnxiw3WxHzZ;ugU%v;9)mgp|i4QaaA#cJ_k-qXYUzO3-fxgt4tNoVeb2SGF^ZG+XFETZXf'
    b'nu4t@0`&m`^pd>h`bbGVGP+P&o10k==b=<zTywO|;a-ow;$=%Qm{$C{p+IBIG@>T0ISsttYZO_8{uFMFe%$_Sc5Z{V_W2P5ulB?Le53%;oM}F%9>@I`>Qps?'
    b'55qdYC?5b}m9ADeP#js{2t^ftRWFzOi#{h=n4zcQx{}KmmsPPY48I#K^_9%caf@X-J{dPwrq54wu<%>s4{3VCi7y`Aa0jCYvP73Mo0CxgE}`7Bd4HS15?7$#'
    b'N^hDp7}e!Vc2PXZ<D|xYL?Cikftx^QXGEMRq6aap@8oFJXLFXpu+`E%9w$u{*}(%Ia4k~SadUs{jG*9?-UUb0?oozu62hjK9QTn7SCq*Jp0JZponXS`86vtw'
    b'xL1l1W%%Uk{O8|v(aNpg^fe<w8ZPyo$aG$~JBneS(+PYLQ~X{yD627$pPFRO_~jG(TnT%#E+W`w{z5)cAKldhGY_Rb$5Q)E^>!YU|0ejwUsN1U+cvX@$LL_*'
    b'_jB8W=~e?AtS`w#XwNx|o9Lk7t4Q`t(KVq<G;@KW+m<U0Zgi1ReQcf10%)e*qvWDsMKZ$<G1|41?I^#oFWIO;t&~;$Z4jYD*;SbP{A@_lTC58Mc-^$GJ5m0r'
    b'Ni?m)lco|4RGNn!u+k_H(34ll!kJSO=mu3xP-y{i32p5Sh4yV)w&!*?i|TA~tPb-5UQ5#I7E?GlapcdCGMTrj_n+*LsECF-zzNvPw2%~oXBE}AiuSOhn%nR+'
    b'_&@^Oux)AUp3^aw4Z3uD62vRd_8w;d)1@vOy`3eB0mk-}Fn;fT&!g<DfJceZQTQi|G_xdao$~ALbrq;%XUsq}P0%}XUgmWIUpw>&-facWPqsO9If1irRyy~|'
    b'`>BFw^M^wsSZyIJYC;DldUn2&XV#NzDxPz7W6T^?5%c-d^DXCwG^9?)PH&#Mm4{-Sq=JTtVoT7V<VS8#OE;q)P6fKWCNeEfr3J%ghqfc1;|a|ebU43k)`TS<'
    b'F)-;5rw<Or7kG1~wedPk0@T~Z1iy<{r$}23Z(b$7%oM*=JQFMJAsTSSr@F|iMHS&Dv_T5Nw}nBJeEpK<l_+YPxFE~(&ZN|O0hU}Jr*-IkcHD|YC1@oA|C+yH'
    b'Ete{4m*qxPO%^g1YU{;cG!V9Nsg?G9T>5rlpZ_T8KUqsdKv}vOjr<>T$wm=2&B@^i4B?U_{C0%<S>jVfw*$(|pFgoOT@5GwS<;zY!O)g&aAaJvUj@b5j@A{E'
    b')gc!S+a}>IDFAY8_eF>|E2JkQ6Cm9TbUO$+!fQ4~h#^z$n64WfPtM$&k>S23_H=W`w@_U5fr^;@xLCHGbt-KBs=vnnp`&ejk>t7$z?sFye)JWCCKJsoRLyhD'
    b't(%^)$5EJ7<aik)-a^|9zO9gXpbZ&O4n_>2je!$t3PARGpbfF0v!`R<tk|x;;UQ?p=s0MEq=}-9=OrTs^JTm!jxqZyaF@{s!sde5pSp6UUjM58%R`*%lJlO('
    b'3tATtAd$0uEevsMNx1c#j8MA2_7}J5d_J$XK9G+6z1@IrM?pcBIZfqghC#OeJ?Vf68=uPStw+EWGz=Kgk)*MW3?=RuviUwPg$yWljo-V>J@kD^XC*ODIaSV`'
    b'_?;v4wf1PGY18yb6?U`HEHzJHzL581xfF<wUCXI05WsK+-(X8LN<IKCC<%gHyD_MtvE7(tPG?x1w{fxuSp*Z?&y=!#=A*9YE0Tz_NW@UdzV|sCwPWquc|FQ1'
    b'vr)lW8O<uVj}I!U8ZAJKxR4B&fFo#p>r`T9^SKuSCnZ=gD$Jl;aJTc_LUIn*o++57TK27po*!EtV7p||n(xiHjP#Tr`_v{;pD$k|M%dm(Beq^LZ1~cXHx2~Y'
    b'(V^4>YE-SreRBnr^2T!F(zV4gRQF&_+0kA9;+ES<(e}$;)@fdw*aX)*&$4)lyi)Vtf25i6k`joZF5^_T`#F0x50IkvMjwVJ_SosZ1r$yC^?GNnA#FV%B!u%t'
    b'R0&jHebV2noH|j_;^(by^7ts?vC*5f01A3^+^11&#EYN7#RKO0m@x49T;W8P_2Co-M66M_rRyGk{&#%GZ!m|AOxZ#u&btM%C(xPollp$i09us80>9WEW36&s'
    b'd6&fdMXg$+L~jpQ%7n<v{&}Se-!xx}G4>|sbmf{3hkl#+=27C)&zC-fa{wY|uiCPYAGWr8t@a3BC~ykuooikuACrRKs3C7z@DWmYO%ISrNr3n+T}0?rqYwYH'
    b'0>y2GjRL1zH^FvgzSlaQfss(iv(pW<-2*7k;P#>todALp)9?NOEQDUj=OHIfvaP4!*=Rn;?MY*%dwiv;jPu6v8LtQO`S)J?x@k)JW1GWF$2%Ta2x&_^BxCbp'
    b'7XY5E#;Bwa!Mi5vWP!hGcIYYVb=z+dY8`s{yT}t1fe=Uv%*X3h4*T~nQqG3Zl-v;&-kyba$*WkhQWh~;l#C=Ud5DKI^%Xz4<Mkyu>v27b=YLttglhQF9FO!P'
    b'8o`^H=J!Brbs+b;MeQ^gAZx9KxI4gqn+kmFiX!F~6-W)o%f+O1KTumifZQd7*AmjMTbeurjTU-jS#T|Vq3r2nz{gfp7yw(Wg1E5K-GCn{X#Bie5-W}3_|jqp'
    b'A_W7RGBITB;naN?Pao>&d0ge~UUSEf0}pYC3*gg&5^BPp;<44<RUfC@5Uhh<5xtc=)?k{^1shZeo)6^ZUQPP?lHYhQwEjaF`mF+l)7(`%dkumH4pLHKiK@D?'
    b'JO}6INHlXHP@0OUOX^13v0`wvZm=F0sMJe{;m)k{uS7)U9Ct4G2k2C(wB2R{qOhcCRmXH!EKKvHFPWnxg!|fDx*g+J9W^-(|80jRn$MF(q<%=(wnH|LRXmmC'
    b'yE`Kzz3$;d+g%s#R#ltqPLs;$4M-KdY*`YLHb(2-TT)zBrK)Llq~2uUb%wtmTPFPer$HSMkBRl~P#!6oA>$Kt>DJD^rZ-ak1=O0qry!%NFiqQ13W+H{#FpK;'
    b'6*@mos$oSJg0tWru6P_`)+}he=VFw0!an{;fWF^V7N=>Mi`uMJQw3mY4dJ0e${2hlVG2jGw>e)a=k)<8VyUkbtg-SeZBdzYVd2BM{8FUCJd0_1B;@S-5%hJ='
    b'aCjGK3pK*C_Qa9(nu#I#`6*`vA;9u|MCVgT&n}$RskZgjqWCW=B9U#*96~L_hzZdGHo`~9_0`(dC=@o{9AT);pIXQ?!Ffl*r8m>uqQ8PJ$TVB-Wk63a6Wsu?'
    b'23?%58I_{ySTahGT&?9lD32ro;FN4N2!D%Jw$5PKk+~@Y)%wIhW{KRSJ#uQjY4NJu^B}C%F39oH%0WbYPYU3VQb0);-vj~8zT~Vt8!@ga9O6B`?(aKY7w7@S'
    b'>GjPj)nCOZEZ%<WgrSn6pwM+o!X_JvEsBI@Yd!!W*m3^Ev}dK)(b)Y_lP>BrcbU*2nZrX^DGT4iX)|S1W$MzOFMqhYikRDlv0!7;PNt-<vZ>nE8aZo^hyHad'
    b'XqgDv$9#Ay;}?e`3AKDyxr$IY(4|?(wonYf*ci!-x^AI8V$GyJ3hjh0k>`faOvHibEsIhtnR>zR@lEy;Fk;tpaS=1R(BczP<C~=5uxhEzEmKOhr}9eK;D)}B'
    b'b0U|J%Z{TJr}a&EPC|7AswW+Pus%mzf?c`T9q`tOsN57Xvu99QRbgg!xNopgNar?h%2@xk#D;gx7shI6R?AA0rmDP^hkRSR9B>UU8#mHKcOHrEeqQXkM)lll'
    b'1mev;qh%wSj&|Zm_jJ53!Ep-*0LvL8R-KX#3(cDF+dzZaO>tuDtn{wazQs*e8YO%ZR}Y;AwoBQW3~HNpZKcs|+u&)KE+it-KMz`boilMjnPxE%YoWy@;NDTY'
    b'G>3kLFk#xNqZozlcZww;jJHB){#OznTca~iPs81~*=aC7z2A{jqPp?3Sj~t^G3+zyg((Xy{_Oj;1JQ=sMaYdony;lQcu`u?;e@Hl(A4vB=+n1#*ytIraQdO&'
    b'f!}|s5qtm`wX>ogw?wtZE|bRy-h_C5*oZGMrTr1q2G`GI3D*D3Df$%+U@Lg+i%igG6m97}PVLx$DFBz(%!cYIY4b4?NBWtMc_)jiLIh3jo+3+Aya4!_!bf^P'
    b'EU`OHte<R;3&_PES%_vcY?ac65{MeDCEKFUe9fw$X+e$}ou*BT1g&sv`wp{qCb86df>C;J`&L0);KEAOdA^>iU01`s|Ep7{+?<TdpjT5~5IpxX!m`;=;dkN<'
    b'`N_R)(7%*a49T}rN073yowAlwk18fO*sT1R_!T-}H4dWwkq*sKg?kta5ISR}Fm@t{fkukv675yDmL%dXn_`-;=>t2855O>4LQ09rwl4*((5)3P#7djM6k#eq'
    b'9uVAzU5|S=-1~CJk=nF2IrOd5J_YGvGO7eTy;WiURm;-ATPdD!Y@II)__{uObJ$UsU@55D7PUe>%H85`6xF7JKQ<W~xB5ovo2v=UZSw$^454;{YGR_!>DNM%'
    b'q-H>oOt|3Su1sjMCwBUS^~_aE6NpU5`p4`KUWt6WU%PPU;3w`NM@-v(>CIy`$jbx@*4c7zR+t!+IUgQm_?@b@MoDS2Ybz&6U~vJ@wIpJyQ=o@SIUogWF14xy'
    b'Bf<cL^|Txw79P%7#~y77>LS|JkI^&uRh<UG35rU9vZwf)BN10gydaWz`2xBP|0SWCTv5%y6pv0&_lcM4#}0*6__lg1L}tS3@r5e)`~>H($#Nk4vmInE(|pyY'
    b'r_ZVMCcP*!^W!QTZ)L=qi?5m4-kI#nCl|YZG4gx&uZh9My=BIOo~}PL4K!k0;B|{mBsEf?|6`Lf8eC8j?0UkjKohzTWs?uH(w@=Lf|k_B<>8(^7Y*S1g>XFv'
    b'lmEP@!j((|Ycc(EMyYj{h$L+w(AYu7sfBl`|C1gkiM5C*>skoVpZykGe&p*V9|X!yjZ8SS@;LvL3;;f8BTM545q9q)lio*E97v9B``#;DhrTG5`WYNwbQ}*t'
    b'E<V}$FIG`feFP{8KeNaieKR`W#musdeFDxOIc)(3rHG<wH^EhssBJ>!cGoR>3avIgCqhVCp$r+Y856d3S~=Uy<r%!-i|~dEkmuZ|1c*zX3MV|o#|JOs|KSx8'
    b'CbrWbkq;oJJOhWMIoY;t%RLhACQZbMb{lbGD|B2wO@#}bE{W<t0eAGZ(Hz7xV%V7AU{Lg+VC1#_lwZ`N${1bery>-);1iDlAh2@6I=>M!r>?kr?l%$1{kJ~A'
    b';(PU2?sT8A_UT2em)wPlfV=hlJ2FE-PIaBXu(t+eB&7PEghQj)(n235M%IbaHu}H?pH_eMg2)Ue94wKbHz$aw@e6;IAs=X{$PVmFvQ^Ef9yc6hac{qeSx^?w'
    b'6LSE`4&U%c4$ec4(A4%E&(^{dnk8mL3vJxtI~p5UW+&D1Fz1)xkS`X+iLOzRfE^8sm};=3YAEx&awf}kY3%UjsX%jp|M+6Et-ph>T<LBnZklv*P8(tSRePwe'
    b'sM9A|dOPm!C`BOn-#qW6@r1FGNVn;K$8kf?E!6E9ht#em)kExp^*}bs{Jg_pOgm+!>MNa@tC4gWiV#*p=9dcVNfc&$T{~e>Kw%k;ve!EZPh{D*aGHBb{^Zb_'
    b'SpDetHN@v6xmK)Nj-p|POX;xU<u>p@=vtgBF9%9Q)&ye36A=i&Lmnl>QPf57okL#@3t(UoQAtAnMEsAD$ll4NG0r8TA9*$?v5`nVM?$A4d=F`hqNIn1Q@CHK'
    b'oT{`a874$mKyK`<U^}eZKipoT!^vr@K>nEm;E0QoyP8;QElhIcX!IPVx);2*jI*kmbj@+=JZ{p)QW5tJGKmH2PU5G2O_~Ltr~D!TKx4u^z!~8GEpY8lCoW?@'
    b'<uxbzVJXS&wct9QN2>aWp$UrlQ+o;1ac6G>O!+TO%zE&>9lbjxn9I4ONHzbU%Zf8FqYkM_SJ0Kr{h=PaL2bKXYyTY)!)d3X>7%W00|LN(+YKuw)J{nR{LBS7'
    b'C^f@ItK_-6AeZf*FC$342J|o=I1(j1QJ6>Uh3|YX)0m6sc?H1hsQT>YElM)=D?J2WBe;}!qQ!4iep_a~bvpPh#5)r!UXWz$`3cR}>M?MwEvcd$jUre@_*d}C'
    b'@Va;Z!Qs71OTTVRP^ksFQETstM9YX5*Ub`qwr$XP&P(2mYU`~hGTaG6PQ|5#u6{$cTEt%{117{z+^&b<UpdUBmgD>Zc(m%TBs(LwB4?;gvLg~B7D*mY2$&QR'
    b'QjDoZg`spsZMzM-z6ZvS{tZaXJ9NUh{4en*@Zw}BF0P@*88Av7R#_rPI1^5sa(E7gFmZ&ocO*GDKH2K*TjnXLS`XG1(^GAQk|~g)5X;cFfgJU_2@(C0j`LM%'
    b'9^_c#{a$6`1aV#*RDzezNZ@H^q0e}`fEDIC332A>1Y<kHRA{@ysFgE`F<3}{uPzx9A4q+Nt#rc-Z;SmqZ2@_;%~fy?atI;lIxL1Lb5}7~eyaJvN(8b_c+Tpx'
    b'UD$PpA={4r3%q8WU)*{F`=7YHa6dpQm#~_WQ$yVCB-{KlbR1`2_t?yYA*LmfV3u7~qFBJ-oSfCW&k`3UH0sOC>H8g$+~%|8qTG&BYV&JNYHYZ-C90LhoMVu)'
    b'{me_I9oOO%FuIdNEh{LWMG}Fm0yd17DpBUO$4|}UL%0%{aMgk2aCSsH-FenOjUf_i<Zj|HP#V4u0@tq$gzX&etbcMEH)M07?F&eEv|eJvVvr4lNWhS(-ErA%'
    b'2hP^#%l!egh7bGDE5o$2ii&tHmH;j!os|^Y4r^Rkok2<Wz#X7Ei4Pg{T_e@vreE+L0McO<L<+0nA`>)rEWEPxG8>w&%f3Z++FDar<P>l$WJ`iTA1Py?)a?`e'
    b'e1Iluf{><521WS4K&}ArIkd{@o`3}dKvE}~;l0on1C<r@$)j;)+iybG@sE#i+2#)UF)CrV7ED6OFk}-ku}qqtXPC9?R#3-^gfZXc>}jkOsD^HhhS#57aDQq?'
    b'sJd(`=2J518Y%u!ij`bJJFESnYpO-ZzLabNnEMoJp#Pvom-o{gZj3r-{>X1+uAG|ZXqJwe_C-35`)V}hJ}wm~9o0x}FIA8|*!ME9M9#_Q+p)M0DvSr}ZHY3N'
    b'6$}Z_&s+i|5fy&HY`6|eziW!DL0~{#$T{>`i6Txor83LlHj6k@VklJAOt;I-KxfF&gkBFNMZKi~i8vmVT#2JJrD~Ps#0OfNHLD%ET}&lPuJ~>>@y9C5-;%^j'
    b'#(p<Z`}rg0D`~zE@cG*7>ZpS9NmOH1fygSmgD9cp++6WRjiIuu!6d)nJn{9q&Pg$8!%B2yRUQ^)0}$|+f0vMj8K1i9cxW!Qg8KPz8vXv`fms^F8z%R%&@{Af'
    b'Bl9v!qpo6GKc=ci&A*oF@I|4)A0dRp+Lg3|i%s^c!v^e;pT4!2UnLm!m_t>_$o!NZ&vvsgikoPgIq<Vy#2eS0QYC_^_dT?9O65jMZ-L*4<!29(nIY0&=sJH`'
    b'kW@ypV9hHb(yY;0xkgzGeWpP$64fS#QO7;UBMl2B;R;2y=m_90IdL^IjENEFNCW4K(}!<Cr}=5cZd8)iynH?U=CY`<yov$52pghg)v<_ATo?Fi-8UdX;>(*$'
    b'!somiQdhVB)gRrgKv-b;HY&BUW2NzK@OP|kxaKi=B6sTYw1D*gUT1UI4n$f9hYhFhW?^@F*P|L{zUg!1Ew<bG`Z@CIl`t+#TJlxeZq#IA+UNE$tJU6c2kDWd'
    b'U%jAX3;J!w8@5fKJ}3}sm33)B5Q!rC6Ao5-DO~|e9zB~I;(c9+&7MX-$rE=}{WG2&(z#5z`*Fix^O_Cav3c0;8_#_Ule7jGXXwCfq?o}h=3;2Ap#BKS3q09l'
    b'JG5^X02B82!KJ5CS@tAT(8nBlq%9LRR7OcJy<3ryA+;<-@CdgMlym6jpAsi*Sul&dW{Yf8wC)CdxwYKcH@db7aArqVxStIy>SZT><Qp1B`=vG?uSD5q6ujM{'
    b';*I!`8e>Sr_5WW(MR*Ffabl`Z=tez~@V0iHu*B*Gg$+vxkB<5h`!C)7K#-?WllC%{R3xi2`QkFD>B_)!|8vMpD_WsPK_L5j@Q0ODT}-YCPDWX!(8HXkObf9o'
    b'bJ~F|3)_IIIG^OC=4HL4H3A4@!{u1Z5$wsKQcrmHB+>m7ch9Ng1ZvSsx_CS1eW3$Vmfz!QLs<n8n`MiT_GmOy@+Z%*n4#AIQzO_UKW;0t_^8kRQyPA5;SsB9'
    b'b}u7XOZ(U7mz`On5!!I3A-Zr%ZWsvk0(VAwYNJVJS42$gYm(>b_;4LQdOq4!l(Xi))3dPA2YTR>VZQ}#1>oo$zS<LHmj;mSBAw4TUMC$5&YnKVqtc7jr*OHD'
    b'M14<C^;i^|#6rjlz=-rJoouL&w#(9Uq8^|R%6D?}`!57?uYQ6bOTgH07b+&Wg=AGYeCbQlhPZ<BPUMD@%>Wd5TNb&xax8e6Ek!WWRzB_BA32r$PnaWAay;S&'
    b')xBW~<tt$~>anTe(S4a9F)~g40NM&NbEsmT2S+B90#T=-g!wGBi+m6xVZ<mlf|d!E3$3DA*5CyffH(OYy>N>^C3ZcK&eMaR+>tyz-drN0UDd%IP-vhPMXBSn'
    b'kGpRt0Z_M+_o^Q-mU1hab~3rZYiNcsqP9MW!(4{Mc2V#<>Ed$M)#qK*@&%Jxu!Q+CykQ}APr=G{9a#-ml9OWgwQR>uQ@;`6iT=clodDJ%_;a#bVMA7!pGvzs'
    b'@KU^t-IHP^ioz8JWOJdA+#iRX@4|iyQtDG#30{I;M$m;~H|d}?!)7<CuV9a13$<dU;zXtG7Ude#X|>qu)5E&Q7k3ia>_cTPM@;LC)X|)#ztkO^D`XvEdAqW#'
    b'H@%wbx&bAGtT^ur8c2n>xtgJRfR{cHbpeXd6#J=rRZm>xJb4V|`d@6h84B+36X+)!Ph`S{^qm1LGG12W#v<?@J*lnwHzv||F7F<T49eA)rL_=4m@YLrV1mQ1'
    b'W+8)Y8Qf}X@pkZE{Omn|GENR7K!B%2UKb+@!aUsX;eo%QxL7D~g{Bs50ep{v_AP2g)O2aCIYlzGa}gbyqeHJ@fv3oU0|?SqK}?e~|8<$)U|xTMe@QJ*!z02%'
    b'q5`Ti5-#lWbMnU_c1yEXl&F?<%ojK5q?Z-7fkeu#-Lh~dL)>#dIhjc9Z0pP1BY&#^0u(*DvtX%aI&Q9dVfkf;6nt|%On>o}F1t*brd?Ab;rF!K)saN*ge1v3'
    b'XtCIpDQftcSvhkW1`_^AH%&=wbXK*g@s3zLjQ!`3Pb}6`JjneWkuS*9TYP`|=94!r+;2!=&Nc6~==txS8}KHKf4;MW#}?(d%4`A2HbJWjx797ul3UMSNm<75'
    b'Cz^Y2QSklm`*Ex8z%04~Y^zNhO$Q+jI+A5E*U0l&ZhR{7W!yI-&+Y!PICZx(v{#Z7#rmO{?#^6X5+FKXd3z(B>n1!aeyC0Xu1K{A24gqr#@lb1p4imSVWs?;'
    b'NfrQy^Y>2JuvgUKC4}SC8ihU3m=yUq{coN~T1Ru45ngO59-dq@1@_!S#s!ahOfW`IN*4Xbag;Tl{rXCxt-SLO$r~}P&a@$&hhu<OR@7C%dbdiP=KNj1>wF%E'
    b'EdKOSG{ru4qze^wt<~2J!cZwi;KDWZIOXx5Uwqn!ko~T!nM}CdUlJGkpAdE=x$RH4zD}M5cBXWXU8RFL$moCSacsI?1?xJC;E0^=&>lhYL}9>opl=&^ri3JY'
    b'GFP*IYqdqC&Yix2TzhQ|J1sq)76}|n7_dI#+>UZ*XTtz;vj+8^-M>46GZe&2^aj<l7(lHt0CMo>nqhndY1T-=p1=0?&tOSKBT<HK5R}ZouaZ}(jBv-@1ecU_'
    b'rjp;kDcQeV4`nF&YTd235RZYlOGy`Q12O+8puq{m4MONjvl(=qravTw8jq=#;Z(RWd>Sj0070hJs#76nmz?5{@3nUz!2paSmNs+}U!my1K-~4+!1CCo;2hK8'
    b'=gD(e!z77Ey&}7KK{Gr(Txdkfl^rc*DlmHp>TH*{QsZ9pcZ2Uop{KZ*8rsbnb?b0W`*n8gF@Ua!b=(QcFvlwDF}?$)TV&<Z4ObG>!w?*Xa#HZDB}M(IA08rg'
    b'4Dc1$F<o#5eWFZG7N4>E-YUDiVwqx3CJFE>kK?IcK&}Y|3iL3Q|Lr@FxM;|#pS3SV1#ls^x>B}cL8MZPZ)+^U7;NEfd8~h<9+N$yU8+|Dj~0WicTn;VI9bvs'
    b'YVa3SNQHxPMLF~yd3bRJF6p2<&_C6>vKwq$C9Fki%w^GLbpn}p2jv=pIf8JYF^(A+a<Wz&Mgzw%w$`<KNaow;6);)W=2~N3b&Iw(L-!ZN8QZ`|G$_PQFMHnQ'
    b'dJ7;~gKVIX)t_i%N?|G0tztpGEOeY%Q4A}=rhYQ_ymY8JQkPEBsnJn-FbzWkl2z6(HueX!GXQMfRSU79j&Lg$TpalyEepMplYF?CAL@0Z@(nNmvuWEFg3ID$'
    b'8BXoc@+TF<R{8Luy)tPsVn-7jd^<7~t*I!SrHuIi78ensN<VPKh(yegN54~|AQ?N7&u`VUuZt$&zjxU+>B`>b&=^kBPOIch$wwt5Fl=b1k~y~>2cCzoQETev'
    b'@BSY^H$viBrc{?_j@o%-&%tlY*;O_(A_H?uT%+mbwfwU-;9H`V$fZUU-{P*bW*R9NF<r+au)i&=bm9updBm0l`06}GCPKI_L>LhVt078-f{`*N^#TpPN=}R<'
    b'j$IB~-Q6ezi*_pp&*Zgl;@~qQZ~iJA8$V-;|HBgdO5)Nm@4mpzKGl~q2BT0Yb~7fDOdnJ<oi`th+pNNO?e9YvS{?8(B7-BlfJCYqer&Md#OQirfIcK0Qv!g7'
    b'FEG#A@rcgn>8i`@Irr|QvvA8isZX3;^&pp%lquTj+66kCSkbh#uPZ(R@}qlF;pXiR=~T`&P=6?rh<nS+=;xu^RvrvJbb%SCd?EXR%L|vYWZEFfP_)A8n<PXV'
    b'DZ*KEr-tx?BvC$(5&MLtqRsJ1Tv~Zf<UL%V0je$zTF76c45+^*lPe}wTkN^0pVuHU#Fl|adqkJwD3v-@me*Q;?vsHaPnNgn0th$+dVXw*xw_QjD50?uF*uj-'
    b'-9V^pRL0n};3+W!JFSGX<NY<kEsLcm)olDomIwYz%7tADlv9Fg-ZD)1AA6SjTOO?;ulZUru3yPUVLcMXZNop(^3Ngv0Xt;P-$Bi+$$zr4CGNJIa6L)EL>efn'
    b'px`Ucdn+GiU=~5#Xioe8)>)osmy@OBzjJ|a1=Uxf$-{o{!1RqG|3QS#SJ;ov=smFiL;_j2Y-K!cW3=XYl1<DFVMLg{WISOf1(B|vooUwJ#z<!}*!Kot+o)Cp'
    b'b%k0yLSB{(N&;A^wofH^rCLwVqC}H7veWR)CCMDM8#gCOtB%#U>?Zg(?}5LEJoOY6!;|4X>QmI-=zMZb@z%NYGWW-J9ivwof-qurY#k&hzQq6u@9U$gtL70<'
    b'ldN_tg`5U5QR+8srwJHN66-G~*Pv+@L%ClY=@3hrQH42<c~%p7mtm8ixPE(4Tv^Ulo98X>TK=`K{!*R)rZ!jd@F+@$DUUwS$TkmY16ZQD2q(!~#U8QNkFm)3'
    b'1IPQWj=OPYVzz=02J~#!ueaPeIyej|Ao*Q09%Klq;etRDf3wArbWnAXT#yPIA+{wM6tsG{>x91N&d$Lg$wuxQzFH)Phuvo0G~DZEUt!`O<?h*T>)F?hX@rKY'
    b'ct(TeR<*NyaR?%v+RDy8N!`@qbmC|$JYbm^EALt+`#M`M0*%$d297(0;)}x~N1puwK<2oKv&~ia=bWeKiNgwNv^?A<O`Y70B$smP8qFGm3XMoaGcpGw`s4|M'
    b'my*ETG3xZ<B!Pj#iyQdv{KOY+WNzcq5eDRrj`yEKfEjrg6pLsGLhqCunjsSUAX}=tXBh_$;cAb>R%Fu<G{_%X^1&_I;(9q$(%TC<448mvaM7Zninnuuyp@$('
    b'UypBGN?;Y{6Cp`dTW*4#B2T4M>8~dwgTBThM)MeWF;o7Zx#i~&u5U=E>Ar>tPnQm^LSrOwIHElai&z1?d_3V;E7Hg-AY)Kj-GIu9z0>_+T@odpFeJp&Dtd7B'
    b'?>OT`8sWe*8{d_dU;0lCZMGdD0pD63T2yh)itQ!<1A~YzgC+LxA4)mHJnx?<er4h>GX8rV0C6>t%{TwxXa&@w47<cSJ1RrXCJy4MD0XjtL!gY?4@$<b=`lDF'
    b'#cosw>FVZ?$`oKiAQo<{jJr0O-#J9r?*}d;O$NiDVRLhD8MBZIX9t$bUd^%uEDa!Ui#I)mWh{UZ>_s{_`$d(ZLy*K5sXrLRn$>u~0g|i=8WXpq2pK?BQ}}(i'
    b'X<O>i*IL=EZpOI?5N7E6p}ll6$u(h+JhM!lB>oYXtcH3BsHSj)?n=xdA8tP!H8Rb`@w9boNnhk|{7eEg4Avq&tJ|Wbbapri5^e*m4gK#C)(@uf0$g3jD}8{t'
    b'?tmgfbl*GnuFmv62*2ki_OE-VsT_KWny!qhZ|~(gm>JoC?$bgCNL9p+2sjk-+>5meqQCCknfq!+&aR}PmVbgCYyh8aoa-jSI(%39Z==%)FlES22${nEbkbF2'
    b'f`;FbZb)?Jrv6o!XShQjmb-I~8gCKS6qYX~a!tD&Z7XX5$M{ntqB84teh7&x4+j9$9$LJ=GPUe-#2W%@1z571bGSxu@zmkhAuv`gxx6^;ejX=H13*-sA?D&T'
    b'{z#&CG;x;lVug$ck7<D`b*JO7P^^aa8Ui=jVWGMX@9NZ*L=Gt#8zkARF$^81K){7Kjgc|&kZqBxymPD+IeC$wx+W380?90gv7-DGWN`=LWV?7_aNv{UxE}~&'
    b'nop)AGVN*>!aWg(o{JJvp|-BAo2&Nfz}9fh^&E)-!26rh;Pn~S9};|6yK&xR`;87;i`06@;1jw84ZFX`Ob{CV>!a$=oJMk&PIc$law~+{ny}*ZWkn$yUwLdZ'
    b'BY$8u46#`4<L?kvHKjpO62l1FTwm<tJLnM97I`^)1qH}l0G;a=+9)vv1St32Or6Y?j}LBQ(PogPH#?h=<IU1WZqQU%#{i&4-Y~yDUm}B(<$y%pksK`L<nOxT'
    b'+Hg{mAbcuudSsE4(#@WS`$w=n*3lks)XXCQg;s3u1NsQr6Qr;*s}7-OA0N6(-BXPkJhWQsY4po=;0ICU&To*h*tEs+rR5T$gfS4_da%m{O3ya))*e-{D7MKc'
    b's@K_<rXR=!A>`tl0c$tU^J9tw2;U@`>NtQlm%Ue`>pFL?YCl6PZu%+1l|B(iy`29utDvWtYps*)2GPABi74%^Mh~@r_EH&o4NuoTC2Ik?K+0DDDv+cTOD=Hc'
    b'9M76w%U|z3u08&Tq3-M%&rs@Hu@QyieHYHkV}cP9UJ?%SOKP15Y#MKq)9_B^CiA8uxf`%yK%%Ff2Yx%T133G}fukVUm9GiaNHl;#j40Lf8>2fG6yY<j8p?B&'
    b'zGN81K|5!`G&popmS+yQB%luDy0CQO%z4@dZs^`*L>)UO`a;dA2Gy43`w^G_M1N^w+4%xdut=y(fRVyi)vfOOoV9wbTa?FaV_s<Z{Zl7`-hGXrVN%1Hn4XYH'
    b'7HLbo6IF?UVX|Z<foO96$rtuYp5XK)mUTniHK=N<#WEys835XtakNhq_h#v$mrkQ+5QgemUqy3HQ5vkTKprGRH0aBe)Y&U0KbXK`35pp;ucacF;Ga>cB=t5K'
    b'yAuBu(@sr(wz)^ClS&-ZV(R$Zf@KvH;M7S@lNq0MG=jUp!7fQO<qs~u?E$?U54euCfnC5Esc$YEBZDkasHm{GL4gT~YXh}Ssq8~O3a=unrE%-lHSIj^{;*V2'
    b'b`e~cG1g=Zo_yz0ZSFGY41=hIHw2<+u68q|a{Z}Qh!iJR#*<M$1_IuDJ&LQyuiVC-{mwtSeBpu}DdKP}HL;AqF3b^ep#ZbYA%v6vYe^-jB3V<lR_JQeIw3<}'
    b'3;#sjOew^!R$rA2ac$Y$uhw;eWmwDcH8@rj1x%cRCM1VTETLY9f|MQg>19LAb>0iB(Q@ywFsw#}j@m~zMJt<J7$i`X3HxV(hBb_k`+Wfob(oI7j9rgRCC=9}'
    b'yG-9c<PlaiI4!Ftv~FaCM6dY#Xa``Xp}Q`S<4yrC5KzrMK*{cWVI-$B?${cF`P7*EZ2-`pe*F|@)nL^O$%g<^m;Bb)JrMmru!MR(eKgwG1K9=%h7;MP=fVHz'
    b'iFO>S`Sqbw*|tin^#~|gtrY>%{dPh-EiL$?+xN5N!xKzji&xn}Hb<~Ueaq^>P@{O#zen26`bNm><=CyVF-=Lh=(T`n-rYDp3|&%O>W9YT;tEmR!Nbh7gzJsv'
    b'8ze=;<N0%{Q1Zf&%R&W8-Rgc)cSaSx{ObP4A-rDB>*F?Ra?ep9>x58eubcdT*PM(aFTRV~j!;ETCKZgv?1Z_TnN8AZrT+4u-bak6+|T0I|8<m*yYLSO^+czy'
    b'tSWGlN4mt4W%-gU!Oc36iDYVr0i3HU(alVM+esC(z2p((fysi0m#?Jm+_bdQ-~q8xp-_aW=7{D$7W7-%bMacSf|?R2g=r7cZ@60+sci*Snd5iu-IELKeP@}|'
    b'T}EematCVQ0erHYp!BU|jGx4j4zhARqE-e+R(E;-EK}0ntbfQs?!53yDetAi|6aXJ0d4{mhR9pBQY=6!d)jSTWzwKhK1j-gEbDlRtdDTeiO2u>@l?+#?NiiR'
    b'@)xKG0E<d-!j`04@Eo!}b`5P>7Q$C+oq4H)mv~#80r4w51D-KCKHwBN(dYwCnmePSrSq~5u;Tv~M!sar?NKJ5PAJhOFlp!tHCO5Sq}Y4keHTH##z~#P5VAtL'
    b'!w38bFK|KE95@|g|JlG9Mz*d{X1<XPDwn2=J@QFMH};~C46`B4@)+<}yvg$MRw4*LO7?3rYhcgn^B9V$tnrc+LD3t*mv&fYsarOO-G4cu?32mC1jx+XcbM`A'
    b'J;89QR9fGA2bQ!h_UL%{Z-oM&Ny6~@IOAFTt&Uz*p2O*vnuq>62+b@>SFg`o)o8<cBLIG=<0|bpZ0spd7;xD2^#<iQ>zY9@`_?=hTcpOv>>d+Ba-@q^IAETm'
    b'h-N0Kg}I27HLwJR)t%3=H2iRfQJ_PsqHM9TrNzOTu($x28Gyf?YCh3+1K^00`}%#z>1uA_wXxbr0lc%)l`M*I&*J2l;Jke%+!hYcu0`XAn5~T)@sAx+Mf#(k'
    b'z6X(lSF`(jry2KKbH1SF3_k|(C@KWy<+L_7qrqiFL~rJ&P-}tz*QipI!(C}f%H~v}!Fld4bF$G%z(Y2^EO&kWkPi@RXcgFWcUq{~H9cjX;}%kzbVBO*fv7``'
    b'0g8aD3Ib1FS+CvNn%VT*cl&F*jK|P0JOn81PYn1{V}B*2r)Fpp8ph)kgQxbs99gT(`f(8|`1O(1tqjk{iaD}ti{$yzTU9aV&^7=awDUepaJb8^C^YApoxOoF'
    b'X|c$2;LK}EnXZFAXY;<93lqF#el7a-Qk6W<0|IrwW(5Zi6&imyC`+up^dm;cKdh8HiVPVG$cLkKzG}osTA&}caYWu_2w_3N+J&xbiw=-<C@Ky`a>5W;_iVjn'
    b'lo+UYOfT=DkQmH3u#!f@rgi!xKE1@H+58aZ`@3n8R@7z1WUZ{hex98NEyn&3d>E*oQC-C7u)Z)ujj7LkW%B)_)sWRo3x@nGY|L0qr0OP5sZg0@OS5qo6#LS4'
    b'AXML*b_Uoev())$Qg|!z?|&6)5f7~2?3-leL~?5!TVWA$eZ9dj)nb+8u?JB?e=$eQ*OWbz2`)Td@*7m;X_6KO8p)nGVTsqVxT+~-u0QkoJ3u{S&xJzT#$o2A'
    b'bsNWJjEHm`ofohbR;Cu*ByC_kJ82;K0ekOD<QT)OF&=Q!(MP#S!{I(=GL-Ry&OyX#JvEapg>CU*C?lstPs9h!QF)y;D!*ik0p`els7oS=^3dr)N%N%C++iKD'
    b'*IniC5Hh)7I8d1D3Ck3P3WKk(ebKzlK+P_o3RruWc;kO1a)=ygY$!45ROa8g2aX(lJ12Z&q%8dkQy?D1IA)i7L@xNoW&IwD#h~DJjd1<8KX9uof1(*E!>vmV'
    b'7@SpT0CS2T;Vc}99@c9~uTP%{#C|RR__U`Fq0!c`wEgWYM@NXA1U`(v;f~>~(|oWZ=FC-LB4f;xqE8gPp>M$zFlzH7$8<_G@Tw6jIM}{P!3Yzl<7}OzMX&Y<'
    b'38#vShQe0y7!O_odzO}|WdQ!a5e_gCs!rQ%v9}%TBWFKhf9wwbzv0|Eua-*G31J*(`QeM*ut4DFEo^)VUO)bj5^ZV^+>D_vZWzsa-*2{VdooD;NL%!9r<%VL'
    b'6TR1|aTOlLx7&zOsq$OhLhOmf4fdh*({s8>dpF`;zIl)F_6+k<yYE(rFGWyux!7WI<9f_Z@?8IiBT%Yev$N227mdKVE44I_>mW2MBwy@LVbt!|BqaDu^WQ~N'
    b'sK2CjYA`eF<|nd;oMLI+KWgH91^iH@0NH6$3po?dqn~`VZw0Y{8woN{Q$NMN;~P=mEX|sN3S?64SD^IA^at*0&N1@BOzHXk{V7tkLJ~81fL!FwR3)`vD1O?7'
    b'YO2(21{6zFBTJ=&qB|pf?f$nJV*<r4sSn!G9D%IH$mpHr`}wNJz$57ilsy<RbovbO-R<z(ZPW{i!P=(tkE&g22Bi51NBeKX%P|$-3YsIYKDOiiSvYMHZ==Gq'
    b'W42QAju=R47;OpvxlHuyM%<Nvwsy3_SBZPY-Ttj=JIO)o=Nv5hVDVj<UfQ8o(_sb%mj3j&8|eh!mdyDl{#_jv1iYZ3i+hCa({i>zt~U^1SRdI8$cNTCJ;ykM'
    b'4(4HhHNP6(GL_Rtf<sawr^74=nOX>47UWA433a#CThaD99=zOU{apo}Ai3>T3Kf4H`Z)CFdau}_djgdCxykC*=r_71zjOmwA)}Gru(3{zP|hR|5W6?gGrsFX'
    b'0*w3)xiz_>9sN<$S%}5o4YAAj|0m;v)Oe0@=Lm#6Y1pRr6ElWM0x66W>Lcb?K_Jx<GuQxAo<V)H$a+dPGUpxuokEJ9`nDi8kW8!oc@^f`4V1`Jmf6N;>E=Q-'
    b'EFpOvzgXIbhQxDClROeLucAF)+6)?q)_BbLu!!k0SD60-$5cMv*8a98-v43lx{_{*DsH#(8#0t6Ny7yOP+_aKg}*->vWEA$8}om*a<G338n%LmdsU2fNIe4M'
    b'9k&zgj5JY6qF6JvJ$d9C2+$R}fR18_4jYKW4w~X)q%cg)4GOm;Gru*VGv9-K_%wu+_3z6PX@357O`Nc%h|1WBDd5<@7{?As1D_39;6_SKT~KpzO$#s;2@RoV'
    b'?SO>Gc({njKe3ak74Yy2bK_#3=#^jUYL1VVCY+yM@LnLcs%c7%UqZmn9_O=J5_0!?eZHw59-b2@GeR(ar5_=|N;~vYu+`(rGz@8tUX7Bq*nU7rktsR{-zi2d'
    b'?Y0u4C^p$9*A*5AsItPzsb}u(NwITasaMX>Y;8Zc&PnVVq=aE@;h5oNv_7xFN7uHBfg7QTL}Oa#kKfvoC%KZw1nQwF@RO+-;TQ<y;Fg%A)<MQn9Xru{Uk3N~'
    b'Y`&=Cgu7&GFuWt~NS)OqkQqbZ^KF8>)Up_Vwsl8f>YQFY_V-l0-k(v%`5ODrc%txl%2e~MPiz&DC=P3%+~k%SOu{RLm3rD0>Xc;u4{OeOiGznfMcgl&*>I}u'
    b'?{c~1D66`3@G=J906EF(&o5iG*>ya`Il7sgGvAng9#}t=Z>#gX;fx%NqA`q1y!(XUgm+(q7u6lJQ}e#Fw!1H;9gZWJh6CcsK7oSn8PO<F^A;|*8L{Vl+o-=3'
    b'%BBBk?bQ<%xoy*dPI-ofNnjcqO=9kL?drii{&U)p07Y*a(shhZK?}h`lQg&u_S0t{_RJ>3N(}t+Z}q+nO|b^-rN`RIb2efz4NVXg@P`^SrU798(^Q)pn8K|t'
    b'cgcTeU)hOuJUJqJZQ_6d+UEK7@vT)fmYc|~5v*t_5M`Y<9ZU}0C-3!-tA|TH@e@a>IJi6`ijZOgKfJrn`n1nuQ&iWbUe5rFqyVp%kadpmgy%k_LE~qO(c$4@'
    b'cE^A<lasVeYsLIbnIw*?sZ80=&wbtq8oJ7Ka*F<!A2-#Oj)M|TIka!$nuA{<0KV?`hQw$478=2~&$l0;ylg37%jOlu7Jz4-wuKs91%=%$=vnsd_TU#7*~PIM'
    b'#Bcf0$X)~*|0e%Z7CQUOr#;;8Huf5`q~Bb}6i%G~(QLlw5NM+Xb8o$DJzm7X5Dv9QswV3)KWuYQ#??dR=zmZfeIwhw_fbkkKHXXAnHsuZZ2X*-oZEk2d|2Hr'
    b'ISg2bDkhG0VuawrMU~6I$WvNH4ned@3@0@ci46QpSkGSPQZ|P>47hS`fx>##hircJm7!@;Z3haagR#>K*@+8<ZqPZUFy@oh9#%uB|3m5tgNPB2S2Bq_CI?Tv'
    b'u_Yd1>H5>%K<^b1o2)(+<Y1f5xT<o{<I8Rdc1^sYjSG0urALS8`vCJg@X{XB?U5&_*oa;b=SB|z3qevTd5;cnK&glNpM_(BIz4*Mk)o|(h(NT&`DF>q8EnUb'
    b'^Qmn82ZfFGuFAM{fz_3TxYbonDbOmHl-)f0RhpO_FAx#SY9lftgU;|>O3e=Gzh@snxH*-&%uRq?pcFCWnU-`8PW-u?R6)_3;y!ef$;58wo{M!iaQGzi79kt`'
    b'=t_{_F!$*e>Tl=MJnh7LNj?HIoNF?xOr;Sfb|R`evNE;|`dT}WLslo`u+Zticc<(3{?lxNP(^w7IKTMxf)hfNSSD^t&Wa|V5^u*qsFwZP4&<O6UIX)EuR}cx'
    b'=ZJWzmzZJin%~P})i@=ybDn7l-T#^eTgX7aJxG=(1mSbLZrh=`8`F!5ZZKV{1Lk;Slr#Oxlb_G~%@QmAbLDFSDXF&gBK@=iqYy7HzPb)dDe#?r6?&Lj8SN1{'
    b'!b1L9F*!GMX$&1=(OOsH&P6?0XCYbe0_&yr3jD$?2^8JV)RLAI)d+1mOeZppp7zQpm@g%5c~)6ZCLInjQ@!v%#_72+D)WX&RJHIG*Ek=#kBGx1dcUYR#E`i!'
    b'*KIyj9Dgz$(2m>bd@yPcHX1ON9<)491H+zBcSy}Xtl*TV#|Jd4zlN9vBYzoJsd&1Bg@Ch%`5TJBbHhA{Lt^i4Pl9lm-wo+;LKhc0=YD=;h|MTRQkJS@P-I+D'
    b'!n0Z{H#cYu1C(SP{35Fw8&j$n)?u}R(!>xW)6`i9urnGVKyIHzIb&jAfzdjTVAZ9JO7)sm!dVtfEaEg;cDJtk-v8N>0Dq_nZd9?%8EDIr>9mv=LasyuN;e0Z'
    b'8~KpyR&#}zVS-^5L9dDh4skFvB{wQdh!pq{zQgIJ)wTGdKX$KnF+$T~6rPlL*mR;@51hOzOdulNdNj=06yK@+4e8rA^o$m|g5asQ;~N*;TzQ5AO~<EaUd{F3'
    b'HXLkIGM{fvA=<!`VGT2y@dnApa*ILagcEYHQpGvia_s7AL+Id-^I@+|)nObith;K8TpGjX&mcaojAF!K4NK)m?r>>5KHzQwNyci&tH<UtHZl$O)l%}RGkN>J'
    b'y;VgXZ*0VsQ%<Ut*mf&hv?%n(#~Q_N8qq8<2JTQW=n*|zmXXHW8n22#5TnB>6p>0mO~bCQCEOOKtcdl~7<@i_R)Gc+T_B8ITKC%`Sdb@nxP!rfj_Bop3ie>8'
    b'wA=IDD-MCaa6_{RWG#-NVH3$Lkn=PNkxVj{Ntw@Rh?ysg_stm7p)e+HI2#gsmhDm+N@5ic<Y(18%op8PNR)+&JEIyooiNLQJAB$03>S6A0@+JrpZmfDw_l{9'
    b'-)48#JUrxORv3*>Xfk=c>A;l9Gdx*`0hvNKi&9!ec;I3|U%IY*o0S7bvd71r9BH5T4E<%0vM^9$+0r(Rj^~YQ0fG!b8+lW@Z*q{dWNn$~&x9xJLOTUZ9<HR1'
    b'Skeu0>ZpRkQ$zdSj0~ohh_Al(hS~YWrWt6@yJt+tBoSBP6I{GjZ=hQ316w)Z+Uqi+f5HP_Iq@*#V5as^zC$IEQfrP*gT%_O%=ypv%ewDN&x#T+wgaob{KiiM'
    b'jmqCL6@f}!9-K^lQ5JJ;+^J1+gqZmk=r5d%^Z{BNT##mM$dkH=rb!rXk55r9`@ly_Cv^7sRLH@lfAjvBHUIY<rWg_FDWt-unYiorxtkULy%7<w%9R#SRS&JQ'
    b'0g7`gYB;?5I<&3{m?aTnwQwHQi-Ep%KvHJSjo2vzD}_~-T1G&hc(F-ZYCN?0292R^2X`ru!e=a}w{EYuOa<kJVN{1|E*jdsgKNB}#qUgbldRu<grOqH6lm;Z'
    b'NAps6%R0p{Y*9nq2>u&xK^}x0>D>h(MYjv`!UW!Q1Yh~WTEm6@!w7^(MRS}~<M!>641z!TdgeB9z>r-GIy=M_CbWy3O_Qct9X7n9l+|(F)56#D^Ja5UjSOiN'
    b'2%&Q9k`|3j#wS1Fv9Hc`;*<APAfd;?Y9E|@m8VA;Tv3qjcUP}A2zhq>uW4bj&jXFx=qz(Zy9f_6_$AuzoB98X!OsO|&=+tim14F{lYiQ<oo}HbYq2Wf@YNv='
    b'T?^?>*iGV5$e*#mOJ5yV)7uli)0+TJ#{Jg1PYccNP+Z76HC%L-#vf65PGZ=v`aZyl-|?fN9sEdg(x^2aY!f^tZgmozrqv-JNU{A1;Z-(C`#1fK7Ys?lrqdNt'
    b'nhw=znWwZU9;P|7H#GRV`qik}HGE4tz{ZAkV#%gmh3HxnLP=-?o74Yj1Ex3!{d6C0k3-ntqK657#ndgecc!;|HX|~-Migk|lF73nhkCJw3_UHEm`JI16NTP{'
    b'*qxKPddMAncaBj(R=Qs(8riYwNJ8l!55%JX;dRdkp#HHUnF_Nel+FwXOisg5&&sd;ju#u2ZP9g!oo^dG`ms`V?!;0FuKv&;?CU94n_{Oq)zGxw%M7nJ|6H>Y'
    b'1so+P`@_=?gTM{Ud$1WbkUQ8U^E&z=3S(@G{_~g54XMw+bmLmfIo#Zh#s+nJhaePGu_zwYFo=JVH*M0=0bNyDPD|0;eA;fQUkMVhIP)T2bX>kZi{R0Alk=B1'
    b'+S(D?7V+?wN==%|w&<X$)wOVKh}LVrHvRKr7sHXVoFvnrI&(EDodkaC{$c%DPF9`z-v-_c^+uuvmSv0EBSxn-;~phs9Gbb7Bf$eXI@U$CF3lhJkbt%!<n-|{'
    b'p8*eJ{g6HRl*!T+Hacw&=pvYk1t}}~w25mnNj%MRtVCq)T~{`jm#Kev4`}};yB(4MLbc??C#I0Y>U`3-T+z1a753-vw!>DaW9D4rT*l*QEl^skOYeB(N1I1!'
    b'7!yY~b9Q3IJQ=l!IgqiH7;#HB6d>Noxn$*Jxj$OlFK>FTV_n<aG@O_bI8eSm@hpZCTWs!EOyX19hjH#fvgU$+-r@@nGm$7hNZ<|Tn~(A3D)BQ+dCRB&AilmR'
    b'3Urv-neq0H9ZzMXk7A+4QbRq>m+@Hnr*bhbnIc~ah<3rt>pm=D=35mBwkgaZxkvHvJ5F%=dg*~clR!e*p>t`5NT}8$Rr37y-DsKC=6Gdf#2z!?kKn2;12<Qn'
    b'S+*0OO+wYIk}y-Vgu3W&MmBi-fP+>1ToX5rEZ@aumaRm}%8-8y;dYY-^->y70@qW2H(!o`7HK^SO;_(|$+1O?mJL`&`0@pH7M;svw}NngEv!arangJ@zKFP6'
    b'K*OtDut|LjL$QtQH<*{gJX+Yava%|UA}B!8f)v|hTR4GId?bLYFL~RG{HGXv5W0T4uf1RaH4WHL=yRrfhAQ=HvJDXS2LM6;-)k7R0RMO;fm{01Yw-PYgVU@3'
    b'BQhiwKGxxp?)NN!>_<SpS-LcAER*h)%WJ0_Z8^WCkd7jq;?bv)UHDvYQWp_q%geflF9P3pzUF8gI5hF^Yl7)Sgw?}et>~kek@`F8TqaycwQb~3L(f#R#4tQg'
    b'l6?`I9<ujbBYK(R;i0iM4~ak=s0RK`Hm~BB70Etnqz!1>$^<Yfsh-_~MZ{p6)_pU&F`-6sMXKzqM|N2ELXY`W@CC)7E04XJ7DdmovhQxddI~g(eH-h3qL%&)'
    b'g+0<g_AiGfzQ`{3gpk;v7GrnUK4D!@=e_=EaxO-^bdnqiff%l-`Y`RD@m3u;vLnO|Hh2TCoVVzZ?Ll9_8G}>Q7?!hczs5zb@j0XMY;+x+f<)?OI*&-2K)XPw'
    b'zf5pXI?bEhs3B<c5=v_2+ao!uWjNY1cz$!~N67@g6e#)bTKanu`-r4H%kN}oeXncwzmMV>q*5rXtOKR3D&(v-GKLl1QJ+QmlX37+Ro;4s(7X<zXJ#Ittz0-B'
    b'`@8VNf@DlGVJ>%WwBA3vYa6x4cG-6*a5_)Wl@<Vr>8S0Xjttj!7UD>1f(sGYFmSoM>_2?!5Q?zuz~-~gmOTBkc&R+#vpjuf9nQD2L9)KZ)UZtu@r;dQ0ip26'
    b'1OwG6y(teKK~tqa=}vl{DIb)L?4o|TZ=n#EHnjkVP5@@}nN1nT`^hf(xJb2_d{^0qZoZ%!J1~v~fvMzv5*5{vV7{D!{w`x?=#%cL&xoYY?C&JG)$G<(a`t(Y'
    b'hw8{A9QI>3{m1l+!*H=E+CL#*smZ5~b=~c=TXD(s3T_w@MOMis@>6>0B{V$vFutSjin;J<R9Ja%?Vb-2o>r9k=GA#71~p4{_a2t#YvyJT(t#tc8A%5P@gzM4'
    b'bW9FDs8<?L+g}u|o227`Q{AOsji^G1Xm<Q|FZQ!-?@0wz4tBF7WL?lr-3=G&DMfyz@Hn4p@FShSzie%~s<>h09lV_V?M06<Li%#t;P<x85?tP(c#<!}rD_bJ'
    b'1c=_2>FE>5K_Yx`RV>4%9(jkX+d?wpe{!#<MphOEt*036WFyyl8<>L-k)wg7l;u&WYd3<OD@+K3p)`gdhc4kyB*JW5ISjO~b)vI$KUy1j1DGBl7kC4a)AMNa'
    b'{5E=Cd7A%&%hOskG{OP=DU!6J7Ij6N&3#Aheso8dzb!xV`t%vK6QaB-@BNr2oc}T?*$P${@{M?kYK=hdwhR*sYu`Ye{Vt_dRDb5Cl{EH14?wrcnh=*<J9as5'
    b'KkOeq(El7kd`vBIZcBbf{8ePaQ0c4n^302TjvJk_Y3M0a*jqYOX}VHWjn}7kAZd3{2g&?#k*CmLmkMb?tMyU{g)Qik|Kv>C*QS-em+I_d#N{f`>V|6{n5RDw'
    b'YsS)mQTnikRaYRvKzHu<sCb-ESC$lv<JQWSwIMwNjV7D1!fb}=MNMuBkVOcV8fVqC7KW)fkh0`9K{#(s6LF<@$v1zvS$_`N2=JpLH1k@4R9@n<)YHFa87`TO'
    b'*yZ281WX~9#c;Ua7uo#L#AuhvrR7H&DT|@Bv}|bha|QORsEa67LF*9XQ|QY+sEA#B4hS2f`YQD_NaK+9=m!4f&?9KrUlz3tQAwPt{oF=<Mi=hKJ`Gw#Dr@mI'
    b'J`!0D9dZ`EMFWwYgb&(kH)oF9)Ik3HKe~ntNAu!+-9{XWW-AT-mSWal;=HON_K`_gl!U<mfOp}6P~NjnGcthqDS<-?-dM^R>5ubGlMQsM{<eVZeTT%&ktX@R'
    b'K$2T@<c8wAA21-v9PBO1$PGM^!>wFl%XFX`z``yqeZj@Ac`3RxR47^eAg9re`733|Z+)Gq#QtcBOIfETOC&k&F%12oWp<Y-&;j9R4(A`O=`3;?+DLoo-Q5W7'
    b'Pto_1<spp-cZZ(Zj<DooWd>klWG0w6Kt_@Z6KJC>_gRm}mQL&o&Ptdy`DLljo+8aoNoI4-pwVLWV^PPCx4|$sEJWQKUzFT6FLKW`zgsnRKnuWO){*3`bXXEv'
    b'U_TFt*1XX3`wq=uArwUc7AK7N%OtPbYm|I6dS3nXVcs^B-HXwd^td67!MB^$8Id^|MyL+bSF1M;wlB^+`k`1&i0n=KoU)tkBH>bS5wNM*nWT`1(5gV`_wnmH'
    b'Kb$ef$9d?a=+AiH8bQN35w+p8cfyRdvhl#>0^lFmxJiUjVxoOxTW!f(qwn~po*{Yj+cz@PCvZr`8xeHF&l+fpV%~FRV;KoOJVJn(UQS?~owcDW*`#~Sm!Cp|'
    b';FWbX^b41-BD%9UZ1tJSZ#?&jD~wPSHowt+cTLiD+=S+tJd}EKu$~#dKG_lR(^JRkskZn+Yc-xqR>cVe+Pwcd-t!th1a0I`*701;Fv}7np06b7eEkDpoobBD'
    b'O^P1d5NCyCHO5aq1?zW~66Tx(u@4tNjLg1&HvEHufMcI_al-zi&~G8r68hscq}Z#%CLDZJY1_pk?X|2w85C_ftqQsHM!P4QIekJb#;(fVUn^RgnWgSb#)S8('
    b'e;uv5!7*=d5~_(4vcDtBbLP2B5DrCjqd{~ORU;)3w^aP-q%2e(&5<URR(hj1MH&2Xnh<3b@J!@m(Xf!|Nhws#)0q+j8-3AMpGxai(<~|%8et{nB~sSU0^bY}'
    b'UCnX|p6Cb;;;?eI&ABujxZWlug3N!YIY+mzQ#93)W*c3m$1cZJEaCY6+ZZ)$E@*m`^AhBm-_lP328)gZ$D(mb`E4WQ$UTghQUgaSVznRo*?UVYa1@<1I0gqC'
    b'wH+L~;%eeVka2las$Ic1JUHs0H{`(GGg4M$MvjNionEOFu<i5cRg<FF9zhV>J<%e!)y-WQll5c!C4}a=B=B_fY&)UbyHPTA7ry8zc@lV1czKeLxXRM3wAX#c'
    b'a0Q}AD8iiL*)>doTNQ@}e9>B4|AcA&OcPj9bHIx5&Ba#~wRL1~jINPqK7m$IzczIbM+v*BQA=L%_9-08pc%0fweq?0P-dr7)A3qwEWm4?19Pa|4dv(ys;&(A'
    b'DN?XeK&4aoFT`n`uk00pxBsXGJ_{?-vea~Lj$Ed)^nyikLWaL>HwUCy)afE8an7dNv3a_srG58B@^WsU&eNtL5XG63ZOy*94#~lO^BE>ZJ^MaV(beslt97HF'
    b'h`k`tdeS1LWnl+*-HeA!xIjKR3Xh7T#gYeTo_#BeW!I|W&_X->P~_R<<}90*Rfr5)oE@+_F#_-$#bx4$2q*Ki!{}4W{Dn+U&a2xtsNnD*;(uo(@>Z-Nh`Xsa'
    b'P1bbLSwegL=zn3J;HmX+-S~bvh`hS)N&M$@<Ah#>J8e{g4Uo&l!{VXJ9Y)Gkf>aY_1j~!FLWXjdk%H$yVgrx%tI%(Ap<F&d`&lQ{r;?N%olYHYs{gRNtsTy$'
    b'45QaCVUl$4!ULsM9~g^Y!8DxiHh)5`Q>B^y8V9NU@a7iBKc*s(SKD(=!8{J}5;)bBBU~M%haTI4WSizn;}29p^|K`CDdB;esmAqF`-lUMV5cOI)Wt9~iB?a1'
    b'zEd*<;sljYJ1%sV3l{G$FPIlfDy|>~0CZ}lu|1)Amb~x6M3*YSIS0RBoNo*2$n7qPe1V7I9glqVEzrA$9UsEYM#S26U%A;fG>J+_$03?S^%iOXRvyxET2Hzq'
    b')uc*rwt*+9DTPOWA&9u;1x^xB3lrx`<DCxxT{Z@?b#5EIz1)DIaQF~s47skh5yEY<oo>vZ{sqS4|7^<YS8>98*Im|#NG4m$xbr;ZEQjt#N^g_=-}Hs@E%fOc'
    b'D;M^Y2?k{=UwPX8EHcuH-zRzTz6&I)a&s3yU{==sW)GNC$;ygiq8q$%)zg=~?KYJ|Ha8wHok;$;IvQp4g^}a?*n&~bUEf}064@Jj04EA&>y_#akKAM#pm}5g'
    b'tIDSv^=4%;8czA>cu+O$*BA{s?kTV{ECfj0;_LnCwXrmk@j9AoxUv90%hXN{bBvV~PHZ5<`L%A>&9mq<-KbL2wd`zQ2dkTi1K!rXPPp7>^ImBf%@X_t{vPZ{'
    b'S_E^`IFJt+GVawFCJf)@uW;UlYVjujSt%BU93YVlpFSCtCJA?q><yon(?YF&3e&41k>Y<x@hlojToLBf_V&<o0I;dEaJk*WLX>Ax#;zk(JBNZ@3+beHXLKlu'
    b'm=R*k%c2NrGk~IpQ!yt=`I5%|)Z4z$kI^)@P*HIi%zO?fVBnj=o=u^m01?{OTEL%mhPaC-3p@34`wbEqE0MKIw}26o<mh?5Vh~QQr!3V~8Zz2y)UG_Kh@KrP'
    b'cn%EzJ-&oPGB-#!oHsmV>&ZN5jIKEcdVsW<xt|L^7FbDz5H_7LY9!@t4WaeMWk}s{WfcQtQRiz4R4|=QrehG*&O3<mW-65#&1t$V6(R&&Lsc?>;%cwf9+{G_'
    b'$L9qG0>%M3J!cuXP4^)fYZs6cFG;>n?-41bpgC7lpikE^ubGfH+>i-suF_Y-*R0JroI?pHig?WmG|W9q6l*(T?h6(Iyd;lpDs0^cF^OQGaUxKK>zcZUZX2b~'
    b'f_H`D!=!Qb5N!=gt&Ms%$h$c4&oZcXkj^4~Fnks4ix++}#LhEDkNKM?NE0#;vTX5am;2evGDnB{yb=mRJpUuEW}X`A$~m}3w~da7rXc38@Duo!x>FS__Up+p'
    b'WO%bk^-p`RfTtQVi=1B%V-(OI2vsN|0|x$O8@SZW^DE$kys$<VlD-P`NJ2}+;kHoIB}1q2mAV_imYCe*a9H<Pri;mYR43J$?S8weJHd`USTFE6Vi9B2|NWfH'
    b'K%LkI^|i^a$YdiPBnWS6>t>FKC6PE`dgLE2j~8L#9E&E%)rh()QkcxD3H^p&<lHxz8QmFy=Q<uAvYWQc4vrGnSH8GQmeOE}{AR%R@DM6?&geBL<OI?g25Bm$'
    b'{V}U4ws7`N`Xj>LcTat5CMljh?%>%a(>P0JR96*7?&XAruAbTMiS|gBUj65|lRy20b}}@F4xrf>kaQS<eGf(bHw~0iR!+9BA<+Y!imc1BJZg)RVBsl^95qUn'
    b'fR*zIo|44=FEo}9s~OpYWGNjHvu$|T<dg#+X3Q{JGH}@oRT|m$*=_Dr3Mv}{vU8H+4B^pW9@LA;)|w+nGAX^8LFGEKP)pQcM|0G6Kqy&=XktqB1Odryr3tSr'
    b'-Yq3;ZwWtdG;dRe$^Lt!_p0l-gi3dpS<&GNeY0tddc92U)ncORDi_vjv1Fl>pe`;)K2J-0%a>o7et@gZeXnRK({5@PUA85fTbR6<(5`$#^bq??U|&l18KK^%'
    b'X0`cXNEyAqM`Tvb%)UuZTyy113YuC9fkr8>>>Pc}d*(E2jmQy&jJ*R<q}QCrb@L-@*&L-hV4UHqmP^%ZCTVA;R~CoA^O1M$|GLUf0mF*cjRNdo$J^x6soI9o'
    b'D<lXB3lr{sAnAZ?M6aV6{bK^LJQ}VUfT7+)>n$cuM#6k(@>qyIgAWtv1JVL~J=M47lntN5lNAyiluM?i?bDGn913{(Ffd}J@NKVjc`|_1p48lNuPFN@nC5@4'
    b'<pnawYD3B-%VCl=keoi5DJ!<{D37lnScdU65F7j_twJ*im=adgPutLMyq{4QZRPpGUVmbnq#RMVP)U|~+Ex&b`sDJHF3R!M+zA|(;#`gPiZI`ACa>S=3>5`('
    b'%v}>~WprwS?uC3?5OfSx4AwY68s6?w=TncYI?7Ai<AtU;urejXMrwT7waYj-$=fibHT7MnxJJwEu+M@r27h^12<Ia!=m1<M$Q`E)9(vd)y~%;FfO?}LW|cmB'
    b'F^tDX&-yzV+E7P@UjpSG(IE7j7+y;wB)a>S@=X-@Iq&BY$=<tMo(W?OR#n;_`N0Y*!(!VCPX%8mDxBaOlL+h0Vmv|9Owy>*`i9wRWI++%o55^w$=wFHhCl*W'
    b'&T3C)aa>fQR$Bvm4_ECC{&R0JYMzW<Snz-{vzw4d^(r9pwU?_kM8JT#)MUp;%jW&AyZYiEbrx8u>~y7J1D#<KityMoCq(m_(;kDUZHNM*)MyL%n~9(12cGcz'
    b'x2JuTeRA@GHw1%t+h<*y<n=!%aRdF?ge2g=OJWqJI2Dqi`M@gFqIZ<dCcz3j!s7vi#!$=k$V5<eV@!F?yB^X%UI~W%gwpLtjQcRLi_i^s+Fj?JCQud^KK1^v'
    b'8dJohy_UTlx3Z}YXc8aFSk^w?lPC-JPZvpMRzSMI{{yKKiF@wpO5(>m#5=`OwNcqUysUADuDL<96a7HM*^$O;>$`DPty0&3)}G?31o<}EJQ<_vw^2(iJXZfr'
    b'GMd-Qxk6z2%?v&Gni)8KXlhnj@nF`chLcRH@!%gp18Zc?VvQX;n(@sOUORGq@2r*^M8(NGe*_AtjB9*Ac19)Qt6e$q<!JE0)5gSrA({oU_rxj{^&dL^ThloQ'
    b'xHdT6JDPLbf81LBL>5s;jj@iTzWFm#I|~5?0boG+sHNKE{h5V)8OnNb4E{H{2x<;0rfq|5k`OFT!{djV_|Nk`tYK|5{=<s(5RXx$-!d`hpB8&$P1ghzATFEb'
    b'gm`?Y8Zxrcd_Vx%hv~Q9$|?JInnHD2{D2e-SKZ*sY#L+}Xk=BuY>z^0w>s+33GC;Gxu)C|P;g1m;dxQWWy?*a#aBX57Cq7sq4jhsQerxIrbC4qjxwcZO(z<='
    b'22$J!bR{()_d!N>r9z8$^CB}@(qSL4n7T_l??_;y4)CdgDi2x&{9>Xi7RLb@Jk4OR_BGS|E&RmDS1;32n9^CKxWxLHDk}6Ru)W!mSY^FN&CqF+u8kgHK;*ef'
    b'hr6y(HdmD0=GPGiM%t;OWb~1~qYZhHy3#rc4b_wSFu>-MSk>OR8YlT8$L?n?bR4_|T0%rL!J6);Tu<cwJdR7s&Mfz`zI%SO92Z)fDr`dwqa<Xf-&bw@Tdke+'
    b'4A2AZk?A1e0++$mTJQ@4=JP>yiI^6QdW=N(Y6JqH(uvg94j?4{cLh&91DSa6X<x=N4)Z;*q4|NZj<9_!R0;7oGbzo9@?Ot8c7fn|k%~b9KxkJjnObCJv$-rx'
    b'RJsM8@IUjx8c#WZ^{wVevHN@*NBbu#Kn#mGd`$V5EonGfm`j!9f0DiLC}13pYDkIfr}Be>B+%g|wg6{I=?{$l7Q*6n?A1iRzQl;1;rSe*0RRH&_jBO64IH~5'
    b'S$;gR!%kpmtz%;wrXSP78juzDsdwV*GUu_%h2V+hs>4XGSH>F^0=?#OQQxw`Kj-ptJ_88g&9>VlE)GaxOUnQgPLvH97rNun$}^&ZK8D6KH3+Qe=F`C#rjgpP'
    b'0KOOlLO7*&;ERcR;>UsmG!r{)<z?)`cD(gv3#Flm3im>h*YBv`nPzJaDRL$=!kKsrVQ7X~vQg=}Q^K}0b|LF@1$!%l+AMle$c*XsfVk0zJ>0q{Wb8uAY}Z|1'
    b';FhSF+pt9}Fa1rND<VhXw}CsTP}cX(J%AU|<bsC_QXJAU!i@~|G<$OupaZA(80cAsSbTwIz#f#dXn$tI#}mr_r+`8HLHc@2hh7U)fQbhO=H}G5pm97J-F{Zc'
    b'k1)h|Qm4!mGJnASGE;+=oJ=fkk;6e%2T*6{L8JboCExY;pTDyJxWLoGJr3<kVx|I1<<JK#x?BH8nFzFVXcL$mRdoJB+MTjG&`;=5Tom=FK$bF)`nT~v3<D&X'
    b'|6aw)zO1N(?`!{LSW`D_w3I@+BXs~b#Z`{RZ^4_1B91_C%XIG~ZZ`heuEMX=IA9|rMp*nGX*2_%hl7vPZ$YRjUWF}X0@2XLB|sA88`L<djZUf#vzd9+9PVE!'
    b'gG{sB&6}&J$9J#F0x)(IO1%{Ma-DqKX@)qsuGoovqrk3-x=rt)wg@@nDE<$14htt#^&xh<<buo8Ra{us{m?US(8J8B@V>k)EK1pF(r9;z<X{lO_?KvL!=Nh>'
    b'uKXg8)HrLETZN;UTaW{P{>X4rnMMk7`{s&@N0Zi>f9*66r~8;5&XBz%Sj5-B7kS?9tRpOklSX%&WZK{rSb7#O!~=0m8=p34ElE^#3w;Oo171d?KD=FCfWS^@'
    b'!M-fOBcIX3h4OyrFbpwg*k4Z-5dck9&_^C`B{>AbTdi3#``_)iE%M!%-b0IU@%Jsx4v-sB@+ahMJ!O7u*5rY60o|d%+02yyGf85;BVL`Br@mtXP3H`izL$dJ'
    b'c2l)nzX@!dD@$bm;HQ{I&3S6jkLP_|Slo0-GNe<$M$z`LrSpTdd?!`(#(94)POE-&a%`5NXZfOnnOtZeU&`IJCA|9l7`uBA<(<@4N3{^Nk_?vfsfZ=fhthjd'
    b'!16!m6^Mv#)H)F}ZLQ!wd>c|8F-uZZMI^>25Igae>T-fnEe2nt+eF(1Tnawsl{rOww%3zagyLG{(l=u6FHhvInN_KGjBmDO=SV0EWpuQF4>Jw%o#RYlzZtWF'
    b'-d%hlT0{4w!G6<A=?R$TXwF^xU*Lpiu7zRZpKh=i{$qCl8b~fb{P-(WlUk@irhD>nbY(i+*g48OnBH|Xwl@yGGuyB~2yTY6lsnGENYbY(RL<fdmBkuO!7O}5'
    b'#UY3(2l>s_8R)e!;0~qp;LN`;Gv2D$YN^|~+{f=p#X&?z`<=?4=Ul_cr=??BEFvE_8L%2?m~f?I&;)ypE!!~YKEh?YAFbGQ`m}L2Gs^-0vxNtobQUY35fLB_'
    b'^<16p-xTMX_bW5O#7IUPJ`a<IjWn~eP8~3hC3~6QdT2gxg#p^5V2;w?mH`0=9_nOUod^cX0JUzqR>83tHKMP;A0Rlaawb`Q=fivSXTLA8O8yDwgH-v5+Ede_'
    b'%u0h3Dhmpia+$YJ3RLU*5-2L|m3cynO5t1@uK3&0qzXZ_Ghmw!A#N3p>2J+AgQXs;KPw&0*)T|9s(KIgOdJ6WN!z8X%M*j4j3WAIYNu8U)c}F(IHRx*!UoR1'
    b'H7e5{SY*RcagaL!JW0t&n#Joop<Bn9!cEvws6<j6Z})9m)_)yi3F%mib-*}q*kO{=A@&l_acF&7K~+f}5mi>)+A;}~<3mTi7_SPZhz8~1V5JGjTZ&`)%Wo7X'
    b'qbns7JH3I%|D&;Ezi4+O^mH$6#BD=6i|vnZ8=C3ZA-Z5S#qn{qt(_pEoE#XEg8$POHw*{?Srxl0ODRX-APW%Lkrs;4*5o5>vB^qPY2azzcuom@OcAL`LWuIJ'
    b'pK(GE6&bzVvxpxd{4&iU0>bxG;xvUYI!`^GpQd)HP!o1TR+O&mtVEJ`C;WUn!>BM80mbAtqrYE70prb2xmI%he@!J`$W!5wT{i^cpClJk6<>5g9ZITHQ{eIs'
    b'k@x&y>EG-q8Jv*;^x0vaJpB9;U{~c$-*}o*G-}`pKi*eTnpp7sM<vFH)NRFc+`1M4EvxMdD6fM3F~K<CCLD!3p@A8D8qnFmetm}#5paQ(Hw@9mu?ek!@Eak_'
    b'jDy-N97DTmRK*@8LoYAOpN`Woe0E|4C+G9&4IAm7gaf13eS`1KMwR@m9}^4OohtSkD;ae2_7RewWGZ%ME*$AlFISVz@(U1{=Gzv*Qga~fcwXc_fylQOQ3O|r'
    b'>nw07@jyihZ_hrEuowkH*bf-Qv6JB*kFafc-<Mo0d0Mv&Tk&N=q)iw1`gG7V6a7XbtgcSpb0Qd#`6Y?Z`lE1=f+!ml=>ZyB^<A<>?N(nh?(-3C2yGh(vdaIf'
    b'jb6=89LXUSO!wSe#O0;0{XTTOIY1bS7EDa39nw+&q82ELk35k;jrn2-7Q5%s+gk}S^i0ab$dI)d;)axZeQNdW_t0o*J|tBMJ`T5#aP>R~;+Bd%s0APVJw&vQ'
    b'%Lq?8dGuQc!;F@9M&(SEB3AOj1C6OeID%)wvBhVj5|$Abu@T(x`QwS<c5l6GfMJnlmAWt3ZTfZ}Ie*$KOe%gxQu!7bxsm0u&ek6`Qj^S~<xy&)lOi`HM{Wqk'
    b'U?MDevfLm-1R;oY{=mpZN^x%2t~%tGfc!U^Y|zmdt)h9zG?j$oPj32_n;l{w`#$6CNZAl1hYrq7qBKO2=p3n<VV|_ON`<*Gd6-B5ojX{AN*n0wQxCQa6b9<Z'
    b'FPSSg&o3$_NP@%NZIbr%;v*s*#;si-_a^K0#~3cA%tS)bw0gGSX2lXNb60K=PxTuA4OWer=Tw_)!NcK%?a?wY=86-+Vws~i*)u7gh4f_(1tESiGL0N-mnVKG'
    b'mNUg@@tzz}H4H104M;z|+dT8PCQcHP>Z>oK%Kob#gtV%$13b2HiM-jnh7c6!@vNu3{zbu@i7PhYpLyzinxir2U!A~KNu2tDk4F#!Lnxw2|6{YkVPqh`oDtNv'
    b'^6%+80S`vDWPxa!Q_97Tb;iP4kcod}i6&IV3XKl8Xs{m;+_&uO3B*Q*{)kO$c9fsocBKc28V47!N1O}=wJ=43<UZTE0oO%r=KmeL&!(aMWmcb>MKfPdg{w<%'
    b'^1c;h*R+RpZ8ATxXG@fT-?{T@R+B1bt)a)E{+{YALZEk}Li62u6xIs(18XJg{$0uxTPs+@ocJ!;Fqubj-;ck>N6uTn^34q*JH`yzK5ZnQg0h$e+++)jig*Z*'
    b'aw-y?`w@yS?$3Fr-C4_F{1envfu!AYXWVA^F72W{dmO8c-!R5%4{Dz3bEpaY;Zq_oL_~8UeVWSK)>a0an@hyntv9ZOa=7VcP)V`Qz_#^Y&iJf{7%)ELb0zo9'
    b'P7(o!#g;!MYEO9RM?hmF;n!=9(Pq<#@M5GFMMfIVIo&pr^eM)$?zzD}NUXW*#Ju>~ddsJ>*_Bga>;=obj)(O-u3JrtD*j6+;*w9Nyk|5t1_GP04LgXkfGJib'
    b'G-+{VNK@bBJYS2*7Q4;Yw&rXvN3;9gsvhF6h~~WP>d=9voDDG=b&bB94s+_bd&35bKVgwvOfrhzvBdnSZ?2V(8Q)9osAt~`dFe!sXH3s93sPlwTNG1o74QWl'
    b'mIMbv5LoVWBr<nVdX-_6p`wr)P*U73snTzvBlC9xpTdKhIo(C&?gcL2q<?rPBbZ*Mr8nJ}**B?!<MV{7M1DAIkIjDLW+*rr&=H*Rnt^KbTPxd~X-6#}8z0D0'
    b'qAjwZ3=YfiiQb+!ka{{YWLy6x?#P|3XcJt%okizco8q&fzGr8EXUK81LDgN&^M6a|#zCZX-s^R?IpXT|+#y@785eg$<N;aHN_>ij86Pf=_yYB}qf=1DW9krn'
    b'e1F`^TMMsJEy&5{j$@_Q(>SXcNncX)@|fuQMFoo~^|yIdkx8Xh>gz^1q9E94lOhpN9+U8pyxsJ`ISYUpo92JR=USwex-xR*SE}xTQl<@J&McxsBK^6d9XghN'
    b'LN}3Ns}1QJ`xexQjMIBb#iW-_PEyeItdlj4`aWeMj;JKh@VEJW&(rw5nF}?V@7LJVNn_H|&&#M&vmVe?z|{ICY{RDR1+-v)-GNx0ImjSDl@yx@p8itR$G%b4'
    b'<uSV;-m+)MS=B;+l2V@tgLpP`4Hea-O#3gi{^2Zj+6$Ls1S9TAxDA3g#eGxUs>CCJAg-+h)6L#rLJO2ID^Yu&FbZfI!17e*ffT~VJXU#m{w4F)oPcC1?|CvZ'
    b'Zzd>=#KKKveK!#D-b(;p1b+)@%z#4N?eN>_e!Z3ekb`FWX*!Sl9isyk5I`EQGSANslb~{vl;BQWOwTQVq+S+RsHa~#`PX=Fm3MXw(s21%*bK1%B<Mb&1TTbl'
    b'Y1+z{AL$0IPCpM{bMW{W@4$PC4|))Uh9R8uw1Uv0;WiHR$g}nd6n;t}LrDE(g!AN3DW$^km~|Bl-J;HD*`i=3=v_jt)mYG{Z$HPm4LdIe54&2~3D}`%N$d(n'
    b't&WuRh(}{;viBj~!gU*FJf^}49UPM4{}{oqpC~-8E<z0mGn=UZsGw14K{6zBwS+Z@$Vch`$(2tbf5i9=8lyt+y5`0q5#RWV|9e8#ORvL5h9Zi%Ri>n@H3_0w'
    b'oDlH*zv)hp9K>1VU<C_gN;-GZm+JqTY#&KD#%*H@{F|4EhG(yu3$of&qdz&NUt-|>$_g;286LoMB(V-|Zv3kuCp7ql&$uA^h8PFzmS%KEghH3tq!aRyKYmyJ'
    b'=fM`#ZUH|j_25O@&$kV1P<85bYGtPyd_p$ysEus@45@~l7^{(ZK$U&(+?n>p>rAs~uGfGt06l2575<)`yCvA9?5zfap}}&!pLtFJ8sYVjqMjWrtgKl-om0|_'
    b'sawKK+)5j6)<BW)-Zc%BFx5O+-^=D9fU-WwU}I`8kW!40<;cF3BamFDM^Oydwic2iCFq)7!%2O}Hkq1a_ZX7^bsQ`v`2(5)MjlR^h}*qu3!;h6(`o~*F5hpR'
    b')&BxK@WOk<0oE*w#e>KlH4a=zCuGR)uNVWd{tl~$C%OPzw{qxH69ZXQC%2F89vNvZY9@E8m+~{p7}x1mr4`m+cM!{Jz7HHx2$?pt2T)&sUfWtn#53*jWn_xj'
    b'W3IipKxI>No04EQ-afrm?nb@_1W+_@IfgxQbpW0}ijhI$iD21C_$(mK=1>bzMWUTM7&JQL6eK*{g!?0DPr&*%wy7uP`;Fuv+?>@X9O)@=rccY7O;kpEz;gM;'
    b'xs56Qnd)OEs!G;jN(0$HeImKN7k`5icRO{o4(3T#rsoX_9+pT4qw9G?-IDJV5@5ysrk!X~<tUi^G5)A0at|hf_=*mZZyP6&mImEwepO>nel(-OmmSu|8TRUi'
    b'Oo2(ml8Ru!HA=7gJ6P-Ur5q~wZE!GXVz@obRchovCu64#@XxsmA2^ekN8SYHN^T8y5g&A_+>8l7!wbk`&H!+fOsYkY_(1QEi?(kn(&8jGwAdLv*qig7mZQom'
    b'?pC@>`3+71nLt;5LmT;L>RTdM9qB>O>gA`y`1+Gew!<&H){Xzf+*5aR0E1}N+6(sQ^ZP5a>F;tq7cgLpfH3A_9QdL1<-qW?B&Ac^p3@Lv5I-pLnoYx5>MvSl'
    b'o$^^T;Io@#>L%8qPf3Q5yc4c$Tm3Q~bxX>n0yd|L$JR79yO3|6qoCwi6tHuU(k=HgoHL*I`O1cSLrI=#_uZGCi8IpTl{y`5UIQsU2ROwZgU~F?Mzy|8I}BV%'
    b'S$T7k?LyRNQ8QrBlqA!+GtUx85YwqmY*k;V*QG(XwC1*cgR*iF>x+QhdR~Ox9vqQOLOb5sIckZgR(!~+BoqC<OvT^Wo{y|Z@XOvo!fIcEJnw(*&;y|CVFK>8'
    b'-zsHW&$ty#HX+weoY9*nFWoxBkC8g+1PD0hPf1m(9U}rOj<2)P-%=QA;R~Cy@at|pz6@}4wla6c=hkYzlzof?<b3zI!zCj@9~yfT{oIeK%%&YyzkAv+;axzq'
    b'qR+Uxge5LV7Nr(D8TV12u80dX1h%fv!p2I}DMQ;!VJpo$&j`^plbsl;0?v*D?lyyYZF~MVg>a(i|A)@4?1I%WBc{h*)Ue@*%paT~9miUclEOmzNW8lpV7}2i'
    b'QOV1=a2#hMcB2dgp>5XSv3YrsSqxXTLF-^w1cUF850yO#GXXj@ke2oqAX;T-9HAdZAdV{DptcGV=-MLhcbi%U)3~Oe6|ET%Q#wOyJ=wVV+>oLd@1C6Ek$W{P'
    b'J5DLZem^m)0DTcPbo8`(kmMCt1B9egot&Iv4pwCPzi%;gK1=4I7QC$Bto;)3^$b7I5m_7Li{BO&nHyDXiKucHmqm`iS!bNb>niye`WG<)fOaZR@&ko6kxW_9'
    b'vFGZ4I#YC<i>36ogy=p28P8<-!N6u|q<7l3f_k06+6~B0gx#zEKpW^LLv8lc$x+FFC%yhCsJ-~4Cy*T8i<VMD)&$-`$d~VLCCp8LuKQcaBzH3f5^AlOmNXE5'
    b'OB7{$M5k0RjB7UkaxM|tB{l`EZX<W$cZFcA0737P|GV5SLP~;`!!#c@A)<haxc@5ennCHY;3rcHvsRzn*<RasC9z^e@w6Mt<GbQa&)H2FA(AtQo~xviR1wb;'
    b'hx>KeKg-zKAB1h)9!R&O8~hslk%LH7LRyiR?lCHNK%Ut!E`s80etve_zBa2iWV+IMF8Z0N;ph~#qG+v?bqSqt;3+3pug__$c5&$$P)_%-S<<<F2&yU?LZfD!'
    b'+kGER{PM@QwN#QzcwG5V&VsPa)yfd*Um)Jq1ArK3<@Jf}mA%p0^kDt7O*K6M9`IbOLneKC;Owqxl4<AsgEW8(9K>tyg4K)+H0KG2kRK=~5#mfuQmCOfohl_}'
    b'++xJAe-1@fSBvg|h>{J!H1c8Nu5OOdn2bvNU{06X_aDTV5^WFuY1f`bMh=;Zjie@OEoKg4q~V~^0N<f4<?qxx0pl9v*iLceWIy!l`3iM0Kpt4V1Z<-$32j)y'
    b'e`V*KT8bpOZb-zdtiwYeWPKGD-LRxw+-@Kpn-jkI3+6va3z%>|Ns9Tx`?MBmKS2#+gP8QbrNTNQGS^0%NT13%#MX(uaBVFwPM%Ck<IA5`?l$z`vS+hq_Bx9y'
    b'?;v?M;qBXiI_dgpgfno^ov}%j^Q|UA`ihb@5=8{mz)~9{?#xl+HU{|zei1U_q~!9@W!q&PN3gbzYu|LYxujd2#UErQY`H@gp7L#)F{qb7cu%F`4<=e_XuW&o'
    b'({=~{BQR{=O3{WBs9jX8d$1Ts%zZz7)+;tHSsW8dZz(0Y&WzWgK-INb87nsfr^%=osV*V&wCG5f>Ezb;Oc1p1>r4%QAe2QT=F^`f{V&Ukb`?OJj4G^Bc{<m*'
    b'r~#Z~U*4$cfdzj$+F|0O0j3;iC2u@+a@|xD%?jpM_d`N*!#t1$bdWKdJAu`vAFy{MM~_wNf7A!UmwddD3A~A>Oo8+Mh@sU@Idov>`k74jPRd`#Ep8KDMHx&u'
    b'Om;;jo7%MLIQ&abs@;rL4O*j+M``BhDl7>IRIWH*0Bp)vEX?VJ<jJzU#oi7fo#rxcr1ZCxfeea5nP)o3ceM9rD~rq|0!Po+h>Ug-t0d&2xoMvM0(4X5SV0n8'
    b'(}pZcBXG_!u0v>IRoc1SlkmT^YtK4lY^>+?kY*p^E*P4z5OeH|(|VGF$bn1=-@Tfb*v})d_DgvNJ4Jsqd5B3{Qx6=hzgK~mA7+Fh4WZlNxR=EXUFN4MD)|#3'
    b'3E03GjUYadLDgEN`AkqwY@<UcJ|6lmn$0#{R)+!&rlRykd)yIfLTKp1;ChN&4RJj=F@We0l*<+!7jE9uWrqz2!>eQ(7!R*G$AKjEok|31cRb9q_<u5QkBv&T'
    b'AyPt->v*|eUm=44g0G5eO^*Z%8=!q_ati~;3N`Bvl0A-ItU~8Y=nd$k7#BZnE{#<f|H4VAprN#*+faayCp@IK%4^Ho{7)73>&fQVSt2QsD5Ug)Js}h+<B9#='
    b'E1gB-`N%lT>@KNukzLSP9}s&Hl)S1h6A1#;x67MU8LHWiw@cck#)SQ(apfF&@}<jK&E91{kI!`<V~esMQbL;8y{B+Js0arC_*}+_l@SbSw9o@3y`$b+we~C9'
    b'z1R};_Kg!H$drFg^FtSJ`MYI*X^MxuqLchR>>C}B+G-lEDpD_zVAkBhMek*{zI@!dg%m$U4JivYI`(ar(34x|Ss1_*NN;0sbX>hU<S1Lr8XgG0c^yw$1>!RL'
    b'ft0R4s4cvoZbWl=T%$YB*0HI1_z=?M6)$UYN+d>Ina9C}S4o2CC%COq;K`|ck=kVQnvXKC&7>9_bORw*AcEr84Ua}vIE{z7M97)kH;d+<wePHY1)d5QDe{Yz'
    b'v<j3<ag6}KAmUb*AsBUT)Xu;GoxADK1S~O2_~2wXM-y`1JK=yeq%#{r8jQ9{f$AE-3?iec;WH00pT#eDA&g~?0u0l$DmH(6GI_N|s%Z?w8Wo9LW%;FpMx-GB'
    b'<ROMg-^NtT!s2eC4yDffVHdE<|JGx_nG8ZAMnXu~;LVJdipFYa8hDKu7DBI!aSiKBGor;;7bJ^i$`avs1VwV#LpDveRz6v#!D>=j6%bJfShY^`;=3I-B*b5*'
    b'MiCH?Po9a**{`_qUvR`XYC4MaQ$Ov1Qwx^(UXBs;uJfqt1-gg_1_N2XA#)#(pjS5NI!isU2jnabDDt#jb#O#y#%+F!9<z_#FI^(gC>(|dL>fj{pT#To_V+of'
    b'`xlOFOsLgk?+u3ZxXTrs^8bPeZ7G4ZQCj*sAZsdfy?V*P-g?J24dj@ed~cJr#)C>Qn(5M<GlPY=h+2-i-wj{5dpe4bwqz!|tZvR6(%ICsi`S%xz$ZCDr4u-T'
    b'_GxR4lBw<{y&1>^`%HOBbatY;6J_!dnAbn!RbP$+YU5M7ou#htQrB>aA;Kt(21yC2q(>8`OY~B}mos@%KbT`|6<>hBbvy1Rb)158odw2Yk?QsPkJ(jG8gX43'
    b';8{*AfRopTrbpMW(*F|_m<%Na7dm!%Dh$<$#LfgSP%86P+wKMDm0oXyUAR<>+U1H@|L=5I<#iqgTG@rff3RF_z#b62W{7y9A=80hAG7U8Gj-I1)Cr`eoZaI`'
    b'E5V{C`pH!X+-N5&PB`#AzM+d)j*fhG43c)bf8Z8;VITOPupZtR%jkyfM_7=QyshXe|CYqA>3=Q!3eh#QUmJ3*6e#36>s#xeLIcK{qmBEzY!|FFW)2-f`e);e'
    b'-*DaLD8?t!OJA@RI7PRMB?`iH2<a^XWTef#R_If(yx#K<IwtNj!?D1R|8^FZ3jJb8${42b#}BheM+kO%tbKhY2bboqCGR{3Y|if(g{VxRM%zh*hGKDA`DTc)'
    b'3Wf}gH{FfpIJiTBCXT`QNJ(4X2=v>paD}%0sp|QpwhA*7&JSk!&05)<#599woYpPPkLBCkWcSu~H==2!>14<(!v(2XLM<=SsT?pX11T!P5DRtgYkdR*e6k&S'
    b'$Wch}X@B4f?(i9nKMglC?oc=_EGVoM5V6*r(3gP=Pm{9hFb%lK=}yYR%@wv*AFUV=+>G2q={c6LqH0`wdnaSeLnQ~m+z41KTj_95aU&x?%R|-2(_34r1KBaS'
    b'X2vrS85)RhJ};3127eMRBH8>;Wbfxn9!nS`xYIWcsC?`VY}MOZB|WXO7@lSGJN~hMz#J8!1E!T}ow?d&lzI8Z+EG0(@)W;CpHXthU>MrpyhScFZ34_yv;GV3'
    b'kjw-%k0g$9GiP@H!$9Z=cd9AKHw?{i37Q^95v5NKU!#gswhUQ4{rG00VarXvVF+kpp;3Q@4w0W=o(=NmRqy;dTE_;O9y9<4nscHDD0Q^4kVM)j)k&E6+NxQ%'
    b'5KF3#nt@;&JYwfOD!0j`=@VA%>RHc2qU0m_Pgm*7C~l;J5O-o7@Y_4OP+<=tF=;OP<^rk2-E^e8^BL$CRA~4<xU%=erk@!qdhxn%Gf=2MCC<?>hU8)3%&WGM'
    b'*-B5KE2Z!q+){=4WdmdPAAU4QaQIFRCWDUanOq|yiqV?Rl`iDxR0!x?sJ~xW??=XmZeULW{LK3SJAcz3pM7Yz?@^;W)B$_KY4!7oiGJhd7_$`px*mEGa_8n;'
    b'6Ta$YkRJSG5~*Wkhj@ZvLaia1%7SNUmkB0l&gnllhM>h6R<O$tW;T@%M`7*_79CJoVLSqYB#+hvtWw&Ib>aqZgE5M-Mfla`KZ*Ktgh=fUr34*27nL1CP!C_e'
    b'xcTD}pER`U!QHKzIFb^>GsR@E6(o)0{P1C%db4BK7!}KdR^H_s;XtWIz?tM%zGu@OIU;HRT=)bf7dq?RXzWgEqxxt9Nos8}voNvy&K*0V@qmhvibnJI2ejYF'
    b'yQ(^?O_={2l4(_#9OSDhKk|-0a9Srv@5<P6k-Zah7n|)y0fo}DlL+DcS1BuMzjwr4ui?ZG60+F*k5{zd;r}J2zX`JsdmvfAZXNWyBfb{2#Up^Y<IM&@Bwk+f'
    b'UE<Xgj$y#Q`+xpRa$_2C$Ku}K^E}I<<)BI`61x)+(lY+MFTz&%|9uv>BtC=WMC2PyghE2*g+K-TkvS`8mA_{*JisoC#SwwJ^tZdkrLwUCiwas}c)Z@c#y)ku'
    b'#RI1A-n3K*jO=qJHI8@RvJhiU|M*I}ES#GYY4qQM#+wX)-PTBDij|m@HMQigJnvR=NGs^Rkq-Z-1aI5lxl>vpXM;zg@l4jl+m&kbDBa)UB7z2Isb00u8}~u$'
    b'v@{sWkKVK6_5~K~e}O0-hz|aDmgSE=`<i{-&xujN^JpvD<yL85o%=o*7n8B>YcxrOttWncd#JB|G_-9yVn<Lb0J%3E8Ei$Te^U{T<~d(Xi0<Xz3;7$pcTd2p'
    b'`Gr;KnL%37xkM#_FOeMf&i-)sRfB)-MN!0JP?^W-V36V{m>~4EL%S|a*2U_p+?LGP2(u4?kxdyMi14$sFHbyAWz7c?l+KipA))nc`t!8{_O7v@{3TXRFL}MF'
    b'q1sr79#*-$niZ>&aN(ZKocCO>x!`P@En*Wo*7Qzo2ZDORM9pxoUC~X}6^M(lNe0e~OGy#1zs;ItDO=QXMw2+QuZ9z(GJm1vWW*E#D3mCe;wSQ%`puI2F3j}N'
    b'qy?^`foq@hL`xl=Xh#ZN)^iFAyoD0=lf7u^ugeybnMwW9p0b4Ru-QIRP@=)(E+ntNBOVFpZrl+G2&k!`6fiJGcKPw+KC>~!u4GNI_5?ktp!{)QA0RBITnY|S'
    b'T6#Ps_sZdwZ*#kRq<e9o^siWD#w7YBG0G!d#$8MoBtcese1~2Ntu<h<hqD3}bLlM|+11$##+z_2$5l)aagcaFx7EpiZhV7W(+%n~klmNfc^zCqkz!>-oQka@'
    b'H--Jet8n4R>Y6Q0x(of`l+x#HOVhAgZ{}&PPz#*IpDa&10oZOQu(JjWk&;rG7ceB5oPq@lhRDdCW|IP25QdRA6F(aVlbuBK?sJ-K1s)JT_7mjC<izNhs9U%G'
    b'=NC)4M09;Q&QlY!k;m7cMEjR*k#+`?2ptN=xZYmXiP`ZV1bElV-Q!K8@0zh2S41{FLUl;E;RzMbb@7zAlY9Y=JG>J4)OR|%S-S}3-o{+XiR99@n`#bVE-!Do'
    b'Q0%HUG4<WDxbQ&eKn73lVZ3Xo23QL(mCiw{-`vbXUgJn00-LlcV6%d>F|D{AwCsB!2z#8IqwLuEZWpEHsDDgv&L=I&{UHgw6#224JRsq|FQ=t6g4now@5*Ub'
    b'15pG9XEmOQXjSNvWKlbp=lt(rGxjgjnI9JvKM>WUIi%t&GKO0Mwri=8r0Ee_F+o<X$jBd}KjorFNpFFM?P*h;(iE%|wjUppY1a@HEZfB)mz`*xyPJuCC-JJg'
    b'bpUs4bo4$&Dpc2Zr)ZxFc94P&tE44&oS}Ds1bG?wg>-(vpaD{QzF!Dz3D!jFaPEb9cj6c+g@3Msk*O{>o{BjqOx&ReNSZ`rflRLx;_h&ODg95$gM5uGV3&6A'
    b'rSJFoJyyfGzjIFY2PrALA189<{sz|{GiKDW#S;4U5t;B*A89Er8Xh7S81fb7@^G^qTs=ETEM`I<Nd5Z8|8=8?W;%<{<KCzXtc*J3u^*mCV@!lZz-YSn>d22u'
    b'<|zbR17^^|R9Nx}fkzuP3Dg?}WW<4fNP2E8GGN;iWCj0tj*vU^02g~$12mde1<c>eE8LVDiz|^*JGUgtB5UzS9~F_@*lmN_ZFpAxn#ZZAhaPhcZQ1c)shXCL'
    b'A%A=DaUpyv<o&ETg4=AETzZ%<Z`sUJ{q#XGNLe>eYW_CZ6oFrQ<z{PYV7PhjhyW}_Own_ok0q=T9N;D#jbP!K1WFRN<|j^*i7|<gT_!Vyf8&i|E3bBo&-uqO'
    b'M8)B|A?EcaaE!8*{>R=t*&Zr7Zh**E#itRjGI{1>1dZQI?iBwQ)w^Jfhh^x(p$hCT@*}z3vaMX9&`Aw~YJ2MqAhA5v`-GXv>$5q72r;r#k~a(9ZVf?@9tH%3'
    b'VorkP_-YOD<NpNR`MB2;?gD`6K5k<Y%obQc-;`_b7P-r8YW9W>+kD`ov1qalZYv2|mmNSF0s{!seOv-HR~ip*FcYBeInCype6hep3_UXdKGJ*AKfv9LDk+$?'
    b'0iO@7^<g}lff@1=iK)aw9O3<1t1s{f?@%gP)EP2ls`<S}p!Y=QHjkg0ty7FH#n9)YP!QLQ6(6SMTh9r5sDri+zW07F&VEqC|IQokwUcTy3MISD|KnTG99ftf'
    b'@iO|zr@fdzrQs2tYveShsh;p!G26O+yriB4i<ZGlF)P5hz}X;SZP*eU0W+~pO&=L{)Y|)VxR+^jNPyBdwbz*;^jBa`IfC|LsQE+~K){svlKtuT)@CyBMWLq+'
    b'EEzm8t-;YBa0wGUkD!Zz<)RqOTE@IU;~o9{6#f2aDdEu)*;-1tuy%Mpk6IFeH6I{}wD)06FJW$h3v#rvVlvcdzkgdo;qPC#+0%8w)(LlxGtiM4Rem}>l8us_'
    b'r1UPCNmHBR;C6~x&Hf}twJqgi*cUH^EiqpjtiWzB&*};7%Uk$h_0qV2jjoZGlG2Aqp!gWCbbafKm%R)>{}9)NHEyR+6m;9AQ$w}#R3IAvF~=N>t0$rJdCw|L'
    b'x0sm?(ALhXuatn|o^%Dfs5vObEy6vB9ij0r)gMV;dz!DSl#q%aeqn*&Ow3RN1!8IR8T%eHI96l!0lq>&uOf&rVOlr9{w*0rY8kQ8?*64C^)-I4JusOaUvfbm'
    b'd6=e?Q?R3Vs<g#W+0I}SSX6v<G2uQZX6=>tSl@W>f}oBh`{EKm7T_)eud9Kp#ZI=|`(ovQ)oo^dm=Pp?K^m+E4ppN*%V12PDGBdz^#koZ!3|JMlAmsL&XpWz'
    b'N}57SgSJ=^Pq)}g^$Qsl^9qDhKp+V6Qr$r4YA8|XZZf~p{^#GLXuW67T8@UULP}moH>hTTh{&)&w=IqcWXE8KN3R){5njBxy<VAiA$A8jeHEHS;$wd2Y9~r^'
    b'-M>%HJ)Wow&@P=Ss0c`UU75u2gf4tpO|2Z1t&3V;4K?T-bga@wFG2zGh<Pa2u(4T_d@z@q38ZNY3``AKY1Q_Krb+#yO`>EjPretzmGWerJ3mlodx)d!aZv6y'
    b'7Xdhu^1Vf5371h9qfK_jwJZPHee^Fy5fxY5KpRyyVJvD)s<-}M>sMu?e_`^Tj%5iKcMrfTWQXmP=HduK27znFi}h1Cm|aqXmD%(eMXFh%C)=wj8_C1EOTdPI'
    b'AHu8{WoaG<JhKJIDvu;100GCHgRVYI9hsPzH$D~qUgul1tiVYcWodUob`;x~nez#oie8BVAJ*%+Ct|bAMlq&`I~GEQ`I$tQ-*nvR->?t-7=wSC4jUI1;qToe'
    b'-KWe>mn)Ta<Pf_SX+!wJef4!u*h4k{HwdUV4O+kc*1&P{^+<PeY=7_=KbWM)%P>C6u-Ez98h&7N?Urturgfl^y~)Xqog_F3XT1`myY=9(Dnn!Yh@I0!6vK2@'
    b'P{N8kv#Qq2<Gn#Gw^FN&DrAxzW<11*iE_L#<mt2=PJfhb3;g>ub1^H^rjgmtU)Cy1E!&<YeMCdsaeK<k=m2v!k-_3VC4}Ru$b9rKawHA7G_%*+>!cD1^r<?q'
    b'50z|10@Ex|T@5_&qeuYPgec!C=)aS7Qv*jLfhrm6_t)3>$v3$lz?O?L0}YxQrta};QTKMS`P3|xpQcw~-92{W>nZ%L)}kPoP$=@c_kg!#o3v=5D7aT0tCDmC'
    b'LvT@KPK5wU26@}ff}7(Sg?OSaB1E~@fCp*cOI;bW31!m}GIIIPuNB6X3UFvzHjYzN1-n(iBDX-hNJ7-6;9`bGR?wn=fBEa-mkSb}){3)ekNeP&TKk|Q89Bmd'
    b'ZJaM5^>-uWsFZ-(m_x)36WRDOL7#a%VdI>_>?5tl#~1=OlL<uEaiC>?OC2a)P3aRoz!oiv;}wDurkmqsKkE74Fy`9Rk?d?eTlZHLm}H=peyu&)HojuI=&`|J'
    b'7i`5ED5%!Di6vM20|Z={5ZqTpE3NpLDYJ}61>)Q)58U{(+0h?wNt^8W`{UL!qs5_)Xs?2FO@m7#OiStOWK8_$F&e(&S5Vb3D^X%apkB72clX9aGS2cLF6m4h'
    b'QvjjXI^+!xl!iql|4;IGXm)lrL)rc!R1t5`zqNn7uz0E#vNS<j9@sviF1tJ^PK^dm9}fOTT&Y*0QAo~D=~+A^P#H9_l-qDtvU`)b6MYAcgDOFNK@G<Jk<Ytf'
    b'PxBwN9s9LpmR6gN3C;ijqBonP4L?~(dPIw)K5>RLJK~%Wba9EU(U$S%9<w+6#Lh=x0qzaYRM7$LIQLGZfjF)UctHG{Luwa(bXPR<yZUTGVB`bY+A1K;wG7+_'
    b'q&DbZQ30*jD6){JwfGhTnDCdaetX)+kU2*0&5LBa<x!e~;=6vCF7y*-JETY_$^*v(M=+<m2$X>gtsflCoardRfRW>UfAuyDmi%rIjL~)_a(tx{e=&Gkt3mTK'
    b'*pj6iQ(%I4_^{{ers<c$h{CQLsmtqytz`DT)4tH<UF{cWI;cmBbfPIig}$R}!zDc=-uXHX{A7bG-ML%nX-y`8BG=O*J;yExM36VIyL!3q(#ga=rXz2&p2CSk'
    b'x>dr=G4yiU0>&yw*;}ulY)rQ2FxA?vifNBS_wRj2;TdM>J4;3~clmQ^n*n_M`>TRMMKsL`-5DjN`t(EoGtsm(yqnGeG%E~unpS&I#8gzCRvri8OFKe|dotZL'
    b'caOc-5*IjCw!xleD(P1k;Av~ff<h(6lIMXYbdRmubi{gCBrLyRC-M$gjP_31;#G^PT&;!o^ps@OHJ)H{L-_wo4<i>_E+<}YlELM~=~7QM%mR8>(1QJCTqDC+'
    b'`myG#eK(=#eD>JXzM1<zgX-dKj2aH6!al+Q^rVay4fP(rYAF*ZJABDcFC8rwG+1n!Mr_mILIXD2m0Bp}{6{8V9cQ5!OJ#CUy^EU9CenJQ%u@ld8~@;c3<#DV'
    b'bK$Rd<b&V{cE2mepb8UzB<cLdZSDZ_#Lkoj6i;78X}4Yj=ivmm0<qE6IRkV{Iv0f!O7wk6Corc?q$|ApTn?7Jm-iZf*1sT%h0`K8-y908POUl|h8<Q6zxt))'
    b'LsJvy@h1}y5ivBFuLXv1Zx$|}9ztd69Ppw6@42nBc?ip8q1k`zue}MKV^3BBEG4}`^C%}em%&-#X<IPP<J^w0dsWzrXl9cLi|;p4!VPe8F)>DVW2E*+>23ob'
    b'JCBmS-m)#>bQ$Q<=i-G`zk+>=Zz{b<ho2A<kV$1yQbUhtcQ=}p9=lqe4en~k;dEDf81tw+Mu@0E>*CvgxHr)ct(i~S+IvPs1?``rESU*ZKI%}$^-fMiP{6p)'
    b'M|CJMG;!5g6xH9V5B_~%bs#@Xj0`kPj*uOH2lvneE|9wdr==BlSmr<nUO+*k^SZdvfQ*|g+f$Xm*Dzs<ja&qs+%_<9n>te5xs)4jtqv5nyO-ZaM#=;O^ICX0'
    b'2`9i}p;1=n%VU>}(t8Ar4M}Le3<fu4Y_|XayF!oc%3W!<HRyk7yFE#ic1T|IUZ^Usl<-hY0i=Kv6Ev}G{fRpoO15u|JvZJ0I?$_IU%1BG1Jv=_5-p?=8aZj2'
    b'7UyC};8J56p)uY`ow9^+!Hi<TX8bXi%YWJ~9@6tu;f$u=FN>?~?O=9A(--rZlVP)3`G3I1{P{|~-3tktsDHd~FMwvJ4|KFCZvqy>Qz8!B%<B2oF4P#<R8rJw'
    b'jYjB%`!B>p{;2j91_Mm^6K*LRMVjcP05>RUm3y!&EV2ETTE4~X@#>U1AW}fTJdSkP?~BF8#`lOYpVsKAf2C?u#pWuPwz~>#>D%(@D<XPYV<#6*Iu9sr=7CRs'
    b'LI1Hz&e~sVQ4JeJ_vPz~k!d3_ZP`|Q=$`<^q!CQ0G%2dkiZ9i~l%DXnsKRd@lD=F&uas-<Nr1ZECM80_hW}y)9A|HeZ+U|AUC|+ZkRNH8+bk$8`Mv=7L>pR&'
    b'$UKyHr{Uq0<>y);v9dwXaWqr(LZk&SusGws(d_#{m*2KFl=JYJRa<cU40J?Ee$&LL^AwW09Y?wuUj3Fv>u?NQrW&g>Cbr?U`?G;U?MWORCKFoCq2&(@ANUqP'
    b'&+v?*$(JSGUTF0690<I??QfF!@J7SC9vf0uCi@ZCj{JXqAi?J*5lFZA=W;^w9KQ>KDb3VC9Dx9dt23@8E>yWTJDSGbY77mS+E{}|Ih+Fgx#I4Y*R!s8wZf!f'
    b'i3UCvA(}j0-BB~V0GN5epDEf(<ecaIGp1WC9m%A8`W(OxHq;0Z!G-%Igo>O^Cr?bmpHN_W*0i-$8PNIpR$;A|+d!ZRp2rLvaVM~}@T%;xpQL=&Lk8AY><SU3'
    b'%$S;&HQ%Skm_v=AtRBLrmlIJbZB7k7O1TiNO!b;}(>LDrtRWGsFd4w^Z*2%t*5&ulYrg6B1oHkbS;-?rYGsr;BN<l1ZTYacR4)!yGQd2mz7VvMmnsUAIa1cz'
    b'C3M(c|L<;6wAR^??PF3P*s0NmvM4Bw#*?Y+=^(b8eR7%U2cuUOS%<DTOp8En156}(*qZw{s+^kWw+Gr1f&}U@8Bp@S3<JEZ!rxD*cJ6bO4SZIZuK$o`Vs^fj'
    b'Ly#agBMbmB00sAy;Sq;Uv>aB*$a<vHI}w+wex>#pGbDZaDbPw^mP?4HzMwC#rV-xa8ZG|93r38skadY0W&>r5nd9=HFvE{65k03MFCnsxg9g>V4X9~16=^;_'
    b'2Xoov%~?W5+(8z)h*DsF5b8M$#K{&uU08f7uhE5v*tzW-k)oj{-m|JKP{(xYp^Ok+ppc#Mv3(c!>zlQgaY*Sbz9sxI1fxdWlZATKoV}rjz@<X)_o7DY++@m3'
    b'(tfIno_*(BKvM+djsn7pd$i75&$u^`{)vo62v<24g9Rmjj=M|R>>T9+n&e5z2pzR+OinP4cVzs*{GF-8fA)fSwc|41u7m~0ul!7<rR-AI4mx8F{6i)SQ*(Wb'
    b'=VlH~>lNo_w;59Z>72ke-!3FBSc^R@&5JQs&ntQC^{K3k=K3J>_-mtzi3jYQ13(i^`xDL0)dm2f0xwL+akcf(w|qXqrW_Sqc8x%&IqfOs)d2?UJ7@jA$AliK'
    b'8G2PrbsMcRDaQx$+8<_U2BdH7)oEcFDb7Xv^EkeJw;ln`okgkb^(ec`_b=N;k=-1Os14KOKbuGL*gbppTEBbOdX5tr=TGtTBPI(8pir;a+Fo*X2%eU#kf3@`'
    b'uTn(?U8vwm^P5jN`k+sNHQ%&l$<#7v#Q2pa@1oq(J67=B@VJSi2jK@F*JPH=`6uvBYWls)W@;sJnbvx+-6JO_QiawHZa%}RyamPZ0u1Ssb<xcvvZ^!@6k6g`'
    b'_j>vewW06}XN`-|2v&NwSjLs}sniUb$OqmbM(zYTD*kSzQr^~(>TeZK840wx-!sOK{}PdRHM~J(Lh@q!<NIZCN1ZKye>M1K<ELA{otw1<#pC<any@yseE}0;'
    b'ts#X80xupVVy~rM@ZaY0=bdQ*Xsn9WnF2m<L^Dd9RmI0#;KoKyBL{nf)GW6>OOq{CoO5k&;JbF`Kbz;D-hH7ym!5z$<rLDQ2LEebJ4rcm9g{CHSPc$$fW6tm'
    b'F(e%zR*;XNY^x+NBuF?*$%aZ4U}W<GZ+-1}#-P2<vx<a`pxswOE%#9zZN$5|D*()XG!iYBjB%~|4$a<nQ}l}Uqll`sezC7#=GmwkE{G@8R{H$sJ5OBt;ye#%'
    b'WF?t6Ll;#-XCJw&(~-xo=hx4OSt>{HA3^$+7@7n-!FH?ir*hKsI6xX-*8{z84HrS7)9u_v4tedQ#Yt4MXHZ#v{O1;G<^C-)us)+c=_I7p&(_AX3m+lmmvN)Z'
    b'2DnoP(-|oX{ZeG;<IpG2DaMf`FsjjaiWaX&`^^}DDAZWPA1VMv4?JlpP;IQjZJhy!xnk3!*5B@w5-+KHyK<zox%YoYG3ZV-*`fTKr}e_Fc`Wj8lL6{p0xrg8'
    b'&kL{UCjmA#JxfzG0#z#we(B56w{(6bx1<AJtY(7dY+z+kT5EihRnmRxe%YGvtc0zQ_KIzBemEV*&h!y}e5c;Wu;AyiV1n>!H?C3H@||ChiC%sRJ#GD1?X6h4'
    b'l0mqOGTZY8UU;m=qzfUl`%OH29pEq;tXu<!rBCucx8$PuNO7D|SaC_dB!0vORz1fsb}qq7SBY)DcK4#ONcA8KvGkVkEn$I{)~gy99aL9m)gnn?fYG^qE7ecu'
    b')Tu#-rSwqZvON8F#@u=tj(hWDJ!S53P?UUNj0A5e{1?rXxu@WCDF@EL1AoMT!3rVK&exIY4KitmHWj0`+{hx7Hs27oE-B8V^y?{229gB-SQUG4p>MK%#-c)H'
    b'oGan8iq+Et07AR1xE#HEK8v2CKJszLJNdWm;PU_e223NZW*UQ+ljOoYak{S}b+QdyL@#WdrYh<5^k)m?@%lqeXNzgUo#AMikxcMSUtMlcvh7!KE18~pb_*CU'
    b'E@V~)kMb1W>0VO;@g2UdjVedTPsk2xOvzDz4ekI}q50&a5w&7a)R4!>*HG*+h|eTkb~MY`W2JACzTH3bmcHTQ@)FxA#b&n0B9ve=*4%Aum8ZJDut&5=Dak{b'
    b'ppZxJa7-3bJuIM1x`w$S?708wu8ZvW*+z@%y+A)rB4bZ{R|5oHz2R{m=e`>0#v^X0(cgSpi*#{>XmvYB2&E`wq|8$6LJ${UG5^WRfdM5Q%Cx<AlsYuq(k8AA'
    b'F7;@R7ADV!8ad{dUi?K;P>)A&ETf?v-3&ODyeoB$hGF^O+7-{SJJjoj8(1=s>7XH&|1^hWRX9$PIgVFKenag5IVDu20$EVPz5H+EC;1<u#e<@$i=}(1LO8=_'
    b'^-Nn9P4@(|4=y8-pmkCI4^Lm&O(_#E&`di?^R%!Pbd4G-k&4xlmK#d&Cx+=Bu9R+|JhV+ynbwwLpWag}HoS;u`Idrsuc>(sLux0>G;9?7b9#Oj-}P%HX!t=='
    b'_8towDcFcW?mR^TEX2h+4P)oS2(N&X_b1hM8-6~203R#;1T61N^lC(-N)YzY@$x^K6;j4<LSIB>uIuKuab>PA)23zJyq(5)h{l_$tX}xOPY@M<<rTA1)Ji7`'
    b'*khWj0YBVzf*NU2-9`)bhBq9GURcEi(=-|jCNW`Ny)-HALr`xDc5464bI0DK?*pkW!T%+_%pfA?tw*oAOsD=4-Bsw@M!(0<{8}ySNdfu4+S@WYds#=ceT`{5'
    b'#_qmgN9<#(yyo(<($}jZ))0k$Pd}Zx9JHB9$QPHud~AlxXznak#Oe2vx*Q_W@OLImZD~ggL+W~uKx}3}?U1neKP`D0ru57O2x629-YYf(7ih_N+qf=Lr*7<Z'
    b'PT?=3SRFU9YRA>tUQJkl1q|UaPL`cML6yEm!ER9tjZqi^lF+yB<tjhPCcO7M1?J@wL}&Am!4Z;<_KGMD$d$JxR_-j=-y`cA);|$Elq$H0=c<tiw^6FY%EXAM'
    b'q!TK3!F>5V879b0+Hr&0{))EFbj-FFEFXeSpi)4(Ss%{1?F9hr|5rPxY{<hBH?-HpWMn&vuYNZ(A`!SBqFCrF5$3Z7c-dE?xjGNnMZ3lcfU71*GG_24a1Jkh'
    b'44v5>eYTGrn2g}$Ko*Y|!_A=l(!LPec_%DS+&aOkZy&*5k;{3<LT?nOcCJ^HKD`yHzQjZ2p+MUmF0dy>t0qSTT-<eL_}4-X%q-Ea<p0j{tw*7@)~8~-9~ze9'
    b'VrBw+uWTXTI_(gNKC|`-u5Z57wt0lHV3jF7Au=)qupO7eb+L|w9q8MUGsE(;#9p%qP_4C*9KldFvv5?t7A5$4_OU4jzS5IF1(eG_=3ka?Bg%YNq_x@6S$p+l'
    b'Px~&62pig7|FD2EU6$nZp{1v>Lljy;o@lNe7fEgfgJY@e=J_cHh^c^M6zhvk5PMNN2<07#tw45C@Dg?7u`58|>W!T9vH30-Dxw}xw~}N!DR^jGNXEAuE9*{C'
    b'N{whVjl>$>i%jhDEX|!hq#Wd*6dVkqMW6|se_L8sV<ry&SYDx#UU7&oQSt*pYN1+FE4ZinX73zGe$~+=*lkHb70jwg50AV>^sMA#`3=yp>LwJ^iKZOC$_-<t'
    b'*H4wjM=0NND`p(EfQ_Y_S*2XM@$CTzI7BV=)^DpoqI}T4S)Ta6G~w*XuH3dl1Htt*`9QW<`J_-DQ|SL_-|=My8lw;bO<IvU1uLVQ#rD7J<{SSNU_7S{m(GJk'
    b'D3{9$nCsb0sfx4#Q#x7aA75K@W9(1{aH=UIfsE{@i1!b=RC0L~UJH$Zz#p)I&qXVyiI-|tq*nt_ur<ZgUe%0viyNQ7CE0Oo^rL97sgibbyLrGO?rquih#67Y'
    b'@O@T;bSxVCa}b>&8j+igsX(B?rMp{0+5BZFc&9;Ipvm}GY`dI>%C#!}z^G_^&0P7idZb6CW~0~%&=tzfZ(N8gODvn0!_qd^2dcxehsb*qoiVBR|B)Hb#D#ni'
    b'f*5oqc-^CLgHMzk_~7C%#}>PMg=IQ7dvN}%@4xH<J|~Q{kf8?(dyj`CT<HKzJqdgx%F0_9qg68;4J%uDch7Tzg_AgG|8C=AAi3+$i2Jvz8ksZ!joBGvI6SP+'
    b'G_OrpG||S`UMEzbKJT0YpMC-ki@0`K6`a1a)1)SQw)FV=yig9o#uRe))4}?~+O)-Z1)-P*=!*7<&G%Bc{Qp&U#o-+kXvNgV-oAknh_!TGNaZv9Ofg>qtJJNW'
    b'd%|IVN6qeG@s3DkSU$Q!EF2SIR97NT<1b7Tw$;7{B{EAL8NnPJeB}9a>AoJ0<+jPdF*{Unx=d|c#~;q^bt{c1ju-<3%9ON)8rpmDFA~U|s#Mb-DfUB`g%e(5'
    b'{r+`2C*dE^yIv*^d{<zX6R5dTZU9flIw1l;v0qb@4a_D*+YM<5tAjxEOJ$7t!@tdPA>Z=_a!eK~)YCN)YcyFcR6+fgwSG{K^d=V~+8gUALHZB8!jx<f!=^Qg'
    b'elE%152;cAY9Vl*0Fpk5;_zUq(Fqpd^kGSjm^6YZjiq6|5Ob}KVbksil32@|d*5LtGesGksTR>q;*aQ=unY9n|31BM2={2mh$;Df%gy$xR8c1+8o>F%4#`($'
    b'6{!X^!`rt5X7+QnbAsqwhLoCB1$pJA11_HZL`>K;30*<+NfM0p_Qmsv7~dq_;UN8K2|_Z6xCuVmAY|>KJ9%AFB#B;Xe^3;EK1<Zf6l%hRsQ)LZP<Bnx-5i_M'
    b'*?KMY*wd!xC?h<6drRX~amSpI(KROBRA*{?5!bL7X(pu5HuLwUbQeO*8*A}Ug{C0Q32w37d^(e1ELEj3`(TP3^Hbe%TvWW3ImDL48#DCSYP+GPW4G|K+{(2V'
    b'JsXaBR2N>7%8is(4?|Zbq9s(=72N2*3fsDI=>_|UuJ=T2c_XDezpmGCRQJo>aN>L2#6Stb)9kWrnIesBmmDiczf|ddyd_2I@ac|=s>-}-<v6(-lF7JVu#UTi'
    b'pavC+g{1F7q0D~kG3c!?W0?S_u5F8S-;l&E_sV|0dcjs<nJ6@R0wE=@?lLyF5cOPo`?lW|6$+J|$~}Z_Uzvb<T{mlkhRW_n6Mz^gFeVg>V7C;$oBynhBIfn%'
    b'9MPEC6P68!`4+gL%44Ei2wZp&bMjzZ>nJMrkU=%&epE8$DKVQX(a0CXd0B6fA^LBmKxKj2f!dFvo$~h3G*Bf~^F4Tef6A!afR2^V*nLMwbqv*VM3@I;OS~h{'
    b'_xB5kK`mD;Z0?6&IzkBnbYk)>X<9AdU5n2W%{u<`WeVdLsX}5K_e<JTy&V5dZ}?$egwH;QaU>H84~!giw{7fVi0jIpEaqe?uJ`1GO3e6-^o-va&iy@AVKs@7'
    b'$;PqI$8<zC%yL_1WB)aT{Z*p}+9A(Au?K8%NghSTj}c6r-5lYHW#_%qM*nGj7WT9fxhXsI&3euwfH$=bP_sf1w@JGhB-c7E)xlBO<(=tLEiX&Rq#>*5D(98T'
    b't&}-fJW-L-4!&2bs?$effftJPTN*=!r`;+fS^vRjU9A^(*n-Khw;6gRjOyj3%zgQfJ9@=sCZ55AOi1dqpIwESHGM8;j?$pquf!bY>uIs(UCA!*RC1c=Oc>9^'
    b'Ei4c&HsU<kzS!ejPJL~whz6z*WR&eEjq-CXfC~6IVu`H;xY5UMVH^NKGRwL5GSNv8+N*uE6)5veI+_}6EQUgOz8;Ns_uQ%RHUw31U=|gv{-=1!KU@)qb$ij?'
    b'?t0EhzK`|;J4nMTsu*j<Lk~MmcA1OB*F3%}Wh-dy1%5zm(s6Hxq7R(&GyD6xj1^Gxcu4tppYWbiEIU*gNA;cv1ykFgM8L(|4Ww@mqpGXJmMAw+O>Mp{G%hy<'
    b'0w_5}iR{Ow>l7OX6c+(cw~#WUCqS0uN^_@!f;86ftUC9YJR+~HA0F8b9rg*Jl~?w8+MkE9aDMTvuv5)gE)4geXgJaTr@`Mpy0hilrfF>FJ9y~JiL7YV+q~P*'
    b'k$v7GQ<e}jo7M@YdCXI;B9@l~aighaWq&B+B!~kjel<Hqxir<so2frE;TTyAUl)e2)6F|Oa|C##R!*avqY`$yNl=qB($ob!SQWH0QaMmUK+_YcC#n9-?E*-M'
    b'wI>9wvkj11l=c`%wf9z1$>G*r1;L}xoP&`KN&X&RmJQGDBXNNav$%OPr?WeINuO}7gwt*-LBcE2@wER%Qld)Kg^EYCgFap2!P?Z_c6~w}EITvKwA)nb!Md(x'
    b'TC3@t2dvw(V2~xklpcgRq(XuC*bnzUf756!@M{mb4dAC<F4yy1v2kpcXih+rK?hQJfM|Ifpqh4p3ws%*4QTN{FQ0b?B;m(0<-tU;gQ)Ua-K3@DEL-VG?cxx|'
    b'xG@h##?)J5p7l8q3d$jZa%BeUs8x}hBVEgPD>PKEpzf4f#-F2EY(+W$zi399#mqfifBxq+h4DFGXf`K|dwo<HY;h|OEUixW6030ID*~6C3fz5k@_UeC$X^=g'
    b'M_!*IIp!P1<891zL2LgYZgk@GMHUV^<O!#%600uk3>9`eAt`8wsU<ur$P-FWGDfnvdi595B%<{V*Jps*V7Y?|QOk}s8fY<#io1X$$2zQ2t{auY$R~UIoa5}s'
    b'y1Y2m&NMIj2B(<^ShbaUbqF#?VjHJ|*@Y9QDWAA|69pb5E7&Y>z}cUuo!#*d6<-23n@`^=7(v~{KCSVnQ+>tsHl`38@mBAAJ5n!wr*D4ph>&8nE=fCH&ipw`'
    b'?_&W3HA@Mx`_&8~BQxR120|!*{JE{A>;~pgMfq_ltdle?R|X~BXTTfO!~KxMhRVSyWewu$lj49<8NqQFp>G9`6-?ZM6tUjdb(E}U6)pT8vyHQrcIk!J4Tp*q'
    b'%ASmy1syB}7xPgz5dk6gihRFO>ULegX3jTF{>U8FA#dR*FEU+FY(N2X+hVGeK#JgGolY9B2imu?9$a(@8W91#uOsob#+-EVVhBm$jh%rR{0GY^I~Y$5sb)X;'
    b'>^~x#5+W1a{TL_`HP~ZH*_|o$sJ=?!u>#*Y<?E$E!3Yo^m33zy5(;JNia9&@Y2rD{6Dm62RX7#P5@VoW65~g>Y>vRev<c%kbO22j;fx)#*h9pmP?^GL&tv!D'
    b'S`8NqmHM^nNz$n~k8Od6K<G5KbcR!W`gms$1PS@|E?dn%SHqM#K*)f(-<tat{O_m#YW+yrf-gg<7+?!Is4Vex!gOdx1Xn~67JPwf+<Ot$qn5HyFw`f88UhYU'
    b'H489AM)1e4-%Y!iguHcHHdf*X)h{<o4-W4=n?qK<S$LPC4pz$(R{tQQ^*}5{7cobqV#DBwyc(l*`$g0zw(h(l{H#Z}NpJ+~`URYKmcJ+%_1R-g;-tq+)}8P='
    b'-+huHQu%~o{3j`X`RH2q90{lmhwmHgN50#5HocPRXGQp77+hk$2|kQ5@PH5;=@SYwydkdZ*g{6`tBDj>3#$P$O{GxsFebS<c!$S9_H*<@ppAhTx_8zWf5OFi'
    b'v^48sVYqB6iv{@ip7HttS7;O!DHvN8DyJNQGl-p}?(&FW$vXtnfLwd)1e}Bf0|N=dD8Ylg-2To3a=BDAbZJPAh!teWOAJM6!)I!T^v}ZIn1)_5$H!c)^|8{$'
    b'iA`8M`1TXjA0z&=7dqDS1$>z*c4=-#-4%~4orj^;*xW$DeV24-MHJuOJ33<Ifhn;~#%L|5A<g)6*hz6~c&4!$O;@OSn`l%K-y`PE=VajME60MJ2~s;;u5ay0'
    b'hZh4K&+j89e7#V6^mkWH|Jyjj)A3HQf!z%ihOBtRqX_C*Reu+~y{9nv^1<4mnvB+A>J6Ek80grfXkL3udSl7oPa^OJwylNSX}r0W4hs*?8Y8-%%`j~~`;zf0'
    b'Xz6S@6)&~X%cDgY+CwO?d&mF>iTK;hK`T|^0Z3iHH7^@Yjl0$HKa?pw9*|Pr2j;i=^cyXgg`<)uL)xGYLd^2F-$MIN)0Yp&up2it@<B&jwcnC7&=k8C2a|Z+'
    b')VP8~dL8ElPH8yz>3K}m%15Ny(5A?s&JvN~ol2KhIVit5Daks;)$uAx6kQsqq_z4FbQhamb2`^nWcqo@lsM4`A;5SlF;sR?*3gqIXN^As1+yjpite8x&01GZ'
    b'iotzhIY!%fzJ<9G<V4yz1@fVP#oXsKJk8B#IFNFm_G*=xCNgkf3i_)y8&r`_1S*t9+v2CYF~d4ls>yVcgzK`!_9W=_gj+3r^ng@drpjLGGNx|5b8pN0KR)q%'
    b'2X=0EOOmL5h=TVh1lF-5{1_BEd3#`2{#;r)VR&Dp1v%UZlFu)t#$3)$aSM3%wZPB@Ov6_esU_-Z439JPc71oIJcRJuI;&+oR%6=EjJk42wmMFB-d@4%(>z3c'
    b'KhXl|qpF;TIE@96Ce7u6Hk%uzUL1kG9X@^;vFSw&>GgIz>)@INjmI0)XhZUxAM~8emAuK`0ITMyT0nNYgx00NV?Mk+J>eeVX6=OFHsf4m=m)472)5L1>vVZ!'
    b'V3UN8_fnSDfKm5}n@SzQaOpUdZ$I+>8BlUbk?K`Pvhgr~5{JK`^?w^>0T;z_p%ZA}u79)&#jJ{6j*=jhpup`#LLCWbE00*NC8-;%A~{0xx`X%l&f!3t(gS_N'
    b'dyh5>mFQBwd^4dmTl*cIos_xYhq{GANj3-vKGYfu?_eI5JMwB+41MjFVAyb{hWPi9P=^~Q4Vccm`OcUFs?xLqVMuo}M~B1&-q!pUM1)R_8V2w9S;XU^lMc|V'
    b't6W9EG*HuYX9ZD)OphVC(96507W<;X0rA{vj&Ts?-9Nq;3Sab@Nx+EIZ!~EXGMrvWe_ts4Grg9QuMQl)<|GIFJah`!&nRJ%{8$J3+g-oZ@4qm!(cY!KFa5YG'
    b'I_UcgtuH>iKU}?I|IusMyH}tnbtyNENeYjH7G!$c;W;Nlu_o%O<Wa0s{{CmgEKjAnV9rD@X>e_LNGoif61kd=A_cJUW87NzN0sSm*xnT_mrOGYRx9Wa%!J+8'
    b'LSW8z13<4M7ng9`o~80fD|(Jw1HI@*4TZqRoE6Ui3cqV3UXL3aBi22=DV}aUs6c7zl4JPw=e@S4+TQcR&K=Mnb&98+8MKP_;?nkuDoyKP8eZgW)=jDgi!DFL'
    b'qz|(W1@+3lrGp1g)YxJ^n{z0sJ@bP5GIi`T<#vR19vC(h_;&lfseC<4MyCspqvRZ!DXEG1AN=b0W_@nM#jqLa!n@6{9s`p1R>=G5;7+SHP?roGFFlc>F|#WL'
    b'mc^&#tgx9HBBi9ox$pq>TbEu*I^emw)yJF{4;9l?gl_U^Z1f~|v`bzS=vM|)Fui54{PlNH+|;({iS=)ypqcrlX3L2B+*^NU3xVG{?wHl%+!s=zhj=d$^o(43'
    b'thTghgD8arcdGNE$5FtcoChpGRI;9JliBy{8>#ThFcRtU&wWuATC<b%=HjM=PT9>noOR=W*9pM=M@>2tQEy{G%*hlMr=B{fMLrKoc!xOsTuHS9US1}U?trCJ'
    b'e8tR2Y0LJ6iH}5H_iyaUIp+P<VPg@aHZ0kBD=+6oOQhHeyL+Kv7i8iVw;`NA!%b2uqX&cJ>9*1x*HsOwwO(CJ)^uD|5=N%`kmAjyiqKxTll*HK#uBvtnEHbN'
    b'{&QBcuPUjaB<q^x44Dk^f<8k)#5xVOcCDp{9u)xPg^HTP+fGh~6trSY$%&Ri8%28!o4l<gQ|f$KTV-RAr4Ts&;iw9oI_hGA0dj1SY1(S=*9oa>lNXO6x_SBT'
    b'$@ZCk4Qq1wUNX-c9e7<gyAAImr>Yr_UoGrYv(I09c1*ybG#^flb69;OC4W)}-%BrHe3UW6U%JT9L#-v}5}=Ij+XUZ=Y1_yBo*8RQl<?9hpH|%4Hw56rL+tBX'
    b'`^q};PGc7exEY&*8R#E}neHcmVaqtJE7Iu=!x28XVtgN}C_*8b-X8~m7I$f$p;Cw^iVUvg+E-Js93@Uc3M|j?|0}v(`Z7hT6gNiL?6u_wZA|~5^G3GukI#mP'
    b'(Pzi!ssHpqmG|X?X=;dE`Oowdc{=bl5w{)%9%j#aQH+gaC~&_M4qbucX7l)W)B$V6cRoe(%#DuL@t>DF6NU8a1(0-v(Ldy6{D?-eK>SQthsZ)2j6VW#aLirC'
    b'8tNIc|8ItlFyYTl9NU~3olzE(8i{-q@bc8PQBBGvx6~=;$a@u5XA3>@mhC<Xk;0(0deG#8;VZ&*YcftP9}2%F9oYwEbG$SKu?A=ugbKIS`@1PjH{&NQ6tl|N'
    b'5AQ@B_;=_n)mL>8-C3h*b(d!wY)*(c_&fa-KS~PKoi?Alh1wH}CbB{twwd+Dp+Aa$1VgFZXWTUK?1mVX$cjLlv8vNp0p3wDdV)Us{e5X<dN5hs1Mv(Ecu<28'
    b'fuE6*W*<|b<ZFO6+A53&cmH?JiJv7v>O^vp9=KxxJJkz2o8@cni=eVlQ8?4R{}E|kMDuh=(#L4{my!jbNIDDtJk8%ZtldMt1We_KT1(?pNoz`&{fUCzgfL{<'
    b'12A*kvRCFTL<B~F?^`);n7Bo@m2eb2jjl2YdBDqt+T4gcS4kf=wY#La!?0H-OZcRXE$e~1_%R20xpPoz<<)FikaNKM6a!~hX@HLbxu&5IWOQR0ryy*q^tPN2'
    b'fpUAR9eYQoD_0UJONDUj;V(3bX<%3bS1yC(po0VAZ)rV4Dt-6*ro`h)H}Js2#m=bljRAx@tY#-dj9hcedqkqrjEocXWI%I31H4`V@@>feQ1|*J2deSD#2(0K'
    b'd<i$K+37LOj!!!fxpiEXB{WMR`_IJBq)KUNmp`LlSpxIkY?90~|NEqn9?j940~J*w#5^3x?_u-Cgrn$@s6MnK|Jy=)(}o9UZ;GEBiFavqatD|EE?dY3sS($W'
    b'>B8s!<nnUwk&-*I%7lb(YbWH5Lp`QfrDVl0nOc*i1vICYe{8<IHx{3Yy7chzMn^ljS;7r|MzD9e(1W!V&x7*nBDC&%qe3lDiR`4;0W}Jz%+}|i2r|SFXZ)|Z'
    b'Oh^InJ*MpU+m=mBxarG@|8|YF@Yg54qlhOBl5&+<5?0n0R+K`~F4Pv*S|ch@Y^Y%BOmt2SbXV4dm@}K7ZL;WeCU)3^iiH+FNvIH9U4;SPs=8;DE;6cZpLo`='
    b'O=z4}zBoKX3D$i3pMv_@zrk0(M^UgmFUG4kimmk+d;V;~;V-wN84yL*dd=LH{JTIQer_X3&jMme+>9Y)tvW+IX`WFRrx{G~;7R0n0W#*K54FPyU0_?0hS9LG'
    b'+_GNOa*?4gw|O*C->U^O@RB4uI_Ho<|H!4Z;;1xdY#OFhumId%(47Q+ou<Yy+N}x*F%~lR?xRa0RnqdmJqy08P`>q@M02hwj1Oat3GKs4lFhP)-ta+NMZg^p'
    b'n$}~s9v-@%HJ;5WBJ;Jf+}zkgvxK^>zEddx%d>zeBNl&?GJK6mV7PCW3K}X+Xetqpcd0_%2PgqL1tyQ{&5+$;7|T|5qs0_Z?3F&4JFn*{E#{24K0*ox;6jzf'
    b'KRG#qB)H)Fk390f7x%Y6)r-@mfIn0p`%>^ixyWz-<qG&G8@YdXvCnO|mw@yMs~0<Oj8EW@qQw1po`4f2i0sd=pmvB4N#W9db9tjlDZ)Bdn|Nn*3FTS_L`rNI'
    b'G%)~_E4Pg*)}h^FD69{#!&zDIwz$CUsEb?HAaDfB8Ud|QmIPM6aaOtWb)HQZzh~2=feO|jaY3Fm6Ou%^r&$_1XEc|$m2FIb6$w+HG;r*)(MxM-D={g4$@U1{'
    b'pUycI!~dS7|7ogr%yN=N`H8I`IuwtFGh?%Aj*0Snuru=OZ#eFWBIc_wdEn21Ly~HZa5$G#W4ArZ_((BXeQzMSZk-T|F);P9tfK%mU7}8&n5BmwLuoR-kk>;i'
    b'QK!?v{d>dX%eLi}q3-U{&?1p-sdg$o0NG}I<GkqH|DWQR*6jI+KHh#WEAzuau``A@%@<tWnRUXufJMSf-g<5I1rq0%hIFt_DmKys<;PwZm=3L8pXWIUo`wh7'
    b'b7!co3Cz7roQ;9?PhVh;X3IvUeIl_8@g^J7$y6gv>M|?q-7Qz6sHT`@{1dmPl|*4)ViUwR;q_tRh8nMl*^>fO1E!1~mZ4jWTf$+y0z4K00U%dpmbFHKsDhE-'
    b'Rg-o(QrY{aO%ZSv?A1)_HG2MgC?+KY{xuu0`DZLF<s~ykr2y#wC3uot4SuTT<gPcLy{8&CQ>neMuEzSuu@xZ{S4V8wL7*9F@P~~LTGCE#oBX7u)V@x(%tySF'
    b'A&PwqBtS>oNIK+Hf(&0X>;M8>r?#IM*N>r@BB%v>Ky^J44DW6qZ=<k>Y#kgKa!qB$t}}qYD{v9?p?j=-{hP&ZW39nvMlno_6F*B`q?Ew>9}5=x^ygSpWw!8~'
    b'H4mCSmG4R6!NnNePfHQXK5);kf3E<GB5NJupjTNMTtKtkXGCj>iFygH>Uh!UBsE9JKalgEWR!rOiY6J0aGm_QtZHCdis`}vn&UINNa-&z_cKn^QUCGwQC!y('
    b'iaHJXsr{>ws5!u8hOH?$$5^Q1_?N$VH1k#TnV+va!n`9qHrvN#VN7>wxN#|)f+{t4261pn<=%~S6JE1*i~!7SY*=v`zm&Hb!S3C!$aF0ow+mj?D5q%#fWqim'
    b'_N&87@N?#3ai$B$NNJfM%t=ni=nZX(d5g37ohkCRLW2$fm6U;N%n)n#fX-#|Rwadk$mn(mg?j&1Azcjon&Os=={fAYAF&pO5wK++HN_}m<_;1lVt17@Ga(6N'
    b'Wgy%yooH+oL-_)%u75n5biKgxL%{2Crb(g6?&#jfWEPuKbjY136NW__gORjuj80ZFqpK~vhQA7@!Z6$J_j(2XP)KVA{5b_3D)MuoqP#9tlK%Mal|?l~sRj*@'
    b'ZCFbA-Zzz*?m=@=mm)6p7-?=5>t%_8-E8K}aI6s)*$*JsbeL1=JaSldm<ero-OajGMgV>dUeBN&v{r8D)A?XuUGD~9;J7cAX$jo=VHpOoxTv)Eu7FNZ&N}va'
    b';%$yF@Ras>g~#RbcuC8<Vns-ab4R1TIWuP+_JT77k?j6mM7zHP$IO}OK&9}uezhOHFxC{jbb8oQHethYTfd+>u3<!mGQ>~*IkND~4d2H|?sPuCD=i1BKzp>W'
    b'5i2uS%&`T(nmjuvLy2;x?1JhcOt~Hw{!PKbZ_pr_h6VeyV6AA-MHGziMv=f-!a{>jh<_BW*=9pia`ZIyRO$zz>QhyWsi157#<l@iRwh_G@Y|37;f`^j7jZ%1'
    b'`gg<At%P`04F<~ViR!WWMX7K|{>l;<vD&I+_-;!N=6~b*1vbP~8$NWQzw&a#HF}w%Q;Pex5!&&q?sw~%oekjbEwRhg0r=Q4XamYB3Iu9JM66uD(G|II)-eW@'
    b'5}+y=mwL{sp~^CUG0Ii{{8&uP^x?IGt^ibY*K$eei*sa~B~oP+e&N`d7+VfHz~~v_cUdD!mT@0=pN|3AQPZw##D~xdf8(12XD{qn8b$+n4Z$x#?iPPnPTT=G'
    b'wP=CvOE`z*R__?_2s{aO=7yu!0@OAE$EqmyxFi*1!V4_W?sLPBh(y|>O6>N%#3|_USYTuvm|xxs5Aiu|ddvlmSVuL*?j_qg+w%Ms1@}ORrW^!E$5J<|I?UdA'
    b'j_DC5E199s5B`@_#^n|X>wbrtFl$=4nOx?(@}Cv1f+_Q&@eFofKx_X}u%q6S4$}>39D?Z=%ZXnJ6B7bTXcpSvobof}0yl<NPS0Ef5N*LnG34i}!7&yy@EP<*'
    b')g7w&WtY1;Ekat?gp>8}!I{+^DX-}v6(VUeq2_ag)z_8?AwofdvPdne%%X=+AQNZ`6gtNK!g^6a?jn{lCptWw%nR8d*ozY)tgH6K;_(4TZiXDN;g(jMiyj@~'
    b'Vk+R+SCgi8xm*fcrLwDca~Q-j9!mx~g_0)}jUMS?$-iuMLPWwpf3Zg_Q?<Y%iaB?9$^;Wh3(@qmd=&b6Cy}9_H?$<_MSu394=P#t#Rzo3(XZ!`H5A#2{O9&s'
    b'u)C1``+`7Ou3B|N4q{s^?wd(*3+FssT2W2DkEORbPSj;M*%WSYTk7rGjoJV8F53X}HL*Ei_{X}^Q?Cy{m}LSoC|ER7S0$b#6guko#lxecymqRvlVoD+kbJ0@'
    b'`YV3(1=2TDG#%w27}drF45@2VL*barcNm<d-N)=j3{oXDYQ2s4-pg2P%d!TfNSHqgHK=l)kNX+_&X<Fp-6V_BjL@SKna-*mrK%0N4kYkAnOZdTQ_*I>e;e<A'
    b'Ro4{w+fL(C%SG^v86l1BP!elq;?WPhyKVW}MnaeX&ZGuHG2X?*5NQ{(fB~_DPn^)T_jxL`t>SZ&BM_STdhA`d!IKgN<Y%I1U+YH!0)ukm1D`xbmiMCqdP*LS'
    b'&bDUyaHHYLn<~3}gBTQz#lJ5Yuz#jT=`lE;OYP2M)}}Kiv-wL#$^wv)=Ti_xEm+#f%0tHd+YRCwzK|!D+Mo5jcR0D9?d9SMvDNYUU_k`NyGB^nMuQ7DUixBP'
    b'-$!MupMKe)eU2dX!r@D68srU9x~#UR5GgI(5pQ%lVeDOS3i8UxE!JGLA6sU4C5^1NoiLq}$6Xrb=kz32S7I6dMtyG8@dl)Tqd^e*zmOa`LI8eyI*lvBv#D--'
    b'Z(3}Ss>lrScJ8-H_c#{DqY_@N(L9TSp8YWYptsgW(0AMZ&@jb=(u9*75m7Hb`FQMdB20G2ZiM&DVh2&%Az;G=GJ22KH|M7|YfWQ`(d*m(Q<na0<w1h*P0pvI'
    b'v|loqH6L-+X-fu0$`VRn*^PiNSJs3oW4I_09L9z;t50y_#lzrWWzE+Qn0wcqBnRc7x)q|||Nks2Qm<BSPtT1Qz(dxf;#P0iT!AiD@6j6-FO2*4;plIgD?x~X'
    b'N@TcNrmeRmNdg|ODAv2#A}UcHYXa2yKW?>%<6blh=&Epw;>(11kH~ns|Bz8ZKhu$aLCCdd0KDMJJfc-_9T?y4$V?v35@u6kVwPlgvr)`AH=Jdl0pgnsPx_uz'
    b'cGGS~OgOb14ul{>d)z2^8z^{&?osf}JXo)W(`Fi;*WYX|Err=&QY?9e*%htAR2W32awE(I1C}fJ4v{cWB1n~I_Qxym(I>BtFf)C6vDqZ?$w)E=hUA$E_;)n0'
    b'<5sc*fNhb#z+%*CoQwDOs2_Wp?L;&@(;Z?J0=!^;p}K2TFu2x{kScSKHOUL2XrV$%_hfY~xeW_qkR?lXZwY0|wzEml`rB6B@CkuZhnzM1ooycdq>`An-a%am'
    b'1px&9pTY^B9FNjj^Ud=b&B^FT4W1#V+9wFn(A~OWaNwh^w-gQPYWMKzaP^<`<zL>fb9SY^uAdXh)DJ0_L%FkDj8wL9Z^@$XfXt8Brbmt0Woi~I$?&Eno8KAy'
    b'HDS=Z*+evt!wG*nFD<@nFW1<PmPy>-O_{CaNY8SNN9z?|ul&sNm?E^DU`pm_Cqf=t66;U?+MKVZm(!EqZodYqWo8{oSoi^UhoQJ#?Er(M{)N)VFwZL}B~)M+'
    b'ffOB&kM<)e>8livSKB5WkW>X|@4TzEurgwxy~U)Z1SOVkTLv^rdIQ#AQCW=srApE$_@dLhiT9^S{9I8wls951zCHW}o*(Z>cr=Awu&;B~JBo27LUKq^ZD}3q'
    b'x1X@s2d6COdCEfPy^DH$gJPV^R+(Yn2W|Uh0oR=0Ob$MLFK2;u)P&s*tm<|3Xy8wHbBCyJ0bQsf4TdFqI2&+3gvi&uyv^0eG$?#CY))RC)%;p}Ca$Y=N2Q+i'
    b'0rQs6|Eq%XYeNO2SSO<z+k63g4TT>(lQv%f!W<x|;`jep_m}PC3eTPXMhS9hAh-)FAs6W*i!?j_=B^n|BB9>9!3fH?jmp;HA@xbB?4zDG_8Xe`#e&<MQ+Fz;'
    b'>V#NubwIKf6z>}6an>Ov15MC>z(UOfEPR|F?+QZt(r=h)qf9<@yPh4ch$?F52LB<MhV!<fhirOqS|X-&m8I1qKL|llc>p-cLUvO=NAwbsaz3v5ewL$IPQx|H'
    b'nWwjpY(EpSkc7)#F@4lJabaTaG=4{g2x3xiaY)`Q|Ht4s?y#7=5pzvo83rg;<V7`CRu~ksI7WZI04sbN<87*_wk3wOBX=6i$v_QhDVBH5Au(dIe6UlUg2rNn'
    b'*cwunC>s(bKWXiijC1{?em_mj;DV|4?+~$AH&nHirv=DK-A=gv3PL7A%*kb%%|r2ua`P(Y1rRXKoPANT{09Ba66ivsq=;$iexF8XDe|0#G3}$RxR0i@5V%!2'
    b'ZU~LVpYe*;TmBd6W#&C|!K<(D#yZ1Wb1cX%^OB)3Q0xkMa}&SY7)#JtBR3IQp1qK_r?K%Jp3btPm$kSI+$ZkWFBNN^TYdJ^1*@+7GTRN^LT^v4hYxTm*n=R)'
    b'IS_W#6fgPhoi4|pkmlu1nfOKYqKmT({r+mviGpV&=|CPgrZ3gn0ceh(oRW<B^owth(_S}uN}Hl(kk>I$@+T$KU$31^_6eW_JE40Lc13Ccm1;OV)ebZ=)@{>j'
    b'M16o)8@Tk7)wBPNc)@Zb#gH19hKi*F(%VfdswWV;pih#QaIsY{j`qJsW-m)}8%#xQHPbJ3n1<R#^L~KX#2JNkr|ro#Je#sqDzdHDXGOk|{vm*n-1h=}{~(VW'
    b'zI$==uTk(FrynqPQ^3c}j$}9}%EQos8h<^3s^NOecUxS46whGcs$}I-#01?yNe9kU1<EqJYojr4xf1qAoNLbKDaP2I^{_CO_5T%BX_$*n%>~Sbb!J$pib%ob'
    b'kk>`M!TwTaA}p4MILJUTH8pZ{%5Os3c-Ta<?CjVdVODXKHMb8KE}O$cpfZzLVZz5#hp~6^{82Z(-*Y0mh280C&Z#FKXj89<eFs79>4L9>@}-(xbGbGuD(Ny)'
    b'V$Z$$7l|M)sJtW(u*X`8CoO;!+8#ufd|J528$pQ=SLOB+>7o@~CCFPOT<7}~%uU4DsqtmF3SpYs2HuBMV6O~R0+>rS6IS1&fb;Rbi0vM!oN%`jpR71NxnDXD'
    b'$T6=%lthBZK2@*|x}|$ps51F)D+J-_3=<zkdyO2Z;7_O<)ok_I&Jkh4g)d<F7kf93bw`lfj5~Dxv|Iw#+B6$~D!1%)91MZ0t=6-|EPYmgTn}mp_9US}@dQ^%'
    b'83qr#1#_BMc|*-cGD4ApTyTDtByjVkK(*>7RYYTy^JdIz8_!$W7B*nEv##C1-v&59H)ZIhX+S#Q!0tvd!NWp%y{%p4HI9N)IH-a27&ZbCY<!&`A92OBrlc#L'
    b'Lg44DPyS?f-B_fN?eTt(x^P|#VqC@~S}6jO0f4kFD_#~P)Wh`+_-iQnFh0~8C`gDH&x@f1WFr?$)&YR}{lB(89N9^Ul-RjZ<80z^ar9BIl#O8TKLADO!k)EQ'
    b'SUcJ<OZo-(G*DC`91(wJp23K%bG?=rqj{*AQ5MygTNOul{^>8ttzDJ)3O^+^fI3E0G+}jD-IO6OWuC7$b>OrF!_jjL%O%>uo!}W;;^D8r?eGgmUQeXtFYEcN'
    b'+bd|{$#Zr1H=ce-fC*|v!j9D~BNvqK9tewQJ4a?1nSjLQB~Zd;*Ft}|n%QLRSUSofj0TW${Tqg(z)&|tr-h~J1GBZ3@m&V_1%#shfV+y@EzvCV&@>^i6QTg0'
    b'Yk{yTk+JX_%mC`LJzJJzV(2QrMJZS}&`4GI$;<>~Eq|Kb2&r(01)j9NpNBkqsyszL94-!<zIIzt=bt9+5)HHARAD>U9v&QEJ&X9aCL10wtJ8S1F(TxjxK6~R'
    b'p+||56QvgUS6VGBKKt1s$y|P$sV1Tja=mbYQNt@*VqATh_jkqgfCN<8U=r}n&PsqbU&YgeS#3tQYd*_FN$&Pb3n|<4)&R|0(d;Y0dak$y`bQu^Sar{BViPQ}'
    b'ZsO~3M^Y7MtxDdfbOuORzg<;6%|u<*4LBwF3)I-{6LE|%m5y;-Q5Vc*8GCNx?I46X?b6T3H?x^=B-N<m(Z}60L$fY34&r8rxXBUtFoNswZF6X359#St2aR@s'
    b'pncheX)HZ{UV1M~I5AI`2}+SGAj)d12d*B~S&0THXEGN_i_B6C<+;0o(oc_j^0&i1#>>s<)z&q3!=8Fw5-skEw1InK@^~g1!4yuADzy#$mIeP1q~`o+uBy7h'
    b'W%NIm<PvbklBC@`_504<PXz-7E^S~{#aGn_s$EzExHB(z1%;hT!uWL+#OjflHrU!q7OZ%xLxhf%cbm`pO?Fq?+5$xb{soZ35(GwqX^vF34=P!bV4XZ_jQ{OL'
    b'wfhHKVP|%KLZ0Hhnp5)O-B8r>;&U{}4;N!IvI8C-+H5aCm1J12NZzhoXGG#hzdK6eXYcTYJTqHkm678UO9Pc)Uoee{+ks@T&%%it|LanI!Q29CxpZ-=D;c22'
    b'KCEe>0WR#80LiSWh)gZ}!yrkG-{r_PMxC`j(RT4;-op>kJ9d|lA7zhYN`;9d8xlK_VeA3atItELayDcpC^GRCdXSoSZ$|{c)1X*XE9JP6lDnU6NnrdfhGv#D'
    b'q9kS)z5600CvNB8w3sS{RTmPN%-sb^$(9>oUekT(xW2~sk<93LVJpDi-28l1PtJmXVL#V+Yn74)X-Bgw1rWFh<(qu~=J<lb`3{y`e9nmV+Ds`%(dZ7=^KtI_'
    b'8im-IZG&+(fCq*z!RsXVEpYDCqITrgSln$%%wA#6f;=Xkg13XMgrc0#L%k*%0x>r0PCRq6C)1IwuNP};Yz$^im&@*CBoYV?5#s#?<?^#J4$xJxUvBoKwwSJy'
    b'oG>xI@_c)Dn#IjlLm7&2xc1Yi1$R0&y!$41I$5b$T#5cHykO&R4l%Ioj^Xm<Nwo3;x8?>FEI1GAW*0})amC``B&SE{)j}o*flA%GsNXsMNClP~?6^>VW7T-E'
    b'zN#$J1fL~|e9s#4wFc4$t#KEBTlH6OEYih@01Bpr66mO4kCZeENK_y{*&FAlma%-+toxO}x=o)hUL2oT+p*_LAOo5X{t{^Z-(6m(-smEzhkii2_A<gW$NOEc'
    b'5VEUjO)`Rw82EU#Hf)o0TQe4X&f~Y;e{YyGD|wo&JOSpcBM>tcB8c0kOs_vA4^KX+?>7@TG`l_Kly=vrdrv3JtUm-_O@jpD8@}_ow(hj5tS7m`s+Gj07ku1C'
    b'z*MMPFBb@`-X2#@*3|{-?kU_<;{lt4D7z1I$M`j;gb4?*YKtuP!?u%mbqEtNhNg(0&D4Da%{YAREq?<TVft^W!|0*TQUEnEtCzz@b9Ia!RqFbxcrvF%ZPv&Q'
    b'qvSCAGVnCmN@6H(_#{_T<ybddgRPeqkNGQ5p)B$?KIcz4b({486DLSIce%vpS_I6iA;U)a_XLTi{(EE|gB-dkLcp&tb*wpMWm^s!krQ?!IJkk=)m|)!>vJ-h'
    b'D+8li>YX;yG#DbPc+O5F_tj(8O1SqcrjNt6Bur8+v^6S3vk_=}*s7JW2W-aw^IoR_%j<M8DchfvwcaB_NFJjI6$G~f!Btw;fH0{?7($uXnL3tbEPXlm8$_11'
    b'L%V6inFL@{@m+d*+IzSERq*8me8_XhIJ(Mkyqva9?82sY0x3>wfZCc`&u$}5hD!pSyH@E=0xFf{PEfZMXi%SqnHkMy`fpZNU$6JcCVOX`tHrE&zG-oJvhe5t'
    b'ml9wGB>?pf9i}O-cn4+j%+nH4)2gt;%v_?K6SUm&$aW3=dgz81sY8r+`k;cDx*IQrhLciX%A%D=LG}Tea6(lNGIeGT>bI@tmf{L<)p&WDVY{F}@g<!VzUC%G'
    b'zCGV)8tjj|Dk2w4TGKVa-!+Uz=Y0Zhpnc==0Ou}jW<dNt<MVDW>;0*+LsLS`6Ml&S(yduUVQGb0s$hJ&F{@e~oUM2yVgzPg;bp?w!A<2b0ClL386KgKI@wy?'
    b'OVmW#Nl8#W@1BtyD}XeeFU4<z*&dc)2%?g-|8A}3W<`0aOku~Q@k~YT%S;m$mD+GOHxmMZNVY7%x|}d!j5M?)Y=NX2uhLd|+X2;}y58qY!(>|n+yE0_c^;f8'
    b'2a^}i2nKIqJqlBHRoEH1+!4jLn^WFNDU@c=iKI>?@Pkbk$P8PXyhZ%=F*x_OMTx@`i`Dm04o~$fzIHqh5Fe4~jOHyrt@ppY>}i{iUxrPVK{~c`AKy0Oa(ouG'
    b'+twdsHLJXHT$jE_hH^_xd2>Yu7FC<5zp^(|qeKP(==gF@Z?)=NdN1QzP@Ch!;vs9OuOWt@v2aUiFG5t5yiUTB**3x?LydAW3)Iu9U5|bnqf*{tjr031KO-`U'
    b'xQTJ9rc2Q9n`y2iSRV?sh}^=7>Vnu5Ax-2cPhJQ8elA?uDTB)bP7h5EB3w=+TuMFv#*Uh#+LM}$|9E*9Ev6Z~?$<`i65pubNt67C+x{x+D%IhB&lqsw_k@Hn'
    b'OVuYpVI>l{#A|edo-=xM*_K=WWVYS!nU`D;c*}i7gx(>rX8Hy~{aHtlZ9Bx@>zrhV^Q7VVKYVkcC3aZ;pl}_PqbP3xu}U+BG2OIt99t^fd9Z5(x<#73-M|@>'
    b'YK#yJ7x<6`QMG6b3rMb%l+VGxYDNpk6wHC4$=QL)+<73cNu!pvwSXxUoCie`SzjKSit1EP!_5*b@|LkD#>NGKY^Bhgjj5@puYG7%hSArlpI_>si>gI4L|Nju'
    b'<)D>S;);ScQ1XA&^kcvS<PtDQTCo<zz!_GLATYVEb;&~T$=@(KB1SS)m>YXa_IIq^zR`uIG0aNT#7b)RL%jYDWXM!m;xhpd!CvO#1zM=ih6KkDBWs}?#K$Xj'
    b'0rmOfrW?SJ{#7oG_ncI=GCfIgykvJ#4`9eFnXQk8Mt#;T@U!SuB!2+-C8=AFToS)7B&IpZ`BNf=)pRszVZ~;Ik(4fq2Xj*Ct~a5GOpo$6SC#|IsPm`xfWk$p'
    b'gb~)zxCP4=Uv-EF5Y`(TuUAXHp*f;=>O++?-_$jjyn!uOiH~MtJ)eEboS~%-%XqO)A&>L{?31(R`az)YcSQD&F40tEfMv&uA18~5QKeyEY0!Jb+CT~_1pQC#'
    b'7gyYDld~H7{8`GE5jK88j>wZ(dZfmjk4T|`Yr2ghK-2NtPJ{u5_9$0Izc3}Jo2#=}7~*H9?m+wnl%I@yb&xSqqHue5;yx3B6j)ClG`pVe4);@sYoFJ1<>U!?'
    b'mAQciNJBGagK)#SbJQPql+}nS(!Q@-_8wAX6(^p#EP|c<7_p54_hDaE^HQ962;6sqRva@)RAyVLTzgO%jD7joeQ#d2fi>2MyVcIj^`AofLYOwLZxm8zDNxO;'
    b'No=0}f7f#v!!bdk0eZ`yg0n;VX1OFIsyV&LoGAX3+&b`|fYbU~m#$2u%*avSL;=K~aqpTK-1-oAUDK2$GspR~V&1~t2TG2ucucoE82lD~d&|ZRatI=K)1I-V'
    b'mUBcCqP&fjht4`a9j7zYMI%CKbp#qna!ghg&<$LFZP*a?EIWCtljKSwXZ#-gPL59dvdwvSP6pQAFVPWbk2Yk~kbucu2;@TJ$6WOBb$#y9#O(s*yH?riM@9iN'
    b'-{<-tc^8%``ej5yeTD#KlzM>?HtIu|uupe|fIXL}vc0H{jw6HqSj?T$smmBK@e&MIQj37o{9Hf74a#mK1qnDyR*_Q0Y(7Lh3URZ)F@Q3PVMigl8!dc^sc=xl'
    b'CN=FmJ|PF8@=+IJhvS4Zo3-mk2@aOzF;-kci)#w0vLA&_Qt{>8DVb?g)j^Ktd6j5)ci%H#)j%m$A;OW50=ZPfB?`&1J*$2Dd8>`0Uo{PyKA?_$d#8Iz^GAc)'
    b'M@=60$bFM|AWZ==nn`g8_-BUvL`u2HOeKt7V-@#1ytxCNrTrHZLJdNoqX65Z8Ykj!2KtD!O{ilSg5Neot4nzrgc$8<>_iJ}QY$44@3AqC&R7#fP+3xvn)nV{'
    b'H;ou0Cx7RnWra7c=ruNMCSfb25YCoeX|cP)ix>GHz5_xllLaiBPz+<^oLcm!uK2@1!Ldc+c~;%~2FLtTNI@cT+f_$)M)5<yy`czvSJx2rapE>;2JjCyc2H`Q'
    b'gDjwDVy}4T!o_s|u<QE_xj4ojy@}h8E4n=)I86ctWZhZzR}+QbFuR&j0!0J?aA@_psVG(k8Zf_abcuHdsY_;=s;UW2-kxZDqGR3AK9Jxyc{KK}-xx2?&M313'
    b'Mj0zxtmu7s6JMSpdu1L!N1?eA3pRE0acZ%K0epOC5m-vL?N!6xn+u32T}0J4lQmBjl}Bt$D0i(trX^7+dkXfT0p!DAbD^lOqB|f8D(KX8VdJ%U{hMem8im3a'
    b'90{+Ip#ZB&H|G0rKDq21FUNxQgiz5q^iy;2LIu0v3Va_^<5xCPntTS5@h$%w1qtQowmp-9kqY}R@V-z+!Jncil9*NGRBv^_UVwJITVBmZJ*yoR_3Bgx5XobR'
    b'%eZqhRv*kKDHKBB`t*LHgGFzZz3L96F>r6p3D7cVhyw2WT$ja7&3zJ8uhg*=_X?58%{BrD;3Ie&r{ffJgQnsvkW<r>-B4{C9%}(ET^iBLk0B9(1P78BX>}`;'
    b'6&I;XKNo59TctC%>Tbh|#@%WnAzJ>nPsXSiXcbl%D{6zmY;Uyg^kAYRsoSUDLOi$N??u*R<XKv2>8aPD*-{Scd7@2Q^&9-Be~vy|@l1cbF*lW(<`1@gUJs`-'
    b'$5wUf?A~qhBO*@pLHVa*3w`06<PNzBT&2Sm!x4tcKXFglpOKA`rsNsBTfrD9U$wnA#J5SYIZ34D)<t;-0=;nK%c%kk7$(wY`bOF0GIHG|Q&%mw&5yD6bo5vr'
    b'I>J-Te1(fvZXU23z@hPY4Fjq8P`og4Da+Ho)U<cLn%re>axPCg(1ar4k1?}FbqquCf}Tx$Liq)pVW>GGmgUp_PW5!!R)WjuyX=z1|7&0CW8z7%ENJ27as4!Y'
    b'Y;NZs+qdrFHLfJI?cML$XQnKd{S}1GXs%^SpjFr9#zyHg(I!=cBr_c1*Aplee#DAlhiSOk01B4Fp~Q&nC4InQzpKdO&F=F{<s|5yq3mfU_lu13=zvN(H9!#J'
    b'44!>q*jEeM#VcA&L6MN|Zt3SyH_Tg~9ef58$WN;R=2wyzTUhDEEvcE!qmS3b<L4{1uPaW{ZdF&_?*##zvZ}t4Y-*kco0~&qD0okj&!0Bc)c~vi!!tStOVPn='
    b'Tx>=@97l>B>8$T2Bu+F6w@qYo<!?zm=nP{K5s|IloWyPKGluGZ!GBjn4Zf8?49~>wszi)8D5qcymfsAp20ON`zo@PADHZIfxu9S(8@ibuVDB;Yt7MUm2d*u2'
    b'tZ80dY4e-!*&+pn;6=GLt_hQV#}ZKbG*bUvE;UV<L!5Hw9G=gHoZd9eJBtIh@cV@IX2p~p3{Tj9amekd2Q^omTgrUq!wya{OGOhq!n7(&OJW<htS|QZOVwvc'
    b'#3Ne+G3<KWO*N`U8X7o+MScZ^^o?3(Scl(dCV%z`$Jg)m>+mRVN`j3OYo)EyC{!3l0!y|tx!KIsrW0MM2Mh8%Ef%KHq<P_Lq8094${-glwYhUbIgiIZRxIi('
    b'b^$Py2J_IZkS8G1JuVJDM*3lzRy<2R-kE&b4AgU#QQ$=_=7RE;VE?^8j(m@B18?o?RpM!_PccB-P>p**a^a|A{my8IJHu-u-wp<xl?TXasm^vn7G0&q=Xf0b'
    b'a!f8KP6G7;vDAjz_0|cfbw&&CD#-fGFZn^Mim4Z(AFLEm3Jm{HJ8=&g)(u2^GopmV3p^4AO*J{sQLWKdEk}Fq0Gv&zX0D+zbTdU$hdW_Gk^J_!3}6-OPVn6%'
    b'Y*P^7P-cvdeRrXuyeM4JMdvy*;o=dZM$uT11ZAa)71kPto;_#FIWEeojq3J{5UpeSiS_<NaP6nmd&RupgklK2*PT^(K1_`67C{B<xPTu-J*5*)FM}<e-{-OA'
    b'!_lT}uQ$6$a<t<3<t>?cc81a$CaxH1xCr5g7N@0DH}-`1Ochl%iQ8qY4ISW6F5C_E=<Q%(YA>vOtVA}yARt<;QX;(hoHL$`Dc)T&>nOxwo$@`Xmg%otQAp;G'
    b')L`^dmAs+ruk$xF=I&D(*xvFTi26&1;PuSNJg`MI5S2uF!#7={$m`bQ5FmZ!@7-1mz~2B66${onLSDWfzy#l-H&!AHjD#5fYIeA7S-z;lok=<A<n#FOLE%-t'
    b'$eyDCO=}TGW8XQ3<5(UDrr*sS#hUI-{AE;S#j4NsP$)e7fQHtMoltUnCH@g3cEjBBXnwPJZ)weP3)eFrJU_Np^MBA8CYG$ZjWA*{nVCE3Wwu=8Ht6}#|AUfi'
    b'b>T@*MEZO-3}Rskq*H)?IzU#+e6na_o^;J5eps0G00Jdd@{Y-2x_y~x(>cSru05>aT}vF+wPQw{DM!XKUV!<VT@-`+avY0K9aGMm)Ud37`b|+-FH_VbH<CyE'
    b'O}rfI*AMK_CXiQ=F<*$Ye>3LxifCPoQZA}~wQTHljFe;D@t~v|UzJ-GN;8P^Nkg)jGYXrMgsk1SeqjA=W)b!+%!T90IWGGc<wZ_UA`8J(?`)|_*{m^hcW6Ao'
    b'V=cTo`16p@II;rg2=2o>3S`CHJ%OM~vp-=GlPhcl&AvRU+;{ayver~yvjN}!sv-GRV+wRa_46?a>7q8RJ+8XGC_&Y_i&@$gayCKls1{r|!3Dk;D8c!*naj0`'
    b'eI7{@=wCUrSv@-(j+ks935p~Bf_m9`mobN=ebm2YjKZGX5hjn=pmN+@1R+)%2)_5ZNWeEjsJA|e(juEYJcx1*R7=Y+_FL9@CRk_BY6gV0NK*QSwq2T)_y5CE'
    b'CnVu3g)hon?Sd^c<<hvRI6y9Bl6+JinTKTq`?hv_EPOE@aP}1?-qb+rH@R~&G~Vgv;|4x$p&Ar@Ldeyylj*F`u~4`-!f}5dC1mZb6NT<fA&C10bwsgE*U3rg'
    b'=VNeRxDOw8K{;%RG0q&K^6KD%Kg)M0X17CVk{BTukNv=)FiQXbKe-p_+PU(y6a5(fU^l;9iI-oL9UQwboWkb;x0|a;&znA-fd;Hg|F@v-IxUQ~_Y6ud+qX{X'
    b'1toZwke3lzfXZKxnjh|&30y&aOJA*a^P=?D)*lb?B`}R6z*y9yPrn3Bik{mIbbuRu1OE+r-sIQ}2v~bI>?0OanvmgZ));gC9E<>w!zHQ0zT^ymY1-aMXW+S<'
    b'qW{v><PN$49)5i$K04u{!d~p4_u@Id@NUE1LzZYqn{t-yi~9NvU6C-^aH->HK2z`6H@UKRQ?#(WWtWmx0<}i9F6P2C4p|KE+8{2eKR)nhVbuY?^h>yX-OOQ^'
    b'k64rd45XMNbt+|{OX!ph7f+FQf;4hkFa)*ra4X0*&sthfY}0oSkte4@rHRcK8u|-y5arzTk;5h2VBDwb7|DJGC5Cmqyk+rg_qrv(*k;OUYv%8JUrYV5iO8=T'
    b'cD1W`l!Jg6#~4X(&s4){JAatO?X$KJCgsyT+;);M++S#8Ua=8}@-kOBMJ%?|^g;q%5~-d!<jgIN)qvD@9((C=bejP6y4gjiGO|DcB;bdbiwv-1xj-6Uq*LI%'
    b'R#b<LR<WA~NJEG=;43^#QV90n&`hhvx!HjA7`4=X1dh}P<;gHde)UGar(3CFgMmy682+2#x7Mrv69b1RQ_c3~Yv#oc@2>P5H@WGDX40mMDUAaVx5|NzSi5;4'
    b'<HB|ZHw6_88)2K!GZ_pG(9Y9%zSXayKP{%Qtn{=eD4I0!E1b}kB3|-SXb{6B>q|1&4EcIH-BO0Arna^DIZ`qR31$-AF>P!7Y}SSnl}%)+(Jb(21JP)=diNGS'
    b'@ykrP^<;>VOv{$85i%FrE}8wNt!V{Ooio;ZDUo_KSwixYH&ZhMV5{~KY~-J8XsPAQlHq|?I?8>(VjIsbA3pM&y;ee1$r}HY6uHQeZ8e21yULDzn{@}cA-^4|'
    b'vLxcj!r5#2z}IXnSS2h4QBx02qk76%a8Vt2VZUu!zb=D7o1-;;sS+r?A1+JCjIGCYy48qy_Sr{!(t55w8R2);5Df}+2lWc1=d#$#l~rO+Cc^t$h`_LrqV1)s'
    b'5cUoF5Q9!ogE3iPP*^%hPj6++m-BNA%eWJV{EheP$Mfjo11Vdl_ty<;adn2NUUdh`7$`4){}*KObcyp{lWqLKN%ssU_Xy13^;)MME;!>${R7{KG4J$uCr8@o'
    b'vl3a51<^uMa17OS1|dx7lAA`f_=_d%X8{6)HM>OEfp)osM}MqeYu-E+t^uYB%2B4Y^-HHLE#mX29-@_<hmc!#9}f=A)<@glGMST$qa!EW=^?@?2L-;WsxWCt'
    b'{oco>i-CRsh5_YfPau0T$$1^Vq1hp&RCJF_?+ZlLIA7yXn=xAY{bhpF@cF5NL6~&<YFopoKn2$sE+u+f%!s~-#B^$5J%yjsC^b4w2W<J3t+$^B<$FQ^1*Oqn'
    b'Cel>Ti9z)w^S8+qdw4dd)i?PQO;5gbZ!O>icO20wQR8<Xb4auzRAI>(j<PmL1|_!QJY-lW!*)hSoPM;iV$6v;0(kQTBiqvVb{dmHF>9eExs{orhFbp5?2HO1'
    b'Q93*5p`vki0M_S>P)#;06F67t@m)6@3g2dctV-O5Wh~4BNqa+*DU%eUN64}>TF@RrPY=@p$uCc7owP#H`9rj6cBX$cpfYl*bcxdctHBDu0te;L-s7@&fjS7&'
    b'wuU(KzX*ebB9RL(5MRm|Zrjn4=l@BRjBd&$lt~#X=ni?<Fbg@4%5>by2HY@JHT&+VV<MBK3c0=T;p?)j;}yLfxsX`L3ABjN4C$rdkW2YShj%oy+~^=S#F4xf'
    b'#TCL#i#EUsj?}7b;QUvfc=#S`71F_2lnR~No=j}^A@-=M;obyb_j?KDxPAF4>nZgf!+65Sp4$dWUfe2u%QGp}dE-0BPI(#L5ssirxZ4a@moELr#nIvTY|a*+'
    b'b$WZtdl$TlfNB6pp%taGBXT>M6H>Uj4yLcMV6bm5QKs`mwx2Y9kE5&|oJ?!`pq;;)9F9<4;*b>@8Dwu*z|)lG1&6aQ^Jy$R=@y0}B_W2-s_t)*`?8*76C&f-'
    b'YeePL(3Xr+u<!R1+xw#F=YEbSks~kmaAe_<E6I;PkV}V#3+jB|R36b7|Grx+KOE)8#zhf_E+)z=^BqoVvpE)-K}Wo$+X5otFBW(=ENI@$&&|1_6W<&_CJVR4'
    b'inw@8MxpszG7;>B4@8zQz!4KOZn~NTTEqk`%eBU-Hbk&R&=Ur*1{Fr}RjE3jAkU@^8G0t4j=EmYFhjL&g1>v-cr(b__#io0Fh2El_=!wZv<cfOBL?e$d3==1'
    b'cQm+ok<>MMOAOdS2%1*2Uu%-tw)!h&rrA>n$5HEUh~@K8E_4(V)D0Z1dHiIJ`@y_K-t-U|s@e6e1n@(f&;$EWd)HO0<F47Jr`Iuo=)4N5(I>T+U6$QOtkLGe'
    b'%SJNu+3=@<@AQ&OI!l!by8IxOy+868X<xiYdo6HVRE0^7EGAKPuIEhofCz<+0CXgEPIf;g4>1|uL#!MT(okBA6sSb>9O9j>O2E`VaS+|M9EBDXZCbll<A*e|'
    b'o5YypGFE?qRLK>Pk6m&{DS5Y-PhC0eE&w7%ulmF?)(KWP^@sfJey4w;ATIjvTVdGSp)pd_EL+{yI<l)cA-i8zFSeB1`i}%CfQ-&Kso!RX-*-Y^YTXb85t7&X'
    b'vQ9Qly5I%w<W4d`pq()iX-;*brFb!WCki=9=>|4JI<9Z+Grts|qzj52=KzN`06-=Q{#e+s=N!!oWc@DCPVWki6Q|vGYX+^x+CM7=i55u#b}1Su0khHV|2&h<'
    b'd=|kKHUt^EU`4>s66eYmcx>Y9)B5n)!Hx4Cn)w$3rXq^U&BtoV+N9#D-X^&mDk2z{T0G)F#5{tyLjxFd0Q5ILRhZHH^J(~oHlN(v*g^xzK2RCV=v9~CT@1x='
    b'-l$DRMqUY4f3@8Ow*Ehi&Eg^TVMXcT-5=GORJfjwdhN?B#u3W^;ftJ9jLO?3Txbu<hg3U&qGWQ_-|PXzAUh!@`Bsdn>N(|sM}XJpt~kD782oDZDwpS)A#%}G'
    b'trY4Fzy|x4eYD0Hm3V6rdU`eFOh2mwWlt$KX{qRG=!i46k@Pq#W6eBIYVo@~-d5lK+>Mc~4dujoIG<TebMai==dcM}&1{KeFwkvIDh=dF{S9gCnf~Ggq*Sg>'
    b'(xue(@`~{c_-ya&1Imk^SU8w|&{X2dWe5<Tx|ThjrgQxpDWb&+pl#HK^z2oRI`6uqzOsRDrE$K?G%h+Z-AcqpiK9H)Upk<oBj)dE9DPXZiSoBSB?TA(A~K-Q'
    b'&&xZO0kGZj7~Y>_H`?hC#4~?kh|6z<fM0%_-X~C6VXTS;H6P`9lhahc6t)*#{oHS7gfJ5f<`;qE;)D6;gu}9+sq%v?)~Sd4Hej@w9IQA!lkK7cCC-tkNP{T`'
    b'w%b3t-kuJ+lI)TlA|cq;PTkT*V5L&0$9n6b>=W6YFS>E>;Fj}R*NloPk}&NfKoNk_V-XKhliO)n_VYWY4{%oCOxAjklVZAOrln|R?am;YFDRH0zqWDq9FtA-'
    b'g`wDyrYDOZZW<zQEHTr=>|W+DFmF5fi&1VUoCFfq{1p-&_3GB)3%rYJHv7_8dg2A+M@2Fymm`0l1Z9vecA)}n9$@6bQLdsWCXl*06|QO>i|dtCi3mf1q&n;7'
    b'WW)$jjvh;5_7bzm5ckJZoFcWEFVwOqH4bRbZFfpBP>ni4_~;b-Pt9}5d(D9uk@Fn2K1gPC3F*sp5a&p#s0bPaqRpm~-Fb5!)+!Cl4dK3bwrL2j+DGW+{Bq`k'
    b'HD@#H4pRuIcAU{_$aXFerxJVj@|TuMC%iiDtX7kol$rVmNyPoWHt;q_C{WOV^kU5G3Ce-t5D|*_abqR}xwFbN?bfcM6V=J*dV6`v3r^sNn%8@*gtGN5qrs;!'
    b'4t&x1*)bghW>pMoX~r4#|I}=`m({H(s+>xE@}jI7(f>p;s>RyYX2t(pz~yB_7YA?Iv|JBGI@Z$@FKEMfZ_BNBOp2cSd)iN5r0e0M!N-w4ahXi;LMV~5n7U`C'
    b'7f#dwFwI4tg6H3q{LU|>yajf9zF2F~5DAz9)^3BSnb!V;J#{e33!HM@`<n$j4O;1@y^_*)$&3oPMyK9pJr_aE`Gr~!7!k|PU0=WLEEhc7?Kocj?qX6*hWhwl'
    b'b3GD?4tAG1evsHKq45&H*)CJ$+jF0y#6tQqsY}rEwe1etj>Z8B{q1lm-xb8WVZ>x!NlpxPu}Pp7ywJBOi(Q`tq5?GF#6JOOoUxDZ7k5@Ind}ag;KEU*_A62r'
    b'-C0co69fD7{?zdSb?r`RQ+0~!k0aJ%BTWLb2Z0mYCgLA6=z!qdHPVY)s}jd(cfY9w*yGogxHzdKMJMmXmST{2tA?u(U4b%2TF6K!<!5mO!P?Q@Ko3r$WJk&d'
    b'P&bWvv1B&B29}q3Y-$ECWzdg~e7@qdG>t|C*1gHn8x=^a6X($gr3RmZtkZL^k@+~IcuAS0sUOU^k1+*SHK(zKQBo~!YQSJ<&P9VFix%iG9AzP#XadE!+<>-6'
    b'uq0NVWO<J~`;sHwnW45s)_PMkS?22agmqm=b0SPWi=ZoBLaz2mywn?B1jc~BVoq+1g#j?=^10sSmafy&f!X|f6)ZUg#>xH%m`6&=0!j>sBQ}PV7mnYOV6b_&'
    b'CXLEctx@lluF;0I%$}Hb*D?37Te{HqwVdCPjgwh@CReOi+P+aUHJQqJ7?N?@Pe@Obgn*lAa2abk`R?1iSRz=MxH2pLxoTMFQsK%Eri_e$_8J;6A8Pj}#`cdp'
    b'z?wYCPK<=K+&cIH1MmY5bDQ;t+vFZr0s@ogy20rSBlqmb`ebZL|5g%Tc2TQ|XKdx72Ssc9h}uy-Fqm$9#!__?33+&pW~vi7u;g7{=^&|3Mdu4uoF%{YB3|!v'
    b'U9>$ngIM+0H0xiv+wj9*7&FW$C$p|C8+}W7bM=5UK*6l^k(g?tR?|v-vXL+3LPF7custA82ict4NfNqDyv<h0tGz^g{g6y_g1;9p5{*CiOPJRotZ-My&M2yu'
    b'CPVqMjpT|LH*O(lZx?cQ$qn6$`1zS}fFu6Udmb@sv<KZ@Tvbrx`2GsD+Od6?BrvNnR~*|4y;=!t1OySNiOEA$fL<nqL*+<;vdsUuW|)@rAR=0RSm&VGXKKc8'
    b'bme)09HjuL)WG*~e_Mmjd?2krB6ggkHV?A}JsDn0i{-rpqb&kdg3?{rRDYH8HM@f{F{XsfYPI|eo{(du)ui{`yi97CA61tNxb;>?)b?P@t$^8X(7*|T(;CjM'
    b'^qtUQc;gB}*E1Ac9j1OXQMiNqY^WHy-DvF=B?^gSy&DEq*p|p%9VVeZueiWzqwhza$U$#mm$Uc7Vh<TNM$DRdv)w;Rf@5rvpOnckCt`AYD^0z;v%s)^w-rM^'
    b'XxB!k81#V;PyjW1M8Y0N{}g-N?0u4m-cB^s$4)^nR%004Gnj<MRlDL-2lw2LZR5I6|AcuqA=GqIx`t|cq_7L71X9Iao3_tfWyv7-Y$izMPLEf1J(9DF6~L;L'
    b'4)2WF?3Bx59)?;vkdYodOBO%%1)#l#B`WHGsaVGi6^+?m$UPsO@HD-J3Pe5#!3Iq)MgT+rtC%b8!-_|l%%63*>)*-F?(BQ10@m9?3Zcqhcg{|IbQ0OLITV(J'
    b'&``8+#OOFwNW)h~Hi?<_sDdvF)8D?t^-e$)%rdKRp=g^B8%|Bwa9EgSbpK{aJ#^e1arUAdbuEW;%;3P;u^1qvOoJ|pyrrfJ)#R;nWc2Lk<NBP0YNmD&p^_=j'
    b'FKxLQ7jYuw+E{_4Y^xcnY}nqT`;U8=KM*4lyyJYzab%4^<Z|Xzr`^xRNFXgS?KHI!iA9sudG;ZMypkj!(?6f=2A}E2;8SiA8mVK=dSQrbywIOJzj{Z+1ZVNJ'
    b'+@!e8f@7v!)8&9PdOW9s<wj5o!tJ)!n5bj9_|LG*c}>-Ns$6%;qM_n>e1JB#tIy95mg*48zuSR*hI>l`{24)6rCK)V1DU(hlk$)HSZBFrk&)&h#B{9j#Lp#P'
    b'*W_he0-0vSN-@BN`=ydjmI^YrcOc6?U&|(nx-WyaMox5);tmDly?uQY(~}lVHtCU#z|lYA+vC#TR=v$mL7`X??X!1aYSug9MjG!45xa5-0&;ek`%?kDyo)&v'
    b'EA!NZU2Q4)0Bj2BIWlSJ*UsdBV#m$Xag}No;N9f6`DBf7Twdc(zO<4-4a9dwNd~~vH7&IA1XyjSs9BVwL(Y7MxWbUv6F{Pd1~RN$BfIK~^2J-3%Mi*9Cem3;'
    b'p&Va+<QSod<+y$0NqP1^M(Qblqmygzp>=hkdpPt;mO=o;FN<gl9;G<V{vl5grt>kbsx-a^`#p@~_8GwU0RbmxSmk|>=??*ra|`Sx;ckx*F#XDtP}3(SxNog{'
    b'f)X#aXISVQJA5SrI7e{{x#gRTk!j7f!~_B8mi2zmYa}!E9wchP<ocsPVpa1HiH*&mzIn@A*K`o#*fghAgk)Q!rI)8lV%Wp8CA;VlN!wvJa`TX=S7q>TB9{XQ'
    b'wma!qL#c;jw&^DVNXJVCt8ow?fbxf}NpY5t%Pz})f8b7Vxz@r`tsy%WEP0c$bJWWZ6{IRt^QuvP$#2EEuP$-T4xDerxx1>0`h#;q6-9;RSo;q~3)YQrtxr%c'
    b'ldqEa|F|5)vKo7q@e5MJo!3)}+{9=;r_*@u!~n=>BJ{-oNJetS4ruwn^FnF|g%6N*kE@C79FZ;xXV3jA>XU+UYQk-I$^bsRvQ{sq-vZ`VodvQd8i-jNx7%x$'
    b'n!PPQZ99TtE@GCe|6A0gI3<hWfJ3I^I4F-<h#<g*Cz*Gd0ZSJvklu2?e2vn`NAr}}UuQjv|L7Y==4EH4^E1sx6ABImU`=#b<S(XUKdhM1u}TgI1*OPnWKalh'
    b'Dnct?#6Ws=k=N{8MMku$*87Dg-b<VH340)Vr97FXt1XFzFPP93m=s%(#g8k|QOKd=%??N_bROkL$Xq$Wo&lStbMUSXH1MaI&4`1NdF#*{5k8-ZV{pfTgVLq5'
    b'%pvfxEds@=#_fVUAna6L17G(6%$U&;1uN;C)PhQfwX$A>or;(QXbsg&L*J8;mbWp4u)r3NKRhS=kpau=mSo?|)nnUKaoA;N&l4K+wLyQqw`Q}9hyiFSxCWTG'
    b'3vdDP9~8t6s{CNqK{nryLVZ(wnEWpXvh3`|66>j11=_|QtAlpZ%U?^VU+gt6K*+W6y^BNE3SlfrY~kC)bwgvL^Pd<)djK*ch`S&Ra<U2^05A~tmd0}gQr69T'
    b'o{*GgBow8EPT4YY$i7bz;^d~&5sXZQp_u-$@_dRJUu8lD11q_tQw%O%;9=LQmAB79uS)iYYBsmmn(uju7sZ~mm9uo((1n#1evWSNYpwz<DUoM`H!bRihT3+u'
    b'Au|SbA&|io6HNsVSU--g-WK8Ju+JmVZ<@6?fjFF-=YU!@-&Sq{A8cY<NuW$OEx6KObm0^^729fTiij}*OB0niCCU~e!w2+ylhRq?sfOxO-T`xYWPP?o8qQv`'
    b'dW2P@B5~eQsAO|}^Oaj+rXw^>vr*XhWxWtokq#E#YlpD&Wm!E_z9egli<Ux57pwpPNYN>UXJon!kL}|Dj+(<SB`{7XOP`4bzrXlYkYxZuw@AIA!-oI~TdE@R'
    b'yl{mQ+L_yq(vckc?zd&yuDN=razpxuQm34x@}red4&9y7PytWnh!M6Y-Wxf9%bg?z^oISt7Jx^6zD!!@$@j0X`vtO~uj6#-HpZ}K{<gfH%(xevc(lw?#od&H'
    b'qwg~lAq_Zb_j*w>!_4^jPVj4%Gn#_Xl1>uJ0IqZq_c<iKCwzy~+Tztm+Y-+oIj;Ex6%w=c3l9>p9{|17_PJT!C5`?J@U$gVTiabBF37?|Yu!h^8li6Dx}B*{'
    b'`6lduWl4ADnuXm^=lTWAV;w5=4j4qp-^^3uKpd86d+dIX&Y5@d=v#QP_OE-)Oj)^dbjI9m)I~;{x4x-jLW0aWiht!2(X41t;;{&JY(1DKE3CSaMx`{%hnEWL'
    b'>7-dudSpK|oO8(3-C*cUx~JAAap=ie8gFERy#X>{2^Yd!XQ~VPrljpWAfH!F%jxz)sODFqbkP4=CU5&opBar;3fcy1+XK`0ih17wUzMs=Yd+nf4M)TEb(6>q'
    b'nJS_+O<Rz#?#Oa?kh@&LN17Bn=LeXoasxSW<lV8AaU@hks|4q0<QlK1dWN+%Z526;;}DQO)ilEhIq-Po-~`&f_uYH!7ERj_LcA_IhpTRY9iy;U_fFfat6~fo'
    b'JbanJmaosZl9ze60n5Anc?%fGB|yu-Pjj?v#n8b#fs`q5b~Qv>Bt;c%eorEpK7amjCaY#hs^$U0|0L0C{v_-Y!o4UXSu_<FF|AKjpm>l1rp8gpmoXo<Te^2N'
    b'!-*@V%_f@#R~5nc@e<#NgHN9x<36wtPd+Ua^~NEcLJ1kh^U$sVQxXCpLs`~=$@*r^J=UGHeU(w-fr^DI+pqso8dD(U{$t+hBI;83pu>T)jjOXTWE8!`&jRNS'
    b'yaEl}(QUXW`cLwM8PEfbc(*2y%#s%EbUrueXAc)LK{O1k8D^9d2Hi#i|6?v}J0xgVJ<P)wt?)%$(&2yZ(yoOYt*M7;a;E*^IS~kYk)7fpW}`K+{gv1$s4Bn_'
    b'$HAjTTRk*>S}X8O|0!Vv>tL#!govdN$n_$wC_BWciBB~SquQ;hnccqs=wPrBdXO9oy-qw6yyag@r!{+?x>6Dg1G%$+w$J2_Kg|_`o$sMN?KV8OR;iPvUFC)y'
    b'bZgn|>N@oWebtio{-HtRnJ)5&Pr<$Zlve_s{=1#c_IX}tZ=zz#KaH<t#G9V5DtZX)WwCF^54VP|CpSmb=;(hj_)G}dQo_gLZs3iTs%XKV;&evk7Lvz(l#0Sf'
    b'zjifDh~+U>?&f{)g&Lx-5Cb!2Q|yxSc+mibr><+;ax|iP{Twp-tAOBSIl+PnC<%iZ%+=Q3BomVgApe&rOOnpvXJo^8N?^rIIEWk0Da=eixo-I*VMusMwfkcN'
    b'Iw8rCS^NAGBIq0ux1ZI^VBiHDj%akhD#bg1N{{HRI5Gscsk(otwg##oK+MURM^&VWk>}z8a(GXDYQ}9~nF0<%Fn<P-UdUgLN&8>nUmy7f?)q-uE8_mjQ@ErP'
    b'0I}MP8U?YaiSS)~+#5VSR}e@DVb&N<^mCy3ahX&uf^DUIkM*AZvrqb3%j!Ol9TZf6p$<F%Ef}oexvbEA`Gz&)&=LvcJ5)=8>pB#IvNG0F-efr;p)$9z(UH-?'
    b'OAaAxJYeH|Kj_(p+_}%~e1E=_m5Ea*2E4g@BlwX&gQ5rrf&@Traq55xJ^S?`SIuywlw3tD0~hVhWs&k@(sk?f9j*rG`#J;tjj^e(Qh#Q&#6Ie1Lb$0jzTyK^'
    b'bWyN3JJq0(Omsse^@t7VoKdyI=V<p`-bV9$K<`B4(j>_@Z5o3GdMKVIR~P;d-DBKNPCd&l_lvs@?Fu;|c-A+<j6Mk~KCpKrcHZ*yb+YquFjAH)peyH<*w>pK'
    b'^J0xhxl)v+#UG?u%2ecFcT7NoZ1k3mRF?wTBtlD;imUy6hF}giJ9+{QU#L9wx5B)wPOnl`G33wPsrE4m_gePf^EC4&zwBq2?paGvh5|NfJ^Mw0>ex~^n**gq'
    b'=gXXO!;m;w^ze0)S}V!_@f+rf;>LP&goMJMBvG71S^)+k6&-j>OE{*++NuqY<%p1vOZihP5jv_=A^F6R6Ft`V7jgU9v1Nd3r$#)<S^elT472xzA!LV|r<1h6'
    b'!fMvC@<gW(;)oMAYotI+szgg<WYq%Ut`kCn8`tspP-2#wx3~)#H}FQnl3w4U5R<JBrMuAqNcyVI168~x<Pl_bbjp9NC(Bg98&B)WDmV)VQfftxAek?Du+uRB'
    b'm#q&eg6;rxSJZ31z_$Gq7ty1K+u_G^wiql<8b|K#lSy<v>|%rm^J!>~nToye0XJv429qEb@1pcUX*979lj)7Rhyh;Dd4q)~aqA^aKT<i75j~rlc!+iG+dCYe'
    b'qqVOoX*_BNmmV0;K3P&I*5%}ygK2|JhGdI^49<!xeWCU!X3635Jv{qHitwMW+Vtymec&;{_)_(_pUP&pG=^odhI<mGx0_B3Mp0RBMLsjQgyhnJybr<HavmZ4'
    b'B@~3cm68<)EL$OJ@ZOeV3IGnAGFEG?^Aeb17M2RAp6Ersx<or3@y1NtB>jB&enCMtVT|X<L1WG5#U0&Lxezv`-??N~^mx``D5&fLYP}Ew>(0e8ZlvWTMT=?i'
    b'q}vbAa-@~`bsoK^Qt+#9C9=und<9*v^{8#pq2bAAIeET_tWrHjNIsw>!hiy>hhk)`eBd*wp2I%<9>A_}Y5j_Su4MQsH`mPRq$<h~A%x~7yJ@^8L^>3(p?f%a'
    b'GftKZ<hDKRS#=`;ZY3*HdrwUJw$<dK_SH7p=X}@Sn~scuB8Tfhvmx?kym+g#J!IWFxW{Nmm!d}^33TF(s_q7|e-z$u{(&%l0f40b)`-HpcWL|9&9K3mg{+8n'
    b'U96cbm{Xw?gBo@HaGR<Hgi`;d3LEBqHmsO=m^DYqa!3GmiNBN^5I!2@F?g*?MwJW*o=4Xu{z7n>y#lb-jjcNmm(ksz?ko)>wqIK;gxDgAmtess*%^957iU-f'
    b'!FtAQkiJiVEt3Z5V7ARidW|64rbDiQom)ytCP!vtYD)q+p*@R?b#r0T4~{0gc#pGR|D+1hJsX7o4TtS(vW+27*E_FsDqoIPQKoqT{P|^c1P<Vb(>{ocw(aU`'
    b'1*gj<tT?J~VhGrD6mrfP`jK60s01avKYxtsiFwgS#<)Thwgp@?E0JS(XP}LDjOgPwn>=qIwRq5rOM*r^$?-a@q{h-JAGX@A84prz+`M&(xx@vKbU^c8e?aMz'
    b'?iwm$J0w2VSgOh$&0bU_hdAZUN#Yr;ssEZIAR{$x+`P~3699Ze%oozo3EClW_g*AWK7|kUE}Y_9s-%R9f!IgGSp5L6En=qu!_wlJZcJp3#$ycgkG>>$-lhZN'
    b'WE@w_xMhb@_mKJN9Am6pzrm&B2uADxEWT-8q5kc*C&-87<&>O<%Bqb8*Cv{PEoON$bJ?Z!s2HhCYt$=jM)6Oi_^%^2Jd#wBdif1T=tQ4Z8j^l~Y-$(GSkBj2'
    b'e-5MS2WpI4OwMPrA&JkGkvbY86f|&jLdHP}u5uBPFywhuR78RptMC2*hqbznthfO&eo?*5bX$HF8OA>Q@$}uZ_-<citbnE1FzR|%t`L_@1(+!A^5@8vdi-Fc'
    b'ur@r|eqE5gV!Hm(i9TC%8PC%=g`FXPE`83$-YmS-4Da^In>AgSQ~XS}&n{va)fApb>J(JiTJ)yo8i;!OzTKXM;|Y^?D=phC>Bg{jqtY%ZCGL~FsUxJ>Q)InT'
    b'(yrNgYA$Ut0ce+mvwUB}4|C}d#^EpRcCo$uOkbWxn;cZ2u11&5t8LM9NGWi@{4WsSFp2%1=cX?5$V;fm9E>mEF%&#+{WA77i8>v#=>A?#Ay5IOSu>-N_2;}g'
    b'TLA=vvg3`P`|+yXM~2(6<Y1)`CNbw}!NM+EfNF&7{|nn~+kIVs(_BwsYPWlot(Ax#7TH9=4<qadeslb6`vtDcG}>Tcp!Fl`%onrYt4QB^Z8M&X;?!k@3Lfl>'
    b'q%Rc8G%OEllwBSD0M6xYM1!un?-Ucnr)OZ4PH&wY@{c(nfXBk&9m}P^Rn{SO2js$HT$=(5D?7&r(=b9H#u3G_^85oo2X&Tn2QU;w)AG62-mfj1&L6Qu0H#0~'
    b'y6kklE6N-KWM;Udh^|>Us;b~{O<%CV*-hIbXizoUU$sx?y!I?Orz4`=C2v634hc02u&rya8_#$&a=+a|BRUUrxF>Y7eCN4jJ394JF7pybIE*#op?v;B7XRK*'
    b'sqgaAucv(sh8!BvUDYuX2*wn9r--Z}a<JbZt2_~*YVlIfOewA+Axdc!si-UdnE7xDc&qPWG&JSsOM3deD=H|c>*lpKSva$#eJ>pB6_M;xxjUSAPbOycJHghy'
    b'g2EE`M?4U$&=)}iz%jVyuc&#ksrG5Bs!|eOY}=q|Q`2g)Lu&)!`xnC$`&T@Jv5%?!mpgE2@Y4}Wx_G626f`YbpIR!;o+1Q$y&^-E_FBJY#8V-eVc4{<Z$02X'
    b'T9S43(W277H^{wTKAzLZoUG4}EHlp}H^lzC7e7<8J!MGSXJv2{AC!x^^0Wa99?$0#z8^R3bw>O@;)J(pJ*y%io!f#C#34oN_NK9-cMMT#8ZlR@Fzs?k_k`XM'
    b'K9vO@sKyEW>{o;Kso6tKMJ(i%uA89OfX^~QF-zpP;YDQhJ*K%x%LyHj2L_`6{V=(I2`_qO<okS_qkI~Q`oZv(?~<__GUqH}sFp2F*}hE^tJX1C+NFF9hO3~~'
    b'XFb4RAiIX?sb-&w4iRKBfuYBZrQfdfW6n$x=-MKINuOX7j)>FiO+k!+PG$0JOE_adX0Eb}JOgBmS#^sqe0zFf8M!u4%TZ!yH8Z|_hPsjg6()6(&t*_a&nSo8'
    b'#k;ZOyAE(!cT%U@1yc3dVQrv2?GWfgP~-)jLyT$^g&j%uIkO<iHF=|zh6@^5?XoK=Y)=?<t9gzu$vSE{L7+%Zrhn*)b(gEZ8>b*2sXz^>85R<mbIH7vls1zM'
    b'+I!i2_WN_d918t<wxA1f2zxLaiyUW7M!?S!e3h}tR`3<CmR5xM(i?pBqrM(2h7D(I<U#RHOT~8-GHc8;RLu-L*s-z!aDa>&xb>f6om>++EyR6zlya8BZ(@cj'
    b'8Uz$0xm|R!eXTf6=9#nFrB7{MC^WG4sBex4@#xZe`Wis4re_G3d(*Sz<Z=24_q;KE=XE{hC^FUDB0Basj#-zs1O=}v)OHE~x2Sah3Sp<j(1ksXL#{tAjV0j_'
    b'ZWHC8WkQcel<qN~n<QV|X5xfE+n=&YsIeain^oH@Bzq|7Wl7S_Bf_7Q0L9-S(L4_TrQ&Dc0PSW7l@^z4u6fLcA?~yJxtuQ5XaZslkK4jH)?LYwg#Tty+WZ%q'
    b'CTVn_CxiZ13<ZHKMQk%ptbiBQP4$oUSViUAn9rn4c~Xfax!nv3!87#_q%7+tuPu}7qs8z<>=TtsS|#){QWAEg#2%6HXCjd#JxUH>h3|`*)2Xc(hKakQ^6==`'
    b'_}b#Ox_V5z(7?O<nkC0G+<^<3W$GC=S(Ojc!#<qEKHIQMqc3$hD`!VrkI65@z_E@(a-lq5MTQftqDaa$8@u;IX3%9fZ6(AGmK}}en0Ee|OX#9(sr94BqB?^$'
    b'GUgW&3fVD#6?$rVaF+({FBcbMzhFl|uh=2EHvtS)m8s}Co3xs}8hJGAiw}tp!b`AH^v)b+E*Zr0SJXrK4a~{wA1`t{V!i3U;4T9XOE>CA@I9@KjZukjg7Edi'
    b'Yzp*F+y3PmSkrnQ>20r4XSjT{BwwJ@S`K$?+$RNUdjUiPY9VP3WxqWN^3!;aN{06?;mLZr`7iESAS2gj#kCyT-4Pd@ArfP{VV27y8=T``8}8wM>eUYSx$Tv-'
    b'2!{xZM&r<u&TZhsGWAlaJ#NRmX;JZeKfCuIx5q_!QlxwWwrv%?UwEXJ(eam*eFF~Ye}YJt(X&%<+EY`8@o35@P?oXLCXoE8fYy;AuBjj5_F^!ZiN^5>KR|~`'
    b'E$r5Xee=e@`~Vdm?~jDUnQ*DbY|~5b(`T}Zht4}!#PIgJ5kfA(7jle-79Iym1BRUzOVc&*Y@C+ncSDVkJ?}m~rx|Y%SM1Aex#%m>mZ7gSX8TDx?$zxs{hZfE'
    b'^Tu?;|3c6I`D$ZVFp>YtVkms^5`g<eji65pboB0VO3~>mD9JZ;D!9Zrp}^MZ*@3z81?X50Mq!{B)$7#>SUeOl??s117|(QHsC+~xfgVYX7RX^uJ6MjLs1qgV'
    b'BR7E;zOEHozyBh)3faGVNuGO~r{2Pnwa1+wLp?KgR-gYdL&23qIsUk2p5R{+6D}ioZ!{wzIWpYwrJ<KuHb<8%fc#LbSG1wrYmYfb0sA(C-acq_Lj0z-k-fbc'
    b'ohKE1yO=+tm0huFPx^>Yp8_q^lU?%rNpWZHaOoQu#8s!zA&7GVRJt5a@*o+XZ$Jttk7zH~&rf*6O1R+xR{>E8bZWSBIjCTftx1oe$M2*%3;2Z#IN2v<o-ZvD'
    b'f<+V}Y<S!=?P}J#Bthwa<(AL+NZ_sOuAKrhYXqL8_&g4|#eK+-3us0HC%Nu*D)W2k(tx(CTShPkKi_OP4|J8f14<=BjkRin0ZvU*!f@C`|BnvS1!;LOk2GYS'
    b'%{-2D)Ve@nm(A>x-6X7gfGL8?QGlY7kDs0P;nP?nmR?Sv&ip>f+5jnJM?!eh^4~Z0@}N?AJt}V)sB9~($Lc)b0qGx$CV|Y_4{|0A00-Y=W}$q2`7)?AIuyOG'
    b'3s(8Xpo;5B(6TZ$cWK}7*Qt^gcL>!$*sU9c;exDpmoYmU?&S`HB9x+EJ{yfp0=SPQTKUNsIlnUrlwCEg8GQOXzM|_Tr#&0v@t;H%!FXu6Nc82&#%?VIG1VV`'
    b'+>pORWTUhTSFI+D#A`-yUYE<kNC3tvsKN`hOZ;2z)BLSMfwl9NOJ4Yyz{;fC+(0lgrYZd$s7|7zBcM8hr>hDiVVmgxrawa~-tM8wik`tg%ik12Rf9Su=X$>p'
    b'?xrY{CDk1Mi@!Epp3-QHAUPrj$@I$gQ)y?)nbwxN3W^8fk9q7z1aV^J@5J6=!^#nl;O8t#JYh(f);mXvb8Y|;ZOF$&99wf@M`j6u&>a-gJ)ZW5kIn6&kjimY'
    b'sNRFIsOr1GBUI*nu(jSlgg|Teh@Pq}GDF>w$Q8-#pcyn0C~53hVwa2=AxcLHhyTTskp5*vG2eBJ!_SAion=`>(3Du|`~W9JL?YfEB)!y$26p>~LG#cc0@N2r'
    b'_KtPrmspiRT5~n$rV+O^xgS2oM?`nO4@E1VxWa34AH@&1>lO3<K5^GK6|hts=nt%;jX*a3gQM6G%t@;9#yb3e+d8+HPi7oxPf!u?HeGN5??e$T2mx!abcE0V'
    b'W0)yJ+bi(aDSBL99L=9&wObT@TReYcn#ezX@ATP}FON_Io35t*#lAP^5L63sE7IaT!0)$qn{*FAuPLg1&nfkyv(-aAg{NEhbIug}L;JW4RygmUNvUWzq-bvT'
    b'OS9OYN{3%1gHOmb*es8r0YI^+r&=oLQ5ay#Fg^i;LcneAyxoEC3&ZYT*Q;sGp6_>fclkk}ij#+x^{aqTW|AV^;bgZ}dJEU!Havs#ijJ$=FpfYN`@>By;I*G#'
    b'IOchT<!rfI5!$l{lpOJOqEB5`gJ_2h_OtiL`tTYBCz?-h2>X}w3p_IP^x)Du4cXi2>g`!mZrxa<LIze+ldnykR|OCA8v*j=#*^0}_Tq6NQ3OELmbc5zG8JRY'
    b'<x6XEIx^u<03c}VYt;0%p|^|U#4tF>&?qbAYrTiAnjey@Tyn60j|0@nw~JZ>5#3sHn*Je-Dz@e68&n&6d@i+%O(}<)A20Fs3oh@gaW~7L+}gR!NgMyi$e^xX'
    b'WA1@Gb~)=_r1<iiFMMR8A}0=IaC2e4fD_FyIq2n<D!qQ$9Sm*uftl5WV4(oR7+gGvHV<BoaTeG)x#NPgX%4{gtyvmu<q866+hzUA(lR29QE}1(&c(%Q9(%4@'
    b'%5K6|agFVyt#qQ1wH?1#c8sq3mvJ06`v|_$*FV$K26Z)PuH)!+o4tpDNiz|FuN!kb{cf<8`F@K8-kU|DtezZBt<PZ@37l{AZSqo^*a%Y6VTYSs*$0r2gB%^('
    b'6n+x92{!{BkL*Y;d5e97Ju<7$(vomLTi@Pv@od0V+Zh3cGU6FDOvR>3*9i))Vl)T&R^DRfRO|65MCa~x;XnZQq5@ZU6GHun0Htw?tp}51yx*Io8tXlhS9pgj'
    b'cK2l~GY@}6wKV+k%HvGI#nXyv4Y83_M#Z}6eGBl{*R-{P4eEsK&5B`|hfzu4>iHe9XLF^SmIlQ7V|Jzn&wTO!*`*(Q9v=(T@P=+EIuUsPv~1WKxNblk)Y(Y}'
    b'f-q1(oHqX1aJO9^2jdb)iVEnC=)W%JYR8|`9%9p2w3TO%;pcTKvAKM7aMADA%Tk6de7}7djIHaae?}8r(G@-9fGNjPc3}Aw#tm@aM@XvPBr8%!DO2;?Qm#(b'
    b'>f367(RA;~kQ(I9{?@FN3h90vhe#os7qd;9>_t^%4+<Fe0tL*|xmF&pjF!oYYp~Hd(vM$4CW}92qRO07fDUx)37n%`FS0Kn!_=k4#@-BVoD(W*jbldFn<Jg+'
    b'_X0mRZfLsyBi8i2s-CF$gwqq9i{yeWsL@RyPu!rZV#F<Rs#E>!&B3#22MvQy$rAVMtTJAB!-dF&y$vg#$DOM_bfEgW<ir}Ro&(1LiJyuYC2*>=+B>*MJpgm#'
    b'4w~99bEpj!sNHOPy})H5N`SrO9vzVW$?=}HFtXv(A7uDi%j1?0AP*B4o{`;RPm$t+`SCYW_GEr8$8KoNa(d%G{;nCwv~8_A`W#$dfN|3A=+ywGd_(+to4t56'
    b'n)in1!Q+BHYNU{U(air5o)1OD2%<q8GLmmWW7DP43?qoBE$!i8`iU3~DH|*gbO29-%S$ku)>*P{7&>Pr#Sko8{|QT}Va0{9q53Lc0c%-Un+?8IdCQthvk9y5'
    b'`Zv=o3Sys_p+EHlzkUfM-Zx>F1Ie%`WO>o(q$EV2=zypWx3sUw^9I%<5Yk3ENZrP~oDO(fQJ~{kMGyK$n&a|BQ<OD6?h-`?GG-j~bte}5UdnOhT$#zr#|s;y'
    b'S~E9H$8h}+yeB&HiCdc)Bcgln5{GJW@1>|-qme8Nd5?C>Ntl7j;x<1}6$%jgBD~D`;puWz6mvZ0pkqA=&!&3Di^%S!C9Wunz#XD>v(gCmiuji}B{)Zbwes)Q'
    b'1BCP;3teg$T6wY37U$-Z43LgS1y@_gb$UJn@pO(9#{dJ-dz-iQo2ia$`SKz{dIJd+izPSNj)$C|X1kFknp3#iN#p+)ATGI1xg`)~6hrZ_&l*o5e!1}DV9RMz'
    b'Iqt@l9+t<_P|8u3Ii`|zHbC?ZvXJ0_x8&t%YoGrLWst^*4d=7%i{)JXN+%ppJGfinL2DM~QAnj5f{~_&dPBJAfm9|)H3e6P{x1Jf_>~UX(-aFvzO+(zs$OG^'
    b'?J61|bN6Tb3H;fL%nRdsK?`wge`9CU6`UStTEpQ6TrCZo3n@u%tO=`w!hZ^vcA>b6E%~UC=nbL2+FMOr*0CZ78SR<imQ~$hk4Qm(vKy3p1-aw_>a27KA$N9Y'
    b'9J{`%?E4`0zR_v+#oJPs#1$Y}mzH^YSd_%rYtCN~$3E^Z@0nw8ur|#us+{P9ww>+xao|b*7t7dyQM#;U0egytIY2QmloH+%6TZY>u?FFJD*Y?H0UZ)@P4iSQ'
    b'r<|H$gVozMMbv5Ai_iZrmT9hIOpaAd0*X~s!26qU-<GxXMgJ>F>y<5eaU;6m-Ye;{BwzbBpkU?PBn)P=p*1!gL5kT4zFbYpo^Rp85qt@EPDK9vD2Q+eRwndg'
    b'mvG}5O3XSgv(oX-)$b?tEe4j{eGkn&E7ynSYWyAKO#1}+RS_E5D|a0{;<!{chtLYAd01+R-&4K&)HPMFqB5eOSf-s;ER5ye9l?Nrp#F^+*m+CKmZnm4uzsX~'
    b'n?Vn$etQRUR*KqdXfyxoW2;?A+4^!<Jr_b)+0i2-Q;&<$rstr76U9mo<I>t^P*p<v5UuldQy`CsLqQs<xk7%H>~xAJw!(#qjqi14L*SM1R%>LEaa2cXg;O=^'
    b'0~}f~*uj$rc8m$VJAp1Zn}ybGL@Shulr8A%XX;gVTirmRj+yvoTgGywKChc>%(AW6Su1N*gG9l7pGRd}RVUEKH>4s3`S4Q%%5R8yTQ5;@>vQ4XWQMt}qjA<y'
    b'OUk{mQr><*o?I)Q>(QlCY&uXjpEq0?)LAlwU5)z>{XQ&2W)938hctj1!bsJ?acK}*wmo`PmzoLiyf5_r%Sso=7*x|k_K|P_UNFRK&OFrH{dqgPS4pOLh%As9'
    b'ZHB>K@r&P66mF$%U&SUIrJ41ow`jZU<8i7U#Q9+!*wKYhUv?$WrwpQl_=4cB_vvz&m1@1SQh02FcZiM(e_>&#;di!c7lU`%hMFn|f}dH~=y8$YeXW_rW16Sa'
    b'PGDGLA~jlZlbP>Dlq&Cy<y}WtzL(bhM2h(Y|72wkLYs@Xi~r9I9h{T0;=K*?O7y5Y<q<hcby)Wmn2nU=A4%cAU4QF2Wp94lzhi7uJBUDN>gAxVOt1N2`h~Rq'
    b'Zv!bv7zO6DWd6L0Otffxt3DzB%fSE4HA(_i%Vn#c>-d?2YN~e6n$LFt0VHU%EYl-i_AmK667#S|w*i1wwoytLJT+c6$TkGA;&J?1R8w>GT5<UPvAAvgvByS%'
    b')RJ}((O35xzt=jFzQ^HD_2LRo_ktYx>X+8~4lHZHH(bh6kzJkdQ9LE_u;HTXYu-TopR8B}Hy*H9U=E;NMCB~l%%m%lYyod#1ELV`sWEY1r2skOzsj-3;nZ<V'
    b'H@pLOY95<D0&|~mEO8zzi?M2c5WbhL#4*u$WTu)Z4&)!$fnvWh>8~L1>O?<m21fmUfTL71tsfD!&4r79IU<4=8EEP*F|n2WI`6wrxIY#X@xP*V|3%bjB?SMd'
    b'i7CU*P*qqO>=6wxkW(D<;S&)cSW?h3T=<;pe#_9rf)Pg1l{q!%$+*7-l2!Oa=Car>efaP-2r6durz-YiVGg7rU7)aHE5^Kf!>F1ro7TxP_CJM((fnJ~)k`M>'
    b'0PZIjXb+vc)>nVFF^CvM<+9ohKTqut$enoeSkY3*t>K~W@SXQ(;av#lI;Rd)W-tX)jQB%l&DLUi1Au{R%r6GC_sE@8!APfDC5lF2Al|HQw!pGJM@jBtcB_mY'
    b'*UKm4D({;YcAcmsZ)QASDiDqW?X1=zNJ@sn5{R*nUsP;BLr}oc`Y$&M*IJxhcW(4n7;IovHIx>Q!9E<F%@x;2+8aJz8@?8nOI8sqX}9j+@7W&LL!M@NE@D(F'
    b'yTkk$TFl+Wnh^ve7gi?=1vrdu<f+P-u`}*EUs%i&nceQO+vm@ZHHE^X%(-#)ttJTYfwT>vq6Qj{iE(?Bpu}K2!7YOt`cjVvOL`73v5IUG_y<{evyU>!<<cUR'
    b'*_Cj>k(wBpu+wBaQQ^o05D(ZSs6`&Tp?N31neZLz>bG=B>sH+F^$~<ZBfkcSzz^WSU0$~y-a8j123FlhLf#L*wfGa@jUg?m$}-bp%UTi(-ehy>WZv=NRMgEw'
    b'$oZ(T)uu&zcA4fsGgA82WqB!QFp8s*o!*;p5^zbM=AXKtTE*eV^=oGJrKT4U#m~M0azTt5h<OyjhYphXwN#`c_R3HIDyRunT_feNkhrYw(T}-GXdID{0all>'
    b'*H-E(k1w5TPn4j||M~(Ap;5rUlRRLvl6jIeO!R2m1sA+eHr;2~01>!dF#^AI{V&Ks@fxj3C|KlZ3fg`9ET{W68OZMXfJ~j%g&RU8v^5I&?AJ}wZl#z`i#+FZ'
    b'e)lK~ZH(}ii@$;=tVhx?bKnn-WOn)&W%_ma;JuXqsHomuzKx;U)2#R3nvF3QvSQi!<m&4TH~kq;ntoQuIx;_B`m1h8VeCWt|J{B0qL^g$bgI>a6JV~pSg1w<'
    b'a@dH8IY$*breGFoBI&AwPkNL~Tf*$qZ1h)v<MLr&;elMI2&-gR5hIxzKBUXD`xiRJK%Cq*3IrRaJdy;KBdos&Y9=dzU5G68yMneFESPW&7V>1r+Olw%I0&bq'
    b'LKB-=Tw~PQ^W_&TR~k-F-vljYoP`ICnRbD?Kt+v~Len03BRpHaq{c?{HYmkG5&6ZJGMsl?lhlG*6gc04iA~5w8*%z#)`+PM{S2R%+JDg4XPYSBY2(XrkWBD7'
    b'<&`;+w07bCa|X1{r)hlYtIjipqtXquBbl}n6IYKjwv~k_W~Z4b>mlqvjqyU5CJO^L{i&)~zq(bzK^Sd6Mh#2eD@NG`I(MpiBO9^y;VzgRT<1^3!go|RP`qAy'
    b'VnLxRpX_>^)-i|brbaAfjoR0(LVYkrVkXw*=;z}|gjTy2nbD3Nw?t5b@M-O@l!}sxDS;+E(*$wx8hS7(b-!J_^ufQ?tDdxL%`0a{QN0TzNT^llkTbng5e1My'
    b'A<+^k8pm*OJF@}1@ECfPpojpLCP9EK8hz@EEtkz4=;JTXuXv7Dd)k#Mt$m9G*e^Bpf=l>9&ARPe_UR{g{Ep`A1DQ%hhusQnl*r1%{LctGr<?!R34+ykVroKP'
    b'aXI4(6f?yD;1yNq$lmM3YLw2d>{MJXjGeN41(`U3&LarAj-1nCJmg%{bIt2Q@-@c^v<Ix0dSjGjT}r7Gyv$g<oiK4rPV<asKC5nWD&UW_3^me2dMo$c&GsA`'
    b'lr5ux*oY3On=PB8Jyk@9^K>J%Yqt1)7Fe+p1A7RXDW<P)j#Ke}Kvi&vAZZQlHC5hzoL9l}!t3=gXmuqzZLkIQ$;tE?IxsOYroA~ZV6CIg$;l-pD1ZmUy;xIA'
    b'&cadx<RUa?52R`2cX}5%yk=rGoAZa;qEr+!)ZawVRPdva1&?R_@P@TO=Cm`m(%kq@36*%z9Z*}8cbzZ)#)4JJr(mXypfefm`D-|hilS^2W=)YtP>?6#7$QRX'
    b'd>Y_`c$nDbY1~<jy&7a*IQ|X_4x<+FL&7@(@%!XsPNK((v!fdzOFujs=UMss2aF+_#kfLuE#$C3ba}X+l<XnH!-(Z)-xPYsl%|s34NT#F*xC`kJ40x58xvWx'
    b'>F%5yh3c5uVN7$ey*)H;FI)5ex3?upyp>Gz$XY9x?okOY$-X<h58Fi{|J;;Ei5@qGPd<Z$sBz&snTN%G6Ly-XE-4ZNt8w%^1wO`m0!)XDH67$s3R?n-r*6y*'
    b'9AuI9X}+qiGBO4aOeJs`2d9Nc2`IyNqFUkvfUQ<>(8~A|-TCWWi1Tod-$)6AMa2WaFhY3b7LaWuY&tT$X#U-leNG{=bl7M-<fza>vwR0bIb-r?ks(qP_RMv7'
    b'=$uh#YPv-`9vFDxCg{<#@pbeHqjqp*J0T8b;jlRWjvZv=QKwvX@r%4BYh5*5HM#AP;_}|=bM1N`uNt8A3U8@iImAJ>bOYM`*%<NPHl(|3vEjQr<C+2E<D^D!'
    b'EV=)%@u9`5k8aIv^aMdcSJrDWo7mwMXu=Inn?ceQxi|Tlu7~|!4*0^P(881eKK@#Nnv;oNP5Z+I07pWIFx6^-m@{^RISd9l!nGwgV(Nrio&*|lcWyyKWJyOj'
    b'4?|1=<~T4zWg4TVlGZVd7X`6ci;lj@%;zl*DG%D$S*Bckn*6OH$@^+$DCj^Ohi`D^rs_Nh6Fg+1s$ZpkHUs4en%^&4=z)1NrDyG6_>O~%DHgl=Ic?jmt&p5<'
    b'*X+!kC!Wo!r|SS_jTgG|<je*Not|j;=)Gf_<z<hGhf-EVd-7m<6pda@2Q;Jwfc$9s1<!M1AmUQ#^;R|l#gkaB2eT#f-prJxGf;>dzlEpS2NApo!{X#dWwi&k'
    b'qLvEX#`AneXv`9WUFSn&F9=Kg9$S>T^eh(*>E}gkSvEouTmq|vXMO5p9KsHSh;k&Cc){1091b>uTxQX+O;F8`2UbJuS3#wjCqJt<&9{j>V2`Pi+Oh3Wy4Dem'
    b'=#R4o#y%I;AWi)3Dh|u-!vs)Vv{_R+7d7yQ>Ydnr0t@y87E+E<@txE)y^#{f(&N0V{neaa0OP6vMk4cAuuna<l}h9`sR{2SmNkq9x}Vj&q8R~R!ms>-tvaTy'
    b'{&7U%I*f%!C_E3JSnbe!myM>7m5<WA8Mdq-p}i-Lh^zdU*F23`u{TJP0|G+KTz6({l>6Yik(JpQn7UWiOsal0Rs;~K*v=q*9`8;JH=jVQ?wHegfu{6u#OL5%'
    b'7U#&Gx@F2THO5R&VJvUe&QnTIP+I?plDQ&g_7(yZq#9lxV6>NN{flJzcyUhIRdO1wmF*~fZ8YPSKdNTHcKwGP`y=*guRmvRUIf(Njr|quOoV{8SBmG_Dw0*z'
    b'6y(Y+S|#Ho14}%fQ=Ywoh#J*&6J)+~XOyg!KpP<EKcMS}zBMJ*!vc@(hR&jqQ_9Ta66f)G`~;5TQdop7{1uBijqfxx4LMcypMH#j(n6<$TDk(m-s{o(M!!@h'
    b'<YP=~DsispO00AeMO<5dl!+-X?D)9d{zACqL{GXxtt?l)>*LkDcv_dem*iOKz^|C?^R`pjZHeC+DDG)W^9$ydx@0jw*ko#LmG@E<YxCVi9sDJqRG!LRNC(|e'
    b'zp~6Ndo9E6p}i63j$PYqai!L!GK$%I{N%<<W4JjKeJ<>$k6uiKGI$5V1<&kyS;|Vzr;kLvkcjzAjUf=r#yI#f`;{?gdOmAj4CA_9ca}wrI<_e2t|90%np}u?'
    b'7y6Odt`yym$7XSbkRZ9pJTVta-$hzUl0AK;oiq2<SKp3$HE^7Q?|yLaW~#o3q6Tt>g%Jyy*T9c&v7~wLH_UYK#x6td8~bo#?Cc(EMWfg1LteP}V3uiYk5~CE'
    b'vG2}xm0K*l!}+p)QPSoO{fR9c)AUQR_)j0nq+NHb;RV#}S5o|i6t=yf=g$u#+r5}U)m*mMvC(0=ROMQ5lXFLRq?Ih?Dt&OwbDxSHvX%*vl9;$SL)@?czI1h`'
    b'kda!r%c}gU<&GG8ZUr7a3msEMhjvv(;Kygs8-Dw1rhPyvJ`gZgsyg33SV0Cu+HH^J{niII2^(0EiuG$d7szR{5rXx;WSj;#)On$w=Q+C!3iUjnpgQ)jA?f|u'
    b'o{4Yi-MdxV!*Zxmh(Fp>DB%_dtM$domT+hj>Z?nvaMbN{b=}IO0S{XN=bQ5+p);zN0Rdjk7p7nQ4}Eq{d;`&Cqf6!OUb<UJH8MaFuc^cYZ;H0>^5+->w)~8I'
    b'o0}}E3-II_&>z>gxxS0QMa#Ai_3F0$QSQZw_9Fv@CL05=PS2_xEz({5Cwrv6EzxvPF|K6SH!catJvSLwhgg!~ECtUJocc}&CiMi4cH{AcQz#l^^W3E^J^rfI'
    b'%UDSJ(sy`W9>3SLzPf=m9x>}-!@-ZQy+biRmviWVbLVqbCDtv=v42M0P-<y8$ZD?a^DVm5t|*ZjOh?!$@65ZC{>|-TaiQB!z@EjdKzw)j58d*-ajBOzsT*aX'
    b'<=|v!yXV2zIt3gac~M)|5!v&nYtWT)8+m`67N9ENHhNJM>N1Ii=Ii{HLJ5WI=&OfH9GTA$MM!@G-2;{5;+otKr75cNZMTML0O3wIY$p3qRS6KdM(?=c2*#^9'
    b'=M~@mMUuUMpc5f}WoI~#F8182lRA#69|3RhR(i)AdV>fl_<7gGG7$=}sr=13Cr)8}qeuih(B55-PWMbqBUKl`jkz+B^z3?PFov1{>{GN253r|a=1Jlt8HL;0'
    b'N_~5bp5eB|1q%<MFsv2nK@D&bpH;hoJoFb^jpv_%Hljp)QyhWP>+$Y~R!AET6xHNH&jHI0K1i38pOs9{(WmW*`s4l1G2W!~`4%S4`QOk8IU<(mckL~shWF?3'
    b'Mpqt**CNtB@oivESjH&O!7zOjU|6EQ55YE(t|t}*){K|dMIdK{L7fBJ5BE1yCW9GBXeevafB{-(qhq*SzEM=cW1T{x1ugQ=TmWYy{$eazE#hbc<2ByAR~~M^'
    b'e1kw7;L|;wg7f0zs<i1Vdf{o*{CCOXA4Z3rbXQv)>_Ceh?cxE+ZEG%vtV{xl5c>6wI!yqEecH++U30N{BMZ1Qd~!atXxe|TqKRIw?oz?Dhi8+G-cluC3G6mU'
    b'!xT5lZr`t}v;;)d`k0$vgtF$HZz%JDbKvNFa_YpeQE4&z?tI=c_j}V21IB;P6{?(x&hn!gjI$bVjz?ovQoCSsLI=>c+Mz%zcbF3ywja}`?>lDM&Do779RJ!|'
    b'uK|L%E>DUIxSZTdCjC@_1b`j0f%M{DnDL7E+V=3uo%2#*l+9K%1Ch<-*gvnj>ZiY%N8O-KLk|u%G}Tq`)c3oCYfxSsv+=A|yH1i5@O49;fF;^<8m(8@e=4pi'
    b'5e8!waP7(8E_>nTNjsU6Tb(f9Xt5im%Mx&&A{$cDTuSr6Ki_`Lx-Qscm8H!%=j{mkurJ>xD1gR*n@jRa#$y9JDxOS`4Ln7FR~^!5%=BCosmTCI*A<E+6g_Xn'
    b'ZNY?2@{tZ^OHR)8>c3a5l&0bvB=u-;NIi1(O8dH`Zw{qKv{AP{9h?yk$(ADLB6sgI5rzIVp|7lYu{Gr1P9!%2t}bOXM?^d1^?`2iY6lGOf<$3BB#1)m*27)3'
    b'<nCh9&0WugDE<%XtN1W{piqErPzfXG`9!umQ_*BV&N&AMi(5>LvmuCFS`${-xVGA}`bqM$h2^xC<aI=-p7-}v6YYiAyxW!kb_jxgEDTNnq1$rGq9J{1joZFV'
    b'+CXaLULH3uN=3Y{@O8^23~Ph(>QQ(hzOVjQpOm+?SmSGJ$(f%#8;K?3A(54*lR4Al`q&A0QdxeIpv@ezxh}`I=uQpGf3n(l?P`YN2jupEa4Ws6DcCj?0}jK#'
    b'n!7Z>Pb?On1POgwOd^(pFa&g3JeVjEfo$p)3v5~wa(+>my*-zg<MRt;kd1XfCOlNgWrCFBZi-~&9V=d7UbmHoyx=H30v{mke;2ds3BNZ_(?cOVRe=0&Y~JTf'
    b'd`anEXAR#x%2vG>T`=P%a1*Eyfnmw;;4!5Z7PG4+8`kh$6Gg{)A!a;S2_>4`tAQ7U9rJ=@hm|8b7S1v_FygH-d91citC!gC_T7=1ZSD`t!f)#ir6#v(Vn67G'
    b'c!MjTw!;A`u0<UX!c?=8M%Ecr<7LM8X@qH=(GG%9!C{d@GIl37#vB4Ei=~yn<z5F)U`Chrl++?K-=0$}{O0-*Hdg&CkfJ7jCk{3$Ue}F{Za_~##+;5uqk#I('
    b'(W~0`8KxaN_Pxas;(xdjp?)U0q-F37zh%p+jpH(_-KH^re)B9%t>61;6U7{d)9cD=n`s*v=U{6TowPUW{y?o~Rs<eE2q86Dbi3ncW{F-Q5j|$|e44=S#SuX^'
    b'r2J$+zQ+<C&eb2}C6I6f<46*AcPTsZbaZ1!$FBDMOiyaiR#iDKoL6G5<UWbMt^J-~FWSS!JQnH&V({G*)1nX{=9%^CJ|L6DBXBn>;;(PeFS1*Pe^8*5BCLVO'
    b'q=PvBJXYx5OVRtw)awnaDVVqF1I<V`L#Iwl?bOM3jvaC2z?f!5C|Nk3#t1|Kx=%N#pLd*up!{y`UZ#yqn<!5tmm%q2eoc3Ma!7e1#iN80G_li_=1mF;F1cLb'
    b'ur|2?F4#}o5vuVNoMWaG7q4!6E#*ki<G(e}(d2xO?k9VZWJEU+1>;(jwfs;jl2F|xp(1w<s%`(2^IwFSle~}Ya?&$v+A)|5qq_JpWKEwQa=Fl*(Xay+Miy^m'
    b'a69hhx7DJEY07siThr!*cg{bq3t=8b<H6KB--tG+O^()Pzyp$Te#)J94xEsN><6H)PX+L**)m|=08^BD9hSO7V(^H{IxwNM12LZN)749rTOlCuG1qQGCA_x)'
    b'j^!awL`V(SqjVqkVH-Hjbesa@Rrh{7p<_sUoFKpfF3EHF;8fhlt!~p)<h#>aK$dj(KrynP4sJvr)~rXD0p3}O3M+|sQYfj4!M+FP|J;Bh#|vj!4>Z@Z92QOm'
    b'f4p=f*B%+qDo;IP?B$bkWOm+{=J!-}_T%&UdWkk;D%3W8rPmDc(EtAmN{~IuHQq;;-~qMM;bdxRk!3qMhFFTOBVN#ne-8qpg5AXb4g&Qcd0lUYX%52HwxS=|'
    b'*Xb7cR76kSHt1W616u#Y&Jn47=}{H?U`Y7!5lhJNvtK5LQZNP$VAf6D^Dy`eg~FPFL@kPmSOmygT843CXz7dK+B4Z^j$D^B!A2e4!j7|8>p)|9+XV($=q6KQ'
    b'ax)5xzYf(YJ$VM>PGhy7!Z-a@|1+WUe29IN+=aM~;jJW)UXlCx`hC5JmF2F4v{U?B_Y0UfJqv-dD<JWgq<`&Zi%>(A%f{wG{_hE7TTw%3HJShp<|A)@5zZe?'
    b'LNfsKnvF4dqc%6sCuC^i3QFi=zlR0p*Q%>N5!O*<nyb?7_SO;KF&sL@L**A|K2?^sWjboMPl|cax|-?pM57v&%~;$x?FEHpM{Z?!5k^)IHbFrW#5dZv_1I3v'
    b'$%{+slk9r<y3`ajR+bNh&5w$<whagMkgg}YFa?VJ@CYLK?3YLynNhB9VA5t$bxEWbufuZ<q%uJ^x>FaoW-NlyQ0t5<a^6b%)T)BqJqmlt;s@0#16LWj8X@2%'
    b'g6M+O3rWDx5Dl?jLx@^X1`yp#S;cCy;LZ17@qpHc0sZCaA^wrThqz|Wi`0*6bmyOp#@VK>db>ujzL?t=Cm=g?*&)OySxAv3uibXhoWjQL&j--uF07%9{e!0F'
    b')&e_hrBjQ9yn^#txg5=Fn5%zR%g5AyyL`p63c2%KPyj#HO2ok3tp@<xc{fI?5JPOQK&Wj%L!@PvExx$->Li+OrTk6VAk#6DD+p|k(Z)ZFE*!5hZ7>i=RL0pj'
    b'u{_#R8ft(&kQDG($N#kGc(|OqZFW!eb#hk`^>x17izGU!mRYzJI!uen-=gIMHB@`g=8MVyVXgprgva`#zmH=FmO2@mb!OgL-~VEdF!6!cI+l?6k<Y8BhL{v|'
    b'<o$oI3)%3Tc*1Qw2EQj1oBmaPyG&h3uh2A&jN0h?etsM<F>-h={LDyvYvyVA*TR{RNENuS<kIi(%DsNjgk0zYe`tqC1q8mOk)l!?=3?97KLtpy$&GPs9F2Yg'
    b'4VL_2+S@UOhLatCECZjg;*8aU5iji)<-L+0%^@>TdwKEcry>7=lMVpKE192td4oNHw{s`L<~eAM=@(n$@fXSn#0|`0%D_vlOtD(u#sd;VsVZGq4<g;7Ao%_i'
    b'<S>iEAZqy?f3q{j2i@!}LjOOLMC8sV#b~G@ntlR}!{cDP0$0-Z#4Sfg%B2D7HOwvVJmk!gSIdPDS6!BaX@oa4ci-(|e!Ia$g+0Xj9q180EN6g!1MiKwJ|&W2'
    b'dHiVC!(1VIgpQ^r6nhi#ECh^t%WgRK@T0%Z%j&A?{nuJzC!xp%V%w1IV}(j;Ubphohhf`y$vkwL{wKiu&V~TdnmihNs@q!fo=Ddtl?;!$QU8sjP~Y_8Z@u?q'
    b'+iw<@Q-+FPu18K$LSKkD<_4=TCcl<SYED2Ibw^!FH(Fc<xa2rced=&cGhKcz?O(Wl#6^8U!^jm%no6oP)Ups`U?8Da2pDA70`4=qa}D{7JuasK6-lN-i(aL{'
    b'6t|yWAHOS|^=krwPG#z4uy)2!4SUSS5P}%zmTTsZxVx%3f19{!mdyy)u<UItiDej!bMD(C?;!I4Fx9+}ec^;bxBTs)B*Lu;TBDysP80-BsLe&BQZn;<zr$l3'
    b'N2^!GL6Nd2W-eNX2v)LZHfct5`&Ba56CWo7I@c(?aaMU$CupZOx#tQ0jT2IX^_v&aFl+-lkx7#aYI1BR#N-6a=P8o!J!^M~GDI)|59ktIaalg?0P;^Q&M9sB'
    b'9KyFBb?Z(7D4lUtE;(SA8+mkTm8UeY<Y@dF<Z}wfPDe(iy%s--nl2Yf&g#JG69HU&?YOTI8ZrO@6k~==Z;Xan>6-HWaoR+A+7J&)gmhnNea6)EX;NI1w1!`k'
    b'F&l0uO4tf<d)ZRwBb&)FU`N{9nAwdvT6e7I=U3!_Pnk%{K+4RX^pN+YMuig}{Snijjz*l5>Zs6BZ9gpEa-=#%M+IVUhjdp`%_*jG)pTBa`Dpk^9!;QDi;}l8'
    b'x@)GL^wrp!_dcylr7~O(3{y&M-)*@X`nF?K)qneMZ`Gr|Jtdtg_<7usUJAHeAyi(2?|h$?6@!eCxI!=)s;YzU#+15brDV8U;8|eALXWk@pTA&{-HuTaM3Zk<'
    b'_8r}AX0Z;AFY+6@mEhv<eJGyQd*see3BU><0c>bh>Wj6;rmfR$nOFi!=&Z<%tv!!)75^u5`@>dg-eIJ(Fw`aXT#UuyGFw#wWzC7<$An)ZYcXmNf;=mAc(n`+'
    b'%A=FrT_RcHdis-z_aHa`W|#S!AVyhn77|h32v!%NZ@0pFQ<`G(Y)JYTSo~^!8KzH+!{;0e^lMsF>x$5XlHXydcc0;D9<vOrw-fOcbh*n=^`msoVvW!^PWmEO'
    b'-hzb$R@d^&{{N?f%gQi_s+A}*>>u9ntWWIuxh&pb)^LfasRYb8SVUM1SyQ&~yv0_DIb6@WPgMCMPm7mp*s7KmLMDj~<9j`3aCL&EOB+ROJ=VaLDxKVhd!*7N'
    b'NYnVpBKBcAG?SC50`4Mfd*nA>P5RmSXVt6`@o}K(0U`Mpy^EeBk*4<xvS;=9oKVlKP1mdcPifC1Y{;#}+P*t>pe@VxM{F%8B6*qZ{yu%A8x2R_lW8W4QGZs5'
    b'{%-SP=MDD}UtR1OlVw2oVmg$rj}l^Wl%{uE%2$eiij3bdRhZ+%m4jX}oXE$D219v{h@Y}hAn8O1%O;XZKFnJTG(FvX^q_+Mz_X!R`fH6c-X*Z@sF3~-zNIMn'
    b'L5|lyslkPIYpdHB@W>+{tAXlt;9DEYED8^Gn|YNSFWepxPHHZ>;<)v5*#UX%qZx_$#&kRtvFQDPI&eEGn%iEG(O96yc#PwII4}(y#tHipmS$mf8pi8;$30b8'
    b'X@JTqK!e}7<;L1W&n*^)*nGshMp`zhGhc#C>RXuq0jN~Pc)6L;Pc^k}?!zNCiy^;8-OpjSA~TmW`>ZfqmtZ<=WtOjKG<x+J`1#>M>b1;**g)4m=zH|76McPy'
    b'1l<^xGStF=M=V-EE_PrAs?}mjFlV58gPrm!JMmz>y+|k+p~*c1{mPVvBD-ywa|{D4K)*APNbG|sY}PMpH47Y)ch~CM>7mVEP~qx!P1K3|Gx+p}fI*)U{0z@G'
    b'ECi1bnT*y~4N2e!49+^~4<{1=NM^)Xx_ZdB%Z^W7N73Pb@LOnV75HxmnZ{oV9u?C>Avo-0CzZ12o?I0LpHPn6%d)q*1mhyamx;nDM+m<Wh(NU&@U+&WsMXqU'
    b'BR$0-H^Ll`zzq?=XKXciR$5IfktNSbKs9OO($(yYIlSMu4A)<THeK>YhYTo&2gd%l7^~V}SA$iCh`UYt13P`<nuGIE8^+rU5ueTx*xV<mHu&w(s37vDlFF|z'
    b'wcG`mEu+&34(5c-0G5}=max^w(jJ&$D$|V~tOGH&5qgq4?stCd0PmWgvjIGR4E*)m#!)Vm#OEn@;#tJcz-&G1N(Hw~${Rs|M6TIojo{q&;-1sV&cZ6fLj_sY'
    b';N$nE%6!5Z%w<ioqCs643!sG_-oqsPvN(Ot?{$=|#1a}PKD*53AZm|S&KN+mM=*MCv<F9L6LG#+T?nuJ@&G}(zstib-c$pPk9TJEqRR-KCf6erRY?pItOna9'
    b'Rh8IwmWic~MD|ZzN^Z?h3@t=>8q=WN1$RYNqj^g00Ng8XD$}jg18%ro+CZ(L*<SRoC(`;N2UbZ=lVqYKms%IF_NG!qLRf4<lwr}8twBzxofa-MqsYyD(M))h'
    b'f~KX$h#k3!x@I4aTHJ$ziH3P(2E8J5ehqBtS?|lERpRG9bqJu^Q3T`n@`3o;_dH108_&Tp>BoT>7^ZJy*j46G1ypT)5$l>G!7f$_Jqu&@qZSd0NXnK9LVKCA'
    b'8K9i5-_UW)>G2c`<z8Qt#SUgKQBO@*67FXnHLH#H6UmB;dZj-$<051YpU}t0uq3CO6d*DSp80H3I-w>aKym(Tr>f3tvwF4(vK#0;oM9NMSmg3px5f#hl}Vd&'
    b'a$X-CC+1*lIcFRf5<iSNO{It-oDQJ~n^lf~Nig>QsH$?NVM89WE<)KaU^K<Sa@$&?3u0UI<@JfVbK5;oTnU7)h!5eF+$wWpAqAUNwY{|9Q_X}~&M~m+?8fX;'
    b'FBRK_G4njd>@>OHSrf0V=x>U+(bK?5weCIc#U1=fJe&%P#_o#F0PEB05Hev@`OMhTZa$av=PW0|h1F3p2<0ZmlH@Zh>;q_3+BS_GN~ki5tnA?PoRJ-^Qyh8#'
    b'ts?w~BVaui8}45gUbkaWJy*CSf9p(1+Vt5zlm+Dv0!;(R@gsOe?YStw?$p*vw;n(|E<{PMQZgP*|CZ$wg#PU`(nMfFRN~00sn9y;hA#qJF1@_lJ!_Q4`MSK_'
    b')?W3`rW`Qw;Z4aj-_CwhLDEkXvy7@ZhpviQS9ugv&+IC~SXX_?Dh0i}GTofiB40)^Wgq2%&IRBD&l|+KnR|1)cmoO~Xzh*=Zdx)g@9<;Mp>8w{zHDfo%<%eu'
    b';)&J}j56XmaG3Q)77W^pPp)oXSsyO(#!MsO(M-8$cNmM)b|AQDs^G9TtpFIs?<0^v9KOmMrn`#^q%Era>Ay^hTEROn#3w(?`TkipXBqJ355c>x>#uB8^J)rk'
    b'5aS>&mDVV<xN(sQVE!=Fqso8VyJQ21jo<!5IY(S*&8)Ot;UK5+Ur1G?p`~}e5k0s%LNl*H!mq!nA84f*kgNRuI*rWSf0~zMf!#If+#ES;zaUj{0RXp9ZLFNg'
    b'QM(QHnjj^zcUCFL=`ZYr0V=Sv7Dm88IW>-C9Coe+j?c$`%Jry5)&vf7MKYKY>(8SZG=`XTfaO1y&X>y6U}tP3SV9$MeZRq!Jw@a4CfiS)wkA(;99uANTFYtR'
    b'5*tBB%+Uw_i2t}ELC}MG8cHboj@PmSMHfeYDoS;T=|Yr|3^zj&L4(@Vm+@wZ*9y!+E1<<rI!ub+>1uyg^W%?~sPbo9ltey&ut%@k10Rs+WpJaIE&%je;G&8K'
    b'>zwjy6T(`zyOCaAyRT15zXPI}rGmShr`+RHJi0eI(_IKjy$Cmfwt0#bx5Ih&TWor#*F>$ud_+?_2*oY89?L)Xz0}llvttYep_x%oPxaH3ZCjBeIHraYx&Bq1'
    b'NvC~Lr+Rbdb~Wad%R8TrR}Uzc-0Xoys)PexU@AZiD$2q1dfkdxDzs<w(=x4bSFWwz4dObbXDdodfY^%h!pQS+XVBI}ScP;^2A(z&nDn=Rn_EeMWK5pGF&JxU'
    b'8Ez!D0#6-)@QS)rS1h^0V_Ij_wrvoW`~!b};<kw3UQ~pY!Tj>PSj@cm7&~8jH7H$$ElrJX!41@6z9wux4#z18Y;RXrquA~uwLyy|1Xfv=O!cxsSZ?=irx?Tt'
    b'43r0!51j%KEvhsvdh+nImj_-XGdsbz-Fu0@pLn#zHxd%woETe7s!r}5u-&+IWI@5;pJ#WL?Wszk*IS4YrR*+(3SX#n=UDM~7UrxVhmZ0rM<aS+SoSnrek3Y0'
    b'*OSrMxSk<CyJ2&i1h1Q_j8$~Jc)NyXV3}yoHw@o3(}$MrI?Ao$@SN^odfK%DdT(gt|NEq`r}LA-69YQGt8?Zr4<o=*Ktq|vGuQT00571R>D+&`<6L;syw!BE'
    b'V&K(_2ylh6;K9vIPe1ivHv9Nu$<`WXqX1m<I>$Sfd@qZw$bz6m{KBPsfR!oXeKz14rccZu%J|^Cy{vlF%wGBhm(tnPm(}<dOkAovww~7Ezph+=t&XX>haN#I'
    b'*|_9*(KoED2S*>v{7$`3EuI()Z&<!6BN7-Y0|<cq;N2KeeZcN4r~SEUM}_=$;e(m)D?nJDniJoP-IyKht&<1ym(>{CaHP)!=x`(H?xhR++$Y{7zr`E`i~(jn'
    b'f~(hfyU*{|N-|RANv$8ZOJGZ*Py}yPi3m{>e%Tdpv-u7VYtLFC1R@-ObmE2_dH1Z+eNevQC(B^ht&jXpi&B+WqdpS3mi-;MP=$85^PQ;4cSNmpH;*hT;||d8'
    b'tBGN>BF`#IIT;WqJu+wcqC?WGB)9$#s_=GixpgLhi}T2J9LF6o$=*m(uoe>LcP#ffv)s;)fw8~za+{1B8$}MI{g<ew&wLyio^vo^$}9O>NPR$aW9-VEn;ezf'
    b'tjmNKU1=b#8o1;z3KwhR{_^VdZ>MczU)LY#&t8@Kwlq(ywiVoxrkV)Ot{$XTrH8H|BJMhu%C1!8FVW7XKE{F$dU{LA7iyl{whr6EP)|1>0}yvD7+Q>Pnxkrj'
    b'T$i5v3*IcUAxWBAMm3Kg8&Ee2Q&V!GN2SN*L|d@D(WAVqJdcGQXn)1t{KD|ZaNW$FZ-DdBWs>N-oI9U$w04nsWN0ZR>n5w`>|j|*Q<f9xOz9wyT<X9d03~6a'
    b'pR-N-|9mn227WLpbPAYXCWsVl)8@gocG7hUW+hP7jhK?R&eb91RSTKqJP1cRq<Ssq*-;R(=|-pa!3pXKA7*NEU7>&IJm25)`3{#{0IQ_kp7V!*-VW4+)a}4b'
    b'&+V_8ahCDXy|=e-$?{A195mrnc^5mK=^l1RDtj-aP%kwaEcwYbL?EQ)!9Eal@t~m94JOAjk)p1dvzNW8hxL#iT92D(yoKY3KL}i*|2YmBR!RU?U{5n&Z+#kg'
    b'dtu{Z<Xs<|l6%Kv<T1Ye8Ll)AL;H@k$P7b!PH!G4(BbvIfJYQD#wxmAjOxq`3_={RZo^A(=Wv?njc0RRj=14>^Q!y>XG^Hk%<20&ag2W=K>8WV%2G=%ii7JJ'
    b'zt&4jH<6^AfLC1n9=u?=Hl<H&5VeYy{EIYI|M}8l$lxC<sa}22Zavj!Dnn;a6(Z8CjpwQ-48`<_{1uH`8~;Lb*9~4?>TmiUV`Ua2RfIwGfn07<IXi^N?e$%@'
    b'q157uh?dA_Iu$NIT*ig%0zu_9N+{8x!9Tp$Nv@i_zlg$Kb(&gSd2c#LK+>kyjvqQN@n|Gg0mvC0ZEmYZd&}iS${7}!%T<|Hf%aw%Q9#+^&ULE`hXgNefl2))'
    b'1$rKWTMDcr5+35b<9Z)2yewi{7YNwB#Mu;r6H<)(0KkR7*=Ocf*6S=-;P#`)<=3E_>qTrWbRs4;VxC0aqm902H%7u-9oZ2{taZQiX&HU<U6TPE^*KrUnK-PL'
    b'gfXcfW7NJuPB`;yoLo4Y6DH_2Z`k9Y!`SVnqbSyp0QdHQ$6SFFQ5}Mz2@Q0l?smsP=`@(Clip+ColED~ay3(cY1~6rCwFUWwC%oT&x^Js$keq1haDRsc({B?'
    b'uq*3Ws}0)S=zgWtV4ue1%mu%&jnc3sAjax&@md>fC+v@74Pp@)Uzx)iyN(Koz>Uuf-uxn&t+*A(j!7kK4pI(5D3Pxkk;c3lw`*&!Swry;paCA+*g)gX$+15x'
    b'MFIBX<-fBL_1X8%;oRc#9>qxdKpVsgyT=JE^VvyU!0zsDeIVB1^HYKa%17FWbgkxl$jm`6Z)A~F_muN{&{OMD3%JxlS(hC}(+y9!-_uy^%R)-w>Gws-+&ouM'
    b'U-rk~t14f2O4RYxhWxKafmLHeGw5<E_yPVBX*t9KXQz?tuhUxibMo(>nI0KxJwf23LZRU*PTHDg0Hq+&exR<kq$MmdOWdINH+{66O%cwLKVsCeQ^7;IHg;KW'
    b'BpzGt2{|-={#}Fx2<OK(n5Qo@Y~O)3G^t4N3be4F$}~@$Ww$ikF;}j5*9W5Q!}GB9c+0CWgzBS`SeD&)fd6m(SyM6K&!kapvv!V{jeiO-7h(ASaY&wqAG$$E'
    b'ue;}ZoidQpF}x~@RUCQ3rcK}X`h^83U@{FAi3#=-TKi;+jJA9-sJzZ+ijy$jh2fB5f6s_ObLe4|OmDh}ugnG+I%Ud@k+Qg7Fw&E~n^$m2(+Gbt2x*}BBO>P8'
    b'n;+9I9iq398pDOij8-&w2B5ZA2YO%vIkvs_vax9c!!|N`&EP3v5$vi^?qu5`*Q@Bq2-ppqW0d)Ke+2KKAzEKSTLffr)BC<$7k-G3_p(S&uy4foaih<ToywQP'
    b'lr=WI4g+{cQC`jFg)HKCvjvgVXSJg+OXLOMpeO?==EW`%%x9jeV#ML6*Wba5BnZv{kRq&!JcE}^Vr1keS-8U8?!SzYUKA(6zRcYUk}^J;0`qV#YXy3d&8S|Y'
    b'$>=6~@q_E9BepVRuzDuy=W;7IpG!DU3mp(swm7`YeN|nP{t<J%bnvy5`YHkEkV_hXeu}34wJ4FUU{uvo&t|{@87Af^&H)jF%^hMN;$Us}u4yA6GF5X=o1xBf'
    b'=P8p{`)J61CngV>1nk0VP>rSER9cp>tz5s^*l(j&%@u5g^D=U&<m-(jd-<CE5Jv2?yOnCq^5R0<*q*+>^%j3ltRDn6e_SHa2x}Y?#sN^Hva^fJ-;(W$ocbw^'
    b'!W5IJuCa>-v@4_Y3hQ{Oxc=<b(zbu0G#M?pL@5Mh#>Y6HShoR;NCb42!60eFIjHq#zHIaSI2;BJyG8C<A5vfBIKXB8>VTOXqm?gLxHXq)t_e7mqW@YL6NHG3'
    b'(P~Mp{7>)yAkL0d*k&LY3>=O#6Uc~331k*W5fR1z&Lln!6I98^Sg|gR=`B-aQH>98;pWuvQU^)QMbyrXy&FZ{$u!2GW(iDl`NIFyLV(=YXfb<lLIH~;1zy{#'
    b'OORvfKLf>A#9k=uv7cE2QpaPZT6NK7f16bVR+~``VjG+valN20N|<U?Hmtl#+!%-n&sn;(VoZdHRW_-RoA0f7`1&+fqCNV}>;?YgozKM+){To?>=Fn-;Jn%r'
    b'(bC@R-*#J=ATKN(vklQvtoQMw-sNJ{w2S@fc#_P6okNsK+la4(;#P?s%|kzc`O6CZ;Ckn?P%i2K<;pv=fBkS&4h!liukO>X3!d6}-cE>w7|i2vJCO3}Uju72'
    b'7QdzhZ##-6Tq0NA*Ui#uMdFryoi#76az>o>Xzfl#{-3Irc$2Y|=y52w)6P3Gi1k&)bx&_eFNQW_RR{BJ-l$rVf0viYzPwXaEwT<4X~+4IBT4N3K+s&<YO--2'
    b'K}e!;db@7iUKVjFW&3i>e1gYshs`W``oL3u&ncRmusMsvyGzxE<-Dc`owMFrV^;RkW#Q&J)<j!xZ?;xU1)D;}sjmZ+=KsSQn_XsKrWvNXbL+}s?yGJVoJ0CA'
    b'r_6(tX5Ntp5{6`qkJuw$E>oPpf-{zYOVw^oE;I;3rzA#IP`lDzyW0~-Y5U_fB9cJMxyejk$bpzYu<_ssj_xkMgE7u*&Ki{>v;*qiQY{+7z(eJi3}Y_&5`bIn'
    b'ZE5lPYNTEy3qsmGgvY34`vq*LH^CQ$nhuhqv(d#1@p&Gj%s>{*C?U6*keVFet7!%?d*weGER3HKXdM^Ux7wDn{jbc41+LN(wiI(G`8;4UX(It$`Qn{Jm}qNa'
    b'_bIRFm%Ulllx!i7!S$U%-F7+|G=A`TVLBukvH_Z)ph?#M^v%j1%a>mQ1+D?HWxRQ-m^zHzp>hSa>f~5$tZ#%nUHkP&mNcPvC#{fCdbo4v1Hpi)J7_fSXdGwc'
    b'jBo6ShKUdIw>pg)$+C9-(7kcpu9tX#Wo2wiDRcfXIczJ`+i*q#K{5`XOim|Q*1$2gdyk8K7Q}k^P;Al3SF8SOCj-L0#pY<pnbd^((je|4@sCzF<k7KLHxjNk'
    b'-Qt)zdWPF1wx+i4SR3StNH{ANBi9kW0sAVWAPq^zfA$B=u{Gp7#LHW;iBUlcFwM@@T9KtW2FhHedpIcH5pIEMsJsIE91$DC=G0(ndvNwyH?K}Uz%ucSSZ?%w'
    b'3XRrG)mkO!tEMO}s%7ry8b9T2Td$Z=&*;0R)<@ROeYWE3FTyzsqNRgq9%kw&32$vt<_Ps|2t;)=C(r_n*^cI{1-S2yuZ>dM1EWM7)b7}imx*NY6kv=UX4>nL'
    b'y5D+1jaju_X9HfjG`8~stwg+4a8(i{d5g!wluB1P20s&wUoA_DI<d>#-9R(b+^siZJD8npoS{oF%$;NIj1n?Py`B{m|IiuCroJeKD~;Ik7E_8swN<d${D%-Q'
    b'FUJZ9ib{wt42r-<MsErC{US!Fzbo~}HBznbXb9y7Dz2%2m{`)XbpCD^NW<wM--1>`koEWJq8^bN!6fYS;#%k5wn*&gSIW|=9`)}2=D}?)PgcJHQB-A}T&FL_'
    b'NYr@n<cS&14DCtVu`?LOuIgJ}*<i`d+Vi{2A82B*5jIh79NsNpPgNH@hsR1ccD=J<iVPXQJx?oBXvo6#@=V5!6aMMccY{B-2!OXvc-c3Ye_8_Ooo)&qvw*D_'
    b'Q6^@o5Z2%zN(0!!H#^TH%Yc`wzH)N*Ig^3U1xa@sw>%$)AN<cLAyT96EmdDo+^!ax7c!S=1ss_xWj_92Cp6ctB!%Js86wfVXwhPEAE32g;J)ELK*9%1ulPYb'
    b'hQL9L1ZNDyr}E%5Y&@tt!sW?d$Fw$GnDR)x*#@wO=nr`E^lYyL?)OMOwfR(n@q1iHqFi=sRotlwgWw2=NcsO2Lmf(pBw?*hlL#bfs<Mf~jLAsoW=>MMP3P^E'
    b'yR6ZeqokSa?YucPQ@a~iG{%kuR=!kLO%C!d-oywB!U=NX0rvz>jIZ?FLbd%B;_gdl64<E{WjDZW5ZRziqeAu!LpXk$!-Tw?kf3y_2KnE=<Of_E(T*+1DD4nS'
    b'?;Tf5kU?M6Y(K6q4W?pSD>){kE|K?>{Q|j<DCeGXL<*M$`>JyPI2Zr#y#dw~GjCC?Tl6Mp4M2hvx|eGG-B>Z7X{pvVic!MFkOUcs$4aA{3~!1Nxx$Ruv&fp3'
    b'G4C0DJ`Zx+>GeWJBHHd2?rER?EkHk}xBjRj_)ksUZCis{@ZvY87tYWo5#bKrKSoLp5um{1>}<6oQKCq8c@sVxgL(nS?|09?X)j>f=Dt8XM{WhSP!Fq$ZKIvE'
    b'^T{O+*2D-rSa~)G!cK<C%#o6DF*Es$8vtrey^jPjb8{iK*ktho+kE56JJE+8)^PM*1Y5?u&x6RT9&->zt+V@|w~oQ82%3{Y4wC!*x0>}>@7%DJMkl-KxUv%n'
    b'sB64^EtGUOV*|1lmD$7p+3Zl3V_BE=XV_F(+sMb8SyiR+F+wuJAZs=8qM}6XY|A01f?8~08d;XE>@Bbw)smgP110DcRxzqegj*v2lA~)D*&n;CF+Y$ERBBtt'
    b'wa#~kbT%lI6D7vgms(R0DD!y~KhG3)->*WlpUE7G+2eH9u<L<&mc|4BPQC09^Z+*CExtOSj@pq@kkuE$=RAzWo~bEk0+~J+V@>%OUZ30v$Z8O9f!iOtY!M*Q'
    b'eBNQ2ePrH?;EaBCx6>W9r$TLEKCJu3QAT}V_i&@jz(qnC03&7yUag?b1a)}8{dDRY?k{Sbv?F(mYkf_s<;EG0LTO;Qv-ivPHorVgil&0t98gPx>#w*4pC}j0'
    b')*~<|@+@glc2Y&N0HMjJd<G#(4rk^fER+ux!m5lrtTJfad!FcjsfecKkHHr$bq-OU)W#U{y|QzEJS$R9vpcW&({UbWbJ#{TV1F#&!+?p0!EGqn7>mjme7r_A'
    b'61nKTgN8$^k`TA<5dSWi+<l&*+;6wC!9>N4cq_#Efasa0&w%fpCWdY6<&j+`8Gml+DVY>~Of>q{Ftks}iX(_LCKi=Hu_k9r_1&v>AkpRX_Lyn4%fyOi&-Lxf'
    b'@4yR-|A`(2*^JJ^Ph#*3!&!wUOk1|JN{k&MQxnVJeaF=$qxD&-Kz!9`Gqu*goZ2B%AWP@7aTFqdf$p<~0aIZ0b9L4|K<f^k;H6NT2xK|HN9x}Hz*EAooO?+#'
    b'NPnG<eU?@&r)_123tj7v3;(w*UrKLA`23(R@JxhRknrXA>h8t!dkJ|4G#~Cbv>B9N>{{d8fd5i!$GFkp80(&_Lu$Ziax&c)&EkVQ*}NVEg@8Nc=@JvIM6?UZ'
    b'56bvD@*P=>o`1zAewbI<{IPhJQET0kF}^PHB^?eG#N8evT1PB;lQB17?~|!(lc(n5qcWZtR;;i$?@G@XOaZrV1iTknN(Q)C!VT4VeWBY?X^JnkWs%P3a(0?#'
    b'eMaaWFJi(x7X*^c?UsFbD-SZjP+7E$#pVqp&O?EC^0qePSS_R?2ck%>;)<2PDH|?;;BCT7gl@%;mF4F0IoZiM^NKgbkeMnZe6gl0Ll62w<6(<fd?#RL+x3TB'
    b'u6qee7&ghi$kt<%8LRQ77uaL*UuW$({AJ7E&*>$nEyvaBeBA8N_UxPRi@P59|NVDHGw(h~2l)|H2c&j9<)#Pt5zde${aS_oJdF0FLXfDgly13gtQn7*S9=%)'
    b'@2~-Y-TFbTMg>$I=W$u4r2+Zb8;=Jp7<?@1qZHYfA1S&?19vERL}Hk^H)4K(L-07AEsSir#L(|Ao#N%D8b5#?ZxtV96LG6oWmed&tbTIu!16p>6{B7tm;@x&'
    b'kMPwYmAJgx3V|2I%u`AX#|F#LpoZ1vfPsVqWHWQHIfpCl{hm~6U<vx9Sa}Ly<~7mgDS`bxd%7a1Wv&Rr-yK@4ir-s*r%f?Y*S)h++i^rz9YB<2=GJ`?De(K`'
    b'7?jpgX>8(fnCGSmjy(W<inArv$P7(_;(5BGxo@gOy5k}N1=eBc*84mZF%r@Y-rD@Z<_H1@AOW!;%zy;o7&^WMTZH(}UkiEtiDS^Bq!`RW40%~^2x*dfAWuxd'
    b'xIhKNZoZ4!D~(X`-gX7=yyTP7mN~O@q)ad)+v<DV$wsrzw?(XVDz00&YR#xYm0(_Hw&%zcP?mD3a<yP`E|D86z|ilXd;>z_;{dYlK0()c&*DYwB?8;s|CQ^o'
    b'!*$W(tr?A6eoiaZsHiiqT#VMK_Dv}cumKe<vxzMRMhL37_j~Y3U@an7DWp;2+o{o*=z+I6{*z9V0r_?-72B2DkG?=!cZ;E#3S%o0yTb%c=8IRd#)c9=JyJ9d'
    b'y%SgVTRr0B)BJ!&2QCtb)}CH;(IuF90j7eZRq=GjSz%o3qIU5MGJ+d!1Z$BiJSqukN}|c<lNk#Da7Z`~_KOBMops7l)daNvJk)rpMlff#hhCjt3x+1|P)}(k'
    b'1k{lEGWV_5pO=-AHeG?co`dX?AYbt~!YS43k4$4&v_Ue`7&#z>2EiDbTumY#L*XH&*<f$J;!4&0{e&Igx6q}^-BxU|$c}YJF(M_r>)zygxjebC?!MeVfq|a)'
    b'ALY%4l0t=&1bWV-SHqCfTLxl9v>O|a`s|Ilp=y=@)W4+dB%_RmO19n~G7t)cLrOvbDSdIQb7vDg6V$hu8D#;vtBsXjwO1311(4RiRh;9Zhb?<KrO=rZA1iGk'
    b'E!3;Md~fxk=q`~V$Kf(sScwQThTa!5Nw)dZ*LJtjP8-Gid!?Uc(rI`IJadh%Ib2B*t!^)+AX{~cBIP;|q@{s_p&p3wzZES#Cmteh>H`Sb>Kl^%_b#bJ2M*l('
    b'ch=?Un#cm6+B2CKuKw?aIdBL$^$J*Vh<O7gohSB9nO49Iw4mI>>mYg)Am=F<1f6BWzHcS>GUo_>o$%x{*UbzPVm2f-eeEXfeviN;Of&BO@@C#D;4T-3Q(y55'
    b'(YCMjL_$3MFFrqkS+26cY_Bz#MB>*fn#%I+3-b|vt2QP#QXgiCI5P9Ox+vWycrq)UIZf^#s3gw>D*^?)?#tKgZV36Ilj@Hbxm;JBg3iQcv%T2&+St0S#R}Wi'
    b'G9jQ%DBDKBoq}|wXP2Nu{`qzw6yU7(^U1{Nd-xT)n12eMsw#8ul=q6Fxht7ZIpu^f9;X;lpT%Va{)H+G;s-@)%L*Temzbp7BS=I@M40<wnLb%nAC5H1+3%S%'
    b'V1EB>bEV0w`L3+n(y`|QcqfLEPkXU*47q^rQc)jT%+-d<HVDrE+umLhV+tXQo><!ir71@U+cH8Uk<9q?jgJY~y4$InpUJ^fsgKS|-ncQ5^_?kVt*KiXUts@r'
    b'ZiYW^oY$S*itLkc?^W$>?5ik<wpC)`>X3>@KYkS`Mn@E6yk=2uqFHs2aK>lt3&7JfD!gVtKmhFboQjp}=dg?4{YS->jf$gYnUHf=wm-v4o%qGu!x%ddvR6-L'
    b'*z!Fj=<;1z4-NcG(3>RbvRQDRZ%@VI^nZ(I>2$A8co`1`(YI4)ZlH?`ZvlRAzM+(f-y&w?^sqAt&o)NBs}D76*(o^V;0goWRMmN}7Ams>lBC>vXjI6HhS_c?'
    b'6Jm9kK$V`X<FiNknD~<g8#{@nGAsF6ZTft_*>Nl>U8H{MNF(qe#RHwI%S0<v?}gMeQqbjddt6Q|fykkrAQJkMUi0<%tZ^pp=ZnsIx%O!QCMHZ)zmm^D8e)4S'
    b'rEEg+J9TsBidPh}|Iu7<)VXvfX4?sMt;G5Mur@9-Dc*JA2x!d>%&2h`sDZ$iUE;IM((E>`_{_CLlWmq_Vu*5+>s+x(6=Y8rp$mQ|Gfz)A65%lEMHD)XTR6d*'
    b'0DU_Fovv)EukSb!JG8(NY|0v4N#3ZPuypwl_d$@@vEY{pDr1hN0L{dj+XQkZwo;|buH&OD<)Hmqy-z5InK1yD)(K^jawUv22#g=RKe3pU9N20<kccEm#!+H3'
    b'yG!so(VU7N5=UT$Br%@1qIskTd7b)Z9!TjpK@^8E<@;J2`7jQ|4*{a-FlrMg7BBrkd!G57x?U^G2zaoYih;^E>n(9T1z;fwiv0m$d#LQckI|v9=Qrw*Zy;gX'
    b'hWqD=nHIU~)rqvq-!31gHL-H48_S5PNa08Jt}+Y;Ms7r==Z;%&3tUxDS@2Cm`>svo=ZxK3;auiV;vnxI6?(xQ$NHlq7hBAJm$HsN|00s7D4s}2l2c$_>!Ew^'
    b'{Guumi4R^rzDhn@PM$x!6EgvK8nQC1?sfeYq_r!}+~n~f0K_({d~1<YJ8iE~_iU!<_xF>y(*K_BArerVVDIw|n<=7PjPRY;+c!2;a=Jnj8~fD&m)R|nOjJck'
    b'IwXQo*=iQGL*Uv-qO5YIG|n_gOr)E*^pBoDI(MD`@JNNq_NzVjZ!U(r8yzOg>!I@EKqk0?pNCzKwFi<wMqih2OPvAO`qiEvV&pFG1$tXkQmn>*3e}BT_gF*l'
    b'3$Zg+BdQR~fpyPGR$|&Cu{6mDRqpaPuC6x;_+qKi6a^}Ez+_w!i&tIh*Gy6Tn;F7BxQGHqtwqIaqQ*vCI@4eB?IY4mb-Vi1XzVMK5kgt%)`p#Z@6{DvY>dFQ'
    b'0S<mo##_W!XZhIYfuf<%C(w*e>NfblJ$lfv<eVG=tO}qM>!=+|OR(r()2go#doR~l!6Y;RXZn54(OH!@+o_7^vdpHEuNu}@U0|RRB((MF*4jEC!rO9m9v3T>'
    b'17S_PrnvkdHz!)w=DHxQ+xE42t8-0VANi9-egmiBW#I<j{8*mii0H;CIzn?&2g9x3h|nFyjXr<L$Uw6@7#NOkr!j$?1*rsu-f@7?Gbmnj;fX%Q$3H~J<?xaX'
    b'SoJC)A%{KF#{=qKu$XV|<d|g$Tw++LdGf%Ar_ZC8&$;<_X8#2WYvot)&qVe?cr)sVy*<e#+WTO<SAQ4bFkHU8G`C4TdHr16uF^A(Nt^x3*N)WXsSS2su=mWC'
    b'I(ST{B=lPZ5bi*fFAa_q^j9gd_Gws%>A*6G=}plwYFA{u@OhW`gM=01Qa4W%hFlW7DNsn)1*VjY%}>?&B1drf@s-{#r6@>&3jz=ARwD)C3Kz}#<BnS%JP7WK'
    b'yHW8m9Bfxk6Xzjwy<{UvrerHP;K08k%kirknz2n8sv|etQo!z?xpJ+Gy=K|)EWqD``_ECcb~4LMdA?gAa^&Su_g&i(chj@W@3n>5<W^<6r3Tefo(|e_$EC!9'
    b'qL?PXj&B+RU+Zqm@2m)t%yMoD9zF%3MfQSJpQ=O7Am==lgK#$xui~V$Q}Hg8-~%9qwK0w#kyYIvk9wA){x7?m3qNeGb4M4@Sp8AaG$w!xd6(xHt~xf6drX`a'
    b'i%zJp38e(^&-Oz8|1)s<H??rXi>X~#u9>zj%L~**#m>%NQXyXL!5TX@GBSMQCf&?k@Q$ZExi{*J$1ROsxc^IP4S4w77ON#GUy5$tS14WaZ)0o`e{GqaAX;Fx'
    b'Zw{K9b7v`=Q4}+xL>Q3qPK60d#zpLcF~ji8lIl#(LhtT1kGdl?QZ7qt4wzK&e73Qo&k8wfT?W2{v>&i+stwM$66UMZ%n8h(!1PZep;|OZgP#RWc?gH1m)5Qb'
    b'c*m@xv--enU{7E+o6z|@>dmfZy!TSiCcvZ*y!Eu`n?u7*91ZUs2gi<%9}<XtNd4+*EjN_|8C(J)lh@PJS#?Q9b#=Nd0J|q<D@cXwi}=W5x4X}3)<~v~YnS3D'
    b'x3^-SdTA<%<qWLu4B<?TN|R9kabl+%hs3$mYK<qw&UL$Ucoap{X2qsC3kC_PK3+cM9ww*1GJJEF)JAFxgwO!2?_pi3P6oVdftKP_kz+yCpP6&dp)U_#dIRXw'
    b'!pw0Q{#T>0kU1wyn_Ly5blFoHZ<9l}3BX>zGjiLE81n_}{}B+}KfSIQKENdhc=68GI;A(&heTY_?k7eKj`SuIi?Ei2!J?vH;;rIxZiSAp_l_o$w|L_Rqa7O#'
    b'02ac;)S;ytB`~0>ZEAE=n<zLCT-1MuU711eb_hLUxFX`UfwH(ek2b0fg<pELqygY$hFKjDkk6<EFXy&PsA(GSPWD76G!5iFyhF@aw0NH{xDQ22qfDbku``m0'
    b'F`O*Xi>go_mGQofOLzNy@oQ9qa}%|a^r{k;9V?q#kZR6S{fyfbX^eL(@#GYZGbk^tn{wJn<&-5VJ1|lwE+j$JEa);ZRtU9)QZNr>4X-wUsi<`#?ienKm_M5{'
    b'gAriX?DG+jw`9gRq|!b|H%tR*2&$o=d7pPEvJ{K49!W*ws&#^$99lym;TA-Ro~C1?x;jD18vT{cw<8?*@s05_CZWg(#-AQ2Q`72CH+_;JMxAw8!DC&_8!y}L'
    b'3va-8gYW6GS}HB5{gUFKTaRLYQaa?DjfG2GxY*Hah=KwulDf9n@_SN<c|oJOg(-IBXAAXR-L?dl=jq&;o@ZS1m5}~}e{?T)A60`oj9C^nf&De~geSM#BSK=g'
    b'q|5NK@o7<NngMel(tU(F*VGxJq>aNgj$HN~Fd-`)q7~f_X!xr|BVXS>!@zi(^b1QTc=6qm5@@A72nD{~>W%h8>mp=mEGMAVxM?P)xJXe-BOJSVhY?A;!1H1X'
    b'lAb_sRSOK8f_z>MRh~qwdJyIb5onc%&5?H}HUvhH0o41+)At`oQwZ)&aseyI4c9z~`TRbU#;>>xT$Fj;a(~5JCpCYO59t4*L^1={TWpfG|91555x04HQ;kkk'
    b'V6j2iQDEHs?^kmfi_sJ?_l_mcEJP3eZqGv`8jn7sw~ZxG;T^W0mv8Hw-Z6fXW_h1P{of5%02fCl{DwWIlbo&+>{AK;J!o)s0jALEa;PR&&l5t8WhH@^<(uA='
    b'eFlmc@N#b;B0jm<mLI7x#Zbb|B4xdYBRU$VqKlurIVG-}2QIZzj5u4)0RoMBLX3D@UubpE50gWv*i>Q08%mQMLcsKj9{n%!$ZR8}(d8Q4@8glP$-)ZSD#?-y'
    b'JCSR64r5`XPPxwg1xl+ItzDY)X%U^=#*)SR-ZpG^e|-hhxJp`R|Li<^Dx(7+B^ShXFm%?^eKYa9>Q1yd&01-q;dyhfn{r6fWmfh#G{Umfrg^JK|3?AkB-4Yr'
    b'o;s<!Sh$yTGy`RCoZF22u-AbyrF6GXq8=*?Ti-2yv&{>~H{O4QBb@^F?5#I$ou&YIudK{~9b+JudojV+*)zUm=q_m^(l3<1JdWcv(LsifTI|{qbBr%1EQMj-'
    b'i$Yd0v)q9e6GIVJ?Ni}N{(AcfPr;hYbH(44s(N^(NLV=FylzV=A!t-b-|Z0*_-mRwJ1|d_E#}xQs^Y@)-q$dImCC#CQ!yYjE#!HIh2y9TdPE(Znbx4J4(Io*'
    b'Dw~!-`V;A73v4|)n0k%m>$~an;<c)#x1f77sfM8cZL^zArImPvo70D%14~Qxn;M+Fy=zA34bJds1TFW|@&}F2!bgN=4w<%ibA~HA=*C2E)jhM9@PD`+7b!Wd'
    b'X8FsFPbEj~>#f2RhP~zXqA6GgOPD1TJ0}HL>6x)?^#u#FtZ8#9xv>UJ^H8lK`DmfX;CNohktGqCrA`!p1XS>1<>~#ic`*@RQ+=B^T2OCI|B;k!*|dXLO+#k>'
    b'>SYSFz6(-=?Dip~GPX9sAt4x-OsjkQ2lNpY!F4b3jv51aoSBt+P{Y!al9YuaO&pL;_94x7@(IGyM4CM3yeDT%{Q!y{?n@^nUrL`(=4f@?W@a%xw{87}hvznt'
    b'(E-)k5PI3N;EWr{18eJemGu9tqyWt746vWPw9v67^#oK_OsvToiz6*r6<)xG;D-nex>i*E0cfJd63!+HRq@HyfyO!+H~!-;j&zdl6k#QdFi*(SS^sqq&J6uA'
    b'K7()pk7t-1x+=PITk2drQ4u#>k1K^Fhv`V{x|U(YVvd&FMEu0XMaKT&*IYAkPTMTT8@r$xx@JOrWTJqeleG7s$sX@vX?4w(d8GZ}xoNv-%isG5tWvfICR&@U'
    b'ejjd#{ZVvNDY&$I8fcn--hR3n3*KfZ3FNFHo0md(t+E^XLQ{QT@Wl#aMVROuhmSd<tM}w{FtDn{%+X%A$BC=t)z?Q?>xtXgUisjtWSX>_)}@d5RsXxpMoy{f'
    b'f)Fy~`i4omM-Q}A-%ir-<9IHps7u$V5p^FPPx`%AaqDta|B$M5sbzwWvoU<{H`lC?JK4H+kycpV-RiJoCY?+XKuyn92!-~YJ0za*wl&N5b0slg9sYb&4NN8|'
    b'VO~`q0$SwF3>C`3HE-Hwc-ZpuiIU5@C4)QW>}clMC8`F-M_7P(2+98Y#T82hac0-*)=sM%bo6%)NR+oZl7b@w3wEtuU+P~iygsRyh_&;>63w2ke_5qp_xK>R'
    b'd756GR=ur9Y4y6`7dG=h{pS`sOc<$q%=*E-nm1fC({!bKBd+yW5Dee?e{W}VvW9U&eeYOAJM*xB2h3Wk1O+z$|0PylWZ;Gm36VvR>**H6TWN0u;Ot;4;OFI%'
    b'yf;ZmSDv5X<__qU5!2nf-uKkvAtM+m6lzj951o%E?VE~g_C3FX*a)>Y5D#0kS}$twpkrs+#c0p5j!lH*$t7t=XtCYqGR`E25*>2wpz4tALfw6LR;<<m(~*xz'
    b'>(*1T^C~D7y5(DH-}j52xT|<QE)5g{?8pAuc7AGEcz{9T<|K|z_G&#NM<E+TtH|Jj#GpyXx1)-19LR>@OH<vrSLDbSV9f@O5kzOdGY_iv1dJYeHvi^pV@$U@'
    b'rLjlFXDFenAT%`~>4w&<_HnQp(A}G(+?NC2vauU#r;PQY+v?8czcfNnf_=Xe@J7B}+kkW1oN}7+zuD~)kwncNYZd>A)lX#cF01QeTroW9=SYu^fr<-?lA^6Q'
    b'`p>sT5ug3A%#UDIcF>nUYH5Kc(_Q+8hqH;>pMggHW5|fbB<cu}H%?=~g6(1vaW^`#qShUm0mVh}&-1XFE<j$5DIe+{@b-IXp|RFsjN<1j6;kb65o0A2pitLA'
    b'+B`}yaZkpNg&t<DB5Xrk*SqQktc$Xob~UGk(bL6iyilb1?i{m0?!KEr{Tcx1H@&MynSY~8?9)Tc*>}Nurb*v(Ub8#gW*xb1I?kM8OTLGFGV*+-U`tyB9Z?nU'
    b'H(ofc;6U$O+@S2SB2(!b&e{U|I);ep+|MkjfQnzQF9VyDtO4VI%380E8OZ<qZvWdCAQlLPCel_YX&)I*2u61%RNj3$co_u%#QrF~h-QSc(L$N)e~bM%394|5'
    b'y=+5*0t*vAM0Sk;6gdun!E({Hg~^;843%3ZuTHYEj;bhyTM`~4_%+iyw8mZv`qCpnCsRV#%(U(>A}0=r`x6EMr?hkhtN)h0S5u4zQ!xfgZ|1aT1F?o#2MWvI'
    b'f765L^#nU`Eq(|fdZL;EzA+(Q#go2UMF~A0SGijQz{CtWcF97pMb#u6NvzAPz{=LKMZSzhSn%`9%vY1W-d5}SGZ*1R+{R%REe9_q5aC`vFuzZ=7i~?XZ(2ah'
    b'u6BfCp8^LgRF<t8;`ad+ngx8p5s)OymvCpu=+B5be#CTZs0~Nws_HV`R!x{GvehBO`3EhCbggmEszeIneq0~R2p!OI32hst0Pi5Z?+w&iZ-~7elQ;dWh7)Ef'
    b'p2&!vH~v@90#CQ|ezg=D2?;+8yN8|cR5a7p9y}wUAX>}wP&W6`7fzd=u}jp0xSdMb-)mBEiB#Z;&LJuvw~s!8dA%@h?QtO%{HSTFFP;;E8j$3%BksDH3^Cnz'
    b'qq96M9KzWca7izqePmIVuRs=G<?uN)lIN|e0CG_@yqnov#!rTZK~dvJAC47Z#Y+w|q%(`Z^u5s=f&!cKwhq~hDH~MRZ6~Q9%Qbe&fFw*)Ck#ninI<LwKU}$f'
    b'UQfF+>?o@WKbP{YqsT9xUg+wavf&HjSYOOXQIo)zBLmgk=>?V+2+c$a%ihl|L5w0?Q%)b*9W^rqKCidvhkHvRUta~nHH9`w_t01&o_4bw339#NOKa*33@q9w'
    b'`&`?3wJ4aq)#13Q2t<wclUXBV_4$Jj{3=@DB{&41Z^HRkc5%UkYr_<9URD3W;zlxTQWcay^uq}?)QK2z)S~co0L*g%Q>Zr`1|F%<K%rWj+)dOG)MA7QI5@pf'
    b'h0a+Gt(~(gzhTG!gd!u~n4B@t6Uy9N6S+d*u=?*Ao~$<lYE`G&KHVLd@7#9cYxu^j%g<f)8eyFup20U0oo+)4)sq+#ILhbL4Gh{(by%dk3On-b<3O`XW|ek+'
    b'm-G=%<IzBG3P2W}3l&vvKc2@bk7d~}UA9iEFQyqjl|LDUC&uR)CyexM5HJnk$p)r84yt3%{!>vhD*<V6%w-XY{HvX?<!dNvr>Kg9KULsQ5a@6&2qtk<{V99&'
    b'TFu_s{j8>-FnaT755_e>V*u9{0hWX>rbg7{YzOUJOzc|Ih&=TX56oGuB54Kg6O3ps2+4D)3l(VkrIOp|l$RrM7MH`D&our7VMuM7x#?O&6|@>NoDjy<Dqo^!'
    b'Z$qqJZ2vB5lJPo&f7IlgDjY0(fF5*fiI=%QYUVB0{WU{i->0ajCXc*w#Vd-m>e~=|h|C8&z1ZNN>Q_NKWB_Q50D#45C{rq|l^K+_aR8gv=u#eL;e39a(AlK>'
    b'u!)%$P%@ysMb82zg>uXmpZw?miO!me&ZxXZ|LR(z0gM#$GM_gWB1i(r!p|+>oYGw1=GMzj7*meDD8QaD?s-Srtu}27(yID6c+#gGq-Ip;4G>5e#?s>#Z`Q60'
    b'DDKVSH4CSEHTOg=@zx)HSQrG^{E>$tDR!>VmFA)OiMwCMU3(86wTBzr+dT3ncEPDgdFCP#gppT@uvvMnOW0{M`m<&WS|#5qyjcNuWFRUsM|lcMbt%Bh@wJ^m'
    b'()=PE2o>FXe1k^L#az*+bPjC+8kw&0sheE34pi+Sh3c;WNJ0s(Ub&UverG9P`^@Z|XG)6~kPNrvj4+4brP2E(%!%7<x*AX_ZS<4ytdMRMa%6o~{`Q_G5Ifo%'
    b'`b_rF3Lj>>hL>tXC~v@#84XHr{qlYAe1``zwJ86{mSw2X`#vi^7LS_oM4i2hygQSTKBQ6`lYl~%07<0@4iHqU1(CegJn`D$+CF`tv0{dPSBtzC!KA=-)f4SC'
    b'X0vDk;0n!`GtKz%6+5AN@ACymLv`k$nwMHzQN=lLJ_UhLBKjpJ<{NR0h5jK3m0sN~l?fso`ATMpuB`Q^Z<P4$9v(fD9=cVlB0uWHu1W!XbX5Q`e29y)&S?(>'
    b'CC1JYl#j6xvvIz=OK4KKfGdfm%<K2=cMv2yMzm)4Djvd-{XFdL>|X737WtExQ7sul-@hnfC(4-s(pF2yXaB*WUmYnC<dqFFdvvGYp3LjqM!2QD+vVGv&N-+F'
    b'8Y=4%#3{6#Yd=O{1R_<`u*wwujk)b}<&UN7*9;3VB$wb3w6!HKQsl@JDGLJafimxts*uW1+p^xO)F{#-cf-1QQfCLEi_viEQ>AZOSS`&C+Xw<H#t*+;hQx<g'
    b'Wp5153IdoqsT8<OyQ&4<i$!8Yz(X4xQKd!Acv1IX4<F>9Av$uqESPjhN}V@quB%3|FjOGhaFw-yN<a3(Ry5{p$a&)X;Mftx6KN|s83#YV;+vRj4=v$qKy@|B'
    b'G5Rc;#;*2b8JiZ7OTN-WuATh^Xg)vmuToOqlP+&LVmC@xJ4%^9xVat)CJz12^d{iHL=lt8_4;^L^o)UIPB@`gcN`BRua3Q9@ooU=)bf_V`M9BwjelyQT%kR)'
    b'J!own;BUu+xfF`?Gwy_cUw(NyXCzZk>46_HZEukh__i!Q=$la*4$Xn_<JgLI2Ufvnp4R70y9vTF_iEPwADnacUDuO(fp>ECRi<IRd0T+7E-Ancz^L?VY^I6q'
    b'_R}Q=L-n?7mZ8qjZq=-LH=91nVGoQgw5Vmzbtn#yWVvPwdju$w41Zi<9}eSaOZ|+eaTY4MBpX3za5@VliB9M}8BzZCjDU6P68&htuLcvIzJ(x&F#TpQ@!lvX'
    b'o&IK))w_urk@5`ihp35{PCE1eN!V4KoB}KEuKvdU2}y#7S-VrBr8c>uPSUZyLD=#Kh|b*}3h+m|K`JyfOnuFxg1nFIu#^l8*>A81t4n+&;<pNS17ZO#5qBvJ'
    b'kt#r{1cA2>`HahA%Fib&g9|I(B=PinKFL67fb|=}C1p9QJAnMCQFi8D+0p^FUgyS3^y5eu{zP@Rz&CamJ6>c9-<94im-MYJ8+0cLOug%CVI@ABPv?}?cG#TE'
    b'`2Pp>UW`;ZyrdGA;#k`-R$A<YuL)*=K`ju*DKAOuUx^AbcWpBvB8?^wox<G~WajKoxY(U|OLtSUWn5bM&|O^IWFdcsJS{F=0ZtegJG#Lbt-}U&!>E=?qvt_5'
    b'xY=zeFx&~rjLYFVJwM%f%X|e5a1$1*|JU=CsvC>oF~&g@ZkWygW-NRKt@3IH1M;H<q6hEClNkuX%gIi`nNR;4>X{iqyBk$nK0x+v3G24eb)?xZQ~v24<0P6v'
    b'Z3icHJPZ}OxO_#2f-`(^w|PtGRi^t~X(e}xoYwiZrYmlIeX-4Xla_hsqzc&nVq<WT1B$w(K@+E_Y*(Mi3*wp1{jUs}SyzN<#)TWj%)VLzeTeEAl+EXA?!VdC'
    b'=ZLn%Co@3o3R5(Gh3a=`6Dvvc_D!gRp+e~&$vh}Uj@ZBox&OcPg|>3A2zKDM8Zhof?t8XV<sx*kU1Fopac*pWd{dVcReVr+_c`9IxWV4{=wuNIB)Vo$6hZse'
    b'_RXfTc^}&a4^%4fJ)B<Z9|sHeu%5=>*G<ieC=P6q*fH~)a25g2+l2T{`LkKP=ebI12I0KT?V|4JfO>lHx-hZrG2smy)?a(=BDNdodDeBMqyKG!8sNvkvkJ?h'
    b'uMRcOrXeyA(+-R(T+~4ubLn9Zi+J@wsv9%?73l83CDW-(<^W7P)LQ+LS*~zihLwcpNzJ#*LGaVZrMn_auoWxStV`#Vsvnc*SVgakj`X)k-|-Ubq^IE?0-Xp('
    b'yvBUqjJjF(@__tg^;g~{CBFYUe+osL?pgb9kHRut#84Ynim;a!7C@G;iV8khrb<V*6BF^S>#@>h6$NLoxxC^={4me#(caO^@F4>a_y!o0+j+WyaOh8-22v*F'
    b'F(K&~7Fs4-w4YHGCMyTO$-fPM0C^wCnd_Enwrj|rWVO6*pFkawr{*@5U2wwYCY)wY5dCEqM_0wVHrmQL);U3r0jXHyjiI-9yM$s!Ypho;?WC~#;J`HDx=jIP'
    b'F@yFAvsQkJcug(Kw&a11OF8V9P+VRyXE<Xfb4<Jv*kN`Ruw~+(YB+J=?aSu)yYjX6%qk(O#H^Wv8}bKCh^MSW0#>H^?N|xZummtb_gU;zr=#elMOd_7EE45k'
    b'5oDAs@_w1>3>#v7O}$D7k2~8Yr~hwrjyIV{oSLecI!bQWi!qE~LZ>o(77ZW1PnE^CK9yS-kXgigBD&2&l#`IR(!+YO%B40j@jP#PiZ1g~W#!DO!8(eRA{Rsf'
    b'mI{$`vei7TdX><2q7bCZ)tY)s+#-jDkeY5tC`@n;uO0=NonuJ($s?YLMjy9~wPALk_ydr<oWq-Dc6-Ar+41_xDG5v0igcCv&aKie%~%f}y<m3s<gdG6D5q%H'
    b'hFr8{;BW(;1Gq>haEABX0}`P+TeW*Fj~5X55DL69qq_i{{}Uuz?VZC->>-1n7Hsq<KrsbOsat-TR6rkmBKZy;eQ<vz8T(nR%;*gGlXWH?qYirR`EEWMpyj;B'
    b'N)b_6rco4*@QAu6+Lfn$BmYVV6d-?WCQL{=7lxTVO5*Q-I$7oVtQM>oFP4l%*SEGe4Fp~yzsD;p7Ch(mNG|1v*f~rH_=g-nSrhYdzc+_bvzBw@!aW&zhb-(a'
    b'SKWMgUptMy&qvAx{ig%_6>~-#GR1$OjQd2DLILttewTEf^Hvnh2Ws=e-tzLq5ykuv4~ZMTHq6E>Q0EiP>@q6!z=3YNG%T)u1+k?}WXMJvp7k*SjA<WPBsf%b'
    b'_&1Zn(bK1~RwnHH5huXqF<9$+2yru0ZoKQTXK}ae_)`U950WJU!NPjbOfv2eg-)kSKr*gPBe<~*fH5(@eD^VSHl&5dC=8nNmyZ<gk4m+!AU|?foyluA2U45~'
    b'FNSGx6=oJkLJ4!lS_79Ns)QA$0JiL?bXc$@pfV~i1y~T#u1}$Djt;J$I1iLaSb1;|_`DxQXkWPgWV8G)V9O>je+MdJRmF7@Q=GlB$gZjel^@IF|8tJq5n`ed'
    b'kHmb2oyg5V9tUvyI`n?6{QOW!-q=F@TX$wdnCD2aV_UOe5VaoR5}!gJWUN0N%2MYV<6;{3)MQ$CeyrPu%;%Ff`a3V2#PZ8Y%18t-;kh`bQA2%rRb8?QS@evu'
    b';{RG<=B-s)Z-0wTzgCjK>fK#@?Y$IYyoXjBZ(}NW>iuLTE4I3-qv+tdA7?3<#i%SRev8!56OQCd`1s)Ky|<PMQOc)vA`dVFfauW>YM3?;<1PTIGHasfuXF^z'
    b'5ke{dfIKP-zjD^Gq$0?dKf5h4S3A!4KUN1W#XEzG1k>-v;d(J{j^nr1FA>8E^wXK$^v4eAlESbnU<>0}5X80DqA5MdAo|p52TAuDqbDBOQBIw+217m`6#yL3'
    b'rUS@2<<eA4fq2IFu`6y~$EDd!gH2C4!C;6cgUq=$GKg$G6Cs)fIwxG4FBz3WTt-I1*@uS)HzR-Kwe!?qaje)6K~>cKVdudI&k#o>A%vW1fGcI|+hJqj2PFwH'
    b'I@4AhRk6QvE7*+j;cIH=#v9eS*}GkwYlr75-*74YJhQ2Ci-0i-^%X5fjE_|Ee}Bv~n2#vq(l)%<V0Ys(HUDZ<coF9GSWZJ4k&tcDy?~2AGlN8UH^QBAen-Mm'
    b'wy3?&FT$HYLK3!`tcuV@(bK!+-O^}Tb*7azN5S_*`pM{3RScMl-I&vbx<T0#QVK~54RDNTh$PV<)=wi(@$J{tN|e~24|QF7g@=yX6x?zi_qs_%Nj^~ke=C1W'
    b'Y*|boKtOuKrO+|EN*&L7Bd_9Sr!vh-Bm_LwXgY>VCh!DE({G$`JHgv#cpPA<_>JCNTmOd&PZGliciPae5X!9jm&644Ei??+0!M*V#qOd4hYe=d&kd;40~_3E'
    b'tB{=<Zo1CZ%6WA5b*Zhz&_Yk^mIjLYwBfF6ImH^Uk4Vb?EjE8%|HtXJ9BZW1DxDALg@724uAx0kFotW7^<r@72JVq;<=WpCDNR4KqbG0C@AGc$;bn)gg!B+>'
    b'{d|;@Rmt%Sal>>AjohpO6W*sRA)Ap^@|dRVmmv=Fws`hoqN$$(%MA3iZE{ilLY?;}CzB2<(C*p#Mvz?-#)pm<9gv6krGaj4mWw|w#KbRX2}_T21w<!g?uj!|'
    b'`gI9LeHUgE&%s;9OLR+s_L<S4J*#7>_JM%uH=3<83=gz~2zeFJuwZ^kFOE^Q2^lYWZv*RQdSxv=XJ4Wo+Q2G4i?^4RKH;YVQ`O6f#K!oEYgXTZ?$7&rqSlug'
    b'biQ~@->-v2UKL#QqF{*Na4ADVy(~p;U8#KiRko-FfNsHFr10QKN=1h+b&_yvC0^s25f{ag!;a}w$QmwuZQXyls#tge;&O6LD3%5Nz3L4o&Eto(s^&(HEO&e&'
    b'gJ%TX)b@S2dVjn_`iFdfMn0+@Y!bVjrrAyk-QWNcCqc~jkLkqiRoHW3#XCC3`>1+&4g71Qr1`V*O~wKBnrthMapo0%0H0<=)ex&1>u=fPhh~v<L&7S%hf?N`'
    b'BORd;!Czj?vE?(S_FO=^qo&a9=A-zUh9~${8wTS`h0xaYQ^i(M!~0;!Q0TbR82qNa!~Mw)T;>uFXjv^Pzh*~Pq!3)BCzJp8^1Vr6Kurq7cqKBqTU!KVB*U8='
    b'CJjAhSe}&ZFuwnhG8oGHs){w<$-{m-%rYxtSPECQ{H(#$551>9nbT;m_!hcOCVpcSU57(~?N5>xFSpS{>9vS$+BG+5HT~S8oj#TI^5vKXI;!If&amxOP_c)^'
    b'Gz`(hbv2fe`RBaDN^q&`GrM8sLO5^cmjXFx7-B~yt$-Lc0NT$O#|JQNPqn+oJ$Bzfj+<)zxWM!B>HM|5LWQPVcSn*C7oZuCP<3bFHz08S$l)X4i{W%taYz?q'
    b'rf(}wg6Qff^4(#gF)NNRDp~>uq)y-GlH^FtAarGavW!RRmB!~!!<<nV$H4BwlQK$2NC*iE3e}|AK}7~~C)7t#6IGgS`+&$Azl@_q{N^*BQ)IQC)W~GDf#I<e'
    b'FOk-!m2zd#>bLlHmt1)OLWez=4Trw3RRx4XkE7Cfib=;x)Ibe*tB;2NK$f*>*x-Yrgt)I|>cbJxv;+_cpy}m{HEf}gjed&Q1k}FF*_UPu#_~p>>Ws~$+BO1v'
    b'hekEhO-}kqN(H#EWJSLBG_tn@R>c$)eCv7wnW*ET30u|mie|`mQ-@CgRcmTAnsy#Rw&)D6_3yrR=cJic+2v7ArhVh$H-hB0I^{IJzze&NU1SQHYTv5%QHI+%'
    b'&BNL5ItxPt+H!QUq4_drh0?JtBtbe;`8QnD9hw*ds^<*V{U<8N8;wcHHofR9{D@%G>F?QjOq;)TU&{&A2t!=!E@_K5CSAo)%jV}3dHillJzV@VR9$kFJKk<N'
    b'gcbMi_4!5Og6xt_!Zd#4Y<$aD6H7Pk#oAjL1N0L{cv%PTLzS|feToOfPx)cC=Wi%pYn1QKgmnqXzbW=;z|)#ABFwOCZFSHxh6pc}$Hva8a!cgzV*8!U4FToy'
    b'Gpz^62^N4)MO&p$SKUj<{0qdAK=Mt>rLo~x6Bi}im4!TYVbJuERPuV5D_a?sj?s30g%!pvM-&xai@?`b<ZZ3}lUmISoQ*+DwEpv6f{f;jG5=s{UISsOP~7l|'
    b'3;!%{8Xu7vif_uM&H+i-(p;A{h5}Y(qC#KL(Vcef$GUOOz@qf9Gu?YIl6L-05!$yb;S$Gsj82z<yZzO6AUV0m$JF`l0-xS$1tDE`oG0tDUX88M=oT~+Ru`GP'
    b'0_lGn-By$0(P-#0H4~X1St*18-iJGKBoh46<dVkMtaY{%{YPd*Mxi8Nv?~KjKO|_Iqz#PXY--u#YZ!nU7q~%icIEA|et71;52MsF-A73ZlNvJ=J@`erV9s{-'
    b'$p%%Y5G&XI1IJ*U1dADTPpmr7QL&N$<g(;+N-}x<M^kV*gSUNpQeP(!y4(09)JX&d9AGd^@PES_>zRcNk_}nMGNZ+i92YX_u_fqV!*rP5UEJ1S#p1f6Z24I4'
    b'?d?n@&lvJ3aqH~nnDY22Ai8&i*Y$%o&AD>6*oO-<Qo`BViLe<>=h^2CIt#!R<ECPAWV=G;`IWYJ<Z-!$dOc&6z%x<8wRBMzr;5ej7GvmnK!4XsnhCrhQwuQ^'
    b'{(GhM@3om0<+0=2?{M07rVGgM+{<5Fo#}#r{EE|Am-9LwHQ^7$1(>FKlHJ|}_h4guS~^mEkv)t!KLcoeWfe=z%O|z!#vPtjt35v}ZW6nE7Gi<o_+BuCJI|+7'
    b'<fe)_X=QifB266x1Fah3bK2R+(Gg$)lUd!8-7a(<KkQ7<S&sy<*=LB~vG72!t)>x}JRwOZ6~_8l+|by&#k>_Y+tXG3h-k)6<#eqE=Yo-W+hYfyk0W;NU3nG-'
    b'#_8>@5OQsR$S$x)#)z`U-AJ}azq;!MDZDeDJlslt*}-aF*6fY61n<@O3>9~@kiB9A=R;7=0K2FuVb9Q3T;Of8VQ}q+fxi~2zoKO;KjuIkl_Ql5v$TGNI1Mz@'
    b'1^5}`Id!PEW_EwlnXh>;24np+Fa!&iRqP&sD|35YPndlO3~948T(q$I-r$YNwt}Cfp2^5(JIqALi5IrG4;#nyR;w-n`g&sQE6wF5WC|SwtGu@w+K=5<O!`kh'
    b'_ukVK7)y(YNi*kjcGAC}m)8ZMCo1|$^i<gvC|$&ThW1}nn;`EpJv@n-OYnGb_frOE%po<-ybUxaq!kgF4eQ=#b7?3ykgDwY&9N5mgCoBao~&R)0P?9En;c~x'
    b'fJ3I2-X`+GSUMBde`?i7-)~%}Uu^L|D_T{T6ghx`fg(<sFw2!UP)8;jWX-qH6U~C3=Dre#_6}K9aDoPmgicpM%H%m1`2hSM$XJ6()ow!*^2$Gkz!}Dy0&)a7'
    b'<{pz)!k&BOCk}RRs*UoYe-m%C_Fn@b<YWW*dafdHVxE43-O`%6t~v?fE0>vmlEHiaBLlN!r{?FQ5|ND_J=KSx8(#}^YmcL<WZ4@Zzo62v@p%5xD$f8JgpbfZ'
    b'@pFUDuU@ekAs7d;NH18wBjgN3vGUx(`2!KOT*7Zj{$*|3GHUEI$r2rThWhu@_>v*b{;gL}3L)oMvogj1%{<wIlszfOPf`0!lnN`O-rY{_Ih2vY&)DtfEoci^'
    b'BdnZxlq;K9%yEH#c9#q0#;u$EEu+Fo`Tuw`cn2aYAo08X{~t2xq9BBS^N|@ffT&rxa4RX`o%=?_+m;nDduGhu=AC6-aw7GU3aisv?0i*_qEYMbGouh|w{|tM'
    b'dJLCF(RGUWlXsq272e28fzF>0OHDW)#z-LU=2BSV=${@SpyKXqt{&2Y#a0_=rC@-!Wl~OYoGvfk65PRqJvwwKe&-BI3{8*{*=!U4*%c&n)mJIAR-o3pxo6tf'
    b'z{ZB;7|PTTCOhLCJL)RJyE%rG0p0q(YiB+5uIn~>u<{Nw_a3t!m;Wb*%VZRr@@KHQ|NY_nnm@%pPJCqFtyJ1ZqCa|w-fjLto`1l%-17Kd#0;8rm<EFiG(3b~'
    b'LIgL|8^BL;gP`JUPlCSW5NQ5omNG^iL_w2=0eUrxK%;{R@wNtx+3H<7h@;qD7G;AWQ#4ZEwrvVKp?eQ`tPuxd@FB(g+~y8o^nSZr)DZqpz9Cb8I@vjXmJ&Ol'
    b'WrLj+^te_u+pO-+wzM~v)n@@y01?iL3A%;lyxIV7_@a)^WtNeFkHz&gZh3UFaH-8qOH?^2CDWwL;>~Ibzkeff<cm5g%p+3NN`CLjV<Op{&y?0|ljGj6ePU1z'
    b'5-#ovwOvD7DuVHG>K^p8+`}hXf$)7D7oS5j7FaUaP})18>Rg%`rmrs-?RzTUMk%WX%VDuh>>gH~ab7B(2jXF;iq+aJ?`9q0HSt=$IdtI641L<l5PF=d`EOEN'
    b'qpK{g2G~mTXS^;TLRq+7y+7*9o`mjDlfyWDiJ}+pP!h!S33=^J-PjXJphPSnum>f1E@@o)N8WW3s{CNu-~mKG`rE7p3^x8_#>oMWYQ2_|sC#~O!=Laa^0u2T'
    b'YR~MB@QtMW!KOk5{72i`0~{co0uGP|OsY(RB{M;r<-o`sJe0cy{L*YYy{8AHsjno!H-g`v0|rmwDV0&7g!noJY>XXb2hZNkS4H@)tutbA{6I14YTM6W65(b('
    b'4wTqA6hDT^iF|?F^;O=$@p!=8*Nk*X`V}Ph0hK;hfK}nL!(sKz=`HZS+G)><avmt%D$b9yU<9Q-#!2EY#fhvJ<bjOb<ah3ASDuf#fgni%gAB{!B$p`>)*p!f'
    b'(Ixml$p2Mi#G3w^gGkzaYrnq@gS*cv*P$Uk@?}{|=cxP*wnVzKmMTER%^`vAyHgWF@|f9)u9|p|lLU5O7%rg`yNxtL=A9+-XP1uTC-C_9CQ7v)h)W$0ynz=~'
    b'qE8tR<Nc|KRK}EE8X$y&(GA52B;_VWx&Zlo-7YVUt}%A-a{Z^pyb`8^Ky6MOXGyECBJ1P3h+@8bp*WC~{M?ip8ES+3fDw1P<X-Mj7(|d8YZ_d3b%J%f?yXKM'
    b'KZm(-nO;k)*r&00lZ+muO@uVkJ;pl|a5^hM=pgss&g{j-zD84=XIj-0%O2^;N<p~3`q%69Clgj=N6<~=59wz^3lBh~b-b>x-yfjbET?$qFldy39**rVBlM4}'
    b'3o)1CAR3|2wUQy_KcV%db?cUY$EskrQR3f<O=uh?r)oVWhUtbAKRUApC?vnpXk#<|BD~Lh&0Bd84>+JBMHlB0GvyfK6pTSl_n|^XA4On0cku|GMRkgx3TPQ9'
    b'Q26Q%hU(^bp?LvxWab*i>3aw5HF+r>{Ao5+hbZ$$_~jj5l#cNdY0DmtOe~aFJW}>}AU#LHZedv3c@3;<m7OHgd%hyh4JTuUl+z$Qz+0v+sV8Z0D`U204ci^J'
    b'Oc2*mqrS+^Lur5E+fGq*#K4mMLsvBJwlt)$Bm4u+mS@oRf?PRIc$(Pqcz~7W%@2JWW@bSFH&1d}6*yF2YH>b&`E0qB30ZjzbDe?vD5AHJ=xL|t4_2Y`?t84A'
    b'Dcm*B?sF22cv_SVP232{i*1J;oVNVquj(d1?<~X$n~wJ;#BTLOK!EmN9rtSd8*dacI-)opmAo4NoMSvR3RK)o>q+muQ+cLh=BCm+PkY5PDpyYRVybdzd#M)z'
    b'90#<o7jOpotFX#Lvc7baW|f(U3~_q~?o~T>q82ikhw2M|0;!|WBEK)@xbqNz+K+!`;VnEIXKLlNP+S;z>|$C?#$=Wl{&dB}lbJ(z#U7a8{#-sa=Z`xOU(nn>'
    b'l4&ADDgL;x;8+pkC!4VJ@>&b@14(p_lMy|}eg_Y0n5dW0J_Q`ZohGui5{SaC-pngVM^ro~m5aTfL(ZN3Mt4M5bGJppcN1%_N6_DF?+U72f6=byUfbXF32VMh'
    b'QO<fM7HR~9(8rR)T2SiM#uIb*E{bmv^c;`2qDh_6-7F?Co_fRBn-?EAj0s3af)<+*-<!3`pQXXQ4-lPY3;}*5^!U7Kfs-eMNdNyuN|gBtPYU5<I}L$@B+aS*'
    b'1d0PJ6ACWvi?Oa<(t1|%_^up#jaA;tza%G6Tcd_fubBEL$go%aFvI4ei_HIm<2&Ak@RMkTvc3C6k#8aU2Gp01TLRM{i=)APK@$T3v~<Zo*`9L(9R6$;sRPX_'
    b'f|KFh{_>7b*Ukoq+ItRNLmtFn?UEhHX?03^I4qQCu<KIg0e49^ljgV@z#UcGfxCUeHTF_VC=Zf*K*Qcn02~_{RJS<F!HxmFR}8*aAxqop6vmk^Z&G@Xv|x%R'
    b'vt0*vT%hnCYi*+l^E?*j@!|jOFKlJ?M@X|$juji-sP9*zR@Kdwku6NYlp7U>P9RLg>YnJ2X4|4l+YFXnkJA{?2?jePX;5~0)UBxF&UHwol@1%^z-2u|fjx64'
    b'@o2ALs~xBmX^22i5fBmrhC9l_<|f>nGLeWQP@0#hxlgTBP^#=^DW<jIMyF+QY8F968Y}mH#lI<p+dr4u-?xJ(Z{#E%G@v&k+g4M@kMy`xE0o<9pg$A3U#?_@'
    b'*A<ZdjUBf_jL2vZ88|S=e5DW?*L1<R^`lxE#FZ-=lQoVG>-hK_Z@(I>LrSD=G3QTrQ&SgNOCm$pBy#=NDL$=LUw`1yI2m}?NW39`71Y8ZMXioNRw1p^uAkKN'
    b'w-^*?(BC|XlHyleh5csevK<=kz!~0uS}0V^`%%-qm3jmiarpx$xEiff)eMTg1iBBzx{ceM>eB3fC{>tZMY=gGiM~naNP9c%qb*oot`9`!?IoOp*MqK29m3Z+'
    b';^_WIJ1;-#iOGLHjn2WPpo11cDORJvt5P8FDHG0iJy>Ool&O@;L%JtXBuZ7+_w-;O!*-9^=$u}dw^Sf0#_gpO3-+!F@388WR!|NaPBQ2icL96HJYTLUCz??B'
    b'f$f-3;83QaQ$KK^AAuUSGkRZFrK|blhrWuP;?LE-bf@!n;`6_j8m6gMIN}36?LTI_bz=b9j+^WZ*hfb^gtVsoUv?goYt1xjlGw4YH5iR<>1}udow*X}(y8)J'
    b'#=oBV%;gqiw^@%p4&)tczb^}K!S059*slbbIO(X*fkL{8b@gOP4L!OSJW<A!l3Ey(kXC;K%o~haFPd4**Rp=x`dQfFj<hYf3+EyN=cI0J=S%#WK0ve^|GO2C'
    b';@hKFSDdK*w~UXvZRf%(8J}qM^1LFg<8Sx~RJp@}c#Tl4Jpjq~HyIr%NMdzBVQZp>kCh3dEpx^^=i^qma*bzz_Q^X*Pt**3)FZGiOyJzy+juwqQtAo51Z)Y`'
    b'nl~%N5%2&#JpuFSC1~3OF;ut<T^2}!LI_?$uKzI_U`0bAUK4_#Lz+D!2S!Kvp!cY`+Tw)1QPp7sqvI}>pE{P}TjDx0eg$CEBvoL5JVGZamhV0?4TyCKYC-eP'
    b'6yx4aaC8R-0t}bR-nb_7WEhckoC%3U5`TR&U}vs*Y;jJ1#}Y=b*Fg_`$e^37RcN=JP4#GVD4Q@k<R!p6sw5@J70op-jRTQZnm2kLClNI>zRTBGsjjLAkYMyM'
    b'e%>e8sQz_HUPGBNu{f!v=l&r5S<69y?d7~QeKM(RmPLme<L-vb7=himUrvpdj`uADMu%Kp1hGgP+f-{c>aM;HOvz(z6z-RKzU%WyJW8|!rK!IvX%bdVtlN1;'
    b';zsR`zdKUwg5)<*qD_|a!Q6E$E5kgV3UGt?wrt<Z37&&sJ`ELzPri~8+kD^oY{Q4tRy=?iR|yhFbsbazsTojIz`0=Y3nmRzcqx#8CVnI3+eD^f>Pc%X)#5~?'
    b'HaV^Iz!??RH!lbSCv=Xf!&y+mK**_gP+IL7m&zGXh~tNp0@w8`egVo<<lx=zDDMb4p&Cs`dRP3DoE+a73-;$Z?w<q;YXHklM}vjmI;_94>5;ZmMho*7rD)z)'
    b'picu>i^bQp_d|^m#2+~Fhp1E{s)AV&p|vwBheqsmW4(#69Y=?oA~a`>?c&lMwhOd?Jp`f0e%>ymsG}C|U^0}r6#6neivwcH7)KQQws~pSO*^(zm<%=Q8VMkJ'
    b'O24ha;-F{Io!UJdX#sE&#cxS}gl61w2YLdmg2u+}tr3(5qYcz%5(?v6)6g>s+%%YT)g3gPpk~G0z6cmv*VYE*Z$fv#dQTPqL<b=qjg+8Zp~LwLXe%Ip@G@z!'
    b'NWwV{Oq=lGo#4WKUw`hBWuJLdl|&KnVDd#h@(?R?;7V(m*nIYIXyc89Wbx!AW5Mf*kf=vXjw&Q=B~%vrb=0s0BpK*aV`@B4MB~3c)ax0<y9mv|hi+U<V#Od7'
    b'kW#Oz9D0Dgk4Tw!oEsIiccN*8FFIbqNO4!9a7ESCjx(FB2Cm%JW4s=&<pZ}6r2sO88!}cYD@U&I{!-*n9*W-+)q4qswlb_sUD(?490-X5fA-rpD`S6V<jUz='
    b'008b&gVdj7j(Edl@%R#gcG0>jF(Wt_E>V`j%=Y^80W^g!1~|=f*$K-FtGz4D{z)m41OE(e#7^WWa<?;kxfy}oj`u-nq;{ovGcOK^5@s;X)a5dceZhs#kci85'
    b'UEi1dxE#PZ^qe3K%^2tlUA<qWR2jEVMyl);3>q$Z|7kutBo`sgwuWO~+kPV)f$Iz7J>MD30KH8g=iL%9irBih%+E_4LEndZTv{Hev>_3Izo*=~?A}UZoQ$l('
    b'YApmlyMq)2CQnQT4|`k>NII7m>F5ZG`Sgs_FlXYd8svUS7sS>hFrTh#1ryoQ@TxC`6F+QPVm1*X;?$s~z`aWqJRdj4hXS=}t>Ltv975|I*&JRlRmnV1EvZKi'
    b'GQJ9H3(fE|K>29`8S8Cwz6sntsPA9i3M!+AU<!h4ifXk+#=sq@YMybkUBb(lgbdMHZR71PL$t=$6q_Vq<2m8)1xCV-C?(m{)f0QFwyMDnfU(18aCh=$Nj@G0'
    b'oD0gf;DG#|(yO8TdO_c(j#|ic?Xd*s-h<m63kTjHXtFp0xg4ywgjV-m!^1hchZ-MNp_o{r2lmv&5pa%x)DNqPWK~anq}1GNXd1&Db+MbT%RTSfg4{E88eh=X'
    b'4aA}@0}F%6c<x|q&n6X)YRyYqa^<(Swdjr!et<z~V-2adn|xzg8TIH1%k1t~a@8EgDmSX?@W*s-FY;I-b#unKEqyM_TVXk3)ecY*D**95c?jn(oa+o1@&^|O'
    b'O?Jnl8BhSQkfK2SAa`HK%T%qz3>A4xbq0~VfG#Te<G-{Fl;8Uy1S2xYL<cGQIgdsUm6_G=(*-e{9T_`<b1v|?1-+5jMO9G5(G3<W$Xj!fU+F1pBrY{=mtKa5'
    b'RG9Ipg*Foqww0XHV4)@4BJJX-KY%@~e64E0SWX0DtP;O#Kvt|vpQ`_`kma<uMjp2fr6I3VN!M4xIlI~NhU1N*(q`{^<w>}QRAtwAh#$?Zu}kYyWxCupg{uPD'
    b'SgTg^1!LCrIJXecCzGcpUU<=Ar-W|LKHzQFG2R^pHg-{0Ebk0KM%s}z>kQL>H{Dz2ZUL6<$F_w?V?#_!LA5Ytu#C&HJI}I{TXeLTRHFb!StZll#}D3T&<t40'
    b'OHvkS_2bTs)%K`<@6c-P9!+>5YfA$wNr_X*C#jdZ9AY=}{X+d@=tH8&ofYxP`qWadk7dx%bN10rQbV;(<lAfQh4aD-<d^mHNC6xvfHt}(&%|UiA=nZEU+9^o'
    b'W=L$rCAZ@3M(eyCqVU|d(Xhq5j8C_(FVdoD{=)65G5Xl7J`n^~n@8a1w-w{k$M0|?tZU}2XY4vTE4!DdKf)49<=atZgG`g+d`Bhq51{YqTD|5VC_}!W4Acpx'
    b'8lMtbmMSYNpHFiXM)sJ#)7Tg9{Y$h#taEmW8I^^0CICoGE|-QXK2WWJdmhx$8}`qXh_w}>WwUTZk{L=tf0|r!PzHj+57go(zj3b>x4mV@yequ=fQbYA(aiVk'
    b'4;%E>1;G2P_{wQ`=>Vv^IyjU1;d<^ukwNj~o;BciUi4+2wk+rejh36DZ&1gHY+fn}uO$7y#n<w3+A6<aun=8F%$aJ9R#C=(<a-2J#R&MSYh^jae3-Y0YB2Eg'
    b'KQVB0EfHoHq5+o9hx#96*ZCZFc|?|NsdXRMq!lpM^(@<XIdGp(-m^pDkzvqvR78yog+%}~HsSVfLWn)Z*GVFhxAP$iA{S&nX*qbvDD4caivv}v+#<7NQd0y@'
    b'Ie+3&eqoXX{#=HBqG2ROrbZuJe4)6}!qr0B36%nn0Qii^7WD<y%3&*m<VZTRe>p3kRG`bv49@&JjFpx>0mPtKR{po9hw~ZZBkCHUWS@=u{-E6E;|yy_3V(sd'
    b'?~nR?nz$Fhy#IUG9$bkm)d}oq$2@(bm}JEb54z7ikz|^{1r8QZ2GS;Lj{azRB$ik;i8YT_dtQ|c&EDBx|3I_%*yb2$fVjWT82GGOomiE{J7rVXlawrkDG_7X'
    b'V_e#l$WZvs&#V#fX}tddu|{tIo~#M{?ygy&@NHwzpb2V35mZDG)eytUF&YGCd_%OS$^2-=W2VIDA?ahHkX1$OfmTt-@<-rpd-}>bfBrOSP6J)T+1j&6I54BK'
    b'+zw&af*{yo9}-g!${t+ofmi!Mf>Uqh@5kOy>uqNRlv86!;Vgs3Ppo)42%(vVjI!RxXH7FRHcCh8`x&t71uG7BTHhy5`x%N$BRGIUrzs)<<&VF%`@B^y8+QC_'
    b'm90^ToW0+^hN$_6PO5i87__>1Zq?yMXN6q5Kpb@*k_{8)U?~vXwd~Tt!~y2;-<mbrhbq6GzL;w3v6|eXv#4gF83sTSG&u_zDI->X3>vIE4iY_|)J8MqxYfdq'
    b'C&YO5-_MCc$RTz;OL;LSItp)jOBc9xYo;2Y@j#7%4KCv>`sl6$bsRBBvQkSiS7`?*RZnyN2*q7DR%vq_S1R8HCI?l=2csrXBs#JO5K(J<Bq?taeY5pW-uNI>'
    b'bk$QM`6ispC>-eNR9DXl7P%r=`~^D2fSrLU+yToFypn(;%%0r@<5~^GiUzV_7_3+o7!ZJZe^>F1&bEkxQ+$OAjt37_c`0S1<ZW824DDA2x=y&rDi}*#pU8B6'
    b'RJJHER%`DHBFw-nqg1Ru1u2_3QB<4DSpOPqDAY<czyetgJa}RV^LI=OnPzlH&N`##s`!ND#J@L*#sU=ypjj&$b5|zMy5f?xMn&=t3{Qk=l>#46;Ez5>M<oJI'
    b'Hct*XItDji?H({-gO#V&u}9SHD5lX!rXrDtKOQj?x!B^eCS6!_T4$AccqR%p>HV#$g;u6bpQ>*m+wIm7L|w@C!Na#z#3h$E`U2YX9&?;mYN#+b9DKhVyeE|j'
    b'&y7?}Bi8^IZ>xRhZ3tMw5sS{T{51+!fv{lL*Na_(b9<t2dZmM=0flzwPpyt~#)UySI`eHN;x`N4nOQY6Hde|BN3dElVs4DxU@%u9f^J>|y`kI-i8}{LDrl`F'
    b'DlAg1P;U1N+q6xSYXN4*2{l*3(A`(g^xbThl2oEiI5zPOZa9iKhsn<v16vOjwBvsKlhZpwsI^I>z$e<gmR$LQXCahUe>jtnzU@9g>akyxrwyoW73Zr=r9vea'
    b'JGi8~jq}4_5ZvWyKb<!_xr2>QhGcnXqY?1Ii)HhE$*X>?J6PH0*jBEJo3@4R>`{#}De&f}Ly{jHRhHZz5a_2uWVG>=<B?ET_`;fel}aF9b5+9Jcrmi%ZweQK'
    b'wW#`~Yx!nHC^J*+Wws<ZE5@M28Xz?|VEEvhkNkz9r3&h6PG^V@=2=r@KA)Tpz2@SWdAq{`jhT);=qK}Y^Vh7glO^!^21!Of)$l)t;Z20I^NWAm3#^aErV92j'
    b'$NrfVTyyY2VwuQ;Ev<ML6c5*TTF~j7IeF*;{V<jrtD<C$W84Q|9`#u_<7xJgNqlOL?OxUqpMn6aPBU-V@*vTa;Z2sME{%caxQaLq#A4y`lZ*W3PdM}SB$0cz'
    b'zIwk@DA_z(C6a&D1vWuqoK$wO2-JfS2M)-YNrL5ew-N16FXIK6vaC8R6%efJ12Uu*=kvW7H%MidQkoyDM)RZK+tKf8mD&2v8Q|evdSf1rf|5x|3n$5DG!zI@'
    b'K2;Mh$XyrK)fip+ocf3{&+Gxg17+Z&<E*)X)a^k#TrHuYZPB>p>D(_oZ>@uKA*>J|-N&;&w8wQ_U{|lfkNloW@@DRIB8uI?*A#S&O%al&>@e*3DUhL5f^md1'
    b'HVJLS8N;a*PBTr1L84Ig-xR8KE%K(=%~B?$1D&2>_9@Ue#q+wgE!LtHyV9EQ-y|!$A-c}CuVa-H)Hz0960CH?I-k!IDcyM=GWxcv1Bqdl3dYGRGq?u0*}28U'
    b'Od!pt=_gtAw1wMwBHg>~ROd;udqs~aVF6FU2DvdnvSnS!L)XnwHxaIrMf+g<=(Pt2aiA5zpY-szs4Cx;h*Pc!<z@M^`Fl+bI7(Q<-=E#%gARJ~>jz=sTaix7'
    b';tvERUIYMN!S{Yv0u9Suy(7YwtWUeq4HBBjl)Ob&^g5VQrdKV7(Ph!{YE|Ht#IC_%pAKHFa8m3aO-wY7Mjli$>x#W-3Rj12S9g!V($HstFIj;Md0*hl-ZYA^'
    b's}%7P=ggQvwqFMF8v6(vS#`km{4!cj4KBkMn!Wy|g8L^I`Au?j2$JHz04+$DyjWf^&a^wqs!txo-NparLHVQW6A4@!r&JWwGmkg&a}jvl9EJP@g)l)$UM>6E'
    b'Y(>)JyE$^6>F*d4rDp?5+Ngxp<YLb^=ELmRboJlB;It-TE$|xk4vBvbH)aOwMo5k>!U_m@N0|J|I@y<`ac4ATxt<v@CwRpLP9|paI|Fpy)1{Zy^Uo{ov3=VQ'
    b'^zL!KDRgB&9XkW%>^kp-767_-mRxcDK{HO&Op;$NOf`hFtH(V=ICP{wA}YBS<yj48<H%5YICtjidlhG{g2s`d(sE$E4_HoD4xie5YY3_l2yoWK*AEdfhKJRX'
    b'|0NU%xj%V1tL{*gRO)Y<Oown9SEgtE*G3L)J7RD1QIB;^L%*)APB=%nZMf+ewcS*Q!_fE!M|gwkLx+U+FnBTvU@IlJE*sHic?KF=nNpXnG97L^vH5FpDtc;h'
    b'Ge-THT?3#-6POl@@jb*G=wU>4ABq@Br29fKha-kC-{Ar!z1JY1VL1CG@ta|S*uuBrrp}*>3%&nsbUE!ZuKya0pYfhX*qBwkERP9FTxNw|67PcL?1D2xGynnp'
    b'p5<898FbzXKM86zpoN_eRh*Fo$?_#oBq~K=%GDHJay&SFXKhI!i4ct?W#Z59R+)3CTR4Ovp^qLYA0}I}L-CZHBI}`2<+g#nWTW8O*XJ5~u_zVJjCbCn0%1Sp'
    b'K{v5MAj}O5yg9Q^i##Ne(S8s774BSWO@2vQ@@Xc)9T3{DWwaLd^Q2kNL$3irQ4Yvuy)JvxXK|D~@tv%PgFjZo0{Buq2QG*HOYNm&eE-TVy)5Pi%I)`OqUmm2'
    b'M76!p;IRS;$_BejC$u}2lBdLvIU_Y4yns<54YV1OrG^a`sMTzs0IGKGe8utr#qMaxl)pvKjny56LL>=TO=(Ya!SRSx>7;0k&t8h{EaEHDPtI<;BeUdkf?Z(='
    b'q8i^)ohiw2U*-x~w1JgDYB+wbGjl;OerQE&tTHGv85#JD#2oloZt{@)N=|0rtc8cJ+zM0EyuE7`ki1O1Ka3u!`b$ka3BN6FotgiMBhw^5!HT@juy-RvvlS+9'
    b'N8}j&lD@ydcG&hl8R1?#nvHOo#MUZ$(9{QSXnKMSB$zwZJ6^1lyHiK+7L;AUVlep-zxV%-&zF*D6{moQ)~PwMeQ@4_$NnjZ87|z4ZR^Qqc+rxBLyaU^ny|NY'
    b'kb_N2>689jx@a<BbO%x3Fwh+aF6Qpc{9aU7e3d>HsL{Tlg#6@o5w2O72SE=116t9mv~JujN|T6cYts>a$FC@e`8UTKcBeIf<05_gfo2vG5y4Z#I>U3%C~rXp'
    b'$lvHDy{68-zTfM{)#rI7WhlUo)yl_POQkwNkk8c1r63K45FFrJ`FB~^7}Zl{L@Uae5La4?w3v_$$V~aoyC<WYt;rEEPy+x0*i^jG71jrk^o7uN=nJD*FjzfD'
    b'I%GXFy)lzg-ZX<OSfGGzOWzngIspW!uCJKa>IoqD2`Z!^0dLrG$9;?Hk9C8y=Au!BfcDw3V1L-x*tIt{E=L{!d6W31s80gb5>A{J=9HaS&{!Ou0C^ulo<B^1'
    b';8Vw#9I>arOnYs}_&!8f@*Fa;ku|aYKqaY`UMjH&`n1+C<SyPH>rUw33FkiS2e5qaGGu$S?1eO|3gIWKck^%Qwqm*v{yH(hd!0?XbJiBrZaBJKNwVD8zX(_o'
    b'F=IaJfcb4GC;Vlm*YM&6$FHET*_-Z3;++-!i(NxCZflnnK7GD`+NE)hD1ZPev%b`OJBX3ntx`53GE5_AFg7+1k)~sJw<^Q7fdj4LF+?KTpu>PRH6#s1RfdmQ'
    b'S<B>}VW^8yF%3y|_3tKlJOi;7^RvSKfI5?n5KF^;npnv(;>$YS<|RVPim<m$$%^c;!_j5ki|dJ!A(;^DY#i=b8}Z*+kbf<(NjP=iu~e%u3NNa2Cl)Iz43Dm8'
    b'cz%eBUAa(kW)}J4;m0zJioh-($ZB_(egouQATBdyWZ^#&;suOM52o0FGhGqv3ah=tehw!n*NRyA5Ni;EVo3OF#Lz`;xIDgV`%{<{_36zx0zI{61XGt&o<0L1'
    b'w)2gUuT$|+BHY4=gS{=+hcTwIv>I~n`E|~s^)9z<f+;ST5%OQgU!UkydhuA=izUSzSf74t+Ox`u2|+B^{=3)}aZhOYlE>=9ks-@pU}#5bZ5-Cp>ZJFD4Xgv='
    b'd+lTh8^l`@C1ob;(N9Cb3T8SVKN}h_$GZ=38bBKQ!gW1Ur^-OLl!w^$8`s<J|Aql#7c;Fk*S6h09AJ}Dbh}A%nz!uqSB5uDOFI5f^D#`o=UGk?aOe+`$v2D8'
    b'+qrrTo@bA8npt-Z5`bP9vVNW*C_D+3jENim@}BBFnYiHOi@p}ArmV-(K8xG5qYco9Pz4M;T(xDrOGmY)?4Ah=5y1H0AtAHr%IOyeOp#AmTJ3~n9{}!ma!QI+'
    b'0oX2PIW1QRBmlEtM%fqMI1c}em3~zCQ4u!z^Xu*G|ET;->z(~%onWTm+S(CPX6F)H96ZO6->+hOi-H%#how}!7SJ?2DVQ=hf9ZZ>0ZCMLhyqU?)i@55+L;MY'
    b'a#f_>5dJ6DldLh%iJX8#w*&WFYND@f$Nx97Anw+v>CMkzVf(ZDqs7lwwhec*a=09P{O=y<Zp4q?v}p>2i;>Cz8~O&x<U?T`Pzu84OZ5Psk?G|Dw~UEu$txM!'
    b'T4sEY`7>Wxrg{xuCj(XD3Q>w(xyZ<qFvZ)AVR(dn{*`E-F@!uz2K5NsO?Z@DbYr2Z8rDsxis<(FV6FqyzfJkTiXDLez!K(fWVf?l#pbwCl-an@j)eRY{PO%@'
    b'|Fmz-&7V5n03&N{V7Ez0c`TH}TtzGA_(zl^2YEeZN?*OPRvh5gk51Mc&L@YXe4VywWJT`^NJ<$=&G&8UqLx?f3U77puwoTeS3U({?cBFc2bF#7^&y+Y-@ORy'
    b'AWa6n^-#$9duD*q&riK1yq_1L$(AkQ5$JgZvOT&BtZzsl7<()%@yM`<&F3zOH+f>k+5csxxKVriV+phfV7)N!Q59TD*(|!!t4GhU@I!`|oSoUKJq0r&?tI#&'
    b'$6ovyOt*=`hw=O{!;WWCo?!l2cly|Qc_wSjmTBE&;A9+TzE*D^$WH7Cy-J83&nnREKLWtJs}^0<P2A+5g5>#S)eZ20xGhSI(Gi!vc#la&+6CmGtA2PYRM=?z'
    b'AbYjVpC_Qlrz^w4QiI-o&}K<=qafAV4L?~db#0#+wv-sa3SB-kGRZpN09>doO&w-?$Smm6(}}1b_(?8lq-C1=i@mgM{P64~{~NCv;`Y6XFM=ggR6qdYHU%=*'
    b'x=DOz&m7%JM$rQO?sjTlA68<=mb2&lhwF+}*9z*1Aon+_w*&t;iYvnJpPFN`g1laAGmwCOoEiI}L9hTFpU-S{Y-1*M2#cYL_ddwmcU)j`F>7zB+j4sYM`Kha'
    b'V!o=|AWp4=c3F0wiY)`3&DzDoL*Qwc93lbKwY3(foT~znJ4Go$F5Ah7rZ*|Cg_glIeY}T8klk;>O}zm;rGr0dTL>;Pg>^<+)phb~A6k;i10km8Kq?T~c{v_L'
    b'34D?)zzQ0ay`qLiUzKSDl4Yav)->U3^0;Tm!zWV`IJqR&NtY2%t7B@8&Jg}W$_ohcvqlsfx}~H1g$AIG7ga5PsueIN)q-Y?4|^v+0N=4B+&1zPr-cbaIR-;D'
    b'FDHrM>M-fi@M{ks?I9N;Q6!_0O=cG$&P1c=(yy;Y|5$=M`!bF!9wQxa>Y=p#*3fRAm9*Hif<j|pQ+vc~v+-`S;JFB8IthYL*~!5YO^$u<b|}}cD}^P72q(Cb'
    b'bens(nyGfwRzvO6i{5G1W)wYf!s7#Wxu-zIiLSTmF86cd^MCfp>`BNc49}Inzi@ahnI+!BZ$?d6cAm2QazOOJK^*k;P|tlN!PE(}EkQYMDmtuSma<tz^uxeP'
    b'ktc}X`8*NQS~^w063*xqGDmRc3m}s<tGRATc85K%2*N>nx;tl0+ypcErBF{~(x$Q}M)@p#<(PVCEMk!Lb0AIzVOllVt8!p)khwtWRK|cS%Rcm{2`EA$Rh0?3'
    b'X(O-Wh;09dCP~!x2!TgG$(h9+z_L(Fg$EUKH-R@kSv2ojoewn&u|wh>e*)b{VDa)Ph1#f&DSEKd+)dDM!U~P@6hnyr0E+bKEOv3_;{(ULLl;n+=BS6&z1Njy'
    b'rYr|V&!{=T1QiiS-d%YWujPwBNZ9%s0Ll{gTzlUZSk|FaSxOrRcG6u-?V8y%o!M2*_Y*=&U^#MG5<MuVT2miNs{oc{>-r0tyhg>&rat6N7%_T{nOp)r3o&Ia'
    b'?e5KA)MN*X_})had51};U!Q^!ybi;xNJmE<lvS~2`(i*nUmQAYI>+$izxu|&`OoG*2@)<Gp{O55S-ApO8ldzoM5`HUbKkY`!`;G-4=M1`0Vvf3jW8~&rv6<&'
    b'Xbq*H#_!0`IS6h~wiPy^A~1?)q9=IV=)kJm%bp~XpA1&WOtDO8J1cW|>v)MF+~1Gu@aje;ZR)wqoFk%1a#Cu*CE73^HII#gS>!ArXzX!Hkqckk(OWQ&09sVr'
    b'!JAp%ziS0h;Ml#>b2zR1Ek*&%>#jWQow&4*>e!!IP>_imVm<Lqk1AIq)D_NIA=_m!qxjzpCCug%4+<10CnSt~s!;vtYO#XBEKGMI^=i5e-EO5na^(BQ(vW7='
    b'Z3z7+vp3T*o$B*ze<3%a`3!8meGFyt!<QjJX(B%=lA>R_$fj@=wXSM0PNw^1U)gUrKg<_G)1hW+BU9&N#^jcV&T>kqD~B5jA9Idk5V2KZh_q>*svY8tz!cGu'
    b'3YcWh8h+~HV4U}$#yINE6)MO9VuGKGDUi=FRk%$97Uh6W*Gf=bLp1va765^Li*tQwL4WZA6ti0N3qfNgs-Pgof}^2HO}0zOYOj@YV{cTuwG0{IjbHL%KAUl='
    b'C`mY<4yyY;iE^dt?0c3Vs>$uiCq)2!H1OokA4f@Tyj3Q#;No01tpfZ9_TkYYF>FS1(SOJW*RuT*<Hog|_e5l%$iPf70DdxHpVv2#BD}jDyGq33tU^qcp2c=*'
    b'oG1#SI;V}tf}M=!%*oTF6;Iw>WVavMVw$>gX)FlX#{mHCn|9`11p#LcR;wMe#4@+%(H(7Yl$OK1pj7iiC%Mrk$pA=iUt7n$8kDm<cvmH{-I=wmquswaZOA&T'
    b'd@?;TtZc6KGbc6geJpzKze<q@yd=vIuS-@%k*@2T2p@pZ+nV63BURyS*z3~BAFBpZt4D=a@*!OWvxQ2=A*yVaiakE52jXDGaz%QjQ#=5av1()HdsPd3*queL'
    b'n7{ZzW*AR`MGz|<XZUsPvVcuOBOq>aqFFHzB;i`4>0nv2c<rYuWnyuGW`s3#VKEd_ao6Z9HgHha8lEftC=UjLiAbWtCREm^s*g#^?Xkr9BA6u+mVE~=aC*OK'
    b'wAN;rIt(P{_yt`YRVTYyt_<}&6%r-X0C<>M3T8{!pT>HLitJDn<W=aui7^i)wdqDpOdWj#(=r~x5A0VIb!G->><RPI8=0WU>fE!{Eotq&-60e;Ft6;B7LV)n'
    b'sIK=m7C-`C8fq<H#6|fLn*ZOL2Nq{Sd|o`mo25^v(GpM}K%)`RsN~XgF=OHn<(FMF2iH0>uipYyq(_g$I~-DY&3QNKN0%mk0EHX7*)L}ojHBScGNmM#Q=Wik'
    b'R4O51?P00V+6{}J`Qjx+5SROr(+a!0r*v+gI+QDS>sv3N>k>8EqfA5HFmW+r=kMa=ljVA-SfAcIXQv08bZ}%6Rnvo!+3w=4R~&1McIGc}nL&u5^u}&HP?{=5'
    b's!A}tLs)K<a<#J8^GL(~ex_|-Xxirv-s1qm<i8U7BuQn|@DxBFNCKxp#GZuFWJ+*J-?6)nI}V8o9JnG4!f*iY`{oGjb?zUTC0JGUA==$!Y#QEnvvydxENWu1'
    b'c+xS9#_}x7biN)OINo{ux34j~H;JUTMv!*1qToMeg%`EYOT`U7?nd<GslZ<^hT3xgZE)o$b-?YYYX=HVXg7Vgp+-LU@t26s!Rqj<`isZ=m>iTt^-6R+wkIH9'
    b'S|#5PRRpJe=Y$}_1J<N{`P8+iYd;(bfx{ET_F?D9At8VEayo5A$wKnwTE~f1-1(2v=x0n^3DeAXEMEro)LGi3xb1AOXFQwGz|_a@_o5P{+yqg}K*3gpWk9LE'
    b'BiX!bo3b(%^@W>onqf;OTpMrTYKMRiA9lXa<V?2NEl_O6uffWWpCLfa1GS5NCdowR`4LJ7m<<`?Hml+ZQlxSQOCsXU_S(A&x6zF?S%5z<|Jy&vl&*vIKS%ts'
    b'e`y&FC_RbZ(sHODeKEVcy~4eJ&xaPzY`8w)mYE;7upzS1F@X0wuW}jCu*q7jD7QSn3?pU6Rbg%5%mo>c5Z`5LpCi?)d+%$CVm|%@=(cC#4mNTenfoIUTro2E'
    b'z#$j@lB2G1+YMdaU$VVyU->Z90&K4M2fC(9Zn_fdVdX1gi2$MvohBE8@@n-rP4_tzjY9~Lt@^*h#BP;;M6cNCobevz3Bv1M(%wsYfrpw`E_92Z<=M>I&e^CL'
    b'E;sPpr+`uT2SK0*kT7AjiNIyN7dAb<FvrjsfdS`7W*?{?-sq$q$|u6h6-E5K?Nc0A>hOw<tue}K0vo9M1HxCNQ#(hb6VJ^J80M8}Mua+W&#3VkZt_1+CL6M&'
    b'Y8XasIG@BloQW<jK~Z$H2b)h`!#F8<MhPmC7@+=DAY^Nu;pI1eN%;&6?G-ciPyv~@e3AF2;vYI2gb0XzS+%l4zkY)goP;cBrXPMIHK1(`&(>7{Hu_gVu@<TG'
    b'5V4$ehO+85ep^AjM|Ps-)2zG-SbV`)$A2x+Vg}Vz;5Q=%<FafUh!X~~OJIiOA|}b{v1CosqqHUU;k;)RP}kG#YcyeB4XUrNgd`x!_IXNXS&DuOUsP$#>^XHV'
    b'4@dld*-o0B*T7VV$a7@xH!ikn31fP!O}JUY%-|ID#)w}n3P2PfN4%>Q+Yef7Xb?{p?*Ih|Yub@CV>x_ZB7Jrw3o}+}_|G+sGJ-8j4r)2IeSl&^=ztpjFWwUl'
    b'tr)+Q(mPmquuHq90c*ta?>DYdiXY)&VCV*VaAi}(Z;xD8x4gR<iT;Zh%1FjXJdd1JlEGt!LZ~gpwNnt3uoM8&MaUWIm(-}7j4QE-b(Rmq4pF$G1oFBR01*Fp'
    b'bQt?aRlnnqDTH0&fE8&(=n7$iS_v@f7n6(G<Co}#Qrs_OA86RYR2)CUs7k5@sJ_SoeGB;}3BHLJp>WIRE~oq>RvIDJ;1f4$MT_bZbxIf-?eziUl|@cyuOaXz'
    b'se8Ow(*eam|3^*eG^$MV5dOUbL$DQ9<yO`}>x(Jf@41#_usF>}wcB+ag<dxJJ>5(WTar;cV)>&AKfY)rst?3(rXc#?ZW%Y|)yR_~Kxe#775+*$q(8;2D(q-r'
    b'MO}^xci;x%GS*@4WGKl#*6+|Hk|OT&P#rvYzThfp116zz0Srxcrgm<Q?m*Mq$n+Sq>P_G97RG~<zu>;|1hC&h*wt{@w@#*d*xA66>E)sygk(FwP|D)d2L*0$'
    b'yPudp{cVo-Kr@aH_)QQIS-1%x$e~;*f^wE3UaGv^gG_U!Dgs|#w-p0%WVM8^ZlmO8;rC(&TO;IUAYS*f;KKG<U$fi%7ozQpOuS?a2^WHNPdTepv;eM=t3%~A'
    b'0CX?Za+Z8*0VV{N)Zu(o@`ffHKLNDaRnB=6q4PI<7rNs&M%WdxlTI3aj_&e~1p+R)(3|?aZ7TTQIiUZ>Y;(*won!gzh>o*6i<=u2C!1QeM~YJGD_La$c((y;'
    b'xxgLo$&7fO^P*Ew3yiI}w<62l6TvPSg`AwgWvaI<%l76fc8?~$b>HywVKuMd86Oab)lhKD=TK1~@%s=5QEBj(xmW5O8mX1>Vl#;x>qf4_XbRx(@D#m7UFLEV'
    b'v=?uhibmRI*rFM&HMH=?0HS$6X|46;8FH&5VeR$v5AoMR)xJATp!Dk^)46C>mT4x<^SS7h6VyO?IvcfSmhegd1=`vt^gS~xuThaU<0vUv!BIwsRM>H75BIi?'
    b'yKLhXO%b7rD$Qn*-jeL~F9`L#+I?K7OM%bAMv6633^U5#4J~6)AfjEdRgO<Q3GMDhrPUehFw@QSl&X-J1obP&AN4p_TKX%;hqwJWdfF{>!G*r1lX&}8S1OS;'
    b'aHh-?<}BolwQVtzOG9NjD%TYkD@0|TaYd|8+qVPMWP*?jsL+=RPQ^GQ4U^G5cV~wJCm<YFtv+hl)MXw?xs5I<r#6j7t2o5o3BeL~j$wt7^$D@7CGoJmu7X4s'
    b'OleICLHV^@aB*|K2c8web_G?5Rst4DSc)7YbIKrVZ~7PA$zcVlw<Ss8f5eLDM*ECO+Ktq*uSMu|bVZUv_0!Ot1uy`GTgGFvoPB)Bk>)s=s!ugRjQ1w@BC(H%'
    b'L9ujjwdztO|NcFtvG5jl1gTx@tg#@n@ic96940yO4?uvh*ef(GM$6=SMc84EP_6QDz*AUrLrvtYQSXJwA%-Q<M)gv!RLvs=0}F-HxXuyf?4`Jf(?Wqwq`FVc'
    b'{Hkua+x;|+UU{bEpVNqdo7(R(h=6Wjmc`Fn9OQ~39cS5f%WzN%PwJU*_hJk1gE1G*OUb-H$W4WS=9p)B`)o763ydHjr9Dpl6gJf(N}&8v%L$cPGbF?GGBFy='
    b'<EFEKvU_BdPb>==3L;)2mUtI@Y4-n%@UVeAro&OZb6;>AiMl@%!`w_>q*^|F!eQ_??B!7hFgh1n(}xm$g3s{X*%OLDvxuyW=f1~1KZgF(ZYKnACK;Gqqye0$'
    b'$CMsn3Fq<^1V6jOI>>{~gtvruj?>h(((;EQn8nt(5p(s-;8;>lJA>W@D)MXCBjH}SMh$$L97Fr7F+vKL(ot|i?p!qeifxpBe`Wy|?v2JiLMdlatA&MBT`}oI'
    b'@fa3JlQMC1=qOG7(Q$8!%c0+jJp@h4V3|p+oO}s2V4;GWNw#x;@Vl5ltvKrL)UxVup?IPCeVHdV)2Q-U>upBPjuA6`_c!V(753IkEMkSb&LE~Z`%7pfN+Q%}'
    b'4nXy3qK{V%24DLw)nc6hK34t<yJrrr(Xhw7!sNEh@UMjs^mvV72LG4=QMHTwU7>xARL#JvH!aAQY*z*yLKDTXa^N>n2$l(LEaXRBmQY+Oq5`2ObZCjz=^Gp|'
    b'4HU(pQswZLbt^M}G{~!YyjNFSk;-4^NIRDT!P{Sx8JWTk4g+zwn0LXh-YGrW92P;`4&9S>Tkpy$ln1)FuYYds=DXc7qTlUzXFXfET88^@g%xUv$L;q0rC-;N'
    b'-xrDBlm@iD1Dim38Ae$*$+dKe>6fKo|0sYZ;e*{N3e4ki&s^R0)2FC?d!s2IKh6erNYqwoB>YkO`=Kcb+ZA?+tzHJD49T1&7Lw_L_@8n=mE<~obCx#|lQ~t`'
    b'&7bq42nVAKyK~*~yzJ<xq&p1}k<LiPO)R}f|KbXgkBp{@p^1Vi4)0i*Rvz^u#k`#VlX9ZsUlE}@3P<21dX6zS(mfJ{&?n=uvf%JK%#EbyOOKl>-!r%GAJlgn'
    b'=v;rcOZ22uyM<G2nl??oojqP%sGDi_y4CGk2pPwaXz$J|5+2)I>zH&S$V8XoOwTd+!use36J`8jg}hsQYfYUCUf1Me$3yOA(sNW?cQrmHmBGomwGG->smaUO'
    b'Sj;z;!;(BEgn(w>o3Oxoo#a8tJG^nn$r(c1w}bAzqPZ8<9|+!~6je)f>Q_l&&pINdq)vvTK*h@Y3Lw0`sa<(CXpr1@%BSN2#s62J)9Vvfvr=kCV-$PupN)Pk'
    b'<ezM%JvO{hY7z7-x*7TQiS;p4w^Z#Pmcog70sn(GXxU;O^~v947j~RU_kBdeGPAHGuLw|D$UX}SML0RFcoWT=XOZ5se}OY$DrdAkNtZFt(M=UIX0YdYSQrl7'
    b'Gif^NMa>UYP}fnwlWx&t?`j#%E0a1d%9xm2j(x7{yTJLrCrjr`KTbcf4aeT)1Zpo?&Hvbqofdb=X%qIp<{#JbcN4Xgd8>MZ(7elOo#iqgPaCh$oV*$-Xo++C'
    b'?Ohe6PE09ZuavzD%L=9P_o@{nq5X(1M3Vo_Frm<u4zJuSNvN%B=@>+Ocz|A3$CdOb!J~C~K<lXedi#yD3<>ru)RdJ+RdmzFakNiSxdYI}-ZDmOKE~jY-~+AE'
    b'P|rF^IUaWV=8ise0wt|SN*jVffj)Ld8RUpVtRe#S4VG@xLas2dSXfS7UQB*LJm7@_jo}%q+6v;#&V!~JYB#ZmJH{366&x@`k!!?QiE?3jSwb`+6L0*Ta|4pc'
    b'`CX=C_Ho9VJ)81f86o|=(%wC~BM}fqnWc-L;wwHq@q7eqE|a`$YZvX^cyUW!F+_i|K)Z$!$?F4PNqgpr*KCPDp!njLLA`TVw+}-)+CaFy!Oie(-44K3Xk&%#'
    b'Yf*H$P$1}&yp&$Or3bZbS9@Oh7i}H(nsh}L{YOeQtj>+HN@JEk*}GhGOnYLW;sWJ}<SrNl4$>OhVzm9LN4r0ccCdP&AyYt=A?r&Wlg}`Gsss4NO0(S@owZ>A'
    b'$e`(wC8X*LCGIf~OM)>I*k@o7le3(pj8z^3!Y2(x$l@*Q+bQu{TWTh1eSC<}dM4Knuqs13Z8sXaWVVCv5=Xjcc}LxgnMuY?_yLusd!Q1Cb=HP{9b;9htoc`y'
    b'R%6fpEE{rDXLSx|hw8v%liZ-A`_Z_Umscecc}rTuX>Vb0ur66vV8=*wQo3K&r1`QV0(>JBTe^v1_(K*AlB1_P?c7MA-PmZ%AC?}%PEF^oSk4V~)q9ZuBi$s4'
    b'K!Us?X7-{P!<7F!p;e;Iy}3`Wv0d>gd<=gQ^!!T>w?9!JiN^NrHmcDrw2X0TDL*$(0i;ZE7*v=>QAD}^epumRG&(RsdZaq+#_r2ZQs*>^{bg1OZCOv>Mb37s'
    b'_bSICS4?F_xsj4}7?KS-QCvf%3XH3YP2B#mP>9xcMNN$O`_7n_qS}`ATDK6_KHkbrirfnomJM$5gZ=!S75s%lEjxC;;jO#aB%U@6_lCl_CTHDlf`2c=cQT`3'
    b'8gx$Wy~F&+Fl98e#bmAZKQWsshq3iGM&NFhM)IG&zu~%(xoVcslwkx&seKk1!h=m%52#&PP=w7zu#DH@8LdsThs~)<zban&v|eHlIw2w`-mQWW>^ZVs%EujO'
    b'9B}I%Ks`2_wQJebk59NZ59UQo1<nPYTym#RUI~@?LZEg;ee*p3$i6SM#%l5#8@3k`OKW9j6-xJHN}#M32t8fnd30A^{ysq?zxUH^4hb^s<62DUUkZ+Dr;jd&'
    b'!^xvnW~ieY5b=$iLQ-qtbX7w}6zsmao*0xlUXZMRTlnKyLwK24!%8^h?2C|wwTVJ>8iT9Q_p2yv1zn7?H*|ca-zCJ9{Mws=bl#3XeWy(vlIAhAFPD8_DSGoU'
    b'6Qq>I{_SV@m@%HL|BN$>ArHcJ3w;(P?1@*}13cyOB_l$V!t~4^ov8#MV>Irj?^J8;(jfQxBKc3)b-E5~mqX|0!AG`h(9+;9YbGa}{&^CFblhbs`-Hrk#o$)P'
    b'y2z^t-$LWdO5zDwIJ}d}*dTn3cG}(uvcoaO43kr-WOd(@mhFI@+u1S6<xXeg7r(9iyZMvn`h3+}2Lx&TTpmzd=asMYEJQoOhd~^Rekyrxijyk+frXQc*)YrA'
    b'0?G-=4Cl3rP!%sF2c!cl{5QV2F!Hv|*e!a@U?ikRDCyU;h`=lc7x!lK=l0}%E~4>*-!`(TQEq53Wrp)M*t0hUPC2VfYsl%w=75*nI-oL|@qLy{;qHn9FpM_U'
    b'_oL|3kw7-c;5X*X#r!QZ0^Ib;({}cVP#Mgs_*W6ma_2ofzZren95;G|mJY{e6*BsVGjG?0ir2~60}JMQ29VWO=p{ktm<E6k)5=8P{No`0TZyaUlN<3HDrA5E'
    b'RehMCVI&Ag@;lw4>(#+ig*)*p6ENfu%>zpA$h*hFUqWA1$uriOG4DHuQfu=F5R<L`mujwj<q=Ze?{*uLAtjy;B%(~TuFx_hI{M7eXnmXC+r2TXiU|E8FY}ZI'
    b'B8w;1^h|!u*Vc4{D|{?Q(+^h#K(jNmzXptDk+UME>swn?_#$Yuv|P)o@B70Y3r`W!kUAJVP#tC;vdU1zcZ#v14rEwCYf->#<dkDuUu1TR=5+`(F+ulD!Wz!2'
    b'*#(wnSNH?H&#%()&4p>aj3ye&=&^BwOwwUTy7(AX8nTrh!J#A}Jxf?gd0r&0d>nTq(M+hYydkK#PV+9py+tMPH|e%rT?BwGht9{~xpA@*O!7u9G;_qn&veBQ'
    b'?*`}g%I~5?=bbh9%H=#g*SZcRTF`Q8{H9eEq*Gu*Yi01#RVz;}J3AD`CL&So&?FFx^&ewoefARoN?h~iQ;u54?2>%Y*W-@v=nRiT(c)w$cyecr@=A7JJnM$2'
    b'ZirW|9CuyG+-0F#{UGobye)+>D>t?4&qy#;e>(K^GjD10LB{))#Hb|{D!(PKFKeerhM!>#FPsr@qH#6(@p))Z8<@$yHn%q#Qq>Zqq}b=#PP5idU$~N<l{4Hm'
    b'>v_tH29G%%Nzr$lZu`X*Lq6h@3q^wzF8G%z_}1P)afNiy4`BDB5|z^i6f@uY@c@~F^wWm-nr}1v01W#^un8aev$`kM`McVf@>mLPlySh1b4Qk`lXix@t33CC'
    b'ubpq9@yKtoP$f4uqHB`NWsA3V%@bVd(boFn<5?|k^vWaqS{eZoiqb!V-*x5XF2CLNQ2QJgil9%f`LD5(r8K>^siFkDKC$CGgW;qn4yK_&>1aURznUO!FCWG0'
    b'Mba))qwys=cO9->2i!0mf^t~yJBIZ8Kg}^K*(uVIDvcIVs3~W-Qlj`jhoXPABGI)NgBby&LNG=@;GJzp(6hSf<vb?D?Uaznot-!vn9%4X?Rdtj>Hmyp^v8B$'
    b'!ggoT1^kPkdI{L*lrYI2%h`2CsK=EOSg%!U-&)7wO+iE?lS^zw+8f?e+JD{^^Xskn0VD|kr473bjBoShJSo67lr68rS<o%a8>GxEMRhP*DU~pEpLjPAr(moF'
    b'?$^&k;0J%4^oGMR^tnSqNR%}J>8XkF<?2Ax4Lcd-pUx#PBzJ(vl<=dj6fN_r2M~a153Un}MM`g}9MA^rajic}P@t`#%?I1O!)g&|q%IGnE0a^idSxZ@2D$<Y'
    b'pYIEcdew#Gyhax`5l1R{nT?qaMcb<lh08|{mLS7+6h#jW3ExW1Ut?mkw)`js8ZEL^u8yqBqn=M^_GkeErD7E#DJDGO#=adl0Cc0r?Gcn}soN1m)8z<8qZQj5'
    b'5NJu;c0Cxhv_SW=_zo804<Fy133kIoTL{zWY!V$uig-b(!$UZWH#NH&{;Amh!O($&+#o+JDgu_aucn$}mq76h(f!T%zVRd8Gfg)e58RxV&j;3qcx<*UmTT>3'
    b'3H^dk9m*6^cwVb9qR&BxF)dr(jvFi<-2c$`b5gp?5VIe8C(7o=>q>G=oLSq#jT@0!qxiZWd)QL1YZ^Wacb=L%`l_8t($V00e!4(!H$}v=3JNZqyaHM7%Ecn{'
    b'Q6Np+Wb$eNu--~;_i%1{N2>{`SnkKXyLZ|K^Fv9EIUm*qQ;~WCD#9!QKc4nFut#NU_3h6PNQyJNM#+$#@Mx6%QyKy1o9pHW;_R0M81i7<hEAox{#P$nJ##$h'
    b'!T14OXM@xRBFm88;LT;yEBZL)?UHKQ_FZ-IR1J-4s4TTilL(mP**;(KZ^~_GhbxK-5SoLor$nib*?HV4+Ds+2Uv7SncKdX|O@$#gWAs)b6$PpSu)CDxyTcnr'
    b'qq#T=p7!BuICvngy(4rE^sy=w33~qJ;=XG6nd5aqEYrk;45eMH_Gbat(oykNL?j2eX@pn`YR6Y#c1A%LP&(peb!YRf_Jrz~9#Tfa2FM4xH&-u!(pwtjV9?{-'
    b'2l9tV_c3+f3?-jl8>y=#Zi@OMcY$`uzr#k(LS1|-SbrvCw2T1amMbkrhl63RRz^ZjoL4Lth=Ra9@P<6AT|oJyflb<PJgINrw1kq*jpEOlrEYViUNg0-{$w2A'
    b'?cX)A6S1Zo;h-3FSO^Q**_k3+?spPrBDiZ25lXto0CXhvfd?y;>x<Rnc*tI)^qcfiIhfe`cR>2jlIf%-{@xYodfSW(-bW{ac5M|LifMI0*4AG&-$&x~#<(8o'
    b'sd4hl)3zG#DM+W%j23k-OX#JV9_^>P<s*XlA00!N5pZ;j(r{p8f04Jr%D7+%SD&CC)n<o!H~9Vf6(3)7paZ!R8nqJsdmR~^gZ*!X9<Aaloy5m<QI}$g21{zt'
    b'^lr8)?lk$lA*ez7TxnBePcTD=XRknXl&Cg=CjQh*b&>*J;4keJ`o8PM9Jv)bvc`eB*xo)FHPGV-AhI`KmDyGFx5quR^XeH(z4x$sX{JMr6`X@W#HxW;5Iz&;'
    b'IlTI35)*+y^$<SWh6h0RX?$cP$<+$7kg%a$1QRrquurP$Yw(4Mii=pwQ5RqwdSImR7xUaPPV(AQq|PpMPWZqNLtE^eON~<unwuXUJP^S>9dL&KyfH$os`r#K'
    b';}q}P%qaGqY)tYHHX5)taj@pC4Yr*lqkkJvfHifqc#!F<a)UoY(hyM}&D@qy1Rd-eXT@x2Wa@)hm)HtNhYXIE-+C9{qY|m}g)tXw6$(!YmK_f9ODO)8mmP-5'
    b'G+10)Mg`jf|NeG*Kv``RwA^8u-6j16XYn+atJkv^S2Cr)m+3f;j=*!|slv_~FJg!QjhwmqJk(Osnus`G4a>sa{t6{(LYuaIfqk*c6JbCDITl~qbXTVvp1FWW'
    b'47w%D50+C$*PE`$kAX!OEPDk#4(w5|N~=qQX@hLWv&!PsHdbN+w)%{y%2HkxOq9xk;#5HUn$oTccA~^3_PV<l%%HynXKDK^lOfTSQh=Ze9;yfc!O-ZqW2T^p'
    b'd>7IK2V2{(BbTyY#ger8ZIa2l*@vW$zbA-C%s2vZMcCSyGu>4Ehw$>S2jA*IZ4z1+y~2xB<7&{X>=Vbn=GEie`<k@JPEt!ffMmasTyf^4Qk_37#GQauk;LAA'
    b'x4Z2AS6*k8i<hho?A}bi(!;%y8Q?F>97eMf`W(u1j)?+h_wbTUhvbdF>>#NrWK=Xmdow_l?%B7oHRv!=uWAX0djF?rI9kWb65<^DPfhpu_>kG)ye@?2fN$wq'
    b'+$AWQSJz2zUu;Wq&IhrvCBAj5O+MO-Ih?9@(GC4y3rQ8B=7-kYXV+nnf_F6!xJe6BvN%&&+mN2O5&CHV4VjzEmF5!44;Id~+timW`ig7pWj=j?SVaeDV%@;+'
    b'HT-f3SEXu@%D~a5#no;mb={z`7Dr2l7Q02r1V+%e80|zq3!~ZFGkxILE`wzOY@jd{>aSC4LQ&Bs$tKr{xA#{knxDDYix(xMSp_7Of{z?Hl;^KK7K$o~(c7Rf'
    b'QUnoKu2K)m0maDKeuNWuLyl<iv$a_HIFOCS<G$O*>7}8vN#AKsxPRb(pPg|f@UE{nU-FRIW%i!ypa~(iPJJtHG{)(Aa<!70QPd>lN&a!PWw;HYqpgXDh(v+R'
    b'ggKmOiN=tr0WLz|d!M?IHiXDy3^NGZcLnu<bGd{8dsMi6*<S4C+Zj6NYVQ>OtNF+`ud~*(r;_^PYJf2im&=vEwgfi+JiRC$hs_qAg;o`cj566zVeu75aMq-A'
    b'b}`;1ZtO{b_QTvzVIi)z)`HrO^s^^Wwf_4I+~Kw5DqZ(?yJ_`EuDb#k)R7C)>ZuDei!J<KR(A9sjj}DC1KsRzNlFtD8T><pJppcuHYqGELcf&oVFuKt1_wH$'
    b'wKn?fYo_1kE*_%$*t^b$JluGl7x*^JmVm7pTpRAC9cZIIaUpqNO1e!5+OdQJiKHu|j@ou&q0ZG^mqt~T>e<@qzyPLQ3!*0{f11wuxs=Pluuc9KIl#-j=W<N&'
    b'ULg4>fNh!|N9iriZi7K8oB-7Hqe2;3W#%I3bC-=7a4D4yQFD@3BaiRA{1L(|L#mLCqPuJ?iuP&uT-W^pR{EV1V+>uc$b(`+q{DCVk}t2E&->Ggn;aW1NE|^8'
    b'F*p3*PER|b3UyT*z4C1nqVGx`C78LtM(|}l_MgsOCn&ZVU-v80f`A*m2g&$X9(loIWFGGLWiqbW+^)v{EUpoS5O5P9JJqK;yomdJeOu12{6w}&(L0YA@Z#V{'
    b'fRr{l*UlAOLYRK`0~#$G&uSNLo0*BC7dBM)43G}e51F&9A7*k4ovkJ|VYh#09F4t1qTVQZ@C$EEt`9|M{`xJ^ITojPTBK4TN@nxGp8Nu2Xb@V$nG3DUo8yd('
    b'MITTNjPkO>`*u3}=#8FS7-XvUZ6G;|{XOP>LQ@+e?;SSnIu(1)VQ^c|hhV=s7---T>>7XwELU>~Ha=PDuznK72As<-Ba6;YS1F;c4f`>#{M&*19ev|>d`8S6'
    b'cSB6or{%8x-kKrV(ILi%)$)P7o{FMmhs#lfK;#Rr*SmPIuV6+<^tBd7lj)j2m4_T;<~w^TBD36TA?H&HzVc>p!zyMlwq_e9w^4Vm;>3apxZtO^Upi4%5P-4X'
    b'VsP%tEcE{B88o2|di6#{ZDJZ*83kwMlFzyy#56q<G9S20da+na91VeZ$jSF0j#R8}hPW?5RnIWID3~)DgQ<EB-#ZZt#L<uV9X)|s#0v<$j|{z%CGnv{xW~SU'
    b'Gy<ZRP8UUGY7{Z`Chq90&$aNdyTE0Fy*E9Q)17KSyPIz%*gCFl_>=eaDHnQ+BGEI-?O||o`@fdYRzZtu<FyHkIvqm7MV}Ti9G~<A)xQH{Uurpa04_)G%Rl&V'
    b'ZveLhXkQHtOD{g^hDWcw#r`a)TY&-0H-K1EQ5=r<dgNBC>HW-G*Uf$xX5A%zYZfW|`$&aMJFqPw(bD%cKhe)gXKJ2$+`jU8T|BlM@q_2Kh9gY`5~L=A>+g|x'
    b'GH@?MH#qWfZsJ+7tlxaxf3RLj@DCPjFET3!*BC7brP^G>d7l+Z`oHVn(HZHjC~!89E6x;N37mFN)T8DcT$X0R1_RV3z=C;$AW1G&N~#0r3RdFQ!E!%UT|qw;'
    b'x631Q9vX>g?fcrLxmUt0Pu(eR?O2MG=^)Ea7{xKxA7=ivo0zo%t@zFbg)-ons7qyou4?vN|1%t(K*18#s-I?Fu;|7fCfoElEVtQy%L26pwJ!BW52}F4=eW0X'
    b'<4A9Wvz2NynRzp%cNg-7qFw);CE6hrT|0&$oV+vYUhm~Y->0h#b?m*EGb(V4DRhzBxnuQ=y^QvkDf-`xhpJXL_Z(U=)6MQa1(_{QcAl+;Ow%+eJF4=Hjg+?n'
    b'bRNB{<(aw%6cv-xhgn~3{d?ofgU|ae*AyoUuefQST6~`Ny-=ZD%=q9uBiTEhi72(?)VJu1iQ2SD8rIT@NsY@9Pg+d+g+iEQn+hj|`lscpM<4+=|B-2;G!<@`'
    b'^ef>j94(xQ4TJT4frWi!ZI4G*K*-7lJ{m0R1-oOA&K0(|Oi0*?%%SSv)&9~SMGr|{(>oH$^J_gy^64__MrJI2SaBpIyL^9KGaE~;Ln}Kkc~Nb+CzzKQ0DO5O'
    b';c#wgdr=vjyW?plsG{agT3f4Q47cNf33Y=g)IH+qmcfGFN`CPs79*Xh?t^WyTJa_vj7K}wz&jk{e@Bng_5gq6E40P0d7PD=<ps%#tia%Ck`cdoJC~C4D6T+J'
    b'cys@r9}YhzxPA`4<V;4`!!Bb2fngSoPzoPjSQ0+C^<id3z5`k?t41I@A#}W#waLf<cyulZMwlhwsmKZGfFW|qg5mvgsZr<hP~x3%lc=v&P~4ErJ;B?Ly0*rB'
    b'Ajp1EiC0EWENFmIG50avPmx34#=6ep9tB-{k%(_$m`vgk`Sy@P`Y49y_M6BoPPxnXs(-|M*}J9rV+gm#rYp<UN0r2dyGd1{$2qjs0|5BvwI^jP;>aJmuZ{H*'
    b'VkzNqqxCN$zL4>M+90&%K|Yy<>^&X&2$qt!`N2j~uEyn!S>>prC0k7juY4+SbjwxVn!~Molm$kQ9YOhrGmd@Qjv`{}S8A$tGN~#KJiKimj}-!6&idm85oOwV'
    b'YB!PZ?}Q<j#?iZ&8c6`RO~Nwk(Ny+t7GgNJFcnd#RStna;Il$u<RnOL0P$U<IodTJ+5FW7<0;MY!w8T;E-LaLYVGXmPm2Wuy{}8Ymo~LM2TgQp0L{(UY(I))'
    b'MZ|prFanW#gbtWpOOH-#j9dx-#Ltm~DCi71Rid4+=uBX5nnw@6C7JR$u%}7h4upMzFOWpX4GWYu?mxxx<a2BASD*%Z`9%ChYdb>&w?4fg6vYk^qzzEqL6Rq{'
    b'^r-@x$}vSolh*CIE+f`mBE*GUFyZh|@kQb<?e$JR;LuZw91R{F3N4c+tMmvLB%_Ln?p6?9o4BXWoE9C;>I-yZh_SsG_Q4*UOBGPKhMpP(oF&Nc{@)sef0KT$'
    b'z>hk!;(BzI<~QKxTC1h;FGI-|eUITDw$CB=CAJu@%Q_o*0I4I3rgBZPeA3fxUJYzQtZE%#sfxf5JG~o&UG)5tQcVEaKBoLr{!HKAjL5%Q^T~T18!NZLv{1$L'
    b'UM2PHTgl+Ffdgckq)TB%)PPOPv;_M12xck*&Ku3vAvsmf3I#gQK^u@`bCPv*;>h*1xw79kc0#YpS3b385}{mhgoHauUc~kcPA<2MOsFT7c!T@V!B$dD>}~Me'
    b'nQZD$3i*#kf!um=6&bUG4aijyt9ph`)#;nAGLV2frksv%wfak?ijZT&Q=3h~XThLvF|@WdMl@_6G@r9z{}l_^$Hd>Iv|eq3$1kZ^D5+L5sTI^2%4^k?1v(08'
    b'tCtU5(i}CjVWDU(^1U5+Ux4P$a%VY~mycwHgvQN>=opREda4LT?w_1hYvM-(XF|5du*Ca{9HR5;NEQnDi+^sjhZW-!5N^J>*(TYb%=FFvP}NXZ*1^iLjMJ~r'
    b'*rFK+TMeXNQ3qGzC6oAO^1VmCq?p`<?p28~7w>=<eG~<E9hdpc_1@hYHHO1}nB^*;=COHa+J0qj9|&3Ib`Nn^kg>0Yr&RXc_A^CGWYgBH)`J@h-1H~4Eucl<'
    b';&zU+ebF$!w(3P&!!2>zJVz;)%3|B^HYrnhF~RkzVncqfXiKy9o_yZT-so3u8*v3zAW7o+5RShh0QN9CgGDsEQT=J!(b<&v;r~(EH>vR~b$*vT^XM&rpPp6Y'
    b')$*y@=iR)DtYe?LNtr&{uglQ-dpAr?3>6Dy_Ee)k>i!ZQ*hn~On&`v$JXNi;h|`~ElJANe7741k`&W6a)jn4usT`6LpGu4xgpNY}{SLs8ij=kSK)|9U<XUTw'
    b'qX{LAB?tDHM-8;!Uxd>oJ9W}#q^Wx>Cz?8@lXs5`ys8fvk6D&41jbR1M#7#=l=sWy7=#F(PvSM=aL}Rh{Tt7n*8rPMLV8E_(1~Mm+2ZfBB=;_Y;iZO92E0(w'
    b'QkRr>H&6=-YDQr~_P+_U>`W@S=b{@v;sWrr0!fpYD`Ca|=48R&v#ZyzUX&Jm5edZ>Lj<-Qxe5JtK447}92-Gw@)C?@k`0x%{2>|~1-x5VN*H7v&nE=uk}X?H'
    b'*HqEmu`w3K2m1r#*0L<x&%~5^m(1kq@R(uj&hSvL=)Kz;qFEABby+u#Ac&Ti63Thklc0u9@N+lLQfuIWk-kN`ez#}5d@d1RDd7S&b9J7qmiVQi?&lMvHpnAK'
    b'Q`r0>@J8&n9*aI1+kJvWE=a%QBr7q(k9ks;Y8;+8(bsoX$F+HslN)51q_&7g1F*-*Asxslde!HVrFId1hI_+Q(lk1xzYydBe1~UOnHDm??fA|xzc36@9^eP1'
    b'uIfRE&{wfopH^**cM}u~M13l9@vJ5Syp_ly1iU)xkshG|(flz{$kbtYJ%4vZ>62bcLf|IYV4~1*N*k;RwECG^B7j4ePHswJ8lu4Uz(o#-awD<LYt8T+K#mcs'
    b'-(#M15TyvJz~y5X`B2;(0TUD2hove{?_0P=?O!vPt47lfJOXkgZKCpj^RJ$#IX%{X?|?lWXaR<JgsPs{jF2K&`<a7d1TU!Kjh@NOWOJ2i2?&`Q?a?#CAU8^Y'
    b'Rzv_79GK9*$z=Nea<=I$>u#SLE^#>c@(<KP$9G;tJF6B~m<$YHOnQ$uvPA4}*slDl{uFrT>b#+p2>*d`T2%B8)VS9aB;3)}mnfX5KqHed47z_<*Bcpt3+mK2'
    b'J(;k^)0k02RKv7HB;}oGRN?aSz>ot1r97*r>MnPnPT^e+aI`1$S`RBuTnp={Ad{)?3YiIRrQaE>ZR41Je0rlw=&uqs*`%cMq;*w)b9E+J``#`KX@9p*!38(b'
    b'gKxsKL1Pr@rqE(os|5PL#r^v}(w4EYvz5*qV@_5mtpU@3h^U1wP~E>?-zMDx$N3jl{`z<9>tyWN2(CQtf@?qCUJgXQ)M{$*7qp^?;4&ulR1qy`s0^oyeM>Mg'
    b'M?X?Tm?A!aJ|;he7$}3M@N9WQ@?8$$2=W>1uL^;ltmJGYon##$`TmYO-<&>uCF;T`z?PIK0AAm)w>WNcnmBA$?-ksH=~8!ES&G|a2*j)|FEsB!q}INW@D!~B'
    b'dK>}$pYS-m7R+AHWrvb7OEEc*06W&8100RGFH8twq^2aE9%3}QSpj{=V5SN1-=IHwCXMyIK$L8NtW(S<_&+LHzRga5b8`On_9wcf@F^~3=`tM_+n?0zS=kQj'
    b';i-dE%8kq7+IxQI62hEPgUXAaQ0m4E#{Ntu4LgFSCVhz&Q7}eO+S%0b1UE`=qdcJqg!mIYqUhz23p+nj-0)|t9FHSXDDM|&V11tLTqR2$lWF1Xg+oN9utPRM'
    b'hGOkbb)S(3MaW`uFOm!x>S+Y0GgJM3^Uc)@C(Md+6X2;{Uf_$7E>ppmJ(;@CqlE^u)?!^eV05i1zMjRDsO4kRwHZAy)nz0zlmwk&GaCqlI%xjL%@i8+%Mm$J'
    b'Ff=8Jo!1)U?WxV@E2HsK3GA6Frwrp_FtlobjN=|Aw`xBlw*s5o=u+tBf;tE6iESwR_g?7eSXAfL<Ru8S#{<oLfUOHazER=W?%i~&T^5W>+AAMNz98~0F-<iF'
    b'Lv?udK?#a|Sdd|c;L2_|E&vH_tzt#QsAe!?HwEJJYr~ii>qr09z-n!%@UXv5LJzzv<wKuevnwryug?h)v=UX7MGeE;%}3i$6KRY@W+x?Ra-#y-YR=$0EmfGf'
    b'hWvbxpbHOYAgGoCsYC}$TWp3R?@c>9LJEx89ua{U91|ZOGQTTha>GB*Kg8f0&HtfFc!bXNM+8J!hn!xFf$0pD3Sj9L-m`HVX^o(vn%0-(-o7j9g0u6o8B2Hk'
    b'+{FX9cD-zzn^DYoPVbZtOz#Y;;4O*48XWsn%$Qf8JyIbTTybaNA*@l$!#$&`Pvnd_hpp!BB>3R5`accy0@}P`1hM>T9K8{kpZmS!B~2GwuwJ~+2mtz^{s!6v'
    b'gY#3IX+*IS@U5E*6mHHS?3H9>&S(akB(al5ddBuI_lFdI$Av0zHg`~;8-@kJtccq`5bFw8#s6j$@|~*&;s&~CEH(phWeKX~`Yz_sj{_QsPD)y=4g)uncMq$<'
    b'JKy3Vuy)haq^r$AV4Zz#xFpNKI{aXVEUw8gCRxAEw4(FqU(GV)_FPxlZOLn8E0Ss`zk!r*SE6w7l)q(XeIGf8@oE|a(_dUO=0LJYFsSXwkA~5%tHfv6FYT3E'
    b'6*UQOd4xl?cUHvWXaO?XA?&wEIMuKSK1K+u?uD_BywQQUjoHKPrX6K;Ypp|;=a%hiiTo>%;yh!d=4vh!KgZq0jy<-@2bY_JY}r6!2z~||0!JFUz~wQ&xO=0^'
    b'96oJk?AifR)4bK>#jnt_QfgdEGweUiK~o<YUljI(kd6>Ju+rkd7k^kGSLskf!w|PZ!w1lW;zN{)qy(xEJAwNyl)p)Q!O0+_z-@C64L9?`yRzzQiua>iSvgCo'
    b'`eo{$eJZL>$Cb1ltAdp{w8Vr3Q!w`+104}-=N`NlL?7UqBknMUWm7z{%Ur+A-!`u_gacuXY}0KOqjD?aUU84PB=`7*urXY&j$<t5dM9H+0e9?7&#H(u)Fzm@'
    b'3=IA!ef73<5r50CYI9}b{hpwj{+ft$o?qom;_n~qf7F#T<WU4Alf&GPM5J*ThWJ6O2SmfFhLKLZwhDCKLkze*cSMGn$NW!;@T!WGcFKvcTGv%p_Q**u<ip$5'
    b'6!;uW$^<TYHq2BIR!x>@`(y!ThHy|!Zy$c|37gQT#@Don=`MeB<${!1$kCCM9Z^!Y$COqZH6c~yL(Oi9?J~NZOlQ$_w4)a?UWMq*^c37GdBx9sKEkGuOKYic'
    b'2X%d-gX*nNLZ!UaBQ5WgGR;)lHBguPF}GLmy!fc}1ochm(INJG6ISf2b{K5kqrs&jn5yw|%u7zf_f=P%(%k08>bxDEqc5l%wg3(Oh(!3?YtDEA*XbTu4s#0`'
    b'<$WEG8U^IK10ytQ4U&S8Ip_G&!cXg&Z``)8Y-OE%*hP`yVvk&PM1BtO5E}{bphv@jHR>xv3*TH7b1Y|~LS^o3DUE#Q3{l9Ij$5f8s?V{Yp{yhKPgQpQPOUZ5'
    b'XBs6$kgZjjGRQFifKb~Mr3C@Ex99)-Up!09CE7ROW4lIm((3Df;L5KqlUd}=y@rBp5y73=qe^{?_;C-Y)D1MS+cA<%pTGU|1=yG^Di-R81vKCllX+BDP<?zj'
    b'cJs6x(fzxoMFz*q78a#b(E#2DBIQ3$hF`J9RvVmO?6(R^oRTfOJ0h2cNT#x$+0>tM9Q<8laYGoIx$C8^1gJXybPSa<xqssglxe~;POh=YbiGPdw!G)TiN4gc'
    b'+>*6NWgsOeb;aGrrfH`ZbQKoTh6=#22Lfq|ZoSE|_=GrUjaV4ZF;WSNeUagW0I5Po4~uqpap+Trh8o$?^-jpSYGOUv_SM1wp>h5;h~-3cQUe@XBz=FYZ=8`B'
    b'nywBngN~4y_iMiI&bC^~qLM7xy<B-VO6D;+F5M~^!AeK!(npCM5~gsa_Wqjq!*(g|`mw}Xg57&9G7EP#$+s#y90l?C+61s?*`lhcwzO&Cg+7#1!iFo2L?akM'
    b'ubA^>hE(Hf8s7M-PmVRdUxc%6(aBB1V(!b2{9U6thuKirb>;8@f2!Cczcx`Pjg3yZyd(H`z!PF=rXLVs^w3p99tKM1s9;9QEf5%RbsG(2WRM}3To6I^1>l09'
    b'2|s&zyO&MW3;-{Tl43sHEaR|KUVg^DAIJt9CgH8!!3)idIg6_6T0F23`Ocr**xD@-TbHy?>l<kYvBW`-L8Du0cg8G<S6~vw^KNq<!H2X#*LU42xLCz4D=7xx'
    b'A0tSsu*lNvXN>1;LbwDAjDMnEOZc{^X7J7DJhKZzFhY1kN*A*t8Q<VQ{TWRST-M9gg}j&max7Qyfs%b*Ej<vpdZ^Y%n3EybYiZcU3k3stx1^HGo1OWG_pV&>'
    b')p`rYFVT2U*Pz-rq!53{Cx^cMKX)WsO7xxCPt^wA7r~q=_mGmENrO^lpsY?<J-WP#D22kA!StfUm6Ef)_fZh^^xfI8r$?3f@h}^6qYe<wC6`)rTFkKzun?{G'
    b'oZueF0ON4;>N!pCN}J1|$~Z$K&{3OXUPZ~p?L$u01wpZ?!j2l{I?E_wMeuVyPG^eQM-W5ZuLaInG4#(z(=%aRARACjsX_I;A*;*@P%1-xw|f2U--N?wvVb<k'
    b'qlVV6<Fpuy{18{UVLbFhGi72iorv~elBM?mNvMZJQ-y)eTQjDuKgRNH1YS_-=G4vpGkdN4&uel{!BO+D1t*q~O3GDF%>DsdTnNhnVxRYw#;0E{*tR3gWGjmE'
    b'w4oQnnd0R6P;%LCU@0GAt1>^?UDplm3C0^#E(M$cS&O56X<h=!H1Mh#fGp8)?q(;g=T?NA;!rMuT6RJEMRX|p735^hB)zj^-eFr7RtPYTevzH|A%KoKRlg_J'
    b'grh14L&hQ0)V<jXRu-1*!#e)e0u84ym)&mGl{+W}7+FQw8~Dn9t}mx?fKPS|106?BX`N;ZYaVNf%`wko%tFR4G4BC?J%}eBDxkKXJ){X<{UB?*;9{8{Il}VL'
    b'a_NCV!;I6MA7%Vk$>5TwzpkPpHeKbZX;YZ?-bsb;%Q)yC$GQ@6`4wKRFZBbIaQGA0OO^)lQIJa~T1^o%=V0(LrUpD|Hi<D)<f3Vdx(PAu9HQ{u+mL7e6bpwP'
    b'^lp+sRGGM9J1xL|T+I?Lv9a=*yP>j!!9s~b`M^Z%P@SF}#lAnp<MYLD2DhDSpvF;SFF;W=zpP*&bG~#Ect*>$gM2P`!~uj?WX|)bkcRQZ5D{;^q-}-KukWaW'
    b'YV|9K{IPfgFaU;(_Py6ePof>sCJtB+(=35@Uy8=0=&sN~C>`NLG0~3#%kPgk&6;G$ql!Lt>n<3~;<>rd#l~I>$%RNhI}?$XT^otgis-gAV$;V2Frv?88lcHr'
    b'A`|G#-XppOFYGT9!XZFtIX1}#*1s!UGkhf>Ma_lt+MIL7-=E=FcG~gRjKf>F!n`;A`CL#87C|5==|Wt}EZ55ODWH#h9SR5OsZ({_nCJ4Lmr(HAps<k=R@&r`'
    b'-U7#CrS`$r%?~|3Nv-xgk|aEy`1J17a2gr8<NbLqUeSQyI?Q5NQnj3)Crq&pmMjqg`V7j6HG>D{R7TTX=2r;yg7;le|KMQ+jsmEq2+f5K?YvxNHE;wJMt78S'
    b'MYX)kEy05&5K!M0n@)SY&#L7kd<!Af3A{KWqN2*-Y5bTd)~Xsg2S}(JuC_n{u+i+!sU06<)Hn9ST^pC(1#SXzcVeRag)nFXzHQO9L7wIVy}$C{R6-l`EqH_S'
    b'bWbLAAWvOW<@0k-!Al?t9}Ws_-pw~*;HKjR!Z3A=qNpf&jf7t1lTRWGSLtO>OgaNid9vTa+kC|6-&n)wpBX8VKq<;PnGAbieRFvYqpa5Xb@9R8+LJ)9)#PIL'
    b'XZ;v=)EHW9;_B9D8mnF=vt)})Gd5*?IBd}m_tEgmcd{plUou%*Gm6Uf8@2^y<`}g2GaZb*cF(e<EK+qeF(BzURB^#*SUDT%w@Yw=w;l7Ki^qol8z>>uD5Qp9'
    b'A6pc_MHZ2xXeL-_X=y&E-Wtqdk+ZmdG07KG(g_MTAVzTF9AbJVn52}SKdDGDSgV*hhfM9MBe>6w@Bv(wnR7W4La7pMzKU>-KVOeT?BXHiF}de1xbYfdDHKuK'
    b'o&F!y+`5aPf)@xH`$gn8ksxeEQrIF3dcJ7oIW+cf8j1b(B4>%B`I;gOKOe!J-~>Szn-g#nJ+{?4X?5xlpyIJcEg9>5y}h?-<l0tq8pS|#d{PvchpX-i3{9!p'
    b'7e?m!DE5CbB%0w0$vKs@NWlwG6Iaf9PR^G>L%)-ni@;>}%RlNF;qVJ2s<cXMy7f#~wp70RW<1>%?U|vED%#f`mAGVQ?F<o`(s0_qnjIi@>e7VwiMMKan<0l!'
    b'r%Nz&uK<*6<pBA9;RB;_aZ#L)@DC^a4E&k2o`r9dSsm&QLNrOi;1nbPTgwnsDw|XdXJz^Z2RS(zTD>Id(F|S+-v7WijoKlhb@u>M&!9M3h4kD@47RUCY7~{o'
    b'AK%+VHA_wln4Kx{3QddTT?U*wZO|D5ltui|(qjqR4j3a-kOQ!yBumKujabPBiuW={+lnO!;(zFNasVZ?&*G@XyVi|5jCzzIS!Iu$1PUmO2kOVkibsy5Q{#{('
    b'40S9_A%Be{EfKNH3GR4(dx1#3U|K>G&qwBNLC=BiY12Jd$1OMMKkGUw@xy^j;ZF(w<ZjuROhd@ms(y^-<4Ah}>37e~By!U~2xZt>d|i7zne=w%L^M&0VT;Ji'
    b'6;+G7I3v@w5CR`56MZ2+5JJzxFqf9-4_ia+D{>tb9-F8nX1S#M2<&tPk-SE>=jP<``j=xXW|rYcez(fKboWDd#|juaeTqmcqj_W?Owh@dI~RO=>aOtv1sO8~'
    b'I=26OUGdT(E?>K{gteMw)ut1ecPiB@%+qjFZM-z?U9F-j8+kiWN#P2Xjf=?6RH<eXiM@bdbSB^B3HInZrW`-4V@=LBflYc@Qt0E6SKMhCA31Q7x!&_BX~e~8'
    b'nChDzkMXQ*Q3N>q9yQCD1n`<+axTL7#{YHer?n4JnL>^~W9(k@c`^R<Le(Oq7;eM2kDZAv=@w}p+o6!n8S&R|bk7!L_L5(CGY9Oo+}exKpU|GzK!g7#*1_uR'
    b'gnCtPI(=qxN7egE!OYpG(g%aiv_LikZ|hoTZ1QWJ8b$j}VWSPLDO&-@XN9=)mYyd*92i@v&74!?2R%XW79(0yR&$$vY|YtEZW^WBC*0=9fmY>W^;y~sCcloo'
    b'A%pJd%P-KU{SrZSc@n3`s`6tH_c94GM>a@~N(OV-F@lSX$}e9^X~}A#W<Dd;@ijbFDhdJ!wpJRGFzAXYPLu-Vjc(>zJ^^*)Z*f*t0YH92H<gsh*J|WTu2Y69'
    b'EFvUB6v-nVS=Cjn?faS^w~acL%+$=IrjQWs6O$g!O;hxauvO|n`dGGKr<GaEPa+e*UqfdsH-=T&=;0WdqL`u41G+1QE9#GmW9qWX7JCOx_&eb>=<LVvZ^GH;'
    b'U$e!j+ax~u1Q2Vjev135IWbjEkRgHD*ELtU7U_;EWs<lR7G4E3tmw6Wwa)!duYIyYln!8ns|W5&sC{NhyM`787b7RDp<<B3HEQQ7T`>M$m)c7OOLz#`5U&tB'
    b'PNM~VJI#y0u=A4E_xT@9=93|?7``B~bAE62I2K@OcsF@;m)%4g&+t;%ta|wm8u8|(I^80&WaZ`o?{PhZ;1#tAL|*}=R&FD~-kM&%JVQMG7z|jE9E$;H8!$dc'
    b'YHd69{gT<I6zKSw9YV=I1%q|*x0eEQ&8w@S-{<bDu#Uvf$kohuvmeC_^=)o8Ulz33&4{4s(a~V<fG-fBRjV&ZH6pz)r<A15laaDC*K+d32AS4_>`}<25546f'
    b'#5U0VO|D%6@<38p)_637Y~@|&pmIKU1`|c<46RG7#I)N+=FA7~r|GPo({$J6$Wf=~$AV{${|?mVpKQ;1P%*$c5xV^WoD8y6&bND?6|)8S_&*x@C&s*9p>kg$'
    b'e^R3Keq@RJUd#!f8=p!{lK{O%p$jPrP;(9XsyOEHL>6KPyPFSBMK=I_vqVss6Cz5}8o99mKU-O>Uvok%k|*nhFYYANXGuwS-D+2tR+%8$e0bxP{bjW^vW9#B'
    b'=dg$pfX6A9GqbYHWV&$rpnv_vKJqw8yLGTLKaHV0V46fHoT7BhR#aV*ObCMo6ZPNIDJd+hl(mnaSban2b>OgE<!9mEhJ~<iDSgRC&@ApnZ1CQzSR<|afxNOr'
    b'GSEVu#ppTZhv2xR$#!;UuLJmu!N<8Od*)httR9(?{`;w5_H~DW)%HiZ9yIK0{pwAK*%aKqu90zHf1(*-cy~lv@Lz@1_tGRN`sb6O;BJ)+(e9wDV@^;e+u^-<'
    b'VjhGt<nsO)(r!;DhQC2KQX_A+>5{#YRJlG!leAl>zYMvchA^b61dd*oaLGpoEg|)c-*$kpWP}QlVGgByffK!~HV1h?YP%8A3pL=?7L2D0QRN@FWL+wK<FEVQ'
    b'@(Hu_QkzZWq&=wyI!e=$Hq)UmkCZvZ1L&eG!Ks65qBmSk8T|BqhX8?oOYi>xnPU5P&+67T`0&xwB#}W%#B8CZTVN|9TNN_QJ35XgEq(T;iL)^4*fzDrt)K?)'
    b'c0iSq85ISDXUWHeKi6S_!h~TIvR%0&B#VQ%RQ}v)g$BRO%EmJ)mXa0?)d-Ai;rOYo5n>e?^eiZ)YD;})s6#_AwWIQK_4+DX14FbK7BuIWEC+e!JFr=t>jN}T'
    b'4%=En6D+AWCr9Lkd~a4=y-r%Rz3~}(6r^^%;`662zw=Gl-aGI!Z?|(xl%!OGlu1-ho^aI^)20xTsH#@h^d-~&tZV;G{G=OTTx9D7a-1?@IN#~Q*Ej9kPmy~M'
    b'P$d;AKJ4OBPZ^5XC^^Q<B$(4qj1;8<P=Lnz=mIt`+=1CvzNbn%O-&8r&wneSBpvEI@~i(<=&{eI@)wF10B^Ee-l(B;rGY*=gjn#>V7^HMtpqFAT`V)l=N#fm'
    b'Eyid1-AYU{!Fd(hHfQ4=xWQr|6d{ewGS`vQROrCWME+a^^%m@b^)XZm&Ok1ys0h`FKy|OtQL<q?7|Qk91$5mN!WS5qL~?|LHk;JDVKPNf8GGBBMa|avdz`=v'
    b'P#iWTna(s!JYBr#l%1FC4rfplR54oTd%y3@p974U&Fuh*WMp><Vr<qI9}1e_M-;p-Y!vM3rI{@Zm1RXi$4V@WhSU7$Qb94yCvpmjcCPHOP@@AzIOnEFF^AXA'
    b'g&~yf)Ic(Vp2{#|d!1+^+UvHY5yP7~n#;^i+tW(~r5@S84JT5aK;Xy|>xhT~X^gT^OdYWhG%p}hbg7YULMlJtnG5?TPk82C@fim{1Iv@X(>3cNoUxs(2_2c#'
    b'9(~#e%uQzbVLl58Sg8e?)PAJ>X`J=?B1lqt@D=aN0irhP51g8L>W%O8=>a=|N9$CDymrv%m_(Me_#@X?@PPuL*dPF5gBdL=JeAK$_f=SPo^k&FNl;8YNP6KE'
    b'`kedzKejXGw@m3rFC(X^bSf)jCx@XiHCDryN$Z{1#V?$dotA!m?CyB9KB7gLAEDP>FVkTJxiftWc|3G7ekIcAttCDx0D;~iL5M0$hn4&RA-+Y6xkd-dVQmYx'
    b'ia%Xq0ox!wf~QiivJ>f?cn|n;GMQq`=u$oRzMomi`9N)#J6!tMD|ELS<oJnryGx6^De!l{AKHgs+QmG|th#Cja4~oWgl!(0Ly~wW!~uL+Zp~8=iGnbRR>T#g'
    b'W0NZWq))k`k{ny9R^~N`fe-*O3QJa{khC<DGnGv!(nQ)hN6Z)YWts}victft%GbRfM3Tca(4&11pNXcHH^O=<z%HN-is8wEMy|{}C=yO~WG3R?<j82CIkz*5'
    b'jmzBe?Gi9D%rChrl=qF#ol56&AP>H7fRyZ}Tive1j5t)aMbpk(prk>nn3j1ZPa$k;**WFcrvk|>l$A0V&-;-2?Do3N-jLdkL1eX`&+**k7(6YKiH*7v$MvM_'
    b'&J~H{1>S1RBki~g3tLW_1}-<R=m7Y3QIiL$ssGhdbuwCwg^|rXx&mYdeopnTU;wAxz2N(UH&*d|i|2R{7W{O)=x~t!-@5fM!f<mzLo{?KuYVK+_HxEJJTUWn'
    b'v*Lcs3iW^k)IOPSjzj%)lMiV08YBv+)3%&qb_mz*{qyPaVmG^*s1?n91G0SCj|Tpu1deBPanxzeEIlzYf+gQwB{p`WQUNB`(|JBoBT-Qewst*;xX)(1CF+QR'
    b'c?CHN*C$6-eTqyfUU#5=-rv>{mZB)4M{nCNhYAeHK{kH8gR~lJufXXSihuLR$+R~yifIPWBc13~po-g|O?Z<D8l26~E<G8YrV59d#dM#=cuj=46=r(R=zaLb'
    b'rYUe}8g@N7ova!EOBl4H`XK7B>AJ9|u7}8!`a8%}aE7p!DU2d8<Ju%>LP;ia5nUkIUFxkO?MWK-sO7f>KE3!-yNo4=W_s2~O{yR5k4VkkPwUxjI9+Q82h_FW'
    b'H&Z12ETlZ((dBB(o1!kkoATGl^0BFL81BvpRuk!__UyYi{5pJ|<Gkb$qhT901DhV8P|`4Mw!rjv8Q7ZtNh0-<Ul2l3U=)uP3PrViM;uPpRmv^6e9uvN8a?4L'
    b'ef!ZwjplMe|D<6tw!xafW#0D1Vc2dz2n~GlX!@SLpzDDpgysn_J=fxKqH>Gu5_(fMIf-4z_p?p+h9bTwy)PWO2A{PV|9vvZI~%_2R~;0jZCQfGrAS_R<Xr(N'
    b'mzG`>UM68Nb#qO;#nf|i0}B?$*hBa5%}n8uH*c@A;uT1}OGXWdi77G2Y_FMQm9p3+M>=NH1KzJ*kzI9|3I+$x3#ws~To?r=xXT;)G}1)v6Jp5`cIS~8r4=J{'
    b'vaKzza+GW)d1x<EkTFoewQ;YLZkLIqY9H-31Crl7f*u|pEtscC)W)J?$Q}t0bWr%<VO78p#AH{i7kC(~PXT#ItcdH=ZgMw(gVUYQhu6k){^6t;@!b@7#s6#0'
    b'W^NAieH3uhOvaU!x5^wamzj~w{yc=VA~%&9`3xU9N{seT(jBY$;&N)M9^%r8N@>ReE@yuEUrbkO7N*<4vQRf<_5*bIGXPL>0p#O8LL8Ste^8NaEiqO%?hN+U'
    b'Jl}<4OA?A}U^asD$?9IM(pM17_&B#7Q{u7-yUX#MkVVe&@9=g#`sMBGDWWWix^n#+c0_1(-qc8DrM1qHF=&_Kq+VduSg|WjBw{}7Row5xgL;wtp0JKB@>TM*'
    b'i5Hat4R*r%XwZK|LnBg16>s$7qdy+USwA>*=tArdQz(Sac_-L?vc4nF!S__K<_0Oa(b=Z&&En3autK!x0XAolTJQqBP+o?Ha{G9rq6b}Imx1eJfJv8=uij!%'
    b'=#bG7fKEBNodd4k84*i}Ri_}l%XO*C1drIpML;eHG9*M!r4)&*<QY13@!|L%577;$o0M2K(z`e4gS`i7c+ejqCq-r`)JRZ);eve>0gA+8<?eeZ=x+;9xlAwy'
    b';%g$wkg7Gi(P%9Orw(X<HBxD+=3p4pkWc+~-|=#@5K{LEx4`{3mW>-!9J_ZR54XCf*g2G16%z2lJLC5XT%?98P6kJF??{20e?a~M{0%7-j$L{Xyr2GF7h);$'
    b'WB69M=)$^luJI}|J%};!&2PdlLYSAJ_{^t*+@z2c%kRV`XH^jvII)I{;rT|(p^tl6K>#Nb1AEK?h2j^3mosc{umaTpu;%-mL-X#Oc+$p#KESd5a)UWe{*h8%'
    b'TDizX`72@;rctsj*q$h1CN5lJhTXy=jogQ&t(cf<a_ocsIuUrN=i6b^6UsNX4|)4)If=#J?8Z<;tuty64vHW{GuaC;Kx%pinbZ);q0S+K88s*t()9=;5C)8N'
    b'9hs`yS>W}iDYmd!w*BLDPVLNn6TM-#-7nrne~Uax0RAZzCMH#AF-jjgVD)M{q;{U-Dkjg}KZ)a+o6bH}y6edZ$SeQ${6f=E!z7})z3>#?zoH7x9LD-^nvDp)'
    b'?B$>u_KH)r$ds7CG$7Fs=k~DGQxxwvNT|XeMt5GR$R2{(T$rZ((|_zG->r_juRt;|3IoT<j*;K+4@C1kmi_wSb(iV(z1~p{0+4)s0gAO@NQl*_3%LxbI}8E*'
    b'hn9r{ul*-6>3*nhF{J4-2oxP%r?OTJ&NI9FGcHOZ@!B6LiUVx++Ue&~k@9(x^O0g*Q&u+}2z9784upR(6m%DFjE)cIF(7-4fS9QaT4f7DaN+<<4FkOFY6l@&'
    b'{YK3DaS9b4^ZvomA%>w+W@!wqnBAIG$j(He!=sQ;|88ODvGU%HvjM3p%5BR+;v2;?#+;<_*=X0`&^j*1+FJNPp^{h7MLDgi0OpoiXb>eGrL1mw6!50eGS{=<'
    b'5q4SVH0g!S?rR3Sivh6vKDzrEf=duaoS@ByG5vC`g+aVa|DVHf&SG|}M|nx}$<?`EDilMKsA%jXzq2O_iJjCD9`LaTk^Etq?V{UmSacLEr)8nMx&l%qW)ZGs'
    b'yKN<;RvnEkw+lAb!mZ3|WukFRAor!~{?*Ru5^|L#x|u`vDNO%8MFB;kb-IxEqQ&!qMl}?yGS2^*Om#3uc&k{I)|baJi1<g*mjZ%219x^LTL0(v5KT=8_n2gf'
    b'?^QleXr;TA&ulgXPV&mRBs%JtlnL^eStIDUUuzJn?h+yeSrE#SckQ#Nf%d=87aevoNgMWPy_RR2p;Im*@e8+o#(H+Z!?XbpjFSYKM><t-#5BfAuKoZTMQTJT'
    b'f=7*Q+BObUY~tsor5>$R4WxD9{upIEd+4GMIO|1logc)TEZBWTubc_dVV5rByUGfhzD_SCcystI?OxkTC8S^tXGWvXWk`6Ldl9;c@-aVsf%Ggcx@5pbQL!q@'
    b'7q-XbE;KbF$8toh9)Sy-&?|asEoFFVv`U-04zE^s>O2cW53+#Zz^e*c(1&%E1@FIKiKUT9I}*<NSf}l&u^yi#l)PgJb+A0MM-%!N$^#r{tdbC%<(vuuq0IO{'
    b'Z(0C#0|a>LNJC(8(Gwc2U_$ORawq`jaCKaPn?bKjChl9dT=`PVbe7xetSE$@3v#{gk7}Ll*DXa`2(rrY$r3?kD)n>4t@YLEGokins?p)j`N&!3Oy^(~&ThR2'
    b'fvF!h*RlHo09*nq(gAn7NP(o|GqMW(06#Nq$%2q#NmCo4u26y&)s&|g<7Xa0KfuIWAYJGOl|-!5q%_NpCy&^se2er!qjq7Q_WRPayVoVSE(*q1>zH&Z!O%gH'
    b'1wKM|#7JT9>CN!<s=8qd(CRf9s;TIGqmxnWasZ=gs&^a(Hmv2OFb&vbJ@F)TsW%*F5Itl(;joN{3~zfuFrU$M-@#7qOqhIALTm!<S3>#=AYwQX)?d%Xn!p3l'
    b'D|b6=HvrN0<WgvX!;H!F7-_kq<xE_>>-X^`iyhNaw({`}{N3QHLtL`;&0o3%>(tG%YI<l9N{B+5Wp5R1`*MZMLN)h1SF+^34aj%LeM^5dE$wQ~2y?ii-%ypB'
    b'U`;-(AoIR=GzLQz43DGXxq~Lw`O8q?=-ea>)3e4F1(5|iLG!620mueyiZ>@B9;mPT7;V9|SF$PCaOv>Uw<a$n*aOYhuz$Noqc}Ecs(0c27PZ=S(_XG#^Phyo'
    b'x2wb)3*jMaTuTNOj-&mDho7``n*)65Pbg1HSE@7iO{7vNjc2Xywzf_kb8(HHqTg@1$y3I-m$?*@&gCt9D2F8?GbDMiEitqvgNdz7b8qm@gY6x9Xn1_@&s{}b'
    b'<pFH105}R0SyQyrBtwNv`Ya8S{!+zcCK`E8)$hHl6~S{J3IkF}oC+lPHAd`)iDcsXf(+$4yZv!1tl4C48W1mWQ?N=wRj9e6Rkps9WzXG0X`x*X2S-E7@NOA4'
    b'CJy!aigtFouMin%`h-2INFF>}U6Ezb=<+>l<<6CfZ!p>OZBouv@E84!t_mV7GteN%VUgtSUiQV@7_n&#&?T|0FuneF9;TiEt(^sUN_NuYzq|iW#<m8#T(pS='
    b'x5at`HP7by*I3w&q%FvU$;d?b4$gc#wb(G}e3Sv*L`Oqyipg2){!EXb&o80_ev1wIADWcAjW6)oOB!uY03r(w-6{fsY;!ksrE+k0-AS|aK!j8O1)@`SaAY0;'
    b'7ILTf@F7h}`L;@*qUA|e2cq~d5}f{w-{>}+sGcnVxzGQmF-_(r0Cj~(Pe~Rvb7p82(VfjxfvH7;Bmdr=_OUv?5zpZAVBVid(*VRxGzj14&kaiJsKSjFP+J9#'
    b'!Rm#kgrfxMrPfz2P_bI+SO5E7>Ck`3#+0Dm>O==2$Mx0OhG=!pMS-jfiMBX{zQ5~x6305yPp!Q>@=>1n@S6pursf0*NDs68N?u>Jol|EhhKsf6F&2IjEa;js'
    b'pV>9@SBS>{ZP4GH_+9k0N+U1;L8{A0qU4P*d97s(>BYcyqFA6P8cdUK+L=mo?c;e<wr0V-I;vXTKyfINogKV=H`t2i&iX&VP%ft~nrD7m#^e8AM<Q>h*W|ni'
    b'yyEvr?|!*Ffw*8P9>N@mPIO||uZEEQqCpEh<gTTfFv<A~046k!2iqZwNlAcO;AFOId^@0>jS0N1>FB<Bik4begpgQffB^-0L85C5+u;eRx;uByDqwH<5sqdq'
    b'gMADPlTh;TULbi%qegNY+7<n<BsIUr)m&|>mr32n+_PIGkeQLuDb(@TFvc1pR9s-KC}JJoEsCp_wDVHU{UOphSL82@H{y|wpX%wOou`ewrIQ`)l{_v{vaQ_}'
    b'%#b`jkOR~|-r@+nyJGId@yXIxs>q#60WCFb6k;lCAVy`3E4SBTsSU?qtv?R)KHkB_^#D-MyAnv(kgeUJX@!;}l5=k0YnVH6$Eiw7Jtk<;2Es~Sf#)2+9*;~k'
    b'GjI|Cgz6Q+HS(Nj^L1|wO^#Hnxn9|}r&PNJ6*EVM#8CL2ceQyJAea8(iA~pcO}<s@&}bR7B4CxnGkl6mtHH=c(_)ep>q!^57dm=SPN4B-av*Y;amE}*m+st?'
    b'qo$CP5B*|Gs68Dj(XNin{0)d*r`}!gi}ZBiGQ%3fvD8tOBDa-|G;~)G%uL=jl3tWuwM4Q8I=)n_;;i!$bxWC6MUHdXIzhk5G>b<l89i3{_teEfo)JqZsVGj$'
    b'mshl~;qW0s#GO*X?prnv!1_|IvjRTA6Nb4Ner`5K3O!(qdG=xzY7woT%=)RbMmRl3uK-mSK`%jEW(LM$7vq<!IZ26qRYy4K1UiL%y?s(mo!~5)O}3K)%Z|P2'
    b'FD!on1>9gO^H+vWH|ToiVv&-NoE~qe7?0r$iDHs0?{oCNh*6VQHE2@6geipX)bC;+xgGqYGL?CemW&-OhXULGQCd}J6`rx|aIb0c@0GU$G>CN!(YxIexAb}!'
    b'%z5rej;b9#eg-ZV{_4u70IdM1RS3jn*-If=KSHt?;tQ}S@9-B;Q}AoPFaAE&jOJg4XBO+_rF%<79j#*&O6H9lCtmfbQtIUwnwLk{^(}4`1Gt5i$<Jl3TNdFX'
    b'G8GK(PSSVp(~<mRGI+Hdp^jcs?Q1wXni?B@2|>%I+=~iX_Df*w-D+mawH4asPxmG5U^ZnlflfJZUf{(mIL7Siq|F9m_?nIrZ&|5UihLr7#UbICKS&ggAv`i|'
    b'OdHEx@*;K9z0(mCiu~_-JhohxED+d<jG9WmH-Cv<Xm?aHbOhIRG{L&j>kp2X+#HS3<i8+qzGxT;yMx6h(T}xrIyb;0b7Om-e4PsmiqC%fXbI<|oikD1p)HG='
    b'Kah>$9_<8!i09XU7u)Q|b?0P$eSDf%j`YlKgdzd4Lh)5OZybd2%ePrj&8-y^HE2#Aj$Rv3H}|}%a~1QAkE*;52Df22^wCzNWzlkW-dIk}=)!xkuKNv(DqT~~'
    b'Rl0m}1^z>kicIx~*0GOcN-vnELR%}@9Q?t!d89xiS>y4HuRdnFepD)zh(R!2z-FOtnO!@;bIj5`KgBvAJ)puwljRJL)TacEk#R4_K)LFiSATCabs#kX7UQCU'
    b'_%#WURI%*^J`W~<Cdw}T9xf^-NyvPP*YYF>zTP5mh}c}^T+G-ue0So$@7?ALr4<Kp<epR`gnXH_ibw@p8_|CorjvnrN}seEV}RXadEv{qFRr_Y`3))xIp)ie'
    b'd<y!`kJ7P%LlyG}vxy{`SMM@dn`jo~t`uPy2x0nk3Qb&B{Jf{mv(N|W^_U06PB(>?YXE199CLB1UrgqwXstlmh~^c2T6PRs*^5U=6`8O(g*oiRQo1OV1WymN'
    b'_p?^dMPCodsussRcs*dOF1s?z!>y3IkL?*l2$l%ivW1=B$X<Mp457>2&|KezZvTQEpb(5Tl_iJO(nw}J@Mdis2pYfiAY^=nwWXmcX|*xVDU~#upH`dc)sGCR'
    b'i@%cQ_0A#h$gzY3PcPD1&`PYz+EFGiau$e0GHM=R{dN4Y@7SZK)I^rP7V0Dz-X;(M9Q&*M->Z+$P#5OXXGdlkVlk9%I&0Q|3|9mGr-q7vree%8UQBn?Tf^E>'
    b'2hZ1XU$IO-QZqprb;3(tL8#D7?l=Iz4G!_W4x*<k%0Vs{+5SJyx&gLV?Pr#wZE=-{pKH~QzzL`XW1OrYx<q;JiBgmt+ik+pHN0*mUV<@G)6`!)3j*u4z8$dV'
    b'@rB&7s-cD+l2XxenA@xp?aN6PPL_hn0Cj#h^1-o9%zVS2)%o1ao~W)6O!0M=OFbzs_V7e@>_;-~vO4w*p3T!xecPCGtXtwD%{hAIk(^H>sy;iwrancb$T#7)'
    b'yk1D!5tcNlLV54I+!&EE*Glnu*(iuC2HOA3Ld*3Niz+s~&_f70=zc@Joab!!c7K12T(<*4XJZiHmdF9iA~(2^r@D?0-dGdhoVm?g^KMUm16JAmu?;_D2d`lX'
    b'hX^d@)V*sA*GqjUO98*+JyZH|du+KU!BfwzX%ixZGOAKisr2%9#NK*I#ZSUI!_+)B)3P}67G)PEro(uoLvPNlER+ex6-l-4Yk9mP54XPb^2%*fDqSMcn&+XW'
    b'i0H4B6452eMy2u9NKP|K_~Ddlk4e&>o&+CSR>|P{IUjgZH~j^J=E(x`$YRW!06CaRv?#vNpBAH3JRd^_l)F7V?o{VlwJCCydv%`Rv}^j>^pYt$Cu%TXTlQk&'
    b'4^#OoU!KO`90&bD44tF1?g5fIQsGbH2WD$dkbfI8K9wT$4XNAI<Z(XtCMC%y<+dc<h+o0e34-Ep0e_G^%=2;wDR3bPB*QMmZgBEX$R$fMQyy0yk>(*F^1PUW'
    b'VRAr=CaTFEz7=6NM<b$<+TTLG4E$Nn*jCdih6~$E33N6SYDY37?CyHdgOm#jP=$wQf8TAHvKvjW-b<0XE`>s@g%VXQ2mbU^_pUS-IPGPk;$FM-rM@0$;RmWw'
    b'M`kKcWCZBckQklNXM}~ehvxj~;6T=!tlTZ%cN7r))G`~Bb_t9aE_hHsh{w-#`fgnyAyy~Hih4#{$mj<)Fm<OP4WPG`7qliJyzsS`4R~l3q5i#Fjs8I9q5)LO'
    b'kN3Dx8q@}!VDVRy2vOla%FF%JTw2Q%JIg;9>)6SLvgL5AAD)qfwzC-95y~M?RjjC4g)&rTx7Z_3Wk^Dt4QP1^dXB_h3~){tiDjv_sacNPsP&Wxraz0on@J2$'
    b'fqkWbP|(|<OpZlJMWOGn<xgArZ0Uyt=a&j2pZbM6xLl1Fi$D63iwzG^rx~-F$c4$w`YK1Q_p7&X;%Au%8g^iVjQ?+dz+MlGn62B-XTb;&q4Elp!a?H+q+^0l'
    b'IkfHwZ8(n6V75<Ex!A~@{8N!3KoZZx7?TziJ-Ya&NEpNHdKBhS!4=oC+KM#5sjBVzw>}h&g9saaR18;T6OHn<)TJyYm5XOGG(@FChL6u2g_z-i4j6_a^0xKx'
    b'JV^x}O)_{FrD5!6EQ>3CH}Z(&4+q)nK~O9O7ad~ZSPY~z(noIiJn@e&m|L1;Sn5&Yg0^9384k>X+up`SR!7x;z>NQ#eKWNB*t5Q4>KK|*oiYavxc9<3^e<6H'
    b'i(gE6_A~dU2%yakg+rBRB`_!lrT1RAxMe1_63bMtyqhxIFhKx~C6`awXWA1u<YQ~r?0N}V=gYY+@0+LUl{=td1WwxV4Ysc86xyg8-u)f>Yh#{=Ugtyqh)+en'
    b'gqQw|6~zMo<m$q@T8aH^^*7qYRL_Qp1Xzdut9k@i(7kRCbXw^5Y_lKNY*`-T#Qi<DGYMU&lZU6Xe(?8C$WHANqCZl4jZl{u1{+-Z$ru~!nRlVJH*lJ%a8puT'
    b'JhJqk*7Q?1Xz4UFGBbgQ%aRqPz%Z#MlW8n=n)W9r@#kYqZzD7P-|n}5^XR?1!lm!jPBbQ^RE4?O9k{`+D-<IZpCf$SdxVc0Z*PIe^o?&`Eo>izS2^#<Y)inM'
    b'Qc2}C%Xrh0#gs-CNPeL3{S`vA0XLnFnoK0tG;eF=$%IN*D{AYn7xa=UjMdr*qe}w~>}0FBX*G%_tw?Q5yGH1%x4xU9ZB8krl{ej|RZggyNXT$O>CEHzjHvRI'
    b'Pq3Ec*kHznLB4&;Wg)1?gk%cvpK{HuYE);b$zn<yTEqW|4?jN9T8e2<3IO2POj#gX*ikF-%Ru!4We^ULh81ru0Alu^Q}wR9SdQzv>}=b#^)JASuVK@3eqeQK'
    b'NGirPUFIO+mh%MMLk$CsI>;JWNBzF4@4BZBcQ&u^-w$}}C{C(wwok{|N#=VOzgJr*Bxbz(l$8QqHJ^1D3wPvnon<d4ys>NbcA*hhrRJUVx+iRQ8P`9*$Z=3A'
    b'-uHgd|9uhTo+7VWNkk1g`ta6o+IPY1cWB^(166o{eis#_+yk-cFlUQ8;KY*EX#C@g9<oqwr0yXRvO5QVrN(|>IuuK#>dV5egsA>}qCZZry^A)N=^PaU$sTU}'
    b'Qwc&o#Whl(-^S%|gf4Lh_e7;ImCz=QuK&T#y_ht&VuvzA9ECPygy)L->;LM{G2yY$B<IA`7`eykyd|SiNbALOSy|yrTy~cn`%sVrtI2-o=b@B<sMRjO3SPH('
    b'Ih0cWe6nS%(wMYW-U|$J21@I7!y<|&P0aGXe}r?@lxKl5bHBvE5ZLnvB)t*Dq156hu9LC*X1AMt=gBO8R|DDD+#Q#8pxIUP9@c9@t1C$eq`u`CZt4}&;Jx)|'
    b';KlaW?9Vw#Ud1<NvXTfs|GIOzZ|S6c^zV{brVCzU0g!f&rSBA~x(q*sBO$z4)qt^0#MGXDPvf^os+vOjbsZ}^2TvN3UR$_SlDcB*-f`)7<k>q=m*5u{j5jvT'
    b'z+V@*B*L=QdUh7aGp1}<RO=hO>_6~hmAv%KjXpEppCBQ%1$JH7ts-%W$O5RQPa&hhdu}^53soGWl?^fJ7=Cqg(op=Ca7qOxB-&|q6`mb0kA&OK{4%KFUUKfV'
    b'*6eUcG)dZ*<Wj(1!cBliY=*ueEyZFaKv_YD*ag0!Rjs9okX9_veZvPmde7Ki(ap$Sq=SHVDgE0$EfGy!dNYtGTt2@2{M<y!5EBUcSu_{=h!kDF>4tKonvw^v'
    b'2(CLzcG~eIK>qRdz}!5kgqaZNPKD@>%E3I8B$PSE_gZ3uvV@6E;SKq~`c|Q^V<7MJML<(T5LDrB=hn*E&OcYGWCu;H%I*y}h9>M|qE#X(jhioh2Up0OsN=PE'
    b'bct?-p*B^Js{-`5NbW(F?|pGmHm%?C<%hQ6^><B@6GbugJ(*jmNr3tm<jqz9qGJ@ZhRYDOSV*Z^xYrvygpbHoM+k<A@S^EF54N<|Mn}V#gNlQKar#^Cc7Ujd'
    b'_FU{-yI1RMk!dW{wBq?XH53xlAC5QYLlQrE$ty0O>Fj#4(z+fX?!o?~-u%O$6rsrh&9D6n5)J`nJlaHt4zXz`gP62VwkB*=GRS@Vy(j)8&l@x?W%@58*oRx_'
    b'hGpKtR(h{LZt=)bnh1!@jK?*7>AI|ID1BGR38voZafE_@?h}m7s8$&gjP+Hn;udxD=k%WW`mLib0bLZ<_fuCG{WARGXR!7$=i+B3V$9D>*x8h40%Pkqj<%Yn'
    b'Ub2_lNh0fAaKMmAAyYyGkU6x2ARB{#F;QNfZbv?5a|VmamJg~7aW8fzTlL#{<w7Ea-3|^AT;oSp1blMVu#U()`m>+bQBe6zkc`vF7`w-nf5}&OgdP*(3xt^l'
    b';U&K(Jryn$QBRtRB)ZZIx`{{4zAK6q{r3%c^T1|nPhf*+<IsIGKxsg3QwQbGjEvW<sdesgT)s>e$*=H_^@$ub5IVJ|;l8V=xy1q2x6wYwpsk))yi%G)%}ox|'
    b'hp`cS@;4p|PLHvI$f5$*7ag$FdZ^>xMid>fH2+c~uNQLdQ4L6A+*IkR2Ud+VC<w0UI-HUe-*b7AbX&`6jD-?w?%{zK2iXwXsdFdAvROU!SQJLE6icT90QA8{'
    b'7R_@Ud8b=eRQ(y2nMuogm!~0oj3KpLzWaE$C;2jSj{i2*l0fuMzxBL2vL1%IqRjBg$sU;Ho2UOE-l7%ctebdj^3Rg=EHG*SE%I0)#<&|}2wRoB^XA_nhoagM'
    b'fdZj!NLetr@z+M_y`=M6*~*M(XXKb}y1#<6Bm`?c<cv@AH5OaZm4xRev#WL!!bDYK+^VJM$NZ8sG7cnd%3qG`1lex2Ac__H4s;S$@TFJ}4@_U|=L2U}z+YKp'
    b'TCO$wbUa{CjWSwUX*_ax1xWb!>@~jSPrW1;KL8tv`=(FS$L>)L-us@@*}b=Ephwfbl{Xr0emu3rgY1_jqEOql8wri+k-w6$7le^Iz8ys4o$zbPW+BRCj1-R('
    b'NutdcRb9wYe{L$Ij_lAD+`IRco5&t_es1`e)nS1``JY3c#DniR)8ynQSzIVu#G1=L?U|hLDPXZ0VSX+#zmbgDqTAJ`f=2$m>W5W3Sx%6;0#+8ya(dQcaLxci'
    b'55)3#nyQDz3KX+V?GzFV#Elan;C3OwYAO}V58=MbCG3V^6s+z{IMKj)pZFm&R0~FP(ExW+&n@jH6;7Squx$rse_<00gUBGTSNIuq=S)V7B%8C~@=XmzM|eT%'
    b'4zu}d&Y^3ss0O@*17e^2lxFLZvv-Y)#86lPF%)L!A->M43Qrn<4;?mw1`wlBZEAu7?L>$dR~QHQ`lymAd62v=IH9+!Lp0MXm-8|@US*2!Lu%sqY#@ifsm(c$'
    b'p@&#EAs|>eh!I|kU}*jzCjXXhs3Y(zk=(S=gM$r-#>-JBP^XF(!@Pr`0CZq-Di`;+r{A-QhfjQLj4TRykGj!J?m(Ct6FCCDfCE}ojS9Ii3a(`+1SUA#;UC%j'
    b';rml`E<-YmL_;f+vdCi@EPEn=6=pN^$L&N()Q*enF0#sxG@^6{R?5fRP3TQ8xxxLxisAL6{n6w*oX!aaKa1|GtBxthwS}dXeH?7m##<*RoZT5}>d}7uByF^V'
    b'LXxlVSWZn@!Q5@tktZQJb@+9TMklcgTkD1sc8=dOcu7VdtDMTrSB(g{{}`l6`{Kx<xEn7GX5L@VT2Qnn%rqa$8Z&QuB!<5TU_a3fvHX$e1sELZL|30m0w75Z'
    b')zhSxe2(p#!Rd9TZc$-tZ|HRjpVJco(RZ3-29g~Vz4{Xr2Kb{MV#3#Db0zMS3~@4;upxssDPXJXsFNsEDGeGz?M`^7qn@r&d36DfHC@Yk1OjCWoKN$en0m7n'
    b'd~&T3ZUWki9j=MJ-3<}Q4r5e_fK=MEG6U1F_HgDp$B(f!fPs^_eoz&m(_?w33x^^Jm?`~i=lT%(GhT3Da`^;ShSd0b$iW<04G$U>fr+s^*cg%Y`{7KAi(7-e'
    b'NIe1?r%i=HffBJbaJ7!M0F46YW|E{rp&UgIXm<$%L<dxBX?1;@-bH3Re1z*?9dqs|iphbTrtY=x!+>MILZr!@fu>>r<P;(&6pZz0UGuSZEsfmjYnaUK{uici'
    b'hahwM$;5snK;IPtsx{=cT=7yPtXTPHq*11@Q!;J8aN7<O`gEywU5mW4gYQ&wa>3dQkF9l(h@b?#Z?I0PP6QsPt~?okzs0-2mT+{rW=kQl@+Vlg-uAS5IKnnT'
    b'U^6D5R{!XM6T@b`d22fQ%F3MRe3wU3&9MivioDOD+1!HOPT7D!qygFWust=r0;F(cy?HJ=w=$N6zNknS>D^aDU4zbrQr()=Z)?b=5y-mAkVtqm63jAx_eEGu'
    b'W;p4_Y6DTMfI?t}41lXXb!PWEHu{fO+amV*%aL8F%ER+IaCaG%DQ0(D$!CHmM=Zt;D_yo|4R0#zR?k+Fg@-eJ=k&=>qp-!+WGPupQtKnb&BvM3vXui$9l^-Q'
    b'(s<0IsQF!aOoRjU=er>`%&~+4nS23f)4o|+d-fL6CNsmzSQACM0JaYkpZLvcfKAmPsItI?brLu`@iCx)`rB?>A+YUo0Oae#5c9wnAoR0vDe6oto8p2Rlb-iL'
    b'X}6Tj0QA0HS&eU-Grj2AQPXS~4BlT+c-LGBt=8*H2znp4h?7*kB=ECftd${|zso1Q7O{C+7OU|*Zh~J#c%vooJ3|%rgjRaqmhmCz^H{2rxyegkelSQnSJglI'
    b'D8?YrN-YEO<B<lVNF0;TJ<?ek0!3h#ZEVCPZ`jU|&Lf$AV*R$fhox1)kFfJ6klEsb_H&1l9X^~P9OeY*9eEpor|aE5$s7bxmOCy&rT?twH&7oo`eT4<1LY|p'
    b'F8-M(=kx)kA&vySTwc8XckcY6LVqQ=i%HLavp;4dGhiyw&*gfCqBpG=*W!;nTF~zRYiXOh<XSeQSku;Ygf?K6z1xC0W!G|NqhNs)WWsM{nau%&oQV6X?nPe5'
    b'*dLQ!JucxD(Ws>bdIjlHHh31_y<R%zBM$e7LcN2_*s>DUf0li{N@+D^Qz*1#Gl-d`{W>g})kBc^@`5V`lj6+pP8p}CDX-mYw|~`WAH1;MYuVg{zAO(LmH8<Z'
    b'(U_C`M0g$>V#0M?ZE{K|?zZi1OKytbC?xQ)V%%?mH1Du!uTHS4@t;@BDmrco3;~0jsM!!stllm}oY0b1x_6^0fiO*>>uR2-D7{%Kv{mE9d0!=ZTA+(|0NcVQ'
    b'e*KQD-}teY2)A_nx^{Lw;HJWJgFuI{=wxk}Z*`nlqcz$0646zz3Tp0JF8Fi+)3P!P6;_d!EQ_w|$Jngp=1%2@R=*smv4^aNq&bq;b1BthB(8<kB=!Xe$L_2;'
    b'kPJHiuX|60RH^Yr$YU^4#iKQQMvEGYABq>7A@w&K<>weo*8CONVd)W9XMbAS!I)|jW?^|YXc&`uaFKz2CCfRH#^<A-Mga?Wu^Hk$inul79yW5f0RGa|;Alzc'
    b'4uIDY?ze=3lhYmBxjzJNk*AI-3T+(=#=T~fRQ8!SHsHGcRvHS}R|Vh+8VFNIfcfS2>7_iD<MEIY0xbSd7@rg7j*6F@Z1_vl_>xDeN^^qF^N`o~k2xEk2n<{;'
    b';7@DygUd4s4&ui_6sas9LVW?eQsSwY3Vl#7`K(u}iM|H%Dg^GVrJW^}Kt&D{>&p?(`5tPThdMzH2=F<8q@7>SLP^u^3sT69F}Ng}bOLV5%N1zZVpIelim+Mb'
    b'-_PwIwoD)1ifrXFs+82zjWCXo1)t{u$KvNKX8AKrMo^=2*J5;OW#cnOV~%Vv4bv#=2I^7ZN}2euyofS^3i^^{tx>g!JoIB?UU=+3eD@Yiz^;-W28%C~333!~'
    b'_0teo>goMQkn(T77RiGBp(<($%ojY26pbmd*dHjvAIIL3*4oejmr%~`W95X$ou4*!q0%S(ybc6Qc~q0|c$MP?+1|zpFb&+R6T_S6aX?|2|CHT-(?O@0FlbaL'
    b'ox>zi%G3o!2UM2r07bW(yPZRh6XOX9%U++bEz?CsSWNN?KVWw&ke^seqiXDv=}55Vylb!bXied{UC&&e3(T40J}P03n8WlL`_PN?a#TB9D*%=6){bm*=1z+5'
    b'SfEn3q_R2j3LJd41oSau9Gx@|xdqX9I%+QWPq8&qUKn7+2nb{36UOjZ3V=3(rjd?t;M?DI9;x!cM*!;ddDEZn;&A}RZixp$b=aVg)m2++#iA%@;DpG|C&k<q'
    b'kphGqD^J^%kvh-2HD87yrI*a&qpLT;bOw|TLzWKT#)K%VY>RmvEt?RHMwbpK%P_a7>%Bh~y5s`K>p6}9Wu-?wxt6v$vazaBeN>dj{V;-Axw_Q%l{~dgEpixC'
    b'lSmnX2(<YscUdpN)-y>E(#h;TsHopW#j@9?li)JiL<t8jZEfHH)^F_cw2DU-4S~_y>8MQWBxtXCN1X~qpY(VPL-b47b+7RlSx6m3v+NxT*yNC1|6$qjcqzQz'
    b'-S&m{AWcZJDk0z&k)k&Lq}`#q!XVP`7*p9$cH`-r@~91fALBN@8L#*(<q+S$-sj&Or&~@HF;(mec21hRA?PZ6`0`o3rvLAfXwH#mone0w$5Pe)WFTX5jA>}A'
    b'pdh87$9jCXo;olS-U)UE8j^o^6op9LZhwetx5xs|;W1v1%MmU|R$)xiDAy<8%hZ=-n1RP)gnsuCK6W}Mbusxl6ZFBcNu!8nGZUteg2FU6$_HOuQ19!D{e)tC'
    b'eN;aqD`3r77g<)|RAuTlAh{_uu54&BKaXQm$j(-7Wh4|>ir99Ba2FyDYnQ1GyP7#O4TN3D#(|dPL32UXfpbZ5F>Fw{R00%V{rq<a?TQ~D27qKrK!~;D`>N7l'
    b'pe;r4lD367PUNOi=0XhwCNwxN(NfSWR}E)U?&%}lx0&%DMqxB($+D)CT*Ie`OtPiY@M<rlL6q7c?0|OtqcEA9ic4&PH#05M*To*Dqfj$hm;HVct3Cqh*5!+<'
    b'g!C?iHfyo{!54U#VgpCshK5xSmqh#$klpA7C!kc6wD-p<@N(&EzsKH!>&!$ng@Au1-wghZQiePTmo12|Cn^IApQ2P=ZRadVnHqA(u0pCVcSM7IWV(^v<gs<?'
    b'cPXL6l)*7(oAg!N$PGNlL0`KO!fB0+j9^2>&vv3hKzgNDLRsE+|7=W+Pj2A&0Y?!kgbRfMh!8pChWl+AfFg-%Y{CIoN>DnQ^d5l|GYMn?u@y{0G}7a{;8Gl@'
    b'U+CI_+sW^=tf<6u1T9Nj=NB9XHYbQDgS~p%(Cyr-2bXA1fK*J@e#iU4VS0-z?Qn<T*HOfbsq0i2nve?5LUk?CrK>O9l$4-=7OT0Qjmq{)z4)wBoUWwTZ>VzJ'
    b'*qx&ez}MEB%EaUoKt8+^^zqRwyI~0LM9Yh*FG!+kM=x5}SS&94qWH~%PJ&4AwaD$5=^}B)NnJd-Rb--vKw89=tBgcqe8JI>I!9hMC9_{AcpG62k;#aGWeY0R'
    b'qH^<w#D_^E*RTzX-lBJwB~~Y_42mtnW*`uY!nG6<P((~w7><&-0qUb~hL_-_iySSr04<fYeLH_C8K<0L<OeCgnJYOTK8FHBxsh!Rz#jcXjFZ-|>P`n@K1u@S'
    b'TMzjvLyj>9?Mk)_(#8f{r?%nbs2L+=h#=;F1T%V}tgKv?^lEbkCGyjeA%VxHN@(9S-y(anTgmHR&2fyrd7f9`zHYF;s&=+u6DzBjkX#KP?a17abCxZVEzc6h'
    b'zDP}$h2e((%@=2^9tqxP)?TB=bl**)D2H|%6dWpS=)owq#t+<L>sO8(U6PQ#eJAf1bD@8dHeUIwsjL?v10KA79I<I(40?L&m&7*61t~__cvBId9c85&33hw0'
    b'6&=WIg6XSCWwOiH>Me(BJ!TmgbCGYFZ{GkIP~A8KRfjSk2K|G{Y>bWBAV_nr4iNnR)ThjXFaOhoTr-%OQ+3rWJ13ScOPx-0@WpTpXJRT}*{O_-$5H-*snU>-'
    b'7&4G1yrqJ;2%sDp_Hy+6@c$(ROZ<<uy@iK->wmx{Ip1lEes=DKLA%Dp2d#L{#ulu<4H%q^S{X+1f3o=qCMIb##hlOWfd><Z*aya86bB#YAkcW~zLm8S?xOhv'
    b'%&LKaMtUQVWEWd08vowk>R<}ljG<Jxc?o_bf@#paCx(Y!%D9+7MDtDbn+M+Btrb$#31mO8JHtWv=xuh2Yude7mj0<|Blis%GQiO0a7YzL5f%Fd{<I=1RLo=P'
    b'R)_>XH|VKCx%KIKT|xFQE8Gs&vnTPMh0KB42U6+Tlss{1A_%y|M4VJFzr`QmLhiz6g0I*wZiXfS2%BuBZZs*c+wk#_f{C`%#6yiO9t$S2fUR{$ySqtN{avf$'
    b'mL@O#JhV;BstdPW1z}l@exrP2u>f#9nixR^cx^^51CD8rMp%>z{>cL3Fu>`L7Hqi=<e9|$kL_CPtewBpm}c<>>-3w&T@%|d{sNwB?lyA};g7gZ%bIclkfC!?'
    b'Qhq#LEoKmU4q=o1`>7)>w;&pnV?7*EiOl^jDD}REO=OzT)nBuYqf|~{R63lk#{Y5J)ZwWlLo1a|KxjK<5Tjp+cMATTjFRYm2U+oNjJXYNv`Y4eh9f~b)o4Nx'
    b'R5X#HT|B|f2eP}O!`xZ490;*e(lHN{>V{JnnZRuad_ZFU*j{Fd>#}*28Vl3c_ZWzurT{jUg2p$}Zbm`OofRx13mN)=WCEbBbfxbZq>X2~%c2E4t@>l(st`2y'
    b'7;Dxwt%cNJX_e==!~{pra!?4d=mN~i11)i0FnTN5YZ(e+A`Q|L9HR(6?N(ZpI(pB2m`x;T{tAq&gp?Dmlc={LPqI?$>!I`ph0>if&vQ870S^YsEGxC?Kq>;w'
    b'D$Bf$f&l^NPJ4x}_EdE`5Is;6a%Y+Zq~xG?3F<5tEO~NKiDXtVVPdnFF+Nmy&cDpH>oL^D7f)tiHe=i(&HPr|zd%SZ#b?RupLhW*UAzxmcObfAvw%JM7R@>e'
    b'5G2N-%){HWHfGXFhO;pleI1rxPtnn*ST^`tnX(9ExuaMsYL+O=^Lb&-@OMvE5^=SIA`ro~pkqrO{OYI$X+iP7QtEa@l{M}GhA3kl^*!c7Zh6Z4h}H_KfR?cs'
    b'<+a9Jx{s)c?&n<vl)dO-|79BI>HDddYz(FL4COMccw-VHS1#Tt&yknCYGqJvpniExa@(5My@iv|+(X$pptFG*ZB%UaHvbuC7I;^G5Kq8HjG(BICXr7L$?&a;'
    b'WelJ2=+BD2yJ_2dZ_ep|TrfNeZ97>#aJR`_&-<i0(OPm$1aH%U`*HVTF!hS{*j?XR?~(b^`aUz#+kCtWD|!|jSBf{TNKM#Dd~jwtWymQusH8@yK?D<SZE@@6'
    b'FMCFB$})ok_b{*q7xZ?j(P=eW@#6g+oH9YNc2-GsfDZ4p*F|e;u=OzV&_UKCzyy|d63HYHbdtXglyc!2;4})=F|lZ<LBW7J0z6b5(GqP{dlBw0XffQggPD{H'
    b'MJ-y>I{ZvU2$88f)d5eE**(IFA9+ab(^7<#s#abu3GtxC9?>&*j~5HSb1~?bJIU)~9@(E9e1~Vd-f>h!y8VkBnRAtvbY^tuYf_^N+}74rdCy;`qDgw}4vRn?'
    b'A!p3+;JI(9DDG2UaA;I|=>*Xr{NH+zT%R!uHvF@4=fouGpvH-F-1j+Gnw+43&D@!Yr;c-$d<Tz|Ld~4sHc`d!q+_SlXK?JK2??##d4aumP5{DG!qW4QF*(h#'
    b'tuhwfcSezud@B^03Slh;Usp99vHjcKE!!)rSewpCMGPI!9DAqKjs}g@wFdOJyj+YdQt-+;=0{RFL^iU($c^-y?iNcl#oN$`3_m(phkc$|3R+@zpOC>%jPV)I'
    b'VS!|F&qPL=h#7~xKi^FZCq<b4p?!6UVDBmwLu(4bcU(S{mMEX&AY6}|1piVkomVkw6rhTlFkLct7thpMzeb|9KRsrs>|oTEtBzb(SpO0Oh9)&9FqqB5juTpq'
    b'n8xjSJ(Ivvd#%^L__$VqA%_B#>$n&yEPH3i7jB_`RMv^C8GRd>Wb15pf21~Jp?dt!*3_}FsAKnvO&9S!hcf4o(ks!!&ChcdCU~B#@0g-=M70hhT_@oLE$N6!'
    b'JPz45;LSXObXJUXzQC&F*(sIcm86ajnIMfw`TSXr{TTX=iN&_qTX7d$0gzMNUOB+|#nG!^<6)+d;S+pfrJ!4B?o+<+8L8F6rIXUV%JS~&w~=uP$r!W{*xj#*'
    b'n;<MM%46mA3o(HS0kF#26>YLGK5Z=43^^D99B9?qq~C(X(AM)S)eoq5DPe~{Qi5z~2q?exDoxcT8DK{KT4st&tvY{A{cO4~TY=YvzNFpN87bbvz5n;y^Q$ky'
    b'aSE9M7`>~Lxv@PX{?1(*#q&`c6+9w36bD@Sbh_Ljvf+W=I|kjolWf?HaprmwuCvJH2%S*h;JhZ~i^Mrb?Dh-kyA`a3MxBk@Do@RbMonT1CnQ5$4h@3PWZG)3'
    b'*~qmZj;9`JqjC+e)ow~HI=XL<ki5ltg1x}EbbG6I=P^2+JUpzIFS^yzxJ_5%HDB#bVJ6X`K5~=mIjuE4OqWtY^$G+^)2mFUQ;oFhL^tKjv_*yL+-VNr!8C{f'
    b'pAdSSz*Vfhd&V;x{x0Z>ctqaDzq*#fZMAbC$rRt}be^p}?o-m_WS+n?c^!M*Ih`2dgX=ktxr)olG1~2|I1q33AU<~fscZi+^r*W6jep1E*PXXh#FFGqI@Z)m'
    b'D%lXo8}=zWSn#m}>#&8vB>?&}OrCf6k&S<|btYl2o$?pXkG4p54V+x>_9FS*=gjyZ><a$;dI$Y4n7TN|j>vY=lK}$ji!sy2RK8pM0n@;*o|&L*)(GPJ+|8vB'
    b'{*WB??5Akd)3*Gd%o!!c8Qs<tdw1d5!`9!rx3_!l@XB4`4}i><V$g<0G}0+F<--(KUa?Jxgxi&w3u^}`+jST=_sCg+oeF09jjHSd!mSN(pgsRhOMpsm-bt~g'
    b'yv&EE9TJeGzEc#GNG}H;czhj0&kUE}he$<eA9jmgRsC`GMN~%$|5cZZ+w#MpXm;y_{kY`u$RG|z2cjC?B1*Lr1WX*j`5!&j4r)5EBw`tUSXJsJ)YHLFr-wHd'
    b'UB87^u}PzgD2?dqe<IQ}KP|Eo@RjHig_)UQcf2L3jhVSgCCQhT=j|pNiULjU?HLL!hO#&oYNx;0d+>-LvD9c|pLZmdpU#=izc1$hl_i3*OgOb0xik1ULW3?t'
    b'uSkuN+ZpFxjr_UPZXoDUX5&FvX%`LRoRZA#ER-4i0G_{POja+ll#dG&X)v3ktM?t(s*DgxDeUP>=5c?JdWdgTa?;8$czjdeaP^wxj0(@ONZu+REK9du<WVS2'
    b'X67a^V$L!dN^t+wWLzPO31oOlVp~v_gbS;N<#(oJkW>JxIx4a71s}Q;sl!tr0Vre0s#2dk&c|ZHkYRj0$NY!f-sj^Riit+RhbqW-SQ!3n=V2ohw;cEqap7Bw'
    b'bCEpS`WJvLLvSr$K}(em{W^pE#$?^>BC64$m5TucgE`s)VVkA{46v||w8X*e+chhYlB#M0mOG?jbaYu`arJzCL*I)yn5S9fF9+BNt|RC{Qu)AHDRsDF%!<@;'
    b'du{#1z-!lD6nb{j2e@8o{0=~N1%s8@Hdrj3O%@eDg#zu$>`&Mx;<1y|w02M8eMwGfKG>;_rA8zGZ5^tLpp+r)*ojfU`@8MG%26WO?X&=4HI5<?IF}6h&XIMA'
    b'CD&z9{M^Gv;mk+lWRms0^L-vDKYTDpqUVX@VDMMa7^o7>J8BC^k=08Ffr6@zKAZ0|pqrD+QGm6<?wjEPRBGB(-t3jV^T8!bokSazd6q;A`eISGSqJ}ATAw;w'
    b'=rbu!WfML$KUdk0BJ08Pf>y08Zr!L)+hV%5>lKa6+nR_7-|?Xf(2)uMkoBoB3<IO#iL`LTqRyGMRw7_q%r{2`_t|UCfme0@$nf}QeQQ=l<^<L#H;R$iXchx4'
    b'^3`A#DK04rR7-RBYyK)Pi0>LXoS`$X-Cv_7k)8xJ%uqkw+pOn%$zPn)ui<^4geKgwFVBEv>30c)yEqVP<Ayr78}XDirS4c_lDLxLiXVe?p}8GEyJrhPb5hwF'
    b'Anzwpnm7tz{5O)c1NT8?U)WkdagLSei8)8sL;7&Nt@LJpGlU8(qsstyEq}df)7x(CSzZ47NVTr8dx8!l8s^#+mKn8VM5qG&QEX>^11cm=H4*wHo7W~7-e2GK'
    b'Z)`FNgS?q?@L#W&(NcJ<<VcO3L!Q4o`GM>jz}f=DzWVWA+1&2+-Nms@G|#C@Ff>_LyUA`^1K;_knnAgy*UfetaDmL81r7^9%9kjFVoZjWy#Z>J>%d&I>zb=-'
    b'7&+@pTY!OfFCCunlQ~`sX6`zmF-z7*rz36FzpT~Il4XSf`m5}%2A7GcNcCj8OK<0mOlHsLE?sg+xS>*xiMfUFRgWZXe(%pZHh`mw?ICwe?V|2w16lVa6PmLG'
    b'8-kzrnkDs|_pB1Ljq`%aPoL2r@mPx>={zD5lDxI2ntL_DwN#g4cKP_BSYedY+|nTzcmP7{BUp;mWZj#~4#aSn8B|gVEYJv4&C|_>>(9{H7Htl+_LH`am(|%d'
    b'CqkDi8;RqeqQ9_>l?R2+v+QG2mI%q;k9LA>XGOkFN9uC5IK8*l?nUKMUa==bzj6qp0>Y@$=(pIIAzA*dF@q$GjP0SCVtqZhK`Rk#?F+*OcB*<<YPuyggRYxM'
    b'ph+>u-m3*xuWvxLM1)6eg^{Qd$8<yQ-XvyWXPzz*?=oQnj>1r#+(2<yk3j<9Qa_Q3yWXKGxHAeEG8vq3W#mQ^@hh}jm~0s6gbR}c1cPS3tb29S*U0pNR3uA_'
    b'$A3=&N@T`b-(4Ey!s4~d&`tr>BN%<N{30#K)!JIr_5$esIGBmR_RUMKT@3SvyZ|E~mWeuLf_m^+(3?x3hXsv>Jaf+&PWuYsj{LkQoDj+(!BH8w&6G|gg5`{Q'
    b'yKRO!BRA*s(Dw9n9h&<q6#UyofG{HEY`kJAIpsDGm_4;AKg@KtBnn^(QI=7QJxzc5cZ_&OdyT&m0N5P$q!4Z#BGv>(uGQy>r?U2%y@#M;lsjLeQdS1VS9w@l'
    b'C)~4##Jwdf(njwbK=5S;fbo=3EDy4s0`QO9GMUaQ8^m2QY4G-n4<49VI1YdK#g>CRE_>R%?>zqo%$#|&quGmhyV2yG8ASkQOPLLF;mmjeA+t^Mf^s~-ejEA+'
    b'hK`$s^&&e;VzNB2B@x-N@MR*1gj+(d`?9XBZs><+WjBR`k~Qn=N2t9x)tW|?9Euywx)Ow1!%G}2+s1~v=wYV&lTfzA<+s{gM3!yziVty2@sz#Hdb#F3Fy~-`'
    b'!Wfz>2Kt*B?_B(l(I#Ot5rL6B!wk@A%FKO8?^+?NN1se#*M|uBy1I^=;Nzbh%S*?*;QDz$1<$;|D5~Xg8AihVq}JF*@{IXS%j{%S3yCv#W8Qo`5c0wig*IyK'
    b'TyR_yJLsk^^~3}i19YR6^E)IirzhOz3jrx_=!dV7%=ITa#z{eeZ3z*F-Tx%CnvJeomJC0dd#qyzV=jS%+3tkh&9?yfQJpy28U}J$=mjO0{q>i^9<iFzS<MKH'
    b'*~ZLI-)j0+tgef7YPvGZ;HlIibdje&3VxGB#2m0iu5<T&l_Z-bmjK4)qx~!a2WPd-bM6;~edI79^eKhCB9#d1{)TU!u2@^=S@-}=Y*-Uy64DGgW*l`;5v!JD'
    b'`niN_>KQDmXt+@FjzwopZl*B&hGe=8)RN4VhAf%#Z9X$?Ur(%^s`bZnf{f5V%Xz@F5}LChztu?Jq$W#T4J6FPuxTP@!SBV&c9>1AXJMo66h8b(a)>|wb8-M='
    b'hjd4GO<icLd)js0K>>@GD&xsV3xofrg~9&54UdSyum)D#l{+qBsY4rJ?quvH@inyFXSatm6smZ{nmQ}thF|PdsgG}Z^fM&IOOGh_ZwmXKT#2Hfx^FX8&Y!;P'
    b'-C-E71b4ipxhTNM%YIR%4wLJ}8h1TGo_)d6&F`>tB<~3_<|%xgmNY~Ne!3stCF)6DiO1BoXU?__%1#mqe<(Egb~IeR+G9Zfr=*~Y3K+taWV!3CWFa(I{sn&W'
    b'<@4X66?e0apb7@$n=O*~@=q~-d2lWi=FrFOh_LO^a~QaRXRQI||0@FDgtU=1o{0hYI-Ll~&a~jc@d6xt-ogiN5ZC(jBaWeJr<mHj4L{dXDY{b+AlpdBkQ0o}'
    b'077If=r_H%$H5aaev&_$Y*echWd4@1UIM-^$6tE#Qz5>&e+-?7L#NF}#IATuQks?=3z9UoTo30ef$bU2lsrKE0+R#l(0ZA8Q#T>2(-c;BUF^X4JJHPIR{KG('
    b'yuQi1m>EyFhzonMv<(sJjcx4qFo^axElPVc(2F#X)l{Z6HWFb|Zl9b=9QD%(tP}Bs?s^>*{YeKtWTNj9_obWZd^X=ldpb{NNo&5k50LD?M*n1dc8r|MUn7Gp'
    b'^R0LSvmwW4-;S6lsxRR>*mb4zJY4{~@2I0$Fif+iW$aT-G;ga6#5`X4R7n*PZOioXmMi|8Byr3b*5VwnFX_<5z?VkL)I54G+gQtdh_5~kE;;~(_9Drey*^sw'
    b'<+yG|6`SU&EWP1ssmw7>T!0yFZd5^5AdE|SeKlosv=sFJV@DDrDpaO~C#HF=NH!Co{{?%|Aq069U0D!=Ud(B3P_MkK{LDU5_+5H{P_<XzSDX2r5?>6~qQGn^'
    b'?u`Sn##R201~0k|Ib_u=Uyy#7U}Z4hP@$`7;rY)Zy;ZSHA#VpUE4NO*idTE4`A<uwW)5aY>asFlk`M9O58rHyLLl4iULh=_Q!+KNPI0B(jo)>UvBOOC!uS*5'
    b'dWU-qj3zoQkfk%Cca*M&9(qptAe1gwnW(GoO9cBRM{unU)49pNpHunZCUS*_P-@F&GIuBv;Tn9bW~he2it#F7=QFncdnWhf!-VrNlOq&VJjjCZh<zr2jYIA+'
    b't|Ca$j5Jl~JJMz%uIaDjmdkhNfZKrbP6~}*aU6kv=vOZ0SA8c2Wuc_pH2^1vF_0Mf5qBAFA&G&?N$N%DDb-FVv8}AEo$_Xc%fhN1c->4&R3n&H5ylh#2wYJF'
    b'MrvyrAlF>_6HhR5iEXn`Tg)s!+?UqlB;!<U{)&JOY_hOHF{Tf=K3!rz$-O~IpFiyEs>87W5(exKT^wp?KtarD+^Vic{K+|i`;{PRXFO*re|%Eu?{ByCFGkDd'
    b'Sgo_6?2wd?mgH%#gztTMd-6=LBH<Utg;M4)_w96vola5n0b^JNEy_DJgLOjP3$PnX3$W&4jl^WW$B`P^wh49T8E>3NBK$&fI|xZhlN$=D3rLo!bFIbqg}@`*'
    b'=zelP(>B|Ga}@8r+vKh-f4eViWFw2va6JWUD#I&-{oaLNE+y`vsT8n~3;_s^aG`ZC003o(ex*Zq)@XV)R2~-LDN>V~Q=)1-ap?a)(*P(Q_hmgt_rR$ph<rb>'
    b'mfj-rNd^GpnNuqV7MczjgUu*!mVPw{7<XCKyS0WFOlr7vTwCbHN&9dnCTO=f!d50`9%93d0v9+fU(GBMARTuEl>4vNy@CZ|AzFX`hGhyh9y-t=+W#j`I;|Vj'
    b'^}qaQg>&e&@FjNC=^%;KlL#oSWB+N5tI0~W!idGAC=#7xI}b;AXXA;&luljXyP`Tgdx%s+sc{Tq>6WI%j^6#)$u+B?+0|F7w^iQX3?Q3RnS?K^HP}A`|0{!g'
    b'9!Z-ansEWKT!-i-vuh97k>BS0UB7b|M!hwoj}hfW^^wUW-i9}-xi!&_nC$E!)<*_tbD@**BnimK83WnX3wsrahIxdzzf&419XMfCI9dr)F0P&jwsF<t_^EW2'
    b'Zg!*3(T+~VkKQO1(um#7O8y=_!~)ode572wjWOz{A`V?={l#XRt0!yH;CyX)#|ob9!<PzLU=@keQelgSD#~pE;+$TiufF(hA02?Tyr+3MY8Hi{D<_xGS=Z1w'
    b'bF)tWch~ypUlJK;k}+Q`Cf_4O<W`g^g;4$--9yvK)-KLGT7Rv+U8>!iO#KJj+~=nZJQV(2!H4m?yU`ckFL?>1ef$WluRd^w-15ON-z*pkxA6C%N;O_ls+3Wg'
    b'SUUFKQio$m3O`}ST)^Uzt7?aVllDw19I{nF^(H9k_ya{E-e6iWJ}C_bg+3`!_S@J(y30Bb4=}kq5}B#O{;wThh3t!y-dSLZ!PKM{{4O*vcxA5RyH=`g3S?l@'
    b'!yLEt|C7zVgjA|*`&lv7c>4kXb+Klkz1%>R3;P;S?cR^{s+qph+R*aB5!C~iRW@L`-n?tcQG$30TkW8Yu0R6h$d^X156lfchOU_J1XF-qFfJk4rWxtO;UMJ-'
    b'$*TnofEoP0AumaHh1xSVv_$N?ajiarW>pN@EV4`%j*#|Vu3&-<^7M)&ryRs}MZayU**&H{+*ib%1s4RCx2O3$Jr9Sw5Vk?P=XBc(2GkcH`&2+osNeQOp#j3n'
    b'gr4}(Q`9Z&R6R)f`)MqHL7d>murPa|onz!5X+tew^IU2*HLd-Du1n}Yr0FX)$o<?@+PQul%V^QAXmpC&esA;YPL`rJO|$f#AmhvPRW-IjtFZ~4j;MMgu{k5q'
    b'VGI`K4jt`s*En$~zx5R#=4m7P8v|9h6Ic%VVZY1YL=+`;%r!^BPzlx37%t9bHwco}CA`G`>8|IlC8C?|YyhzM%ETzHINR4Zy6IBleuN}Ror-pB&3S|OM<+av'
    b'mr#11HsT*cHwOpqAAARr5g{q8=7p;pCgbgFVTr~6*_joQ`jqf+GrM@OF-KGDPd7zruY2K=siLIXosf`KE7zk@>_+NtHB9Zs1-MCdw}!aZ^5uL(*K|#5`KB>K'
    b')?*T`=wV2ea`+5<0PkhCQ>+g-idC<YVcYr*T{oURTQcK9ef7^+5VGn{`d`PFFd)x}A$l08{$s;HDN#`raw&RV0QfDa_fQe`vA^kce0qy3d*@py46b$`-RQ<;'
    b'i`c8$Gz!TBr<j{0#Qn7ubclBv(cao9eK(Aqr2m|IrkXqhrW3^k36O-|%YY3h7Xe#aL@#bbN#+ib9w~!!gh#2`uOyTjsB*!ktB7P_Qi=KaQP?e_LvPD2dA!3!'
    b'P4iMz>rvuyzxX3{rMUZSVpMFwPu(FzA}D)=!e{m_u%={<m=;#q5PcU3v&s_)!jo=&ot%udKj#luVbg5!FD{91*}HJ&@{aoJygxY9*zcjzV<^BlQg?;V@mRAV'
    b'0w6Vlo+XR%xW4z0r=fD|e0Hpa!5uS%!BXppvw?bIxv+Gm=!2E3%@=HpX$@IM08Vt_ci5*QI&s5+B7qk82LyjcZY2yLR$?wvo7YKMX#gK;A!DrvF$qFT{gl!v'
    b'tm`bZ%_;2)i(%pOtodS*tuer5OJ|Sd`nb8k4xVAJJ;`{mC-063W<WI%&`Kms@mHwfy8+4}$5xcUC<L^oH3|zSo8FzGd}s4}ilsZl>MsFuO{Cg_@c#rXb?V+*'
    b'zgEpy;jBI|4@$dFnlG>sm8QzXPf6j@Ay#6_LkGdrNz!mgjIIrCp*^A`;UvLn%fxxtL&8uZ#Oj}v)m9{*21KfTX$yn(3y1?9X1hi=rNBf4i}A3-44__Ru0hx6'
    b'ltLZVpZPPBdSZ&5@Ym5@6fC!U#mIl1TBT{M+s9u!syKL$#Tlx{xnKTcj$3m76df!K1?BPvY_Iwb8SUw}wa!2{hU@>2j5M*N%p(uY#dWAPLQKhyc77T4(3N$>'
    b'+6!W}3TXf*Z2_J?UF|u&oJ?A_WS8(um{NPI%@+3$fT{Wj<$H4LV-(a5>UDxqmgg{L>0JN&x*YKJb<{7+ME+pYa{HL~5ij&*Xkdm=7*ehcyo1QVtq5nH4*N(%'
    b'BfK0`{&Fa4JYt{?N?@v*9vP;<-v>tsgeml1@K^@I;wsvZ=38T_&A{ekKS!}cxyr>Get_|HPNal|Co^ZGFoP0JW%M|=-B~kd+l7W9dqR;?m}5=hg(m#4W*_NO'
    b'#bMo{vOJcDhA_N>D#{pRBYCeVFP^7QAY|1HwKg39x=rVX2i%Qc+DfUNyAgIzv@S&P(ox|=`Y_N9)UO+-#}f?h>0Lt~V8Kc*kS{)jRT_1sg;PsrwJr*?qC)UD'
    b'ud^AM%q*GKOe&v!cQ$9R6~VJrcSAYFAx=%ZK7fjjm9TuE&%{kRPN3K8GzTyrXWQB5UT#Dg&bMdKcmKmTwgM1(Z`+J9_tzQk=YnO^pSb@(e^k@7=p`hwb$zY;'
    b'-}e1nemK}kgT47d5^)%}4Co7#qj42s=s9S~_@VRsW8k10f;8|}`m=SKNt9*iMj|2K(Y=!$Fv}<P>Oql-&x+F{#X7;$u8)#Hyt3dV7)Mri<&P!9bW~d7gEtEQ'
    b'@Ke;SBK#VR7eS~A@+#O@nn+%8Dm^P%L@3zBI&=dI#-t*+)_fW$<55i^8!~dMPrJ)y!QV5m(~PDQ>F**7B!K_B*k1c&@qOC)C)08p*^Vwg!In*UQSMB;2x0nF'
    b'UsY*33MyQ5G+r>$$f=Of6P;NguBezTlttXcR6>!NdV}L3*1oD7+f0GV{ie6sVn6K{94YF)ZGC6WZGu)s9FM6sVShrx=&6Uss~PwFsJsqv8@?<N_9x}gEZh2w'
    b'7<_XHv0B^R1waGst4U!`r`;9JkL)&BhF$x6-1`l*%`L7~sWQKz5cL)Vikc&Nl+9mXwj)+ygPc1bihrbVgaBy_>1A9PH@%&=QgK0>oWTjDr`a2EJO{0irKpsA'
    b'ONq`YMODbt+X+W+hgX)}+5GM#q&}<2^KtB=^9+<w$!DsAD2B^(Y<n$lEKyrf6rSSd-Jt?r5csYmb;(6to6MEfj)k$5lN)&)Y?B1o`lW;BPfeG~mgt3IFpux3'
    b'xQF9YlULywcxRkQi0JCEe`7=_2xYR1VDjKl2o=8lxRkoFNlIRzjHvu)uhWs&TEk8zj;pZk&8OR#>jqj?^VneYHaWxLR}A>SY_x#+Wfgo^;=fx@WTbrsvc{Mb'
    b'z9f*6Z-iDUw^sXO-aLmJ8koEhf{G=P4E`tW_Lhkz>2=^Fb1d@iWDH2WbdMWC-$yaI9T3q|LJZ^_c$<7}Z3B5npu!l5%1p)s2{tbSF0afpS_~!N)ifW?->jB<'
    b'd9(-j!v}<HScUXv=Zkq8<Cqp*i^wGe4e)g84aH@+(lUp1yaXS!SF_u<JNR-W%w6^sH#ZGXz_O5rjliuPvZCTu#rbVRdE)n@@EAF2=gw*upUCMLokrmymlLox'
    b'#KR!~^HjyN6rQOWJDDkxjsOSaw2l@0#Ty#0Mn%-1ndLw&k*0mN;cb@{WbS|8HgFVvyNn}fw#i;3tLrJ$T=kq)NOw*na@Wd=D;k0TP|91ML>TA?e3O>gRG;F9'
    b'=6u*KqS#;NGAGhU9Xm}ghm#UNIPVzh<rd{xXSOOXm*XI;+PUmAq7@R@W&)5+e|ubkxRt^gN6AB`snV|ug41<d;_IWYQ+simTM;FzHiS&w^Fr|LUGh9cKA8cb'
    b'vz#I6%nhzIaVM33)_C&7S%p6?F_%|%tje@dP|!mOp))A6R2knmcVq9@w{l_h8B>jwLXNw&eqwRFuS}Da#=q#;*2yp_94r2`9uG_I3g1TF1V)X2V#E54$()68'
    b'@5eB{i#T^Q{riz7j+R~TxxquDX${c?CvYAQt2XW@v*z65n!z223NGjA)xnqmiT8$eBfgc@7(wOV(NR{TDl9y^nW)uR;FqF+6CB2Yjp*OjUmif5(?*ijWnm03'
    b'jUMQ=?LdX!WQN_QYD<q63a`R`<-@H5M2BVLU(uG+*bgYPwt=jq;Cj)!H$lg3YDA_3+9v{zdIHOe)JN)*YIpkI%bzbDmkZT~^tH(kxyzB;%o!*ZZB^AwHmhnB'
    b'Oz|f!<eNXZBnOGEOweQ^5USFW(-I5AX38(38SiLdiQ^In_6|+ajBi|nRpdqp$0chtKf8B{`k-#j#6`rNR-2T^Mh5<QF4ovJ9hDy)0oRYN?g5N|iajaSZwc~W'
    b'D2QzOVXnop)LuK%a@h6Ogr@>&2MfoQvcIa{1@v}C%c~od^g_O_K>*HRzUvkBd9s;kC`N^us*&dyVJ>!r$^b)vbkgHei(m@2yBcrzE8x%48{__o)^RT*0yp<+'
    b'yeK)^wQ>jE%;P~JZAzeCm#ZqYSg&Wczr3Ef(P3kRC?;#e)h_wWMmPBAkxagUw@A?6Y^EoLvmYb-ELqwAPUpQGA$KU?Dd2QAQOD<%BL|DLKi2kL|G8L*2jl@C'
    b'i6h8}(&!Q2??|HiEhY$pK!k1y9`hR6s$vs1Y6eA}Jh~(&;R~cTvdbU9(t532O2pvsNArN9a&IKLN@-sAeMhIn|EEZRfKZGEwz}pM1&P4QDlWwH!<v=#27d7`'
    b'q(B-QfRzL@L#d~93A8|l7=i_3?_Gna3lH>?5ZWm+QcMk?BQy_Dfh?Dq%P0Spf3!~LV<9h>N(`zFi9wVY%~Gu8x7JT%>*|?G-)|`xDb71ez}<k}NP<8bEy0RI'
    b'wGe3f$N?I!D90p!X$SFp(BV%ZLNVqYT|j$BJxZtd;YAt6ycPcl4%o1tF-TvC-bin^F8*JuUGAFT(W?ZaWK2ac_KQ?UQz-#(?%;3If1~91R9$Ggxo5(U^)ho~'
    b'w=+-Z)dt#|q`oP*r>(lkQR}HqN<(vN50m|zT(924DFxV>GHy&gp{B#$v`<MXr0@iBJ3Ho9U^AAwh7rvJg>&elW%bz1%O3AT#s*QTksz2}5$wpm_yWRH?jID<'
    b'x+^9I9Kx}qv8jegs$jJ{|0(;l_PK;pz#D0+MmQhpd^N<%QHey8Y0eZ;pgKOQ;*i6isW1{>X?6`apjx#6cGbQLTsJ9RI-%ug@kiKRp2oz!^8i;FFtdWOaedxG'
    b'J%BbI`*TOuPQ$?H>Yye<3`DLYag~x`whh*3#YqBl<)dC)A&gl?Ohk5J{{y?8pQ#s&Qs+yfNGwx=7#-hC4=d=PI)4s*9o>~?PXD<ui_7plR~iS&8vG1tC_fJ-'
    b'd#ac^gxqg00WqWj=}d`57YfZ(PAJGs1r-GN4g56Ys&Hf(cAD12h4(T&=q)#6q<rr`4lxyY9~CyUB<g=#u%T0Y=*-w=jNzDd=}q@Mb`Zhea>O!00&SsWq=1{='
    b'&6FM=grT-gYRDjYfd_WV7<)xmRL7B!DmD^ypY9Z(4th2np~AZb<-gAc55Gnsmy*ig>3~J!A?GHkiVlMJ^h<Bi*SL$&TlizyQO+8mQEgXy*OH}4pj(;y1-!z}'
    b'EQ*tbmsJA%oC#dr^kB32Rn=D{qQ1FNzIq6?{MwyZ{MQDo-g*;<1ZxLU7r;EyRre#eWejoOUfhmrlfvl5$+!>I)GdNF7~9;m`yxVxMno*sT2MOmgb?Y=xEL1%'
    b'kpTxgS6xpNp+j7j$ixHK@bfOn01niITr4~L3hUoR=C3+j!fFKWKzJ$W9}9d@Sa<(&Cwtv46(9aQNThVqa3s90L(9wB1g_7_h4P)BbDG|%c8@#q33teJquBJw'
    b'm)LSL&T=bwa_hKX^P=xCohvwgKTxobbW~7K2LmJBRBO2sknAf#vb2voE*@|ZbiJu80PA4+mHxLO)oO2BbBh4tMm=Z~q>%T}O>?b=4mhYZW2lg&leh~L?95ln'
    b'`wBZnH1}%JIT8Z^cbnVY0Q&`Dv|j&~^ZeDUMp+vY!v1eGDXNBp32hWUz(&1~NwpV^?!V*90Te_5v*-u9%+@>;644-al{OYFtWEhbwby+>)z2!zw0(lch7T}4'
    b'kQXa{6f{bbGhV=lnE06?%hcS1s{cHdJfV=PTC;eDVO%K|Ru~5F^A}g3M5xayFmp*fwNx#XH%8Ve5vqW$fMGaswAEfiFB5DPF`0s<X@~;j#XjXshPfwC7V^b^'
    b'*q7V9tEo<Wm?mmPj+L~fv*Ryu5!~)hB9nc#FsE?uIduHaJd|2|3ox0`o@9?fmDW^i;-z(ISdC;Y)@xl8l~J5_1lXE1T?Ud7{Hq+c`KK;E+gOn`)TX8Bg6$F-'
    b'U!yu%iVe)OCRY=~)U|2in68W{Giq}tT@D!iIIL}|+T#{)z=CnjT>vE#%y3KNPKKF03ynC%CwsPTSLWq@V@bqR$$hdL7rLbwHc6@v+KXMU%F}Y8G9RIPK70`n'
    b'=hn@L@cA_UWdFo)V9|?-T&N%-Os9_W4e^9npCE5*sW3|xSYCwmH|fE@UGE05!4%D-A1c>Z#Yek6ZqDmj0AI*iP2@~X0wv@nvy6&We~Jo1fX)S+249#_CCScZ'
    b'inbPQA*_j=O0f!g0}f0Ou)Yc=K3^T<DbZ_v*>NQhd4FJZQq1sy5Hd}Pkn*1QwqdveX%wd#Ag(68<*?OFnug(uKlW3B73l475`Xy0ZKCls$9Q$Jtca3YI|9Cf'
    b'Z@7b5=}iTRj=)13w)*Q(6p9RuzIKlwdG@}x!Gl<LYd(KV@uUF6AB(S+l7(jM#+b-s*MX$ntsw{#U?LAyud!BdYRlYyh{0-qNLN|TeFg7LnZW@rqS1oa3j<Dh'
    b'VK@c&Eddgqn>X-iL595>B~87o|HNj$*mehW$0->dwmX1G*t(=3KlpW4II^WTht;Xa;;MWaRN^}T=&PgFIW5+mmwt!!;m~ShTmhZ$_RN)gFyn=P#7N7D3c&-J'
    b'A4kO&g~FmKs+T9I$BF@xB6$?+?JpJQJ17edR#c-%uh72_$wuDy=B58<vLKW54`u#MfVlo}8I=HwZwU7~Um_b_fySWG@alVG5+o~}SeWJQ-RC9G5CGIbA4ojA'
    b'u_Tsw{W@!Y%l*tfTl~%@#sg3EuGm~!hK3g*5PYx;Glvk<NePu9qcKW@A4rZ*goZd4u06?SGqI+Je%G|22y&gPr$$<|4oV{r$E3!BvU|LC6uY#lc3=mneI$)m'
    b'8{66W$2x1M$XNU{7-cZ3(Vp}15_2si2Qt$SpaO2Gb`_7%Nn9c;03%pW@rg8D#;}6Eqy;cn$`j(urqALv8lSdIzZxy7O9k;<-;wLPs!}#ee*xMSac5Wt&`ukN'
    b'gM4tV?%3Ws9EFN#4VT=nTZN<p@P4wG?J^tUxH7mem!vmSATAY(TGXRhjy$@_WfYkz7q@-u;<?+l`WfTz5>>an(yF(1Z-mjXTG#EZAJ8+Hckoa2ioI9)``qVJ'
    b'Im0Ens0!SaZ#jC{&wyMg>4Ab1Gdj(_C@711Q^j>YR-7-j7cEB);vE^0ibuFciYBGZDS1B$Aaml!C~U`);)oNUSKuc>eA)#S6`A)~=m_XRWf@%S=zTeZKs@X)'
    b'$ts2jIc$3`W}^ZqtJKNT_IQNishAM)G|Z;;QT*Nn6S05>6*V=!+#9>~r(CdO6oV<$)H;1zqRbd(vLGzR3ghVP&diZRRH17mg}@n&v9jGo$wD3cn*?)YQ-_&5'
    b'G2})r<Q~NBpcL`4j=w3hOc%!&D6g7}`dq8}uv*J#TeiEIg}6%ZeX9y2dt;unA0Uc3W3B&#H~Bo6n{y32j+9ZH>0Emi?!%Pm7P!_b;7-4?hd;B3v_m7Je6!|M'
    b'Yba3>mg|?z+YGzPn$c&H75p2tNv6jxzvtXSwj>h69bK~!{#g?su$&+8rX{*JVI9~b`983&OQ85~Ylai*&T-nj!Lt&oxz1!Ws&iiZU=)GIH;XO*-*4%eb?o$|'
    b'Jj_c0&!9D^YxZ!#3pBArIy<^i+oC@H#JsbU-!<y~Sf;ofCBEt`SXbG;2w13<N~y{1f@y%5$bgad+D5iXCGe@GRo86yAo|~)Ng`RrDy4VufTjXg7OrNsDfVSg'
    b'm&jzbVx~a}5YLU!GQqCC3#arbigTs>4XFZIZKYU1tb#&)UL`-_Ia;$d$lN)6bN&0Yht6zGg~y%)7E92fEtgh1e870tiC_w~R(scCChOfgcC#9d|1XR3@-0(+'
    b'RhJ{4)ikZYc`Po0_9tK1JF6H=tw)X$NP!WcN{KG;*f++(llU<iCHc_Wl{n@opWA^Ou?JXZs0ViUCCaqyKH6Fi{pJp=nT;6$2Xv->m<q-VC+?}Ue}^ekl{fJz'
    b'_p<JGVOz41X+a<t0;WR-YrP@w_SyD#Sqrk8&>}A#p$ejeWM|R89)G0P!j0t4kNi(0Yf4$ofI*@dvVaBytNu;hy^KiSgUL&+3;4?K20vs@yz9Eynxl`P!NoCU'
    b'ln`KR9zatl_{iBBY38Dk7{frLTJZJCw(?Biak9Bo`h$)RPy-08<~#;RtQ}qS$6LCWkb54kWsI=hReiG6vG)zl8gnO0E4K$?a9UzOa8ZM4ISr^>iYf_J%z&|{'
    b'N(DF1G;wk)Pwl|p)pI&Sod{r<7kL~8j#m~noRky(foWZ~rNcfk#SM=};`~NhP`<LXA^sp6G4IS!%0#d1ht*S70cP^C9k9E_!eqIqlEc{yDIG{toiamPA_?8G'
    b')Mx5y_rH%;O3I`0In+{Cad<fO>ljl|5U=<K-3FTznp`H&$ZkuQKvVZ;xV>~Uw9uijis{{e0D%jV&C{i(mNFCXyI1^{hg60}lflSEyF4$f1J^Btl(Te;$&p+P'
    b'EB!BLL^k6zN=`2o)w9C<DKabBb?;H^{>1G9lLVQWUzsm!rwko*!!ywh_N5w7ladPY<Yq43G5VZOSN|>7y{hRJt8sB}wh8!5pvxy8cv$3qgt;exM*0FBpXdcM'
    b'MUd)3I$5+Xx9R?E`Oc)g9tB8R34xZuj~(NDc{-9glU<(!SnpX0|K+_j>X1r@^J@0kz6m-=T&Zez-4>DCRIpt=WAyR(!q@|exwaxBvL|I=kg5cjPsPs1)lWm)'
    b'*((sw5bY^lenckPkw$Nn{0m%&ddh&63Ox8^Uw|=^qJlCHj)e=MD2DHM^5Zyq0Wm~S*DN7;DXyzDI1B@6wlaLD(I*X%+h#?ow_skJcI_!y7GTRsaeh3A&9t=R'
    b'OKdu*^?A}1FbQZjnxo43leZ1)?gL{v>%S|;LX_3gnB}*q%7)kraPDoKzURqv&344zAw0T?!z?tVjBxplu=Rf6JZs#N8njJA2cSwXuwYAjH6ke=#~bVLz&`M0'
    b'Y~<OZpkAvt0h*RQdNHSNA^yoHGV6**Q068ecgRq9M~fs;?;PnZE}GiSfT`S>75{b-+YGk2$M}BjwdOfRO%Zm)Z8MJ&WROwS|4Au8)TgC@5aJ0jY>@&KU?c01'
    b'BJQ&ftG2Yu3mH&Qf|!vU3rN^}xvpv6?+;ya)4$zMrPzwJ4rbRg$u17PrEwZKC1;YKCX9YzxHzU~L7<jaOR-eGB2Xq04>;G58dGGj!}8np^E%Z?5of0Ee+ic1'
    b'!i6P52w0V%6^#Iy<ljoLtNm=o4IHIjo9gQSlH1b0SZxJ?>2XYyj;B=W7}JkBo_Y(?stl$qT9B}?KO2@FpJ;RX#pl2P>H*P)JItrvmrxG4%g};B4P3l#U_dUI'
    b'ZmYXW^~@KwF+=Lh)T&-wKW6O4x!$Sjs5C?KF+0+Gv2%WGfaRMp5JtOkH3d6Up~mA4Cy}QNH@j~ej#kLehoduPW2IMHYHXkA7C^1RVQ;eASRC>FHq5AsI!Xom'
    b'8TyLY&aLF&j7MEaq*gSdor$G$<k8ZEwU!A({86jl?p1Mjtf|H`TDj8>de^T`+H=GBjl6}dEw<@Sm-UuH)-u9hd87bDXl^aF8u;%C<H~iuLdCU`*>DThH0$Nc'
    b'e@|ZGP5h`)$`CEe!$IyCdqK8U4?*xlse8NDsxilkUmu4!L2$qozq4#b-h)GJUx?zH1_!3qC^bZK>d#bDCVim24Vmfj{>4j;gxuNqKp|{hoGdjAQprpfrY>KO'
    b'jAN=CAO-F42ViDmDHo_r5r*?P7}2vLfJ#;SYDJHd0$<0q0S_2Gqy6&Ac*U*^k!Y>p!2*A4r1lXJ<?kD$Poc$Uy9i>PV{B@9!m9v4s&TmXB@cY2yxp1e6l>EE'
    b'o$zU7!j~eV=FcwZ_5X@DN^KNEk5KoO_(d_{nL-Mn4RWCMRUM;LZEs06C?^BfI9k%Y=}@5GfK7}$f`%Oc&@k!d4<);U<bVb+vP8Yg{&z0NI*X+$F|nsvW%N6}'
    b';K)UWZ*cfy*u_ehI;JuwMz0!Od?~7mlAh?m3*OEX(xZ5JY2E-EU&60~fVk&lr#h}F4NE%!NS-xny*{`8mx*@!dp!-x{_yHl()n82cMx2*2)@v&)~M2YMY3vS'
    b'zvGeWo6{3^Nq2Iwd)BtPvbB1<^5<VgGq#HepA9TUAOa>mMf*5l@nr^$A-fpCpDVC@;-DmQB|406RJr$7V&m-PbN+(jC^C%7_a4gVzrHY8^G~O<;wfjG1(!s2'
    b'vb8@rtsM5;TvkJb`Bbha)_AqtcVja4+!y(v16@WMC>K`0^V%MC(fr&FD*k|O_PiNXr8KpzK!H1GavwlW(<S<fHl5VFK|_j|pJEW*fgK>0L=7X;nj>edEClBW'
    b'n;g${o-9|(7Z_)=wLNF@eYZ{I6%~%O45*Z^WO`on;=8sQ`L!Nj?jUaR;*WG}+r};uj3WY=B3j^olpb;W0aF*D#u9KSj&vtu$;69sb$0@IiNeROvKH%rs93ha'
    b'AE^jzmnB7#4@sE@M>J%~t9Miiq~l&t?4S`V<T5{nMh5xUC5-a*upL0G454T}^IZB$ihhnqv8U`5R3OXuE!3+bW`a;It4Pv)Z~~jgzzLaa^!Vh!#;exbxeaI!'
    b')mDQIG+NsOizu5Y6SGw*3W;WEtf9ML5-AF;3;_zSVT~tGmBO`*x5F1DOgfg!1pe<~=c)AEl$25N*IjWymXkGfifw0Z!XL>+x~0qM;x6h9{rQ0y92Jx8_Tmd^'
    b'Q*FtGDkJQ;eo1lZl9E%J3T@jS&Ze2>2QjpNq?PM_rN4DZIUY3|#8Yxr!Sgd>5p(tY5)Jp6SC(`T+=x_B5n?<A0bb=aoc%CxSvR98E3PV1)yO|xfUV0ZVcgmr'
    b'zeePE#t{Rx=GiHM12LN_#~HjC_v(x{|DYoUC=f32n{&^BUiaOrY}9x*E{lAskuZ4bmax=p?|OF~70|>c^sm+UuKxviNOaUVqw?Wy<Ob4TXoiCs|H70q+aep9'
    b'md8Mn<XubTOpQ006=`C8HF?U-^64F7wjuY&vtT!sWe#pJ^;NayN-N&T7)9btm|!{JbQC79A<(Kvo8^dSUxLc;Z#)8fEtptBMg=i^a{%<rnS17w`+BhEmu_f5'
    b'O?5$p9-_CPy!o0}?71!z8wm2@9vA#B9)h|ZmJ2eQlYa)8`(9h(6fq!1^ab};N2=16AgW8()vFIE?IP9*K9i6(XgR_K9ijqdI>@-wg)9&zzT{(vxlb%IZg?O1'
    b'R3bb>kol*q%|?Zls8{vqOG?rAV4s8@$0OIq&wwHoKVhHNM6PbpbKs)B-of9h^Xd-_@^)#GKj2ciNaa3Bq@Wc2^@ypCk)9e4QBRhvC~q@U>4}%a3A6h=72Q*!'
    b'wjnY{>&W<U9y9fE5sdumD=utfxOT#+V*8IfA!aZ9HYt4x)DIZ9j7%Y8Er4T3q^t2y4|JOEu<p<WcJA1<P##W6HhS~)MaF|6lT3>pKf=}K+kDP3sC84NWhcJt'
    b'!IM%zLBMSOjQq_jQnSUE(V8c);fsN<g#;1u9k%uwyH~bXyfP}BR$Y>j*O{$Uu+$m~Vz)8x3{8E@Zpggi!}7q420}arB;K{O6K&CdlMrb&oL|a%m+K82-NJ}A'
    b'<I4`~SD#5PK86TIa@DI|tYS9`0X~n|oroGRf@<%X`2A?*LJ`3f><}_t`I@a8$T=OuwojuB?%YWA+OkLVyM8A0r4F9L%|(}|vR=Z@dR&F(RB-Mx@iNy)WB^yG'
    b'%gnTZS9Vhm{D~jJwk96^1-uxfFO>4++hOUGr+?{Ci~d;{B=#yG+<>;@=j#t)Et4+JqmqSpA5SrvyQMAh_UC+_Ia;>nr&Pr}5ktO&b%`=PQ=qF(N}G2;n;x~{'
    b'e}iWDI+~b|eI>Fv6QnvQuGUh3Kir*K`zv=WmCjy@Ja6Ih$^X$muS%+f;m3*Ryop^LLyvVO=a{5-6kos#e#K98_sljfTz{|bqmoWcACM&8T=fEEP!nb^N_Mst'
    b'WTt4&AI%ru%cBcYzyg_*hWYw<R(<T~<QzUjhe^fM2V4l}Auor`wj|a*>CC|-J*EQCg9mwFZ2nOjMA#K!SFjmRNMWcwB2yeJ6ZbyLrcn>yi}V-RdPTDv;L#=_'
    b'8G6`)({0lC)%v)t^w6Nm^^0O$x87IW$Hp{8LeuVCdeWI2)R_NzlTezXZ_=xNT~aZo3z+qz1!`3c6sKOq5t;lg;aiM}KCdpZX-ftTlv;LrIaKvfSb7LuEcyW{'
    b'jf8l7>!nj0s@2=4j{G-o$a`s{k`{<3sk%P~;B4621d={8@-X`jv3elckh}EkG7DLuFal>WAfmO+q5f9WL8i*bx+@ho6X4pj$%D6QXf?6)%aTfEfwp~4&`W^O'
    b'gXd7(-YESa-buc8hxqH?x-H8JXvbnF`Yfj@Wb@di-pJ)>+<zpf_>`rk*PlMJ`@Df^PSyY(i<gBTp%SNLOTu@bWg?^^&PbNJA|lP<vcJXjm&Lhe%5`a-bZuV{'
    b'm>Cfn2^3mncY5M3lmaB%S&gFcz7DS<UJC1B`!ezm!zr1oAjF_lZnAqH1vkiE1Iu!Yhj$WH3TyBw9}@h!=MlE=-L2)8QLf=ZbsmuvG`+)>(kTln$7Sl~-_{!<'
    b'8^Pb32=eB7TtluaL%uQ}pd>g_>SfzG1QIT$54t>+e0%RUsv*EEe|`G8w@mxO{u-0d^c)<VFRjjaQmKY!iRXo#x-K&!KEJX0s~-L?xcy|^D$VM^Oa$&QF6raa'
    b'<;)b1@++nkEfnLQ%^?4NN1*}WOicUN_5o7rk5%vZ?~>`)2(1Sx?6;!C!ePk2IW0TDjlEh5Sc~S8Enw1Zq)(+WX`%J8GpOG2Qf*#dg=3bZb1A(>cyuS@jvgJk'
    b'&XCWC#bL`7$y-I5$R&yPH^nl}dl(2BvujAER01z*$sLzXoK&|=b-HybXA!;37=um-Dz4`nOGdy)O6!8XPDp1vRk6xtXluZ`kw<F;_yhN1?gtQM!K9!f4=lx('
    b'vENA@j55a6Eb;WTH$0_XRqz=10=ZIf)5};C-&96+t-LwQ+|BM&nSR?6td_PoH4V6=xm1^&K9(~Q>5jZX$|CoL4EN?X1WHQs{-?&Z+@kltu03oIiuGj5C*{!6'
    b'a({`p5z7$Gjo0o(9yLTud9mP$K?%FIjf+!dV`Hk12vb{#jx@OnCzvundt!{;$ho=atBE!>s(A$7(2CeTEj-%4kd-uxcdX}gVvlcWtR<KxDgSIbfQ8ZWTL*Rm'
    b'X2(6s1&dkr_I;$?@XRd-rGB!CHl*W3;i3~^MhRN5f>W0L)hB?}c9&1Y24UmzcGqdYnqW_y4!f5J``eg_T#g)_f8FC|!$6OIbiI##Rpt-#*h06Csmg@SQlGZm'
    b'!|Ppksd3M4sn*s<4fHr0{<F}eQ0^5_?;d9?H65*{n1F%klgG5LBbAa;X1sI#9bPbC)SH=w{YyNrWo;%xvkxt7$yXovy%`?o6wkEs<#It0W*-;4$te8qlfJ{c'
    b'vbrxl`i!6$8^ATDE^yYR?}rSQyXghOux1L!(p4B$JgnvHMF#<jG(rh)GrGhQ#`q?XTeAeSh`eIOBx9dtVz`M?f{CMr%^qQjlSao)Cs9P@M-&H1aKPa0LhtQ^'
    b'hPd~n`{QY$4Ud+;k|WJ(8t$Jv+v?(e1M=`K?9(~BDErZIC|x9z1VHTH==V<aQJHN5-_5s5%^VGOX7#w+9;2u10*ACYe4+o+LUOz>6XBnGIWFI|w`h%g?v@Bs'
    b'K31f^KToSHtyw5KvI{H@u|DVK^!#4J{O&96F*BpythPp2p6hN^!F?{8tQVXSt2|ijhe#QH+9#tP({U>-BXsj(kzm-EWpbHz0{oM3z;N!j+qPjOM(#$Q5*m|&'
    b'ahzO@Z{egUQQG8BE!}l@8ctDnEQ={_nX*w@VC3lR-rgL=ta-|xPD{vuK*KZK$B(s63k(HjO!CBRbHwsO4^`Ls7cxbhby<X|&@*!c#QL0d0?17^_+)+7urb|Q'
    b'n#7HeJrJo*+FYYl#B)G)Rbd0tX3%owv)DGMEbnaP(3k~;y%2(l)PfC^kf1Yf|CJ03&GSUZtMBXPn;dDv&rC_IWj2uT)qYQ-+aEM=5?UHjN%OXTd{UKY*`w<t'
    b'cfpfyzO|Ap+kZde`|9K&brtZVrDw_Vn%nz|tA`)q{V(VNb>X-t1J-dj+=I#+!eT%lrW`1U0F9b%?9J0?fu0w6_XEvXkJwh%?bQl|zO;wdVjKIelc$&7k3a?_'
    b'?a)?YIS2)xLQ3*5;RWoXjZTS!IZL5<4Ej+G=jI>Ah(mf;K$2&9JxXxuo%xA!AoQ%Ujs&MsbOw~s>RX^ov7YQLs5oU<pE|KYYA@fJ7nU?hNjL{gu%Q%AbUpLz'
    b'XL8Wxo60M1t8ks<@hAq1ZJwaojKk_pPK?<0q5Hb=?TZ8h6^<QGCr(be;!H+5bVuT7bqF7;2xX?q+nUx5U|1nPzMWER7|a8CY%*nsN#JY`(W;_F;`ww%gr2so'
    b'f2%c<JxDw$gnVQld?B3ds_jqAMI~}-ObdAE3@DY*;VPgMFMw=MIacJoS?|lI?+P}+RdLCIXs~*yJC4+EGNGf;pyx?mxrY#<5M^0XpJ2ZSe7TaJszyerihC?<'
    b'yr~wy^CWs<mi=*eKn*IMergZhiM0hFP?ft&N+)gxQ!a?xWpQcz-ABtFP2S#+|Jrwj-b*0F@@)awvO7V&mC4WMIJ*wc_Y$}~B;QW&t8Y~j_o=bo69V4-+JGXy'
    b')7N!csje<ju}_)ex`tXcJ_u+)h~fDNieqZ&b;^^F(_kw>8M%y_QmjMZajpABG<x7k1P-%Q>-<t`6;76gmGhS|E1UIUOjD2DYksSc`x3`KXQs?&D5ZmiI8VqJ'
    b'06r#C)tfmS#dkS4iL^{c4qmiRS@~(am0l>%-oN@R9_^ryV$&$Y*s~B?O9w{l2<cE=v$X%rbLh&Aej7onWOU7dHuAn%hYEP?VKp?Wr{>qnIz@dcD+PkVD+{<n'
    b'E%FInG869v9HfJg@XZ(07zl?HH&?;@n=juuVOXlYiNiI}^009BO~o`R2!~cS+`}70u+tum;=q2VGV<5LR+mlVF8}*~Ej;aY46ztiee_|`^!5RZT$2M<_Z%pV'
    b'>1ua!o0Rnf%>t$fHBjB8`muuJ4aKO-KZPWtZ%Bmo6E3^m>=6@RY!2eK8%7mvHp_RGdLqHI0ID8d!tzQHt2f~`Ngoq$x#U}PPaKL0V+OlkH5PD=E*9l1QtI@a'
    b'%d<mOs(@=11g{60v{Qez+dDDf>bJj(GKq4gXDFt9jH&F1zh+Mjt+w1N3kDy%pPThVK^Ry(9c@|v^s(BA-x0U0!WiuXCsyaaOCO;*Ks#2GHdrXnLFDZuo?|=<'
    b'<ZP1b^9?H`Jo#*!rvg+Jdv4fOEWA*yo+*j_x_I%`ifkTLABut*)SgmsK$@cPZKNggyo^_4jqtz)ea@CjWdo}cA5;o3%Q*V^ri57U$d`_%P!aE!RFKDF>y<0*'
    b'9w1%W%k)T>Md6uCW}!~HCs;)H=jIM~E>cGT(Uu9h50&{l_DQnT2g>|OQ4N;u@@M|Krpz4w*!1mWW??WmD$>o0(=(v3dpy3t1Ho&Waj}?}t(bzww?YJWNn;UH'
    b'P+TavV0r|=pq67Ok6usVh?|%)N!SNoj(2xh`E=?~yv}H1VXn)NZgx1>(gF&hl#hC&yJN4&U<2va-R^eX;y_M=U?Od0&;}{UlVaD>yMU0_-M-k-cyWQHU%AoK'
    b'MyBiCpsHY0-)Q33H3z<(S*mvxHm)d^QVR-ao9@=<jebJ9z+jYry-rnfylG6BQGvK?RpT&|NN{!OLk${W2U;|rzZlvsZl`L+tu69UU9F}n<@<t1`3w$r0r;<1'
    b'FJ%y>k=K4xkGeF7%fb;&Qw!>5Xk<NU#t)>N$M_&_mergUkh4DhM48|jp*$l_>x=evo^*u2>{7rVdwQLGm=|j75Q+VYSW9qU2<Q9=^5Uqz-GNkR|8_j>Z~1E}'
    b'Q5iDo_>CtLQ~+*Vv0LP5F3k@r3Y7JnM@v<T+hA8X+}Q&5OgS0Sng(fN5W{?L{oChXk4es4AiGoLv|h4IcyfvKt-0Gu|7|Ks7@kwJd6?OJhmYKk^rI*7ibfL8'
    b'Wp=TX<F4So3OBRZoJ6^FKgC@AnF3f~WUC*CgoZ?UkXQ1Uz|QC@SF!GfU9y=Nt$E40@Xf+@BEZHO>E2wAtP6D+^$Ow*h?d!z+yD=tx&4=Gljl^P5{3j?YmQ(e'
    b'tVb}=+-mhh9Z;M>(xhz@bI(%Xk_aP8_sFTHHjZ0xyg*HDL=x*g;?&zLN9iRTL=x5Pw0#()oZR}?pu|_CaUYc;8o^{}O9~Ki`$i2%bq)2AtK;|J$l+V9;%sHe'
    b'W%q;eqg8&tzUE_WH_XbdYEd~;_PpCGEQ#IJ7R3kjD{qwRY`i^<Z#c1m0dxkZEwN#}=6oq3A<nkzrnCX@59T&9vL&HvnQ0PIQU|fWUz0-BZttT;EO3X*0)dER'
    b'I&K;%HH5uAO?u8qwia(Netsg<XTvs3bJP1iZXU{!)q`0>F*;xWkDix8`!V%NTL*;?m((?p+H<FAFQ?8)sB*gmoSXnAweBMTk*~nxxrlI0&N#-9u@NYhRy>Ht'
    b'VG;Q>aScWe^LU>mPj~K>=2+$_pu@<0{1K0%XZxRc`SCeIdTi6Eeo+qmq1*_Eh^zRAfCYOEJ;-Pe`tTgZvMl4|LC#WW6>)jkV+G}C4^w7}0q#DZQ&OmKKp@US'
    b'VJ_ugIVKalm<X#k{MB<ACJaj6_~P_4XJ(7Jv@{9!MXL<^!D%9*D!UjEy~)))zZXVyM(ko|+9;tb^&htmXg~a#cPWtpFtQD%@OD?PVq4msrLxRv)1=5$8*>YS'
    b'rw_jCA@~-!j*?Sgg!2ASuXlrd&#6{ehj)U$dpb#Iv!-n`RivOVU7h*&zbcaW#8Fq-!a#(*!ENr1?b}8n>u>A|##9+6x@J|A2Gpzg<cvp{p6MA$<fJJKZ=aSW'
    b'(60o12O%_}$ZQ8=*;jp#AmiR+IxK9%2?jSH;Etb4c|mT&F^m~2T~*gn-@<1%&D;{i{vTTcYM%kt$`GwgLC~kx30hW|ML|!@15?STiBefKY#t>Ndteqv=EaFQ'
    b'B33!87@hv^C#yIqG?6h18(36hgUqdWY>2w)LX&O?1JbL7jmGszB3QclUS^{*KT}G2G34d{wA5ZU%!&7Q`Obb{KP8Hh3~Xj!`=3dJ^wBR0?SL<QMc2$6r~uI;'
    b'yCpMBl9-P@3LaI830NL5Pc+g`(z4?`cL*YCwAKmGJMJCG1$Vlz21Kju$Pga0B;Ye>Ugr`|J!5*jD{jzf85sN>R6Wds#SDdYJ?C7v@9!J@KOj7abvZAe3kg*d'
    b'c%?VH{>||^nOdbbeW$GhPIh(Qws^BUt+Uf66#SO6;QOfft0!-FT~Z-42BnH>_@CL+iK<+YNvKA&=UvJVG*QlWQYB5ZpI@GC`%jF)ug=4yBzc#2MXQ95lbySw'
    b'shM~Zpx^s?7LFGDCuyr4&@$tI46LqIhw)5;k5$lF<3I-#ZeZA{2qm-rxCk}V5mnIgr%4)>9}eG7OG5Y@jXGCyPQ3X9a|pq26Dk*6P!$q+u}bv!>%jisYLodX'
    b'fU)*7jS`noBqLhTP|GjX{zP|8BE+Uyj65?roTM}!dIjIq=AKbbc|1ND*d+0SJ<E#X6^3zo->j&v#W|f){QwlS3|TmxVB-m8jct&+vL=NSwoo^tEBh3jIAKj`'
    b'WR>vO299#eswb^*lLNpl|JX&S2Hsi1yu?rXJWC*j7*p$<>kr>oh#fuD-+ZFKBH!0t!oi}Xtoda!7`r@Gym@IqrLMivuSzPsE?lx!lI;NN*k9*CGLS375uVE<'
    b'bNq?Oy#nyJn|Jbzec{BFo7CRR?q*+=pOFFa&D>8%09=uztTZ6LsyeRVnRjDA1ASx$-~Nkp2uCjng@P*Uy4%9xBC<6L&4r0Zt45FSqCi>2Bo2ZMk=tzRH38Vb'
    b'DT~@~RmQHdPDz-!@U8W;V<wT&#TjDDn>Rr8QE0fNso<x$EB_}XAN0?LPNQ_>(lbCgDjqn<ULzV*z9Fp<bQ9hKf^P(X3)c0(G4(d@+IS7g0S*5I&s`oq=1PWg'
    b'-m5<Q;8H9imH|n$dRAH#0sXadp6+XUWe=~jD{`2l!Latv+X_;&{{|-+O)p<&cA|~p&zH1I)2s{4{fI_Qd=;)BG{Fwgqe{MU3g~qUN$3Dq#=^kUOhx1($Jj9k'
    b'nOQKp8MdHh*G~Ii>o@KJodg-Kd`b%$-1>5%b+{|J-DLlFCa=a__6w{4C4<t8aS5*s(L}Bdwe-@l7CJ&SVw?gHEU;K{a8f~b)D#ZjM5l73!efI9zJV7x-!E<7'
    b'eR3pp5i<=?zPW-P5KreZF%6e##h8ILB2r#pCaoq*(t8);*YA%&Ki~lL3t!IpvRuwP_xuZsHsJadi_H@z!&RugU>1F1!L5*8RMGB+4Xb}!T5_^NPKpEyR_%d*'
    b'SkE>9xw77SVGnKIa>HXQN_3up$}W}ak=I@BgCAd7g4?IKux<1XJ{a*Q$cE2D<4<Dk=BTy(SEY{2_YD)0;Pg@MTxLD(@6!p&cn0k-Si!BjB5Yc>OOesh)fs(l'
    b'-qNb?-JulcGB-vmRm^P~#n~V(W5s3wrB?f*0b*mcx#z9(=A@pm`hD=F8Rhv($GSs^<AY`=x|MU_E~})r#Yy>vizXAY0wMfqk5%j>t%-FdN2Yxi@qtW~xQi5w'
    b'r>0~g5KTKOf`iIc4lio*|8k9ic@4*U%_@^t0#})tv;Jv=Jo&LlCv-pCaI<0yfMEC9^;G6ZPd4D;Kl5|wB{v~IMgJo7@)hTfSNtHY?gxf6&F-;Q7`CPp@^aV0'
    b'DYAZv?m+=Bp^N{~$u3wWyq|j@K2wWnbt`9>%A^CJFPD~jzWW3FXH)^Bw)q91B9=;OzqwbK8m_SJ@W`c=`j3QN<#-oQA;M9MLw;Bm?1_iQi<0~-SJzezV~dBU'
    b'j|D!l?CTK**Jmn1RD<5))GfI?k_UpbPIAlT!iYq`=Cejm_V1upoX5pq(1pi8JO$%-zo|jBoSyD`7cQ3{glUzUw1`Dx853smjL3F!q4!E(4=%G@jL<<5LHs1a'
    b'?%Uwelhp2@MODK(<g4dKi(`GXaFDX+{|({cv|I^ivultS2pl5l!r@-@<Ef=-VQ>5~MB<{=?+*_8r-(ngf44)4_Gu!bw~_r$iXJ5IjLuLx7lL{I@WLGF#g1At'
    b'&PuJ<2dM!v9@RS=zU8LAm!p!?z>GZHY={fP5Jau9q+{Js%+A)Kt9N>VTnS*nL=TTxEK%X?8%6Axk?X-F)+K0{rh_Z!@&GmB9=#u`gmQE(>GJsyWb(Dv>b4vO'
    b'dfwbvBn5Q>Pz-l$aDnxuNe!}E-6(J%S$Dk^x_h=ex#fOQT7{%*c_WNYFAJ{PH0t0hKD^5lRFY<Q#-6*PN4?Qx?)8tCMZnR2Fi({Zd|{+GT^!<FN(rUuEo}j#'
    b'u>E+=cwg!N8`a1m%i`^17dXa3AN%M`QjjI5y@c3U+_;v^ZHbK!J5zWu-8t$aO}CQ`hb4o9P0j~Bpp-w(7Gb)aRM_XNz5C?5L1eUh_8Xoh%51S*9*^_v<s@$s'
    b'_NL58%L1ivnLM=vEqZhXWZx(OI@5ASUzVOo+uIYD&x`VydTvW%x$Ep`t*Ao*YTdfdk*NVK`;J^{6kTrnd!7XtXm;pU6gH(~KXw@s)JKXSA}T~M1^LOoSw$cf'
    b's{dx7zp@nj&5<d@_tg^!5;zN9x2;llQu|(#%adEXv-LPrS*1bH?Vv}8^L%lGpN)46SA={GQqi(|Z~)fu&4r!`A6<Y~c;)7AS`B9(QCSY{&!^I_jE1*zCx4>g'
    b'f6Zo8Y0vh1iHBtK@3*Q0)tFE=%Gq*Y;3Y)srE;1DDY{)H5GY<|u6n&Ovy%8(d>W}pQ<b-4cVPunL~x_bIrQ)ok5szGbM=L7gYQWIleU;=8_>du0fQo`<~eH_'
    b'?kbiw6vrguL6TDnIz#g#^lrLhv`jAd6GV=K4N#tWz4HWu-_Z^mtsFZTthKYBlvbym=QSqidEpJ95(m!7T8E4QU_Q?6)m+9Z@U0HwF6k_Wij`stK{Djl`&q)z'
    b'l?c@PSlX6IIw}>ApIi>i*QE~uPriA$2v;fzr4(K`_|la>o(v06byQYWWBebd!NQBsp%;g)9n;+Z4J0FChtmh<D|-5)v-)6lS$nq4pz~Mc>1IGtcD!ip6YzFw'
    b'Wim3^!gkT5pElwo*dzJE6cSqZ%>MhMM6yoq2{J(vfFKs@a}-Q9lHz;)3|N6sm8WX8KuJb~!kAqXL%NY7hjnlmgl3!>8{4_9C{I_#uHdO|V;J4DtFOwfpS<&j'
    b'tXOMEFU3wwv5?e(%MFLq=*ZvWlmeGX3`W(Gi_gic#|**8T6CBjJ$6pMJLk$a>}x)(`t0i?ds}ZDn`yCPA`hHw2o3DWjhjYi8uCUuOf2CA9{%5K@$wvVcz@yP'
    b'bOowkuf&)x<>VSh0>>QKGB&l9X$Lz)HseJYIN=CJWi31TQ0tGNcg8<o;puVI=3~}sxPMa4eY?L;Dm8s7OqIDVL5WuWuhB+Ob>DYTl19>-XpqW1GA11+HL>`K'
    b'h+%JAbp8yTU5(xBdf|=0TfTkX?IJABf#169K4=0fY_bK9i(id&<aJKdG6oSicso79@)jMRP5_hw4!fJv#ljBjtS?2yR@nd(pt5k~hF$yv(J=GwD!J6%69cw|'
    b'M??>bJfOPmlVH}6*i|M9+Hik;Q4h8Zji4%7UGuw#rPeI5-<)LPvYK#)hmTrkfCoVlqS7E|w6mpL1*&N+g41$zkkJVHx$a&X#;A)rqMzI%ekj~=n0wnK8XZ?2'
    b'z0AEO#h0fndL$z+fZ;GZOnyqXO^8taa$a6njzDA!b2O!Y<Y+(_BXRDlduZZSGzkF$Zb$fgohitOrOr(|GOa)HG3*<f4{e{`r*wD^g|`MbpA6qyXc)&sjt~37'
    b'=l<VB64M|ZM)Laut5x>Jr(>vh^l2WfM*fI`%MhMIc<`j$*IIoC+TZ=Mj5A+nd@|dKm}0<I!PML)qFzBrq}L6&qv4vwVg#%3;N&1^%MeQrC9NEb{hRI$oioYB'
    b'K6LCFQE3||VndGL{YH>>N3Da5y-xM@xMQGwzsbh6d!JHuX3DYI${vIvBpN6MbmPZlyXbgBcuA6x?5?>jzWRrm^tc$PAlS9|d^l?*UKOj@&vCV)A^DPJoR<X#'
    b'cB4PusjshqWK!vuQ=|&*u$1o^Q-Q&PjnhnyyB<@pOVoxGBa?c59<8aD20HGRn{rah>&+w3rvq%G{WLEFcDZ`eylfwRp5@KHZqT=4t$;&+zkFEyLy?Tjg(^Y8'
    b'ut`SQqUI&fNkkw*_;xU+WbEpmeEw>(d2b`p2*)DdP|lGF=Vc>Knf7F3xsu2@!NC=Lpk;_Iu4roYsyM^@)`Ekg1SIF)tSl<A@D$ZZ8AVN}VqNXvr(ag0c|C|j'
    b'XDWaD3hzqkSS5Y*+9Ys?k+k^qv!mlFH=wsna^+Kn+FzEJTLo|;NUoxwn@?EuHN#Eda108qHA%@trOQMnink3vNgU_12OjVxqLc~q=Jar;rvsIhHxJIUjnj!8'
    b'x$*C`@OKdFJOywdt@`#vn4v<s8*HV(M{S^J^umnFKVn9D)dRn!mXX^+VO8@=r&`<i*25FNiH}(gvqqjly-D^fR8{G^Auke)`x{-(C%DP9ZWzs^TS?rEePzq='
    b'-5~PcFbD>5?tE=a4mr0pB>x2+2)7F-F;a`9=ryX3buL!H!=61iLG|HoYD2P6^q!5VVl)YGjJlNGv3$^r2#Rfa8^eW7Jg=r=&SNDoF5y~z54JPlRmUU~QaM~!'
    b'a7oMlOLIW0$^KcmZ;$jclO4KdBF1V3zPOa~%?d`xIdgBY#2-J*)f*dNtSb{)J8rkJN0G-$TAxyENh&i|3ztuCT+W$yyrp}Sowx+UrKmyd{LSw5mL6RGNzDBL'
    b'HOU`8w~eFvfkU8B7Vo$4yVKLLNrUdJIQduzN&rf_p{NU&2c{dpIH`oj1_Br3eN7&2Mku`%Q9j1@wD_I-{o%IfgoEkYv$vNyuNnn{a3GZd5k`+rea_E?KMWmp'
    b'e+hKtfUCMbWNyzNtj}xXP<KI9oBo%O%759h4@6cG$mN9u=C)#4TC-U%232KAjJFo!ZR-Bvn@NGy?tsGBPi(WTlRS*C%*a7l*P8oo01ZnF>GN92f6R=UHW&;3'
    b'@W@sH^NS(<zhX@tjx3wUh}R^1kIGEz;l(cy;EC~S;<8`NTAH#)*p}Rzb_GzeS;(wN?1tU7A@sFF79Ro6DMJk5fB+tsd(YT!5S0>1fY%vpIx2J1lln_ZN-QE0'
    b'e_fxPZTIB~s;yEt`z?aTHMR~RC;)>($`Gd#r~4U<a!7(VJKstVW`ou%9aMIXLjvh=yFjH1Gz1=q06aIW@~-mxMlLe+pSX_8dDtl02j+ifU(*CkmBL8Ybl6Q0'
    b'Iw^5^CWe+<lr*E}>suK{0RI}QLq|K(W0b+?MMvwadWAi0%Z@rxUnV&Kw+e1d2?5qz6ueHgxlS7>aE1~Z<!^+Wk`ZdiO6e-=oPj!mfZe6bd0x1=-4@W8tFZ#A'
    b'eDh{52YPqxFAa@-!oRxjfe8JJL}0-?AjKMv!rghP`wjnx`}`c9V-1^7<`zX0>KD65Ea-k}`woH}y=;lO*7=Ing97v+zM<{jwk|*iw|T^_0wCNbNx7AzXc!Dc'
    b'MjocHL-%_wQhx<@{GZR`TQHgz#xXu7=7iHkEb!t!^nXf=DJ_Jnq9beO?&c1W!2vx$7sQ*DM?}3+{n`?}jkn_(_ISXN1v5mm9RuLkN|r2w)xsY4HD2w&Z#1KV'
    b'u9l*9BZg~72ZvC3AXr@c0w(;lvhG4C3zuSpK+6OqueddGZ_Q;>Q+9bopw$4JlykJ>`1R9<I0ke>(o(K|H=h6h{9PCxG>*hQs)Q=3G)}aqsmVhQNb@W)l`ZVk'
    b'?ZBBVU@e+Y$<ScVgp)<qJwHE{uT3v{=V#WZwC8!mI4=Rf%3%|=5u-JxXi4C1LRAV+k9>1@>#f{qWTaaUUxN;|A3yrKs!-{6?Xv*EsKY1Bq;JNHsJZw^<%ElN'
    b'TW%j~Wl%8nsIb8v@)lR`qjEq>N+zy~k1d4it@yEs83(^j(-nTq1$s<osu_kH7z?-C4(ih;0-f}gn#eE4bcta2o?`nv?HG(d)4$7!S8u4<2eU(KzVcxETiLIM'
    b'KBVDjPlDQlh92$-bzpASw25)PLjvP{<08K<);X0`gxQ@N!O4q!!=%BiEp}jNXE_bSsoIOzauG)Dol?Il`EB<SXc8Nb4thw5?{ku7z!?Cz8y>9Qfo4!B!s89a'
    b'6sQ92KbfAmWBljwesovsoiv{`mRTD@%EVPfsC}T*`Ca55{15khMP0XIp$6G(xYxe5?NHs~nPhU}sD|giN2Ml4?U?tI2En3vFmoqaSz;`~xn?DIyiOk@y0g49'
    b'iS&GibeIy#+I`XN81Bd($up+Rda31Dz>Q@|6{t3<9%z}pdg@VkpO5*>m@(Be*f$?g@pgC}j2Uoj!<%BNa={Ggd2hA=|MRpJh)%q~QZ#jw*|N~KaUE1r640!x'
    b'FgpQ%9t3?Yv2mf@G)qPdLGfL?aN^hOC{JiMBI2ml2?Z#q#6_E@ef`O>{)<lFbNc#NRDJBW`?e4>nI-LpQ<=i8kJIursq*?=xM`D;e`^5(NAS?iL%HF1ecsuy'
    b'phD<OwJG7ve}mOQ>o4A+TIAv-kKMl38NapO;VE-%Q5SE@Ef+sO53Cj~0}|EX{WT<Bo|46t=CM#$TBLzn&7=bRr~jtL<vbR=lB|AcA~eUc*hy^f@2_uca}rdA'
    b'AK7wrZkNg2V84-oNRS5?u>N*Y7AqkuYarjhRkDUd@^eH-vKb>KS4;u%&u)T-tmy!CjC28Iom2-%<0bz7=TfAwU4=o6$@8}B{pi>#ldaDD%W@W=H?M3osf4w9'
    b'@im&#a}z}$Qu9ZTEs?>JBx?AbOv~TH%YXyk1p&AU=P~oPxvK5bu;tlF>luu|Dfu+;{kNm4tV1A85I$^^(CTh_%&=l)W6CG+v%7y$bOCt>mlwpJ#*5^GZ84rt'
    b'<R^G-#5Aa4R69=rcE2fT)l|1c-|L$R#?+hkFiHv3Fd4obBCR)y>r+_{jEF|B)7?%5UTuJVQDyEvYmt8<2(-UHU;yz+9Y!ce+W&xA=xWCyM%8rFaX91a3E*5c'
    b'D@2UJ=&aBD&bC{8k()e?<mQg_*Gvk75Lja=f6+>%StvpVMBV>|6tl;WKq7OzlENhq=7W|$^$_Jv8WSob-7viVK>D^0dtUYH>FVwmE|}quqZc=|Pcyf6L|k;S'
    b'OYo+RhL1WiXQE!o)CWoRIx1B=@LYL;?33@BBM)$evhgMDJUQF{Lx?*D$jxV#0>Su(N*9wC?L#E&n&M%)JpRTa^Z<?W4G8`h+$u(LL5U3deV-g5_y5jVDHQ)~'
    b'8qxA--BIZ~9hbcII@)3#x*x5g6V(f!2+%L<l*U6VJIJKmH|(@GhK?^{m6o72<~CspwdgKTSA8$up9^vkUy7VWUkosCc_Hj>?`XDEs9lUa#GYoY$(K9Aj^kvv'
    b'tRc<Ta`CFX-qLva1dfwNsWS*LsXJ^vJJ1Z=aM&vH2FWNJ=t%UQ<txPk3KNJ=&ux#umnKTW<_49)qg{Mw%*>MLiWK|KvgvdOCm4tqe~LaKkK-!@mE5!l%#~Ai'
    b'H2lx-5r|a}vds+-OY(L0v`QJu#2ch-Mti(_IDl;CNY2UiiQfuq*tzco#@)O!tYLgbZ`NB_@Z7RPx48W8QRkrh2X&eBDg@ilYZZ$7WBNTECYua5<TaS)CL=<p'
    b'I!aR8gWD%6qlfMz`ugVnV=OZxAvJ2MM=AqQDYXAP9g?r$tRthB&LHa@{W>;RcI~SgD!U0e8(L2c#%jg8ZENPBf>{V?l`Hcc(qP$;6*(})M11ckNXhM3!~Ax#'
    b'SA-UgH$Hfm>+}SO@>;o*IRqL%Ycd=b{wl(t`2g;)oAJK!j|!r8tGg*qjvPE=welD;5Hb9_QzB{QaRLn~JW?rya@xnMMWi~NmNKO{+pa8Zi1^sFEL09Nf({UI'
    b'rRjJ>6`~2frjmPsvNf8d!)TVxBi0#ABRh2`A3kZ8gW72YIILa6>^}h_3y%jc;45CtV8b>t1>}Prf9kmZ(8tX4$i8|;a!saOkWUT4s}WSPBp!$CktsevgLs6t'
    b'eP(a*Qat%_UIA8uXS;=jeSm(B&M2IeH8AIN46Fx-i^>T6$MjGBUG;5MOvhYh%7A<4lC)T-AQ@dDMIs8L-DT5IOswoqe!Uivx&*tlOKSI_R_n8gVO@ahG+#b@'
    b'L05nXDhrz#pgd=K&r$7jP0-jX8@Jn!!QuAg57Cn%26eeO0F_^&=vd^1*cPRSMlZQ_tjfq~4=~%V>T?uL4&#5j6dR*=O2^#Wr<6Bl^CPkdyz^QnvgZ{>e*heR'
    b'q?i9qRIdARKJ)194)O<$n4sHEJ6_O}9R*m@k_6kd0jk;k`*9WwKo0DaXsMGHf5<G$8<Nsbj4A3hYU}WpP2-BsmD8E7q-&6-`fTIqr+r`8K*v|eOAW;uTQTdM'
    b'5U1xjxq18jxn1q`8iHJ#o`!?o6d`S+@iviEaZ%or;L;&u^fvEYv9qVHs7($Bn+%ej&&G*RH~8B$({RP^eTfEQs0elDJ*E?oMgg)}+1H&iX5%r~jxftvLzOV8'
    b'o4^D<{vM+g1Us{L^?+dABplk~xXP~=_CEH7<r~Np#y3lw!cA#Em;EAX8z*m;R+SRbHcQ7*9$i?npZ;#WhCcaM8{*)(jd6gR;dEx4e%k-O?4rc5$-^S%VA|=d'
    b')<`B*MfT&X-Ua@5N7;C5>wZ|@y)An1Nz8x3q)}*hQk!sjcD(l-KrN%qHlB;~a{i=9W)7rhjL1l3>mY@)0?&p}_Y7YnF}d`&X-@g}Lo&Y&V-b^qYJA}zH3FrM'
    b'@2t+QCL7KNYDujs#V&rH;@9K9ddnD=_#jZPDO*#*)(%~THB6|KGYq=FJJS5)mq)-{?`v9-i-3pE+p<>vZxbmvwAh24+;j)@5ygm26uN+8w27g3;vn>{2O@TF'
    b'+P`e6pM<5n(VghZ-#309`|M}7jp2YkPi|kufy7fDhb>D*!$S}5U3JC^3KWVK$7Dh($IG|+Ny(UDakbRVQ57mqi|IDUA+0+Ks_9qEVTsG&uSlhUEeaQ>6NQY2'
    b'IES!dg`K5B-WftWI26gX0L>0cn~nI#Pl-F`JG%<UFpTObw&?W+p`9=U@j6A+^_)M&29(Q<n>UqgPQY<oJc*?+5HeCDHBd)LYW|)|_$vXD?xzSmG$1uO!9n>}'
    b'6{;|ZXMEZt(<v&hJN%!Q1}XRmch=Vhx{&ND{SJ)F#;_F$*CUQRemdL@ny6nMW+7ZX(UYH^@o=RPsKx!uudy9}Hlqo+l0Ld4_j#Frcb)NZoGHk67bT8(La}L#'
    b'ip4)RyAHP~5RLp150{}eU!bTQ5n=)7VEGzH*12rP8$KTBg8<&Z`XVS6Rpxpe)!o7qyKu@^W1cF#uL{NyyeI<ug>(qPV66IT*=xtH^-EEojR7Jx?9O>g7*Zb&'
    b'RIkbzj?3^P-<vAJ9y(Yz_RZbUlL|+S7@gJ56-OU$-D8Ig&OzRO<b<Tf1u8bZ$g0ep2oHudqo8tO-wQJ<M;O8csxAGm{|{D&ipVT(=?=<Tay4Z!t=|A$dt^Ot'
    b'0t~OW6g|k~1qW@jpLgRP%%;J+MLkrF<)+u@9g)Vyan}NM*e7M()J~f=Mt(Z8Yap(=wh@1<FBq&yL-D{+H>`P$(oo;t(a|wd-D{MdUixKYtQmAFoLkskI2@Ec'
    b'Sviz>%C}5XJa*tKxBJ{}5ip+7&fyb9H0Mb`@XE%zYws$pvEH!uas3>RtT6zz-aDb<B2)cwL%ki&p62$Oey7ma6LLce)q~J`hP;+>{l}*7aa%Qf-|V~b*nSe9'
    b'k*5p5L_XQgaEL#0-slI6A9d;2;ftdGR)D#tgtcDaujTeUAPEb*u!Y!2GV`qeraPKF{a%U%W=r1-xWGTA?E49|NQ2jI7|9vPxRk!`hpbA{oVOB({Lh&NV9%o$'
    b'w$g-WuH-NjAeO3jLc5K4AX~L(+X!`!%$@TgN-5sTwaAprLKU#4{j6f1Gcv2J0}SMhb_+R*x3LX0lz`~onb^aGwshmSR`kA33FVPfT>O}BaIXME)&ffriXS-~'
    b'DrTGCug}=>e)VM$&{Z@r{ty*&@Q}=67}mjin~0$d3uTbyNA1dZ0r_o|(*}-#@&`CgIr;D-CdLI!to3BQ#f{sn?cJ^b4}%AOLd+2&EaetCG(;TSRfsmPi2oKE'
    b'NY@2F2pk!Be?0D;n62Mo00Vqq<Co+$oBFZ72s-6D2cQu2W<#T1L>ENrkrM)!%egiMt>gYkkjd0?k>~*TkuSmtxnTz`=YT<a7sBg&_)9(d&H@z(8RR8`Ra72G'
    b'Wu6R?k5MGS&a`~3{lx|`mqo{j?zMk#*7IOUuCQDow6XAOS>}>#v+SXSD<(IxY5Q-+h{LZ6fmJiqQ!{Q~tOCd{`4?0(Dpu>=790gwJ0k_C_}cbX5oyYhwn1%V'
    b'T#8dSM@K|YcDZ)jyF$9Os6)FI8TZ?S1&zxQ5&%Gt!0fV5g}Rwk5cAOq1(}V3c<|=7o1Acht8-J#t*u)AZ<dbeSUykkPdj!We4{ej?=D}<fy_PT&3KlfqT|09'
    b';gVjAVm_VeVi$Wv$X<hr6{TPgCP3MdpWBN<;=<4xFR}(9TP|EHoMEd*-#d-}MJSw)PfuH?^;`q`-Vs%_@t~n8^CQg+n8Ni8%^FWbl%X*{pf!7H63QTBpZ7B>'
    b'n)#tHA;Mvw$^<pMasB6w_0;T$GPklPQ#gJ4=d^;SCMSR01LcRjS(ev)REUWoD2&b{%68a96x;ssav3moP5ctw^9Asc-#81(#!olOxh%thVbh8N&v4*a8_vOI'
    b'@OJQY8PY0f!(3Zs{7fO=bJ!bq>@B&)(x%0+$crO2i@Hi~P<oT3`@E!;d<b_e!_k2ufpj@q?+wK*uwP4o3`AiM)T)QRQj>^GGe@GscWDwU+aiNK(cH<=HAJDZ'
    b'_42Lw8!q&>M{bs{u0-smVI-54uCsQA{*iQAY3R^v23^+4sHkXw^(R2&2lj}kL<cI}2Dc+%>jBh27gZ1{U7Y8hW)+0aNFTV#O7mLcI`4G6Z^SCtMaP;Bu_1`&'
    b'Cy+kf0`pw@O$PxJd`}oPU;=VgzXkq3^z^PkdnqjIW4l=#Cx76;FfAwT8THmcDA=7!7KS2mJy;I8ee*jyxF^KOe)urHc3~9!*@d>}7+|@CbK=3=25@9;v<+^J'
    b'N9L=<Oc{5I-BKMOi!+C7f)1~UcD>8V+pY_Rxh_VyXAbP8fyF%KWgv08B!##-b~5~yn+!LaDGEGvK_?a>gmAtMSaw5SK9N_~;WKjvcjU_;7mowtOJKKSxS5l7'
    b'S2EtxRfuzifQtExC*MR34P8gK@5*`ev?eU&FSyZn0oTd<m%^)}Eh<gMSEsHgJ-vb?noj4kkG&Ag>NBFhs^Kv{Q<V$d5dE`diNotR+1OY2QhcS0Kjh!(cS0GZ'
    b'<dIsZO!S#OzgfJ!3NQ{<x5TUSLW9lp2vW;u#QK4im`YD47ej0jtN!Iv2YhMrbOt1NDSb5B<(yrUiU&-e&bPe{hwdr7L+daR<1EV^+hx4+z`kJ7tyssI92N&%'
    b'JTCAQn$I1h>r*%(SHc~QhIn9IgN2codQ4;D0~*;<u1PHtTzGGoK<EDhb{-jkMnwU65TB>J*5T#oB`p_jVtTi#uFDvA(E*E=f+oD~@92dJ%5)B6)$!v_3LQ9B'
    b'tVem*|EUiHNjD+o$+uXDC|7=n2jc`<sug(UhDiE`f<l~@yDyTnW+w~v7GMUI`V{ctx^lB0J~}448tFpNWxRuwnmocGf?n;kS8nE%g3UZD-ul=2`~?t%=Ld+g'
    b'WH%2&m@XtJXr=-Gg=?<CebET4V*%24sMKsL_Z{C?&1%h*bB1pP6VuFB-=iZ(sqwK4;yDpK{qc7+T+;=s3rEkuSj_z-wCJICX-#wi8s@6r9(Txvrsc-wRUq|d'
    b'D*a6Og3};i?$F<gIX)l!q;)CuBV23Y*{?ULSpLz}&o0gm*U}Y}7Z9d+W|1NE<gRCrHD}_!^NKd^wd*p~=$ZLaA#RiVokkF+XCO<#nDYSNG4twIkKJxsF0sTR'
    b'5Gcf^R@O$^tU+20%~q-BMo(RlT?3M1b7)dG$ASh=mCSBELP5!uM`bs+ig|+BvQSLyubK+|xR6s8u<TZG-IF_8qGc?$Wu?EUEf;W1Kf`}hA@m0BQ)jf#U31xB'
    b'2Hb#9k$yLCa65&|-34-A(FRVRE8JROjWK`#s^+*m9V*YUNv1cM^$+m?0CHag!`2{*r=vnz%l<<Eqi&Y6msNrSKOWlQc<9}PSg-SZ>un}Tp5wZK-m7uzCSR!-'
    b'#Mm|hQe-1{YU6e`O^U6kZBN5~xJq4$c^MF31`B2c0t-0`jIfStv8|v!QnUq<%v6s9lW}unPk^2zTr_Y&^Pg1YQi58zu19ufWRS$ykWgX}XMXaCps|Ux)9w-E'
    b'Vor}SOvhk*QLecDxIXay1>c9ozeC4Q1r+wwldC{W0Vz8wPZu&@9Kq^5DrKj9`l2r?3WiJa_;K~|>Jv`8nK7%YN~43i3nLJx`E9A2{-SJ|ZB|(KE=&ppi0N{}'
    b'T#pa&H+5S0#)9mHQwv)o^4Z~Qna4UWTVKmw!5|5KleLF}!3*Jw-B_=Dk}_{cfL53tW172KQrhRV^rQ5T;5nPV&O^qQljE|(U<E0VH1lD>Ae7jwx33_tK}pJi'
    b'>J0Rx;dc?<cwo5*Dc9n`mwbheA`vkg6cn>4<!wQe1n1SDRIa7Q2vknBJhrVn10M?MkMH^d2>kNg){lzoQkrleM(MvYSFKlt`VpreUz9?>sK%K64>{eVFW<+I'
    b'oV&B#<P=eI-mx4N&IXw0;&lF~lBD3r?rz`(AL<NTO?Z+eEnO<d<xixkoCD4F<ZdU;=f;^J6hOEHLQ7W(Yh$vm{&#bS#fP;^$V0BU=m~Er?J*z+vJT)pk_N`s'
    b'7F&sQgB9%b`Zu@*W63IkOg^W7wF)A;RP{G(t|5bVJM>cBDO*J!0Y~`M^LQs*JCqiTc4m+wH<cW){pLiShrsEG@=Qle3ICan;ibuwkG4YBS-Dz6@SLADf`=8V'
    b'>3?U*=`{cOG;xYA`*mZl7*aO&YXT)`x73Bz_yYh2#!(?kaCbin^tGU`h{VNT+ao@Ljcp1MJ6Ct!W3r>;PP?+N<Z*_ihxTN<6k(W3JF5Iy2Xey&kkG8FSs&i1'
    b'O{p6`4403HqrkB?Z2vFwq84W#KpfOVmf<981k=n(H@ocl=XggQ&Rq-1oRaIGCy0kt*1I6(67=M6-{~GVzT4Xze2tufZHA^*S>mgp=h)04XoBL$ojnw7O~=6E'
    b'N$zCa4j8z7g)HEJ%=R%yfgC9mJHnoUaS}wpX~X(1xPRAo?9qp4V?`+p%6nVt3y}<{o1Z|^4P9slAkD{L(S=YA$nD(-`=$Z~@!yF)K}Xn{2X(cmao)a$P#kP9'
    b'gPXWG*}9!+4%ZR@qkt`xJnduB(9XX%q~@$Pi*osP1_TLd=`1pc)>uJ6$&;RZnSJeVt)D5fJD{aVXyZWT$G)1_Q-FM7hkjrK)QS%gEMA0w7Da=&JIm5Oa}WXj'
    b'Q=7NjZ}2EQ%6@(obG-HmSwc`z0-ENp?{LC+maPt(bYeO5&x9e4I#~PqfYL)bPyxB%_Z#F8PcwV6SCn9WIiEDd5Lz2xrB2?N&x*zweOrNtLPK3?demM2&NRWL'
    b';`ji1gTqItYK*+C!Tjg8%Au0_M4?ni+{4tqpM&4|+KKs>6b)QVu@)lBoY2_)0YIp55=#fN`0$r37y>6z;}FIgtI3G^2R0o&gEwc1i~3%BbNPJGbA3`8{UXYL'
    b'Zeabtf%g2xA2wmihrv7)O=OL^vhKq}x^vmXbUbcz@;liBlk2q<=Yi8Q^aS$}Z+Bw=Hhu6!PndKSb3xD+Ufi`vZRGooonhj-R6p6_5rM5loH{%~n-RT?KFe){'
    b'cYaP9HFF-yA8}j6C>Uy85q8aHY+fHgRy&i&;pou_9W8q$Ap?J$CnU#HDsyif$8c6TaA<E1jZ2+wK+mMySgc@i^hpJb*x*4?vP}Xm7knT|@ED`)h!8X3<{Qo^'
    b'%FW{bFa94MO)l2a!8L5)2dwMh&{{0;+jS1#lnPkkd~l8Vaj*Bm2VsL}{}F)U3UoJx*7;%^WO$<{fMQNdFF-_)m4F*tGrIzo-2%A)zSMQ2=drcDk7-c&gya{p'
    b'Jyd^NC+bJaQB;_0`mP){QWkm)Jt&&Ay^H>*p2)9>LXetkQ`FJ<d*E(N+jo{|&f2`;Lj_dz%fO-|%J2Y|hhe=|CzTA2ZMr5yvy)-OVHKlu30GMB<p8(zMANwK'
    b'e5bc4v0K7%hRF}ibnphE6FvFa&cCrD@hd1tZA<SuS8Y{LND`caNKo3ypAMKG(RF6=`ZgksZ}*Hh_-!)BG#1jIz44Hkfi7!b{?Ptvi^f#lOukgm)D-?9wH=6p'
    b'McOVbeF%r8bq#gY;TttXsipPQvkA(d-RotcM<E_!6nS7ia5dkU&9EH(Edmn_vkP~hm{kr&_ahC`w?)=0Ki`(q!h6r9mBuE~(J`0PrN97vAtyq)t`1`j-_<Df'
    b'sTJ0`KLY3e1-t}Xi+O9<PUX~piHCpd-RU4eQBNd$NaL1MuB+r)i-_s<lEOFvAZ8s@IZN1rU2<+VZCP1BEA&eIFYiRsp8H2)eLNc?hso^cn2x(4frzU$qnX^t'
    b'`bmC9bQedmytJv-LBK$KHx{Q_^x|<wd-#kn|2XmQ1(dEyuG=e2bU|%uf{_NAwnIheEq}0)vx3_Uf*tM&r>BFO6DwLjHC>h>+Df}A4JnU;C42p6fzoUZK^3cu'
    b'44XtcxQ0Sy`yEJq=~I=|86pQXpm{`_^2z4)H!t1d?#Nj2p>5zaWd!zwT@=pf0I!o4&Rf*$HomVBwNPR1&Tg|pv7Wmp#&k7WD$rIEmB*vcm&qndOEsrwkwj@G'
    b'lnE%+7mN%72wT-_kfwH8kV*HrA-_5Cw0b^MOPI?1Fd6vu@+^zSuVj(4NQDmZ?;p89-8-?uup#w3YP7~eVrS=!U64?HpI9;b5g4J^#rlA{d=?OqG^3JYGt5<-'
    b'wTC7;0f6dx4sb!0qwC~regswv!?_L#PMhV%!O#n{V)S9>LF~fPj;p+oD62U!=IEK5GgDET*9MmI?Kko}lEYTXz}%Vr2#*gMVBdKWtIK3w@pB55a7UXVWrg+?'
    b'w7z@w;%01#`@LsR8>+7xzzDGZh(8KmDjjSfUr6K_0}_tt*x)FPCD|};@avG&@5qX&*&6g~6Sc9;2WzLt5_g+|;Hoez(s~QD$=z&CoTj1z(QX)npH?smXI+?P'
    b'aSk(xSi6qMoUH&*yB~c)Gcf(lnJ0MEo%0yROe}0@Km$}RiA78?KVchtsBwt+d}ASv@*ps@r~ZosTE4mhUvog|y?_5%zdNahxtYmacqHC&v<3S}57XC6O_~Cs'
    b'-cm!aW8avc%D49<M1i}ZrMv{^J&w&Wh<Yo3SGF(8CUu+TSHG(J^w1(>C+=~Gy1{}jxsoQ6t@1v1v60o#T7xq<Z{HC<Abt@UeI&aFW|RX-?WwM@(YL{$4V&-B'
    b'4%ub<1SsUTZSA~P37ra=u2ydy2JtxCyw@#qLB25f7P4ud>wq#%d|f1Q+<dy7JH7*`<>Snb*$-|2*hm;*ds|*NYV%QvdGYtwA!psO7(-I_{~)qbW;5ea!&=R}'
    b'*@8nl;_;$m$(W4ko~G!VcVB_k+tqWcY1W=Jvn8&cVbMzasN`vW<&lUT<_KHcExP@wC;0EnG;NOG8^`>5Y;pU|G|au%fxg36)UlKj7wDyD!#z`xHUa9)E`3LT'
    b'j@ZOML$$HrkVGYeyUI{mWHnsIjPnGT_hsTpxYO`)2f@j9@`u?eSL5gpeLAHH9VGRO=4TuKH}}lxrWCw2z6PZ33vmIFv!}I3-&05B0CINEUW)DB$)B$~>UkAV'
    b'i6<{jRFZlA!0@>!6fT+=g&HAn!P@Y_HSpxw5DTUKJ<P)XoV4}DV8{ow^v_ZBi_~1quaKuz56FzrW*IG{S^{3;jx}33bX;`aWR1hg;##cTb8c*$A%$O9vy#(z'
    b'lm0r)^Rnvvg`dN$FG>&s29SngJi3;Ez}`@qEN_5U#&cj}^W0HF7eeOYi~#Y0iTs~KEZ8Z!&^HFGWgwdNLDYP~#3r+iR|*AyNIPXNSTF*&`xv%!!=;2N>iWUZ'
    b'mwDelRuD^jXD-$c-b+qk)=Bc0ni!7?HcT@@9XxMr&BT$?rbtbTHv88m<l``~gb&$9J`7PAsv~&;<_XtfDnV?&+0LrdD&a;}%I%+IB=KiRiXSO;1Yq2)2)`Hu'
    b'W9u^Y2Kw_}GyiH%ZqXGmG@1*fz|Q4$CSK7f#6eN#lZYAJrgN2ZOEc4uC^?@EB;6}T{)-yL&k|?sFc7C^TiohgkWElcss}wj>c+y~;;H;fDm``RYx!C!tR5~E'
    b'4|MO<P1Q7UE}5y(cAX{)6PpVv2DFVr=Q7iq?@lL~K~J+GDv$TmSWrIArM~X-B)SlLJ23gQK&3p*rg&w$Jm3VvEoh`4&`eA<_bL*YkO*SR{38kcXp+>JwQzY<'
    b'Mno*RA#Mk3sp9JMwv#)5`$xQ)eI<Ya{TYwxBwlwGnnykj+gvgX%eO>wlgp`TiO)=Aj6^oT_rKRF|NSO1w(lz6WGj=f>YVPfu_bS0W(SaqUqtw&fnGdTty>k>'
    b'j^T%UdQ0^xgXXsz(~)^_u}HbQyd8$K4(9~MpJal@n4RN^i;(cHk%zWovd`e1#M4(7B&}Q7Gr6Rg6`w0~mz<N2NX2qJ?%Ml;bc6D7_{<4v??wMtO*drx<kI!X'
    b'kH|%<F&Rr^IsQkpu&Jfuj{Lfcp`XLlOh{02Xsuj59KlXb|G#We`$1}bpW!u>acA7mo{npw4?(MUIAv)(>;JPu8pipMb2qG6r?7x~;2|9$jCHKv3I;ByVYi!K'
    b'v7VwE35=OUdI@?hyZ_t)()F~`=p<g({pdUYt-R#j*)RIm+Og(Y?S32qq%<3G>riV@D;XTr@J@GQk4GLKhVX5{cFxOI;2kb%*Ogq+Uuk7f&X^+k8=0L#XlKCE'
    b'<M-GQMv{bMBvCTTY2G+#<UK=ljrt<VgAKzOYbjtNA3ndb=vJ#QiIM~SN#LGE7j@kRRe6(oNfdF;r)=;E2t-_<DRkGR>A-z8UPA7!wJD3ufJo9Sg4{qh48!A7'
    b'MQ>u<V#u@DcSBKqn@^dCA-%e1klC%PhlSL=Q)I#6T-SWOfp+>CI2L;B650r%Wu6dTP=>HzHt}S+H1SuJrZUCxZmQr*jIKZt>O_1+E@TGW+6=#EC<$``PBwJD'
    b'Q&4v6?7Jt-RE_`Sod9s!ErkdRS3E{O7fOm+)7@9sq$$-QqK39pp8gv!kCP590I?FqLbc0N^b1RF27v>on<_&I7`{BEj6>Rrbm)pB7J1X%P7bnn#;eF*YA-fV'
    b'J(fGR;Q|{QN@D^91Lv^<RilGp>fk(GO7RsI$ycOSVjE>e{3be>AGzH?Eue?{**+7(9K^tN3e}PKbvUtlDlWgFYHc6Y_g$ayGG!aUPj|yapC20U)<_;9sFRH+'
    b'NVzWH1yWu17C1`xSCNPO))I+KQK1Ld-vF-G&B%iEDgvP@X^PH&UjHGvGmz-)V^s0}#a(S-c!Vhlc7GgHdG<wM*)PrSfn|?Alj~|u#4c&;bJD&v6cEB<*&Hxt'
    b'2!VaZNODPOUlYsb=<_TLSmx{k2HQ%FXlj7BJ6oHe);_(<6zBz3gFQ~DWalDG2W_u0l*Y4pQV@<)s~l%_B|r7(KF)x`p!ky?l@8f0)uWSiC`xF~JWW!22&OYN'
    b'<i>s_m}?HNsShH~62lqzg2m?~XWIdNnH$Y5u5<ffzyji`sq8Mf_Y$YU@IUvz42|-AG=a|)U*@W1RV5&n=EE^@ZFKr`pS0M>1Y0M3BQ#bo3deq8wkkFL!FA1;'
    b'b4Api<J0nuXl94MU%5gY6TP~wDykaJP+BwlBE7<bnI!^XgAPZh9C-EXK(K>PJ<Yp~93fvqR*RHotnDcoEeD2<S>i)jM`EBRB3*F1b=wJ~6y&;F<zX@UO}^+S'
    b'JYEd-skWgvMgzn-JRCB=nQ-eD$@ON*;&OEeo}(AZHo?va6&Ku3S4%#5q}fAC^%hYRO7O^w??7r~I`6Y+G<~|dLc;M--~^YI=KW3cUNm4iN}YD7jT}*b%-~Tz'
    b'a65wyNkYVR2u}97Z&y3ffhzvFyTr)9CwA?TWiqLK`PkoO7pBn~9#XZxB5aMm)@J02imslel=PdhBpHD3nl;G86bJ1hU5fmenJsoUvx|*v!S{*+6Bq`!kB@{A'
    b'Mkr%04*Vs~6eJ`ig2e=0*n?jeeY;-n<!p+$`>12m`GfdvJDsl$_^Kr`9_9P@06odGExB`zH9F$bo-nutL5x3@v2+S54YDD~dMLIc6M!3clJR7HN}#t_N?hPY'
    b'hu!EKdW2F+`lhud{kLqKw~gB{ez@y9ARtE9LRfc|KA!&wjQqb17E6Y2%Sy3v)Jb0_bhtn5Kgr`4QF>ayc*%o<MS_nxaI9zle2OBKzWj4=Y)@m$pVmBaMxfti'
    b'QZtI%PW;s?$F}9bD=H<ii{p7Nb1;ya#S&cRjB}r&rQ+H$foe|!|CO{zxa(NV7);8sFbaVTIgntIV0^}}_~^h4TnIEoFIvuT|KoA-!tMrAfhUxr{5fwSPW+o9'
    b'Zg;5`;xDNtKdPRLjKwPTI0MAqg;WERFIPGc5pGWE?|AC=YxYBDL_3C&(@4~EbI=cqoQr4^Q_~QF+<ba?kReX5v1cwF=P#GTV?BVW1j<h=HS(=mbo&N*<AGW<'
    b'0o1|k>3i$#s?Z)kfj*PmM)4)W%<mhj1lK)|B}23BbYB+DPO|dRzsPzP!a1UNP|N-C9DH75J5!vFpK=Wkqbk_~e4ey#7_w-}Rne2$GcUnmjqsP~w>88xSaD6n'
    b'yJjO?tTq!Md6#E>>)1u|Tof!GdN>Aj{$3X;jG>)XzP+UJ(61hKfUKI-&|k6VLe+$hFC_@3(}1ZC+|VY>;o4_P=~hu%sk62oj7W$(+)TVvl}@>b81tY{b*>O;'
    b'BgRMroETh^!u~t;Kvu-4(I;y`vANG%9ZBOVsvu+wCuIe&u@>(g7O(P*<A7Ztg4yw|RY5N4k!PJg%M$a%lW2`d!kid>Uvi+|tR0xP(!BiV)34?@@m)(mL+sxf'
    b'WS{W5xJ+B;kzpfbWbR!g$sn70)=;4jyqMhLUcTPc&n6#u3VO;tnijdkqw>i;uTyr|wthFJ*7EG8XmIWI+iKHtg0m1I?Bw_kdYWi>3Y3#Eo|3e^4me=LH%M1$'
    b'3czlFRlvmyHXys`W=M1fiv5R^0V?0@`AGg_?)04=0p*DZsQ=l1$7360ozPU<SmOWJF45^Bv7*Qu1C!0BJN9U{Qv4N^PD?_;wDvSg!_=1X9hrF~`Rhe%9((mE'
    b'mlv32cUq8{Bq@PyHO%j1Xbz7}Zpb`5dhmqqfLJ4y<`qpw6IvD(vNGTIRql@NZ}wd`AjcSiNwybwo11r>px#Ov>%G_~>Vt)iiWrW}<@a@vkD#pZuk=Eo`1I!x'
    b'M+<~~48*A5_Cw*buKA>dxo6Ie-`v|-Xt9FaPWUWoJCfkSM7x{W=TghJr@ep#A}SG=QVfnw)3zW&4`aWT%BL~U(9xF4$Q-RYZbiWNAjA8yAoxIMHQk~zhk5U~'
    b'52_p^Ofor#N-bo^E)`?6cu6+kKndY(7n7o4SxMg&q<9d4w*E4rBo5XpsQqfK_dQRF7$~KG<q!rOLS<gopg9>4pehe2ulmHdSZ3=!0xmUHQ594!Hl7HXxN0+k'
    b'-Fw7q5^6Lrx-}XW2zpPpb|t5cNCEmNgIY_t!t$C`bWL?x*-SsuX|xpC^iDoc_1_ro6E+Mh93aO`q_m{Gct{8`0#ekmRB!+gi}YWgw|6}LBiRW68>rtSOH57~'
    b'bz@2T^E2K6`Q^~*grXK|nN*x-T&Q@ZJICIjqv1zIyet=(L9ssg3j2A+D4efiPYjsgZz|+Q7UA_NCWma35=z!|B%%QYPBn3^onh|SsBXt$clEq+-@Zj%wm4;7'
    b'A{DDjKOc{VwnErp(CHu9uWUkTjp%Xk^!<_*1PgW@@W&IwW6-RDpn#&C5j@a^&95;9giV<!A(r12V?W^3<Q4l0d7;YnV$`GxB$8Ir<5B(P(wzy8+6*34F=6<a'
    b'1_8#8YO|)0F+q{I`ec3@Kl9@E2V_XD7A^#LH6+Z+>!Ae4vICVwSfW?jK-!z3=BK)cTGi=mN@+ClxoP)6TcwNIDC@N5u?fEQ?I!SuhGPxokZReD)eA9@&os7C'
    b'2JK5q{)B9Y%4$1A&=o2m$Y>x=;o%0Ufn9o%25As7L%9esQpInga%QtT+=#t?LDSS&<((Jl1Gauqf=|0^IOC7zb2x|AY@1~&xEI^$-%<=I2L?>yY1+R$^W@XG'
    b'qEauFx`KCdxX%z^4fDx;i$HEw15Na1lTzdxYE(>|4CdFfM7GUT%`}dwoAFblesYsF)^Zz*Pu3}E9tZ$_L9<mbP^LC9rW30w2CV(md+4|w_A1+dcqB5*Lb=d7'
    b'@0Ub5?x{CVDVx?t#t=YL!0x-&D;RBte+<mwYfFJ>dnjW9PS*%$s-`~SU?8HG-!)i%sL2o{%2)GBg|ll+(#N@z9Byg}46RB)INnf9t>7~}agz}{)7`I-JfTn+'
    b'+FTK1w@uF0D#ux?t9Z?7$>cf0)h1zrM8IQ5g05b4G=qJ-@gDL)yQhK=B3|sD?N5}ad;K)#APcSL&vgY^<hN2(==1+pA7KK{Io&zSwdpk$>iP8w3{?BwV~y$l'
    b'jLLVL_zj6%`T=<EBie=-qc21RkAt~>;vLX7(I5OkABE2knz$Q2eg#<2-ruU{NJyb=(1{nR3^u3J^jDPUZA+JPtEc-IndEQ@0Ty*pXb0peb};ab7k#lWisp|_'
    b'c=<ak(82W<hxc6e46qRIYAaKl8?%h5j^oVp#7Nm09&kiBs+{ve_!MMKC>ItAx>0P%^DU$VNZG-6zSqgDf)TN-sb+y?J4XO=mdBLPgah`#F=*0hq(hs;%#EM&'
    b'-gF-RcKE(EP>3p8pOeI=!>hMww0UqvcsL1Cd41^Y36YAPiKwdkDy&KnqS2SZ><lZl91Als8s)BA*>VyIc^NR%1yqTjN;eGA>>-!wxU$K`cPfR}=(FZN1Ybz$'
    b'ceS%SrQR|YOf$m(K%bb6IlJ$Lk{S$37;WEW1`C@4_DBet2D;?sQ*C&T#!)i8)h>i`*=IJM(~Lh7LE34GwAsxFy@0D<X8=N%s=8$5!um{>$G1d_;oQ_fzB>u3'
    b'pSsq6Y?f(4;@Jqg1`v9qnik0(b3z3~<=3+mIgXpE*uP0>soH9lLODW?(hEl*qe3_Y<g|L}MpHEy>sr&vFRRqf@i)fSoevF^yga8DPzAzjh0eqkmh=S6;G4GP'
    b'j_`A&l;2Lp39e%ngo3S(((OT<{EyPB$DX5GfyD=!A#qKR7m--!G2KT9mn*t@HQx5#bGJG1?Ien@6;_}!#&ys3hnfDw3o<Ske81yG=P3fTqp^Aj%<LGk@nOU_'
    b'HRhiWggK(PXbu(8+_nW{!);H%Sdf@5@@$Zaj)~usq9yHbweI|gx9n1?7zaoGR?>`9eY6lrqSpMNw{A!ZFe(YE_J*(`M;%I^2P+UtgWLNfW9xR3h0=#<{rRl('
    b'_H_eDPm4b@Cy<YBP&V_VKLntOI!mop7*e}!01(&Z3*+-0$w#uFF~taf(|MWQ5-tIEBiOLN*31+1ESU(YpT)wB-s$t4V0wsHM(-+Qjc)D^?1Sa0%L*iR*Ur#+'
    b'>hG<=)|T!l)NN(wlC=5+9_PMX2D-n2%ZY%^&)k!MVXKUcQ&wGT_oGhMp@r%MOP9Nq^dY7EN9fHVz|6#(J7m=F4P?sGa;g<+T-(3lWJ9i~7oU84p1xbqVq5{v'
    b'z;e!v-M<Emr}Z>JTD|l-qYIqxEH+6G0u^5T8{Te>37?z{^Pfvfo-O-zDD8B04q7bY{)8gG)8Gt@Eb(utZa98l8q~3UheC?X`qrip@hRy~JG6gvK%<-3=v^k`'
    b'kF{cG2*?tgC+g%UIb)_hGlT;pV>#xHrumO>C>Au1#VU3&tRP`*K2z5j!jj+T{FhGZ?peKI9(UazzL(B5jt2=Hy_UfrQwJ^Z*YX;Dhd9pC9$aUbrsj@d5Leeo'
    b'!>bbq2NFb+SMUdFxlqJH23(;GA(Q6cXTnSo-Dn8Ri;8PVCVsBU%Kt^?Xwg)&O>uYUCLx`?(P;lj?&`>F)<Llalq-*c2F6w|UN8-enUb+&+~P?%?Gs8}s|R?y'
    b'#5Z@XtU^Tad=borWZ&cG@2ZB|(NnKnDUCo$`c}-PulR169fHqicj>FuWRH7bHGOj-09JWQ(O8bI?!e+SQ(@M_IAJ`7o3z|v32IQ3q0$OCmKpe!m*kI2$c_O0'
    b'*qXr<UW3YWG8=Jlf0Ne^fSKvaY5wU?MSU#Z-`6?<mpYAck<IGb@;cBijWnM44Vmm8a;V3!Sq^G>0gl*zXLcq^(wp$Fanj@sO%ZNJ!CT9!kqVDR5^|v9QzcW!'
    b'ux}*qxk$Ys<+7QQ%_zGJ6F>1${6S;t?3g2QxEkZqK(@r|kawuV&p*jN<AspZS$%fIe-!N-L)6*Q34HNTp#89Xgb1nGo`d8Qw<ZVtWGz~CX4Mq=W=WJ7$$ke<'
    b'H2~eEHK9H$(eE*{5g`h)Zj!_zr4EoO-;3`Q1-2my=$r~{kg{+kHja8r{6@`bdsQLWsOzCiDCLh;DbX1nB}kFDCT@<~1EL-b5$(Dah-0OZl>rK;#`xTl^spVf'
    b'n0$ic8nM>|mDx}s+d5BhO`ES^u9*?g5z7EnW9J5N{+fng8{z926LcoG+uyPbvYwEWNtO0|@eF^P9;m+#4);D<_H0Qdp9MXRXdR*6+|;&*uYRWu<LihFS14VC'
    b'8c$Z=VkNub($owlm{L%*kkbVr3c{-kgAsoMvxu4Mu$4*rDpzIky2TwUib2i$$hnq%TIxfJP)?1imT0o56m3&nM-QuU{T?d6uhTRCxj=u)8+tQ#ti!C;w7_2%'
    b'(!tJ^#`pf<+?`|z51qOe*xw)&c7gV!hfWK{NX_}S26|8$1*WYs9hhILBy>Ljgj9hifoy|BQcjHGL3qkS7C7(@dA8*%{I}oO<|FE>g|s=_FO&`LiVJ;xP4`qV'
    b'6tb2C)DAQ<2&^0iyjTKZUK6;{&H^#Mze}dASteh@NH6&|oQ@O*hOgJAWXqc7wzSb^Hqyw~1AwnBNQnl#!F7&aKYX$aY>PWZl@p4*|Jx|U)_?h5JHdR@25Jb!'
    b'z{(8kc;pVLw=-PMi~^qDw8SZkQ=OX-!zatN{n$pwY0>55<_fZxtXJ?$u(#frrAXu~X#@F#RxOeKYKX-^KU{Q+6!wGAH=n`tw%G9G3#CPg?T2?@dO6>$)HRH!'
    b'Co#?$r0<QN1Sv2h{N>20i+rHm-5~DLp+}U*6rt7eH>|H5A34k;B(}h;-oiMNY_oh6VrQg_qlN;<Q|aGwqBG`wdZ6#<X96@i(;;EErqeM0`&o>$@g#m2nW1_7'
    b'UuSMYyQJ;Xp%{&cyd&{P7keN(y=3aSm;l-urUIO!_QbyxmjXl7O>xCHFXK;?e@^g+Z%}GQd+|7YEM-Jw^<p1FSinZWzAUHvmNR8MY6_;$GThZlOw+)o<HCZF'
    b'Ox{Why&rVbfJ#$~CYs4oyeDc{cG2G6Mh9#RP}>ytM~X_bR5O<Be*H$7lhW9$b4loAi)?$tYbU)RjNMnT8d@~gXP8k_<(GVxZ<y0?L6qPF3inRol-oa#^6OOk'
    b'5uLw9n%!I*K_Y_jCT;^2Km7wj5(mRbSaFi@V}QvT9jD>=$MYrO^P&evw^cfpwG>-?8F|0r3E*)cj2iAYBR`><Bk`G4vJDlp?XXF!^<)3Q9ca{|I+8t3tWg1W'
    b'ZAvTzLGKyxs$-XV*OPy<GJqL9kQ`28=qHw7rG>i_3H_x*D3&Lu)?me%q<E~Y(9Bl|)%)s<a4#174$Y3lS~1QD2(-`B;OlFIZXNb+PH8;N^EDdH2Y&D0E9Efu'
    b'c#hUt%ft_f-0?IbTH(dP{GZ^twzwPY7iUT(rS|J>8i5Q7^?-E!#R^CCfCUZD<5U5~@nT(M=Zu&2vJaB4jDtHT?HDY%NQ1}!sWI?pd7}>RsWh6J$X}wS-iTs{'
    b';#Vsn1(D7~j-@)WDQe6r50m=14L$q_ma)aBz)R8&+<j|!RndpRBE~@;fJ{`OWaovgbHhWMu?~3L(c03craXMw+7~Ie+CYw*%=)xQV^U`3fR84D=)y?2Aju$e'
    b'?I3}McWHcboMXFG`Np72W#qNKLLk$WRSsEIZMuz!*atNpDT&$S238`-tajUrsY1Th;~_)xpdO5c?!R?e6$K6?6#<0oh0w2xwl4228=GoB3-ProGCpZUXRfIj'
    b'B{4ePPFxX-DHA<LW0*W0&!i;|{CCInGy-HAUh;dSB;ba%oWj>6zqSWQALEnIabSXJUpNEu+9XLM-l$W=5yUPPS$$-G9`yT<3To35^l9r<sg^+0@lQuiL8AQr'
    b'%fjCy^~fW=5=vfrZylR<RW@2~%gTEpI`lyiX6{mUc8Z=p1eoSPm5lB-$}Up{Eb=Xuto*PVxMr!4UWrP-+SRf8O!o?V@yt>D#v$HW1DI9o7#4NVudydC?u;^='
    b'jR4wQo+gXHDkljK-N`K*1}J5Z<TcyQhQJ(#rb9F23v2DUwk58hH_d)ioorqD6EzYFAJqoIFq6?9$#{Q+P_5O}Itd=$+F+Sqw`>tY>$T#M3-naLxzwleE}*AP'
    b'gl~)~lz=NN)A7tXj}tLlI11}P^>qh$o6c10)T!}8mGT#AGoZWy#|8rg!r;C1A1xwLu3^u$SRrqfrq7~EK<@N0J5_BhGNWk##0_xFuD-X56QCS;(PA;#fIA;C'
    b'xhB`jt^95SCfyD1()4-57NmM;j8-zxD|^Iwnjd5UcuD$NIwTv=%YV@&xW6}vFXdn3P2?P{jyyn?Ccnw(ffXHwupmQYS3fn9!EZ;D+&bI;QNNYi)Vk=rJWm*='
    b'>Os(22N3<{U{jSR#Jdl|snJAl>3$s5(-tVs`YNI|ORa#!@*ypIyWTC|ykW}&u3crAfAZgd-_r5ti7}L!kjnOW$-`Ky7A0<Bw|0;Kp-<8GOS!2kj)2UM8J^Y*'
    b'0dPH3AgLvTEeiwo7Ti;=b-4*^O2#^Pf_yDMN%#_DV>wJ(XViKNBUWif1kLAy2$TdPtl)|QR(8SloR8G`^Qk^oekdVU79*B<7a}o+!=AMJtfv@y5{sgRfeiSC'
    b'94#F$<*MHBgg<<{v1{R=r=djW)(a$pig|n=t2Y3c{TfGr(E0#m?pXk)`Rs;5#wCL9un`_^!$fn=w0b<ux`ocR#+oGjHX^_hFl89K+7U^xR$I2eHry3XdMzNn'
    b'COs+O^XQEbVAEkK5P)}4zHA3aITWSxo24)4IX|V`CAb~aLWG<XcH(WLX^?gifu{E<gq1Y7h9xxdOmTUK|C-u78p=Y{<@%_PjAUnMh#hA?nb4^n2xHlK4zkyX'
    b'Tk|(d%ZnB~gMRn3C>;iHMium-DG#nGpr8q`FeRNUoj%gK=#ihud=*r86ys;48>vz5%W_XBArq_y`hK(%*Yw|&juQ>P5ngs{{rD*SeO~KFz5IdlUNtR}L;n(f'
    b'drN1!ssJCZ%O`7yY>PXGzl$mg>$<YRXk%AwOB78B{4i{8*IM@p+}4K!6N5hA^ZiT~EotNyg-CAe1Fms^6gfTdy9Sp=&L84{b6ut_7S!!*1_PwxLKy?Uv{6t('
    b'N!6(}8W!|8m>}IZ*Idv{2VD@3kku({M>_-4TW6I4NtIr&De2)}nxs2)_@t#?o3{sA#d|kS;f<@c2pYSWnqtMamjmPTk$(f~##9|%YpF^k%?31J78T7IiIlZ2'
    b'uj3kKVu++28qP#|%jGP=R=yv7aD=Q#Rn*}x6?)~KSTry)0glUM$O&i|=ukEyRu`{o_@?fv3(lHM2>nqd3GKkGyMCs`cy9$oYp(eFBeKTG(7zTUWY*!$#cd7<'
    b'-gz&t#bAp<m|Efh9UBTTh4S~CsW-aiMhal~#L8xHSlBoYrF(gtJ|@uJaWo%iWQA2j8~m$o0M?_mT|-W+kvvSDSng(mcd9=o;7KWx_Y^e(6C|SK73>khs8_DW'
    b'zQnK3#^Vq^*Ddvt&Kq&3|7k{oU#`v4DFtaQ|Em_YIQpmdgd?{iCq-3IoCq6Dhm!m?`I{zgCPdCV9ieCRS4+pAHJc>f9gzE9I0U~#p@?+f?O@a<Rrk7=z|$R;'
    b'mNF)I!nfp-&TzqC(3VIS!8?bFhPjgL8NN>;Y~X055#SK=&{uJ9{sq~NBt#jB#e(y#chvgcEV23@#O$lV*kmoT30$>OW@iG5R8k6ZVt*$YGHT}lt#Z1`hN$&Y'
    b'+#<Q#xiOl`$Ol%Hm=X(K!*$;<yn^_<nH<m9EN5?q=S~R1wcP94!KX~0LeW(MtJHW+P4I6T?fknS;5Q)&Oh!cnlfXOd#?*=pRT5&HjOq1XegQClvhZnj%q|Ch'
    b'blGUb!XBJ)77&&5%ePVO9oQ@x!EUKW_6LrCJI_X6HOyGXh3?kz8LsYQqtm*FHlK#W3ZQ0M9<?8NuHY70r?G!9`?Wb$FP7~G87n;RW|~G%;lX6{z(rY6J6oRi'
    b'v-*hlwck;mc=I0aeyyRG!^&50bExT^e!tRqK}*F_f|*@E+5{JYiUoaJyrHeR95by&2;jB|#iRG0OMN6~mDbo-KNBeIPku&d4F(ik(;aJ=A}sBj-p}~VOQDbl'
    b'J8wX7mOn9OOk0=+DR_~{5ZvfiE1i%>Xn3@T5c6KYZ<R4jmS_P`#K4cY5QztD27%j`@FSy&ErCZ;xGb=7?9EPXQv-Hg9tOi6H*8yu;a}Hq#Q%Hvc`#Q96YuPT'
    b'!BjFB>*`;;>s(;|TZw^Pgc*^cu}tzt10H=kwq<>;V4}xih#6o|l$Y+Q8)RruVeF$LNh?aL_X%3bnrs|0DppBS;$L<N2ll<7IC2A%WZi>i^?lBWu*K9t*121I'
    b'M~b2A_~%<CDFThEpbiDMzmq2uVkY_O0_16%U*1-FnyJKjsd&`*Mwg9pX+JDj4&Q$c7KQzjv}-+!?B)}#ctHXYLwT3Ipl)W?i2KFeF~XeW<zs*!A|7kyn~TG|'
    b'4m(C)`45?H$@!L`*{Or;oONdPi+bqtHVav)yxWAb!|v2rIQWWEtCK|O?JdgH71nEbHhvR%bRt~*fByI~R|qqmwI~FbpU0x1(erBrwNF?si>O}%;kwn)DWPWn'
    b'px-UBdm}zJ9qHo!2CX?)@AYEPMM^U?Tg!6zx-NTAnCPdR(M^&<`QITJ$1yA+&j0qazhY}5BXMM2i4m<fpvHQ>a@gfbJSHV!R0EvgOn4;w-zWTs`(zvb;<m85'
    b'uS$^``sfj8{h*Znn7=3kBmGZ@^M*^gI1pt0=+(1L8o(*K=^&);8`Wpf-(zOXj9H9;k7lF43Xvke_}&g4c3wEo!Ac1`U_q-eQ?~e9o4;=TC{;U&>V6zU!R54|'
    b'6??%(`lvIf-j44>|H;;Yfdi+OMxIb{L`K7hx&Jm!qL2ZvFYu@wi=uN%oYJ@8$lzT{&gj8F)}PL#fh^56HxR0H!HV6!8PE``Q8s<$4{W67{?oQt7`!Hada9@z'
    b'9upCVjz25hTsormmt9`{&VW76`k#s!O^XYk8>E_xVU%^nrn$x11G_tm{yi)%aj||bTe1nCChGZjX}~YCSRe^EZ!$Krol;mXmO0Pq7HHc^UEnYnOKt0j1pd;G'
    b'5q7~abjhlddJ=9l_LPF~{zPN4M2}rpgbVYoi(sgD{*xQQOpLRsaK5Y)r_71JoNE1T=^1=(Y#AH9+VL_Gi?XcWw0ub~mr5#&5ESPL;x=A%n2}g|eDS!LJy6gP'
    b'2NDjn13+<-PT9PEx%fVWAJFOzQnp4YG|EG3SMWqpCUbSa_?$^~zfpk74%F#?dy&`<e#$bxqscuVk9P+WkLq3N)KYFt!e)-I1e0-R^Tit3@s-raW|Ey$w;vu@'
    b'`;Xo~Nsid<3Z5kXmeK!d6Q*=MzZt(!)-zhxATUWOYQ{i}`5_O{+5=Hsb+n7#+&fAa$(YXTb3rv1VjKKTox2uTr5L9-918MT7+lgeP-5-K*Z;NvG8U!I)8JZ;'
    b'Ji(itQba_|Ezcfv+8~>1h+T?p{JbjalJV!58MUxb4`QfWEM(Gohyi5e)-7DPs-~@`lwqE?FsQdn9Cn&Un%**kH71h`6PzicCT0E1Ki3&A%JHS@dcHmuB;eNz'
    b'9o43hDidtJX7oDg#<4?<ZY`C&j-oNI_mc-`ejEN!n<%Av=gETi6wbNDHlH(6`*iFfO&!;d9nN<q20`Xh01<`|$<9Eta}M@{Z+=NbliV&W5>})sPzs6FAiCfs'
    b'$>K=kNqk4k3f~#K>dRtkoMc-76P^WSc#yfYXrZluj?xzi5_XCpbrckiq>P%u$A)TZ>>)b)d;NTRuMJ<_mfG@M3J$(?UTXxR@Ft8`-`<O#(=b>gqCC3F-_$R$'
    b'nKEWlwdL=wE%^<$Y@TAB>0(*2MfTk0n5EHKBwsM`a>u-xG$_Oz3jJFzX$c4TBAwJD&3H(NS2XIsO}H!MgMtPS1e}U)-9D&A;&gAn$pYYfkd52er_U%kG}lbL'
    b'fd}5`JKI*IcpxRTF@5><x3v07ao5xk?a-jN_AxD~(hJH3d7o5YsuCTUPMcYY`Y-Z~`)D~!dIF3jWkAn;we?9WAXDsfSQh6*IkGqK4TY+&5EnJxK2VHbOq+|~'
    b'hbNR(GKh@bK(?goWO8j32}26`QS9I1$T`#Hz)};!xHIBZRYrDG=o(poXfwX>M?BCbhJ$c|KSy_tbKbQ+zr$5e#NsuqUSG9>z~r%GzpO)&lRedHNHA<Wctk@D'
    b'*CN65!i1q<dF!zr=CU09uSM|zHT`ObG(RxHxe4bX>b0^MjDAnDW>xs3Yp;dLrsC1RqF8*;8L#p0UD0qkI5PwO2{(Ale-VgQh!(d)z3b^en8)#t@;tQLVz7X>'
    b'#9K!lfh$x6VRWtp-Yw3D_8c!*0!`)u+R0EyO~kLVYxk<W($y~`xl2Z-!+|#G&Y%aA-s>eqB1!aOD3z3T;0D(U>nIj`r+?~$i^Fqf2_gki|HFJNI7v&1;jX(y'
    b'I0y99mL!*)#-+patf>q=rM$YU>f8^gdo>KUbwB-*=agrnP~p?yTvLa_EKvyFF+bJ7c$%0SY%BREqz2x8!ZebSC%V^(_cwHAkaczD&655z#sicZ{i_EznXq}7'
    b'GQwuF{KU#lY1v;ze<iD4=U4WsyiFp&0aem^a=|8{8jSK)JSR}LSzW2C%<PGv1AP&MejpK$yECUI%!V4#s{lsrp$77LhUIOgPX9URP@bH~`Uc!OHb{9c{}mjM'
    b'!R*ygk7r<e?rP|i^qSTl;$_th>^{BPQ-^+t&#(~ODs4!b+aq#m3S{8Z(WL)s&g97T-b)kNZOM`cn}n&MBw*gwSxtH;-Qf6j6qk`tLaGRaWGdB}Q>2ZdCwRD='
    b'A}4kxTNT{T^+t2f3oTb4I=f97bIOQT6(;VcN|giZbGhHt-+-%C?^f+lcyMvOBvtnScJ0yhr#{FdgBip<cM)rU(NOAyDnF}qoze|z)b~fYGfGw~K_^U~4)`Rl'
    b'!(4lu%Sa$6`pr>bfDlQH&S-Z=FaEt{+R%q|-CsN3vH3hFDF?o)j&MevBln}~x1;{Bn<-TZGj|O&e`T-iN;RQSwK-RoY<jLI_@|+$UH6T}$~LD6GbELO)@HNE'
    b'E`nNSkSBSMomd_N1FcX%Ej+syk|T>8>NRM06bwK6f*)}5;(o2yFR)XYL!u@Fv7WGZjt;~XM<vRO`kCkKj)uBd00q5#T9TDLtP2IgFVn+fnx3~_xk~U`rD#5l'
    b'4Y6<GV14%V(;LX{<lr8WmP+RfbB)8fSULRo3<%l7`NRY4sTv~~ppQ@$17MKgS>6<GHZ?4jc=s0_gX65<bYxIRL>vwAsfcGT8EO^Ff7olQbMI#@)_g{~`z0wV'
    b'tqOj-%T#f`I=ju7O&&w%Ob?T_S;6Z*bdrA4S$8GrfHme)uB<G2s{Zv{0|fuY9j5fNMJYNm(!iWuS4JA7xpa)+Rkd=^?d!)xw+0!rX6Fglz3VD-pE_jQGu}CN'
    b'D*BkkDEL>h2ds`74$K3R7@CI&0~Dn{$7j}nq}{wqKF9}?uysDLaw0e&+<K7U7&5kyFb4Gvr3c6JYxPZuP*=nz?3V#b9apO^wqL<d+&j|Y5QH{_th(T66C16_'
    b'mM=7Xx>0?IItG)}_@P-k_b2e~e&%zw$7`azaauU3x?0FaSv&60vm;3#5WMzBZGo(K5HMKfbstd`QHik^NBzW3?$MrX3Zi$7?*ci?(VV>t{SHW%*Orw&Rqa;)'
    b'()NM~vtvx?=jLPTmIhS>4BD6%XJ8%cY?Vn|_}AeqM&%<EH2gI96+@Wun?k}YwZFJ)q-e3kbL(K(qNAnKM~57iYFJeU|IZgVrFF6)d}fV_zIASN-+0;ou683X'
    b'w|w`v$Q|JJP7nOmIC-q)*4BunTBWK4z}CI;EWE9|5*HHf`jCt&{hZa>w35k&JU8Ivo4oGx^y8e_=Q#c;Dg_Gthkp?~<NTQl`_yS6bwvkTr*}EB+$i_QhhznF'
    b'&FEcD-b!Tc!;)uiFQ?#V;V)WSOsYWI%q;U5c=6}W4U=txeJ_uAo!=x21cqN(=StGLTqaBnw$*wM!f{p-iAeNP@T+n*=e8hUl%}|*!~mX|V>j$L&ag=5*;wvO'
    b'@%^1538kHfJjkUaVe<<bvP#ha+H%c^aPE>uGGgcPp0L+l{7wn47S@l*QK3s>uWogS=RSV%`#%m}+eE!0+wBF;w#m_D1sbLyyClcWUUdtW-ti{DKA$BtRmAyH'
    b'CM1R6KDj{tEEwCqvO)!fPEN=i^QL|FY>J-a!&S%ZhA#?DYe@k<9<fV40^Y}DOUnYAF%1n_2Y21;QUa5ga-@6HKcUtKYA0F=3Ny{*_Te{%$MLrEx9~Ld!$L;?'
    b's=o@cOW7u~u$hgH5~;bLU7ZKMf`ap11+WH-Iu61UMh;)R|G-dl|M6Isv~Q^x6T?yO1lchW8RRA#O01SWuhqNERoIX+QsXo=j9B!89Xj>~aVpNxh{D?=oq;IG'
    b'1?U#eUuM&V(R&7o;za?ol|o(2OuqaJB5wndA_qkHH=_N@05Q8xDr0D^msv@Q0nfBUP60MA3P)V~sSLO$TV?Z9wZX6B)wSz?$=vaDf7ED`{g4trr=y!7*_Pw~'
    b'dL)V2->GAXH&Rnq=1CfjcoaZPvWqRC?~d{UD}6kaR`5fDfW1*Dob*Eqb@?0+4wd3EaGBF5@4^HAz1*d@iF;6jT*W=cI}is?OFduz8p_u(wSl5T!x~dn;>c$W'
    b'NU6#GjllWTQ<#Ns1jgdd*r;_^)hy4%J6mDBgQk+1{*y9Yoe>I2;%P1r#@(Q+_@$OC(^VETB#6mJJRwqj%9XC6ckqhPeUoE<I;y(ylp>Qdks={b+S)_{NE^}H'
    b'vHDiquG`&zs}wnLJhJyc{Q?eHpcsDBiYZ&U1Mj`aNjOY=GB^AH)x@+A&CT5mZcT|5Zm%f0B$aNanrlXsL7@nU%B}msXDb3lDxmTzHRVTev?=`;s688}VDvqc'
    b'?bk`9#Uc&Sr%XFgaS|aVQseM-s<3B^K}4%-67mqt!z^`gj$Xd9S^kkvx&A#vL6>nkwmBJNeZHD`C&#d54(0lM48BcJnQUUIwS~nWzQw;7DJ^%s#bN@-B*L>L'
    b')#whHCGcz5s|EfBBEevYL5RN{wIK4nG&J`|(nlCI_0hZHgw0P5_{+OFrdd^mu#vplf?oW5FZ(QrPdD(CZp4}yoUW!am01&ml8bkQVGCAu!DG7mn?+U~jjX{A'
    b'2@MP71&(v;ChrF;C4l8$M1}d#++ab&l<P>5OR<~i9t`ri!=PEz{%9i>u%2YBul<yG5eX?6iyQ(9EEGk{R)j?biPbbprPyuYhF~Rz-I=1a=7O%;eIIpSyN6P~'
    b'om-&ZK`mfZV89E1I2(|R&~olIF^FDOmh@Ycw`ptBB%D&bXCS&LU7ZQQR}68hv2y}1pk!(7jztIWen7&6BeNCrJ35Pn7*0-7ppY3Wikx%~u$~`u-Mihc|8y{('
    b'^tbZ2r!iI-SCmF%^q=RgDv4JYz?H0Yv}@vWQ^++ffIe+jN}JKtj22aqF(wWNj3uHLt#2-k;1$4~d34{7wVh?OTfgYA7mmKdwqolZsb31>CBQd?tPh3JrN(hv'
    b'Yslwq%q|{HxQSN<hx-+PVBk8gY@6g(igZto!$z}B4e*mXRTjw5+3UXkA^Z9#EV!*co|`a3Nt^w~xL*En+7=dk5My&gzQE+o?Lv<41BU<z0NMDcueYBRVDjZp'
    b'6ldG$_*gR^MjUTOUd%Npa+66)f9wrA*3OkKvaPKOu>DJsS&O6sL5&N%gVi+7$o_3r&g8bq!EChFFE*Iry#2<4iiNuKj_-VKJR79uvzb@Y-liBFV*neQ(Ws5!'
    b'i|^ix*Zc1{Nc;IpXK()`7!Hazd4Iz3e`tgx7fSuX-;nKZYZf{)+hD*t*0v_^q;w012x537Yl!lqCow&)tLq>}801lVkBN2%{lSdAdn`dISaLcsWh({rWw(L}'
    b'j;@2>?3QsdQgkxMY^ucT*)h@}+J|lJu>1Q%gFkY_@xoJ5(U&#;#pvKhQoZv<4_^bd&US1Eo@n%5#cmbT=5?nWoC5DoX;5azTn77^4lhc)Itjr#!B+{@nm&Q*'
    b'PKw;yKS3y+3=j~zb4Ir#WS*kHQF0*b6i;!2d06XVB792o9k!-kpU1GYRhls57&>+ILK!M=uvKGxOFzSkt=7;o)V>;+H(YLfVql>{fW(P}rjO6dptadNZ%!4Q'
    b'_l;AU`VaydS?t8%)dQ**w+!}%KE%K?X6IP%N+DBHayaJsc<7s7rD$yDLm#}pa<sM5xt~t=*!pxv0(G~z%3$1~Ed~yxXJ1{hi1;4)>|8zOn@g|)>M+#_a3`b{'
    b'YJn7<7LcP@nO(Z0WqssG^%4>*31Ovt+U&&L0Y)^&ALfPNb$13+O+K8&gfDO5+DI{lmaPZ;TStm-V7%q2{*E$BYOcmuvqLsDv=?yVyrJ<zFyOWz^?0$&?%!uF'
    b'bZCeM3Ij>V*CkG}lY+t-<fjOc@DUqX+sUOtcug0<oS04vm$}2G3#ws_-<AP%vwUaE^js`oTMA2<GHma1`1$)qZbl>5WjsU&uQvssytQDI7_BGO*S_ZR!^p^^'
    b'QN`E@J78GQ{GKg|k1_;)77E4A+k))MD|EqAe!eop(<?5kt%HH^s*_+V=r?&<$1e?;zDxpl-1p?|GJXCjy|QyFKFo4{NOMl?vYz^4XNL6ZXz<K*KO1Ns99M>j'
    b'EM7`G(yOWf<G3(MZfRDrfqe^S$h-t|dUEm<pmcA6SbdBi`D2m)CQ$V^<yRPIoASXqex*_a8m}6xxb9LR(Q8M;U&jXM=$h9m+l$@aj4c=)06#EMI66AY?<XZ;'
    b'ZbEHws;o_WND?&rb95-yR0r1J^K#q1?UBFrJ?p@?iXBDV+pgLzaV`GVBc@oFChIQ|;TT`UOn4J0()ehpo#OBFntp<n$uHX#@S5esJxA3j1%%R%q=K8vA@qHf'
    b'+g&-rD9GgGes<ePnPk=s_!y7_q8zqg7YgNM-V(3u7F^UUieB!aWm#9&2?EX!N>I4{Wn!<{9Jx!`&1KJt3ZuQ2N)tVH$+Sdki7N^1V^IKqFUf09tE>Xc5LO*+'
    b'iyR)Qj*&F16<Wws0rJEyL$Hx%NBRhF$-*;?1~rw6Ch5lWIX#In+<Jo8^GHTuJ4LU;KlQVOSX8G4cmlSE;|Y|av!2h^x&xA*k%?^sbDv=ZE>Nxwe*@Go=i~cC'
    b'N%Zjc?VnZPIspi$qwz1fu+MU5ToBCyNxtnbC2J3l!p&gk)deA1(YsM&h2^4SPJ2v2v<;1-^%bxf`vF!Xj;~X#$+ZZHP7KFzKmL|Bq4HylkNFn3%eF&RXcl`I'
    b'<vSC7OH!TJ)te38s_dK+Lkp8iM-mDP0UzMy1=&N@dyH!4WfAKlY4qathyQ8MMXmY!0WA|KOY%O29w9bFnVN9jY!1p4M70~VwDZl2Vc8c8Fco#@KPLO+@f`1%'
    b'1gFCi!yQZPh~;r9;odAd7r}H0iS=rj5b7h99pyM5Z^01RQn7|m*y=1_)ySWw`Di-*g2bet$Vq<$*YPjv^e_J`j;tCr=)Icth_@tIdc74Emb>tcQCP6y65T>-'
    b'x1BF67aE4)Y2sUPb_zHNh<EUlXQ7AeViNUG2)%W&2l#3JFIGoffsEF${UdGLxk?6DZRP~acM>+;ADg4x+h!fKrIxS~Si#i*%ot2lX$7`zM_73My5SV%jLcSA'
    b'fjP6?ZAOhYH(l?web5BU1AG1#9PpRLR-1L({^J?%cIJlI+Ob8maLGtF7c`idsO>$=?hizenDVvP6m=ZjEuDOp05YlLE}^OZlLkJ#+DrkqI0lJ9-M?^(bwBG7'
    b'z+jSvrmtdkB;ZRkyKMt?&MR2d7DGlir=ppo^hV--*svGEY6TtJW-kN3%Q}FJ{scy`f#{ZjPVDD4)u{;*yb&!rY<;9i*rQd!zEwPbq32cEOUdgIFjXL^_+Q7}'
    b'1N;R3&_dH)Al;6eRjGOCNp7YCYm)_bg=gCdkePl<Pht?P7I|i9KRKlQER{^TXHRoP*7}3!8c#&?qS$@7=L8qa_rkiTw+QBS#|v90XuKxJ06welmmuYo#KG_-'
    b'cqnM2(7Y>)N*D)j62}OPf}B6h|MYB3ygA6oSZHz=+bKE?STt2rMveL)4#tovyoc4y>&>tqd31}3jLO@|=)ghW(v#|drw$2vhPjc8Mp0HsOi#1m)_l|L&D8|@'
    b'V|<xn@hoCP9PZ;!x`d}R(wTLySS^a$`?1s@2J?7>Gy$c;j<3-+rz3*bnr`Wf7t>B=)vLw6hDY67Bd^=_;Avh$FY|f`EF*zL$nR3v58Keet#yB<ck=1uyw9<g'
    b'2sSAn#>o9cM)EOdm~Ur!WUy9K^3as7_W~fXZa2n7mFXanRdcKri&ti__H$~esI1ifLSkyu!%2hUR^Z7>NGM6&t3kvA3|GL3nGcsV&CVqE*(gk96_idEOmTLc'
    b'Ngb6HC+v26*uU5n&3*`&Bp4GD{63cC#GUMZ!94urgt7!OU4#!jY&Jh(!AJ<tnsujGegU$%o4g9lnRApjJaVZ-8cFDEzSNU7emQe+P-}4aKORNh8dK`)f?Lf8'
    b'#;8^zLxm`ff3i=VA4*=*L*9Ou(u~iR^yEJ%P>^irrp@Mgfz4^TR77l<^M<uU#&!A5&lu^Vz^LRIqz@z@-}F@4jHELCO?lQaPEy{WIl)k`$iKO@sbWz>QFgle'
    b'HU$sHy1bJqnT6c(_fC-eF5->yhkFDL!P@y`7#@tN2?aR3bbT?!gu2=q519>{1{G3t?Yi$iF^=~jjCMJP2(I}4n*-P$VDnbJIoHIGNA&TZJ^WTxpV<ET3A{4l'
    b'2#Tw@X_E@>;Wz<Gt0kNll!J;>3+A5T>9xRlym$pcUwA<>F8tT0E8GKK&pi*L5n(`EOc`SlehJgMCLN?{D)oBb^vI@5XV(jw6N6VEc+_gVD=vi+j%a^)L3m`s'
    b'p1Cz=ajgXD_0oIL?}~`u^;eBxXYp8#GDU~pXqv^&eLYUS3o@}q<0it-G~$&#-Q2fgSp~7KtY<rul4<Q}ZN8Y6ihfxkwb6AvDk_e}_Jxrlk#{XFVA;<5oMXPq'
    b'GFk6j3yJEmDh?6W(vU2-O3;cIX_zd2QsG5E7gKd2O=<^RrMKwU>UH?WJ*A3FQ#=WR(2`k3Obd{^h662E)8b1A*+asBqXE)Ljb%CrRl`F<3%Uxf8#P$R3$=o!'
    b'pyu1uW##BgKq^+*{R~Uxh&oN*XxYr8eatf-BTf(pBTT-c)ET~P2_s|I7BAl7_&-ftI_fulsc07SjPeO3aJZw}61RG(_rREiu?5_!WJSWjJcdO|4PaYCgDZ=z'
    b'k==~9zjrSD@c53T3I2HsIK65f0gGS&&r-l064F*u5Un)sgn)jKnDd);!k3=7$&cWa8m73AS{gRcI7UMG{BBw7QYXdT*lfmsy_vDRG*DR&o-)GF<MomL$&VQv'
    b'7buUBRA@3_waa>D_JS+}W2bbVg-xm%OY*XEa@`mm%Jxrv!!&t;A`fYtCBq=<#P*j!qu+~VoNnP9Jv}m(?-6%s2eI0fm42NQHE$U`_ZYlC$_yy>CRw*^`xH8#'
    b'9(*czI9}T2e}ECx5mI4Ol~$!0#3xTO8iU`7!Lcm?UD>VCF9c;=KBiw>#Z?aoq5GTY@I=BB+tr6>HMv*wB1AAp05A<9$b)qfuZHS5@ohi=3WrZjH_Th}|CV_)'
    b'v4p3cvoP0;mhh+j(qN?2iK;aue_T_HDBE9(vddgMOkz*eQn0e=_F*aDq6#i}$|S=zOnk66n|BOuuE0$hK{@ULC3up%@pWcW$Pw~)Gz+om($7PYIFI_rd`OZK'
    b'YvF<6y{faqY0-1Yz>=Xd<~#&94|)eZ^^y3jO(k+wnk_@{IUt2;o|ib)#-(H@jp8_lcgXjaQjf8a;K&U!<S#DV4nW@P?wuqo2`Xm;Jl(Ie@|Ozf`xtDD@RjmU'
    b'DMbp$jSI+DjN<9fC(HbwP4z}Y%a(%?7Aw0a){yPFP^KOE!DB0-vLE02iyOecESGMRQ_Ke^<u)z0r>v%lum!_SRM<Z2Sjq1CKoE4q?dlRrZhICHrsOLTQ_y1f'
    b'b+j}GGa2+)>#2C;PN@@=o}4jC?^v@1o9o>|5|aWBsQoVJQ`Z<B`li$y`M64q{VrAhNL*~jTocx92kZVQb(GU}*Hp~r<?OYmn}Y9JhPD>z*$tXG?E$-hgZc9}'
    b'%VmGi+cEbsvz$sUgMq25ms*q}=;-Us<sgT+=pc&=xRIK5ducqLjz@DK6~f802^1d+Y-b&de?FiZ$D$+VLjpUHw4mxd)pD*Oo3`$3EG+lp`kZzcQi59@@6#Cn'
    b'QjXMw+y&7_p))~G%QoG_3ODFS)I{OCzuruA6w9wFlPF+2pRU$3hYgX9^zUg!xzi*4QaDsysl{`+{cNS0p!a%E-vX^jfx!*-&{zsJ6P49-TSjh&OPAPpkHJnh'
    b'1#VB{4aNi!legKv({J<v+M1$*NnxM{bZZF7RsByTlWIJSev(T!<RP@e7QD)PM$7P$08zVqimb5`?RKaN`;DMw)k%`F^k?O;5w=uADSGYHuEVDkZ{ipA8+c-)'
    b'A`wEY4%G&top|~wiS{$Sx7p;=qKs1BQ7FTiZ9WuFzp1Cvg8{W6dIpw%f>zq$3+6oga*XXtHj3uNVr|*{KvSe(zTZ@RfMDwL$-k}JZsZ5d3G8y!X+h}p<JWDI'
    b'F<@e1FuAkMaa>S_PQ4ullQd=ynYeW6{ejc5o9)o6v8Lz=KzY?+xWoHFl!Kbq2@Q1!A^gru%d*{EtgnDaQ6-!#6b?y|VZMc8QUmH-O*ZraO9BI~7<rrFe1?u8'
    b'qwM%F?hFVO@F%X2Q{f+%gI)-jADH=fz1kHW!V|mRp?J_ID3gy*dNyiygzu`41Ksce0FOMoxm^S&#!gFhJQA1GrBIU;p=oEFFBGBq6H)@SQq$BA9+d{Y^>P+='
    b'Q@oa?)(_bJQ}}5Z4&&eR`3QGSOdu~=M&JYAN|&g6e3QPS$zb2}vsm<SRS$DhrD6H0d#zciwzdjC#PW{9H?wrZM9C4(FdH8!FlT=4{Q4Ey))nPlUf$VUXyB(z'
    b'gGT6BQe^!*8~<QTn=Y5!_1Zh8RYk-LbRg^W2M5j)n`0&y>uiQ1KTY+w6i~=F%AxGP7?mJOte^lqBkSHjv5f%$IV?Y@7tam!#sJlINum6Ny;ty@`i^?G9%CYo'
    b'wWd9m5#<pN780+7G!V64ZWf*UDh8xcAWd^+A}5Ks7s3sb=R*-847oXqGnXtZ&z%Y#9KpddNrA9f`p`-Fe0-wc92KGe33DuNEh(e{u7~8pA!VCQ##Kn$l;6y0'
    b'HQrYxpQAwb+I9EfgFC{yRjv}jW|<TR7|AHQDR)Z3>%&YuTLc*4_w2L}-g)A=$9l%&Kmma*y;2LmM0@PV&<iDZ>-Pp$m2UkJXalOiK(>A%z;ODNUmAYmF9T}3'
    b'xClQhlVN-A@+a81Oew)LW5Hj-Cc*<74Kr2}d_d*tGnB=W*2=U_xxlzpCi=@mD|rC<b#AMB4v@mT@9FuX+(&;D#&Ib->{kgFMxd4j({eXmDO-mBxiDlNU>9~F'
    b'c-*f;K)GZQw>l%iFzY&1Uv<a^!-LwO#R@XLs*rZ!x*tNR!<l2p5QPYQ_qS`iK9VN4$I6j$XRMxN&?EQnp?`W>u%-`3;_&!WyDgQwg!(Hrs{`hJOo{?*b-zcW'
    b'^GU#c84~U#2+eILCc-wiH+G8_92LwQ2jdAFwssl*2=hZOw49G44dJbJpw==0oM$87c`~&8f4bF_%!SwgBRTH`2^krWUp>j1O?2aGHw*<zD1nV0a~`xDpj;e*'
    b'b|aw%K`WE~L#Vt>=DUm?5LfSn&3->XNggYx8<)>&G{tp!_UW=+-0YjVpN9Cc(<e|N{3sTieCa4DG4LgymHT%7)xh3jVZox!*tzpv(ES-;Gg$q~wpGY3uHqH('
    b'iXO_It8K{*;yGzW-^o`5Bm*fo_Lw`O$EEqPSQMTRuXeK%zavx|`49K4X6XZ`D5v{dBjj3Dxi*jUpijIQvPdKidGVNKyuB;k>H*tA4s7imXKr`6^N8lm{L+bR'
    b'K3&ZC?1@SG4i>x8qbB!WhZ1;?JibfOVywKZsZ#TITr;#2-IdP(1z;$2!XnY+nCt^O?><^3K2fh@zG(#0!zAGvYW#IgLINjIt<v_#Wb#^eBPN&qai}C9`J`->'
    b'LuzP_Y-IE(XwcpbNit56f+QFFgMY^4W{}!PvhQd8&<A`0;DCb8efKA{QX(wpL5hTFTX*_itOvnCrX;%?DgIf&$*|-|WzxQ9LsNM?>sl2}z#HKi;A+f;sO+N5'
    b'no9#~kdMI8%Y6Pz8&?W6gxzl=_7xYE8`$$n4-1d5sK=@+ir0eL@}8Kne|22+oCPfLF>d$9aTjxCBtgK9Vi~WU;w6LU#hEBX6v}!zC4Q}G&DUm46w1ckEjr*o'
    b'EhiFhmbZglKt)}#<M}3Z?ZL-CP`T*Rjj;=ZDOKd}gRR0CT6z8Z+$V;yxh)IB4Jru7b}{>b1Tf$9g6A%b@WG5(Z5!|+wM|}RmqjFDY_eQ<2rF19t+6@Ubonrk'
    b'GM&m-J+?X4(K-56541D@eC@W4C$D22PV;V$9FAar+-7nE=8)bBV-1^;f4sov!HlNC398zQ$WT&~dc~IO5Nz;?R(vugWMAf8WgThx7*r6cg0B*HsQq-%)C}rm'
    b'?4qB9dPTcH@6EE{c(=<x(RYR|!KR`#!1IMDX%9xa>V2f|6i+>eM5^L_^M;8D6|@mkCM|BqW_vluynfmzNv&Nfz?gJuy#<>BwOt+86%4wQQ;q1dvQ#*_g{Fgv'
    b'9)I?NNeJqtLQG0P9t}C9Zk5JC{*}PW^(2SYlQoZ=J^7t%%>#QqI7wXL2uF8DZ7_x?o8HnxODmmUw2_NSfGMo38-PL#*J*Yaa_g$}a5J958kLSqbCoVE38kHL'
    b'R&j48kg}cP07|;osV|dicxt7WQts1p9YChocM)(vE2Cl_Oo)aA^cA-BWNZbSSEE=rbT68*B<Hn@Z@x?o!M)T}!H~6Gdz5)oZs>EOm8ZH23UD<7{)(IQtyG1r'
    b'>NL|8-9O{Rlz#-~`H24wUf|j-7)8(d>pyX*YVz=dzsU!QqA^NR^v&dMq>s!~juWOEZrVU_1ci4}s?jVfzp^(8Qm^SIHE7c)=EieNCP|b^$DKIr6yDt$w&47K'
    b'cmn{vH!13<j}o8r-_D;!rE7AWI}{mD&3xHHn}14DgpYiF%yJ@8f?q$Qd-~c!<o*K$u;RW?cS?R=uo@NOHdMLPC+PQma(ab#&v93wmT+vrCbVD3!_4}oa+?JE'
    b'h~mh}>9}KNvy#sPK<(Py)>rK-)^E*LyeNtMSO4|7ol(q?D49w;-6w~1SeGBlGiCT{K8mD#@HCU#Fae(RJ08d11yEf_dQ|S{*hAloT%ja<_rt!~f`ndFg|Im}'
    b't>tM7>yEdyL@cV=ZzRg<BEO8LG&guj%d`2%f2Xc%E#^jcb{>b+RxWt`>gpg}uD31-J#xMst?5_*&hmVa<I5hu&47AY)kE>ZSh@B<$qntdT1Ji(bHQ%4Gx9RA'
    b'^mletT12f~$VW^PsV~h;zdpwe6geX2-5I~QQdXidv2Qa72CxUBpe3Vc%V%FF^1Oh2Gys0dhBaq3mpmbobKysQ|5$?kO(B-D>4eJ(Y)K76xoYx7B4Z~L_AsYR'
    b'wKNE%2Y#f=56<yZUB8&esq+F>{uF>;KQu3>(I`@q!X}**NCeGWLR)OM-VaL?`hkgL1&DoV3F9c^ZrG~No@uzRCI}nS*OjDy!9^RKJ7PaEr9=29E!y$rF;q74'
    b'9dn4<8>P%Jsz0Vj|L0GC7Ws;zYxW$^69ltR)n71)T1};!GEj-sT)64RAG_Jx!HJKoL`oZM?Y1aCrSUEg3K&ATpImM>%d!!2^m<5o!e6bOjSu|G%EWD(XY1f}'
    b'slh=#@!Ov$SB7k5psk&w9z(nJ4)opl<CnU|%x2~5`FL`wcu=ADGZ<;~kvOc;Z1C%X6-7uOI?#*<f{*Z{+Jlacbeijb>u8V^wCgvD{|*iRp+Fj^k(y#MKP5N)'
    b'HoMrDV?~}Y&|EVU_6dCfklZatuQ>a38>Nc%5t)($w^narx9!Sa-Shr(L%Ga$#y`Ix)Bjt_ego0@s`pTy?7V;nBYoknPhk`&hVomGEQ{}D9}Wmss!X?{W>v+`'
    b'P&q@zmLI=)Xm9!&^x4Ngn734;7ww>-jMwD3Ax4-;fVq9YB>ef#@g-h5thmtqi;fA^M9(!B2b!3~PspfLmUsVFL;SR-+Q2l()EE_*1e$-O!my<w<DY>7##X?m'
    b'cVzkCc>(fG?p_R00p<8#rZ5Qs4)6(MDYb-c@FyWClA~moVqPH>%S&);Rwe^>D<?^Q`sMF93n2w#KMs}Ls2oyM{7WD7&w(`u;NItO7;RV&?|o>_;(};@xo7r<'
    b'cdvTfy&B?f0q38O)s0;6PA|l2v@H~bSG+351M-Vys`7OLY=_3cV`yi;Q7W4Z1wJwNef1?OxIzP+F15ZNjpo<^O_j;%6oj<EFMo`rj3e!RuX@JR%39XuE}$(1'
    b'hPgaDFqrhfnq&G@5QU~OXsVz1m1g}42pm%zLYk~jEL@l37{6N-7pwC^axX;4Um<LEI1(1!`8wjf>n+h(+L~H;Z*^c!-gQZGnGJhx6l1Nn(DR|vAR6BSDrq1s'
    b')p`Isaizv{t0?*G{n^KC(L-!)z;^Q`7yoIYn$ccw<D)&z6?iW#I8$j)ID5*~6wEf4j#&ZVBCR1siTX(j*DIaZ{=}oeBif4geC@X0{Q9HF6CPObBqt$ugk<p0'
    b'QlDD{?)lA=v)4Ha4U5f6!}DOn5?h^+t?5CESNXb`#szhb2Fddi9Ka%v{L7zMgJ8D3Y!HKb_ozoh7<BA#o<k$at#;mEQ>Ch^-n>&V{)SV9)g=M};|O|ewo|x;'
    b'Z*L50bB5cugp_;@auatvA(VUiWBCRiGodfpx7mK1eY^cp6>H=zj57`jOR_p*s#0-)z@p^+9=gMPt3c21ri%2HtLA-<ow5lfI9Xt*)0ymuNgqs`Db`^mo;M4+'
    b's5;i_>5o-Wrc5kU(;?*^3h$m}ubFWg*|mdiv)aXFJCt_IkE;@2|Dp=P_ULWlt1HkdftLo1XJ*SbP6~B~&NNHuVdp;0+xMdT#vM<cbzNR`ui1Dm8tK|U7uRV%'
    b'o=pCmz1B9j&{?#^0_Q{-c)0yvah^LYv69HDEvMO8M@AbWBARF~zG1i+Dm2^d4BqZ8NzR{5PHvN2=~-I`S8C95IE982K94DAM0p2-_qAo-C%hV_(;`aa0Z;gn'
    b'G)qff6uuJy=ql?@EhHgOf)ruQ2wTh2LJ_)>rM?p4oiQaAhTw~>pO?-shlRpikw2@6w13a%%lYs61ro`aBr^F#(<=h&XAlV?d%^vPdQjg_N-c9O3+(YwIk_ye'
    b'onP7|T-v=bI)x;enaWca7WV@AIG<0DW+QIeH{CV2pHL*fgFKE?YG{PBuBU?U>@6x_=7$5$uNfE@UKVD`Qm~*(yr5<{aFeql5lviB74LDPTM-9SzmI+1Qwz5='
    b'^97i6a=7J|`Y2AOj3%PnA+(GD2!aWR)UG|p0$v3?`$aiDRrY|o6$u=%D@Zkg34dS#`-q`WXKE)HG(@dyd*O^@|7&l$=k^70K`ShnrNkYFs7l(0X8ah=CAdjL'
    b'Eaf<8^e@b)K03T~k~=naPaa$BrK(4OPtH~ifNkBm1yVRsbJzIKJI7B$+8fhUN(2?0GlB7LV0!+UG3>=}s~dvLNL>xVqdf(0>J*C9#ylO&v6;a}9$Y#PSNBG`'
    b'-u*7#_n9j81ZE;e#P;zb1RQN6a<-ZSB}|_{e9(D-@A0GDZ!VY}x&fWrg+@RBPcIFiuyq9i@5>xiVp5QUa!x-p>$6OthW{ZLjjmh36d6A>A?aVwT+D{sO(sbK'
    b'kqKZo&%W!H!~D67Ru*CibX-;>it88%`iz9zqiu)6k^z2V&bzvnf{ftVMOV@=)+?T`xLOZ>ZaVu^mL3bH*kLH=tEyhYpaSSI6|je2p(5F%XHQDh&AmQ+c;^U('
    b'%g-0Kg-$>_-i?~}5)8&HmI68K=~W$BizDu$j6E5~k92XJG9^SfPm?wD7+f3*j{PJaX!t^`$o_Fs&CEoktVr8)!sQiamreYbV%wp;H$(_~KP<8Cq~!%uTdn+*'
    b')K7;LBVcw&h(h$4spztFs}908Wa7YU#ZHtZZ_$1O@5j!?;qtDmO?B6jHM{QFGqG&&-`w{{E*z1!l$VaFv0d$}5=`K-BPqTxq$?oLNyQ7bGSTRGy(q%fQ$}*-'
    b'isqOa7>lK3nFKz*?lF4XHWKdsIs;4AY}k+W#xce<U5GD~PKo$yVb@9tL6$qh+|h_%_fD~7Ches0<6vru7?WEUh1HK>orpxTLLTOA8(s@WC@ImC{u~ndJJZ0}'
    b')M8ys6-OFaaa#wY)I~UfMMT@?>x9)$fklR_^T>R>T&{uP_iKSMY3C74(w@y1AB1kp`JOc~q}zstu?XT=a&*a%xkxS1?ToS_HYhTNZ#?CvPJuF5xT>dKXT`Pu'
    b'sV<J_9_svbz)yO24p$20@RyT@r{G{|z&rcc)9KNfr>-^I=$LO=V@4+kte+k}tyZS6#kG_lV+Oxp0f=4-Edg1yW(>by8AcxM=5DWa^)`^_6`d4cX>aA>S9RyS'
    b'Hy+s8jK&rRp~0nQYbM>Q=Flh5jLMCnD7<xT-;^l=gGM(rI1#5juCl{<LNxh;ZT=4v29(4Boj`Gbhg9~PgbrK*E8$+UKR&P-BF_FzvO(=K$TFxXR21r-mV-9>'
    b'(V#uJ8XJr5(r7T5GzqWxUzweBhrex%kHJqMF9={}?5CX;1hO4WLpa=phM)0E_TlB)gw^I~;KXpjMR?hW)CyJuzrfS?eg82$HGqyxWeu0Fd#M=u>|C6WFjoNa'
    b'TiHX=ab|(h#}P`G2#sCpO(ViOezT5qv)=J5YpJiUrx~Xs{1dr%_&^Ed6`KZZWeP5_!rn|d`KO72b5?q3`~_%9_HZ|c42`OPU+fULh2=rZ#Ze@Y?epLG$BmRv'
    b'ySckmB5M%-{o#veaV2{YZ!w5d*fXgU?}T@22H9uu*(EdGKSN;ElY3O$o9(x|&z~kkGd6$@Pmd7O&g9($4;B}yj<3J^6l#CHKS&xlpbz(y+4jgN2!ExNVPONW'
    b'Wm3I>6IkMs^z5Lk7Yv4z4+N^zTVo8C@-}ygZ>1iOa(*gm7BYXnBxOmts>}oN35_^QKo1;fkp!i|G)=|DXv6vF_0$L^oYE~yrd#gj0dL($T}w*ciQ9paTaXS{'
    b'R}Pl0oT9vH-ftW5!IF$XOxs%w!Lo!{JM7;N!(?w`!j7Fo|CI7oOltgmY|sD-7|+qzQ9>y7MM#iMC^Ze9nxXf4bOQyI^KVT0fZhf?)LXH)XnrzcYc5&@2tSH7'
    b'6gk6kjv!ucK`~fVSm75(euj=h8?{@Uzj`akJK^^~*?P(!f2&0ts)iXSM$)Q#)k~R25-aX9)KYr8nWa_%@ko9KmB1|nbUS|Ojt8&kHx6iO-cwZncc;lV>uZW7'
    b'c8PwuB@xuCK1*S5VA+OzNZk`OvWN<ACakD2*`?HpD0B>AUwPgjONMjYK(fcZD<+38#wrOkA|V#y`+7>4x?jMQ=oP&oV9RN^4QzJI74!Rg1;`BF$ih>k#R*He'
    b'pw~!4Irw;PZjx`z7Q^Q`wurtGOI604%3L&}(jD3@1qlM6@=%)`2|LbPrw>+Hoow@$5~SPUdK$`JQkT=*Ix$no37i1T1-`6jX(8Kx*2V}LYqcpY<0tiZDyAmD'
    b'zy-P}8ANPQbS6qpg#44H@X^Ci2^+wN$iW?8Mc)@y?vgTW^XJPK;z1W`frgw2mb=WjSVitjcYvtXgTdzY*y`WO5Eh&ssgfr>bSXA0`>1tgH`DuW_Prv&@?+o|'
    b'vx@*^%C?ojMp<Vl!Qu+bfie*ZVX?3Tv9SaaU7`reSDfd>sld-0a~C@#Ct17&Ti#X+^O`(h1g~*Qv$OTZvgQ~8iRPy=D6^k==RJ{=w1aX}s#9j6`cG@88-nYB'
    b'P@oQletqz<MU1Qb7U%H9RlK67nY5GFQRUYM@jKSu1JaQ=)V$*E6ig<tL3Ex&1tsg`p76&gkhlLRu=vkoXisWs(PGmfTp?*94V3zw48?Kn@!`hY2B`?4cAj1A'
    b'hV>u>22Jjy_sq2Q|FxM%$@Ye793i2%^WS@MJ8XcxQ!drfJzu_l_sTx7(9JULN=OI0BchiT2v&X@DmzdBo7us@j)iEA^g6u`#SQ<+?$$EkX@{oD8LFVEq%xk?'
    b'4r?gK$}_rlyT{d?Sk8#OB#U}M)^8V6L2Q%2h{9mTEVlbAf&~G6?i_@-*sBEeBf-YH<I@17AX*COEdWW?sS^AJJ`hwr=Yt=qgh{ci0SgSXK^epsXd3dBtn!+c'
    b'qpfm))N@;R__3cW$$ni-ofJDLu%yh&JckG*1Kz(aDxHp&@C&yc;`bkF4=@pyJIYqWJ1a#Eq4PAn(sJ;aO+tM8Xzc6Cw*!#2zPLeWHNSmX>uY@wPP3wdpgF@<'
    b'RYK|Ta%8XRbKVD|fx#pITb8a`W&7qu(FvC#l1v?rKF+JU)-gQ3tP#CgNCyxfRv=Ch7~;%CxmY5oBeqV?nQ}l7c#k<Y47_5mm*mlI2)=&ZYRQzdNes353NHJ0'
    b'r<I&aK3@g~8~cwW&moxJDo*v>5~^Jh(E!py|3HT#Y%|P#$`i4(HC*D?wJS}(K`#HYJ*@CyJt$(9EjM`iLZgJX=<(GHFk^#L%zP_~xx&1jUTc0A4Q|Ko8}eJB'
    b'(S9Mg&|GeqmSrZu-*H~O>KT7IqEws#kuBaai#~i<DzFQ@H6IsDz^5fDx6REuyw8$wK&FJ(G<4f~RN|qbe#^q9kXzx2Icp>2nir=MD%?3K=B9538L{gGPQwR^'
    b'gP-br24<!l-@-#pmQ(fKYwDJRT`5nz8IJkwQp%^iPW2<gb#H$r1)ZjO!lyVTn^6VZL%0!&o#P`y3_$PLi5|cPjAzvLuoTNJJN9p}LAfI<c9u&a5BjG*&rE1d'
    b'zb&XL?Li@1!x<tW+UmTN(l(^Kx19}+pU|-XS_926VSJxS`G6<0TqLCSmqYF;wIGTK25n173Nk;5$^>l<Ao3O9AVlv=4Q4fN5Zn<yH>65oXR}<oVH&i~2%lk2'
    b'Y5M)F+;q+?#j|aX3Z^a0oBD_`)yk5deQvamG)dlD%3F|QqC`P*MpySQmC!Ip?ICvU`9%Xs5KgAh+YZgl&kR&!#T05|l-yDiUZVCmmh+)XDW?iwzSAaFQ~6>a'
    b'CwECYJ@U8jDz}6c)-@uHLel(U5(MZ8FsezLC3CR#SKX#ZDHbLx{E7&P%X!CPl2<`xlU?bLMp2ATRSjOes~?=TGTun7_eIN+^`Gzlf61>!EbPAeOY0*=;=2U;'
    b'ks7MX>0eydC;okfvd0;#b=Sr|C0uolc{~xQ@~gq-GL))V-hC+J->K17MlxSh@A~EqGiZhPm&G?fq3ed3fE<9pcC7$UZZ8iP2X+x-k?y7QG3(>SvhaZ}B<t72'
    b'@F`<-_8PePv0<^51#ut3&+=AYzl_fhLF5I60SmL8KU>@v?9g1}0sh@;Z^_&yrC{ZaW5IbH0w}md0C;|V<gPYG%smqRrSqLCjuuWgujIid$o59DVJlM%uauz{'
    b')tV${`z=sGHNnCYGDz_E!!+q!^J#xUu3?4Vro&9d9D>W1Qs~hB9{P@q;TxkCFXibQM?EH+YDw+j5xd(qCctGll?o~oU~cnK1UBH-ohXJM1r-<vyLsf<BHk}g'
    b'(Ga}I0=_Wz7=0a<AkgXPQJR>CxRFF1S@E6Xi@=oR_Ne8opReW5r)nbLFasjyHW|wulpN`e8feoyRW;IVGWia#nXSO!)(<&FPGL^<&MS>2#VsNn*w=Z%C;#!k'
    b'7J`Mmrq-`2!BPj8KAB9*vcOkma_r7a6s5;w?6Ne1{B=^R@|Jjj)yTf%o>9N)2pL5f7so(~pm0L^brO|Va!v>OF1u2^9R#MqzJc>Cp4WpZxT9b>zH>9HZ<6Di'
    b'S{6Fr^ayZLbK_XImKTdbqU|iXp_#Evuq(}hXKqsThg4G&czzFokd+i3>102#S-(nk;P|Mx)jc3JFH!>YGk0xxHq*=+6pT*!p6@l|`U^gzT#Rh4MCBMYaepC;'
    b'|A2SD>G>IiEfgAP{Yc1G;}A@a$Kn#K1W-&hl%BK$sL)lX9r^ZLE_|z=e%NRiSMwDg8hW7s%cu0gxptB!vQPG4`{!wpMW!C^;;D|5->7u5S+(6sQB=)#b!Z>e'
    b'1ErqX%2*(|nm=l1c8&LKlt#6mrz^8a4!hcpJV!#A1cEZRGro8K;3>TT*wDf|)vSJX+gM+8`b~TD$)(R%dBogoOfW|8NA^|Hs~vL6XFMF%EwoC~O3Nqo4nTMy'
    b'&_GCv+-6hQ)FO%!<@=~xD%Hdse{Sb1{LT(!8-^QjKAETji^VT9nN-hT!hR9;eqTSX)Z|vZQVl@oysP$q7UPX;B5Upn=y-{gF4x3u!c$KA7E?S%9_IP^YtlRk'
    b'u(6okj*T3{B=V>Ua8EUzeq__&>(87O%%zGs9uK#^6pOVdQ_H_>t?qwd#ryUZTO{@H6<C~2H2;io*kMoh;}|j3LC7FS1eVgXORo-SCg_;VPBL>3Coa7d<K<3W'
    b'6F+?O>**4e%poJmp485e2qjNw(42@!0nK(1foTTPOOTdUsdMhb=~ESa!O+NqfXP5_jQpQywAaW46+>1)W`3@|f|qV#_YpjW3<NpCYGQJ3gaI|A8z94nI^0w_'
    b'%_p8{1TQE=ew4J|aaUt8>S|r>Rt1fd|JB7`(qL@Fe@~LY{5UG{fmyYT7?wl6o&|LyG$dr!Rb)t;&AzzYdRLF6>6ajRQ4?1+U7>TceqIbx8T!Jl-7hGvFH{Z!'
    b'z0zFaMgS`~w1<%<QV9{*5wX+S5c+OJy-FIo{VGlvY7_OeEpL}Gv=bjn@>J4qs`q@Hij%41z0QF!H0Gt91QL!vy===B@6xIHKxoC^=d;zG^NICbLI-E1GXRHj'
    b'fmLv>(WRevXyw}T9|8-_^e`1ee;e*WhpTmb)S20ibU!e@63a6|Ri%aU&^+%!rw)NmV4#2|mq3>sslF7I#{s!&*s!Z6)P8+u#HjXSLz8d|7@k{--V<1~k7z&U'
    b'YrN1$@s?mNP0*2|K8hxHoP_{tfuCi(BQur{L)5uy|G#gH7GfEn+wHt}fX}TU6V%6$+g*RQrncLHR)1M`{+G`6!ND3;G6zylp#D#4UVGbmrpxzX=1N~T?e%D1'
    b'Hw*aeTBX~$Bb4N6dB<NLsDLt&b0W^%B_r!{So?}rBraef@$nJ<TF?lDOPa2U(tFsguBSp3m+*eu1^98oqCp{LVz>m=a4Cu?l1l79+~&;91UwdERs$RlJJ~LG'
    b'@_M<_7z^y}_q}lWR(E!K2w7@-EXJ-Uj?+|$>yzd0EVl5PHWuM^!SC{r^@Z!+`QRA)fto9wD#biSa!QV}x;y=6V+Jt%_>j2$(1d}v{9<g6HJb)mCrS9y0IZOI'
    b'P?dr0I(`noPBI$g0KQzoUt?o<pl6-!{B^zK2k50O>~pLM2+dTWcm)V8OKFND2Ha<5VN-q&CA!!G$emK~6V#u%cHyYR29BB7dr^+r`aJ^IOdLp7;rD|prY<uP'
    b'RsDkMFs4ckBw2Xckn}qay^pmzbF5$6(9?F+E8F_#jf!uqBiWoBG#b*U9yxF>?>abIznj1=bZj^@JO#WF@P_1^NEI*xei1d}i^;I;#oXazuW8#ijN|4?oIWa7'
    b'|KCDsQ250zUH>fb7T)`fX@>*C7Q~orMfF^#58}b9%ztJFV4^Id`yfu{pF$X|8$**Mmn;jpcNbR*S2e6uv|nB~G2>4Jrn2N)5%h*NNq6DDL@Ew1H0ribK5HEn'
    b'*!VraIDxPH-F{o(x9o8W2l|9VgFDv!e2soWf#wV#{2#wS$cw)CL>TL$r7Y+r+ZwW;^7T)(vSHYtz6HEuT&sXMS)gZx5HR^@x$vEW^@i^^OoC%YQXVbfzb(3W'
    b'4X$MGJd^*Q!Gn>)DENr4ckF<*e=f~LB<y7>kxFkmnO(_ZaAPFmy^JO6N|X#i!7&VTpt9tDhk^|AFtkxwQr<wWj)5cO?LY<GTJPvL3*f9E0l{E*K_?~%kuWAE'
    b'+-NW;Uq5Vd&ZMRrBlwQtrdi8xn{NejD>AbpJ7ETT?$O`+r%U{=<BF^(NF`{9Huk|M|1=<dxfyClm3O>kRIgi1uyGp@^UFLiBaPVs_QMkD6vGqL#}z6w7m+R4'
    b'$a;a1{h$^nK<i+4`OTy#1@Yr<7_XT;Tm}E31iE3NG@4>T@k6N2xYz_F%Oe7eWm(~fz04N3m{{xCawcWCWkHC82;G!G_A8X_0f1d`3t}qj`ozs`ujT_649wCb'
    b'>29#~$@;ieafM%j$#?4Wve5b1`!h-a%|lkYdDCZ8cl)-y{0->Y4J;8p7IBgDL8&zvBwQx07}!`!V@r;D^-j0S`6b4qhZ(e@XSB>20|#JOzl|<xTj{ny>WOpC'
    b'm$$wmrtGCoddc{v@Es&HZ0U!<Vj3xS2Kk`vlHo1_QS6Lb)>u=@a;fElmSv9rD*K2``6_q{+kaQZw!VD%yyC2!z}s3g)v;pLAjSmnC~O<NVA;S76rr2o;fEBQ'
    b'RZ1)ejmqjLKd)Lk&tULjUUDE7N#{nKP(zu8!Jt@UaWPHFnejHfKsoyw%HT;K;;kccZVm!UKn~D;Ky?3(;nU_vqYqz;Sy)s8!tJe>l|?3W5STBcrOrub?-8=l'
    b'YKV?QTKPm8)i@5`!iz_Q00_#z1fGs7aLeb4W39crAs&Lh4F#JH*b=lY;u}}(9f~<KwI#HmBOyZNMnbBi4r6C1W@$!BCN;Z-H4;~&X0UjxMxaTuN+%=pjZSS%'
    b'SkGUvFA#3P^h5>N(?QU53a@1aPhzEWR|n4B#91OO$&EM>XJWU~l9TORnwsuxuwY^r=C*y6Ucj`gkUDVGTCT5%EBnF`IBX>q)rcUuWD~fAR+{0xigb4ih#EY0'
    b'#1@jn)H%YW3MLfx#34Hpu_lD+yyF5mGkb?iOQeV*+rv!DTc~w|MPi^vgSzufJrs;h=6~ueZq<D$y+<TCJGT!f^LSE}+zL9%>n36|%v4&9qM0nPcC&EbA1<6$'
    b'9t4{|JvMCRqZU_~dvy+UEG>9Pz>E4?hbNnFXvHgm4Yf}^&x_Ao>Vhcgp0Hve*KEddbMV|osLMBzg6lcD8QG9iQgF+pY0#0mTF2y?KKsV?3)3e??N`vR9!h*u'
    b'OySnL0Q<x5XcBQ+JWrEWQQ3w0qI$3ryXtd3%a>49$j9g7(cP#y7vbSP(Bn6V9G-7z9iImp9s0%&-Ddou>g<N+m<TeT9n;27xeA)#8*1>~HRR-yRV<*e2tP<3'
    b'9Jn9dKz!wjUyzQh#s2|`7WVNZQNTFn*t<NO)*KJ=2c7P1?qz_L$5yi`HPFvRK!qt>F2K6gz*0WY(qpE8k4aK4$fy^Tz!>b-duNa2rFN(jodGX{<mD}5@#h_0'
    b'0e#J&*z9oZzFn2XXiPocc$^+Ev%RYGVk5EA_Yq8HwDkeD(QEiq9(lxEg)*Wn{XL{^8w|_3z%lm%KO!JZ0&hzdvjr<_T91UK{IH`OI8pEL+X)YUd1Kl|JdQFN'
    b'rgl&dIV+}`acv~$A=JVZlETC8wcNjzx)s>N%}ogdCBJIF+vx3=3Sp%(ltP?XrmiVL`dQGf8bYTt$7~~&ME!LP2fKUh7R~^S{;u(HQeU$>+m}|(z44t4d#wHc'
    b'*+z1Nj1ceryCu^R`qSdD3!Jx6(V9V;hi-J?E2iOi>saMRgSV%dU!B_Rze|(97>C&^0b0T@nN$hKGk~;Ah&5mHC*bRGwLXHMN580V)i2jZC_j%V0+quO0}xMU'
    b'R0bGV(V2nje>m0oVL30#0gxP9OdKl8<=aw`uF`?HV`Xh!MsMZzm|sp%O7!%xCw<F8OivZZyi1qAfdZBSj)@1XwYKE49@}paIPO-+CIQI1z->8Ab~=T*p;=OM'
    b'q0ZZkhY#}Y3eJ2ab(9l0hEv**y3<@?#;Z@BEX9xIb@|B3r807OvbB`@hY)d63}}kZ4qj{h$29=xyF;!uBRo4#r|orh0<B$?r@CZ_u6z}oNdCidZRuz;;#R`P'
    b'ikbumU$@?%t>)+@(Hxx|H+?H=$G8wLs|!TxUk=?Y#FRaFV|V9CXUVx3EP9~a?y*g-xr;}4ejV~h4x5Md3bELz4<H5)c9w4ft2U@<z<S7E4$M5x*i2Jn0$?{Y'
    b's2|)}A?TYXY)DPwmk4c0NL4SIIK`g6e{MLmPCu0?%3Sd4BHKY)eA|pua*ikMDoHgUDP`D<OUdR}%~8ng8xtj87%C48!g0vgQ*`}#Ke;9Oh#XEc*fCv#x2i_6'
    b'R8HBL;>phjOxiNGMSpJ*Bj0ksxL+8NjrAS9WOUo`S<#Zy^Yya52vk;AVN^^QQfR`zgLavodL6iB3QkhfbzD6K)9gTjVvd+M5mbioFVn@Ml~h56FBS)M+pix='
    b'>Da|?;jR3vNe!m}5cAwySG!E9@cBLQkgr0;7wmFMASYv!kb7vP-C`*Kq>(ajdhbv(*RRp@VA@=HgfY5I<Xb;|fq8t&q|7iDjd+vewx5Sa!G@kRgIuBIcYVW1'
    b'0mYPG8S+B(y165)l)~BcemFzI3yoZ{R2PUucfhRe`E+H0C%~3PhFh5W39-@QF1p=iUDRsn4!u!~ov@~k(ofj#N<F%ewUy<0_fIQ`egFNJlYhRtGQ`<sVZw(R'
    b'@(p=-jf>wYKKTGtM=`OeDxA)V#+vT%Q^+<Ie*P2;CM!nUT%=Ac-%DcifzY&HL0r@-K&iPQMY0{i@=Q}EPcIdgcTPn5M?jcdyD5Yk2s^4fL1lTNPuY5AdmD%)'
    b'yBYFY)+1dQC!&Ly*}u0Dh26(h_k0go;WlNC3L^i|bBNSmLaauHc+_jIaw{^nZP+mQF_d#|;2rJ6?JWF?mGJvNe%wMf)uUwccBnIlBmGZ4g82t>-*Wc@O%yv<'
    b'BCq^`yaWG&S-C<Aw*Lex+n0YL)0$cdn_=V}r4(?$2r$_D!-T+Tz?#Danu6XWt(G5rl-PUq>Wl|nML}2vlb^hl6;RE}Py50h3FKfgXrrOV11lQsC)umq7Rw;D'
    b'7-JE}jsZ~oBq&<|#%Ov5UW625-~;luo1`~nAk-NHTi=y{jeU2unuJ6D1wxO{&IyI-1|=S~!1&zDqKn(J9F7paM6&ej;Pxr&W>h4TxOd*&d-zp09*n^)rJ2F2'
    b'Vtm*`^wN<oZN|UQkXae?H`P}@7;InW(eA}5U1rUF&ma-j)7mm(PAzWVr95t;gN)O-Su4!0v=%|szN&{A6FYaytIOxhyZ96I>5?9>kjZlFNKY>|IMAT%4EGB|'
    b'7=$`yc#6Y%%5GxKg?pXPV7R74qDzoY2Ze+gw(Enst|C+s<5%9D>X;%{b&C5rn~G#@DZD%*_)EcKt0HU)#bggTH{ZWSN_M>9Tgm85^lk_E0SFHNKiX9#Mmzj!'
    b'*~sNdA>rkLk`cJO-u@03P(pE>KLxuZOxR$D@je8Mu%qXnEBPop82?Aa*HIC{|GfwDS#em)_&Pnq4G0|${NnVyqBuvz5r?k5mKND1a0cKyAl1a7T{~k^HA~Ow'
    b'mj_k6k}+`ZFcqCa8d+&xGwJ<m`Iaww;0MMhwGssmxm=g~g3e{>ADhZ=ebUQ46G}#FveA(QD_bcH0sdPTV43|J-bsn{EO*e9)K+ha@VF{Msp~r)SwT`Cilqb3'
    b'aFaMXTYfzKc=j$L_x6Y%)oThdk%i(9(GK)s&#Ukqd%N3<pG{-L$mdKFW<bD@jok7}@027ml5i5NPoM0~$+Ft97`(LcE2Uk9{7tn<!8sn$xM3oaYZ5Bya_RW~'
    b'$`Y(AHjk3Ko`T@KJ>jJUPLz3y5zemaB-X$13h0WOP}?$JZ@!s)QC!N8a$*@a8}hZj*wfx4RBZY&IhVEbh<mW#n<;RG5|fO#Fj4E}z4`^6WkSo{C?dRN|4#}j'
    b'1E-3YjzJUt9@Rp+Tf`)l+H2HJ!8hAXjE(N>u34=-i>R1SJ|#g2pG8tU7Tw(C=gn(wRm{V9JNQOAUxTrbOy4{1a4kkWt;yw(ODP{w0=2dnZm3-3acR=10=;82'
    b'Tau&MY|sS!b)mUKNQAiC6Uy+zDoI`^*^Ke0=R4Ijfj6>7SpP4I#23ddirlg1mpKd#jn~NEM4d9(+*NoUWXoVI7GQ64p7IHV0J>MpK~LcHFg^xY(R7!^ZSmE-'
    b'VgEwvd;7;%Rnrq4N`gSD<qZMHcP_s!p?JAOse<gk)n<;AX=0t_r>v#3QnV8r&vp%lBkTtJSW6R)+6CtM7yx>lW)$F}xahM$*TsB7@Y|{hVBr4vh|YG-du5)<'
    b'h1Kvk%IU4Z8{)!mphz7K&&4+z(lE=Q@0iEC_gw0Np54gTcVt#v9^V6Z334Dl*FMK;Kk@Fz`;FVq4V-6sNtkE3Zc^B#An`x8xlB(PNG-H22-BvOFdbvo-f_x8'
    b'v*lrU&gULNxtsGf8ks8zU{>Zg(!U&s!_v9eD;6tLr~G+d)*`%y54lf}>%i2-*(7~Ssz(Q>2=!y2YXR;}yDF&8pkvcGi_X)ZYQ9&T(KW!{Q$CV?AsXb+J_rF_'
    b'MM)PKR=WsV2@#XyedNrvpQk{JxVm(b!+b*iMJO8|hGe{kq7hjGzJe_0kv#&%FgvnHEV9rsqUt4-1{vJo%@arj8JpV7RuEfcoC5Y0QIOJNMF=m{V!lmj4$INp'
    b'$?%ea$oIBZUGshss!{-IM?tyCl`d{n^BnIEt=Jq{C_uE6e*4y8zk-uy!Q_c{dbXeGwkjd`^?0dAg|T8VrL_`|D8QAGIF{58@TD~*4H%Vgdhdp(hI43{^{`%2'
    b'e}zk_GNdb%G!_Y@x$EVXeSrj}mJ_d#n)N0jCb@QLRKghS9cP<yHcIf#Mp{b|H7IKgr%{w)mC$((=OE2Xk5dg9(nZhMNGJ>K;B*5Y+<1;_Dy&IrNr(3Z9&PDi'
    b'L+Hn0{)0Dvlmwt_zYn!PQy%LVf0DjB@dM@75@%={qhQstOp}8Fn-{mRz?Q?OeZP$edPk!L<cK1z=~CCu{+xcBOJCxTUV5r@aJCj|h+xNaFh2pyLi;_L%43m1'
    b'OLCpK@U<JP>`<{MqoB%a01L{(Nj5B~8FVpqvUOq3PET7}8fi;0$Z`ja8jgg5WD?$4^rMejctfk3fC2YZ>_<X<mFAh5=`2<y<lr3%#$aI*Nq+`*jyP`S-==Y7'
    b'KHlpOWP(Z*llv^dMylAZ<EPfb4m^4Up!<&(t6cK!5<_dyEgfv<lqL!%9kvWA<QrKP)@K0;VMv`qKU5KH;xiE<4YP0jaPk0~e0kJ<79G<&r>=jAAv0@ia<Wx='
    b'7q9qa6T{qv()wIzbTDu(11ElQkos4gv!qZ${4U6#ltI=ueftElJhooY@qWw|iL47rj1!yW6dA$3g~<*ij+3=NR}QJ_$!9^I_kOYbBYuDM$a)Xk;QjIF)_W>*'
    b'rnXdZLyz}F9%$FLRMV3bEA?@(CY%)sv!#^SNlv3^Z^C{J@lBJieU)YekXq+wn_f=QN>JyCR86vSbo!Z+@lR}mp?XCF5f{xpUM=tDLrnu5GpYEWDSds3O4d0d'
    b'Ubf<z7VJ6<ma~%bX(v8NvLmXifxj*(P$C<LN?65}_w2EC178Z8y*f&OxH*ik7XeT6#JE}+-4(bh_{8%qZA@9yET{8tdBnCqGj9>xkNgKFsueP$Be00t1yv!{'
    b'TL{`Yj9K+tYC+Q&E=Owrj}Cp=QDXqdcjj2C$TV^0<YH3`*v*INzAhugzus^M=d)<7Y$o$@FcfAag1c`EByUTZ$R|%<A#peLC9<M};<4PhU|h3!>6_u!Fc!l%'
    b'4###Npv0;8Q}i&Wh?(Cemm-j@8!-Ch-M;T8lB*$lr0s8z&ai`jCr8FsPf(|WQ5BA4AKLm+tW-!QTP772Oelqs$%Ft2(7$mv!s_l0!8w+^TZ~|?o?c#%w%|Cx'
    b'pFoY++h%I1tAE_wQ}mu3EEZ!4>~hm=l|I^l;k<rm;T6lB8Ci;BB}oisRP4z()XhUD<0LA@s(@)M^&bf*339s`W<%leqZy+cjeRX*{q_SP<19&0&P4zW3z#o|'
    b'mKNjkQ;hM3$dxS|X^G`xGyr6xrz4hOp|M?P9P*bl`KDelXc690sR>};*d?G?`=MEk)|B%NN1H@rhG(?|cZ|&i79p(|5qi$!^@>HpI)hoD3v+#Lc3AV1L3%9E'
    b'6Y^JFGcH9Kl2Nrbqw{Edd-TbvVt@lQsAz2$F6Nw{n%zo%cGB#2nI2?5Eh+<#4EL!9oPacPPrulhk+Whc%O>E^!89%i?qF=NBGk`$yj6k(uofigJUoe2w1J6R'
    b'&mZo>SW|SD&_>cJi5mr#C`UNzB~@c@n*L68=M(^}oMPkTbSldf6K{1g=S%Yzs-$Y~>{jf$yqY<RtR|;ykmG=A)27iQ!H<sSe=x>T>G9UP$aLD%0ytLCbwCf='
    b'NzF9jv9~FSr0+5J8Q7NYKs!-D{Uj|4fj%7zSYvuS+6yS)tWP1R&7H7<#Or+q8!2~tV|;zL>s&ttgYkpBa)S$veFGn&?w%UX(aNXI`PoJVjRS_|{|gY_Xr2Cq'
    b'e7iku7!(&hTaN~djw`GJ6?7f2b{|Z0iKCV(za^-fi}@}Dg>F$8`K|CBY(~`=RywP)UqxkhxrTYTaxz;%&l(Ji5n5opi~53&7!T(K;Q2h21_O*9TD;o$2`j8s'
    b'ZEFH$<(H)!Na0MDq)iBKkB10i=%I_~PhT6z2muhRztLX0Li{ncUIpLk<^Yt9lD(;87FUQG1sW7BMBbB7t=fE725Jm4;<nxV=R4swkMyruoSQHFHr!Eg$Spn4'
    b'7(}q=Eb(H{b@A}%M&CRxfHJL|%8J(S_YEM3RiBG@*7*Oamb+Lllyi;>rEhk={8i=billYl0;z=ot=Ej1wkcDcy>2YzrV+;!%fS9$zoqi#Un=DnPa`%BgLfYb'
    b'KRQf^sQ(e3vAhC<sQbDFH5vR!culsM?N!*SnC~KD9WgRj))Motm#!;!JpKh?H}CTNpGPp952FM@bG+c(L@b{<yrX<R){w*?3Uo1+_N%md8S7~1ra4HL%6|9M'
    b't@^TY-0y_B?s*R)rZ-v{La&Ebmez?oilme*E$D_EAu29t3l$0C{>SgO0s?j!)YHQO=Z`BAl}d<3kWtdS^)k{;t-NpJG_d8e;ZE0VdqV2-ACk@|g?Ls3QI^9('
    b'V)T|ZDsy$`_Bs8v>mt$_<DvCpGVh-$Jf?jfGx#%Fk7^`Q)muA^@hhJ+{hxAf?;8pFne3b|l>fK2It6gT9^-AE8XOBL4_WA4S={za&0X|fLxy)rRl!4qFg{_a'
    b'Vb_S`F*lZND$3YI2WZf(;MJ5{Y4XaaUWKA}P`__N37U@Pgs^>$C7JqC;TlU`I%caC0yd%hJL@Mj$a)5<Sq19y9qLk_vE?52iGWb$fEt_&+r&}ZQbzgxf7Q(_'
    b'IkIO_bv?nIv7qC}38`H%4){`Q=Bi9Oxzt~D|C4~OXNPGXq|&)}m)80X(0bnT&#|6A{$7lxV~#BQUQN0+r*fm_(gDbD9;sl}cz-Li;S$OX_AHsBt_O#`7}-?E'
    b'xGb}1M!%vo#)r7*7C^v1`W0#RmX|CKEhH=Ewty0_M(>b?pu6@U)_RPq-TP2fuVp`l5#kaF=Dj^kHtSX-Nzx>TAlIb?{M1W$Y=iA7HlQ(eP_D^=4q<M0-&ff~'
    b'n&FwDmWEIyR!ph69?3<u=L4JMpm?7UvnH*XQ6ZSwR$rI_JVvbKf<SI5BN$>zD14*Y!@n57MH~(laWk(RGX?T5Q&t3;nI-vIAsp#{X-%4vJeCfz5U?mQIw}L&'
    b'nbbfuF(cqy_wQaMb2N<nP`K@_R5dVXU@<-cxXmMz7ik%-FS$`1aDLl=#Jz*yQ8^|17WA*ed!xH|G{7P>8;Vf#n1DJNwKM6aEBiq6E{2;dgQnu&B}3*iv79cQ'
    b'ted5@GlO=u?;6l#+@kYngr^|VBrmU-zK+TpHO0Mm*EdyDERNQ<Rkujfp`iF4S}F#<gbHO`fS1!&y8-*YWKx9^2T$3P55DR=P|VmoN!}74d-GTl+}xLhmbtfl'
    b'oNGb2Y8UN~xLUn4K2LRz1g)6>bgnZS^CobSg+yF1SdJdj&Hxl5>^tX*gNpfCxKE=%E%ZR}3k0vdp28Udl_l2Q(Z7R>Jz+_q6_7WuMmYnC%&})ARm>gw%nCqQ'
    b'`Ym*lx~d6B@W1^)0&5J$3E6O36{<|PSRT4wReTsSXCn=F!4^D-+(=Kd38SOZlRY^S%qd7ze%>tNdT+G(9!Za9HyG331gEM9O)hFQ$^fnXDork~k>*{2?rcX%'
    b'kB4vcv6YusEBwBrMbmDH!cM-2vJRVVMt9<WCZd^>weaQ9KGPRl!0`UDjXK)8dn|B{jZDeVJpIxOEpDE0C!O*+>m$FgM7Kx&J#pPjrWVMJy4&j1x3^2$mFfcc'
    b'dHx02Z~q*oo#`;x`1l&tE>OAky&@bjnC6eP-YmuNSjk!J1|pNkq?)Y!b2==;9|=H<ic~>F)>>IDl0^Ym?lnZx>~JdkJ<gK!i?!rbi^t$Zfh_yCGjY3%R3i=h'
    b'q-zb&U|!pF)u;!5^XiGV1Oks82P9FoEQB?b<wIX&co*0hi5-o2#~$r<5%&r?psuWY7BmCj3>bUdz4{^Jz44EWotc(<8j8y5=M`Xn1+~+Qjkq#P?ousE55JUA'
    b'ZX9Q~SLm#+OM5}>W>*LLA)|<?nzg)KC##vmH-H?48FKft-su@ymj^65tnp~%wpdJv&E(Zc+j;vDq#T_(|JK^#&upZIX&AIj<##`Y*5Z&;j3NzCQ{Q?EIM9{*'
    b'<Bfbl>mmn_5;0X$7Tw=i@!y?U`LoEZfNW=n5{=!cceEb^H_;Q1mm>0T$-K=~qCHd4jhVy6ch8r%qqFVN4<4ML>E#mNH8~ckOVC*Wsuy94kqdYiY+4p~e%Q9E'
    b'iHAC%UM{AszFiav1^BXnBVy^Y>GXr+;yDcl@hCqx>`D?U!XnO{C}}ffvXi2fx{bi;OoRn`^B2byJ}8Jzl@|I^-};M77VD>TzXB|1BM$jFn2<Qz$ln{W_ptDL'
    b'>QA0<%1?TTkAAmNLf^i~TK9qS+LV*qTtIsa3?N9EgN_V^#x(a{a$w=NnrEL)`FyH<m0OZ;8C5nOraV`5L=@owL){J9hwMz|k+z`Ge9Ny3XK5ZHt@YT!2PpT@'
    b'#}eRWvVA<^>(d<Ln42gHB**T4xcj5wKoOp_3(Wy-Yo>F&FgE30nK;h}q5Fc{@3<(nu^Gme^JM)KrS5H~Wp$l;JY5oKQ}1PyIGtF=^(1r$8mmlCJs;kM4Ow4G'
    b'!fyO^ucY=&QANy>INf=l`LVTUu41>_|DN68<fU}mAMAp?vFA5{`s<zpxPW-_{f&|XuAOPK=`e5?b)7kCEd+|>fIZ3(iEREc{ysF9HxBWBP9~o$$~aqMMwy51'
    b'2V45D99z<$bby-nP#C^tcywaQ(3l?v;+`>Dx~aHg?lggK9cOB8-C!S91E8UYZbCM(StJ!Ni#q#ZVvW(l`~C!a6ssmwg7!on%9Gq0YRcS5X_E7#?5G*l3R**s'
    b'#4U9JD%r0z)<xYw==$upJsTobkRTu+#Zn$HI_kHv?hbLg){qK)QRHpGbWF`v($oN8nh@IA%pQtxwdE-Q=}|(v`k64Z(I%gfZ0Lc#P+ob3UwtK(&iPs+POkYR'
    b'Q7rL++=+|-bwKPL`uc9YQO;^6FA;7?w1}^9P(5i_X2d0Rz|gnOvZHw=viWOgv>QypDGL1GJVWilh=>YK{OLk`YIvab>9ta#X5Rx6KXn{-2ndiH*9gAY>DV++'
    b'`T?4gE7y4K1{+owL8;Q*Azp_cN%bSJrTrz88~z0?LDDYRGRja;FhMQ#3Tk8h0se5$6iD}am;4&i<%{@rU%|kCk~3+`uTgjFXjLBw<95@oXwQ%wfBGZC?_Is%'
    b'8|=Keo1~zMQ{a@g0c)K%TTnwb$eYC`Wd*+m#XJNLR#2lCe=OC&(+KH9lMg2i!f&9w)+W=!9g!s%b4o>aN^)F`w=<}A&5g2`woeSzn|b^(|LQif68IAF6H;Ww'
    b'+1}eB^w3OaP$lK1#Oq02784W-^gJ&QjpPmG)#1u0L^q)*gsMwbA4nFOSdSU4>QW~&q{vcZr&ZQ=9>w8UE3#+YKR?VeGW4zW6!aXR!8~ah#yb(>hpsI^F>e(b'
    b'yRT`G@T$$ho;s+!7Dos+eobw_ch7KQ$UAS8&vEaa*-ns=zivLGv8r8~eNZeTET$6<MBQGSYw^r%6fDl>Ow#}YEUV$!0m;_zYx}*@&#n|UlVt<ftP_}zBc>&a'
    b'>S1Z0`(B%X*io#S{Xq0-*(wzQIzv&qhqwTn-+;qs-55sH&D?R5Qi!Alt>t{j=KV6%gDD~ZcLOt?SHQy>H#z0F<Bo1<eJvb^ghcs0VbwAGxLoHv<YAP53r5^&'
    b'`6^h#(5^pHwk>Uzk!P>HZMH3$73@{P@3AK@4(w8ob9_fPE#xX9L5v9Xz;#s?5=m!la_5u_2g}rM6*0&Yt8)1iK0N?J(ietRej*t1gPE0<`-+rs^D@XlIw{fk'
    b'fk@629eD&}z}V%vd20S`QIm_8h=_P*M4cV&mn6gDTe&0xBDNikgUO`W!4;gdVaYDWE6NQHL^8A-uY2lzA$h0<wl4$|e0B{v^Q+~1D}Ev}!Zz(E4cw^NcRi$o'
    b'0t15ld<9(yBvrp6YZ~m4$@WCmsHpfdMYXJPmc$E;D|7hOGiUm!^)eG)KWA=cIq_Idb;_GFuD*(HpWi6yH;HHT6Dt@tn<${CE1-oSq>#_-ZWnq&77(dJaC~d9'
    b'`>b0k-zARwt$11wtd;A2u$YvLhem^%sS(E$c*-o4Tp5Rs&GwZ*DGo5`Pz7Fn!BS^j$cB0D+W0Bp`)5MXTz(gJ3SWdj9L6{T0Br<|N?Hu1)}h#-%AkUozO63o'
    b'V*2q(wvk#D!xT7seJ9o-#fK!X+RI~-j{>=C!~e?U5!V^e0e2i5X`{d*ov?!z1UH`dH?qejk_SnZ)-LB#mN52###htqeD;3zWXJeC*pOooHY~3k%uV~w=K7nQ'
    b'@IW?v$K9?RY9O~`X{|qx)3$V6^MgcBPc8Q4lcyP||D`-huxc`C1;jw?i|kzh?gIA__y(gEJmrFe0b?VaCvkn=m=7{~s5QNcha$@xYjetZA&P>J3^oifLt&Iu'
    b'rF=BeA#arXYX>(MjY(uZ$gEjCkcs`{(=rW|6&D;K+iFpV=9QcDckcGGsx?vjMlSr5LTw`=vi-W9Wd9%PnOx^33FIhDcJAlQQYw$jlPp3=?R4pF{+vFb;KReM'
    b'HE%u%cCG-n>~Ju2z6)RO+OHX-k>=|iv?L(tA@9wb*FqY>wl4azlnjbLP~bb;MCBmwIeeP<Hg00hJYWJ|V(N8vgSufbf0aTEA|7Gaxs*ji#*AtD(d9RWSzj_5'
    b'8VBYSebJ$Qusu`UzX3-R^c9T8lK|Sr$qVz7!>?4iHhZc8G#d&j4&U*K6YoMFnO@7FMV|YIRz3;(UqVqVsc&|kSwtzxH#QcJJi4=A^L?_!Epn#TOLggG+II-`'
    b'E%jzXjj53wii^--tfy|ZD9<+=_Dd_Z9k7L*jSiRfJR|_{@V-EBQ~5?;?>3Z)fCKwS>r5R;o7DHmf6+OuKju(&wijS6d0f(va4{!vv0>)<kv5_snry{?uNnKb'
    b'quHb1R(0Bm!Ma<&|I}j%0r~)yEK}hrWWU;VBF=CmqpQ+W@0-STOp<1)-glooMd{4W$we``211J=#YCgH+N+?H5#y|V7bAIj>YF}U`88TrE06x)JfTpNI$hYT'
    b'=PC2N{1)`Cz_R@IqLh<IfRsZq-Y%p*7tQb{Oo4X_ojN8uM6_%9Oo!V-ZW0DUNDS%j$Q<?d&6I5gtPl5PB-&mW<rJ?0(Y^IH*qq3ZKW=|g5c0hC5jtnJT54I%'
    b'fFtWd?(Q0nPd;RqFu}IwGvHy>8!f;>eC~m!T2@ztYOtycZJ@zqqT&0DlFDLHky6Z}AL3L>PXzgc`Rmf(eDa+s*o?-$xn{3D$=DQue*mvR(RQ7R@itpdD9kLP'
    b'RB^mr^7#&AL$u*GxC_R#^&*<+0zD|DUFcKPTp|YcTnH;mHG`-N*K^*HysekW+hC+cQp%7lQ60xmu5-~Yz7j&4XAO+6PUuDHC4OH3Gx!@C8qm*q@a*rL+bd=k'
    b'THp~=Sv0W-X?^GxVNIX|Y+4`-0vkOjjr=?w6ZH%+xjwI=j(w;b)N@PolB&0W0ov3y&qP7LXi?%a71lADwiRO%>Prcto2@?NGkGUbvYUV(*JL_!a__A{Z>S)5'
    b'uMVQ<E^wJN2C7bot49ag$pk!25m)$E_|MoB4DE($E<pco%Z>K>r_uu_w8DZT-x~CbW8QVgsyHUKX+(Cr7hcNO)=j8aeLusm{p!%N&oKy4_Ov-)x<4fsL{B|b'
    b'HLI%ke0?)}Ac%-s9#Zg@%$$lU`LKvw%5Kp&Bsm3$vz*#kGvN{*@Na2Ty(~B-IU9T$Yzk9{c4&_U{n9RElxSLOT)KsJf$m*$#=KmX4%PI-1wy)qJSfugIg^Bo'
    b'H_cr$N_Y+cesgjTxkbFw*l;F&jL#Yu^2ki-V}7zLm!#65@QpV2Ae@RE15(V_vh#hiBVObyTdkEirlb0x@J?u4`1hrenmpG!jur9x{=Thb)gk#>&5L`>Iz#7s'
    b'Bg#9gIht6~<0l!|MpKk#)9f1$Z~2^HO9zvnVESCNK~MLNg#GOguFyZgT?YCt@S1JpY5mQ0J_8ny2gq+hP&OMk>@J#7_{d#Zn@{Y2hK;)V!OnmX7{WAY<7=6y'
    b'jfm9?UXYf(T353?7e-fHB%LY}|I&vYri0;gX$caxlQ!d#0lJC`7n%#VOUS*qohBGj%|a_5z7S;z#i`ZHu6noFFBJy{$@>|0O7f|%c`%PdP0HirX8(%sdrTG+'
    b'jRRJFldGvkXm?6j>F3j0T3Aa2i}%*{R}VhB7T~Gj2|kOE-NXKOQ+#^=N(E&?4{Ys`{^E0RVXl$eAA>NO=Pq!*WCW+Wv%3=5q!$N%t$Rp^tF`$Zz|f;<X2RXT'
    b'9j$s6*y35g8iZx;>VtFQ*dMr4cs|X!SMGalASC7@^ELh)+3xbBgp2G(dnCOT3CTR)l>jY*E6-`YtW~-`&~D@aBlF8xT5vyfLLeF~x#`qrVjKk^>^M6~-ac1P'
    b'>*VLUb8J7!-OkdqDb?Xal??Ukp}1K`e$@pOO(OJ2_IU<U<4`FKI{ReRR^VxCD^qEmTGdMJ_4?NPbiFnxdCNh~7rrW_5s_`*eA8NV!|`y6(tp2A7`dRP<aBjm'
    b'GDlJ0kM+7v6rRVD<?i^k!-q^>xW`88=gx%pZLi9(oUb#ASJ&)xX7K#mBPPSxVI#_i*`c}-nV~BK7u~fI=Cm#S!3LArW?w$sfon7@Hpa3)&DW**Q$8kLzwV8#'
    b'U$MbKBV=p6T0Vn>3=791GEDvtGa{mc=r0-#Q08Z42RodKuz2AnGJ13or2~Y2h=Cm)GH!TxC45VL9@%lD<oK1%@if;YSwd<WLh+^^*%0X30p{Uzhr7&G-qt?>'
    b'&Kv6DW`h+B#xNKCU2SlX8fJKEiU5jua5Vct8hIC>W0T(_u3RA?DqsDD?u{@QYNZd7IIwUu0V57fm1r!RocS=K%!;x_esK$yLp3_qD9aGa-N1^Zr=x_f{LcTh'
    b'ip&~v_j80LPSTt~a|V6f&shc8W@mh-eSgn~HSOvx7Oh}u6@xlkQ&dr7p8b9>OOP%Bbk*U=4s&OpVg>hNu;*z0y|fK5&}ZI>;l$*#w$`&mlZ{dtG<=sM0~VcA'
    b'`jI=yjAfDml&&UdeM7XQf)!%4?C`fTLG)g_dUI%M0<`PzmrP59$BVy~351$!NG>S^TTltuKQxMs!{p=u_gXR-7%lnnjNicde*!Gm&fHq~4u_y&Ii)aH&lID+'
    b'C2tO}j!Z0C16N#!Whaq$ppoa5TTD0sBO>ZL^Q7yy4NA|1##mI3z#d7&Q}Ptig<RYBVwuu5qL-bG?;zdM#$7EojU0}af`q98*?ZD!^JbxFrl*s_&0zY%WS$t$'
    b'N%<a4yGIl^d?bu~x;J+JGMmWCG$0~M$Oim8L<1QZD+pzw6^_)iz7Z(3g<<)2%t8OS;mTrrW+iW|*f8jLO5*9aFj(NBgk4<wb&3jjuitHl!KwK3PE7yiGDqme'
    b'L$HPyO~8e^y+w_t^~Gjgw{HF;_TkhNf-(U=4NL4&c$@qml2+`sY}C~(m;|M2&oeyif5Wc+cxv8Ck*s859pZ>E*kT7>g699}{BAIw)dp>5<Q5Sat$3Qz##uR{'
    b'Q9$&m?FP~;Gb}S9UvSpBZhJWf7rY^=e22`Z?G;yUond<FGoihGf!!6O{-G}$yQ9Onf8v|AtJ;<S3~1`)bv_EVn$>FxhpbLK)EC`X8S$m9C=5H%<_dz$$Ucr*'
    b'2I4s$>sR%>EJH}LS`TFE3riNwE3>5kPfkZm4)HMoQ~_WD5%*2@@qC%V&c>WLM!RR(`LZ@%p}Gg9l?bHFo$N#=yMLA|@qYUiYNnmWw@-@v{02$7vp78{qyD8M'
    b'*6Th$F>i29E&EJTrHJHJQQe<Amfh;a5I|rseeVSe%1$N-tZDiLk8=|A&YHoHR!>_~PMLC)!utQsw{j&^!b&RYOR({pnZpZ^zeW!vjCCJKP}bd_+l%9NKtFkk'
    b'Fw>-QD9m9{<<x9RPXH#9V;j&6Neo7+?tjOL!LYwZh1kG0cHPPxHxF{t98&0&W_#;(QcU0MFP{Wa5(-MU_971(ddR2*uESZYd8(X)cRLf4sXbpy>8z3y#Cy_>'
    b'8ouZeT1ffL)m7qqkKOc(4a>p??`+*wHt@GUt^lLfNjJ~8S?z5eoX}#ADjZm5kegbMNbPPLR^f=$4a1?$|61Y$B2WQ6L-+?KFn98kkcTXA_Xl*PE`<2G>~KHt'
    b'*pt|xQ8#d;Z(D;NkdZ5<F?b-YRoNZL*O~w>Le>EC%YklLMNh4zu*)D4kQ&b?m_Jn>zM*^BobcOlTxjQPu|$`c8JU_#<4A=+D9n8_=?yc^FE#TENo=oTqoiBf'
    b'<$?$4zwV-4O#OZzfPmC=G8JXe(E2LjDY9w5-Mz#fIC3f%jIz^t*{VF1j&)NiH?jzbtcH9!6jB*qZ;(5z)4i5tz;_#9UxDQ<I%2H=DrPYx;SbLZpgc0s4ye+*'
    b'3J~khjrR7$F*zfNW)Z{GrPD?4CG&vFiARoB++8Y%;U2Is)kD%|-~64OmNC)gG#WIUG^g}jD=uzo_wKS_yN`JlrNi$h^3>(_O71SH2-5*88m-da!VOURtCLUz'
    b'&Yo$Z^Ow7wf2<{sqV~)qgE+u5#@6f{m#5;dXb2J`J%7rT9r2HgckAU{c}cZZBSX9Rt#xsyJ>s!PyXuI%*+iGfb-*H1_=}G0D_2bPNvpxJI*rkaZ2Z}z%*M7?'
    b'32-E81R@#R%`nXhw6*=2Sxd=EjTrnF`Sxc!mz;Qx3yLQ!bUC+9ptYQZ47$wOZKj&9^rth_X^oNFkvguE(Gv?`{>U5e(Z-~aWzoQ$K}-3o<WomS^HOv4b**Sp'
    b'rQXdU`|duh^5>ren?F<_N<e43X6qrUA@|2-m@E2+lCffO?yqg?DXq^8e%}!{|FP&-tq6$#ADq8?pm5lb<XWAJl+?*ZaU@Gw-L25AgZ=@PdNxGakQ)jub87J#'
    b'2IV>)3fDOi)`#iAsl;I?hQNuFfECrQBF7gz;bP(N4!6tW%}rEQ4KBx*Qyq6x=vndRoEC5OBV{?HOfmV`<3Rt6v=Sc^v>{yaX9tRN+2gDyTkfEG5W(?}Q)&Y6'
    b'`Oeg*IMqjUFuwpX<uGZKFUnCUmEy%}@a6LrmV=_O!bDlCx_5V&NVVlX4q@H<5~F%ESrMX7c@OFppr$KRx%u3l?kLQK{QguqTM%A_<=*jm<qdp!`jll;QVC?y'
    b'Il2f$s$qsKq8WMA0&7i64gFB3L43VawLrK>ScG0?AO_B_A;c5lp>UlYfzX-e8DP6#d+i9Y%l2!fyN24sF0Rv1HvsK83L>WU17tV!VaD#?P`AFk*0L&{zW%!X'
    b'z2PV4K|pMpfRJ%Xcpg$N$2T$mi(?uSFAK~74bet1Ck!h0R#RQIm*SX~)>mWJE7|Y8ouKz=#zL<XcAfuX%JF<t6cLFJo7b84gjtFZy$<_n)cHQ6LpTOscFSwu'
    b'R}Z(*$Jge&LW?{Q8e)0{0TcEJy^V1Z`5W@^Ep-RP0DSk6EkE3(72(l1YLjw}41>5xo_+(9ziyfEYAG5IAOmAuYu?mw03XL+j@Xu_Z_=~@S5$gs00~za+djB<'
    b'c(m0G$>~3MueJFLJBd%eudpC`mrCF{hkP<eQBVUz1}@%1W}Aa;gScyzW!n1cbdA)m6iW_*&&n?ds9E+3UY~Vyf-Vm|I0E*FUu)3f2DtT&i8JPB>qayeC+PxN'
    b'54Ab?upOe>#z=bl7S2Y5XPA<FB{O@&wunt=kJY)<n<Bp*r_2h)@nuuQQ&b)4D-e!hRtGrq;!0_x-hk8Yi9V#cN$bi0+3265DG;r}A)>F5=6GaN{s-Yk!7a(f'
    b'zXo87^QKfZ2RJIMg&rzaK^$UN`e70HYvACBQ~@#es;h~nY+(x}g4(FUBOmiHIo!iuVMs2PV>xWRe0xT%=Y6hzZhaADBLsOiQ?XMO-|JX&|IHBlY1F_TN0u4Z'
    b'lnBrZdlt>L>W|GRQVd#H97Z+*1z`i2NkpYJz}!bcTC2U;N`|=*PjwaJuid6q-M~%bN(9l`30-;~3cwH6eC;&)2qnTO>Nr!@WvEO|SmiAA^1A(r=PnC2K}lr_'
    b'A>+dhQ|B5o<jG&gk$`T68h+Wuo&5`p92+3&8q(!~sQ+I9IQ0kYU>n~h3x<||DddnXZ$w-eiC9AN_!gaPXRsCA%j*P+j&@YGXb#<ncGd79-HkgZwjJln9$?h7'
    b'VH-lq;TBPD_<I{B>nuNo?vtX*VEH`fWv3h4NrkCvuWk=$*_;!Zrh^3m2<sDCytE(uWLCo<h9duKG#PW+y5B4TK-i(PLN*8pm+H<@Qqy@4YF%01woB<j+2!OD'
    b'+lqeb6UHyBUMNn_(={56Q~VpJpS4i~0tN@j+sn3;>Hgfvub1s<I<rqm)WCm?nF4K<vZ~C~3g-DD_iKaK)l+;0oP=;qqJ<tJkq(s-ixs0egQI>RFRfJx6=_}H'
    b'n1H}80E+Q-Dr}&;(Kvz47+))&8l3uR*-FK&GJVqa5^dw=FsYRP{-Xf_cU)cq10iDg*<NUN48=8n+OI{=r%tf^Mlvz{sZ{yH{gCb21D?F9Z_LB0lIQvgB>_x~'
    b'O{U0umch1GbCF>|=Lo)IvP@veoP`^Q7zal|TctEYvv*YzP>Gtf^R`j6>;aPYA`xnq>rI2T+)O!<L5#zk5A{XcX*<|7-*hAsy3O!P5&0-Asc}kN24V<(2N)bd'
    b'k37sCZP~&``9v<rLCXlPi#w?UXC%LfWY0SoDEs-W-$I2iz$#^Tr4^@C1ha8#Oz(vNYLQ?v{uzU0A?awKP_W#nc((slGv*9-?AY6xBnKlVT70H6T^_lM@hrrU'
    b'2m!jn+q>CcOZ}Qwg2MZ8NpwKXHgSu@&>lM({2Vx-uW$s;tz3p@*}GsF$<SEG&p_d{eZuOLmY`O=Uzg4ZxKBIHRi0N%;~LLn3s@`5wjQJ4JoR+gL|Y4eHJ1H*'
    b'MQppBPIGcCximu>=bKWss3-huB4UNOHtUnY63=?l41_A8LPwas9B}`l7ADZ-*PA;Jhwq+OtQ)Q$tAu_FZQ}WF7cQ){dT=u%x&Hbnc-WHfZpZr^dLGw!hwSm)'
    b'6Uk|w>CJ7}-%O&|Z6nD5<_o35%Ebg;@%i})PuLAc{>DOzX_EZno4jB``bl1Zzz4JiPh0ogYU15!g$)VH6irK%mj4FI9lyF@*>^T5FJ=$C*Np$8$Q}Qf1zt<q'
    b'@<J+Ai3Eu2oTr{^mch64RaEQ3r~XKW6`yG6ejR;1V_O1CIYnt1&S#YV=vlo_{-IED+l)3&t|X&D6Fh4{yLAqMUEdwHH)6?91XgZ_ivaePeD4wrTwX(S_I_A4'
    b'QUP-fiCbxWAh(r4O!iK~VDrC|#h$;dmo@pv(=zyO+VdG;`N|$t3C<LnE0lk^0IL*40@m#fMUu-isgh@9Zm9$kFKoXOcTgczLC|Au)Yyh}&xU<LuzE)pP9A1A'
    b'b8}DkW%EG$17WN+^Tgv;!|T9npK0l(F2Z@jBKWkHc3NfNLn$wMM*k5p6usTx=PAa6zL(jW3mzF*dG`{}h~EiHxB{0C*kmZivHol*+~&(&V0MPT&>p4Y0&G=R'
    b'vgse%J%A%KOUQDD!Jz+0Se}PG-on}^<Ok=4i%Ze^)MpPa)Mku51dI4D_>j!yjoQ=ZXL#h<dwL96P3Bd2=Yy~RT}@!_Vq|5B5WSLs#d5&}t-(V9zzFpzbfu27'
    b'$z<=&`@i#m6EeS800y(Vz3mTAZHXWC+vlZ|^6cpBTBLQ6J<rOuG|_p(OWxy^TeOnD5$InzJW5e<RyLWm?0F1eAnWnHLs)d_z{?^}ZL~V;i7Jx7nzE=Y$X3Xc'
    b')!BnQtwz0)sXEtx5l>xq5LK<y(C(9hD9A(5JRlO)TmbVos6R+hXaRkZ%i^!Z8TEEF6zaE)jMgXw(CgsCWBmTVAV5kO2d#elrjTL(q)jZ1X@wF0NZ;&$B;AUe'
    b'W2_szgfKJr=5yu88c4v-c^$wPH1!kqGyXHxx)(7kL`m)A@xKHR-KiDa<JjN;6IZZ&1m{anZM#K<Q8#b@%H#?Y{#@q{ku0%6zu1vxNCE-~sB5uu{PJw_j~?1n'
    b'I>Qh!mzuw5$u7N*H;V@@a@nj7s>f{D)nbpMMXRgl8mYsq;r%zd!M!Elc54LX41aIPt~Hz;I7aP#!kB_%(BdpJEfl>Y3_FOBqTSCy2rHh)9OWL*@FgSd?K2*p'
    b'eDp{8S80wA&Y#m4Ctja|?B|P2f@hjk;2(_!#lRMgl#m#^szkqL|L`Eogw!dhfBpRd%e3AlstS?IHa@ADPbNHV7}zT!d7wuCJ>OLmJO-Yq+I$;{812HfJk13j'
    b'cTbRZbITh}t9U>d?Ks_%M!R;#k5Ndp4$jjIev&W4z0#S&a9?PE3`|Jl@sugsMgf<DXT;zWYc=ub7wMNi$$TB!h&`~-jU(WTgh72~SNq54N0RTKn(_cv04V3l'
    b'`50?csguO2`70W=$MAIB)q^}(tw3y~g&QhLcTfcCFgk42QoA>OK`hrO)z2lUF#U9R4hGl&pApRl4cR5}z(8DNkhM*SCOX7xN5BFL*Q2V=p9n7nXC^EzyEPrd'
    b'f1a=Dzl^D$7v{k??QpLW@piN-Q__~c+H8DVDz5}FIHx*^Ce1{M8E4t=O3pq){OJ^*PUE&rhTM&6H-5#rJoEat%drAf+hImqneBtaG>M|*reA&lMcx(QYWZxT'
    b'&!1Qf;##kZeJg(yoXAg&ADfM*MM=Y1E5ufF*{@VD%%1M>4f>W=5(=3c_YfP`T^%iZ8&6YEq|{5x+B|HsqdVOGa~)%2$pENNCHqnCTZ}Q>kVti8DZyycAym9N'
    b'D@hkYMUjN?EEV^R+H5}iEtStN9JbvB4n=c@kt~PbyG_tMUu;`*A?1aSVL}^U#R3BrtJh|co^6vaBuU)SDea*L8!@$ysI7a{(A(Pd+r`u)0VOyt_*45Eq-f>j'
    b'I)fz0bwGPUOO;Wsu~`0$g{J3-hA5oLS-q72Ta1lsq{C6E`MQ2=aud-Onmm98(bg#1`B-6wzFzNIHt3y?&bX7ekI3y(Yzl0-JEsnGg2;m<W4JyrZ14yDhFtJN'
    b'NKDF+>bosOlyaXNqdIBxFi%40#HzUvlJUpkhACO0M^#~~<K91^T!5M&MKBzMuw@5O>l4_&qeGL7<#));s|wP3EK3vgSDhcIBB1hZa5ac@5-jO_<@(6a_x$RM'
    b'S%~{VicUaCm#h3+u4<q+yd<|{aNQ;S1LDI*?CNPPhoJKZFf75rRT|s-M`bn;)w)M_hn)-hE)Es1jw*)9y?{Of#KIdxUer&-`(aY0mJB607Pl<n#2uc_MWy`y'
    b'$8z9?RAwJ6oFp$3)kZA!Yo(g+kZhcL>qq|RRo2e592kz-{WG|yD!I`t^{(vs38IYu0Nw8&-iurnsBZh%?7i^x1b3rjkMdOzSA(*^;p#CUsk8%l=e#4o&r!u9'
    b'eF#$W6H%WXtd3U%YW?&5+kV6QCJzVap6u)_^t+mD+Y3v2P6mk%vCoz>)dzZ{L<#=3CPDFr#bFBcYWmQxv)%$)ZQktXPuCNMFwUzjM0c~-X(URoqK;01S;r+|'
    b'o$3K=N|YNh#r}55`x=Ae++Am9aL3{)I#MV^3Bt&4dlMx78@J>hMRa&OSIa2bwpUb=gstlo@LTV(Iq!Yc0XL_=DTKUsy<WAb#VwUxxbtq>rxbf_8Blih9?~-l'
    b'Y1efygRkyF4Z>Z2O|rRSG}r>gyksDb%5NsYWA?gBgwZRRvdAMP=e&`xHhfr+hTn~~C?0N=k=q8K1O5jSNU*o;?5*)vsqz9R8YgLs_;_Pbkoylx0TNRXHovVc'
    b'Hg`<nz8kc!Ym^w(k}a-~PMMx&3Jey4x~yrDH+SesAhqKB`_?0cYJo8Bs`!<}ivM&}P0<i3|NGLK`5;v89#aR*Tw6}2eZO<KBDVfY0xcj>2A`!2F(2LEfk^3v'
    b'i8hXp7$0Pgpu}Ar-~9cZEVb#%5`#Dtgy1!3@`oE8Np$jF(UTP+6~!(G7U4j`-+h_vb;zuq4)~USH*lx~=}_bCbm%?!3s*9F(rbYW`Xna|KQ>@D{~+UO99X*='
    b'qA>RwN==OnE+rFEQ(=_U-PN37Vl*mbpzzWXeQrT}hFn`abzEigN8ai!r^m**>MU0S1g5gahTtP$Po4{+M5|1^*?{oRR|${@*hagXn*ppffc?~2vax#s&+Mqf'
    b'1Oq5EFIeUK`|#Dh=oXW9^Codb{Ao$|)^6>tJrESn-?-PRfG9s;^oaR(Y}lLR9%q-hJp+u8xv`YxvoGyfmzIead|3p$Fhohif)O<kf<^8qsXycA@J-#(EFKaC'
    b'f|CgQx=~N>MJ}5koC<3+bJ!tD?VJMgrSSpbsq#6f&0_iY3>hL=Waql0{$~#tYDuf!AaLKEvQekCKWGycTO5={SH$fpAB&4>4|e!WQsc4pN1b*b@dle}h&Dq@'
    b'&mn-L8hcB_n$&%u=+#~;`e&r{1aN++nT4c*)%5aUtS2B!_-```kD`00`Zp}CMj}MR$5}SCKy>EA_HO%qS(`itSr>29IGOb(BAw1_%l`$0Vc!hZyu^!an^;gI'
    b'SAu9e!Y;I|nhaHbwi%bSx^1(5>PA){$2lL-H`Ki<8FzX<Xg-gah68dZc)DN4(L2?0!5bv=@@GVSWvw+kx^n!m*$p^9<+7m$N%acDt@p*pQT5M6L)tE5u1x&d'
    b'dJP7S+XrNBTZX6=jT9JT5zV;FfG<ZP6_%?I-R1GhSD<o{)}24;^>=?e*`kRh^}XmtMYzHnUhgeEyXBz+urIwGI2P=($#DT1=zaCGYszd5Ma1smC}4}=5>7Y_'
    b'q9v0Dphg=yxhGYEk9Pifs7DjJCGm9Nvig;0w)>7wjA@NE-d1nAwwq;7TEZK;^Z#=|DsJUD3X8Dm$B9!d&KAU}5JRIbqS-8x-f{*dH~PRFF4yCvvN<<%uu>Tw'
    b')U5RJcNmE*-Udz_Z-7Gqd@-ef_~qf>M_0}h7iDO<6?M%|nbWkk`aPLO^r+;TvlRNHuyxlXAlx9{a1kE@qpNvHUa4V11Psux`qV*cTYllZsqLb>k#VdE-aeC?'
    b'kj!Y_VT_YIywZBCNBSLHP%oLnMH+NLDN~4qo3|J$G~OR~6N_+r_;w(+afccUw$SiOcd0L2f?zGEs)&ml6&$jnD_2hPs>a2z@SA)eqq!n|<@Ze)BWq(;#eyPV'
    b'ba0a535=}<Yw}aV;37x`_dL=|{k!ftb51smyL9zXNn-Ab#58LzU3eA1_HcB<kTrLJSR*bkVTT04YxXAQ83F5^o&x8^w(#~~`u0G*3iJ{jJR~JCxR8Q)c_P_4'
    b'>;sUfnJ8rbw!B9z;fZ#1F?dQRb#8`iFLx~!`D~+-D}axng{#H1#{6EHOo92DUh!K*+FzK}Gk^d^31Lg<>BECL(Rn5Z357tyULU7a#wGUo&C?2lqu_wV`BiY0'
    b'pKvFYU^}~G{w-DwjdH6+%rY#aNW2{$Z|fL3L1l7<B$)>~Z;^{8$dRSh!#%CakH@}C>vsT1CeN^v?sy6XaK-VbIOYJ2585FB+2+ti>V!Z_WM2nQT9`S9RB+@v'
    b'!sgrr)Z1Zhgt~mSt@sa|2X)WrRy>E4*9eV$hFRWRy|9gkh~=+XRLZGuJxyE+^W}3my*~Syf&VXGzf_D~pxNU`0h8K@;8Y)ue{8ik%a)f4e4B9NdTU>}C8AdY'
    b'A`U8UQE6c#kQm6Xz3NPvUn(M>sj#)8`7jltK^k1bzN{XhW_bzsuRk?^zAOG;U(TC~rTn)@rw5$C;#K$Td{FYurS<=e8ZZ9#&;*NG*kAveu##<@Sne9bpu>di'
    b'xBx_DW(>UKgle~Qg74v%F_hBTrQB>!uwE3Xw(_uT^3?%@Cw2<5fjK287IU30m=KucH5U7$WUh`|uv>2W7YNzu$E5oq^S&Q&RaSs%65=TC`0HwCU6iFlK)1BI'
    b'c>n^UJM}}IqjgiS!l}tkHjk<WZUe}3Z=5u1JqQSn!C|G#a+NiH!~KOeF!V+WiQDD#ZpkUVdV>Hf&;%T5YJpauit4dS9m=gRqkT*DPX{dGdZ=IM4p7g&2kNBq'
    b'9iLXAA3ALcC4-XQ_Du=qL3kiZPH}HOcwPdAW-&&z9zxDQ8+Zq`{f9HW^<=nSwk@6l*op9YYj_O^Mlkh3X7K5bo%!LhJOdeudx$(a9g3-hRp|dJf@sorD26Js'
    b'Y*~_O8jHK#ea$}emz?-I6ff%lQ&encw$94omt5+yMtZC<#j2=W0Js0aOE9hgo>}jePghLHTC@kDCu>n(I)-^8{npO+5R|@{<I}IkDf=C1&Q$`7EC2XJ1#*j@'
    b'<cu(wMzTXA(OA9j7t?VFU)}(<x1`YaM>6~dHb7{5Lw=_MSck^gFP(qhMvhI=P+LdxaMOz)<tiTX+8rjq8H&Eok_;n+%_;<&#hl=p<W&ckqE`zv$r;AHa~O*!'
    b'R0%;{W}2V$aBtm7h6q-^h8GO5I_~1>>L6t0j~tecz?58&k?HCv2F<$+i7QK=FjZ@{3wglD;OzH`$iVME&(E9VF$dwGjC4uje`nT}x9IVDHAP;J(Ox0W;*L9)'
    b'%%n;)n2e|ukZ^@eiKGd0EHxF`;3|<v-q<b8U6I&LgZ70tf*)?moAl??;zGyx;@a=p$bK~Xk>lsNdZK?7<*l`GEL<)+OH$GgcyvSAXoxGS_)7VN^b+6}v=c-o'
    b'irekLHA?{yBVpV2TrbD;=-05Pt-7?fJ@XMJPSmfhKarDur4^s;bU%B+8nvi7q#%#hgX|A%rgOaSFoQ|f-{0_3z}LcT`A?e{dQJe?p39_3!v(i<a&_MDub60C'
    b'nv0Bgvgsez1#rJ5D-VJGC%@21)5{>ke3%YsR+id8?=(0x?jveij)PJnoeRUL8dGqi4pq>D`Y<+st?yG9pGisFYqZ0|H(R>|Rm<n(nX;bsl$<|DeDB#5TOx!n'
    b'B%NnfS{9fVV@li8E6_ml^IO+!Fy)m_q0cuKz$1c*@?%a^=eWtQV1MrN@fZ}!vZ2W9ni$ppWuI()Xm@x9qa<M1Z>`_;kto%e=FOm`8o8`hn%3*PCLPYVGTaA8'
    b'Uhza)G97f;AobOGa)rB`5G3{hBh_6M32O{v6-mHNWY}1$FNGE>D5%I@6A4*d-*%0i>N{2ritx_x*!Pq96zSrxw)3pr=Kufk?23NwQ9HR&_1>y4e3vYHO?3aa'
    b'am5kM!M%&R5vbn&jc?0my%0ds+)*&R1wSJfiyieRL<KiXiIIGTl>#57JPb8I<d1C5Tl^(U#j4r6fTdT8w4AGQl^G4_04x&z9yf-8St7cs6+!=Al9is-nTQ3|'
    b'i*!h-8O)sRmBMc3n_9h3rT+Z>E1bRGp_YWAj7biY_%sIna&e#~)Bl~OJE#ex?{hHrufb8g%x#?tc)}l*rGie_vYN(W55|738ggrYzkVx3Q2T*RxYYHt>3|2&'
    b'GU<*Fx$!~$s#ea3a>k(86!#Kfm|}BnDgWNlTesImb%n|mC#gWcx;!HBmEn%K26A;l*K9Wnv9tZHW6sb|h<OFB=Py~ti%6tf!=}obXk+{<^s#Es?QAs>hdf$V'
    b'L9&Xs>*cEBHR#vW9oYqQCs;ey$<F%z-46B0PGoQ*+&<vEK&^UnK6vKCr)pF_#Xincp2aBHwh;3LoW>1|k?5-{X)gpI70+ZO3E6m9@xHHaR)Q{e3VT`4#%{Um'
    b'>`HUby^ut@^H_jut7170U(-<SD6NI8KvTdOm&ufK08qkZ5dt~HCjigj_<ENsg1;Bb^aTOx>9iGRx$C8OC-lYyZopWh3piT*C*Hu|fbK0UQI0h@f-$F5zPpRe'
    b'(6V3UYuwx{mL=4>IFXH}?px};-aebE;>TOOK<6!S-dAitN2bB6OTFG%+MDFz2+>&F>d~0cgzXD@U-&^EBWCVgNvOsXPv%0q{M%y%M8_#D?<m2nGd;M=QWMuS'
    b'5p|+RA|(igfD?+hSz#ubpJ5L%B=x!2h<HydgXpS~h0-Wgit&0z9KSJ!2PF%ADS1NhIn8+3HTTkz8tBX3k&O{g-);&i0!M1cqE|V;#M!%f>C0N5?d)DJ(srwc'
    b'N^eG2ZP72kkLvYee^2~uJJ+cK6x|t<wdw@>f+}+n1CWv;5>dqEj*1PwebGwTsNhKMIY;h<BNOWz0&0$S>juHlx0%*~rQZNP6IGjn5o$oIBhceq-NIAHwd==*'
    b'Yr!nWsui^U^Ne80CXEu%h|U=|_1L~<wc9`6EkBF0$hR6#L^Jv7VNlOgti=)m%{!=#=61MiY*2ammNCGpahAExsxL)JLtfPVrXVEj?^q$E>EdjD)P@=IBcHbU'
    b'YXx$K{bMiN85f<43Y$L?hvc;LOxvq%iX$gY$*Q^;=X@iXkpIOm*mTdr+DZZpAIX%^9fEn#&k8o+@`OE}wMz15kAPg7z1bkaw?uY5xY70)wT0Jhp613BzF^k@'
    b'lwVZ4N1}VUnb$)>UM(iU&p3JMxol8~G(x#(Z*!^{8#7mKgo9T79DHSt6GDT9tvu-EmNSDmm;*vTy~7y6=pN=Sl63(2nkw40?9F-<%1qrb3SQX9naxF?s6KCa'
    b'^jN{F={RtI&)O}ru<N&uGWMh!tJy&-E514(*I;s6ogjqCxrn9n<V)twSvv3a4I6uXbGXr<t&%}<VNP(qk+2PEINU4`&1*n=ix69<-7QG@jHKE5Hd<nFF5fE6'
    b'w!KKkt<}gW(T55&1I7UUC~4Y5M9C(opJ|Zn;fX4|Hf9$Fhy*wm04r<L7=c#8+&x7XVA^I3zzKo|epRom*3QEsQ$52^AIcJ`7Q1)txnpT=j~D1)ZC~!l50twU'
    b'^UZhr^JNfxUJ)y|BN5pnoxNKgjizYnj+I&e86ee~T;Onm>ig);%u}tH-abr&x|+%m)fC)0!K-!Sb3nk#xdYcF$#6w=P8-7!<ydTms;ps<$R}3mFUB2uEiDwU'
    b'pf<|fKgA`v-T-Ksq7wCP(acFpAMO}AA?m7khSGzu#nm$MRT3+Tz6txT7>y9oCk1fqKv}L3@n<35jK&q7q3doelR5KWD8ROSYP8H;Fi#q*_MqrnTS9RiJL*uC'
    b'R(N=2A~-8W0ZznMqh5l^PvBihJn~4&3gpuGSi!{?@O&{JhtUvjo~Is`jEX`WeR!j5&BS&hYBQp@AF}l}iMX&N=+J+25y>XmfXG3Pho<On`k>mH;dmd&zsIwO'
    b'udhz(`--pONs|KuAvMCZc_ojN#zLoxE5>b`Z<8QWRmmQ#_c~^qwEcWexM|2fjp#3$^0{oufUP%fuPnX&4Rk<D9`s#Lde;_tm<G%>hppw7q;Nf4usnvJVU?8)'
    b'8eQBY=bx1)Q+d&UpF?6?Fim+JZuOLX15LWVk2`s)$xB=p6G;-iyHn40EXva-R|QD&Vpu4^c(M2hlfg>?_8Vw{kwNcp3`IBF@I@E;w1Z~Q%zTT!i%xUx+WWNZ'
    b'vQ{D}S@!dvQU`1*KHJi37|9#{LOeIuZVSYiB?K3PK7)(7)02J`gtg}j(a0>z4(3~yP>Z`$l-5GuTKA3Pq$S`Us7}~$6Uw^D3xkvHf5;tOPmBXan~3{ESN-<A'
    b'f+?N)ZZ|I2BmpXu86r@P=IO?N68{+){k^SsDju|Z*XZM5+*p;I(6!uW$__nHdktw>owDt)R&I)1LMW%M`h-7@^>N~JGoV*;_0j<@YmYgJs%0swNlc9|Y!kO}'
    b';~jR}nat0cqcgAgZ-3J1geZ|oX?$S$gCKYIR8cKfnB`DcK?&SgWNxbEHOKy^`374FQ`l>LQgTQpor6lOX4k}l)D}eKcwS_#W>n7TPXlIzJo#b#)TGYe(G{;%'
    b'b4-3q>~_|`Q$Pm&E&`F0wmGiRE|Sf`GdXPB$7|CW;1UojY{@}KJa=wX=VeO454n2+66v|2gd(!f6M2yG1XYk%gZj7mN$iL7jRebVPg`?UCcd=3Z@xW%S%i#l'
    b'Zy0*NRP+Saz>qLJs>I`vM-m;c_pFLvwzwiF>k(HQ!!(a%zy#{V5z$Ce!oE{5B~>SyPe+^Vz?ll>`&G22J)X+~?iZYCqR8kG;Ye+=sKG)00X!r!a&m3w=vYp9'
    b'K|Kq|8DmZe+oMy{K<mnIfX|maOM;~Fh4?-B8+;xQ5KUt!824gtRd?fIB}(<4(Ci@3QyTAi+pb2_FiDI^VXJ;jk})ADF^=M-0_*JN2q>onDF?_r7ArT7=m~EN'
    b'8K2YH5RZD+(P^01i{?S%Y#_-l+g5#94q!yD-2MW>CXre^!}8q5DxJgqwmixnNJNIK)T^jT7n31)J2{<U?<oiKJUC-_-dg@;=t*{@y2*=cAGi=Ztp&$iaV4Mi'
    b'w75RWXA9f{ZWbdv*}=ztT4v0n?ZQdI2pDQ_r*mGgcB17)jZy9JQJz3qTFJgbhWh}VBXUnCzgGDLVR;YA3vm(55eBPl>M~MNLfhOa{Q^i1OeDygKF*rie2>53'
    b'9}MsYiuf>o-vB|=_~5JI?4Q#)tH18IiVPb@MT%;wu9N*%Ev-pJp6y!IuczO3E2vtq#AH;}*gAMFOE#2y<f>1(F|-6mtC6|VuUM0<ej`{lz)lWQj?4bJm{d7v'
    b'3C@il^VaS~)|tyFoMM_Kj4%Du9tT^eQkEqgsG+QAMiC)&z-2LDzVBo<+lEU!XF3j{>n~-FYpC+p0j<Pa*}WO4T4Rf+7>3|*kpUmLd}5(x8!1!YQJvCSs|o{{'
    b'i(7MkJ`K2(ItZ|wPs_tUilO)PgrXXNSapQ7(;pL1)Wr}fUv<6n)E>Nqk3tMri;byZN^x$IP;YHDHA*n7YM!GEf$=d<U-@db{n6H3`b5cX>GiruwDr=^;spwR'
    b'p!T28dcWgbd4Bzf9pd6;2AnwNqGTrjE%|1>KsY&BvOaR2;91;vG_b+Ef#}B#QJ|Va5bhbf)m6bEWV`FUVGAn0Bg}6^R&*+|OwF*&^K6+FBAnMwViWlf6i4vF'
    b'TvGRVvksdWnT9t}wYZZYeP-3nrn<bagARw5f2N&?aKqg}LFh0=Yt|pc2bIRuY0}KH`LDU$!T%yY=io*p-|)H@Wp)_-7(3XW(%<9?1WOg~C%4@WS*sgXQa1C+'
    b'5^BF@TKOQX8(%QOzy`Sn{m`Vc7k&T|;T^{+$DiGh%wuMOMdDxcFj{TCVy*vdGi5|#ar};*W?^FxN?!mq9jdS7hNB4A7Mlidur!oDtvPha6DT|$^VIp-_`O3{'
    b'dxPo(lsK6tpoE$=dR(#CGT?u!9@cJGT=dhb4Q525Qu}VsMsKElI)F%yU=lZ;u#iS#*~dk8Y4+x1EeAi@aEWN%=QBl)o2Ao?U0M(qE1bkaH8v7`Hsu6HZv3|3'
    b'yWMDbJcT(m&#ef}Ai)irore3t0Nu)YgrP+ZK_-2FA-u!N(~79uSk>QZYv`ukK{GBb9Y~3hV~xvi>dak<?gwuWL}TS)SQX==*m-;%;P+F_m}7cX?;t&D{Xn9G'
    b's(ibD(T;a6kN{jWhKyC#{vH&gSa$HjSd8pwIwtzXc0w&*r2!X!=a?!fR7&F~hts(innW2eDEyP_*9tf?tkM~O9QX%ceA!ALzB7D020S=$Md6MZ3o*<Kf_2$Z'
    b'8JkmnDKWpJ4o0*CB1}cvikba8;I#%_PKNHj7cNvb75*$b8z?yzX(R#coH9(?1QA~Y@tic?{7*vQk9ZBz;hId8$|B%YrQEKxtRYwuh?E?QOt0sbGMqZddCZ01'
    b'Vo9of0uMR&3x+2xd$}wsFU95%l%L-<zcU*Qr$Vs<Ok$U&&6>;_KGSMm?+5)~SNY-ML5=Gp1h0(iXdygB$eIS6P$E6nw1UB@fY%I-%L%$le}p`tPSZ>#n}GFQ'
    b'`b3WNXXp=>>98ViaotO_J$}P{AHulV^B;rjQJ7oa{)dT1COdmn?O;@JiEa=6Q~v6&J|i>35Nv(Ri#4~<Ahv^Pzj=mM?gQIMqT@AYCqAc-ldAPHXvKxK;wu<y'
    b'bUCO5{F>}a$_As*L#f232kasSE`$a0C{GtdMbJwxH6a?=ODSB_RPp}8P*dtCu^ELdq~JQ3DWxUY0KeLbSFIgkany6&f|$^6(%>XL@-+POPgZLCU7e_e4DgRI'
    b'odg{@BFe62tOtH+P!o)6Co+EJRN9ZY=Gi7^9z!U%awcLK8p;8!h<05nW#C)!AhNWt_N>Xj#^!1eL#{u+)y9UvVdu>LdQ(8o=20Sfn<EBjlb3YvH-r^PvIUFr'
    b'{)=u7u31x?Bh!gqXI(4E0k89MY$BB(-X8R=G<Yr(Sslw7^L{+YzrRsSX>zd10_}4144t6;!J8DJVw5;I<;3{d!6fh<aodm@23+L9;QZA@S8qrh^<q|ofgzuB'
    b'^TzwozICBOpe3~;TFb>>pO?m59!GMPUac(LP_sgKqAIOaiRmAgVI&4uWxQ<v(ly5KJR<8YOaSF<2?0<mmFliBiBF1nfCyG^%Hq!JkUQwTN5%VCbOjXCC~K|I'
    b's_gL_l4z*wiap#UsnV}g66*9<t!b*H7g-B0mA+pj<~HrR&bCAQtf)BS0b*$1{$;7MvktE!jSrKN^wbYVIC-P@9DAq3&zz{H>WnXn9B-yGC?l?p9P!>J2e6M&'
    b'j0a@J)t=%!2_D5lKUeRTf!+h8;86Ey&uRk?iGOWSt+w~EiBhUSCJ#dAM{<VUxEaRS*rEJ~o#E(k?mCB(B?-%rkL~V#TI6+Dl5BOmwfNShc=oFSa7hmtEnh-}'
    b'IAHNfn1)EfhbeDxpmMe8S<jnl0f8d%MVBPi<M#8yJL0EER{vu5G*Okjf<Nj<e9;B;2wC(hA8Sv5jr{7h4)2j}o}j+jald!Z-|CD}xwyUSnYcdFW-D#88tqj2'
    b'$yaNS#Om26Eq?$LJnZ92MFRhld<wq3w`i3OCk|JrOPNJda_0h8Vox1k_cWEbnK5U8l5ir_Wx47uERfw0);$;-cJT$E`xy&Y%l?4_>I%)tj^sl2QtK4A)VFOe'
    b'VmlCZbQuevPSW$@xo~GOC9%D|X)@%kQ2&oc=zhHU6q4}8=>**o7D2D34tY={8j0`{P%Xhq2}k}ka9cn&7eY?+){4<uX8fLD!~r@)jkm2Nj{t>2r=!J>dT7hb'
    b'EdJ)9Q0`akgs*Cc&6D5AIEkMh+0Uq+JrJdwK)fBr9|-?qy-2Gw5eyF7mJ6pk@u&p)f{ViM^@?|;7}L?9)R;n)O>a^b0d~QYH8!k~pdU6>jmH6_V^&_pMZSO{'
    b'R3hx9mqkjv@3q=4qR&L=d{SMi2KXs-vLyu8P)+nd8Y|yrs7-6b+yeO3tA$Lx4OolgZ|5SCC=)jK#Ob<tcK0gUY_FX<6`cp9rjlm7!^+4^55b@j=fA;78!4y@'
    b'=pJg<B6L4n^VJP=&L;iIV)y8mjDOn<9!Wi<)zG_J8IO?J&fy8Uj&iRCUQ5KHQLq|}<mQIVdiyXWdd{n82OwH<8f7#P>85fD?_cdo6J?Jmgi`MWv;)Qsg~YhI'
    b'O+D~RGD{e;<$&QT=a2il>rj)HG~^k>|Nea=5c(?da!9(Tx}@*SVFspAAvbaLztJ~&IsO&Xx=Y$_yeT!8gMf{7ycW}g-~Fd~m?nL~sUo(o42&7JOYy!`beG_)'
    b'<rjCgO<n%-c*%5NV=wx1DqJ)TLDcZWacCT$M*B`pcp0Brm@NpCVB=PjGa~$@{r+zBX!`&@&E?-`M}|)e+M2hZrc3}24n^^~g^JO69JkS2bR?$p*8iTwXE9Aw'
    b'@5-(08tcnKaI=s8B7r)cX@P_UahYKLg^zke7l#oltC@{C(723k8Bo0L*4PF>mfj7|qCa0RzMGsO@eY_utEq3T2E6cF_IrpW-^wk8w$qXe5VbXXJ%2<GygxLb'
    b'@|e6*X_-mw>pEB%_$!ix<;mdxU}9?|u8YH?>*}1Yh&tr>Z)A<c=G<<f9tX%;vOc~*4?Kp%0k7&g7`@1IxvHJSPlyQ5t&!8JTDQe9eQME(vmkw?Uqsw$;VN*r'
    b'lEy&Vz<yNzqZSPpZVC2RqVodQ!b4TyYLjWXDPaFXZj8F)MECW5mg8)ksw}CQs2H`hKgxd5Zf)HeK%A6cwoX+R^YMSJv|s@<W!|XMNg8Y=Wzg%S=pGZM$h=vH'
    b'K2#j^S-mDQ@t2u3uJthm#wL@&sZ~uTW)Ii-Tg{&iKf4;9o6g8GuL*9Se3G{q0TMRIO1xmrm`m`mOPo@$5fw{iYn^4B$OdiC+sAYkxQ!x-y*6JrNKh54>TL3&'
    b'w4k#oYiQQtJkVN!SF@1WwHy0N#ecK|rB-+K%r#LB&W~mxJAi}ITsHR5%c=V<#6Ww~qKW81IVKvgXYpwzjj*9R_*|2?0Ffa^fQpnXq`!}}Gt@HkzWORNr|`~-'
    b'<CtXT;a>a$0*F6$ml!QCTjY=??dpl&O_Py$C30ohM00yawg8?(nuU5<vww>>|C`pGBsrxzQ8|C*nW7VpO80#0l6r5v%;qbC-8#^0lBut*%SL^kKQB~JqU;g}'
    b'UvdFd*o8A+`Jtl{u1vh0RKgjbprO@Ztw70L2>01My~98s>{9;V4@!aN=4Oc0bmzGY=v=@;>zW}Gs2$RD@?=a*N&G>l7jX|sp!H|BD36J?Ii1<VVMZzd=8=kz'
    b'lJ`K}z4l@Vd%C`+Ve*o?mipCO=iAdktkYIBo?5!S^B;l{B5h-L@4Ja@n#jYMJ%DvNm8hd~#DScT5`VyD%QRBa9N5Z&aN^4=xgMXo<O}9-DK8;y!X00*U{Ne|'
    b'^Pb+c43rMcdS=;EW)`XfmEUqqebFIXwC*eDTg7=1bdRFZ!84$lZXWT%q|&@;FO<Jn&6IzroFB8w3oTWn$sw27^g*6yVp}Sk`HvY?Rq*fLMSE1w#$Gl=xT<(f'
    b'c3F11*x~v1y6_(7h6*$R^j%qg4z@7rG(UKV;0ZH=-6Y!T{Y@GR+shc{=X@JmD($NvVAz%kyy^%mb++P5!ML1t0&aPlh|Ell3&KDIEM9OFg`@7UUba2^$Le&d'
    b'1cCSWK8}lv(JQl#3p9OFDrBQt7~x(Zo53XZz@>U~kIPIEtwX%pe|spbR!mYnCGXP<m>W%EkUvH(F@EEjw=?1IYnA{g_VD?;T)8)h!uF!mobayXuX14oX-5^~'
    b'6_^<ZTGOPw)F5L|rJ6b_<yI^v0bOojvLC+0%n54Dt|>Hbb26)E%i)yzEh&4G#b%oii4I6BPDCb)<2!q6poF}f6UCgAiapC?-NUWXk9<yFZ_YW$3EP@F9g5W}'
    b'=Q+g{w3OR^ESuat!o$m@cyv1{(F%OBCE+0m*R6F#c>4w6$5q9u$(IT3JB9M2iG_!X8UtGRE<(nIZ=dRVSwK09PVp|Ws{nbBlt?)KJZ676jc&^?J~BbKV|tGr'
    b'aPe=!k<{`DeGOL;x7=Et1tr--u{L7SDEAJj2iQ1Cr)8}D=H?DDHQ^{?O)du@wHjlV8z-=NLsj^&=-d7F0r!HmjP-V57!SC98^Zie&Y#&?l~UoCRy@7CDtx8t'
    b'p~`qJ&OTP0-J>blGGT@R*B{&I=RV}&xkl0$7bqymsLoHBEKBD59QFr*S7r|)-s_k#Ii1?++yS#m(ceJ0Bj(1{C!7G~PA|t3ac_lyXr9h;eo*CF0feQul%wNJ'
    b'#%<VaiA?6FS(UX#Lg)Pu7{qgaL>6uk9ffcR!=tK4Xpxa#CN+%ErCg$XnHLNxZA1H|>DyN;3H$PtkzB)h@xk^u!KU}^3Bx1+<ZFPbahse^x#NBj^D6B*s~RZZ'
    b'cAeZXE!S6_Pvdy1RX>HN^iUb;38=nAO<bf(Y6d*yOY+fw3Hr?dwB{!EGiT1?DA7ald)s%bhm`q7-m@3^Dzjx)P#8y*NDYJ<7u^}ztiN-MjRp3$`X;pUL#>*r'
    b'>u3OHP=$#jK|$ftYv?+rQm9?f9`SdXr^=ltTP4TX^f$H?;h~c!WU3uGlp@5kef<Y<D}|j&Ge@%2-9x)BI^w~RiD;8eS6E3)v~*q5BabUq8=@5g)*<44P|bc0'
    b'n8b^kJ7RX6Fv+93oJ93qBU478P$>m7eLbm(`bg$VBRDV!y$?By2?SEK7aG&v1~8qTh(><0q@@j|suqzBXAR)Fp}V(Ew3aiMyS~B9S!aD5ez4muo$I}pC8*E$'
    b'(>(UlEyBh4g`o8&#OPKdY+NoTz4AX5{S8JHooRil1bi7dnZtP8bE{egx_ddp0Q+J3+x^4PA;7}o6#DH5UaDj;d58EWVs%8ot2AtIzhX&9#hWuDp}lu<!V`ji'
    b'gasq6EkB9P;?vFjSuF_kb<hO|Hl(R4woW<)M32x~;1|FHgeR9kir{k2&RTYUIrY(1|M#b^X;{?L)B6@^9n8LyEdlmbG5C4dhq;8PyLeVv3haC&m%7{RNjyuY'
    b'#+UQB4&NJejI~UO+N?u3SICd_el`n7ylS9qgN|spGk46Y2C%cjo{VN=jAW%W`jKf6h=&Y{^kfo@aS=m!TH_{dRwL@q>vL>s)2X6vDB_pHA&gFilUU%F#QU<R'
    b';3YaWn13<VxAhCpWI2HfC&OzRf;XbAR=V9J_abOL6YEWaaM#hG2P&srqo_X;)Lgt+)LIJ#kdB?6>JcdaL04%A$>hWHR{^YxM%l?O=N!p0@oTD66ihR^Wvaff'
    b'KR}w7>gJ6Y=it}ncoye0Q`B|QA*hR}!fnjKZ07KB@a=+kQ|A6%86TYcFm^)~HJzW>1GRDayB)FN-OJ09Gm#{5Lwi#uue@13#zTTV2vn(lD8&j?0jC?pFr@gS'
    b'r$DmTL$uU-JZNX!+bLgiNuezO4Z#od0m>&Z*1y~P<5J+JV(Xq2Wg2IvVmS-vtC-=*gC00+aw^yD-zFWC!!q<IC}aRp+gy2O=V%uY5(NPsO{A;jHjJb>^A?6y'
    b'opCvMG%-IdMpjNU`r)di8LRO4c&%y~ccJ$;1YpUjXbV(oCZw31ORC^BX|KdP@(cz(Mlrsx=CulpQr#?x(o|;|m2~<iBsEDQ@|Gax>-;*;Aj@vcRDMzuR)i6b'
    b'wXn?yvOTe)#oD;O7Trtrt@34|*Q_0IPV}6NUjI*McMSeWMn2i>g-qswu7!g%6CK&Eo+1IJ;#v6g7jF}^VVF$-d|7&XPOc6-(5QRrGM{A*A}_mKP7H8}9B9=$'
    b'KKxN%7hUA#df<dBU_^t8SMPq--46-qUA$R&RaaL11$_xcz$%6$cm{^9Ps`?g$U!oqOG5q!&t_}5zb+a8vQ1kaW^2-v#5+`}+%7CQWRUiM(na*mAi|-!nRCaV'
    b'dDBz{X%Op`CsLUjp3M9*GF)>JreGXy;Dd!h2GHQXM4W)zva$~-KujA;-t!p1s7?@iGaXQ{mT@dq-jb^%kNZY^P&V-?o7b}CUk&5H?FE*<X%f5HZwMTMw_@lh'
    b's;tLW>7kzMkNH^rYa!{*I{g=zO~h_gXe=olA(~(-S(5ZC4nvr<rY$jY$w|S+yjH<*LtbdEgeW;FmxJS&BIr(M)}#Pp(JyG=;CzL7M6^RbNg)Fkh{S;6?mc16'
    b'l9?T78a-M@N;ie{)1*T_sSaN0_w;Q&M`rLxds9>u(r<8@gvKhk@qsxH@>W$Cl^wc{BGu<<gaeWTlL>$SR@A(>oL>t}7k!ZgMywl#Zu{#K>!(s|F~g;l4G2hE'
    b'+LBH029J^LOTzBYlHsvKi8UFLT2{iXUTqAh+GRx&qYaHqA}RWXL8M`~02Te1kQCGROCmi{+Z#D=EU%mp*e!q_rM}{)*aznOD(!7^2ObKotTf>f^>;M>uh!B?'
    b'>tS)3<7%eirNC)PjqqJybh<C*q@L<8N54Ul2pu;D8|Fbu9=j@RuRIlmyL|E*T@bL5UP#0k^@InO@v*4!iRb)7WTd?*oGS<YNcSHV(@Gg}qJ1)tdYBo9Z*D73'
    b'&t>1>aH|w;5#uV?Wo821Iqe?MMVO#;_bUXQNgNgB$NcFFlHiurS0=bz_AUmP*UU2;8MQ7VGWu1!$WdZ!QjX8WxZ5QdFE8be1F>AbYH?D1NRKmgf*3Vav|a}q'
    b'wP)Tm>+;Pi_;!vDT#8FRVKplG7JfC1U_lT%3!=<;%U~q3+Xh>Em%w`{R=iCOxCn_+Nm^T@G(gTJBF6KW4De0_G9iF3DbW@iBx&#(?86e)+-)N!Q+dl)VQmSY'
    b'ImP-WGBj25_sfc90o!N{qb1s-7US&u(h|5anNnR;=zT-n{G8t{Pmi8w$<Wh`b~Pz~f_={R44HNZW1Dczh63EF_(>~vVY6%srPbaHSV_U;CSJnLF`BYY$tSfA'
    b'Eq{>8C;OQZ`MH1nxK@#sE!U+_4~lexLKOYK2C`1+_m?IhHthc=pU0W$b#>8P8gy8Pe|Bepx})ar!hcx9;GoT-+J)%>1QO`Pv=cmkZ7Bs{fOC`R_Oz1*=XIRM'
    b'obyeH1B<z5>wz<IJVaV~jN@-qQY_Wj1?ysGULc|d^>Q3n8FOXgvbojqG{~g#-$VS^Hg#W>SJrOLo?Znnmuiz8DQy#YCz>NFw=0g<rtu_Ulw&SjEo>B(#Cia%'
    b'hTQ}``CbX89AI{o2b0FH^By(+p5CamsYQ@>6CqO^0^U7;o}H;S8CTcFZgQsmz435?-x=l*tK)7!y+40_tiiZw>&N>~T0ILyKa#(@)SG3dW-EQbwYFq^S}c6Y'
    b'>P6)cm!p{7&9|Qt#<Hfwqi|gzUP<>ZC#sBufHV@xpSE%uaFZWTd(0P}4MaRl;Qbl*iA%IaaXoe?w-+H7RfL(T#UL=Pf@f6jDGIR(_!5CcangX;7nT)pIC4o2'
    b'Dj`YEiOqIR4}wd-8FIm++0Hi0T0tc*4Pk0jb^p5-sww3Q41rK~m9DK+o2eS|bn~ha^nlRO64jYt{}6)`iL956p+~|lMvnS8&iK8}bLtQ;xax^wKmUbSq3Klu'
    b'EOjj1hZaHKH@uBE-67`%i?aN@;S$0L+EkYkUc#fp9Z8jQIls9zgdBs><({gn&4t&J7EEmwx7V>6D?Bc__kFojEHTpC9G<Gz`Z>fq1epj{^6HaReg+4f|3`5)'
    b'A=2doG=9sv5Yk1i+6SgWY!LMqD3L^z6n5;57b(F6?W=Kq`O}!D6fn~DQypXg;m_>q*qzfZOAaj2LgUcrS1Wa3=6|WyS4{@Jz4@1;mbe-})M?%JG9<H!8fo8I'
    b'6CP}(#VrG?TIClliEj;7ytzSAky4Kin%!PL=Ey;ApInZje9}V9qdu?R6X*t&q$%8u_*`7GPUv`4_?#ReDyXJ2c)Y;Y_x9i@tA;2pFCP_l@-awgz>YXP5Hue)'
    b'h_h8&NSVO+4)ByqbglxGiEZ*L^M!OSK)9><fWibt-A>0MSv^@3i%qq!@G8XO`<mf)Y#YM65J~@Dj0KR)H_fqQTw|v09}0Y)sX*?PRquK$4Oknu4uK)szJX7j'
    b'8;qKJ&-}QkUEaQx+!)?SaEP-&a^^mJLJ)}>r7=%!lO;IU1;nwwufTMgwl4!j#3-HQP`)JGm;85$mNW`>aHaGMIdpcuphA?K@Q4B$!zi}bd4$j*)#1_mff3!-'
    b'sQtH&9R&TKrn*0IWz<6cG!?vX4Z`r@AV(JGK?aML7A9;i0};cWEr~vsS0mP9DmWMKVE4Ot#0P@xqPLO2+c_JndkJkBVN0kGJ2w7Z0{zLTB>$PWy5T-SPr08!'
    b'CUXDcz2S=`tc!Px90x0bgH@?hlf?i4nkU_F1~~Q>E>VZi%wyx#yg@~fd9Ye7*@sXkP6E-dA#?fZbzjz=plXel!z1#v(aJyWi1DZL_YN(-RmIo2`^k6Nsi}bE'
    b'?x^ZrGjp(w6I%65=u&26Nf*U3v;|_#rgqo!F^-Lqfc3f*C+UEBC>{ftmGV2TH)20}C)ljdh}O7s54n6#k**;nHHB=1mUDodI@)WmeT6!z?Tre2pQ*c2p*7eX'
    b'Dn;ohKv~8j*+1z&i+s5Y+V+4|3l@Iq$yz5YBL!l<pT?%<p*ii6#?W)p_%^_pQ|UFNjR7<A7&Gcgz2LroM^Alb!ep!C_8{(_J(-`5<8W)@6mjqwFnqhQ5{SHy'
    b'c^kk%bF*u6I%E+qZRD%}-Ny)Vts7oqvdO_FxChJ}WWlIy`79w`1F4KF!KamiZ)zwkps84svizKa7q%ps1E|V?35{qMA8N^M_-8NIF0@5x!*N;MnWS4m6U*pD'
    b'ZF7#a@auw$&B2!cUo$<kJ%Xw2LGxKZFg)B3Qb$v*0;(?zJ^HkOAusjA5^-UtQYPVjejEdn{$p2|p}xKH{(;VeEqdq~Qbzdk`^JvPKLI1)SZ4IW`RFiLgO}~_'
    b'#rfAH+#&suOZFE$@uteYVEvRVIlD!K!%;<N7y2^&e)db>PO@6<`H$!Lm$XwTa?Nk0*?xn<BhP}&L;C5_*+QxB9W#t^5kWZZl6qDnB)`Fnv%+;^>jYelp0#xc'
    b'M@k=9RRVJ5<pO(WugJ=Ib*y1k%Z>8asErr(N6r4+Shy?&<%TjPbLPfB{-|VKoa0-BC&%rY{V<l~2aHejw7Ed$a%Gmp-k+43a4yA>dRDt<eigLG>F&>~=Bb;s'
    b'Z!o{HOP0J%w}Uj7isT%vsY)P#i~ilXhon5`d-f29R^(>;Nz;C&#k&sKaD3r_2hVSD&#~m#`q^{;DLV%(bebdS$5#U~W;{!J-MoxRklGFupp=PZJv<_KX60cD'
    b'm^t*%bo&rXYy#|~{&SSJG781hJ!e26G(f63$*TyH*~ZcSvyG7+LhFUz;lEQAa9Cf8O7*!E!D2h{TtFZziC)$37PhnNdMETQm*Y$_-3eS)g$!9VHDr%!8PLs{'
    b'aV(-E>?+;&{+}j#<en1~mr>YS;*TGfS~Y)=nj*6V$}OEl`AcVZjT@6q+BWHypDnV*z<kviNz$Gv;i!#!1sijBk*`v-1i>Qu`eP@>VL3K?Gi0-rIKC~Q?^N1%'
    b'@ENUM1DE4^GB>D)k`sEfyar!F9^y)~Tv{^2mxQV}le|(o;DbSQyn@xk@OU-}JKJ0v{+q2SKG^fGU_kt;g+v5<IgGlW_Cur-3+`$Ob6uV%pA&9J>a1f@s{?zM'
    b'__39=$vEWALg<jz)@SBB&;-Ka)B*{=N=4naV3l728E$`zvVfY6I5gR$LjL%PHsEVxFFucY?&n4W>&Np-`UWdN`EcdFO3ti;wB~yRPPHMR%<6NnHiO1A^H!{h'
    b'FxZqN5W;7$YievV+;zg?gj?j6qYv~>DsFWWBH7*9&<&()G{+<Mt2Q1N`;5l6X8?6|WJd?OvPAeV4M!?)g~BC@p9=nt59TqTl+s$%q^lZ+hZjSas4uSQx>1xW'
    b'DB9jVh&enHvamqdai~<e4>yb>h(kB&#{s!mT#?_It;KibVW)U3T(Oa?I=g<<CBYgBXH^D|rY;Fu5J)QQj_h6cG7*FFjcm436Hkom!^<MTV-Ni(Cf}3$eDBOb'
    b'Td+_(*FewDgWi@bY&VGyK8mTU#9&#G50aJ4C>fDwzcgC=glzXT`Un4!==Tl~I$pso2C^y`<=vS}Q=ltNrbT?b)8^GgdlA*gB1s^iBYz?&u^}6(O^TW1t7?VB'
    b'vOU1`Z}Mv%^anH@5#>41z!zQ1M&By8ec>OB8k!pC*4n`1y+@#)333~4Hetm#NOwkVRtBDX{f8l9q*RS|>MtQ@Y`36KsJ8EOhZG44vWlB*P>QxDLMw;_7g`u6'
    b'utR^2EDK-kpsQh)ebOY@-<sqGq1fYez52D+ICHXv9e;Mj_Ct%7))L4yAuKaq0H>fNKM?|ykSoLY(;15Z1kdSb=xLgYp27tw-;Pnaakl)Gx1~*D?UWHF*!^3N'
    b'ANVCAc=;zaK%bAyd95mzC1&X!sx|+RfZR|A7?WIBRmxZoLlUDWvW3h%bgc1oJ_wb5W&|w>3nPVE!lAGyxyB~aS~JOMmz5-3ij?reUsMZ&E(1k552hyYUnIFI'
    b'T4fX<`KSe>R!&s7R9(l95a>Pu<d(#q^L*}c+Nk_Kn4@vM+uV#d2kW2%nyK*$7ee=AG!O9=Gxqi(zyvdKg##_+#UplL^6bGIa<+R3qpBbJ3D?5i-RgId7^@9U'
    b'%yG7uGs67bGV2rt7&Xv<e1u~D4V{m@eN~@nQA@c!{w;3{V9VkoX0!DeuMXirV@zb9>kcbPq4lDhd9A?ML5#PyHZQkzT89SB57Ci#rkS7%Xp8mTgP)Nq0)#_#'
    b'O^ddcB%T205HL#6VACt61hD5#^?J;KGm1WoO#+Z~*)m$Zg3gLG)V73+6jo}SzfWKQ^%h=oJJJ<qf<B!6fcLI$4H+8H5!qtJnZHGUk92(jHnd3uKS(jJ2W8RZ'
    b'18tyFqsiosH;z`{k^b273Rbli(dbuU!qQr)dP@lKUi7#xX<;^bVglF=xr0?6RN>+B#Utvu<n#I75>(Ipq3mBstgud#cI^A#Np|WEBtsCWe+&Njmfa4Q!Dv+9'
    b'zH~C;vXjAZnLK9)xFO(|fs1ln@A@7vVoD<L6ufsHNw``1RpU)Ukor>Y4V@j;1V6o_w9Flr?u>ZA$>f(qG{Xeh&t;kkNNL^TD$9e~%OmFTa=b|R;$uszA`+SY'
    b'_s}Bje{cW@$qQJaTIo4O-hMuk&7Pb3+>Y<!si%V8=kWXtOqFZuOBc!7fjY+%>BmYgSEHk#`}!#K<Iy+^3UTX>+vz@fvPI?Ii^4fX9&o-f$$xkdrrH*>`7`;&'
    b'C;N7luQaxervqQ`BsjP9xH2%I8qd*wa5IVRzWWkgZ*7w7^u*y+l^SifeP32SwAw6$-2A=>`wRao+b%*v(}w|fX}MUYFs1yr1Jip226@y+31%1jhAi8ab<>aP'
    b'o`~&YB=cPcdu8^e)(__JyBNptCkW*Y%X>?<xlWa(Z*}XE$iJ*C-`k7hnI~L(_%#f=Zo$-;AG65G1#OXb$FqiuzgTlVtQW*`Koda`kt<2uh9Bpoc-~mT!!pX*'
    b'-ks1i8;*m_PRenr>zV0MRvSKIP?Obbwr{2IWQ9K@bnwDdgh-ja!+HqLbKcjlEeit!O|V1WU>N`h=^O6u<Y@Y^zm8T8>>m_#vcaxNL|YveVI@iAkp5l(UPs6A'
    b'i*|X_yASC?;rrF+^Ffit<oyd~+;|XBdjaU9k6&un@58tOIX@L@We3<}cmWcf5O}XX!vSF$T59ysk(Uf#phCG`+ZK67*<%)uU~<=-|I5Hsl73g}f1Tsy8DkQC'
    b'8}ZbgC+nMVoFx(NR%os)=+PGS-x#8l(B;2|ldl|1Po%U@a?*AP<kQbwBp>&*N3es`{o{sT_H1STi3;jk2a3PoM3qs$>YPS)=LDNdHOE=g4GbDhxL|P<Z{33z'
    b'f{%MWq#6G$Pj3WKM%K|$Or%~DAfel1ok@7%|IJ`E=HT(9aULzi_Y<Gs_1#GYErHgrb`%8X=vJS{Ym2^DOLY~pbE+0pj9bs`2IPE}&X#yTINx|ngsvZqN13Iu'
    b'Y5~tZ^`ZQlBQG?;vinTLrZ!e3i3e--=T6t(x#_eUVZ;x-BM->LrsukEc27p&VdGU%#&-7xhhO0(Q}~Josd@-fNKN^}>F)7i3!r?6c>|mOP_^KgQ6=%Id=GI7'
    b'OB7&3x)FkOB;>~Nz($bz!=jznpwDI9Pr$0y-~8zMdG!M^Krgh?bv82sU-tP2-CoRwHHHaD9U<&sWjsA~us_wcRhb3duOCz8<*%+#;2t~|=yy0&r%4tpkRQ8@'
    b'!FUa->eitvdr1)XH7LU6Vcj%Y?bws`$F&HFgnb%ijZ^=rK+facy6<c!vjI^C0{*m7w6IhkLv{k;+LmsyKE6>VxtZAJK@%UTQxf8Fo8>CyEP;uz!g&#siD)?r'
    b'@-Igx0Ks*&9b^IpI?$4wx&YQQE7w-eGJ_298dV@Go6J_|CvHWcItx7$y3fAE0V09>hDX<)I!tOKE!36CgBpD?U-&lDJ2np0Y)TIc0=;T)b3{J+u1Tw<W31Ho'
    b'*s}xxNs*n=`$dtK3OUk#r{}MG`rpUnAD&c5vui)XG^S}B%ZSL?g3m^4XL(X{q!!xfhDmxgZTWHaFLQgDQf|$^5#@tt@rpWvt<os9mHtYSAQBQ5b5}@m&UfjL'
    b'3~swlU&-qy!g@Q8Ttm)HwyBm0@t=-2DL*U?InMG}2Q6ONl4KY2chP64(5WgS;}%NeIR2f=c3P!%@^$(!gj;@d;ynnBp2VsO#yIjjg{E9lNAOR^yMdG8ZK_hw'
    b'V2{E(%nxhbcURbpWq^XEdBz=ud!9<r$y^flYeTmP&0hAe?+R$ua<DoEf|H0vsk8#izCpG26Wx_dR5>1BXp-|y?et0jP9najC|E{2Hm!3VdTEv)(UjA(*7n`1'
    b'A6y!DrBet@_g@KdBgSL$dL4MQpGya0sBI;H<1gjLM+0!`+_wjLrx_;PIa~6UQKBCW*dhbDx_p#$1+!P68y7)YEG5x+ncYoMO!a06>*E=T@AX^M)>Ro(w2#1('
    b'^`{7gG4<`+B`kQ*{sOUg4zCwmhbS=6;;8YziO7?y@)*%okHly|8chT+`w!!8S$O;fja~>)x9K74tc0zq(6%T4|Dncs49?I?B$pWcl2afv8XA{84ELDYaT)~p'
    b't43t5Z4RqW*VrD>Q9hlkdT_(PKw9WWe5UY+Q^Ii;4Zd!=aOtldzqdI8=<25-m-tOO`43@xpOY?X)N@)+K$3tSljhM?IMhGzz{TNgO9FVIHZwFFMB0ep@oHhm'
    b'ok;at)R+C_G8aGZn{AqGUADduD{v)QEI4CqT!w3YK7{A`pfL9~Aot{%L_#h{zO2y3X)J_h&o8wZ@k}(_Vhl~0GYKmv(<N*b_O%%c=UqZAH$XSf?D>~)l1J2a'
    b'#VKh`ASE%Ah?Q5By$+`Gd@|6aT)$vs>(|lyil>-~qCN4uc#SwwU*rJ$4J+^ie-?~nnuR5?q;$`PbN6ps<Wz3bcN={+52tn4!5aBy&BJj|UA_)p02$dpJE_<O'
    b'L!J;8lV4Evy4?Oo{O7kyRcz1m7AqMOz7B~Qrk#jV#tWo_guA8oDmA=RYL^Iybr4VssO8`4P|3Gj04&44Wsznq?(m}M{WO6!zI!S*d7L~Wk6sGIt#isgGA!ND'
    b'5vc1$oP*%c_KMS3-x&`Huz4F3ee?2fD$;NEgQU46558^B1q)D;#X-p}X2m@|Nh_9k`QHDLlg~NZ?;zbHUYfF#ii=uYay$61^0j|HHb`N{QqwllmXYL{vZ25y'
    b's0d-95pZ@uiz*B%)6XurNn-c1sdr6k5~6_#5(jhbaB-d!7a9t0?!VYpaq}2lxCBccE%#@fuUiI9E=|-UJq<VEEzoH@cAaLb-}rX0{1=k(JF+R0cYzw>WGB!S'
    b'ByKn3V?bnb50N)7HHqz@Jgm|<j6<=C`5lFfO@$!rXbMnv2;Cw9Ui853lC=DO7LvmJ^na&7=x-c4`O*sMO`RMrT<VWeY}VH=m-e8<SZmW_n6Q{_AEGV@j?7|E'
    b'=Zry^T-+;n8WnHc=4ynC=fn2>?4m{V7|*?q5snxIrCZJ}+EfCjPRKg*U27r3-9pcei?$l_nDSf(%NAE9-{JxU9op~ycVB}Wfy>bmXm{CVmWQ)v>tc-;h?+;?'
    b';XqxYYg+A!ySS1fOQDVej23+DfpOsD5}VDCGB$lTVy&<oeT@*&lI#PFA@zNr#XfLvcVzw}pQ(@{<?WTXd<3#a>zuc0G|c(7h(@;l$#L<V>csn?k#w=Ehkf6I'
    b'Cq<Zc0cFzGK6+Yf?$vG{_jsSoTlRTF<sovK5mGVjIHgPpquzs9D#<nf)Ap-o>Q%x0J}c3jP++*O-7XbQ*c%<Ud(k4WUn%HYTmnU_l+reMXK9Y??7l81pLhsR'
    b'Sm;t=W$*;4@2^4RHwlHdP(jL6=v6ix%GOrX^kr?g`QKo6#G2%*!a1q28C~0)%CPODo-DPk>`8sLI{lP7y_sij9GYs=J!KxU{R%!JZKApQFpGk8C=WKMu|?<c'
    b'U_5NaG#)70Sh+x}Oj3^}W06QBo@&58*gEgix4*WPa4#s7(7bZo5djesNQUKd!fjFT;6MXd=fd-6is*yD&h>hP1QQwr_9~nTQt;fxVL$ua+}<tg3P{W%$h_>h'
    b'(c^Ui;?)lzbAQuDZ&F2lUxQQUVJWj;dL5^O{jKS!!|UBoM~{IqG<So4&Y$S_H`>y1T(l{K1q=ZqF>w*hdwjdPmd9KVkR>VbNasB^d)pmo&=t}8l>I1?;(7jr'
    b'3uw<Kpqx#dlo5#0YPaMTjgA<N71aeA`iVXd(d8*Q_}YKop!sq=xmUq^<9Li8|Lar0BAPxvTfdna;v?&pV^I}IPW6x7!hizswM;MIRe_KDj8}0%Z~<J!(4Q*;'
    b'D{Kso&7*>3N1e`_#JzHoUajTD9625jsRi)q48$bTOUMOQm7Uu-y?nIOxJ0WYxix{EkCJ9P!Qy@H9%Hn_gs0=Au=67Y1{smdgwWJGVMa~9<eoeRk1sq;bAq~i'
    b'mJ*)rX3mFaRtDN*mu|h@4=g&(_N?)1k?MVKD%#y|fQBB;3YAW6m`L6_3y(rDoL1sEZejd<7(w~s8c__mcBh+JKItO-f}n0}Imhm~s%Z~=lay*%i@~ED9khG8'
    b'K<(asf?e;UwHyLniOf4`Ar4k`WNyh~T~(*EU(FLm<Q>4%Ng#e64!n-={mHZded1w|!#O&;I<O_;CP$d{*Dn0)Sf>NZ$tnY=En&@3(*Cs_RLs4}^VTF|9&xZ8'
    b'I##8{MxY0<)>;XbK$-}+i|x_ebk%qj5mGJAp)QFGTZV?l8l8f`6tENVCzw3!n*pLU_(BZ4ulQOgIzw?S&|ln%<Zjrs#ylAnevQY(@<13FBMK#N`0;Ajs>2=d'
    b's<hgY>k!EJG}bdKxeN5wUKZ|<&W&aX+^=U35MG()pYc6o-*%`dMxko}*Yt86m`yiXUkNhB64RSQmh%8y??_?5LsZ9)d-r5(P*s;Rv{4KQwPEZsJ1W5+zN;YZ'
    b'D3v3#`Lr=f5;?MSUN$+?$Nb6@7@xTLx!esJkm-DViHl+SIe|qW6tgLdq<wBREtssEQtT9EKf_U~8_AzhDs*;>&b06`MTPYwMUkg!q<mK>{7wS|7JNXHEnm}5'
    b'E<2EQasJlA{-!nV9Ye$J020so(ZkMv?e)kw<0$l1fZ6vo5qkex5;N{Tkb2)Dc<ccg=K39e%^`IfK?F2xdeHYFLxqSD3?WX#9bR#dZS@8y;p*I!$PcWMGk|iz'
    b'8u^q}wc+i<Kv=!&w?-#i=$uFJgATBL&_;<b(<n(9Uq<J4A*y27?Vkjo&N4G2mZ_N=j~f{0-=wREZ^3P2y2yFW34Iq4U&}jNYwLC7`rjX@UtwZUJZpN$nwb+}'
    b'g@*pA9ql<g^rzT;UaWa&B8<lXkNG_Fcp0rT-bwOd*5AQ|g)F5=!W@oWHWf^yqcydzL(~Y`BBKcWnktDuXrYby3-@_Z9b)2H2e6|3$XZRK(prEVkavT%#o=fz'
    b'fl@HTg$}?${CH6*nLa1H^QdOo>F(|RCc$|CjlEOyci5-PqB42qj;9X(J}{}I`<)j8?5VrexwufoQj7C_yZb(RG7MLP(KZ|xL{CMpbIJ1dFMz#)N{J2{&bY4`'
    b'5^47zs-OcHedcPHH4xSb$Spx>0kx_AI|l-^ApgHw_QR%D(5-&i_OJALC>sIXX?bg{H`OyEEYO*%-Zf-YpKb@e0~!8ciMW!?%e2wK!HxW*nMs2vvgLp*%diEq'
    b'?aIB6jhwywQyJ!(?hLbbd<Y(uR=IdU0|HRKMq;4Uq57ou^cxlNLpn%%*ue&^w&DYpR1`S75xgYJDPyy^gR22i%(il5y*0DzaqQA{Z*}1@voXO>P1I~5K+EiU'
    b'taJL|c~PmVQB3_!qTfmXC;cvY88f%P?)s@Ub%#av&|qB!gq3hwP~4KfJ<D*hQDq(q_kB3_&Y{7Ks%X?3$Wc?Nf+1$wBj&`a<G>?rE6QvKiZ-Fgc;hV4;uu@0'
    b'lN|4!wD=uzu0<U}k?<sfLZVUHPFxPL8QV`h2VYBo^_m2^#Ku*3&Z5*znUb$^(b3Qylf?`S0<jIr<Hb$RnUUkHp&c6pVnEHs0cT(xU-Mp!dA!AvXOEbO&rXZo'
    b'WloN{FS)QkvE!Z)+uoWUUClxwidU}pg}B<LMFVuk+<uUt!Fxt^EY3$-HN#-y%0e8*poau|L%7n3ViT$;6W|&@RWcAVQM0PfMh=Vyd?u*;$w==K8cYZ?Gy8D6'
    b'-+|_^jbCt&z@Cx@EUg`0w@!$BH7ijEZ@+z1eI)1GS_|bX&{saioI_kd*@GYAk9J`_1a&nAQIo?~O^aYoP6z^eK_r@c*4OC>v$*la6mN{Cs!&sR8h3kuU@~W>'
    b')hXz|iK$(GRXzX)cxI5TXVA3pl@-cKaB57Lx6NjduG2j?mtO_uTb<mzm{}3h#svKRjqk3g!cc#Ki2?9yB&rfa`zkB~$UslNa|<#xB~vl5^+Vx<r5a4Jv{=1p'
    b'o(Xv=&o!KFUi6fSbXGyQ?XPHlM8c<k%JkhLQEmo*2;z)wrm|zL+E8ieWnQW(?Uy?JAl$LjvL6D9IY&U{34dBhY;8TXLu-rdobja<jPdWHaX0zNvdDJ4iSZ4G'
    b'ef<~YZ*j2in8uQ3oj=M)7yT-hGTNUGj~}s9!~k9WJg5i1%+@33Xol!3usBIt{bX8ZIkrlg=5N+vl@?xVdhDZ!+^&cF%uhu=Ez{i=+f*|h)%l`0ZQ8+&nm3Js'
    b'f%;th(5T6Cg@d}FropS0Q&#J4;R-35%Ca>x+=vZFS@~6t6>G4Z=gA+PCJuEYKzvtq>ayr*O+DO;j?AJR!CsX>`|CsK1%P;q<)A54M>obLZ8H@*wJbG5>I?Tp'
    b'iw{hUlhXbVd{LAyO?D0J=!<XK_oKhUg#qp#y}D>>s={m!+El)}n1<58vvzu`&)&R&+EKvE5RRE3?A%FiwRh9Fp=4dbGrwSt7Ox0gx{2CV02)qih*HaEE?9Q)'
    b'ft}WNkr5VFO}96Heq<&u{LPMkEQ0%I=9QS2?e5-!BkB$;^>;~IXC3kOTJ1wb{k)R786(8nO99R7@k^v?UwS^9I;C5NUZ8REGQ8i;zsb#tdcdHZ^%3V@2dfOX'
    b'2=FP`rtf1($+L#x0YU6``q*-P6F`VFc+(%Vp;uUXI|0Fa5I2w;#ePYqAzp}YM~*YUTgQWot`~(8J+CFU{b$Q^(i9%pJHWZ+A9a%ZHH$aMmx%fBt;e<(0$gH|'
    b'N!>boS~B~vG%t}mons+GnL|db?*&#&O)i9gmljmaT)}TCSo~%i^<SB?t0X%ynZHTie3OvQj;7}Q_rV;VFVt(-q|uPvZqqq)lx<)tV}ORGzG<%N_ib=0n;nQs'
    b'!oPds#rKkK;gK7<Irf?`(kxHLZbzDJBizV0?!S&}6q<8-_3dEM8my$|&qP4Vo@4`@-qq)T?a8G5roVe=#WbD2DzumYuc^#ueo?7=blZMv?$1KttoQky&@fz%'
    b'8WUNT6vbX)A|Z(%L>>|78at>KE8uZ^-}wx~s3^30ppc;oVjXwv346W}*aP95v$OD-0F~=Xu@#>Ykw>x%^qEeO#<ua<wd4Nhivc0L%%xv2I6aCuICM^j{J{Fn'
    b'TbDZViV~weN-&LUo4al-LNE0ZrxJ_$K7nZuqoGR?TrWn9(N`R!#o7$QuAFL3;5Dp@zUX>9Z6xMm>IrY#{%g<l=!`_u=RyE+VTPXl)RIQ?<@;omC*$JRWs3HP'
    b'viI$-bOeegqLl63wwHwbm3&efV0eYFKZ}U36Ue%NA4~@=k3m~vn5U)kNgjxfH9WCDbPL<?G<WFr)Q61^Rz`4x#bzLM8%9eBqja#2`~4%vwGm>Yj8_2)8yDcW'
    b'h7G^B&|HOgaA*}V!W&bmllErEylL(Yj<Vv?*1MlCd)wGwS>Lp)%7Ts9HDP7KDK6{pdfDPtCrTQUHgrcP3P%G(tCT#te|!&}*n2*rn>6m`?pU{sacJmN{Xgtb'
    b'kte92=uZ}SA}q5^4<gFy;!dj+%3d|XvJQz=?VDBg%ipx5oZUkRD4|h>*>O35g?wS>IG}00`<P2GT4}*~Q0-dxJb}t(b5S8mjp2pC2F9#7enNlJUnn6LA18kq'
    b'I43N4W4jp#etw|Xdo#*BN?MPt6I&xWd4v4}g#U;olo}XcwI5P+dMa@5i&wO~*2WH(Vj6Xn(SM0`;9IV7^u}4-bGRFJx5?vp9h<}&J=g!Q*Ny7s6{coP+`3rR'
    b'P2^jvZfo(W^TZubQcy3VOetb+(IWDN6kVQVH$33Ub0mct2ZT(O8Z}+0(iz2ktt*Y%SWDC<6EGMI<rdv%k|EWKIA-#(T77>4dK>ckFMUz^Kb4mdo*ETVa?5We'
    b'i^_|D&!0H%a^&NAta?wggJkl6neJHLPs=BJvsv9so_(|d{$3jzPvSL*w{%5~0jV`k&jdNwMCxNzUc{WIKQ8PJvJz`kh46TET+G4vD8xeS#M~wVk7;Q@)**ig'
    b'W}r{#asU+=t+}soUP<0RT$>ZCi?V0xU+%k>8%;Az)X5%72QS<NV3UP!YaB$Da|s>U(i`dRkm3sYm<92YHr<MfB$7Ofqtryu$jDEY#p2U6VzXTl>LZhz@Mv7k'
    b'qO4HF6<5+oSB(;KF-?Boc}<(I1>a$K?DeJ#ocL;_DzIT`KEiI0#i1qMJAY6zni6DLCKnZHCb9%VW!!v*7-3usyMMc)fQWA$6(2_;=ODvpY_e2uo=?ADkr_`u'
    b'4ZuAGWmj->knKST-mPrTh9w7z&MN^#c0$!C7<WfoCK2M_Jn08L@RPI%d`urHG19m6RB~&|Nd1O0ctV%q7?Nl3jhU2pI$gkbl;Hfw0C0UHv3%v&T^Df2M=ROd'
    b'jS3&n7$?E~7=vDCn1sipsX!!%N&$^$lc-b!wLXuS)WSnm(eCM|`?SBo0j_Xj;Se+Pvt#Y&s>iNQdY?Y!p=vfE<b`2N1?)A#Dg%1{rPK5mtjmxs!vXGCK}O4Z'
    b'2nUZFsQjud{`G<=T}blZm(>?`VQS;-o&Uo+#1W1CO{YDSKmAfHWeM(6<@M0-<rNb(Qw|#hO?Dtn&*pJnXpT%Jj><~~WmV;rh1-nbvqOHE!o1IVJ`VCBRi=CH'
    b'vGLBMg8}X9JT9p%<h`yfDvDaDpWviETu6IQAbR7wV0}{s?pueZ;+kV^8AYLXdt4Tb2}(fuBp&V>yb`6O2+vot^<I|h3ngbi)5u!hst5v8d))u>6g%XPgtX*c'
    b'hD1qlj~Te&1<>v<&>~0eL1qn@Vf{#4&CjdOFaP})OwJl^t_N^SW!xqW#aUZqH~0%8qD{<Xq)kcv-!KcvWOAGf{>q?wAoeFqt^vg+&!_u*5AUZ-kp@lySVh1?'
    b'3k89|X&x#4O`k0}wE5=p_Os$-Pbg%Tal37GV<DEsrF4Dl3vE;$mr>U&u5v3HrzY#!yOYrU$tmfWP?KKm`T@F5`m;C99U#*Gt|pKOW1_IJ<hWl%vO@)w1MWjG'
    b'YJ061+vUoBhhD2IGE(VzwQ=;!ILTF}vwws;K5<<|x?+c|TZ1WON9wewTje?|+_4?n4*Wad$FGl3(@(VZcdED;GaYXm#L?+@C7&2$*}GF4p9W;VSJv?@g<i@L'
    b'S?FFly_AE0Yr@MNe4vNZUWMB}o%snYt0|nCK*^AS2|__%meRx@h1Znuy!M8GKTKU-i)Da&hVs?RHR>lQs%>qAZ3njC9FowHlX%0q#mpFC21P9ZF#hAj8#yRF'
    b'9^eaH#Qwx=;j|Y?o?ggwm#snvZ5>|b0fsXUe`2q?dQpT+9MAWw!e+8jB+D7=0zY~3vNKjz1Qn>CSb<bG+6;gTGtSjF4_L#AqlzJa7N09dSITgvEFMGPD%JRZ'
    b'X*?n$0hu~1#@kJKeewnr%1~-eH)U{i>VOPIdk>BjL?e_V8aZrO5<^Cs(nS*w?Ng+a&8R_owU%sIVA07=d;@uG!ViWtUvNSKoW>N@r|GLr(z$yMC$B*mA8o1u'
    b'I_!fx7Rts30tzQDWGcZB<wcz6pTpMFkHL;mH$MrD?J|@J%4yd#As@}7;G*%8<#Am9HFTyb30=Yrjxo0PW5O3awXyz2nV^_&rVRQgruHcA9z%&)!s9Mw)06(N'
    b'8K7@UyITd~{kd5g>e38G@h%z2gTO6s1A!UT;Jiu5(hb1>K(oJM5Ao8Pgd?U$on3P=hadS<)l6EnvHX4gq3cIG(QDP2<2XX^KWwmW_L4>Iz@6w*-K)WrlX`?J'
    b'+~kZbcf!f78OW*ebX9&28izn=(rinIf|36dgK^*sN{_B!RqU;%2sLV;wM9u;s`LAJgr`d-uKv0TCsNyRHem8JNL`~8B!wNDwOab96Elm@ypx(tW(u#h)45Tv'
    b'ADW9zNRa5%a(RHADk!55cK9-G8=<zH5SPO#SBEl9DbM;9CgjE=<)~l6rQo$t3${ffVf?j2VIN?Xb^7{S(_WCw!hWo~X%V{NGdt0xXY$+5b6lxMWSkwNDcl)G'
    b'A>H^YbivKSTKu4f$4fsY?pHWPvpa7_!P<2PpMt57<U`k|uq#MfD}Ym{A`QCOL5RLb451^D;aER!lO4{2bYNijYllkZ=Dw(bnMcoV@5zRws#hWi0a$nBq);iJ'
    b'nPG=p(cSN{&L}&^0?fj14M4H2cHt6bO#}cQesed`Ec;ug<6g9q11?5@`1Adk9uuN+u;+7ShV0fsTblUARsQdGx*938vQ@|9!!ED86o)ahy1^kDoKaR*XA2mx'
    b'orN4BtyO4$+J&EBfO?(pU@M;1-69qquWfR{zhtI^FvIFXNBlZ#+{_r91|=9u>PBN_bz7|(XI5<<5W)iP)NMgowTW#A4J1j|1Tn6wp4H5QO2RC~1k=(W5W|C@'
    b'vrOGsk|1KgQbjHSESMN@P6XJ1=E@Q4f$<<h_zU+ThFjA#5q_ph$!HW#cee^c8nG7la{cl0(JQpEKws$m&_4rBY^+d;xN~rJ+z6%I#^DWjoWcm}4S}Rx4<oVv'
    b'UuQ^6w6jW9cdBM!>iKH<7}pd7GXmLKE(!^-Up2dw+-S~~2XERc+VK^Dtq|Gr^+<#%-etn5UXb!3d98B0aImuLREcwC=|pN_o+yCsvXWRBJP)hExlST_Dsw?5'
    b'oToXz(2!VJqKG&EJuA2~S8BW^?vc6feKE9NYB=4sEL)swJG$|-E$ue;m5XC?-N+0aU@y+27Zi3-DdSKe;%r;r4M7;zplrn%cKNKO7sSiw|2EWcodcO4xwEv4'
    b'6=2rmgn6TnR5+*?;{!)LL9BWcqKFgWq!y^R*mYQO7_Q*9&{mgz-3$s|3D2PS!U}zZ67)95^(Bo?j^Sx-Mx(;7{UFxiu0155l!wG<ToCo1!mv@JDu70F%F;f;'
    b'+`X|>^({4xXtSXKyUF&e`bE6Aayl!XX3vLI&;kWe|25N=hQQ#Xtzi1rcOHlgQlDL|FA%oua+ggdH@lo%|6|!Gw$G`{Dw=*M=dxBwPd6f3^aRie4#H8D)nY;4'
    b'E+-GLAGlF$KJF<vew(7o57<j-^mDeu9e4B5W+4tA35O)#gh07qFXgVT=vdMb2EttVpLkVYNLZ*7Iru7mVSxI89=F>jx>6YdcjJS(xzvUNrvL&MA!wzz6`1B9'
    b'b=s0%m1fCAPn_<b!(06kDV;#!)=lsTA2e+S${;`erZSccef@mY0Cg)xw{VzFo{DD|GJ$#@U1`n9q;jk|u1f1;xYg=Fhu6EMTSX?cq#>AUQBnsKD?wBFZp2$u'
    b'wGxl(8kMJ-up+ywS-+AD1bP+yD0k4ayu>_Md2e0%$|RkiYc`&({G@<q8bU5i*9K&j47md~s^G+>5ibh*62xltBA7%^bn%TEUE&2iy@c;Cs3m)s#YczSOa0r*'
    b')rgz>5)#e<-XT|>>M{rT-sw3!mU?@wTr{LK?}HmuEs;1aDR)v6*qQ08{^yC{aV=L4)ELqEsE;?G@)br3a)}v&SM=?-afO|_U~Lmw?<qzq9!?ky6&=gHtPELl'
    b'o=i4J(3*d()mz35%YsfUZ}9guOC~gnJ{oZKet4qRd~2M+5#+bmpq<I`==MQE8kdL-=g$(y`44vcUDy}&LfJ-Car+-N0@{k~T;@ASu|MY?nBbHD;0Vf|&6AL!'
    b'd7O~-c+x`piCm_(mY{ordhXL?-VDLow3p)_oXRB|*&JppZR^_2Nni?!sLkfeP;T>laAI7o$$9yNrNMnf_A;$Cj?PO?E-ee4cfSpniupa*J{9hMGjZVFM0qdI'
    b'T%;Ro{K5XU%cjkXYlqWbJX?=@>G;}82fMKIA_}I#9ybd}el+NbmQ=U~tY#2VStv5wdC05O;~1jc9~s*<SOj7%{xUb$;Eik?pNj#$S++;yMm8df%EHC!#)kC?'
    b'O_Txfx-ps^$j{v^O}3XnKY)kQH2H;FP!?Pc5HqMjWM?%BrgO}<0)cofyVGPULaZs=Y!!nfTR()2t22>D-k+4nUtrA#S-1`Ou^SOE+ka+|Q}xznR_LswApMF('
    b'9&^ezV@98CS<uTwX%WX^9|(IGXG;%FF^B#+x=!JyVTdPNz);WyFW}3rR-~dQj?m~unO6Sz-^EIX+XI(3MaZ&W`lzZpzHlm|^yW{z?Vf)}5-`C7lJ?40EfWFP'
    b'VK4Cs8tq@ZS$&TZ+;H|iDM2!zV~D5m>vUu7nK&xxcbud!#<-*fmNRQcd2Id3nwKsxc4nWvkpo6EODYh+KaVJO)v&<5u8!<$9n%LA8jPI@(GuM%$KNa1O&+N='
    b'I<7U5$Xpovm@3ihlc74s7>*WPeHmNp@9jfNWb{=*hM2S*oPf>cS5Mk60pNBK@V~_LR;$WT<lk{9y-sUXsAj3T3swnBoXBw6g-OW?Qgm|68FYM~sYgS#|2cT&'
    b'X)OMin!Zt{j|VSNxomgN{+y<0n5o`|PV&ysvSt@MuE(#WFMG%7458dim{D}ggB*a5LTQ~&N9s_xsCTi-Iw>BZ_DyVe8jzThLsy7N6qi;kaHd%4lMG1^d}BH%'
    b'VdHd}#s|hQ++|_oIyK?dC}#rasC0B>WH89XTyo(pS6BWHb!ydp-(Qf)ocSm8M9Wi|`Chy#K9tkcc3mC$PSs?9xa<sW=Qe{n4>ADSPt4YyyYR(ecHDKb`8wzG'
    b')YY>5R&rJgRmGxPmtG8wXWq6CSwc@_7_KAHwXiTdDG*={;Gj3I`Q}YdrnHYv%3YnU=Wns=7x&Gtf5O*C_(!4^tLpcnf;_<n)-<pvuHA^%V-0`<MvNG@mH5);'
    b'Ub~oe5JvRvT0ABW8Yf2S(-Zp9TNhF_wH_!O1HZ02&%K%l9~LW!lWHVaGem-q!2PZR3!4p%B^O37-h7kc#jZJgQtvpwMP)>S?$^w8nBR+bwp6nS1YlgA5mlxb'
    b'wryk3ezJJFRJ8=1-6^6;*hP;#&+xc2$`Y<Gw_1Svo??BR8T=c1|3s)!QEQIDmgR(AmbLA79J`mje+r3v3CtkG?p=EgHeECBnG1eLQ$fPHml`q&Yu<IkLDteF'
    b'?bPuEobuH%fvBHkmV4V9OZf!JTexVN(DG+SPKoGeaP3<~MZ7|?VfRlcg+T12Kk3w%bChF$e|n-hFKURYso7>s0uKE<N=QqJHTuKlz!rYfO1n7%!Q#B`^uq*t'
    b'lA_b<i$0K&7T6~<;!6<GhWamjN969=RY$6Hdc0d^Pr~omeW7Q2j^86=qGmilGmMuP7IJ@*C~{_}X)zJWgD7ZdhMxNn;7g5y2+x0M&x|~jD6V@@u*$A6-ikIh'
    b'k#$b}mfUFobsD-I_R#+Ld+~IuE0tc;ji#0(9+yo94Zk_N@a3Tijs-HH=f1q+e)?`~e21pKXMgo6GhdfbJA2jN+?CgFHZygYUfvJsb~Oxb?QODX@L@qCH0g`C'
    b'>%e+RF!CCbl_=mGRc0eo-QFnP6h0hG9ZhX`qojp=+Q|pm%ne+;AnhBS!sW;VXhSSvQoMZeHh1HH%^=<R{Jh``QofI$<iv$N7@CrK=2SZfFhlT1^no1-K@@C7'
    b'vKX=Cx(GOxMtj&8tBqC83ygJPoVE3R%3%j?vGen=YT$DVlLCL{zobpJg@Ytul~f&1-_#CW+ajPu%%XtQSP};Hmxo4B=y>Ry_gwg#k14TmmKnVU<+vZJ4lAk4'
    b'UO&hAJ25@i<Q5Bxx1~5IGWNsBPO<|FmiQ&T{ePVI3iCcob1MsWp5fBsP(DLVAboJ=dClGCKmvPkvCBl!y3aPi>>)Vq)T-K*=)(?V*!!!MgNBD;+P8f9KtOz%'
    b'8zHPrtevXn3EZSuQ3<C!DY<d+@jJ6oKsdRhACSV;40Cm|(o2!p@b`pIVjnjnsA~IdL$we0(~@OcLiS7)u8fjTz4#HSRa%Y|Y;IxVYMD#p2dswBK0m_VH&&c='
    b'M+=CR;Bcv3ew^q$GJ;P)M%^t9iu$r=2bl29IK&=aM$q_k%&h_zq=}&P7DLs=k@<wQL`fyF-xYk+P@P8*^z6hxq4)UU8BucZvW7H!=sogx3w8s_tfhW<M9Zh7'
    b'jgMoBUkBGl6pJqaP`P9G;-ucI{gB;7{ZsGe_ZH0j(v&ts<=H-6I9vie`xWWZAV4wv7f<GT<4zQ57+n{uJcht>B|?>0VGXIv-e8RK0|$ek&48D^P&p|2Gf)aZ'
    b'xQC3zbv=-gs^x&Q{~=l+SX6K9wZp~{`IF$MoCEo%M&@WsP#5FB&Sk}`Dm12KE%E)&ULF4Z>flzAP?|t036rdRCAmF;E(-^=Btx2Wf@Vde^{9M=X8KUm7D~U_'
    b'j{qnJt6&sb*QcNi3&X1woQ^t@K_YZ8l>2#iM&cWl(g}LRg+6iZJU7Z^m^8eV4|ln`8zVn6gg@HF8d$Ljm>}S}x%zWPvBzc%EhXP-i$D5D+Q^U2(_9OAuh(VC'
    b'f2X1LD;GBK12QJ<=QYEbZYsh6+b0Uhl8#s3Nn2^57tOY)Z`_@MAi<q@M7Wc?##6)CX_cY=Z3`5ZFZCixjPEy)=E`gQF2yKc;6U?e$%_wT=R66oX5T7wVY;C?'
    b'_ZhO?I+PFi^h|iVw{?U1nV7&6gk`_xTwhCo$GdWOs{IwZ_Gv;EqKlBzn%(s?8NA=m8=BUV-H5a*<XvWOzWga}vWyaK1Pni2WjW?Y$MyCnQ6cAbGraGXcxN67'
    b'+i>mDQ+O&Zw-&czk2R$4+RS2iq;@E4BXi|&(qBw39=t<W>%+q5{AcS&;kkF5V9@-0k&KL6-;fCWraz~|op*WMegnQNluU)B6x_dLUIXwpp(YViB}O%ZQ44e}'
    b'7gbZLwf$P5M(F^McumUC)SK>Z!~<)e8<VwCUed(i<o4%HQ~$?#80%x%!iL7gzRtyYIzyghFtiaEj&1`p@Yzsx6W{E2AG?l`kV-~>iZ@!X4m`pI`qIsL#M_GH'
    b'lNY!K?ga=QbY6qDn)9!0)##q1E<5ZNTaK*BPP>s7-y7KpQMtL+7VljWZIO4yO?RQXb7JjDl|Os;c4_YN>Pjkt<V9l@Z^g*wom?H^x>KIOAN|_~v3}x+CY|fl'
    b't<~-H9PSO7zABaooEx+Yux-Vm6D2}&I0prr{!a>A)1|W}e5q|u%_gue?J|J&2#c0McUyb5<(~ZX(#}fZ80k6Ok$z_Dtd^q1yat^+0r8tY$hrsj-s*{VnzQ54'
    b'KDCrwXKX`9qs<ZhXR>tXdiI}RszY@VW;(BRrJMkMDU*ce<rJ;!t)t-=Nb$b*a$y{zgc3>RK>mZglx|;(D)s<*@7V(VJEeetez3g0vfSkg>_?*+^(wx+QhaL*'
    b'`-*rZfa`<iz5^<jf`};s?H@`mh<9Ys%YTn0kE0Z{dN!n4lTFrtAThuD-tga0HJY9gBUS!fafx8W2SJzFA{<`*s9g%uvYoID&p7Iu{pWbE)K7i~B*YK>Y#TB5'
    b'x6#O<543|`k-GieeUD_cG^}o^qfJ(gs1?%eFa)j+MDueIiR;N{g&p7A8@4VcT&tRe45=#G_)@>O@Az>He;5f<XzqX+hB%2SSN9adB>>YlCsbP^9EWqMejFn>'
    b'Zh?NhB%;|>zepwCM)N7ZT`SD-#~pL8NI72~GPY|x7o3MduY-`9^Gx<21Kp=2d<hv1R<HHb0Pngh!k*WED(<z_kHS)TY6E;U`hjEtRUWQBu`t~^m1>6*Ep>){'
    b'RqlO*EvlecCR%`wC1_WN`!nDxZR$4aJ91$<nCXKRv?y#}i0IG=uU3i@QjXIk&fWtlGYO$B6FT#t28#=kd0AKUBSyIJJiOu_CUl4wl2QU?FoMLY0sM?D9vKiP'
    b'm<qaM9qAR!BtuTL5~VzV_#no3$|vVs<ZzqCzjwseEdsuLZx6P*=x`fi<6^UOOy8_+;mI3{)7IP3A*S0->kVnb#mc@M?L}pyTcC7Tgi%N2K(E_*2J=e^1JF%='
    b'_`H5++E_`LmoK%q0bCm9X!o1$!SKC2kyFiP^zhOai&E2FTLX$~<<O=G9Sx@-yPI`~c&?F;z*OVrf|2^9Bx?(et)@?r(&kxh;$Mq+1^?&^XJ7h0go4}njVy~2'
    b'1PvQCeaPin1+KR5JNATPhYK(}+;IZ15uNPY9(Yyf&20s{laPP?vkl<D6gs)<!Ec2P7(KgdA`2xHN%o53N-8?f<bDK<NfE-agpV@C1gr!BqW$N6A$Y(Ius(h}'
    b'!Y+6>dqQP8nI@$sma>qCF=JQd{&cj+-L@Lt{&mkNV|8nu4iux5n)jzTLRTGBp_48iLu>|mWOl<9Cpv>t!Old{xZ4z<2g|Y*(S9T?p}>Ll{}~?#BR%yO%dL`%'
    b'67a!2uht)D@lUOGaGCEe3Lp1()45C(C*20h{7Ab(geg&mxiL}76R7+v(bdUeQ%`v`4)l&y|5=LUaP~5HX4PcN$VoJze;qwFiy-#g{kfknhtOrjEsHcxh>teK'
    b'fG2c%oGYe>ObW<2V^{nw7&P=D-ot2nWWG<R4%s#MzV-Iw{K)iOJSJQ&)wI$G(~b}aH6>X5atLbgZf2Smo{j;bf02h>lWRxQ4;KAOCMSEKNQv~$Yts5lM$ZXd'
    b'403<4iml0z5OR~DDI63Qgqd*8$EDvkCqkaIXms8H6-E`u&|Ja^(h7zIi$j_%oX8Db2ANLiAvk8ej?r60ye9>=!YwO2b~pQ`bY0odj6%xL$d~Q94ZbsmaHs;+'
    b'<;y483h&FkdzQSRC6U!F8~l`s=wEoQI;XcYwL|orb3;fAK|;51jaW$DCgt&2yg(_c=<Tfqm#|r2ndY?SQUFSa6llsFbPt%);^N|O*;0v*Gbm#`Z8tp$mhE#+'
    b'5I)?U1SvHfyYR9zO&NY=-w0_@E^39nwwj234JIRjr`)MC8_Q^Zs_+(_RCrEjNbTE*Ei0E2S`)Xo`Fe=)z>0lAv2*zrj|CpqSLUO=-iD-?CXz+qZ@H?|;(46l'
    b'#Ei|K($>je5CSSMgqti!*#b85-DEGW<*eC~$1SYLHP=qcX3-)C0iRU^X4#5wMZR%DnOJVlT?4iVzamC)RfO#rRfUK;!XCAG|1P_q;*POHiyyOM8mE*RnZf24'
    b'QjXCy=Jn$qj|dI;EN^kjK~><Vp2ZvuscLeWvF;AWq7GXJ;T^aF!iHp<_VF0(NyidqR*;aM$0CkmH4g3mp=3d19#$ZmLZbnp%!}@@O{rIw$r_5MoeN71a08v|'
    b'1-`}9E1v45%2B4L-iM!LX$zY)hCr6xMWFUW_n}G<|0uuINT~a1=LmfxbpiMT!hc&Y_0c$kC{G9{iIKX&H2kIs6$F=HZaZ?y0CZ93uHVRH5!QBW_Q2C<ko@v^'
    b'gx!5|B5)V;*j~ZXA(O9pi^|&j?=6=Vp`NimccAE?*<E}7?-XpOf<kK8+o8`+tdt{v!E~HBPWa8%R2Why7=!FD4vw;XeUCn(LrfWl-QtLOv-T)JwDCl4nRU^m'
    b'0B+c!UKf^16ARhf8YJw2v<rbfl{{5}by=O9itff&Vaj*vk{f@<O`3$-B0j}`KLlXoPBn@rO=zAfm4wXKgo6$w(d~Dz?q%)bmF@3<t~nn5F)iIEhD<su^ij@i'
    b'mpy{{Ae)-^2DhvV)E@)W+HT_XNzj_Hb+_;`d@2MWZ_Wn<dPaD9)UZ@OsC`Ej!S)2W?B83Pz~u&(c%7z{R7xjGA~_;-u|pD7m*cLJt6}(-zl14bbw%V?OGGM@'
    b'rmeG(6-Ufn?260VLW-@OrvE@E?ew8p2cU>}$>nXpA&+_F5K^dIn+dOXa55@qq>974JCO5b?Gw_34Dg_??aqGp%XmSkC~xzlre+a`q1{zDV~MG9iCQQkGr2Uo'
    b'`rdONCMqaUrC5o$(ElcTeMfjhb{03rR1Sh#ZtAL5MC7OOi`%YSEi~#U6hloy72NqkblbI^rMz3GxuNE!d@gRj;nbphXr0@ZA)%<^Sc6Xw|6PiV3u66EfPdqH'
    b'HcB!^V8^&m=nzhAO=yhc`qr*64QQ4O+s_$K_tebA&-gZ5g-b*l;3!R8KmFG*(|x&w1G;{nM)I7+-4lf?`#;dW_5XZvlx7AmpG(yMUFJ%l?4N7u9m~ER$&yv|'
    b'NsHG}l3LRA++0m*=F)@oZSox%j#LhBLnfh!W}HIjTvuvy_JC;^_x@rUn`sWUPMbXVfM-%XPxbp^M&JFUHV#ajA_tL&K!y{1JcuSegLJ$TZ`7P<v@gw-Eg%ph'
    b'F>Sm$<8=0L<%BUzP^6lmpU|OUuauZ%=XAv19-&prA4H;Im5u<;s^<HB-I-sRj6JE&c<ESJ)IgUqnwYDlri&uBrV|flY(f%`Og#VL3C}hfJ{Bp{gc)ClELd3s'
    b'2U0*Zn%2=3X2#_eFyhzd`L|mQVQDw-!}l#qFuFZm-dt2^b{iobVN|<w{+F`cSUt5l4yTJC;_ZMaelHP%;@OE5k~H;?G))Fe8uAPNxr15Q)G|Hc0^XTl;Sb=f'
    b'p>gVv72cI+mgd(g2ZSqXj?`1z`+88Ji4|X+X#EoTaam()_fA;)c8b<^@H6=n3nTp#RmM8-7Yr&M?DWP<dLwh+4t3jwidY!;bQ<xu+i}4Ul@lW(cBb!wjLhW~'
    b'G4BK$BR{~>XG5E`1_|;BQB~2VcDn<va;zy3UwX*33K=lm<lhNz4ee{Aq2beBhYaGeXqAZCj<^roFE*NdOR9&Q+RvQA1^-4G!8RDRwnzTpOd6Aqw7|dn(~4)d'
    b'PumGX3gD?b<Y~59s#)jda{5UQ-6eZizfOww#$Ic4A|chhz)Zr$0x6+ZC}4&$Z>wm4KjFjrk_O{y1dhf5H;RgQZe^J;;nhbjA7B8|0Z7#xFZ><yF>6%4!jb^s'
    b'eW-CF3f!A?dPgXI#md2kwe;|(4*|Az`}JgMDW;B=Fasy`8qqE$G=$1M9QZ*EZYvWng_e^-TzCJO4FJqf@D_fok%dX1J0cw#H&NK3$ca%fNNG<j@d>mP3tdJi'
    b'Re#!Q8QrDCCKWChkR_FgTb=hA*^*s3P`~`wno3JBCu8T<U`=oKSKfpuLNg$X3cH-W(%rD1)_$Pox3+-?N_CF-%yI}vA+2TnX1*GhJYD}|AV<4>V;P@s#;T$`'
    b'ap{Q;h^6<h*<v;wY>^T&&0VG7aJ@+`kFst`P~A_-;#=70ir4LCN3|6sy-p_)<bmub`j?9tL}W$a`XhQ<D9_;;637FwC+0OJ!g3Lrl#=t!=<boXJ%dpe+HmDI'
    b'g}>G+jS=>b4g;h4*hKhu$d&G)LPlkLfnkICX`R_e(s2)({H(~7v<VpF`|&P3W(>Nz+KnB}1GIl=0GoTl;vY~bThPa+y8tdhz#G_7>74K<7c#zPeOAs%bO9+6'
    b'K3aK*MGjl`=y8dPE%Z*#g{a>CI;Nyqql7><$%Ob2(@U3yKgUNX4q4adN$=qee;DrWw)JqCo@OZ8?b?LS4=&U!E|MlWoF=YQou!1gDRz@-nF4A|JV20CG#Vcn'
    b'?8i04p&2q_61i(^Od?tRyJdCOo@hxEC3aV@Tv6~6@B`{I*B0U&t&G=s<!%y2xq=sl)I!Uh9=2f0O3L)6T0T={3^+`wq9=>%Za?39Wfq*snIQ}Vvrpt35N3hG'
    b')IdBPl@m@~6s$3Q;AkC3BKu%c5rp5WJDKJap8grFmErZb4?zvjKV*E6sW5cWOXj&v+{9s2xjdRaI0dxL(QM?k^il;9lJ*e|64kqKg(%FNnBX0WE8|BMqG8Q%'
    b'30;G0(4X7}Y3F_O3maEPY1N%VqNBAG($9Z-n=?Bmd26JQ4XZm1b^GLs?}i->Nb=D1KwGRMG@Pn=Sc4ql!NDh2-<_?#7Na++ZeQB?=)jAm<lprzUPR%{X2XIm'
    b'hVYUvc^uWw$$n<BpGgGns70(2e!S)ehfF_Ta1wmiC^9S;jhvEoH4-cPv+_`19^N$Tw)M((b+cp#?gcj=SoY%Kc*3ABqhQ&GM@1o)u8Zmft?*_kQp1^?ub^CA'
    b'NUDd7N(GQf{HDMjdNXiH^E#MEHzc-A=IXJisXu+OOnl*}Qk*P?cArqs9zYvtMwBR?6!FrmDFlMI%Jv}7t-R-EW98))o5;@@SdiKKd0g|EXizrhu&wH~a*%#0'
    b'^TO5P=DC^v$o-09yXixQF6x=<d}4Yanc)h`@a98j28dc=kmJ*p;6HV$&eJ0+GoB)}+W8FIqKQSU$2-zDHA3+(!bRebUg^99XN=!Y#eJ+%VT42vW-}_H{qW>('
    b'N9Z%{mi+@O0^4P(2=FQHq_@h4oce}#x)|#I0N|PhR!T^|*c`p6fC$HdV%Ip7i!;U%<v{Du)J00)bQ+%?a#?w>!NR@iRv2I!a$Z^J(U1{xoWg2M_UL+&2ZJ%e'
    b'SF9;OhXtIhUN+LZVmGJG?(faNwmFYvq#ch}2^wkbl_Z}Of=@Pyrv`58gtNd>1FjK;At`NYxDQG7*`t3K3^<o3E*3s1U%`H|(ib2qBdj&$Y|zUp7Rvz6D!f!u'
    b')s`E68_e`gN`%bsD~y2%4+>;8;ddTtcC<bm`QmK|b{B*!izREL8VQY$mV2j{>$AqRbwIVQabw!ccx7E%ltY2@hIK)ZsV3=#zIu|votM4NT(1A=0j2?pzB~UN'
    b'Z{xp(*@&LlUh3tw>SJkVz?zfUn2}l(QHe8lj}22#>K+uvn!|4PCXj)=ruS;bdRKlLblub>yK11NFBsj&tnQ}A-T%exX){Q?oVn&9l7$}h{ZEv;+?r`Mke&HK'
    b'GK?5~O3ijAf;_W!siCD0K3ow<taL00*iv)KZcm5$=-j0cD*nJv!UB~)Jx>ds5QM~ShrFsb;r~F#3HK6PQ5(sHh~kjzn*5u{tW%BC|7IrZMUFher8}rK>8e{I'
    b'7VA#1iH~pqh6Y%AfR%xk;ZLSY$l_7d(lk(K<xea>Qu-TUH$J-kQ=MX^CttiBXgkcWyGwbHB2O?n!j!bf?xN(n4PXy+eV%+OxG^#W+R?S?1aF%e`a7RMWu1nW'
    b'M!OZg(*>^8XJGJ`nVOZRhj4vrp**md+_o6*W%<*8ovIf{pS;?vg`X#D1;*UBagtB}<8G0Y1%KCGpfp#9K#TJNEDm7D$=}vlR=&|7N;u~Gfrh1+xjwmN7seg-'
    b'+E?z4TCo!lnY0y-YM)<SKO7Hvd%SaEGv+^QQmJA0B0xf5IBAY17RC}OosVHepD$4nI^C2wcEhZKR>TAPhIQai=OXj!IfZh!;=LFZzpAnAEwkny01JHA680k0'
    b'5%(ouEaUidsr>-&lZ-A2-US0>5YK%+*|>|t2(W8b_xG0C6=!{C!?m=fj&u|xEy^?qtGLplm17%aILZ7&Zw)*3wOm#2HW0z#E}fPE1LP6S<?B?SgId!<moR!Y'
    b'<BFW+Wgk-16C^Cp2xvI@OEzAa?fY>T-lt|12D0c?&ciU$DsRQ|Nfv(Sl42Hm*8j8`kyc_AnsU4F`X)|oaTyW9)SPeEQvjTsSelstw5LV;+x;?je8u^j6C1WW'
    b'0i5R18E!9xmAq^kvGBN6wqpACl^@R^WjQN{Z%)B!eBbmS6R>Z~rj*K+iKI0uYs5yt4>hyq|C4RsKlw@(?MpzV;i8_$`y}}h?0f>pSMTTDWtkeNzN@PNAzH_{'
    b'Ax4}v5`yPX2<o*Rc{aDnuZ!ViLE6W5>c~U@>V~B=d$}nu>z$p=&$d@FvLm&vVSM9{&Jr_aI_Zc-7I5_q+0VVGK<Z?8VK23fq74goqOk1ffqBrknPep87}hjC'
    b'jD7gI2|E#f>}I2Pe5JG;*}OP_TUAIGD1c3t$2(qCQukVTQLJlXF{*3@*qw?z?Te{O`a6oh>s6;!g5|UO=&vuRuQ>6QxZC0^8h}r!AZ_+PbQ1ZPRdd)6De}~R'
    b'xP6P~xB(FvI)w&$E}=8_){=7WxFh!sol!jnV;R7gToi6<i2pFlSFYH6Ht%n7-$qhHIT^k#owj3o9FoCJug$2SP3!^&YS+FBrqlK?{q&>^!WIv^OkC4cmZ<j<'
    b'GNEM;N(urb8F5V725cwP`9QyJ4Ya!-FnTBz@Miel%<3T%N&JiSIFjeI8_s!(@5I9Y#4eh0#r~KTNZ>$Uv|IO2vH|M>>pp0uN@0HYg`8jaTL}`W%!a`YnEtl@'
    b'jJ6K@W9~Q(`g8N5d3?G3ktCj&BtAynaDbT=lAv!URkN|-bZ0c$wkX>UL4i7msk@rJ?w^vr$)ka-+Jd7;<;c~pnd<O##P3cvxeV{{psoH^d^ZRTWb^h5UoGBN'
    b'w7p2?ZYe%&+8^V723&E}<|JsXr<evm9EfWxQ(@4w)La>T1vZ9{#xBT_pq)I{fXvdwlBQUkK~?c4abk+@X*Gu{5c2>fTlE@-ugq-s>;DQ=D2JDLjm>*SwZ=Q<'
    b'1u0%1uZP{G>r_26V@f7`)<%bF^i|2t3nPLmRz5`(WK|<ZIy(4(oxe?;0tCx%9F4bW4BL4(r3f;B{a!cigfjueuv(YuE)O{t@RhSzE4U&xJ-!bjRqSUnGhUzw'
    b'jzX@${&U<u_2`S8*DaJVM#;wx5hDJ{fbZ~^H0DLg*^T4mu7d&#67BD%?F3n!oRBw#C5Fx*BZM%X+HuOugB#g>^gZsy-POa#GW-SPW@R#M8^=YX+Y%^A$k6>2'
    b'Bjx~SrW;W1uLU0t>NL`*F-I1EB#xKB?j(2%um~J+YHyG6p9-Qw`v0tvqi%6a(4}U$@BF0<TkNZedk<PfM$TBZG39Y9E5bhTdHye3aLuNE$g@&8yJ<yZXJxGz'
    b'*cw~Ny+s_(62%7-W;fk+#V?a@0v>dL`IWX=)#pK&VJZxSexO^=WX29_Qz7j)*f4Vd6S=RP$nZfYi7sHozn&T|q9Rt5kS1X!Y6%`5bt@j4PF299JZqL2=hO&e'
    b'lm|}xmv{7FUCK8zI0etFpEoe<&p=SP=^UT&d2X4FefjSezKWf44w1F(OymTGl+gv$h?oFsFx(!3umMjrm`Pn#paH}Uec~4Dw<jQEG$fbdkkpJJ-Ei*mrSm+|'
    b')_!PA^KE>^1s*}dJ>{|=#1_#I#P%_2tQeV3ZcpyiA6IIvmGewBX>C33u~NL;&R64b_$4^0P})b~U;Eqiy~MggqT^=$Fre9+7srBmi~Wy6?sW4bSA{hGOeA3;'
    b'G5);rAb$E(DIYi;wiz`t7Z6It3+nqfoZ%CxBN=ZM)g{uN*p<gv4~P?kk6<tuZ>u`w<!MPtbTgv8-n!m|-6OJ)hhADlRNbsD)0FU#^5^x6L+Nqy{I;5aTJh!f'
    b'R)5i+cK?t(%<p5+)$p?EV&norfr+%TmKU#r%X->dBY*|!YK|}u^ru@ZPF-Tz?DHlCcCC(34`pmXgU)8a0)iGpt}h<ok=GneOSaD(M5bD_{LuQvph6>^#*D{A'
    b'11x|zKmp^$U|2eWUuEWnC>dJehoYNo()n7pC2XrP`3Dwg!1nrQIl}cP0VK!4Xf<h*18mV`FxT#t86$w^TwVdLb^nmXkR`8J&|?*r)gwHDgwKvqn3=50Nrn*J'
    b'1<Z<%I;g<&=srzX%RtdoqjO+iT(PfNVy3Z?VPQ8Pq>;Lc-#`n<I!Qa4#r&BjiiUA$zroj`NzVs7G>NeX##(bWbc&#NS8d`x@@u>TnGpFEq8Q!YW>;P_xn&gM'
    b'Hlr?lIPi22{cAjA;JB>C+uz(mNI~l+?j*c-{Ud~J)`V9f4y6%`*Q+%s00?3aVIPn_T?yE-(sDr25*siiAmEqTD2jH!D!HLcxJRs0Wg7VH@x0la{*)Z2wkNb6'
    b'99+B$TR6tCIK3-GjyqBjLpP6~OT&<~6^s%rGhgg#Lsmr`>Vpy@?a65jiR6b5)sFkQtviF1y@ny!(jhucyf76#zYH|;g;n9ql&_oH1i2#^(+kax`Ta-%ekEPj'
    b'EEEXQ{50$d8eKC`+FFQUQrg_)y?s2(BU`^L76%R^uO(hji%t>g4@QT@C&!*k>}0-vH)OT#ANigS(Mq6S2yjrBo9`!y{*N7!H&Z*7xv;29eve3Ua*F!w48R;G'
    b'bHEWwWtWz4`0nbdGs4FBdO&(-SHt#EqvZ<hw$Q**K}GBH6p#0C<fagr(Cv1BCYi4CSvXE*mw-VCbOsGOg&Z?G>7u_fS&-ep!NG{--iIc>z5a7?Xk*fiSrTx+'
    b'yF?VEs((b99EFPITSJGg{K0Vg$E67k9l%>oYcg4aXOV9|OVAvMC3ju?n*#@<5`LVOpVl-7h^s;EUJQA;sdw+6529P@+ePu!J5vk<=PBR-y(tEIC{0by+J_xg'
    b'<G&~&7+S%#2%GV&4;gb2mItOO+9fFAql<huN-Dd4Ya!S7e5Qkv6>(93<fBASe{H+IyL4HiYVL6p_8o=P7JwN5aaUl3{m_@w*eQ(WVWvpwX*taHxazZL@gzP2'
    b'e0$Arre=$Lvzpm;yCM6wfg^7R0?NBh|2q!X=$IIaC|IUCGgV9`mLYo?Gb{~eY{saOmhxHnFMLlSiDsjS%y6NLw~L(Z`_0q_(})jlwBSc%S>aZyKwB%coyuB3'
    b'M^|j)wFYG*TKcwZz=NKWys3l_2GqHM17X3^BG_96^<~f^kTgg{X?ItC&jTfp;d|d>ZfhSRMAO(V*I27SUg9k2?9GwY2sDd--U7UD{fDaYUs-k67^bJe>|2jR'
    b'M=}lNeZnN3xt<KFWT;7vKfZsgNcC!xqreseTNxc0c4pwCi+u@tcMV>EuL4u3@hap|kJMRv!_=@Ku)QDgbm_4^)xY+p%jzmd;w(E(N5I7Xn?ZUz5Ie-+y`3nA'
    b'*>O2JVa~Ytw+heg=ThM=P}#h^4d+AAFBFmK>j3`PzLTyb?)@ZGkv)bxxjNMawWh9Zrqsn57ljwjXhcjc;Jby$M5V?Ow;A@cyWzLT=F-z-Eu)hv1cUd>v=$-`'
    b'zySCOJ?fzd`I%!#n-TaD%aqu(CuTciQ`x}Vr%u~J&(2tjLMOdnyO9u;W+;wQHnSGdgDWR$7tCkg4fI4U-NDh2F7;<8&XPgII>eKls~IunO2CdxmDhm0RtdB3'
    b'Tb~VP1)?$ef~Zw#r>ZN>+>mweDfj7d8H9F!=*65<=AYEd-=e{;*UrzOn?7k%D_jCpz)l7~e6*jT&7P?S7*@<-wjkf~8`jL-X%q~A@ClWUrG*W9;FRu<Bci2d'
    b'6*9((fcXlDG$zt=%G6>Z>~~#jUux-j^@Nb0YwM$+>w%TvXjD5%WrvZ=gLz>F1pv@wKM%T`1phqIg@6RGm-FGGp0U`1gIm{g59qUL3=5Vqa(kJlTVkA(Jk~xJ'
    b'<*mK)$EW-InML9lId=fsnPKziBJZs~d#w|nb&{ydCla*yt+^4wq9*w|f&x!F2)@zqp+~7}^h6nX5o@H(>?shS_fQE&c4EY7+s}^md4#L1A0IFkn5oblU{kM{'
    b'`8cby(5Zyk&poeqvjrX)q{-5YNi4t-VzX!+?SbymK6lVluFkf=aVmVs*3zts0UCd~zBZ-t^}O$k?@5g5%&f1C`BGU$W>BV~uCFt~|JNHhk^O|M)ECYk3E!9c'
    b')~^MdtS{bpSJ))D%LYk5T}DBwt?E^XRpV_OB|`d?X7-6!u5?Zj!loO{<^qr*S0k@(C4h|4dZI)%_aZdxSbzMR{FPs5B(5vA5ri3w*A(<c=;G944`7LMi6s)~'
    b'_!7De3^|@r11Np&J5VYArh1Enk{_rrUr*H&a*%>3OWEygXyc`RXF0-i_lrPn^Yyx*9^zn|-dvi@4}i>~Lf1{N(J;OjnQrJ4SOp;f3bU>=f{~#ohFCtlF^L4T'
    b'N1;W|))5qM&1G1Tu14Fl-jf$RvgLr>Jq~9%{Xca$Y_5@Nir%UkUwb=e7XKaHbH$F^#xPkGJnNs{=rU2vD~u7#em%`TIRbyT{Tfcb-Sjb66uB#+A+67`WjZtP'
    b'uMi?=QzrgTyM%rIG0KjtDF>v*%W$_xK@uR>cMtKBu5rS=ep^y?9r|c<kK2<K^Usqe%!8sFmN={oU8``UU#$l%eYh1o@a`QV>}$+=u>cvX_h6&DoJ5KUht}dG'
    b'-sL`A`GJx@A&=au>b4M;L9N)Ml{RRp@TsM6r@iJa28EM>EdwBd@k#ao6o3ngwXyt7TgtTD4;(g=(32LBx=j?DW5TGXsn6s@ZFh)Nu*EQ-o}ZOVIYamq#mtzg'
    b'2;jd2M{Ai)L{#dx?H_A(OC?qv@E-$DgauH{J4)LC3G#~DOjJA+r44WId%1<Ont?q?N|2mk1C^SWcasSA(Q$*{gQxHOJ;o$E`Z+p#{8?%6(TPIBwmhOOHOs5='
    b'Zo$kpX{}cdDCM>;ysO(`6w_w`YAr7=?z(Qo(zm=c-$~8}EPqVwhKuUkYu1@2@|#ZzsO$5?@;j5}3z=P`*l$TMGkvQp6s^CM&Jyyx>7J=#`uNW`v#roAuu&RE'
    b'tntfgx;;CE##>5vaAt=&a&x`anr*clPG~k;bE5uYMD>7;Q>Qdkzc>@HdNLs>D#RNzh1kkY5$FXXbh!%3Cd;&M6W@a$f)<?pk~w6{;0)csWJByVSTW{(pf|nW'
    b'At2fI9{^}9px#OCV8czLW6$dYc=3f`%YiL?c)n^;jPXwN7kaW|l(KtLIpF&6{d6M;6q3V^wWv~!O?0ulgTi>O#zL+D1SYJvPox2Ih7M@TBq)f~Jk4KR=#a(N'
    b'8=)zdT~e{9R(M&osb=z(q-~`7O?K9D<Z!qe&PF0m{jXXl3z(@;SVLR{mE-#`pYOR$h!K=}T_2`3#+b{690w^CFPEEfpNF%lto2KPHx6UGo{Y1&A_<Tipr<z{'
    b'!1xOx=`(4f+uu<;-}81_l%W;`%pI^B^C8H=Ro3|1rPwpmdLHLwNx{8pBx?_W8D@NI@|v&nQ6bbYm_s&MQqt+u^eokDcj`NGKVVvXDw0eFDA?$d$W8+8Sb~Lq'
    b'keoHtQ#$hO3p=idQ%>1I?v5Z?%@PBz8|R(Il=7C}$Z1N`SpHAGB21tAdjImWL}rpO6z^W(q^u+M09&aQN)f<pY#doG3H5LGPUi(Dy}ZYU$ru3?b`>P-jWP1c'
    b'8!e)_$PyKkdoMz1_vOv34pz{Q=LMTiZ5u$5&WQ79ik76c^T{`3?*foUv;&k>vv>|U)nHj5))HHkuyp|=Yue#YgG};Cd2IN@t;4uOP8W%my|S~5{=SSQ@imW?'
    b'saRrjN2g*N)*D=kje7+o$ZATpMDH(l585+i+!@VmqKJVGGJ+$|8>YNVt>XVw;?gjG|C25TH#nrLY4h@2SNnd9faMR4Gv~TUWHGOnoH$A4(SszcgSK^$KeZMh'
    b'hSKA(9!ZXwZ!1mdRxu}JQxlA5o&j?Jd@=?$pT)<4&5y2iUIPfiY3qp9oS0(g7VD8jK{AR`w(69nF8(JdOzJTy`u4dAR3H5A<Fpc=MpCwi<)yR7km1yZBn81g'
    b'S$)p#+rH{S@EmX1t-_6ZOCXvXrv}9@sh_6mYl}7sWXDnV#<U0X!(63a4^ZxiukcAcl4N+1W)0_o!}1(;PEIIj??kt}fz6*voG%^{_!v~1rjdopo(9kQFm#0+'
    b'eEKX=3BAh{mCUTH-UK{9tCdwV8;b9?;=a<XZeL50+{Lh_*BF}M{@VwoBvDev;>{`vAHT#P#MLZLS4fTM+QiF647#c(0l!M5+wYPepjAjDZ6&VVg%bR%)&rY}'
    b'Z~1Pe$^hA1x?x_<?5Cos)UITM*nuSsH$dPg;sE5c51cMuGR|)^i{+IGf_nyC0gpfVCKBG;;~=`buWXJ89H$?YL9p9&zUiKK27_my7#*>IrwBew5H0AU-QTsH'
    b'Uc^5X>0YJ_1^tdlf-gcCTzMAv2I`5qvJ@ZDi3G~@AVCn5xg9qZnHs40iS$Q%vc0i;G6msV^j&f5t|q&jOqV%q`?+-Z67PNa6X06S09}(=UvuxHOo`^ntj)6M'
    b'6LpfLQQKeVbFy_zWZ*W4f$sa90)k191m-P*>A{2-J>+>3=ve5+18aT-TsqN3;apDRE%ZOXgi;%ed^3`xRX>G{umT~ckEhuGmVw~iQ3bv8p*nK)1##V>P!&_!'
    b'V<wb7KzsQA;3g$nSi;0*WRyq&0;bpkjQT#+_H%Hg-}cG^!366IEU%Uh<nR%FlFCB2obf|R7{*0;;Hne1i;dc~L7g08%CUOD*r6~zX!`1cb2)`y1A~;`p9p92'
    b'qFsa@K53rr%CI`eUGk2WL+@Br_f9|=4EAMGkD6+-xbqB%EKLu&+nP4%1b`by4Y+{abI;s|?vHRYS>#2%OiEa)jTrEX+{zI?0!Kyt4+?Tji8$wAM#iQWdfGOK'
    b')Y8mC+QE={+PFty2crg1qO#$B!{&>$nWi>&gF;1kBW~G8PtiyCKiVp!4}FV?A1a4CQ<kYvE$uWpN$TV295iI$`8Z2&ClG2;uMudO7en2B401+ro&5_LJ|6#Y'
    b'z^0!IPEtW0wrJ<9R9F=pr+%59+PTR_%o=$ld*{DFsIb5X3o+1o;AStg44{?~Ad(~Fenw`M2-NLwlc5IGj9#tsDuT@M)bOIj694D~1WD0Dk@Jpr)EcHeVh&dj'
    b'Rv3E?moom!H#0hFc;D(_GW4`@g&V;uj}hc(L$JqS+vS1p62k-%CT0`=z0ZKp<soE~)huB4YSGcnL9>+Q$-Q3LuA8?}Od^~@!ZXrKchSKCz8k``w=Xy+`mu0o'
    b'NjSR{RpZ`^^uMJHrUf|a;C*}H%8MqkJYK!`O|OKKoy+0TExwxE(4)<3v~r2S6alrF&cpCzAA{UWK(YOx)r1~v8>$0xK@)vY@Sy4;FYi&^>S+SUfp?Z*D9|2R'
    b'v7}#J1w{`oZvQOqh=W4&YO7yGIDFd7ErG}Kw%SN`3Vnjc+|4N|QR7}i)!z70MPms(J3hH^FFYHcP2ws5d;uc-#nIXxLNHUOz1RC^FJEFxCfN@s0F7MlCQqd;'
    b'mIG@8e`hIzYO3?1k&OcFByvXze(}(;tzZlp@mGI?aPd&1+1MCSOhl_gOx#^x3-hxJ3Ql^%O%as0ucHw!&D2*B{eY6fp`1BTnfXy)bJX}$2dVW3g=Bmdn%J*l'
    b'Jks6@%P&EglOx-S0b*x+HxLD>2YgP_mKO;uwcfJ0zP~OAxRk3HK+^6F{(h-8+O1z-nU!}+NT|Nlxr$ZLO0i>etq!2dDt=lSt^uy=;lZ5q%gT<7GOeDd(bUN<'
    b'q_(B5h7s*m<5U89Oex9mQOZ-ewt=VnRC>3=)l_sh8)+|9z2ls*_w|6YmMI2}RoEGa3-62Tbzy-4pfEMCHUImgp<Av{xxnP1DMs_#MeRc)gg66B9rk*eB7S>+'
    b'N8V^$ed9t}vu|R4|Ks2>g5X!1dvYgqCh<l@7;A!fY{t&=ZNWXlT8a-{;VI<xFjU*(Yg3Wcwt2?}rdFC9h5k8zB)}XsmY|01^iahFX9tEZHvdN2!mot%b?7ZO'
    b'ndrz0NtoJK`eIKz3|JvviDt=B`wxzg93kY241l=Bt4$>fTzM|4R4O4~`o+h2>5|!B7Y6aNZd9kRv)5s{Q`d~l{cLzoJ4JhBehVzy$*)c2OMFI#8kf*;pVGd('
    b'PV?puyu&{aGSDAqX9rySdh4s*5c1)8EV(U0W8;#2QiEh70YN#+hSjxpu}Mrc&vLYK;{)WD8-dd}A1s9FH~tr4gAkN6!-#JA#}CHG7wX#WoQf3IMUHB<MO4Q#'
    b'3=FhSUkPsYfLwAqPtRzUU+!rz=tOalz%J8$&}g<6uqV$}Q7bvLeVNXc#d)fRs9Uq?Tq9(MBtRuzyZ_(KT<cLa;#<)aH^!yyJ60WBj_5Pw;SOayZH3e1T^Ja`'
    b'$(u7IGM`6^>pz-}K^0(~Ec!Fec3(3Mp@&pq?uKK&Ff{Qvg9VXv#UzSQFJrn*-;yWS`~Z!`bE+)>*E&3zFEcjXP9<48!bWFh*nDJ9C?rwIu!^cpdsiYsV+O6c'
    b'iIIDF)Hm9lQpXxi4u6bVkL2d3%UpskdbJK-oVSGnA0&BoAYSl6`gCa{)J^Q4N)2Mol73s0=4;&3xLzBfszC1x^vXrHjiZZEq8$fjoDsHsuT#afe{$qUl>NT~'
    b'A-5TEdhX23)$%cVy{lI710J5>;g)jYm6!YBb?G*F8=7&E09us6$Icje3F-U7(Wot@gBTT!gBS=HFRTXnR2Kb(tH*~)faq1Cy_?N{=7NU;mAnnOSV~VIaB)AT'
    b'3)(oZ7Ak8cr5?O#fQ@}`_d74H(HOuc=D~K}0%y<8+^me2Mnwn~X+SnVVC1PlUHm4MqsFp?o|go3Fe|r1k)GzG3-)v#z@p~x^m{hQDuPNcx{u{1m`(xT5tz%T'
    b'v|NJQjwrp?gHb5CkoTr~sM~Bo#6xh`r0(+K3LCj-L55CQ3E*sr&S97O?6TusMqYvN)nzV(3VcDhS~^bGO60?B$GW^-#(T{&SxZoJQ|(u4A#RCx>6>=EJ4g!t'
    b'L)BQ>uLFORBx2A5VP@lfdNG+*%2zj2GQ0}sJqzhiGz~R!H+WPX7@uenquQW58<Vn>(5D&{;7F^#+U1*z(IlYph!q?{Y-HFJ)W_ThhkwlrC9UQfV3eTS;}Z;x'
    b'-J?LA&{AY?#|Im*zSJ~r#F4l<Ypm1ZG5~Z&mSR!`1b`Vi?olz6w%~ySM)MRoiT)uUoXZftc0ZVZ$|2TT?x<h_9}4G-WFo4-aH8uR8h0=ou1mCVJoLI&TO^j#'
    b'G`GbjCt`U#Vs(pDHlfyf`g1JxW<l2?iABU<DO&!scljC*5gv)dpstAtQ$#804=ZI*mlr<+xoBwqv2&gMBM0`Dk@?FW-60-JUhL`5xn6$(+19>adEC%?sd~YI'
    b'Q-NaPwp)@Z)M%PZO;HmSd?CzX_f*w){!<4f<Gc{d>I<!5z{AEZL;Kb(WL1g`=EGV-GnK1Bi0&wx?vxh9c1|(3+gQ8vXhRyG-BJ>TXE8sPg*0Cr#h5Wrrd7?f'
    b'g^kKw8yUAr1FJ)28iM)RN)rUzBoj8_b*iv;g#5abxSFl?jBy4UNCp(gCY{`V_k-imbQc}vTdZKj&5Pic`nRyinRmvN9{C&pG1*qI<ciM(!Flw*6)!h;A!c1R'
    b'%avvNHU|#EIt;pqV?O?iA&PsoW7ApbWA<Ub$CdEsc_By+D5@d9tEZY<2(zuj86x(fY5DkzR}`zuDpwo2YNdi4hOe9JlAk3GiyrO<v;fb}E+2$ux>mF$(_XeL'
    b'*$QuKZszhN_)INXMCLSh4<@S`RKEbiqdpDJ9@Ub6FK~^)c`f@}Slz%s=qpuRUS`+^JH^MAe&YzqN!-n$F%9oc3*5Wa%t_rTz{gGz!;Q%KH*NgrwTq;v_&cZz'
    b';Pk@3uO!-RXg@dxkB=^7qvjp(xuTlM0DmUO2f!L+YXm2%_33_uz0x5jay4cKp0L)35?51=TGOGH6IU~4SK3R4SJ0gt%DXcU?R?;))0zPXDmAQW(ADt7uL+Ui'
    b'+kRU}sMQ&r-yze%%TNLXCEtAOsa<lwFv}{^jA<Uh5HHw`i2N}=X>5k(Uku%6di9*!IUiU?q)q&<!tU#GX@1HJna91|kJ6&riqSQve%i=%+KHX6YS?sMYNg$%'
    b'gteoq%h|FYHP6@1B2r1%u&+4`8Fhu&Fufd_IH2BlSYnY;Vo|;san879LEMyyvU%|VI@$qRJE~Dl)Cd&%Y7BYmggt%w|NqT^9FTEt8Mn3F|6I;!dcvnw`n_Nq'
    b'P4VZ_e=}i<h?1tq=$an@4TpWNEwu{Msl!lw0@4@y_D%6ulZ3xVa+{f7Y5({ho&=^Hg%y#_e$vy)b>C{`dhCorXuG(OTLUX<qq+(H8^e2HBCXo}_=`;M1R3=^'
    b'RtK38KQv2ZoeuHxGTq=%?BA(t?rE#0Vh-FPFYBht4`)nk3O|)-G_l>|6$vl47CwaXKwcP3aBpLT`lHGwouE>D261zO*9yF_*@)OlDj!}7NLKNV1+GeKzM&8H'
    b'u~S`XOnpCA!)6rMPwf$A1Qh$I4@pp@>}<s<kkba!5!nBXs_56^(d8Z&m6V)02713lx~&+#t;((eV#y2jThKp-(SUCfW)d9iQ8w`DabmZ6tOmioAc2jvpw2e^'
    b'ab3DXDhR$3GJ36$si-cq-}$tO0ha7v9lX!*X3|*@4QpM)F@FeUTby1-rbfsfeHnZAS>DXX3GV?eXV%dxGj=v?zY(mJoyo<+SkBT+R$hT>y21^w@X5`(+Mhwm'
    b'*mu}x0x4owSVUkeY!phlvO+mPEy!JObAo>b+9JS`TU{erh949=K7;#05Iunwi@T{m<M^3VLQ?j3bA+a%`53&r_TM0fz+MbL-T2pDgejtNK8+q*l3bmxNR39-'
    b'5J=5W1-zL66KiS~93;~~BRgPdF_=I`ZMqJq2~TheG5&?b+v1+6w9(+yAQj<KggW9-jh3xVH!cKntV6YvG0I>gjK;01G(yaGFr&m^J(P!Z_f{{>oVAoNScway'
    b'Rr+s}zec}7V|E=9pX6#Q#rcqJT|&w(?z#;_7)On`U6-dD7n-*ptsKdtS#eVQ3jdlO0yNR$PLq4UN?S(}tNQ$Qg%OUOCfw+QCE)cQ#;v7T*Vf3*WCWiZ(EO`o'
    b'+Y-_+%<8V&0>k}??or&GsdZAdX+m{YB>((7Xx;CBkb5D)DYt8Ppc8L7%NYDx&D!Xvgr*<rNL0@Y9zUUw5fT63gq*_zQS5z4t2Imq2-Ie@moYB>Uy`WVaafjo'
    b'8yJTmms>XY9D8VTJ!^xq-Hdbit1ewnWhW8CdeK=YNV%cB!8LTC&`Xib2V;4AvGHFozp~J>NRe);-&gI_Dzc59YX0GJVbOVCSn3qdvSxF^+{6&cEy^Y;@9}TN'
    b'o?SjN7T34{*FmXZ(WeepczT*DjTn@!zI_ErLH@Fw(z1r;onT!X)o+XQY3OHBQtlt|8p&G<cRpa#wO4RC@7(RH%-QeF$7s`#3W^?8y1x@p!OaH?uOMh+dMVs}'
    b'3C}w_f25P|Ujf11hIFJu8m~7)KMoOX@43T$J<Tm#f7ipH9`-7>zN#3A82uh`@w#W_tYL}v{k^l>aFVvQ5(o6pMj*i~eKlhNXF2!s<1{XHZf(xeD)zn5$ZQlY'
    b'6A?esFnB?la@7)5Q?*=l&axMG>Cdu=2@<@0K_KPlVo4U#^FFPwP2Of#6uC;KCK#iZs1TqsofO_*b?8>-Iyy#a=vNMbO1~hQ&TMFu_kl;h9bF8Ue`b)KJ6aT-'
    b'pWPTd!1=Hb>r`5J$jkFT^<i}W9}bW-90=)K^{KN0YxpbGhuI-6>HQNgw80g+G@s2lDrJu^nv)(F52w{4q>F~<EwFhO)&GUVIQmM3UpHr07zW!57_TDX{Vn>G'
    b'40?D(*2B7-_6SkytN9J}so0Ca2NlLX7!(6+!6sXyjd*LS-TLR_(h!}R4n<=uFTUzrB1#^pAlaq|cfx7OqtY)u0Skr+Od9|`b?N%!IBsVVoi57_`v7}koK0?T'
    b'-8ci>+~x(D^0Q_7N48~9@qG42T?0;vxS@+a!tl)s<b}sLa^Xe=<=eY#=pdn66VV*qxswqvG|=KvYwTMTxX_eSlo@q+f2VEp{mRnqn>x1ey#SU{fm4#Cf&VBB'
    b'Ur2_T*jBp?Ua*diQu<EQd<eFrn_Z5(euZ+pV1M?5bO=l>yEnOMgfm~LJzT+;`fqPvw%_+Ow_2gCEtOe!E<nZcp3+uyN9ksNzfKrgaT&rZWsa{2%d;b(z`$Js'
    b'3?>M@&8BDk3pKD{>t0&Zpc)LjDQ6NVTp&#FsoQ74T8eC+;j5@og{*?`&h3}opIrmO8OS&RgEKvvn<hyhEV1Ml-U}?YUQ$@HnfT4j0|HW)DTj3mvox_@Vf?GG'
    b'7LqFZinmYBV`L{$&2=$p+ZN1*)NLOtcXjchoL&+=fUxmdYGh2mP1BU{)>rS<7Dt3@#olu1uFq;D98u6yNXUZM5XT0~r=6l$mcZ2(9(d@*$<Y`JwEA+b%RE=U'
    b'$kwArP(bEzd^CK~kw<(2Ii!bYB^1dF)K`n=k@dLGT93_T!QKgj9x<Hs=7$bPO$~>>bXfW-cgM?SL<ODhWo5+<;o@+XM1g~kU|47Dn4aNG`S6R|uFZ-NL-B@c'
    b'-q?b==v%y35;M3a`xOItFf)BFrV1}qNIalxz=>aXt_|w=en(yesae`3Su0|nled7~Sy^Bs%+Bd{UU>M71U|WFwZTy;a?wtFK;XU$L5l9tImB;Z$`n<&oB_Dn'
    b'qu*g`;6b_Q-TLvcE510>jDk%&D$1l*p7&K_8RBGl0M|had{k;Fby$bi%iOA`w#)xXL?0Qu(_;qq0e=v6QD}h2^XCS(<01K)OZ)`jhzrj6UosZA2&6AqfXBHm'
    b'Nl~C_^3oTTPA8t-zd)K{5FI0W6)^%V15qal*M2E>kr)m)L3r9rKcJq-9jd1^Z$AxA?UfNlNOp^Qq2!1C|9Y75W+BS#sb`K9f?+vgVj;^t8KVrqTkSJmKJt{x'
    b'?|UT1U!AIlDtHkX+*$f+Gv6Jb<pqsB(zg~QvkzB4R0;@Ue3Bt)&X`#)H<qq%{KRgAUYZ=hAH{Vs!zV4>rY|$vE-Z_=9Q}cdz!Lp@^69}Ek3=YvBT(;@WkmXp'
    b'cuMyC77BZ$z{6u>XZQG#GrWB)BiT%}a!NBCM`M?OzRsU8AuQ-KIu4+3vf(5Os?*QAG_hz#e^PlTfDc@1x`h{eN*RdFtLf;42L)kqDMpaC$dvdqyVAlSqvhwf'
    b'09v6Co=KDao&V5+mtNu)>pUCM^iNbKE?5-(Tep_3QaDWAwjo!7W|9{wauy!MCgV;r%bY2gI0sgKYEliI{7db)lknPDBJ|+JU<G+SZFcCwUI9!+=ruT4OW_;1'
    b'Jto{3Sec!NPt3z4{BDK)?fv`enzP)7&PY><6q+OO6(NIJe+25dRf(S6Nu6u2>kZ=-=R=OMWy4Q?fwOea)R4%Tvf8N|=)g(zL{Rvs1b$nMnTI2e^axYvRW<ZE'
    b'a!JwX_Ea_YUN9SeG`&6iFrO1cPVg}~?t9-BkN503IpnV>LZh(T@bFWT_6->hO&{6NJ3}nMrA~32F;0F;ZUxN{snPZm2(Dq6G+Lb!0hbHqnsv}3$5l=@!czUv'
    b'iecn#b1Rz5U%)HzCNB1*5mP)zelWa2Xsaw9x@N=Ky=l%C)vnCxR<3O%(sT5hbV<GYn6SLnS^d(-S<(i+<FyW)4y|OWBF}w~fV;p>(IZ2$tT#W(_ze3sJ>@eN'
    b'o@)Qz0^sJm4t*)@DpHw&c!iGx$y((Z*}z;q-9G$p3;F_l`oXslvtKq%u~vw%+MuM5x?EZhN<vD!tx(nGDHz^`8^yX|>zcnC6(*FfWe)vI?k&sNgwLhLM{Sgg'
    b'(dCz#gX%y`ew?7}_7zo#b#rR87ht~zu!Q79?fKK0>kVFB2A-u%35wCkbncKBj0kv@2K~Dh4X{I-y!o$0Y_e}X54C!`*Ej}?1-uK+gAO}vkCp^C%|B0p+(man'
    b'c0+jC@JUJzncGu(NZWT?fV~jkC7r)3mv#z3hzdn7NX6RMr>E23G-^4q0d&B#y-Z<l+}ju{(<6f%#aTH>dYXfr1d2mue+UP8JL68y{(4C)!U-hF5ng(a)>ZSE'
    b'wa>c(Vz;98q%6X9W??5nMWxP+>g1z&+E~uF7f@JBS4~?IAgNLq^5IT0ls19er`Wvq*CU!E#uQ?Qaw`JtZu$bVDh2fx$^TL(4cWe7c9GO{Huz5}l3B5&f7%GW'
    b'+n=r{GLS%~sRHy8I}oSe&P%P*VsFrAhFR2{Fzt5VI8u-zk_>6DJ87zFasYO2?E>zKn~V**z?O7a+DJ*|##BPwjZFJ#nupL=#}6C9DJQ>XAaAXk(BgM7TDFyX'
    b'xRtVlpc2;>b#j&7FT=vMR{vKnoYOY%#5KQn@r-{1G0vEV$a2yQtQtD_dM=H>7>=Yh%dZfWSf8DLIK@76{lzjzG5rl%Ed7@bsXQYm@1qNz9yJ>z>d!(s^qlM?'
    b'jv)yh(v`J&?%%*$xZGz#jEB^?C=F_CmsIRuxXkr%m?1kweUqO3ujr9hPNZxoTY(M%UoN<wv^C_`E3yb+wm9EPM`TwsXs{o^GjIe-<NTMpTB*{(TH@{CkE+&v'
    b'#)8fDqXk3-*U>-MwE@}6EBTWv*)o6l(!5qdA(Mt3$<Qut6Vhq9tk2C_R$!z^=c(6Maji3SL)e4S5X+vz&w8ToDcLQ1=>+dbOgqVkevPB7(%yZ`lhB>@nz5yn'
    b'pb^B14w6d%B|B4NgcmGg5}2E}<b_zF<6Ka+9x1$S7X=gaX46K=VC%2^?-ZBjl+bpUxrO&8U4gxp)knA^>$!J-h*e%sOTR-idj>-x+Y|dZammJnt~t!EQtvbz'
    b'R9&3Lt2UDYuG85C)eHW7#qC5Q=(tAb@fV{A@1NC5)<gw9%4BM01Nf^GzlwD{?mVBfN8Tw9&Cib`!$uhu7d_9Ki8*=}!s=3YGf!ZNc`B%nfiFbl4x`g&-QyId'
    b'={=Js>(>ysgKwd<aerUnV96GG_i|G*ZPI@o*Rew~Do(M@sNa8fl){H$yLfX`81?HQaaRAwYP2Tg2lo#jEF=j-R?kW^gm+Jd;4;pB9DZYW7@JV@qKuj@06>{A'
    b'eilJP!vpp?X7?Gp-!U~Ex`QzUGZ7R7z}p26_)d}`2WC>p(cc0V(u3yb{k9><r<b$C=r<Ze^YCZxZ`-q+bJuMqjl!yKPF~>2d)qL!XmPzqjhSpWD%t|fHv7c('
    b'BnUH4w7JkyQ##v3XaLa&{w$QA<FETyQSi)D<_>#p-_VaWFK#CP>p9xT&|O0nHw@vZ%Qp{EmK;`8*ajgkwRb`vZjKmxasCwB=nymdfWqVH|C2X6cgcQwBB!CW'
    b'rCS9q047wP%kWaODcWO>)Zug%^liJ)Werpd*rHIoW^krhsS4P>@AXVD2uGz1J@S}8)OvJRVs-14!=5(t8zo3y0k7TYGR_$bCJ&qAJvtYLWHKB@r{ivW?|>A+'
    b'H5T4GpV7c9t1I7*G@COvz7{Hfn!6z{CW8=nw~yT!ivX5Kf#sAHIA(>TFDua_UAus;V<ufiKcLyi;g<<&<mH#5fAa(H6~j2dx&3qlVaOqCe9~HlAa_=B%#9fW'
    b'yXpG>4BL`^(7%~rj+JFB;VSPoK$(ufR9`=y+rsiBP9g!S!=>X&;H>6Ve$?~YYhgwp$eAQ}GRLY)W|9O%=`jQRtzAkV+EdhU!!s)PPb5cYJ=PP0G8nc%ooGXn'
    b'7puPSGKM6N?`N(DLm4oLXc})}iXv;`ITCdf{3Fttg=D<9FvbKYjz3Y4MzeqURo<^mrGTeV-m`>9tp(~FIKUc^VDy5c^?v04V;un28UU_BU*&<S$mn@(loJc&'
    b'h=a5U4u6--D29<GXTT+zL49Gh()sk&Oqi%lLoFfiGf?&IFm>tWBw4k}q8SM9oW;F9^@*1PD6`DO^%W^2`qMvDLRQQ(Mi60daN!CLQI;{4rB3q-Jvkkd-#SQR'
    b'Q~^;-lsFd{M~h+|>n38bW*EHs$E;vJoyHeT&A!Ls%*6-Q5>9~f;V+<z;Je^2`nsR_(ZmIi8sD0r(8|yIl94S@PlgTPqAN|I)n=)cpOb91Oi|143caqzs{m6O'
    b'P>PVm(Rar+ViENTZB`6}o{W`c-qzed*R4n+D=?V?%rzTjMfQiV;Za#!OHPFM4ZrG=ln;_hfZ>#*oCbk(QK>jFYSDxI*FS02XNNr|_yw}p(d$bIntq|_Gl0DN'
    b'1d3x3+dq`V5L4C^8-V&ZpqzG6{s8+ST#NPvVcA+;BI%a2Q!?F5v6kx*37_>?nWRXqkZ>&3aAK%KV;M>Co-`NS7lr7&E~ZM3l(3`OxLS>-vvu2%2JW%n){;PO'
    b'W?w#v*GBb@v$WgH<Gng&bF~Cl!yCZ4b%)s}zsZ4TbiS&zlsW;+k5F{;%cvq@*A!vYUDics%oC0BQX4+}Yh)|qm4eO5I+#<5-4&-l31s~4#<Dg?#--NdZ0aCj'
    b'KqLA)N;|hB>Dd}2M`;&r*BHBc>*m^Z=o{kOZ;GrBW;KkQWO*^HCULFtLy*2=c?T)^cvzR@IlKIzO&&QB{~#H$4^EZ>SPmxW&(f9ueONgvB9on1@Qz4{MJh2E'
    b'n&O6<gLsp+QW;c}@Vo~WCH2R{_U(-~Nhcdn180+_y1*Q4W4ynT>5SSMc|XZQ{N0GQAq2IwD8Qo%pu?XD7PZ)I=6wbm@}5oi<ogH#8N#TJ_9$;9&2FMc!4NWK'
    b'-me&xqkbnIt-(zgg&>gnsphpbS%FjtKC!X97?n9G3vXkHy=(!fHSvaWHC(%y3%_EzaYg6g)VtlkUb!l0BBhAc05ds#!+ePw>5pK%E<K7YIJx+oX+8ljh`jrn'
    b'6}SJM0ZR1sY7sCu$jC<jLyA*9VHT#XMGZs~!B|AP{(>~=5<?uJ7qi|!=Wh+M;CHZ9#tfw4a@*YqE48i&a~thN;i<In2lyxtfreAwMx{)Y5s{k*9^O;ylw5jB'
    b'=OJn(R|AEb?Y?xF0lF)4YdwMBcxT419)J?*-kh6MzT7MuB$k>yLZ;WTg$lIc_i}yQrU-XDb9!e|*5^coqgrBG9Y3s|tVS4+!rStI(*0I~3}QwdGn{wzRX$Tj'
    b'e0(U85jzp3w>K`mNsvzx)N;z8K(Rwm$Hzrr$uo3`#%ke_UNg@ybEtNMy>3oGVT!r^7laQGBE<88x;7zWGG>;%W&!CNEd;FyP;!P3GZRNhiJCbHr3ic2Sor}U'
    b'M>wRTS1H6pqvep6XmvG~(a*V~YV2BXu9JWajrfi$A1;6}2PiF#p>H2f=<u4}X+QZdTKSAx7u8zN23FIM;Umod=ngAoKGr=B+39W{Em7o<KiHD4MBA;PG#GE)'
    b'ERdZ*8SFZm_`Ex)7o-HkJiTIRynA!2Uenz${#=eIpn^z6X(KZ)oyW%6nL~k;>t)K)D!*36Mn-%V22K{>sPFtoJdWC6{NF5(zBO@vAY1+w|8(E8sYG3O3X#8n'
    b'cM-RAK236Q0Yx(8LMHjWP*R)Gcs2c=91Rsw=7TCt-!>D&UE6D_@A+@iW+Wxc_^(-jC6rrNR_K!N4)qesC-I@K2^1j56{r5rhu=AI=xM3~9o_5~?SZGcQL*F5'
    b'<|O8$5FvUxxBs+!Xcp;Wm`4L%SyW<18GyCV6X7sVesvHw8BgznoU&E_ZV`@iz{m#yafs5rxzYv(x9-%0NB3tX7~1y$&xQOdJgwQz#NTd{s<6MbGs<<1A9(Xb'
    b'x~_E7UStAl!ucds4UjaPDtt_1B~%~!HvQ^c${>1gj|V+t)a9J;tFl?_?<x6k>6Ti;amhxvOrJ$=Zy!?jx26=OP!CRC2dQ=4l$h)AV&F!nL`$ZXOQL_@%CCl_'
    b'9O`7)e2xXtxy~gj1ct{e^sN0)rJ=fkNZwscAtBaNmI#M74~^C4hX870#DWfUQ+fV*b+XI%PQUX{OG^L~R+!n?j`|xXAQbL{0XvOUmHryZ&?SV|y~jQbW|7Y#'
    b'#1ia$!Fk_9aKm3@W@?+wn8`A6L(zoXDxg;uO<3Xrn;xA`(m(G8kh0bQID=(bzG<2#%#Guh|2jgb{fkyKhCST=zhA_{+MLV@=o5|s)JNh0rW(^-Foj4BO$D~N'
    b'?~;7Qo^kY((G1TAdmJqGSHxch(GiZo;jK?F81%;IzSNma`5KG;U@dn-wvWs!Xr$ORSH~Im-fxEU|1|>*kyssyz*J|g_U^l4L8tfYj^kWTzPB6#tVCa#q_!}`'
    b'eV0cP6dBUwudUIxY{V>KzRw!0Y9T_Sy2Oh*PYdGN+@3b_QizHrVGJD6<y8BrtL>FunlRct9VcV$R<vnC=2dF!K0avI*9wOGmsaz?^I8dp?@;R;E_uGPuO?<9'
    b'6ZTC7Q3IaRB`?(tH1_LPga_U1pK_I+wKA*eCYze#7RRK>t{(@9rdiHj3rp@#A#6olJ1XSW7SnD(>+4F4dzTLb^DHhsK%tm1W1k-UPE|k?0jggmLe+Q6p`=hD'
    b'N)1ks6w}?%JgOJRhJaMba^{^Jj%e<-$)W3S<V1bV-A+-EI>4S4$8KFp+pk8JR`UH?fu-d?B}ETe^?^xkt;_%Ag%=$R#nl{6w$f@;d<)7}@ZF@KaUyjK7D8;N'
    b'|Bq=~F+}N<<bW-S9yy)W66<c!82S(A)K|s_B;?Q))CJ&6R`*K=$lkUUvZU;P49Z-9lVl{;3~R@&ew7kKbeKd3Iuq%yFO#}=o1F)OD691Boy|$)E+ejvVKBS2'
    b'7_rXIxMp<zin7`H!R9@zMVHgh@~z8f*Jqu=k88xNCMA}jEc3@pnMpY<fZP0ra!er#+vON%EEk<=cS>q;<T*RjnBdOfBkt|4k%ZKQ^y{@<&sbM52KM3&T(HW?'
    b'XpWpruSt|Wi<Hv&mV>{Qx~)$$GBFG>9SK}dQ*Lmo3zC;yDvc%UwS&zJN|WV%kD8wUu<w1{FK!y$F6&hGsq|1h@RHB6)WM=YZyHeV&tXVwmNzVTphe;08fW!h'
    b'MtlHZU^AJqb`>|FWy6V>Ev#rr$P!&~@FoomX@23458sFAw|LyL-K^BB$Z7QM{#&E>NJ}NDU=`XH%s0c;c?nL+Zr3xgf+U}U@jNIT$w{TYm>FWucJ9rtNXM@3'
    b'oys&aIHZ3jCgx5u5rBh1kZ@3LIco*N_V#1L6o0vT+pGPXcKcQ-N+9mI3c1Wt5l%skL*>I)Cm!=+q5#=DdIYZqKa)zPq)qwO$;L3hL1Wt2?S_Ni55O}lACQDQ'
    b'ui?z)dSo|GZdN&bwkRyS1Z{0T?dXHETo@IQq-tn)xjR#WS_XMLC;K|b1LcO>e#y#Y+{o|f{BhYca?*ctoW6e5#tt@z6_vskyXu~+S`kick*oG9%TII2+-c3M'
    b'$#&5(FSH!PmDdXVX*7M{Cc^CbYyc@t7|2zZ^QCvZu^FHU3|(ji;(yCqo#mCwOnQ`gF7w#VzjPYD0DrT~;EsW&kFjD*$IIB@E)#3Vh1sAM%~Ec0a!jGjq!k)g'
    b'?Ny9ne~3tOsOavlo^hAB2;aCV6C~-1{&<iz8iYelta)ZlLkwyivE|4nx~i-=88-36Ha3zCwyAPlJ`zY?UT)FzdOx4{ccbbRIPT28CM(kc4akE~dHium*lS?j'
    b'#6Aru37M0CLaiyYWGmj6=c{|gU3Fb`Chu05YmpX<RMx3~(1%e7ya^Y9*ztlbc=_)K+1H9rqRngj4%{&GDSad-Hq-7<I4q|zWG17C0{?ThC#bafu2rmZVXz!{'
    b'%)&QakxnMGb9VAyWNr{j{qc<|ri&3&HW1s0OIqC<h0=R3XrIf&dpJ-?L+wOE*QEDEb;$jwv+wIY?_xga@<S1SPYou-gbUX%0jJMo3ugM4@=_(d4#ESYaE(-H'
    b'uQ_r6&+|J*Aa;tOxvrlO9T3_@4T&VBE`)Vtg-rgF)muRp1QDkoCGyQR^$b(NgVO7Dj)ui%K(hxLF>;%xGE_ctZg{`N_D!Vv3?ERC8`;_miUA+6XIs<5^T_a4'
    b'z@6=H)L=l()$~c}bq62zyvHEZ*^Kdkk|$WwN#ql3)0>T}X=2JL`K+^_p|O>Jcu@f>5cgLkW@m4m_ZjQ+2>eqhM%!scTiZ24|5@5@Y3S5|E}r}0^0<8XbPbW0'
    b'A0LLRptk0Nx8fB>H4Oe|fzN|FX8CXM$enGtqptW_b^h){2-Qs9^Tk$_`NJ{XL=p;lf5l0hXV31AeZ8t_BJ|5NTi6XO$gi_sgFlxo<nP2{pdtGfovZ&Z1fJMG'
    b'BUy?zp#zD+J#YG6Ziu4Qbz5B9LN*`K3^8~D6fwd<yYRP;?DTZs;#-z5*rVW=Bdj4PkDZrr?D-Y=0r}3HXf<@~#N;oxD&M$>@9T_ODnRtwA(E@iRZ>o`Y)Yp@'
    b'cg=3L7eb$WVMw4**f^b6_<mpPkyTpEpEcr@<2C-V`C37M<w4doT72asIs|x+t1-d?9*1rPh!J#EYqV>BZtNvJs}h`aB&|BcQm7z=x&@}@xYaB!u)rc^t!n0I'
    b'eQ8;iX(rLPcL?UHdo;Jv`u>5;s}SXUostF-=@P=RN1DSxuU;f8VaqP}dokTL*;YQKt@MtiKJa`I$}|sL_Y7gV(mK@S2s$C?H!4@FV4Z(t51g<kH44bxLbGel'
    b'E(qV0;!%|7pF$&47%P~za^A3zVDct?HT^f3hU;3#Z;5e;+{HR#<;unnSI)>B$~^4T9)566Of<{-1pzeHndQ0^MY0~3y&~65k6#|S#qO0m8|tHL4@=Cg+gEyK'
    b'b`A0NQ<>A|uf#fKn_BmX17ePfGF9q-ak4=awHA{=pz(#{Xd6y{Clw;QnRPjD+ruhF2lq1dsM1*Ap*|}94lUM-`eXU>eM);dY2mp5_IJhzxh@X#bnq|ltv$G0'
    b'DoXCu`k&p`kqY^>Ayg=(8MJ3*Y1+Z%OaZ+yf*5lsXaXD_Xi<z=Qhaq=?T!|sbqHc&RK2`gE~oaEpJ}u_ekB015~t~Hf)O}?7S~5VifdU3030>w2Ku0DxB8&!'
    b'9pdC9Pe1WON^9*8uUDg;mylr9DLh*rQ0$mk87U3QUoRA!r=Z$Ozt8!9&*rf9EvGrlHVYxk;BVgP6EoQ0)Zp+%_#MC4R3hgy^QmVJvH|Sw@;N6M;!*ASLXUe%'
    b'#qTKY@WTu{jbzXDHtpTEP448p+Xvi=y5x9bx-#i0*QK-WV;o~r*@4|02(DC+i}QF}7sm*6PH<+sT>?;us!&144UUy-NMe=$&sqich3q6~9v%ZEmr@<rk)+Vb'
    b'xDB2l*}}cLl8T;1x}VxLq8m++!BJX_1=ZY*lsD1VIQ}gy-Jf~QNao7K*L*|D9nPw`spP0rTVBhDqWqv|`x}at^jYH4<_CxX%Vj;iw%;%Ry3P-+ATd7k?Pw4o'
    b'`vgB4(IR|F227#l>Dd{|19(8uLfv|t=Y)Y27E*Wg{7U+PdR`I7_3XREv%%Y>2g=$(Rm3UdGT)D8gS^O(bg>r2eK!quAVnxKGd@Ejrbm7($+u>z;3~rUH1G<I'
    b'Va^b$izyuHJ_SRFNDK?-ItiG%RLz4pi$+w--Lbej(bc)^v>z3=)6oOu&mIbsU2LikXCi<vd=;X4@ZaLye^n1!pCoB8B^X5T(6Gc=GItE{18gYDIy`%?+9c-*'
    b'_0kYS`5#UErRYn%q9;x4=dTz~c;(Ql(zH=#Y9ceZsWvGB1(BhQ!%?&{GcrMy*2$i5RfcbC05ZQB-eJnpr%IyOq)e6+xusKFHoJpG_F46-kWeSDO2G(}e~Z}h'
    b'?v#l{rbU1vDqN>bf|*fq*r3A%L5&Qj0~NBjQ-vlYoS$N+|HGBlyag09r3@B$*(8nJ1{rw^7MZ;*-<f-(_12vOD0o%$0}uNVP31dtj?M1F_zbanFoQ@%CW~sx'
    b'jS_NRuwdBJ7fGxKG-w-!2XeW-Tgq1oWslf^w#S+q(e^7jQy#0rh7*`jtFHC_An4&ZafRpljhO4)ke$F%RDb~4VpL_cE%g{}i9x5~yy=c)wC6iz$kluV(we7;'
    b'H_9Xc{;BC{+*7V=BMg+51v(KfY-6ZMU%)E*8Or-%ZQ%ivtfsqyg#jy#R4eeOzG`3Z7bj7p2;oc_yBL9;;T}|Zsm}LKNDKv;CC&FYxZP?*xvh)JKGN`qROLYF'
    b')m<I>*<gGiOpx5uJPN(+0RiYRflJg`6=RYX4Ivfs^w59!40Ll3E6CKzc@Gmz2BARIj+knEj|0h`um^UoEt0K9b>mOJ0MkTi41Rh5$)#wiSXeTRPpc}UH`P23'
    b'6oRMVr+KbfSJ=?GfV&NVLr%2^VcW>HvK#Jr{|yQ*xenp?{C?%PK*afb41YP#`AY<$$}TN}R`r)ugx@~}7ZQp)S&<iqDF{-m#-8KkNZZcstAfvBCL2YRmtSpS'
    b'&lm!D#F=-RGhA7ZNR5~~*x~b+KhPW7W(|BC^AGJnbavj*4q$NPBCh6uVZ2Fguq!P^mX;a!TH=P`IYTL+B&O?Et(hr?zNoOkgrfK9FlXy2Hy_$)N>g{Y48}9b'
    b'5vzj<kR`585lrQ%y_DPr^{3|Wye%`V^oIoh48sn#=!Lzn1Z-tmmD_=DPZ^FXQ$fxiVgV|!w>oHl5eLCK+xf+WE)+x*(MoYop6pAY<u%xo1&}<o^$jDfm4e!u'
    b'L2#oM$h78{b%|Eqv|vyGRY{JyM=}9N&$ol>;tcCG$kV9NY&<@y3fFq6h7Yph)}6?x%(siXT_aV@f*l5Y1monpZF&X(KW-<-TCF+#2{MURGEa_ehMQckZZyfu'
    b';zAZ3igyOTVsy^fA{}%xX6hxZGup5YTetzeL<J*gYC(wL8L`9YzW;B=>D%R)M6i*2zdD)rF5V3wk$){@KX3?n>WzwUFVC6vvM&w*BnU}iSIkquD&0;ONWPh{'
    b'8KjK1zB09|Q=+b9;#36ELs=Ep3yeGG!hj(g<jE*bNyh%t=nnOHRaW9C#e@o0T?Hf%C6gQhu-LcDZLkOjV`pmh{2TS|Xoh1QlN!5hx2_6`csW=j-{)Ep*!WVm'
    b'K8)w3?=0r<+T*>l+rbXoM3>+5_OD`rt7XKfOF9s(UmvGo%o@@~^&Cig7KDpM8H&pn;i?)L47ApU3@2H<ch9fxO$rm<wv(!PRQB~_-eD$)af2_)poXjihLe1M'
    b'v+rS@w`cxX+CGs1mv?(Kw2k~|5wY~^M*<jZH)@!8xUs(K3_p#FvFi^RNWnKlj)yunHt%>~^&&Y*t}q+cMo-*-ipbD$T7{wxF8m!bJ)SqO(U*#qc>54BKQS%`'
    b'd7-)}Zvxraw+K7zb``EVLsS@C3jM6EL9u3S9Cvd_4#*81NIG$ZxAa~yOVnvTJ53Mq#VFWBQ*W0Ner7g%A7XZ`BH%`4@?bA&n;77wW3<!ChThKM=TeU4m}wQ)'
    b'$~d0g@=3-@2m{O7wBRf@6Rj@gEuUNAH4N80_s1GcMm=)d(#5%o1^-4}gTBYSydw*PZA3Alw^3b3N%hDlbC5o?&Ml5>ku<v+-T%F6apI5DNky-rTWISzyG7UN'
    b'AWj+(4JWAl2vMy()u>jJKJBz&*pF-)D8gc`@sO)$)X3lyd5+s^Lz(!to$_iZ8`41;j<yshzx}n<g6zX_415wJN7WOSjl0#BRmCeuK1ei}IACDDAXHSF$Vo|R'
    b'tPK>vKyUCf!L09$s@BS$&mPVt`AWDOAvq-5(UAA0YVq#uFxxvrOwU4OB$(<>XY*pN2&>+8Cv0Wt*GZHSS8t!_ne_|vaS8_yxp^t+h1|K4Vd8uq1^u^vgHy)p'
    b'<9yc!C*lL3DNTfWq`|+bi5M_IKxbIUFGg=-fPRfBjuH5E_MM>C{CIz{E$aP=Fo#QT2;&_|#E?=KQAv(}2)zeHJG0RdO-KY=$ty>I!7q)a781qf8-qMP-V5T<'
    b'8%DF}v{w;StA?P`->rQgT7WXTWxXgUv_M{cU6l@}Tc%(JpJ1_K@WXb}V?F@InHW|!?mdK#`ca&MIjT9N&#9iMgAq7ekNpU~3>#QvY!`e2CyGLZ8#Br0v~&~c'
    b'a+uBsiG1>A$6?hf#{*O=)wvc(eW&{Ll{(Nzkc|Kk7x<64%asaO3fDd$582P0#<dL9wiecMC=u5_@raI45A#*Om&4w~hhH{z{NO={V=abj_czXGF&V80`7#e|'
    b'd?HRDlOQ@Wl)ANm<T3Wp4BKx*`(()2huR`~HB8YoE&-Q0OXW9@7qx<z<iSm6*Mtp8;Lx^e85GjiZ9hvx8E4(gi*ORf+g<8!$F`4GMQ2(v&$i_xA(dB#+h9na'
    b'>)&W#;U<J?ciGbs3X?d|wHhs_*xa=do#o?`5%zWFI9HR51d~U3hAN4w!CZnj=DYQu$duAlboo~wn}v}>&Fm{W!4aaP6dPl})u+$My%&#4ERFafH4DXZ3EdAM'
    b'vM%I=FQKausI5O|i!|AkOJVy0FxKsMKc4cw!7jDdLLQPXq)Q5~x6lPvXPclvMMqANwSj^%@cqGoyStfqoBj>v0^d`gCZc%a(?FE|1BY&A1}}s?^Z=(2CzHr;'
    b'h;^gY+Iqi?Wy;a;;%q~|eq9&%UYeZCWH8NfA9xnhal*AucI^;2uzGaPBfjS3GdHLl#evLMAO#NqsT1{d7m<>O7TrH!xaUh%`*kz~pG;R?Jr{WyCqs{&jI<!N'
    b'2oBCl+U<>el0VTpi2!Q8)l0;-d>-;!MRR|}B9^~?Z&nyb0hgn#_$$QPf)P>+wrMtS&2)Z@;xNMur(ipuQ_556pl27s^`?bR#d|)Ez#asyxkKf5ibPCsOmLKw'
    b'su=?$f!h;(xbJ?HwO<<oF+q5eqoa+rd^zO0s1ctWD+E>~@!v}>cRM7Rbe~#gkv>V>l<JQ%5|Ec8$tcuEmGTv3aJwijtAh@p3$OKI%VjeE26rW^ijZe`d6HId'
    b'uyE8+{6n6JeyaQ{JwBonhP<%iVbly3MX#5}`S{fJ5i@~b1kHT>DM}l<T4C$dTMQ$pG(@Bn1D3iz_<@$&ft@|*wQrJHW;ncQ1EGI?8)K4&pwT$}#!!gFSnR4C'
    b'^02gB=1ZDthY8_tTM9kEp+yBb;?Mlk5PYtQXx-j+6bLv&07I$(E10v3k92M(kyN{MV}EtOJc8)EW5b>6QBg5AaZug-qK}J?gsW=qUFpoh*@nUVI`iJ5Z!EoB'
    b'(*B=IQQp8aDB}BZFi?Az_s2W4A;BDaj<Ts6>spbF`a5q{2zO#tv$#irNm0jb`!qcAzd;7hVp6)dKWFh}84J+gh4@a9Tp1WquxUI_zZ1<xvh}>HtCGzYYquXj'
    b'bJD`V&)_gR@=e#^V7DO(-J!Cg5RVEuN`69f^=wVxG1z>GFKQM-)I}L<ZNk3Phb>)0_%J!oCm<2Im~PdN_KrPSK3QotQ`}QNAf5)(khWV|O9>$F0D42>+%}36'
    b'iq)1qs*fPaFd9FAGNiM?#Y%Kec-)7wOB-%aktV!hrqkh30!22OvavJxjv|W}@wbeUaSPtBL`InKQ6d91Y`w7+kXlcVN#@uKRVh=qbZ!@YA<HjfD5<$B51%TQ'
    b'a~CCHaRoO-DeU1{QiEvG%%;9BVeO?pRY6glrQ6DN5PTvY{Q2V$8|=ZOb3+hfR`Ia&3UY$~a2;OJ0O3Pn)(DNNQ=uwvWXg=&zZh$hwu+ZEA^88S|3yy^Gd$6u'
    b'W9h^r3lR2~0zmQtV&XcL^2n908=rzIL7YCB&NK_7q$qud=<Uk%*+$&@xs%LbKT?n-5mtQ)fSgVZG<~(?B+G20yAjXc-=xwBuKQ}61ROD{_65(@*nsIw!7@5y'
    b'kl;yt7WfHe%WJXhJd4v87F+kr()?^hya9iyw$T)p6cZEYEI$uq7M^?6p%QAB%e%$(WQ(<M6x2T$;T0z7aEc50ashQC-H#-a54>&>T=FA)u_zNq&vU6WEa{EC'
    b'TFCi&Pa7D7s@<Y2Fk&~4{9VB9OqkUJaooV+wAa2G{Y<i>uL+eK#-W5ZiB%}4v`3ZRR^}0ed9M~&@6vl)5i>&La5FOr6`rDg{_QjYX}BwuGm{zz>|1>ys11G|'
    b'pQ{~6ZxSMk3k41b?X8n0LYyXP;9+Em-xkQsS8n$e$)GIuimqnjZ6dG|dJR%rsZ>cIu;#i@VJ|o?lji|pwjUmb_09^`Zlrym9<a9|sNnUy`RE&-s9n1`pGUNZ'
    b's78G}Q7-z&bWx}?oXg#$wb<@H-X1k%u88E>Gtly{VJ}}|sJ^#f$xRf+A0wfjlU-$l3=LW^AAcJdq7ioPVsFD$<(_c6Je!uwzsJsxY353H%XM1KWGx%$O{?;X'
    b'76_IO0nr+kJjKVafN<966#^Q@vVF!w@0Q<3meh~%sR`a~rHyxY>M*6e6#yNJ$q4MZEy;&Qlt=peob4^BXgmCE3#EP9rz^0i?qh)G2qT_q?$1vd`{rb^v1+~X'
    b'2j~afaQs$lRiHUlrfw;+vuNCA8YfTP4xlG`b19yLDqYSa7jw2^a#l1+o<-s_)V8{uZ`ynj%6pyFCwj?Cx$ryPZRu<sk1-N=_!+k4w1Vg^jE_mkjXbl#=yeH4'
    b'^qM4CvEg^GmJ)W0okzcnuu?L^x0if8_mcGvS*43=#L-HP)tDQ1@-O@arQ>U}>r{&!U&PlsZ6S9%D|t=H>p`Rg0N7)g&BQCun?MX%)4~)V$|p{#;g_?qdX3O%'
    b'pM(+3&P=Qh9U8vv7wx;lOD=FIn@zte2X*0Utnfa6VlL@Xif<WPNmi@*Sbi4u4gK<$J{{)xF5w&{dHMS&XHiuj5M-E$MK(fNc_d;*(iop1T*U<fELp|>vFqo3'
    b'9VvZ7d@8@o%KC%vB{^{YddSw^0AB^bHCX&TSvNpRmpqn(;0Wdz^+o5425Nuc60q8|c|VDq_Uw6;j}c~3-n{Z4b7A$#yK*V|7^t#7wWjE)sa~Ut25Du-qQB!M'
    b'r2?6uQ63zC!Q^C0e{!a2B~MhN2;ZqW70g~Xq&W}MqSgghMIxq8H+wig;eHGoPAX%!##8xCT=IG!BWYZ3RDe13UJ59};))<3ljzd&L^LvA-&15LOB@dK_w57%'
    b'9fc&(@&j5r(PxEMlKt01z4t#u?uz+43-s{_+K8BrA!R_;y=75G5BB5tP#s8v<CD5&0LtTjpGQmn?TJCb%3Yd~qHJFW8+2J*RJ9g4wG&5}1M}lThXV}!Z(vYy'
    b'C?3IV31`{F-*ARrF$kr2&c_45uOOzmzF~86L6_B{{?dm=0I_*l6rQKW>0TO}n=fhNtvd;<5cwlEdW^c!+3Cb$w$O9K&Pra<aOWR64<HmiLIZ|&FgdP36U5Q^'
    b'452@`G&EK(V*|Rd9ZP1;b$8DUgOwM!NMc2^#Vduq%Up5FFE{-@j@$g47R)Ym1I97$cHU)Eug394H6H|Al%`33zJq@B!aY3B)K}8M+-Ei&&Z~qmmH=n0^)!uA'
    b'x~sfOA;!c2TOTDw%Mb}w`4_p2%k$J8{&s0Dv;fFH__Vhv#Gkv_myv(r1W22K|3KWxvDNM=D6dcHACNGA+JdUSQ%*YRSOV_((IBa{*c%Vy!HwS|OQ25@tG|Da'
    b'_u^;ZP%6AX=@vt@IR`H=9jH7pCuU5iGY=MXimd>;c(S-c;ULyTX_8<V_yqU=EOHz&67z|Bt*K9O-8ZGCXx-6oFcwjISgE^nQ6}?n^G0XwS<fKHM)f(nbUYl!'
    b'T#<lNy|NcCWOy-7wz|?%Dcpu-H^NQlA;?Fk0>L5H(yeLs7q`eVvh#k8OU&+Bx^5<(IaV@VaJfS7<m=s3o>WL_!oYMS$qfz1_KQ5?riqWY5wp+Av4YLtLeCCc'
    b'u$v#PG+PNtx|!d@gD;3L9E^V$B3B&d!Px7u{{ExSkMAZ9t2pcuC$4Xv`*xK!l09^co&?R?rNOvIdCLq<t4p1?Wsp&ltX6xg04rhy5*DoALNhV5=n>eg-V+mL'
    b'iEqvqz<zA#Dm|}iM~4IaAI%Op(^G6NYA;{8_S2Y}YbFz0o-Al>|1r<!Dq4%a!owb3k8+ocIk9G_)}a4I?uO(^W+itHim@Vyu9%9Md?wGQj1|B+Sa%kqP@IoM'
    b'Ak$IVvm(}(*O`F|5s(0Q3J<oE-Ij7bd#a)ITmXkpTk_7m=<-x~X-@z!9ERXZMA4ykovyTi`q`%uWf3Zyd}_!8j>e+t$h_lyFT@4-mPSHp3VLYzJtqrkL*@(R'
    b'SUYP`XM}hMmC(IPfWFLXmlw-v!G9Q1Y)w7E6C74T#R`HyBg}Ej5yNG>V*H<wzQp(-j|TjL@FqQ0JZ1&X!Fa0Y`#fRVl!o8K`KMRmj5)U=kNY%%QlkC46q#KT'
    b'!9ERTYg#OTXaDMx2^8v}+)8<CY{NS>W?s#{zCe>&SmfuP8d9y$v+z&GOT~$?Jw#UlBOaiuUS&2TNQi_i);~EBE+Hu)pe*Cu3;=c=Ovr(C?eeUc@;B)MfoYd-'
    b'VGMQ6zF$%d^SH}KvlP+tWW|y}xvg&Co{x`Zrl94coYUP}`YV$+Zi5LK{~>u(hKvu1MFb`jwqYo;un;_~Q3&WLY|b7m-{Z1q>)QPt)PcaUP{83*g_WXYBC#Y4'
    b'{i?Ig!eA3}2HYtku@e<T+sQRWeKfOR->A8Ucfc#~AI8Z0$$n{)mTq0s@7L73EgjmPNSZp8LRXotPD^-Db`#|8Ee-WfS_?V*K~wi#1Z@xsVD1K8PF1?qgc($C'
    b'Zru^m@T1(K8jcwS|J5ZBEG<JW0%ygMZ3t5#j#08SNfGMp0ud`&feL|X-@)>g*U}Qp>X&|><JT5T&XsCi;Y@Xiq+jn3PcCoU#`&w7(Ku}{A}^!B(fO0XwvDuC'
    b'?Pn?pS@1cg6WINaD;6ZH&0}9=T>7ybyP#!ZUO8064x!gJuZzS)oHZc8r{ki5QLGR*rx3h^mD$I>iX`}0SQNlAKF{8({4U`Ox71Q`bA*R~exh)W{>0YImiV;!'
    b'qo}d7dPfZ}&h3nC$c#e9woKbfWRk?Uw_Iq7<EERtX1=pw$npw{hLAFOIEL|KR^_4T$%2qjsJ;s1)KHR$yav=Fd(&AbjDkg{^l8(YeZ1`NH~siTt7E$!__Hh^'
    b'`^VafTu2rs_|=|<LH%DhBk`%;!R?bBd6kECBUcTT@{t!>N%U;d0*XWQOQ7f~01Q)!pv%0UTS3IHg+^S^6MB&|?@e`9!{RQ?KM<l<_)t^3R1lNwg2Hx_yl=Y_'
    b'$)<C#Z=HL1wG~QK!+mx;J;}m)hIL)Ju~W%dn;UyLZyU0i%LwcgCYL0zC2z@{+Md>TV?Te^v4V!$2-1Nq{8u@2NgGV18F0rzF#ZdW$=6SdW0*Wfxg{OwI}0+{'
    b'I>I-e7B{>_=WchDu91~)v%oPqC1GkS<3EAaLkb@_;5u)eX|AsYH3LhWi2EIq8b47R-?vS|eY)q_)zUrK`7A@;FAQ~JJk678f92Z6s&&!MKYWcEULwjtp+-Zg'
    b'<caS?RA>p}SvF*NP3KMW;PA~gmPCTeS!;^!YIrqJVOmTs%e4G{XFWcv&*L)s`7b5IMm#~?lQ^*{3&FmfVno$gRDi?eVZ;&JM5?NKedu55bH;mmAVe0%N?AtX'
    b'e6b|dv{lMJOs58CqO<&{gFKqLcDv>p+%h0y9UA>P;h_@tj{VC>@AX<Xz@zkH;tM4-&KPikoJ36te=`WwQ(*T2(t}{11XtuZo!(T2AYAx;F}ALEKadqw4kMs}'
    b'l{Um~m5*HXIIk6$_(GvY9&czcei+|a!O|7fs4+^Yjip6iXqoJB52=dClz>W*?%)@C)SCh+>mNaOsyE7gl#WZYL(g$1YXsl$WlHynjMQCbP}41S_tUpxQxtrb'
    b'#9<Lq^UGv_C>2vaYh*jD<+)Ue(X+f4PMLuZ7q|OEuSD46gh%?n)7OochJqfL+1RKFFa@R#R)gl^8YmmXS8U;0{Nc3nk@VCwZCzL`Vwk8`*BoZ<`D`38rp26F'
    b'KA>s%6$i_R#f&P;T&$YdC;L}$OcsO(Y@_pyt0NSvlAM>&TU&$C-tHmu2y|}^AE|%Seu9Pp+B`AMI*T=m^F1d~iV7{?#p^*jl1`e0qWeDNGz;^AWGr+tCaxR0'
    b'=_>=8kx7C&j1TO!>AI;<?OEU*C+K^QX)g++6Ycaow<cuCz3TX{?C&`52bu?AzPT9zfZAf0RgJXtiYm_~FuDw?ogaZTIDb9~KzmS_BJV$R&GK_NC6prQ&@rzL'
    b'P9Lfqx6|g9L1g*T+p1ykaexzbfIto4Bo+Vsq5Y<70Es!35*R9@IUe8J6V{XYv|5ISmKm72W^yVkguhBTf;&pP%LG-+ej1&YFcLVvt@w<yUXM6dk)&Ete~)Ax'
    b'KfG)USNUtMHL|`d#^!K>PS0Y1GzS3yA+Xn4a&A2&P5_|-8$?(G?E9X~!`~u88_ZanM7DdyACo>JowL3{Yle9~E__xKr!t4h$AdN&F@W(-dnY<J5Z>?h<6$K^'
    b'64qF?0CUZM?I}`S=p02^e4t~{2Hm*s-G%uqUEdq4J!>XmOx}-TFpT_Sv=`i<k^;B6abhp$HTpM1D=H$$a~JgDnXZTdgWg>y=SS>=z9(Y2V~*F(Rw13qH9r%1'
    b'%O`)9jZ_eH;NB*<X&ncDX6vEW@6NhET5aOZ`z+^gBqLI^AHh$)bAQ;Iz<%-TJ*O0ZV<Cz+i?A{Qr~&c{Q&2}D?80qJ&fBQ7z763Hgk&#<$=5^7k~Nl&5;jwy'
    b'j|2w+jG7O+;4PTY>6#JW?aL`6X#gIMB+E=aXZaEMS+jbzFG%3}rCIgrbZF_YK$IRr<XB;E;`v+w^6D@QV3eG28&W90oJS$K>ae-)zTapYaw1Ja7)`A7r{}qT'
    b'^F%y11igt3O|4~icU&GK>O%;_okqti>X!mWA_!8zP2|V_xdWMFM<YiEEI<dzBmCQ5)r`x-$|Cymd^lh2F}_og>W~v}wO1!Boseiuex$4c6Hh(QIFBRs^=mrT'
    b'6{xHI$-{^OdiRP8HwsJ3dkR)*<G=;3>G#c2Vh1F;`=To<ca1qPW!Z*gt__{0{a@ls)645}Bi(?I{L><O^YaE6G2brPGsjdOu8pt%TzYsc?)*n1*?q*S3*%v{'
    b'Zmf~iBQ>96lH9yXH6_gY&p;O)&L2^$*Sqh}Hf1@eK1Gy4iR<><DN;oOmhCHXOOFZ~`4w)PzMcRaehijqLNf*VB$yn?k$QE*=7?bbdR3zg!i9$TRPD+o3iEww'
    b'Z3}U>(Mj<PE*!I3d)AalGMG=UV&jq}!`d_*6gR1cK)kZzNY{g9Ng~BEGU$YjI2dJ`?MEJ+NU|2wjOQ(^s_Im`Xhtmu03o@U{<#hsHfwMjfW<{s>});>ioy(C'
    b'6>o6cDpYh(p1Aq>=K<aUWlK<w;ITC34I83ap2r;AJcs=*4VTSRuiJ1$5^pcA%o%NNW{?c({~5)b5o;yKmFG6!UYj-Jn1nrS_qWdzKXUi81f7lL#1s@KT(PTq'
    b'-6qDN+8(llQ;&w`X40XcBR}|M3LO}Ec>qfxE~#>tpUv81T-RBHqj`$*2$nZMCA}f<R-<@!KC_kESYjqIv%C~hJLNyz)mWcrDk<U5D<EKS6B5T-dy{L}q13y_'
    b'MB;pOGN-?Mx8M;x+34Q%(ce8XccUCMV##RVh`OsDN$N$CUh67_Je@?~EDLg0oX(pt3G0W0@h#6{MT|u7!hKl-1#R;!@<O$p)0`Rh^h&s!0Qv4SuT%Rxbo9mf'
    b'6&FS(#MnD6PS44A(@vR2!L^>bHNyrX5cWY}o7(asc4O>G(M^sYeq+GTgfc-V86p26jp+@i{IaX+cXgm)VNplxaN!-Y`Ri0kQ2depssT(VHW;*Lowm?7{Q818'
    b'Bh0KXs(Q%>5mO3HlJYFpXPiKixr_21pyC>5!TrRD-&dg~Vz=T_N$e3x;EMM$cYckwojxpdT7}J9;xgglGZo2(T9H*G6W^W8DKGoV5tvvwv%SrW40v+~BYhUB'
    b'(GStxQSBd{_47V)m{#z-Iwiu9_Y=Tb;;>``v8Mep0;M>tNv-Q~<P4}1Mp{EzgbMxSqgcU9pVt3l`|m8FQ7cb0k1!_OVOMbpt1WL72*!7p^QNlL+^i#!iLe<;'
    b'YN)YF{R>fdrf3Ya5~MP`cz~6GspspoHH&Kb-)j7Fl%p4LE=FwqvN}UC63)R9dqlOi-n243@cSzTH9wc`k5HuCb5?lKOTm{iVRWY)gg!t!0bul6spAOItpEB!'
    b'IU;6lysaqi{~2PjuU%B>RJ4EdGVN1_k>Px5H5>*j6MDXm8_nP8M2e&NIwJZ18vgiE^+gp8#7{#a91j3%3Ix5?8$uXf)`mc+1CPu48f+5?<ECD4wdFe+iQ@1Y'
    b'K$>>)Ny@GZX-zXh{BV6!Ky(2Imtu)^IgOA99p(8!(oMxOEQGty7!HWrQ`^T?jbn3~E1x719+Ob}hlk6JzYy(-7e;|qFjI6eu~yxlm1f`ahnnW4!q|f58++v-'
    b'0^20YLnmgm%$Pw_Op+xJ>~U^Up{Aor9#j|Ob3HeyBUZ9nc0l;FPiATnJyik^kzDVXN^N`|^DF+dIJltYKb9>jl}tq!mCzvK)%vaBw2#0ecFety{cOfNXmPx?'
    b'b<+}h6l?&y!(KA^N>Aa4OM?>+5{1xbXA(TFBv(8ImB%Pf*3(#_z$MSM;8H@jInz_C3A^Vr%(H_zo0)uvqYrfNl}Vr5<p7AuxTc3`iaX8@ysv4kAJkW~Hc&>j'
    b'Vl~(5JwC4|tF@!IWj~m;1hPqs5PVKYq<(<!qCrgsW=1<PgLvwKq{Tb@i|tm@PA>`GTT2&PEeQVj7PEjg6p9b@h{h?bs>t8fT($R2ubC4<pb*mVnR`y9ZUN5Q'
    b'8IjC?FC>yx54^vKkaEF2eDoZfug>*n<{-}($U?cw5}KQ}EUfeA%6RC7xlRInyj1h{?zzSQ2(=~PA;1X&iYv0UuV!D~A?An)h5R-+Vm>L<&`pT)NWfo90UprM'
    b'`$rHP4JgeVz@+GQq#k9&+OPt?)vG`zTCBqtf<QyEE)@6+fH1M4$`ylmLgXzSFF|%mwV!2s^1Tum`14}Jop21A#ik;JG3rORW`q_#H17tl&Z#!DGz;)hk_FIV'
    b'Y+=-Q5bF}+*MMmlJ?@;?8$nG0C?VZo95324X6ab+OA~RQ*v_YU(N5fK?@e&aJ5~tKV|DK3Z`R$FpoRYn|51&QS`^8@zL1oqx<CFkJ|*L9+r7`XMyikW1K{TE'
    b'7a$cg#rl)GQFll%hj7e|gK&0;HC=0%y56||*)`@>@=UP1dp<il)opA6kV8RgGd%g~#lPY7{ZQGb;3bgN&LIx-_}dEIZJ%|W3E`J~3HsAf1z@e@(}zF)U>$%='
    b'r5<!2)rVN>C})6%p%@B&^01-TCgUpRHg{zcrq6qAW2J6x_4TH_)Mb$$8*5G>cvqL{XCx{NN7J5B5I?AkSR~s;4}fPo%*YRpVERQ1sQVU?(FPi^*h9B?_d{Bb'
    b'%*b^t5GGo1kU)ezTuW9S)*cG3pp}w0NVo^=SguAYuo*XWSeL*Qp2l(Oh%b$G!egD`C*MG9`fmEclPb1nKjr6<MV%H6jvigd-N<~+l=j$t3w~)?)n;mWuW_E`'
    b'eEETI4;em$gC;}?TCY1Oo|PQqDk{%TL6^Yo7z$Z_1+8+z7O1?95U4l#yU=|PL}|&BhKrym6lCnU>wFI1{r{@uAE441`ESNTFz#55MV6@-n}$$Vifm?LWbZ@{'
    b'+d}?6rpO~Cm(-tIYs%J+aSNfOB|hfTZV$&1j!h3t&#x(QW$$_Swxip=3^yZ#M@{}h+OP<c`eILcX**?CuC_KmI&v>k5+kOO9${r`_4FRJQD~#FjTB`ICgsUe'
    b'UC{=X6__K^GI7;5^p>yPG`(u{7?s1e8KWddtSba|rL1`aq=@%&EZKCok3|K<1F|-83}+=3Gi1|p`oW=){PYS%*L8e53BiF)V@8Rs$04kcx{hwO>2arz`G^_B'
    b'DA(xobne3gGc#XK&-ZiXF=u_2W|ADUdQ=vuO!Ap+v`ef0a>HUG&hY(V4qNHNV!3oDN4SF9yTCfcveA-hi2HYu$1UOJ%k~GgOZer{C03|<S|*2wFl1CWHfPwb'
    b'lk$jvwCZ5KEZ(ZuW5U=)35qT}`;HcoYfWREm`!53k2Wdt#g7>gCfr&->Tozv9u3SNiFq;aV*!;}B3MwTCwzPyR$LAvZTB@cKJrFKT2v2r)OMIQlp+!y%Oz;h'
    b'|NYLd`1y8}1Pm)U>-6fvR0r`C+aom1tB{S%iI|nvKoIZf82!SbDl~ioMtbDmam8Wy4+$D3l6XdR1Pd?+eK}a3k%5qwJCzyb*&|F_&HmtG#}Cn}JQZiY6G!Jv'
    b'4=A@bg8=(cHtkQd7$EDk7t?ZVqXUFRnm#Q2&<D@^Q~CHgecOcVSGr7o8wBy#GqBFn@43OJ*R<js*>bJIxEB0S4$$$}hiZ_%#y#`mCUo|v9LJP1{Ra!^F1hdP'
    b'$Tq~cVNypa?Xb7+7#e4s`mKnC%Xp2mP_<gXOx1b#j=uK%Dc~nk9xY<>Dxw9F8MX>5XZZe`_Dx^6C=DU=pMYILCA3CL!Ua#|cxasb0=bM&E^g{^kgY6WHvZ$V'
    b'0~yEN%zz0dN>y__GASIDB`QFaI=}p<0SAs^^(F@WaOk(*WkAPq`ya6FAlEAI!DW?~77PU*_?Zm@NKMJ)X*WLk3d`Ic=qfS^!%E)$Cq6G~=HLTjKiXLxus_AG'
    b'K!+fM{&#Y8EMthNK``GbQTV%}L}XdRDy?>bA@kVrBoq4GM$f@*2V^&=E>7cf+1=VqCt8OL*Jv_C{X!j7PL-`0T22uxc3xP5>cjcAn3D{jznPnYBt`j=U15SH'
    b'ub8DClAZm;>}BbJU(rflOkh516w~x!AWg*~^ywaRx3sD*R)kwPzVG5zBF(Rs(O%qfO%WKp7qu;g+Ue1Bf9JA*WC?v|J`xblT1&5e9ZBKkQBQ-F_K<2!ik2EU'
    b'*U7EG!j3mfq+YLGkFUTeJW=EVq@bS`l6V#u#xahWQNpvDhKy+{*MvGCP42L9hbXP)`hN6WS7Y(dD6QR(sd5trET|0jzir`XyJ$fHCq)Oz4UZV}HTA(-_8nWb'
    b'*)VCq(FfeG8x&0}-Aed2B4OjSUY12j6-0Q2o)xUC&~oA(%bK=X<$e_n$S|t_%~I5Mb7BvdLa+<Vmba&g)wNB_dyp>^47=j#60Z$mW0s^f2-g+LfCejXI_hv1'
    b'fP@UbZpV)%QWCdUEV+3sP<<eK3h?CbKLKuj_O6D6ms$3ss?S-jiW-xorI6qNpho^qXWtXYiZb+gxHNX9aT}IpY1pv0q)T~N(`=a$q2xqQZ*DJs;4y8~ewJaA'
    b'{nRu(2R`t=w^K12jR__u{_Y`fGgHEobfs=FBV*c}wXG&JBmIl6wA+j}!%Td(RO%aWDU-@DP$t&7Q-79`Ep3^^l$Y~Jl8llmRF|;Emo~zA_0$phRHN7d%Dac@'
    b'2t~66WXs5wP5?SYLlgjzF=bW;^Zf(e5RL?*gq7QkzhSGDl$^mFl3NiY9|il`EiJzT{pUd|zh(M89IW%z;(yj!Gmhj96kO6+eKb@kAM`I=?a#Pm5H1l!8|RrW'
    b'3ov!Yu@Q%F3H=0X^#9%)wsJdpULOT)kBPj&`$9z_zFB*(R4H>`Owj(KKaJjfG)@q|6OSmh`^x;R++V-sKhX4s4HOVhHY&5SPFk+z;+T%<Hu!VRZ}KWpaJN5b'
    b'XUU4c8ET9h7<zA!$Az}{H=zT9L^>`!g9fg)aqw5`2Jb)X6q~$hp9?7BSEr@BnD;RgWIYLRcJPC)W#`^I|0AiG;3b#ThcuEQVvT`HNsPZY2<T35CFZ7c;sUH='
    b'natHavST?6kZGjgLeXBRjEzmHw*JN7`^4QDbEIBl>Y|l~hO@-n`L#9*5Q_=J>_#OBP|BS+WojCRvfN5b%Pk57ScYPyYuUEJWR_`(pU<MI!iq^#fhFbcy7Lx^'
    b'(RZNY!CiKmP=Kr|4ndY*MyBQE{*V_{kGz>J`;reL(z3yHu3dzLh`fbmg5Ve#II<ZbPMg78v3%)b$G!)>Qp_|*ujckMsn!)$UPS15LrJA&L>Ff!(;Xq9Dcu3`'
    b'r8-`2t>i@(WfTL8bz|;9@%D1MZ)R*I5QM(N=HC_Zkn@}|C!~G~RLU}fn~M!BpkaI4!@jFQ1y47(2Hdx=IfK6yz-PxS+566(egPgpbgZx>b9~&(_L1RJ&vTTD'
    b'diQlSYa2cO0DB3LWNWR<=g+XOXlSUJYY};$L9XE<)HS_xg~Guxtr*;|c!`8AO+L7JQKbQi0%V(tMoyTl%riS@nlwtX<rk%dcM~ipi{r3ALgo$&8i+PztLDiV'
    b'#OXCloi>8jKZ!^Kbk{1iNv|0LJ7ia_$P?Ajx%|Xnd9S3c+dIKE-y$*4-V()#T5WFNkKJI60Q(mTjZt|>I)Ru8M<3$xRrTZA?R!h5%h?iri8?Mu?=WX)mAvYA'
    b'AAUtyC?FclWx>a|>gpkO>g8C57Pg`3S>e;#C)Se`{ngJ88N%f;DB)70Nr6^{k8v<J5X<-JISBIG&&W@aS56&|KTLe>hgU-Wa|Tmb%A<O;rfM#&xmXTNdBeT8'
    b'PV3u`4z&{d>>nJGztRLEeK#hR1~j+cxc831zdsMupQM6!f~@WxSI*L=ALL?A8dqgjFt3&31T#Np-uF42WAv_re>pw}ZN0N~G!FmDIu-4S_~)2_BNuy~F6@Y!'
    b'X}BMgmB{sE^85ne7O;HidM<rWRaxq7^z|j|5B^fUL#N;VM4J&7<>GLLwxBb3WOlMr&_c<GU8N*`b}7Gq@+rai%tIv>wKv#(9i<MJX(P9x4V%{y*m@OT)RoUX'
    b'4^)hPUi)k2XEhSZ%nPdlf(x&feSMlt385e00FR@_FB2npxrK~prrRy>Ms&=zKD(Hkd$o3+(<)FjSwc$SOsu@rs^A&wAT;PI9(*YTbpcZBZ|@$B9Vgv+C-`QM'
    b'mL(*Q#y(eA>DL)Sz_bx`s$UW7jvZ;F(D_wa*izR_@DOQNWvue(5uSi?p)0;Ta)w?*a=32gW++gM$aB?7v!%Ez-JGpRk0D$JKe0Q}%Q;{_6Dn`Uyyw;l7H=cI'
    b'Fzpt2V-EE()mOw+exf3wTXQb01RM*<&<xoZ@<Af5Y?<{##g17<1M&nowMYE1C1{o)*L%y|JK{P_tGs33j?>ocDYCPC&vHV6i<>V5Jb)ED**B-jiq9+<j@?~B'
    b'4f&2^qGNTqTkL&|%Mx@70f<ar;)nw#x_{LvuBCW}L6}j);BFAip*t$*;v8VP?RR+qd^&ldVZ9>aJv<#4Wim@)o=?>_{liNB=SF`DhMDsKVX(%>3<pR1u}cwu'
    b'9aXZeu|#Q-Phw!lwIREvX7UV_J{pq&>Nkd)bF!!Wxvb=%QeCciqUNcu&0ks+-#0ND!R@a{REm4|K_9FWUAoU&g<wKwn#Dr^o<mntU)P4U;YCA$+{plOPMisd'
    b'ID3ZH&B?q2lJj3Ah?e;X>%`_j6%|@`=F5>M2U|jk*}dB^<%t}Vq4hjlQ`s67Yvb3qZFPG}Fur5Ri=gdvldnPAGrDEWYAqcTIy}j@KHGn{pPsGFc&4`qgz{=*'
    b'twNYrqT0~a0&T7mb1<gCj+4=Pa}#~dwxK{5#z8()Y*FGNV{DpBfQMV~+5yCOq&ioz-1A6f_sgiYFF@oKwiCGqE|K{y1ldj~#LUj>V8$98X$3|9&hFN}J4w&1'
    b'YszUec&ZlSw{^zIINgqtBthxUbIk41VFSqGz&UEZFJd47@)~ZkmqHYV)XaQj=9VUQ2@C3ZO5~<gk$|v^Qka^jlH^;{I9#KR4dG4)x03H=E}<@W?KwakHPL<;'
    b'grmrmvaJo!=V{e9&>04&iOOMt<p|8gf`#p&iBhb$NT#I0(-|dx%g$PHlgF=Z-AlP=vqG@nSj5%548}N$Xy@mV-;6occ}o+Wl9uM~C(9eiV2s&#3NmYeMMDPc'
    b'lza`k;Sde=@c4P^9t0t;J^v>ihGMpe$I+8d<19+~eG=UBZ;nfmU)56Em+f?5kF0U*5>>>-2=tPPvJk6sIK1%C^b`1x;x0b8)rA{Y;Ei%2a3Om{(&>)Eyu#}J'
    b'n=XA_1IL&*y@5{4K@G;Vs~fN|+gT&V&@Lw?PUu0||32SK+F%CeCVXx>xeX$<w0lEfjfJ0rU-k2Bg1I}}V>KjLg)iR6S8l#L3F^xy-$n(Tpo@YaFYKqd@qG73'
    b'Gyez${+s_rww66Uaoh9?i@<eB6c@cmm#3sLGyhmGeyKzLHnxK^DUfF3Hh1hWs>0=<CGSW(pz2u7=3UmRQIQwe0b4;Ah+5eID0oSS{rA-~s@>__BGxidj2_5n'
    b'G_QxGncmqWaNTXP5!ln|5FmB#6YSV^6?QR%thQXPsCt8}5tP=;KabFM<MKZQGth(V9Q(UUsEI~&mxVo^qWa_qeq~X?zFg>qfCE#}?e&I<y8&>`bv_U&Athi9'
    b'=!84Uw9NeFCTIX&mZRVcvWIhIp6v`?bWYDC$JC<`8g`zGryIxeE(!krn4qBw32tu_;hrB+&E|bkak3ebo*7t7AANnLaZrHR6S&>&IxlGfsCR>$PhMK-2eGwb'
    b'!Q=lbhM+C8CUvBFw>_E-icvsr(aw)LDS9Zh1}s4Wj5doAHUwU)K8lx@GFY4(NEg1`DEE0k#!iLtel9=3#Qb@ZNsq>+d@Tb>dA?9i*|U_oxz}gWtRu8z2|g%?'
    b'WgFNQF}|E3dy=9ufl5!+2P8#mo6vUov{zql{ojL6OghZzkSD#v{S;f;_A6iKNwVW{(YG^N`sSK^Y++d5^~DruJ2aV_j>Eju0|8$u0NL<ubFA_(dX!DVq^XLW'
    b'^b1ib<L`&GCDxCn9VU;g5Zb?ke4*e)2gLG*Ht<8vXpiB6*OwK+NIc&>5+_CLeDw?T*r7S+Q5wL&4wzvb%xBBr-*$f$&I!J#t4?!kx$<csg#AUS9FCci&!d-t'
    b'f$Q{8%VZ%7`O~R4LxiViFzhaT-rrR9qcns6!xPs#SF)?fACJ~!AqMzjvMbS61EJ*D?9VB;6|6NEcCQ0ZDzNyEoePcNtD3MP@y#P?=LRrnA8CLt-;`YXsC<2$'
    b'pH<7NP92Zx%$7i`em@@MvdFT)1xOp;Ye^+NVDof9jRd-b&B~m#57@bo6eHxwxgt;(P3yI*;0#PmYI~i!=fxvb1I3KY{<h>NCZXRM6)m4bG#_z{O2W6;k{Bo#'
    b'?)t14YVO{%ltnb;e37Q_>_+qE>e@fIB|;J_ILVCW@j#3_3Xd)Thmt!p{oJh)*jz8hOiYpJ`l_IyYi9wrLGqIe50?f{xD=C)c{P73fl(cWT;s8IRAAQLzE3og'
    b'&+*RQDH{ZmoDwA7y<pEKlq_RoWbqL}y2SOGYWH!!JeH~zgViu_WcD+CQ|!9rK;SgQJYSWJkiCB+yuk}u&auVa8>nbR8Ho4~MDmWjqQF2)d{kAIqbx^kje`@@'
    b'+kqra6HAgDe!=5E7HO%0-S_KRh7&Z;96ngQmtg+_Xa-ccKOw2YB!FptwxI$MfNs2<%45}+A<}`Ui32gx2*?BnY7f1J>It_|*kydfNRPk18@MuY9S6Ilf)u>n'
    b'r0~Vu)t#>0G~BxY86}U^2X1rM$VLgc31h#>w+n-Kf_4?&biBYa2e<x<wnt^&w+Z^R69q=KIuyo5P#;2`pU3-rSp#<|_$sIh-?L#%I+gc$EZ3j@VaExMXnvf^'
    b'R9Pj=mCMAg&HS|Mjtb>ZkqK;;%Z$CNI1FbRMk58PlP>#D^6baNJqt0OQWIFuk+VhS0QL9xU$Wb0yWYXuHVQ)W&J<c}bk99?2K9?Z!%gjZ1AaMX^39?sFSfyA'
    b'HtRxjfE_d#ber5WFdii+hN0nFQgK`2kr}s9NJ619guWyJsIA;pA`uV;n0&xcSTw>#T@az#Z4-uB9IPH6SA`GFd(V3GlKNqvfo%k_Sc9be++SnfTb%mF#fzfR'
    b'G%48Y$jNj^qMZ{R4<K(oDVeNq)~ys`U{j0WkLzzI-*sgU?B2@m$(mZmU>U!OJqFyaF;Q}*>%56cw1>m3QXfPdui0fX#ZUzJMsA72?d{ofgQPsH#VYD7)e<1v'
    b'HKV*|fv-|Vya5bQ*vp`1RBHw6Wj4+zZGxaIgw^Ip@@7n(e}wBD_oOf5oC?L;uFkNNi<eeg0+~xSMppIdPdJCRwsTN?l@6j<gi4X|W#EnmVX+VL45b+V(*Huu'
    b'X?XgPIpWgz>8Q(_e~@GpS8<5z+EGSHdf=VdCq3^FD{+vEq5Y5jd4^PSfG<kE`wl%Tvf7RK8NCdy0ZBHoAUP80a>pc6nBjfkukwd`rgf<x=I&zPSFvd-FnA)M'
    b'Dfh+*<=<jw+W7tGnnc4CH3Fr63bA^<TO{GAw9?NPm*TQFS*$3q*ii2aC_fHXkDwMv&_`z)5U^oX9lC4T0*b@k$dOt()BuZN3Re4>Pw1-2PqyoXjMiV_&1mvB'
    b'BN_U6<%>_UShX24#N3CxOtBc&SZp9t45@P14tIORF|<dLfGypYp@s;%4^s#C*Ub)z7A(kG(>)s<opnviC)&UF-Mhh$uIZ%lNHyaUJ{?QSq3aOpbtb=nXonE_'
    b'OSI-2!u`%=JZYVnl|()bSdG{Y=*7%qF#n`RR=|Zy-vrG?aotH1IH>bIYtj9G{@Zk$a+!2W5HMzRLh~&t0XV8+h{K6?(K-e(4x{7+UgC0K{bMg^A0jU+d_X?f'
    b'h^f^8c}>KkF;x4`mo{4%C2?W+HX4aNqq1~vrLgAVsL!Zq1h;XkPU9HFLmQA4ap?E`Wj8!_xKw^TGWKtbtu`sg<EeI8BV?d2GKSWW{3^I$@oj%>V<{?-pma;Q'
    b'=ymk??`3<yMtXGB71jp1$jB`N$Z$-V<v;DdKGY);k;vJqbEx=yamhwrFQ;Yt2~6-$v4rGg61t*2GL8A9A3CzyPxUXpJ`JjGcW+^^)Ce9b66Hq`-@FYR8CSKA'
    b'(InJEYgVRFVW+;|4gXW?Rcd^dzAa@T(&Us?;en%f?7R?fALnj@W&af&oeN>DPz@=nnv|no4cin2My!){-+Uj3o)WZBjThCKgd*nWP`;qRY+^$u4}GgMzu#Ua'
    b';ffIO4}z~uU$mn(8e99xoq$Np+e;>X?XEyoH!MKA=cpxu(g=I=Np=~B7x~{msjpol0C7M<Jfd6o{I#D*O9eRwydoi)3DM{efzqE!<;~tm7E+qm=|~H2^pG+}'
    b'IO@pK+T5F*AoMgjCOR7RkfqTkV<#>1Wu<-;9Ji?Tyb3C94Odr;+wdHM_TuRhz>H&_8)-k}QMz$;l_3)W7W~C7yRV-K8g+DvIJSck59N+y#AOl%3C%LU2FXhE'
    b'v)TAJlZeuEP7<VppUiCnym{d&>Wvs%maNdPZSM&cMu(hgb>S}Kaoo?nHuhj$_wAsgKPgpCYp#J-sTYBaHZ6b#B$Y)R+8#N-uQI3vMT;0@Qy@WiD05shJ22R{'
    b'=lOX%#I`IBHam_wNMNepONP6G$MvZ4|AHMaLcz+il#F|o0{whAG6)dauY;5!<!Ci1#~qfzNx$2S5!WVD$Kd)d?DZhajUev%0AkcV?5n(>&w|{3BZ5qAP2IoA'
    b'*u<%nV}5d__iQp$S>WWtBhs}CO?ajOu|;a75xI8sx=*sa+3Mk(Eqg-;QCyB;S+Zb|axS2-xysU&gMzsBq8=uHQx5Pz>T$M*WwJTyv<*j|Xt6CcdNDr05#@jr'
    b'<;fT`P?G9wzHF^t1{ctrBE9^iL)#CnUX4eQv87Yd380X2OFReq*oP#NBrZ_J8=Mg~{z&a>xKv{A4Qyd^+70p{BD7<z`s78x4DOXYv|YeB2BgW<P1V+V!E!5g'
    b'HZ@grRM`>s>VN33aT47bAQC&PpW#kfQ$1E%R2wa8+(1o|97`~0xA{>MaWRwkZ%Zr20*?}zs*Wct3w&$!_J9AxuXqHe;w2?1_Kxs8jjjmJv>>s#aSEU({LznQ'
    b'ZKx3Tp@1+Ha$Lk`cBBC(R8(pAK6Qv$@!9iITF&0Lwr<=yVD?(-8x9pNZn;M>mi2Lx9W<vd?W(eG*}R=f!IYZln=NEeni#z1H&J$<^J{;AY5ANlWb;XC;TlAR'
    b'3|0Mpd{H<oW16ax%V+$z$<NEV$L$=7a-dgx22a=grgDz%f&ZcI|G^N*W!X(QQoUA^WZ2N_SLEnLgSdL4xHE1im}k=ee}fj?6eCqjRI|CRq=~0`ERv%IbyxN0'
    b'DXH8rDkkbD{bk7m-1dr)!Buiy@_-Ag$kSV?(LUri5|CyvGxlVN_(-b5x!-Mp$V&;KW9od!&J~)_M3&)@+pU+|5Uo5EYQ&$?u)ZoesLDjLQ#^|G#h%oK(XW@A'
    b'vZ7(f++l071vcyYhZ-GZ*-d#wV>1w!n{r<d<u}vcbjvG_cdY5m?9S5fk$q%h7U03xY)tTI09OChY9T*@qX^7N1I)e;3T0cKXVUwn`8wbP%KCr|$I*dSsdTw}'
    b'%DI7fOGHv{qKmfYl*F~6aRO6!0pr$;7LWe8|K$8tPSnzi4diKV+i55mx}N1$u-z%aubq8kbY4@i;O#%mir9p8?`rSdBi)1Cl!w`mzfmU2q7K{U*glz1{}x^7'
    b'cv?(Bmu>LKYixb`!>L_=AE^D%56!#xp(VR%?9K=_e)2#>2g|}fF;Uef!ZGH*qvdsgXU9Ym#WJ1)TthbC7ZvCyEZYgPm>)<RQpe8H1J48Pe%b~jX!YBxh!%W7'
    b'sC9RbLt=dl`hW}0=(n2Cf<R=A)?XchR3{7HR^L~qEZgGGary0a?^%I2PK}{6u@4WY-dAHaNpLhrx;v(6*n|-MG`=ey0jf~u&pQ~*1V7*pR<8@2i2Vv*+pAE^'
    b'w3CKoWH(*6%9~i=TZX%+#oFFY*^&OR82GXZ@u3lc{@&@+XJ^v>O5y=;m-stj>dUb_>1~^m4~+bY&BZh&s{QQ%q~2jEJs7#Bm=Kl<m8Xxj>u^GCIjYW6am98l'
    b'b)yH3xGe+&`cUJ7jTqXB?ST2MlW3s9F3zskKB~KbLjtjM`?{$1i0HK*ve1kN_MDs`15Fm`X(udp(YHNLV9cg?RD3e9RkpN`^C4!8?U{f`?f9g|m$qbTb4Z74'
    b'<id3Z+wZp85M`^St`ktz$y>hfCx?k}XXZkuqYoRU5t&s!3XnFExkerdg4Ok~T7~C`Ikd*vUZj_l0QK>p)fbS!SNYh+O}O<*asaf(&Zui664_sdJeqQ!EqU;H'
    b'b|DNyHdu(27%yTGnh`)dv;x@Nx!bCyGV`8W{f2s`Z}Bqa4WgC-KdiM#`~3H0sz02ves3*e7m>jly0$_&Cv-nMfQL)kIlpLvJ)~mtgexWL`x}EDj*@giJO6{4'
    b'1E5(e0bpc<IzH_5{%^Ast^&Kh*gQG)U7H0S$d*F{;07)^EnD%FPu_cedWl|9>%~N>qD+1B%>a-BY>3w5Mc#QHq{<03kY*vLjgUW$=w17Thm0DY%<_CT|Gk=L'
    b'Q}kP3!~!N_AwgW+vgE<>qo@T}%}1=Uc#F!$xPnXs_ggy;XRSN6FF7Na27sx=ra#wXk?~$QSj`U&x(k<xrAqOdynbg0GZ41rDVfcd1uF#j48$X#yMzSZ5?=xw'
    b'gQY0L(fK{TD_tuH(|ub=KyZk57}mPbi82b=NV&$Wgh?tv`DH6`s_@5k5pI&Q#Z=-uX*06T6Y?d`N@Q+i#OH|lydGaPI2cl<sB(j^CzKoo&SbpfyW%Ejej}>>'
    b'{2AQTw;Sc2Ib->OT?+7g_KZ8&(Hl9m+jRqixgY^uj)&<go}W)3HHI~M9OcuTV8(65SmxQ;GIX24AszXmqd`dB$STer<g=^|0jzzZv~lD*=rGJF%5xbvd%=e-'
    b'PdwF~3{<C)MSM{eVm~G<8$%Uy-s3D)0KH0u>N<AdKbkLwvz^RJYpTj5Ew4b0)l8;SrH`ot<oP=GAA_w#<_ZOT6f_iVG$MA^V^&}$8R^he@oW+S$A9sLGn<nw'
    b'J+A%pfcA@%+I<OSji|=UUEG@-ky5{q*RYTEd2u_C*MfG7Gcl~4eBi^Z)^eInAuLocl&$bWRY{_Xsnf1+`V)o#S_n}`3N{<J7q#6_A#nC-e|(^mK__TcPN8%3'
    b'_%C0w2Y~b8yR4v$9VJ30ku8>*R`{au))JBji$!f@8^B=$U170yJZVDVzI%>B$T6F5Cc~cX0^USiEhHfL!H==F2vDYy&Tub$EjLtGUcQ@iT;<SKHCGKmYRPLJ'
    b'^#Q#Kl+FbL1L_gkowpZ_EKxpIH@oq%jK9|o7~_!UR~L5d^1Np`Iue?_)-VCcqWMSspFTtC!xhWAFLfQ;wE0N;BBnjvD!d_NU9o9IExp(es!$o;Q!TcpzXVUM'
    b'wQghdDjoZ+w>PuqUd=FqoJvAc&RmUBo&0HrAuFXCE13bM4-{aF0W9pLqOI-drqQim&!8&P_GStpydDzLmJ8+;C!q4Jp^_<|xB3{+qQ6Q+9*__Zt4?I)MbJj#'
    b'gbu6kA?$N4E?%;)<9GJ`RAab3L}U8e46~5n2@A{Q@NxoVs=!?kM}N#-wkvsB&yR(;W3feZu#6q1Sa3lXrl9a~_;U?U8qp;s(--=KoP5XDDDHm@YyW>wAX@c7'
    b'L4kmCAKYk!Uh$3A9cR<`C*KoVf=-Ac4ZC>Iy>l#dZM`0GQqS4rJ}|81nyC8ZpW(n+%8n`VX-DRh6-Fc4;Prn4&Cm>0UQwEU2&Z!%KS4DO=4<`@7@dQz5Zz3T'
    b'^9vZ<8sq`tTdtk@$o_f^7?jp-Ze`jEMf#==!EejjMdzrJjIT_Ci|Z*#a4bz}3IyvrfbQ<-m}A{KrXEIdz(u3lQ%eNngxVaL$7P%^@d>?H3MVY47vfek-A+AP'
    b'wBQ#3e1#{dH*PbgJt1`4SEF?Fwvnq74&zh1QnLLwxbwu3>EQS0g9-{<XwSAvt@y%_Y+P(?tF9_I!fs2q*x!bX<a0a0f?i+RQObNIG}1?p)3Y#69B+4Dbm5c|'
    b'`Gz*7l$@J@g3ff#v$>HRp+i%3hg;ey5fGa8{7IZy$GIZ@Xe-|Vck<?wXJK5-*BHW}&<Eeyp5>sc4e=ymQE%W43B2|78?aF<c-K02!ZC^Sf6HeI2{FpiWc@hs'
    b'i5296nSj2OT_?{is|!J05boxqUm=FQ+(-KnB%OEgf*fNaapk~kM-uhYnRqBi7RZY0mMBoKSp{sZPZIxAcutD!h-!^7=n(W?l`$`E0x3mbB>IKHO@ps~74@$r'
    b'c-MEU7%9<;xh`P%-q=dXhBx<+TsQ?Xo9vc<c{jqh1A%?;;2D>1Du<Feo^)n!^hwvQ&-7SsRJ-cKqQA%<x}$1IC)B^TecIW&4ct#z=PlIR^Xx13LpJ70ZEjTc'
    b'W+F=!Pgztj57=dli+BQGkm1Nu>cy<s3nJ?8-5*^0mzRe}qGtGCs^f?e+_Cbpr{L}~C%xwI1zi^0a(W6<6`?Tsjd=#q27-KEsT|p`_%w;h&U?$#xzNex3Fc%T'
    b'<J!{m<y7sRsH;llT1CLCvv?r;CFt>Uc{;lktCCbQL;-L&*}q5uh>K#e>r4?Rg(e%&tge2Kr`D{HZ04Fyy&J8Dt487YSiSukzzr=MI@9yni<V_mFRp$f+FPEY'
    b'rofLH%j|Tbu2NZ1uSdfE<sfKq=T<!zh`u9cBBKnV*Eph%g9qy7)Jp>mh+{jFbAk6k?J(x}1P8X=CZszu{f+SO<ijle?<tbS8j=E%?C?#bQ&bRO9?RW`$vjI&'
    b'a6lQe=NAoV#M%|5?*GZy(hBu%clBf~TkfI>6tLV6^l1T&g?nM3F`QFf+OO-!p6Cq*kl+-faL5n7PsxVSWThl@!`WB=#5qvBtuUy>f@<Wpj=y^y=KPO7Ko}}^'
    b'Iy6n4)-J6d`ia`cZ57E1si1TN@Mp<T6~n2V=4!m?yMV7CA+S`Z{w!cj_Dvyn2w|L)im|N;SSzT38n}&pGau*KN<fp9$D{z;X#i&tU;Fug2uLW$Mu<w!LOBgn'
    b';Szcw<vWi#<me=_t5ot@J$}$SL&Jm!Q|Ni4-w2ZT&8Z2nDnBiN+a@y6l^uUsFdbZH0M#kk#EIpj&h;N><){ay%E2BA(Fp0{zD)?T9j+46dyYsCPdOkm2pV#-'
    b'tB*%-)+Ay!9w=URx!^!vCTD7QJST4ASWHETWfEvIm24^G`&}-OS#M7kzWJgsqsmC5X`z^$YK108gR7Dfn6(QJwTgcs$llqas^0Gn1Q&7k<JNH#XLkN^93LK}'
    b'0KQlHio&`i16(F=IyHCielXml>@fJ*5amyE5v92tRcQJ2NwLi^6QZwb-oc>{>BOi{^>TwM*ru>=^qp?7(w$pcufr9GsW%lHe$w_IdV4vbWc?3-sZEO45XrhY'
    b'sTzuqiU_0Ipl#1`vo>Y2cOfp*Y%qaANapNr`^6s+i1d~Qh;C1g$YSP1dsZ#WQTX|(Z$YmytD}x*oIxt8ggm7h?CdR%+y}vEWi%g$+yvIN77FMl{vam79UO(m'
    b'Y#e8@!LD=OshDPo7Yn1f>LRaPi;^Is6L{#RXZtMhz%!A3J29ybXrbNgbm@5FL5l*cW~fb9t;E#u-N3zEq*#J3l2V~tEkMtV>Stj&FJ+}3TIye~#Z*I=TQ?e`'
    b'aMBM%KZTC88ZrnA&BE1b^Eyd_AHvj6h$B+gsC(<22A@kb&5KoL5>8FgZkubbdmOH=LwI9OTPgQ~V$-+>t|0E~_*CWawEUU(h~jQ4ePPN*#T=Ar=XFm?0ek3O'
    b'k+X447~`+n^{SoGxD<<fKC&y26qXL<g08v`jt3SKbsID0D3bXuuNCZ~{`&~>iwc_aQyfcfHt?V<6Uob#4Z$Rz4vLX3kfoe)74wTht=1L@k=}*Mfg`GzLZPH3'
    b'8;4444iKteh-(tu_JYFTd8G<&SQW~G3CVsc5%#Di;2$o5HbvU8Vg|LTFFvB>@K}bKtre@p-jCkUK~`I#U6t$aS*lJ@?ts|x%LE;DuDD=e`L@CB64;&XjvFnY'
    b'R{tbuGGW?rQ{O3+LYUuNCJR9NpTM`!FG(ANGTFldQ>3b_y>8rtp5W=6LZ2;2Zn2JRY$fvC^2#E5rC2SLHNsDGE1`RBj?X$opLX;wM5N_)qiKK5t8}6%#BO@k'
    b'IyRx}+i&X=A+UD}A%AT&IjJ}Mo71fsjJZy2%n>yj2W)n=D#Ig{=YkR|)o5rx-;40pKXPq{?VH4#6AA0si>|IRZQa(nN_h9v9F#(~cMQmnraG8?W+QEuI}c-e'
    b'06V_v18wI|H7Mp0G^B_QwZ%di_`-Wd)8CuSBK4>$vQ{c41i;8;5+5tBrtH|=Dy!U9pi$vk!5%Ufy~uzn72$SnPRHP|P2k0An>4=2+V^<+{EwO*ke;l3Xvi`L'
    b'(H04yO<=rAGfk-;4EX9*-3fY4+BnhKAP9OVqlS0ShJKU84^~9@38P+ZaT%5k)5w}Tz`&iB!|<pBk1Gu~J8PxWn2MECns8`f4mt(P#qkl<U0_&^I~=vz6JHsh'
    b'D<VQxU@*A1;I9~gx1+X%e&qS`l!*mlqOv<CitV>A6B}EHI)A{iO;wj{3ww!03kQTW1d%oVFvxl1Kh=L?E36~&bDPS9`8{9kT1Z_U=bZ)u)Ahc)NsWH$K-cII'
    b'aHg$q$S%V{ZBUgJ!8V)eI$k#~S+0_Lt*VxI1}x)d__lDHr@++isK@SC#@Bhndm9thHvci;qiRD`EOjI3BZrqN_i@x&YlGmZtH!_*;gnSz2i&EcnFOjSZTzm?'
    b'uV`vP<5@y$XR;wMcLdXF%JTnDXoebq%%|1;BWitHDS(HyhAi)$7wa%ZajAkKR-XX%(?Efver{SPpE7bNXzUXS?%Pp=ub7wqgdx*S7zdhvU3shVY-4I(KbjaE'
    b's@gHLpdjx!NLKuB&jOC!ntsDyt_@e0(V>We5zD}uUhl?S=+H~8fw38~?Xi}3^ZBY&#qK4pS+-#d42kY)(?_`>6=*wUJS_!t2;xqIMWrrS?fWd}|1c)WPIofM'
    b'I4;IC^`A0w#1Cv+tWR!c-v@*hO+54N);PItg{UG-m3+G2_6)(2ZE(?fNe0o9@>B6=Nd+JJp2&wAI<`yys+<)}x{uBAf=QGXm*^7!RS-^uiWIQw?Jm@%FLC@D'
    b'Pt_0PcK~1l<k$jrui?A)^aH6(<m2FIjpcFOb)JX*D(LV5{^38w)=Xm1da8@)ii#3VA#D7i5_L_s61Yxw?dB*Jr-4-Uc+Y2Lfm^!H>$`H%3EC1fIU!BayErI^'
    b'$9HFy7sEWQkd$ix%jf$W8H(s)sxbc<2PSM<4ztA9+3UzbN0}uEnMeR2N^#6-i(#&xYIYpR^gZV@F5OyQ2q+*`K9z%LO?f}ZQwU|7?0E|vaL>(*%QxJMT#G$f'
    b'N;MiOWqnkUXfjW-=BD$Py8+><Vot=~pjOV|=rL9qV`qVo*j2)Ya@_rdN+O3dl*orCaPojIkAg@QJmq$zR`FJ>1OK{ao#3^Nv8uO3?8O$ID`h+7CbsKqjjcAl'
    b'!jQi}$3OU4T5LU!`Khv@*j>9W4zJ~Z*^!PdiU;Bp4+;IEVkKr+ur@?RzoL?vkYb9@qXi9VmNdJe@}|LMpsuOCMPM7tY!?bTqQyIuFW6sB$=F3;B}2r)sL?S6'
    b'-^p6dJqMxsmg0ADF@i6@@j53bjU~nvFK~{GeD=;2w1UPCp0gi_OX)Q~Pk63rd4b=4p0e{cr-hdRR`B>Aw#KwO5Lzux$n|WTyzh}8?2Imd)KQ^hjB}KM?=H##'
    b'?muE@TPSH7+zYZ_ZDC;QG@OT?4kagzTLoxaI$Q@^1K}dqtu|Wk&c_vm<Z&lZgX%(N^3SJv5~i4WHrR)Bv!-4+4x7e|6qY?cU;Y2bVhhnResP63f>cr}W>8h-'
    b'!HQ6nKZ>bK=l#2uJ{r7k3zf1h@TV4d?nY{#71?mmeyXEu_qKt6rcRlZR6uu$8=F}k<%=B`D146$E<^>4l|w$(h{-d}^c_aYX_OMt<SB)f^(YY;GW2Ai;Y@-V'
    b'YhBa?TBuY?*BcKbAkvlA?j~JZ4`QP{hT6t=r+?4b6p`_AQ6nMMg*u-070EIzJSjT0DvJSicf#z_Urv$tu!QV_=SXSAjq(<<RzfaSobX>e>BoOHuC5>TSE6=t'
    b'A73Q}pUtfDCFQvFn+{O?5nKpzc#p$uwSv>9w;3s(zoPq8=?7Y@E|;a%kbuUi0Nm*(GqVZPka^vBO%VaANJ6rIi8;?~FD;lheBOBKYWMyOsTLZJihsI2(0(h@'
    b'yIx+kJ}V$Wff8-2^JHw#Qa^h0Dbf~a3$3e0F*6~XgCTa={<%eRqfzb_cnqdH@)X6hY=qp?GRFIKH(ea^bHra*ocQ;-8InTO9CsYGvk`@b@0KcJ7<lv8@O*Xa'
    b'{1DmNMpH?GO7S3mQh|Aszl7P7Omn^n(Y4~)m)K!<C$plOHBrdWTWCF4ej5<&>5qWX6vT#xX!Pd}yia53ZzPN`=?%=2iXT{YIi%Pf9uswjS?r`=nqn+JG#RrZ'
    b'ay^JNL>hbydO!OotATJ;6I&X9zPKxVD`xu>K)PmrSo@AEvr+lA$3GVWhH(tX!RY<w6l=Wfo%a46Ge=#zd1hPTJo;PI!wy65oWN)N4nax2t*n8H?2b&AkmuOO'
    b'hR8MH^<`oXKZ~mAc1aN0VUJ8aSV>ay>W`6Sn1oP%UEel<Cpm?{-dbl7)Ux-avzEx0_?C^M!>3FBn8c&C8VYQ-%R4j+(*^oW2K4Q1Q=uiTb7v+0MqJnsQJ((;'
    b'$>uCG#I(D-TX@;Jw6N;Vq23EtvVleY+EspBfXRmmkdod**xOrh^)*1(RH$${Z+^Pn<!dtUTiMe-Nf4y*4<4b@uV<Sf>`);!sdoYyFLCHMa8KWY`E@bi2Si;*'
    b'Hpao22ov?-hE@s0O}<pFiQ_Rhn9+X}bj-piw_eN}X%CYo3U_`s$k6^*VkD&a**qSn0Z?-Dz&vhu>6}b`0`iEj>YmtR-LrCg5^&bcvH~Ed13<?=xs4CH!#J8i'
    b'Tqp0#$B|Z;SB*_8wrp%)?QI8|zPu6%Qzife^pVKoD`yZ*Qio(=)ZC5r(`@)=&L|cVh6G;iVWsWoiFO#*!}%Z}y2YS+Jl3nXDsAyjV>VD-!3x#XueWr4y8*}w'
    b'Si%F0JrJmMyZp5@8(e=@_$-Ij8_bwlD8wTk0xjHX1<s?1yHlpgpolPc?#g#VfXijM7@*)g24{geOvwGNMh1hzHXPfoQM_KF$(5wnQ;it$T|6sIhnVH^nU;<d'
    b'64kiEk{?p!8HtFN&HUHcbUceBX1HJbeL5b;;90d+F3}m)Pl9(+HR;4F`pg@6iL4__5rxXs;h}8TTJzEuwUr-^RqT6MstJ##3Q~mGd5F}!s^0;ijM7oPdQ(^!'
    b'SWTqZu9{X@<HdH?llTUp!CNI6b`W&W#n|8xD+azx#vC;$hW74O?`{_!6vL0wCE^%-3MB@(?8$Q~ex{KqcX3mZd5a*&Tw8m$%H@<%Z3ZR*Ndk7}d{eRA$Sp>x'
    b't%rewm#BX-j)=on%(-dU>+rXPgfOMC)!5oKNR^oOrC|4^2a0Tpf)F$?@RjeunZz8K*onrve@|!HIFIwYVEVm`I%w<S!+!xZ0MKjGWZlcDXUnv!+G%bS6ojuZ'
    b'Xktz1BbJf*u)D$tSZY1e63XFhi=Df;mG>cD6dXSkDP0+cQAo!#4HQu`FYPfBU))AZRDjM`_drykxK%-D=3VA{dLN)-#IW-kzU*yiR2#T^MP!*EeI)7v2{Y#P'
    b'1)oWsm?e8kItHtgh5JCA$ipKtQdjFC5j*o;iHH|=T-v(}8^LxP{>9X(E&}G<`_66(OVt*kuLDEarO=Z-!r(=@U1pU7v!27Q{}${7WDqr?KB-_U_^v{P{hS$D'
    b'g5o<q2u8%?#%V+e*X=)UQub#fhn%yWZq9;_UK*jIJDuX2F_0ASEUFDL7k$!Ty1}~J@vtSxbK#;WVN91Bk@5svGh-r`<R!07+sS=^WCYtuplcxVfzL^CkQhGR'
    b'xklz`&2mZjF<b!;3p=HFq}UQlJbnlZg8ZLBs=p}>+>y8~%B`$Ky8iVD^#|?F4E#JQI@NCyr3uv3GN&@1A2m()V=Uc!kp`GE^Dw38$Fo-lt#ie$`DTe%Qd@i9'
    b'w#mvXn?^_tnM37-h=*@kDyF2)arI}-q7nff5H;aYGsLa@+&euvVI6bMRy?%<$BEjx)^^wwc^?dS$_T3iPW$2@1t)lMtD0JkLUFPCm<6-TS??Y^3rJQS4|~3y'
    b'rwku^SgW64K8}6it|QeL40RDGg8KKA$5cvkL_h9VIF_xR23qFY09dZQju#W~9fm+O5S!AfF+_tU@H}BMDd-r!AO}XzteqK#$j=m{66~wR3i$p8#P7StNXtCa'
    b'lTMkPKNi!&3UVhjpNWyDeLsHSOyFsauL;#=+95>NkvVl4%#^$XoIBLEUc76rFt*9Mx|6APHzHa8#1>L_G6+J7?HiA?yia+sI9$ZhecOj6=TwgmE{4bMzR~yh'
    b'B5b(c6r81W)gWUsv!sf<U0<D-aH3q+`0C-vn$}R@k%@O;m28n)<CwpL%5*{a*MSEFG&W6Cgk68D#Th*(mG+m1iU;^KVzD6!^`7tHu{{ultFG7C=yuaur?zT_'
    b'NtLCWH*6Mdje+b(m1+YI1$Tjwrj*H>yW*}B#Mg;n#K~jZPmX<P#4y~)@J`T8LuB+w#ej1H1hK!>M&}~K(4t3!kPS)|$OK61e2mCmI)aD*Uw71NjCN>q0G{!3'
    b'JC;D}R766l!Z~r7djx#$D3GGv94xu1D`_u|H_&@s3(74ruM*3YH}$HmzX0+*`jy~ctTs6=4sNpP4ajo!3e>HAr}F>D8{V~RgJ4v!8B}-k{O+QzR@`Yg9|jmf'
    b'+1u0VXNYdC+12`w{slqSh;MGbgnd*QJT8vq1bx~quPD>n^I2l<CLXc-U-e$P>WW;?Lw(@wePmbqYXVHKYW@vIIvuc>l*p+}%@G>en(V+j;$d7OC4DmAdCEH%'
    b'?QD3|eVT!(tcDgu?Ic3^T0Yk3Olqd|yy2}f(AjIcM{6BTCpjbSo{fb`iDeKRs@;88$b3xJC$E~$<u?pQrb+F2)+tRcxL3sL4GWgFexdHc;QCm_Dr>roqnyVp'
    b'yiLc)-MazpTX?OM`7NSw+OEc9nvLN{-`kH<{?JkHr6#pM{@{fTo_na_=(vONW(EeIG`T%vbGm7a%2|87%Jt8^>%5C<wNfu6fvd-@(p?1LD<r0MfbQ+W4hhZs'
    b'K(CO>pT?u~v7F#TcT<i0fj-=TUn0H^5n$7$lhFJEoR80g`6JI_q!-0H4_sOuU>wx!5P~YjY3R<g|FJ^5e}-(O4b57Wgj}%f@zW9{e_p3gx-Y?a!@sskC6?0('
    b'-6q$6<=Zue-~#H5vyC1|1a1r`!Y#(9$3%LBb*W_Wt!}OiZh8y9PtM9?M6}^xQ^uO!b9IvhpBs&{8t<Rx^@OGre(L_pN$38A{D^}cUpzTAO)KeS4#W}!zoIUj'
    b'&OgAqJxdiN`EnZb*p$stdK`qV6ar|Kgo7~GEjWJH!!cXSjE!4@a1Ky~l3{4n*;zdJ4ZO{q>I<|ylQ5tg5Z&CiTG1QQgY0@uv%PLhiiI5{>1svgjy6$v6W8eA'
    b'qs6s-Inup`fHe61cn%XLt!FgEXE564kF5$v52_o9&Gvn4mdcC@l)j+Xg@rca7^FAux=gR3<+gt59xZZvOTq*hGOI<p{otH=!e;~Z5aX6TEys!(dKWh?Yqz52'
    b'i#>57GBt$=LPgx{a@QbySp3NS*JT1l@8BdQ{6l|?8wiyVx=A?Z;)_*2FM`n<-Uq+#<(nT^G#}DIBh@d<amEQ%fSiyU#61GVHK~F(i$IS=0L)h^EK*pces+-F'
    b'4mtNBq;N<?`4I~Lt4ua>2+RpujSB}3-s>^3Mc(%j{ayS3P{c2RogcyE2VL$Z!Vogg-7tQ6*%frQ{(aS-_Ic;Ce-&vz<Jnkpu0zL5KzL$x+9KF(2Zga^{olLU'
    b'NbRyJPCZ3t^^*EOqD$GIr(YgXIxFU7mOnbxRdrp<XB8>vOXC;7tQP00q44n-NiTp>#|)7`H|wi6<wkq*<6@BxFC_8d3P*drwjaFo>+8Vi(fxDg?%*=@p>N##'
    b'pMgRknlIyg1i_()=Nm2J^`axJ-Fak7b5EgXL;~_;6MKnDoAhq0jX%|7f;{o$b_N3VA|zO)>10N+cy-$886Y>p;{;L%I56<^kFPWee*&b@5@E)z@vrvwts=*M'
    b'e2o|cSi3FCJU&!aZ<I@a`(@+x?YrE_G$q((WV`8>E{<7_UmPe?e)&vlHwhMB0ojn^(Zyx`TEAV=q#=SUIE$okG+1*Dxa@}?Hdqi)ALh_vrT~@nW!<8hc}h$r'
    b'g^$&U%B%O*+eMFBq}8=nX7P{USeryKN8t~Q=Tkr8|1upL0KvrD1TwEqe;+&foD;NGqDV!IK&Suc_ALNBl)GD|p9%5dHnhJ58W;rayvF6PVMm)hi7|PASmMg!'
    b'bDG{IV8-Q-N8{e)qprlomjp$Wyl~QR-$uoe&Rp;BN^xt7=3<UTD&gzgK`9KifQlam`?fs%Fb#kyI!ig?S-s38>Uh+-mD`*5?KZSYz$@2colHYoeo&Z*JCgv{'
    b'*(Qi|5)>cwt21EZQ2`BN`xz-%ti=oim=OTKff%9ws;qhcwEydhK8Y2fh<W>Ne>KVrR#T1Izo8o5m{d@TF+KH-ByJufN_t2pz;GR2^H3O~02`q}rhyfv{!W7a'
    b'Cl{sP8;%8_*CPRNb^y^6441(gK18A2FHpv;9EAso0f0o1s>&0}@1y|!LQis{6m~nth<58oTla)gyXj~hveozTCaP05s&z~I`@)uDW=kfql%poqR>Um)^;+Zj'
    b'8`s$&{}|G?<iQe(LWl<RG#1QK@5Y;Sk?f>9QT@|2$CGXRmYgd7KA0*B3pvpiuJ0=c-8=g89ueTz!VYn2_$k1+>9uFCyQq3$nq80e4$+p&S4shu>)=U6;+-1l'
    b'i_wRyLDRg7_z^z2KSL9|5HQ=q<@CTp8*J3)=3smW%(|j5*tPq!5}BWw1a@sAF&g^K+A7?MgNBf;6V*WgPmosNc4w2~!YZ@@D9ScSIaC~H9xIk|7f(KW|7o6I'
    b'#o0!AMf(I_*3QRDBeULAh9Q*1l1iAH(m`}pSPe7<a^)S2?Dvr3DWsYryEc9Ev47d>U+AVcTBY-JU1>B}g*u7C40k_b;Ip>NO#{?)ua3U<l6hTUTFvaL*6p49'
    b'NSyAFCs12JEzs(vlW4jB>9OpZSrZNGcvNac5<71fX~K+av`vbh>g~%a*<E0L(mH5x)*E)`<0w!*i?4SnOpoM7sz!}yL*L!`K@W&=;eQF9B`HSDLyM+)`HG^0'
    b'T4UMG<RBcJg&5DR!mhc0T%y;er92l@uRH&$PFxJ$ZE7MINyPm?e}y+CVnJWR(8cqlnhVlMVKMTCrUqMu_DN?SKv<^=>O2@R+?M*Jghy5hEZ94HXGk<16}@Ff'
    b'p;-ad8n4J9H%BnKy4oIOJSEuv72t>1DP5!Fg{0T2&yi6je))P^jd<(w@(iRx-2rcLow^+StM5>_ho9e3x5yT1?M&)31?&?e`w@cdSbl$tN;w5&cGR8ReTwQR'
    b'OFi%QKJMSGRzHOPnd#nJ_*dH@rL(ku76@xyG>K59!kOmJGr}z*@cqG~8I(<!Qy{saf?~X!=C{wlK1V2DO%+@WwyC&^1An6GksPs+Z;PHODRMovh}y4TEfD~d'
    b'6f%T2M22Ex=~6*(62g}Ra+D6$4J=MeU4Mr|wV#k*Jzb43kSTJMD2YRK74Gl{Jw`wcM~<N`0^r$DBvHNURSIzv`D9-O71mHOG_YsQbzXf|U|6iRZk=(cKu2@t'
    b'vXhexzAp;zwcI0WQj<7eQ>p?S48BLhiPtGzabhntAPEY{FEN+QWao}HiH@he-_+!ct>bi5C@36x4P7EFik)>;d<wYr{NwEfA@H$GA5xL@9%vrIX`IO?ZZct1'
    b'OBWVB_FN?*IOX{#*ISUIj4R5V%wTc)!fC5eO#w33g`jtLCKG;>d5!ZoQ#7_K^n&tQtj9BTiOPzJhStX9gt@Ah)l%Fr;E4%UP1B%{*51Sq5iXnk47juTS;tpp'
    b'Jz#aBYpa$bQpw+Xn>7zrojUtIDix@%13>#D=6uwE+D)6^fEgK}v;|%j8VJIAbYN3UH`pue|HnZJ$Z#ZLAV5=f9R-b&d4H5bWmfmoria(GgeeGE$3{}Rw>hbP'
    b'DdV7R=0(y~x7b6R9;py&68IFO6bfh4uWgbZ?gW_0$G*n1QBq>-L1=k$o~7+AkSbQI5XG<VTb@TMvN~~=rHPGX`pKqQ7r=?`&$CSDyW&p6@OKjSqty+<w`o|U'
    b'w{@Yz$ZtP^fQ}d@u?mk(*1b4S1VClG>2U$BMh}p<X;HlG{2_x$f=x|d+^nX6#XWp}E_{xcVBN`%w6jcBa2^pRPQ(FC$^c{8q49P44nbTQ`Sm*Dpwsu0Ey|rb'
    b'D$i<x=zf*EFCr}K43C0)TpCW_S<}LhT69bZEXc5ap%JZv6gi4iSydaRI~!`f0}Ug>yJ@~ob?vE=)aq$+p4E+M$WLV^ONM#mxvX<z;<S1yWiJ2NbqbzME8c~-'
    b'+2%CegD)op84YiCS@1}NT5)+0{0K0l;iFjo>H>b{9uI#}{s5aO=!4u#%z9=%WUQn{r1>E_1>Dxz@Kw(@*G0rc6MTj?^X@<d9iQ|DI;54?VZ|a;;xj{=rc&;V'
    b'L_jY{lTPywOtJp`vX`^xBVF|202~t(x9A0Yb7T#D1?hMS@l|p4f#XLK(fkZpRFv5AKfPaSuUu4#n^fTv%OJ|1M=LVJppRKw1tm1E4oYk^qqJxC?qy(LEyCni'
    b'>^U}jG_ie)b3Xbc`^plmZ;h}uY2+LzSP{8z8vaB@r-R>Dvr-&lj8e&;NZklsl#jBO4zcr((F#Ib*{8>z7wTs1gWPYS(y!9&Or+4`<3V(&=kXA>r6)|H0hr_G'
    b'O+K++xj9q%zN|B#eR6Rd6WQ^@Wl7I8$JweF(;c2ceb$h39*kUyuv{eSNEE<%n^EtoTnqqjE}N^KYfvzB?TY&^*k0^HEj{Y81o{7EsJRD*f!|ZmyehVg5xg73'
    b'qgMiJM3(|*+RQC#@>wm+(+sTP^9rsP6U$eI<FyC6j!Y{AFhp&Z5!;*TAv~>_hgo9{=G)cxi-aU=`f;G(acnDn4kJ&sc*GhGR4!L>wGZ);{~ZH-=CtS<C*3at'
    b'<xEPq9=tz;6O+=W_3k3O(>eM>57w(<0OW=n^n(gX>JJ#UMBN+0kiTk_0Fq|G2fTs1R%6ep>I<DBE~7eowC#}ZPG-$Qi$0~2i&xs{P)~Qz<57nGw{IUxtkO%F'
    b'&QWYvF?CT-{R&QcOZA9>|DHgen~j-49d+@ywyJ}nXMLO>EKU?l9>AH(UD(k7ej20vLIlflTe$q}PgtVp$B74=GpkL3*lMEfvW(XT&Z&RkvUz!!Vq9@We!47$'
    b'!RGyaz|r<Zt9SINsNY<U1)!-a0s##Vuw(lbwrAT%DUMEZ7#uX%mcJR}_4zr+_M%NEo2@Gb^~#9__r}D^r}_>>RIb`u0R8ko+==trcb)v0gHqWD*gEMqt9y%1'
    b'O+a2+AZ5#O+S3#SAJc2VDj2!kR`y#+Aihc9LFbIt$U0Bxk;(@^2UkmM@mDF1T7`V;dCGs@>UC>7_ME7VKr+fc;24H{ig@t;f!${+6~<KC0FnZ|DvSaA=#>n?'
    b'wNU3HMC2H?;J8<{id4`8sb%J~guQsOCEh_L7p!zK5nwLmJ*q#rL=X0u+%UtPv0;}mmhpF$s~}C1m~(tDS2n4*wMchI7Wd=$ED+Uh3h`U?BGyxJpiF+8@SOZ('
    b'G+sogL~mkw&rK+wnWgj0QiB5k1ep#kG5HO#CzO=0*#Nn)$aT)aWqmlxOfl>0F~JP4npmRtgJ^$o=-Y$9NvwCMb2g=l$L4bqf3!j$evEg97HcJ;-@*;oaJ+NN'
    b'o*e;XDW`D@<ER2}mDZREngwX8;hpJA8K58_UMm+94g#*II3ED(JWz?O%=rZ~>fKPvcW*L1k#4YVb@T-#FO>0_bdr%hRq`Tpwm6YHg^v<v^iBcq%@CS6`PMT8'
    b'qXf}QLrWt&(z*6XlEg|<_>;Ht`eX`;Wj%zB_BP9bIMghn2r+1_6qjv~h;nlE?FE@(aBqBtXOsxV<0jGvZvwS}I@SL=M>D=G_mHnOoS8;|PM)Wr|Kuhu7QdEz'
    b'!B*hg9Mc(4*+3TL{La1(*!rYeTf{CF>?m2swz}xG{zNLaQsj0}Y0cVb_;6sw<kH{|0V8V@i(DDwD)Fn)2Clp`mG*WmQr;B}Z%ldP><YG7A93PhiwCv)aMjnw'
    b'm0Qq)Or6FXbE!4rAlRl4eIWi+eQb*&wb!}@yJaKzE0ANwGIXx+RO0rNdVIPvv{UU-hem9=xUQji1I_5(r07P}LfHo^3f;&Pt9THi=|F1%Ob<hjLI%_wMCDAi'
    b'_n&Q(#dFv2CtTQ#Zsjkk%-dwyF?v>!3)rTp)zMW><6VSdbT5NWr<POp&3Z*RchfR+q;a+g0(-ppr*0l*kUXq3YIo5&M-(d%73Yrui*f4jq^b+-09u-<!Crvd'
    b'lQ!dWPEAOTnpLc)U2Gvu*}h_LI#Ek8!uwOY@l!l_!=t1Gm_12@GqN1p!}o(xNm&WnjRP~JM*iRf+|(2wO=W1!H^Cj&E%>xHo{i0!Ppxf8=8GPuc{j|F)1?{|'
    b'<6ot~F^599>n3}6F@R6P38bxd^1e}(Z+7Ok2Z{kpJ5rtQEZBSIIm6rxUQ}vTi>(_d>MHO-{D;;|%W&xqRZ$WPzY`uYIFq*NpKH@CI^R*S>o*xm`>Kt_ynV)G'
    b'{SY)zCg|uk-yk!aJ_jRHde8;F3K@Q{vD?_^dHY;eS#2)+#O7^GrwX<|!szWS(lZp{N2*P<=NTWyC3>F2cWdfDMhIVOV|=jVAsa@dbUhZ|2g(s>p{u{%G){4d'
    b'_ZnQQ&{`@WII)J~DR@;hN#i%5d=RxLsIggK><WBXvn_Mu;SCsALB|)D>K%;Esvn4~GdJ0CO3ML}@t0%WuwX$cf`fHLFpl^%8?sTC5VC4H;8;@6#SIU?^chFP'
    b'Mi7*lnK3S+Jt@Ih!Dm)Ujn&<h8P;Jo8;xEb#hR%LAI#07_G;|=V}%%IMDrJZM=Z37LQMkCt#auqwL=Y)D^_2XULxzG?Bq5({_NqnIHDP-u&&5nIJe8;Ot+H>'
    b'T0@N+FFLJStEbHRxV9+$IjNbhY|YkReNdEey%rqr;8x$CK|BT6tEt>lT-wQtquO=sb!MQJLonScBfPZ%iX-C%JK^r36XYP2XyHCPJp1MPK-<rf@-#HW3GX^w'
    b'Sayg3YNuq&9#bROZT?@E;eDf2p4$%B&huKYe8MP=&7jbnh>qqz_Df4&g#$b`0+^L!Gug9|{wV}p5{2L0(`2<BV9W>!1@Ya=r0yHxz`inc9VSshvjifIV;@#$'
    b'T&I25$2?3kUvM<c6r(%8<?Vr-4<bClrV(5+b?l74bII=;F%0hi&`QxLTD)L(a$PsUqCcJ`BtI<UNza7*piMa9e-5mi`KkNe$6f{0DDLz3b^yF(4E6I}II6#N'
    b'a>i10xn!{cC^!%X**SJ@>lJnPxBI(fV?u+ontXD*Yh7S!xztw3*P2m<BZQmArjst2Ij7q#CmNy=KTd?Mty?~WR|X|WAj==dYVoI4r?|jF5-r7~osQ!WZ+roL'
    b')%b`mBLK8!DctYGTe+^-krd0IN=M?!y2g-{pSTICy;D!u*w!uZ@j{{$k8J3)%?^2q;u4ZSC4#Ut1p~w%h~>)_U^AO)3dvY<uSIa-Fc1vTL^Mfaez7k5jBm@$'
    b'qeid*xsqyOQ&ka0x&Cw6@1xSxevhN)d6Hg;%J8VoN@roU1zXWml47WD|Hy+#SwQ7skPdjRxDnP1z>eIcoQy0z)iohSKht}c0)z4yBzVQA_)gKmwtIekgV&L3'
    b'T1;45)=T&+(`y`|Z(D#0g%S;}(AK>y+8BG_Jk4<Z`{CK*#jJCUDRG+IhOd8pUSs}$J*kzIYgMcAdsgGxJXbiv$N%9oHPMxqHE}tgQX6Y;1aHXRp7Mp$ZuMU6'
    b'>)n&a_jhnz3}^YeJ*@dnO=N2BlQvJkLP0u(l42h&=3TBC+qU_}Z<XDW3Vf<a{k&V!emBB3DUnlgWk_8lz$QUgo>J6h;QdDf+Nn_Y7NuF^Om!a1Y94sHU@m9|'
    b'S6<Uiz&qAsR&Pe>VC|XJhpWCUSOT_0#3t6-E>4$z3^-ihO&fW&sp96FrxnFmDC?8Yl{rxm`q6Y5w-{!QKXu~BwT>!s7}dK9`SVq*XEr|=k-yzyyNf8`|LQuG'
    b';2wyoUhH|b13LL?qLV3&l(uTp3h5v-!&k=v-*YX}%MZBRr!oL=kSKH&9tAPs9(9aKlu9VxOw$*Ub8pu>oKPa68a8ga1)&J~r7u{JsjB^d7S57>P+>hs4;Q0D'
    b'F|Vs!u$qQ1yg86Ql#`SScrU5iJso+&AP?3u)4Jk~cjMW@%=<%h5mHA_b+K&Tu*Jlr$egA(cai6#VLXGXqU~qE5i~1x&|HHK9o~fy)PW_L-C-O5FOsBbPnJZ7'
    b'wXgL~e^`A$j2?XLa|MukdKJF)xox(2jR5vf+ir<mTKELRHHS01vME#>J6j=(8(yU3KQcOKA19aXV&-Rx2<KapKpHN}uQf*)zbcCy&5gk5i0f*ST1338`(j%B'
    b'H~6!=4c$wN9^H{E<%yrV!is$tA9wGe4vw8Phemi5Z;iSZbpj^-UjFTE1zN=+Z}k`~6nzj7iq%lXj&dZ~N{t#@=SL>SpC57%Dk_0gN*B=mn(BC<vya<wu>%Ls'
    b'(Ii=@dnP5e?~}>_gYujH770SZvlA<%FjdmI)n77fJBnjmlPSVhGQ92U5O%PtIaWT@fI2rBwU#57gLk!VcUlzv>@{scHw(dh)+91?;->}-;K5C`XuEoO?N{9k'
    b'2^e{XhCd4w&DM{Q7P~h`cvUlxIg$aoZ&nV%y(eRP+Fhzo{e=D>r)RN!EW>a))Out@y)WbFve0?|KSPMqjqYD8<T5$C=<KVs$K^gyveU5}@m}Cp)NJD4GS|4^'
    b')nePP{3dh0!2#lrfy=NdzP~b?CT=X*RqI~!peKVUA%^Mqee{xHn(1O|GgJ>iZN_}Lu5JI!UpP4%4qO2dO&fzY)xQ#@d&<U0o5P7l|8ys`(MD^K!R0BCs12kU'
    b'92UzY<x<@Ev3ooTLq<KOtZ>J_`NR^O!6X~{sA`YEXYFTv8y@7q)YrSU4Rbyi8hxIg+CoihvaPcFQrE%j=XzXn-RE!U6#8D?Xc{bE(exr?mXm?51KTKv9F`Em'
    b'nK_vF*ez}FcPz}Bh)~9>Jpy8DhRhJ!idkX4iFkjvku|oqZa#zwx_Vc(+x+KTV?0s<Q!EW;aiN+9o?$QPnF30(H2N=mv9~uJ^j8E7Tg>nz=KtW!We`iUbs&MV'
    b'978^~A*?&8_mTg<W1ta1%7h?77?oEN(W>V(ng~%E__0I@{;jeoekZ)wz{5q2nd>aAk*omdcZ7c?D+HGg5PZS)xav??7_>wjE*yph+V!5aek!oj5yq6g48^oG'
    b'WWv>wn@CJ2L=M)Oz(iY+-9EqvM$^W?f~UKvH<o0PNQJ*2Uqy7UX6+t>Q8wE>CwTZx7O}&+Y~~O<D^Mj+;S)zu6hrjK;e6yR)D|mU*$oWQlPL~JnyXV>%l|!-'
    b';#?-s4WZ_I$oCX<OZo9k(%;J$v<o2`7p$-pk{q9p7te7<&y;FQiF1NZ9Y*{pQrNm<qpmBkX$ZQfU|zC0fKW#fp~5Dx`a6yw;c%XirM2eW0jjuCuW9-G{R-88'
    b'w1JFbJjuG_>q!z7{*1ZqPR%e`w8j}FZe*H}R%`PKwV}oi#QWnH4X9So0vY$cQsx6Ej?-(SlA}ItV?a3(sh+|H*A!SL`uBT26Fw%8hP&1CLHIw?euyGOo68cB'
    b'Ln~m!f|OKrPJ?n9HMy{^-BH`|7KuOS__*OE7jOX)uqC+4!sed&UXnFmiwrt`kAu75&%<7RiYh1w$r-k(c*zJegZP?QFnlukAWvrUfAib6Ka=a>gof>J<mE0M'
    b'0o+9)q)LOP;#O5Im$)|h?!<v%B59<p+8t+@I;&|Mc$LhA?WisAP*l8&l2m#(MDhOK!_I0E*(<z+1%tT*7>ptb<5!qZG4@h%=0=xiXv;Eype}2c4WmJ^k?8uL'
    b'0}p$Og8ejNZmW*WLzh@I@O?AffFFySpkO@air_nHM2}SpM8Q70%cAztKd&9M%y>&bKz2cMfxG>4fE}uuhQdfOL@0=fn_~<y51XOjAvJKJ5>f*pI@p6Rv+Ll#'
    b'23?ECRR_Uj-uKy$IX+akkPMUo2Ote)(Q0a8YK8=))S;xZSDJPyOQ%qaWCh^_ye2@E;BX7I+8+(h@u+9m4kAZsl1+;5xWFyRBz+BG(|!!+p<sQHxy8XNC1K|R'
    b'{Z^F`^{y;KsnkH9AWVsRIbaLhn2z6saga?amb>||Qg5gm9i-u#P#cq&qU1@JR24-U6gHo<mGi5I>)q1S8z~1n-fKCkMgb0ZU8C!BLv<-@4^~<dLl0hi@cNuI'
    b'inO11C2|VLF<eA)F5jxJ3~Q&jxIK`U(bom)<2_hEfWIf?pSQ7;?`o|_Aw)+@pp^KB^sax(?iudIe`{o%@G{+RNYaVYfzeygV5-Ydd@PCWKQ6B>$n;s13IWb-'
    b'-#s|jpZ_k>Oh73<*#_vHCB{6}y!kt2N&|>_57oca(FM{YIirH>X4M~yf^#)Z;R3sQ{@Z4R;|~2s!A`U;4EM}|?(XwaUuQ1&XyjApNp;pk-z{hmc3*2}%KQ|a'
    b'bed0;<^El2&5p%GV*!T=3m-Gyz#5c;b;2#7eyCoUe4Ad>gcE)7R!q_dDf0Au8k4oO8<f0lBla>Ry|g&RB)T0J(VYLicVjo_XQ~~W!u3qzi!qB+KpdMk3Ar5|'
    b'yz;0f8n_@9s-F$44r|XbZO7lP5FCW{IU)Pn>%pr<WqCzg9i&l_d}=egpaZ_8gBgf5B*ewB;=n4`_wt)@$|JI&X(ZQb?hyxmPj*O+k7I-6ywP=~G#rq+hp;%4'
    b'&44!M3;&orI=N~t3CXQF?KeNkQ|1&7Pk@lFXlNfUUZr239VLiD_X(<lq9WT(IZ8d%g6Y$B@;IQyq@FLwM%;U+V|;8dBN)IsMqc6?cjjcTwZ%Zfv83tnhw6n='
    b'R!pC|2N5F?Pm@g7(~c9$S%dNnE&p-$3Mf3-_@6iHaNM1lY2@X4vi7)7+-|@Bv?G*@OwcRo6K`)LIkSWXii8#zacd>m>1Kl7^?Jyu3@~3#$sGQ@pt^_y&n`G}'
    b'gClL9H5=N%#7C25x^yxJ+)km@#JOV@zO$h(qm$7nS%prS{3_wFNdXjvEcnq-NdXAfOP^1EhGJA-NFOfU6GY<|)f^R(_Jk6UXDa0&lys%tiZ&t<X!*XAi@QMQ'
    b'Cjji_zFqwnu-GEBlLz@=^lW8J_eJ`*pNI|Z3=^5ygBpHH`_^*C<c@QRgZc&ge*FDe4w~&&ZO_=04(WHYu_v*-7ie$C8T@aGwsTeIm?}t9Ur9Gw$g^6GT0Cm4'
    b'q}H!Qev-|<Y%fuK#d)}?;&b50dYAw9kE1P*uKyCpV@s0h_V@b}SYrPSQ|}p_%r;q>QH?PXQAfT!`|tBLPUkQ6U;nm+P<x+BB3fzvTv1(zd)8Vm4GSfpbJ)&~'
    b'gSy0X4?9dk2{Piw`@TUrs!M)}KT|Wp1(LRr-uU#q>I2!ZyNOef0VfXgz^@037W7Nx+<>uCClx(5O>$%hpWb>37G4xOjj@q?o-H(IL63Uny}PwR{G1O`tBP=5'
    b';czRnXY!M~hx)L%A9B!RIL~*>ppn)QTriJ)r-Y7UQD1PKK8+vYSQ8_kZ&uk5%ITETdq*T14;^-7txb^sEK)V%shQ@x&0kUy*d!@jPg@8u5zUe5EtOJd^cjZ;'
    b'yN~AyD9m_mX_)z7m({_7_Br&s<KOHt=_gUjDD@;Tz=o7b2)^2lu64s^+bvnco`hISj!Y#BzHF9F-qIg-{47~qMlLgP88B%ztB+-`_#q=~3d*uqZ|~8l#qHi%'
    b'?gFb=s-N2n@*5wqUpp+wX}-6U0FQN*54`bm1Y2Xr_`sM~Ue$gPNu@_mf~;MeJfs8{LDu(G3}rEYyNFR{DO0a4N^dTsE`|BDGU)|a`s6u9(T2a`8h+N7=V>1k'
    b'^L(E2Up=Suo&#kb&acZ(d&I>(AdXP0a?kv^lEC@~>b;4^&yuCl@sHf*D3sVj%tGZ@UOgVAin4i1;z>X&Ws}<O2@sa}&E5_&U*sftcI!02QtfnO60kJZALq5W'
    b'FLRQMwkqIIl4N38JCz3sIq|T9Yy^X%^;|$f`G2pmhUffN+T+QfF8ldyHjt^YI=N1%0|K{$oK4`k7cf9}z4maUoLPAl<)+%zW=PJ@$fVjT;mZ;qk$xInAb{NI'
    b'?=>zwXKUbJLqS=z9W*>ml>?eV|5~lc1dX;AUDjf5gqUaj@fF}0o$LZ_K1?Gq>{h=?_yt6zpc_qKn7*EeSd1zG9O_hsJgmX9m0g@P3Z8<9L4%=pjj1-ym*eqH'
    b'2twldfYH5WM_D~!DS*yBuiITyVHz~`3e?fChvF9QxQcIgV{0VKi9sKj#i}f8mXD%lVX4`=YA;R}KZ5ShvgK4~Aer%b;*cp<FgGI!$MG?Kn7bD%_#*9*4-&)3'
    b'N5qcKDB0i?oq^yUCCK((qjoy;0~!@#kq6x=rWRQbs+W5P4w;v>HX;rOdBz|2AuCE3IF|q^oOlY|AfTH2+~Bm9gK>TDz+5Tjk=km{@u0d38RdcjzUU#c*cG|7'
    b';GR{U3|x*tY8H<xV-!_Vac8Rn!1sOLH-ScAU>X<U_byg;7UG<oGOMUQpx)hTTN4I`A5GD3V#8ieoMkB74N@Kq1C6hK!0z~Hc~=nDegg3VkCp(FWpAoZ_F*E~'
    b'+Ih9Tf#ZLQzOH9IvZVqF=*3wWy>G4SUXyG}=%j?lm(qkNUBxAgf4ZWRJ^td*27V|QNI-B>vG`qzbKK6jr6Yw|d|v+vl1^{06r5pS2_8aR{5tr20)LsK9618z'
    b'VGgD>0wb>LoK}fmTi~xH;I**s5%qsRCF}&mP@pM?G}ww0#JseNd(R{3X}AQSkxsW}FEN4`So?a{LhK_mIV^vcN-k9cwU$%6_D(%|j$SZ$8(|Fnkrp~4V2E#m'
    b'8#LcB0-a_iR*_pEa1<Pv+!FZMAs=C#V}xO49JDm93HM?^_RAhjxISA9==Qo{w@m>>=J-NOunvX!LUNtmVegkX-*z{K*($WXn+RD`?&2Ltu7P_U$ip+~p$Of1'
    b'U&}(2*GjHM4mK~!MLi$vEND=53P8~_rsdAe6^B8=8DP`J@p5+|)>6NKLC=;72{nv;qk<JUno0R&4*RbiP|{_4GunU*%ce6Ce9)jPSN+i6>E(Rz+>sT2qc!K2'
    b'kGkoDy;%~iOV2>2JeF~`qYP3#fv%U4GO`pMxfRnA4R?bT+07wVl;^C&Q1`>}{%P2+p>nIkwGQ2^%jh~n|IrSy*aIcciGY#g?9GR(IZA<miZN}L(XL9Uo7gG}'
    b'ENN}2lzIzy>VCq6i_ib8%W;zMd1V<>mv$Jx*J_N-Uc@*Mbz3YYh=iO{AbN`ckf4MaKd&w}DnFZM>F^d2-n|sn!OQ2ix@mLIaH#2t>e&a>4ZX&UpGLQJ1j}<q'
    b'0lxo=qQJCLeo{p)$b8LW+rC^x|3*p|F|>13X|CpG(6i$jqu2z}#wV~Fbq)dvxkTpZ8LlL=PB+#n^~Z+J{e%c+`}lKWJP(@+cD*@(kf~%OTjzuMmQ2eC1u2m7'
    b'*XQo<Fv;mf=JND|$w7R&-K(Xmp_!$Ys#=Byjcm_W8WT<4*G?^*Hads&u5|g<(&$qrk<nbl1?067o+ltnN)mT5wa$%ag~j4$#K+eM)HH-0Ny=F=_5pOAt@o22'
    b'O15%9#1nNn`ISy_%STJOR~a>G5)isRnM+{<QGY`Z6U4-P@&77@`PBK{aiXgKfA^I=A}OJI!k=2B@}%}Z*AoC~BmA!63kIpv;Q5n4`1j0>z^CL>-$t0t@R!KH'
    b'b{|HUGRb}{wts_a2)CF@Zs$M_%i&(Cv{Dl9oqtbfLXPl=!qN822zWq0yje!&_=Xdb9lvj1pDyG?js5Jb*l1!WNY|8_D==_-=VS(fxY{y!px5d*CUE|zV@a2l'
    b'uA58MBGzn@)PtHg5vixp5bj9Pm-=S<lF?C7j+k%H4Y5tnVALz;l>h($YcpFhm%Xk500HKd8II1H0RR916zl7x6c;-%0{{R300dcD'
)

if __name__ == "__main__":
    dispatch()
