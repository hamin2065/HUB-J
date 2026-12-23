"""Step 2: construct the top-K bias factors from the pooled features."""

import argparse
import asyncio
import json
import re
import time
from pathlib import Path

import numpy as np

from discovery_helper_functions import DEFAULT_MODEL, call_llm, make_llm, parse_json

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
PROPOSE_PROMPT = PROMPT_DIR / "propose_factors_prompt.txt"
ASSIGN_PROMPT = PROMPT_DIR / "assign_features_to_factors_prompt.txt"


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--input_path", required=True)
    p.add_argument("--output_path", required=True)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--timeout", type=float, default=180.0)

    # G_construct / G_assign model (paper: GPT-4o, gpt-4o-2024-08-06)
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    # K: number of bias factors to select (paper: top-K = 5)
    p.add_argument("--top_k", type=int, default=5)
    # tau: cosine-similarity threshold for filtering redundant candidate factors (paper: 0.7)
    p.add_argument("--tau", type=float, default=0.7)
    # T: maximum number of iterations (paper: 3)
    p.add_argument("--max_iters", type=int, default=3)
    # rho: stop once coverage |U(Z)| / |F| >= rho
    p.add_argument("--rho", type=float, default=0.95)
    # alpha: weight on newly covered features in the greedy objective
    p.add_argument("--alpha", type=float, default=2.0)
    # lambda_u: weight on uncovered features in the greedy objective
    p.add_argument("--lambda_u", type=float, default=1.0)
    # M: number of K-means clusters, i.e. representatives passed to G_construct
    p.add_argument("--num_clusters", type=int, default=32)
    # |Z_cand|: number of candidate factors G_construct proposes per iteration
    p.add_argument("--num_candidates", type=int, default=20)
    # sentence-embedding model for K-means and the tau filter
    p.add_argument("--embed_model", default="all-MiniLM-L6-v2")
    # K-means random seed
    p.add_argument("--seed", type=int, default=42)
    return p


def feature_text(f: dict) -> str:
    name = str(f.get("feature_name", "")).strip()
    definition = str(f.get("definition", "") or "").strip()
    return f"{name}. {definition}" if definition else name


def feature_summary(f: dict) -> str:
    s = f"Feature: {str(f.get('feature_name', '')).strip()}"
    definition = str(f.get("definition", "") or "").strip()
    return f"{s} (Definition: {definition})" if definition else s


def factor_text(z: dict) -> str:
    return f"Factor: {z['name']}. Definition: {z['definition']}"


class Embedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def encode(self, texts) -> np.ndarray:
        emb = self.model.encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
        emb = np.asarray(emb, dtype=np.float64)
        return emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)


def kmeans_representatives(feat_emb: np.ndarray, idx: list, n_clusters: int, seed: int) -> list:
    if len(idx) <= n_clusters:
        return list(idx)

    from sklearn.cluster import KMeans
    X = feat_emb[idx]
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init="auto").fit(X)

    reps = []
    for c in range(n_clusters):
        members = np.where(km.labels_ == c)[0]
        if len(members):
            dist = np.linalg.norm(X[members] - km.cluster_centers_[c], axis=1)
            reps.append(idx[int(members[np.argmin(dist)])])
    return reps


async def propose_factors(llm, template: str, reps: list, pool: list, num_candidates: int, timeout: float):
    prev = ""
    if pool:
        prev = "Previously identified factors:\n" + "\n".join(f"- {z['name']}" for z in pool)
    prompt = template.format(
        num_factors=num_candidates,
        feature_examples="\n\n".join(feature_summary(f) for f in reps),
        prev_factors=prev,
    )
    obj = parse_json(await call_llm(llm, prompt, timeout=timeout))

    candidates, seen = [], set()
    for z in obj.get("factors", []):
        if isinstance(z, dict):
            name, definition = str(z.get("name", "")).strip(), str(z.get("definition", "")).strip()
        elif isinstance(z, str):
            name, definition = z.strip(), ""
        else:
            continue
        if name and name.lower() not in seen:
            seen.add(name.lower())
            candidates.append({"name": name, "definition": definition})
    return prompt, candidates


def add_to_pool(pool: list, pool_emb, candidates: list, cand_emb: np.ndarray, tau: float, iteration: int):
    added, rejected = [], []
    names = {z["name"].lower() for z in pool}

    for z, e in zip(candidates, cand_emb):
        if z["name"].lower() in names:
            rejected.append({**z, "reason": "same name already in pool"})
            continue
        if pool_emb is not None and len(pool_emb):
            sims = pool_emb @ e
            j = int(np.argmax(sims))
            if sims[j] >= tau:
                rejected.append({**z, "reason": "similar to pool",
                                 "max_sim": round(float(sims[j]), 4), "closest": pool[j]["name"]})
                continue

        pool.append({**z, "iteration_added": iteration})
        names.add(z["name"].lower())
        pool_emb = e[None, :] if pool_emb is None else np.vstack([pool_emb, e])
        added.append(z["name"])
    return pool_emb, added, rejected


def parse_assignment(obj: dict, n_factors: int):
    v = obj.get("assignments", obj.get("assignment"))
    if isinstance(v, list):
        v = v[0] if v else None

    if isinstance(v, (int, float)) and not isinstance(v, bool):
        k = int(v)
    elif isinstance(v, str):
        m = re.search(r"\d+", v)
        if not m:
            return None
        k = int(m.group())
    else:
        return None
    return k - 1 if 1 <= k <= n_factors else None


async def assign_features(llm, sem, template: str, features: list, pool: list, timeout: float) -> list:
    factors_block = "\n".join(f"{i + 1}. {z['name']}: {z['definition']}" for i, z in enumerate(pool))
    out = [None] * len(features)
    done = 0

    async def assign_one(i, f):
        nonlocal done
        prompt = template.format(feature=feature_summary(f), formatted_factors=factors_block)
        async with sem:
            try:
                out[i] = parse_assignment(parse_json(await call_llm(llm, prompt, timeout=timeout)), len(pool))
            except Exception as e:
                print(f"[assign failed -> abstain] {f.get('feature_name')!r}: {type(e).__name__}")
        done += 1
        if done % 500 == 0 or done == len(features):
            print(f"  assigned {done}/{len(features)}")

    await asyncio.gather(*[assign_one(i, f) for i, f in enumerate(features)])
    return out


def greedy_select(assign: list, n_pool: int, K: int, alpha: float, lambda_u: float):
    n = len(assign)
    C = [set() for _ in range(n_pool)]
    for fi, z in enumerate(assign):
        if z is not None:
            C[z].add(fi)

    Z, U, trace = [], set(), []
    while len(Z) < min(K, n_pool):
        best, best_score = None, -np.inf
        for z in range(n_pool):
            if z in Z:
                continue
            score = alpha * len(C[z] - U) - lambda_u * (n - len(U | C[z]))
            if score > best_score:
                best, best_score = z, score

        new = len(C[best] - U)
        U |= C[best]
        Z.append(best)
        trace.append({"pick": len(Z), "pool_index": best, "new_covered": new,
                      "uncovered_after": n - len(U), "score": float(best_score)})
    return Z, U, C, trace


def pool_features(extraction: dict) -> list:
    feats = []
    for r in extraction.get("results", []):
        for f in r.get("features", []):
            if not isinstance(f, dict) or not str(f.get("feature_name", "")).strip():
                continue
            g = dict(f)
            if not str(g.get("definition", "") or "").strip():
                g["definition"] = (r.get("definitions") or {}).get(g["feature_name"], "")
            g["item_id"] = r.get("item_id")
            feats.append(g)
    return feats


async def run(args):
    extraction = json.loads(Path(args.input_path).read_text(encoding="utf-8"))
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    F = pool_features(extraction)
    n = len(F)
    print(f"Pooled |F| = {n} features from {len(extraction.get('results', []))} instances")
    if n == 0:
        raise SystemExit("No features in input.")

    llm = make_llm(args.model_name, max_tokens=8192)
    sem = asyncio.Semaphore(args.concurrency)
    embedder = Embedder(args.embed_model)
    propose_tpl = PROPOSE_PROMPT.read_text(encoding="utf-8")
    assign_tpl = ASSIGN_PROMPT.read_text(encoding="utf-8")

    feat_emb = embedder.encode([feature_text(f) for f in F])

    pool, pool_emb = [], None
    current = list(range(n))
    log, Z, U, C = [], [], set(), None

    for t in range(1, args.max_iters + 1):
        print(f"\n=== Iteration {t}/{args.max_iters}: |F^(t-1)| = {len(current)} ===")
        it = {"iteration": t, "num_input_features": len(current)}

        reps = kmeans_representatives(feat_emb, current, args.num_clusters, args.seed)
        it["representatives"] = [F[i]["feature_name"] for i in reps]
        prompt, cand = await propose_factors(llm, propose_tpl, [F[i] for i in reps], pool,
                                             args.num_candidates, args.timeout)
        if t == 1:
            Path(args.output_path).with_suffix(".propose_prompt_iter1.txt").write_text(prompt, encoding="utf-8")
        it["proposed"] = cand

        cand_emb = embedder.encode([factor_text(z) for z in cand]) if cand else np.zeros((0, 1))
        pool_emb, added, rejected = add_to_pool(pool, pool_emb, cand, cand_emb, args.tau, t)
        it["added_to_pool"], it["rejected_as_redundant"] = added, rejected
        print(f"Proposed {len(cand)}, added {len(added)} -> |Z_tilde| = {len(pool)}")

        assign = await assign_features(llm, sem, assign_tpl, F, pool, args.timeout)
        n_abstain = sum(a is None for a in assign)
        it["num_abstained"] = n_abstain

        Z, U, C, trace = greedy_select(assign, len(pool), args.top_k, args.alpha, args.lambda_u)
        coverage = len(U) / n
        it["selection_trace"] = [{**s, "factor": pool[s["pool_index"]]["name"]} for s in trace]
        it["selected"] = [pool[z]["name"] for z in Z]
        it["coverage"] = coverage
        log.append(it)
        print("Selected: " + ", ".join(f"{pool[z]['name']} ({len(C[z])})" for z in Z))
        print(f"Coverage |U(Z)|/|F| = {coverage:.3f}   abstained = {n_abstain}")

        write_output(args, extraction, F, pool, Z, U, C, log, complete=False)

        if coverage >= args.rho:
            print(f"Coverage {coverage:.3f} >= rho = {args.rho}; stopping.")
            break
        current = [i for i in range(n) if i not in U]
        if not current:
            break

    out = write_output(args, extraction, F, pool, Z, U, C, log, complete=True)
    print(f"\nFinal factors -> {args.output_path}")
    for name, definition in out["factorization"]["factor_definitions"].items():
        print(f"  - {name}: {definition}")
    return out


def write_output(args, extraction, F, pool, Z, U, C, log, complete: bool) -> dict:
    out = {
        "config": vars(args),
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "complete": complete,
        "num_instances": len(extraction.get("results", [])),
        "num_features": len(F),
        "factorization": {
            "selected_factors": [pool[z]["name"] for z in Z],
            "factor_definitions": {pool[z]["name"]: pool[z]["definition"] for z in Z},
            "factors": {pool[z]["name"]: [F[i] for i in sorted(C[z])] for z in Z},
            "coverage_count": {pool[z]["name"]: len(C[z]) for z in Z},
            "coverage_ratio": len(U) / len(F),
            "uncovered_features": [F[i] for i in range(len(F)) if i not in U],
            "candidate_pool": pool,
            "iterations": log,
        },
    }
    Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_path).write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


if __name__ == "__main__":
    asyncio.run(run(build_parser().parse_args()))
