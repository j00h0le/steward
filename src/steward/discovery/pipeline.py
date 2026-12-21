"""steward-eval discover: Bitext sample -> Korean -> BGE-M3 -> clusters -> report.

Each stage caches its output under runs/discovery/, so a re-run only pays for
what changed. Needs the optional `discovery` dependencies (uv sync --group discovery)
and ANTHROPIC_API_KEY for translation and naming (Claude Haiku, about $1 in total).
"""

from __future__ import annotations

import csv
import io
import json
import random
import urllib.request
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from steward.eval.runner import RESULTS_DIR, RUNS_DIR
from steward.settings import HELPER_LLM_ARGS, HELPER_MODEL, bare_model_id

BITEXT_URL = (
    "https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset"
    "/resolve/main/Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)
WORK = RUNS_DIR / "discovery"
SAMPLE_SIZE = 2000
SEED = 7
EMBED_MODEL = "BAAI/bge-m3"
K_RANGE = range(12, 41, 2)

# What the online-shop agent (client #1) can do, for the coverage check.
AGENT_CAN = """The agent serves an online shop's customers. With its tools it can: find the
customer by email or name and zip; look up orders, products and the customer's profile;
cancel a pending order; change a pending order's items, shipping address or payment
method; return or exchange delivered items; change the customer's default address; and
transfer the customer to a human agent with a summary."""


# --- stages -------------------------------------------------------------------------


def sample_bitext(size: int = SAMPLE_SIZE, seed: int = SEED) -> list[dict]:
    path = WORK / "sample.json"
    if path.exists():
        return json.loads(path.read_text())
    raw = WORK / "bitext.csv"
    if not raw.exists():
        WORK.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(BITEXT_URL, timeout=120) as response:  # noqa: S310
            raw.write_bytes(response.read())
    rows = list(csv.DictReader(io.StringIO(raw.read_text(encoding="utf-8"))))
    picked = random.Random(seed).sample(rows, size)
    sample = [
        {"id": i, "en": r["instruction"].strip(), "intent": r["intent"], "category": r["category"]}
        for i, r in enumerate(picked)
    ]
    path.write_text(json.dumps(sample, ensure_ascii=False, indent=1))
    return sample


class Translations(BaseModel):
    korean: list[str] = Field(description="One Korean translation per message, same order")


TRANSLATE_PROMPT = """Translate each customer support message to natural Korean, the way a
Korean customer would write it to an online shop's chat (keep typos' meaning, drop them).
Keep {{placeholders}} such as {{Order Number}} unchanged. Return exactly one translation
per message, in the same order."""


def helper_model():
    from langchain_anthropic import ChatAnthropic

    return ChatAnthropic(model=bare_model_id(HELPER_MODEL), max_retries=3, **HELPER_LLM_ARGS)


def translate(sample: list[dict], batch: int = 40) -> list[dict]:
    path = WORK / "sample_ko.json"
    done = {r["id"]: r for r in json.loads(path.read_text())} if path.exists() else {}
    model = helper_model().with_structured_output(Translations)
    todo = [r for r in sample if r["id"] not in done]
    for start in range(0, len(todo), batch):
        chunk = todo[start : start + batch]
        numbered = "\n".join(f"{i + 1}. {r['en']}" for i, r in enumerate(chunk))
        out = model.invoke([("system", TRANSLATE_PROMPT), ("human", numbered)])
        if len(out.korean) != len(chunk):  # retry the batch one by one
            out = Translations(
                korean=[
                    model.invoke([("system", TRANSLATE_PROMPT), ("human", f"1. {r['en']}")]).korean[
                        0
                    ]
                    for r in chunk
                ]
            )
        for r, ko in zip(chunk, out.korean, strict=True):
            done[r["id"]] = {**r, "ko": ko.strip()}
        path.write_text(json.dumps(list(done.values()), ensure_ascii=False, indent=1))
        print(f"translated {len(done)}/{len(sample)}")
    return [done[r["id"]] for r in sample]


def embed(texts: list[str], name: str):
    import numpy as np

    path = WORK / f"embeddings_{name}.npy"
    if path.exists():
        return np.load(path)
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(EMBED_MODEL)
    vectors = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    np.save(path, vectors)
    return vectors


def cluster(vectors, k_range=K_RANGE) -> tuple[list[int], int, dict[int, float]]:
    """K-means with k picked by silhouette score (no labels used)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    scores, labels_by_k = {}, {}
    for k in k_range:
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(vectors)
        scores[k] = float(silhouette_score(vectors, labels, metric="cosine"))
        labels_by_k[k] = labels
    best = max(scores, key=scores.get)
    return [int(x) for x in labels_by_k[best]], best, scores


class ClusterName(BaseModel):
    name_en: str = Field(description="2-5 word intent name in English, e.g. 'Track a refund'")
    name_ko: str = Field(description="The same name in Korean")


Coverage = Literal["handled", "handoff", "not_covered"]


class CoverageItem(BaseModel):
    number: int
    coverage: Coverage = Field(
        description=(
            "handled: the agent's tools resolve it; handoff: in scope but the agent can only "
            "transfer to a person; not_covered: the agent has no tool or policy for it"
        )
    )
    why: str = Field(description="One short sentence")


class CoverageList(BaseModel):
    items: list[CoverageItem]


NAME_PROMPT = """You name one cluster of customer messages to an online shop, found by
clustering. Read the examples and give the intent they share."""

COVERAGE_PROMPT = """Below is every intent found in an online shop's support inbox. For each,
say whether this agent can handle it. Judge all of them together so that similar intents
(say, two refund clusters) get the same answer.

{agent}"""


def name_clusters(rows: list[dict], labels: list[int]) -> dict[int, ClusterName]:
    path = WORK / "names.json"  # entries from before may carry old coverage fields
    cached = json.loads(path.read_text()) if path.exists() else {}
    model = helper_model().with_structured_output(ClusterName)
    rng = random.Random(SEED)
    names = {}
    for c in sorted(set(labels)):
        members = [r for r, lab in zip(rows, labels, strict=True) if lab == c]
        key = f"{c}:{len(members)}:{members[0]['id']}"
        if key not in cached:
            examples = rng.sample(members, min(15, len(members)))
            text = "\n".join(f"- {r['ko']} ({r['en']})" for r in examples)
            out = model.invoke([("system", NAME_PROMPT), ("human", text)])
            cached[key] = out.model_dump()
            path.write_text(json.dumps(cached, ensure_ascii=False, indent=1))
        names[c] = ClusterName.model_validate(cached[key])
    return names


def judge_coverage(names: dict[int, ClusterName]) -> dict[int, CoverageItem]:
    """One call over all clusters, so similar intents get the same answer."""
    path = WORK / "coverage.json"
    ids = sorted(names)
    listing = "\n".join(f"{i}. {names[i].name_en}" for i in ids)
    if path.exists():
        cached = json.loads(path.read_text())
        if cached.get("listing") == listing:
            return {it["number"]: CoverageItem.model_validate(it) for it in cached["items"]}
    model = helper_model().with_structured_output(CoverageList)
    out = model.invoke([("system", COVERAGE_PROMPT.format(agent=AGENT_CAN)), ("human", listing)])
    items = {it.number: it for it in out.items}
    missing = [i for i in ids if i not in items]
    if missing:
        raise RuntimeError(f"coverage missing for clusters {missing}; run again")
    path.write_text(
        json.dumps(
            {"listing": listing, "items": [items[i].model_dump() for i in ids]},
            ensure_ascii=False,
            indent=1,
        )
    )
    return items


def project_2d(vectors) -> list[list[float]]:
    from sklearn.manifold import TSNE

    points = TSNE(n_components=2, random_state=SEED, init="pca", perplexity=30).fit_transform(
        vectors
    )
    return [[round(float(x), 2), round(float(y), 2)] for x, y in points]


# --- report -------------------------------------------------------------------------


def build_report(
    rows, labels, k, silhouette, names, coverage, points, ari_en, nmi_ko, ari_ko
) -> dict:
    total = len(rows)
    clusters = []
    for c in sorted(set(labels)):
        members = [r for r, lab in zip(rows, labels, strict=True) if lab == c]
        intents = Counter(r["intent"] for r in members)
        top, top_n = intents.most_common(1)[0]
        n, cov = names[c], coverage[c]
        clusters.append(
            {
                "id": c,
                "name_en": n.name_en,
                "name_ko": n.name_ko,
                "size": len(members),
                "share": round(len(members) / total, 4),
                "coverage": cov.coverage,
                "why": cov.why,
                "top_intent": top,
                "purity": round(top_n / len(members), 3),
                "examples": [{"ko": r["ko"], "en": r["en"]} for r in members[:3]],
            }
        )
    clusters.sort(key=lambda c: -c["size"])
    coverage = Counter()
    for c in clusters:
        coverage[c["coverage"]] += c["size"]
    return {
        "source": "Bitext customer support dataset (CDLA-Sharing-1.0), 27 intents",
        "messages": total,
        "embedding_model": EMBED_MODEL,
        "clusters_found": k,
        "true_intents": len({r["intent"] for r in rows}),
        "silhouette_by_k": {str(kk): round(v, 4) for kk, v in silhouette.items()},
        "adjusted_rand_index": {"ko": round(ari_ko, 3), "en": round(ari_en, 3)},
        "normalized_mutual_info_ko": round(nmi_ko, 3),
        "coverage_share": {key: round(v / total, 3) for key, v in coverage.items()},
        "clusters": clusters,
        "points": [{"x": p[0], "y": p[1], "c": lab} for p, lab in zip(points, labels, strict=True)],
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def run(size: int = SAMPLE_SIZE) -> Path:
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    WORK.mkdir(parents=True, exist_ok=True)
    rows = translate(sample_bitext(size))
    truth = [r["intent"] for r in rows]
    ko_vectors = embed([r["ko"] for r in rows], "ko")
    en_vectors = embed([r["en"] for r in rows], "en")
    labels, k, silhouette = cluster(ko_vectors)
    en_labels = cluster(en_vectors, [k])[0]  # same k, to compare languages fairly
    names = name_clusters(rows, labels)
    report = build_report(
        rows,
        labels,
        k,
        silhouette,
        names,
        judge_coverage(names),
        project_2d(ko_vectors),
        ari_en=adjusted_rand_score(truth, en_labels),
        nmi_ko=normalized_mutual_info_score(truth, labels),
        ari_ko=adjusted_rand_score(truth, labels),
    )
    out = RESULTS_DIR / "discovery.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n")
    return out
