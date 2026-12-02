"""Retrieval eval: does search put the passage holding the answer in the top k?

Needs the indexed papers (see README "Use"). Run inside the app container:
    docker compose exec app python eval_retrieval.py          # report
    docker compose exec app python eval_retrieval.py --check  # how many chunks match each needle (sanity check)

Each case: question, source PDF, needles (any one marks a chunk as holding the answer; compared on
letters and digits only, on the chunk text without its generated context), and optionally kind="figure". Add your own real questions over time.
"""
import re
import sys
import unicodedata

import rag

CASES = [
    # Adam
    ("Pourquoi Adam applique-t-il une correction de biais ?", "adam.pdf", ["We wish to know how E[vt]", "3 INITIALIZATION BIAS CORRECTION"]),
    ("Why does Adam apply a bias correction?", "adam.pdf", ["We wish to know how E[vt]", "3 INITIALIZATION BIAS CORRECTION"]),
    ("Quelles sont les valeurs par défaut de β1, β2 et ε dans Adam ?", "adam.pdf", ["β1 = 0.9"]),
    ("Qu'est-ce qu'AdaMax ?", "adam.pdf", ["ADAMAX"]),
    # AdamW
    ("Pourquoi la régularisation L2 n'est-elle pas équivalente au weight decay avec Adam ?", "adamw.pdf", ["not identical", "not equivalent"]),
    ("Qu'est-ce qu'AdamWR ?", "adamw.pdf", ["AdamWR"]),
    # Lion
    ("Quelle est la règle de mise à jour de Lion ?", "lion.pdf", ["sign("]),
    ("Pourquoi Lion utilise-t-il moins de mémoire qu'Adam ?", "lion.pdf", ["only keeps track of the momentum"]),
    ("Quel learning rate utiliser avec Lion par rapport à AdamW ?", "lion.pdf", ["3-10x smaller"]),
    # SGDR
    ("Comment le learning rate évolue-t-il dans SGDR ?", "sgdr.pdf", ["cosine annealing"]),
    ("À quoi sert le paramètre T_mult dans SGDR ?", "sgdr.pdf", ["by a factor of Tmult at every restart"]),
    # Transformer
    ("Combien de têtes d'attention utilise le Transformer de base ?", "transformer.pdf", ["h = 8"]),
    ("Why are dot products scaled by 1/sqrt(d_k) in attention?", "transformer.pdf", ["grow large in magnitude"]),
    ("Comment le Transformer encode-t-il la position des mots ?", "transformer.pdf", ["sine and cosine functions"]),
    # ResNet
    ("Pourquoi un réseau plain de 56 couches est-il moins bon qu'un de 20 couches ?", "resnet.pdf", ["deeper network has higher training error"]),
    ("Qu'est-ce qu'un bloc bottleneck dans ResNet ?", "resnet.pdf", ["bottleneck"]),
    ("Que montre la Figure 1 de ResNet ?", "resnet.pdf", ["Figure 1"], "figure"),
    # DQN
    ("Pourquoi DQN utilise-t-il un experience replay ?", "dqn.pdf", ["experience replay"]),
    ("Sur combien de jeux Atari DQN a-t-il été évalué ?", "dqn.pdf", ["seven Atari"]),
    # SAC
    ("Quel objectif Soft Actor-Critic maximise-t-il ?", "sac.pdf", ["maximum entropy objective", "maximum entropy reinforcement learning alters"]),
    ("SAC est-il on-policy ou off-policy ?", "sac.pdf", ["off-policy actor-critic", "off-policy maximum entropy actor-critic"]),
    # PPO
    ("Quelle valeur de epsilon PPO utilise-t-il pour le clipping ?", "PPO.pdf", ["ϵ = 0.2"]),
    ("Que montre la Figure 1 du papier PPO ?", "PPO.pdf", ["Figure 1"], "figure"),
    # Chinchilla
    ("Sur combien de tokens Chinchilla a-t-il été entraîné ?", "chinchilla.pdf", ["1.4 trillion"]),
    ("How should model size and training tokens scale with compute according to Chinchilla?", "chinchilla.pdf", ["scaled equally"]),
    ("Quelle taille fait Gopher comparé à Chinchilla ?", "chinchilla.pdf", ["280B"]),
    ("Que montrent les courbes IsoFLOP de Chinchilla ?", "chinchilla.pdf", ["IsoFLOP"], "figure"),
]


def norm(text: str) -> str:
    """Letters and digits only: ignores case, ligatures (ﬁ), line-break hyphens ("en- tropy") and spacing."""
    return re.sub(r"[^\w]|_", "", unicodedata.normalize("NFKC", text).lower())


def holds_answer(text: str, meta: dict, src: str, needles: list[str], kind: str | None) -> bool:
    return (meta["source"] == src and (kind is None or meta.get("kind") == kind)
            and any(norm(n) in norm(rag.strip_context(text, meta)) for n in needles))


def check():
    for q, src, needles, *kind in CASES:
        got = rag.store().get(where={"source": src})
        n = sum(holds_answer(t, m, src, needles, kind[0] if kind else None) for t, m in zip(got["documents"], got["metadatas"]))
        print(f"{n:3} matching chunks  {q}")


def report(n: int = 30, ks=(1, 3, 6, 10)):
    ranks = []
    for q, src, needles, *kind in CASES:
        docs = rag.retrieve(q, n)
        rank = next((i for i, d in enumerate(docs, 1) if holds_answer(d.page_content, d.metadata, src, needles, kind[0] if kind else None)), None)
        ranks.append(rank)
        print(f"{'✓' if rank and rank <= 6 else '~' if rank and rank <= 10 else '✗'} {str(rank or f'>{n}'):>4}  {q}")
    hits = "  ".join(f"top{k}: {sum(1 for r in ranks if r and r <= k)}/{len(ranks)}" for k in ks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    print(f"\n{hits}  MRR: {mrr:.2f}")


if __name__ == "__main__":
    check() if "--check" in sys.argv else report()
