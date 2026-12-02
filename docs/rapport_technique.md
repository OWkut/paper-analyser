# Paper Analyser : rapport technique

*Un RAG local sur des papiers de recherche en ML : ce qu'il fait, comment, et surtout ce qu'on a appris en le construisant.*

Décembre 2026 · ~1 200 lignes de Python (`app/` 870, `ui/` 230, dont ~330 de tests)

---

## 1. Le projet en une page

**But :** poser des questions en français ou en anglais sur un corpus de papiers (PDF) et obtenir des réponses **sourcées** (`[adam.pdf p.3]`), avec les figures, des catégories et des notes.

**Principe du RAG** (*Retrieval-Augmented Generation*) : un LLM ne connaît pas tes PDF. On découpe donc les papiers en morceaux, on retrouve les morceaux pertinents pour la question, puis on les colle dans le prompt. Le modèle répond **à partir de ces extraits seulement**.

```
                 ┌──────────── IMPORT (une fois par papier) ─────────────┐
 PDF ──► texte ──► découpage ──► contexte LLM ──► embedding ──► Chroma (vecteurs)
   │                                                                     ▲
   ├──► pages avec figures ──► modèle de vision ──► description ─────────┤
   └──► début du papier ──► classification ──► Postgres (catégorie)       │
                                                                          │
                 ┌──────────── QUESTION ─────────────────────────────────┐│
 question ──► embedding ──► 40 extraits les plus proches ◄────────────────┘
          ──► reranker ──► k meilleurs (+ figure N si la question en cite une)
          ──► prompt « réponds seulement avec ces extraits » ──► LLM local ou Claude
          ──► réponse + sources ──► Postgres (historique)
```

### Les briques

| Brique | Rôle | Choix |
|---|---|---|
| Extraction PDF | Texte page par page, rendu des pages en image | **PyMuPDF** |
| Découpage | Morceaux de ~1 200 caractères, 200 de chevauchement | LangChain `RecursiveCharacterTextSplitter` |
| Embeddings | Texte → vecteur de sens | **bge-m3** (multilingue) via Ollama |
| Base vectorielle | Recherche des k plus proches voisins (cosinus) | **Chroma** |
| Reranker | Reclasse finement les 40 meilleurs candidats | **bge-reranker-v2-m3** (GPU, `sentence-transformers`) |
| LLM de réponse | Rédige la réponse | **llama3.1:8b** (local) ou **Claude** (API) |
| Modèle de vision | Décrit les figures | **qwen2.5vl:3b** |
| Base relationnelle | Papiers, questions, notes, réglages | **PostgreSQL** |
| API | Import, question, notes, figures | **FastAPI** |
| Interface | Utilisation | **Streamlit** |
| Orchestration | Tout lancer d'un coup, GPU | **Docker Compose** |

### Fichiers

| Fichier | Contenu |
|---|---|
| `app/rag.py` | Tout le cœur : extraction, découpage, contexte, figures, classification, recherche, réponse |
| `app/db.py` | Tables Postgres : `papers`, `queries`, `notes`, `settings` |
| `app/main.py` | Routes HTTP |
| `app/eval_retrieval.py` | Évaluation de la recherche (27 questions) |
| `ui/app.py` | Interface Streamlit, qui ne parle qu'à l'API |
| `docker-compose.yml` | 5 services : ollama, ollama-pull, postgres, app, ui |

---

## 2. Le pipeline d'import en détail

### 2.1 Extraction du texte : le piège des PDF

Un PDF n'est pas du texte : c'est une liste de glyphes positionnés. Deux artefacts abîment les embeddings :

- **Ligatures** : « ﬁ » est **un seul caractère** (U+FB01). « ﬁrst » n'est donc pas le même mot que « first » pour le modèle.
- **Césures** : « en-⏎tropy » est vu comme deux fragments, pas comme « entropy ».

PyMuPDF sait corriger les deux avec des drapeaux (`app/rag.py`, `TEXT_FLAGS`) :

```python
TEXT_FLAGS = (pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES) | pymupdf.TEXT_DEHYPHENATE
```

Sur une seule page de SAC, ça corrige 10 ligatures et 30 césures. Effet secondaire : un vrai trait d'union en fin de ligne disparaît aussi (« off-policy » devient « offpolicy »).

> **Leçon :** regarde le texte extrait avant de chercher à améliorer le modèle. Les défauts d'extraction se propagent silencieusement à tout le reste.

### 2.2 Découpage (*chunking*)

Chaque page est découpée en morceaux d'environ 1 200 caractères (un ou deux paragraphes), avec 200 caractères de chevauchement pour ne pas couper une idée. Le découpage se fait **par page**, pour que chaque extrait porte son numéro de page et puisse être cité.

**Identifiants déterministes :** `<hash du PDF>-<page>-<index>`. Réimporter le même PDF **remplace** ses extraits au lieu de les dupliquer : c'est une opération *idempotente*. Si un nouveau découpage produit moins d'extraits, les anciens en trop sont supprimés.

### 2.3 Contextual Retrieval : la plus grosse amélioration du projet

**Problème observé :** à la question « Pourquoi Adam applique-t-il une correction de biais ? », le passage qui contient la démonstration était au **rang 24**. Cet extrait n'est presque que des formules (`vt = (1 −β2) Σ βt−i 2 · g2 i`), et il ne contient pas les mots « bias correction ». Le titre de section est dans l'extrait *précédent*.

**Solution** (Anthropic, *Contextual Retrieval*, 2024) : à l'import, un LLM écrit 1 à 2 phrases qui situent chaque extrait dans le papier, et ces phrases sont ajoutées devant l'extrait avant le calcul de l'embedding :

> *This chunk is from the paper "ADAM: A Method for Stochastic Optimization" (ICLR 2015), specifically from the section "INITIALIZATION BIAS CORRECTION", where it explains how to correct for the initialization bias…*

Résultat : rang 24 → **rang 3**.

Détails d'implémentation qui comptent :

- **Le papier entier ne tient pas** dans les 4 096 tokens du modèle local. On lui donne le titre et le résumé (1 500 caractères), la page en cours et l'extrait.
- **Ordre du prompt :** le début du papier et la page d'abord, l'extrait en dernier. Ollama réutilise le calcul du *préfixe* commun entre deux extraits de la même page, ce qui accélère.
- **Coût :** ~4 s par extrait sur le GPU, soit **26 min** pour les ~600 extraits des 10 papiers. On ne paie qu'une fois : les contextes sont stockés dans les métadonnées Chroma et réutilisés **seulement si le texte de l'extrait n'a pas changé**. Sans cette vérification, un changement d'extraction aurait gardé des contextes décrivant un autre texte.

### 2.4 Figures : un modèle de vision

Les graphiques portent souvent l'essentiel d'un papier, mais ils sont invisibles pour un RAG texte. Il existe deux familles de solutions :

1. **Décrire en texte, puis indexer** : un VLM écrit une description, qui devient un extrait comme un autre. **C'est le choix retenu**, parce qu'il s'intègre sans rien changer au reste.
2. **Indexer directement l'image des pages** : ColPali (Faysse et al., 2024), VisRAG (Yu et al., 2024). Plus puissant sur les figures, mais il faut un GPU et un index multi-vecteurs.

**Détection :** les pages dont une ligne commence par « Figure N » / « Fig. N », ou qui contiennent une image intégrée. On se fie surtout aux légendes, parce que la plupart des courbes sont **vectorielles** et ne sont pas des images.

**Ce qu'on a appris avec un petit VLM (3B) :**

- La première version du prompt disait « réponds NONE s'il n'y a pas de figure ». Le modèle prenait cette sortie de secours sur une page dense de 7 courbes, en **4 secondes**. Correctif : lui dire que la page contient une figure. *Un petit modèle prend toujours la sortie la plus facile qu'on lui offre.*
- Une grille de petites courbes reste hors de portée d'un modèle 3B qui voit la page entière.

Les descriptions de figures reçoivent aussi un contexte. Sans lui, « Figure 1: Training error… » ne dit pas de quel papier elle vient.

### 2.5 Classification automatique

**Version 1, catégories libres :** le LLM a créé « Optimization » **et** « Optimizers ». Normaliser la casse ne suffisait pas.

**Version 2, liste fixe imposée au décodage :** Ollama et Claude acceptent un **schéma JSON** (*structured outputs*). Avec un `enum`, le modèle **ne peut pas** produire autre chose qu'une des 7 catégories :

```python
CLASSIFY_SCHEMA = {"type": "object",
  "properties": {"category": {"type": "string", "enum": list(CATEGORIES)}, "subcategory": {"type": "string"}},
  "required": ["category", "subcategory"], "additionalProperties": False}
```

**Version 3, avec des définitions :** sans définitions, ResNet était classé dans Optimization (« faciliter l'entraînement »). Avec une ligne par catégorie, les 10 papiers ont la bonne catégorie principale.

**Sous-catégories :** restent libres, avec réutilisation de l'existant. Le modèle 8B oscille entre *trop réutiliser* (DQN dans « Policy Gradient Methods ») et *trop créer*. Un exemple dans le prompt (« Adaptive Methods ») était recopié tel quel pour plusieurs papiers.

> **Leçons :** (1) contraindre la sortie par un schéma plutôt que par des instructions ; (2) un petit modèle **recopie les exemples** du prompt ; (3) le résultat dépend de l'ordre d'import, parce que la liste « existante » grandit au fil de l'import.

Quand une clé Claude est configurée, la classification passe par Claude (sorties structurées, effort `low`). Si Claude échoue, le modèle local prend le relais : l'import ne doit jamais casser à cause d'un service externe.

---

## 3. Le pipeline de question en détail

### 3.1 Embeddings : le bug de langue

**Symptôme :** une question en français sur Adam renvoyait **6 extraits d'AdamW**, et aucun d'Adam.

**Diagnostic :** la même question **en anglais** trouvait adam.pdf p.2 et p.5. Le modèle d'embeddings d'origine, `nomic-embed-text`, n'est entraîné qu'en anglais.

**Correctif :** `bge-m3`, multilingue. Testé d'abord dans une collection jetable : la question en français donne le même classement que la question en anglais.

**Conséquence technique :** des vecteurs produits par deux modèles différents ne sont pas comparables, et n'ont même pas la même dimension (768 contre 1 024). On utilise donc **une collection Chroma par modèle d'embeddings** (`papers-bge-m3`).

> **Leçon :** isole la variable. Le test « même question en anglais » a donné la cause en une minute.

### 3.2 Le paramètre k (« Excerpts to retrieve »)

k = nombre d'extraits passés au LLM. Le modèle **ne voit que ça**.

| k petit | k grand |
|---|---|
| Contexte ciblé | Plus de chances d'inclure le bon passage |
| Risque de rater la réponse | Plus de bruit, plus lent, plus cher |

**Piège :** Ollama utilise par défaut une fenêtre de **4 096 tokens**. Au-delà d'environ 10 extraits (~300 tokens chacun), le prompt est **tronqué par le début, sans avertissement**. On perd alors les consignes et les meilleurs extraits. En local, reste entre 6 et 10. Claude a une fenêtre de 1 M tokens.

### 3.3 Questions sur un numéro de figure

« Que montre la Figure 1 de ResNet ? » ne décrit pas le *contenu* de la figure. La recherche par sens ne la trouve pas : la bonne description n'était même pas dans les 20 descriptions de figures les plus proches.

Solution en deux temps (`retrieve()` dans `app/rag.py`) :

1. **Filtrer sur le texte dans la base** (`where_document={"$contains": "Figure 1"}`) pour n'avoir que les descriptions qui portent ce numéro.
2. **Choisir le bon papier.** La similarité ne fait pas le lien entre « ResNet » et le titre « Deep Residual Learning… », ni entre « PPO » et « Proximal Policy Optimization ». En revanche, la recherche normale renvoie presque uniquement des extraits du bon papier. On prend donc la figure du papier **majoritaire** dans ces résultats.

> **Leçon :** la recherche par sens est mauvaise pour les références *exactes* : numéros, noms propres, acronymes. Il faut alors un mécanisme exact à côté.

### 3.4 Reranker : relire les candidats

La recherche par vecteurs compare deux vecteurs calculés **séparément** : la question d'un côté, l'extrait de l'autre. Un **reranker** (*cross-encoder*) lit la question **et** l'extrait **ensemble**, et donne un score de pertinence. C'est beaucoup plus fin, mais trop lent pour 660 extraits : on l'applique aux **40 meilleurs candidats** de la recherche par vecteurs, et on garde les k premiers.

- **Modèle :** `BAAI/bge-reranker-v2-m3`, multilingue, de la même famille que les embeddings.
- **Pourquoi 40 candidats :** les cas difficiles avaient leur bon passage vers le rang 30.
- **Figures :** le reranker ne distingue pas « Figure 1 » de « Figure 4 », donc la figure trouvée par numéro (§3.3) reste en tête, sans être reclassée.

**Vitesse, mesurée :**

| Où | Reranking de 40 candidats |
|---|---|
| CPU (16 cœurs) | **35 s** par question (44 s au pire) : inutilisable |
| GPU, fp16 | **0,7 s** (1,1 s au pire) |

**Décomposition d'une question (GPU) :** embedding et recherche 3,5–4,7 s, reranking 0,7 s, **génération llama3.1:8b 19–23 s**. Le reranker n'est donc pas le goulot. C'est la génération, avec des extraits plus longs depuis l'ajout des contextes (~7 900 caractères de prompt pour 6 extraits).

**Mémoire vidéo partagée :** le reranker occupe ~1,4 Go, à côté d'Ollama, sur 6 Go. Pendant les mesures, un deuxième processus a manqué de mémoire (`CUDA out of memory`). Si Ollama occupe tout, par exemple pendant un import qui charge le modèle de vision, la question se fait **sans reranking** (ordre des vecteurs) au lieu d'échouer. Ça reste une dégradation silencieuse, signalée seulement dans les logs.

**Coût côté Docker :** PyTorch avec CUDA fait passer l'image de l'API à **6,7 Go**, et le modèle (~2 Go) est mis en cache dans un volume.

> **Leçon :** le reranker est le gain qu'on cite souvent après les embeddings, et ici il a corrigé exactement les cas où le bon passage existait mais arrivait trop loin. Il n'est utilisable qu'avec un GPU.

### 3.5 Génération : local ou Claude

Le prompt système impose : répondre **uniquement** à partir des extraits, citer `[fichier p.N]`, dire si l'information manque, écrire les maths en LaTeX.

**Ce qu'on a observé avec llama3.1:8b**, sur « Pourquoi Adam corrige-t-il le biais ? » :

| Étape | Recherche | Réponse |
|---|---|---|
| Avant le contexte | Bon passage absent | Vague (« peut affecter la convergence ») |
| Avec k = 10 | Partiel | Honnête (« la section 3 n'est pas fournie »), mauvaise page citée |
| Avec le contexte | Section 3 présente | Cite p.3, parle de β₂ proche de 1… mais **ne dit pas que les moments sont initialisés à zéro**, et présente la définition de vₜ comme si c'était la correction |

> **Leçon :** séparer les deux problèmes. Une fois la recherche réglée, les erreurs restantes viennent du **générateur**. Un 8B trouve le bon passage mais l'explique mal. Pour progresser encore, il faut un meilleur modèle, pas une meilleure recherche.

---

## 4. Mesurer : l'évaluation de la recherche

### 4.1 Le principe

`app/eval_retrieval.py` contient 27 questions sur les 10 papiers : faits précis, mécanismes, figures, en français et en anglais. Pour chacune, on sait quel extrait contient la réponse, repéré par une phrase-témoin (*needle*). Le script donne :

- le **rang** du premier bon extrait ;
- **top-k** : combien de questions ont un bon extrait dans les k premiers ;
- **MRR** (*Mean Reciprocal Rank*) : moyenne de 1/rang. 1 = toujours premier, 0,5 = en moyenne deuxième.

```bash
docker compose exec app python eval_retrieval.py          # rapport
docker compose exec app python eval_retrieval.py --check  # combien d'extraits correspondent à chaque needle
```

### 4.2 Les pièges de l'évaluation, tous rencontrés

1. **Needle trop banale.** « off-policy » apparaît dans 19 extraits de SAC, donc le test est trop facile. `--check` signale les needles qui correspondent à plus de ~5 extraits ; on les remplace par des phrases précises.
2. **Faux échecs dus au format.** « 1.4 Trillion » contre « 1.4 trillion » (casse), « off-⏎policy » (césure), « ﬁ » (ligature). Solution : comparer seulement les lettres et chiffres, après normalisation Unicode (NFKC).
3. **Fuite du contexte.** Le contexte généré par le LLM peut contenir la needle (« …explains the maximum entropy objective »). L'extrait serait alors compté juste alors que son *texte* ne contient pas la réponse. On compare donc sur le texte **sans** le contexte (`strip_context`).
4. **Trop peu de questions.** Sur 6 questions, BM25 semblait inutile. Sur 27, on ne sait toujours pas trancher finement. Il faudrait 30 à 50 **vraies** questions d'utilisateur.

> **Leçon :** une partie des « améliorations » mesurées était en fait des **corrections du test**. Toujours lire les échecs un par un avant de croire un chiffre.

### 4.3 L'historique des mesures

**6 questions :**

| Configuration | Top 6 |
|---|---|
| Vecteurs seuls (bge-m3) | 4/6 |
| Contexte + BM25 | 5/6 |
| **Contexte seul** | **6/6** |

BM25 n'apportait rien sur ce jeu, coûtait ~1 s par question (réécriture en anglais) et a fait reculer une question. **Retiré.**

**27 questions :**

| Étape | Top 1 | Top 6 | MRR | Nature du changement |
|---|---|---|---|---|
| Premier passage | 9 | 16 | 0,42 | — |
| Casse ignorée + contexte sur les figures | 13 | 18 | 0,55 | test + système |
| Normalisation lettres/chiffres | 14 | 20 | 0,60 | **test seulement** |
| Recherche par numéro de figure | 16 | **22** | 0,67 | système |
| Nettoyage du texte (ligatures, césures) | 13 | 21 | 0,59 | système : **pas de gain**, léger recul |
| **Reranker** (bge-reranker-v2-m3, 40 candidats, figure gardée en tête) | 14 | **23** | **0,67** | système (top 3 : 22, top 10 : 25) |

**Le nettoyage n'a rien apporté à la recherche.** Le texte est objectivement plus propre (1 ligature et 0 césure restantes sur 664 extraits), mais Lion et le Transformer restent au rang 30, et le score recule un peu (Adam passe du rang 3 au rang 5). Deux explications probables :
- Les embeddings tolèrent mieux les ligatures et les césures qu'on ne le pensait.
- Tous les contextes ont été regénérés et sont formulés un peu différemment. Sur 27 questions, ces variations pèsent autant que l'effet recherché : une différence d'une ou deux questions reste dans le bruit.

On garde quand même le nettoyage, parce que le LLM lit et cite un texte plus juste.

**Ce que le reranker a corrigé** (rang avant → après) : Lion, mémoire (30 → 2), IsoFLOP (25 → 2), ResNet 56 couches (9 → 1), SGDR T_mult (17 → 7). Aucun autre correctif n'avait réglé ces cas.

**Échecs restants :**
- **Transformer (positions) :** rang 24.
- **SGDR (évolution du learning rate) :** rang 17. Le haut du classement est occupé par du texte de graphiques (« 5 10 15 20 Epochs Top-1 test error »).

---

## 5. Infrastructure et exploitation

### 5.1 GPU

- **Laptop RTX 4050, 6 Go de VRAM.** Il faut `nvidia-container-toolkit` **et** `nvidia-ctk runtime configure --runtime=docker`, puis le bloc `deploy.resources.reservations.devices` dans Compose.
- **Gains mesurés :** import de PPO (figures comprises) de **7 min 40 à 2 min 30**, une question de plusieurs dizaines de secondes à **~7 s**.
- **6 Go, c'est juste.** llama3.1:8b tient à 86 % sur le GPU, le reste déborde sur le CPU. Les trois modèles (texte, embeddings, vision) ne tiennent pas ensemble, donc Ollama les **charge et décharge** à tour de rôle, et chaque changement coûte quelques secondes.

### 5.2 Les caches, ou comment rendre les réimports quasi gratuits

| Cache | Clé | Invalidation |
|---|---|---|
| Extraits | id déterministe (hash du PDF) | Remplacés à chaque import ; les orphelins sont supprimés |
| Contexte d'un extrait | id + **texte identique** | Texte changé → nouveau contexte |
| Description de figure | id `<hash>-<page>-fig` | Jamais (le VLM est lent) |
| Collection Chroma | nom du modèle d'embeddings | Nouveau modèle → nouvelle collection |

Résultat : premier import des 10 papiers ≈ 26 min ; réimport ≈ 2 min.

### 5.3 Claude : ce qu'il faut savoir

- **Abonnement claude.ai ≠ API.** Les crédits Pro/Max ne s'appliquent pas à l'API (platform.claude.com, facturation au token). Une app tierce ne peut pas utiliser un abonnement claude.ai. D'où une **clé API**, collée dans l'interface, vérifiée auprès d'Anthropic, stockée dans Postgres et jamais renvoyée par l'API.
- **Vérifier une clé ne prouve pas qu'on peut l'utiliser.** `models.list()` est gratuit, donc une clé valide sur un compte **sans crédit** passe la vérification puis échoue à la première question.
- **Afficher les erreurs.** La première version transformait l'erreur d'Anthropic en « 500 Internal Server Error ». Elle renvoie maintenant le message d'origine (« Your credit balance is too low… »).
- **Coût estimé par question** (6 extraits, ~2 000 tokens en entrée) : Opus 5.5 ~2 à 5 centimes, Sonnet 5.5 ~1 à 2,5. La *réflexion* du modèle est facturée comme de la sortie, et c'est elle qui domine le coût. Ce sont des estimations, pas des mesures.
- **Refus :** l'option `fallbacks: "default"` relance automatiquement sur un autre modèle si Claude décline pour une raison de sécurité.

---

## 6. Les leçons, en bref

1. **Diagnostique avant de corriger.** Chaque gros gain vient d'un diagnostic précis : la langue (§3.1), la position du titre de section (§2.3), le numéro de figure (§3.3).
2. **Sépare recherche et génération.** Si le bon passage n'est pas retrouvé, aucun LLM ne répondra bien. S'il l'est et que la réponse reste mauvaise, c'est le LLM.
3. **Mesure, et méfie-toi de ta mesure.** Une partie des progrès venait de corrections du *test*. Lis les échecs.
4. **Teste une idée « reconnue » sur tes données.** BM25 est un classique ; ici il n'apportait rien. On l'a mesuré, puis retiré. Même chose pour le nettoyage du texte : correct en théorie, sans effet mesurable sur la recherche.
5. **Contrains la sortie des petits modèles** par un schéma plutôt que par des instructions, et ne leur donne ni sortie de secours ni exemple à recopier.
6. **Attention aux limites silencieuses :** contexte tronqué par Ollama, erreur 500 générique, crédit vide derrière une clé valide, mémoire vidéo partagée.
7. **Fais un cache dont la clé est le contenu,** pas seulement l'identifiant.
8. **Choisis l'outil local ou distant tâche par tâche :** embeddings, figures et contextes en local (gratuit, privé, gros volume) ; réponse et classement avec Claude si on veut la qualité.

---

## 7. Limites connues et pistes

| Limite | Piste |
|---|---|
| Réponses du 8B imprécises, franglais | Claude, ou un modèle local plus gros (la VRAM limite) |
| Texte des graphiques qui pollue la recherche (SGDR) | Écarter les extraits presque tout en chiffres, sans jeter les tableaux |
| Questions qui nomment une figure sans numéro (« courbes IsoFLOP ») | Reranker, ou recherche par mots-clés limitée aux figures |
| Génération lente (~20 s) et imprécise avec le 8B | Claude pour la réponse ; limiter la longueur des contextes |
| VRAM de 6 Go partagée entre Ollama et le reranker | Si la mémoire manque, la question se fait sans reranking (logs seulement). Un GPU plus gros ou un reranker plus petit |
| Modèle multilingue : peut-être un peu moins précis sur l'anglais | Tester modèle anglais + traduction de la question (*translate-test*, Artetxe et al., 2023) |
| Figures décrites page entière | Découper chaque figure avant de la décrire ; VLM plus gros sur GPU |
| Sous-catégories instables | Classification avec Claude, ou correction manuelle dans l'UI |
| Évaluation de 27 questions écrites par le développeur | Ajouter de vraies questions d'utilisateur |
| Pas d'authentification, clé API en clair dans Postgres | Acceptable en local (`127.0.0.1`) ; à revoir avant toute exposition réseau |

---

## 8. Glossaire

| Terme | Définition |
|---|---|
| **RAG** | Retrieval-Augmented Generation : retrouver des passages, puis faire répondre un LLM à partir d'eux |
| **Chunk / extrait** | Morceau de document indexé séparément |
| **Embedding** | Vecteur numérique représentant le sens d'un texte ; deux textes proches ont des vecteurs proches |
| **Similarité cosinus** | Mesure d'angle entre deux vecteurs, utilisée pour « le plus proche » |
| **top-k** | Les k résultats les mieux classés |
| **MRR** | Mean Reciprocal Rank : moyenne de 1/rang du premier bon résultat |
| **Contextual Retrieval** | Ajouter à chaque extrait un court contexte généré par un LLM avant l'indexation |
| **BM25** | Classement par mots-clés (fréquence des termes, pondérée par leur rareté) |
| **RRF** | Reciprocal Rank Fusion : fusion de plusieurs classements par Σ 1/(60 + rang) |
| **Reranker** | Modèle qui re-trie finement une courte liste de candidats |
| **VLM** | Vision-Language Model : modèle qui lit des images et écrit du texte |
| **Structured outputs** | Forcer un modèle à produire un JSON conforme à un schéma, contraint pendant le décodage |
| **Fenêtre de contexte (`num_ctx`)** | Nombre maximum de tokens qu'un modèle lit d'un coup |
| **Cache de préfixe** | Réutilisation du calcul d'un début de prompt identique entre deux requêtes |
| **Idempotent** | Qu'on peut relancer sans effet supplémentaire (réimporter = même état) |

---

## 9. Commandes utiles

```bash
docker compose up -d                                     # tout lancer (GPU requis par le service ollama)
docker compose logs app --since 10m                      # erreurs de l'API
docker compose exec ollama ollama ps                     # modèles chargés, répartition CPU/GPU
docker compose exec app python eval_retrieval.py         # qualité de la recherche
docker compose run --rm --no-deps app pytest -q          # tests API (16)
docker compose run --rm --no-deps ui pytest -q           # tests UI (2)
curl -X POST localhost:8001/ingest/folder                # (ré)indexer ./papers
VISION_MODEL= docker compose up -d                       # désactiver les figures
```
