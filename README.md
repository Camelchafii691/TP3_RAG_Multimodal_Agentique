# TP3 — RAG multimodal et agentique

Ce projet interroge l’article *Attention Is All You Need* par une question, une image ou les deux. L’application s’utilise depuis le terminal de VS Code. Les figures retrouvées peuvent s’ouvrir dans la visionneuse du Mac.

## Préparation sur Mac ou dans VS Code

1. Ouvrir ce dossier dans VS Code.
2. [Télécharger le PDF de NeurIPS](https://papers.neurips.cc/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf), créer le dossier `documents` à la racine du projet et y enregistrer le fichier sous `attention-is-all-you-need.pdf`.
3. Ouvrir un terminal dans VS Code et installer l’environnement Python.

```bash
uv python install 3.11
uv sync --locked
```

Si le PDF est ailleurs ou porte un autre nom, utiliser `--pdf "chemin/vers/le fichier.pdf"` avant la sous-commande. La première indexation télécharge environ 605 Mo de poids OpenCLIP. La commande Ollama télécharge les poids du modèle de réponse séparément.

## Étapes 1 à 3 — Extraire, encoder et indexer

```bash
uv run python agent.py preparer
```

- **Extraction** · PyMuPDF sauvegarde le texte de chaque page et les images visibles. Les groupes de dessins vectoriels détectés sont aussi exportés en PNG. Les légendes proches sont conservées lorsqu’elles sont détectées.
- **Vectorisation** · OpenCLIP ViT-B-32 encode les fragments de texte et les pixels dans le même espace. Les fragments respectent la fenêtre du tokenizer et les embeddings sont normalisés en L2.
- **Indexation** · FAISS conserve les vecteurs dans un index de produit scalaire. Avec des vecteurs unitaires, ce produit donne la similarité cosinus. Les métadonnées contiennent l’identifiant de la source, le SHA-256 du PDF, son type, sa page et, pour une figure, son chemin. Une seconde commande sur le même PDF réutilise l’index. Un PDF modifié donne un autre SHA-256.

Les sorties se trouvent dans `.index_rag/v1-<SHA-256>/`. Dans Finder, utiliser **⌘ + Maj + .** pour afficher les dossiers cachés.

## Étape 4 — Tester la recherche avant le LLM

```bash
uv run python agent.py chercher --texte "scaled dot product attention and softmax" --type texte -k 3
uv run python agent.py chercher --texte "Transformer encoder decoder architecture diagram" --type image -k 3 --ouvrir-images
uv run python agent.py verifier
```

La troisième commande teste aussi une image légèrement modifiée et une requête hybride. Elle affiche les pages, les scores cosinus par modalité et le rang de la figure d’origine. Vérifier manuellement que les passages répondent à la question et que le schéma retrouvé correspond à la figure voulue. La numérotation est celle du fichier PDF utilisé.

La recherche lit les vecteurs dans FAISS et calcule les cosinus exacts avec NumPy. Ce calcul sur le petit corpus du TP évite un conflit OpenMP entre PyTorch et FAISS sur Mac. Une requête hybride fusionne les rangs texte et image. Les scores cosinus individuels restent visibles. Pour une recherche manuelle, copier le chemin d’une figure affichée et le passer à `--image`.

## Étapes 5 et 6 — Brancher l’outil sur l’agent ReAct

Installer [Ollama](https://ollama.com/download) si besoin, puis ouvrir l’application Ollama avant de lancer ces commandes.

```bash
ollama pull qwen3:4b
uv run python agent.py demander "Retrouve le schéma du Transformer, puis explique le rôle de l'encodeur et du décodeur. Cite tes sources." --ouvrir-images
```

- **MIND** · Le LLM reçoit la question et choisit comment utiliser `retriever_tool`.
- **BODY** · L’outil cherche dans FAISS, restitue des passages ou des références de figures et transmet ses résultats au LLM.
- **LangGraph** · Le graphe route une demande d’outil vers le nœud `tools`, renvoie les observations à `mind`, puis se termine lorsque le modèle émet sa réponse finale. Le terminal affiche les appels et les sources récupérées.

Le modèle Ollama utilisé ici travaille sur les passages et les légendes remontés par le retriever. La recherche d’images utilise les pixels via CLIP. Le modèle de réponse reçoit les références des images retrouvées.

## Étape 7 — Valider et documenter

```bash
uv run python -m unittest -v test_rag
uv run python agent.py demander "Identifie le schéma dont cette image est issue. Explique ensuite le rôle du masquage du décodeur en citant la figure et les extraits." --image "CHEMIN_REEL_DE_LA_FIGURE.png" --ouvrir-images
uv run python agent.py demander "Quel GPU précis est utilisé pour exécuter le modèle lors d'une démonstration sur téléphone en 2027 ? Cite une preuve dans l'article."
```

Remplacer le chemin d’exemple par celui imprimé par la recherche. Pour le bilan, noter quels appels l’agent a faits, les modalités récupérées, les pages citées et ce que les sources justifient. Le dernier scénario teste si l’agent reconnaît une information absente. Conserver les résultats de votre exécution réelle.


