"""Extraction du PDF, embeddings OpenCLIP et recherche FAISS."""

from collections import defaultdict
from functools import cached_property
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import numpy as np

MODELE_CLIP = "ViT-B-32"
POIDS_CLIP = "laion2b_s34b_b79k"
VERSION_INDEX = 1


def normaliser(matrice):
    """Ramène chaque vecteur à une norme L2 égale à 1."""
    matrice = np.ascontiguousarray(matrice, dtype=np.float32)
    normes = np.linalg.norm(matrice, axis=1, keepdims=True)
    if not np.isfinite(matrice).all() or (normes == 0).any():
        raise ValueError("Vecteur d'embedding invalide.")
    return matrice / normes


def fragments(texte, tokenizer, limite=68, recouvrement=8):
    """Découpe le texte original sans dépasser le budget de tokens CLIP."""
    if not 0 <= recouvrement < limite:
        raise ValueError("Le recouvrement doit être inférieur à la limite.")
    mots = texte.split()
    debut = 0
    while debut < len(mots):
        if len(tokenizer.encode(mots[debut])) > limite:
            mot = mots[debut]
            puissance = 1
            while mot:
                fin_mot = min(len(mot), puissance)
                while fin_mot > 1 and len(tokenizer.encode(mot[:fin_mot])) > limite:
                    fin_mot //= 2
                yield mot[:fin_mot]
                mot = mot[fin_mot:]
                puissance = max(2, fin_mot * 2)
            debut += 1
            continue

        bas, haut = debut + 1, min(debut + limite, len(mots))
        while bas < haut:
            milieu = (bas + haut + 1) // 2
            if len(tokenizer.encode(" ".join(mots[debut:milieu]))) <= limite:
                bas = milieu
            else:
                haut = milieu - 1
        yield " ".join(mots[debut:bas])
        if bas == len(mots):
            break
        debut = max(debut + 1, bas - recouvrement)


class EncodeurCLIP:
    def __init__(self):
        import open_clip
        import torch

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.modele, _, self.preparer_image = open_clip.create_model_and_transforms(
            MODELE_CLIP, pretrained=POIDS_CLIP, device=self.device
        )
        self.modele.eval()
        self.tokenizer = open_clip.get_tokenizer(MODELE_CLIP)

    def textes(self, contenus):
        with self.torch.inference_mode():
            tokens = self.tokenizer(contenus).to(self.device)
            vecteurs = self.modele.encode_text(tokens).float().cpu().numpy()
        return normaliser(vecteurs)

    def images(self, chemins):
        from PIL import Image, ImageOps

        lot = []
        for chemin in chemins:
            with Image.open(chemin) as image:
                rgb = ImageOps.exif_transpose(image).convert("RGB")
                carre = ImageOps.pad(rgb, (224, 224), color="white")
                lot.append(self.preparer_image(carre))
        with self.torch.inference_mode():
            vecteurs = self.modele.encode_image(
                self.torch.stack(lot).to(self.device)
            ).float().cpu().numpy()
        return normaliser(vecteurs)

    def requete_texte(self, contenu):
        parties = list(fragments(contenu, self.tokenizer, recouvrement=0))
        if not parties:
            raise ValueError("Écris une requête textuelle.")
        return normaliser(self.textes(parties).mean(axis=0, keepdims=True))


def extraire_pdf(contenu_pdf, dossier):
    """Sauvegarde le texte par page et rend les figures en PNG."""
    import re
    import pymupdf

    dossier.mkdir(parents=True, exist_ok=True)
    pages, images = [], []
    with pymupdf.open(stream=contenu_pdf, filetype="pdf") as document:
        for numero, page in enumerate(document, start=1):
            texte = page.get_text("text", sort=True)
            (dossier / f"page-{numero:03d}.txt").write_text(texte, encoding="utf-8")
            pages.append(texte)

            zones = [
                (pymupdf.Rect(info["bbox"]), "image_pdf")
                for info in page.get_image_info()
                if info["width"] >= 40 and info["height"] >= 40
            ]
            blocs_texte = page.get_text("blocks")
            legendes_tableaux = [
                pymupdf.Rect(bloc[:4])
                for bloc in blocs_texte
                if bloc[6] == 0 and re.match(r"^Table\s+\d+", bloc[4].strip(), re.I)
            ]
            # Un graphique vectoriel peut être absent de la liste des images.
            for region in page.cluster_drawings(x_tolerance=12, y_tolerance=12):
                if region.width < 65 or region.height < 45:
                    continue
                if any(
                    0 <= region.y0 - legende.y1 <= 30
                    and min(region.x1, legende.x1) - max(region.x0, legende.x0) >= 0.8 * region.width
                    for legende in legendes_tableaux
                ):
                    continue
                zones.append((region, "dessin_vectoriel"))

            retenues = []
            blocs = [
                (pymupdf.Rect(bloc[:4]), " ".join(bloc[4].split()))
                for bloc in blocs_texte
                if bloc[6] == 0 and re.match(r"^Figure\s+\d+", bloc[4].strip(), re.I)
            ]
            for zone, nature in zones:
                zone = zone & page.rect
                if zone.is_empty or zone.width < 35 or zone.height < 35:
                    continue
                if any((zone & r).get_area() > 0.8 * min(zone.get_area(), r.get_area()) for r in retenues):
                    continue
                retenues.append(zone)
                possibles = [
                    (boite.y0 - zone.y1, legende)
                    for boite, legende in blocs
                    if -8 <= boite.y0 - zone.y1 <= 58 and min(boite.x1, zone.x1) > max(boite.x0, zone.x0)
                ]
                legende = min(possibles, default=(0, ""), key=lambda p: p[0])[1]
                nom = f"page-{numero:03d}-figure-{len(retenues):02d}.png"
                page.get_pixmap(clip=zone, dpi=144, alpha=False).save(dossier / nom)
                images.append({
                    "type": "image", "page": numero, "image": nom,
                    "nature": nature, "texte": legende,
                })
    return pages, images


class DocumentRAG:
    def __init__(self, pdf, cache=".index_rag"):
        self.pdf = Path(pdf)
        self.pdf_bytes = self.pdf.read_bytes()
        self.document_id = sha256(self.pdf_bytes).hexdigest()
        self.dossier = Path(cache).resolve() / f"v{VERSION_INDEX}-{self.document_id}"

    @cached_property
    def clip(self):
        return EncodeurCLIP()

    @cached_property
    def stockage(self):
        racine = self.dossier.parent
        racine.mkdir(parents=True, exist_ok=True)
        if not self.dossier.exists():
            with tempfile.TemporaryDirectory(dir=racine) as temporaire:
                travail = Path(temporaire) / "index"
                pages, images = extraire_pdf(self.pdf_bytes, travail)
                textes = [
                    {"type": "texte", "page": page, "texte": extrait, "image": None}
                    for page, texte in enumerate(pages, start=1)
                    for extrait in fragments(texte, self.clip.tokenizer)
                ]
                sources = textes + images
                groupes = []
                for ensemble, encoder, valeur in (
                    (textes, self.clip.textes, lambda s: s["texte"]),
                    (images, self.clip.images, lambda s: travail / s["image"]),
                ):
                    for debut in range(0, len(ensemble), 24):
                        groupes.append(encoder([valeur(s) for s in ensemble[debut:debut + 24]]))
                if not sources:
                    raise ValueError("Le PDF ne contient ni texte extractible ni figure détectée.")

                import faiss

                vecteurs = np.concatenate(groupes)
                index = faiss.IndexFlatIP(vecteurs.shape[1])
                index.add(vecteurs)
                for i, source in enumerate(sources, start=1):
                    source["id"] = f"S{i:04d}"
                    source["document_id"] = self.document_id
                faiss.write_index(index, str(travail / "vecteurs.faiss"))
                (travail / "sources.json").write_text(
                    json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                try:
                    travail.rename(self.dossier)
                except OSError:
                    if not self.dossier.is_dir():
                        raise

        import faiss

        sources = json.loads((self.dossier / "sources.json").read_text(encoding="utf-8"))
        index = faiss.read_index(str(self.dossier / "vecteurs.faiss"))
        if index.ntotal != len(sources):
            raise ValueError("L'index et les métadonnées sont incohérents.")
        for source in sources:
            if source["image"]:
                source["image"] = str(self.dossier / source["image"])
        return index, sources

    def rechercher(self, texte="", image=None, k=4, type_resultat="tout"):
        """Classement cosinus, puis fusion de rangs si texte et image sont donnés."""
        if not 1 <= k <= 20 or type_resultat not in {"texte", "image", "tout"}:
            raise ValueError("Choisir k entre 1 et 20 et un type de résultat valide.")
        requetes = {}
        if texte.strip():
            requetes["texte"] = self.clip.requete_texte(texte)
        if image:
            requetes["image"] = self.clip.images([Path(image)])
        if not requetes:
            raise ValueError("Fournis du texte ou une image.")

        index, sources = self.stockage
        # Le corpus tient en mémoire. Le produit scalaire exact évite de lancer
        # le moteur OpenMP de FAISS dans le même processus que PyTorch sur Mac.
        vecteurs = index.reconstruct_n(0, index.ntotal)
        details = defaultdict(dict)
        rangs = defaultdict(float)
        for mode, vecteur in requetes.items():
            scores = vecteurs @ vecteur[0]
            positions = np.argsort(-scores, kind="stable")
            rang = 0
            for pos in positions:
                pos = int(pos)
                if type_resultat != "tout" and sources[pos]["type"] != type_resultat:
                    continue
                rang += 1
                details[pos][mode] = float(np.clip(scores[pos], -1, 1))
                rangs[pos] += 1 / (60 + rang)
        selection = sorted(rangs, key=rangs.get, reverse=True)[:k]
        return [dict(sources[pos], cosinus=details[pos]) for pos in selection]
