"""Tests rapides du découpage, des classements et du routage."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from rag_pdf import DocumentRAG, extraire_pdf, fragments, normaliser


class TokenizerTest:
    def encode(self, texte):
        return list(texte.replace(" ", ""))


class ClipTest:
    def requete_texte(self, _):
        return normaliser([[1, 0]])

    def images(self, _):
        return normaliser([[0, 1]])


class TestRAG(unittest.TestCase):
    def test_decoupage_preserve_les_mots_et_le_budget(self):
        tokenizer = TokenizerTest()
        morceaux = list(fragments("L'attention préserve les mots " + "x" * 30, tokenizer, limite=12, recouvrement=1))
        self.assertTrue(all(0 < len(tokenizer.encode(m)) <= 12 for m in morceaux))
        self.assertIn("L'attention", " ".join(morceaux))
        self.assertEqual(sum(m.count("x") for m in morceaux), 30)

    def test_rangs_cosinus_et_fusion(self):
        import faiss

        with tempfile.TemporaryDirectory() as temporaire:
            pdf = Path(temporaire) / "document.pdf"
            pdf.write_bytes(b"digest stable")
            doc = DocumentRAG(pdf, temporaire)
            doc.clip = ClipTest()
            sources = [
                {"id": "S1", "type": "texte"},
                {"id": "S2", "type": "image"},
                {"id": "S3", "type": "texte"},
                {"id": "S4", "type": "texte"},
                {"id": "S5", "type": "texte"},
            ]
            index = faiss.IndexFlatIP(2)
            index.add(normaliser([[1, 0], [0, 1], [1, 1], [-2, 1], [1, -2]]))
            doc.stockage = index, sources
            self.assertEqual(doc.rechercher(texte="architecture", k=1)[0]["id"], "S1")
            self.assertEqual(doc.rechercher(image="exemple.png", k=1)[0]["id"], "S2")
            self.assertEqual(doc.rechercher(texte="architecture", image="exemple.png", k=1)[0]["id"], "S3")
            self.assertEqual(doc.rechercher(texte="architecture", k=1, type_resultat="image")[0]["id"], "S2")
            self.assertEqual(DocumentRAG(pdf, temporaire).document_id, doc.document_id)
            pdf.write_bytes(b"contenu modifie")
            self.assertNotEqual(DocumentRAG(pdf, temporaire).document_id, doc.document_id)

    @unittest.skipUnless(find_spec("pymupdf"), "PyMuPDF absent")
    def test_extraction_pdf_texte_et_figure_vectorielle(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as temporaire, pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((60, 40), "Transformer")
            page.draw_rect(pymupdf.Rect(60, 100, 220, 210), color=(0, 0, 0), fill=(0, 0.5, 1))
            page.insert_text((60, 232), "Figure 1: Architecture du Transformer")
            pages, figures = extraire_pdf(pdf.tobytes(), Path(temporaire))
            self.assertIn("Transformer", pages[0])
            self.assertEqual(figures[0]["page"], 1)
            self.assertIn("Figure 1", figures[0]["texte"])
            self.assertTrue((Path(temporaire) / figures[0]["image"]).is_file())

    @unittest.skipUnless(find_spec("langgraph"), "LangGraph absent")
    def test_graphe_appelle_le_retriever_puis_conclut(self):
        from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

        from agent import compiler_agent, creer_outil

        class DocumentTest:
            def rechercher(self, **kwargs):
                return [{"id": "S0001", "type": "texte", "page": 2, "texte": "Attention", "cosinus": {"texte": 1.0}}]

        class LLMTest:
            def bind_tools(self, outils):
                self.outil = outils[0].name
                return self

            def invoke(self, messages):
                if isinstance(messages[-1], ToolMessage):
                    return AIMessage(content="Réponse [PDF p. 2, S0001]")
                return AIMessage(content="", tool_calls=[
                    {"name": self.outil, "args": {"requete": "attention"}, "id": "appel-1"}
                ])

        graphe = compiler_agent(LLMTest(), creer_outil(DocumentTest(), None))
        sorties = graphe.invoke({"messages": [HumanMessage("Décris l'attention.")]})["messages"]
        self.assertTrue(any(isinstance(m, ToolMessage) and m.artifact for m in sorties))
        self.assertIn("S0001", sorties[-1].content)


if __name__ == "__main__":
    unittest.main()
