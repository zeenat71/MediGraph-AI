from pathlib import Path

import faiss
import pandas as pd
from sentence_transformers import SentenceTransformer


class RAGRetriever:
    """
    Retrieves semantically similar questions from the
    SIDER knowledge bank and returns their Cypher queries.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        default_top_k: int = 3,
    ):
        self.default_top_k = default_top_k

        # Locate knowledge bank
        excel_path = (
            Path(__file__).resolve().parents[2]
            / "datasets"
            / "Sider_knowledge_bank.xlsx"
        )

        # Load knowledge bank
        self.df = pd.read_excel(excel_path)

        # Validate required columns
        required_columns = [
            "User Question",
            "Cypher Query",
            "Neo4j Response",
            "LLM Finding",
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in self.df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        # Remove rows without questions
        self.df = (
            self.df
            .dropna(subset=["User Question"])
            .reset_index(drop=True)
        )

        if self.df.empty:
            raise ValueError(
                "Knowledge bank contains no valid questions."
            )

        # Load embedding model
        self.model = SentenceTransformer(model_name)

        # Create embeddings
        questions = (
            self.df["User Question"]
            .astype(str)
            .str.strip()
            .tolist()
        )

        embeddings = self.model.encode(
            questions,
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        # Create FAISS index
        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

    def fetch_similar_queries(
        self,
        query: str,
        top_k: int | None = None,
    ) -> list[dict]:
        """
        Retrieve the most similar knowledge-bank questions
        and their corresponding Cypher queries.
        """

        if not query or not query.strip():
            return []

        if top_k is None:
            top_k = self.default_top_k

        if top_k <= 0:
            return []

        top_k = min(top_k, len(self.df))

        # Create query embedding
        query_embedding = self.model.encode(
            [query.strip()],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")

        # Search FAISS
        similarities, indices = self.index.search(
            query_embedding,
            top_k,
        )

        # Build results
        results = []

        for similarity, idx in zip(
            similarities[0],
            indices[0],
        ):
            if idx < 0:
                continue

            row = self.df.iloc[idx]

            results.append(
                {
                    "question": row["User Question"],
                    "cypher": row["Cypher Query"],
                    "similarity": float(similarity),
                }
            )

        return results


rag_retriever = None


def get_rag_retriever() -> RAGRetriever:
    """
    Creates the RAG retriever once and reuses it.
    """

    global rag_retriever

    if rag_retriever is None:
        rag_retriever = RAGRetriever(
            default_top_k=3,
        )

    return rag_retriever