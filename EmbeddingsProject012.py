"""Embeddings Project 012: búsqueda semántica de reseñas de ropa.

Convierte el flujo del notebook EmbeddingsProject012.ipynb en un script
reproducible: embeddings OpenAI con fallback TF-IDF, similitud coseno,
visualización t-SNE y consultas persistentes con ChromaDB.

Instalación:
    pip install openai chromadb python-dotenv pandas numpy scikit-learn matplotlib

Configura OPENAI_API_KEY en el entorno o en un archivo .env junto al CSV.
Sin clave, el ejemplo usa TF-IDF local. Las llamadas a OpenAI pueden generar
cargos; el fallback local no envía texto a la API.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import chromadb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity

DATASET_NAME = "womens_clothing_e-commerce_reviews.csv"
EMBEDDING_MODEL = "text-embedding-3-small"
COLLECTION_PREFIX = "review_text_012"
BATCH_SIZE = 100
TOPICS = ["quality", "fit", "style", "comfort"]
QUERY_REVIEW = "Absolutely wonderful - silky and sexy and comfortable"
FILTER_QUERY = "prenda cómoda, suave y de buena calidad"


def resolve_base_dir() -> Path:
    """Encuentra el directorio del CSV desde el repo o desde Descargas."""
    script_dir = Path(__file__).resolve().parent
    candidates = [script_dir, script_dir / "EMBEDDINGS - GPT"]
    candidates.extend(script_dir.glob("DS4B-PROJECT-01/*/EMBEDDINGS - GPT"))
    candidates.extend(parent / "EMBEDDINGS - GPT" for parent in script_dir.parents)

    for candidate in candidates:
        if (candidate / DATASET_NAME).is_file():
            return candidate

    raise FileNotFoundError(
        f"No se encontró {DATASET_NAME}. Coloca el CSV en la carpeta del script "
        "o dentro de la carpeta EMBEDDINGS - GPT del proyecto."
    )


BASE_DIR = resolve_base_dir()
DATA_PATH = BASE_DIR / DATASET_NAME
PLOT_PATH = BASE_DIR / "embeddings_2d_portfolio.png"
CHROMA_PATH = BASE_DIR / "chroma_db_portfolio"


def load_reviews(path: Path = DATA_PATH) -> pd.DataFrame:
    """Carga reseñas y valida las columnas utilizadas por el proyecto."""
    reviews = pd.read_csv(path)
    required = {"Review Text", "Rating", "Age", "Title", "Division Name", "Class Name"}
    missing = required.difference(reviews.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {', '.join(sorted(missing))}")

    reviews = reviews.dropna(subset=["Review Text"]).copy()
    reviews["Review Text"] = reviews["Review Text"].astype(str).str.strip()
    reviews = reviews[reviews["Review Text"].ne("")].reset_index(drop=True)
    if reviews.empty:
        raise ValueError("El CSV no contiene reseñas de texto utilizables.")
    return reviews


class EmbeddingBackend:
    """Genera embeddings de OpenAI o usa TF-IDF local como alternativa."""

    def __init__(self, api_key: str | None) -> None:
        self.mode = "openai" if api_key else "local"
        self.client = OpenAI(api_key=api_key) if api_key else None
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=512)
        self.is_fitted = False

    def fit_local(self, texts: list[str]) -> None:
        """Ajusta el fallback local con el corpus y textos de consulta."""
        self.vectorizer.fit(texts)
        self.is_fitted = True

    def create_embeddings(self, texts: str | list[str]) -> list[list[float]]:
        """Devuelve un vector por texto; ante error de API usa TF-IDF para todo."""
        normalized = [texts] if isinstance(texts, str) else texts
        if not normalized:
            return []

        if self.mode == "openai" and self.client is not None:
            try:
                vectors: list[list[float]] = []
                for start in range(0, len(normalized), BATCH_SIZE):
                    batch = normalized[start : start + BATCH_SIZE]
                    response = self.client.embeddings.create(
                        model=EMBEDDING_MODEL,
                        input=batch,
                    )
                    vectors.extend(item.embedding for item in response.data)
                if len(vectors) != len(normalized):
                    raise RuntimeError("La API devolvió una cantidad inesperada de embeddings.")
                return vectors
            except Exception as error:
                self.mode = "local"
                print(
                    "OpenAI no está disponible; se usa TF-IDF local "
                    f"({error.__class__.__name__})."
                )

        if not self.is_fitted:
            raise RuntimeError("Ajusta el vectorizador local antes de generar embeddings.")
        return self.vectorizer.transform(normalized).toarray().astype(float).tolist()


def find_n_closest(
    query_vector: list[float], vectors: list[list[float]], n: int = 3
) -> list[dict[str, float | int]]:
    """Ordena vectores por similitud coseno, de mayor a menor."""
    if not vectors:
        return []
    similarities = cosine_similarity([query_vector], vectors)[0]
    indices = np.argsort(similarities)[::-1][: max(0, n)]
    return [
        {"similarity": float(similarities[index]), "index": int(index)}
        for index in indices
    ]


def visualize_embeddings(vectors: list[list[float]], texts: list[str]) -> None:
    """Guarda una proyección t-SNE reproducible, con muestra acotada."""
    sample_size = min(len(vectors), 2000)
    if sample_size < 3:
        print("Se omite t-SNE: hacen falta al menos 3 reseñas.")
        return

    rng = np.random.default_rng(42)
    indices = np.sort(rng.choice(len(vectors), size=sample_size, replace=False))
    sample = np.asarray([vectors[index] for index in indices])
    perplexity = min(30, sample_size - 1)
    points = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=42,
        init="pca",
    ).fit_transform(sample)

    plt.figure(figsize=(11, 8))
    plt.scatter(points[:, 0], points[:, 1], alpha=0.65, s=14)
    for point_index in range(min(25, sample_size)):
        label = texts[indices[point_index]][:30]
        plt.annotate(label, points[point_index], fontsize=6, alpha=0.8)
    plt.title("Reseñas de ropa: visualización t-SNE de embeddings")
    plt.xlabel("Componente 1")
    plt.ylabel("Componente 2")
    plt.tight_layout()
    plt.savefig(PLOT_PATH, dpi=150)
    plt.close()
    print(f"Gráfico guardado: {PLOT_PATH} ({sample_size:,} reseñas).")


def create_collection(
    reviews: pd.DataFrame,
    vectors: list[list[float]],
    mode: str,
):
    """Persiste los embeddings en una colección Chroma sin borrar otras."""
    database = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = database.get_or_create_collection(
        name=f"{COLLECTION_PREFIX}_{mode}"
    )
    metadatas: list[dict[str, Any]] = []
    for _, row in reviews.iterrows():
        metadatas.append(
            {
                "rating": int(row["Rating"]),
                "age": int(row["Age"]),
                "title": str(row["Title"]),
                "division_name": str(row["Division Name"]),
                "class_name": str(row["Class Name"]),
            }
        )

    collection.upsert(
        ids=[f"review-{index}" for index in range(len(reviews))],
        documents=reviews["Review Text"].tolist(),
        embeddings=vectors,
        metadatas=metadatas,
    )
    return collection


def query_collection(
    collection: Any,
    query_vector: list[float],
    *,
    limit: int = 3,
    min_rating: int | None = None,
    max_age: int | None = None,
) -> list[dict[str, Any]]:
    """Consulta Chroma y permite combinar filtros numéricos de metadatos."""
    count = collection.count()
    if count == 0:
        return []

    filters: list[dict[str, Any]] = []
    if min_rating is not None:
        filters.append({"rating": {"$gte": min_rating}})
    if max_age is not None:
        filters.append({"age": {"$lte": max_age}})

    arguments: dict[str, Any] = {
        "query_embeddings": [query_vector],
        "n_results": min(limit, count),
        "include": ["documents", "metadatas", "distances"],
    }
    if len(filters) == 1:
        arguments["where"] = filters[0]
    elif filters:
        arguments["where"] = {"$and": filters}

    result = collection.query(**arguments)
    return [
        {"review": doc, "metadata": metadata, "distance": distance}
        for doc, metadata, distance in zip(
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]


def main() -> None:
    """Ejecuta carga, similitud, visualización y búsqueda vectorial."""
    load_dotenv(BASE_DIR / ".env")
    reviews = load_reviews()
    review_texts = reviews["Review Text"].tolist()
    all_texts = review_texts + TOPICS + [
        QUERY_REVIEW,
        "Positive Feedback Count",
        "My favorite buy!",
        FILTER_QUERY,
    ]

    backend = EmbeddingBackend(os.getenv("OPENAI_API_KEY"))
    backend.fit_local(all_texts)
    all_vectors = backend.create_embeddings(all_texts)
    review_count = len(review_texts)
    vectors = all_vectors[:review_count]
    topic_vectors = all_vectors[review_count : review_count + len(TOPICS)]
    query_vector = all_vectors[review_count + len(TOPICS)]
    filtered_query = all_vectors[-1]
    print(f"Dataset: {len(review_texts):,} reseñas | proveedor: {backend.mode}")
    print(f"Embeddings: {len(vectors):,} | dimensión: {len(vectors[0])}")

    visualize_embeddings(vectors, review_texts)

    print("\nReseñas más similares por tema:")
    for topic, topic_vector in zip(TOPICS, topic_vectors):
        hits = find_n_closest(topic_vector, vectors, n=3)
        print(f"\n{topic.title()}:")
        for hit in hits:
            print(f"- {review_texts[hit['index']]}")

    similar = find_n_closest(query_vector, vectors, n=3)
    print(f"\nSimilares a {QUERY_REVIEW!r}:")
    for hit in similar:
        print(f"- ({hit['similarity']:.3f}) {review_texts[hit['index']]}")

    collection = create_collection(reviews, vectors, backend.mode)
    print(f"\nChromaDB: {collection.count():,} reseñas indexadas.")
    matches = query_collection(
        collection,
        filtered_query,
        limit=3,
        min_rating=4,
        max_age=40,
    )
    print("\nConsulta ChromaDB (rating >= 4, edad <= 40):")
    for match in matches:
        metadata = match["metadata"]
        print(
            f"- Rating {metadata['rating']} | {metadata['class_name']} "
            f"| distancia {match['distance']:.4f}: {match['review']}"
        )


if __name__ == "__main__":
    main()
