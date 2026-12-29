"""Proyecto 012: búsqueda semántica de reseñas de ropa con embeddings.

Este ejemplo carga reseñas desde CSV, crea embeddings con OpenAI, los indexa
localmente en ChromaDB y recupera reseñas similares a una consulta en español.
No se hacen solicitudes a la API al importar este módulo.

Requisitos:
    pip install openai chromadb python-dotenv pandas

Configuración:
    Define OPENAI_API_KEY en el entorno o en EMBEDDINGS - GPT/.env.
    No subas el archivo .env al repositorio.

Ejecución desde esta carpeta:
    python Proyecto_Embeddings_012.py

Las solicitudes de embeddings pueden generar cargos según tu cuenta y modelo.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import chromadb
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "womens_clothing_e-commerce_reviews.csv"
CHROMA_PATH = BASE_DIR / "chroma_db_portfolio"
COLLECTION_NAME = "clothing_review_embeddings_012"
EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100


def load_reviews(csv_path: Path = DATA_PATH) -> pd.DataFrame:
    """Carga reseñas válidas y conserva metadatos útiles para filtrar."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"No se encontró el dataset: {csv_path}")

    reviews = pd.read_csv(csv_path)
    required_columns = {"Review Text", "Rating", "Age", "Title", "Division Name", "Class Name"}
    missing = required_columns.difference(reviews.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas en el CSV: {', '.join(sorted(missing))}")

    reviews = reviews.dropna(subset=["Review Text"]).copy()
    reviews["Review Text"] = reviews["Review Text"].astype(str).str.strip()
    reviews = reviews[reviews["Review Text"].ne("")].reset_index(drop=True)
    if reviews.empty:
        raise ValueError("El dataset no contiene reseñas de texto utilizables.")
    return reviews


def create_client() -> OpenAI:
    """Carga la clave desde el entorno o desde un .env local, sin mostrarla."""
    load_dotenv(BASE_DIR / ".env")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            "Falta OPENAI_API_KEY. Configúrala en el entorno o en un .env local."
        )
    return OpenAI()


def embed_texts(client: OpenAI, texts: list[str]) -> list[list[float]]:
    """Genera embeddings por lotes y devuelve los vectores en orden."""
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        response = client.embeddings.create(model=EMBEDDING_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors


def metadata_from_row(row: pd.Series) -> dict[str, Any]:
    """Convierte metadatos CSV a tipos simples compatibles con ChromaDB."""
    return {
        "rating": int(row["Rating"]),
        "age": int(row["Age"]),
        "title": str(row["Title"]),
        "division_name": str(row["Division Name"]),
        "class_name": str(row["Class Name"]),
    }


def index_reviews(
    reviews: pd.DataFrame,
    vectors: list[list[float]],
    *,
    persist_path: Path = CHROMA_PATH,
):
    """Guarda/reemplaza los registros de este dataset en una colección Chroma."""
    if len(reviews) != len(vectors):
        raise ValueError("La cantidad de reseñas y vectores debe coincidir.")

    database = chromadb.PersistentClient(path=str(persist_path))
    collection = database.get_or_create_collection(name=COLLECTION_NAME)
    collection.upsert(
        ids=[f"review-{idx}" for idx in range(len(reviews))],
        documents=reviews["Review Text"].tolist(),
        embeddings=vectors,
        metadatas=[metadata_from_row(row) for _, row in reviews.iterrows()],
    )
    return collection


def search_reviews(
    client: OpenAI,
    collection: Any,
    query: str,
    *,
    limit: int = 5,
    min_rating: int | None = None,
) -> list[dict[str, Any]]:
    """Busca reseñas semánticamente similares, con filtro de rating opcional."""
    query = query.strip()
    if not query:
        raise ValueError("Escribe una consulta de búsqueda no vacía.")
    if limit < 1:
        raise ValueError("limit debe ser un entero positivo.")

    query_vector = embed_texts(client, [query])[0]
    query_args: dict[str, Any] = {
        "query_embeddings": [query_vector],
        "n_results": min(limit, collection.count()),
        "include": ["documents", "metadatas", "distances"],
    }
    if min_rating is not None:
        query_args["where"] = {"rating": {"$gte": min_rating}}

    result = collection.query(**query_args)
    documents = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]
    return [
        {"review": document, "metadata": metadata, "distance": distance}
        for document, metadata, distance in zip(documents, metadatas, distances)
    ]


def main() -> None:
    """Ejecuta el flujo de carga, indexación y búsqueda de demostración."""
    reviews = load_reviews()
    client = create_client()
    texts = reviews["Review Text"].tolist()
    print(f"Reseñas listas: {len(texts):,}. Generando embeddings...")

    vectors = embed_texts(client, texts)
    collection = index_reviews(reviews, vectors)
    print(f"Colección '{COLLECTION_NAME}': {collection.count():,} reseñas indexadas.")

    query = "prenda cómoda, suave y de buena calidad"
    matches = search_reviews(client, collection, query, limit=5, min_rating=4)
    print(f"\nResultados para: {query!r} (rating mínimo: 4)")
    for rank, match in enumerate(matches, start=1):
        metadata = match["metadata"]
        print(
            f"\n{rank}. Rating {metadata['rating']} | {metadata['class_name']} "
            f"| distancia coseno: {match['distance']:.4f}\n   {match['review']}"
        )


if __name__ == "__main__":
    main()
