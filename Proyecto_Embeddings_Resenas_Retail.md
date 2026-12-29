# Búsqueda semántica de reseñas de moda

## Resumen

Ejemplo de ingeniería de datos e IA aplicada a comercio electrónico. Procesa reseñas de ropa para explorar similitud semántica, recuperar comentarios relacionados y consultar una colección vectorial con filtros por metadatos.

## Qué demuestra

- Lectura y preparación de datos con pandas.
- Generación de embeddings con OpenAI (`text-embedding-3-small`).
- Alternativa local TF-IDF cuando no hay clave de OpenAI o la API no está disponible.
- Búsqueda por distancia coseno y consultas vectoriales con ChromaDB.
- Filtrado de resultados por atributos como rating y edad.
- Visualización exploratoria en 2D con t-SNE y Matplotlib.

## Flujo

1. Lee el CSV de reseñas y elimina registros sin texto.
2. Genera embeddings para las reseñas.
3. Proyecta los vectores en dos dimensiones para exploración visual.
4. Busca reseñas similares a una consulta o tema.
5. Persiste documentos, vectores y metadatos en ChromaDB.
6. Ejecuta consultas simples, múltiples y filtradas.

## Ejecución

Requisitos: Python y las dependencias `openai`, `chromadb`, `matplotlib`, `numpy`, `pandas`, `python-dotenv` y `scikit-learn`.

Coloca el archivo CSV junto al script. Para usar OpenAI, define `OPENAI_API_KEY` en el entorno o en un `.env` local; no publiques ese archivo. Sin clave, el ejemplo usa TF-IDF local.

## Consideraciones técnicas

- La búsqueda con TF-IDF es una alternativa de demostración, no equivale a embeddings semánticos de un modelo neuronal.
- El script reconstruye la colección ChromaDB con el nombre configurado cada vez que se ejecuta.
- La proyección t-SNE es exploratoria: las distancias en 2D no deben interpretarse como una evaluación rigurosa de calidad.
- Las llamadas a OpenAI pueden generar cargos según uso y precios vigentes.

## Tecnologías

Python · OpenAI API · ChromaDB · pandas · scikit-learn · TF-IDF · t-SNE
