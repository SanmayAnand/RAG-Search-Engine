# RAG Search Engine

A movie search engine built from keyword matching to semantic search. Next is chunking. It currently covers the **retrieval** half of RAG; answer generation is not implemented yet.

## Features

- **Keyword search**: an inverted index with lowercasing, punctuation removal, stopword filtering and Porter stemming
- **TF-IDF**: term scoring for individual documents
- **BM25**: ranked keyword search with term saturation and length normalization (`k1=1.5`, `b=0.75`)
- **Semantic search**: cosine similarity over 384-dimensional [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) embeddings

## Setup

Requires Python 3.14+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

### Data

The `data/` folder is not tracked in git, so you need to provide:

- `data/movies.json`, in this format:

  ```json
  {
    "movies": [
      { "id": 1, "title": "Movie title", "description": "Plot summary" }
    ]
  }
  ```

- `data/stopwords.txt`, with one stopword per line

Then generate the cleaned stopword list and build the keyword index:

```bash
uv run --directory cli python -c "from lib.keyword_search import build_stopwords; build_stopwords()"
uv run cli/keyword_search_cli.py build
```

Run `build` before using semantic search too, since it creates the `cache/` folder where embeddings are saved.

## Usage

### Keyword search

```bash
uv run cli/keyword_search_cli.py bm25search "space adventure"
```

```text
1. (1763) Space Ace - Score: 10.65
2. (841) The Adventures of the Galaxy Rangers - Score: 9.52
3. (4946) Titanfall - Score: 9.10
...
```

| Command | Description |
| --- | --- |
| `build` | Build the index and save it to `cache/` |
| `search <query>` | List every movie matching any query term, unranked |
| `bm25search <query>` | Show the top 5 movies ranked by BM25 |
| `tf <doc_id> <term>` | Term frequency in a document |
| `idf <term>` | Inverse document frequency |
| `tfidf <doc_id> <term>` | TF-IDF score |
| `bm25idf <term>` | BM25 IDF score |
| `bm25tf <doc_id> <term> [k1] [b]` | BM25 TF score, with optional tuning parameters |

### Semantic search

```bash
uv run cli/semantic_search_cli.py search "space adventure" --limit 3
```

```text
1. Spaceflight IC-1: An Adventure in Space (score: 0.4406)
2. Adventureland (score: 0.4150)
3. Odyssey 5 (score: 0.4038)
```

Each result also prints the start of its description (omitted above). The first run downloads the model and embeds every movie; later runs reuse the cached embeddings.

| Command | Description |
| --- | --- |
| `search <query> [--limit N]` | Show the top N movies by similarity (default 5) |
| `verify` | Check that the embedding model loads |
| `verify_embeddings` | Load or create the embeddings and print their shape |
| `embed_text <text>` | Preview the embedding for some text |
| `embed_query <query>` | Preview the embedding for a query |

> Embeddings are only rebuilt when the number of movies changes. If you edit existing entries, delete `cache/movie_embeddings.npy` to refresh them.

## Project structure

```text
cli/
├── keyword_search_cli.py     # Keyword, TF-IDF and BM25 commands
├── semantic_search_cli.py    # Embedding and semantic search commands
└── lib/
    ├── keyword_search.py     # Inverted index, tokenization and scoring
    ├── sematic_search.py     # Embeddings and cosine similarity
    └── search_utils.py       # Paths, constants and data loading
data/                         # Dataset and stopwords (not tracked)
cache/                        # Generated index and embeddings (not tracked ofc)
```
