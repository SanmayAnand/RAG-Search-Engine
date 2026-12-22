from lib.search_utils import (
    CACHE_PATH,
    load_movies
)

from sentence_transformers import SentenceTransformer
import numpy as np

model_name="all-MiniLM-L6-v2" # 384 dimensional dense

class SemanticSearch:
    def __init__(self):
        self.model = SentenceTransformer(model_name)
        self.embeddings=None
        self.documents=None
        self.document_map={}
        self.embeddings_path=CACHE_PATH/'movie_embeddings.npy'

    def build_embeddings(self,documents):
        self.documents=documents
        self.document_map={}
        movie_strings=[]
        for doc in documents:
            self.document_map[doc['id']]=doc
            movie_strings.append(f"{doc['title']}: {doc['description']}")
        self.embeddings=self.model.encode(movie_strings,show_progress_bar=True)
        np.save(self.embeddings_path,self.embeddings)
        return self.embeddings

    def load_or_create_embeddings(self, documents):
        self.documents=documents
        self.document_map={}
        for doc in documents:
            self.document_map[doc['id']]=doc
        if self.embeddings_path.exists():
            self.embeddings=np.load(self.embeddings_path)
            if len(self.embeddings) == len(documents):
                return self.embeddings
        return self.build_embeddings(documents)

    def generate_embedding(self,text):
        if not text or not text.strip():
            raise ValueError("Must have text to create an embedding")
        return self.model.encode([text])[0]

    def search(self, query, limit):
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
        qry_emb=self.generate_embedding(query)
        similarities=[]
        for doc_emb,doc in zip(self.embeddings,self.documents):
            _similarity=cosine_similarity(doc_emb,qry_emb)
            similarities.append((_similarity,doc))
        similarities.sort(key=lambda x: x[0],reverse=True)
        res=[]
        for sc, doc in similarities[:limit]:
            res.append({'score':sc, 
                        'title':doc['title'],
                        'description':doc['description']
                        })
        return res


def verify_model():
    ss=SemanticSearch()
    print(f"Model loaded: {ss.model}")
    print(f"Max sequence length: {ss.model.max_seq_length}")

def embed_text(text):
    ss=SemanticSearch()
    embedding=ss.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")

def verify_embeddings():
    ss=SemanticSearch()
    documents=load_movies()
    embeddings=ss.load_or_create_embeddings(documents)
    print(f"Number of docs:   {len(documents)}")
    print(
        f"Embeddings shape: {embeddings.shape[0]} vectors in {embeddings.shape[1]} dimensions"
    )

def embed_query_text(query):
    ss=SemanticSearch()
    embedding=ss.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Shape: {embedding.shape}")

def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return dot_product / (norm1 * norm2)

def semantic_search(query,limit=5):
    ss=SemanticSearch()
    movies=load_movies()
    ss.load_or_create_embeddings(movies)
    search_results=ss.search(query,limit)
    for idx, res in enumerate(search_results):
        print(f"{idx+1}. {res['title']} (score: {res['score']:.4f})")
        print(f"  {res['description'][:100]}")