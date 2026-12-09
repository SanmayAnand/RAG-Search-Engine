from lib.search_utils import (
    load_movies, 
    load_stopwords,
    CACHE_PATH
    )
import string
from nltk.stem import PorterStemmer
from collections import defaultdict

stemmer = PorterStemmer()

class InvertedIndex:
    def __init__(self):
        self.index=defaultdict(set) # map token: doc ids
        self.docmap={} # map doc id: doc
        self.index_path=CACHE_PATH/'index.pkl'
        self.docmap_path=CACHE_PATH/'docmap.pkl'

    def __add_document(self, doc_id, text):
        tokens=tokenize_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)

    def get_documents(self, term):
        return sorted(list(self.index[term]))
    
    def build():
        pass

    def save():
        pass


def clean_text(text):
    text= text.lower()
    text=text.translate(str.maketrans("","",string.punctuation))
    return text


def stopwords_cleaning():
    stopwords=load_stopwords()
    for i,stopword in enumerate(stopwords):
        stopwords[i]=clean_text(stopword)
    return stopwords
            

def tokenize_text(text,stopwords):
    text=clean_text(text)
    res=[]
    def _filter(tok):
        if tok and tok not in stopwords:
            return True
        return False
    for tok in text.split():
        if _filter(tok):
            tok=stemmer.stem(tok)
            res.append(tok)
    return res

def has_matching_token(query_toks, movie_toks):
    for query_tok in query_toks:
        for movie_tok in movie_toks:
            if query_tok in movie_tok:
                return True
    return False

def search_command(query,n_results):
    movies=load_movies()
    stopwords=stopwords_cleaning()
    res=[]
    query_tokens=tokenize_text(query,stopwords)
    for movie in movies:
        movie_tokens=tokenize_text(movie['title'],stopwords)
        if has_matching_token(query_tokens,movie_tokens):
            res.append(movie)
        if len(res)==n_results:
            break
    return res