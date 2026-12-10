from lib.search_utils import (
    load_movies, 
    load_stopwords,
    CACHE_PATH
)
import string
import pickle
from nltk.stem import PorterStemmer
from collections import defaultdict, Counter
import os
import sys
import math

stemmer = PorterStemmer()

class InvertedIndex:
    def __init__(self):
        self.index=defaultdict(set) # map token: doc ids
        self.docmap={}              # map doc id: doc
        self.term_frequencies=defaultdict(Counter)
        self.stopwords=stopwords_cleaning()

        self.index_path=CACHE_PATH/'index.pkl'
        self.docmap_path=CACHE_PATH/'docmap.pkl'
        self.term_frequencies_path=CACHE_PATH/'term_frequencies.pkl'

    def __add_document(self, doc_id, text):
        tokens=tokenize_text(text,self.stopwords)
        for token in set(tokens):
            self.index[token].add(doc_id)
        self.term_frequencies[doc_id].update(tokens)

    def get_documents(self, term):
        return sorted(list(self.index[term]))

    def get_tf(self, doc_id, term):
        token=tokenize_single_term(term,self.stopwords)
        return self.term_frequencies[doc_id][token]

    def get_idf(self,term):
        token=tokenize_single_term(term,self.stopwords)
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.index[token])
        idf = math.log((total_doc_count+1)/(term_match_doc_count+1))
        return idf

    def build(self):
        movies=load_movies()
        for movie in movies:
            doc_id=movie['id']
            text= f"{movie['title']} {movie['description']}"
            self.__add_document(doc_id,text)
            self.docmap[doc_id]=movie

    def save(self):
        os.makedirs(CACHE_PATH, exist_ok=True)
        with open(self.index_path,"wb") as f:
            pickle.dump(self.index,f)
        with open(self.docmap_path,"wb") as f:
            pickle.dump(self.docmap,f)
        with open(self.term_frequencies_path,"wb") as f:
            pickle.dump(self.term_frequencies,f)

    def load(self):
        try:
            with open(self.index_path, "rb") as f:
                self.index=pickle.load(f)
            with open(self.docmap_path,"rb") as f:
                self.docmap=pickle.load(f)
            with open(self.term_frequencies_path,"rb") as f:
                self.term_frequencies=pickle.load(f)
        except FileNotFoundError as e:
            print(f"file '{e.filename}' does not exist",file=sys.stderr) 
            sys.exit(1)

def tf_command(doc_id, term):
    idx=InvertedIndex()
    idx.load()
    print(idx.get_tf(doc_id,term))

def idf_command(term):
    idx=InvertedIndex()
    idx.load()
    return idx.get_idf(term)

def tfidf_command(doc_id, term):
    idx=InvertedIndex()
    idx.load()
    tf=idx.get_tf(doc_id,term)
    idf=idx.get_idf(term)
    return tf*idf

def build_command():
    idx=InvertedIndex()
    idx.build()
    idx.save()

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

def tokenize_single_term(term,stopwords):
    tokens=tokenize_text(term,stopwords)
    if len(tokens) != 1:
        raise ValueError(f"Expected a single token, got {len(tokens)}: {tokens}")
    return tokens[0]

def has_matching_token(query_toks, movie_toks):
    for query_tok in query_toks:
        for movie_tok in movie_toks:
            if query_tok in movie_tok:
                return True
    return False

def search_command(query,n_results=5):
    idx=InvertedIndex()
    idx.load()
    stopwords=stopwords_cleaning()
    seen,res=set(),[]
    query_tokens=tokenize_text(query,stopwords)
    for query_tok in query_tokens:
        matching_doc_ids=idx.get_documents(query_tok)
        for matching_doc_id in matching_doc_ids:
            if matching_doc_id in seen:
                continue
            seen.add(matching_doc_id)
            matching_doc=idx.docmap[matching_doc_id]
            res.append(matching_doc)
    return res