from lib.search_utils import (
    load_movies, 
    load_stopwords,
    load_cleaned_stopwords,
    CACHE_PATH,
    CLEANED_STOPWORDS_PATH,
    BM25_K1,
    BM25_B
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
        self.doc_lengths={}
        self.index_path=CACHE_PATH/'index.pkl'
        self.docmap_path=CACHE_PATH/'docmap.pkl'
        self.term_frequencies_path=CACHE_PATH/'term_frequencies.pkl'
        self.doc_lengths_path=CACHE_PATH/'doc_lengths.pkl'

    def __add_document(self, doc_id, text):
        tokens=tokenize_text(text)
        for token in set(tokens):
            self.index[token].add(doc_id)
        self.term_frequencies[doc_id].update(tokens)
        self.doc_lengths[doc_id]=len(tokens)

    def __get_avg_doc_length(self) -> float:
        lengths=list(self.doc_lengths.values())
        if len(lengths)==0:
            return 0.0
        sum=0
        for l in lengths:
            sum+=l
        return sum/len(lengths)

    def get_documents(self, term):
        return sorted(list(self.index[term]))

    def get_tf(self, doc_id, term):
        token=tokenize_single_term(term)
        return self.term_frequencies[doc_id][token]

    def get_idf(self,term):
        token=tokenize_single_term(term)
        total_doc_count = len(self.docmap)
        term_match_doc_count = len(self.index[token])
        idf = math.log((total_doc_count+1)/(term_match_doc_count+1))
        return idf

    def get_tfidf(self,doc_id,term):
        tf=self.get_tf(doc_id,term)
        idf=self.get_idf(term)
        return tf*idf

    def get_bm25_idf(self, term: str) -> float:
        token=tokenize_single_term(term)
        N=len(self.docmap)
        df = len(self.index[token])
        bm25_idf=math.log((N - df + 0.5) / (df + 0.5) + 1)
        return bm25_idf

    def get_bm25_tf(self,doc_id,term,k1=BM25_K1,b=BM25_B):
        tf=self.get_tf(doc_id,term)
        doc_length=self.doc_lengths[doc_id]
        avg_doc_length=self.__get_avg_doc_length()
        if avg_doc_length>0:
            length_norm=1-b+b*(doc_length/avg_doc_length)
        else:
            length_norm=1
        bm25_tf=(tf * (k1 + 1)) / (tf + k1*length_norm)
        return bm25_tf

    def get_bm25(self,doc_id,term):
        bm25tf=self.get_bm25_tf(doc_id,term)
        bm25idf=self.get_bm25_idf(term)
        bm25score=bm25idf*bm25tf
        return bm25score

    def bm25_search(self,query,limit=5):
        query_tokens=tokenize_text(query)
        scores={}
        for doc_id in self.docmap:
            score=0
            for token in query_tokens:
                score+=self.get_bm25(doc_id,token)
            scores[doc_id]=score
        def _key(x): return x[1]
        dec_scores=sorted(scores.items(),key=lambda item: item[1],reverse=True)
        results=dec_scores[:limit]
        format_results=[]
        for doc_id, score in results:
            title=self.docmap[doc_id]['title']
            format_results.append(
                {
                    "doc_id":doc_id,
                    "title":title,
                    "score":score
                }
            )
        return format_results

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
        with open(self.doc_lengths_path,"wb") as f:
            pickle.dump(self.doc_lengths,f)

    def load(self):
        try:
            with open(self.index_path, "rb") as f:
                self.index=pickle.load(f)
            with open(self.docmap_path,"rb") as f:
                self.docmap=pickle.load(f)
            with open(self.term_frequencies_path,"rb") as f:
                self.term_frequencies=pickle.load(f)
            with open(self.doc_lengths_path,"rb") as f:
                self.doc_lengths=pickle.load(f)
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

def bm25_idf_command(term):
    idx=InvertedIndex()
    idx.load()
    bm25_idf=float(idx.get_bm25_idf(term))
    return bm25_idf

def bm25_tf_command(doc_id,term,k1=BM25_K1,b=BM25_B):
    idx=InvertedIndex()
    idx.load()
    term_token=tokenize_single_term(term)
    bm25_tf=idx.get_bm25_tf(doc_id,term_token,k1,b)
    return bm25_tf

def tfidf_command(doc_id, term):
    idx=InvertedIndex()
    idx.load()
    return idx.get_tfidf(doc_id,term)

def bm25_search_command(query):
    idx=InvertedIndex()
    idx.load()
    return idx.bm25_search(query)

def build_command():
    idx=InvertedIndex()
    idx.build()
    idx.save()

def build_stopwords():
    stopwords=load_stopwords()
    cleaned=[clean_text(word) for word in stopwords if word.strip()]
    with open(CLEANED_STOPWORDS_PATH,"w") as f:
        f.write("\n".join(cleaned)+"\n")

def clean_text(text):
    text= text.lower()
    text=text.translate(str.maketrans("","",string.punctuation))
    return text

def tokenize_text(text):
    stopwords=load_cleaned_stopwords()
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

def tokenize_single_term(term):
    tokens=tokenize_text(term)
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
    seen,res=set(),[]
    query_tokens=tokenize_text(query)
    for query_tok in query_tokens:
        matching_doc_ids=idx.get_documents(query_tok)
        for matching_doc_id in matching_doc_ids:
            if matching_doc_id in seen:
                continue
            seen.add(matching_doc_id)
            matching_doc=idx.docmap[matching_doc_id]
            res.append(matching_doc)
    return res
