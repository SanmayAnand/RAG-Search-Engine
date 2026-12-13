import json
from pathlib import Path

BM25_K1=1.5
BM25_B=0.75

PROJECT_ROOT=Path(__file__).resolve().parents[2]
DATA_PATH=PROJECT_ROOT/'data'
MOVIES_PATH=DATA_PATH/'movies.json'
STOPWORDS_PATH=DATA_PATH/'stopwords.txt'
CLEANED_STOPWORDS_PATH=DATA_PATH/'cleaned_stopwords.txt'

CACHE_PATH = PROJECT_ROOT/'cache'

def load_movies() -> list[dict]:
    with open(MOVIES_PATH,"r") as f:
        data=json.load(f)
    return data['movies']

def load_stopwords():
    with open(STOPWORDS_PATH,"r") as f:
        data=f.read().splitlines()
    return data

def load_cleaned_stopwords():
    with open(CLEANED_STOPWORDS_PATH,"r") as f:
        data=f.read().splitlines()
    return data
    