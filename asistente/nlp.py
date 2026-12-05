import json
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
from nltk.stem import SnowballStemmer
from nltk.tokenize import RegexpTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

SEED = 42
ROOT = Path(__file__).parent
TOKENIZER = RegexpTokenizer(r"\w+")
STEMMER = SnowballStemmer("spanish")


def normalizar(texto):
    return "".join(
        letra for letra in unicodedata.normalize("NFD", texto.lower())
        if not unicodedata.combining(letra)
    )


STOPWORDS = {normalizar(x) for x in (ROOT / "stopwords_es.txt").read_text(encoding="utf-8").splitlines()}
STOPWORDS -= {"no", "ni", "sin", "donde", "cuando", "cuanto", "como", "que"}


def preprocesar(texto):
    return [STEMMER.stem(token) for token in TOKENIZER.tokenize(normalizar(texto))
            if token not in STOPWORDS]


def corpus():
    data = json.loads((ROOT / "corpus.json").read_text(encoding="utf-8"))
    return [(frase, etiqueta) for etiqueta, frases in data.items() for frase in frases]


def particiones():
    filas = corpus()
    return train_test_split(filas, test_size=.20, stratify=[x[1] for x in filas], random_state=SEED)


@lru_cache(maxsize=1)
def modelo_textual():
    train, _ = particiones()
    modelo = Pipeline([
        ("tfidf", TfidfVectorizer(tokenizer=preprocesar, token_pattern=None,
                                 lowercase=False, ngram_range=(1, 2), sublinear_tf=True)),
        ("svm", LinearSVC(C=1.0, random_state=SEED, max_iter=5000)),
    ])
    return modelo.fit(*zip(*train))


def clasificar(texto):
    modelo = modelo_textual()
    vector = modelo["tfidf"].transform([texto])
    if vector.nnz == 0:
        return "fallback", None
    scores = modelo["svm"].decision_function(vector)[0]
    orden = np.argsort(scores)
    margen = float(scores[orden[-1]] - scores[orden[-2]])
    return (str(modelo["svm"].classes_[orden[-1]]) if margen >= .20 else "fallback"), round(margen, 4)
