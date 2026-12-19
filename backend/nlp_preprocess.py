# Classical NLP preprocessing for resumes (notebook and web app).

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.base import BaseEstimator, TransformerMixin

NLTK_RESOURCES = {
    'punkt_tab': 'tokenizers/punkt_tab',
    'stopwords': 'corpora/stopwords',
    'wordnet': 'corpora/wordnet',
    'averaged_perceptron_tagger_eng': 'taggers/averaged_perceptron_tagger_eng',
}

def ensure_nltk_data():
    # Download the NLTK data files if they are missing (internet needed the first time)
    for name, path in NLTK_RESOURCES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)

ensure_nltk_data()

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def to_wordnet_pos(tag):
    # Convert an NLTK POS tag (like VBZ) to the letter WordNet understands
    if tag.startswith('J'):
        return 'a'   # adjective
    if tag.startswith('V'):
        return 'v'   # verb
    if tag.startswith('R'):
        return 'r'   # adverb
    return 'n'       # noun (default)

def lemmatize_word(word, tag):
    # Lemmatize using the POS tag. If WordNet changes nothing (for example it has no noun entry for
    # "recharges"), try the other main word type before giving up.
    lemma = lemmatizer.lemmatize(word, to_wordnet_pos(tag))
    if lemma == word:
        for pos in ('n', 'v'):
            other = lemmatizer.lemmatize(word, pos)
            if other != word:
                return other
    return lemma

# Stop words: common English words plus a few words that appear in almost every resume
STOP_WORDS = set(stopwords.words('english')) | {'resume', 'company', 'name', 'city', 'state', 'present', 'current'}

# Technology names that contain symbols would be destroyed by punctuation removal ("c++" -> "c").
# They are protected by first replacing them with plain-letter versions.
TECH_TERMS = {
    'c++': 'cplusplus', 'c#': 'csharp', 'f#': 'fsharp', 'asp.net': 'aspnet', '.net': 'dotnet',
    'node.js': 'nodejs', 'react.js': 'reactjs', 'vue.js': 'vuejs', 'angular.js': 'angularjs',
    'scikit-learn': 'scikitlearn', 'ci/cd': 'cicd',
}
_TECH_PATTERN = re.compile(
    r'(?<![a-z0-9])(' + '|'.join(re.escape(t) for t in sorted(TECH_TERMS, key=len, reverse=True)) + r')(?![a-z0-9])'
)

def protect_tech_terms(text):
    return _TECH_PATTERN.sub(lambda m: ' ' + TECH_TERMS[m.group(1)] + ' ', text)

def clean_resume(text):
    text = str(text).lower()                       # 1. lowercase
    text = re.sub(r'http\S+|www\S+', ' ', text)    # 2. remove links
    text = re.sub(r'\S+@\S+', ' ', text)           # 3. remove email addresses
    text = protect_tech_terms(text)                # 4. protect names like C++ and Node.js
    text = re.sub(r'[^a-z0-9]+', ' ', text)        # 5. remove punctuation and symbols
    return text.strip()

def preprocess_text(text, mode='lemma', max_words=None):
    # mode 'raw'  : cleaning only (baseline)
    # mode 'basic': cleaning + tokenize + stop-word removal
    # mode 'stem' : basic + Porter stemming         (managing -> manag)
    # mode 'lemma': POS tagging + lemmatization + stop-word removal   (managing -> manage)
    words = str(text).split()
    if max_words:
        words = words[:max_words]                                              # 6. limit very long resumes
    cleaned = clean_resume(' '.join(words))
    if mode == 'raw':
        return cleaned
    tokens = word_tokenize(cleaned)                                            # 7. tokenization
    if mode == 'lemma':
        tagged = nltk.pos_tag(tokens)                                          # 8. part-of-speech tagging
        tokens = [lemmatize_word(w, t) for w, t in tagged]                     # 9. lemmatization
    tokens = [t for t in tokens if t.isalnum() and not t.isdigit() and len(t) > 1 and t not in STOP_WORDS]   # 10. stop words
    if mode == 'stem':
        tokens = [stemmer.stem(t) for t in tokens]                             # 9. stemming
    return ' '.join(tokens)

class TextPreprocessor(BaseEstimator, TransformerMixin):
    # Lets the preprocessing sit inside a scikit-learn Pipeline in front of TF-IDF
    def __init__(self, mode='lemma', max_words=None):
        self.mode = mode
        self.max_words = max_words

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [preprocess_text(text, self.mode, self.max_words) for text in X]
