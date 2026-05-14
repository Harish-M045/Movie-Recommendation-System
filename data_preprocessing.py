import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def load_movie_data(movies_file, ratings_file):
    movies = pd.read_csv(movies_file)
    ratings = pd.read_csv(ratings_file)
    return movies, ratings

def preprocess_movies(movies):
    # Combine features for content-based filtering
    movies['combined_features'] = movies['title'] + ' ' + movies['genres'].fillna('')
    return movies

def compute_tfidf_matrix(movies):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies['combined_features'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    return cosine_sim