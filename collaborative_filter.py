import pandas as pd
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split

def train_collaborative_model(ratings):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings[['userId', 'movieId', 'rating']], reader)
    trainset, testset = train_test_split(data, test_size=0.2)
    model = SVD()
    model.fit(trainset)
    return model

def get_collaborative_recommendations(user_id, movies, ratings, model, top_n=10):
    user_rated_movies = ratings[ratings['userId']==user_id]['movieId'].tolist()
    predictions = []
    for movie_id in movies['movieId']:
        if movie_id not in user_rated_movies:
            pred = model.predict(user_id, movie_id).est
            predictions.append((movie_id, pred))
    predictions.sort(key=lambda x: x[1], reverse=True)
    recommended_movie_ids = [i[0] for i in predictions[:top_n]]
    return movies[movies['movieId'].isin(recommended_movie_ids)]['title'].tolist()