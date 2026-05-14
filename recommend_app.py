import streamlit as st
import pandas as pd
from data_preprocessing import load_movie_data, preprocess_movies, compute_tfidf_matrix
from content_filter import get_content_recommendations
from collaborative_filter import train_collaborative_model, get_collaborative_recommendations

st.title("Netflix Movie Recommendation System")

movies_file = st.file_uploader("Upload movies CSV", type=['csv'])
ratings_file = st.file_uploader("Upload ratings CSV", type=['csv'])

if movies_file and ratings_file:
    movies, ratings = load_movie_data(movies_file, ratings_file)
    movies = preprocess_movies(movies)
    
    st.subheader("Content-Based Recommendations")
    cosine_sim = compute_tfidf_matrix(movies)
    movie_title = st.selectbox("Select a movie you like:", movies['title'])
    if st.button("Recommend Similar Movies"):
        recommendations = get_content_recommendations(movie_title, movies, cosine_sim)
        st.write(recommendations)
    
    st.subheader("Collaborative Filtering Recommendations")
    user_id = st.number_input("Enter your User ID:", min_value=1, step=1)
    if st.button("Recommend for User"):
        model = train_collaborative_model(ratings)
        recommendations = get_collaborative_recommendations(user_id, movies, ratings, model)
        st.write(recommendations)