from flask import Flask, request, jsonify
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ----------------------------
# LOAD DATA
# ----------------------------
ratings = pd.read_csv("ratings.csv")[['userId', 'movieId', 'rating']]
movies = pd.read_csv("movies.csv")

# ----------------------------
# BUILD USER-ITEM MATRIX
# ----------------------------
user_item_matrix = ratings.pivot_table(
    index="userId",
    columns="movieId",
    values="rating"
).fillna(0)

# ----------------------------
# PRECOMPUTE USER SIMILARITY
# ----------------------------
user_similarity = cosine_similarity(user_item_matrix)
user_similarity_df = pd.DataFrame(
    user_similarity,
    index=user_item_matrix.index,
    columns=user_item_matrix.index
)

# ----------------------------
# RECOMMENDATION FUNCTION
# ----------------------------
def recommend_movies(user_id, n_recommendations=5):
    # Similarity scores for this user
    sim_scores = user_similarity_df[user_id].sort_values(ascending=False)
    similar_users = sim_scores.index[1:]  # remove the user himself

    # Ratings of similar users
    similar_users_ratings = user_item_matrix.loc[similar_users]

    # Weighted average of ratings
    weights = sim_scores[similar_users].values.reshape(-1, 1)
    weighted_ratings = np.dot(weights.T, similar_users_ratings) / np.sum(weights)

    recommendations = pd.Series(
        weighted_ratings.flatten(),
        index=user_item_matrix.columns
    )

    # Remove movies already rated
    rated = user_item_matrix.loc[user_id]
    recommendations = recommendations[rated == 0]

    return recommendations.sort_values(ascending=False).head(n_recommendations)

# ----------------------------
# API ENDPOINTS
# ----------------------------

@app.route("/")
def home():
    return {"message": "Movie Recommender API is running!"}

@app.route("/recommend", methods=["GET"])
def recommend():
    try:
        user_id = int(request.args.get("user_id"))
        top_n = int(request.args.get("n", 5))
    except:
        return {"error": "Please provide ?user_id= & n="}

    # Get recommended movie IDs
    recommended_ids = recommend_movies(user_id, top_n).index

    # Map IDs to movie titles
    result = movies[movies["movieId"].isin(recommended_ids)]

    return jsonify(result.to_dict(orient="records"))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
