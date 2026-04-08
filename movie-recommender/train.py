import pandas as pd
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
import pickle
import os
import mlflow
from datetime import datetime
import joblib

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
DATA_DIR = "data"
MODEL_DIR = "model"
os.makedirs(MODEL_DIR, exist_ok=True)

# MLflow config
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("CineMatch-SVD-KNN")

N_FACTORS = 300
N_NEIGHBORS = 300
MIN_RATINGS = 10

# ═══════════════════════════════════════════════════════════════════════════
# 1. CARREGAR DADOS
# ═══════════════════════════════════════════════════════════════════════════
print("🔄 Loading data...")
movies_df = pd.read_csv(f"{DATA_DIR}/movies.csv")
ratings_df = pd.read_csv(f"{DATA_DIR}/ratings.csv")
tags_df = pd.read_csv(f"{DATA_DIR}/tags.csv")

print(f"   ✓ Movies: {len(movies_df)}")
print(f"   ✓ Ratings: {len(ratings_df)}")
print(f"   ✓ Tags: {len(tags_df)}")

# ═══════════════════════════════════════════════════════════════════════════
# 2. FILTRAR FILMES
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n🎬 Filtering movies with ≥{MIN_RATINGS} ratings...")
movie_rating_counts = ratings_df.groupby("movieId").size()
valid_movies = movie_rating_counts[movie_rating_counts >= MIN_RATINGS].index.tolist()
print(f"   Before: {len(movies_df)} movies")
print(f"   After:  {len(valid_movies)} movies")

ratings_filtered = ratings_df[ratings_df["movieId"].isin(valid_movies)].copy()
movies_filtered = movies_df[movies_df["movieId"].isin(valid_movies)].copy()

# ═══════════════════════════════════════════════════════════════════════════
# 3. CRIAR MATRIZ SPARSE (SEM PIVOT DENSE!)
# ═══════════════════════════════════════════════════════════════════════════
# Map IDs to indices
unique_users = sorted(ratings_filtered["userId"].unique())
unique_movies = sorted(valid_movies)

user_to_idx = {uid: i for i, uid in enumerate(unique_users)}
movie_to_idx = {mid: i for i, mid in enumerate(unique_movies)}

n_users = len(unique_users)
n_movies = len(unique_movies)

# Vectorized mapping
print("   Mapping indices...")
user_indices = ratings_filtered["userId"].map(user_to_idx).values
movie_indices = ratings_filtered["movieId"].map(movie_to_idx).values
ratings_values = ratings_filtered["rating"].values.astype(np.float32)

# Build sparse matrix directly in COO (fastest)
print("   Building COO matrix...")
sparse_matrix = csr_matrix(
    (ratings_values, (user_indices, movie_indices)),
    shape=(n_users, n_movies),
    dtype=np.float32
)

sparsity = 1 - (sparse_matrix.nnz / (n_users * n_movies))

print(f"   Shape: {sparse_matrix.shape}")
print(f"   Non-zero elements: {sparse_matrix.nnz:,}")
print(f"   Sparsity: {sparsity*100:.2f}%")
print(f"   Memory: {sparse_matrix.data.nbytes / 1024 / 1024:.2f} MB")

# ═══════════════════════════════════════════════════════════════════════════
# 4. TREINAR SVD
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n🧠 Training SVD (n_factors={N_FACTORS})...")

with mlflow.start_run(run_name=f"SVD-{N_FACTORS}-factors"):
    svd = TruncatedSVD(
        n_components=N_FACTORS,
        n_iter=8,
        random_state=42,
        algorithm='randomized'
    )
    
    print("   Fitting SVD...")
    user_latent = svd.fit_transform(sparse_matrix)      # latente dos utilizadores
    
    # ← LATENTE DOS FILMES (o que realmente precisamos)
    movie_latent = svd.components_.T                    # shape: (n_movies, N_FACTORS)
    
    explained_var = svd.explained_variance_ratio_.sum()
    print(f"   ✓ Explained variance: {explained_var:.4f}")
    print(f"   ✓ Movie latent shape: {movie_latent.shape}")
    
    # Guardar modelos
    with open(f"{MODEL_DIR}/svd.pkl", "wb") as f:
        pickle.dump(svd, f)
    np.save(f"{MODEL_DIR}/movie_latent.npy", movie_latent)

    mlflow.log_params({
        "n_factors": N_FACTORS,
        "n_iter": 8,
        "min_ratings": MIN_RATINGS,
        "n_movies": n_movies,
    })
    mlflow.log_metric("explained_variance", explained_var)

# ═══════════════════════════════════════════════════════════════════════════
# 5. FILTRAR FILMES POPULARES PARA KNN (melhor qualidade)
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n🔍 Filtering popular movies for KNN (≥30 ratings)...")
movie_rating_counts = ratings_filtered.groupby("movieId").size()
popular_movie_ids = movie_rating_counts[movie_rating_counts >= 30].index.tolist()

popular_mask = np.isin(unique_movies, popular_movie_ids)
movie_latent_popular = movie_latent[popular_mask]

print(f"   Popular movies for similarity: {len(movie_latent_popular)} / {n_movies}")

# ═══════════════════════════════════════════════════════════════════════════
# 6. TREINAR KNN
# ═══════════════════════════════════════════════════════════════════════════
print(f"\n🔍 Training KNN (n_neighbors={N_NEIGHBORS})...")

with mlflow.start_run(run_name=f"KNN-{N_NEIGHBORS}-neighbors"):
    knn = NearestNeighbors(
        n_neighbors=N_NEIGHBORS + 1,
        metric="cosine",
        algorithm="auto"
    )
    knn.fit(movie_latent_popular)          # ← CORRIGIDO: usa movie_latent_popular
    
    with open(f"{MODEL_DIR}/knn.pkl", "wb") as f:
        pickle.dump(knn, f)

    mlflow.log_params({
        "n_neighbors": N_NEIGHBORS,
        "metric": "cosine",
        "n_movies_knn": len(movie_latent_popular),
    })

# ═══════════════════════════════════════════════════════════════════════════
# 7. GUARDAR ÍNDICES E DADOS
# ═══════════════════════════════════════════════════════════════════════════
print("\n💾 Saving artifacts...")

with open(f"{MODEL_DIR}/movie_index.pkl", "wb") as f:
    pickle.dump(unique_movies, f)

with open(f"{MODEL_DIR}/popular_movie_index.pkl", "wb") as f:
    pickle.dump([mid for mid in unique_movies if mid in set(popular_movie_ids)], f)

movies_filtered.to_pickle(f"{MODEL_DIR}/movies.pkl")

# Sparse matrix (opcional)
sparse_matrix_coo = sparse_matrix.tocoo()
with open(f"{MODEL_DIR}/sparse_matrix.pkl", "wb") as f:
    pickle.dump(sparse_matrix_coo, f)

print("✅ Training completed successfully!")
# ═══════════════════════════════════════════════════════════════════════════
# 8. SUMMARY
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*70)
print("✨ TRAINING COMPLETE")
print("="*70)
print(f"\n📊 Dataset Summary:")
print(f"   • Movies: {len(unique_movies):,}")
print(f"   • Users: {len(unique_users):,}")
print(f"   • Ratings: {ratings_filtered.shape[0]:,}")
print(f"   • Latent factors: {N_FACTORS}")
print(f"   • Sparsity: {sparsity*100:.2f}%")
print(f"\n📁 Models saved in: {MODEL_DIR}/")
print(f"📈 MLflow runs tracked in: mlruns/")
print(f"\n🚀 Run: streamlit run app.py")
print("="*70)