import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
from collections import Counter
import matplotlib.pyplot as plt
import mlflow

# ----------------------------------------------------------------------
# Configuração
DATA_DIR = "data"
MODEL_DIR = "model"

# Configuração fixa do MLflow - usa caminho explícito para maior segurança
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"   # ou "file:./mlruns"
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

# Configuração da página Streamlit
st.set_page_config(page_title="Recomendador de Filmes", layout="wide")
st.title("🎬 Sistema de Recomendação de Filmes")

# ----------------------------------------------------------------------
# Carregar dados (com cache para melhor performance)
@st.cache_data
def load_data():
    """Carrega os ficheiros CSV com filmes, avaliações e tags."""
    movies_df = pd.read_csv(os.path.join(DATA_DIR, "movies.csv"))
    ratings_df = pd.read_csv(os.path.join(DATA_DIR, "ratings.csv"))
    tags_df = pd.read_csv(os.path.join(DATA_DIR, "tags.csv"))
    
    # Limpeza das tags
    tags_df['tag'] = tags_df['tag'].fillna('').str.strip()
    
    # Estatísticas por filme (média e número de avaliações)
    movie_stats = ratings_df.groupby('movieId')['rating'].agg(['mean', 'count']).reset_index()
    movie_stats.columns = ['movieId', 'avg_rating', 'rating_count']
    
    # Junta as estatísticas aos filmes
    movies_merged = movies_df.merge(movie_stats, on='movieId', how='left')
    movies_merged.fillna({'avg_rating': 0, 'rating_count': 0}, inplace=True)
    
    # Cria um dicionário: tag → conjunto de IDs de filmes que têm essa tag
    tag_to_movies = {}
    for _, row in tags_df.iterrows():
        tag = row['tag'].lower()
        if tag:
            tag_to_movies.setdefault(tag, set()).add(row['movieId'])
    
    return movies_df, ratings_df, tags_df, movies_merged, tag_to_movies

# Carrega os dados uma única vez
movies_df, ratings_df, tags_df, movies_merged, tag_to_movies = load_data()

# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# Carregar o modelo de recomendação (VERSÃO CORRIGIDA)
@st.cache_resource(show_spinner=False)
def load_model():
    """Carrega os modelos treinados com a nova estrutura (movie_latent)."""
    base = MODEL_DIR
    try:
        with open(f"{base}/knn.pkl", "rb") as f:
            knn = pickle.load(f)
        
        with open(f"{base}/svd.pkl", "rb") as f:
            svd = pickle.load(f)
        
        with open(f"{base}/movie_index.pkl", "rb") as f:
            movie_index = pickle.load(f)
        
        movies_filt = pd.read_pickle(f"{base}/movies.pkl")
        
        # NOVO: Carrega os fatores latentes dos FILMES
        latent_movies = np.load(f"{base}/movie_latent.npy")
        
        # Popular movie index (para melhores recomendações semelhantes)
        try:
            with open(f"{base}/popular_movie_index.pkl", "rb") as f:
                popular_movie_index = pickle.load(f)
        except FileNotFoundError:
            popular_movie_index = movie_index
        
        # Matriz esparsa (opcional)
        try:
            with open(f"{base}/sparse_matrix.pkl", "rb") as f:
                sparse_coo = pickle.load(f)
                sparse_matrix = sparse_coo.tocsr()
        except FileNotFoundError:
            sparse_matrix = None
            st.warning("⚠️ Matriz esparsa não encontrada.")
        
        return knn, svd, movie_index, popular_movie_index, movies_filt, latent_movies, svd.components_
    
    except FileNotFoundError as e:
        st.error(f"❌ Ficheiros do modelo não encontrados em '{base}'.\nExecuta primeiro o train.py corrigido!\nErro: {e}")
        return None, None, None, None, None, None, None
    except Exception as e:
        st.error(f"❌ Erro ao carregar modelo: {e}")
        return None, None, None, None, None, None, None


# Carrega o modelo (agora devolve 7 valores)
knn, svd, movie_index, popular_movie_index, movies_filt, latent_movies, svd_components = load_model()
# ----------------------------------------------------------------------
# Funções auxiliares

def search_movies_by_name(query):
    """Procura filmes pelo nome (insensível a maiúsculas/minúsculas)."""
    query = query.lower()
    mask = movies_merged['title'].str.lower().str.contains(query, na=False)
    results = movies_merged[mask].copy()
    # Ordena por melhor avaliação e mais avaliações
    results = results.sort_values(['avg_rating', 'rating_count'], ascending=False)
    return results[['movieId', 'title', 'avg_rating', 'rating_count']]


def get_top_movies_by_tags(selected_tags, n=30, min_ratings=5):
    """Recomenda filmes com base nas tags selecionadas (quanto mais tags em comum, melhor)."""
    movie_scores = {}
    for tag in selected_tags:
        tag_low = tag.lower().strip()
        if tag_low in tag_to_movies:
            for mid in tag_to_movies[tag_low]:
                movie_scores[mid] = movie_scores.get(mid, 0) + 1  # conta quantas tags coincidem
    
    candidates = []
    for mid, score in movie_scores.items():
        row = movies_merged[movies_merged['movieId'] == mid]
        if row.empty:
            continue
        row = row.iloc[0]
        if row['rating_count'] >= min_ratings:  # só filmes com avaliações suficientes
            candidates.append({
                'movieId': mid,
                'title': row['title'],
                'avg_rating': row['avg_rating'],
                'rating_count': row['rating_count'],
                'tag_match_count': score
            })
    
    # Ordena por avaliação média (descendente)
    candidates.sort(key=lambda x: (x['avg_rating'], x['rating_count']), reverse=True)
    return candidates[:n]


def get_similar_movies(movie_id, n=12):
    """Encontra filmes semelhantes usando KNN nos fatores latentes dos FILMES."""
    if knn is None or movie_index is None or latent_movies is None:
        return []
    if movie_id not in movie_index:
        return []
    
    try:
        idx = movie_index.index(movie_id)
        if idx >= len(latent_movies):
            return []
        
        # Usa latent_movies (agora correto!)
        distances, indices = knn.kneighbors([latent_movies[idx]], n_neighbors=n + 1)
        
        similar = []
        for i, d in zip(indices[0][1:], distances[0][1:]):
            sim_mid = movie_index[i]
            row = movies_merged[movies_merged['movieId'] == sim_mid]
            if row.empty:
                continue
            row = row.iloc[0]
            
            # Filtro de qualidade
            if row['rating_count'] < 20:
                continue
                
            similarity = max(0, 1 - d)
            similar.append({
                'movieId': sim_mid,
                'title': row['title'],
                'avg_rating': row['avg_rating'],
                'similarity': similarity
            })
        if not similar:
            st.info("Nenhum filme semelhante encontrado com os critérios atuais.")
            # Opcional: mostrar filmes populares como fallback
            popular = movies_merged.nlargest(6, 'rating_count')[['title', 'avg_rating']]
            st.write("Aqui estão alguns filmes populares:")
            st.dataframe(popular)
        return similar
    except Exception as e:
        st.warning(f"Erro ao calcular filmes semelhantes: {e}")
        return []
# ----------------------------------------------------------------------
# Gráficos no sidebar (com cache)

@st.cache_data
def plot_rating_distribution():
    """Gráfico da distribuição das avaliações médias dos filmes."""
    data = movies_merged[movies_merged['rating_count'] >= 10]['avg_rating']
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(data, bins=20, edgecolor='black', color='skyblue')
    ax.set_title('Distribuição das Avaliações Médias')
    ax.set_xlabel('Avaliação Média')
    ax.set_ylabel('Número de Filmes')
    return fig


@st.cache_data
def plot_top_movies_by_rating(n=10, min_ratings=10):
    """Gráfico dos melhores filmes por avaliação."""
    top = movies_merged[movies_merged['rating_count'] >= min_ratings].nlargest(n, 'avg_rating')
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(top['title'], top['avg_rating'], color='lightgreen')
    ax.set_xlabel('Avaliação Média')
    ax.set_title(f'Top {n} Filmes (com pelo menos {min_ratings} avaliações)')
    ax.invert_yaxis()
    return fig


@st.cache_data
def plot_tag_popularity(n=15):
    """Gráfico das tags mais usadas."""
    tag_counts = Counter(t.lower().strip() for t in tags_df['tag'] if t.strip())
    most_common = tag_counts.most_common(n)
    tags, counts = zip(*most_common)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(tags, counts, color='orange')
    ax.set_xlabel('Número de Ocorrências')
    ax.set_title(f'Top {n} Tags Mais Frequentes')
    ax.invert_yaxis()
    return fig

# ====================== FUNÇÃO DE RECOMENDAÇÕES PERSONALIZADAS ======================
def get_personalized_recommendations(user_ratings_dict, svd, knn, movie_index, movies_filt, movies_merged, latent, n_recommend=15):
    """Gera recomendações híbridas (SVD + KNN) para um novo utilizador - Versão corrigida."""
    if svd is None or knn is None or latent is None or movie_index is None:
        st.error("❌ Modelo SVD/KNN não carregado corretamente.")
        return []

    # Dicionário title → movieId
    if 'title_to_id' not in st.session_state:
        st.session_state.title_to_id = dict(zip(movies_merged['title'], movies_merged['movieId']))
    title_to_id = st.session_state.title_to_id

    # 1. Criar vetor do utilizador
    n_movies = len(movie_index)
    user_vector = np.zeros(n_movies, dtype=np.float32)
    movie_id_to_idx = {mid: i for i, mid in enumerate(movie_index)}

    rated_movie_ids = []
    for title, rating in user_ratings_dict.items():
        movie_id = title_to_id.get(title)
        if movie_id is not None and movie_id in movie_id_to_idx:
            idx = movie_id_to_idx[movie_id]
            user_vector[idx] = rating
            rated_movie_ids.append(movie_id)

    if len(rated_movie_ids) < 3:
        st.warning("⚠️ Precisas de avaliar pelo menos 3 filmes para recomendações personalizadas.")
        return []

    # 2. Projetar utilizador no espaço latente (SVD)
    user_latent = svd.transform(user_vector.reshape(1, -1))   # (1, n_factors)
    predicted_ratings = user_latent @ svd.components_         # (1, n_movies)
    predicted_ratings = predicted_ratings.flatten()

    # 3. Gerar candidatos
    candidates = []
    seen_ids = set(rated_movie_ids)

    for i, movie_id in enumerate(movie_index):
        if movie_id in seen_ids:
            continue

        pred_rating = predicted_ratings[i]

        row = movies_merged[movies_merged['movieId'] == movie_id]
        if row.empty:
            continue
        row = row.iloc[0]

        # 4. Similaridade KNN com os filmes que o utilizador gostou (corrigido)
      # 4. Similaridade KNN com os filmes que o utilizador gostou
        knn_sims = []
        for seen_id in rated_movie_ids[:10]:   # usa até 10 filmes avaliados
            if seen_id not in movie_id_to_idx:
                continue
            seen_idx = movie_id_to_idx[seen_id]
            if seen_idx >= len(latent_movies):
                continue

            distances, _ = knn.kneighbors([latent_movies[seen_idx]], n_neighbors=8)
            # Média dos 5 vizinhos mais próximos (exclui ele próprio)
            sim_values = [1 - d for d in distances[0][1:6]]
            knn_sims.append(np.mean(sim_values))

        knn_sim = np.mean(knn_sims) if knn_sims else 0.5

        # Score híbrido melhorado (mais peso no SVD no início)
        hybrid_score = 0.75 * max(pred_rating, 2.5) + 0.25 * (knn_sim * 5.0)

        candidates.append({
            'movieId': int(movie_id),
            'title': row['title'],
            'predicted_rating': float(pred_rating),
            'knn_similarity': float(knn_sim),
            'hybrid_score': float(hybrid_score),
            'avg_rating': float(row['avg_rating']),
            'genres': row.get('genres', ''),
            'rating_count': int(row['rating_count'])
        })

    # Ordenar pelo score híbrido
    candidates.sort(key=lambda x: x['hybrid_score'], reverse=True)
    
    if not candidates and rated_movie_ids:
        st.warning("Poucas recomendações fortes. Mostrando as melhores disponíveis...")
        # Fallback: devolve os filmes com predicted_rating mais alto
        for i, movie_id in enumerate(movie_index):
            if movie_id in seen_ids:
                continue
            pred = predicted_ratings[i]
            if pred > 1.0:   # filtro muito baixo como fallback
                row = movies_merged[movies_merged['movieId'] == movie_id].iloc[0]
                hybrid_score = 0.8 * pred + 1.0   # score mínimo
                candidates.append({
                    'movieId': int(movie_id),
                    'title': row['title'],
                    'predicted_rating': float(pred),
                    'knn_similarity': 0.4,
                    'hybrid_score': float(hybrid_score),
                    'avg_rating': float(row['avg_rating']),
                    'genres': row.get('genres', ''),
                    'rating_count': int(row['rating_count'])
                })
            if len(candidates) >= n_recommend * 2:
                break
    
    return candidates[:n_recommend]
# Sidebar com gráficos
with st.sidebar:
    st.header("📊 Visão Geral dos Dados")
    st.pyplot(plot_rating_distribution())
    st.pyplot(plot_top_movies_by_rating())
    st.pyplot(plot_tag_popularity())

# ----------------------------------------------------------------------
# Conteúdo principal: separadores (tabs)

tab1, tab2, tab3 = st.tabs(["🔍 Procurar por Nome", "🏷️ Recomendações por Tags", "🎬 Detalhes do Filme"])

with tab1:
    st.header("Encontrar filmes pelo título")
    query = st.text_input("Escreve o nome do filme", placeholder="ex: Star Wars")
    if query:
        results = search_movies_by_name(query)
        if not results.empty:
            st.dataframe(
                results[['title', 'avg_rating', 'rating_count']].round(2),
                use_container_width=True,
                column_config={
                    "title": "Título",
                    "avg_rating": st.column_config.NumberColumn("Avaliação Média", format="%.2f"),
                    "rating_count": st.column_config.NumberColumn("Número de Avaliações", format="%d")
                }
            )
            for _, row in results.iterrows():
                if st.button(f"Ver detalhes: {row['title']}", key=f"btn_{row['movieId']}"):
                    st.session_state.selected_movie = row['movieId']
                    st.rerun()
        else:
            st.info("Nenhum filme encontrado.")

with tab2:
    st.header("Melhores filmes para as tags selecionadas")
    # Lista as tags mais comuns para facilitar a seleção
    tag_counts = Counter(t.lower().strip() for t in tags_df['tag'] if t.strip())
    top_tags = [tag for tag, _ in tag_counts.most_common(100)]
    
    selected_tags = st.multiselect("Escolhe as tags", top_tags)
    if selected_tags:
        with st.spinner("A procurar filmes..."):
            results = get_top_movies_by_tags(selected_tags, n=30, min_ratings=5)
        
        if results:
            df = pd.DataFrame(results).round(2)
            st.dataframe(
                df[['title', 'avg_rating', 'rating_count', 'tag_match_count']],
                use_container_width=True,
                column_config={
                    "title": "Título",
                    "avg_rating": st.column_config.NumberColumn("Avaliação Média", format="%.2f"),
                    "rating_count": st.column_config.NumberColumn("Avaliações", format="%d"),
                    "tag_match_count": st.column_config.NumberColumn("Tags em Comum", format="%d")
                }
            )
            for _, row in df.iterrows():
                if st.button(f"Ver detalhes: {row['title']}", key=f"btn_tag_{row['movieId']}"):
                    st.session_state.selected_movie = row['movieId']
                    st.rerun()
        else:
            st.warning("Nenhum filme encontrado com essas tags (mínimo 5 avaliações).")
# TAB 3 - FIXED VERSION
with tab3:
    st.header("🎬 Detalhes do Filme e Filmes Semelhantes")
    
    st.subheader("Seleciona um filme")
    
    # Safely get display_title
    movie_options = movies_merged.copy()
    movie_options['display_title'] = (
        movie_options['title'] + 
        " (" + 
        movie_options['title'].str.extract(r'\((\d{4})\)')[0].fillna('') + 
        ")"
    ).str.replace('()', '')
    movie_options = movie_options.sort_values('title')
    
    selected_title = st.selectbox(
        "Escolhe o filme:",
        options=movie_options['display_title'].unique(),
        placeholder="Procura ou seleciona um filme...",
        index=None,
        key="tab3_selectbox"
    )
    
    if st.button("Mostrar detalhes e filmes semelhantes", 
                 type="primary", 
                 disabled=selected_title is None,
                 key="btn_show_details"):
        
        # Extract real title safely
        if selected_title and " (" in selected_title:
            real_title = selected_title.rsplit(" (", 1)[0]
        else:
            real_title = selected_title
        
        movie_row = movies_merged[movies_merged['title'] == real_title]
        
        if movie_row.empty:
            st.error(f"❌ Filme '{real_title}' não encontrado na base de dados.")
        else:
            movie = movie_row.iloc[0]
            movie_id = int(movie['movieId'])
            
            st.session_state.selected_movie = movie_id
            
            # ===================== MOSTRA DETALHES =====================
            st.subheader(f"🎥 {movie['title']}")
            
            col1, col2 = st.columns([2, 1])
            with col1:
                st.metric("Avaliação Média", f"{movie['avg_rating']:.2f} ⭐")
                st.metric("Número de Avaliações", f"{int(movie['rating_count']):,}")
            with col2:
                genres_str = movie.get('genres', '')
                if pd.notna(genres_str) and genres_str:
                    st.write("**Géneros:**", genres_str.replace('|', ' • '))
                
                # Tags from CSV
                movie_tags = tags_df[tags_df['movieId'] == movie_id]['tag'].tolist()
                if movie_tags:
                    display_tags = ", ".join([t for t in movie_tags[:15] if pd.notna(t)])
                    st.write("**Tags:**", display_tags)
                    if len(movie_tags) > 15:
                        st.caption(f"+ {len(movie_tags)-15} mais tags")
                else:
                    st.write("**Tags:** Nenhuma tag disponível")
            
            st.divider()
            
            # ===================== FILMES SEMELHANTES =====================
            st.subheader("🎯 Filmes Semelhantes")
            
            with st.spinner("A calcular filmes semelhantes..."):
                similar = get_similar_movies(movie_id, n=12)
            
            if similar:
                cols = st.columns(3)
                for idx, sim in enumerate(similar):
                    with cols[idx % 3]:
                        st.markdown(f"""
                        **{sim['title']}**  
                        ⭐ {sim['avg_rating']:.2f}  
                        🔗 Similaridade: **{sim['similarity']:.1%}**
                        """)
                        if st.button(f"Ver detalhes", key=f"sim_btn_{sim['movieId']}"):
                            st.session_state.selected_movie = sim['movieId']
                            st.rerun()
            else:
                st.info("ℹ️ Não foram encontrados filmes semelhantes próximos.")
                st.caption("Dica: O modelo KNN precisa de mais dados ou ajustes no filtro de popularidade.")
            
            # Log no MLflow
            if knn is not None:
                with mlflow.start_run(run_name=f"details-{movie_id}"):
                    mlflow.log_param("movie_id", movie_id)
                    mlflow.log_param("movie_title", str(movie['title']))
                    mlflow.log_metric("similar_movies_found", len(similar))


