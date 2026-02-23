import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from collections import defaultdict

# Konfigurasi halaman
st.set_page_config(
    page_title="SisRek - Book Rating System",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    :root {
        --primary-color: #6366f1;
        --secondary-color: #ec4899;
        --success-color: #10b981;
    }
    
    .book-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.05) 0%, rgba(236, 72, 153, 0.05) 100%);
        border-radius: 12px;
        padding: 20px;
        margin: 15px 0;
        box-shadow: 0 2px 12px rgba(99, 102, 241, 0.15);
        border-left: 4px solid #6366f1;
        transition: all 0.3s ease;
    }
    
    .book-card:hover {
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.25);
        transform: translateY(-2px);
    }
    
    .stat-card {
        background: linear-gradient(135deg, #6366f1 0%, #ec4899 100%);
        color: white;
        padding: 25px;
        border-radius: 12px;
        text-align: center;
        font-weight: bold;
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.3);
    }
    
    .header-title {
        color: #6366f1;
        font-size: 2.8em;
        font-weight: 800;
        text-align: center;
        margin-bottom: 10px;
    }
    
    .header-subtitle {
        color: #64748b;
        text-align: center;
        font-size: 1.2em;
        margin-bottom: 20px;
        font-weight: 500;
    }
    
    .login-box {
        background: white;
        padding: 30px;
        border-radius: 12px;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.2);
        border: 2px solid #6366f1;
    }
</style>
""", unsafe_allow_html=True)

# Inisialisasi session state
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'current_user' not in st.session_state:
    st.session_state.current_user = None
if 'user_ratings' not in st.session_state:
    st.session_state.user_ratings = {}
if 'books_df' not in st.session_state:
    st.session_state.books_df = None
if 'ratings_df' not in st.session_state:
    st.session_state.ratings_df = None

# Fungsi konversi rating text ke numeric
def convert_rating_to_numeric(rating_text):
    """Konversi rating text ke skala 1-5"""
    rating_map = {
        'it was amazing': 5,
        'really liked it': 4,
        'liked it': 3,
        'it was ok': 2,
        'did not like it': 1
    }
    return rating_map.get(rating_text, 3)

@st.cache_data
def load_datasets():
    """Load kedua dataset dengan caching"""
    try:
        # Load books dataset
        books_df = pd.read_csv('book1-100k.csv')
        
        # Load user ratings dataset
        ratings_df = pd.read_csv('user_rating_0_to_1000.csv')
        
        # Konversi rating text ke numeric
        ratings_df['Rating_Numeric'] = ratings_df['Rating'].apply(convert_rating_to_numeric)
        
        # Bersihkan data
        books_df['Rating'] = pd.to_numeric(books_df['Rating'], errors='coerce')
        
        # Extract total ratings dari RatingDistTotal
        def extract_total(x):
            if pd.isna(x):
                return 0
            try:
                return int(str(x).split(':')[1])
            except:
                return 0
        
        books_df['TotalRatings'] = books_df['RatingDistTotal'].apply(extract_total)
        
        return books_df, ratings_df, None
    except Exception as e:
        return None, None, str(e)

def create_user_item_matrix(ratings_df):
    """Buat user-item matrix untuk collaborative filtering"""
    user_item_matrix = ratings_df.pivot_table(
        index='ID', 
        columns='Name', 
        values='Rating_Numeric',
        fill_value=0
    )
    return user_item_matrix

def get_user_based_recommendations(user_id, ratings_df, books_df, top_n=10):
    """Collaborative filtering: rekomendasi berdasarkan user similarity"""
    try:
        # Buat user-item matrix
        user_item_matrix = create_user_item_matrix(ratings_df)
        
        # Cek apakah user ada di matrix
        if user_id not in user_item_matrix.index:
            return None, "User belum memiliki rating"
        
        # Hitung similarity antar user
        user_similarity = cosine_similarity(user_item_matrix)
        user_similarity_df = pd.DataFrame(
            user_similarity,
            index=user_item_matrix.index,
            columns=user_item_matrix.index
        )
        
        # Ambil similar users (exclude diri sendiri)
        similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:6]
        
        # Buku yang sudah dirating oleh user
        user_rated_books = set(ratings_df[ratings_df['ID'] == user_id]['Name'].values)
        
        # Kumpulkan rekomendasi dari similar users
        recommendations = defaultdict(float)
        
        for similar_user, similarity_score in similar_users.items():
            # Buku yang dirating tinggi oleh similar user
            similar_user_ratings = ratings_df[
                (ratings_df['ID'] == similar_user) & 
                (ratings_df['Rating_Numeric'] >= 4)
            ]
            
            for _, row in similar_user_ratings.iterrows():
                book_name = row['Name']
                # Skip jika user sudah rating buku ini
                if book_name not in user_rated_books:
                    recommendations[book_name] += similarity_score * row['Rating_Numeric']
        
        # Sort berdasarkan score
        sorted_recommendations = sorted(
            recommendations.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:top_n]
        
        # Ambil detail buku dari books_df
        recommended_books = []
        for book_name, score in sorted_recommendations:
            book_info = books_df[books_df['Name'] == book_name]
            if not book_info.empty:
                book_data = book_info.iloc[0].to_dict()
                book_data['recommendation_score'] = score
                recommended_books.append(book_data)
        
        return recommended_books, None
    except Exception as e:
        return None, str(e)

def get_popular_recommendations(ratings_df, books_df, user_id, top_n=10):
    """Rekomendasi buku populer yang belum dibaca user"""
    try:
        # Buku yang sudah dirating user
        user_rated_books = set(ratings_df[ratings_df['ID'] == user_id]['Name'].values)
        
        # Hitung popularitas: jumlah rating tinggi (4-5)
        high_ratings = ratings_df[ratings_df['Rating_Numeric'] >= 4]
        book_popularity = high_ratings.groupby('Name').agg({
            'Rating_Numeric': ['count', 'mean']
        }).reset_index()
        book_popularity.columns = ['Name', 'count', 'avg_rating']
        
        # Filter buku yang belum dirating user
        book_popularity = book_popularity[~book_popularity['Name'].isin(user_rated_books)]
        
        # Sort berdasarkan count dan avg_rating
        book_popularity['popularity_score'] = (
            book_popularity['count'] * 0.6 + 
            book_popularity['avg_rating'] * 0.4
        )
        book_popularity = book_popularity.sort_values('popularity_score', ascending=False)
        
        # Ambil top N
        top_books = book_popularity.head(top_n)
        
        # Gabung dengan detail dari books_df
        recommended_books = []
        for _, row in top_books.iterrows():
            book_info = books_df[books_df['Name'] == row['Name']]
            if not book_info.empty:
                book_data = book_info.iloc[0].to_dict()
                book_data['popularity_score'] = row['popularity_score']
                book_data['user_count'] = int(row['count'])
                book_data['user_avg_rating'] = row['avg_rating']
                recommended_books.append(book_data)
        
        return recommended_books, None
    except Exception as e:
        return None, str(e)

def get_recommendations_content_based(book_name, books_df, top_n=10):
    """Content-based filtering berdasarkan Authors, Language, Publisher"""
    try:
        # Cari buku yang dipilih
        book_idx = books_df[books_df['Name'] == book_name].index
        if len(book_idx) == 0:
            return None, "Buku tidak ditemukan"
        
        book_idx = book_idx[0]
        
        # Buat features dari Authors, Language, Publisher
        books_df_copy = books_df.copy()
        books_df_copy['content_features'] = (
            books_df_copy['Authors'].fillna('').astype(str) + ' ' + 
            books_df_copy['Language'].fillna('').astype(str) + ' ' + 
            books_df_copy['Publisher'].fillna('').astype(str)
        )
        
        # TF-IDF Vectorization
        tfidf = TfidfVectorizer(stop_words='english', max_features=500)
        tfidf_matrix = tfidf.fit_transform(books_df_copy['content_features'])
        
        # Cosine Similarity
        cosine_sim = cosine_similarity(tfidf_matrix[book_idx:book_idx+1], tfidf_matrix)
        
        # Get similarity scores
        sim_scores = list(enumerate(cosine_sim[0]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]
        
        # Get book indices and scores
        book_indices = [i[0] for i in sim_scores]
        similarity_scores = [i[1] for i in sim_scores]
        
        # Ambil detail buku
        recommended_books = []
        for idx, score in zip(book_indices, similarity_scores):
            book_data = books_df.iloc[idx].to_dict()
            book_data['similarity_score'] = score
            recommended_books.append(book_data)
        
        return recommended_books, None
    except Exception as e:
        return None, str(e)

def evaluate_collaborative_filtering_rmse(ratings_df, test_size=0.2):
    """Evaluasi Collaborative Filtering dengan RMSE"""
    try:
        # Train-Test Split
        train_df, test_df = train_test_split(ratings_df, test_size=test_size, random_state=42)
        
        # Buat user-item matrix dari TRAINING data
        train_matrix = train_df.pivot_table(
            index='ID',
            columns='Name',
            values='Rating_Numeric',
            fill_value=0
        )
        
        # Hitung user similarity
        user_similarity = cosine_similarity(train_matrix)
        user_similarity_df = pd.DataFrame(
            user_similarity,
            index=train_matrix.index,
            columns=train_matrix.index
        )
        
        # Prediksi rating untuk test set
        predictions = []
        actuals = []
        
        for idx, row in test_df.iterrows():
            user_id = row['ID']
            book_name = row['Name']
            actual_rating = row['Rating_Numeric']
            
            if user_id not in train_matrix.index or book_name not in train_matrix.columns:
                continue
            
            # Cari similar users
            similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1:6]
            
            # Prediksi dengan weighted average
            weighted_sum = 0
            similarity_sum = 0
            
            for similar_user, similarity_score in similar_users.items():
                if similarity_score > 0:
                    similar_user_rating = train_matrix.loc[similar_user, book_name]
                    if similar_user_rating > 0:
                        weighted_sum += similarity_score * similar_user_rating
                        similarity_sum += similarity_score
            
            if similarity_sum > 0:
                predicted_rating = weighted_sum / similarity_sum
            else:
                user_ratings = train_matrix.loc[user_id]
                predicted_rating = user_ratings[user_ratings > 0].mean()
                if np.isnan(predicted_rating):
                    predicted_rating = 3.0
            
            predictions.append(predicted_rating)
            actuals.append(actual_rating)
        
        # Hitung RMSE dan MAE
        predictions = np.array(predictions)
        actuals = np.array(actuals)
        
        mse = np.mean((predictions - actuals) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predictions - actuals))
        
        return {
            'rmse': rmse,
            'mae': mae,
            'n_predictions': len(predictions),
            'train_size': len(train_df),
            'test_size': len(test_df)
        }, None
    except Exception as e:
        return None, str(e)

def display_book_card(book, show_rating_input=False, show_score=False, key_prefix=""):
    """Menampilkan card buku"""
    with st.container():
        st.markdown('<div class="book-card">', unsafe_allow_html=True)
        
        col1, col2, col3 = st.columns([3, 1, 1])
        
        with col1:
            st.markdown(f"### 📖 {book['Name']}")
            st.caption(f"✍️ {book.get('Authors', 'Unknown')}")
            if 'Language' in book:
                st.caption(f"🌐 {book['Language']}")
        
        with col2:
            if 'Rating' in book and not pd.isna(book['Rating']):
                st.metric("⭐ Rating", f"{book['Rating']:.2f}")
            if 'pagesNumber' in book:
                st.metric("📄 Pages", f"{int(book['pagesNumber'])}")
        
        with col3:
            if 'TotalRatings' in book:
                st.metric("👥 Ratings", f"{int(book['TotalRatings']):,}")
            if show_score:
                if 'recommendation_score' in book:
                    st.metric("🎯 Score", f"{book['recommendation_score']:.2f}")
                elif 'popularity_score' in book:
                    st.metric("🔥 Popular", f"{book['user_count']} users")
                elif 'similarity_score' in book:
                    st.metric("🔍 Similar", f"{book['similarity_score']*100:.0f}%")
        
        if 'Publisher' in book:
            st.caption(f"📚 {book.get('Publisher', '')} ({book.get('PublishYear', 'N/A')})")
        
        if show_rating_input and st.session_state.logged_in:
            current_rating = st.session_state.user_ratings.get(book['Name'], 0)
            col_a, col_b = st.columns([3, 1])
            with col_a:
                rating = st.slider(
                    "Beri Rating",
                    min_value=0,
                    max_value=5,
                    value=current_rating,
                    key=f"rating_{key_prefix}_{book.get('Id', book['Name'])}",
                    help="0 = Belum dibaca, 1-5 = Rating"
                )
            with col_b:
                if rating != current_rating:
                    if st.button("💾 Simpan", key=f"save_{key_prefix}_{book.get('Id', book['Name'])}"):
                        st.session_state.user_ratings[book['Name']] = rating
                        st.success("✅ Rating disimpan!")
                        st.rerun()
            if rating > 0:
                st.success(f"{'⭐' * rating}")
        
        st.markdown('</div>', unsafe_allow_html=True)

# Load datasets
if st.session_state.books_df is None or st.session_state.ratings_df is None:
    books_df, ratings_df, error = load_datasets()
    if error:
        st.error(f"❌ Error loading datasets: {error}")
        st.info("Pastikan file 'book1-100k.csv' dan 'user_rating_0_to_1000.csv' ada di folder yang sama")
        st.stop()
    else:
        st.session_state.books_df = books_df
        st.session_state.ratings_df = ratings_df

books_df = st.session_state.books_df
ratings_df = st.session_state.ratings_df

# Header
st.markdown("""
<div class="header-title">📚 SisRek Book Rating</div>
<div class="header-subtitle">Sistem Rekomendasi Buku dengan Collaborative Filtering</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Login Section
if not st.session_state.logged_in:
    st.markdown("### 🔐 Login untuk Mulai Rating Buku")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown('<div class="login-box">', unsafe_allow_html=True)
        
        unique_users = sorted(ratings_df['ID'].unique())
        
        st.write("**Pilih User ID Anda:**")
        selected_user = st.selectbox("User ID", options=unique_users, label_visibility="collapsed")
        
        st.info(f"💡 Terdapat **{len(unique_users)}** user dalam sistem")
        
        if st.button("🚀 Login", type="primary", use_container_width=True):
            st.session_state.logged_in = True
            st.session_state.current_user = selected_user
            
            user_existing_ratings = ratings_df[ratings_df['ID'] == selected_user]
            for _, row in user_existing_ratings.iterrows():
                st.session_state.user_ratings[row['Name']] = row['Rating_Numeric']
            
            st.success(f"✅ Login berhasil sebagai User #{selected_user}")
            st.rerun()
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    st.stop()

# Sidebar
with st.sidebar:
    st.markdown(f"### 👤 User #{st.session_state.current_user}")
    
    user_data = ratings_df[ratings_df['ID'] == st.session_state.current_user]
    st.metric("📚 Buku Dirating", len(user_data))
    
    if len(user_data) > 0:
        avg_rating = user_data['Rating_Numeric'].mean()
        st.metric("⭐ Rata-rata Rating", f"{avg_rating:.2f}")
    
    st.divider()
    
    if st.button("🚪 Logout", use_container_width=True):
        st.session_state.logged_in = False
        st.session_state.current_user = None
        st.session_state.user_ratings = {}
        st.rerun()
    
    st.divider()
    
    view_mode = st.radio(
        "📋 Menu:",
        ["📊 Dashboard", "🔍 Jelajah Buku", "📚 Rekomendasi Content-Based",
         "🎯 Rekomendasi Collaborative", "🔥 Buku Populer", "📈 Evaluasi RMSE", "⭐ Rating Saya"],
        label_visibility="collapsed"
    )
    
    st.divider()
    st.info("💡 Rating yang Anda beri akan digunakan untuk memberikan rekomendasi personal!")

# Main Content
# =========================

if view_mode == "📊 Dashboard":
    st.header("📊 Dashboard Statistik")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("📚 Total Buku", len(books_df))
    with col2:
        st.metric("👥 Total User", ratings_df['ID'].nunique())
    with col3:
        st.metric("⭐ Total Rating", len(ratings_df))
    with col4:
        st.metric("📊 Rata-rata Rating", f"{ratings_df['Rating_Numeric'].mean():.2f}")

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Distribusi Rating")
        st.bar_chart(ratings_df['Rating_Numeric'].value_counts().sort_index())

    with col2:
        st.subheader("Top 10 Buku Terbanyak Dirating")
        st.bar_chart(ratings_df['Name'].value_counts().head(10))


elif view_mode == "🔍 Jelajah Buku":
    st.header("🔍 Jelajah Buku")

    search = st.text_input("Cari judul buku")
    min_rating = st.slider("Rating minimum", 0.0, 5.0, 4.0)

    filtered = books_df[books_df['Rating'] >= min_rating]
    if search:
        filtered = filtered[filtered['Name'].str.contains(search, case=False, na=False)]

    for idx, book in filtered.head(10).iterrows():
        display_book_card(book, show_rating_input=True, key_prefix=f"browse_{idx}")


elif view_mode == "📚 Rekomendasi Content-Based":
    st.header("📚 Content-Based Recommendation")

    selected_book = st.selectbox(
        "Pilih buku favorit:",
        books_df['Name'].tolist()
    )

    if st.button("Cari Rekomendasi", type="primary"):
        recs, error = get_recommendations_content_based(
            selected_book,
            books_df,
            top_n=10
        )

        if error:
            st.error(error)
        else:
            for idx, book in enumerate(recs):
                display_book_card(
                    book,
                    show_rating_input=True,
                    show_score=True,
                    key_prefix=f"content_{idx}"
                )


elif view_mode == "🎯 Rekomendasi Collaborative":
    st.header("🎯 Collaborative Filtering")

    user_rated_count = len(
        ratings_df[ratings_df['ID'] == st.session_state.current_user]
    )

    if user_rated_count < 3:
        st.warning("Minimal 3 rating untuk collaborative filtering")
    else:
        if st.button("🎯 Dapatkan Rekomendasi", type="primary"):
            recs, error = get_user_based_recommendations(
                st.session_state.current_user,
                ratings_df,
                books_df,
                top_n=10
            )

            if error:
                st.error(error)
            else:
                for idx, book in enumerate(recs):
                    display_book_card(
                        book,
                        show_rating_input=True,
                        show_score=True,
                        key_prefix=f"collab_{idx}"
                    )


elif view_mode == "🔥 Buku Populer":
    st.header("🔥 Popularity-Based Recommendation")

    if st.button("🔥 Tampilkan Buku Populer", type="primary"):
        recs, error = get_popular_recommendations(
            ratings_df,
            books_df,
            st.session_state.current_user,
            top_n=10
        )

        if error:
            st.error(error)
        else:
            for idx, book in enumerate(recs):
                display_book_card(
                    book,
                    show_rating_input=True,
                    show_score=True,
                    key_prefix=f"popular_{idx}"
                )


elif view_mode == "📈 Evaluasi RMSE":
    st.header("📈 Evaluasi Collaborative Filtering")

    test_size = st.slider("Proporsi data test", 0.1, 0.5, 0.2)

    if st.button("📊 Jalankan Evaluasi", type="primary"):
        result, error = evaluate_collaborative_filtering_rmse(
            ratings_df,
            test_size=test_size
        )

        if error:
            st.error(error)
        else:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("RMSE", f"{result['rmse']:.4f}")
            with col2:
                st.metric("MAE", f"{result['mae']:.4f}")
            with col3:
                st.metric("Jumlah Prediksi", result['n_predictions'])


elif view_mode == "⭐ Rating Saya":
    st.header("⭐ Rating Saya")

    if not st.session_state.user_ratings:
        st.info("Belum ada rating")
    else:
        rated_books = books_df[
            books_df['Name'].isin(st.session_state.user_ratings.keys())
        ].copy()

        rated_books['Rating Saya'] = rated_books['Name'].map(
            st.session_state.user_ratings
        )

        st.dataframe(
            rated_books[['Name', 'Authors', 'Rating Saya', 'Rating']],
            use_container_width=True
        )
