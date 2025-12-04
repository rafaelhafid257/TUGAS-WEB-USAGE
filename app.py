import streamlit as st
import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, PCA
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report

# --- Konfigurasi Halaman ---
st.set_page_config(page_title="Analisis Berita & Email", layout="wide")

st.title("Aplikasi Analisis Teks: Klasifikasi & Clustering")
st.markdown("---")

# --- Sidebar Navigasi ---
menu = st.sidebar.selectbox("Pilih Menu Analisis", ["Home", "Soal 1: Klasifikasi Berita (LDA)", "Soal 2: Clustering Email"])

# --- Stopwords Manual (Dari Notebook) ---
STOP_WORDS_ID = [
    'ada', 'adalah', 'adanya', 'adapun', 'agak', 'agaknya', 'agar', 'akan', 'akankah', 'akhir', 'akhiri', 'akhirnya', 'aku', 'akulah', 'amat', 'amatlah', 'anda', 'andalah', 'antar', 'antara', 'antaranya', 'apa', 'apaan', 'apabila', 'apakah', 'apalagi', 'apatah', 'artinya', 'asal', 'asalkan', 'atas', 'atau', 'ataukah', 'ataupun', 'awal', 'awalnya', 'bagaimana', 'bagaimanakah', 'bagaimanapun', 'bagi', 'bagian', 'bahkan', 'bahwa', 'bahwasanya', 'bakal', 'bakalan', 'balik', 'banyak', 'bapak', 'baru', 'bawah', 'beberapa', 'begini', 'beginian', 'beginikah', 'beginilah', 'begitu', 'begitukah', 'begitulah', 'begitupun', 'bekerja', 'belakang', 'belakangan', 'belum', 'belumlah', 'benar', 'benarkah', 'benarlah', 'berada', 'berakhir', 'berakhirlah', 'berakhirnya', 'berapa', 'berapakah', 'berapalah', 'berapapun', 'berarti', 'berawal', 'berbagai', 'berdatangan', 'beri', 'berikan', 'berikut', 'berikutnya', 'berjumlah', 'berkali-kali', 'berkata', 'berkehendak', 'berkeinginan', 'berkenaan', 'berlainan', 'berlalu', 'berlangsung', 'berlebihan', 'bermacam', 'bermacam-macam', 'bermaksud', 'bermula', 'bersama', 'bersama-sama', 'bersiap', 'bersiap-siap', 'bertanya', 'bertanya-tanya', 'berturut', 'berturut-turut', 'bertutur', 'berujar', 'berupa', 'besar', 'betul', 'betulkah', 'biasa', 'biasanya', 'bila', 'bilakah', 'bisa', 'bisakah', 'boleh', 'bolehkah', 'bolehlah', 'buat', 'bukan', 'bukankah', 'bukanlah', 'bukannya', 'bulan', 'bung', 'cara', 'caranya', 'cukup', 'cukupkah', 'cukuplah', 'cuma', 'dahulu', 'dalam', 'dan', 'dapat', 'dari', 'daripada', 'datang', 'demi', 'demikian', 'demikianlah', 'dengan', 'depan', 'di', 'dia', 'diakhiri', 'diakhirinya', 'dialah', 'diantara', 'diantaranya', 'diberi', 'diberikan', 'diberikannya', 'dibuat', 'dibuatnya', 'didapat', 'didatangkan', 'digunakan', 'diibaratkan', 'diibaratkannya', 'diingat', 'diingatkan', 'diinginkan', 'dijawab', 'dijelaskan', 'dijelaskannya', 'dikarenakan', 'dikatakan', 'dikatakannya', 'dikerjakan', 'diketahui', 'diketahuinya', 'dikiranya', 'dilakukan', 'dilalui', 'dilihat', 'dimaksud', 'dimaksudkan', 'dimaksudkannya', 'dimaksudnya', 'diminta', 'dimintai', 'dimisalkan', 'dimulai', 'dimulailah', 'dimulainya', 'dimungkinkan', 'dini', 'dipastikan', 'diperbuat', 'diperbuatnya', 'dipergunakan', 'diperkirakan', 'diperlihatkan', 'diperlukan', 'diperlukannya', 'dipersoalkan', 'dipertanyakan', 'dipunyai', 'diri', 'dirinya', 'disampaikan', 'disebut', 'disebutkan', 'disebutkannya', 'disini', 'disinilah', 'ditambahkan', 'ditambahkannya', 'ditanya', 'ditanyai', 'ditanyakan', 'ditegaskan', 'ditujukan', 'ditunjuk', 'ditunjuki', 'ditunjukkan', 'ditunjuknya', 'dituturkan', 'dituturkannya', 'diucapkan', 'diucapkannya', 'diungkapkan', 'dong', 'dulu', 'empat', 'enggak', 'enggaklah', 'entah', 'entahlah', 'guna', 'gunakan', 'hal', 'hampir', 'hanya', 'hanyalah', 'hari', 'harus', 'haruslah', 'harusnya', 'hendak', 'hendaklah', 'hendaknya', 'hingga', 'ia', 'ialah', 'ibarat', 'ibaratnya', 'ibu', 'ikut', 'ingat', 'ingat-ingat', 'ingin', 'inginkah', 'inginkan', 'ini', 'inikah', 'inilah', 'itu', 'itukah', 'itulah', 'jadi', 'jadilah', 'jadinya', 'jangan', 'jangankan', 'janganlah', 'jauh', 'jawab', 'jawaban', 'jawabnya', 'jelas', 'jelaskan', 'jelaslah', 'jelasnya', 'jika', 'jikalau', 'juga', 'jumlah', 'jumlahnya', 'justru', 'kala', 'kalau', 'kalaulah', 'kalaupun', 'kali', 'kalian', 'kami', 'kamilah', 'kamu', 'kamulah', 'kan', 'kapan', 'kapankah', 'kapanpun', 'karena', 'karenanya', 'kasus', 'kata', 'katakan', 'katakanlah', 'katanya', 'ke', 'keadaan', 'kebetulan', 'kecil', 'kedua', 'keduanya', 'keinginan', 'kelak', 'kelima', 'keluar', 'kembali', 'kemudian', 'kemungkinan', 'kemungkinannya', 'kenapa', 'kepada', 'kepadanya', 'kesampaian', 'keseluruhan', 'keseluruhannya', 'keterlaluan', 'ketika', 'khususnya', 'kini', 'kinilah', 'kira', 'kira-kira', 'kiranya', 'kita', 'kitalah', 'kok', 'kurang', 'lagi', 'lagian', 'lah', 'lain', 'lainnya', 'lalu', 'lama', 'lamanya', 'lanjut', 'lanjutnya', 'lebih', 'lewat', 'lima', 'luar', 'macam', 'maka', 'makanya', 'makin', 'malah', 'malahan', 'mampu', 'mampukah', 'mana', 'manakala', 'manalagi', 'masa', 'masalah', 'masalahnya', 'masih', 'masihkah', 'masing', 'masing-masing', 'mau', 'maupun', 'melainkan', 'melakukan', 'melalui', 'melihat', 'melihatnya', 'memang', 'memastikan', 'memberi', 'memberikan', 'membuat', 'memerlukan', 'memihak', 'meminta', 'memintakan', 'memisalkan', 'memperbuat', 'mempergunakan', 'memperkirakan', 'memperlihatkan', 'mempersiapkan', 'mempersoalkan', 'mempertanyakan', 'mempunyai', 'memulai', 'memungkinkan', 'menjadi', 'menjawab', 'menjelaskan', 'menuju', 'menurut', 'menuturkan', 'menyampaikan', 'menyangkut', 'menyatakan', 'menyebutkan', 'menyeluruh', 'menyiapkan', 'merasa', 'mereka', 'merekalah', 'merupakan', 'meski', 'meskipun', 'meyakini', 'meyakinkan', 'minta', 'mirip', 'misal', 'misalkan', 'misalnya', 'mula', 'mulai', 'mulailah', 'mulanya', 'mungkin', 'mungkinkah', 'nah', 'naik', 'namun', 'nanti', 'nantinya', 'nyaris', 'nyatanya', 'oleh', 'olehnya', 'pada', 'padahal', 'padanya', 'pak', 'paling', 'panjang', 'pantas', 'para', 'pasti', 'pastilah', 'penting', 'pentingnya', 'per', 'percuma', 'perlu', 'perlukah', 'perlunya', 'pernah', 'persoalan', 'pertama', 'pertama-tama', 'pertanyaan', 'pertanyakan', 'pihak', 'pihaknya', 'pukul', 'pula', 'pun', 'punya', 'rasa', 'rasanya', 'rata', 'rupanya', 'saat', 'saatnya', 'saja', 'sajalah', 'salam', 'saling', 'sama', 'sama-sama', 'sambil', 'sampai', 'sampai-sampai', 'sampaikan', 'sana', 'sangat', 'sangatlah', 'sangkut', 'satu', 'saya', 'sayalah', 'se', 'sebab', 'sebabnya', 'sebagai', 'sebagaimana', 'sebagainya', 'sebagian', 'sebaik', 'sebaik-baiknya', 'sebaiknya', 'sebaliknya', 'sebanyak', 'sebelum', 'sebelumnya', 'sebenarnya', 'seberapa', 'sebesar', 'sebetulnya', 'sebisanya', 'sebuah', 'sebut', 'sebutlah', 'sebutnya', 'secara', 'secukupnya', 'sedang', 'sedangkan', 'sedemikian', 'sedikit', 'sedikitnya', 'seenaknya', 'segala', 'segalanya', 'segera', 'seharusnya', 'sehingga', 'seingat', 'sejak', 'sejauh', 'sejenak', 'sejumlah', 'sekadar', 'sekadarnya', 'sekali', 'sekali-kali', 'sekalian', 'sekaligus', 'sekalipun', 'sekarang', 'sekaranglah', 'sekecil', 'seketika', 'sekiranya', 'sekitar', 'sekitarnya', 'sela', 'selain', 'selaku', 'selalu', 'selama', 'selama-lamanya', 'selamanya', 'selanjutnya', 'seluruh', 'seluruhnya', 'semacam', 'semakin', 'semampu', 'semampunya', 'semasa', 'semasih', 'semata', 'semata-mata', 'semaunya', 'sementara', 'semisal', 'semisalnya', 'sempat', 'semua', 'semuanya', 'semula', 'sendiri', 'sendirian', 'sendirinya', 'seolah', 'seolah-olah', 'seorang', 'sepanjang', 'sepantasnya', 'sepantasnyalah', 'seperlunya', 'seperti', 'sepertinya', 'sepeserpun', 'sering', 'seringnya', 'serta', 'serupa', 'sesaat', 'sesampai', 'sesegera', 'sesekali', 'seseorang', 'sesuatu', 'sesuatunya', 'sesudah', 'sesudahnya', 'setelah', 'setempat', 'setengah', 'seterusnya', 'setiap', 'setiba', 'setibanya', 'setidak-tidaknya', 'setidaknya', 'setinggi', 'seusai', 'sewaktu', 'siap', 'siapa', 'siapakah', 'siapapun', 'sini', 'sinilah', 'soal', 'soalnya', 'suatu', 'sudah', 'sudahkah', 'sudahlah', 'supaya', 'tadi', 'tadinya', 'tahu', 'tahun', 'tak', 'tambah', 'tambahnya', 'tampak', 'tampaknya', 'tandas', 'tandasnya', 'tanpa', 'tanya', 'tanyakan', 'tanyanya', 'tapi', 'tegas', 'tegasnya', 'telah', 'tempat', 'tengah', 'tentang', 'tentu', 'tentulah', 'tentunya', 'tepat', 'terakhir', 'terang', 'terbanyak', 'terdahulu', 'terdapat', 'terdiri', 'terhadap', 'terhadapnya', 'teringat', 'teringat-ingat', 'terjadi', 'terjadilah', 'terjadinya', 'terkira', 'terlalu', 'terlebih', 'terlihat', 'termasuk', 'ternyata', 'tersampaikan', 'tersebut', 'tersebutlah', 'tertentu', 'tertuju', 'terus', 'terutama', 'tetap', 'tetapi', 'tiap', 'tiba', 'tiba-tiba', 'tidak', 'tidakkah', 'tidaklah', 'toh', 'tunjuk', 'turut', 'tutur', 'tuturnya', 'ucap', 'ucapnya', 'ujar', 'ujarnya', 'umum', 'umumnya', 'ungkap', 'ungkapnya', 'untuk', 'usah', 'usai', 'wah', 'wahai', 'waktu', 'waktunya', 'walau', 'walaupun', 'wong', 'yaitu', 'yakin', 'yakni', 'yang'
]

# --- Fungsi Preprocessing ---
def preprocess_text_id(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = re.sub(r'[^\w\s]', '', text)
    tokens = [word for word in text.split() if word not in STOP_WORDS_ID]
    return " ".join(tokens)

def preprocess_email_text(text):
    if isinstance(text, str):
        text = text.lower()
        text = re.sub(r'\d+', '', text)
        text = re.sub(r'[^\w\s]', '', text)
        return " ".join(text.split())
    return ""

# ==========================================
# HOME
# ==========================================
if menu == "Home":
    st.subheader("Selamat Datang di Aplikasi UTS PPW")
    st.info("Silakan pilih menu di sidebar untuk menjalankan analisis:")
    st.markdown("""
    1. **Klasifikasi Berita**: Menggunakan LDA untuk ekstraksi fitur dan klasifikasi Naive Bayes & SVM.
    2. **Clustering Email**: Menggunakan TF-IDF, Elbow Method, dan K-Means.
    """)

# ==========================================
# SOAL 1: KLASIFIKASI BERITA
# ==========================================
elif menu == "Soal 1: Klasifikasi Berita (LDA)":
    st.header("Analisis Soal 1: Klasifikasi Berita")
    st.markdown("Klasifikasi berita menggunakan Topic Modeling (LDA) sebagai ekstraksi fitur.")

    # Upload File
    uploaded_file = st.file_uploader("Upload file Berita.csv", type=["csv"])
    
    if uploaded_file is not None:
        df_berita = pd.read_csv(uploaded_file)
        st.write("### Preview Data:", df_berita.head())

        if st.button("Mulai Proses Klasifikasi"):
            with st.spinner('Sedang memproses data...'):
                # 1. Preprocessing
                df_berita = df_berita[['berita', 'kategori']].dropna()
                df_berita['berita_bersih'] = df_berita['berita'].apply(preprocess_text_id)
                
                st.success("Preprocessing Selesai!")
                
                # 2. LDA Extraction
                vectorizer = CountVectorizer(max_df=0.95, min_df=2)
                dtm = vectorizer.fit_transform(df_berita['berita_bersih'])
                
                n_topics = 5
                lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
                lda_features = lda.fit_transform(dtm)
                
                st.write(f"**Ukuran Fitur LDA:** {lda_features.shape}")
                
                # Tampilkan Topik LDA
                st.write("### Kata Kunci per Topik (LDA):")
                feature_names = vectorizer.get_feature_names_out()
                for topic_idx, topic in enumerate(lda.components_):
                    top_words = [feature_names[i] for i in topic.argsort()[:-11:-1]]
                    st.write(f"**Topik #{topic_idx}:** {', '.join(top_words)}")

                # 3. Klasifikasi
                X = lda_features
                y = df_berita['kategori']
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

                col1, col2 = st.columns(2)

                # Naive Bayes
                with col1:
                    st.subheader("Naive Bayes")
                    nb = MultinomialNB()
                    nb.fit(X_train, y_train)
                    y_pred_nb = nb.predict(X_test)
                    acc_nb = accuracy_score(y_test, y_pred_nb)
                    st.metric("Akurasi", f"{acc_nb:.2%}")
                    st.text("Classification Report:")
                    st.text(classification_report(y_test, y_pred_nb, zero_division=0))

                # SVM
                with col2:
                    st.subheader("Support Vector Machine (SVM)")
                    svm = SVC(kernel='linear', random_state=42)
                    svm.fit(X_train, y_train)
                    y_pred_svm = svm.predict(X_test)
                    acc_svm = accuracy_score(y_test, y_pred_svm)
                    st.metric("Akurasi", f"{acc_svm:.2%}")
                    st.text("Classification Report:")
                    st.text(classification_report(y_test, y_pred_svm, zero_division=0))

# ==========================================
# SOAL 2: CLUSTERING EMAIL
# ==========================================
elif menu == "Soal 2: Clustering Email":
    st.header("Analisis Soal 2: Clustering Email")
    st.markdown("Clustering dokumen email menggunakan K-Means dan TF-IDF.")

    uploaded_file_spam = st.file_uploader("Upload file spam.csv", type=["csv"])

    if uploaded_file_spam is not None:
        # Load dengan encoding latin1 sesuai notebook
        df_email = pd.read_csv(uploaded_file_spam, encoding='latin1')
        df_email = df_email.iloc[:, :2]
        df_email.columns = ['label', 'text']
        df_email.dropna(subset=['text'], inplace=True)
        
        st.write("### Preview Data Email:", df_email.head())

        # Preprocessing & TF-IDF
        df_email['text_bersih'] = df_email['text'].apply(preprocess_email_text)
        
        tfidf_vectorizer = TfidfVectorizer(max_df=0.90, min_df=5, stop_words='english')
        X_tfidf = tfidf_vectorizer.fit_transform(df_email['text_bersih'])
        
        st.write(f"**Dimensi Matriks TF-IDF:** {X_tfidf.shape}")

        # --- Elbow Method ---
        st.subheader("1. Metode Elbow (Mencari K Optimal)")
        if st.button("Hitung Elbow Method"):
            wcss = []
            K_range = range(2, 11)
            
            progress_bar = st.progress(0)
            for i, k in enumerate(K_range):
                kmeans_temp = KMeans(n_clusters=k, random_state=42, n_init=10)
                kmeans_temp.fit(X_tfidf)
                wcss.append(kmeans_temp.inertia_)
                progress_bar.progress((i + 1) / len(K_range))
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(K_range, wcss, marker='o', linestyle='--')
            ax.set_title('Elbow Method')
            ax.set_xlabel('Jumlah Cluster (k)')
            ax.set_ylabel('WCSS')
            ax.set_xticks(K_range)
            ax.grid(True)
            st.pyplot(fig)

        # --- Clustering Final ---
        st.markdown("---")
        st.subheader("2. Hasil Clustering & Visualisasi")
        
        num_clusters = st.slider("Pilih Jumlah Cluster (K)", min_value=2, max_value=10, value=4)
        
        if st.button("Jalankan K-Means"):
            kmeans = KMeans(n_clusters=num_clusters, random_state=42, n_init=10)
            kmeans.fit(X_tfidf)
            df_email['cluster'] = kmeans.labels_
            
            # Tampilkan Distribusi
            st.write("Distribusi Cluster:")
            st.bar_chart(df_email['cluster'].value_counts())

            # Tampilkan Top Terms
            st.write("### Kata Kunci per Cluster:")
            order_centroids = kmeans.cluster_centers_.argsort()[:, ::-1]
            terms = tfidf_vectorizer.get_feature_names_out()
            
            for i in range(num_clusters):
                top_terms = [terms[ind] for ind in order_centroids[i, :10]]
                st.write(f"**Cluster {i}:** {', '.join(top_terms)}")

            # Visualisasi PCA
            st.write("### Visualisasi PCA (2D)")
            pca = PCA(n_components=2)
            # Ubah ke dense array untuk PCA (hati-hati memori jika data sangat besar)
            scatter_plot_points = pca.fit_transform(X_tfidf.toarray())
            
            df_plot = pd.DataFrame({
                'pca_1': scatter_plot_points[:, 0],
                'pca_2': scatter_plot_points[:, 1],
                'cluster': df_email['cluster']
            })
            
            fig_pca, ax_pca = plt.subplots(figsize=(12, 8))
            sns.scatterplot(
                x='pca_1', y='pca_2',
                hue='cluster',
                data=df_plot,
                palette="viridis",
                legend="full",
                alpha=0.8,
                ax=ax_pca
            )
            ax_pca.set_title(f'Visualisasi Cluster Email (k={num_clusters})')
            st.pyplot(fig_pca)