# 🎓 Analisis & Prediksi Performa Siswa Menggunakan MLJAR AutoML

Proyek ini berfokus pada analisis data eksploratif (EDA), prapemrosesan data (*preprocessing*), serta pemodelan prediktif untuk memprediksi nilai ujian siswa (`Exam_Score`) berdasarkan berbagai faktor akademis, lingkungan, dan demografis. Menggunakan pendekatan **Automated Machine Learning (AutoML)** dengan *framework* **MLJAR-supervised**, proyek ini menghasilkan model regresi yang akurat sekaligus transparan (*explainable*).

---

## 🚀 Alur Kerja Proyek (Workflow)

### 1. Exploratory Data Analysis (EDA)
* **Pemeriksaan Struktur Data:** Memuat dataset (`Student Performance.csv`) untuk meninjau tipe data dan gambaran awal baris data menggunakan `pandas`.
* **Identifikasi Missing Values:** Menemukan nilai yang hilang pada kolom kategorikal seperti `Parental_Education_Level`, `Teacher_Quality`, dan `Distance_from_Home`.
* **Visualisasi Distribusi:** Menampilkan histogram dan estimasi kepadatan (KDE) untuk fitur numerik utama (`Hours_Studied`, `Previous_Scores`, `Exam_Score`).
* **Analisis Korelasi:** Menghitung matriks korelasi Pearson guna mengidentifikasi pengaruh linear antar variabel, di mana variabel `Previous_Scores` ditemukan sebagai penggerak utama (*primary driver*).

### 2. Prapemrosesan Data & Feature Engineering
* **Imputasi Missing Values:** Mengisi data kategorikal yang hilang menggunakan nilai **Modus** dari masing-masing kolom agar tidak merusak distribusi asli.
* **Penanganan Data Tidak Logis:** Mendeteksi nilai `0` pada fitur krusial (seperti waktu belajar atau nilai sebelumnya) dan menggantinya menggunakan nilai **Median** yang lebih tangguh (*robust*).
* **Encoding Variabel Kategorikal:** Mengubah fitur non-numerik nominal dan ordinal menjadi representasi angka biner menggunakan **One-Hot Encoding**.
* **Penanganan Outlier (Capping):** Membatasi nilai-nilai ekstrem pada fitur numerik (`Hours_Studied`, `Physical_Activity`, `Sleep_Hours`, `Previous_Scores`) menggunakan metode batas IQR (*Interquartile Range*) tanpa harus menghapus baris data.
* **Feature Scaling:** Menstandardisasi rentang nilai fitur numerik menggunakan **StandardScaler** (rata-rata 0 dan standar deviasi 1) untuk mengoptimalkan performa algoritma pembelajaran.

### 3. Pemodelan dengan AutoML (MLJAR)
* **Pembagian Data:** Memisahkan data menjadi *Training Set* (80%) dan *Test Set* (20%).
* **Mode 'Explain' MLJAR:** Melatih berbagai algoritma *machine learning* secara otomatis di bawah mode `'Explain'`. Mode ini berfokus pada akurasi tinggi sekaligus transparansi model dengan otomatis menghasilkan visualisasi performa dan nilai SHAP.
* **Ensemble Modeling:** Membangun model kombinasi (*Ensemble*) terbaik dari sekumpulan model individu untuk meningkatkan performa prediksi akhir.

### 4. Evaluasi & Interpretasi Model
* **Metrik Evaluasi:** Menguji model regresi menggunakan tiga metrik utama:
    * **R-squared ($R^2$):** Mencapai **~95.76%**, menandakan variabilitas nilai ujian mampu dijelaskan dengan sangat baik oleh fitur di dalam model.
    * **RMSE (Root Mean Squared Error):** Mencapai **~2.25**, yang berarti rata-rata prediksi meleset hanya sekitar 2.25 poin dari nilai asli.
    * **MAE (Mean Absolute Error):** Digunakan sebagai pembanding kesalahan rata-rata yang lebih minim sensitivitas terhadap pencilan ekstrem.
* **SHAP Importance Plot:** Mengintegrasikan visualisasi kontribusi fitur berbasis nilai SHAP untuk memahami fitur apa saja yang paling memengaruhi keputusan model dalam memprediksi skor siswa.

---

## 🛠️ Prasyarat & Library yang Digunakan

Pastikan Anda memiliki Python versi 3.8 atau yang lebih baru, lalu instal pustaka berikut:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn mljar-supervised
