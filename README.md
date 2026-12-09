# Deteksi Hoaks ID

> Sistem deteksi hoaks berbahasa Indonesia yang menggabungkan **pencarian semantik** ke arsip cek-fakta dengan **klasifikasi IndoBERT** — plus evaluasi yang jujur pada kondisi dunia nyata.

Bahasa Inggris ringkas: *A hybrid retrieval + IndoBERT hoax detector for Indonesian news, with honest real-world evaluation (temporal & cross-source splits).*

---

## Kenapa proyek ini berbeda

Topik "klasifikasi hoaks dengan IndoBERT" sudah banyak dibuat, tapi hampir semua berhenti di pola yang sama: *scrape → fine-tune → lapor akurasi 95–99% → prototipe*. Proyek ini sengaja mengambil tiga celah yang jarang disentuh:

1. **Evaluasi realistis, bukan angka mengkilap.** Selain random split, kami menguji **temporal split** (latih data lama, uji hoaks baru) dan **cross-source split** (satu media di-hold-out penuh). Ini membongkar *source-style leakage* — model yang sebenarnya cuma menghafal gaya tulisan media, bukan mendeteksi kebohongan. Akurasi "97%" sering runtuh di sini, dan itulah temuannya.
2. **Arsitektur hybrid retrieval + klasifikasi.** Jika klaim cocok dengan hoaks yang sudah pernah dibantah Mafindo, sistem mengembalikan **artikel bantahan bersumber manusia** (presisi). Jika tidak, baru IndoBERT memberi **indikasi**. Prototipe akademik umumnya klasifikasi saja; chatbot publik (Kalimasada) pencarian kata kunci saja — belum ada yang menggabungkan keduanya.
3. **Explainability di antarmuka.** Hasil disertai highlight kata pemicu (LIME) dan tautan cek-fakta, bukan sekadar label + persen.

---

## Arsitektur

```
Pipeline offline (Colab/Kaggle GPU)          Aplikasi web (HF Spaces / Docker)
┌──────────────────────────────┐            ┌───────────────────────────────┐
│ scrape TurnBackHoax + media  │            │  input teks / URL             │
│        ↓ preprocess + dedup  │            │        ↓                      │
│  dataset.parquet (berlabel)  │            │  stage 1: retrieval (FAISS)   │
│        ↓            ↓         │  artefak   │        ↓ tak cocok            │
│  FAISS index   IndoBERT (HF) │ ─────────► │  stage 2: IndoBERT klasifikasi│
└──────────────────────────────┘            │        ↓                      │
                                            │  verdict + skor + highlight   │
                                            └───────────────────────────────┘
```

Detail tiap komponen ada di docstring modul `hoaks/`.

## Struktur repo

```
hoaks/            # package inti (importable)
  config.py       # path, label, nama model — satu sumber kebenaran
  scraping/       # base session sopan + scraper turnbackhoax & media
  data/           # preprocess.py, splits.py (random/temporal/cross-source)
  models/         # baseline.py (TF-IDF), indobert.py, retrieval.py (FAISS)
  pipeline/       # orchestrator.py — logika hybrid 2 tahap
  explain/        # lime_explainer.py
  eval/           # metrics.py, harness.py (jalankan 4 skenario sekaligus)
scripts/          # CLI: scrape, build_dataset, train_*, build_index, make_report
backend/          # Django REST API (endpoint /api/check)
frontend/         # React + Vite (form + kartu hasil)
notebooks/        # EDA & analisis error
data/, reports/   # artefak lokal (tidak di-commit)
```

## Quickstart

### 1. Jalankan aplikasi (mode degraded — tanpa model, untuk cek UI)

```bash
python -m venv .venv && .venv\Scripts\activate     # Windows
pip install -r requirements.txt -r backend/requirements.txt

# Terminal A — backend
cd backend && python manage.py runserver

# Terminal B — frontend
cd frontend && npm install && npm run dev
```

Buka http://localhost:5173. Tanpa model terlatih, API membalas respons **stub berlabel `degraded`** supaya UI bisa dikembangkan lebih dulu — tidak pernah menyamar sebagai prediksi asli.

### 2. Jumpstart — latih model tanpa scraping (data Kaggle)

Ingin langsung melatih tanpa menunggu scraper? Unduh dataset publik dari Kaggle:

```bash
pip install kagglehub                  # + siapkan token Kaggle (lihat docstring skrip)
python scripts/download_kaggle.py      # -> data/processed/dataset.parquet
python scripts/train_baseline.py       # langsung dapat angka pertama
```

Catatan jujur: data Kaggle ini umumnya hanya berisi teks + label (tanpa tanggal/sumber asli), jadi **hanya cocok untuk random split**. Evaluasi temporal & cross-source tetap butuh data hasil scraping sendiri.

### 3. Pipeline penuh (data sungguhan)

```bash
python scripts/scrape.py turnbackhoax --max-pages 40
python scripts/scrape.py mainstream --limit 300
python scripts/build_dataset.py            # -> data/processed/dataset.parquet
python scripts/train_baseline.py           # baseline TF-IDF, 4 skenario
python scripts/train_indobert.py           # IndoBERT (butuh GPU) + --focal-loss
python scripts/build_index.py              # index FAISS untuk retrieval
python scripts/make_report.py              # gabung metrik -> reports/summary.md
```

Setelah `models/indobert-hoaks` dan `models/factcheck_index` ada, backend otomatis keluar dari mode degraded.

## Evaluasi

Semua model dinilai lewat `hoaks/eval/harness.py` dengan metrik yang sama (macro-F1, recall kelas hoaks, ROC-AUC, confusion matrix).

Hasil baseline pada dataset gabungan (5.293 baris, 81,4% berlabel hoaks). Angka mentahnya di `reports/metrics_tfidf_logreg.csv`. Semua pakai ambang keputusan 0,5.

| Model | Skenario | n test | Baseline mayoritas | Accuracy | F1-macro | Recall (hoaks) | Precision (hoaks) | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| TF-IDF + LogReg | random | 530 | 0,813 | 0,828 | **0,735** | 0,875 | 0,911 | 0,848 |
| TF-IDF + LogReg | random, teks pendek | 221 | — | 0,769 | 0,615 | 0,829 | 0,891 | 0,734 |
| TF-IDF + LogReg | temporal | 515 | 0,515 | 0,713 | **0,682** | 0,992 | 0,643 | **0,972** |
| TF-IDF + LogReg | cross-source ⚠ | 100 | 1,000 | 0,980 | 0,495 | — | — | — |
| IndoBERT | semua | — | | belum dilatih | | | | |

**Baca F1-macro, bukan accuracy.** Pada split random, 81,3% test set berlabel hoaks, jadi menjawab "hoaks" untuk semua masukan sudah memberi accuracy 0,813. Baseline hanya mengalahkannya 1,5 poin.

**Temporal mengalahkan baseline-nya dengan selisih nyata** (0,713 lawan 0,515), jadi inilah pertama kalinya evaluasi temporal proyek ini menghasilkan angka yang berarti. Rinciannya di bawah, karena bentuk kegagalannya lebih informatif daripada skornya.

⚠ **Pada cross-source, hanya `accuracy` yang boleh dibaca.** Test set-nya satu kelas (100 valid, 0 hoaks), jadi precision dan recall kelas hoaks mengembalikan 0 karena pembaginya nol, dan ROC-AUC tidak terdefinisi. Yang 0,980 itu *specificity*: dari 100 artikel asli milik media yang tidak pernah dilihat model, hanya 2 yang salah dituduh hoaks.

### Apa yang sebenarnya gagal pada split temporal

Confusion matrix di ambang 0,5:

| | Diprediksi hoaks | Diprediksi valid |
|---|---|---|
| **Sebenarnya hoaks** (265) | 263 | 2 |
| **Sebenarnya valid** (250) | **146** | 104 |

Model menangkap 99,2% hoaks tapi salah menuduh **58,4% berita asli**. ROC-AUC 0,972 memperlihatkan pemisahan kelasnya sebenarnya bagus, jadi masalahnya ambang, bukan daya pisah.

Penyebabnya terbukti pergantian sumber, bukan pergeseran waktu. Skor hoaks rata-rata yang diberikan model ke baris valid:

| Kelompok | Sumber | Skor rata-rata | Dituduh hoaks |
|---|---|---|---|
| 677 baris valid di **train** | arsip Kaggle | 0,313 | — |
| 100 baris valid di test | `cnn` | 0,505 | 54% |
| 100 baris valid di test | `detik` | 0,543 | 62% |
| 50 baris valid di test | `antara` | 0,544 | 60% |

Model menempatkan teks valid bergaya arsip jauh di bawah ambang, tapi lede berita tepat di garis batas, karena tidak pernah melihat satu pun lede berita berlabel valid saat latihan. Ketiga media berperilaku sama, jadi ini register tulisan, bukan keanehan satu media. Hasil cross-source menguatkannya: di sana model tetap melatih pada lede detik dan antara, lalu menangani cnn dengan benar 98%.

**Mengapa ini tidak diperbaiki dengan menggeser ambang.** Menggeser ke 0,70 memang menaikkan F1-macro test ke 0,916, tapi angka itu dipilih dengan melihat test set, jadi tidak sah dikutip. Memilihnya di validation set pun tidak bisa: val berisi 515 baris dengan 99,8% hoaks dan tepat **1** baris valid, karena seluruh 250 baris media bertanggal 7–8 Desember 2026 dan jatuh ke jendela test. Perbaikannya ada di data, yaitu berita valid yang tersebar merata sepanjang rentang waktu, bukan di kode.

### Dataset sekarang, dan keadaan tiap split

Setelah scraping sendiri (lihat `scripts/scrape.py`), dataset jadi 5.293 baris, 81,4% hoaks, rentang 31 Juli 2015 sampai 8 Desember 2026.

| Sumber | Hoaks | Valid |
|---|---|---|
| `kaggle:turnbackhoax` | 3.311 | 733 |
| `turnbackhoax` (hasil scrape) | 998 | 1 |
| `cnn` | 0 | 100 |
| `detik` | 0 | 100 |
| `antara` | 0 | 50 |

Keadaan tiap skenario pada dataset ini:

| Skenario | n test | Komposisi test | Baseline mayoritas | Sah? |
|---|---|---|---|---|
| random | 530 | 81,3% hoaks | 0,813 | ya |
| temporal | 515 | **51,5% hoaks** | **0,515** | ya, dengan catatan |
| cross-source (holdout `cnn`) | 100 | 0% hoaks | 1,000 | tidak |

**Temporal sudah bisa dipakai.** Test set-nya 265 hoaks lawan 250 valid, rentang 10 September – 8 Desember 2026, jadi setiap angka di atas 0,515 adalah sinyal nyata. Catatannya: seluruh 677 baris valid di train berasal dari arsip Kaggle sementara seluruh 250 baris valid di test berasal dari media, karena RSS hanya membawa artikel terbaru dan semuanya menumpuk di ujung timeline. Jadi waktu dan sumber ikut bercampur di sini. Penurunan skor **tidak** bisa diklaim murni sebagai concept drift. Memisahkan keduanya butuh berita valid yang tersebar merata sepanjang 2015–2026, yang tidak bisa didapat dari RSS.

**Cross-source masih belum bisa dipakai.** Menahan `cnn` menghasilkan test set satu kelas (100 valid, 0 hoaks), persis label-source confound yang ditulis di docstring `cross_source_split`: hoaks hanya datang dari arsip cek-fakta, valid hanya dari media, jadi menahan satu media membuang seluruh kelas hoaks dari test. Yang terukur baru *specificity*, yaitu apakah model salah menuduh berita asli dari media yang belum pernah dilihatnya. Untuk test dua kelas, dibutuhkan baris hoaks dari sumber cek-fakta kedua (database hoaks Komdigi, Cek Fakta Liputan6; Tempo tidak bisa, lihat `scraping/mainstream.py`).

**Yang dicari:** selisih antara `random` dan `temporal`. Selisih besar = bukti kuantitatif bahwa performa dunia nyata lebih rendah dari klaim literatur. Baseline harus dilatih ulang pada dataset 5.293 baris ini sebelum tabel di atas bisa diisi untuk skenario temporal.

### Retrieval (stage 1)

Indeks terbangun dari 3.326 fact-check berlabel hoaks: 768 dimensi, `IndexFlatIP` atas vektor yang dinormalkan, ambang 0,75. Perilaku pada pengujian manual:

| Masukan | Skor tertinggi | Keputusan |
|---|---|---|
| Teks klaim yang sudah terindeks | 1,000 | diambil |
| Pertanyaan tak berkaitan (resep masakan) | 0,488 | ditolak ambang |
| Klaim hoaks masuk akal yang belum terindeks | 0,628 | ditolak ambang, diteruskan ke stage 2 |

Dengan ambang 0,75, stage 1 praktis hanya menangkap daur ulang klaim yang nyaris serupa kata per kata. Untuk hoaks Indonesia itu masuk akal karena hoaks sering diunggah ulang apa adanya, tapi parafrase tetap jatuh ke classifier.

## Batasan (ditulis terbuka)

- Mengklasifikasi berdasarkan **pola bahasa**, bukan memverifikasi fakta. Klaim baru yang ditulis rapi bisa lolos. Posisikan sebagai **alat bantu indikasi**, keputusan akhir di tangan manusia.
- Belum memantau media sosial real-time; lebih lemah pada bahasa gaul/daerah.
- Model perlu retraining berkala karena hoaks terus berevolusi (concept drift).
- **Korpus jumpstart berhenti di Agustus 2020** dan condong ke hoaks seputar Covid-19. Indeks retrieval mewarisi kecondongan itu, jadi klaim di luar topik dan periode tersebut jarang dapat padanan. Isu ini hilang setelah scraper dijalankan sendiri.
- **Kolom `url` kosong di seluruh data jumpstart**, sehingga stage 1 baru bisa mengembalikan judul dan skor, belum tautan bantahannya. Padahal nilai utama retrieval justru pada sitasi yang bisa diperiksa manusia. `scripts/scrape.py turnbackhoax` yang mengisi kekurangan ini.

## Kredit & sumber

- Label hoaks: [TurnBackHoax.id / Mafindo](https://turnbackhoax.id).
- Model dasar: [IndoBERT (IndoNLU)](https://huggingface.co/indobenchmark).
- Statistik latar: Komdigi & Mafindo (lihat laporan proyek untuk sitasi lengkap).

## Lisensi

MIT (kode). Data mengikuti ketentuan masing-masing sumber.
