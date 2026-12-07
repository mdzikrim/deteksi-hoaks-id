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

Semua model dinilai lewat `hoaks/eval/harness.py` dengan metrik yang sama (macro-F1, recall kelas hoaks, ROC-AUC, confusion matrix). Tabel hasil diisi setelah training:

| Model | Skenario | Accuracy | F1-macro | Recall (hoaks) |
|---|---|---|---|---|
| TF-IDF + LogReg | random | _isi_ | _isi_ | _isi_ |
| IndoBERT | random | _isi_ | _isi_ | _isi_ |
| IndoBERT | temporal | _isi_ | _isi_ | _isi_ |
| IndoBERT | cross-source | _isi_ | _isi_ | _isi_ |

**Yang dicari:** selisih antara `random` dan `temporal`/`cross-source`. Selisih besar = bukti kuantitatif bahwa performa dunia nyata lebih rendah dari klaim literatur.

## Batasan (ditulis terbuka)

- Mengklasifikasi berdasarkan **pola bahasa**, bukan memverifikasi fakta. Klaim baru yang ditulis rapi bisa lolos. Posisikan sebagai **alat bantu indikasi**, keputusan akhir di tangan manusia.
- Belum memantau media sosial real-time; lebih lemah pada bahasa gaul/daerah.
- Model perlu retraining berkala karena hoaks terus berevolusi (concept drift).

## Kredit & sumber

- Label hoaks: [TurnBackHoax.id / Mafindo](https://turnbackhoax.id).
- Model dasar: [IndoBERT (IndoNLU)](https://huggingface.co/indobenchmark).
- Statistik latar: Komdigi & Mafindo (lihat laporan proyek untuk sitasi lengkap).

## Lisensi

MIT (kode). Data mengikuti ketentuan masing-masing sumber.
