# Notebooks

Notebook eksploratif. Logika yang sudah matang dipindahkan ke package `hoaks/`
agar bisa diuji dan dipakai ulang — notebook hanya untuk eksplorasi & narasi.

Notebook tersedia:

- **`train_indobert_colab.ipynb`** — notebook utama untuk Google Colab (T4 GPU).
  Clone repo + pakai ulang package `hoaks/`, lalu: muat dataset, EDA, latih model
  deployable (random split), jalankan evaluasi jujur (temporal & cross-source),
  analisis error, dan push model ke HuggingFace Hub. Berisi juga catatan
  "caveat data" yang penting untuk menafsirkan hasil temporal/cross-source.

Ide notebook lanjutan (buat sendiri sesuai kebutuhan laporan):

- EDA lebih dalam per kategori hoaks (politik, kesehatan, penipuan).
- Analisis error terperinci: ambil 30–50 sampel salah klasifikasi, kelompokkan
  pola kesalahan (satir, berita valid bergaya sensasional, hoaks yang meniru
  gaya jurnalistik, dll).

Alternatif via CLI (kalau punya GPU lokal): `python scripts/train_indobert.py`.
