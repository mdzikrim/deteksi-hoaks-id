# Data

Isi folder ini **tidak** di-commit ke git (lihat `.gitignore`). Dataset final
dipublikasikan ke HuggingFace Hub; folder ini hanya menampung hasil antara di
mesin lokal / Colab.

## Layout

| Folder | Isi |
|---|---|
| `raw/` | Hasil scraping mentah (`turnbackhoax.jsonl`, `mainstream.jsonl`) + CSV Kaggle |
| `interim/` | Hasil pembersihan sebelum digabung (opsional) |
| `processed/` | `dataset.parquet` final yang dipakai training |

## Skema `dataset.parquet`

Setiap baris satu sampel. Kolom wajib (lihat `hoaks/config.py`):

| Kolom | Tipe | Keterangan |
|---|---|---|
| `text` | str | Isi teks. Untuk hoaks = **narasi** (bukan bantahan) |
| `label` | int | 1 = hoaks, 0 = valid |
| `source` | str | `turnbackhoax`, `cnn`, `kompas`, `detik`, `tempo` |
| `published_date` | str | `YYYY-MM-DD` — dipakai temporal split |
| `url` | str | Sumber asli, untuk audit & tampilan |
| `title` | str | Judul (opsional, untuk retrieval display) |

`source` dan `published_date` bukan sekadar metadata — dua kolom inilah yang
memungkinkan evaluasi temporal dan cross-source. Jangan dibuang.

## Etika

Patuhi `robots.txt` dan ketentuan tiap situs. Scraper sudah rate-limited.
Simpan hanya teks + metadata publik, dan cantumkan atribusi ke Mafindo /
TurnBackHoax.id sebagai sumber label hoaks.
