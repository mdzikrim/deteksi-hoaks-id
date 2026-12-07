"""Unduh dataset hoaks dari Kaggle sebagai JUMPSTART.

Tujuan: biar kamu bisa langsung melatih model dalam hitungan menit tanpa
menunggu scraper selesai. Dataset default:
    muhammadghazimuharam/indonesiafalsenews

    python scripts/download_kaggle.py
    python scripts/download_kaggle.py --slug OWNER/NAMA --text-col narasi --label-col label

Output: data/processed/dataset.parquet (siap dipakai train_baseline.py / notebook).

PENTING — batasan data jumpstart:
    Dataset Kaggle umumnya tidak punya kolom `source` dan `published_date` yang
    rapi. Skrip ini mengisinya dengan placeholder, jadi data ini hanya cocok
    untuk evaluasi **random split**. Evaluasi jujur (temporal & cross-source)
    tetap butuh data hasil scraping sendiri yang punya tanggal + sumber asli.

AUTENTIKASI KAGGLE (sekali saja):
    Kaggle kini memakai token tunggal (format baru berawalan "KGAT_"), bukan lagi
    file kaggle.json. Ambil di: kaggle.com -> Settings -> API -> "Create New Token".
    Beri token itu ke kagglehub lewat salah satu cara:
      - simpan token (apa adanya, tanpa tanda kutip) di file  ~/.kaggle/access_token
        Windows: C:\\Users\\<kamu>\\.kaggle\\access_token
      - atau set environment variable  KAGGLE_API_TOKEN=<token>
      - atau jalankan sekali:  python -c "import kagglehub; kagglehub.login()"
    Pastikan kagglehub terbaru:  pip install -U kagglehub
"""
from __future__ import annotations

import argparse
import glob
import sys
from pathlib import Path

import pandas as pd

# Jalankan langsung (python scripts/download_kaggle.py) -> taruh root repo di sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hoaks.config import HOAX_SOURCE, PROCESSED_DIR, REQUIRED_COLUMNS

DEFAULT_SLUG = "muhammadghazimuharam/indonesiafalsenews"

# Nama kolom yang mungkin dipakai berbagai dataset hoaks Indonesia.
TEXT_CANDIDATES = ["text", "narasi", "content", "full_text", "isi", "berita", "clean_text", "konten"]
TITLE_CANDIDATES = ["title", "judul", "headline"]
LABEL_CANDIDATES = ["label", "hoax", "is_hoax", "class", "kategori", "target", "y"]
DATE_CANDIDATES = ["tanggal", "date", "published_date", "waktu", "created_at", "tgl"]

# Nilai label -> 1 (hoaks) atau 0 (valid). Semua dicek lowercase.
POSITIVE = {"1", "1.0", "hoax", "hoaks", "fake", "false", "salah", "disinformasi", "fitnah", "misleading"}
NEGATIVE = {"0", "0.0", "valid", "real", "true", "fakta", "benar", "fact", "asli", "non-hoax", "bukan hoaks"}


def _download(slug: str) -> Path:
    try:
        import kagglehub
    except ImportError:
        sys.exit("Butuh kagglehub. Jalankan:  pip install -U kagglehub")
    print(f"Mengunduh {slug} ...")
    try:
        return Path(kagglehub.dataset_download(slug))
    except Exception as exc:  # paling sering: token Kaggle belum diset
        sys.exit(
            f"Gagal mengunduh: {exc}\n\n"
            "Kemungkinan token Kaggle belum diset. Lihat 'AUTENTIKASI KAGGLE' di\n"
            "docstring skrip ini, atau jalankan sekali:\n"
            '    python -c "import kagglehub; kagglehub.login()"'
        )


def _find_csv(folder: Path) -> Path:
    csvs = glob.glob(str(folder / "**" / "*.csv"), recursive=True)
    if not csvs:
        sys.exit(f"Tidak ada file .csv di {folder}")
    # pilih yang terbesar (biasanya file data utama)
    return Path(max(csvs, key=lambda p: Path(p).stat().st_size))


def _pick(columns: list[str], candidates: list[str]) -> str | None:
    """Cari nama kolom yang cocok (abai huruf besar/kecil) dengan salah satu kandidat."""
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _resolve_text(df: pd.DataFrame, text_col: str | None) -> pd.Series:
    """Pilih kolom teks. Prioritaskan narasi/isi berita; judul jadi opsi terakhir
    karena judul dataset hoaks sering memuat prefiks label seperti '[SALAH]'."""
    if text_col:
        return df[text_col].astype(str)
    col = _pick(list(df.columns), TEXT_CANDIDATES)
    if col:
        return df[col].astype(str)
    col = _pick(list(df.columns), TITLE_CANDIDATES)
    if col:
        print(f"PERINGATAN: hanya menemukan kolom judul '{col}'. Judul kadang memuat "
              "prefiks seperti '[SALAH]' yang bisa jadi kebocoran label — periksa datanya.")
        return df[col].astype(str)
    sys.exit(f"Tak menemukan kolom teks. Kolom tersedia: {list(df.columns)}\n"
             f"Tentukan manual dengan --text-col NAMA_KOLOM")


def _to_binary(series: pd.Series) -> pd.Series:
    def m(v):
        s = str(v).strip().lower()
        if s in POSITIVE:
            return 1
        if s in NEGATIVE:
            return 0
        return None

    return series.map(m)


def _parse_dates(series: pd.Series) -> pd.Series:
    """Ubah kolom tanggal jadi string 'YYYY-MM-DD'. Yang gagal parse jadi ''."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # format tanggal beragam antar dataset; abaikan warning
        d = pd.to_datetime(series, errors="coerce", dayfirst=True)
    return d.dt.strftime("%Y-%m-%d").fillna("")


def main() -> None:
    ap = argparse.ArgumentParser(description="Unduh dataset hoaks Kaggle sebagai jumpstart.")
    ap.add_argument("--slug", default=DEFAULT_SLUG, help="OWNER/NAMA dataset di Kaggle")
    ap.add_argument("--text-col", default=None, help="paksa nama kolom teks")
    ap.add_argument("--label-col", default=None, help="paksa nama kolom label")
    ap.add_argument("--out", default=str(PROCESSED_DIR / "dataset.parquet"))
    args = ap.parse_args()

    folder = _download(args.slug)
    csv_path = _find_csv(folder)
    print(f"Membaca {csv_path.name} ...")
    raw = pd.read_csv(csv_path)
    print(f"Kolom asli: {list(raw.columns)}")

    # --- petakan ke skema kita ---
    text = _resolve_text(raw, args.text_col)

    label_col = args.label_col or _pick(list(raw.columns), LABEL_CANDIDATES)
    if not label_col:
        sys.exit(f"Tak menemukan kolom label. Kolom: {list(raw.columns)}\n"
                 f"Tentukan manual dengan --label-col NAMA_KOLOM")
    print(f"Kolom label terdeteksi: '{label_col}' (contoh nilai: {raw[label_col].unique()[:6]})")
    label = _to_binary(raw[label_col])

    date_col = _pick(list(raw.columns), DATE_CANDIDATES)
    published = _parse_dates(raw[date_col]) if date_col else ""
    if date_col:
        print(f"Kolom tanggal terdeteksi: '{date_col}' ({(published != '').mean():.0%} terparse)")

    url_col = _pick(list(raw.columns), ["url", "link", "url artikel"])
    title_col = _pick(list(raw.columns), TITLE_CANDIDATES)

    out = pd.DataFrame(
        {
            "text": text.str.strip(),
            "label": label,
            "source": f"kaggle:{HOAX_SOURCE}",   # placeholder — semua dari satu sumber
            "published_date": published,          # dari kolom tanggal bila ada, selain itu ""
            "url": raw[url_col] if url_col else "",
            "title": raw[title_col] if title_col else "",
        }
    )

    # buang baris yang labelnya tak terpetakan atau teksnya terlalu pendek
    before = len(out)
    out = out[out["label"].notna()]
    out = out[out["text"].str.split().str.len() >= 5].copy()
    out["label"] = out["label"].astype(int)
    dropped = before - len(out)

    missing = [c for c in REQUIRED_COLUMNS if c not in out.columns]
    if missing:
        sys.exit(f"Kolom wajib hilang: {missing}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)

    print("\n" + "=" * 60)
    print(f"JUMPSTART SIAP: {len(out)} baris ({dropped} dibuang) -> {args.out}")
    print(f"Proporsi hoaks: {out['label'].mean():.1%}  (cek: jangan 0% atau 100%)")
    if (out["published_date"] != "").any():
        print("Tanggal tersedia -> temporal split bisa DICOBA, tapi cek dulu keseimbangan")
        print("kelas antar waktu; kalau timpang (mis. tahun akhir hampir semua hoaks), hasil bias.")
    else:
        print("Tanpa tanggal -> data ini hanya untuk RANDOM split.")
    print("Cross-source butuh >1 sumber; data ini satu sumber -> tetap future work.")
    print("Lanjut:  python scripts/train_baseline.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
