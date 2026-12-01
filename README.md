# IPB Publication Analytics — Streamlit Dashboard

Dashboard interaktif **dua halaman** berdasarkan dua referensi desain PNG yang diberikan dan hasil pengolahan `bahan.zip` / `analisis_publikasi_ipb_lengkap.ipynb`.

## Fitur

**1. Overview**
- KPI: Total Publications, Total Authors, Total Citations, Publication Years.
- Grafik: Publications by Year, Most Cited Paper (dengan tautan DOI), **Top 5 Clusters** (donut dan legenda klaster terpisah), dan **Top 5 Clusters by Citations** (peringkat berdasarkan akumulasi sitasi).
- Tabel top publikasi beserta tombol unduh CSV.

**2. Publication Clusters**
- KPI: Total Clusters (dengan label metode UMAP + HDBSCAN tepat di bawah nilai), Largest Cluster, Average Cluster Size, dan **Most Cited Cluster**.
- Grafik interaktif: Intertopic Distance Map, Keywords per Cluster, Word Cloud, Publication Trends by Cluster.
- Pilih cluster pada dropdown, ubah cakupan word cloud, batasi jumlah bubble pada peta, dan ekspor publikasi cluster terpilih.

Kedua halaman dapat dipindahkan melalui pilihan **1. Overview** / **2. Publication Clusters** pada sidebar. Filter periode di kanan atas berlaku pada kedua halaman: **All Years** atau interval **5 tahunan** berdasarkan tahun kalender, misalnya 2015–2019, 2020–2024, 2025–2026. Pilihan periodenya dipertahankan saat berpindah halaman.

## Instalasi dan cara menjalankan

Pastikan Python versi **3.10–3.13** terpasang. Buka terminal di folder yang berisi `app.py`.

### Windows — Command Prompt / PowerShell

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Jika PowerShell memblokir aktivasi virtual environment, jalankan tanpa mengaktifkannya:

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Setelah perintah dijalankan, buka alamat lokal yang muncul di terminal (biasanya `http://localhost:8501`). Untuk menghentikan aplikasi tekan `Ctrl+C`. Seluruh data dashboard **sudah tersedia** di `data/`; tidak perlu menjalankan notebook ulang.

## Struktur folder

```text
ipb_streamlit_dashboard/
├── app.py                         # Aplikasi Streamlit: kedua halaman dan navigasi
├── data/
│   ├── publications.csv.gz        # Dataset yang sudah dibersihkan + ID cluster + metadata penulis
│   ├── cluster_summary.csv        # Ringkasan cluster dari notebook
│   ├── kategori_summary.csv       # 16 kategori dari notebook
│   ├── cluster_coords.csv         # Koordinat MDS khusus visualisasi dashboard
│   └── keyword_weights.csv        # Bobot c-TF-IDF yang dihitung sesuai notebook
├── .streamlit/config.toml           # Tema light agar tulisan grafik tetap kontras
├── assets/ipb_logo.png             # Logo yang diekstrak dari gambar terbaru pengguna
├── assets/ipb_logo_supplied.jpg    # Foto logo asli dari pengguna
├── design_reference/             # Dua gambar desain pengguna
├── analysis_publikasi_ipb_lengkap.ipynb
├── scripts_prepare_data.py        # Skrip regenerasi hasil preprocessing dari ZIP sumber
├── tests/check_data.py            # Pemeriksaan konsistensi data tanpa Streamlit
├── tests/check_app_logic.py       # Pemeriksaan grafik dan alur 2 halaman
├── requirements.txt
├── requirements-preprocess.txt
├── run_dashboard.bat               # Menjalankan app di Windows setelah instalasi
└── README.md
```

## Dasar perhitungan dan metodologi

- Sumber: `works-2026-11-04T03-29-29.csv` dalam ZIP yang diberikan.
- Filtering sama dengan notebook: hanya publikasi yang mencantumkan **IPB University** pada daftar institusi, Title & Keyword terisi, hapus duplikat DOI, hapus duplikat Title+Year, dan Year <= 2026.
- Output bersih: **55.782 publikasi, 128 cluster, 16 kategori riset**. Urutan Title, Year dan Citation count diperiksa identik dengan `clustered_titles.csv` sebelum menggabungkan atribut penulis.
- **Total Authors:** penulis unik dari `Author IDs` OpenAlex pada publikasi yang lolos filter; apabila ID kosong, nama penulis dipakai sebagai fallback. Karena sumber merupakan karya berafiliasi IPB, penulis yang dihitung dapat mencakup **ko-penulis dari institusi lain**, bukan hanya staf IPB.
- **Total Citations:** akumulasi `Citation count` dalam periode terpilih, sesuai data ekspor, bukan data sitasi live.
- **Most Cited Paper:** publikasi dengan `Citation count` paling tinggi dalam periode terpilih.
- **Klaster:** notebook membandingkan berbagai metode termasuk BERTopic, tetapi metode terpilih menurut output evaluasinya adalah **UMAP + HDBSCAN (128 klaster)**. Noise telah dipasangkan kembali ke klaster terdekat, sehingga persentase outlier asli **tidak bisa disimpulkan** dari CSV final. Itulah alasan KPI keempat menunjukkan jumlah kategori riset, bukan persentase outlier buatan.
- **Kategori (tetap tersedia pada data dan detail klaster, tetapi bukan KPI):** 16 kategori yang diturunkan dari Ward grouping dalam notebook; label kategori adalah keyword otomatis hasil analisis, bukan kategori yang ditetapkan manual.
- **Keywords per Cluster:** diperingkat menurut metode c-TF-IDF yang direproduksi dari notebook, dengan skala bobot relatif 0–1 untuk kemudahan perbandingan dalam satu klaster. Bobot mencerminkan korpus penuh walaupun periode grafik diubah.
- **Intertopic Distance Map:** koordinat visualisasi pada dashboard dihitung melalui MDS terhadap jarak cosine profil keyword cluster; ini **bukan gambar UMAP notebook** karena koordinat UMAP asli tidak diekspor. Posisi cluster konstan agar mudah dibandingkan antarfilter tahun; ukuran bubble mengikuti periode terpilih.
- **Filter waktu:** periode 5 tahunan dihitung otomatis berdasarkan rentang tahun pada data (1951–2026); bagian 2025–2026 belum genap 5 tahun karena batas tanggal ekspor.
- **All Years:** seluruh rentang historis dipakai untuk KPI dan pemilihan paper, tetapi visualisasi tahunan hanya menampilkan **10 tahun terbaru** agar mudah dibaca. Opsi **2015–2024** mereplikasi rentang periode pada desain referensi. Tahun 2026 dapat belum lengkap karena file data diekspor 4 November 2026.

> **Penting:** angka pada PNG referensi adalah contoh ilustratif; angka aktual pada dashboard berasal dari data/hasil notebook. Aplikasi ini tidak membutuhkan koneksi internet untuk menampilkan data lokal, selain instalasi paket pertama kali atau mengunjungi URL DOI.

## Jika ingin memperbarui data dari bahan.zip

Sediakan kembali ZIP sumber (`bahan.zip`) dari pengguna, lalu jalankan:

```bash
python -m pip install -r requirements-preprocess.txt
python scripts_prepare_data.py /lokasi/ke/bahan.zip
python -m streamlit run app.py
```

Skrip akan memeriksa kecocokan baris data hasil cleaning dengan `clustered_titles.csv` sebelum menyimpan data, dan **gagal secara eksplisit** jika data tidak sesuai (agar tidak salah menempelkan cluster pada publikasi).

## Pemeriksaan

```bash
python tests/check_data.py
```

Menampilkan jumlah data, rentang tahun, kesesuaian nama cluster, label kategori, dan c-TF-IDF.

## Pembaruan tampilan — 19 November 2026

- Sidebar memiliki tombol pembuka berwarna **biru tua** saat ditutup; navigasi hanya berupa teks **1. Overview** dan **2. Publication Clusters**, tanpa emoji.
- Logo sidebar sekarang menggunakan lambang dari gambar IPB terbaru yang diberikan. Gambar asli disimpan di `assets/ipb_logo_supplied.jpg`; lambang diekstrak ke `assets/ipb_logo.png` untuk tampilan yang bersih pada sidebar gelap.
- Tampilan dipaksa ke tema terang di `.streamlit/config.toml`; warna legenda, label sumbu, judul dan keterangan Plotly juga diperjelas.
- Grafik **Top 5 Research Categories** diperbaiki: donut dan legenda dipisahkan, agar nama kategori panjang tidak memperkecil grafik.
- Bagian bawah Overview menampilkan **Top 5 Fields by Citations** dan bukan tren publikasi berulang; grafik bar tahunan pada panel atas tetap ada.
- Tinggi word cloud disesuaikan, jarak antarkomponen dan padding bawah diperkecil agar tidak ada whitespace panjang.
- Label sumber data menyebut snapshot **4 Nov 2026** secara singkat di header dan sidebar. Menu About dihapus.

Setelah mengunduh versi revisi, **ekstrak dan jalankan folder yang baru**. Bila memakai folder lama, timpa `app.py`, `.streamlit/config.toml`, dan isi `assets/`, lalu restart proses Streamlit (`Ctrl+C`, kemudian jalankan lagi).

## Revisi tata letak & metrik — 19 November 2026 (v3)

- Jarak vertikal antara KPI dan panel grafik diperbesar dengan spacer eksplisit pada **kedua halaman**, agar tidak bertabrakan pada viewport laptop. Bagian header diberi jarak dari toolbar serta kontrol buka/tutup sidebar. Kartu KPI menggunakan tinggi fleksibel, ukuran teks responsif, dan ukuran ikon adaptif agar tidak terpotong.
- Kontrol pembuka sidebar tetap berwarna biru tua dengan ikon putih. Pengaturan ini menggunakan selector CSS bawaan Streamlit; tampilan sebenarnya dapat sedikit berbeda antar versi Streamlit.
- **Page 1 — Top 5 Clusters:** donut berdasarkan *jumlah publikasi per klaster*, memuat lima klaster teratas dan agregat "Other clusters". Legenda menampilkan ID beserta dua keyword utama, dengan tooltip istilah selengkapnya.
- **Page 1 — Top 5 Clusters by Citations:** grafik batang horizontal berdasarkan **total Citation count per cluster** pada periode aktif, bukan jumlah publikasi dan bukan kutipan per artikel. Hover berisi keyword klaster.
- **Page 2 — Total Clusters:** catatan di bawah nilai berubah menjadi **Method: UMAP + HDBSCAN**, sesuai metode final notebook.
- **Page 2 — Most Cited Cluster:** menggantikan indikator jumlah kategori. Nilai yang ditampilkan adalah **akumulasi sitasi** klaster yang paling banyak disitasi dalam periode aktif, disertai ID klaster pada keterangannya. **Tidak sama** dengan Largest Cluster, yang diperingkat menurut jumlah publikasi.
- Semua metrik dan ranking mengikuti filter *All Years* atau periode 5 tahunan yang dipilih.

Jalankan `python tests/check_data.py` dan `python tests/check_app_logic.py` untuk memeriksa data, Plotly, perpindahan dua halaman dan filter periode tanpa instalasi Streamlit. Pemeriksaan visual langsung di browser perlu dilakukan setelah menjalankan aplikasi di komputer Anda.
