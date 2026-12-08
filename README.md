# EL Solar Inspector

**Deteksi dan penilaian retak mikro pada sel surya monokristalin dari citra elektroluminesensi (EL), tanpa data latih.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-pipeline%20klasik-5C3EE8?logo=opencv&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-aplikasi%20web-000000?logo=flask&logoColor=white)
![Tests](https://img.shields.io/badge/uji-7%20lulus-2ea44f)
![Dataset](https://img.shields.io/badge/dataset-ELPV%20(1.074%20sel%20mono)-orange)

Proyek akhir mata kuliah Pengolahan Citra Digital, Kelompok 9, S1 Informatika UPN "Veteran" Jakarta, 2026.

![Lima langkah pipeline pada sel ELPV cell0513](results/figures/fig3_stages.png)

Retak mikro pada sel surya silikon hampir tidak terlihat mata, tetapi dapat memutus jalur arus, menurunkan daya modul, dan memicu *hotspot*. Citra EL memperlihatkan retak sebagai garis gelap tipis, tetapi *busbar*, sudut sel yang redup, dan derau kamera juga tampak gelap. Proyek ini memisahkan keduanya dengan pipeline pengolahan citra klasik lima langkah: tanpa data latih, tanpa GPU, dan setiap citra antara dapat diperiksa.

Untuk setiap sel, sistem melaporkan **letak** retak (overlay merah), **seberapa luas** zona aktif yang rusak (persentase luas retak, DAR%), dan **grade mutu**.

## Ringkasan hasil

Dievaluasi pada 901 sel monokristalin ELPV yang label pakarnya tegas (588 normal, 313 cacat):

| Akurasi | Spesifisitas | Recall | F1 | ROC-AUC | Waktu per citra |
|:-:|:-:|:-:|:-:|:-:|:-:|
| **76,14%** | 80,27% | 68,37% | 66,56% | **0,802** | **1,67 ms** (CPU) |

- **Uji terkontrol:** retak sintetis terdeteksi dengan IoU 91,5%; sel sintetis bersih menghasilkan 0 piksel retak; retak yang memotong dua *busbar* terdeteksi di zona aktif dengan IoU 99,7%.
- **Ambang tidak disetel pada data uji:** dari 20 pembagian data kalibrasi/uji, ambang DAR terbaik selalu berada di rentang 0,35%–0,89%; ambang tetap 0,5% berada di dalam rentang tersebut.
- Waktu proses adalah rata-rata termasuk membaca berkas, diukur pada Apple M4.

![Confusion matrix dan kurva ROC](results/figures/fig4_confusion_roc.png)

## Pipeline

| Langkah | Proses | Alasan |
|:-:|---|---|
| 1 | Ubah ukuran ke 300 px, **median 3×3**, **CLAHE** (clipLimit 2,0, kisi 8×8) | Menghapus derau impuls tanpa mengaburkan tepi retak; meratakan kontras sudut yang redup |
| 2a | **Masker *busbar* dan tepi:** deteksi arah *busbar*, *opening* dengan garis 40 px, Otsu, dilasi 5×5, ditambah tepi sel 8 px | *Busbar* berupa garis gelap lurus yang tanpa masker akan terbaca sebagai retak panjang |
| 2b | **Black Top-Hat** dengan cakram 9×9 | Hanya mengangkat struktur gelap yang lebih sempit dari cakram, yaitu retak, bukan bayangan lebar |
| 3 | **Binerisasi** dengan `T = max(Otsu, 15)` | Respons Top-Hat sebagian besar bernilai nol sehingga Otsu murni turun ke sekitar 1 dan meloloskan derau; batas 15 menekannya |
| 4 | **Closing 3×3** dan **pelabelan komponen terhubung** (CCL): pertahankan objek minimal 15 px yang memanjang (rasio aspek ≥ 2) atau bercabang (circularity ≤ 0,35) | Menyambung retak yang terputus dan membuang noda bulat |
| 5 | **DAR% = piksel retak / piksel zona aktif**, lalu tentukan grade | Zona aktif tidak mencakup *busbar*, sehingga area yang dimasker tidak memperkecil persentase |

| Grade | DAR | Arti |
|:-:|:-:|---|
| **A** | < 0,5% | Normal, lolos QC |
| **B** | 0,5% sampai < 2,5% | Cacat ringan, perlu observasi berkala |
| **C** | ≥ 2,5% | Cacat berat, sel ditolak |

![Contoh Grade A, B, dan C](results/figures/fig5_grades.png)

### Setiap langkah berperan (uji ablasi)

Setiap baris menghapus satu langkah lalu menjalankan ulang 901 sel yang sama:

| Skenario | Akurasi | Spesifisitas | Recall | ROC-AUC |
|---|:-:|:-:|:-:|:-:|
| **Pipeline lengkap** | **0,761** | **0,803** | 0,684 | **0,802** |
| Tanpa median 3×3 | 0,585 | 0,497 | 0,751 | 0,636 |
| Tanpa CLAHE | 0,527 | 0,691 | 0,220 | 0,472 |
| Tanpa masker *busbar* | 0,412 | 0,100 | 0,997 | 0,852 |
| Tanpa masker tepi 8 px | 0,362 | 0,024 | 0,997 | 0,790 |
| Tanpa Black Top-Hat | 0,406 | 0,100 | 0,981 | 0,651 |
| Tanpa batas derau 15 | 0,356 | 0,019 | 0,990 | 0,125 |
| Tanpa filter CCL | 0,721 | 0,691 | 0,780 | 0,777 |

Batas derau 15 adalah langkah paling menentukan. Tanpa masker *busbar*, AUC justru naik, tetapi spesifisitas jatuh ke 10% karena *busbar* terhitung sebagai retak di hampir setiap sel normal.

## Aplikasi web

**Halaman Contoh Penerapan (`/`)**: lima langkah pada tiga sel ELPV, satu untuk setiap grade.

![Halaman Contoh Penerapan](docs/images/app-examples.png)

**Halaman Uji Citra (`/try`)**: unggah citra EL sendiri, bandingkan citra asli dan hasil deteksi dengan garis geser, lihat hasil per tahap, atur Kontras CLAHE, Radius Black Top-Hat, dan Luas Minimum Objek CCL, lalu unduh overlay sebagai PNG.

![Halaman Uji Citra](docs/images/app-try.png)

Citra hanya diproses di komputer sendiri; tidak ada yang diunggah ke internet.

## Cara menjalankan

Membutuhkan Python 3.10 atau lebih baru.

```bash
git clone https://github.com/praffiii/pcd-kelompok9-retak-mikro-el.git
cd pcd-kelompok9-retak-mikro-el
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd webapp && python app.py      # membuka http://127.0.0.1:5050
```

Menjalankan uji dari folder utama repo:

```bash
python -m pytest webapp/test_app.py
```

Memakai pipeline langsung dari Python (jalankan di dalam `webapp/`):

```python
import cv2
from solar_defect_pipeline import ClassicalSolarDefectPipeline

result = ClassicalSolarDefectPipeline().execute_pipeline(cv2.imread("samples/cell0513.png"))
print(result["metrics"]["dar_percent"], result["metrics"]["status_grade"])
```

## Mereproduksi angka

Skrip evaluasi membutuhkan dataset ELPV di `data/elpv`:

```bash
git clone https://github.com/zae-bayern/elpv-dataset.git data/elpv
```

Lalu jalankan dari folder utama repo. `report_numbers.py` harus dijalankan sebelum `make_report_figures.py` dan `threshold_protocol.py`.

| Skrip | Keluaran di `results/` | Isi |
|---|---|---|
| `scripts/report_numbers.py` | `report_numbers.txt`, `report_dar_mono.csv` | Metrik utama, waktu proses, uji sintetis, sel contoh |
| `scripts/make_report_figures.py` | `figures/fig3-5` | Gambar di atas |
| `scripts/eval_resize_policy.py` | `resize_policy_eval.txt` | Alasan citra diseragamkan ke 300 px |
| `scripts/check_noise_floor.py` | `noise_floor_check.txt` | Alasan batas derau 15 |
| `scripts/ablation_webapp.py` | `ablation_webapp.txt` | Tabel ablasi |
| `scripts/threshold_protocol.py` | `threshold_protocol.txt` | Pembagian kalibrasi/uji untuk ambang 0,5% |
| `scripts/check_parallel_crack.py` | `parallel_crack_check.txt` | Retak yang sejajar *busbar* |
| `scripts/check_error_examples.py` | `error_examples.txt` | Contoh *false positive* dan *false negative* |

```bash
python scripts/report_numbers.py > results/report_numbers.txt
python scripts/make_report_figures.py
python scripts/eval_resize_policy.py > results/resize_policy_eval.txt
python scripts/check_noise_floor.py > results/noise_floor_check.txt
python scripts/ablation_webapp.py > results/ablation_webapp.txt
python scripts/threshold_protocol.py > results/threshold_protocol.txt
python scripts/check_parallel_crack.py > results/parallel_crack_check.txt
python scripts/check_error_examples.py > results/error_examples.txt
```

Baris waktu proses bergantung pada perangkat yang dipakai.

## Struktur proyek

```
webapp/
  solar_defect_pipeline.py   pipeline lima langkah
  app.py                     aplikasi Flask: / contoh, /try unggah, /api/analyze
  test_app.py                7 uji: grade sampel, galat unggahan, citra resolusi tinggi
  samples/                   sel ELPV untuk aplikasi (cell0004 = A, cell0002 = B, cell0513 = C)
scripts/                     skrip evaluasi
results/                     keluaran skrip dan gambar
docs/images/                 tangkapan layar aplikasi
```

## Keterbatasan

- Retak yang sejajar *busbar* dapat ikut tertutup masker.
- Area gelap yang lebih lebar dari cakram Top-Hat terlewat; potongan retak yang pendek dan membulat dibuang oleh filter CCL.
- Hanya sel monokristalin yang dievaluasi; tekstur butir sel polikristalin mirip retak.
- Metode terlatih pada ELPV mencapai akurasi lebih tinggi. Pipeline ini menukar sebagian akurasi dengan tanpa data latih, kecepatan, dan langkah yang dapat diperiksa.

## Dataset dan lisensi

Citra sel berasal dari [dataset ELPV](https://github.com/zae-bayern/elpv-dataset) milik ZAE Bayern dengan lisensi CC BY-NC-SA 4.0. Tiga sel di `webapp/samples/` dan gambar di `results/figures/` diturunkan dari dataset tersebut dan dibagikan dengan lisensi yang sama. Mohon sitasi penulis dataset bila memakai citranya.

## Tim

Kelompok 9:

- **Andika Rafa Akbar**: praproses (langkah 1), data uji, laporan
- **Khairul Insan**: masker *busbar*, Black Top-Hat, dan binerisasi (langkah 2–3), evaluasi
- **Praffi Ramadhani**: closing, CCL, dan DAR (langkah 4–5), aplikasi web
