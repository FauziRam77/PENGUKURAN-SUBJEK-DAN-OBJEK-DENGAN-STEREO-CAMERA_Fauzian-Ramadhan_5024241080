

https://github.com/user-attachments/assets/001dd765-6cb4-4094-97b6-e887d86eb296

# PENGUKURAN-SUBJEK-DAN-OBJEK-DENGAN-STEREO-CAMERA_Fauzian-Ramadhan_5024241080
**Mata Kuliah:** Pengolahan Citra dan Video (PCV)  
**Nama:** Fauzian Ramadhan  
**NRP:** 5024241080
---

LINK VIDEO https://drive.google.com/drive/folders/1f5RRy1Z9UjINgf93qZpUg4PR8UiDAuUT?usp=sharing

## Isi Direktori

- `calibrate_stereo.py`: ambil foto chessboard dari kedua kamera, jalankan kalibrasi mono dan stereo, lalu simpan hasilnya ke file YAML (satuan cm).
- `video_measure.py`: skrip utama untuk rekam video stereo (`record`), cek hasil rectification (`rectify`), dan proses perhitungan disparity, jarak, serta pengukuran dimensi (`measure`).
- `stereo_calibration_param/stereo_calibration_sendiri.yaml`: file parameter kalibrasi (matriks intrinsik, distorsi, `R`, `T`, serta matriks rektifikasi `R1, R2, P1, P2, Q`).
- `hasil/`: folder output berisi dokumentasi kalibrasi, perbandingan rectification, tangkapan hasil pengukuran, file CSV per frame, dan video `hasil_pengukuran.mp4`.

## Ringkasan Metode

Secara garis besar, alur perhitungannya dibagi menjadi empat tahap:

1. **Kalibrasi Kamera & Stereo**
   Dicari parameter intrinsik masing-masing kamera (focal length $f_x, f_y$, titik pusat $c_x, c_y$, dan distorsi lensa) beserta posisi relatif kedua kamera berupa rotasi $R$ dan translasi $T$, dengan panjang baseline $B = \|T\|$.

2. **Stereo Rectification**
   Citra kiri dan kanan disejajarkan ke bidang yang sama supaya garis epipolarnya lurus horizontal ($y_L = y_R$). Dengan begitu, pencocokan piksel antar gambar cukup dicari di baris yang sama.

3. **Perhitungan Disparity & Kedalaman (Depth)**
   Jarak titik ke kamera dihitung memakai rumus:
   $$Z = \frac{f \cdot B}{d}$$
   di mana $Z$ adalah jarak (cm), $f$ adalah focal length setelah rectification (piksel), $B$ adalah baseline (cm), dan $d = x_L - x_R$ adalah nilai disparity (piksel).

4. **Konversi ke Ukuran Asli (cm)**
   Peta disparity diproyeksikan ke koordinat 3D $(X, Y, Z)$ dalam satuan cm lewat matriks $Q$ (`cv2.reprojectImageTo3D`). Secara matematis, ini sama dengan:
   $$\text{ukuran}_{\text{cm}} = \text{ukuran}_{\text{px}} \times \frac{Z}{f}$$

## Proses dan Hasil

### 1. Kalibrasi Stereo (Chessboard)

Kalibrasi memakai papan chessboard ukuran 9 × 6 inner corners (10 × 7 kotak) dengan panjang sisi kotak 2,5 cm (25,0 mm) pada resolusi kamera 640 × 480 piksel. Awalnya diambil 25 pasang gambar dari berbagai jarak dan sudut, lalu outlier dibuang secara bertahap hingga tersisa 15 pasang gambar yang bagus.

| Parameter | Nilai |
| --- | --- |
| RMS Error Kamera Kiri | 0,2397 px (fx = 500,8, fy = 499,2, k1 = 0,073) |
| RMS Error Kamera Kanan | 0,2462 px (fx = 498,6, fy = 498,4, k1 = 0,078) |
| RMS Error Stereo | 0,2626 px (fxL = fxR = 500,1 px) |
| Vektor Translasi `T` | [-10,99, 0,21, 0,58] cm |
| Baseline (`\|T\|`) | 11,01 cm |
| Focal Length Rectified (`P1[0,0]`) | 586,0 px |

![Bukti Kalibrasi dan Cek Rectify Chessboard](calib_rectify_check.png)

### 2. Pengecekan Stereo Rectification

Rectification pada frame video dilakukan menggunakan `cv2.stereoRectify`, `cv2.initUndistortRectifyMap`, dan `cv2.remap`. Untuk mengecek apakah barisnya sudah sejajar, dicocokkan fitur ORB di kedua gambar lalu dihitung selisih posisi vertikalnya $|y_L - y_R|$.

| Kondisi | Median Selisih Baris ($\Delta y$) | Pasangan $\Delta y \le 2$ px |
| --- | --- | --- |
| Sebelum Rectification | 2,20 px | - |
| Sesudah Rectification | 1,00 px | 87,25% (dari 400 pasang fitur) |

Terlihat di gambar perbandingan bahwa fitur yang sama pada orang, kotak teh, dan background sudah sejajar mengikuti garis hijau horizontal di kedua sisi.

![Perbandingan Sebelum dan Sesudah Rectification](rectify_compare.jpeg)

### 3. Disparity dan Pengukuran Video

Disparity dihitung memakai `cv2.StereoSGBM` (`numDisparities=128`, `blockSize=5`, mode `SGBM_3WAY`) lalu dihaluskan dengan median filter untuk mengurangi noise.

- **Subjek (Orang):** dipisahkan dari background berdasarkan kedalaman dominan di sekitar posisi x subjek. Tinggi badan dihitung dari jarak Euclidean 3D antara titik teratas kepala dan titik paling bawah yang masuk frame.
- **Objek (Kotak Teh Tong Tji):** area ROI dipilih manual di frame awal lalu diikuti di frame selanjutnya menggunakan tracker. Dimensi P × L × T diambil dari sebaran point cloud 3D objek menggunakan PCA.

Pengukuran dijalankan pada 181 frame (frame 160 sampai 340, saat posisi berdiri sudah diam) lalu diambil nilai mediannya supaya hasil tidak goyang karena noise per frame.

![Hasil Pengukuran dan Peta Disparity](hasil_pengukuran_frame.jpeg)



## Evaluasi Pengukuran

Hasil median dari 181 frame dibandingkan dengan pengukuran manual memakai meteran dan penggaris:

| Besaran | Hasil Program (Median) | Std Dev | Ukuran Asli | Selisih | Error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tinggi Subjek (Orang) | 152,28 cm | 0,93 cm | 178,00 cm | -25,72 cm | 14,4% |
| Jarak Subjek ke Kamera | 221,96 cm | 0,41 cm | - | - | - |
| Objek - Panjang | 13,22 cm | 0,30 cm | 13,50 cm | -0,28 cm | 2,1% |
| Objek - Lebar | 8,01 cm | 1,14 cm | 7,00 cm | +1,01 cm | 14,4% |
| Objek - Tinggi / Tebal | 5,18 cm | 0,81 cm | 6,50 cm | -1,32 cm | 20,2% |
| Jarak Objek ke Kamera | 205,19 cm | 1,25 cm | - | - | - |

### Catatan & Pembahasan

- Hasil kalibrasi sudah cukup akurat (RMS stereo 0,26 px). Ini juga kelihatan dari pengukuran panjang kotak teh yang dapat 13,22 cm dibanding ukuran asli 13,50 cm (error cuma 2,1%). Beda jarak antara badan (222 cm) dan kotak yang dipegang di depan dada (205 cm) sekitar 17 cm, masih masuk akal sesuai posisi aslinya.
- Tinggi badan meleset cukup jauh (-25,72 cm) karena pada jarak rekam sekitar 2,2 meter, bagian betis sampai telapak kaki terpotong batas bawah kamera. Program hanya bisa mengukur dari kepala sampai ujung bawah frame (muncul peringatan `! kaki terpotong frame`).
- Error pada lebar (14,4%) dan tebal/kedalaman objek (20,2%) muncul karena dari jarak sekitar 2 meter, kamera cuma menangkap sisi depan kotak sedangkan sisi belakangnya tertutup. Selain itu, jari tangan yang memegang pinggiran kotak ikut terbaca di ROI sehingga dimensi lebar agak membesar dan tebalnya terbaca lebih tipis.
- Dari sisi kestabilan, standar deviasi di 181 frame tergolong kecil (0,30 sampai 1,25 cm), artinya output disparity antar frame cukup konsisten.

## Cara Menjalankan

Install library yang dibutuhkan dulu:

```bash
pip install opencv-python numpy
```

1. Ambil gambar chessboard dan kalibrasi kamera:
```bash
python calibrate_stereo.py capture --left-cam 2 --right-cam 1
python calibrate_stereo.py calibrate --square-size 2.5
```

2. Rekam video dari kedua kamera:
```bash
python video_measure.py record --left-cam 2 --right-cam 1
```

3. Cek hasil rectification:
```bash
python video_measure.py rectify --left-video hasil/left.mp4 --right-video hasil/right.mp4 --frame 180
```

4. Jalankan pengukuran dan evaluasi:
```bash
python video_measure.py measure --left-video hasil/left.mp4 --right-video hasil/right.mp4 --start-frame 160 --end-frame 340 --obj-depth 8 --gt-height 178 --gt-obj 13.5 7 6.5
```
