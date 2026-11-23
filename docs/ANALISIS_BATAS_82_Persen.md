# Analisis: Bisakah Menembus 82%?

Pertanyaan: dapatkah perceptron single layer melewati batas 82,02% (tebakan mayoritas)?
Jawaban singkat: **tidak — dan ini terbukti secara statistik, bukan sekadar gagal dicoba.**

## Bukti investigasi (urutan pemeriksaan)

### 1. Korelasi fitur dengan target ≈ nol
Korelasi terbesar dari semua 23 fitur (setelah encoding) terhadap `is_churn_risk` adalah
`validity_days` = **0,002** — praktis nol. Tidak ada satupun fitur yang punya hubungan
linear (ataupun monotonik) dengan target.

### 2. Churn rate konstan 18% di semua subgroup
- Per operator: BSNL 17,90% / Airtel 18,01% / Jio 17,92% / Vi 18,10%.
- Per tipe SIM: Prepaid 17,98% / Postpaid 17,99%.
- Per gender, per network generation, per recharge mode: semua 17,7–18,1%.
- Per kuintil `age`, `plan_price_inr`, `validity_days`, `daily_data_limit_gb`,
  `customer_tenure_months`, `days_since_recharge`: semua 17,9–18,1%.

### 3. Uji chi-square gabungan: TIDAK SIGNIFIKAN
Semua sel kombinasi kategori (operator × sim_type × recharge_mode × bin harga × bin
recency) dengan ≥1.000 baris diuji terhadap hipotesis "churn rate = 18% konstan":

```
chi2 = 121,1 | df = 113 | p-value = 0,284
```

p = 0,284 > 0,05 → **tidak ada bukti deviasi dari churn rate konstan 18%**, bahkan
setelah mempertimbangkan seluruh kombinasi kategori sekaligus. Perbedaan kecil yang
terlihat (misal Vi 2899 Annual 18,38% vs Jio 199 17,67%) berada dalam rentang fluktuasi
acak untuk ukuran sampel tersebut (binomial p-value 0,042 dan 0,007 — bukan sinyal,
karena 16 plan diuji dan beberapa di antaranya pasti kelihatan "beda" karena kebetulan).

### 4. Baris identik → label berbeda secara acak
68.231 grup pelanggan dengan profil fitur **identik persis** memiliki label churn yang
campuran (rata-rata hanya 2,7 baris per grup). Grup besar (≥10 baris, 5 grup) tetap
campuran ~18–30%. Tidak ada konfigurasi fitur yang menjamin churn atau tidak-churn.

### 5. KS-test distribusi churn vs non-churn
Distribusi `days_since_recharge` (p = 0,963) dan `plan_price_inr` (p = 0,355) antara
churn dan non-churn **tidak berbeda**.

## Kesimpulan statistik

Target `is_churn_risk` pada dataset ini terbukti merupakan **variabel acak murni**:
`churn ~ Bernoulli(0,18)` yang **independen terhadap seluruh fitur**.

Akibatnya, akurasi Bayes-optimal (akurasi maksimum teoretis model apa pun, termasuk
neural network dalam, random forest, atau apa saja) pada dataset ini adalah:

```
akurasi maksimum = max(P(0), P(1)) = 82,02%
```

Ini batas matematis, bukan keterbatasan model. Perceptron single layer — maupun model
lain — **mustahil** melewatinya secara sah, karena tidak ada informasi tentang target
di dalam fitur sama sekali.

## Kenapa sebagian eksperimen "menyentuh 82,02%"?

E2-sigmoid, E3-plan_price_inr, dan E3-customer_tenure_months mendapat 82,02% karena
model-nya **berhenti belajar** dan menebak "tidak churn" untuk semua baris — persis
sama dengan tebakan mayoritas. Diverifikasi: model-model tersebut menghasilkan 0
prediksi churn dari 300.000 baris uji.

## Implikasi untuk tugas

- **Melaporkan 82,02% sebagai akurasi terbaik itu sah** — selama dijelaskan bahwa itu
  adalah batas Bayes-optimal dan model mencapai batas tersebut (walau caranya adalah
  menebak mayoritas).
- **Melaporkan model step 77,46%/77,33% sebagai "model yang benar-benar belajar"**
  juga sah, dengan narasi: model belajar sesuatu (memprediksi kedua kelas) tapi dataset
  ini sengaja/tidak sengaja dibuat dengan target acak, sehingga tidak bisa melebihi
  tebakan mayoritas.
- **Upaya menembus 82% dengan cara apapun (feature engineering, non-linear trick,
  ensemble, dsb.) terbukti mustahil** — batasnya ada di data, bukan di model.

## Metode verifikasi (untuk direproduksi)

Semua pemeriksaan dijalankan pada 1.000.000 baris penuh dengan pandas/scipy:
korelasi Pearson per fitur, groupby churn-rate per kategori & per kuintil numerik,
chi-square goodness-of-fit pada sel gabungan, binomial test per plan, KS-test dua
sampel, dan analisis grup profil identik.
