# Hasil Eksperimen — Single Layer Perceptron

Dataset: `data/sim_telecom_plans.csv` — 1.000.000 baris, 19 kolom, tanpa missing value.
Target: `is_churn_risk` (False 82,0% / True 18,0% — tidak seimbang).
Split: 700.000 latih / 300.000 uji, `random_state=42`, `stratify=y` (sesuai ketentuan).

Pemrosesan data:
- Buang kolom identifier: `customer_id`, `first_name`, `last_name`, `pincode`, `city`, `state`, `active_plan_name`.
- `last_recharge_date` → fitur `days_since_recharge` (jumlah hari sejak recharge, acuan 2026-11-23).
- One-hot encoding untuk kolom kategorikal: `gender`, `telecom_operator`, `sim_type`, `network_generation`, `recharge_mode`.
- `StandardScaler` di-fit **hanya pada data latih** (mencegah kebocoran data).

Kolom tabel bisa langsung disalin ke Google Sheet:

| exp_id | lr | epochs | activation | seed_bobot | n_fitur | akurasi_latih | akurasi_uji | detik | anggota |
|---|---|---|---|---|---|---|---|---|---|
| E0 baseline all-fitur scaled | 0.010 | 10 | step | 42 | 23 | 77.46 | 77.33 | 109.6 | |
| E1 lr=0.001 | 0.001 | 10 | step | 42 | 23 | 74.82 | 74.71 | 116.7 | |
| E1 lr=0.01 | 0.010 | 10 | step | 42 | 23 | 77.46 | 77.33 | 105.3 | |
| E1 lr=0.1 | 0.100 | 10 | step | 42 | 23 | 76.17 | 76.11 | 107.3 | |
| E2 act=step | 0.010 | 10 | step | 42 | 23 | 77.46 | 77.33 | 108.3 | |
| E2 act=sigmoid | 0.010 | 10 | sigmoid | 42 | 23 | 82.02 | 82.02 | 193.6 | |
| E3 fitur: age | 0.010 | 10 | step | 42 | 1 | 68.80 | 68.84 | 107.3 | |
| E3 fitur: plan_price_inr | 0.010 | 10 | step | 42 | 1 | 82.02 | 82.02 | 104.7 | |
| E3 fitur: customer_tenure_months | 0.010 | 10 | step | 42 | 1 | 82.02 | 82.02 | 105.9 | |
| E3 fitur: 2 num (age+price) | 0.010 | 10 | step | 42 | 2 | 73.71 | 73.61 | 100.5 | |
| E3 fitur: 3 num | 0.010 | 10 | step | 42 | 3 | 81.90 | 81.89 | 101.6 | |
| E3 fitur: 6 num | 0.010 | 10 | step | 42 | 6 | 71.82 | 71.81 | 106.1 | |
| E3 fitur: 6 num + 1 cat (sim_type) | 0.010 | 10 | step | 42 | 8 | 78.73 | 78.78 | 102.9 | |
| E3 fitur: 6 num + 2 cat (sim_type+operator) | 0.010 | 10 | step | 42 | 12 | 75.31 | 75.42 | 106.1 | |
| E3 fitur: all (6 num + all cat) | 0.010 | 10 | step | 42 | 23 | 77.46 | 77.33 | 119.9 | |
| E4 seed=0 | 0.010 | 10 | step | 0 | 23 | 68.32 | 68.45 | 113.7 | |
| E4 seed=1 | 0.010 | 10 | step | 42 | 23 | 76.71 | 76.67 | 106.2 | |
| E4 seed=7 | 0.010 | 10 | step | 7 | 23 | 71.64 | 71.69 | 100.7 | |
| E4 seed=42 | 0.010 | 10 | step | 42 | 23 | 77.46 | 77.33 | 95.7 | |
| E4 seed=123 | 0.010 | 10 | step | 123 | 23 | 71.26 | 71.25 | 92.2 | |
| E5 epochs=1 | 0.010 | 1 | step | 42 | 23 | 73.78 | 73.85 | 9.9 | |
| E5 epochs=5 | 0.010 | 5 | step | 42 | 23 | 74.75 | 74.66 | 51.3 | |
| E5 epochs=10 | 0.010 | 10 | step | 42 | 23 | 77.46 | 77.33 | 83.2 | |
| E5 epochs=20 | 0.010 | 20 | step | 42 | 23 | 72.64 | 72.67 | 151.6 | |
| E6 tanpa scaling | 0.010 | 10 | step | 42 | 23 | 74.37 | 74.44 | 76.4 | |

## Analisis hasil (penting untuk presentasi)

1. **Tebakan mayoritas = 82,02%.** Angka 82,02% pada E2-sigmoid, E3-plan_price_inr, dan E3-customer_tenure_months **bukan model yang belajar** — diverifikasi: model tersebut memprediksi "tidak churn" untuk SEMUA baris uji (0 prediksi churn). Akurasinya sama dengan tebakan mayoritas.
2. **Tidak ada eksperimen yang melewati 82,02%.** Korelasi seluruh fitur dengan target < 0,003 — target ini praktis tidak memiliki pemisah linear. Perceptron single layer (linear) secara struktur tidak bisa memisahkan pola seperti ini.
3. **Model step terbaik yang benar-benar belajar:** E0/E1-lr0.01/E2-step/E5-epochs10/seed42 — akurasi latih 77,46% / uji 77,33%, dengan 23 fitur scaled. Model ini memprediksi kedua kelas (bukan tebakan mayoritas).
4. Learning rate: 0.01 terbaik (0.001 terlalu kecil, 0.1 terlalu besar). Epoch: 10 optimal, 20 justru menurun. Scaling menambah ±3% akurasi. Seed bobot sangat mempengaruhi hasil (68–77%) — perceptron sensitif terhadap inisialisasi.
5. **Catatan kejujuran untuk presentasi:** perceptron di sini tidak mengalahkan tebakan mayoritas. Ini temuan sah — dataset kemungkinan dibuat dengan churn acak/tersintetis sehingga sinyalnya lemah terhadap pemisah linear.

Cara menjalankan: `python perceptron_experiments.py` (butuh `pandas`, `numpy`, `scikit-learn`; berjalan ± 30 menit karena loop per-sampel murni numpy pada 1 juta baris). Versi notebook tersedia di `notebooks/perceptron_notebook.ipynb`. Analisis kenapa 82% adalah batas maksimum: `docs/ANALISIS_BATAS_82_Persen.md`.
