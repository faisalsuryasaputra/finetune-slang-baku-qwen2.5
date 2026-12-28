# Penerjemah Bahasa Gaul → Bahasa Indonesia Baku (Local LLM)

Tugas Besar CAK4KBB3 Generative AI — Proyek 2: Fine-Tuning Local LLM.

Model **Qwen2.5-1.5B-Instruct** di-fine-tune dengan **QLoRA** (Unsloth) untuk mengubah kalimat bahasa gaul/slang menjadi bahasa Indonesia baku, lalu dikuantisasi ke **GGUF Q4_K_M** dan dijalankan **lokal** dengan **Ollama**. Repositori ini juga berisi aplikasi GUI penerjemah.

| Bagian | Lokasi |
|---|---|
| Notebook training (Colab) | `notebook/Finetune_Slang_Baku_Qwen2_5_v2.ipynb` |
| Model GGUF + Modelfile | <https://huggingface.co/faisalwp/qwen2.5-1.5b-slang-baku-GGUF> |
| Adapter LoRA + laporan | <https://huggingface.co/faisalwp/qwen2.5-1.5b-slang-baku-lora> |
| Dataset | <https://huggingface.co/datasets/faisalwp/slang-baku-id> |
| Skrip unduh & daftar model ke Ollama | `setup_model.py` |
| Aplikasi GUI penerjemah | `app/app_translator.py` |

## Struktur repositori
```
finetune-slang-baku-qwen2.5/
├── notebook/
│   └── Finetune_Slang_Baku_Qwen2_5_v2.ipynb   # data → training → evaluasi → GGUF (jalan di Colab)
├── app/
│   └── app_translator.py                      # aplikasi GUI (Gradio + Ollama)
├── setup_model.py                             # unduh GGUF dari Hugging Face + `ollama create`
├── requirements.txt                           # library untuk laptop (bukan untuk training)
├── jalankan_app.bat                           # klik dua kali di Windows
├── jalankan_app.sh                            # macOS / Linux
└── model/                                     # dibuat otomatis oleh setup_model.py (tidak di-commit)
```

---

## Bagian A — Training di Google Colab

Training **tidak** dilakukan di laptop (butuh GPU). Jalankan notebook di Colab:

1. Buka `notebook/Finetune_Slang_Baku_Qwen2_5_v2.ipynb` di [Google Colab](https://colab.research.google.com) (File → Upload notebook).
2. **Runtime → Change runtime type → T4 GPU**.
3. Buat token Hugging Face di <https://huggingface.co/settings/tokens> dengan role **Write**. Simpan di Colab **Secrets** (ikon kunci) dengan nama `HF_TOKEN`, lalu aktifkan *Notebook access*.
4. **Runtime → Run all** (±45–60 menit). Di akhir, model GGUF + `Modelfile` otomatis terunggah ke Hugging Face akun pemilik token, dan `laporan_proyek.zip` (grafik, log, metrik) terunduh.

> Username Hugging Face diambil otomatis dari token. Dengan token akun `faisalwp`, hasil training masuk ke repo `faisalwp/qwen2.5-1.5b-slang-baku-GGUF`, `faisalwp/qwen2.5-1.5b-slang-baku-lora`, dan dataset `faisalwp/slang-baku-id`.

---

## Bagian B — Menjalankan model di laptop

**Kebutuhan minimum:** RAM 8 GB, ruang disk ±3 GB, Windows 10/11, macOS 12+, atau Linux. GPU **tidak** wajib.

### B1. Pasang Ollama
- **Windows / macOS:** unduh dan pasang dari <https://ollama.com/download>. Setelah terpasang, ikon llama muncul di system tray / menu bar, artinya server Ollama sudah berjalan.
- **Linux:** `curl -fsSL https://ollama.com/install.sh | sh`

Cek di terminal (Windows: **PowerShell**; macOS: **Terminal**):
```bash
ollama --version
```
Kalau muncul nomor versi, Ollama siap. Kalau `ollama` tidak dikenali, tutup lalu buka ulang terminal.

### B2. Pasang Python
Butuh **Python 3.10–3.13**. Cek dengan `python --version` (macOS/Linux: `python3 --version`).

- **Windows:** unduh dari <https://www.python.org/downloads/>. Saat instalasi **centang "Add python.exe to PATH"**.
- **macOS:** `brew install python@3.12`, atau unduh dari python.org.

### B3. Ambil kode proyek & pasang library
```bash
git clone https://github.com/faisalsuryasaputra/finetune-slang-baku-qwen2.5.git
cd finetune-slang-baku-qwen2.5
```
Tidak punya Git? Di halaman GitHub klik **Code → Download ZIP**, ekstrak, lalu buka terminal di folder hasil ekstrak.

Buat *virtual environment* agar library proyek tidak bercampur dengan sistem:

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
> Kalau muncul error *running scripts is disabled*, jalankan sekali: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, lalu ulangi baris `Activate.ps1`.

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
Jika berhasil, awal baris terminal diawali `(.venv)`.

### B4. Unduh model & daftarkan ke Ollama
```bash
python setup_model.py --base
```
Skrip mengambil model dari akun Hugging Face `faisalwp`. Untuk akun lain: `python setup_model.py --base --user <username-hf>`.
Skrip ini menjalankan 4 langkah:
1. memeriksa Ollama (menyalakannya kalau belum berjalan),
2. mengunduh `slang-baku-qwen2.5-1.5b-Q4_K_M.gguf` (±1 GB) dan `Modelfile` dari Hugging Face ke folder `model/`,
3. menjalankan `ollama create slang-baku -f Modelfile`,
4. menguji satu kalimat.

Opsi `--base` juga mengunduh model dasar `qwen2.5:1.5b` (±1 GB) untuk tab **Bandingkan Sebelum vs Sesudah**.

<details>
<summary>Cara manual (tanpa setup_model.py)</summary>

1. Buka repo GGUF di Hugging Face → tab **Files and versions** → unduh `slang-baku-qwen2.5-1.5b-Q4_K_M.gguf` dan `Modelfile` ke satu folder.
2. Buka terminal di folder itu:
   ```bash
   ollama create slang-baku -f Modelfile
   ollama pull qwen2.5:1.5b
   ```
</details>

### B5. Uji cepat lewat CLI
```bash
ollama run slang-baku "gw mager bgt mau ngampus"
ollama list        # slang-baku dan qwen2.5:1.5b harus ada
ollama ps          # kolom PROCESSOR: CPU / GPU yang dipakai
```

### B6. Jalankan aplikasi GUI
```bash
python app/app_translator.py
```
Browser otomatis terbuka di <http://127.0.0.1:7860>. Di Windows bisa juga **klik dua kali `jalankan_app.bat`** (macOS/Linux: `./jalankan_app.sh`). Hentikan aplikasi dengan `Ctrl + C` di terminal.

| Tab | Fungsi |
|---|---|
| Teks | Dua panel berdampingan: kalimat gaul di kiri, hasil baku muncul bertahap di kanan, disertai waktu respons, tombol salin, dan contoh kalimat. `Enter` untuk menerjemahkan |
| Bandingkan | Model dasar dan model fine-tuning berdampingan dengan prompt yang sama. **Dipakai saat demo** |
| Dokumen | Unggah `.txt` (satu kalimat per baris) atau `.csv`, hasil bisa diunduh sebagai CSV |
| Riwayat | Daftar terjemahan sesi ini, bisa diekspor ke CSV |
| Tentang | Informasi model dan cek koneksi Ollama |

Tampilan selalu terang walaupun sistem memakai mode gelap.

Pengaturan lewat environment variable (opsional): `OLLAMA_URL`, `TUNED_MODEL`, `BASE_MODEL`, `PORT`.

### B7. Alternatif: LM Studio
1. Pasang dari <https://lmstudio.ai>.
2. **My Models → Import**, pilih file `.gguf` di folder `model/`.
3. Di panel chat, isi *System Prompt* dengan teks `SYSTEM` dari `Modelfile`, set *Temperature* = 0.
4. Ketik: `Ubah kalimat bahasa gaul berikut menjadi bahasa Indonesia baku.` + baris kosong + kalimat gaulnya.

---

## Checklist bukti untuk laporan
Ambil screenshot berikut untuk dokumen tutorial:
- [ ] `ollama --version` dan `ollama list` (model `slang-baku` terdaftar)
- [ ] Output `python setup_model.py` sampai "Selesai!"
- [ ] `ollama run slang-baku "..."` di terminal
- [ ] `ollama ps` (menunjukkan model berjalan lokal, CPU/GPU)
- [ ] Aplikasi GUI tab **Terjemahkan** (catat waktu respons di laptop)
- [ ] Tab **Bandingkan** dengan 3–5 kalimat yang menunjukkan perbedaan jelas
- [ ] Tab **Terjemahkan File** dengan file contoh
- [ ] Grafik dari `laporan_proyek.zip`: `loss_curve.png`, `metrik_sebelum_sesudah.png`, `analisis_dataset.png`

---

## Troubleshooting

| Gejala | Penyebab | Solusi |
|---|---|---|
| `'ollama' is not recognized` / `command not found` | Ollama belum terpasang atau terminal dibuka sebelum instalasi | Pasang Ollama, lalu tutup dan buka ulang terminal |
| `'python' is not recognized` | Python belum masuk PATH | Instal ulang Python dan centang *Add python.exe to PATH*, atau pakai `py` sebagai ganti `python` |
| `running scripts is disabled on this system` | Kebijakan PowerShell | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `ModuleNotFoundError: No module named 'gradio'` | venv belum aktif / library belum terpasang | Aktifkan venv (B3), lalu `pip install -r requirements.txt` |
| Status aplikasi: titik merah **Ollama tidak aktif** | Server Ollama mati | Buka aplikasi Ollama atau jalankan `ollama serve` di terminal lain, lalu klik **Cek status Ollama** di tab Tentang |
| `Model slang-baku belum terpasang` | Langkah B4 belum dijalankan / gagal | `python setup_model.py` |
| `Username Hugging Face belum diisi` | `HF_USERNAME` di `setup_model.py` masih kosong | Isi `HF_USERNAME`, atau pakai `--user <username-hf>` |
| `Repo ... tidak ditemukan atau masih private` | Repo Hugging Face private | Pemilik repo: Settings → Change visibility → Public |
| Tab Bandingkan: `Model qwen2.5:1.5b belum terpasang` | Model dasar belum diunduh | `ollama pull qwen2.5:1.5b` |
| `Error: listen tcp 127.0.0.1:11434: bind: address already in use` | Ollama sudah berjalan (dari aplikasi tray) | Tidak perlu `ollama serve`, langsung lanjut |
| `OSError: Cannot find empty port` | Port 7860 dipakai aplikasi lain | `PORT=7861 python app/app_translator.py` (PowerShell: `$env:PORT=7861; python app/app_translator.py`) |
| Respons pertama lama (10–30 detik) | Model sedang dimuat ke RAM | Normal, terjemahan berikutnya lebih cepat |
| Respons selalu lambat (> 5 detik) | RAM penuh / CPU lemah | Tutup aplikasi berat lain (browser dengan banyak tab, game) |
| Unduhan GGUF terputus | Koneksi tidak stabil | Jalankan ulang `python setup_model.py`, unduhan dilanjutkan |
| Hasil terjemahan aneh / berbeda dari Colab | Kuantisasi Q4_K_M sedikit menurunkan kualitas | Lihat tabel "Penurunan akibat kuantisasi" di notebook bagian 7.2 |

---

## Pembagian tugas
| Anggota | Peran | Bagian di notebook |
|---|---|---|
| Faisal Surya Saputra | Data Engineer & Prep Specialist | Bagian 2 |
| Faza Farih Riyadi | ML/Fine-Tuning Engineer | Bagian 3 dan 4 |
| Yudis Akbar | Deployment & Integration Specialist | Bagian 6 dan 7, aplikasi GUI |
| Danang Setiyoadi | Technical Writer & QA Engineer | Bagian 5, 7.6, 8, 9, unit pengujian, laporan |

## Sumber data
- STIF-Indonesia (Wibowo dkk., IALP 2020), lisensi MIT — <https://github.com/haryoa/stif-indonesia>
- Indonesian Slang Lexicon, lisensi MIT — <https://huggingface.co/datasets/LorthGyu/indonesian-slang-lexicon>
- Data kustom kelompok: 87 + 280 kalimat gaul beserta versi baku
