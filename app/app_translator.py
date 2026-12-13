"""
Aplikasi GUI Penerjemah Bahasa Gaul -> Bahasa Indonesia Baku
Model: Qwen2.5-1.5B-Instruct + QLoRA (GGUF Q4_K_M) yang dijalankan lokal lewat Ollama.

Cara pakai:
    1. Pastikan Ollama berjalan dan model `slang-baku` sudah dibuat (python setup_model.py)
    2. python app/app_translator.py
Aplikasi terbuka otomatis di browser (http://127.0.0.1:7860).
"""
import json
import os
import time
import tempfile
from datetime import datetime

import gradio as gr
import pandas as pd
import requests

# ------------------------------------------------------------------ konfigurasi
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
TUNED_MODEL = os.getenv("TUNED_MODEL", "slang-baku")
BASE_MODEL = os.getenv("BASE_MODEL", "qwen2.5:1.5b")
SYSTEM_PROMPT = ("Kamu adalah asisten yang mengubah kalimat bahasa gaul atau slang Indonesia "
                 "menjadi bahasa Indonesia baku sesuai KBBI. Jawab hanya dengan hasilnya.")
INSTRUCTION = "Ubah kalimat bahasa gaul berikut menjadi bahasa Indonesia baku."
MAX_TOKENS = 128
MAX_FILE_ROWS = 500

CONTOH = [
    "gw mager bgt mau ngampus, gabut jg sih di kos",
    "btw lo udh ngerjain tugas blm? gw blm sm sekali wkwk",
    "jgn baper dong, gw cm becanda doang kok",
    "min paket gw udh 3 hari blm nyampe jg nih, gmn dong",
    "kmrn gw nonton konser, rame bgt sampe desek2an",
    "doi tiba2 ghosting gw pas lg sayang2nya",
]


# ------------------------------------------------------------------ akses Ollama
class OllamaError(RuntimeError):
    pass


def daftar_model():
    """Nama model yang terpasang di Ollama, atau raise OllamaError."""
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
    except requests.RequestException as e:
        raise OllamaError(
            f"Tidak bisa terhubung ke Ollama di {OLLAMA_URL}. "
            "Buka aplikasi Ollama (atau jalankan `ollama serve`) lalu coba lagi."
        ) from e
    return [m["name"] for m in r.json().get("models", [])]


def model_tersedia(nama, models):
    """Ollama menamai model `nama:tag`; tanpa tag berarti `:latest`."""
    target = nama if ":" in nama else f"{nama}:latest"
    return target in models or nama in models


def cek_model(nama):
    models = daftar_model()
    if not model_tersedia(nama, models):
        petunjuk = ("jalankan `python setup_model.py`" if nama == TUNED_MODEL
                    else f"jalankan `ollama pull {nama}`")
        raise OllamaError(f"Model `{nama}` belum terpasang di Ollama. Untuk memasangnya, {petunjuk}.")


def _payload_tuned(text, stream):
    # Template, system prompt, dan instruksi sudah ada di Modelfile model slang-baku
    return "/api/generate", {"model": TUNED_MODEL, "prompt": text, "stream": stream,
                             "options": {"temperature": 0, "num_predict": MAX_TOKENS}}


def _payload_base(text, stream):
    # Model dasar diberi prompt yang SAMA dengan saat training agar perbandingan adil
    return "/api/chat", {"model": BASE_MODEL, "stream": stream,
                         "options": {"temperature": 0, "num_predict": MAX_TOKENS},
                         "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                      {"role": "user", "content": f"{INSTRUCTION}\n\n{text}"}]}


def terjemahkan_stream(text, base=False):
    """Generator: menghasilkan teks terjemahan sedikit demi sedikit."""
    path, payload = (_payload_base if base else _payload_tuned)(text, True)
    try:
        with requests.post(f"{OLLAMA_URL}{path}", json=payload, stream=True, timeout=300) as r:
            if r.status_code == 404:
                raise OllamaError(f"Model `{payload['model']}` tidak ditemukan di Ollama.")
            r.raise_for_status()
            hasil = ""
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise OllamaError(data["error"])
                hasil += data.get("response") or data.get("message", {}).get("content", "")
                yield hasil
                if data.get("done"):
                    break
    except requests.RequestException as e:
        raise OllamaError(f"Koneksi ke Ollama terputus: {e}") from e


def terjemahkan(text, base=False):
    hasil = ""
    for hasil in terjemahkan_stream(text, base=base):
        pass
    return hasil.strip()


# ------------------------------------------------------------------ handler UI
def _status_md():
    try:
        models = daftar_model()
    except OllamaError as e:
        return f"🔴 **Ollama tidak aktif.** {e}"
    tuned = "✅" if model_tersedia(TUNED_MODEL, models) else "❌"
    base = "✅" if model_tersedia(BASE_MODEL, models) else "⚪ (opsional)"
    return f"🟢 **Ollama aktif** · model fine-tuning `{TUNED_MODEL}` {tuned} · model dasar `{BASE_MODEL}` {base}"


def ui_terjemahkan(text, riwayat):
    text = (text or "").strip()
    if not text:
        gr.Warning("Ketik kalimat bahasa gaul terlebih dahulu.")
        yield "", "", riwayat
        return
    try:
        cek_model(TUNED_MODEL)
        t0 = time.time()
        hasil = ""
        for hasil in terjemahkan_stream(text):
            yield hasil, "⏳ menerjemahkan…", riwayat
        hasil = hasil.strip()
        detik = time.time() - t0
    except OllamaError as e:
        gr.Warning(str(e))
        yield "", f"⚠️ {e}", riwayat
        return
    riwayat = riwayat + [{"waktu": datetime.now().strftime("%H:%M:%S"), "gaul": text, "baku": hasil,
                          "detik": round(detik, 2)}]
    info = f"⏱️ {detik:.2f} detik · {len(text.split())} → {len(hasil.split())} kata"
    yield hasil, info, riwayat


def ui_bandingkan(text):
    text = (text or "").strip()
    if not text:
        gr.Warning("Ketik kalimat bahasa gaul terlebih dahulu.")
        return "", "", ""
    keluaran = []
    for base in (True, False):
        nama = BASE_MODEL if base else TUNED_MODEL
        try:
            cek_model(nama)
            t0 = time.time()
            keluaran.append((terjemahkan(text, base=base), time.time() - t0))
        except OllamaError as e:
            keluaran.append((f"⚠️ {e}", None))
    (b, tb), (f, tf) = keluaran
    fmt = lambda t: "-" if t is None else f"{t:.2f} detik"
    info = f"Model dasar: {fmt(tb)} · Model fine-tuning: {fmt(tf)}"
    return b, f, info


def _baca_file(path):
    nama = path.lower()
    if nama.endswith(".csv"):
        df = pd.read_csv(path)
        kolom = next((c for c in df.columns if c.lower() in ("input", "informal", "gaul", "kalimat", "text")),
                     df.columns[0])
        baris = df[kolom].dropna().astype(str).tolist()
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            baris = [l.strip() for l in f]
    return [b for b in baris if b.strip()]


def ui_file(file, progress=gr.Progress()):
    if file is None:
        gr.Warning("Unggah file .txt (satu kalimat per baris) atau .csv terlebih dahulu.")
        return None, None, ""
    path = file if isinstance(file, str) else file.name
    try:
        baris = _baca_file(path)
    except Exception as e:  # file rusak / encoding aneh
        gr.Warning(f"File tidak bisa dibaca: {e}")
        return None, None, ""
    if not baris:
        gr.Warning("File kosong.")
        return None, None, ""
    if len(baris) > MAX_FILE_ROWS:
        gr.Info(f"Hanya {MAX_FILE_ROWS} baris pertama yang diproses.")
        baris = baris[:MAX_FILE_ROWS]
    try:
        cek_model(TUNED_MODEL)
    except OllamaError as e:
        gr.Warning(str(e))
        return None, None, f"⚠️ {e}"
    t0, hasil = time.time(), []
    for kal in progress.tqdm(baris, desc="Menerjemahkan"):
        try:
            hasil.append(terjemahkan(kal))
        except OllamaError as e:
            hasil.append(f"[GAGAL: {e}]")
    df = pd.DataFrame({"gaul": baris, "baku": hasil})
    out = os.path.join(tempfile.mkdtemp(), f"hasil_terjemahan_{datetime.now():%Y%m%d_%H%M%S}.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")   # utf-8-sig agar rapi dibuka di Excel
    detik = time.time() - t0
    return df, out, f"✅ {len(df)} kalimat selesai dalam {detik:.1f} detik ({detik / len(df):.2f} detik/kalimat)"


def _riwayat_df(riwayat):
    return pd.DataFrame(riwayat[::-1], columns=["waktu", "gaul", "baku", "detik"])


def ui_ekspor(riwayat):
    if not riwayat:
        gr.Warning("Riwayat masih kosong.")
        return None
    out = os.path.join(tempfile.mkdtemp(), f"riwayat_{datetime.now():%Y%m%d_%H%M%S}.csv")
    pd.DataFrame(riwayat).to_csv(out, index=False, encoding="utf-8-sig")
    return out


def ui_hapus():
    return [], _riwayat_df([])


# ------------------------------------------------------------------ tampilan
CSS = """
#judul h1 {margin-bottom: 0}
#judul p {margin-top: 4px; opacity: .8}
.hasil textarea {font-size: 1.1rem !important; line-height: 1.5 !important}
footer {display: none !important}
"""

with gr.Blocks(title="Penerjemah Bahasa Gaul → Baku") as demo:
    riwayat = gr.State([])

    gr.Markdown("# 🗣️ Penerjemah Bahasa Gaul → Bahasa Indonesia Baku\n"
                "Qwen2.5-1.5B-Instruct hasil fine-tuning QLoRA, berjalan **lokal** di laptop melalui Ollama.",
                elem_id="judul")
    status = gr.Markdown(_status_md())

    with gr.Tabs():
        # ---------------- Tab 1: terjemahkan
        with gr.Tab("✍️ Terjemahkan"):
            with gr.Row(equal_height=True):
                with gr.Column():
                    inp = gr.Textbox(label="Kalimat bahasa gaul", lines=5, autofocus=True,
                                     placeholder="contoh: gw mager bgt mau ngampus  (Enter untuk menerjemahkan, Shift+Enter untuk baris baru)")
                    with gr.Row():
                        btn_hapus_inp = gr.ClearButton(value="Bersihkan")
                        btn = gr.Button("Terjemahkan ➜", variant="primary")
                with gr.Column():
                    out = gr.Textbox(label="Bahasa Indonesia baku", lines=5, interactive=False,
                                     buttons=["copy"], elem_classes="hasil")
                    info = gr.Markdown()
            btn_hapus_inp.add([inp, out, info])
            gr.Examples(CONTOH, inputs=inp, label="Coba contoh")
            for trig in (btn.click, inp.submit):
                trig(ui_terjemahkan, [inp, riwayat], [out, info, riwayat], concurrency_limit=1)

        # ---------------- Tab 2: bandingkan
        with gr.Tab("⚖️ Bandingkan Sebelum vs Sesudah"):
            gr.Markdown(f"Kalimat yang sama diterjemahkan oleh **model dasar** `{BASE_MODEL}` (sebelum fine-tuning) "
                        f"dan **model fine-tuning** `{TUNED_MODEL}`, dengan prompt yang sama.")
            inp_b = gr.Textbox(label="Kalimat bahasa gaul", lines=3)
            btn_b = gr.Button("Bandingkan", variant="primary")
            with gr.Row(equal_height=True):
                out_base = gr.Textbox(label=f"Model dasar ({BASE_MODEL})", lines=4, interactive=False)
                out_tuned = gr.Textbox(label=f"Model fine-tuning ({TUNED_MODEL})", lines=4, interactive=False,
                                       elem_classes="hasil")
            info_b = gr.Markdown()
            gr.Examples(CONTOH, inputs=inp_b, label="Coba contoh")
            for trig in (btn_b.click, inp_b.submit):
                trig(ui_bandingkan, inp_b, [out_base, out_tuned, info_b], concurrency_limit=1)

        # ---------------- Tab 3: file
        with gr.Tab("📄 Terjemahkan File"):
            gr.Markdown(f"Unggah **.txt** (satu kalimat per baris) atau **.csv** (kolom `input`/`gaul`/`kalimat`, "
                        f"atau kolom pertama). Maksimal {MAX_FILE_ROWS} baris.")
            with gr.Row():
                f_in = gr.File(label="File masukan", file_types=[".txt", ".csv"])
                f_out = gr.File(label="Unduh hasil (CSV)")
            btn_f = gr.Button("Terjemahkan file", variant="primary")
            info_f = gr.Markdown()
            tabel_f = gr.Dataframe(label="Hasil", wrap=True, interactive=False, column_widths=["45%", "55%"])
            btn_f.click(ui_file, f_in, [tabel_f, f_out, info_f], concurrency_limit=1)

        # ---------------- Tab 4: riwayat
        with gr.Tab("🕘 Riwayat"):
            tabel_r = gr.Dataframe(value=_riwayat_df([]), label="Terjemahan sesi ini (terbaru di atas)",
                                   wrap=True, interactive=False, column_widths=["10%", "38%", "42%", "10%"])
            with gr.Row():
                btn_ekspor = gr.Button("Ekspor ke CSV")
                btn_hapus = gr.Button("Hapus riwayat", variant="stop")
            f_riwayat = gr.File(label="File riwayat")
            btn_ekspor.click(ui_ekspor, riwayat, f_riwayat)
            btn_hapus.click(ui_hapus, None, [riwayat, tabel_r])

        # ---------------- Tab 5: tentang
        with gr.Tab("ℹ️ Tentang & Status"):
            gr.Markdown(f"""
| Komponen | Keterangan |
|---|---|
| Model dasar | Qwen2.5-1.5B-Instruct |
| Metode | QLoRA (r=16, alpha=32), Unsloth |
| Format deploy | GGUF Q4_K_M via Ollama (`{TUNED_MODEL}`) |
| Server Ollama | `{OLLAMA_URL}` |
| Data latih | STIF-Indonesia + Indonesian Slang Lexicon + data kustom kelompok |

Semua proses berjalan di komputer ini. Tidak ada teks yang dikirim ke internet.""")
            btn_status = gr.Button("🔄 Cek ulang status Ollama")
            btn_status.click(_status_md, None, status)

    # riwayat tab ikut diperbarui setelah menerjemahkan
    riwayat.change(_riwayat_df, riwayat, tabel_r)
    demo.load(_status_md, None, status)


if __name__ == "__main__":
    demo.queue().launch(
        inbrowser=True,
        server_name=os.getenv("HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=CSS,
    )
