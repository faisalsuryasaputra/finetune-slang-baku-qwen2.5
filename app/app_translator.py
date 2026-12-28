"""
Aplikasi GUI Penerjemah Bahasa Gaul -> Bahasa Indonesia Baku
Model: Qwen2.5-1.5B-Instruct + QLoRA (GGUF Q4_K_M) yang dijalankan lokal lewat Ollama.

Cara pakai:
    1. Pastikan Ollama berjalan dan model `slang-baku` sudah dibuat (python setup_model.py)
    2. python app/app_translator.py
Aplikasi terbuka otomatis di browser (http://127.0.0.1:7860).
"""
import html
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
def _pesan(teks, jenis="info"):
    """Baris keterangan kecil di bawah panel. jenis: info, proses, galat."""
    if not teks:
        return ""
    if jenis == "proses":
        return f'<div class="pesan proses">{html.escape(teks)}<span class="titik"><i></i><i></i><i></i></span></div>'
    return f'<div class="pesan {jenis}">{html.escape(teks)}</div>'


def _status_html():
    try:
        models = daftar_model()
    except OllamaError:
        return ('<div class="status"><span class="dot off"></span><span class="st">Ollama tidak aktif</span>'
                '<span class="meta">Buka aplikasi Ollama, lalu klik Cek status di tab Tentang</span></div>')
    tuned = model_tersedia(TUNED_MODEL, models)
    base = model_tersedia(BASE_MODEL, models)
    kelas = "on" if tuned else "warn"
    teks = "Ollama aktif" if tuned else f"Model {TUNED_MODEL} belum terpasang"
    meta = f"{TUNED_MODEL} {'siap' if tuned else 'tidak ada'} · {BASE_MODEL} {'siap' if base else 'tidak ada'}"
    return (f'<div class="status"><span class="dot {kelas}"></span><span class="st">{html.escape(teks)}</span>'
            f'<span class="meta">{html.escape(meta)}</span></div>')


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
        yield "", _pesan("Menerjemahkan", "proses"), riwayat
        for hasil in terjemahkan_stream(text):
            yield hasil, _pesan("Menerjemahkan", "proses"), riwayat
        hasil = hasil.strip()
        detik = time.time() - t0
    except OllamaError as e:
        gr.Warning(str(e))
        yield "", _pesan(str(e), "galat"), riwayat
        return
    riwayat = riwayat + [{"waktu": datetime.now().strftime("%H:%M:%S"), "gaul": text, "baku": hasil,
                          "detik": round(detik, 2)}]
    yield hasil, _pesan(f"Selesai dalam {detik:.2f} detik"), riwayat


def ui_bandingkan_mulai(text):
    if not (text or "").strip():
        return gr.update(), gr.update(), ""
    return "", "", _pesan("Menjalankan kedua model", "proses")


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
            keluaran.append((str(e), None))
    (b, tb), (f, tf) = keluaran
    fmt = lambda t: "-" if t is None else f"{t:.2f} detik"
    return b, f, _pesan(f"Model dasar {fmt(tb)} · Model fine-tuning {fmt(tf)}")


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
    except Exception as e:  # file rusak atau encoding tidak dikenali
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
        return None, None, _pesan(str(e), "galat")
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
    return df, out, _pesan(f"{len(df)} kalimat selesai dalam {detik:.1f} detik, "
                           f"rata-rata {detik / len(df):.2f} detik per kalimat")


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


def hitung_karakter(text):
    return f'<div class="pesan">{len(text or "")} karakter</div>'


# ------------------------------------------------------------------ tampilan
# Aplikasi selalu tampil terang, juga saat macOS/Windows memakai mode gelap.
HEAD = """
<script>
(function () {
  var u = new URL(window.location.href);
  if (u.searchParams.get('__theme') !== 'light') {
    u.searchParams.set('__theme', 'light');
    window.location.replace(u.toString());
  }
  var lepasGelap = function () {
    document.documentElement.classList.remove('dark');
    if (document.body) document.body.classList.remove('dark');
    // matikan garis merah pemeriksa ejaan, karena bahasa gaul memang tidak baku
    document.querySelectorAll('textarea').forEach(function (t) { t.spellcheck = false; });
  };
  lepasGelap();
  new MutationObserver(lepasGelap).observe(document.documentElement,
      {attributes: true, subtree: true, attributeFilter: ['class']});
  new MutationObserver(lepasGelap).observe(document.documentElement, {childList: true, subtree: true});
})();
</script>
"""

CSS = """
:root {
  --aksen: #1a56db; --aksen-tua: #1446b8; --aksen-muda: #e8effd;
  --teks: #111827; --teks-2: #4b5563; --teks-3: #9ca3af;
  --garis: #e5e7eb; --latar: #f6f8fb; --kartu: #ffffff; --hasil: #f3f6fa;
  --radius: 16px; --gerak: cubic-bezier(.2, .8, .2, 1);
  color-scheme: light;
}
html, body, gradio-app, .gradio-container, .main, .wrap.main {background: var(--latar) !important; color: var(--teks) !important;}
.gradio-container {max-width: 1120px !important; width: 100% !important; margin: 0 auto !important; padding: 28px 24px 40px !important;}
.gradio-container .main, .gradio-container .wrap.main, .gradio-container .contain, .gradio-container .tabs,
.gradio-container .tabitem {width: 100% !important; max-width: none !important;}
footer {display: none !important;}
.gradio-container * {--block-border-width: 0px; --block-shadow: none;}

/* Hapus bingkai bawaan Gradio di sekitar komponen */
.gradio-container .block, .gradio-container .form, .gradio-container .row, .gradio-container .column {
  background: transparent !important; border: none !important; box-shadow: none !important;}
.gradio-container .html-container {padding: 0 !important;}

/* Animasi masuk */
@keyframes naik {from {opacity: 0; transform: translateY(10px);} to {opacity: 1; transform: none;}}
@keyframes muncul {from {opacity: 0;} to {opacity: 1;}}
@keyframes denyut {0% {box-shadow: 0 0 0 0 rgba(22,163,74,.45);} 70% {box-shadow: 0 0 0 8px rgba(22,163,74,0);} 100% {box-shadow: 0 0 0 0 rgba(22,163,74,0);}}
@keyframes lompat {0%, 80%, 100% {opacity: .25; transform: translateY(0);} 40% {opacity: 1; transform: translateY(-3px);}}
@keyframes geser {from {background-position: 200% 0;} to {background-position: -200% 0;}}
#header {animation: naik .5s var(--gerak) both;}
.tabs {animation: naik .5s var(--gerak) .08s both;}
.tabitem > .column, .tabitem > div {animation: naik .45s var(--gerak) both;}

/* Header */
#header {display: flex; align-items: center; justify-content: space-between; gap: 16px; flex-wrap: wrap;
         padding: 4px 2px 22px !important;}
#header > * {flex: 1 1 auto !important; min-width: 0 !important; width: auto !important;}
#header > *:last-child {display: flex !important; justify-content: flex-end !important; flex: 0 0 auto !important;}
.logo {display: flex; align-items: center; gap: 12px;}
.logo .ikon {width: 38px; height: 38px; border-radius: 11px; background: var(--aksen); color: #fff;
             display: grid; place-items: center; font-weight: 700; font-size: 15px; letter-spacing: -.02em; color: #fff !important;}
.logo .judul {font-size: 20px; font-weight: 600; color: var(--teks); letter-spacing: -.015em; line-height: 1.2;}
.logo .sub {font-size: 13px; color: var(--teks-2); margin-top: 2px;}
.status {display: inline-flex; align-items: center; gap: 8px; font-size: 13px; color: var(--teks);
         background: var(--kartu); border: 1px solid var(--garis); border-radius: 999px; padding: 7px 14px;}
.status .meta {color: var(--teks-3); padding-left: 8px; border-left: 1px solid var(--garis);}
.status .dot {width: 8px; height: 8px; border-radius: 50%; flex: none;}
.status .dot.on {background: #16a34a; animation: denyut 2s infinite;}
.status .dot.warn {background: #d97706;} .status .dot.off {background: #dc2626;}

/* Tab berbentuk kapsul */
.tab-wrapper {border: none !important; margin-bottom: 18px !important; height: auto !important;}
.tab-wrapper::after, .tab-container::after {display: none !important;}
.tab-container {gap: 8px !important; border: none !important; padding: 2px 2px 6px !important; overflow: visible !important; height: auto !important;}
.tab-wrapper, .tab-wrapper * {overflow: visible !important;}
.tab-container button {border: 1px solid var(--garis) !important; border-radius: 999px !important;
  padding: 8px 18px !important; font-size: 14px !important; font-weight: 500 !important; color: var(--teks-2) !important;
  background: var(--kartu) !important; transition: all .2s var(--gerak) !important; height: auto !important;}
.tab-container button:hover {border-color: #c7d2fe !important; color: var(--aksen) !important; transform: translateY(-1px);}
.tab-container button.selected {background: var(--aksen-muda) !important; border-color: var(--aksen-muda) !important;
  color: var(--aksen) !important;}
.tab-container button.selected::after {display: none !important;}
.tabitem {border: none !important; padding: 0 !important; background: transparent !important;}

/* Kartu penerjemah */
.kartu {background: var(--kartu) !important; border: 1px solid var(--garis) !important; border-radius: var(--radius) !important;
        box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px -12px rgba(16,24,40,.08) !important;
        overflow: hidden; padding: 0 !important; gap: 0 !important;}
.langbar {display: grid; grid-template-columns: 1fr 44px 1fr; align-items: center; border-bottom: 1px solid var(--garis);
          padding: 0 8px;}
.langbar.satu {grid-template-columns: 1fr;}
.langbar span {font-size: 14px; font-weight: 600; color: var(--aksen); padding: 14px 12px 12px; justify-self: start;
               border-bottom: 2px solid var(--aksen); margin-bottom: -1px;}
.langbar .panah {justify-self: center; border: none; padding: 0; width: 32px; height: 32px; border-radius: 50%;
                 display: grid; place-items: center; color: var(--teks-2); font-weight: 400; transition: background .2s;}
.langbar .panah:hover {background: var(--latar);}
.kartu > .row {gap: 0 !important; flex-wrap: nowrap !important;}
.kartu .column {padding: 0 !important; gap: 0 !important; min-width: 0 !important;}
.kolom-hasil {background: var(--hasil) !important; border-left: 1px solid var(--garis) !important;}

/* Kotak teks */
.panel {padding: 0 !important;}
.panel label, .panel .input-container {background: transparent !important; border: none !important; box-shadow: none !important;}
.panel textarea {font-size: 21px !important; line-height: 1.55 !important; color: var(--teks) !important;
  background: transparent !important; border: none !important; box-shadow: none !important; outline: none !important;
  padding: 18px 20px !important; resize: none !important; font-weight: 400 !important;}
.panel textarea::placeholder {color: var(--teks-3) !important; opacity: 1 !important;}
.panel-hasil textarea {color: #0b1f44 !important;}
.panel-tunggal {background: var(--kartu) !important; border: 1px solid var(--garis) !important; border-radius: var(--radius) !important;
  transition: border-color .2s, box-shadow .2s;}
.panel-tunggal:focus-within {border-color: var(--aksen) !important; box-shadow: 0 0 0 4px rgba(26,86,219,.12) !important;}
.kartu:focus-within {border-color: #c7d6f7 !important;}
.panel button, .panel .icon-button {color: var(--teks-2) !important; background: transparent !important; border-radius: 8px !important;}
.panel button:hover {background: rgba(17,24,39,.06) !important; color: var(--teks) !important;}
.kaki {padding: 0 !important; min-height: 34px;}
.kaki .pesan {padding: 4px 20px 14px;}

/* Pesan kecil dan indikator proses */
.pesan {font-size: 12.5px; color: var(--teks-2); animation: muncul .3s ease both;}
.pesan.galat {color: #b42318;}
.pesan.proses {color: var(--aksen); display: inline-flex; align-items: center; gap: 6px;}
.pesan .titik {display: inline-flex; gap: 3px;}
.pesan .titik i {width: 4px; height: 4px; border-radius: 50%; background: currentColor; animation: lompat 1s infinite;}
.pesan .titik i:nth-child(2) {animation-delay: .15s;} .pesan .titik i:nth-child(3) {animation-delay: .3s;}
.kolom-hasil:has(.proses) {background-image: linear-gradient(90deg, transparent 0%, rgba(26,86,219,.06) 50%, transparent 100%);
  background-size: 200% 100%; animation: geser 1.4s linear infinite;}

/* Tombol */
.aksi {gap: 10px !important; margin-top: 16px !important;}
.gradio-container button.primary, .gradio-container button.secondary {
  border-radius: 10px !important; font-size: 14px !important; font-weight: 500 !important; padding: 10px 20px !important;
  transition: transform .15s var(--gerak), box-shadow .2s, background .2s !important; box-shadow: none !important;}
.gradio-container button.primary {background: var(--aksen) !important; color: #fff !important; border: none !important;}
.gradio-container button.primary:hover {background: var(--aksen-tua) !important; transform: translateY(-1px);
  box-shadow: 0 6px 16px -6px rgba(26,86,219,.55) !important;}
.gradio-container button.secondary {background: var(--kartu) !important; color: var(--teks) !important;
  border: 1px solid var(--garis) !important;}
.gradio-container button.secondary:hover {background: var(--latar) !important; transform: translateY(-1px);}
.gradio-container button:active {transform: translateY(0) scale(.98) !important;}

/* Contoh kalimat */
.contoh {margin-top: 22px !important;}
.contoh .label, .contoh label, .contoh span {color: var(--teks-2) !important; font-size: 13px !important; font-weight: 500 !important;
  background: transparent !important; border: none !important;}
.gradio-container .gallery {gap: 8px !important;}
.gradio-container .gallery-item {background: var(--kartu) !important; color: var(--teks) !important; border: 1px solid var(--garis) !important;
  border-radius: 999px !important; padding: 7px 14px !important; font-size: 13.5px !important;
  transition: all .2s var(--gerak) !important;}
.gradio-container .gallery-item:hover {border-color: var(--aksen) !important; color: var(--aksen) !important;
  background: var(--aksen-muda) !important; transform: translateY(-2px);}
.gradio-container .gallery-item * {color: inherit !important; background: transparent !important;}

/* Teks keterangan, tabel, dan file */
.keterangan, .keterangan p {color: var(--teks-2) !important; font-size: 14px !important; margin-bottom: 12px !important;}
.gradio-container .prose, .gradio-container .prose * {color: var(--teks) !important;}
.gradio-container .prose code {background: var(--aksen-muda) !important; color: var(--aksen) !important; border-radius: 6px;
  padding: 1px 6px; border: none !important;}
.gradio-container .prose table {border-collapse: collapse; width: 100%; background: var(--kartu); border-radius: 12px; overflow: hidden;}
.gradio-container .prose th, .gradio-container .prose td {border: 1px solid var(--garis) !important; padding: 10px 14px !important;
  background: var(--kartu) !important; text-align: left;}
.gradio-container .prose th {background: var(--latar) !important; font-weight: 600;}
.kotak {background: var(--kartu) !important; border: 1px solid var(--garis) !important; border-radius: var(--radius) !important;
        padding: 14px !important; transition: border-color .2s;}
.kotak:hover {border-color: #c7d6f7 !important;}
.kotak *, .kotak label span {color: var(--teks) !important;}
.kotak table, .kotak th, .kotak td {background: var(--kartu) !important; border-color: var(--garis) !important;}
.kotak th {background: var(--latar) !important;}
.kotak table, .kotak table * {font-family: Inter, -apple-system, BlinkMacSystemFont, system-ui, sans-serif !important; font-size: 14px !important;}

@media (max-width: 760px) {
  .kartu > .row {flex-wrap: wrap !important;}
  .kolom-hasil {border-left: none !important; border-top: 1px solid var(--garis) !important;}
  .langbar {grid-template-columns: 1fr 32px 1fr;}
}
@media (prefers-reduced-motion: reduce) {*, *::before, *::after {animation: none !important; transition: none !important;}}
"""

TEMA = gr.themes.Base(
    primary_hue="blue", neutral_hue="gray",
    font=[gr.themes.GoogleFont("Inter"), "-apple-system", "BlinkMacSystemFont", "system-ui", "sans-serif"],
).set(body_background_fill="#f6f8fb", body_text_color="#111827", block_background_fill="#ffffff",
      block_border_width="0px", block_shadow="none", input_background_fill="#ffffff",
      button_primary_background_fill="#1a56db", button_primary_background_fill_hover="#1446b8",
      button_primary_text_color="#ffffff")


def langbar(kiri, kanan=None):
    if kanan is None:
        return gr.HTML(f'<div class="langbar satu"><span>{kiri}</span></div>')
    return gr.HTML(f'<div class="langbar"><span>{kiri}</span><span class="panah" title="Arah terjemahan">'
                   f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" '
                   f'stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14M13 6l6 6-6 6"/></svg></span>'
                   f'<span>{kanan}</span></div>')


with gr.Blocks(title="Penerjemah Bahasa Gaul ke Bahasa Baku") as demo:
    riwayat = gr.State([])

    with gr.Row(elem_id="header"):
        gr.HTML('<div class="logo"><div class="ikon">GB</div><div><div class="judul">Penerjemah Gaul ke Baku</div>'
                '<div class="sub">Qwen2.5-1.5B hasil fine-tuning QLoRA, berjalan lokal melalui Ollama</div></div></div>')
        status = gr.HTML(_status_html())

    with gr.Tabs():
        # ---------------- Teks
        with gr.Tab("Teks"):
            with gr.Column(elem_classes="kartu"):
                langbar("Bahasa gaul", "Bahasa Indonesia baku")
                with gr.Row(equal_height=True):
                    with gr.Column():
                        inp = gr.Textbox(show_label=False, lines=6, max_lines=12, autofocus=True, container=False,
                                         placeholder="Ketik kalimat bahasa gaul", elem_classes="panel")
                        jumlah = gr.HTML(hitung_karakter(""), elem_classes="kaki")
                    with gr.Column(elem_classes="kolom-hasil"):
                        out = gr.Textbox(show_label=False, lines=6, max_lines=12, interactive=False, container=False,
                                         placeholder="Terjemahan", buttons=["copy"], elem_classes=["panel", "panel-hasil"])
                        info = gr.HTML("", elem_classes="kaki")
            with gr.Row(elem_classes="aksi"):
                btn_hapus_inp = gr.ClearButton(value="Hapus", variant="secondary", scale=0, min_width=120)
                btn = gr.Button("Terjemahkan", variant="primary", scale=0, min_width=150)
            btn_hapus_inp.add([inp, out, info])
            gr.Examples(CONTOH, inputs=inp, label="Contoh kalimat", elem_id="contoh-teks")
            inp.change(hitung_karakter, inp, jumlah, show_progress="hidden")
            for trig in (btn.click, inp.submit):
                trig(ui_terjemahkan, [inp, riwayat], [out, info, riwayat], concurrency_limit=1, show_progress="hidden")

        # ---------------- Bandingkan
        with gr.Tab("Bandingkan"):
            gr.Markdown(f"Kalimat yang sama diterjemahkan oleh model dasar `{BASE_MODEL}` dan model hasil "
                        f"fine-tuning `{TUNED_MODEL}` dengan prompt yang sama.", elem_classes="keterangan")
            inp_b = gr.Textbox(show_label=False, lines=3, container=False, placeholder="Ketik kalimat bahasa gaul",
                               elem_classes=["panel", "panel-tunggal"])
            with gr.Row(elem_classes="aksi"):
                btn_b = gr.Button("Bandingkan", variant="primary", scale=0, min_width=150)
            with gr.Row(equal_height=True):
                with gr.Column(elem_classes="kartu"):
                    langbar("Sebelum fine-tuning")
                    with gr.Column(elem_classes="kolom-hasil"):
                        out_base = gr.Textbox(show_label=False, lines=5, interactive=False, container=False,
                                              elem_classes=["panel", "panel-hasil"])
                with gr.Column(elem_classes="kartu"):
                    langbar("Sesudah fine-tuning")
                    with gr.Column(elem_classes="kolom-hasil"):
                        out_tuned = gr.Textbox(show_label=False, lines=5, interactive=False, buttons=["copy"],
                                               container=False, elem_classes=["panel", "panel-hasil"])
            info_b = gr.HTML("", elem_classes="kaki")
            gr.Examples(CONTOH, inputs=inp_b, label="Contoh kalimat", elem_id="contoh-banding")
            for trig in (btn_b.click, inp_b.submit):
                trig(ui_bandingkan_mulai, inp_b, [out_base, out_tuned, info_b], show_progress="hidden").then(
                    ui_bandingkan, inp_b, [out_base, out_tuned, info_b], concurrency_limit=1, show_progress="hidden")

        # ---------------- Dokumen
        with gr.Tab("Dokumen"):
            gr.Markdown(f"Unggah file .txt dengan satu kalimat per baris, atau file .csv dengan kolom `input`, `gaul`, "
                        f"atau `kalimat`. Maksimal {MAX_FILE_ROWS} baris.", elem_classes="keterangan")
            with gr.Row(equal_height=True):
                f_in = gr.File(label="File masukan", file_types=[".txt", ".csv"], height=220, elem_classes="kotak")
                f_out = gr.File(label="Hasil terjemahan", height=220, elem_classes="kotak")
            with gr.Row(elem_classes="aksi"):
                btn_f = gr.Button("Terjemahkan dokumen", variant="primary", scale=0, min_width=230)
            info_f = gr.HTML("", elem_classes="kaki")
            tabel_f = gr.Dataframe(label="Hasil", wrap=True, interactive=False, column_widths=["45%", "55%"],
                                   elem_classes="kotak")
            btn_f.click(ui_file, f_in, [tabel_f, f_out, info_f], concurrency_limit=1)

        # ---------------- Riwayat
        with gr.Tab("Riwayat"):
            tabel_r = gr.Dataframe(value=_riwayat_df([]), label="Terjemahan pada sesi ini, terbaru di atas",
                                   wrap=True, interactive=False, column_widths=["12%", "38%", "40%", "10%"],
                                   elem_classes="kotak")
            with gr.Row(elem_classes="aksi"):
                btn_ekspor = gr.Button("Ekspor CSV", variant="secondary", scale=0, min_width=140)
                btn_hapus = gr.Button("Hapus riwayat", variant="secondary", scale=0, min_width=140)
            f_riwayat = gr.File(label="File riwayat", height=110, elem_classes="kotak")
            btn_ekspor.click(ui_ekspor, riwayat, f_riwayat)
            btn_hapus.click(ui_hapus, None, [riwayat, tabel_r])

        # ---------------- Tentang
        with gr.Tab("Tentang"):
            gr.Markdown(f"""
| Komponen | Keterangan |
|---|---|
| Model dasar | Qwen2.5-1.5B-Instruct |
| Metode | QLoRA, r = 16, alpha = 32, dilatih dengan Unsloth |
| Format deploy | GGUF Q4_K_M melalui Ollama, model `{TUNED_MODEL}` |
| Server Ollama | `{OLLAMA_URL}` |
| Data latih | STIF-Indonesia, Indonesian Slang Lexicon, dan data kustom kelompok |

Semua proses berjalan di komputer ini. Teks yang diterjemahkan tidak dikirim ke internet.""")
            with gr.Row(elem_classes="aksi"):
                btn_status = gr.Button("Cek status Ollama", variant="secondary", scale=0, min_width=170)
            btn_status.click(_status_html, None, status)

    riwayat.change(_riwayat_df, riwayat, tabel_r)
    demo.load(_status_html, None, status)


if __name__ == "__main__":
    demo.queue().launch(
        inbrowser=True,
        server_name=os.getenv("HOST", "127.0.0.1"),
        server_port=int(os.getenv("PORT", "7860")),
        theme=TEMA,
        css=CSS,
        head=HEAD,
    )
