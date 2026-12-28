"""
Mengunduh model hasil fine-tuning (GGUF + Modelfile) dari Hugging Face,
lalu mendaftarkannya ke Ollama dengan nama `slang-baku`.

    python setup_model.py                 # pakai repo default
    python setup_model.py --base          # sekalian unduh model dasar qwen2.5:1.5b (untuk mode perbandingan)
    python setup_model.py --user usernamehf  # kalau HF_USERNAME di bawah belum diisi

Isi HF_USERNAME dengan username Hugging Face akun yang dipakai saat menjalankan notebook di Colab.
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import requests

HF_USERNAME = "faisalwp"                           # username Hugging Face pemilik repo GGUF
REPO_NAME = "qwen2.5-1.5b-slang-baku-GGUF"          # sama dengan cfg.gguf_repo_name di notebook
GGUF_NAME = "slang-baku-qwen2.5-1.5b-Q4_K_M.gguf"
MODEL_NAME = "slang-baku"
BASE_MODEL = "qwen2.5:1.5b"
OLLAMA_URL = "http://localhost:11434"
MODEL_DIR = Path(__file__).resolve().parent / "model"


def langkah(n, teks):
    print(f"\n[{n}/4] {teks}")


def gagal(pesan):
    print(f"\nGAGAL: {pesan}")
    sys.exit(1)


def ollama_aktif():
    try:
        return requests.get(OLLAMA_URL, timeout=2).ok
    except requests.RequestException:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=HF_USERNAME, help="username Hugging Face pemilik repo GGUF")
    ap.add_argument("--repo", default=None, help="nama lengkap repo (user/nama-repo), menimpa --user")
    ap.add_argument("--base", action="store_true", help=f"unduh juga model dasar {BASE_MODEL}")
    args = ap.parse_args()
    if args.repo is None:
        if not args.user:
            gagal("Username Hugging Face belum diisi. Buka setup_model.py dan isi HF_USERNAME, "
                  "atau jalankan:  python setup_model.py --user <username-hf-kamu>")
        args.repo = f"{args.user}/{REPO_NAME}"

    langkah(1, "Memeriksa Ollama")
    if shutil.which("ollama") is None:
        gagal("Perintah `ollama` tidak ditemukan. Pasang dari https://ollama.com/download, "
              "lalu TUTUP dan BUKA ULANG terminal ini.")
    if not ollama_aktif():
        print("   Server Ollama belum berjalan, mencoba menyalakan…")
        subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(20):
            time.sleep(1)
            if ollama_aktif():
                break
        else:
            gagal("Server Ollama tidak bisa dinyalakan. Buka aplikasi Ollama secara manual lalu ulangi.")
    print("   OK  Ollama aktif")

    langkah(2, f"Mengunduh model dari https://huggingface.co/{args.repo}")
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import RepositoryNotFoundError, EntryNotFoundError
    MODEL_DIR.mkdir(exist_ok=True)
    try:
        for f in (GGUF_NAME, "Modelfile"):
            hf_hub_download(repo_id=args.repo, filename=f, local_dir=MODEL_DIR)
            print(f"   OK  {f}")
    except RepositoryNotFoundError:
        gagal(f"Repo `{args.repo}` tidak ditemukan atau masih private. Minta pemilik repo mengubahnya ke public.")
    except EntryNotFoundError as e:
        gagal(f"File tidak ada di repo: {e}")

    langkah(3, f"Mendaftarkan model ke Ollama sebagai `{MODEL_NAME}`")
    r = subprocess.run(["ollama", "create", MODEL_NAME, "-f", "Modelfile"], cwd=MODEL_DIR)
    if r.returncode != 0:
        gagal("`ollama create` gagal. Lihat pesan error di atas.")
    print(f"   OK  Model {MODEL_NAME} siap")

    if args.base:
        print(f"   Mengunduh model dasar {BASE_MODEL} (±1 GB)…")
        subprocess.run(["ollama", "pull", BASE_MODEL], check=False)

    langkah(4, "Uji coba")
    contoh = "min paket gw udh 3 hari blm nyampe jg nih, gmn dong"
    t0 = time.time()
    r = requests.post(f"{OLLAMA_URL}/api/generate", timeout=600, json={
        "model": MODEL_NAME, "prompt": contoh, "stream": False})
    if not r.ok:
        gagal(f"Uji coba gagal: {r.text}")
    print(f"   Input : {contoh}")
    print(f"   Output: {r.json()['response'].strip()}")
    print(f"   Waktu : {time.time() - t0:.1f} detik")
    print("\nSelesai. Jalankan aplikasi GUI dengan: python app/app_translator.py")


if __name__ == "__main__":
    main()
