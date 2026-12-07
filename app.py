import os
import sys

# --windowed ビルド時に stdout / stderr が None になってAI処理が落ちるのを防ぐ
if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")

# NVIDIA CUDA / cuDNN の DLL パスを自動登録
def register_nvidia_dlls():
    base_dirs = []
    if hasattr(sys, '_MEIPASS'):
        base_dirs.extend([
            sys._MEIPASS,
            os.path.join(sys._MEIPASS, "nvidia", "cublas", "bin"),
            os.path.join(sys._MEIPASS, "nvidia", "cudnn", "bin"),
            os.path.join(sys._MEIPASS, "nvidia", "cuda_nvrtc", "bin"),
        ])
    else:
        site_packages = os.path.join(sys.prefix, "Lib", "site-packages")
        base_dirs.extend([
            os.path.join(site_packages, "nvidia", "cublas", "bin"),
            os.path.join(site_packages, "nvidia", "cudnn", "bin"),
            os.path.join(site_packages, "nvidia", "cuda_nvrtc", "bin"),
        ])
    for d in base_dirs:
        if os.path.isdir(d):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(d)

register_nvidia_dlls()

import re
import math
import time
import threading
import queue
import logging
from collections import deque
import tkinter as tk
from tkinter import ttk, colorchooser, messagebox
import numpy as np
import sounddevice as sd
from flask import Flask, jsonify, send_file
from faster_whisper import WhisperModel

def resource_path(relative_path):
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)

SAMPLE_RATE = 16000
CHUNK_DURATION = 0.1          # 0.1秒ごとに音量判定
PRE_ROLL_CHUNKS = 3           # 喋り出しの0.3秒前から遡って録音（頭切れ防止）
SILENCE_END_SEC = 0.55        # 0.55秒無音が続いたら1文の終わりと判定
SOFT_MAX_SPEECH_SEC = 2.5     # 2.5秒以上喋っていたら短い息継ぎ(0.25秒)で即確定
SOFT_SILENCE_SEC = 0.25       # 長文時の息継ぎ区切り時間
HARD_MAX_SPEECH_SEC = 4.0     # 息継ぎなしでも最大4.0秒で強制分割してリアルタイム表示
MIN_SPEECH_SEC = 0.4          # 0.4秒未満の単発ノイズは無視
CLEAR_TIMEOUT = 6.0           # 字幕を消すまでの秒数
MODEL_SIZE = "large-v3"
SERVER_URL = "http://127.0.0.1:8765"

# USBマイクでも0と100に張り付かないワイド対数レンジ
MIN_RMS = 0.0001
MAX_RMS = 0.50

def level_to_rms(level: int) -> float:
    clamped = max(0, min(100, level))
    return MIN_RMS * ((MAX_RMS / MIN_RMS) ** (clamped / 100.0))

def rms_to_level(rms: float) -> int:
    if rms <= MIN_RMS:
        return 0
    if rms >= MAX_RMS:
        return 100
    val = 100.0 * math.log(rms / MIN_RMS) / math.log(MAX_RMS / MIN_RMS)
    return int(round(val))

# 無音・吐息時にWhisperが勝手に出力する定型フレーズを除外
HALLUCINATION_BLACKLIST = {
    "thank you.", "thank you", "thank you for watching.", "thank you for watching",
    "thanks for watching.", "thanks for watching", "please subscribe.",
    "subtitles by", "amara.org", "you", "you.", "bye.", "bye-bye.", "bye",
    "i'm sorry.", "okay.", "oh.", "ah.", "so.", "yeah.", "yes.", "no.",
    "hmm.", "hm.", "uh.", "um."
}

audio_queue = queue.Queue()
translate_queue = queue.Queue(maxsize=3)
current_subtitle = ""
last_update_time = 0
subtitle_settings = {
    "fontSize": 40,
    "color": "#FFFFFF",
    "cutoff_level": 35
}

app = Flask(__name__)
logging.getLogger('werkzeug').setLevel(logging.ERROR)

@app.route("/")
def index():
    return send_file(resource_path("subtitle.html"))

@app.route("/api/text")
def get_text():
    global current_subtitle
    if current_subtitle and (time.time() - last_update_time > CLEAR_TIMEOUT):
        current_subtitle = ""
    return jsonify({
        "text": current_subtitle,
        "fontSize": subtitle_settings["fontSize"],
        "color": subtitle_settings["color"]
    })


def clean_repeated_text(text: str) -> str:
    # 同じフレーズが3回以上繰り返された場合に1回へ圧縮する
    cleaned = re.sub(r'(\b.+?\b)(?:[,\s.!?\-]+\1){2,}', r'\1', text.strip(), flags=re.IGNORECASE)
    return cleaned.strip()


def is_hallucination(text: str) -> bool:
    cleaned = text.strip().lower()
    if not cleaned:
        return True
    if cleaned in HALLUCINATION_BLACKLIST:
        return True
    for bad in [
        "thank you for watching",
        "thanks for watching",
        "subtitles by",
        "subscribe to my channel"
    ]:
        if bad in cleaned:
            return True
    return False


class TranslatorGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("OBS リアルタイム英語翻訳 v2.4")
        self.root.geometry("470x570")
        self.root.resizable(False, False)

        self.model = None
        self.stream = None
        self.is_translating = False
        self.current_mic_level = 0
        self.mic_list = self.get_input_devices()

        self.build_ui()
        self.update_meter_loop()

        self.start_mic_monitor()
        threading.Thread(target=self.audio_worker, daemon=True).start()
        threading.Thread(target=self.translate_worker, daemon=True).start()
        threading.Thread(target=self.run_flask, daemon=True).start()
        threading.Thread(target=self.init_model, daemon=True).start()

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def get_input_devices(self):
        devices = []
        default_hostapi = sd.default.hostapi
        for idx, dev in enumerate(sd.query_devices()):
            if dev["max_input_channels"] > 0 and dev["hostapi"] == default_hostapi:
                devices.append((idx, dev["name"]))
        return devices

    def build_ui(self):
        pad = {"padx": 15, "pady": 6}

        # 1. ステータス表示
        status_frame = ttk.LabelFrame(self.root, text="ステータス")
        status_frame.pack(fill="x", **pad)
        self.status_var = tk.StringVar(value="AIモデルを読み込み中...（数秒〜数分かかります）")
        ttk.Label(status_frame, textvariable=self.status_var, foreground="#0055aa").pack(anchor="w", padx=10, pady=6)

        # 2. マイク選択 & 音量メーター・ノイズカット調整
        mic_frame = ttk.LabelFrame(self.root, text="マイク・ノイズカット設定")
        mic_frame.pack(fill="x", **pad)

        mic_names = [f"[{idx}] {name}" for idx, name in self.mic_list]
        self.mic_combo = ttk.Combobox(mic_frame, values=mic_names, state="readonly", width=54)
        if mic_names:
            self.mic_combo.current(0)
        self.mic_combo.pack(padx=10, pady=6)
        self.mic_combo.bind("<<ComboboxSelected>>", self.on_mic_change)

        meter_row = ttk.Frame(mic_frame)
        meter_row.pack(fill="x", padx=10, pady=(4, 2))
        ttk.Label(meter_row, text="現在のマイク音量:").pack(side="left")
        self.meter_val_label = ttk.Label(meter_row, text="0", width=4, anchor="e")
        self.meter_val_label.pack(side="right")
        self.meter_bar = ttk.Progressbar(meter_row, orient="horizontal", maximum=100, mode="determinate")
        self.meter_bar.pack(side="left", fill="x", expand=True, padx=8)

        sens_row = ttk.Frame(mic_frame)
        sens_row.pack(fill="x", padx=10, pady=(2, 4))
        ttk.Label(sens_row, text="ノイズカット基準:").pack(side="left")
        self.sens_var = tk.IntVar(value=35)
        self.sens_label = ttk.Label(sens_row, text="35", width=4, anchor="e")
        self.sens_label.pack(side="right")
        sens_scale = ttk.Scale(
            sens_row, from_=0, to=100, variable=self.sens_var,
            command=self.on_sens_change
        )
        sens_scale.pack(side="left", fill="x", expand=True, padx=8)

        ttk.Label(
            mic_frame,
            text="※黙っている時の「現在のマイク音量」より +5〜10 上に「基準」を合わせてください",
            foreground="#555555",
            font=("Meiryo", 8)
        ).pack(anchor="w", padx=10, pady=(0, 6))

        self.toggle_btn = ttk.Button(mic_frame, text="翻訳を開始", command=self.toggle_translation, state="disabled")
        self.toggle_btn.pack(pady=(2, 8))

        # 3. 字幕デザイン設定
        style_frame = ttk.LabelFrame(self.root, text="字幕デザイン（OBSにリアルタイム反映）")
        style_frame.pack(fill="x", **pad)

        size_row = ttk.Frame(style_frame)
        size_row.pack(fill="x", padx=10, pady=4)
        ttk.Label(size_row, text="文字サイズ:").pack(side="left")
        self.size_var = tk.IntVar(value=40)
        self.size_label = ttk.Label(size_row, text="40 px", width=6)
        self.size_label.pack(side="right")
        size_scale = ttk.Scale(
            size_row, from_=20, to=80, variable=self.size_var,
            command=self.on_size_change
        )
        size_scale.pack(side="left", fill="x", expand=True, padx=8)

        color_row = ttk.Frame(style_frame)
        color_row.pack(fill="x", padx=10, pady=6)
        ttk.Label(color_row, text="文字色:").pack(side="left")
        self.color_preview = tk.Label(color_row, bg="#FFFFFF", width=4, relief="solid", borderwidth=1)
        self.color_preview.pack(side="left", padx=8)
        ttk.Button(color_row, text="色を変更", command=self.choose_color).pack(side="left")
        ttk.Button(color_row, text="テスト字幕を表示", command=self.show_test_subtitle).pack(side="right")

        # 4. OBS設定URL
        obs_frame = ttk.LabelFrame(self.root, text="OBS ブラウザソース用URL")
        obs_frame.pack(fill="x", **pad)
        url_row = ttk.Frame(obs_frame)
        url_row.pack(fill="x", padx=10, pady=6)
        url_entry = ttk.Entry(url_row)
        url_entry.insert(0, SERVER_URL)
        url_entry.configure(state="readonly")
        url_entry.pack(side="left", fill="x", expand=True)
        ttk.Button(url_row, text="URLをコピー", command=self.copy_url).pack(side="right", padx=(6, 0))

        # 5. 翻訳ログ表示
        log_frame = ttk.LabelFrame(self.root, text="最新の翻訳結果")
        log_frame.pack(fill="both", expand=True, **pad)
        self.log_var = tk.StringVar(value="（ここに英語の翻訳結果が表示されます）")
        ttk.Label(log_frame, textvariable=self.log_var, wraplength=420).pack(anchor="w", padx=10, pady=6)

    def update_meter_loop(self):
        self.meter_bar["value"] = self.current_mic_level
        self.meter_val_label.configure(text=str(self.current_mic_level))
        self.root.after(50, self.update_meter_loop)

    def run_flask(self):
        app.run(host="127.0.0.1", port=8765, threaded=True)

    def init_model(self):
        try:
            self.model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")
            mode_text = "準備完了（GPU 超低遅延モード）"
        except Exception:
            self.model = WhisperModel("medium", device="cpu", compute_type="int8")
            mode_text = "準備完了（CPU 互換モード）"

        self.root.after(0, lambda: self.on_model_ready(mode_text))

    def on_model_ready(self, mode_text):
        self.status_var.set(mode_text)
        self.toggle_btn.configure(state="normal")

    def toggle_translation(self):
        if self.is_translating:
            self.is_translating = False
            while not translate_queue.empty():
                try:
                    translate_queue.get_nowait()
                except queue.Empty:
                    break
            self.toggle_btn.configure(text="翻訳を開始")
            self.status_var.set("停止中（マイク音量モニターのみ稼働中）")
        else:
            self.is_translating = True
            self.toggle_btn.configure(text="翻訳を停止")
            self.status_var.set("待機中（音声入力待ち...）")

    def on_mic_change(self, event=None):
        self.stop_mic_monitor()
        self.start_mic_monitor()

    def start_mic_monitor(self):
        if not self.mic_list:
            return
        selected_idx = self.mic_combo.current()
        device_id = self.mic_list[selected_idx][0]

        while not audio_queue.empty():
            try:
                audio_queue.get_nowait()
            except queue.Empty:
                break

        try:
            self.stream = sd.InputStream(
                device=device_id,
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=int(SAMPLE_RATE * CHUNK_DURATION),
                callback=self.audio_callback
            )
            self.stream.start()
        except Exception as e:
            self.current_mic_level = 0
            messagebox.showerror("マイクエラー", f"選択したマイクを開けませんでした:\n{e}")

    def stop_mic_monitor(self):
        self.current_mic_level = 0
        if self.stream:
            try:
                self.stream.stop()
                self.stream.close()
            except Exception:
                pass
            self.stream = None

    def audio_callback(self, indata, frames, time_info, status):
        audio_queue.put(indata.copy().flatten())

    def audio_worker(self):
        pre_roll = deque(maxlen=PRE_ROLL_CHUNKS)
        speech_chunks = []
        is_speaking = False
        silence_sec = 0.0

        while True:
            chunk = audio_queue.get()
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            self.current_mic_level = rms_to_level(rms)

            if not self.is_translating:
                pre_roll.clear()
                speech_chunks.clear()
                is_speaking = False
                silence_sec = 0.0
                continue

            threshold_rms = level_to_rms(subtitle_settings["cutoff_level"])

            if rms >= threshold_rms:
                if not is_speaking:
                    self.root.after(0, lambda: self.status_var.set("音声を検知中..."))
                    is_speaking = True
                    speech_chunks.extend(pre_roll)
                    pre_roll.clear()
                silence_sec = 0.0
                speech_chunks.append(chunk)
            else:
                if is_speaking:
                    speech_chunks.append(chunk)
                    silence_sec += CHUNK_DURATION
                else:
                    pre_roll.append(chunk)

            active_sec = len(speech_chunks) * CHUNK_DURATION

            # 1) 通常の無音終了 / 2) 長文の短い息継ぎ早切り / 3) 4秒上限での強制分割
            should_flush = (
                silence_sec >= SILENCE_END_SEC
                or (active_sec >= SOFT_MAX_SPEECH_SEC and silence_sec >= SOFT_SILENCE_SEC)
                or active_sec >= HARD_MAX_SPEECH_SEC
            )

            if is_speaking and should_flush:
                if active_sec >= (MIN_SPEECH_SEC + PRE_ROLL_CHUNKS * CHUNK_DURATION):
                    audio_data = np.concatenate(speech_chunks)
                    if translate_queue.full():
                        try:
                            translate_queue.get_nowait()
                        except queue.Empty:
                            pass
                    translate_queue.put_nowait(audio_data)

                speech_chunks.clear()
                is_speaking = False
                silence_sec = 0.0
                if self.is_translating:
                    self.root.after(0, lambda: self.status_var.set("待機中（音声入力待ち...）"))

    def translate_worker(self):
        while True:
            audio_data = translate_queue.get()
            if not self.is_translating:
                continue
            self.root.after(0, lambda: self.status_var.set("英語へ翻訳中..."))
            self.process_audio(audio_data)
            if self.is_translating and translate_queue.empty():
                self.root.after(0, lambda: self.status_var.set("待機中（音声入力待ち...）"))

    def process_audio(self, audio_data):
        global current_subtitle, last_update_time
        try:
            segments, _ = self.model.transcribe(
                audio_data,
                language="ja",
                task="translate",
                beam_size=1,
                best_of=1,
                temperature=0.0,
                condition_on_previous_text=False,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                compression_ratio_threshold=1.8,
                no_speech_threshold=0.5,
                vad_filter=True,
                vad_parameters=dict(threshold=0.2, min_silence_duration_ms=250, speech_pad_ms=150)
            )
            raw_text = " ".join([seg.text.strip() for seg in segments]).strip()
            text = clean_repeated_text(raw_text)
            if text and not is_hallucination(text) and self.is_translating:
                current_subtitle = text
                last_update_time = time.time()
                self.root.after(0, lambda t=text: self.log_var.set(t))
        except Exception as e:
            self.root.after(0, lambda err=str(e): self.log_var.set(f"[翻訳エラー] {err}"))

    def on_sens_change(self, val):
        lvl = int(round(float(val)))
        subtitle_settings["cutoff_level"] = lvl
        self.sens_label.configure(text=str(lvl))

    def on_size_change(self, val):
        size = int(float(val))
        subtitle_settings["fontSize"] = size
        self.size_label.configure(text=f"{size} px")

    def choose_color(self):
        color = colorchooser.askcolor(initialcolor=subtitle_settings["color"], title="字幕の文字色を選択")[1]
        if color:
            subtitle_settings["color"] = color
            self.color_preview.configure(bg=color)

    def show_test_subtitle(self):
        global current_subtitle, last_update_time
        current_subtitle = "Test Subtitle: Hello, this is a sample translation!"
        last_update_time = time.time()
        self.log_var.set(current_subtitle)

    def copy_url(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(SERVER_URL)
        messagebox.showinfo("コピー完了", f"OBSのブラウザソース用URLをコピーしました:\n{SERVER_URL}")

    def on_close(self):
        self.is_translating = False
        self.stop_mic_monitor()
        os._exit(0)


if __name__ == "__main__":
    root = tk.Tk()
    app_gui = TranslatorGUI(root)
    root.mainloop()
