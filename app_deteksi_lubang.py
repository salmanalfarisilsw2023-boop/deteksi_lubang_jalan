import tkinter as tk
from tkinter import filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO
import os
import csv
from datetime import datetime

# ==========================================
# 1. INISIALISASI MODEL YOLOv8n
# ==========================================
MODEL_PATH = "best_pothole.pt"

if not os.path.exists(MODEL_PATH):
    print(f"PERINGATAN: File '{MODEL_PATH}' belum ada di folder projek akhir!")

model = YOLO(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


# ==============================================
# 2. FUNGSI ANALISIS PCD KONVENSIONAL (OPENCV)
# ==============================================
def analisis_keparahan_pcd(crop_img, total_frame_area):
    if crop_img.size == 0:
        return 0, 0.0, "Tidak Valid", (255, 255, 255), None

    # Grayscale -> Gaussian Blur -> Otsu Thresholding -> Morfologi Closing
    gray = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    kernel = np.ones((5, 5), np.uint8)
    morph = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    pothole_pixels = cv2.countNonZero(morph)
    area_ratio = (pothole_pixels / total_frame_area) * 100

    if area_ratio < 0.8:
        severity = "RINGAN"
        color = (0, 255, 255)    # Kuning
    elif area_ratio < 2.5:
        severity = "SEDANG"
        color = (0, 165, 255)    # Oranye
    else:
        severity = "PARAH"
        color = (0, 0, 255)      # Merah

    return pothole_pixels, area_ratio, severity, color, morph


# ==========================================
# 3. APLIKASI GUI TKINTER (KHUSUS VIDEO)
# ==========================================
class PotholeVideoApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistem Deteksi Lubang Jalan pada Video (YOLOv8n + OpenCV)")
        self.root.geometry("1100x670")
        self.root.configure(bg="#1e1e2e")

        self.cap = None
        self.video_path = None
        self.is_playing = False
        self.is_finished = False

        # Menyimpan detail per ID:
        # {tid: {"severity": str, "max_pixels": int, "max_ratio": float, "timestamp": str}}
        self.pothole_records = {}
        self.severity_rank = {"RINGAN": 1, "SEDANG": 2, "PARAH": 3}

        # --- Header ---
        header = tk.Label(
            root,
            text="DETEKSI & KLASIFIKASI KEPARAHAN LUBANG JALAN PADA VIDEO",
            font=("Segoe UI", 14, "bold"),
            bg="#181825",
            fg="#cdd6f4",
            pady=12
        )
        header.pack(fill=tk.X)

        # --- Tombol Kontrol Video ---
        btn_frame = tk.Frame(root, bg="#1e1e2e", pady=10)
        btn_frame.pack()

        tk.Button(
            btn_frame, text="Pilih Video", command=self.pilih_video,
            font=("Segoe UI", 10, "bold"), bg="#a6e3a1", fg="#11111b",
            width=14, padx=5, pady=5
        ).grid(row=0, column=0, padx=6)

        tk.Button(
            btn_frame, text="Play / Lanjutkan", command=self.play_video,
            font=("Segoe UI", 10, "bold"), bg="#89b4fa", fg="#11111b",
            width=15, padx=5, pady=5
        ).grid(row=0, column=1, padx=6)

        tk.Button(
            btn_frame, text="Pause / Stop", command=self.pause_video,
            font=("Segoe UI", 10, "bold"), bg="#f38ba8", fg="#11111b",
            width=14, padx=5, pady=5
        ).grid(row=0, column=2, padx=6)

        tk.Button(
            btn_frame, text="Lihat Ringkasan", command=self.tampilkan_ringkasan,
            font=("Segoe UI", 10, "bold"), bg="#f9e2af", fg="#11111b",
            width=14, padx=5, pady=5
        ).grid(row=0, column=3, padx=6)

        tk.Button(
            btn_frame, text="Download Laporan", command=self.simpan_laporan,
            font=("Segoe UI", 10, "bold"), bg="#cba6f7", fg="#11111b",
            width=16, padx=5, pady=5
        ).grid(row=0, column=4, padx=6)

        # --- Panel Tampilan Video & Segmentasi OpenCV ---
        display_frame = tk.Frame(root, bg="#1e1e2e")
        display_frame.pack(pady=5, expand=True)

        # Layar Kiri: Hasil Deteksi Utama
        left_box = tk.Frame(display_frame, bg="#313244", bd=2, relief=tk.GROOVE)
        left_box.grid(row=0, column=0, padx=10)
        tk.Label(left_box, text="Visualisasi Deteksi Video (YOLOv8n + OpenCV)",
                 bg="#313244", fg="#ffffff", font=("Segoe UI", 10, "bold")).pack(pady=4)
        self.lbl_main = tk.Label(left_box, bg="#11111b", width=640, height=400)
        self.lbl_main.pack(padx=5, pady=5)

        # Layar Kanan: Segmentasi Morfologi/Thresholding OpenCV
        right_box = tk.Frame(display_frame, bg="#313244", bd=2, relief=tk.GROOVE)
        right_box.grid(row=0, column=1, padx=10)
        tk.Label(right_box, text="Segmentasi Lubang (Otsu + Morfologi)",
                 bg="#313244", fg="#ffffff", font=("Segoe UI", 10, "bold")).pack(pady=4)
        self.lbl_mask = tk.Label(right_box, bg="#11111b", width=340, height=400)
        self.lbl_mask.pack(padx=5, pady=5)

        # --- Status Bar Bawah ---
        self.lbl_status = tk.Label(
            root,
            text="Status: Siap. Silakan klik 'Pilih Video' untuk memulai deteksi.",
            font=("Segoe UI", 11, "bold"),
            bg="#181825",
            fg="#f9e2af",
            pady=10
        )
        self.lbl_status.pack(fill=tk.X, side=tk.BOTTOM)

        self.tampilkan_placeholder()

    def tampilkan_placeholder(self):
        blank_main = np.zeros((400, 640, 3), dtype=np.uint8)
        blank_mask = np.zeros((400, 340, 3), dtype=np.uint8)
        self.update_panel(blank_main, self.lbl_main, (640, 400))
        self.update_panel(blank_mask, self.lbl_mask, (340, 400))

    def update_panel(self, img_bgr, label_widget, size):
        img_resized = cv2.resize(img_bgr, size)
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_tk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
        label_widget.configure(image=img_tk)
        label_widget.image = img_tk

    def format_waktu_video(self):
        if self.cap is None:
            return "00:00"
        msec = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        detik_total = int(msec // 1000)
        menit = detik_total // 60
        detik = detik_total % 60
        return f"{menit:02d}:{detik:02d}"

    def hitung_statistik(self):
        ringan = sum(1 for d in self.pothole_records.values() if d["severity"] == "RINGAN")
        sedang = sum(1 for d in self.pothole_records.values() if d["severity"] == "SEDANG")
        parah = sum(1 for d in self.pothole_records.values() if d["severity"] == "PARAH")
        total = len(self.pothole_records)

        if total == 0:
            kesimpulan = "Tidak Terdeteksi Kerusakan"
        else:
            persen_parah = (parah / total) * 100
            if parah >= 3 or persen_parah >= 40:
                kesimpulan = "RUSAK BERAT (Perlu Perbaikan Segera)"
            elif sedang >= 2 or parah >= 1:
                kesimpulan = "RUSAK SEDANG (Perlu Pemeliharaan)"
            else:
                kesimpulan = "RUSAK RINGAN (Masih Layak Dilalui)"

        return total, ringan, sedang, parah, kesimpulan

    def proses_frame(self, frame):
        h, w, _ = frame.shape
        total_area = h * w
        mask_canvas = np.zeros((h, w), dtype=np.uint8)
        bahaya = False
        waktu_sekarang = self.format_waktu_video()

        batas_bawah_roi = int(h * 0.82)
        results = model.track(frame, persist=True, conf=0.60, verbose=False)

        cv2.line(frame, (0, batas_bawah_roi), (w, batas_bawah_roi), (255, 255, 0), 2)
        cv2.putText(frame, "Batas ROI (Abaikan Area Kendaraan)", (10, batas_bawah_roi - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)

        if results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = (
                results[0].boxes.id.int().cpu().tolist()
                if results[0].boxes.id is not None
                else list(range(1, len(boxes) + 1))
            )

            for box, tid in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                if y2 > batas_bawah_roi:
                    continue

                roi = frame[y1:y2, x1:x2]
                luas_px, rasio_area, status, warna, morph_roi = analisis_keparahan_pcd(roi, total_area)

                if morph_roi is not None:
                    mask_canvas[y1:y2, x1:x2] = morph_roi

                # Simpan/perbarui data keparahan tertinggi dan luas piksel maksimum untuk tiap ID
                if status in self.severity_rank:
                    if tid not in self.pothole_records:
                        self.pothole_records[tid] = {
                            "severity": status,
                            "max_pixels": luas_px,
                            "max_ratio": rasio_area,
                            "timestamp": waktu_sekarang
                        }
                    else:
                        rec = self.pothole_records[tid]
                        if self.severity_rank[status] > self.severity_rank[rec["severity"]]:
                            rec["severity"] = status
                        if luas_px > rec["max_pixels"]:
                            rec["max_pixels"] = luas_px
                            rec["max_ratio"] = rasio_area

                if status == "PARAH":
                    bahaya = True

                cv2.rectangle(frame, (x1, y1), (x2, y2), warna, 2)
                label = f"ID:{tid} | {status} ({luas_px} px)"
                cv2.putText(frame, label, (x1, max(22, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, warna, 2)

        mask_bgr = cv2.cvtColor(mask_canvas, cv2.COLOR_GRAY2BGR)
        total, ringan, sedang, parah, _ = self.hitung_statistik()
        info = (
            f"Total: {total} | Ringan: {ringan} | Sedang: {sedang} | Parah: {parah} "
            f"| Status: {'BAHAYA' if bahaya else 'Terkendali'}"
        )

        return frame, mask_bgr, info

    def pilih_video(self):
        if model is None:
            messagebox.showerror("Model Hilang", f"File '{MODEL_PATH}' tidak ditemukan di dalam folder projek akhir!")
            return

        path = filedialog.askopenfilename(filetypes=[("Video Files", "*.mp4 *.avi *.mov *.mkv")])
        if not path:
            return

        self.video_path = path
        self.mulai_ulang_video()

    def mulai_ulang_video(self):
        self.is_playing = False
        if self.cap is not None:
            self.cap.release()

        self.pothole_records.clear()
        self.is_finished = False
        self.cap = cv2.VideoCapture(self.video_path)

        if model is not None and hasattr(model, "predictor") and model.predictor is not None:
            model.predictor.trackers = []

        self.is_playing = True
        self.loop_video()

    def play_video(self):
        if self.video_path is None:
            messagebox.showwarning("Belum Ada Video", "Silakan klik 'Pilih Video' terlebih dahulu.")
            return

        if self.is_playing:
            return

        if self.is_finished or self.cap is None or not self.cap.isOpened():
            self.mulai_ulang_video()
        else:
            self.is_playing = True
            self.loop_video()

    def pause_video(self):
        if not self.is_playing:
            return
        self.is_playing = False
        total, ringan, sedang, parah, _ = self.hitung_statistik()
        self.lbl_status.config(
            text=f"Dijeda (Klik 'Play / Lanjutkan' untuk meneruskan) | Total: {total} (Ringan: {ringan}, Sedang: {sedang}, Parah: {parah})"
        )

    def tampilkan_ringkasan(self, tawarkan_simpan=False):
        total, ringan, sedang, parah, kesimpulan = self.hitung_statistik()
        if total == 0:
            messagebox.showinfo("Laporan Ringkasan", "Belum ada lubang jalan yang terdeteksi.")
            return

        persen_parah = (parah / total) * 100
        pesan = (
            f"=== HASIL ANALISIS KERUSAKAN JALAN ===\n\n"
            f"Total Lubang Unik Terdeteksi : {total} lubang\n"
            f"• Tingkat RINGAN             : {ringan} lubang ({(ringan/total)*100:.1f}%)\n"
            f"• Tingkat SEDANG             : {sedang} lubang ({(sedang/total)*100:.1f}%)\n"
            f"• Tingkat PARAH              : {parah} lubang ({persen_parah:.1f}%)\n\n"
            f"Kesimpulan Kondisi Jalan     :\n{kesimpulan}"
        )

        if tawarkan_simpan:
            simpan = messagebox.askyesno(
                "Video Selesai - Download Laporan?",
                pesan + "\n\nApakah Anda ingin menyimpan/mendownload laporan hasil deteksi ini sekarang?"
            )
            if simpan:
                self.simpan_laporan()
        else:
            messagebox.showinfo("Laporan Ringkasan Kerusakan Jalan", pesan)

    def simpan_laporan(self):
        if not self.pothole_records:
            messagebox.showwarning("Data Kosong", "Belum ada data deteksi lubang jalan untuk disimpan.")
            return

        nama_video = os.path.splitext(os.path.basename(self.video_path))[0] if self.video_path else "video"
        waktu_cetak = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_filename = f"Laporan_Lubang_{nama_video}_{waktu_cetak}.csv"

        save_path = filedialog.asksaveasfilename(
            title="Simpan Laporan Kerusakan Jalan",
            initialfile=default_filename,
            defaultextension=".csv",
            filetypes=[
                ("CSV / Excel (*.csv)", "*.csv"),
                ("Laporan Teks (*.txt)", "*.txt")
            ]
        )

        if not save_path:
            return

        total, ringan, sedang, parah, kesimpulan = self.hitung_statistik()
        nama_file_video = os.path.basename(self.video_path) if self.video_path else "-"
        tanggal_analisis = datetime.now().strftime("%d-%m-%Y %H:%M:%S")

        try:
            if save_path.lower().endswith(".txt"):
                with open(save_path, mode="w", encoding="utf-8") as f:
                    f.write("====================================================\n")
                    f.write("      LAPORAN DETEKSI & KEPARAHAN LUBANG JALAN      \n")
                    f.write("====================================================\n")
                    f.write(f"File Video        : {nama_file_video}\n")
                    f.write(f"Tanggal Analisis  : {tanggal_analisis}\n\n")
                    f.write("--- RINGKASAN KERUSAKAN ---\n")
                    f.write(f"Total Lubang Unik : {total} lubang\n")
                    f.write(f"- RINGAN          : {ringan} lubang ({(ringan/total)*100:.1f}%)\n")
                    f.write(f"- SEDANG          : {sedang} lubang ({(sedang/total)*100:.1f}%)\n")
                    f.write(f"- PARAH           : {parah} lubang ({(parah/total)*100:.1f}%)\n")
                    f.write(f"Kesimpulan Kondisi: {kesimpulan}\n\n")
                    f.write("--- RINCIAN PER LUBANG TERDETEKSI ---\n")
                    f.write(f"{'ID':<6} | {'Waktu':<8} | {'Keparahan':<10} | {'Luas Maks (px)':<15} | {'Rasio Area (%)'}\n")
                    f.write("-" * 60 + "\n")
                    for tid, data in sorted(self.pothole_records.items()):
                        f.write(
                            f"{tid:<6} | {data['timestamp']:<8} | {data['severity']:<10} | "
                            f"{data['max_pixels']:<15} | {data['max_ratio']:.2f}%\n"
                        )
            else:
                # Format CSV (menggunakan titik koma ';' agar otomatis rapi menjadi kolom di Excel Indonesia)
                with open(save_path, mode="w", newline="", encoding="utf-8-sig") as f:
                    writer = csv.writer(f, delimiter=";")
                    writer.writerow(["LAPORAN DETEKSI & KEPARAHAN LUBANG JALAN"])
                    writer.writerow(["File Video", nama_file_video])
                    writer.writerow(["Tanggal Analisis", tanggal_analisis])
                    writer.writerow([])
                    writer.writerow(["RINGKASAN KERUSAKAN"])
                    writer.writerow(["Total Lubang Unik", total])
                    writer.writerow(["Jumlah Ringan", ringan, f"{(ringan/total)*100:.1f}%"])
                    writer.writerow(["Jumlah Sedang", sedang, f"{(sedang/total)*100:.1f}%"])
                    writer.writerow(["Jumlah Parah", parah, f"{(parah/total)*100:.1f}%"])
                    writer.writerow(["Kesimpulan Kondisi", kesimpulan])
                    writer.writerow([])
                    writer.writerow(["RINCIAN DETEKSI PER LUBANG"])
                    writer.writerow(["ID Lubang", "Waktu Muncul (Menit:Detik)", "Tingkat Keparahan", "Luas Piksel Maksimum (px)", "Rasio Area Frame (%)"])
                    for tid, data in sorted(self.pothole_records.items()):
                        writer.writerow([
                            tid,
                            data["timestamp"],
                            data["severity"],
                            data["max_pixels"],
                            f"{data['max_ratio']:.2f}"
                        ])

            messagebox.showinfo("Berhasil Disimpan", f"Laporan berhasil diunduh ke:\n{save_path}")

        except Exception as e:
            messagebox.showerror("Gagal Menyimpan", f"Terjadi kesalahan saat menyimpan laporan:\n{e}")

    def loop_video(self):
        if not self.is_playing or self.cap is None:
            return

        ret, frame = self.cap.read()
        if not ret:
            self.is_playing = False
            self.is_finished = True
            total, ringan, sedang, parah, _ = self.hitung_statistik()
            self.lbl_status.config(
                text=f"Selesai! Total: {total} | Ringan: {ringan} | Sedang: {sedang} | Parah: {parah}"
            )
            self.tampilkan_ringkasan(tawarkan_simpan=True)
            return

        hasil_frame, hasil_mask, info = self.proses_frame(frame)
        self.update_panel(hasil_frame, self.lbl_main, (640, 400))
        self.update_panel(hasil_mask, self.lbl_mask, (340, 400))
        self.lbl_status.config(text=info)

        self.root.after(15, self.loop_video)


if __name__ == "__main__":
    root = tk.Tk()
    app = PotholeVideoApp(root)
    root.mainloop()