import os, re, threading, webview, fitz, cv2
import tkinter as tk
from tkinter import filedialog
import gradio as gr
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()

GDT_MAP = [
    ("POS", ["⌖", "POS"]), ("Perp", ["⊥", "PERP"]), ("Par", ["∥", "//", "PAR"]),
    ("Ang", ["∠", "ANG"]), ("Flat", ["⏥", "FLAT"]), ("Str", ["⏤", "STR"]),
    ("Cyl", ["⌭", "CYL"]), ("Circ", ["○", "CIRC"]), ("LineProf", ["⌒", "LINEPROF"]),
    ("Prof", ["⌓", "PROF"]), ("Conc", ["◎", "CONC"]), ("Sym", ["⌯", "SYM"]),
    ("TotRun", ["⌰", "TOTRUN"]), ("Runout", ["↗", "RUNOUT"])
]

def fmt(v):
    return "0" if abs(v) < 1e-9 else f"{v:.6f}".rstrip('0').rstrip('.')

def drf_var(m):
    t = re.sub(r'LINEPROF|PROF|PROFILE|PROFİL|ÇİZGİ', '', m.upper())
    return any(h not in ("M", "L") for h in re.sub(r'[^A-Z]', '', t))

def sembol_tani(img, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h = max(10, y2 - y1)
    sx1, sx2 = max(0, x1 - int(h * 1.7)), max(0, x1 - 1)
    if sx2 - sx1 < 6:
        return None
    roi = img[max(0, y1 - 2):min(img.shape[0], y2 + 2), sx1:sx2]
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gri, 195, 255, cv2.THRESH_BINARY_INV)
    ih, iw = bw.shape
    ic = bw[int(ih*0.15):int(ih*0.85), int(iw*0.15):int(iw*0.85)]
    if ic.size == 0 or np.sum(ic > 0) < 4:
        return None
    if cv2.HoughCircles(gri, cv2.HOUGH_GRADIENT, 1.2, 8, param1=50, param2=11, minRadius=int(h*0.15), maxRadius=int(h*0.48)) is not None:
        return "POS"
    yp, dp = np.sum(ic > 0, axis=1), np.sum(ic > 0, axis=0)
    alt = np.max(yp[int(len(yp)*0.6):]) > ic.shape[1] * 0.48
    ust = np.max(yp[:int(len(yp)*0.4)]) > ic.shape[1] * 0.48
    dik = np.max(dp[int(len(dp)*0.3):int(len(dp)*0.7)]) > ic.shape[0] * 0.48
    if alt and not ust and dik:
        return "Perp"
    return "Flat" if (alt and ust) else "Prof"

def kirmizi_mi(img, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    roi = img[max(0, y1-10):min(img.shape[0], y2+10), max(0, x1-10):min(img.shape[1], x2+10)]
    if roi.size == 0:
        return False
    b, g, r = cv2.split(roi)
    kirmizi_piksel = (r.astype(int) - np.maximum(g, b).astype(int)) > 45
    return (np.sum(kirmizi_piksel) / roi.shape[0] / roi.shape[1]) > 0.015

def coz(metin, img, bbox):
    temiz = re.sub(r'^\d+\s*[xX]\s*', '', metin.strip())
    mu = temiz.upper()
    tip = next((k for k, a in GDT_MAP if any(x in mu for x in a)), None)
    if not tip and re.search(r'\b0[.,]\d+\s*[ML]?\s*[A-Z]{1,3}\b', mu):
        tip = sembol_tani(img, bbox) or "Prof"
    if not tip:
        if "Ø" in temiz or "ø" in temiz or "DIA" in mu: tip = "DIA"
        elif re.match(r'^R\s*\d+', mu) or "RAD" in mu: tip = "Rad"
        elif re.match(r'^M\s*\d+', mu) or "THREAD" in mu: tip = "Thread"
        elif re.match(r'^C\s*\d+', mu) or ("X" in mu and "45" in mu) or "CHAMF" in mu: tip = "Chamf"
        elif "°" in temiz or "DEG" in mu: tip = "Angle"
        elif re.search(r'\d+[.,]?\d*', temiz): tip = "DIST"
    if not tip:
        return None, None, None
    if tip in ("Prof", "LineProf"):
        s = re.search(r'(\d+[.,]\d+|\d+)', temiz)
        if s:
            v = float(s.group(1).replace(',', '.'))
            return (tip, fmt(v/2.0), fmt(v/2.0)) if drf_var(temiz) else (tip, fmt(v), "0")
    pm = re.search(r'±\s*(\d+[.,]\d+|\d+)', temiz)
    if pm:
        v = pm.group(1).replace(',', '.')
        return tip, v, v
    cift = re.findall(r'[\+\-]\s*\d+[.,]?\d*', temiz)
    if len(cift) >= 2:
        return tip, fmt(float(cift[0].replace(' ','').replace(',','.'))), fmt(-float(cift[1].replace(' ','').replace(',','.')))
    if len(cift) == 1:
        return tip, fmt(float(cift[0].replace(' ','').replace(',','.'))), "0"
    if tip in [k[0] for k in GDT_MAP]:
        s = re.search(r'(\d+[.,]\d+)', temiz)
        if s:
            v = s.group(1).replace(',', '.')
            return tip, v, v
    return (tip, "0", "0") if tip == "Thread" else (tip, "0.2", "0.2")

def analiz_et(pdf_file):
    if pdf_file is None:
        return "Lütfen önce bir PDF dosyası yükleyin.", ""
    doc = fitz.open(pdf_file.name)
    tum = []
    for sayfa in doc:
        pix = sayfa.get_pixmap(dpi=300)
        img = cv2.cvtColor(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n), cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
        balonlar, ham = [], []
        res, _ = ocr(img)
        for kutu, metin, _ in (res or []):
            xs, ys = [p[0] for p in kutu], [p[1] for p in kutu]
            bb = [min(xs), min(ys), max(xs), max(ys)]
            no = metin.strip().rstrip('.')
            cx, cy = (bb[0]+bb[2])/2, (bb[1]+bb[3])/2
            if re.fullmatch(r'\d{1,3}', no) and kirmizi_mi(img, bb):
                balonlar.append({"no": int(no), "cx": cx, "cy": cy})
            else:
                ham.append({"metin": metin.strip(), "bbox": bb})
        birlesik, kul = [], set()
        for i, a in enumerate(ham):
            if i in kul: continue
            m, (x1, y1, x2, y2) = a["metin"], a["bbox"]
            for j, b in enumerate(ham):
                if i != j and j not in kul:
                    bx1, by1, bx2, by2 = b["bbox"]
                    if abs(bx1-x1) < 190 and abs(by1-y1) < 100 and (re.match(r'^[\+\-±0]', b["metin"].strip()) or re.match(r'^[A-ZML\s]+$', b["metin"].strip())):
                        m += " " + b["metin"]
                        x1, y1, x2, y2 = min(x1,bx1), min(y1,by1), max(x2,bx2), max(y2,by2)
                        kul.add(j)
            birlesik.append({"metin": m, "bbox": (x1,y1,x2,y2), "cx": (x1+x2)/2, "cy": (y1+y2)/2})
        for o in birlesik:
            if not balonlar: continue
            eb = min(balonlar, key=lambda b: ((o["cx"]-b["cx"])**2 + (o["cy"]-b["cy"])**2)**0.5)
            if ((o["cx"]-eb["cx"])**2 + (o["cy"]-eb["cy"])**2)**0.5 < 340:
                tip, u, a = coz(o["metin"], img, o["bbox"])
                if tip:
                    sat = f"{eb['no']}_{tip},{u},{a}"
                    if (eb["no"], sat) not in tum: tum.append((eb["no"], sat))
    tum.sort(key=lambda x: x[0])
    satirlar = [x[1] for x in tum]
    if not satirlar:
        return "Eşleşme bulunamadı.", "⚠️ Kırmızı balon veya ölçü eşleşmesi tespit edilemedi."
    return "\n".join(satirlar), f"✅ Toplam {len(satirlar)} satır hazır. Kaydetmek için 'CSV Dosyasını İndir' butonuna basın."

def csv_farkli_kaydet(csv_metni):
    if not csv_metni or "Eşleşme" in csv_metni or "Lütfen" in csv_metni:
        return "⚠️ Kaydedilecek geçerli bir CSV verisi yok."
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    yol = filedialog.asksaveasfilename(
        title="HBT CMM Export CSV - Nereye Kaydedilsin?",
        defaultextension=".csv",
        initialfile="HBT_CMM_Export.csv",
        filetypes=[("CSV Dosyası", "*.csv"), ("Tüm Dosyalar", "*.*")]
    )
    root.destroy()
    if not yol:
        return "❌ Kaydetme işlemi iptal edildi."
    with open(yol, "w", encoding="utf-8") as f:
        f.write(csv_metni.strip() + "\n")
    return f"✅ Başarıyla Kaydedildi:\n{yol}"

with gr.Blocks(title="HBT CMM Export CSV") as demo:
    gr.Markdown("# 🛠️ HBT CMM Export CSV")
    with gr.Row():
        with gr.Column():
            inp = gr.File(label="Teknik Resim PDF'i Yükle", file_types=[".pdf"])
            btn_analiz = gr.Button("🔍 Analiz Et", variant="primary")
        with gr.Column():
            out_txt = gr.Textbox(label="CSV Çıktı Önizleme (Düzenlenebilir PC-DMIS Formatı)", lines=13, interactive=True)
            btn_indir = gr.Button("💾 CSV Dosyasını İndir (Nereye Kaydedilsin?)", variant="secondary")
            out_msg = gr.Textbox(label="Durum", lines=2)
    btn_analiz.click(fn=analiz_et, inputs=[inp], outputs=[out_txt, out_msg])
    btn_indir.click(fn=csv_farkli_kaydet, inputs=[out_txt], outputs=[out_msg])

if __name__ == '__main__':
    threading.Thread(target=lambda: demo.launch(inbrowser=False, share=False, server_port=7860), daemon=True).start()
    webview.create_window("HBT CMM Export CSV", "http://127.0.0.1:7860", width=1100, height=750)
    webview.start()
