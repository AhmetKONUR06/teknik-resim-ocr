import os, re, threading, webview, fitz, cv2
import tkinter as tk
from tkinter import filedialog
import gradio as gr
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()

def fmt(v):
    return "0" if abs(v) < 1e-9 else f"{v:.6f}".rstrip('0').rstrip('.')

def drf_var(m):
    t = re.sub(r'LINEPROF|PROF|PROFILE|PROFİL|ÇİZGİ', '', m.upper())
    return any(h not in ("M", "L", "O") for h in re.sub(r'[^A-Z]', '', t))

def kirmizi_balonlari_bul(img):
    b, g, r = cv2.split(img)
    mask = ((r.astype(int) - np.maximum(g, b).astype(int)) > 45).astype(np.uint8) * 255
    kapali = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    num, _, stats, centroids = cv2.connectedComponentsWithStats(kapali)
    balonlar = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if 12 < w < 140 and 12 < h < 140 and area > 60:
            roi = img[max(0, y-14):min(img.shape[0], y+h+14), max(0, x-14):min(img.shape[1], x+w+14)]
            res, _ = ocr(cv2.resize(roi, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC))
            no = None
            for _, txt, _ in (res or []):
                t = re.sub(r'[^0-9]', '', txt)
                if t and 1 <= int(t) <= 99:
                    no = int(t)
                    break
            if no is not None and not any(b["no"] == no for b in balonlar):
                balonlar.append({"no": no, "cx": float(centroids[i][0]), "cy": float(centroids[i][1])})
    balonlar.sort(key=lambda b: b["no"])
    return balonlar

def gdt_sembol_siniflandir(img, bbox):
    x1, y1, x2, y2 = [int(v) for v in bbox]
    h = max(12, y2 - y1)
    sx1, sx2 = max(0, x1 - int(h * 1.55)), max(0, x1 - 2)
    if sx2 - sx1 < 8: return "Prof"
    roi = img[max(0, y1 - 2):min(img.shape[0], y2 + 2), sx1:sx2]
    gri = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gri, 185, 255, cv2.THRESH_BINARY_INV)
    ih, iw = bw.shape
    ic = bw[int(ih*0.18):int(ih*0.82), int(iw*0.18):int(iw*0.82)]
    if ic.size == 0 or np.sum(ic > 0) < 5: return "Prof"
    if cv2.HoughCircles(gri, cv2.HOUGH_GRADIENT, 1.2, 8, param1=50, param2=11, minRadius=int(h*0.15), maxRadius=int(h*0.46)) is not None:
        return "POS"
    _, _, c_stats, _ = cv2.connectedComponentsWithStats(ic)
    gecerli = [s for s in c_stats[1:] if s[4] > 6]
    yp, dp = np.sum(ic > 0, axis=1), np.sum(ic > 0, axis=0)
    alt = np.max(yp[int(len(yp)*0.65):]) > ic.shape[1] * 0.55
    ust = np.max(yp[:int(len(yp)*0.35)]) > ic.shape[1] * 0.55
    dik = np.max(dp[int(len(dp)*0.35):int(len(dp)*0.65)]) > ic.shape[0] * 0.60
    if len(gecerli) >= 2 and not alt and not ust: return "Par"
    if alt and ust and not dik: return "Flat"
    if alt and not ust and dik: return "Perp"
    return "Prof"
def satir_coz(metin, img, bbox):
    temiz = metin.strip()
    mu = temiz.upper()
    gdt = re.search(r'(?:[⌖⊥∥∠⏥⌓⌒◎⌰↗]|//)?\s*(?:Ø|ø)?\s*(0[.,]\d+)\s*(?:[MLØø])?\s*([A-Z](?:\s*[ML])?(?:\s*[A-Z](?:\s*[ML])?)*)?$', mu)
    kutu_mu = any(s in temiz for s in ["⌖", "⊥", "∥", "//", "∠", "⏥", "⌓", "⌒", "◎", "⌰", "↗"]) or (
        gdt and (gdt.group(2) is not None or float(gdt.group(1).replace(',', '.')) <= 0.1) and "±" not in temiz and "+" not in temiz and "Ø" not in temiz
    )
    if kutu_mu and gdt:
        val, datum = float(gdt.group(1).replace(',', '.')), gdt.group(2) or ""
        tip = "POS" if "⌖" in temiz else "Perp" if "⊥" in temiz else "Par" if ("∥" in temiz or "//" in temiz) else "Ang" if "∠" in temiz else "Flat" if "⏥" in temiz else "Prof" if "⌓" in temiz else "LineProf" if "⌒" in temiz else "Conc" if "◎" in temiz else "TotRun" if "⌰" in temiz else "Runout" if "↗" in temiz else gdt_sembol_siniflandir(img, bbox)
        if tip in ("Prof", "LineProf"):
            return (tip, fmt(val / 2.0), fmt(val / 2.0)) if drf_var(datum) else (tip, fmt(val), "0")
        return tip, fmt(val), fmt(val)
    ade = re.sub(r'^\d+\s*[xX]\s*', '', temiz)
    au = ade.upper()
    tip = "Angle" if ("°" in ade or ("X" in mu and "45" in mu)) else "DIA" if ("Ø" in temiz or "ø" in temiz or re.match(r'^\d+\s*[xX]\s*\d+', temiz)) else "Rad" if re.match(r'^R\s*\d+', au) else "Thread" if re.match(r'^M\s*\d+', au) else "Chamf" if re.match(r'^C\s*\d+', au) else "DIST" if re.search(r'\d+[.,]?\d*', ade) else None
    if not tip: return None, None, None
    pm = re.search(r'±\s*(\d+[.,]\d+|\d+)', ade)
    if pm:
        v = pm.group(1).replace(',', '.')
        return tip, v, v
    cift = re.findall(r'[\+\-]\s*\d+[.,]?\d*', ade)
    if len(cift) >= 2:
        return tip, fmt(float(cift[0].replace(' ','').replace(',','.'))), fmt(-float(cift[1].replace(' ','').replace(',','.')))
    if len(cift) == 1:
        return tip, fmt(float(cift[0].replace(' ','').replace(',','.'))), "0"
    return (tip, "0", "0") if tip == "Thread" else (tip, "0.2", "0.2")

def analiz_et(pdf_file):
    if pdf_file is None: return "Lütfen önce bir PDF dosyası yükleyin.", ""
    doc = fitz.open(pdf_file.name)
    tum = []
    for sayfa in doc:
        sc = 350 / 72.0
        pix = sayfa.get_pixmap(dpi=350)
        img = cv2.cvtColor(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n), cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
        balonlar = kirmizi_balonlari_bul(img)
        if not balonlar: continue
        ham = []
        for b in sayfa.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                txt, sb = "", None
                for s in l["spans"]:
                    t = s["text"].strip()
                    if not t: continue
                    txt += (" " + t if txt else t)
                    b0 = [v * sc for v in s["bbox"]]
                    sb = b0 if sb is None else [min(sb[0],b0[0]), min(sb[1],b0[1]), max(sb[2],b0[2]), max(sb[3],b0[3])]
                if txt and sb:
                    cx, cy = (sb[0]+sb[2])/2, (sb[1]+sb[3])/2
                    if not (any(abs(bl["cx"]-cx)<40 and abs(bl["cy"]-cy)<40 for bl in balonlar) and re.fullmatch(r'\d{1,2}\.?', txt.strip())):
                        ham.append({"metin": txt.strip(), "bbox": sb, "cx": cx, "cy": cy})
        if len(ham) < 3:
            ham = []
            # Her balonun etrafını 2.5x büyüterek yerel OCR yap (küçük toleransları kaçırmaz)
            for b in balonlar:
                x1, y1 = max(0, int(b["cx"] - 260)), max(0, int(b["cy"] - 110))
                x2, y2 = min(img.shape[1], int(b["cx"] + 280)), min(img.shape[0], int(b["cy"] + 240))
                crop = img[y1:y2, x1:x2]
                big = cv2.resize(crop, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
                res, _ = ocr(big)
                for kutu, metin, _ in (res or []):
                    xs = [p[0]/2.5 + x1 for p in kutu]
                    ys = [p[1]/2.5 + y1 for p in kutu]
                    bb = [min(xs), min(ys), max(xs), max(ys)]
                    cx, cy = (bb[0]+bb[2])/2, (bb[1]+bb[3])/2
                    if any(abs(bl["cx"]-cx)<40 and abs(bl["cy"]-cy)<40 for bl in balonlar) and re.fullmatch(r'\d{1,2}\.?', metin.strip()): continue
                    if not any(abs(h["cx"]-cx)<15 and abs(h["cy"]-cy)<15 and h["metin"]==metin.strip() for h in ham):
                        ham.append({"metin": metin.strip(), "bbox": bb, "cx": cx, "cy": cy})
        birlesik, kul = [], set()
        for i, a in enumerate(ham):
            if i in kul: continue
            m, (x1, y1, x2, y2) = a["metin"], a["bbox"]
            for j, b in enumerate(ham):
                if i != j and j not in kul:
                    bx1, by1, bx2, by2 = b["bbox"]
                    if abs(bx1 - x1) < 190 and abs(by1 - y1) < 95 and (re.match(r'^[\+\-±0]', b["metin"].strip()) or re.fullmatch(r'[A-ZML\s]{1,8}', b["metin"].strip())):
                        m += " " + b["metin"]
                        x1, y1, x2, y2 = min(x1,bx1), min(y1,by1), max(x2,bx2), max(y2,by2)
                        kul.add(j)
            birlesik.append({"metin": m, "bbox": (x1,y1,x2,y2), "cx": (x1+x2)/2, "cy": (y1+y2)/2})
        for o in birlesik:
            if not any(c in o["metin"] for c in ["±", "+", "-", "Ø", "ø", "R", "0."]): continue
            en_yakin, en_kucuk_skor = None, 1e9
            for b in balonlar:
                dx, dy = o["cx"] - b["cx"], o["cy"] - b["cy"]
                mesafe = (dx**2 + dy**2)**0.5
                skor = mesafe + (0 if (dy >= -30 and abs(dx) < 250) else 150)
                if skor < en_kucuk_skor and mesafe < 300:
                    en_kucuk_skor, en_yakin = skor, b
            if en_yakin:
                tip, u, a = satir_coz(o["metin"], img, o["bbox"])
                if tip:
                    sat = f"{en_yakin['no']}_{tip},{u},{a}"
                    if (en_yakin["no"], sat) not in tum: tum.append((en_yakin["no"], sat))
    tum.sort(key=lambda x: (x[0], 0 if "_DIA" in x[1] or "_Rad" in x[1] or "_DIST" in x[1] else 1))
    satirlar = [x[1] for x in tum]
    if not satirlar: return "Eşleşme bulunamadı.", "⚠️ Kırmızı balon veya ölçü eşleşmesi tespit edilemedi."
    return "\n".join(satirlar), f"✅ Toplam {len(satirlar)} satır hazır. Kaydetmek için 'CSV Dosyasını İndir' butonuna basın."

def csv_farkli_kaydet(csv_metni):
    if not csv_metni or "Eşleşme" in csv_metni or "Lütfen" in csv_metni: return "⚠️ Kaydedilecek geçerli bir CSV verisi yok."
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    yol = filedialog.asksaveasfilename(title="HBT CMM Export CSV - Nereye Kaydedilsin?", defaultextension=".csv", initialfile="HBT_CMM_Export.csv", filetypes=[("CSV Dosyası", "*.csv"), ("Tüm Dosyalar", "*.*")])
    root.destroy()
    if not yol: return "❌ Kaydetme işlemi iptal edildi."
    with open(yol, "w", encoding="utf-8") as f: f.write(csv_metni.strip() + "\n")
    return f"✅ Başarıyla Kaydedildi:\n{yol}"

with gr.Blocks(title="HBT CMM Export CSV") as demo:
    gr.Markdown("# 🛠️ HBT CMM Export CSV")
    with gr.Row():
        with gr.Column():
            inp = gr.File(label="Teknik Resim PDF'i Yükle", file_types=[".pdf"])
            btn_analiz = gr.Button("🔍 Analiz Et", variant="primary")
        with gr.Column():
            out_txt = gr.Textbox(label="CSV Çıktı Önizleme (Düzenlenebilir PC-DMIS Formatı)", lines=15, interactive=True)
            btn_indir = gr.Button("💾 CSV Dosyasını İndir (Nereye Kaydedilsin?)", variant="secondary")
            out_msg = gr.Textbox(label="Durum", lines=2)
    btn_analiz.click(fn=analiz_et, inputs=[inp], outputs=[out_txt, out_msg])
    btn_indir.click(fn=csv_farkli_kaydet, inputs=[out_txt], outputs=[out_msg])

if __name__ == '__main__':
    threading.Thread(target=lambda: demo.launch(inbrowser=False, share=False, server_port=7860), daemon=True).start()
    webview.create_window("HBT CMM Export CSV", "http://127.0.0.1:7860", width=1100, height=750)
    webview.start()
