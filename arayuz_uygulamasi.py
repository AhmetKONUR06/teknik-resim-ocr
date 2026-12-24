import re
import threading
import webview
import gradio as gr
import fitz  # PyMuPDF
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()

GDT_KISALTMALAR = [
    ("POS", ["⌖", "POS", "KONUM", "POSITION"]),
    ("Perp", ["⊥", "PERP", "DİKLİK", "PERPENDICULARITY"]),
    ("Par", ["∥", "//", "PAR", "PARALELLİK", "PARALLELISM"]),
    ("Ang", ["∠", "ANG", "AÇISALLIK", "ANGULARITY"]),
    ("Flat", ["⏥", "FLAT", "DÜZLEMSELLİK", "FLATNESS"]),
    ("Str", ["⏤", "STR", "DOĞRUSALLIK", "STRAIGHTNESS"]),
    ("Cyl", ["⌭", "CYL", "SİLİNDİRİKLİK", "CYLINDRICITY"]),
    ("Circ", ["○", "CIRC", "DAİRESELLİK", "ROUNDNESS"]),
    ("LineProf", ["⌒", "LINEPROF", "ÇİZGİ PROFİLİ"]),
    ("Prof", ["⌓", "PROF", "PROFİL", "PROFILE"]),
    ("Conc", ["◎", "CONC", "EŞMERKEZLİLİK", "CONCENTRICITY"]),
    ("Sym", ["⌯", "SYM", "SİMETRİKLİK", "SYMMETRY"]),
    ("TotRun", ["⌰", "TOTRUN", "TOPLAM SALGI", "TOTAL RUNOUT"]),
    ("Runout", ["↗", "RUNOUT", "SALGI"]),
]

def kirmizi_mi(img_bgr, kutu):
    xs = [int(p[0]) for p in kutu]
    ys = [int(p[1]) for p in kutu]
    x1, x2 = max(0, min(xs) - 4), min(img_bgr.shape[1], max(xs) + 4)
    y1, y2 = max(0, min(ys) - 4), min(img_bgr.shape[0], max(ys) + 4)
    bolge = img_bgr[y1:y2, x1:x2]
    if bolge.size == 0:
        return False
    hsv = cv2.cvtColor(bolge, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([12, 255, 255]))
    mask2 = cv2.inRange(hsv, np.array([165, 70, 50]), np.array([180, 255, 255]))
    kirmizi_oran = np.sum((mask1 | mask2) > 0) / bolge.shape[0] / bolge.shape[1]
    return kirmizi_oran > 0.08

def gdt_sembol_tani_gorsel(img_bgr, kutu):
    xs = [int(p[0]) for p in kutu]
    ys = [int(p[1]) for p in kutu]
    x1, y1, y2 = min(xs), min(ys), max(ys)
    h = max(10, y2 - y1)
    sx1 = max(0, x1 - int(h * 1.4))
    sx2 = max(0, x1 - 2)
    if sx2 - sx1 < 8:
        return None
    sembol_img = img_bgr[max(0, y1 - 2):min(img_bgr.shape[0], y2 + 2), sx1:sx2]
    gri = cv2.cvtColor(sembol_img, cv2.COLOR_BGR2GRAY)
    _, bin_img = cv2.threshold(gri, 180, 255, cv2.THRESH_BINARY_INV)
    
    ih, iw = bin_img.shape
    ic = bin_img[int(ih*0.2):int(ih*0.8), int(iw*0.2):int(iw*0.8)]
    if ic.size == 0 or np.sum(ic > 0) < 5:
        return None

    daireler = cv2.HoughCircles(gri, cv2.HOUGH_GRADIENT, dp=1.2, minDist=10,
                                param1=50, param2=12, minRadius=int(h*0.18), maxRadius=int(h*0.45))
    if daireler is not None:
        return "POS"

    yatay_proj = np.sum(ic > 0, axis=1)
    dikey_proj = np.sum(ic > 0, axis=0)
    alt_dolu = np.max(yatay_proj[int(len(yatay_proj)*0.6):]) > ic.shape[1] * 0.55
    ust_dolu = np.max(yatay_proj[:int(len(yatay_proj)*0.4)]) > ic.shape[1] * 0.55
    orta_dikey = np.max(dikey_proj[int(len(dikey_proj)*0.35):int(len(dikey_proj)*0.65)]) > ic.shape[0] * 0.55

    if alt_dolu and not ust_dolu and orta_dikey:
        return "Perp"
    if alt_dolu and ust_dolu:
        return "Flat"
    return "Prof"

def tip_belirle(metin, img_bgr=None, kutu=None):
    temiz = re.sub(r'^\d+\s*[xX]\s*', '', metin.strip())
    m_ust = temiz.upper()

    for kisaltma, anahtarlar in GDT_KISALTMALAR:
        if any(k in m_ust for k in anahtarlar):
            return kisaltma

    if re.search(r'\d+[.,]\d+\s*[ML]?\s*[A-Z]{0,3}$', m_ust) and img_bgr is not None and kutu is not None:
        gorsel_tip = gdt_sembol_tani_gorsel(img_bgr, kutu)
        if gorsel_tip:
            return gorsel_tip

    if "Ø" in temiz or "ø" in temiz or "DIA" in m_ust:
        return "DIA"
    if re.match(r'^R\s*\d+', m_ust) or "RAD" in m_ust:
        return "Rad"
    if re.match(r'^M\s*\d+', m_ust) or "THREAD" in m_ust:
        return "Thread"
    if re.match(r'^C\s*\d+', m_ust) or ("X" in m_ust and "45" in m_ust) or "CHAMF" in m_ust:
        return "Chamf"
    if "°" in temiz or "DEG" in m_ust:
        return "Angle"
    if re.search(r'\d+[.,]?\d*', temiz):
        return "DIST"

    return None

def sayi_formatla(val_float):
    if abs(val_float) < 1e-9:
        return "0"
    return f"{val_float:.6f}".rstrip('0').rstrip('.')

def drf_datum_var_mi(metin):
    temiz = metin.upper()
    for kelime in ["LINEPROF", "PROF", "PROFILE", "PROFİL", "ÇİZGİ"]:
        temiz = temiz.replace(kelime, "")
    temiz = re.sub(r'[^A-Z]', '', temiz)
    datum_harfleri = [h for h in temiz if h not in ("M", "L")]
    return len(datum_harfleri) > 0

def tolerans_ayristir(metin, tip):
    # 1. Prof ve LineProf özel kuralı (DRF varsa /2 -> Form and Location, yoksa -> Form Only)
    if tip in ("Prof", "LineProf"):
        sayi = re.search(r'(\d+[.,]\d+|\d+)', metin)
        if sayi:
            val_float = float(sayi.group(1).replace(',', '.'))
            if drf_datum_var_mi(metin):
                yari = sayi_formatla(val_float / 2.0)
                return yari, yari
            else:
                return sayi_formatla(val_float), "0"

    # 2. Simetrik ± tolerans
    eslesme_pm = re.search(r'±\s*(\d+[.,]\d+|\d+)', metin)
    if eslesme_pm:
        val = eslesme_pm.group(1).replace(',', '.')
        return val, val

    # 3. Çift sapmalı toleranslar (PC-DMIS Kuralı: PlusTol = ÜstSapma, MinusTol = -AltSapma)
    cift = re.findall(r'[\+\-]\s*\d+[.,]?\d*', metin)
    if len(cift) >= 2:
        ust_val = float(cift[0].replace(' ', '').replace(',', '.'))
        alt_val = float(cift[1].replace(' ', '').replace(',', '.'))
        return sayi_formatla(ust_val), sayi_formatla(-alt_val)

    # Tek taraflı +0.1 / 0 durumu
    if len(cift) == 1:
        ust_val = float(cift[0].replace(' ', '').replace(',', '.'))
        return sayi_formatla(ust_val), "0"

    # 4. Diğer Geometrik toleranslar
    gdt_tipleri = [k[0] for k in GDT_KISALTMALAR]
    if tip in gdt_tipleri:
        sayi = re.search(r'(\d+[.,]\d+)', metin)
        if sayi:
            val = sayi.group(1).replace(',', '.')
            return val, val

    if tip == "Thread":
        return "0", "0"

    return "0.2", "0.2"

def teknik_resim_analiz_et(pdf_file):
    if pdf_file is None:
        return "Lütfen bir PDF dosyası yükleyin.", None

    doc = fitz.open(pdf_file.name)
    tum_kayitlar = []

    # Tek veya çok sayfalı PDF'in tüm sayfalarını tara
    for sayfa in doc:
        pix = sayfa.get_pixmap(dpi=300)
        img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
        img_bgr = cv2.cvtColor(img_data, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)

        sonuclar, _ = ocr(img_bgr)
        if not sonuclar:
            continue

        balonlar = []
        olculer = []

        for kutu, metin, guven in sonuclar:
            temiz = metin.strip().rstrip('.')
            x_merkez = (kutu[0][0] + kutu[2][0]) / 2
            y_merkez = (kutu[0][1] + kutu[2][1]) / 2

            # Kırmızı renkli rakam balonlarını ayır
            if re.fullmatch(r'\d{1,3}', temiz) and kirmizi_mi(img_bgr, kutu):
                balonlar.append({"no": int(temiz), "x": x_merkez, "y": y_merkez})
            else:
                olculer.append({"metin": metin.strip(), "x": x_merkez, "y": y_merkez, "kutu": kutu})

        for b in balonlar:
            yakinlar = [
                o for o in olculer
                if ((o["x"] - b["x"])**2 + (o["y"] - b["y"])**2)**0.5 < 280
            ]
            yakinlar.sort(key=lambda o: ((o["x"] - b["x"])**2 + (o["y"] - b["y"])**2)**0.5)

            for y in yakinlar:
                tip = tip_belirle(y["metin"], img_bgr, y["kutu"])
                if tip:
                    ust, alt = tolerans_ayristir(y["metin"], tip)
                    satir = f"{b['no']}_{tip},{ust},{alt}"
                    if (b["no"], satir) not in tum_kayitlar:
                        tum_kayitlar.append((b["no"], satir))

    # Tüm sayfalardan gelen sonuçları balon numarasına göre sırala
    tum_kayitlar.sort(key=lambda x: x[0])
    csv_satirlari = [x[1] for x in tum_kayitlar]

    out_csv = "HBT_CMM_Export.csv"
    with open(out_csv, "w", encoding="utf-8") as f:
        for s in csv_satirlari:
            f.write(s + "\n")

    onizleme_metni = "\n".join(csv_satirlari) if csv_satirlari else "Eşleşen balon ve ölçü bulunamadı."
    return onizleme_metni, out_csv

with gr.Blocks(title="HBT CMM Export CSV") as demo:
    gr.Markdown("# 🛠️ HBT CMM Export CSV")
    with gr.Row():
        with gr.Column():
            pdf_input = gr.File(label="Teknik Resim PDF'i Yükle", file_types=[".pdf"])
            btn = gr.Button("🔍 Analiz Et ve CMM CSV Üret", variant="primary")
        with gr.Column():
            output_preview = gr.Textbox(label="CSV Çıktı Önizleme (PC-DMIS CMM Formatı)", lines=15)
            output_file = gr.File(label="HBT_CMM_Export.csv İndir")

    btn.click(fn=teknik_resim_analiz_et, inputs=[pdf_input], outputs=[output_preview, output_file])

if __name__ == '__main__':
    threading.Thread(
        target=lambda: demo.launch(inbrowser=False, share=False, server_port=7860),
        daemon=True
    ).start()
    webview.create_window("HBT CMM Export CSV", "http://127.0.0.1:7860", width=1100, height=750)
    webview.start()
