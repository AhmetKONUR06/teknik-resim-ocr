import re
import threading
import webview
import gradio as gr
import fitz  # PyMuPDF
import cv2
import numpy as np
from rapidocr_onnxruntime import RapidOCR

ocr = RapidOCR()

# Tüm GD&T ve ölçü tipleri için standart CMM kısaltma haritası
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

def tip_belirle(metin):
    m_ust = metin.upper().strip()
    
    # 1. Önce Geometrik Tolerans (GD&T) sembol/anahtar kelimelerini kontrol et
    for kisaltma, anahtarlar in GDT_KISALTMALAR:
        if any(k in m_ust for k in anahtarlar):
            return kisaltma
            
    # 2. Özel ölçü ve profil tiplerini kontrol et
    if "Ø" in metin or "ø" in metin or "DIA" in m_ust:
        return "DIA"
    if re.match(r'^R\s*\d+', m_ust) or "RAD" in m_ust:
        return "Rad"
    if re.match(r'^M\s*\d+', m_ust) or "THREAD" in m_ust:
        return "Thread"
    if re.match(r'^C\s*\d+', m_ust) or ("X" in m_ust and "45" in m_ust) or "CHAMF" in m_ust:
        return "Chamf"
    if "°" in metin or "DEG" in m_ust:
        return "Angle"
    if re.search(r'\d+[.,]?\d*', metin):
        return "DIST"
        
    return None

def tolerans_ayristir(metin, tip):
    # ±0.2 formatı -> 0.2, 0.2
    eslesme_pm = re.search(r'±\s*(\d+[.,]\d+|\d+)', metin)
    if eslesme_pm:
        val = eslesme_pm.group(1).replace(',', '.')
        return val, val

    # +0.005 / -0.003 veya +0.2 / 0 gibi çift toleranslar
    cift = re.findall(r'[\+\-]\s*\d+[.,]?\d*', metin)
    if len(cift) >= 2:
        ust = cift[0].replace('+', '').replace(' ', '').replace(',', '.')
        alt = cift[1].replace(' ', '').replace(',', '.')
        return ust, alt
    elif len(cift) == 1 and ('/0' in metin.replace(' ', '') or '0/' in metin.replace(' ', '')):
        val = cift[0].replace('+', '').replace(' ', '').replace(',', '.')
        return val, "0"

    # Geometrik toleranslar (tek tolerans değeri -> 0.3, 0.3)
    gdt_tipleri = [k[0] for k in GDT_KISALTMALAR]
    if tip in gdt_tipleri:
        sayi = re.search(r'(\d+[.,]\d+)', metin)
        if sayi:
            val = sayi.group(1).replace(',', '.')
            return val, val

    # Diş ölçüleri için varsayılan 0,0
    if tip == "Thread":
        return "0", "0"

    # Varsayılan genel tolerans
    return "0.2", "0.2"

def teknik_resim_analiz_et(pdf_file):
    if pdf_file is None:
        return "Lütfen bir PDF dosyası yükleyin.", None

    doc = fitz.open(pdf_file.name)
    sayfa = doc[0]

    # Yüksek çözünürlüklü görüntüye çevir ve OCR uygula
    pix = sayfa.get_pixmap(dpi=300)
    img_data = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    img_bgr = cv2.cvtColor(img_data, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)

    sonuclar, _ = ocr(img_bgr)
    if not sonuclar:
        return "Metin okunamadı.", None

    balonlar = []
    olculer = []

    for kutu, metin, guven in sonuclar:
        temiz = metin.strip()
        x_merkez = (kutu[0][0] + kutu[2][0]) / 2
        y_merkez = (kutu[0][1] + kutu[2][1]) / 2

        if re.fullmatch(r'\d{1,2}', temiz):
            balonlar.append({"no": int(temiz), "x": x_merkez, "y": y_merkez})
        else:
            olculer.append({"metin": temiz, "x": x_merkez, "y": y_merkez})

    balonlar.sort(key=lambda b: b["no"])
    csv_satirlari = []

    for b in balonlar:
        yakinlar = [
            o for o in olculer
            if ((o["x"] - b["x"])**2 + (o["y"] - b["y"])**2)**0.5 < 250
        ]
        # Mesafeye göre yakından uzağa sırala
        yakinlar.sort(key=lambda o: ((o["x"] - b["x"])**2 + (o["y"] - b["y"])**2)**0.5)

        for y in yakinlar:
            tip = tip_belirle(y["metin"])
            if tip:
                ust, alt = tolerans_ayristir(y["metin"], tip)
                satir = f"{b['no']}_{tip},{ust},{alt}"
                if satir not in csv_satirlari:
                    csv_satirlari.append(satir)

    # Başlıksız, doğrudan istenen formatta CSV kaydet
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
            output_preview = gr.Textbox(label="CSV Çıktı Önizleme (Başlıksız CMM Formatı)", lines=15)
            output_file = gr.File(label="HBT_CMM_Export.csv İndir")

    btn.click(fn=teknik_resim_analiz_et, inputs=[pdf_input], outputs=[output_preview, output_file])

if __name__ == '__main__':
    threading.Thread(
        target=lambda: demo.launch(inbrowser=False, share=False, server_port=7860),
        daemon=True
    ).start()
    webview.create_window("HBT CMM Export CSV", "http://127.0.0.1:7860", width=1100, height=750)
    webview.start()
