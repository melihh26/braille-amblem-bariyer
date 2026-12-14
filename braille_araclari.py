"""
Braille amblem projesi – ortak fonksiyonlar (A, B ve C aşamaları)

Defterler bu dosyayı şöyle kullanır:
    import braille_araclari as ba

- A aşaması (amblemi bulma ve hizalama): 01_amblem_bulma.ipynb defterinde adım adım anlatılan
  fonksiyonların aynısı burada toplu halde duruyor.
- B aşaması (Braille bölgesini kesme): 02_braille_bolgesi.ipynb
- C aşaması (noktaları bulma, hücrelere ayırma, kelimeyi okuma): 03_braille_okuma.ipynb

Bütün eşikler AYAR sözlüğünde. Bir defterden değiştirmek için:  ba.AYAR["MIN_KESKINLIK"] = 1.2
"""
import json

import cv2
import numpy as np

KANON = 800   # Düzeltilmiş amblemin boyutu (piksel)

AYAR = {
    # --- A: amblemi bulma
    "MAVI_ALT": np.array([90, 80, 50]),      # HSV mavi aralığı
    "MAVI_UST": np.array([130, 255, 255]),
    "MIN_ALAN_ORANI": 0.01,                   # amblem fotoğrafın en az %1'i
    "MIN_KENAR_PIKSEL": 150,                  # amblemin en kısa kenarı (piksel)
    "MIN_KESKINLIK": 1.5,                     # en güçlü kenar geçişi / kontrast
    "MIN_BENZERLIK": 0.60,                    # sembolün referansa benzerliği (IoU)
    # --- C: Braille okuma
    "MIN_NOKTA_PIKSEL": 4,                    # bir noktanın ORİJİNAL fotoğraftaki çapı en az kaç piksel
    "NOKTA_ALAN_MIN": 0.35,                   # nokta alanı / beklenen alan: alt sınır
    "NOKTA_ALAN_MAX": 2.5,                    # üst sınır
    "MIN_YUVARLAKLIK": 0.60,                  # 1 = tam daire
    "MIN_NOKTA_KONTRAST": 30,                 # Otsu eşiği zeminden en az bu kadar parlak değilse "nokta yok"
    "IZGARA_TOLERANSI": 0.40,                 # noktanın beklenen yere uzaklığı (hücre içi aralığa oranla)
    "MAX_FAZLA_NOKTA": 2,                     # ızgaraya oturmayan en fazla kaç nokta kabul edilir
}

NOKTA_KONUMU = {1: (0, 0), 2: (0, 1), 3: (0, 2),     # nokta numarası -> (sütun, satır)
                4: (1, 0), 5: (1, 1), 6: (1, 2)}


# =============================================================== Tasarım bilgisi
def tasarim_yukle(surum="deney"):
    with open(f"tasarim/tasarim_{surum}.json", encoding="utf-8") as f:
        return json.load(f)


def izgara_konumlari(tasarim):
    """Bütün olası nokta konumları: {(hücre, nokta numarası): (x, y)}  (x, y amblem genişliğine oranla 0-1)"""
    konumlar = {}
    for h in range(len(tasarim["kelime"])):
        for n, (sutun, satir) in NOKTA_KONUMU.items():
            x = tasarim["ilk_nokta"]["x"] + h * tasarim["hucre_arasi"] + sutun * tasarim["hucre_ici"]
            y = tasarim["ilk_nokta"]["y"] + satir * tasarim["hucre_ici"]
            konumlar[(h, n)] = (x, y)
    return konumlar


def mavi_kareyi_kes(resim):
    """Görselden sadece mavi kareyi keser (00 defterindeki işlemin aynısı)."""
    hsv = cv2.cvtColor(resim, cv2.COLOR_BGR2HSV)
    ys, xs = np.nonzero(cv2.inRange(hsv, AYAR["MAVI_ALT"], AYAR["MAVI_UST"]))
    return resim[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


# =============================================================== A: amblemi bulma ve hizalama
def mavi_maske(resim):
    hsv = cv2.cvtColor(resim, cv2.COLOR_BGR2HSV)
    maske = cv2.inRange(hsv, AYAR["MAVI_ALT"], AYAR["MAVI_UST"])
    return cv2.morphologyEx(maske, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))


def en_buyuk_kontur(maske):
    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(konturlar) == 0:
        return None
    return max(konturlar, key=cv2.contourArea)


def dort_kose_bul(kontur):
    zarf = cv2.convexHull(kontur)
    cevre = cv2.arcLength(zarf, True)
    for oran in np.arange(0.01, 0.10, 0.005):
        yaklasik = cv2.approxPolyDP(zarf, oran * cevre, True)
        if len(yaklasik) == 4:
            return yaklasik.reshape(4, 2).astype(np.float32)
    return None


def koseleri_iyilestir(kontur, koseler):
    """Yuvarlak köşeler için: her kenara doğru uydur, komşu doğruların kesişimini köşe al."""
    noktalar = kontur.reshape(-1, 2).astype(np.float32)
    dogrular = []
    for i in range(4):
        a, b = koseler[i], koseler[(i + 1) % 4]
        ab = b - a
        uzunluk = np.linalg.norm(ab)
        t = ((noktalar - a) @ ab) / uzunluk ** 2
        uzaklik = np.abs(ab[0] * (noktalar[:, 1] - a[1]) - ab[1] * (noktalar[:, 0] - a[0])) / uzunluk
        secilen = noktalar[(t > 0.2) & (t < 0.8) & (uzaklik < 0.03 * uzunluk)]
        if len(secilen) < 10:
            return koseler
        vx, vy, x0, y0 = cv2.fitLine(secilen, cv2.DIST_L2, 0, 0.01, 0.01).flatten()
        dogrular.append((np.array([x0, y0]), np.array([vx, vy])))
    yeni = []
    for i in range(4):
        (p1, d1), (p2, d2) = dogrular[i - 1], dogrular[i]
        s = np.linalg.solve(np.array([d1, -d2]).T, p2 - p1)
        yeni.append(p1 + s[0] * d1)
    return np.array(yeni, dtype=np.float32)


def koseleri_sirala(koseler):
    merkez = koseler.mean(axis=0)
    acilar = np.arctan2(koseler[:, 1] - merkez[1], koseler[:, 0] - merkez[0])
    koseler = koseler[np.argsort(acilar)]
    bas = np.argmin(koseler.sum(axis=1))
    return np.roll(koseler, -bas, axis=0)


def perspektif_duzelt(resim, koseler):
    hedef = np.float32([[0, 0], [KANON - 1, 0], [KANON - 1, KANON - 1], [0, KANON - 1]])
    M = cv2.getPerspectiveTransform(koseler, hedef)
    return cv2.warpPerspective(resim, M, (KANON, KANON))


def beyaz_maske(resim):
    gri = cv2.cvtColor(resim, cv2.COLOR_BGR2GRAY)
    _, maske = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return maske


def referans_beyaz_yukle(surum="deney"):
    return beyaz_maske(cv2.imread(f"tasarim/referans_{surum}.png"))


def keskinlik_olc(resim, kontur):
    x, y, g, y_ = cv2.boundingRect(kontur)
    gri = cv2.cvtColor(resim[y:y + y_, x:x + g], cv2.COLOR_BGR2GRAY).astype(float)
    gradyan = np.hypot(cv2.Sobel(gri, cv2.CV_64F, 1, 0), cv2.Sobel(gri, cv2.CV_64F, 0, 1))
    kontrast = np.percentile(gri, 99) - np.percentile(gri, 1)
    return float(np.percentile(gradyan, 99) / max(kontrast, 1))


def yon_bul(duz, referans_beyaz):
    skorlar = []
    for k in range(4):
        aday = beyaz_maske(np.ascontiguousarray(np.rot90(duz, k)))
        kesisim = np.count_nonzero(cv2.bitwise_and(aday, referans_beyaz))
        birlesim = np.count_nonzero(cv2.bitwise_or(aday, referans_beyaz))
        skorlar.append(kesisim / max(birlesim, 1))
    en_iyi = int(np.argmax(skorlar))
    return np.ascontiguousarray(np.rot90(duz, en_iyi)), en_iyi, skorlar


def amblemi_bul(resim, referans_beyaz):
    """A aşaması. Dönen sözlükte 'durum' == 'TAMAM' ise 'duzeltilmis' 800x800 hizalanmış amblemdir."""
    sonuc = {"durum": None, "mesaj": "", "maske": None, "kontur": None, "koseler": None,
             "duzeltilmis": None, "olcumler": {}}
    if resim is None:
        sonuc.update(durum="HATA", mesaj="Fotoğraf okunamadı.")
        return sonuc
    maske = mavi_maske(resim)
    sonuc["maske"] = maske
    kontur = en_buyuk_kontur(maske)
    alan_orani = 0 if kontur is None else cv2.contourArea(kontur) / (resim.shape[0] * resim.shape[1])
    sonuc["olcumler"]["alan_orani"] = round(alan_orani, 4)
    if kontur is None or alan_orani < AYAR["MIN_ALAN_ORANI"]:
        sonuc.update(durum="AMBLEM BULUNAMADI", mesaj=f"Yeterince büyük mavi bölge yok (alan oranı {alan_orani:.4f}).")
        return sonuc
    sonuc["kontur"] = kontur
    koseler = dort_kose_bul(kontur)
    if koseler is None:
        sonuc.update(durum="AMBLEM BULUNAMADI", mesaj="Mavi bölgeden dört köşe çıkarılamadı.")
        return sonuc
    koseler = koseleri_sirala(koseleri_iyilestir(kontur, koseler))
    sonuc["koseler"] = koseler
    kenarlar = [np.linalg.norm(koseler[i] - koseler[(i + 1) % 4]) for i in range(4)]
    sonuc["olcumler"]["en_kisa_kenar_px"] = int(min(kenarlar))
    if min(kenarlar) < AYAR["MIN_KENAR_PIKSEL"]:
        sonuc.update(durum="GÖRÜNTÜ YETERSİZ", mesaj=f"Amblem çok küçük: en kısa kenar {min(kenarlar):.0f} px.")
        return sonuc
    keskinlik = keskinlik_olc(resim, kontur)
    sonuc["olcumler"]["keskinlik"] = round(keskinlik, 2)
    if keskinlik < AYAR["MIN_KESKINLIK"]:
        sonuc.update(durum="GÖRÜNTÜ YETERSİZ", mesaj=f"Görüntü bulanık: keskinlik {keskinlik:.2f}.")
        return sonuc
    duz = perspektif_duzelt(resim, koseler)
    duz, donus, skorlar = yon_bul(duz, referans_beyaz)
    sonuc["olcumler"]["benzerlik"] = round(float(max(skorlar)), 3)
    sonuc["duzeltilmis"] = duz
    if max(skorlar) < AYAR["MIN_BENZERLIK"]:
        sonuc.update(durum="AMBLEM BULUNAMADI", mesaj=f"Sembol referansa benzemiyor (benzerlik {max(skorlar):.2f}).")
        return sonuc
    sonuc.update(durum="TAMAM", mesaj=f"Amblem bulundu ve hizalandı (döndürme: {donus * 90}°).")
    return sonuc


# =============================================================== B: Braille bölgesini kesme
def braille_bolgesi_kes(duz, tasarim, pay=0.02):
    """Hizalanmış amblemden sağ üstteki Braille bölgesini keser.
    Dönüş: (kesilen bölge, (x0, y0) = bölgenin kanonik görüntüdeki sol üst köşesi)"""
    b = tasarim["blok"]
    x0 = int((b["x"] - pay) * KANON)
    x1 = int((b["x"] + b["genislik"] + pay) * KANON)
    y0 = int((b["y"] - pay) * KANON)
    y1 = int((b["y"] + b["yukseklik"] + pay) * KANON)
    return duz[y0:y1, x0:x1].copy(), (x0, y0)


def on_isle(bolge):
    """Gri ton + hafif bulanıklaştırma + yerel kontrast artırma (CLAHE)."""
    gri = cv2.cvtColor(bolge, cv2.COLOR_BGR2GRAY)
    gri = cv2.GaussianBlur(gri, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    return clahe.apply(gri)


# =============================================================== C: noktaları bulma ve kelimeyi okuma
def noktalari_bul(gri, tasarim):
    """Beyaz nokta adaylarını bulur. Dönüş: (kabul edilen merkezler, reddedilen merkezler, ikili maske)"""
    esik, ikili = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if esik - np.median(gri) < AYAR["MIN_NOKTA_KONTRAST"]:
        # Bölgede belirgin parlak nokta yok: Otsu sadece gürültüyü ikiye bölmüş
        return [], [], np.zeros_like(ikili)
    ikili = cv2.morphologyEx(ikili, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    konturlar, _ = cv2.findContours(ikili, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    beklenen_alan = np.pi * (tasarim["nokta_cap"] * KANON / 2) ** 2
    kabul, ret = [], []
    for k in konturlar:
        alan = cv2.contourArea(k)
        cevre = cv2.arcLength(k, True)
        M = cv2.moments(k)
        if M["m00"] == 0 or cevre == 0:
            continue
        merkez = (M["m10"] / M["m00"], M["m01"] / M["m00"])
        yuvarlaklik = 4 * np.pi * alan / cevre ** 2
        alan_orani = alan / beklenen_alan
        if AYAR["NOKTA_ALAN_MIN"] <= alan_orani <= AYAR["NOKTA_ALAN_MAX"] and yuvarlaklik >= AYAR["MIN_YUVARLAKLIK"]:
            kabul.append(merkez)
        elif alan_orani > 0.1:                      # çok küçük gürültüyü listeye bile alma
            ret.append(merkez)
    return kabul, ret, ikili


def hucrelere_ayir(noktalar, tasarim, ofset):
    """Her noktayı en yakın beklenen ızgara konumuna atar.
    Dönüş: (her hücrenin dolu nokta numaraları listesi, ızgaraya oturmayan noktalar)"""
    izgara = izgara_konumlari(tasarim)
    tolerans = AYAR["IZGARA_TOLERANSI"] * tasarim["hucre_ici"] * KANON
    dolu, fazla = set(), []
    for x, y in noktalar:
        kx, ky = x + ofset[0], y + ofset[1]         # kanonik (800x800) koordinat
        en_yakin, en_kisa = None, 1e9
        for anahtar, (ix, iy) in izgara.items():
            mesafe = np.hypot(kx - ix * KANON, ky - iy * KANON)
            if mesafe < en_kisa:
                en_yakin, en_kisa = anahtar, mesafe
        if en_kisa <= tolerans:
            dolu.add(en_yakin)
        else:
            fazla.append((kx, ky))
    hucreler = [tuple(sorted(n for (h, n) in dolu if h == hucre)) for hucre in range(len(tasarim["kelime"]))]
    return hucreler, fazla


def harfe_cevir(hucre, tasarim):
    """Nokta düzeni -> harf. Boş hücre ' ', tanınmayan düzen '?'"""
    ters_tablo = {tuple(v): harf for harf, v in tasarim["braille"].items()}
    if len(hucre) == 0:
        return " "
    return ters_tablo.get(tuple(hucre), "?")


def braille_oku(duz, tasarim, olcumler=None):
    """C aşaması: hizalanmış amblemden kelimeyi okur ve kontrol eder."""
    sonuc = {"durum": None, "mesaj": "", "kelime": "", "hucreler": [], "noktalar": [], "reddedilen": [],
             "fazla": [], "bolge": None, "gri": None, "ikili": None, "ofset": None}
    bolge, ofset = braille_bolgesi_kes(duz, tasarim)
    gri = on_isle(bolge)
    sonuc.update(bolge=bolge, gri=gri, ofset=ofset)

    # Noktalar orijinal fotoğrafta yeterince büyük mü?
    if olcumler and "en_kisa_kenar_px" in olcumler:
        nokta_px = tasarim["nokta_cap"] * olcumler["en_kisa_kenar_px"]
        if nokta_px < AYAR["MIN_NOKTA_PIKSEL"]:
            sonuc.update(durum="GÖRÜNTÜ YETERSİZ",
                         mesaj=f"Braille noktaları fotoğrafta çok küçük ({nokta_px:.1f} px). Kamerayı yaklaştırın.")
            return sonuc

    noktalar, reddedilen, ikili = noktalari_bul(gri, tasarim)
    hucreler, fazla = hucrelere_ayir(noktalar, tasarim, ofset)
    kelime = "".join(harfe_cevir(h, tasarim) for h in hucreler)
    sonuc.update(noktalar=noktalar, reddedilen=reddedilen, ikili=ikili, hucreler=hucreler, fazla=fazla, kelime=kelime)

    if len(noktalar) == 0:
        sonuc.update(durum="BRAILLE OKUNAMADI", mesaj="Braille bölgesinde hiç nokta bulunamadı.")
    elif len(fazla) > AYAR["MAX_FAZLA_NOKTA"]:
        sonuc.update(durum="BRAILLE OKUNAMADI", mesaj=f"{len(fazla)} nokta Braille ızgarasına oturmuyor.")
    elif "?" in kelime:
        h = kelime.index("?")
        sonuc.update(durum="BRAILLE OKUNAMADI",
                     mesaj=f"{h + 1}. hücrede tanınmayan nokta düzeni: {list(hucreler[h])}.")
    elif kelime != tasarim["kelime"]:
        sonuc.update(durum="KELİME EŞLEŞMEDİ", mesaj=f"Okunan kelime '{kelime.strip()}', beklenen '{tasarim['kelime']}'.")
    else:
        sonuc.update(durum="TAMAM", mesaj=f"Okunan kelime: '{kelime}'.")
    return sonuc
