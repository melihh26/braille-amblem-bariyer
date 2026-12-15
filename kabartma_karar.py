"""
Braille amblem projesi – kabartma kontrolü (D) ve son karar (E)

    import kabartma_karar as kk

D aşaması fikri:
- Kamera sabit. Önce SOL LED açıkken, sonra SAĞ LED açıkken iki fotoğraf çekilir.
- Kabarık bir noktanın sol yamacı sol ışıkta parlak, sağ ışıkta karanlıktır; sağ yamacı tam tersi.
  İki görüntünün farkında (sol - sağ) her noktada yan yana bir "parlak + karanlık" çift oluşur.
- Düz baskıda, fotokopide veya ekranda yüzey düz olduğu için bu çift oluşmaz.
- Ölçüm sadece BİLİNEN nokta konumlarında yapılır: her noktanın sol yarısı ile sağ yarısı karşılaştırılır.
  Böylece aynı kabartmanın gölgesi ve parlak kısmı asla iki ayrı nokta olarak sayılmaz.
- Bu kesin bir yükseklik ölçümü DEĞİLDİR; sadece "optik olarak kabarık davranıyor mu?" sorusuna bakar.
"""
import cv2
import numpy as np

import braille_araclari as ba

AYAR = {
    "NORMALIZE_SIGMA": 20,      # ışık eğimini silmek için kullanılan bulanıklık genişliği (piksel)
    "NOKTA_PENCERE": 1.3,       # nokta çevresinde bakılan alanın yarıçapı / nokta yarıçapı
    "NOKTA_ESIGI": 3.0,         # bir nokta için kabartma skoru eşiği (gürültünün kaç katı)
    "GORECELI_ESIK": 0.5,       # nokta, noktaların medyan skorunun en az bu katı olmalı (ezik nokta kontrolü)
    "MIN_KABARIK_ORAN": 0.80,   # noktaların en az bu oranı kabarık davranmalı
}


def isik_normalize(duz):
    """Gri tona çevirip her pikseli çevresinin ortalamasına böler.
    Böylece LED'e yakın tarafın genel olarak daha aydınlık olması ve pozlama farkı ortadan kalkar."""
    gri = cv2.cvtColor(duz, cv2.COLOR_BGR2GRAY).astype(np.float32)
    zemin = cv2.GaussianBlur(gri, (0, 0), AYAR["NORMALIZE_SIGMA"])
    return gri / (zemin + 1)


def kabartma_analizi(duz_sol, duz_sag, tasarim):
    """Her beklenen nokta için kabartma skoru hesaplar."""
    fark = isik_normalize(duz_sol) - isik_normalize(duz_sag)
    K = ba.KANON
    r = tasarim["nokta_cap"] * K / 2
    R = int(np.ceil(r * AYAR["NOKTA_PENCERE"]))

    # Gürültü seviyesi: Braille bloğunun noktalar dışında kalan kısmındaki farkın dağılımı
    b = tasarim["blok"]
    x0, x1 = int(b["x"] * K), int((b["x"] + b["genislik"]) * K)
    y0, y1 = int(b["y"] * K), int((b["y"] + b["yukseklik"]) * K)
    zemin = np.ones(fark.shape, np.uint8)
    for (ix, iy) in ba.izgara_konumlari(tasarim).values():
        cv2.circle(zemin, (int(ix * K), int(iy * K)), R + 2, 0, -1)
    gurultu = float(np.std(fark[y0:y1, x0:x1][zemin[y0:y1, x0:x1] == 1])) + 1e-6

    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    icinde = xx ** 2 + yy ** 2 <= R ** 2
    sol_yari, sag_yari = icinde & (xx < 0), icinde & (xx > 0)
    skorlar = []
    for n in tasarim["noktalar"]:
        cx, cy = int(round(n["x"] * K)), int(round(n["y"] * K))
        parca = fark[cy - R:cy + R + 1, cx - R:cx + R + 1]
        skor = (parca[sol_yari].mean() - parca[sag_yari].mean()) / gurultu
        skorlar.append(float(skor))
    skorlar = np.array(skorlar)
    # Bir nokta iki koşulu sağlarsa "kabarık" sayılır:
    #  1) skoru gürültünün NOKTA_ESIGI katından büyük (gerçekten bir parlak-karanlık çift var)
    #  2) skoru diğer noktaların medyanının en az GORECELI_ESIK katı (ezik noktalar belirgin şekilde zayıftır)
    esik = max(AYAR["NOKTA_ESIGI"], AYAR["GORECELI_ESIK"] * float(np.median(skorlar)))
    kabarik = skorlar > esik
    return {"fark": fark, "gurultu": gurultu, "skorlar": skorlar, "esik": esik,
            "kabarik": kabarik, "oran": float(np.mean(kabarik))}


def kabartma_karari(analiz):
    if analiz["oran"] >= AYAR["MIN_KABARIK_ORAN"]:
        return "TAMAM", f"Noktaların %{analiz['oran'] * 100:.0f}'i kabarık davranıyor."
    return "KABARTMA DOĞRULANAMADI", (f"Noktaların sadece %{analiz['oran'] * 100:.0f}'i kabarık davranıyor "
                                      f"(en az %{AYAR['MIN_KABARIK_ORAN'] * 100:.0f} gerekli).")


def karar_ver(foto_sol, foto_sag, tasarim, referans_beyaz):
    """E aşaması: bütün kontroller sırayla. Herhangi biri geçmezse bariyer KAPALI kalır."""
    sonuc = {"bariyer": "KAPALI", "durum": None, "mesaj": "", "A_sol": None, "A_sag": None, "C": None, "D": None}

    A_sol = ba.amblemi_bul(foto_sol, referans_beyaz)
    sonuc["A_sol"] = A_sol
    if A_sol["durum"] != "TAMAM":
        sonuc.update(durum=A_sol["durum"], mesaj="(sol ışık) " + A_sol["mesaj"])
        return sonuc
    A_sag = ba.amblemi_bul(foto_sag, referans_beyaz)
    sonuc["A_sag"] = A_sag
    if A_sag["durum"] != "TAMAM":
        sonuc.update(durum=A_sag["durum"], mesaj="(sağ ışık) " + A_sag["mesaj"])
        return sonuc

    C = ba.braille_oku(A_sol["duzeltilmis"], tasarim, A_sol["olcumler"])
    sonuc["C"] = C
    if C["durum"] != "TAMAM":
        sonuc.update(durum=C["durum"], mesaj=C["mesaj"])
        return sonuc

    D = kabartma_analizi(A_sol["duzeltilmis"], A_sag["duzeltilmis"], tasarim)
    sonuc["D"] = D
    durum, mesaj = kabartma_karari(D)
    if durum != "TAMAM":
        sonuc.update(durum=durum, mesaj=mesaj)
        return sonuc

    sonuc.update(bariyer="AÇIK", durum="KOŞULLAR SAĞLANDI",
                 mesaj=f"Kelime '{C['kelime']}' okundu ve {mesaj.lower()}")
    return sonuc


def sonuc_gorseli(foto, sonuc):
    """Fotoğrafın üstüne büyük harflerle bariyer durumunu yazar (cv2.putText Türkçe harf yazamaz)."""
    cizim = foto.copy()
    acik = sonuc["bariyer"] == "AÇIK"
    renk = (0, 170, 0) if acik else (0, 0, 220)
    cv2.rectangle(cizim, (0, 0), (cizim.shape[1], 90), renk, -1)
    cv2.putText(cizim, "BARIYER ACIK" if acik else "BARIYER KAPALI", (20, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
    if sonuc["A_sol"] is not None and sonuc["A_sol"]["koseler"] is not None:
        cv2.polylines(cizim, [sonuc["A_sol"]["koseler"].astype(np.int32)], True, (0, 255, 255), 3)
    return cizim
