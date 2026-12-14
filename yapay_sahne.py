"""
Yapay test görüntüleri – SADECE DENEME AMAÇLI

Gerçek fotoğraf çekmeden önce kodun çalıştığını görmek için amblemi bilgisayarda "çiziyoruz":
- Kabartmalı noktalar için bir yükseklik haritası oluşturulur (her nokta küçük bir tümsek).
- Sol veya sağ LED'den gelen ışık basit bir modelle (Lambert yansıması) hesaplanır:
  ışığa bakan yüzey parlak, ışığa sırtını dönen yüzey karanlık görünür.
- Düz baskı, fotokopi ve ekrandaki fotoğraf da taklit edilir.

UYARI: Bu model gerçeği ancak kabaca taklit eder (gölge düşmesi, yüzey dokusu, kamera
otomatik ayarları yok). Kabartma kontrolünün gerçekten çalışıp çalışmadığı ANCAK fiziksel
amblemin iki farklı LED ile çekilmiş gerçek fotoğraflarıyla gösterilebilir.
"""
import cv2
import numpy as np

from braille_araclari import izgara_konumlari, mavi_kareyi_kes


def amblem_uret(tasarim, kelime=None, eksik=(), ezik=(), kir=0, tohum=0, boyut=1000,
                sembol_yolu="gorseller/sembol.jpg"):
    """Amblemin renkli yüzeyini (albedo) ve yükseklik haritasını üretir.
    kelime: yazılacak kelime (' ' = boş hücre), eksik: çizilmeyecek noktalar [(hücre, nokta)],
    ezik: kabartması ezilmiş noktalar, kir: yüzeydeki leke sayısı"""
    sembol = mavi_kareyi_kes(cv2.imread(sembol_yolu))
    albedo = cv2.resize(sembol, (boyut, boyut), interpolation=cv2.INTER_AREA).astype(np.float32)
    yukseklik = np.zeros((boyut, boyut), np.float32)
    kelime = tasarim["kelime"] if kelime is None else kelime
    izgara = izgara_konumlari(tasarim)
    r = tasarim["nokta_cap"] * boyut / 2
    for h, harf in enumerate(kelime):
        if harf == " ":
            continue
        for n in tasarim["braille"][harf]:
            if (h, n) in eksik:
                continue
            cx, cy = izgara[(h, n)][0] * boyut, izgara[(h, n)][1] * boyut
            cv2.circle(albedo, (int(round(cx)), int(round(cy))), int(round(r)), (250, 250, 250), -1, cv2.LINE_AA)
            x0, x1, y0, y1 = int(cx - r - 2), int(cx + r + 3), int(cy - r - 2), int(cy + r + 3)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            uzaklik2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / r ** 2
            carpan = 0.2 if (h, n) in ezik else 1.0                       # ezik nokta: kabartması azalmış
            tumsek = np.clip(1 - uzaklik2, 0, None) * 0.4 * r * carpan     # kubbe şeklinde tümsek
            yukseklik[y0:y1, x0:x1] = np.maximum(yukseklik[y0:y1, x0:x1], tumsek)
    if kir > 0:                                                           # yarı saydam kahverengi lekeler
        rng = np.random.default_rng(tohum)
        for _ in range(kir):
            leke = np.zeros((boyut, boyut), np.float32)
            merkez = (int(rng.uniform(0.1, 0.9) * boyut), int(rng.uniform(0.05, 0.9) * boyut))
            eksen = (int(rng.uniform(0.02, 0.07) * boyut), int(rng.uniform(0.01, 0.04) * boyut))
            cv2.ellipse(leke, merkez, eksen, rng.uniform(0, 180), 0, 360, 1.0, -1)
            leke = cv2.GaussianBlur(leke, (0, 0), boyut * 0.01) * 0.3
            albedo = albedo * (1 - leke[..., None]) + np.array([60, 80, 100], np.float32) * leke[..., None]
    return albedo, yukseklik


def isikla_goruntule(albedo, yukseklik, isik="sol", yukselis=30, ortam=0.35, gradyan=0.25, parlama=0.0):
    """Yüzeyi sol veya sağ LED ile aydınlatılmış gibi gösterir.
    yukselis: ışığın yüzeyle yaptığı açı (derece). Alçak açı = daha belirgin gölge."""
    gy, gx = np.gradient(yukseklik)
    nz = 1 / np.sqrt(gx ** 2 + gy ** 2 + 1)                              # yüzey normali (nx, ny, nz)
    nx = -gx * nz
    e = np.radians(yukselis)
    lx = -np.cos(e) if isik == "sol" else np.cos(e)                       # ışık yönü
    lz = np.sin(e)
    golge = np.clip(nx * lx + nz * lz, 0, None) / lz                      # düz yüzeyde 1
    x = np.linspace(0, 1, albedo.shape[1])
    egim = 1 + gradyan * ((0.5 - x) if isik == "sol" else (x - 0.5))      # LED'e yakın taraf daha aydınlık
    aydinlatma = (ortam + (1 - ortam) * golge) * egim[None, :]
    goruntu = albedo * aydinlatma[..., None]
    if parlama > 0:                                                       # parlak yüzeyde LED yansıması
        goruntu = goruntu + parlama_lekesi(albedo.shape, isik, parlama)
    return np.clip(goruntu, 0, 255).astype(np.uint8)


def parlama_lekesi(boyut, isik, guc):
    Y, G = boyut[:2]
    yy, xx = np.mgrid[0:Y, 0:G].astype(np.float32)
    cx = 0.25 * G if isik == "sol" else 0.75 * G
    leke = np.exp(-((xx - cx) ** 2 + (yy - 0.5 * Y) ** 2) / (2 * (0.12 * G) ** 2)) * guc * 255
    return leke[..., None]


def ekran_goruntule(albedo, isik="sol"):
    """Telefon/monitör ekranında gösterilen fotoğraf: ekran kendi ışığını verir, LED sadece yansıma yapar."""
    goruntu = albedo * 0.8 + 20 + parlama_lekesi(albedo.shape, isik, 0.25)
    return np.clip(goruntu, 0, 255).astype(np.uint8)


def fotografa_yerlestir(amblem, aci=0, egiklik=0.0, kenar=560, kayma=(0, 0), parlaklik=1.0,
                        bulaniklik=0, tohum=0):
    """Amblem görüntüsünü 1280x720 bir 'fotoğrafa' açılı ve eğik şekilde yerleştirir."""
    G, Y = 1280, 720
    foto = np.full((Y, G, 3), (165, 170, 175), dtype=np.uint8)
    b = amblem.shape[0]
    kaynak = np.float32([[0, 0], [b, 0], [b, b], [0, b]])
    r = np.radians(aci)
    kare = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * kenar / 2
    kare[:2, 0] *= (1 - egiklik)
    don = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    hedef = np.float32(kare @ don.T + [G / 2 + kayma[0], Y / 2 + kayma[1]])
    M = cv2.getPerspectiveTransform(kaynak, hedef)
    cv2.warpPerspective(amblem, M, (G, Y), dst=foto, borderMode=cv2.BORDER_TRANSPARENT)
    foto = np.clip(foto.astype(float) * parlaklik, 0, 255)
    if bulaniklik > 0:
        foto = cv2.GaussianBlur(foto, (bulaniklik, bulaniklik), 0)
    foto = foto + np.random.default_rng(tohum).normal(0, 5, foto.shape)
    return np.clip(foto, 0, 255).astype(np.uint8)


# Test senaryoları: ad -> (beklenen karar, ayarlar)
SENARYOLAR = {
    "gercek":              ("AÇ",     {}),
    "gercek_egik":         ("AÇ",     {"aci": 14, "egiklik": 0.15}),
    "gercek_karanlik":     ("AÇ",     {"parlaklik": 0.6}),
    "gercek_kirli":        ("AÇ",     {"kir": 4}),
    "gercek_hareketli":    ("AÇ",     {"kayma": (5, 3)}),
    "gercek_parlak_yuzey": ("AÇ",     {"parlama": 0.3}),
    "ezik_noktalar":       ("KAPALI", {"ezik_sayisi": 8}),
    "eksik_nokta":         ("KAPALI", {"eksik": ((1, 3), (2, 2))}),
    "braillesiz":          ("KAPALI", {"kelime": "       "}),
    "yanlis_kelime":       ("KAPALI", {"kelime": "gelin  "}),
    "duz_baski":           ("KAPALI", {"tur": "duz"}),
    "fotokopi":            ("KAPALI", {"tur": "fotokopi"}),
    "ekran":               ("KAPALI", {"tur": "ekran"}),
}


def sahne_uret(tasarim, senaryo, tohum=0):
    """Bir senaryo için (sol LED fotoğrafı, sağ LED fotoğrafı) üretir. Aynı tohum = aynı görüntü."""
    ayar = SENARYOLAR[senaryo][1]
    rng = np.random.default_rng(tohum)
    ezik = ()
    if ayar.get("ezik_sayisi"):
        secilen = rng.choice(len(tasarim["noktalar"]), ayar["ezik_sayisi"], replace=False)
        ezik = tuple((tasarim["noktalar"][i]["hucre"], tasarim["noktalar"][i]["nokta"]) for i in secilen)
    albedo, yukseklik = amblem_uret(tasarim, kelime=ayar.get("kelime"), eksik=ayar.get("eksik", ()),
                                    ezik=ezik, kir=ayar.get("kir", 0), tohum=tohum)
    tur = ayar.get("tur", "kabartma")
    if tur in ("duz", "fotokopi"):
        yukseklik = np.zeros_like(yukseklik)                              # düz kâğıt: kabartma yok
    if tur == "fotokopi":
        gri = cv2.cvtColor(albedo.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        albedo = np.dstack([gri * 0.9 + 20] * 3)                          # siyah-beyaz kopya

    poz = dict(aci=ayar.get("aci", 0) + rng.uniform(-8, 8),
               egiklik=ayar.get("egiklik", 0) + rng.uniform(0, 0.08),
               kenar=rng.uniform(520, 600),
               parlaklik=ayar.get("parlaklik", 1.0) * rng.uniform(0.9, 1.1))
    fotolar = []
    for isik in ("sol", "sag"):
        if tur == "ekran":
            yuzey = ekran_goruntule(albedo, isik)
        else:
            yuzey = isikla_goruntule(albedo, yukseklik, isik, parlama=ayar.get("parlama", 0.0))
        kayma = ayar.get("kayma", (0, 0)) if isik == "sag" else (0, 0)    # iki çekim arası kıpırdama
        fotolar.append(fotografa_yerlestir(yuzey, kayma=kayma, tohum=tohum * 10 + len(fotolar), **poz))
    return fotolar[0], fotolar[1]
