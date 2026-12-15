# Braille Kabartmalı Amblem ile Maket Engelli Otopark Bariyeri

Engelli otoparkı girişindeki maket bariyer, araca **yapıştırılmış** mavi tekerlekli sandalye amblemini kamerayla inceler.
Amblemin sağ üst boşluğunda Braille alfabesiyle **"engelli"** yazar ve noktalar **fiziksel kabartmadır**.
Kelime doğru okunursa ve kabartma kontrolü (iki yönden LED aydınlatma) olumluysa bariyer açılır.

Python + Jupyter + OpenCV + NumPy + Matplotlib ile, eğitilmiş model kullanmadan, klasik görüntü işlemeyle yapılır.

> **Bu bir ders ve maket prototipidir.** Braille yazı gizli bir şifre değildir, "engelli" kelimesinin bulunması kişinin
> engelli olduğunu kanıtlamaz ve kabartmalı amblem kopyalanabilir. Sistem gerçek kullanım için güvenli değildir.
> Araştırma hedefi: doğru kabartmalı amblemi tanımak ve sıradan düz fotoğraf/baskı kopyalarını ayırt etmeyi denemek.

## Braille: "engelli"

```
 e    n    g    e    l    l    i
●○   ●●   ●●   ●○   ●○   ●○   ○●
○●   ○●   ●●   ○●   ●○   ●○   ●○
○○   ●○   ○○   ○○   ●○   ●○   ○○
```

Nokta numaraları: sol sütun 1-2-3, sağ sütun 4-5-6. Harf eşlemeleri Türk Braille alfabesine göre
([Wikipedia – Turkish Braille](https://en.wikipedia.org/wiki/Turkish_Braille)). Kelime harf harf (kısaltmasız) yazılmıştır;
kısaltmalı yazım kuralı doğrulanmamıştır.

| Sürüm | Nokta çapı | Hücre içi | Hücre arası | Amblem |
|---|---|---|---|---|
| Gerçek (standart ölçü) | 1,5 mm | 2,5 mm | 6,0 mm | 95 mm |
| Deney (1,5× büyütülmüş, sadece kamera denemeleri için) | 2,25 mm | 3,75 mm | 9,0 mm | 140 mm |

![Braille bölgesi](tasarim/braille_semasi.png)

## Aşamalar

| Aşama | Defter | Durum |
|---|---|---|
| 0 – Amblem tasarımı | `00_amblem_tasarimi.ipynb` | ✅ |
| A – Amblemi bulma ve hizalama | `01_amblem_bulma.ipynb` | ✅ yapay fotoğraflarla test edildi |
| B – Sağ üst Braille bölgesini çıkarma | `02_braille_bolgesi.ipynb` | ✅ yapay fotoğraflarla test edildi |
| C – Noktaları ve kelimeyi okuma | `03_braille_okuma.ipynb` | ✅ yapay fotoğraflarla test edildi |
| D – İki aydınlatmayla kabartma kontrolü | `04_kabartma_kontrolu.ipynb` | ⚠️ yapay görüntülerle çalışıyor, gerçek LED fotoğraflarıyla denenmeli |
| E – Uçtan uca karar ve test | `05_karar_ve_test.ipynb` | ✅ yapay test seti |
| F – Canlı kamera | `06_canli_kamera.ipynb` | ⚠️ yazıldı, kamerayla denenmedi |
| G – Arduino + servo bariyer (isteğe bağlı) | `06_canli_kamera.ipynb` sonundaki örnek | ⏳ denenmedi |

Ortak fonksiyonlar `braille_araclari.py` (A, B, C) ve `kabartma_karar.py` (D, E) dosyalarında.
Bütün eşikler bu dosyaların başındaki `AYAR` sözlüklerinde. `yapay_sahne.py` sadece test için yapay görüntü üretir.

### Karar zinciri

Kontroller sırayla yapılır. Biri geçmezse bariyer **KAPALI** kalır.

1. Amblem bulunamadı → **AMBLEM BULUNAMADI**
2. Bulanık veya noktalar çok küçük → **GÖRÜNTÜ YETERSİZ**
3. Nokta yok, ızgaraya oturmayan nokta var veya tanınmayan düzen → **BRAILLE OKUNAMADI**
4. Kelime "engelli" değil → **KELİME EŞLEŞMEDİ**
5. Noktalar kabarık davranmıyor → **KABARTMA DOĞRULANAMADI**
6. Hepsi geçti → **KOŞULLAR SAĞLANDI: maket bariyeri aç**

![A aşaması sonuçları](sonuclar/A_asamasi_sonuclar.png)

![C aşaması: Braille okuma](sonuclar/C_okuma_sonuclari.png)

![D aşaması: kabartma kontrolü](sonuclar/D_kabartma.png)

## Test sonuçları (yapay görüntüler)

Eşikler ayarlama setinde (tohum 1–3) kontrol edildi. Test seti (tohum 11–13, 13 senaryo × 3 = 39 deneme) ayrı tutuldu.
Ayrıntılar: `sonuclar/test_sonuclari.csv`.

| Ölçüm | Sonuç |
|---|---|
| Bariyer kararı doğruluğu | 39 / 39 |
| Yanlış kabul (kopya veya hatalı amblemde açılma) | 0 |
| Yanlış ret (gerçek amblemde açılmama) | 0 |
| "engelli" kelimesini okuma | 27 / 27 |
| Gerçek kabartma / düz kopya ayrımı | 24 / 24 |

![E aşaması: test sonuçları](sonuclar/E_test_sonuclari.png)

> **Bu sonuçlar yapay görüntülerden alındı.** Işık ve gürültü modeli basit olduğu için gerçek fotoğraflarda
> başarı daha düşük olacaktır. Asıl değerlendirme fiziksel kabartmalı amblem, düz baskı, fotokopi ve ekran
> fotoğraflarıyla yapılmalıdır (`05_karar_ve_test.ipynb` içinde önerilen test tablosu var).

## Sınırlar

- Braille yazısı gizli bir şifre değildir; "engelli" kelimesinin bulunması kişinin engelli olduğunu kanıtlamaz.
- Fiziksel kabartmalı amblemin kopyası üretilebilir; yapışkanlı olması tek başına güvenlik sağlamaz.
- Kabartma kontrolü yükseklik ölçmez, sadece noktaların iki yönden ışıkta kabarık gibi davranıp davranmadığına bakar.
- Eşikler evrensel değildir; kendi kameranız, ışığınız ve amblem malzemenizle yeniden ayarlanmalıdır.

## Kurulum

```bash
pip install -r requirements.txt
jupyter notebook
```

Defterleri sırayla çalıştırın: `00` → `01` → `02` → `03` → `04` → `05`. `06` için kamera gerekir.
