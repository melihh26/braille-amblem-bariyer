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
| A – Amblemi bulma ve hizalama | `01_amblem_bulma.ipynb` | ✅ (yapay fotoğraflarla test edildi) |
| B – Sağ üst Braille bölgesini çıkarma | `02_braille_bolgesi.ipynb` | ⏳ |
| C – Noktaları ve kelimeyi okuma | `03_braille_okuma.ipynb` | ⏳ |
| D – İki aydınlatmayla kabartma kontrolü | `04_kabartma_kontrolu.ipynb` | ⏳ (fiziksel örnek gerekli) |
| E – Uçtan uca karar | `05_karar.ipynb` | ⏳ |
| F – Canlı kamera | `06_canli.ipynb` | ⏳ |
| G – Arduino + servo bariyer (isteğe bağlı) | – | ⏳ |

![A aşaması sonuçları](sonuclar/A_asamasi_sonuclar.png)

## Kurulum

```bash
pip install opencv-python numpy matplotlib pillow notebook
jupyter notebook
```

Defterleri sırayla çalıştırın (önce `00`, sonra `01`).
