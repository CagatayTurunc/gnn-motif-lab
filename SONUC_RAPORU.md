# Ölçülmüş sonuç raporu — 17 Aralık 2026

## Serbest hedef arama modeli

Sabit altı motif sınıfından bağımsız QueryRanker kullanılır. 84 / 24 / 24 eğitim/doğrulama/test graf çifti. Üretim tohumları farklıdır; model tohumu 73, epoch 100, doğrulama kaybıyla seçilen epoch 27.

Ayrı test graf çiftlerinde düğüm sıralaması ortalama AP: **0.9368**. Bu değer arama recall'ı veya eşleşme doğruluğu değildir. Aynı küçük hedef topolojileri farklı çiftlerde tesadüfen tekrarlanabilir.

## Aday havuzunu daraltma deneyi

Her satır aynı 30 düğümlü host ve aynı hedef üzerinde tam referans ile GNN'nin seçtiği 18 düğümlük havuzu karşılaştırır. Tolerans 0; sonuçlar bağlantı kontrolüyle doğrulanır. Model bu deneylere göre seçilmedi veya ayarlanmadı.

| Hedef | Tam / GNN eşleşme | Recall | Tam / GNN durum | Durum azalması |
|---|---:|---:|---:|---:|
| Beşli yol | 28 / 28 | 1.000 | 1943 / 1450 | %25.4 |
| Beşli çevrim | 2 / 2 | 1.000 | 2044 / 1515 | %25.9 |
| Ev şekli | 2 / 2 | 1.000 | 543 / 461 | %15.1 |
| Altılı ağaç | 264 / 108 | 0.409 | 11549 / 6691 | %42.1 |

Dar havuz üç örnekte referanstaki eşleşmeleri korudu; altılı ağaçta eşleşmelerin bir kısmını kaçırdı. Bu, durum uzayını küçültme ile kapsam kaybı arasındaki ödünleşmedir. GNN hesaplama maliyeti dahil toplam süre ayrıca JSON kaydında ve arayüzde gösterilir; az durum her zaman daha kısa toplam süre değildir. Havuz 0 ile model yalnız sıralama yapar; bütçe yeterliyse tam arama kapsamı korunur.

## Kontrollü gösterimler ve sosyal ağ

Varsayılan 40 düğümlü kontrollü hostta beş düğümlü ev hedefi için tolerans 0'da 3 özdeş küme; tolerans 1'de 3 özdeş + 64 benzer küme bulundu. Hedef bilerek yerleştirildiği için bunlar bağımsız genelleme testi değildir. Rastgele ek bağlantılar, yerleştirilenlerden başka eşleşmeler doğurabilir.

Sosyal ağ örneğinde A ve D, merkezleri sabit tutulduğunda aynı dört düğümlü ego topolojisini taşır. Bu ekran tam yapısal kıyaslamadır; kişisel ilgi/kimlik benzerliği iddiası yoktur.

## Önceki hazır motif modeli

MotifGNN'nin ayrı 224 örneklik küçük-graf testi doğruluğu %99.55. Bu model altı sabit motif + diğer sınıfını tanır; serbest hedef arama modelinden ayrıdır. Önceki yıldız deneyindeki yanlış pozitifler outputs/benchmark.json içinde korunur.

## Doğrulama ve sınırlar

32 regresyon testi: VF2 karşılaştırması, tüm küçük permütasyonlarla minimum kenar farkı, bağlantısız hedef, karışık kimlikler, simetri, köklü roller, derece budaması, büyük kombinasyon uzayı, durum/sonuç/havuz sınırlarında eksik kapsam, ağ gradyanları, kaydet/yükle, kullanıcı API'si ve uygulama doğrulaması.

Yeni arama sınırları: 1.000 host düğümü, 10.000 kenar, 8 hedef düğümü; bütçeli çalışma. Bütün genel graflarda kusursuzluk veya ödev puanı garanti edilmez. Kapsam sonucu her aramada ayrıca okunmalıdır.

Ham kayıtlar: models/query_ranker.json, outputs/query_benchmark.json; önceki model için models/motif_gnn.json ve outputs/benchmark.json. Komutlar:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python demo.py --search
```

Bu rapor kaydedilmiş deneye aittir. Yeniden eğitim/deneyden sonra arayüz ve JSON kayıtları güncellenir; Markdown raporu anlık veri olarak yorumlanmamalıdır.
