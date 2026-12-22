# GNN Motif Lab — örnek alt graf ve benzerlik araması

Hocanın verdiği ana grafın içinde, kullanıcının tanımladığı örnek alt grafın özdeş veya benzerlerini bulan yerel sunum uygulaması. GNN öğrenilmiş aday sıralaması sağlar; bağlantı doğrulaması ayrı yapılır.

## Başlat

Finder'da **Sunumu Başlat.command** dosyasına çift tıklayın. Yerel adres: http://127.0.0.1:8765. Terminali açık tutun; kapatmak için Ctrl+C.

```bash
.venv/bin/python app.py --open
```

Başka bilgisayarda Python 3.9–3.12 ile:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.query_model
.venv/bin/python -m src.train --epochs 100
.venv/bin/python app.py --open
```

Sunum sırasında internet gerekmez. İlk bağımlılık kurulumunda gerekir.

## Yeni ana iş akışı

1. **Örnek alt graf ara:** hedefi çizin, kenar ekleyin/silin veya bağlantı listesi girin. Hazır altı motifle sınırlı değildir. Hedef 1–8 düğümlü, bağlantılı veya bağlantısız bir graf olabilir.
2. Ana grafı seçin: kontrollü örnek, Karate Club, rastgele, yol veya kendi grafınız. JSON (nodes + edges/links) ve metin bağlantı listesi yüklenebilir. İzole düğümler ayrı girilir.
3. **Kenar farkı 0:** indüklenmiş özdeş eşleşme. **Kenar farkı 1–6:** aynı sayıda düğümün en iyi bire bir eşleştirmesinde eksik + fazla kenar sayısı. Düğüm ekleme/silme veya semantik benzerlik ölçülmez.
4. Sonuçta düğüm eşleştirmesi ve yapılacak kenar değişiklikleri gösterilir. Kesik çizgi eksik kenar, sarı çizgi fazla kenardır. Yapısal benzerlik `1 − fark / C(k,2)` olarak hesaplanır; model güveni değildir.
5. **Tam kapsamlı yapısal arama:** geri izleme, derece alt sınırı, mevcut eşleştirmelerle bağlantı tutarlılığı ve güvenli simetri kırma kullanır. Bütün düğüm kümelerini önceden listelemez.
6. **GNN yönlendirmeli arama:** eğitilmiş QueryRanker iki grafı kodlar ve ana graf düğümlerini aday üyeliğine göre sıralar. Havuz **0** ise bütün düğümler korunur. Pozitif havuz boyutu, düşük puanlı düğümleri dışarıda bırakarak uzayı daraltır; eşleşme kaçırabilir.
7. Sonuçlar bütün yöntemlerde bağlantı kontrolünden geçer. Modelin görevi aday üretme/sıralamadır; doğrulanmış sonuçları doğrudan üreten bir izomorfizma oracle'ı değildir.

## Sosyal ağdaki yapısal roller

**Kişi çevreleri** ekranı seçili kişinin 1 veya 2 adımlık indüklenmiş ego grafını diğer kişilerin çevreleriyle karşılaştırır. Merkez kişi diğer merkezle eşleşmek zorundadır. Böylece aynı yerel bağlantı rolündeki kişiler bulunur. Örnekte A ve D özdeş merkezli çevrelere sahiptir. Kişi kimliği, ilgi alanı veya davranış benzerliği çıkarımı yapılmaz. Farklı düğüm sayısındaki çevreler bu ölçütte eşleşmez.

## İki farklı eğitilmiş model

- **QueryRanker:** üç paylaşılan GIN katmanı; ana graf düğüm temsilleri + hedefin mean/max havuzlaması; binary cross entropy ile düğüm üyeliği sıralaması. Rastgele 3–7 düğümlü hedefler ve ayrı ana graf/hedef çiftleriyle eğitilir. 84 / 24 / 24 eğitim/doğrulama/test çifti; farklı üretim tohumları. Pozitif etiketler sadece yerleştirilen örnekten değil, tüm kesin eşleşmelerin düğüm birleşiminden gelir. Checkpoint doğrulama kaybıyla seçilir. Testte ortalama AP raporlanır; bu değer arama recall'ı veya eşleşme doğruluğu değildir.
- **MotifGNN:** önceki altı hazır motif + diğer sınıfını öğrenen model, **Hazır motifler** ekranında korunur. Onun kayıp eğrisi ve test matrisi ayrı gösterilir. Serbest hedef araması bu sınıflandırıcıyı kullanmaz.

Aynı küçük topolojiler farklı veri kümelerinde tesadüfen tekrarlanabilir. Yeni büyük ana graflarda veya eğitim boyutları dışındaki hedeflerde model performansı garanti edilmez.

## Deneyler ve kapsam

**Deney sonuçları → Arama deneylerini çalıştır** aynı hedef/ana grafta tam referansla GNN'nin 18 düğümlük havuzunu karşılaştırır. İncelenen durumlar, toplam süre (GNN maliyeti dahil) ve referans tamamlanmışsa recall gösterilir. Durum sayısı azalması her zaman toplam süreyi azaltmaz. Dar havuzun kaçırdığı eşleşmeler saklanmaz.

Yeni arama ekranı: en fazla **1.000 ana graf düğümü, 10.000 kenar, 8 hedef düğümü**. Varsayılan 150.000 durum, 8 saniye; en fazla 2.000.000 durum, 30 saniye. En fazla 2.000 sonuç döner. Süre, durum, sonuç veya aday havuzu sınırında **kapsam eksik** uyarısı gösterilir. “Tam kapsamlı” modun seçilmesi tek başına tamamlanma garantisi değildir; sonuçtaki kapsam bilgisi esas alınır.

Eşleşme mesafesi, bir sonuç için tüm gerekli eşleştirmeler incelenmemişse yalnız bulunan geçerli eşleştirmenin farkıdır; minimumluğu kanıtlanmadığı belirtilir. Sıfır fark zaten minimumdur. Eski hazır motif ekranı 45 düğüm ve 60.000 aday sınırını korur.

Yönsüz, basit, öz döngüsüz ve etiketsiz topoloji karşılaştırması yapılır. Sınırsız büyüklükte genel izomorfizma çözümü veya puan garantisi verilmez.

## Testler ve dosyalar

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python demo.py --metrics
```

- `src/query_search.py`: bütçeli tam/benzer arama ve merkezli çevre eşleştirmesi.
- `src/query_model.py`: sorguya koşullu öğrenilmiş aday sıralaması.
- `src/query_service.py`: kullanıcı grafı, serbest hedef ve deney uyarlayıcıları.
- `models/query_ranker.pt`, `.json`: eğitilmiş arama modeli ve eğitim raporu.
- `outputs/query_benchmark.json`: ölçülmüş aday daraltma sonuçları.
- `app.py`, `web/`: yerel API ve tıklanabilir sunum uygulaması.
- `tests/`: bağımsız VF2/brute-force karşılaştırmaları, minimum kenar farkı, kapsam, bütçe, köklü eşleştirme ve iki model için regresyonlar.
