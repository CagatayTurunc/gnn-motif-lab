# Kullanım

**Sunumu Başlat.command** dosyasına çift tıklayın. http://127.0.0.1:8765 adresi açılır.

## Örnek alt graf ara

- Hedef çiziminde **Kenar ekle/sil** aracını seçip iki düğüme sırayla tıklayın. Var olan kenar silinir, yoksa eklenir. **Düğüm ekle** ile boş alana, **Düğüm sil** ile düğüme tıklayın. En fazla 8 düğüm.
- Bağlantı listesiyle düzenle bölümünde düğümleri/kenarları yazıp **Çizime uygula** deyin. İzole hedef düğümleri ayrı alana yazın. Düzenlemelerden sonra yeniden arayın.
- Ana graf kendi listeniz veya JSON/metin dosyanız olabilir. JSON: `{"nodes":["A","B","C"],"edges":[["A","B"],["B","C"]]}`. NetworkX biçimindeki `links` da kabul edilir. Kimliklerde boşluk/virgül/noktalı virgül kullanmayın. Düğüm özellikleri eşleştirilmez.
- Kontrollü sunum örneği, hedefi ve değiştirilmiş bir kopyasını yerleştirir. Rastgele bağlantılar ek eşleşmeler doğurabilir; sonuç sayısı yalnız yerleştirilen kopya sayısı olmak zorunda değildir.
- Kenar farkı 0 özdeş; pozitif fark yaklaşık aramadır. Ölçüt aynı k düğüm üzerinde en iyi eşleştirmedeki eksik + fazla kenardır. Düğüm sayısını değiştiren benzerlik desteklenmez.
- Tam arama güvenli yapısal budama kullanır. GNN yönteminde havuz 0 tüm düğümleri korur; pozitif değer sadece en yüksek puanlı düğümleri tutar. Bu kısıtlama gerçek eşleşme kaçırabilir.
- Kapsam mesajını okuyun: zaman/durum/sonuç veya havuz sınırında sonuçlar eksik olabilir. Tam aramayı seçmek, bütçe içinde mutlaka tamamlanacağı anlamına gelmez. En küçük mesafe kanıtlanmadıysa sonuç ayrıntısında belirtilir.
- Sonuç listesinden seçim yapın; hedef → ana graf eşleştirmesini, eksik/fazla kenarları görün. Seçilene odaklan yakınlaştırır. JSON indirme isteği ve kapsam bilgilerini içerir.

## Kişi çevreleri

Sosyal ağ bağlantılarını ve örnek kişiyi girin. 1 veya 2 adımlık merkezli çevreler karşılaştırılır. Merkez sabittir. Hedef çevre en fazla 8 düğüm olabilir; farklı boyuttaki çevreler bu ölçütün dışındadır. Bu ekran kesin yapısal karşılaştırma yapar, ilgi/kimlik çıkarımı yapmaz.

## Eğitim ve deney

Model eğitimi sayfasında **arama modeli** ile **hazır motif modeli** ayrı görevlerdir. Arama modelinin test ortalama AP'si, düğüm sıralama ölçütüdür. Deney sonuçları sayfasındaki arama recall'ı ise tam referanstaki eşleşmelerin kaçının bulunduğunu gösterir. GNN maliyeti toplam süreye dahil edilir.

Hazır motifler ekranı önceki altı sınıflı motif demosudur; 45 düğüm/60.000 aday sınırı orada geçerlidir. Yeni arama ekranında 1.000 düğüm/10.000 kenar, 8 hedef düğümü sınırı vardır. Model ve arama kapsamını karıştırmayın.
