# GNN Motif Lab — serbest hedef arama teknik raporu

Güncelleme: 17 Aralık 2026. Proje iki farklı öğrenme görevini ve kesin referansları ayrı tutar.

## Problem

Ana graf H ve kullanıcı tarafından verilen hedef alt graf Q için, H içinde Q ile özdeş veya yapısal olarak benzer düğüm kümeleri aranır. Hedef hazır motif sınıflarına bağlı değildir. Düğüm isimlerinden bağımsız, indüklenmiş ve yönsüz topoloji karşılaştırılır.

Benzerlik ölçütü aynı k düğüm üzerinde bütün bire bir eşleştirmeler arasındaki en az eksik + fazla kenar sayısıdır. Bu sabit düğüm sayılı kenar düzenleme uzaklığıdır; düğüm ekleme/silme içeren genel graph edit distance olarak sunulmaz. Benzerlik 1 − fark/C(k,2). Tek düğümde fark 0, benzerlik 1'dir. Etiket/ağırlık/kişi ilgisi karşılaştırılmaz.

## Tam arama ve sezgisel kısıtlar

Arama C(n,k) kümesini önceden oluşturmaz. Kısmi Q→H eşleştirmelerini geri izlemeyle genişletir. Hedefin en çok eşleştirilmiş komşusu bulunan ve aday kümesi dar düğümü öne alınır. Host derecesinin hedef derecesinden en fazla tolerans kadar düşük olabilmesi gerekli koşulu kullanılır. Eşleşmiş düğümler arasındaki kenar/non-kenar uyuşmazlığı toleransı aşınca dal kesilir. Gerçek/yanlış ikiz hedef düğümlerinin güvenli yer değiştirme simetrileri kırılır. Her host düğüm kümesi yalnız bir sonuç olarak tutulur; daha iyi düğüm eşleştirmesi bulunduğunda fark güncellenir.

Zaman, durum ve sonuç sınırları açıkça raporlanır. Bütçeyle durmak “eşleşme yok” veya “tümünü buldu” anlamına gelmez. Tamamlanmamış aramada bulunan pozitif farkın minimum olduğu henüz kanıtlanmamış olabilir; sonuç bunu ayrıca belirtir. Sıfır fark her zaman minimumdur.

## Öğrenilmiş aday yönlendirme

`QueryRanker` ana graf ve hedefi ortak ağırlıklı üç GIN katmanıyla kodlar. Düğüm özellikleri: sabit 1, log(1+derece)/4 ve yerel kümeleşme. Hedef düğüm temsilleri mean ve max ile havuzlanır; ana grafın her düğüm temsili ile birleştirilip MLP üzerinden aday üyelik puanı üretilir. Bütün katmanlar binary cross entropy ile eğitilir. Bu model altı motif sınıfına bağlı değildir.

GNN puanları iki biçimde kullanılır. Havuz 0 iken sadece düğüm deneme sırası değişir; tam arama tamamlanırsa kapsam korunur. Pozitif havuz boyutunda yalnız en yüksek puanlı host düğümleri tutulur. Bu, arama uzayını öğrenilmiş biçimde küçültür fakat eşleşme kaçırabilir. GNN puanı kesin izomorfizma veya kalibre edilmiş olasılık garantisi değildir.

Hangi yöntem kullanılırsa kullanılsın döndürülen eşleşmenin kenar koşulları doğrulanır. Bu mimaride model aramayı yönlendirir, doğrulamayı ikame etmez. Eşleşmelerin doğru çıkması tek başına GNN sıralamasının iyi olduğunu kanıtlamaz; sıralama AP, referansa karşı recall ve arama maliyeti ayrı ölçülür.

## Eğitim ve test

Eğitim 84, doğrulama 24, test 24 bağımsız üretilmiş ana graf/hedef çiftidir; üretim tohumları 410/520/630. Rastgele bağlı 3–7 düğümlü hedefler, 16–25 düğümlü hostlara yerleştirilir. Pozitif host düğüm etiketleri sadece yerleştirilen kopyadan değil, VF2 ile bulunan tüm özdeş eşleşmelerin birleşiminden alınır. Böylece sonradan oluşan ek eşleşmeler yanlış negatif etiketlenmez.

Varsayılan model tohumu 73; 100 epoch; Adam lr=0.002. Checkpoint sadece doğrulama kaybıyla seçilir; test sonra ölçülür. Ortalama AP düğüm sıralamasının ölçütüdür, arama recall'ı değildir. Ayrı çiftler aynı küçük topolojileri tesadüfen içerebilir; tamamen görülmemiş topolojiler üzerine genelleme testi olduğu iddia edilmez. Eğitim boyutlarından daha büyük hostlarda başarı garanti edilmez.

## Sosyal ağ rolleri

Seçilen kişinin 1 veya 2 adımlık indüklenmiş ego grafı çıkarılır. Diğer kişilerin aynı boyuttaki çevreleriyle, merkezler eşleşmeye sabitlenerek karşılaştırılır. Böylece çevrede herhangi bir üçgen olmasıyla merkezin aynı rolü taşıması karıştırılmaz. Farklı boyutlu çevreler bu uzaklık ölçütünde eşleşmez. Bu ekran kesin yapısal kıyaslama yapar; GNN yönlendirmesi serbest hedef arama ekranındadır. Kişilerin kimliği veya gerçek ilgi alanı benzerliği hakkında çıkarım yapılmaz.

## Deney protokolü

Beşli yol, beşli çevrim, ev ve altılı ağaç hedefleri ayrı tohumlu 30 düğümlü hostlarda denenir. Tam arama referansı ile öğrenilmiş 18 düğümlük aday havuzu karşılaştırılır. Referans eksikse recall hesaplanmaz. Taranan kısmi durumlar, toplam süre (GNN dahil), doğrulanmış sonuçlar ve recall raporlanır. Durum azalması her zaman toplam hızlanma değildir. Dar havuzdaki eksik eşleşmeler saklanmaz.

## Uygulama ve sınırlar

Yeni arama: 1.000 host düğümü, 10.000 kenar, 1–8 hedef düğümü. Varsayılan 150.000 durum ve 8 saniye; en fazla 2.000.000 durum ve 30 saniye; en fazla 2.000 döndürülen sonuç. Sınırda `complete=false` ve durma nedeni ile pozitiflerin doğrulanmış olduğu, kapsamın tamamlanmadığı bildirilir. Çok büyük genel arama uzaylarında üssel zorluk ortadan kalkmış sayılmaz.

Ana graf JSON veya metin bağlantı listesi olarak girilebilir. Hedef çizim veya bağlantı listesiyle düzenlenir. Hedef/host eşleştirmesi ve eksik/fazla kenarlar SVG üzerinde gösterilir. Sunucu localhost üzerinde, bağımlılıklar kurulduktan sonra çevrimdışı çalışır.

## Önceki motif sınıflandırıcısı

`MotifGNN`, altı sabit 1–4 düğümlü motif + diğer sınıfını öğrenir. Ayrı model/checkpoint ve ayrı deney tablolarıyla Hazır motifler ekranında korunur. Bu model serbest hedef aramasında kullanılmaz. Eski 45 düğüm/60.000 aday sınırı sadece bu ekrana aittir. Önceki MSE yerine cross entropy eğitimi, GAT boyut düzeltmesi ve havuzlama tutarlılığı korunmuştur.

## Doğrulama

Bağımsız VF2 ile özdeş eşleşme kümeleri; bütün küçük permütasyonları deneyen referansla minimum kenar farkları karşılaştırılır. Bağlantısız hedef, karışık etiketler, simetri, sabit merkez, boş host, 60.000'i aşan kombinasyon uzayı, bütçe/kapsam, gradyan ve checkpoint testleri vardır. Uygulama/API ve iki öğrenme yolu ayrı kontrol edilir. Güncel komut: `.venv/bin/python -m unittest discover -s tests -v`.
