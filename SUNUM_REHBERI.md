# Hocanın tarifine uygun uygulamalı anlatım

Uygulamayı açıp **Örnek alt graf ara** ekranından başlayın. **Sunum modu** daha geniş gösterim sağlar.

1. **Hedefi gösterin:** “Hocam, arayacağım örnek alt grafı burada kendim çiziyorum. Hazır üçgen listesine bağlı değilim.” Ev şekli seçin; iki düğüme tıklayıp ek bir kenar ekleyerek şekli değiştirin.
2. **Ana grafı verin:** Kontrollü örnekle başlayabilir, sonra rastgele veya kendi dosyanızı kullanabilirsiniz. Kontrollü örnekte hedef yapılar bilerek yerleştirilir; bunun bağımsız deney olmadığını belirtin.
3. **Özdeş arama:** Yöntem tam kapsamlı, kenar farkı 0. “Düğüm isimleri farklı olsa da bağlantı düzeninin aynısını arıyorum.” Bir sonuca tıklayıp hedef → ana graf düğüm eşleştirmesini gösterin. Sonuçtaki “Tam kapsam” bilgisine bakın.
4. **Yaklaşık benzerlik:** Kenar farkını 1 yapıp yeniden arayın. “Bir eksik veya fazla kenara izin veriyorum. Düğümleri en iyi biçimde eşleştirdikten sonraki farkı sayıyorum.” Yalnız benzerler filtresiyle bir sonuca tıklayın; kesik ve sarı bağlantıları gösterin.
5. **GNN'nin rolü:** Model eğitimi ekranındaki **arama modelini** gösterin. “Bu model ana graf ile hedefi GIN katmanlarıyla kodlayıp hangi düğümlerin aday olarak önce denenmesi gerektiğini öğreniyor. Altı sınıflı eski motif modeli bu işten ayrı.” Eğitim/doğrulama eğrisi ve ayrı test ortalama AP değerini gösterin. AP'nin arama recall'ı olmadığını söyleyin.
6. **Durum uzayını daraltın:** GNN yönlendirmeli yöntem, havuz 0. “Bütün düğümler duruyor, sadece sıra değişiyor.” Sonra havuzu 18 yapın: “Şimdi modelin düşük puanladığı düğümleri dışarıda bırakıyorum; daha az durum incelenebilir ama eşleşme kaçabilir.” Sarı kapsam uyarısını gösterin.
7. **Ölçüm:** Deney sonuçlarından arama deneylerini çalıştırın. Durum sayısı, GNN maliyeti dahil süre ve recall'ı birlikte okuyun. Bazı örneklerde bütün eşleşmeler korunurken altılı ağaçta dar havuz eşleşme kaçırabilir. Az durum her zaman daha kısa toplam süre demek değildir.
8. **Sosyal ağ:** Kişi çevrelerinde A için arayın. A ve D aynı merkezli çevre yapısına sahiptir. “İsimler veya ilgi alanları değil, merkez kişi etrafındaki bağlantı düzeni karşılaştırılıyor.” Merkez düğümün eşleştirmede sabit tutulduğunu açıklayın.

## Sınırlara verilecek yanıt

“Bu bir sınırsız genel çözüm değil. Ana graf 1.000 düğüm/10.000 kenar, hedef 8 düğümle sınırlı. Bağlantı düzeni indüklenmiş ve yönsüz. Benzerlik, aynı sayıda düğüm için kenar ekleme/silme sayısı. Zaman/durum sınırı veya dar havuz olursa tam kapsam iddiasında bulunmuyorum. Model yönlendiriyor, sonuçların bağlantıları ayrıca doğrulanıyor.”

Üçgen aramasını genel alt graf izomorfizmasıyla aynı karmaşıklıkta anlatmayın. “Her grafı kusursuz çözdüm”, “GNN her zaman daha hızlı” veya “50 puan garantili” demeyin. Ödev notunu öğretim elemanı belirler.
