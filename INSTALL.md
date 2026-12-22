# Kurulum ve çalıştırma

Python 3.9–3.12 ve pip gerekir. Bu proje için `.venv` ortamı kurulmuştur. Finder'dan **Sunumu Başlat.command** dosyasına çift tıklayın; terminali açık bırakın.

Yeni bilgisayarda proje klasöründe:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m src.train --epochs 100
.venv/bin/python app.py --open
```

GIN için torch-scatter veya torch-sparse derlemesi gerekmez. Apple Silicon üzerinde bu projede Python 3.9.6, PyTorch 2.8.0 ve PyG 2.6.1 kullanıldı. Kurulumdan sonra internet gerekmeksizin çalışır.

Adres: http://127.0.0.1:8765. Sunucuyu durdurmak için terminalde Ctrl+C. Port doluysa mevcut uygulamayı kullanın veya `.venv/bin/python app.py --port 8766 --open` çalıştırın.

`No module named torch` hatasında `.venv/bin/python` kullandığınızı kontrol edin. Eğitilmiş model yoksa arayüzde **Model eğitimi** bölümünden eğitin; kesin arama model olmadan da çalışır. Bağımlılıklar yoksa önce kurulum komutunu çalıştırın. GUI/Tk bağımlılığı bu tarayıcı arayüzü için gerekli değildir.

Yeni serbest hedef aramasının modelini ayrı eğitmek için:

```bash
.venv/bin/python -m src.query_model
.venv/bin/python demo.py --search
```

Arayüzde Model eğitimi sayfasının üst kısmı arama modeline, alt kısmı önceki hazır motif sınıflandırıcısına aittir. İki checkpoint de proje içinde hazır bulunur.
