# Heart Disease — noldan yozilgan Random Forest

Random Forest algoritmini NumPy’da noldan yozib, scikit-learn varianti bilan taqqosladim. Ustiga yurak kasalligi xavfini bashorat qiladigan va sababini SHAP orqali ko‘rsatadigan Streamlit ilova qurdim.

> O‘quv loyihasi. Tashxis qo‘yish uchun mo‘ljallanmagan.

![Bashorat sahifasi](rasmlar/bashorat.png)

## Natijalar

920 bemor, 5 bo‘lakli kross-validatsiya (o‘rtacha ± standart og‘ish). Ikkala modelda sozlamalar bir xil: 100 ta daraxt, chuqurlik 10, har bo‘linishda 4 ta belgi.

| Metrika | Noldan yozilgan | scikit-learn |
|---|---|---|
| Accuracy | 0.811 ± 0.012 | 0.804 ± 0.021 |
| Precision | 0.813 ± 0.015 | 0.811 ± 0.025 |
| Recall | 0.857 ± 0.038 | 0.845 ± 0.033 |
| F1 | 0.833 ± 0.014 | 0.827 ± 0.019 |
| ROC-AUC | 0.877 ± 0.014 | 0.875 ± 0.018 |

Farq standart og‘ish ichida, ya’ni ikkala model amalda teng. Ilovadagi raqamlar bitta 80/20 bo‘linishda olingan, shuning uchun jadvaldan farq qiladi.

## Ishga tushirish

```bash
pip install -r requirements.txt
streamlit run app.py     # ilova
python evaluate.py       # jadvaldagi natijalar
```

## Tuzilma

| Fayl | Vazifasi |
|---|---|
| `scratch_rf.py` | Qaror daraxti va Random Forest: entropiya, information gain, bootstrap, ovoz berish |
| `data.py` | Ma’lumotni o‘qish, kodlash, bo‘sh joylarni to‘ldirish |
| `models.py` | Ikkala modelning umumiy sozlamalari |
| `evaluate.py` | 5 bo‘lakli kross-validatsiya |
| `app.py` | Streamlit ilova: bashorat, taqqoslash, daraxt ko‘rinishi |

## Muhim qarorlar

- Bo‘sh qiymatlar faqat train qismining medianasi bilan to‘ldiriladi, test ma’lumoti o‘qitishga sizib o‘tmaydi.
- Xolesterini 0 bo‘lgan 172 ta yozuv bo‘sh qiymat deb olinadi, chunki bunday natija bo‘lishi mumkin emas.

## Cheklovlar

- `ca` ustunining 66%, `thal` ustunining 53% qiymati yo‘q.
- Ma’lumot to‘rtta shifoxonadan olingan, modelni boshqa shifoxonada sinab ko‘rmaganman.

## Ma’lumot

[UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease): Janosi, Steinbrunn, Pfisterer, Detrano. CC BY 4.0.

Muallif: [Sarvar Safarboyev](https://github.com/sarvarsafarboyev)
