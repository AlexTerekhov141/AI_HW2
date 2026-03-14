## IT Level Classification PoC (junior / middle / senior)

Небольшой PoC: по резюме с hh.ru автоматически определить уровень разработчика.

### Что делает
- **Фильтрует** резюме IT‑разработчиков по названию должности.
- **Формирует целевую переменную `y`**: `junior / middle / senior` по названию должности и/или опыту.
- **Строит график баланса классов**.
- **Обучает классификатор** по признакам резюме (зарплата, город, возраст, опыт, навыки).
- **Печатает classification report** и сохраняет артефакты (модель, метрики, графики).

### Запуск
Из корня репозитория:

```bash
python it_level_poc/preprocess.py AI_Hw/hh.csv -o it_level_poc/data
python it_level_poc/train.py it_level_poc/data/processed -o it_level_poc/resources
```

### Результаты
- `it_level_poc/data/processed/`:
  - `X.csv` — подготовленные признаки
  - `y.csv` — метки классов
- `it_level_poc/resources/`:
  - `model.pkl` — обученная модель
  - `classification_report.txt` — отчёт по качеству
  - `plots/class_balance.png` — баланс классов

