import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# 1. Читаем файл, пропуская шапку с комментариями (%) и строки @attribute
# Находим строку, с которой начинаются данные
with open('seismic-bumps.arff', 'r') as f:
    lines = f.readlines()

# Ищем индекс строки @data
data_start = 0
for i, line in enumerate(lines):
    if line.strip().lower() == '@data':
        data_start = i + 1
        break

# Читаем только данные
df = pd.read_csv('seismic-bumps.arff', skiprows=data_start, header=None)

# Задаем названия колонок вручную (из шапки файла)
cols = [
    'seismic', 'seismoacoustic', 'shift', 'genergy', 'gpuls', 'gdenergy',
    'gdpuls', 'ghazard', 'nbumps', 'nbumps2', 'nbumps3', 'nbumps4',
    'nbumps5', 'nbumps6', 'nbumps7', 'nbumps89', 'energy', 'maxenergy', 'class'
]
df.columns = cols

# 2. Кодируем текстовые признаки (a,b,c,d -> 0,1,2,3)
le = LabelEncoder()
for col in ['seismic', 'seismoacoustic', 'shift', 'ghazard']:
    df[col] = le.fit_transform(df[col])

# 3. Отделяем признаки (X) от целевой переменной (y)
X = df.drop('class', axis=1)
y = df['class']

# Сохраняем подготовленные данные
df.to_csv('seismic_clean.csv', index=False)

print("Данные загружены и очищены!")
print(f"Размер: {df.shape}")
print(f"Распределение классов:\n{y.value_counts()}")