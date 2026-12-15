import warnings
warnings.filterwarnings('ignore')  # Подавляем ConvergenceWarning

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, recall_score
from sklearn.utils.class_weight import compute_sample_weight

# 0. Создаём папку для графиков

GRAPH_DIR = 'graph'
if not os.path.exists(GRAPH_DIR):
    os.makedirs(GRAPH_DIR)
    print(f"Папка '{GRAPH_DIR}' создана.")
else:
    print(f"Папка '{GRAPH_DIR}' уже существует.")

# 1. Загрузка и разделение данных

df = pd.read_csv('seismic_clean.csv')
X = df.drop('class', axis=1)
y = df['class']

X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)


# 2. Масштабирование
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled   = scaler.transform(X_val)
X_test_scaled  = scaler.transform(X_test)

sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)


# 3. Perceptron

print("=== Perceptron ===")
perc = Perceptron(max_iter=1000, random_state=42, class_weight='balanced')
perc.fit(X_train_scaled, y_train)
y_pred_perc = perc.predict(X_test_scaled)

print(f"Accuracy: {accuracy_score(y_test, y_pred_perc):.4f}")
print(f"Recall (класс 1): {recall_score(y_test, y_pred_perc):.4f}")
print(classification_report(y_test, y_pred_perc))


# 4. MLPClassifier

print("\n=== MLPClassifier ===")

mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32),
    activation='relu',
    solver='adam',
    alpha=0.001,
    learning_rate_init=0.001,
    max_iter=1500,
    random_state=42
)
mlp.fit(X_train_scaled, y_train, sample_weight=sample_weights)
y_pred_mlp = mlp.predict(X_test_scaled)

print(f"Accuracy: {accuracy_score(y_test, y_pred_mlp):.4f}")
print(f"Recall (класс 1): {recall_score(y_test, y_pred_mlp):.4f}")
print(classification_report(y_test, y_pred_mlp))


# 5. Эксперименты


# 5.1. learning_rate_init
lr_values = [0.0001, 0.001, 0.01, 0.1]
lr_scores = []
for lr in lr_values:
    model = MLPClassifier(hidden_layer_sizes=(64, 32), solver='adam',
                          learning_rate_init=lr, max_iter=1500,
                          random_state=42)
    model.fit(X_train_scaled, y_train, sample_weight=sample_weights)
    lr_scores.append(accuracy_score(y_val, model.predict(X_val_scaled)))

plt.figure(figsize=(8, 4))
plt.plot(lr_values, lr_scores, 'bo-')
plt.xscale('log')
plt.xlabel('learning_rate_init')
plt.ylabel('Accuracy на валидации')
plt.title('Влияние коэффициента обучения')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'lr_plot.png'), dpi=150)
plt.show()

# 5.2. alpha
alpha_values = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
alpha_scores = []
for a in alpha_values:
    model = MLPClassifier(hidden_layer_sizes=(64, 32), solver='adam',
                          alpha=a, max_iter=1500,
                          random_state=42)
    model.fit(X_train_scaled, y_train, sample_weight=sample_weights)
    alpha_scores.append(accuracy_score(y_val, model.predict(X_val_scaled)))

plt.figure(figsize=(8, 4))
plt.plot(alpha_values, alpha_scores, 'ro-')
plt.xscale('log')
plt.xlabel('alpha (L2 penalty)')
plt.ylabel('Accuracy на валидации')
plt.title('Влияние регуляризации')
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'alpha_plot.png'), dpi=150)
plt.show()

# 5.3. solver
solvers = ['sgd', 'adam', 'lbfgs']
solver_scores = []
for s in solvers:
    model = MLPClassifier(hidden_layer_sizes=(64, 32), solver=s,
                          max_iter=1500, random_state=42)
    model.fit(X_train_scaled, y_train, sample_weight=sample_weights)
    solver_scores.append(accuracy_score(y_val, model.predict(X_val_scaled)))

plt.figure(figsize=(8, 4))
plt.bar(solvers, solver_scores, color=['blue', 'green', 'orange'])
plt.ylabel('Accuracy на валидации')
plt.title('Влияние оптимизатора')
plt.tight_layout()
plt.savefig(os.path.join(GRAPH_DIR, 'solver_plot.png'), dpi=150)
plt.show()

print("\nРезультаты по оптимизаторам:")
for s, sc in zip(solvers, solver_scores):
    print(f"{s}: {sc:.4f}")

print(f"\nВсе графики сохранены в папке '{GRAPH_DIR}':")
print(f" - {GRAPH_DIR}/lr_plot.png")
print(f" - {GRAPH_DIR}/alpha_plot.png")
print(f" - {GRAPH_DIR}/solver_plot.png")