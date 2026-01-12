import numpy as np
import matplotlib.pyplot as plt

# ---------------- Параметры балки ----------------
L = 2.0       # длина балки, м
P = 6000.0    # сила, Н
E = 200e9     # модуль Юнга, Па
b = 0.1       # ширина, м
h = 0.1       # высота, м
C = E * b * h**3 / 12  # жёсткость сечения

# ---------------- Координата центра балки ----------------
xc = L / 2

# ---------------- Составляем систему для констант ----------------
A = np.array([
    [xc, -xc, -1],                                    # u1(xc) = u2(xc)
    [1, -1, 0],                                       # u1'(xc) = u2'(xc)
    [0, L, 1]                                         # u2(L) = 0
], dtype=float)

rhs = np.array([
    (P/(4*C))*(L*xc**2 - xc**3/3) - (P/(12*C))*xc**3,  # u1(xc) - u2(xc) = 0
    (P/(4*C))*(2*L*xc - xc**2) - (P/(4*C))*xc**2,      # u1'(xc) - u2'(xc) = 0
    -(P/(4*C))*(L**3 - L**3/3)                        # u2(L) = 0
], dtype=float)

# ---------------- Решаем систему ----------------
sol = np.linalg.solve(A, rhs)
A1 = sol[0]
B1 = sol[1]
B2 = sol[2]
A2 = 0.0

# ---------------- Функция точного решения ----------------
def u_exact(x):
    if x <= L/2:
        return (P/(12*C))*x**3 + A1*x + A2
    else:
        return (P/(4*C))*(L*x**2 - x**3/3) + B1*x + B2

# ---------------- Построение графика ----------------
# Создаем массив точек по длине балки
x = np.linspace(0, L, 1000)
u = np.array([u_exact(xi) for xi in x])

# Создаем график
plt.figure(figsize=(12, 6))
plt.plot(x, u, 'b-', linewidth=2, label='Точное решение u(x)')

# Отмечаем точку приложения силы
plt.plot(xc, u_exact(xc), 'ro', markersize=8, label=f'Точка приложения силы (x={xc} м)')

# Отмечаем опоры
plt.plot(0, 0, 'ks', markersize=10, label='Опора (x=0)')
plt.plot(L, 0, 'ks', markersize=10, label=f'Опора (x={L} м)')

# Настройка графика
plt.xlabel('Координата x, м', fontsize=12)
plt.ylabel('Прогиб u(x), м', fontsize=12)
plt.title('Точное решение задачи о трехточечном изгибе балки', fontsize=14)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=10)

# Добавляем значения параметров на график
param_text = f'Параметры: L={L} м, P={P} Н, E={E/1e9} ГПа, b={b} м, h={h} м'
plt.text(0.02, 0.95, param_text, transform=plt.gca().transAxes,
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontsize=10)

# Проверяем краевые условия
print(f"Проверка краевых условий:")
print(f"u(0) = {u_exact(0):.2e} м (должно быть 0)")
print(f"u(L) = {u_exact(L):.2e} м (должно быть 0)")
print(f"Максимальный прогиб (в центре): u({xc}) = {u_exact(xc):.6f} м = {u_exact(xc)*1000:.2f} мм")

plt.tight_layout()
plt.show()