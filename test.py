import csv
import os
import time

import numpy as np
import matplotlib.pyplot as plt

# ---------------- Параметры задачи ----------------
L = 2.0
P = 6000.0
E = 200e9
b = 0.1
h_balka = 0.1
c = E * b * h_balka ** 3
C = c / 12

xc = L / 2

# ---------------- Точное решение ----------------
A = np.array([
    [xc, -xc, -1],
    [1, -1, 0],
    [0, L, 1]
], dtype=float)

rhs = np.array([
    (P / (4 * C)) * (L * xc ** 2 - xc ** 3 / 3) - (P / (12 * C)) * xc ** 3,
    (P / (4 * C)) * (2 * L * xc - xc ** 2) - (P / (4 * C)) * xc ** 2,
    -(P / (4 * C)) * (L ** 3 - L ** 3 / 3)
], dtype=float)

sol = np.linalg.solve(A, rhs)
A1 = sol[0]
B1 = sol[1]
B2 = sol[2]
A2 = 0.0


def u_exact(x):
    if x <= L / 2:
        return (P / (12 * C)) * x ** 3 + A1 * x + A2
    else:
        return (P / (4 * C)) * (L * x ** 2 - x ** 3 / 3) + B1 * x + B2


# ---------------- Правая часть уравнения ----------------
def f(x):
    if x <= xc:
        return (6 * P / (c)) * x
    else:
        return (6 * P / (c)) * (L - x)


# ---------------- Прогонка ----------------
def progonka(a, b, c, d):
    n = len(d)
    c_ = np.zeros(n - 1)
    d_ = np.zeros(n)

    # Прямой ход
    c_[0] = c[0] / b[0]
    d_[0] = d[0] / b[0]
    for i in range(1, n - 1):
        denom = b[i] - a[i] * c_[i - 1]
        c_[i] = c[i] / denom
        d_[i] = (d[i] - a[i] * d_[i - 1]) / denom
    d_[-1] = (d[-1] - a[-1] * d_[-2]) / (b[-1] - a[-1] * c_[-2])

    # Обратный ход
    x = np.zeros(n)
    x[-1] = d_[-1]
    for i in reversed(range(n - 1)):
        x[i] = d_[i] - c_[i] * x[i + 1]

    return x


# ---------------- МКЭ ----------------
def mke_solution(N):
    x_nodes = np.linspace(0, L, N + 1)
    h = x_nodes[1] - x_nodes[0]

    K = np.zeros((N + 1, N + 1))
    F = np.zeros(N + 1)

    # Локальная матрица жесткости для линейного элемента
    Ke = (1 / h) * np.array([[1, -1],
                             [-1, 1]])

    for i in range(N):
        xi, xj = x_nodes[i], x_nodes[i + 1]
        h_elem = xj - xi

        # Проверяем, пересекает ли элемент центр балки
        if xi < xc < xj:
            h1 = xc - xi
            h2 = xj - xc

            f0 = f(xi)
            f_c = f(xc)
            f1 = f(xj)

            # Левая часть
            Fe_left = np.zeros(2)
            Fe_left[0] = - (h1 / 6) * (2 * f0 + f_c)
            Fe_left[1] = - (h1 / 6) * (f0 + 2 * f_c)

            # Правая часть
            Fe_right = np.zeros(2)
            Fe_right[0] = - (h2 / 6) * (2 * f_c + f1)
            Fe_right[1] = - (h2 / 6) * (f_c + 2 * f1)

            Fe = Fe_left + Fe_right
            K[i:i + 2, i:i + 2] += Ke
            F[i:i + 2] += Fe
            continue

        # Элемент полностью слева или справа
        f0 = f(xi)
        f1 = f(xj)
        Fe = np.zeros(2)
        Fe[0] = - h_elem / 6 * (2 * f0 + f1)
        Fe[1] = - h_elem / 6 * (f0 + 2 * f1)

        K[i:i + 2, i:i + 2] += Ke
        F[i:i + 2] += Fe

    # Учет условий Дирихле
    K[0, :] = 0
    K[:, 0] = 0
    K[0, 0] = 1
    F[0] = 0

    K[-1, :] = 0
    K[:, -1] = 0
    K[-1, -1] = 1
    F[-1] = 0

    n_internal = N - 1
    u = np.zeros(N + 1)

    if n_internal == 1:
        # Только один внутренний узел, решаем напрямую
        u[1] = F[1] / K[1, 1]
    elif n_internal > 1:
        a = np.diag(K[1:-1, :-2])  # поддиагональ
        b = np.diag(K[1:-1, 1:-1])  # диагональ
        c = np.diag(K[1:-1, 2:])  # наддиагональ
        d = F[1:-1]
        u_internal = progonka(a, b, c, d)
        u[1:-1] = u_internal

    u[0] = 0
    u[-1] = 0
    return x_nodes, u, K


def create_folders():
    for folder in ['tables', 'graphics', 'report']:
        os.makedirs(folder, exist_ok=True)


create_folders()

# ---------------- Сохранение матрицы жесткости в формате LaTeX ----------------
_, _, K5 = mke_solution(5)


def save_matrix_latex(matrix, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(r"\begin{tabular}{" + "c" * len(matrix[0]) + "}\n")
        f.write(r"\toprule" + "\n")
        for row in matrix:
            formatted_row = " & ".join([f"{x:.5e}" for x in row])
            f.write(formatted_row + r" \\" + "\n")
        f.write(r"\bottomrule" + "\n")
        f.write(r"\end{tabular}")


save_matrix_latex(K5, 'tables/K_N5.tex')
print("Матрица жесткости для N=5 сохранена в tables/K_N5.tex")

# ---------------- Расчеты ошибок, μ(K) и времени ----------------
N_list = [2, 4, 8, 16, 32, 64, 128]
Q = 10000
x_dense = np.linspace(0, L, Q)

results = []

prev_err_inf = None
prev_err_L2 = None

for N in N_list:
    start = time.time()
    xh, uh, K = mke_solution(N)
    end = time.time()
    t_sol = end - start

    # Интерполяция на плотную сетку для вычисления ошибок
    uh_dense = np.interp(x_dense, xh, uh)
    uex_dense = np.array([u_exact(xi) for xi in x_dense])

    # Относительные ошибки
    err_inf = np.max(np.abs(uex_dense - uh_dense)) / np.max(np.abs(uex_dense))
    err_L2 = np.sqrt(np.sum((uex_dense - uh_dense) ** 2) / np.sum(uex_dense ** 2))
    mu_K = np.linalg.cond(K)

    # Порядки сходимости
    if prev_err_inf is None:
        R_inf = '-'
        R_L2 = '-'
    else:
        R_inf = np.log2(prev_err_inf / err_inf)
        R_L2 = np.log2(prev_err_L2 / err_L2)

    prev_err_inf = err_inf
    prev_err_L2 = err_L2

    # Сохраняем результаты
    results.append({
        'N': N,
        'err_inf': err_inf,
        'R_inf': R_inf,
        'err_L2': err_L2,
        'R_L2': R_L2,
        'mu_K': mu_K,
        'time': t_sol
    })

    # Сохраняем график для каждого N
    plt.figure(figsize=(10, 5))
    plt.plot(x_dense, uex_dense, 'k-', lw=2, label='Точное')
    plt.plot(xh, uh, 'ro--', label=f'МКЭ N={N}')
    plt.xlabel('x')
    plt.ylabel('u(x)')
    plt.title(f'Трёхточечный изгиб балки, N={N}')
    plt.grid(True)
    plt.legend()
    plt.savefig(f'graphics/solution_{N}.png')
    plt.close()


# ---------------- Сохранение таблицы результатов в формате LaTeX ----------------
def save_results_latex(results, filename):
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(r"\begin{tabular}{ccccccc}" + "\n")
        f.write(r"\toprule" + "\n")
        f.write(
            r"$N$ & $\|Er\|_{\infty}$ & $R_{\infty}$ & $\|Er\|_{L_2}$ & $R_{L_2}$ & $\mu(K)$ & $t_{sol}(s)$ \\" + "\n")
        f.write(r"\midrule" + "\n")

        for r in results:
            line = (
                    f"{r['N']} & "
                    f"{r['err_inf']:.5e} & "
                    f"{r['R_inf'] if isinstance(r['R_inf'], str) else f'{r['R_inf']:.2f}'} & "
                    f"{r['err_L2']:.5e} & "
                    f"{r['R_L2'] if isinstance(r['R_L2'], str) else f'{r['R_L2']:.2f}'} & "
                    f"{r['mu_K']:.5e} & "
                    f"{r['time']:.5e} "
                    r"\\" + "\n"
            )
            f.write(line)

        f.write(r"\bottomrule" + "\n")
        f.write(r"\end{tabular}")


save_results_latex(results, 'tables/results.tex')
print("Таблица результатов сохранена в tables/results.tex")

# ---------------- Генерация TeX-отчета ----------------
graphics_path = "../graphics"  # на уровень выше относительно report/
tables_path = "../tables"

report_tex = r"""
\documentclass[12pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[russian]{babel}
\usepackage{amsmath, amssymb, amsfonts}
\usepackage{graphicx}
\usepackage{geometry}
\geometry{left=2cm,right=2cm,top=2cm,bottom=2cm}
\usepackage{float}
\usepackage{booktabs}   % для красивых таблиц

\title{Лабораторная работа: Трёхточечный изгиб балки}
\author{Выполнил: Радустов Александр, 25153, Вариант 3}
\date{\today}

\begin{document}
\maketitle

\section*{Постановка задачи}
Решалась задача о трёхточечном изгибе балки со следующими параметрами:

\[
\begin{aligned}
C(x) &= 1, \\
f(x) &= k(x) = \frac{12 M(x)}{E b h^3}, & k(x) &\text{ --- кривизна}, \\
M(x) &= 
\begin{cases}
\dfrac{P x}{2}, & x \in [0, L/2) \\
\dfrac{P (L - x)}{2}, & x \in [L/2, L]
\end{cases}, \\
L &= 2~\text{м}, & P &= 6000~\text{Н}, \\
E &= 200~\text{ГПа}, & b &= 0.1~\text{м}, & h &= 0.1~\text{м}
\end{aligned}
\]

Краевые условия:
\[
u(0) = 0, \quad u(L) = 0
\]

\section*{Выводы}
Был изучен метод конечных элементов. Код написан согласно теории, приложенной к заданию. Также был изучен метод прогонки для решения 3-диагональной СЛАУ.
\begin{enumerate}
\item Арифметическая сложность алгоритма: $O(N)$ для трёхдиагональной системы при $N$ линейных элементов. Так как $N$ элементов дает матрицу размера $N+1$ на $N+1$. Каждый из $N$ элементов вносит вклад в 2 на 2 подматрицу, что эквивалентно 4N операций. Общий итог О(N), далее сложность зависит от того как решать СЛАУ.
\item Способ нумерации элементов влияет на эффективность сборки и разреженность глобальной матрицы. То есть при плохой нумерации, к примеру, теряем трехдиагональную структуру и повышаем вычислительную сложность. 
\item При использовании $n$ квадратичных элементов глобальная СЛАУ увеличивается примерно в 2 раза по числу неизвестных, вычислительная сложность до $O((2N)^2)$. Матрица получается уже 5-диагональной. Так как Для N квадратичных элементов получается 2N + 1 узлов (без учета дублирования)
\item Если невозможно аналитически вычислить интегралы, то их можно вычислять численно.
\end{enumerate}

\section*{Матрица жесткости для N=5}
\begin{table}[H]
\centering
\input{""" + os.path.join(tables_path, "K_N5.tex").replace("\\", "/") + r"""}
\end{table}

\section*{Графики}
"""

# ---------------- Вставка графиков ----------------
for r in results:
    report_tex += rf"""
\begin{{figure}}[H]
\centering
\includegraphics[width=0.8\textwidth]{{{os.path.join(graphics_path, f'solution_{r["N"]}.png').replace("\\", "/")}}}
\caption{{Сравнение точного и приближенного решений при $N={r['N']}$}}
\end{{figure}}
"""

# ---------------- Таблица результатов ----------------
report_tex += r"""
\section*{Таблица результатов}
\begin{table}[H]
\centering
\input{""" + os.path.join(tables_path, "results.tex").replace("\\", "/") + r"""}
\end{table}


\end{document}
"""

# ---------------- Сохраняем TeX ----------------
with open("report/report.tex", "w", encoding="utf-8") as f:
    f.write(report_tex)

print("TeX-отчет успешно сгенерирован в report/report.tex")