# Современные методы вычислительной математики и механики, 1 семестр, 2021 г.
# Лабораторная работа 2. Методы решения бигармонических уравнений: Метод КНК.
# Решение задачи через глобальную СЛАУ.
###########################
import numpy as np
import math

#Базис: Chebyshev или Monoms
Basis = 'Monoms'
N_degree = 5 # степень аппроксимирующего полинома
N_colloc = N_degree + 1 # количество точек коллокации
N_eq = N_colloc + 4 # Количество уравнений в локальной матрице

X0 = 0.0
X1 = 1.0
if(Basis == 'Monoms'):
    y_ = np.linspace(-1., 1., N_colloc+2)

# функция нагрузки
def f(x):
    return (x**4 + 14*x**3 + 49*x**2 + 32*x - 12)*np.exp(x)

# Точное решение
def u_exact(x):
    u = x**2*(1-x)**2*math.exp(x)
    return u

def boundary_func(x):
    return 0

def der_boundary_func(x):
    return 0

def polynomial(degree, y):
    if (Basis == 'Monoms'):
        return y ** degree

def der1_polynomial(degree, y):
    if (Basis == 'Monoms'):
        if (degree >= 1):
            return degree * y ** (degree - 1)
        else:
            return 0

def der2_polynomial(degree, y):
    if (Basis == 'Monoms'):
        if (degree >= 2):
            return degree * (degree - 1) * y ** (degree - 2)
        else:
            return 0

def der3_polynomial(degree, y):
    if (Basis == 'Monoms'):
        if (degree >= 3):
            return degree * (degree - 1) * (degree - 2) * y ** (degree - 3)
        else:
            return 0

def der4_polynomial(degree, y):
    if (Basis == 'Monoms'):
        if (degree >= 4):
            return degree * (degree - 1) * (degree - 2) * (degree - 3) * y ** (degree - 4)
        else:
            return 0

# Вычисление решения по найденным коэффициентам
def u(x, Matrix, GlobalNodes):
    # переход в локальную систему
    h = (GlobalNodes[1] - GlobalNodes[0]) / 2

    if (x == X0):
        cell_id = 0
    elif (x == X1):
        cell_id = len(GlobalNodes) - 2
    else:
        cell_id = int(x // (2 * h))

    x_c = (GlobalNodes[cell_id] + GlobalNodes[cell_id + 1]) / 2
    y = (x - x_c) / h  # перешли в локальную систему в нужной ячейке
    # вычисляем значение искомой функции в точке y
    ans = sum([Matrix[cell_id, i] * polynomial(i, y) for i in range(N_degree + 1)])
    return ans


def qr_householder(A):
    A = A.copy()
    m, n = A.shape
    Q = np.eye(m)

    for k in range(n):
        x = A[k:, k]
        norm_x = np.linalg.norm(x)
        if norm_x == 0:
            continue
        v = x.copy()
        v[0] += np.copysign(norm_x, x[0])
        v /= np.linalg.norm(v)

        # обновляем нижнюю-right часть
        A[k:, k:] -= 2 * np.outer(v, v @ A[k:, k:])
        # обновляем Q полностью
        Q[k:, :] -= 2 * np.outer(v, v @ Q[k:, :])

    R = np.triu(A[:n, :])
    Q = Q.T[:, :n]  # оставляем только m×n часть Q
    return Q, R

def set_Global_Matrix(N_cells, GlobalNodes):
    GlobalMatrix = np.zeros((N_eq * N_cells, (N_degree + 1) * N_cells))
    GlobalVector = np.zeros(N_eq * N_cells)

    step = GlobalNodes[1] - GlobalNodes[0]

    # Уравнения в левой ячейке
    # граничные условия
    GlobalMatrix[0, 0:N_degree + 1] = [polynomial(j, y_[0]) for j in range(N_degree + 1)]
    GlobalMatrix[1, 0:N_degree + 1] = [der1_polynomial(j, y_[0]) for j in range(N_degree + 1)]
    GlobalVector[0] = boundary_func(X0)
    GlobalVector[1] = (step / 2) * der_boundary_func(X0)

    # условия согласования
    GlobalMatrix[N_eq - 2, 0:N_degree + 1] = [polynomial(j, y_[-1]) + der1_polynomial(j, y_[-1]) for j in
                                              range(N_degree + 1)]
    GlobalMatrix[N_eq - 1, 0:N_degree + 1] = [der2_polynomial(j, y_[-1]) + der3_polynomial(j, y_[-1]) for j in
                                              range(N_degree + 1)]
    GlobalVector[N_eq - 2] = 0
    GlobalVector[N_eq - 1] = 0
    GlobalMatrix[N_eq - 2, 1 * (N_degree + 1): 2 * (N_degree + 1)] = [
        -(polynomial(j, y_[0]) + der1_polynomial(j, y_[0])) for j in range(N_degree + 1)]
    GlobalMatrix[N_eq - 1, 1 * (N_degree + 1): 2 * (N_degree + 1)] = [
        - (der2_polynomial(j, y_[0]) + der3_polynomial(j, y_[0])) for j in range(N_degree + 1)]

    # условия коллокации
    xc = (GlobalNodes[0] + GlobalNodes[1]) / 2
    x = np.array([y_[i] * step / 2 + xc for i in range(1, N_colloc + 1)])
    for i in range(2, N_colloc + 2):
        GlobalMatrix[i][4:N_degree + 1] = [der4_polynomial(j, y_[i - 1]) for j in range(4, N_degree + 1)]
        # правая часть в точках коллокации
    GlobalVector[2: N_colloc + 2] = (step / 2) ** 4 * f(x)

    # Уравнения в правой ячейке
    index = (N_cells - 1) * N_eq
    index_row = (N_cells - 1) * (N_degree + 1)
    # условия согласования
    GlobalMatrix[index, index_row + 0: index_row + N_degree + 1] = [polynomial(j, y_[0]) - der1_polynomial(j, y_[0]) for
                                                                    j in range(N_degree + 1)]
    GlobalMatrix[index + 1, index_row + 0: index_row + N_degree + 1] = [
        der2_polynomial(j, y_[0]) - der3_polynomial(j, y_[0]) for j in range(N_degree + 1)]
    GlobalVector[index + 0] = 0
    GlobalVector[index + 1] = 0
    GlobalMatrix[index, index_row - 1 * (N_degree + 1): index_row - 0 * (N_degree + 1)] = [
        -(polynomial(j, y_[-1]) - der1_polynomial(j, y_[-1])) for j in range(N_degree + 1)]
    GlobalMatrix[index + 1, index_row - 1 * (N_degree + 1): index_row - 0 * (N_degree + 1)] = [
        - (der2_polynomial(j, y_[-1]) - der3_polynomial(j, y_[-1])) for j in range(N_degree + 1)]

    # краевые условия
    GlobalMatrix[index + N_eq - 2, index_row + 0: index_row + N_degree + 1] = [polynomial(j, y_[-1]) for j in
                                                                               range(N_degree + 1)]
    GlobalMatrix[index + N_eq - 1, index_row + 0: index_row + N_degree + 1] = [der1_polynomial(j, y_[-1]) for j in
                                                                               range(N_degree + 1)]
    GlobalVector[index + N_eq - 2] = boundary_func(X1)
    GlobalVector[index + N_eq - 1] = (step / 2) * der_boundary_func(X1)

    step = GlobalNodes[1] - GlobalNodes[0]
    # условия коллокации
    xc = (GlobalNodes[N_cells - 1] + GlobalNodes[N_cells]) / 2
    x = np.array([y_[i] * step / 2 + xc for i in range(1, N_colloc + 1)])
    for i in range(2, N_colloc + 2):
        GlobalMatrix[index + i][index_row + 4:index_row + N_degree + 1] = [der4_polynomial(j, y_[i - 1]) for j in
                                                                           range(4, N_degree + 1)]
        # правая часть в точках коллокации
    GlobalVector[index + 2:index + N_colloc + 2] = (step / 2) ** 4 * f(x)

    # Уравнения во внутренних ячейках
    for i_cell in range(1, N_cells - 1):
        index = (i_cell) * N_eq
        index_row = (i_cell) * (N_degree + 1)

        # условия согласования
        GlobalMatrix[index, index_row + 0: index_row + N_degree + 1] = [polynomial(j, y_[0]) - der1_polynomial(j, y_[0])
                                                                        for j in range(N_degree + 1)]
        GlobalMatrix[index + 1, index_row + 0: index_row + N_degree + 1] = [
            der2_polynomial(j, y_[0]) - der3_polynomial(j, y_[0]) for j in range(N_degree + 1)]
        GlobalVector[index + 0] = 0
        GlobalVector[index + 1] = 0
        GlobalMatrix[index, index_row - 1 * (N_degree + 1): index_row - 0 * (N_degree + 1)] = [
            -(polynomial(j, y_[-1]) - der1_polynomial(j, y_[-1])) for j in range(N_degree + 1)]
        GlobalMatrix[index + 1, index_row - 1 * (N_degree + 1): index_row - 0 * (N_degree + 1)] = [
            - (der2_polynomial(j, y_[-1]) - der3_polynomial(j, y_[-1])) for j in range(N_degree + 1)]

        # условия согласования
        GlobalMatrix[index + N_eq - 2, index_row + 0: index_row + N_degree + 1] = [
            polynomial(j, y_[-1]) + der1_polynomial(j, y_[-1]) for j in range(N_degree + 1)]
        GlobalMatrix[index + N_eq - 1, index_row + 0: index_row + N_degree + 1] = [
            der2_polynomial(j, y_[-1]) + der3_polynomial(j, y_[-1]) for j in range(N_degree + 1)]
        GlobalVector[index + N_eq - 2] = 0
        GlobalVector[index + N_eq - 1] = 0
        GlobalMatrix[index + N_eq - 2, index_row + 1 * (N_degree + 1): index_row + 2 * (N_degree + 1)] = [
            -(polynomial(j, y_[0]) + der1_polynomial(j, y_[0])) for j in range(N_degree + 1)]
        GlobalMatrix[index + N_eq - 1, index_row + 1 * (N_degree + 1): index_row + 2 * (N_degree + 1)] = [
            - (der2_polynomial(j, y_[0]) + der3_polynomial(j, y_[0])) for j in range(N_degree + 1)]

        step = GlobalNodes[1] - GlobalNodes[0]
        # условия коллокаций
        # правая часть в точках коллокации
        xc = (GlobalNodes[i_cell] + GlobalNodes[i_cell + 1]) / 2
        x = np.array([y_[i] * step / 2 + xc for i in range(1, N_colloc + 1)])
        for i in range(2, N_colloc + 2):
            GlobalMatrix[index + i][index_row + 4:index_row + N_degree + 1] = [der4_polynomial(j, y_[i - 1]) for j in
                                                                               range(4, N_degree + 1)]
        GlobalVector[index + 2:index + N_colloc + 2] = (step / 2) ** 4 * f(x)
    return GlobalMatrix, GlobalVector

def Global_matrix_solution(N_cells):
    step = (X1 - X0) / N_cells
    # Создаем массив узлов (границы ячеек)
    GlobalNodes = np.linspace(X0, X1, N_cells + 1, endpoint=True)

    GlobalMatrix, GlobalVector = set_Global_Matrix(N_cells, GlobalNodes)

    Q, R = qr_householder(GlobalMatrix)
    ans = np.dot(np.linalg.inv(R), np.dot(Q.T, GlobalVector))

    CoeffMatrix = np.zeros((N_cells, N_degree + 1))

    for i in range(N_cells):
        CoeffMatrix[i] = ans[i * (N_degree + 1):(i + 1) * (N_degree + 1)]

    Cond_A = np.linalg.cond(GlobalMatrix)

    return CoeffMatrix, GlobalNodes, Cond_A, GlobalMatrix, GlobalVector


# Отрисовка решения
def plot_solution(Solution):
    # достаточно мелкая сетка, для сравнения решений и отрисовки
    X_cor = np.arange(X0, X1, 0.01)
    # значение численного решения сетке
    u_ = np.array([u(i, Solution[0], Solution[1]) for i in X_cor])
    # значение точного решения на сетке
    u_ex = np.array([u_exact(i) for i in X_cor])
    # рисуем численное решение
    plt.plot(X_cor, u_, 'r-', label='num')
    # рисуем точное решение
    plt.plot(X_cor, u_ex, 'b--', label='exact')
    plt.legend()
    plt.show()

def absolute_error(CoeffMatrix, GlobalNodes, u_exact, Qj=100):
    N_cells = CoeffMatrix.shape[0]
    Ea = 0.0
    for j in range(N_cells):
        # 100 равномерно распределенных точек внутри ячейки, исключая правый конец
        xj = np.linspace(GlobalNodes[j], GlobalNodes[j+1], Qj, endpoint=False)
        uhj = np.array([u(x, CoeffMatrix, GlobalNodes) for x in xj])
        uexj = np.array([u_exact(x) for x in xj])
        max_err_cell = np.max(np.abs(uhj - uexj))
        if max_err_cell > Ea:
            Ea = max_err_cell
    return Ea


def relative_error(CoeffMatrix, GlobalNodes, u_exact, Qj=100):
    N_cells = CoeffMatrix.shape[0]
    max_abs_diff = 0.0
    max_uex = 0.0
    for j in range(N_cells):
        xj = np.linspace(GlobalNodes[j], GlobalNodes[j+1], Qj, endpoint=False)
        uhj = np.array([u(x, CoeffMatrix, GlobalNodes) for x in xj])
        uexj = np.array([u_exact(x) for x in xj])
        max_diff_cell = np.max(np.abs(uhj - uexj))
        max_abs_cell = np.max(np.abs(uexj))
        if max_diff_cell > max_abs_diff:
            max_abs_diff = max_diff_cell
        if max_abs_cell > max_uex:
            max_uex = max_abs_cell
    return max_abs_diff / max_uex


import time
from prettytable import PrettyTable

# последовательность сеток
mesh_sequence = [5, 10, 20, 40, 80, 160]

# массивы для хранения результатов
Solution_array = []
error_abs = []
error_rel = []
cond_global = []
tsol_list = []

for K in mesh_sequence:
    start_time = time.time()

    # решаем глобальную СЛАУ
    CoeffMatrix, GlobalNodes, Cond_A, GlobalMatrix, GlobalVector = Global_matrix_solution(K)
    tsol = time.time() - start_time

    # сохраняем решение
    Solution_array.append((CoeffMatrix, GlobalNodes))

    # вычисляем ошибки
    Ea = absolute_error(CoeffMatrix, GlobalNodes, u_exact)
    Er = relative_error(CoeffMatrix, GlobalNodes, u_exact)
    error_abs.append(Ea)
    error_rel.append(Er)

    # число обусловленности
    cond_global.append(Cond_A)

    tsol_list.append(tsol)
    print(f"K={K}, tsol={tsol:.3f} s, abs_error={Ea:.3e}, rel_error={Er:.3e}, Cond_global={Cond_A:.3e}")

# вычисляем порядок сходимости
order_abs = [0]
order_rel = [0]
for i in range(1, len(error_abs)):
    order_abs.append(np.log2(error_abs[i - 1] / error_abs[i]))
    order_rel.append(np.log2(error_rel[i - 1] / error_rel[i]))

import os
import numpy as np
import matplotlib.pyplot as plt
from prettytable import PrettyTable

# --- Создаём папки ---
os.makedirs("graphics", exist_ok=True)
os.makedirs("tables", exist_ok=True)
os.makedirs("report", exist_ok=True)

# --- Сохраняем графики для каждой сетки ---
for idx, K in enumerate(mesh_sequence):
    CoeffMatrix, GlobalNodes = Solution_array[idx]
    X_cor = np.linspace(X0, X1, 500)
    u_num = np.array([u(x, CoeffMatrix, GlobalNodes) for x in X_cor])
    u_ex = np.array([u_exact(x) for x in X_cor])

    plt.figure(figsize=(6, 4))
    plt.plot(X_cor, u_num, 'r-', label='Численное решение')
    plt.plot(X_cor, u_ex, 'b--', label='Точное решение')
    plt.title(f'Решение на сетке K={K}')
    plt.xlabel('x',fontsize=16)
    plt.ylabel('w(x)',fontsize=16)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"graphics/solution_{K}.png")
    plt.close()

# --- Сохраняем таблицу результатов ---
x = PrettyTable()
x.field_names = ["Mesh", "Error_abs", "Order_abs", "Error_rel", "Order_rel",
                 "Cond_Global", "t_sol(s)"]
for i, K in enumerate(mesh_sequence):
    x.add_row([K,
               "{:.2e}".format(error_abs[i]),
               "{:.2f}".format(order_abs[i]),
               "{:.2e}".format(error_rel[i]),
               "{:.2f}".format(order_rel[i]),
               "{:.2e}".format(cond_global[i]),
               "{:.3f}".format(tsol_list[i])])

# Сохраняем как текст
with open("tables/results_table.txt", "w") as f:
    f.write(str(x))

# Сохраняем как CSV для LaTeX (если нужно для \input или pgfplotstable)
np.savetxt("tables/results_table.csv",
           np.column_stack((mesh_sequence, error_abs, order_abs, error_rel, order_rel, cond_global, tsol_list)),
           delimiter=",",
           header="Mesh,Error_abs,Order_abs,Error_rel,Order_rel,Cond_Global,t_sol",
           comments="",
           fmt="%.6e")

# --- Генерируем LaTeX отчет ---
tex_content = r"""
\documentclass[12pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[russian]{babel}
\usepackage{amsmath, amsfonts, amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{float}
\usepackage{geometry}
\geometry{a4paper, top=20mm, bottom=20mm, left=20mm, right=20mm}

\title{Лабораторная работа 2\\Методы решения бигармонических уравнений: Метод МКНК}
\author{Выполнил Радустов Александр 25153, вариант 8}

\begin{document}
\maketitle

\section{Постановка задачи}
Решение бигармонического уравнения на отрезке $[0, 1]$ с граничными условиями
и заданной функцией нагрузки $f(x)$. (Задача изгиба балки). Используется метод коллокации с аппроксимацией
мономами (степени $N_{degree}=5$) в каждой ячейке сетки.

\section{Метод решения}
Метод МКНК реализован через построение глобальной матрицы уравнений. Глобальная
СЛАУ решается методом QR-разложения Хаусхолдера. Коэффициенты аппроксимирующих
мономов используются для вычисления решения в любой точке.

\section{Ход работы}
В ходе выполнения задания были изучены следующие методы: МКНК, решение глобальной СЛАУ прямым методом, QR разложение методом Хаусхолдера.
Был использован прилагаемый программный код. Добавлены следующие модификации: выбрано точное решение $w(x) = x^{2}(1-x)^{2}\exp^{x}$. Из него получена соответствующая правая часть $f(x)$.
Посчитаны относительная погрешность приближенного решения в бесконечной норме, абсолютная погрешность приближенного решения в бесконечной норме.
Количество равномерно распределенных контрольных точек = 100 в каждой ячейке. Замеряется время решения глобальной СЛАУ с указанием компьютера. 
Вычисляется число обусловленности глобальной матрицы СЛАУ. Реализовано QR разложение методом Хаусхолдера.

\section{Результаты}
\subsection{Таблица результатов}
\begin{center}
\begin{tabular}{ccccccc}
\toprule
Mesh & Error\_abs & Order\_abs & Error\_rel & Order\_rel & Cond\_Global & t\_sol(s) \\
\midrule
"""

for i, K in enumerate(mesh_sequence):
    tex_content += f"{K} & {error_abs[i]:.2e} & {order_abs[i]:.2f} & {error_rel[i]:.2e} & {order_rel[i]:.2f} & {cond_global[i]:.2e} & {tsol_list[i]:.3f} \\\\\n"

tex_content += r"""
\bottomrule
\end{tabular}
\end{center}

\subsection{Графики решения}
"""

for K in mesh_sequence:
    tex_content += f"\\begin{{figure}}[H]\n\\centering\n\\includegraphics[width=0.8\\textwidth]{{../graphics/solution_{K}.png}}\n"
    tex_content += f"\\caption{{Численное и точное решение на сетке N={K}}}\n\\end{{figure}}\n"

tex_content += r"""
\section{Оценка вычислительной сложности и особенности решения}

\subsection{Арифметическая сложность решения глобальной СЛАУ}

Рассмотрим глобальную систему линейных алгебраических уравнений, возникающую при
реализации метода МКНК. Размер глобальной матрицы определяется числом ячеек сетки и
числом неизвестных в каждой ячейке.

Пусть:
\[
M = N_{\text{eq}} \cdot K, \qquad
N = (N_{\text{degree}} + 1) \cdot K,
\]
где \(K\) — число ячеек сетки,
\(N_{\text{eq}}\) — число уравнений в одной ячейке,
\(N_{\text{degree}}\) — степень аппроксимирующего полинома.

Таким образом, глобальная матрица имеет размер \(M \times N\).

При использовании QR-разложения
арифметическая сложность для матрицы размера \(M \times N\) оценивается как
\[
\mathcal{O}\left(M N^2 - \frac{1}{3} N^3\right).
\]
Так как в рассматриваемой задаче
\[
M \sim K, \quad N \sim K,
\]
то для больших \(K\) основным является кубический член, и итоговая сложность имеет порядок
\[
\boxed{
\mathcal{O}(K^3)
}
\]
что объясняет быстрое увеличение времени расчёта при сгущении сетки.

\subsection{Почему недостаточно решать только локальные СЛАУ}

Решение локальных СЛАУ позволяет определить коэффициенты аппроксимирующего полинома
внутри каждой отдельной ячейки, однако этого недостаточно для получения корректного
глобального решения.

Для бигармонического уравнения требуется выполнение условий согласования на границах ячеек:
непрерывность функции \(w\) и её производных вплоть до третьего порядка.
Эти условия связывают коэффициенты полиномов в соседних ячейках и не могут быть
учтены при независимом решении локальных задач.

Таким образом, формирование и решение глобальной СЛАУ является необходимым для
обеспечения корректности и гладкости решения на всей области.

\subsection{Учёт разреженности глобальной матрицы}

Разреженность глобальной матрицы может быть эффективно учтена следующими способами:
\begin{itemize}
    \item использование разреженных форматов хранения, таких как
    \texttt{csr\_matrix} и \texttt{csc\_matrix} из библиотеки \texttt{scipy.sparse};
    \item отказ от явного формирования плотной матрицы и реализация линейного оператора,
    вычисляющего произведение матрицы на вектор с использованием только ненулевых блоков;
\end{itemize}

Такой подход существенно снижает требования к памяти и уменьшает время вычислений.
Аналогичный приём использовался в первом лабораторном задании.


\end{document}
"""

with open("report/report.tex", "w", encoding="utf-8") as f:
    f.write(tex_content)

print("Отчёт успешно сгенерирован: report/report.tex")




