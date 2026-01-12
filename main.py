import os

import numpy as np
from matplotlib import pyplot as plt
import time
from scipy.sparse.linalg import cg, LinearOperator

# ------------------- Полиномы -------------------
def polynomial(n, x, kind):
    if kind == 'monom':
        return x**n
    elif kind == 'Chebyshev':
        if n == 0: return 1
        elif n == 1: return x
        else: return 2*x*polynomial(n-1, x, kind) - polynomial(n-2, x, kind)
    elif kind == 'Legendre':
        if n == 0: return 1
        elif n == 1: return x
        else: return ((2*n - 1)/n) * x*polynomial(n-1, x, kind) - ((n-1)/n)*polynomial(n-2, x, kind)

# ------------------- Создание матрицы -------------------
def set_matrix(n, data, kind):
    A = np.zeros((len(data), n+1))
    b = np.zeros(len(data))
    for i in range(len(data)):
        for j in range(n+1):
            A[i,j] = polynomial(j, data[i,0], kind)
        b[i] = data[i,1]
    return A, b

# ------------------- График -------------------
def plot_graphics(data, approx, n, method_name):
    plt.figure(figsize=(10,6))
    plt.plot(data[:,0], data[:,1], 'bo', label='Данные')
    plt.plot(data[:,0], approx, 'r-', label=f'{method_name}, n={n}')
    plt.xlabel('σ',fontsize=16)
    plt.ylabel('ε',fontsize=16)
    plt.title(f'Аппроксимация методом {method_name}')
    plt.legend()
    plt.grid(True)
    plt.show()

def create_folders():
    folders = ['graphics', 'tables', 'latex_report']
    for folder in folders:
        if not os.path.exists(folder):
            os.makedirs(folder)
    print("Папки 'graphics', 'tables' и 'latex_report' созданы")

def save_graphics(data, approx, n, method_name, data_file):
    plt.figure(figsize=(10, 6))
    plt.plot(data[:, 0], data[:, 1], 'bo', label='Data')
    plt.plot(data[:, 0], approx, 'r-', label=f'{method_name}, n={n}')
    plt.xlabel('σ', fontsize=16)
    plt.ylabel('ε', fontsize=16)
    plt.title(f'Approximation by {method_name}',fontdict={'fontsize': 22})
    plt.legend()
    plt.grid(True)
    plt.legend()
    plt.grid(True)

    # Формируем имя файла
    data_basename = os.path.basename(data_file).replace('.txt', '')
    filename = f"graphics/{data_basename}_{method_name}_n{n}.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()  # Закрываем фигуру, чтобы не отображать
    print(f"График сохранен как {filename}")

# ------------------- QR Гивенс -------------------
def evaluate_thetha_givens(A, i, j):
    A_ii = A[i,i]
    A_ji = A[j,i]
    r = np.sqrt(A_ii**2 + A_ji**2)
    if r == 0:
        cos = 1.0
        sin = 0.0
    else:
        cos = A_ii / r
        sin = -A_ji / r
    return cos, sin

def apply_givens(A, b, i, j, k, cos, sin):
    A_i = A[i, k:].copy()
    A_j = A[j, k:].copy()

    A[i, k:] = cos * A_i - sin * A_j
    A[j, k:] = sin * A_i + cos * A_j

    bi, bj = b[i], b[j]
    b[i] = cos * bi - sin * bj
    b[j] = sin * bi + cos * bj


def select_pivot(A, b, i):
    rows = A.shape[0]
    p = i + np.argmax(np.abs(A[i:, i]))
    if p != i:
        A[[i, p], :] = A[[p, i], :]
        b[[i, p]] = b[[p, i]]


def qr_givens(A, b):
    tol =1e-6
    R = A.copy().astype(float)
    b_rot = b.copy().astype(float)

    rows, cols = R.shape
    diag_length = min(rows, cols)

    for i in range(diag_length):

        select_pivot(R, b_rot, i)

        for j in range(i + 1, rows):
            cos, sin = evaluate_thetha_givens(R, i, j)
            if abs(sin) < tol:
                continue
            apply_givens(R, b_rot, i, j, i, cos, sin)

    return R, b_rot


def substitution_like_gauss(R, b, tol=1e-6):
    cols = R.shape[1]
    x = np.zeros(cols)
    for i in reversed(range(cols)):
        if abs(R[i,i]) < tol:
            x[i] = 0.0
        else:
            x[i] = (b[i] - np.dot(R[i, i+1:], x[i+1:])) / R[i,i]
    return x

def solve_qr(A, b):
    R, b_rot = qr_givens(A, b)
    x = substitution_like_gauss(R, b_rot)
    return x

# ------------------- Нормальные уравнения -------------------

def normal_equations(A, b, rtol=1e-6, maxiter=1000):
    rows, cols = A.shape
    def matvec(x):
        return A.T @ (A @ x)
    lin_op = LinearOperator((cols, cols), matvec=matvec)
    ATb = A.T @ b
    x, info = cg(lin_op, ATb, rtol=rtol, maxiter=maxiter)
    if info != 0:
        print("метод сопряженных градиентов не сошёлся, info =", info)
    return x

def data_approximation_NU(n, data, poly_type, rtol=1e-6, maxiter=1000):
    start_time = time.perf_counter()
    A, b = set_matrix(n, data, poly_type)
    x = normal_equations(A, b, rtol=rtol, maxiter=maxiter)
    approximation = A @ x
    max_b = np.max(np.abs(b)) if b.size > 0 else 0
    NRMSE = np.sqrt(np.sum((approximation-b)**2)/len(data))/max_b if max_b>0 else 0.0
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    cond_A = np.linalg.cond(A)
    cond_AtA = cond_A**2
    print(f"NU CG: cond(A)={cond_A:.2e}, cond(A^T A)={cond_AtA:.2e}, NRMSE={NRMSE:.2e}, elapsed_time={elapsed_time:.2e}")
    return approximation

def data_approximation_QR(n, data, poly_type):
    start_time = time.perf_counter()
    A, b = set_matrix(n, data, poly_type)
    R, b= qr_givens(A,b)
    x = substitution_like_gauss(R,b)
    approximation = A @ x
    max_b = np.max(np.abs(b)) if b.size>0 else 0
    NRMSE = np.sqrt(np.sum((approximation-b)**2)/len(data))/max_b if max_b>0 else 0.0
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    cond_A = np.linalg.cond(A)
    print(f"QR Givens: cond(A)={cond_A:.2e}, NRMSE={NRMSE:.2e}, time={elapsed_time:.2f}")
    return approximation


# ------------------- Генерация таблиц -------------------
def generate_table(data_file, poly_type='Chebyshev'):
    data = np.loadtxt(data_file, dtype=float)
    table_data = []

    for n in range(0, 11):
        # Метод НУ
        nu_metrics = data_approximation_NU(n, data, poly_type)

        # Метод QR
        qr_metrics = data_approximation_QR(n, data, poly_type)

        # Формируем строку таблицы
        row = [
            n,
            f"{nu_metrics['cond_AtA']:.2e}",
            f"{nu_metrics['NRMSE']:.2e}",
            f"{nu_metrics['time']:.2e}",
            f"{qr_metrics['cond_A']:.2e}",
            f"{qr_metrics['NRMSE']:.2e}",
            f"{qr_metrics['time']:.2e}"
        ]
        table_data.append(row)

    # Создаем таблицу
    table = "N\tCond2(ATA)\tNRMSE(НУ)\tВремя, с\tCond2(A)\tNRMSE(QR)\tВремя, с\n"
    for row in table_data:
        table += "\t".join(map(str, row)) + "\n"

    # Сохраняем в файл
    output_file = f"table_{os.path.basename(data_file).replace('.txt', '')}.txt"
    with open(output_file, 'w') as f:
        f.write(table)

    print(f"Таблица для {data_file} сохранена в {output_file}")
    return table_data


def get_metrics_NU(n, data, poly_type, rtol=1e-6, maxiter=1000):
    start_time = time.perf_counter()
    A, b = set_matrix(n, data, poly_type)
    x = normal_equations(A, b, rtol=rtol, maxiter=maxiter)
    approximation = A @ x
    max_b = np.max(np.abs(b)) if b.size > 0 else 0
    NRMSE = np.sqrt(np.sum((approximation-b)**2)/len(data))/max_b if max_b>0 else 0.0
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    cond_A = np.linalg.cond(A)
    cond_AtA = cond_A**2
    return {
        'cond_AtA': cond_AtA,
        'NRMSE': NRMSE,
        'time': elapsed_time
    }

def get_metrics_QR(n, data, poly_type):
    start_time = time.perf_counter()
    A, b = set_matrix(n, data, poly_type)
    R, b_rot = qr_givens(A, b)
    x = substitution_like_gauss(R, b_rot)
    approximation = A @ x
    max_b = np.max(np.abs(b)) if b.size>0 else 0
    NRMSE = np.sqrt(np.sum((approximation-b)**2)/len(data))/max_b if max_b>0 else 0.0
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    cond_A = np.linalg.cond(A)
    return {
        'cond_A': cond_A,
        'NRMSE': NRMSE,
        'time': elapsed_time
    }


# ------------------- Генерация таблиц -------------------
def generate_table(data_file, poly_type='Chebyshev'):
    data = np.loadtxt(data_file, dtype=float)
    table_data = []

    for n in range(0, 11):
        try:
            # Метод НУ
            nu_metrics = get_metrics_NU(n, data, poly_type)

            # Метод QR
            qr_metrics = get_metrics_QR(n, data, poly_type)

            # Формируем строку таблицы
            row = [
                n,
                f"{nu_metrics['cond_AtA']:.2e}",
                f"{nu_metrics['NRMSE']:.2e}",
                f"{nu_metrics['time']:.2e}",
                f"{qr_metrics['cond_A']:.2e}",
                f"{qr_metrics['NRMSE']:.2e}",
                f"{qr_metrics['time']:.2e}"
            ]
            table_data.append(row)
        except Exception as e:
            print(f"Ошибка при n={n} для {data_file}: {str(e)}")
            row = [n, "NaN", "NaN", "NaN", "NaN", "NaN", "NaN"]
            table_data.append(row)

    # Создаем таблицу с английскими названиями
    table = "N\tCond2(ATA)\tNRMSE(NU)\tTime, s\tCond2(A)\tNRMSE(QR)\tTime, s\n"
    for row in table_data:
        table += "\t".join(map(str, row)) + "\n"

    # Сохраняем в папку tables
    data_basename = os.path.basename(data_file).replace('.txt', '')
    output_file = f"tables/table_{data_basename}.txt"
    with open(output_file, 'w') as f:
        f.write(table)

    # Генерируем LaTeX-версию таблицы
    latex_table = ""
    latex_table += "\\begin{tabular}{c c c c c c c}\n"
    latex_table += "\\toprule\n"
    latex_table += "N & Cond2(ATA) & NRMSE(NU) & Time, s & Cond2(A) & NRMSE(QR) & Time, s \\\\\n"
    latex_table += "\\midrule\n"

    for row in table_data:
        latex_table += " & ".join(map(str, row)) + " \\\\\n"

    latex_table += "\\bottomrule\n"
    latex_table += "\\end{tabular}\n"

    latex_output_file = f"tables/table_{data_basename}.tex"
    with open(latex_output_file, 'w', encoding='utf-8') as f:
        f.write(latex_table)

    print(f"Таблицы для {data_file} сохранены в {output_file} и {latex_output_file}")
    return table_data


# ------------------- Генерация и сохранение графиков -------------------
def generate_graphics(data_file, poly_type='Chebyshev'):
    data = np.loadtxt(data_file, dtype=float)
    data_basename = os.path.basename(data_file).replace('.txt', '')

    for n in range(0, 11):
        try:
            # Метод НУ
            approx_NU = data_approximation_NU(n, data, poly_type)
            save_graphics(data, approx_NU, n, "NU", data_file)

            # Метод QR
            approx_QR = data_approximation_QR(n, data, poly_type)
            save_graphics(data, approx_QR, n, "QR", data_file)

        except Exception as e:
            print(f"Ошибка при создании графиков для n={n} для {data_file}: {str(e)}")


# ------------------- Генерация LaTeX-отчета -------------------
def generate_latex_report():
    # Убедимся, что папка latex_report существует
    if not os.path.exists('latex_report'):
        os.makedirs('latex_report')
        print("Папка 'latex_report' создана")

    # Текст отчета
    report_text = r"""\documentclass[12pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[russian]{babel}
\usepackage{amsmath}
\usepackage{amsfonts}
\usepackage{amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{subcaption}
\usepackage{float}
\usepackage{listings}
\usepackage{xcolor}
\usepackage{adjustbox} % Добавляем пакет для управления размером таблиц

\definecolor{codegreen}{rgb}{0,0.6,0}
\definecolor{codegray}{rgb}{0.5,0.5,0.5}
\definecolor{codepurple}{rgb}{0.58,0,0.82}
\definecolor{backcolour}{rgb}{0.95,0.95,0.92}

\lstdefinestyle{mystyle}{
    backgroundcolor=\color{backcolour},   
    commentstyle=\color{codegreen},
    keywordstyle=\color{magenta},
    numberstyle=\tiny\color{codegray},
    stringstyle=\color{codepurple},
    basicstyle=\ttfamily\footnotesize,
    breakatwhitespace=false,         
    breaklines=true,                 
    captionpos=b,                    
    keepspaces=true,                 
    numbers=left,                    
    numbersep=5pt,                  
    showspaces=false,                
    showstringspaces=false,
    showtabs=false,                  
    tabsize=2
}
\lstset{style=mystyle}

\title{Отчёт для задания №1}
\author{Радустов Александр Вячеславович, 25153, Вариант 8}
\date{\today}

\begin{document}

\maketitle

\section{Описание задания}
Решалась задача аппроксимации экспериментальных данных в контексте механических испытаний материалов. Программа написана на языке Python.

\subsection{Входные данные и условия}
\begin{itemize}
    \item Во время работы необходимо было использовать полиномы Чебышева, реализовать метод НУ, в качестве QR – алгоритма применить метод вращений Гивенса с выбором главного элемента, использовать данные №2, №4, №5.
\end{itemize}

\section{Ход работы}
\begin{itemize}
    \item Были изучены: полиномы Чебышева, метод НУ, метод вращений Гивенса с выбором главного элемента, метод сопряженных градиентов.
    \item В качестве основы был взят прилагаемый программный код для выполнения задания, доработан: добавлен метод Гивенса с выбором главного элемента, обратный ход как в методе Гаусса для получения решения после приведения матрицы к верхнетреугольному виду. Также добавлены модификации: в место явного формирования матрицы ATA используем тождество ATA * x = AT * (A * x) что позволяет вычислить произведение матрицы ATA на любой вектор x без формирования самой матрицы ATA. Помимо этого в методе НУ к матрице ATA применяется метод сопряженных градиентов. Версия языка программирования Python 3.12
\end{itemize}

\section{Демонстрация QR разложения методом Гивенса}
В данном разделе демонстрируется работа QR разложения с выбором главного элемента на конкретном примере матрицы $A$:

\begin{equation}
A = \begin{pmatrix}
1 & 2 \\
2 & 3 \\
3 & 4
\end{pmatrix}
\end{equation}

\subsection{Процесс QR разложения}
Алгоритм QR разложения методом Гивенса с выбором главного элемента выполняет следующие шаги:

\begin{enumerate}
    \item Выбор главного элемента в текущем столбце и перестановка строк (максимальный по модулю)
    \item Применение вращений Гивенса для обнуления элементов под главной диагональю
    \item Повторение для каждого столбца матрицы
\end{enumerate}

\subsection{Результаты разложения}
После применения QR разложения к матрице $A$ получаем:

\begin{equation}
R = \begin{pmatrix}
3.74165739 & 5.34522484 \\
1.11022302 \times 10^{-16} & 6.54653671 \times 10^{-1} \\
0.00000000 & 0.00000000
\end{pmatrix}
\end{equation}

\subsection{Проверка корректности}
Для проверки корректности разложения вычислим $A^T A$ и $R^T R$:

\begin{equation}
A^T A = \begin{pmatrix}
14 & 20 \\
20 & 29
\end{pmatrix}
\end{equation}

\begin{equation}
R^T R = \begin{pmatrix}
14 & 20 \\
20 & 29
\end{pmatrix}
\end{equation}

Как видно, $A^T A = R^T R$, что подтверждает корректность выполненного QR разложения.

\subsection{Поэтапное преобразование матрицы}
Ниже представлен процесс преобразования исходной матрицы $A$ к верхнетреугольному виду $R$:

\begin{enumerate}
    \item \textbf{Шаг 1:} Выбор главного элемента в первом столбце (максимальный элемент 3 в строке 2) и перестановка строк:

    $$     \begin{pmatrix}
    1 & 2 \\
    2 & 3 \\
    3 & 4
    \end{pmatrix}
    \xrightarrow{\text{меняем строки 0 и 2}}
    \begin{pmatrix}
    3 & 4 \\
    2 & 3 \\
    1 & 2
    \end{pmatrix}
    $$     
    \item \textbf{Шаг 2:} Применение вращения Гивенса для строк 0 и 1:

    $$     \begin{pmatrix}
    3 & 4 \\
    2 & 3 \\
    1 & 2
    \end{pmatrix}
    \xrightarrow{\text{вращение Гивенса}}
    \begin{pmatrix}
    3.60555128 & 4.99230177 \\
    0 & 0.27735010 \\
    1 & 2
    \end{pmatrix}
    $$     
    \item \textbf{Шаг 3:} Применение вращения Гивенса для строк 0 и 2:

    $$     \begin{pmatrix}
    3.60555128 & 4.99230177 \\
    0 & 0.27735010 \\
    1 & 2
    \end{pmatrix}
    \xrightarrow{\text{вращение Гивенса}}
    \begin{pmatrix}
    3.74165739 & 5.34522484 \\
    0 & 0.27735010 \\
    0 & 0.59299945
    \end{pmatrix}
    $$     
    \item \textbf{Шаг 4:} Выбор главного элемента во втором столбце (максимальный элемент 0.59299945 в строке 2) и перестановка строк:

    $$     \begin{pmatrix}
    3.74165739 & 5.34522484 \\
    0 & 0.27735010 \\
    0 & 0.59299945
    \end{pmatrix}
    \xrightarrow{\text{меняем строки 1 и 2}}
    \begin{pmatrix}
    3.74165739 & 5.34522484 \\
    0 & 0.59299945 \\
    0 & 0.27735010
    \end{pmatrix}
    $$     
    \item \textbf{Шаг 5:} Применение вращения Гивенса для строк 1 и 2:

    $$     \begin{pmatrix}
    3.74165739 & 5.34522484 \\
    0 & 0.59299945 \\
    0 & 0.27735010
    \end{pmatrix}
    \xrightarrow{\text{вращение Гивенса}}
    \begin{pmatrix}
    3.74165739 & 5.34522484 \\
    0 & 0.65465367 \\
    0 & 0
    \end{pmatrix}
    $$ \end{enumerate}

В результате получаем верхнетреугольную матрицу $R$.

\subsection{Таблицы результатов}
Ниже приведены таблицы с результатами вычислений для каждого набора данных. Таблицы содержат следующие столбцы:
\begin{itemize}
    \item $N$ - степень полинома
    \item Cond2(ATA) - число обусловленности матрицы $A^T A$ для метода НУ
    \item NRMSE(NU) - нормированная среднеквадратичная погрешность для метода НУ
    \item Time, s - время выполнения метода НУ в секундах
    \item Cond2(A) - число обусловленности матрицы $A$ для QR-алгоритма
    \item NRMSE(QR) - нормированная среднеквадратичная погрешность для QR-алгоритма
    \item Time, s - время выполнения QR-алгоритма в секундах
\end{itemize}

\vspace{0.5cm}
\textbf{Таблица 1: Результаты аппроксимации для данных data\_2}
\begin{table}[H]
\centering
\small
\adjustbox{width=\textwidth}{%
\input{../tables/table_data_2}
}
\end{table}

\vspace{0.5cm}
\textbf{Таблица 2: Результаты аппроксимации для данных data\_4}
\begin{table}[H]
\centering
\small
\adjustbox{width=\textwidth}{%
\input{../tables/table_data_4}
}
\end{table}

\vspace{0.5cm}
\textbf{Таблица 3: Результаты аппроксимации для данных data\_5}
\begin{table}[H]
\centering
\small
\adjustbox{width=\textwidth}{%
\input{../tables/table_data_5}
}
\end{table}

\subsection{Графики аппроксимации}
\subsubsection{Data 2}
"""

    # Добавляем графики для data_2
    for n in range(0, 11):
        report_text += f"\\begin{{figure}}[H]\n\\centering\n"
        report_text += f"\\begin{{subfigure}}{{0.45\\textwidth}}\n\\includegraphics[width=\\textwidth]{{../graphics/data_2_NU_n{n}.png}}\n\\caption{{NU method, n={n}}}\n\\end{{subfigure}}\n"
        report_text += f"\\hfill\n"
        report_text += f"\\begin{{subfigure}}{{0.45\\textwidth}}\n\\includegraphics[width=\\textwidth]{{../graphics/data_2_QR_n{n}.png}}\n\\caption{{QR method, n={n}}}\n\\end{{subfigure}}\n"
        report_text += f"\\caption{{Data 2, n={n}}}\n\\end{{figure}}\n\n"

    report_text += "\\subsubsection{Data 4}\n"

    # Добавляем графики для data_4
    for n in range(0, 11):
        report_text += f"\\begin{{figure}}[H]\n\\centering\n"
        report_text += f"\\begin{{subfigure}}{{0.45\\textwidth}}\n\\includegraphics[width=\\textwidth]{{../graphics/data_4_NU_n{n}.png}}\n\\caption{{NU method, n={n}}}\n\\end{{subfigure}}\n"
        report_text += f"\\hfill\n"
        report_text += f"\\begin{{subfigure}}{{0.45\\textwidth}}\n\\includegraphics[width=\\textwidth]{{../graphics/data_4_QR_n{n}.png}}\n\\caption{{QR method, n={n}}}\n\\end{{subfigure}}\n"
        report_text += f"\\caption{{Data 4, n={n}}}\n\\end{{figure}}\n\n"

    report_text += "\\subsubsection{Data 5}\n"

    # Добавляем графики для data_5
    for n in range(0, 11):
        report_text += f"\\begin{{figure}}[H]\n\\centering\n"
        report_text += f"\\begin{{subfigure}}{{0.45\\textwidth}}\n\\includegraphics[width=\\textwidth]{{../graphics/data_5_NU_n{n}.png}}\n\\caption{{NU method, n={n}}}\n\\end{{subfigure}}\n"
        report_text += f"\\hfill\n"
        report_text += f"\\begin{{subfigure}}{{0.45\\textwidth}}\n\\includegraphics[width=\\textwidth]{{../graphics/data_5_QR_n{n}.png}}\n\\caption{{QR method, n={n}}}\n\\end{{subfigure}}\n"
        report_text += f"\\caption{{Data 5, n={n}}}\n\\end{{figure}}\n\n"

    report_text += r"""\section{Выводы}

На основе проведенных экспериментов и анализа полученных результатов можно сделать следующие выводы:

\subsection{ Как отличаются числа обусловленности матриц при применении QR-алгоритма и метода НУ?}

Числа обусловленности матриц существенно различаются для двух методов:

\begin{itemize}
    \item \textbf{Метод НУ:} Число обусловленности вычисляется для матрицы $A^T A$, которое равно квадрату числа обусловленности матрицы $A$: $\text{cond}(A^T A) = \text{cond}(A)^2$.

    \item \textbf{QR-алгоритм:} Число обусловленности вычисляется непосредственно для матрицы $A$.
\end{itemize}

Из таблиц видно, что числа обусловленности для метода НУ значительно больше, чем для QR-алгоритма (что подтверждает теория):
\begin{itemize}
    \item Для данных 2 при $n=10$: $\text{cond}(A^T A) = 3.37 \times 10^{26}$ против $\text{cond}(A) = 1.83 \times 10^{13}$     
    \item Для данных 4 при $n=10$: $\text{cond}(A^T A) = 4.79 \times 10^{14}$ против $\text{cond}(A) = 2.19 \times 10^{7}$ 
\end{itemize}

\subsection{ Как убывает погрешность в зависимости от данных? Почему?}

Анализ погрешности (NRMSE) в зависимости от входных данных показывает следующие закономерности:

\begin{itemize}
    \item Чем лучше обусловленны данные (data\_4, data\_5), тем достигается меньшая погрешность.
\end{itemize}

Причины такого поведения:
\begin{itemize}
    \item При малых $n$ невозможно с достаточной точностью аппроксимировать данные.
    \item При увеличении $n$ достигается аппроксимация данных с необходимой точностью.
\end{itemize}

\subsection{ Как отличается погрешность при решении СЛАУ методом НУ и QR-алгоритмом?}

Сравнение погрешностей для двух методов показывает:

\begin{itemize}
    \item \textbf{Для данных 2:} При малых $n$ ($n \leq 2$) погрешности обоих методов практически совпадают. При $n > 2$ QR-алгоритм показывает меньшую погрешность: при $n=10$ NRMSE(QR) $= 2.36 \times 10^{-4}$ против NRMSE(NU) $= 6.53 \times 10^{-4}$.

    \item \textbf{Для данных 4:} QR-алгоритм демонстрирует значительно меньшую погрешность при всех $n > 1$. При $n=2$ NRMSE(QR) $= 2.29 \times 10^{-15}$ против NRMSE(NU) $= 9.29 \times 10^{-14}$. При больших $n$ разница становится еще более существенной.

    \item \textbf{Для данных 5:} Аналогичная картина - QR-алгоритм обеспечивает меньшую погрешность, особенно при больших $n$.
\end{itemize}

Причины различий в погрешностях:
\begin{itemize}
    \item \textbf{Численная устойчивость:} QR-алгоритм более устойчив численно, особенно для плохо обусловленных матриц. Метод НУ, работая с матрицей $A^T A$, накапливает ошибки округления из-за больших чисел обусловленности.

    \item \textbf{Обусловленность системы:} Как показано в первом выводе, метод НУ работает с матрицей, имеющей квадрат числа обусловленности, что приводит к усилению ошибок округления.

    \item \textbf{Точность вычислений:} QR-разложение обеспечивает лучшую точность при решении СЛАУ, особенно для плохо обусловленных систем.
\end{itemize}

Таким образом, QR-алгоритм демонстрирует превосходство в точности решения СЛАУ, особенно при больших степенях полинома и для плохо обусловленных матриц, что делает его более предпочтительным методом для решения задач аппроксимации, чем метод NU. Но в тоже время алгоритм разложения QR методом Гивенса довольно времязатратный. Его хорошо использовать для разреженных матриц.
Основной программный код (функции, содержащие вычисления алгоритма QR, NU) прилагается.

\end{document}"""

    # Сохраняем LaTeX-отчет
    with open('latex_report/report.tex', 'w', encoding='utf-8') as f:
        f.write(report_text)

    print("LaTeX-отчет сохранен в latex_report/report.tex")

    # Создаем bat-файл для компиляции в Windows
    compile_script = """@echo off
echo Компиляция LaTeX-отчета...
cd latex_report
pdflatex report.tex
pdflatex report.tex
echo.
echo Компиляция завершена!
echo Готовый отчет: latex_report/report.pdf
pause
"""

    with open('latex_report/compile.bat', 'w', encoding='utf-8') as f:
        f.write(compile_script)

    print("Создан скрипт для компиляции отчета: latex_report/compile.bat")


# ------------------- Основной код -------------------
if __name__ == "__main__":
    # Создаем папки
    create_folders()

    # Параметры
    poly_type = 'Chebyshev'

    # Список файлов для обработки
    data_files = ['data_2.txt', 'data_4.txt', 'data_5.txt']

    # Генерируем таблицы и графики для каждого файла
    for data_file in data_files:
        try:
            print(f"\nОбработка файла: {data_file}")

            # Генерируем таблицу
            table_data = generate_table(data_file, poly_type)

            # Выводим первые несколько строк таблицы для проверки
            print("\nПример таблицы:")
            print("N\tCond2(ATA)\tNRMSE(NU)\tTime, s\tCond2(A)\tNRMSE(QR)\tTime, s")
            for i in range(min(3, len(table_data))):
                print("\t".join(map(str, table_data[i])))

            # Генерируем графики для всех n
            print(f"\nГенерация графиков для {data_file}...")
            generate_graphics(data_file, poly_type)

        except Exception as e:
            print(f"Ошибка при обработке файла {data_file}: {str(e)}")

    # Генерируем LaTeX-отчет
    print("\nГенерация LaTeX-отчета...")
    generate_latex_report()

    # Выводим инструкции для пользователя
    print("\n" + "=" * 60)
    print("ИНСТРУКЦИЯ ПО КОМПИЛЯЦИИ ОТЧЕТА")
    print("=" * 60)
    print("1. Убедитесь, что у вас установлен LaTeX:")
    print("   - Рекомендуемый дистрибутив: MiKTeX (https://miktex.org/)")
    print("   - Альтернатива: TeX Live (https://tug.org/texlive/)")
    print()
    print("2. Для компиляции отчета:")
    print("   - Запустите файл latex_report/compile.bat двойным щелчком мыши")
    print("   - Или выполните в командной строке:")
    print("     cd latex_report")
    print("     pdflatex report.tex")
    print("     pdflatex report.tex")
    print()
    print("3. Готовый отчет будет находиться в файле:")
    print("   latex_report/report.pdf")
    print("=" * 60)