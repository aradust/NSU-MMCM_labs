import numpy as np
import matplotlib.pyplot as plt

# ---------------- Параметры задачи ----------------
L = 2.0
P = 6000.0
E = 200e9
b = 0.1
h_sec = 0.1
C = E * b * h_sec**3 / 12
h=0
xc = L / 2

# ---------------- Проинтегрируем уравнение, составим систему для нахождения точного решения, получим точное решение ----------------

A = np.array([
    [xc, -xc, -1],
    [1, -1, 0],
    [0, L, 1]
], dtype=float)

rhs = np.array([
    (P/(4*C))*(L*xc**2 - xc**3/3) - (P/(12*C))*xc**3,
    (P/(4*C))*(2*L*xc - xc**2) - (P/(4*C))*xc**2,
    -(P/(4*C))*(L**3 - L**3/3)
], dtype=float)

sol = np.linalg.solve(A, rhs)
A1 = sol[0]
B1 = sol[1]
B2 = sol[2]
A2 = 0.0

def u_exact(x):
    if x <= L/2:
        return (P/(12*C))*x**3 + A1*x + A2
    else:
        return (P/(4*C))*(L*x**2 - x**3/3) + B1*x + B2


# ---------------- правая часть уравнения ----------------

def f(x):
    if x <= xc:
        return (6*P/(E*b*h_sec**3))*x
    else:
        return (6*P/(E*b*h_sec**3))*(L-x)

# ============================================================
# МКЭ-РЕШЕНИЕ
# ============================================================
def fem_solution(N):
    x_nodes = np.linspace(0, L, N+1)
    h = x_nodes[1] - x_nodes[0]

    K = np.zeros((N+1, N+1))
    F = np.zeros(N+1)

    # Локальная матрица жесткости для линейного элемента
    Ke = (1/h) * np.array([[1, -1],
                           [-1, 1]])

    for i in range(N):
        xi, xj = x_nodes[i], x_nodes[i+1]

        # ---------------- Локальный вектор нагрузки (аналитически) ----------------
        # Линейная аппроксимация кривизны на элементе
        if xj <= xc:
            # Левая половина балки
            a = 6*P/(E*b*h**3)
            f0 = a*xi
            f1 = a*xj
        elif xi >= xc:
            # Правая половина балки
            a = 6*P/(E*b*h**3)
            f0 = a*(L - xi)
            f1 = a*(L - xj)
        else:
            # Элемент пересекает центр балки, делим интеграл на две части
            h1 = xc - xi
            h2 = xj - xc
            a = 6*P/(E*b*h**3)
            f0 = a*xi
            f_c = a*xc
            f1 = a*(L - xj)

            # Левая часть
            Fe_left = np.zeros(2)
            Fe_left[0] = - (h1/6)*(2*f0 + f_c)
            Fe_left[1] = - (h1/6)*(f0 + 2*f_c)

            # Правая часть
            Fe_right = np.zeros(2)
            Fe_right[0] = - (h2/6)*(2*f_c + f1)
            Fe_right[1] = - (h2/6)*(f_c + 2*f1)

            Fe = Fe_left + Fe_right
            K[i:i+2, i:i+2] += Ke
            F[i:i+2] += Fe
            continue  # элемент обработан, идем к следующему

        # Обычный случай: элемент полностью в левой или правой половине
        Fe = np.zeros(2)
        Fe[0] = - h/6 * (2*f0 + f1)
        Fe[1] = - h/6 * (f0 + 2*f1)

        # Сборка локальной матрицы и вектора в глобальные
        K[i:i+2, i:i+2] += Ke
        F[i:i+2] += Fe

    # ---------------- Учет условий Дирихле ----------------
    K[0, :] = 0
    K[:, 0] = 0
    K[0, 0] = 1
    F[0] = 0

    K[-1, :] = 0
    K[:, -1] = 0
    K[-1, -1] = 1
    F[-1] = 0

    # ---------------- Решение глобальной СЛАУ ----------------
    u = np.linalg.solve(K, F)
    return x_nodes, u


N_list = [10, 20, 40, 80, 160]
h_list = []
err_L2 = []
err_inf = []

for N in N_list:
    xh, uh = fem_solution(N)
    h = xh[1] - xh[0]
    uex = np.array([u_exact(xi) for xi in xh])

    h_list.append(h)
    err_L2.append(np.sqrt(np.sum((uh - uex)**2) * h))
    err_inf.append(np.max(np.abs(uh - uex)))

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.loglog(h_list, err_L2, 'o-', label=r'$L^2$')
plt.loglog(h_list, np.array(h_list)**2, '--', label=r'$O(h^2)$')
plt.xlabel('h')
plt.ylabel('Ошибка')
plt.title('Сходимость в норме $L^2$')
plt.grid(True, which='both')
plt.legend()

plt.subplot(1,2,2)
plt.loglog(h_list, err_inf, 's-', label=r'$L^\infty$')
plt.loglog(h_list, np.array(h_list)**2, '--', label=r'$O(h^2)$')
plt.xlabel('h')
plt.ylabel('Ошибка')
plt.title('Сходимость в норме $L^\infty$')
plt.grid(True, which='both')
plt.legend()

plt.tight_layout()
plt.show()

N = 40
xh, uh = fem_solution(N)
x_plot = np.linspace(0, L, 1000)

plt.figure(figsize=(10,5))
plt.plot(x_plot, [u_exact(x) for x in x_plot], 'k-', lw=2, label='Точное')
plt.plot(xh, uh, 'ro--', label='МКЭ')
plt.xlabel('x')
plt.ylabel('u(x)')
plt.title('Трёхточечный изгиб балки')
plt.grid(True)
plt.legend()
plt.show()


