import numpy as np

def qr_givens_test_for_report():
    np.set_printoptions(precision=8, suppress=True)

    A = np.array([
        [1., 2.],
        [3., 4.],
        [5., 6.]
    ])

    m, n = A.shape
    R = A.copy()
    Q = np.eye(m)

    print("Исходная матрица A:")
    print(R)

    for k in range(n):
        # --- выбор главного элемента ---
        p = k + np.argmax(np.abs(R[k:, k]))
        if p != k:
            R[[k, p]] = R[[p, k]]
            Q[[k, p]] = Q[[p, k]]
            print(f"\nПерестановка строк {k} и {p}:")
            print(R)

        for i in range(k + 1, m):
            a = R[k, k]
            b = R[i, k]
            if abs(b) < 1e-14:
                continue

            r = np.hypot(a, b)
            c = a / r
            s = -b / r

            G = np.eye(m)
            G[[k, k, i, i], [k, i, k, i]] = c, -s, s, c

            R = G @ R
            Q = Q @ G.T

            print(f"\nВращение Гивенса для строк {k} и {i}:")
            print(R)

    print("\nИТОГ:")
    print("Q =")
    print(Q)

    print("\nR =")
    print(R)

    print("\nПРОВЕРКИ:")
    print("QᵀQ =")
    print(Q.T @ Q)

    print("\nQᵀR =")
    print(Q.T @ R)


if __name__ == "__main__":
    qr_givens_test_for_report()
