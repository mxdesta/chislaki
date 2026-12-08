import matplotlib.pyplot as plt
import numpy as np


class Variant3:
    Lx, Ly, T, a = np.pi / 4, np.log(2), 1.0, 1.0

    @staticmethod
    def exact(x, y, t):
        return np.cos(2 * x) * np.cosh(y) * np.exp(-3 * Variant3.a * t)


def sweep(rhs, r, left, right):
    # Прогонка одновременно для всех параллельных линий
    d = rhs.copy()
    d[0] += r * left
    d[-1] += r * right
    b = np.full(len(d), 1 + 2 * r)
    for i in range(1, len(d)):
        q = -r / b[i - 1]
        b[i] += q * r
        d[i] -= q * d[i - 1]
    d[-1] /= b[-1]
    for i in range(len(d) - 2, -1, -1):
        d[i] = (d[i] + r * d[i + 1]) / b[i]
    return d


def solve(Nx, Ny, K, method="adi"):
    if method not in ("adi", "fractional"):
        raise ValueError(method)
    x = np.linspace(0, Variant3.Lx, Nx + 1)
    y = np.linspace(0, Variant3.Ly, Ny + 1)
    t = np.linspace(0, Variant3.T, K + 1)
    X, Y = np.meshgrid(x, y, indexing="ij")
    tau = t[1]
    hx = x[1]
    hy = y[1]
    a = Variant3.a
    rx = a * tau / hx**2
    ry = a * tau / hy**2
    u = Variant3.exact(X, Y, 0)
    hist = [0.0]
    for k in range(K):
        old = u
        end = Variant3.exact(X, Y, t[k + 1])
        mid = Variant3.exact(X, Y, t[k] + tau / 2)
        if method == "adi":
            # Согласованные промежуточные условия из суммы двух полушагов
            g = (old + end) / 2
            for i in (0, -1):
                diff = end[i] - old[i]
                mid[i, 1:-1] = g[i, 1:-1] - ry / 4 * (
                    diff[2:] - 2 * diff[1:-1] + diff[:-2]
                )
            rhs = old[1:-1, 1:-1] + ry / 2 * (
                old[1:-1, 2:] - 2 * old[1:-1, 1:-1] + old[1:-1, :-2]
            )
            mid[1:-1, 1:-1] = sweep(rhs, rx / 2, mid[0, 1:-1], mid[-1, 1:-1])
            rhs = mid[1:-1, 1:-1] + rx / 2 * (
                mid[2:, 1:-1] - 2 * mid[1:-1, 1:-1] + mid[:-2, 1:-1]
            )
            end[1:-1, 1:-1] = sweep(rhs.T, ry / 2, end[1:-1, 0], end[1:-1, -1]).T
        else:
            # Промежуточный слой: v=(I-tau*Ly)u_new на границах x
            for i in (0, -1):
                mid[i, 1:-1] = end[i, 1:-1] - ry * (
                    end[i, 2:] - 2 * end[i, 1:-1] + end[i, :-2]
                )
            mid[1:-1, 1:-1] = sweep(old[1:-1, 1:-1], rx, mid[0, 1:-1], mid[-1, 1:-1])
            end[1:-1, 1:-1] = sweep(
                mid[1:-1, 1:-1].T, ry, end[1:-1, 0], end[1:-1, -1]
            ).T
        u = end
        hist.append(np.max(np.abs(u - Variant3.exact(X, Y, t[k + 1]))))
    return x, y, t, u, np.array(hist)


if __name__ == "__main__":
    methods = {"adi": "Переменные направления", "fractional": "Дробные шаги"}
    for m, name in methods.items():
        x, y, t, u, e = solve(30, 30, 200, m)
        print(
            name, "ошибки:", [(float(t[k]), float(e[k])) for k in (50, 100, 150, 200)]
        )
        plt.figure(1)
        plt.plot(t, e, label=name)
        X, Y = np.meshgrid(x, y, indexing="ij")
        exact = Variant3.exact(X, Y, t[-1])
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
        ax.plot_surface(X, Y, u)
        ax.set_title(name)
        plt.figure()
        plt.contourf(X, Y, abs(u - exact))
        plt.colorbar()
        plt.title("Ошибка: " + name)
    plt.figure(1)
    plt.legend()
    plt.grid()
    plt.xlabel("t")
    plt.ylabel("Макс. ошибка")
    for axis in range(3):
        plt.figure()
        for m, name in methods.items():
            steps = []
            errors = []
            for n in (10, 20, 40, 80):
                cfg = [80, 80, 400]
                cfg[axis] = n if axis < 2 else n * 5
                x, y, t, u, e = solve(*cfg, m)
                steps.append([x[1], y[1], t[1]][axis])
                errors.append(max(e))
            print(name, ["hx", "hy", "tau"][axis], errors)
            plt.loglog(steps, errors, "o-", label=name)
        plt.xlabel(["hx", "hy", "tau"][axis])
        plt.ylabel("Макс. ошибка")
        plt.legend()
        plt.grid()
    plt.show()
