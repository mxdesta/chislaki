import argparse
from collections.abc import Callable
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np


@dataclass
class Task:
    # Краевая задача y'' = f(x, y, y'), y(a)=alpha, y(b)=beta.
    name: str
    f: Callable
    fy: Callable  # Частная производная f по y
    fp: Callable  # Частная производная f по y'
    a: float
    b: float
    alpha: float
    beta: float
    exact: Callable | None = None  # Не используется при решении


TASKS = [
    Task(
        "y″ = y² + 12x² − x⁸",
        lambda x, y, p: y**2 + 12 * x**2 - x**8,
        lambda x, y, p: 2 * y,
        lambda x, y, p: 0 * p,
        0.0,
        1.0,
        0.0,
        1.0,
        lambda x: x**4,
    ),
    Task(
        "y″ = y·y′ + exp(x) − exp(2x)",
        lambda x, y, p: y * p + np.exp(x) - np.exp(2 * x),
        lambda x, y, p: p,
        lambda x, y, p: y,
        0.0,
        1.0,
        1.0,
        np.e,
        np.exp,
    ),
]


def sweep(a, b, c, d):
    # Метод прогонки: a, b, c — три диагонали матрицы, d — правая часть.
    # Копируем массивы, чтобы не изменять исходную систему.
    b, d = b.copy(), d.copy()
    # Прямой ход: исключаем элементы нижней диагонали.
    for i in range(1, len(b)):
        if abs(b[i - 1]) < 1e-14:
            raise ArithmeticError("Нулевой ведущий элемент")
        q = a[i] / b[i - 1]
        b[i] -= q * c[i - 1]
        d[i] -= q * d[i - 1]
    if abs(b[-1]) < 1e-14:
        raise ArithmeticError("Нулевой ведущий элемент")
    # Обратный ход: восстанавливаем неизвестные справа налево.
    d[-1] /= b[-1]
    for i in range(len(b) - 2, -1, -1):
        d[i] = (d[i] - c[i] * d[i + 1]) / b[i]
    return d


def solve(task, N, tol=1e-9, max_iter=50):
    if N < 2 or not np.isfinite(tol) or tol <= 0 or max_iter < 1 or task.b <= task.a:
        raise ValueError("Некорректные параметры задачи или сетки")
    # N — число интервалов, N+1 — число узлов.
    x = np.linspace(task.a, task.b, N + 1)
    h = (task.b - task.a) / N
    z = x[1:-1]
    # Начальное приближение — линейная интерполяция краевых значений.
    y = np.linspace(task.alpha, task.beta, N + 1)

    def residual(v):
        # Центральные разности второго порядка для первой и второй производных.
        p = (v[2:] - v[:-2]) / (2 * h)
        return (v[:-2] - 2 * v[1:-1] + v[2:]) / h**2 - task.f(z, v[1:-1], p)

    hist = []
    for k in range(max_iter + 1):
        # Невязка нелинейной системы; это не погрешность точного решения.
        F = residual(y)
        err = np.max(np.abs(F))
        if not np.isfinite(err):
            raise RuntimeError("Получена нечисловая невязка")
        hist.append(err)
        if err < tol:
            return x, y, hist
        if k == max_iter:
            break
        # Матрица Якоби трёхдиагональна: каждый узел зависит от двух соседей.
        p = (y[2:] - y[:-2]) / (2 * h)
        q = np.broadcast_to(task.fp(z, y[1:-1], p), z.shape)
        r = np.broadcast_to(task.fy(z, y[1:-1], p), z.shape)
        a = 1 / h**2 + q / (2 * h)
        b = -2 / h**2 - r
        c = 1 / h**2 - q / (2 * h)
        # Поправки на границах равны нулю: краевые значения фиксированы.
        a[0], c[-1] = 0.0, 0.0
        # Шаг Ньютона: J * delta = -F, затем y <- y + delta.
        y[1:-1] += sweep(a, b, c, -F)
    raise RuntimeError(f"Метод Ньютона не сошёлся: N={N}, невязка={hist[-1]:.3e}")


def run_task(task, N, levels, tol, max_iter):
    print("\n" + task.name)
    print(f"Границы: [{task.a}, {task.b}], y(a)={task.alpha}, y(b)={task.beta}")
    hs, es = [], []
    prev = None
    for level in range(levels):
        n = N * 2**level
        x, y, hist = solve(task, n, tol, max_iter)
        h = (task.b - task.a) / n
        error = None if task.exact is None else np.max(np.abs(y - task.exact(x)))
        order = "—"
        if error is not None:
            hs.append(h)
            es.append(error)
            if prev is not None and min(prev, error) > 0:
                order = f"{np.log2(prev / error):.3f}"
            prev = error
        error_text = "—" if error is None else f"{error:.6e}"
        print(
            f"N={n:5d} h={h:.3e} ошибка={error_text:>12} "
            f"итерации={len(hist) - 1:3d} порядок={order:>6} невязка={hist[-1]:.2e}"
        )

    # Графики решения и ошибки на самой мелкой исследованной сетке.
    plt.figure()
    if task.exact is not None:
        plt.plot(x, task.exact(x), "k-", label="Точное решение")
    plt.plot(x, y, "--", label="Численное решение")
    plt.title(task.name)
    plt.xlabel("x")
    plt.ylabel("y(x)")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    if task.exact is not None:
        plt.figure()
        plt.plot(x, np.abs(y - task.exact(x)))
        plt.title("Абсолютная погрешность: " + task.name)
        plt.xlabel("x")
        plt.ylabel("|y − Y|")
        plt.grid()
        plt.tight_layout()
    # История сходимости Ньютона (нулевая итерация — начальное приближение).
    plt.figure()
    plt.semilogy(range(len(hist)), np.maximum(hist, 1e-16), "o-")
    plt.axhline(tol, linestyle="--", label="Заданная точность")
    plt.title("Невязка Ньютона: " + task.name)
    plt.xlabel("Номер итерации")
    plt.ylabel("Максимальная невязка")
    plt.legend()
    plt.grid(True, which="both")
    plt.tight_layout()
    # Эталон C*h² нормируем по первой ненулевой измеренной погрешности.
    valid = [(h, e) for h, e in zip(hs, es) if e > 0]
    if valid:
        hh, ee = map(np.array, zip(*valid))
        plt.figure()
        plt.loglog(hh, ee, "o-", label="Численная погрешность")
        plt.loglog(hh, ee[0] * (hh / hh[0]) ** 2, "k--", label="Эталон O(h²)")
        plt.title("Исследование сходимости: " + task.name)
        plt.xlabel("Шаг сетки h")
        plt.ylabel("Максимальная абсолютная погрешность")
        plt.legend()
        plt.grid(True, which="both")
        plt.tight_layout()


def main():
    # Параметры можно передать в командной строке или ввести интерактивно.
    parser = argparse.ArgumentParser(description="Курсовая работа, тема 13")
    parser.add_argument("--n", type=int)
    parser.add_argument("--levels", type=int)
    parser.add_argument("--tol", type=float)
    parser.add_argument("--max-iter", type=int)
    parser.add_argument(
        "--no-show", action="store_true", help="Не открывать графические окна"
    )
    args = parser.parse_args()

    def ask(value, prompt, default, cast, valid):
        while True:
            try:
                if value is None:
                    try:
                        raw = input(f"{prompt} [{default}]: ").strip()
                    except EOFError:
                        raw = ""
                    result = cast(raw) if raw else default
                else:
                    result = value
                if valid(result):
                    return result
                raise ValueError("Значение вне допустимого диапазона")
            except ValueError as exc:
                if value is not None:
                    parser.error(str(exc))
                print("Ошибка ввода:", exc)

    N = ask(args.n, "Начальное число разбиений N", 10, int, lambda v: v >= 2)
    levels = ask(args.levels, "Количество исследуемых сеток", 5, int, lambda v: v >= 1)
    tol = ask(
        args.tol, "Точность Ньютона", 1e-9, float, lambda v: np.isfinite(v) and v > 0
    )
    max_iter = ask(
        args.max_iter, "Максимум итераций Ньютона", 50, int, lambda v: v >= 1
    )
    for task in TASKS:
        run_task(task, N, levels, tol, max_iter)
    if not args.no_show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
