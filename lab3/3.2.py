from bisect import bisect_right
from math import isfinite
from pathlib import Path

from matplotlib.figure import Figure


# Читает точку x*, узлы и табличные значения функции
def read_data(path: Path) -> tuple[float, list[float], list[float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 3:
        raise ValueError("Нужны три строки с точкой x*, узлами и значениями функции")
    point = float(lines[0])
    x = list(map(float, lines[1].split()))
    y = list(map(float, lines[2].split()))
    if len(x) != len(y) or len(x) < 2:
        raise ValueError("Нужно хотя бы две пары узлов и значений")
    if not all(isfinite(t) for t in x + y + [point]):
        raise ValueError("Все числа должны быть конечными")
    if any(x[i] >= x[i + 1] for i in range(len(x) - 1)):
        raise ValueError("Узлы должны строго возрастать")
    if not x[0] <= point <= x[-1]:
        raise ValueError("Точка x* находится вне таблицы")
    return point, x, y


# Решает систему для c методом прогонки, на концах c = S'' / 2 = 0
def sweep(h: list[float], slopes: list[float]) -> list[float]:
    n = len(h) + 1
    p = [0.0] * n
    q = [0.0] * n
    # Прямой ход для внутренних узлов, формула (3.13) из сборника
    for i in range(1, n - 1):
        diagonal = 2 * (h[i - 1] + h[i])
        right = 3 * (slopes[i] - slopes[i - 1])
        denominator = diagonal + h[i - 1] * p[i - 1]
        p[i] = -h[i] / denominator
        q[i] = (right - h[i - 1] * q[i - 1]) / denominator
    # Обратный ход
    c = [0.0] * n
    for i in range(n - 2, 0, -1):
        c[i] = p[i] * c[i + 1] + q[i]
    return c


# Строит сплайн на каждом отрезке в степенях t = x - x_i
def spline_coefficients(x: list[float], y: list[float]) -> list[tuple[float, float, float, float]]:
    h = [x[i + 1] - x[i] for i in range(len(x) - 1)]
    slopes = [(y[i + 1] - y[i]) / h[i] for i in range(len(h))]
    c = sweep(h, slopes)
    coefficients = []
    for i in range(len(h)):
        a = y[i]
        b = slopes[i] - h[i] * (2 * c[i] + c[i + 1]) / 3
        d = (c[i + 1] - c[i]) / (3 * h[i])
        coefficients.append((a, b, c[i], d))
    return coefficients


# Вычисляет значение одного участка сплайна
def spline_value(coefficients: tuple[float, float, float, float], t: float) -> float:
    a, b, c, d = coefficients
    return a + b * t + c * t**2 + d * t**3


# Вычисляет вторую производную на участке
def spline_second(coefficients: tuple[float, float, float, float], t: float) -> float:
    _, _, c, d = coefficients
    return 2 * c + 6 * d * t


# Выводит коэффициенты и проверяет оба конца каждого участка
def show(x: list[float], y: list[float], point: float, index: int, value: float,
         coefficients: list[tuple[float, float, float, float]]) -> None:
    print(" i          x_i          y_i")
    for i, xi in enumerate(x):
        print(f"{i:2} {xi:12g} {y[i]:12g}")
    print("S(x) = a + bt + ct² + dt³, t = x − левый конец участка")
    print(" №       Интервал              a              b              c              d")
    for i, row in enumerate(coefficients):
        interval = f"[{x[i]:g}, {x[i + 1]:g}]"
        print(f"{i + 1:2} {interval:>14}" + "".join(f"{v:15.9f}" for v in row))
    print(f"x* = {point:g}, номер интервала = {index + 1}, S(x*) = {value:.12f}")
    print("Проверка в узлах")
    print(" №          x_i          S(x_i)            y_i       |S(x_i) − y_i|")
    for i, row in enumerate(coefficients):
        for k in (i, i + 1):
            actual = spline_value(row, x[k] - x[i])
            print(f"{i + 1:2} {x[k]:12g} {actual:15.10f} {y[k]:15.10f} {abs(actual - y[k]):15.3e}")
    print(f"S''({x[0]:g}) = {spline_second(coefficients[0], 0):.6e}")
    print(f"S''({x[-1]:g}) = {spline_second(coefficients[-1], x[-1] - x[-2]):.6e}")


# Строит каждый участок только на своём отрезке
def plot(x: list[float], y: list[float], point: float, value: float,
         coefficients: list[tuple[float, float, float, float]]) -> None:
    figure = Figure(figsize=(9, 5), layout="constrained")
    ax = figure.subplots()
    for i, row in enumerate(coefficients):
        grid = [x[i] + (x[i + 1] - x[i]) * k / 100 for k in range(101)]
        ax.plot(grid, [spline_value(row, t - x[i]) for t in grid],
                linewidth=2, label=f"Участок {i + 1}")
    ax.scatter(x, y, color="#152039", label="Узлы", zorder=4)
    ax.scatter(point, value, marker="*", s=160, color="#bd1645", zorder=5,
               label=f"S({point:g}) = {value:.6f}")
    ax.set(title="Натуральный кубический сплайн · Вариант 20", xlabel="x", ylabel="S(x)")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left")
    path = Path(__file__).with_suffix(".png")
    figure.savefig(path, dpi=200)
    print("График:", path.name)


if __name__ == "__main__":
    try:
        point, x, y = read_data(Path(__file__).with_suffix(".txt"))
        coefficients = spline_coefficients(x, y)
        # Для крайнего правого узла выбираем последний участок
        index = min(bisect_right(x, point) - 1, len(x) - 2)
        value = spline_value(coefficients[index], point - x[index])
        show(x, y, point, index, value, coefficients)
        plot(x, y, point, value, coefficients)
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
