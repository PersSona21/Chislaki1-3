from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt


# Читает точку x*, узлы и табличные значения функции
def read_data(path: Path) -> tuple[float, list[float], list[float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 3:
        raise ValueError("Нужно три строки: x*, узлы x_i, значения y_i")
    point, = map(float, lines[0].split())
    x = list(map(float, lines[1].split()))
    y = list(map(float, lines[2].split()))
    if not isfinite(point):
        raise ValueError("Точка должна быть конечной")
    return point, x, y


# Формирует строку суммы членов многочлена
def polynomial_text(coefficients: list[float], terms: list[str]) -> str:
    result = ""
    for coefficient, term in zip(coefficients, terms):
        sign = " - " if coefficient < 0 else " + "
        value = f"{abs(coefficient):.10g}" + (f"*{term}" if term else "")
        result += sign + value if result else ("-" if coefficient < 0 else "") + value
    return result or "0"


# Выводит исходную таблицу значений функции
def show_nodes(x: list[float], y: list[float]) -> None:
    print(" i            x_i            y_i")
    for i, (xi, yi) in enumerate(zip(x, y)):
        print(f"{i:2} {xi:14.8f} {yi:14.8f}")


# Проверяет, что узлы различны и расположены по возрастанию
def check_nodes(x: list[float], y: list[float], minimum: int) -> None:
    if len(x) != len(y) or len(x) < minimum:
        raise ValueError(f"Нужно не менее {minimum} пар x_i, y_i")
    if not all(isfinite(v) for v in x + y):
        raise ValueError("Все числа должны быть конечными")
    if any(x[i] >= x[i + 1] for i in range(len(x) - 1)):
        raise ValueError("Узлы должны строго возрастать")


# Возвращает равномерную сетку для построения графика
def grid(left: float, right: float, count: int = 400) -> list[float]:
    return [left + (right - left) * i / count for i in range(count + 1)]


# Решает трёхдиагональную СЛАУ методом прогонки
def tridiagonal(lower: list[float], diagonal: list[float],
                upper: list[float], right: list[float]) -> list[float]:
    n = len(diagonal)
    p = [0.0] * n
    q = [0.0] * n
    if diagonal[0] == 0:
        raise ValueError("Нулевой знаменатель в методе прогонки")
    p[0] = -upper[0] / diagonal[0]
    q[0] = right[0] / diagonal[0]
    for i in range(1, n):
        denominator = diagonal[i] + lower[i] * p[i - 1]
        if denominator == 0:
            raise ValueError("Нулевой знаменатель в методе прогонки")
        p[i] = -upper[i] / denominator
        q[i] = (right[i] - lower[i] * q[i - 1]) / denominator
    result = [0.0] * n
    result[-1] = q[-1]
    for i in range(n - 2, -1, -1):
        result[i] = p[i] * result[i + 1] + q[i]
    return result


# Строит натуральный кубический сплайн: S''(x_0) = S''(x_n) = 0
# На каждом участке S_i(x) = a_i + b_i*t + c_i*t**2 + d_i*t**3, t = x - x_i
def spline_coefficients(x: list[float], y: list[float]) -> list[tuple[float, float, float, float]]:
    check_nodes(x, y, 2)
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    lower = [0.0] * n
    diagonal = [1.0] * n
    upper = [0.0] * n
    right = [0.0] * n
    for i in range(1, n - 1):
        lower[i] = h[i - 1]
        diagonal[i] = 2 * (h[i - 1] + h[i])
        upper[i] = h[i]
        right[i] = 3 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    c = tridiagonal(lower, diagonal, upper, right)
    coefficients = []
    for i in range(n - 1):
        a = y[i]
        b = (y[i + 1] - y[i]) / h[i] - h[i] * (2 * c[i] + c[i + 1]) / 3
        d = (c[i + 1] - c[i]) / (3 * h[i])
        coefficients.append((a, b, c[i], d))
    return coefficients


# Находит номер интервала, содержащего точку (индексация с нуля)
def find_interval(x: list[float], point: float) -> int:
    if not x[0] <= point <= x[-1]:
        raise ValueError("Точка находится вне интервала")
    for i in range(len(x) - 1):
        if point < x[i + 1] or i == len(x) - 2:
            return i
    raise ValueError("Интервал не найден")


# Вычисляет значение одного участка кубического сплайна
def spline_value(coefficients: tuple[float, float, float, float], t: float) -> float:
    a, b, c, d = coefficients
    return a + b * t + c * t**2 + d * t**3


# Вычисляет вторую производную одного участка сплайна
def spline_second(coefficients: tuple[float, float, float, float], t: float) -> float:
    _, _, c, d = coefficients
    return 2 * c + 6 * d * t


# Выводит коэффициенты, проверки и график сплайна
def show_spline(x: list[float], y: list[float], point: float) -> None:
    coefficients = spline_coefficients(x, y)
    print("\n3.2. Кубический сплайн (вариант 20)")
    show_nodes(x, y)
    print("Участок              Интервал              a              b              c              d")
    for i, values in enumerate(coefficients):
        interval = f"[{x[i]:.5g}; {x[i + 1]:.5g}]"
        print(f"{i + 1:7} {interval:>21}" + "".join(f"{v:15.9f}" for v in values))
        shift = f"(x {-x[i]:+.10g})" if x[i] != 0 else "x"
        print(f"S_{i + 1}(x) =", polynomial_text(list(values), ["", shift, shift + "^2", shift + "^3"]))
    i = find_interval(x, point)
    value = spline_value(coefficients[i], point - x[i])
    print(f"x* = {point}, номер интервала = {i + 1}, S(x*) = {value:.12f}")
    print("Проверка прохождения через узлы (с обеих сторон каждого участка):")
    for j, values in enumerate(coefficients):
        for k in (j, j + 1):
            actual = spline_value(values, x[k] - x[j])
            print(f"S_{j + 1}({x[k]:.5g}) = {actual:.12f}; y = {y[k]:.12f}; ошибка = {abs(actual - y[k]):.3e}")
    print(f"S''({x[0]}) = {spline_second(coefficients[0], 0):.12e}")
    print(f"S''({x[-1]}) = {spline_second(coefficients[-1], x[-1] - x[-2]):.12e}")
    plt.figure()
    for j, values in enumerate(coefficients):
        points = grid(x[j], x[j + 1], 100)
        plt.plot(points, [spline_value(values, t - x[j]) for t in points], label=f"S_{j + 1}(x)")
    plt.scatter(x, y, label="Узлы", zorder=4)
    plt.scatter([point], [value], marker="*", s=100, label="(x*, S(x*))", zorder=5)
    plt.title("3.2. Кубический сплайн (вариант 20)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    
    path = Path(__file__).with_name("3.2.png")
    plt.savefig(path, dpi=300)
    plt.close()


if __name__ == "__main__":
    try:
        point, x, y = read_data(Path(__file__).with_suffix(".txt"))
        show_spline(x, y, point)
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
