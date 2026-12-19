from math import acos, isfinite
from pathlib import Path

import matplotlib.pyplot as plt


# Читает точку x* и два набора узлов интерполяции
def read_data(path: Path) -> tuple[float, list[float], list[float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 3:
        raise ValueError("Нужно три строки: x*, узлы а, узлы б")
    point, = map(float, lines[0].split())
    x_a = list(map(float, lines[1].split()))
    x_b = list(map(float, lines[2].split()))
    if not all(isfinite(v) and -1 <= v <= 1 for v in [point] + x_a + x_b):
        raise ValueError("Нужно три строки с числами из [-1, 1]")
    return point, x_a, x_b


# Вычисляет функцию
def f(x: float) -> float:
    return acos(x) + x


# Возвращает произведение линейных множителей в явном виде
def factors(nodes: list[float]) -> str:
    return "".join(f"(x {-v:+.10g})" if v != 0 else "x" for v in nodes)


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


# Находит коэффициенты перед произведениями в формуле Лагранжа
def lagrange_coefficients(x: list[float], y: list[float]) -> list[float]:
    coefficients = []
    for i in range(len(x)):
        denominator = 1.0
        for j in range(len(x)):
            if i != j:
                denominator *= x[i] - x[j]
        coefficients.append(y[i] / denominator)
    return coefficients


# Вычисляет значение многочлена Лагранжа
def lagrange(x: list[float], coefficients: list[float], point: float) -> float:
    result = 0.0
    for i in range(len(x)):
        term = coefficients[i]
        for j in range(len(x)):
            if i != j:
                term *= point - x[j]
        result += term
    return result


# Строит таблицу разделённых разностей Ньютона
def divided_differences(x: list[float], y: list[float]) -> list[list[float]]:
    n = len(x)
    table = [[0.0] * n for _ in range(n)]
    for i in range(n):
        table[i][0] = y[i]
    for k in range(1, n):
        for i in range(n - k):
            table[i][k] = (table[i + 1][k - 1] - table[i][k - 1]) / (x[i + k] - x[i])
    return table


# Вычисляет значение многочлена Ньютона
def newton(x: list[float], table: list[list[float]], point: float) -> float:
    result = table[0][0]
    product = 1.0
    for k in range(1, len(x)):
        product *= point - x[k - 1]
        result += table[0][k] * product
    return result


# Возвращает равномерную сетку для построения графика
def grid(left: float, right: float, count: int = 400) -> list[float]:
    return [left + (right - left) * i / count for i in range(count + 1)]


# Выводит результаты интерполяции и строит общий график
def show_interpolation(name: str, x: list[float], point: float) -> None:
    y = [f(xi) for xi in x]
    check_nodes(x, y, 2)
    coefficients = lagrange_coefficients(x, y)
    table = divided_differences(x, y)
    print(f"\n3.1. Интерполяция ({name})")
    show_nodes(x, y)
    lagrange_terms = [factors(x[:i] + x[i + 1:]) for i in range(len(x))]
    print("L(x) =", polynomial_text(coefficients, lagrange_terms))
    print("Таблица разделённых разностей:")
    print(f"{'x_i':>12}" + "".join(f"{'k=' + str(k):>15}" for k in range(len(x))))
    for i, xi in enumerate(x):
        print(f"{xi:12.6f}" + "".join(f"{table[i][k]:15.9f}" for k in range(len(x) - i)))
    newton_terms = [factors(x[:k]) for k in range(len(x))]
    print("N(x) =", polynomial_text(table[0], newton_terms))
    l_value = lagrange(x, coefficients, point)
    n_value = newton(x, table, point)
    exact = f(point)
    print(f"x* = {point}")
    print(f"L(x*) = {l_value:.12f}")
    print(f"N(x*) = {n_value:.12f}")
    print(f"f(x*) = {exact:.12f}")
    print(f"|f(x*) - L(x*)| = {abs(exact - l_value):.12e}")
    print(f"|f(x*) - N(x*)| = {abs(exact - n_value):.12e}")
    print(f"|L(x*) - N(x*)| = {abs(l_value - n_value):.12e}")
    points = grid(min(x[0], point), max(x[-1], point))
    plt.figure()
    plt.plot(points, [f(t) for t in points], label="f(x)")
    plt.plot(points, [lagrange(x, coefficients, t) for t in points], "--", label="Лагранж")
    plt.plot(points, [newton(x, table, t) for t in points], ":", label="Ньютон")
    plt.scatter(x, y, label="Узлы", zorder=4)
    plt.scatter([point], [exact], marker="*", s=100, label="(x*, f(x*))", zorder=5)
    plt.scatter([point], [l_value], marker="x", label="(x*, L(x*)) = (x*, N(x*))", zorder=6)
    plt.axvline(point, linestyle=":", alpha=0.4)
    plt.title(f"3.1. Интерполяция ({name})")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    
    path = Path(__file__).with_name(f"3.1_{name}.png")
    plt.savefig(path, dpi=300)
    plt.close()


if __name__ == "__main__":
    try:
        point, x_a, x_b = read_data(Path(__file__).with_suffix(".txt"))
        show_interpolation("а", x_a, point)
        show_interpolation("б", x_b, point)
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")