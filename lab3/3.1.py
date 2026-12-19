from math import acos, isfinite, prod
from pathlib import Path

from matplotlib.figure import Figure


# Читает точку x* и два набора узлов варианта 20
def read_data(path: Path) -> tuple[float, list[float], list[float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 3:
        raise ValueError("Нужны точка x* и две строки с узлами")
    point = float(lines[0])
    x_a = list(map(float, lines[1].split()))
    x_b = list(map(float, lines[2].split()))
    if not all(isfinite(t) and -1 <= t <= 1 for t in [point] + x_a + x_b):
        raise ValueError("Аргумент arccos должен лежать в [-1, 1]")
    for x in (x_a, x_b):
        if len(x) < 2 or len(set(x)) != len(x):
            raise ValueError("В каждом наборе нужны хотя бы два различных узла без повторений")
    return point, x_a, x_b


# Вычисляет исходную функцию в радианах
def f(x: float) -> float:
    return acos(x) + x


# Находит коэффициенты при произведениях в формуле Лагранжа
def lagrange_coefficients(x: list[float], y: list[float]) -> list[float]:
    coefficients = []
    for i, xi in enumerate(x):
        denominator = prod(xi - xj for j, xj in enumerate(x) if j != i)
        coefficients.append(y[i] / denominator)
    return coefficients


# В каждом слагаемом пропускаем множитель с номером i
def lagrange(x: list[float], coefficients: list[float], point: float) -> float:
    value = 0.0
    for i, coefficient in enumerate(coefficients):
        value += coefficient * prod(point - xj for j, xj in enumerate(x) if j != i)
    return value


# Строит таблицу разделённых разностей по столбцам
def divided_differences(x: list[float], y: list[float]) -> list[list[float]]:
    table = [[yi] for yi in y]
    for k in range(1, len(x)):
        for i in range(len(x) - k):
            difference = (table[i + 1][k - 1] - table[i][k - 1]) / (x[i + k] - x[i])
            table[i].append(difference)
    return table


# Вычисляет многочлен Ньютона по первой строке таблицы
def newton(x: list[float], table: list[list[float]], point: float) -> float:
    value = table[0][0]
    product = 1.0
    for k in range(1, len(x)):
        product *= point - x[k - 1]
        value += table[0][k] * product
    return value


# Записывает многочлен как сумму произведений линейных множителей
def polynomial_text(coefficients: list[float], factors: list[list[float]]) -> str:
    result = ""
    for value, nodes in zip(coefficients, factors):
        if result:
            result += " - " if value < 0 else " + "
        elif value < 0:
            result = "-"
        result += f"{abs(value):.12g}"
        for node in nodes:
            result += f" * (x {-node:+g})" if node else " * x"
    return result


# Сравнивает результаты в заданной точке и выводит оба многочлена
def show(name: str, x: list[float], point: float, coefficients: list[float],
         table: list[list[float]]) -> None:
    print(f"\nНабор {name}, f(x) = arccos(x) + x")
    print("Таблица узлов и разделённых разностей")
    print(f"{'x_i':>10} {'y_i':>15}" + "".join(f"{'k=' + str(k):>15}" for k in range(1, len(x))))
    for xi, row in zip(x, table):
        print(f"{xi:10g}" + "".join(f"{value:15.10f}" for value in row))
    print("L(x) =", polynomial_text(coefficients, [x[:i] + x[i + 1:] for i in range(len(x))]))
    print("N(x) =", polynomial_text(table[0], [x[:i] for i in range(len(x))]))
    l_value = lagrange(x, coefficients, point)
    n_value = newton(x, table, point)
    exact = f(point)
    print(f"x* = {point:g}, f(x*) = {exact:.12f}")
    print(f"L(x*) = {l_value:.12f}, абсолютная погрешность = {abs(exact - l_value):.8e}")
    print(f"N(x*) = {n_value:.12f}, абсолютная погрешность = {abs(exact - n_value):.8e}")
    print(f"|L(x*) - N(x*)| = {abs(l_value - n_value):.8e}")


# Совпадающие графики многочленов показываем сплошной и штриховой линиями
def plot(name: str, x: list[float], y: list[float], point: float,
         coefficients: list[float], table: list[list[float]]) -> None:
    left, right = min(x + [point]), max(x + [point])
    grid = [left + (right - left) * i / 400 for i in range(400)] + [right]
    exact = [f(t) for t in grid]
    l_values = [lagrange(x, coefficients, t) for t in grid]
    n_values = [newton(x, table, t) for t in grid]
    figure = Figure(figsize=(9, 6.5), layout="constrained")
    ax, errors = figure.subplots(2, 1, sharex=True, height_ratios=[3, 1])
    ax.plot(grid, exact, color="#0c836c", label="arccos(x) + x")
    ax.plot(grid, l_values, color="#235298", linewidth=3, label="Лагранж")
    ax.plot(grid, n_values, "--", color="#ffb648", linewidth=1.8, label="Ньютон")
    ax.scatter(x, y, color="#152039", zorder=4, label="Узлы")
    ax.axvline(point, linestyle=":", color="gray", label=f"x* = {point:g}")
    ax.scatter(point, f(point), s=100, facecolors="none", edgecolors="#ad1640",
               zorder=5, label="f(x*)")
    ax.scatter(point, lagrange(x, coefficients, point), marker="x", color="#ad1640",
               zorder=6, label="L(x*) и N(x*)")
    ax.set(title=f"Интерполяция, набор {name} · Вариант 20", ylabel="y")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    # Оба метода строят один и тот же интерполяционный многочлен
    error = abs(f(point) - lagrange(x, coefficients, point))
    errors.plot(grid, [abs(a - b) for a, b in zip(exact, l_values)], color="#235298")
    errors.axvline(point, linestyle=":", color="gray")
    errors.scatter(point, error, color="#ad1640", zorder=4)
    errors.set(xlabel="x", ylabel="|f(x) − L(x)|", ylim=(0, None))
    errors.set_title(f"Абсолютная погрешность при x* = {point:g} равна {error:.6g}", fontsize=10)
    errors.grid(alpha=0.25)
    path = Path(__file__).with_name(f"3.1_{name}.png")
    figure.savefig(path, dpi=200)
    print("График:", path.name)


if __name__ == "__main__":
    try:
        point, x_a, x_b = read_data(Path(__file__).with_suffix(".txt"))
        for name, x in [("а", x_a), ("б", x_b)]:
            y = [f(t) for t in x]
            coefficients = lagrange_coefficients(x, y)
            table = divided_differences(x, y)
            show(name, x, point, coefficients, table)
            plot(name, x, y, point, coefficients, table)
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
