from math import fsum, isfinite
from pathlib import Path

from matplotlib.figure import Figure


# Читает исходные точки для приближения многочленами степеней 1, 2 и 3
def read_data(path: Path) -> tuple[list[float], list[float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 2:
        raise ValueError("Нужны две строки с узлами и значениями функции")
    x = list(map(float, lines[0].split()))
    y = list(map(float, lines[1].split()))
    if len(x) != len(y) or len(set(x)) < 4:
        raise ValueError("Для кубического многочлена нужны хотя бы четыре разных x и их y")
    if not all(isfinite(t) for t in x + y):
        raise ValueError("Все числа должны быть конечными")
    return x, y


# Решает нормальную систему методом Гаусса с выбором главного элемента
def gauss(matrix: list[list[float]], right: list[float]) -> list[float]:
    n = len(right)
    a = [row + [value] for row, value in zip(matrix, right)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(a[i][k]))
        if a[pivot][k] == 0:
            raise ValueError("Нормальная система вырождена")
        a[k], a[pivot] = a[pivot], a[k]
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            for j in range(k, n + 1):
                a[i][j] -= factor * a[k][j]
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = sum(a[i][j] * result[j] for j in range(i + 1, n))
        result[i] = (a[i][n] - total) / a[i][i]
    return result


# Составляет нормальную систему МНК по формуле (3.17) из сборника
def least_squares(x: list[float], y: list[float], degree: int) -> list[float]:
    n = degree + 1
    sums = [fsum(t**k for t in x) for k in range(2 * degree + 1)]
    matrix = [[sums[i + j] for j in range(n)] for i in range(n)]
    right = [fsum(yi * xi**i for xi, yi in zip(x, y)) for i in range(n)]
    return gauss(matrix, right)


# Вычисляет значение многочлена a₀ + a₁x + ... + aₙxⁿ
def polynomial(coefficients: list[float], x: float) -> float:
    return fsum(a * x**i for i, a in enumerate(coefficients))


# Выводит многочлен, сумму квадратов ошибок и среднюю квадратичную ошибку
def show(x: list[float], y: list[float], coefficients: list[float]) -> float:
    degree = len(coefficients) - 1
    expression = f"{coefficients[0]:.12g}"
    print(f"\nСтепень {degree}")
    for i, a in enumerate(coefficients):
        print(f"a_{i} = {a:.12f}")
        if i > 0:
            sign = "+" if a >= 0 else "-"
            term = "x" if i == 1 else f"x^{i}"
            expression += f" {sign} {abs(a):.12g} * {term}"
    sse = fsum((polynomial(coefficients, xi) - yi)**2 for xi, yi in zip(x, y))
    mse = sse / len(x)
    print(f"P{degree}(x) = {expression}")
    print(f"SSE{degree} = {sse:.10e}")
    print(f"MSE{degree} = {mse:.10e}")
    return mse


# Сохраняет исходные точки и три многочлена на одном графике
def plot(x: list[float], y: list[float], polynomials: list[list[float]]) -> None:
    left, right = min(x), max(x)
    grid = [left + (right - left) * i / 400 for i in range(401)]
    figure = Figure(figsize=(9, 5), layout="constrained")
    ax = figure.subplots()
    ax.scatter(x, y, color="#152039", label="Исходные точки", zorder=4)
    for degree, coefficients in enumerate(polynomials, 1):
        values = [polynomial(coefficients, t) for t in grid]
        ax.plot(grid, values, label=f"P{degree}(x)", linewidth=2)
    ax.set(title="Метод наименьших квадратов · Вариант 20", xlabel="x", ylabel="y")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower left")
    path = Path(__file__).with_suffix(".png")
    figure.savefig(path, dpi=200)
    print("График:", path.name)


if __name__ == "__main__":
    try:
        x, y = read_data(Path(__file__).with_suffix(".txt"))
        print("Исходные точки:", list(zip(x, y)))
        polynomials = [least_squares(x, y, degree) for degree in range(1, 4)]
        errors = []
        for coefficients in polynomials:
            errors.append(show(x, y, coefficients))
        best = errors.index(min(errors)) + 1
        print(f"Наименьшая MSE по исходным точкам у P{best}(x)")
        plot(x, y, polynomials)
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
