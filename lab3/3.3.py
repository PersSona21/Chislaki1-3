from math import isfinite
from pathlib import Path

import matplotlib.pyplot as plt


# Читает узлы и табличные значения функции
def read_data(path: Path) -> tuple[list[float], list[float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 2:
        raise ValueError("Нужно две строки: узлы x_i и значения y_i")
    x = list(map(float, lines[0].split()))
    y = list(map(float, lines[1].split()))
    check_nodes(x, y, 4)
    return x, y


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


# Решает СЛАУ методом Гаусса с выбором главного элемента
def gauss(matrix: list[list[float]], right: list[float]) -> list[float]:
    n = len(right)
    a = [row[:] + [value] for row, value in zip(matrix, right)]
    for k in range(n):
        pivot = max(range(k, n), key=lambda i: abs(a[i][k]))
        if a[pivot][k] == 0:
            raise ValueError("Матрица системы вырождена")
        a[k], a[pivot] = a[pivot], a[k]
        for i in range(k + 1, n):
            multiplier = a[i][k] / a[k][k]
            for j in range(k, n + 1):
                a[i][j] -= multiplier * a[k][j]
    result = [0.0] * n
    for i in range(n - 1, -1, -1):
        result[i] = (a[i][n] - sum(a[i][j] * result[j] for j in range(i + 1, n))) / a[i][i]
    return result


# Составляет и решает систему нормальных уравнений МНК
def least_squares(x: list[float], y: list[float], degree: int) -> list[float]:
    check_nodes(x, y, degree + 1)
    n = degree + 1
    matrix = [[sum(t**(i + j) for t in x) for j in range(n)] for i in range(n)]
    right = [sum(yi * xi**i for xi, yi in zip(x, y)) for i in range(n)]
    return gauss(matrix, right)


# Вычисляет многочлен по его коэффициентам
def polynomial(coefficients: list[float], x: float) -> float:
    return sum(value * x**i for i, value in enumerate(coefficients))


# Вычисляет среднеквадратическую ошибку по всем исходным точкам
def mse(x: list[float], y: list[float], coefficients: list[float]) -> float:
    return sum((polynomial(coefficients, xi) - yi)**2 for xi, yi in zip(x, y)) / len(x)


# Сравнивает многочлены первой, второй и третьей степени
def show_least_squares(x: list[float], y: list[float]) -> None:
    print("\n3.3. Метод наименьших квадратов (вариант 20)")
    show_nodes(x, y)
    points = grid(x[0], x[-1])
    errors = []
    plt.figure()
    plt.scatter(x, y, label="Исходные данные", zorder=4)
    for degree in range(1, 4):
        coefficients = least_squares(x, y, degree)
        terms = [""] + ["x" if i == 1 else f"x^{i}" for i in range(1, degree + 1)]
        error = mse(x, y, coefficients)
        errors.append(error)
        print(f"Степень {degree}:")
        for i, value in enumerate(coefficients):
            print(f"a_{i} = {value:.12f}")
        print(f"P_{degree}(x) =", polynomial_text(coefficients, terms))
        print(f"MSE{degree} = {error:.12e}")
        print(f"SSE{degree} = {error * len(x):.12e}")
        plt.plot(points, [polynomial(coefficients, t) for t in points], label=f"P_{degree}(x)")
    best = min(range(3), key=lambda i: errors[i])
    print(f"Наименьшая MSE по исходным точкам у P_{best + 1}(x)")
    plt.title("3.3. Метод наименьших квадратов (вариант 20)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.grid()
    plt.legend()
    plt.tight_layout()
    path = Path(__file__).with_name("3.3.png")
    plt.savefig(path, dpi=300)
    plt.close()

if __name__ == "__main__":
    try:
        x, y = read_data(Path(__file__).with_suffix(".txt"))
        show_least_squares(x, y)
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
