from math import isfinite
from pathlib import Path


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


# Находит производные по локальному интерполяционному многочлену второй степени
def differentiate(x: list[float], y: list[float], point: float) -> tuple[float, float, int]:
    check_nodes(x, y, 3)
    if not x[0] <= point <= x[-1]:
        raise ValueError("Точка находится вне таблицы")
    # Выбираем три соседних узла с серединой, ближайшей к x*
    candidates = [i for i in range(len(x) - 2) if x[i] <= point <= x[i + 2]]
    start = min(candidates, key=lambda i: abs(x[i + 1] - point))
    x0, x1, x2 = x[start:start + 3]
    y0, y1, y2 = y[start:start + 3]
    first01 = (y1 - y0) / (x1 - x0)
    first12 = (y2 - y1) / (x2 - x1)
    second012 = (first12 - first01) / (x2 - x0)
    first = first01 + second012 * (2 * point - x0 - x1)
    second = 2 * second012
    return first, second, start


# Выводит исходную таблицу, использованные узлы и производные
def show_differentiation(x: list[float], y: list[float], point: float) -> None:
    print("\n3.4. Численное дифференцирование (вариант 20)")
    show_nodes(x, y)
    first, second, start = differentiate(x, y, point)
    print(f"x* = {point}")
    print("Использованные узлы:")
    for i in range(start, start + 3):
        print(f"x_{i} = {x[i]}, y_{i} = {y[i]:.12f}")
    print(f"f'(x*)  = {first:.12f}")
    print(f"f''(x*) = {second:.12f}")


if __name__ == "__main__":
    try:
        point, x, y = read_data(Path(__file__).with_suffix(".txt"))
        show_differentiation(x, y, point)
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
