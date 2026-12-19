from math import isfinite
from pathlib import Path


# Читает точку x* и таблицу значений функции
def read_data(path: Path) -> tuple[float, list[float], list[float]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 3:
        raise ValueError("Нужны три строки с точкой x*, узлами и значениями функции")
    point = float(lines[0])
    x = list(map(float, lines[1].split()))
    y = list(map(float, lines[2].split()))
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("Нужно хотя бы три пары узлов и значений")
    if not all(isfinite(t) for t in x + y + [point]):
        raise ValueError("Все числа должны быть конечными")
    if any(x[i] >= x[i + 1] for i in range(len(x) - 1)):
        raise ValueError("Узлы должны строго возрастать")
    if not x[0] <= point <= x[-1]:
        raise ValueError("Точка x* находится вне таблицы")
    return point, x, y


# Выбирает три соседних узла с серединой, ближайшей к x*
def find_start(x: list[float], point: float) -> int:
    center = min(range(1, len(x) - 1), key=lambda i: abs(x[i] - point))
    return center - 1


# Дифференцирует многочлен Ньютона второй степени по формулам (3.24) и (3.25)
def differentiate(x: list[float], y: list[float], point: float) -> tuple[float, float]:
    x0, x1, x2 = x
    y0, y1, y2 = y
    left = (y1 - y0) / (x1 - x0)
    right = (y2 - y1) / (x2 - x1)
    difference = (right - left) / (x2 - x0)
    first = left + difference * (2 * point - x0 - x1)
    second = 2 * difference
    return first, second


# Выводит исходную таблицу и отмечает три использованных узла
def show(x: list[float], y: list[float], start: int) -> None:
    print(" i          x_i          y_i      Использован")
    for i, xi in enumerate(x):
        used = "да" if start <= i < start + 3 else ""
        print(f"{i:2} {xi:12g} {y[i]:12g} {used:>12}")


if __name__ == "__main__":
    try:
        point, x, y = read_data(Path(__file__).with_suffix(".txt"))
        start = find_start(x, point)
        first, second = differentiate(x[start:start + 3], y[start:start + 3], point)
        show(x, y, start)
        print(f"x* = {point:g}")
        print(f"f'(x*)  ≈ {first:.12f}")
        print(f"f''(x*) ≈ {second:.12f}")
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
