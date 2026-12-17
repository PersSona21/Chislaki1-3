from fractions import Fraction
from math import isfinite
from pathlib import Path
from runpy import run_path


# Читает точность, матрицу и правую часть
def read_system(path: Path) -> tuple[Fraction, list[list[Fraction]], list[Fraction]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 2:
        raise ValueError("Нужны точность и хотя бы одно уравнение")
    epsilon = Fraction(lines[0].strip())
    if epsilon <= 0:
        raise ValueError("Точность должна быть положительной")
    rows = [[Fraction(value) for value in line.split()] for line in lines[1:]]
    if any(len(row) != len(rows) + 1 for row in rows):
        raise ValueError("В каждой строке нужны n коэффициентов и правая часть")
    return epsilon, [row[:-1] for row in rows], [row[-1] for row in rows]


# Считает полные проходы до достижения заданной ошибки относительно эталона
def iterate(a: list[list[float]], b: list[float], epsilon: Fraction,
            reference: list[Fraction], seidel: bool) -> tuple[list[float], int]:
    n = len(b)
    x = [0.0] * n
    for steps in range(100_001):
        error = max(abs(Fraction(x[i]) - reference[i]) for i in range(n))
        if error <= epsilon:
            return x, steps
        if steps == 100_000:
            break
        previous = x.copy()
        # Для Зейделя берём уже обновлённые координаты текущего прохода
        values = x if seidel else previous
        for i in range(n):
            total = b[i]
            for j in range(n):
                if j != i:
                    total -= a[i][j] * values[j]
            x[i] = total / a[i][i]
        if x == previous:
            raise ValueError("Приближение перестало меняться до достижения точности")
    raise ValueError("Точность не достигнута за 100000 итераций")


if __name__ == "__main__":
    try:
        epsilon, matrix, rhs = read_system(Path(__file__).with_suffix(".txt"))
        a = [[float(value) for value in row] for row in matrix]
        b = [float(value) for value in rhs]
        if any(a[i][i] == 0 for i in range(len(a))):
            raise ValueError("Для итераций нужны ненулевые диагональные элементы")
        
        reference = (-8, 4, -5, -5)
        print("Заданная точность:", epsilon)
        print("Точное решение:", ", ".join(map(str, reference)))
        counts = []
        for name, seidel in [("Метод простых итераций", False), ("Метод Зейделя", True)]:
            x, steps = iterate(a, b, epsilon, reference, seidel)
            print(name)
            print("x =", ", ".join(map(str, x)))
            print("Итераций:", steps)
            counts.append(steps)
        print(f"Метод Зейделя быстрее на {counts[0] - counts[1]} итераций")
    except (OSError, ValueError, ZeroDivisionError, OverflowError) as error:
        raise SystemExit(f"Ошибка: {error}")
