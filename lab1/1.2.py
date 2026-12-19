from fractions import Fraction
from pathlib import Path


# Читает нижнюю, главную и верхнюю диагонали, затем правую часть
def read_system(path: Path) -> tuple[list[Fraction], list[Fraction], list[Fraction], list[Fraction]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) != 4:
        raise ValueError("В файле должно быть четыре строки")
    lower, main_diag, upper, rhs = [
        [Fraction(value) for value in line.split()] for line in lines
    ]
    n = len(main_diag)
    if n == 0 or len(lower) != n - 1 or len(upper) != n - 1 or len(rhs) != n:
        raise ValueError("Длины строк должны быть n-1, n, n-1 и n")
    return lower, main_diag, upper, rhs


# Возвращает прогоночные коэффициенты P, Q и решение системы
def sweep(lower: list[Fraction], main_diag: list[Fraction],
          upper: list[Fraction], rhs: list[Fraction]
          ) -> tuple[list[Fraction], list[Fraction], list[Fraction]]:
    n = len(main_diag)
    p = [Fraction(0)] * n
    q = [Fraction(0)] * n

    # Прямой ход
    for i in range(n):
        denominator = main_diag[i]
        numerator = rhs[i]
        if i > 0:
            denominator += lower[i - 1] * p[i - 1] # b(i) + a(i)P(i-1) нижняя часть
            numerator -= lower[i - 1] * q[i - 1] # d(i) - a(i)Q(i-1) верхняя часть
        if denominator == 0:
            raise ValueError(f"Нулевой знаменатель прогонки в строке {i + 1}")
        if i < n - 1: # все кроме последнего случая
            p[i] = -upper[i] / denominator
        q[i] = numerator / denominator

    # Обратный ход
    x = q.copy()
    for i in range(n - 2, -1, -1):
        x[i] = p[i] * x[i + 1] + q[i]
    return p, q, x


if __name__ == "__main__":
    try:
        lower, main_diag, upper, rhs = read_system(Path(__file__).with_suffix(".txt"))
        p, q, x = sweep(lower, main_diag, upper, rhs)
    except (OSError, ValueError, ZeroDivisionError) as error:
        raise SystemExit(f"Ошибка: {error}")

    print("Прогоночные коэффициенты")
    for i in range(len(x)):
        print(f"P{i + 1} = {p[i]}, Q{i + 1} = {q[i]}")
    print("x =", ", ".join(map(str, x)))
