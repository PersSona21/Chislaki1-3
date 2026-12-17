from fractions import Fraction
from pathlib import Path

# Читает из файла матрицу коэффициентов A и вектор правой части b
def read_system(path: Path) -> tuple[list[list[Fraction]], list[Fraction]]:
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append([Fraction(value) for value in line.split()])
    if not rows or any(len(row) != len(rows) + 1 for row in rows):
        raise ValueError("Ожидаются n строк, в каждой n коэффициентов и правая часть")
    # отдельно левая A и правая b части
    return [row[:-1] for row in rows], [row[-1] for row in rows]

# Возвращает единичную матрицу размера n × n.
def identity(n: int) -> list[list[Fraction]]:
    return [[Fraction(i == j) for j in range(n)] for i in range(n)]


# Печатает название матрицы и её строки
def show(name: str, matrix: list[list[Fraction]]) -> None:
    print(name)
    width = max(len(str(value)) for row in matrix for value in row)
    for row in matrix:
        print("  ".join(str(value).rjust(width) for value in row))
    print()


# Возвращает произведение матриц A и B
def multiply(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    result = []
    for row in a:
        new_row = []
        for j in range(len(b[0])):
            value = Fraction(0)
            for k in range(len(b)):
                value += row[k] * b[k][j]
            new_row.append(value)
        result.append(new_row)
    return result


# Возвращает L, U, итоговый порядок строк и число перестановок
def decompose(a: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[list[Fraction]], list[int], int]:
    n = len(a)
    lower = identity(n)
    upper = [row.copy() for row in a]
    order = list(range(n))
    swaps = 0

    for k in range(n):
        
        pivot = k
        for i in range(k + 1, n):
            if abs(upper[i][k]) > abs(upper[pivot][k]):
                pivot = i
        if upper[pivot][k] == 0:
            raise ValueError("Матрица вырождена. Единственного решения и обратной матрицы нет")
        if pivot != k:
            upper[k], upper[pivot] = upper[pivot], upper[k]
            order[k], order[pivot] = order[pivot], order[k]
            # Переносим коэффициенты исключения, записанные на предыдущих шагах
            lower[k][:k], lower[pivot][:k] = lower[pivot][:k], lower[k][:k]
            swaps += 1
        for i in range(k + 1, n):
            factor = upper[i][k] / upper[k][k]
            lower[i][k] = factor
            for j in range(k, n):
                upper[i][j] -= factor * upper[k][j]

    return lower, upper, order, swaps


# Находит вектор решения по готовому LU-разложению и правой части b
def solve(lower: list[list[Fraction]], upper: list[list[Fraction]], order: list[int], b: list[Fraction]) -> list[Fraction]:
    n = len(b)
    # Прямая подстановка: L z = P b
    z = [b[i] for i in order]
    for i in range(n):
        for j in range(i):
            z[i] -= lower[i][j] * z[j]
    # Обратная подстановка: U x = z
    x = [Fraction(0)] * n
    for i in reversed(range(n)):
        value = z[i]
        for j in range(i + 1, n):
            value -= upper[i][j] * x[j]
        x[i] = value / upper[i][i]
    return x


if __name__ == "__main__":
    # Читаем входные данные
    input_file = Path(__file__).with_suffix(".txt")
    try:
        a, b = read_system(input_file)
        lower, upper, order, swaps = decompose(a)
    except (OSError, ValueError, ZeroDivisionError) as error:
        raise SystemExit(f"Ошибка: {error}")

    # решение
    n = len(a)
    unit = identity(n)
    p = [unit[i] for i in order]
    x = solve(lower, upper, order, b)

    # обратная матрица
    inverse = identity(n)

    for j in range(n):
        column = solve(lower, upper, order, unit[j])
        for i in range(n):
            inverse[i][j] = column[i]
    
    lu = multiply(lower, upper)
    pa = multiply(p, a)
    check = multiply(a, inverse)

    show("L", lower)
    show("U", upper)
    show("P", p)
    show("L * U", lu)
    show("P * A", pa)
    print("L * U = P * A:", lu == pa)
    print()

    print("x =", ", ".join(map(str, x)))
    
    det = (-1) ** swaps
    
    for i in range(n):
        det *= upper[i][i]
    
    print("det(A) =", det)
    
    show("Обратная матрица", inverse)
    show("A * A^(-1)", check)
    print("A * A^(-1) = E:", check == unit)