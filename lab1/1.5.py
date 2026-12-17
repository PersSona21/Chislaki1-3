from cmath import sqrt
from math import hypot, isfinite
from pathlib import Path


# Читает точность и квадратную матрицу
def read_matrix(path: Path) -> tuple[float, list[list[float]]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 2:
        raise ValueError("Нужны точность и хотя бы одна строка матрицы")
    epsilon = float(lines[0])
    if not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Неверно задана точность")
    a = [[float(value) for value in line.split()] for line in lines[1:]]
    if any(len(row) != len(a) for row in a):
        raise ValueError("Матрица должна быть квадратной")
    
    return epsilon, a


# Умножает две квадратные матрицы
def multiply(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    result = []
    for row in a:
        new_row = []
        for j in range(len(b[0])):
            value = 0
            for k in range(len(b)):
                value += row[k] * b[k][j]
            new_row.append(value)
        result.append(new_row)
    return result


# Строит Q и R с помощью отражений Хаусхолдера
def qr(a: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
    n = len(a)
    q = [[float(i == j) for j in range(n)] for i in range(n)]
    r = [row.copy() for row in a]
    for k in range(n - 1):
        # Копируем часть текущего столбца от диагонали вниз
        v = [0.0] * n
        for i in range(k, n):
            v[i] = r[i][k]
        length = hypot(*v)
        if length == 0:
            continue
        sign = 1 if v[k] >= 0 else -1
        v[k] += sign * length

        # H = E - 2 v vᵀ / (vᵀ v)
        denominator = sum(value * value for value in v)
        h = [[float(i == j) for j in range(n)] for i in range(n)]
        for i in range(k, n):
            for j in range(k, n):
                h[i][j] -= 2 * v[i] * v[j] / denominator

        r = multiply(h, r)
        q = multiply(q, h)
        for i in range(k + 1, n):
            r[i][k] = 0.0
    return q, r


# Находит корни характеристического уравнения верхнего блока 2 на 2
def block_roots(a: list[list[float]]) -> tuple[complex, complex]:
    b, c = a[0][:2]
    d, e = a[1][:2]
    center = (b + e) / 2
    delta = sqrt(((b - e) / 2) ** 2 + c * d)
    return center + delta, center - delta


# Проверяет столбцы слева направо и выделяет сошедшиеся значения
def eigenvalues(a: list[list[float]], epsilon: float) -> list[complex]:
    current = [row.copy() for row in a]
    values = []
    steps = 0
    previous_pair = None
    while current:
        n = len(current)
        # Норма всех элементов под первым диагональным элементом
        below = hypot(*(row[0] for row in current[1:]))
        if below <= epsilon:
            values.append(complex(current[0][0]))
            current = [row[1:] for row in current[1:]]
            previous_pair = None
            steps = 0
            continue

        # Проверяем отделение блока и изменение его комплексных корней
        roots = block_roots(current)
        below_block = hypot(*(value for row in current[2:] for value in row[:2]))
        if roots[0].imag != 0 and below_block <= epsilon:
            if previous_pair is not None and abs(roots[0] - previous_pair[0]) <= epsilon:
                values.extend(roots)
                current = [row[2:] for row in current[2:]]
                previous_pair = None
                steps = 0
                continue
            previous_pair = roots
        else:
            previous_pair = None

        if steps >= 10_000:
            raise ValueError("QR-итерации не сошлись за 10000 шагов")
        q, r = qr(current)
        current = multiply(r, q)
        steps += 1
    return values


# Печатает название матрицы и её строки
def show(name: str, matrix: list[list[float]]) -> None:
    print(name)
    for row in matrix:
        print(" ".join(f"{value:12.7f}" for value in row))


# Выводит разложение и собственные значения
def show_solution(a: list[list[float]], epsilon: float) -> None:
    q, r = qr(a)
    show("A", a)
    show("Q", q)
    show("R", r)
    show("Q * R", multiply(q, r))
    print("Собственные значения:")
    for value in eigenvalues(a, epsilon):
        if value.imag == 0:
            print(f"{value.real:.8g}")
        else:
            print(f"{value.real:.8g}{value.imag:+.8g}i")


if __name__ == "__main__":
    try:
        epsilon, a = read_matrix(Path(__file__).with_suffix(".txt"))
        print("Точность:", epsilon)
        show_solution(a, epsilon)
        print("\nПример с комплексными собственными значениями")
        example = [[1.0, -2.0], [2.0, 1.0]]
        show_solution(example, epsilon)
    except (OSError, ValueError, OverflowError) as error:
        raise SystemExit(f"Ошибка: {error}")
