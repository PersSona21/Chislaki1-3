from math import atan2, cos, hypot, isfinite, sin
from pathlib import Path


# Читает точность и симметричную матрицу
def read_matrix(path: Path) -> tuple[float, list[list[float]]]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    if len(lines) < 2:
        raise ValueError("Нужны точность и хотя бы одна строка")
    epsilon = float(lines[0])
    if not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Неверно задана точность")
    a = [[float(value) for value in line.split()] for line in lines[1:]]
    n = len(a)
    if any(len(row) != n for row in a):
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


# Возвращает собственные значения и матрицу собственных векторов
def jacobi(a: list[list[float]], epsilon: float) -> tuple[list[float], list[list[float]]]:
    n = len(a)
    current = [row.copy() for row in a]
    vectors = [[float(i == j) for j in range(n)] for i in range(n)]
    steps = 0

    while True:
        # Ищем наибольший по модулю элемент над диагональю
        p = q = 0
        largest = 0.0
        error = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                value = abs(current[i][j])
                # длина вектора
                error = hypot(error, value)
                if value > largest:
                    p, q = i, j
                    largest = value
        print(f"Вращений: {steps}, епсилон: {error:.8g}")
        if error <= epsilon:
            return [current[i][i] for i in range(n)], vectors

        # Вычисляем угол и строим матрицу вращения
        angle = 0.5 * atan2(2 * current[p][q], current[p][p] - current[q][q])
        c, s = cos(angle), sin(angle)
        rotation = [[float(i == j) for j in range(n)] for i in range(n)]
        rotation[p][p] = rotation[q][q] = c
        rotation[p][q] = -s
        rotation[q][p] = s
        transpose = [list(column) for column in zip(*rotation)]
        current = multiply(transpose, multiply(current, rotation)) # A(k+1) = Ut Ak U
        current[p][q] = current[q][p] = 0.0 # зануляем значения
        vectors = multiply(vectors, rotation)
        steps += 1


# Печатает название матрицы и выводит её построчно
def show(name: str, matrix: list[list[float]]) -> None:
    print(name)
    for row in matrix:
        print(" ".join(f"{value:12.7f}" for value in row))


if __name__ == "__main__":
    try:
        epsilon, a = read_matrix(Path(__file__).with_suffix(".txt"))
    except (OSError, ValueError) as error:
        raise SystemExit(f"Ошибка: {error}")

    print("Заданная точность:", epsilon)
    values, vectors = jacobi(a, epsilon)
    n = len(a)
    for j in range(n):
        column = [vectors[i][j] for i in range(n)]
        print(f"Собственное значение {j + 1}: {values[j]:.7f}")
        print("Собственный вектор:", ", ".join(f"{v:.7f}" for v in column))
    show("Матрица собственных векторов V", vectors)
    av = multiply(a, vectors)
    vl = [[vectors[i][j] * values[j] for j in range(n)] for i in range(n)]
    show("A * V", av)
    show("V * Lambda", vl)
    residual = max(abs(av[i][j] - vl[i][j]) for i in range(n) for j in range(n))
    print("Максимальное расхождение:", residual)
    print("Расхождение в пределах заданной точности:", residual <= epsilon)