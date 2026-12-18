from math import isfinite, log, log10, sqrt
from pathlib import Path


# Считывает точность, параметр a и начальную точку пересечения графиков
def read_data(path: Path) -> tuple[float, float, float, float]:
    epsilon, a, x, y = map(float, path.read_text(encoding="utf-8-sig").split())
    if not all(isfinite(v) for v in (epsilon, a, x, y)):
        raise ValueError("Все числа должны быть конечными")
    if epsilon <= 0:
        raise ValueError("Точность должна быть положительной")
    return epsilon, a, x, y


# Вычисляет левые части двух уравнений
def system(x: float, y: float, a: float) -> tuple[float, float]:
    return x**2 - 2 * log10(y) - 1, x**2 - a * x * y + a


# Вычисляет обе новые координаты по предыдущей паре
def simple_step(x: float, y: float, a: float) -> tuple[float, float]:
    return sqrt(1 + 2 * log10(y)), x / a + 1 / x


# Находит поправки Ньютона через определитель матрицы Якоби
def newton_step(x: float, y: float, a: float) -> tuple[float, float]:
    f, g = system(x, y, a)
    j11 = 2 * x
    j12 = -2 / (y * log(10))
    j21 = 2 * x - a * y
    j22 = -a * x
    det = j11 * j22 - j12 * j21
    if det == 0:
        raise ValueError("Определитель матрицы Якоби равен нулю")
    dx = (f * j22 - j12 * g) / det
    dy = (j11 * g - j21 * f) / det
    return x - dx, y - dy


# Сохраняет приближения до достижения точности по шагу и невязке
def solve(x: float, y: float, a: float, epsilon: float,
          use_newton: bool) -> list[tuple[float, float]]:
    history = [(x, y)]
    for _ in range(1_000):
        if use_newton:
            next_x, next_y = newton_step(x, y, a)
        else:
            next_x, next_y = simple_step(x, y, a)
        if next_x <= 0 or next_y <= 0:
            raise ValueError("Итерация вышла из области положительных координат")
        history.append((next_x, next_y))
        step = max(abs(next_x - x), abs(next_y - y))
        f, g = system(next_x, next_y, a)
        if step <= epsilon and max(abs(f), abs(g)) <= epsilon:
            return history
        x, y = next_x, next_y
    raise ValueError("Точность не достигнута за 1000 итераций")


# Выводит максимальную ошибку по координатам и максимальную невязку
def show(name: str, history: list[tuple[float, float]],
         reference: tuple[float, float], a: float, epsilon: float) -> None:
    print(name)
    print("Шаг         x1             x2      Погрешность      Невязка")
    first = None
    for k, (x, y) in enumerate(history):
        error = max(abs(x - reference[0]), abs(y - reference[1]))
        if first is None and error <= epsilon:
            first = k
        f, g = system(x, y, a)
        print(f"{k:3} {x:14.10f} {y:14.10f} {error:14.5e} {max(abs(f), abs(g)):12.5e}")
    print("Решение:", history[-1])
    print("Первый шаг с погрешностью <= epsilon:", first if first is not None else "нет")
    print("Итераций до остановки по шагу и невязке:", len(history) - 1)


if __name__ == "__main__":
    try:
        epsilon, a, x, y = read_data(Path(__file__).with_suffix(".txt"))
        simple = solve(x, y, a, epsilon, False)
        newton = solve(x, y, a, epsilon, True)

        # Уточняем решение для анализа погрешности
        x, y = newton[-1]
        reference = solve(x, y, a, min(epsilon, 1e-13), True)[-1]
        print("Точность:", epsilon)
        print("Уточнённое решение:", reference)
        show("Метод простой итерации", simple, reference, a, epsilon)
        show("Метод Ньютона", newton, reference, a, epsilon)
        print(f"Ньютон быстрее на {len(simple) - len(newton)} шаг(а/ов)")
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
