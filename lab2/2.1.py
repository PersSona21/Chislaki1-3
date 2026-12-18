from math import cos, isfinite, sqrt, tan
from pathlib import Path


# Читает точность, границы отрезка и начальное приближение по графику
def read_data(path: Path) -> tuple[float, float, float, float]:
    epsilon, left, right, start = map(float, path.read_text(encoding="utf-8-sig").split())
    if not all(isfinite(v) for v in (epsilon, left, right, start)):
        raise ValueError("Все числа должны быть конечными")
    if epsilon <= 0:
        raise ValueError("Нужна положительная точность")
    return epsilon, left, right, start


# Вычисляет левую часть уравнения
def f(x: float) -> float:
    return tan(x) - 5 * x**2 + 1


# Возвращает следующее приближение методом простой итерации
def simple_step(x: float) -> float:
    return sqrt((tan(x) + 1) / 5)


# Возвращает следующее приближение методом Ньютона
def newton_step(x: float) -> float:
    derivative = 1 / cos(x)**2 - 10 * x
    if derivative == 0:
        raise ValueError("Производная равна нулю")
    return x - f(x) / derivative


# Сохраняет приближения до достижения точности по шагу и невязке
def solve(start: float, epsilon: float, use_newton: bool) -> list[float]:
    history = [start]
    x = start
    for _ in range(1_000):
        next_x = newton_step(x) if use_newton else simple_step(x)
        history.append(next_x)
        if abs(next_x - x) <= epsilon and abs(f(next_x)) <= epsilon:
            return history
        x = next_x
    raise ValueError("Точность не достигнута за 1000 итераций")


# Сравнивает каждое приближение с уточнённым корнем
def show(name: str, history: list[float], reference: float, epsilon: float) -> None:
    print(name)
    print("Шаг         x        Погрешность      Невязка")
    first = None
    for k, x in enumerate(history):
        error = abs(x - reference)
        if first is None and error <= epsilon:
            first = k
        print(f"{k:3} {x:14.10f} {error:14.5e} {abs(f(x)):12.5e}")
    print("Корень:", history[-1])
    print("Первый шаг с погрешностью <= epsilon:", first if first is not None else "нет")
    print("Итераций до остановки по шагу и невязке:", len(history) - 1)


if __name__ == "__main__":
    try:
        epsilon, left, right, start = read_data(Path(__file__).with_suffix(".txt"))
        simple = solve(start, epsilon, False)
        newton = solve(start, epsilon, True)
        # Уточняем корень для анализа погрешности
        reference = solve(newton[-1], min(epsilon, 1e-13), True)[-1]
        print("Точность:", epsilon)
        print("Уточнённый корень:", reference)
        show("Метод простой итерации", simple, reference, epsilon)
        show("Метод Ньютона", newton, reference, epsilon)
        print(f"Ньютон быстрее на {len(simple) - len(newton)} шаг(а/ов)")
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
