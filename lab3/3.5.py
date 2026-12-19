from math import atan, isclose, isfinite, sqrt
from pathlib import Path
from typing import Callable


# Читает границы интегрирования и шаги двух сеток
def read_data(path: Path) -> tuple[float, float, float, float]:
    left, right, h1, h2 = map(float, path.read_text(encoding="utf-8-sig").split())
    if not all(isfinite(t) for t in (left, right, h1, h2)):
        raise ValueError("Все числа должны быть конечными")
    if not 0 <= left < right:
        raise ValueError("Для квадратного корня нужны границы 0 ≤ a < b")
    if not h1 > h2 > 0:
        raise ValueError("Шаги должны удовлетворять условию h1 > h2 > 0")
    return left, right, h1, h2


# Вычисляет подынтегральную функцию варианта 20
def f(x: float) -> float:
    return sqrt(x) / (4 + 3 * x)


# Подстановка t = √x даёт интеграл от 2t² / (4 + 3t²)
def antiderivative(x: float) -> float:
    t = sqrt(x)
    return 2 * t / 3 - 4 / (3 * sqrt(3)) * atan(sqrt(3) * t / 2)


# Возвращает число участков равномерного разбиения
def intervals(left: float, right: float, h: float) -> int:
    if h <= 0 or left >= right:
        raise ValueError("Некорректные границы или шаг")
    n = round((right - left) / h)
    if n < 1 or not isclose(n * h, right - left, rel_tol=1e-12):
        raise ValueError("Шаг должен делить длину отрезка нацело")
    return n


# Вычисляет интеграл методом левых прямоугольников
def left_rectangles(func: Callable[[float], float], left: float, right: float, h: float) -> float:
    n = intervals(left, right, h)
    return h * sum(func(left + i * h) for i in range(n))


# Вычисляет интеграл методом правых прямоугольников
def right_rectangles(func: Callable[[float], float], left: float, right: float, h: float) -> float:
    n = intervals(left, right, h)
    return h * sum(func(left + i * h) for i in range(1, n + 1))


# Вычисляет интеграл методом средних прямоугольников
def middle_rectangles(func: Callable[[float], float], left: float, right: float, h: float) -> float:
    n = intervals(left, right, h)
    return h * sum(func(left + (i + 0.5) * h) for i in range(n))


# Вычисляет интеграл методом трапеций
def trapezoid(func: Callable[[float], float], left: float, right: float, h: float) -> float:
    n = intervals(left, right, h)
    return h * ((func(left) + func(right)) / 2 + sum(func(left + i * h) for i in range(1, n)))


# Вычисляет интеграл методом Симпсона
def simpson(func: Callable[[float], float], left: float, right: float, h: float) -> float:
    n = intervals(left, right, h)
    if n % 2 != 0:
        raise ValueError("Для метода Симпсона число участков должно быть чётным")
    odd = sum(func(left + i * h) for i in range(1, n, 2))
    even = sum(func(left + i * h) for i in range(2, n, 2))
    return h / 3 * (func(left) + func(right) + 4 * odd + 2 * even)


# Уточняет результат и оценивает погрешность более мелкого шага
def runge_romberg(value1: float, value2: float, h1: float, h2: float,
                  p: int) -> tuple[float, float]:
    if not h1 > h2 > 0:
        raise ValueError("Должно выполняться h1 > h2 > 0")
    correction = (value2 - value1) / ((h1 / h2)**p - 1)
    return value2 + correction, abs(correction)


# Сравнивает результаты на двух сетках с точным значением и уточнением Рунге–Ромберга
def show(left: float, right: float, h1: float, h2: float, exact: float) -> None:
    methods = [("Левые прямоугольники", left_rectangles, 1),
               ("Правые прямоугольники", right_rectangles, 1),
               ("Средние прямоугольники", middle_rectangles, 2),
               ("Трапеции", trapezoid, 2),
               ("Симпсон", simpson, 4)]
    print(f"f(x) = √x / (4 + 3x), отрезок [{left:g}, {right:g}], h1 = {h1:g}, h2 = {h2:g}")
    print(f"Точное значение интеграла: {exact:.12f}")
    print("РР — уточнение по методу Рунге–Ромберга")
    print(f"{'Метод':23} {'I(h1)':>14} {'I(h2)':>14} {'p':>2} {'I(РР)':>14} {'Оценка для h2':>15}")
    errors = []
    for name, method, p in methods:
        value1 = method(f, left, right, h1)
        value2 = method(f, left, right, h2)
        refined, estimate = runge_romberg(value1, value2, h1, h2, p)
        print(f"{name:23} {value1:14.10f} {value2:14.10f} {p:2} {refined:14.10f} {estimate:15.6e}")
        errors.append((name, abs(value1 - exact), abs(value2 - exact), abs(refined - exact)))

    print("\nАбсолютные погрешности")
    print(f"{'Метод':23} {'Шаг h1':>14} {'Шаг h2':>14} {'После РР':>14}")
    for name, error1, error2, refined_error in errors:
        print(f"{name:23} {error1:14.6e} {error2:14.6e} {refined_error:14.6e}")
    print("Наиболее точный метод при h2:", min(errors, key=lambda row: row[2])[0])
    print("Наиболее точный метод после уточнения:", min(errors, key=lambda row: row[3])[0])


if __name__ == "__main__":
    try:
        left, right, h1, h2 = read_data(Path(__file__).with_suffix(".txt"))
        exact = antiderivative(right) - antiderivative(left)
        show(left, right, h1, h2, exact)
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
