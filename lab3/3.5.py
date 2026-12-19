from math import isclose, isfinite, log
from pathlib import Path
from typing import Callable


# Читает границы интегрирования и два шага
def read_data(path: Path) -> tuple[float, float, float, float]:
    left, right, h1, h2 = map(float, path.read_text(encoding="utf-8-sig").split())
    if not all(isfinite(v) for v in (left, right, h1, h2)):
        raise ValueError("Все числа должны быть конечными")
    if not left < right or not h1 > h2 > 0:
        raise ValueError("Нужно left < right и h1 > h2 > 0")
    if left <= -4 / 3 <= right:
        raise ValueError("На отрезке есть разрыв функции")
    return left, right, h1, h2


# Вычисляет подынтегральную функцию варианта 20
def f(x: float) -> float:
    return x / (4 + 3 * x)


# Возвращает число участков равномерного разбиения
def intervals(left: float, right: float, h: float) -> int:
    if h <= 0 or left >= right:
        raise ValueError("Некорректные границы или шаг")
    n = round((right - left) / h)
    if n < 1 or not isclose(left + n * h, right, rel_tol=1e-10, abs_tol=1e-12):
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
def runge_romberg(value1: float, value2: float, h1: float, h2: float, p: int) -> tuple[float, float]:
    if not h1 > h2 > 0:
        raise ValueError("Должно выполняться h1 > h2 > 0")
    correction = (value2 - value1) / ((h1 / h2)**p - 1)
    return value2 + correction, abs(correction)


# Первообразная функции f(x) = x / (4 + 3*x)
def antiderivative(x: float) -> float:
    return x / 3 - 4 / 9 * log(abs(4 + 3 * x))


# Выводит таблицу результатов интегрирования и сравнивает ошибки
def show_integration(func: Callable[[float], float], left: float, right: float,
                     h1: float, h2: float, exact: float | None = None) -> None:
    methods = [("Левые прямоуг.", left_rectangles, 1),
               ("Правые прямоуг.", right_rectangles, 1),
               ("Средние прямоуг.", middle_rectangles, 2),
               ("Трапеции", trapezoid, 2),
               ("Симпсон", simpson, 4)]
    print("\n3.5. Численное интегрирование (вариант 20)")
    print(f"[{left}; {right}], h1 = {h1}, h2 = {h2}")
    if exact is not None:
        print(f"Точное значение интеграла: {exact:.12f}")
    header = f"{'Метод':20} {'I(h1)':>15} {'I(h2)':>15} {'p':>3} {'I(РР)':>15} {'Оценка h2':>13}"
    if exact is not None:
        header += f" {'Ошибка h1':>13} {'Ошибка h2':>13} {'Ошибка РР':>13}"
    print(header)
    errors = []
    refined_errors = []
    for name, method, p in methods:
        value1 = method(func, left, right, h1)
        value2 = method(func, left, right, h2)
        refined, estimate = runge_romberg(value1, value2, h1, h2, p)
        row = f"{name:20} {value1:15.10f} {value2:15.10f} {p:3} {refined:15.10f} {estimate:13.5e}"
        if exact is not None:
            error1 = abs(value1 - exact)
            error2 = abs(value2 - exact)
            error_refined = abs(refined - exact)
            errors.append((error2, name))
            refined_errors.append((error_refined, name))
            row += f" {error1:13.5e} {error2:13.5e} {error_refined:13.5e}"
        print(row)
    if exact is not None:
        print("Наиболее точный метод при h2:", min(errors)[1])
        print("Наиболее точный метод после уточнения:", min(refined_errors)[1])


if __name__ == "__main__":
    try:
        left, right, h1, h2 = read_data(Path(__file__).with_suffix(".txt"))
        exact = antiderivative(right) - antiderivative(left)
        show_integration(f, left, right, h1, h2, exact)
    except (OSError, ValueError, ArithmeticError) as error:
        raise SystemExit(f"Ошибка: {error}")
