"""Модель A5. Численные методы и квадратуры без библиотечных решателей."""
from dataclasses import dataclass
from math import ceil, cos, exp, expm1, pi, sin
from typing import NamedTuple

R = 8.314462618
CV, CP = 2.5 * R, 3.5 * R
CAPACITY = {"V": CV, "p": CP}
STAGES = {"explicit": 1, "implicit": 1, "rk4": 4}


@dataclass(frozen=True)
class Setup:
    n: float = 0.1
    ca: float = 2.0
    k: float = 0.05
    ambient: float = 300.0
    pressure: float = 1e5
    power: float = 2.0

    def __post_init__(self):
        if min(self.n, self.ambient, self.pressure, self.power) <= 0 or min(self.k, self.ca) < 0:
            raise ValueError("Недопустимые параметры опыта")

    def capacity(self, mode):
        return self.ca + self.n * CAPACITY[mode]

    @property
    def volume(self):
        return self.n * R * self.ambient / self.pressure


BASE = Setup()


class Point(NamedTuple):
    t: float
    temperature: float
    pressure: float
    volume: float
    heat: float
    loss: float
    work: float


def exact(t, mode, duration=60., profile="constant", setup=BASE):
    """Точный перегрев в К. Интеграл свёртки для косинусной программы."""
    c = setup.capacity(mode)
    u = min(t, duration)
    lam = setup.k / c
    integral = -expm1(-lam * u) / lam if lam else u
    if profile == "cosine":
        w = 2 * pi / duration
        integral -= (lam * (cos(w*u) - exp(-lam*u)) + w*sin(w*u)) / (lam**2 + w**2)
    elif profile != "constant":
        raise ValueError(profile)
    return setup.power / c * integral * exp(-lam * (t-u))


def simulate(mode, method="rk4", step=0.25, duration=60., end=300.,
             profile="constant", setup=BASE):
    """Решить ОДУ и одновременно интегрировать P, KΔT и p dV/dt.

    step в секундах задаёт верхнюю границу шага. Каждая часть сетки
    равномерна, узел выключения принадлежит обеим частям.
    """
    if step <= 0 or duration <= 0 or end < 0 or method not in STAGES:
        raise ValueError("Проверьте шаг, интервал и метод")
    if profile not in ("constant", "cosine"):
        raise ValueError(profile)
    s = setup
    c = s.capacity(mode)
    # x = t / ts, y = (T-Ta) / scale, dy/dx = a P/P0 - b y.
    # При K=0 x и y численно равны времени в секундах и перегреву в К.
    ts, scale = (s.capacity("V") / s.k, s.power / s.k) if s.k else (1., 1.)
    a, b = ts * s.power / (scale * c), ts * s.k / c
    y = heat = loss = work = 0.
    data = [Point(0., s.ambient, s.pressure, s.volume, 0., 0., 0.)]

    for start, stop, on in ((0., min(duration, end), True), (duration, end, False)):
        if stop <= start:
            continue

        def power(t):
            if not on:
                return 0.
            return 1. if profile == "constant" else 1. - cos(2*pi*t/duration)

        count = ceil((stop - start) / step)
        dt = (stop - start) / count
        h = dt / ts
        for i in range(count):
            t = start + i * dt
            right = stop if i + 1 == count else start + (i+1)*dt
            if method == "explicit":
                q, ym = power(t), y
                slope = a*q - b*y
            elif method == "implicit":
                q = power(right)
                ym = (y + h*a*q) / (1. + h*b)
                slope = a*q - b*ym
            else:
                # Даже при right == duration берём P слева до перезапуска.
                q1, qm, q4 = power(t), power(t + dt/2), power(right)
                k1 = a*q1 - b*y
                y2 = y + h*k1/2
                k2 = a*qm - b*y2
                y3 = y + h*k2/2
                k3 = a*qm - b*y3
                y4 = y + h*k3
                k4 = a*q4 - b*y4
                slope = (k1 + 2*k2 + 2*k3 + k4) / 6
                q = (q1 + 4*qm + q4) / 6
                ym = (y + 2*y2 + 2*y3 + y4) / 6
            heat += dt * s.power * q
            loss += dt * s.k * scale * ym
            if mode == "p":
                work += dt * s.n * R * scale * slope / ts
            y += h * slope
            temp = s.ambient + scale*y
            vol = s.volume if mode == "V" else s.n * R * temp / s.pressure
            p = s.n * R * temp / vol if mode == "V" else s.pressure
            data.append(Point(right, temp, p, vol, heat, loss, work))
    return data


def threshold(mode, target=320., lo=1., hi=180., tol=1e-7, setup=BASE):
    """Минимальное время достижения T >= target на [lo, hi] с точностью tol.

    None означает, что порог недостижим. Возвращается верхняя граница
    последней скобки. Непрерывный нагрев длится всё пробное время.
    """
    if lo < 0 or hi < lo or tol <= 0:
        raise ValueError("Некорректные границы или допуск")
    excess = target - setup.ambient
    if setup.k and setup.power / setup.k <= excess:
        return None

    def residual(t):
        return exact(t, mode, duration=t, setup=setup) - excess

    left, right = residual(lo), residual(hi)
    if left >= 0:
        return lo
    if right < 0:
        return None
    if right == 0:
        return hi
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if mid in (lo, hi):
            raise ArithmeticError("Допуск меньше разрешения float")
        if residual(mid) >= 0:
            hi = mid
        else:
            lo = mid
    return hi


def apparent(delta, heat, setup=BASE):
    if delta <= 0:
        raise ValueError("Нужен положительный перегрев")
    return (heat / delta - setup.ca) / setup.n


def amplification(method, z):
    """Множитель затухания однородного решения, z = h K / C_eff."""
    if method == "rk4":
        return 1 - z + z**2/2 - z**3/6 + z**4/24
    if method == "implicit":
        return 1/(1+z)
    if method == "explicit":
        return 1-z
    raise ValueError(method)
