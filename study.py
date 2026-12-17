"""Численные эксперименты и графики к отчёту A5. Запуск: python study.py."""
import csv
from math import log2
from pathlib import Path

from model import BASE, CAPACITY, STAGES, Setup, amplification, apparent, exact, simulate, threshold

OUT = Path(__file__).parent / "results"
MODES = {"V": "Постоянный объём", "p": "Постоянное давление"}
METHODS = {"explicit": "Явный Эйлер", "implicit": "Неявный Эйлер", "rk4": "RK4"}
COLORS = ("#5637DD", "#008170", "#CF4E24")


def save(name, header, rows):
    with (OUT / (name+".csv")).open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def convergence():
    rows = []
    for mode in MODES:
        for method, cost in STAGES.items():
            previous = None
            for budget in (20, 40, 80, 160, 320, 640, 1280):
                h = 300*cost/budget
                pts = simulate(mode, method, h)
                assert cost*(len(pts)-1) == budget
                error = max(abs(p.temperature-BASE.ambient-exact(p.t, mode)) for p in pts)
                rows.append((mode, method, budget, h, error, error/40,
                             log2(previous/error) if previous else ""))
                previous = error
    save("convergence", "mode method stages step_s max_error_K normalized_error order", rows)
    return rows


def bias(mode, duration, setup=BASE):
    delta = exact(duration, mode, duration, setup=setup)
    estimate = apparent(delta, setup.power*duration, setup)
    return delta, estimate, 100*(estimate/CAPACITY[mode]-1)


def experiments():
    OUT.mkdir(exist_ok=True)
    traces, summary, checks = {}, [], []
    for m in MODES:
        tmin = threshold(m)
        print(m, "t_min =", tmin, "s")
        for name in ("constant", "cosine"):
            pts = simulate(m, profile=name)
            traces[m, name] = pts
            pt = next(p for p in pts if p.t == 60.)
            peak = max(pts, key=lambda p: p.temperature)
            estimate = apparent(pt.temperature-300, pt.heat)
            summary.append((m, name, pt.temperature, pt.pressure, pt.volume, pt.heat,
                            pt.loss, pt.work, pts[-1].temperature, peak.t, peak.temperature,
                            estimate, 100*(estimate/CAPACITY[m]-1)))
            err = max(abs(p.temperature-300-exact(p.t, m, profile=name)) for p in pts)
            balance = max(abs(BASE.capacity("V")*(p.temperature-300)+p.work+p.loss-p.heat)
                          for p in pts)
            # Сопоставление потерь с интегралом из точного решения.
            loss_error = abs(pt.loss-(120-BASE.capacity(m)*exact(60, m, profile=name)))
            checks.append((m, name, err, err/40, balance/120, loss_error/120))
            print(m, name, "max |dT| =", err, "K, balance / 120 =", balance/120)
    save("summary", "mode profile T60_K p60_Pa V60_m3 heat_J loss60_J work60_J T300_K "
         "t_peak_s T_peak_K C_app_J_molK bias_pct", summary)
    save("checks", "mode profile max_error_K normalized_error balance_rel loss_error_rel", checks)
    save("trajectories", "mode profile t_s T_K p_Pa V_m3 heat_J loss_J work_J",
         ((m, name, *pt) for (m, name), pts in traces.items() for pt in pts))
    save("threshold", "mode K_W_K T1_K T180_K min_time_s",
         ((m, k, 300+exact(1, m, 1, setup=s), 300+exact(180, m, 180, setup=s),
           threshold(m, setup=s)) for k in (0., .05, .099, .1, .11)
          for s in [Setup(k=k)] for m in MODES))
    durations = [(m, t, *bias(m, t)) for m in MODES for t in range(1, 181)]
    save("duration", "mode t_s dT_K C_app_J_molK bias_pct", durations)
    device = [(ca/10, s.capacity("p")/s.capacity("V"), *bias("V", 60, s), *bias("p", 60, s))
              for ca in range(101) for s in [Setup(ca=ca/10)]]
    save("device", "Ca_J_K ratio dTV_K CappV_J_molK biasV_pct dTp_K Cappp_J_molK biasp_pct", device)
    save("stability", "z explicit implicit rk4",
         ((i/100, *(amplification(m, i/100) for m in METHODS)) for i in range(401)))
    plots(traces, durations, device, convergence())


def plots(traces, durations, device, errors):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#ACB2C0",
                         "axes.labelcolor": "#242634", "xtick.color": "#404555",
                         "ytick.color": "#404555", "lines.linewidth": 2.3,
                         "legend.frameon": False, "legend.fontsize": 10})

    def figure(pair=False):
        return plt.subplots(1, 2 if pair else 1, figsize=(8.4, 3.55), layout="constrained")

    def axes(ax, x, y, switch=False):
        ax.set(xlabel=x, ylabel=y)
        ax.grid(axis="y", alpha=.27)
        ax.margins(x=0)
        if switch:
            ax.axvline(60, ls=":", color="#636774", lw=1.5)
            ax.set_xticks(range(0, 301, 60))
        ax.legend(loc="best")

    def finish(fig, name):
        fig.savefig(OUT / (name+".png"), dpi=240)
        plt.close(fig)

    fig, ax = figure()
    for (m, label), color in zip(MODES.items(), COLORS):
        pts = traces[m, "constant"]
        ax.plot([p.t for p in pts], [p.temperature for p in pts], color=color, label=label)
    axes(ax, "Время, с", "Температура, К", True)
    finish(fig, "temperature")

    fig, (left, right) = figure(True)
    for (m, label), color in zip(MODES.items(), COLORS):
        pts = traces[m, "constant"]
        t = [p.t for p in pts]
        left.plot(t, [p.loss for p in pts], color=color, label=label)
        right.plot(t, [p.work for p in pts], color=color, label=label)
    axes(left, "Время, с", "Потери, Дж", True)
    axes(right, "Время, с", "Работа газа, Дж", True)
    finish(fig, "energy")

    fig, pair = figure(True)
    for ax, m in zip(pair, MODES):
        for name, label, color in zip(("constant", "cosine"), ("2 Вт", "Косинусная"), COLORS):
            pts = traces[m, name][:301]
            ax.plot([p.t for p in pts], [p.temperature for p in pts], label=label, color=color)
        ax.set_title(MODES[m], fontsize=12)
        ax.axvline(60, ls=":", color="#636774", lw=1.5)
        ax.set_xticks(range(0, 76, 15))
        axes(ax, "Время, с", "Температура, К")
    finish(fig, "profiles")

    fig, ax = figure()
    for (m, label), color in zip(MODES.items(), COLORS):
        rows = [r for r in durations if r[0] == m]
        ax.plot([r[1] for r in rows], [r[-1] for r in rows], color=color, label=label)
    ax.axvline(60, ls=":", color="#636774", lw=1.5)
    ax.set_xticks(range(0, 181, 30))
    axes(ax, "Длительность нагрева, с", "Завышение, %")
    finish(fig, "bias")

    fig, ax = figure()
    ax.plot([r[0] for r in device], [r[1] for r in device], color=COLORS[0],
            label="Отношение постоянных времени")
    ax.axhline(1.4, color=COLORS[1], ls="--", label="Отношение теплоёмкостей газа")
    ax.plot(2, BASE.capacity("p")/BASE.capacity("V"), "o", color=COLORS[0])
    axes(ax, "Теплоёмкость прибора, Дж/К", "Отношение")
    finish(fig, "inertia")

    fig, ax = figure()
    for (method, label), color in zip(METHODS.items(), COLORS):
        rows = [r for r in errors if r[0] == "V" and r[1] == method]
        ax.loglog([r[2] for r in rows], [r[5] for r in rows], "o-", color=color, label=label)
    ticks = [r[2] for r in rows]
    ax.set_xticks(ticks, labels=ticks)
    ax.minorticks_off()
    axes(ax, "Число стадий на интервале 0–300 с", "Нормированная ошибка")
    finish(fig, "convergence")

    fig, ax = figure()
    for (method, label), color in zip(METHODS.items(), COLORS):
        z = [i/100 for i in range(401)]
        ax.plot(z, [abs(amplification(method, v)) for v in z], color=color, label=label)
    ax.axhline(1., color="#636774", ls=":", lw=1.5)
    ax.set_ylim(0, 2)
    axes(ax, "Безразмерный шаг hK / Cэфф", "Модуль множителя")
    finish(fig, "stability")


if __name__ == "__main__":
    experiments()
