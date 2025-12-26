import time
import asyncio
import random
from dataclasses import dataclass, asdict
from typing import Literal, Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go


Mode = Literal["baseline_sync", "improved_async"]


# -----------------------------
# Конфигурация эксперимента
# -----------------------------
@dataclass
class SimConfig:
    mode: Mode
    n_requests: int
    concurrency: int
    io_ms_mean: int
    io_ms_jitter: int
    cpu_ms_mean: int
    cpu_ms_jitter: int
    seed: int


# -----------------------------
# Вспомогательные функции
# -----------------------------
def _sleep_ms_blocking(ms: float) -> None:
    time.sleep(ms / 1000.0)


async def _sleep_ms_async(ms: float) -> None:
    await asyncio.sleep(ms / 1000.0)


def _bounded_normal(mean: float, jitter: float) -> float:
    if jitter <= 0:
        return max(0.0, float(mean))
    val = random.gauss(mean, jitter)
    return max(0.0, float(val))


def _cpu_work_ms(ms: float) -> None:
    # грубая имитация CPU нагрузки (без sleep)
    target = time.perf_counter() + ms / 1000.0
    x = 0.0
    while time.perf_counter() < target:
        x = (x + 1.2345) * 0.99999
    return


# -----------------------------
# Симуляции
# -----------------------------
def run_sync_sim(cfg: SimConfig) -> pd.DataFrame:
    """
    Baseline: блокирующий I/O.
    Имитация "пула" из concurrency воркеров: выполняем запросы батчами.
    """
    random.seed(cfg.seed)
    t0 = time.perf_counter()
    rows = []

    remaining = cfg.n_requests
    request_id = 0

    while remaining > 0:
        batch = min(cfg.concurrency, remaining)

        for _ in range(batch):
            rid = request_id
            request_id += 1

            req_start = time.perf_counter()
            io_ms = _bounded_normal(cfg.io_ms_mean, cfg.io_ms_jitter)
            cpu_ms = _bounded_normal(cfg.cpu_ms_mean, cfg.cpu_ms_jitter)

            _sleep_ms_blocking(io_ms)   # I/O блокирует
            _cpu_work_ms(cpu_ms)        # CPU всё равно занимает время

            req_end = time.perf_counter()

            rows.append(
                {
                    "request_id": rid,
                    "t_rel_s": req_end - t0,
                    "latency_ms": (req_end - req_start) * 1000.0,
                    "io_ms": io_ms,
                    "cpu_ms": cpu_ms,
                    "mode": cfg.mode,
                }
            )

        remaining -= batch

        # минимальная пауза, чтобы при нулевых задержках не было странной "схлопнутости"
        if cfg.io_ms_mean == 0 and cfg.cpu_ms_mean == 0:
            _sleep_ms_blocking(1)

    return pd.DataFrame(rows)


async def run_async_sim(cfg: SimConfig) -> pd.DataFrame:
    """
    Improved: async I/O (не блокирует event loop на I/O части).
    CPU часть всё равно синхронная (и это ок для демонстрации анти-паттерна sync I/O).
    """
    random.seed(cfg.seed)
    t0 = time.perf_counter()
    sem = asyncio.Semaphore(cfg.concurrency)
    rows = []

    async def one_request(rid: int):
        async with sem:
            req_start = time.perf_counter()
            io_ms = _bounded_normal(cfg.io_ms_mean, cfg.io_ms_jitter)
            cpu_ms = _bounded_normal(cfg.cpu_ms_mean, cfg.cpu_ms_jitter)

            await _sleep_ms_async(io_ms)  # I/O не блокирует
            _cpu_work_ms(cpu_ms)          # CPU блокирует (как в реальной жизни в Python)

            req_end = time.perf_counter()
            rows.append(
                {
                    "request_id": rid,
                    "t_rel_s": req_end - t0,
                    "latency_ms": (req_end - req_start) * 1000.0,
                    "io_ms": io_ms,
                    "cpu_ms": cpu_ms,
                    "mode": cfg.mode,
                }
            )

    tasks = [asyncio.create_task(one_request(i)) for i in range(cfg.n_requests)]
    await asyncio.gather(*tasks)
    return pd.DataFrame(rows).sort_values("request_id").reset_index(drop=True)


# -----------------------------
# Метрики и графики-таблички
# -----------------------------
def summarize(df: pd.DataFrame) -> Dict[str, float]:
    return {
        "p50_latency_ms": float(np.percentile(df["latency_ms"], 50)),
        "p95_latency_ms": float(np.percentile(df["latency_ms"], 95)),
        "p99_latency_ms": float(np.percentile(df["latency_ms"], 99)),
        "mean_latency_ms": float(df["latency_ms"].mean()),
        "total_time_s": float(df["t_rel_s"].max()),
        "throughput_rps": float(len(df) / max(df["t_rel_s"].max(), 1e-9)),
    }


def throughput_timeseries(df: pd.DataFrame, bin_s: float = 0.5) -> pd.DataFrame:
    bins = np.arange(0, df["t_rel_s"].max() + bin_s, bin_s)
    b = pd.cut(df["t_rel_s"], bins=bins, include_lowest=True)
    grp = df.groupby(b, observed=True).size().reset_index(name="count")
    grp["t_center_s"] = grp["t_rel_s"].apply(lambda x: (x.left + x.right) / 2)
    grp["rps"] = grp["count"] / bin_s
    return grp[["t_center_s", "rps"]]


def cdf_frame(df: pd.DataFrame, label: str) -> pd.DataFrame:
    x = np.sort(df["latency_ms"].values)
    y = np.arange(1, len(x) + 1) / len(x)
    return pd.DataFrame({"latency_ms": x, "cdf": y, "mode": label})


def rolling_percentiles_over_time(
    df: pd.DataFrame,
    window_s: float = 2.0,
    step_s: float = 0.5,
    percentiles: Tuple[int, ...] = (50, 95, 99),
) -> pd.DataFrame:
    """
    Считаем p50/p95/p99 в скользящем временном окне.
    Берём запросы, завершившиеся в (t - window_s, t].
    """
    df2 = df.sort_values("t_rel_s").reset_index(drop=True)
    t_max = float(df2["t_rel_s"].max())
    times = np.arange(step_s, t_max + step_s, step_s)

    out_rows = []
    left = 0
    right = 0
    lat = df2["latency_ms"].values
    t = df2["t_rel_s"].values

    for cur in times:
        # расширяем right до t<=cur
        while right < len(t) and t[right] <= cur:
            right += 1
        # двигаем left до t>cur-window_s
        while left < right and t[left] <= cur - window_s:
            left += 1

        window = lat[left:right]
        if len(window) == 0:
            continue

        row = {"t_s": cur}
        for p in percentiles:
            row[f"p{p}"] = float(np.percentile(window, p))
        out_rows.append(row)

    return pd.DataFrame(out_rows)


# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="Sync vs Async I/O — Streamlit модель", layout="wide")
st.title("Модель: сравнение baseline (sync I/O) и improved (async I/O) + графики параметров")

with st.sidebar:
    st.header("Параметры эксперимента")
    n_requests = st.slider("Количество запросов", 50, 5000, 800, step=50)
    concurrency = st.slider("Конкурентность (workers / tasks)", 1, 500, 60)
    io_ms_mean = st.slider("I/O задержка, средняя (ms)", 0, 500, 120)
    io_ms_jitter = st.slider("I/O jitter (ms)", 0, 250, 30)
    cpu_ms_mean = st.slider("CPU работа, средняя (ms)", 0, 100, 3)
    cpu_ms_jitter = st.slider("CPU jitter (ms)", 0, 50, 2)
    seed = st.number_input("Seed", min_value=0, max_value=10_000_000, value=42, step=1)

    st.divider()
    st.header("Latency percentiles over time")
    win_s = st.slider("Окно (сек)", 0.5, 10.0, 2.0, step=0.5)
    step_s = st.slider("Шаг (сек)", 0.1, 5.0, 0.5, step=0.1)

    st.divider()
    st.header("Concurrency sweep")
    do_sweep = st.checkbox("Включить sweep (прогон по concurrency)", value=False)
    sweep_max = st.slider("Макс. concurrency", 2, 500, min(200, max(2, concurrency)))
    sweep_step = st.slider("Шаг concurrency", 1, 50, 10)
    sweep_requests = st.slider("Запросов на точку sweep", 50, 2000, min(600, n_requests), step=50)

    st.caption(
        "Подсказка: чтобы увидеть эффект async, сделай I/O >> CPU "
        "(например I/O 100–200ms, CPU 1–5ms)."
    )

run = st.button("Запустить сравнение", type="primary")

if "history" not in st.session_state:
    st.session_state["history"] = []  # history по прогонам

if run:
    cfg_sync = SimConfig(
        mode="baseline_sync",
        n_requests=n_requests,
        concurrency=concurrency,
        io_ms_mean=io_ms_mean,
        io_ms_jitter=io_ms_jitter,
        cpu_ms_mean=cpu_ms_mean,
        cpu_ms_jitter=cpu_ms_jitter,
        seed=int(seed),
    )
    cfg_async = SimConfig(
        mode="improved_async",
        n_requests=n_requests,
        concurrency=concurrency,
        io_ms_mean=io_ms_mean,
        io_ms_jitter=io_ms_jitter,
        cpu_ms_mean=cpu_ms_mean,
        cpu_ms_jitter=cpu_ms_jitter,
        seed=int(seed),
    )

    with st.spinner("Baseline (sync) ..."):
        df_sync = run_sync_sim(cfg_sync)

    with st.spinner("Improved (async) ..."):
        df_async = asyncio.run(run_async_sim(cfg_async))

    sum_sync = summarize(df_sync)
    sum_async = summarize(df_async)

    # -----------------------------
    # Summary table + bar comparison
    # -----------------------------
    st.subheader("Ключевые метрики (сравнение)")
    comp = pd.DataFrame(
        [
            {"mode": "baseline_sync", **sum_sync},
            {"mode": "improved_async", **sum_async},
        ]
    )
    st.dataframe(comp, use_container_width=True)

    fig_bar = px.bar(
        comp.melt(id_vars=["mode"], var_name="metric", value_name="value"),
        x="metric",
        y="value",
        color="mode",
        barmode="group",
        title="Сравнение метрик",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # -----------------------------
    # Latency time series + rolling mean
    # -----------------------------
    st.subheader("Latency по завершению запросов (точки + rolling mean)")
    df_sync_ts = df_sync.sort_values("t_rel_s").reset_index(drop=True)
    df_async_ts = df_async.sort_values("t_rel_s").reset_index(drop=True)

    def add_roll(df):
        d = df.copy()
        window = max(5, len(d) // 100)
        d["latency_roll_ms"] = d["latency_ms"].rolling(window=window, min_periods=1).mean()
        return d

    df_sync_ts = add_roll(df_sync_ts)
    df_async_ts = add_roll(df_async_ts)

    fig_lat = go.Figure()
    fig_lat.add_trace(
        go.Scatter(
            x=df_sync_ts["t_rel_s"], y=df_sync_ts["latency_ms"],
            mode="markers", name="sync latency", opacity=0.35
        )
    )
    fig_lat.add_trace(
        go.Scatter(
            x=df_sync_ts["t_rel_s"], y=df_sync_ts["latency_roll_ms"],
            mode="lines", name="sync rolling mean"
        )
    )
    fig_lat.add_trace(
        go.Scatter(
            x=df_async_ts["t_rel_s"], y=df_async_ts["latency_ms"],
            mode="markers", name="async latency", opacity=0.35
        )
    )
    fig_lat.add_trace(
        go.Scatter(
            x=df_async_ts["t_rel_s"], y=df_async_ts["latency_roll_ms"],
            mode="lines", name="async rolling mean"
        )
    )
    fig_lat.update_layout(
        title="Latency (ms) vs время завершения (s)",
        xaxis_title="t (s)",
        yaxis_title="latency (ms)",
    )
    st.plotly_chart(fig_lat, use_container_width=True)

    # -----------------------------
    # Histograms
    # -----------------------------
    st.subheader("Распределение latency (гистограммы)")
    c1, c2 = st.columns(2)
    with c1:
        fig_h1 = px.histogram(df_sync, x="latency_ms", nbins=50, title="baseline_sync")
        st.plotly_chart(fig_h1, use_container_width=True)
    with c2:
        fig_h2 = px.histogram(df_async, x="latency_ms", nbins=50, title="improved_async")
        st.plotly_chart(fig_h2, use_container_width=True)

    # -----------------------------
    # Throughput over time
    # -----------------------------
    st.subheader("Throughput (RPS) по времени")
    thr_sync = throughput_timeseries(df_sync, bin_s=0.5)
    thr_async = throughput_timeseries(df_async, bin_s=0.5)
    thr_sync["mode"] = "baseline_sync"
    thr_async["mode"] = "improved_async"
    thr = pd.concat([thr_sync, thr_async], ignore_index=True)

    fig_thr = px.line(thr, x="t_center_s", y="rps", color="mode", title="Requests per second (bin=0.5s)")
    st.plotly_chart(fig_thr, use_container_width=True)

    # -----------------------------
    # CDF latency
    # -----------------------------
    st.subheader("CDF latency (видно хвосты p95/p99)")
    cdf = pd.concat(
        [cdf_frame(df_sync, "baseline_sync"), cdf_frame(df_async, "improved_async")],
        ignore_index=True,
    )
    fig_cdf = px.line(cdf, x="latency_ms", y="cdf", color="mode", title="CDF latency")
    fig_cdf.update_layout(xaxis_title="latency (ms)", yaxis_title="CDF")
    st.plotly_chart(fig_cdf, use_container_width=True)

    # -----------------------------
    # Scatter latency vs io/cpu
    # -----------------------------
    st.subheader("Связь latency с I/O и CPU (scatter)")
    mix = pd.concat([df_sync, df_async], ignore_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_sc1 = px.scatter(mix, x="io_ms", y="latency_ms", color="mode", opacity=0.4, title="latency vs io_ms")
        st.plotly_chart(fig_sc1, use_container_width=True)
    with c2:
        fig_sc2 = px.scatter(mix, x="cpu_ms", y="latency_ms", color="mode", opacity=0.4, title="latency vs cpu_ms")
        st.plotly_chart(fig_sc2, use_container_width=True)

    # -----------------------------
    # Box plot
    # -----------------------------
    st.subheader("Распределение latency (box plot)")
    fig_box = px.box(mix, x="mode", y="latency_ms", points="all", title="Latency distribution")
    st.plotly_chart(fig_box, use_container_width=True)

    # -----------------------------
    # Correlation heatmaps
    # -----------------------------
    st.subheader("Корреляции параметров (по режимам)")
    def corr_heatmap(df, title):
        cols = ["latency_ms", "io_ms", "cpu_ms", "t_rel_s"]
        corr = df[cols].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=True, title=title, aspect="auto")
        return fig

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(corr_heatmap(df_sync, "Correlation — baseline_sync"), use_container_width=True)
    with c2:
        st.plotly_chart(corr_heatmap(df_async, "Correlation — improved_async"), use_container_width=True)

    # -----------------------------
    # Efficiency: RPS / concurrency
    # -----------------------------
    st.subheader("Эффективность: RPS / concurrency")
    eff = pd.DataFrame(
        [
            {"mode": "baseline_sync", "rps": sum_sync["throughput_rps"], "concurrency": concurrency},
            {"mode": "improved_async", "rps": sum_async["throughput_rps"], "concurrency": concurrency},
        ]
    )
    eff["rps_per_concurrency"] = eff["rps"] / eff["concurrency"]
    fig_eff = px.bar(eff, x="mode", y="rps_per_concurrency", title="RPS per concurrency (выше = эффективнее)")
    st.plotly_chart(fig_eff, use_container_width=True)

    # -----------------------------
    # Latency percentiles over time
    # -----------------------------
    st.subheader("Latency percentiles over time (p50/p95/p99)")
    rp_sync = rolling_percentiles_over_time(df_sync, window_s=win_s, step_s=step_s)
    rp_async = rolling_percentiles_over_time(df_async, window_s=win_s, step_s=step_s)

    if not rp_sync.empty:
        rp_sync["mode"] = "baseline_sync"
    if not rp_async.empty:
        rp_async["mode"] = "improved_async"

    rp = pd.concat([rp_sync, rp_async], ignore_index=True)
    if rp.empty:
        st.warning("Недостаточно данных для percentiles over time (попробуй увеличить n_requests).")
    else:
        rp_melt = rp.melt(id_vars=["t_s", "mode"], value_vars=["p50", "p95", "p99"], var_name="percentile", value_name="latency_ms")
        fig_rp = px.line(rp_melt, x="t_s", y="latency_ms", color="mode", line_dash="percentile",
                         title=f"Rolling percentiles (window={win_s}s, step={step_s}s)")
        fig_rp.update_layout(xaxis_title="t (s)", yaxis_title="latency (ms)")
        st.plotly_chart(fig_rp, use_container_width=True)

    # -----------------------------
    # History по прогонам (как меняются параметры и результаты)
    # -----------------------------
    st.subheader("История прогонов (как меняются параметры и результат)")
    run_record = {
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        **asdict(cfg_sync),
        "sync_p95": sum_sync["p95_latency_ms"],
        "async_p95": sum_async["p95_latency_ms"],
        "sync_rps": sum_sync["throughput_rps"],
        "async_rps": sum_async["throughput_rps"],
    }
    st.session_state["history"].append(run_record)

    hist = pd.DataFrame(st.session_state["history"])
    st.dataframe(hist, use_container_width=True)

    if len(hist) >= 2:
        fig_hist = px.line(
            hist,
            x="ts",
            y=["sync_p95", "async_p95", "sync_rps", "async_rps"],
            title="Эволюция метрик по прогонам",
        )
        st.plotly_chart(fig_hist, use_container_width=True)

    # -----------------------------
    # Concurrency sweep
    # -----------------------------
    if do_sweep:
        st.subheader("Concurrency sweep (прогон по диапазону concurrency)")
        conc_values = list(range(1, sweep_max + 1, sweep_step))
        st.write(f"Точки: {len(conc_values)} (1..{sweep_max} шаг {sweep_step}), запросов на точку: {sweep_requests}")

        sweep_rows: List[Dict[str, float]] = []
        prog = st.progress(0)
        status = st.empty()

        for i, c in enumerate(conc_values, start=1):
            status.text(f"Sweep: concurrency={c} ({i}/{len(conc_values)})")

            cfg_s = SimConfig(
                mode="baseline_sync",
                n_requests=sweep_requests,
                concurrency=c,
                io_ms_mean=io_ms_mean,
                io_ms_jitter=io_ms_jitter,
                cpu_ms_mean=cpu_ms_mean,
                cpu_ms_jitter=cpu_ms_jitter,
                seed=int(seed),
            )
            cfg_a = SimConfig(
                mode="improved_async",
                n_requests=sweep_requests,
                concurrency=c,
                io_ms_mean=io_ms_mean,
                io_ms_jitter=io_ms_jitter,
                cpu_ms_mean=cpu_ms_mean,
                cpu_ms_jitter=cpu_ms_jitter,
                seed=int(seed),
            )

            df_s = run_sync_sim(cfg_s)
            df_a = asyncio.run(run_async_sim(cfg_a))

            s_s = summarize(df_s)
            s_a = summarize(df_a)

            sweep_rows.append({"concurrency": c, "mode": "baseline_sync", **s_s})
            sweep_rows.append({"concurrency": c, "mode": "improved_async", **s_a})

            prog.progress(int(i / len(conc_values) * 100))

        status.text("Sweep завершён.")
        sweep_df = pd.DataFrame(sweep_rows)

        st.dataframe(sweep_df, use_container_width=True)

        # Throughput vs concurrency
        fig_sw_rps = px.line(
            sweep_df, x="concurrency", y="throughput_rps", color="mode",
            markers=True, title="Throughput (RPS) vs concurrency"
        )
        st.plotly_chart(fig_sw_rps, use_container_width=True)

        # p95 latency vs concurrency
        fig_sw_p95 = px.line(
            sweep_df, x="concurrency", y="p95_latency_ms", color="mode",
            markers=True, title="p95 latency (ms) vs concurrency"
        )
        st.plotly_chart(fig_sw_p95, use_container_width=True)

        # Efficiency vs concurrency
        sweep_df2 = sweep_df.copy()
        sweep_df2["rps_per_concurrency"] = sweep_df2["throughput_rps"] / sweep_df2["concurrency"]
        fig_sw_eff = px.line(
            sweep_df2, x="concurrency", y="rps_per_concurrency", color="mode",
            markers=True, title="Efficiency (RPS/concurrency) vs concurrency"
        )
        st.plotly_chart(fig_sw_eff, use_container_width=True)

else:
    st.info("Выставь параметры слева и нажми «Запустить сравнение».")
