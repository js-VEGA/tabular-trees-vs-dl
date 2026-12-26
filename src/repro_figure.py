"""README 대표 그림. python -m src.repro_figure

집계 CSV(repro_accuracy.csv, repro_verdict.csv)만 읽는다. 단위는 %p(accuracy 차이 x 100).
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # 창을 띄우지 않고 파일로만 그린다
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib import font_manager

MODELS = ["트리", "FT-Transformer", "MLP"]
COLORS = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894"]))
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
INSTALLED = {f.name for f in font_manager.fontManager.ttflist}
KOREAN = [f for f in ("Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans KR") if f in INSTALLED]
STYLE = {"font.family": KOREAN[:1] + ["DejaVu Sans"],  # 한글 글꼴이 하나도 없으면 한글이 네모로 나온다
         "axes.unicode_minus": False, "text.color": INK, "font.size": 11}
BAR = 0.24


def panels(table):
    """(회전 전 트리 - FT, 모델별 하락)을 %p로 돌려준다."""
    diff = table["트리-FT_base"] * 100
    drop = pd.DataFrame({m: table[f"하락_{m}"] * 100 for m in MODELS})
    if diff.isna().any() or drop.isna().any(axis=None):
        raise ValueError("미실행인 칸이 있어 그리지 않는다")
    return diff, drop


def bars(ax, y, values, colors, fmt):
    ax.barh(y, values, height=BAR, color=colors, zorder=2)
    for at, v in zip(y, values):
        ax.annotate(format(v, fmt), (v, at), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                    ha="left" if v >= 0 else "right", va="center", fontsize=9)


def draw(table, verdict, path):
    diff, drop = panels(table)
    y = range(len(table))
    with plt.rc_context(STYLE):
        fig, (left, right) = plt.subplots(1, 2, figsize=(11, 5), sharey=True, width_ratios=[1, 1.35])
        bars(left, y, diff, [COLORS["트리" if v >= 0 else "FT-Transformer"] for v in diff], "+.2f")
        left.axvline(0, color=MUTED, linewidth=1, zorder=3)
        left.set_title(f"회전 전 트리 우위: {verdict['기본']}", loc="left", fontsize=12, fontweight="bold", pad=12)
        left.set_xlabel("트리 − FT-Transformer (%p)\n← FT-Transformer가 높음 | 트리가 높음 →", color=MUTED)
        left.set_yticks(list(y), table.index)
        left.invert_yaxis()
        for i, model in enumerate(MODELS):
            bars(right, [at + (i - 1) * (BAR + 0.03) for at in y], drop[model], COLORS[model], ".2f")
        right.set_title(f"회전 후 하락: {verdict['회전']}", loc="left", fontsize=12, fontweight="bold", pad=12)
        right.set_xlabel("회전으로 떨어진 test accuracy (%p)", color=MUTED)
        for ax in (left, right):
            ax.margins(x=0.16)
            ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
            ax.tick_params(length=0, colors=MUTED)
            ax.spines[:].set_visible(False)
        left.tick_params(axis="y", colors=INK)
        right.set_xlim(left=0)
        fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in MODELS], labels=MODELS,
                   loc="upper left", ncols=3, frameon=False, bbox_to_anchor=(0.005, 1.0))
        fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=3)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160, facecolor="white")
    plt.close(fig)
    return fig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results")
    out = Path(parser.parse_args().out)
    # 미실행 칸은 문자열로 저장돼 있어서 NaN으로 읽는다
    table = pd.read_csv(out / "repro_accuracy.csv", index_col="dataset", na_values=["미실행"])
    verdict = pd.read_csv(out / "repro_verdict.csv", index_col="criterion")["verdict"]
    draw(table, verdict, out / "figures" / "main.png")


if __name__ == "__main__":
    main()
