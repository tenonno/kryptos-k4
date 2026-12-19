"""Generate a single high-resolution infographic PNG summarizing K4 H00-H101."""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import k4

OUT_PNG = ROOT / "notes" / "k4_status_summary_102.png"

# Palette: Kryptos oxidized copper & verdigris on dark obsidian
BG = "#0d1216"
CARD = "#151d24"
CARD_ALT = "#1a242d"
BORDER = "#283642"
TEXT = "#eef3f7"
MUTED = "#8fa3b5"
COPPER = "#d48455"
GOLD = "#e6b85c"
TEAL = "#3ec4b6"
RED = "#e06c75"
BLUE = "#5c9ce6"
PURPLE = "#a78bfa"


def bucket_category(exp: dict) -> str:
    cat = (exp.get("category") or "").lower()
    title = (exp.get("title") or "").lower()
    if any(k in cat or k in title for k in ("csp", "columnar", "transposition", "転置", "グリッド", "ジッパー", "ブストロ", "ブロック")):
        return "転置・二重転置・CSP"
    if any(k in cat or k in title for k in ("mask", "マスキング", "ホモフォニック", "モールス", "母音", "ステンシル")):
        return "マスキング（同音/音韻/形状）"
    if any(k in cat or k in title for k in ("彫刻", "タブロ", "時計", "berlin", "weltzeit", "clock", "グリル", "extra l", "k1-k3", "panel")):
        return "彫刻物理・時計・K1〜K3連動"
    if any(k in cat or k in title for k in ("matrix", "polygraphic", "分画", "hill", "playfair", "bifid", "trifid", "feistel", "ダイグラフ", "ポリュビオス", "ビット")):
        return "分画・行列・ダイグラフ"
    if any(k in cat or k in title for k in ("keystream", "ストリーム", "autokey", "prng", "rc4", "solitaire", "gromark", "enigma", "rotor", "running")):
        return "ストリーム・Autokey・PRNG"
    if any(k in cat or k in title for k in ("polyalphabetic", "多表", "vigen", "beaufort", "quagmire", "二重キーワード", "多項式", "座標")):
        return "多表換字・非周期・二重鍵"
    return "統計・構造・エラー耐性・他"


def main() -> None:
    exps = k4.load_registry()
    # Sort by numeric ID
    def exp_num(e: dict) -> int:
        s = e.get("id", "H0")[1:]
        return int(s) if s.isdigit() else 999

    exps = sorted(exps, key=exp_num)
    total = len(exps)
    n_ruled = sum(1 for e in exps if e["status"] == "ruled_out")
    n_standalone = sum(1 for e in exps if e["status"] == "ruled_out_standalone")
    n_base = total - n_ruled - n_standalone

    plt.rcParams["font.family"] = ["BIZ UDPGothic", "Meiryo", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(20, 12.5), dpi=150, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def draw_card(x, y, w, h, fc=CARD, ec=BORDER, lw=1.2, r=1.0):
        patch = FancyBboxPatch(
            (x, y), w, h,
            boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw,
        )
        ax.add_patch(patch)

    # ── Header ───────────────────────────────────────────────────────────────
    ax.text(2.5, 95.3, "KRYPTOS K4  純粋暗号解読プロジェクト — 全102仮説 検証マップ",
            fontsize=24, fontweight="bold", color=TEXT, va="center")
    ax.text(2.5, 91.8, "97文字暗号文 × 公式クリブ24文字（EASTNORTHEAST / BERLINCLOCK）｜ 仮説 H00〜H101 完了時点（2026年12月）",
            fontsize=12.5, color=MUTED, va="center")
    # Badge on top right
    draw_card(80.5, 91.5, 17.0, 5.2, fc="#1e2a33", ec=COPPER, lw=1.5, r=0.8)
    ax.text(89.0, 94.8, "STATUS: UNSOLVED", fontsize=11.5, fontweight="bold", color=COPPER, ha="center", va="center")
    ax.text(89.0, 92.7, "英語平文 復元 = 0件", fontsize=10, color=TEXT, ha="center", va="center")

    # Divider
    ax.plot([2.5, 97.5], [89.6, 89.6], color=BORDER, lw=1.2)

    # ── Row 1: 4 KPI Cards ───────────────────────────────────────────────────
    kpis = [
        ("累計検証仮説数", f"{total} 仮説", f"完全棄却 {n_ruled} ／ 単層棄却 {n_standalone} ／ 基礎統計 {n_base}", TEAL),
        ("最大 厳密証明空間", "7.74 × 10⁴⁸ 鍵", "H101 二部グラフ閉路 ｜ H88 22.3兆 ｜ H100 40.6兆", GOLD),
        ("真の英語解読件数", "0 件", "高自由度SAの24/24過適合5件も非クリブ73文字はノイズ", COPPER),
        ("K4 原文 IoC", "0.0361", "英語 0.0667・ランダム 0.0385 を下回る超平坦分布", BLUE),
    ]
    cw = 22.6
    gap = 1.7
    for idx, (label, val, sub, accent) in enumerate(kpis):
        x = 2.5 + idx * (cw + gap)
        draw_card(x, 76.2, cw, 11.6, fc=CARD, ec=BORDER, lw=1.2, r=0.9)
        ax.plot([x + 0.8, x + cw - 0.8], [87.5, 87.5], color=accent, lw=2.8, solid_capstyle="round")
        ax.text(x + 1.3, 85.1, label, fontsize=11, color=MUTED, va="center")
        ax.text(x + 1.3, 81.2, val, fontsize=21, fontweight="bold", color=accent, va="center")
        ax.text(x + 1.3, 77.9, sub, fontsize=8.8, color=TEXT, va="center")

    # ── Row 2: K4 97-Char Ciphertext & Official Crib Map ─────────────────────
    draw_card(2.5, 58.6, 95.0, 15.6, fc=CARD, ec=BORDER, lw=1.2, r=0.9)
    ax.text(4.0, 72.1, "K4 97文字暗号文 & 公式クリブ位置（物理彫刻パネル 25〜28行目の4行構成 [4, 31, 31, 31]）",
            fontsize=12.5, fontweight="bold", color=TEXT, va="center")
    # Legend for cribs
    ax.add_patch(FancyBboxPatch((64.5, 71.1), 1.6, 1.8, boxstyle="round,pad=0,rounding_size=0.3", facecolor=GOLD, edgecolor="none"))
    ax.text(66.7, 72.0, "21..33: EASTNORTHEAST (13文字)", fontsize=9.8, color=GOLD, va="center", fontweight="bold")
    ax.add_patch(FancyBboxPatch((82.0, 71.1), 1.6, 1.8, boxstyle="round,pad=0,rounding_size=0.3", facecolor=TEAL, edgecolor="none"))
    ax.text(84.2, 72.0, "63..73: BERLINCLOCK (11文字)", fontsize=9.8, color=TEAL, va="center", fontweight="bold")

    ct = k4.K4_CIPHERTEXT
    # Rows: row 0 = 4 chars (cols 27..30), row 1 = 31 chars, row 2 = 31 chars, row 3 = 31 chars
    row_slices = [
        ("R25", 0, 4, 27),
        ("R26", 4, 35, 0),
        ("R27", 35, 66, 0),
        ("R28", 66, 97, 0),
    ]
    cell_w = 2.82
    cell_h = 2.35
    x0 = 8.2
    y_top = 67.6
    for r_idx, (rlabel, start, end, col_off) in enumerate(row_slices):
        ry = y_top - r_idx * 2.78
        ax.text(4.0, ry + cell_h / 2, rlabel, fontsize=9.5, fontweight="bold", color=MUTED, va="center")
        for i in range(start, end):
            col = col_off + (i - start)
            cx = x0 + col * cell_w
            ch = ct[i]
            if 21 <= i <= 33:
                fc, tc, ec = "#3d3118", GOLD, GOLD
            elif 63 <= i <= 73:
                fc, tc, ec = "#123635", TEAL, TEAL
            else:
                fc, tc, ec = "#1d2730", "#c8d5e0", "#2c3b47"
            ax.add_patch(FancyBboxPatch(
                (cx, ry), cell_w - 0.25, cell_h,
                boxstyle="round,pad=0,rounding_size=0.25",
                facecolor=fc, edgecolor=ec, linewidth=0.9,
            ))
            ax.text(cx + (cell_w - 0.25) / 2, ry + cell_h / 2 + 0.05, ch,
                    fontsize=9.5, fontweight="bold", color=tc, ha="center", va="center",
                    fontfamily="DejaVu Sans Mono")

    # ── Row 3 Left: Category Breakdown Bar Chart ─────────────────────────────
    draw_card(2.5, 16.5, 45.8, 40.0, fc=CARD, ec=BORDER, lw=1.2, r=0.9)
    ax.text(4.2, 54.0, "検証済み102仮説のカテゴリ別内訳", fontsize=13.5, fontweight="bold", color=TEXT, va="center")
    ax.text(4.2, 51.3, "古典暗号・物理ギミック・統計・Rust厳密CSPまで全領域を網羅", fontsize=9.8, color=MUTED, va="center")

    cat_counts: dict[str, int] = {}
    for e in exps:
        b = bucket_category(e)
        cat_counts[b] = cat_counts.get(b, 0) + 1
    cats_sorted = sorted(cat_counts.items(), key=lambda kv: kv[1], reverse=True)

    ax_bar = fig.add_axes([0.195, 0.195, 0.265, 0.295], facecolor=CARD)
    labels = [k for k, _ in cats_sorted][::-1]
    vals = [v for _, v in cats_sorted][::-1]
    colors = [COPPER, GOLD, TEAL, BLUE, PURPLE, "#e07a9a", "#7aa2b8"][:len(vals)][::-1]
    bars = ax_bar.barh(labels, vals, color=colors, height=0.62, edgecolor="none")
    ax_bar.set_xlim(0, max(vals) + 6)
    ax_bar.set_facecolor(CARD)
    for spine in ("top", "right", "bottom"):
        ax_bar.spines[spine].set_visible(False)
    ax_bar.spines["left"].set_color(BORDER)
    ax_bar.tick_params(axis="y", colors=TEXT, labelsize=10.5, length=0)
    ax_bar.tick_params(axis="x", colors=MUTED, labelsize=9)
    ax_bar.xaxis.grid(True, color=BORDER, linestyle="--", alpha=0.5)
    ax_bar.set_axisbelow(True)
    for bar, v in zip(bars, vals):
        ax_bar.text(v + 0.6, bar.get_y() + bar.get_height() / 2, f"{v}件",
                    va="center", ha="left", fontsize=10.5, fontweight="bold", color=TEXT)

    # ── Row 3 Right: Crib Best Scatter across H00-H101 ───────────────────────
    draw_card(50.2, 16.5, 47.3, 40.0, fc=CARD, ec=BORDER, lw=1.2, r=0.9)
    ax.text(51.9, 54.0, "全仮説（H00〜H101）の最高クリブ一致数（/24）", fontsize=13.5, fontweight="bold", color=TEXT, va="center")
    ax.text(51.9, 51.3, "赤点線 24/24 の5点は高自由度SA過適合（非クリブ73文字が非英語のため全棄却）", fontsize=9.5, color=MUTED, va="center")

    ax_sc = fig.add_axes([0.545, 0.205, 0.41, 0.285], facecolor=CARD)
    xs, ys, cs = [], [], []
    for e in exps:
        cb = e.get("crib_best")
        if cb is None:
            continue
        xs.append(exp_num(e))
        ys.append(cb)
        cs.append(TEAL if e["status"] == "ruled_out" else GOLD)

    ax_sc.axhspan(0, 21.5, color="#1f2c36", alpha=0.55, zorder=0)
    ax_sc.axhline(24, color=RED, linestyle="--", linewidth=1.8, zorder=2)
    ax_sc.text(2, 24.45, "24 / 24 ライン（英語復元成功 = 0件）", color=RED, fontsize=9.5, fontweight="bold")
    ax_sc.vlines(xs, 0, ys, color=BORDER, linewidth=0.9, alpha=0.7, zorder=1)
    ax_sc.scatter(xs, ys, c=cs, s=34, edgecolors=BG, linewidths=0.5, zorder=3)
    ax_sc.set_xlim(-2, 104)
    ax_sc.set_ylim(0, 26.2)
    ax_sc.set_xlabel("仮説番号 (H00 → H101)", color=MUTED, fontsize=10)
    ax_sc.set_ylabel("最高クリブ一致 (/24)", color=MUTED, fontsize=10)
    ax_sc.set_yticks([0, 6, 12, 18, 24])
    ax_sc.tick_params(colors=MUTED, labelsize=9.5)
    for spine in ("top", "right"):
        ax_sc.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax_sc.spines[spine].set_color(BORDER)
    ax_sc.yaxis.grid(True, color=BORDER, linestyle=":", alpha=0.5)

    # Legend inside scatter
    ax_sc.scatter([], [], c=TEAL, s=36, label="完全棄却 (ruled_out)")
    ax_sc.scatter([], [], c=GOLD, s=36, label="単層棄却 (standalone)")
    leg = ax_sc.legend(loc="lower right", frameon=True, facecolor=CARD_ALT, edgecolor=BORDER, fontsize=9)
    for t in leg.get_texts():
        t.set_color(TEXT)

    # ── Row 4: 4 Breakthrough Proof Cards (Footer) ───────────────────────────
    highlights = [
        ("H44 統計検証", "10万回モンテカルロ証明", "lag 7・STD/Beau KKK 等のスパイクは\n多重比較ノイズ（p=0.06〜0.15）と確定", BLUE),
        ("H88 Rust CSP", "幅広列転置 w=10..16 厳密証明", "全順列空間 22.3兆通り × p=1..12 を\n0.86秒で完全証明 → 0-conflict 解 0件", COPPER),
        ("H100 Rust CSP", "周期ブロック転置 B=2..14 厳密証明", "40.6兆構成（1,872ジョブ）を0.03秒で証明\n＋回転ブロック10.2億構成も完全棄却", GOLD),
        ("H101 代数証明", "二重キーワード超暗号化 厳密排除", "二部グラフ閉路整合で 7.74×10⁴⁸ 鍵を排除\n＋非可換 STD↔KRY 1.83億辞書ペアも0件", TEAL),
    ]
    hw = 22.6
    for idx, (tag, title, desc, accent) in enumerate(highlights):
        x = 2.5 + idx * (hw + gap)
        draw_card(x, 2.6, hw, 12.0, fc=CARD_ALT, ec=BORDER, lw=1.2, r=0.9)
        ax.add_patch(FancyBboxPatch((x + 1.1, 11.4), 6.8, 2.2, boxstyle="round,pad=0,rounding_size=0.4",
                                    facecolor=accent, edgecolor="none"))
        ax.text(x + 4.5, 12.5, tag, fontsize=9.2, fontweight="bold", color=BG, ha="center", va="center")
        ax.text(x + 1.1, 9.3, title, fontsize=10.5, fontweight="bold", color=TEXT, va="center")
        ax.text(x + 1.1, 5.6, desc, fontsize=8.8, color=MUTED, va="center", linespacing=1.45)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150, facecolor=BG)
    plt.close(fig)
    print(f"Saved PNG: {OUT_PNG} ({OUT_PNG.stat().st_size:,} bytes)")

    # Also emit an inline Orca HTML visual wrapping a compact high-quality JPEG (< 512 KB limit)
    scratch_dir = os.environ.get("ORCA_CHAT_SCRATCH_DIR")
    if scratch_dir:
        import io
        from PIL import Image
        im = Image.open(OUT_PNG).convert("RGB")
        im.thumbnail((1800, 1125), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=92, optimize=True)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        html = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Kryptos K4 — 全102仮説 検証サマリー</title>
<style>
  body {{
    margin: 0;
    padding: 8px;
    background: var(--background, #0d1216);
    color: var(--foreground, #eef3f7);
    font-family: var(--font-sans, system-ui, sans-serif);
    display: flex;
    justify-content: center;
  }}
  img {{
    width: 100%;
    max-width: 1200px;
    height: auto;
    border-radius: 10px;
    border: 1px solid var(--border, #283642);
    display: block;
  }}
</style>
</head>
<body>
  <img src="data:image/jpeg;base64,{b64}" alt="Kryptos K4 全102仮説 検証サマリー" />
</body>
</html>
"""
        out_html = Path(scratch_dir) / "k4-status-102.html"
        out_html.write_text(html, encoding="utf-8")
        print(f"Saved Orca visual HTML: {out_html} ({out_html.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
