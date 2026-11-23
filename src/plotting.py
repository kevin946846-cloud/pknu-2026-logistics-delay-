"""그림 공통 스타일 (한글 폰트 자동 선택)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

_CANDIDATES = ["Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic", "Noto Sans KR"]
_available = {f.name for f in font_manager.fontManager.ttflist}
_font = next((f for f in _CANDIDATES if f in _available), "DejaVu Sans")

plt.rcParams.update({
    "font.family": _font,
    "axes.unicode_minus": False,
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
})

COLORS = {"A": "#2f6db5", "B": "#d9822b", "rule": "#8a8a8a", "random": "#c0c0c0", "oracle": "#5aa469"}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
