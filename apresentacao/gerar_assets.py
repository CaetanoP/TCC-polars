from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import polars as pl
import seaborn as sns
import statsmodels.formula.api as smf

# Caminhos
ROOT_POLARS = Path("/Users/caetanofilho/Documents/TCC polars")
INDICADORES = ROOT_POLARS / "data" / "processed" / "indicadores"
ENEM = ROOT_POLARS / "data" / "processed" / "enem"
ASSETS_DIR = Path(__file__).resolve().parent / "assets"
ASSETS_DIR.mkdir(parents=True, exist_ok=True)

BG_SLIDE = "#FAF9F6"
CARD_BG = "#F1EFEA"
GRID_COLOR = "#E6E3DC"
TEXT_DARK = "#16181D"
TEXT_BODY = "#3A404A"


def fmt_pt(casas=1):
    def _fmt(x, pos):
        if casas == 0:
            return f"{x:.0f}"
        return f"{x:.{casas}f}".replace(".", ",")
    return FuncFormatter(_fmt)


def configurar_estilo_editorial():
    sns.set_theme(style="ticks", context="notebook")
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 11.0,
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT_DARK,
        "axes.labelsize": 11.0,
        "axes.labelcolor": TEXT_DARK,
        "xtick.labelsize": 10.0,
        "ytick.labelsize": 10.0,
        "legend.fontsize": 9.5,
        "legend.title_fontsize": 10.0,
        "text.color": TEXT_DARK,
        "axes.edgecolor": TEXT_BODY,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID_COLOR,
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "grid.alpha": 0.9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "xtick.color": TEXT_BODY,
        "ytick.color": TEXT_BODY,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "figure.facecolor": BG_SLIDE,
        "axes.facecolor": BG_SLIDE,
        "savefig.facecolor": BG_SLIDE,
    })


configurar_estilo_editorial()

ORDEM_REDE = ["Federal", "Privada", "Municipal", "Estadual"]
CORES_REDE = {
    "Federal": "#1D4ED8",
    "Privada": "#1B7A43",
    "Municipal": "#D97706",
    "Estadual": "#C84B25",
}
CORES_AFD = ["#1D4ED8", "#93C5FD", "#C84B25", "#FDBA74", "#CBD5E1"]


def salvar(fig, nome):
    out = ASSETS_DIR / f"{nome}.png"
    fig.savefig(out, format="png", dpi=300, bbox_inches="tight", facecolor=BG_SLIDE)
    plt.close(fig)
    print(f"[OK] {out.name}")


def ajustar(formula, dados_df, cluster="CO_MUNICIPIO"):
    df = dados_df.to_pandas()
    grupos_c = df[cluster].astype("category").cat.codes.to_numpy()
    return smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": grupos_c})


def ic(m, t):
    c = m.conf_int().loc[t]
    return m.params[t], c[0], c[1]


base = (
    pl.read_parquet(INDICADORES / "indicadores_ensino_medio_2024.parquet")
    .join(pl.read_parquet(ENEM / "enem_escolas_2024.parquet"), left_on="CO_ENTIDADE", right_on="CO_ESCOLA", how="inner")
    .filter(pl.col("IN_MIN_10_ALUNOS"))
)
print(f"Escolas analisadas: {base.height:,}")

# =========================================================================
# FIG 01: Composição AFD (EM Geral) e DSU por Rede
# =========================================================================
perfil = (
    base.group_by("NO_DEPENDENCIA")
    .agg(
        pl.len().alias("ESCOLAS"),
        pl.col("DSU_MED_DOC_SUPERIOR").mean().round(1).alias("DSU"),
        *[pl.col(f"AFD_MED_CAT_{k}").mean().round(1).alias(f"AFD_G{k}") for k in range(1, 6)],
    )
    .sort(pl.col("NO_DEPENDENCIA").replace_strict({r: i for i, r in enumerate(ORDEM_REDE)}))
)
grupos = {
    "AFD_G1": "G1: Licenciatura na disciplina (EM geral)",
    "AFD_G2": "G2: Bacharelado na disciplina",
    "AFD_G3": "G3: Licenciatura em outra área (EM geral)",
    "AFD_G4": "G4: Outro superior",
    "AFD_G5": "G5: Sem superior",
}
redes = perfil["NO_DEPENDENCIA"].to_list()

fig, ax = plt.subplots(figsize=(7.6, 4.1))
esq = np.zeros(perfil.height)
for (col, rot), cor in zip(grupos.items(), CORES_AFD):
    v = perfil[col].to_numpy()
    ax.barh(redes, v, left=esq, height=0.58, color=cor, label=rot, edgecolor=BG_SLIDE, linewidth=1.0)
    for y, (x0, w) in enumerate(zip(esq, v)):
        if w >= 6.0:
            cor_txt = "white" if col in ("AFD_G1", "AFD_G3") else TEXT_DARK
            peso_txt = "bold" if col in ("AFD_G1", "AFD_G3") else "normal"
            ax.text(x0 + w / 2, y, f"{w:.1f}%".replace(".", ","), ha="center", va="center",
                    fontsize=10.0, color=cor_txt, fontweight=peso_txt)
    esq += v
ax.scatter(perfil["DSU"], redes, marker="D", s=58, color=TEXT_DARK, edgecolor=BG_SLIDE, linewidth=1.0, zorder=5,
           label="DSU: Docentes c/ curso superior (%)")
ax.set_xlim(0, 102)
ax.invert_yaxis()
ax.set_xlabel("Proporção média de docências do Ensino Médio por escola (%)")
ax.grid(axis="y", visible=False)
sns.despine(ax=ax, top=True, right=True)
ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.27), ncol=2, frameon=False, columnspacing=1.1, handletextpad=0.5)
salvar(fig, "fig01_afd_dsu")

# =========================================================================
# FIG 02: Densidade e Boxplot (Efeito-Piso)
# =========================================================================
fis = {r: base.filter(pl.col("NO_DEPENDENCIA") == r)["PCT_ACERTO_FISICA"].to_numpy() for r in ORDEM_REDE}
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.1), sharex=True, gridspec_kw={"height_ratios": [2.25, 1.05], "hspace": 0.24})
for r, v in fis.items():
    n_fmt = f"{len(v):,d}".replace(",", ".")
    sns.kdeplot(x=v, ax=ax1, color=CORES_REDE[r], fill=True, alpha=0.16, linewidth=2.0, label=f"{r} (n = {n_fmt})")
for ax in (ax1, ax2):
    ax.axvline(20, ls="--", color=TEXT_DARK, lw=1.3, zorder=4)
ax1.annotate("Piso do chute aleatório\n(20% = 3,2 de 16 questões)", xy=(20, 0.086), xytext=(29.0, 0.092),
             ha="left", va="center", fontsize=9.8, fontweight="bold", color=TEXT_DARK,
             bbox=dict(boxstyle="round,pad=0.3", facecolor=CARD_BG, edgecolor=GRID_COLOR, alpha=0.96),
             arrowprops=dict(arrowstyle="->", color=TEXT_DARK, lw=1.1, connectionstyle="arc3,rad=0.12"))
ax1.set_ylim(0, 0.115)
ax1.set_xlim(6, 82)
ax1.yaxis.set_major_formatter(fmt_pt(2))
ax1.set_ylabel("Densidade de escolas")
ax1.legend(loc="upper right", frameon=True, facecolor=BG_SLIDE, framealpha=0.95, edgecolor=GRID_COLOR)
ax1.set_title("(a) Distribuição entre escolas", loc="left", fontsize=10.8, fontweight="bold", pad=6)

bp = ax2.boxplot(list(fis.values()), orientation="horizontal", tick_labels=ORDEM_REDE, patch_artist=True, showfliers=False, widths=0.58,
                 medianprops=dict(color=TEXT_DARK, linewidth=1.8), whiskerprops=dict(color=TEXT_BODY, linewidth=1.1),
                 capprops=dict(color=TEXT_BODY, linewidth=1.1), boxprops=dict(edgecolor=TEXT_DARK, linewidth=1.0))
for caixa, r in zip(bp["boxes"], ORDEM_REDE):
    caixa.set_facecolor(CORES_REDE[r])
    caixa.set_alpha(0.68)
ax2.invert_yaxis()
ax2.set_xlabel("Taxa média de acerto nos 16 itens válidos de Física por escola (%)")
ax2.grid(axis="y", visible=False)
ax2.set_title("(b) Mediana e quartis por rede", loc="left", fontsize=10.8, fontweight="bold", pad=6)
sns.despine(ax=ax1, top=True, right=True)
sns.despine(ax=ax2, top=True, right=True)
salvar(fig, "fig02_efeito_piso")

# =========================================================================
# FIG 03b: Dispersão Física x INSE vs Física x AFD G3
# =========================================================================
pub_disp = base.filter(pl.col("NO_DEPENDENCIA").is_in(["Estadual", "Federal", "Municipal"]) & pl.col("MEDIA_INSE").is_not_null())
priv_disp = base.filter((pl.col("NO_DEPENDENCIA") == "Privada") & pl.col("AFD_MED_CAT_3").is_not_null())
pub_afd = pub_disp.filter(pl.col("AFD_MED_CAT_3").is_not_null())

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.8, 4.1), sharey=True, gridspec_kw={"wspace": 0.14})
for r in ["Estadual", "Municipal", "Federal"]:
    sub = pub_disp.filter(pl.col("NO_DEPENDENCIA") == r)
    ax1.scatter(sub["MEDIA_INSE"], sub["PCT_ACERTO_FISICA"], s=8, alpha=0.28, color=CORES_REDE[r], edgecolors="none", label=r, rasterized=True)
_x_in = pub_disp["MEDIA_INSE"].to_numpy(); _y_in = pub_disp["PCT_ACERTO_FISICA"].to_numpy()
_bx, _bmu, _blo, _bhi = [], [], [], []
for _a in np.arange(3.25, 6.51, 0.25):  # médias por faixa de 0,25 de INSE com pelo menos 20 escolas
    _m = (_x_in >= _a) & (_x_in < _a + 0.25)
    if _m.sum() < 20:
        continue
    _s = _y_in[_m]; _se = _s.std(ddof=1) / np.sqrt(_m.sum())
    _bx.append(_x_in[_m].mean()); _bmu.append(_s.mean()); _blo.append(_s.mean() - 1.96 * _se); _bhi.append(_s.mean() + 1.96 * _se)
ax1.fill_between(_bx, _blo, _bhi, color=TEXT_DARK, alpha=0.18, lw=0)
ax1.plot(_bx, _bmu, color=TEXT_DARK, lw=2.0, marker="o", ms=3.2, label="Média por faixa de INSE (IC 95%)")
ax1.text(0.04, 0.95, "r = +0,62 | ρ = +0,65", transform=ax1.transAxes, va="top", fontsize=9.2, fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_SLIDE, edgecolor=GRID_COLOR, alpha=0.95))
ax1.set_title("(a) INSE (Públicas)", fontsize=11.0)
ax1.set_xlabel("Média INSE (SAEB)")
ax1.set_ylabel("Acerto em Física (%)")
ax1.legend(loc="upper left", bbox_to_anchor=(0.02, 0.85), frameon=True, facecolor=BG_SLIDE, framealpha=0.94, fontsize=8.2, markerscale=1.8)

xa = np.linspace(0, 100, 100)
for r in ["Estadual", "Municipal", "Federal"]:
    sub = pub_afd.filter(pl.col("NO_DEPENDENCIA") == r)
    ax2.scatter(sub["AFD_MED_CAT_3"], sub["PCT_ACERTO_FISICA"], s=8, alpha=0.24, color=CORES_REDE[r], edgecolors="none", rasterized=True)
ax2.plot(xa, np.polyval(np.polyfit(pub_afd["AFD_MED_CAT_3"].to_numpy(), pub_afd["PCT_ACERTO_FISICA"].to_numpy(), 1), xa),
         color=TEXT_DARK, lw=2.0)
ax2.text(0.04, 0.95, "Públicas: r = −0,21", transform=ax2.transAxes, va="top", fontsize=9.2, fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_SLIDE, edgecolor=GRID_COLOR, alpha=0.95))
ax2.set_title("(b) AFD G3 Geral (Públicas)", fontsize=11.0)
ax2.set_xlabel("AFD Grupo 3 geral (%)")

ax3.scatter(priv_disp["AFD_MED_CAT_3"], priv_disp["PCT_ACERTO_FISICA"], s=8, alpha=0.24, color=CORES_REDE["Privada"], edgecolors="none", rasterized=True)
ax3.plot(xa, np.polyval(np.polyfit(priv_disp["AFD_MED_CAT_3"].to_numpy(), priv_disp["PCT_ACERTO_FISICA"].to_numpy(), 1), xa),
         color=TEXT_DARK, lw=2.0)
ax3.text(0.04, 0.95, "Privada: r = −0,18\n(sem INSE no SAEB)", transform=ax3.transAxes, va="top", fontsize=8.8, fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.22", facecolor=BG_SLIDE, edgecolor=GRID_COLOR, alpha=0.95))
ax3.set_title("(c) AFD G3 Geral (Privada)", fontsize=11.0)
ax3.set_xlabel("AFD Grupo 3 geral (%)")
for ax in (ax1, ax2, ax3):
    ax.axhline(20, ls="--", color=TEXT_BODY, lw=1.0)
    sns.despine(ax=ax, top=True, right=True)
salvar(fig, "fig03b_dispersao_inse_afd")

# =========================================================================
# FIG 04: Forest Plot (Viés de Omissão INSE + Efeitos Padronizados)
# =========================================================================
REGRESSORES = ["AFD_MED_CAT_1", "AFD_MED_CAT_3", "TDI_MED_TOTAL", "ATU_MED_TOTAL",
               "DSU_MED_DOC_SUPERIOR", "TX_ABSTENCAO_DIA2", "NO_CATEGORIA", "NO_DEPENDENCIA", "SG_UF", "CO_MUNICIPIO"]
dados_todas = base.drop_nulls(REGRESSORES).with_columns(
    (pl.col("AFD_MED_CAT_3") / 10).alias("AFD_G3_10"),
    (pl.col("AFD_MED_CAT_1") / 10).alias("AFD_G1_10"),
)
dados_pub = (
    dados_todas.filter(pl.col("NO_DEPENDENCIA").is_in(["Estadual", "Federal", "Municipal"]))
    .drop_nulls(["MEDIA_INSE"])
    .with_columns((pl.col("MEDIA_INSE") - pl.col("MEDIA_INSE").mean()).alias("INSE_C"))
    .with_columns((pl.col("INSE_C") ** 2).alias("INSE_C2"))
)
REDE_F = 'C(NO_DEPENDENCIA, Treatment(reference="Estadual"))'
CONTROLES = "TDI_MED_TOTAL + ATU_MED_TOTAL + DSU_MED_DOC_SUPERIOR + TX_ABSTENCAO_DIA2 + C(NO_CATEGORIA) + C(SG_UF)"

m1_biv = ajustar("PCT_ACERTO_FISICA ~ AFD_G3_10", dados_todas)
m2_todas = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_10 + {REDE_F} + {CONTROLES}", dados_todas)
m3a_pub = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_10 + {REDE_F} + {CONTROLES}", dados_pub)
m3b_inse = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_10 + MEDIA_INSE + {REDE_F} + {CONTROLES}", dados_pub)
m3c_inse2 = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_10 + INSE_C + INSE_C2 + {REDE_F} + {CONTROLES}", dados_pub)
m3b_g1 = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G1_10 + MEDIA_INSE + {REDE_F} + {CONTROLES}", dados_pub)

fig, (axa, axb) = plt.subplots(1, 2, figsize=(8.6, 4.4), gridspec_kw={"width_ratios": [1.05, 1.10], "wspace": 0.78})
traj = [
    ("M1: Bivariado (Todas)", ic(m1_biv, "AFD_G3_10"), "#C84B25", "o"),
    ("M2: Todas s/ INSE", ic(m2_todas, "AFD_G3_10"), "#C84B25", "o"),
    ("M3a: Públicas s/ INSE", ic(m3a_pub, "AFD_G3_10"), "#C84B25", "o"),
    ("M3b: Públicas + INSE", ic(m3b_inse, "AFD_G3_10"), "#991B1B", "s"),
    ("M3c: Públicas + INSE²", ic(m3c_inse2, "AFD_G3_10"), "#991B1B", "s"),
    ("M3b-E: Espelho G1 (+INSE)", ic(m3b_g1, "AFD_G1_10"), "#1D4ED8", "D"),
]
for y, (rot, (c, lo, hi), cor, mk) in enumerate(traj):
    axa.errorbar(c, y, xerr=[[c - lo], [hi - c]], fmt=mk, color=cor, capsize=4, ms=6.2, lw=1.7)
    tx_x = c + 0.11 if abs(c) < 0.14 else c
    axa.text(tx_x, y - 0.21, f"{c:+.2f}".replace(".", ","), va="bottom", ha="center", fontsize=9.4, fontweight="bold", color=cor)
axa.axvline(0, color=TEXT_DARK, lw=1.1, ls="--")
axa.set_yticks(range(len(traj)), [t[0] for t in traj])
axa.set_ylim(len(traj) - 0.45, -0.62)
axa.set_xlim(-1.44, 0.42)
axa.xaxis.set_major_formatter(fmt_pt(1))
axa.set_xlabel("Δ Acerto em Física (p.p.)\npor +10 p.p. de AFD geral")
axa.set_title("(a) Queda do AFD ao controlar INSE", fontsize=11.0, pad=12)
sns.despine(ax=axa, top=True, right=True)

nomes = {
    "MEDIA_INSE": "INSE escolar\n(SAEB)",
    "TDI_MED_TOTAL": "Distorção\nidade-série (TDI)",
    "TX_ABSTENCAO_DIA2": "Abstenção\nno 2º dia",
    "DSU_MED_DOC_SUPERIOR": "Docentes c/\nsuperior (DSU)",
    "ATU_MED_TOTAL": "Alunos por\nturma (ATU)",
    "AFD_G3_10": "AFD G3 geral\n(EM)",
}
for y, (t, rot) in enumerate(nomes.items()):
    dp = dados_pub[t].std()
    c, lo, hi = (v * dp for v in ic(m3b_inse, t))
    cor = "#1D4ED8" if t == "MEDIA_INSE" else ("#991B1B" if t == "AFD_G3_10" else "#4B5568")
    axb.errorbar(c, y, xerr=[[c - lo], [hi - c]], fmt="s", color=cor, capsize=4, ms=6.0, lw=1.7)
    tx_x = c + 0.28 if 0 < c < 0.25 else (c - 0.26 if -0.25 < c < 0 else c)
    axb.text(tx_x, y - 0.21, f"{c:+.2f}".replace(".", ","), va="bottom", ha="center", fontsize=9.4,
             fontweight="bold" if t in ("MEDIA_INSE", "AFD_G3_10") else "semibold", color=cor)
axb.axvline(0, color=TEXT_DARK, lw=1.1, ls="--")
axb.set_yticks(range(len(nomes)), list(nomes.values()))
axb.set_ylim(len(nomes) - 0.45, -0.62)
axb.set_xlim(-1.35, 3.25)
axb.xaxis.set_major_formatter(fmt_pt(0))
axb.set_xlabel("Δ Acerto em Física (p.p.)\npor +1 desvio-padrão (M3b)")
axb.set_title("(b) Efeitos padronizados (Públicas)", fontsize=11.0, pad=12)
sns.despine(ax=axb, top=True, right=True)
salvar(fig, "fig04_forest_ols")

# =========================================================================
# FIG 05: Estratos INSE (com nota n=5 no Nível VII)
# =========================================================================
pub = dados_pub.with_columns(
    ((pl.col("AFD_MED_CAT_3") - pl.col("AFD_MED_CAT_3").mean()) / 10).alias("AFD_G3_C"),
    ((pl.col("AFD_MED_CAT_1") - pl.col("AFD_MED_CAT_1").mean()) / 10).alias("AFD_G1_C"),
)
est = (
    pub.filter(pl.col("NO_DEPENDENCIA") == "Estadual")
    .with_columns(
        ((pl.col("AFD_MED_CAT_3") - pl.col("AFD_MED_CAT_3").mean()) / 10).alias("AFD_G3_C"),
        (pl.col("MEDIA_INSE") - pl.col("MEDIA_INSE").mean()).alias("INSE_C"),
    )
    .with_columns((pl.col("INSE_C") ** 2).alias("INSE_C2"))
)
MEDIA_INSE = pub["MEDIA_INSE"].mean()

NIVEIS = ["Nível II", "Nível III", "Nível IV", "Nível V", "Nível VI", "Nível VII"]
PERFIS = {
    "Alta adequação geral (G1 ≥ 75%)": ("#1D4ED8", "o", "-"),
    "Intermediária": ("#4B5568", "s", "--"),
    "Alta fora da área (G3 ≥ 35%)": ("#C84B25", "^", "-"),
}
estratos = (
    pub.filter(pl.col("INSE_CLASSIFICACAO").is_in(NIVEIS))
    .with_columns(
        pl.when(pl.col("AFD_MED_CAT_1") >= 75).then(pl.lit(list(PERFIS)[0]))
        .when(pl.col("AFD_MED_CAT_3") >= 35).then(pl.lit(list(PERFIS)[2]))
        .otherwise(pl.lit(list(PERFIS)[1])).alias("PERFIL")
    )
    .group_by("INSE_CLASSIFICACAO", "PERFIL")
    .agg(pl.len().alias("N"), pl.col("PCT_ACERTO_FISICA").mean().alias("MEDIA"), pl.col("PCT_ACERTO_FISICA").std().alias("DP"))
    .with_columns((1.96 * pl.col("DP") / pl.col("N").sqrt()).alias("IC95"))
)
fig, ax = plt.subplots(figsize=(7.6, 4.6))
for k, (perfil_nome, (cor, mk, ls)) in enumerate(PERFIS.items()):
    d = estratos.filter(pl.col("PERFIL") == perfil_nome).sort(
        pl.col("INSE_CLASSIFICACAO").replace_strict({n: i for i, n in enumerate(NIVEIS)})
    )
    x = np.array([NIVEIS.index(n) for n in d["INSE_CLASSIFICACAO"]]) + (k - 1) * 0.08
    ax.errorbar(x, d["MEDIA"], yerr=d["IC95"], fmt=f"{ls}{mk}", color=cor, capsize=4, label=perfil_nome, lw=2.0, ms=6.5, elinewidth=1.4)
ext = estratos.pivot(on="PERFIL", index="INSE_CLASSIFICACAO", values="MEDIA")
ext_ic = estratos.pivot(on="PERFIL", index="INSE_CLASSIFICACAO", values="IC95")
for n in NIVEIS:
    linha = ext.filter(pl.col("INSE_CLASSIFICACAO") == n)
    linha_ic = ext_ic.filter(pl.col("INSE_CLASSIFICACAO") == n)
    if linha.height and linha[list(PERFIS)[0]][0] is not None and linha[list(PERFIS)[2]][0] is not None:
        gap = linha[list(PERFIS)[0]][0] - linha[list(PERFIS)[2]][0]
        topo = linha[list(PERFIS)[0]][0] + (linha_ic[list(PERFIS)[0]][0] or 0.0)
        gap_str = f"{gap:+.1f}".replace(".", ",")
        nota_n = " (n=5)" if n == "Nível VII" else ""
        x_pos = NIVEIS.index(n) + (0.06 if n == "Nível II" else (-0.16 if n == "Nível VI" else -0.05))
        ax.annotate(f"Δ = {gap_str} p.p.{nota_n}", (x_pos, topo + 1.0), ha="center", fontsize=9.0,
                    color="#1D4ED8" if gap >= 7.0 else TEXT_DARK, fontweight="bold" if gap >= 7.0 else "normal",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_SLIDE, edgecolor="none", alpha=0.92))
ax.axhline(20, ls="--", color=TEXT_DARK, lw=1.2)
ax.text(5.15, 20.5, "Piso do chute aleatório (20%)", ha="right", fontsize=9.2, color=TEXT_DARK, fontweight="semibold")
ax.set_ylim(18.5, 48.5)
ax.set_xlim(-0.4, 5.5)
ax.set_xticks(range(len(NIVEIS)), NIVEIS)
ax.set_xlabel("Nível Socioeconômico da escola (INSE/SAEB — Redes Públicas)")
ax.set_ylabel("Taxa média de acerto em Física (%, IC 95%)")
ax.legend(loc="upper left", frameon=True, facecolor=BG_SLIDE, framealpha=0.95, edgecolor=GRID_COLOR)
sns.despine(ax=ax, top=True, right=True)
salvar(fig, "fig05_inse_estratos")

# =========================================================================
# FIG 06: Efeito Marginal Condicional (Linear vs INSE² e Estadual)
# =========================================================================
m_lin = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_C * INSE_C + {REDE_F} + {CONTROLES}", pub)
m_quad = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_C * INSE_C + INSE_C2 + {REDE_F} + {CONTROLES}", pub)
m_est_q = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_C * INSE_C + INSE_C2 + {CONTROLES}", est)
grade = np.linspace(pub["MEDIA_INSE"].quantile(0.01), pub["MEDIA_INSE"].quantile(0.99), 100)
z_pub = grade - MEDIA_INSE
z_est = grade - est["MEDIA_INSE"].mean()


def efeito_marginal(m, afd, z):
    t = f"{afd}:INSE_C"
    V = m.cov_params()
    me = m.params[afd] + m.params[t] * z
    ep = np.sqrt(V.loc[afd, afd] + z ** 2 * V.loc[t, t] + 2 * z * V.loc[afd, t])
    return me, me - 1.96 * ep, me + 1.96 * ep


fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(8.0, 4.2), sharex=True, sharey=True, gridspec_kw={"wspace": 0.16})
me_l, lo_l, hi_l = efeito_marginal(m_lin, "AFD_G3_C", z_pub)
me_q, lo_q, hi_q = efeito_marginal(m_quad, "AFD_G3_C", z_pub)
ax_a.plot(grade, me_l, color="#6B7280", lw=1.6, ls="--", label="Linear (β₃ = −0,362)")
ax_a.fill_between(grade, lo_l, hi_l, color="#6B7280", alpha=0.14)
ax_a.plot(grade, me_q, color="#C84B25", lw=2.3, label="Com INSE² (β₃ = −0,127)")
ax_a.fill_between(grade, lo_q, hi_q, color="#C84B25", alpha=0.22)
ax_a.set_title("(a) Todas públicas: Linear vs. INSE²", fontsize=10.6)
ax_a.legend(loc="lower left", frameon=True, facecolor=BG_SLIDE, framealpha=0.95, fontsize=8.8)

me_e, lo_e, hi_e = efeito_marginal(m_est_q, "AFD_G3_C", z_est)
ax_b.plot(grade, me_e, color="#1D4ED8", lw=2.3, label="Estadual + INSE² (β₃ = −0,089)")
ax_b.fill_between(grade, lo_e, hi_e, color="#1D4ED8", alpha=0.22)
ax_b.set_title("(b) Apenas Rede Estadual + INSE²", fontsize=10.6)
ax_b.legend(loc="lower left", frameon=True, facecolor=BG_SLIDE, framealpha=0.95, fontsize=8.8)

for ax in (ax_a, ax_b):
    ax.axhline(0, color=TEXT_DARK, lw=1.1, ls="--", zorder=2)
    ax.axvline(MEDIA_INSE, color="#6B7280", ls=":", lw=1.2, zorder=2)
    ax.set_xlabel("INSE médio da escola")
    ax.yaxis.set_major_formatter(fmt_pt(1))
    ax2 = ax.twinx()
    ax2.hist(pub["MEDIA_INSE"].to_numpy(), bins=35, color="#4B5568", alpha=0.14, edgecolor="none")
    ax2.set_yticks([])
    ax2.set_ylim(0, ax2.get_ylim()[1] * 3.8)
    sns.despine(ax=ax, top=True, right=True)
    sns.despine(ax=ax2, top=True, right=True, left=True)
ax_a.set_ylabel("Efeito marginal do AFD G3 (p.p. / +10 p.p.)")
salvar(fig, "fig06_efeito_marginal_inse")

# =========================================================================
# FIG 07: Contraste entre Áreas (Falsificação Padronizada com INSE + INSE²)
# =========================================================================
areas = [
    ("Linguagens (TRI)", "MEDIA_LC", "#4B5568"),
    ("CN Geral (TRI)", "MEDIA_CN", "#4B5568"),
    ("Humanas (TRI)", "MEDIA_CH", "#4B5568"),
    ("Biologia (%)", "PCT_ACERTO_BIOLOGIA", "#1B7A43"),
    ("Física (%)", "PCT_ACERTO_FISICA", "#C84B25"),
    ("Matemática (TRI)", "MEDIA_MT", "#4B5568"),
    ("Química (%)", "PCT_ACERTO_QUIMICA", "#6D28D9"),
]
sd_x = dados_pub["AFD_G3_10"].std()
betas_std, ci_lo, ci_hi, rots, cors = [], [], [], [], []
for rot, col, cor in areas:
    m = ajustar(f"{col} ~ AFD_G3_10 + INSE_C + INSE_C2 + {REDE_F} + {CONTROLES}", dados_pub)
    sd_y = dados_pub[col].std()
    c, lo, hi = (v * sd_x / sd_y for v in ic(m, "AFD_G3_10"))
    betas_std.append(c); ci_lo.append(lo); ci_hi.append(hi); rots.append(rot); cors.append(cor)

fig, ax = plt.subplots(figsize=(7.6, 4.2))
y = np.arange(len(rots))
for i, (rot, c, lo, hi, cor) in enumerate(zip(rots, betas_std, ci_lo, ci_hi, cors)):
    ax.errorbar(c, i, xerr=[[c - lo], [hi - c]], fmt="s", color=cor, capsize=4, ms=6.8, lw=1.9)
    ax.text(c, i - 0.21, f"{c:+.3f} DP".replace(".", ","), va="bottom", ha="center", fontsize=9.2, fontweight="bold", color=cor)
ax.axvline(0, color=TEXT_DARK, lw=1.1, ls="--")
ax.set_yticks(y, rots)
ax.set_ylim(len(rots) - 0.45, -0.65)
ax.set_xlim(-0.115, 0.015)
ax.xaxis.set_major_formatter(fmt_pt(2))
ax.set_xlabel("Efeito padronizado de +1 DP de AFD G3 geral (em desvios-padrão do desfecho, com INSE + INSE²)")
ax.set_title("Teste de falsificação entre todas as áreas do ENEM 2024 (Públicas, N = 16.133)", fontsize=11.0, pad=10)
sns.despine(ax=ax, top=True, right=True)
salvar(fig, "fig07_falsificacao_areas")

# =========================================================================
# FIG 08: 16 Itens de Física por Dificuldade TRI
# =========================================================================
REDES_COD = {1: "Federal", 2: "Estadual", 3: "Municipal", 4: "Privada"}
itens_raw = pl.read_parquet(ENEM / "enem_itens_desempenho_2024.parquet").filter((pl.col("IN_FISICA") == 1) & (pl.col("IN_ITEM_ABAN") == 0))
itens = (
    itens_raw.with_columns(pl.col("TP_DEPENDENCIA_ADM_ESC").replace_strict(REDES_COD).alias("REDE"))
    .group_by("CO_ITEM", "CO_HABILIDADE", "NU_PARAM_A", "NU_PARAM_B", "NU_PARAM_C", "REDE")
    .agg((pl.col("QTD_ACERTOS").sum() / pl.col("QTD_RESPOSTAS").sum() * 100).alias("PCT"))
    .pivot(on="REDE", index=["CO_ITEM", "CO_HABILIDADE", "NU_PARAM_A", "NU_PARAM_B", "NU_PARAM_C"], values="PCT")
    .sort("NU_PARAM_B")
    .with_columns(
        pl.when(pl.col("NU_PARAM_B") <= pl.col("NU_PARAM_B").median()).then(pl.lit("Mais acessível"))
        .otherwise(pl.lit("Mais difícil")).alias("FAIXA")
    )
)
fig, ax = plt.subplots(figsize=(8.0, 4.4))
x = np.arange(itens.height)
for r, (mk, ls) in {"Privada": ("s", "-"), "Federal": ("o", "-"), "Estadual": ("^", "-")}.items():
    ax.plot(x, itens[r], marker=mk, linestyle=ls, color=CORES_REDE[r], label=r, lw=2.0, ms=5.8)
ax.fill_between(x, itens["Estadual"], itens["Federal"], color=CORES_REDE["Estadual"], alpha=0.11, label="Hiato Federal–Estadual")
ax.axhline(20, ls="--", color=TEXT_DARK, lw=1.1)
ax.text(0.15, 21.4, "Chute aleatório (20%)", ha="left", fontsize=9.0, fontweight="bold", color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_SLIDE, edgecolor="none", alpha=0.88))
meio = (itens["FAIXA"] == "Mais acessível").sum() - 0.5
ax.axvline(meio, color="#4B5568", ls=":", lw=1.4)
ax.set_ylim(7, 68)
ax.text(meio / 2, 64.2, "Faixa acessível (b ≤ 1,28)", ha="center", fontsize=10.0, fontweight="bold", color=TEXT_DARK)
ax.text(meio + (itens.height - meio) / 2, 64.2, "Faixa difícil (b > 1,28)", ha="center", fontsize=10.0, fontweight="bold", color=TEXT_DARK)
ax.set_xticks(x, [f"H{h}\n({b:.2f})".replace(".", ",") for h, b in zip(itens["CO_HABILIDADE"], itens["NU_PARAM_B"])], fontsize=8.4)
ax.set_xlabel("16 itens válidos de Física ordenados pela dificuldade TRI — Habilidade e parâmetro b")
ax.set_ylabel("Taxa de acerto dos participantes (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False, ncol=4, fontsize=9.8, columnspacing=1.2, handletextpad=0.5)
sns.despine(ax=ax, top=True, right=True)
salvar(fig, "fig08_tri_itens")

# =========================================================================
# FIG 09: Análise de Distratores (A–E) nos 16 Itens de Física
# =========================================================================
it_alt = (
    itens_raw.with_columns(pl.col("TP_DEPENDENCIA_ADM_ESC").replace_strict(REDES_COD).alias("REDE"))
    .group_by("CO_ITEM", "CO_HABILIDADE", "TX_GABARITO", "NU_PARAM_B", "REDE")
    .agg([
        (pl.col("QTD_ACERTOS").sum() / pl.col("QTD_RESPOSTAS").sum() * 100).alias("PCT_OK"),
        *[(pl.col(f"QTD_{a}").sum() / pl.col("QTD_RESPOSTAS").sum() * 100).alias(f"PCT_{a}") for a in ["A", "B", "C", "D", "E"]],
    ])
)
linhas_dist = []
for row in it_alt.filter(pl.col("REDE") == "Estadual").sort("NU_PARAM_B").iter_rows(named=True):
    gab = row["TX_GABARITO"]
    dists = {a: row[f"PCT_{a}"] for a in ["A", "B", "C", "D", "E"] if a != gab}
    top_d, top_pct = max(dists.items(), key=lambda kv: kv[1])
    linhas_dist.append({
        "CO_ITEM": int(row["CO_ITEM"]), "CO_HABILIDADE": int(row["CO_HABILIDADE"]),
        "NU_PARAM_B": float(row["NU_PARAM_B"]), "EST_OK": float(row["PCT_OK"]),
        "EST_TOP_DIST": top_d, "EST_TOP_DIST_PCT": float(top_pct), "DIST_SUPERA": bool(top_pct > row["PCT_OK"]),
    })
df_d = pl.DataFrame(linhas_dist)

fig = plt.figure(figsize=(9.2, 4.7))
gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.28], wspace=0.32)
ax_l = fig.add_subplot(gs[0, 0])
y_pos = np.arange(df_d.height)
h_b = 0.38
ax_l.barh(y_pos - h_b/2, df_d["EST_OK"], height=h_b, color="#1D4ED8", label="Gabarito (Estadual)")
ax_l.barh(y_pos + h_b/2, df_d["EST_TOP_DIST_PCT"], height=h_b, color="#C84B25", label="Top distrator (Estadual)")
for idx, r in enumerate(df_d.iter_rows(named=True)):
    mark = "*" if r["DIST_SUPERA"] else ""
    pct_s = f"{r['EST_TOP_DIST_PCT']:.1f}%".replace(".", ",")
    ax_l.text(r["EST_TOP_DIST_PCT"] + 0.8, idx + h_b/2, f"{r['EST_TOP_DIST']} ({pct_s}){mark}",
              va="center", fontsize=7.2, fontweight="bold" if r["DIST_SUPERA"] else "normal",
              color="#9A3412" if r["DIST_SUPERA"] else TEXT_BODY)
ax_l.axvline(20, ls="--", color=TEXT_DARK, lw=1.0)
ax_l.set_yticks(y_pos, [f"{r['CO_ITEM']} (b={r['NU_PARAM_B']:.2f})".replace(".", ",") for r in df_d.iter_rows(named=True)], fontsize=7.8)
ax_l.invert_yaxis()
ax_l.set_xlim(0, 68)
ax_l.set_xlabel("Marcações na rede Estadual (%)")
ax_l.set_title("(a) Gabarito vs. top distrator", fontsize=10.6, pad=24)
ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=2, frameon=False, fontsize=8.4)
ax_l.grid(axis="y", visible=False)
sns.despine(ax=ax_l, top=True, right=True)

gs_r = gs[0, 1].subgridspec(2, 2, hspace=0.48, wspace=0.28)
destaques = [
    (88293, "Item 88293 (H22, b=1,04)\nGab: C | Distrator E"),
    (141661, "Item 141661 (H17, b=0,81)\nGab: A | Distrator C"),
    (76197, "Item 76197 (H18, b=1,80)\nGab: E | Distrator C"),
    (141594, "Item 141594 (H05, b=2,32)\nGab: B | Distrator C"),
]
alts = ["A", "B", "C", "D", "E"]
x_a = np.arange(5)
for k, (cid, tit) in enumerate(destaques):
    ax_sub = fig.add_subplot(gs_r[k // 2, k % 2])
    gab = it_alt.filter((pl.col("CO_ITEM") == cid) & (pl.col("REDE") == "Estadual"))["TX_GABARITO"][0]
    for j, r in enumerate(["Estadual", "Federal", "Privada"]):
        row_r = it_alt.filter((pl.col("CO_ITEM") == cid) & (pl.col("REDE") == r)).row(0, named=True)
        ax_sub.bar(x_a + (j - 1) * 0.25, [row_r[f"PCT_{a}"] for a in alts], width=0.23,
                   color=CORES_REDE[r], label=r if k == 0 else None, alpha=0.88)
    ax_sub.axhline(20, ls=":", color=TEXT_BODY, lw=0.9)
    ax_sub.set_xticks(x_a, [f"{a}*" if a == gab else a for a in alts], fontsize=8.4)
    ax_sub.set_ylim(0, 62)
    ax_sub.set_title(tit, fontsize=8.8, pad=4)
    ax_sub.grid(axis="x", visible=False)
    sns.despine(ax=ax_sub, top=True, right=True)
    if k == 0:
        ax_sub.legend(loc="upper left", frameon=False, fontsize=7.8)
fig.suptitle("(b) Perfil A–E em 4 itens emblemáticos (* = gabarito)", x=0.73, y=1.01, fontsize=10.4, fontweight="bold")
salvar(fig, "fig09_distratores_fisica")
print("Todas as 9 figuras editoriais da apresentação foram geradas!")
