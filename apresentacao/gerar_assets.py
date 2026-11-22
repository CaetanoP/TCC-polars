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
    "Federal": "#1D4ED8",    # Azul
    "Privada": "#1B7A43",    # Verde
    "Municipal": "#D97706",  # Âmbar
    "Estadual": "#C84B25",   # Terracota
}

CORES_AFD = [
    "#1D4ED8",  # G1: Licenciatura na disciplina (Azul)
    "#93C5FD",  # G2: Bacharelado na disciplina
    "#C84B25",  # G3: Licenciatura em outra área (Terracota)
    "#FDBA74",  # G4: Outra formação superior
    "#CBD5E1",  # G5: Sem formação superior
]


def salvar(fig, nome):
    out = ASSETS_DIR / f"{nome}.png"
    fig.savefig(out, format="png", dpi=300, bbox_inches="tight", facecolor=BG_SLIDE)
    plt.close(fig)
    print(f"[OK] {out.name}")


# -------------------------------------------------------------------------
# CARREGAMENTO DA BASE ANALÍTICA (idêntico ao TCC)
# -------------------------------------------------------------------------
base = (
    pl.read_parquet(INDICADORES / "indicadores_ensino_medio_2024.parquet")
    .join(
        pl.read_parquet(ENEM / "enem_escolas_2024.parquet"),
        left_on="CO_ENTIDADE",
        right_on="CO_ESCOLA",
        how="inner",
    )
    .filter(pl.col("IN_MIN_10_ALUNOS"))
)
print(f"Escolas analisadas: {base.height:,}")

# =========================================================================
# FIGURA 01: Composição AFD e DSU por Rede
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
    "AFD_G1": "G1: Licenciado em Física",
    "AFD_G2": "G2: Bacharel em Física",
    "AFD_G3": "G3: Licenciado em outra área",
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
            ax.text(
                x0 + w / 2, y, f"{w:.1f}%".replace(".", ","),
                ha="center", va="center", fontsize=10.0, color=cor_txt, fontweight=peso_txt
            )
    esq += v

ax.scatter(
    perfil["DSU"], redes, marker="D", s=58, color=TEXT_DARK,
    edgecolor=BG_SLIDE, linewidth=1.0, zorder=5,
    label="DSU: Docentes c/ curso superior (%)"
)

ax.set_xlim(0, 102)
ax.invert_yaxis()
ax.set_xlabel("Proporção média de docentes do Ensino Médio por escola (%)")
ax.set_ylabel("")
ax.grid(axis="y", visible=False)
sns.despine(ax=ax, top=True, right=True)
ax.legend(
    loc="upper center", bbox_to_anchor=(0.48, 1.25),
    ncol=2, frameon=False, columnspacing=1.2, handletextpad=0.5
)
salvar(fig, "fig01_afd_dsu")

# =========================================================================
# FIGURA 02: Densidade (KDE) e Boxplot do Acerto em Física (Efeito-Piso)
# =========================================================================
fis = {r: base.filter(pl.col("NO_DEPENDENCIA") == r)["PCT_ACERTO_FISICA"].to_numpy() for r in ORDEM_REDE}

fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(7.6, 5.1), sharex=True,
    gridspec_kw={"height_ratios": [2.25, 1.05], "hspace": 0.24}
)

for r, v in fis.items():
    n_fmt = f"{len(v):,d}".replace(",", ".")
    sns.kdeplot(
        x=v, ax=ax1, color=CORES_REDE[r], fill=True, alpha=0.16,
        linewidth=2.0, label=f"{r} (n = {n_fmt})"
    )

for ax in (ax1, ax2):
    ax.axvline(20, ls="--", color=TEXT_DARK, lw=1.3, zorder=4)

ax1.annotate(
    "Piso do chute aleatório\n(20% = 3,2 de 16 questões)",
    xy=(20, 0.086),
    xytext=(29.0, 0.092),
    ha="left", va="center", fontsize=9.8, fontweight="bold", color=TEXT_DARK,
    bbox=dict(boxstyle="round,pad=0.3", facecolor=CARD_BG, edgecolor=GRID_COLOR, alpha=0.96),
    arrowprops=dict(arrowstyle="->", color=TEXT_DARK, lw=1.1, connectionstyle="arc3,rad=0.12")
)
ax1.set_ylim(0, 0.115)
ax1.set_xlim(6, 82)
ax1.yaxis.set_major_formatter(fmt_pt(2))
ax1.set_ylabel("Densidade de escolas")
ax1.legend(loc="upper right", frameon=True, facecolor=BG_SLIDE, framealpha=0.95, edgecolor=GRID_COLOR)
ax1.set_title("(a) Distribuição entre escolas", loc="left", fontsize=10.8, fontweight="bold", pad=6)

bp = ax2.boxplot(
    list(fis.values()), orientation="horizontal", tick_labels=ORDEM_REDE,
    patch_artist=True, showfliers=False, widths=0.58,
    medianprops=dict(color=TEXT_DARK, linewidth=1.8),
    whiskerprops=dict(color=TEXT_BODY, linewidth=1.1),
    capprops=dict(color=TEXT_BODY, linewidth=1.1),
    boxprops=dict(edgecolor=TEXT_DARK, linewidth=1.0)
)
for caixa, r in zip(bp["boxes"], ORDEM_REDE):
    caixa.set_facecolor(CORES_REDE[r])
    caixa.set_alpha(0.68)

ax2.invert_yaxis()
ax2.set_xlabel("Taxa média de acerto nos 16 itens válidos de Física por escola (%)")
ax2.set_ylabel("")
ax2.grid(axis="y", visible=False)
ax2.set_title("(b) Mediana e quartis por rede", loc="left", fontsize=10.8, fontweight="bold", pad=6)

sns.despine(ax=ax1, top=True, right=True)
sns.despine(ax=ax2, top=True, right=True)
salvar(fig, "fig02_efeito_piso")

# =========================================================================
# FIGURA 04: Forest Plot dos Modelos Econométricos OLS
# =========================================================================
def ajustar(formula, dados_df, cluster="CO_MUNICIPIO"):
    df = dados_df.to_pandas()
    grupos_c = df[cluster].astype("category").cat.codes.to_numpy()
    return smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": grupos_c})


REGRESSORES_07 = [
    "AFD_MED_CAT_1", "AFD_MED_CAT_3", "TDI_MED_TOTAL", "ATU_MED_TOTAL",
    "DSU_MED_DOC_SUPERIOR", "TX_ABSTENCAO_DIA2", "NO_CATEGORIA",
    "NO_DEPENDENCIA", "SG_UF", "CO_MUNICIPIO"
]
dados_07 = base.drop_nulls(REGRESSORES_07).with_columns(
    (pl.col("AFD_MED_CAT_3") / 10).alias("AFD_G3_10"),
    (pl.col("AFD_MED_CAT_1") / 10).alias("AFD_G1_10"),
)
REDE_F = 'C(NO_DEPENDENCIA, Treatment(reference="Estadual"))'
CONTROLES_07 = "TDI_MED_TOTAL + ATU_MED_TOTAL + DSU_MED_DOC_SUPERIOR + TX_ABSTENCAO_DIA2 + C(NO_CATEGORIA) + C(SG_UF)"

m1 = ajustar("PCT_ACERTO_FISICA ~ AFD_G3_10", dados_07)
m2 = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_10 + {REDE_F}", dados_07)
m3 = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_10 + {REDE_F} + {CONTROLES_07}", dados_07)
m3_g1 = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G1_10 + {REDE_F} + {CONTROLES_07}", dados_07)


def ic(m, t):
    c = m.conf_int().loc[t]
    return m.params[t], c[0], c[1]


fig, (axa, axb) = plt.subplots(
    1, 2, figsize=(8.2, 4.2),
    gridspec_kw={"width_ratios": [1.0, 1.1], "wspace": 0.88}
)

traj = [
    ("M1: Bivariado (G3)", ic(m1, "AFD_G3_10"), "#C84B25", "o"),
    ("M2: + Rede (G3)", ic(m2, "AFD_G3_10"), "#C84B25", "o"),
    ("M3: Completo (G3)", ic(m3, "AFD_G3_10"), "#C84B25", "o"),
    ("M3E: Espelho (G1)", ic(m3_g1, "AFD_G1_10"), "#1D4ED8", "D"),
]
for y, (rot, (c, lo, hi), cor, mk) in enumerate(traj):
    axa.errorbar(c, y, xerr=[[c - lo], [hi - c]], fmt=mk, color=cor, capsize=4, ms=7.0, lw=1.8)
    txt = f"{c:+.2f}".replace(".", ",")
    axa.text(c, y - 0.18, txt, va="bottom", ha="center", fontsize=10.0, fontweight="bold", color=cor)

axa.axvline(0, color=TEXT_DARK, lw=1.1, ls="--")
axa.set_yticks(range(len(traj)), [t[0] for t in traj])
axa.set_ylim(len(traj) - 0.45, -0.6)
axa.set_xlim(-1.45, 0.72)
axa.xaxis.set_major_formatter(fmt_pt(1))
axa.set_xlabel("Δ Acerto em Física (p.p.)\npor +10 p.p. de docentes")
axa.set_title("(a) Efeito marginal da AFD", fontsize=11.5, pad=12)
sns.despine(ax=axa, top=True, right=True)

nomes = {
    "AFD_G3_10": "AFD G3\n(fora da área)",
    "TDI_MED_TOTAL": "Distorção\nidade-série (TDI)",
    "ATU_MED_TOTAL": "Alunos por\nturma (ATU)",
    "DSU_MED_DOC_SUPERIOR": "Docentes c/\nsuperior (DSU)",
    "TX_ABSTENCAO_DIA2": "Abstenção\nno 2º dia",
}
for y, (t, rot) in enumerate(nomes.items()):
    dp = dados_07[t].std()
    c, lo, hi = (v * dp for v in ic(m3, t))
    cor = "#C84B25" if t == "AFD_G3_10" else "#4B5568"
    axb.errorbar(c, y, xerr=[[c - lo], [hi - c]], fmt="s", color=cor, capsize=4, ms=6.2, lw=1.7)
    txt = f"{c:+.2f}".replace(".", ",")
    axb.text(c, y - 0.19, txt, va="bottom", ha="center", fontsize=9.8,
             fontweight="bold" if t == "AFD_G3_10" else "semibold", color=cor)

axb.axvline(0, color=TEXT_DARK, lw=1.1, ls="--")
axb.set_yticks(range(len(nomes)), list(nomes.values()))
axb.set_ylim(len(nomes) - 0.45, -0.62)
axb.set_xlim(-1.35, 0.95)
axb.xaxis.set_major_formatter(fmt_pt(1))
axb.set_xlabel("Δ Acerto em Física (p.p.)\npor +1 desvio-padrão")
axb.set_title("(b) Efeitos padronizados (M3)", fontsize=11.5, pad=12)
sns.despine(ax=axb, top=True, right=True)

salvar(fig, "fig04_forest_ols")

# =========================================================================
# FIGURA 05: Acerto em Física por Estrato do INSE e Perfil de AFD
# =========================================================================
REGRESSORES_08 = [
    "AFD_MED_CAT_1", "AFD_MED_CAT_3", "MEDIA_INSE", "TDI_MED_TOTAL",
    "ATU_MED_TOTAL", "DSU_MED_DOC_SUPERIOR", "TX_ABSTENCAO_DIA2",
    "NO_CATEGORIA", "SG_UF", "CO_MUNICIPIO"
]
pub = (
    base.filter(pl.col("NO_DEPENDENCIA").is_in(["Estadual", "Federal", "Municipal"]))
    .drop_nulls(REGRESSORES_08)
    .with_columns(
        ((pl.col("AFD_MED_CAT_3") - pl.col("AFD_MED_CAT_3").mean()) / 10).alias("AFD_G3_C"),
        ((pl.col("AFD_MED_CAT_1") - pl.col("AFD_MED_CAT_1").mean()) / 10).alias("AFD_G1_C"),
        (pl.col("MEDIA_INSE") - pl.col("MEDIA_INSE").mean()).alias("INSE_C"),
    )
)
MEDIA_INSE = pub["MEDIA_INSE"].mean()

NIVEIS = ["Nível II", "Nível III", "Nível IV", "Nível V", "Nível VI", "Nível VII"]
PERFIS = {
    "Alta adequação (G1 ≥ 75%)": ("#1D4ED8", "o", "-"),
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
    .agg(
        pl.len().alias("N"),
        pl.col("PCT_ACERTO_FISICA").mean().alias("MEDIA"),
        pl.col("PCT_ACERTO_FISICA").std().alias("DP")
    )
    .with_columns((1.96 * pl.col("DP") / pl.col("N").sqrt()).alias("IC95"))
)

fig, ax = plt.subplots(figsize=(7.6, 4.6))
for k, (perfil_nome, (cor, mk, ls)) in enumerate(PERFIS.items()):
    d = estratos.filter(pl.col("PERFIL") == perfil_nome).sort(
        pl.col("INSE_CLASSIFICACAO").replace_strict({n: i for i, n in enumerate(NIVEIS)})
    )
    x = np.array([NIVEIS.index(n) for n in d["INSE_CLASSIFICACAO"]]) + (k - 1) * 0.08
    ax.errorbar(
        x, d["MEDIA"], yerr=d["IC95"], fmt=f"{ls}{mk}", color=cor,
        capsize=4, label=perfil_nome, lw=2.0, ms=6.5, elinewidth=1.4
    )

ext = estratos.pivot(on="PERFIL", index="INSE_CLASSIFICACAO", values="MEDIA")
ext_ic = estratos.pivot(on="PERFIL", index="INSE_CLASSIFICACAO", values="IC95")
for n in NIVEIS:
    linha = ext.filter(pl.col("INSE_CLASSIFICACAO") == n)
    linha_ic = ext_ic.filter(pl.col("INSE_CLASSIFICACAO") == n)
    if linha.height and linha[list(PERFIS)[0]][0] is not None and linha[list(PERFIS)[2]][0] is not None:
        gap = linha[list(PERFIS)[0]][0] - linha[list(PERFIS)[2]][0]
        topo = linha[list(PERFIS)[0]][0] + (linha_ic[list(PERFIS)[0]][0] or 0.0)
        cor_gap = "#1D4ED8" if gap >= 7.0 else TEXT_DARK
        peso_gap = "bold" if gap >= 7.0 or n == "Nível II" else "normal"
        gap_str = f"{gap:+.1f}".replace(".", ",")
        x_pos = NIVEIS.index(n) + (0.06 if n == "Nível II" else (-0.18 if n == "Nível VI" else -0.04))
        y_off = 1.0 if n != "Nível VI" else 1.25
        ax.annotate(
            f"Δ = {gap_str} p.p.",
            (x_pos, topo + y_off),
            ha="center", fontsize=9.2, color=cor_gap, fontweight=peso_gap,
            bbox=dict(boxstyle="round,pad=0.2", facecolor=BG_SLIDE, edgecolor="none", alpha=0.92)
        )

ax.axhline(20, ls="--", color=TEXT_DARK, lw=1.2)
ax.text(5.15, 20.5, "Piso do chute aleatório (20%)", ha="right", fontsize=9.2, color=TEXT_DARK, fontweight="semibold")
ax.set_ylim(18.5, 48.2)
ax.set_xlim(-0.4, 5.5)
ax.set_xticks(range(len(NIVEIS)), NIVEIS)
ax.set_xlabel("Nível Socioeconômico da escola (INSE/SAEB — Redes Públicas)")
ax.set_ylabel("Taxa média de acerto em Física (%, IC 95%)")
ax.legend(loc="upper left", frameon=True, facecolor=BG_SLIDE, framealpha=0.95, edgecolor=GRID_COLOR)
sns.despine(ax=ax, top=True, right=True)
salvar(fig, "fig05_inse_estratos")

# =========================================================================
# FIGURA 06: Efeito Marginal Condicional da AFD segundo o INSE
# =========================================================================
mod_g3 = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_C * INSE_C + {REDE_F} + {CONTROLES_07}", pub)
mod_g1 = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G1_C * INSE_C + {REDE_F} + {CONTROLES_07}", pub)

grade = np.linspace(pub["MEDIA_INSE"].quantile(0.01), pub["MEDIA_INSE"].quantile(0.99), 100)
z = grade - MEDIA_INSE


def efeito_marginal(m, afd):
    t = f"{afd}:INSE_C"
    V = m.cov_params()
    me = m.params[afd] + m.params[t] * z
    ep = np.sqrt(V.loc[afd, afd] + z ** 2 * V.loc[t, t] + 2 * z * V.loc[afd, t])
    return me, me - 1.96 * ep, me + 1.96 * ep


fig, eixos = plt.subplots(1, 2, figsize=(7.8, 4.1), sharex=True, gridspec_kw={"wspace": 0.28})
paineis_06 = [
    (mod_g3, "AFD_G3_C", "(a) Docência fora da área (G3)", "#C84B25"),
    (mod_g1, "AFD_G1_C", "(b) Formação específica (G1)", "#1D4ED8"),
]
for ax, (m, afd, titulo, cor) in zip(eixos, paineis_06):
    me, lo, hi = efeito_marginal(m, afd)
    ax.plot(grade, me, color=cor, lw=2.3, zorder=4)
    ax.fill_between(grade, lo, hi, color=cor, alpha=0.20, zorder=3)
    ax.axhline(0, color=TEXT_DARK, lw=1.1, ls="--", zorder=2)
    ax.axvline(MEDIA_INSE, color="#6B7280", ls=":", lw=1.2, zorder=2)

    b3 = m.params[afd + ":INSE_C"]
    pval = m.pvalues[afd + ":INSE_C"]
    exp = int(np.floor(np.log10(pval)))
    mant = pval / (10 ** exp)
    b3_txt = f"{b3:+.3f}".replace(".", ",").replace("-", "−")
    mant_txt = f"{mant:.2f}".replace(".", ",")
    ax.set_title(f"{titulo}\n$\\hat{{\\beta}}_3$ = {b3_txt} ($p$ = {mant_txt} × $10^{{{exp}}}$)", fontsize=10.8, pad=10)
    ax.set_xlabel("INSE médio da escola")
    ax.yaxis.set_major_formatter(fmt_pt(1))

    ax2 = ax.twinx()
    ax2.hist(pub["MEDIA_INSE"].to_numpy(), bins=35, color="#4B5568", alpha=0.14, edgecolor="none")
    ax2.set_yticks([])
    ax2.set_ylim(0, ax2.get_ylim()[1] * 3.8)
    sns.despine(ax=ax, top=True, right=True)
    sns.despine(ax=ax2, top=True, right=True, left=True)

eixos[0].set_ylabel("Efeito marginal sobre Física (p.p. / +10 p.p.)")
salvar(fig, "fig06_efeito_marginal_inse")

# =========================================================================
# FIGURA 07: Contraste Intraprova Ciências da Natureza (Física, Química, Biologia)
# =========================================================================
DISC = {
    "PCT_ACERTO_FISICA": ("Física", "#C84B25", "o", "-"),
    "PCT_ACERTO_QUIMICA": ("Química", "#6D28D9", "s", "--"),
    "PCT_ACERTO_BIOLOGIA": ("Biologia", "#1B7A43", "^", "-."),
}

por_rede = base.group_by("NO_DEPENDENCIA").agg([pl.col(c).mean() for c in DISC])
por_inse = (
    base.filter(pl.col("INSE_CLASSIFICACAO").is_in(NIVEIS))
    .group_by("INSE_CLASSIFICACAO")
    .agg([pl.col(c).mean() for c in DISC])
)

fig, (axa, axb) = plt.subplots(
    1, 2, figsize=(7.9, 4.2),
    gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28}
)
x = np.arange(len(ORDEM_REDE))
for k, (c, (rot, cor, mk, ls)) in enumerate(DISC.items()):
    v = [por_rede.filter(pl.col("NO_DEPENDENCIA") == r)[c][0] for r in ORDEM_REDE]
    barras = axa.bar(x + (k - 1) * 0.27, v, width=0.25, color=cor, label=rot, edgecolor=BG_SLIDE, linewidth=0.7)
    for bar, val in zip(barras, v):
        dy = 2.6 if k == 1 else 0.45
        axa.text(
            bar.get_x() + bar.get_width() / 2, val + dy,
            f"{val:.1f}".replace(".", ","),
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEXT_DARK
        )

    w = [por_inse.filter(pl.col("INSE_CLASSIFICACAO") == n)[c][0] for n in NIVEIS]
    axb.plot(
        range(len(NIVEIS)), w, marker=mk, linestyle=ls,
        color=cor, label=rot, lw=2.0, ms=5.8
    )

for ax in (axa, axb):
    ax.axhline(20, ls="--", color=TEXT_DARK, lw=1.1)
    sns.despine(ax=ax, top=True, right=True)

axa.set_ylabel("Taxa média de acerto (%)")
axa.set_ylim(0, 46)
axa.set_xticks(x, ORDEM_REDE)
axa.set_xlabel("Dependência administrativa")
axa.set_title("(a) Desempenho por rede", fontsize=11.2, pad=10)
axa.grid(axis="x", visible=False)
axa.legend(loc="upper right", frameon=True, facecolor=BG_SLIDE, framealpha=0.95, edgecolor=GRID_COLOR, fontsize=9.2)

axb.set_ylabel("Taxa média de acerto (%)")
axb.set_ylim(19, 43.5)
axb.set_xticks(range(len(NIVEIS)), ["II", "III", "IV", "V", "VI", "VII"])
axb.set_xlabel("Estrato do INSE (Redes Públicas)")
axb.set_title("(b) Desempenho por nível do INSE", fontsize=11.2, pad=10)

salvar(fig, "fig07_intraescola_cn")

# =========================================================================
# FIGURA 08: Acerto nos 16 Itens de Física por Rede e Dificuldade TRI
# =========================================================================
REDES_COD = {1: "Federal", 2: "Estadual", 3: "Municipal", 4: "Privada"}
itens = (
    pl.read_parquet(ENEM / "enem_itens_desempenho_2024.parquet")
    .filter((pl.col("IN_FISICA") == 1) & (pl.col("IN_ITEM_ABAN") == 0))
    .with_columns(pl.col("TP_DEPENDENCIA_ADM_ESC").replace_strict(REDES_COD).alias("REDE"))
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
marcadores_rede = {"Privada": ("s", "-"), "Federal": ("o", "-"), "Estadual": ("^", "-")}
for r in ["Privada", "Federal", "Estadual"]:
    mk, ls = marcadores_rede[r]
    ax.plot(x, itens[r], marker=mk, linestyle=ls, color=CORES_REDE[r], label=r, lw=2.0, ms=5.8)

ax.fill_between(
    x, itens["Estadual"], itens["Federal"],
    color=CORES_REDE["Estadual"], alpha=0.11, label="Hiato Federal–Estadual"
)
ax.axhline(20, ls="--", color=TEXT_DARK, lw=1.1)
ax.text(0.15, 21.4, "Chute aleatório (20%)", ha="left", fontsize=9.0, fontweight="bold", color=TEXT_DARK,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_SLIDE, edgecolor="none", alpha=0.88))

meio = (itens["FAIXA"] == "Mais acessível").sum() - 0.5
ax.axvline(meio, color="#4B5568", ls=":", lw=1.4)
ax.set_ylim(7, 68)
ax.text(meio / 2, 64.2, "Faixa acessível (b ≤ 1,28)", ha="center", fontsize=10.0, fontweight="bold", color=TEXT_DARK)
ax.text(meio + (itens.height - meio) / 2, 64.2, "Faixa difícil (b > 1,28)", ha="center", fontsize=10.0, fontweight="bold", color=TEXT_DARK)

rotulos = [f"H{h}\n({b:.2f})".replace(".", ",") for h, b in zip(itens["CO_HABILIDADE"], itens["NU_PARAM_B"])]
ax.set_xticks(x, rotulos, fontsize=8.4)
ax.set_xlabel("16 itens válidos de Física ordenados pela dificuldade TRI — Habilidade e parâmetro b")
ax.set_ylabel("Taxa de acerto dos participantes (%)")
ax.legend(
    loc="upper center", bbox_to_anchor=(0.5, 1.14),
    frameon=False, ncol=4, fontsize=9.8, columnspacing=1.2, handletextpad=0.5
)
sns.despine(ax=ax, top=True, right=True)

salvar(fig, "fig08_tri_itens")
print("Todas as 7 figuras editoriais foram geradas com sucesso!")
