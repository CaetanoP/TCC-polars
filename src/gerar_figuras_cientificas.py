import polars as pl
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
from pathlib import Path
import statsmodels.formula.api as smf

# Caminhos
ROOT_POLARS = Path("/Users/caetanofilho/Documents/TCC polars")
INDICADORES = ROOT_POLARS / "data" / "processed" / "indicadores"
ENEM = ROOT_POLARS / "data" / "processed" / "enem"
FIGURAS_POLARS = ROOT_POLARS / "results" / "figuras"
FIGURAS_LATEX = Path("/Users/caetanofilho/Documents/Modelo_de_TCC__Dissertação_e_Tese/04-figuras")

FIGURAS_POLARS.mkdir(parents=True, exist_ok=True)
FIGURAS_LATEX.mkdir(parents=True, exist_ok=True)


def configurar_estilo_cientifico():
    sns.set_theme(style="ticks", context="paper")
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": True,
        "font.size": 10.0,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.labelweight": "normal",
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.8,
        "legend.title_fontsize": 9.2,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": "#E0E0E0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.75,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.color": "#222222",
        "ytick.color": "#222222",
        "figure.dpi": 150,
        "savefig.dpi": 600,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


configurar_estilo_cientifico()

ORDEM_REDE = ["Federal", "Privada", "Municipal", "Estadual"]
CORES_REDE = {
    "Federal": "#0072B2",
    "Privada": "#009E73",
    "Municipal": "#E69F00",
    "Estadual": "#D55E00",
}
CORES_AFD = ["#1f78b4", "#a6cee3", "#d95f02", "#fdbe85", "#bdbdbd"]


def salvar(fig, nome_base):
    """Salva em PDF vetorial (para LaTeX) e PNG 600 DPI em results/ e 04-figuras/."""
    stem = Path(nome_base).stem
    for pasta in (FIGURAS_POLARS, FIGURAS_LATEX):
        fig.savefig(pasta / f"{stem}.pdf", format="pdf", dpi=600, bbox_inches="tight")
        fig.savefig(pasta / f"{stem}.png", format="png", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {stem}.pdf e {stem}.png gerados.")


def ajustar(formula, dados_df, cluster="CO_MUNICIPIO"):
    df = dados_df.to_pandas()
    grupos = df[cluster].astype("category").cat.codes.to_numpy()
    return smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": grupos})


def ic(m, t):
    c = m.conf_int().loc[t]
    return m.params[t], c[0], c[1]


# -------------------------------------------------------------------------
# BASE ANALÍTICA
# -------------------------------------------------------------------------
base = (
    pl.read_parquet(INDICADORES / "indicadores_ensino_medio_2024.parquet")
    .join(pl.read_parquet(ENEM / "enem_escolas_2024.parquet"), left_on="CO_ENTIDADE", right_on="CO_ESCOLA", how="inner")
    .filter(pl.col("IN_MIN_10_ALUNOS"))
)
print(f"Escolas analisadas: {base.height:,}")

# =========================================================================
# FIGURA 01: Composição AFD (EM Geral) e DSU por Rede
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
    "AFD_G4": "G4: Outra formação superior",
    "AFD_G5": "G5: Sem formação superior",
}
redes = perfil["NO_DEPENDENCIA"].to_list()

fig, ax = plt.subplots(figsize=(6.5, 3.2))
esq = np.zeros(perfil.height)
for (col, rot), cor in zip(grupos.items(), CORES_AFD):
    v = perfil[col].to_numpy()
    ax.barh(redes, v, left=esq, height=0.62, color=cor, label=rot, edgecolor="white", linewidth=0.8)
    for y, (x0, w) in enumerate(zip(esq, v)):
        if w >= 6.0:
            cor_txt = "white" if col in ("AFD_G1", "AFD_G3") else "#111111"
            peso_txt = "bold" if col in ("AFD_G1", "AFD_G3") else "normal"
            ax.text(x0 + w / 2, y, f"{w:.1f}%", ha="center", va="center",
                    fontsize=8.5, color=cor_txt, fontweight=peso_txt)
    esq += v
ax.scatter(perfil["DSU"], redes, marker="D", s=42, color="#111111", edgecolor="white", linewidth=0.7,
           zorder=5, label="DSU: Docentes com ensino superior (%)")
ax.set_xlim(0, 101)
ax.invert_yaxis()
ax.set_xlabel("Proporção média de docências do Ensino Médio por escola (%)")
ax.set_ylabel("Dependência administrativa")
ax.grid(axis="y", visible=False)
sns.despine(ax=ax, top=True, right=True)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.30), ncol=2, frameon=False, columnspacing=1.1, handletextpad=0.5)
salvar(fig, "fig01_composicao_afd_dsu_redes")

# =========================================================================
# FIGURA 02: Densidade (KDE) e Boxplot do Acerto em Física (Efeito-Piso)
# =========================================================================
fis = {r: base.filter(pl.col("NO_DEPENDENCIA") == r)["PCT_ACERTO_FISICA"].to_numpy() for r in ORDEM_REDE}

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.4, 4.5), sharex=True, gridspec_kw={"height_ratios": [2.3, 1.0], "hspace": 0.12})
for r, v in fis.items():
    sns.kdeplot(x=v, ax=ax1, color=CORES_REDE[r], fill=True, alpha=0.18, linewidth=1.6,
                label=f"{r} ($n = {len(v):,d}$)".replace(",", "."))
for ax in (ax1, ax2):
    ax.axvline(20, ls="--", color="#222222", lw=1.1, zorder=4)
ax1.annotate(
    "Acerto casual esperado\n(chute aleatório = 20%)",
    xy=(20, 0.088), xytext=(24.5, 0.094), ha="left", va="center", fontsize=8.2, color="#222222",
    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#DDDDDD", alpha=0.92),
    arrowprops=dict(arrowstyle="->", color="#333333", lw=0.8, connectionstyle="arc3,rad=0.12"),
)
ax1.set_ylabel("Densidade de probabilidade")
ax1.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")
ax1.text(0.015, 0.94, "(a)", transform=ax1.transAxes, fontweight="bold", fontsize=10, va="top")

bp = ax2.boxplot(list(fis.values()), orientation="horizontal", tick_labels=ORDEM_REDE,
                 patch_artist=True, showfliers=False, widths=0.55,
                 medianprops=dict(color="#111111", linewidth=1.4),
                 whiskerprops=dict(color="#333333", linewidth=0.9),
                 capprops=dict(color="#333333", linewidth=0.9),
                 boxprops=dict(edgecolor="#222222", linewidth=0.8))
for caixa, r in zip(bp["boxes"], ORDEM_REDE):
    caixa.set_facecolor(CORES_REDE[r])
    caixa.set_alpha(0.65)
ax2.invert_yaxis()
ax2.set_xlabel("Taxa média de acerto nos 16 itens de Física por escola (%)")
ax2.set_ylabel("Rede")
ax2.grid(axis="y", visible=False)
ax2.text(0.015, 0.88, "(b)", transform=ax2.transAxes, fontweight="bold", fontsize=10, va="top")
sns.despine(ax=ax1, top=True, right=True)
sns.despine(ax=ax2, top=True, right=True)
salvar(fig, "fig02_densidade_fisica_efeito_piso")

# =========================================================================
# FIGURA 03: Matriz de Correlação Bivariada (Pearson / Spearman)
# =========================================================================
VARS = {
    "PCT_ACERTO_FISICA": "Acerto Física",
    "AFD_MED_CAT_1": "AFD G1 (EM)",
    "AFD_MED_CAT_3": "AFD G3 (EM)",
    "DSU_MED_DOC_SUPERIOR": "DSU",
    "MEDIA_INSE": "INSE",
    "TDI_MED_TOTAL": "TDI",
    "ATU_MED_TOTAL": "ATU",
    "TX_ABSTENCAO_DIA2": "Abstenção D2",
}
cols = list(VARS)
M = np.eye(len(cols))
for i, a in enumerate(cols):
    for j, b in enumerate(cols):
        if i != j:
            metodo = "pearson" if i > j else "spearman"
            M[i, j] = base.select(a, b).drop_nulls().select(pl.corr(a, b, method=metodo)).item()

fig, ax = plt.subplots(figsize=(5.8, 4.8))
sns.heatmap(M, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, square=True,
            linewidths=0.6, linecolor="white",
            xticklabels=list(VARS.values()), yticklabels=list(VARS.values()), ax=ax,
            annot_kws={"size": 8.5},
            cbar_kws={"label": "Coeficiente de correlação ($r$ / $\\rho$)", "shrink": 0.82})
ax.set_xticklabels(ax.get_xticklabels(), rotation=35, ha="right")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
ax.text(0.5, 1.03, "Triângulo inferior: Pearson ($r$)  |  Triângulo superior: Spearman ($\\rho$)",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=9.0, style="italic", color="#333333")
salvar(fig, "fig03_matriz_correlacao_indicadores")

# =========================================================================
# FIGURA 03b: Dispersão Física x INSE (Públicas) vs Física x AFD G3
# =========================================================================
pub_disp = base.filter(pl.col("NO_DEPENDENCIA").is_in(["Estadual", "Federal", "Municipal"]) & pl.col("MEDIA_INSE").is_not_null())
priv_disp = base.filter((pl.col("NO_DEPENDENCIA") == "Privada") & pl.col("AFD_MED_CAT_3").is_not_null())
pub_afd = pub_disp.filter(pl.col("AFD_MED_CAT_3").is_not_null())

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(9.6, 3.3), sharey=True, gridspec_kw={"wspace": 0.14})
for r in ["Estadual", "Municipal", "Federal"]:
    sub = pub_disp.filter(pl.col("NO_DEPENDENCIA") == r)
    ax1.scatter(sub["MEDIA_INSE"], sub["PCT_ACERTO_FISICA"], s=6, alpha=0.28, color=CORES_REDE[r], edgecolors="none", label=r, rasterized=True)
_x_in = pub_disp["MEDIA_INSE"].to_numpy(); _y_in = pub_disp["PCT_ACERTO_FISICA"].to_numpy()
_bx, _bmu, _blo, _bhi = [], [], [], []
for _a in np.arange(3.25, 6.51, 0.25):  # médias por faixa de 0,25 de INSE com pelo menos 20 escolas
    _m = (_x_in >= _a) & (_x_in < _a + 0.25)
    if _m.sum() < 20:
        continue
    _s = _y_in[_m]; _se = _s.std(ddof=1) / np.sqrt(_m.sum())
    _bx.append(_x_in[_m].mean()); _bmu.append(_s.mean()); _blo.append(_s.mean() - 1.96 * _se); _bhi.append(_s.mean() + 1.96 * _se)
ax1.fill_between(_bx, _blo, _bhi, color="#111111", alpha=0.18, lw=0)
ax1.plot(_bx, _bmu, color="#111111", lw=1.8, marker="o", ms=2.6, label="Média por faixa de INSE (IC 95%)")
r_in = pub_disp.select(pl.corr("PCT_ACERTO_FISICA", "MEDIA_INSE")).item()
rho_in = pub_disp.select(pl.corr("PCT_ACERTO_FISICA", "MEDIA_INSE", method="spearman")).item()
ax1.text(0.04, 0.94, f"$r = {r_in:+.2f}$ | $\\rho = {rho_in:+.2f}$", transform=ax1.transAxes, va="top", fontsize=8.5,
         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))
ax1.set_title("(a) INSE (Redes Públicas)", fontsize=9.8)
ax1.set_xlabel("Média INSE da escola (SAEB)")
ax1.set_ylabel("Acerto em Física (%)")
ax1.legend(loc="upper left", bbox_to_anchor=(0.02, 0.85), frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5, markerscale=1.8)

for r in ["Estadual", "Municipal", "Federal"]:
    sub = pub_afd.filter(pl.col("NO_DEPENDENCIA") == r)
    ax2.scatter(sub["AFD_MED_CAT_3"], sub["PCT_ACERTO_FISICA"], s=6, alpha=0.25, color=CORES_REDE[r], edgecolors="none", rasterized=True)
xa = np.linspace(0, 100, 100)
c_pub = np.polyfit(pub_afd["AFD_MED_CAT_3"].to_numpy(), pub_afd["PCT_ACERTO_FISICA"].to_numpy(), 1)
ax2.plot(xa, np.polyval(c_pub, xa), color="#111111", lw=1.7)
r_pub_a = pub_afd.select(pl.corr("PCT_ACERTO_FISICA", "AFD_MED_CAT_3")).item()
ax2.text(0.04, 0.94, f"Públicas: $r = {r_pub_a:+.2f}$", transform=ax2.transAxes, va="top", fontsize=8.5,
         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))
ax2.set_title("(b) AFD G3 Geral (Públicas)", fontsize=9.8)
ax2.set_xlabel("AFD Grupo 3 geral do EM (%)")

ax3.scatter(priv_disp["AFD_MED_CAT_3"], priv_disp["PCT_ACERTO_FISICA"], s=6, alpha=0.25, color=CORES_REDE["Privada"], edgecolors="none", rasterized=True)
c_priv = np.polyfit(priv_disp["AFD_MED_CAT_3"].to_numpy(), priv_disp["PCT_ACERTO_FISICA"].to_numpy(), 1)
ax3.plot(xa, np.polyval(c_priv, xa), color="#111111", lw=1.7)
r_priv_a = priv_disp.select(pl.corr("PCT_ACERTO_FISICA", "AFD_MED_CAT_3")).item()
ax3.text(0.04, 0.94, f"Privada: $r = {r_priv_a:+.2f}$\n(sem INSE no SAEB)", transform=ax3.transAxes, va="top", fontsize=8.3,
         bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#CCCCCC", alpha=0.9))
ax3.set_title("(c) AFD G3 Geral (Privada)", fontsize=9.8)
ax3.set_xlabel("AFD Grupo 3 geral do EM (%)")

for ax in (ax1, ax2, ax3):
    ax.axhline(20, ls="--", color="#555555", lw=0.9)
    sns.despine(ax=ax, top=True, right=True)
salvar(fig, "fig03b_dispersao_fisica_inse_afd")

# =========================================================================
# FIGURA 04: Forest Plot dos Modelos OLS (Progressão INSE e Efeitos Padronizados)
# =========================================================================
REGRESSORES = ["AFD_MED_CAT_1", "AFD_MED_CAT_3", "TDI_MED_TOTAL", "ATU_MED_TOTAL", "DSU_MED_DOC_SUPERIOR",
               "TX_ABSTENCAO_DIA2", "NO_CATEGORIA", "NO_DEPENDENCIA", "SG_UF", "CO_MUNICIPIO"]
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
m3a_pub_seminse = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_10 + {REDE_F} + {CONTROLES}", dados_pub)
m3b_pub_inse = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_10 + MEDIA_INSE + {REDE_F} + {CONTROLES}", dados_pub)
m3c_pub_inse2 = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G3_10 + INSE_C + INSE_C2 + {REDE_F} + {CONTROLES}", dados_pub)
m3b_pub_g1 = ajustar(f"PCT_ACERTO_FISICA ~ AFD_G1_10 + MEDIA_INSE + {REDE_F} + {CONTROLES}", dados_pub)

fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.8, 3.6), gridspec_kw={"width_ratios": [1.08, 1.12], "wspace": 0.65})
traj = [
    ("M1: Bivariado (Todas)", ic(m1_biv, "AFD_G3_10"), "#D55E00", "o"),
    ("M2: Todas s/ INSE", ic(m2_todas, "AFD_G3_10"), "#D55E00", "o"),
    ("M3a: Públicas s/ INSE", ic(m3a_pub_seminse, "AFD_G3_10"), "#D55E00", "o"),
    ("M3b: Públicas + INSE", ic(m3b_pub_inse, "AFD_G3_10"), "#B22222", "s"),
    ("M3c: Públicas + INSE²", ic(m3c_pub_inse2, "AFD_G3_10"), "#B22222", "s"),
    ("M3b-E: Espelho G1 (+INSE)", ic(m3b_pub_g1, "AFD_G1_10"), "#0072B2", "D"),
]
for y, (rot, (c, lo, hi), cor, mk) in enumerate(traj):
    axa.errorbar(c, y, xerr=[[c - lo], [hi - c]], fmt=mk, color=cor, capsize=3, ms=5.0, lw=1.3)
    tx_x = c + 0.09 if abs(c) < 0.15 else c
    axa.text(tx_x, y - 0.20, f"{c:+.2f}", va="bottom", ha="center", fontsize=8.0, fontweight="bold", color=cor)
axa.axvline(0, color="#222222", lw=0.9, ls="--")
axa.set_yticks(range(len(traj)), [t[0] for t in traj])
axa.set_ylim(len(traj) - 0.45, -0.58)
axa.set_xlim(-1.42, 0.38)
axa.set_xlabel("$\\Delta$ Acerto em Física (p.p.)\npor $+10$ p.p. de AFD geral")
axa.set_title("(a) Sensibilidade do AFD à inclusão do INSE", fontsize=9.6, pad=10)
sns.despine(ax=axa, top=True, right=True)

nomes = {
    "MEDIA_INSE": "INSE escolar (SAEB)",
    "TDI_MED_TOTAL": "Distorção idade-série (TDI)",
    "TX_ABSTENCAO_DIA2": "Abstenção no 2º dia",
    "DSU_MED_DOC_SUPERIOR": "Docentes c/ superior (DSU)",
    "ATU_MED_TOTAL": "Alunos por turma (ATU)",
    "AFD_G3_10": "AFD G3 geral (EM)",
}
for y, (t, rot) in enumerate(nomes.items()):
    dp = dados_pub[t].std()
    c, lo, hi = (v * dp for v in ic(m3b_pub_inse, t))
    cor = "#0072B2" if t == "MEDIA_INSE" else ("#B22222" if t == "AFD_G3_10" else "#444444")
    axb.errorbar(c, y, xerr=[[c - lo], [hi - c]], fmt="s", color=cor, capsize=3, ms=5.0, lw=1.3)
    tx_x = c + 0.22 if 0 < c < 0.25 else (c - 0.24 if -0.25 < c < 0 else c)
    axb.text(tx_x, y - 0.20, f"{c:+.2f}", va="bottom", ha="center", fontsize=8.0,
             fontweight="bold" if t in ("MEDIA_INSE", "AFD_G3_10") else "normal", color=cor)
axb.axvline(0, color="#222222", lw=0.9, ls="--")
axb.set_yticks(range(len(nomes)), list(nomes.values()))
axb.set_ylim(len(nomes) - 0.45, -0.58)
axb.set_xlim(-1.35, 3.25)
axb.set_xlabel("$\\Delta$ Acerto em Física (p.p.)\npor $+1$ desvio-padrão (M3b)")
axb.set_title("(b) Efeitos padronizados (Redes Públicas)", fontsize=9.6, pad=10)
sns.despine(ax=axb, top=True, right=True)
salvar(fig, "fig04_forest_plot_ols_redes")

# =========================================================================
# FIGURA 05: Desempenho por Estrato do INSE e Perfil Docente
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
    "Alta adequação geral (G1 $\\geq 75\\%$)": ("#0072B2", "o", "-"),
    "Intermediária": ("#7F7F7F", "s", "--"),
    "Alta docência fora da área (G3 $\\geq 35\\%$)": ("#D55E00", "^", "-"),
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

fig, ax = plt.subplots(figsize=(6.5, 3.9))
for k, (perfil_nome, (cor, mk, ls)) in enumerate(PERFIS.items()):
    d = estratos.filter(pl.col("PERFIL") == perfil_nome).sort(
        pl.col("INSE_CLASSIFICACAO").replace_strict({n: i for i, n in enumerate(NIVEIS)})
    )
    x = np.array([NIVEIS.index(n) for n in d["INSE_CLASSIFICACAO"]]) + (k - 1) * 0.07
    ax.errorbar(x, d["MEDIA"], yerr=d["IC95"], fmt=f"{ls}{mk}", color=cor, capsize=3, label=perfil_nome, lw=1.6, ms=5.5, elinewidth=1.1)

ext = estratos.pivot(on="PERFIL", index="INSE_CLASSIFICACAO", values="MEDIA")
ext_ic = estratos.pivot(on="PERFIL", index="INSE_CLASSIFICACAO", values="IC95")
ext_n = estratos.pivot(on="PERFIL", index="INSE_CLASSIFICACAO", values="N")
for n in NIVEIS:
    linha = ext.filter(pl.col("INSE_CLASSIFICACAO") == n)
    linha_ic = ext_ic.filter(pl.col("INSE_CLASSIFICACAO") == n)
    linha_n = ext_n.filter(pl.col("INSE_CLASSIFICACAO") == n)
    if linha.height and linha[list(PERFIS)[0]][0] is not None and linha[list(PERFIS)[2]][0] is not None:
        gap = linha[list(PERFIS)[0]][0] - linha[list(PERFIS)[2]][0]
        topo = linha[list(PERFIS)[0]][0] + (linha_ic[list(PERFIS)[0]][0] or 0.0)
        nota_n = f" (n={int(linha_n[list(PERFIS)[2]][0])})" if n == "Nível VII" else ""
        ax.annotate(f"$\\Delta = {gap:+.1f}$ p.p.{nota_n}", (NIVEIS.index(n) - 0.07, topo + 0.65), ha="center", fontsize=7.8, color="#222222",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85))
ax.axhline(20, ls="--", color="#222222", lw=1.0)
ax.text(5.1, 20.4, "Acerto casual esperado (20%)", ha="right", fontsize=8.2, color="#222222")
ax.set_ylim(19.0, 47.5)
ax.set_xticks(range(len(NIVEIS)), NIVEIS)
ax.set_xlabel("Nível Socioeconômico da escola (INSE/SAEB — Redes Públicas)")
ax.set_ylabel("Taxa média de acerto em Física (%, IC 95%)")
ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC")
sns.despine(ax=ax, top=True, right=True)
salvar(fig, "fig05_fisica_estrato_inse_perfil_afd")

# =========================================================================
# FIGURA 06: Efeito Marginal Condicional (Linear vs INSE² e Estadual)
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


fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.8, 3.3), sharex=True, sharey=True, gridspec_kw={"wspace": 0.16})
me_l, lo_l, hi_l = efeito_marginal(m_lin, "AFD_G3_C", z_pub)
me_q, lo_q, hi_q = efeito_marginal(m_quad, "AFD_G3_C", z_pub)
ax_a.plot(grade, me_l, color="#999999", lw=1.4, ls="--", label="Linear ($\\hat{\\beta}_3 = -0{,}362$)")
ax_a.fill_between(grade, lo_l, hi_l, color="#999999", alpha=0.14)
ax_a.plot(grade, me_q, color="#D55E00", lw=1.9, label="Com INSE² ($\\hat{\\beta}_3 = -0{,}127$)")
ax_a.fill_between(grade, lo_q, hi_q, color="#D55E00", alpha=0.22)
ax_a.set_title("(a) Todas as públicas: Linear vs. INSE²", fontsize=9.4)
ax_a.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6)

me_e, lo_e, hi_e = efeito_marginal(m_est_q, "AFD_G3_C", z_est)
ax_b.plot(grade, me_e, color="#0072B2", lw=1.9, label="Apenas Estadual + INSE² ($\\hat{\\beta}_3 = -0{,}089$)")
ax_b.fill_between(grade, lo_e, hi_e, color="#0072B2", alpha=0.22)
ax_b.set_title("(b) Apenas Rede Estadual + INSE²", fontsize=9.4)
ax_b.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, fontsize=7.6)

for ax in (ax_a, ax_b):
    ax.axhline(0, color="#222222", lw=0.9, ls="--", zorder=2)
    ax.axvline(MEDIA_INSE, color="#666666", ls=":", lw=1.0, zorder=2)
    ax.set_xlabel("INSE médio da escola")
    ax2 = ax.twinx()
    ax2.hist(pub["MEDIA_INSE"].to_numpy(), bins=35, color="#888888", alpha=0.16, edgecolor="none")
    ax2.set_yticks([])
    ax2.set_ylim(0, ax2.get_ylim()[1] * 3.8)
    sns.despine(ax=ax, top=True, right=True)
    sns.despine(ax=ax2, top=True, right=True, left=True)
ax_a.set_ylabel("Efeito marginal do AFD G3 (p.p. / +10 p.p.)")
salvar(fig, "fig06_efeito_marginal_condicional_inse")

# =========================================================================
# FIGURA 07: Contraste Intraprova CN
# =========================================================================
DISC = {
    "PCT_ACERTO_FISICA": ("Física", "#D55E00", "o", "-"),
    "PCT_ACERTO_QUIMICA": ("Química", "#7570B3", "s", "--"),
    "PCT_ACERTO_BIOLOGIA": ("Biologia", "#009E73", "^", "-."),
}
por_rede = base.group_by("NO_DEPENDENCIA").agg([pl.col(c).mean() for c in DISC])
por_inse = base.filter(pl.col("INSE_CLASSIFICACAO").is_in(NIVEIS)).group_by("INSE_CLASSIFICACAO").agg([pl.col(c).mean() for c in DISC])

fig, (axa, axb) = plt.subplots(1, 2, figsize=(6.5, 3.4), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28})
x = np.arange(len(ORDEM_REDE))
for k, (c, (rot, cor, mk, ls)) in enumerate(DISC.items()):
    v = [por_rede.filter(pl.col("NO_DEPENDENCIA") == r)[c][0] for r in ORDEM_REDE]
    barras = axa.bar(x + (k - 1) * 0.27, v, width=0.25, color=cor, label=rot, edgecolor="white", linewidth=0.5)
    for bar, val in zip(barras, v):
        dy = 1.6 if k == 1 else 0.4
        axa.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{val:.1f}", ha="center", va="bottom", fontsize=6.6, color="#222222")
    w = [por_inse.filter(pl.col("INSE_CLASSIFICACAO") == n)[c][0] for n in NIVEIS]
    axb.plot(range(len(NIVEIS)), w, marker=mk, linestyle=ls, color=cor, label=rot, lw=1.6, ms=5.0)
for ax in (axa, axb):
    ax.axhline(20, ls="--", color="#222222", lw=0.9)
    sns.despine(ax=ax, top=True, right=True)
axa.set_ylabel("Taxa média de acerto (%)")
axa.set_ylim(0, 44)
axa.set_xticks(x, ORDEM_REDE)
axa.set_xlabel("Dependência administrativa")
axa.set_title("(a) Desempenho por rede", fontsize=9.8, pad=8)
axa.grid(axis="x", visible=False)
axa.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=8.0)
axb.set_ylabel("Taxa média de acerto (%)")
axb.set_ylim(19, 43)
axb.set_xticks(range(len(NIVEIS)), ["II", "III", "IV", "V", "VI", "VII"])
axb.set_xlabel("Estrato do INSE (Redes Públicas)")
axb.set_title("(b) Desempenho por nível do INSE", fontsize=9.8, pad=8)
salvar(fig, "fig07_contraste_intraprova_cn")

# =========================================================================
# FIGURA 08: 16 Itens de Física por Dificuldade TRI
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

fig, ax = plt.subplots(figsize=(6.5, 3.6))
x = np.arange(itens.height)
marcadores_rede = {"Privada": ("s", "-"), "Federal": ("o", "-"), "Estadual": ("^", "-")}
for r in ["Privada", "Federal", "Estadual"]:
    mk, ls = marcadores_rede[r]
    ax.plot(x, itens[r], marker=mk, linestyle=ls, color=CORES_REDE[r], label=r, lw=1.6, ms=4.8)
ax.fill_between(x, itens["Estadual"], itens["Federal"], color=CORES_REDE["Estadual"], alpha=0.10, label="Hiato Federal–Estadual")
ax.axhline(20, ls="--", color="#222222", lw=0.9)
ax.text(0.15, 21.0, "Acerto casual esperado (20%)", ha="left", fontsize=8.0, color="#222222")
meio = (itens["FAIXA"] == "Mais acessível").sum() - 0.5
ax.axvline(meio, color="#555555", ls=":", lw=1.1)
ax.set_ylim(7, 67)
ax.text(meio / 2, 63.2, "Faixa mais acessível ($b \\leq 1{,}28$)", ha="center", fontsize=8.5, fontweight="bold", color="#333333")
ax.text(meio + (itens.height - meio) / 2, 63.2, "Faixa mais difícil ($b > 1{,}28$)", ha="center", fontsize=8.5, fontweight="bold", color="#333333")
rotulos = [f"H{h}\n({b:.2f})" for h, b in zip(itens["CO_HABILIDADE"], itens["NU_PARAM_B"])]
ax.set_xticks(x, rotulos, fontsize=7.5)
ax.set_xlabel("Itens de Física ordenados pela dificuldade TRI — Habilidade e parâmetro $b$")
ax.set_ylabel("Taxa de acerto dos participantes (%)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), frameon=False, ncol=4, fontsize=8.4, columnspacing=1.1, handletextpad=0.5)
sns.despine(ax=ax, top=True, right=True)
salvar(fig, "fig08_itens_fisica_dificuldade_redes")

# =========================================================================
# FIGURA 09: Análise de Distratores (A–E) nos 16 Itens de Física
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
        "EST_TOP_DIST": top_d, "EST_TOP_DIST_PCT": float(top_pct),
        "DIST_SUPERA": bool(top_pct > row["PCT_OK"]),
    })
df_d = pl.DataFrame(linhas_dist)

fig = plt.figure(figsize=(8.6, 4.4))
gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.25], wspace=0.34)
ax_l = fig.add_subplot(gs[0, 0])
y = np.arange(df_d.height)
h_bar = 0.38
ax_l.barh(y - h_bar/2, df_d["EST_OK"], height=h_bar, color="#0072B2", label="Gabarito (Estadual)")
ax_l.barh(y + h_bar/2, df_d["EST_TOP_DIST_PCT"], height=h_bar, color="#D55E00", label="Principal distrator (Estadual)")
for idx, r in enumerate(df_d.iter_rows(named=True)):
    mark = "*" if r["DIST_SUPERA"] else ""
    ax_l.text(r["EST_TOP_DIST_PCT"] + 0.8, idx + h_bar/2, f"{r['EST_TOP_DIST']} ({r['EST_TOP_DIST_PCT']:.1f}%){mark}",
              va="center", fontsize=6.6, color="#8C2D04" if r["DIST_SUPERA"] else "#333333")
ax_l.axvline(20, ls="--", color="#222222", lw=0.9)
ax_l.set_yticks(y, [f"{r['CO_ITEM']} (H{r['CO_HABILIDADE']}, b={r['NU_PARAM_B']:.2f})" for r in df_d.iter_rows(named=True)], fontsize=7.0)
ax_l.invert_yaxis()
ax_l.set_xlim(0, 66)
ax_l.set_xlabel("Percentual de marcação na rede Estadual (%)")
ax_l.set_title("(a) Gabarito vs. principal distrator (16 itens)", fontsize=9.4, pad=22)
ax_l.legend(loc="upper center", bbox_to_anchor=(0.5, 1.075), ncol=2, frameon=False, fontsize=7.6)
ax_l.grid(axis="y", visible=False)
sns.despine(ax=ax_l, top=True, right=True)

gs_r = gs[0, 1].subgridspec(2, 2, hspace=0.45, wspace=0.28)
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
        vals = [row_r[f"PCT_{a}"] for a in alts]
        ax_sub.bar(x_a + (j - 1) * 0.25, vals, width=0.23, color=CORES_REDE[r], label=r if k == 0 else None, alpha=0.88)
    ax_sub.axhline(20, ls=":", color="#444444", lw=0.8)
    ax_sub.set_xticks(x_a, [f"{a}*" if a == gab else a for a in alts], fontsize=7.6)
    ax_sub.set_ylim(0, 62)
    ax_sub.set_title(tit, fontsize=7.8, pad=4)
    ax_sub.grid(axis="x", visible=False)
    sns.despine(ax=ax_sub, top=True, right=True)
    if k == 0:
        ax_sub.legend(loc="upper left", frameon=False, fontsize=6.8)
fig.suptitle("(b) Perfil de marcações (A–E) em itens com distrator dominante (* = gabarito)", x=0.73, y=1.01, fontsize=9.2, fontweight="bold")
salvar(fig, "fig09_distratores_fisica_redes")
print("Todas as 10 figuras científicas foram geradas com sucesso!")
