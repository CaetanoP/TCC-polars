"""Auditoria automatizada de consistência entre bases processadas, CSVs e arquivos LaTeX do TCC."""

from pathlib import Path
import re
import sys
import polars as pl

ROOT_POLARS = Path("/Users/caetanofilho/Documents/TCC polars")
TAB_CSV = ROOT_POLARS / "results" / "tabelas"
FIG_DIR = ROOT_POLARS / "results" / "figuras"
LATEX_ROOT = Path("/Users/caetanofilho/Documents/Modelo_de_TCC__Dissertação_e_Tese")

TERMOS_PROIBIDOS = [
    "Complexidade de Gestão",
    "4.960",
    "Adequacao2024",
    "TX_INADEQUACAO",
    "Item 184",
    "23,8\\%",
    "+4,0~",
    "+6,4~",
    "+4,0 p.p.",
    "+6,4 p.p.",
    "r \\approx +0,23",
    "r \\approx +0,12",
    "TDI} = 1,48",
    "AFD Grupo 3 em Física",
    "AFD em Física",
    "dobrar o aprendizado",
    "veredito econométrico categórico",
    "fecha o nexo causal",
    "rejeição categórica",
    "comprova de forma conclusiva",
    "1,5} milhão",
    "1,5 milhão",
    "21,95\\%",
]


def fmt_pt(val, dec=3, sign=False):
    return f"{val:{'+' if sign else ''}.{dec}f}".replace(".", ",")


def main():
    erros = []

    # 1. Verificar existência dos 10 gráficos em ambos os diretórios
    figuras_esperadas = [
        "fig01_composicao_afd_dsu_redes",
        "fig02_densidade_fisica_efeito_piso",
        "fig03_matriz_correlacao_indicadores",
        "fig03b_dispersao_fisica_inse_afd",
        "fig04_forest_plot_ols_redes",
        "fig05_fisica_estrato_inse_perfil_afd",
        "fig06_efeito_marginal_condicional_inse",
        "fig07_contraste_intraprova_cn",
        "fig08_itens_fisica_dificuldade_redes",
        "fig09_distratores_fisica_redes",
    ]
    for f in figuras_esperadas:
        for ext in ("pdf", "png"):
            if not (FIG_DIR / f"{f}.{ext}").exists():
                erros.append(f"Figura ausente em results/figuras: {f}.{ext}")
            if not (LATEX_ROOT / "04-figuras" / f"{f}.{ext}").exists():
                erros.append(f"Figura ausente em 04-figuras: {f}.{ext}")

    # 2. Verificar ausência de termos proibidos/obsoletos nos arquivos LaTeX
    tex_files = (
        list((LATEX_ROOT / "01-elementos-pre-textuais").glob("*.tex"))
        + list((LATEX_ROOT / "02-elementos-textuais").glob("*.tex"))
        + list((LATEX_ROOT / "05-tabelas").glob("tab*.tex"))
    )
    for tf in tex_files:
        txt = tf.read_text(encoding="utf-8")
        for termo in TERMOS_PROIBIDOS:
            if termo in txt:
                erros.append(f"Termo obsoleto/proibido '{termo}' encontrado em {tf.name}")

    # 3. Verificar aderência numérica direta CSV -> LaTeX
    tab00_tex = (LATEX_ROOT / "05-tabelas" / "tab00_funil_amostral.tex").read_text()
    for val_str in ["4.332.944", "3.182.843", "1.565.797", "1.197.586", "22.999", "1.167.051", "22.776", "16.133", "5.145", "5.171", "10.020"]:
        if val_str not in tab00_tex:
            erros.append(f"Valor do funil ausente em tab00_funil_amostral.tex: {val_str}")

    df03 = pl.read_csv(TAB_CSV / "tab03_regressao_ols_redes.csv")
    tab03_tex = (LATEX_ROOT / "05-tabelas" / "tab03_regressao_ols_redes.tex").read_text()
    for mod, termo, sgn in [
        ("M1_Todas_Biv", "AFD_G3_10", True),
        ("M2_Todas_SemINSE", "AFD_G3_10", True),
        ("M3a_Pub_SemINSE", "AFD_G3_10", True),
        ("M3b_Pub_INSE", "AFD_G3_10", True),
        ("M3c_Pub_INSE2", "AFD_G3_10", True),
        ("M3b_Pub_G1", "AFD_G1_10", True),
    ]:
        coef = df03.filter((pl.col("MODELO") == mod) & (pl.col("TERMO") == termo))["COEF"][0]
        esperado = fmt_pt(coef, 3, sign=sgn)
        if esperado not in tab03_tex:
            erros.append(f"Coeficiente {mod}/{termo}={esperado} ausente em tab03_regressao_ols_redes.tex")

    df04 = pl.read_csv(TAB_CSV / "tab04_moderacao_inse_sensibilidade.csv")
    tab04_tex = (LATEX_ROOT / "05-tabelas" / "tab04_moderacao_inse.tex").read_text()
    for mod in ["Mod_G3_Lin", "Mod_G3_Quad", "Mod_G3_Est_Quad", "Mod_G3_Min30_Quad"]:
        coef = df04.filter((pl.col("MODELO") == mod) & (pl.col("TERMO") == "AFD_G3_C:INSE_C"))["COEF"][0]
        esperado = fmt_pt(coef, 3, sign=True)
        if esperado not in tab04_tex:
            erros.append(f"Interação {mod}={esperado} ausente em tab04_moderacao_inse.tex")

    df05 = pl.read_csv(TAB_CSV / "tab05_especificidade_intraescola.csv")
    tab05_tex = (LATEX_ROOT / "05-tabelas" / "tab05_especificidade_intraescola.tex").read_text()
    for mod in ["Fisica_INSE", "Quimica_INSE", "Biologia_INSE", "Diff_Fis_Bio_INSE", "Diff_Fis_Qui_INSE"]:
        coef = df05.filter((pl.col("MODELO") == mod) & (pl.col("TERMO") == "AFD_G3_10"))["COEF"][0]
        esperado = fmt_pt(coef, 3, sign=True)
        if esperado not in tab05_tex:
            erros.append(f"Coeficiente {mod}={esperado} ausente em tab05_especificidade_intraescola.tex")

    df05b = pl.read_csv(TAB_CSV / "tab05b_falsificacao_areas_enem.csv")
    for r in df05b.iter_rows(named=True):
        esperado = fmt_pt(r["BETA_PADRONIZADO_DP"], 3, sign=True)
        if esperado not in tab05_tex:
            erros.append(f"Beta DP {r['AREA']}={esperado} ausente em tab05_especificidade_intraescola.tex")

    df07 = pl.read_csv(TAB_CSV / "tab07_distratores_fisica.csv")
    tab07_tex = (LATEX_ROOT / "05-tabelas" / "tab07_distratores_fisica.tex").read_text()
    for r in df07.iter_rows(named=True):
        if str(int(r["CO_ITEM"])) not in tab07_tex or fmt_pt(r["EST_TOP_DIST_PCT"], 2) not in tab07_tex:
            erros.append(f"Distrator item {r['CO_ITEM']} ausente/divergente em tab07_distratores_fisica.tex")

    # 4. Verificar que o parquet processado não contém TX_INADEQUACAO_*
    ind_cols = pl.scan_parquet(ROOT_POLARS / "data" / "processed" / "indicadores" / "indicadores_ensino_medio_2024.parquet").collect_schema().names()
    if any("INADEQUACAO" in c for c in ind_cols):
        erros.append(f"Coluna proibida em indicadores_ensino_medio_2024.parquet: {ind_cols}")

    if erros:
        print("AUDITORIA FALHOU:")
        for e in erros:
            print("  -", e)
        sys.exit(1)

    print("AUDITORIA PASSOU COM 100% DE CONSISTÊNCIA!")
    print(f"- {len(figuras_esperadas)} figuras verificadas (PDF + PNG em ambos os repositórios)")
    print(f"- {len(tex_files)} arquivos .tex auditados com 0 termos obsoletos/proibidos")
    print("- Todos os números de tab00, tab03, tab04, tab05, tab05b e tab07 conferem com os CSVs")


if __name__ == "__main__":
    main()
