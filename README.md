# TCC Polars: Ensino de Física no ENEM 2024 e Indicadores Escolares do INEP

Este projeto utiliza **Polars** para processamento de alto desempenho na análise de dados educacionais brasileiros voltados ao **Ensino de Física**, cruzando os **Microdados do ENEM 2024** e os **Itens da Prova de Ciências da Natureza (Física, Química e Biologia)** com os **Indicadores Educacionais por Escola do Censo Escolar 2024 e INSE (INEP)**.

---

## 📁 Estrutura do Repositório

```text
├── data/
│   ├── raw/                                # Não versionado (2,2 GB) — ver seção de origem dos dados abaixo
│   └── processed/                          # Bases analíticas finais (~10,7 MB) prontas para análise
│       ├── base_escolas_2024.parquet                   # Base consolidada (22.999 escolas: Indicadores + ENEM)
│       ├── indicadores/
│       │   └── indicadores_ensino_medio_2024.parquet   # Base escolar consolidada (AFD, DSU, ATU, TDI, INSE)
│       └── enem/
│           ├── itens_cn_2024.parquet                   # Catálogo CN (Física/Quím/Bio + parâmetros TRI)
│           ├── enem_escolas_2024.parquet               # Desempenho por escola + Física/Quím/Bio
│           └── enem_itens_desempenho_2024.parquet      # Acertos e distratores (A–E) por item
├── src/
│   ├── 00_exploracao_brutos.ipynb          # Prévia das planilhas e CSVs brutos
│   ├── 01_ingestao_indicadores.ipynb       # Conversão Excel -> Parquet dos indicadores
│   ├── 02_consolidacao_indicadores.ipynb   # Seleção do Ensino Médio + INSE (sem variáveis estaduais artificiais)
│   ├── 03_catalogo_itens_cn.ipynb          # Classificação de Física/Quím/Bio via CO_ITEM (0 conflitos)
│   ├── 04_agregacao_enem_escolas.ipynb     # Agregação do ENEM por escola e por questão
│   ├── 05_inspecao_processados.ipynb       # Validação das bases, funil amostral e cruzamento Escola x ENEM
│   ├── 06_analise_exploratoria_redes.ipynb # Etapa 1: Perfil AFD/DSU, efeito-piso, dispersões INSE/AFD e correlações
│   ├── 07_regressao_multivariada_redes.ipynb # Etapa 2: Regressões MQO progressivas (com e sem INSE), VIF e forest plot
│   ├── 08_moderacao_inse_rede_publica.ipynb # Etapa 3: Moderação AFD x INSE (linear e INSE²) e sensibilidade
│   ├── 09_especificidade_fisica_itens.ipynb # Etapa 4: Falsificação entre áreas, TRI e análise de distratores A–E
│   ├── auditar_consistencia_tcc.py         # Auditoria automatizada CSV <-> LaTeX
│   └── gerar_figuras_cientificas.py        # Geração padronizada das 10 figuras científicas
├── results/
│   ├── figuras/                            # Gráficos em PDF vetorial e PNG (fig01 a fig09 + fig03b)
│   └── tabelas/                            # Tabelas estatísticas em CSV (tab00 a tab07)
├── PROCESSED_DATA_EXPLANATION.txt          # Documentação detalhada das colunas e chaves de junção
├── pyproject.toml
└── README.md
```

---

## 🌐 Origem dos Dados Brutos (INEP)

Os microdados brutos somam **2,2 GB** (ultrapassando o limite de 100 MB por arquivo do GitHub) e, por isso, não são versionados neste repositório. Todos os arquivos originais são públicos e podem ser baixados diretamente no portal do INEP:

- **Indicadores Educacionais (Censo Escolar 2024 — AFD, ATU, DSU, TDI — e INSE 2023/SAEB):**
  https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais
- **Microdados do ENEM 2024 (`RESULTADOS_2024.csv`, `ITENS_PROVA_2024.csv`, `PARTICIPANTES_2024.csv`):**
  https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/enem

---

## 📊 Bases Analíticas Processadas (`data/processed/`)

As quatro bases consolidadas em formato Apache Parquet já estão incluídas no repositório para reprodutibilidade imediata das análises:

| Base Parquet | Granularidade | O que contém? |
| :--- | :--- | :--- |
| **`indicadores/indicadores_ensino_medio_2024.parquet`** | Por Escola (`CO_ENTIDADE`) | Indicadores do Ensino Médio: `AFD` agregado da escola (Grupos 1 a 5), `ATU` (alunos/turma), `DSU` (% superior), `TDI` (distorção idade-série) e `INSE` (`MEDIA_INSE`, níveis 1 a 8, `TP_CAPITAL` — redes públicas). |
| **`enem/itens_cn_2024.parquet`** | Por Caderno e Posição (`CO_PROVA`, `CO_POSICAO`) | Os 45 itens de Ciências da Natureza classificados em **Física (17 itens)**, **Biologia (18 itens)** e **Química (10 itens)** propagados via `CO_ITEM` para todos os cadernos (`Azul`, `Amarela`, `Verde`, `Cinza`, etc.), com parâmetros TRI (`NU_PARAM_A`, `B`, `C`) e habilidade (`CO_HABILIDADE`). |
| **`enem/enem_escolas_2024.parquet`** | Por Escola (`CO_ESCOLA`) | Presença/abstenção no 1º e 2º dia, **média e percentual de acertos separados em Física, Química e Biologia**, e médias/medianas/desvios-padrão das notas TRI (`CN`, `MT`, `CH`, `LC`, `REDACAO` e `COMP1..5`). |
| **`enem/enem_itens_desempenho_2024.parquet`** | Por Questão × UF × Rede (`CO_ITEM`, `SG_UF_ESC`, `TP_DEPENDENCIA_ADM_ESC`) | Total de respostas, taxa de acerto e percentual de marcação de cada alternativa (`PCT_A` a `PCT_E`, branco e dupla marcação) para análise psicométrica e de distratores/concepções alternativas em Física. |

---

## 🚀 Como Executar

1. **Rodar as análises e regressões diretamente (recomendado):**
   Como os arquivos finais de `data/processed/` já estão no repositório, basta executar os notebooks **`05` → `06` → `07` → `08` → `09`** em `src/` para reproduzir todas as tabelas e figuras em `results/`.
2. **Rodar o pipeline completo do zero:**
   Após baixar os microdados e planilhas nos links do INEP acima e colocá-los em `data/raw/`, execute os notebooks **`01` → `02` → `03` → `04`** e, em seguida, **`05` → `06` → `07` → `08` → `09`**.
