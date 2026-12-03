"""Gera as visualizações comparativas entre os datasets.

Exemplos, a partir da raiz do projeto:

    python -m experiments.visualization.plot
    python -m experiments.visualization.plot --seeds 0-9
    python -m experiments.visualization.plot --datasets cifar100 inaturalist synthetic

Nunca roda um índice: só lê o que já está salvo em ``results/``. Dataset sem
runs aparece como um painel vazio ("aguardando execução"); quando você rodar,
basta executar este comando de novo.
Os arquivos vão para ``results/comparacao/``.
"""

import argparse
from pathlib import Path

from experiments.run import parse_seeds
from experiments.visualization.charts import all_charts
from experiments.visualization.collect import DatasetConfig, collect_all
from experiments.visualization.style import save_svg

# Datasets conhecidos. Para incluir um novo, basta adicionar uma linha aqui.
KNOWN: dict[str, DatasetConfig] = {
    "cifar100": DatasetConfig("cifar100", "CIFAR-100", (1.0, 10.0, 100.0)),
    "inaturalist": DatasetConfig("inaturalist", "iNaturalist", (None,)),
    "synthetic": DatasetConfig("synthetic", "Sintético", (1000.0,)),
}
DEFAULT = ("synthetic", "cifar100", "inaturalist")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", choices=sorted(KNOWN),
                        default=list(DEFAULT),
                        help="quais datasets aparecem, na ordem dos painéis")
    parser.add_argument("--seeds", default="0-9",
                        help="rodadas a procurar; as que faltarem são ignoradas")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    configs = [KNOWN[name] for name in args.datasets]
    datasets = collect_all(configs, parse_seeds(args.seeds), args.results_dir)

    for ds in datasets:
        found = sum(r is not None for r in ds.results.values())
        print(f"{ds.config.label}: {found}/{len(ds.results)} razões com dados")

    folder = args.results_dir / "comparacao"
    for name, svg in all_charts(datasets).items():
        print(save_svg(svg, folder, name))


if __name__ == "__main__":
    main()
