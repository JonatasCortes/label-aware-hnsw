# HNSW com rótulos

Este projeto testa uma ideia simples: **dá para melhorar um tipo de busca muito usado em IA se ela souber de qual categoria cada item faz parte?**

> **Situação:** os três testes (sintético, CIFAR-100 e iNaturalist) foram executados, com 10 rodadas cada.

## Em uma frase

Comparamos o método clássico de busca (HNSW) com uma versão nova, que garante que **toda categoria, inclusive as raras, tenha representantes nos "andares de cima" do índice**, e medimos se as categorias raras passam a ser encontradas com mais precisão.

## Resposta curta

Depende da base, e as diferenças de acerto são pequenas:

- **Sintético:** as categorias raras ganharam um pouco (+0,40 ponto %), e as demais perderam um pouco.
- **CIFAR-100 (1:100):** não detectamos diferença no acerto.
- **iNaturalist:** a versão nova foi pior em todos os grupos (−0,32 ponto % nas raras) e precisou de 7,2% mais trabalho por busca para chegar a 95% de acerto.

## Entendendo o problema

**Busca por semelhança.** Quando você procura "fotos parecidas com esta", o computador transforma cada foto em uma lista de números (o *embedding*). Fotos parecidas viram listas parecidas. Buscar é achar as listas mais próximas da sua.

**Por que um índice.** Comparar com milhões de itens, um por um, é lento demais. O HNSW organiza os itens como um prédio de vários andares: nos andares de cima há poucos itens, espalhados, que funcionam como atalhos. A busca começa lá em cima, vai se aproximando do alvo e só no térreo olha os detalhes.

**Qual é o problema?** No HNSW clássico, quem sobe para os andares de cima é decidido por sorteio, sem olhar a categoria. Em bases onde algumas categorias têm milhares de itens e outras só alguns (*cauda longa*), uma categoria rara pode ficar sem nenhum representante lá em cima. A busca então chegaria ao térreo longe da região dela e poderia perder vizinhos verdadeiros.

**A ideia nova.** Em vez do sorteio, uma regra fixa: o andar mais alto tem exatamente um item de cada categoria, e as categorias que crescem ganham mais representantes nos andares intermediários. Todo o resto (como a busca anda, como as conexões são escolhidas) é o mesmo código nas duas versões. Assim, qualquer diferença vem só dessa regra.

**Hipótese:** dar representantes a todas as categorias melhora a busca nas categorias raras com o mesmo esforço, sem piorar as demais nem encarecer muito a busca ou a construção do índice.

## Palavras que aparecem nos resultados

- **Acerto (recall):** dos 10 vizinhos mais próximos de verdade, quantos a busca encontrou. 0,95 significa 9,5 de 10 em média.
- **Ponto %:** diferença em pontos percentuais. Passar de 90% para 91% é +1 ponto %.
- **Esforço (custo):** quantas comparações entre itens a busca faz por consulta. Não depende da velocidade do computador.
- **Mesmo esforço:** comparar os dois métodos no mesmo gasto. Comparar na mesma configuração seria injusto, porque cada método gasta um valor diferente.
- **Rodada (seed):** uma repetição do experimento. Repetir várias vezes mostra se o resultado é consistente ou acaso.
- **Margem de erro (95%):** a faixa onde a média verdadeira provavelmente está. Se ela cruza o zero, não dá para afirmar que existe diferença.
- **Teste estatístico (p):** chance de aparecer uma diferença pelo menos desse tamanho se os dois métodos fossem equivalentes. Quanto menor, mais difícil explicar o resultado por sorte. Um p pequeno não quer dizer que a diferença é grande.
- **Raras, intermediárias e frequentes:** as categorias são ordenadas pelo tamanho e divididas em três grupos. A consulta pertence ao grupo da sua categoria.
- **Desbalanceamento 1:100:** a maior categoria tem 100 vezes mais itens que a menor.

## Como o experimento foi feito

- **Dados:**
  - *Sintético:* pontos gerados artificialmente em 100 categorias (distribuições gaussianas), proporção 1:1000.
  - *CIFAR-100:* imagens transformadas em 384 números pelo modelo DINOv2-small, com cortes nas proporções 1:1, 1:10 e 1:100.
  - *iNaturalist 2018:* imagens de 8.142 espécies, transformadas pelo mesmo modelo, com o desbalanceamento natural da base.
- **Índice:** 16 conexões por item, 200 candidatos na construção.
- **Consultas:** busca dos 10 vizinhos mais próximos, em seis níveis de esforço (de 10 a 320 candidatos). Cada nível gera um ponto da curva acerto × esforço.
- **Gabarito:** os vizinhos verdadeiros são calculados por força bruta, uma vez só, e usados pelos dois métodos.
- **Justiça:** os dois métodos recebem os mesmos dados na mesma ordem.
- **Resultado por rodada:** diferença média de acerto na faixa de esforço que as duas curvas cobrem. O teste estatístico (Wilcoxon) compara as rodadas em pares.

## Resultados

Os gráficos são gerados por `python -m experiments.visualization.plot`. Cada um responde a uma pergunta e mostra as três bases lado a lado. Abra os arquivos `.svg` no navegador para ver os detalhes ao passar o mouse.

Nos gráficos 1, 2 e 4, cada base aparece na sua proporção mais desbalanceada: sintético 1:1000, CIFAR-100 1:100 e iNaturalist natural.

### 1. A versão nova ajuda as classes raras?

![Ajuda as raras](results/comparacao/1_ajuda_as_raras.svg)

Acima de zero, a versão nova achou mais vizinhos corretos nas classes raras. Abaixo de zero, achou menos.

### 2. Quanto isso custa?

![Quanto custa](results/comparacao/2_quanto_custa.svg)

Trabalho a mais (ou a menos) da versão nova para buscar e para construir o índice.

### 3. O ganho muda quando o desbalanceamento cresce?

![Efeito do desbalanceamento](results/comparacao/3_efeito_do_desbalanceamento.svg)

Só o CIFAR-100 tem mais de uma proporção. O sintético e o iNaturalist mostram um grupo de pontos cada.

### 4. Havia o que melhorar?

![Havia o que melhorar](results/comparacao/4_havia_o_que_melhorar.svg)

Quanto as classes raras ficam atrás das frequentes com a busca mais barata.

### 5. Resumo dos números

![Resumo dos números](results/comparacao/5_resumo_dos_numeros.svg)

### As três bases lado a lado

| | Sintético (1:1000) | CIFAR-100 (1:100) | iNaturalist (natural) |
|---|---|---|---|
| Itens no índice | 26.694 | 10.899 | 437.513 |
| Acerto a mais nas raras (ponto %) | +0,40 | −0,03 | −0,32 |
| Rodadas a favor, nas raras | 10 de 10 | 4 de 10 | 0 de 10 |
| p, nas raras | 0,002 | 0,193 | 0,002 |
| Acerto a mais nas intermediárias (ponto %) | −0,13 | 0,00 | −0,25 |
| Acerto a mais nas frequentes (ponto %) | −0,07 | −0,01 | −0,30 |
| Acerto a mais em todas as consultas (ponto %) | −0,07 | −0,01 | −0,29 |
| Trabalho de busca para 95% de acerto, todas | +0,0% | +0,3% | +7,2% |
| Trabalho de busca para 95% de acerto, raras | −0,6% | +0,9% | +7,2% |
| Trabalho de construção | −0,3% | −0,9% | +1,1% |
| Raras atrás das frequentes, HNSW clássico (ponto %)* | 19,9 | 5,4 | 1,0 |
| Raras atrás das frequentes, versão nova (ponto %)* | 19,2 | 5,5 | 1,0 |

\* Com o menor esforço testado (10 candidatos).

### CIFAR-100 em cada proporção

| | 1:1 | 1:10 | 1:100 |
|---|---|---|---|
| Acerto a mais em todas as consultas (ponto %) | +0,11 (p = 0,002) | +0,03 (p = 0,037) | −0,01 (p = 0,275) |
| Acerto a mais nas raras (ponto %) | — | +0,03 (p = 0,131) | −0,03 (p = 0,193) |
| Trabalho de busca para 95% de acerto, todas | −1,8% | −0,6% | +0,3% |
| Trabalho de construção | −1,6% | −1,3% | −0,9% |

Em 1:1 todas as categorias têm o mesmo tamanho, então não há categorias raras.

### Sintético em cada proporção

![Sintético por desbalanceamento](results/comparacao/6_sintetico_por_desbalanceamento.svg)

À esquerda, o acerto a mais de cada faixa de classes em cada proporção. À direita, quanto as classes raras ficam atrás das frequentes. Proporções ainda não rodadas aparecem como "sem dados".

| | 1:1 | 1:10 | 1:100 | 1:1000 |
|---|---|---|---|---|
| Itens no índice | ⏳ | ⏳ | ⏳ | ⏳ |
| Acerto a mais nas raras (ponto %) | — | ⏳ | ⏳ | ⏳ |
| Acerto a mais nas intermediárias (ponto %) | — | ⏳ | ⏳ | ⏳ |
| Acerto a mais nas frequentes (ponto %) | — | ⏳ | ⏳ | ⏳ |
| Acerto a mais em todas as consultas (ponto %) | ⏳ | ⏳ | ⏳ | ⏳ |
| Rodadas a favor, nas raras | — | ⏳ | ⏳ | ⏳ |
| p, nas raras | — | ⏳ | ⏳ | ⏳ |
| p, em todas as consultas | ⏳ | ⏳ | ⏳ | ⏳ |
| Trabalho de busca para 95% de acerto, todas | ⏳ | ⏳ | ⏳ | ⏳ |
| Trabalho de busca para 95% de acerto, raras | — | ⏳ | ⏳ | ⏳ |
| Trabalho de construção | ⏳ | ⏳ | ⏳ | ⏳ |
| Raras atrás das frequentes, HNSW clássico (ponto %)* | — | ⏳ | ⏳ | ⏳ |
| Raras atrás das frequentes, versão nova (ponto %)* | — | ⏳ | ⏳ | ⏳ |

\* Com o menor esforço testado (10 candidatos).

Em 1:1 todas as categorias têm o mesmo tamanho, então não há categorias raras e só o acerto geral é comparado.

### O que os números mostram

**Sintético.** É a única base em que as raras ganharam de forma consistente. O ganho é maior com pouco esforço (até +1,1 ponto %, de 65,5% para 66,6% de acerto) e praticamente some quando o esforço aumenta. Ele vem acompanhado de pequenas perdas nos outros grupos.

**CIFAR-100.** A pequena vantagem da versão nova aparece na base equilibrada e diminui conforme o desbalanceamento cresce, o contrário do que a hipótese previa. Em 1:100 não detectamos diferença.

**iNaturalist.** A versão nova perdeu nas 10 rodadas, em todos os grupos. A diferença é maior com pouco esforço (nas raras, de 87,0% para 86,1%) e quase desaparece com esforço alto.

**No conjunto,** os resultados não sustentam a hipótese de forma geral. A construção do índice custa quase o mesmo nas duas versões. O ganho nas raras apareceu na base em que elas estavam mais atrás das frequentes (sintético), mas três bases são pouco para afirmar que essa é a causa.

Tabelas completas:

- [Sintético 1:1000](results/synthetic/default/report_ratio_1000.md)
- CIFAR-100: [1:1](results/cifar100/default/report_ratio_1.md), [1:10](results/cifar100/default/report_ratio_10.md), [1:100](results/cifar100/default/report_ratio_100.md)
- [iNaturalist](results/inaturalist/default/report_ratio_natural.md)

## Sobre o iNaturalist

São 8.142 espécies, com tamanhos naturalmente muito desiguais. Para evitar baixar as imagens, extraímos os números de cada uma a partir do arquivo oficial de 127,9 GB e descartamos a imagem, guardando só os números (menos de 1 GB).

Diferença em relação ao protocolo oficial: não baixamos as anotações de validação. Separamos 3 imagens por espécie como consultas, com sorteio fixo (mesmo tamanho do oficial, imagens diferentes). Como a base já é desbalanceada naturalmente, não aplicamos corte artificial.

## Limitações

- Medimos o acerto em achar vizinhos próximos, não a acurácia de classificar imagens.
- No sintético, o grupo das raras tem poucas consultas: cerca de 35 por rodada, de um total de 2.949.
- O DINOv2 pode separar bem as categorias, o que deixaria pouco espaço para melhorar. No CIFAR-100 e no iNaturalist as raras já ficam perto das frequentes.
- A cauda longa do CIFAR-100 é artificial (corte de imagens). A do iNaturalist é natural.
- "Rara" é relativo: são o terço de menores categorias de cada base. No CIFAR-100 com proporção 1:10, as raras ainda têm pelo menos 50 imagens.
- No CIFAR-100, as consultas são as mesmas em todas as rodadas. O que varia é quais categorias ficam raras e a ordem de inserção.
- Fizemos vários testes estatísticos sem correção para comparações múltiplas. Valores de p próximos de 0,05 pedem cautela.
- O código é Python puro. O esforço em comparações é a medida confiável; tempos em segundos não são comparáveis com bibliotecas otimizadas, e as contagens absolutas são maiores que em bibliotecas como a hnswlib.
- Com a mesma configuração, a versão nova dá cerca de 1,5 a 2 passos a menos por consulta. É uma observação, ainda sem explicação.

## Como reproduzir

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-embeddings.txt   # só para extrair embeddings
pytest

python -m experiments.run synthetic --ratio 1000 --seeds 0-9

python -m experiments.cifar100.extract                          # uma vez
python -m experiments.run cifar100 --ratio 1 10 100 --seeds 0-9

python -m experiments.inaturalist.build_npz                     # após extrair os embeddings
python -m experiments.run inaturalist --seeds 0-9

python -m experiments.visualization.plot                        # gera os 5 gráficos
```

Resultados brutos ficam em `results/<experimento>/<variante>/raw` e os gráficos em `results/comparacao/`. Use `--force` para repetir execuções salvas e `--set chave=valor` para mudar parâmetros (cada conjunto ganha sua própria pasta).