# HNSW com rótulos

Este projeto testa uma ideia simples: **dá para melhorar um tipo de busca muito usado em IA se ela souber de qual categoria cada item faz parte?**

É um trabalho de curso. O resultado pode ser "não ajuda", e tudo bem: o objetivo é uma comparação justa e que qualquer um consiga repetir.

> **Situação:** o teste sintético e o CIFAR-100 (proporção 1:100) estão prontos. Itens marcados com ⏳ esperam execuções que ainda não terminaram.

## Em uma frase

Comparamos o método clássico de busca (HNSW) com uma versão nova, que garante que **toda categoria, inclusive as raras, tenha representantes nos "andares de cima" do índice**, e medimos se as categorias raras passam a ser encontradas com mais precisão.

## Entendendo o problema (sem pressupor nada)

**Busca por semelhança.** Quando você procura "fotos parecidas com esta", o computador transforma cada foto em uma lista de números (o *embedding*). Fotos parecidas viram listas parecidas. Buscar é achar as listas mais próximas da sua.

**Por que um índice.** Comparar com milhões de itens, um por um, é lento demais. O HNSW organiza os itens como um prédio de vários andares: nos andares de cima há poucos itens, espalhados, que funcionam como atalhos. A busca começa lá em cima, vai se aproximando do alvo e só no térreo olha os detalhes.

**Qual é o problema?** No HNSW clássico, quem sobe para os andares de cima é decidido por sorteio, sem olhar a categoria. Em bases onde algumas categorias têm milhares de itens e outras só alguns (*cauda longa*), uma categoria rara pode ficar sem nenhum representante lá em cima. A busca então chegaria ao térreo longe da região dela e poderia perder vizinhos verdadeiros.

**A ideia nova.** Em vez do sorteio, uma regra fixa: o andar mais alto tem exatamente um item de cada categoria, e as categorias que crescem ganham mais representantes nos andares intermediários. Todo o resto (como a busca anda, como as conexões são escolhidas) é o mesmo código nas duas versões. Assim, qualquer diferença vem só dessa regra.

## A hipótese e como decidimos se ela vale

**Hipótese:** dar representantes a todas as categorias melhora a busca nas categorias raras **gastando o mesmo esforço**, sem piorar as frequentes e sem encarecer muito a busca nem a construção do índice.

Os critérios foram definidos **antes** de olhar os resultados:

| O que medimos | Atingido | Não atingido |
|---|---|---|
| Acerto nas categorias raras, com o mesmo esforço | pelo menos +3 pontos % | menos de +1 ponto % (no meio: inconclusivo) |
| Acerto geral | no máximo 1 ponto % abaixo do clássico | mais de 2 pontos % abaixo |
| Esforço de busca para chegar ao mesmo acerto | no máximo +10% | mais de +25% |
| Esforço para construir o índice | no máximo +20% | acima disso |
| Ganho com mais desbalanceamento | não diminui | some nos casos mais desbalanceados |
| Não ser sorte | teste estatístico com p < 0,05 (exige 6 rodadas ou mais) | diferença dentro do ruído |
| Base equilibrada | perda menor que 1 ponto % | perda maior |

## Palavras que aparecem nos resultados

- **Acerto (recall):** dos 10 vizinhos mais próximos de verdade, quantos a busca encontrou. 0,95 significa 9,5 de 10 em média.
- **Ponto %:** diferença em pontos percentuais. Passar de 90% para 91% é +1 ponto %.
- **Esforço (custo):** quantas comparações entre itens a busca faz por consulta. Não depende da velocidade do computador, então vale em qualquer máquina.
- **Mesmo esforço:** comparar os dois métodos no mesmo gasto. Comparar na mesma configuração seria injusto, porque cada método gasta um valor diferente.
- **Rodada (seed):** uma repetição do experimento com outra ordem de inserção e outras categorias raras. Repetir várias vezes mostra se o resultado é consistente ou acaso.
- **Margem de erro (95%):** a faixa onde a verdadeira média provavelmente está. Se ela cruza o zero, não dá para afirmar que existe ganho.
- **Teste estatístico (p):** probabilidade de ver uma diferença assim por pura sorte. Abaixo de 0,05, consideramos que não foi sorte.
- **Raras, intermediárias e frequentes:** as categorias são ordenadas pelo tamanho e divididas em três grupos iguais. A consulta pertence ao grupo da sua categoria.
- **Desbalanceamento 1:100:** a maior categoria tem 100 vezes mais itens que a menor.

## Como o experimento foi feito

- **Dados:** os itens são imagens transformadas em números pelo modelo DINOv2-small (384 números por imagem). O índice nunca vê as imagens.
- **Índice:** 16 conexões por item, 200 candidatos na construção.
- **Consultas:** busca dos 10 vizinhos mais próximos, em seis níveis de esforço (de 10 a 320 candidatos). Cada nível gera um ponto da curva acerto × esforço.
- **Gabarito:** os vizinhos verdadeiros são calculados por força bruta, uma vez só, e usados pelos dois métodos.
- **Justiça:** os dois métodos recebem os mesmos dados na mesma ordem.
- **Resultado por rodada:** diferença média de acerto na faixa de esforço que as duas curvas cobrem. O teste estatístico compara as rodadas em pares.

## Resultados

Os gráficos abaixo são gerados por `python -m experiments.visualization.plot`. Cada um responde a uma pergunta e todos têm um painel por base de dados. Painéis tracejados com "aguardando execução" são bases ainda não rodadas. Abra os arquivos `.svg` no navegador para ver os detalhes ao passar o mouse.

### 1. A versão nova ajuda as classes raras?

![Ajuda as raras](results/comparacao/1_ajuda_as_raras.svg)

Quanto mais acima da linha de meta (+3), melhor. Se a barra vertical cruza o zero, não dá para afirmar que há ganho.

### 2. Quanto isso custa?

![Quanto custa](results/comparacao/2_quanto_custa.svg)

Trabalho extra da versão nova na busca e na construção, com os limites fixados antes.

### 3. O ganho cresce quando o desbalanceamento cresce?

![Efeito do desbalanceamento](results/comparacao/3_efeito_do_desbalanceamento.svg)

Se a ideia funciona, o ponto verde-escuro deve subir da esquerda para a direita. ⏳ Depende das proporções 1:1 e 1:10 do CIFAR-100.

### 4. Havia o que melhorar?

![Havia o que melhorar](results/comparacao/4_havia_o_que_melhorar.svg)

Mostra quanto as raras ficam atrás das frequentes. Perto de zero significa que o método clássico já vai bem e há pouco a corrigir.

### 5. Placar final

![Placar final](results/comparacao/5_placar_final.svg)

Cada critério da tabela de decisão, base por base: atingido, inconclusivo, não atingido ou aguardando.

### O que já sabemos

**Sintético** (100 categorias gaussianas, proporção 1:1000). O índice novo tem exatamente um item por categoria no andar mais alto, como planejado. Um resultado preliminar (5 rodadas, antes de redefinirmos os grupos em terços) mostrou ganho pequeno nas raras com pouco esforço (média +0,5 ponto %), que some com esforço maior. ⏳ Falta repetir com a definição final: `python -m experiments.run synthetic --ratio 1000 --seeds 0-9`.

**CIFAR-100, proporção 1:100, 10 rodadas.**

| Critério | Resultado | Situação |
|---|---|---|
| Ganho nas raras | −0,03 ponto % | não atingido |
| Acerto geral | −0,01 ponto % | atingido |
| Esforço de busca | +0,1% a +0,9% | atingido |
| Esforço de construção | −0,9% | atingido |
| Não ser sorte | p = 0,19; positivo em 4 de 10 rodadas | não há efeito a testar |
| Ganho com desbalanceamento | ⏳ | aguardando |
| Base equilibrada | ⏳ | aguardando |

Em linguagem direta: **a versão nova não ajudou, mas também não atrapalhou.** O método clássico já se saiu muito bem: com o menor esforço testado, ele acerta 87,2% nas raras contra 92,6% nas frequentes, e com esforço um pouco maior a diferença cai abaixo de 1 ponto %. Havia pouco a corrigir. Um ganho aparente de +0,5 ponto % numa única rodada desapareceu ao juntar as dez.

Tabelas completas: [`results/cifar100/default/report_ratio_100.md`](results/cifar100/default/report_ratio_100.md).

### iNaturalist 2018 (cauda longa natural) ⏳

8.142 espécies, com tamanhos naturalmente muito desiguais. Para evitar baixar as imagens, extraímos os números de cada uma a partir do arquivo oficial de 127,9 GB e descartamos a imagem, guardando só os números (menos de 1 GB).

Diferença em relação ao protocolo oficial: não baixamos as anotações de validação. Separamos 3 imagens por espécie como consultas, com sorteio fixo (mesmo tamanho do oficial, imagens diferentes). Como a base já é desbalanceada naturalmente, não aplicamos corte artificial.

**Pendente:** extração em andamento; depois `python -m experiments.inaturalist.build_npz`, um piloto com `--set species=1000` e pelo menos 6 rodadas na execução completa. Quando as execuções existirem, basta rodar o comando de gráficos de novo e os painéis se preenchem.

## Limitações

- Medimos o acerto em achar vizinhos próximos, não a acurácia de classificar imagens.
- O DINOv2 separa bem as classes do CIFAR-100, o que deixa pouco espaço para qualquer melhoria. Bases em que categorias raras se misturam com as frequentes são um teste mais difícil.
- A cauda longa do CIFAR-100 é artificial (corte de imagens). A do iNaturalist é natural.
- "Rara" é relativo: são o terço de menores categorias de cada base. No CIFAR-100 com proporção 1:10, as raras ainda têm pelo menos 50 imagens.
- No CIFAR-100, as consultas são as mesmas em todas as rodadas. O que varia é quais categorias ficam raras e a ordem de inserção.
- O código é Python puro. O esforço em comparações é a medida confiável; tempos em segundos não são comparáveis com bibliotecas otimizadas, e as contagens absolutas são maiores que em bibliotecas como a hnswlib.
- A versão nova faz de 2 a 3 passos a menos por consulta com o mesmo número de comparações. É uma observação, ainda sem explicação.

## Como reproduzir

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-embeddings.txt   # só para extrair embeddings
pytest

python -m experiments.cifar100.extract                          # uma vez
python -m experiments.run cifar100 --ratio 1 10 100 --seeds 0-9
python -m experiments.visualization.plot                        # gera os 5 gráficos
```

Resultados brutos ficam em `results/<experimento>/<variante>/raw` e os gráficos em `results/comparacao/`. Use `--force` para repetir execuções salvas e `--set chave=valor` para mudar parâmetros (cada conjunto ganha sua própria pasta).