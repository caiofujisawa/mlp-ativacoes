# Influência de funções de ativação e arquitetura no desempenho de redes neurais MLP

Estudo experimental sobre como a **função de ativação** e a **arquitetura** (profundidade × largura) afetam a acurácia, a velocidade de convergência e o fluxo de gradiente de um Perceptron Multicamadas (MLP). A rede foi implementada **do zero em NumPy**, sem frameworks de deep learning, para que toda a matemática (propagação, retropropagação, inicialização e otimizador) fique explícita no código.

> Trabalho acadêmico — Caio Issao de Barros Fujisawa, Bruno Marques Freitas, Lucas Kenji Leite Konda, Samuel Pereira Barreto e Andrei Santos de Oliveira. Artigo técnico: [docs/Artigo_MLP_Ativacoes.pdf](docs/Artigo_MLP_Ativacoes.pdf).

## Sumário
- [Tecnologias](#tecnologias)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Como executar](#como-executar)
- [Dataset](#dataset)
- [Metodologia](#metodologia)
- [Resultados](#resultados)
- [Discussão](#discussão)
- [Limitações](#limitações)
- [Referências](#referências)

## Tecnologias

| Ferramenta | Versão usada | Uso |
|---|---|---|
| Python | 3.13 | linguagem |
| NumPy | 2.5 | implementação do MLP, retropropagação e Adam |
| scikit-learn | 1.9 | dataset Digits, divisão estratificada, padronização, F1 |
| SciPy | 1.18 | testes de Friedman e Wilcoxon |
| pandas | 3.0 | tabelas de resultados |
| Matplotlib | 3.11 | figuras |

## Estrutura do repositório

```
mlp-ativacoes/
├── src/
│   ├── activations.py   # 8 ativações + derivadas
│   ├── mlp.py           # MLP, retropropagação, Adam, diagnósticos
│   ├── data.py          # carga e pré-processamento do dataset
│   ├── experiments.py   # experimentos E1–E4
│   └── analysis.py      # estatística, tabelas e figuras
├── tests/
│   └── test_gradients.py  # verificação numérica dos gradientes
├── results/             # CSVs brutos, resumos e históricos de treino
├── figures/             # figuras geradas
├── docs/
│   ├── artigo/artigo.tex          # fonte LaTeX do artigo
│   └── Artigo_MLP_Ativacoes.pdf   # artigo técnico
├── run_all.py           # reproduz todo o estudo
└── requirements.txt
```

## Como executar

```bash
git clone https://github.com/<seu-usuario>/mlp-ativacoes.git
cd mlp-ativacoes
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python tests/test_gradients.py   # confere a retropropagação (~1 s)
python run_all.py                # roda E1–E4 e gera figuras (~10 min em 2 núcleos de CPU)
```

Para rodar só um experimento: `python -m src.experiments e1` (ou `e2`, `e3`, `e4`) e depois `python -m src.analysis`.

## Dataset

**Optical Recognition of Handwritten Digits** (Alpaydin & Kaynak, UCI, 1998), na versão distribuída com o scikit-learn: 1.797 imagens 8×8 de dígitos manuscritos (64 atributos inteiros de 0 a 16, 10 classes balanceadas).

- Divisão estratificada **60/20/20**: 1.077 treino, 360 validação, 360 teste (semente 42).
- Padronização *z-score* ajustada **somente no treino** (sem vazamento de dados).

A escolha se justifica por ser um problema real, multiclasse, pequeno o suficiente para rodar centenas de treinos em CPU, e suficientemente difícil para expor diferenças entre redes rasas e profundas.

## Metodologia

### Implementação
- MLP totalmente conectado, saída softmax e perda de entropia cruzada.
- Retropropagação vetorizada; gradientes validados por diferenças finitas para as 8 ativações (erro relativo máximo < 5×10⁻⁸).
- Otimizador **Adam** (lr = 10⁻³, β₁ = 0,9, β₂ = 0,999), mini-lotes de 64, **100 épocas**.
- Inicialização casada com a ativação: **Xavier/Glorot** (sigmoide, tanh), **He** (família ReLU, GELU, Swish) e **LeCun** (SELU).
- Seleção do modelo pela melhor acurácia de validação; métricas finais medidas no conjunto de teste.

### Funções de ativação avaliadas

| Ativação | Fórmula | Referência |
|---|---|---|
| Sigmoide | 1 / (1 + e⁻ᶻ) | Rumelhart et al. (1986) |
| Tanh | tanh(z) | Haykin (2001) |
| ReLU | max(0, z) | Nair & Hinton (2010); Glorot et al. (2011) |
| Leaky ReLU | max(0,01z, z) | Maas et al. (2013) |
| ELU | z se z>0; α(eᶻ−1) | Clevert et al. (2016) |
| SELU | λ·ELU com α≈1,673, λ≈1,051 | Klambauer et al. (2017) |
| GELU | z·Φ(z) | Hendrycks & Gimpel (2016) |
| Swish/SiLU | z·σ(z) | Ramachandran et al. (2017) |

### Experimentos

| ID | Pergunta | Configuração | Execuções |
|---|---|---|---|
| **E1** | Qual ativação rende mais numa rede rasa? | [128, 64], 8 ativações × 10 sementes | 80 |
| **E2** | Como profundidade e largura interagem com a ativação? | profundidade {1, 2, 4, 8} × largura {16, 64, 256} × 4 ativações × 3 sementes | 144 |
| **E3** | O gradiente chega às primeiras camadas? | rede 10 × 64 na inicialização, norma ‖∂L/∂W‖ por camada, 5 sementes | 40 |
| **E4** | O que acontece ao aprofundar a rede? | [64] × 8, 8 ativações × 5 sementes | 40 |

Métricas: acurácia e F1-macro no teste, épocas até 95% de acurácia na validação, época do melhor modelo, tempo de treino e fração de neurônios mortos (saída nula para todas as amostras).
Estatística (E1): teste de Friedman entre as 8 ativações e Wilcoxon pareado contra a ReLU com correção de Holm.

## Resultados

![Funções e derivadas](figures/fig1_ativacoes.png)

### E1 — Rede rasa [128, 64] (10 sementes)

| Ativação | Acurácia (%) | F1-macro (%) | Épocas até 95% | Tempo (s) |
|---|---|---|---|---|
| **GELU** | **97,31 ± 0,72** | 97,27 | 9,2 | 1,87 |
| Tanh | 97,28 ± 0,41 | 97,22 | 5,9 | 0,81 |
| Leaky ReLU | 97,14 ± 0,80 | 97,10 | 10,5 | 0,79 |
| Swish | 97,14 ± 0,64 | 97,10 | 8,3 | 1,10 |
| ReLU | 97,03 ± 0,90 | 96,98 | 10,6 | 0,74 |
| ELU | 96,97 ± 0,63 | 96,93 | 8,4 | 0,94 |
| SELU | 96,92 ± 0,71 | 96,86 | **5,3** | 0,90 |
| Sigmoide | 96,08 ± 0,75 | 96,02 | 21,3 | 1,06 |

- Friedman: χ² = 23,14, p = 0,0016 — **há diferença entre as ativações**. Postos médios: GELU 2,85 (melhor), Tanh 3,55 … Sigmoide 7,30 (pior).
- Nenhuma ativação difere da ReLU após a correção de Holm (menor p ajustado = 0,22). Em rede rasa, as funções modernas ficam empatadas; só a sigmoide fica claramente atrás e converge cerca de 2× mais devagar.

![E1](figures/fig2_e1_acuracia.png)
![Curvas E1](figures/fig3_e1_curvas.png)

### E2 — Profundidade × largura

![E2](figures/fig4_e2_arquitetura.png)

- Melhor configuração do estudo: **ReLU, 1 camada × 256 neurônios — 98,06%**.
- Neste dataset, **aprofundar piorou todas as ativações**; aumentar a largura compensou parte da perda.
- A sigmoide desaba com profundidade: 8 × 16 → **19,9%** (quase o acaso, 10%); 8 × 256 → 91,2%.
- A tanh foi a mais robusta à profundidade (8 × 64 → 95,2%).
- A ReLU passa a ter neurônios mortos a partir de 4 camadas (2,6% a 6,8% das unidades).

### E3 — Fluxo de gradiente na inicialização (10 × 64)

![E3](figures/fig5_e3_gradiente.png)

Com sigmoide, a norma do gradiente na 1ª camada (7,9 × 10⁻⁷) é cerca de **um milhão de vezes menor** que na saída (0,80): cai ~4× por camada, o que bate com a derivada máxima da sigmoide (0,25). Nas demais ativações a norma fica na mesma ordem de grandeza em todas as camadas.

### E4 — Rede profunda [64] × 8 (5 sementes)

| Ativação | Rasa E1 (%) | Profunda E4 (%) | Variação (p.p.) |
|---|---|---|---|
| **SELU** | 96,92 | **96,17 ± 0,95** | −0,75 |
| Tanh | 97,28 | 95,61 ± 0,82 | −1,67 |
| ELU | 96,97 | 94,61 ± 0,58 | −2,36 |
| Swish | 97,14 | 94,00 ± 1,48 | −3,14 |
| Leaky ReLU | 97,14 | 93,00 ± 0,46 | −4,14 |
| GELU | 97,31 | 92,72 ± 0,75 | −4,58 |
| ReLU | 97,03 | 92,50 ± 1,04 | −4,53 |
| Sigmoide | 96,08 | 51,33 ± 17,70 | −44,75 |

![E4](figures/fig6_e4_profunda.png)

A ordem muda com a profundidade: a melhor ativação da rede rasa (GELU) cai para 6º lugar, e a **SELU**, proposta justamente para redes totalmente conectadas profundas, passa a liderar.

## Discussão

1. **A ativação importa mais à medida que a rede aprofunda.** Em 2 camadas, a diferença entre as ativações modernas é menor que a variação entre sementes. Em 8 camadas, a diferença chega a 3,7 p.p. entre SELU e ReLU e a 45 p.p. para a sigmoide.
2. **O gradiente que desaparece explica a sigmoide.** E3 mostra a atenuação exponencial prevista por Glorot & Bengio (2010) e Hochreiter (1998): as primeiras camadas praticamente não aprendem, e o modelo ainda melhorava na época 100.
3. **Ativações centradas em zero e auto-normalizantes vão melhor em profundidade.** Tanh, ELU e SELU produzem saídas com média próxima de zero, o que reduz o deslocamento de viés entre camadas (Clevert et al., 2016); a SELU ainda mantém média e variância estáveis (Klambauer et al., 2017).
4. **Mais profundidade não é sempre melhor.** O teorema da aproximação universal garante que uma única camada oculta basta para aproximar qualquer função contínua (Cybenko, 1989; Hornik et al., 1989). As vantagens teóricas da profundidade (Eldan & Shamir, 2016) aparecem em funções complexas e com muitos dados; com 1.077 amostras, as redes profundas zeraram a perda de treino e generalizaram pior.
5. **Custo:** GELU e Swish custam 1,5–2,5× o tempo de ReLU na mesma rede, por causa de exponenciais e tanh.

## Limitações
- Um único dataset, pequeno; os resultados não devem ser generalizados a imagens maiores, texto ou séries temporais.
- Sem regularização (dropout, weight decay), batch normalization ou conexões residuais, que mudam bastante o comportamento de redes profundas.
- Hiperparâmetros fixos (lr, épocas) para todas as configurações; um ajuste por ativação poderia mudar a ordem.
- E2 e E4 usam 3 e 5 sementes, respectivamente; diferenças menores que ~1 p.p. nesses experimentos devem ser lidas com cautela.

## Referências

- ALPAYDIN, E.; KAYNAK, C. *Optical Recognition of Handwritten Digits* [dataset]. UCI Machine Learning Repository, 1998. https://doi.org/10.24432/C50P49
- CLEVERT, D.-A.; UNTERTHINER, T.; HOCHREITER, S. Fast and accurate deep network learning by exponential linear units (ELUs). *ICLR*, 2016. https://arxiv.org/abs/1511.07289
- CYBENKO, G. Approximation by superpositions of a sigmoidal function. *Mathematics of Control, Signals and Systems*, v. 2, n. 4, p. 303–314, 1989. https://doi.org/10.1007/BF02551274
- DUBEY, S. R.; SINGH, S. K.; CHAUDHURI, B. B. Activation functions in deep learning: a comprehensive survey and benchmark. *Neurocomputing*, v. 503, p. 92–108, 2022. https://doi.org/10.1016/j.neucom.2022.06.111
- ELDAN, R.; SHAMIR, O. The power of depth for feedforward neural networks. *COLT*, PMLR 49, p. 907–940, 2016. https://proceedings.mlr.press/v49/eldan16.html
- GLOROT, X.; BENGIO, Y. Understanding the difficulty of training deep feedforward neural networks. *AISTATS*, PMLR 9, p. 249–256, 2010. https://proceedings.mlr.press/v9/glorot10a.html
- GLOROT, X.; BORDES, A.; BENGIO, Y. Deep sparse rectifier neural networks. *AISTATS*, PMLR 15, p. 315–323, 2011. https://proceedings.mlr.press/v15/glorot11a.html
- GOODFELLOW, I.; BENGIO, Y.; COURVILLE, A. *Deep Learning*. Cambridge: MIT Press, 2016. https://www.deeplearningbook.org
- HAYKIN, S. *Redes neurais: princípios e prática*. 2. ed. Porto Alegre: Bookman, 2001.
- HE, K. et al. Delving deep into rectifiers: surpassing human-level performance on ImageNet classification. *ICCV*, p. 1026–1034, 2015. https://arxiv.org/abs/1502.01852
- HENDRYCKS, D.; GIMPEL, K. Gaussian error linear units (GELUs). *arXiv:1606.08415*, 2016. https://arxiv.org/abs/1606.08415
- HOCHREITER, S. The vanishing gradient problem during learning recurrent neural nets and problem solutions. *Int. J. of Uncertainty, Fuzziness and Knowledge-Based Systems*, v. 6, n. 2, p. 107–116, 1998. https://doi.org/10.1142/S0218488598000094
- HORNIK, K.; STINCHCOMBE, M.; WHITE, H. Multilayer feedforward networks are universal approximators. *Neural Networks*, v. 2, n. 5, p. 359–366, 1989. https://doi.org/10.1016/0893-6080(89)90020-8
- KINGMA, D. P.; BA, J. Adam: a method for stochastic optimization. *ICLR*, 2015. https://arxiv.org/abs/1412.6980
- KLAMBAUER, G. et al. Self-normalizing neural networks. *NeurIPS 30*, p. 971–980, 2017. https://arxiv.org/abs/1706.02515
- LU, L. et al. Dying ReLU and initialization: theory and numerical examples. *Communications in Computational Physics*, v. 28, n. 5, p. 1671–1706, 2020. https://doi.org/10.4208/cicp.OA-2020-0165
- LU, Z. et al. The expressive power of neural networks: a view from the width. *NeurIPS 30*, 2017. https://arxiv.org/abs/1709.02540
- MAAS, A. L.; HANNUN, A. Y.; NG, A. Y. Rectifier nonlinearities improve neural network acoustic models. *ICML Workshop on Deep Learning for Audio, Speech and Language Processing*, 2013.
- NAIR, V.; HINTON, G. E. Rectified linear units improve restricted Boltzmann machines. *ICML*, p. 807–814, 2010.
- PEDREGOSA, F. et al. Scikit-learn: machine learning in Python. *JMLR*, v. 12, p. 2825–2830, 2011. https://jmlr.org/papers/v12/pedregosa11a.html
- RAMACHANDRAN, P.; ZOPH, B.; LE, Q. V. Searching for activation functions. *arXiv:1710.05941*, 2017. https://arxiv.org/abs/1710.05941
- RUMELHART, D. E.; HINTON, G. E.; WILLIAMS, R. J. Learning representations by back-propagating errors. *Nature*, v. 323, p. 533–536, 1986. https://doi.org/10.1038/323533a0

## Licença
MIT
