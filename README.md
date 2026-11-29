# Análise de sentimentos em tempo real

[![CI](https://github.com/jonidefjan/backend-challenge-092025/actions/workflows/ci.yml/badge.svg)](https://github.com/jonidefjan/backend-challenge-092025/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

API que recebe um feed de mensagens e devolve, de forma **determinística**, a distribuição de sentimento, a influência de cada usuário, os trending topics e as anomalias do período.

Feita para o desafio técnico de backend da MBRAS. O enunciado original está em [docs/DESAFIO.md](docs/DESAFIO.md).

## Destaques

- **Determinística:** a mesma entrada sempre gera a mesma saída. Seguidores simulados vêm de SHA-256 do `user_id`, sem aleatoriedade.
- **Rápida:** alvo de menos de 200 ms para 1000 mensagens. Os trechos O(n²) viraram janelas deslizantes com dois ponteiros e contadores de uma passada só.
- **Testada:** os 6 casos obrigatórios, casos de borda e um teste de performance opcional.
- **CI:** testes com pytest e lint com ruff a cada push e PR.

## Como rodar

Pré-requisito: Python 3.11 ou mais recente.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn main:app --reload
```

A API sobe em `http://localhost:8000`, e a documentação interativa fica em `http://localhost:8000/docs`.

## API

### `POST /analyze-feed`

```bash
curl -X POST http://localhost:8000/analyze-feed \
  -H 'Content-Type: application/json' \
  -d @examples/sample_request.json
```

Corpo da requisição:

| Campo | Tipo | Regra |
|---|---|---|
| `messages` | lista | Cada item tem `id`, `content` (até 280 caracteres), `timestamp` (RFC 3339 com `Z`), `user_id` (`user_...`), `hashtags`, `reactions`, `shares` e `views` |
| `time_window_minutes` | inteiro | Maior que zero |

Respostas:

| Código | Quando |
|---|---|
| `200` | Análise em `{"analysis": {...}}` |
| `400` | JSON inválido ou campos fora das regras (`INVALID_JSON`, `INVALID_INPUT`) |
| `422` | Janela temporal não suportada (`UNSUPPORTED_TIME_WINDOW`) |

A especificação completa está em [docs/swagger.yaml](docs/swagger.yaml), e exemplos dos algoritmos em [docs/algorithm_examples.md](docs/algorithm_examples.md).

## Como funciona

| Etapa | Regra principal |
|---|---|
| **Sentimento** | Léxico próprio. Ordem fixa: tokenização, intensificador (×1,5), negação (alcance de 3 tokens) e regra MBRAS. Acima de 0,1 é positivo, abaixo de -0,1 é negativo |
| **Influência** | Seguidores simulados por SHA-256, taxa de engajamento `(reações + compartilhamentos) / views` e ajuste pela razão áurea. Score = seguidores × 0,4 + engajamento × 0,6 |
| **Trending topics** | Peso temporal, modificador por sentimento e fator logarítmico para hashtags longas. Retorna as 5 maiores, com desempate definido |
| **Anomalias** | Rajada (mais de 10 mensagens em 5 minutos), alternância exata `+ - + -` e postagens sincronizadas (±2 s) |

## Testes

```bash
pytest -q                                      # casos obrigatórios e de borda
RUN_PERF=1 pytest -q tests/test_performance.py # performance (opcional)
ruff check .                                   # lint
```

## Estrutura

```
main.py                 # endpoint FastAPI e validação da entrada
sentiment_analyzer.py   # algoritmos: sentimento, influência, trending e anomalias
tests/                  # testes funcionais e de performance
examples/               # requisições de exemplo e gerador de carga
docs/                   # enunciado, Swagger e exemplos dos algoritmos
```
