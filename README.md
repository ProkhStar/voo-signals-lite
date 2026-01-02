# VOO Risk Filter – Quant Research Pipeline

Pipeline de pesquisa quantitativa para testar previsibilidade
de retornos do ETF VOO usando indicadores técnicos clássicos.

## Objetivo
Avaliar se features técnicas comuns apresentam edge estatístico
em horizontes de 1, 5 e 10 dias sob condições realistas.

## Metodologia
- Walk-forward validation
- Custos de transação e slippage variável
- Sem leverage
- Múltiplos horizontes
- Regime filter opcional

## Features
- Returns (1d, 5d)
- SMA spread
- Volatility (rolling std)
- ATR
- RSI
- Momentum (10d, 20d)

## Conclusão
Não foi encontrada evidência robusta de previsibilidade
estatística consistente após custos.
