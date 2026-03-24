# mdpkit

Toolkit em Python para problemas de decisão modelados como MDP tabular.

O repositório agora implementa a fundação funcional do plano:

- core genérico e reutilizável
- `Q-learning` com `epsilon-greedy`
- `Trainer` com métricas por episódio
- persistência básica da `QTable`
- exemplo `GridWorld` para validação end-to-end

## Estrutura atual

```text
mdpkit/
  core/
  algorithms/
  training/
  adapters/
  storage/
  examples/
examples/
tests/
```

## Execução rápida

```bash
python3 examples/gridworld.py
python3 -m unittest discover -s tests -v
```

## Próximo passo natural

Com o core validado, a próxima camada do plano é criar o primeiro adapter de negócio
(`RecommenderAdapter`) em cima dessas interfaces.
