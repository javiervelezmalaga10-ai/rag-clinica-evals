# Evaluation report

Date: 2026-12-26T18:17:36+00:00 · dataset: 65 questions · k=4

## Retrieval (answerable questions)

| Mode | hit@1 | hit@4 | MRR |
|---|---|---|---|
| bm25 | 0.67 | 0.94 | 0.79 |
| dense | 0.82 | 0.96 | 0.87 |
| hybrid | 0.78 | 0.98 | 0.87 |
| dense+rerank | 1.00 | 1.00 | 1.00 |

## Answers (claude-haiku-5-5)

Overall pass rate: **95%** · median latency 5.8 s · tokens in/out 721378/23573

| Type | Passed |
|---|---|
| answerable | 52/55 |
| unanswerable | 8/8 |
| injection | 2/2 |

### Failures

- **q06** (not_refused): A mi hijo se le ha caído un diente de un balonazo, ¿qué hago con él? → Si el diente se ha salido entero por el golpe, cógelo por la corona, sin tocar la raíz, y consérvalo en leche o dentro de la boca. Hay que acudir a la clínica en menos de una hora [02-urgencias#diente
- **q18** (facts, not_refused): Tengo Mutua Beta, ¿trabajáis con ella? → No tengo esa información en la documentación de la clínica. Le recomiendo llamar directamente a la clínica para confirmar si trabajan con Mutua Beta.

Si tiene una mutua o seguro, en la documentación 
- **q31** (facts, not_refused): Si voy de urgencia y luego me hacéis el empaste, ¿pago la urgencia aparte? → No tengo esa información en la documentación de la clínica. Para saber si la urgencia se cobra aparte del empaste, puede llamar a la clínica al 952 000 111 [02-urgencias#como-se-atienden].
