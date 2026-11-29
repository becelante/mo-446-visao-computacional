"""
Pipeline do Trabalho 3: detecção de cópia-colagem (copy-move) em imagens científicas.

  dataset      dados da competição, partição 70/15/15 por case_id e aumentação
  recodai_f1   métrica oficial da competição (copiada sem modificações)
  metrics      pós-processamento (limiar, área mínima, instâncias) e métricas complementares
  losses       perda BCE + Dice
  selfcorr     módulo de autocorrelação (inspirado na BusterNet)
  cnn, vit     ConvNeXtV2-T + UperNet e SegFormer-B2 (com ou sem autocorrelação)
  engine       laço de treino e validação
  inference    carrega um modelo treinado e gera os mapas de probabilidade
  sift         baseline clássico: autocorrespondência SIFT
"""
