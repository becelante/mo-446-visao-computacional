"""
Tabelas do relatório em LaTeX (booktabs), em relatorio/tabelas.tex, montadas a partir de eda/, resultados_val/ e
resultados_teste/. Se os modelos estiverem em runs/, refaz antes resultados_val/treino_e_ajuste.json (épocas,
tempo de treino, parâmetros e sensibilidade do pós-processamento). No relatório: \\usepackage{booktabs}.
"""
import json
from pathlib import Path

import pandas as pd

from pipeline import config
from pipeline.inference import build_model

V, T = config.VAL, config.TEST
NAMES = {"cnn": "ConvNeXtV2-T + UperNet", "vit": "SegFormer-B2", "vit_selfcorr": "SegFormer-B2 + autocorr.",
         "vit_no_jpeg": "autocorr., sem JPEG", "vit_bce_only": "autocorr., só BCE"}
MAIN = ("cnn", "vit", "vit_selfcorr")
load = lambda p: json.loads(Path(p).read_text(encoding="utf8"))
f3 = lambda x: f"{x:.3f}"
pct = lambda x: f"{100 * x:.1f}\\%"
out = []

def table(caption, label, cols, rows, note=None):
    out.append("\\begin{table}[ht]\n\\centering\n\\small")
    out.append(f"\\caption{{{caption}}}\n\\label{{{label}}}")
    out.append(f"\\begin{{tabular}}{{{cols}}}\n\\toprule")
    for r in rows:
        out.append(r if r.endswith("\\midrule") else r + " \\\\")
    out.append("\\bottomrule\n\\end{tabular}")
    if note:
        out.append(f"\\\\[2pt]\\footnotesize{{{note}}}")
    out.append("\\end{table}\n")

def training_summary(run):
    epochs = [json.loads(line) for line in open(Path(run) / "metrics.jsonl")]
    pp, args = load(Path(run) / "postproc.json"), load(Path(run) / "args.json")
    grid, area = pp["grid"], pp["min_area"]
    single_at_area = [v for k, v in grid.items() if k.startswith("single_") and k.endswith(f"_{area}")]
    S = [e["S"] for e in epochs]
    return {"epochs": len(epochs), "best_epoch": S.index(max(S)) + 1,
            "train_h": sum(e["time_s"] for e in epochs) / 3600, "S_epoch_default": max(S),
            "params_M": sum(p.numel() for p in build_model(args).parameters()) / 1e6,
            "val_S": pp["val_S"], "single_thr_range": [min(single_at_area), max(single_at_area)],
            "best_cc": max(v for k, v in grid.items() if k.startswith("cc_")),
            "best_single": max(v for k, v in grid.items() if k.startswith("single_")),
            "single_area2500": max(v for k, v in grid.items() if k.startswith("single_") and k.endswith("_2500"))}

def run():
    if all((config.run_dir(n) / "postproc.json").exists() for n in NAMES):
        (V / "treino_e_ajuste.json").write_text(json.dumps({n: training_summary(config.run_dir(n)) for n in NAMES}, indent=2))
    out.clear()
    img = pd.read_csv(config.EDA / "imagens.csv", dtype={"case_id": str})
    reg = pd.read_csv(config.EDA / "regioes.csv", dtype={"case_id": str})
    pairs = pd.read_csv(config.EDA / "pares.csv", dtype={"case_id": str})
    img["part"] = "train"
    for k in ("val", "test"):
        img.loc[img.case_id.isin(pd.read_csv(config.SPLITS / f"{k}.csv", dtype=str).case_id), "part"] = k
    rows = ["Partição & Casos & Autênticas & Forjadas & (suplementares) & Total \\\\\n\\midrule"]
    for k, name in (("train", "Treino (70\\%)"), ("val", "Validação (15\\%)"), ("test", "Teste (15\\%)"), (None, "Total")):
        g = img if k is None else img[img.part == k]
        rows.append(("\\midrule\n" if k is None else "") + f"{name} & {g.case_id.nunique()} & {(g.label == 'authentic').sum()} & "
                    f"{(g.label == 'forged').sum()} & {(g.source == 'supplemental').sum()} & {len(g)}")
    table("Dados usados e partições. Divisão agrupada por \\texttt{case\\_id} (a versão autêntica e a forjada de um caso "
          "ficam na mesma partição), estratificada pela classe, semente 42; listas em \\texttt{splits/\\{train,val,test\\}.csv}.",
          "tab:dados", "lrrrrr", rows)

    rows = ["Item & Escolha \\\\\n\\midrule",
            "Dados & imagens e máscaras de treino da competição + suplementares (divididas pelo mesmo \\texttt{case\\_id})",
            "Treino & ajusta os pesos; aumentação: flips H/V e um JPEG com $Q \\sim U\\{75..100\\}$",
            "Validação & escolhe época, arquitetura, limiar, área mínima e modo de instância",
            "Teste & usado uma única vez por modelo, no fim, com o pós-processamento fixado na validação",
            "Pré-treino CNN & \\texttt{convnextv2\\_tiny.fcmae\\_ft\\_in22k\\_in1k} (ImageNet, público)",
            "Pré-treino ViT & \\texttt{nvidia/mit-b2} (ImageNet-1k, público)",
            "Métrica & oF1 oficial (casamento húngaro) e escore $S$, código da competição sem modificação",
            "Complementares & imagem: acurácia, precisão, revocação, F1, AUC, matriz; pixel: F1, IoU, AUC"]
    table("Protocolo experimental.", "tab:protocolo", "ll", rows)

    a, f = img[img.label == "authentic"], img[img.label == "forged"]
    q = lambda s, p: s.quantile(p)
    rows = ["Estatística & Autênticas & Forjadas \\\\\n\\midrule",
            f"Imagens & {len(a)} & {len(f)}",
            f"Altura (mediana / máx.) & {q(a.h, .5):.0f} / {a.h.max()} & {q(f.h, .5):.0f} / {f.h.max()}",
            f"Largura (mediana / máx.) & {q(a.w, .5):.0f} / {a.w.max()} & {q(f.w, .5):.0f} / {f.w.max()}",
            f"Megapixels (mediana / P90) & {q(a.mpix, .5):.2f} / {q(a.mpix, .9):.2f} & {q(f.mpix, .5):.2f} / {q(f.mpix, .9):.2f}",
            f"Proporção $>3{{:}}1$ & {pct((a.aspect > 3).mean())} & {pct((f.aspect > 3).mean())}",
            f"Tons de cinza & {pct(a.is_gray.mean())} & {pct(f.is_gray.mean())}",
            f"Canais 1 / 3 / 4 (RGBA) & " + " / ".join(str((a.channels == c).sum()) for c in (1, 3, 4)) + " & "
            + " / ".join(str((f.channels == c).sum()) for c in (1, 3, 4)),
            f"Intensidade média (média $\\pm$ dp) & {a['mean'].mean():.1f} $\\pm$ {a['mean'].std():.1f} & "
            f"{f['mean'].mean():.1f} $\\pm$ {f['mean'].std():.1f}",
            f"Tamanhos distintos (total) & \\multicolumn{{2}}{{c}}{{{img.groupby(['h', 'w']).ngroups}}}"]
    table("Análise exploratória: imagens. As duas classes têm a mesma distribuição de tamanho, cor e intensidade; "
          "o canal alfa é descartado na leitura (\\texttt{IMREAD\\_COLOR}), então não é atalho.", "tab:eda_img", "lrr", rows)

    nm, nr = f.n_masks.value_counts(), f.n_regions.value_counts()
    rows = ["Estatística & Valor \\\\\n\\midrule",
            f"Máscaras por imagem: 1 / 2 / 3 / $\\geq$4 & {nm.get(1, 0)} / {nm.get(2, 0)} / {nm.get(3, 0)} / {nm[nm.index >= 4].sum()}",
            f"Regiões conexas por imagem: 1 / 2 / 3--4 / $\\geq$5 & {nr.get(1, 0)} / {nr.get(2, 0)} / "
            f"{nr[nr.index.isin([3, 4])].sum()} / {nr[nr.index >= 5].sum()}",
            f"Imagens com $\\geq 2$ regiões & {pct((f.n_regions >= 2).mean())}",
            f"Área forjada (P10 / mediana / P90) & {pct(q(f.forged_frac, .1))} / {pct(q(f.forged_frac, .5))} / {pct(q(f.forged_frac, .9))}",
            f"Área da região em px (P25 / mediana / P75) & {q(reg.area, .25):.0f} / {q(reg.area, .5):.0f} / {q(reg.area, .75):.0f}",
            f"Regiões com lado $<1$ / $<3$ células (8 px a 512) & {pct((reg.side_cells < 1).mean())} / {pct((reg.side_cells < 3).mean())}",
            f"Distância origem--cópia / diagonal (mediana) & {q(f.copy_dist.dropna(), .5):.2f}",
            f"Pares autêntica/forjada com mesmo tamanho & {pairs.same_size.sum()} / {len(pairs)}",
            f"Pixels alterados fora da máscara (média) & {pct(pairs.diff_outside.mean())}",
            f"Pixels alterados dentro da máscara (média) & {pct(pairs.diff_in_mask.mean())}"]
    table("Análise exploratória: máscaras das imagens forjadas ({} imagens, {} regiões). Dentro da máscara só "
          "cerca de metade muda porque ela marca origem e cópia.".format(len(f), len(reg)), "tab:eda_mask", "lr", rows)

    mv = {n: load(V / f"{n}.metrics.json") for n in NAMES}
    ta = load(V / "treino_e_ajuste.json")

    def metric_row(n, m):
        px, im = m["pixel"], m["image"]
        return (f"{NAMES[n]} & {f3(m['S'])} & {f3(m['localization_oF1'])} & {f3(im['accuracy'])} & {f3(im['precision'])} & "
                f"{f3(im['recall'])} & {f3(im['f1'])} & {f3(im['auc'])} & {f3(px['f1'])} & {f3(px['iou'])} & {f3(px['auc'])}")

    def sift_row(m):
        im = m["image"]
        return (f"Baseline: SIFT & {f3(m['S'])} & {f3(m['localization_oF1'])} & {f3(im['accuracy'])} & "
                f"{f3(im['precision'])} & {f3(im['recall'])} & {f3(im['f1'])} & -- & \\multicolumn{{3}}{{c}}{{--}}")

    sift_v, sift_t = (load(d / "sift.metrics.json") if (d / "sift.metrics.json").exists() else None for d in (V, T))

    HEAD = ("Modelo & $S$ & oF1 loc. & Acc & Prec & Rec & F1 & AUC & F1 & IoU & AUC \\\\\n"
            " & & & \\multicolumn{5}{c}{imagem} & \\multicolumn{3}{c}{pixel} \\\\\n\\midrule")
    rows = [HEAD] + ([sift_row(sift_v), "\\midrule"] if sift_v else []) + [metric_row(n, mv[n]) for n in MAIN]
    table("Validação (777 imagens), com o pós-processamento escolhido na própria validação. oF1 loc.: oF1 médio nas "
          "forjadas detectadas.", "tab:val", "lrrrrrrrrrr", rows)

    base = ta["vit_selfcorr"]["val_S"]
    rows = ["Variação (uma mudança por vez) & $S$ val. & $\\Delta S$ \\\\\n\\midrule",
            f"SegFormer-B2 + autocorr. (completo) & {f3(base)} & --",
            f"\\quad sem autocorrelação & {f3(ta['vit']['val_S'])} & {ta['vit']['val_S'] - base:+.3f}",
            f"\\quad sem JPEG na aumentação & {f3(ta['vit_no_jpeg']['val_S'])} & {ta['vit_no_jpeg']['val_S'] - base:+.3f}",
            f"\\quad só BCE (sem Dice) & {f3(ta['vit_bce_only']['val_S'])} & {ta['vit_bce_only']['val_S'] - base:+.3f}",
            f"\\quad instâncias por componente conexo (\\texttt{{cc}}) & {f3(ta['vit_selfcorr']['best_cc'])} & "
            f"{ta['vit_selfcorr']['best_cc'] - base:+.3f}",
            f"\\quad área mínima 2500 px & {f3(ta['vit_selfcorr']['single_area2500'])} & "
            f"{ta['vit_selfcorr']['single_area2500'] - base:+.3f}",
            f"\\quad backbone CNN (ConvNeXtV2-T + UperNet, sem autocorr.) & {f3(ta['cnn']['val_S'])} & {ta['cnn']['val_S'] - base:+.3f}"]
    table("Ablação na validação. Cada linha retira ou troca um componente do modelo completo; limiar e área "
          "re-ajustados na validação para cada variação. Erro-padrão de $S$ $\\approx$ 0.015.", "tab:ablacao", "lrr", rows)

    rows = ["Modelo & Modo & Limiar & Área & $S$ escolhido & $S$ (limiar 0.3--0.95) & $S$ teste \\\\\n\\midrule"]
    for n in NAMES:
        pp, r = mv[n]["postproc"], ta[n]
        test = f3(load(T / f"{n}.metrics.json")["S"]) if (T / f"{n}.metrics.json").exists() else "--"
        rows.append(f"{NAMES[n]} & {pp['instances']} & {pp['thr']} & {pp['min_area']} & {f3(r['val_S'])} & "
                    f"{f3(r['single_thr_range'][0])}--{f3(r['single_thr_range'][1])} & {test}")
    table("Pós-processamento escolhido na validação e sensibilidade ao limiar (área mínima fixa). Com Dice, a faixa "
          "de $S$ entre limiares é menor que o erro-padrão, e o $S$ de teste fica no nível do de validação: "
          "não há sinal de sobreajuste dos limiares.", "tab:limiar", "llrrrcr", rows)

    mt = {n: load(T / f"{n}.metrics.json") for n in MAIN}
    bl = load(T / "baselines.json")
    rows = [HEAD, f"Baseline: tudo autêntico & {f3(bl['all_authentic'])} & 0.000 & \\multicolumn{{8}}{{c}}{{--}}",
            f"Baseline: imagem inteira forjada & {f3(bl['all_forged_full_image'])} & \\multicolumn{{9}}{{c}}{{--}}"] + \
           ([sift_row(sift_t)] if sift_t else []) + ["\\midrule"] + [metric_row(n, mt[n]) for n in MAIN]
    table("Teste (778 imagens), rodado uma única vez por modelo. O modelo final, escolhido na validação, é o "
          "SegFormer-B2 + autocorrelação.", "tab:teste", "lrrrrrrrrrr", rows)

    rows = ["Modelo & TN & FP & FN & TP \\\\\n\\midrule"]
    if sift_t:
        (tn, fp), (fn, tp) = sift_t["image"]["confusion_matrix"]
        rows.append(f"Baseline: SIFT & {tn} & {fp} & {fn} & {tp}")
    for n in MAIN:
        (tn, fp), (fn, tp) = mt[n]["image"]["confusion_matrix"]
        rows.append(f"{NAMES[n]} & {tn} & {fp} & {fn} & {tp}")
    table("Matriz de confusão no nível da imagem, teste (positivo = forjada).", "tab:cm", "lrrrr", rows)

    er = {n: load(T / f"{n}.erros.json") for n in MAIN}
    g = lambda n, *k: (lambda d: [d := d[x] for x in k][-1])(er[n])
    rows = ["Erro / análise & " + " & ".join(NAMES[n] for n in MAIN) + " \\\\\n\\midrule"]
    spec = [("Falsos positivos em autênticas", lambda n: f"{g(n, 'fp_authentic', 'n')}/{g(n, 'fp_authentic', 'of')}"),
            ("Forjadas não detectadas", lambda n: f"{g(n, 'fn_forged', 'n')}/{g(n, 'fn_forged', 'of')}"),
            ("Regiões perdidas (cobertura $<10\\%$)", lambda n: pct(g(n, 'missed_regions', 'rate'))),
            ("\\quad lado $<3$ células", lambda n: pct(g(n, 'missed_regions', 'rate_by_side_cells', '<3'))),
            ("\\quad lado 3--10 células", lambda n: pct(g(n, 'missed_regions', 'rate_by_side_cells', '3-10'))),
            ("\\quad lado $>10$ células", lambda n: pct(g(n, 'missed_regions', 'rate_by_side_cells', '>10'))),
            ("Máscaras fragmentadas (nas detectadas)", lambda n: pct(g(n, 'fragmented', 'rate_in_detected'))),
            ("Precisão / revocação de pixel (detectadas)",
             lambda n: f"{f3(g(n, 'detected_forged', 'pix_precision'))} / {f3(g(n, 'detected_forged', 'pix_recall'))}"),
            ("$S$ imagens $\\leq$0.26 MP", lambda n: f3(g(n, 'S_by_image_size', '<=0.26MP'))),
            ("$S$ imagens 0.26--1 MP", lambda n: f3(g(n, 'S_by_image_size', '0.26-1MP'))),
            ("$S$ imagens $>$1 MP", lambda n: f3(g(n, 'S_by_image_size', '>1MP')))]
    rows += [f"{name} & " + " & ".join(fn(n) for n in MAIN) for name, fn in spec]
    nb = er["vit_selfcorr"]["missed_regions"]["n_by_side_cells"]
    table("Análise de erros no teste. Região = componente conexo do GT; lado medido em células de 8 px após o "
          f"redimensionamento para 512 ({nb['<3']} / {nb['3-10']} / {nb['>10']} regiões por faixa). Fragmentada: "
          "mais componentes previstos que no GT.", "tab:erros", "lrrr", rows)

    rows = ["Modelo & Parâmetros & Épocas & Melhor & Treino (h) & Inferência (s/img) & Total (s/img) \\\\\n\\midrule"]
    for n in NAMES:
        c = (mt.get(n) or mv[n])["cost"]
        rows.append(f"{NAMES[n]} & {ta[n]['params_M']:.1f} M & {ta[n]['epochs']} & {ta[n]['best_epoch']} & "
                    f"{ta[n]['train_h']:.2f} & {c['inference_s_per_image']:.3f} & {c['total_s_per_image']:.3f}")
    sift_note = ""
    if sift_v and sift_t:
        c = sift_t["cost"]
        rows.append(f"Baseline: SIFT & -- & -- & -- & {sift_v['cost']['tune_wall_min'] / 60:.2f} & "
                    f"{c['inference_s_per_image']:.3f} & {c['total_s_per_image']:.3f}")
        sift_note = (f" SIFT: só CPU ({c['hardware']}); o treino é a busca na validação; inferência em 1 núcleo por "
                     f"imagem e total com {c['workers']} processos em paralelo.")
    table("Custo computacional. Treino (com validação a cada época) numa Quadro RTX 8000 (48 GB), 512$\\times$512, "
          "lote 4, FP16; inferência em FP32 numa RTX 3050 Laptop (6 GB), com pré-processamento e "
          "interpolação para a resolução original. Total inclui pós-processamento e leitura das máscaras." + sift_note,
          "tab:custo", "lrrrrrr", rows)

    if (config.EXTRAS / "robustez.json").exists():
        rob = load(config.EXTRAS / "robustez.json")
        names = {"original": "Original", "jpeg": "JPEG, qualidade", "escala": "Redução, fator", "ruido": "Ruído, $\\sigma$"}
        models = list(rob)
        rows = ["Perturbação & " + " & ".join(NAMES.get(m, "Baseline: SIFT") for m in models) + " \\\\\n\\midrule"]
        for k in rob[models[0]]:
            kind, _, value = k.partition("_")
            rows.append(f"{names[kind]} {value}".strip() + " & " + " & ".join(f3(rob[m][k]["S"]) for m in models))
        table("Robustez na validação: $S$ com a imagem perturbada, sem reajustar o pós-processamento.",
              "tab:robustez", "l" + "r" * len(models), rows)

    config.TABLES.write_text("% gerado por 7_tabelas.py -- precisa de \\usepackage{booktabs}\n\n" + "\n".join(out),
                                   encoding="utf8")
    print("\n".join(out))
