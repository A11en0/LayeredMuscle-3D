"""Descriptive fixed-pair Phase 6 analysis; CLI --self-test validates the inputs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / 'data/output/phase6_logs'
GROUPS = ['bones', 'gluteus_maximus', 'gluteus_medius', 'gluteus_minimus', 'iliopsoas']


def analyze(self_test=False):
    report = json.loads((LOGS / 'real_benchmark_metrics.json').read_text())
    comparisons = report['synthesis_comparison']
    assert set(comparisons) == {'tps', 'weak', 'full'}
    for mode in comparisons.values():
        for group in GROUPS:
            assert 0 <= mode['groups'][group]['dice'] <= 1
    if self_test:
        print('PASS: three modes, five groups, finite DSC in [0,1]; one patient pair')
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    directory = LOGS / 'analysis-output'
    figures = directory / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    before = report['anatomy_groups']['Before (Unregistered)']
    rows = {name: [before[name]['dice']] + [comparisons[m]['groups'][name]['dice'] for m in ['tps','weak','full']] for name in GROUPS}
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 220})
    fig, ax = plt.subplots(figsize=(11, 4.8), layout='constrained')
    x = np.arange(len(GROUPS))
    for i, (title, color) in enumerate(zip(['Before', 'Local TPS', 'Weak supervision', 'Full supervision'], ['#94a3b8','#d99b44','#218d9e','#4858a2'])):
        ax.bar(x+(i-1.5)*.19, [rows[g][i] for g in GROUPS], .18, label=title, color=color)
    ax.set(ylim=(0,1.05), ylabel='Native-grid Dice (macro across structures)', xticks=x, xticklabels=['Bones','Gluteus maximus','Gluteus medius','Gluteus minimus','Iliopsoas'], title='s0614 → s0001 · one fixed real reference–target pair')
    ax.legend(ncol=4, loc='upper center', bbox_to_anchor=(.5,-.12), frameon=False)
    ax.text(.99,.99,'Medius/minimus labels held out in weak fitting',ha='right',va='top',transform=ax.transAxes,fontsize=9)
    fig.savefig(figures/'synthesis_dice_comparison.png'); plt.close(fig)
    values = report['bone_precision']['per_structure_dsc']
    fig, ax = plt.subplots(figsize=(9,4.2), layout='constrained')
    bars=ax.barh(list(values), list(values.values()), color=['#b8554b' if v<.88 else '#218d9e' for v in values.values()])
    ax.axvline(.88, color='#b8554b', linestyle='--', linewidth=1, label='Per-bone target 0.88')
    for bar,value in zip(bars, values.values()): ax.text(value+.005,bar.get_y()+bar.get_height()/2,f'{value:.4f}',va='center',fontsize=9)
    ax.set(xlim=(.75,1.05),xlabel='Native-grid Dice',title=f"Independent bone fitting · macro DSC {report['bone_precision']['macro_dsc']:.4f}")
    ax.legend(loc='lower left',frameon=False);fig.savefig(figures/'bone_precision_breakdown.png');plt.close(fig)
    table=['| Structure group | Before DSC | Local TPS DSC | Weak DSC | Full DSC |','|---|---:|---:|---:|---:|']
    table += ['| '+g+' | '+' | '.join(f'{v:.6f}' for v in rows[g])+' |' for g in GROUPS]
    text='''# Phase 6 fixed-pair descriptive analysis

Question: does independent articulated bone fitting improve the observed s0614 → s0001 transfer, and how do local TPS, weak and full muscle fitting differ?

One reference, one target and one deterministic run per mode. The unit of generalization is a patient pair, not a structure or a voxel. This comparison cannot estimate population uncertainty or statistical significance. Weak fitting excludes bilateral medius/minimus masks; they are used only in evaluation. All methods use the same target native grid and deterministic label-conflict resolution. Bone results are shared across TPS/weak/full; differences between those modes concern muscle refinement.

'''+ '\n'.join(table)+'''

The bone macro DSC rises from Phase 5's 0.571889 to 0.952973 in this pair. Right hip remains 0.873165 and fails the per-bone 0.88 goal. Weak medius/minimus improve relative to Phase 5, but decrease slightly relative to the new local TPS baseline (0.793059 → 0.772408 and 0.677723 → 0.675760). Full supervision remains substantially more accurate. Collision/attachment feasibility corrections therefore do not uniformly improve held-out overlap. Muscle-belly vertex penetration and protected belly triangle contacts are zero in the final weak/full meshes; attachment/transition contacts remain explicitly counted in JSON. End-point face/UV topology is invariant. Candidate anchor RMSE is measured against targets frozen before optimization; it does not validate anatomical entheses. Folding is a surface-extension Jacobian estimate, not proof of volumetric injectivity. Roundtrip evaluation is disabled for these clinical runs and is reported as null.

## Claim Candidates

- Claim: independent bone fitting improves native-grid macro DSC on this fixed pair.
  - Source evidence: `../real_benchmark_metrics.json`, `bone_precision` and `phase5_reference`.
  - Allowed wording: observed improvement on s0614 → s0001.
  - Forbidden stronger wording: all bones exceed 0.88 or clinically validated general superiority.
  - Uncertainty: one pair; right hip misses threshold.
  - Next check: additional subjects, per-bone failure analysis.
  - Decision: keep with scope limitation.
- Claim: weak fitting recovers held-out medius/minimus geometry with lower Dice than full supervision.
  - Source evidence: four-way table and mode-specific registration input lists.
  - Allowed wording: descriptive held-out-label scores on this pair.
  - Forbidden stronger wording: subject-level statistical significance or independently validated attachment accuracy.
  - Uncertainty: fixed atlas pair, FOV cap/remeshing effects, automatic candidate anchors.
  - Next check: repeated independent clinical pairs, expert attachment review.
  - Decision: keep with scope limitation.
'''
    (directory/'analysis-report.md').write_text(text)
    (directory/'stats-appendix.md').write_text('''# Statistics and reproducibility

- Source: `../real_benchmark_metrics.json`; original metric arrays and source provenance retained there. No score imputation, outlier deletion or best-seed selection.
- Native-grid metrics: DSC/IoU higher is better; HD95 and candidate anchor RMSE in millimeters lower is better. Label-conflict resolution precedes overlap scoring. Macro means weight structures equally (seven bones or bilateral muscles per group).
- N=1 independent reference–target pair, one deterministic optimization per supervision mode; bone fitting seed 61. The JSON logs iteration counts, provenance and input-mask isolation. Structures/voxels are correlated observations, not independent subjects.
- Mean±SD across patient pairs, patient-level 95% CI, significance tests and corrected p-values: not estimable with N=1. No normality test, bootstrap over voxels, or hypothesis test is used. Multiple-comparison corrections are not applicable because no inferential tests are made.
- Descriptive effects are exact within-pair differences; no standardized population effect size is claimed. Phase 5 bone macro DSC 0.571889 → Phase 6 0.952973 (absolute +0.381084); right hip 0.873165 remains below 0.88.
- Full supervision uses all muscle masks; weak supervision withholds medius/minimus. Their results answer different information-budget questions and must not be conflated.
- Automatic attachment candidates, clipped acquisition FOV, source atlas reconstruction fallbacks, local validity gates and final non-differentiable collision corrections limit interpretation. Candidate targets are fixed pre-optimizer. Endpoint topology equality does not establish a continuous diffeomorphism.
''')
    (directory/'figure-catalog.md').write_text('''# Figure catalog

## figures/synthesis_dice_comparison.png

Purpose: compare information budgets and baseline transfer on a fixed clinical pair. X: five anatomy groups; Y: native-grid structure-macro Dice, range 0–1. Four colors: unregistered, local TPS, weak, full. No error bars: there is only one pair. Caption must disclose N=1, shared bones, bilateral macro scores and held-out medius/minimus in weak mode. Interpretation: full muscle fitting has the highest values here; weak deep-layer recovery remains imperfect. Check: no population significance claim, no unlabeled target used by weak optimizer.

## figures/bone_precision_breakdown.png

Purpose: prevent macro means from hiding a per-bone miss. X: native-grid Dice (axis starts at 0.75 to resolve differences); Y: seven target bones. Dashed line: 0.88 goal. Colors identify below-threshold right hip. Labels carry exact DSC to four decimals; no error bars (N=1). Caption must name the truncated x-axis and right hip failure. Interpretation: macro target passes, universal per-bone target fails. Next check: unseen subjects and right-hip surface correspondence/FOV analysis.
''')
    print(json.dumps({'analysis_directory':str(directory), 'figures':2, 'independent_pairs':1, 'inferential_statistics':False}))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    analyze(parser.parse_args().self_test)
