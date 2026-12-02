"""Recompute existing seed endpoints only; no environment, torch, model or inference.

Uses two pre-existing small text records checked in the preceding reassessment.
No extraction of archive to disk, no weights, no new data collection.
"""
import hashlib
import io
import json
import pathlib
import tarfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
PARENT = ROOT.parent
METRICS = {
    'safety_mc_gamma09': 'discounted_start_cost',
    'safety_total_cost': 'day_total_depth_cost',
    'bus_time_violation_frequency': 'violation_rate',
    'cvar90_voltage_cost': 'cvar90',
    'active_loss_mw_mean_normal_pf': 'loss_mw',
    'executed_q_mvar_device_delta_l1_sum': 'actual_delta_q',
}
BUDGET = 0.0011929982555374692


def read_endpoint(sid, manifest):
    row = manifest.loc[sid]
    if pd.notna(row['member']):
        with tarfile.open(row['local_path'], 'r:*') as archive:
            raw = archive.extractfile(row['member']).read()
    else:
        raw = pathlib.Path(row['local_path']).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == row['sha256'], (sid, digest, row['sha256'])
    return pd.read_csv(io.BytesIO(raw)), {
        'source_id': sid, 'path': row['local_path'],
        'member': None if pd.isna(row['member']) else row['member'],
        'sha256': digest,
    }


def main():
    for name in ['tables', 'figures', 'evidence']:
        (ROOT/name).mkdir(exist_ok=True, parents=True)
    manifest = pd.read_csv(PARENT/'tables/source_manifest.csv').set_index('source_id')
    means, pairs, summaries, mode_pairs, provenance = [], [], [], [], []
    for rnd, sid, base in [('R3', 'E014', 'ANCHOR000'), ('R4', 'E017', 'SINGLE_ANCHOR')]:
        source, record = read_endpoint(sid, manifest)
        provenance.append(record)
        data = source[(source['split']=='holdout') & (source['condition']=='nominal')
                      & source['mode'].isin(['deterministic', 'stochastic'])].copy()
        assert data['scientific_valid'].all()
        assert (data['epoch'] == 200).all()
        assert not data.duplicated(['candidate_id', 'mode', 'seed']).any()
        assert set(data.groupby(['candidate_id', 'mode']).size()) == {3}
        # Each endpoint already averages its scenes/replicates; independent n = 3 training seeds.
        data = data.rename(columns=METRICS)
        for (candidate, mode), group in data.groupby(['candidate_id', 'mode']):
            row = {'round':rnd, 'candidate':candidate, 'mode':mode,
                   'n_training_seeds':len(group), 'scene_count_per_seed':int(group.scene_count.iloc[0])}
            for metric in METRICS.values(): row[metric] = group[metric].mean()
            row['day_mean_depth'] = row['day_total_depth_cost']/96
            row['evaluation_mc_to_training_budget'] = row['discounted_start_cost']/BUDGET
            means.append(row)
            if candidate != base:
                reference = data[(data.candidate_id==base) & (data['mode']==mode)].set_index('seed')
                for seed, trial in group.set_index('seed').iterrows():
                    ref = reference.loc[seed]
                    for metric in METRICS.values():
                        pairs.append({'round':rnd, 'candidate':candidate, 'base':base, 'mode':mode,
                                      'seed':int(seed), 'metric':metric, 'base_value':ref[metric],
                                      'candidate_value':trial[metric], 'absolute_delta':trial[metric]-ref[metric],
                                      'relative_delta_pct':100*(trial[metric]/ref[metric]-1) if ref[metric]!=0 else np.nan})
                for metric in METRICS.values():
                    vals=[p for p in pairs if p['round']==rnd and p['candidate']==candidate and p['mode']==mode and p['metric']==metric]
                    base_mean=np.mean([p['base_value'] for p in vals]); new_mean=np.mean([p['candidate_value'] for p in vals])
                    summaries.append({'round':rnd, 'candidate':candidate, 'base':base, 'mode':mode,
                                      'metric':metric, 'n_training_seeds':len(vals), 'base_mean':base_mean,
                                      'candidate_mean':new_mean, 'absolute_delta':new_mean-base_mean,
                                      'relative_delta_pct':100*(new_mean/base_mean-1) if base_mean!=0 else np.nan,
                                      'seeds_lower':sum(p['absolute_delta']<0 for p in vals),
                                      'worst_seed_relative_pct':max(p['relative_delta_pct'] for p in vals)})
        for (candidate, seed), group in data.groupby(['candidate_id','seed']):
            group=group.set_index('mode')
            for metric in METRICS.values():
                det,sto=group.loc['deterministic',metric],group.loc['stochastic',metric]
                mode_pairs.append({'round':rnd,'candidate':candidate,'seed':int(seed),'metric':metric,
                                   'deterministic':det,'stochastic':sto,'ratio_stochastic_to_deterministic':sto/det if det else np.nan})
    means=pd.DataFrame(means); pairs=pd.DataFrame(pairs); summaries=pd.DataFrame(summaries)
    means.to_csv(ROOT/'tables/holdout_mode_means.csv',index=False)
    pairs.to_csv(ROOT/'tables/within_round_seed_pairs.csv',index=False)
    summaries.to_csv(ROOT/'tables/within_round_summary.csv',index=False)
    pd.DataFrame(mode_pairs).to_csv(ROOT/'tables/execution_mode_seed_pairs.csv',index=False)
    wide=pairs.pivot(index=['round','candidate','base','mode','seed'],columns='metric',values='absolute_delta').reset_index()
    wide['start_lower_day_depth_higher']=(wide.discounted_start_cost<0)&(wide.day_total_depth_cost>0)
    wide['start_lower_cvar_higher']=(wide.discounted_start_cost<0)&(wide.cvar90>0)
    wide.to_csv(ROOT/'tables/proxy_sign_conflicts.csv',index=False)

    # Algebraic example only, NOT an estimate of the actual policy gradient or replay distribution.
    t=np.arange(96); gamma=.9
    start=gamma**t; uniform=np.ones(96); avg_returns=(1-gamma**(t+1))/(1-gamma)
    weights=pd.DataFrame({'t':t,'normalized_start_discount_weight':start/start.sum(),
                          'normalized_weight_in_uniform_average_of_all_returns':avg_returns/avg_returns.sum(),
                          'uniform_day_weight':uniform/96})
    weights.to_csv(ROOT/'tables/algebraic_time_weights.csv',index=False)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(8.8,4.5))
    ax.plot(t,weights.iloc[:,1],label='Start-return discount weights, gamma=0.9')
    ax.plot(t,weights.iloc[:,2],label='Algebra: uniformly average all time-to-go returns')
    ax.plot(t,weights.iloc[:,3],ls='--',label='Whole-day uniform weights')
    ax.set(xlabel='Time step in a 96-step day',ylabel='Normalized coefficient on fixed-trajectory cost')
    ax.set_title('Value-sum algebra does not measure the Actor gradient',loc='left',weight='bold')
    ax.legend(frameon=False);fig.tight_layout();fig.savefig(ROOT/'figures/time_weight_counterexample.png',dpi=180);plt.close(fig)
    focus=summaries[(summaries['round']=='R4') & (summaries.candidate=='SINGLE_S_INDEPENDENT')]
    if len(focus)==0:
        raise AssertionError('Candidate naming changed; inspect input')
    metrics=['discounted_start_cost','day_total_depth_cost','violation_rate','cvar90','loss_mw','actual_delta_q']
    labels=['Start discounted\ncost','Whole-day\ndepth cost','Violation\nrate','CVaR90','Grid\nloss','Actual\ndelta Q']
    fig,ax=plt.subplots(figsize=(10,4.8)); x=np.arange(len(metrics))
    for j,(mode,color) in enumerate([('deterministic','#b44c43'),('stochastic','#39799f')]):
        values=focus[focus['mode']==mode].set_index('metric').loc[metrics,'relative_delta_pct'].to_numpy()
        bars=ax.bar(x+(j-.5)*.36,values,.36,label=mode,color=color)
        ax.bar_label(bars,fmt='%+.2f',fontsize=8,padding=3)
    ax.axhline(0,color='#666',lw=.8);ax.set_xticks(x,labels);ax.set_ylabel('Relative change vs SINGLE_ANCHOR (%)')
    ax.set_title('R4 holdout: independent Safety vs matched Single anchor (3 seeds)',loc='left',weight='bold',fontsize=11)
    ax.legend(frameon=False);ax.set_ylim(-17,11);fig.tight_layout();fig.savefig(ROOT/'figures/r4_policy_objective_conflict.png',dpi=180);plt.close(fig)
    checks={'source_hash_checks':len(provenance),'source_hashes_passed':True,
            'unique_seed_pairs':len(wide),'metric_seed_rows':len(pairs),
            'means_rows':len(means),'summary_rows':len(summaries),
            'no_training_or_inference':True,'data_unit':'scene-aggregated training seed endpoint',
            'input_sources':provenance,'budget_ratio_scope':'evaluation only; cannot infer training dual activity',
            'algebra_scope':'fixed-trajectory scalar value-sum coefficients; not actor gradients'}
    (ROOT/'evidence/numeric_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2),encoding='utf-8')
    print(focus.to_string(index=False));print('\nSEED CONFLICTS\n',wide[(wide['round']=='R4') & (wide.candidate=='SINGLE_S_INDEPENDENT')].to_string(index=False))


if __name__=='__main__': main()
