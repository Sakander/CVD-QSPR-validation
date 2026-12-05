"""Regenerate final manuscript Figures 2--9 from saved numerical results; never fit models."""
from pathlib import Path
import argparse, ast, json, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results-dir',type=Path,required=True)
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
RUN=args.results_dir.resolve()
FIGS=args.output_dir.resolve()
FIGS.mkdir(parents=True,exist_ok=True)
ART=RUN/'manuscript_artifacts'
props = ['LogP', 'PSA', 'MW', 'Rot_Bonds', 'Polar', 'tPSA', 'CLogP', 'CMR', 'LogS']
display = {p: p.replace('_', '-') for p in props}
units_plot = {'LogP':'dimensionless', 'PSA':'Å²', 'MW':'g mol⁻¹', 'Rot_Bonds':'bond count',
              'Polar':'Å³', 'tPSA':'Å²', 'CLogP':'dimensionless', 'CMR':'cm³ mol⁻¹',
              'LogS':'log₁₀[S/(mol L⁻¹)]'}
units_tex = {'LogP':'dimensionless', 'PSA':r'\AA$^2$', 'MW':r'g\,mol$^{-1}$',
             'Rot_Bonds':'bond counts', 'Polar':r'\AA$^3$', 'tPSA':r'\AA$^2$',
             'CLogP':'dimensionless', 'CMR':r'cm$^3$\,mol$^{-1}$',
             'LogS':r'$\log_{10}[S/(\mathrm{mol\,L^{-1}})]$'}
summary = pd.read_csv(ART / 'tables/Table03_descriptor_summary.csv')
best = pd.read_csv(RUN / 'linear_regressions/descriptive_fitting_equations.csv').set_index('Property')
stats = pd.read_csv(RUN / 'linear_regressions/all_117_regression_statistics.csv')
residuals = pd.read_csv(RUN / 'linear_regressions/all_regression_residuals.csv')
validation = pd.read_csv(RUN / 'linear_regressions/selected_SLR_validation.csv')
reference = pd.read_csv(ART / 'tables/all_reference_fitted_values.csv')
reference['Drug'] = reference.Drug.str.strip().replace({'Nebivolol hydrochloride':'Dexnebivolol'})
reference = reference.set_index('Drug')
raw = pd.read_csv(ART / 'input_worksheets/100_Drugs_13_Indices_Sheet1.csv')
raw['Drug'] = raw.Drug.str.strip().replace({'Nebivolol hydrochloride':'Dexnebivolol'})
model = raw.loc[raw.CID.ne(358641)].set_index('Drug').loc[reference.index]
assert len(model) == len(reference) == 99
features = summary.Descriptor.tolist()
correlations = pd.read_csv(RUN / 'descriptor_audit/row_weighted99_correlation.csv', index_col=0)
unique_corr = pd.read_csv(RUN / 'descriptor_audit/unique_identity98_correlation.csv', index_col=0)
assert (correlations - unique_corr).abs().to_numpy().max() < .001

# Figures use the same saved descriptive fits and reference values, not new validation fits.
plt.rcParams.update({'font.family':'DejaVu Sans','axes.titlesize':14,'axes.labelsize':13,
                     'xtick.labelsize':11,'ytick.labelsize':11,'pdf.fonttype':42,'ps.fonttype':42})
figure_checks=[]
for p in props:
    row=best.loc[p]; desc=row.Descriptor
    x=model[desc].to_numpy(float); y=reference[p+'_reference'].to_numpy(float)
    r=np.corrcoef(x,y)[0,1]
    assert abs(r-row.r)<1e-10
    assert abs(1-np.sum((y-(row.intercept+row.slope*x))**2)/np.sum((y-y.mean())**2)-row.R2_fit)<1e-10
    name='Rot-Bond' if p=='Rot_Bonds' else p
    fig,ax=plt.subplots(figsize=(6.4,4.9))
    ax.scatter(x,y,s=42,color='#1f77b4',alpha=.78,label='Data points',edgecolor='white',linewidth=.35)
    xs=np.linspace(x.min(),x.max(),200)
    ax.plot(xs,row.intercept+row.slope*xs,color='red',linewidth=2,label='OLS fit')
    desc_title=desc.replace('Randic','Randić')
    ax.set_title(f'{display[p]} vs {desc_title} (largest |r|)')
    ax.set_xlabel(desc_title);ax.set_ylabel(f'{display[p]} ({units_plot[p]})')
    ax.text(.03,.97,f'r = {r:.4f}\nR² fit = {row.R2_fit:.4f}',transform=ax.transAxes,
            va='top',fontsize=12,bbox=dict(facecolor='white',edgecolor='.55',boxstyle='round,pad=.3'))
    ax.legend(loc='lower right',fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS/f'{name}.png',dpi=300)
    fig.savefig(FIGS/f'{name}.pdf')
    plt.close(fig)
    figure_checks.append({'file':name+'.png','Property':p,'Descriptor':desc,'r':float(r),'R2_fit':float(row.R2_fit)})
    # Preserve the existing simple blue ranking-bar style.
    rstats=stats[stats.Property==p].set_index('Descriptor').loc[features]
    order=np.argsort(np.abs(rstats.r.to_numpy()),kind='stable')[::-1]
    fig,ax=plt.subplots(figsize=(6.9,4.9))
    names=np.array(features)[order]
    ax.barh(np.arange(13),np.abs(rstats.r.to_numpy())[order],color='#1f77b4')
    ax.set_yticks(np.arange(13));ax.set_yticklabels([n.replace('Randic','Randić') for n in names])
    ax.invert_yaxis();ax.set_xlim(0,1)
    ax.set_title(f'Absolute Pearson correlation ranking for {display[p]}')
    ax.set_xlabel('Absolute Pearson correlation, |r|');ax.set_ylabel('Topological indices')
    fig.tight_layout()
    name='Rot-Bonds' if p=='Rot_Bonds' else p
    fig.savefig(FIGS/f'FeatureImportance-{name}.png',dpi=300)
    fig.savefig(FIGS/f'FeatureImportance-{name}.pdf')
    plt.close(fig)

# Figure 4 retains its original radar form and now uses audited signed correlations.
fig,ax=plt.subplots(figsize=(9.6,7.9),subplot_kw={'projection':'polar'})
angles=np.linspace(0,2*np.pi,len(features),endpoint=False)
closed=np.r_[angles,angles[0]]
colors=['#1f77b4','#ff7f0e','#2ca02c','#9467bd','#8c564b','#e377c2','#7f7f7f','#bcbd22','#17becf']
for p,c in zip(props,colors):
    vals=stats[stats.Property==p].set_index('Descriptor').loc[features,'r'].to_numpy()
    ax.plot(closed,np.r_[vals,vals[0]],label=display[p],color=c,linewidth=1.8,
            linestyle='--' if p=='CMR' else '-',zorder=3 if p=='CMR' else 2)
ax.set_xticks(angles)
radarlabels=['R',r'$R_{-0.319}$',r'$M_1$',r'$M_2$','GA','AG','AZ','H','SO','F','ESO','SCI',r'$SCI_{-0.553}$']
ax.set_xticklabels(radarlabels,fontsize=11)
ax.tick_params(axis='x',pad=8);ax.set_ylim(-1,1)
ax.set_yticks(np.arange(-1,1.01,.25));ax.set_yticklabels([f'{v:.2f}' for v in np.arange(-1,1.01,.25)],fontsize=9)
ax.set_rlabel_position(12);ax.set_facecolor('#f1ede4')
ax.legend(loc='upper left',bbox_to_anchor=(1.13,1.05),fontsize=10)
fig.subplots_adjust(left=.08,right=.75,top=.96,bottom=.06)
fig.savefig(FIGS/'Correlation.png',dpi=300)
fig.savefig(FIGS/'Correlation.pdf')
plt.close(fig)


disp=display
fit=pd.read_csv(RUN/'final_summary.csv').set_index(['Property','Model'])
nested=pd.read_csv(RUN/'nested_summary.csv').set_index(['Property','Model'])
hold=pd.read_csv(RUN/'holdout_summary.csv').set_index(['Property','Model'])
perm=pd.read_csv(RUN/'permutation_summary.csv').set_index(['Property','Model'])
repeats=pd.read_csv(RUN/'repeated_holdout/summary.csv').set_index(['Property','Model'])
scaffold=pd.read_csv(RUN/'scaffold_validation/summary.csv').set_index(['Descriptor_set','Property','Model'])
conv=pd.read_csv(RUN/'conventional_descriptor_benchmark/nested_summary.csv').set_index(['Property','Model'])
paired=pd.read_csv(RUN/'conventional_descriptor_benchmark/paired_comparison.csv')
domain=pd.read_csv(RUN/'applicability_domain/domain_performance.csv')
manifest=json.loads((RUN/'run_manifest.json').read_text())
assert manifest['rows']==99 and manifest['identity_groups']==98 and manifest['train_rows']==78 and manifest['test_rows']==21
def arch(p):
    v=ast.literal_eval(fit.loc[(p,'ANN'),'params'])['hidden_layer_sizes']
    return '('+', '.join(str(x) for x in v)+')'
def interval(r,k):return f'${r[k]:.4f}\\;[{r[k+"_CI_low"]:.4f}, {r[k+"_CI_high"]:.4f}]$'
def ci(r,k='R2'):return f'$[{r[k+"_CI_low"]:.4f}, {r[k+"_CI_high"]:.4f}]$'

# Recreate Figures 5-9 directly from the saved results; no models are refitted.
plt.rcParams.update({'font.family':'DejaVu Sans','axes.labelsize':12,'axes.titlesize':14,
    'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'ps.fonttype':42})
def save(fig,name):
    fig.savefig(FIGS/(name+'.png'),dpi=300)
    fig.savefig(FIGS/(name+'.pdf'))
    plt.close(fig)
for family,name in [('ANN','ANN-scatter'),('SVR','SVR-scatter')]:
    fig,ax=plt.subplots(figsize=(8,6))
    xs=[fit.loc[(p,family),'R2_fit'] for p in props]
    ys=[nested.loc[(p,family),'R2'] for p in props]
    ax.scatter(xs,ys,s=62,color='#1f77b4',edgecolor='white',linewidth=.5,zorder=3)
    offsets={'LogP':(7,4),'PSA':(7,4),'MW':(9,-19),'Rot_Bonds':(-66,-5),'Polar':(-4,20),
             'tPSA':(7,4),'CLogP':(7,4),'CMR':(-56,2),'LogS':(7,4)} if family=='ANN' else {
             'LogP':(7,3),'PSA':(7,-18),'MW':(7,-14),'Rot_Bonds':(-63,-10),'Polar':(7,5),
             'tPSA':(7,8),'CLogP':(7,3),'CMR':(7,3),'LogS':(7,3)}
    for p,x,y in zip(props,xs,ys):
        offset=offsets[p]
        ax.annotate(disp[p],(x,y),xytext=offset,textcoords='offset points',fontsize=10,
                    arrowprops=dict(arrowstyle='-',lw=.5,color='.45') if family=='ANN' and p in ['MW','Polar','CMR'] else None)
    ax.axhline(0,color='gray',linestyle='--',linewidth=1)
    ax.set_xlim(min(xs)-.06,max(xs)+.09);ax.set_ylim(min(-.18,min(ys)-.06),1.065 if family=='ANN' else .94)
    ax.set_xlabel(r'Full-data fitting $R^2_{\mathrm{fit}}$')
    ax.set_ylabel(r'Nested identity-grouped $Q^2$')
    ax.set_title(f'{family}: fitting and nested validation')
    fig.tight_layout();save(fig,name)
fig,ax=plt.subplots(figsize=(10,5.5));x=np.arange(9);w=.36
for m,color,offset in [('ANN','#1f77b4',-w/2),('SVR','#ff7f0e',w/2)]:
    vals=[nested.loc[(p,m),'R2'] for p in props];ax.bar(x+offset,vals,width=w,label=m,color=color)
ax.axhline(0,color='.3',lw=1);ax.set_xticks(x);ax.set_xticklabels([disp[p] for p in props],rotation=35,ha='right')
ax.set_ylim(-.2,1.06);ax.set_ylabel(r'Nested identity-grouped $Q^2$');ax.set_xlabel('Computational response variable')
ax.legend(title='Model');fig.tight_layout();save(fig,'ANN-vs-SVR')
fig,axes=plt.subplots(2,2,figsize=(12,8))
for ax,key,title in zip(axes.ravel(),['R2_fit','R2','RMSE','MAE'],
    [r'Full-data fitting $R^2_{\mathrm{fit}}$',r'Nested $Q^2$','Nested RMSE','Nested MAE']):
    source=fit if key=='R2_fit' else nested
    arr=np.array([[source.loc[(p,m),key] for p in props] for m in ['ANN','SVR']])
    im=ax.imshow(arr,aspect='auto',cmap='coolwarm');fig.colorbar(im,ax=ax,shrink=.75,pad=.025)
    for (i,j),v in np.ndenumerate(arr):
        ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=9,color='black')
    ax.set_xticks(range(9));ax.set_xticklabels([disp[p] for p in props],rotation=45,ha='right',fontsize=9)
    ax.set_yticks([0,1]);ax.set_yticklabels(['ANN','SVR']);ax.set_title(title)
fig.tight_layout(rect=(0,.045,1,1))
fig.text(.5,.015,'RMSE/MAE retain property-specific units; compare errors within the same property only.',ha='center',fontsize=10)
save(fig,'Heatmap')

fig,ax=plt.subplots(figsize=(10,10));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
ax.text(.5,.975,'99 modelling records / 98 identity groups',ha='center',va='top',fontsize=17,fontweight='bold')
ax.text(.5,.94,'Co-trimoxazole excluded; Allisartan/Losartan grouped',ha='center',va='top',fontsize=12)
boxes=[(.665,.245,'Stage 1: Inner model selection (within every outer training set)',[
    'Grouped five-fold CV of unique training identities; shuffled with seed 42',
    'Fit StandardScaler only on inner training folds',
    'ANN: (4), (8), (8, 4); SVR: RBF kernel and prespecified grid',
    'Select by pooled inner CV score; refit on the outer training set']),
    (.355,.255,'Stage 2: Internal predictive evaluation',[
    '98 outer identity-group LOOCV folds',
    'Seed-42 hold-out: 78 training / 21 test records (78 / 20 groups)',
    '20 grouped hold-outs (seeds 42-61); five scaffold-separated folds',
    'Matched splits for 13 topological and 13 conventional descriptors',
    'Test identities are excluded; scaffold folds also exclude test scaffolds']),
    (.075,.225,'Stage 3: Robustness, uncertainty, and domain reporting',[
    '50 group-wise Y-randomizations: matched nested five-fold CV (topological)',
    '2,000 paired group bootstrap draws; fixed predictions, no refitting',
    'Scaffold intervals resample scaffold groups',
    'Training-only five-neighbour descriptor-domain flags; no records removed'])]
for (y,h,title,lines),face,edge in zip(boxes,['#e9f2fb','#eaf7f0','#fff1e5'],['#32628a','#338251','#b46a20']):
    ax.add_patch(FancyBboxPatch((.035,y),.93,h,boxstyle='round,pad=.012',facecolor=face,edgecolor=edge,linewidth=1.8))
    ax.text(.5,y+h-.032,title,ha='center',va='top',fontsize=13,fontweight='bold',color=edge)
    for j,line in enumerate(lines):ax.text(.072,y+h-.078-j*.035,'• '+line,ha='left',va='top',fontsize=11)
ax.add_patch(FancyArrowPatch((.5,.65),(.5,.62),arrowstyle='-|>',mutation_scale=22,color='#32628a',linewidth=1.8))
ax.add_patch(FancyArrowPatch((.5,.34),(.5,.31),arrowstyle='-|>',mutation_scale=22,color='#32628a',linewidth=1.8))
ax.text(.5,.025,'Stage 1 is repeated within Stage 2 and each Stage 3 randomized evaluation.',ha='center',fontsize=11)
fig.tight_layout();save(fig,'Pipeline')


print('Regenerated 24 PNG/PDF pairs from saved values; no model fits.')
