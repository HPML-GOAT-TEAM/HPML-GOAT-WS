"""Build internal research discussion brief from simulator-generated records.

Not intended as a university course deliverable. Authors must independently
write any final course analysis, as noted in the supplied colleague report.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,KeepTogether,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import inch

HERE=Path(__file__).resolve().parent
OUT=HERE/'contextual_allocation_internal_brief.pdf'
R=HERE/'results'
data=json.loads((R/'study_results.json').read_text())
BLUE=colors.HexColor('#1f3753');MID=colors.HexColor('#385f77');FAINT=colors.HexColor('#e9eff3')
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='ReportTitle',parent=styles['Title'],fontName='Helvetica-Bold',fontSize=16.8,leading=20,textColor=BLUE,spaceAfter=8))
styles.add(ParagraphStyle(name='SectionX',parent=styles['Heading2'],fontSize=11.4,leading=14,spaceBefore=13,spaceAfter=5,textColor=BLUE))
styles.add(ParagraphStyle(name='BodyX',parent=styles['BodyText'],fontSize=9,leading=13,spaceAfter=6))
styles.add(ParagraphStyle(name='TinyX',parent=styles['BodyText'],fontSize=7.6,leading=10,spaceAfter=3))
styles.add(ParagraphStyle(name='CaptionX',parent=styles['BodyText'],fontSize=7.4,leading=10,textColor=MID,spaceAfter=6))
styles.add(ParagraphStyle(name='WarnX',parent=styles['BodyText'],fontSize=8.8,leading=12,textColor=colors.HexColor('#744624'),spaceAfter=5))
styles.add(ParagraphStyle(name='FootX',parent=styles['Normal'],fontSize=7.2,textColor=MID,alignment=TA_CENTER))
styles.add(ParagraphStyle(name='CodeX',fontName='Courier',fontSize=8,leading=10))

def p(s,typ='BodyX'):return Paragraph(s,styles[typ])
def sec(s):story.append(p(s,'SectionX'))
def para(s):story.append(p(s))
def figure(filename,caption,w=6.5):
    from PIL import Image as PIL
    im=PIL.open(R/filename)
    h=w*im.height/im.width
    story.append(Image(str(R/filename),width=w*inch,height=h*inch))
    story.append(p(caption,'CaptionX'))
def tab(rows,widths=None):
    t=Table(rows,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([
        ('BACKGROUND',(0,0),(-1,0),FAINT),('TEXTCOLOR',(0,0),(-1,0),BLUE),
        ('FONTNAME',(0,0),(-1,0),'Helvetica-Bold'),('LINEBELOW',(0,0),(-1,0),0.6,MID),
        ('BOTTOMPADDING',(0,0),(-1,0),6),('TOPPADDING',(0,0),(-1,0),6),
        ('VALIGN',(0,0),(-1,-1),'TOP'),('FONTSIZE',(0,0),(-1,-1),8.1),
        ('BOTTOMPADDING',(0,1),(-1,-1),4),('TOPPADDING',(0,1),(-1,-1),4),
        ('LINEBELOW',(0,1),(-1,-1),.23,colors.HexColor('#c8d0d6')),
    ]))
    story.append(t)
    story.append(Spacer(1,8))

def footer(canvas,doc):
    canvas.saveState()
    w,h=doc.pagesize
    canvas.setStrokeColor(colors.HexColor('#d6dee5'));canvas.line(0.8*inch,0.63*inch,w-0.8*inch,0.63*inch)
    canvas.setFont('Helvetica',7);canvas.setFillColor(MID)
    canvas.drawString(.82*inch,.45*inch,'INTERNAL RESEARCH DISCUSSION AID  |  SYNTHETIC CPU STUDY')
    canvas.drawRightString(w-.82*inch,.45*inch,str(doc.page))
    canvas.restoreState()

story=[]
story.append(p('After overlap, what can we optimize?','ReportTitle'))
story.append(p('Context-dependent fan-out allocation: independent probability study and eight-hour implementation handoff','BodyX'))
story.append(p('Prepared 17 December 2026  |  No GPU experiments performed for this study  |  K=7, V=32, M=24','TinyX'))
story.append(p('<b>Document status:</b> Technical discussion brief, modeled after the team report supplied for comparison. The reference report says the course bars AI-written final analysis. This document is <b>not</b> a course submission; the team must write its own final interpretation.','WarnX'))
sec('1. Motivation and relationship to existing work')
para('The supplied team report (17 Dec 2026, pp. 1-2) already benchmarked uniform, geometric and static-DP branch allocations in Qwen3-32B SSD, and its CPU replay evaluated the hit-rate ranking of those policies. It measured 105.0, 106.0 and 107.0 decode tok/s, respectively, for those three policies (same report, page 2). That existing study is the relevant baseline, not a novel result of the present code.')
para('The independent question here is narrower: <b>with a fixed, equal-cost branch budget, does an empirical context-conditioned distribution of verification outcomes justify a different allocation from geometric fan-out? And if not, is the larger gap in candidate token selection rather than branch counts?</b>')
sec('2. Mathematical model and what is implemented')
para('For a fixed sampled draft path c, let a_i(c)=min(1,p_i(x_i|c)/q_i(x_i|c)). The accepted-prefix weights are w_k(c)=[product_{i&lt;k} a_i(c)](1-a_k(c)) for k&lt;K, and w_K(c)=product_{i&lt;K} a_i(c).')
para('The rejected proposal at position k has a replacement token from the normalized residual r_k(t|c)=[p_k(t|c)-q_k(t|c)]_+/sum_u [p_k(u|c)-q_k(u|c)]_+. The all-accepted k=K outcome uses the target bonus distribution p_K. The draft ranks candidates t_(k,j)(c), excluding the draft token when k&lt;K.')
para('Define gain[k,j]=E_c[w_k(c) r_k(t_(k,j)(c)|c)]. With F_k draft-ranked candidates at position k, expected cache coverage is H(F)=sum_k sum_{j&lt;F_k} gain[k,j]. The exact prefix-constrained integer DP maximizes H(F) subject to sum_k F_k=M. This is a cache-hit objective, not throughput or a dynamically deployable inference policy.')
sec('3. Software and verification')
tab([
    ['Component','Implementation / reproducibility'],
    ['Conditional probability model','contextual_allocation.py: p, q, sampled draft path, normalized residual, bonus, ranking'],
    ['Discrete optimization','Exact prefix DP; uniform; measured-weight geometric; constant-a geometric'],
    ['Context diagnostics','Draft entropy bucket allocator; inaccessible target-informed oracle upper bounds'],
    ['Trace adapter','trace_replay.py aligns versioned events and group-splits by prompt hash'],
    ['Tests','CPU pytest coverage is provided in test_*.py; run it in the current environment before citing a count'],
])
para('Validation includes Theorem-19-inspired residual examples, probability normalization, DP agreement with exhaustive search, Monte Carlo checks, deterministic seeds, and held-out request splitting in the trace adapter. None of these tests establishes real GPU exactness.')
sec('4. Experimental design')
para('Three independent synthetic runs, each with 2,400 training and 800 held-out contexts (K=7, V=32, M=24). The generator mixes peaked draft distributions with more diffuse ones. Training uses one sampled verifier outcome per context; evaluation uses analytical conditional coverage on shared held-out contexts.')

story.append(PageBreak())
sec('5. Results: synthetic context-aware allocation')
policies=[('Uniform','uniform'),('Geometric (constant a)','geometric_constant_a'),('Geometric (measured w)','geometric_measured_w'),('Colleague geometric list','colleague_geometric'),('Colleague static DP list','colleague_static_dp'),('Empirical prefix DP','empirical_prefix_dp'),('Draft-entropy buckets*','entropy_bucket_dp_diagnostic')]
rows=[['Policy','Mean coverage','Range across seeds']]
for name,key in policies:
    vv=[r['policy_means'][key] for r in data]
    rows.append([name,f'{np.mean(vv)*100:.2f}%',f'{min(vv)*100:.2f} - {max(vv)*100:.2f}%'])
tab(rows,[2.55*inch,1.25*inch,2.1*inch])
empirical_delta=100*(np.mean([r['policy_means']['empirical_prefix_dp'] for r in data])-np.mean([r['policy_means']['geometric_measured_w'] for r in data]))
para(f'In these synthetic contexts, empirical prefix DP is {empirical_delta:+.2f} percentage points above geometric allocation with measured w, averaged across the loaded runs. The draft-entropy bucket strategy is diagnostic only: it conditions the allocation on a draft-observable feature, but variable layouts are not supported by the current SSD GPU path.')
figure('figure1_policies.png','Fig. 1. Held-out conditional cache coverage by allocation. Every percentage in this figure is simulated, not measured Qwen or GPU throughput.',w=6.4)
allocation_summary='; '.join(f"seed {r['seed']}: {r['allocations']['empirical_prefix_dp']}" for r in data)
para(f'The learned static allocations are concentrated at k=0 and k=K ({allocation_summary}). This is a property of the synthetic generator, not a recommendation to use that fan-out on real workloads. In the colleague\'s GPU study, the different static DP list [6,5,3,3,2,2,1,2] performed best among the 24-slot lists tested.')

story.append(PageBreak())
sec('6. Why context matters')
figure('figure2_weights.png','Fig. 2. Mean simulated prefix-length weights versus capped geometric weights using one fitted acceptance rate. The bonus outcome k=K is visibly more common than the fitted constant-a model predicts.',w=6.4)
para('The synthetic mixture violates the single constant-acceptance-rate model: acceptance along a sampled path varies across positions and contexts. This difference explains why a global geometric approximation can be an imperfect predictor in this experiment. Whether the real Qwen verifier exhibits a comparable deviation must be measured, not inferred.')
figure('figure3_rank_gains.png','Fig. 3. Joint outcome probability mass indexed by accepted length k and draft-candidate rank j. The DP selects allocations by cumulative row gains, not by pooled token IDs.',w=6.35)

story.append(PageBreak())
sec('7. What the oracle bounds do and do not mean')
corrected_oracles='oracle_fixed_F_target_selection' in data[0]
ns=np.asarray([[
    r.get('oracle_fixed_F_draft_ranking',r.get('oracle_subset_prefix_dp')),
    r.get('oracle_fixed_F_target_selection',np.nan),
    r.get('oracle_joint_target_allocation_selection',r.get('oracle_context_free')),
] for r in data])
target_selection_text=(f'{ns[:,1].mean()*100:.2f}%' if corrected_oracles else 'Unavailable in archived schema')
tab([['Held-out first 64 contexts per seed','Mean expected hit'],
     ['Fixed empirical prefix DP',f'{ns[:,0].mean()*100:.2f}%'],
     ['Fixed F, target-informed candidate selection',target_selection_text],
     ['Joint target-informed allocation and selection',f'{ns[:,2].mean()*100:.2f}%']],
    [3.5*inch,2.0*inch])
para('The latter two bounds have access to full future target distributions and are <b>not deployable</b>. They never select using the realized recovery token. Holding F fixed isolates target-informed candidate selection; jointly changing F and candidates gives the broader target-informed bound.')
sec('8. Trace collection contract for the real SSD engine')
para('The trace contract uses separate prediction-created, cache-lookup, target-verification, and lifecycle events. Lookup events identify their prediction with explicit source verification-round and cache-epoch fields. Candidate rankings are captured before verification for every k. The adapter validates observed eligible hits under the logged allocation, reports lifecycle and missing-data exclusions, group-splits by prompt hash, and finds the optimal fixed allocation under the recorded rank-depth limit.')
para('The reference team report says the existing lowres CPU replay uses separate recorded draft-rank traces that were not committed to the repository at the time of writing (page 7). Without those files, this study cannot claim to evaluate empirical Qwen verification outcomes.')
sec('9. Eight-hour implementation / audit work plan')
tab([['Time','Action and decision gate'],
     ['0:00 - 1:30','Mathematics, accepted-prefix indexing, residual/bonus tests; freeze sampling policy.'],
     ['1:30 - 3:30','Calibration observations, held-out split, fixed-budget exact DP.'],
     ['3:30 - 5:00','Uniform / geometric / DP / oracle comparisons and reproducible figures.'],
     ['5:00 - 6:30','Prepare engine instrumentation for ranked candidate trace; validate request ID and data leakage.'],
     ['6:30 - 8:00','Audit limitations, choose next hypothesis, prepare team-authored interpretation outline.']],
    [1.2*inch,4.8*inch])

sec('10. Limitations and next research gate')
para('<b>Limits:</b> synthetic small-vocabulary distributions; fixed sampled draft paths; one-step cache coverage; equal branch cost; no GPU timing; no real target checkpoint; no online reallocation; no stochastic exactness verification in the production engine; no batch-size testing. Different F can change execution and numerical state in the actual engine. The estimated coverage therefore requires live validation.')
para('<b>Potential non-novelty:</b> the colleague already implemented a CPU replay and static DP; the paper itself discusses general hit-rate functions, and adaptive allocation overlaps with prior policy ideas. Treat this as a diagnostic and validation contribution until differentiated against the existing replay and related methods.')
para('<b>Next gate:</b> collect or recover real Qwen verification ranks and outcomes, calibrate on one prompt subset and evaluate on another, report cache-hit delta with uncertainty, then run equal-budget A100 comparisons with target wait, draft critical-path time and overall tokens/sec. If geometric is close to the empirical optimum but the token-selection oracle is distant, prioritize feasible candidate nomination. Otherwise assess static F reallocation.')

SimpleDocTemplate(str(OUT),pagesize=(8.5*inch,11*inch),rightMargin=.78*inch,leftMargin=.78*inch,
                  topMargin=.66*inch,bottomMargin=.82*inch,title='Context-aware SSD allocation: internal research brief',
                  author='Internal study - simulator-generated factual briefing').build(story,onFirstPage=footer,onLaterPages=footer)
print(OUT)
