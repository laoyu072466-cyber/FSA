"""G0 engineering forecast from full-training gradient and training-only timing measurements."""
import math
from shared import *

def main():
    locked();r=csvrows(ROOT/"FULL_TRAIN_OBJECTIVE.csv");prox=load(ROOT/"COST_PROXIES.json");cg=load(ROOT/"CAPACITY.json")
    groups=load(ROOT/"GROUP_MANIFEST.json")["records"]
    fitR=sum(float(v["wall_s"])*200 for v in r if v["arm"] in ("R","Q"))
    fitM=sum(float(v["wall_s"])*20 for v in r if v["arm"] in ("MS","SetMLP"))
    # Upper-bound extra MLP optimizer work with an explicit allowance per 32-question
    # update; no optimizer step is measured or executed during G0.
    cc=load(ROOT/"TRAIN_COVERAGE.json")
    max_updates=sum(cc[d]["active_question_batches"]*20*2*3 for d in ("gsm8k","math"))
    opt_allow=max_updates*.008
    dev=target=whole=mech=0.;output_budget={}
    for row in prox["train_only_forward"]:
        t=row["seconds_per_group"];d=row["domain"]
        ng=groups[d+"_val"]["groups"];nq=groups[d+"_val"]["questions"]
        dev+=(ng+2*nq)*(sum(t[k]*20 for k in ("MS","SetMLP"))+t["R"]+t["Q"])
        for pool in (("GSM8K_FIXED","SVAMP_OOD") if d=="gsm8k" else ("MATH_FIXED",)):
            ng=groups[pool]["groups"];nq=groups[pool]["questions"]
            target+=ng*sum(t[k] for k in ARMS);whole+=2*nq*sum(t[k] for k in ARMS);mech+=ng*t["mechanism"]
    boot=sum(prox["synthetic_bootstrap_10000_by_pool"].values())*3
    evalpass=target+whole+mech+boot
    estimate=fitR+fitM+opt_allow+dev+2*evalpass
    nG=118250;nT=sum(COUNTS[v][1] for v in POOLS);nQ=sum(COUNTS[v][0] for v in POOLS)
    output_budget.update(r9_scores_12x_float64=nG*8*12*8,full_question_scores_12x_float64=nT*12*8,
      three_mechanism_margins_max16_pairs_x3sources=nG*16*3*3*8,question_draw_counts_uint16=nQ*10000*2,
      stats_draws_tables_and_effects=64*2**20,all_manifests_coverage_and_logs=60*2**20,optimization_paths_and_snapshots=64*2**20,
      pairs_masks_and_strata_work_output=64*2**20,extra_space_for_reproduction=64*2**20)
    save("RESOURCE_FORECAST.json",dict(actual_zero_step_full_objective_calls=len(r),max_convex_objective_calls=2*2*3*200,max_mlp_epochs=2*2*3*20,
       max_mlp_optimizer_updates=max_updates,cpu_wall_limit_s=None,stage_time_estimates_s=dict(convex_fits_at_200_calls=fitR,mlp_20_epochs_data_and_gradient=fitM,
       mlp_optimizer_allowance_not_measured=opt_allow,dev_r9_and_full=dev,official_test_r9=target,full_question_pair=whole,mechanism=mech,bootstrap=boot,independent_target_and_bootstrap_replay=evalpass),
       modeled_total_s=estimate,planning_estimate_with_margin_s=1.65*estimate+180,conservative_output_bytes=sum(output_budget.values()),output_item_bytes=output_budget,
       conservative_nonfile_memory_bytes=cg["projected_nonfile_total_bytes"],memory_cap_bytes=cg["memory_bytes"],note="Planning estimate from TRAIN and synthetic compute only, not a bound or measured runtime for G1/G2. Convex convergence within 200 calls remains unverified."))
    check(sum(output_budget.values())<2**30,"output estimate")
if __name__=="__main__":main()
