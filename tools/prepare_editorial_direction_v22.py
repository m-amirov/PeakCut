"""Prepare autonomous V2.2 decisions on saved V2.1 benchmark plans, then use native replay.

Default is exact preflight only. No human/agent approval JSON editing required
for an explicitly authorized live Director result. Never overwrite baseline.
"""
from __future__ import annotations
import argparse
import copy
import json
from pathlib import Path
import sys

REPO=Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:sys.path.insert(0,str(REPO))
from studio import cinematic, editorial_direction_v21 as ed
from tools import replay_editorial_direction_v21 as replay
from tools.replay_subject_framing_v2 import OUTPUT_DIR_NAMES,get_options


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job-id',default='cin-fe3a4e9cfefd42')
    p.add_argument('--user',default='u_local')
    p.add_argument('--candidate-id',required=True,choices=sorted(OUTPUT_DIR_NAMES))
    p.add_argument('--output',type=Path,required=True,help='New review JSON; sibling .report.json stores preflight/status')
    p.add_argument('--allow-paid',action='store_true',help='Use existing saved budget/permission; default no call')
    args=p.parse_args()
    report_path=args.output.with_suffix('.report.json')
    if args.output.exists() or report_path.exists():p.error('refusing to overwrite review/report')
    root,baseline,plan,job,source,sha,scenes,events,info,counts=replay.load_context(args)
    saved=cinematic.normalize_options(job.get('effective_options') or job.get('options') or {})
    corrections=replay.read(root/'caption-display-corrections.json')
    if corrections.get('source_sha256')!=sha:raise ValueError('caption_correction_source_mismatch')
    options=get_options(root,job,plan,args.candidate_id,corrections)
    options.update(editorial_direction_v22_enabled=True, director_model=saved['director_model'],
        ai_mode='enabled' if args.allow_paid else 'disabled', director_budget_permission=bool(args.allow_paid and saved.get('director_budget_permission') is True),
        director_budget_usd=float(saved.get('director_budget_usd') or 0),
        ai_budget_usd=float(saved.get('director_budget_usd') or 0) if args.allow_paid and saved.get('director_budget_permission') is True else 0.0)
    # Preserve the same ledger as the original job, including batch sharing.
    if not job.get('dir'):job={**job,'dir':str(root)}
    if not job.get('ai_budget_ledger_path') and saved.get('batch_shared_ledger_path'):
        job={**job,'ai_budget_ledger_path':saved['batch_shared_ledger_path']}
    # Never clear local-only recovery, never create permission from --allow-paid.
    base=copy.deepcopy(plan)
    # A saved local-only recovery job must not make a provider call, but it
    # still has to support the free source-frame and budget preflight.  Keep
    # the persisted job unchanged and relax only this in-memory preflight
    # guard; an explicit --allow-paid run retains the recovery no-call fence.
    preflight_job = dict(job)
    if not args.allow_paid:
        preflight_job["recovery_local_only"] = False
    report=cinematic._maybe_prepare_editorial_v22(
        preflight_job,source,info,plan,options,scenes,events,report_path=report_path,
        request_artifact_path=args.output.with_suffix('.request.json'))
    direction=plan.get('editorial_direction_v21')
    if direction and not base.get('editorial_direction_v21'):
        review={'version':ed.VERSION,'candidate_id':args.candidate_id,'source_sha256':sha,
            'audio_contract_sha256':ed.audio_contract(base),'frame_counts':counts,
            'status':'SOURCE_REVIEW_DECLARED','proposals':(report.get('scope') or {}).get('packets',[]),
            'commands':direction['commands'],'direction':direction,'director_v22_report':str(report_path)}
        replay.write(args.output,review)
    print(json.dumps({'status':(report or {}).get('status'),'report':str(report_path),
                      'review':str(args.output) if args.output.is_file() else None},ensure_ascii=False))
    return 0 if not args.allow_paid or (report or {}).get('status') in {'DIRECTION_PREPARED','NO_SAFE_EDIT'} else 1

if __name__=='__main__':raise SystemExit(main())
