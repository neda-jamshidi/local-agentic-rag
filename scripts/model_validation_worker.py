#!/usr/bin/env python3
"""One sequential, local Phase3C generation worker."""
import argparse
import json
from pathlib import Path
import sys
import time
import traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from local_rag.core.artifacts import configure_offline,read_json,write_json
from local_rag.model_validation import generate
from local_rag.core.observability import event, exception, log_context

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():p.error('Existing result will not be overwritten')
 configure_offline(ROOT);start=time.perf_counter()
 payload={}
 try:
  payload=read_json(a.input)
  result={'status':'ok',**generate(ROOT,payload)}
 except Exception as exc:
  with log_context(sensitive_values=(payload.get("question", ""),) if isinstance(payload,dict) else ()):
   exception("worker.failed", exc, stage="generate")
  result={'status':'error','error_type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc()}
  for key in ['worker_observation','model_metrics','request_observation']:
   if getattr(exc,key,None) is not None:result[key]=getattr(exc,key)
 result.update(stage='generate',worker_seconds=time.perf_counter()-start);write_json(a.output,result,immutable=True)
 event('worker.result', stage='generate', status=result['status'], duration_ms=result['worker_seconds']*1000)
 print(json.dumps({'status':result['status'],'worker_seconds':result['worker_seconds']}),flush=True)
 return 0 if result['status']=='ok' else 1
if __name__=='__main__':raise SystemExit(main())
