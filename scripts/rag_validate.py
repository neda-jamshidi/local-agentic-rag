#!/usr/bin/env python3
"""Phase3C local model candidates and bounded, source-verified fallback."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT)]
from local_rag.model_validation import run_model_rag,evaluate_model
from local_rag.generation.render import render_answer

def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__); modes=parser.add_subparsers(dest='command',required=True)
 for command in ['ask','evaluate']:
  sub=modes.add_parser(command)
  if command=='ask':sub.add_argument('--question',required=True);sub.add_argument('--text',action='store_true')
  sub.add_argument('--model',choices=['qwen25','qwen3'],default='qwen3');sub.add_argument('--output',type=Path,required=True)
  sub.add_argument('--extractive-only',action='store_true');sub.add_argument('--rerank',action='store_true')
  cache=sub.add_mutually_exclusive_group();cache.add_argument('--no-cache',action='store_true');cache.add_argument('--cache-only',action='store_true')
  sub.add_argument('--config',type=Path);sub.add_argument('--generation');sub.add_argument('--prompt-limit',type=int,default=1800);sub.add_argument('--output-tokens',type=int,default=350);sub.add_argument('--max-cards',type=int,default=8)
 args=parser.parse_args(argv)
 options={'model_alias':args.model,'extractive_only':args.extractive_only,'rerank':args.rerank,'use_cache':not args.no_cache,'cache_only':args.cache_only,'config_path':args.config,'generation_id':args.generation,'prompt_limit':args.prompt_limit,'output_tokens':args.output_tokens,'max_cards':args.max_cards}
 try:
  result=evaluate_model(ROOT,args.output,**options) if args.command=='evaluate' else run_model_rag(ROOT,args.question,args.output,**options)
  if getattr(args,'text',False):
   print(render_answer(result['answer']));print(f"Tempo totale: {result['end_to_end_seconds']:.3f} s\nArtefatti: {args.output.resolve()}")
  else:print(json.dumps(result,ensure_ascii=False,indent=2))
  return int(result.get('status')=='error' or (args.command=='evaluate' and result['completed_pipelines']!=result['questions']))
 except Exception as exc:print(json.dumps({'status':'error','error_type':type(exc).__name__,'message':str(exc)},ensure_ascii=False));return 1
if __name__=='__main__':raise SystemExit(main())
