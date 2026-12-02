"""Phase3C candidate generation with honest validation and bounded source display.

Quality review is an offline audit, not a same-model verdict or runtime release.
The historical Phase3B implementation and observations remain untouched.
"""
from __future__ import annotations
from pathlib import Path
import subprocess
import sys
import time
import traceback

from local_rag.core.artifacts import file_sha256,read_json,write_json
from local_rag.resource_pipeline import run_worker as baseline_worker
from local_rag.core.observability import event, exception, child_environment
from local_rag.retrieval.observability import sources, pipeline_observed, log_generation
from local_rag.resource_pipeline import run_optimized,evaluate_optimized_batch


def candidate_audit(root,snapshot,request,raw):
    from local_rag.generation.simple import validate_candidate
    checked=validate_candidate(root,snapshot,request,raw)
    exact=None
    candidate=checked.get('candidate')
    if candidate and checked.get('citation_valid'):
        original=' '.join(request['packet']['card_map'][cid]['text'] for cid in candidate['evidence_ids'])
        exact=' '.join(candidate['answer_it'].split())==' '.join(original.split())
    return {'mechanical':checked,'legacy_exact_source_match':exact,
            'factual_quality':'unreviewed; source identity and mechanical checks do not establish semantic support',
            'same_model_judge_used':False,'display_decision':'Use independently source-verified fallback; proposed paraphrase retained separately for review'}


@pipeline_observed("generation.pipeline")
def generate(root,payload):
    from local_rag.pipeline import registry_for
    from local_rag.retrieval.service import RetrievalSnapshot
    from local_rag.generation.evidence import build_evidence_cards
    from local_rag.generation.simple import prepare_request,safety_decision
    from local_rag.generation.safety_source_support import source_support_requirement
    from local_rag.generation.evidence_coverage import build_coverage_plan, COVERAGE_REASON
    from local_rag.generation.bounded_facts import bounded_factual_fallback
    from local_rag.generation.blocked_details import with_block_details
    from local_rag.models.comparison import model_spec,ConfiguredTokenizer,ConfiguredQwen
    from local_rag.models.observed_chat import ObservedQwen
    from local_rag.core.resources import RSSSampler
    spec=model_spec(payload['model_alias'])
    snapshot=RetrievalSnapshot(registry_for(root),generation_id=payload['generation_id'])
    if file_sha256(root/'config/references.json')!=payload['reference_registry_sha256']:
        raise RuntimeError('Reviewed reference registry changed before generation')
    options=payload['options'];t=time.perf_counter()
    packet=build_evidence_cards(root,snapshot,payload['question'],payload['expansion'],payload['ranked_chunks'],max_cards=options['max_cards'])
    preflight=safety_decision(packet)
    support_requirement=source_support_requirement(packet)
    coverage_plan=build_coverage_plan(packet)
    coverage_blocked=coverage_plan['applicable'] and not coverage_plan['ready']
    result={'generation_id':snapshot.generation_id,'model_alias':payload['model_alias'],'packet':packet,
            'packet_seconds':time.perf_counter()-t,'request':None,'draft_response':None,'candidate_validation':None,
            'generation_skipped':None,'generation_error':None,'model_metrics':None,'tokenizer_metrics':None,
            'same_model_judge_used':False,'safety_preflight':preflight,
            'source_support_requirement':support_requirement,'evidence_coverage_plan':coverage_plan}
    event("generation.evidence", level="DEBUG", generation_id=snapshot.generation_id,
          cards=sources(packet.get('cards')), policy_status=(packet.get('policy') or {}).get('status'),
          safety_preflight_passed=preflight['passed'], requires_excerpts=support_requirement['requires_excerpts'],
          coverage_applicable=coverage_plan['applicable'], coverage_ready=coverage_plan['ready'],
          required_card_ids=coverage_plan['required_card_ids'], duration_ms=result['packet_seconds'] * 1000)
    if not preflight['passed'] or not packet['cards'] or options.get('extractive_only') or support_requirement['requires_excerpts'] or coverage_blocked:
        reason=(preflight['reason'] if not preflight['passed'] else 'Explicit extractive-only mode'
                if options.get('extractive_only') else 'No factual cards' if not packet['cards']
                else support_requirement['reason'] if support_requirement['requires_excerpts'] else COVERAGE_REASON)
        result['generation_skipped']=reason
        result['answer']=bounded_factual_fallback(root,snapshot,packet,payload['expansion'],reason=reason)
        result['answer']=with_block_details(result['answer'],payload['expansion'])
        if file_sha256(root/'config/references.json')!=payload['reference_registry_sha256']:
            raise RuntimeError('Reviewed registry changed during generation')
        log_generation(result)
        return result
    model=sampler=None
    try:
        tokenizer=ConfiguredTokenizer(root,spec)
        result['tokenizer_metrics']=tokenizer.metrics;result['tokenizer_identity']=tokenizer.identity
        request=prepare_request(packet,tokenizer,prompt_limit=options['prompt_limit'],output_tokens=options['output_tokens'],context_limit=4096)
        result['request']=request
        event("generation.context", prompt_tokens=request.get('prompt_tokens'),
              output_tokens=options['output_tokens'], omitted_card_ids=request.get('budget_omitted_card_ids', []),
              retained_card_ids=list(request['packet'].get('card_map', {})))
        required_missing=[cid for cid in coverage_plan['required_card_ids']
                          if cid not in request['packet'].get('card_map',{})]
        if coverage_plan['applicable'] and required_missing:
            result['generation_skipped']=COVERAGE_REASON
            result['answer']=bounded_factual_fallback(root,snapshot,packet,payload['expansion'],reason=COVERAGE_REASON)
            result['answer']=with_block_details(result['answer'],payload['expansion'])
            if file_sha256(root/'config/references.json')!=payload['reference_registry_sha256']:
                raise RuntimeError('Reviewed registry changed during generation')
            log_generation(result)
            return result
        model=ObservedQwen(ConfiguredQwen(root,tokenizer,spec));sampler=RSSSampler();sampler.start()
        with model:
            response=model.complete(request['messages'],request['schema'],max_tokens=options['output_tokens'],purpose='answer')
            result['draft_response']=response
            audit=candidate_audit(root,snapshot,request,'' if response.get('error') else response['content'])
            if response.get('error'):
                audit['mechanical']['errors'].append(response['error']);audit['mechanical']['valid']=False
            result['candidate_validation']=audit['mechanical'];result['candidate_audit']=audit
    except Exception as exc:
        exception("generation.failed", exc, model_alias=payload.get("model_alias"))
        result['generation_error']={'type':type(exc).__name__,'message':str(exc),'traceback':traceback.format_exc(),
                                    'request_observation':getattr(exc,'request_observation',None) or getattr(model,'last_request_observation',None)}
        if model is not None:
            cleanup_required=bool(model.loaded or model.load_attempted or model.metrics.get('load') or model.metrics.get('unload'))
            cleanup_verified=(model.metrics.get('after_unload') or {}).get('loaded_instances')==[]
            if cleanup_required and not cleanup_verified:
                exc.worker_observation=result;exc.model_metrics=model.metrics;raise
    finally:
        if sampler is not None:
            sampled=sampler.finish()
            sampled['limitations']=[note for note in sampled.get('limitations',[]) if 'model loading is outside this harness' not in note]
            sampled['limitations'].append('Sampling includes this request model loading, inference and unloading; sampled peaks can miss brief allocations.')
            model.metrics['sampled_lm_host_rss']=sampled
        if model is not None:result['model_metrics']=model.metrics
    reason='Generated candidate retained for separate source-based quality review; automatic factual verification of paraphrases is not established'
    if result['generation_error']:reason='Local generation failed; source-verified fallback remains available: '+result['generation_error']['message']
    result['answer']=bounded_factual_fallback(root,snapshot,packet,payload['expansion'],reason=reason)
    result['answer']=with_block_details(result['answer'],payload['expansion'])
    result['answer']['candidate_review_pending']=result['draft_response'] is not None
    if file_sha256(root/'config/references.json')!=payload['reference_registry_sha256']:
        raise RuntimeError('Reviewed registry changed during generation')
    log_generation(result)
    return result


def comparison_worker(root,stage,payload,output_dir,*,model_alias):
    if stage!='generate':return baseline_worker(root,stage,payload,output_dir)
    payload={**payload,'model_alias':model_alias}
    source,destination=output_dir/'generate-input.json',output_dir/'generate-output.json'
    write_json(source,payload,immutable=True)
    started=time.perf_counter()
    event("worker.started", stage=stage, model_alias=model_alias)
    try:
        process=subprocess.run([sys.executable,str(root/'scripts/model_validation_worker.py'),'--input',str(source),'--output',str(destination)],text=True,capture_output=True,cwd=root,timeout=700,env=child_environment())
        observation={'stage':stage,'returncode':process.returncode,'stdout':process.stdout,'stderr':process.stderr}
    except subprocess.TimeoutExpired as exc:
        exception("worker.timeout", exc, stage=stage, model_alias=model_alias)
        decode=lambda value:value.decode('utf-8',errors='replace') if isinstance(value,bytes) else value or ''
        observation={'stage':stage,'returncode':124,'error':str(exc),'stdout':decode(exc.stdout),'stderr':decode(exc.stderr)}
    observation['process_wall_seconds']=time.perf_counter()-started
    write_json(output_dir/'generate-process.json',observation,immutable=True)
    result=read_json(destination) if destination.exists() else {}
    event("worker.finished", level="ERROR" if observation['returncode'] or result.get('status') != 'ok' else "INFO",
          stage=stage, model_alias=model_alias, returncode=observation['returncode'], status=result.get('status'),
          duration_ms=observation['process_wall_seconds'] * 1000)
    if observation['returncode'] or result.get('status')!='ok':raise RuntimeError('Generation worker failed: '+str(result.get('message') or observation.get('error')))
    return {**result,'process_wall_seconds':observation['process_wall_seconds']}


def run_model_rag(root,question,output_dir,*,model_alias='qwen3',**kwargs):
    from local_rag.models.comparison import model_spec
    spec=model_spec(model_alias)
    worker=lambda r,s,p,o:comparison_worker(r,s,p,o,model_alias=model_alias)
    result=run_optimized(root,question,output_dir,worker=worker,**kwargs)
    write_json(Path(output_dir)/'model-selection.json',spec,immutable=True)
    return {**result,'model_alias':model_alias}


def evaluate_model(root,output_dir,*,model_alias='qwen3',**kwargs):
    from local_rag.models.comparison import model_spec
    spec=model_spec(model_alias)
    runner=lambda r,q,o,**options:run_model_rag(r,q,o,model_alias=model_alias,**options)
    result=evaluate_optimized_batch(root,output_dir,request_runner=runner,**kwargs)
    write_json(Path(output_dir)/'model-selection.json',spec,immutable=True)
    return {**result,'model_alias':model_alias}
