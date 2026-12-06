"""Cloud runner: import history, collect, evaluate, make one immutable future forecast."""
import argparse
import csv
import hashlib
import os
import random
from datetime import date,datetime,timedelta,timezone
from pathlib import Path
from model import ALPHABET,probability_vectors,significantly_better,walkforward
from deep_models import evaluate_deep_models, predict_next
from llm_models import evaluate_llm_models, predict_next as predict_llm
from storage import draws,insert_draw,insert_prediction,predictions


def start_draw_from_env():
    raw=os.environ.get('NYX_START_DRAW','').strip()
    if not raw.isdigit() or int(raw)<=0:
        raise SystemExit('NYX_START_DRAW must be set to a positive draw number when no draws are stored yet')
    return int(raw)


def import_csv(path):
    count=0
    with Path(path).open(encoding='utf-8-sig',newline='') as file:
        for row in csv.DictReader(file):
            raw=(row.get('draw_date') or row.get('date') or '').strip()
            try: dt=date.fromisoformat(raw).isoformat()
            except ValueError: dt=datetime.strptime(raw.replace(',',''),'%A %B %d %Y').date().isoformat()
            digits=str(row.get('digits') or row.get('winning_number') or '').zfill(6)
            letter=(row.get('letter') or '').strip().upper()
            if len(digits)!=6 or not digits.isdigit() or letter not in ALPHABET:
                raise ValueError('Invalid history row')
            count+=int(insert_draw(dict(draw_number=int(row['draw_number']),draw_date=dt,letter=letter,digits=digits)))
    return count


def validate_history(history):
    """Fail loudly on a malformed stored draw instead of crashing deep inside a model."""
    for row in history:
        digits=row['digits']
        if row['letter'] not in ALPHABET or not (isinstance(digits,str) and len(digits)==6 and digits.isdigit()):
            raise ValueError(f"Invalid stored draw {row.get('draw_number')}")


def forecast(history):
    validate_history(history)
    target=history[-1]['draw_number']+1
    if any(p['draw_number']==target for p in predictions(private=True)):
        return f'Draw {target}: already saved'
    classical_name,scores=walkforward(history)
    name=classical_name
    deep_report=evaluate_deep_models(history)
    if deep_report.get('available'):
        deep_name=deep_report['selected_model']
        validation=deep_report['scores'][deep_name]['validation']
        classical_loss=scores[classical_name]['validation_mean_log_loss']
        deep_loss=validation.get('mean_log_loss')
        # Deep learning is promoted only when it beats the chosen classical model
        # AND is significantly better than uniform on the same untouched
        # validation window; the later test window is reporting-only.
        if (deep_loss is not None and classical_loss is not None and deep_loss<classical_loss
                and significantly_better(deep_loss,validation.get('log_loss_ci_low'),validation.get('log_loss_ci_high'))):
            name=deep_name

    # Run the capped free-tier LLM benchmark alongside the existing models.
    # This report is stored with the forecast and never auto-promotes an LLM.
    try:
        llm_cases = int(os.getenv("NYX_LLM_EVAL_CASES", "2"))
    except ValueError:
        llm_cases = 2
    try:
        llm_report = evaluate_llm_models(history, max_cases=llm_cases)
    except Exception as exc:
        # The optional benchmark must never block the forecast itself.
        llm_report = {'available': False, 'scores': {}, 'model_usage': [],
                      'reason': f'LLM benchmark failed ({type(exc).__name__})'}

    # An explicit exact OpenRouter model ID may be used for a forecast.
    # It must be currently discoverable and end in :free. Benchmark scores
    # alone never auto-promote an LLM.
    requested=os.getenv("NYX_FORECAST_MODEL", "").strip()
    try:
        if requested:
            if not requested.endswith(":free"):
                raise ValueError("NYX_FORECAST_MODEL must be an exact :free model ID")
            llm_usage = llm_report.setdefault("model_usage", [])
            vectors,_=predict_llm(
                history, requested, usage_log=llm_usage, purpose="prospective_forecast"
            )
            name = "llm:" + requested
        elif name in ("lstm","gru","ensemble","transformer"):
            vectors=predict_next(history,name)
        else:
            vectors=probability_vectors(history,name)
    except Exception as exc:
        # Preserve the established forecast path if optional neural fitting fails.
        print(f'Optional model forecast unavailable ({type(exc).__name__}); using classical model')
        name=classical_name
        vectors=probability_vectors(history,name)

    digest=hashlib.sha256(f'{target}/{history[-1]["letter"]}/{history[-1]["digits"]}'.encode()).hexdigest()
    rng=random.Random(int(digest,16))
    picks=[rng.choice([i for i,x in enumerate(v) if abs(x-max(v))<1e-12]) for v in vectors]
    record=dict(draw_number=target,predicted_letter=ALPHABET[picks[0]],
        predicted_digits=''.join(map(str,picks[1:])),model_name=name,
        training_max_draw=history[-1]['draw_number'],
        # created_at is stamped by the database (trigger), not by this runner.
        probabilities={'vectors':vectors,'walkforward':scores,
                       'deep_learning':deep_report,
                       'llm':llm_report,
                       'selected_model':name,
                       'selection_rule':'uniform unless a model beats uniform on validation log loss by >2.58 standard errors; holdout test is reporting-only'})
    return f'Draw {target}: '+('saved' if insert_prediction(record) else 'already saved')+' ('+name+')'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--import-csv',help='Import LOCAL PRIVATE history CSV; never commit it')
    parser.add_argument('--skip-scrape',action='store_true')
    parser.add_argument('--max-pages',type=int,default=25)
    args=parser.parse_args()
    if not 0<=args.max_pages<=200:parser.error('max-pages must be 0..200')
    if args.import_csv:print('Imported:',import_csv(args.import_csv))
    items=draws(private=True)
    if not args.skip_scrape and args.max_pages:
        start=items[-1]['draw_number']+1 if items else start_draw_from_env()
        from collector import collect
        print('Collection:',collect(start,args.max_pages))
    items=draws(private=True)
    if not items:
        print('No results available yet; no prediction generated');return
    latest=date.fromisoformat(items[-1]['draw_date'])
    # A future forecast must be saved before the future draw takes place.
    # When backfilling old history, do not misrepresent guesses as prospective.
    if latest < datetime.now(timezone(timedelta(hours=5,minutes=30))).date()-timedelta(days=2):
        print('History is stale/backfilling; forecast deferred')
    else:
        print('Forecast:',forecast(items))
    print('Draw count:',len(items),'Prediction count:',len(predictions(private=True)))

if __name__=='__main__': main()