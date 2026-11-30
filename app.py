"""Public, read-only Project Nyx dashboard; no source URL or write key."""
from datetime import date, datetime, timezone
import logging
import os
import pandas as pd
import requests
import streamlit as st
from storage import draws,predictions
from audit import digit_hit_test, prize_hit_test, randomness_report
from model import ALPHABET, significantly_better, walkforward
from prizes import (TICKET_PRICE, benchmark_odds, evaluate_prize, expected_prize_per_ticket,
                    return_to_player)

st.set_page_config(page_title='Project Nyx',page_icon='🌙',layout='wide')
st.html(
    '<script data-goatcounter="https://darkdragon.goatcounter.com/count" '
    'async src="https://gc.zgo.at/count.js"></script>',
    unsafe_allow_javascript=True,
)
st.title('🌙 Project Nyx')
st.caption('Statistical sequence lab · exploratory forecasts, not reliable winning-number predictions')

@st.cache_data(ttl=10,show_spinner=False)
def goatcounter_total():
    token=os.getenv('GOATCOUNTER_API_KEY','')
    if not token:
        try:
            token=str(st.secrets.get('GOATCOUNTER_API_KEY',''))
        except (FileNotFoundError,KeyError):
            pass
    if not token:
        raise RuntimeError('Missing private configuration: GOATCOUNTER_API_KEY')

    response=requests.get(
        'https://darkdragon.goatcounter.com/api/v0/stats/total',
        params={'start':'1970-01-01T00:00:00Z'},
        headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'},
        timeout=10,
    )
    response.raise_for_status()
    total=response.json()['total']
    if not isinstance(total,int) or isinstance(total,bool):
        raise ValueError('GoatCounter returned an invalid total')
    return total

@st.fragment(run_every='15s')
def render_visitor_count():
    st.markdown('---')
    try:
        total=goatcounter_total()
        checked_at=datetime.now(timezone.utc).strftime('%H:%M:%S UTC')
        st.success(f'GoatCounter connected · {total:,} all-time total · checked {checked_at}')
    except RuntimeError as error:
        logging.warning('GoatCounter unavailable: %s',error)
        st.caption('Visitor counter unavailable.')
    except requests.RequestException as error:
        status=error.response.status_code if error.response is not None else 'no HTTP response'
        logging.warning('GoatCounter request failed (%s; %s)',type(error).__name__,status)
        st.caption('Visitor counter unavailable.')
    except (KeyError,TypeError,ValueError):
        logging.warning('GoatCounter returned an invalid response.')
        st.caption('Visitor counter unavailable.')

@st.cache_data(ttl=600)
def load():return draws(),predictions()

@st.cache_data(ttl=600,show_spinner=False)
def classical_scores(version,_history):
    # `version` keys the cache; `_history` is not hashed (leading underscore).
    return walkforward(_history)

@st.cache_data(ttl=600,show_spinner=False)
def audit_report(version,_history):
    return randomness_report(_history,ALPHABET)

def created_before_draw_date(created_at,draw_date):
    """Conservative: the server timestamp must fall on an earlier UTC calendar day."""
    try:
        created=pd.to_datetime(created_at,utc=True).date()
        return created<date.fromisoformat(str(draw_date)[:10])
    except (ValueError,TypeError):
        return False

try:
    history,guesses=load()
except Exception:
    st.error('The data service is temporarily unavailable. Check dashboard secrets and database policies.')
    render_visitor_count()
    st.stop()
if not history:
    st.info('No data yet. Run the GitHub collection workflow after configuring its secrets.')
    render_visitor_count()
    st.stop()
by_draw={int(d['draw_number']):d for d in history}
latest=history[-1]
data_version=(len(history),int(latest['draw_number']))
result=latest['letter']+' '+latest['digits']
active=next((p for p in guesses if int(p['draw_number'])>int(latest['draw_number'])),None)
a,b,c=st.columns(3)
a.metric('Latest draw',str(latest['draw_number']))
b.metric('Latest result',result)
c.metric('Stored predictions',len(guesses))
st.subheader('Next saved forecast')
if active:
    st.metric('Target draw '+str(active['draw_number']),active['predicted_letter']+' '+active['predicted_digits'])
    st.caption('Stored before that draw is known; no guarantee of predictability')
else:st.info('No pending forecast yet. The next scheduled job will generate one after data catches up.')

st.subheader('Historical records')
df=pd.DataFrame(history)
st.dataframe(df[['draw_number','draw_date','letter','digits']].sort_values('draw_number',ascending=False),use_container_width=True,hide_index=True)

st.subheader('Digit frequencies by position')
position=st.selectbox('Digit position',options=list(range(1,7)),format_func=lambda i:f'Position {i}')
frequency=pd.Series([r['digits'][position-1] for r in history]).value_counts().reindex(list('0123456789'),fill_value=0)
st.bar_chart(frequency.rename('Count'))

st.subheader('Prospective forecast evaluation')
records=[]
for p in guesses:
    observed=by_draw.get(int(p['draw_number']))
    if not observed:continue
    # Order check (trivially true by construction) AND server timestamp strictly
    # before the draw date; otherwise the row could be a hindsight forecast.
    valid=int(p['training_max_draw'])<int(p['draw_number'])
    stamped=created_before_draw_date(p.get('created_at'),observed['draw_date'])
    hits=sum(x==y for x,y in zip(p['predicted_digits'],observed['digits']))
    prize=evaluate_prize(p['predicted_letter'],p['predicted_digits'],
                         observed['letter'],observed['digits'])
    records.append({'draw':p['draw_number'],'forecast':p['predicted_letter']+p['predicted_digits'],
                    'actual':observed['letter']+observed['digits'],
                    'digit_position_hits':hits,'letter_hit':p['predicted_letter']==observed['letter'],
                    'exact_hit':p['predicted_letter']==observed['letter'] and p['predicted_digits']==observed['digits'],
                    'model':p['model_name'],'valid_training_order':valid,
                    'stamped_before_draw_date':stamped,
                    'prize_tier':prize.tier,'prize_rs_reference':prize.amount,
                    'first_consecutive':prize.prefix,'last_consecutive':prize.suffix})
if records:
    scored=pd.DataFrame(records)
    # Anything that could be a hindsight prediction is never counted.
    eligible=scored[scored['valid_training_order']&scored['stamped_before_draw_date']].copy()
    if len(eligible)!=len(scored):
        st.warning('Some stored forecasts cannot be proven to predate their draw; excluded from the summary.')
    n=len(eligible)
    st.metric('Exact matches (valid saved forecasts)',f'{int(eligible["exact_hit"].sum())}/{n}')
    prize_hits=int((eligible['prize_rs_reference']>0).sum())
    chance=benchmark_odds(len(ALPHABET))['any_prize_probability']
    st.metric('Prize-winning forecasts (reference tiers)',f'{prize_hits}/{n}')
    if n:
        luck=prize_hit_test(prize_hits,n,chance)
        st.caption(f'A random ticket wins a prize {chance:.2%} of the time: about {luck["expected"]:.1f} of {n} expected by chance. '
                   f'Chance of at least {prize_hits} from luck alone: {luck["p_at_least"]:.0%}.')
    st.metric('Reference prize total (not verified winnings)',
              f'Rs. {int(eligible["prize_rs_reference"].sum()):,}')
    spent=n*TICKET_PRICE
    st.metric(f'Net if one Rs. {TICKET_PRICE} ticket were bought per forecast',
              f'Rs. {int(eligible["prize_rs_reference"].sum())-spent:,}',
              help=f'Reference prizes minus {n} x Rs. {TICKET_PRICE} ticket cost. Hypothetical: no ticket purchase is recorded.')
    st.metric('Mean correct digit positions',f'{eligible["digit_position_hits"].mean():.2f} / 6' if n else 'N/A',help='Uniform-random expectation is 0.6 out of 6')
    if n:
        digit_luck=digit_hit_test(int(eligible['digit_position_hits'].sum()),n)
        st.caption(f'Digit hits: {digit_luck["observed"]} observed vs {digit_luck["expected"]:.1f} expected by chance '
                   f'(chance of at least this many: {digit_luck["p_at_least"]:.0%}).')
    st.caption('Amounts are the official reference prizes (2024 gazette); the Super Prize changes daily, so one fixed reference value is used. Only the single highest applicable tier is counted, and this does not prove a ticket was purchased or paid.')
    st.dataframe(scored.sort_values('draw',ascending=False),use_container_width=True,hide_index=True)
else:st.info('No saved forecast has been matched against an actual draw yet.')

st.subheader('Prize-aware random baseline')
odds=benchmark_odds(len(ALPHABET))
a,b,c=st.columns(3)
a.metric('Super prize: chance',f'1 in {round(1/odds["super_exact_probability"]):,}')
b.metric('6 numbers: chance',f'1 in {round(1/odds["six_digits_probability"]):,}')
c.metric('Any listed prize: chance',f'{odds["any_prize_probability"]:.2%}')
st.metric(f'Expected return per Rs. {TICKET_PRICE} ticket',f'{return_to_player(len(ALPHABET)):.1%}',
          help='Expected prize divided by ticket price, with the Super Prize at its fixed reference value.')
st.metric('Expected prize per ticket (reference table)',f'Rs. {expected_prize_per_ticket(len(ALPHABET)):,.2f}',
          help='Identical for every possible ticket number under independent uniform draws, so choosing a "better" number cannot change it.')
st.caption('Assumes 25 equally likely letters, six independent uniform digits, and at most one payable prize tier. The any-prize baseline includes letter, first digit, or last digit. Prize-aware scoring measures outcomes, not an increased ability to predict independent draws.')

st.subheader('Nyx 3.0 · statistical model comparison')
if len(history)>20:
    selected_classical,scores=classical_scores(data_version,history)
    model_df=pd.DataFrame([{
        'model':k,
        'validation_log_loss':v['validation_mean_log_loss'],
        'holdout_log_loss':v['test_mean_log_loss'],
        'holdout_brier':v['test_mean_brier_score'],
        'holdout_symbol_hits':v['test_mean_symbol_hits'],
        'holdout_cases':v['test_cases'],
        'beats_uniform_on_validation':v['validation_beats_uniform'],
        'selected_classical':k==selected_classical,
    } for k,v in scores.items()])
    st.dataframe(model_df,use_container_width=True,hide_index=True)
    st.caption('A model replaces uniform only if it beats it on validation by more than 2.58 standard errors. The later holdout is reporting-only. Lower log loss and Brier score are better; small differences do not establish a repeatable lottery pattern.')
else:
    st.info('More draw history is needed for walk-forward testing.')

st.subheader('Randomness audit')
report=audit_report(data_version,history)
audit_df=pd.DataFrame(report['tests'])
st.dataframe(audit_df,use_container_width=True,hide_index=True)
flagged=int(audit_df['flagged'].sum()) if len(audit_df) else 0
st.caption(f'{report["n_tests"]} tests on {report["draws"]} draws. With this many tests a few small p-values are expected by chance, '
           f'so only p < {report["bonferroni_threshold"]:.4f} (Bonferroni) is flagged: {flagged} flagged. '
           'These tests can only fail to reject randomness; they cannot prove a pattern is exploitable.')

st.subheader('Nyx 3.0 · deep learning comparison')
latest_saved=max(guesses,key=lambda p:int(p['draw_number'])) if guesses else None
latest_meta=(latest_saved or {}).get('probabilities') or {}
deep_report=latest_meta.get('deep_learning') or {}
if deep_report.get('available'):
    st.caption('LSTM and GRU are trained by the private scheduled runner. The dashboard reads their saved evaluation; it does not retrain models.')
    selected_overall=latest_meta.get('selected_model',latest_saved.get('model_name','unknown'))
    st.metric('Model selected for latest forecast',selected_overall.upper())
    deep_rows=[]
    for model_name,model_score in deep_report.get('scores',{}).items():
        validation=model_score.get('validation') or {}
        holdout=model_score.get('test') or {}
        deep_rows.append({
            'model':model_name.upper(),
            'validation_log_loss':validation.get('mean_log_loss'),
            'holdout_log_loss':holdout.get('mean_log_loss'),
            'holdout_brier':holdout.get('mean_brier_score'),
            'holdout_symbol_hits':holdout.get('mean_symbol_hits'),
            'holdout_prize_hits':holdout.get('prize_hit_count'),
            'mean_reference_prize_rs':holdout.get('mean_reference_prize_rs'),
            'holdout_cases':holdout.get('cases'),
            'beats_uniform_on_validation':significantly_better(validation.get('mean_log_loss'),validation.get('log_loss_ci_low'),validation.get('log_loss_ci_high')),
        })
    if deep_rows:
        st.dataframe(pd.DataFrame(deep_rows),use_container_width=True,hide_index=True)
    st.caption(f"Lookback: {deep_report.get('lookback_draws', 'N/A')} draws · Validation cases: {deep_report.get('validation_cases', 'N/A')} · Untouched holdout cases: {deep_report.get('test_cases', 'N/A')}. Model choice uses validation log loss, never holdout results.")
else:
    reason=deep_report.get('reason') or 'The next scheduled private run will assess whether enough history and the optional PyTorch dependency are available.'
    st.info(reason)

st.subheader('Nyx 3.3 · all dynamically discovered free-model comparison')
llm_report=latest_meta.get('llm') or {}
discovered=llm_report.get('discovered_models') or []
selected_models=llm_report.get('selected_models') or []
if discovered:
    st.caption(f"{len(discovered)} free text models discovered from OpenRouter. "
               f"{len(selected_models)} selected for this run. Only live-listed :free models "
               "with zero prompt and completion pricing are eligible.")
    st.dataframe(pd.DataFrame([{
        'model_id':m.get('id'),
        'display_name':m.get('name'),
        'context_length':m.get('context_length'),
        'prompt_price':m.get('prompt_price'),
        'completion_price':m.get('completion_price'),
        'selected_for_benchmark':m.get('id') in selected_models,
    } for m in discovered]),use_container_width=True,hide_index=True)
else:
    st.info(llm_report.get('reason') or
            'No free-model catalogue has been stored yet. Run the private GitHub Actions job with OPENROUTER_API_KEY configured.')

scores=llm_report.get('scores') or {}
if scores:
    llm_rows=[]
    for model_id, score in scores.items():
        for split in ('validation','test'):
            metric=score.get(split) or {}
            llm_rows.append({
                'model_id':model_id,
                'split':split,
                'mean_log_loss':metric.get('mean_log_loss'),
                'mean_brier_score':metric.get('mean_brier_score'),
                'mean_symbol_hits':metric.get('mean_symbol_hits'),
                'cases':metric.get('cases',0),
                'mean_inference_seconds':metric.get('mean_inference_seconds'),
                'successful_calls':metric.get('successful_calls',0),
                'requested_calls':metric.get('requested_calls',0),
            })
    st.dataframe(pd.DataFrame(llm_rows),use_container_width=True,hide_index=True)
    st.caption('Lower log loss and Brier score are better. Compare models on matching chronological cases; small samples are exploratory only.')
else:
    st.info(llm_report.get('reason') or 'No free-model benchmark results are stored yet.')

usage=llm_report.get('model_usage') or []
if usage:
    st.subheader('OpenRouter model usage log')
    st.dataframe(pd.DataFrame(usage),use_container_width=True,hide_index=True)
    successful=sum(1 for event in usage if event.get('status')=='success')
    failed=sum(1 for event in usage if event.get('status')=='error')
    a,b,c=st.columns(3)
    a.metric('Inference requests logged',len(usage))
    b.metric('Successful requests',successful)
    c.metric('Failed requests',failed)
else:
    st.caption('No individual OpenRouter inference calls have been logged yet.')

st.caption(f"Free benchmark cap: {llm_report.get('max_models','N/A')} models × "
           f"{llm_report.get('max_cases_per_split','N/A')} cases per split. "
           "The exact model ID, timestamp, purpose, status, latency, response ID and token usage "
           "are stored with the forecast metadata. Paid model IDs are rejected.")

st.subheader('Nyx 3.0 · unified model leaderboard')
leaderboard=[]
for model_name, score in (latest_meta.get('walkforward') or {}).items():
    leaderboard.append({
        'model':model_name.upper(), 'family':'Statistical',
        'validation_log_loss':score.get('validation_mean_log_loss'),
        'holdout_log_loss':score.get('test_mean_log_loss'),
        'holdout_brier':score.get('test_mean_brier_score'),
        'holdout_symbol_hits':score.get('test_mean_symbol_hits'),
        'holdout_cases':score.get('test_cases'),
    })
for model_name, score in (deep_report.get('scores') or {}).items():
    validation=score.get('validation') or {}
    holdout=score.get('test') or {}
    leaderboard.append({
        'model':model_name.upper(), 'family':'Deep learning',
        'validation_log_loss':validation.get('mean_log_loss'),
        'holdout_log_loss':holdout.get('mean_log_loss'),
        'holdout_brier':holdout.get('mean_brier_score'),
        'holdout_symbol_hits':holdout.get('mean_symbol_hits'),
        'holdout_cases':holdout.get('cases'),
    })
for model_id, score in (llm_report.get('scores') or {}).items():
    validation=score.get('validation') or {}
    holdout=score.get('test') or {}
    leaderboard.append({
        'model':model_id,
        'family':'LLM',
        'validation_log_loss':validation.get('mean_log_loss'),
        'holdout_log_loss':holdout.get('mean_log_loss'),
        'holdout_brier':holdout.get('mean_brier_score'),
        'holdout_symbol_hits':holdout.get('mean_symbol_hits'),
        'holdout_cases':holdout.get('cases'),
    })
if leaderboard:
    st.dataframe(pd.DataFrame(leaderboard).sort_values(
        'validation_log_loss',na_position='last'),use_container_width=True,hide_index=True)
    st.caption('Leaderboard is descriptive, not a guarantee. LLM sample sizes may be smaller than statistical/deep-learning samples; compare case counts and avoid ranking incomparable samples.')
else:
    st.info('Unified leaderboard will populate after the next private runner forecast stores model evaluation metadata.')

st.caption('LLM outputs are probabilistic estimates from prompts, not evidence of learned draw structure. '
           'OpenRouter free-tier quotas and model availability can affect coverage; paid model IDs are rejected. '
           'Lower log loss and Brier score are better; compare only on the same chronological cases.')

st.caption('Important: LSTM/GRU/Transformer are experiments, not proven prediction advantages. Draw results may be independent and random. Prize-hit counts and reference prize values are historical evaluation statistics, not expected future winnings.')
render_visitor_count()