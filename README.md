# Retrain or learn

How often does your model need retraining? One command replays your own log and shows what a weekly schedule, a monthly one and no retraining at all would have cost you, next to a model of about 25 lines that learns from each answer and is never retrained.

```
git clone https://github.com/whiteglovelabs/retrain-or-learn
cd retrain-or-learn
pip install -r requirements.txt
python compare.py your-export.csv --id key --time updated --state status \
  --done Done Closed --facts assignee,project,type --format "%Y-%m-%d %H:%M:%S"
```

It needs Python 3.10 or later. The log is a CSV with one row for each update of a ticket, order or case. Everything runs on your machine and nothing is sent anywhere.

## What two companies' tickets say

The question after every update: will this ticket be done within 24 hours? Each cell is log loss, how far the forecasts were from what happened, so lower is better. Beside it, how much worse than retraining each night, with its 95% interval.

| | IT company, ServiceNow, 2016 | Rabobank, IT incidents, 2013 and 2014 |
| --- | --- | --- |
| Retrained each night | 0.5751 | 0.5446 |
| Every 7 days | 0.5812, +1.1% (0.4 to 1.8) | 0.5458, +0.2% (0.1 to 0.3) |
| Every 30 days | 0.6083, +5.8% (3.9 to 7.6) | 0.5502, +1.0% (0.7 to 1.3) |
| Never again | 0.6492, +12.9% (10.0 to 15.8) | 0.5626, +3.3% (2.6 to 4.0) |
| Learns from each answer | 0.5868, +2.0% (1.2 to 2.9) | 0.5478, +0.6% (-0.1 to 1.1) |
| Questions scored | 51,496 on 15,646 tickets, 65 days | 215,357 on 29,631 tickets, 122 days |

The same with a wait of 8 and of 72 hours, as the gap to retraining each night:

| | IT, 8 h | IT, 72 h | Bank, 8 h | Bank, 72 h |
| --- | --- | --- | --- | --- |
| Every 7 days | +1.5% | +1.1% | +0.1% | +0.3% |
| Every 30 days | +6.7% | +7.8% | +1.1% | +0.8% |
| Never again | +12.7% | +14.1% | +3.1% | +3.3% |
| Learns from each answer | +4.9% | +5.2% | +0.9% | +0.0% |

What it means for your schedule: [our article](https://www.whiteglovelabs.ai/insights/how-often-to-retrain-a-model?utm_source=github&utm_medium=repository&utm_campaign=marketing-185).

## Take the model alone

`learner.py` is one file of the standard library. Copy it.

```python
from learner import Learner

m = Learner(rate=0.03)
p = m.predict(["state=New", "group=56"])   # chance of yes, 0 to 1
m.learn(["state=New", "group=56"], 1)      # when the answer is known, with the facts as they stood when you asked
```

It is logistic regression with a step size of its own for each fact (FTRL-proximal, [McMahan and others, 2013](https://research.google/pubs/ad-click-prediction-a-view-from-the-trenches/)). On the ticket log it answered and learned 87,941 questions in about 10 seconds of one core, features included, and held 25,988 facts.

## How it counts

- Updates are replayed in time order. An answer is learned, by either side, only once the hours have passed; a test holds that no later update changes an earlier forecast.
- The first 40% of the questions come before the score. The rest is scored.
- The rival is scikit-learn's gradient boosting, refitted on every answer known by that day. It gets the same facts and numbers as the learner, its running rates included.
- The learner's two settings were chosen on the first 40% of the IT company's log and left alone for the bank. The rival's were the best of those we tried on the scored part itself, so the comparison leans its way.
- Intervals come from 2,000 draws of blocks of 3 days.
- `--every 1,7,30,0` sets the schedules, `--hours` the wait, `--window 30` lets the rival learn from the last 30 days only, `--json` keeps the result.

## Run ours again

The [IT company's log](https://archive.ics.uci.edu/dataset/498/incident+management+process+enriched+event+log) (Amaral, Fantinato and Peres, CC BY 4.0) needs no flags but the end, after which only tickets that lingered are left in it:

```
python compare.py incident_event_log.csv --until 2016-06-06
```

The bank's is `Detail_Incident_Activity.csv` of the [BPI Challenge 2014](https://data.4tu.nl/datasets/657fb1d6-b4c2-4adc-ba48-ed25bf313025) (MD5 `afecd95a464271b97c745f361d3516af`):

```
python compare.py Detail_Incident_Activity.csv --id "Incident ID" --time DateStamp --state IncidentActivity_Type \
  --done Closed --facts "Assignment Group,KM number" --format "%d-%m-%Y %H:%M:%S" --once
```

With 4 jobs (`--jobs`) the first took us under a minute on a desktop PC. The second takes a few minutes.

## What it cannot tell

- Both logs are IT tickets, and neither holds the text of a ticket.
- A share of log loss is no sum of money. What a better forecast is worth depends on what you do with it.

## Who made this

[WhiteGlove Labs](https://www.whiteglovelabs.ai/services/managed-agentops?utm_source=github&utm_medium=repository&utm_campaign=marketing-185) in Ottawa. If your log gives another answer, open an issue with the table it printed: that is the result we would most like to see.

MIT licence.
