# Choosing between rolling, wheel-walking and crawling

A rover with an active suspension can roll, push itself forward with two wheels locked, or move one wheel at a time. Rolling is fast and gets stuck first. A policy trained with reinforcement learning (double DQN) picks a gait every half metre from slope, recent slip and a rough visual guess of the soil.

![The three gaits side by side](figures/three_gaits.gif)

All three on loose ejecta at 10 deg. Rolling only spins. Wheel-walking moves at 1.4 cm/s and crawling at 0.6 cm/s.

![Steps of the two anchored gaits](figures/steps.png)

![Gaits](figures/gaits.png)

## Results

Mean of 600 traverses of 100 m on 60 soils that were not used for training:

| choice of gait | cost [s] | time [h] | energy [kJ] | times stuck |
|---|---:|---:|---:|---:|
| always wheel-walking | 21 100 | 3.9 | 412 | 9.2 |
| always crawling | 21 900 | 3.7 | 514 | 0.3 |
| hand-set slip rule | 18 900 | 3.4 | 395 | 6.0 |
| same rule, tuned thresholds | 13 700 | 2.4 | 295 | 2.5 |
| **learned policy** | **11 200** | **2.0** | **234** | 2.9 |
| full knowledge of soil and slope | 6 600 | 1.2 | 149 | 0.3 |

- The policy beats the hand-set rule by 41 %, but a rule with tuned thresholds recovers most of that. The margin over the tuned rule is 10 to 18 %, depending on the training seed.
- Knowing the soil would save another 40 %. Better sensing is worth more than a better decision rule.

![Policies](figures/policies.png)

One traverse, with the tuned rule and with the learned policy:

![One traverse](figures/traverse.gif)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt
cd src
python run.py       # soil banks and three training runs; about 20 min
python figures.py   # also tunes the slip rule on the first run
python explain.py   # steps.png
python animate.py   # the two animations; needs ffmpeg
```

| file | purpose |
|---|---|
| `src/terramechanics.py`, `src/gaits.py` | wheel-soil model and the three gaits |
| `src/env.py` | traverse as a decision problem, rules, dynamic programming |
| `src/run.py` | double DQN and evaluation |

## Limits

The gait model is quasi-static, with assumed load shares and cycle times. The cost of getting stuck (15 min) is a choice, and the ranking of the gaits depends on it.

The topic is one of the open challenges listed in the SPRING Lab lecture of the course Space Robotic Systems, Sapienza University of Rome.
