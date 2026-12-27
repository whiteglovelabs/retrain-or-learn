"""A yes-or-no model that learns from each answer as it arrives. Standard library only, no training run, no stored history.

    m = Learner()
    p = m.predict(["state=New", "group=56", "age=3"])     # chance of yes, 0 to 1
    m.learn(["state=New", "group=56", "age=3"], 1)        # call it when the answer is known, with the facts as they stood when you asked
"""
from math import exp, sqrt

class Learner:
    """Logistic regression with one step size a fact (FTRL-proximal, McMahan and others 2013): a fact seen often moves little, a rare one moves far."""
    def __init__(self, rate=0.05, l1=0.0, l2=1.0):
        self.rate, self.l1, self.l2, self.z, self.n = rate, l1, l2, {}, {}

    def weight(self, fact):
        z = self.z.get(fact, 0.0)
        if abs(z) <= self.l1: return 0.0
        return -(z - (self.l1 if z > 0 else -self.l1)) / ((1 + sqrt(self.n[fact])) / self.rate + self.l2)

    def predict(self, facts):
        s = sum(map(self.weight, facts))
        return 1 / (1 + exp(-max(-30.0, min(30.0, s))))

    def learn(self, facts, answer):
        g = self.predict(facts) - answer
        for f in facts:
            n = self.n.get(f, 0.0); w = self.weight(f)
            self.z[f] = self.z.get(f, 0.0) + g - (sqrt(n + g * g) - sqrt(n)) / self.rate * w
            self.n[f] = n + g * g

class Rates:
    """How often work under a person, group or category ended in yes, old answers counting less: half as much after `half` days."""
    def __init__(self, half=30.0): self.half, self.seen = half, {}

    def get(self, name, day):
        yes, all_, last = self.seen.get(name, (0.0, 0.0, day)); keep = 0.5 ** ((day - last) / self.half)
        return (yes * keep + 1) / (all_ * keep + 2), all_ * keep

    def learn(self, name, day, answer):
        yes, all_, last = self.seen.get(name, (0.0, 0.0, day)); keep = 0.5 ** ((day - last) / self.half)
        self.seen[name] = (yes * keep + answer, all_ * keep + 1, day)
