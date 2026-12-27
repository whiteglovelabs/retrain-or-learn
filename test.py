import csv, io, os, random, tempfile, unittest
from contextlib import redirect_stdout
import json
import compare as c
from learner import Learner, Rates

def log(path, things=1500, late=0):
    """Tickets a day apart by a few minutes: group A is done in 2 hours, group B in 5 days. `late` turns that round from that day on."""
    r = random.Random(1); rows = []
    for i in range(things):
        t = i * 3600; g = r.choice('AB'); fast = (g == 'A') != bool(late and t >= late * c.DAY)
        rows += [(t, i, 'New', g), (t + 600, i, 'Active', g), (t + (7200 if fast else 5 * c.DAY), i, 'Closed', g)]
    with open(path, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['key', 'at', 'state', 'group'])
        for t, i, s, g in sorted(rows): w.writerow([i, c.datetime.fromtimestamp(t + 1_700_000_000, c.timezone.utc).strftime('%Y-%m-%d %H:%M:%S'), s, g])

FLAGS = '--id key --time at --state state --done Closed --facts group'.split() + ['--format', '%Y-%m-%d %H:%M:%S']

class T(unittest.TestCase):
    def setUp(self): d = tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup); self.dir = d.name
    def ask(self, name='a.csv', *more, **kw): p = os.path.join(self.dir, name); log(p, **kw); a = c.args([p, *FLAGS, *more]); return a, c.cases(c.read(p, a), a)

    def test_learns(self):
        m = Learner(.1)
        for _ in range(2000): m.learn(['x'], 1); m.learn(['y'], 0)
        self.assertGreater(m.predict(['x']), .9); self.assertLess(m.predict(['y']), .1); self.assertEqual(m.predict(['new']), .5)

    def test_rates_fade(self):
        r = Rates(10.); r.learn('g', 0, 1); self.assertAlmostEqual(r.get('g', 10)[1], .5)

    def test_answers(self):
        a, cs = self.ask(); self.assertTrue(all(y == (words[2] == 'A') for _, _, y, words, _ in cs)); self.assertTrue(all(words[0] != 'Closed' for *_, words, _ in cs))

    def test_no_answer_before_its_time(self):
        """What comes after a day changes no chance given up to one wait after it."""
        a, one = self.ask(); _, two = self.ask('b.csv', late=30); p, q = c.online(one, a, .03, 14.)[0], c.online(two, a, .03, 14.)[0]
        turn = 1_700_000_000 + 31 * c.DAY; early = sum(k[0] < turn for k in one)
        self.assertEqual(p[:early], q[:early]); self.assertNotEqual(p[early:], q[early:])

    def test_whole(self):
        out = os.path.join(self.dir, 'o.json'); a, _ = self.ask('a.csv', '--every', '7,0', '--jobs', '1', '--json', out)
        with redirect_stdout(io.StringIO()) as said: c.main(a)
        with open(out) as f: arms = json.load(f)['arms']
        self.assertGreater(arms['learns from each answer']['auc'], .99); self.assertGreater(arms['refitted every 7 days']['auc'], .99); self.assertIn('fitted once', said.getvalue())

if __name__ == '__main__': unittest.main()
