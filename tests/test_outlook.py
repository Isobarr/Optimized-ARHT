import sys, types, glob, numpy as np
sys.path.insert(0, 'arhtmodelviewer/cpu/shim'); sys.path.insert(0, '.')
from arhtmodelviewer import geo, outlook as ol, sounding as snd
proj = geo.Lambert(36.0, -97.5)
def sim_for(file, tornado=False):
    diag = snd.diagnostics(snd.parse_file(file)); notes = []
    x, y = (float(np.ravel(v)[0]) for v in proj.fwd(np.array([35.5]), np.array([-97.4])))
    storms = [dict(storm=1, x=x, y=y, vx=14.0, vy=7.0, dbz=58.0, hail=1.75, wind=26.0, vrot=16.0, twind=0.0, tornado=tornado),
              dict(storm=2, x=x + 40000, y=y + 20000, vx=14.0, vy=7.0, dbz=52.0, hail=1.0, wind=22.0, vrot=11.0, twind=0.0, tornado=False)]
    sim = types.SimpleNamespace(proj=proj, start_ms=1.7e12 + 19 * 3.6e6, settings={"seed": 3}, diag=diag, inflow_cape=lambda x, y: diag["mlcape"],
                                warnings=types.SimpleNamespace(last_storms=[]), engine=types.SimpleNamespace(note=lambda a, b: notes.append(b)))
    return sim, storms, notes
def run(file, tornado=False, until=5000):
    sim, storms, notes = sim_for(file, tornado); o = ol.Outlook(sim)
    for t in range(0, until, 120):
        sim.warnings.last_storms = storms if t >= 240 else []
        o.step(float(t))
    return o, notes
f_violent = glob.glob('data/soundings/*violent*')[0]
o, notes = run(f_violent); print(notes)
assert o.mcds and o.watches, 'a discussion, then a watch'
assert o.mcds[0]["t0"] < o.watches[0]["t0"] and o.mcds[0]["ended"] == "watch" and o.mcds[0]["watch"] == o.watches[0]["id"]
w = o.watches[0]; print(w["kind"], w["probs"])
assert w["kind"] == "PDS_TOR" and w["probs"]["tor2"] >= 80 and w["probs"]["viol1"] >= 30
assert max(w["probs"].values()) <= 95 and w["probs"]["viol1"] <= 45
txt = o.text("watch", w["id"]); print(txt[:1400])
assert "PARTICULARLY DANGEROUS" in txt and "violent (EF4-EF5)" in txt and "Probability of 2 or more tornadoes" in txt
mtxt = o.text("mcd", o.mcds[0]["id"]); print(mtxt[:900]); assert "Probability of Watch Issuance" in mtxt and "Mesoscale Discussion 0001" in mtxt
pf = o.placefile(proj); assert pf.count("Line:") == 1 and "PDS TOR WATCH 1" in pf
sim2, storms2, _ = sim_for(f_violent, tornado=True); o2 = ol.Outlook(sim2)             # a tornado on the ground: the watch at once
for t in range(0, 600, 120):
    sim2.warnings.last_storms = storms2 if t >= 240 else []; o2.step(float(t))
assert o2.watches and not o2.mcds
weak = [f for f in glob.glob('data/soundings/*') if 'marginal' in f.lower() or 'MDSD' in f][:1]
if weak:
    o3, _ = run(weak[0]); print('weak env:', [(w['kind'], w['probs']['tor2']) for w in o3.watches], len(o3.mcds))
    assert not any(w['kind'] == 'PDS_TOR' for w in o3.watches)
j = o.to_json(); assert j["watches"][0]["probs"]["viol1"] >= 30 and j["watches"][0]["poly"] and j["mcds"][0]["wp"] >= 60
# by hand, and cancelling
# a supercell that keeps producing strong tornadoes: the special discussion, once
sim4, storms4, _ = sim_for(f_violent); o4 = ol.Outlook(sim4)
x4, y4 = storms4[0]["x"], storms4[0]["y"]
sim4.tor_paths = {k: [(0.0, x4, y4, 80.0, 0, 0, 0, ef, None, None, None), (60.0, x4 + 500, y4, 82.0, 0, 0, 0, ef, None, None, None)] for k, ef in ((1, 3), (2, 4), (3, 4))}
for t in range(0, 1200, 120):
    sim4.warnings.last_storms = storms4 if t >= 240 else []; o4.step(float(t))
fam = [m for m in o4.mcds if m["kind"] == "FAM"]; assert len(fam) == 1 and "violent" in fam[0]["why"][0]
ft = o4.text("mcd", fam[0]["id"]); print(ft[:700]); assert "PARTICULARLY DANGEROUS" in ft and "EF4 tornado" in ft
assert o4.to_json()["mcds"][-1]["name"] == ol.FAM or any(m["name"] == ol.FAM for m in o4.to_json()["mcds"])
print('ok')
