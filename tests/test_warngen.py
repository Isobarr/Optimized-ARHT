import sys, types, numpy as np
sys.path.insert(0, 'arhtmodelviewer/cpu/shim'); sys.path.insert(0, '.')
from arhtmodelviewer import geo, warnings_auto as wa
proj = geo.Lambert(36.0, -97.5)
notes = []
sim = types.SimpleNamespace(proj=proj, settings={"seed": 4}, start_ms=1.7e12, env=types.SimpleNamespace(towns=np.zeros((0, 3), np.float32)),
                            engine=types.SimpleNamespace(note=lambda *a: notes.append(a[1]), t=0.0), reports=None)
wc = wa.WarningCenter(sim)
x, y = (float(np.ravel(v)[0]) for v in proj.fwd(np.array([35.5]), np.array([-97.4])))
wc.last_storms = [dict(storm=1, x=x, y=y, cx=x, cy=y, tx=x, ty=y, vx=14.0, vy=6.0, wind=28.0, hail=1.75, vrot=22.0, twind=50.0, tornado=True, dbz=62.0,
                       observed=True, sev_obs=False)]
poly = np.array([[x - 8000, y - 5000], [x + 25000, y - 5000], [x + 25000, y + 9000], [x - 8000, y + 9000]])
w = wc.issue_manual("TOR", ["observed"], poly, 30.0, 0.0, 0.0)
assert w["manual"] and w["storms"] == [] and w["t1"] == 1800.0 and wc.code(w) in ("TORR", "TOR")
print(wc.code(w), w["hazard"])
j = wc.to_json()[0]; assert j["manual"] and j["active"]
# the auto logic leaves it alone: the storm inside it is covered, nothing is upgraded, extended or ended
n_before = len(wc.items)
r = wc._carry_on("TOR", dict(wc.last_storms[0]), ["observed", "PDS"], 100.0, 100.0)
assert r is None and len(wc.items) == n_before and wc.items[0]["active"] and wc.items[0]["tags"] == ["observed"]
# a warning with no storm in it: the criteria's own numbers
far = wc.issue_manual("SVR", ["considerable"], poly + np.array([200000.0, 0.0]), 60.0, 0.0, 0.0)
print(wc.code(far), far["hazard"]); assert "hail" in far["hazard"].lower() or "mph" in far["hazard"]
assert wc.cancel(w["id"], 50.0) and not wc.items[0]["active"] and not wc.cancel(w["id"], 60.0)
try:
    wc.issue_manual("TOR", [], poly[:2], 30.0, 0.0, 0.0); raise SystemExit("two points")
except ValueError:
    pass
print('ok')
