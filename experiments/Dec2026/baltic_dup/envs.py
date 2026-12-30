import itertools, os, shutil, subprocess, concurrent.futures as cf; from sc import sc
def go(c):
    d = "envs/" + "_".join(c.values()); shutil.rmtree(d, ignore_errors=True); shutil.copytree("reeval", d, symlinks=True); [os.remove(f"{d}/{f}") for f in os.listdir(d) if f.startswith("lte_results")]
    e = {k: v for k, v in os.environ.items()}; e.update({k: v for k, v in c.items() if v != "-"}); e.update(EXCLUDE="TRUE", TRAIN_START="1960.0", TRAIN_END="1970.0", TEST_ONLY="TRUE", TIMEOUT="0", NUMBER_OF_PROCESSORS="1")
    subprocess.run("ulimit -s unlimited; ./lt.exe > run.log 2>&1", shell=True, cwd=d, env=e)
    try: return c, sc(d)
    except Exception as x: return c, None
os.makedirs("envs", exist_ok=True); os.path.exists("envs/dlod3.dat") or os.symlink("../../dlod3.dat", "envs/dlod3.dat")
G = dict(F9=["0", "1", "-"], WRIDGE=["-", "0.01"], TREND=["TRUE", "-"], ACCEL=["TRUE", "-"], MATHIEU_ANN=["TRUE", "-"])
C = [dict(zip(G, v)) for v in itertools.product(*G.values())]
T = [.7548, .7354, .7280, .6887, .2288, .2629, .1964, .1838]
with cf.ThreadPoolExecutor(14) as p: Q = [q for q in p.map(go, C) if q[1]]
Q.sort(key=lambda q: max(abs(a-b) for a, b in zip([x[0] for x in q[1]] + [x[1] for x in q[1]], T)))
for q in Q[:5]: print(q)
