import os, subprocess, sys

SUMO_HOME = os.environ["SUMO_HOME"]
BIN = os.path.join(SUMO_HOME, "bin")
TOOLS = os.path.join(SUMO_HOME, "tools")
OUT = os.path.join("data", "sumo")
os.makedirs(OUT, exist_ok=True)

N = 3            # grille N x N : N*N carrefours
L = 200          # distance entre carrefours, identique partout
SPEED = 13.89    # 50 km/h
LANES = 2        # voies par route, identique partout

def c(i, j): return f"c_{i}_{j}"

nodes, edges = [], []
# carrefours avec feux
for i in range(N):
    for j in range(N):
        nodes.append(f'<node id="{c(i,j)}" x="{j*L}" y="{-i*L}" type="traffic_light"/>')
# nœuds de bord (entrées/sorties), sans feu
borders = []
for k in range(N):
    borders += [(f"b_N_{k}", c(0,k), k*L, L), (f"b_S_{k}", c(N-1,k), k*L, -(N-1)*L - L),
                (f"b_W_{k}", c(k,0), -L, -k*L), (f"b_E_{k}", c(k,N-1), (N-1)*L + L, -k*L)]
for bid, _, x, y in borders:
    nodes.append(f'<node id="{bid}" x="{x}" y="{y}" type="priority"/>')

pairs = []
for i in range(N):
    for j in range(N):
        if j + 1 < N: pairs.append((c(i,j), c(i,j+1)))
        if i + 1 < N: pairs.append((c(i,j), c(i+1,j)))
pairs += [(bid, cid) for bid, cid, _, _ in borders]

for a, b in pairs:
    for u, v in ((a, b), (b, a)):
        edges.append(f'<edge id="{u}_{v}" from="{u}" to="{v}" numLanes="{LANES}" speed="{SPEED}"/>')

nod = os.path.join(OUT, "grid.nod.xml"); edg = os.path.join(OUT, "grid.edg.xml")
open(nod, "w").write("<nodes>\n" + "\n".join(nodes) + "\n</nodes>")
open(edg, "w").write("<edges>\n" + "\n".join(edges) + "\n</edges>")

net = os.path.join(OUT, "grid.net.xml")
subprocess.run([os.path.join(BIN, "netconvert.exe"), "-n", nod, "-e", edg, "-o", net], check=True)

subprocess.run([sys.executable, os.path.join(TOOLS, "randomTrips.py"),
                "-n", net, "-e", "3600", "-p", "0.5", "--fringe-factor", "1000",
                "--seed", "42", "-r", os.path.join(OUT, "grid.rou.xml"),
                "-o", os.path.join(OUT, "trips.xml"), "--validate"], check=True)
print("ok")