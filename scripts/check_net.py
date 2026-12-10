import sumolib, sys

net = sumolib.net.readNet(sys.argv[1])
print("carrefours avec feux :", len(net.getTrafficLights()))
for tls in net.getTrafficLights():
    print(" ", tls.getID(), "-", len(tls.getConnections()), "connexions")