"""Inspecte un fichier de modèle PyTorch (.pt) sans connaître son contenu.

Usage : python scripts/inspect_pt.py chemin/vers/dqn.pt
Essaie d'abord un chargement sûr (poids seulement). Si le fichier contient autre chose (modèle complet,
objets Python), il propose de recharger en mode complet : à n'utiliser que pour un fichier de confiance,
car torch.load peut alors exécuter du code contenu dans le fichier.
"""
import os
import sys

import torch

path = sys.argv[1]
print("existe :", os.path.exists(path), "| est un dossier :", os.path.isdir(path))

if os.path.isdir(path):
    print("\nContenu du dossier (extrait) :")
    for i, (root, dirs, files) in enumerate(os.walk(path)):
        print(" ", root, "->", files[:8], "..." if len(files) > 8 else "")
        if i >= 10:
            break
    sys.exit("\nC'est un dossier : utilisez d'abord  python scripts/rezip_pt.py <dossier>  pour le "
             "transformer en fichier .pt, ou demandez à votre collègue de renvoyer un seul fichier.")


def describe(obj, indent=0, depth=0):
    pad = "  " * indent
    if isinstance(obj, torch.Tensor):
        print(f"{pad}Tensor {tuple(obj.shape)} {obj.dtype}")
    elif isinstance(obj, dict) and depth < 3:
        for k, v in obj.items():
            if isinstance(v, torch.Tensor):
                print(f"{pad}{k}: Tensor {tuple(v.shape)} {v.dtype}")
            elif isinstance(v, (dict, list, tuple)) and depth < 2:
                print(f"{pad}{k}: {type(v).__name__} ({len(v)} éléments)")
                describe(v, indent + 1, depth + 1)
            else:
                print(f"{pad}{k}: {type(v).__name__} = {str(v)[:80]}")
    elif isinstance(obj, (list, tuple)) and depth < 3:
        for i, v in enumerate(list(obj)[:10]):
            print(f"{pad}[{i}] {type(v).__name__}")
    else:
        print(f"{pad}{type(obj).__name__}")


obj = None
try:
    obj = torch.load(path, map_location="cpu", weights_only=True)
    print("\nChargement sûr (weights_only=True) réussi : le fichier ne contient que des poids/tenseurs.")
except Exception as e:
    print("\nChargement sûr impossible :", repr(e)[:200])
    if input("Le fichier vient-il de quelqu'un de confiance ? Recharger en mode complet (o/n) ? ").strip().lower() != "o":
        sys.exit("Arrêt.")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e2:
        print("torch.load a échoué :", repr(e2)[:300])
        try:
            obj = torch.jit.load(path, map_location="cpu")
            print("C'est un modèle TorchScript.")
        except Exception as e3:
            sys.exit(f"torch.jit.load a aussi échoué : {repr(e3)[:300]}")

print("\nType :", type(obj))
if isinstance(obj, torch.nn.Module):
    print("\nModèle complet (architecture incluse) :")
    print(obj)
else:
    print("\nContenu :")
    describe(obj)
