import json
from phase6.bootstrap import bootstrap
from phase7.run import generate

if __name__ == "__main__":
    print(json.dumps({"phase6": bootstrap(), "phase7": generate()}, indent=2))
